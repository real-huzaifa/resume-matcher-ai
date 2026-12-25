"""Offline comparison on the golden benchmark: keyword baseline vs hybrid matcher.

    python scripts/compare_rankers.py            dev jobs only (use this while developing)
    python scripts/compare_rankers.py --final    dev + holdout, writes reports/ and logs the run

The holdout is for final numbers only, so every --final run is appended to
data/golden/eval_runs.csv. That makes repeated peeking visible.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
from collections.abc import Callable
from datetime import date
from pathlib import Path

import numpy as np

from matcher.evaluation import golden
from matcher.evaluation.golden import GoldenJob, load_golden
from matcher.evaluation.metrics import hits_in_top_k, ndcg_at_k, precision_at_k
from matcher.ranking import CandidateProfile, HybridMatcher, JobPosting, load_config
from matcher.ranking.hybrid_matcher import candidate_text, job_text
from matcher.taxonomy import extract_skills

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "week3_ranker_comparison.md"
RUN_LOG = ROOT / "data" / "golden" / "eval_runs.csv"

Ranker = Callable[[JobPosting, list[CandidateProfile]], list[float]]
BASELINE = "Baseline (keyword overlap)"
HYBRID = "Hybrid matcher"


# ---------- Rankers: each returns one score per candidate, in input order ----------

def keyword_overlap(job: JobPosting, candidates: list[CandidateProfile]) -> list[float]:
    """Share of the job's listed skills that appear word for word in the resume (any case)."""
    keywords = {s.strip().lower() for s in job.required_skills + job.preferred_skills}
    patterns = [re.compile(rf"(?<!\w){re.escape(k)}(?!\w)") for k in keywords]
    texts = [candidate_text(c).lower() for c in candidates]
    return [sum(bool(p.search(t)) for p in patterns) / len(patterns) for t in texts]


def canonical_overlap(job: JobPosting, candidates: list[CandidateProfile]) -> list[float]:
    """The same idea after skill normalization, with every skill worth the same."""
    wanted = {i for s in job.required_skills + job.preferred_skills for i in extract_skills(s)["canonical_skills"]}
    owned = [set(extract_skills(candidate_text(c))["canonical_skills"]) for c in candidates]
    return [len(wanted & o) / len(wanted) for o in owned]


def hybrid(matcher: HybridMatcher, component: str | None = None) -> Ranker:
    def run(job: JobPosting, candidates: list[CandidateProfile]) -> list[float]:
        by_id = {r.candidate_id: r for r in matcher.rank(job, candidates)}
        results = [by_id[c.candidate_id] for c in candidates]
        return [getattr(r.breakdown, component) if component else r.score for r in results]
    return run


def build_rankers() -> dict[str, Ranker]:
    corpus = tfidf_corpus()
    config = load_config()
    no_credit = config.model_copy(update={"related_skills": config.related_skills.model_copy(update={"credit": 0.0})})
    matcher = HybridMatcher(config).fit(corpus)
    return {
        BASELINE: keyword_overlap,
        "Text similarity only (TF-IDF)": hybrid(matcher, "text_similarity"),
        "Normalized skill overlap only": canonical_overlap,
        "Hybrid without related-skill credit": hybrid(HybridMatcher(no_credit).fit(corpus)),
        HYBRID: hybrid(matcher),
    }


def tfidf_corpus() -> list[str]:
    """Week 1 resumes and jobs plus the golden job postings. Golden resumes are never used."""
    synthetic = ROOT / "data" / "synthetic"

    def rows(name: str) -> list[dict]:
        return [json.loads(line) for line in (synthetic / name).read_text(encoding="utf-8").splitlines()]

    golden_jobs = load_golden("dev") + load_golden("holdout")
    return (
        [candidate_text(CandidateProfile.model_validate(r)) for r in rows("candidates.jsonl")]
        + [job_text(JobPosting.model_validate(r)) for r in rows("jobs.jsonl")]
        + [job_text(JobPosting.model_validate(g.job)) for g in golden_jobs]
    )


# ---------- Evaluation ----------

def evaluate(ranker: Ranker, jobs: list[GoldenJob]) -> list[dict]:
    """Metrics for each job. The ranker never sees labels, notes or rubric fields."""
    rows = []
    for g in jobs:
        job = JobPosting.model_validate(g.job)
        scores = ranker(job, [CandidateProfile.model_validate(p) for p in g.pairs])
        flags = [p["hard_negative"] for p in g.pairs]
        rows.append({
            "job_id": g.job["job_id"], "title": g.job["title"], "family": g.job["family"],
            "p5": precision_at_k(g.labels, scores, 5),
            "ndcg10": ndcg_at_k(g.labels, scores, 10),
            "ndcg5": ndcg_at_k(g.labels, scores, 5),
            "hard_neg_top3": hits_in_top_k(flags, scores, 3),
            "hard_negs": sum(flags),
        })
    return rows


def mean(rows: list[dict], key: str) -> float:
    return float(np.mean([r[key] for r in rows]))


def summary_table(name: str, results: dict[str, list[dict]]) -> list[str]:
    lines = [f"### {name}", "", "| Ranker | Precision@5 | NDCG@10 | NDCG@5 | Hard negatives in top 3 |",
             "|---|---|---|---|---|"]
    for ranker, rows in results.items():
        share = sum(r["hard_neg_top3"] for r in rows) / sum(r["hard_negs"] for r in rows)
        cells = [f"{mean(rows, k):.3f}" for k in ("p5", "ndcg10", "ndcg5")] + [f"{share:.1%}"]
        if ranker == HYBRID:
            ranker, cells = f"**{ranker}**", [f"**{c}**" for c in cells]
        lines.append(f"| {ranker} | " + " | ".join(cells) + " |")
    return lines + [""]


def per_job_table(results: dict[str, list[dict]]) -> list[str]:
    lines = ["### Per job", "", "| Job | Family | Baseline P@5 | Hybrid P@5 | Baseline NDCG@10 | Hybrid NDCG@10 |",
             "|---|---|---|---|---|---|"]
    for b, h in zip(results[BASELINE], results[HYBRID], strict=True):
        lines.append(f"| {b['title']} | {b['family']} | {b['p5']:.2f} | {h['p5']:.2f} "
                     f"| {b['ndcg10']:.3f} | {h['ndcg10']:.3f} |")
    return lines + [""]


def log_run(results: dict[str, list[dict]]) -> None:
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    manifest = json.loads((golden.GOLDEN_DIR / "manifest.json").read_text(encoding="utf-8"))
    row = {
        "date": date.today().isoformat(),
        "git_sha": git.stdout.strip() or "unknown",
        "model_version": load_config().model_version,
        "holdout_sha256": manifest["files"][golden.PAIR_FILES["holdout"]]["sha256"][:12],
        "holdout_p5": f"{mean(results[HYBRID], 'p5'):.4f}",
        "holdout_ndcg10": f"{mean(results[HYBRID], 'ndcg10'):.4f}",
    }
    is_new = not RUN_LOG.exists()
    with open(RUN_LOG, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the keyword baseline with the hybrid matcher.")
    parser.add_argument("--final", action="store_true", help="also score the holdout, save and log the run")
    args = parser.parse_args()
    if golden.verify():
        raise SystemExit("Golden files changed since they were frozen. Refusing to score.")

    rankers = build_rankers()
    dev = load_golden("dev")
    lines = summary_table(f"Dev ({len(dev)} jobs)", {n: evaluate(r, dev) for n, r in rankers.items()})
    if args.final:
        holdout = load_golden("holdout")
        held = {n: evaluate(r, holdout) for n, r in rankers.items()}
        everything = {n: evaluate(r, dev + holdout) for n, r in rankers.items()}
        lines = (summary_table(f"All {len(dev + holdout)} jobs, 120 pairs", everything)
                 + summary_table(f"Holdout only ({len(holdout)} jobs)", held) + lines + per_job_table(everything))
        log_run(held)
        REPORT.parent.mkdir(exist_ok=True)
        REPORT.write_bytes(("# Week 3: keyword baseline vs hybrid matcher\n\n" + "\n".join(lines)).encode("utf-8"))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
