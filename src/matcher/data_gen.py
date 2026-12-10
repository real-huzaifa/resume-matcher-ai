"""Deterministic synthetic data generator for the Smart Resume-to-Job Matching Assistant.

Writes three JSONL files plus a manifest:
    candidates.jsonl   300 rows  (candidate_id, city, years_exp, raw_skills, resume_text)
    jobs.jsonl          60 rows  (job_id, title, required_skills, preferred_skills, created_at)
    outcomes.jsonl   1,200 rows  (candidate_id, job_id, applied_at, shortlisted)
    manifest.json             seed, row counts and SHA-256 of each file

Reproducibility rules (the same seed gives byte-identical files on any machine):
    1. All randomness comes from one random.Random(seed) instance, never the global
       random module.
    2. Only Random.random() is called. Python guarantees that its sequence for a given
       seed stays the same across versions; helpers such as choice() and sample() do
       not have that guarantee, so this module builds its own on top of random().
    3. No wall-clock time. Every timestamp is an offset from a fixed window start.
    4. No iteration over sets. String hashing is randomised per process, so set order
       can change between runs.
    5. Files are written as UTF-8 with "\\n" line endings and sorted JSON keys, so the
       bytes are the same on Windows, macOS and Linux.

Usage:
    python -m matcher.data_gen --seed 42 --out data/synthetic
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

N_CANDIDATES = 300
N_JOBS = 60
N_OUTCOMES = 1200

WINDOW_START = datetime(2026, 6, 1, tzinfo=timezone.utc)
WINDOW_END = datetime(2026, 11, 30, 23, 59, tzinfo=timezone.utc)  # about 6 months
JOB_POSTING_DAYS = 150  # jobs are posted in the first 150 days of the window
MAX_DAYS_TO_APPLY = 30  # applications arrive within 30 days of the posting

# Canonical skill -> spellings seen in real resumes. The first entry is the canonical
# name. The Week 2 normalizer has to map every spelling back to it.
SKILL_VARIANTS: dict[str, list[str]] = {
    "Python": ["Python", "Python3", "python 3"],
    "SQL": ["SQL", "Structured Query Language"],
    "PostgreSQL": ["PostgreSQL", "Postgres", "psql"],
    "MongoDB": ["MongoDB", "Mongo"],
    "Machine Learning": ["Machine Learning", "ML", "Machine-Learning"],
    "Deep Learning": ["Deep Learning", "DL"],
    "scikit-learn": ["scikit-learn", "sklearn", "Scikit Learn"],
    "Pandas": ["Pandas"],
    "NumPy": ["NumPy"],
    "TensorFlow": ["TensorFlow", "TF", "Tensorflow 2"],
    "PyTorch": ["PyTorch", "Torch"],
    "NLP": ["NLP", "Natural Language Processing"],
    "Computer Vision": ["Computer Vision", "CV (Computer Vision)"],
    "Statistics": ["Statistics", "Stats"],
    "Excel": ["Excel", "MS Excel", "Microsoft Excel"],
    "Power BI": ["Power BI", "PowerBI", "Power-BI"],
    "Tableau": ["Tableau"],
    "Data Visualization": ["Data Visualization", "Data Viz", "Data Visualisation"],
    "JavaScript": ["JavaScript", "JS", "Javascript"],
    "TypeScript": ["TypeScript", "TS"],
    "Node.js": ["Node.js", "NodeJS", "Node", "Node JS"],
    "React": ["React", "ReactJS", "React.js"],
    "HTML/CSS": ["HTML/CSS", "HTML5 & CSS3", "html css"],
    "Django": ["Django"],
    "FastAPI": ["FastAPI", "Fast API"],
    "Flask": ["Flask"],
    "REST APIs": ["REST APIs", "RESTful APIs", "REST"],
    "Docker": ["Docker", "Docker containers"],
    "Kubernetes": ["Kubernetes", "K8s"],
    "AWS": ["AWS", "Amazon Web Services"],
    "Linux": ["Linux", "GNU/Linux"],
    "Git": ["Git", "Git/GitHub"],
    "CI/CD": ["CI/CD", "CICD"],
    "Java": ["Java"],
    "Apache Spark": ["Apache Spark", "Spark", "PySpark"],
    "Apache Airflow": ["Apache Airflow", "Airflow"],
    "Communication": ["Communication", "Communication Skills"],
}
ALL_SKILLS: list[str] = list(SKILL_VARIANTS)  # dict order is insertion order: stable

ROLES: dict[str, dict[str, list[str]]] = {
    "Data Scientist": {
        "core": ["Python", "Machine Learning", "Statistics", "SQL", "Pandas", "scikit-learn"],
        "extra": ["Deep Learning", "TensorFlow", "PyTorch", "NLP", "Data Visualization",
                  "NumPy", "Git", "Apache Spark"],
    },
    "Machine Learning Engineer": {
        "core": ["Python", "Machine Learning", "PyTorch", "Docker", "Git", "scikit-learn"],
        "extra": ["TensorFlow", "Deep Learning", "FastAPI", "AWS", "Kubernetes", "NLP",
                  "Computer Vision", "CI/CD", "Linux"],
    },
    "Data Analyst": {
        "core": ["SQL", "Excel", "Power BI", "Python", "Statistics"],
        "extra": ["Tableau", "Pandas", "Data Visualization", "Communication", "PostgreSQL"],
    },
    "Backend Engineer": {
        "core": ["Python", "REST APIs", "PostgreSQL", "Git", "Docker"],
        "extra": ["Django", "FastAPI", "Flask", "Node.js", "MongoDB", "AWS", "Linux",
                  "Java", "CI/CD"],
    },
    "Frontend Engineer": {
        "core": ["JavaScript", "React", "HTML/CSS", "Git"],
        "extra": ["TypeScript", "Node.js", "REST APIs", "Communication"],
    },
    "Data Engineer": {
        "core": ["Python", "SQL", "Apache Spark", "Apache Airflow"],
        "extra": ["AWS", "Docker", "PostgreSQL", "Linux", "Git", "MongoDB"],
    },
}
ROLE_NAMES: list[str] = list(ROLES)
ROLE_WEIGHTS = [0.20, 0.15, 0.25, 0.15, 0.12, 0.13]

CITIES = ["Lahore", "Karachi", "Islamabad", "Rawalpindi", "Peshawar", "Faisalabad",
          "Multan", "Haripur", "Abbottabad", "Quetta"]
CITY_WEIGHTS = [0.22, 0.22, 0.16, 0.10, 0.07, 0.06, 0.05, 0.05, 0.04, 0.03]

DEGREES = ["Computer Science", "Data Science", "Software Engineering",
           "Artificial Intelligence", "Statistics", "Electrical Engineering"]

# (label, weight, min years, max years)
EXPERIENCE_LEVELS = [
    ("fresh", 0.25, 0.0, 0.0),
    ("junior", 0.35, 0.5, 2.5),
    ("mid", 0.25, 3.0, 6.0),
    ("senior", 0.15, 6.5, 15.0),
]
# How many skills each experience level lists (inclusive range)
SKILL_COUNT = {"fresh": (1, 3), "junior": (3, 6), "mid": (5, 8), "senior": (6, 10)}

# (title format, weight, min years, max years) used for the seniority fit
SENIORITY = [
    ("{role} Intern", 0.10, 0.0, 1.0),
    ("Junior {role}", 0.30, 0.0, 2.5),
    ("{role}", 0.35, 2.0, 6.0),
    ("Senior {role}", 0.25, 5.0, 40.0),
]

SKILL_DELIMITERS = [", ", ",", "; ", " | ", " / ", " , ", "\n"]

ACHIEVEMENTS = {
    "Data Scientist": [
        "Built a churn model that improved retention targeting.",
        "Ran A/B tests and reported uplift to product teams.",
        "Created demand forecasts used for monthly planning.",
    ],
    "Machine Learning Engineer": [
        "Deployed models behind REST endpoints with monitoring.",
        "Cut model inference latency by optimising the serving pipeline.",
        "Set up retraining pipelines for production models.",
    ],
    "Data Analyst": [
        "Built dashboards that replaced manual weekly reports.",
        "Cleaned and merged sales data from several sources.",
        "Presented KPI insights to management every month.",
    ],
    "Backend Engineer": [
        "Designed APIs serving thousands of requests per day.",
        "Migrated a monolith to containerised services.",
        "Improved database query performance on key endpoints.",
    ],
    "Frontend Engineer": [
        "Shipped responsive web apps used by thousands of customers.",
        "Rebuilt the UI component library for consistency.",
        "Improved page load times across the main product.",
    ],
    "Data Engineer": [
        "Built batch pipelines moving millions of rows daily.",
        "Scheduled and monitored ETL jobs across teams.",
        "Designed warehouse tables for analytics use cases.",
    ],
}


class SeededRng:
    """Random helpers built only on Random.random(), whose sequence Python keeps stable."""

    def __init__(self, seed: int) -> None:
        self._r = random.Random(seed)

    def random(self) -> float:
        return self._r.random()

    def chance(self, p: float) -> bool:
        return self._r.random() < p

    def randint(self, lo: int, hi: int) -> int:
        """Integer in [lo, hi], both ends included."""
        return lo + int(self._r.random() * (hi - lo + 1))

    def uniform(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * self._r.random()

    def choice(self, seq: list):
        return seq[self.randint(0, len(seq) - 1)]

    def weighted(self, options: list, weights: list[float]):
        x = self._r.random() * sum(weights)
        cumulative = 0.0
        for option, weight in zip(options, weights):
            cumulative += weight
            if x < cumulative:
                return option
        return options[-1]

    def sample(self, seq: list, k: int) -> list:
        """k distinct items in random order (partial Fisher-Yates shuffle)."""
        pool = list(seq)
        k = min(k, len(pool))
        for i in range(k):
            j = self.randint(i, len(pool) - 1)
            pool[i], pool[j] = pool[j], pool[i]
        return pool[:k]


def _iso(ts: datetime) -> str:
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def _messy(rng: SeededRng, skill: str, noise: float) -> str:
    """Return one real-world spelling of a skill: aliases, odd casing, stray spaces."""
    variants = SKILL_VARIANTS[skill]
    text = variants[0] if (len(variants) == 1 or rng.chance(0.6)) else rng.choice(variants[1:])
    if rng.chance(noise):
        text = rng.weighted([text.lower(), text.upper(), text + " ", " " + text],
                            [0.5, 0.15, 0.25, 0.10])
    return text


def _pick_skills(rng: SeededRng, role: str, k: int) -> list[str]:
    if k == 0:
        return []
    core, extra = ROLES[role]["core"], ROLES[role]["extra"]
    n_core = min(len(core), max(1, round(k * 0.6)))
    skills = rng.sample(core, n_core)
    skills += rng.sample([s for s in extra if s not in skills], k - n_core)
    if rng.chance(0.2):  # an off-role skill now and then
        off_role = [s for s in ALL_SKILLS if s not in skills]
        skills.append(rng.choice(off_role))
    return skills


def _resume_text(rng: SeededRng, role: str, level: str, years: float, city: str,
                 shown: list[str]) -> str:
    degree = rng.choice(DEGREES)
    if level == "fresh":
        if not shown:
            return (f"Recent BS {degree} graduate from {city} looking for an internship "
                    f"or entry-level {role} position.")
        tools = " and ".join(shown[:2])
        return (f"Fresh graduate (BS {degree}) based in {city}. Final-year project used "
                f"{tools}. Looking for an entry-level {role} role.")
    if len(shown) > 1:
        tools = ", ".join(shown[:-1]) + " and " + shown[-1]
    else:
        tools = shown[0]
    return (f"{role} with {years:g} years of experience, based in {city}. "
            f"Day-to-day work involves {tools}. {rng.choice(ACHIEVEMENTS[role])} "
            f"Holds a BS in {degree}.")


def _make_candidates(rng: SeededRng) -> tuple[list[dict], dict[str, dict]]:
    candidates, truth = [], {}
    labels = [lvl[0] for lvl in EXPERIENCE_LEVELS]
    weights = [lvl[1] for lvl in EXPERIENCE_LEVELS]
    ranges = {lvl[0]: (lvl[2], lvl[3]) for lvl in EXPERIENCE_LEVELS}

    for i in range(1, N_CANDIDATES + 1):
        cid = f"C{i:04d}"
        role = rng.weighted(ROLE_NAMES, ROLE_WEIGHTS)
        level = rng.weighted(labels, weights)
        lo, hi = ranges[level]
        years = 0.0 if level == "fresh" else round(rng.uniform(lo, hi), 1)
        city = rng.weighted(CITIES, CITY_WEIGHTS)

        k = rng.randint(*SKILL_COUNT[level])
        if level == "fresh" and rng.chance(0.15):
            k = 0  # sparse profile: no skills listed at all
        skills = _pick_skills(rng, role, k)

        shown = [_messy(rng, s, noise=0.35) for s in skills]
        resume_skills = [s.strip() for s in shown[:4]]
        if skills and rng.chance(0.12):  # same skill typed twice, spelled differently
            shown.append(_messy(rng, rng.choice(skills), noise=0.6))
        raw_skills = rng.choice(SKILL_DELIMITERS).join(shown)

        candidates.append({
            "candidate_id": cid,
            "city": city,
            "years_exp": years,
            "raw_skills": raw_skills,
            "resume_text": _resume_text(rng, role, level, years, city, resume_skills),
        })
        truth[cid] = {"role": role, "skills": skills, "years": years}
    return candidates, truth


def _make_jobs(rng: SeededRng) -> tuple[list[dict], dict[str, dict]]:
    jobs, truth = [], {}
    fmt_options = [s[0] for s in SENIORITY]
    fmt_weights = [s[1] for s in SENIORITY]
    bands = {s[0]: (s[2], s[3]) for s in SENIORITY}

    for i in range(1, N_JOBS + 1):
        jid = f"J{i:03d}"
        role = rng.weighted(ROLE_NAMES, ROLE_WEIGHTS)
        fmt = rng.weighted(fmt_options, fmt_weights)
        core, extra = ROLES[role]["core"], ROLES[role]["extra"]
        required = rng.sample(core, rng.randint(3, 5))
        preferred = rng.sample([s for s in extra if s not in required], rng.randint(1, 3))
        minutes = rng.randint(0, JOB_POSTING_DAYS * 24 * 60)
        created = WINDOW_START + timedelta(minutes=minutes)

        jobs.append({
            "job_id": jid,
            "title": fmt.format(role=role),
            "required_skills": [_messy(rng, s, noise=0.1) for s in required],
            "preferred_skills": [_messy(rng, s, noise=0.1) for s in preferred],
            "created_at": _iso(created),
        })
        truth[jid] = {"role": role, "required": required, "preferred": preferred,
                      "band": bands[fmt], "created": created}
    return jobs, truth


def _shortlist_probability(cand: dict, job: dict) -> float:
    skills = cand["skills"]
    req = sum(s in skills for s in job["required"]) / len(job["required"])
    pref = sum(s in skills for s in job["preferred"]) / len(job["preferred"])
    lo, hi = job["band"]
    gap = max(0.0, lo - cand["years"], cand["years"] - hi)
    exp_fit = max(0.0, 1.0 - gap / 3.0)
    score = 0.6 * req + 0.15 * pref + 0.25 * exp_fit
    return min(0.95, 0.02 + 0.85 * score ** 2)


def _make_outcomes(rng: SeededRng, cand_truth: dict, job_truth: dict) -> list[dict]:
    cand_ids = list(cand_truth)
    job_ids = list(job_truth)
    jobs_by_role = {role: [j for j in job_ids if job_truth[j]["role"] == role]
                    for role in ROLE_NAMES}

    seen: set[tuple[str, str]] = set()  # membership checks only, never iterated
    outcomes = []
    while len(outcomes) < N_OUTCOMES:
        cid = rng.choice(cand_ids)
        same_role = jobs_by_role[cand_truth[cid]["role"]]
        jid = rng.choice(same_role) if same_role and rng.chance(0.75) else rng.choice(job_ids)
        if (cid, jid) in seen:
            continue
        seen.add((cid, jid))

        job = job_truth[jid]
        delay = rng.randint(30, MAX_DAYS_TO_APPLY * 24 * 60)  # minutes after posting
        applied = min(job["created"] + timedelta(minutes=delay), WINDOW_END)
        p = _shortlist_probability(cand_truth[cid], job)
        outcomes.append({
            "candidate_id": cid,
            "job_id": jid,
            "applied_at": _iso(applied),
            "shortlisted": 1 if rng.chance(p) else 0,
        })

    outcomes.sort(key=lambda o: (o["applied_at"], o["candidate_id"], o["job_id"]))
    return outcomes


def generate_dataset(seed: int = 42) -> dict[str, list[dict]]:
    """Build the full synthetic dataset in memory. Same seed -> identical output."""
    rng = SeededRng(seed)
    candidates, cand_truth = _make_candidates(rng)
    jobs, job_truth = _make_jobs(rng)
    outcomes = _make_outcomes(rng, cand_truth, job_truth)
    return {"candidates": candidates, "jobs": jobs, "outcomes": outcomes}


def to_jsonl(records: list[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records)


def write_dataset(dataset: dict[str, list[dict]], out_dir: str | Path,
                  seed: int) -> dict:
    """Write each table as JSONL plus manifest.json. Returns the manifest."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": seed, "files": {}}
    for name, records in dataset.items():
        data = to_jsonl(records).encode("utf-8")
        (out / f"{name}.jsonl").write_bytes(data)  # bytes: no OS line-ending conversion
        manifest["files"][f"{name}.jsonl"] = {
            "rows": len(records),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    (out / "manifest.json").write_bytes(text.encode("utf-8"))
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate the synthetic matching dataset.")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    parser.add_argument("--out", default="data/synthetic",
                        help="output folder (default: data/synthetic)")
    args = parser.parse_args(argv)

    dataset = generate_dataset(args.seed)
    manifest = write_dataset(dataset, args.out, args.seed)

    outcomes = dataset["outcomes"]
    rate = sum(o["shortlisted"] for o in outcomes) / len(outcomes)
    fresh = sum(c["years_exp"] == 0 for c in dataset["candidates"])
    print(f"Wrote dataset to {args.out} (seed={args.seed})")
    for fname, info in manifest["files"].items():
        print(f"  {fname:<17} {info['rows']:>5} rows  sha256={info['sha256'][:12]}")
    print(f"  shortlist rate    {rate:.1%}")
    print(f"  fresh graduates   {fresh}")
    print(f"  applied_at range  {outcomes[0]['applied_at']} -> {outcomes[-1]['applied_at']}")


if __name__ == "__main__":
    main()