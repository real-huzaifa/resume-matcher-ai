"""Tests for the synthetic data generator: reproducibility first, then schema and realism."""

import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from matcher.data_gen import (
    N_CANDIDATES,
    N_JOBS,
    N_OUTCOMES,
    WINDOW_END,
    WINDOW_START,
    generate_dataset,
    to_jsonl,
    write_dataset,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_DIR = REPO_ROOT / "data" / "synthetic"
FILES = ["candidates.jsonl", "jobs.jsonl", "outcomes.jsonl", "manifest.json"]


@pytest.fixture(scope="module")
def dataset():
    return generate_dataset(seed=42)


def _parse(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


# ---------- Reproducibility ----------

def test_same_seed_gives_identical_dataset():
    run1 = generate_dataset(seed=42)
    run2 = generate_dataset(seed=42)
    assert run1 == run2


def test_same_seed_gives_byte_identical_files(tmp_path):
    write_dataset(generate_dataset(seed=42), tmp_path / "run1", seed=42)
    write_dataset(generate_dataset(seed=42), tmp_path / "run2", seed=42)
    for name in FILES:
        assert (tmp_path / "run1" / name).read_bytes() == (tmp_path / "run2" / name).read_bytes(), name


def test_different_seed_gives_different_data():
    assert generate_dataset(seed=42) != generate_dataset(seed=7)


def test_matches_committed_snapshot(dataset):
    """Regenerating seed 42 must reproduce the committed files byte for byte.
    CI runs this on Linux, Windows and macOS, which proves it holds across machines."""
    manifest = json.loads((SNAPSHOT_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["seed"] == 42
    for name, records in dataset.items():
        fname = f"{name}.jsonl"
        fresh = hashlib.sha256(to_jsonl(records).encode("utf-8")).hexdigest()
        committed = hashlib.sha256((SNAPSHOT_DIR / fname).read_bytes()).hexdigest()
        assert fresh == committed == manifest["files"][fname]["sha256"], fname


# ---------- Schema ----------

def test_row_counts(dataset):
    assert len(dataset["candidates"]) == N_CANDIDATES == 300
    assert len(dataset["jobs"]) == N_JOBS == 60
    assert len(dataset["outcomes"]) == N_OUTCOMES == 1200


def test_exact_fields(dataset):
    expected = {
        "candidates": {"candidate_id", "city", "years_exp", "raw_skills", "resume_text"},
        "jobs": {"job_id", "title", "required_skills", "preferred_skills", "created_at"},
        "outcomes": {"candidate_id", "job_id", "applied_at", "shortlisted"},
    }
    for table, fields in expected.items():
        for row in dataset[table]:
            assert set(row) == fields, (table, row)


def test_ids_unique_and_outcomes_reference_real_rows(dataset):
    cand_ids = [c["candidate_id"] for c in dataset["candidates"]]
    job_ids = [j["job_id"] for j in dataset["jobs"]]
    assert len(set(cand_ids)) == len(cand_ids)
    assert len(set(job_ids)) == len(job_ids)

    pairs = [(o["candidate_id"], o["job_id"]) for o in dataset["outcomes"]]
    assert len(set(pairs)) == len(pairs), "a candidate applied to the same job twice"
    assert {c for c, _ in pairs} <= set(cand_ids)
    assert {j for _, j in pairs} <= set(job_ids)
    assert {o["shortlisted"] for o in dataset["outcomes"]} == {0, 1}


# ---------- Timestamps ----------

def test_timestamps_inside_window_and_after_posting(dataset):
    posted = {j["job_id"]: _parse(j["created_at"]) for j in dataset["jobs"]}
    for job_time in posted.values():
        assert WINDOW_START <= job_time <= WINDOW_END
    for o in dataset["outcomes"]:
        applied = _parse(o["applied_at"])
        assert posted[o["job_id"]] <= applied <= WINDOW_END


def test_timestamps_span_about_six_months(dataset):
    times = [_parse(j["created_at"]) for j in dataset["jobs"]]
    times += [_parse(o["applied_at"]) for o in dataset["outcomes"]]
    assert max(times) - min(times) >= timedelta(days=150)


# ---------- Realism ----------

def test_skill_strings_are_messy(dataset):
    raw = [c["raw_skills"] for c in dataset["candidates"]]
    tokens = [t for r in raw for t in r.replace(";", ",").replace("|", ",").replace("\n", ",").split(",")]
    assert any(t != t.strip() for t in tokens), "no stray whitespace"
    assert any(t.strip() == "python" for t in tokens), "no lower-case 'python'"
    assert any("Python" in r for r in raw)
    assert any("NodeJS" in r for r in raw) and any("Node.js" in r for r in raw), "no Node.js aliases"
    delimiters = {d for r in raw for d in [",", ";", "|", "\n"] if d in r}
    assert len(delimiters) >= 3, "skills always use the same delimiter"


def test_experience_levels_vary(dataset):
    years = [c["years_exp"] for c in dataset["candidates"]]
    fresh = [c for c in dataset["candidates"] if c["years_exp"] == 0]
    assert len(fresh) >= 30, "too few fresh graduates"
    assert any(c["raw_skills"] == "" for c in fresh), "no sparse (empty) profiles"
    assert sum(y >= 6 for y in years) >= 20, "too few senior candidates"


def test_shortlist_rate_is_plausible(dataset):
    rate = sum(o["shortlisted"] for o in dataset["outcomes"]) / N_OUTCOMES
    assert 0.10 <= rate <= 0.50