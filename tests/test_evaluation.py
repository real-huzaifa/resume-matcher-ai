"""Tests for the ranking metrics, the frozen golden benchmark and the dev quality gate."""

import json
from collections import Counter

import pytest
from compare_rankers import BASELINE, HYBRID, build_rankers, evaluate, mean

from matcher.evaluation.golden import GOLDEN_DIR, build_manifest, load_golden, verify
from matcher.evaluation.metrics import hits_in_top_k, ndcg_at_k, precision_at_k

PAIRS = [p for split in ("dev", "holdout") for g in load_golden(split) for p in g.pairs]


# ---------- Metrics ----------

def test_perfect_and_reversed_rankings():
    labels = [3, 3, 2, 2, 2, 1, 1, 0, 0, 0]
    best, worst = list(range(10, 0, -1)), list(range(10))
    # approx, not ==: the last decimal of a float can differ between processors
    assert precision_at_k(labels, best, 5) == pytest.approx(1.0)
    assert ndcg_at_k(labels, best, 10) == pytest.approx(1.0)
    assert precision_at_k(labels, worst, 5) == 0.0
    assert ndcg_at_k(labels, worst, 10) < 0.6


def test_ndcg_matches_a_hand_calculation():
    # Order by score: labels 2, 3, 0 -> gains 3, 7, 0. Ideal order: 7, 3, 0.
    dcg, ideal = 3 + 7 / 1.5849625, 7 + 3 / 1.5849625
    assert ndcg_at_k([3, 2, 0], [0.5, 0.9, 0.1], 10) == pytest.approx(dcg / ideal)


def test_ties_are_averaged_and_do_not_depend_on_row_order():
    assert precision_at_k([3, 0, 0, 0], [1, 1, 1, 1], 2) == pytest.approx(0.25)
    assert precision_at_k([0, 0, 0, 3], [1, 1, 1, 1], 2) == pytest.approx(0.25)
    assert ndcg_at_k([3, 0], [1, 1], 2) == pytest.approx(ndcg_at_k([0, 3], [1, 1], 2))
    assert hits_in_top_k([True, False, True], [3, 2, 1], 2) == 1.0


# ---------- Golden benchmark ----------

def test_golden_set_is_frozen():
    assert verify() == [], "golden files changed: publish a golden_v2 instead of editing v1"
    assert json.loads((GOLDEN_DIR / "manifest.json").read_text(encoding="utf-8")) == build_manifest()


def test_golden_composition_matches_the_week2_spec():
    assert len(PAIRS) == 120
    assert Counter(p["label"] for p in PAIRS) == {3: 24, 2: 36, 1: 24, 0: 36}
    hard = [p for p in PAIRS if p["hard_negative"]]
    assert len(hard) == 30 and all(p["label"] <= 1 for p in hard)
    assert sum(p["exp_band"] == "fresh" for p in PAIRS) == 24
    assert sum(p["raw_skills"] == "" for p in PAIRS) == 6


def test_golden_has_no_leakage():
    synthetic = GOLDEN_DIR.parent / "synthetic"
    rows = [json.loads(x) for x in (synthetic / "candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    assert not {p["candidate_id"] for p in PAIRS} & {r["candidate_id"] for r in rows}
    assert not {p["resume_text"] for p in PAIRS} & {r["resume_text"] for r in rows}
    dev, holdout = ({g.job["job_id"] for g in load_golden(s)} for s in ("dev", "holdout"))
    assert len(dev) == 4 and len(holdout) == 8 and not dev & holdout


# ---------- Quality gate (dev jobs only, the holdout is never scored in CI) ----------

def test_hybrid_beats_the_keyword_baseline_on_dev():
    rankers, dev = build_rankers(), load_golden("dev")
    baseline, hybrid = evaluate(rankers[BASELINE], dev), evaluate(rankers[HYBRID], dev)
    assert mean(hybrid, "ndcg10") > mean(baseline, "ndcg10")
    assert mean(hybrid, "p5") > mean(baseline, "p5")