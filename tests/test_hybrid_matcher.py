"""Tests for the hybrid matcher: cap, score bounds, explanations, fairness and determinism."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from matcher.ranking import CandidateProfile, HybridMatcher, JobPosting, RankingConfig, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]

JOB = JobPosting(
    job_id="J1",
    title="Junior Python Backend Developer",
    description="Add endpoints to our booking product, write database queries and fix bugs reported by customers.",
    required_skills=("Python", "FastAPI", "SQL", "REST APIs"),
    preferred_skills=("Docker", "Git"),
    min_years=0,
)


def read_rows(name: str) -> list[dict]:
    path = REPO_ROOT / "data" / "synthetic" / name
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def candidate(skills: str, text: str = "", years: float = 2.0, cid: str = "C1", **extra) -> CandidateProfile:
    return CandidateProfile(candidate_id=cid, raw_skills=skills, resume_text=text, years_exp=years, **extra)


@pytest.fixture(scope="module")
def matcher() -> HybridMatcher:
    corpus = [f"{r['raw_skills']}\n{r['resume_text']}" for r in read_rows("candidates.jsonl")]
    return HybridMatcher.from_config().fit(corpus + [f"{JOB.title}\n{JOB.description}"])


# ---------- Mandatory-skill cap ----------

def test_cap_limits_a_polished_resume_that_lacks_mandatory_skills(matcher):
    # 1 of 4 mandatory skills, every preferred skill, and the job's own words copied into the resume
    job = JOB.model_copy(update={"required_skills": ("Python", "FastAPI", "Kubernetes", "AWS", "Kafka")})
    copied = f"{job.title}. {job.description} Python FastAPI."
    result = matcher.score(job, candidate("Docker, Git", copied))
    assert result.mandatory_coverage == 0.4
    assert result.cap_applied
    assert result.score == 55.0
    assert result.breakdown.cap_penalty < 0


def test_exactly_half_of_the_mandatory_skills_is_not_capped(matcher):
    strict = matcher.config.model_copy(
        update={"mandatory_cap": matcher.config.mandatory_cap.model_copy(update={"max_score": 1.0})}
    )
    low_cap = HybridMatcher(strict).fit(["python fastapi sql"])
    half = low_cap.score(JOB, candidate("Python, SQL"))
    quarter = low_cap.score(JOB, candidate("Python"))
    assert half.mandatory_coverage == 0.5 and not half.cap_applied and half.score > 1.0
    assert quarter.cap_applied and quarter.score == 1.0


# ---------- Score bounds and breakdown ----------

def test_all_scores_and_components_stay_in_bounds(matcher):
    candidates = [CandidateProfile.model_validate(r) for r in read_rows("candidates.jsonl")]
    limits = {name: 100 * weight for name, weight in matcher.config.weights.model_dump().items()}
    for row in read_rows("jobs.jsonl"):
        for result in matcher.rank(JobPosting.model_validate(row), candidates):
            points = result.breakdown.model_dump()
            assert 0.0 <= result.score <= 100.0
            assert sum(points.values()) == pytest.approx(result.score, abs=0.011)
            assert points.pop("cap_penalty") <= 0.0
            assert all(0.0 <= points[name] <= limits[name] + 0.01 for name in limits)


def test_perfect_candidate_scores_100_and_empty_one_scores_0(matcher):
    same_text = "\n".join([JOB.title, ", ".join(JOB.required_skills), ", ".join(JOB.preferred_skills), JOB.description])
    assert matcher.score(JOB, candidate("", same_text)).score == pytest.approx(100.0, abs=0.01)
    senior = JOB.model_copy(update={"min_years": 5})
    assert matcher.score(senior, candidate("", "", years=0)).score == 0.0


def test_postings_without_required_or_preferred_skills_can_still_reach_100(matcher):
    no_preferred = JOB.model_copy(update={"preferred_skills": ()})
    no_required = JOB.model_copy(update={"required_skills": ()})
    result = matcher.score(no_preferred, candidate("Python, FastAPI, SQL, REST APIs"))
    assert result.breakdown.preferred == 0.0
    assert result.breakdown.mandatory == pytest.approx(68.75)  # 0.55 / 0.80
    assert not matcher.score(no_required, candidate("Docker, Git")).cap_applied


# ---------- Explanation ----------

def test_every_job_skill_lands_in_exactly_one_list(matcher):
    result = matcher.score(JOB, candidate("python3, Flask, Docker"))
    assert result.matched_required == ("python",)
    assert [(p.skill, p.via, p.credit) for p in result.partial_required] == [("fastapi", "flask", 0.5)]
    assert result.missing_required == ("sql", "rest-api")
    assert result.matched_preferred == ("docker",)
    assert result.missing_preferred == ("git",)
    assert result.mandatory_coverage == pytest.approx(0.375)


def test_flask_developer_beats_an_equal_candidate_without_a_web_framework(matcher):
    flask = matcher.score(JOB, candidate("Python, SQL, Flask"))
    pandas = matcher.score(JOB, candidate("Python, SQL, Pandas"))
    fastapi = matcher.score(JOB, candidate("Python, SQL, FastAPI"))
    assert pandas.score < flask.score < fastapi.score


def test_java_is_not_javascript(matcher):
    job = JOB.model_copy(update={"required_skills": ("JavaScript",), "preferred_skills": ()})
    assert matcher.score(job, candidate("Java, Spring Boot")).missing_required == ("javascript",)


def test_unknown_job_skills_are_reported_and_do_not_cost_points(matcher):
    job = JOB.model_copy(update={"required_skills": ("Python", "Oracle Forms")})
    result = matcher.score(job, candidate("Python"))
    assert result.unmapped_job_skills == ("Oracle Forms",)
    assert result.mandatory_coverage == 1.0


# ---------- Experience and fairness ----------

@pytest.mark.parametrize("title, years, points", [
    ("Junior Data Analyst", 0.0, 10.0),
    ("Data Analyst Intern", 0.0, 10.0),
    ("Data Analyst", 0.5, 5.0),
    ("Senior Data Analyst", 5.0, 10.0),
    ("Senior Data Analyst", 20.0, 10.0),  # no bonus for extra years
    ("Senior Data Analyst", 2.0, 0.0),
])
def test_experience_uses_the_title_when_min_years_is_missing(matcher, title, years, points):
    job = JOB.model_copy(update={"title": title, "min_years": None})
    assert matcher.score(job, candidate("SQL", years=years)).breakdown.experience == pytest.approx(points)


def test_city_gender_and_university_never_change_the_score(matcher):
    job = JOB.model_copy(update={"description": JOB.description + " Office in Lahore, near LUMS university."})
    plain = matcher.score(job, candidate("Python, SQL", "Backend developer. Fixed bugs reported by customers."))
    other = matcher.score(job, candidate(
        "Python, SQL", "Male backend developer, Lahore, LUMS university. Fixed bugs reported by customers.",
        city="Lahore", gender="male", university="LUMS"))
    assert plain.breakdown == other.breakdown


def test_keyword_stuffing_does_not_raise_the_score(matcher):
    honest = matcher.score(JOB, candidate("Python, SQL", "Fixed bugs and wrote database queries for a booking product."))
    stuffed = matcher.score(JOB, candidate("Python, SQL", "Fixed bugs and wrote database queries for a booking product."
                                           + " Python SQL" * 200))
    assert stuffed.score <= honest.score + 1.0


# ---------- Determinism, input order and errors ----------

def test_ranking_is_deterministic_and_ignores_input_order(matcher):
    candidates = [CandidateProfile.model_validate(r) for r in read_rows("candidates.jsonl")[:60]]
    first = matcher.rank(JOB, candidates)
    assert first == matcher.rank(JOB, candidates) == matcher.rank(JOB, candidates[::-1])
    assert [r.score for r in first] == sorted((r.score for r in first), reverse=True)


def test_empty_pool_returns_empty_list_and_unfitted_matcher_raises(matcher):
    assert matcher.rank(JOB, []) == []
    with pytest.raises(RuntimeError, match="fit"):
        HybridMatcher.from_config().score(JOB, candidate("Python"))


# ---------- Config ----------

def test_weights_come_from_the_config_file(matcher):
    assert load_config().weights.model_dump() == {
        "mandatory": 0.55, "preferred": 0.20, "text_similarity": 0.15, "experience": 0.10,
    }
    raw = load_config().model_dump()
    raw["weights"] = {"mandatory": 1.0, "preferred": 0.0, "text_similarity": 0.0, "experience": 0.0}
    skills_only = HybridMatcher(RankingConfig.model_validate(raw)).fit(["python sql"])
    assert skills_only.score(JOB, candidate("Python, FastAPI, SQL, REST APIs")).score == 100.0


@pytest.mark.parametrize("section, value", [
    ("weights", {"mandatory": 0.9, "preferred": 0.2, "text_similarity": 0.15, "experience": 0.10}),
    ("weights", {"mandatory": 1.2, "preferred": -0.2, "text_similarity": 0.0, "experience": 0.0}),
    ("mandatory_cap", {"min_coverage": 0.5, "max_score": 155.0}),
    ("experience", {"years_to_zero": 0.0, "default_min_years": 2.0, "min_years_by_title_word": {}}),
])
def test_invalid_config_is_rejected(section, value):
    raw = load_config().model_dump()
    raw[section] = value
    with pytest.raises(ValidationError):
        RankingConfig.model_validate(raw)


def test_related_skill_map_only_uses_ids_from_the_taxonomy(matcher):
    known = {skill.id for skill in matcher.normalizer.taxonomy.skills}
    related = matcher.config.related_skills.map
    assert set(related) | {r for values in related.values() for r in values} <= known
