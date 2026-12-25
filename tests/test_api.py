"""API tests: happy path, 422 validation, startup loading, request IDs and privacy."""

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from compare_rankers import tfidf_corpus
from fastapi.testclient import TestClient

from matcher.api import main
from matcher.api.schemas import EXAMPLE_REQUEST, MAX_RESUME_CHARS, MAX_SKILLS
from matcher.ranking import CandidateProfile, HybridMatcher, JobPosting

REPO_ROOT = Path(__file__).resolve().parents[1]
URL = "/api/v1/match"


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as test_client:  # "with" runs the lifespan startup
        yield test_client


def body(**changes) -> dict:
    return EXAMPLE_REQUEST | changes


# ---------- Happy path ----------

def test_healthz_reports_the_loaded_model(client):
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_version": "hybrid-v1.0"}


def test_match_returns_an_explained_score(client):
    response = client.post(URL, json=body())
    data = response.json()
    assert response.status_code == 200
    assert data["matched_required"] == ["fastapi", "python", "sql"]
    assert data["missing_required"] == ["docker"]
    assert data["missing_preferred"] == ["pytest", "redis"]
    assert data["model_version"] == "hybrid-v1.0"
    assert data["latency_ms"] > 0
    # 3 of 4 required skills = 41.25 points, junior role = 10 points, plus a little text similarity
    assert data["breakdown"]["mandatory"] == 41.25 and data["breakdown"]["experience"] == 10.0
    assert sum(data["breakdown"].values()) == pytest.approx(data["score"], abs=0.011)


def test_related_skill_is_reported_as_partial_not_matched(client):
    data = client.post(URL, json=body(candidate_resume="Built Python and Flask services.")).json()
    assert data["matched_required"] == ["python"]
    assert data["partial_required"] == [{"skill": "fastapi", "via": "flask", "credit": 0.5}]
    assert data["missing_required"] == ["docker", "sql"]


def test_unrecognized_skills_are_listed(client):
    data = client.post(URL, json=body(required_skills=["Python", "Underwater Welding"])).json()
    assert data["unrecognized_skills"] == ["Underwater Welding"]
    assert data["matched_required"] == ["python"] and data["missing_required"] == []


def test_whole_number_years_and_omitted_preferred_skills_are_accepted(client):
    payload = body(candidate_years_exp=2)
    del payload["preferred_skills"]
    assert client.post(URL, json=payload).status_code == 200


# ---------- 422 validation ----------

@pytest.mark.parametrize("changes, field", [
    ({"candidate_years_exp": "1.5"}, "candidate_years_exp"),
    ({"candidate_years_exp": True}, "candidate_years_exp"),
    ({"candidate_years_exp": -1}, "candidate_years_exp"),
    ({"candidate_years_exp": 61}, "candidate_years_exp"),
    ({"candidate_resume": ""}, "candidate_resume"),
    ({"candidate_resume": "   \n "}, "candidate_resume"),
    ({"candidate_resume": None}, "candidate_resume"),
    ({"candidate_resume": "x" * (MAX_RESUME_CHARS + 1)}, "candidate_resume"),
    ({"job_title": 42}, "job_title"),
    ({"required_skills": []}, "required_skills"),
    ({"required_skills": "python"}, "required_skills"),
    ({"required_skills": ["python", 3]}, "required_skills"),
    ({"required_skills": ["python", "  "]}, "required_skills"),
    ({"required_skills": ["python"] * (MAX_SKILLS + 1)}, "required_skills"),
    ({"required_skills": ["Underwater Welding"]}, "required_skills"),
    ({"preferred_skills": ["redis"] * (MAX_SKILLS + 1)}, "preferred_skills"),
    ({"preferred_skills": ["x" * 101]}, "preferred_skills"),
    ({"gender": "female"}, "gender"),
])
def test_invalid_values_return_422_and_name_the_field(client, changes, field):
    response = client.post(URL, json=body(**changes))
    data = response.json()
    assert response.status_code == 422
    assert data["detail"][0]["loc"][:2] == ["body", field]
    assert set(data["detail"][0]) == {"loc", "msg", "type"}
    assert data["request_id"].startswith("req_")


@pytest.mark.parametrize("field", ["candidate_resume", "candidate_years_exp", "job_title", "required_skills"])
def test_missing_required_field_returns_422(client, field):
    payload = body()
    del payload[field]
    response = client.post(URL, json=payload)
    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "missing"


@pytest.mark.parametrize("raw", ["", "{not json", "[]", json.dumps(EXAMPLE_REQUEST).replace("1.5", "NaN")])
def test_malformed_json_returns_422_not_500(client, raw):
    response = client.post(URL, content=raw, headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_inputs_exactly_at_the_limits_are_accepted(client):
    payload = body(candidate_resume="x" * MAX_RESUME_CHARS, required_skills=["python"] * MAX_SKILLS,
                   preferred_skills=["redis"] * MAX_SKILLS)
    assert client.post(URL, json=payload).status_code == 200


# ---------- Startup, request IDs and privacy ----------

def test_model_is_loaded_once_and_never_fitted(monkeypatch):
    loads = []
    original = main.load_matcher
    monkeypatch.setattr(main, "load_matcher", lambda: loads.append(1) or original())

    def no_fit(*_):
        raise AssertionError("fit() was called while serving")

    monkeypatch.setattr(HybridMatcher, "fit", no_fit)
    with TestClient(main.app) as fresh_client:
        for _ in range(5):
            assert fresh_client.post(URL, json=body()).status_code == 200
    assert len(loads) == 1


def test_every_response_has_its_own_request_id(client):
    responses = [client.post(URL, json=body()) for _ in range(5)]
    ids = [r.json()["request_id"] for r in responses]
    assert len(set(ids)) == 5
    assert ids == [r.headers["X-Request-ID"] for r in responses]


def test_resume_text_is_never_logged_or_sent_back(client, caplog):
    secret = "secretphone03001234567"
    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        good = client.post(URL, json=body(candidate_resume=f"Python developer {secret}"))
        bad = client.post(URL, json=body(candidate_resume=secret + "x" * MAX_RESUME_CHARS))
    assert (good.status_code, bad.status_code) == (200, 422)
    assert secret not in good.text + bad.text + caplog.text
    assert good.json()["request_id"] in caplog.text


# ---------- Saved text model ----------

def test_saved_text_model_matches_the_benchmarked_model():
    saved, fitted = HybridMatcher.from_config().load_text_model(), HybridMatcher.from_config().fit(tfidf_corpus())
    assert saved._vectorizer.vocabulary == fitted._vectorizer.vocabulary_, "run scripts/build_text_model.py"
    assert saved._vectorizer.idf_ == pytest.approx(fitted._vectorizer.idf_)


def test_text_model_from_another_version_is_rejected(tmp_path):
    path = tmp_path / "tfidf.json"
    path.write_text(json.dumps({"model_version": "old", "idf": {"python": 1.0}}), encoding="utf-8")
    with pytest.raises(ValueError, match="build_text_model"):
        HybridMatcher.from_config().load_text_model(path)


def test_parallel_scoring_gives_the_same_results():
    matcher = main.load_matcher()
    job = JobPosting(job_id="J", title="Junior Backend Developer", required_skills=("Python", "SQL"))
    people = [CandidateProfile(candidate_id=str(i), resume_text=text, years_exp=1)
              for i, text in enumerate(["Python APIs", "SQL reports", "Python and SQL", "Java"] * 25)]
    expected = [matcher.score(job, p) for p in people]
    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(lambda p: matcher.score(job, p), people)) == expected


# ---------- Hostile input and docs ----------

@pytest.mark.parametrize("pattern", ["C, ", "react ", "C,\ufdfa ", "C" + " " * 40])
def test_hostile_resume_cannot_stall_the_service(client, pattern):
    resume = (pattern * MAX_RESUME_CHARS)[:MAX_RESUME_CHARS]
    started = time.perf_counter()
    assert client.post(URL, json=body(candidate_resume=resume)).status_code == 200
    assert time.perf_counter() - started < 3.0  # about 0.1 s now, up to 64 s before the fix


def test_openapi_docs_and_sample_file_use_a_working_example(client):
    schema = client.get("/openapi.json").json()
    assert {"/healthz", "/api/v1/match"} <= set(schema["paths"])
    assert schema["components"]["schemas"]["MatchRequest"]["examples"] == [EXAMPLE_REQUEST]
    assert client.get("/docs").status_code == 200
    sample = json.loads((REPO_ROOT / "examples" / "match_request.json").read_text(encoding="utf-8"))
    assert sample == EXAMPLE_REQUEST
