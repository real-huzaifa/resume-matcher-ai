"""Request and response contract for the matching API."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from matcher.ranking.models import PartialMatch, ScoreBreakdown

MAX_SKILLS = 100
MAX_RESUME_CHARS = 50_000

SkillName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
JobTitle = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
ResumeText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_RESUME_CHARS)]

EXAMPLE_REQUEST = {
    "candidate_resume": "BSCS grad skilled in Python, SQL, FastAPI and Git. Built and deployed a REST API "
                        "for a clinic booking project.",
    "candidate_years_exp": 1.5,
    "job_title": "Junior AI Engineer",
    "required_skills": ["python", "fastapi", "sql", "docker"],
    "preferred_skills": ["pytest", "redis"],
}


class MatchRequest(BaseModel):
    """Strict on purpose: "1.5" is not a number, and unknown fields such as gender are rejected."""

    model_config = ConfigDict(strict=True, extra="forbid", json_schema_extra={"examples": [EXAMPLE_REQUEST]})

    candidate_resume: ResumeText = Field(description="Plain resume text, up to 50,000 characters")
    candidate_years_exp: float = Field(ge=0, le=60, allow_inf_nan=False, description="Years of work experience")
    job_title: JobTitle = Field(description="Also sets the minimum years: junior 0, senior 5, otherwise 2")
    required_skills: list[SkillName] = Field(min_length=1, max_length=MAX_SKILLS)
    preferred_skills: list[SkillName] = Field(default_factory=list, max_length=MAX_SKILLS)


class MatchResponse(BaseModel):
    """Each recognised job skill is in exactly one of matched, partial or missing."""

    score: float = Field(ge=0, le=100)
    matched_required: list[str]
    partial_required: list[PartialMatch] = Field(description="Covered by a related skill for half credit")
    missing_required: list[str]
    matched_preferred: list[str]
    partial_preferred: list[PartialMatch]
    missing_preferred: list[str]
    breakdown: ScoreBreakdown = Field(description="Points per component, adding up to the score")
    cap_applied: bool = Field(description="True when under 50% of required skills lowered the score to 55")
    unrecognized_skills: list[str] = Field(description="Job skills missing from the taxonomy, not scored")
    model_version: str
    latency_ms: float
    request_id: str


class HealthResponse(BaseModel):
    status: str
    model_version: str


class ErrorItem(BaseModel):
    loc: list[str | int]
    msg: str
    type: str


class ErrorResponse(BaseModel):
    detail: list[ErrorItem]
    request_id: str
