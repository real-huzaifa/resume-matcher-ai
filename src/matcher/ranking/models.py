"""Typed config, inputs and output for the hybrid matcher."""

from __future__ import annotations

import math
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

Fraction = Annotated[float, Field(ge=0.0, le=1.0)]


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# ---------- Config (config/ranking.json) ----------

class Weights(_Strict):
    mandatory: Fraction
    preferred: Fraction
    text_similarity: Fraction
    experience: Fraction

    @model_validator(mode="after")
    def _sum_to_one(self) -> Weights:
        total = sum(self.model_dump().values())
        if not math.isclose(total, 1.0, abs_tol=1e-9):
            raise ValueError(f"weights must sum to 1.0, got {total}")
        return self


class MandatoryCap(_Strict):
    min_coverage: Fraction
    max_score: float = Field(ge=0.0, le=100.0)


class ExperienceRule(_Strict):
    years_to_zero: float = Field(gt=0.0)
    default_min_years: float = Field(ge=0.0)
    min_years_by_title_word: dict[str, float]


class RelatedSkills(_Strict):
    credit: Fraction
    map: dict[str, tuple[str, ...]]


class TfidfSettings(_Strict):
    ngram_range: tuple[int, int]
    sublinear_tf: bool


class RankingConfig(_Strict):
    model_version: str
    weights: Weights
    mandatory_cap: MandatoryCap
    experience: ExperienceRule
    related_skills: RelatedSkills
    tfidf: TfidfSettings
    masked_terms: tuple[str, ...] = ()


# ---------- Inputs ----------
# Unknown fields are ignored on purpose: a candidate's name, city, gender or university is
# dropped here and can never reach the score.

class JobPosting(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    job_id: str
    title: str
    description: str = ""
    required_skills: tuple[str, ...] = ()
    preferred_skills: tuple[str, ...] = ()
    min_years: float | None = Field(default=None, ge=0.0)


class CandidateProfile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    candidate_id: str
    years_exp: float = Field(default=0.0, ge=0.0)
    raw_skills: str = ""
    resume_text: str = ""


# ---------- Output ----------

class PartialMatch(_Strict):
    """A skill the candidate lacks but partly covers with a related one."""

    skill: str
    via: str
    credit: Fraction


class ScoreBreakdown(_Strict):
    """Points per component. They add up to the final score."""

    mandatory: float
    preferred: float
    text_similarity: float
    experience: float
    cap_penalty: float  # zero or negative


class MatchResult(_Strict):
    job_id: str
    candidate_id: str
    score: float = Field(ge=0.0, le=100.0)
    breakdown: ScoreBreakdown
    mandatory_coverage: Fraction
    cap_applied: bool
    matched_required: tuple[str, ...]
    partial_required: tuple[PartialMatch, ...]
    missing_required: tuple[str, ...]
    matched_preferred: tuple[str, ...]
    partial_preferred: tuple[PartialMatch, ...]
    missing_preferred: tuple[str, ...]
    unmapped_job_skills: tuple[str, ...]
    model_version: str
