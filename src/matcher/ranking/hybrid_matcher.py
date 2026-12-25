"""Hybrid matcher: canonical skill coverage + TF-IDF text similarity + experience fit.

    score = 100 * (0.55 * mandatory + 0.20 * preferred + 0.15 * text_similarity + 0.10 * experience)
    if mandatory coverage < 0.50, the score is capped at 55

The weights, the cap and the related-skill map all live in config/ranking.json.

    matcher = HybridMatcher.from_config().load_text_model()   # or .fit(corpus)
    results = matcher.rank(job, candidates)     # best first, each with a full explanation
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from matcher.ranking.models import (
    CandidateProfile,
    JobPosting,
    MatchResult,
    PartialMatch,
    RankingConfig,
    ScoreBreakdown,
)
from matcher.taxonomy.normalizer import SkillNormalizer, default_normalizer

_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = _ROOT / "config" / "ranking.json"
DEFAULT_TEXT_MODEL_PATH = _ROOT / "models" / "tfidf.json"

# Keeps "c++", "c#" and "node.js" whole, and drops a full stop at the end of a sentence.
_TOKEN_PATTERN = r"(?u)\b\w[\w+#.]*[\w+#]"


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> RankingConfig:
    with open(path, encoding="utf-8") as f:
        return RankingConfig.model_validate(json.load(f))


@dataclass(frozen=True)
class _Coverage:
    """How well a candidate covers one list of job skills."""

    value: float
    matched: tuple[str, ...]
    partial: tuple[PartialMatch, ...]
    missing: tuple[str, ...]


class HybridMatcher:
    def __init__(self, config: RankingConfig, normalizer: SkillNormalizer | None = None) -> None:
        self.config = config
        self.normalizer = normalizer or default_normalizer()
        self._vectorizer: TfidfVectorizer | None = None

    @classmethod
    def from_config(cls, path: str | Path = DEFAULT_CONFIG_PATH) -> HybridMatcher:
        return cls(load_config(path))

    def fit(self, documents: Iterable[str]) -> HybridMatcher:
        """Learn TF-IDF vocabulary and word weights. No labels are used."""
        self._vectorizer = self._new_vectorizer().fit(documents)
        return self

    def _new_vectorizer(self, vocabulary: dict[str, int] | None = None) -> TfidfVectorizer:
        return TfidfVectorizer(
            ngram_range=self.config.tfidf.ngram_range,
            sublinear_tf=self.config.tfidf.sublinear_tf,
            stop_words=sorted(ENGLISH_STOP_WORDS.union(self.config.masked_terms)),
            token_pattern=_TOKEN_PATTERN,
            vocabulary=vocabulary,
        )

    # ---------- Saved text model: plain JSON, because loading a pickle can run hidden code ----------

    def save_text_model(self, path: str | Path = DEFAULT_TEXT_MODEL_PATH) -> None:
        if self._vectorizer is None:
            raise RuntimeError("call fit() before saving the text model")
        terms = sorted(self._vectorizer.vocabulary_, key=self._vectorizer.vocabulary_.get)
        idf = dict(zip(terms, self._vectorizer.idf_.tolist(), strict=True))
        text = json.dumps({"model_version": self.config.model_version, "idf": idf}, indent=0) + "\n"
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(text.encode("utf-8"))

    def load_text_model(self, path: str | Path = DEFAULT_TEXT_MODEL_PATH) -> HybridMatcher:
        saved = json.loads(Path(path).read_text(encoding="utf-8"))
        if saved["model_version"] != self.config.model_version:
            raise ValueError(f"text model is {saved['model_version']!r} but the config is "
                             f"{self.config.model_version!r}: run scripts/build_text_model.py")
        vectorizer = self._new_vectorizer({term: i for i, term in enumerate(saved["idf"])})
        vectorizer.idf_ = np.array(list(saved["idf"].values()))
        self._vectorizer = vectorizer
        return self

    # ---------- Public scoring API ----------

    def score(self, job: JobPosting, candidate: CandidateProfile) -> MatchResult:
        return self.rank(job, [candidate])[0]

    def rank(self, job: JobPosting, candidates: Sequence[CandidateProfile]) -> list[MatchResult]:
        """Score every candidate for one job, best first. Ties are ordered by candidate_id."""
        if not candidates:
            return []
        required, unmapped_required = self._job_skills(job.required_skills)
        preferred, unmapped_preferred = self._job_skills(job.preferred_skills)
        preferred = tuple(s for s in preferred if s not in required)  # required wins
        unmapped = unmapped_required + unmapped_preferred
        similarities = self._text_similarities(job, candidates)
        results = [
            self._score_one(job, candidate, required, preferred, unmapped, float(similarity))
            for candidate, similarity in zip(candidates, similarities, strict=True)
        ]
        return sorted(results, key=lambda r: (-r.score, r.candidate_id))

    # ---------- Components, each between 0 and 1 ----------

    def _job_skills(self, items: Sequence[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Canonical IDs in posting order, plus the items the taxonomy does not know."""
        known: list[str] = []
        unmapped: list[str] = []
        for item in items:
            found = self.normalizer.extract(item).canonical_skills
            if not found:
                unmapped.append(item.strip())
            known.extend(skill for skill in found if skill not in known)
        return tuple(known), tuple(unmapped)

    def _candidate_skills(self, candidate: CandidateProfile) -> frozenset[str]:
        listed = self.normalizer.extract(candidate.raw_skills).canonical_skills
        in_text = self.normalizer.extract(candidate.resume_text).canonical_skills
        return frozenset(listed) | frozenset(in_text)

    def _coverage(self, wanted: tuple[str, ...], owned: frozenset[str]) -> _Coverage:
        matched: list[str] = []
        partial: list[PartialMatch] = []
        missing: list[str] = []
        credit = self.config.related_skills.credit
        for skill in wanted:
            related = self.config.related_skills.map.get(skill, ())
            via = next((r for r in related if r in owned), None)
            if skill in owned:
                matched.append(skill)
            elif via is not None and credit > 0:
                partial.append(PartialMatch(skill=skill, via=via, credit=credit))
            else:
                missing.append(skill)
        value = (len(matched) + credit * len(partial)) / len(wanted) if wanted else 0.0
        return _Coverage(value, tuple(matched), tuple(partial), tuple(missing))

    def _text_similarities(self, job: JobPosting, candidates: Sequence[CandidateProfile]) -> np.ndarray:
        if self._vectorizer is None:
            raise RuntimeError("call fit() or load_text_model() before scoring")
        limit = self.normalizer.max_chars
        job_vector = self._vectorizer.transform([job_text(job)[:limit]])
        resumes = self._vectorizer.transform([candidate_text(c)[:limit] for c in candidates])
        # Rows are L2-normalised, so the dot product is the cosine similarity.
        return np.clip((resumes @ job_vector.T).toarray().ravel(), 0.0, 1.0)

    def _min_years(self, job: JobPosting) -> float:
        if job.min_years is not None:
            return job.min_years
        words = set(re.findall(r"[a-z]+", job.title.lower()))
        by_word = self.config.experience.min_years_by_title_word
        return next((y for word, y in by_word.items() if word in words),
                    self.config.experience.default_min_years)

    def _experience(self, job: JobPosting, candidate: CandidateProfile) -> float:
        """1.0 at or above the minimum, falling to 0. Extra years earn nothing (no age proxy)."""
        gap = max(0.0, self._min_years(job) - candidate.years_exp)
        return max(0.0, 1.0 - gap / self.config.experience.years_to_zero)

    # ---------- Combine ----------

    def _score_one(self, job: JobPosting, candidate: CandidateProfile, required: tuple[str, ...],
                   preferred: tuple[str, ...], unmapped: tuple[str, ...], similarity: float) -> MatchResult:
        owned = self._candidate_skills(candidate)
        must, nice = self._coverage(required, owned), self._coverage(preferred, owned)
        values = {
            "mandatory": must.value,
            "preferred": nice.value,
            "text_similarity": similarity,
            "experience": self._experience(job, candidate),
        }
        weights = self.config.weights.model_dump()
        # A posting without required (or preferred) skills must not cost anyone points:
        # drop that component and rescale the others so 100 is still reachable.
        if not required:
            weights["mandatory"] = 0.0
        if not preferred:
            weights["preferred"] = 0.0
        total_weight = sum(weights.values())
        points = {k: round(100.0 * weights[k] / total_weight * values[k], 2) for k in values}

        raw_score = min(100.0, sum(points.values()))
        cap = self.config.mandatory_cap
        below_cap_line = bool(required) and must.value < cap.min_coverage
        score = min(raw_score, cap.max_score) if below_cap_line else raw_score
        return MatchResult(
            job_id=job.job_id,
            candidate_id=candidate.candidate_id,
            score=round(score, 2),
            breakdown=ScoreBreakdown(**points, cap_penalty=round(score - raw_score, 2)),
            mandatory_coverage=round(must.value, 4),
            cap_applied=score < raw_score,
            matched_required=must.matched,
            partial_required=must.partial,
            missing_required=must.missing,
            matched_preferred=nice.matched,
            partial_preferred=nice.partial,
            missing_preferred=nice.missing,
            unmapped_job_skills=unmapped,
            model_version=self.config.model_version,
        )


def job_text(job: JobPosting) -> str:
    return "\n".join([job.title, ", ".join(job.required_skills), ", ".join(job.preferred_skills), job.description])


def candidate_text(candidate: CandidateProfile) -> str:
    return f"{candidate.raw_skills}\n{candidate.resume_text}"
