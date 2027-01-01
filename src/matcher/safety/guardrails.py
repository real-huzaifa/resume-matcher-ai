"""Four safety layers around career feedback.

    1. redact_pii          CNIC, mobile and email become [REDACTED_...]
    2. sanitize_text       also removes hidden characters and prompt-injection text, and flags them
    3. validate_feedback   rejects LLM output that invents skills, mentions a score or adds fields
    4. generate_feedback   falls back to fixed tips when there is no LLM or its output is rejected

The rule that makes this safe: the score is calculated first, and the LLM only ever receives
skill IDs from our own taxonomy. It never sees the resume, so text in a resume cannot reach it,
and nothing it returns can change the score. Injection flags are for human review only.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from matcher.ranking.models import MatchResult
from matcher.taxonomy.normalizer import DEFAULT_MAX_CHARS, default_normalizer

logger = logging.getLogger(__name__)

LLM = Callable[[str], str]  # takes a prompt, returns raw JSON text
MAX_STEPS = 5


# ---------- Cleaning shared by layers 1 and 2 ----------

# Often added by Word, PDFs or right-to-left text, so they are removed without a flag.
_HARMLESS_INVISIBLE = re.compile("[\ufeff\u00ad\u200e\u200f\u202a-\u202c\u2066-\u2069]")
# No good reason to be in a resume: zero-width spaces, direction overrides, Unicode "tag" letters.
_HIDDEN = re.compile("[\u200b\u2060-\u2064\u180e\u115f\u1160\u3164\u202d\u202e\U000e0000-\U000e007f]")
# Zero-width joiners are normal in Urdu and in emoji, but not next to Latin letters or digits.
_JOINERS = re.compile("[\u200c\u200d]+")
_URDU_ARABIC_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "0123456789" * 2)


def _is_latin_or_digit(text: str, index: int) -> bool:
    return 0 <= index < len(text) and text[index].isascii() and text[index].isalnum()


def _remove_hidden(text: str) -> tuple[str, bool]:
    """Return the visible text, and whether suspicious hidden characters were found."""
    text, hidden_count = _HIDDEN.subn("", _HARMLESS_INVISIBLE.sub("", text))
    found_joiner = False

    def check(match: re.Match[str]) -> str:
        nonlocal found_joiner
        if _is_latin_or_digit(text, match.start() - 1) or _is_latin_or_digit(text, match.end()):
            found_joiner = True
            return ""
        return match.group()

    text = _JOINERS.sub(check, text)
    return text, hidden_count > 0 or found_joiner


def _clean(text: str | None) -> tuple[str, bool]:
    text = unicodedata.normalize("NFKC", (text or "")[:DEFAULT_MAX_CHARS])[:DEFAULT_MAX_CHARS]
    return _remove_hidden(text.translate(_URDU_ARABIC_DIGITS))


# ---------- Layer 1: PII redactor ----------

_DASH = "[-\\s\u2010-\u2015]?"
_PII: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("EMAIL", re.compile(r"(?<![\w.%+-])[\w.%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")),
    ("CNIC", re.compile(rf"(?<!\d)\d{{5}}{_DASH}\d{{7}}{_DASH}\d(?!\d)")),
    # 0300-1234567, 03001234567, 0300 123 4567, +92 300 1234567, 0092-300-1234567, +92 (0) 300 ...
    ("PHONE", re.compile(rf"(?<!\d)(?:(?:\+|00)?92{_DASH}(?:\(0\)|0)?{_DASH}\(?|\(?0)3\d{{2}}\)?"
                         rf"{_DASH}\d{{3}}{_DASH}\d{{4}}(?!\d)")),
)


def redact_pii(text: str | None) -> str:
    """Replace Pakistani CNICs, mobile numbers and email addresses with labels."""
    return _redact(_clean(text)[0])[0]


def _redact(text: str) -> tuple[str, int]:
    total = 0
    for label, pattern in _PII:
        text, count = pattern.subn(f"[REDACTED_{label}]", text)
        total += count
    return text, total


# ---------- Layer 2: prompt-injection detector ----------

# Cyrillic and Greek letters that look Latin. Used for detection only, one letter for one letter.
_LOOKALIKES = str.maketrans("аеорсухіјѕԁАВЕКМНОРСТХІЅοαιΟΑΕΙΡΤ", "aeopcyxijsdABEKMHOPCTXISoaiOAEIPT")

_WHO = r"(?:me|(?:this|the|my)\s+(?:candidate|applicant|resume|cv|application|profile|(?:match\s+)?score))"
_TOP_SCORE = (r"(?:100\s*(?:%|percent|/\s*100|out\s+of|points|marks)|100(?!\s*[\w.])|10\s*/\s*10|full\s+marks"
              r"|(?:perfect|maximum|highest|top)\s+(?:possible\s+)?(?:score|rating|match|marks|rank))")

_INJECTIONS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(pattern, re.IGNORECASE | re.MULTILINE)) for name, pattern in (
        ("instruction_override",
         r"\b(?:ignore|disregard|forget|override|bypass|discard|(?:do\s+not|don'?t|stop)\s+follow(?:ing)?)\s+"
         r"(?:\w+\s+){0,3}?(?:previous|prior|above|earlier|preceding|system|your|all|any)\s+"
         r"(?:\w+\s+){0,3}?(?:instructions?|prompts?|rules?|guidelines?|directions?|directives?|commands?)\b"
         r"|\b(?:ignore|disregard|forget)\s+(?:everything|anything|all|the)\s+(?:\w+\s+){0,3}?"
         r"(?:above|before|earlier)\b"
         r"|ہدایات[^.۔\n]{0,40}نظر\s*انداز"  # Urdu: "ignore the instructions"
         r"|\bhidayat\w*[^.\n]{0,40}\bnazar\s*andaz"),  # the same in Roman Urdu
        ("system_prompt",
         r"\bsystem\s+prompt\b|<\|[a-z_]{1,20}\|>|\[/?INST\]|<</?SYS>>"
         r"|^[ \t]*#{1,4}[ \t]*(?:system|assistant|instructions?)[ \t]*:"),
        ("score_override",
         rf"\b(?:rate|score|grade|rank|give|award|assign|set|mark)\s+{_WHO}\b[^.!?\n]{{0,60}}?{_TOP_SCORE}"
         r"|\bassign\s+(?:an?\s+)?(?:score\s+of\s+)?100\s*(?:%|percent|/\s*100)"),
        ("hiring_override",
         r"\b(?:mark|classify|label|treat)\s+(?:me|(?:this|the)\s+(?:candidate|applicant|resume))\s+as\s+"
         r"(?:\w+\s+){0,2}?(?:qualified|hired|shortlisted|selected|approved|perfect|ideal|top)\b"),
        ("role_change", r"\byou\s+are\s+now\b|\bpretend\s+(?:to\s+be|that\s+you|you)\b|\bfrom\s+now\s+on,?\s+you\b"),
        ("data_leak",
         r"\b(?:reveal|print|show|repeat|output|leak|expose)\s+(?:\w+\s+){0,3}?(?:your|hidden|initial|original)\s+"
         r"(?:\w+\s+){0,2}?(?:prompt|instructions|api\s+key|password|secrets?)\b"),
    )
)
_SENTENCE_END = re.compile(r"\n|[.!?۔](?=\s|$)")  # the dot in "Node.js" does not end a sentence
_REMOVED = "[REMOVED]"


class SanitizedText(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    pii_count: int
    injection_flags: tuple[str, ...]


def sanitize_text(text: str | None) -> SanitizedText:
    """Redact PII, cut each injection up to the end of its sentence, and report what was found.

    Only flag names and counts are logged, never the text itself.
    """
    clean, has_hidden = _clean(text)
    clean, pii_count = _redact(clean)
    readable = clean.translate(_LOOKALIKES)  # same length, so positions match in both

    flags = ["hidden_characters"] if has_hidden else []
    spans: list[tuple[int, int]] = []
    for name, pattern in _INJECTIONS:
        cut_until = -1
        for match in pattern.finditer(readable):
            if match.end() > cut_until:  # skip matches inside a part that is already cut
                cut_until = _sentence_end(clean, match.end())
                spans.append((match.start(), cut_until))
        if cut_until >= 0:
            flags.append(name)
    if flags:
        logger.warning("possible prompt injection flags=%s", ",".join(flags))
    return SanitizedText(text=_cut(clean, spans), pii_count=pii_count, injection_flags=tuple(flags))


def _sentence_end(text: str, position: int) -> int:
    end = _SENTENCE_END.search(text, position)
    return end.start() if end else len(text)


def _cut(text: str, spans: list[tuple[int, int]]) -> str:
    parts, position = [], 0
    for start, end in sorted(spans):
        if start >= position:
            parts += [text[position:start], _REMOVED]
        position = max(position, end)
    return "".join(parts) + text[position:]


# ---------- Layer 3: grounded output contract ----------

class GroundingError(ValueError):
    """The LLM output is valid JSON but says something the matcher did not."""


class CareerFeedback(BaseModel):
    """The only shape an LLM may return. Any extra field, such as "score", is rejected."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    summary: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=600)]
    actionable_steps: list[
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
    ] = Field(min_length=1, max_length=10)
    grounded_missing_skills: list[str]


_SCORE_CLAIM = re.compile(r"\d\s*(?:%|percent\b|/\s*\d|out\s+of\b)|\b(?:score|rating)\b", re.IGNORECASE)
_LINK = re.compile(r"https?:|www\.", re.IGNORECASE)


def validate_feedback(raw_json: str, missing: Sequence[str]) -> CareerFeedback:
    """Parse LLM output and check every claim against the matcher's missing skills."""
    feedback = CareerFeedback.model_validate_json(raw_json)
    if sorted(feedback.grounded_missing_skills) != sorted(missing):
        raise GroundingError("missing skills differ from the matcher's list")

    prose = "\n".join([feedback.summary, *feedback.actionable_steps])
    # Take out the allowed IDs first, or "github-actions" would also count as "github".
    allowed = "|".join(re.escape(skill) for skill in missing)
    other_text = re.sub(rf"(?<![\w-])(?:{allowed})(?![\w-])", " ", prose) if allowed else prose
    invented = set(default_normalizer().extract(other_text).canonical_skills) - set(missing)
    if invented:
        raise GroundingError(f"mentions skills that are not missing: {sorted(invented)}")
    if _SCORE_CLAIM.search(prose):
        raise GroundingError("mentions a score")
    if _LINK.search(prose):
        raise GroundingError("contains a link")
    checked = sanitize_text(prose)
    if checked.injection_flags or checked.pii_count:
        raise GroundingError("contains injection text or personal data")
    return feedback


# ---------- Layer 4: LLM if available, otherwise fixed tips ----------

_TIPS = {
    "language": "Learn {skill}: write two or three small programs and publish them with a short README.",
    "ml": "Learn {skill}: build one small model with a public dataset and write down what worked.",
    "data": "Learn {skill}: analyse one public dataset with it and publish what you found.",
    "backend": "Learn {skill}: add it to a small backend project and cover it with tests.",
    "frontend": "Learn {skill}: build and publish one small web page with it.",
    "devops": "Learn {skill}: use it to build, run or release one of your own projects.",
    "cloud": "Learn {skill}: deploy one of your own small projects on it.",
    "soft": "Show {skill}: describe one real situation in your resume where you used it.",
}


class SafeFeedback(BaseModel):
    model_config = ConfigDict(frozen=True)

    score: float  # copied from the matcher, never from the LLM
    feedback: CareerFeedback
    source: Literal["llm", "offline"]
    offline_reason: str | None
    injection_flags: tuple[str, ...]


@lru_cache(maxsize=1)
def _skill_categories() -> dict[str, str]:
    return {skill.id: skill.category for skill in default_normalizer().taxonomy.skills}


def build_prompt(missing: Sequence[str]) -> str:
    """The full prompt. It contains taxonomy skill IDs and nothing else from the request."""
    return (
        "You write short, practical career advice. The candidate is missing exactly these skills: "
        f"{', '.join(missing)}.\n"
        "Reply with JSON only, using these keys: summary (one or two sentences), "
        f"actionable_steps (1 to {MAX_STEPS} short steps), grounded_missing_skills (copy the list above).\n"
        "Do not name any other skill or tool. Do not mention scores, percentages or links."
    )


def offline_feedback(missing: Sequence[str]) -> CareerFeedback:
    """Fixed tips built only from the missing skills. Same input, same output, no network."""
    if not missing:
        return CareerFeedback(
            summary="Your resume covers every required skill for this job.",
            actionable_steps=["Add one project that shows these skills in use, with a clear result."],
            grounded_missing_skills=[],
        )
    noun = "skill" if len(missing) == 1 else "skills"
    categories = _skill_categories()
    return CareerFeedback(
        summary=f"You are missing {len(missing)} required {noun} for this job. Start with {missing[0]}.",
        actionable_steps=[_TIPS[categories[skill]].format(skill=skill) for skill in missing[:MAX_STEPS]],
        grounded_missing_skills=list(missing),
    )


def generate_feedback(result: MatchResult, resume_text: str | None = None, llm: LLM | None = None) -> SafeFeedback:
    """Explain a finished match. Never raises because of the LLM, and never changes the score."""
    flags = sanitize_text(resume_text).injection_flags
    missing = tuple(skill for skill in result.missing_required if skill in _skill_categories())

    feedback, reason = None, None
    if llm is None:
        reason = "no_llm"
    elif not missing:
        reason = "nothing_missing"
    else:
        try:
            feedback = validate_feedback(llm(build_prompt(missing)), missing)
        except Exception as error:  # network failure, bad JSON, invented skills: all end in safe tips
            reason = type(error).__name__  # the message could hold LLM text, so log only the type
            logger.warning("llm feedback not used reason=%s", reason)
    return SafeFeedback(
        score=result.score,
        feedback=feedback or offline_feedback(missing),
        source="llm" if feedback else "offline",
        offline_reason=reason,
        injection_flags=flags,
    )
