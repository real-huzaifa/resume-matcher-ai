"""Skill normalizer: finds skill mentions in messy text and maps them to canonical IDs.

    >>> extract_skills("NodeJS, Vue 3, C++, sklearn")
    {'canonical_skills': ['cpp', 'nodejs', 'scikit-learn', 'vue'],
     'matched_aliases': ['NodeJS', 'Vue 3', 'C++', 'sklearn']}

How a mention is found:
    1. All aliases are joined into one regex, longest first, so "C++" wins over "C"
       and "React Native" wins over "React".
    2. Safe boundaries replace \\b, which treats "+", "#" and "." as word breaks:
       a match may not touch a letter, digit, "_", "+" or "#" on either side, and may
       not follow a ".". A "." after a match is fine only when it ends a sentence, so
       "I use Python." matches while "Node" inside "Node.js" does not.
    3. Short or ambiguous aliases then pass a context check (see SkillEntry in models.py).
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from matcher.taxonomy.models import ExtractionResult, Taxonomy, alias_key

DEFAULT_TAXONOMY_PATH = Path(__file__).resolve().parents[3] / "data" / "taxonomy.json"
DEFAULT_MAX_CHARS = 50_000  # longer input is cut, so one huge resume cannot slow the service

_BEFORE = r"(?<![\w+#.])"
_AFTER = r"(?![\w+#]|\.\w)"

# Characters that separate items in a skills list. \u2022 \u00b7 \u25aa are bullet signs.
_HARD_BEFORE = frozenset(",;|/(:[\n\u2022\u00b7\u25aa")
_HARD_AFTER = frozenset(",;|/)]\n")
_CONNECTOR_BEFORE = re.compile(r"(?:^|\s)(?:and|or|&)$", re.IGNORECASE)
_CONNECTOR_AFTER = re.compile(r"(?:and|or|&)\s", re.IGNORECASE)
_LAST_WORD = re.compile(r"([A-Za-z]+)\W*$")
_SPACES = re.compile(r"[ \t]+")

# Context checks read only this many characters around a match. Reading the whole text for
# every match made a hostile 50,000-character resume take a minute instead of milliseconds.
_CONTEXT_CHARS = 64

Kind = Literal["any", "exact", "list_only"]
Side = Literal["edge", "hard", "soft", "none"]


@dataclass(frozen=True)
class _AliasRule:
    skill_id: str
    kind: Kind
    form: str  # the alias exactly as written in the taxonomy


def load_taxonomy(path: str | Path = DEFAULT_TAXONOMY_PATH) -> Taxonomy:
    with open(path, encoding="utf-8") as f:
        return Taxonomy.model_validate(json.load(f))


def _clean_text(text: str) -> str:
    # NFKC turns full-width characters such as "Ｃ＃" into "C#"; U+266F is the music sharp sign.
    text = unicodedata.normalize("NFKC", text).replace("\u266f", "#")
    return _SPACES.sub(" ", text.replace("\r\n", "\n").replace("\r", "\n"))


def _alias_pattern(alias: str) -> str:
    # Escape regex symbols, and let each space in the alias match any run of whitespace.
    return r"\s+".join(re.escape(part) for part in alias.split(" "))


def _side_before(text: str, start: int) -> Side:
    before = text[max(0, start - _CONTEXT_CHARS):start].rstrip(" ")
    if not before:
        return "edge"
    if before[-1] in _HARD_BEFORE:
        return "hard"
    if before[-1] in "-*" and (len(before) == 1 or before[-2] == "\n"):
        return "hard"  # a "-" or "*" bullet at the start of a line
    if _CONNECTOR_BEFORE.search(before):
        return "soft"
    return "none"


def _side_after(text: str, end: int) -> Side:
    after = text[end:end + _CONTEXT_CHARS].lstrip(" ")
    if not after:
        return "edge"
    if after[0] in _HARD_AFTER:
        return "hard"
    if after[0] == "." and (len(after) == 1 or after[1].isspace()):
        return "hard"  # end of a sentence
    if _CONNECTOR_AFTER.match(after):
        return "soft"
    return "none"


def _is_list_item(text: str, start: int, end: int) -> bool:
    """True when the mention stands alone in a list, e.g. "Python, R, SQL" or "Python and R"."""
    before, after = _side_before(text, start), _side_after(text, end)
    if before in ("edge", "hard") and after in ("edge", "hard"):
        return True
    # One "and"/"or" is fine when the other side is a real separator ("Python, R and SQL").
    return (before == "hard" and after == "soft") or (before == "soft" and after in ("edge", "hard"))


class SkillNormalizer:
    """Compiles a taxonomy once and extracts canonical skills from any text."""

    def __init__(self, taxonomy: Taxonomy, max_chars: int = DEFAULT_MAX_CHARS) -> None:
        self.taxonomy = taxonomy
        self.max_chars = max_chars
        self._rules: dict[str, _AliasRule] = {}
        for skill in taxonomy.skills:
            groups: tuple[tuple[Kind, tuple[str, ...]], ...] = (
                ("any", skill.aliases),
                ("exact", skill.exact_case),
                ("list_only", skill.list_only),
            )
            for kind, aliases in groups:
                for alias in aliases:
                    self._rules[alias_key(alias)] = _AliasRule(skill.id, kind, alias)

        ordered = sorted(self._rules.values(), key=lambda r: (-len(r.form), r.form.lower()))
        alternation = "|".join(_alias_pattern(rule.form) for rule in ordered)
        self._pattern = re.compile(f"{_BEFORE}(?:{alternation}){_AFTER}", re.IGNORECASE)
        self._blocked_prefixes = frozenset(w.lower() for w in taxonomy.list_only_blocked_prefixes)

    def extract(self, text: str | None) -> ExtractionResult:
        if text is None:  # a missing resume field is normal input, not an error
            text = ""
        if not isinstance(text, str):
            raise TypeError(f"text must be a str or None, not {type(text).__name__}")
        text = _clean_text(text[: self.max_chars])[: self.max_chars]  # NFKC can lengthen text

        skills: set[str] = set()
        matched: list[str] = []
        for match in self._pattern.finditer(text):
            raw = " ".join(match.group().split())
            rule = self._rules.get(raw.lower())
            if rule is None or not self._accept(rule, raw, text, match.start(), match.end()):
                continue
            skills.add(rule.skill_id)
            if raw not in matched:
                matched.append(raw)
        return ExtractionResult(canonical_skills=sorted(skills), matched_aliases=matched)

    def _accept(self, rule: _AliasRule, raw: str, text: str, start: int, end: int) -> bool:
        if rule.kind == "any":
            return True
        written_exactly = raw == rule.form
        if rule.kind == "exact":
            return written_exactly or _is_list_item(text, start, end)
        # list_only: exact case, inside a list, and not a label like "Grade: C"
        if not written_exactly or self._has_blocked_prefix(text, start):
            return False
        return _is_list_item(text, start, end)

    def _has_blocked_prefix(self, text: str, start: int) -> bool:
        last = _LAST_WORD.search(text[max(0, start - _CONTEXT_CHARS):start])
        return last is not None and last.group(1).lower() in self._blocked_prefixes


@lru_cache(maxsize=1)
def default_normalizer() -> SkillNormalizer:
    return SkillNormalizer(load_taxonomy())


def extract_skills(text: str | None) -> dict[str, list[str]]:
    """Return {"canonical_skills": [...sorted unique IDs], "matched_aliases": [...raw mentions]}.

    matched_aliases keeps each distinct spelling once, in the order it first appears.
    """
    return default_normalizer().extract(text).model_dump()
