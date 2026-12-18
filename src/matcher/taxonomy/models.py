"""Typed models for the skill taxonomy and for extraction results."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Category = Literal["language", "ml", "data", "backend", "frontend", "devops", "cloud", "soft"]


def alias_key(alias: str) -> str:
    """Lookup key for an alias: lower case, with runs of whitespace collapsed to one space."""
    return " ".join(alias.split()).lower()


class SkillEntry(BaseModel):
    """One canonical skill and every spelling that maps to it.

    aliases     match in any letter case ("sklearn", "SKLEARN").
    exact_case  match only as written ("React"), or in any case when they stand alone
                as an item in a skills list ("react, docker"). Used for skills that are
                also English words: react, rust, spark, excel, rest.
    list_only   match only as written AND only as an item in a skills list. Used for
                very short names that collide with ordinary text: Go, R, C, DL.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
    category: Category
    aliases: tuple[str, ...] = ()
    exact_case: tuple[str, ...] = ()
    list_only: tuple[str, ...] = ()

    @field_validator("aliases", "exact_case", "list_only")
    @classmethod
    def _no_stray_whitespace(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        for value in values:
            if not value or value != " ".join(value.split()):
                raise ValueError(f"alias {value!r} must be non-empty with single spaces only")
        return values

    @field_validator("aliases")
    @classmethod
    def _lower_case(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        upper = [v for v in values if v != v.lower()]
        if upper:
            raise ValueError(f"any-case aliases must be written in lower case: {upper}")
        return values

    @model_validator(mode="after")
    def _has_an_alias(self) -> SkillEntry:
        if not self.all_aliases():
            raise ValueError(f"skill {self.id!r} has no aliases")
        return self

    def all_aliases(self) -> tuple[str, ...]:
        return self.aliases + self.exact_case + self.list_only


class Taxonomy(BaseModel):
    """The whole taxonomy file. Validation fails loudly on duplicate IDs or aliases."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str
    list_only_blocked_prefixes: tuple[str, ...] = ()
    skills: tuple[SkillEntry, ...]

    @model_validator(mode="after")
    def _unique_ids_and_aliases(self) -> Taxonomy:
        seen_ids: set[str] = set()
        owner: dict[str, str] = {}
        for skill in self.skills:
            if skill.id in seen_ids:
                raise ValueError(f"duplicate skill id {skill.id!r}")
            seen_ids.add(skill.id)
            for alias in skill.all_aliases():
                key = alias_key(alias)
                if key in owner:
                    raise ValueError(f"alias {alias!r} is listed twice ({owner[key]!r} and {skill.id!r})")
                owner[key] = skill.id
        return self

    @property
    def alias_count(self) -> int:
        return sum(len(skill.all_aliases()) for skill in self.skills)


class ExtractionResult(BaseModel):
    """What extract_skills returns: unique sorted skill IDs and the raw text that matched."""

    model_config = ConfigDict(frozen=True)

    canonical_skills: list[str]
    matched_aliases: list[str]