"""Tests for the skill taxonomy and normalizer: precision traps first, then coverage and validation."""

import json
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from matcher.taxonomy import SkillNormalizer, Taxonomy, extract_skills, load_taxonomy

REPO_ROOT = Path(__file__).resolve().parents[1]


def skills(text: str) -> list[str]:
    return extract_skills(text)["canonical_skills"]


# ---------- The brief's examples ----------

def test_resume_and_job_spellings_normalize_to_the_same_skills():
    resume = extract_skills("NodeJS, Vue 3, C++, sklearn")
    job = extract_skills("Node.js, Vue.js, C++, scikit-learn")
    assert resume["canonical_skills"] == job["canonical_skills"] == ["cpp", "nodejs", "scikit-learn", "vue"]
    assert resume["matched_aliases"] == ["NodeJS", "Vue 3", "C++", "sklearn"]


def test_google_sheets_and_good_leadership_never_match_go():
    assert skills("Google Sheets & good leadership") == ["google-sheets", "leadership"]


# ---------- False-positive traps on short tokens ----------

@pytest.mark.parametrize("text, banned", [
    ("React developer", "r"),
    ("Head of R&D", "r"),
    ("Rs. 5000 paid to Mr. R. Khan", "r"),
    ("C-suite executives", "c"),
    ("Grade: C", "c"),
    ("Vitamin C", "c"),
    ("Objective-C", "c"),
    ("ready to go", "go"),
    ("Go-getter attitude", "go"),
    ("Let's Go!", "go"),
    ("Go to market strategy", "go"),
    ("OpenAI API and Thai food", "artificial-intelligence"),
    ("100 ml of water", "machine-learning"),
])
def test_short_tokens_do_not_match_ordinary_text(text, banned):
    assert banned not in skills(text)


@pytest.mark.parametrize("text, banned", [
    ("JavaScript developer", "java"),
    ("MySQL and NoSQL", "sql"),
    ("numpy arrays", "python"),
    ("C++ and C#", "c"),
    ("Node.js and Vue.js", "javascript"),
])
def test_aliases_never_match_inside_longer_words(text, banned):
    assert banned not in skills(text)


@pytest.mark.parametrize("text", [
    "react quickly to incidents",
    "rust-proof coating",
    "spark new ideas",
    "I excel at planning",
    "the rest of the team",
])
def test_english_words_are_not_skills_in_prose(text):
    assert skills(text) == []


# ---------- Punctuation skills ----------

@pytest.mark.parametrize("text, expected", [
    ("C++", ["cpp"]),
    ("C#", ["csharp"]),
    (".NET", ["dotnet"]),
    ("Node.js", ["nodejs"]),
    ("CI/CD", ["ci-cd"]),
    ("ASP.NET Core", ["aspnet"]),
    ("C#/.NET", ["csharp", "dotnet"]),
    ("HTML5 & CSS3", ["css", "html"]),
])
def test_punctuation_skills_match_cleanly(text, expected):
    assert skills(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("I build APIs in Python.", ["python"]),
    ("Strong in C++.", ["cpp"]),
    ("Deployed with Node.js.", ["nodejs"]),
    ("Backend work in C#.", ["csharp"]),
])
def test_skill_at_end_of_sentence_still_matches(text, expected):
    # The brief's lookahead (?![A-Za-z0-9_+#.]) would miss all of these.
    assert skills(text) == expected


def test_version_numbers_after_a_skill_are_ignored():
    assert skills("Python 3.12 and Vue 3.4") == ["python", "vue"]


# ---------- Context rules for short names ----------

@pytest.mark.parametrize("text, expected", [
    ("Languages: Python, R, SQL", ["python", "r", "sql"]),
    ("Python, R and SQL", ["python", "r", "sql"]),
    ("Languages: C/C++", ["c", "cpp"]),
    ("Skills:\n- Go\n- R\n- C", ["c", "go", "r"]),
    ("Built services in Golang", ["go"]),
])
def test_short_language_names_match_inside_skill_lists(text, expected):
    assert skills(text) == expected


def test_case_sensitive_skills_match_in_prose_and_in_lowercase_lists():
    assert skills("Built dashboards in Excel and React") == ["excel", "react"]
    assert skills("react, docker, spark") == ["docker", "react", "spark"]


def test_longest_alias_wins():
    assert skills("React Native app") == ["react-native"]
    assert skills("GitHub Actions pipeline") == ["github-actions"]


# ---------- Duplicates, empty input, messy input ----------

def test_duplicates_collapse_to_one_canonical_skill():
    result = extract_skills("Python, python, PYTHON, Python3, Python")
    assert result["canonical_skills"] == ["python"]
    assert result["matched_aliases"] == ["Python", "python", "PYTHON", "Python3"]


@pytest.mark.parametrize("text", [None, "", "   ", "\n\t\r\n", "No technical skills listed."])
def test_empty_or_skill_free_text_returns_empty_lists(text):
    assert extract_skills(text) == {"canonical_skills": [], "matched_aliases": []}


def test_whitespace_and_line_breaks_inside_multiword_aliases():
    assert skills("Machine\nLearning and Apache   Spark") == ["machine-learning", "spark"]


def test_full_width_unicode_is_normalized():
    assert skills("\uff30\uff59\uff54\uff48\uff4f\uff4e and C\uff03") == ["csharp", "python"]


def test_output_is_sorted_unique_and_deterministic():
    text = "Docker, AWS, Python, docker, Kubernetes"
    first, second = extract_skills(text), extract_skills(text)
    assert first == second
    assert first["canonical_skills"] == sorted(set(first["canonical_skills"]))


@pytest.mark.parametrize("bad_input", [123, b"python", ["python"]])
def test_non_string_input_raises_type_error(bad_input):
    with pytest.raises(TypeError):
        extract_skills(bad_input)


def test_very_long_resume_is_cut_at_the_character_cap():
    filler = "experienced professional " * 5_000  # about 125,000 characters
    assert skills("Python " + filler) == ["python"]
    assert skills(filler + " Python") == []


# ---------- Taxonomy file and validation ----------

def test_taxonomy_meets_size_and_category_requirements():
    taxonomy = load_taxonomy()
    assert len(taxonomy.skills) >= 60
    assert taxonomy.alias_count >= 80
    categories = {skill.category for skill in taxonomy.skills}
    assert {"ml", "data", "backend", "frontend", "devops"} <= categories


@pytest.mark.parametrize("skills_json, reason", [
    ([{"id": "python", "category": "language", "aliases": ["python"]},
      {"id": "py", "category": "language", "aliases": ["Python"]}], "upper-case any-case alias"),
    ([{"id": "python", "category": "language", "aliases": ["python"]},
      {"id": "snake", "category": "language", "aliases": ["python"]}], "same alias on two skills"),
    ([{"id": "python", "category": "language", "aliases": ["python"]},
      {"id": "python", "category": "language", "aliases": ["py"]}], "duplicate id"),
    ([{"id": "Node JS", "category": "backend", "aliases": ["nodejs"]}], "invalid id"),
    ([{"id": "empty", "category": "data"}], "no aliases"),
    ([{"id": "x", "category": "gaming", "aliases": ["x"]}], "unknown category"),
    ([{"id": "x", "category": "data", "aliases": [" x"]}], "stray whitespace"),
])
def test_invalid_taxonomy_is_rejected(skills_json, reason):
    with pytest.raises(ValidationError):
        Taxonomy.model_validate({"version": "test", "skills": skills_json})


def test_custom_taxonomy_can_be_injected():
    taxonomy = Taxonomy.model_validate({
        "version": "test",
        "skills": [{"id": "duckdb", "category": "data", "aliases": ["duckdb"]}],
    })
    assert SkillNormalizer(taxonomy).extract("Queried DuckDB").canonical_skills == ["duckdb"]


# ---------- Week 1 dataset ----------

def test_every_week1_candidate_with_skills_gets_at_least_one_match():
    path = REPO_ROOT / "data" / "synthetic" / "candidates.jsonl"
    candidates = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    tokens = [t for c in candidates for t in re.split(r"\s*(?:,|;|\||\n| / )\s*", c["raw_skills"]) if t.strip()]
    mapped = sum(bool(skills(t)) for t in tokens)
    assert mapped / len(tokens) >= 0.99
    assert all(skills(c["raw_skills"]) for c in candidates if c["raw_skills"])
