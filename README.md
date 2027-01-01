# Smart Resume-to-Job Matching Assistant

Capstone project for the Placement.pk Applied AI & Machine Learning Internship (Cohort 2027).
The assistant ranks candidates against job postings: it normalizes messy skill strings,
scores matches with a hybrid ranker, checks fairness, and serves results through FastAPI.
Everything runs on a laptop CPU with no GPU and no paid API keys.

## Quick start (3 steps)

Needs Python 3.12+ and Git.

**1. Clone the repo and create a virtual environment**

```bash
git clone https://github.com/real-huzaifa/resume-matcher-ai.git
cd resume-matcher-ai
python -m venv venv
```

Activate it with `.\venv\Scripts\Activate.ps1` (Windows PowerShell) or
`source venv/bin/activate` (macOS/Linux).

**2. Install the pinned dependencies** (this also installs the `matcher` package)

```bash
python -m pip install -r requirements.txt
```

**3. Generate the dataset and run the tests**

```bash
python -m matcher.data_gen --seed 42
python -m pytest -v
```

## Sample output

```text
Wrote dataset to data/synthetic (seed=42)
  candidates.jsonl    300 rows  sha256=75acd38d1270
  jobs.jsonl           60 rows  sha256=353d1f1cc5c0
  outcomes.jsonl     1200 rows  sha256=7085f539da0c
  shortlist rate    29.9%
  fresh graduates   71
  applied_at range  2026-06-07T14:17:00Z -> 2026-11-24T12:49:00Z
```

`python -m pytest -v` ends with `235 passed`. Running the generator again with seed 42 rewrites the
committed files with identical bytes, so `git status` stays clean.

## Dataset

Files live in `data/synthetic/` and are committed as the seed-42 snapshot.

| File | Rows | Fields |
|---|---|---|
| `candidates.jsonl` | 300 | `candidate_id`, `city`, `years_exp`, `raw_skills`, `resume_text` |
| `jobs.jsonl` | 60 | `job_id`, `title`, `required_skills`, `preferred_skills`, `created_at` |
| `outcomes.jsonl` | 1,200 | `candidate_id`, `job_id`, `applied_at`, `shortlisted` (0/1) |
| `manifest.json` | – | seed, row counts and SHA-256 of each file |

The data is messy on purpose, so the Week 2 normalizer has real work to do:

- Mixed casing and stray spaces: `Python`, `python `, `PYTHON`
- Aliases: `Node.js` / `NodeJS` / `Node JS`, `scikit-learn` / `sklearn`, `Power BI` / `PowerBI`
- Mixed delimiters inside one field: commas, semicolons, pipes, slashes and new lines
- The same skill typed twice with different spellings
- Experience from fresh graduates (0 years, 1–3 skills, some with none listed) up to 15 years
- 10 Pakistani cities with realistic weights
- Timestamps in UTC across June–November 2026; every application comes after its job posting
- Shortlist labels depend on required-skill overlap, preferred skills and seniority fit, plus noise

## Skill normalizer (Week 2)

`extract_skills(text)` maps messy skill mentions to canonical IDs from `data/taxonomy.json`
(108 skills, 232 aliases across languages, ML, data, backend, frontend, DevOps and cloud).

```python
>>> from matcher.taxonomy import extract_skills
>>> extract_skills("NodeJS, Vue 3, C++, sklearn")
{'canonical_skills': ['cpp', 'nodejs', 'scikit-learn', 'vue'],
 'matched_aliases': ['NodeJS', 'Vue 3', 'C++', 'sklearn']}
```

- **Safe boundaries:** a match may not touch a letter, digit, `_`, `+` or `#`, or follow a `.`,
  so `C++`, `C#`, `.NET` and `Node.js` match cleanly and `Go` never matches inside `Google`.
  A `.` after a skill is allowed only at the end of a sentence, so `I use Python.` still matches.
- **Three alias kinds**, set per skill in the JSON:
  `aliases` match in any case; `exact_case` (React, Rust, Spark, Excel, REST) match as written
  in prose, or in any case as a list item; `list_only` (Go, R, C, DL) match only as written
  and only as an item in a skills list, so `Head of R&D`, `C-suite` and `ready to go` never match.
- **Longest alias wins:** `React Native` beats `React`, `ASP.NET Core` beats `.NET`.
- **Validated taxonomy:** Pydantic rejects duplicate IDs, an alias claimed by two skills,
  unknown categories and stray whitespace when the file loads.
- On the Week 1 dataset, 99.6% of skill tokens map; the rest are `TF` (TensorFlow or
  Terraform, left unmapped on purpose) and lowercase `dl`.

## Hybrid matcher (Week 3)

```text
score = 100 * (0.55 * mandatory_skill_coverage
             + 0.20 * preferred_skill_coverage
             + 0.15 * text_similarity (TF-IDF cosine)
             + 0.10 * experience_alignment)
if mandatory_skill_coverage < 0.50: score is capped at 55
```

Weights, cap, experience rule and the related-skill map live in `config/ranking.json` and are
validated on load (weights must sum to 1).

```python
from matcher.ranking import CandidateProfile, HybridMatcher, JobPosting

matcher = HybridMatcher.from_config().load_text_model()
result = matcher.score(job, candidate)      # or matcher.rank(job, candidates)
```

A candidate with Python, Flask and Docker, scored against a Python/FastAPI job, gets:

| Field | Value |
|---|---|
| `matched_required` | `python` |
| `partial_required` | `fastapi` via `flask`, credit 0.5 |
| `missing_required` | `sql`, `rest-api` |
| `breakdown` | points for `mandatory`, `preferred`, `text_similarity`, `experience`, and `cap_penalty` |

- The breakdown adds up to the score, and every job skill appears in exactly one list.
- **Related skills earn half credit** (Flask for FastAPI, Tableau for Power BI) and are always labelled.
- **Fairness:** name, city, gender and university are not inputs, and city and university words are
  masked in the text similarity. Extra years above the minimum earn nothing.
- **Speed:** 100 candidates rank in about 20 ms on a laptop-class CPU.

### Baseline vs hybrid on the golden benchmark

12 jobs, 120 labelled pairs, 25% hard negatives (`data/golden/`, frozen by SHA-256).

| Ranker | Precision@5 | NDCG@10 | Hard negatives in top 3 |
|---|---|---|---|
| Baseline (keyword overlap) | 0.806 | 0.930 | 8.3% |
| Text similarity only (TF-IDF) | 0.783 | 0.909 | 13.3% |
| Normalized skill overlap only | 0.854 | 0.973 | 3.1% |
| **Hybrid matcher** | **0.917** | **0.976** | **0.0%** |

On the 8 holdout jobs alone: Precision@5 0.810 to 0.925, NDCG@10 0.928 to 0.986.

```bash
python scripts/compare_rankers.py            # dev jobs only
python scripts/compare_rankers.py --final    # dev + holdout, saves reports/ and logs the run
```

**Known limits**

- The matcher cannot tell a listed skill from one used in a real project, so a certificate-only resume
  can outrank a project-based one. That is why NDCG@10 drops for the Junior Data Analyst job (0.911 to 0.871).
- The cap is a safety net: it is covered by tests but did not change any of the 120 golden scores, because
  TF-IDF cosine stayed below 0.5.
- Benchmark labels are a first pass by one annotator, and 12 jobs is a small sample.

## Matching API (Week 3)

Start the server, then open the interactive docs at <http://127.0.0.1:8000/docs>:

```bash
python -m uvicorn matcher.api.main:app --reload
```

| Endpoint | Purpose |
|---|---|
| `GET /healthz` | Returns `{"status": "ok", "model_version": "hybrid-v1.0"}` |
| `POST /api/v1/match` | Scores one resume against one job and explains the score |

Send the sample request from a second terminal (on Windows, type `curl.exe` instead of `curl`):

```bash
curl -X POST http://127.0.0.1:8000/api/v1/match -H "Content-Type: application/json" -d "@examples/match_request.json"
```

```json
{
  "score": 53.21,
  "matched_required": ["fastapi", "python", "sql"],
  "partial_required": [],
  "missing_required": ["docker"],
  "matched_preferred": [],
  "partial_preferred": [],
  "missing_preferred": ["pytest", "redis"],
  "breakdown": {"mandatory": 41.25, "preferred": 0.0, "text_similarity": 1.96, "experience": 10.0, "cap_penalty": 0.0},
  "cap_applied": false,
  "unrecognized_skills": [],
  "model_version": "hybrid-v1.0",
  "latency_ms": 5.54,
  "request_id": "req_c5a0457e4629"
}
```

- **Loaded once:** the lifespan handler loads the taxonomy, config and `models/tfidf.json` at startup. Nothing
  is fitted while serving, and a test proves the saved model equals the benchmarked one. It is plain JSON, not pickle.
- **Strict input:** resume up to 50,000 characters, up to 100 skills per list, 0 to 60 years. Wrong types and
  unknown fields (including `gender` or `city`) get a 422 that names the field.
- **Privacy:** resume text is never logged and never repeated in an error response.
- **Observability:** each response carries `latency_ms` and a `request_id`, which also appears in the
  `X-Request-ID` header and the server log.
- **Not included yet:** authentication, rate limiting and a limit on the raw request size.

After changing `config/ranking.json`, raise `model_version` and run `python scripts/build_text_model.py`.

## Safety layer (Week 4)

`src/matcher/safety/` turns a finished match into career feedback without trusting the resume or the LLM.

```text
resume + job -> matcher -> score (final)
                        -> missing skill IDs -> LLM or offline tips -> checks -> feedback
```

**The rule that makes it safe:** the score is calculated first, and the LLM only receives skill IDs from our own
taxonomy. It never sees the resume, so "ignore all previous instructions" has nothing to act on, and nothing the
LLM returns can change the score.

| Layer | What it does |
|---|---|
| PII redactor | Replaces CNICs, mobile numbers and emails with `[REDACTED_CNIC]`, `[REDACTED_PHONE]`, `[REDACTED_EMAIL]` |
| Injection detector | Flags and removes override text in English, Urdu and Roman Urdu, hidden characters and look-alike letters |
| Grounded output | Strict Pydantic schema. Rejects extra fields, invented or hidden skills, score claims, links and PII |
| Offline fallback | Fixed tips built from the missing skills when there is no key, no network or an unsafe reply |

```bash
python scripts/demo_guardrails.py    # a hostile resume, start to finish, offline
```

To let an LLM word the tips, set `LLM_API_KEY` and `LLM_MODEL`. Groq is the default. For Gemini, also set
`LLM_API_URL` to `https://generativelanguage.googleapis.com/v1beta/openai/chat/completions`.

- Flags are for a human reviewer. They never lower a score, because an honest resume can be flagged by mistake.
- Logs contain flag names only, never resume text or LLM output.

**Known limits:** landline numbers, names and home addresses are not redacted. Pattern matching cannot catch every
injection, which is why the score and the prompt do not depend on it. The LLM client is tested with a fake reply,
not with a live provider. The API does not return this feedback yet.

## How reproducibility is guaranteed

1. All randomness comes from one `random.Random(seed)` instance, never the global `random` module.
2. Only `Random.random()` is called. Python guarantees its sequence for a seed across versions;
   `choice()` and `sample()` carry no such guarantee, so the generator builds its own helpers on top.
3. No wall-clock time: timestamps are offsets from a fixed window (1 Jun – 30 Nov 2026).
4. No iteration over sets, because string hash order changes between processes.
5. Files are written as bytes (UTF-8, `\n` line endings, sorted keys), and `.gitattributes`
   keeps LF endings on checkout, so Windows and Linux see the same bytes.

The tests check this: two seed-42 runs are equal in memory and byte-identical on disk, and a
fresh run matches the SHA-256 of the committed snapshot. GitHub Actions repeats the tests on
Ubuntu, Windows and macOS with Python 3.12 and 3.13.

## Repository layout

```text
resume-matcher-ai/
├── .github/workflows/ci.yml   # Tests on Linux, Windows and macOS
├── src/matcher/
│   ├── __init__.py
│   ├── data_gen.py            # Seeded synthetic candidates, jobs and outcomes
│   ├── taxonomy/
│   │   ├── models.py          # Pydantic models for the taxonomy and results
│   │   └── normalizer.py      # extract_skills(): safe-boundary alias matching
│   ├── ranking/
│   │   ├── models.py          # Pydantic config, inputs and MatchResult
│   │   └── hybrid_matcher.py  # Scoring, cap and explanations
│   ├── evaluation/
│   │   ├── golden.py          # Loads the benchmark and checks its hashes
│   │   └── metrics.py         # Tie-aware Precision@k and NDCG@k
│   ├── safety/
│   │   ├── guardrails.py      # PII, injection, grounding and offline tips
│   │   └── llm_client.py      # Optional Groq or Gemini client
│   └── api/
│       ├── main.py            # FastAPI app: lifespan, routes, request IDs
│       └── schemas.py         # Strict request and response models
├── tests/
│   ├── test_data_gen.py       # Reproducibility, schema and realism tests
│   ├── test_normalizer.py     # Alias, boundary and false-positive tests
│   ├── test_hybrid_matcher.py # Cap, bounds, explanations and fairness tests
│   ├── test_evaluation.py     # Metrics, frozen benchmark and dev quality gate
│   ├── test_api.py            # API contract, validation, privacy and hostile input
│   └── test_guardrails.py     # Red-team tests for the safety layer
├── scripts/
│   ├── compare_rankers.py     # Baseline vs hybrid comparison
│   ├── build_text_model.py    # Saves models/tfidf.json for the API
│   └── demo_guardrails.py     # Safety layer on a hostile resume
├── models/tfidf.json          # Saved TF-IDF vocabulary and weights
├── examples/match_request.json
├── config/ranking.json        # Weights, cap and related skills
├── reports/                   # Saved comparison tables
├── data/
│   ├── synthetic/             # Generated JSONL snapshot + manifest
│   ├── golden/                # Frozen evaluation pairs, rubric and manifest
│   └── taxonomy.json          # Canonical skills and aliases
├── .env.example               # Optional LLM settings, no real keys
├── .gitattributes
├── .gitignore
├── pyproject.toml
├── requirements.txt           # Pinned versions
└── README.md
```

## Configuration

Nothing needs to be configured. The only settings are the three optional `LLM_...` environment variables
listed in `.env.example`. The repo holds no secrets, and `.env` is git-ignored.

## Roadmap

| Week | Focus | Status |
|---|---|---|
| 1 | Project setup and synthetic data | Done |
| 2 | SQL features and skill normalizer | Done |
| 3 | Matching engine and FastAPI routes | Done |
| 4 | Fairness checks and guardrails | In progress |
| 5 | Quality tests | Planned |
| 6 | Final release | Planned |
