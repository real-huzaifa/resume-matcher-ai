# Smart Resume-to-Job Matching Assistant

Capstone project for the Placement.pk Applied AI & Machine Learning Internship (Cohort 2027).
The assistant ranks candidates against job postings: it normalizes messy skill strings,
scores matches with a hybrid ranker, checks fairness, and serves results through FastAPI.
Week 1 sets up the repository and a reproducible synthetic dataset. Everything runs on a
laptop CPU with no paid API keys.

## Quick start (3 steps)

Needs Python 3.12+ and Git.

**1. Clone the repo and create a virtual environment**

```bash
git clone https://github.com/<your-username>/resume-matcher-ai.git
cd resume-matcher-ai
python -m venv venv
```

Activate it with `.\venv\Scripts\Activate.ps1` (Windows PowerShell) or
`source venv/bin/activate` (macOS/Linux).

**2. Install the pinned dependencies** (this also installs the `matcher` package)

```bash
pip install -r requirements.txt
```

**3. Generate the dataset and run the tests**

```bash
python -m matcher.data_gen --seed 42
pytest -v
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

`pytest -v` ends with `12 passed`. Running the generator again with seed 42 rewrites the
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
│   ├── taxonomy/              # Week 2: skill normalizer
│   ├── ranking/               # Week 3: hybrid matcher
│   ├── safety/                # Week 4: fairness and prompt guardrails
│   └── api/                   # Week 3: FastAPI routes
├── tests/
│   └── test_data_gen.py       # Reproducibility, schema and realism tests
├── data/synthetic/            # Generated JSONL snapshot + manifest
├── .env.example               # Placeholder settings only
├── .gitattributes
├── .gitignore
├── pyproject.toml
├── requirements.txt           # Pinned versions
└── README.md
```

## Configuration

`.env.example` lists placeholder settings. Copy it to `.env` for local use; `.env` is
git-ignored. The repo holds no secrets and needs no API keys.

## Roadmap

| Week | Focus | Status |
|---|---|---|
| 1 | Project setup and synthetic data | Done |
| 2 | SQL features and skill normalizer | Planned |
| 3 | Matching engine and FastAPI routes | Planned |
| 4 | Fairness checks and guardrails | Planned |
| 5 | Quality tests | Planned |
| 6 | Final release | Planned |