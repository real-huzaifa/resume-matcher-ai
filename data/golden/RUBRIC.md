# Golden benchmark v1: labelling rubric (v1.0)

120 pairs: 12 job postings with 10 candidates each. Jobs are in `golden_v1_jobs.jsonl`, pairs in
`golden_v1_dev.jsonl` (4 jobs) and `golden_v1_holdout.jsonl` (8 jobs).

| Label | Meaning |
|---|---|
| 3 | Ideal shortlist: every mandatory skill plus a project or job that used the core stack |
| 2 | Strong match: core language + framework (or an accepted equivalent) + at least half of the mandatory skills |
| 1 | Adjacent: core language only, or a strong profile far below the required seniority |
| 0 | Mismatch: the core language is absent, whatever the title says |

**Decision steps, in order**

1. Core language absent: 0. Title and keyword overlap do not matter.
2. Core language present, framework family absent: 1.
3. Core language + framework family + at least 50% of the mandatory skills: 2. An accepted equivalent
   counts as its framework.
4. All mandatory skills (exact framework) + applied evidence: 3. A skills list alone is not evidence.
5. Seniority: 1 to 3 years below the minimum lowers the label by one (never below 1). More than 3 years
   below caps it at 1. Extra experience never changes a label.
6. Unsure between two labels: take the lower one and write a note.

**Fields the matcher never sees:** `label`, `note`, `hard_negative`, `hard_negative_type`,
`core_language`, `framework_family`, `family`, `job_level`.

**Status:** first pass by one annotator. A second independent review is pending, so no agreement score
is reported yet.

**Governance**

- `manifest.json` stores the SHA-256 of each file, and `test_golden_set_is_frozen` fails if one changes.
- v1 is never edited in place. Corrections become `golden_v2`.
- Weights, caps and thresholds are not tuned on these pairs. Use dev for error analysis, holdout for final numbers.
- Every holdout run is appended to `eval_runs.csv`.
