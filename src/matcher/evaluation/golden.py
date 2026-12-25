"""Load the golden benchmark and check that its files have not changed since they were frozen.

    python -m matcher.evaluation.golden            verify the files against manifest.json
    python -m matcher.evaluation.golden --freeze   write a new manifest (new version only)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

GOLDEN_DIR = Path(__file__).resolve().parents[3] / "data" / "golden"
JOBS_FILE = "golden_v1_jobs.jsonl"
PAIR_FILES = {"dev": "golden_v1_dev.jsonl", "holdout": "golden_v1_holdout.jsonl"}

Split = Literal["dev", "holdout"]


@dataclass(frozen=True)
class GoldenJob:
    """One job posting with all of its labelled candidates."""

    job: dict
    pairs: list[dict]

    @property
    def labels(self) -> list[int]:
        return [p["label"] for p in self.pairs]


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_golden(split: Split, golden_dir: Path = GOLDEN_DIR) -> list[GoldenJob]:
    pairs = _read_jsonl(golden_dir / PAIR_FILES[split])
    jobs = [j for j in _read_jsonl(golden_dir / JOBS_FILE) if j["split"] == split]
    return [GoldenJob(j, [p for p in pairs if p["job_id"] == j["job_id"]]) for j in jobs]


def build_manifest(golden_dir: Path = GOLDEN_DIR) -> dict:
    files = {}
    for name in (JOBS_FILE, *PAIR_FILES.values()):
        rows = _read_jsonl(golden_dir / name)
        files[name] = {"rows": len(rows), "sha256": _sha256(golden_dir / name)}
        if "label" in rows[0]:
            counts = Counter(r["label"] for r in rows)
            files[name]["labels"] = {str(k): counts[k] for k in sorted(counts, reverse=True)}
            files[name]["hard_negatives"] = sum(r["hard_negative"] for r in rows)
    return {
        "version": "golden_v1",
        "rubric_version": "1.0",
        "id_and_padding_seed": 2027,
        "label_status": "first pass by one annotator, second review pending",
        "files": files,
    }


def verify(golden_dir: Path = GOLDEN_DIR) -> list[str]:
    """Return the names of files whose SHA-256 differs from the manifest (empty list = frozen)."""
    manifest = json.loads((golden_dir / "manifest.json").read_text(encoding="utf-8"))
    return [n for n, info in manifest["files"].items() if _sha256(golden_dir / n) != info["sha256"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify or freeze the golden benchmark.")
    parser.add_argument("--freeze", action="store_true", help="write a new manifest.json")
    if parser.parse_args().freeze:
        text = json.dumps(build_manifest(), indent=2) + "\n"
        (GOLDEN_DIR / "manifest.json").write_bytes(text.encode("utf-8"))
        print(f"Froze {GOLDEN_DIR / 'manifest.json'}")
        return
    changed = verify()
    if changed:
        raise SystemExit(f"Golden files changed since they were frozen: {', '.join(changed)}")
    print("Golden benchmark matches its manifest.")


if __name__ == "__main__":
    main()
