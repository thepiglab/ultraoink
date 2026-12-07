#!/usr/bin/env python3
"""Pre-commit repository hygiene checker.

Ensures no hardcoded personal/site paths, private notes, non-template cluster directives,
or hardware-fleet/GPU-count disclosures leak into tracked git files.

Optionally loads additional private site-specific patterns from `local/hygiene_patterns.txt`
(gitignored, format: `label::regex`, one per line) when present on the developer machine.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

FORBIDDEN_FILENAMES: set[str] = {
    "experiments.md",
    "ideas.md",
}

FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("hardcoded user path", re.compile(r"/(home|Users)/[A-Za-z0-9_.-]+", re.IGNORECASE)),
    ("hardcoded scratch/cluster mount", re.compile(r"/(scratch|work|project|gpfs)/[A-Za-z0-9_.-]+", re.IGNORECASE)),
    ("concrete GPU fleet disclosure", re.compile(r"\b\d+\s*(?:x\s*)?(?:b200|gb200|h200|h100|a100|l40s?|rtx\s*6000|gpus?)s?\b", re.IGNORECASE)),
    ("concrete SLURM account/partition", re.compile(r"#SBATCH\s+--(?:account|qos|partition)=(?!<)[A-Za-z0-9_.-]+", re.IGNORECASE)),
    ("concrete SLURM GPU spec", re.compile(r"#SBATCH\s+--(?:gres=gpu|gpus)=(?!<)[A-Za-z0-9_:.-]+", re.IGNORECASE)),
]

SKIP_FILES = {"scripts/check_repo_hygiene.py"}


def _load_local_patterns(repo_root: Path) -> list[tuple[str, re.Pattern[str]]]:
    extra_path = repo_root / "local" / "hygiene_patterns.txt"
    extra: list[tuple[str, re.Pattern[str]]] = []
    if not extra_path.is_file():
        return extra
    for raw in extra_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "::" not in line:
            continue
        label, expr = line.split("::", 1)
        extra.append((label.strip(), re.compile(expr.strip(), re.IGNORECASE)))
    return extra


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    patterns = list(FORBIDDEN_PATTERNS) + _load_local_patterns(repo_root)

    res = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=repo_root,
        capture_output=True,
        check=True,
    )
    tracked = [p for p in res.stdout.decode("utf-8", errors="replace").split("\0") if p]
    hits: list[str] = []

    for rel in tracked:
        if Path(rel).name.lower() in FORBIDDEN_FILENAMES:
            hits.append(f"{rel}: [private local notes file must stay untracked]")
            continue
        if rel in SKIP_FILES:
            continue
        path = repo_root / rel
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            for label, pat in patterns:
                if pat.search(line):
                    hits.append(f"{rel}:{lineno}: [{label}] {line.strip()[:120]}")

    if hits:
        print(f"HYGIENE FAIL: {len(hits)} forbidden reference(s) in tracked files:")
        for h in hits[:50]:
            print("  " + h)
        return 1

    print(f"HYGIENE OK: {len(tracked)} tracked files checked ({len(patterns)} rules), 0 leaks found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
