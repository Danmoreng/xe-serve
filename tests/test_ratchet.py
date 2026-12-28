#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Monotonic debt ratchet for src/ (baseline may only shrink).

Tracks two recurring root causes identified in the xe-serve PR/regression audit:
  1. `try_get_kernel(` — silent nullptr fallback off XMX paths (use logged/required helpers instead).
  2. `getenv(` / `std::getenv(` — raw unvalidated env parsing (use typed boundary helpers instead).

Usage:
    python3 tests/test_ratchet.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE_PATH = ROOT / "tests" / "ratchet_baseline.json"
SRC_DIR = ROOT / "src"
SOURCE_SUFFIXES = (".cpp", ".hpp", ".h", ".cc")

PATTERNS = {
    "try_get_kernel_calls": re.compile(r"\btry_get_kernel\s*\("),
    "raw_getenv_calls": re.compile(r"\b(?:std::)?getenv\s*\("),
}


def measure_counts(src_dir: Path = SRC_DIR) -> dict[str, int]:
    counts = {name: 0 for name in PATTERNS}
    for path in sorted(src_dir.rglob("*")):
        if path.suffix not in SOURCE_SUFFIXES or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for name, pat in PATTERNS.items():
            counts[name] += len(pat.findall(text))
    return counts


def main() -> int:
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    limits = baseline["max_counts"]
    actual = measure_counts()

    regressions = []
    improvements = []
    for name, limit in sorted(limits.items()):
        got = actual[name]
        if got > limit:
            regressions.append(f"{name}: {got} > baseline {limit} (+{got - limit})")
        elif got < limit:
            improvements.append(f"{name}: {got} < baseline {limit} (-{limit - got})")
        print(f"[{'FAIL' if got > limit else 'PASS'}] ratchet {name}: {got} / {limit}")

    if improvements:
        print(
            "[INFO] Debt shrank! Please lower tests/ratchet_baseline.json to lock in the gain:\n  "
            + "\n  ".join(improvements)
        )
    if regressions:
        print(
            "RATCHET FAILED (new debt added under src/):\n  " + "\n  ".join(regressions),
            file=sys.stderr,
        )
        return 1
    print("ALL RATCHETS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
