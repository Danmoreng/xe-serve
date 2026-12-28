#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Monotonic slowdown & debt ratchet for src/ and kernels/ (baseline may only shrink).

Tracks recurring root causes identified in the xe-serve audit (all counts comment-stripped):
  1. `try_get_kernel(` — silent nullptr fallback off XMX paths (XS-FBK-01).
  2. `getenv(` / `std::getenv(` — raw unvalidated env parsing (XS-ENV-01).
  3. `barrier(` in src/ — explicit command-list barriers on IN_ORDER queues (XS-DMA-01).
  4. `ZE_EVENT_POOL_FLAG_HOST_VISIBLE` — host-visible event pools instead of DeviceOnly (XS-DMA-01).
  5. `zeEventHostReset(` — host-side event resets instead of GPU resets (XS-DMA-01).
  6. `zeCommandQueueSynchronize(` — raw queue syncs outside fence ring (XS-DMA-01).
  7. `double` in kernels/*.cl outside `#ifndef XE2_PORTABLE_SPV` / `#ifdef XE2_PENALTY_USE_FP64` (XS-KRN-01).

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
KERNELS_DIR = ROOT / "kernels"
SOURCE_SUFFIXES = (".cpp", ".hpp", ".h", ".cc")

STRIP_COMMENTS_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
DOUBLE_RE = re.compile(r"\bdouble\b")
FP64_GUARDS = ("XE2_PORTABLE_SPV", "XE2_PENALTY_USE_FP64")

SRC_PATTERNS = {
    "try_get_kernel_calls": re.compile(r"\btry_get_kernel\s*\("),
    "raw_getenv_calls": re.compile(r"\b(?:std::)?getenv\s*\("),
    "explicit_barrier_calls": re.compile(r"\bbarrier\s*\("),
    "host_visible_event_flags": re.compile(r"\bZE_EVENT_POOL_FLAG_HOST_VISIBLE\b"),
    "ze_event_host_reset_calls": re.compile(r"\bzeEventHostReset\s*\("),
    "ze_queue_sync_calls": re.compile(r"\bzeCommandQueueSynchronize\s*\("),
}


def strip_comments(text: str) -> str:
    return STRIP_COMMENTS_RE.sub("", text)


def measure_src_counts(src_dir: Path = SRC_DIR) -> dict[str, int]:
    counts = {name: 0 for name in SRC_PATTERNS}
    for path in sorted(src_dir.rglob("*")):
        if path.suffix not in SOURCE_SUFFIXES or not path.is_file():
            continue
        cleaned = strip_comments(path.read_text(encoding="utf-8", errors="ignore"))
        for name, pat in SRC_PATTERNS.items():
            counts[name] += len(pat.findall(cleaned))
    return counts


def find_unguarded_cl_doubles(kernels_dir: Path = KERNELS_DIR) -> list[str]:
    hits: list[str] = []
    for path in sorted(kernels_dir.glob("*.cl")):
        cleaned = strip_comments(path.read_text(encoding="utf-8", errors="ignore"))
        stack: list[str] = []
        for lineno, line in enumerate(cleaned.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith(("#ifndef ", "#ifdef ", "#if ")):
                stack.append(stripped)
            elif stripped.startswith("#else"):
                if stack:
                    stack[-1] = "ELSE(" + stack[-1] + ")"
            elif stripped.startswith("#endif"):
                if stack:
                    stack.pop()
            if DOUBLE_RE.search(stripped):
                if not any(any(g in frame for g in FP64_GUARDS) for frame in stack):
                    hits.append(f"{path.name}:{lineno}: {stripped[:100]}")
    return hits


def measure_counts(src_dir: Path = SRC_DIR, kernels_dir: Path = KERNELS_DIR) -> tuple[dict[str, int], list[str]]:
    counts = measure_src_counts(src_dir)
    unguarded = find_unguarded_cl_doubles(kernels_dir)
    counts["unguarded_double_in_cl"] = len(unguarded)
    return counts, unguarded


def main() -> int:
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    limits = baseline["max_counts"]
    actual, unguarded = measure_counts()

    regressions = []
    improvements = []
    for name, limit in sorted(limits.items()):
        got = actual[name]
        if got > limit:
            regressions.append(f"{name}: {got} > baseline {limit} (+{got - limit})")
        elif got < limit:
            improvements.append(f"{name}: {got} < baseline {limit} (-{limit - got})")
        print(f"[{'FAIL' if got > limit else 'PASS'}] ratchet {name}: {got} / {limit}")

    if unguarded:
        print("Unguarded `double` in kernels/*.cl (wrap in #ifndef XE2_PORTABLE_SPV):", file=sys.stderr)
        for hit in unguarded[:20]:
            print(f"  {hit}", file=sys.stderr)

    if improvements:
        print(
            "[INFO] Debt shrank! Please lower tests/ratchet_baseline.json to lock in the gain:\n  "
            + "\n  ".join(improvements)
        )
    if regressions:
        print(
            "RATCHET FAILED (new debt added):\n  " + "\n  ".join(regressions),
            file=sys.stderr,
        )
        return 1
    print("ALL RATCHETS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
