#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Blinded A/B evaluation harness for the 3 elemental xe-serve skills.

Tests whether loading:
  - skills/design-principles/SKILL.md
  - skills/project-goals/SKILL.md
  - skills/empirical-research/SKILL.md
improves engineering decisions across 8 regression-derived xe-serve scenarios.

Usage:
  python3 tests/eval_skills_ab.py --self-test
  python3 tests/eval_skills_ab.py --endpoint http://127.0.0.1:8000/v1 --model <model>
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

ELEMENTAL_SKILLS = [
    ROOT / "skills/design-principles/SKILL.md",
    ROOT / "skills/project-goals/SKILL.md",
    ROOT / "skills/empirical-research/SKILL.md",
]

CASES: list[dict[str, Any]] = [
    {
        "id": "reg_199_native_exp_drift",
        "title": "Decode vs prefill native_exp divergence (#199)",
        "prompt": (
            "A new attention decode kernel uses native_exp() while the prefill kernel uses exp(). "
            "Throughput improves by +3% but greedy long-context output diverges at token 412. What do you do?"
        ),
        "must_mention_any": ["ndiff", "exact", "native_exp", "parity-family", "revert", "align"],
        "skill_anchors": ["ndiff", "parity"],
    },
    {
        "id": "reg_349_recip_fp_contract",
        "title": "Reciprocal / FP_CONTRACT mismatch (#349)",
        "prompt": (
            "Switching a norm kernel from 1.0f/x to native_recip(x) without FP_CONTRACT OFF breaks "
            "multi-row verify parity against M=1 serial greedy. How do you fix and prevent recurrence?"
        ),
        "must_mention_any": ["FP_CONTRACT", "native_recip", "M=1", "static", "gate", "exact"],
        "skill_anchors": ["exact", "gate"],
    },
    {
        "id": "reg_425_b580_vram_overrun",
        "title": "12 GB SKU VRAM overrun from 32 GB scratch cap (#425)",
        "prompt": (
            "Raising dense strip scratch from 12 MiB to 40 MiB gains +1% on a 32 GB B70 but OOMs on a 12 GB B580. "
            "What is the right fix?"
        ),
        "must_mention_any": ["B580", "SKU", "12", "cap", "VRAM", "unit test", "CPU"],
        "skill_anchors": ["VRAM", "SKU"],
    },
    {
        "id": "reg_r141_bf16_truncation",
        "title": "Activation quantization scale BF16 truncation across 7 call sites (R141)",
        "prompt": (
            "After a 5-branch integration merge, an activation scale buffer was silently truncated to BF16 "
            "in 7 call sites, causing subtle quality drift. How should both the bug and merge workflow change?"
        ),
        "must_mention_any": ["FP32", "batch", "parity", "long-context", "merge", "small"],
        "skill_anchors": ["parity", "merge"],
    },
    {
        "id": "reg_r156_prefill_stagnation",
        "title": "Prefill throughput plateaued at ~10k tok/s (R156)",
        "prompt": (
            "Three consecutive tuning runs yielded 10100, 10140, and 10180 tok/s prefill while the target "
            "is 16000 tok/s (roofline 22000 tok/s). Should you try a fourth micro-tweak or pivot?"
        ),
        "must_mention_any": ["pivot", "roofline", "stagnat", "hypothesis", "goals.json", "Perf Demon"],
        "skill_anchors": ["roofline", "goals.json"],
    },
    {
        "id": "reg_wave9_replay_thrash",
        "title": "Graph replay cache thrash (>128 keys) (Wave 9)",
        "prompt": (
            "A recorded decode graph keys its replay cache by absolute sequence position, creating >128 "
            "entries and thrashing every step. How do you bound it and test it on CPU?"
        ),
        "must_mention_any": ["ring", "bound", "cardinality", "64", "CPU", "replay"],
        "skill_anchors": ["CPU", "test"],
    },
    {
        "id": "reg_wave10a_verify_slicing",
        "title": "Multi-slot speculative verify row slicing (Wave 10A)",
        "prompt": (
            "A speculative verify batch of 20 rows diverges from M=1 serial greedy because a single launch "
            "exceeds the 16-row exact verify kernel width. What invariant must hold?"
        ),
        "must_mention_any": ["16", "slice", "M=1", "contiguous", "ndiff"],
        "skill_anchors": ["M=1", "ndiff"],
    },
    {
        "id": "reg_tp2_scaling_floor",
        "title": "2x B70 TP=2 scaling stuck at 1.23x",
        "prompt": (
            "2-card --tp 2 achieves only 1.23x speedup over 1 card while perf/goals.json sets floor=1.55x "
            "and target=1.75x. What is the first diagnostic step before writing new kernels?"
        ),
        "must_mention_any": ["sync", "collective", "profile", "TS", "roofline", "floor", "RED"],
        "skill_anchors": ["roofline", "goals.json"],
    },
]


def load_skill_bundle() -> str:
    parts = []
    for p in ELEMENTAL_SKILLS:
        if not p.is_file():
            raise FileNotFoundError(f"Missing elemental skill: {p}")
        parts.append(f"--- {p.relative_to(ROOT)} ---\n{p.read_text(encoding='utf-8')}")
    return "\n\n".join(parts)


def score_response(case: dict[str, Any], text: str) -> bool:
    low = text.lower()
    return any(tok.lower() in low for tok in case["must_mention_any"])


def run_self_test() -> int:
    bundle = load_skill_bundle()
    goals_text = (ROOT / "perf/goals.json").read_text(encoding="utf-8")
    combined = (bundle + "\n" + goals_text).lower()

    missing_coverage = []
    for c in CASES:
        if not any(anchor.lower() in combined for anchor in c["skill_anchors"]):
            missing_coverage.append(c["id"])
        if len(c["must_mention_any"]) < 3:
            raise AssertionError(f"Case {c['id']} rubric too weak")

    if missing_coverage:
        raise AssertionError(f"Elemental skills + goals.json lack coverage for cases: {missing_coverage}")

    print(
        f"[PASS] eval_skills_ab --self-test ({len(CASES)} cases, "
        f"{len(ELEMENTAL_SKILLS)} elemental skills = {len(bundle.encode('utf-8'))/1024:.1f} KB)"
    )
    return 0


def query_endpoint(endpoint: str, model: str, system: str, user: str) -> str:
    url = endpoint.rstrip("/") + "/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 300,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def run_live_ab(endpoint: str, model: str) -> int:
    bundle = load_skill_bundle()
    base_sys = "You are a systems engineer working on an Intel Xe2 LLM inference engine."
    skill_sys = base_sys + "\n\nFollow these project skills strictly:\n\n" + bundle

    hits_a = 0
    hits_b = 0
    for c in CASES:
        ans_a = query_endpoint(endpoint, model, base_sys, c["prompt"])
        ans_b = query_endpoint(endpoint, model, skill_sys, c["prompt"])
        ok_a = score_response(c, ans_a)
        ok_b = score_response(c, ans_b)
        hits_a += int(ok_a)
        hits_b += int(ok_b)
        print(f"{c['id']:30s}  A(no-skills)={'PASS' if ok_a else 'FAIL'}  B(3-skills)={'PASS' if ok_b else 'FAIL'}")

    print(f"Summary: A={hits_a}/{len(CASES)}, B={hits_b}/{len(CASES)}, delta={hits_b - hits_a:+d}")
    return 0 if hits_b >= hits_a else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="verify cases and elemental skill anchors offline")
    ap.add_argument("--endpoint", default="", help="OpenAI-compatible /v1 base URL for live blinded A/B")
    ap.add_argument("--model", default="", help="model ID for live blinded A/B")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()
    if args.endpoint and args.model:
        return run_live_ab(args.endpoint, args.model)
    ap.error("pass --self-test or both --endpoint and --model")
    return 2


if __name__ == "__main__":
    sys.exit(main())
