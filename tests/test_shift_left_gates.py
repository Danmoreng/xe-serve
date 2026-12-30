#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Fault-injection tests proving Shift-Left mechanical gates catch planted bugs."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts" / "perf"))

import audit_static  # noqa: E402
import perf_demon  # noqa: E402
import scorecard  # noqa: E402


def _expect_raises(fn, label: str) -> None:
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError(f"Expected AssertionError for planted fault: {label}")


def test_math_family_fault_injection() -> None:
    with tempfile.TemporaryDirectory(prefix="xe_fault_math_") as tmp:
        d = Path(tmp)
        # 1. Planted #199 native_exp vs exp mismatch
        (d / "a_dec.cl").write_text(
            "// @parity-family: attn_test\n#pragma OPENCL FP_CONTRACT OFF\nfloat f(float x){return native_exp(x);}\n"
        )
        (d / "b_pre.cl").write_text(
            "// @parity-family: attn_test\n#pragma OPENCL FP_CONTRACT OFF\nfloat g(float x){return exp(x);}\n"
        )
        _expect_raises(lambda: audit_static.check_math_family_consistency(str(d)), "native_exp vs exp")

        # 2. Planted #349 native_recip vs 1.0f/ mismatch
        (d / "b_pre.cl").write_text(
            "// @parity-family: attn_test\n#pragma OPENCL FP_CONTRACT OFF\nfloat g(float x){return native_exp(x) * (1.0f / x);}\n"
        )
        (d / "a_dec.cl").write_text(
            "// @parity-family: attn_test\n#pragma OPENCL FP_CONTRACT OFF\nfloat f(float x){return native_exp(x) * native_recip(x);}\n"
        )
        _expect_raises(lambda: audit_static.check_math_family_consistency(str(d)), "native_recip vs 1.0f/")

        # 3. Planted FP_CONTRACT OFF mismatch
        (d / "b_pre.cl").write_text(
            "// @parity-family: attn_test\nfloat g(float x){return native_exp(x) * native_recip(x);}\n"
        )
        _expect_raises(lambda: audit_static.check_math_family_consistency(str(d)), "FP_CONTRACT OFF mismatch")

        # 4. Aligned family passes cleanly
        (d / "b_pre.cl").write_text(
            "// @parity-family: attn_test\n#pragma OPENCL FP_CONTRACT OFF\nfloat g(float x){return native_exp(x) * native_recip(x);}\n"
        )
        audit_static.check_math_family_consistency(str(d))


def test_skill_budget_fault_injection() -> None:
    with tempfile.TemporaryDirectory(prefix="xe_fault_skills_") as tmp:
        d = Path(tmp)
        for name in ("design-principles", "project-goals", "empirical-research"):
            (d / name).mkdir(parents=True)
            (d / name / "SKILL.md").write_text(f"# {name}\ncompact\n")
        audit_static.check_skill_budget(str(d), max_kb=10.0)

        # Exceed budget -> must fail
        (d / "bloat.md").write_text("x" * 12000)
        _expect_raises(lambda: audit_static.check_skill_budget(str(d), max_kb=10.0), "skill budget overflow")

        # Missing elemental skill -> must fail
        (d / "bloat.md").unlink()
        (d / "project-goals" / "SKILL.md").unlink()
        _expect_raises(lambda: audit_static.check_skill_budget(str(d), max_kb=10.0), "missing elemental skill")


def test_scorecard_and_perf_demon_fault_injection() -> None:
    goals = scorecard.load_goals()

    # All green receipt
    green = {
        "commit": "ok123",
        "measurements": [
            {"id": "qwen4_35b_exl3_b70_decode", "value": 122.0, "vram_mb": 29000, "ndiff": 0, "spill_bytes": 0},
            {"id": "qwen4_35b_exl3_b70_prefill", "value": 16500.0, "vram_mb": 29500, "ndiff": 0, "spill_bytes": 0},
            {"id": "qwen4_35b_tp2_scaling", "value": 1.78, "vram_mb": 28000, "ndiff": 0, "spill_bytes": 0},
            {"id": "b580_12g_dense_vram_headroom", "value": 61.0, "vram_mb": 11200, "ndiff": 0, "spill_bytes": 0},
        ],
    }
    rep_ok = scorecard.evaluate_receipt(goals, green)
    assert rep_ok["overall"] == "GREEN", rep_ok

    # Planted ndiff=1, spill>0, B580 +60 MiB VRAM overrun, TP2 1.23x regression
    bad = {
        "commit": "bad999",
        "measurements": [
            {"id": "qwen4_35b_exl3_b70_decode", "value": 122.0, "vram_mb": 29000, "ndiff": 1, "spill_bytes": 0},
            {"id": "qwen4_35b_exl3_b70_prefill", "value": 16500.0, "vram_mb": 29500, "ndiff": 0, "spill_bytes": 64},
            {"id": "b580_12g_dense_vram_headroom", "value": 61.0, "vram_mb": 11560, "ndiff": 0, "spill_bytes": 0},
            {"id": "qwen4_35b_tp2_scaling", "value": 1.23, "vram_mb": 28000, "ndiff": 0, "spill_bytes": 0},
        ],
    }
    rep_bad = scorecard.evaluate_receipt(goals, bad)
    assert rep_bad["overall"] == "RED", rep_bad
    assert all(r["status"] == "RED" for r in rep_bad["rows"]), rep_bad

    # Perf Demon stagnation detector on synthetic dry-run history
    demon = perf_demon.analyze_history(goals, perf_demon.synthetic_dry_run_receipts())
    assert demon["overall"] == "RED", demon
    by_id = {a["id"]: a for a in demon["alarms"]}
    assert by_id["qwen4_35b_exl3_b70_prefill"]["stagnant"] is True
    assert by_id["qwen4_35b_tp2_scaling"]["stagnant"] is True
    assert demon["alarms"][0]["status"] == "RED"


def test_cpu_suite_sharding_partition() -> None:
    import cpu_suites

    suites = cpu_suites.SUITES
    for count in (2, 4):
        shards = [cpu_suites.shard_suites(suites, i, count) for i in range(count)]
        names = [s.name for shard in shards for s in shard]
        assert sorted(names) == sorted(s.name for s in suites), "shards must cover every suite"
        assert len(names) == len(set(names)), "shards must be disjoint"
        assert all(shard for shard in shards), "every shard must be non-empty"
    for args in ((-1, 4), (4, 4), (0, 0)):
        try:
            cpu_suites.shard_suites(suites, *args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for shard args {args}")


def test_xe_exec_guard_and_eval_self_test() -> None:
    xe_exec = ROOT / "scripts/xe-exec"
    # 1. --cpu-only must block GPU binary invocations with rc=3
    r_blk = subprocess.run(
        [str(xe_exec), "--cpu-only", "--", "xe-serve", "--help"],
        capture_output=True,
        text=True,
    )
    assert r_blk.returncode == 3, f"expected rc=3, got {r_blk.returncode}: {r_blk.stderr}"

    # 2. --cpu-only passes safe command and emits structured receipt
    r_ok = subprocess.run(
        [str(xe_exec), "--cpu-only", "--max-lines", "6", "--", sys.executable, "-c", "print('\\n'.join(map(str, range(20))))"],
        capture_output=True,
        text=True,
    )
    assert r_ok.returncode == 0, r_ok.stderr
    assert "[xe-exec truncated" in r_ok.stdout
    assert "[xe-exec] rc=0" in r_ok.stdout

    # 3. Blinded skill A/B harness offline self-test passes
    r_ab = subprocess.run(
        [sys.executable, str(ROOT / "tests/eval_skills_ab.py"), "--self-test"],
        capture_output=True,
        text=True,
    )
    assert r_ab.returncode == 0, r_ab.stdout + r_ab.stderr


def main() -> int:
    test_math_family_fault_injection()
    test_skill_budget_fault_injection()
    test_scorecard_and_perf_demon_fault_injection()
    test_cpu_suite_sharding_partition()
    test_xe_exec_guard_and_eval_self_test()
    print("[PASS] test_shift_left_gates (math-family, skill-budget, scorecard/PerfDemon, xe-exec, eval_skills_ab)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
