#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""GPU-free unit tests for tools/xe_release_bench.py."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import xe_release_bench as rb  # noqa: E402


def test_parse_cli_metrics() -> None:
    sample_log = """
[L0] Device 1: Intel(R) Graphics [0xe223] (pci=0xe223, ip=20.2.0, arch=bmg_g31, VRAM=30.30 GiB)
[Qwen4] Loaded 40L (dense=8b, moe=4/4b, hc=8b, lmh=8b, mtp=yes, draftV=0) in 4.12s | VRAM weights=18.74 GiB
[Qwen4] Shared phase scratch arena: 108.4 MiB (saved 193.8 MiB vs unaliased)
[Qwen4] Total VRAM allocated (weights + M=1024 arena, kv=k8v4 unified-paged@1048576, pool<=10.42 GiB): 19.12 GiB
[prefill] 8192 tokens in 798.40 ms (10260.5 tok/s), first_tok=760
[decode] 256 tokens (52 steps, avg 4.92 tok/step) in 701.20 ms -> 365.09 tok/s
"""
    m = rb.parse_cli_metrics(sample_log)
    assert m["gpu_arch"] == "bmg_g31"
    assert abs(m["gpu_vram_gib"] - 30.30) < 1e-6
    assert abs(m["vram_weights_gib"] - 18.74) < 1e-6
    assert abs(m["vram_allocated_gib"] - 19.12) < 1e-6
    assert m["kv_mode"] == "k8v4"
    assert abs(m["kv_pool_max_gib"] - 10.42) < 1e-6
    assert abs(m["scratch_mib"] - 108.4) < 1e-6
    assert m["prompt_tokens"] == 8192
    assert abs(m["prefill_tps"] - 10260.5) < 1e-6
    assert m["gen_tokens"] == 256
    assert m["decode_steps"] == 52
    assert abs(m["avg_tok_per_step"] - 4.92) < 1e-6
    assert abs(m["decode_tps"] - 365.09) < 1e-6


def test_estimate_qwen4_vram_capacity_b70() -> None:
    cap = rb.estimate_qwen4_vram_capacity(gpu_vram_gib=30.30, weights_gib=18.74)
    assert cap["max_ctx_k8v4"] == 1048576
    assert cap["max_ctx_int8"] > cap["max_ctx_bf16"]
    assert cap["max_ctx_k8v4"] >= cap["max_ctx_int8"]
    assert cap["gdn_sstate_fp32_mib_per_slot"] == 60.0
    assert cap["gdn_sstate_bf16_mib_per_slot"] == 30.0


def test_percentiles_and_delta() -> None:
    vals = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert rb.percentile(vals, 50) == 30.0
    assert rb.percentile(vals, 95) == 48.0
    assert rb.fmt_delta(100.0, 112.5) == "+12.50%"
    assert "9.00x faster" in rb.fmt_delta(135.0, 15.0, lower_is_better=True)


def test_comparison_markdown() -> None:
    before = {
        "schema": "xe_release_bench_v1",
        "host": {"gpu_name": "Intel Arc Pro B70", "gpu_arch": "bmg_g31", "gpu_vram_gib": 30.30},
        "binary": {"version": "0.13.0", "capabilities": {"k8v4": False}},
        "model": {"model_name": "Qwen4-35B-A3B-XeBit4.9", "model_type": "qwen4_moe"},
        "config": {"sampling": "model-card", "temp": 1.0, "top_p": 0.95, "top_k": 20, "seed": 42},
        "vram_and_capacity": {
            "weights_gib": 18.74,
            "max_ctx_bf16": 524288,
            "max_ctx_int8": 991232,
            "max_ctx_k8v4": 1048576,
            "k8v4_supported": False,
            "nvme_prefix_cache_supported": False,
            "gdn_sstate_fp32_mib_per_slot": 30.0,
            "gdn_sstate_bf16_mib_per_slot": 15.0,
        },
        "scenarios": {
            "S1_serial_sampled": {"status": "ok", "decode_tps_median": 124.2, "prefill_tps_median": 10500.0},
            "S3_dflash_sampled": {"status": "ok", "decode_tps_median": 355.3, "avg_tok_per_step": 4.7},
            "S6a_tbt_stall_default": {"status": "ok", "tbt_p99_ms": 136.2, "tbt_max_ms": 253.7},
            "S7_prefix_cache_return": {"status": "ok", "warm_ttft_ms": 420.0, "ttft_speedup_x": 3.5},
        },
    }
    after = json.loads(json.dumps(before))
    after["binary"]["version"] = "0.14.0"
    after["vram_and_capacity"]["k8v4_supported"] = True
    after["vram_and_capacity"]["nvme_prefix_cache_supported"] = True
    after["scenarios"]["S1_serial_sampled"]["decode_tps_median"] = 135.5
    after["scenarios"]["S3_dflash_sampled"]["decode_tps_median"] = 365.6
    after["scenarios"]["S4b_long_k8v4_1m"] = {"status": "ok", "prefill_tps_median": 10260.7, "decode_tps_median": 118.4}
    after["scenarios"]["S6b_tbt_stall_layer_slice2"] = {"status": "ok", "tbt_p99_ms": 15.2, "tbt_max_ms": 71.7}
    after["scenarios"]["S7_prefix_cache_return"] = {"status": "ok", "warm_ttft_ms": 113.0, "ttft_speedup_x": 11.2}

    md = rb.build_comparison_markdown(before, after)
    assert "`0.13.0` -> `0.14.0`" in md
    assert "Serial Decode (sampled)" in md
    assert "DFlash-2 Speculative (sampled)" in md
    assert "1,048,576" in md
    assert "8.96x faster" in md
    assert "XEP3 v1" in md

    with tempfile.TemporaryDirectory() as td:
        b_p = Path(td) / "b.json"
        a_p = Path(td) / "a.json"
        out_md = Path(td) / "cmp.md"
        b_p.write_text(json.dumps(before))
        a_p.write_text(json.dumps(after))
        sys.argv = ["xe_release_bench.py", "compare", str(b_p), str(a_p), "--out-md", str(out_md)]
        assert rb.main() == 0
        assert out_md.is_file() and "`0.13.0` -> `0.14.0`" in out_md.read_text()


def test_long_prompt_deterministic() -> None:
    p1 = rb.make_long_prompt(4096)
    p2 = rb.make_long_prompt(4096)
    assert p1 == p2
    assert len(p1.splitlines()) > 200


def test_version_tuple_ordering() -> None:
    assert rb.parse_version("xe-serve 0.9.0 (commit abcdef123456)") == "0.9.0"
    assert rb.parse_version("xe-serve 0.14.0") == "0.14.0"
    assert rb.version_tuple("0.9.0") == (0, 9, 0)
    assert rb.version_tuple("0.13.0") == (0, 13, 0)
    assert rb.version_tuple("0.14.0") == (0, 14, 0)
    assert rb.version_tuple("0.9.0") < rb.version_tuple("0.14.0")
    assert rb.version_tuple("0.13.0") < rb.version_tuple("0.14.0")
    assert rb.version_tuple("0.14.0") < rb.version_tuple("1.0.0")
    assert rb.version_tuple("unknown") == (0, 0, 0)


if __name__ == "__main__":
    test_parse_cli_metrics()
    test_estimate_qwen4_vram_capacity_b70()
    test_percentiles_and_delta()
    test_comparison_markdown()
    test_long_prompt_deterministic()
    test_version_tuple_ordering()
    print("test_xe_release_bench: ALL PASSED")
