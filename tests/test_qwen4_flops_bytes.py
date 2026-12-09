#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Unit tests for skills/xe-serve-kernel-pr/scripts/qwen4_flops_bytes.py (CPU only, no model files).

    python3 tests/test_qwen4_flops_bytes.py
"""
import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "skills" / "xe-serve-kernel-pr" / "scripts" / "qwen4_flops_bytes.py"
spec = importlib.util.spec_from_file_location("qwen4_flops_bytes", SCRIPT)
fb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fb)

# Qwen4-35B-A3B text geometry (3 linear-attention layers then 1 full-attention layer, 10 times).
TEXT = {
    "model_type": "qwen4_moe_text",
    "hidden_size": 2048,
    "num_hidden_layers": 40,
    "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "linear_num_key_heads": 16,
    "linear_key_head_dim": 128,
    "linear_num_value_heads": 32,
    "linear_value_head_dim": 128,
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 128,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "vocab_size": 248320,
}


def write_config(tmp, text):
    p = Path(tmp) / "config.json"
    p.write_text(json.dumps({"text_config": text}))
    return str(p)


def run(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = fb.main(argv)
    return rc, out.getvalue()


class GeometryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cfg = write_config(self.tmp.name, TEXT)

    def by_name(self):
        mms, _, _ = fb.load_geometry(self.cfg)
        return {m.name: m for m in mms}

    def test_projection_shapes_match_the_engine_layout(self):
        m = self.by_name()
        self.assertEqual((m["gdn in_proj_qkvz"].k, m["gdn in_proj_qkvz"].n, m["gdn in_proj_qkvz"].layers), (2048, 12288, 30))
        self.assertEqual((m["gdn out_proj"].k, m["gdn out_proj"].n), (4096, 2048))
        self.assertEqual((m["qsa qkv_gate_proj"].k, m["qsa qkv_gate_proj"].n, m["qsa qkv_gate_proj"].layers), (2048, 9216, 10))
        self.assertEqual((m["shared sh_gate_up"].n, m["shared sh_down"].k), (1024, 512))
        self.assertEqual(m["gdn in_proj_ab"].n, 64)
        self.assertEqual(m["qsa idx_qk"].n, 640)

    def test_dense_macs_per_token(self):
        mms, _, _ = fb.load_geometry(self.cfg)
        dense = sum(m.macs_per_token for m in mms if m.group == "dense")
        self.assertEqual(dense, 1_405_091_840)

    def test_dense_w8a8_8k_prefill_is_23_02_tflop(self):
        rc, out = run([self.cfg, "--mode", "prefill", "--tokens", "8192", "--only", "dense", "--json"])
        self.assertEqual(rc, 0)
        res = json.loads(out)
        self.assertEqual(res["flops"], 2 * 1_405_091_840 * 8192)
        self.assertEqual(round(res["tflop"], 2), 23.02)

    def test_routed_experts_flops_do_not_depend_on_distinct_experts(self):
        mms, _, _ = fb.load_geometry(self.cfg)
        routed = sum(m.macs_per_token for m in mms if m.group == "experts")
        self.assertEqual(routed, 40 * 8 * (2048 * 1024 + 512 * 2048))

    def test_decode_one_row_touches_exactly_top_k_experts(self):
        self.assertAlmostEqual(fb.distinct_experts(256, 8, 1), 8.0)
        self.assertLess(fb.distinct_experts(256, 8, 16), 16 * 8)

    def test_decode_bytes_for_one_row(self):
        rc, out = run([self.cfg, "--mode", "decode", "--rows", "1", "--dense-bits", "8", "--expert-bits", "4",
                       "--lm-head-bits", "16", "--json"])
        res = {c["name"]: c["bytes"] for c in json.loads(out)["components"]}
        self.assertEqual(res["routed gate_up"], 40 * 2048 * 1024 * 8 * 4 / 8)
        self.assertEqual(res["gdn out_proj"], 4096 * 2048 * 30 * 8 / 8)
        self.assertEqual(res["router"], 2048 * 256 * 40 * 2)  # BF16, fixed by the layout

    def test_missing_bits_print_na_and_mark_bytes_partial(self):
        rc, out = run([self.cfg, "--mode", "decode", "--rows", "1", "--dense-bits", "8"])
        self.assertIn("n/a", out)
        self.assertIn("(partial)", out)

    def test_utilization_is_arithmetic_on_cited_peaks_only(self):
        rc, out = run([self.cfg, "--mode", "prefill", "--tokens", "8192", "--only", "dense", "--time-ms", "100",
                       "--peak-tops", "230.21", "--json"])
        res = json.loads(out)
        self.assertAlmostEqual(res["achieved_tops"], 230.209, delta=0.01)
        self.assertAlmostEqual(res["compute_utilization"], 1.0, delta=1e-3)
        rc, out = run([self.cfg, "--mode", "prefill", "--tokens", "8192", "--only", "dense", "--time-ms", "100", "--json"])
        self.assertNotIn("compute_utilization", json.loads(out))


class FailClosedTest(unittest.TestCase):
    def check_rejects(self, text, needle):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as cm:
                fb.load_geometry(write_config(tmp, text))
            self.assertIn(needle, str(cm.exception))

    def test_wrong_model_type(self):
        self.check_rejects({**TEXT, "model_type": "qwen3_5_text"}, "model_type")

    def test_missing_key(self):
        text = dict(TEXT)
        del text["num_experts"]
        self.check_rejects(text, "num_experts")

    def test_layer_count_mismatch(self):
        self.check_rejects({**TEXT, "num_hidden_layers": 39}, "layer_types")

    def test_unknown_layer_type(self):
        self.check_rejects({**TEXT, "layer_types": ["mamba"] * 40}, "unknown layer_types")

    def test_top_k_above_expert_count(self):
        self.check_rejects({**TEXT, "num_experts_per_tok": 512}, "num_experts_per_tok")


if __name__ == "__main__":
    unittest.main(verbosity=2)
