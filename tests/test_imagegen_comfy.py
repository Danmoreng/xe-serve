#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Offline checks for the fixed 4.6 ComfyUI reference, no model files needed."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1] / "tools/imagegen"
sys.path.insert(0, str(TOOLS))
import comfy_reference as ref
import decode_reference as decoder
import compare_runs


class Reference(unittest.TestCase):
    def test_benchmark_matching(self):
        pack = dict(complete=True, mode="inputs", comfy_revision=ref.REVISION, precision="int8_convrot",
                    token_ids=[1], token_ids_green=[2], sha256={"inputs.safetensors": "digest"}, sigmas=[1, 0])
        base = dict(pack, mode="bench", results=[], manifest_sha256="manifest")
        native = dict(base, inputs_sha256="digest", results=[], layers=34, steps=12)
        for label, caption, seed in ref.cases(2):
            green = caption == ref.ALT_CAPTION
            common = dict(case=label, seed=seed, through_png_s=1)
            base["results"].append(dict(common, caption=caption, token_ids=[2 if green else 1],
                                        sigmas=pack["sigmas"], conditioning_reused=label == "new_seed"))
            native["results"].append(dict(common, step_ms=[1]*12, circle="green" if green else "orange",
                                          in_loop_upload_bytes=0, h2d_bytes=3 << 20,
                                          encoder_upload_bytes=0, dit_load_bytes=0))
        compare_runs.match(base, native, pack)
        for key, value in (("seed", 7), ("circle", "green"), ("h2d_bytes", 5), ("through_png_s", float("nan"))):
            with patch.dict(native["results"][1], {key: value}), self.assertRaises(ValueError):
                compare_runs.match(base, native, pack)

    def test_graph(self):
        graph = ref.graph()
        seen = set()
        for key, node in graph.items():
            for value in node["inputs"].values():
                if isinstance(value, list):
                    self.assertIn(value[0], seen)
                    self.assertEqual(value[1], 0)
            seen.add(key)
        self.assertEqual([x["class_type"] for x in graph.values()], [
            "CLIPLoader", "CLIPTextEncode", "UNETLoader", "BasicGuider", "EmptyFlux2LatentImage",
            "RandomNoise", "KSamplerSelect", "Ideogram4Scheduler", "SamplerCustomAdvanced",
            "VAELoader", "VAEDecode", "SaveImage"])
        self.assertEqual(graph["2"]["inputs"]["text"], ref.CAPTION)
        self.assertEqual(graph["5"]["inputs"], dict(width=1024, height=1024, batch_size=1))
        self.assertEqual(graph["6"]["inputs"]["noise_seed"], 42)
        graph["6"]["inputs"]["noise_seed"] = 43
        self.assertEqual(graph, ref.graph(seed=43))
        self.assertEqual(graph["7"]["inputs"]["sampler_name"], "euler")
        self.assertEqual(graph["8"]["inputs"], dict(steps=12, width=1024, height=1024,
                                                     mu=1.25, std=2.25, alpha=0.25))
        self.assertEqual(graph["11"]["inputs"]["samples"], ["9", 0])

    def test_warm_comparisons(self):
        cases = list(ref.cases(2))
        self.assertEqual(len(cases), 5)
        for previous, (kind, caption, seed) in zip(cases, cases[1:]):
            self.assertEqual(previous[1] == caption, kind == "new_seed")
            self.assertEqual(previous[2] == seed, kind == "changed_caption")
        timings = ref.summary([dict(case=c[0], through_png_s=t)
                               for c, t in zip(cases, [50, 20, 40, 30, 60])])
        self.assertEqual(timings["new_seed"], dict(count=2, median_s=25, min_s=20, max_s=30))

    def test_schedule_and_tokens(self):
        grid = [1.0 - i / 13 for i in range(1, 14)]
        ref.check_schedule(grid)
        for wrong in [grid[:-1], grid[:-1] + [0.01], [float("nan")] + grid[1:], grid[::-1]]:
            with self.assertRaises(ValueError):
                ref.check_schedule(wrong)
        pairs = [(i, 1.0) for i in range(29)]
        self.assertEqual(ref.tokens({"qwen3vl_8b": [pairs]}), list(range(29)))
        for wrong in [pairs[:-1], pairs[:-1] + [(12, 0.1)], pairs + [(12, 1.0)]]:
            with self.assertRaises(ValueError):
                ref.tokens({"qwen3vl_8b": [wrong]})

    def test_source_pinning(self):
        with patch("subprocess.check_output", side_effect=[ref.REVISION, " M nodes.py"]):
            with self.assertRaisesRegex(ValueError, "modified"):
                ref.source_check(Path("."))
        with patch("subprocess.check_output", return_value="dc9ffe6"):
            with self.assertRaisesRegex(ValueError, "differs"):
                ref.source_check(Path("."))

    def test_plan_and_component_identity(self):
        data = json.loads((TOOLS / "ideogram46-int8.json").read_text())
        with tempfile.TemporaryDirectory() as tmp, patch("subprocess.run") as run:
            manifest = Path(tmp) / "manifest.json"
            manifest.write_text(json.dumps(data))
            run.return_value = subprocess.CompletedProcess([], 0, '{"fits":true}', '')
            files, precision, _ = ref.manifest_check(manifest, "planner")
            self.assertEqual(precision, "int8_convrot")
            self.assertEqual(ref.graph(files=files)["3"]["inputs"]["unet_name"],
                             "ideogram_4.6_int8_convrot.safetensors")
            self.assertEqual(run.call_args.args[0], ["planner", "plan", manifest])
            run.return_value = subprocess.CompletedProcess([], 2, '{"fits":false}', 'budget')
            with self.assertRaisesRegex(ValueError, "budget"):
                ref.manifest_check(manifest, "planner")
            data["components"]["dit"][0]["sha256"] = ref.HASHES["bf16"]["dit"]
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                ref.manifest_check(manifest, "planner")
            data["request"]["text_rows"] = 256
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "text rows"):
                ref.manifest_check(manifest, "planner")

    def test_hybrid_rgb_metrics(self):
        same = decoder.rgb_metrics(bytes([1, 2, 3]), bytes([1, 2, 3]))
        self.assertTrue(same["exact"])
        self.assertIsNone(same["psnr_db"])
        changed = decoder.rgb_metrics(bytes([255, 0, 255]), bytes([0, 255, 0]))
        self.assertFalse(changed["exact"])
        self.assertEqual(changed["max_abs"], 255)
        self.assertEqual(changed["rmse"], 255)
        self.assertEqual(changed["psnr_db"], 0)
        self.assertEqual(changed["different_channels"], 3)
        with self.assertRaises(ValueError):
            decoder.rgb_metrics(b"rgb", b"rg")

    def test_hybrid_seed_selection(self):
        image = bytes([0, 100, 255])
        digest = hashlib.sha256(image).hexdigest()
        key = "01-new_seed/render_00001_.png"
        baseline = dict(mode="bench", complete=True, comfy_revision=ref.REVISION,
                        model_revision=ref.MODEL_REVISION, precision="int8_convrot",
                        components={"vae": {"sha256": ref.VAE_HASH}}, sha256={key: digest},
                        results=[dict(case=case, caption=caption, seed=seed, rgb_sha256=digest,
                                      placements={"decoder": {"device": "xpu:0"}})
                                 for case, caption, seed in ref.cases(1)])
        with tempfile.TemporaryDirectory() as tmp, patch.object(decoder, "read_rgb", return_value=image):
            root = Path(tmp)
            (root / key).parent.mkdir()
            (root / key).write_bytes(image)
            ref.write_json(root / "report.json", baseline)
            report = {}
            self.assertEqual(decoder.reference(root, report, 43), image)
            self.assertEqual(report["reference_png"], key)
            (root / key).write_bytes(b"altered")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                decoder.reference(root, {}, 43)
            baseline["results"][1]["caption"] = ref.ALT_CAPTION
            ref.write_json(root / "report.json", baseline)
            with self.assertRaisesRegex(ValueError, "orange-caption"):
                decoder.reference(root, {}, 43)

    def test_hybrid_latent_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "native.f32"
            raw = struct.pack("<f", 0.125) * (4096 * 128)
            path.write_bytes(raw)
            self.assertEqual(decoder.read_latent(path), raw)
            for bad in [raw[:-1], raw + bytes(1), raw[:-4] + struct.pack("<f", float("nan"))]:
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    decoder.read_latent(path)

    def test_private_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            out = ref.new_output(base / "case")
            self.assertEqual(out.stat().st_mode & 0o077, 0)
            with self.assertRaises(FileExistsError):
                ref.new_output(out)
            subprocess.run(["git", "init", "--quiet", base], check=True)
            with self.assertRaisesRegex(ValueError, "outside Git"):
                ref.new_output(base / "fixture")
            self.assertFalse((base / "fixture").exists())


if __name__ == "__main__":
    unittest.main()
