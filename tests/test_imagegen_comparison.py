#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Model-free workload matching plus optional reference-Python image checks."""
import base64
import copy
import hashlib
from html.parser import HTMLParser
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1] / "tools/imagegen"
sys.path.insert(0, str(TOOLS))
import comfy_reference as ref
import comfy_suite as suite
import compare_suite as comparison

IMAGE_DEPS = all(find_spec(name) for name in ("PIL", "numpy", "scipy"))


def reports():
    job = dict(suite.DEFAULTS, name="case", seed=2**64-1, width=256, height=256, steps=2,
               prompt='猫\n</script><script>alert("caption")</script>')
    row = dict(job, through_png_s=1., conditioning_reused=False, png="a #1.png",
               token_ids=[151644, 872, 198, 104], noise_sha256="b"*64, rgb_sha256="a"*64,
               sigmas=[.9998766, .7, 0.], eval_sigmas=[.9998766, .7])
    native = dict(mode="generate", complete=True, jobs_sha256="1"*64, manifest_sha256="2"*64, results=[row])
    comfy = dict(copy.deepcopy(native), mode="suite", comfy_revision=ref.REVISION, model_revision=ref.MODEL_REVISION,
                 keep_models=True)
    comfy["results"][0]["through_png_s"] = 2.
    return job, native, comfy


class Comparison(unittest.TestCase):
    def test_native_render_modes(self):
        _, native, comfy = reports()
        self.assertEqual(comparison.match(native, comfy), "quality")
        for mode, precision, qkv, ffn in (
                ("quality", "int8_convrot_to_bf16", False, False),
                ("speed", "int8_convrot_dit_w8a8", True, True),
                ("qkv_only", "int8_convrot_qkv_w8a8_other_bf16", True, False)):
            run = dict(native, render_mode=mode, precision=precision)
            row = dict(native["results"][0], qkv_int8=qkv, ffn_int8=ffn)
            with self.subTest(mode=mode):
                for case in (row, dict(row, render_mode=mode)):
                    self.assertEqual(comparison.match(dict(run, results=[case]), comfy), mode)
                for bad in (dict(row, render_mode="speed" if mode == "quality" else "quality"),
                            dict(row, qkv_int8=not qkv), dict(row, ffn_int8=not ffn),
                            dict(row, qkv_int8=int(qkv)), dict(row, ffn_int8=int(ffn))):
                    with self.assertRaises(ValueError):
                        comparison.match(dict(run, results=[bad]), comfy)
        for bad in (dict(native, render_mode="unknown"), dict(native, precision=None),
                    dict(native, render_mode="quality", precision="int8_convrot_dit_w8a8")):
            with self.assertRaises(ValueError):
                comparison.match(bad, comfy)
        native["results"].append(dict(native["results"][0], name="other", qkv_int8=True))
        comfy["results"].append(dict(comfy["results"][0], name="other"))
        with self.assertRaisesRegex(ValueError, "inconsistent QKV precision"):
            comparison.match(native, comfy)

    def test_interleaved_repeats(self):
        _, native, comfy = reports()
        pairs = []
        for i in range(7):
            name = f"row-{i}"
            pairs.append(dict(name=name, ssim=.97, mae=2.))
            for run in (native, comfy):
                row = dict(run["results"][0], name=name, seed=i % 2, through_png_s=(100 if not i else i))
                if run is comfy:
                    row.update(through_png_s=row["through_png_s"]*2, rgb_sha256=f"{i:064x}")
                if i:
                    run["results"].append(row)
        roots, runs = (None, None), (native, comfy)
        with patch.object(comparison, "png", return_value=(None, None)), \
                patch.object(comparison, "metrics", return_value=dict(ssim=.98, mae=1.)):
            a, b = comparison.warm_repeats(roots, runs, pairs, 3)
            self.assertEqual(a["names"], ["row-1", "row-3", "row-5"])
            self.assertEqual(a["native"]["median_s"], 3)
            self.assertEqual(a["comfy"]["min_s"], 2)
            self.assertEqual(b["native"]["max_s"], 6)
            self.assertEqual(a["reduction_pct"], 50)
            self.assertEqual(a["native"]["unique_rgb"], 1)
            self.assertEqual(a["comfy"]["unique_rgb"], 3)
            self.assertEqual(len(b["comfy"]["comparisons"]), 3)
            with self.assertRaises(ValueError):
                comparison.warm_repeats(roots, runs, pairs, 4)
            native["results"][3]["seed"] = 99
            with self.assertRaisesRegex(ValueError, "seed changed"):
                comparison.warm_repeats(roots, runs, pairs, 3)

    def test_graph(self):
        files = {role: Path(filename) for role, (_, filename) in ref.COMPONENTS.items()}
        jobs = suite.load_jobs(TOOLS / "workloads.json")
        self.assertEqual(suite.graph(jobs[0], files), ref.graph(files=files))
        extra = dict(jobs[0], name="edit", cfg=2., reference=["source.png", "other.png"], init="source.png",
                     snapback=True, denoise=.4)
        workflow = suite.graph(extra, files)
        seen = set()
        for key, node in workflow.items():
            for value in node["inputs"].values():
                if isinstance(value, list):
                    self.assertIn(value[0], seen)
            seen.add(key)
        kinds = [n["class_type"] for n in workflow.values()]
        self.assertEqual(kinds.count("VAEEncode"), 2)
        self.assertEqual(kinds.count("ReferenceLatent"), 4)
        self.assertEqual(kinds[-3:], ["VAEDecode", "Ideogram46Snapback", "SaveImage"])
        self.assertIn("CFGGuider", kinds)
        self.assertIn("SplitSigmas", kinds)

    def test_cfgpp_unit_guidance(self):
        files = {role: Path(filename) for role, (_, filename) in ref.COMPONENTS.items()}
        job, n, c = reports()
        for sampler in ("euler_cfg_pp", "cfgpp_ud10_ab", "res_multistep_ancestral_cfg_pp"):
            graph = suite.graph(dict(job, sampler=sampler, negative="letters"), files)
            texts = [node["inputs"]["text"] for node in graph.values() if node["class_type"] == "CLIPTextEncode"]
            self.assertEqual(texts, [job["prompt"], "letters"])
            guider, = [node["inputs"] for node in graph.values() if node["class_type"] == "CFGGuider"]
            self.assertEqual(guider["cfg"], 1.)
            self.assertNotEqual(guider["positive"], guider["negative"])
            for report in (n, c):
                report["results"][0].update(sampler=sampler, negative="letters", negative_token_ids=[42],
                                            denoiser_calls=4)
            nr, cr = n["results"][0], c["results"][0]
            cr["eval_sigmas"] = [.99987655, .99987655, .7, .7]
            comparison.match(n, c)
            self.assertEqual(comparison.denoiser_calls(nr, cr), (4, 4))
            with patch.dict(cr, negative_token_ids=None), self.assertRaises(ValueError):
                comparison.match(n, c)
            with patch.dict(cr, negative_token_ids=[99]), self.assertRaises(ValueError):
                comparison.match(n, c)
            with patch.dict(cr, eval_sigmas=[.99987655, .7], denoiser_calls=2):
                comparison.match(n, c)
                self.assertEqual(comparison.denoiser_calls(nr, cr), (4, 2))
            for row in (nr, cr):
                with patch.dict(row, denoiser_calls=2), self.assertRaises(ValueError):
                    comparison.match(n, c)

    def test_mask_and_custom_graph(self):
        files = {role: Path(filename) for role, (_, filename) in ref.COMPONENTS.items()}
        job = dict(name="masked", prompt="letters", seed=23, init="source.png",
                   noise_mask="brush.png", mask="preserve.png", mask_channel="green",
                   snapback=True, change_threshold=16.5, blur=0, feather=13, shade_match=False,
                   scheduler="custom", sigmas=[.9998766, .7, 1.e-8, 0])
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "jobs.json"
            for name in ("source.png", "brush.png", "preserve.png"):
                (path.parent / name).touch()
            ref.write_json(path, [job])
            row, = suite.load_jobs(path)
        self.assertEqual(row["steps"], 3)
        self.assertEqual(suite.image_paths(row), ["source.png", "preserve.png", "brush.png"])
        graph = suite.graph(row, files)

        def source(link, kind):
            node = graph[link[0]]
            self.assertEqual(node["class_type"], kind)
            self.assertEqual(link[1], 0)
            return node["inputs"]

        sample, = [node["inputs"] for node in graph.values() if node["class_type"] == "SamplerCustomAdvanced"]
        sigmas = source(sample["sigmas"], "ManualSigmas")["sigmas"]
        self.assertNotIn("e", sigmas.lower())
        self.assertEqual([suite.f32(float(x)) for x in sigmas.split(",")], row["sigmas"])
        latent = source(sample["latent_image"], "SetLatentNoiseMask")
        source(latent["samples"], "VAEEncode")
        self.assertEqual(source(latent["mask"], "LoadImageMask"), dict(image="brush.png", channel="green"))
        snap, = [node["inputs"] for node in graph.values() if node["class_type"] == "Ideogram46Snapback"]
        self.assertEqual(source(snap["mask"], "LoadImageMask"), dict(image="preserve.png", channel="green"))
        for key in suite.SNAPBACK_DEFAULTS:
            self.assertEqual(snap[key], job[key])
        shared = suite.graph(dict(row, mask="brush.png"), files)
        self.assertEqual(sum(node["class_type"] == "LoadImageMask" for node in shared.values()), 1)

    def test_reject_bad_mask_and_grid_settings(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "jobs.json"
            (path.parent / "mask.png").touch()
            base = dict(name="masked", prompt="", seed=42)
            snap = dict(snapback=True, init="mask.png")
            for change in (dict(mask_channel="cyan"), dict(mask="mask.png"), dict(noise_mask="mask.png"),
                           dict(blur=8), dict(**snap, feather=513), dict(**snap, blur=-1),
                           dict(**snap, shade_match=1), dict(**snap, change_threshold=256),
                           dict(**snap, noise_mask="missing.png"), dict(**snap, mask="missing.png"),
                           dict(sigmas=[1, 0]), dict(scheduler="custom"),
                           dict(scheduler="custom", sigmas=[1, 0], denoise=.5)):
                ref.write_json(path, [base | change])
                with self.assertRaises(ValueError):
                    suite.load_jobs(path)
            for grid in ([], [0], [1, .2], [1, .8, .9, 0], [1, .999999999, 0], [1, True, 0],
                         [1.01, .5, 0], [1, 1.e-60, 0], [1-i/201 for i in range(202)]):
                ref.write_json(path, [dict(base, scheduler="custom", sigmas=grid)])
                with self.assertRaises(ValueError):
                    suite.load_jobs(path)

    def test_mask_and_custom_matching(self):
        _, n, c = reports()
        nr, cr = n["results"][0], c["results"][0]
        # Either report can predate the optional mask fields.
        nr.update(suite.EDIT_DEFAULTS)
        comparison.match(n, c)
        for report in (n, c):
            report["input_image_sha256"] = {"x.png": "f"*64, "mask.png": "a"*64}
            report["results"][0].update(init="x.png", noise_mask="mask.png", mask="mask.png",
                                        mask_channel="red", snapback=True, shade_match=False, blur=9,
                                        change_threshold=16, feather=42, scheduler="custom",
                                        sigmas=[.9998766, 1.e-8, 0.], eval_sigmas=[.9998766, 1.e-8])
        nr["sigmas"] = [suite.f32(x) for x in cr["sigmas"]]
        comparison.match(n, c)
        for key, changed in (("mask", None), ("noise_mask", "x.png"), ("mask_channel", "blue"),
                             ("shade_match", True), ("blur", 7), ("change_threshold", 15),
                             ("feather", 14), ("sigmas", [.9998766, 1.e-9, 0.])):
            with patch.dict(nr, {key: changed}), self.assertRaises(ValueError):
                comparison.match(n, c)
        with patch.dict(n["input_image_sha256"], {"mask.png": "c"*64}), self.assertRaises(ValueError):
            comparison.match(n, c)
        for report in (n, c):
            del report["input_image_sha256"]["mask.png"]
        with self.assertRaisesRegex(ValueError, "missing input digest"):
            comparison.match(n, c)

    def test_invalid_workloads(self):
        with tempfile.TemporaryDirectory() as work:
            jobs = Path(work) / "jobs.json"
            base = dict(name="test", prompt="", seed=0)
            for change in (dict(name="../other"), dict(seed=-1), dict(seed=2**64), dict(width=241),
                           dict(denoise=0), dict(snapback=True), dict(negative="ignored"), dict(incorrect_key=42)):
                ref.write_json(jobs, [base | change])
                with self.assertRaises(ValueError):
                    suite.load_jobs(jobs)
            ref.write_json(jobs, [base, base])
            with self.assertRaises(ValueError):
                suite.load_jobs(jobs)

    def test_match_and_refuse_changed_inputs(self):
        _, n, c = reports()
        comparison.match(n, c)
        for key, value in (("complete", False), ("mode", "bench"), ("manifest_sha256", "9"*64),
                           ("jobs_sha256", "f"*64), ("results", [])):
            with patch.dict(n, {key: value}), self.assertRaises(ValueError):
                comparison.match(n, c)
        for key, value in (("seed", -1), ("prompt", "different"), ("width", 512), ("token_ids", [42]),
                           ("reference", ["image.png"]), ("init", "init.png"), ("snapback", True),
                           ("conditioning_reused", True), ("through_png_s", float("nan")), ("through_png_s", 0.),
                           ("sigmas", [.9998766, .7, .001]), ("sigmas", [.9998766, .8, 0.]),
                           ("eval_sigmas", [.9998766]), ("noise_sha256", "d"*64), ("cfg", 2),
                           ("sampler", "ddim"), ("scheduler", "simple")):
            with patch.dict(n["results"][0], {key: value}), self.assertRaises(ValueError):
                comparison.match(n, c)

    def test_cfg_forward_counts(self):
        _, n, c = reports()
        for report in (n, c):
            report["results"][0].update(cfg=1.5, negative="letters", negative_token_ids=[42])
        c["results"][0]["eval_sigmas"] = [.99987655, .99987655, .7, .7]
        comparison.match(n, c)
        self.assertEqual(comparison.denoiser_calls(n["results"][0], c["results"][0]), (4, 4))
        with patch.dict(n["results"][0], negative_token_ids=[99]), self.assertRaises(ValueError):
            comparison.match(n, c)
        c["results"][0]["eval_sigmas"].pop()
        with self.assertRaises(ValueError):
            comparison.match(n, c)
        self.assertFalse(comparison.same_evaluations([1, .5, .5], [1, .5], 1))
        self.assertFalse(comparison.same_evaluations([1, .5], [1, .5, 1, .5], 2))
        self.assertFalse(comparison.same_evaluations([1, 1, .5, .5], [1, .5], 2))

    def test_clipped_start_and_references(self):
        _, n, c = reports()
        for row in (n["results"][0], c["results"][0]):
            row.update(sigmas=[1., .7, 0.], eval_sigmas=[.9999, .7], sampler="dpmpp_2m_sde_gpu")
        comparison.match(n, c)
        for row in (n["results"][0], c["results"][0]):
            row["sampler"] = "euler"
        with self.assertRaises(ValueError):
            comparison.match(n, c)
        _, n, c = reports()
        n["input_image_sha256"] = {"x.png": "f"*64}
        c["input_image_sha256"] = {"x.png": "e"*64}
        with self.assertRaises(ValueError):
            comparison.match(n, c)
        with tempfile.TemporaryDirectory() as work:
            jobs = Path(work) / "jobs.json"
            ref.write_json(jobs, [dict(name="orbit", prompt="Hello", seed=str(2**64-1))])
            self.assertEqual(suite.load_jobs(jobs)[0]["seed"], 2**64-1)

    def test_cfgpp_history_unit_guidance(self):
        _, n, c = reports()
        for row in (n["results"][0], c["results"][0]):
            row.update(sampler="cfgpp_ud10_ab", cfg=1, negative_token_ids=[11], denoiser_calls=2)
        n["results"][0]["unit_cfg_fallback"] = True
        comparison.match(n, c)
        for row in (n["results"][0], c["results"][0]):
            row["sampler"] = "euler_cfg_pp"
        with self.assertRaises(ValueError):
            comparison.match(n, c)

    def test_summary(self):
        rows = [dict(native_s=1., comfy_s=2., speedup=2.), dict(native_s=3., comfy_s=1., speedup=1/3)]
        totals = comparison.timing(rows)
        self.assertEqual(totals["native_faster"], 1)
        self.assertEqual(totals["speedup"], .75)
        self.assertAlmostEqual(totals["reduction_pct"], -100/3)
        self.assertEqual(comparison.link("../test #/file?.png"), "../test%20%23/file%3F.png")

    @unittest.skipUnless(IMAGE_DEPS, "reference Python needed for RGB metrics")
    def test_metrics_and_preservation(self):
        import numpy as np
        a = np.zeros((32, 32, 3), dtype=np.uint8)
        b = a + 15
        result = comparison.metrics(a, b)
        self.assertAlmostEqual(result["ssim"], .01**2/(.01**2 + (15/255)**2), places=10)
        self.assertAlmostEqual(result["psnr_db"], 24.608978, places=5)
        self.assertEqual(result["mae"], 15.)
        self.assertEqual(result["identical_rgb_pixels"], 0)
        self.assertEqual(result["identical_rgb_fraction"], 0.)
        same = comparison.metrics(a, a)
        self.assertIsNone(same["psnr_db"])
        self.assertEqual(same["identical_rgb_pixels"], 1024)
        self.assertEqual(same["identical_rgb_fraction"], 1.)
        b[:16] = 0
        c = b.copy()
        c[:8] = 1
        # A single different channel counts as a different pixel.
        c[31, 31, 1] += 1
        partial = comparison.metrics(b, c)
        self.assertEqual(partial["identical_rgb_pixels"], 767)
        self.assertEqual(partial["identical_rgb_fraction"], 767/1024)
        c[31, 31, 1] -= 1
        stats = comparison.edit_stats(a, c, b)
        self.assertEqual(stats["native"], dict(changed_area=.5, unchanged_rgb=.25))
        self.assertEqual(stats["comfy"], dict(changed_area=.5, unchanged_rgb=.5))
        self.assertEqual(stats["changed_mae"], 0.)
        self.assertEqual(stats["remaining_mae"], .5)
        self.assertIn("skipped", comparison.edit_stats(a[:20], b, b))

    @unittest.skipUnless(IMAGE_DEPS, "reference Python needed for PNG checks")
    def test_mask_files_and_custom_grid(self):
        from PIL import Image
        job, native, comfy = reports()
        job.update(init="input.png", noise_mask="noise.png", mask="snap.png", mask_channel="red",
                   snapback=True, shade_match=False, blur=1.5, scheduler="custom", sigmas=[.987, 1.e-7, 0])
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            jobs = root / "jobs.json"
            ref.write_json(jobs, [job])
            rgb = Image.linear_gradient("L").convert("RGB")
            for path in suite.image_paths(job):
                rgb.save(root / path)
            row, = suite.load_jobs(jobs)
            for kind, report in (("native", native), ("comfy", comfy)):
                folder = root / kind
                folder.mkdir()
                record = report["results"][0]
                record.update(row, eval_sigmas=row["sigmas"][:-1])
                if kind == "native":
                    record["sigmas"] = [float(f"{s:.10g}") for s in row["sigmas"]]
                rgb.save(folder / record["png"])
                record["rgb_sha256"] = hashlib.sha256(rgb.tobytes()).hexdigest()
                report["jobs_sha256"] = ref.sha256(jobs)
                report["input_image_sha256"] = {p: ref.sha256(root / p) for p in suite.image_paths(job)}
                ref.write_json(folder / "report.json", report)
            args = root / "native", root / "comfy", root / "comparison", jobs
            result = comparison.compare(*args)
            self.assertEqual(result["results"][0]["sigmas"], row["sigmas"])
            self.assertIn("Noise mask · red", comparison.html(result))
            for name in ("noise.png", "snap.png"):
                (root / name).write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "changed reference image"):
                    comparison.compare(*args)
                rgb.save(root / name)

    @unittest.skipUnless(IMAGE_DEPS, "reference Python needed for PNG checks")
    def test_mode_exports(self):
        from PIL import Image
        _, native, comfy = reports()
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            image = Image.linear_gradient("L").convert("RGB")
            for kind, run in (("native", native), ("comfy", comfy)):
                (root / kind).mkdir()
                row = run["results"][0]
                image.save(root / kind / row["png"])
                row["rgb_sha256"] = hashlib.sha256(image.tobytes()).hexdigest()
            ref.write_json(root / "comfy/report.json", comfy)
            for mode, label in (("quality", "Quality · BF16"), ("speed", "Speed · INT8")):
                native.update(render_mode=mode)
                native["results"][0].update(render_mode=mode, qkv_int8=mode == "speed", ffn_int8=mode == "speed")
                ref.write_json(root / "native/report.json", native)
                embedded = {}
                doc = comparison.compare(root/"native", root/"comfy", root/"out", embedded=embedded)
                pair, = doc["results"]
                self.assertEqual(doc["render_mode"], mode)
                self.assertEqual(pair["render_mode"], mode)
                self.assertIs(pair["qkv_int8"], mode == "speed")
                self.assertIs(pair["ffn_int8"], mode == "speed")
                self.assertIn(label, comparison.html(doc))
                self.assertIn(label, "".join(comparison.page_parts(doc, embedded)))

    @unittest.skipUnless(IMAGE_DEPS, "reference Python needed for PNG checks")
    def test_cli_and_digests(self):
        from PIL import Image, PngImagePlugin
        job, native, comfy = reports()
        native["precision"] = "int8_convrot_qkv_w8a8_other_bf16"
        with self.assertRaisesRegex(ValueError, "inconsistent QKV precision"):
            comparison.match(native, comfy)
        native["results"][0]["qkv_int8"] = True
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            jobs = root / "input.json"
            out = root / "comparison"
            source = root / "private-original.png"
            rgb = Image.linear_gradient("L").convert("RGB")
            metadata = PngImagePlugin.PngInfo()
            metadata.add_text("workflow", "Private workflow details")
            exif = Image.Exif()
            exif[274] = 6  # Rotate 90° clockwise before comparison and export.
            rgb.transpose(Image.Transpose.ROTATE_90).save(source, pnginfo=metadata, exif=exif)
            images = {"source": rgb, "native": rgb.copy(), "comfy": rgb.copy()}
            images["native"].putpixel((3, 5), (1, 2, 3))
            images["comfy"].putpixel((3, 5), (1, 2, 4))
            comfy["input_image_sha256"] = {source.name: ref.sha256(source)}
            ref.write_json(jobs, [dict(job, reference=[source.name])])
            for kind, report in (("comfy", comfy), ("native", native)):
                directory = root / kind
                directory.mkdir()
                row = report["results"][0]
                images[kind].save(directory / row["png"], pnginfo=metadata)
                row["rgb_sha256"] = hashlib.sha256(images[kind].tobytes()).hexdigest()
                row["reference"] = [source.name]
                report["jobs_sha256"] = ref.sha256(jobs)
                ref.write_json(directory / "report.json", report)
            cmd = [sys.executable, "-B", TOOLS/"compare_suite.py", "--native", root/"native",
                   "--comfy", root/"comfy", "--jobs", jobs, "--out", out]
            subprocess.run(cmd, check=True, capture_output=True, timeout=30)
            report = json.loads((out / "report.json").read_text())
            self.assertFalse((out / "standalone.html").exists())
            pair = report["results"][0]
            self.assertEqual(pair["edit"]["native"]["unchanged_rgb"], 65535/65536)
            self.assertEqual(pair["identical_rgb_pixels"], 65535)
            self.assertEqual(pair["identical_rgb_fraction"], 65535/65536)
            self.assertEqual(report["timings"]["all"]["speedup"], 2.)
            page = (out / "index.html").read_text()
            self.assertEqual(report["render_mode"], "qkv_only")
            self.assertEqual(pair["render_mode"], "qkv_only")
            self.assertFalse(pair["ffn_int8"])
            self.assertTrue(pair["qkv_int8"])
            self.assertIn("Experimental INT8 QKV", page)
            self.assertIn("18446744073709551615", page)
            self.assertIn("../native/a%20%231.png", page)
            self.assertIn("Identical RGB pixels · Native vs ComfyUI", page)
            self.assertIn("65,535 of 65,536 (&gt;99.99%)", page)
            self.assertIn("Compared with the source", page)
            self.assertIn("Denoiser calls · Native 2 · ComfyUI 2", page)
            self.assertIn("&lt;/script&gt;", page)
            self.assertNotIn("<script>alert", page)
            self.assertNotIn("https://", page)

            portable = root / "portable"
            subprocess.run([*cmd[:-1], portable, "--standalone"], check=True, capture_output=True, timeout=30)
            for name in ("index.html", "report.json"):
                self.assertEqual((portable / name).read_bytes(), (out / name).read_bytes())
            standalone = (portable / "standalone.html").read_text()
            self.assertNotIn("report.json", standalone)
            self.assertNotIn("<script>alert", standalone)
            self.assertNotIn(source.name, standalone)
            tags = []

            class Links(HTMLParser):
                def handle_starttag(self, tag, attrs):
                    tags.append((tag, dict(attrs)))

            Links().feed(standalone)
            ids = {attr["id"] for _, attr in tags if "id" in attr}
            found = set()
            for tag, attr in tags:
                if "href" in attr:
                    self.assertTrue(attr["href"].startswith("#"))
                    self.assertIn(attr["href"][1:], ids)
                if "src" in attr:
                    self.assertEqual(tag, "img")
                    kind = attr["id"].removeprefix("pair0-")
                    found.add(kind)
                    mime, data = attr["src"].split(",", 1)
                    self.assertEqual(mime, "data:image/png;base64")
                    raw = base64.b64decode(data, validate=True)
                    self.assertNotIn(b"Private workflow details", raw)
                    with Image.open(BytesIO(raw)) as image:
                        self.assertEqual(image.info, {})
                        self.assertEqual(image.mode, "RGB")
                        self.assertEqual(image.size, images[kind].size)
                        self.assertEqual(image.tobytes(), images[kind].tobytes())
            self.assertEqual(found, set(images))
            with self.assertRaises(ValueError):
                comparison.png(root/"native", dict(row, png="../" + source.name))
            with self.assertRaises(ValueError):
                comparison.png(root/"native", dict(row, rgb_sha256="9"*64))
            source.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed reference"):
                comparison.compare(root/"native", root/"comfy", out, jobs)


if __name__ == "__main__":
    unittest.main()
