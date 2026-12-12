#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Model-free tests of the portable gallery and mode sheet. Requires Pillow."""
import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, PngImagePlugin

TOOLS = Path(__file__).resolve().parents[1] / "tools/imagegen"
sys.path.insert(0, str(TOOLS))
import compare_modes as modes
import gallery


def write(path, data):
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def payload(page):
    marker = '<script type="application/json" id="reports">'
    return json.loads(page.split(marker)[1].split("</script>")[0])


class Gallery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "results"
        self.folder = self.root / "compare #1"
        self.folder.mkdir(parents=True)
        (self.folder / "index.html").write_text("<!doctype html>")
        common = dict(complete=True, jobs_sha256="a"*64, manifest_sha256="b"*64)
        self.doc = dict(common, results=[])
        prompt = '茶</script><script>alert("caption")</script>'
        for i, name in enumerate(("warm-up", "trial-1", "trial-2")):
            self.doc["results"].append(dict(name=name, seed=2**64-1, steps=1, prompt=prompt, width=3, height=2,
                                            sampler="euler", scheduler="normal", cfg=1, denoise=1,
                                            noise_sha256="c"*64, output_size=[3, 2], ssim=0.99, max_abs=6, mae=1/3))
        for side in ("native", "comfy"):
            run = self.root / side
            pixels = run if side == "native" else run / "nested"
            pixels.mkdir(parents=True)
            rows = []
            for i, pair in enumerate(self.doc["results"]):
                png = pixels / f"case #{i}?.png"
                image = Image.new("RGB", (3, 2))
                image.putpixel((0, 0), (1, 2, 3 if side == "native" else 9))
                image.save(png)
                raw = {k:pair[k] for k in ("name", "seed", "steps", "prompt", "width", "height", "sampler",
                                            "scheduler", "noise_sha256", "cfg", "denoise")}
                raw.update(through_png_s=(1+i)*(1 if side == "native" else 2), png=str(png.relative_to(run)),
                           rgb_sha256=hashlib.sha256(image.tobytes()).hexdigest(), conditioning_reused=i>1)
                if side == "native":
                    raw["denoise_ms"] = 901.25
                else:
                    raw["png_sha256"] = hashlib.sha256(png.read_bytes()).hexdigest()
                    raw["node_s"] = {"SamplerCustomAdvanced": 1.8}
                rows.append(raw)
                pair[side+"_png"] = "../"+str(png.relative_to(self.root))
                pair[side+"_rgb_sha256"] = raw["rgb_sha256"]
                pair[side+"_reused"] = raw["conditioning_reused"]
                pair[side+"_s"] = raw["through_png_s"]
                pair[side+"_evaluations"] = 1
            mode = "generate" if side == "native" else "suite"
            self.doc[side+"_report_sha256"] = write(run / "report.json", dict(common, mode=mode, results=rows))
        self.path = self.folder / "report.json"
        write(self.path, self.doc)

    def test_cli_and_safe_template(self):
        subprocess.run([sys.executable, "-B", str(TOOLS / "gallery.py"), str(self.root), self.folder.name],
                       check=True, capture_output=True)
        page = (self.root / "gallery.html").read_text()
        self.assertNotIn(str(self.root), page)
        self.assertNotIn("</script><script>alert", page)
        self.assertNotIn("innerHTML", page)
        self.assertIn('lang="en"', page)
        for mode in ("both", "slide", "delta", "lens"):
            self.assertIn(f'data-mode="{mode}"', page)
        suite, = payload(page)
        self.assertEqual(suite["index"], "./compare%20%231/index.html")
        self.assertEqual(suite["stats"]["reduction_pct"], 50)
        first = suite["items"][0]
        self.assertEqual(first["mode_label"], "Quality · BF16")
        self.assertEqual(first["prompt"], self.doc["results"][0]["prompt"])
        self.assertEqual(first["seed"], str(2**64-1))
        self.assertEqual(first["c"], "./comfy/nested/case%20%230%3F.png")
        self.assertEqual(first["exact"], 5)
        self.assertEqual(first["match"], 5/6)
        self.assertEqual(first["native_ms"]["denoise_ms"], 901.25)
        self.assertEqual(first["node_s"]["SamplerCustomAdvanced"], 1.8)

    def test_native_render_modes(self):
        path = self.root / "native/report.json"
        native = json.loads(path.read_text())
        for mode, label, qkv, ffn in (("quality", "Quality · BF16", False, False),
                                      ("speed", "Speed · INT8", True, True),
                                      ("qkv_only", "Experimental INT8 QKV", True, False)):
            with self.subTest(mode=mode):
                run = dict(native, precision=gallery.RENDER_PRECISIONS[mode])
                for row in run["results"]:
                    row.update(qkv_int8=qkv, ffn_int8=ffn)
                doc = dict(self.doc, results=[dict(pair, qkv_int8=qkv) for pair in self.doc["results"]])
                if mode != "qkv_only":  # Legacy QKV exports had only the per-case QKV flag.
                    run["render_mode"] = doc["render_mode"] = mode
                    for pair in doc["results"]:
                        pair.update(render_mode=mode, ffn_int8=ffn)
                doc["native_report_sha256"] = write(path, run)
                write(self.path, doc)
                page = gallery.render(self.root, [self.folder.name])
                suite, = payload(page)
                self.assertEqual(suite["render_mode"], mode)
                for item in suite["items"]:
                    self.assertEqual(item["render_mode"], mode)
                    self.assertEqual(item["mode_label"], label)
                    self.assertIs(item["qkv_int8"], qkv)
                    self.assertIs(item["ffn_int8"], ffn)

    def test_native_mode_differs_from_export(self):
        for pair in self.doc["results"]:
            pair.update(render_mode="speed", qkv_int8=True, ffn_int8=True)
        write(self.path, dict(self.doc, render_mode="speed"))
        with self.assertRaisesRegex(ValueError, "comparison render mode differs"):
            gallery.render(self.root, [self.folder.name])

    def test_multiple_suites_and_repeat_medians(self):
        second = self.root / "more"
        second.mkdir()
        (second / "index.html").touch()
        group = dict(names=["trial-1", "trial-2"], native=dict(median_s=2.5), comfy=dict(median_s=5))
        write(second / "report.json", dict(self.doc, repeats=[group]))
        a, b = payload(gallery.render(self.root, [self.folder.name, second.name]))
        self.assertEqual(a["repeats"], [])
        self.assertEqual(b["repeats"][0]["native"], [2.5, 2, 3])
        self.assertEqual(b["repeats"][0]["comfy"], [5, 4, 6])
        group["names"].reverse()
        write(second / "report.json", dict(self.doc, repeats=[group]))
        with self.assertRaisesRegex(ValueError, "repeat order"):
            gallery.render(self.root, [second.name])

    def test_paths_and_symlinks(self):
        for names in ([".."], [str(self.folder)], ["../results/compare #1"], [self.folder.name]*2):
            with self.subTest(names=names), self.assertRaises(ValueError):
                gallery.render(self.root, names)
        outside = self.root.parent / "outside"
        outside.write_text("unchanged")
        index = self.folder / "index.html"
        index.unlink()
        index.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "outside"):
            gallery.render(self.root, [self.folder.name])
        (self.root / "gallery.html").symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "destination"):
            gallery.build(self.root, [self.folder.name])
        self.assertEqual(outside.read_text(), "unchanged")

    def test_reject_modified_reports_and_preserve_previous_gallery(self):
        destination = gallery.build(self.root, [self.folder.name])
        original = destination.read_bytes()
        for key, bad in (("native_s", 3), ("max_abs", 0), ("comfy_png", "../../outside.png"),
                         ("ffn_int8", True), ("render_mode", "speed"),
                         ("identical_rgb_pixels", 2), ("ssim", float("nan")), ("qkv_int8", True)):
            with self.subTest(key=key):
                (self.root.parent / "outside.png").touch()
                pair = dict(self.doc["results"][0], **{key:bad})
                write(self.path, dict(self.doc, results=[pair, *self.doc["results"][1:]]))
                with self.assertRaises(ValueError):
                    gallery.build(self.root, [self.folder.name])
                self.assertEqual(destination.read_bytes(), original)
        write(self.path, self.doc)
        raw = self.root / "native/report.json"
        raw.write_bytes(raw.read_bytes()+b" ")
        with self.assertRaisesRegex(ValueError, "report hash"):
            gallery.render(self.root, [self.folder.name])

    def test_changed_png_and_decoded_rgb(self):
        for side, message in (("comfy", "PNG hash"), ("native", "RGB hash")):
            image = self.folder / self.doc["results"][0][side+"_png"]
            saved = image.read_bytes()
            Image.new("RGB", (3, 2)).save(image)
            with self.assertRaisesRegex(ValueError, message):
                gallery.render(self.root, [self.folder.name])
            image.write_bytes(saved)


class ModeSheet(unittest.TestCase):
    def profile(self, root, warm):
        size, steps, profile = (1024, 12, "warm") if warm else (384, 8, "samplers")
        common = dict(complete=True, jobs_sha256=modes.WARM if warm else modes.SAMPLERS, manifest_sha256="b"*64)
        names = (["orbit"] + [f"{case}-{n}" for n in range(1, 4) for case in modes.SCENES] if warm
                 else ["sampler_" + str(i) for i in range(44)] + ["dpmpp_sde_gpu"])
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("workflow", "Private workflow")
        sources = {}
        for mode, seconds in (("quality", 7), ("speed", 4), ("comfy", 10)):
            run = root / (mode + "-" + profile)
            run.mkdir()
            image = Image.new("RGB", (size, size), (seconds, 0, 0))
            image.save(run/"private.png", pnginfo=metadata)
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            rows = []
            for i, name in enumerate(names):
                seed = modes.SEEDS[name.rsplit("-", 1)[0]] if warm else 1965
                rows.append(dict(name=name, seed=seed, prompt="Private prompt", steps=steps, width=size, height=size,
                                 scheduler="ideogram4", sampler="euler" if warm else name, cfg=1, denoise=1,
                                 encoder_mode="xmx" if mode == "speed" and name.startswith("box-type") else "tiled",
                                 reference=["orbit.png"] if name.startswith("edit") else [],
                                 snapback=name.startswith("edit-snap"),
                                 qkv_int8=mode == "speed", ffn_int8=mode == "speed",
                                 noise_sha256="c"*64, png="private.png", rgb_sha256=digest, conditioning_reused=False,
                                 through_png_s=seconds + ((i-1)//4 if warm else 0)))
            doc = dict(common, mode="suite" if mode == "comfy" else "generate", device="B70", results=rows,
                       precision=gallery.RENDER_PRECISIONS.get(mode, "int8_convrot"))
            sources[mode] = (run.name, rows, write(run/"report.json", doc))
        cdir, baseline, chash = sources["comfy"]
        folders = []
        for mode in ("quality", "speed"):
            ndir, native, nhash = sources[mode]
            folder = root / ("compare-" + ndir)
            folder.mkdir()
            folders.append(folder.name)
            (folder/"index.html").touch()
            pairs = []
            for i, (row, ref) in enumerate(zip(native, baseline)):
                delta = abs(row["through_png_s"] - ref["through_png_s"])
                score = (.96, .90, .88)[(i-1)//4] if warm else .75
                pairs.append(dict(row, output_size=[size, size], ssim=score, max_abs=delta, mae=delta/3,
                                  native_png=f"../{ndir}/private.png", comfy_png=f"../{cdir}/private.png",
                                  native_s=row["through_png_s"], comfy_s=ref["through_png_s"],
                                  native_rgb_sha256=row["rgb_sha256"], comfy_rgb_sha256=ref["rgb_sha256"],
                                  native_reused=False, comfy_reused=False,
                                  native_evaluations=steps, comfy_evaluations=steps))
            groups = [dict(names=names[i::4], median_ssim=.9, native=dict(median_s=pairs[i+4]["native_s"]),
                           comfy=dict(median_s=11)) for i in range(1, 5)] if warm else []
            write(folder/"report.json", dict(common, results=pairs, render_mode=mode, repeats=groups,
                                              native_report_sha256=nhash, comfy_report_sha256=chash))
        return folders

    def test_self_contained_mode_cli(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            folders = self.profile(root, True) + self.profile(root, False)
            subprocess.run([sys.executable, "-B", TOOLS/"compare_modes.py", root, *folders],
                           check=True, capture_output=True, timeout=30)
            page = (root/"Quality-Speed.html").read_text()
            for value in (work, "Private prompt", "private.png", "__DATA__", "https://"):
                self.assertNotIn(value, page)
            cases = json.loads(page.split('id="cases">')[1].split("</script>")[0])
            self.assertEqual([r["label"] for r in cases], [*modes.SCENES.values(), "Lighthouse"])
            for i, case in enumerate(cases):
                self.assertEqual(case["times"], [8, 5, 11] if i < 4 else [7, 4, 10])
                self.assertEqual(case["ssim"], [.9, .9] if i < 4 else [.75, .75])
                for url, red in zip(case["images"], (7, 4, 10), strict=True):
                    raw = base64.b64decode(url.removeprefix("data:image/png;base64,"), validate=True)
                    with Image.open(BytesIO(raw)) as im:
                        self.assertEqual(im.info, {})
                        self.assertEqual(im.getpixel((0, 0)), (red, 0, 0))

    def test_require_standard_workloads_and_labels(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            _, speed = self.profile(root, True)
            path = root/speed/"report.json"
            original = path.read_text()
            with patch.object(gallery, "collect", return_value=gallery.collect(root, speed)):
                with self.assertRaisesRegex(ValueError, "expected quality"):
                    modes.collect(root, speed, "quality", modes.WARM)
                with self.assertRaisesRegex(ValueError, "standard"):
                    modes.collect(root, speed, "speed", modes.SAMPLERS)
                for key, bad in (("seed", 42), ("name", "portrait-1"), ("steps", 8), ("snapback", True),
                                 ("encoder_mode", "tiled"), ("output_size", [384, 384])):
                    doc = json.loads(original)
                    doc["results"][2][key] = bad
                    write(path, doc)
                    with self.subTest(key=key), self.assertRaises(ValueError):
                        modes.collect(root, speed, "speed", modes.WARM)

    def test_mismatched_sources_leave_existing_sheet(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            output = root/"Quality-Speed.html"
            output.write_text("unchanged")
            for manifest, source in (("other", "reference"), ("same", "other")):
                docs = [("same", "reference", []), (manifest, source, [])]
                with patch.object(modes, "collect", side_effect=docs), self.assertRaisesRegex(ValueError, "different"):
                    modes.build(root, "a", "b", "c", "d")
                self.assertEqual(output.read_text(), "unchanged")


if __name__ == "__main__":
    unittest.main()
