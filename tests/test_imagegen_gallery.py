#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Model-free tests of the portable gallery. Requires Pillow."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

TOOLS = Path(__file__).resolve().parents[1] / "tools/imagegen"
sys.path.insert(0, str(TOOLS))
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
        self.assertEqual(first["prompt"], self.doc["results"][0]["prompt"])
        self.assertEqual(first["seed"], str(2**64-1))
        self.assertEqual(first["c"], "./comfy/nested/case%20%230%3F.png")
        self.assertEqual(first["exact"], 5)
        self.assertEqual(first["match"], 5/6)
        self.assertEqual(first["native_ms"]["denoise_ms"], 901.25)
        self.assertEqual(first["node_s"]["SamplerCustomAdvanced"], 1.8)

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
                         ("identical_rgb_pixels", 2), ("ssim", float("nan"))):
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


if __name__ == "__main__":
    unittest.main()
