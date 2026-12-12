#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Build ROOT/gallery.html from one or more compare_suite.py output folders."""
from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import statistics
import tempfile
from urllib.parse import quote

TEMPLATE = Path(__file__).with_name("gallery.html")
RENDER_PRECISIONS = {
    "quality": "int8_convrot_to_bf16",
    "speed": "int8_convrot_dit_w8a8",
    "qkv_only": "int8_convrot_qkv_w8a8_other_bf16",
}
MODE_LABELS = {"quality": "Quality · BF16", "speed": "Speed · INT8", "qkv_only": "Experimental INT8 QKV"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def render_mode(run):
    """Resolve the single native mode shared by all cases in a measured run or comparison."""
    if "precision" in run:
        mode = next((key for key, value in RENDER_PRECISIONS.items() if value == run["precision"]), None)
        require(mode is not None, "unknown native precision")
        require(run.get("render_mode", mode) == mode, "render mode conflicts with native precision")
    elif "render_mode" in run:
        mode = run["render_mode"]
        require(isinstance(mode, str) and mode in RENDER_PRECISIONS, "unknown native render mode")
    else:
        # Legacy comparisons recorded just the per-case flags, or neither
        # flag before the first INT8 projection experiment.
        first = run["results"][0]
        mode = "speed" if first.get("ffn_int8") else "qkv_only" if first.get("qkv_int8") else "quality"
    for row in run["results"]:
        require(row.get("render_mode", mode) == mode, "inconsistent native render mode")
        require(row.get("qkv_int8", False) is (mode != "quality"), "inconsistent QKV precision")
        require(row.get("ffn_int8", False) is (mode == "speed"), "inconsistent FFN precision")
    return mode


def number(value):
    return type(value) in (float, int) and math.isfinite(value)


def local(root, folder, name):
    """Allow relative sibling references, but never follow a link outside the run tree."""
    require(isinstance(name, str) and name and not Path(name).is_absolute(), "expected a relative path")
    path = (folder / name).resolve(strict=True)
    require(path.is_relative_to(root) and path.is_file(), f"file outside run tree: {name}")
    return path


def url(root, path):
    return "./" + quote(path.relative_to(root).as_posix())


def report(folder, expected=None):
    raw = local(folder, folder, "report.json").read_bytes()
    if expected is not None:
        require(hashlib.sha256(raw).hexdigest() == expected, f"report hash mismatch in {folder.name}")
    doc = json.loads(raw)
    require(doc["complete"] is True and isinstance(doc["results"], list) and doc["results"],
            f"incomplete report in {folder.name}")
    return doc


def source(root, folder, comparison, side):
    # ComfyUI saves each case in a subdirectory. Find the report that owns its PNG.
    first = local(root, folder, comparison["results"][0][side + "_png"])
    for directory in first.parents:
        if directory == root:
            break
        if (directory / "report.json").is_file():
            digest = comparison[side + "_report_sha256"]
            require(isinstance(digest, str), f"missing {side} report digest")
            doc = report(directory, digest)
            for key in ("manifest_sha256", "jobs_sha256"):
                require(doc[key] == comparison[key], f"{side} {key} mismatch")
            require(doc["mode"] == ("generate" if side == "native" else "suite"), "wrong source report")
            return directory, doc
    raise ValueError(f"missing {side} source report")


def verify_png(path, row, pair, side):
    from PIL import Image

    require(path.suffix.lower() == ".png", "expected a PNG file path")
    raw = path.read_bytes()
    if "png_sha256" in row:
        require(hashlib.sha256(raw).hexdigest() == row["png_sha256"], f"{path.name}: PNG hash mismatch")
    with Image.open(BytesIO(raw)) as im:
        require(im.format == "PNG" and im.mode == "RGB" and im.n_frames == 1, "expected one RGB PNG")
        require(list(im.size) == pair["output_size"], f"{path.name}: unexpected dimensions")
        require(hashlib.sha256(im.tobytes()).hexdigest() == row["rgb_sha256"] == pair[side + "_rgb_sha256"],
                f"{path.name}: RGB hash mismatch")
        return im.copy()


def item(root, folder, pair, sources, index, mode):
    from PIL import ImageChops

    name = pair["name"]
    require(isinstance(name, str) and name, "missing case name")
    require(all(isinstance(pair[k], str) for k in ("prompt", "sampler", "scheduler")), f"{name}: invalid text")
    require(isinstance(pair.get("negative", ""), str), f"{name}: invalid negative prompt")
    require(type(pair["steps"]) is int and pair["steps"] > 0, f"{name}: invalid step count")
    require(type(pair["seed"]) is int and 0 <= pair["seed"] < 2**64, f"{name}: invalid seed")
    require(number(pair["ssim"]) and -1 <= pair["ssim"] <= 1, f"{name}: invalid SSIM")
    require(number(pair["mae"]) and 0 <= pair["mae"] <= 255, f"{name}: invalid MAE")
    fields = ("name", "prompt", "steps", "sampler", "scheduler", "native_s", "comfy_s", "ssim", "mae",
              "native_evaluations", "comfy_evaluations", "native_reused", "comfy_reused", "cfg", "denoise")
    data = {k: pair[k] for k in fields}
    data.update(seed=str(pair["seed"]), negative=pair.get("negative", ""))
    images = []
    for side, (directory, run) in sources.items():
        row = run["results"][index]
        for key in ("name", "seed", "prompt", "steps", "sampler", "scheduler", "width", "height", "noise_sha256"):
            require(row[key] == pair[key], f"{name}: {side} {key} mismatch")
        require(row.get("negative", "") == data["negative"], f"{name}: {side} negative prompt mismatch")
        for key in ("cfg", "denoise"):
            require(number(pair[key]) and abs(row[key] - pair[key]) <= 1e-6, f"{name}: {side} {key} mismatch")
        seconds = pair[side + "_s"]
        require(number(seconds) and seconds > 0 and seconds == row["through_png_s"], f"{name}: invalid timing")
        require(type(row["conditioning_reused"]) is bool and pair[side + "_reused"] is row["conditioning_reused"],
                f"{name}: inconsistent cache flag")
        calls = pair[side + "_evaluations"]
        require(type(calls) is int and calls > 0 and calls == row.get("denoiser_calls", calls),
                f"{name}: inconsistent model call count")
        path = local(root, folder, pair[side + "_png"])
        require(path == local(directory, directory, row["png"]), f"{name}: unexpected {side} file")
        images.append(verify_png(path, row, pair, side))
        data[side[0]] = url(root, path)
        if side == "native":
            data.update(render_mode=mode, mode_label=MODE_LABELS[mode],
                        qkv_int8=row.get("qkv_int8", False), ffn_int8=row.get("ffn_int8", False),
                        native_ms={k: v for k, v in row.items() if k.endswith("_ms")},
                        timestep_reused=row.get("timestep_reused"), vae_hits=row.get("vae_cache_hits", 0))
        else:
            data["node_s"] = row.get("node_s", {})
    for phases in (data["native_ms"], data["node_s"]):
        require(isinstance(phases, dict) and all(number(x) and x >= 0 for x in phases.values()),
                f"{name}: invalid stage timing")

    # Older comparison files did not include exact pixel counts. Compute them
    # here as well, so they remain available when file:// blocks canvas reads.
    width, height = images[0].size
    delta = ImageChops.difference(*images)
    r, g, b = delta.split()
    peak = ImageChops.lighter(r, ImageChops.lighter(g, b))
    exact = peak.histogram()[0]
    fraction = exact / (width * height)
    mae = sum((i % 256) * count for i, count in enumerate(delta.histogram())) / (3 * width * height)
    require(pair["max_abs"] == peak.getextrema()[1] and math.isclose(pair["mae"], mae, abs_tol=1e-9)
            and pair.get("identical_rgb_pixels", exact) == exact
            and pair.get("identical_rgb_fraction", fraction) == fraction, f"{name}: inconsistent RGB metrics")
    data.update(width=width, height=height, exact=exact, match=fraction, max_abs=pair["max_abs"],
                speedup=pair["comfy_s"] / pair["native_s"])
    if "edit" in pair:
        edit = pair["edit"]
        source_path = local(root, folder, edit["source"])
        key = pair["reference"][0] if pair["reference"] else pair["init"]
        digest = sources["comfy"][1]["input_image_sha256"][key]
        require(hashlib.sha256(source_path.read_bytes()).hexdigest() == digest, f"{name}: changed edit source")
        if "skipped" not in edit:
            value = edit["native"]["unchanged_rgb"]
            require(number(value) and 0 <= value <= 1, f"{name}: invalid edit fraction")
            data["preserved"] = value
    return data


def repeats(groups, items):
    """Use the interleaved trial order from compare_suite.py, excluding its warm-up."""
    require(isinstance(groups, list) and (not groups or (len(items)-1) % len(groups) == 0),
            "incomplete repeat groups")
    result = []
    for i, group in enumerate(groups, 1):
        rows = items[i::len(groups)]
        require(len(rows) >= 2 and group["names"] == [r["name"] for r in rows], "invalid repeat order")
        entry = dict(names=group["names"], ssim=statistics.median(r["ssim"] for r in rows))
        for side in ("native", "comfy"):
            times = [r[side + "_s"] for r in rows]
            entry[side] = [statistics.median(times), min(times), max(times)]
            require(group[side]["median_s"] == entry[side][0], "inconsistent repeat median")
        result.append(entry)
    return result


def collect(root, name):
    require(name not in ("", ".", "..") and Path(name).name == name, "use a direct child folder name")
    directory = (root / name).resolve(strict=True)
    require(directory.parent == root and directory.name == name and directory.is_dir(), "invalid comparison folder")
    index = local(directory, directory, "index.html")
    doc = report(directory)
    pairs = doc["results"]
    sources = {side: source(root, directory, doc, side) for side in ("native", "comfy")}
    require(all(len(run["results"]) == len(pairs) for _, run in sources.values()), "source row count mismatch")
    mode = render_mode(sources["native"][1])
    require(render_mode(doc) == mode, "comparison render mode differs from the native run")
    items = [item(root, directory, pair, sources, i, mode) for i, pair in enumerate(pairs)]
    require(len({r["name"] for r in items}) == len(items), "duplicate case name")
    native = sum(r["native_s"] for r in items)
    comfy = sum(r["comfy_s"] for r in items)
    stats = dict(native_s=native, comfy_s=comfy, reduction_pct=100 * (1 - native / comfy))
    return dict(slug=name, render_mode=mode, index=url(root, index), report=url(root, directory / "report.json"),
                items=items,
                stats=stats, ssim=statistics.median(r["ssim"] for r in items),
                repeats=repeats(doc.get("repeats", []), items))


def render(root, directories):
    root = Path(root).resolve(strict=True)
    require(root.is_dir(), "ROOT must be a directory")
    names = [str(d) for d in directories]
    require(names and len(set(names)) == len(names), "expected distinct comparison folders")
    suites = [collect(root, name) for name in names]
    # JSON is parsed as text, never as executable code. A literal </script>
    # inside a prompt must not end the inert data element.
    payload = json.dumps(suites, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace("__REPORTS__", payload)


def build(root, directories):
    root = Path(root).resolve(strict=True)
    output = root / "gallery.html"
    require(not output.is_symlink() and output != TEMPLATE.resolve(), "invalid gallery destination")
    html = render(root, directories)
    # A bad report or interrupted write must not damage a previous gallery.
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp) / output.name
        path.write_text(html, encoding="utf-8")
        path.replace(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, metavar="ROOT")
    parser.add_argument("comparisons", nargs="+", metavar="COMPARE_DIR", help="direct child folder name")
    args = parser.parse_args()
    try:
        print(build(args.root, args.comparisons))
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
