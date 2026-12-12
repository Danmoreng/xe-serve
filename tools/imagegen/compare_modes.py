#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Build a self-contained Quality-Speed.html from four standard compare_suite.py folders."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import re
import tempfile

from PIL import Image

import gallery
from gallery import require

TEMPLATE = Path(__file__).with_name("modes.html")
# Pin only the input bytes emitted by make_suite.py. The labels describe these
# exact scenes, including the structured prompt and the two ORBIT edits.
WARM = "5d9b35526937472a7ab2978ecabda815dd20e81a19e274c294533157194583de"
SAMPLERS = "29d1ee5630f19bed93e32f9a2e7e23f6fd177c49770c524a4c26b5c403631147"
SCENES = {"portrait": "Portrait", "box-type": "Structured poster", "edit": "Reference edit",
          "edit-snap": "Snapback edit"}
SEEDS = {"orbit": 42, "portrait": 71253, "box-type": 1977, "edit": 720, "edit-snap": 720}
LIGHTHOUSE = "dpmpp_sde_gpu"


def embed(root, folder, pair, source, side):
    # Recheck the pixels at export and discard all workflow, EXIF and text metadata.
    path = gallery.local(root, folder, pair[side + "_png"])
    rgb = gallery.verify_png(path, source, pair, side)
    output = BytesIO()
    Image.frombytes("RGB", rgb.size, rgb.tobytes()).save(output, "PNG", compress_level=3)
    return "data:image/png;base64," + base64.b64encode(output.getbuffer()).decode("ascii")


def collect(root, name, mode, profile):
    suite = gallery.collect(root, name)
    folder = root / name
    doc = gallery.report(folder)
    require(doc["jobs_sha256"] == profile, f"{name}: expected the standard make_suite.py workload")
    require(re.fullmatch("[0-9a-f]{64}", doc["manifest_sha256"]), "invalid manifest digest")
    _, native = gallery.source(root, folder, doc, "native")
    _, comfy = gallery.source(root, folder, doc, "comfy")
    require(suite["render_mode"] == mode and native["precision"] == gallery.RENDER_PRECISIONS[mode],
            f"{name}: expected {mode} mode")
    require("B70" in native["device"] and comfy["precision"] == "int8_convrot", "expected B70 and INT8 ConvRot")
    warm = profile == WARM
    rows = doc["results"]
    names = [row["name"] for row in rows]
    if warm:
        expected = ["orbit"] + [f"{case}-{trial}" for trial in range(1, 4) for case in SCENES]
        require(names == expected and len(suite["repeats"]) == 4, "expected four interleaved warm scenes × 3")
        indices = range(1, 5)
    else:
        require(len(rows) == 45 and LIGHTHOUSE in names and not suite["repeats"], "expected the sampler sweep")
        indices = [names.index(LIGHTHOUSE)]

    size, steps = (1024, 12) if warm else (384, 8)
    for row, source, ref in zip(rows, native["results"], comfy["results"], strict=True):
        case = row["name"].rsplit("-", 1)[0]
        encoder = "xmx" if mode == "speed" and case == "box-type" else "tiled"
        references = ["orbit.png"] if case in ("edit", "edit-snap") else []
        require(row["encoder_mode"] == source["encoder_mode"] == encoder, f"{name}: unexpected text encoder")
        require(row["width"] == row["height"] == size and row["output_size"] == [size, size]
                and row["steps"] == steps and row["cfg"] == row["denoise"] == 1
                and row["seed"] == (SEEDS[case] if warm else 1965)
                and row["scheduler"] == "ideogram4" and row["sampler"] == ("euler" if warm else row["name"])
                and all(r["snapback"] is (case == "edit-snap") and r["reference"] == references
                        for r in (row, source, ref)),
                f"{name}: unexpected scene settings")

    cases = []
    for i in indices:
        pair = rows[i]
        if warm:
            # Gallery verifies times and computes median SSIM from the individual rows.
            group = suite["repeats"][i-1]
            require(group["ssim"] == doc["repeats"][i-1]["median_ssim"], "inconsistent median SSIM")
            require(len({r["native_rgb_sha256"] for r in rows[i::4]}) == 1, "native warm renders differ")
            seconds, baseline, score = group["native"][0], group["comfy"][0], group["ssim"]
        else:
            seconds, baseline, score = pair["native_s"], pair["comfy_s"], pair["ssim"]
        image = embed(root, folder, pair, native["results"][i], "native")
        reference = embed(root, folder, pair, comfy["results"][i], "comfy") if mode == "quality" else None
        cases.append(dict(seed=str(pair["seed"]), seconds=seconds, baseline=baseline, score=score,
                          image=image, reference=reference))
    return doc["manifest_sha256"], doc["comfy_report_sha256"], cases


def render(root, quality_warm, speed_warm, quality_samplers, speed_samplers):
    manifest = None
    data = []
    for profile, quality, speed, labels in ((WARM, quality_warm, speed_warm, SCENES.values()),
                                           (SAMPLERS, quality_samplers, speed_samplers, ["Lighthouse"])):
        qm, qc, qrows = collect(root, quality, "quality", profile)
        sm, sc, srows = collect(root, speed, "speed", profile)
        require(qm == sm and (manifest is None or manifest == qm), "different manifests")
        require(qc == sc, "different ComfyUI reference runs")
        manifest = qm
        for label, q, s in zip(labels, qrows, srows, strict=True):
            require(q["seed"] == s["seed"] and q["baseline"] == s["baseline"], "mismatched comparison rows")
            data.append(dict(label=label, seed=q["seed"], times=[q["seconds"], s["seconds"], q["baseline"]],
                             ssim=[q["score"], s["score"]], images=[q["image"], s["image"], q["reference"]]))
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", payload)


def build(root, *folders):
    root = Path(root).resolve(strict=True)
    output = root / "Quality-Speed.html"
    require(not output.is_symlink(), "invalid comparison destination")
    html = render(root, *folders)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp) / output.name
        path.write_text(html, encoding="utf-8")
        path.replace(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, metavar="ROOT")
    for key in ("quality_warm", "speed_warm", "quality_samplers", "speed_samplers"):
        parser.add_argument(key, metavar=key.upper(), help="direct child folder name")
    args = parser.parse_args()
    try:
        print(build(args.root, args.quality_warm, args.speed_warm, args.quality_samplers, args.speed_samplers))
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
