#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Verify the five fixed B70 benchmark cases and compare saved RGB8 outputs."""
import argparse
import json
import math
from pathlib import Path
import sys

import comfy_reference as ref
from comfy_reference import require
from compare_png import compare


def match(comfy, native, inputs):
    require(all(r["complete"] is True for r in (comfy, native, inputs)), "incomplete run")
    require(comfy["mode"] == native["mode"] == "bench" and inputs["mode"] == "inputs", "wrong mode")
    require(comfy["precision"] == inputs["precision"] == "int8_convrot"
            and comfy["manifest_sha256"] == native["manifest_sha256"]
            and comfy["comfy_revision"] == inputs["comfy_revision"] == ref.REVISION
            and native["inputs_sha256"] == inputs["sha256"]["inputs.safetensors"], "mismatched inputs")
    fixed = list(ref.cases(2))
    require(native["layers"] == 34 and native["steps"] == 12, "wrong native workload")
    require(len(comfy["results"]) == len(native["results"]) == len(fixed), "expected five cases")
    for (label, caption, seed), a, b in zip(fixed, comfy["results"], native["results"]):
        green = caption == ref.ALT_CAPTION
        require(a["case"] == b["case"] == label and a["seed"] == b["seed"] == seed
                and a["caption"] == caption and b["circle"] == ("green" if green else "orange")
                and a["token_ids"] == inputs["token_ids_green" if green else "token_ids"]
                and a["sigmas"] == inputs["sigmas"], "mismatched caption, tokens, schedule or seed")
        require(all(math.isfinite(r["through_png_s"]) and r["through_png_s"] > 0 for r in (a, b)),
                "invalid latency")
        require(a["conditioning_reused"] == (label == "new_seed") and b["in_loop_upload_bytes"] == 0
                and len(b["step_ms"]) == 12, "unexpected caching or denoiser behavior")
        if label == "new_seed":
            require(b["h2d_bytes"] == 3 << 20 and b["encoder_upload_bytes"] == b["dit_load_bytes"] == 0,
                    "unexpected weight upload on new seed")


def compare_runs(left, right, inputs):
    def report(folder):
        return json.loads((folder / "report.json").read_text(encoding="utf-8"))

    a, b, pack = map(report, (left, right, inputs))
    match(a, b, pack)
    require(ref.sha256(inputs / "inputs.safetensors") == b["inputs_sha256"], "changed input bundle")
    timing = {}
    native = ref.summary(b["results"])
    for key, base in ref.summary(a["results"]).items():
        run = native[key]
        timing[key] = dict(comfy=base, native=run,
                           median_reduction_pct=100 * (1 - run["median_s"] / base["median_s"]))
    pairs = []
    for i, (x, y) in enumerate(zip(a["results"], b["results"])):
        label = x["case"]
        png, = (left / f"{i:02d}-{label}").glob("render_*.png")
        require(y["png"] == f"{i}-{label}.png", "unexpected filename")
        result = compare(png, right / y["png"])
        require(result["reference_rgb_sha256"] == x["rgb_sha256"]
                and result["rgb_sha256"] == y["rgb_sha256"], "changed image")
        pairs.append(dict(case=label, seed=x["seed"], circle=y["circle"], **result))
    return dict(manifest_sha256=b["manifest_sha256"], inputs_sha256=b["inputs_sha256"],
                comfy_keep_models=a.get("keep_models", False), timings=timing, pairs=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("comfy", "native", "inputs"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(compare_runs(args.comfy, args.native, args.inputs), indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as exc:
        sys.exit(f"Comparison refused: {exc}")
