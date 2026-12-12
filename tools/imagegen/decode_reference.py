#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Validate a native 1024² final latent using the pinned ComfyUI XPU VAE.

Input is 4096 x 128 little-endian FP32, in Ideogram patch order before
process_out. This hybrid image comparison is separate from all benchmarks.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys

import comfy_reference as ref
from comfy_reference import require


def read_latent(path):
    with path.open("rb") as f:
        data = f.read(4096 * 128 * 4 + 1)
    require(len(data) == 4096 * 128 * 4, "expected exactly 4096 x 128 FP32 values")
    require(all(math.isfinite(x) for x, in struct.iter_unpack("<f", data)), "nonfinite latent")
    return data


def unpack(data):
    import numpy as np
    import torch

    # Last dimension is (patch_y, patch_x, channel). The ComfyUI latent
    # stores (channel, patch_y, patch_x) before its two grid dimensions.
    z = torch.from_numpy(np.frombuffer(data, dtype="<f4").astype(np.float32, copy=True))
    return z.reshape(1, 64, 64, 2, 2, 32).permute(0, 5, 3, 4, 1, 2).reshape(1, 128, 64, 64).contiguous()


def read_rgb(path):
    from PIL import Image

    with Image.open(path) as image:
        require(image.format == "PNG" and image.size == (1024, 1024) and image.mode == "RGB",
                "expected a 1024 x 1024 RGB PNG")
        require(any(a != b for a, b in image.getextrema()), "constant RGB image")
        return image.tobytes()


def rgb_metrics(expected, actual):
    """Absolute sample errors in 8-bit units. Exact matches have unbounded PSNR."""
    require(len(actual) == len(expected) > 0 and len(actual) % 3 == 0, "mismatched RGB8 buffers")
    counts = Counter(abs(a - b) for a, b in zip(expected, actual))
    n = len(actual)
    rmse = math.sqrt(sum(d*d*c for d, c in counts.items()) / n)
    return dict(exact=rmse == 0, different_channels=n - counts[0], max_abs=max(counts),
                mean_abs=sum(d*c for d, c in counts.items()) / n, rmse=rmse,
                psnr_db=20 * math.log10(255 / rmse) if rmse else None)


def reference(capture, report, seed=42):
    path = capture / "report.json"
    baseline = json.loads(path.read_text(encoding="utf-8"))
    require(baseline["mode"] in ("capture", "bench") and baseline["complete"] is True and
            baseline["comfy_revision"] == ref.REVISION and
            baseline["model_revision"] == ref.MODEL_REVISION and
            baseline["components"]["vae"]["sha256"] == ref.VAE_HASH,
            "need a complete capture or benchmark using the pinned ComfyUI checkout and VAE")
    # Seed 43 occurs twice in the benchmark. Only the orange case reuses the first caption.
    label = {42: "cold_models", 43: "new_seed"}[seed]
    matches = [(index, row) for index, row in enumerate(baseline["results"])
               if row["caption"] == ref.CAPTION and row["seed"] == seed and row["case"] == label]
    require(len(matches) == 1, f"need one orange-caption reference for seed {seed}")
    index, result = matches[0]
    directory = capture if baseline["mode"] == "capture" else capture / f"{index:02d}-{label}"
    png, = directory.glob("render_*.png")
    png_key = str(png.relative_to(capture))
    require(ref.sha256(png) == baseline["sha256"][png_key], "reference PNG digest mismatch")
    rgb = read_rgb(png)
    require(hashlib.sha256(rgb).hexdigest() == result["rgb_sha256"], "reference RGB digest mismatch")
    report.update(seed=seed, reference_png=png_key, capture_sha256=ref.sha256(path),
                  reference_rgb_sha256=result["rgb_sha256"],
                  precision=baseline["precision"], reference_decoder=result["placements"]["decoder"])
    return rgb


def decode(methods, vae_file, data, out, report):
    import torch
    from comfy import model_management as mm
    from comfy.latent_formats import Ideogram46

    with torch.inference_mode():
        z = unpack(data).to(mm.get_torch_device())
        samples = Ideogram46().process_out(z).to(mm.intermediate_device())
        require(torch.isfinite(samples).all(), "nonfinite VAE input")
        vae = methods["VAELoader"](vae_name=vae_file.name)[0]
        calls = []

        def observe(module, args, output):
            require(output.device.type == "xpu" and output.shape == (1, 3, 1024, 1024),
                    "CPU fallback or tiled decode")
            require(torch.isfinite(output).all(), "nonfinite pre-clamp RGB")
            calls.append(dict(device=str(output.device), dtype=str(output.dtype)))

        with vae.first_stage_model.decoder.register_forward_hook(observe):
            pixels = methods["VAEDecode"](samples={"samples": samples}, vae=vae)[0]
        torch.xpu.synchronize()
        require(calls == [report["reference_decoder"]], "decoder placement or precision mismatch")
        require(torch.isfinite(pixels).all(), "nonfinite RGB")
        save = methods["SaveImage"]
        save.__self__.output_dir = str(out)
        result = save(images=pixels, filename_prefix="hybrid")
        return out / result["ui"]["images"][0]["filename"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy", required=True, type=Path)
    parser.add_argument("--vae", required=True, type=Path, help="pinned flux2-vae.safetensors")
    parser.add_argument("--latent", required=True, type=Path)
    parser.add_argument("--capture", required=True, type=Path, help="comfy_reference.py capture or bench directory")
    parser.add_argument("--seed", type=int, choices=(42, 43), default=42,
                        help="orange-caption reference seed (43 requires bench)")
    parser.add_argument("--out", required=True, type=Path, help="new directory outside Git")
    args = parser.parse_args()
    comfy = args.comfy.resolve()
    vae = args.vae.resolve()
    require(vae.suffix == ".safetensors" and ref.sha256(vae) == ref.VAE_HASH, "wrong VAE or SHA-256")
    data = read_latent(args.latent)
    report = dict(mode="hybrid_reference_decode", comfy_revision=ref.source_check(comfy),
                  vae_sha256=ref.VAE_HASH, latent_sha256=hashlib.sha256(data).hexdigest(),
                  decoder_script_sha256=ref.sha256(Path(__file__)))
    expected = reference(args.capture, report, args.seed)
    out = ref.new_output(args.out)
    try:
        methods = ref.setup(comfy, False, {"vae": vae}, report)
        path = decode(methods, vae, data, out, report)
        actual = read_rgb(path)
        report.update(png=path.name, png_sha256=ref.sha256(path),
                      rgb_sha256=hashlib.sha256(actual).hexdigest(),
                      rgb8=rgb_metrics(expected, actual), complete=True)
    except BaseException as exc:
        report.update(complete=False, error=str(exc))
        raise
    finally:
        ref.write_json(out / "report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"Hybrid decode refused: {error}")
