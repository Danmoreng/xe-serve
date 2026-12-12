#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Compare test_imagegen_snapback --probe with the pinned CPU Comfy node. No model files."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import comfy_reference as ref


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy", required=True, type=Path)
    parser.add_argument("--probe", required=True, type=Path, help="compiled tests/test_imagegen_snapback.cpp")
    parser.add_argument("--jpeg", action="store_true", help="probe built with XE_IMAGEGEN_JPEG")
    args = parser.parse_args()
    comfy = args.comfy.resolve()
    report = {"comfy_revision": ref.source_check(comfy)}
    ref.setup(comfy, True, {}, report)
    import numpy as np
    import torch
    from PIL import Image
    from comfy_extras.nodes_ideogram4 import Ideogram46Snapback
    import folder_paths
    import nodes

    torch.set_num_threads(2)
    metrics = report["errors"] = {}

    def compare(name, expected, *inputs):
        raw = subprocess.check_output([args.probe, "--probe", *map(str, inputs)], timeout=30)
        native = np.frombuffer(raw, dtype="<f4").reshape(expected.shape)
        delta = np.abs(native - expected)
        metrics[name] = dict(max_abs=float(delta.max()), rmse=float(np.sqrt((delta ** 2).mean())),
                             rgb8_different=int(np.count_nonzero((native * 255).astype(np.uint8) !=
                                                                 (expected * 255).astype(np.uint8))))

    with tempfile.TemporaryDirectory() as work, torch.inference_mode():
        root = Path(work)
        folder_paths.set_input_directory(work)
        h, w = 151, 199
        y, x = np.indices((h, w))
        rgb = np.stack((44 + x % 137, 40 + y % 127, 50 + (x + y) % 161), -1).astype(np.uint8)
        edit = rgb + np.array([3, 5, 6], dtype=np.uint8)
        edit[(x - 81)**2 + (y - 78)**2 < 33**2] = [224, 71, 16]
        edit[:26, -17:] = [31, 59, 201]
        Image.fromarray(rgb).save(root / "ref.png")
        Image.fromarray(edit).save(root / "edit.png")
        Image.fromarray(edit).resize((192, 128)).save(root / "grid.png")
        Image.fromarray(edit).resize((128, 128)).save(root / "pass.png")
        mask = np.zeros((23, 41, 4), dtype=np.uint8)
        mask[:9, :14, 0] = 128
        mask[14:, 26:, 1] = 127
        mask[:, 32:34, 2] = 255
        mask[..., 3] = 255
        mask[5:13, 18:29, 3] = 0
        Image.fromarray(mask).save(root / "mask.png")
        Image.fromarray(rgb).save(root / "ref.bmp")
        compare("bmp", rgb / np.float32(255), root / "ref.bmp")
        if args.jpeg:
            Image.fromarray(rgb).save(root / "ref.jpg")
            compare("jpeg", np.asarray(Image.open(root / "ref.jpg")) / np.float32(255), root / "ref.jpg")
        palette = Image.fromarray(rgb).quantize(colors=32)
        palette.save(root / "palette.png", transparency=1)
        compare("palette", np.asarray(palette.convert("RGB")) / np.float32(255), root / "palette.png")
        gray = (x * 313 + y * 509).astype(np.uint16)
        Image.fromarray(gray).save(root / "gray16.png")
        compare("gray16", np.repeat(gray[..., None], 3, axis=2) / np.float32(65535), root / "gray16.png")

        load = nodes.LoadImage().load_image
        reference = load("ref.png")[0]
        for mode, name in enumerate(("bicubic", "area", "nearest", "bilinear")):
            resized = torch.nn.functional.interpolate(reference.movedim(-1, 1), size=(92, 178), mode=name)
            compare(name, resized.movedim(1, -1).clamp(0, 1).numpy(), root / "ref.png", 92, 178, mode)
        for label, src, channel, threshold, blur, feather, shade in [
            ("default", "edit", None, 15, 8, 60, True),
            ("hard", "edit", None, 15, 0, 0, False),
            ("empty", "edit", None, 255, 0, 0, True),
            ("alpha", "edit", "alpha", 255, 0, 17.5, True),
            ("red", "edit", "red", 255, 0, 0, False),
            ("green", "edit", "green", 255, 0, 0, False),
            ("blue", "edit", "blue", 15, 2.5, 21, False),
            ("grid", "grid", "alpha", 15, 8, 60, True),
            ("grid_whole", "grid", None, 0, 0, 0, True),
            ("passthrough", "pass", None, 15, 8, 60, True),
        ]:
            mask_tensor = None if channel is None else nodes.LoadImageMask().load_image_mask("mask.png", channel)[0]
            idx = [None, "alpha", "red", "green", "blue"].index(channel) - 1
            path = f"{src}.png"
            result = Ideogram46Snapback.execute(load(path)[0], reference, threshold, blur, feather, shade, mask_tensor)
            compare(label, result[0].numpy(), root / path, root / "ref.png", root / "mask.png" if channel else "-",
                    idx, threshold, blur, feather, int(shade))
    print(json.dumps(report, indent=2, allow_nan=False))
    for name, result in metrics.items():
        ref.require(result["max_abs"] < 5e-5 and result["rmse"] < 3e-6,
                    f"native {name} differs from pinned CPU output")


if __name__ == "__main__":
    main()
