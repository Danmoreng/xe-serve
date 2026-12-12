#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Full-width, synthetic block from the pinned ComfyUI checkout. No checkpoint or server."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

COMMIT = "35415aed11de69d5aee991790e29648e3dabfacd"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=["cpu", "xpu"], default="xpu")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--text-rows", type=int, default=29)
    args = parser.parse_args()
    root = args.comfy.resolve()
    out = args.out.resolve()
    if not 1 <= args.repeats <= 100 or not 1 <= args.text_rows <= 2048:
        parser.error("need 1..100 repeats and 1..2048 text rows")
    if Path(__file__).resolve().parents[1] in (out, *out.parents):
        parser.error("keep fixtures outside xe-serve")
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip() != COMMIT:
        parser.error(f"requires ComfyUI at {COMMIT}")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "comfy"], cwd=root, check=True)
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    sys.path.insert(0, str(root))
    sys.argv[1:] = ["--use-pytorch-cross-attention"] + (["--cpu"] if args.device == "cpu" else [])
    import torch
    from safetensors.torch import save_file
    import comfy.options
    comfy.options.enable_args_parsing()
    import comfy.ops
    from comfy.ldm.ideogram4 import model
    if not Path(model.__file__).resolve().is_relative_to(root):
        raise RuntimeError("loaded a different ComfyUI")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    device = args.device
    sync = (lambda: None)
    if device == "xpu":
        if torch.xpu.device_count() != 1 or "B70" not in torch.xpu.get_device_name(0):
            raise RuntimeError("select a single B70 XPU")
        if torch.xpu.mem_get_info()[0] < 4 * 2**30:
            raise RuntimeError("insufficient free VRAM for block test")
        sync = torch.xpu.synchronize

    with torch.inference_mode():
        dt = torch.bfloat16
        block = model.Ideogram4TransformerBlock(
            4608, 12288, 18, 1e-5, 512, dtype=dt, device="cpu",
            operations=comfy.ops.disable_weight_init).eval()
        # A nontrivial perturbation in every branch, including unequal Q and K gains.
        for name, param in block.named_parameters():
            if param.ndim == 2:
                param.copy_(torch.randn(param.shape) * (param.shape[1] ** -0.5))
            else:
                param.copy_(torch.randn(param.shape) * 0.1 + (0.0 if name.endswith("bias") else 1.0))
        length = 4096 + args.text_rows
        x = torch.randn(1, length, 4608).to(dt).to(device)
        c = (torch.randn(1, 1, 512) * 0.5).to(dt).to(device)
        block = block.to(device)
        txt = torch.arange(args.text_rows, device=device)[:, None].expand(-1, 3)
        img = model.Ideogram4Transformer2DModel._grid_position_ids(None, 64, 64, 65536, device)
        pos = torch.cat((txt, img))
        freq = model.precompute_freqs_cis(256, pos.T, 5000000, rope_dims=(24, 20, 20),
                                           interleaved_mrope=True, device=device)
        rot = model._split_half_rope_matrix(freq)
        mod = block.adaln_modulation(c)
        # Compare exactly the same boundary: both implementations take the four
        # precomputed vectors. Check that removing this linear leaves output intact.
        expected = block(x, None, rot, c)

        class FrozenModulation(torch.nn.Module):
            def forward(self, _):
                return mod

        block.adaln_modulation = FrozenModulation()
        if not torch.equal(expected, block(x, None, rot, c)):
            raise RuntimeError("precomputed modulation failed equivalence check")
        sync()
        elapsed = []
        if device == "xpu":
            torch.xpu.reset_peak_memory_stats()
        for _ in range(args.repeats):
            start = time.perf_counter_ns()
            y = block(x, None, rot, c)
            sync()
            elapsed.append((time.perf_counter_ns() - start) / 1e6)
        peak = torch.xpu.max_memory_allocated() if device == "xpu" else None
        if not torch.isfinite(y).all() or not torch.equal(expected, y):
            raise RuntimeError("unstable synthetic block output")
        fixture = {name: p.cpu().contiguous() for name, p in block.state_dict().items()}
        fixture.update(block0_input=x[0].cpu(), block0_output=expected[0].cpu(),
                       block0_mod=mod.reshape(4, 4608).cpu(), positions=pos.int().cpu(),
                       rope=rot.reshape(length, 128, 2, 2)[..., :, 0].float().contiguous().cpu())
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        path = out / "block0.safetensors"
        save_file(fixture, str(path), metadata={"format": "xe-ideogram46-block-v1", "source": "synthetic"})
        with path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        report = dict(synthetic=True, seed=42, text_rows=args.text_rows, image_rows=4096,
                      comfy=COMMIT, torch=torch.__version__, device=device, dtype="BF16",
                      hardware=str(torch.xpu.get_device_properties(0)) if device == "xpu" else "CPU",
                      precomputed_modulation=True, samples_ms=elapsed, median_ms=statistics.median(elapsed),
                      peak_allocated_bytes=peak, sha256=sha)
        print(json.dumps(report, indent=2))
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
