#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Generate a deterministic 256x256 RGB test PNG and golden PyTorch CPU BF16
Qwen4 Vision (qwen4_moe_vision / Qwen3_5VisionModel) reference fixture for Gate V1."""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import Qwen2VLImageProcessorFast
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5VisionModel,
    get_vision_attention_seqlens,
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
)


def load_vision_state_dict(path: Path) -> dict[str, torch.Tensor]:
    if path.is_file():
        sd = load_file(str(path))
        return {k[len("model.visual."):]: v for k, v in sd.items() if k.startswith("model.visual.")}
    sidecar = path / "qwen4_vision.safetensors"
    if sidecar.is_file():
        return load_vision_state_dict(sidecar)
    idx_file = path / "model.safetensors.index.json"
    if idx_file.is_file():
        wm = json.loads(idx_file.read_text())["weight_map"]
        shards = sorted({v for k, v in wm.items() if k.startswith("model.visual.")})
        out = {}
        for sh in shards:
            sd = load_file(str(path / sh))
            for k, v in sd.items():
                if k.startswith("model.visual."):
                    out[k[len("model.visual."):]] = v
        return out
    return load_vision_state_dict(path / "model.safetensors")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Qwen4 Vision PyTorch BF16 golden fixture")
    ap.add_argument("--vision-weights", required=True, help="Path to qwen4_vision.safetensors or model directory")
    ap.add_argument("--config", default="", help="Optional path to model config.json")
    ap.add_argument("--out-png", default="/tmp/qwen4_vision_test_256.png", help="Output 256x256 test PNG")
    ap.add_argument("--out-ref", default="/tmp/qwen4_vision_ref_256.bin", help="Output binary golden fixture")
    args = ap.parse_args()

    vc_dict = {
        "depth": 27,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 1152,
        "in_channels": 3,
        "intermediate_size": 4304,
        "num_heads": 16,
        "num_position_embeddings": 2304,
        "out_hidden_size": 2048,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    }
    if args.config:
        raw_cfg = json.loads(Path(args.config).read_text())
        vc_dict = dict(raw_cfg["vision_config"])
        vc_dict.pop("model_type", None)

    vc = Qwen3_5VisionConfig(**vc_dict)
    vc._attn_implementation = "eager"

    sd = load_vision_state_dict(Path(args.vision_weights))
    model = Qwen3_5VisionModel(vc).to(torch.bfloat16).eval()
    model.load_state_dict(sd, strict=True)
    print(f"Loaded {len(sd)} BF16 vision tensors strictly into Qwen3_5VisionModel.")

    h, w = 256, 256
    ys = np.arange(h)[:, None]
    xs = np.arange(w)[None, :]
    r = ((xs * 3 + ys * 5 + (xs ^ ys)) % 256).astype(np.uint8)
    g = ((xs * 7 + ys * 2 + ((xs * ys) >> 4)) % 256).astype(np.uint8)
    b = ((255 - xs + ys * 3 + ((xs >> 3) * 19)) % 256).astype(np.uint8)
    img = Image.fromarray(np.stack([r, g, b], axis=-1), mode="RGB")
    img.save(args.out_png)

    proc = Qwen2VLImageProcessorFast(
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
        size={"shortest_edge": 65536, "longest_edge": 16777216},
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
    )
    inputs = proc(images=[img], return_tensors="pt")
    pv = inputs["pixel_values"]
    grid_thw = inputs["image_grid_thw"]

    with torch.no_grad():
        interp_idx, interp_w = get_vision_interpolation_indices_and_weights(
            grid_thw,
            num_grid_per_side=model.num_grid_per_side,
            mode=model.interpolation_mode,
            align_corners=model.interpolation_align_corners,
            spatial_merge_size=vc.spatial_merge_size,
        )
        pos_ids = get_vision_position_ids(grid_thw, vc.spatial_merge_size)
        cu_seqlens, max_seqlen = get_vision_attention_seqlens(grid_thw, vc)
        h0 = model.patch_embed(pv)
        pe = (model.pos_embed(interp_idx) * interp_w[:, :, None]).sum(1)
        h_after_pe = h0 + pe.to(h0.dtype)
        pos_emb = model.rotary_pos_emb(h_after_pe, pos_ids)
        h_b0 = model.blocks[0](h_after_pe, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, position_embeddings=pos_emb)
        merged = model(pv, grid_thw=grid_thw).pooler_output

    gh, gw = int(grid_thw[0, 1]), int(grid_thw[0, 2])
    n_patches = gh * gw
    n_merged = n_patches // 4
    out_dim = int(merged.shape[-1])
    with open(args.out_ref, "wb") as f:
        f.write(struct.pack("<5i", gh, gw, n_patches, n_merged, out_dim))
        f.write(pv.float().contiguous().numpy().tobytes())
        f.write(h_after_pe.float().contiguous().numpy().tobytes())
        f.write(h_b0.float().contiguous().numpy().tobytes())
        f.write(merged.float().contiguous().numpy().tobytes())
        f.write(merged.contiguous().view(torch.uint16).numpy().tobytes())

    print(f"Wrote PNG: {args.out_png}")
    print(f"Wrote REF: {args.out_ref} (grid={gh}x{gw}, merged={list(merged.shape)})")


if __name__ == "__main__":
    main()
