#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Export Qwen4-35B-A3B host-resident PLE N-gram tables in strict numeric shard order.

Reads `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0..127.weight`
plus the PLE hasher metadata from an upstream Hugging Face `Qwen/Qwen4-35B-A3B` BF16
checkpoint and writes 4096-byte-aligned flat binaries matching `src/qwen4_ngram.hpp`
(header magic `"XE4NGR1\\0"`):

  - `ngram_int8_row128.bin`  (Format 1: 130 B/row -> 19.37 GiB, per-128-dim absmax INT8 + BF16 scale; default)
  - `ngram_bf16.bin`         (Format 0: 256 B/row -> 38.15 GiB, exact lossless BF16)
  - `ngram_int4_had128.bin`  (Format 2:  66 B/row ->  9.83 GiB, Had128-rotated 4-bit + BF16 scale)

To compress `ngram_int8_row128.bin` further into the 9.54 GiB Lloyd-Max 4-bit table
(Format 3: `LM4_GLOBAL_ROW128`, 64 B/row), run `tools/convert_ngram_lm4.py` afterward.
"""
import argparse
import hashlib
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

MAGIC = b"XE4NGR1\x00"
DATA_OFFSET = 4096
NUM_SHARDS = 128


def resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.device("xpu:0")
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        return torch.device("cpu")
    return torch.device(spec)


def make_had128(device: torch.device) -> torch.Tensor:
    h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h * (128.0 ** -0.5)


def pack_header(
    fmt: int,
    num_rows: int,
    head_dim: int,
    row_bytes: int,
    eos_id: int,
    mult: list[int],
    vsz: list[int],
    offs: list[int],
) -> bytes:
    buf = struct.pack(
        "<8sIIQIIq3q16Q16Q8Q",
        MAGIC,
        1,
        fmt,
        num_rows,
        head_dim,
        row_bytes,
        eos_id,
        *mult,
        *vsz,
        *offs,
        *([0] * 8),
    )
    assert len(buf) <= DATA_OFFSET
    return buf + b"\x00" * (DATA_OFFSET - len(buf))


def export_tables(
    bf16_dir: Path,
    out_dir: Path,
    formats: list[str],
    device_spec: str = "auto",
    chunk_rows: int = 131072,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(bf16_dir / "model.safetensors.index.json", "r", encoding="utf-8") as f:
        wmap = json.load(f)["weight_map"]
    with open(bf16_dir / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    eos_id = cfg["text_config"]["eos_token_id"]
    if isinstance(eos_id, list):
        eos_id = eos_id[0]

    ple_prefix = "model.language_model.layers.1.ple.ple_embedding"
    meta_file = wmap[f"{ple_prefix}.layer_multipliers"]
    with safe_open(str(bf16_dir / meta_file), framework="pt", device="cpu") as fh:
        mult = fh.get_tensor(f"{ple_prefix}.layer_multipliers").tolist()
        vsz = fh.get_tensor(f"{ple_prefix}.ngram_heads_vocab_sizes").tolist()
        offs = fh.get_tensor(f"{ple_prefix}.ngram_heads_offsets").tolist()

    # Enumerate all 128 shards in strict numeric order (shard_0..shard_127).
    shard_shapes = []
    cache_fh = {}
    for si in range(NUM_SHARDS):
        k = f"{ple_prefix}.ngram_embedding.shard_{si}.weight"
        fn = wmap[k]
        if fn not in cache_fh:
            cache_fh[fn] = safe_open(str(bf16_dir / fn), framework="pt", device="cpu")
        sl = cache_fh[fn].get_slice(k)
        shard_shapes.append(tuple(sl.get_shape()))

    total_rows = sum(s[0] for s in shard_shapes)
    head_dim = shard_shapes[0][1]
    assert head_dim == 128, f"Expected head_dim=128, got {head_dim}"
    assert max(o + v for o, v in zip(offs, vsz)) <= total_rows

    dev = resolve_device(device_spec)
    print(
        f"Exporting {total_rows:,} x {head_dim} PLE rows across {NUM_SHARDS} numeric shards "
        f"(eos={eos_id}, device={dev}, formats={formats})",
        flush=True,
    )
    h128 = make_had128(dev) if "int4" in formats else None

    specs = {
        "bf16": (0, 256, "ngram_bf16.bin"),
        "int8": (1, 130, "ngram_int8_row128.bin"),
        "int4": (2, 66, "ngram_int4_had128.bin"),
    }
    files = {}
    for name in formats:
        fmt_id, row_bytes, fname = specs[name]
        path = out_dir / fname
        fh = open(path, "wb")
        hdr = pack_header(fmt_id, total_rows, head_dim, row_bytes, eos_id, mult, vsz, offs)
        fh.write(hdr)
        h = hashlib.sha256()
        h.update(hdr)
        files[name] = (fh, path, h)

    t0 = time.monotonic()
    for si in range(NUM_SHARDS):
        k = f"{ple_prefix}.ngram_embedding.shard_{si}.weight"
        w_cpu = cache_fh[wmap[k]].get_tensor(k)  # [rows, 128] bf16

        if "bf16" in files:
            raw = w_cpu.view(torch.uint16).numpy().tobytes()
            files["bf16"][0].write(raw)
            files["bf16"][2].update(raw)

        if "int8" in files or "int4" in files:
            nrows = w_cpu.shape[0]
            for r0 in range(0, nrows, chunk_rows):
                r1 = min(nrows, r0 + chunk_rows)
                blk = w_cpu[r0:r1].to(dev, dtype=torch.float32)

                if "int8" in files:
                    s_bf16 = (blk.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-12).to(torch.bfloat16)
                    q = torch.clamp(torch.round(blk / s_bf16.float()), -127, 127).to(torch.int8)
                    q_u8 = q.view(torch.uint8).cpu().numpy()
                    s_u8 = s_bf16.view(torch.uint16).cpu().numpy().view(np.uint8).reshape(-1, 2)
                    out_arr = np.empty((r1 - r0, 130), dtype=np.uint8)
                    out_arr[:, :128] = q_u8
                    out_arr[:, 128:] = s_u8
                    raw = out_arr.tobytes()
                    files["int8"][0].write(raw)
                    files["int8"][2].update(raw)

                if "int4" in files:
                    xr = blk @ h128
                    s_bf16 = (xr.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-12).to(torch.bfloat16)
                    q = (torch.clamp(torch.round(xr / s_bf16.float()), -7, 7).to(torch.int16) + 8).to(torch.uint8)
                    # Pack even/odd nibbles: low nibble = even index, high nibble = odd index.
                    pk = (q[:, 0::2] | (q[:, 1::2] << 4)).cpu().numpy()
                    s_u8 = s_bf16.view(torch.uint16).cpu().numpy().view(np.uint8).reshape(-1, 2)
                    out_arr = np.empty((r1 - r0, 66), dtype=np.uint8)
                    out_arr[:, :64] = pk
                    out_arr[:, 64:] = s_u8
                    raw = out_arr.tobytes()
                    files["int4"][0].write(raw)
                    files["int4"][2].update(raw)

        if (si + 1) % 16 == 0 or si == NUM_SHARDS - 1:
            print(f"  shard {si + 1:3d}/{NUM_SHARDS} done ({time.monotonic() - t0:.1f}s)", flush=True)

    for name, (fh, path, h) in files.items():
        fh.close()
        sz_gib = path.stat().st_size / (1024 ** 3)
        print(f"WROTE {name}: {path} ({sz_gib:.2f} GiB, sha256={h.hexdigest()})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Export Qwen4-35B-A3B host-resident PLE N-gram tables from an upstream BF16 checkpoint."
    )
    ap.add_argument(
        "--bf16-dir",
        type=Path,
        required=True,
        help="Path to upstream Hugging Face Qwen/Qwen4-35B-A3B BF16 directory.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for exported ngram_*.bin table(s).",
    )
    ap.add_argument(
        "--formats",
        nargs="+",
        choices=["bf16", "int8", "int4"],
        default=["int8"],
        help="Table format(s) to write (default: int8 -> ngram_int8_row128.bin, 19.37 GiB).",
    )
    ap.add_argument(
        "--device",
        default="auto",
        help="Compute device for quantization: auto (default: xpu/cuda/cpu), xpu:0, cuda:0, or cpu.",
    )
    ap.add_argument(
        "--chunk-rows",
        type=int,
        default=131072,
        help="Rows processed per device chunk (default: 131072).",
    )
    args = ap.parse_args()
    export_tables(args.bf16_dir, args.out_dir, args.formats, args.device, args.chunk_rows)


if __name__ == "__main__":
    main()
