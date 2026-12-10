#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Write a synthetic Qwen4 vision file for the --vision-residency GPU test.

The file holds the 333 BF16 tensors of `model.visual.*` (851.8 MiB) with random values at a trained scale, so the
encoder runs on finite activations that are neither zero nor saturated. The values are not a vision model: nothing
built from this file can read an image. Use it with tests/test_qwen4_vision_residency_gpu.cpp and with
`xe-serve --verify-vision` smoke runs on a machine without real vision weights.

    python3 tests/make_synth_vision_weights.py OUT.safetensors [--perturb-copy OUT2.safetensors] [--png OUT.png]

--perturb-copy writes a second file that differs in exactly one weight (block 0, first MLP input row). Encoders must
produce a different output from it, which shows that a bit-exact comparison of two encoders can fail.
--png writes a small deterministic test image for the encode_image path.
An existing output file is never overwritten.
"""

import argparse
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

# Qwen4-35B-A3B vision geometry (config.json -> vision_config).
DEPTH = 27
HIDDEN = 1152
INTERMEDIATE = 4304
OUT_HIDDEN = 2048
PATCH = 16
TEMPORAL = 2
IN_CHANNELS = 3
NUM_POSITION_EMBEDDINGS = 2304
PATCH_IN = IN_CHANNELS * TEMPORAL * PATCH * PATCH
MERGE_IN = HIDDEN * 4
TENSOR_COUNT = 3 + 12 * DEPTH + 6
# Parameters per group, before the 2 bytes of BF16.
STEM_PARAMS = HIDDEN * PATCH_IN + HIDDEN + NUM_POSITION_EMBEDDINGS * HIDDEN
BLOCK_PARAMS = 4 * HIDDEN * HIDDEN + 2 * INTERMEDIATE * HIDDEN + 9 * HIDDEN + INTERMEDIATE
MERGER_PARAMS = 2 * HIDDEN + MERGE_IN * MERGE_IN + MERGE_IN + OUT_HIDDEN * MERGE_IN + OUT_HIDDEN
WEIGHT_BYTES = 2 * (STEM_PARAMS + DEPTH * BLOCK_PARAMS + MERGER_PARAMS)


def to_bf16(values: np.ndarray) -> np.ndarray:
    """Round float32 to bfloat16 (round to nearest even) and return the upper 16 bits."""
    bits = values.astype(np.float32).view(np.uint32)
    return ((((bits >> 16) & 1) + 0x7FFF + bits) >> 16).astype("<u2")


def tensors(seed: int):
    """Yield (name, bf16 array) in file order."""
    rng = np.random.default_rng(seed)
    normal = lambda shape, scale: rng.normal(0.0, scale, size=shape)
    ones = lambda n: np.ones(n, dtype=np.float32)
    zeros = lambda n: np.zeros(n, dtype=np.float32)
    yield "model.visual.patch_embed.proj.weight", normal((HIDDEN, IN_CHANNELS, TEMPORAL, PATCH, PATCH), PATCH_IN ** -0.5)
    yield "model.visual.patch_embed.proj.bias", zeros(HIDDEN)
    yield "model.visual.pos_embed.weight", normal((NUM_POSITION_EMBEDDINGS, HIDDEN), 0.02)
    for block in range(DEPTH):
        p = f"model.visual.blocks.{block}."
        yield p + "norm1.weight", ones(HIDDEN)
        yield p + "norm1.bias", zeros(HIDDEN)
        yield p + "attn.qkv.weight", normal((3 * HIDDEN, HIDDEN), HIDDEN ** -0.5)
        yield p + "attn.qkv.bias", zeros(3 * HIDDEN)
        yield p + "attn.proj.weight", normal((HIDDEN, HIDDEN), HIDDEN ** -0.5)
        yield p + "attn.proj.bias", zeros(HIDDEN)
        yield p + "norm2.weight", ones(HIDDEN)
        yield p + "norm2.bias", zeros(HIDDEN)
        yield p + "mlp.linear_fc1.weight", normal((INTERMEDIATE, HIDDEN), HIDDEN ** -0.5)
        yield p + "mlp.linear_fc1.bias", zeros(INTERMEDIATE)
        yield p + "mlp.linear_fc2.weight", normal((HIDDEN, INTERMEDIATE), INTERMEDIATE ** -0.5)
        yield p + "mlp.linear_fc2.bias", zeros(HIDDEN)
    yield "model.visual.merger.norm.weight", ones(HIDDEN)
    yield "model.visual.merger.norm.bias", zeros(HIDDEN)
    yield "model.visual.merger.linear_fc1.weight", normal((MERGE_IN, MERGE_IN), MERGE_IN ** -0.5)
    yield "model.visual.merger.linear_fc1.bias", zeros(MERGE_IN)
    yield "model.visual.merger.linear_fc2.weight", normal((OUT_HIDDEN, MERGE_IN), MERGE_IN ** -0.5)
    yield "model.visual.merger.linear_fc2.bias", zeros(OUT_HIDDEN)


def write_safetensors(path: Path, seed: int) -> None:
    header, data_offset, chunks = {}, 0, []
    with path.open("xb") as out:
        out.write(b"\0" * 8)  # the header length follows once the header size is known
        for name, values in tensors(seed):
            raw = to_bf16(np.ascontiguousarray(values)).tobytes()
            header[name] = {"dtype": "BF16", "shape": list(values.shape), "data_offsets": [data_offset, data_offset + len(raw)]}
            data_offset += len(raw)
            chunks.append(raw)
        text = json.dumps(header, separators=(",", ":")).encode("utf-8")
        text += b" " * (-len(text) % 8)  # the data must start on an 8-byte boundary
        out.seek(0)
        out.write(struct.pack("<Q", len(text)))
        out.write(text)
        for raw in chunks:
            out.write(raw)
    if len(header) != TENSOR_COUNT or data_offset != WEIGHT_BYTES:
        path.unlink()
        sys.exit(f"internal error: wrote {len(header)} tensors and {data_offset} bytes, expected {TENSOR_COUNT} and {WEIGHT_BYTES}")


def perturb_copy(source: Path, target: Path) -> None:
    """Copy `source` and set the first weight of block 0's first MLP projection to 1.0."""
    raw = bytearray(source.read_bytes())
    (text_len,) = struct.unpack_from("<Q", raw, 0)
    header = json.loads(raw[8:8 + text_len])
    name = "model.visual.blocks.0.mlp.linear_fc1.weight"
    at = 8 + text_len + header[name]["data_offsets"][0]
    old, new = struct.unpack_from("<H", raw, at)[0], 0x3F80
    struct.pack_into("<H", raw, at, new)
    with target.open("xb") as out:
        out.write(raw)
    print(f"perturbed {name}[0,0]: bf16 0x{old:04x} -> 0x{new:04x} (1.0)")


def write_png(path: Path, width: int = 416, height: int = 288) -> None:
    """A deterministic RGB test image: gradient, disc and stripes. 416x288 keeps its size under smart_resize."""
    y, x = np.mgrid[0:height, 0:width]
    red = (x * 255 // (width - 1)).astype(np.uint8)
    green = (y * 255 // (height - 1)).astype(np.uint8)
    blue = (((x // 16 + y // 16) % 2) * 255).astype(np.uint8)
    disc = (x - width // 2) ** 2 + (y - height // 2) ** 2 < (height // 3) ** 2
    for channel, value in ((red, 255), (green, 32), (blue, 200)):
        channel[disc] = value
    rows = b"".join(b"\0" + np.stack([red[y], green[y], blue[y]], axis=1).tobytes() for y in range(height))

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))

    with path.open("xb") as out:
        out.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                  + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b""))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="vision file to write (BF16 safetensors)")
    parser.add_argument("--seed", type=int, default=81)
    parser.add_argument("--perturb-copy", type=Path, help="also write a copy that differs in one weight")
    parser.add_argument("--png", type=Path, help="also write a small deterministic test image")
    args = parser.parse_args()
    for path in [args.out, args.perturb_copy, args.png]:
        if path is not None and path.exists():
            sys.exit(f"refusing to overwrite {path}")
    write_safetensors(args.out, args.seed)
    print(f"wrote {args.out}: {TENSOR_COUNT} BF16 tensors, {WEIGHT_BYTES} bytes of weights ({WEIGHT_BYTES / 2**20:.1f} MiB)")
    if args.perturb_copy is not None:
        perturb_copy(args.out, args.perturb_copy)
        print(f"wrote {args.perturb_copy}")
    if args.png is not None:
        write_png(args.png)
        print(f"wrote {args.png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
