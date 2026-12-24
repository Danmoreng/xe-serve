#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Pack TensorFold Nano DFlash2 BF16 as VNNI INT8 or groupwise INT4. Requires Python 3.11+ and NumPy."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import tempfile

import numpy as np


# The loader intentionally supports one sidecar geometry. Pin both the source
# and each verified output layout.
SOURCE = {
    "model.safetensors": "7c0a4ac72bc969c3dcef2f78ad68e23997580f71423c361c5f7cb50af8c071e1",
    "config.json": "2e7da728c699d63ec70df78eb96647f78b66127209450f143bbd6351e3669045",
}
PACKED = {
    "vnni-row-v1": "ac5d71fb0a01184337032bc0927f4b9bd90c1febc72abf038f885e48a1bbc7a5",
    "vnni-row-v1-fc": "d52c66763232bc2bdc0cdb22bbbe381f56a0f634c231cbaa19908057553037a0",
    "u4-g256-v1": "7ab8c50a0a6d02ba3ced51b60d2db971b6b6542d206845e69c96277f04ae16f3",
}


def check(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected digest for {path}")


def pack_matrix(x):
    n, k = x.shape
    y = (x.astype("<u4") << 16).view("<f4")
    scale = np.maximum(np.abs(y).max(axis=1), np.float32(1e-12)) / np.float32(127)
    np.multiply(y, np.reciprocal(scale)[:, None], out=y)
    np.rint(y, out=y)
    np.clip(y, -127, 127, out=y)
    packed = y.astype(np.int8).reshape(n // 16, 16, k // 32, 8, 4)
    return packed.transpose(0, 2, 3, 1, 4).copy(), scale.astype("<f4", copy=False)


def pack_int4(x):
    """Fractional Q4 for the Muse W4A8 kernels. Each group decodes as scale * (q + offset)."""
    n, k = x.shape
    if k % 256 or n % 16:
        raise ValueError(f"Unaligned Q4 matrix {x.shape}")
    inputs = x.reshape(-1, 256)
    packed = np.empty((len(inputs), 128), dtype=np.uint8)
    scales = np.empty(len(inputs), dtype="<f2")
    offsets = np.empty_like(scales)
    for start in range(0, len(inputs), 1024):
        tile = slice(start, start + 1024)
        y = (inputs[tile].astype("<u4") << 16).view("<f4")
        lo = np.minimum(y.min(axis=1), 0)
        hi = np.maximum(y.max(axis=1), 0)
        center = (hi + lo) * 0.5
        error = np.full(len(y), np.inf)
        scale = np.empty_like(lo)
        offset = np.empty_like(lo)

        # Compare actual FP16 metadata, including a no-clipping baseline.
        def candidate(step, midpoint):
            step = np.maximum(step, np.finfo(np.float16).tiny).astype("<f2").astype("<f4")
            bias = np.clip(midpoint / step - 7.5, -15, 0).astype("<f2").astype("<f4")
            codes = np.clip(np.rint(y / step[:, None] - bias[:, None]), 0, 15)
            delta = (codes + bias[:, None]) * step[:, None] - y
            loss = np.sum(delta * delta, axis=1)
            better = loss < error
            np.copyto(error, loss, where=better)
            np.copyto(scale, step, where=better)
            np.copyto(offset, bias, where=better)

        for percent in range(100, 71, -4):
            candidate((hi - lo) * (percent / 1500), center)
        # Fit an affine line to the chosen codes and reassign twice.
        mean = y.mean(axis=1)
        for _ in range(2):
            codes = np.clip(np.rint(y / scale[:, None] - offset[:, None]), 0, 15)
            avg = codes.mean(axis=1)
            centered = codes - avg[:, None]
            variance = np.sum(centered * centered, axis=1)
            step = np.divide(np.sum(centered * y, axis=1), variance, out=scale.copy(), where=variance > 0)
            candidate(step, mean + (7.5 - avg) * step)
        if not np.all(np.isfinite(error)):
            raise ValueError("Invalid Q4 group")
        q = np.clip(np.rint(y / scale[:, None] - offset[:, None]), 0, 15).astype(np.uint8)
        packed[tile] = q[:, ::2] | (q[:, 1::2] << 4)
        scales[tile] = scale
        offsets[tile] = offset
    return packed.reshape(n, k // 2), scales.reshape(n, -1), offsets.reshape(n, -1)


def convert(src, dest, fc=False, int4=False):
    if fc and int4:
        raise ValueError("The INT4 format keeps fc.weight in BF16")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    for name, digest in SOURCE.items():
        check(src / name, digest)
    path = src / "model.safetensors"
    with path.open("rb") as f:
        length, = struct.unpack("<Q", f.read(8))
        tensors = json.loads(f.read(length))
    tensors.pop("__metadata__", None)
    fmt = "u4-g256-v1" if int4 else ("vnni-row-v1-fc" if fc else "vnni-row-v1")
    header = {"__metadata__": {"xe_nc_dflash2": fmt}}
    offset = 0

    def add(key, dtype, shape):
        nonlocal offset
        end = offset + int(np.prod(shape)) * {"I8": 1, "U8": 1, "F16": 2, "BF16": 2, "F32": 4}[dtype]
        header[key] = dict(dtype=dtype, shape=shape, data_offsets=[offset, end])
        offset = end

    pack = set()
    for key, desc in tensors.items():
        shape = desc["shape"]
        if (key.startswith("layers.") and key.endswith(".weight") and len(shape) == 2) or (fc and key == "fc.weight"):
            n, k = shape
            prefix = key.removesuffix(".weight")
            if int4:
                add(prefix + ".q4_weight", "U8", [n, k // 2])
                add(prefix + ".q4_scale", "F16", [n, k // 256])
                add(prefix + ".q4_offset", "F16", [n, k // 256])
            else:
                add(prefix + ".i8_vnni", "I8", [n // 16, k // 32, 8, 16, 4])
                add(prefix + ".i8_scale", "F32", [n])
            pack.add(key)
        else:
            add(key, "BF16", shape)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-(len(raw) + 8) % 64)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        out = Path(temp) / "pack"
        out.mkdir()
        for name in ("config.json", "LICENSE.md"):
            shutil.copyfile(src / name, out / name)
        with (out / path.name).open("xb") as f:
            f.write(struct.pack("<Q", len(raw)))
            f.write(raw)
            packer = pack_int4 if int4 else pack_matrix
            for key, desc in tensors.items():
                x = np.memmap(path, mode="r", dtype="<u2", shape=tuple(desc["shape"]),
                              offset=8 + length + desc["data_offsets"][0])
                for blob in packer(x) if key in pack else (x,):
                    f.write(memoryview(blob))
        check(out / path.name, PACKED[fmt])
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        out.rename(dest)
    print(f"{dest} ({fmt}, {len(pack)} projections, verified)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("dest", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fc", action="store_true", help="Also pack the shared context projection in INT8")
    mode.add_argument("--int4", action="store_true", help="Use fractional INT4 in groups of 256 with BF16 context projection")
    args = parser.parse_args()
    convert(args.src, args.dest, args.fc, args.int4)
