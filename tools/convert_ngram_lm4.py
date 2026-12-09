#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Convert a Qwen4 INT8 n-gram table (Format 1: head_dim int8 + one BF16 scale per row) -> LM4 (Format 3,
head_dim / 2 packed-nibble bytes per row).
  Qwen4-35B-A3B: ngram_int8_row128.bin (130 B/row) -> ngram_lm4_row128.bin (64 B/row), 19.37 GiB -> 9.54 GiB (header v1, 16 heads).
  Flash-Next:    ngram_int8_row160.bin (162 B/row) -> ngram_lm4_row160.bin (80 B/row)  (header v2, 16 heads = 2 x 8, head_dim 160,
                 ple_embed_dim 2560). Pass that model's own 16 centroids with --centroids: the 35B codebook scores about
                 -10 dB on the Flash-Next table.
The row format is per head, so only the head width and the position of the codebook inside the header change.

Uses the 16-centroid global Lloyd-Max Gaussian codebook measured on held-out PLE rows
(20.12 dB SQNR — +1.5 dB better and 0.29 GiB smaller than INT4-Had128, zero weight folding).
"""
import argparse
import hashlib
import struct
import time
from pathlib import Path
import numpy as np

# Exact 16-centroid Lloyd-Max codebook (held-out PLE measurement, 20.12 dB SQNR)
LM4_CENTROIDS = np.array([
    -0.66562, -0.49589, -0.38245, -0.29305, -0.21850, -0.15233, -0.09076, -0.03113,
     0.02766,  0.08718,  0.14870,  0.21456,  0.28931,  0.37771,  0.48943,  0.65762,
], dtype=np.float32)

def load_centroids(spec):
    """16 ascending FP32 centroids from a comma-separated list or a text file (whitespace/comma separated)."""
    if spec is None:
        return LM4_CENTROIDS
    path = Path(spec)
    text = path.read_text() if path.exists() else spec
    vals = np.array([float(t) for t in text.replace(",", " ").split()], dtype=np.float32)
    assert vals.shape == (16,) and np.all(np.diff(vals) > 0), "--centroids needs 16 strictly ascending values"
    return vals

# Byte offset of `reserved[8]` (the 16 FP32 centroids) per header version. Pinned by
# static_assert(offsetof(Qwen4NgramHeader[V2], reserved) == ...) in src/qwen4_ngram.hpp.
RESERVED_OFFSET = {1: 320, 2: 584}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="Input ngram_int8_row128.bin")
    ap.add_argument("--out", dest="out", required=True, help="Output ngram_lm4_row128.bin")
    ap.add_argument("--chunk-rows", type=int, default=524288)
    ap.add_argument("--centroids", default=None, help="16 FP32 Lloyd-Max centroids (comma list or file). Default: the Qwen4-35B-A3B codebook")
    args = ap.parse_args()
    centroids = load_centroids(args.centroids)
    thresh = ((centroids[:-1] + centroids[1:]) * 0.5).astype(np.float32)

    inp = Path(args.inp)
    out = Path(args.out)
    t0 = time.monotonic()

    with inp.open("rb") as fi, out.open("wb") as fo:
        hdr = bytearray(fi.read(4096))
        magic, ver, fmt, num_rows, head_dim, row_bytes = struct.unpack_from("<8sIIQII", hdr, 0)
        assert magic == b"XE4NGR1\x00" and ver in RESERVED_OFFSET and fmt == 1 and head_dim in (128, 160) and row_bytes == head_dim + 2, (
            f"Unexpected header: {magic} v={ver} fmt={fmt} d={head_dim} rb={row_bytes}"
        )
        assert head_dim == 128 or ver == 2, "head_dim 160 needs a v2 header"
        in_rb, out_rb = head_dim + 2, head_dim // 2
        # Patch header: format=3, row_bytes=head_dim/2, reserved[0..7] = 16x float32 centroids.
        struct.pack_into("<I", hdr, 12, 3)   # format = 3 (LM4)
        struct.pack_into("<I", hdr, 28, out_rb)
        # v1: magic(8) ver(4) fmt(4) rows(8) head_dim(4) row_bytes(4) eos(8) mult(24) vocab[16](128) offs[16](128) -> 320
        # v2: same 64-byte prefix, then num_heads(4) heads_per_ngram(4) vocab[32](256) offs[32](256)       -> 584
        struct.pack_into("<16f", hdr, RESERVED_OFFSET[ver], *centroids.tolist())
        fo.write(hdr)

        h = hashlib.sha256()
        h.update(hdr)

        done = 0
        sq_sig = 0.0
        sq_err = 0.0
        while done < num_rows:
            n = min(args.chunk_rows, num_rows - done)
            raw = np.frombuffer(fi.read(n * in_rb), dtype=np.uint8).reshape(n, in_rb)
            q_i8 = raw[:, :head_dim].view(np.int8).astype(np.float32)
            sb_u16 = raw[:, head_dim:head_dim + 2].copy().view(np.uint16).reshape(n, 1)
            sc = (sb_u16.astype(np.uint32) << 16).view(np.float32)
            x = q_i8 * sc

            # Vectorized threshold bucketize -> uint8 in [0..15]
            idx = np.searchsorted(thresh, x).astype(np.uint8)
            if done < 65536:
                xq = centroids[idx]
                sq_sig += float((x * x).sum())
                sq_err += float(((x - xq) ** 2).sum())

            packed = (idx[:, 0::2] | (idx[:, 1::2] << 4)).astype(np.uint8)
            b = packed.tobytes()
            fo.write(b)
            h.update(b)
            done += n
            if done % (args.chunk_rows * 32) == 0 or done == num_rows:
                el = time.monotonic() - t0
                print(f"  {done:,}/{num_rows:,} ({100.0*done/num_rows:.1f}%) in {el:.1f}s", flush=True)

    sqnr = 10.0 * np.log10(sq_sig / max(sq_err, 1e-30))
    sz_gib = out.stat().st_size / (1024 ** 3)
    print(f"DONE: {out} ({sz_gib:.2f} GiB, sample SQNR={sqnr:.2f} dB, sha256={h.hexdigest()})")


if __name__ == "__main__":
    main()
