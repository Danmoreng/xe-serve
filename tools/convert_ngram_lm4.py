#!/usr/bin/env python3
"""Convert Qwen4-35B-A3B ngram_int8_row128.bin (19.37 GiB, Format 1)
-> ngram_lm4_row128.bin (9.54 GiB, Format 3: LM4_GLOBAL_ROW128, 64 B/row).

Uses the 16-centroid global Lloyd-Max Gaussian codebook measured on held-out PLE rows
(20.12 dB SQNR — +1.5 dB better and 0.29 GiB smaller than INT4-Had128, zero weight folding).
"""
import argparse
import hashlib
import struct
import time
from pathlib import Path
import numpy as np

# Exact 16-centroid Lloyd-Max codebook (Opus 5.5 held-out measurement, 20.12 dB SQNR)
LM4_CENTROIDS = np.array([
    -0.66562, -0.49589, -0.38245, -0.29305, -0.21850, -0.15233, -0.09076, -0.03113,
     0.02766,  0.08718,  0.14870,  0.21456,  0.28931,  0.37771,  0.48943,  0.65762,
], dtype=np.float32)
LM4_THRESH = ((LM4_CENTROIDS[:-1] + LM4_CENTROIDS[1:]) * 0.5).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="Input ngram_int8_row128.bin")
    ap.add_argument("--out", dest="out", required=True, help="Output ngram_lm4_row128.bin")
    ap.add_argument("--chunk-rows", type=int, default=524288)
    args = ap.parse_args()

    inp = Path(args.inp)
    out = Path(args.out)
    t0 = time.monotonic()

    with inp.open("rb") as fi, out.open("wb") as fo:
        hdr = bytearray(fi.read(4096))
        magic, ver, fmt, num_rows, head_dim, row_bytes = struct.unpack_from("<8sIIQII", hdr, 0)
        assert magic == b"XE4NGR1\x00" and ver == 1 and fmt == 1 and head_dim == 128 and row_bytes == 130, (
            f"Unexpected header: {magic} v={ver} fmt={fmt} d={head_dim} rb={row_bytes}"
        )
        # Patch header: format=3, row_bytes=64, reserved[0..7] = 16x float32 centroids (offset 328..392)
        struct.pack_into("<I", hdr, 12, 3)   # format = 3 (LM4_GLOBAL_ROW128)
        struct.pack_into("<I", hdr, 28, 64)  # row_bytes = 64
        # Compute exact byte offset of reserved[8]:
        # magic(8) + ver(4) + fmt(4) + num_rows(8) + head_dim(4) + row_bytes(4) = 32
        # + eos(8) + multipliers(24) + vocab_sizes(128) + offsets(128) = 320
        struct.pack_into("<16f", hdr, 320, *LM4_CENTROIDS.tolist())
        fo.write(hdr)

        h = hashlib.sha256()
        h.update(hdr)

        done = 0
        sq_sig = 0.0
        sq_err = 0.0
        while done < num_rows:
            n = min(args.chunk_rows, num_rows - done)
            raw = np.frombuffer(fi.read(n * 130), dtype=np.uint8).reshape(n, 130)
            q_i8 = raw[:, :128].view(np.int8).astype(np.float32)
            sb_u16 = raw[:, 128:130].copy().view(np.uint16).reshape(n, 1)
            sc = (sb_u16.astype(np.uint32) << 16).view(np.float32)
            x = q_i8 * sc

            # Vectorized threshold bucketize -> uint8 in [0..15]
            idx = np.searchsorted(LM4_THRESH, x).astype(np.uint8)
            if done < 65536:
                xq = LM4_CENTROIDS[idx]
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
