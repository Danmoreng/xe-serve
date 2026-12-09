#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Write a synthetic PEFT LoRA that targets only lm_head, with the real Qwen4 shapes, for GPU parity checks.

The adapter has the geometry of LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA (lm_head only, r = alpha = 37,
A [37, 2048], B [248320, 37], BF16) but random values, so it is only a shape and math fixture. Not a quality
adapter. `--b-sigma 0` writes B = 0 (a neutral adapter: the output must equal the no-LoRA output).

    python3 tests/make_synthetic_lm_head_lora.py OUT_DIR [--rank 37] [--b-sigma 0.5] [--seed 82]
"""
import argparse
import json
import random
import struct
from pathlib import Path

HIDDEN, VOCAB = 2048, 248320


def bf16_bytes(values):
    out = bytearray()
    for v in values:
        u = struct.unpack("<I", struct.pack("<f", v))[0]
        u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16  # round to nearest even
        out += struct.pack("<H", u & 0xFFFF)
    return bytes(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--rank", type=int, default=37)
    ap.add_argument("--alpha", type=float, default=None, help="default: equal to rank")
    ap.add_argument("--a-sigma", type=float, default=0.02)
    ap.add_argument("--b-sigma", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=82)
    ap.add_argument("--probe-a", action="store_true",
                    help="A rows are unit vectors on hidden dims 53*i mod 2048, so t = A @ h is a copy of 'rank' "
                         "BF16 hidden values and the delta B @ t can be solved back out of two logit dumps")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    if args.probe_a:
        a = [0.0] * (args.rank * HIDDEN)
        for i in range(args.rank):
            a[i * HIDDEN + (53 * i) % HIDDEN] = 1.0
    else:
        a = [rng.gauss(0.0, args.a_sigma) for _ in range(args.rank * HIDDEN)]
    b = [rng.gauss(0.0, args.b_sigma) if args.b_sigma else 0.0 for _ in range(VOCAB * args.rank)]
    tensors = [
        ("base_model.model.lm_head.lora_A.weight", [args.rank, HIDDEN], bf16_bytes(a)),
        ("base_model.model.lm_head.lora_B.weight", [VOCAB, args.rank], bf16_bytes(b)),
    ]
    header, off = {}, 0
    for name, shape, raw in tensors:
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    hdr = json.dumps(header, separators=(",", ":")).encode()
    hdr += b" " * ((8 - len(hdr) % 8) % 8)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "adapter_model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(hdr)))
        f.write(hdr)
        for _, _, raw in tensors:
            f.write(raw)
    (out / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": args.rank,
        "lora_alpha": args.alpha if args.alpha is not None else args.rank,
        "target_modules": ["lm_head"],
    }) + "\n")
    print(f"wrote {out} (r={args.rank}, b_sigma={args.b_sigma}, seed={args.seed})")


if __name__ == "__main__":
    main()
