#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Depth scaling benchmark (model-card default sampling) for xe-serve."""
import argparse
import re
import subprocess
import tempfile
from pathlib import Path
from tokenizers import Tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bin", default=str(Path(__file__).resolve().parent.parent / "build" / "xe-serve"))
    ap.add_argument("--kernels", default=str(Path(__file__).resolve().parent.parent / "kernels"))
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--kv-dtype", default="bf16")
    ap.add_argument("--dspark", type=int, default=0)
    ap.add_argument("--depths", default="64,8192,32768")
    ap.add_argument("--max-tokens", type=int, default=128)
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(Path(args.model) / "tokenizer.json"))
    filler = tok.encode("The quick brown fox jumps over the lazy dog while benchmarking Xe2 memory bandwidth. ", add_special_tokens=False).ids
    for depth in [int(x) for x in args.depths.split(",")]:
        pids = (filler * (depth // len(filler) + 2))[:depth]
        max_seq = max(4096, depth + args.max_tokens + 256)
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=True) as tf:
            tf.write(",".join(map(str, pids)))
            tf.flush()
            cmd = [
                args.bin, "--model", args.model, "--kernels", args.kernels,
                "--device", str(args.device), "--kv-dtype", args.kv_dtype,
                "--max-seq", str(max_seq), "--max-tokens", str(args.max_tokens),
                "--seed", "42", "--prompt-file", tf.name,
            ]
            if args.dspark > 0:
                cmd += ["--dspark", str(args.dspark)]
            out = subprocess.check_output(cmd, text=True)
        pre = re.search(r"\[prefill\] (.+)", out)
        dec = re.search(r"\[decode\] (.+)", out)
        print(f"depth={depth:5d} | {pre.group(1) if pre else ''} | {dec.group(1) if dec else ''}")


if __name__ == "__main__":
    main()
