#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Parity & logit verification suite for xe-serve (Inkling-2-Mini, Gemma-4, Qwen3.8, Nanbeige4.3)."""
import argparse
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from tokenizers import Tokenizer


def run_xe2(binary, kernels, model, device, prompt_ids, extra_args, max_seq=4096, max_tokens=64, dump_logits=None):
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=True) as tf:
        tf.write(",".join(map(str, prompt_ids)))
        tf.flush()
        cmd = [
            str(binary), "--model", str(model), "--kernels", str(kernels),
            "--device", str(device), "--max-seq", str(max_seq),
            "--max-tokens", str(max_tokens), "--prompt-file", tf.name,
        ] + extra_args
        if dump_logits:
            cmd += ["--dump-logits", str(dump_logits)]
        p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"xe-serve failed (rc={p.returncode}): {p.stderr.strip()}")
    m_tok = re.search(r"\[tokens\] (.+)", p.stdout)
    m_dec = re.search(r"\[decode\] .* -> ([\d.]+) tok/s", p.stdout)
    toks = [int(x) for x in m_tok.group(1).split()] if m_tok else []
    tps = float(m_dec.group(1)) if m_dec else 0.0
    return toks, tps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to Inkling-2-Mini or Gemma-4-XeBit4 model directory")
    ap.add_argument("--bin", default=str(Path(__file__).resolve().parent.parent / "build" / "xe-serve"))
    ap.add_argument("--kernels", default=str(Path(__file__).resolve().parent.parent / "kernels"))
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--dspark", type=int, default=0, help="Enable DSpark K (Inkling-2-Mini)")
    ap.add_argument("--suffix-draft", type=int, default=0, help="Enable SuffixDrafter K (use --greedy for Gemma-4 across split boundaries)")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--check-logits", action="store_true", help="Compare FP32 first-token logits (max_abs_logit == 0.0)")
    ap.add_argument("--max-tokens", type=int, default=160)
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(Path(args.model) / "tokenizer.json"))
    prompts = {
        "short": tok.encode("What is the capital of France?", add_special_tokens=True).ids,
        "code": tok.encode("Write a Python function to compute Fibonacci numbers.", add_special_tokens=True).ids,
    }
    base_flags = ["--greedy"] if args.greedy else ["--seed", "42"]
    for name, pids in prompts.items():
        with tempfile.TemporaryDirectory() as td:
            la = Path(td) / "a.bin" if args.check_logits else None
            lb = Path(td) / "b.bin" if args.check_logits else None
            base, tps0 = run_xe2(args.bin, args.kernels, args.model, args.device, pids, base_flags, max_tokens=args.max_tokens, dump_logits=la)
            extra = list(base_flags)
            if args.dspark > 0:
                extra += ["--dspark", str(args.dspark)]
            elif args.suffix_draft > 0:
                extra += ["--suffix-draft", str(args.suffix_draft)]
            else:
                extra += ["--force-spirv"]
            cand, tps1 = run_xe2(args.bin, args.kernels, args.model, args.device, pids, extra, max_tokens=args.max_tokens, dump_logits=lb)
            ok = (base == cand)
            lmsg = ""
            if args.check_logits:
                ba, bb = la.read_bytes(), lb.read_bytes()
                if len(ba) == 0 or len(ba) != len(bb) or (len(ba) % 4) != 0:
                    raise RuntimeError(f"Logit file size mismatch: {len(ba)} vs {len(bb)}")
                fa = struct.unpack("<" + "f" * (len(ba) // 4), ba)
                fb = struct.unpack("<" + "f" * (len(bb) // 4), bb)
                max_diff = max(abs(x - y) for x, y in zip(fa, fb))
                lmsg = f" | max_abs_logit={max_diff:.8f}"
                if max_diff != 0.0:
                    ok = False
            print(f"[{name:6s}] base={tps0:.2f} tok/s | test={tps1:.2f} tok/s | EXACT={ok}{lmsg}")
            if not ok:
                sys.exit(1)
    print("ALL PARITY CHECKS PASSED")


if __name__ == "__main__":
    main()
