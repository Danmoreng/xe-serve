#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Reproducible benchmark suite for xe-serve v0.2.0 (frozen Code / Math / Explain prompts)."""
import argparse
import re
import subprocess
import sys
from pathlib import Path

PROMPTS = {
    "code": "Write a clean Python function implementing binary search with edge-case handling and unit tests.",
    "math": "A train leaves station A at 80 km/h and another leaves station B 300 km away at 100 km/h toward each other. When and where do they meet? Verify your answer.",
    "explain": "Explain how TCP congestion control (AIMD, slow start, congestion avoidance, fast recovery) works, step by step.",
}

FAMILY_DEFAULTS = {
    "qwen3":    {"temp": 1.0, "top_p": 0.95, "top_k": 20},
    "gemma4":   {"temp": 1.0, "top_p": 0.95, "top_k": 64},
    "inkling2": {"temp": 1.0, "top_p": 1.00, "top_k": 0},
    "llama":    {"temp": 0.6, "top_p": 0.95, "top_k": 0},
}


def run_case(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    out = r.stdout + "\n" + r.stderr
    if r.returncode != 0:
        raise RuntimeError(f"Command failed (rc={r.returncode}): {' '.join(cmd)}\n{out}")
    m = re.search(r"\[decode\].*?->\s*([0-9.]+)\s*tok/s", out)
    vram = re.search(r"(?:GPU alloc:|VRAM allocated:|Ready:.*?VRAM=)\s*([0-9.]+)\s*GiB", out)
    if not m:
        raise RuntimeError(f"Could not parse [decode] tok/s from output:\n{out}")
    return float(m.group(1)), (vram.group(1) + " GiB") if vram else "?", out


def main():
    ap = argparse.ArgumentParser(description="Run standardized xe-serve Code/Math/Explain benchmark suite.")
    ap.add_argument("--bin", default=str(Path(__file__).resolve().parent.parent / "build" / "xe-serve"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--family", choices=list(FAMILY_DEFAULTS.keys()), required=True)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--runs", type=int, default=1, help="Number of repetitions per prompt (reports median)")
    ap.add_argument("--code-no-think", action="store_true", help="Pass --no-think on the code prompt")
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]

    sp = FAMILY_DEFAULTS[args.family]
    print(f"Model: {args.model} | Family: {args.family} | Sampling: T={sp['temp']} top_p={sp['top_p']} top_k={sp['top_k']} seed={args.seed} | max_tokens={args.max_tokens}")
    for key, prompt in PROMPTS.items():
        rates = []
        vram_str = "?"
        for _ in range(args.runs):
            cmd = [
                args.bin, "--device", str(args.device), "--model", args.model,
                "--max-tokens", str(args.max_tokens),
                "--temp", str(sp["temp"]), "--top-p", str(sp["top_p"]),
                "--top-k", str(sp["top_k"]), "--seed", str(args.seed),
            ] + extra
            if key == "code" and args.code_no_think:
                cmd.append("--no-think")
            cmd += ["--chat", prompt]
            tps, vram_str, _ = run_case(cmd)
            rates.append(tps)
        rates.sort()
        med = rates[len(rates) // 2]
        print(f"  {key:8s}: {med:6.2f} tok/s (n={args.runs}, VRAM={vram_str})")


if __name__ == "__main__":
    main()
