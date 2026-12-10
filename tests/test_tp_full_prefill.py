#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Same-binary TP=2 parity check on two peer-capable Xe GPUs (also forces host staging)."""
import argparse
from array import array
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path, required=True, help="CSV token IDs for a text prompt")
    parser.add_argument("--bin", default=root / "build/xe-serve", type=Path)
    parser.add_argument("--kernels", default=root / "kernels", type=Path)
    parser.add_argument("--chunk", default=8192, choices=(4096, 5120, 6144, 7168, 8192), type=int)
    parser.add_argument("--ngram-table", type=Path)
    args = parser.parse_args()
    ids = [int(v) for v in args.prompt_file.read_text().strip().split(",")]
    if len(ids) < args.chunk:
        parser.error("the prompt must contain at least one full chunk")
    config = json.loads((args.model / "config.json").read_text())
    vocab = config.get("text_config", config)["vocab_size"]
    cmd = [args.bin, "--model", args.model, "--kernels", args.kernels, "--prompt-file", args.prompt_file,
           "--tp", "2", "--no-prefix-cache", "--no-vision", "--no-mtp", "--mtp-k", "0",
           "--greedy", "--prefill-chunk", str(args.chunk), "--max-seq", str(len(ids)+64),
           "--max-tokens", "32", "--print-tokens"]
    if args.ngram_table:
        cmd += ["--ngram-table", args.ngram_table]
    base = os.environ.copy()
    for key in ("XE_NO_TP_SP", "XE_TP_NO_P2P", "XE_TP_OVERLAP", "XE_TP_FULL_OVERLAP", "XE_TP_NO_OVERLAP"):
        base.pop(key, None)
    ref = None
    with tempfile.TemporaryDirectory() as tmp:
        for staged in (False, True):
            for mode in ("eu", "serial", "overlap"):
                tag = ("staged" if staged else "p2p") + "/" + mode
                env = base.copy()
                if staged:
                    env["XE_TP_NO_P2P"] = "1"
                if mode == "eu":
                    env["XE_TP_OVERLAP"] = "0"
                else:
                    env.update(XE_TP_OVERLAP="1", XE_TP_FULL_OVERLAP="1", XE_TP_NO_OVERLAP=str(int(mode == "serial")))
                path = Path(tmp) / (tag.replace("/", "_") + ".f32")
                p = subprocess.run([*cmd, "--dump-logits", path], env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, timeout=900)
                if p.returncode:
                    raise RuntimeError(f"{tag}: exit {p.returncode}\n{p.stdout[-3000:]}")
                transport = "path=GPU-direct Host USM WC" if staged else "path=direct P2P VRAM"
                if mode != "eu":
                    proof = f"full-layer prefill executed: M={args.chunk} half={args.chunk//2} mode={mode}"
                    if proof not in p.stdout:
                        raise RuntimeError(f"{tag}: no receipt for the requested full-layer schedule")
                tokens = re.search(r"^\[tokens\] (.+)$", p.stdout, re.M)
                pre = re.search(r"^\[prefill\] (\d+) tokens in ([\d.]+) ms", p.stdout, re.M)
                if transport not in p.stdout or not tokens or not pre or int(pre[1]) != len(ids):
                    raise RuntimeError(f"{tag}: wrong transport, prompt size or missing output\n{p.stdout[-3000:]}")
                out = [int(t) for t in tokens[1].split()]
                logits = array("f")
                logits.frombytes(path.read_bytes())
                if len(out) != 32 or len(logits) != vocab or not all(map(math.isfinite, logits)):
                    raise RuntimeError(f"{tag}: invalid token count or invalid logits")
                if ref is None:
                    ref = out, logits
                ndiff = sum(a != b for a, b in zip(out, ref[0]))
                err = max(abs(a-b) for a, b in zip(logits, ref[1]))
                print(f"{tag}: {pre[2]} ms, ndiff={ndiff}/32, max_abs_logit={err:.8g}", flush=True)
                if ndiff or err >= 1e-5:
                    raise RuntimeError(f"{tag}: parity failure against p2p/eu")


if __name__ == "__main__":
    main()
