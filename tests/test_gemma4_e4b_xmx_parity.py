#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Gemma-4 E4B GPU parity: default XMX prefill/decode vs the scalar pre-PR path.

Requires an E4B XeBit4 checkpoint and an Intel GPU. The control uses
--prefill-chunk 128 plus XE_G4_PREFILL_SIMT=1, XE_G4_DECODE_SIMT=1,
XE_G4_DEC_W4A8=0 and XE_G4_DEC_FUSE=0. The candidate unsets those switches and
uses the E4B default 1024-row prefill chunk. Greedy token IDs must have ndiff=0.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SWITCHES = ["XE_G4_PREFILL_SIMT", "XE_G4_DECODE_SIMT", "XE_G4_DEC_W4A8", "XE_G4_DEC_FUSE", "XE_G4_TS_DECODE"]
CONTROL_ENV = {
    "XE_G4_PREFILL_SIMT": "1",
    "XE_G4_DECODE_SIMT": "1",
    "XE_G4_DEC_W4A8": "0",
    "XE_G4_DEC_FUSE": "0",
}


def extract_tokens(text):
    m = re.search(r"\[tokens\]([^\n]*)", text)
    if not m:
        return []
    return [int(x) for x in m.group(1).strip().split() if x.lstrip("-").isdigit()]


def ndiff(a, b):
    return sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))


def prefill_tokens(text):
    m = re.search(r"\[prefill\] (\d+) tokens", text)
    return int(m.group(1)) if m else 0


def is_e4b_checkpoint(model):
    try:
        cfg = json.loads((Path(model) / "config.json").read_text())
    except Exception as exc:
        raise RuntimeError(f"cannot read config.json: {exc}") from exc
    text = cfg.get("text_config", cfg)
    return (text.get("hidden_size") == 2560 and text.get("num_hidden_layers") == 42 and
            text.get("hidden_size_per_layer_input") == 256 and text.get("num_kv_shared_layers") == 18 and
            text.get("attention_k_eq_v") is False)


def run_case(args, prompt, env_extra, extra_cli, timeout):
    env = os.environ.copy()
    for key in SWITCHES:
        env.pop(key, None)
    env.update(env_extra)
    cmd = [
        str(args.bin), "--model", str(args.model), "--kernels", str(args.kernels),
        "--device", str(args.device), "--max-seq", str(args.max_seq), "--prompt", prompt,
        "--max-tokens", str(args.max_tokens), "--greedy", "--print-tokens", "--no-update-check",
    ] + extra_cli
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    dt = time.time() - t0
    combined = proc.stdout + "\n" + proc.stderr
    return proc.returncode, extract_tokens(combined), combined, dt


def compare(args, label, prompt, extra_cli, timeout):
    control_cli = ["--prefill-chunk", "128"] + extra_cli
    rc0, control, out0, dt0 = run_case(args, prompt, CONTROL_ENV, control_cli, timeout)
    rc1, candidate, out1, dt1 = run_case(args, prompt, {}, extra_cli, timeout)
    if rc0 != 0:
        raise RuntimeError(f"{label} control failed rc={rc0}: {out0[-1000:]}")
    if rc1 != 0:
        raise RuntimeError(f"{label} candidate failed rc={rc1}: {out1[-1000:]}")
    if len(control) < args.max_tokens or len(candidate) < args.max_tokens:
        raise RuntimeError(f"{label}: short token output control={len(control)} candidate={len(candidate)}")
    pre0 = prefill_tokens(out0)
    pre1 = prefill_tokens(out1)
    if pre0 <= 1024 or pre1 <= 1024:
        raise RuntimeError(f"{label}: prompt does not exercise the 1024-row E4B chunk boundary "
                           f"(control_prefill={pre0}, candidate_prefill={pre1})")
    diff = ndiff(control, candidate)
    ok = diff == 0
    print(f"[{'PASS' if ok else 'FAIL'}] {label}: ndiff={diff}/{args.max_tokens} "
          f"prefill={pre0}/{pre1} control={dt0:.1f}s candidate={dt1:.1f}s", flush=True)
    if not ok:
        first = next((i for i, (a, b) in enumerate(zip(control, candidate)) if a != b), min(len(control), len(candidate)))
        print(f"first_diff_index={first} control_token={control[first] if first < len(control) else 'EOF'} "
              f"candidate_token={candidate[first] if first < len(candidate) else 'EOF'}", flush=True)
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Gemma-4 E4B XeBit4 checkpoint directory")
    ap.add_argument("--bin", default=str(ROOT / "build" / "xe-serve"))
    ap.add_argument("--kernels", default=str(ROOT / "kernels"))
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--mtp-model", default="", help="Optional E4B Assistant checkpoint for the MTP/W4A8 parity arm")
    ap.add_argument("--mtp-k", type=int, default=2)
    args = ap.parse_args()

    if not Path(args.bin).exists():
        raise RuntimeError(f"xe-serve binary not found: {args.bin}")
    if not is_e4b_checkpoint(args.model):
        raise RuntimeError("model is not the supported Gemma-4 E4B geometry; this parity test is E4B-only")

    paragraph = (
        "Attention kernels must preserve exact token output while overlapping memory loads with matrix work. "
        "This repeated prefill paragraph exercises full attention, sliding attention, per-layer embeddings, "
        "the language-model head, chunked prefill boundaries, and scalar decode over more than one thousand tokens. "
    )
    prompt = paragraph * 40

    ok = compare(args, "serial xmx-vs-scalar", prompt, [], args.timeout)
    if args.mtp_model:
        ok = compare(args, "mtp xmx/w4a8-vs-scalar", prompt,
                     ["--mtp-model", args.mtp_model, "--mtp-k", str(args.mtp_k)], args.timeout) and ok
    else:
        print("[SKIP] mtp xmx/w4a8-vs-scalar: pass --mtp-model <E4B Assistant directory>", flush=True)
    print("GEMMA4_E4B_XMX_PARITY_PASS" if ok else "GEMMA4_E4B_XMX_PARITY_FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
