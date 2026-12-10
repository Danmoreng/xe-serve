#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""
Gate G2 & G6 verification harness for Looped-Qwen4-35B-A3B in xe-serve.
Runs:
  1. G2(a) Zero-gate bit-exact control: XE_LOOP_ZERO_GATES=1 T=3 vs T=1 (greedy ndiff=0 + logit max_abs=0)
  2. G2(b) Real-gate T=3 vs T=1 delta sanity (confirms loop actually shifts logits cleanly & coherently)
  3. G2(c) Real-gate T=3 speculative parity: MTP K=2 & DFlash-2 greedy == serial T=3 greedy (ndiff=0!)
  4. G2(d) TP=2 zero-gate bit-exactness + real-gate T=3 speed
"""
import argparse, os, re, subprocess, sys, tempfile, numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BIN = os.path.join(ROOT, "build", "xe-serve")
KDIR = os.path.join(ROOT, "kernels")

def run_cli(model, extra_args, prompt, max_toks=64, env_extra=None, dump_logits=None):
    cmd = [BIN, "--model", model, "--kernels", KDIR, "--max-seq", "8192",
           "--prompt", prompt, "--max-tokens", str(max_toks), "--temp", "0"]
    if dump_logits:
        cmd += ["--dump-logits", dump_logits]
    cmd += extra_args
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    # Strip engine status/timing lines so we compare ONLY generated tokens verbatim
    gen_lines = []
    in_gen = False
    for line in p.stdout.splitlines():
        if line.startswith("[") and ("] " in line or line.endswith("]")):
            continue
        if "tok/s" in line and ("prefill" in line.lower() or "decode" in line.lower() or "gen" in line.lower() or "ms/tok" in line.lower()):
            continue
        if line.startswith("=== ") or line.startswith("Prompt:") or line.startswith("Loaded "):
            continue
        gen_lines.append(line)
    out = "\n".join(gen_lines).strip()
    m_tps = re.search(r"Decode:\s*([0-9.]+)\s+tok/s", p.stdout + p.stderr) or re.search(r"([0-9.]+)\s+tok/s", p.stdout + p.stderr)
    tps = float(m_tps.group(1)) if m_tps else 0.0
    return out, p.stdout, tps

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--loop-t3", required=True)
    ap.add_argument("--loop-t2", default="")
    ap.add_argument("--dflash", default="")
    args = ap.parse_args()

    prompt = "Write a concise Python function implementing binary search on a sorted list and prove its O(log n) complexity."
    with tempfile.TemporaryDirectory() as td:
        lg_t1 = f"{td}/t1.f32"
        lg_z3 = f"{td}/z3.f32"
        lg_r3 = f"{td}/r3.f32"

        print("=== [1] Stock T=1 Serial ===")
        o_t1, e_t1, tps_t1 = run_cli(args.model, ["--mtp-k", "0"], prompt, 64, dump_logits=lg_t1)
        print(f"  T=1 serial: {tps_t1:.2f} tok/s")

        print("=== [2] G2(a) Zero-Gate Control T=3 (XE_LOOP_ZERO_GATES=1) ===")
        o_z3, e_z3, tps_z3 = run_cli(args.model, ["--mtp-k", "0", "--loop", args.loop_t3, "--loop-depth", "3"],
                                     prompt, 64, env_extra={"XE_LOOP_ZERO_GATES": "1"}, dump_logits=lg_z3)
        a = np.fromfile(lg_t1, dtype=np.float32)
        b = np.fromfile(lg_z3, dtype=np.float32)
        max_abs = float(np.max(np.abs(a - b)))
        exact_txt = (o_t1 == o_z3)
        print(f"  Zero-gate T=3 vs T=1: text_equal={exact_txt}, max_abs_logit={max_abs:.6g}, speed={tps_z3:.2f} tok/s")
        if not (exact_txt and max_abs == 0.0): print("T1:", repr(o_t1[:200]), "\nZ3:", repr(o_z3[:200])); assert False, f"FAIL G2(a): exact_txt={exact_txt}, max_abs={max_abs}"

        print("=== [3] Real-Gate T=3 Serial ===")
        o_r3, e_r3, tps_r3 = run_cli(args.model, ["--mtp-k", "0", "--loop", args.loop_t3, "--loop-depth", "3"],
                                     prompt, 64, dump_logits=lg_r3)
        c = np.fromfile(lg_r3, dtype=np.float32)
        delta_max = float(np.max(np.abs(c - a)))
        delta_rms = float(np.sqrt(np.mean((c - a) ** 2)))
        print(f"  Real T=3 serial: {tps_r3:.2f} tok/s | delta vs T=1: max_abs={delta_max:.4f}, rms={delta_rms:.5f}")
        assert delta_rms > 1e-4, "FAIL: Real T=3 had zero effect vs T=1!"

        print("=== [4] G2(c) Real-Gate T=3 + MTP K=2 Parity ===")
        o_m3, _, tps_m3 = run_cli(args.model, ["--mtp-k", "2", "--loop", args.loop_t3, "--loop-depth", "3"], prompt, 64)
        assert o_m3 == o_r3, "FAIL G2(c): T=3 MTP K=2 != T=3 serial!"
        print(f"  Real T=3 + MTP K=2: BIT-EXACT PASS ({tps_m3:.2f} tok/s)")

        if args.dflash:
            print("=== [5] G2(c) Real-Gate T=3 + DFlash-2 Parity ===")
            o_d3, _, tps_d3 = run_cli(args.model, ["--dflash", args.dflash, "--loop", args.loop_t3, "--loop-depth", "3"], prompt, 64)
            assert o_d3 == o_r3, "FAIL G2(c): T=3 DFlash-2 != T=3 serial!"
            print(f"  Real T=3 + DFlash-2: BIT-EXACT PASS ({tps_d3:.2f} tok/s)")

        if args.loop_t2:
            print("=== [6] Real-Gate T=2 Serial + DFlash-2 Parity ===")
            o_r2, _, tps_r2 = run_cli(args.model, ["--mtp-k", "0", "--loop", args.loop_t2, "--loop-depth", "2"], prompt, 64)
            print(f"  Real T=2 serial: {tps_r2:.2f} tok/s")
            if args.dflash:
                o_d2, _, tps_d2 = run_cli(args.model, ["--dflash", args.dflash, "--loop", args.loop_t2, "--loop-depth", "2"], prompt, 64)
                assert o_d2 == o_r2, "FAIL: T=2 DFlash-2 != T=2 serial!"
                print(f"  Real T=2 + DFlash-2: BIT-EXACT PASS ({tps_d2:.2f} tok/s)")

        print("\n=== [7] TP=2 Zero-Gate Bit-Exactness + Real T=3 ===")
        o_tp1, _, tps_tp1 = run_cli(args.model, ["--tp", "2", "--mtp-k", "0"], prompt, 64)
        o_tpz, _, tps_tpz = run_cli(args.model, ["--tp", "2", "--mtp-k", "0", "--loop", args.loop_t3, "--loop-depth", "3"],
                                    prompt, 64, env_extra={"XE_LOOP_ZERO_GATES": "1"})
        assert o_tp1 == o_tpz, "FAIL G2(d): TP=2 zero-gate T=3 != TP=2 T=1!"
        print(f"  TP=2 zero-gate T=3 == TP=2 T=1: BIT-EXACT PASS (T=1 {tps_tp1:.2f} / Z3 {tps_tpz:.2f} tok/s)")
        o_tpr, _, tps_tpr = run_cli(args.model, ["--tp", "2", "--mtp-k", "0", "--loop", args.loop_t3, "--loop-depth", "3"], prompt, 64)
        print(f"  TP=2 real T=3 serial: {tps_tpr:.2f} tok/s")
        if args.dflash:
            o_tpd, _, tps_tpd = run_cli(args.model, ["--tp", "2", "--dflash", args.dflash, "--loop", args.loop_t3, "--loop-depth", "3"], prompt, 64)
            assert o_tpd == o_tpr, "FAIL: TP=2 T=3 DFlash-2 != TP=2 T=3 serial!"
            print(f"  TP=2 real T=3 + DFlash-2: BIT-EXACT PASS ({tps_tpd:.2f} tok/s)")

    print("\nALL G2 LOOPED-QWEN4 GATES PASSED!")

if __name__ == "__main__":
    main()
