#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""TP=2 overlap-step fault recovery (live, 2 GPUs).

Needs a binary built with `cmake -DXE_SERVE_FAULT_INJECT=ON`. For each case the script starts
`xe-serve --serve --tp 2 --prefill-chunk 4096`, injects one fault into the first overlap prefill step, and
sends three greedy requests:

  R1  8K-token prompt  -> must fail closed with a TP peer barrier timeout (HTTP 500)
  R2  same prompt      -> must succeed and equal the text of the uninjected control run
  R3  short prompt     -> must succeed and equal the control

Cases (XE_FAULT_TP_OVERLAP / overlap mode):
  err   + full-layer overlap  : error word written after the step drains
  stall + HC microbatch plan  : real in-kernel peer-barrier timeout inside the overlap step
                                (XE_TP_OVERLAP=1 XE_TP_FULL_OVERLAP=0; the full-layer step launches no peer barrier)
Each case runs in direct P2P mode and, with --relay, also with XE_TP_NO_P2P=1.

A binary without the drained-step recovery fix fails R2/R3 with 'engine poisoned ... restart process'.

usage: test_tp2_overlap_fault_recovery.py --binary <xe-serve> --model <Qwen4 dir> [--kernels <dir>] [--relay]
"""
import argparse, json, os, signal, subprocess, sys, time, urllib.error, urllib.request

PORT = 18977


def request(body, timeout=200):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read())["choices"][0]["text"]
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")


def run_case(args, env_extra, prompt):
    cmd = [args.binary, "--model", args.model, "--serve", "--port", str(PORT), "--host", "127.0.0.1",
           "--no-update-check", "--max-seq", "32768", "--tp", "2", "--prefill-chunk", "4096", "--mtp-k", "0",
           "--no-prefix-cache"]
    if args.kernels:
        cmd += ["--kernels", args.kernels]
    env = os.environ.copy()
    env.update(env_extra)
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            start_new_session=True)
    try:
        t0 = time.time()
        while True:
            if proc.poll() is not None:
                raise RuntimeError("server exited: " + proc.stdout.read()[-2000:])
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).read()
                break
            except Exception:
                if time.time() - t0 > 300:
                    raise
                time.sleep(2)
        out = [request({"prompt": prompt, "max_tokens": 48, "temperature": 0}),
               request({"prompt": prompt, "max_tokens": 48, "temperature": 0}),
               request({"prompt": "The capital of France is", "max_tokens": 16, "temperature": 0})]
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--kernels")
    ap.add_argument("--relay", action="store_true", help="also run every case with XE_TP_NO_P2P=1")
    args = ap.parse_args()

    # About 8K tokens of plain prose: the first 4096-token chunk is an overlap step.
    prompt = " ".join(f"Section {i}: the scheduler moves work between two devices and checks every result."
                      for i in range(560))
    hc_plan = {"XE_TP_OVERLAP": "1", "XE_TP_FULL_OVERLAP": "0"}
    cases = [("err/full-layer", {"XE_FAULT_TP_OVERLAP": "err"}, {}),
             ("stall/hc-microbatch", {"XE_FAULT_TP_OVERLAP": "stall"}, hc_plan)]
    paths = [("p2p", {})] + ([("relay", {"XE_TP_NO_P2P": "1"})] if args.relay else [])
    failures = 0
    for pname, penv in paths:
        for cname, fenv, plan in cases:
            control = run_case(args, {**penv, **plan}, prompt)
            if any(s != 200 for s, _ in control):
                print(f"FAIL {pname} {cname}: control run failed: {control}")
                failures += 1
                continue
            got = run_case(args, {**penv, **plan, **fenv, "XE_FAULT_TP_OVERLAP_STEP": "1"}, prompt)
            ok = (got[0][0] == 500 and "barrier timeout" in got[0][1]
                  and got[1] == control[1] and got[2] == control[2])
            print(f"{'PASS' if ok else 'FAIL'} {pname} {cname}: R1={got[0][0]} R2={got[1][0]} "
                  f"R3={got[2][0]} R2==control={got[1] == control[1]} R3==control={got[2] == control[2]}")
            if not ok:
                print("   R1:", got[0][1][:200], "\n   R2:", got[1][1][:200])
                failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
