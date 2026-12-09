#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Cold-run parity of the Tier-2 prefix cache on Qwen4-35B-A3B (GPU + model required).

What it guards
--------------
A request that restores nothing must produce the same text with the prefix cache enabled as with
`--no-prefix-cache`. Two things used to break that on every chat request with a cache budget:

  1. The system-boundary split (`Tier2CheckpointPlan::split_at`) ended a prefill chunk at the raw token
     count of the system prompt, an arbitrary number. The GDN WY recurrence packs the linear-attention
     state to BF16 once per 64-row block and the block grid runs from the launch start, so an unaligned
     split shifted the grid and changed sampled tokens. The split is now rounded down to a multiple of 64
     (`xe2::q4_request_split`), which keeps the grid identical to an unsplit run.
  2. `Q4PrefillCheckpoint` clamped the last chunk to end at n_prompt - 1, which forwarded the final
     prompt token as a chunk of its own and regrouped the same recurrence. Prompts longer than 64 tokens
     are no longer clamped; the Tier-2 tail checkpoint provides the reuse at a natural 64-row boundary.

`tests/test_prefix_cache_parity.py` does not reach either path: it drives /v1/completions with raw
prompts, so `system_prefix_tokens` is 0 and no system split is planned. This suite drives
/v1/chat/completions with a system block long enough to force the split.

Gates
-----
  G0 vacuity          the system block is >= kMinSystemPrefix (256 tokens) AND at least one cache-phase
                      response reused a prefix; without both, G1 and G2 would pass for the wrong reason
  G1 parity           every cache-phase response is bit-identical to the --no-prefix-cache baseline
  G2 plan reference   every response with XE_NO_TIER2_MID=1 (Tier-2 plan off) is bit-identical to the
                      baseline; it separates a Tier-2 plan defect from an unrelated source of drift

Usage
-----
  python3 tests/test_tier2_split_parity.py \
      --model /path/to/qwen4-35b-a3b-xebit4 \
      [--ngram-table /path/to/ngram_int8_row128.bin] [--device 0]

Server logs are kept in a temp directory printed at the end. Exits 0 on success, 1 on a gate failure.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

K_MIN_SYSTEM_PREFIX = 256  # Tier2CheckpointPlan::kMinSystemPrefix

# Long enough to clear kMinSystemPrefix once rendered as a chat system block.
SYS = ("You are a precise assistant. Read the material carefully and answer only "
       "what is asked. " * 60)

PRE = ("Background material follows. The archive catalogues seventeen thousand "
       "harbour records, each cross-referenced against tide tables and signal "
       "logs. Readers should note the discrepancies in the winter volumes. ") * 12

# Every prompt shares SYS and PRE, so they share the system boundary the split
# is forced at. Generation is long enough that a one-word numeric change or an
# added preamble is visible in the comparison.
SEQUENCE = [
    ("C0", PRE + "How many harbour records does the archive catalogue? Answer in words."),
    ("C1", PRE + "List three things a reader should note, one per line."),
    ("C2", PRE + "Rewrite the first sentence of the background material in your own words."),
    ("C3", PRE + "Summarise the background material in one sentence."),
]


class Server:
    def __init__(self, binary, model, kernels, device, port, extra_args, log_path,
                 max_seq, max_concurrent, ngram_table, env=None):
        cmd = [
            str(binary), "--serve",
            "--model", str(model),
            "--kernels", str(kernels),
            "--device", str(device),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--max-seq", str(max_seq),
            "--max-concurrent", str(max_concurrent),
            "--no-think",
            "--no-update-check",
        ]
        if ngram_table:
            cmd += ["--ngram-table", str(ngram_table)]
        cmd += list(extra_args)
        self.port = port
        self.log_path = Path(log_path)
        self._log = open(self.log_path, "w")
        run_env = dict(os.environ)
        if env:
            run_env.update(env)
        self.proc = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT,
                                     cwd=str(REPO), env=run_env)

    def wait_ready(self, timeout_s):
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited early (rc={self.proc.returncode}); see {self.log_path}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=3) as r:
                    if r.status == 200:
                        return
            except Exception:
                time.sleep(2.0)
        raise RuntimeError(f"server not healthy after {timeout_s}s; see {self.log_path}")

    def stop(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        try:
            self._log.close()
        except OSError:
            pass


def _post(port, path, obj, timeout_s=600):
    body = json.dumps(obj).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        return json.load(r)


def chat(port, user_text, max_tokens, timeout_s=600):
    resp = _post(port, "/v1/chat/completions",
                 {"model": "qwen4", "messages": [{"role": "system", "content": SYS},
                                                 {"role": "user", "content": user_text}],
                  "max_tokens": max_tokens, "temperature": 0, "stream": False}, timeout_s)
    usage = resp.get("usage", {}) or {}
    details = usage.get("prompt_tokens_details", {}) or {}
    return {"text": resp["choices"][0]["message"]["content"],
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "cached_tokens": details.get("cached_tokens")}


def run_phase(name, args, port, extra_args, env, logdir):
    print(f"\n=== phase '{name}': port {port} {' '.join(extra_args)} {env or ''}")
    srv = Server(args.bin, args.model, args.kernels, args.device, port, extra_args,
                 Path(logdir) / f"{name}.log", args.max_seq, args.max_concurrent,
                 args.ngram_table, env)
    try:
        srv.wait_ready(args.load_timeout)
        results = []
        for label, text in SEQUENCE:
            r = chat(srv.port, text, args.max_tokens)
            r["label"] = label
            results.append(r)
            print(f"  {label:3s} prompt_tokens={r['prompt_tokens']:5d} cached={str(r['cached_tokens']):>5}")
        return srv, results
    except Exception:
        srv.stop()
        raise


def main():
    ap = argparse.ArgumentParser(description="Parity suite for the Tier-2 system-boundary chunk split")
    ap.add_argument("--model", required=True)
    ap.add_argument("--bin", default=str(REPO / "build" / "xe-serve"))
    ap.add_argument("--kernels", default=str(REPO / "kernels"))
    ap.add_argument("--ngram-table", default=None)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--port-base", type=int, default=8400, help="phases use port-base (baseline), +1 (cache), +2 (notier2), +4 (fixture probe)")
    ap.add_argument("--max-seq", type=int, default=8192)
    ap.add_argument("--max-concurrent", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--load-timeout", type=int, default=300)
    args = ap.parse_args()

    failures = []
    notes = []
    logdir = Path(tempfile.mkdtemp(prefix="t2split-"))
    print(f"server logs: {logdir}")

    try:
        # ---- G0 vacuity: is the system block long enough, and does Tier-2 fire? ----
        srv0 = Server(args.bin, args.model, args.kernels, args.device, args.port_base + 4, [],
                      Path(logdir) / "probe.log", args.max_seq, args.max_concurrent, args.ngram_table)
        try:
            srv0.wait_ready(args.load_timeout)
            ids = _post(srv0.port, "/tokenize", {"messages": [{"role": "system", "content": SYS}]},
                        timeout_s=120).get("tokens") or []
            sys_tokens = len(ids)
        finally:
            srv0.stop()
        if sys_tokens < K_MIN_SYSTEM_PREFIX:
            raise RuntimeError(f"SYS renders to {sys_tokens} tokens; Tier2CheckpointPlan::kMinSystemPrefix "
                               f"is {K_MIN_SYSTEM_PREFIX}, so no split would be forced and every gate "
                               f"below would pass vacuously. Lengthen SYS.")
        print(f"  fixture: system block = {sys_tokens} tokens (kMinSystemPrefix = {K_MIN_SYSTEM_PREFIX})")

        # ---- phase 1: baseline (no cache) ----
        srv_b, base = run_phase("baseline", args, args.port_base, ["--no-prefix-cache"], None, logdir)
        srv_b.stop()
        base_by = {r["label"]: r["text"] for r in base}

        # ---- phase 2: cache enabled (plan active, split forced) ----
        srv_c, cached = run_phase("cache", args, args.port_base + 1, [], None, logdir)
        srv_c.stop()

        fired = [r["label"] for r in cached if (r["cached_tokens"] or 0) > 0]
        g0_ok = bool(fired)
        if not g0_ok:
            failures.append("G0 vacuity: no cache-phase response reused a prefix, so Tier-2 never "
                            "fired and the parity gates below prove nothing")
        print(f"\n[G0 vacuity       ] {'PASS' if g0_ok else 'FAIL'} (Tier-2 fired on: {fired or 'nothing'})")

        # ---- G1 parity: the regression gate ----
        diverged = [r["label"] for r in cached if r["text"] != base_by[r["label"]]]
        g1_ok = not diverged
        if not g1_ok:
            failures.append(f"G1 parity: cache-enabled cold runs differ from the --no-prefix-cache "
                            f"baseline on {diverged}; the prefix-cache chunking perturbs runs that "
                            f"restore nothing")
        print(f"[G1 parity        ] {'PASS' if g1_ok else 'FAIL'} "
              f"({len(cached) - len(diverged)}/{len(cached)} identical; diverged: {diverged or 'none'})")

        # ---- G2 plan reference: XE_NO_TIER2_MID must restore parity ----
        srv_n, notier = run_phase("notier2", args, args.port_base + 2, [], {"XE_NO_TIER2_MID": "1"}, logdir)
        srv_n.stop()
        ndiv = [r["label"] for r in notier if r["text"] != base_by[r["label"]]]
        g2_ok = not ndiv
        if not g2_ok:
            failures.append(f"G2 plan reference: XE_NO_TIER2_MID=1 still differs from the baseline on "
                            f"{ndiv}; the divergence is not attributable to the Tier-2 plan")
        print(f"[G2 plan reference] {'PASS' if g2_ok else 'FAIL'} (XE_NO_TIER2_MID diverged: {ndiv or 'none'})")

        for r in cached:
            if r["text"] != base_by[r["label"]]:
                notes.append(f"  {r['label']} cache   : {r['text']!r}")
                notes.append(f"  {r['label']} baseline: {base_by[r['label']]!r}")

    finally:
        print(f"\nserver logs kept in: {logdir}")

    print()
    for n in notes:
        print(n)
    if failures:
        print("\nFAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("ALL TIER-2 SPLIT PARITY CHECKS PASSED")


if __name__ == "__main__":
    main()