#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Fail-closed Looped-Qwen4 multi-slot concurrency parity gate.

Runs one server per loop adapter with XE_Q4_BATCH_STATS=1, establishes serial greedy
references, then compares exact completion text and per-token logprob token sequences
under staggered C=2 and C=4 continuous batching. All paths are explicit CLI arguments
so this public test carries no host-private defaults.
"""
import argparse
import difflib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


PROMPTS = [
    ("short", "Hi."),
    ("medium", "Write a concise note about why deterministic inference matters when a small team operates local models in production."),
    ("coding", "Write Python code for a function median_unique(values) that returns the median of the distinct values. Keep the answer compact."),
    ("reasoning", "A train leaves at 08:40 traveling 72 km/h. Another leaves the same station at 09:10 traveling 96 km/h. Explain when the second train catches the first."),
]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def read_histogram(path, start, end=None):
    if end is None:
        end = os.path.getsize(path)
    with open(path, "rb") as f:
        f.seek(start)
        text = f.read(max(0, end - start)).decode("utf-8", "replace")
    hist = {}
    for m in re.finditer(r"multi_slot_step M=(\d+)", text):
        hist[int(m.group(1))] = hist.get(int(m.group(1)), 0) + 1
    return hist


class Server:
    def __init__(self, args, adapter, tag):
        self.port = free_port()
        self.tmp = tempfile.TemporaryDirectory(prefix=f"xe-loop-{tag}-")
        self.log_path = os.path.join(self.tmp.name, "server.log")
        self.logf = open(self.log_path, "wb", buffering=0)
        cmd = [
            str(args.bin), "--serve", "--host", "127.0.0.1", "--port", str(self.port),
            "--device", str(args.device), "--no-vision", "--no-mtp", "--no-update-check",
            "--no-prefix-cache", "--max-seq", str(args.max_seq),
            "--model", str(args.model), "--ngram-table", str(args.ngram),
            "--kernels", str(args.kernels), "--loop", str(adapter), "--max-concurrent", "4",
        ]
        env = os.environ.copy()
        env["XE_Q4_BATCH_STATS"] = "1"
        self.proc = subprocess.Popen(cmd, stdout=self.logf, stderr=subprocess.STDOUT, env=env)
        self.cmd = cmd

    def wait_ready(self, timeout=240):
        deadline = time.time() + timeout
        url = f"http://127.0.0.1:{self.port}/v1/models"
        while time.time() < deadline:
            if self.proc.poll() is not None:
                tail = Path(self.log_path).read_text(errors="replace")[-5000:]
                raise RuntimeError(f"server exited rc={self.proc.returncode}\n{tail}")
            try:
                with urllib.request.urlopen(url, timeout=2) as r:
                    data = json.load(r)
                return data["data"][0]["id"]
            except Exception:
                time.sleep(1.0)
        raise TimeoutError("server did not become ready")

    def log_offset(self):
        return os.path.getsize(self.log_path)

    def histogram_since(self, off):
        return read_histogram(self.log_path, off)

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        self.logf.close()
        self.tmp.cleanup()


def request_completion(port, model_id, prompt, max_tokens, timeout=180):
    payload = {
        "model": model_id,
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
        "logprobs": 0,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.load(r)
    elapsed = time.monotonic() - t0
    choice = out["choices"][0]
    lp = choice.get("logprobs") or {}
    tokens = tuple(lp.get("token_ids") or [])
    if not tokens or not all(isinstance(t, int) for t in tokens):
        raise RuntimeError("completion response did not carry exact generated token IDs")
    return {
        "text": choice.get("text", ""),
        "tokens": tokens,
        "completion_tokens": int(out["usage"]["completion_tokens"]),
        "elapsed": elapsed,
    }


def first_diff(a, b):
    if a == b:
        return -1
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def compare_results(tag, cname, refs, results):
    ndiff = 0
    rows = []
    for label, got in results:
        ref = refs[label]
        text_eq = got["text"] == ref["text"]
        tok_eq = got["tokens"] == ref["tokens"]
        ok = text_eq and tok_eq
        if not ok:
            ndiff += 1
        rows.append((label, ok, text_eq, tok_eq, first_diff(got["tokens"], ref["tokens"]), len(got["tokens"])))
        print(f"[parity {tag} {cname}] {label:9s} exact={int(ok)} text={int(text_eq)} tokens={int(tok_eq)} first_token_diff={rows[-1][4]} ntok={len(got['tokens'])}")
        if not ok:
            print("  ref text:", repr(ref["text"][:240]))
            print("  got text:", repr(got["text"][:240]))
            print("  token diff:", list(difflib.ndiff(ref["tokens"][:16], got["tokens"][:16])))
    return ndiff, rows


def run_staggered(port, model_id, jobs, concurrency, stagger_s):
    def one(item):
        idx, (label, prompt) = item
        time.sleep(idx * stagger_s)
        return label, request_completion(port, model_id, prompt, 64)
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        results = list(ex.map(one, enumerate(jobs)))
    wall = time.monotonic() - t0
    completion_tokens = sum(r["completion_tokens"] for _, r in results)
    return results, wall, completion_tokens


def run_adapter(args, adapter, expected_t):
    tag = f"T{expected_t}"
    server = Server(args, adapter, tag.lower())
    try:
        model_id = server.wait_ready()
        print(f"[server {tag}] ready port={server.port} model={model_id}")

        off1 = server.log_offset()
        t0 = time.monotonic()
        refs = {}
        serial_tokens = 0
        for label, prompt in PROMPTS:
            refs[label] = request_completion(server.port, model_id, prompt, 64)
            serial_tokens += refs[label]["completion_tokens"]
        c1_wall = time.monotonic() - t0
        c1_tps = serial_tokens / c1_wall
        hist1 = server.histogram_since(off1)
        print(f"[speed {tag} C=1] aggregate={c1_tps:.2f} tok/s wall={c1_wall:.2f}s tokens={serial_tokens} batch_hist={hist1}")

        off2 = server.log_offset()
        jobs2 = list(PROMPTS)
        results2, c2_wall, c2_tokens = run_staggered(server.port, model_id, jobs2, 2, 0.075)
        hist2 = server.histogram_since(off2)
        ndiff2, _ = compare_results(tag, "C=2", refs, results2)
        c2_tps = c2_tokens / c2_wall
        print(f"[speed {tag} C=2] aggregate={c2_tps:.2f} tok/s wall={c2_wall:.2f}s tokens={c2_tokens} batch_hist={hist2}")

        # Two waves of the same four deterministic prompts: the second wave cannot start
        # until an earlier request releases a slot, so reset/reuse and mixed step offsets
        # are exercised while every response still has a direct serial reference.
        off4 = server.log_offset()
        jobs4 = list(PROMPTS) + [(label + "#2", prompt) for label, prompt in PROMPTS]
        refs4 = dict(refs)
        for label, prompt in PROMPTS:
            refs4[label + "#2"] = refs[label]
        results4, c4_wall, c4_tokens = run_staggered(server.port, model_id, jobs4, 4, 0.055)
        hist4 = server.histogram_since(off4)
        ndiff4, _ = compare_results(tag, "C=4", refs4, results4)
        c4_tps = c4_tokens / c4_wall
        print(f"[speed {tag} C=4] aggregate={c4_tps:.2f} tok/s wall={c4_wall:.2f}s tokens={c4_tokens} batch_hist={hist4}")

        if max(hist2 or {0: 0}) < 2:
            raise AssertionError(f"{tag} C=2 never executed a real batched step M>=2: {hist2}")
        if max(hist4 or {0: 0}) < 3:
            raise AssertionError(f"{tag} C=4 never executed a real batched step M>=3: {hist4}")
        if ndiff2 != 0 or ndiff4 != 0:
            raise AssertionError(f"{tag} exact parity failed: ndiff C=2 {ndiff2}, C=4 {ndiff4}")
        summary = {
            "T": expected_t, "ndiff": {"C1": 0, "C2": ndiff2, "C4": ndiff4},
            "tok_s": {"C1": c1_tps, "C2": c2_tps, "C4": c4_tps},
            "batch_hist": {"C2": hist2, "C4": hist4},
            "shape": {"device": args.device, "max_seq": args.max_seq, "max_tokens": 64, "greedy": True,
                       "prompts": len(PROMPTS), "c4_requests": len(jobs4), "prefix_cache": False,
                       "logprobs": True, "observer": "client wall clock"},
        }
        print("LOOP_CONCURRENCY_RESULT " + json.dumps(summary, sort_keys=True))
        return summary
    finally:
        server.stop()


def main():
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ngram", required=True)
    ap.add_argument("--kernels", default=str(root / "kernels"))
    ap.add_argument("--bin", default=str(root / "build" / "xe-serve"))
    ap.add_argument("--loop-t2", required=True)
    ap.add_argument("--loop-t3", required=True)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--max-seq", type=int, default=8192)
    args = ap.parse_args()

    summaries = []
    summaries.append(run_adapter(args, args.loop_t2, 2))
    summaries.append(run_adapter(args, args.loop_t3, 3))
    print("ALL LOOP CONCURRENCY PARITY GATES PASSED")


if __name__ == "__main__":
    main()
