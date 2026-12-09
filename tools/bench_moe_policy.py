#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Cold-boot, interleaved Qwen4 MoE cache-policy benchmark.

Runs each prompt/policy/repeat in a fresh xe-serve process, optionally under a
host-wide GPU lock, and writes one JSON object per run plus raw stdout/stderr.
The control arm is explicit `--moe-cache-policy global` (the v0.12.0 LRU
default), not an implicit default.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import subprocess
import time
from pathlib import Path

DECODE_RE = re.compile(r"\[decode\] (\d+) tokens \((\d+) steps\) in ([0-9.]+) ms -> ([0-9.]+) tok/s")
MOE_RE = re.compile(
    r"\[moe-cache\].*?\| H2D ([0-9.]+) GiB \(decode ([0-9.]+), prefill ([0-9.]+)\)")
PREFILL_RE = re.compile(r"\[prefill\] (\d+) tokens")
TOKENS_RE = re.compile(r"^\[tokens\]((?:\s+-?\d+)+)\s*$", re.MULTILINE)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_run(stdout: str, stderr: str) -> dict:
    text = stdout + "\n" + stderr
    dec = DECODE_RE.search(text)
    moe = MOE_RE.search(text)
    pre = PREFILL_RE.search(text)
    toks = TOKENS_RE.search(stdout)
    if not dec or not moe or not pre or not toks:
        missing = []
        if not dec: missing.append("decode")
        if not moe: missing.append("moe-cache")
        if not pre: missing.append("prefill")
        if not toks: missing.append("tokens")
        raise ValueError("missing parse fields: " + ",".join(missing))
    return {
        "decode_tokens": int(dec.group(1)),
        "decode_steps": int(dec.group(2)),
        "decode_ms": float(dec.group(3)),
        "tok_s": float(dec.group(4)),
        "h2d_total_gib": float(moe.group(1)),
        "h2d_decode_gib": float(moe.group(2)),
        "h2d_prefill_gib": float(moe.group(3)),
        "prefill_tokens": int(pre.group(1)),
        "tokens": [int(x) for x in toks.group(1).split()],
    }


def ndiff(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    return sum(x != y for x, y in zip(a[:n], b[:n])) + abs(len(a) - len(b))


def median_range(vals: list[float]) -> dict:
    return {"median": statistics.median(vals), "min": min(vals), "max": max(vals)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xe-serve", required=True, type=Path)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--kernels", required=True, type=Path)
    ap.add_argument("--prompt-dir", type=Path, default=Path("tests/fixtures/moe_policy_prompts"))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--slots", type=int, default=160)
    ap.add_argument("--max-seq", type=int, default=8192)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--lock", type=Path, default=None)
    ap.add_argument("--timeout-s", type=int, default=540)
    ap.add_argument("--prompts", nargs="+", choices=["code", "prose", "copy_edit"], default=["code", "prose", "copy_edit"])
    args = ap.parse_args()

    xe = args.xe_serve.resolve()
    out_jsonl = args.out
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    raw_dir = out_jsonl.parent / (out_jsonl.stem + "-raw")
    raw_dir.mkdir(parents=True, exist_ok=True)

    fixtures = {}
    for kind in args.prompts:
        p = args.prompt_dir / f"{kind}.txt"
        fixtures[kind] = {"path": p, "sha256": sha256(p), "text": p.read_text()}

    done = set()
    rows = []
    if out_jsonl.exists():
        for line in out_jsonl.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            rows.append(row)
            if row.get("status") == "ok":
                done.add((row["prompt"], row["policy"], int(row["repeat"])))

    policies = ["global", "rrip"]
    for kind in args.prompts:
        for rep in range(args.repeats):
            # Strict A/B interleave within every repeat. Each launch is a fresh cold boot.
            order = policies
            for policy in order:
                key = (kind, policy, rep)
                if key in done:
                    print(f"skip existing {key}", flush=True)
                    continue
                cmd = [
                    str(xe), "--model", str(args.model), "--kernels", str(args.kernels),
                    "--device", str(args.device), "--prompt", fixtures[kind]["text"],
                    "--max-tokens", str(args.max_tokens), "--max-seq", str(args.max_seq),
                    "--kv-quant", "int8", "--no-vision", "--no-mtp", "--greedy", "--print-tokens",
                    "--no-update-check", "--moe-cache-slots", str(args.slots), "--moe-cache-policy", policy,
                ]
                cmd = ["timeout", str(args.timeout_s)] + cmd
                if args.lock:
                    cmd = ["flock", str(args.lock)] + cmd
                print(f"run {kind} rep{rep} {policy}", flush=True)
                t0 = time.time()
                proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                wall = time.time() - t0
                stem = f"{kind}-r{rep}-{policy}"
                (raw_dir / f"{stem}.stdout.log").write_text(proc.stdout)
                (raw_dir / f"{stem}.stderr.log").write_text(proc.stderr)
                row = {
                    "prompt": kind,
                    "prompt_sha256": fixtures[kind]["sha256"],
                    "policy": policy,
                    "repeat": rep,
                    "status": "ok" if proc.returncode == 0 else "error",
                    "returncode": proc.returncode,
                    "wall_s": round(wall, 3),
                    "cmd_redacted": "xe-serve --model <model> --kernels <kernels> --device %d --prompt <fixture> "
                                    "--max-tokens %d --max-seq %d --kv-quant int8 --no-vision --no-mtp --greedy "
                                    "--print-tokens --no-update-check --moe-cache-slots %d --moe-cache-policy %s" %
                                    (args.device, args.max_tokens, args.max_seq, args.slots, policy),
                }
                if proc.returncode == 0:
                    try:
                        row.update(parse_run(proc.stdout, proc.stderr))
                    except Exception as exc:
                        row["status"] = "parse_error"
                        row["error"] = str(exc)
                else:
                    row["error"] = (proc.stderr + proc.stdout)[-2000:]
                rows.append(row)
                with out_jsonl.open("a") as f:
                    f.write(json.dumps(row, sort_keys=True) + "\n")
                print(f"  {row['status']} wall={wall:.1f}s tok/s={row.get('tok_s')} h2d={row.get('h2d_decode_gib')}", flush=True)

    # Compare exact greedy ids for every successful row against the first successful global row for that prompt.
    ok = [r for r in rows if r.get("status") == "ok"]
    for kind in args.prompts:
        refs = [r for r in ok if r["prompt"] == kind and r["policy"] == "global"]
        if not refs:
            continue
        ref_tokens = refs[0]["tokens"]
        for r in [x for x in ok if x["prompt"] == kind]:
            r["ndiff_vs_global_r0"] = ndiff(r["tokens"], ref_tokens)

    # Rewrite once with ndiff fields included.
    out_jsonl.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))

    summary = {"prompts": {}, "fixture_sha256": {k: v["sha256"] for k, v in fixtures.items()}}
    for kind in args.prompts:
        ps = {}
        for policy in policies:
            rr = [r for r in ok if r["prompt"] == kind and r["policy"] == policy]
            if not rr:
                continue
            ps[policy] = {
                "n": len(rr),
                "prefill_tokens": sorted({r["prefill_tokens"] for r in rr}),
                "tok_s": median_range([r["tok_s"] for r in rr]),
                "h2d_decode_gib": median_range([r["h2d_decode_gib"] for r in rr]),
                "decode_tokens": sorted({r["decode_tokens"] for r in rr}),
                "ndiff_vs_global_r0": sorted({r.get("ndiff_vs_global_r0", -1) for r in rr}),
            }
        summary["prompts"][kind] = ps
    summary_path = out_jsonl.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"wrote {out_jsonl} and {summary_path}")
    return 0 if all(r.get("status") == "ok" and r.get("ndiff_vs_global_r0", 0) == 0 for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
