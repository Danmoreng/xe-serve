#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""NemotronH prompt (prefill) logit-parity gate against the CPU reference.

    python3 tests/test_nemotron_h_logit_gate.py --model <dir> --refs <dir> [--bin build/xe-serve] [--kernels kernels/build]
                                                [--device 0] [--logits-dir <dir>]
    python3 tests/test_nemotron_h_logit_gate.py --write-prompts <dir>

Prompts, reference hashes and thresholds live in tests/data/nemotron_h_logit_gate.json. For each prompt the
engine's last-row FP32 logits (--dump-logits) are compared with ref_<name>.f32 from tests/nemotron_h_ref_generate.cpp.
The gate passes only if (1) the mean over prompts of mean|gpu - ref| is within mean_of_means_max, (2) the largest
max|gpu - ref| over prompts is within worst_max_abs_max, and (3) the engine's first-choice token equals the
reference's on every prompt. A single prompt is not a gate: order-only FP32 changes move one prompt's mean by 2x.
--logits-dir scores existing <name>.f32 dumps instead of running the engine.
Fails closed on a missing or mismatched reference, model, or logit row.
"""
import argparse
import array
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "tests" / "data" / "nemotron_h_logit_gate.json"


def load_manifest(path=MANIFEST):
    return json.loads(Path(path).read_text())


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_f32(path):
    a = array.array("f")
    a.frombytes(Path(path).read_bytes())
    if sys.byteorder != "little":
        a.byteswap()
    return a


def score(gpu, ref):
    """(mean |d|, max |d|, argmax gpu, argmax ref) of one logit row."""
    if len(gpu) != len(ref) or not ref:
        raise ValueError(f"logit rows differ in length: {len(gpu)} vs {len(ref)}")
    total, worst = 0.0, 0.0
    for g, r in zip(gpu, ref):
        d = abs(g - r)
        total += d
        if d > worst:
            worst = d
    return total / len(ref), worst, max(range(len(gpu)), key=gpu.__getitem__), max(range(len(ref)), key=ref.__getitem__)


def decide(rows, th):
    """rows: [(name, mean, max, argmax_gpu, argmax_ref)]. Returns (ok, [failure reasons])."""
    why = []
    mom = sum(r[1] for r in rows) / len(rows)
    worst = max(r[2] for r in rows)
    if mom > th["mean_of_means_max"]:
        why.append(f"mean of means {mom:.4f} > {th['mean_of_means_max']}")
    if worst > th["worst_max_abs_max"]:
        why.append(f"worst max {worst:.4f} > {th['worst_max_abs_max']}")
    if th["argmax_must_match"]:
        why += [f"{r[0]}: first token {r[3]} != reference {r[4]}" for r in rows if r[3] != r[4]]
    return not why, why


def table(rows):
    out = [f"{'prompt':8} {'mean|d|':>8} {'max|d|':>8} {'tok':>7} {'ref tok':>7}"]
    out += [f"{n:8} {m:8.4f} {x:8.4f} {g:7d} {r:7d}" for n, m, x, g, r in rows]
    out.append(f"{'all':8} {sum(r[1] for r in rows) / len(rows):8.4f} {max(r[2] for r in rows):8.4f}  (mean of means, worst max)")
    return "\n".join(out)


def run_engine(args, ids, dump):
    with tempfile.NamedTemporaryFile("w", suffix=".csv") as tf:
        tf.write(",".join(map(str, ids)))
        tf.flush()
        cmd = [args.bin, "--model", args.model, "--kernels", args.kernels, "--device", str(args.device),
               "--max-seq", "4096", "--no-update-check", "--prompt-file", tf.name, "--greedy", "--max-tokens", "1",
               "--dump-logits", str(dump)]
        p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"xe-serve failed (rc={p.returncode}): {p.stderr.strip()[-2000:]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--refs", help="directory holding ref_<name>.f32")
    ap.add_argument("--bin", default=str(ROOT / "build" / "xe-serve"))
    ap.add_argument("--kernels", default=str(ROOT / "kernels" / "build"))
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--logits-dir", help="score existing <name>.f32 dumps instead of running the engine")
    ap.add_argument("--write-prompts", help="write <name>.csv prompt id files (reference generator input) and exit")
    args = ap.parse_args()
    man = load_manifest()

    if args.write_prompts:
        d = Path(args.write_prompts)
        d.mkdir(parents=True, exist_ok=True)
        for p in man["prompts"]:
            (d / f"{p['name']}.csv").write_text(",".join(map(str, p["ids"])) + "\n")
        print(f"wrote {len(man['prompts'])} prompt files to {d}")
        return 0
    if not args.refs or not (args.model or args.logits_dir):
        ap.error("--refs and one of --model / --logits-dir are required")
    if args.model:
        mdir = Path(args.model)
        for key, f in (("config_sha256", "config.json"), ("index_sha256", "model.safetensors.index.json")):
            if sha256(mdir / f) != man["model"][key]:
                print(f"FAIL: {mdir / f} is not the checkpoint the references were made from ({man['model']['checkpoint']})")
                return 1

    rows = []
    with tempfile.TemporaryDirectory() as td:
        for p in man["prompts"]:
            ref_path = Path(args.refs) / f"ref_{p['name']}.f32"
            if not ref_path.is_file() or sha256(ref_path) != p["ref_sha256"]:
                print(f"FAIL: {ref_path} missing or not the reference in the manifest; regenerate with: "
                      f"{man['reference']['generate']}")
                return 1
            if args.logits_dir:
                dump = Path(args.logits_dir) / f"{p['name']}.f32"
            else:
                dump = Path(td) / f"{p['name']}.f32"
                run_engine(args, p["ids"], dump)
            rows.append((p["name"], *score(read_f32(dump), read_f32(ref_path))))
    print(table(rows))
    ok, why = decide(rows, man["thresholds"])
    th = man["thresholds"]
    print(f"gate: mean of means <= {th['mean_of_means_max']}, worst max <= {th['worst_max_abs_max']}, first token matches")
    print("PASS" if ok else "FAIL: " + "; ".join(why))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
