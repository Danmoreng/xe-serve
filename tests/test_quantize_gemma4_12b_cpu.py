#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""CPU-only, offline checks for tools/quantize_gemma4_12b_xebit4.py (no GPU, no network, no model files).

  python3 tests/test_quantize_gemma4_12b_cpu.py

Needs torch, safetensors and numpy. Builds a tiny synthetic checkpoint and runs the tool on it:
  1. Hadamard signs match numpy's independent MT19937 (the generator xe-serve uses in C++).
  2. Command line: --src and --dst are required, bad sources fail without creating --dst.
  3. Single-file and sharded sources give byte-identical output.
  4. An independent numpy unpack of q_pack / u_pack / d_row recovers the source weights.

What this does not prove: XPU or CUDA numerics, loading in xe-serve, or any quality number.
"""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

REPO = Path(__file__).resolve().parent.parent
TOOL = REPO / "tools" / "quantize_gemma4_12b_xebit4.py"
sys.path.insert(0, str(TOOL.parent))
import quantize_gemma4_12b_xebit4 as tool  # noqa: E402

failures = 0


def check(name, ok, detail=""):
    global failures
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{(' ' + detail) if detail and not ok else ''}")
    failures += 0 if ok else 1


def run(*args):
    return subprocess.run([sys.executable, str(TOOL), *map(str, args)], capture_output=True, text=True)


def numpy_signs(k):
    raw = np.random.RandomState(tool.HAD_SEED * 100003 + k).randint(0, 2**32, size=k, dtype=np.uint32)
    return np.where(raw & 1, 1, -1).astype(np.int8)


def unpack(q_pack, u_pack, d_row):
    words = q_pack.numpy().view(np.uint32).T
    n = words.shape[0]
    by = np.stack([(words >> s) & 0xFF for s in (0, 8, 16, 24)], axis=-1)
    q = np.concatenate([by & 0xF, by >> 4], axis=-1).astype(np.int32).reshape(n, -1) - 8
    uw = u_pack.numpy().view(np.uint16).T
    u = np.stack([(uw >> s) & 0xF for s in (0, 4, 8, 12)], axis=-1).astype(np.int32).reshape(n, -1) + 1
    return q * np.repeat(u, tool.GROUP_SIZE, axis=1) * d_row.numpy()[:, None]


def rotate(w, signs):
    h = np.ones((1, 1), dtype=np.float32)
    while h.shape[0] < tool.HAD_BLOCK:
        h = np.block([[h, h], [h, -h]])
    h /= np.sqrt(tool.HAD_BLOCK, dtype=np.float32)
    return ((w * signs).reshape(-1, tool.HAD_BLOCK) @ h).reshape(w.shape)


def read_output(d):
    index = json.loads((d / "model.safetensors.index.json").read_text())
    tensors = {}
    for shard in sorted(set(index["weight_map"].values())):
        tensors.update(load_file(str(d / shard)))
    return tensors


def main():
    for k in (128, 3840, 4096):
        check(f"signs_for_k({k}) matches numpy MT19937", np.array_equal(tool.signs_for_k(k).numpy(), numpy_signs(k)))

    helptext = run("--help")
    check("--help exits 0 and lists --device auto",
          helptext.returncode == 0 and "--src" in helptext.stdout and "auto" in helptext.stdout)
    check("--src and --dst are required", run().returncode == 2)

    torch.manual_seed(0)
    p = "model.language_model.layers.0."
    weights = {p + n: torch.randn(8, 256).to(torch.bfloat16) for n in (s[1:] for s in tool.QUANT_SUFFIXES)}
    weights[p + "input_layernorm.weight"] = torch.randn(256)  # F32 in, BF16 out
    weights["model.vision.proj.weight"] = torch.randn(4, 4)  # outside the language model: dropped

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        single, sharded = tmp / "single", tmp / "sharded"
        single.mkdir()
        sharded.mkdir()
        save_file(weights, str(single / "model.safetensors"))
        names = sorted(weights)
        # Interleave names across two shards so name order and shard order differ.
        weight_map = {}
        for i, part in enumerate((names[0::2], names[1::2]), 1):
            fn = f"model-{i:05d}-of-00002.safetensors"
            save_file({n: weights[n] for n in part}, str(sharded / fn))
            weight_map.update(dict.fromkeys(part, fn))
        (sharded / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

        out = {}
        for src in (single, sharded):
            r = run("--src", src, "--dst", tmp / f"out-{src.name}", "--device", "cpu", "--threads", "2")
            check(f"{src.name} source converts", r.returncode == 0, r.stderr)
            if r.returncode == 0:
                out[src.name] = read_output(tmp / f"out-{src.name}")

        if len(out) == 2:
            a, b = out["single"], out["sharded"]
            same = a.keys() == b.keys() and all(
                a[n].dtype == b[n].dtype and a[n].shape == b[n].shape
                and torch.equal(a[n].reshape(-1).view(torch.uint8), b[n].reshape(-1).view(torch.uint8)) for n in a)
            check("single-file and sharded outputs are byte-identical", same)
            check("only language_model tensors are written", not any("vision" in n for n in a))
            check("passthrough tensor is BF16", a[p + "input_layernorm.weight"].dtype == torch.bfloat16)
            stem = p + "self_attn.q_proj"
            q_pack, u_pack, d_row = a[stem + ".q_pack"], a[stem + ".u_pack"], a[stem + ".d_row"]
            check("packed dtypes and shapes",
                  (q_pack.dtype, tuple(q_pack.shape), u_pack.dtype, tuple(u_pack.shape), d_row.dtype)
                  == (torch.int32, (32, 8), torch.int16, (4, 8), torch.float32))
            ref = rotate(weights[stem + ".weight"].float().numpy(), numpy_signs(256))
            err = np.linalg.norm(unpack(q_pack, u_pack, d_row) - ref) / np.linalg.norm(ref)
            check("independent unpack recovers the rotated weights (relative error < 0.12)", err < 0.12, f"{err:.4f}")
            qcfg = json.loads((tmp / "out-single" / "quantization_config.json").read_text())
            check("quantization_config records the sign hash",
                  qcfg["quant_method"] == "hf_int4_g16"
                  and qcfg["sign_sha256_by_k"] == {"256": hashlib.sha256(numpy_signs(256).tobytes()).hexdigest()})

        (sharded / "model-00002-of-00002.safetensors").unlink()
        r = run("--src", sharded, "--dst", tmp / "never", "--device", "cpu")
        check("missing shard fails before writing", r.returncode != 0 and "missing shard" in r.stderr
              and not (tmp / "never").exists(), r.stderr)
        r = run("--src", tmp / "nothing", "--dst", tmp / "never", "--device", "cpu")
        check("empty source fails", r.returncode != 0 and "neither" in r.stderr, r.stderr)
        r = run("--src", single, "--dst", single, "--device", "cpu")
        check("--dst equal to --src is refused", r.returncode != 0 and "must differ" in r.stderr, r.stderr)

    print("FAILED" if failures else "ALL PASS")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
