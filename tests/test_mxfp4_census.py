#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""CPU-only tests for `tools/xe_census.py --mxfp4-census` (MXFP4 -> exact INT8 exponent-span law).

  python3 tests/test_mxfp4_census.py

Needs numpy. Builds synthetic MXFP4 checkpoints (U8 *_blocks [.., nb, 16] + U8 *_scales [.., nb]) and checks:
  1. Span 0 and span 3 groups pass; the int8 reconstruction q * 2^exp equals an independent float64 decode exactly,
     and span 3 reaches |q| = 96 (the bound is tight).
  2. Span 4 is refused: mxfp4_to_int8 raises, the CLI exits 2 with verdict "mixed" and lists the worst group.
  3. All-zero blocks do not count toward the span.
  4. Fail closed: E8M0 code 255 (NaN), K over the int32 DPAS bound, a *_blocks without *_scales, and a checkpoint
     that does not declare quant_method "mxfp4" are hard errors, never inferred or clamped.
"""
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
TOOL = REPO / "tools" / "xe_census.py"
sys.path.insert(0, str(TOOL.parent))
import xe_census as xc  # noqa: E402

failures = 0


def check(name, ok, detail=""):
    global failures
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{(' ' + str(detail)) if detail and not ok else ''}")
    failures += 0 if ok else 1


def decode_f64(blocks, scales):
    """Independent oracle: OCP E2M1 = sign * 2^(e - 1) * (1 + m / 2) (e > 0) or sign * m / 2 (e == 0)."""
    lo, hi = blocks & 0xF, blocks >> 4
    codes = np.stack([lo, hi], axis=-1).reshape(*blocks.shape[:-1], 32).astype(np.int64)
    sign = np.where(codes & 8, -1.0, 1.0)
    e, m = (codes >> 1) & 3, codes & 1
    mag = np.where(e == 0, m * 0.5, 2.0 ** (e - 1) * (1 + m * 0.5))
    return (sign * mag * 2.0 ** (scales.astype(np.float64) - 127)[..., None]).reshape(*blocks.shape[:-2], -1)


def make(rows, k, spans, rng, base=120, zero_blocks=()):
    """Blocks/scales where group g (of 128) of every row has exponent span spans[g % len(spans)]."""
    nb = k // 32
    codes = rng.integers(0, 16, size=(rows, nb, 32), dtype=np.uint8)
    codes[:, :, 0] = 7  # every block has a nonzero (|m| = 6) value
    scales = np.full((rows, nb), base, dtype=np.uint8)
    for g in range(nb // 4):
        sp = spans[g % len(spans)]
        scales[:, 4 * g] = base
        scales[:, 4 * g + 1] = base + sp  # the largest exponent holds |m| = 6: |q| reaches 12 * 2^span
    for (r, b) in zero_blocks:
        codes[r, b, :] = rng.choice([0, 8], size=32)  # +0 / -0 only
        scales[r, b] = 250
    blocks = (codes[..., 0::2] | (codes[..., 1::2] << 4)).astype(np.uint8)
    return blocks, scales


def write_ckpt(d: Path, tensors: dict, declare=True):
    d.mkdir(parents=True)
    header, blobs, off = {}, [], 0
    for name, arr in tensors.items():
        arr = np.ascontiguousarray(arr, dtype=np.uint8)
        header[name] = {"dtype": "U8", "shape": list(arr.shape), "data_offsets": [off, off + arr.nbytes]}
        blobs.append(arr.tobytes())
        off += arr.nbytes
    h = json.dumps(header).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    (d / "model.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))
    qc = {"quant_method": "mxfp4"} if declare else {"quant_method": "hf_int4_g16"}
    (d / "config.json").write_text(json.dumps({"model_type": "toy", "quantization_config": qc}))


def cli(d: Path, *extra):
    r = subprocess.run([sys.executable, str(TOOL), str(d), "--mxfp4-census", "--json", *extra], capture_output=True, text=True)
    out = json.loads(r.stdout) if r.stdout.strip().startswith("{") else None
    return r.returncode, out, r.stderr


def test_exact(rng):
    for spans, name in (([0], "span 0"), ([3], "span 3"), ([0, 1, 2, 3], "spans 0..3")):
        blocks, scales = make(6, 512, spans, rng)
        q, ex = xc.mxfp4_to_int8(blocks, scales, 128)
        rec = q.astype(np.float64) * 2.0 ** np.repeat(ex, 128, axis=-1)
        ref = decode_f64(blocks, scales)
        check(f"{name}: q * 2^exp == independent float64 decode, bit for bit", np.array_equal(rec, ref))
        check(f"{name}: FP32 reference dequant == float64 decode", np.array_equal(xc.mxfp4_dequant_fp32(blocks, scales), ref))
        check(f"{name}: |q| <= 12 * 2^span", int(np.abs(q.astype(np.int32)).max()) == 12 * 2 ** max(spans))
    blocks, scales = make(2, 256, [3], rng, zero_blocks=[(0, 2), (1, 5)])
    span, _ = xc.mxfp4_group_spans(blocks, scales, 128)
    q, ex = xc.mxfp4_to_int8(blocks, scales, 128)
    check("all-zero blocks (scale 250) do not count toward the span",
          int(span.max()) == 3 and np.array_equal(q.astype(np.float64) * 2.0 ** np.repeat(ex, 128, axis=-1),
                                                   decode_f64(blocks, scales)))


def test_span4(rng):
    blocks, scales = make(3, 256, [4], rng)
    try:
        xc.mxfp4_to_int8(blocks, scales, 128)
        raised = ""
    except ValueError as e:
        raised = str(e)
    check("span 4: mxfp4_to_int8 refuses (no clamp, no fallback)", "span 4 > 3" in raised, raised)
    check("span 4 would need |q| = 192 > 127", 12 * 2 ** 4 > 127 >= 12 * 2 ** 3)


def test_cli(tmp: Path, rng):
    ok = tmp / "ok"
    b0, s0 = make(4, 512, [0, 3], rng)
    b1, s1 = make(8, 256, [2], rng)
    write_ckpt(ok, {"model.layers.0.mlp.experts.gate_up_proj_blocks": b0,
                    "model.layers.0.mlp.experts.gate_up_proj_scales": s0,
                    "model.layers.0.mlp.experts.down_proj_blocks": b1, "model.layers.0.mlp.experts.down_proj_scales": s1})
    rc, out, err = cli(ok)
    check("CLI: span <= 3 everywhere -> exit 0, verdict exact", rc == 0 and out and out["verdict"] == "exact", err)
    if out:
        t = {x["name"]: x for x in out["tensors"]}
        check("CLI: per-tensor max_span, histogram, and exact rows verified",
              t["model.layers.0.mlp.experts.gate_up_proj"]["max_span"] == 3
              and t["model.layers.0.mlp.experts.gate_up_proj"]["span_hist"] == {"0": 8, "3": 8}
              and all(x["exact_rows_verified"] for x in out["tensors"]) and len(out["sha256"]) == 64)

    bad = tmp / "span4"
    b4, s4 = make(2, 256, [1, 4], rng)
    write_ckpt(bad, {"w_blocks": b4, "w_scales": s4})
    rc, out, err = cli(bad)
    check("CLI: span 4 -> exit 2, verdict mixed, worst group listed",
          rc == 2 and out and out["verdict"] == "mixed" and out["violations"] == 2
          and out["worst_groups"][0]["span"] == 4 and "[REFUSE]" in err, (rc, err[-200:]))

    def hard_error(name, d, needle):
        rc, _, err = cli(d)
        check(f"CLI hard error: {name}", rc not in (0, 2) and needle in err, (rc, err[-300:]))

    nan = tmp / "nan"
    bn, sn = make(1, 128, [0], rng)
    sn[0, 1] = 255
    write_ckpt(nan, {"w_blocks": bn, "w_scales": sn})
    hard_error("E8M0 NaN scale code", nan, "NaN")
    undeclared = tmp / "undeclared"
    write_ckpt(undeclared, {"w_blocks": bn, "w_scales": s0[:1, :4]}, declare=False)
    hard_error("checkpoint does not declare mxfp4", undeclared, "does not declare")
    orphan = tmp / "orphan"
    write_ckpt(orphan, {"w_blocks": bn})
    hard_error("*_blocks without *_scales", orphan, "has no w_scales")
    big = tmp / "bigk"
    nb = xc.MXFP4_K_MAX // 32 + 1
    write_ckpt(big, {"w_blocks": np.zeros((1, nb, 16), np.uint8), "w_scales": np.full((1, nb), 127, np.uint8)})
    hard_error(f"K > {xc.MXFP4_K_MAX} (int32 accumulation bound)", big, "accumulation bound")
    check("K bound: K_MAX * 96 * 127 < 2^31 <= (K_MAX + 32) * 96 * 127",
          xc.MXFP4_K_MAX * 96 * 127 < 2**31 <= (xc.MXFP4_K_MAX + 32) * 96 * 127)


def main():
    rng = np.random.default_rng(1234)
    test_exact(rng)
    test_span4(rng)
    with tempfile.TemporaryDirectory() as t:
        test_cli(Path(t), rng)
    print("ALL PASS" if failures == 0 else f"{failures} FAILURE(S)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
