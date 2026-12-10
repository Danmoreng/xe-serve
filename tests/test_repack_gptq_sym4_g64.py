#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""GPU-free test of tools/repack_gptq_sym4_g64.py on a tiny synthetic NemotronH GPTQ checkpoint (needs numpy).

    python3 tests/test_repack_gptq_sym4_g64.py

Checks: (1) every quantized linear dequantizes to the same FP32 bytes before and after the repack, (2) the q_pack
nibble order is the XeBit4 / Xe2 DPAS order, written out by hand here, (3) a rerun and a resume after a deleted shard
give byte-identical shards, (4) every fail-closed source check rejects with its message and leaves no finished output.
What a failure means: the repacked checkpoint would decode to different weights than the GPTQ source, or a malformed
source would be repacked instead of rejected.
"""
import contextlib
import hashlib
import io
import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import repack_gptq_sym4_g64 as rp  # noqa: E402

CHECKS = FAILED = 0


def check(cond, msg):
    global CHECKS, FAILED
    CHECKS += 1
    if not cond:
        FAILED += 1
        print(f"FAIL: {msg}")


H, E, I_MOE, I_SH, V = 128, 4, 64, 128, 32
CONFIG = {"model_type": "nemotron_h", "n_routed_experts": E,
          "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 64, "sym": True,
                                  "desc_act": False, "damp_percent": 0.01, "lm_head_quantized": False,
                                  "modules_to_not_convert": ["backbone.embeddings", "lm_head"]}}


def gptq_linear(rng, K, N):
    codes = rng.integers(0, 16, size=(K, N), dtype=np.uint32)  # stored nibble = signed + 8
    words = np.zeros((K // 8, N), dtype=np.uint32)
    for j in range(8):
        words |= codes[j::8] << np.uint32(4 * j)
    scales = (rng.uniform(1e-3, 2e-2, size=(K // 64, N)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    return {"qweight": ("I32", words), "qzeros": ("I32", np.zeros((K // 64, N // 8), np.uint32)),
            "scales": ("BF16", scales), "g_idx": ("I32", (np.arange(K) // 64).astype(np.uint32))}, codes


def write_st(path, tensors):
    header, off, blobs = {}, 0, []
    for name, (dt, arr) in sorted(tensors.items()):
        b = np.ascontiguousarray(arr).tobytes()
        header[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    hb = json.dumps(header).encode()
    hb += b" " * (-len(hb) % 8)
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + b"".join(blobs))


def make_source(d, mutate=None):
    """Two layers (mamba-like linear in layer 0, MoE in layer 1) in two shards. Returns the code table per module."""
    rng = np.random.default_rng(7)
    t, codes = {}, {}

    def lin(m, K, N):
        parts, c = gptq_linear(rng, K, N)
        codes[m] = c
        for s, v in parts.items():
            t[f"{m}.{s}"] = v

    bf16 = lambda *shape: ("BF16", rng.integers(0, 1 << 16, size=shape, dtype=np.uint16))  # noqa: E731
    t["backbone.embeddings.weight"] = bf16(V, H)
    t["lm_head.weight"] = bf16(V, H)
    t["backbone.norm_f.weight"] = bf16(H)
    t["backbone.layers.0.norm.weight"] = bf16(H)
    lin("backbone.layers.0.mixer.in_proj", H, 192)
    t["backbone.layers.0.mixer.A_log"] = bf16(8)
    t["backbone.layers.1.norm.weight"] = bf16(H)
    t["backbone.layers.1.mixer.gate.e_score_correction_bias"] = ("F32", rng.standard_normal(E).astype(np.float32))
    lin("backbone.layers.1.mixer.shared_experts.down_proj", I_SH, H)
    for e in range(E):
        lin(f"backbone.layers.1.mixer.experts.{e}.up_proj", H, I_MOE)
        lin(f"backbone.layers.1.mixer.experts.{e}.down_proj", I_MOE, H)
    cfg = json.loads(json.dumps(CONFIG))
    if mutate:
        mutate(t, cfg)
    d.mkdir(parents=True)
    shards = {"a.safetensors": {}, "b.safetensors": {}}
    for k, v in t.items():
        shards["b.safetensors" if ".layers.1." in k else "a.safetensors"][k] = v
    wm = {}
    for s, ts in shards.items():
        write_st(d / s, ts)
        wm.update({k: s for k in ts})
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    (d / "config.json").write_text(json.dumps(cfg))
    (d / "tokenizer.json").write_text("{}")
    return codes


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    old = sys.argv
    sys.argv = ["repack_gptq_sym4_g64.py", *map(str, argv)]
    code = 0
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rp.main()
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
        err.write(str(e.code))
    finally:
        sys.argv = old
    return code, out.getvalue() + err.getvalue()


def shard_hashes(d):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.glob("*.safetensors"))}


def test_lossless_and_resume(tmp):
    src, out = tmp / "src", tmp / "out"
    codes = make_source(src)
    code, log = run("repack", src, out)
    check(code == 0 and "repack complete" in log, f"repack failed: {log}")
    mods = sorted(codes)
    code, log = run("verify", src, out, *mods)
    check(code == 0 and f"{len(mods)} modules bit-identical" in log, f"verify failed: {log}")

    dst = rp.Source(out)
    cfg = json.loads((out / "config.json").read_text())["quantization_config"]
    check(cfg == {"quant_method": "gptq_sym4_g64", "bits": 4, "group_size": 64, "sym": True, "zero_point": 8,
                  "scale_dtype": "bfloat16", "nibble_order": "xe2_dpas_interleaved", "experts_stacked": True,
                  "modules_to_not_convert": ["backbone.embeddings", "lm_head"]}, f"quantization_config {cfg}")
    check(not any(n.endswith((".qzeros", ".g_idx", ".qweight", ".scales")) for n in dst.tensors), "GPTQ tensors left")
    qp = dst.array("backbone.layers.1.mixer.experts.up_proj.q_pack")
    check(qp.shape == (E, H // 8, I_MOE), f"stacked expert q_pack shape {qp.shape}")
    # Hand-written XeBit4 order: byte b of word r holds K offset b (low nibble) and b + 4 (high nibble).
    c = codes["backbone.layers.1.mixer.experts.2.up_proj"]
    w = int(qp[2, 5, 9])
    for b in range(4):
        check((w >> (8 * b)) & 0xF == c[40 + b, 9] and (w >> (8 * b + 4)) & 0xF == c[44 + b, 9],
              f"nibble order byte {b}")
    check(dst.tensors["backbone.layers.1.mixer.gate.e_score_correction_bias"][2:] == ("F32", (E,)), "F32 pass-through")

    code, log = run("verify", src, out, "backbone.layers.0.mixer.out_proj")
    check(code != 0 and "is not a GPTQ linear" in log, f"verify of an unknown module: {log}")

    first = shard_hashes(out)
    code, log = run("repack", src, out)
    check(code == 0 and log.count("skipped") == len(first), f"rerun did not skip finished shards: {log}")
    (out / "model-layer-001.safetensors").unlink()
    code, log = run("repack", src, out, "--rehash")
    check(code == 0 and shard_hashes(out) == first, "resume after a deleted shard changed shard bytes")

    other = tmp / "src2"
    make_source(other, lambda t, cfg: t.update({"backbone.layers.0.norm.weight": ("BF16", np.zeros(H, np.uint16))}))
    code, log = run("repack", other, out)
    check(code != 0 and "different source checkpoint" in log, f"foreign progress file accepted: {log}")


def bad_qzeros(t, cfg):
    t["backbone.layers.1.mixer.experts.3.down_proj.qzeros"][1][0, 0] = 0x77777777


def bad_gidx(t, cfg):
    t["backbone.layers.0.mixer.in_proj.g_idx"][1][5] = 1


def nan_scale(t, cfg):
    t["backbone.layers.1.mixer.shared_experts.down_proj.scales"][1][1, 3] = 0x7FC0


def missing(t, cfg):
    del t["backbone.layers.0.mixer.in_proj.g_idx"]


def bad_shape(t, cfg):
    t["backbone.layers.0.mixer.in_proj.scales"] = ("BF16", np.zeros((H // 32, 192), np.uint16))


def bad_expert_set(t, cfg):
    for s in ("qweight", "qzeros", "scales", "g_idx"):
        del t[f"backbone.layers.1.mixer.experts.3.up_proj.{s}"]


def mtp(t, cfg):
    t["mtp.layers.0.norm.weight"] = ("BF16", np.zeros(H, np.uint16))


def act_order(t, cfg):
    cfg["quantization_config"]["desc_act"] = True


def group128(t, cfg):
    cfg["quantization_config"]["group_size"] = 128


def asym(t, cfg):
    cfg["quantization_config"]["sym"] = False


def unknown_field(t, cfg):
    cfg["quantization_config"]["checkpoint_format"] = "gptq_v2"


def i8_tensor(t, cfg):
    t["backbone.layers.0.mixer.D"] = ("I32", np.zeros(8, np.uint32))


REJECTS = [
    (bad_qzeros, "qzeros' is not all zero"), (bad_gidx, "g_idx' is not arange(K) // 64"),
    (nan_scale, "holds Inf or NaN"), (missing, "is missing"), (bad_shape, "expected BF16"),
    (bad_expert_set, "are not exactly 0..3"), (mtp, "belongs to an MTP layer"),
    (act_order, "desc_act"), (group128, "group_size"), (asym, "quantization_config.sym"),
    (unknown_field, "unknown quantization_config fields"), (i8_tensor, "must be BF16 or F32"),
]


def test_rejects(tmp):
    for i, (mut, needle) in enumerate(REJECTS):
        src, out = tmp / f"bad{i}", tmp / f"bad{i}-out"
        make_source(src, mut)
        code, log = run("repack", src, out)
        check(code != 0 and needle in log and "fail-closed" in log, f"{mut.__name__}: expected '{needle}', got {log!r}")
        check(not (out / "config.json").exists() and not list(out.glob("*.partial")),
              f"{mut.__name__}: rejected run left a finished config or a partial shard")
    nonempty = tmp / "nonempty"
    nonempty.mkdir()
    (nonempty / "x").write_text("x")
    code, log = run("repack", tmp / "src", nonempty)
    check(code != 0 and "use a new output directory" in log, f"non-empty output dir accepted: {log}")


def main():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_lossless_and_resume(tmp)
        test_rejects(tmp)
    print(f"{'FAIL' if FAILED else 'PASS'}: {CHECKS} checks, {FAILED} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
