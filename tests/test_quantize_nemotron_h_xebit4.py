#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""GPU-free test of tools/quantize_nemotron_h_xebit4.py on a tiny synthetic BF16 NemotronH checkpoint.

    python3 tests/test_quantize_nemotron_h_xebit4.py

Needs torch, numpy and safetensors (the quantizer imports the repo's XeBit tools). Checks: (1) the output holds exactly
the declared xebit4_mixed inventory, with the routed down_proj input padded to a multiple of 128, (2) every quantized
matrix dequantizes (unpack, scale, inverse Hadamard, drop the pad) to within the expected 4-bit / 8-bit error of the
BF16 source, and the zero pad leaves the real columns' result unchanged, (3) small tensors are copied byte for byte and
mtp.* tensors are dropped, (4) a rerun skips finished shards and a resume after a deleted shard writes identical
bytes, (5) every fail-closed source check rejects with its message. What a failure means: a converted checkpoint
would not decode to its BF16 weights, or a malformed source would be converted instead of rejected.
"""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))
import quantize_nemotron_h_xebit4 as qn  # noqa: E402
import quantize_qwen4_xebit as Q  # noqa: E402
import test_repack_gptq_sym4_g64 as rt  # noqa: E402  (synthetic safetensors writer, CLI runner, check counter)

H, V, E, EI, S = 256, 32, 4, 80, 128          # EI = 80 is not a multiple of 128 -> padded to 128
HEADS, HD, NG, DS, CK = 4, 32, 2, 16, 4       # mamba inner 128, conv dim 192, in_proj N 324
NQ, NKV, AHD = 2, 1, 128
CONFIG = {"model_type": "nemotron_h", "hidden_size": H, "vocab_size": V, "num_hidden_layers": 3,
          "layers_block_type": ["mamba", "moe", "attention"], "mamba_num_heads": HEADS, "mamba_head_dim": HD,
          "n_groups": NG, "ssm_state_size": DS, "conv_kernel": CK, "num_attention_heads": NQ,
          "num_key_value_heads": NKV, "head_dim": AHD, "n_routed_experts": E, "moe_intermediate_size": EI,
          "moe_shared_expert_intermediate_size": S}
check = rt.check


def bf16(rng, *shape, scale=0.02):
    w = (rng.standard_normal(shape) * scale).astype(np.float32)
    return ("BF16", (w.view(np.uint32) >> 16).astype(np.uint16))


def make_source(d, mutate=None):
    rng = np.random.default_rng(11)
    I, CD = HEADS * HD, HEADS * HD + 2 * NG * DS
    t = {"backbone.embeddings.weight": bf16(rng, V, H), "lm_head.weight": bf16(rng, V, H),
         "backbone.norm_f.weight": bf16(rng, H, scale=1.0)}
    m = "backbone.layers.0.mixer."
    t.update({"backbone.layers.0.norm.weight": bf16(rng, H, scale=1.0), m + "in_proj.weight": bf16(rng, I + CD + HEADS, H),
              m + "out_proj.weight": bf16(rng, H, I), m + "conv1d.weight": bf16(rng, CD, 1, CK),
              m + "conv1d.bias": bf16(rng, CD), m + "A_log": bf16(rng, HEADS), m + "D": bf16(rng, HEADS),
              m + "dt_bias": bf16(rng, HEADS), m + "norm.weight": bf16(rng, I, scale=1.0)})
    m = "backbone.layers.1.mixer."
    t.update({"backbone.layers.1.norm.weight": bf16(rng, H, scale=1.0), m + "gate.weight": bf16(rng, E, H),
              m + "gate.e_score_correction_bias": ("F32", rng.standard_normal(E).astype(np.float32).view(np.uint32)),
              m + "shared_experts.up_proj.weight": bf16(rng, S, H), m + "shared_experts.down_proj.weight": bf16(rng, H, S)})
    for e in range(E):
        t[m + f"experts.{e}.up_proj.weight"] = bf16(rng, EI, H)
        t[m + f"experts.{e}.down_proj.weight"] = bf16(rng, H, EI)
    m = "backbone.layers.2.mixer."
    t.update({"backbone.layers.2.norm.weight": bf16(rng, H, scale=1.0), m + "q_proj.weight": bf16(rng, NQ * AHD, H),
              m + "k_proj.weight": bf16(rng, NKV * AHD, H), m + "v_proj.weight": bf16(rng, NKV * AHD, H),
              m + "o_proj.weight": bf16(rng, H, NQ * AHD)})
    t["mtp.layers.0.norm.weight"] = bf16(rng, H)
    cfg = json.loads(json.dumps(CONFIG))
    if mutate:
        mutate(t, cfg)
    d.mkdir(parents=True)
    shards = {"a.safetensors": {}, "b.safetensors": {}}
    for k, v in t.items():
        shards["b.safetensors" if ".layers.1." in k or k.startswith("mtp.") else "a.safetensors"][k] = v
    wm = {}
    for s, ts in shards.items():
        rt.write_st(d / s, ts)
        wm.update({k: s for k in ts})
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    (d / "config.json").write_text(json.dumps(cfg))
    (d / "tokenizer.json").write_text("{}")
    return t


def run(*argv):
    old = rt.rp.main
    rt.rp.main = qn.main  # reuse the repack test's argv/stdout capture around this tool's main()
    try:
        return rt.run(*argv)
    finally:
        rt.rp.main = old


class Out:
    """Header view of the converted checkpoint: name -> (path, data offset, dtype, shape)."""
    NP = {"I32": np.int32, "U16": np.int16, "F32": np.uint32, "I8": np.int8, "BF16": np.uint16}

    def __init__(self, d):
        import struct
        self.tensors = {}
        wm = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
        for shard in sorted(set(wm.values())):
            with open(d / shard, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                for k, v in json.loads(f.read(n)).items():
                    if k != "__metadata__":
                        self.tensors[k] = (d / shard, 8 + n + v["data_offsets"][0], v["dtype"], tuple(v["shape"]))

    def array(self, name, dt=None):
        path, off, d, shape = self.tensors[name]
        return np.memmap(path, dtype=dt or self.NP[d], mode="r", offset=off, shape=shape)


def f32(words):
    return torch.from_numpy((np.asarray(words).astype(np.uint32) << 16).view(np.float32))


def unrotate(w_rot):
    n, k = w_rot.shape
    h = Q.make_hadamard(Q.HAD_BLOCK, torch.device("cpu"))
    return (w_rot.reshape(-1, Q.HAD_BLOCK) @ h).reshape(n, k) * Q.signs_for_k(k).float()


def rel(a, b):
    return float((a - b).norm() / b.norm())


def test_convert_and_resume(tmp):
    src, out = tmp / "src", tmp / "out"
    t = make_source(src)
    code, log = run("quantize", src, out, "--layers", "1")
    check(code == 0 and "partial: 1/4" in log, f"subset run: {log}")
    code, log = run("quantize", src, out)
    check(code == 0 and "quantize complete: 4 shards" in log and "1 mtp.* tensors not converted" in log,
          f"full run: {log}")
    dst = Out(out)
    qc = json.loads((out / "config.json").read_text())["quantization_config"]
    check(qc["quant_method"] == "xebit4_mixed" and qc["format_version"] == "xebit_nemotron_h/1"
          and qc["routed_down_k_pad"] == 128 and set(qc["hadamard_sign_sha256"]) == {"128", "256"}
          and qc["hadamard_sign_sha256"]["128"] == Q.sign_sha256_for_k(128)
          and qc["module_formats"]["experts.down_proj"] == "xebit4_had128", f"quantization_config {qc}")
    check(not any(n.startswith("mtp.") or n.endswith(".weight") and "_proj" in n for n in dst.tensors),
          "mtp or unconverted projection tensors left in the output")

    arr = dst.array

    m = "backbone.layers.1.mixer.experts."
    shapes = {m + "up_proj.q_pack": (E, H // 8, EI), m + "up_proj.u_pack": (E, H // 64, EI), m + "up_proj.d_row": (E, EI),
              m + "down_proj.q_pack": (E, 128 // 8, H), m + "down_proj.u_pack": (E, 128 // 64, H),
              m + "down_proj.d_row": (E, H)}
    for n, s in shapes.items():
        check(dst.tensors.get(n, (0, 0, 0, None))[3] == s, f"{n} shape {dst.tensors.get(n)}, expected {s}")
    for proj, k in (("up_proj", H), ("down_proj", EI)):
        for e in range(E):
            qp = torch.from_numpy(np.array(arr(m + proj + ".q_pack", np.int32)[e:e + 1]))
            up = torch.from_numpy(np.array(arr(m + proj + ".u_pack", np.int16)[e:e + 1]))
            d = torch.from_numpy(np.array(arr(m + proj + ".d_row", np.float32)[e]))
            w_rot = Q.unpack_xebit4_batch(qp, up)[0].float() * d[:, None]
            w = f32(t[f"backbone.layers.1.mixer.experts.{e}.{proj}.weight"][1])
            full = unrotate(w_rot)
            r = rel(full[:, :k], w)
            check(0.02 < r < 0.12, f"{proj} expert {e}: XeBit4 rel error {r:.4f} outside (0.02, 0.12)")
            if proj == "down_proj":
                x = torch.randn(3, k)
                xp = torch.nn.functional.pad(x, (0, 128 - k))
                rot = lambda v: (v * Q.signs_for_k(128).float()).reshape(-1, 128) @ Q.make_hadamard(128, torch.device("cpu"))  # noqa: E731
                y_pad = rot(xp) @ w_rot.t()          # what the kernel computes: padded, rotated activation
                y_ref = x @ full[:, :k].t()          # dequantized weight on the real columns only
                check(rel(y_pad, y_ref) < 1e-5, f"down expert {e}: pad changes the product ({rel(y_pad, y_ref):.2e})")
    for mod, (n, k) in {"backbone.layers.0.mixer.in_proj": (324, H), "backbone.layers.0.mixer.out_proj": (H, 128),
                        "backbone.layers.1.mixer.shared_experts.down_proj": (H, S),
                        "backbone.layers.2.mixer.k_proj": (NKV * AHD, H)}.items():
        q = torch.from_numpy(np.array(arr(mod + ".i8_weight", np.int8))).float()
        s = torch.from_numpy(np.array(arr(mod + ".i8_scale", np.float32)))
        check(q.shape == (n, k) and s.shape == (n,), f"{mod}: int8 shapes {tuple(q.shape)} {tuple(s.shape)}")
        r = rel(unrotate(q * s[:, None]), f32(t[mod + ".weight"][1]))
        check(r < 0.02, f"{mod}: int8_had128 rel error {r:.4f}")
    for n in ("backbone.layers.0.mixer.conv1d.weight", "backbone.layers.1.mixer.gate.e_score_correction_bias",
              "backbone.embeddings.weight", "lm_head.weight"):
        check(np.array_equal(np.array(dst.array(n)).reshape(-1), t[n][1].reshape(-1)), f"{n} not copied byte for byte")

    first = rt.shard_hashes(out)
    code, log = run("quantize", src, out)
    check(code == 0 and "0 to write" in log and rt.shard_hashes(out) == first, f"rerun rewrote shards: {log}")
    (out / "model-layer-001.safetensors").unlink()
    code, log = run("quantize", src, out, "--rehash")
    check(code == 0 and rt.shard_hashes(out) == first, "resume after a deleted shard changed shard bytes")
    other = tmp / "src2"
    make_source(other, lambda t, c: t.update({"backbone.norm_f.weight": ("BF16", np.zeros(H, np.uint16))}))
    code, log = run("quantize", other, out)
    check(code != 0 and "different source checkpoint" in log, f"foreign progress file accepted: {log}")


def quantized_cfg(t, c):
    c["quantization_config"] = {"quant_method": "gptq"}


def missing(t, c):
    del t["backbone.layers.0.mixer.D"]


def extra(t, c):
    t["backbone.layers.2.mixer.q_norm.weight"] = ("BF16", np.zeros(AHD, np.uint16))


def f32_alog(t, c):
    t["backbone.layers.0.mixer.A_log"] = ("F32", np.zeros(HEADS, np.uint32))


def bad_shape(t, c):
    t["backbone.layers.1.mixer.experts.2.down_proj.weight"] = ("BF16", np.zeros((H, EI + 16), np.uint16))


def width(t, c):
    c["mamba_head_dim"] = 36


def bad_type(t, c):
    c["layers_block_type"][2] = "mlp"


REJECTS = [(quantized_cfg, "has a quantization_config"), (missing, "missing source tensor"),
           (extra, "unexpected source tensor"), (f32_alog, "expected BF16"), (bad_shape, "expected BF16 [256, 80]"),
           (width, "not a multiple of 128"), (bad_type, "layers_block_type")]


def test_rejects(tmp):
    for i, (mut, needle) in enumerate(REJECTS):
        src, out = tmp / f"bad{i}", tmp / f"bad{i}-out"
        make_source(src, mut)
        code, log = run("quantize", src, out)
        check(code != 0 and needle in log and "fail-closed" in log, f"{mut.__name__}: expected '{needle}', got {log!r}")
        check(not (out / "config.json").exists(), f"{mut.__name__}: rejected run left a finished config")
    code, log = run("quantize", "hf://nvidia/x@main", tmp / "hub-out")
    check(code != 0 and "branch names are not reproducible" in log, f"Hub branch name accepted: {log}")
    nonempty = tmp / "nonempty"
    nonempty.mkdir()
    (nonempty / "x").write_text("x")
    code, log = run("quantize", tmp / "src", nonempty)
    check(code != 0 and "use a new output directory" in log, f"non-empty output dir accepted: {log}")


def main():
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_convert_and_resume(tmp)
        test_rejects(tmp)
    print(f"{'FAIL' if rt.FAILED else 'PASS'}: {rt.CHECKS} checks, {rt.FAILED} failed")
    return 1 if rt.FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
