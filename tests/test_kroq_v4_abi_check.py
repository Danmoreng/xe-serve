#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Unit tests for tools/xe_kroq_v4_abi_check.py (KroQ v4 / v3.1 runtime ABI verifier)."""

from __future__ import annotations

import json
import math
import struct
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import xe_kroq_v4_abi_check as abi  # noqa: E402


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    hdr: dict[str, dict] = {}
    chunks: list[bytes] = []
    off = 0
    for k, (dtype, shape, data) in tensors.items():
        hdr[k] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(data)]}
        chunks.append(data)
        off += len(data)
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


def _krq1_header(n_out: int, k_in: int, n16: int, zeroslm: bool = True, state_bits: int = 16) -> bytes:
    n_tiles = (n_out // 16) * (k_in // 16)
    ka = n16 // 16
    frac = n16 % 16
    flags = (1 << 6) if zeroslm else 0
    if frac != 0:
        flags |= (0xAAAA << 16)
    return struct.pack(
        "<12I",
        abi.KRQ1_MAGIC,
        1,
        n_out,
        k_in,
        n_out,
        k_in,
        state_bits,
        ka,
        frac,
        flags,
        n16,
        n_tiles,
    )


def _add_expert(tensors: dict, layer: int, exp: int, n16_g: int, n16_u: int, n16_d: int,
                z_g: bool = True, z_u: bool = True, z_d: bool = True) -> None:
    H, I = 128, 64
    specs = [
        ("gate_proj", I, H, n16_g, z_g),
        ("up_proj", I, H, n16_u, z_u),
        ("down_proj", H, I, n16_d, z_d),
    ]
    for pname, n_out, k_in, n16, zs in specs:
        base = f"model.language_model.layers.{layer}.mlp.experts.{exp}.{pname}.kroq_v1"
        n_tiles = (n_out // 16) * (k_in // 16)
        tensors[f"{base}.header"] = ("U32", [12], _krq1_header(n_out, k_in, n16, zeroslm=zs))
        tensors[f"{base}.stream"] = ("U16", [n_tiles, n16], bytes(n_tiles * n16 * 2))
        tensors[f"{base}.suh"] = ("F16", [k_in], bytes(k_in * 2))
        tensors[f"{base}.svh"] = ("F16", [n_out], bytes(n_out * 2))
        tensors[f"{base}.g_scale"] = ("F32", [1], struct.pack("<f", 1.0))


def _make_base_v4_dir(root: Path, *, cfg_override: dict | None = None,
                      tensor_mutator=None) -> Path:
    d = root / "ckpt"
    d.mkdir(parents=True, exist_ok=True)
    V, H, HC_LR, HC_DIM = 32, 128, 16, 512
    cfg = {
        "vocab_size": V,
        "hidden_size": H,
        "quantization_config": {"int8": {"group_size": 32, "had_block": 0}},
    }
    if cfg_override is not None:
        cfg = cfg_override
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    pfx = "model.language_model.layers.0.attn_hyper_connection"
    tensors[f"{pfx}.input_mix_weight_down.i8_weight"] = ("I8", [HC_LR, HC_DIM], bytes(HC_LR * HC_DIM))
    tensors[f"{pfx}.input_mix_weight_down.i8_scale"] = ("BF16", [HC_LR, HC_DIM // 32], bytes(HC_LR * (HC_DIM // 32) * 2))
    tensors[f"{pfx}.input_mix_weight_up.i8_weight"] = ("I8", [HC_DIM, HC_LR], bytes(HC_DIM * HC_LR))
    tensors[f"{pfx}.input_mix_weight_up.i8_scale"] = ("BF16", [HC_DIM, HC_LR // 32], bytes(HC_DIM * (HC_LR // 32) * 2))

    # Note: HC_LR = 16 is not divisible by 32 -> use HC_LR = 32 for legal K%32==0!
    HC_LR = 32
    tensors[f"{pfx}.input_mix_weight_down.i8_weight"] = ("I8", [HC_LR, HC_DIM], bytes(HC_LR * HC_DIM))
    tensors[f"{pfx}.input_mix_weight_down.i8_scale"] = ("BF16", [HC_LR, HC_DIM // 32], bytes(HC_LR * (HC_DIM // 32) * 2))
    tensors[f"{pfx}.input_mix_weight_up.i8_weight"] = ("I8", [HC_DIM, HC_LR], bytes(HC_DIM * HC_LR))
    tensors[f"{pfx}.input_mix_weight_up.i8_scale"] = ("BF16", [HC_DIM, HC_LR // 32], bytes(HC_DIM * (HC_LR // 32) * 2))

    tensors["model.language_model.embed_tokens.i8_weight"] = ("I8", [V, H], bytes(V * H))
    tensors["model.language_model.embed_tokens.i8_scale"] = ("F32", [V], struct.pack(f"<{V}f", *([0.01] * V)))

    _add_expert(tensors, 0, 0, 64, 64, 72, z_g=True, z_u=True, z_d=False)
    _add_expert(tensors, 0, 1, 48, 56, 80, z_g=True, z_u=True, z_d=False)

    if tensor_mutator is not None:
        tensor_mutator(tensors)
    _write_safetensors(d / "model.safetensors", tensors)
    return d


def test_valid_v4_strict() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = _make_base_v4_dir(Path(td))
        res = abi.verify_checkpoint(d, strict_v4=True)
        assert res["ok"], res["errors"]
        st = res["stats"]
        assert st["hc_i8_g32_modules"] == 1
        assert st["embed_tokens_format"] == "INT8_ROW_NATIVE"
        assert st["routed_mixed_per_expert_count"] == 2
        assert st["routed_exact_fp16_proj_count"] == 2
        assert st["routed_n16_histogram"] == {"48": 1, "56": 1, "64": 2, "72": 1, "80": 1}


def test_fail_closed_matrix() -> None:
    # 1. Missing config.json quantization_config declaration for HC int8_g32
    with tempfile.TemporaryDirectory() as td:
        d = _make_base_v4_dir(Path(td), cfg_override={"vocab_size": 32, "hidden_size": 128})
        res = abi.verify_checkpoint(d)
        assert not res["ok"] and any("quantization_config" in e for e in res["errors"]), res

    # 2. Mixed HC down=INT8 + up=BF16
    with tempfile.TemporaryDirectory() as td:
        def mut(t):
            pfx = "model.language_model.layers.0.attn_hyper_connection"
            del t[f"{pfx}.input_mix_weight_up.i8_weight"]
            del t[f"{pfx}.input_mix_weight_up.i8_scale"]
            t[f"{pfx}.input_mix_weight_up.weight"] = ("BF16", [512, 32], bytes(512 * 32 * 2))
        d = _make_base_v4_dir(Path(td), tensor_mutator=mut)
        res = abi.verify_checkpoint(d)
        assert not res["ok"] and any("mixes INT8-g32" in e for e in res["errors"]), res

    # 3. Conflicting HC .weight alongside .i8_weight
    with tempfile.TemporaryDirectory() as td:
        def mut(t):
            pfx = "model.language_model.layers.0.attn_hyper_connection"
            t[f"{pfx}.input_mix_weight_down.weight"] = ("BF16", [32, 512], bytes(32 * 512 * 2))
        d = _make_base_v4_dir(Path(td), tensor_mutator=mut)
        res = abi.verify_checkpoint(d)
        assert not res["ok"] and any("conflicting tensor" in e for e in res["errors"]), res

    # 4. embed_tokens.i8_scale wrong shape [V, 1]
    with tempfile.TemporaryDirectory() as td:
        def mut(t):
            _, _, data = t["model.language_model.embed_tokens.i8_scale"]
            t["model.language_model.embed_tokens.i8_scale"] = ("F32", [32, 1], data)
        d = _make_base_v4_dir(Path(td), tensor_mutator=mut)
        res = abi.verify_checkpoint(d)
        assert not res["ok"] and any("expected 1D [32]" in e for e in res["errors"]), res

    # 5. embed_tokens.i8_scale NaN / negative
    for bad_val in (float("nan"), -0.5, float("inf")):
        with tempfile.TemporaryDirectory() as td:
            def mut(t, bv=bad_val):
                vals = [0.01] * 32
                vals[5] = bv
                t["model.language_model.embed_tokens.i8_scale"] = ("F32", [32], struct.pack("<32f", *vals))
            d = _make_base_v4_dir(Path(td), tensor_mutator=mut)
            res = abi.verify_checkpoint(d)
            assert not res["ok"] and any("finite and >= 0" in e for e in res["errors"]), (bad_val, res)

    # 6. embed_tokens conflicting .weight
    with tempfile.TemporaryDirectory() as td:
        def mut(t):
            t["model.language_model.embed_tokens.weight"] = ("BF16", [32, 128], bytes(32 * 128 * 2))
        d = _make_base_v4_dir(Path(td), tensor_mutator=mut)
        res = abi.verify_checkpoint(d)
        assert not res["ok"] and any("conflicting" in e for e in res["errors"]), res

    # 7. Non-canonical n16 rejected in --strict-v4, accepted in non-strict
    with tempfile.TemporaryDirectory() as td:
        def mut(t):
            _add_expert(t, 0, 2, 52, 52, 52)
        d = _make_base_v4_dir(Path(td), tensor_mutator=mut)
        assert abi.verify_checkpoint(d, strict_v4=False)["ok"]
        res_s = abi.verify_checkpoint(d, strict_v4=True)
        assert not res_s["ok"] and any("non-canonical" in e for e in res_s["errors"]), res_s


def main() -> int:
    test_valid_v4_strict()
    test_fail_closed_matrix()
    print("[PASS] test_kroq_v4_abi_check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
