#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Standalone KroQ v4 / v3.1 checkpoint ABI verifier (zero external dependencies).

Validates a safetensors checkpoint directory against the runtime KroQ v4 ABI contract:
  A. Pre-quantized INT8-g32 hyper-connection input_mix_weight_{down,up}:
     - .i8_weight (I8 [N, K]) + .i8_scale (BF16 [N, K/32]), K%32==0, N%16==0
     - Both down & up INT8-g32 or neither; no conflicting .weight/.q_pack/.u_pack/.d_row/.bias_corr
     - Mandatory config.json quantization_config declaration (group_size=32, had_block=0)
  B. Pre-quantized INT8-row embed_tokens:
     - .i8_weight (I8 [V, H]) + .i8_scale (F32 [V]); no conflicting .weight/.trellis/.signs
     - Every F32 scale finite and >= 0.0
  C. Routed-expert KRQ1 per-projection headers:
     - Independent per-projection (gate_proj, up_proj, down_proj) n16 and zeroslm_3600
     - Valid KRQ1/XEV4 48-byte headers, stream shape [n_tiles, n16] U16, suh/svh/g_scale sizes
     - Per-layer 4 KiB-aligned slab total fits uint32 byte offsets (<= 4 GiB)

Usage:
    python3 tools/xe_kroq_v4_abi_check.py <checkpoint_dir> [--strict-v4] [--json]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
from pathlib import Path
from typing import Any

KRQ1_MAGIC = 0x3151524B  # "KRQ1" little-endian
XEV4_MAGIC = 0x34564558  # "XEV4" legacy compat
FLAG_ZEROSLM_3600_LEGACY = 1 << 5  # XEV4 compat only
FLAG_ZEROSLM_3600_V1 = 1 << 6      # Canonical KRQ1 ZEROSLM_3600 (src/xefitq_v4_format.hpp)
CANON_N16_MASK = {
    40: 0xAAAA,
    48: 0x0000,
    56: 0xAAAA,
    64: 0x0000,
    72: 0xAAAA,
    80: 0x0000,
}

HC_SUFFIXES = (".input_mix_weight_down", ".input_mix_weight_up")
CONFLICT_SUFFIXES = (".weight", ".q_pack", ".u_pack", ".d_row", ".bias_corr")
EXPERT_HEADER_RE = re.compile(
    r"^(.*layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj))\.(?:kroq_v1|xefitq_v4)\.header$"
)


def _dtype_nbytes(dtype: str) -> int:
    table = {
        "F64": 8, "I64": 8, "U64": 8,
        "F32": 4, "I32": 4, "U32": 4,
        "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
        "I8": 1, "U8": 1, "BOOL": 1,
    }
    return table.get(dtype, 0)


def _numel(shape: list[int]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def _read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    with path.open("rb") as f:
        hdr_len_raw = f.read(8)
        if len(hdr_len_raw) != 8:
            raise ValueError(f"truncated safetensors header length in {path.name}")
        (hdr_len,) = struct.unpack("<Q", hdr_len_raw)
        if hdr_len == 0 or hdr_len > 256 * 1024 * 1024:
            raise ValueError(f"invalid safetensors header length {hdr_len} in {path.name}")
        hdr_raw = f.read(hdr_len)
        if len(hdr_raw) != hdr_len:
            raise ValueError(f"truncated safetensors header JSON in {path.name}")
    hdr = json.loads(hdr_raw.decode("utf-8"))
    return hdr, 8 + hdr_len


def _load_tensor_index(ckpt: Path) -> tuple[dict[str, tuple[Path, int, dict[str, Any]]], list[str]]:
    errors: list[str] = []
    idx_path = ckpt / "model.safetensors.index.json"
    shard_paths: list[Path] = []
    if idx_path.is_file():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        wm = idx.get("weight_map")
        if not isinstance(wm, dict) or not wm:
            errors.append("Fail-closed: model.safetensors.index.json missing non-empty weight_map")
            return {}, errors
        seen: set[str] = set()
        for fname in wm.values():
            if fname not in seen:
                seen.add(fname)
                sp = ckpt / fname
                if not sp.is_file():
                    errors.append(f"Fail-closed: indexed shard missing on disk: {fname}")
                else:
                    shard_paths.append(sp)
    else:
        single = ckpt / "model.safetensors"
        if single.is_file():
            shard_paths.append(single)
        else:
            shard_paths = sorted(ckpt.glob("*.safetensors"))
    if not shard_paths:
        errors.append("Fail-closed: no .safetensors files found in checkpoint directory")
        return {}, errors

    tensors: dict[str, tuple[Path, int, dict[str, Any]]] = {}
    for sp in shard_paths:
        try:
            hdr, data_base = _read_safetensors_header(sp)
        except Exception as exc:
            errors.append(f"Fail-closed: {exc}")
            continue
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            if k in tensors:
                errors.append(f"Fail-closed: duplicate tensor key across shards: {k}")
                continue
            tensors[k] = (sp, data_base, meta)
    return tensors, errors


def _read_tensor_bytes(entry: tuple[Path, int, dict[str, Any]]) -> bytes:
    sp, data_base, meta = entry
    o0, o1 = meta["data_offsets"]
    with sp.open("rb") as f:
        f.seek(data_base + int(o0))
        return f.read(int(o1) - int(o0))


def _cfg_text(cfg: dict[str, Any]) -> dict[str, Any]:
    tc = cfg.get("text_config")
    return tc if isinstance(tc, dict) else cfg


def _has_int8_g32_decl(cfg: dict[str, Any], mod_name: str) -> tuple[bool, str | None]:
    qcfg = cfg.get("quantization_config")
    if not isinstance(qcfg, dict):
        qcfg = _cfg_text(cfg).get("quantization_config")
    if not isinstance(qcfg, dict):
        return False, None

    qmods = qcfg.get("quantized_modules")
    if isinstance(qmods, dict) and mod_name in qmods and isinstance(qmods[mod_name], dict):
        ent = qmods[mod_name]
        gs = ent.get("group_size")
        hb = ent.get("had_block", 0)
        bits = ent.get("bits", 8)
        if bits != 8 or gs not in (0, 32, 128) or hb not in (0, 128):
            return False, f"illegal per-module int8 spec for {mod_name}: {ent}"
        if gs == 32 and hb == 0:
            return True, None
        return False, f"module {mod_name} declared (group_size={gs}, had_block={hb}), expected (32, 0)"

    i8 = qcfg.get("int8")
    if isinstance(i8, dict):
        gs = i8.get("group_size")
        hb = i8.get("had_block", 0)
        if gs not in (0, 32, 128) or hb not in (0, 128):
            return False, f"illegal quantization_config.int8 spec: {i8}"
        if gs == 32 and hb == 0:
            return True, None
        return False, f"quantization_config.int8 declared (group_size={gs}, had_block={hb}), expected (32, 0)"
    return False, None


def verify_checkpoint(ckpt_dir: Path, strict_v4: bool = False) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    stats: dict[str, Any] = {
        "checkpoint": str(ckpt_dir),
        "strict_v4": strict_v4,
        "hc_i8_g32_modules": 0,
        "hc_bf16_modules": 0,
        "embed_tokens_format": "absent",
        "routed_expert_layers": 0,
        "routed_expert_projections": 0,
        "routed_mixed_per_expert_count": 0,
        "routed_exact_fp16_proj_count": 0,
        "routed_n16_histogram": {},
        "routed_max_layer_slab_bytes": 0,
    }

    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.is_file():
        errors.append("Fail-closed: missing config.json")
        return {"ok": False, "errors": errors, "warnings": warnings, "stats": stats}
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tcfg = _cfg_text(cfg)
    vocab_size = int(tcfg.get("vocab_size", 0))
    hidden_size = int(tcfg.get("hidden_size", 0))

    tensors, load_errs = _load_tensor_index(ckpt_dir)
    errors.extend(load_errs)
    if not tensors:
        return {"ok": False, "errors": errors, "warnings": warnings, "stats": stats}

    # --- Section A: Pre-quantized INT8-g32 hyper-connection input_mix_weight_{down,up} ---
    hc_prefixes: set[str] = set()
    for k in tensors:
        for suf in (".input_mix_weight_down.i8_weight", ".input_mix_weight_down.weight",
                    ".input_mix_weight_up.i8_weight", ".input_mix_weight_up.weight"):
            if k.endswith(suf):
                hc_prefixes.add(k[: -len(suf)])

    for pfx in sorted(hc_prefixes):
        down_mod = pfx + ".input_mix_weight_down"
        up_mod = pfx + ".input_mix_weight_up"
        down_i8 = (down_mod + ".i8_weight") in tensors or (down_mod + ".i8_scale") in tensors
        up_i8 = (up_mod + ".i8_weight") in tensors or (up_mod + ".i8_scale") in tensors
        if down_i8 != up_i8:
            errors.append(
                f"Fail-closed: HC module {pfx} mixes INT8-g32 and non-INT8 parts (down_i8={down_i8}, up_i8={up_i8})"
            )
            continue
        if not down_i8:
            stats["hc_bf16_modules"] += 1
            continue

        stats["hc_i8_g32_modules"] += 1
        for mod in (down_mod, up_mod):
            wk = mod + ".i8_weight"
            sk = mod + ".i8_scale"
            if wk not in tensors or sk not in tensors:
                errors.append(f"Fail-closed: HC module {mod} missing paired .i8_weight/.i8_scale")
                continue
            for csuf in CONFLICT_SUFFIXES:
                if (mod + csuf) in tensors:
                    errors.append(f"Fail-closed: conflicting tensor {mod + csuf} alongside {wk}")
            decl_ok, decl_err = _has_int8_g32_decl(cfg, mod)
            if not decl_ok:
                errors.append(
                    f"Fail-closed: {decl_err or f'missing config.json quantization_config int8_g32 declaration for {mod}'}"
                )
            _, _, wm = tensors[wk]
            _, _, sm = tensors[sk]
            if wm.get("dtype") != "I8":
                errors.append(f"Fail-closed: {wk} dtype={wm.get('dtype')} (expected I8)")
            if sm.get("dtype") != "BF16":
                errors.append(f"Fail-closed: {sk} dtype={sm.get('dtype')} (expected BF16)")
            wsh = wm.get("shape", [])
            ssh = sm.get("shape", [])
            if len(wsh) != 2:
                errors.append(f"Fail-closed: {wk} shape={wsh} (expected 2D [N, K])")
                continue
            N, K = int(wsh[0]), int(wsh[1])
            if (N % 16) != 0 or (K % 32) != 0 or N <= 0 or K <= 0:
                errors.append(f"Fail-closed: {wk} invalid shape [{N}, {K}] (need N%16==0, K%32==0)")
            if ssh != [N, K // 32]:
                errors.append(f"Fail-closed: {sk} shape={ssh} (expected [{N}, {K // 32}])")
            wnb = int(wm["data_offsets"][1]) - int(wm["data_offsets"][0])
            snb = int(sm["data_offsets"][1]) - int(sm["data_offsets"][0])
            if wnb != N * K:
                errors.append(f"Fail-closed: {wk} nbytes={wnb} != {N * K}")
            if snb != N * (K // 32) * 2:
                errors.append(f"Fail-closed: {sk} nbytes={snb} != {N * (K // 32) * 2}")

    # --- Section B: Pre-quantized INT8-row embed_tokens ---
    emb_pfx = None
    for cand in ("model.language_model.embed_tokens", "model.embed_tokens"):
        if any((cand + s) in tensors for s in (".i8_weight", ".i8_scale", ".weight", ".trellis")):
            emb_pfx = cand
            break

    if emb_pfx is not None:
        wk = emb_pfx + ".i8_weight"
        sk = emb_pfx + ".i8_scale"
        has_w = wk in tensors
        has_s = sk in tensors
        if has_w or has_s:
            stats["embed_tokens_format"] = "INT8_ROW_NATIVE"
            if not (has_w and has_s):
                errors.append(f"Fail-closed: {emb_pfx} requires both .i8_weight and .i8_scale")
            for csuf in (".weight", ".trellis", ".signs"):
                if (emb_pfx + csuf) in tensors:
                    errors.append(f"Fail-closed: conflicting {emb_pfx + csuf} alongside INT8-row embed_tokens")
            if has_w and has_s:
                _, _, wm = tensors[wk]
                _, _, sm = tensors[sk]
                if wm.get("dtype") != "I8":
                    errors.append(f"Fail-closed: {wk} dtype={wm.get('dtype')} (expected I8)")
                if sm.get("dtype") != "F32":
                    errors.append(f"Fail-closed: {sk} dtype={sm.get('dtype')} (expected F32)")
                wsh = wm.get("shape", [])
                ssh = sm.get("shape", [])
                if len(wsh) != 2:
                    errors.append(f"Fail-closed: {wk} shape={wsh} (expected [V, H])")
                else:
                    V, H = int(wsh[0]), int(wsh[1])
                    if vocab_size > 0 and V != vocab_size:
                        errors.append(f"Fail-closed: {wk} vocab={V} != config vocab_size={vocab_size}")
                    if hidden_size > 0 and H != hidden_size:
                        errors.append(f"Fail-closed: {wk} hidden={H} != config hidden_size={hidden_size}")
                    if ssh != [V]:
                        errors.append(f"Fail-closed: {sk} shape={ssh} (expected 1D [{V}])")
                    wnb = int(wm["data_offsets"][1]) - int(wm["data_offsets"][0])
                    snb = int(sm["data_offsets"][1]) - int(sm["data_offsets"][0])
                    if wnb != V * H:
                        errors.append(f"Fail-closed: {wk} nbytes={wnb} != {V * H}")
                    if snb != V * 4:
                        errors.append(f"Fail-closed: {sk} nbytes={snb} != {V * 4}")
                    elif sm.get("dtype") == "F32":
                        raw_s = _read_tensor_bytes(tensors[sk])
                        scales = struct.unpack(f"<{V}f", raw_s)
                        for idx_s, sv in enumerate(scales):
                            if not math.isfinite(sv) or sv < 0.0:
                                errors.append(f"Fail-closed: {sk}[{idx_s}]={sv} (must be finite and >= 0)")
                                break
        elif (emb_pfx + ".weight") in tensors:
            stats["embed_tokens_format"] = tensors[emb_pfx + ".weight"][2].get("dtype", "unknown")
        elif (emb_pfx + ".trellis") in tensors:
            stats["embed_tokens_format"] = "EXL3"

    if strict_v4:
        if stats["hc_i8_g32_modules"] == 0:
            errors.append("Fail-closed (--strict-v4): expected pre-quantized INT8-g32 HC modules, found 0")
        if stats["embed_tokens_format"] != "INT8_ROW_NATIVE":
            errors.append(
                f"Fail-closed (--strict-v4): expected INT8_ROW_NATIVE embed_tokens, found {stats['embed_tokens_format']}"
            )

    # --- Section C: Independent per-matrix routed-expert KRQ1 headers & 4 KiB slabs ---
    # layer_id -> expert_id -> proj -> (n16, payload_bytes, zeroslm)
    layer_experts: dict[int, dict[int, dict[str, tuple[int, int, bool]]]] = {}
    n16_hist: dict[int, int] = {}

    for k, entry in tensors.items():
        m = EXPERT_HEADER_RE.match(k)
        if not m:
            continue
        base = m.group(1)
        layer_id = int(m.group(2))
        exp_id = int(m.group(3))
        proj = m.group(4)
        ns = ".kroq_v1" if ".kroq_v1." in k else ".xefitq_v4"

        _, _, hm = entry
        hnb = int(hm["data_offsets"][1]) - int(hm["data_offsets"][0])
        if hm.get("dtype") != "U32" or hnb != 48:
            errors.append(f"Fail-closed: {k} invalid header dtype/size ({hm.get('dtype')}, {hnb} B)")
            continue
        words = struct.unpack("<12I", _read_tensor_bytes(entry))
        magic, wire_ver, n_out, k_in, n_pad, k_pad, state_bits, ka, frac, flags, wpt, n_tiles = words
        if magic not in (KRQ1_MAGIC, XEV4_MAGIC) or wire_ver != 1:
            errors.append(f"Fail-closed: {k} bad magic=0x{magic:08x} ver={wire_ver}")
            continue
        n16 = wpt
        if n16 < 12 or n16 > 96:
            errors.append(f"Fail-closed: {k} n16={n16} out of [12..96]")
            continue
        if state_bits not in (16, 18):
            errors.append(f"Fail-closed: {k} state_bits={state_bits} not in {{16, 18}}")
            continue
        if strict_v4 and (state_bits != 16 or n16 not in CANON_N16_MASK):
            errors.append(f"Fail-closed (--strict-v4): {k} non-canonical state_bits={state_bits} n16={n16}")

        if magic == XEV4_MAGIC:
            zeroslm = (flags & (FLAG_ZEROSLM_3600_LEGACY | FLAG_ZEROSLM_3600_V1)) != 0
        else:
            zeroslm = (flags & FLAG_ZEROSLM_3600_V1) != 0
        if not zeroslm:
            stats["routed_exact_fp16_proj_count"] += 1
        elif strict_v4 and n16 >= 72:
            warnings.append(f"{k}: n16={n16} (>=4.5 bpw) still has zeroslm_3600=1 (v4 recommends 0)")

        stream_k = f"{base}{ns}.stream"
        suh_k = f"{base}{ns}.suh"
        svh_k = f"{base}{ns}.svh"
        gs_k = f"{base}{ns}.g_scale"
        for rk in (stream_k, suh_k, svh_k, gs_k):
            if rk not in tensors:
                errors.append(f"Fail-closed: missing companion tensor {rk}")
        if stream_k in tensors:
            _, _, stm = tensors[stream_k]
            st_nb = int(stm["data_offsets"][1]) - int(stm["data_offsets"][0])
            exp_nb = n_tiles * n16 * 2
            if stm.get("dtype") != "U16" or st_nb != exp_nb:
                errors.append(f"Fail-closed: {stream_k} dtype={stm.get('dtype')} nbytes={st_nb} != {exp_nb}")
            layer_experts.setdefault(layer_id, {}).setdefault(exp_id, {})[proj] = (n16, exp_nb, zeroslm)
            stats["routed_expert_projections"] += 1
            n16_hist[n16] = n16_hist.get(n16, 0) + 1

    stats["routed_expert_layers"] = len(layer_experts)
    stats["routed_n16_histogram"] = {str(k): v for k, v in sorted(n16_hist.items())}

    for layer_id, exps in sorted(layer_experts.items()):
        slab_bytes = 0
        for exp_id, projs in sorted(exps.items()):
            if set(projs.keys()) != {"gate_proj", "up_proj", "down_proj"}:
                errors.append(f"Fail-closed: layer {layer_id} expert {exp_id} incomplete projections {sorted(projs)}")
                continue
            ng, bg, zg = projs["gate_proj"]
            nu, bu, zu = projs["up_proj"]
            nd, bd, zd = projs["down_proj"]
            if len({ng, nu, nd}) > 1 or len({zg, zu, zd}) > 1:
                stats["routed_mixed_per_expert_count"] += 1
            raw_e = bg + bu + bd
            stride_e = (raw_e + 4095) & ~4095
            slab_bytes += stride_e
        if slab_bytes > 0xFFFFFFFF:
            errors.append(
                f"Fail-closed: layer {layer_id} MoE slab {slab_bytes} B exceeds uint32 4 GiB offset limit"
            )
        stats["routed_max_layer_slab_bytes"] = max(stats["routed_max_layer_slab_bytes"], slab_bytes)

    return {"ok": len(errors) == 0, "errors": errors, "warnings": warnings, "stats": stats}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate a KroQ v4 / v3.1 checkpoint directory against the runtime ABI.")
    ap.add_argument("checkpoint_dir", type=Path, help="Path to safetensors checkpoint directory")
    ap.add_argument("--strict-v4", action="store_true", help="Require v4 INT8-g32 HC, INT8-row embed_tokens, and canonical n16")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON report")
    args = ap.parse_args(argv)

    res = verify_checkpoint(args.checkpoint_dir, strict_v4=args.strict_v4)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        st = res["stats"]
        verdict = "PASS" if res["ok"] else "FAIL"
        print(f"[xe_kroq_v4_abi_check] {verdict}: {st['checkpoint']}")
        print(
            f"  HC: {st['hc_i8_g32_modules']} INT8-g32, {st['hc_bf16_modules']} BF16 | "
            f"embed_tokens: {st['embed_tokens_format']}"
        )
        print(
            f"  Routed MoE: {st['routed_expert_layers']} layers, {st['routed_expert_projections']} projs, "
            f"{st['routed_mixed_per_expert_count']} mixed-per-expert, "
            f"{st['routed_exact_fp16_proj_count']} Exact-FP16, "
            f"max_layer_slab={st['routed_max_layer_slab_bytes']} B, n16={st['routed_n16_histogram']}"
        )
        for w in res["warnings"][:10]:
            print(f"  WARN: {w}")
        for e in res["errors"][:20]:
            print(f"  ERR : {e}", file=sys.stderr)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
