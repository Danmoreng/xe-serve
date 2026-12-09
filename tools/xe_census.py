#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""
xe_census.py — Unified, fail-closed tensor header census for XeBit safetensors
checkpoints and GGUF files.

Computes one apples-to-apples metric across all formats:
    effective_bpw = 8 * decoder_weight_bytes / decoder_params

Excludes auxiliary/sidecar tensors (MTP draft head, shadow lm_head, host/NVMe
PLE engram tables) from effective_bpw and reports them on separate lines.
Also computes max-fitting context windows across Intel Arc Pro GPU topologies
(1x B50 through 4x B70) with NO artificial 128K cap.
"""
import argparse
import glob
import json
import math
import os
import struct
import sys
from pathlib import Path

# Standard Intel Arc Pro topologies: (name, cards, usable_gib_per_gpu)
# Usable VRAM = nominal - 0.5 GiB driver/system reserve; fit keeps >= 1.25 GiB runtime headroom.
TOPOLOGIES = [
    ("1x B50 (16 GB)",  1, 15.5),
    ("1x B60 (24 GB)",  1, 23.5),
    ("1x B70 (32 GB)",  1, 31.5),
    ("2x B50 (32 GB)",  2, 15.5),
    ("2x B60 (48 GB)",  2, 23.5),
    ("2x B70 (64 GB)",  2, 31.5),
    ("4x B70 (128 GB)", 4, 31.5),
]

# Rung ladder by unified decoder effective bpw
def rung_for_bpw(bpw: float) -> str:
    if bpw < 3.5:
        return "Mini"
    if bpw < 4.5:
        return "Compact"
    if bpw < 5.2:
        return "Standard"
    if bpw < 5.9:
        return "High"
    if bpw < 7.0:
        return "Ultra"
    if bpw < 12.0:
        return "Max"
    return "Native"

# GGUF type table: (name, block_elements, block_bytes)
GGML_TYPES = {
    0:  ("F32",     1,   4),
    1:  ("F16",     1,   2),
    2:  ("Q4_0",   32,  18),
    3:  ("Q4_1",   32,  20),
    6:  ("Q5_0",   32,  22),
    7:  ("Q5_1",   32,  24),
    8:  ("Q8_0",   32,  34),
    9:  ("Q8_1",   32,  36),
    10: ("Q2_K",  256,  84),
    11: ("Q3_K",  256, 110),
    12: ("Q4_K",  256, 144),
    13: ("Q5_K",  256, 176),
    14: ("Q6_K",  256, 210),
    15: ("Q8_K",  256, 292),
    16: ("IQ2_XXS",256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS",256, 98),
    19: ("IQ1_S",  256, 50),
    20: ("IQ4_NL",  32, 18),
    21: ("IQ3_S",  256,110),
    22: ("IQ2_S",  256, 82),
    23: ("IQ4_XS", 256,136),
    24: ("I8",       1,  1),
    25: ("I16",      1,  2),
    26: ("I32",      1,  4),
    27: ("I64",      1,  8),
    28: ("F64",      1,  8),
    29: ("IQ1_M",  256, 56),
    30: ("BF16",     1,  2),
    34: ("TQ1_0",  256, 54),
    35: ("TQ2_0",  256, 66),
    39: ("MXFP4",   32, 17),
}

def classify_tensor(name: str) -> str:
    n = name.lower()
    if "ngram" in n or "engram" in n or "ple_table" in n or "per_layer_embed" in n:
        return "ple_table"
    if n.startswith("model.visual.") or n.startswith("visual.") or "vision_tower" in n:
        return "vision"
    if n.startswith("mtp.") or ".mtp." in n or "nextn" in n:
        return "mtp"
    if "lm_head_draft" in n or "shadow" in n:
        return "shadow_head"
    if "embed_tokens" in n or "token_embd" in n:
        return "embed"
    if n.startswith("lm_head") or n.startswith("output."):
        return "lm_head"
    if "hc_" in n or ".hc." in n or "hyper_connection" in n:
        return "hc"
    if "shared_expert" in n or "_shexp" in n:
        return "shared_expert"
    if "experts" in n or "_exps" in n:
        return "routed_moe"
    if "linear_attn" in n or "self_attn" in n or "ssm_" in n or "attn_" in n:
        return "dense_attn_gdn"
    return "norms_other"

def parse_safetensors_dir(path: Path) -> dict:
    files = sorted(glob.glob(str(path / "*.safetensors")))
    if not files:
        raise RuntimeError(f"No .safetensors files found in {path}")
    cfg = {}
    cfg_p = path / "config.json"
    if cfg_p.exists():
        raw_cfg = json.loads(cfg_p.read_text())
        cfg = raw_cfg.get("text_config", raw_cfg)

    cats = {}
    packed_bases = {}  # base -> {"bits": b, "q_shape": ..., "d_row_shape": ...}
    plain_tensors = []

    for fp in files:
        with open(fp, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            nb = meta["data_offsets"][1] - meta["data_offsets"][0]
            shape = meta["shape"]
            dtype = meta["dtype"]
            cat = classify_tensor(name)
            c = cats.setdefault(cat, {"bytes": 0, "params": 0, "tensors": 0})
            c["bytes"] += nb
            c["tensors"] += 1

            # Detect packed XeBit tensors (*.q_pack / *.u_pack / *.d_row / *.bias_corr / *.i8_weight)
            matched_leaf = None
            for leaf in (".q_pack", ".u_pack", ".d_row", ".bias_corr", ".i8_weight", ".i8_scale"):
                if name.endswith(leaf):
                    base = name[:-len(leaf)]
                    pb = packed_bases.setdefault(base, {"cat": cat})
                    pb[leaf[1:]] = (shape, dtype)
                    matched_leaf = leaf
                    break
            if matched_leaf is not None:
                continue
            if name.endswith((".scales", ".scale", ".d_block", ".zeros", ".qzeros")):
                continue
            if name.endswith((".qweight", ".weight_q")):
                ne = 1
                for d in shape:
                    ne *= d
                if dtype in ("I32", "U32"):
                    ne *= 8
                c["params"] += ne
                continue
            plain_tensors.append((cat, name, shape, dtype))

    for base, pb in packed_bases.items():
        cat = pb["cat"]
        if "q_pack" in pb and "u_pack" in pb and "d_row" in pb:
            qshape, _ = pb["q_pack"]
            ushape, _ = pb["u_pack"]
            dshape, _ = pb["d_row"]
            # XeBit G16 layout: u_pack is [K/64, N] or [E, K/64, N] (each U16 holds 4 x 4-bit G16 micro-scales)
            # q_pack ratio q_dim / u_dim proves bit width: 8 -> 4-bit, 6 -> 3-bit, 4 -> 2-bit
            if len(qshape) == 2 and len(ushape) == 2 and len(dshape) == 1:
                N = dshape[0]
                u_k, q_k = ushape[0], qshape[0]
                if ushape[1] != N or qshape[1] != N or u_k == 0 or (q_k * 2) % u_k != 0:
                    raise RuntimeError(f"Fail-closed: inconsistent 2D XeBit shapes for {base}: q={qshape} u={ushape} d={dshape}")
                ratio = q_k / u_k
                if ratio not in (4.0, 6.0, 8.0):
                    raise RuntimeError(f"Fail-closed: unknown XeBit q/u ratio {ratio} for {base}")
                K = u_k * 64
                cats[cat]["params"] += N * K
            elif len(qshape) == 3 and len(ushape) == 3 and len(dshape) == 2:
                E, N = dshape
                u_k, q_k = ushape[1], qshape[1]
                if qshape[0] != E or ushape[0] != E or qshape[2] != N or ushape[2] != N or u_k == 0:
                    raise RuntimeError(f"Fail-closed: inconsistent 3D XeBit shapes for {base}: q={qshape} u={ushape} d={dshape}")
                ratio = q_k / u_k
                if ratio not in (4.0, 6.0, 8.0):
                    raise RuntimeError(f"Fail-closed: unknown XeBit q/u ratio {ratio} for {base}")
                K = u_k * 64
                cats[cat]["params"] += E * N * K
            else:
                raise RuntimeError(f"Fail-closed: unsupported XeBit rank for {base}: q={qshape} u={ushape} d={dshape}")
        elif "i8_weight" in pb:
            wshape, _ = pb["i8_weight"]
            ne = 1
            for d in wshape:
                ne *= d
            cats[cat]["params"] += ne
        else:
            raise RuntimeError(f"Fail-closed: unrecognized XeBit tensor group {base}: {list(pb.keys())}")

    for cat, name, shape, dtype in plain_tensors:
        ne = 1
        for d in shape:
            ne *= d
        cats[cat]["params"] += ne

    return {"format": "safetensors", "path": str(path), "config": cfg, "categories": cats}

def _gguf_read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")

def _gguf_skip_val(f, vtype):
    fixed = {0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8}
    if vtype in fixed:
        f.seek(fixed[vtype], 1)
    elif vtype == 8:
        _gguf_read_str(f)
    elif vtype == 9:
        et = struct.unpack("<I", f.read(4))[0]
        cnt = struct.unpack("<Q", f.read(8))[0]
        for _ in range(cnt):
            _gguf_skip_val(f, et)
    else:
        raise RuntimeError(f"Fail-closed: unknown GGUF metadata type {vtype}")

def parse_gguf(path: Path) -> dict:
    cats = {}
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise RuntimeError(f"Fail-closed: {path} is not GGUF (magic={magic!r})")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        for _ in range(n_kv):
            _gguf_read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            _gguf_skip_val(f, vt)
        for _ in range(n_tensors):
            name = _gguf_read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tcode = struct.unpack("<I", f.read(4))[0]
            _off = struct.unpack("<Q", f.read(8))[0]
            if tcode not in GGML_TYPES:
                raise RuntimeError(f"Fail-closed: unknown GGML tensor type {tcode} on {name}")
            _, blk_e, blk_b = GGML_TYPES[tcode]
            ne = 1
            for d in dims:
                ne *= d
            nb = (ne // blk_e) * blk_b
            cat = classify_tensor(name)
            c = cats.setdefault(cat, {"bytes": 0, "params": 0, "tensors": 0})
            c["bytes"] += nb
            c["params"] += ne
            c["tensors"] += 1
    return {"format": "gguf", "path": str(path), "config": {}, "categories": cats}

def estimate_kv_bytes_per_tok(cfg: dict, tp: int, int8_kv: bool = False) -> tuple[int, int]:
    """Return (kv_bytes_per_tok_per_gpu, max_pos) from config.json."""
    max_pos = int(cfg.get("max_position_embeddings", 262144))
    hkv = int(cfg.get("num_key_value_heads", 2))
    hd = int(cfg.get("head_dim", 256))
    lt = cfg.get("layer_types")
    if isinstance(lt, list) and lt:
        n_qsa = sum(1 for x in lt if x == "full_attention")
        has_qsa_idx = True  # Qwen4 QSA indexer pool
    else:
        n_qsa = int(cfg.get("num_hidden_layers", 32))
        has_qsa_idx = False
    kv_elem = 1 if int8_kv else 2
    hkv_local = max(1, hkv // tp)
    idx_b = 64 if has_qsa_idx else 0
    per_layer = 2 * hkv_local * hd * kv_elem + idx_b
    # Add 1 full MTP layer on rank 0 for Qwen4-class hybrid models
    mtp_b = (2 * hkv * hd * kv_elem + idx_b) if has_qsa_idx else 0
    return n_qsa * per_layer + mtp_b, max_pos

def round_context(raw_toks: int, max_pos: int) -> int:
    toks = min(raw_toks, max_pos)
    if toks < 16384:
        return 0
    if toks >= 1048576:
        return 1048576
    # Snap down to clean 64K / 32K increments so defaults are generous & never artificially capped at 128K
    step = 65536 if toks >= 131072 else 32768
    return (toks // step) * step

def fmt_ctx(toks: int) -> str:
    if toks <= 0:
        return "-"
    if toks == 1048576:
        return "1M"
    return f"{toks // 1024}K"

def compute_fit_table(weight_bytes_1gpu: int, cfg: dict, int8_kv: bool = False) -> list[dict]:
    rows = []
    w_gib = weight_bytes_1gpu / (1024 ** 3)
    for label, cards, usable in TOPOLOGIES:
        # TP sharding leaves ~4% replicated overhead (norms/embed/small scratch)
        w_per_gpu = w_gib if cards == 1 else (w_gib * (1.0 / cards + 0.025))
        headroom = 1.25  # workspace + DFlash/MTP scratch
        avail_kv_gib = usable - w_per_gpu - headroom
        bpt, max_pos = estimate_kv_bytes_per_tok(cfg, cards, int8_kv=int8_kv)
        max_ctx = 0
        if avail_kv_gib > 0 and bpt > 0:
            raw_toks = int((avail_kv_gib * (1024 ** 3)) // bpt)
            max_ctx = round_context(raw_toks, max_pos)
        rows.append({
            "topology": label,
            "cards": cards,
            "weights_gib_per_gpu": round(w_per_gpu, 2),
            "avail_kv_gib_per_gpu": round(max(0.0, avail_kv_gib), 2),
            "max_context": max_ctx,
            "max_context_label": fmt_ctx(max_ctx),
        })
    return rows

def main():
    ap = argparse.ArgumentParser(description="Unified safetensors/GGUF effective-bpw census & max-context fit calculator")
    ap.add_argument("target", help="Path to safetensors checkpoint dir or .gguf file")
    ap.add_argument("--int8-runtime-head", action="store_true", help="Account for runtime INT8 lm_head & HC quantization in VRAM fit")
    ap.add_argument("--int8-kv", action="store_true", help="Compute fit table with INT8 KV cache instead of BF16 KV")
    ap.add_argument("--json", action="store_true", help="Output machine-readable JSON (xe-serve.tier.json format)")
    args = ap.parse_args()

    p = Path(args.target)
    info = parse_gguf(p) if p.is_file() and p.suffix == ".gguf" else parse_safetensors_dir(p)
    cats = info["categories"]

    aux_cats = {"mtp", "shadow_head", "ple_table", "vision"}
    dec_bytes = sum(v["bytes"] for k, v in cats.items() if k not in aux_cats)
    dec_params = sum(v["params"] for k, v in cats.items() if k not in aux_cats)
    eff_bpw = (8.0 * dec_bytes / dec_params) if dec_params else 0.0
    rung = rung_for_bpw(eff_bpw)

    # GPU VRAM weights estimate (exclude host PLE; include MTP/shadow if present)
    gpu_bytes = sum(v["bytes"] for k, v in cats.items() if k != "ple_table")
    if args.int8_runtime_head:
        gpu_bytes -= int(cats.get("lm_head", {}).get("bytes", 0) * 0.5)
        gpu_bytes -= int(cats.get("hc", {}).get("bytes", 0) * 0.5)

    fit_bf16 = compute_fit_table(gpu_bytes, info["config"], int8_kv=False)
    fit_i8kv = compute_fit_table(gpu_bytes, info["config"], int8_kv=True)

    out = {
        "schema": "xe-serve.tier.v1",
        "path": info["path"],
        "format": info["format"],
        "decoder_params": dec_params,
        "decoder_bytes": dec_bytes,
        "decoder_gib": round(dec_bytes / (1024 ** 3), 3),
        "effective_bpw": round(eff_bpw, 3),
        "tier_bpw_label": f"XeBit{eff_bpw:.1f}",
        "rung": rung,
        "gpu_resident_gib": round(gpu_bytes / (1024 ** 3), 3),
        "sidecars_gib": {k: round(cats[k]["bytes"] / (1024 ** 3), 3) for k in sorted(aux_cats) if k in cats},
        "categories": {k: {"gib": round(v["bytes"] / (1024 ** 3), 3), "params_b": round(v["params"] / 1e9, 4), "tensors": v["tensors"]} for k, v in sorted(cats.items())},
        "fit_bf16_kv": fit_bf16,
        "fit_int8_kv": fit_i8kv,
    }

    if args.json:
        print(json.dumps(out, indent=2))
        return

    print(f"=== xe_census: {Path(info['path']).name} ({info['format']}) ===")
    print(f"Decoder : {dec_params / 1e9:.4f} B params | {dec_bytes / 1024**3:.3f} GiB | {eff_bpw:.3f} eff bpw -> {out['tier_bpw_label']} ({rung})")
    print(f"GPU tot : {gpu_bytes / 1024**3:.3f} GiB (incl. MTP/shadow, excl. host PLE)")
    if out["sidecars_gib"]:
        sc_str = ", ".join(f"{k}={v:.3f} GiB" for k, v in out["sidecars_gib"].items())
        print(f"Sidecars: {sc_str}")
    print("\nBreakdown:")
    for k, v in out["categories"].items():
        bpw_k = (8.0 * cats[k]["bytes"] / cats[k]["params"]) if cats[k]["params"] else 0.0
        print(f"  {k:16s} {v['gib']:7.3f} GiB  ({v['params_b']:7.4f} B params, {bpw_k:5.2f} bpw, {v['tensors']:4d} tensors)")
    print("\nMax-Fitting Context Defaults (NO 128K cap):")
    fit_sel = fit_i8kv if args.int8_kv else fit_bf16
    kv_tag = "INT8 KV" if args.int8_kv else "BF16 KV"
    for r, ri in zip(fit_bf16, fit_i8kv):
        print(f"  {r['topology']:16s} weights~{r['weights_gib_per_gpu']:5.2f} GiB/GPU | BF16 KV max: {r['max_context_label']:>4s} | INT8 KV max: {ri['max_context_label']:>4s}")

if __name__ == "__main__":
    main()
