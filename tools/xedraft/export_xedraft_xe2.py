#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Export a trained XeDraft checkpoint (train_xedraft.py) to an xe-serve drafter directory.

    python3 tools/xedraft/export_xedraft_xe2.py runs/xedraft/xedraft.pt out/XeDraft-Qwen4-35B-A3B
    python3 tools/xedraft/export_xedraft_xe2.py --check out/XeDraft-Qwen4-35B-A3B

Writes:
    model.safetensors       BF16 weights (per-depth temperatures in F32); no target tensor is copied: the head
                            reads the target's lm_head rows in place through the vocab map
    config.json             model fields + the strict `xedraft_config` block (format_version 1)
    dflash_vocab_map.i32    the compact vocab map the drafter was trained with (raw little-endian int32,
                            the same format --dflash-vocab-map reads); its SHA-256 is in the config

`load_exported` (and --check) validates the directory fail-closed: exact config keys and types, exact tensor
names, shapes and dtypes, and the vocab map digest. The xe-serve engine does not load XeDraft yet; this module
fixes the on-disk contract the engine loader will implement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from xedraft_model import XeDraftConfig, XeDraftError, XeDraftModel  # noqa: E402

FORMAT_VERSION = 1
WEIGHTS = "model.safetensors"
VOCAB_MAP = "dflash_vocab_map.i32"

# xedraft_config: key -> type. Exactly these keys; anything else fails closed.
XEDRAFT_SCHEMA = {
    "format_version": int, "block_size": int, "injection_rank": int, "injection_transfer": str,
    "compact_vocab_size": int, "target_vocab_size": int, "num_target_layers": int, "target_layer_ids": list,
    "hint_max_len": int, "in_place_lm_head": bool, "other_bucket": bool, "context_window": int,
    "confidence_temperature": str, "vocab_map_file": str, "vocab_map_sha256": str,
}
TOP_SCHEMA = {
    "architectures": list, "model_type": str, "torch_dtype": str, "hidden_size": int, "intermediate_size": int,
    "num_hidden_layers": int, "num_attention_heads": int, "num_key_value_heads": int, "head_dim": int,
    "rms_norm_eps": float, "rope_theta": float, "vocab_size": int, "xedraft_config": dict,
}


def tensor_names(model: XeDraftModel) -> dict:
    """Exported name -> state_dict key. Names follow the HF / DFlash-2 layout the engine already parses."""
    m = {"fc.weight": "fc.weight", "hidden_norm.weight": "hidden_norm.weight",
         "slot_embed.hint_gate": "hint_gate", "slot_embed.hint_len_embed": "hint_len_embed",
         "slot_embed.mask_embed": "mask_embed", "norm.weight": "norm.weight",
         "other_head.weight": "other_head.weight", "confidence.temperature": "log_temp"}
    per = {"input_layernorm.weight": "input_layernorm.weight",
           "self_attn.q_proj.weight": "q_proj.weight", "self_attn.k_proj.weight": "k_proj.weight",
           "self_attn.v_proj.weight": "v_proj.weight", "self_attn.o_proj.weight": "o_proj.weight",
           "self_attn.q_norm.weight": "q_norm.weight", "self_attn.k_norm.weight": "k_norm.weight",
           "post_attention_layernorm.weight": "post_attention_layernorm.weight",
           "mlp.gate_proj.weight": "gate_proj.weight", "mlp.up_proj.weight": "up_proj.weight",
           "mlp.down_proj.weight": "down_proj.weight",
           "injection.down.weight": "injection.down.weight", "injection.up.weight": "injection.up.weight",
           "injection.gate": "injection.gate"}
    for l in range(model.cfg.num_layers):
        for k, v in per.items():
            m[f"layers.{l}.{k}"] = f"layers.{l}.{v}"
    return m


def build_config(cfg: XeDraftConfig, vocab_sha: str) -> dict:
    return {
        "architectures": ["XeDraftModel"], "model_type": "xedraft", "torch_dtype": "bfloat16",
        "hidden_size": cfg.hidden_size, "intermediate_size": cfg.intermediate_size,
        "num_hidden_layers": cfg.num_layers, "num_attention_heads": cfg.num_heads,
        "num_key_value_heads": cfg.num_kv_heads, "head_dim": cfg.head_dim,
        "rms_norm_eps": float(cfg.rms_norm_eps), "rope_theta": float(cfg.rope_theta),
        "vocab_size": cfg.target_vocab_size,
        "xedraft_config": {
            "format_version": FORMAT_VERSION, "block_size": cfg.block_size, "injection_rank": cfg.injection_rank,
            "injection_transfer": "low_rank", "compact_vocab_size": cfg.compact_vocab_size,
            "target_vocab_size": cfg.target_vocab_size, "num_target_layers": cfg.target_num_layers,
            "target_layer_ids": list(cfg.target_layer_ids), "hint_max_len": cfg.hint_max_len,
            "in_place_lm_head": True, "other_bucket": True, "context_window": cfg.context_window,
            "confidence_temperature": "per_depth", "vocab_map_file": VOCAB_MAP, "vocab_map_sha256": vocab_sha,
        },
    }


def _check_types(d: dict, schema: dict, where: str):
    if set(d) != set(schema):
        raise XeDraftError(f"{where}: keys differ from the schema (missing {sorted(set(schema) - set(d))}, "
                           f"unknown {sorted(set(d) - set(schema))})")
    for k, t in schema.items():
        v = d[k]
        ok = isinstance(v, t) and not (t is int and isinstance(v, bool))
        if t is float:
            ok = isinstance(v, (int, float)) and not isinstance(v, bool)
        if not ok:
            raise XeDraftError(f"{where}.{k}: expected {t.__name__}, got {type(v).__name__}")


def parse_config(raw: dict) -> XeDraftConfig:
    """Strict config.json -> XeDraftConfig. Every fixed field must hold its one supported value."""
    _check_types(raw, TOP_SCHEMA, "config")
    xc = raw["xedraft_config"]
    _check_types(xc, XEDRAFT_SCHEMA, "xedraft_config")
    fixed = {("config", "architectures"): (raw["architectures"], ["XeDraftModel"]),
             ("config", "model_type"): (raw["model_type"], "xedraft"),
             ("config", "torch_dtype"): (raw["torch_dtype"], "bfloat16"),
             ("xedraft_config", "format_version"): (xc["format_version"], FORMAT_VERSION),
             ("xedraft_config", "injection_transfer"): (xc["injection_transfer"], "low_rank"),
             ("xedraft_config", "in_place_lm_head"): (xc["in_place_lm_head"], True),
             ("xedraft_config", "other_bucket"): (xc["other_bucket"], True),
             ("xedraft_config", "confidence_temperature"): (xc["confidence_temperature"], "per_depth"),
             ("xedraft_config", "vocab_map_file"): (xc["vocab_map_file"], VOCAB_MAP)}
    for (where, k), (got, want) in fixed.items():
        if got != want:
            raise XeDraftError(f"{where}.{k} = {got!r}, only {want!r} is supported")
    if raw["vocab_size"] != xc["target_vocab_size"]:
        raise XeDraftError("vocab_size != xedraft_config.target_vocab_size")
    if not all(isinstance(x, int) and not isinstance(x, bool) for x in xc["target_layer_ids"]):
        raise XeDraftError("target_layer_ids must be integers")
    return XeDraftConfig(
        hidden_size=raw["hidden_size"], num_layers=raw["num_hidden_layers"], num_heads=raw["num_attention_heads"],
        num_kv_heads=raw["num_key_value_heads"], head_dim=raw["head_dim"],
        intermediate_size=raw["intermediate_size"], block_size=xc["block_size"],
        injection_rank=xc["injection_rank"], hint_max_len=xc["hint_max_len"],
        compact_vocab_size=xc["compact_vocab_size"], target_vocab_size=xc["target_vocab_size"],
        target_num_layers=xc["num_target_layers"], target_layer_ids=tuple(xc["target_layer_ids"]),
        context_window=xc["context_window"], rms_norm_eps=float(raw["rms_norm_eps"]),
        rope_theta=float(raw["rope_theta"])).validate()


def export_checkpoint(ckpt_path, out_dir) -> Path:
    from train_xedraft import load_checkpoint   # sibling module; imported here to keep the loader torch-light
    model, vocab_map, _ = load_checkpoint(ckpt_path)
    cfg = model.cfg
    if vocab_map.numel() != cfg.compact_vocab_size:
        raise XeDraftError("checkpoint vocab map length != compact_vocab_size")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sd = model.state_dict()
    tensors = {}
    for name, key in tensor_names(model).items():
        t = sd[key].detach().float()
        tensors[name] = (t.exp() if key == "log_temp" else t.to(torch.bfloat16)).contiguous()
    if len(tensors) != len(sd):
        raise XeDraftError(f"export covers {len(tensors)} of {len(sd)} state_dict entries")
    vm_bytes = vocab_map.to(torch.int32).numpy().astype("<i4").tobytes()
    (out / VOCAB_MAP).write_bytes(vm_bytes)
    save_file(tensors, str(out / WEIGHTS), metadata={"format": "xedraft", "format_version": str(FORMAT_VERSION)})
    cfg_json = build_config(cfg, hashlib.sha256(vm_bytes).hexdigest())
    tmp = out / "config.json.tmp"
    tmp.write_text(json.dumps(cfg_json, indent=2) + "\n")
    os.replace(tmp, out / "config.json")
    return out


def load_exported(export_dir):
    """Validate an exported directory and rebuild the model. Returns (model, cfg, vocab_map)."""
    d = Path(export_dir)
    cfg = parse_config(json.loads((d / "config.json").read_text()))
    xc = json.loads((d / "config.json").read_text())["xedraft_config"]
    vm_bytes = (d / VOCAB_MAP).read_bytes()
    if hashlib.sha256(vm_bytes).hexdigest() != xc["vocab_map_sha256"]:
        raise XeDraftError(f"{VOCAB_MAP} digest does not match config.json")
    vocab_map = torch.from_numpy(np.frombuffer(vm_bytes, dtype="<i4").astype(np.int64))
    if vocab_map.numel() != cfg.compact_vocab_size:
        raise XeDraftError(f"{VOCAB_MAP} holds {vocab_map.numel()} ids, config says {cfg.compact_vocab_size}")
    if int(vocab_map.min()) < 0 or int(vocab_map.max()) >= cfg.target_vocab_size or \
            torch.unique(vocab_map).numel() != vocab_map.numel():
        raise XeDraftError(f"{VOCAB_MAP} ids must be distinct and in [0, {cfg.target_vocab_size})")
    model = XeDraftModel(cfg)
    sd = model.state_dict()
    names = tensor_names(model)
    with safe_open(str(d / WEIGHTS), framework="pt") as f:
        keys = set(f.keys())
        if keys != set(names):
            raise XeDraftError(f"tensor census: missing {sorted(set(names) - keys)[:5]}, "
                               f"unknown {sorted(keys - set(names))[:5]}")
        new = {}
        for name, key in names.items():
            t = f.get_tensor(name)
            want_dtype = torch.float32 if key == "log_temp" else torch.bfloat16
            if t.dtype != want_dtype or tuple(t.shape) != tuple(sd[key].shape):
                raise XeDraftError(f"{name}: {t.dtype} {tuple(t.shape)}, expected {want_dtype} {tuple(sd[key].shape)}")
            if key == "log_temp":
                if not bool((t > 0).all()) or not bool(torch.isfinite(t).all()):
                    raise XeDraftError("confidence.temperature must be finite and > 0")
                t = t.log()
            new[key] = t.float()
    model.load_state_dict(new, strict=True)
    return model, cfg, vocab_map


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="CKPT OUT_DIR, or with --check: EXPORT_DIR")
    ap.add_argument("--check", action="store_true", help="validate an exported directory only")
    args = ap.parse_args(argv)
    if args.check:
        if len(args.paths) != 1:
            ap.error("--check takes one directory")
        _, cfg, vm = load_exported(args.paths[0])
        print(f"OK {args.paths[0]}: {cfg.num_layers} layers, block {cfg.block_size}, compact vocab {vm.numel()}")
        return 0
    if len(args.paths) != 2:
        ap.error("need CKPT and OUT_DIR")
    out = export_checkpoint(*args.paths)
    load_exported(out)
    print(f"exported {args.paths[0]} -> {out}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except XeDraftError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)
