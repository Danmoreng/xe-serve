#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Export Qwen3.5 dense BF16 weights to native text-only XeBit4 or W4/W8."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from cut_xebit_tiers import quant_i8_had128

from quantize_qwen4_xebit import (
    HAD_BLOCK,
    HAD_SEED,
    ShardReader,
    make_hadamard,
    pack_xebit4_batch,
    rotate_had_noperm,
    rtn_g16_solve,
    signs_for_k,
    unpack_xebit4_batch,
)


def text_tensor_names(cfg, prefix):
    h = cfg["hidden_size"]
    i = cfg["intermediate_size"]
    d = cfg["head_dim"]
    q = cfg["num_attention_heads"] * d
    kv = cfg["num_key_value_heads"] * d
    k = cfg["linear_num_key_heads"] * cfg["linear_key_head_dim"]
    v = cfg["linear_num_value_heads"] * cfg["linear_value_head_dim"]
    vh = cfg["linear_num_value_heads"]
    for layer, kind in enumerate(cfg["layer_types"]):
        layer_prefix = f"{prefix}.layers.{layer}"
        shapes = {"mlp.gate_proj": (i, h), "mlp.up_proj": (i, h), "mlp.down_proj": (h, i)}
        if kind == "linear_attention":
            shapes.update({
                "linear_attn.in_proj_qkv": (2 * k + v, h),
                "linear_attn.in_proj_z": (v, h),
                "linear_attn.in_proj_a": (vh, h),
                "linear_attn.in_proj_b": (vh, h),
                "linear_attn.out_proj": (h, v),
            })
        elif kind == "full_attention":
            shapes.update({
                "self_attn.q_proj": (2 * q, h),
                "self_attn.k_proj": (kv, h),
                "self_attn.v_proj": (kv, h),
                "self_attn.o_proj": (h, q),
            })
        else:
            raise ValueError(f"Unknown attention type {kind!r}")
        yield layer_prefix, shapes


def pack_linear(w, signs, batch_rows):
    n, k = w.shape
    quants = torch.empty((n, k), dtype=torch.uint8)
    scales = torch.empty((n, k // 16), dtype=torch.uint8)
    rows = torch.empty(n, dtype=torch.float32)
    for begin in range(0, n, batch_rows):
        end = min(begin + batch_rows, n)
        rotated = rotate_had_noperm(w[begin:end].to(signs.device), signs)
        d, q, u, _ = rtn_g16_solve(rotated, 4)
        quants[begin:end] = q.cpu()
        scales[begin:end] = u.cpu()
        rows[begin:end] = d.cpu()

    if not torch.all(torch.isfinite(rows) & (rows > 0)):
        raise ValueError("Invalid row scale in quantizer output")
    q_pack, u_pack = pack_xebit4_batch(quants.unsqueeze(0), scales.unsqueeze(0))
    unpacked = unpack_xebit4_batch(q_pack, u_pack)[0]
    expected = ((quants.to(torch.int16).reshape(n, -1, 16) - 8)
                * (scales.to(torch.int16).unsqueeze(-1) + 1)).reshape(n, k).to(torch.int8)
    if not torch.equal(unpacked, expected):
        raise ValueError("XeBit4 pack/unpack round trip failed")
    return {"q_pack": q_pack[0], "u_pack": u_pack[0].view(torch.int16), "d_row": rows}


def pack_embeddings(weight, batch_rows):
    quant = torch.empty_like(weight, dtype=torch.int8)
    scales = torch.empty(weight.shape[0], dtype=torch.float32)
    for start in range(0, weight.shape[0], batch_rows):
        rows = weight[start:start + batch_rows].float()
        scale = rows.abs().amax(dim=1).clamp_min(1e-12) / 127
        quant[start:start + len(rows)] = (rows / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
        scales[start:start + len(rows)] = scale
    return {"embed_tokens.i8_weight": quant, "embed_tokens.i8_scale": scales}


def export_mtp(reader, destination):
    required = {
        "fc.weight", "norm.weight", "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight",
        "layers.0.input_layernorm.weight", "layers.0.post_attention_layernorm.weight",
        *(f"layers.0.self_attn.{name}.weight" for name in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")),
        *(f"layers.0.mlp.{name}_proj.weight" for name in ("gate", "up", "down")),
    }
    names = {name for name in reader.wmap if name.startswith("mtp.")}
    if names != {f"mtp.{name}" for name in required}:
        raise ValueError("Expected the native one-layer Qwen3.5 MTP tensor set")
    tensors = {name: reader.get(name) for name in sorted(names)}
    if any(tensor.dtype != torch.bfloat16 for tensor in tensors.values()):
        raise ValueError("Expected BF16 native MTP weights")
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temp:
        staged = Path(temp) / destination.name
        save_file(tensors, staged, metadata={"format": "pt"})
        staged_tensors = load_file(staged)
        if any(not torch.equal(tensor, staged_tensors[name]) for name, tensor in tensors.items()):
            raise ValueError("MTP export round trip differs from the original weights")
        staged.rename(destination)


@torch.inference_mode()
def export(src, dest, device, batch_rows, mixed, mtp_output):
    cfg = json.loads((src / "config.json").read_text())
    tc = cfg["text_config"]
    if (cfg["model_type"] != "qwen3_5" or tc["model_type"] != "qwen3_5_text"
            or not tc["tie_word_embeddings"] or "quantization_config" in cfg
            or len(tc["layer_types"]) != tc["num_hidden_layers"]):
        raise ValueError("Expected unquantized tied-head Qwen3.5 dense checkpoint")
    if mixed and (tc["hidden_size"], tc["num_hidden_layers"], tc["layer_types"].count("full_attention")) != (2560, 32, 8):
        raise ValueError("The mixed W4/W8 recipe requires Qwen3.5-4B")
    device = torch.device(device)
    reader = ShardReader(src)
    h128 = make_hadamard(HAD_BLOCK, device) if mixed else None
    prefix = "model.language_model"
    embed = reader.get(f"{prefix}.embed_tokens.weight")
    if embed.dtype != torch.bfloat16 or tuple(embed.shape) != (tc["vocab_size"], tc["hidden_size"]):
        raise ValueError("Unexpected tied embedding dtype/shape")

    signs_by_k = {}
    manifest = {}
    weight_map = {}
    tail = pack_embeddings(embed, batch_rows) if mixed else {"embed_tokens.weight": embed}
    tail["norm.weight"] = reader.get(f"{prefix}.norm.weight")

    def write_shard(stage, filename, tensors):
        save_file(tensors, str(stage / filename), metadata={"format": "pt"})
        for key in tensors:
            weight_map[key] = filename

    with tempfile.TemporaryDirectory(prefix=f".{dest.name}-", dir=dest.parent) as temp:
        stage = Path(temp)
        write_shard(stage, "model-embeddings.safetensors", {f"model.{k}": t for k, t in tail.items()})
        for layer, (layer_prefix, shapes) in enumerate(text_tensor_names(tc, prefix)):
            output_prefix = f"model.layers.{layer}"
            tensors = {}
            source_keys = {key for key in reader.wmap if key.startswith(layer_prefix + ".")}
            for module, (n, k) in shapes.items():
                key = f"{layer_prefix}.{module}.weight"
                source_keys.remove(key)
                w = reader.get(key)
                if tuple(w.shape) != (n, k) or w.dtype != torch.bfloat16 or k % HAD_BLOCK or n % 16:
                    raise ValueError(f"Incompatible projection {key}: {w.shape}, {w.dtype}")
                if k not in signs_by_k:
                    signs_by_k[k] = signs_for_k(k).to(device)
                if mixed and module == "self_attn.o_proj":
                    q, scale = quant_i8_had128(w, signs_by_k, h128, device)
                    packed = {"i8_weight": q, "i8_scale": scale}
                    bits = 8
                else:
                    packed = pack_linear(w, signs_by_k[k], batch_rows)
                    bits = 4
                for suffix, value in packed.items():
                    tensors[f"{output_prefix}.{module}.{suffix}"] = value
                meta = {"shape": [n, k], "had_block": HAD_BLOCK}
                if mixed:
                    meta["bits"] = bits
                manifest[f"layers.{layer}.{module}"] = meta
            for key in sorted(source_keys):
                value = reader.get(key)
                if value.ndim >= 2 and not key.endswith(".linear_attn.conv1d.weight"):
                    raise ValueError(f"Unknown unquantized text tensor {key}")
                tensors[output_prefix + key[len(layer_prefix):]] = value
            write_shard(stage, f"model-layer-{layer:02d}.safetensors", tensors)
            print(f"Layer {layer + 1}/{tc['num_hidden_layers']} exported", flush=True)

        text = dict(tc)
        text["architectures"] = ["Qwen3_5ForCausalLM"]
        text["mtp_num_hidden_layers"] = 0
        text["quantization_config"] = {
            "quant_method": "hf_int4_g16",
            "layout": "xe2_dpas_native_v1",
            "format_version": "hf_int4_g16/2",
            "rotation": "Had128NoPerm",
            "group_size": 16,
            "had_seed": HAD_SEED,
            "sign_sha256_by_k": {
                str(k): hashlib.sha256(s.cpu().numpy().tobytes()).hexdigest() for k, s in signs_by_k.items()
            },
            "quantized_modules": manifest,
        }
        if mixed:
            text["quantization_config"].update(
                quant_method="xebit", layout="q3_xebit4_w8_had128_v1",
                format_version="q3_xebit4_w8_had128/1", xebit_tier="XeBit4.9-local",
                embedding_storage="int8_row",
            )
        (stage / "config.json").write_text(json.dumps(text, indent=2) + "\n")
        (stage / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}, indent=2) + "\n")
        for file in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "LICENSE"):
            shutil.copyfile(src / file, stage / file)
        if mtp_output:
            export_mtp(reader, mtp_output)
        stage.rename(dest)
    reader.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-rows", type=int, default=256)
    parser.add_argument("--mixed-w4-w8", action="store_true", help="Use the mixed Qwen3.5-4B recipe")
    parser.add_argument("--mtp-output", type=Path, help="Export the optional original BF16 MTP sidecar")
    args = parser.parse_args()
    if args.dest.exists() or args.batch_rows < 1:
        parser.error("need a new destination and positive --batch-rows")
    if args.mtp_output and (args.mtp_output.exists() or args.mtp_output.resolve() == args.dest.resolve()):
        parser.error("MTP output must be a separate new file")
    export(args.src, args.dest, args.device, args.batch_rows, args.mixed_w4_w8, args.mtp_output)


if __name__ == "__main__":
    main()
