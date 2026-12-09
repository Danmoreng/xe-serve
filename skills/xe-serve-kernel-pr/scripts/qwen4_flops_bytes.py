#!/usr/bin/env python3
"""Per-shape FLOPs and weight-bytes calculator for Qwen4-35B-A3B style checkpoints.

Reads `config.json` (`text_config`) and lists every weight matmul the engine runs per token, with the
shapes taken from `Q4LayerWeights` in `src/qwen4_model.hpp`. Use it to turn a measured time into achieved
TOPS and GB/s instead of doing the arithmetic by hand.

    qwen4_flops_bytes.py CONFIG --mode prefill --tokens 8192 --only dense [--time-ms T --peak-tops P]
    qwen4_flops_bytes.py CONFIG --mode decode --rows 1 --dense-bits 8 --expert-bits 4.9 \
        [--lm-head-bits 16] [--time-ms T --peak-gbs B]

Rules:
  * Peaks are never defaulted. Pass the ones you can cite (see references/ceilings.md and
    scripts/b70_ceiling.py in the intel-xpu skill).
  * Bits per weight are never defaulted. Pass effective bits including scales (the `effective_bpw` of
    `xe-serve inspect CHECKPOINT --json`, or tools/xe_census.py). A group without bits prints `n/a` bytes.
  * Counted: weight matmuls only. Not counted: attention scores and value reads, GDN recurrence, norms,
    hyper-connection glue, PLE, MTP head, vision tower, LoRA, FWHT rotations, KV cache traffic, activations.
  * Prefill bytes count every weight once per pass (all experts touched; true for large chunks).
  * Decode expert bytes assume uniform routing: distinct experts per layer = E * (1 - (1 - k/E) ** rows).
    Real routing repeats experts more, so this is an upper bound on routed-expert bytes.
"""
import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

TEXT_MODEL_TYPE = "qwen4_moe_text"
LAYER_TYPES = ("linear_attention", "full_attention")
REQUIRED = (
    "hidden_size", "num_hidden_layers", "layer_types", "num_attention_heads", "num_key_value_heads",
    "head_dim", "linear_num_key_heads", "linear_key_head_dim", "linear_num_value_heads",
    "linear_value_head_dim", "indexer_n_heads", "indexer_kv_heads", "indexer_head_dim", "num_experts",
    "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size", "vocab_size",
)
BF16_BITS = 16.0


@dataclass(frozen=True)
class Matmul:
    name: str
    group: str       # dense | small_bf16 | router | experts | lm_head
    k: int           # input width
    n: int           # output width
    layers: int      # layers that run it
    per_token: int   # copies per token (routed experts: top_k)
    pool: int        # distinct weight copies per layer (routed experts: num_experts), else 1

    @property
    def macs_per_token(self):
        return self.k * self.n * self.layers * self.per_token

    @property
    def params(self):
        return self.k * self.n * self.layers * self.pool


def load_geometry(config_path):
    """Return the list of Matmul for one config.json. Fails closed on anything unknown."""
    cfg = json.loads(Path(config_path).read_text())
    text = cfg.get("text_config")
    if not isinstance(text, dict) or text.get("model_type") != TEXT_MODEL_TYPE:
        raise ValueError(f"{config_path}: text_config.model_type must be '{TEXT_MODEL_TYPE}'")
    missing = [k for k in REQUIRED if k not in text]
    if missing:
        raise ValueError(f"{config_path}: text_config lacks {missing}")
    types = text["layer_types"]
    if len(types) != text["num_hidden_layers"]:
        raise ValueError(f"layer_types has {len(types)} entries, num_hidden_layers is {text['num_hidden_layers']}")
    unknown = sorted(set(types) - set(LAYER_TYPES))
    if unknown:
        raise ValueError(f"unknown layer_types {unknown}")
    n_lin, n_full = types.count("linear_attention"), types.count("full_attention")

    h = text["hidden_size"]
    q_dim = text["num_attention_heads"] * text["head_dim"]
    kv_dim = text["num_key_value_heads"] * text["head_dim"]
    gdn_k = text["linear_num_key_heads"] * text["linear_key_head_dim"]
    gdn_v = text["linear_num_value_heads"] * text["linear_value_head_dim"]
    idx_qk = (text["indexer_n_heads"] + text["indexer_kv_heads"]) * text["indexer_head_dim"]
    experts, top_k = text["num_experts"], text["num_experts_per_tok"]
    moe_i, sh_i = text["moe_intermediate_size"], text["shared_expert_intermediate_size"]
    if not 0 < top_k <= experts:
        raise ValueError(f"num_experts_per_tok={top_k} must be in 1..num_experts={experts}")
    n_all = text["num_hidden_layers"]
    return [
        Matmul("gdn in_proj_qkvz", "dense", h, 2 * gdn_k + 2 * gdn_v, n_lin, 1, 1),
        Matmul("gdn out_proj", "dense", gdn_v, h, n_lin, 1, 1),
        Matmul("qsa qkv_gate_proj", "dense", h, 2 * q_dim + 2 * kv_dim, n_full, 1, 1),
        Matmul("qsa o_proj", "dense", q_dim, h, n_full, 1, 1),
        Matmul("shared sh_gate_up", "dense", h, 2 * sh_i, n_all, 1, 1),
        Matmul("shared sh_down", "dense", sh_i, h, n_all, 1, 1),
        Matmul("gdn in_proj_ab", "small_bf16", h, 2 * text["linear_num_value_heads"], n_lin, 1, 1),
        Matmul("qsa idx_qk", "small_bf16", h, idx_qk, n_full, 1, 1),
        Matmul("shared gate", "small_bf16", h, 1, n_all, 1, 1),
        Matmul("router", "router", h, experts, n_all, 1, 1),
        Matmul("routed gate_up", "experts", h, 2 * moe_i, n_all, top_k, experts),
        Matmul("routed down", "experts", moe_i, h, n_all, top_k, experts),
        Matmul("lm_head", "lm_head", h, text["vocab_size"], 1, 1, 1),
    ], top_k, experts


def distinct_experts(experts, top_k, rows):
    return experts * (1.0 - (1.0 - top_k / experts) ** rows)


def group_bits(group, args):
    if group in ("small_bf16", "router"):
        return BF16_BITS
    return {"dense": args.dense_bits, "experts": args.expert_bits, "lm_head": args.lm_head_bits}[group]


def analyse(mms, top_k, experts, mode, rows, args):
    """Rows of (name, group, macs_per_step, bytes_per_step or None). prefill: lm_head runs on 1 row."""
    out = []
    for m in mms:
        head_rows = 1 if m.group == "lm_head" and mode == "prefill" else rows
        macs = m.macs_per_token * head_rows
        bits = group_bits(m.group, args)
        nbytes = None
        if mode == "decode" and bits is not None:
            copies = distinct_experts(experts, top_k, rows) if m.group == "experts" else 1
            per_copy = m.k * m.n * m.layers
            nbytes = per_copy * copies * bits / 8
        elif mode == "prefill" and bits is not None:
            nbytes = m.params * bits / 8  # every weight is read once per prefill chunk pass
        out.append((m.name, m.group, macs, nbytes))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="checkpoint config.json")
    ap.add_argument("--mode", choices=("prefill", "decode"), required=True)
    ap.add_argument("--tokens", type=int, help="prefill chunk or prompt tokens (rows of one pass)")
    ap.add_argument("--rows", type=int, help="decode rows in one step (M)")
    ap.add_argument("--dense-bits", type=float)
    ap.add_argument("--expert-bits", type=float)
    ap.add_argument("--lm-head-bits", type=float)
    ap.add_argument("--time-ms", type=float, help="measured time of one pass or step")
    ap.add_argument("--peak-tops", type=float, help="cited compute peak, TOPS")
    ap.add_argument("--peak-gbs", type=float, help="cited memory bandwidth peak, GB/s")
    ap.add_argument("--only", help="comma list of groups to total: dense,small_bf16,router,experts,lm_head. "
                    "Use it so the TOPS peak you cite matches the datapath (dense W8A8 INT8 vs BF16 expert GEMM)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    rows = args.tokens if args.mode == "prefill" else args.rows
    if rows is None or rows < 1:
        ap.error("--tokens (prefill) or --rows (decode) must be >= 1")
    if args.time_ms is not None and args.time_ms <= 0:
        ap.error("--time-ms must be > 0")
    for name in ("dense_bits", "expert_bits", "lm_head_bits", "peak_tops", "peak_gbs"):
        v = getattr(args, name)
        if v is not None and v <= 0:
            ap.error(f"--{name.replace('_', '-')} must be > 0")

    mms, top_k, experts = load_geometry(args.config)
    table = analyse(mms, top_k, experts, args.mode, rows, args)
    if args.only:
        wanted = set(args.only.split(","))
        groups = {r[1] for r in table}
        if not wanted <= groups:
            ap.error(f"--only has unknown groups {sorted(wanted - groups)}; known: {sorted(groups)}")
        table = [r for r in table if r[1] in wanted]
    flops = 2 * sum(r[2] for r in table)
    known = [r[3] for r in table if r[3] is not None]
    bytes_complete = len(known) == len(table)
    total_bytes = sum(known) if known else None
    result = {
        "mode": args.mode, "rows": rows, "flops": flops, "tflop": flops / 1e12,
        "bytes": total_bytes, "bytes_complete": bytes_complete,
        "components": [{"name": n, "group": g, "flops": 2 * m, "bytes": b} for n, g, m, b in table],
    }
    if args.time_ms is not None:
        sec = args.time_ms / 1e3
        result["achieved_tops"] = flops / sec / 1e12
        if args.peak_tops:
            result["compute_utilization"] = result["achieved_tops"] / args.peak_tops
        if total_bytes is not None:
            result["achieved_gbs"] = total_bytes / sec / 1e9
            if args.peak_gbs:
                result["bandwidth_utilization"] = result["achieved_gbs"] / args.peak_gbs

    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    print(f"mode={args.mode} rows={rows}")
    print(f"{'component':20s} {'group':11s} {'GFLOP':>12s} {'GB':>10s}")
    for n, g, m, b in table:
        print(f"{n:20s} {g:11s} {2 * m / 1e9:12.3f} {'n/a' if b is None else f'{b / 1e9:10.3f}'}")
    gb = "n/a" if total_bytes is None else f"{total_bytes / 1e9:.3f}" + ("" if bytes_complete else " (partial)")
    print(f"TOTAL: {flops / 1e12:.2f} TFLOP, {gb} GB")
    for key, label in (("achieved_tops", "achieved TOPS"), ("compute_utilization", "compute utilization"),
                       ("achieved_gbs", "achieved GB/s"), ("bandwidth_utilization", "bandwidth utilization")):
        if key in result:
            v = result[key]
            print(f"{label}: {v * 100:.1f}%" if key.endswith("utilization") else f"{label}: {v:.1f}")
    print("Weight matmuls only; attention, GDN recurrence, norms, PLE, MTP, KV traffic are not counted.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, json.JSONDecodeError) as e:
        print(f"qwen4_flops_bytes: {e}", file=sys.stderr)
        sys.exit(2)
