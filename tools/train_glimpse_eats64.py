#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fine-tune the Glimpse v1/XeDraft-v2 backbone from xe-serve EATS64 traces.

This is a production-oriented PyTorch mirror of the deployed 5-layer causal-open
backbone.  It trains the full-vocabulary backbone distribution with sparse
Top-64 teacher KL plus next-token CE, using the exact EXL3 mul1 target LM head
decoded from the quantized target checkpoint.  AR32 tables, slot embeddings and
other host-side selector constants are copied unchanged; the exported
safetensors manifest is byte-shape-dtype compatible with xe-serve.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

TOP_K = 64
H = 2048
I = 6144
NL = 5
HQ = 16
HKV = 2
HD = 128
BLOCK = 8
G = H // 16
VOCAB = 248320
ROW_META = np.dtype([
    ("seq_id", "<u4"), ("position", "<u4"), ("depth", "<u2"), ("known_count", "<u2"),
    ("flags", "<u4"), ("group", "<u4"), ("prompt_len", "<u4"), ("seed_lo", "<u4"),
    ("input_token", "<u4"), ("target_token", "<u4"), ("row_crc32", "<u4"),
])
W4_NAMES = {
    "fc.weight",
    "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
    "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
}


def read_eats64(path: Path):
    b = path.read_bytes()
    magic, version, hsz, rows, vocab, hidden, ntaps, topk, block, flags = struct.unpack_from("<8sIIQIIIIII", b, 0)
    tapslots = struct.unpack_from("<8i", b, 48)
    if magic != b"EATS64\0\1" or version != 1 or hsz != 128 or topk != TOP_K:
        raise ValueError(f"{path}: not an EATS64 v1 top-64 shard")
    fb = b[-128:]
    if fb[:8] != b"EATFEND\0":
        raise ValueError(f"{path}: missing EATFEND footer")
    vals = struct.unpack_from("<8sI7Q4I", fb, 0)
    off_meta, off_ids, off_lp, off_tail, off_taps = vals[2:7]
    meta = np.frombuffer(b, ROW_META, rows, off_meta).copy()
    ids = np.frombuffer(b, "<i4", rows * TOP_K, off_ids).reshape(rows, TOP_K).copy()
    lps = np.frombuffer(b, "<f2", rows * TOP_K, off_lp).reshape(rows, TOP_K).copy()
    tail = np.frombuffer(b, "<f4", rows, off_tail).copy()
    taps = np.frombuffer(b, "<f2", rows * ntaps * hidden, off_taps).reshape(rows, ntaps, hidden).copy()
    order = np.argsort(meta["position"], kind="stable")
    return {
        "meta": meta[order], "ids": ids[order], "lps": lps[order], "tail": tail[order],
        "taps": taps[order], "vocab": vocab, "hidden": hidden, "tap_ids": list(tapslots[:ntaps]),
        "path": str(path),
    }


def rms(x, w, eps=1e-6):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * w


def fq4(w):
    """Deployed symmetric group-128 W4 quantization with a straight-through estimator."""
    sh = w.shape
    x = w.reshape(sh[0], sh[1] // 128, 128)
    amax = x.abs().amax(-1, keepdim=True)
    scale = (amax / 7.0).clamp_min(1e-12)
    q = torch.round((x / scale).clamp(-7.0, 7.0))
    dq = (q * scale).reshape(sh)
    return w + (dq - w).detach()


def rope_half(x, pos, inv_freq):
    # x [W,T,heads,128].  xe-serve rotates lanes 0:64 against 64:128.
    x0, x1 = x[..., :64], x[..., 64:]
    ang = pos.to(x.dtype)[..., None, None] * inv_freq.to(x.dtype)[None, None, None, :]
    cs, sn = torch.cos(ang), torch.sin(ang)
    return torch.cat((x0 * cs - x1 * sn, x1 * cs + x0 * sn), -1)


def perhead_rms_rope(x, nw, pos, inv_freq, eps=1e-6):
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * nw
    return rope_half(y, pos, inv_freq)


def is_w4_name(name):
    if name == "fc.weight":
        return True
    leaf = ".".join(name.split(".")[2:])
    return leaf in W4_NAMES


class GlimpseTorch(torch.nn.Module):
    def __init__(self, tensors, device, qat=True):
        super().__init__()
        self.qat = qat
        self.p = torch.nn.ParameterDict()
        train_names = ["fc.weight", "hidden_norm.weight", "norm.weight"]
        for l in range(NL):
            lp = f"layers.{l}."
            for n in [
                "input_layernorm.weight", "post_attention_layernorm.weight", "inj_gate",
                "attention_conv.kernel_projection.weight", "mlp_conv.kernel_projection.weight",
                "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
            ]:
                train_names.append(lp + n)
        self.export_names = set(train_names)
        for n in train_names:
            self.p[n.replace(".", "__")] = torch.nn.Parameter(tensors[n].to(device=device, dtype=torch.float32))
        self.eps = 1e-6
        inv = 1.0 / (10_000_000.0 ** (torch.arange(64, dtype=torch.float32) * 2.0 / 128.0))
        self.register_buffer("inv_freq", inv.to(device))
        self.register_buffer("mask_embed", tensors["slot_embed.mask_embed"].to(device=device, dtype=torch.float32))
        self.register_buffer("slot_pos", tensors["slot_embed.slot_pos_embed"].to(device=device, dtype=torch.float32))
        self.base_attn = [tensors[f"layers.{l}.attention_conv.base_kernel"].to(device=device, dtype=torch.float32) for l in range(NL)]
        self.base_mlp = [tensors[f"layers.{l}.mlp_conv.base_kernel"].to(device=device, dtype=torch.float32) for l in range(NL)]
        self.qnorm = [tensors[f"layers.{l}.self_attn.q_norm.weight"].to(device=device, dtype=torch.float32) for l in range(NL)]
        self.knorm = [tensors[f"layers.{l}.self_attn.k_norm.weight"].to(device=device, dtype=torch.float32) for l in range(NL)]

    def w(self, name):
        x = self.p[name.replace(".", "__")]
        if self.qat and is_w4_name(name) and x.ndim == 2 and x.shape[1] % 128 == 0 and x.shape[0] % 16 == 0:
            return fq4(x)
        return x

    def gconv(self, x, coeff, base, side):
        # xe-serve grouped causal depthwise conv:
        # y[p,c] = (base[side,0,c]+delta0[group]) x[p,c]
        #          + (base[side,1,c]+delta1[group]) x[p-1,c] for p>0.
        wb, bb, hh = x.shape
        gg = hh // 16
        co = coeff.reshape(wb, bb, 2, 2, gg)[:, :, side]
        b0 = base[side, 0].reshape(1, 1, gg, 16)
        b1 = base[side, 1].reshape(1, 1, gg, 16)
        xr = x.reshape(wb, bb, gg, 16)
        prev = torch.cat((torch.zeros_like(xr[:, :1]), xr[:, :-1]), 1)
        c0 = (b0 + co[:, :, 0, :, None].to(x.dtype)) * xr
        c1 = (b1 + co[:, :, 1, :, None].to(x.dtype)) * prev
        prev_mask = torch.arange(bb, device=x.device)[None, :, None, None] > 0
        return (c0 + c1 * prev_mask).reshape(wb, bb, hh)

    def forward(self, ctx_taps, emb0, ctx_pos, blk_pos):
        # ctx_taps [W,C,5H], emb0 [W,H]; positions [W,C], [W,8].
        wn, cn, _ = ctx_taps.shape
        ctx = rms(ctx_taps @ self.w("fc.weight").T, self.p["hidden_norm__weight"], self.eps)
        mask_rows = self.mask_embed[None, None, :] + self.slot_pos[1:BLOCK].to(ctx.dtype)[None, :, :]
        x = torch.cat((emb0[:, None, :], mask_rows.expand(wn, BLOCK - 1, H)), 1)
        hn = rms(x, self.p["layers__0__input_layernorm__weight"], self.eps)
        for l in range(NL):
            pre = f"layers__{l}__"
            dotted = f"layers.{l}."
            layer_in = x

            coeff = (hn @ self.p[pre + "attention_conv__kernel_projection__weight"].T).reshape(wn, BLOCK, 2, 2, G)
            ac = self.gconv(hn, coeff, self.base_attn[l], 0)
            wq = self.w(dotted + "self_attn.q_proj.weight")
            wk = self.w(dotted + "self_attn.k_proj.weight")
            wv = self.w(dotted + "self_attn.v_proj.weight")
            q = (ac @ wq.T).reshape(wn, BLOCK, HQ, HD)
            kb = (ac @ wk.T).reshape(wn, BLOCK, HKV, HD)
            vb = (ac @ wv.T).reshape(wn, BLOCK, HKV, HD)
            q = perhead_rms_rope(q, self.qnorm[l], blk_pos, self.inv_freq, self.eps)
            kb = perhead_rms_rope(kb, self.knorm[l], blk_pos, self.inv_freq, self.eps)
            ck = (ctx @ wk.T).reshape(wn, cn, HKV, HD)
            cv = (ctx @ wv.T).reshape(wn, cn, HKV, HD)
            ck = perhead_rms_rope(ck, self.knorm[l], ctx_pos, self.inv_freq, self.eps)
            k = torch.cat((ck, kb), 1).repeat_interleave(HQ // HKV, dim=2)
            v = torch.cat((cv, vb), 1).repeat_interleave(HQ // HKV, dim=2)
            scores = torch.einsum("wqhd,wthd->whqt", q, k) / math.sqrt(HD)
            qi = torch.arange(BLOCK, device=x.device)[:, None]
            kj = torch.arange(BLOCK, device=x.device)[None, :]
            visible = torch.ones(BLOCK, cn + BLOCK, dtype=torch.bool, device=x.device)
            visible[:, cn:] = kj <= qi  # causal_open; row 0 is the always-open anchor key
            scores = scores.masked_fill(~visible[None, None], -1.0e30)
            att = torch.softmax(scores, -1) @ v.permute(0, 2, 1, 3)
            att = att.permute(0, 2, 1, 3).reshape(wn, BLOCK, HQ * HD)
            ao = att @ self.w(dotted + "self_attn.o_proj.weight").T
            post = self.gconv(ao, coeff, self.base_attn[l], 1)
            x_attn = layer_in + post
            hn_attn = rms(x_attn, self.p[pre + "post_attention_layernorm__weight"], self.eps)

            coeff = (hn_attn @ self.p[pre + "mlp_conv__kernel_projection__weight"].T).reshape(wn, BLOCK, 2, 2, G)
            mc = self.gconv(hn_attn, coeff, self.base_mlp[l], 0)
            gate = mc @ self.w(dotted + "mlp.gate_proj.weight").T
            up = mc @ self.w(dotted + "mlp.up_proj.weight").T
            mo = (F.silu(gate) * up) @ self.w(dotted + "mlp.down_proj.weight").T
            post = self.gconv(mo, coeff, self.base_mlp[l], 1)
            inj = torch.cat((torch.zeros_like(layer_in[:, :1]), layer_in[:, :-1]), 1) * self.p[pre + "inj_gate"]
            x = x_attn + post + inj
            nxt = f"layers__{l + 1}__input_layernorm__weight" if l + 1 < NL else "norm__weight"
            hn = rms(x, self.p[nxt], self.eps)
        return ctx, hn


def load_input_embedding(target_dir):
    key = "model.language_model.embed_tokens.weight"
    for f in sorted(Path(target_dir).glob("model-*.safetensors")):
        with safe_open(str(f), framework="pt") as st:
            if key in st.keys():
                return st.get_tensor(key)
    raise RuntimeError("target input embedding tensor not found")


def lmhead_shard(target_dir):
    for f in sorted(Path(target_dir).glob("model-*.safetensors")):
        with safe_open(str(f), framework="numpy") as st:
            keys = set(st.keys())
            if {"lm_head.trellis", "lm_head.suh", "lm_head.svh"} <= keys:
                return f
    raise RuntimeError("EXL3 lm_head trellis tensors not found")


def decode_lmhead_fp16(target_dir, cache_path, chunk_cols=None):
    if chunk_cols is None:
        chunk_cols = int(os.environ.get("XE_LMHEAD_CHUNK_COLS", "2048"))
    """Decode EXL3 mul1 lm_head [hidden,vocab] to a fp16 cache using independent 128-column blocks."""
    cache_path = Path(cache_path)
    if cache_path.exists() and cache_path.stat().st_size == H * VOCAB * 2:
        return np.memmap(cache_path, dtype=np.float16, mode="r", shape=(H, VOCAB))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import quantize_glm5_mtp_exl3 as qex

    # np.einsum(..., optimize=True) in the reference decoder chooses a large intermediate
    # for wide column chunks.  Use two batched BLAS multiplies instead: same exact math,
    # bounded by one copy of the chunk.
    def h_transform_batched(x):
        k, n = x.shape
        bk, bn = k // 128, n // 128
        xb = x.reshape(bk, 128, bn, 128).transpose(0, 2, 1, 3).reshape(-1, 128, 128)
        y = np.matmul(qex._HM, xb)
        y = np.matmul(y, qex._HM)
        return y.reshape(bk, bn, 128, 128).transpose(0, 2, 1, 3).reshape(k, n)
    qex.h_transform = h_transform_batched

    shard = lmhead_shard(target_dir)
    tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
    resume_col = int(os.environ.get("XE_LMHEAD_RESUME_COL", "0"))
    if resume_col and tmp.exists() and tmp.stat().st_size == H * VOCAB * 2:
        out = np.memmap(tmp, dtype=np.float16, mode="r+", shape=(H, VOCAB))
        print(f"[lmhead] resuming existing cache at column {resume_col}", flush=True)
    else:
        resume_col = 0
        out = np.memmap(tmp, dtype=np.float16, mode="w+", shape=(H, VOCAB))
    t0 = time.time()
    with safe_open(str(shard), framework="numpy") as st:
        trs = st.get_slice("lm_head.trellis")
        suh = st.get_tensor("lm_head.suh").astype(np.float32)
        svh_all = st.get_tensor("lm_head.svh").astype(np.float32)
        ntiles = trs.get_shape()[1]
        bits2 = trs.get_shape()[2] // 8
        if trs.get_shape()[0] != H // 16 or ntiles * 16 != VOCAB or bits2 not in qex.SUPPORTED_BITS2:
            raise RuntimeError(f"unsupported lm_head EXL3 geometry {trs.get_shape()} bits2={bits2}")
        for c0 in range(0, VOCAB, chunk_cols):
            c1 = min(VOCAB, c0 + chunk_cols)
            if c1 <= resume_col:
                continue
            if c0 < resume_col:
                c0 = resume_col
                if c0 % 128:
                    raise RuntimeError("XE_LMHEAD_RESUME_COL must be a multiple of 128")
            assert c0 % 128 == 0 and c1 % 128 == 0
            tr = np.ascontiguousarray(trs[:, c0 // 16:c1 // 16, :]).view(np.uint16)
            w = qex.decode_matrix(tr, suh, svh_all[c0:c1], bits2)
            out[:, c0:c1] = w.astype(np.float16)
            print(f"[lmhead] decoded {c1}/{VOCAB} columns", flush=True)
    out.flush()
    del out
    os.replace(tmp, cache_path)
    print(f"[lmhead] wrote {cache_path} in {time.time()-t0:.1f}s", flush=True)
    return np.memmap(cache_path, dtype=np.float16, mode="r", shape=(H, VOCAB))


def load_shards(paths):
    rows = []
    for p in paths:
        pp = Path(p)
        if pp.is_dir():
            rows.extend(read_eats64(x) for x in sorted(pp.glob("*.eats64")))
        else:
            rows.append(read_eats64(pp))
    return rows


def make_samples(shards, context):
    samples = []
    for sh in shards:
        pos = sh["meta"]["position"]
        flags = sh["meta"]["flags"]
        prompt_len = int(sh["meta"]["prompt_len"][0])
        n = len(pos)
        for a in range(1, n - (BLOCK - 1)):
            # Supervise generated anchors only (flags == 0, pos >= prompt_len) with
            # seven contiguous teacher rows ahead. Context uses up to `context` prior
            # rows (preserving pos=0 attention sink when full prompt taps are present).
            if int(pos[a]) < prompt_len or int(flags[a]) != 0:
                continue
            if a < context and int(pos[0]) != 0:
                continue
            if int(pos[a + BLOCK - 2]) - int(pos[a]) != BLOCK - 2:
                continue
            # Check contiguous context tail
            tail_start = max(0, a - context)
            if int(pos[a]) - int(pos[tail_start]) != a - tail_start:
                continue
            samples.append((sh, a))
    return samples


def build_batch(samples, picks, context):
    bs = len(picks)
    # Use the shortest available context in the batch (capped at `context`) so all rows share one tensor width.
    eff_ctx = min(context, min(samples[int(pi)][1] for pi in picks))
    ct = np.zeros((bs, eff_ctx, 5 * H), np.float16)
    ids0 = np.zeros((bs,), np.int64)
    cpos = np.zeros((bs, eff_ctx), np.float32)
    bpos = np.zeros((bs, BLOCK), np.float32)
    sids = np.zeros((bs, BLOCK - 1, TOP_K), np.int64)
    slps = np.zeros((bs, BLOCK - 1, TOP_K), np.float32)
    gold = np.full((bs, BLOCK - 1), -1, np.int64)
    rows_used = []
    for bi, pi in enumerate(picks):
        sh, a = samples[int(pi)]
        rows_used.append((sh["path"], a))
        if a <= eff_ctx:
            idx = np.arange(0, eff_ctx)
        elif int(sh["meta"]["position"][0]) == 0 and eff_ctx >= 8:
            # Keep the first 4 sink/prompt-header positions plus the most recent eff_ctx-4 positions.
            sink = 4
            idx = np.concatenate((np.arange(0, sink), np.arange(a - (eff_ctx - sink), a)))
        else:
            idx = np.arange(a - eff_ctx, a)
        ct[bi] = sh["taps"][idx].reshape(eff_ctx, 5 * H)
        ids0[bi] = sh["meta"]["input_token"][a]
        cpos[bi] = sh["meta"]["position"][idx]
        bpos[bi] = sh["meta"]["position"][a] + np.arange(BLOCK)
        for d in range(BLOCK - 1):
            # Draft depth d is emitted by mask slot d+1 and supervised by teacher row a+d:
            # the target row at position a+d predicts the token occupying position a+d+1.
            r = a + d
            sids[bi, d] = sh["ids"][r]
            slps[bi, d] = sh["lps"][r]
            tt = int(sh["meta"]["target_token"][r])
            gold[bi, d] = tt if 0 <= tt < VOCAB else -1
    return ct, ids0, cpos, bpos, sids, slps, gold, rows_used


def depth_losses(model, lmhead, emb, batch, dev, rope_offset=0):
    ct, ids0, cpos, bpos, sids, slps, gold, _ = batch
    ct_t = torch.tensor(ct, dtype=torch.float32, device=dev)
    emb0 = emb[torch.tensor(ids0, device="cpu")].to(dev, torch.float32)
    cp_t = torch.tensor(cpos + rope_offset, device=dev)
    bp_t = torch.tensor(bpos + rope_offset, device=dev)
    _, out = model(ct_t, emb0, cp_t, bp_t)
    pred = out[:, 1:, :].reshape(-1, H)

    # Full-vocabulary normalization is essential.  The matmul itself is fp16 for XPU
    # throughput; log-softmax and teacher indexing are fp32.
    logits = (pred.to(torch.float16) @ lmhead).float()
    logq = F.log_softmax(logits, dim=-1)
    tid = torch.tensor(sids, device=dev, dtype=torch.int64).reshape(pred.shape[0], TOP_K)
    tlp = torch.tensor(slps, device=dev, dtype=torch.float32).reshape(pred.shape[0], TOP_K)
    valid = tid >= 0
    tidc = tid.clamp_min(0)
    qsel = torch.gather(logq, 1, tidc)
    tpr = torch.exp(tlp) * valid
    kl_rows = (tpr * (tlp - qsel)).sum(-1)
    gold_t = torch.tensor(gold, device=dev, dtype=torch.int64).reshape(-1)
    gold_valid = gold_t >= 0
    goldc = gold_t.clamp_min(0)
    ce_rows = -logq.gather(1, goldc[:, None]).squeeze(1)
    top1 = logits.argmax(-1) == tidc[:, 0]
    mix = 0.70 * kl_rows + 0.30 * torch.where(gold_valid, ce_rows, torch.zeros_like(ce_rows))
    w = torch.tensor([0.88 ** d for d in range(BLOCK - 1)], device=dev, dtype=torch.float32)
    w = w / w.sum()
    loss = (mix.reshape(-1, BLOCK - 1) * w).sum(-1).mean()
    metrics = {
        "kl": float((kl_rows.reshape(-1, BLOCK - 1) * w).sum(-1).mean().detach().cpu()),
        "ce": float((torch.where(gold_valid, ce_rows, torch.zeros_like(ce_rows)).reshape(-1, BLOCK - 1) * w).sum(-1).mean().detach().cpu()),
        "top1": float(top1.reshape(-1, BLOCK - 1).float().mean().detach().cpu()),
    }
    return loss * 0.75, metrics


def evaluate(model, lmhead, emb, samples, context, dev, batch_size=4, max_batches=24):
    model.eval()
    acc = {"loss": 0.0, "kl": 0.0, "ce": 0.0, "top1": 0.0}
    nb = 0
    with torch.no_grad():
        for st in range(0, min(len(samples), batch_size * max_batches), batch_size):
            picks = np.arange(st, min(st + batch_size, len(samples)))
            batch = build_batch(samples, picks, context)
            loss, met = depth_losses(model, lmhead, emb, batch, dev)
            acc["loss"] += float(loss.cpu()); acc["kl"] += met["kl"]; acc["ce"] += met["ce"]; acc["top1"] += met["top1"]
            nb += 1
    model.train()
    return {k: v / max(1, nb) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drafter", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--traces", nargs="+", required=True)
    ap.add_argument("--eval-traces", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--head-cache", default="xe-w15-eat/qwen4_lmhead_fp16.bin")
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--context", type=int, default=64)
    ap.add_argument("--lr", type=float, default=8e-6)
    ap.add_argument("--anchor-l2", type=float, default=0.05)
    ap.add_argument("--device", default="xpu:1" if torch.xpu.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--rope-aug", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--min-init-top1", type=float, default=0.20,
                    help="Fail-closed floor on eval-init top1 (set 0 to disable)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    if dev.type == "xpu":
        torch.xpu.set_device(dev)
    print(f"[eat-train] device={dev} torch={torch.__version__}", flush=True)

    tensors = load_file(str(Path(args.drafter) / "model.safetensors"))
    if len(tensors) != 116:
        raise RuntimeError(f"Glimpse manifest must have exactly 116 tensors, got {len(tensors)}")
    model = GlimpseTorch(tensors, dev)
    model.train()
    emb = load_input_embedding(args.target)
    mm = decode_lmhead_fp16(args.target, args.head_cache)
    lmhead = torch.from_numpy(mm).to(dev)
    print(f"[eat-train] lmhead fp16 {tuple(lmhead.shape)} on {dev}", flush=True)

    train_rows = load_shards(args.traces)
    samples = make_samples(train_rows, args.context)
    eval_samples = make_samples(load_shards(args.eval_traces), args.context) if args.eval_traces else []
    if not samples:
        raise RuntimeError("no contiguous assistant train windows in EATS64 traces")
    print(f"[eat-train] train_shards={len(train_rows)} train_windows={len(samples)} eval_windows={len(eval_samples)}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.005)
    orig_params = {
        n: tensors[n.replace("__", ".")].to(dev, torch.float32)
        for n in model.p.keys()
        if not n.replace("__", ".").endswith("inj_gate")
    }
    rng = np.random.default_rng(args.seed)
    ema = {n: q.detach().clone() for n, q in model.p.items()}
    ema_decay = 0.990
    t0 = time.time()
    eval_init = None
    if eval_samples:
        eval_init = evaluate(model, lmhead, emb, eval_samples, args.context, dev)
        print("[eat-train] eval-init " + json.dumps(eval_init), flush=True)
        if args.min_init_top1 > 0.0 and eval_init["top1"] < args.min_init_top1:
            raise RuntimeError(
                f"Fail-closed: eval-init top1={eval_init['top1']:.4f} < --min-init-top1={args.min_init_top1:.4f} "
                "(check lm_head EXL3 decode / EATS64 tap alignment before training)"
            )
    for step in range(1, args.steps + 1):
        picks = rng.choice(len(samples), size=args.batch, replace=len(samples) < args.batch)
        batch = build_batch(samples, picks, args.context)
        rope_offset = 0
        if args.rope_aug and rng.random() < 0.30:
            rope_offset = int(math.exp(rng.uniform(math.log(4096), math.log(262144))))
        loss, met = depth_losses(model, lmhead, emb, batch, dev, rope_offset)
        anchor = torch.zeros((), device=dev)
        for n, q in model.p.items():
            dotted = n.replace("__", ".")
            if dotted.endswith("inj_gate"):
                continue
            anchor = anchor + (q - orig_params[n]).square().mean()
        loss = loss + args.anchor_l2 * anchor
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if not args.no_ema:
            with torch.no_grad():
                for n, q in model.p.items():
                    ema[n].mul_(ema_decay).add_(q.detach(), alpha=1.0 - ema_decay)
        if step == 1 or step % 20 == 0:
            print(f"[eat-train] step {step}/{args.steps} loss={float(loss):.5f} kl={met['kl']:.5f} ce={met['ce']:.5f} top1={met['top1']:.4f} anchor={float(anchor):.6f}", flush=True)

    export_params = model.p if args.no_ema else ema
    eval_final = None
    if eval_samples:
        if not args.no_ema:
            backup = {n: q.detach().clone() for n, q in model.p.items()}
            with torch.no_grad():
                for n, q in model.p.items():
                    q.copy_(ema[n])
            eval_final = evaluate(model, lmhead, emb, eval_samples, args.context, dev)
            with torch.no_grad():
                for n, q in model.p.items():
                    q.copy_(backup[n])
        else:
            eval_final = evaluate(model, lmhead, emb, eval_samples, args.context, dev)
        print("[eat-train] eval-final " + json.dumps(eval_final), flush=True)

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    export = {}
    trained = {n.replace("__", "."): q.detach().cpu() for n, q in export_params.items()}
    for name, ten in tensors.items():
        export[name] = trained[name].to(ten.dtype) if name in trained else ten.cpu()
    if len(export) != 116:
        raise RuntimeError("export manifest count changed")
    save_file(export, str(outdir / "model.safetensors"))
    for extra in ["config.json", "dflash_vocab_map.i32"]:
        src = Path(args.drafter) / extra
        if src.exists():
            (outdir / extra).write_bytes(src.read_bytes())
    meta = {
        "schema": "glimpse_eats64_finetune_v2", "steps": args.steps, "train_windows": len(samples),
        "eval_windows": len(eval_samples), "eval_initial": eval_init, "eval_final": eval_final,
        "lr": args.lr, "batch": args.batch, "context": args.context, "seconds": time.time() - t0,
        "torch": torch.__version__, "device": str(dev), "export_tensors": len(export),
        "objective": "0.75*(0.70 sparse-Top64 full-vocab KL + 0.30 next-token CE), depth decay 0.88, W4A16-QAT STE, trust-region anchor",
        "ema_decay": None if args.no_ema else ema_decay,
        "traces": [str(x) for x in args.traces], "eval_traces": [str(x) for x in args.eval_traces],
    }
    (outdir / "eat_finetune_receipt.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[eat-train] wrote {outdir} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
