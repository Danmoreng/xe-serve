#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""XeDraft: a B = 16 single-pass block drafter for Qwen4-35B-A3B on Intel Xe2.

Inputs, per committed context position: the fused taps of 3 target layers (the HC-mixed attention inputs the
serving tap path already exposes). Inputs, per block slot (`SlotIn`, mirrors the serving struct):

    known_tok  -1 = none; else a token fixed before drafting (slot 0 is always the anchor; grammar-forced tokens)
    hint_tok   -1 = none; else the suffix matcher's proposal for this slot (evidence, may be wrong)
    hint_len   suffix match length, 0 .. hint_max_len - 1 (the hint's reliability feature)

Topology (full Qwen4 config, ~155 M trainable parameters):

    fc            [3 H -> H] + RMSNorm     context tap fusion (EAGLE-3 style multi-layer taps)
    slot embed    known: frozen target embed_tokens row
                  hint:  the same row * learned gate [H] + hint_len embedding [8, H]
                  mask:  learned [H]
    4 layers      H = 2048, Hq = 16, Hkv = 2, head_dim = 128, SwiGLU I = 4096, RoPE.
                  Each slot attends to the context ring (positions [a - window, a)) with the layer's own K/V
                  projections, and inside its block to every known/hint slot (bidirectional) and to mask slots
                  at or before itself (causal).
    injection     after layer l, row i adds g_l * U_l(V_l h_in[l][i - 1]) (rank 256, DSpine transfer; row 0 adds 0)
    head          RMSNorm, then the frozen target lm_head rows picked by the compact vocab map (read in place,
                  never copied into the drafter), plus one learned "other" logit for ids outside the map
    confidence    one temperature per block depth, trained only by the calibration stage

The target's embed_tokens, lm_head and the vocab map are held in `TargetRefs` and are never parameters of the
drafter, so an exported XeDraft checkpoint contains no target weights.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import List, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SLOT_MASK, SLOT_KNOWN, SLOT_HINT = 0, 1, 2


class XeDraftError(ValueError):
    """Bad config, bad inputs, or a checkpoint that does not match. Fail closed."""


@dataclass(frozen=True)
class XeDraftConfig:
    hidden_size: int = 2048
    num_layers: int = 4
    num_heads: int = 16
    num_kv_heads: int = 2
    head_dim: int = 128
    intermediate_size: int = 4096
    block_size: int = 16
    injection_rank: int = 256
    hint_max_len: int = 8
    compact_vocab_size: int = 32768
    target_vocab_size: int = 248320
    target_num_layers: int = 40
    # Same taps as the Qwen4 DFlash-2 serving path exposes (feat_tap=1 reads layer L + 1), low / middle / high.
    target_layer_ids: tuple = (19, 27, 35)
    context_window: int = 8192
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000000.0

    def validate(self) -> "XeDraftConfig":
        pos = ("hidden_size", "num_layers", "num_heads", "num_kv_heads", "head_dim", "intermediate_size",
               "block_size", "injection_rank", "hint_max_len", "compact_vocab_size", "target_vocab_size",
               "target_num_layers", "context_window")
        for k in pos:
            v = getattr(self, k)
            if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
                raise XeDraftError(f"{k} must be a positive int, got {v!r}")
        if self.num_heads % self.num_kv_heads:
            raise XeDraftError("num_heads must be a multiple of num_kv_heads")
        if self.head_dim % 2:
            raise XeDraftError("head_dim must be even (RoPE)")
        if not 2 <= self.block_size <= 16:
            raise XeDraftError(f"block_size {self.block_size} out of [2..16]")
        if self.injection_rank > self.hidden_size:
            raise XeDraftError("injection_rank > hidden_size")
        if self.compact_vocab_size > self.target_vocab_size:
            raise XeDraftError("compact_vocab_size > target_vocab_size")
        ids = list(self.target_layer_ids)
        if len(ids) != 3:
            raise XeDraftError(f"XeDraft fuses exactly 3 target taps, got {len(ids)}")
        if len(set(ids)) != 3 or any((not isinstance(L, int)) or L < 0 or L + 1 >= self.target_num_layers
                                     for L in ids):
            raise XeDraftError(f"target_layer_ids {ids}: need 3 distinct ids with L + 1 < {self.target_num_layers}")
        if not (self.rms_norm_eps > 0 and self.rope_theta > 0):
            raise XeDraftError("rms_norm_eps and rope_theta must be positive")
        return self

    @property
    def num_taps(self) -> int:
        return len(self.target_layer_ids)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["target_layer_ids"] = list(self.target_layer_ids)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "XeDraftConfig":
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise XeDraftError(f"unknown XeDraftConfig keys: {sorted(unknown)}")
        d = dict(d)
        if "target_layer_ids" in d:
            d["target_layer_ids"] = tuple(d["target_layer_ids"])
        return cls(**d).validate()

    @classmethod
    def tiny(cls, **kw) -> "XeDraftConfig":
        """CPU test geometry: same structure, small sizes."""
        base = dict(hidden_size=64, num_layers=2, num_heads=4, num_kv_heads=2, head_dim=16, intermediate_size=128,
                    block_size=8, injection_rank=8, hint_max_len=8, compact_vocab_size=150, target_vocab_size=200,
                    target_num_layers=6, target_layer_ids=(1, 2, 4), context_window=64)
        base.update(kw)
        return cls(**base).validate()


@dataclass
class TargetRefs:
    """Frozen target tensors the drafter reads in place. Never registered as drafter parameters."""
    embed_tokens: torch.Tensor   # [V, H]
    lm_head: torch.Tensor        # [V, H]
    vocab_map: torch.Tensor      # [Vc] long, distinct ids in [0, V); order defines the compact index

    def __post_init__(self):
        V, H = self.lm_head.shape
        if self.embed_tokens.shape != (V, H):
            raise XeDraftError(f"embed_tokens {tuple(self.embed_tokens.shape)} != lm_head {(V, H)}")
        vm = self.vocab_map
        if vm.dtype != torch.long or vm.dim() != 1 or vm.numel() == 0:
            raise XeDraftError("vocab_map must be a non-empty 1-D long tensor")
        if int(vm.min()) < 0 or int(vm.max()) >= V or torch.unique(vm).numel() != vm.numel():
            raise XeDraftError("vocab_map ids must be distinct and in [0, V)")
        inv = torch.full((V,), vm.numel(), dtype=torch.long, device=vm.device)
        inv[vm] = torch.arange(vm.numel(), device=vm.device)
        self.inverse_map = inv      # target id -> compact index, Vc = "other"

    def check(self, cfg: XeDraftConfig):
        V, H = self.lm_head.shape
        if (V, H) != (cfg.target_vocab_size, cfg.hidden_size):
            raise XeDraftError(f"target head {(V, H)} != config {(cfg.target_vocab_size, cfg.hidden_size)}")
        if self.vocab_map.numel() != cfg.compact_vocab_size:
            raise XeDraftError(f"vocab_map has {self.vocab_map.numel()} ids, config says {cfg.compact_vocab_size}")


class SlotIn(NamedTuple):
    """Per block slot inputs, each [..., B]. Slot 0 must be known (the anchor)."""
    known_tok: torch.Tensor   # long, -1 = none
    hint_tok: torch.Tensor    # long, -1 = none
    hint_len: torch.Tensor    # long, 0 .. hint_max_len - 1

    def kinds(self) -> torch.Tensor:
        k = torch.full_like(self.known_tok, SLOT_MASK)
        k = torch.where(self.hint_tok >= 0, torch.full_like(k, SLOT_HINT), k)
        return torch.where(self.known_tok >= 0, torch.full_like(k, SLOT_KNOWN), k)


class XeDraftOutput(NamedTuple):
    logits: torch.Tensor            # [S, nb, B, Vc + 1] final layer (compact ids, then "other"); uncalibrated
    layer_logits: List[torch.Tensor]  # per layer l < L - 1, same shape (output-embedding auxiliary loss)


class RMSNorm(nn.Module):
    def __init__(self, n: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def rope(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    """x [..., T, D], pos broadcastable to [..., T]. Rotate-half RoPE over the whole head."""
    D = x.shape[-1]
    inv = theta ** (-torch.arange(0, D, 2, device=x.device, dtype=torch.float32) / D)
    ang = pos.to(torch.float32).unsqueeze(-1) * inv          # [..., T, D/2]
    cos, sin = torch.cat([ang.cos()] * 2, -1), torch.cat([ang.sin()] * 2, -1)
    x1, x2 = x.float().chunk(2, -1)
    return (x.float() * cos + torch.cat([-x2, x1], -1) * sin).to(x.dtype)


class Injection(nn.Module):
    """DSpine transfer at rank r: row i receives g * U(V h_in[i - 1]); row 0 receives 0."""
    def __init__(self, cfg: XeDraftConfig):
        super().__init__()
        self.down = nn.Linear(cfg.hidden_size, cfg.injection_rank, bias=False)   # V_l
        self.up = nn.Linear(cfg.injection_rank, cfg.hidden_size, bias=False)     # U_l
        self.gate = nn.Parameter(torch.full((cfg.hidden_size,), 0.1))            # g_l

    def forward(self, h_in):          # [..., B, H] -> [..., B, H]
        t = self.up(self.down(h_in[..., :-1, :])) * self.gate
        return F.pad(t, (0, 0, 1, 0))


class XeDraftLayer(nn.Module):
    def __init__(self, cfg: XeDraftConfig):
        super().__init__()
        H, D = cfg.hidden_size, cfg.head_dim
        self.cfg = cfg
        self.input_layernorm = RMSNorm(H, cfg.rms_norm_eps)
        self.q_proj = nn.Linear(H, cfg.num_heads * D, bias=False)
        self.k_proj = nn.Linear(H, cfg.num_kv_heads * D, bias=False)
        self.v_proj = nn.Linear(H, cfg.num_kv_heads * D, bias=False)
        self.o_proj = nn.Linear(cfg.num_heads * D, H, bias=False)
        self.q_norm = RMSNorm(D, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(D, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(H, cfg.rms_norm_eps)
        self.gate_proj = nn.Linear(H, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(H, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, H, bias=False)
        self.injection = Injection(cfg)

    def _kv(self, x, pos):            # x [S, N, H] -> K, V [S, Hkv, N, D]
        c = self.cfg
        S, N, _ = x.shape
        k = self.k_norm(self.k_proj(x).view(S, N, c.num_kv_heads, c.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(S, N, c.num_kv_heads, c.head_dim).transpose(1, 2)
        return rope(k, pos.unsqueeze(1), c.rope_theta), v

    def forward(self, h, ctx, ctx_pos, slot_pos, attn_mask):
        """h [S, nb, B, H], ctx [S, T, H] (fused taps), ctx_pos [S, T], slot_pos [S, nb, B],
        attn_mask [S, 1, nb * B, T + nb * B] bool (True = may attend)."""
        c = self.cfg
        S, nb, B, H = h.shape
        n = nb * B
        x = self.input_layernorm(h).view(S, n, H)
        pos = slot_pos.reshape(S, n)
        q = self.q_norm(self.q_proj(x).view(S, n, c.num_heads, c.head_dim)).transpose(1, 2)
        q = rope(q, pos.unsqueeze(1), c.rope_theta)
        k_ctx, v_ctx = self._kv(ctx, ctx_pos)
        k_blk, v_blk = self._kv(x, pos)
        rep = c.num_heads // c.num_kv_heads
        k = torch.cat([k_ctx, k_blk], 2).repeat_interleave(rep, 1)
        v = torch.cat([v_ctx, v_blk], 2).repeat_interleave(rep, 1)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        h_attn = h + self.o_proj(a.transpose(1, 2).reshape(S, n, -1)).view(S, nb, B, H)
        y = self.post_attention_layernorm(h_attn)
        h_out = h_attn + self.down_proj(F.silu(self.gate_proj(y)) * self.up_proj(y))
        return h_out + self.injection(h)


class XeDraftModel(nn.Module):
    def __init__(self, cfg: XeDraftConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        H = cfg.hidden_size
        self.fc = nn.Linear(cfg.num_taps * H, H, bias=False)
        self.hidden_norm = RMSNorm(H, cfg.rms_norm_eps)
        self.hint_gate = nn.Parameter(torch.ones(H))
        self.hint_len_embed = nn.Parameter(torch.zeros(cfg.hint_max_len, H))
        self.mask_embed = nn.Parameter(torch.randn(H) * 0.02)
        self.layers = nn.ModuleList(XeDraftLayer(cfg) for _ in range(cfg.num_layers))
        self.norm = RMSNorm(H, cfg.rms_norm_eps)
        self.other_head = nn.Linear(H, 1, bias=False)
        # log temperature per block depth; frozen except during calibrate_temperature().
        self.log_temp = nn.Parameter(torch.zeros(cfg.block_size), requires_grad=False)

    # ---- pieces -------------------------------------------------------------------------------------------
    def slot_embed(self, slots: SlotIn, refs: TargetRefs) -> torch.Tensor:
        kinds = slots.kinds()
        if bool(((slots.known_tok >= 0) & (slots.hint_tok >= 0)).any()):
            raise XeDraftError("a slot cannot be both known and hinted")
        if bool((kinds[..., 0] != SLOT_KNOWN).any()):
            raise XeDraftError("slot 0 must be the known anchor")
        if bool(((slots.hint_len < 0) | (slots.hint_len >= self.cfg.hint_max_len)).any()):
            raise XeDraftError(f"hint_len out of [0..{self.cfg.hint_max_len - 1}]")
        tok = torch.where(kinds == SLOT_KNOWN, slots.known_tok, slots.hint_tok).clamp_min(0)
        row = refs.embed_tokens[tok].to(self.mask_embed.dtype)
        hint = row * self.hint_gate + self.hint_len_embed[slots.hint_len]
        k = kinds.unsqueeze(-1)
        return torch.where(k == SLOT_KNOWN, row, torch.where(k == SLOT_HINT, hint, self.mask_embed.expand_as(row)))

    def head(self, h: torch.Tensor, refs: TargetRefs) -> torch.Tensor:
        """[..., H] -> [..., Vc + 1]: frozen target lm_head rows picked by the map (in place), then "other"."""
        y = self.norm(h)
        compact = F.linear(y, refs.lm_head[refs.vocab_map].to(y.dtype))
        return torch.cat([compact, self.other_head(y)], -1)

    def calibrated(self, logits: torch.Tensor) -> torch.Tensor:
        """Divide each depth's logits by its temperature. logits [..., B, Vc + 1]."""
        return logits / self.log_temp.exp().unsqueeze(-1)

    def block_mask(self, kinds, anchors, T):
        """[S, 1, nb*B, T + nb*B] bool: context positions [a - window, a); in-block known/hint slots plus mask
        slots at or before the query slot, same block only."""
        S, nb, B = kinds.shape
        dev = kinds.device
        p = torch.arange(T, device=dev)
        a = anchors.unsqueeze(-1)                                     # [S, nb, 1]
        ctx_ok = (p < a) & (p >= a - self.cfg.context_window)           # [S, nb, T]
        ctx_ok = ctx_ok.unsqueeze(2).expand(S, nb, B, T)
        i = torch.arange(B, device=dev)
        causal = i.view(B, 1) >= i.view(1, B)                           # [B(q), B(k)]
        key_open = (kinds != SLOT_MASK).unsqueeze(2)                    # [S, nb, 1, B(k)]
        blk_ok = key_open | causal                                      # [S, nb, B, B]
        same = torch.eye(nb, dtype=torch.bool, device=dev).view(1, nb, 1, nb, 1)
        blk_full = (blk_ok.unsqueeze(3) & same).reshape(S, nb * B, nb * B)
        return torch.cat([ctx_ok.reshape(S, nb * B, T), blk_full], -1).unsqueeze(1)

    # ---- forward ------------------------------------------------------------------------------------------
    def forward(self, taps: torch.Tensor, anchors: torch.Tensor, slots: SlotIn, refs: TargetRefs,
                with_layer_logits: bool = False) -> XeDraftOutput:
        """taps [S, T, 3, H] target taps for positions 0..T-1; anchors [S, nb] anchor positions (slot 0),
        1 <= a <= T. Block slot j sits at position a + j and reads context positions < a."""
        cfg = self.cfg
        S, T, n_taps, H = taps.shape
        if n_taps != cfg.num_taps or H != cfg.hidden_size:
            raise XeDraftError(f"taps {tuple(taps.shape)} do not match {cfg.num_taps} x {cfg.hidden_size}")
        nb = anchors.shape[1]
        if slots.known_tok.shape != (S, nb, cfg.block_size):
            raise XeDraftError(f"slots {tuple(slots.known_tok.shape)} != {(S, nb, cfg.block_size)}")
        if bool((anchors < 1).any()) or bool((anchors > T).any()):
            raise XeDraftError("anchors must be in [1, T] (at least one context row)")
        refs.check(cfg)
        dt = self.fc.weight.dtype
        ctx = self.hidden_norm(self.fc(taps.reshape(S, T, n_taps * H).to(dt)))
        ctx_pos = torch.arange(T, device=taps.device).expand(S, T)
        slot_pos = anchors.unsqueeze(-1) + torch.arange(cfg.block_size, device=taps.device)
        mask = self.block_mask(slots.kinds(), anchors, T)
        h = self.slot_embed(slots, refs)
        layer_logits = []
        for li, layer in enumerate(self.layers):
            h = layer(h, ctx, ctx_pos, slot_pos, mask)
            if with_layer_logits and li < cfg.num_layers - 1:
                layer_logits.append(self.head(h, refs))
        return XeDraftOutput(self.head(h, refs), layer_logits)


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


@torch.no_grad()
def svd_init_injection(model: XeDraftModel, compact_head_rows: torch.Tensor) -> None:
    """Set every layer's V_l to the top-r right singular vectors of the compact head [Vc, H] and U_l = V_l^T,
    so the initial transfer projects a hidden state onto the head's dominant output-embedding directions."""
    cfg = model.cfg
    W = compact_head_rows.float()
    if W.dim() != 2 or W.shape[1] != cfg.hidden_size:
        raise XeDraftError(f"compact head rows {tuple(W.shape)} != [*, {cfg.hidden_size}]")
    evals, evecs = torch.linalg.eigh(W.T @ W)              # ascending; right singular vectors of W
    basis = evecs[:, -cfg.injection_rank:].flip(-1)          # [H, r], largest first
    for layer in model.layers:
        layer.injection.down.weight.copy_(basis.T.to(layer.injection.down.weight.dtype))
        layer.injection.up.weight.copy_(basis.to(layer.injection.up.weight.dtype))
