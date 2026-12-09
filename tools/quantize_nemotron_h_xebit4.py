#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Quantize a BF16 NemotronH checkpoint into the xe-serve `xebit4_mixed` format (docs/QUANTIZING-MODELS.md 1.7).

    python3 tools/quantize_nemotron_h_xebit4.py quantize SRC OUT [--layers 0,1,5,head] [--rtn-lib LIB] [--err-log F]

SRC is a local BF16 checkpoint directory or `hf://<repo>@<40-hex revision>`. A Hub source is read with HTTP range
requests one decoder layer at a time (the next layer is prefetched while the current one is quantized), so the BF16
checkpoint is never stored and host RAM stays near two layers (about 5 GiB for a 128-expert MoE layer).

Recipe (fixed by format_version xebit_nemotron_h/1):
  routed experts up_proj / down_proj  -> XeBit4 (Hadamard-128 + two-stage group-16 RTN), stacked [E, ...];
                                         down_proj input zero-padded from moe_intermediate_size to a multiple of 128
  shared expert, Mamba in/out_proj,
  attention q/k/v/o                   -> int8_had128 (Hadamard-128, symmetric per-row INT8)
  everything else                     -> copied byte for byte (BF16 / F32)
  mtp.* tensors                       -> not converted (the format defines no MTP layer)

The quantization math is imported, not reimplemented: rotation, RTN solve, XeBit4 pack/unpack and the sign vectors
from quantize_qwen4_xebit.py, int8_had128 from cut_xebit_tiers.py, the optional native RTN solver (byte-identical to
rtn_g16_solve) from quantize_gemma4_12b_xebit4.py, and the shard writer / progress file from repack_gptq_sym4_g64.py.

Fail closed: the source must be an unquantized nemotron_h checkpoint whose tensor inventory, dtypes and shapes match its
config exactly (only mtp.* extras are allowed); every packed tensor is unpacked and compared with the solver's
reconstruction before it is written. Each shard is written to `<name>.partial` and renamed when complete;
`xe_quant_progress.json` records size and SHA-256 per shard, so a rerun skips finished shards and converges.
"""
import argparse
import hashlib
import json
import math
import re
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

import cut_xebit_tiers as CUT
import quantize_gemma4_12b_xebit4 as GEMMA
import quantize_qwen4_xebit as Q
import repack_gptq_sym4_g64 as RP

FORMAT = "xebit4_mixed"
VERSION = "xebit_nemotron_h/1"
PROGRESS = "xe_quant_progress.json"
HAD = Q.HAD_BLOCK  # 128
NOT_CONVERTED = ["backbone.embeddings", "lm_head"]
AUX_FILES = RP.AUX_FILES + ("special_tokens_map.json",)
MODULE_FORMATS = {
    "experts.up_proj": "xebit4_had128", "experts.down_proj": "xebit4_had128",
    "shared_experts.up_proj": "int8_had128", "shared_experts.down_proj": "int8_had128",
    "mamba.in_proj": "int8_had128", "mamba.out_proj": "int8_had128",
    "attention.q_proj": "int8_had128", "attention.k_proj": "int8_had128",
    "attention.v_proj": "int8_had128", "attention.o_proj": "int8_had128",
}
WORD = {"BF16": np.dtype("<u2"), "F32": np.dtype("<u4")}
HUB_RE = re.compile(r"^hf://([\w.-]+/[\w.-]+)@([0-9a-f]{40})$")
fail = RP.fail


def pad128(k):
    return -(-k // HAD) * HAD


# ----------------------------------------------------------------------------------------------- sources
class Store:
    """Sharded safetensors source. Subclasses provide _bytes(file, start, end_exclusive) and _file(name)."""

    def _init(self, ident):
        idx = json.loads(self._need("model.safetensors.index.json"))
        weight_map = idx["weight_map"]
        self.config = json.loads(self._need("config.json"))
        self.tensors = {}
        for shard in sorted(set(weight_map.values())):
            n = struct.unpack("<Q", self._bytes(shard, 0, 8))[0]
            header = json.loads(self._bytes(shard, 8, 8 + n))
            header.pop("__metadata__", None)
            for name, t in header.items():
                if weight_map.get(name) != shard:
                    fail(f"tensor '{name}' in {shard} is not mapped to that shard by the index")
                if t["dtype"] not in WORD:
                    fail(f"tensor '{name}' has dtype {t['dtype']}; the source must be unquantized BF16/F32")
                a, b = t["data_offsets"]
                if b - a != WORD[t["dtype"]].itemsize * int(np.prod(t["shape"], dtype=np.int64)):
                    fail(f"tensor '{name}' byte range does not match dtype x shape")
                self.tensors[name] = (shard, 8 + n + a, 8 + n + b, t["dtype"], tuple(t["shape"]))
        if set(weight_map) != set(self.tensors):
            fail("index weight_map and shard headers list different tensors")
        self.source_id = hashlib.sha256(ident.encode()).hexdigest()

    def _need(self, name):
        b = self._file(name)
        if b is None:
            fail(f"source has no {name}")
        return b

    def read(self, names):
        """names -> {name: numpy raw words with the tensor shape}. Adjacent ranges (gap < 4 MiB) share one request."""
        out, byfile = {}, {}
        for n in names:
            byfile.setdefault(self.tensors[n][0], []).append(n)
        for shard, ns in byfile.items():
            items = sorted((self.tensors[n][1], self.tensors[n][2], n) for n in ns)
            spans = []
            for a, b, n in items:
                if spans and a - spans[-1][1] < (4 << 20):
                    spans[-1][1] = max(spans[-1][1], b)
                    spans[-1][2].append((a, b, n))
                else:
                    spans.append([a, b, [(a, b, n)]])
            for a0, b0, its in spans:
                buf = self._span(shard, a0, b0)
                for a, b, n in its:
                    dt, shape = self.tensors[n][3], self.tensors[n][4]
                    out[n] = np.frombuffer(buf, dtype=WORD[dt], count=(b - a) // WORD[dt].itemsize,
                                           offset=a - a0).reshape(shape)
        return out

    def _span(self, shard, a, b):
        return self._bytes(shard, a, b)


class LocalStore(Store):
    def __init__(self, d):
        self.dir = Path(d)
        if not (self.dir / "model.safetensors.index.json").is_file():
            fail(f"{self.dir} has no model.safetensors.index.json")
        shards = sorted({v for v in json.loads((self.dir / "model.safetensors.index.json").read_text())
                         ["weight_map"].values()})
        ident = [str(self.dir.resolve())] + [f"{s}:{(self.dir / s).stat().st_size}:{(self.dir / s).stat().st_mtime_ns}"
                                             for s in shards]
        self._init("\n".join(ident))

    def _file(self, name):
        p = self.dir / name
        return p.read_bytes() if p.is_file() else None

    def _bytes(self, shard, a, b):
        with open(self.dir / shard, "rb") as f:
            f.seek(a)
            data = f.read(b - a)
        if len(data) != b - a:
            fail(f"{shard}: short read at {a}")
        return bytearray(data)


class HubStore(Store):
    PIECE = 64 << 20

    def __init__(self, repo, rev, workers=6):
        import requests  # only a Hub source needs it
        self.requests, self.repo, self.rev, self.workers = requests, repo, rev, workers
        self.local = threading.local()
        self._init(f"hf://{repo}@{rev}")

    def _session(self):
        if not hasattr(self.local, "s"):
            self.local.s = self.requests.Session()
        return self.local.s

    def _get(self, name, rng=None):
        url = f"https://huggingface.co/{self.repo}/resolve/{self.rev}/{name}"
        headers = {"Range": f"bytes={rng[0]}-{rng[1] - 1}"} if rng else {}
        for attempt in range(8):  # transient network errors only; a wrong length is checked below
            try:
                r = self._session().get(url, headers=headers, timeout=120)
                if r.status_code == 404:
                    return None
                if r.status_code in (200, 206) and (rng is None or len(r.content) == rng[1] - rng[0]):
                    return r.content
            except self.requests.RequestException:
                pass
            time.sleep(2 * (attempt + 1))
        fail(f"HTTP fetch of {name} {rng} failed 8 times")

    def _file(self, name):
        return self._get(name)

    def _bytes(self, shard, a, b):
        return bytearray(self._get(shard, (a, b)))

    def _span(self, shard, a, b):
        buf = bytearray(b - a)
        jobs = [(p, min(p + self.PIECE, b - a)) for p in range(0, b - a, self.PIECE)]

        def one(j):
            p, q = j
            buf[p:q] = self._get(shard, (a + p, a + q))

        with ThreadPoolExecutor(self.workers) as ex:
            list(ex.map(one, jobs))
        return buf


def open_source(spec):
    m = HUB_RE.match(spec)
    if m:
        return HubStore(m.group(1), m.group(2))
    if spec.startswith("hf://"):
        fail(f"Hub source must be hf://<org>/<repo>@<40-hex commit>, got '{spec}' (branch names are not reproducible)")
    return LocalStore(spec)


# ----------------------------------------------------------------------------------------------- plan
class Geo:
    """Shapes from config.json, checked once."""

    def __init__(self, c):
        if c.get("model_type") != "nemotron_h":
            fail(f"model_type {c.get('model_type')!r} is not nemotron_h")
        if c.get("quantization_config") is not None:
            fail("source config has a quantization_config; quantize from the unquantized BF16 checkpoint")
        g = lambda k: int(c[k]) if isinstance(c.get(k), int) else fail(f"config.{k} missing or not an integer")
        self.H, self.V, self.L = g("hidden_size"), g("vocab_size"), g("num_hidden_layers")
        self.types = c.get("layers_block_type")
        if not isinstance(self.types, list) or len(self.types) != self.L or \
                any(t not in ("mamba", "attention", "moe") for t in self.types):
            fail("layers_block_type must list mamba / attention / moe for every layer")
        self.heads, self.hd, self.ng, self.ds = g("mamba_num_heads"), g("mamba_head_dim"), g("n_groups"), g("ssm_state_size")
        self.ck = g("conv_kernel")
        self.I = self.heads * self.hd
        self.CD = self.I + 2 * self.ng * self.ds
        self.in_n = self.I + self.CD + self.heads
        self.nq, self.nkv, self.ahd = g("num_attention_heads"), g("num_key_value_heads"), g("head_dim")
        self.E, self.EI, self.S = g("n_routed_experts"), g("moe_intermediate_size"), g("moe_shared_expert_intermediate_size")
        self.EI_pad = pad128(self.EI)
        for k in (self.H, self.I, self.nq * self.ahd, self.S):
            if k % HAD:
                fail(f"input width {k} is not a multiple of {HAD}; only the routed down_proj input is padded")
        if self.EI % 16 or self.H % 16:
            fail("moe_intermediate_size and hidden_size must be multiples of 16")


def source_spec(geo, layer):
    """Expected BF16 source tensors of one layer: name -> (dtype, shape)."""
    H, p = geo.H, f"backbone.layers.{layer}."
    m = p + "mixer."
    want = {p + "norm.weight": ("BF16", (H,))}
    t = geo.types[layer]
    if t == "mamba":
        want.update({m + "in_proj.weight": ("BF16", (geo.in_n, H)), m + "out_proj.weight": ("BF16", (H, geo.I)),
                     m + "conv1d.weight": ("BF16", (geo.CD, 1, geo.ck)), m + "conv1d.bias": ("BF16", (geo.CD,)),
                     m + "A_log": ("BF16", (geo.heads,)), m + "D": ("BF16", (geo.heads,)),
                     m + "dt_bias": ("BF16", (geo.heads,)), m + "norm.weight": ("BF16", (geo.I,))})
    elif t == "attention":
        q, kv = geo.nq * geo.ahd, geo.nkv * geo.ahd
        want.update({m + "q_proj.weight": ("BF16", (q, H)), m + "k_proj.weight": ("BF16", (kv, H)),
                     m + "v_proj.weight": ("BF16", (kv, H)), m + "o_proj.weight": ("BF16", (H, q))})
    else:
        want.update({m + "gate.weight": ("BF16", (geo.E, H)), m + "gate.e_score_correction_bias": ("F32", (geo.E,)),
                     m + "shared_experts.up_proj.weight": ("BF16", (geo.S, H)),
                     m + "shared_experts.down_proj.weight": ("BF16", (H, geo.S))})
        for e in range(geo.E):
            want[m + f"experts.{e}.up_proj.weight"] = ("BF16", (geo.EI, H))
            want[m + f"experts.{e}.down_proj.weight"] = ("BF16", (H, geo.EI))
    return want


def head_spec(geo):
    return {"backbone.embeddings.weight": ("BF16", (geo.V, geo.H)), "backbone.norm_f.weight": ("BF16", (geo.H,)),
            "lm_head.weight": ("BF16", (geo.V, geo.H))}


def build_plan(src, geo):
    """shard name -> (layer or None, expected source spec). Fails on any inventory difference except mtp.*."""
    plan = {"model-head.safetensors": (None, head_spec(geo))}
    for l in range(geo.L):
        plan[f"model-layer-{l:03d}.safetensors"] = (l, source_spec(geo, l))
    want = {}
    for _, spec in plan.values():
        want.update(spec)
    dropped = sorted(n for n in src.tensors if n.startswith("mtp.") or ".mtp." in n)
    for n in sorted(set(src.tensors) - set(dropped)):
        if n not in want:
            fail(f"unexpected source tensor '{n}'")
    for n, (dt, shape) in want.items():
        if n not in src.tensors:
            fail(f"missing source tensor '{n}'")
        if src.tensors[n][3] != dt or src.tensors[n][4] != shape:
            fail(f"source tensor '{n}' is {src.tensors[n][3]} {list(src.tensors[n][4])}, expected {dt} {list(shape)}")
    return plan, dropped


# ----------------------------------------------------------------------------------------------- quantization
def bf16_to_f32(words):
    return torch.from_numpy((words.astype(np.uint32) << 16).view(np.float32))


class Quantizer:
    def __init__(self, geo, rtn_lib, threads, err_log):
        self.ks = sorted({geo.H, geo.I, geo.nq * geo.ahd, geo.S, geo.EI_pad})
        self.signs = {k: Q.signs_for_k(k) for k in self.ks}
        self.h128 = Q.make_hadamard(HAD, torch.device("cpu"))
        self.solve_native = GEMMA.load_rust_rtn(Path(rtn_lib), threads, None) if rtn_lib else None
        self.err = open(err_log, "a") if err_log else None

    def unrotate(self, w_rot, k):
        n, kk = w_rot.shape
        return (w_rot.reshape(-1, HAD) @ self.h128).reshape(n, kk) * self.signs[kk].float()

    def log(self, layer, name, w, rec_rot):
        if self.err is None:
            return
        k = w.shape[1]
        d = self.unrotate(rec_rot, rec_rot.shape[1])[:, :k] - w
        e2, w2 = float(d.double().pow(2).sum()), float(w.double().pow(2).sum())
        self.err.write(json.dumps({"layer": layer, "name": name, "n": w.numel(), "err2": e2, "w2": w2,
                                   "rel": math.sqrt(e2 / max(w2, 1e-30))}) + "\n")

    def int8(self, layer, name, words):
        w = bf16_to_f32(words)
        q, s = CUT.quant_i8_had128(w, {w.shape[1]: self.signs[w.shape[1]].float()}, self.h128, torch.device("cpu"))
        self.log(layer, name, w, q.float() * s[:, None])
        return q.numpy(), s.numpy()

    def xebit4(self, layer, name, words, k_store):
        """One [N, K] BF16 matrix -> (q_pack [K_store/8, N] u32, u_pack [K_store/64, N] u16, d_row [N] f32)."""
        w = bf16_to_f32(words)
        n, k = w.shape
        wp = torch.nn.functional.pad(w, (0, k_store - k)) if k_store != k else w
        w_rot = Q.rotate_had_noperm(wp, self.signs[k_store])
        if self.solve_native:
            d, qv, uv = self.solve_native(w_rot.contiguous())
        else:
            d, qv, uv, _ = Q.rtn_g16_solve(w_rot, 4)
        rec = ((qv.float() - 8.0).reshape(n, -1, Q.GROUP_SIZE) * (uv.float() + 1.0).unsqueeze(-1)).reshape(n, k_store) \
            * d[:, None]
        qp, up = Q.pack_xebit4_batch(qv.unsqueeze(0), uv.unsqueeze(0))
        drift = float((Q.unpack_xebit4_batch(qp, up).float()[0] * d[:, None] - rec).abs().max())
        if drift > 1e-4:
            fail(f"'{name}': XeBit4 pack/unpack round trip drift {drift}")
        self.log(layer, name, w, rec)
        return qp[0].numpy().view(np.uint32), up[0].numpy().view(np.uint16), d.numpy()

    def layer_entries(self, geo, layer, raw):
        """Quantized and copied tensors of one shard as (name, dtype, shape, array) tuples."""
        out = []
        p = f"backbone.layers.{layer}.mixer." if layer is not None else None
        linear = set()
        if layer is not None and geo.types[layer] == "moe":
            for proj, k_store in (("up_proj", geo.H), ("down_proj", geo.EI_pad)):
                parts = [self.xebit4(layer, p + f"experts.{e}.{proj}", raw[p + f"experts.{e}.{proj}.weight"], k_store)
                         for e in range(geo.E)]
                base = p + f"experts.{proj}."
                out += [(base + "q_pack", "I32", np.stack([x[0] for x in parts])),
                        (base + "u_pack", "U16", np.stack([x[1] for x in parts])),
                        (base + "d_row", "F32", np.stack([x[2] for x in parts]))]
                linear |= {p + f"experts.{e}.{proj}.weight" for e in range(geo.E)}
                del parts
            mods = ("shared_experts.up_proj", "shared_experts.down_proj")
        elif layer is not None and geo.types[layer] == "mamba":
            mods = ("in_proj", "out_proj")
        elif layer is not None:
            mods = ("q_proj", "k_proj", "v_proj", "o_proj")
        else:
            mods = ()
        for mod in mods:
            q, s = self.int8(layer, p + mod, raw[p + mod + ".weight"])
            out += [(p + mod + ".i8_weight", "I8", q), (p + mod + ".i8_scale", "F32", s)]
            linear.add(p + mod + ".weight")
        for name, words in raw.items():
            if name not in linear:
                out.append((name, "BF16" if words.dtype == np.uint16 else "F32", words))
        if self.err:
            self.err.flush()
        return sorted(out)


def quant_config(geo, q):
    return {"quant_method": FORMAT, "format_version": VERSION, "group_size": Q.GROUP_SIZE, "had_block": HAD,
            "had_seed": Q.HAD_SEED, "routed_down_k_pad": geo.EI_pad, "experts_stacked": True, "solver": "rtn",
            "module_formats": MODULE_FORMATS,
            "hadamard_sign_sha256": {str(k): Q.sign_sha256_for_k(k) for k in q.ks},
            "modules_to_not_convert": NOT_CONVERTED}


# ----------------------------------------------------------------------------------------------- command
def cmd_quantize(a):
    torch.set_num_threads(a.threads)
    src = open_source(a.src)
    geo = Geo(src.config)
    plan, dropped = build_plan(src, geo)
    out = Path(a.out)
    prog = RP.load_progress(out, src, VERSION, PROGRESS)
    out.mkdir(parents=True, exist_ok=True)
    for p in out.glob("*.partial"):
        p.unlink()
    if a.layers:
        want = {"model-head.safetensors" if x == "head" else f"model-layer-{int(x):03d}.safetensors"
                for x in a.layers.split(",")}
        if not want <= set(plan):
            fail(f"--layers names unknown shards {sorted(want - set(plan))}")
    else:
        want = set(plan)
    todo = [s for s in sorted(plan) if s in want and not (
        s in prog["shards"] and (out / s).exists() and (out / s).stat().st_size == prog["shards"][s]["bytes"]
        and (not a.rehash or RP.file_sha256(out / s) == prog["shards"][s]["sha256"]))]
    print(f"source {a.src}: {len(src.tensors)} tensors, {len(dropped)} mtp.* tensors not converted; "
          f"{len(plan)} output shards, {len(todo)} to write", flush=True)
    q = Quantizer(geo, a.rtn_lib, a.threads, a.err_log)
    t0 = time.time()
    with ThreadPoolExecutor(1) as pre:
        fut = pre.submit(src.read, list(plan[todo[0]][1])) if todo else None
        for i, shard in enumerate(todo):
            tl = time.time()
            raw = fut.result()
            if i + 1 < len(todo):
                fut = pre.submit(src.read, list(plan[todo[i + 1]][1]))
            tf = time.time() - tl
            entries = q.layer_entries(geo, plan[shard][0], raw)
            del raw
            tq = time.time() - tl - tf
            sha, size = RP.write_safetensors(
                out / shard, [(n, dt, arr.shape, arr.nbytes, iter([arr])) for n, dt, arr in entries], FORMAT)
            prog["shards"][shard] = {"sha256": sha, "bytes": size, "tensors": len(entries)}
            RP.save_json(out / PROGRESS, prog)
            del entries
            print(f"[{i + 1}/{len(todo)}] {shard}: {size / 2**20:.1f} MiB, wait {tf:.1f}s quant+write {tq:.1f}s, "
                  f"total {time.time() - t0:.0f}s", flush=True)
    missing = [s for s in plan if s not in prog["shards"] or not (out / s).exists()]
    if missing:
        print(f"partial: {len(plan) - len(missing)}/{len(plan)} shards written; rerun without --layers to finish")
        return
    weight_map = {}
    for shard in plan:
        p = out / shard
        with open(p, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            weight_map.update({k: shard for k in json.loads(f.read(n)) if k != "__metadata__"})
    total = sum(v["bytes"] for v in prog["shards"].values())
    RP.save_json(out / "model.safetensors.index.json", {"metadata": {"total_size": total, "xe_format": FORMAT},
                                                        "weight_map": dict(sorted(weight_map.items()))})
    cfg = dict(src.config)
    cfg["quantization_config"] = quant_config(geo, q)
    RP.save_json(out / "config.json", cfg)
    for f in AUX_FILES:
        b = src._file(f)
        if b is not None:
            (out / f).write_bytes(b)
    prog["complete"] = True
    RP.save_json(out / PROGRESS, prog)
    print(f"quantize complete: {len(plan)} shards, {len(weight_map)} tensors, {total / 2**30:.2f} GiB -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("quantize", help="quantize SRC into OUT (resumable)")
    r.add_argument("src", help="local BF16 directory or hf://<repo>@<40-hex revision>")
    r.add_argument("out")
    r.add_argument("--layers", help="comma-separated layer indices and/or 'head' to write now (the rest later)")
    r.add_argument("--rtn-lib", help="native RTN solver built from tools/quantize_gemma4_rtn.rs (byte-identical, faster)")
    r.add_argument("--threads", type=int, default=8)
    r.add_argument("--err-log", help="append per-matrix weight error vs BF16 (JSON lines)")
    r.add_argument("--rehash", action="store_true", help="re-hash finished shards before skipping them")
    a = ap.parse_args()
    try:
        cmd_quantize(a)
    except RP.RepackError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
