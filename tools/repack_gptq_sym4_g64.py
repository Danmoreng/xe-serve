#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Lossless repack of a symmetric GPTQ INT4 g64 NemotronH checkpoint into the xe-serve `gptq_sym4_g64` format.

    python3 tools/repack_gptq_sym4_g64.py repack SRC_DIR OUT_DIR
    python3 tools/repack_gptq_sym4_g64.py verify SRC_DIR OUT_DIR MODULE [MODULE ...]

Format contract: docs/QUANTIZING-MODELS.md section 1.5. Codes and BF16 scales are kept bit-for-bit; only the nibble
order inside each 32-bit word changes (GPTQ low-first -> Xe2 DPAS interleaved, the XeBit4 order), routed experts are
stacked per layer as [E, ...], and `qzeros` / `g_idx` are checked and dropped (the format fixes zero point 8 and
group = k // 64). Every other tensor is copied byte-for-byte.

Fail-closed source checks: quantization_config is exactly gptq / bits 4 / group_size 64 / sym / desc_act false with
modules_to_not_convert [backbone.embeddings, lm_head]; every quantized linear has the four GPTQ tensors with the
declared dtypes and shapes; qzeros are all zero; g_idx == arange(K) // 64; every scale is finite; routed experts of a
layer are 0..E-1 with one shape; no `mtp.` tensors. The xe-serve loader validates the full tensor inventory of the
output.

Streaming and resume: one output shard per decoder layer plus one for embeddings / norm_f / lm_head. Tensors are read
through numpy memmaps one tensor (or one expert) at a time and written sequentially, so host RAM stays near one
tensor. Each shard is written to `<name>.partial` and renamed when complete; `xe_repack_progress.json` records size and
SHA-256 of every finished shard. A rerun skips finished shards and produces identical bytes, so a partial run
converges. `verify` dequantizes modules from both directories in FP32 and compares the bytes.

Requires numpy only.
"""
import argparse
import hashlib
import json
import os
import re
import struct
import sys
from pathlib import Path

import numpy as np

FORMAT = "gptq_sym4_g64"
GROUP = 64
ZERO_POINT = 8
HEAD_TENSORS = ("backbone.embeddings.weight", "backbone.norm_f.weight", "lm_head.weight")
NOT_CONVERTED = ["backbone.embeddings", "lm_head"]
AUX_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "LICENSE")
PROGRESS = "xe_repack_progress.json"
DTYPES = {"I32": np.dtype("<u4"), "BF16": np.dtype("<u2"), "F32": np.dtype("<u4")}  # raw words; bytes are copied
EXPERT_RE = re.compile(r"^(backbone\.layers\.(\d+)\.mixer\.experts)\.(\d+)\.(up_proj|down_proj)$")
LAYER_RE = re.compile(r"^backbone\.layers\.(\d+)\.")
CHUNK = 64 << 20

# Xe2 DPAS interleaved order (XeBit4 q_pack): K offset j of a word sits at bit 8j (j < 4) or 8(j - 4) + 4 (j >= 4).
# GPTQ low-first order: K offset j sits at bit 4j.
XE_SHIFT = [0, 8, 16, 24, 4, 12, 20, 28]


class RepackError(RuntimeError):
    pass


def fail(msg):
    raise RepackError(msg + " (fail-closed)")


# ----------------------------------------------------------------------------------------------- safetensors I/O
class Source:
    """Header-only view of a sharded safetensors checkpoint; tensor bytes are memmapped on demand."""

    def __init__(self, d, require_index=True):
        self.dir = Path(d)
        idx = self.dir / "model.safetensors.index.json"
        self.tensors = {}
        if idx.is_file():
            weight_map = json.loads(idx.read_text())["weight_map"]
        elif require_index:
            fail(f"{idx} not found")
        else:  # a partial repack output: read every finished shard
            weight_map = {}
            for p in sorted(self.dir.glob("*.safetensors")):
                with open(p, "rb") as f:
                    n = struct.unpack("<Q", f.read(8))[0]
                    weight_map.update({k: p.name for k in json.loads(f.read(n)) if k != "__metadata__"})
        for shard in sorted(set(weight_map.values())):
            path = self.dir / shard
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(n))
            size = path.stat().st_size
            for name, t in header.items():
                if name == "__metadata__":
                    continue
                if weight_map.get(name) != shard:
                    fail(f"tensor '{name}' in {shard} is not mapped to that shard by the index")
                a, b = t["data_offsets"]
                if t["dtype"] not in DTYPES:
                    fail(f"tensor '{name}' has unsupported dtype {t['dtype']}")
                want = DTYPES[t["dtype"]].itemsize * int(np.prod(t["shape"], dtype=np.int64))
                if b - a != want or 8 + n + b > size:
                    fail(f"tensor '{name}' byte range [{a}, {b}) does not match dtype x shape or the file size")
                self.tensors[name] = (path, 8 + n + a, t["dtype"], tuple(t["shape"]))
        if set(weight_map) != set(self.tensors):
            fail("index weight_map and shard headers list different tensors")
        # Identity for resume: resolved directory plus size and mtime of every shard (content hashing 17 GB up front
        # would double the run time). A different directory or a rewritten shard gives a different id.
        ident = [str(self.dir.resolve())] + [f"{s}:{(self.dir / s).stat().st_size}:{(self.dir / s).stat().st_mtime_ns}"
                                             for s in sorted(set(weight_map.values()))]
        self.source_id = hashlib.sha256("\n".join(ident).encode()).hexdigest()

    def array(self, name):
        path, off, dt, shape = self.tensors[name]
        return np.memmap(path, dtype=DTYPES[dt], mode="r", offset=off, shape=shape)


def write_safetensors(path, entries, xe_format=FORMAT):
    """entries: list of (name, dtype, shape, nbytes, chunk_iter). Header keys sorted; data in list order."""
    header, off = {"__metadata__": {"format": "pt", "xe_format": xe_format}}, 0
    for name, dt, shape, nbytes, _ in entries:
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + nbytes]}
        off += nbytes
    hb = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    h = hashlib.sha256()
    tmp = path.with_name(path.name + ".partial")
    try:
        with open(tmp, "wb") as f:
            for piece in (struct.pack("<Q", len(hb)), hb):
                f.write(piece)
                h.update(piece)
            for name, _, _, nbytes, chunks in entries:
                written = 0
                for c in chunks:
                    b = memoryview(np.ascontiguousarray(c)).cast("B")
                    f.write(b)
                    h.update(b)
                    written += len(b)
                if written != nbytes:
                    fail(f"internal: tensor '{name}' wrote {written} bytes, expected {nbytes}")
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, path)
    return h.hexdigest(), path.stat().st_size


def raw_chunks(arr):
    flat = arr.reshape(-1)
    step = max(1, CHUNK // flat.itemsize)
    for i in range(0, flat.size, step):
        yield np.array(flat[i:i + step])


# ----------------------------------------------------------------------------------------------- nibble permutation
def gptq_to_xe(words):
    w = np.asarray(words, dtype=np.uint32)
    out = np.zeros_like(w)
    for j in range(8):
        out |= ((w >> np.uint32(4 * j)) & np.uint32(0xF)) << np.uint32(XE_SHIFT[j])
    return out


def xe_to_gptq(words):
    w = np.asarray(words, dtype=np.uint32)
    out = np.zeros_like(w)
    for j in range(8):
        out |= ((w >> np.uint32(XE_SHIFT[j])) & np.uint32(0xF)) << np.uint32(4 * j)
    return out


def codes_from_words(words, shifts):
    """[K/8, N] words -> [K, N] int32 codes in [-8, 7]."""
    rows, n = words.shape
    w = np.asarray(words, dtype=np.uint32)
    c = np.stack([(w >> np.uint32(s)) & np.uint32(0xF) for s in shifts], axis=1)
    return c.reshape(rows * 8, n).astype(np.int32) - ZERO_POINT


def dequant(words, scales_bf16, shifts):
    """FP32 [K, N]: bf16 scale of group k // 64 times (nibble - 8). Exact: an 8-bit mantissa times |q| <= 8."""
    s = (np.asarray(scales_bf16, dtype=np.uint32) << np.uint32(16)).view(np.float32)
    return np.repeat(s, GROUP, axis=0) * codes_from_words(words, shifts).astype(np.float32)


# ----------------------------------------------------------------------------------------------- plan
def check_config(cfg):
    q = cfg.get("quantization_config")
    if not isinstance(q, dict):
        fail("config.json has no quantization_config")
    want = {"quant_method": "gptq", "bits": 4, "group_size": GROUP, "sym": True, "desc_act": False}
    for k, v in want.items():
        if q.get(k) != v or type(q.get(k)) is not type(v):
            fail(f"quantization_config.{k} = {q.get(k)!r}, expected {v!r}")
    if q.get("lm_head_quantized", False) is not False:
        fail("quantization_config.lm_head_quantized must be false")
    if sorted(q.get("modules_to_not_convert", [])) != sorted(NOT_CONVERTED):
        fail(f"quantization_config.modules_to_not_convert must be exactly {NOT_CONVERTED}")
    unknown = set(q) - set(want) - {"lm_head_quantized", "modules_to_not_convert", "damp_percent"}
    if unknown:
        fail(f"unknown quantization_config fields {sorted(unknown)}")
    if cfg.get("model_type") != "nemotron_h":
        fail(f"model_type {cfg.get('model_type')!r} is not nemotron_h")


def linear_shapes(src, m):
    """Header checks for one GPTQ linear; returns (K, N)."""
    parts = {s: src.tensors.get(f"{m}.{s}") for s in ("qweight", "qzeros", "scales", "g_idx")}
    for s, t in parts.items():
        if t is None:
            fail(f"linear '{m}' is missing '{m}.{s}'")
    k8, n = parts["qweight"][3]
    K = 8 * k8
    want = {"qweight": ("I32", (k8, n)), "qzeros": ("I32", (K // GROUP, n // 8)),
            "scales": ("BF16", (K // GROUP, n)), "g_idx": ("I32", (K,))}
    if K % GROUP or n % 8:
        fail(f"linear '{m}' K={K} N={n}: K must be a multiple of {GROUP} and N of 8")
    for s, (dt, shape) in want.items():
        if parts[s][2] != dt or parts[s][3] != shape:
            fail(f"tensor '{m}.{s}' is {parts[s][2]} {list(parts[s][3])}, expected {dt} {list(shape)}")
    return K, n


def build_plan(src, n_experts):
    gptq_suffix = (".qweight", ".qzeros", ".scales", ".g_idx")
    linears = sorted({n.rsplit(".", 1)[0] for n in src.tensors if n.endswith(gptq_suffix)})
    shards = {}  # shard file -> list of output specs

    def shard_of(name):
        m = LAYER_RE.match(name)
        if m:
            return f"model-layer-{int(m.group(1)):03d}.safetensors"
        if name in HEAD_TENSORS:
            return "model-head.safetensors"
        fail(f"tensor '{name}' is neither a decoder-layer tensor nor one of {list(HEAD_TENSORS)}")

    for name in src.tensors:
        if name.startswith("mtp.") or ".mtp." in name:
            fail(f"tensor '{name}' belongs to an MTP layer, which this format does not define")
        if not name.endswith(gptq_suffix):
            if src.tensors[name][2] not in ("BF16", "F32"):
                fail(f"pass-through tensor '{name}' must be BF16 or F32, got {src.tensors[name][2]}")
            shards.setdefault(shard_of(name), []).append(("copy", name, name))
    experts = {}
    for m in linears:
        K, N = linear_shapes(src, m)
        em = EXPERT_RE.match(m)
        if em:
            experts.setdefault((em.group(1), em.group(4)), {})[int(em.group(3))] = (m, K, N)
        else:
            shards.setdefault(shard_of(m + ".qweight"), []).append(("linear", m, (K, N)))
    for (base, proj), ex in experts.items():
        if sorted(ex) != list(range(n_experts)):
            fail(f"{base}.*.{proj}: experts {sorted(ex)[:4]}... are not exactly 0..{n_experts - 1}")
        if len({(K, N) for _, K, N in ex.values()}) != 1:
            fail(f"{base}.*.{proj}: experts have different shapes")
        _, K, N = ex[0]
        mods = [ex[e][0] for e in range(n_experts)]
        shards.setdefault(shard_of(base + "."), []).append(("experts", f"{base}.{proj}", (K, N, mods)))
    return shards


def entries_for(src, specs):
    """Expands one shard's specs into write_safetensors entries, sorted by output tensor name."""
    out = []
    for kind, name, arg in specs:
        if kind == "copy":
            _, _, dt, shape = src.tensors[name]
            nb = DTYPES[dt].itemsize * int(np.prod(shape, dtype=np.int64))
            out.append((name, dt, shape, nb, lambda n=name: raw_chunks(src.array(n))))
        elif kind == "linear":
            K, N = arg
            out.append((f"{name}.q_pack", "I32", (K // 8, N), K // 2 * N,
                        lambda m=name: (q_pack_of(src, x) for x in [m])))
            out.append((f"{name}.q_scale", "BF16", (K // GROUP, N), K // GROUP * N * 2,
                        lambda m=name: (q_scale_of(src, x) for x in [m])))
        else:
            K, N, mods = arg
            E = len(mods)
            out.append((f"{name}.q_pack", "I32", (E, K // 8, N), E * (K // 2) * N,
                        lambda ms=mods: (q_pack_of(src, m) for m in ms)))
            out.append((f"{name}.q_scale", "BF16", (E, K // GROUP, N), E * (K // GROUP) * N * 2,
                        lambda ms=mods: (q_scale_of(src, m) for m in ms)))
    out.sort(key=lambda e: e[0])
    return [(n, dt, shape, nb, make()) for n, dt, shape, nb, make in out]


def q_pack_of(src, m):
    qw = np.array(src.array(f"{m}.qweight"))
    K = qw.shape[0] * 8
    if np.any(np.array(src.array(f"{m}.qzeros"))):
        fail(f"'{m}.qzeros' is not all zero; the format fixes zero point {ZERO_POINT} and accepts only zero-filled qzeros")
    if not np.array_equal(np.array(src.array(f"{m}.g_idx")).view(np.int32), np.arange(K, dtype=np.int32) // GROUP):
        fail(f"'{m}.g_idx' is not arange(K) // {GROUP} (act-order or a different group size)")
    xe = gptq_to_xe(qw)
    if not np.array_equal(xe_to_gptq(xe), qw):
        fail(f"internal: nibble permutation of '{m}' does not round-trip")
    return xe


def q_scale_of(src, m):
    s = np.array(src.array(f"{m}.scales"))
    if np.any((s & 0x7F80) == 0x7F80):
        fail(f"'{m}.scales' holds Inf or NaN")
    return s


# ----------------------------------------------------------------------------------------------- commands
def load_progress(out, src, fmt=FORMAT, progress=PROGRESS):
    p = out / progress
    if not p.exists():
        if out.exists() and any(out.iterdir()):
            fail(f"{out} exists, is not empty and has no {progress}; use a new output directory")
        return {"format": fmt, "source_id": src.source_id, "shards": {}, "complete": False}
    prog = json.loads(p.read_text())
    if prog.get("format") != fmt or prog.get("source_id") != src.source_id:
        fail(f"{p} belongs to a different source checkpoint or format")
    return prog


def save_json(path, obj):
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def cmd_repack(a):
    srcdir, out = Path(a.src), Path(a.out)
    cfg = json.loads((srcdir / "config.json").read_text())
    check_config(cfg)
    src = Source(srcdir)
    plan = build_plan(src, int(cfg["n_routed_experts"]))
    prog = load_progress(out, src)
    out.mkdir(parents=True, exist_ok=True)
    for p in out.glob("*.partial"):
        p.unlink()
    only = set(a.only.split(",")) if a.only else None
    if only and not only <= set(plan):
        fail(f"--only names unknown shards {sorted(only - set(plan))}")
    weight_map = {}
    for i, (shard, specs) in enumerate(sorted(plan.items())):
        entries = entries_for(src, specs)
        for e in entries:
            weight_map[e[0]] = shard
        if only and shard not in only:
            continue
        done = prog["shards"].get(shard)
        path = out / shard
        if done and path.exists() and path.stat().st_size == done["bytes"] and \
                (not a.rehash or file_sha256(path) == done["sha256"]):
            print(f"[{i + 1}/{len(plan)}] {shard}: done earlier, skipped", flush=True)
            continue
        sha, size = write_safetensors(path, entries)
        prog["shards"][shard] = {"sha256": sha, "bytes": size, "tensors": len(entries)}
        save_json(out / PROGRESS, prog)
        print(f"[{i + 1}/{len(plan)}] {shard}: {len(entries)} tensors, {size / 2**20:.1f} MiB", flush=True)
    missing = [s for s in plan if s not in prog["shards"] or not (out / s).exists()]
    if missing:
        print(f"partial: {len(plan) - len(missing)}/{len(plan)} shards written; rerun without --only to finish")
        return
    total = sum(v["bytes"] for v in prog["shards"].values())
    save_json(out / "model.safetensors.index.json", {"metadata": {"total_size": total, "xe_format": FORMAT},
                                                     "weight_map": dict(sorted(weight_map.items()))})
    cfg = dict(cfg)
    cfg["quantization_config"] = {"quant_method": FORMAT, "bits": 4, "group_size": GROUP, "sym": True,
                                  "zero_point": ZERO_POINT, "scale_dtype": "bfloat16",
                                  "nibble_order": "xe2_dpas_interleaved", "experts_stacked": True,
                                  "modules_to_not_convert": NOT_CONVERTED}
    save_json(out / "config.json", cfg)
    for f in AUX_FILES:
        if (srcdir / f).is_file():
            (out / f).write_bytes((srcdir / f).read_bytes())
    prog["complete"] = True
    save_json(out / PROGRESS, prog)
    print(f"repack complete: {len(plan)} shards, {len(weight_map)} tensors, {total / 2**30:.2f} GiB -> {out}")


def cmd_verify(a):
    src, dst = Source(a.src), Source(a.out, require_index=False)
    bad = 0
    for m in a.modules:
        if f"{m}.qweight" not in src.tensors:
            fail(f"'{m}' is not a GPTQ linear of {a.src}")
        ref = dequant(src.array(f"{m}.qweight"), src.array(f"{m}.scales"), [4 * j for j in range(8)])
        em = EXPERT_RE.match(m)
        if em:
            base, e = f"{em.group(1)}.{em.group(4)}", int(em.group(3))
            qp, qs = dst.array(f"{base}.q_pack")[e], dst.array(f"{base}.q_scale")[e]
        else:
            qp, qs = dst.array(f"{m}.q_pack"), dst.array(f"{m}.q_scale")
        got = dequant(qp, qs, XE_SHIFT)
        same = ref.shape == got.shape and ref.tobytes() == got.tobytes()
        bad += not same
        print(f"{'OK  ' if same else 'DIFF'} {m}: K x N = {ref.shape[0]} x {ref.shape[1]}, "
              f"{ref.size} weights, dequant bytes {'identical' if same else 'differ'}, "
              f"sha256 {hashlib.sha256(got.tobytes()).hexdigest()[:16]}")
    if bad:
        sys.exit(f"verify: {bad} of {len(a.modules)} modules differ")
    print(f"verify: {len(a.modules)} modules bit-identical")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("repack", help="repack SRC into a new OUT directory (resumable)")
    r.add_argument("src")
    r.add_argument("out")
    r.add_argument("--rehash", action="store_true", help="re-hash finished shards before skipping them")
    r.add_argument("--only", help="comma-separated output shard names to write now (the rest on a later run)")
    v = sub.add_parser("verify", help="compare FP32 dequant of MODULEs between SRC and OUT bit-for-bit")
    v.add_argument("src")
    v.add_argument("out")
    v.add_argument("modules", nargs="+", help="source module names, e.g. backbone.layers.1.mixer.experts.3.up_proj")
    a = ap.parse_args()
    try:
        (cmd_repack if a.cmd == "repack" else cmd_verify)(a)
    except RepackError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
