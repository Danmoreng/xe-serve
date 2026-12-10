#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Pinned Qwen3.8-Flash-Next multi-tier XeBit producer (XeBit3 / XeBit4.3 / XeBit4).

Streams the pinned FP8 source shards from Hugging Face one at a time, re-quantizes the routed MoE
experts and the dense projections (Hadamard-128 + group-16, exact per-group MSE search on an Intel XPU),
rebuilds the PLE n-gram table as a 4-bit LM4 table, and writes a checkpoint that `xe-serve` loads.
The pinned source is never mutated. Every output shard is read back and compared byte for byte.

Tiers: xebit3 (gate_up 3-bit, down 3-bit), xebit4.3 (3 / 4), xebit4 (4 / 4). Dense projections are 4-bit.

Everything the run writes lives under --work-dir (state, caches, locks) and --out-dir (the checkpoint).
Nothing is read from or written to a fixed path.

Typical run (one XPU, about 90 GiB free for the checkpoint, about 25 GiB for streamed shards):

  python3 tools/quantize_qwen38_flashnext.py --work-dir ~/fn-work --inventory
  python3 tools/quantize_qwen38_flashnext.py --work-dir ~/fn-work --calibrate-lm4
  python3 tools/quantize_qwen38_flashnext.py --work-dir ~/fn-work --build-search-lib
  python3 tools/quantize_qwen38_flashnext.py --work-dir ~/fn-work --tier xebit3 --dry-run
  python3 tools/quantize_qwen38_flashnext.py --work-dir ~/fn-work --tier xebit3 --out-dir ~/models/fn-xebit3 --pilot
  python3 tools/quantize_qwen38_flashnext.py --work-dir ~/fn-work --tier xebit3 --out-dir ~/models/fn-xebit3

The last command resumes from the per-shard commit records in the work dir, so an interrupted run
continues where it stopped. A run for another tier reuses the first run's LM4 table with
`--reuse-ple <out-dir>/ngram_lm4_row160.bin`, which skips 31 pure-PLE shard downloads.
`--device` picks the XPU (default 0). Missing inputs (inventory, LM4 fit, solver library, oracles) are
created on first use; the explicit stage flags above only run that stage.
"""
import argparse
import collections
import concurrent.futures as cf
import contextlib
import ctypes
import errno
import fcntl
import hashlib
import json
import math
import os
import re
import runpy
import shutil
import struct
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))

# Public, pinned source. Changing either value starts a new result generation.
HF_REPO = "Qwen/Qwen3.8-Flash-Next-FP8"
HF_REVISION = "7fb48d708ca6cd8eeed8f4db0433be18af96984f"

EXP = re.compile(r"(.+\.mlp\.experts)\.(\d+)\.(gate|up|down)_proj\.weight")
LM4_BASE = "model.language_model.layers.1.ple.ple_embedding."
LM4_ROWS = 2500012
LM4_HDR = 4096
PLE = re.compile(re.escape(LM4_BASE) + r"ngram_embedding\.shard_(\d+)\.weight")
DENSE = re.compile(
    r"(?:\.(?:self_attn\.[qkvo]_proj|linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)"
    r"|mlp\.shared_expert\.(?:up|gate|down)_proj)|^mtp\.fc_(?:embedding|hidden))\.weight$"
)
CHECK = {0, 1, 2, 12, 24, 36, 47}
SIGN_KS = (128, 256, 512, 640, 2560, 6144, 10240)
BYTES_PER = {"I64": 8, "I32": 4, "U16": 2, "BF16": 2, "F32": 4}
EOS_ID_GATHER_TOKENS = [248044, 17, 42, 248044, 22102]
SOURCE_FILES_TO_COPY = {
    "LICENSE", "chat_template.jinja", "tokenizer.json", "tokenizer_config.json",
    "vocab.json", "merges.txt", "generation_config.json", "preprocessor_config.json",
    "video_preprocessor_config.json",
}

TIERS = {
    "xebit3": {
        "cli": "xebit3",
        "name": "XeBit3",
        "gate_up_bits": 3,
        "down_bits": 3,
        "gate_up_format": "xebit3_g16_v1",
        "down_format": "xebit3_g16_v1",
        "mtp_moe_bits": 3,
        "algorithm": "xe3-mse5-dense4-mse6-v1",
    },
    "xebit4.3": {
        "cli": "xebit4.3",
        "name": "XeBit4.3",
        "gate_up_bits": 3,
        "down_bits": 4,
        "gate_up_format": "xebit3_g16_v1",
        "down_format": "hf_int4_g16/1",
        "mtp_moe_bits": {"gate_up": 3, "down": 4},
        "algorithm": "xe4.3-gu3mse5-dn4mse6-dense4-mse6-v1",
    },
    "xebit4": {
        "cli": "xebit4",
        "name": "XeBit4",
        "gate_up_bits": 4,
        "down_bits": 4,
        "gate_up_format": "hf_int4_g16/1",
        "down_format": "hf_int4_g16/1",
        "mtp_moe_bits": 4,
        "algorithm": "xe4-mse6-dense4-mse6-v1",
    },
}


# ---------------------------------------------------------------------------
# Locations: one frozen record, built once from the command line.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Paths:
    work: Path          # per-shard commit records, caches, locks, derived inputs
    source: Path        # cached HF index and safetensors headers of the pinned revision
    tmp: Path           # streamed source shards (deleted after each shard commits)
    search_lib: Path    # SYCL group-search solver (built from tools/flashnext_group_search.cpp)
    gpu_lock: Path      # flock file so two producers never share one XPU
    device: str         # torch XPU device string
    repo: str
    revision: str
    tmp_budget_gib: int

    @property
    def url(self):
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/"

    @property
    def lm4_fit(self):
        return self.work / "lm4-fit.json"

    @property
    def oracle_npz(self):
        return self.work / "source-expert-oracle.npz"

    @property
    def oracle_gather(self):
        return self.work / "oracle-gather.bf16"


P: Paths | None = None


def make_paths(args) -> Paths:
    work = Path(args.work_dir).expanduser().resolve()
    return Paths(
        work=work,
        source=Path(args.source_dir).expanduser().resolve() if args.source_dir else work / "source",
        tmp=Path(args.tmp_dir).expanduser().resolve() if args.tmp_dir else work / "stream",
        search_lib=Path(args.search_lib).expanduser().resolve() if args.search_lib else work / "search.so",
        gpu_lock=Path(args.gpu_lock).expanduser().resolve() if args.gpu_lock else work / "gpu.lock",
        device=f"xpu:{args.device}",
        repo=args.hf_repo,
        revision=args.hf_revision,
        tmp_budget_gib=args.tmp_budget_gib,
    )


# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------
def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def syncdir(p):
    fd = os.open(p, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic(p, data):
    p = Path(p)
    tmp = p.with_suffix(p.suffix + ".part")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
    syncdir(p.parent)


def writej(p, obj):
    atomic(p, json.dumps(obj, indent=1, sort_keys=True, allow_nan=False).encode() + b"\n")


def loadj(p):
    return json.loads(Path(p).read_bytes())


def read_range(fn, a, n):
    b = a + n - 1
    req = urllib.request.Request(P.url + fn + f"?span={a}-{b}", headers={"Range": f"bytes={a}-{b}"})
    with urllib.request.urlopen(req, timeout=100) as r:
        assert r.status == 206 and r.headers["Content-Range"].startswith(f"bytes {a}-{b}/")
        data = r.read(n + 1)
        assert len(data) == n
        return data


def require(path: Path, stage_flag: str):
    if not path.exists():
        sys.exit(f"missing {path}: run with {stage_flag} first")


# ---------------------------------------------------------------------------
# Stage: inventory of the pinned source (index, small files, safetensors headers)
# ---------------------------------------------------------------------------
def inventory():
    from huggingface_hub import HfApi

    P.source.mkdir(parents=True, exist_ok=True)
    files = HfApi().model_info(P.repo, revision=P.revision, files_metadata=True).siblings
    meta = {x.rfilename: [x.size, x.lfs.sha256 if x.lfs else None] for x in files}
    writej(P.source / "files.json", meta)
    for fn, (size, sha) in meta.items():
        if fn.endswith(".safetensors") or fn.startswith(".") or fn == "README.md":
            continue
        p = P.source / fn
        if not p.exists():
            with urllib.request.urlopen(P.url + fn, timeout=120) as r:
                raw = r.read(size + 1)
            assert len(raw) == size
            atomic(p, raw)
        assert p.stat().st_size == size and (not sha or digest(p) == sha)
    wm = loadj(P.source / "model.safetensors.index.json")["weight_map"]

    def fetch_header(fn):
        p = P.source / (fn + ".json")
        if p.exists():
            return
        first = read_range(fn, 0, 262144)
        n = struct.unpack_from("<Q", first)[0]
        hdr = json.loads(first[8:8 + n] if n + 8 <= len(first) else read_range(fn, 8, n))
        hdr.pop("__metadata__", None)
        assert all(wm[k] == fn for k in hdr)
        assert max(t["data_offsets"][1] for t in hdr.values()) + 8 + n == meta[fn][0]
        writej(p, [n + 8, hdr])

    with cf.ThreadPoolExecutor(6) as ex:
        list(ex.map(fetch_header, sorted(set(wm.values()))))
    print("inventory complete", len(wm), time.asctime(), flush=True)


# ---------------------------------------------------------------------------
# Stage: LM4 (4-bit PLE table) calibration and byte tables
# ---------------------------------------------------------------------------
def fp8(scale):
    return (torch.arange(256).byte().view(torch.float8_e4m3fn).float() * scale).numpy()


def calibrate_lm4():
    wm = loadj(P.source / "model.safetensors.index.json")["weight_map"]

    def tensor(key, a=0, n=None):
        fn = wm[LM4_BASE + key]
        off, hdr = loadj(P.source / (fn + ".json"))
        t = hdr[LM4_BASE + key]
        begin, end = t["data_offsets"]
        if n is None:
            n = end - begin
        assert 0 <= a < end - begin and a + n <= end - begin
        return read_range(fn, off + begin + a, n)

    sc = struct.unpack("<f", b"\0\0" + tensor("ngram_embedding.weight_scale"))[0]
    mult = struct.unpack("<3q", tensor("layer_multipliers"))
    vs = struct.unpack("<16Q", tensor("ngram_heads_vocab_sizes"))
    offs = struct.unpack("<16Q", tensor("ngram_heads_offsets"))
    assert tuple(np.cumsum((0,) + vs[:-1])) == offs and sum(vs) <= LM4_ROWS * 128

    # Stratify by shard, using disjoint even/odd shard IDs for fit and holdout.
    def block(i):
        row = (104729 * (i + 7)) % (LM4_ROWS - 2048)
        raw = np.frombuffer(tensor(f"ngram_embedding.shard_{i}.weight", row * 160, 2048 * 160), np.uint8)
        return np.bincount(raw, minlength=256), [i, row, 2048]

    ids = list(range(0, 128, 8)) + list(range(5, 128, 8))
    with cf.ThreadPoolExecutor(6) as ex:
        res = list(ex.map(block, ids))
    train, test = [sum(x[0] for x in half) for half in (res[:16], res[16:])]
    vals = fp8(sc).astype(np.float64)
    finite = np.isfinite(vals)
    assert not (train[~finite].sum() or test[~finite].sum())
    vals[~finite] = 0
    # Start from a zero-centered Gaussian Lloyd-Max shape at this model's RMS.
    z = np.array([.1284, .388, .6568, .9423, 1.2562, 1.618, 2.069, 2.733])
    c = np.r_[-z[::-1], z] * np.sqrt((train @ (vals ** 2)) / train.sum())
    for _ in range(100):
        codes = np.searchsorted((c[1:] + c[:-1]) / 2, vals)
        mass = np.bincount(codes, weights=train, minlength=16)
        assert (mass > 0).all()
        new = np.bincount(codes, weights=train * vals, minlength=16) / mass
        if np.array_equal(new, c):
            break
        c = new
    c = c.astype(np.float32)
    codes = np.searchsorted((c[1:] + c[:-1]) * .5, vals)

    def stats(hist, levels):
        err = (vals - levels[codes]) ** 2
        return float(10 * np.log10((hist @ (vals ** 2)) / (hist @ err)))

    bf = torch.from_numpy(c).bfloat16().float().numpy()
    result = dict(scale=sc, centroids=c.tolist(), train_blocks=[x[1] for x in res[:16]],
                  holdout_blocks=[x[1] for x in res[16:]], holdout_values=int(test.sum()),
                  holdout_snr_db=stats(test, c), holdout_engine_bf16_snr_db=stats(test, bf),
                  rows=LM4_ROWS * 128, num_heads=16, heads_per_ngram=8, head_dim=160,
                  row_bytes=80, ngram_size=3, multipliers=mult, vocab_sizes=vs, offsets=offs)
    assert result["holdout_snr_db"] > 15 and np.all(np.diff(c) > 0)
    writej(P.lm4_fit, result)
    print("LM4 holdout", result["holdout_engine_bf16_snr_db"], flush=True)


def lm4_header(c, eos):
    b = bytearray(LM4_HDR)
    struct.pack_into("<8sIIQIIq3qII", b, 0, b"XE4NGR1\0", 2, 3, c["rows"], 160, 80,
                     eos, *c["multipliers"], 16, 8)
    struct.pack_into("<16Q", b, 72, *c["vocab_sizes"])
    struct.pack_into("<16Q", b, 328, *c["offsets"])
    struct.pack_into("<16f", b, 584, *c["centroids"])
    return b


def lm4_lut(c):
    v = fp8(c["scale"])
    levels = np.array(c["centroids"], np.float32)
    code = np.searchsorted((levels[:-1] + levels[1:]) * .5, v).astype(np.uint16)
    code[~np.isfinite(v)] = 256
    return (code[:, None] << 4 | code[None, :]).ravel()


# ---------------------------------------------------------------------------
# Stage: SYCL group-search solver
# ---------------------------------------------------------------------------
def build_search_lib():
    src = TOOLS / "flashnext_group_search.cpp"
    cxx = os.environ.get("CXX", "icpx")
    P.search_lib.parent.mkdir(parents=True, exist_ok=True)
    cmd = [cxx, "-fsycl", "-O2", "-fPIC", "-shared", str(src), "-o", str(P.search_lib)]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


# ---------------------------------------------------------------------------
# Quantization core (XPU)
# ---------------------------------------------------------------------------
_core = {}


def core():
    """Pack/unpack/RTN reference from tools/quantize_qwen4_xebit.py plus the SYCL group-search solver."""
    if not _core:
        import quantize_qwen4_xebit as ref

        lib = ctypes.CDLL(str(P.search_lib))
        solver = lib.group_search
        solver.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4
        solver.restype = ctypes.c_int
        h = torch.ones((1, 1), dtype=torch.float32)
        for _ in range(7):
            h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
        h *= 128 ** -.5
        _core.update(ref=ref, solver=solver, had=h)
    return _core


@contextlib.contextmanager
def gpu():
    P.gpu_lock.parent.mkdir(parents=True, exist_ok=True)
    with open(P.gpu_lock, "a+b") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        assert torch.xpu.is_available(), "no XPU visible to torch"
        try:
            yield
        finally:
            torch.xpu.synchronize()
            torch.xpu.empty_cache()


def signs_cpu(k: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(101 * 100003 + k)
    return (torch.randint(0, 2, (k,), generator=gen) * 2 - 1).to(torch.int8)


@torch.no_grad()
def quant(values, scales, bits, measure=False, control=False):
    with gpu():
        return _quant(values, scales, bits, measure, control)


def _quant(values, scales, bits, measure=False, control=False):
    c = core()
    ref, solver, had = c["ref"], c["solver"], c["had"]
    dev = P.device
    b, n, k = values.shape
    assert k % 128 == 0 and bits in (3, 4)
    if scales is not None:
        assert values.dtype == torch.uint8 and scales.dtype == torch.bfloat16
        assert scales.shape == (b, n // 128, k // 128) and n % 128 == 0
    with torch.no_grad():
        h = had.to(dev)
        s = signs_cpu(k).to(device=dev, dtype=torch.float32)
        if scales is None:
            assert values.dtype == torch.bfloat16
            x = values.to(dev, torch.float32)
        else:
            # FP8 byte interpretation and the inverse scale are both exact in FP32.
            raw = values.to(dev).view(torch.float8_e4m3fn).float()
            sc = scales.to(dev, torch.float32)
            assert torch.isfinite(sc).all() and (sc >= 0).all()
            x = (raw.reshape(b, n // 128, 128, k // 128, 128) * sc[:, :, None, :, None]).reshape(b, n, k)
        assert torch.isfinite(x).all()
        w = ((x * s).reshape(-1, 128) @ h).reshape(b * n, k).contiguous()
        ratios = (.68, .76, .84, .92, 1.) if bits == 3 else (.76, .82, .88, .94, 1., 1.06)
        ds = w.abs().amax(1).clamp_min(1e-12)[:, None] * torch.tensor(ratios, device=dev) / (48 if bits == 3 else 112)
        err = torch.empty((b * n, len(ratios), k // 16), device=dev)
        us = torch.empty_like(err, dtype=torch.uint8)
        rc = solver(torch.xpu.current_stream().sycl_queue, w.data_ptr(), ds.data_ptr(), err.data_ptr(),
                    us.data_ptr(), b * n, k, len(ratios), bits)
        assert rc == 0
        ri = err.sum(-1).argmin(1)
        row = torch.arange(b * n, device=dev)
        d = ds[row, ri]
        u = us[row, ri]
        step = d[:, None] * (u.float() + 1)
        offset = 1 << (bits - 1)
        q = (torch.round(w.view(b * n, -1, 16) / step[:, :, None]).clamp(-offset, offset - 1) + offset).byte().view(b, n, k)
        if control:
            _, _, _, target = ref.rtn_g16_solve(w[:32], bits)
            actual = ((q.view(b * n, -1)[:32].float() - offset).view(32, -1, 16) * step[:32, :, None]).reshape(32, k)
            # Equivalent minimizers can differ at a tie; compare reconstruction and objective.
            re_ = (target - w[:32]).square().sum(1)
            ae = (actual - w[:32]).square().sum(1)
            assert torch.allclose(re_, ae, rtol=1e-5, atol=1e-12), (re_ - ae).abs().max().item()
        qp, up = getattr(ref, f"pack_xebit{bits}_batch")(q, u.view(b, n, k // 16))
        metrics = None
        if measure or control:
            unpacked = getattr(ref, f"unpack_xebit{bits}_batch")(qp, up)
            expect = ((q.int() - offset).view(b, n, -1, 16) * (u.int().view(b, n, -1, 1) + 1)).view_as(q)
            assert torch.equal(unpacked, expect)
            rec = ((unpacked.float() * d.view(b, n, 1)).reshape(-1, 128) @ h).reshape(b, n, k) * s
            metrics = [float(t.item()) for t in (x.square().sum(dtype=torch.float64),
                       rec.square().sum(dtype=torch.float64), (x * rec).sum(dtype=torch.float64),
                       (x - rec).square().sum(dtype=torch.float64))]
            assert all(math.isfinite(v) for v in metrics)
        result = (qp.cpu(), up.cpu(), d.view(b, n).cpu())
        # Do not retain any live tensors on the shared device between calls.
        return result, metrics


# ---------------------------------------------------------------------------
# Source shard download (checksum-verified, one shard of lookahead)
# ---------------------------------------------------------------------------
def fetch(fn):
    os.environ.update(HF_XET_CHUNK_CACHE_SIZE_BYTES="0", HF_XET_SHARD_CACHE_SIZE_LIMIT="0",
                      HF_XET_CACHE=str(P.work / "xet"), HF_HUB_DISABLE_PROGRESS_BARS="1")
    from huggingface_hub.file_download import get_hf_file_metadata, xet_get

    files = loadj(P.source / "files.json")
    size, sha = files[fn]
    assert sha and fn.startswith("model-") and fn.endswith(".safetensors")
    P.tmp.mkdir(parents=True, exist_ok=True)
    with open(P.work / "download.lock", "a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        p = P.tmp / fn
        part = p.with_suffix(".xet-part")
        if not p.exists():
            other = [x for x in P.tmp.iterdir() if x != part]
            assert sum(x.stat().st_size for x in other) + size < P.tmp_budget_gib * 2 ** 30
            m = get_hf_file_metadata(P.url + fn, token=False, timeout=60)
            assert m.size == size and m.etag == sha and m.xet_file_data
            xet_get(incomplete_path=part, xet_file_data=m.xet_file_data,
                    expected_size=size, headers={}, displayed_filename=fn)
            assert part.stat().st_size == size and digest(part) == sha
            os.rename(part, p)
            syncdir(P.tmp)
        else:
            assert p.stat().st_size == size and digest(p) == sha
        print("source verified", fn, size, flush=True)
        return p


# ---------------------------------------------------------------------------
# Plan, shapes and config contract
# ---------------------------------------------------------------------------
def q_pack_rows(k: int, bits: int) -> int:
    if bits == 4:
        assert k % 8 == 0, f"4-bit K={k} must be divisible by 8"
        return k // 8
    if bits == 3:
        assert k % 32 == 0, f"3-bit K={k} must be divisible by 32"
        return 3 * (k // 32)
    raise ValueError(f"unsupported quantization bits: {bits}")


def hadamard_sign_sha256() -> dict:
    out = {str(k): hashlib.sha256(signs_cpu(k).numpy().tobytes()).hexdigest() for k in SIGN_KS}
    assert out["512"] == "9656c7da1b7e56512dd48f540de6737f19ed24e8013638709865094ac54ee0df"
    return out


def build_quantization_config(tier_cfg: dict, signhash: dict | None = None) -> dict:
    if signhash is None:
        signhash = hadamard_sign_sha256()
    return dict(
        quant_method="hf_int4_g16",
        format_version="xebit_qwen4/1",
        tier=tier_cfg["name"],
        xebit_tier=tier_cfg["name"],
        group_size=16,
        had_block=128,
        had_seed=101,
        hadamard_sign_sha256=signhash,
        dense_bits={"gdn": 4, "qsa": 4, "shared": 4, "hc": 16},
        moe_bits={"gate_up": tier_cfg["gate_up_bits"], "down": tier_cfg["down_bits"]},
        mtp_moe_bits=tier_cfg["mtp_moe_bits"],
    )


def resolve_paths(tier_cfg: dict, out_dir: str) -> tuple[Path, Path]:
    """Output dir and the work-dir state dir that belongs to this (tier, output dir) pair."""
    out = Path(out_dir).expanduser().resolve()
    tag = hashlib.sha256(str(out).encode()).hexdigest()[:8]
    return out, P.work / f"state-{tier_cfg['cli']}-{tag}"


def is_ple_key(key: str) -> bool:
    return bool(PLE.fullmatch(key)) or key == LM4_BASE + "ngram_embedding.weight_scale"


def classify_ple_shards(weight_files: list[str]) -> tuple[list[str], list[tuple[str, int, int]]]:
    pure_ple, mixed_ple = [], []
    for fn in weight_files:
        _, h = loadj(P.source / (fn + ".json"))
        ple_keys = [k for k in h if is_ple_key(k)]
        if ple_keys:
            if len(ple_keys) == len(h):
                pure_ple.append(fn)
            else:
                mixed_ple.append((fn, len(ple_keys), len(h) - len(ple_keys)))
    return pure_ple, mixed_ple


def validate_reused_ple(ple_path: Path, fit: dict, eos_token_id: int) -> int:
    assert ple_path.is_file(), f"--reuse-ple path does not exist: {ple_path}"
    expected_size = LM4_HDR + fit["rows"] * 80
    actual_size = ple_path.stat().st_size
    assert actual_size == expected_size, (
        f"--reuse-ple size mismatch: got {actual_size}, expected {expected_size} ({ple_path})"
    )
    expected_hdr = bytes(lm4_header(fit, eos_token_id))
    with ple_path.open("rb") as f:
        actual_hdr = f.read(LM4_HDR)
    assert actual_hdr == expected_hdr, f"--reuse-ple LM4 header mismatch in {ple_path}"
    return actual_size


def install_reused_ple(src_ple: Path, dst_table: Path, fit: dict, eos_token_id: int) -> str:
    validate_reused_ple(src_ple, fit, eos_token_id)
    if dst_table.exists():
        validate_reused_ple(dst_table, fit, eos_token_id)
        if src_ple.resolve() == dst_table.resolve():
            return "same-file"
        return "hardlink" if os.path.samefile(src_ple, dst_table) else "existing-copy"
    try:
        os.link(src_ple, dst_table)
        mode = "hardlink"
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        tmp = dst_table.with_suffix(".copying")
        shutil.copy2(src_ple, tmp)
        with tmp.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, dst_table)
        mode = "copy"
    syncdir(dst_table.parent)
    return mode


def _classify_census_cat(name: str) -> str:
    n = name.lower()
    if "ngram" in n or "engram" in n or "ple_table" in n or "per_layer_embed" in n:
        return "ple_table"
    if n.startswith("model.visual.") or n.startswith("visual.") or "vision_tower" in n:
        return "vision"
    if n.startswith("mtp.") or ".mtp." in n or "nextn" in n:
        return "mtp"
    if "embed_tokens" in n:
        return "embed"
    if n.startswith("lm_head"):
        return "lm_head"
    if "hc_" in n or ".hc." in n or "hyper_connection" in n:
        return "hc"
    if "shared_expert" in n:
        return "shared_expert"
    if "experts" in n:
        return "routed_moe"
    if "linear_attn" in n or "self_attn" in n:
        return "dense_attn_gdn"
    return "norms_other"


def check_source_geometry(cfg):
    tc = cfg["text_config"]
    assert [
        tc[k]
        for k in (
            "num_hidden_layers", "num_experts", "hidden_size", "moe_intermediate_size",
            "hc_lowrank", "heads_per_ngram", "ple_embed_dim", "ngram_size", "ple_layer_ids",
        )
    ] == [48, 512, 2560, 640, 320, 8, 2560, 3, [2]]
    return tc


def plan_tier(tier_cli: str, out_dir_arg: str | None = None, reuse_ple_arg: str | None = None) -> dict:
    assert tier_cli in TIERS, f"unknown tier: {tier_cli}"
    tier_cfg = TIERS[tier_cli]
    fs = loadj(P.source / "files.json")
    weight_files = sorted(f for f in fs if f.endswith(".safetensors"))
    assert len(weight_files) == 131
    fit = loadj(P.lm4_fit)
    tc = check_source_geometry(loadj(P.source / "config.json"))

    if out_dir_arg:
        out_dir, state_dir = resolve_paths(tier_cfg, out_dir_arg)
    else:
        out_dir, state_dir = Path("<out-dir>"), P.work / f"state-{tier_cfg['cli']}-<out-dir-hash>"
    reuse_ple_path = Path(reuse_ple_arg) if reuse_ple_arg else None
    reuse_ple_size = None
    if reuse_ple_path is not None:
        reuse_ple_size = validate_reused_ple(reuse_ple_path, fit, tc["eos_token_id"])

    pure_ple, mixed_ple = classify_ple_shards(weight_files)
    gu_bits, dn_bits = tier_cfg["gate_up_bits"], tier_cfg["down_bits"]
    gu_qrows, dn_qrows = q_pack_rows(2560, gu_bits), q_pack_rows(640, dn_bits)

    cats = {}
    seen_moe = set()
    dense_samples = {}

    def add_cat(name: str, nb: int, params: int, tensors: int = 1):
        c = cats.setdefault(_classify_census_cat(name), {"bytes": 0, "params": 0, "tensors": 0})
        c["bytes"] += nb
        c["params"] += params
        c["tensors"] += tensors

    for fn in weight_files:
        _, h = loadj(P.source / (fn + ".json"))
        for k, t in h.items():
            m = EXP.fullmatch(k)
            if m:
                base, _, role = m.groups()
                prefix = base + (".down_proj." if role == "down" else ".gate_up_proj.")
                if prefix in seen_moe:
                    continue
                seen_moe.add(prefix)
                bits = dn_bits if role == "down" else gu_bits
                n, kdim = (2560, 640) if role == "down" else (1280, 2560)
                qrows = q_pack_rows(kdim, bits)
                nb = 512 * qrows * n * 4 + 512 * (kdim // 64) * n * 2 + 512 * n * 4
                add_cat(prefix + "q_pack", nb, 512 * n * kdim, tensors=3)
            elif k.endswith("_scale_inv") or is_ple_key(k):
                continue
            elif DENSE.search(k):
                n, kdim = t["shape"]
                qrows = q_pack_rows(kdim, 4)
                nb = qrows * n * 4 + (kdim // 64) * n * 2 + n * 4
                add_cat(k[:-6] + "q_pack", nb, n * kdim, tensors=3)
                suffix = re.sub(r"layers\.\d+\.", "layers.*.", k[:-7])
                if suffix not in dense_samples:
                    dense_samples[suffix] = {
                        "bits": 4,
                        "format": "hf_int4_g16/1",
                        "N": n,
                        "K": kdim,
                        "q_pack": [qrows, n],
                        "u_pack": [kdim // 64, n],
                        "d_row": [n],
                    }
            else:
                ne = math.prod(t["shape"])
                add_cat(k, ne * BYTES_PER[t["dtype"]], ne, tensors=1)

    decoder_cats = ("routed_moe", "dense_attn_gdn", "shared_expert", "hc", "embed", "lm_head", "norms_other")
    decoder_bytes = sum(cats[c]["bytes"] for c in decoder_cats if c in cats)
    decoder_params = sum(cats[c]["params"] for c in decoder_cats if c in cats)
    mtp_bytes = cats.get("mtp", {}).get("bytes", 0)
    vision_bytes = cats.get("vision", {}).get("bytes", 0)
    lm4_bytes = LM4_HDR + fit["rows"] * 80
    gpu_resident_bytes = decoder_bytes + mtp_bytes + vision_bytes
    total_checkpoint_bytes = gpu_resident_bytes + cats.get("ple_table", {}).get("bytes", 0) + lm4_bytes

    total_src_bytes = sum(fs[fn][0] for fn in weight_files)
    skipped_set = set(pure_ple) if reuse_ple_path is not None else set()
    skipped_bytes = sum(fs[fn][0] for fn in pure_ple) if reuse_ple_path is not None else 0
    download_files = [fn for fn in weight_files if fn not in skipped_set]
    download_bytes = sum(fs[fn][0] for fn in download_files)

    routed_shapes = {
        "gate_up_proj": {
            "bits": gu_bits,
            "format": tier_cfg["gate_up_format"],
            "E": 512,
            "K": 2560,
            "N": 1280,
            "q_pack": {"dtype": "I32", "shape": [512, gu_qrows, 1280]},
            "u_pack": {"dtype": "U16", "shape": [512, 40, 1280]},
            "d_row": {"dtype": "F32", "shape": [512, 1280]},
            "layers": 48,
            "mtp_layers": 1,
        },
        "down_proj": {
            "bits": dn_bits,
            "format": tier_cfg["down_format"],
            "E": 512,
            "K": 640,
            "N": 2560,
            "q_pack": {"dtype": "I32", "shape": [512, dn_qrows, 2560]},
            "u_pack": {"dtype": "U16", "shape": [512, 10, 2560]},
            "d_row": {"dtype": "F32", "shape": [512, 2560]},
            "layers": 48,
            "mtp_layers": 1,
        },
    }

    return {
        "tier": tier_cfg["cli"],
        "tier_name": tier_cfg["name"],
        "algorithm": tier_cfg["algorithm"],
        "gate_up_bits": gu_bits,
        "down_bits": dn_bits,
        "gate_up_format": tier_cfg["gate_up_format"],
        "down_format": tier_cfg["down_format"],
        "out_dir": str(out_dir),
        "state_dir": str(state_dir),
        "reuse_ple": str(reuse_ple_path) if reuse_ple_path is not None else None,
        "reuse_ple_bytes": reuse_ple_size,
        "routed_shapes": routed_shapes,
        "dense_samples": dense_samples,
        "categories": {
            c: {
                "bytes": v["bytes"],
                "gib": round(v["bytes"] / (2 ** 30), 3),
                "params": v["params"],
                "params_b": round(v["params"] / 1e9, 4),
                "tensors": v["tensors"],
            }
            for c, v in sorted(cats.items())
        },
        "decoder_bytes": decoder_bytes,
        "decoder_gib": decoder_bytes / (2 ** 30),
        "decoder_params": decoder_params,
        "effective_bpw": 8.0 * decoder_bytes / decoder_params,
        "mtp_gib": mtp_bytes / (2 ** 30),
        "vision_gib": vision_bytes / (2 ** 30),
        "gpu_resident_bytes": gpu_resident_bytes,
        "gpu_resident_gib": gpu_resident_bytes / (2 ** 30),
        "lm4_bytes": lm4_bytes,
        "lm4_gib": lm4_bytes / (2 ** 30),
        "total_checkpoint_bytes": total_checkpoint_bytes,
        "total_checkpoint_gib": total_checkpoint_bytes / (2 ** 30),
        "shards": {
            "total": len(weight_files),
            "download_count": len(download_files),
            "download_bytes": download_bytes,
            "download_gib": download_bytes / (2 ** 30),
            "total_source_gib": total_src_bytes / (2 ** 30),
            "pure_ple_skipped": pure_ple if reuse_ple_path is not None else [],
            "pure_ple_skipped_count": len(skipped_set),
            "pure_ple_skipped_bytes": skipped_bytes,
            "pure_ple_skipped_gib": skipped_bytes / (2 ** 30),
            "mixed_ple_shards": [
                {"file": fn, "ple_keys": pk, "non_ple_keys": ok} for fn, pk, ok in mixed_ple
            ],
            "ple_touching_shards_count": len(pure_ple) + len(mixed_ple),
            "ple_slices_reused": 128 if reuse_ple_path is not None else 0,
        },
        "quantization_config": build_quantization_config(tier_cfg),
    }


def print_dry_run(plan: dict) -> None:
    print(f"=== Qwen3.8-Flash-Next Dry-Run Plan ({plan['tier_name']} / --tier {plan['tier']}) ===")
    print(f"Output dir : {plan['out_dir']}")
    print(f"State dir  : {plan['state_dir']}")
    print(f"Algorithm  : {plan['algorithm']}")
    print(
        f"Routed MoE : gate_up={plan['gate_up_bits']}-bit ({plan['gate_up_format']}), "
        f"down={plan['down_bits']}-bit ({plan['down_format']})"
    )
    print("Dense proj : 4-bit (hf_int4_g16/1) [GDN, QSA, shared_expert, mtp.fc_*]; HC/embed/lm_head/vision=BF16")
    print()
    print("Projected Routed MoE Tensor Shapes (48 decoder layers + 1 MTP layer):")
    for proj in ("gate_up_proj", "down_proj"):
        s = plan["routed_shapes"][proj]
        print(
            f"  {proj:12s} ({s['bits']}b {s['format']:13s}, E={s['E']}, K={s['K']}, N={s['N']}): "
            f"q_pack={s['q_pack']['shape']} {s['q_pack']['dtype']}, "
            f"u_pack={s['u_pack']['shape']} {s['u_pack']['dtype']}, "
            f"d_row={s['d_row']['shape']} {s['d_row']['dtype']}"
        )
    print()
    print("Projected Dense 4-bit Tensor Shapes (hf_int4_g16/1, G=16, Had128):")
    for name, s in sorted(plan["dense_samples"].items()):
        print(
            f"  {name:56s}: q_pack={s['q_pack']} I32, u_pack={s['u_pack']} U16, d_row={s['d_row']} F32"
        )
    print()
    print("Projected GiB Breakdown:")
    for cat, v in plan["categories"].items():
        print(f"  {cat:16s}: {v['gib']:7.3f} GiB  ({v['params_b']:8.4f} B params, {v['tensors']:4d} tensors)")
    print(f"  {'decoder_total':16s}: {plan['decoder_gib']:7.3f} GiB  (effective_bpw={plan['effective_bpw']:.3f})")
    print(f"  {'gpu_resident':16s}: {plan['gpu_resident_gib']:7.3f} GiB  (decoder + mtp + vision)")
    print(f"  {'ngram_lm4_host':16s}: {plan['lm4_gib']:7.3f} GiB  (ngram_lm4_row160.bin)")
    print(f"  {'disk_total':16s}: {plan['total_checkpoint_gib']:7.3f} GiB  (all files incl. LM4)")
    print()
    sh = plan["shards"]
    print("Source Shard Download Plan (NO downloads performed in --dry-run):")
    if plan["reuse_ple"]:
        print(f"  --reuse-ple       : {plan['reuse_ple']} (VERIFIED size={plan['reuse_ple_bytes']} B, LM4 v2 header OK)")
        print(
            f"  PLE shards reused : {sh['ple_touching_shards_count']} PLE-containing shards "
            f"({sh['pure_ple_skipped_count']} pure-PLE skipped from download = {sh['pure_ple_skipped_gib']:.2f} GiB saved; "
            f"{len(sh['mixed_ple_shards'])} mixed PLE+weight shards keep non-PLE weights with PLE writes skipped; "
            f"{sh['ple_slices_reused']}/128 PLE slices reused)"
        )
        print(
            f"  Skipped pure-PLE  : {sh['pure_ple_skipped'][0]} .. {sh['pure_ple_skipped'][-1]} "
            f"({sh['pure_ple_skipped_count']} shards)"
        )
        mixed_desc = ", ".join(
            f"{m['file']} ({m['ple_keys']} PLE / {m['non_ple_keys']} model)" for m in sh["mixed_ple_shards"]
        )
        print(f"  Mixed PLE+model   : {mixed_desc}")
    else:
        print("  --reuse-ple       : none (full LM4 table will be built from all 33 PLE-containing shards)")
    print(
        f"  Shards to fetch   : {sh['download_count']}/{sh['total']} shards "
        f"({sh['download_gib']:.2f} GiB / {sh['total_source_gib']:.2f} GiB)"
    )
    print()
    qc = plan["quantization_config"]
    print("Projected config.json quantization_config:")
    print(json.dumps(qc, indent=2, sort_keys=True))


# ---------------------------------------------------------------------------
# Per-shard conversion
# ---------------------------------------------------------------------------
def file_range_hash(path, off, n):
    sha = hashlib.sha256()
    with Path(path).open("rb") as f:
        f.seek(off)
        while n:
            buf = f.read(min(n, 4 << 20))
            assert buf
            sha.update(buf)
            n -= len(buf)
    return sha.hexdigest()


def payload(path):
    with Path(path).open("rb") as f:
        start = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(start))
    h.pop("__metadata__", None)
    return 8 + start, h


def save_verified(filename, ts, out_dir):
    p = out_dir / filename
    tmp = p.with_suffix(".building")
    save_file(ts, str(tmp), metadata={"format": "pt"})
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    # Verify serialized tensor bytes, not just in-memory output or header lengths.
    with safe_open(str(tmp), framework="pt") as r:
        assert set(ts) == set(r.keys())
        for k, t in ts.items():
            disk = r.get_tensor(k)
            assert t.shape == disk.shape and t.dtype == disk.dtype and torch.equal(t.view(torch.uint8), disk.view(torch.uint8))
    os.replace(tmp, p)
    syncdir(out_dir)
    return [filename, p.stat().st_size, digest(p)]


def checkfinite(t):
    for part in t.reshape(-1).split(4 << 20):
        assert torch.isfinite(part).all()


def process(fn, p, fit, generation, *, tier_cfg, out_dir, state_dir, table_path, reuse_ple=False):
    now = time.monotonic()
    start, h = loadj(P.source / (fn + ".json"))
    expected = set(h)
    groups = defaultdict(dict)
    remaining, consumed, files, ple, metric = {}, set(), [], [], {}
    lookup = None if reuse_ple else lm4_lut(fit)
    with safe_open(str(p), framework="pt") as r:
        assert set(r.keys()) == expected
        for key in sorted(expected):
            m = EXP.fullmatch(key)
            if m:
                base, expert, role = m.groups()
                groups[base, role][int(expert)] = key
                continue
            if key.endswith("_scale_inv"):
                continue
            pn = PLE.fullmatch(key)
            if pn:
                i = int(pn[1])
                t = h[key]
                assert t["shape"] == [LM4_ROWS, 160] and t["dtype"] == "F8_E4M3"
                if not reuse_ple:
                    data = np.memmap(
                        p, mode="r", dtype="<u2", offset=start + t["data_offsets"][0],
                        shape=(LM4_ROWS * 80,),
                    )
                    pos = LM4_HDR + i * LM4_ROWS * 80
                    sha = hashlib.sha256()
                    with table_path.open("r+b", buffering=0) as f:
                        f.seek(pos)
                        for j in range(0, len(data), 2 << 20):
                            packed = lookup[data[j:j + (2 << 20)]]
                            assert packed.max() <= 255, f"nonfinite PLE {key}"
                            raw = packed.astype("u1").tobytes()
                            assert f.write(raw) == len(raw)
                            sha.update(raw)
                        os.fsync(f.fileno())
                    ple.append([i, pos, len(data), sha.hexdigest()])
                    del data
            elif key == LM4_BASE + "ngram_embedding.weight_scale":
                assert r.get_tensor(key).item() == fit["scale"]
            elif DENSE.search(key):
                w = r.get_tensor(key)
                assert w.ndim == 2 and w.shape[1] % 128 == 0 and w.dtype == torch.bfloat16
                parts = [quant(row.unsqueeze(0), None, 4, control=j == 0)[0] for j, row in enumerate(w.split(640))]
                for i, role in enumerate(("q_pack", "u_pack", "d_row")):
                    remaining[key[:-6] + role] = torch.cat([item[i][0] for item in parts], dim=-1)
            else:
                t = r.get_tensor(key)
                assert t.dtype in (torch.bfloat16, torch.int64), (key, t.dtype)
                if t.is_floating_point():
                    checkfinite(t)
                remaining[key] = t
            consumed.add(key)
        for (base, role), keys in sorted(groups.items()):
            assert set(keys) == set(range(512))
            down = role == "down"
            bits = tier_cfg["down_bits"] if down else tier_cfg["gate_up_bits"]
            n, k = (2560, 640) if down else (640, 2560)
            target = base + (".down_proj." if down else ".gate_up_proj.")
            pri = 0 if role != "up" else 640
            assert down or (base, "up" if role == "gate" else "gate") in groups
            nall = n if down else 2 * n
            qrows = q_pack_rows(k, bits)
            for leaf, num, dt in (("q_pack", qrows, torch.int32), ("u_pack", k // 64, torch.uint16), ("d_row", 0, torch.float32)):
                if target + leaf not in remaining:
                    remaining[target + leaf] = torch.empty((512, num, nall) if num else (512, nall), dtype=dt)
            layer = int(re.search(r"layers\.(\d+)\.", base)[1])
            measure = base.startswith("model.") and layer in CHECK
            for i in range(0, 512, 8):
                ks = [keys[j] for j in range(i, i + 8)]
                assert all(h[z]["shape"] == [n, k] and h[z]["dtype"] == "F8_E4M3" for z in ks)
                vals = torch.stack([r.get_tensor(z).view(torch.uint8) for z in ks])
                sc = torch.stack([r.get_tensor(z + "_scale_inv") for z in ks])
                out, sums = quant(vals, sc, bits, measure, control=(i == 0 and layer == 0))
                if measure:
                    a = metric.setdefault(str(layer), [0., 0., 0., 0., 0])
                    for j, x in enumerate(sums):
                        a[j] += x
                    a[4] += vals.numel()
                for leaf, arr in zip(("q_pack", "u_pack", "d_row"), out):
                    remaining[target + leaf][i:i + 8, ..., pri:pri + n].copy_(arr)
                consumed.update(ks)
                consumed.update(z + "_scale_inv" for z in ks)
        assert consumed == expected
        vision = {k: remaining.pop(k) for k in list(remaining) if k.startswith("model.visual.")}
        if vision:
            assert len(vision) == 333
            files.append(save_verified("qwen4_vision.safetensors", vision, out_dir))
        if remaining:
            files.append(save_verified(fn, remaining, out_dir))
    marker = dict(
        source=fn, generation=generation, source_keys=len(consumed), files=files,
        lm4_regions=ple, metrics=metric, seconds=time.monotonic() - now,
    )
    if not reuse_ple:
        for _, off, n, sha in ple:
            assert file_range_hash(table_path, off, n) == sha
    writej(state_dir / (fn + ".done"), marker)
    # Only unlink our checksum-verified input after durable output and commit record.
    assert p == P.tmp / fn
    p.unlink()
    syncdir(P.tmp)
    print("COMMITTED", fn, "seconds", round(marker["seconds"], 2), "metrics", metric, flush=True)
    return marker


def verify_marker(mark, generation, out_dir, table_path):
    assert mark["generation"] == generation
    for fn, n, sha in mark["files"]:
        p = out_dir / fn
        assert p.stat().st_size == n and digest(p) == sha
    for _, off, n, sha in mark["lm4_regions"]:
        assert file_range_hash(table_path, off, n) == sha


# ---------------------------------------------------------------------------
# Independent checks against the source: expert rows and an LM4 gather oracle
# ---------------------------------------------------------------------------
def oracle_coords():
    for layer in (0, 1, 2, 12, 24, 36, 47):
        for role in ("gate", "up", "down"):
            yield (layer, role, (487 + 37 * layer) % 512, 395 if role != "down" else 1339)


def capture_expert_oracle():
    wm = loadj(P.source / "model.safetensors.index.json")["weight_map"]

    def get(job):
        l, role, e, r = job
        key = f"model.language_model.layers.{l}.mlp.experts.{e}.{role}_proj.weight"
        fn = wm[key]
        data0, h = loadj(P.source / (fn + ".json"))
        _, k = h[key]["shape"]
        raw = read_range(fn, data0 + h[key]["data_offsets"][0] + r * k, k)
        offset = data0 + h[key + "_scale_inv"]["data_offsets"][0] + (r // 128) * (k // 128) * 2
        scale = read_range(fn, offset, (k // 128) * 2)
        v = torch.frombuffer(bytearray(raw), dtype=torch.float8_e4m3fn).float()
        sc = torch.frombuffer(bytearray(scale), dtype=torch.bfloat16).float()
        return f"{l}-{role}", (v.reshape(-1, 128) * sc[:, None]).reshape(-1).numpy()

    with cf.ThreadPoolExecutor(6) as ex:
        source = dict(ex.map(get, list(oracle_coords())))
    np.savez(P.oracle_npz, **source)


def unpack_row_numpy(q_u32: np.ndarray, u_u16: np.ndarray, d_val: float, k: int, bits: int) -> np.ndarray:
    """Independent numpy unpack for both xebit3_g16_v1 (bits=3) and hf_int4_g16/1 (bits=4)."""
    i = np.arange(k)
    if bits == 3:
        q = q_u32.reshape(-1, 3)
        lo = (q[i // 32, (i % 32) // 16] >> (2 * (i % 16))) & 3
        hi = (q[i // 32, 2] >> (i % 32)) & 1
        iq = (lo | (hi << 2)).astype(np.int16) - 4
    elif bits == 4:
        lane = i % 8
        byte_val = (q_u32[i // 8] >> (8 * (lane % 4))) & 0xFF
        iq = ((byte_val >> (4 * (lane // 4))) & 0xF).astype(np.int16) - 8
    else:
        raise ValueError(f"unsupported bits: {bits}")
    iu = ((u_u16[i // 64] >> (4 * ((i // 16) % 4))) & 15) + 1
    return (iq * iu * np.float32(d_val)).astype(np.float32)


def verify_expert_rows(wm, out_dir, gate_up_bits, down_bits):
    """Read serialized rows back, undo the rotation independently, and score them against the source."""
    result = {}
    h = np.ones((1, 1), np.float32)
    for _ in range(7):
        h = np.block([[h, h], [h, -h]])
    h = h / np.float32(math.sqrt(128))
    with np.load(P.oracle_npz) as oracle:
        for l, role, e, r in oracle_coords():
            label = f"{l}-{role}"
            x = oracle[label]
            k = len(x)
            bits = down_bits if role == "down" else gate_up_bits
            base = f"model.language_model.layers.{l}.mlp.experts." + ("down_proj" if role == "down" else "gate_up_proj")
            rr = r + (640 if role == "up" else 0)
            with safe_open(str(out_dir / wm[base + ".q_pack"]), framework="pt") as f:
                q = f.get_slice(base + ".q_pack")[e, :, rr].numpy().view("<u4")
                u = f.get_slice(base + ".u_pack")[e, :, rr].view(torch.int16).numpy().view("<u2")
                d = f.get_slice(base + ".d_row")[e, rr].item()
            rot = unpack_row_numpy(q, u, d, k, bits)
            # C++ std::mt19937 raw low bit, independent of torch.randint in the producer.
            gen = np.random.RandomState(101 * 100003 + k)
            s = ((gen.randint(0, 2 ** 32, size=k, dtype=np.uint32) & 1).astype(np.int8) * 2 - 1)
            rec = (rot.reshape(-1, 128) @ h).ravel() * s
            score = 10 * math.log10(float(x @ x) / float((x - rec) @ (x - rec)))
            assert math.isfinite(score) and score > 10, (label, score)
            result[label] = score
    return result


def build_gather_oracle():
    """BF16 values the engine must gather for EOS_ID_GATHER_TOKENS, from an independent nearest-centroid decode."""
    fit = loadj(P.lm4_fit)
    wm = loadj(P.source / "model.safetensors.index.json")["weight_map"]
    tokens = EOS_ID_GATHER_TOKENS
    rows = []
    for pos, _ in enumerate(tokens):
        seg = tokens[:pos]
        eos_pos = max((i for i, x in enumerate(seg) if x == 248044), default=-1)
        hist = [tokens[pos - j] if pos - j > eos_pos else 248044 for j in range(3)]
        mult = fit["multipliers"]
        for head in range(16):
            v = hist[0] * mult[0] ^ hist[1] * mult[1]
            if head >= 8:
                v ^= hist[2] * mult[2]
            rows.append(v % fit["vocab_sizes"][head] + fit["offsets"][head])

    def row(r):
        i, j = divmod(r, LM4_ROWS)
        key = LM4_BASE + f"ngram_embedding.shard_{i}.weight"
        fn = wm[key]
        start, h = loadj(P.source / (fn + ".json"))
        raw = read_range(fn, start + h[key]["data_offsets"][0] + j * 160, 160)
        val = torch.frombuffer(bytearray(raw), dtype=torch.float8_e4m3fn).float().numpy() * fit["scale"]
        c = np.array(fit["centroids"], np.float32)
        idx = np.abs(val[:, None] - c).argmin(1)
        return torch.from_numpy(c[idx]).bfloat16().view(torch.uint16).numpy().tobytes()

    with cf.ThreadPoolExecutor(6) as ex:
        data = b"".join(ex.map(row, rows))
    atomic(P.oracle_gather, data)


# ---------------------------------------------------------------------------
# Finalize: index, config, structural verification, receipt
# ---------------------------------------------------------------------------
def finalize(done, fit, cfg, orig, *, tier_cfg, out_dir, state_dir, table_path, reuse_ple, skip_engine_reader):
    state_dir.mkdir(parents=True, exist_ok=True)
    wm = loadj(P.source / "model.safetensors.index.json")["weight_map"]
    expected, actual, weight_map = {}, {}, {}
    layers = collections.defaultdict(lambda: np.zeros(5, dtype=np.float64))
    regions, data_bytes = [], collections.Counter()
    checksums = {}
    input_keys = sum(mark["source_keys"] for mark in done.values())
    assert input_keys == len(wm) == 152089
    for fn, mark in sorted(done.items()):
        verify_marker(mark, orig["generation"], out_dir, table_path)
        _, src = loadj(P.source / (fn + ".json"))
        assert set(src) == {k for k, v in wm.items() if v == fn}
        for k, t in src.items():
            exp = EXP.fullmatch(k)
            if exp:
                base, _, role = exp.groups()
                prefix = base + (".down_proj." if role == "down" else ".gate_up_proj.")
                n, kdim = (2560, 640) if role == "down" else (1280, 2560)
                bits = tier_cfg["down_bits"] if role == "down" else tier_cfg["gate_up_bits"]
                qrows = q_pack_rows(kdim, bits)
                for tag, dtype, sh in (("q_pack", "I32", [512, qrows, n]), ("u_pack", "U16", [512, kdim // 64, n]), ("d_row", "F32", [512, n])):
                    expected[prefix + tag] = (dtype, sh)
            elif k.endswith("_scale_inv") or PLE.fullmatch(k) or k == LM4_BASE + "ngram_embedding.weight_scale":
                continue
            elif DENSE.search(k):
                n, kdim = t["shape"]
                for tag, dtype, sh in (("q_pack", "I32", [kdim // 8, n]), ("u_pack", "U16", [kdim // 64, n]), ("d_row", "F32", [n])):
                    expected[k[:-6] + tag] = (dtype, sh)
            else:
                expected[k] = (t["dtype"], t["shape"])
        for label, v in mark["metrics"].items():
            layers[int(label)] += v
        regions.extend(mark["lm4_regions"])
        for path, size, sha in mark["files"]:
            assert path not in checksums
            checksums[path] = sha
            start, h = payload(out_dir / path)
            cursor = 0
            for k, t in sorted(h.items(), key=lambda item: item[1]["data_offsets"][0]):
                dt = t["dtype"]
                a, b = t["data_offsets"]
                assert k not in actual and a == cursor and b - a == math.prod(t["shape"]) * BYTES_PER[dt]
                cursor = b
                actual[k] = (dt, t["shape"])
                if not k.startswith("model.visual."):
                    weight_map[k] = path
                category = (
                    "vision" if k.startswith("model.visual.")
                    else "mtp" if k.startswith("mtp.")
                    else "routed" if ".experts." in k
                    else "dense"
                )
                data_bytes[category] += b - a
                if dt in ("BF16", "F32"):
                    mm = np.memmap(
                        out_dir / path, dtype="<u2" if dt == "BF16" else "<f4", mode="r",
                        offset=start + a, shape=(math.prod(t["shape"]),),
                    )
                    for j in range(0, len(mm), 4 << 20):
                        v = mm[j:j + (4 << 20)]
                        if dt == "BF16":
                            assert ((v & 0x7f80) != 0x7f80).all(), k
                        else:
                            assert np.isfinite(v).all() and (v > 0).all(), k
                    del mm
            assert size == start + cursor
    assert actual == expected and set(checksums) == {p.name for p in out_dir.glob("*.safetensors")}

    if not P.oracle_npz.exists():
        capture_expert_oracle()
    expert_spot = verify_expert_rows(weight_map, out_dir, tier_cfg["gate_up_bits"], tier_cfg["down_bits"])
    if reuse_ple is None:
        assert sorted((i, off, n) for i, off, n, _ in regions) == [
            (i, LM4_HDR + i * LM4_ROWS * 80, LM4_ROWS * 80) for i in range(128)
        ]
    else:
        assert regions == []
    assert set(layers) == CHECK
    metric = {}
    for l, (x, y, xy, err, n) in sorted(layers.items()):
        assert n == 512 * 3 * 640 * 2560
        metric[str(l)] = {"snr_db": 10 * math.log10(x / err), "cosine": xy / math.sqrt(x * y), "weights": int(n)}
    if P.tmp.exists():
        assert not list(P.tmp.iterdir())

    # Cross-check the header placement against the converter shipped in this repository.
    assert (REPO / "src/qwen4_ngram.hpp").exists()
    ref = runpy.run_path(str(REPO / "tools/convert_ngram_lm4.py"))
    assert ref["RESERVED_OFFSET"][2] == 584
    header = lm4_header(fit, cfg["text_config"]["eos_token_id"])
    assert np.array_equal(
        np.frombuffer(header, dtype="<f4", count=16, offset=584),
        np.asarray(fit["centroids"], dtype=np.float32),
    )
    if reuse_ple is not None:
        # Read-only verification so a hardlinked PLE table is never mutated.
        assert table_path.stat().st_size == LM4_HDR + fit["rows"] * 80
        with table_path.open("rb") as f:
            assert f.read(LM4_HDR) == bytes(header)
    else:
        with table_path.open("r+b", buffering=0) as f:
            old = f.read(LM4_HDR)
            assert old == bytes(LM4_HDR) or old == header
            f.seek(0)
            assert f.write(header) == len(header)
            os.fsync(f.fileno())
    checksums[table_path.name] = digest(table_path)
    index_bytes = sum(math.prod(actual[k][1]) * BYTES_PER[actual[k][0]] for k in weight_map)
    writej(out_dir / "model.safetensors.index.json", {"metadata": {"total_size": index_bytes}, "weight_map": weight_map})
    # Shape-specific sign hashes, not the 35B checkpoint's sign vectors.
    cfg["quantization_config"] = build_quantization_config(tier_cfg, signhash=hadamard_sign_sha256())
    for p in P.source.iterdir():
        if p.name in SOURCE_FILES_TO_COPY:
            atomic(out_dir / p.name, p.read_bytes())
            assert digest(out_dir / p.name) == digest(p)

    reader_out = None
    if not skip_engine_reader:
        # Compile the engine's own safetensors store and LM4 reader, then compare its gather with the oracle.
        if not P.oracle_gather.exists():
            build_gather_oracle()
        reader = state_dir / "checkpoint_read"
        subprocess.run([
            os.environ.get("CXX_HOST", "c++"), "-std=c++17", "-O2", "-pthread", "-I" + str(REPO / "src"),
            str(TOOLS / "flashnext_checkpoint_read.cpp"), str(REPO / "src/safetensors.cpp"), "-o", str(reader),
        ], check=True)
        proc = subprocess.run(
            [str(reader), str(out_dir), str(len(weight_map)), str(P.oracle_gather)],
            check=True, text=True, capture_output=True,
        )
        atomic(state_dir / "engine-reader.log", (proc.stdout + proc.stderr).encode())
        reader_out = proc.stdout.strip()

    # Publish config.json only after engine-reader passes, and remove it if xe_census fails so
    # an unverified checkpoint directory is never left servable.
    cfg_out = out_dir / "config.json"
    writej(cfg_out, cfg)
    try:
        census = REPO / "tools/xe_census.py"
        cmd = [sys.executable, str(census), str(out_dir)]
        cout = subprocess.check_output(cmd, text=True)
        atomic(state_dir / "xe_census.log", cout.encode())
        cj = json.loads(subprocess.check_output(cmd + ["--json"]))
        assert sum(v["tensors"] for v in cj["categories"].values()) == len(actual)
        assert cj["format"] == "safetensors" and cj["categories"]["routed_moe"]["params_b"] == 120.796
        census_host_metadata = sum(
            math.prod(shape) * BYTES_PER[dt]
            for k, (dt, shape) in actual.items()
            if k.startswith(LM4_BASE + "ngram_heads_")
        )
        assert cj["decoder_bytes"] == data_bytes["dense"] + data_bytes["routed"] - census_host_metadata
        writej(state_dir / "xe_census.json", cj)
    except BaseException:
        cfg_out.unlink(missing_ok=True)
        raise

    t1 = time.time()
    src_sizes = loadj(P.source / "files.json")
    seq = sorted(k for k in done if not done[k].get("skipped_ple"))
    # One active source + at most one prefetch; pilot staged exactly three.
    cap = max(
        sum(src_sizes[k][0] for k in seq[:3]),
        max((src_sizes[k][0] + src_sizes[q][0] for k, q in zip(seq, seq[1:])), default=0),
    )
    dl_lock = P.work / "download.lock"
    first_dl = dl_lock.stat().st_mtime if dl_lock.exists() else orig["started"]
    info = dict(
        tier=tier_cfg["name"],
        moe_bits={"gate_up": tier_cfg["gate_up_bits"], "down": tier_cfg["down_bits"]},
        reuse_ple=str(reuse_ple) if reuse_ple is not None else None,
        source_repo=P.repo,
        source_revision=P.revision,
        source_files=len(done),
        downloaded_source_files=len(seq),
        skipped_ple_source_files=len(done) - len(seq),
        source_tensor_keys=input_keys,
        elapsed_seconds_since_pilot_start=t1 - orig["started"],
        production_start_unix=orig["started"],
        elapsed_seconds_since_first_download=t1 - first_dl,
        checksum_verified_shards=len(seq),
        source_tmp_final_bytes=0,
        source_tmp_upper_bound_bytes=cap,
        data_bytes=dict(data_bytes, lm4=table_path.stat().st_size),
        weight_index_bytes=index_bytes,
        file_sha256=checksums,
        layer_routed_roundtrip=metric,
        independent_serialized_expert_row_snr_db=expert_spot,
        lm4=fit,
        device=f"{P.device}, flock per <=8 experts or <=640 dense rows",
        method="FP32 128x128 block FP8 dequantization, seed-101 signed Had128, exact exhaustive 16-step per-group MSE over 5 (XeBit3) or 6 (XeBit4) row scale candidates",
        gptq="not used: no source-matched activation Hessians; 35B reference calibrator is fixed to incompatible geometry",
        nonfinite_output_values=0,
        unknown_output_dtypes=0,
        verified_safetensors=len(actual),
        cxx_reader=reader_out,
        census_command=cmd,
        census_exit_code=0,
        loader_source_sha256={k: digest(REPO / k) for k in ("src/qwen4_ngram.hpp", "tools/convert_ngram_lm4.py")},
        scope="weight reconstruction, engine CPU storage loader and exact real LM4 hash/gather. No PP2 decode, task quality, or serving throughput claim.",
    )
    writej(out_dir / "quant_receipt.json", info)
    writej(
        state_dir / "complete.done",
        {
            "total_checkpoint_bytes": sum(p.stat().st_size for p in out_dir.iterdir()),
            "receipt_sha256": digest(out_dir / "quant_receipt.json"),
            "completed_unix": t1,
        },
    )
    print(cout, reader_out, "COMPLETE", out_dir, flush=True)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Pinned Qwen3.8-Flash-Next multi-tier XeBit producer (XeBit3 / XeBit4.3 / XeBit4).",
        epilog="See the module docstring (head of this file) for a full example run.",
    )
    ap.add_argument("--work-dir", required=True,
                    help="Directory for per-shard commit records, caches, locks and derived inputs (created if missing).")
    ap.add_argument("--out-dir", default=None,
                    help="Output checkpoint directory. Required to quantize or finalize; it must not exist on the first run.")
    ap.add_argument("--tier", choices=tuple(TIERS), default="xebit3",
                    help="xebit3 (3/3), xebit4.3 (3/4) or xebit4 (4/4). Default: xebit3.")
    ap.add_argument("--source-dir", default=None, help="Cached HF index and shard headers (default: <work-dir>/source).")
    ap.add_argument("--tmp-dir", default=None, help="Streamed source shards (default: <work-dir>/stream).")
    ap.add_argument("--tmp-budget-gib", type=int, default=24, help="Upper bound for streamed shards on disk (default: 24).")
    ap.add_argument("--search-lib", default=None, help="Group-search solver library (default: <work-dir>/search.so).")
    ap.add_argument("--device", type=int, default=0, help="XPU index torch sees (default: 0). Use ZE_AFFINITY_MASK to pick a card.")
    ap.add_argument("--gpu-lock", default=None, help="flock file shared by every producer on this XPU (default: <work-dir>/gpu.lock).")
    ap.add_argument("--hf-repo", default=HF_REPO, help=f"Source repository (default: {HF_REPO}).")
    ap.add_argument("--hf-revision", default=HF_REVISION, help="Pinned source revision. Another value starts a new generation.")
    ap.add_argument("--reuse-ple", default=None,
                    help="Path to a verified ngram_lm4_row160.bin from an earlier run: hardlink/copy it and skip pure-PLE shard downloads.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print exact tensor shapes, bit-widths and the GiB breakdown. Offline, no GPU. Needs --inventory and --calibrate-lm4 done once.")
    ap.add_argument("--pilot", action="store_true", help="Convert the first three shards (layer 0) and stop.")
    ap.add_argument("--finalize", action="store_true", help="Skip conversion; verify everything committed and write index, config and receipt.")
    ap.add_argument("--skip-engine-reader", action="store_true",
                    help="Finalize without compiling and running the C++ engine reader check.")
    stage = ap.add_argument_group("single stages (run only that stage, then exit)")
    stage.add_argument("--inventory", action="store_true", help="Fetch the pinned index, small files and shard headers into --source-dir.")
    stage.add_argument("--calibrate-lm4", action="store_true", help="Fit the 16 LM4 centroids from sampled PLE rows into <work-dir>/lm4-fit.json.")
    stage.add_argument("--build-search-lib", action="store_true",
                       help="Compile tools/flashnext_group_search.cpp into --search-lib with $CXX (default icpx -fsycl).")
    stage.add_argument("--capture-oracles", action="store_true",
                       help="Fetch the source rows used by the independent expert and LM4 gather checks.")
    return ap.parse_args(argv)


def main(argv=None):
    global P
    args = parse_args(argv)
    P = make_paths(args)
    P.work.mkdir(parents=True, exist_ok=True)

    if args.inventory or args.calibrate_lm4 or args.build_search_lib or args.capture_oracles:
        if args.inventory:
            inventory()
        if args.calibrate_lm4:
            require(P.source / "files.json", "--inventory")
            calibrate_lm4()
        if args.build_search_lib:
            build_search_lib()
        if args.capture_oracles:
            require(P.lm4_fit, "--calibrate-lm4")
            capture_expert_oracle()
            build_gather_oracle()
        return

    tier_cfg = TIERS[args.tier]
    require(P.source / "files.json", "--inventory")
    require(P.lm4_fit, "--calibrate-lm4")
    if args.dry_run:
        print_dry_run(plan_tier(args.tier, out_dir_arg=args.out_dir, reuse_ple_arg=args.reuse_ple))
        return
    if not args.out_dir:
        sys.exit("--out-dir is required to quantize or finalize")
    if not args.finalize and not P.search_lib.exists():
        sys.exit(f"missing {P.search_lib}: run with --build-search-lib first")
    assert __debug__, "run without -O: the producer relies on assert for its verification gates"

    fs = loadj(P.source / "files.json")
    weight_files = sorted(f for f in fs if f.endswith(".safetensors"))
    assert len(weight_files) == 131
    fit = loadj(P.lm4_fit)
    cfg = loadj(P.source / "config.json")
    tc = check_source_geometry(cfg)

    out_dir, state_dir = resolve_paths(tier_cfg, args.out_dir)
    table_path = out_dir / "ngram_lm4_row160.bin"
    reuse_ple_path = Path(args.reuse_ple).expanduser().resolve() if args.reuse_ple else None
    if reuse_ple_path is not None:
        validate_reused_ple(reuse_ple_path, fit, tc["eos_token_id"])

    lock = (P.work / "run.lock").open("a+b")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(4)
    state_dir.mkdir(exist_ok=True)

    # Anything that changes the output bytes belongs here: a resumed run must match it exactly.
    generation = dict(
        tool=digest(__file__),
        search_cpp=digest(TOOLS / "flashnext_group_search.cpp"),
        lm4_fit=digest(P.lm4_fit),
        pack_reference=digest(TOOLS / "quantize_qwen4_xebit.py"),
        revision=P.revision,
        algorithm=tier_cfg["algorithm"],
        tier=tier_cfg["name"],
        moe_bits={"gate_up": tier_cfg["gate_up_bits"], "down": tier_cfg["down_bits"]},
    )
    if P.search_lib.exists():
        generation["search_lib"] = digest(P.search_lib)
    if reuse_ple_path is not None:
        generation["reuse_ple"] = str(reuse_ple_path)

    anchor = state_dir / "generation.json"
    if anchor.exists():
        orig = loadj(anchor)
        assert out_dir.is_dir(), f"{out_dir} is missing but {anchor} exists"
        if args.finalize:
            # Finalizing needs no solver library, so only the inputs that shaped the output must match.
            drop = lambda g: {k: v for k, v in g.items() if k != "search_lib"}
            assert drop(orig["generation"]) == drop(generation), "work dir state belongs to another generation"
            generation = orig["generation"]
        else:
            assert orig["generation"] == generation, "work dir state belongs to another generation"
    else:
        assert not out_dir.exists(), f"refuse adoption: {out_dir}"
        plan = plan_tier(args.tier, out_dir_arg=str(out_dir), reuse_ple_arg=args.reuse_ple)
        same_fs_ple = (
            reuse_ple_path is not None
            and reuse_ple_path.stat().st_dev == out_dir.parent.stat().st_dev
        )
        need_bytes = int(plan["total_checkpoint_bytes"] - (plan["lm4_bytes"] if same_fs_ple else 0) + 12 * 2 ** 30)
        assert shutil.disk_usage(out_dir.parent).free > need_bytes, f"need {need_bytes} free bytes under {out_dir.parent}"
        out_dir.mkdir(parents=True)
        orig = dict(generation=generation, started=time.time())
        writej(anchor, orig)

    table_size = LM4_HDR + fit["rows"] * 80
    if reuse_ple_path is not None:
        mode = install_reused_ple(reuse_ple_path, table_path, fit, tc["eos_token_id"])
        print(f"REUSED PLE ({mode}): {reuse_ple_path} -> {table_path}", flush=True)
    else:
        if not table_path.exists():
            assert not list(state_dir.glob("*.done"))
            with table_path.open("xb") as f:
                f.truncate(table_size)
                f.flush()
                os.fsync(f.fileno())
            syncdir(out_dir)
        assert table_path.stat().st_size == table_size

    done = {}
    for path in sorted(state_dir.glob("*.done")):
        mark = loadj(path)
        verify_marker(mark, generation, out_dir, table_path)
        fn = mark["source"]
        done[fn] = mark
        if (P.tmp / fn).exists():
            assert digest(P.tmp / fn) == fs[fn][1]
            (P.tmp / fn).unlink()

    if reuse_ple_path is not None:
        pure_ple, _ = classify_ple_shards(weight_files)
        for fn in pure_ple:
            if fn not in done:
                _, h = loadj(P.source / (fn + ".json"))
                mark = dict(
                    source=fn, generation=generation, source_keys=len(h),
                    files=[], lm4_regions=[], metrics={}, seconds=0.0, skipped_ple=True,
                )
                writej(state_dir / (fn + ".done"), mark)
                done[fn] = mark

    if not args.finalize:
        todo = [f for f in (weight_files[:3] if args.pilot else weight_files) if f not in done]
        with cf.ThreadPoolExecutor(1) as pool:
            nxt = pool.submit(fetch, todo[0]) if todo else None
            for i, fn in enumerate(todo):
                p = nxt.result()
                nxt = pool.submit(fetch, todo[i + 1]) if i + 1 < len(todo) else None
                done[fn] = process(
                    fn, p, fit, generation,
                    tier_cfg=tier_cfg, out_dir=out_dir, state_dir=state_dir,
                    table_path=table_path, reuse_ple=(reuse_ple_path is not None),
                )
    if args.pilot:
        assert all(f in done for f in weight_files[:3])
        print(f"Layer 0 complete ({tier_cfg['name']})", flush=True)
        return
    assert set(done) == set(weight_files)
    finalize(done, fit, cfg, orig, tier_cfg=tier_cfg, out_dir=out_dir, state_dir=state_dir,
             table_path=table_path, reuse_ple=reuse_ple_path, skip_engine_reader=args.skip_engine_reader)


if __name__ == "__main__":
    main()
