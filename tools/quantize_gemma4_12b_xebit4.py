#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Quantize dense Gemma-4 BF16 -> xe-serve XeBit4 (hf_int4_g16, Hadamard-128, Group-16 RTN).

Bit-exact with src/hadamard_signs.hpp and src/gemma4_model.cpp.

The seven attention and MLP projections of every language-model layer become q_pack / u_pack / d_row.
All other `model.language_model.*` tensors are written as BF16. Every packed tensor is unpacked and
compared with the solver's reconstruction (max drift <= 1e-4) before it is written.

Needs torch, safetensors and numpy. `--src` is a local checkpoint, single-file or sharded:

  hf download google/gemma-4-12B-it --local-dir ~/models/gemma-4-12B-it
  python3 tools/quantize_gemma4_12b_xebit4.py \\
     --src ~/models/gemma-4-12B-it --dst ~/models/gemma-4-12B-it-XeBit4

Optional native CPU RTN solver (no Rust dependencies):

  rustc --edition=2021 --crate-type=cdylib -O tools/quantize_gemma4_rtn.rs -o /tmp/libgemma4_rtn.so
  # Add --rtn-lib /tmp/libgemma4_rtn.so to the quantizer command.

Optional native OpenCL GPU RTN solver:

  cargo build --release --manifest-path tools/Cargo.toml
  # Add --rtn-lib tools/target/release/libgemma4_rtn.so --rtn-opencl-device 0.
  # Rotation and packing still run on the host.
"""
import argparse, ctypes, fcntl, hashlib, itertools, json, math, os, shutil, time, weakref
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors

HAD_SEED = 101
HAD_BLOCK = 128
GROUP_SIZE = 16
SHARD_LIMIT = 512_000_000
SOURCE_PREFIX = "model.language_model."
VISION_PREFIXES = ("model.vision_tower.", "model.embed_vision.")
QUANT_SUFFIXES = (".self_attn.q_proj.weight", ".self_attn.k_proj.weight", ".self_attn.v_proj.weight",
                  ".self_attn.o_proj.weight", ".mlp.gate_proj.weight", ".mlp.up_proj.weight", ".mlp.down_proj.weight")
CONFIG_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json",
                "chat_template.jinja", "special_tokens_map.json", "processor_config.json")


def signs_for_k(k: int, seed: int = HAD_SEED) -> torch.Tensor:
    s = (int(seed) * 100003 + int(k)) & 0xFFFFFFFF
    mt = [0] * 624
    mt[0] = s
    for i in range(1, 624):
        mt[i] = (1812433253 * (mt[i - 1] ^ (mt[i - 1] >> 30)) + i) & 0xFFFFFFFF
    idx = 624
    out = np.empty(k, dtype=np.int8)
    for pos in range(k):
        if idx >= 624:
            for kk in range(624):
                y = (mt[kk] & 0x80000000) | (mt[(kk + 1) % 624] & 0x7FFFFFFF)
                mt[kk] = mt[(kk + 397) % 624] ^ (y >> 1) ^ (0x9908B0DF if (y & 1) else 0)
            idx = 0
        y = mt[idx]; idx += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        out[pos] = 1 if (y & 1) else -1
    return torch.from_numpy(out)


def sign_sha256_for_k(k: int, seed: int = HAD_SEED) -> str:
    return hashlib.sha256(signs_for_k(k, seed).numpy().tobytes()).hexdigest()


_HAD = {}
def make_hadamard(dev: torch.device, bs: int = HAD_BLOCK) -> torch.Tensor:
    key = (str(dev), bs)
    if key not in _HAD:
        h = torch.tensor([[1.0]], device=dev, dtype=torch.float32)
        while h.shape[0] < bs:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        _HAD[key] = h / math.sqrt(float(bs))
    return _HAD[key]


@torch.no_grad()
def rotate_had(w: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    k = w.shape[-1]
    assert k % HAD_BLOCK == 0 and k == signs.numel()
    xs = w.float() * signs.to(device=w.device, dtype=torch.float32)
    return (xs.reshape(-1, HAD_BLOCK) @ make_hadamard(w.device)).reshape(xs.shape)


@torch.no_grad()
def rtn_g16_solve_4bit(w_rot: torch.Tensor):
    n, k = w_rot.shape
    ng = k // GROUP_SIZE
    wg = w_rot.reshape(n, ng, GROUP_SIZE)
    row_amax = wg.abs().amax(dim=(1, 2)).clamp_min(1e-12)
    dev = w_rot.device
    u_grid = torch.arange(1, 17, device=dev, dtype=torch.float32)
    ratios = (0.76, 0.82, 0.88, 0.94, 1.00, 1.06)

    best_err = torch.full((n,), 1e30, device=dev, dtype=torch.float32)
    best_d = torch.zeros(n, device=dev, dtype=torch.float32)
    best_q = torch.zeros((n, k), device=dev, dtype=torch.uint8)
    best_u = torch.zeros((n, ng), device=dev, dtype=torch.uint8)
    chunk_n = 256 if k >= 8192 else 512

    for r in ratios:
        dc = (row_amax * r) / 112.0
        re = torch.zeros(n, device=dev, dtype=torch.float32)
        qc = torch.empty((n, k), device=dev, dtype=torch.uint8)
        uc = torch.empty((n, ng), device=dev, dtype=torch.uint8)
        for s0 in range(0, n, chunk_n):
            s1 = min(n, s0 + chunk_n)
            wsub = wg[s0:s1]
            step = (dc[s0:s1, None, None, None] * u_grid[None, None, :, None]).clamp_min(1e-18)
            q_try = torch.clamp(torch.round(wsub[:, :, None, :] / step), -8.0, 7.0)
            rec = q_try * step
            err = (wsub[:, :, None, :] - rec).pow(2).sum(dim=-1)
            best_uidx = err.argmin(dim=-1)
            re[s0:s1] = err.gather(-1, best_uidx.unsqueeze(-1)).squeeze(-1).sum(dim=-1)
            uc[s0:s1] = best_uidx.to(torch.uint8)
            q_pick = q_try.gather(2, best_uidx[:, :, None, None].expand(-1, -1, 1, GROUP_SIZE)).squeeze(2)
            qc[s0:s1] = (q_pick + 8.0).to(torch.uint8).reshape(s1 - s0, k)
        better = re < best_err
        best_err = torch.where(better, re, best_err)
        best_d = torch.where(better, dc, best_d)
        best_q = torch.where(better[:, None], qc, best_q)
        best_u = torch.where(better[:, None], uc, best_u)

    return best_d, best_q, best_u


def load_rust_rtn(path: Path, threads: int, opencl_device: int | None = None):
    library = ctypes.CDLL(str(path.resolve()))
    if opencl_device is None:
        solve_native = library.xe_gemma4_rtn_g16
        solve_native.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_size_t] * 3
        solve_native.restype = None

        def run(*args):
            solve_native(*args, threads)
    else:
        initialize = library.xe_gemma4_rtn_opencl_init
        initialize.argtypes = [ctypes.c_size_t]
        initialize.restype = ctypes.c_void_p
        free = library.xe_gemma4_rtn_opencl_free
        free.argtypes = [ctypes.c_void_p]
        free.restype = None
        solve_native = library.xe_gemma4_rtn_opencl_solve
        solve_native.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_size_t, ctypes.c_uint32]
        solve_native.restype = ctypes.c_int
        context = initialize(opencl_device)
        if not context:
            raise RuntimeError(f"could not initialize Rust RTN on OpenCL GPU {opencl_device}")

        def run(*args):
            if solve_native(context, *args):
                raise RuntimeError("Rust OpenCL RTN solve failed")

        weakref.finalize(run, free, context)

    def solve(w_rot: torch.Tensor):
        n, k = w_rot.shape
        if w_rot.device.type != "cpu" or w_rot.dtype != torch.float32 or not n or not k or k % GROUP_SIZE:
            raise ValueError("Rust RTN requires a nonempty CPU FP32 matrix with columns divisible by 16")
        weights = w_rot.contiguous()
        d_row = torch.zeros(n, dtype=torch.float32, device="cpu")
        quants = torch.zeros((n, k), dtype=torch.uint8, device="cpu")
        scales = torch.zeros((n, k // GROUP_SIZE), dtype=torch.uint8, device="cpu")
        run(weights.data_ptr(), d_row.data_ptr(), quants.data_ptr(), scales.data_ptr(), n, k)
        return d_row, quants, scales

    return solve


@torch.no_grad()
def pack_xebit4(q_plus8: torch.Tensor, u_minus1: torch.Tensor):
    n, k = q_plus8.shape
    qb = q_plus8.to(torch.int64).reshape(n, k // 8, 8)
    bytes4 = (qb[:, :, 0:4] & 0xF) | ((qb[:, :, 4:8] & 0xF) << 4)
    dev = q_plus8.device
    shifts = torch.tensor([0, 8, 16, 24], device=dev, dtype=torch.int64).view(1, 1, 4)
    q_pack = (bytes4 << shifts).sum(dim=-1).to(torch.uint32).view(torch.int32).permute(1, 0).contiguous()

    ub = u_minus1.to(torch.int32).reshape(n, k // 64, 4)
    su = (4 * torch.arange(4, device=dev, dtype=torch.int32)).view(1, 1, 4)
    # gemma4_model.cpp checks dtype == "I16"!
    u_pack = (ub << su).sum(dim=-1).to(torch.uint16).view(torch.int16).permute(1, 0).contiguous()
    return q_pack, u_pack


@torch.no_grad()
def unpack_check(q_pack: torch.Tensor, u_pack: torch.Tensor, d_row: torch.Tensor, w_rec: torch.Tensor):
    k8, n = q_pack.shape
    k = k8 * 8
    qw = (q_pack.to(torch.int64) & 0xFFFFFFFF).permute(1, 0)
    dev = q_pack.device
    shifts = torch.tensor([0, 8, 16, 24], device=dev, dtype=torch.int64).view(1, 1, 4)
    by = (qw.unsqueeze(-1) >> shifts) & 0xFF
    q = torch.cat([(by & 0xF) - 8, ((by >> 4) & 0xF) - 8], dim=-1).reshape(n, k // 16, 16)
    uw = (u_pack.view(torch.uint16).to(torch.int32) & 0xFFFF).permute(1, 0)
    su = (4 * torch.arange(4, device=dev, dtype=torch.int32)).view(1, 1, 4)
    u = (((uw.unsqueeze(-1) >> su) & 0xF) + 1).reshape(n, k // 16, 1)
    chk = (q * u).reshape(n, k).float() * d_row[:, None]
    drift = float((chk - w_rec).abs().max().item())
    assert drift <= 1e-4, f"Round-trip drift {drift} > 1e-4"


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "xpu:0" if torch.xpu.is_available() else "cuda:0" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def source_weight_map(src: Path, include_vision: bool) -> dict[str, Path]:
    """Selected tensor name -> shard file, sorted by name. Single-file or sharded checkpoint."""
    index = src / "model.safetensors.index.json"
    single = src / "model.safetensors"
    if index.is_file():
        files = json.loads(index.read_text())["weight_map"]
    elif single.is_file():
        with safe_open(str(single), framework="pt", device="cpu") as f:
            files = dict.fromkeys(f.keys(), single.name)
    else:
        raise SystemExit(f"error: {src} has neither model.safetensors.index.json nor model.safetensors")
    prefixes = (SOURCE_PREFIX, *VISION_PREFIXES) if include_vision else (SOURCE_PREFIX,)
    weight_map = {k: src / files[k] for k in sorted(files) if k.startswith(prefixes)}
    if not any(k.endswith(QUANT_SUFFIXES) for k in weight_map):
        raise SystemExit(f"error: {src} has no {SOURCE_PREFIX}* projection weights to quantize")
    missing = sorted({p.name for p in weight_map.values() if not p.is_file()})
    if missing:
        raise SystemExit(f"error: {src} is missing shard file(s): {', '.join(missing)}")
    return weight_map


def file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sync_directory(path: Path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path: Path, value):
    partial = path.with_suffix(".json.partial")
    with partial.open("w") as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    partial.replace(path)
    sync_directory(path.parent)


def plan_shards(source_map: dict[str, Path]):
    current = {}
    size = 0
    for shard, names in itertools.groupby(source_map, key=source_map.__getitem__):
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for name in names:
                shape = f.get_slice(name).get_shape()
                if name.startswith(SOURCE_PREFIX) and name.endswith(QUANT_SUFFIXES):
                    n, k = shape
                    if k % HAD_BLOCK:
                        raise ValueError(f"{name}: input dimension {k} must be divisible by {HAD_BLOCK}")
                    output_size = n * (k // 2 + k // 32 + 4)
                else:
                    output_size = math.prod(shape) * 2
                if current and size + output_size > SHARD_LIMIT:
                    yield current
                    current = {}
                    size = 0
                current[name] = (shard, shape)
                size += output_size
    if current:
        yield current


def iter_tensors(weight_map: dict[str, Path]):
    """Yield (name, CPU tensor) in weight_map order, with one shard file open at a time."""
    for shard, names in itertools.groupby(weight_map, key=weight_map.__getitem__):
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for name in names:
                yield name, f.get_tensor(name)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", required=True, help="BF16 Gemma-4 checkpoint directory")
    ap.add_argument("--dst", required=True, help="output directory for the XeBit4 checkpoint")
    ap.add_argument("--threads", type=int, default=12, help="torch CPU threads")
    ap.add_argument("--device", default="auto", help="auto (xpu:0, then cuda:0, then cpu) or a torch device string")
    ap.add_argument("--rtn-lib", type=Path, help="optional Rust RTN shared library")
    ap.add_argument("--rtn-opencl-device", type=int, help="OpenCL GPU index for Rust RTN (default: Rust on CPU)")
    ap.add_argument("--source-revision", help="upstream revision to record in the conversion manifest")
    ap.add_argument("--include-vision", action="store_true", help="copy the vision tower and projector in their original dtype")
    args = ap.parse_args()

    if args.rtn_opencl_device is not None and (args.rtn_lib is None or args.rtn_opencl_device < 0):
        ap.error("--rtn-opencl-device requires --rtn-lib and a nonnegative GPU index")
    torch.set_num_threads(args.threads)
    src = Path(args.src).expanduser().resolve()
    dst = Path(args.dst).expanduser().resolve()
    if src == dst:
        raise SystemExit("error: --dst must differ from --src")
    dev = resolve_device("cpu" if args.rtn_lib and args.device == "auto" else args.device)
    if args.rtn_lib and dev.type != "cpu":
        ap.error("--rtn-lib requires --device cpu for rotation and packing; select a GPU solver with --rtn-opencl-device")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.with_name(f".{dst.name}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"error: another conversion is using {dst}") from None
        convert(src, dst, dev, args)


def convert(src: Path, dst: Path, dev: torch.device, args):
    source_map = source_weight_map(src, args.include_vision)
    shards = list(plan_shards(source_map))
    config_files = [src / name for name in CONFIG_FILES if (src / name).is_file()]
    source_files = sorted(set(source_map.values()) | set(config_files))
    identity = {
        "source_revision": args.source_revision,
        "source_files": {str(path.relative_to(src)): file_sha256(path) for path in source_files},
        "converter_sha256": file_sha256(Path(__file__)),
        "library_sha256": file_sha256(args.rtn_lib) if args.rtn_lib else None,
        "torch": torch.__version__,
        "device": str(dev),
        "opencl_device": args.rtn_opencl_device,
        "include_vision": args.include_vision,
        "shard_limit": SHARD_LIMIT,
    }
    published = dst.is_dir() and any(dst.iterdir())
    work = dst if published else dst.with_name(f".{dst.name}.partial")
    work.mkdir(exist_ok=True)
    manifest_path = work / "conversion.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest["identity"] != identity:
            raise SystemExit(f"error: conversion inputs changed; choose a new output directory ({work})")
    elif published or any(path.name != "conversion.json.partial" for path in work.iterdir()):
        raise SystemExit(f"error: {work} exists without a conversion manifest")
    else:
        manifest = {"identity": identity, "shards": {}}
        write_json(manifest_path, manifest)

    solve = None
    signs_cache: dict[int, torch.Tensor] = {}
    execution_device = str(dev)
    if args.rtn_opencl_device is not None:
        execution_device = f"OpenCL GPU {args.rtn_opencl_device} (host rotation and packing)"
    print(f"Converting {len(source_map)} tensors into {len(shards)} shards on {execution_device}", flush=True)
    t0 = time.monotonic()
    weight_map = {}
    total_bytes = 0
    k_seen = set()
    for i, shard in enumerate(shards, 1):
        filename = f"model-{i:05d}.safetensors"
        target = work / filename
        expected = set()
        for name, (_, shape) in shard.items():
            if name.startswith(SOURCE_PREFIX) and name.endswith(QUANT_SUFFIXES):
                k_seen.add(shape[1])
                expected.update(name.removesuffix(".weight") + suffix for suffix in (".q_pack", ".u_pack", ".d_row"))
            else:
                expected.add(name)
        entry = manifest["shards"].get(filename)
        if entry and set(entry["tensors"]) == expected and target.is_file() and file_sha256(target) == entry["sha256"]:
            print(f"  Reusing verified {filename}", flush=True)
        else:
            if published:
                raise SystemExit(f"error: published checkpoint failed validation at {target}")
            if solve is None:
                solve = load_rust_rtn(args.rtn_lib, args.threads, args.rtn_opencl_device) if args.rtn_lib else rtn_g16_solve_4bit
            tensors = {}
            for name, tensor in iter_tensors({name: path for name, (path, _) in shard.items()}):
                if name.startswith(SOURCE_PREFIX) and name.endswith(QUANT_SUFFIXES):
                    tensors.update(quantize_projection(name, tensor, solve, dev, signs_cache))
                else:
                    tensors[name] = tensor.to(torch.bfloat16) if name.startswith(SOURCE_PREFIX) else tensor
            partial = target.with_suffix(".partial")
            save_safetensors(tensors, str(partial))
            with safe_open(str(partial), framework="pt", device="cpu") as f:
                if set(f.keys()) != expected:
                    raise RuntimeError(f"incomplete shard: {partial}")
            with partial.open("rb") as f:
                os.fsync(f.fileno())
            entry = {"sha256": file_sha256(partial), "tensors": sorted(expected),
                     "bytes": sum(t.numel() * t.element_size() for t in tensors.values())}
            del tensors
            partial.replace(target)
            manifest["shards"][filename] = entry
            write_json(manifest_path, manifest)
            print(f"  Wrote {filename} ({entry['bytes'] / 1e9:.2f} GB) at {time.monotonic() - t0:.1f}s", flush=True)
        weight_map.update(dict.fromkeys(entry["tensors"], filename))
        total_bytes += entry["bytes"]

    index = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
    qcfg = {
        "quant_method": "hf_int4_g16",
        "bits": 4,
        "group_size": GROUP_SIZE,
        "had_block": HAD_BLOCK,
        "had_seed": HAD_SEED,
        "sign_sha256_by_k": {str(k): sign_sha256_for_k(k, HAD_SEED) for k in sorted(k_seen)},
    }
    if published:
        for name, value in (("model.safetensors.index.json", index), ("quantization_config.json", qcfg)):
            if json.loads((dst / name).read_text()) != value:
                raise SystemExit(f"error: published {name} failed validation")
        for source in config_files:
            if file_sha256(dst / source.name) != identity["source_files"][source.name]:
                raise SystemExit(f"error: published {source.name} failed validation")
    else:
        write_json(work / "model.safetensors.index.json", index)
        write_json(work / "quantization_config.json", qcfg)
        for source in config_files:
            target = work / source.name
            shutil.copyfile(source, target)
            with target.open("rb") as f:
                os.fsync(f.fileno())
        sync_directory(work)
        work.rename(dst)
        sync_directory(dst.parent)
    print(f"Verified {dst} ({total_bytes / 1e9:.2f} GB)", flush=True)


def quantize_projection(name, tensor, solve, dev, signs_cache):
    n_out, k_in = tensor.shape
    if k_in not in signs_cache:
        signs_cache[k_in] = signs_for_k(k_in, HAD_SEED)
    w_rot = rotate_had(tensor.to(dev), signs_cache[k_in])
    d_row, q_u8, u_u8 = solve(w_rot)
    n_groups = k_in // GROUP_SIZE
    signed = (q_u8.float() - 8.0).reshape(n_out, n_groups, GROUP_SIZE)
    w_rec = (signed * (u_u8.float() + 1.0).unsqueeze(-1)).reshape(n_out, k_in) * d_row[:, None]
    q_pack, u_pack = pack_xebit4(q_u8, u_u8)
    unpack_check(q_pack, u_pack, d_row, w_rec)
    prefix = name.removesuffix(".weight")
    return {prefix + suffix: value.cpu() for suffix, value in
            ((".q_pack", q_pack), (".u_pack", u_pack), (".d_row", d_row))}


if __name__ == "__main__":
    main()
