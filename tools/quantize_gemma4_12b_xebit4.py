#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Quantize dense Gemma-4 BF16 -> xe-serve XeBit4 (hf_int4_g16, Hadamard-128, Group-16 RTN or Full-H GPTQ).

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

Optional Full-H GPTQ (`--gptq --calib-dir DIR`, same packed format, manifest v2). DIR holds captured projection inputs:

  calibration.json   {"schema": 1, "capture_source": "engine"|"torch", "chat_template": bool,
                      "eval_start_pos": int or [int per row], "seq_len": T, "rows": N,
                      "template_sha256": str, "tokenizer_sha256": str}
  input_ids.npy      int [N, T]: the calibration rows (no <bos> after position 0)
  layer_LLL.TAP.CCCC.safetensors   "x": [n, T, K] inputs of layer LLL's TAP, "rows": int64 [n] row indices
                     TAP: attn_in (q/k/v), attn_out (o), mlp_in (gate/up), mlp_down_in (down)

H = sum over rows of X[eval_start_pos:]^T X[eval_start_pos:] (template rows masked), accumulated `--hessian-block-rows`
rows at a time in FP64, in the Hadamard-rotated basis the packed weights use. A chat-template checkpoint needs
`--chat-template` and a bundle built with the chat template. Without `--gptq` the RTN output is unchanged.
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
GPTQ_ALGORITHM = "gptq_full_h_uncentered"
GPTQ_ALGORITHM_VERSION = 1
MANIFEST_SCHEMA_GPTQ = 2
CALIBRATION_SCHEMA = 1
CAPTURE_SOURCES = ("engine", "torch")
DAMP_LADDER = (0.05, 0.10, 0.35)  # relative to mean(diag H); escalated on Cholesky failure
GPTQ_FALLBACK_TOLERANCE = 1.0001  # GPTQ is kept only when its Hessian loss <= RTN loss * this
PROJ_CLASS = {".self_attn.q_proj.weight": "q", ".self_attn.k_proj.weight": "k", ".self_attn.v_proj.weight": "v",
              ".self_attn.o_proj.weight": "o", ".mlp.gate_proj.weight": "gate", ".mlp.up_proj.weight": "up",
              ".mlp.down_proj.weight": "down"}
DAMP_BY_PROJ = {"q": 0.05, "k": 0.05, "v": 0.05, "o": 0.05, "gate": 0.10, "up": 0.10, "down": 0.35}
TAP_BY_PROJ = {"q": "attn_in", "k": "attn_in", "v": "attn_in", "o": "attn_out",
               "gate": "mlp_in", "up": "mlp_in", "down": "mlp_down_in"}
# Dense Gemma-4 serves W4A16 decode and W4A8 prefill; there are no routed experts.
PARITY_ARM = {"dense": "w4a16_decode+w4a8_prefill", "experts": "none"}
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


_EYE_CACHE: dict[int, torch.Tensor] = {}


@torch.no_grad()
def compute_cholesky_u(h: torch.Tensor, damps=DAMP_LADDER):
    """U = cholesky(H^-1)^T via reverse Cholesky + triangular solve, trying each relative damp in `damps` in order.

    Returns (u, dead, damp_used); u is None when every rung fails. Columns with diag(H) <= 0 never saw an input:
    they are returned in `dead` (the solver zeroes them) instead of becoming NaN.
    """
    h64 = h.detach().cpu().double()
    k = h64.shape[0]
    diag = torch.diagonal(h64)
    dead = diag <= 0.0
    if dead.any():
        h64 = h64.clone()
        h64[dead, dead] = 1.0
    mean_d = float(diag[~dead].mean()) if (~dead).any() else 1.0
    if not math.isfinite(mean_d) or mean_d <= 0.0:
        mean_d = 1.0
    idx = torch.arange(k)
    if k not in _EYE_CACHE:
        _EYE_CACHE[k] = torch.eye(k, dtype=torch.float64)
    for damp in damps:
        hd = h64.clone()
        hd[idx, idx] += damp * mean_d
        try:
            lr = torch.linalg.cholesky(torch.flip(hd, (0, 1)))
            u = torch.flip(torch.linalg.solve_triangular(lr, _EYE_CACHE[k], upper=False), (0, 1))
        except RuntimeError:
            continue
        if torch.isfinite(u).all():
            return u.float(), dead, damp
    return None, dead, None


@torch.no_grad()
def gptq_g16_solve_stacked(
    w_rot: torch.Tensor,
    u_mat: torch.Tensor,
    dead: torch.Tensor,
    d_rows_list: list[torch.Tensor],
    bits_list: tuple[int, ...],
    bs: int = 128,
):
    """Solve all bit-widths in bits_list simultaneously in one stacked batched pass (verbatim from quantize_qwen4_xebit.py)."""
    b, n, k = w_rot.shape
    nb = len(bits_list)
    ng = k // GROUP_SIZE
    dev = w_rot.device

    w_base = w_rot.clone()
    if dead.any():
        w_base.masked_fill_(dead[:, None, :], 0.0)
    w_work = w_base.repeat(nb, 1, 1)
    d_all = torch.cat(d_rows_list, dim=0)
    lo_t = torch.cat([torch.full((b, 1), -8.0 if bi == 4 else -4.0, device=dev) for bi in bits_list], dim=0)
    hi_t = torch.cat([torch.full((b, 1), 7.0 if bi == 4 else 3.0, device=dev) for bi in bits_list], dim=0)
    off_t = torch.cat([torch.full((b, 1), 8.0 if bi == 4 else 4.0, device=dev) for bi in bits_list], dim=0)

    u_grid = torch.arange(1, 17, device=dev, dtype=torch.float32)
    step_all = (d_all[:, :, None, None] * u_grid[None, None, :, None]).clamp_min(1e-18)
    udiag_rep = torch.diagonal(u_mat, dim1=1, dim2=2).clamp_min(1e-12).repeat(nb, 1)
    u_rep = u_mat.repeat(nb, 1, 1)

    qf_out = torch.empty((nb * b, n, k), device=dev, dtype=torch.float32)
    u_out = torch.empty((nb * b, n, ng), device=dev, dtype=torch.uint8)
    w_rec = torch.empty((nb * b, n, k), device=dev, dtype=torch.float32)

    lo_4d = lo_t[:, :, None, None]
    hi_4d = hi_t[:, :, None, None]

    for b0 in range(0, k, bs):
        b1 = min(k, b0 + bs)
        blen = b1 - b0
        w_blk = w_work[:, :, b0:b1].clone()
        u_blk = u_rep[:, b0:b1, b0:b1]
        err = torch.empty_like(w_blk)

        for g0 in range(0, blen, GROUP_SIZE):
            g1 = g0 + GROUP_SIZE
            wg = w_blk[:, :, g0:g1]
            qt = torch.clamp(torch.round(wg[:, :, None, :] / step_all), lo_4d, hi_4d)
            err_u = (wg[:, :, None, :] - qt * step_all).pow(2).sum(dim=-1)
            best_uidx = err_u.argmin(dim=-1)
            u_out[:, :, (b0 + g0) // GROUP_SIZE] = best_uidx.to(torch.uint8)
            g_step = (d_all * (best_uidx.float() + 1.0)).clamp_min(1e-18)

            for j in range(GROUP_SIZE):
                col_i = g0 + j
                wcol = w_blk[:, :, col_i]
                qcol = torch.clamp(torch.round(wcol / g_step), lo_t, hi_t)
                rcol = qcol * g_step
                qf_out[:, :, b0 + col_i] = qcol + off_t
                w_rec[:, :, b0 + col_i] = rcol
                e_col = (wcol - rcol) / udiag_rep[:, b0 + col_i : b0 + col_i + 1]
                err[:, :, col_i] = e_col
                if col_i + 1 < blen:
                    w_blk[:, :, col_i + 1 :] -= e_col[:, :, None] * u_blk[:, col_i, col_i + 1 :][:, None, :]
        if b1 < k:
            w_work[:, :, b1:] -= torch.bmm(err, u_rep[:, b0:b1, b1:])

    q_u8 = qf_out.to(torch.uint8)
    return (
        [q_u8[t * b : (t + 1) * b] for t in range(nb)],
        [u_out[t * b : (t + 1) * b] for t in range(nb)],
        [w_rec[t * b : (t + 1) * b] for t in range(nb)],
    )


def hessian_loss(w: torch.Tensor, w_rec: torch.Tensor, h: torch.Tensor) -> float:
    """tr((W - Q) H (W - Q)^T) = ||(W - Q) X^T||_F^2 for H = X^T X, all in the rotated basis."""
    diff = (w - w_rec).double()
    return float(((diff @ h.to(diff.device, torch.float64)) * diff).sum().item())


def _bos_token_id(src: Path):
    for name in ("config.json", "generation_config.json"):
        path = src / name
        if path.is_file():
            cfg = json.loads(path.read_text())
            for c in (cfg, cfg.get("text_config") or {}):
                if isinstance(c.get("bos_token_id"), int):
                    return c["bos_token_id"]
    return None


def is_chat_checkpoint(src: Path) -> bool:
    if (src / "chat_template.jinja").is_file():
        return True
    tc = src / "tokenizer_config.json"
    return tc.is_file() and bool(json.loads(tc.read_text()).get("chat_template"))


class Calibration:
    """A validated calibration bundle (see the module docstring). Every rule here refuses; nothing is inferred."""

    def __init__(self, calib_dir: Path, src: Path, chat_template: bool, block_rows: int):
        meta_path = calib_dir / "calibration.json"
        ids_path = calib_dir / "input_ids.npy"
        if not meta_path.is_file() or not ids_path.is_file():
            raise SystemExit(f"error: {calib_dir} needs calibration.json and input_ids.npy")
        meta = json.loads(meta_path.read_text())
        if meta.get("schema") != CALIBRATION_SCHEMA:
            raise SystemExit(f"error: calibration.json schema {meta.get('schema')!r} is not {CALIBRATION_SCHEMA}")
        if meta.get("capture_source") not in CAPTURE_SOURCES:
            raise SystemExit(f"error: calibration.json capture_source must be one of {CAPTURE_SOURCES}")
        if is_chat_checkpoint(src) and not chat_template:
            raise SystemExit("error: this checkpoint has a chat template; GPTQ calibration requires --chat-template "
                             "(single-turn template rows scored from eval_start_pos)")
        if chat_template and meta.get("chat_template") is not True:
            raise SystemExit("error: --chat-template given but calibration.json was not built with the chat template")
        ids = np.load(ids_path, allow_pickle=False)
        if ids.ndim != 2 or not np.issubdtype(ids.dtype, np.integer):
            raise SystemExit("error: input_ids.npy must be an integer [rows, seq_len] array")
        n, t = ids.shape
        if meta.get("rows") != n or meta.get("seq_len") != t:
            raise SystemExit(f"error: calibration.json rows/seq_len {meta.get('rows')}/{meta.get('seq_len')} "
                             f"do not match input_ids.npy {n}/{t}")
        esp = meta.get("eval_start_pos")
        esp = [esp] * n if isinstance(esp, int) else esp
        if not isinstance(esp, list) or len(esp) != n or not all(isinstance(e, int) for e in esp):
            raise SystemExit("error: eval_start_pos must be an int or one int per row")
        if any(e < 0 or 2 * e >= t for e in esp):
            raise SystemExit("error: every eval_start_pos must satisfy 0 <= eval_start_pos < seq_len / 2")
        if chat_template:
            if any(e < 1 for e in esp):
                raise SystemExit("error: chat-template rows need eval_start_pos >= 1 (the template prefix is masked)")
            bos = _bos_token_id(src)
            if bos is None:
                raise SystemExit("error: cannot verify chat-template rows: no bos_token_id in config.json")
            if (ids[:, 1:] == bos).any():
                r, c = np.argwhere(ids[:, 1:] == bos)[0]
                raise SystemExit(f"error: calibration row {r} has <bos> at position {c + 1} (mid-row <bos> is refused)")
        if block_rows < 1:
            raise SystemExit("error: --hessian-block-rows must be >= 1")
        self.dir = calib_dir
        self.rows, self.seq_len = n, t
        self.eval_start_pos = esp
        self.block_rows = block_rows
        self.capture_source = meta["capture_source"]
        self.summary = {
            "rows": n, "seq_len": t, "chat_template": bool(chat_template),
            "eval_start_pos": esp[0] if len(set(esp)) == 1 else esp,
            "template_sha256": meta.get("template_sha256"), "tokenizer_sha256": meta.get("tokenizer_sha256"),
            "corpus_sha256": file_sha256(ids_path), "blocked_x": True, "hessian_block_rows": block_rows,
        }

    def tiles(self, layer: int, tap: str) -> list[Path]:
        paths = sorted(self.dir.glob(f"layer_{layer:03d}.{tap}.*.safetensors"))
        if not paths:
            raise SystemExit(f"error: no calibration tiles for layer {layer} {tap} in {self.dir}")
        return paths

    @torch.no_grad()
    def hessian(self, layer: int, tap: str, signs_for, dev: torch.device):
        """Masked, rotated H = sum_r X_r[esp_r:]^T X_r[esp_r:] in FP64, read block_rows rows at a time.

        Returns (H, tile_sha256 by file name). Refuses on missing/duplicate rows, a wrong shape or row count,
        non-finite values or an asymmetric result.
        """
        h = None
        k = None
        seen = np.zeros(self.rows, dtype=bool)
        count = 0
        hashes = {}
        for path in self.tiles(layer, tap):
            hashes[path.name] = file_sha256(path)
            with safe_open(str(path), framework="pt", device="cpu") as f:
                rows = f.get_tensor("rows").to(torch.int64)
                xs = f.get_slice("x")
                shape = xs.get_shape()
                if len(shape) != 3 or shape[0] != rows.numel() or shape[1] != self.seq_len:
                    raise SystemExit(f"error: {path.name}: x must be [len(rows), {self.seq_len}, K], got {shape}")
                if k is None:
                    k = shape[2]
                    h = torch.zeros((k, k), dtype=torch.float64)
                elif shape[2] != k:
                    raise SystemExit(f"error: {path.name}: K {shape[2]} differs from {k}")
                for r0 in range(0, rows.numel(), self.block_rows):
                    r1 = min(rows.numel(), r0 + self.block_rows)
                    x = xs[r0:r1].to(dev, torch.float32)
                    if not torch.isfinite(x).all():
                        raise SystemExit(f"error: {path.name}: non-finite activations in rows {r0}..{r1 - 1}")
                    parts = []
                    for i, r in enumerate(rows[r0:r1].tolist()):
                        if not 0 <= r < self.rows or seen[r]:
                            raise SystemExit(f"error: {path.name}: row {r} is out of range or duplicated")
                        seen[r] = True
                        parts.append(x[i, self.eval_start_pos[r]:])  # the masked-Hessian-row law
                    xm = rotate_had(torch.cat(parts), signs_for(k))
                    count += xm.shape[0]
                    h += (xm.T @ xm).double().cpu()
        if not seen.all():
            raise SystemExit(f"error: layer {layer} {tap}: rows {np.flatnonzero(~seen)[:8].tolist()} have no tile")
        expect = sum(self.seq_len - e for e in self.eval_start_pos)
        if count != expect:
            raise SystemExit(f"error: layer {layer} {tap}: {count} Hessian rows, expected {expect}")
        scale = float(h.abs().max())
        if not math.isfinite(scale) or float((h - h.T).abs().max()) > 1e-6 * max(scale, 1e-30):
            raise SystemExit(f"error: layer {layer} {tap}: Hessian is not finite and symmetric")
        return (h + h.T) * 0.5, hashes


def recipe_id(recipe: dict) -> str:
    return "sha256:" + hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def gptq_recipe(calib: "Calibration") -> dict:
    """Everything that decides the GPTQ bits, except the source checkpoint (recorded in conversion.json)."""
    return {
        "algorithm": GPTQ_ALGORITHM, "algorithm_version": GPTQ_ALGORITHM_VERSION,
        "bits": 4, "group_size": GROUP_SIZE, "had_block": HAD_BLOCK, "had_seed": HAD_SEED,
        "damp_by_proj": DAMP_BY_PROJ, "damp_ladder": list(DAMP_LADDER),
        "fallback_tolerance": GPTQ_FALLBACK_TOLERANCE, "parity_arm": PARITY_ARM,
        "capture_source": calib.capture_source, "calibration": calib.summary,
    }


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
    ap.add_argument("--gptq", action="store_true", help="Full-H GPTQ from captured activations (needs --calib-dir); default RTN")
    ap.add_argument("--calib-dir", type=Path, help="calibration bundle for --gptq (format in the module docstring)")
    ap.add_argument("--chat-template", action="store_true",
                    help="calibration rows use the chat template; required for chat-template checkpoints")
    ap.add_argument("--hessian-block-rows", type=int, default=4, help="calibration rows per Hessian accumulation block")
    args = ap.parse_args()

    if args.rtn_opencl_device is not None and (args.rtn_lib is None or args.rtn_opencl_device < 0):
        ap.error("--rtn-opencl-device requires --rtn-lib and a nonnegative GPU index")
    if args.gptq != (args.calib_dir is not None):
        ap.error("--gptq and --calib-dir go together")
    if args.chat_template and not args.gptq:
        ap.error("--chat-template applies to --gptq calibration only")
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
    calib = None
    if args.gptq:
        calib = Calibration(args.calib_dir.expanduser().resolve(), src, args.chat_template, args.hessian_block_rows)
        identity["gptq_recipe_id"] = recipe_id(gptq_recipe(calib))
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
    hessians = HessianCache(calib, dev, signs_cache) if calib else None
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
            modules, tiles = {}, {}
            for name, tensor in iter_tensors({name: path for name, (path, _) in shard.items()}):
                if name.startswith(SOURCE_PREFIX) and name.endswith(QUANT_SUFFIXES) and hessians:
                    packed, modules[name], used = quantize_projection_gptq(name, tensor, solve, dev, signs_cache, hessians)
                    tensors.update(packed)
                    tiles.update(used)
                elif name.startswith(SOURCE_PREFIX) and name.endswith(QUANT_SUFFIXES):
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
            if hessians:
                entry.update(modules=modules, tiles=tiles)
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
    if calib:
        qcfg.update(gptq_manifest(calib, manifest))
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



class HessianCache:
    """Hessians and their Cholesky factors for the current layer. q/k/v share attn_in, gate/up share mlp_in."""

    def __init__(self, calib: Calibration, dev: torch.device, signs_cache: dict):
        self.calib, self.dev, self.signs_cache = calib, dev, signs_cache
        self.layer = None
        self.taps = {}

    def signs_for(self, k: int) -> torch.Tensor:
        if k not in self.signs_cache:
            self.signs_cache[k] = signs_for_k(k, HAD_SEED)
        return self.signs_cache[k]

    def get(self, layer: int, tap: str, damps: tuple):
        if layer != self.layer:
            self.layer, self.taps = layer, {}
        if tap not in self.taps:
            self.taps[tap] = {"hessian": self.calib.hessian(layer, tap, self.signs_for, self.dev), "chol": {}}
        slot = self.taps[tap]
        if damps not in slot["chol"]:
            slot["chol"][damps] = compute_cholesky_u(slot["hessian"][0], damps)
        h, hashes = slot["hessian"]
        return h, slot["chol"][damps], hashes


def quantize_projection_gptq(name, tensor, solve, dev, signs_cache, hessians: HessianCache):
    """GPTQ one projection with a per-module RTN fallback. Returns (packed tensors, module report, tile hashes)."""
    suffix = next(sfx for sfx in QUANT_SUFFIXES if name.endswith(sfx))
    cls = PROJ_CLASS[suffix]
    layer = int(name.removeprefix(SOURCE_PREFIX + "layers.").split(".", 1)[0])
    damps = tuple(d for d in DAMP_LADDER if d >= DAMP_BY_PROJ[cls])
    h, (u, dead, damp), hashes = hessians.get(layer, TAP_BY_PROJ[cls], damps)
    n_out, k_in = tensor.shape
    if h.shape[0] != k_in:
        raise SystemExit(f"error: {name}: Hessian is {h.shape[0]}x{h.shape[0]}, weight input is {k_in}")
    w_rot = rotate_had(tensor.to(dev), hessians.signs_for(k_in))
    d_row, q_u8, u_u8 = solve(w_rot)
    d_row = d_row.to(dev)
    signed = (q_u8.float() - 8.0).reshape(n_out, k_in // GROUP_SIZE, GROUP_SIZE)
    w_rec = (signed * (u_u8.float() + 1.0).unsqueeze(-1)).reshape(n_out, k_in) * d_row[:, None]
    loss_r = hessian_loss(w_rot, w_rec, h)
    report = {"class": cls, "damp": damp, "loss_rtn": loss_r, "loss_gptq": None, "mode": "rtn"}
    if u is None:
        report["reason"] = "cholesky_exhausted"
    else:
        qg, ug, rg = gptq_g16_solve_stacked(w_rot[None], u[None].to(dev), dead[None].to(dev), [d_row[None]], (4,))
        loss_g = hessian_loss(w_rot, rg[0][0], h)
        report["loss_gptq"] = loss_g
        if math.isfinite(loss_g) and loss_g <= loss_r * GPTQ_FALLBACK_TOLERANCE:
            report["mode"] = "gptq"
            q_u8, u_u8, w_rec = qg[0][0], ug[0][0], rg[0][0]
        else:
            report["reason"] = "gptq_loss_worse"
    q_pack, u_pack = pack_xebit4(q_u8, u_u8)
    unpack_check(q_pack, u_pack, d_row, w_rec)
    prefix = name.removesuffix(".weight")
    packed = {prefix + sfx: value.cpu() for sfx, value in
              ((".q_pack", q_pack), (".u_pack", u_pack), (".d_row", d_row))}
    return packed, report, hashes


def gptq_manifest(calib: Calibration, manifest: dict) -> dict:
    """quantization_config.json v2 fields. Refuses an artifact in which GPTQ converted nothing."""
    modules, tiles = {}, {}
    for entry in manifest["shards"].values():
        modules.update(entry["modules"])
        tiles.update(entry["tiles"])
    counts = {cls: 0 for cls in DAMP_BY_PROJ}
    by_layer = {}
    for name, rep in modules.items():
        layer = int(name.removeprefix(SOURCE_PREFIX + "layers.").split(".", 1)[0])
        gptq = rep["mode"] == "gptq"
        counts[rep["class"]] += gptq
        by_layer[layer] = by_layer.get(layer, 0) + gptq
    for layer in sorted(layer for layer, n in by_layer.items() if n == 0):
        print(f"  WARNING: layer {layer}: GPTQ lost to RTN on every projection", flush=True)
    if not any(counts.values()):
        raise SystemExit("error: GPTQ beat RTN on no module; refusing to label this artifact GPTQ")
    recipe = gptq_recipe(calib)
    capture = hashlib.sha256(json.dumps(tiles, sort_keys=True).encode()).hexdigest()
    return {
        "manifest_schema": MANIFEST_SCHEMA_GPTQ,
        "algorithm": GPTQ_ALGORITHM,
        "algorithm_version": GPTQ_ALGORITHM_VERSION,
        "capture_source": calib.capture_source,
        "calibration": {**calib.summary, "capture_sha256": capture},
        "damp_by_proj": DAMP_BY_PROJ,
        "damp_ladder": list(DAMP_LADDER),
        "fallback_tolerance": GPTQ_FALLBACK_TOLERANCE,
        "gptq_counts": counts,
        "module_counts": {cls: sum(r["class"] == cls for r in modules.values()) for cls in DAMP_BY_PROJ},
        "parity_arm": PARITY_ARM,
        "recipe_id": recipe_id(recipe),
        "publishable": False,
    }

if __name__ == "__main__":
    main()
