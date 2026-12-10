#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Kernel-level parity of the Qwen3 hybrid speculative-verify path, on any Intel OpenCL device.

Runs the shipped kernel sources, not a re-implementation, with the launch shapes the engine uses, and checks bit for bit:
  1. GDN conv: the M-row verify kernel equals the serial conv kernel, and leaves the history ring alone.
  2. GDN recurrence: qwen4_gdn_step_m8_f32 equals qwen3_gdn_step_f32, as a batch and as token-by-token decode.
  3. Full attention: one M-row verify equals M serial steps, with BF16 and with INT8 KV.
It also checks that INT8 KV stays close to BF16 KV, which catches a mis-wired argument.

Needs pyopencl, numpy and an Intel OpenCL runtime (an Arc GPU, or the CPU runtime from `pip install intel-opencl-rt
intel-cmplr-lib-rt`). Without one it prints SKIP and exits 0; XE_OCL_TEST_REQUIRE=1 makes that a failure.

    python3 tests/test_qwen3_verify_kernels_ocl.py

What a failure means: greedy speculative decoding can emit different tokens from serial greedy decoding.
"""
import os
import re
import sys
from pathlib import Path

KERNELS = Path(__file__).resolve().parent.parent / "kernels"
BUILD_OPTS = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt"


def skip(why):
    print(f"SKIP: {why}")
    sys.exit(1 if os.environ.get("XE_OCL_TEST_REQUIRE") == "1" else 0)


try:
    import numpy as np
    import pyopencl as cl
except ImportError as e:
    skip(f"{e.name} is not installed")


def pick_device():
    need = {"cl_intel_subgroups", "cl_intel_subgroups_short", "cl_intel_required_subgroup_size"}
    try:
        devices = [d for p in cl.get_platforms() for d in p.get_devices()]
    except cl.Error as e:
        skip(f"no OpenCL platform ({e})")
    usable = [d for d in devices if need <= set(d.extensions.split())]
    if not usable:
        skip("no OpenCL device with the Intel sub-group extensions")
    return next((d for d in usable if d.type & cl.device_type.GPU), usable[0])


def extract(file_name, roots):
    """The named kernels of one .cl file plus every inline function and macro they use, in file order."""
    text = (KERNELS / file_name).read_text()
    text = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.S)
    defs = {}
    for m in re.finditer(r"^#define[ \t]+(\w+)(?:[^\n]*\\\n)*[^\n]*", text, re.M):
        defs.setdefault(m.group(1), (m.start(), m.end()))
    head = r"^(?:__attribute__\(\([^\n]*\)\)\s*)*(?:inline|kernel void|__kernel void)\s[^\n({;]*?\b(\w+)\s*\("
    for m in re.finditer(head, text, re.M):
        i, depth = text.index("{", m.end()), 0
        while True:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            if depth == 0:
                break
            i += 1
        defs[m.group(1)] = (m.start(), i + 1)
    for m in re.finditer(r"^DEFINE_\w+\((\w+),[^\n]*\)", text, re.M):  # kernels stamped out by a macro
        defs[m.group(1)] = (m.start(), m.end())
    wanted, todo = {}, list(roots)
    while todo:
        name = todo.pop()
        if name in wanted or name not in defs:
            continue
        start, end = defs[name]
        wanted[name] = (start, text[start:end])
        todo += re.findall(r"\b[A-Za-z_]\w*\b", text[start:end])
    missing = [r for r in roots if r not in wanted]
    if missing:
        sys.exit(f"FAIL: {file_name} no longer defines {missing}")
    pragmas = "\n".join(re.findall(r"^#pragma OPENCL[^\n]*", text, re.M))
    return pragmas + "\n" + "\n".join(body for _, body in sorted(wanted.values()))


device = pick_device()
ctx = cl.Context([device])
queue = cl.CommandQueue(ctx)
rng = np.random.default_rng(7)
checks = failed = 0


def check(ok, what):
    global checks, failed
    checks += 1
    if not ok:
        failed += 1
        print(f"FAIL: {what}")


def build(file_name, roots):
    program = cl.Program(ctx, extract(file_name, roots)).build(options=BUILD_OPTS)
    return {name: cl.Kernel(program, name) for name in roots}


K = {}
K.update(build("qwen3_gdn.cl", ["qwen3_gdn_conv_silu_bf16", "qwen3_gdn_conv_silu_verify_bf16", "qwen3_gdn_step_f32",
                                "qwen3_qkv_gate_norm_rope_store_bf16"]))
K.update(build("qwen4_ops.cl", ["qwen4_gdn_step_m8_f32", "qwen4_qkv_gate_norm_rope_store_i8", "qwen4_attn_gqa_i8_d256"]))
K.update(build("xe2_ops.cl", ["attn_gqa_bf16_d256_pf", "attn_gqa_bf16_stage2"]))


def buf(array):
    return cl.Buffer(ctx, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(array))


def read(buffer, like):
    out = np.empty_like(like)
    cl.enqueue_copy(queue, out, buffer)
    return out


def launch(name, groups, local, *args):
    """Mirrors L0Runtime::launch: group counts, group sizes, then the arguments in order."""
    kernel = K[name]
    kernel.set_args(*[np.int32(a) if isinstance(a, int) else np.float32(a) if isinstance(a, float) else a for a in args])
    size = [g * l for g, l in zip(groups, local)]
    cl.enqueue_nd_range_kernel(queue, kernel, size, list(local)).wait()


def bf16(x):
    u = np.asarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def f32(b):
    return (b.astype(np.uint32) << 16).view(np.float32)


def normal(*shape, scale=1.0):
    return (rng.standard_normal(shape) * scale).astype(np.float32)


# ---- 1. GDN conv ----------------------------------------------------------------------------------------------------
def test_conv():
    C, hv_d = 640, 128
    for ab_dim in (8, 0):
        stride = C + hv_d + ab_dim
        for M in range(1, 17):
            for pos0 in (0, 1, 2, 3, 14, 37):
                raw, weights, ring = bf16(normal(M, stride)), bf16(normal(C, 4, scale=0.5)), bf16(normal(16, C))
                positions = np.arange(pos0, pos0 + M, dtype=np.int32)
                empty = np.zeros((M, C), np.uint16), np.zeros((M, C), np.uint16), np.zeros((M, max(ab_dim, 1)), np.uint16)
                serial, verify = [buf(a) for a in empty], [buf(a) for a in empty]
                rings = buf(ring), buf(ring)
                w, x, p = buf(weights), buf(raw), buf(positions)
                gx = (C + 255) // 256
                launch("qwen3_gdn_conv_silu_bf16", (gx, 1), (256, 1), x, w, rings[0], serial[0], serial[1], serial[2], p,
                       M, C, stride, C + hv_d, ab_dim, 0, 1)
                launch("qwen3_gdn_conv_silu_verify_bf16", (gx, M), (256, 1), x, w, rings[1], verify[0], verify[1],
                       verify[2], p, C, stride, C + hv_d, ab_dim)
                for what, like, a, b in zip(("qkv_conv", "raw_save", "ab_save"), empty, serial, verify):
                    check(np.array_equal(read(a, like), read(b, like)), f"conv {what} M={M} pos0={pos0} ab={ab_dim}")
                check(np.array_equal(read(rings[1], ring), ring), f"verify conv wrote the ring M={M} pos0={pos0}")


# ---- 2. GDN recurrence ----------------------------------------------------------------------------------------------
def test_gdn_step():
    Hk, Hv = 2, 6
    c_qkv, ab_stride = (2 * Hk + Hv) * 128, 2 * Hv + 5
    for M in range(2, 17):
        qkv, ab = bf16(normal(M, c_qkv)), bf16(normal(M, ab_stride))
        A_log, dt_bias = normal(Hv, scale=0.3), normal(Hv, scale=0.3)
        S0 = normal(Hv, 128, 128, scale=0.05)
        out_like = np.zeros((M, Hv * 128), np.uint16)
        a, d = buf(A_log), buf(dt_bias)

        def run(name, rows, qkv_rows, ab_rows, S, out, commit, write_out=1):
            gy = 4 if name == "qwen4_gdn_step_m8_f32" else 16
            launch(name, (Hv, gy), (128, 1), buf(qkv_rows), buf(ab_rows), a, d, S, out, rows, Hk, Hv, ab_stride, commit,
                   write_out)

        batched_s, batched_o = buf(S0), buf(out_like)
        run("qwen4_gdn_step_m8_f32", M, qkv, ab, batched_s, batched_o, 1)
        one_row_s, one_row_o = buf(S0), buf(out_like)
        run("qwen3_gdn_step_f32", M, qkv, ab, one_row_s, one_row_o, 1)
        verify_s, verify_o = buf(S0), buf(out_like)
        run("qwen4_gdn_step_m8_f32", M, qkv, ab, verify_s, verify_o, 0)
        commit_s = buf(S0)  # the commit after a verify updates the state and writes no output
        run("qwen4_gdn_step_m8_f32", M, qkv, ab, commit_s, buf(out_like), 1, write_out=0)

        serial_s, serial_o = buf(S0), np.zeros_like(out_like)
        for t in range(M):
            row = buf(out_like[:1])
            run("qwen3_gdn_step_f32", 1, qkv[t:t + 1], ab[t:t + 1], serial_s, row, 1)
            serial_o[t] = read(row, out_like[:1])[0]

        want_s = read(serial_s, S0).view(np.uint32)
        check(np.array_equal(read(batched_o, out_like), serial_o), f"GDN step output M={M}: batched != serial decode")
        check(np.array_equal(read(batched_s, S0).view(np.uint32), want_s), f"GDN step state M={M}: batched != serial")
        check(np.array_equal(read(one_row_o, out_like), serial_o), f"GDN step output M={M}: one-row kernel != serial")
        check(np.array_equal(read(one_row_s, S0).view(np.uint32), want_s), f"GDN step state M={M}: one-row != serial")
        check(np.array_equal(read(verify_o, out_like), serial_o), f"GDN verify output M={M} != serial decode")
        check(np.array_equal(read(verify_s, S0), S0), f"GDN verify (commit=0) changed the state M={M}")
        check(np.array_equal(read(commit_s, S0).view(np.uint32), want_s), f"GDN commit state M={M} != serial decode")


# ---- 3. full attention ----------------------------------------------------------------------------------------------
Hq, Hkv, D, MAX_SEQ = 6, 1, 256, 2112
ROW = Hq * 512 + 2 * Hkv * 256


def bucket_splits(quant, pos):
    """Mirrors q3_split_bucket / q3_bucket_splits in src/qwen3_hybrid_layout.hpp."""
    bucket = sum(pos >= edge for edge in (128, 2048, 8192, 32768, 65536))
    return {"bf16": (1, 8, 16, 32, 64, 128), "int8": (4, 16, 16, 32, 64, 128)}[quant][bucket]


class Attention:
    def __init__(self, quant, norms, inv_freq):
        self.quant = quant
        self.q_norm, self.k_norm, self.inv_freq = buf(norms[0]), buf(norms[1]), buf(inv_freq)
        dtype = np.uint16 if quant == "bf16" else np.int8
        self.k, self.v = buf(np.zeros((MAX_SEQ, Hkv, D), dtype)), buf(np.zeros((MAX_SEQ, Hkv, D), dtype))
        self.ks, self.vs = buf(np.zeros((MAX_SEQ, Hkv), np.float32)), buf(np.zeros((MAX_SEQ, Hkv), np.float32))

    def step(self, rows, pos0, attend=True):
        M = len(rows)
        positions = buf(np.arange(pos0, pos0 + M, dtype=np.int32))
        x = buf(rows)
        out_like = np.zeros((M, Hq, D), np.uint16)
        q, gate, out = buf(out_like), buf(out_like), buf(out_like)
        if self.quant == "int8":
            launch("qwen4_qkv_gate_norm_rope_store_i8", (Hq + Hkv, M), (128, 1), x, positions, self.inv_freq,
                   self.q_norm, self.k_norm, q, gate, self.k, self.v, self.ks, self.vs, Hq, Hkv, 1e-6)
        else:
            launch("qwen3_qkv_gate_norm_rope_store_bf16", (Hq + Hkv, M), (16, 1), x, positions, self.inv_freq,
                   self.q_norm, self.k_norm, q, gate, self.k, self.v, Hq, Hkv, 1e-6)
        if not attend:
            return None
        splits = bucket_splits(self.quant, pos0 + M - 1)
        mid_o = buf(np.zeros((M, Hq, splits, D), np.float32))
        mid_ml = buf(np.zeros((M, Hq, splits, 2), np.float32))
        scales = (self.ks, self.vs) if self.quant == "int8" else ()
        name = "qwen4_attn_gqa_i8_d256" if self.quant == "int8" else "attn_gqa_bf16_d256_pf"
        launch(name, (splits, Hkv, M), (Hq // Hkv * 16, 1, 1), q, self.k, self.v, *scales, positions, mid_o, mid_ml, out,
               Hq, Hkv, D, splits, 0, 0, 1.0 / 16.0)
        if splits > 1:
            launch("attn_gqa_bf16_stage2", (Hq, M), (256, 1), mid_o, mid_ml, out, Hq, D, splits)
        return read(out, out_like)


def test_attention():
    norms = bf16(normal(D, scale=0.1)), bf16(normal(D, scale=0.1))
    inv_freq = (1.0 / (1e6 ** (np.arange(32) / 32.0))).astype(np.float32)
    history = bf16(normal(MAX_SEQ, ROW))
    # Batch ends below, across and above the split-bucket edges at 128 and 2048.
    for pos0, M in ((0, 16), (100, 8), (120, 16), (300, 2), (2040, 16)):
        outputs = {}
        for quant in ("bf16", "int8"):
            verify, serial = Attention(quant, norms, inv_freq), Attention(quant, norms, inv_freq)
            rows = history[pos0:pos0 + M]
            for engine in (verify, serial):
                if pos0:
                    engine.step(history[:pos0], 0, attend=False)
            batched = verify.step(rows, pos0)
            one_by_one = np.concatenate([serial.step(rows[t:t + 1], pos0 + t) for t in range(M)])
            diff = int(np.count_nonzero(batched != one_by_one))
            check(diff == 0, f"{quant} attention pos0={pos0} M={M}: {diff}/{batched.size} values differ from serial")
            outputs[quant] = f32(batched).astype(np.float64).ravel()
        a, b = outputs["bf16"], outputs["int8"]
        cosine = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        check(cosine > 0.999, f"INT8 KV far from BF16 KV at pos0={pos0} M={M}: cosine {cosine:.5f}")


test_conv()
test_gdn_step()
test_attention()
print(f"{checks - failed}/{checks} checks passed on {device.name.strip()}")
sys.exit(1 if failed else 0)
