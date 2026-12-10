#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Bit parity of the single-pass QSA prefill kernels against the launches they replace, on an Intel Xe2 GPU.

Runs the shipped kernel sources with the launch shapes src/qwen4_model.cpp (launch_qsa) uses, and checks bit for bit:
  1. qwen4_qsa_xmx_prefill_v2_ki8_vmf4_g12 (one 384-item launch, heads 0..11) equals two launches of
     qwen4_qsa_xmx_prefill_v2_ki8_vmf4 (head_base 0 and 8), dense and sparse, Hq/Hkv = 24/2 and the --tp 2 shard 12/1.
  2. qwen4_qsa_indexer_score_xmx_bf16_nb4 equals qwen4_qsa_indexer_score_xmx_bf16 on every score slot, including the
     slots neither kernel writes, across row tails and strides that do not divide 8, 64 or 256.

Needs pyopencl, numpy and an Intel GPU with XMX (DPAS) and 2D block reads (Arc B-series). Without one it prints SKIP and
exits 0; XE_OCL_TEST_REQUIRE=1 makes that a failure.

    python3 tests/test_qwen4_qsa_g12_ocl.py

What a failure means: the gqa = 12 (Qwen3.8-Flash-Next) k8v4 prefill or the prefill indexer selects or attends
differently from the two-pass path, so greedy output can change.
"""
import os
import sys
from pathlib import Path

KERNELS = Path(__file__).resolve().parent.parent / "kernels"
BUILD_OPTS = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread"


def skip(why):
    print(f"SKIP: {why}")
    sys.exit(1 if os.environ.get("XE_OCL_TEST_REQUIRE") == "1" else 0)


try:
    import numpy as np
    import pyopencl as cl
except ImportError as e:
    skip(f"{e.name} is not installed")


def pick_device():
    need = {"cl_intel_subgroups", "cl_intel_required_subgroup_size"}
    try:
        devices = [d for p in cl.get_platforms() for d in p.get_devices() if d.type & cl.device_type.GPU]
    except cl.Error as e:
        skip(f"no OpenCL platform ({e})")
    usable = [d for d in devices if need <= set(d.extensions.split())]
    if not usable:
        skip("no Intel GPU with sub-groups")
    return usable[0]


device = pick_device()
ctx = cl.Context([device])
queue = cl.CommandQueue(ctx)
rng = np.random.default_rng(12)
checks = failed = 0


def check(ok, what):
    global checks, failed
    checks += 1
    if not ok:
        failed += 1
        print(f"FAIL: {what}")


def build(file_name, names):
    try:
        program = cl.Program(ctx, (KERNELS / file_name).read_text()).build(options=BUILD_OPTS)
    except cl.Error as e:  # a GPU without XMX or 2D block reads; ./kernels/build_all.sh gates the Xe2 compile itself
        skip(f"{file_name} does not build on {device.name.strip()}: {str(e).splitlines()[0]}")
    return {name: cl.Kernel(program, name) for name in names}


K = {}
K.update(build("qwen4_kv_manifold.cl", ["qwen4_qsa_xmx_prefill_v2_ki8_vmf4", "qwen4_qsa_xmx_prefill_v2_ki8_vmf4_g12"]))
K.update(build("qwen4_ops.cl", ["qwen4_qsa_indexer_score_xmx_bf16", "qwen4_qsa_indexer_score_xmx_bf16_nb4"]))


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


def normal(*shape, scale=1.0):
    return (rng.standard_normal(shape) * scale).astype(np.float32)


# ---- 1. k8v4 XMX prefill: one gqa = 12 launch vs two 8-head passes ------------------------------------------------
def union_of(positions, tiles, per_row):
    """Per 8-row tile: ascending union of every row's selected groups, a row bit mask per group, and the count."""
    g = np.zeros((tiles, 4096), np.int32)
    mask = np.zeros((tiles, 4096), np.uint8)
    cnt = np.zeros(tiles, np.int32)
    for t in range(tiles):
        rows = positions[t * 8:t * 8 + 8]
        picks = {}
        for r, p in enumerate(rows):
            full = (int(p) + 1) // 4  # groups that end before the row's own tail
            for grp in rng.choice(full, size=min(per_row, full), replace=False):
                picks[int(grp)] = picks.get(int(grp), 0) | (1 << r)
        order = sorted(picks)
        cnt[t] = len(order)
        g[t, :len(order)] = order
        mask[t, :len(order)] = [picks[x] for x in order]
    return g, mask, cnt


def test_prefill(Hq, Hkv, M, pos0, sparse):
    max_seq = pos0 + M + 16
    q = bf16(normal(M, Hq, 256))
    k_cache = rng.integers(-127, 128, size=(max_seq, Hkv, 256), dtype=np.int8)
    v_cache = rng.integers(0, 256, size=(max_seq, Hkv, 128), dtype=np.uint8)
    k_scale = rng.uniform(0.002, 0.02, size=(max_seq, Hkv)).astype(np.float32)
    v_scale = rng.uniform(0.5, 1.5, size=(max_seq, Hkv)).astype(np.float32)
    v_sink = bf16(normal(4, Hkv, 256))
    positions = np.arange(pos0, pos0 + M, dtype=np.int32)
    tiles = (M + 7) // 8
    ug, um, uc = union_of(positions, tiles, 48) if sparse else (
        np.zeros((tiles, 4096), np.int32), np.zeros((tiles, 4096), np.uint8), np.zeros(tiles, np.int32))
    ins = [buf(a) for a in (q, k_cache, v_cache, k_scale, v_scale, v_sink, ug, um, uc, positions)]
    out_like = np.full((M, Hq, 256), 0xFFFF, np.uint16)
    two_pass, one_pass = buf(out_like), buf(out_like)
    scale = 1.0 / 16.0
    for head_base in (0, 8):
        launch("qwen4_qsa_xmx_prefill_v2_ki8_vmf4", (tiles, Hkv), (256, 1), *ins, two_pass, M, Hq, Hkv, scale,
               int(sparse), head_base)
    launch("qwen4_qsa_xmx_prefill_v2_ki8_vmf4_g12", (tiles, Hkv), (384, 1), *ins, one_pass, M, Hq, Hkv, scale,
           int(sparse))
    a, b = read(two_pass, out_like), read(one_pass, out_like)
    diff = int(np.count_nonzero(a != b))
    what = f"k8v4 prefill Hq={Hq} Hkv={Hkv} M={M} pos0={pos0} sparse={int(sparse)}"
    check(diff == 0, f"{what}: {diff}/{a.size} BF16 outputs differ between the g12 launch and the two passes")
    check(not np.any(a == 0xFFFF), f"{what}: the two passes left output unwritten")


# ---- 2. Prefill indexer score: 4 K-blocks per subgroup vs 1 ---------------------------------------------------------
def test_score(M, score_stride, pos_lo, pos_hi):
    iq = bf16(normal(M, 4, 128, scale=0.5))
    k_pool = bf16(normal(score_stride, 128, scale=0.5))
    positions = rng.integers(pos_lo, pos_hi, size=M, dtype=np.int32)
    sentinel = np.full((M, score_stride), np.nan, np.float32)
    ins = [buf(a) for a in (iq, k_pool, positions)]
    one, four = buf(sentinel), buf(sentinel)
    gy = (M + 15) // 16
    launch("qwen4_qsa_indexer_score_xmx_bf16", ((score_stride + 63) // 64, gy), (128, 1), *ins, one, M, score_stride)
    launch("qwen4_qsa_indexer_score_xmx_bf16_nb4", ((score_stride + 255) // 256, gy), (128, 1), *ins, four, M,
           score_stride)
    a, b = read(one, sentinel).view(np.uint32), read(four, sentinel).view(np.uint32)
    diff = int(np.count_nonzero(a != b))
    check(diff == 0, f"indexer score M={M} stride={score_stride} pos=[{pos_lo},{pos_hi}): {diff}/{a.size} slots differ")
    got = read(four, sentinel)
    comp = np.minimum((positions + 1) >> 2, score_stride)
    live = np.arange(score_stride)[None, :] < comp[:, None]
    check(np.array_equal(~np.isnan(got), live), f"indexer score M={M} stride={score_stride}: wrong slots written")
    # Both kernels wrong the same way would pass the bit check: compare with sum_h relu(q_h . k_g) / sqrt(128).
    f = lambda b: (b.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    ref = np.maximum(np.einsum("mhd,gd->mhg", f(iq), f(k_pool)), 0.0).sum(axis=1) / np.sqrt(128.0)
    err = np.abs(np.where(live, got, 0.0) - np.where(live, ref, 0.0)).max()
    check(err <= 1e-4 * max(1.0, np.abs(ref).max()), f"indexer score M={M} stride={score_stride}: max error {err:.3g}")


for Hq, Hkv in ((24, 2), (12, 1)):
    for M, pos0 in ((8, 0), (37, 0), (64, 300), (29, 1021)):
        test_prefill(Hq, Hkv, M, pos0, sparse=False)
    for M, pos0 in ((8, 2400), (37, 3000), (64, 5003)):
        test_prefill(Hq, Hkv, M, pos0, sparse=True)

for M in (1, 16, 37, 200):
    for stride in (64, 1000, 1088, 2048, 4100):
        test_score(M, stride, 0, 4 * stride + 64)
    test_score(M, 8192, 8192, 32768)

print(f"{checks - failed}/{checks} checks passed on {device.name.strip()}")
sys.exit(1 if failed else 0)
