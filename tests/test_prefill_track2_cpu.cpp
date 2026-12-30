// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU sub-group emulator checks for the prefill kernels of the MoE gate_up path (fused W4A8 gate_up + SiLU +
// FWHT-128 + actq8 family, gather, weighted reduce, bucketing) and of the HC prefill projections (W8A16 and the
// opt-in W8A8 pair). No GPU and no Level Zero.
//
// The test compiles the kernel sources themselves (kernels/qwen4_moe_kernels.cl, kernels/qwen4_i8_tiers.cl and the
// qwen4_moe_reduce_add_shared_inv_bf16 kernel of kernels/qwen4_ops.cl) with clang's OpenCL front end for the host
// CPU, behind a shim that implements the Intel sub-group builtins. Every work item runs on its own fiber; a
// sub-group collective parks the fiber until all 16 lanes arrived, a barrier until the whole work-group did. Each
// kernel is then compared bitwise with plain reference math written from its specification:
//   1. Emulator fidelity on kernels that are unchanged and verified on hardware: qwen4_moe_w4a8_dpas_tile128_bf16,
//      qwen4_moe_silu_actq8_had128, qwen4_moe_gather_i8, qwen4_moe_reduce_add_shared_inv_bf16,
//      qwen4_hc_down_w8a16_pre_s16.
//   2. Fused W4A8 gate_up + SiLU + FWHT128 + actq8 at I = 128 / 256 / 384 / 512 (every I % 128 == 0 the dispatch
//      accepts) == tile128 + silu_actq8_had128 == reference, over tile lengths up to 128, invalid-expert tiles, idle
//      work-groups, with and without bias, and the scattered (Perm) unfused store path.
//   3. Token-major qwen4_moe_gather_i8_tok == qwen4_moe_gather_i8 == reference.
//   4. Wide qwen4_moe_reduce_add_shared_inv_w_bf16 == qwen4_moe_reduce_add_shared_inv_bf16 == reference, with the
//      per-element FP32 fma chain in k order.
//   5. qwen4_moe_bucket_slm_hist + _scatter: tile tables and stable order match the reference with or without
//      InvPerm. Exercise uneven chunks and expert IDs routed into the overflow bucket.
//   6. HC prefill: qwen4_hc_down_w8a16_pre == _s16 == reference, qwen4_hc_up_w8a16_pre == _v2 == reference; the
//      opt-in W8A8 trio (qwen4_hc_norm_actq8_pre, qwen4_hc_down_w8a8_pre, qwen4_hc_up_w8a8_pre) == reference, and
//      == the W8A16 kernels on int8-exact activations and unit scales (to within one BF16 ulp: the two paths sum in
//      different FP32 orders).
//   7. Four-row W8A16 decode, comparing split and unsplit kernels to the corresponding FP32 reduction orders.
//
// What the emulator does not model: register pressure / spills (the 0-spill gate stays with kernels/build_all.sh),
// timing, L1 prefetches (no-ops here), the exact GPU `exp` / `native_exp` (both use the host expf in every kernel
// and in the references, so comparisons stay exact), and the HW order inside one BF16 DPAS (ascending k here; the
// same instruction is used by every kernel and by the references).
//
// Build & run (x86-64 Linux host, clang >= 14 in PATH; -rdynamic exports the emulator's C ABI to the kernel object):
//   g++ -std=c++20 -O2 -Wall -Wextra -ffp-contract=off -rdynamic -Isrc tests/test_prefill_track2_cpu.cpp -o /tmp/test_prefill_track2_cpu -ldl
//   /tmp/test_prefill_track2_cpu [repo-root]
#if !defined(__x86_64__) || !defined(__linux__)
#error "tests/test_prefill_track2_cpu.cpp needs a Linux x86-64 host (ucontext fibers, clang -target x86_64)"
#endif

#define _GNU_SOURCE 1            // dlinfo(RTLD_DI_LINKMAP), link_map::l_phdr
#include <dlfcn.h>
#include <link.h>
#include <setjmp.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <ucontext.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

static int g_fail = 0;

static void check(bool ok, const std::string& what) {
    printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

// ---------------------------------------------------------------------------------------------------------
// Shim, part 1: declarations in front of every kernel source.
// ---------------------------------------------------------------------------------------------------------
static const char* kPrelude = R"CL(
// xe-serve CPU sub-group emulator: shim prelude. Compiled by clang -x cl in front of a kernel source. Declares the
// Intel builtins the kernel sources call and clang's own OpenCL header does not know (DPAS, BF16 conversion, 2D
// block IO) plus the C ABI of the test harness. The definitions live in the shim TU (prelude + postlude).
#define EMU_OVLD __attribute__((overloadable))
#define EMU_CONV __attribute__((convergent))

// ---- harness ABI (C linkage, implemented by the C++ test) ----
int   emu_collective(int tag, void* slot, int nbytes, int arg);
void  emu_barrier(void);
int   emu_dpas(int kind, const void* a, const void* b, void* c);
long  emu_local_id(int d);
long  emu_group_id(int d);
long  emu_local_size(int d);
long  emu_global_size(int d);
long  emu_global_id(int d);
long  emu_global_offset(int d);
long  emu_num_groups(int d);
long  emu_enqueued_local_size(int d);
uint  emu_work_dim(void);
uint  emu_sub_group_id(void);
uint  emu_sub_group_local_id(void);
uint  emu_num_sub_groups(void);
long  emu_global_linear_id(void);
long  emu_local_linear_id(void);
float emu_expf(float);
int   emu_atomic_add(void* p, int nbytes, int add);

// ---- IGC DPAS (sub-group size 16) ----
EMU_OVLD EMU_CONV int8   intel_sub_group_i8_i8_matrix_mad_k32(short8 a, int8 b, int8 c);
EMU_OVLD EMU_CONV int8   intel_sub_group_bf16_bf16_matrix_mad_k16(short8 a, int8 b, int8 c);
EMU_OVLD EMU_CONV float8 intel_sub_group_bf16_bf16_matrix_mad_k16(short8 a, int8 b, float8 c);
EMU_OVLD EMU_CONV float4 intel_sub_group_bf16_bf16_matrix_mad_k16(short4 a, int8 b, float4 c);
EMU_OVLD EMU_CONV float  intel_sub_group_bf16_bf16_matrix_mad_k16(short a, int8 b, float c);
// ---- IGC BF16 conversion ----
ushort  intel_convert_bfloat16_as_ushort(float f);
float   intel_convert_as_bfloat16_float(ushort u);
ushort8 intel_convert_bfloat168_as_ushort8(float8 v);
ushort16 intel_convert_bfloat1616_as_ushort16(float16 v);

// ---- Intel 2D block IO, pointer forms (width / pitch in bytes, height in rows, coordinates in elements) ----
#define EMU_2D_DECL_READ(NAME, T)                                                                        \
    void intel_sub_group_2d_block_read_##NAME(const global void* b, int w, int h, int p, int2 c, T* d); \
    void intel_sub_group_2d_block_prefetch_##NAME(const global void* b, int w, int h, int p, int2 c);
#define EMU_2D_DECL_WRITE(NAME, T)                                                                       \
    void intel_sub_group_2d_block_write_##NAME(global void* b, int w, int h, int p, int2 c, const T* s);
EMU_2D_DECL_READ(16b_32r16x2c, ushort)
EMU_2D_DECL_READ(16b_16r16x1c, ushort)
EMU_2D_DECL_READ(16b_16r16x2c, ushort)
EMU_2D_DECL_READ(16b_8r16x2c, ushort)
EMU_2D_DECL_READ(16b_4r16x2c, ushort)
EMU_2D_DECL_READ(16b_8r16x1c, ushort)
EMU_2D_DECL_READ(16b_2r16x1c, ushort)
EMU_2D_DECL_READ(32b_16r16x1c, uint)
EMU_2D_DECL_READ(32b_8r16x1c, uint)
EMU_2D_DECL_READ(32b_4r16x1c, uint)
EMU_2D_DECL_WRITE(16b_8r16x1c, ushort)
EMU_2D_DECL_WRITE(32b_8r16x1c, uint)
)CL";

// ---------------------------------------------------------------------------------------------------------
// Shim, part 2: definitions (compiled once, linked with the kernel objects).
// ---------------------------------------------------------------------------------------------------------
static const char* kPostlude = R"CL(
// xe-serve CPU sub-group emulator: shim postlude. Every work item is one fiber of the harness; a sub-group collective
// parks the calling fiber until all 16 lanes arrived (every kernel is intel_reqd_sub_group_size(16)).
#define EMU_OVLD __attribute__((overloadable))
#define EMU_CONV __attribute__((convergent))
#define EMU_CONSTFN __attribute__((const))
#define EMU_UNROLL _Pragma("unroll")

// ---- host libm (the kernel image is linked against -lm) ----
float expf(float); float rintf(float); float fabsf(float);
float fmaxf(float, float); float fminf(float, float); float fmaf(float, float, float);

// ---- work-item functions ----
EMU_OVLD EMU_CONSTFN size_t get_local_id(uint d)            { return (size_t)emu_local_id(d); }
EMU_OVLD EMU_CONSTFN size_t get_local_size(uint d)          { return (size_t)emu_local_size(d); }
EMU_OVLD EMU_CONSTFN size_t get_group_id(uint d)            { return (size_t)emu_group_id(d); }
EMU_OVLD EMU_CONSTFN size_t get_global_id(uint d)           { return (size_t)emu_global_id(d); }
EMU_OVLD EMU_CONSTFN size_t get_global_size(uint d)         { return (size_t)emu_global_size(d); }
EMU_OVLD EMU_CONSTFN size_t get_global_offset(uint d)       { return (size_t)emu_global_offset(d); }
EMU_OVLD EMU_CONSTFN size_t get_num_groups(uint d)          { return (size_t)emu_num_groups(d); }
EMU_OVLD EMU_CONSTFN size_t get_enqueued_local_size(uint d) { return (size_t)emu_enqueued_local_size(d); }
EMU_OVLD EMU_CONSTFN uint get_work_dim(void)                { return emu_work_dim(); }
EMU_OVLD EMU_CONSTFN size_t get_global_linear_id(void)      { return (size_t)emu_global_linear_id(); }
EMU_OVLD EMU_CONSTFN size_t get_local_linear_id(void)       { return (size_t)emu_local_linear_id(); }
EMU_OVLD EMU_CONSTFN uint get_num_sub_groups(void)          { return emu_num_sub_groups(); }
EMU_OVLD EMU_CONSTFN uint get_sub_group_id(void)            { return emu_sub_group_id(); }
EMU_OVLD EMU_CONSTFN uint get_sub_group_local_id(void)      { return emu_sub_group_local_id(); }

// ---- synchronization and atomics (one fiber runs at a time: a plain access is already atomic) ----
EMU_OVLD EMU_CONV void barrier(cl_mem_fence_flags f)  { (void)f; emu_barrier(); }
EMU_OVLD EMU_CONV void work_group_barrier(cl_mem_fence_flags f) { (void)f; emu_barrier(); }
EMU_OVLD EMU_CONV void work_group_barrier(cl_mem_fence_flags f, memory_scope s) { (void)f; (void)s; emu_barrier(); }
EMU_OVLD EMU_CONV void sub_group_barrier(cl_mem_fence_flags f) { (void)f; (void)emu_collective(1, 0, 0, 0); }
EMU_OVLD void atomic_work_item_fence(cl_mem_fence_flags f, memory_order o, memory_scope s) { (void)f; (void)o; (void)s; }
EMU_OVLD int  atomic_inc(volatile global int* p)  { return (*p)++; }
EMU_OVLD uint atomic_inc(volatile global uint* p) { return (*p)++; }
EMU_OVLD int  atomic_inc(volatile local int* p)   { return (*p)++; }
EMU_OVLD uint atomic_inc(volatile local uint* p)  { return (*p)++; }
// Only one host fiber executes at a time. These operations do not yield.
EMU_OVLD int atomic_fetch_min_explicit(volatile generic atomic_int* p, int v, memory_order o, memory_scope s) {
    (void)o; (void)s;
    volatile generic int* q = (volatile generic int*)p;
    const int old = *q;
    if (v < old) *q = v;
    return old;
}
EMU_OVLD uint atomic_fetch_or_explicit(volatile generic atomic_uint* p, uint v, memory_order o, memory_scope s) {
    (void)o; (void)s;
    volatile generic uint* q = (volatile generic uint*)p;
    const uint old = *q;
    *q = old | v;
    return old;
}
EMU_OVLD uint atomic_fetch_add_explicit(volatile generic atomic_uint* p, uint v, memory_order o, memory_scope s) {
    (void)o; (void)s; return (uint)emu_atomic_add((void*)p, 4, (int)v);
}

// ---- sub-group collectives: op | (type << 8) travels to the harness; the result is written back through the slot ----
#define EMU_OP_ADD 10
#define EMU_OP_MAX 11
#define EMU_OP_MIN 12
#define EMU_OP_SCAN_ADD 13
#define EMU_OP_XOR 20
#define EMU_OP_BCAST 21
#define EMU_OP_SHUFFLE 22
#define EMU_T_INT 0
#define EMU_T_UINT 1
#define EMU_T_LONG 2
#define EMU_T_ULONG 3
#define EMU_T_SHORT 4
#define EMU_T_USHORT 5
#define EMU_T_CHAR 6
#define EMU_T_UCHAR 7
#define EMU_T_FLOAT 8
#define EMU_TAG(TID, OP) (((TID) << 8) | (OP))
#define EMU_RED(NAME, TY, OP, TID) EMU_OVLD EMU_CONV TY sub_group_##NAME(TY x) { \
    (void)emu_collective(EMU_TAG(TID, OP), &x, (int)sizeof(TY), 0); return x; }
#define EMU_RED_ALL(NAME, OP) \
    EMU_RED(NAME, int, OP, EMU_T_INT) EMU_RED(NAME, uint, OP, EMU_T_UINT) EMU_RED(NAME, long, OP, EMU_T_LONG) \
    EMU_RED(NAME, ulong, OP, EMU_T_ULONG) EMU_RED(NAME, short, OP, EMU_T_SHORT) EMU_RED(NAME, ushort, OP, EMU_T_USHORT) \
    EMU_RED(NAME, char, OP, EMU_T_CHAR) EMU_RED(NAME, uchar, OP, EMU_T_UCHAR) EMU_RED(NAME, float, OP, EMU_T_FLOAT)
EMU_RED_ALL(reduce_add, EMU_OP_ADD)
EMU_RED_ALL(reduce_max, EMU_OP_MAX)
EMU_RED_ALL(reduce_min, EMU_OP_MIN)
EMU_RED_ALL(scan_inclusive_add, EMU_OP_SCAN_ADD)
#define EMU_SHFL(TY, TID) EMU_OVLD EMU_CONV TY sub_group_shuffle_xor(TY x, uint m) { \
        (void)emu_collective(EMU_TAG(TID, EMU_OP_XOR), &x, (int)sizeof(TY), (int)m); return x; } \
    EMU_OVLD EMU_CONV TY sub_group_broadcast(TY x, uint id) { \
        (void)emu_collective(EMU_TAG(TID, EMU_OP_BCAST), &x, (int)sizeof(TY), (int)id); return x; } \
    EMU_OVLD EMU_CONV TY sub_group_shuffle(TY x, uint id) { \
        (void)emu_collective(EMU_TAG(TID, EMU_OP_SHUFFLE), &x, (int)sizeof(TY), (int)id); return x; }
EMU_SHFL(int, EMU_T_INT) EMU_SHFL(uint, EMU_T_UINT) EMU_SHFL(long, EMU_T_LONG) EMU_SHFL(ulong, EMU_T_ULONG)
EMU_SHFL(float, EMU_T_FLOAT) EMU_SHFL(short, EMU_T_SHORT) EMU_SHFL(ushort, EMU_T_USHORT)
EMU_SHFL(char, EMU_T_CHAR) EMU_SHFL(uchar, EMU_T_UCHAR)
// A vector goes through the same rendezvous as the bytes it occupies.
#define EMU_SHFLV(TY, N) EMU_OVLD EMU_CONV TY##N sub_group_shuffle_xor(TY##N x, uint m) { \
        (void)emu_collective(EMU_OP_XOR, &x, (int)sizeof(x), (int)m); return x; } \
    EMU_OVLD EMU_CONV TY##N sub_group_broadcast(TY##N x, uint id) { \
        (void)emu_collective(EMU_OP_BCAST, &x, (int)sizeof(x), (int)id); return x; }
EMU_SHFLV(float, 2) EMU_SHFLV(float, 4) EMU_SHFLV(float, 8) EMU_SHFLV(float, 16) EMU_SHFLV(int, 2) EMU_SHFLV(int, 4)
EMU_SHFLV(int, 8) EMU_SHFLV(int, 16) EMU_SHFLV(uint, 2) EMU_SHFLV(uint, 4) EMU_SHFLV(uint, 8) EMU_SHFLV(uint, 16)
EMU_SHFLV(ulong, 2) EMU_SHFLV(ulong, 4) EMU_SHFLV(ulong, 8) EMU_SHFLV(ulong, 16) EMU_SHFLV(long, 2) EMU_SHFLV(long, 4)
EMU_SHFLV(long, 8) EMU_SHFLV(long, 16) EMU_SHFLV(ushort, 8) EMU_SHFLV(uchar, 8) EMU_SHFLV(uchar, 16) EMU_SHFLV(short, 8)

// ---- math: one host expf for both exp and native_exp ----
EMU_OVLD EMU_CONSTFN float native_exp(float x) { return emu_expf(x); }
#define EMU_NEXP(N) EMU_OVLD EMU_CONSTFN float##N native_exp(float##N x) { \
    EMU_UNROLL for (int i = 0; i < (N); ++i) x[i] = emu_expf(x[i]); return x; }
EMU_NEXP(2) EMU_NEXP(3) EMU_NEXP(4) EMU_NEXP(8) EMU_NEXP(16)
#define EMU_F1(NAME, FN) EMU_OVLD EMU_CONSTFN float NAME(float a) { return FN(a); } \
    EMU_OVLD EMU_CONSTFN float2 NAME(float2 a) { EMU_UNROLL for (int i = 0; i < 2; ++i) a[i] = FN(a[i]); return a; } \
    EMU_OVLD EMU_CONSTFN float4 NAME(float4 a) { EMU_UNROLL for (int i = 0; i < 4; ++i) a[i] = FN(a[i]); return a; } \
    EMU_OVLD EMU_CONSTFN float8 NAME(float8 a) { EMU_UNROLL for (int i = 0; i < 8; ++i) a[i] = FN(a[i]); return a; } \
    EMU_OVLD EMU_CONSTFN float16 NAME(float16 a) { EMU_UNROLL for (int i = 0; i < 16; ++i) a[i] = FN(a[i]); return a; }
EMU_F1(exp, expf)
EMU_F1(rint, rintf)
EMU_F1(fabs, fabsf)
EMU_OVLD EMU_CONSTFN float fmax(float a, float b) { return fmaxf(a, b); }
EMU_OVLD EMU_CONSTFN float fmin(float a, float b) { return fminf(a, b); }
EMU_OVLD EMU_CONSTFN float8 fmax(float8 a, float8 b) { EMU_UNROLL for (int i = 0; i < 8; ++i) a[i] = fmaxf(a[i], b[i]); return a; }
EMU_OVLD EMU_CONSTFN float8 fmin(float8 a, float8 b) { EMU_UNROLL for (int i = 0; i < 8; ++i) a[i] = fminf(a[i], b[i]); return a; }
EMU_OVLD EMU_CONSTFN float fma(float a, float b, float c) { return fmaf(a, b, c); }
EMU_OVLD EMU_CONSTFN float native_recip(float x) { return 1.0f / x; }
EMU_OVLD EMU_CONSTFN float8 native_recip(float8 x) { return (float8)1.0f / x; }
EMU_OVLD EMU_CONSTFN float native_divide(float x, float y) { return x / y; }
EMU_OVLD EMU_CONSTFN float4 fma(float4 a, float4 b, float4 c) {
    EMU_UNROLL for (int i = 0; i < 4; ++i) a[i] = fmaf(a[i], b[i], c[i]); return a; }
EMU_OVLD EMU_CONSTFN float8 fma(float8 a, float8 b, float8 c) { \
    EMU_UNROLL for (int i = 0; i < 8; ++i) a[i] = fmaf(a[i], b[i], c[i]); return a; }
EMU_OVLD EMU_CONSTFN float clamp(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }
EMU_OVLD EMU_CONSTFN int   min(int a, int b)   { return a < b ? a : b; }
EMU_OVLD EMU_CONSTFN uint  min(uint a, uint b) { return a < b ? a : b; }
EMU_OVLD EMU_CONSTFN int   max(int a, int b)   { return a > b ? a : b; }
EMU_OVLD EMU_CONSTFN uint  max(uint a, uint b) { return a > b ? a : b; }
EMU_OVLD EMU_CONSTFN uint  bitselect(uint a, uint b, uint c) { return (a & ~c) | (b & c); }
EMU_OVLD EMU_CONSTFN float8 convert_float8(int8 v) { float8 r; EMU_UNROLL for (int i = 0; i < 8; ++i) r[i] = (float)v[i]; return r; }

EMU_OVLD EMU_CONSTFN float8 convert_float8(char8 v) {
    float8 r; EMU_UNROLL for (int i = 0; i < 8; ++i) r[i] = (float)v[i]; return r; }
EMU_OVLD EMU_CONSTFN float16 convert_float16(char16 v) {
    return (float16)(convert_float8(v.lo), convert_float8(v.hi)); }

// ---- IGC BF16 conversion (round to nearest even) ----
float   intel_convert_as_bfloat16_float(ushort u) { return as_float((uint)u << 16); }
ushort  intel_convert_bfloat16_as_ushort(float f) {
    const uint u = as_uint(f);
    return (ushort)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
ushort8 intel_convert_bfloat168_as_ushort8(float8 v) {
    return (ushort8)(intel_convert_bfloat16_as_ushort(v.s0), intel_convert_bfloat16_as_ushort(v.s1),
                     intel_convert_bfloat16_as_ushort(v.s2), intel_convert_bfloat16_as_ushort(v.s3),
                     intel_convert_bfloat16_as_ushort(v.s4), intel_convert_bfloat16_as_ushort(v.s5),
                     intel_convert_bfloat16_as_ushort(v.s6), intel_convert_bfloat16_as_ushort(v.s7));
}

ushort16 intel_convert_bfloat1616_as_ushort16(float16 v) {
    return (ushort16)(intel_convert_bfloat168_as_ushort8(v.lo), intel_convert_bfloat168_as_ushort8(v.hi));
}

// ---- IGC DPAS. C lane l holds column l (c[r] = row r); B lane l holds column l (b[j] = k j for 8-bit, two BF16
//      per element for 16-bit); A is transposed: lane k holds k pair k of the 8 rows, element r of lane k is A[r][k]
//      (bf16: lane k holds A[r][k] in element r). Exact INT32 for INT8; one FP32 fma per k, ascending, for BF16. ----
EMU_OVLD EMU_CONV int8 intel_sub_group_i8_i8_matrix_mad_k32(short8 a, int8 b, int8 c) {
    int8 r = c; (void)emu_dpas(1, &a, &b, &r); return r;
}
EMU_OVLD EMU_CONV int8 intel_sub_group_bf16_bf16_matrix_mad_k16(short8 a, int8 b, int8 c) {
    int8 r = c; (void)emu_dpas(2, &a, &b, &r); return r;
}
EMU_OVLD EMU_CONV float8 intel_sub_group_bf16_bf16_matrix_mad_k16(short8 a, int8 b, float8 c) {
    float8 r = c; (void)emu_dpas(3, &a, &b, &r); return r;
}
EMU_OVLD EMU_CONV float4 intel_sub_group_bf16_bf16_matrix_mad_k16(short4 a, int8 b, float4 c) {
    float4 r = c; (void)emu_dpas(5, &a, &b, &r); return r;
}
EMU_OVLD EMU_CONV float intel_sub_group_bf16_bf16_matrix_mad_k16(short a, int8 b, float c) {
    float r = c; (void)emu_dpas(4, &a, &b, &r); return r;
}

// ---- sub-group block IO. A message of N elements per lane is 16 * N elements delivered transposed: element i of
//      lane l is p[16 * i + l], the register layout of the GRF rows the message lands in (the layout
//      q4_load_u4x2_safe spells out for _us2 and qwen4_moe_silu_actq8_had128 for _uc8). ----
#define EMU_BLK_RD(T, N, SFX, AS) EMU_OVLD EMU_CONV T##N intel_sub_group_block_read##SFX(const AS T* p) { \
    T##N r; const int l = (int)emu_sub_group_local_id(); \
    EMU_UNROLL for (int i = 0; i < (N); ++i) r[i] = p[16 * i + l]; \
    return r; }
#define EMU_BLK_WR(T, N, SFX, AS) EMU_OVLD EMU_CONV void intel_sub_group_block_write##SFX(AS T* p, T##N v) { \
    const int l = (int)emu_sub_group_local_id(); \
    EMU_UNROLL for (int i = 0; i < (N); ++i) p[16 * i + l] = v[i]; }
#define EMU_BLK_RD1(T, SFX, AS) EMU_OVLD EMU_CONV T intel_sub_group_block_read##SFX(const AS T* p) { \
    return p[(int)emu_sub_group_local_id()]; }
#define EMU_BLK_WR1(T, SFX, AS) EMU_OVLD EMU_CONV void intel_sub_group_block_write##SFX(AS T* p, T v) { \
    p[(int)emu_sub_group_local_id()] = v; }
#define EMU_BLK1(T, SFX) EMU_BLK_RD1(T, SFX, global) EMU_BLK_RD1(T, SFX, local) EMU_BLK_RD1(T, SFX, constant) \
    EMU_BLK_RD1(T, SFX, private) EMU_BLK_WR1(T, SFX, global) EMU_BLK_WR1(T, SFX, local)
#define EMU_BLK(T, N, SFX) EMU_BLK_RD(T, N, SFX, global) EMU_BLK_RD(T, N, SFX, local) EMU_BLK_RD(T, N, SFX, constant) \
    EMU_BLK_RD(T, N, SFX, private) EMU_BLK_WR(T, N, SFX, global) EMU_BLK_WR(T, N, SFX, local)
#define EMU_BLK_T(T, P) EMU_BLK1(T, P) EMU_BLK(T, 2, P##2) EMU_BLK(T, 4, P##4) EMU_BLK(T, 8, P##8) EMU_BLK(T, 16, P##16)
EMU_BLK_T(uint,) EMU_BLK_T(int, _i) EMU_BLK_T(ushort, _us) EMU_BLK_T(short, _ss) EMU_BLK_T(uchar, _uc) EMU_BLK_T(char, _sc)
// unsigned aliases of the uint forms
#define EMU_BLK_UI1 EMU_OVLD EMU_CONV uint intel_sub_group_block_read_ui(const global uint* p) { return intel_sub_group_block_read(p); } \
    EMU_OVLD EMU_CONV uint intel_sub_group_block_read_ui(const local uint* p) { return intel_sub_group_block_read(p); } \
    EMU_OVLD EMU_CONV uint intel_sub_group_block_read_ui(const constant uint* p) { return intel_sub_group_block_read(p); } \
    EMU_OVLD EMU_CONV void intel_sub_group_block_write_ui(global uint* p, uint v) { intel_sub_group_block_write(p, v); } \
    EMU_OVLD EMU_CONV void intel_sub_group_block_write_ui(local uint* p, uint v) { intel_sub_group_block_write(p, v); }
#define EMU_BLK_UI(N) EMU_OVLD EMU_CONV uint##N intel_sub_group_block_read_ui##N(const global uint* p) { return intel_sub_group_block_read##N(p); } \
    EMU_OVLD EMU_CONV uint##N intel_sub_group_block_read_ui##N(const local uint* p) { return intel_sub_group_block_read##N(p); } \
    EMU_OVLD EMU_CONV uint##N intel_sub_group_block_read_ui##N(const constant uint* p) { return intel_sub_group_block_read##N(p); } \
    EMU_OVLD EMU_CONV void intel_sub_group_block_write_ui##N(global uint* p, uint##N v) { intel_sub_group_block_write##N(p, v); } \
    EMU_OVLD EMU_CONV void intel_sub_group_block_write_ui##N(local uint* p, uint##N v) { intel_sub_group_block_write##N(p, v); }
EMU_BLK_UI1 EMU_BLK_UI(2) EMU_BLK_UI(4) EMU_BLK_UI(8) EMU_BLK_UI(16)

// ---- vload / vstore ----
#define EMU_VLD(AS, T, N) EMU_OVLD T##N vload##N(size_t off, const AS T* p) { T##N r; const AS T* q = p + off * (N); \
    EMU_UNROLL for (int i = 0; i < (N); ++i) r[i] = q[i]; return r; }
#define EMU_VST(AS, T, N) EMU_OVLD void vstore##N(T##N v, size_t off, AS T* p) { AS T* q = p + off * (N); \
    EMU_UNROLL for (int i = 0; i < (N); ++i) q[i] = v[i]; }
#define EMU_VLS(T, N) EMU_VLD(global, T, N) EMU_VLD(local, T, N) EMU_VLD(constant, T, N) EMU_VLD(private, T, N) EMU_VLD(generic, T, N) \
    EMU_VST(global, T, N) EMU_VST(local, T, N) EMU_VST(private, T, N) EMU_VST(generic, T, N)
#define EMU_VLS_T(T) EMU_VLS(T, 2) EMU_VLS(T, 3) EMU_VLS(T, 4) EMU_VLS(T, 8) EMU_VLS(T, 16)
EMU_VLS_T(float) EMU_VLS_T(int) EMU_VLS_T(uint) EMU_VLS_T(ushort) EMU_VLS_T(short) EMU_VLS_T(uchar) EMU_VLS_T(char)
EMU_VLS_T(long) EMU_VLS_T(ulong)

// ---- Intel 2D block IO. A block is rows x (16 * C) elements read transposed: element (row r, column 16 * h + l)
//      of lane l lands in d[R * h + r] (R rows per column chunk). width / pitch in bytes, coordinates in elements;
//      elements outside [0, width) x [0, height) read 0 and are not written. Prefetches are hints: no-ops. ----
#define EMU_2D_RD(NAME, R, C, T, ESZ) \
    void intel_sub_group_2d_block_read_##NAME(const global void* base, int width, int height, int pitch, int2 coord, T* dst) { \
        const int l = (int)emu_sub_group_local_id(); \
        const global char* b = (const global char*)base; \
        for (int h = 0; h < (C); ++h) { \
            for (int r = 0; r < (R); ++r) { \
                const int c = 16 * h + l; \
                T v = (T)0; \
                if (coord.y + r >= 0 && coord.y + r < height && coord.x + c >= 0 && \
                    (long)(coord.x + c) * (ESZ) + (ESZ) <= (long)width) \
                    v = *(const global T*)(b + (long)(coord.y + r) * pitch + (long)(coord.x + c) * (ESZ)); \
                dst[(R) * h + r] = v; \
            } \
        } \
    } \
    void intel_sub_group_2d_block_prefetch_##NAME(const global void* b, int w, int h, int p, int2 c) { \
        (void)b; (void)w; (void)h; (void)p; (void)c; }
#define EMU_2D_WR(NAME, R, C, T, ESZ) \
    void intel_sub_group_2d_block_write_##NAME(global void* base, int width, int height, int pitch, int2 coord, const T* src) { \
        const int l = (int)emu_sub_group_local_id(); \
        global char* b = (global char*)base; \
        for (int h = 0; h < (C); ++h) { \
            for (int r = 0; r < (R); ++r) { \
                const int c = 16 * h + l; \
                if (coord.y + r >= 0 && coord.y + r < height && coord.x + c >= 0 && \
                    (long)(coord.x + c) * (ESZ) + (ESZ) <= (long)width) \
                    *(global T*)(b + (long)(coord.y + r) * pitch + (long)(coord.x + c) * (ESZ)) = src[(R) * h + r]; \
            } \
        } \
    }
EMU_2D_RD(16b_32r16x2c, 32, 2, ushort, 2) EMU_2D_RD(16b_16r16x1c, 16, 1, ushort, 2) EMU_2D_RD(16b_8r16x2c, 8, 2, ushort, 2)
EMU_2D_RD(16b_16r16x2c, 16, 2, ushort, 2) EMU_2D_RD(16b_4r16x2c, 4, 2, ushort, 2)
EMU_2D_RD(16b_8r16x1c, 8, 1, ushort, 2) EMU_2D_RD(16b_2r16x1c, 2, 1, ushort, 2)
EMU_2D_RD(32b_16r16x1c, 16, 1, uint, 4) EMU_2D_RD(32b_8r16x1c, 8, 1, uint, 4) EMU_2D_RD(32b_4r16x1c, 4, 1, uint, 4)
EMU_2D_WR(16b_8r16x1c, 8, 1, ushort, 2) EMU_2D_WR(32b_8r16x1c, 8, 1, uint, 4)

// ---- IGC flat 2D block reads: address as an integer, width / height / pitch as max - 1, coordinates in elements,
//      out-of-bounds elements 0. Same transposed register layout as the 2D block reads: 32r16x2c -> 64 ushorts,
//      element 32 * h + i is row i of column chunk h; 8r16x1c -> 8 uints, element i is row i. ----
typedef ushort emu_ushort32 __attribute__((ext_vector_type(32)));
emu_ushort32 __builtin_IB_subgroup_block_read_flat_u16_m32k16v1(long base, int width_m1, int height_m1, int pitch_m1, int2 coord) {
    const global char* b = (const global char*)(intptr_t)(base);
    emu_ushort32 r;
    const long x = (long)coord.x + emu_sub_group_local_id();
    for (int i = 0; i < 32; ++i) {
        const long y = (long)coord.y + i;
        r[i] = (y >= 0 && y <= height_m1 && x >= 0 && 2 * x + 1 <= width_m1)
            ? *(const global ushort*)(b + y * ((long)pitch_m1 + 1) + 2 * x) : (ushort)0;
    }
    return r;
}
typedef ushort emu_ushort64 __attribute__((ext_vector_type(64)));
emu_ushort64 __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(long base, int width_m1, int height_m1, int pitch_m1, int2 coord) {
    const global char* b = (const global char*)(intptr_t)(base);
    emu_ushort64 r;
    const int l = (int)emu_sub_group_local_id();
    for (int h = 0; h < 2; ++h) {
        for (int i = 0; i < 32; ++i) {
            const int c = 16 * h + l;
            r[32 * h + i] = (coord.y + i >= 0 && coord.y + i <= height_m1 && coord.x + c >= 0 &&
                             (long)(coord.x + c) * 2 + 2 <= (long)(width_m1 + 1))
                ? *(const global ushort*)(b + (long)(coord.y + i) * (long)(pitch_m1 + 1) + (long)(coord.x + c) * 2) : (ushort)0;
        }
    }
    return r;
}
uint8 __builtin_IB_subgroup_block_read_flat_u32_m8k16v1(long base, int width_m1, int height_m1, int pitch_m1, int2 coord) {
    const global char* b = (const global char*)(intptr_t)(base);
    uint8 r;
    const int l = (int)emu_sub_group_local_id();
    for (int i = 0; i < 8; ++i) {
        r[i] = (coord.y + i >= 0 && coord.y + i <= height_m1 && coord.x + l >= 0 &&
                (long)(coord.x + l) * 4 + 4 <= (long)(width_m1 + 1))
            ? *(const global uint*)(b + (long)(coord.y + i) * (long)(pitch_m1 + 1) + (long)(coord.x + l) * 4) : 0u;
    }
    return r;
}
)CL";

// ---------------------------------------------------------------------------------------------------------
// Fiber scheduler
// ---------------------------------------------------------------------------------------------------------
namespace {

constexpr int kLanes = 16;            // every kernel here is intel_reqd_sub_group_size(16)
constexpr size_t kFiberStack = 1u << 18;
constexpr int kOpMeet = 1;            // harness-only collective tags
constexpr int kOpDpas = 2;
constexpr int kMaxVec = 128;          // widest vector a shuffle carries (ulong16)

struct Ent { void* slot; const void* a; const void* b; void* c; int nbytes; };
struct SgState { int pend_idx; int pend_count; int pend_tag; int pend_arg; Ent ent[kLanes]; };
struct Fiber {
    ucontext_t ctx;
    void* stack = nullptr;
    bool runnable = false;            // false while parked at a collective or a barrier
    bool done = true;
    bool at_barrier = false;
    long long calls = 0;
};
struct Launch {
    size_t g[3] = {1, 1, 1}, l[3] = {1, 1, 1};
    size_t wg[3] = {0, 0, 0};
    size_t nthreads = 0, bar_count = 0;
    size_t next_wg = 0, rr = 0;      // scheduler cursors live in memory: swapcontext returns twice
    std::vector<SgState> sg;
    const char* name = "";
};

std::vector<Fiber> g_fibers;
Fiber* g_cur = nullptr;
Launch* g_launch = nullptr;
ucontext_t g_sched;
const std::function<void()>* g_call = nullptr;
bool g_abort = false;
std::string g_error;
sigjmp_buf g_fault_jmp;              // a kernel that faults is reported, not fatal
bool g_fault_armed = false;

volatile sig_atomic_t g_fault_sig = 0;
volatile uintptr_t g_fault_addr = 0;

static void on_fault(int sig, siginfo_t* info, void*) {
    if (!g_fault_armed) {           // outside a launch: keep the default behaviour
        struct sigaction dfl;
        memset(&dfl, 0, sizeof(dfl));
        dfl.sa_handler = SIG_DFL;
        sigaction(sig, &dfl, nullptr);
        raise(sig);
    }
    g_fault_sig = sig;              // async-signal-safe only; launch() formats the message
    g_fault_addr = info ? (uintptr_t)info->si_addr : 0;
    g_abort = true;
    siglongjmp(g_fault_jmp, 1);
}
static void install_fault_handler() {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = on_fault;
    sa.sa_flags = SA_SIGINFO | SA_NODEFER;
    sigaction(SIGSEGV, &sa, nullptr);
    sigaction(SIGBUS, &sa, nullptr);
    sigaction(SIGFPE, &sa, nullptr);
}

static void park() {
    g_cur->runnable = false;
    swapcontext(&g_cur->ctx, &g_sched);
}

// A fault inside a fiber cannot unwind through the scheduler: record it, stop the work-group, let launch() throw.
[[noreturn]] static void fault(const std::string& msg) {
    if (g_error.empty()) {
        const size_t lid = (size_t)(g_cur - g_fibers.data());
        g_error = std::string(g_launch->name) + ": work-group (" + std::to_string(g_launch->wg[0]) + "," +
                  std::to_string(g_launch->wg[1]) + "), local id " + std::to_string(lid) + ": " + msg;
    }
    g_abort = true;
    swapcontext(&g_cur->ctx, &g_sched);
    std::abort();
}

static void fiber_main() {
    Fiber* f = g_cur;
    (*g_call)();
    f->done = true;
    f->runnable = false;              // returns into g_sched through uc_link
}

static size_t lid_now() { return (size_t)(g_cur - g_fibers.data()); }

// Arrival at a sub-group collective: true for the last lane in, which then runs the op and releases the others.
static bool arrive(int tag, int arg, bool uniform_arg) {
    Fiber& me = *g_cur;
    const size_t lid = lid_now();
    SgState& s = g_launch->sg[lid / kLanes];
    const int lane = (int)(lid % kLanes);
    const int idx = (int)me.calls++;
    if (s.pend_count == 0) {
        s.pend_idx = idx; s.pend_tag = tag; s.pend_arg = arg;
    } else if (idx != s.pend_idx || tag != s.pend_tag || (uniform_arg && arg != s.pend_arg)) {
        fault("lanes of one sub-group reached different collectives (lane " + std::to_string(lane) + ": tag " +
              std::to_string(tag) + " #" + std::to_string(idx) + ", pending tag " + std::to_string(s.pend_tag) + " #" +
              std::to_string(s.pend_idx) + ")");
    }
    return ++s.pend_count == kLanes;
}
static void release() {
    const size_t lid = lid_now();
    const int lane = (int)(lid % kLanes);
    g_launch->sg[lid / kLanes].pend_count = 0;
    for (int l = 0; l < kLanes; ++l)
        if (l != lane) g_fibers[lid - lane + l].runnable = true;
}

// One DPAS for all 16 lanes: every operand is in place by then.
static void run_dpas(SgState& s) {
    const int kind = s.pend_arg;
    const Ent* e = s.ent;
    const int16_t* a[kLanes];
    const int32_t* b[kLanes];
    for (int l = 0; l < kLanes; ++l) {
        a[l] = (const int16_t*)e[l].a;
        b[l] = (const int32_t*)e[l].b;
    }
    const auto bf = [](int32_t w, int hi) {                // two BF16 per int32: the other half must not leak
        const uint32_t u = hi ? ((uint32_t)w & 0xFFFF0000u) : ((uint32_t)w << 16);
        float f;
        memcpy(&f, &u, 4);
        return f;
    };
    const auto bfh = [](int16_t h) {
        const uint32_t u = (uint32_t)(uint16_t)h << 16;
        float f;
        memcpy(&f, &u, 4);
        return f;
    };
    for (int lc = 0; lc < kLanes; ++lc) {
        if (kind == 1) {                                   // int8 x int8, K = 32, 8 int32 accumulators
            int32_t* c = (int32_t*)e[lc].c;
            for (int r = 0; r < 8; ++r) {
                int32_t acc = c[r];
                for (int k = 0; k < 32; ++k) {
                    const uint16_t av = (uint16_t)a[k >> 1][r];
                    const int xb = (k & 1) ? (int8_t)(av >> 8) : (int8_t)av;
                    acc += xb * (int8_t)(b[lc][k >> 2] >> (8 * (k & 3)));
                }
                c[r] = acc;
            }
        } else if (kind == 3 || kind == 5) {               // bf16 x bf16, K = 16, 8 or 4 fp32 accumulators
            float* c = (float*)e[lc].c;
            const int rows = kind == 3 ? 8 : 4;
            for (int r = 0; r < rows; ++r) {
                float acc = c[r];
                for (int k = 0; k < 16; ++k) acc = fmaf(bfh(a[k][r]), bf(b[lc][k >> 1], k & 1), acc);
                c[r] = acc;
            }
        } else if (kind == 4) {                            // bf16 x bf16, K = 16, scalar A
            float* c = (float*)e[lc].c;
            float acc = *c;
            for (int k = 0; k < 16; ++k) acc = fmaf(bfh(a[k][0]), bf(b[lc][k >> 1], k & 1), acc);
            *c = acc;
        } else {
            fault("DPAS kind " + std::to_string(kind) + " is not modelled by the emulator");
        }
    }
}

static int64_t load_int(const void* p, int nbytes, bool unsig) {
    switch (nbytes) {
        case 1: return unsig ? (int64_t) * (const uint8_t*)p : (int64_t) * (const int8_t*)p;
        case 2: return unsig ? (int64_t) * (const uint16_t*)p : (int64_t) * (const int16_t*)p;
        case 4: return unsig ? (int64_t) * (const uint32_t*)p : (int64_t) * (const int32_t*)p;
        default: return unsig ? (int64_t) * (const uint64_t*)p : *(const int64_t*)p;
    }
}
static void store_int(void* p, int nbytes, int64_t v) {
    switch (nbytes) {
        case 1: *(uint8_t*)p = (uint8_t)v; break;
        case 2: *(uint16_t*)p = (uint16_t)v; break;
        case 4: *(uint32_t*)p = (uint32_t)v; break;
        default: *(uint64_t*)p = (uint64_t)v; break;
    }
}

static void run_collective(SgState& s) {
    const int tag = s.pend_tag, tid = tag >> 8, op = tag & 0xFF;
    Ent* e = s.ent;
    if (op == kOpMeet) return;                             // sub_group_barrier
    if (op >= 20 && op <= 22) {                            // data exchange: nbytes of the source lane
        if (e[0].nbytes > kMaxVec) fault("vector too wide for the emulator");
        const size_t n = (size_t)e[0].nbytes;
        alignas(16) unsigned char src[kLanes][kMaxVec];    // stage every lane: sources and targets alias otherwise
        for (int l = 0; l < kLanes; ++l) memcpy(src[l], e[l].slot, n);
        for (int l = 0; l < kLanes; ++l) {
            const int from = (op == 20) ? (l ^ s.pend_arg) : s.pend_arg;
            if (from < 0 || from >= kLanes) fault("shuffle / broadcast source lane out of range");
            memcpy(e[l].slot, src[from], n);
        }
        return;
    }
    const int nbytes = e[0].nbytes;
    if (tid == 8) {                                        // float
        float v[kLanes], r[kLanes];
        for (int l = 0; l < kLanes; ++l) memcpy(&v[l], e[l].slot, 4);
        switch (op) {
            case 10: { float t = 0.0f; for (int l = 0; l < kLanes; ++l) { t += v[l]; r[l] = t; } break; }
            case 11: { float t = v[0]; for (int l = 1; l < kLanes; ++l) t = fmaxf(t, v[l]); for (int l = 0; l < kLanes; ++l) r[l] = t; break; }
            default: { float t = v[0]; for (int l = 1; l < kLanes; ++l) t = fminf(t, v[l]); for (int l = 0; l < kLanes; ++l) r[l] = t; break; }
        }
        for (int l = 0; l < kLanes; ++l) memcpy(e[l].slot, &r[l], 4);
        return;
    }
    const bool unsig = !(tid == 0 || tid == 2 || tid == 4 || tid == 6);
    int64_t v[kLanes];
    for (int l = 0; l < kLanes; ++l) v[l] = load_int(e[l].slot, nbytes, unsig);
    for (int l = 0; l < kLanes; ++l) {
        int64_t r = v[0];
        if (op == 10 || op == 13) {
            for (int i = 0; i <= (op == 13 ? l : kLanes - 1); ++i) r = (i == 0) ? v[0] : r + v[i];
        } else if (op == 11) {
            for (int i = 1; i < kLanes; ++i) r = std::max(r, v[i]);
        } else {
            for (int i = 1; i < kLanes; ++i) r = std::min(r, v[i]);
        }
        store_int(e[l].slot, nbytes, r);
    }
}

static void ensure_pool(size_t n) {
    while (g_fibers.size() < n) {
        Fiber f;
        f.stack = mmap(nullptr, kFiberStack, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_STACK, -1, 0);
        if (f.stack == MAP_FAILED) throw std::runtime_error("mmap failed for a fiber stack");
        g_fibers.push_back(f);         // done = true until a launch arms the fiber
    }
}

// Shared memory is uninitialized at work-group start on the GPU. A kernel-scope `local` array is a module-level
// object of the kernel image, so before every work-group the image's zero-filled tail is filled with garbage: a
// kernel that reads a slot it never wrote (or keeps one from the previous work-group) cannot pass by accident.
void* g_image = nullptr;
std::vector<std::pair<uintptr_t, uintptr_t>> g_bss;

static int on_phdr(struct dl_phdr_info* info, size_t, void* base) {
    if (info->dlpi_addr != (uintptr_t)base) return 0;
    for (int i = 0; i < info->dlpi_phnum; ++i) {
        const ElfW(Phdr)& p = info->dlpi_phdr[i];
        if (p.p_type == PT_LOAD && (p.p_flags & PF_W) && p.p_memsz > p.p_filesz)
            g_bss.emplace_back(info->dlpi_addr + p.p_vaddr + p.p_filesz, info->dlpi_addr + p.p_vaddr + p.p_memsz);
    }
    return 1;
}
static void find_bss() {
    link_map* lm = nullptr;
    if (dlinfo(g_image, RTLD_DI_LINKMAP, &lm) != 0 || !lm) return;
    dl_iterate_phdr(on_phdr, (void*)lm->l_addr);
}
static void poison_slm() {
    for (const auto& r : g_bss) memset((void*)r.first, 0xA5, r.second - r.first);
}

// Device memory: 64-byte aligned body between two canaries.
struct DevBuf { unsigned char* base; unsigned char* p; size_t n; };
constexpr size_t kGuard = 256;
std::vector<DevBuf> g_bufs;

}  // namespace

template <class T>
static T* dbuf(size_t count, int fill = 0) {
    DevBuf b;
    b.n = count * sizeof(T);
    const size_t body = (b.n + 63) & ~size_t(63);
    b.base = (unsigned char*)aligned_alloc(64, body + 2 * kGuard);
    if (!b.base) throw std::bad_alloc();
    memset(b.base, 0xC5, body + 2 * kGuard);
    b.p = b.base + kGuard;
    memset(b.p, fill, b.n);
    g_bufs.push_back(b);
    return reinterpret_cast<T*>(b.p);
}
static void check_guards(const char* what) {
    for (const DevBuf& b : g_bufs) {
        const size_t body = (b.n + 63) & ~size_t(63);
        for (size_t i = 0; i < kGuard; ++i)
            if (b.base[i] != 0xC5 || b.p[body + i] != 0xC5)
                throw std::runtime_error(std::string(what) + ": a kernel wrote past a device buffer");
    }
}
static void free_bufs() {
    for (const DevBuf& b : g_bufs) free(b.base);
    g_bufs.clear();
}

// ---- C ABI the kernels call ----
extern "C" {

long emu_local_id(int d) {
    size_t rem = lid_now();
    for (int k = 0; k < d; ++k) rem /= g_launch->l[k];
    return (long)(rem % g_launch->l[d]);
}
long emu_local_size(int d) { return (long)g_launch->l[d]; }
long emu_group_id(int d) { return (long)g_launch->wg[d]; }
long emu_global_id(int d) { return emu_group_id(d) * emu_local_size(d) + emu_local_id(d); }
long emu_global_size(int d) { return (long)(g_launch->g[d] * g_launch->l[d]); }
long emu_global_offset(int) { return 0; }
long emu_num_groups(int d) { return (long)g_launch->g[d]; }
long emu_enqueued_local_size(int d) { return (long)g_launch->l[d]; }
uint emu_work_dim(void) { return 1; }
uint emu_sub_group_id(void) { return (uint)(lid_now() / kLanes); }
uint emu_sub_group_local_id(void) { return (uint)(lid_now() % kLanes); }
uint emu_num_sub_groups(void) { return (uint)(g_launch->l[0] / kLanes); }
long emu_global_linear_id(void) {
    const Launch& L = *g_launch;
    return (long)(((L.wg[2] * L.g[1] + L.wg[1]) * L.g[0] + L.wg[0]) * L.nthreads + lid_now());
}
long emu_local_linear_id(void) { return (long)lid_now(); }
float emu_expf(float x) { return expf(x); }
int emu_atomic_add(void* p, int nbytes, int add) {      // one fiber runs at a time: already atomic
    int64_t old = load_int(p, nbytes, false);
    store_int(p, nbytes, old + add);
    return (int)old;
}

int emu_dpas(int kind, const void* a, const void* b, void* c) {
    SgState& s = g_launch->sg[lid_now() / kLanes];
    s.ent[lid_now() % kLanes] = Ent{nullptr, a, b, c, 0};
    if (!arrive(kOpDpas, kind, true)) park();
    else { run_dpas(s); release(); }
    return 0;
}

void emu_barrier(void) {
    Launch& L = *g_launch;
    ++L.bar_count;
    size_t live = 0;
    for (const Fiber& f : g_fibers) live += (f.done ? 0u : 1u);
    if (L.bar_count < live) {
        g_cur->at_barrier = true;
        park();
        return;
    }
    L.bar_count = 0;
    for (Fiber& f : g_fibers)
        if (f.at_barrier) { f.at_barrier = false; f.runnable = true; }
}

int emu_collective(int tag, void* slot, int nbytes, int arg) {
    SgState& s = g_launch->sg[lid_now() / kLanes];
    s.ent[lid_now() % kLanes] = Ent{slot, nullptr, nullptr, nullptr, nbytes};
    if (!arrive(tag, arg, tag >= 20 && tag <= 22)) park();
    else { run_collective(s); release(); }
    return 0;
}

}  // extern "C"

namespace {

// Runs fn(args...) as a kernel over the ND-range: every work-group in sequence, its work items as fibers.
template <class Fn, class... A>
static void launch(const char* name, Fn fn, std::initializer_list<size_t> grid, std::initializer_list<size_t> local, A... args) {
    if (grid.size() > 3 || local.size() > 3) throw std::invalid_argument("launch: ND-range of more than 3 dimensions");
    Launch L;
    L.name = name;
    size_t i = 0;
    for (size_t v : grid) L.g[i++] = v;
    i = 0;
    for (size_t v : local) L.l[i++] = v;
    L.nthreads = L.l[0] * L.l[1] * L.l[2];
    const size_t nwgs = L.g[0] * L.g[1] * L.g[2];
    if (L.nthreads == 0 || L.nthreads % kLanes) throw std::invalid_argument(std::string(name) + ": local size must be a multiple of 16");
    if (nwgs == 0) return;
    ensure_pool(L.nthreads);
    L.sg.assign(L.nthreads / kLanes, SgState{});
    for (Fiber& f : g_fibers) {        // a faulted launch abandons its fibers: start every launch from a clean pool
        f.done = true;
        f.runnable = false;
        f.at_barrier = false;
    }
    const std::function<void()> call = [&] { fn(args...); };
    g_call = &call;
    g_launch = &L;
    std::string deadlock;
    // The fibers run on their own stacks; a fault in one longjmps back here and the launch fails with its address.
    if (sigsetjmp(g_fault_jmp, 1) != 0) {
        g_cur = nullptr;
        g_call = nullptr;
        g_launch = nullptr;
        g_fault_armed = false;
        g_abort = false;
        char msg[256];
        snprintf(msg, sizeof(msg), "%s: work-group (%zu,%zu): fault (%s) at address 0x%llx", name, L.wg[0], L.wg[1],
                 g_fault_sig == SIGSEGV ? "SIGSEGV" : g_fault_sig == SIGBUS ? "SIGBUS" : g_fault_sig == SIGFPE ? "SIGFPE" : "signal",
                 (unsigned long long)g_fault_addr);
        throw std::runtime_error(msg);
    }
    g_fault_armed = true;
    for (; L.next_wg < nwgs && !g_abort; ++L.next_wg) {
        const size_t w = L.next_wg;
        L.wg[0] = w % L.g[0];
        L.wg[1] = (w / L.g[0]) % L.g[1];
        L.wg[2] = w / (L.g[0] * L.g[1]);
        poison_slm();
        for (SgState& s : L.sg) { s.pend_idx = 0; s.pend_count = 0; }
        L.bar_count = 0;
        L.rr = 0;
        for (size_t t = 0; t < L.nthreads; ++t) {
            Fiber& f = g_fibers[t];
            f.runnable = true; f.done = false; f.at_barrier = false; f.calls = 0;
            getcontext(&f.ctx);
            f.ctx.uc_stack.ss_sp = f.stack;
            f.ctx.uc_stack.ss_size = kFiberStack;
            f.ctx.uc_link = &g_sched;
            makecontext(&f.ctx, fiber_main, 0);
        }
        for (;;) {
            // Round robin over the work items; nobody runnable in a full pass = deadlock.
            size_t t = L.nthreads;
            for (size_t n = 0; n < L.nthreads; ++n) {
                const size_t c = (L.rr + n) % L.nthreads;
                if (!g_fibers[c].done && g_fibers[c].runnable) { t = c; break; }
            }
            if (t == L.nthreads) break;
            L.rr = (t + 1) % L.nthreads;
            g_cur = &g_fibers[t];
            swapcontext(&g_sched, &g_fibers[t].ctx);
            g_cur = nullptr;
            if (g_abort) break;
        }
        size_t stuck = 0, at_bar = 0;
        for (size_t t = 0; t < L.nthreads; ++t) {
            if (!g_fibers[t].done) ++stuck;
            if (g_fibers[t].at_barrier) ++at_bar;
        }
        if (stuck && !g_abort && getenv("XE_TRACK2_EMU_DEBUG")) {
            for (size_t q = 0; q < L.sg.size(); ++q) {
                const SgState& sg = L.sg[q];
                printf("    sg %zu: pend_count %d idx %d tag %d arg %d | calls:", q, sg.pend_count, sg.pend_idx, sg.pend_tag, sg.pend_arg);
                for (int l = 0; l < kLanes; ++l)
                    printf(" %lld%s%s", g_fibers[q * kLanes + l].calls, g_fibers[q * kLanes + l].done ? "d" : "",
                           g_fibers[q * kLanes + l].runnable ? "r" : "p");
                printf("\n");
            }
        }
        if (stuck && !g_abort) {
            deadlock = std::string(name) + ": work-group (" + std::to_string(L.wg[0]) + "," + std::to_string(L.wg[1]) +
                       "): deadlock, " + std::to_string(stuck) + " of " + std::to_string(L.nthreads) +
                       " work items blocked (" + std::to_string(at_bar) + " at a barrier, the rest in sub-group collectives)";
            break;
        }
    }
    g_call = nullptr;
    g_launch = nullptr;
    g_fault_armed = false;
    if (g_abort) {
        const std::string msg = g_error;
        g_error.clear();
        g_abort = false;
        throw std::runtime_error(msg);
    }
    if (!deadlock.empty()) throw std::runtime_error(deadlock);
    check_guards(name);
}

// ---------------------------------------------------------------------------------------------------------
// Build: clang -x cl the kernel sources against the shim, link one shared object, dlopen it.
// ---------------------------------------------------------------------------------------------------------
constexpr const char* kClFlags =
    "-x cl -cl-std=CL3.0 -target x86_64-pc-linux-gnu -Xclang -ffake-address-space-map -fPIC -fgnu89-inline "
    "-ffp-contract=off -O1 -w";

std::string capture(const std::string& cmd, int* rc) {
    FILE* p = popen((cmd + " 2>&1").c_str(), "r");
    if (!p) throw std::runtime_error("popen failed");
    std::string out;
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), p)) > 0) out.append(buf, n);
    *rc = pclose(p);
    return out;
}
std::string slurp(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot read " + path);
    std::string out;
    char buf[1 << 16];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) out.append(buf, n);
    fclose(f);
    return out;
}
void spill(const std::string& path, const std::string& text) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    fwrite(text.data(), 1, text.size(), f);
    fclose(f);
}
bool exists(const std::string& path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}
std::string file_stamp(const std::string& path) {
    struct stat st;
    if (stat(path.c_str(), &st) != 0) throw std::runtime_error("missing kernel source " + path + " (pass the repo root)");
    return path + ":" + std::to_string((long long)st.st_size) + ":" + std::to_string((long long)st.st_mtime) + "\n";
}
uint64_t fnv1a(const char* s) {
    uint64_t h = 1469598103934665603ull;
    for (; *s; ++s) { h ^= (unsigned char)*s; h *= 1099511628211ull; }
    return h;
}
std::string run(const std::string& cmd, const std::string& what) {
    int rc = 0;
    const std::string out = capture(cmd, &rc);
    if (rc != 0) throw std::runtime_error(std::string(what) + " failed:\n" + out);
    return out;
}
// The text from `first` up to and including the function that starts at `last` (helper functions of a kernel file).
std::string extract_span(const std::string& src, const char* first, const char* last) {
    const size_t a = src.find(first);
    const size_t b = src.find(last, a);
    const size_t e = src.find("\n}\n", b);
    if (a == std::string::npos || b == std::string::npos || e == std::string::npos)
        throw std::runtime_error(std::string("cannot find ") + first + " .. " + last + " in kernels/qwen4_ops.cl");
    return src.substr(a, e + 3 - a);
}
// One kernel with the attribute line in front of it.
std::string extract_kernel(const std::string& src, const char* kname) {
    const size_t k = src.find(std::string("kernel void ") + kname + "(");
    if (k == std::string::npos) throw std::runtime_error(std::string("cannot find kernel ") + kname);
    const size_t nl = src.rfind("\n\n", k);
    const size_t e = src.find("\n}\n", k);
    if (e == std::string::npos) throw std::runtime_error(std::string("cannot find the end of kernel ") + kname);
    return src.substr(nl == std::string::npos ? 0 : nl + 1, e + 3 - (nl == std::string::npos ? 0 : nl + 1));
}

void* build_and_load(const std::string& root) {
    const char* env = getenv("XE_TRACK2_EMU_CACHE");
    const std::string cache = (env && *env) ? env : "/tmp/xe-serve-track2-emu-" + std::to_string(getuid());
    if (mkdir(cache.c_str(), 0755) != 0 && errno != EEXIST) throw std::runtime_error("cannot create " + cache);
    const std::string moe = root + "/kernels/qwen4_moe_kernels.cl";
    const std::string tiers = root + "/kernels/qwen4_i8_tiers.cl";
    const std::string ops = root + "/kernels/qwen4_ops.cl";
    const std::string io = root + "/kernels/dg2_block_io.h";
    const std::string dpas = root + "/kernels/dg2_dpas.h";
    int rc = 0;
    const std::string clang_ver = capture("clang --version", &rc);
    const std::string stamp = "v1\n" + std::string(kClFlags) + "\n" + clang_ver +
                              std::to_string(fnv1a(kPrelude)) + " " + std::to_string(fnv1a(kPostlude)) + "\n" +
                              file_stamp(moe) + file_stamp(tiers) + file_stamp(ops) + file_stamp(io) + file_stamp(dpas);
    const std::string so = cache + "/kernels.so";
    if (!exists(so) || !exists(cache + "/stamp") || slurp(cache + "/stamp") != stamp) {
        // The generated translation units live outside kernels/. Keep their
        // quoted includes adjacent to them, including when root contains spaces.
        spill(cache + "/dg2_block_io.h", slurp(io));
        spill(cache + "/dg2_dpas.h", slurp(dpas));
        const std::string ops_src = slurp(ops);
        spill(cache + "/tu_shim.cl", std::string(kPrelude) + kPostlude);
        spill(cache + "/tu_moe.cl", std::string(kPrelude) + slurp(moe));
        spill(cache + "/tu_tiers.cl", std::string(kPrelude) + slurp(tiers));
        spill(cache + "/tu_ops.cl", std::string(kPrelude) + extract_span(ops_src, "inline float bf16_to_f32", "inline ushort f32_to_bf16") +
                                     extract_kernel(ops_src, "qwen4_moe_reduce_add_shared_inv_bf16"));
        std::string objs;
        for (const char* tu : {"shim", "moe", "tiers", "ops"}) {
            run(std::string("clang ") + kClFlags + " -c " + cache + "/tu_" + tu + ".cl -o " + cache + "/tu_" + tu + ".o",
                std::string("clang -x cl (") + tu + ")");
            objs += std::string(" ") + cache + "/tu_" + tu + ".o";
        }
        run("clang -shared -o " + so + objs + " -lm", "linking the kernel object");
        spill(cache + "/stamp", stamp);
    }
    void* h = dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) throw std::runtime_error(std::string("dlopen: ") + dlerror() + "\n(the test binary must be linked with -rdynamic)");
    g_image = h;
    find_bss();
    return h;
}

template <class T>
static T ksym(void* h, const char* name) {
    void* p = dlsym(h, name);
    if (!p) throw std::runtime_error(std::string("kernel not found in the compiled image: ") + name);
    return reinterpret_cast<T>(p);
}
template <class T> static T* nptr() { return nullptr; }

using FnTile128 = void (*)(const char*, const float*, const uint32_t*, const uint16_t*, const float*, const float*, const int32_t*, const int32_t*, const int32_t*, uint16_t*, int32_t, int32_t, int32_t, int32_t);
using FnSilu = void (*)(const uint16_t*, const char*, const int32_t*, char*, float*, int32_t);
using FnFused = void (*)(const char*, const float*, const uint32_t*, const uint16_t*, const float*, const float*, const char*, const int32_t*, const int32_t*, char*, float*, int32_t, int32_t, int32_t);
using FnGather = void (*)(const char*, const float*, const int32_t*, char*, float*, int32_t, int32_t);
using FnReduce = void (*)(const uint16_t*, const int32_t*, const float*, const uint16_t*, const float*, uint16_t*, int32_t, int32_t);
using FnReduceW = void (*)(const uint16_t*, const int32_t*, const float*, const uint16_t*, const float*, uint16_t*, int32_t, int32_t, int32_t);
using FnM4 = void (*)(const uint16_t*, const uint32_t*, const float*, uint16_t*, int32_t, int32_t, int32_t);
using FnHistogram = void (*)(const int32_t*, int32_t*, int32_t, int32_t);
using FnScatter = void (*)(const int32_t*, const int32_t*, int32_t*, int32_t*, int32_t*, int32_t*,
                           int32_t, int32_t, int32_t);
using FnHcDown16 = void (*)(const uint16_t*, const uint32_t*, const float*, const float*, uint16_t*, float*, int32_t, int32_t, int32_t, int32_t);
using FnHcUp16 = void (*)(const uint16_t*, const uint32_t*, const float*, const uint16_t*, uint16_t*, int32_t, int32_t, int32_t);
using FnHcNorm = void (*)(const uint16_t*, char*, float*, int32_t);
using FnHcDown8 = void (*)(const char*, const float*, const uint32_t*, const float*, const float*, uint16_t*, float*, int32_t, int32_t, int32_t, int32_t);
using FnHcUp8 = void (*)(const char*, const float*, const uint32_t*, const float*, const uint16_t*, uint16_t*, int32_t, int32_t, int32_t);

struct Kernels {
    FnTile128 tile128;
    FnSilu silu;
    FnFused fused[4];                // I = 128 / 256 / 384 / 512
    FnGather gather, gather_tok;
    FnReduce reduce_old;
    FnReduceW reduce_w;
    FnM4 split, unsplit;
    FnHistogram hist;
    FnScatter scatter;
    FnHcDown16 hc_down16, hc_down16_s16;
    FnHcUp16 hc_up16, hc_up16_v2;
    FnHcNorm hc_norm_q8;
    FnHcDown8 hc_down8;
    FnHcUp8 hc_up8;
};

Kernels load_kernels(void* h) {
    Kernels k{};
    k.tile128 = ksym<FnTile128>(h, "qwen4_moe_w4a8_dpas_tile128_bf16");
    k.silu = ksym<FnSilu>(h, "qwen4_moe_silu_actq8_had128");
    k.fused[0] = ksym<FnFused>(h, "qwen4_moe_w4a8_gu_silu_had128_actq8_i128");
    k.fused[1] = ksym<FnFused>(h, "qwen4_moe_w4a8_gu_silu_had128_actq8_i256");
    k.fused[2] = ksym<FnFused>(h, "qwen4_moe_w4a8_gu_silu_had128_actq8_i384");
    k.fused[3] = ksym<FnFused>(h, "qwen4_moe_w4a8_gu_silu_had128_actq8");
    k.gather = ksym<FnGather>(h, "qwen4_moe_gather_i8");
    k.gather_tok = ksym<FnGather>(h, "qwen4_moe_gather_i8_tok");
    k.reduce_old = ksym<FnReduce>(h, "qwen4_moe_reduce_add_shared_inv_bf16");
    k.reduce_w = ksym<FnReduceW>(h, "qwen4_moe_reduce_add_shared_inv_w_bf16");
    k.split = ksym<FnM4>(h, "qwen4_i8_row_decode_m4");
    k.unsplit = ksym<FnM4>(h, "qwen4_i8_row_decode_nosplit_m4");
    k.hist = ksym<FnHistogram>(h, "qwen4_moe_bucket_slm_hist");
    k.scatter = ksym<FnScatter>(h, "qwen4_moe_bucket_slm_scatter");
    k.hc_down16 = ksym<FnHcDown16>(h, "qwen4_hc_down_w8a16_pre");
    k.hc_down16_s16 = ksym<FnHcDown16>(h, "qwen4_hc_down_w8a16_pre_s16");
    k.hc_up16 = ksym<FnHcUp16>(h, "qwen4_hc_up_w8a16_pre");
    k.hc_up16_v2 = ksym<FnHcUp16>(h, "qwen4_hc_up_w8a16_pre_v2");
    k.hc_norm_q8 = ksym<FnHcNorm>(h, "qwen4_hc_norm_actq8_pre");
    k.hc_down8 = ksym<FnHcDown8>(h, "qwen4_hc_down_w8a8_pre");
    k.hc_up8 = ksym<FnHcUp8>(h, "qwen4_hc_up_w8a8_pre");
    return k;
}

// ---------------------------------------------------------------------------------------------------------
// Reference math
// ---------------------------------------------------------------------------------------------------------
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    uint32_t u32() { return (uint32_t)(next() >> 32); }
    int range(int lo, int hi) { return lo + (int)(u32() % (uint32_t)(hi - lo + 1)); }
    float uniform(float lo, float hi) { return lo + (hi - lo) * (float)(next() >> 40) * (1.0f / 16777216.0f); }
    void permute(int32_t* p, int n) {
        for (int i = 0; i < n; ++i) p[i] = i;
        for (int i = n - 1; i > 0; --i) std::swap(p[i], p[range(0, i)]);
    }
};

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
inline float bf_round(float f) { return bf16_to_f32(f32_to_bf16(f)); }
inline float native_exp(float x) { return expf(x); }     // the same host expf the shim calls

// q4_fwht128_sg16 on its register layout: v[16 * j + lane] is register j of lane (lane bits are the low index bits).
void fwht128(float* v) {
    for (int b = 0; b < 7; ++b) {
        for (int p = 0; p < 128; ++p) {
            if (p & (1 << b)) continue;
            const float lo = v[p], hi = v[p | (1 << b)];
            if (b == 6) {
                v[p] = (lo + hi) * 0.088388347648f;
                v[p | (1 << b)] = (lo - hi) * 0.088388347648f;
            } else {
                v[p] = lo + hi;
                v[p | (1 << b)] = lo - hi;
            }
        }
    }
}

// XeBit4 weight of expert e, column c, k: (nibble - 8) * u, u the 4-bit sub-scale of the 16-k group.
// q4_unpack_x4_k32_s8_add hands DPAS the bytes of one uint32 in the order (nib0, nib2, nib4, nib6, nib1, nib3, nib5,
// nib7), and DPAS byte j is k = j, so k reads nibble field 2 * (k % 4) + (k / 4 % 2) of its uint32.
int w_s8(const uint32_t* W, const uint16_t* U, int e, int k, int c, int N, int K) {
    const int field = 2 * (k & 3) + ((k >> 2) & 1);
    const int nib = (int)((W[((size_t)e * (K >> 3) + (k >> 3)) * N + c] >> (4 * field)) & 0xFu);
    const int u = (int)((U[((size_t)e * (K >> 6) + (k >> 6)) * N + c] >> (4 * ((k >> 4) & 3))) & 0xFu) + 1;
    return (nib - 8) * u;
}

// qwen4_moe_w4a8_dpas_tile128_bf16
void ref_tile128(const int8_t* X, const float* Sx, const uint32_t* W, const uint16_t* U, const float* D, const float* Bias,
                 const int32_t* Perm, const int32_t* Tiles, int NTiles, uint16_t* C, int P, int N, int K, int E) {
    for (int t = 0; t < NTiles; ++t) {
        const int e = Tiles[3 * t], start = Tiles[3 * t + 1], len = Tiles[3 * t + 2];
        for (int m = 0; m < len && start + m < P; ++m) {
            const int r = start + m;
            const size_t dst = (size_t)(Perm ? Perm[r] : r) * N;
            for (int c = 0; c < N; ++c) {
                if (e >= E) { C[dst + c] = 0; continue; }
                int32_t acc = 0;
                for (int k = 0; k < K; ++k) acc += (int32_t)X[(size_t)r * K + k] * w_s8(W, U, e, k, c, N, K);
                C[dst + c] = f32_to_bf16(fmaf((float)acc, Sx[r] * D[(size_t)e * N + c], Bias ? Bias[(size_t)e * N + c] : 0.0f));
            }
        }
    }
}

// qwen4_moe_silu_actq8_had128
void ref_silu_actq8(const uint16_t* GU, const int8_t* Signs, const int32_t* Perm, int8_t* out, float* sx, int P, int I) {
    const int nsg = I >> 7;
    std::vector<float> v(I);
    for (int idx = 0; idx < P; ++idx) {
        const size_t row = Perm ? (size_t)Perm[idx] : (size_t)idx;
        float amax = 1e-12f;
        for (int b = 0; b < nsg; ++b) {
            float bm = 0.0f;
            for (int p = 0; p < 128; ++p) {
                const float g = bf16_to_f32(GU[row * (2 * I) + b * 128 + p]);
                const float u = bf16_to_f32(GU[row * (2 * I) + I + b * 128 + p]);
                const float act = (g / (1.0f + native_exp(-g))) * u;
                v[b * 128 + p] = bf_round(act) * (float)Signs[b * 128 + p];
            }
            fwht128(&v[b * 128]);
            for (int p = 0; p < 128; ++p) bm = fmaxf(bm, fabsf(v[b * 128 + p]));
            amax = fmaxf(amax, bm);
        }
        sx[idx] = amax / 127.0f;
        const float inv = 127.0f / amax;
        for (int i = 0; i < I; ++i) out[(size_t)idx * I + i] = (int8_t)(int)rintf(std::min(std::max(v[i] * inv, -127.0f), 127.0f));
    }
}

// qwen4_moe_reduce_add_shared_inv_bf16: ordered FP32 fma chain in k order, then the gated shared expert.
void ref_reduce(const uint16_t* routed, const int32_t* inv, const float* w, const uint16_t* shared, const float* gate,
                uint16_t* out, int M, int H, int top_k) {
    for (int m = 0; m < M; ++m) {
        for (int d = 0; d < H; ++d) {
            float acc = 0.0f;
            for (int k = 0; k < top_k; ++k)
                acc = fmaf(w[(size_t)m * top_k + k], bf16_to_f32(routed[(size_t)inv[(size_t)m * top_k + k] * H + d]), acc);
            out[(size_t)m * H + d] = f32_to_bf16(fmaf(gate[m], bf16_to_f32(shared[(size_t)m * H + d]), acc));
        }
    }
}

// W8 VNNI [n / 16, K / 32, 8, 16] uint32: element (r, c) holds k = 4 * r .. 4 * r + 3 of column n / 16 * 16 + c.
int8_t w_vnni(const uint32_t* W, int k32, int col_block, int c, int k) {
    const uint32_t v = W[((size_t)col_block * k32 + (k >> 5)) * 128 + (((k & 31) >> 2) << 4) + c];
    return (int8_t)(v >> (8 * (k & 3)));
}

struct BucketRef { std::vector<int32_t> off, cnt, tiles; int ntiles; };
BucketRef ref_bucket(const int32_t* ids, int P, int E, int tile) {
    BucketRef r;
    r.cnt.assign(E + 1, 0);
    for (int p = 0; p < P; ++p) ++r.cnt[(ids[p] >= 0 && ids[p] < E) ? ids[p] : E];
    int off = 0;
    for (int e = 0; e <= E; ++e) {
        r.off.push_back(off);
        for (int j = 0; j * tile < r.cnt[e]; ++j) {
            r.tiles.push_back(e);
            r.tiles.push_back(off + j * tile);
            r.tiles.push_back(std::min(tile, r.cnt[e] - j * tile));
        }
        off += r.cnt[e];
    }
    r.ntiles = (int)r.tiles.size() / 3;
    return r;
}

// qwen4_hc_down_w8a16_pre: 4 K-splits summed in FP32 in order, SiLU through native_exp, and the inject gates.
void ref_hc_down16(const uint16_t* X, const uint32_t* W, const float* Wsc, const float* pinj, uint16_t* Y, float* inj,
                   int M, int N, int K, int has_inj) {
    const int k32 = K >> 5;
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < 4 && has_inj; ++r) {
            const float* p = pinj + (size_t)m * 16 + r;
            const float t = ((p[0] + p[4]) + p[8]) + p[12];
            inj[(size_t)m * 4 + r] = 2.0f / (1.0f + native_exp(-(t * 0.25f)));
        }
        for (int n = 0; n < N; ++n) {
            float part[4];
            for (int sk = 0; sk < 4; ++sk) {
                float acc = 0.0f;
                for (int kb = (sk * k32) >> 2; kb < ((sk + 1) * k32) >> 2; ++kb)
                    for (int kk = 0; kk < 32; ++kk) {
                        const int k = (kb << 5) + kk;
                        acc = fmaf(bf16_to_f32(X[(size_t)m * K + k]), (float)w_vnni(W, k32, n >> 4, n & 15, k), acc);
                    }
                part[sk] = acc;
            }
            const float x = (((part[0] + part[1]) + part[2]) + part[3]) * (Wsc[n] * 0.25f);
            Y[(size_t)m * N + n] = f32_to_bf16(x / (1.0f + native_exp(-x)));
        }
    }
}

// qwen4_hc_up_w8a16_pre: 4 streams of (Y_lr . W_up) -> sigmoid gate -> fma with hn, mixed with 1 / 4.
void ref_hc_up16(const uint16_t* Ylr, const uint32_t* W, const float* Wsc, const uint16_t* hn, uint16_t* out, int M, int H, int K) {
    const int k32 = K >> 5, h16 = H >> 4;
    for (int m = 0; m < M; ++m) {
        for (int d = 0; d < H; ++d) {
            float mix = 0.0f;
            for (int s = 0; s < 4; ++s) {
                float acc = 0.0f;
                for (int kb = 0; kb < k32; ++kb)
                    for (int kk = 0; kk < 32; ++kk) {
                        const int k = (kb << 5) + kk;
                        acc = fmaf(bf16_to_f32(Ylr[(size_t)m * K + k]), (float)w_vnni(W, k32, s * h16 + (d >> 4), d & 15, k), acc);
                    }
                const float u = acc * Wsc[(size_t)s * H + d];
                mix = fmaf(1.0f / (1.0f + native_exp(-u)), bf16_to_f32(hn[(size_t)m * 4 * H + (size_t)s * H + d]), mix);
            }
            out[(size_t)m * H + d] = f32_to_bf16(mix * 0.25f);
        }
    }
}

// qwen4_hc_norm_actq8_pre: per (row, stream) symmetric int8 quantization, rint(clamp(x * 127 / amax)).
void ref_hc_norm_q8(const uint16_t* hn, int8_t* out, float* sx, int M, int H) {
    for (int m = 0; m < M; ++m) {
        for (int s = 0; s < 4; ++s) {
            const uint16_t* row = hn + (size_t)m * 4 * H + (size_t)s * H;
            float amax = 0.0f;
            for (int d = 0; d < H; ++d) amax = fmaxf(amax, fabsf(bf16_to_f32(row[d])));
            amax = fmaxf(amax, 1e-12f);
            sx[(size_t)m * 4 + s] = amax / 127.0f;
            const float inv = 127.0f / amax;
            for (int d = 0; d < H; ++d)
                out[(size_t)m * 4 * H + (size_t)s * H + d] =
                    (int8_t)(int)rintf(std::min(std::max(bf16_to_f32(row[d]) * inv, -127.0f), 127.0f));
        }
    }
}

// qwen4_hc_down_w8a8_pre: exact int32 chain per (row, column, stream), scaled by the stream's act scale, streams
// summed in FP32 in order, then W_sc / 4 and SiLU.
void ref_hc_down8(const int8_t* X, const float* Sx, const uint32_t* W, const float* Wsc, const float* pinj, uint16_t* Y,
                  float* inj, int M, int N, int K, int has_inj) {
    const int k32 = K >> 5, ks = K >> 2;
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < 4 && has_inj; ++r) {
            const float* p = pinj + (size_t)m * 16 + r;
            const float t = ((p[0] + p[4]) + p[8]) + p[12];
            inj[(size_t)m * 4 + r] = 2.0f / (1.0f + native_exp(-(t * 0.25f)));
        }
        for (int n = 0; n < N; ++n) {
            float x = 0.0f;
            for (int s = 0; s < 4; ++s) {
                int64_t acc = 0;
                for (int k = s * ks; k < (s + 1) * ks; ++k)
                    acc += (int64_t)X[(size_t)m * K + k] * w_vnni(W, k32, n >> 4, n & 15, k);
                x += (float)acc * Sx[(size_t)m * 4 + s];
            }
            x *= Wsc[n] * 0.25f;
            Y[(size_t)m * N + n] = f32_to_bf16(x / (1.0f + native_exp(-x)));
        }
    }
}

// qwen4_hc_up_w8a8_pre: same tile, epilogue and store as the W8A16 up; gate = (float)acc * Y_sx[row] * W_up_sc[col].
void ref_hc_up8(const int8_t* Yi8, const float* Ysx, const uint32_t* W, const float* Wsc, const uint16_t* hn, uint16_t* out,
                int M, int H, int K) {
    const int k32 = K >> 5, h16 = H >> 4;
    for (int m = 0; m < M; ++m) {
        for (int d = 0; d < H; ++d) {
            float mix = 0.0f;
            for (int s = 0; s < 4; ++s) {
                int64_t acc = 0;
                for (int k = 0; k < K; ++k) acc += (int64_t)Yi8[(size_t)m * K + k] * w_vnni(W, k32, s * h16 + (d >> 4), d & 15, k);
                const float u = ((float)acc * Ysx[m]) * Wsc[(size_t)s * H + d];
                mix = fmaf(1.0f / (1.0f + native_exp(-u)), bf16_to_f32(hn[(size_t)m * 4 * H + (size_t)s * H + d]), mix);
            }
            out[(size_t)m * H + d] = f32_to_bf16(mix * 0.25f);
        }
    }
}

// ---- comparison ----
std::string hexbytes(const void* p, size_t n) {
    char buf[4];
    std::string s;
    const unsigned char* b = (const unsigned char*)p;
    for (size_t i = 0; i < n; ++i) { snprintf(buf, sizeof(buf), "%02X", b[i]); s += buf; }
    return s;
}
struct Cmp {
    bool ok = true;
    std::string why;
    template <class T>
    void eq(const char* what, const T* a, const T* b, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            if (memcmp(&a[i], &b[i], sizeof(T)) == 0) continue;
            ok = false;
            if (why.empty())
                why = std::string(what) + ": first difference at [" + std::to_string(i) + "] (" + hexbytes(&a[i], sizeof(T)) +
                      " vs " + hexbytes(&b[i], sizeof(T)) + ")";
            return;
        }
    }
    void note(const std::string& msg) {
        ok = false;
        if (why.empty()) why = msg;
    }
};

// ---------------------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------------------

// Fused W4A8 gate_up + SiLU + FWHT128 + actq8 family against tile128 + silu_actq8_had128 and the reference. Tile
// lengths cover one 32-row half (32, 80 -> 16 rows in the second half), both halves (64, 97, 65 -> 1 row, 128), an
// invalid-expert tile (zero rows, scale 1e-12 / 127) and 4 idle work-groups.
void test_fused_gu_family(const Kernels& K) {
    printf("[....] fused W4A8 gate_up + SiLU + FWHT128 + actq8 (I = 128 / 256 / 384 / 512) == tile128 + silu == reference\n");
    struct { int I, K; } cfg[] = {{128, 128}, {256, 128}, {384, 128}, {512, 128}, {256, 192}, {128, 64}};
    constexpr int E = 4, NT = 8, MAXT = 10, P = 634;
    const int tiles[NT][3] = {{0, 0, 32}, {1, 32, 64}, {2, 96, 97}, {3, 193, 65}, {2, 258, 128}, {E, 386, 40}, {1, 426, 80}, {0, 506, 128}};
    for (const auto& c : cfg) {
        const int I = c.I, Kc = c.K, N = 2 * I;
        free_bufs();
        Rng rng(0x5eed0000ull ^ (uint64_t)(I * 131 + Kc));
        int8_t* X = dbuf<int8_t>((size_t)P * Kc);
        for (size_t i = 0; i < (size_t)P * Kc; ++i) X[i] = (int8_t)rng.range(-127, 127);
        float* Sx = dbuf<float>(P);
        for (int i = 0; i < P; ++i) Sx[i] = ldexpf(1.0f, -rng.range(2, 12));
        uint32_t* W = dbuf<uint32_t>((size_t)E * (Kc / 8) * N);
        for (size_t i = 0; i < (size_t)E * (Kc / 8) * N; ++i) W[i] = rng.u32();
        uint16_t* U = dbuf<uint16_t>((size_t)E * (Kc / 64) * N);
        for (size_t i = 0; i < (size_t)E * (Kc / 64) * N; ++i) U[i] = (uint16_t)rng.u32();
        float* D = dbuf<float>((size_t)E * N);
        for (size_t i = 0; i < (size_t)E * N; ++i) D[i] = ldexpf(rng.uniform(0.5f, 1.0f), -rng.range(2, 8));
        float* Bias = dbuf<float>((size_t)E * N);
        for (size_t i = 0; i < (size_t)E * N; ++i) Bias[i] = rng.uniform(-0.25f, 0.25f);
        int8_t* Signs = dbuf<int8_t>(I);
        for (int i = 0; i < I; ++i) Signs[i] = (int8_t)(rng.range(0, 1) ? 1 : -1);
        int32_t* Tiles = dbuf<int32_t>(3 * MAXT);
        for (int t = 0; t < NT; ++t)
            for (int j = 0; j < 3; ++j) Tiles[3 * t + j] = tiles[t][j];
        int32_t* NTiles = dbuf<int32_t>(1);
        *NTiles = NT;
        int32_t* Perm = dbuf<int32_t>(P);
        rng.permute(Perm, P);
        int8_t *outF = dbuf<int8_t>((size_t)P * I), *outU = dbuf<int8_t>((size_t)P * I), *outR = dbuf<int8_t>((size_t)P * I);
        float *sxF = dbuf<float>(P), *sxU = dbuf<float>(P), *sxR = dbuf<float>(P);
        uint16_t* C = dbuf<uint16_t>((size_t)P * N);
        uint16_t* Cr = dbuf<uint16_t>((size_t)P * N);
        const std::string name = std::string("qwen4_moe_w4a8_gu_silu_had128_actq8 (I=") + std::to_string(I) + ", K=" + std::to_string(Kc) + ")";
        for (int bias = 0; bias < 2; ++bias) {
            const float* B = bias ? Bias : nptr<const float>();
            memset(outF, 0xA5, (size_t)P * I);
            memset(sxF, 0xFF, (size_t)P * 4);
            launch(name.c_str(), K.fused[(I >> 7) - 1], {(size_t)(MAXT * 2)}, {(size_t)I}, (const char*)X, Sx, W, U, D, B,
                   (const char*)Signs, Tiles, NTiles, (char*)outF, sxF, P, Kc, E);
            for (int perm = 0; perm < 2; ++perm) {
                const int32_t* Pm = perm ? Perm : nptr<const int32_t>();
                memset(C, 0x5A, (size_t)P * N * 2);
                memset(outU, 0x5A, (size_t)P * I);
                memset(sxU, 0x5A, (size_t)P * 4);
                memset(Cr, 0x5A, (size_t)P * N * 2);
                memset(outR, 0x5A, (size_t)P * I);
                memset(sxR, 0x5A, (size_t)P * 4);
                launch("qwen4_moe_w4a8_dpas_tile128_bf16", K.tile128, {(size_t)(MAXT * ((N + 127) / 128))}, {128}, (const char*)X, Sx, W, U,
                       D, B, Pm, Tiles, NTiles, C, P, N, Kc, E);
                launch("qwen4_moe_silu_actq8_had128", K.silu, {(size_t)P}, {(size_t)(I / 8)}, C, (const char*)Signs, Pm, (char*)outU, sxU, I);
                ref_tile128(X, Sx, W, U, D, bias ? Bias : nullptr, perm ? Perm : nullptr, Tiles, NT, Cr, P, N, Kc, E);
                ref_silu_actq8(Cr, Signs, perm ? Perm : nullptr, outR, sxR, P, I);
                Cmp m;
                m.eq("fused OutXi8 == tile128 + silu OutXi8", outF, outU, (size_t)P * I);
                m.eq("fused OutSx == tile128 + silu OutSx", sxF, sxU, (size_t)P);
                m.eq("tile128 C == reference", C, Cr, (size_t)P * N);
                m.eq("tile128 + silu OutXi8 == reference", outU, outR, (size_t)P * I);
                m.eq("tile128 + silu OutSx == reference", sxU, sxR, (size_t)P);
                m.eq("fused OutXi8 == reference", outF, outR, (size_t)P * I);
                m.eq("fused OutSx == reference", sxF, sxR, (size_t)P);
                check(m.ok, "I=" + std::to_string(I) + " K=" + std::to_string(Kc) + " bias=" + std::to_string(bias) +
                                " perm=" + std::to_string(perm) + ": fused == tile128 + silu == reference (OutXi8, OutSx)" +
                                (m.ok ? std::string() : "  << " + m.why));
            }
        }
    }
    free_bufs();
}

// tile128 with column blocks that run past N (N = 208 = 13 x 16): reference only (silu needs N = 2 * I).
void test_tile128_partial_columns(const Kernels& K) {
    printf("[....] qwen4_moe_w4a8_dpas_tile128_bf16 with N = 208 (partial column blocks) == reference\n");
    free_bufs();
    constexpr int E = 3, P = 100, N = 208, Kc = 128, MAXT = 4, NT = 3;
    const int tiles[NT][3] = {{0, 0, 70}, {1, 70, 25}, {E - 1, 95, 5}};
    Rng rng(0x2080000ull);
    int8_t* X = dbuf<int8_t>((size_t)P * Kc);
    for (size_t i = 0; i < (size_t)P * Kc; ++i) X[i] = (int8_t)rng.range(-127, 127);
    float* Sx = dbuf<float>(P);
    for (int i = 0; i < P; ++i) Sx[i] = ldexpf(1.0f, -rng.range(2, 12));
    uint32_t* W = dbuf<uint32_t>((size_t)E * (Kc / 8) * N);
    for (size_t i = 0; i < (size_t)E * (Kc / 8) * N; ++i) W[i] = rng.u32();
    uint16_t* U = dbuf<uint16_t>((size_t)E * (Kc / 64) * N);
    for (size_t i = 0; i < (size_t)E * (Kc / 64) * N; ++i) U[i] = (uint16_t)rng.u32();
    float* D = dbuf<float>((size_t)E * N);
    for (size_t i = 0; i < (size_t)E * N; ++i) D[i] = ldexpf(rng.uniform(0.5f, 1.0f), -rng.range(2, 8));
    int32_t* Tiles = dbuf<int32_t>(3 * MAXT);
    for (int t = 0; t < NT; ++t)
        for (int j = 0; j < 3; ++j) Tiles[3 * t + j] = tiles[t][j];
    int32_t* NTiles = dbuf<int32_t>(1);
    *NTiles = NT;
    int32_t* Perm = dbuf<int32_t>(P);
    rng.permute(Perm, P);
    uint16_t *C = dbuf<uint16_t>((size_t)P * N), *Cr = dbuf<uint16_t>((size_t)P * N);
    for (int perm = 0; perm < 2; ++perm) {
        memset(C, 0x5A, (size_t)P * N * 2);
        memset(Cr, 0x5A, (size_t)P * N * 2);
        launch("qwen4_moe_w4a8_dpas_tile128_bf16", K.tile128, {(size_t)(MAXT * ((N + 127) / 128))}, {128}, (const char*)X, Sx, W, U, D,
               nptr<const float>(), perm ? Perm : nptr<const int32_t>(), Tiles, NTiles, C, P, N, Kc, E);
        ref_tile128(X, Sx, W, U, D, nullptr, perm ? Perm : nullptr, Tiles, NT, Cr, P, N, Kc, E);
        Cmp m;
        m.eq("tile128 C", C, Cr, (size_t)P * N);
        check(m.ok, std::string("N=208 perm=") + (perm ? "1" : "0") + ": C == reference" + (m.ok ? std::string() : "  << " + m.why));
    }
    free_bufs();
}

// Token-major gather against the sorted-row gather and a copy. K = multiple of 16 (both kernels' contract) covering
// 0..5 full 512-byte blocks plus a tail.
void test_gather(const Kernels& K) {
    printf("[....] qwen4_moe_gather_i8_tok == qwen4_moe_gather_i8 == reference\n");
    struct { int M, K; } cases[] = {{37, 2048}, {5, 2560}, {12, 1040}, {9, 48}, {3, 512}, {4, 528}, {1, 16}, {6, 768}};
    for (const auto& c : cases) {
        free_bufs();
        const int M = c.M, Kc = c.K, TK = 8, P = M * TK;
        Rng rng(0x0a7e0000ull ^ (uint64_t)(M * 1000 + Kc));
        int8_t* Xin = dbuf<int8_t>((size_t)M * Kc);
        for (size_t i = 0; i < (size_t)M * Kc; ++i) Xin[i] = (int8_t)rng.range(-127, 127);
        float* Sxin = dbuf<float>(M);
        for (int i = 0; i < M; ++i) Sxin[i] = ldexpf(1.0f, -rng.range(2, 12));
        int32_t* InvPerm = dbuf<int32_t>(P);
        rng.permute(InvPerm, P);
        int32_t* Perm = dbuf<int32_t>(P);
        for (int i = 0; i < P; ++i) Perm[InvPerm[i]] = i;      // token i / TK, slot i % TK -> sorted row InvPerm[i]
        int8_t *Xa = dbuf<int8_t>((size_t)P * Kc, 0x5A), *Xb = dbuf<int8_t>((size_t)P * Kc, 0x5A), *Xr = dbuf<int8_t>((size_t)P * Kc, 0x5A);
        float *Sa = dbuf<float>(P, 0x5A), *Sb = dbuf<float>(P, 0x5A), *Sr = dbuf<float>(P, 0x5A);
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < TK; ++k) {
                const int dst = InvPerm[m * TK + k];
                memcpy(Xr + (size_t)dst * Kc, Xin + (size_t)m * Kc, (size_t)Kc);
                Sr[dst] = Sxin[m];
            }
        // The sorted-row kernel takes Perm[dst] = source slot = token * top_k + k, with in_div = top_k.
        launch("qwen4_moe_gather_i8", K.gather, {(size_t)P}, {16}, (const char*)Xin, Sxin, Perm, (char*)Xa, Sa, Kc, TK);
        launch("qwen4_moe_gather_i8", K.gather, {(size_t)P}, {128}, (const char*)Xin, Sxin, Perm, (char*)Xb, Sb, Kc, TK);
        Cmp m;
        m.eq("gather Local=16 Xi8_out", Xa, Xr, (size_t)P * Kc);
        m.eq("gather Local=16 Sx_out", Sa, Sr, (size_t)P);
        m.eq("gather Local=128 Xi8_out", Xb, Xr, (size_t)P * Kc);
        m.eq("gather Local=128 Sx_out", Sb, Sr, (size_t)P);
        check(m.ok, "M=" + std::to_string(M) + " K=" + std::to_string(Kc) + ": qwen4_moe_gather_i8 == reference" + (m.ok ? std::string() : "  << " + m.why));
        memset(Xa, 0x5A, (size_t)P * Kc);
        memset(Sa, 0x5A, (size_t)P * 4);
        launch("qwen4_moe_gather_i8_tok", K.gather_tok, {(size_t)M}, {128}, (const char*)Xin, Sxin, InvPerm, (char*)Xa, Sa, Kc, TK);
        Cmp t;
        t.eq("gather_tok Xi8_out", Xa, Xr, (size_t)P * Kc);
        t.eq("gather_tok Sx_out", Sa, Sr, (size_t)P);
        check(t.ok, "M=" + std::to_string(M) + " K=" + std::to_string(Kc) + ": qwen4_moe_gather_i8_tok == qwen4_moe_gather_i8 == reference" +
                        (t.ok ? std::string() : "  << " + t.why));
    }
    free_bufs();
}

// Wide weighted reduce against the former kernel (bit-identical by contract) and the ordered-fma reference.
void test_reduce(const Kernels& K) {
    printf("[....] qwen4_moe_reduce_add_shared_inv_w_bf16 == qwen4_moe_reduce_add_shared_inv_bf16 == reference\n");
    struct { int M, H, TK; } cases[] = {{5, 2048, 8}, {3, 1536, 8}, {7, 2048, 4}, {2, 512, 8}, {1, 1024, 8}, {33, 512, 10}};
    for (const auto& c : cases) {
        free_bufs();
        const int M = c.M, H = c.H, TK = c.TK, P = M * TK;
        Rng rng(0x0eed0000ull ^ (uint64_t)(M * 1000 + H + TK));
        uint16_t* routed = dbuf<uint16_t>((size_t)P * H);
        for (size_t i = 0; i < (size_t)P * H; ++i) routed[i] = f32_to_bf16(rng.uniform(-4.0f, 4.0f));
        uint16_t* shared = dbuf<uint16_t>((size_t)M * H);
        for (size_t i = 0; i < (size_t)M * H; ++i) shared[i] = f32_to_bf16(rng.uniform(-4.0f, 4.0f));
        int32_t* inv = dbuf<int32_t>(P);
        rng.permute(inv, P);
        float* w = dbuf<float>(P);
        for (int i = 0; i < P; ++i) w[i] = rng.uniform(0.0f, 1.0f);
        float* gate = dbuf<float>(M);
        for (int i = 0; i < M; ++i) gate[i] = rng.uniform(0.0f, 1.0f);
        uint16_t *Oold = dbuf<uint16_t>((size_t)M * H, 0x5A), *Onew = dbuf<uint16_t>((size_t)M * H, 0x5A), *Oref = dbuf<uint16_t>((size_t)M * H, 0x5A);
        launch("qwen4_moe_reduce_add_shared_inv_bf16", K.reduce_old, {(size_t)((((H / 8) + 255) / 256)), (size_t)M}, {256}, routed, inv, w,
               shared, gate, Oold, H, TK);
        launch("qwen4_moe_reduce_add_shared_inv_w_bf16", K.reduce_w, {(size_t)(((size_t)M * (H >> 9) + 15) / 16)}, {256},
               routed, inv, w, shared, gate, Onew, H, TK, M);
        ref_reduce(routed, inv, w, shared, gate, Oref, M, H, TK);
        Cmp m;
        m.eq("former kernel out", Oold, Oref, (size_t)M * H);
        m.eq("wide kernel out", Onew, Oold, (size_t)M * H);
        check(m.ok, "M=" + std::to_string(M) + " H=" + std::to_string(H) + " top_k=" + std::to_string(TK) +
                        ": wide == former == reference" + (m.ok ? std::string() : "  << " + m.why));
    }
    free_bufs();
}

// Bucketing across chunk boundaries, with and without the inverse permutation.
void test_bucket(const Kernels& K) {
    printf("[....] qwen4_moe_bucket_slm_hist + _scatter: counts, tiles and stable permutations\n");
    struct { int E, P; } cases[] = {{256, 1500}, {512, 3000}, {8, 1}, {8, 63}, {8, 64}, {8, 65}, {8, 1000},
                                  {8, 2047}, {8, 2048}, {8, 2049}, {512, 4097}};
    for (const auto& c : cases) {
        free_bufs();
        const int E = c.E, P = c.P, TILE = 128;
        Rng rng(0x0b0c0000ull ^ (uint64_t)(E * 10000 + P));
        int32_t* ids = dbuf<int32_t>(P);
        for (int i = 0; i < P; ++i) {
            const int r = (int)(rng.u32() % 100);
            ids[i] = (r < 90) ? (int)(rng.u32() % E) : (r < 93 ? -1 : (r < 96 ? E : (r < 98 ? 12345 : -7)));
        }
        const int MAXT = (P + TILE - 1) / TILE + E + 1;
        int32_t *Ta = dbuf<int32_t>(3 * MAXT, 0x5A5A5A5A), *Tb = dbuf<int32_t>(3 * MAXT, 0x5A5A5A5A);
        int32_t *NTa = dbuf<int32_t>(1, 0x5A5A5A5A), *NTb = dbuf<int32_t>(1, 0x5A5A5A5A);
        int32_t *Pa = dbuf<int32_t>(P, 0x5A5A5A5A), *Pb = dbuf<int32_t>(P, 0x5A5A5A5A), *Ib = dbuf<int32_t>(P, 0x5A5A5A5A);
        constexpr int Chunk = 8 * 256; // Q4_BUCKET_CHUNK
        const size_t groups = (P + Chunk - 1) / Chunk;
        std::vector<int32_t> counts(groups * (E + 1), 0);
        int32_t* hist = dbuf<int32_t>(counts.size(), 0x5A5A5A5A);
        for (int p = 0; p < P; ++p) {
            const int e = ids[p] >= 0 && ids[p] < E ? ids[p] : E;
            ++counts[(p / Chunk) * (E + 1) + e];
        }
        launch("qwen4_moe_bucket_slm_hist", K.hist, {groups}, {256}, ids, hist, E, P);
        Cmp m;
        m.eq("Counts", hist, counts.data(), counts.size());
        if (!m.ok) {
            check(false, "bad chunk histogram: " + m.why);
            continue;
        }
        launch("qwen4_moe_bucket_slm_scatter", K.scatter, {groups}, {256}, ids, hist, Ta, NTa, Pa, nullptr, E, P, TILE);
        launch("qwen4_moe_bucket_slm_scatter", K.scatter, {groups}, {256}, ids, hist, Tb, NTb, Pb, Ib, E, P, TILE);
        const BucketRef ref = ref_bucket(ids, P, E, TILE);
        m.eq("NTiles", NTb, NTa, (size_t)1);
        m.eq("Perm with and without InvPerm", Pb, Pa, (size_t)P);
        m.eq("Tiles vs reference", Tb, ref.tiles.data(), ref.tiles.size());
        m.eq("Tiles with and without InvPerm", Tb, Ta, ref.tiles.size());
        m.eq("NTiles vs reference", NTb, &ref.ntiles, (size_t)1);
        auto next = ref.off;
        std::vector<int> seen(P, 0);
        for (int p = 0; p < P && m.ok; ++p) {
            const int dst = Ib[p];
            if (dst < 0 || dst >= P || seen[dst]) { m.note("InvPerm[" + std::to_string(p) + "] = " + std::to_string(dst) + " is not a free slot"); break; }
            seen[dst] = 1;
            const int e = (ids[p] >= 0 && ids[p] < E) ? ids[p] : E;
            if (dst != next[e]++) m.note("unstable expert order for pair " + std::to_string(p));
            if (dst < ref.off[e] || dst >= ref.off[e] + ref.cnt[e]) {
                m.note("token-slot " + std::to_string(p) + " (expert " + std::to_string(e) + ") landed in slot " + std::to_string(dst) +
                       ", range [" + std::to_string(ref.off[e]) + ", " + std::to_string(ref.off[e] + ref.cnt[e]) + ")");
            }
            if (Pb[dst] != p) m.note("Perm[InvPerm[p]] != p at p = " + std::to_string(p));
        }
        for (int p = 0; p < P && m.ok; ++p)
            if (Pb[Ib[p]] != p) m.note("Perm / InvPerm are not inverses at " + std::to_string(p));
        check(m.ok, "E=" + std::to_string(E) + " P=" + std::to_string(P) + ": histogram and tiles match, Perm / InvPerm valid and stable" +
                        (m.ok ? std::string() : "  << " + m.why));
    }
    free_bufs();
}

// Exercise the four-row BF16 DPAS and 4x32 block read on arbitrary packed
// signed bytes, including -128. The reduction order is kernel-specific.
void test_m4(const Kernels& K) {
    constexpr int M = 4;
    struct { int N, width; } cases[] = {{16, 64}, {48, 512}, {144, 1088}, {32, 2048}};
    for (const auto& test : cases) {
        free_bufs();
        const int N = test.N, width = test.width;
        const size_t blocks = (size_t)N / 16;
        Rng rng(6061 + width);
        auto* x = dbuf<uint16_t>(M * width);
        auto* w = dbuf<uint32_t>(N * width / 4);
        auto* scale = dbuf<float>(N);
        for (int i = 0; i < M * width; ++i) x[i] = f32_to_bf16(rng.uniform(-2.0f, 2.0f));
        for (int i = 0; i < N * width / 4; ++i) w[i] = rng.u32();
        w[0] = 0x7f0080ffu;
        for (int i = 0; i < N; ++i) scale[i] = rng.uniform(0.001f, 0.02f);
        for (const bool split : {false, true}) {
            const char* name = split ? "qwen4_i8_row_decode_m4" : "qwen4_i8_row_decode_nosplit_m4";
            auto* y = dbuf<uint16_t>(M * N, 0x7fff);
            std::vector<uint16_t> ref(M * N);
            launch(name, split ? K.split : K.unsplit, {split ? blocks : (blocks + 7) / 8}, {128}, x, w, scale, y, M, N, width);
            for (int row = 0; row < M; ++row) {
                for (int col = 0; col < N; ++col) {
                    float partial[8]{};
                    for (int k = 0; k < width; ++k) {
                        const int lane = split ? (k / 64) % 8 : 0;
                        const float weight = w_vnni(w, width / 32, col / 16, col % 16, k);
                        partial[lane] = fmaf(bf16_to_f32(x[row * width + k]), weight, partial[lane]);
                    }
                    float sum = partial[0];
                    if (split) for (int i = 1; i < 8; ++i) sum += partial[i];
                    ref[row * N + col] = f32_to_bf16(sum * scale[col]);
                }
            }
            Cmp m;
            m.eq("Y", y, ref.data(), ref.size());
            check(m.ok, std::string(name) + " N=" + std::to_string(N) + " K=" + std::to_string(width) +
                        (m.ok ? " equals reference" : " << " + m.why));
        }
    }
    free_bufs();
}

uint32_t pack4(int v) { return (uint32_t)(uint8_t)v * 0x01010101u; }

// Shared HC fixture: H streams of a K = 4 * H down projection and a K_lr low-rank up projection.
struct HcFix {
    int M, H, N, K, Klr;
    uint16_t* X;        // [M, K] BF16
    uint32_t* Wd;       // [N / 16, K / 32, 8, 16] int8 weights of the down projection
    float* Wdsc;        // [N]
    float* pinj;        // [M, 4, 4]
    uint16_t* Ylr;      // [M, Klr] BF16 (up input)
    uint32_t* Wu;       // [4 * H / 16, Klr / 32, 8, 16]
    float* Wusc;        // [4 * H]
    uint16_t* hn;       // [M, 4 * H] BF16
};
HcFix hc_fix(int M, int H, int N, int Klr, uint64_t seed, bool int_values = false) {
    HcFix f;
    f.M = M; f.H = H; f.N = N; f.K = 4 * H; f.Klr = Klr;
    Rng rng(seed);
    f.X = dbuf<uint16_t>((size_t)M * f.K);
    for (size_t i = 0; i < (size_t)M * f.K; ++i) f.X[i] = f32_to_bf16(int_values ? (float)rng.range(-64, 64) : rng.uniform(-2.5f, 2.5f));
    f.Wd = dbuf<uint32_t>((size_t)(N / 16) * (f.K / 32) * 128);
    for (size_t i = 0; i < (size_t)(N / 16) * (f.K / 32) * 128; ++i) f.Wd[i] = pack4(rng.range(-127, 127));
    f.Wdsc = dbuf<float>(N);
    for (int i = 0; i < N; ++i) f.Wdsc[i] = ldexpf(rng.uniform(0.5f, 1.0f), -6);
    f.pinj = dbuf<float>((size_t)M * 16);
    for (size_t i = 0; i < (size_t)M * 16; ++i) f.pinj[i] = rng.uniform(-1.0f, 1.0f);
    f.Ylr = dbuf<uint16_t>((size_t)M * Klr);
    for (size_t i = 0; i < (size_t)M * Klr; ++i) f.Ylr[i] = f32_to_bf16(int_values ? (float)rng.range(-64, 64) : rng.uniform(-2.5f, 2.5f));
    f.Wu = dbuf<uint32_t>((size_t)(4 * H / 16) * (Klr / 32) * 128);
    for (size_t i = 0; i < (size_t)(4 * H / 16) * (Klr / 32) * 128; ++i) f.Wu[i] = pack4(rng.range(-127, 127));
    f.Wusc = dbuf<float>(4 * H);
    for (int i = 0; i < 4 * H; ++i) f.Wusc[i] = ldexpf(rng.uniform(0.5f, 1.0f), -6);
    f.hn = dbuf<uint16_t>((size_t)M * 8 * H);
    for (size_t i = 0; i < (size_t)M * 8 * H; ++i) f.hn[i] = f32_to_bf16(int_values ? (float)rng.range(-32, 32) : rng.uniform(-2.5f, 2.5f));
    return f;
}

// Largest relative gap between two BF16 arrays, in units of the BF16 ulp (1 = one ulp).
double bf16_gap(const uint16_t* a, const uint16_t* b, size_t n) {
    double worst = 0;
    for (size_t i = 0; i < n; ++i) {
        const float x = bf16_to_f32(a[i]), y = bf16_to_f32(b[i]);
        const float scale = std::max(std::fabs(x), std::fabs(y));
        const float gap = std::fabs(x - y);
        worst = std::max(worst, (double)gap / ((double)scale / 128.0 + 1e-30));
    }
    return worst;
}

void test_hc_w8a16(const Kernels& K) {
    printf("[....] HC prefill W8A16: qwen4_hc_down_w8a16_pre == _s16 == reference, qwen4_hc_up_w8a16_pre == _v2 == reference\n");
    {
        struct { int N, inj; } cases[] = {{256, 1}, {256, 0}, {208, 1}};
        for (const auto& c : cases) {
            free_bufs();
            const int M = 100, H = 256, N = c.N, Kc = 4 * H;
            HcFix f = hc_fix(M, H, N, 256, 0x0d0a0000ull ^ (uint64_t)(N * 10 + c.inj));
            uint16_t *Ya = dbuf<uint16_t>((size_t)M * N, 0x5A5A), *Yb = dbuf<uint16_t>((size_t)M * N, 0x5A5A), *Yr = dbuf<uint16_t>((size_t)M * N, 0x5A5A);
            float *Ia = dbuf<float>((size_t)M * 4, 0x5A), *Ib = dbuf<float>((size_t)M * 4, 0x5A), *Ir = dbuf<float>((size_t)M * 4, 0x5A);
            launch("qwen4_hc_down_w8a16_pre", K.hc_down16, {(size_t)((N + 63) / 64), (size_t)((M + 31) / 32)}, {128}, f.X, f.Wd, f.Wdsc,
                   f.pinj, Ya, Ia, M, N, Kc, c.inj);
            launch("qwen4_hc_down_w8a16_pre_s16", K.hc_down16_s16, {(size_t)((N + 15) / 16), (size_t)((M + 7) / 8)}, {64}, f.X, f.Wd, f.Wdsc,
                   f.pinj, Yb, Ib, M, N, Kc, c.inj);
            ref_hc_down16(f.X, f.Wd, f.Wdsc, f.pinj, Yr, Ir, M, N, Kc, c.inj);
            Cmp m;
            m.eq("_s16 Y_lr vs reference", Yb, Yr, (size_t)M * N);
            m.eq("_pre Y_lr vs _s16", Ya, Yb, (size_t)M * N);
            if (c.inj) {
                m.eq("_s16 inj_out vs reference", Ib, Ir, (size_t)M * 4);
                m.eq("_pre inj_out vs _s16", Ia, Ib, (size_t)M * 4);
            } else {
                m.eq("has_inj = 0 leaves inj_out alone (pre)", Ia, Ir, (size_t)M * 4);
            }
            check(m.ok, "down N=" + std::to_string(N) + " has_inj=" + std::to_string(c.inj) + " M=" + std::to_string(M) + ": _pre == _s16 == reference" +
                            (m.ok ? std::string() : "  << " + m.why));
        }
    }
    {
        struct { int H, Klr; } cases[] = {{256, 256}, {256, 320}, {208, 256}, {208, 320}};
        for (const auto& c : cases) {
            free_bufs();
            const int M = 100, H = c.H, Klr = c.Klr;
            HcFix f = hc_fix(M, H, 256, Klr, 0x0d0b0000ull ^ (uint64_t)(H * 100 + Klr));
            uint16_t *Ma = dbuf<uint16_t>((size_t)M * H, 0x5A5A), *Mb = dbuf<uint16_t>((size_t)M * H, 0x5A5A), *Mr = dbuf<uint16_t>((size_t)M * H, 0x5A5A);
            launch("qwen4_hc_up_w8a16_pre", K.hc_up16, {(size_t)((H + 63) / 64), (size_t)((M + 63) / 64)}, {64}, f.Ylr, f.Wu, f.Wusc, f.hn, Ma, M, H, Klr);
            launch("qwen4_hc_up_w8a16_pre_v2", K.hc_up16_v2, {(size_t)((H + 63) / 64), (size_t)((M + 31) / 32)}, {256}, f.Ylr, f.Wu, f.Wusc, f.hn, Mb, M, H, Klr);
            ref_hc_up16(f.Ylr, f.Wu, f.Wusc, f.hn, Mr, M, H, Klr);
            Cmp m;
            m.eq("_pre mixed_out vs reference", Ma, Mr, (size_t)M * H);
            m.eq("_v2 mixed_out vs _pre", Mb, Ma, (size_t)M * H);
            check(m.ok, "up H=" + std::to_string(H) + " K_lr=" + std::to_string(Klr) + " M=" + std::to_string(M) + ": _pre == _v2 == reference" +
                            (m.ok ? std::string() : "  << " + m.why));
        }
    }
    free_bufs();
}

void test_hc_w8a8(const Kernels& K) {
    printf("[....] HC prefill W8A8 (opt-in): qwen4_hc_{norm_actq8,down_w8a8,up_w8a8}_pre == reference, == W8A16 on int8-exact inputs\n");
    for (const int N : {256, 208}) {
        free_bufs();
        const int M = 100, H = 256, Kc = 4 * H;
        HcFix f = hc_fix(M, H, N, 256, 0x0e0a0000ull ^ (uint64_t)N);
        // Quantize the BF16 activations per (row, stream) like qwen4_hc_norm_actq8_pre does for hn.
        int8_t* Xi8 = dbuf<int8_t>((size_t)M * Kc);
        float* Sx = dbuf<float>((size_t)M * 4);
        {
            int8_t* q8 = dbuf<int8_t>((size_t)M * Kc);
            float* s8 = dbuf<float>((size_t)M * 4);
            ref_hc_norm_q8(f.X, q8, s8, M, Kc / 4);    // streams of H = Kc / 4 elements
            memcpy(Xi8, q8, (size_t)M * Kc);
            memcpy(Sx, s8, (size_t)M * 16);
        }
        uint16_t *Ya = dbuf<uint16_t>((size_t)M * N, 0x5A5A), *Yr = dbuf<uint16_t>((size_t)M * N, 0x5A5A);
        float *Ia = dbuf<float>((size_t)M * 4, 0x5A), *Ir = dbuf<float>((size_t)M * 4, 0x5A);
        launch("qwen4_hc_down_w8a8_pre", K.hc_down8, {(size_t)((N + 63) / 64), (size_t)((M + 31) / 32)}, {256}, (const char*)Xi8, Sx, f.Wd, f.Wdsc,
               f.pinj, Ya, Ia, M, N, Kc, 1);
        ref_hc_down8(Xi8, Sx, f.Wd, f.Wdsc, f.pinj, Yr, Ir, M, N, Kc, 1);
        Cmp m;
        m.eq("down_w8a8 Y_lr vs reference", Ya, Yr, (size_t)M * N);
        m.eq("down_w8a8 inj_out vs reference", Ia, Ir, (size_t)M * 4);
        check(m.ok, "down N=" + std::to_string(N) + ": qwen4_hc_down_w8a8_pre == reference" + (m.ok ? std::string() : "  << " + m.why));

        // qwen4_hc_norm_actq8_pre on hn, then the up projection from its own quantized Y_lr.
        int8_t* hnq = dbuf<int8_t>((size_t)M * 4 * H, 0x5A);
        float* hns = dbuf<float>((size_t)M * 4, 0x5A5A5A5A);
        launch("qwen4_hc_norm_actq8_pre", K.hc_norm_q8, {4, (size_t)M}, {(size_t)(H / 8)}, f.hn, (char*)hnq, hns, H);
        int8_t* hnqr = dbuf<int8_t>((size_t)M * 4 * H, 0x5A);
        float* hnsr = dbuf<float>((size_t)M * 4, 0x5A5A5A5A);
        ref_hc_norm_q8(f.hn, hnqr, hnsr, M, H);
        Cmp n;
        n.eq("norm_actq8 hn_i8", hnq, hnqr, (size_t)M * 4 * H);
        n.eq("norm_actq8 hn_sx", hns, hnsr, (size_t)M * 4);
        check(n.ok, "qwen4_hc_norm_actq8_pre (H=" + std::to_string(H) + ") == reference" + (n.ok ? std::string() : "  << " + n.why));
    }
    for (const int Klr : {256, 320}) {
        free_bufs();
        const int M = 100, H = 256;
        HcFix f = hc_fix(M, H, 256, Klr, 0x0e0b0000ull ^ (uint64_t)Klr);
        // Y_lr quantized per row (as qwen4_hc_lr_actq8 does before the W8A8 up projection).
        int8_t* Yq = dbuf<int8_t>((size_t)M * Klr);
        float* Ys = dbuf<float>(M);
        for (int m = 0; m < M; ++m) {
            float amax = 1e-12f;
            for (int k = 0; k < Klr; ++k) amax = fmaxf(amax, fabsf(bf16_to_f32(f.Ylr[(size_t)m * Klr + k])));
            Ys[m] = amax / 127.0f;
            for (int k = 0; k < Klr; ++k)
                Yq[(size_t)m * Klr + k] = (int8_t)(int)rintf(std::min(std::max(bf16_to_f32(f.Ylr[(size_t)m * Klr + k]) * (127.0f / amax), -127.0f), 127.0f));
        }
        uint16_t *Ma = dbuf<uint16_t>((size_t)M * H, 0x5A5A), *Mr = dbuf<uint16_t>((size_t)M * H, 0x5A5A);
        launch("qwen4_hc_up_w8a8_pre", K.hc_up8, {(size_t)((H + 63) / 64), (size_t)((M + 63) / 64)}, {64}, (const char*)Yq, Ys, f.Wu, f.Wusc, f.hn,
               Ma, M, H, Klr);
        ref_hc_up8(Yq, Ys, f.Wu, f.Wusc, f.hn, Mr, M, H, Klr);
        Cmp m;
        m.eq("up_w8a8 mixed_out vs reference", Ma, Mr, (size_t)M * H);
        check(m.ok, "up K_lr=" + std::to_string(Klr) + ": qwen4_hc_up_w8a8_pre == reference" + (m.ok ? std::string() : "  << " + m.why));
    }
    // Cross-check against the hardware-verified W8A16 kernels: integer activations with unit scales are exact in
    // int8, so both paths compute the same products and may only differ in FP32 summation order.
    {
        free_bufs();
        const int M = 64, H = 256, N = 256, Kc = 4 * H, Klr = 256;
        HcFix f = hc_fix(M, H, N, Klr, 0x0e0c0000ull, true);
        int8_t* Xi8 = dbuf<int8_t>((size_t)M * Kc);
        float* Sx = dbuf<float>((size_t)M * 4, 0);
        for (size_t i = 0; i < (size_t)M * Kc; ++i) Xi8[i] = (int8_t)(int)bf16_to_f32(f.X[i]);
        for (size_t i = 0; i < (size_t)M * 4; ++i) Sx[i] = 1.0f;
        int8_t* Yq = dbuf<int8_t>((size_t)M * Klr);
        float* Ys = dbuf<float>(M);
        for (size_t i = 0; i < (size_t)M * Klr; ++i) Yq[i] = (int8_t)(int)bf16_to_f32(f.Ylr[i]);
        for (int i = 0; i < M; ++i) Ys[i] = 1.0f;
        uint16_t *Y16 = dbuf<uint16_t>((size_t)M * N, 0x5A5A), *Y8 = dbuf<uint16_t>((size_t)M * N, 0x5A5A);
        uint16_t *M16 = dbuf<uint16_t>((size_t)M * H, 0x5A5A), *M8 = dbuf<uint16_t>((size_t)M * H, 0x5A5A);
        float* Ij = dbuf<float>((size_t)M * 4, 0x5A);
        launch("qwen4_hc_down_w8a16_pre", K.hc_down16, {(size_t)((N + 63) / 64), (size_t)((M + 31) / 32)}, {128}, f.X, f.Wd, f.Wdsc, f.pinj, Y16, Ij,
               M, N, Kc, 0);
        launch("qwen4_hc_down_w8a8_pre", K.hc_down8, {(size_t)((N + 63) / 64), (size_t)((M + 31) / 32)}, {256}, (const char*)Xi8, Sx, f.Wd, f.Wdsc,
               f.pinj, Y8, Ij, M, N, Kc, 0);
        launch("qwen4_hc_up_w8a16_pre", K.hc_up16, {(size_t)((H + 63) / 64), (size_t)((M + 63) / 64)}, {64}, f.Ylr, f.Wu, f.Wusc, f.hn, M16, M, H, Klr);
        launch("qwen4_hc_up_w8a8_pre", K.hc_up8, {(size_t)((H + 63) / 64), (size_t)((M + 63) / 64)}, {64}, (const char*)Yq, Ys, f.Wu, f.Wusc, f.hn,
               M8, M, H, Klr);
        const double gd = bf16_gap(Y8, Y16, (size_t)M * N), gu = bf16_gap(M8, M16, (size_t)M * H);
        char buf[160];
        snprintf(buf, sizeof(buf), "int8-exact inputs: W8A8 vs W8A16 within one BF16 ulp (down %.3f ulp, up %.3f ulp)", gd, gu);
        check(gd <= 1.0 && gu <= 1.0, buf);
    }
    free_bufs();
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 4096);     // keep the log when a kernel crashes the process
    install_fault_handler();
    std::string root = argc > 1 ? argv[1] : (getenv("XE_SERVE_ROOT") ? getenv("XE_SERVE_ROOT") : ".");
    if (!exists(root + "/kernels/qwen4_moe_kernels.cl")) {
        // Fall back to the checkout the binary was built from (…/build/test → …).
        std::string exe = argv[0];
        const size_t slash = exe.rfind('/');
        exe = slash == std::string::npos ? std::string(".") : exe.substr(0, slash);
        for (const char* up : {"/..", "/../.."}) {
            const std::string cand = exe + up;
            if (exists(cand + "/kernels/qwen4_moe_kernels.cl")) { root = cand; break; }
        }
    }
    if (!exists(root + "/kernels/qwen4_moe_kernels.cl")) {
        fprintf(stderr, "usage: %s [repo-root]   (kernels/qwen4_moe_kernels.cl not found under '%s')\n", argv[0], root.c_str());
        return 2;
    }
    try {
        printf("emulated kernels: compiling kernels/qwen4_{moe_kernels,i8_tiers}.cl + the former reduce kernel with clang -x cl\n");
        Kernels K = load_kernels(build_and_load(root));
        auto run_test = [](const char* what, const std::function<void()>& fn) {
            try {
                fn();
            } catch (const std::exception& e) {
                printf("[FAIL] %s: %s\n", what, e.what());
                ++g_fail;
            }
        };
        run_test("fused gate_up family", [&] { test_fused_gu_family(K); });
        run_test("tile128 partial columns", [&] { test_tile128_partial_columns(K); });
        run_test("gather", [&] { test_gather(K); });
        run_test("reduce", [&] { test_reduce(K); });
        run_test("bucket", [&] { test_bucket(K); });
        run_test("four-row decode", [&] { test_m4(K); });
        run_test("HC W8A16", [&] { test_hc_w8a16(K); });
        run_test("HC W8A8", [&] { test_hc_w8a8(K); });
    } catch (const std::exception& e) {
        printf("[FAIL] %s\n", e.what());
        ++g_fail;
    }
    if (g_fail) printf("\n%d CHECK(S) FAILED\n", g_fail);
    else printf("\nALL CHECKS PASSED\n");
    return g_fail ? 1 : 0;
}
