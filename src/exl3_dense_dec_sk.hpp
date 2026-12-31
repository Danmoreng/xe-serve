// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Split-K EXL3 mul1 dense decode (M = 1..16), shared by every engine with EXL3 dense projections.
//
// exl3_mul1_dense_dec_b* runs one 512-lane work-group per 128 output columns. A narrow projection (k_proj / v_proj,
// shared-expert gate / up, DeepSeek-V4.1 wkv / wq_a / wo_a) then fills only 4..15 work-groups and leaves most Xe cores
// idle. exl3_mul1_dense_dec_sk_b* splits the 128-row K blocks of each column tile over `sk` work-groups and writes FP32
// partials [sk, M, N]; exl3_mul1_dense_dec_sk_reduce_bf16 adds them in the fixed order 0..sk-1, then applies H8 + svh.
//
// sk depends only on (N, K), never on M: a row is computed by the same operations at M = 1 and inside any verify batch
// of up to 16 rows, so speculative decoding keeps ndiff = 0. Against the single-pass kernel only the FP32 summation
// order of the K blocks differs. XE_EXL3_NO_SK=1 (exact string) restores the single-pass kernel everywhere.

#include "exl3_dense_prefill.hpp"
#include "l0_runtime.hpp"
#include "qwen4_exl3.hpp"

#include <array>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace xe2 {

// Work-groups per column tile (1 = single-pass kernel). `target_wgs` is 2 per Xe core (a 512-lane 128-GRF work-group
// fills half an Xe core). A grid below one work-group per Xe core takes the widest split, 8; so does a grid below two
// per Xe core with at least 32 K blocks to split; anything else stays single-pass. Measured on B70 over 21 projection
// shapes (tests/test_exl3_dec_sk_gpu.cpp): the widest split is within 11% of the best split everywhere, and the
// half-full grids with short K (N = 4096 at K = 1280 / 2048, N = 5120 at K = 2304) gain under 7%, not worth the
// reduce launch. On 8-12 Xe-core iGPUs (target_wgs <= 24, LPDDR5X UMA), pick the smallest power-of-two split that
// fills target_wgs instead of always splitting 8x, avoiding excess wave count and FP32 partial-sum bandwidth.
// A K-split slice needs at least 4 blocks of 128 (one per in-work-group K lane), so sk is halved until 4 * sk <= K / 128.
constexpr int exl3_dec_sk_split(int N, int K, int target_wgs) noexcept {
    const int n_wg = (N + 127) / 128;
    const int n_blk = K / 128;
    const bool split = 2 * n_wg < target_wgs || (n_wg < target_wgs && n_blk >= 32);
    int sk = 1;
    if (split) {
        sk = 8;
        if (target_wgs <= 24) {
            sk = 2;
            while (sk < 8 && n_wg * sk < target_wgs) sk <<= 1;
        }
    }
    while (sk > 1 && 4 * sk > n_blk) sk >>= 1;
    return sk;
}

constexpr size_t exl3_dec_sk_part_bytes(int sk, int M, int N) noexcept {
    return static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
}

// Largest partial buffer at M <= 16: sk > 1 only while n_wg < target_wgs, so N < target_wgs * 128 and sk <= 8.
constexpr size_t exl3_dec_sk_max_part_bytes(int target_wgs) noexcept {
    return exl3_dec_sk_part_bytes(8, 16, target_wgs * 128);
}

inline constexpr int kExl3AsumPartStride = 64;

// Number of 1-subgroup work-groups per (row, proj) for exl3_pair_rot_asum_mwg.
// Depends only on K (never on M), keeping M=1 and verify M=2..16 bitwise identical (ndiff = 0).
inline int exl3_rot_asum_n_part(int K) noexcept {
    const int n_blk = K / 128;
    if (n_blk <= 0) return 1;
    if (const char* raw = std::getenv("XE_EXL3_ASUM_PARTS")) {
        const int v = std::atoi(raw);
        if (v >= 1 && v <= kExl3AsumPartStride) return (v < n_blk) ? v : n_blk;
    }
    return (n_blk < 48) ? n_blk : 48;
}

struct Exl3DecSk {
    Exl3DpKernels prefill{};
    void* strip = nullptr;
    ze_kernel_handle_t pair_dec = nullptr;
    ze_kernel_handle_t pair_dec_ks2 = nullptr;                     // optional: exl3_pair_dec_b10_ks2
    ze_kernel_handle_t pair_rot = nullptr, pair_sk = nullptr, pair_reduce = nullptr;
    ze_kernel_handle_t pair_rot_asum = nullptr, pair_rot_asum_mwg = nullptr, pair_dec_b8 = nullptr;
    ze_kernel_handle_t silu_rot_asum_mwg = nullptr, pair_sk_reduce = nullptr;
    ze_kernel_handle_t pair_sk_rot_b8 = nullptr, sh_sk_silu_down_b8 = nullptr;
    ze_kernel_handle_t lmhead_b12_ha = nullptr, sk_b8_ha = nullptr;
    ze_kernel_handle_t pair_dec_b10_m16 = nullptr, sk_b10_ha = nullptr;
    ze_kernel_handle_t pair_dec_b12_m16 = nullptr, sk_b12_ha = nullptr;
    ze_kernel_handle_t quad_rot_asum_mwg = nullptr;
    ze_kernel_handle_t quad_dec_b6 = nullptr, quad_dec_b8 = nullptr, quad_dec_b10 = nullptr;
    void* pair_asum = nullptr;                                     // [4, 64, 64] FP32 partial row sums (64 KiB)
    bool pair_b8_enabled = false;
    bool quad_enabled = false;
    bool sh_b8_fused_enabled = false;
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> pass1{};  // exl3_mul1_dense_dec_sk_b4 .. b16
    ze_kernel_handle_t pass1_b2 = nullptr;                         // exl3_mul1_dense_dec_sk_b2 (DeepSeek-V4.1 1.0 bpw)
    ze_kernel_handle_t pass1_b3 = nullptr;                         // exl3_mul1_dense_dec_sk_b3 (DeepSeek-V4.1 1.5 bpw)
    ze_kernel_handle_t reduce = nullptr;                           // exl3_mul1_dense_dec_sk_reduce_bf16
    ze_kernel_handle_t reduce_f32 = nullptr;                       // exl3_mul1_dense_dec_sk_reduce_f32
    void* part = nullptr;                                          // exl3_dec_sk_max_part_bytes(target_wgs) device scratch
    int target_wgs = 64;                                           // 2 x Xe cores of the device
    bool enabled = false;
};

inline bool exl3_dec_sk_env_disabled() {
    const char* e = std::getenv("XE_EXL3_NO_SK");
    return e != nullptr && std::string(e) == "1";
}

// Loads the Split-K kernels from the 128-GRF module qwen4_exl3_decode128 and allocates the partial scratch. With
// XE_EXL3_NO_SK=1 nothing is loaded or allocated and every launch takes the single-pass kernel.
inline Exl3DecSk exl3_dec_sk_load(L0Runtime& l0, ze_module_handle_t mod_decode128) {
    Exl3DecSk s;
    if (exl3_dec_sk_env_disabled()) return s;
    // Older packs still support the original per-part path.
    s.pair_dec = l0.try_get_kernel(mod_decode128, "exl3_pair_dec_b10");
    const char* no_ks2 = std::getenv("XE_EXL3_NO_PAIR_KS2");
    if (no_ks2 == nullptr || std::string(no_ks2) != "1")
        s.pair_dec_ks2 = l0.try_get_kernel(mod_decode128, "exl3_pair_dec_b10_ks2");
    s.pair_rot = l0.try_get_kernel(mod_decode128, "exl3_pair_rot");
    // Only pre-flattening packs export this six-argument ABI.
    constexpr const char* legacy_pair_sk = "exl3_pair_sk_b10";
    s.pair_sk = l0.try_get_kernel(mod_decode128, legacy_pair_sk);
    s.pair_reduce = l0.try_get_kernel(mod_decode128, "exl3_pair_reduce");
    s.pair_rot_asum = l0.try_get_kernel(mod_decode128, "exl3_pair_rot_asum");
    s.pair_rot_asum_mwg = l0.try_get_kernel(mod_decode128, "exl3_pair_rot_asum_mwg");
    s.silu_rot_asum_mwg = l0.try_get_kernel(mod_decode128, "exl3_silu_mul_rot_asum_mwg");
    s.pair_dec_b8 = l0.try_get_kernel(mod_decode128, "exl3_pair_dec_b8");
    s.pair_sk_rot_b8 = l0.try_get_kernel(mod_decode128, "exl3_pair_sk_rot_b8");
    s.pair_sk_reduce = l0.try_get_kernel(mod_decode128, "exl3_pair_sk_reduce_bf16");
    s.sh_sk_silu_down_b8 = l0.try_get_kernel(mod_decode128, "exl3_sh_sk_silu_down_b8");
    s.lmhead_b12_ha = l0.try_get_kernel(mod_decode128, "exl3_mul1_lmhead_dec_b12_ha");
    s.sk_b8_ha = l0.try_get_kernel(mod_decode128, "exl3_mul1_dense_dec_sk_b8_ha");
    s.pair_dec_b10_m16 = l0.try_get_kernel(mod_decode128, "exl3_pair_dec_b10_m16");
    s.sk_b10_ha = l0.try_get_kernel(mod_decode128, "exl3_mul1_dense_dec_sk_b10_ha");
    s.pair_dec_b12_m16 = l0.try_get_kernel(mod_decode128, "exl3_pair_dec_b12_m16");
    s.sk_b12_ha = l0.try_get_kernel(mod_decode128, "exl3_mul1_dense_dec_sk_b12_ha");
    s.quad_rot_asum_mwg = l0.try_get_kernel(mod_decode128, "exl3_quad_rot_asum_mwg");
    s.quad_dec_b6 = l0.try_get_kernel(mod_decode128, "exl3_quad_dec_b6");
    s.quad_dec_b8 = l0.try_get_kernel(mod_decode128, "exl3_quad_dec_b8");
    s.quad_dec_b10 = l0.try_get_kernel(mod_decode128, "exl3_quad_dec_b10");
    const char* no_pair_b8 = std::getenv("XE_EXL3_NO_PAIR_B8");
    const bool disable_pair_b8 = (no_pair_b8 != nullptr && std::string(no_pair_b8) == "1");
    const char* no_quad = std::getenv("XE_EXL3_NO_QUAD");
    const bool disable_quad = (no_quad != nullptr && std::string(no_quad) == "1");
    const bool need_asum = (!disable_pair_b8 && s.pair_rot_asum != nullptr && s.pair_rot_asum_mwg != nullptr && s.pair_dec_b8 != nullptr) ||
                           (!disable_quad && s.quad_rot_asum_mwg != nullptr && (s.quad_dec_b6 || s.quad_dec_b8 || s.quad_dec_b10));
    if (need_asum) {
        s.pair_asum = l0.alloc_device(4u * 64u * (size_t)kExl3AsumPartStride * sizeof(float), 64);
    }
    if (!disable_pair_b8 && s.pair_rot_asum != nullptr && s.pair_rot_asum_mwg != nullptr && s.pair_dec_b8 != nullptr && s.pair_asum != nullptr) {
        s.pair_b8_enabled = true;
    }
    s.quad_enabled = !disable_quad && s.quad_rot_asum_mwg != nullptr && s.pair_asum != nullptr &&
                     (s.quad_dec_b6 != nullptr || s.quad_dec_b8 != nullptr || s.quad_dec_b10 != nullptr);
    const char* no_sh_fuse = std::getenv("XE_NO_EXL3_SH_FUSE");
    const bool disable_sh_fuse = (no_sh_fuse != nullptr && std::string(no_sh_fuse) == "1");
    s.sh_b8_fused_enabled = !disable_sh_fuse && s.pair_sk_rot_b8 != nullptr && s.sh_sk_silu_down_b8 != nullptr;
    for (size_t i = 0; i < s.pass1.size(); ++i) {
        const std::string nm = "exl3_mul1_dense_dec_sk_b" + std::to_string(kExl3AllBits2[i]);
        s.pass1[i] = l0.get_kernel(mod_decode128, nm);
    }
    s.pass1_b2 = l0.get_kernel(mod_decode128, "exl3_mul1_dense_dec_sk_b2");
    s.pass1_b3 = l0.get_kernel(mod_decode128, "exl3_mul1_dense_dec_sk_b3");
    s.reduce = l0.get_kernel(mod_decode128, "exl3_mul1_dense_dec_sk_reduce_bf16");
    s.reduce_f32 = l0.get_kernel(mod_decode128, "exl3_mul1_dense_dec_sk_reduce_f32");
    ze_device_properties_t props{};
    props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
    if (zeDeviceGetProperties(l0.device_, &props) != ZE_RESULT_SUCCESS || props.numSlices == 0 ||
        props.numSubslicesPerSlice == 0) {
        throw std::runtime_error("Fail-closed: exl3_dec_sk_load cannot read the Xe core count");
    }
    s.target_wgs = 2 * static_cast<int>(props.numSlices * props.numSubslicesPerSlice);
    s.part = l0.alloc_device(exl3_dec_sk_max_part_bytes(s.target_wgs), 64);
    s.enabled = true;
    return s;
}

// exl3_pair_dec_b10 runs 32 subgroups per 128-column tile and the device holds target_wgs such work-groups at 128 GRF.
// True when that grid needs a partial extra wave but the 16-subgroup exl3_pair_dec_b10_ks2 grid fits in one.
constexpr bool exl3_pair_ks2_fits(int width, int target_wgs) noexcept {
    const int tiles = width / 128;
    return tiles > target_wgs && tiles <= 2 * target_wgs && tiles % target_wgs != 0;
}

// Two adjacent 5-bit projections, each with its own rotation and unchanged Split-K order.
// M=1 has contiguous output halves. Keep verify batches on the original strided path.
inline bool exl3_dec_pair_m1(L0Runtime& l0, const Exl3DecSk& s, const Q4Exl3Part& a, const Q4Exl3Part& b,
                            const void* x, void* out, int width) {
    if (!s.enabled || !s.pair_rot) return false;
    const int N = a.N, K = a.K;
    if (a.bits2 != 10 || b.bits2 != 10 || b.N <= 0 || b.N % 128 || b.K != K || N <= 0 || K <= 0 ||
        N % 128 || K % 128 || a.col_offset != 0 || b.col_offset != N || width != N + b.N) return false;
    const int sk = exl3_dec_sk_split(N, K, s.target_wgs);
    if (sk == 1) {
        if (!s.pair_dec || exl3_dec_sk_split(b.N, K, s.target_wgs) != 1) return false;
    } else if (b.N != N || (!s.pair_dec && !s.pair_sk) || !s.pair_reduce) return false;
    // M=1 leaves room for both rotated inputs after the two FP32 partial planes.
    const size_t bytes = sk == 1 ? 0 : exl3_dec_sk_part_bytes(sk, 2, N);
    if (bytes + 2 * size_t(K) * sizeof(uint16_t) > exl3_dec_sk_max_part_bytes(s.target_wgs)) return false;
    void* rotated = static_cast<char*>(s.part) + bytes;
    l0.launch(s.pair_rot, K / 128, 1, 2, 16, 1, 1, x, a.suh, b.suh, rotated, K);
    if (sk == 1 && s.pair_dec_ks2 && exl3_pair_ks2_fits(width, s.target_wgs)) {
        l0.launch(s.pair_dec_ks2, width / 128, 1, 1, 256, 1, 1, rotated, a.w_pack, b.w_pack, a.svh, b.svh, out, N, b.N, K);
        return true;
    }
    if (s.pair_dec) {
        l0.launch(s.pair_dec, width / 128, sk, 1, 512, 1, 1, rotated, a.w_pack, b.w_pack, s.part,
                  a.svh, b.svh, out, N, b.N, K);
        if (sk == 1) return true;
    } else {
        l0.launch(s.pair_sk, N / 128, sk, 2, 512, 1, 1, rotated, a.w_pack, b.w_pack, s.part, N, K);
    }
    l0.launch(s.pair_reduce, N / 128, 1, 2, 128, 1, 1, s.part, a.svh, b.svh, out, N, sk);
    return true;
}

// Single-pass wave-filling EXL3 b8 (4.0 bpw) launcher for 1, 2, or 3 projections sharing input X[M, K],
// M = 1..16. Uses multi-WG exl3_pair_rot_asum_mwg + hoisted Asum_part[3, M, 64] + sequentialized B0/B1 DPAS
// tiles with zero Split-K partial traffic and strict M-invariance (ndiff = 0). When cat_out is true, outputs
// share row pitch a.N + b->N + c->N (concatenated output, zero d2d_2d copies). XE_EXL3_NO_PAIR_B8=1 disables.
inline bool exl3_pair_b8_launch(L0Runtime& l0, const Exl3DecSk& s, const Q4Exl3Part& a, const Q4Exl3Part* b,
                                const void* x, void* a_f16, size_t a_f16_bytes, void* out_a, void* out_b,
                                int M, int apply_h128 = 1, bool cat_out = false,
                                const Q4Exl3Part* c = nullptr, void* out_c = nullptr) {
    if (!s.pair_b8_enabled || s.pair_rot_asum_mwg == nullptr || M < 1 || M > 16 || a_f16 == nullptr) return false;
    if (a.bits2 != 8 || a.K <= 0 || (a.K % 128) != 0 || a.N <= 0 || (a.N % 128) != 0) return false;
    const bool has_b = (b != nullptr);
    const bool has_c = (c != nullptr);
    if (has_c && !has_b) return false;
    if (has_b) {
        if (b->bits2 != 8 || b->K != a.K || b->N <= 0 || (b->N % 128) != 0 || out_b == nullptr) return false;
    } else {
        // Only bypass Split-K for single projections that already fill >= 75% of the GPU wave budget.
        if ((a.N / 128) * 4 < s.target_wgs * 3) return false;
    }
    if (has_c) {
        if (c->bits2 != 8 || c->K != a.K || c->N <= 0 || (c->N % 128) != 0 || out_c == nullptr) return false;
    }
    const size_t n_proj = has_c ? 3u : (has_b ? 2u : 1u);
    if (n_proj * (size_t)M * (size_t)a.K * sizeof(uint16_t) > a_f16_bytes) return false;
    const void* suh1 = has_b ? b->suh    : a.suh;
    const void* suh2 = has_c ? c->suh    : a.suh;
    const void* w1   = has_b ? b->w_pack : a.w_pack;
    const void* w2   = has_c ? c->w_pack : a.w_pack;
    const void* svh1 = has_b ? b->svh    : a.svh;
    const void* svh2 = has_c ? c->svh    : a.svh;
    void*       o1   = has_b ? out_b     : out_a;
    void*       o2   = has_c ? out_c     : out_a;
    const int   n1   = has_b ? b->N      : 0;
    const int   n2   = has_c ? c->N      : 0;
    const int n_part = exl3_rot_asum_n_part(a.K);
    l0.launch(s.pair_rot_asum_mwg, (uint32_t)n_part, (uint32_t)M, (uint32_t)n_proj, 16u, 1u, 1u,
              x, a.suh, suh1, suh2, a_f16, s.pair_asum, M, a.K);
    l0.launch(s.pair_dec_b8, (uint32_t)((a.N + n1 + n2) / 128), 1u, 1u, 512u, 1u, 1u,
              a_f16, s.pair_asum, a.w_pack, w1, w2, a.svh, svh1, svh2, out_a, o1, o2,
              M, a.N, n1, n2, a.K, apply_h128, (has_b && cat_out) ? 1 : 0, n_part);
    return true;
}

// Fused SwiGLU (silu(g) * u) + EXL3 b8 down_proj for M=1..16 (eliminates separate silu_mul launch & d_mlp_act R/W).
inline bool exl3_silu_down_b8_launch(L0Runtime& l0, const Exl3DecSk& s, const Q4Exl3Part& down,
                                     const void* g_bf16, const void* u_bf16,
                                     void* a_f16, size_t a_f16_bytes, void* out, int M, int apply_h128 = 1) {
    if (!s.pair_b8_enabled || s.silu_rot_asum_mwg == nullptr || M < 1 || M > 16 || a_f16 == nullptr) return false;
    if (down.bits2 != 8 || down.K <= 0 || (down.K % 128) != 0 || down.N <= 0 || (down.N % 128) != 0) return false;
    if ((down.N / 128) * 4 < s.target_wgs * 3) return false;
    if ((size_t)M * (size_t)down.K * sizeof(uint16_t) > a_f16_bytes) return false;
    const int n_part = exl3_rot_asum_n_part(down.K);
    l0.launch(s.silu_rot_asum_mwg, (uint32_t)n_part, (uint32_t)M, 1u, 16u, 1u, 1u,
              g_bf16, u_bf16, down.suh, a_f16, s.pair_asum, M, down.K);
    l0.launch(s.pair_dec_b8, (uint32_t)(down.N / 128), 1u, 1u, 512u, 1u, 1u,
              a_f16, s.pair_asum, down.w_pack, down.w_pack, down.w_pack,
              down.svh, down.svh, down.svh, out, out, out,
              M, down.N, 0, 0, down.K, apply_h128, 0, n_part);
    return true;
}

// Split-K factor for exl3_pair_sk_rot_b8 (2 equal-shape narrow b8 projections, e.g. TP=2 shared_expert).
// Returns 0 when not eligible (falls back to the standard paired + silu + down path).
inline int exl3_sh_b8_sk(int N, int K, int target_wgs) noexcept {
    const int n_tiles = 2 * ((N + 127) / 128);
    const int n_blk = K / 128;
    if (N <= 0 || (N % 128) != 0 || n_blk < 8 || n_tiles * 2 >= target_wgs) return 0;
    int sk = n_blk / 4;
    if (sk > 8) sk = 8;
    while (sk > 1 && n_tiles * sk > target_wgs) --sk;
    return (sk >= 2) ? sk : 0;
}

// Fused paired Split-K EXL3 b8 for 2 narrow equal-shape projections (e.g. k_proj + v_proj), M=1..16.
// Replaces 6 launches (2x in_f16 + 2x sk_b8 + 2x reduce) with 2 launches (pair_sk_rot_b8 + pair_sk_reduce).
inline bool exl3_pair_kv_sk_b8_launch(L0Runtime& l0, const Exl3DecSk& s,
                                      const Q4Exl3Part& a, const Q4Exl3Part& b,
                                      const void* x, void* out_a, void* out_b, int M, int apply_h128 = 1) {
    if (!s.enabled || s.pair_sk_rot_b8 == nullptr || s.pair_sk_reduce == nullptr || s.part == nullptr) return false;
    if (M < 1 || M > 16 || a.bits2 != 8 || b.bits2 != 8) return false;
    const int N = a.N, K = a.K;
    if (b.N != N || b.K != K || N <= 0 || (N % 128) != 0 || K <= 0 || (K % 128) != 0) return false;
    const int sk = exl3_sh_b8_sk(N, K, s.target_wgs);
    if (sk < 2) return false;
    if (2u * exl3_dec_sk_part_bytes(sk, M, N) > exl3_dec_sk_max_part_bytes(s.target_wgs)) return false;
    l0.launch(s.pair_sk_rot_b8, (uint32_t)((2 * N) / 128), (uint32_t)sk, 1u, 512u, 1u, 1u,
              x, a.suh, b.suh, a.w_pack, b.w_pack, s.part, M, N, K, apply_h128);
    l0.launch(s.pair_sk_reduce, (uint32_t)(N / 128), (uint32_t)M, 2u, 128u, 1u, 1u,
              s.part, a.svh, b.svh, out_a, out_b, M, N, sk, apply_h128);
    return true;
}

// 3-load hoisted-Asum EXL3 b10 (5.0 bpw) launcher for 1, 2, or 3 projections sharing input X[M, K], M=1..16.
// Automatically uses single-pass exl3_pair_dec_b10_m16 when wave fill >= 75% (or multi-proj) and sk_b10_ha otherwise.
inline bool exl3_b10_ha_launch(L0Runtime& l0, const Exl3DecSk& s, const Q4Exl3Part& a, const Q4Exl3Part* b,
                               const void* x, void* a_f16, size_t a_f16_bytes, void* out_a, void* out_b,
                               int M, int apply_h128 = 1,
                               const Q4Exl3Part* c = nullptr, void* out_c = nullptr,
                               int sk_override = 0, bool cat_out = false) {
    if (!s.pair_b8_enabled || s.pair_rot_asum_mwg == nullptr || s.pair_asum == nullptr || a_f16 == nullptr) return false;
    if (M < 1 || M > 16 || a.bits2 != 10 || a.K <= 0 || (a.K % 128) != 0 || a.N <= 0 || (a.N % 128) != 0) return false;
    const bool has_b = (b != nullptr);
    const bool has_c = (c != nullptr);
    if (has_c && !has_b) return false;
    if (has_b) {
        if (b->bits2 != 10 || b->K != a.K || b->N <= 0 || (b->N % 128) != 0 || out_b == nullptr) return false;
        if (has_c && (c->bits2 != 10 || c->K != a.K || c->N <= 0 || (c->N % 128) != 0 || out_c == nullptr)) return false;
        if (s.pair_dec_b10_m16 == nullptr) return false;
        const size_t n_proj = has_c ? 3u : 2u;
        if (n_proj * (size_t)M * (size_t)a.K * sizeof(uint16_t) > a_f16_bytes) return false;
        const int n_part = exl3_rot_asum_n_part(a.K);
        const void* suh2 = has_c ? c->suh : a.suh;
        const void* w2   = has_c ? c->w_pack : a.w_pack;
        const void* svh2 = has_c ? c->svh : a.svh;
        void*       o2   = has_c ? out_c : out_a;
        const int   n2   = has_c ? c->N : 0;
        l0.launch(s.pair_rot_asum_mwg, (uint32_t)n_part, (uint32_t)M, (uint32_t)n_proj, 16u, 1u, 1u,
                  x, a.suh, b->suh, suh2, a_f16, s.pair_asum, M, a.K);
        l0.launch(s.pair_dec_b10_m16, (uint32_t)((a.N + b->N + n2) / 128), 1u, 1u, 512u, 1u, 1u,
                  a_f16, s.pair_asum, a.w_pack, b->w_pack, w2,
                  a.svh, b->svh, svh2, out_a, out_b, o2,
                  M, a.N, b->N, n2, a.K, apply_h128, cat_out ? 1 : 0, n_part);
        return true;
    }
    if ((size_t)M * (size_t)a.K * sizeof(uint16_t) > a_f16_bytes) return false;
    const int n_part = exl3_rot_asum_n_part(a.K);
    const int sk = (sk_override > 0) ? sk_override : (s.enabled ? exl3_dec_sk_split(a.N, a.K, s.target_wgs) : 1);
    if (sk > 1) {
        if (s.sk_b10_ha == nullptr || s.reduce == nullptr || s.part == nullptr ||
            exl3_dec_sk_part_bytes(sk, M, a.N) > exl3_dec_sk_max_part_bytes(s.target_wgs)) return false;
        l0.launch(s.pair_rot_asum_mwg, (uint32_t)n_part, (uint32_t)M, 1u, 16u, 1u, 1u,
                  x, a.suh, a.suh, a.suh, a_f16, s.pair_asum, M, a.K);
        l0.launch(s.sk_b10_ha, (uint32_t)(a.N / 128), (uint32_t)sk, 1u, 512u, 1u, 1u,
                  a_f16, s.pair_asum, a.w_pack, s.part, M, a.N, a.K, apply_h128, n_part);
        l0.launch(s.reduce, (uint32_t)(a.N / 128), (uint32_t)M, 1u, 128u, 1u, 1u,
                  s.part, a.svh, out_a, M, a.N, sk, apply_h128);
        return true;
    }
    if (s.pair_dec_b10_m16 == nullptr) return false;
    l0.launch(s.pair_rot_asum_mwg, (uint32_t)n_part, (uint32_t)M, 1u, 16u, 1u, 1u,
              x, a.suh, a.suh, a.suh, a_f16, s.pair_asum, M, a.K);
    l0.launch(s.pair_dec_b10_m16, (uint32_t)(a.N / 128), 1u, 1u, 512u, 1u, 1u,
              a_f16, s.pair_asum, a.w_pack, a.w_pack, a.w_pack,
              a.svh, a.svh, a.svh, out_a, out_a, out_a,
              M, a.N, 0, 0, a.K, apply_h128, 0, n_part);
    return true;
}

// Single-projection EXL3 b10 (5.0 bpw) launcher when `a_f16` and `s.pair_asum` have already been populated
// by a fused producer (e.g. exl3_silu_mul_rot_asum_mwg) with `n_part` slices.
inline bool exl3_b10_ha_launch_prerot(L0Runtime& l0, const Exl3DecSk& s, const Q4Exl3Part& a,
                                      const void* a_f16, void* out_a, int M, int n_part,
                                      int apply_h128 = 1, int sk_override = 0) {
    if (!s.pair_b8_enabled || s.pair_asum == nullptr || a_f16 == nullptr) return false;
    if (M < 1 || M > 16 || n_part < 1 || n_part > kExl3AsumPartStride) return false;
    if (a.bits2 != 10 || a.K <= 0 || (a.K % 128) != 0 || a.N <= 0 || (a.N % 128) != 0) return false;
    const int sk = (sk_override > 0) ? sk_override : (s.enabled ? exl3_dec_sk_split(a.N, a.K, s.target_wgs) : 1);
    if (sk > 1) {
        if (s.sk_b10_ha == nullptr || s.reduce == nullptr || s.part == nullptr ||
            exl3_dec_sk_part_bytes(sk, M, a.N) > exl3_dec_sk_max_part_bytes(s.target_wgs)) return false;
        l0.launch(s.sk_b10_ha, (uint32_t)(a.N / 128), (uint32_t)sk, 1u, 512u, 1u, 1u,
                  a_f16, s.pair_asum, a.w_pack, s.part, M, a.N, a.K, apply_h128, n_part);
        l0.launch(s.reduce, (uint32_t)(a.N / 128), (uint32_t)M, 1u, 128u, 1u, 1u,
                  s.part, a.svh, out_a, M, a.N, sk, apply_h128);
        return true;
    }
    if (s.pair_dec_b10_m16 == nullptr) return false;
    l0.launch(s.pair_dec_b10_m16, (uint32_t)(a.N / 128), 1u, 1u, 512u, 1u, 1u,
              a_f16, s.pair_asum, a.w_pack, a.w_pack, a.w_pack,
              a.svh, a.svh, a.svh, out_a, out_a, out_a,
              M, a.N, 0, 0, a.K, apply_h128, 0, n_part);
    return true;
}

// Fused SwiGLU (silu(g) * u) + EXL3 b10 (5.0 bpw) down_proj for M=1..16 (eliminates separate silu_mul launch).
inline bool exl3_silu_down_b10_launch(L0Runtime& l0, const Exl3DecSk& s, const Q4Exl3Part& down,
                                      const void* g_bf16, const void* u_bf16,
                                      void* a_f16, size_t a_f16_bytes, void* out, int M,
                                      int apply_h128 = 1, int sk_override = 0) {
    if (!s.pair_b8_enabled || s.silu_rot_asum_mwg == nullptr || s.pair_asum == nullptr || a_f16 == nullptr) return false;
    if (M < 1 || M > 16 || down.bits2 != 10 || down.K <= 0 || (down.K % 128) != 0 ||
        down.N <= 0 || (down.N % 128) != 0) return false;
    if ((size_t)M * (size_t)down.K * sizeof(uint16_t) > a_f16_bytes) return false;
    const int sk = (sk_override > 0) ? sk_override : (s.enabled ? exl3_dec_sk_split(down.N, down.K, s.target_wgs) : 1);
    if (sk > 1) {
        if (s.sk_b10_ha == nullptr || s.reduce == nullptr || s.part == nullptr ||
            exl3_dec_sk_part_bytes(sk, M, down.N) > exl3_dec_sk_max_part_bytes(s.target_wgs)) return false;
    } else if (s.pair_dec_b10_m16 == nullptr) {
        return false;
    }
    const int n_part = exl3_rot_asum_n_part(down.K);
    l0.launch(s.silu_rot_asum_mwg, (uint32_t)n_part, (uint32_t)M, 1u, 16u, 1u, 1u,
              g_bf16, u_bf16, down.suh, a_f16, s.pair_asum, M, down.K);
    return exl3_b10_ha_launch_prerot(l0, s, down, a_f16, out, M, n_part, apply_h128, sk);
}

// 3-load hoisted-Asum EXL3 b12 (6.0 bpw) launcher for 1, 2, or 3 projections sharing input X[M, K], M=1..16.
// Automatically uses single-pass exl3_pair_dec_b12_m16 for multi-proj or full-wave single-proj, and sk_b12_ha otherwise.
inline bool exl3_b12_ha_launch(L0Runtime& l0, const Exl3DecSk& s, const Q4Exl3Part& a, const Q4Exl3Part* b,
                               const void* x, void* a_f16, size_t a_f16_bytes, void* out_a, void* out_b,
                               int M, int apply_h128 = 1,
                               const Q4Exl3Part* c = nullptr, void* out_c = nullptr,
                               int sk_override = 0, bool cat_out = false) {
    if (!s.pair_b8_enabled || s.pair_rot_asum_mwg == nullptr || s.pair_asum == nullptr || a_f16 == nullptr) return false;
    if (M < 1 || M > 16 || a.bits2 != 12 || a.K <= 0 || (a.K % 128) != 0 || a.N <= 0 || (a.N % 128) != 0) return false;
    const bool has_b = (b != nullptr);
    const bool has_c = (c != nullptr);
    if (has_c && !has_b) return false;
    if (has_b) {
        if (b->bits2 != 12 || b->K != a.K || b->N <= 0 || (b->N % 128) != 0 || out_b == nullptr) return false;
        if (has_c && (c->bits2 != 12 || c->K != a.K || c->N <= 0 || (c->N % 128) != 0 || out_c == nullptr)) return false;
        if (s.pair_dec_b12_m16 == nullptr) return false;
        const size_t n_proj = has_c ? 3u : 2u;
        if (n_proj * (size_t)M * (size_t)a.K * sizeof(uint16_t) > a_f16_bytes) return false;
        const int n_part = exl3_rot_asum_n_part(a.K);
        const void* suh2 = has_c ? c->suh : a.suh;
        const void* w2   = has_c ? c->w_pack : a.w_pack;
        const void* svh2 = has_c ? c->svh : a.svh;
        void*       o2   = has_c ? out_c : out_a;
        const int   n2   = has_c ? c->N : 0;
        l0.launch(s.pair_rot_asum_mwg, (uint32_t)n_part, (uint32_t)M, (uint32_t)n_proj, 16u, 1u, 1u,
                  x, a.suh, b->suh, suh2, a_f16, s.pair_asum, M, a.K);
        l0.launch(s.pair_dec_b12_m16, (uint32_t)((a.N + b->N + n2) / 128), 1u, 1u, 512u, 1u, 1u,
                  a_f16, s.pair_asum, a.w_pack, b->w_pack, w2,
                  a.svh, b->svh, svh2, out_a, out_b, o2,
                  M, a.N, b->N, n2, a.K, apply_h128, cat_out ? 1 : 0, n_part);
        return true;
    }
    if ((size_t)M * (size_t)a.K * sizeof(uint16_t) > a_f16_bytes) return false;
    const int n_part = exl3_rot_asum_n_part(a.K);
    const int sk = (sk_override > 0) ? sk_override : (s.enabled ? exl3_dec_sk_split(a.N, a.K, s.target_wgs) : 1);
    if (sk > 1) {
        if (s.sk_b12_ha == nullptr || s.reduce == nullptr || s.part == nullptr ||
            exl3_dec_sk_part_bytes(sk, M, a.N) > exl3_dec_sk_max_part_bytes(s.target_wgs)) return false;
        l0.launch(s.pair_rot_asum_mwg, (uint32_t)n_part, (uint32_t)M, 1u, 16u, 1u, 1u,
                  x, a.suh, a.suh, a.suh, a_f16, s.pair_asum, M, a.K);
        l0.launch(s.sk_b12_ha, (uint32_t)(a.N / 128), (uint32_t)sk, 1u, 512u, 1u, 1u,
                  a_f16, s.pair_asum, a.w_pack, s.part, M, a.N, a.K, apply_h128, n_part);
        l0.launch(s.reduce, (uint32_t)(a.N / 128), (uint32_t)M, 1u, 128u, 1u, 1u,
                  s.part, a.svh, out_a, M, a.N, sk, apply_h128);
        return true;
    }
    if (s.pair_dec_b12_m16 == nullptr) return false;
    l0.launch(s.pair_rot_asum_mwg, (uint32_t)n_part, (uint32_t)M, 1u, 16u, 1u, 1u,
              x, a.suh, a.suh, a.suh, a_f16, s.pair_asum, M, a.K);
    l0.launch(s.pair_dec_b12_m16, (uint32_t)(a.N / 128), 1u, 1u, 512u, 1u, 1u,
              a_f16, s.pair_asum, a.w_pack, a.w_pack, a.w_pack,
              a.svh, a.svh, a.svh, out_a, out_a, out_a,
              M, a.N, 0, 0, a.K, apply_h128, 0, n_part);
    return true;
}

// Single-projection EXL3 b12 (6.0 bpw) launcher when `a_f16` and `s.pair_asum` have already been populated
// by a fused producer (e.g. exl3_silu_mul_rot_asum_mwg or hy41_moe_accum_rot_asum_f16) with `n_part` slices.
inline bool exl3_b12_ha_launch_prerot(L0Runtime& l0, const Exl3DecSk& s, const Q4Exl3Part& a,
                                      const void* a_f16, void* out_a, int M, int n_part,
                                      int apply_h128 = 1, int sk_override = 0) {
    if (!s.pair_b8_enabled || s.pair_asum == nullptr || a_f16 == nullptr) return false;
    if (M < 1 || M > 16 || n_part < 1 || n_part > kExl3AsumPartStride) return false;
    if (a.bits2 != 12 || a.K <= 0 || (a.K % 128) != 0 || a.N <= 0 || (a.N % 128) != 0) return false;
    const int sk = (sk_override > 0) ? sk_override : (s.enabled ? exl3_dec_sk_split(a.N, a.K, s.target_wgs) : 1);
    if (sk > 1) {
        if (s.sk_b12_ha == nullptr || s.reduce == nullptr || s.part == nullptr ||
            exl3_dec_sk_part_bytes(sk, M, a.N) > exl3_dec_sk_max_part_bytes(s.target_wgs)) return false;
        l0.launch(s.sk_b12_ha, (uint32_t)(a.N / 128), (uint32_t)sk, 1u, 512u, 1u, 1u,
                  a_f16, s.pair_asum, a.w_pack, s.part, M, a.N, a.K, apply_h128, n_part);
        l0.launch(s.reduce, (uint32_t)(a.N / 128), (uint32_t)M, 1u, 128u, 1u, 1u,
                  s.part, a.svh, out_a, M, a.N, sk, apply_h128);
        return true;
    }
    if (s.pair_dec_b12_m16 == nullptr) return false;
    l0.launch(s.pair_dec_b12_m16, (uint32_t)(a.N / 128), 1u, 1u, 512u, 1u, 1u,
              a_f16, s.pair_asum, a.w_pack, a.w_pack, a.w_pack,
              a.svh, a.svh, a.svh, out_a, out_a, out_a,
              M, a.N, 0, 0, a.K, apply_h128, 0, n_part);
    return true;
}

// Fused SwiGLU (silu(g) * u) + EXL3 b12 (6.0 bpw) down_proj for M=1..16 (eliminates separate silu_mul launch).
inline bool exl3_silu_down_b12_launch(L0Runtime& l0, const Exl3DecSk& s, const Q4Exl3Part& down,
                                      const void* g_bf16, const void* u_bf16,
                                      void* a_f16, size_t a_f16_bytes, void* out, int M,
                                      int apply_h128 = 1, int sk_override = 0) {
    if (!s.pair_b8_enabled || s.silu_rot_asum_mwg == nullptr || s.pair_asum == nullptr || a_f16 == nullptr) return false;
    if (M < 1 || M > 16 || down.bits2 != 12 || down.K <= 0 || (down.K % 128) != 0 ||
        down.N <= 0 || (down.N % 128) != 0) return false;
    if ((size_t)M * (size_t)down.K * sizeof(uint16_t) > a_f16_bytes) return false;
    const int sk = (sk_override > 0) ? sk_override : (s.enabled ? exl3_dec_sk_split(down.N, down.K, s.target_wgs) : 1);
    if (sk > 1) {
        if (s.sk_b12_ha == nullptr || s.reduce == nullptr || s.part == nullptr ||
            exl3_dec_sk_part_bytes(sk, M, down.N) > exl3_dec_sk_max_part_bytes(s.target_wgs)) return false;
    } else if (s.pair_dec_b12_m16 == nullptr) {
        return false;
    }
    const int n_part = exl3_rot_asum_n_part(down.K);
    l0.launch(s.silu_rot_asum_mwg, (uint32_t)n_part, (uint32_t)M, 1u, 16u, 1u, 1u,
              g_bf16, u_bf16, down.suh, a_f16, s.pair_asum, M, down.K);
    return exl3_b12_ha_launch_prerot(l0, s, down, a_f16, out, M, n_part, apply_h128, sk);
}

// 2-launch fused EXL3 b8 SwiGLU shared-expert decode/verify (M = 1..16):
//   1. exl3_pair_sk_rot_b8:    fused input Suh+FWHT128 + paired Split-K gate/up -> FP32 Part[SK, 2, M, I]
//   2. exl3_sh_sk_silu_down_b8: Split-K reduce + H8 + Svh + silu*u + Suh_d + FWHT128 + down_proj b8 -> BF16 Out
// Strictly M-invariant (ndiff = 0), zero extra VRAM allocation (reuses s.part). XE_NO_EXL3_SH_FUSE=1 disables.
inline bool exl3_sh_fused_b8_launch(L0Runtime& l0, const Exl3DecSk& s,
                                    const Q4Exl3Part& gate, const Q4Exl3Part& up, const Q4Exl3Part& down,
                                    const void* x, void* out, int M, int apply_h128 = 1) {
    if (!s.enabled || !s.sh_b8_fused_enabled || s.part == nullptr || M < 1 || M > 16) return false;
    if (gate.bits2 != 8 || up.bits2 != 8 || down.bits2 != 8) return false;
    const int K = gate.K, I = gate.N, N = down.N;
    if (up.K != K || up.N != I || down.K != I) return false;
    if (K <= 0 || (K % 128) != 0 || I <= 0 || (I % 128) != 0 || I > 640 || N <= 0 || (N % 128) != 0) return false;
    if (gate.col_offset != 0 || up.col_offset != I || down.col_offset != 0) return false;
    const int sk = exl3_sh_b8_sk(I, K, s.target_wgs);
    if (sk < 2) return false;
    if (2u * exl3_dec_sk_part_bytes(sk, M, I) > exl3_dec_sk_max_part_bytes(s.target_wgs)) return false;
    const int n_ks = I / 128;
    l0.launch(s.pair_sk_rot_b8, (uint32_t)((2 * I) / 128), (uint32_t)sk, 1u, 512u, 1u, 1u,
              x, gate.suh, up.suh, gate.w_pack, up.w_pack, s.part, M, I, K, apply_h128);
    l0.launch(s.sh_sk_silu_down_b8, (uint32_t)(N / 128), 1u, 1u, (uint32_t)(128 * n_ks), 1u, 1u,
              s.part, gate.svh, up.svh, down.suh, down.w_pack, down.svh, out, M, I, N, sk, apply_h128);
    return true;
}

// One dense part, M = 1..16, out [M, N] (row pitch N) in BF16, or FP32 with out_f32. k_dec is the engine's
// single-pass kernel for bits2 with the same output type (exl3_mul1_dense_dec_b* / exl3_mul1_lmhead_dec_b*).
inline void exl3_dense_dec_launch(L0Runtime& l0, const Exl3DecSk& s, ze_kernel_handle_t k_dec, int bits2,
                                  const void* a_f16, const void* w_pack, const void* svh, void* out,
                                  int M, int N, int K, int apply_h128, bool out_f32 = false) {
    if (M < 1 || M > 16) throw std::runtime_error("Fail-closed: exl3_dense_dec_launch M=" + std::to_string(M) + " outside 1..16");
    const uint32_t n_wg = (uint32_t)((N + 127) / 128);
    const int sk = s.enabled ? exl3_dec_sk_split(N, K, s.target_wgs) : 1;
    if (sk > 1) {
        const int slot = exl3_bits2_index(bits2);
        ze_kernel_handle_t k1 = bits2 == 2 ? s.pass1_b2 : (bits2 == 3 ? s.pass1_b3 : (slot >= 0 ? s.pass1[(size_t)slot] : nullptr));
        ze_kernel_handle_t k2 = out_f32 ? s.reduce_f32 : s.reduce;
        if (k1 == nullptr || k2 == nullptr || s.part == nullptr ||
            exl3_dec_sk_part_bytes(sk, M, N) > exl3_dec_sk_max_part_bytes(s.target_wgs)) {
            throw std::runtime_error("Fail-closed: exl3_dense_dec_launch Split-K kernels or scratch missing for bits2=" +
                                     std::to_string(bits2) + " N=" + std::to_string(N));
        }
        l0.launch(k1, n_wg, (uint32_t)sk, 1u, 512u, 1u, 1u, a_f16, w_pack, s.part, M, N, K, apply_h128);
        l0.launch(k2, n_wg, (uint32_t)M, 1u, 128u, 1u, 1u, s.part, svh, out, M, N, sk, apply_h128);
        return;
    }
    if (k_dec == nullptr) throw std::runtime_error("Fail-closed: exl3_dense_dec_launch without a decode kernel");
    l0.launch(k_dec, n_wg, 1u, 1u, 512u, 1u, 1u, a_f16, w_pack, svh, out, M, N, K, apply_h128);
}

inline ze_kernel_handle_t exl3_quad_kernel(const Exl3DecSk& s, int bits2) noexcept {
    if (!s.quad_enabled) return nullptr;
    switch (bits2) {
        case 6:  return s.quad_dec_b6;
        case 8:  return s.quad_dec_b8;
        case 10: return s.quad_dec_b10;
        default: return nullptr;
    }
}

// Quad-way (1..4 projections sharing input X[M, K], M=1..64 via grid.y = ceil(M/16)) hoisted-Asum EXL3 b6/b8/b10 launcher.
inline bool exl3_quad_launch(L0Runtime& l0, const Exl3DecSk& s, int n_proj,
                             const Q4Exl3Part* const* parts, const void* x,
                             void* a_f16, size_t a_f16_bytes, void* const* outs,
                             int M, int apply_h128 = 1, bool skip_rot = false, int override_n_part = 0) {
    if (!s.quad_enabled || n_proj < 1 || n_proj > 4 || M < 1 || M > 64 || a_f16 == nullptr) return false;
    if (parts == nullptr || outs == nullptr || parts[0] == nullptr || outs[0] == nullptr) return false;
    const int bits2 = parts[0]->bits2;
    const int K = parts[0]->K;
    ze_kernel_handle_t k_quad = exl3_quad_kernel(s, bits2);
    if (k_quad == nullptr || K <= 0 || (K % 128) != 0) return false;
    const void* suh[4] = {parts[0]->suh, parts[0]->suh, parts[0]->suh, parts[0]->suh};
    const void* wp[4]  = {parts[0]->w_pack, parts[0]->w_pack, parts[0]->w_pack, parts[0]->w_pack};
    const void* svh[4] = {parts[0]->svh, parts[0]->svh, parts[0]->svh, parts[0]->svh};
    void*       out[4] = {outs[0], outs[0], outs[0], outs[0]};
    int         ns[4]  = {0, 0, 0, 0};
    int         n_tot  = 0;
    for (int i = 0; i < n_proj; ++i) {
        if (parts[i] == nullptr || outs[i] == nullptr) return false;
        if (parts[i]->bits2 != bits2 || parts[i]->K != K || parts[i]->N <= 0 || (parts[i]->N % 128) != 0) return false;
        suh[i] = parts[i]->suh;
        wp[i]  = parts[i]->w_pack;
        svh[i] = parts[i]->svh;
        out[i] = outs[i];
        ns[i]  = parts[i]->N;
        n_tot += parts[i]->N;
    }
    if ((size_t)n_proj * (size_t)M * (size_t)K * sizeof(uint16_t) > a_f16_bytes) return false;
    const int gy = (M + 15) / 16;
    if (n_proj == 1 && (parts[0]->N / 128) * gy < 32) return false;
    if (skip_rot && (n_proj < 1 || n_proj > 4 || override_n_part < 1 || override_n_part > kExl3AsumPartStride)) return false;
    const int n_part = skip_rot ? override_n_part : exl3_rot_asum_n_part(K);
    if (!skip_rot) {
        l0.launch(s.quad_rot_asum_mwg, (uint32_t)n_part, (uint32_t)M, (uint32_t)n_proj, 16u, 1u, 1u,
                  x, suh[0], suh[1], suh[2], suh[3], a_f16, s.pair_asum, M, K);
    }
    l0.launch(k_quad, (uint32_t)(n_tot / 128), (uint32_t)gy, 1u, 512u, 1u, 1u,
              a_f16, s.pair_asum, wp[0], wp[1], wp[2], wp[3],
              svh[0], svh[1], svh[2], svh[3], out[0], out[1], out[2], out[3],
              M, ns[0], ns[1], ns[2], ns[3], K, apply_h128, n_part);
    return true;
}

// Fused SwiGLU (silu(g) * u) + EXL3 b6/b8/b10 down_proj for M=1..64 via exl3_quad_dec_b{6,8,10}.
inline bool exl3_quad_silu_down_launch(L0Runtime& l0, const Exl3DecSk& s, const Q4Exl3Part& down,
                                       const void* g_bf16, const void* u_bf16,
                                       void* a_f16, size_t a_f16_bytes, void* out, int M, int apply_h128 = 1) {
    if (!s.quad_enabled || s.silu_rot_asum_mwg == nullptr || M < 1 || M > 64 || a_f16 == nullptr) return false;
    ze_kernel_handle_t k_quad = exl3_quad_kernel(s, down.bits2);
    if (k_quad == nullptr || down.K <= 0 || (down.K % 128) != 0 || down.N <= 0 || (down.N % 128) != 0) return false;
    const int gy = (M + 15) / 16;
    if ((down.N / 128) * gy < 32) return false;
    if ((size_t)M * (size_t)down.K * sizeof(uint16_t) > a_f16_bytes) return false;
    const int n_part = exl3_rot_asum_n_part(down.K);
    l0.launch(s.silu_rot_asum_mwg, (uint32_t)n_part, (uint32_t)M, 1u, 16u, 1u, 1u,
              g_bf16, u_bf16, down.suh, a_f16, s.pair_asum, M, down.K);
    l0.launch(k_quad, (uint32_t)(down.N / 128), (uint32_t)gy, 1u, 512u, 1u, 1u,
              a_f16, s.pair_asum, down.w_pack, down.w_pack, down.w_pack, down.w_pack,
              down.svh, down.svh, down.svh, down.svh, out, out, out, out,
              M, down.N, 0, 0, 0, down.K, apply_h128, n_part);
    return true;
}

}  // namespace xe2
