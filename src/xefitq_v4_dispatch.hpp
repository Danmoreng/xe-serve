// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "prefill_precision.hpp"
#include "xefitq_v4_format.hpp"
#include "xefitq_v4_loader.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <string>

namespace xe2 {

enum class XeFitqV4Route : uint8_t {
    DecodeM1             = 0, // M == 1 dual-K-slice zero-SLM
    VerifyXmxM2_16       = 1, // M in [2, 16] DPAS verify (0 B SLM, bit-invariant across M)
    DirectRegM16_32      = 2, // M in [16, 32] K=4 B=16 direct-register s8 x s8 (0 B strip)
    L2StripS8S8          = 3, // M > 32 L2-strip s8 x s8 (367 TOPS, Local=512, 8x4 SGs)
    ExactFp16            = 4, // Gemma-4 12B / --prefill-precision bf16 / zeroslm_3600=0 (VNNI FP16 prefill)
    DirectRegBatchXmx    = 5, // M in [2, 32] B=16 n16 in [24, 96] direct-register s8 x s8 + fused H_128_out
    DirectRegBatchXmxF16 = 6, // M in [2, 32] B=16 direct-register exact-FP16 Horner cubic02 XMX + fused H_128_out
};

inline bool xefitq_v4_route_is_fp16(XeFitqV4Route r) noexcept {
    return r == XeFitqV4Route::ExactFp16 || r == XeFitqV4Route::DirectRegBatchXmxF16;
}

// 1/8-bpw M=1 specialized decode rungs plus integer k2/k3/k4/k5.
inline bool xefitq_v4_has_m1_specialized_n16(uint32_t n16) noexcept {
    switch (n16) {
        case 24u: case 26u: case 28u: case 30u: case 32u:
        case 34u: case 36u: case 38u: case 40u: case 42u:
        case 44u: case 46u: case 48u: case 50u: case 52u:
        case 54u: case 56u: case 58u: case 60u: case 62u:
        case 64u: case 66u: case 68u: case 70u: case 72u:
        case 74u: case 76u: case 78u: case 80u:
        case 82u: case 84u: case 86u: case 88u: case 90u:
        case 92u: case 94u: case 96u:
            return true;
        default:
            return false;
    }
}

// Pure-CPU route selector (100% testable without GPU).
inline XeFitqV4Route select_xefitq_v4_route(int m_rows, const XeFitqV4Header& hdr,
                                            Exl3PrefillDtype policy, bool is_gemma4_12b,
                                            const XeFitqV4EnvFlags& env) noexcept {
    if (m_rows <= 1) return XeFitqV4Route::DecodeM1;
    // KroQ v3 dense spine tensors with FLAG_ZEROSLM_3600=0 use exact FP16 Horner cubic02
    // (never clip them through the 8-bit 0x3600 LUT in s8x8 prefill/batch kernels).
    const bool allow_i8 = !env.prefill_fp16 && hdr.zeroslm_3600() &&
                          xefitq_prefill_uses_int8(policy, is_gemma4_12b);
    const bool h128_aligned = (!hdr.use_h128_out() || (hdr.n_pad & 127u) == 0u);
    if (!allow_i8) {
        if (m_rows <= 32 && !env.no_batch_xmx && h128_aligned &&
            hdr.state_bits == 16u && hdr.n16 >= kXeFitqV4MinN16 && hdr.n16 <= kXeFitqV4MaxN16) {
            return XeFitqV4Route::DirectRegBatchXmxF16;
        }
        return XeFitqV4Route::ExactFp16;
    }
    const bool is_k4_b16 = (hdr.state_bits == 16u && hdr.n16 == 64u && hdr.mask16 == 0u);
    const bool is_k3_b16 = (hdr.state_bits == 16u && hdr.n16 == 48u && hdr.mask16 == 0u);
    const bool is_k2_b16 = (hdr.state_bits == 16u && hdr.n16 == 32u && hdr.mask16 == 0u);
    const bool no_h128_or_tail = (!hdr.use_h128_out() && hdr.n_out == hdr.n_pad);
    const bool verify_legacy_ok = !hdr.use_h128_out() && (is_k4_b16 || is_k2_b16);
    // Pro B70 silicon: DirectRegBatchXmx outperforms VerifyXmxM2_16 on H128Out for M=2..16
    // (+15.2% on live Qwen4-KroQ --suffix-draft 4), so keep H128Out on DirectRegBatchXmx unless no_batch_xmx.
    const bool verify_m6_ok = !env.no_fuse && h128_aligned && (is_k4_b16 || is_k3_b16 || is_k2_b16) &&
                              (!hdr.use_h128_out() || env.no_batch_xmx);
    if (m_rows <= 16 && !env.no_verify_xmx && hdr.n_out == hdr.n_pad &&
        (verify_legacy_ok || verify_m6_ok)) {
        return XeFitqV4Route::VerifyXmxM2_16;
    }
    const uint32_t batch_max_n16 = ((hdr.n16 & 1u) == 0u) ? 96u : 80u;
    if (m_rows <= 32 && !env.no_batch_xmx && h128_aligned &&
        hdr.state_bits == 16u && hdr.n16 >= kXeFitqV4MinN16 && hdr.n16 <= batch_max_n16) {
        return XeFitqV4Route::DirectRegBatchXmx;
    }
    if (m_rows <= 32 && no_h128_or_tail && is_k4_b16) {
        return XeFitqV4Route::DirectRegM16_32;
    }
    return XeFitqV4Route::L2StripS8S8;
}

// Per-SKU L2-strip width (multiple of 128 cols; bounded by scratch capacity and Xe-core count).
inline int xefitq_v4_strip_n_for_sku(int n_total, int k_in, int xe_cores, size_t max_strip_bytes) noexcept {
    if (n_total <= 0 || k_in <= 0) return 0;
    const int target = (xe_cores >= 32) ? 2048 : 512;
    const int cap_n = max_strip_bytes > 0
        ? static_cast<int>(std::min<size_t>(static_cast<size_t>(target), max_strip_bytes / static_cast<size_t>(k_in)))
        : target;
    return std::min(n_total, std::max(128, (cap_n / 128) * 128));
}
// Balanced L2-budget strip width for VNNI s8x8 dense prefill (eliminates excess strips on B70/B580).
inline int xefitq_v4_l2_strip_n_s8(int n_total, int k_in, int xe_cores, size_t max_strip_bytes) noexcept {
    if (n_total <= 0 || k_in <= 0) return 0;
    const size_t l2_cap = (xe_cores >= 32) ? (16u << 20) : ((xe_cores >= 20) ? (8u << 20) : (4u << 20));
    const size_t cap_b = (max_strip_bytes > 0) ? std::min(l2_cap, max_strip_bytes) : l2_cap;
    const int cap_n = std::max(128, (static_cast<int>(cap_b / static_cast<size_t>(k_in)) / 128) * 128);
    if (n_total <= cap_n) return n_total;
    const int strips = (n_total + cap_n - 1) / cap_n;
    return std::min(cap_n, std::max(128, ((((n_total + strips - 1) / strips) + 127) / 128) * 128));
}
// Balanced L2-budget strip width for VNNI exact-FP16 dense prefill (2 bytes/element).
inline int xefitq_v4_l2_strip_n_f16(int n_total, int k_in, int xe_cores, size_t max_strip_bytes) noexcept {
    if (n_total <= 0 || k_in <= 0) return 0;
    const size_t l2_cap = (xe_cores >= 32) ? (16u << 20) : ((xe_cores >= 20) ? (8u << 20) : (4u << 20));
    const size_t cap_b = (max_strip_bytes > 0) ? std::min(l2_cap, max_strip_bytes) : l2_cap;
    const size_t row_bytes = static_cast<size_t>(k_in) * 2u;
    const int cap_n = std::max(128, (static_cast<int>(cap_b / row_bytes) / 128) * 128);
    if (n_total <= cap_n) return n_total;
    const int strips = (n_total + cap_n - 1) / cap_n;
    return std::min(cap_n, std::max(128, ((((n_total + strips - 1) / strips) + 127) / 128) * 128));
}
inline int xefitq_v4_row_chunk_cap(int max_rows) noexcept { return (max_rows > 0) ? max_rows : 256; }
inline int xefitq_v4_strip_unpack_count(int n_total, int k_in, int xe_cores, size_t max_strip_bytes) noexcept {
    const int strip_n = xefitq_v4_strip_n_for_sku(n_total, k_in, xe_cores, max_strip_bytes);
    return strip_n > 0 ? (n_total + strip_n - 1) / strip_n : 0;
}

// Visits every N-strip once on the outside and row chunks on the inside so strip_s8/strip_f16
// executes exactly ceil(n_total / strip_n) times regardless of m_rows.
template <typename OnStrip, typename OnRowChunk>
inline void xefitq_v4_for_each_strip_rows(
    int m_rows, int max_rows, int n_total, int strip_n, OnStrip&& on_strip, OnRowChunk&& on_row_chunk) {
    if (m_rows <= 0 || n_total <= 0 || strip_n <= 0) return;
    const int chunk_rows = xefitq_v4_row_chunk_cap(max_rows);
    for (int n_begin = 0; n_begin < n_total; n_begin += strip_n) {
        const int n_cnt = std::min(strip_n, n_total - n_begin);
        on_strip(n_begin, n_cnt);
        for (int r0 = 0; r0 < m_rows; r0 += chunk_rows) {
            on_row_chunk(n_begin, n_cnt, r0, std::min(chunk_rows, m_rows - r0));
        }
    }
}

#ifndef XE_SAFETENSORS_CPU_ONLY

struct XeFitqV4Kernels {
    ze_module_handle_t mod_decode = nullptr, mod_prefill = nullptr, mod_batch_xmx = nullptr, mod_moe = nullptr, mod_moe_128 = nullptr;

    // Decode (128-GRF, 0 B spill on bmg_g21 & bmg_g31).
    ze_kernel_handle_t k_dec_m1_generic = nullptr, k_dec_m1_k2 = nullptr, k_dec_m1_k3 = nullptr, k_dec_m1_k4 = nullptr, k_dec_m1_k5 = nullptr;
    ze_kernel_handle_t k_dec_m1_k1p5 = nullptr, k_dec_m1_k1p625 = nullptr, k_dec_m1_k1p75 = nullptr, k_dec_m1_k1p875 = nullptr;
    ze_kernel_handle_t k_dec_m1_k2p125 = nullptr, k_dec_m1_k2p25 = nullptr, k_dec_m1_k2p375 = nullptr, k_dec_m1_k2p5 = nullptr;
    ze_kernel_handle_t k_dec_m1_k2p625 = nullptr, k_dec_m1_k2p75 = nullptr, k_dec_m1_k2p875 = nullptr;
    ze_kernel_handle_t k_dec_m1_k3p125 = nullptr, k_dec_m1_k3p25 = nullptr, k_dec_m1_k3p375 = nullptr, k_dec_m1_k3p5 = nullptr;
    ze_kernel_handle_t k_dec_m1_k3p625 = nullptr, k_dec_m1_k3p75 = nullptr, k_dec_m1_k3p875 = nullptr;
    ze_kernel_handle_t k_dec_m1_k4p125 = nullptr, k_dec_m1_k4p25 = nullptr, k_dec_m1_k4p375 = nullptr, k_dec_m1_k4p5 = nullptr;
    ze_kernel_handle_t k_dec_m1_k4p625 = nullptr, k_dec_m1_k4p75 = nullptr, k_dec_m1_k4p875 = nullptr;
    ze_kernel_handle_t k_dec_m1_k5p125 = nullptr, k_dec_m1_k5p25 = nullptr, k_dec_m1_k5p375 = nullptr, k_dec_m1_k5p5 = nullptr;
    ze_kernel_handle_t k_dec_m1_k5p625 = nullptr, k_dec_m1_k5p75 = nullptr, k_dec_m1_k5p875 = nullptr, k_dec_m1_k6 = nullptr;
    ze_kernel_handle_t k_pair_gateup_silu = nullptr, k_triple_qkv = nullptr, k_h128_epilogue = nullptr, k_splitk_epilogue = nullptr;
    ze_kernel_handle_t k_rot_x_m1 = nullptr, k_dec_m1_s32_k3 = nullptr, k_dec_m1_s32_k4 = nullptr;
    ze_kernel_handle_t k_dec_m1_s32_k3p5 = nullptr, k_dec_m1_s32_k5 = nullptr, k_dec_m1_s32_gen_even = nullptr;
    ze_kernel_handle_t k_pair_dec_m1_s32_k3 = nullptr, k_pair_dec_m1_s32_k4 = nullptr;
    ze_kernel_handle_t k_pair_dec_m1_s32_k3p5 = nullptr, k_pair_dec_m1_s32_k5 = nullptr, k_pair_dec_m1_s32_gen_even = nullptr;
    ze_kernel_handle_t k_triple_dec_m1_s32_k3 = nullptr, k_triple_dec_m1_s32_k4 = nullptr;
    ze_kernel_handle_t k_triple_dec_m1_s32_k3p5 = nullptr, k_triple_dec_m1_s32_k5 = nullptr, k_triple_dec_m1_s32_gen_even = nullptr;
    ze_kernel_handle_t k_dec_m1_s32_l512_k3 = nullptr, k_dec_m1_s32_l512_k4 = nullptr, k_dec_m1_s32_k6_h2 = nullptr;
    ze_kernel_handle_t k_pair_dec_m1_s32_k5_flat_h2 = nullptr, k_pair_dec_m1_s32_k6_flat_h2 = nullptr, k_pair_dec_m1_s32_gen_even_flat_h2 = nullptr;
    ze_kernel_handle_t k_triple_dec_m1_s32_k6_flat_h2 = nullptr, k_triple_dec_m1_s32_gen_even_flat_h2 = nullptr;
    ze_kernel_handle_t k_pair_sk_rot_m1_k6_h2 = nullptr, k_sh_sk_silu_down_m1_k6_h2 = nullptr;
    ze_kernel_handle_t k_zipf_rot_x_m1_h2 = nullptr, k_zipf_lmh_k5_m1_h2 = nullptr, k_zipf_lmh_k6_m1_h2 = nullptr, k_zipf_rot_x_m16_h2 = nullptr, k_zipf_lmh_k5_m16_h2 = nullptr, k_zipf_lmh_k6_m16_h2 = nullptr;
    ze_kernel_handle_t k_rmsnorm_had16 = nullptr, k_verify_m16_k4 = nullptr, k_verify_m16_k3 = nullptr, k_verify_m16_k2 = nullptr;
    ze_kernel_handle_t k_verify_m16_h128_k4 = nullptr, k_verify_m16_h128_k3 = nullptr, k_verify_m16_h128_k2 = nullptr;
    ze_kernel_handle_t k_quad_m1_k4 = nullptr, k_quad_m1_k3 = nullptr, k_quad_splitk_epi = nullptr;
    ze_kernel_handle_t k_zipf_embed = nullptr, k_lora_merge = nullptr;
    ze_kernel_handle_t k_zipf_lmh_k3p5 = nullptr, k_zipf_lmh_k4 = nullptr, k_zipf_lmh_k4p5 = nullptr, k_zipf_lmh_k5 = nullptr, k_zipf_lmh_k6 = nullptr, k_zipf_lmh_gen_even = nullptr, k_zipf_lmh_generic = nullptr;
    ze_kernel_handle_t k_zipf_lmh_k3p5_m16 = nullptr, k_zipf_lmh_k4_m16 = nullptr, k_zipf_lmh_k4p5_m16 = nullptr, k_zipf_lmh_k5_m16 = nullptr, k_zipf_lmh_k6_m16 = nullptr, k_zipf_lmh_gen_even_m16 = nullptr;

    // Prefill (auto-large-GRF: eu=8 ActQ/Strip, eu=4 XMX GEMM; 0 B spill on bmg_g21 & bmg_g31).
    ze_kernel_handle_t k_actq_had16 = nullptr, k_actq_had128 = nullptr, k_actq_had16_g128 = nullptr, k_actq_had128_g128 = nullptr, k_silu_mul_actq = nullptr;
    ze_kernel_handle_t k_actq_had128_multi2 = nullptr, k_actq_had128_multi4 = nullptr;
    ze_kernel_handle_t k_actq_had128_g128_multi2 = nullptr, k_actq_had128_g128_multi3 = nullptr;
    ze_kernel_handle_t k_gdn_norm_sig_actq_g128 = nullptr, k_attn_gate_actq_g128 = nullptr, k_silu_mul_actq_g128 = nullptr;
    ze_kernel_handle_t k_strip_k2 = nullptr, k_strip_k3 = nullptr, k_strip_k4 = nullptr, k_strip_k5 = nullptr, k_strip_b18_k4 = nullptr;
    ze_kernel_handle_t k_strip_k2p5 = nullptr, k_strip_k2p625 = nullptr, k_strip_k2p75 = nullptr, k_strip_k2p875 = nullptr, k_strip_k3p125 = nullptr;
    ze_kernel_handle_t k_strip_k3p25 = nullptr, k_strip_k3p375 = nullptr, k_strip_k3p5 = nullptr, k_strip_k3p625 = nullptr, k_strip_k3p75 = nullptr;
    ze_kernel_handle_t k_strip_k3p875 = nullptr, k_strip_k4p125 = nullptr, k_strip_k4p25 = nullptr, k_strip_k4p375 = nullptr, k_strip_k4p5 = nullptr;
    ze_kernel_handle_t k_strip_k4p625 = nullptr, k_strip_k4p75 = nullptr, k_strip_k4p875 = nullptr, k_strip_k5p125 = nullptr;
    ze_kernel_handle_t k_strip_even_le48 = nullptr, k_strip_even_gt48 = nullptr, k_strip_generic = nullptr, k_strip_b18_generic = nullptr;
    ze_kernel_handle_t k_rot_f16 = nullptr, k_rot_f16_multi2 = nullptr, k_rot_f16_multi3 = nullptr, k_strip_f16 = nullptr;
    ze_kernel_handle_t k_rot_f16_multi2_mwg_h2 = nullptr, k_rot_f16_multi3_mwg_h2 = nullptr, k_muse_rot_f16_multi4_mwg_h2 = nullptr, k_muse_attn_gate_rot_f16_mwg_h2 = nullptr, k_muse_silu_mul_rot_f16_mwg_h2 = nullptr;
    ze_kernel_handle_t k_strip_f16_vnni_k5 = nullptr, k_strip_f16_vnni_k5p5 = nullptr, k_strip_f16_vnni_k6 = nullptr, k_strip_f16_vnni_generic = nullptr;
    ze_kernel_handle_t k_gemm_s8s8_32x32 = nullptr, k_gemm_s8s8_128x128 = nullptr, k_gemm_s8s8_g128_32x32 = nullptr, k_gemm_s8s8_g128_128x128 = nullptr;
    ze_kernel_handle_t k_gemm_s8s8_kslice = nullptr, k_gemm_f16_32x32 = nullptr, k_gemm_f16_vnni_32x32 = nullptr, k_gemm_f16_vnni_128x128 = nullptr, k_direct_reg_m32_k4 = nullptr;

    // Optional single-pass batch/spec-verify XMX + fused H_128_out (128-GRF, 0 B spill).
    // INT8 modes: 0=k2, 1=k2p5, 2=k3, 3=k3p5, 4=k3p75, 5=k4, 6=k4p5, 7=k5, 8=even_le48, 9=even_gt48, 10=generic
    // Exact-FP16 modes: 0=k4, 1=k5, 2=k5p5, 3=k6, 4=even_gt48, 5=generic
    ze_kernel_handle_t k_batch_m16[11] = {}, k_batch_m32[11] = {}, k_batch_splitk_epi = nullptr;
    ze_kernel_handle_t k_batch_f16_m16[6] = {}, k_batch_f16_m32[6] = {}, k_batch_f16_splitk_epi = nullptr;
    ze_kernel_handle_t k_dense_batch_f16_m16_even_h2 = nullptr, k_pair_batch_f16_m16_even_h2 = nullptr, k_triple_batch_f16_m16_even_h2 = nullptr, k_quad_batch_f16_m16_even_h2 = nullptr;

    // Optional GPU-driven zero-sync grouped MoE (128-GRF decode128 + 256-GRF M128/M64-g128 T512/T256 prefill, 0 B spill).
    ze_kernel_handle_t k_moe_grouped_m1_gateup_silu = nullptr, k_moe_grouped_m1_down = nullptr, k_moe_repack_silu_mul = nullptr, k_moe_scatter_rows = nullptr;
    ze_kernel_handle_t k_moe_prerot_m1 = nullptr, k_moe_grouped_m1_gateup_silu_sh = nullptr, k_moe_grouped_m1_down_sh = nullptr;
    ze_kernel_handle_t k_moe_verify_m16_gusu_t512_k4 = nullptr, k_moe_verify_m16_gusu_t512_k3 = nullptr;
    ze_kernel_handle_t k_moe_verify_m16_gusu_t256_k4 = nullptr, k_moe_verify_m16_gusu_t256_k3 = nullptr;
    ze_kernel_handle_t k_moe_bucket_actq_s8 = nullptr, k_moe_bucket_actq_gu_tok_s8 = nullptr, k_moe_bucket_actq_gu_tile_s8 = nullptr, k_moe_bucket_silu_actq_s8 = nullptr;
    ze_kernel_handle_t k_moe_bucket_actq_g128_s8 = nullptr, k_moe_bucket_actq_gu_tok_g128_s8 = nullptr, k_moe_bucket_silu_actq_g128_s8 = nullptr;
    ze_kernel_handle_t k_moe_bucket_xmx_m32_k4 = nullptr, k_moe_bucket_xmx_m32_generic = nullptr;
    ze_kernel_handle_t k_moe_grp_xmx_m32_k4 = nullptr, k_moe_grp_xmx_m32_k3 = nullptr;
    ze_kernel_handle_t k_moe_grp_xmx_m32_g128_k4 = nullptr, k_moe_grp_xmx_m32_g128_k3 = nullptr, k_moe_grp_xmx_m32_g128_k3p5 = nullptr, k_moe_grp_xmx_m32_g128_k5 = nullptr, k_moe_grp_xmx_m32_g128_generic = nullptr;
    ze_kernel_handle_t k_moe_bucket_xmx_m64_k4 = nullptr, k_moe_bucket_xmx_m128_k4 = nullptr, k_moe_bucket_xmx_m64_n512_k4 = nullptr, k_moe_bucket_xmx_m128_n512_k4 = nullptr, k_moe_bucket_xmx_m64_k3 = nullptr, k_moe_bucket_xmx_m64_n512_k3 = nullptr, k_moe_bucket_xmx_m128_n512_k3 = nullptr;
    ze_kernel_handle_t k_moe_pre_m128_t512_k4 = nullptr, k_moe_pre_m128_t512_k3 = nullptr, k_moe_pre_m128_t256_k4 = nullptr, k_moe_pre_m128_t256_k3 = nullptr;
    ze_kernel_handle_t k_moe_pre_m128_t512_silu_k4 = nullptr, k_moe_pre_m128_t512_silu_k3 = nullptr, k_moe_pre_m128_t256_silu_k4 = nullptr, k_moe_pre_m128_t256_silu_k3 = nullptr;
    ze_kernel_handle_t k_moe_pre_m64_g128_t512_k4 = nullptr, k_moe_pre_m64_g128_t512_k3 = nullptr, k_moe_pre_m64_g128_t256_k4 = nullptr, k_moe_pre_m64_g128_t256_k3 = nullptr;
    ze_kernel_handle_t k_moe_pre_m64_g128_t512_silu_k4 = nullptr, k_moe_pre_m64_g128_t512_silu_k3 = nullptr, k_moe_pre_m64_g128_t256_silu_k4 = nullptr, k_moe_pre_m64_g128_t256_silu_k3 = nullptr;
    ze_kernel_handle_t k_moe_pre_m64_g128_t512_generic = nullptr, k_moe_pre_m64_g128_t256_generic = nullptr;
    ze_kernel_handle_t k_moe_pre_m64_g128_t512_silu_generic = nullptr, k_moe_pre_m64_g128_t256_silu_generic = nullptr;
    ze_kernel_handle_t k_moe_pre_m64_t256_k4 = nullptr, k_moe_pre_m64_t256_k3 = nullptr;
    ze_kernel_handle_t k_moe_pre_m64_t512_gusu_k4 = nullptr, k_moe_pre_m64_t512_gusu_k3 = nullptr, k_moe_pre_m64_t256_gusu_k4 = nullptr, k_moe_pre_m64_t256_gusu_k3 = nullptr;
    ze_kernel_handle_t k_moe_pre_m128_t256_down_atomic_k4 = nullptr, k_moe_pre_m128_t256_down_atomic_k3 = nullptr;
    ze_kernel_handle_t k_moe_atomic_finish_sh = nullptr, k_moe_silu_mul_actq = nullptr;
    ze_kernel_handle_t k_moe_gdn_norm_sig_actq = nullptr, k_moe_attn_gate_mul_actq = nullptr;
    ze_kernel_handle_t k_moe_actq_pair = nullptr, k_moe_actq_triple = nullptr;
    ze_kernel_handle_t k_moe_bucket_rot_f16 = nullptr, k_moe_bucket_rot_f16_gu = nullptr, k_moe_bucket_silu_rot_f16 = nullptr, k_moe_grp_xmx_f16_m32_generic = nullptr;
    ze_kernel_handle_t k_moe_rot_gu_m1_h2 = nullptr, k_moe_grouped_m1_gateup_silu_prerot_h2 = nullptr, k_moe_grouped_m1_down_prerot_h2 = nullptr, k_moe_grp_xmx_f16_m32_h2 = nullptr;

    int xe_cores = 16;
    bool loaded = false;
    bool has_prefill_g128() const noexcept { return k_actq_had16_g128 && k_actq_had128_g128 && k_gemm_s8s8_g128_32x32; }
    bool has_verify_m2_16(const XeFitqV4Linear& w, int ldc = 0, int col_off = 0) const noexcept {
        if (w.hdr.state_bits != 16u || w.hdr.mask16 != 0u) return false;
        const int n = static_cast<int>(w.hdr.n_pad);
        const int n_out = static_cast<int>(w.hdr.n_out);
        const int eff_ldc = (ldc > 0) ? ldc : n_out;
        const bool need_h128 = w.hdr.use_h128_out() || eff_ldc != n || col_off != 0 ||
                               n_out != n || !w.scales_folded_into_svh;
        if (w.hdr.use_h128_out() && (n & 127) != 0) return false;
        if (w.hdr.n16 == 64u) return need_h128 ? (k_verify_m16_h128_k4 != nullptr) : (k_verify_m16_k4 != nullptr || k_verify_m16_h128_k4 != nullptr);
        if (w.hdr.n16 == 48u) return need_h128 ? (k_verify_m16_h128_k3 != nullptr) : (k_verify_m16_k3 != nullptr || k_verify_m16_h128_k3 != nullptr);
        if (w.hdr.n16 == 32u) return need_h128 ? (k_verify_m16_h128_k2 != nullptr) : (k_verify_m16_k2 != nullptr || k_verify_m16_h128_k2 != nullptr);
        return false;
    }
    bool has_prefill_f16_vnni() const noexcept { return k_strip_f16_vnni_generic != nullptr && k_gemm_f16_vnni_32x32 != nullptr; }
    bool has_moe_grouped() const noexcept { return k_moe_grouped_m1_gateup_silu && k_moe_grouped_m1_down; }
    bool has_moe_grouped_sh() const noexcept {
        return k_moe_prerot_m1 && k_moe_grouped_m1_gateup_silu_sh && k_moe_grouped_m1_down_sh;
    }
    bool has_moe_verify_m16_gusu(int eff_k, int I) const noexcept {
        if (eff_k == 4) return (I == 512) ? (k_moe_verify_m16_gusu_t512_k4 != nullptr)
                                          : (I == 256 && k_moe_verify_m16_gusu_t256_k4 != nullptr);
        if (eff_k == 3) return (I == 512) ? (k_moe_verify_m16_gusu_t512_k3 != nullptr)
                                          : (I == 256 && k_moe_verify_m16_gusu_t256_k3 != nullptr);
        return false;
    }
    bool has_moe_grp_xmx_f16() const noexcept { return k_moe_bucket_rot_f16 && k_moe_bucket_rot_f16_gu && k_moe_bucket_silu_rot_f16 && k_moe_grp_xmx_f16_m32_generic; }
    bool has_moe_batch_helpers() const noexcept { return k_moe_repack_silu_mul && k_moe_scatter_rows; }
    bool has_moe_bucket_xmx() const noexcept { return k_moe_bucket_actq_s8 && k_moe_bucket_silu_actq_s8 && k_moe_bucket_xmx_m32_k4 && k_moe_bucket_xmx_m32_generic; }
    bool has_moe_grp_xmx_m32(int eff_k) const noexcept {
        if (!k_moe_bucket_actq_s8 || !k_moe_bucket_silu_actq_s8) return false;
        return (eff_k == 4) ? (k_moe_grp_xmx_m32_k4 != nullptr) : (eff_k == 3 && k_moe_grp_xmx_m32_k3 != nullptr);
    }
    bool has_moe_grp_xmx_m32_g128(int eff_k) const noexcept {
        if (!k_moe_bucket_actq_g128_s8 || !k_moe_bucket_silu_actq_g128_s8) return false;
        if (eff_k == 4) return k_moe_grp_xmx_m32_g128_k4 != nullptr;
        if (eff_k == 3) return k_moe_grp_xmx_m32_g128_k3 != nullptr;
        if (eff_k == 35 && k_moe_grp_xmx_m32_g128_k3p5 != nullptr) return true;
        if (eff_k == 5  && k_moe_grp_xmx_m32_g128_k5   != nullptr) return true;
        return k_moe_grp_xmx_m32_g128_generic != nullptr;
    }
    bool has_moe_pre_m128(int eff_k, int I) const noexcept {
        if (eff_k == 4) return (I == 512) ? (k_moe_pre_m128_t512_k4 && k_moe_pre_m128_t512_silu_k4 && k_moe_pre_m128_t256_k4) : (I == 256 && k_moe_pre_m128_t256_k4 && k_moe_pre_m128_t256_silu_k4);
        if (eff_k == 3) return (I == 512) ? (k_moe_pre_m128_t512_k3 && k_moe_pre_m128_t512_silu_k3 && k_moe_pre_m128_t256_k3) : (I == 256 && k_moe_pre_m128_t256_k3 && k_moe_pre_m128_t256_silu_k3);
        return false;
    }
    bool has_moe_pre_m64_g128(int eff_k, int I) const noexcept {
        if (!k_moe_bucket_actq_g128_s8) return false;
        if (eff_k == 4) return (I == 512) ? (k_moe_pre_m64_g128_t512_k4 && k_moe_pre_m64_g128_t512_silu_k4 && k_moe_pre_m64_g128_t256_k4) : (I == 256 && k_moe_pre_m64_g128_t256_k4 && k_moe_pre_m64_g128_t256_silu_k4);
        if (eff_k == 3) return (I == 512) ? (k_moe_pre_m64_g128_t512_k3 && k_moe_pre_m64_g128_t512_silu_k3 && k_moe_pre_m64_g128_t256_k3) : (I == 256 && k_moe_pre_m64_g128_t256_k3 && k_moe_pre_m64_g128_t256_silu_k3);
        if (eff_k == 0) return (I == 512) ? (k_moe_pre_m64_g128_t512_generic && k_moe_pre_m64_g128_t512_silu_generic && k_moe_pre_m64_g128_t256_generic) : (I == 256 && k_moe_pre_m64_g128_t256_generic && k_moe_pre_m64_g128_t256_silu_generic);
        return false;
    }
    bool has_moe_pre_m128_down_atomic(int eff_k) const noexcept {
        if (!k_moe_atomic_finish_sh) return false;
        return (eff_k == 4) ? (k_moe_pre_m128_t256_down_atomic_k4 != nullptr)
                            : (eff_k == 3 && k_moe_pre_m128_t256_down_atomic_k3 != nullptr);
    }
    bool has_moe_pre_m64(int eff_k, int I) const noexcept {
        if (eff_k == 4) return (I == 512) ? (k_moe_pre_m64_t512_gusu_k4 && k_moe_pre_m64_t256_k4) : (I == 256 && k_moe_pre_m64_t256_gusu_k4 && k_moe_pre_m64_t256_k4);
        if (eff_k == 3) return (I == 512) ? (k_moe_pre_m64_t512_gusu_k3 && k_moe_pre_m64_t256_k3) : (I == 256 && k_moe_pre_m64_t256_gusu_k3 && k_moe_pre_m64_t256_k3);
        return false;
    }

    bool try_load(L0Runtime& l0, const std::string& kernel_dir) {
        static constexpr const char* kDecFlags = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt";
        static constexpr const char* kPreFlags =
            "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-enable-auto-large-GRF-mode";

        ze_device_properties_t props{};
        props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
        if (l0.device_ != nullptr && zeDeviceGetProperties(l0.device_, &props) == ZE_RESULT_SUCCESS &&
            props.numSlices > 0 && props.numSubslicesPerSlice > 0) {
            xe_cores = static_cast<int>(props.numSlices * props.numSubslicesPerSlice);
        }

        try {
            mod_decode = l0.load_module(kernel_dir, "xefitq_v4_decode", kDecFlags);
            mod_prefill = l0.load_module(kernel_dir, "xefitq_v4_prefill", kPreFlags);
        } catch (...) {
            loaded = false;
            return false;
        }

        auto gk = [&](ze_module_handle_t m, const char* n) { return l0.try_get_kernel(m, n); };
        k_dec_m1_generic   = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice");
        k_dec_m1_k2        = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k2");     k_dec_m1_k3     = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k3");
        k_dec_m1_k4        = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k4");     k_dec_m1_k5     = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k5");
        k_dec_m1_k1p5      = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k1p5");   k_dec_m1_k1p625 = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k1p625");
        k_dec_m1_k1p75     = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k1p75");  k_dec_m1_k1p875 = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k1p875");
        k_dec_m1_k2p125    = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k2p125"); k_dec_m1_k2p25  = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k2p25");
        k_dec_m1_k2p375    = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k2p375"); k_dec_m1_k2p5   = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k2p5");
        k_dec_m1_k2p625    = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k2p625"); k_dec_m1_k2p75  = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k2p75");
        k_dec_m1_k2p875    = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k2p875"); k_dec_m1_k3p125 = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k3p125");
        k_dec_m1_k3p25     = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k3p25");  k_dec_m1_k3p375 = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k3p375");
        k_dec_m1_k3p5      = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k3p5");   k_dec_m1_k3p625 = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k3p625");
        k_dec_m1_k3p75     = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k3p75");  k_dec_m1_k3p875 = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k3p875");
        k_dec_m1_k4p125    = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k4p125"); k_dec_m1_k4p25  = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k4p25");
        k_dec_m1_k4p375    = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k4p375"); k_dec_m1_k4p5   = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k4p5");
        k_dec_m1_k4p625    = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k4p625"); k_dec_m1_k4p75  = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k4p75");
        k_dec_m1_k4p875    = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k4p875");
        k_dec_m1_k5p125    = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k5p125"); k_dec_m1_k5p25  = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k5p25");
        k_dec_m1_k5p375    = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k5p375"); k_dec_m1_k5p5   = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k5p5");
        k_dec_m1_k5p625    = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k5p625"); k_dec_m1_k5p75  = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k5p75");
        k_dec_m1_k5p875    = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k5p875"); k_dec_m1_k6     = gk(mod_decode, "xefitq_v4_dec_m1_dual_kslice_k6");
        k_pair_gateup_silu = gk(mod_decode, "xefitq_v4_pair_dec_gateup_silu");      k_triple_qkv    = gk(mod_decode, "xefitq_v4_triple_dec_qkv");
        k_h128_epilogue    = gk(mod_decode, "xefitq_v4_h128_svh_epilogue");         k_splitk_epilogue = gk(mod_decode, "xefitq_v4_splitk_h128_epilogue");
        k_rot_x_m1         = gk(mod_decode, "xefitq_v4_rot_x_m1");                  k_dec_m1_s32_k3 = gk(mod_decode, "xefitq_v4_dec_m1_s32_k3");
        k_dec_m1_s32_k4    = gk(mod_decode, "xefitq_v4_dec_m1_s32_k4");             k_dec_m1_s32_k3p5 = gk(mod_decode, "xefitq_v4_dec_m1_s32_k3p5");
        k_dec_m1_s32_k5    = gk(mod_decode, "xefitq_v4_dec_m1_s32_k5");             k_dec_m1_s32_gen_even = gk(mod_decode, "xefitq_v4_dec_m1_s32_gen_even");
        k_pair_dec_m1_s32_k3   = gk(mod_decode, "xefitq_v4_pair_dec_m1_s32_k3");    k_pair_dec_m1_s32_k4   = gk(mod_decode, "xefitq_v4_pair_dec_m1_s32_k4");
        k_pair_dec_m1_s32_k3p5 = gk(mod_decode, "xefitq_v4_pair_dec_m1_s32_k3p5");  k_pair_dec_m1_s32_k5   = gk(mod_decode, "xefitq_v4_pair_dec_m1_s32_k5");
        k_pair_dec_m1_s32_gen_even = gk(mod_decode, "xefitq_v4_pair_dec_m1_s32_gen_even");
        k_triple_dec_m1_s32_k3   = gk(mod_decode, "xefitq_v4_triple_dec_m1_s32_k3");   k_triple_dec_m1_s32_k4   = gk(mod_decode, "xefitq_v4_triple_dec_m1_s32_k4");
        k_triple_dec_m1_s32_k3p5 = gk(mod_decode, "xefitq_v4_triple_dec_m1_s32_k3p5"); k_triple_dec_m1_s32_k5   = gk(mod_decode, "xefitq_v4_triple_dec_m1_s32_k5");
        k_triple_dec_m1_s32_gen_even = gk(mod_decode, "xefitq_v4_triple_dec_m1_s32_gen_even");
        k_dec_m1_s32_l512_k3 = gk(mod_decode, "xefitq_v4_dec_m1_s32_l512_k3"); k_dec_m1_s32_l512_k4 = gk(mod_decode, "xefitq_v4_dec_m1_s32_l512_k4");
        k_dec_m1_s32_k6_h2 = gk(mod_decode, "xefitq_v4_dec_m1_s32_k6_h2");
        k_pair_dec_m1_s32_k5_flat_h2 = gk(mod_decode, "xefitq_v4_pair_dec_m1_s32_k5_flat_h2"); k_pair_dec_m1_s32_k6_flat_h2 = gk(mod_decode, "xefitq_v4_pair_dec_m1_s32_k6_flat_h2"); k_pair_dec_m1_s32_gen_even_flat_h2 = gk(mod_decode, "xefitq_v4_pair_dec_m1_s32_gen_even_flat_h2");
        k_triple_dec_m1_s32_k6_flat_h2 = gk(mod_decode, "xefitq_v4_triple_dec_m1_s32_k6_flat_h2"); k_triple_dec_m1_s32_gen_even_flat_h2 = gk(mod_decode, "xefitq_v4_triple_dec_m1_s32_gen_even_flat_h2");
        k_pair_sk_rot_m1_k6_h2 = gk(mod_decode, "xefitq_v4_pair_sk_rot_m1_k6_h2"); k_sh_sk_silu_down_m1_k6_h2 = gk(mod_decode, "xefitq_v4_sh_sk_silu_down_m1_k6_h2");
        k_zipf_rot_x_m1_h2 = gk(mod_decode, "xefitq_v4_zipf_rot_x_m1_h2"); k_zipf_lmh_k5_m1_h2 = gk(mod_decode, "xefitq_v4_zipf_lmhead_k5_m1_h2"); k_zipf_lmh_k6_m1_h2 = gk(mod_decode, "xefitq_v4_zipf_lmhead_k6_m1_h2"); k_zipf_rot_x_m16_h2 = gk(mod_decode, "xefitq_v4_zipf_rot_x_m16_h2"); k_zipf_lmh_k5_m16_h2 = gk(mod_decode, "xefitq_v4_zipf_lmhead_k5_m16_h2"); k_zipf_lmh_k6_m16_h2 = gk(mod_decode, "xefitq_v4_zipf_lmhead_k6_m16_h2");
        k_rmsnorm_had16    = gk(mod_decode, "xefitq_v4_rmsnorm_had16_fuse");        k_verify_m16_k4 = gk(mod_decode, "xefitq_v4_xmx_m16_i8_verify");
        k_verify_m16_k3    = gk(mod_decode, "xefitq_v4_xmx_m16_i8_verify_k3");      k_verify_m16_k2 = gk(mod_decode, "xefitq_v4_xmx_m16_i8_verify_k2");
        k_verify_m16_h128_k4 = gk(mod_decode, "xefitq_v4_xmx_m16_i8_verify_h128_k4");
        k_verify_m16_h128_k3 = gk(mod_decode, "xefitq_v4_xmx_m16_i8_verify_h128_k3");
        k_verify_m16_h128_k2 = gk(mod_decode, "xefitq_v4_xmx_m16_i8_verify_h128_k2");
        k_quad_m1_k4       = gk(mod_decode, "xefitq_v4_quad_dec_m1_k4");            k_quad_m1_k3    = gk(mod_decode, "xefitq_v4_quad_dec_m1_k3");
        k_quad_splitk_epi  = gk(mod_decode, "xefitq_v4_quad_splitk_h128_epilogue"); k_zipf_embed    = gk(mod_decode, "xefitq_v4_zipf_embed_gather_bf16");
        k_lora_merge       = gk(mod_decode, "xefitq_v4_lora_merge_rot_bf16");
        k_zipf_lmh_k3p5    = gk(mod_decode, "xefitq_v4_zipf_lmhead_k3p5_m1");       k_zipf_lmh_k4   = gk(mod_decode, "xefitq_v4_zipf_lmhead_k4_m1");
        k_zipf_lmh_k4p5    = gk(mod_decode, "xefitq_v4_zipf_lmhead_k4p5_m1");       k_zipf_lmh_k5   = gk(mod_decode, "xefitq_v4_zipf_lmhead_k5_m1");
        k_zipf_lmh_k6      = gk(mod_decode, "xefitq_v4_zipf_lmhead_k6_m1");         k_zipf_lmh_gen_even = gk(mod_decode, "xefitq_v4_zipf_lmhead_gen_even_m1");
        k_zipf_lmh_generic = gk(mod_decode, "xefitq_v4_zipf_lmhead_generic_m1");
        k_zipf_lmh_k3p5_m16 = gk(mod_decode, "xefitq_v4_zipf_lmhead_k3p5_m16");     k_zipf_lmh_k4_m16 = gk(mod_decode, "xefitq_v4_zipf_lmhead_k4_m16");
        k_zipf_lmh_k4p5_m16 = gk(mod_decode, "xefitq_v4_zipf_lmhead_k4p5_m16");     k_zipf_lmh_k5_m16 = gk(mod_decode, "xefitq_v4_zipf_lmhead_k5_m16");
        k_zipf_lmh_k6_m16   = gk(mod_decode, "xefitq_v4_zipf_lmhead_k6_m16");       k_zipf_lmh_gen_even_m16 = gk(mod_decode, "xefitq_v4_zipf_lmhead_gen_even_m16");

        k_actq_had16 = gk(mod_prefill, "xefitq_v4_prefill_had16_actq_s8"); k_actq_had128 = gk(mod_prefill, "xefitq_v4_prefill_had128_actq_s8");
        k_actq_had128_multi2 = gk(mod_prefill, "xefitq_v4_prefill_had128_actq_s8_multi2"); k_actq_had128_multi4 = gk(mod_prefill, "xefitq_v4_prefill_had128_actq_s8_multi4");
        k_actq_had16_g128 = gk(mod_prefill, "xefitq_v4_prefill_had16_actq_g128_s8"); k_actq_had128_g128 = gk(mod_prefill, "xefitq_v4_prefill_had128_actq_g128_s8");
        k_actq_had128_g128_multi2 = gk(mod_prefill, "xefitq_v4_prefill_had128_actq_g128_s8_multi2");
        k_actq_had128_g128_multi3 = gk(mod_prefill, "xefitq_v4_prefill_had128_actq_g128_s8_multi3");
        k_gdn_norm_sig_actq_g128 = gk(mod_prefill, "xefitq_v4_prefill_gdn_norm_sig_had128_actq_g128_s8");
        k_attn_gate_actq_g128 = gk(mod_prefill, "xefitq_v4_prefill_attn_gate_had128_actq_g128_s8");
        k_silu_mul_actq_g128 = gk(mod_prefill, "xefitq_v4_prefill_silu_mul_had128_actq_g128_s8");
        k_silu_mul_actq = gk(mod_prefill, "xefitq_v4_prefill_silu_mul_had128_actq_s8");
        k_strip_k2 = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_k2"); k_strip_k3 = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_k3"); k_strip_k4 = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_k4"); k_strip_k5 = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_k5");
        k_strip_k2p5 = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_k2p5"); k_strip_k2p625 = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_k2p625"); k_strip_k2p75 = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_k2p75"); k_strip_k2p875 = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_k2p875");
        k_strip_k3p125 = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_k3p125"); k_strip_k3p25 = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_k3p25"); k_strip_k3p375 = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_k3p375"); k_strip_k3p5 = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_k3p5");
        k_strip_k3p625 = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_k3p625"); k_strip_k3p75 = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_k3p75"); k_strip_k3p875 = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_k3p875"); k_strip_k4p125 = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_k4p125");
        k_strip_k4p25 = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_k4p25"); k_strip_k4p375 = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_k4p375"); k_strip_k4p5 = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_k4p5"); k_strip_k4p625 = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_k4p625");
        k_strip_k4p75 = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_k4p75"); k_strip_k4p875 = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_k4p875"); k_strip_k5p125 = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_k5p125");
        k_strip_even_le48 = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_even_le48"); k_strip_even_gt48 = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_even_gt48"); k_strip_b18_k4 = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_b18_k4");
        k_strip_generic = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_generic"); k_strip_b18_generic = gk(mod_prefill, "xefitq_v4_strip_s8_zeroslm_b18_generic");
        k_rot_f16 = gk(mod_prefill, "xefitq_v4_prefill_rot_f16"); k_rot_f16_multi2 = gk(mod_prefill, "xefitq_v4_prefill_rot_f16_multi2"); k_rot_f16_multi3 = gk(mod_prefill, "xefitq_v4_prefill_rot_f16_multi3");
        k_rot_f16_multi2_mwg_h2 = gk(mod_prefill, "xefitq_v4_prefill_rot_f16_multi2_mwg_h2"); k_rot_f16_multi3_mwg_h2 = gk(mod_prefill, "xefitq_v4_prefill_rot_f16_multi3_mwg_h2"); k_muse_rot_f16_multi4_mwg_h2 = gk(mod_prefill, "xefitq_v4_muse_rot_f16_multi4_mwg_h2"); k_muse_attn_gate_rot_f16_mwg_h2 = gk(mod_prefill, "xefitq_v4_muse_attn_sigmoid_gate_rot_f16_mwg_h2"); k_muse_silu_mul_rot_f16_mwg_h2 = gk(mod_prefill, "xefitq_v4_muse_silu_mul_rot_f16_mwg_h2");
        k_strip_f16 = gk(mod_prefill, "xefitq_v4_strip_f16_generic");
        k_strip_f16_vnni_k5 = gk(mod_prefill, "xefitq_v4_strip_f16_vnni_k5"); k_strip_f16_vnni_k5p5 = gk(mod_prefill, "xefitq_v4_strip_f16_vnni_k5p5");
        k_strip_f16_vnni_k6 = gk(mod_prefill, "xefitq_v4_strip_f16_vnni_k6"); k_strip_f16_vnni_generic = gk(mod_prefill, "xefitq_v4_strip_f16_vnni_generic");
        k_gemm_s8s8_32x32 = gk(mod_prefill, "xefitq_v4_gemm_s8s8_32x32_h128_epilogue"); k_gemm_s8s8_128x128 = gk(mod_prefill, "xefitq_v4_gemm_s8s8_128x128_h128_epilogue");
        k_gemm_s8s8_g128_32x32 = gk(mod_prefill, "xefitq_v4_gemm_s8s8_g128_32x32_h128_epilogue"); k_gemm_s8s8_g128_128x128 = gk(mod_prefill, "xefitq_v4_gemm_s8s8_g128_128x128_h128_epilogue");
        k_gemm_s8s8_kslice = gk(mod_prefill, "xefitq_v4_gemm_s8s8_32x32_h128_kslice"); k_gemm_f16_32x32 = gk(mod_prefill, "xefitq_v4_gemm_f16_32x32_h128_epilogue");
        k_gemm_f16_vnni_32x32 = gk(mod_prefill, "xefitq_v4_gemm_f16_vnni_32x32_h128_epilogue"); k_gemm_f16_vnni_128x128 = gk(mod_prefill, "xefitq_v4_gemm_f16_vnni_128x128_h128_epilogue");
        k_direct_reg_m32_k4 = gk(mod_prefill, "xefitq_v4_direct_reg_s8s8_m32_k4");
        k_moe_bucket_xmx_m128_k4 = gk(mod_prefill, "xefitq_v4_moe_bucket_xmx_m128_k4"); k_moe_bucket_xmx_m128_n512_k4 = gk(mod_prefill, "xefitq_v4_moe_bucket_xmx_m128_n512_k4"); k_moe_bucket_xmx_m128_n512_k3 = gk(mod_prefill, "xefitq_v4_moe_bucket_xmx_m128_n512_k3");

        try {
            mod_batch_xmx = l0.load_module(kernel_dir, "xefitq_v4_batch_xmx", kDecFlags);
            static constexpr const char* kBM[11] = {"k2","k2p5","k3","k3p5","k3p75","k4","k4p5","k5","even_le48","even_gt48","generic"};
            for (int i = 0; i < 11; ++i) {
                k_batch_m16[i] = gk(mod_batch_xmx, (std::string("xefitq_v4_batch_xmx_m16_") + kBM[i]).c_str());
                k_batch_m32[i] = gk(mod_batch_xmx, (std::string("xefitq_v4_batch_xmx_m32_") + kBM[i]).c_str());
            }
            k_batch_splitk_epi = gk(mod_batch_xmx, "xefitq_v4_batch_xmx_splitk_epilogue");
            static constexpr const char* kBF16[6] = {"k4","k5","k5p5","k6","even_gt48","generic"};
            for (int i = 0; i < 6; ++i) {
                k_batch_f16_m16[i] = gk(mod_batch_xmx, (std::string("xefitq_v4_batch_xmx_f16_m16_") + kBF16[i]).c_str());
                k_batch_f16_m32[i] = gk(mod_batch_xmx, (std::string("xefitq_v4_batch_xmx_f16_m32_") + kBF16[i]).c_str());
            }
            k_batch_f16_splitk_epi = gk(mod_batch_xmx, "xefitq_v4_batch_xmx_f16_splitk_epilogue");
            k_dense_batch_f16_m16_even_h2 = gk(mod_batch_xmx, "xefitq_v4_dense_batch_xmx_f16_m16_even_h2"); k_pair_batch_f16_m16_even_h2 = gk(mod_batch_xmx, "xefitq_v4_pair_batch_xmx_f16_m16_even_h2"); k_triple_batch_f16_m16_even_h2 = gk(mod_batch_xmx, "xefitq_v4_triple_batch_xmx_f16_m16_even_h2"); k_quad_batch_f16_m16_even_h2 = gk(mod_batch_xmx, "xefitq_v4_quad_batch_xmx_f16_m16_even_h2");
        } catch (...) {
            mod_batch_xmx = nullptr; k_batch_splitk_epi = nullptr; k_batch_f16_splitk_epi = nullptr; k_dense_batch_f16_m16_even_h2 = k_pair_batch_f16_m16_even_h2 = k_triple_batch_f16_m16_even_h2 = k_quad_batch_f16_m16_even_h2 = nullptr;
            for (int i = 0; i < 11; ++i) k_batch_m16[i] = k_batch_m32[i] = nullptr;
            for (int i = 0; i < 6; ++i) k_batch_f16_m16[i] = k_batch_f16_m32[i] = nullptr;
        }

        try {
            mod_moe = l0.load_module(kernel_dir, "xefitq_v4_moe", kPreFlags);
            try { mod_moe_128 = l0.load_module(kernel_dir, "xefitq_v4_moe_decode128", kDecFlags); } catch (...) { mod_moe_128 = nullptr; }
            ze_module_handle_t m128 = mod_moe_128 ? mod_moe_128 : mod_moe;
            k_moe_grouped_m1_gateup_silu = gk(m128, "xefitq_v4_moe_grouped_m1_gateup_silu"); k_moe_grouped_m1_down = gk(m128, "xefitq_v4_moe_grouped_m1_down");
            k_moe_prerot_m1 = gk(m128, "xefitq_v4_moe_prerot_m1");
            k_moe_grouped_m1_gateup_silu_sh = gk(m128, "xefitq_v4_moe_grouped_m1_gateup_silu_sh");
            k_moe_grouped_m1_down_sh = gk(m128, "xefitq_v4_moe_grouped_m1_down_sh");
            k_moe_verify_m16_gusu_t512_k4 = gk(m128, "xefitq_v4_moe_verify_m16_gusu_t512_k4");
            k_moe_verify_m16_gusu_t512_k3 = gk(m128, "xefitq_v4_moe_verify_m16_gusu_t512_k3");
            k_moe_verify_m16_gusu_t256_k4 = gk(m128, "xefitq_v4_moe_verify_m16_gusu_t256_k4");
            k_moe_verify_m16_gusu_t256_k3 = gk(m128, "xefitq_v4_moe_verify_m16_gusu_t256_k3");
            k_moe_repack_silu_mul = gk(m128, "xefitq_v4_moe_repack_silu_mul"); k_moe_scatter_rows = gk(m128, "xefitq_v4_moe_scatter_rows");
            k_moe_bucket_actq_s8 = gk(m128, "xefitq_v4_moe_bucket_actq_s8"); k_moe_bucket_actq_gu_tok_s8 = gk(m128, "xefitq_v4_moe_bucket_actq_gu_tok_s8");
            k_moe_bucket_actq_gu_tile_s8 = gk(m128, "xefitq_v4_moe_bucket_actq_gu_tile_s8");
            k_moe_bucket_silu_actq_s8 = gk(m128, "xefitq_v4_moe_bucket_silu_actq_s8");
            k_moe_bucket_actq_g128_s8 = gk(m128, "xefitq_v4_moe_bucket_actq_g128_s8"); k_moe_bucket_actq_gu_tok_g128_s8 = gk(m128, "xefitq_v4_moe_bucket_actq_gu_tok_g128_s8");
            k_moe_bucket_silu_actq_g128_s8 = gk(m128, "xefitq_v4_moe_bucket_silu_actq_g128_s8");
            k_moe_bucket_xmx_m32_k4 = gk(m128, "xefitq_v4_moe_bucket_xmx_m32_k4"); k_moe_bucket_xmx_m32_generic = gk(m128, "xefitq_v4_moe_bucket_xmx_m32_generic");
            k_moe_grp_xmx_m32_k4 = gk(m128, "xefitq_v4_moe_grp_xmx_m32_k4"); k_moe_grp_xmx_m32_k3 = gk(m128, "xefitq_v4_moe_grp_xmx_m32_k3");
            k_moe_grp_xmx_m32_g128_k4 = gk(m128, "xefitq_v4_moe_grp_xmx_m32_g128_k4"); k_moe_grp_xmx_m32_g128_k3 = gk(m128, "xefitq_v4_moe_grp_xmx_m32_g128_k3");
            k_moe_grp_xmx_m32_g128_k3p5 = gk(m128, "xefitq_v4_moe_grp_xmx_m32_g128_k3p5"); k_moe_grp_xmx_m32_g128_k5 = gk(m128, "xefitq_v4_moe_grp_xmx_m32_g128_k5");
            k_moe_grp_xmx_m32_g128_generic = gk(m128, "xefitq_v4_moe_grp_xmx_m32_g128_generic");
            k_moe_bucket_xmx_m64_k4 = gk(m128, "xefitq_v4_moe_bucket_xmx_m64_k4"); k_moe_bucket_xmx_m64_k3 = gk(m128, "xefitq_v4_moe_bucket_xmx_m64_k3");
            k_moe_bucket_xmx_m64_n512_k4 = gk(m128, "xefitq_v4_moe_bucket_xmx_m64_n512_k4"); k_moe_bucket_xmx_m64_n512_k3 = gk(mod_moe, "xefitq_v4_moe_bucket_xmx_m64_n512_k3");
            k_moe_pre_m128_t512_k4 = gk(mod_moe, "xefitq_v4_moe_pre_m128_t512_k4"); k_moe_pre_m128_t512_k3 = gk(mod_moe, "xefitq_v4_moe_pre_m128_t512_k3");
            k_moe_pre_m128_t256_k4 = gk(mod_moe, "xefitq_v4_moe_pre_m128_t256_k4"); k_moe_pre_m128_t256_k3 = gk(mod_moe, "xefitq_v4_moe_pre_m128_t256_k3");
            k_moe_pre_m128_t512_silu_k4 = gk(mod_moe, "xefitq_v4_moe_pre_m128_t512_silu_k4"); k_moe_pre_m128_t512_silu_k3 = gk(mod_moe, "xefitq_v4_moe_pre_m128_t512_silu_k3");
            k_moe_pre_m128_t256_silu_k4 = gk(mod_moe, "xefitq_v4_moe_pre_m128_t256_silu_k4"); k_moe_pre_m128_t256_silu_k3 = gk(mod_moe, "xefitq_v4_moe_pre_m128_t256_silu_k3");
            k_moe_pre_m64_g128_t512_k4 = gk(mod_moe, "xefitq_v4_moe_pre_m64_g128_t512_k4"); k_moe_pre_m64_g128_t512_k3 = gk(mod_moe, "xefitq_v4_moe_pre_m64_g128_t512_k3");
            k_moe_pre_m64_g128_t256_k4 = gk(mod_moe, "xefitq_v4_moe_pre_m64_g128_t256_k4"); k_moe_pre_m64_g128_t256_k3 = gk(mod_moe, "xefitq_v4_moe_pre_m64_g128_t256_k3");
            k_moe_pre_m64_g128_t512_silu_k4 = gk(mod_moe, "xefitq_v4_moe_pre_m64_g128_t512_silu_k4"); k_moe_pre_m64_g128_t512_silu_k3 = gk(mod_moe, "xefitq_v4_moe_pre_m64_g128_t512_silu_k3");
            k_moe_pre_m64_g128_t256_silu_k4 = gk(mod_moe, "xefitq_v4_moe_pre_m64_g128_t256_silu_k4"); k_moe_pre_m64_g128_t256_silu_k3 = gk(mod_moe, "xefitq_v4_moe_pre_m64_g128_t256_silu_k3");
            k_moe_pre_m64_g128_t512_generic = gk(mod_moe, "xefitq_v4_moe_pre_m64_g128_t512_generic"); k_moe_pre_m64_g128_t256_generic = gk(mod_moe, "xefitq_v4_moe_pre_m64_g128_t256_generic");
            k_moe_pre_m64_g128_t512_silu_generic = gk(mod_moe, "xefitq_v4_moe_pre_m64_g128_t512_silu_generic"); k_moe_pre_m64_g128_t256_silu_generic = gk(mod_moe, "xefitq_v4_moe_pre_m64_g128_t256_silu_generic");
            k_moe_pre_m64_t256_k4 = gk(mod_moe, "xefitq_v4_moe_pre_m64_t256_k4"); k_moe_pre_m64_t256_k3 = gk(mod_moe, "xefitq_v4_moe_pre_m64_t256_k3");
            k_moe_pre_m64_t512_gusu_k4 = gk(mod_moe, "xefitq_v4_moe_pre_m64_t512_gusu_k4"); k_moe_pre_m64_t512_gusu_k3 = gk(mod_moe, "xefitq_v4_moe_pre_m64_t512_gusu_k3");
            k_moe_pre_m64_t256_gusu_k4 = gk(mod_moe, "xefitq_v4_moe_pre_m64_t256_gusu_k4"); k_moe_pre_m64_t256_gusu_k3 = gk(mod_moe, "xefitq_v4_moe_pre_m64_t256_gusu_k3");
            k_moe_pre_m128_t256_down_atomic_k4 = gk(mod_moe, "xefitq_v4_moe_pre_m128_t256_down_atomic_k4"); k_moe_pre_m128_t256_down_atomic_k3 = gk(mod_moe, "xefitq_v4_moe_pre_m128_t256_down_atomic_k3");
            k_moe_atomic_finish_sh = gk(m128, "xefitq_v4_moe_atomic_finish_sh_bf16");
            k_moe_silu_mul_actq = gk(m128, "xefitq_v4_moe_silu_mul_actq_s8");
            k_moe_gdn_norm_sig_actq = gk(m128, "xefitq_v4_moe_gdn_norm_sig_actq_s8");
            k_moe_attn_gate_mul_actq = gk(m128, "xefitq_v4_moe_attn_gate_mul_actq_s8");
            k_moe_actq_pair = gk(m128, "xefitq_v4_moe_actq_pair_s8");
            k_moe_actq_triple = gk(m128, "xefitq_v4_moe_actq_triple_s8");
            k_moe_bucket_rot_f16 = gk(m128, "xefitq_v4_moe_bucket_rot_f16"); k_moe_bucket_rot_f16_gu = gk(m128, "xefitq_v4_moe_bucket_rot_f16_gu"); k_moe_bucket_silu_rot_f16 = gk(m128, "xefitq_v4_moe_bucket_silu_rot_f16"); k_moe_grp_xmx_f16_m32_generic = gk(m128, "xefitq_v4_moe_grp_xmx_f16_m32_generic");
            k_moe_rot_gu_m1_h2 = gk(m128, "xefitq_v4_moe_rot_gu_m1_h2"); k_moe_grouped_m1_gateup_silu_prerot_h2 = gk(m128, "xefitq_v4_moe_grouped_m1_gateup_silu_prerot_h2"); k_moe_grouped_m1_down_prerot_h2 = gk(m128, "xefitq_v4_moe_grouped_m1_down_prerot_h2"); k_moe_grp_xmx_f16_m32_h2 = gk(m128, "xefitq_v4_moe_grp_xmx_f16_m32_h2");
        } catch (...) {
            mod_moe = mod_moe_128 = nullptr;
            k_moe_grouped_m1_gateup_silu = k_moe_grouped_m1_down = k_moe_repack_silu_mul = k_moe_scatter_rows = nullptr;
            k_moe_prerot_m1 = k_moe_grouped_m1_gateup_silu_sh = k_moe_grouped_m1_down_sh = nullptr;
            k_moe_verify_m16_gusu_t512_k4 = k_moe_verify_m16_gusu_t512_k3 = nullptr;
            k_moe_verify_m16_gusu_t256_k4 = k_moe_verify_m16_gusu_t256_k3 = nullptr;
            k_moe_bucket_actq_s8 = k_moe_bucket_actq_gu_tok_s8 = k_moe_bucket_actq_gu_tile_s8 = k_moe_bucket_silu_actq_s8 = nullptr;
            k_moe_bucket_actq_g128_s8 = k_moe_bucket_actq_gu_tok_g128_s8 = k_moe_bucket_silu_actq_g128_s8 = nullptr;
            k_moe_bucket_xmx_m32_k4 = k_moe_bucket_xmx_m32_generic = k_moe_grp_xmx_m32_k4 = k_moe_grp_xmx_m32_k3 = nullptr;
            k_moe_grp_xmx_m32_g128_k4 = k_moe_grp_xmx_m32_g128_k3 = k_moe_grp_xmx_m32_g128_k3p5 = k_moe_grp_xmx_m32_g128_k5 = k_moe_grp_xmx_m32_g128_generic = nullptr;
            k_moe_bucket_xmx_m64_k4 = k_moe_bucket_xmx_m64_k3 = k_moe_bucket_xmx_m64_n512_k4 = k_moe_bucket_xmx_m64_n512_k3 = nullptr;
            k_moe_pre_m128_t512_k4 = k_moe_pre_m128_t512_k3 = k_moe_pre_m128_t256_k4 = k_moe_pre_m128_t256_k3 = nullptr;
            k_moe_pre_m128_t512_silu_k4 = k_moe_pre_m128_t512_silu_k3 = k_moe_pre_m128_t256_silu_k4 = k_moe_pre_m128_t256_silu_k3 = nullptr;
            k_moe_pre_m64_g128_t512_k4 = k_moe_pre_m64_g128_t512_k3 = k_moe_pre_m64_g128_t256_k4 = k_moe_pre_m64_g128_t256_k3 = nullptr;
            k_moe_pre_m64_g128_t512_silu_k4 = k_moe_pre_m64_g128_t512_silu_k3 = k_moe_pre_m64_g128_t256_silu_k4 = k_moe_pre_m64_g128_t256_silu_k3 = nullptr;
            k_moe_pre_m64_g128_t512_generic = k_moe_pre_m64_g128_t256_generic = k_moe_pre_m64_g128_t512_silu_generic = k_moe_pre_m64_g128_t256_silu_generic = nullptr;
            k_moe_pre_m64_t256_k4 = k_moe_pre_m64_t256_k3 = nullptr;
            k_moe_pre_m64_t512_gusu_k4 = k_moe_pre_m64_t512_gusu_k3 = k_moe_pre_m64_t256_gusu_k4 = k_moe_pre_m64_t256_gusu_k3 = nullptr;
            k_moe_pre_m128_t256_down_atomic_k4 = k_moe_pre_m128_t256_down_atomic_k3 = nullptr;
            k_moe_atomic_finish_sh = k_moe_silu_mul_actq = k_moe_gdn_norm_sig_actq = nullptr;
            k_moe_attn_gate_mul_actq = k_moe_actq_pair = k_moe_actq_triple = nullptr;
            k_moe_bucket_rot_f16 = k_moe_bucket_rot_f16_gu = k_moe_bucket_silu_rot_f16 = k_moe_grp_xmx_f16_m32_generic = k_moe_rot_gu_m1_h2 = k_moe_grouped_m1_gateup_silu_prerot_h2 = k_moe_grouped_m1_down_prerot_h2 = k_moe_grp_xmx_f16_m32_h2 = nullptr;
        }

        loaded = (k_dec_m1_generic != nullptr && k_h128_epilogue != nullptr &&
                  k_gemm_s8s8_32x32 != nullptr);
        return loaded;
    }

    void require_loaded(const char* caller) const {
        if (!loaded) {
            throw std::runtime_error(std::string(caller) +
                ": XeFITQ v4 kernel pack (xefitq_v4_decode / xefitq_v4_prefill) is not loaded");
        }
    }
};

// All hot dispatch wrappers below emit ZERO host sync() calls (G2 replay-safe).
inline void xefitq_v4_launch_rot_m1(
    L0Runtime& l0, const XeFitqV4Kernels& k,
    const void* d_x_bf16, const void* d_suh_bf16, void* d_out_f16,
    int k_dim, int use_suh, int h_in_mode) {
    if (!k.k_rot_f16) throw std::runtime_error("missing xefitq_v4_prefill_rot_f16");
    l0.launch(k.k_rot_f16, 1u, 1u, 1u, 128u, 1u, 1u,
              d_x_bf16, d_suh_bf16, d_out_f16, 1, k_dim, use_suh, h_in_mode);
}

struct XeFitqV4RotM1Cache {
    const void *x = nullptr, *suh = nullptr, *out = nullptr;
    int k_dim = 0, h_in_mode = -1, use_suh = -1;
    void clear() noexcept { x = suh = out = nullptr; k_dim = 0; h_in_mode = -1; use_suh = -1; }
    bool matches(const void* d_x, const void* d_suh, const void* d_out, int k, int h, int suh_mode) const noexcept {
        return x == d_x && suh == d_suh && out == d_out && k_dim == k && h_in_mode == h && use_suh == suh_mode;
    }
    void remember(const void* d_x, const void* d_suh, const void* d_out, int k, int h, int suh_mode) noexcept {
        x = d_x; suh = d_suh; out = d_out; k_dim = k; h_in_mode = h; use_suh = suh_mode;
    }
};

inline void xefitq_v4_rotate_m1_cached(
    L0Runtime& l0, const XeFitqV4Kernels& k, XeFitqV4RotM1Cache& cache,
    const void* d_x_bf16, const void* d_suh_bf16, void* d_out_f16,
    int k_dim, int use_suh, int h_in_mode) {
    if (cache.matches(d_x_bf16, d_suh_bf16, d_out_f16, k_dim, h_in_mode, use_suh)) return;
    xefitq_v4_launch_rot_m1(l0, k, d_x_bf16, d_suh_bf16, d_out_f16, k_dim, use_suh, h_in_mode);
    cache.remember(d_x_bf16, d_suh_bf16, d_out_f16, k_dim, h_in_mode, use_suh);
}

inline const void* xefitq_v4_suh_ptr(const XeFitqV4Linear& w, int& out_use_suh) noexcept {
    if (w.d_suh_f16 != nullptr) { out_use_suh = 2; return w.d_suh_f16; }
    if (w.d_suh_bf16 != nullptr) { out_use_suh = 1; return w.d_suh_bf16; }
    out_use_suh = 0;
    return nullptr;
}

inline int xefitq_v4_choose_m1_ksplits(
    const XeFitqV4Kernels& k, const XeFitqV4Linear& w,
    int n_pad, int k_pad, void* d_partial, size_t partial_bytes) noexcept {
    (void)w;
    if (d_partial == nullptr || k.k_splitk_epilogue == nullptr || n_pad <= 0 || k_pad <= 0) return 1;
    const int gx = (n_pad + 127) / 128;
    const int n_kblk = (k_pad + 127) >> 7;
    const int n_waves = (n_kblk + 3) >> 2;
    if (n_waves <= 1) return 1;
    const size_t max_by_buf = partial_bytes / (static_cast<size_t>(n_pad) * sizeof(float));
    const int cap = static_cast<int>(std::min<size_t>(std::min<size_t>(8u, max_by_buf), static_cast<size_t>(n_waves)));
    if (cap <= 1) return 1;

    static const int env_ks = static_cast<int>(env_int("XE_XEFITQ_M1_KSPLITS", 0, 0, 64));
    if (env_ks > 0) {
        return std::clamp(env_ks, 1, cap);
    }
    // Auto split-K when N under-occupies Xe-cores (target 2 WGs/Xe-core = full 128-GRF wave fill).
    // Wide projections (gx > xe_cores, e.g. mlp_gate_up/conv_in) stay at ks=1 to avoid Partial roundtrips.
    if (gx <= k.xe_cores) {
        const int target_wgs = std::max(1, k.xe_cores * 2);
        const int want = std::max(2, (target_wgs + gx - 1) / gx);
        return std::clamp(want, 1, std::min(8, cap));
    }
    return 1;
}

inline void xefitq_v4_launch_decode_m1_core(
    L0Runtime& l0, const XeFitqV4Kernels& k, const XeFitqV4Linear& w,
    const void* d_x_in, const void* d_suh, int use_suh, int h_in_mode,
    void* d_out_bf16, void* d_partial, int k_splits) {
    k.require_loaded("xefitq_v4_launch_decode_m1_core");
    const int n = static_cast<int>(w.hdr.n_pad);
    const int n_out = static_cast<int>(w.hdr.n_out);
    const int k_dim = static_cast<int>(w.hdr.k_pad);
    const int h_mode = (w.h_out == XeFitqV4HMode::H16) ? 1 : (w.h_out == XeFitqV4HMode::H128 ? 2 : 0);
    if (h_mode == 2 && (n & 127) != 0) {
        throw std::runtime_error("KroQ H_128 decode requires n_pad divisible by 128");
    }
    const uint32_t gx = static_cast<uint32_t>((n + 127) / 128);
    const uint32_t gy = static_cast<uint32_t>(std::max(1, k_splits));
    void* partial_ptr = (gy > 1u) ? d_partial : nullptr;

    bool launched = false;
    if (w.hdr.state_bits == 16u) {
        ze_kernel_handle_t fast_k = nullptr;
        switch (w.hdr.n16) {
            case 24u: fast_k = k.k_dec_m1_k1p5; break;   case 26u: fast_k = k.k_dec_m1_k1p625; break;
            case 28u: fast_k = k.k_dec_m1_k1p75; break;  case 30u: fast_k = k.k_dec_m1_k1p875; break;
            case 32u: fast_k = k.k_dec_m1_k2; break;     case 34u: fast_k = k.k_dec_m1_k2p125; break;
            case 36u: fast_k = k.k_dec_m1_k2p25; break;  case 38u: fast_k = k.k_dec_m1_k2p375; break;
            case 40u: fast_k = k.k_dec_m1_k2p5; break;   case 42u: fast_k = k.k_dec_m1_k2p625; break;
            case 44u: fast_k = k.k_dec_m1_k2p75; break;  case 46u: fast_k = k.k_dec_m1_k2p875; break;
            case 48u: fast_k = k.k_dec_m1_k3; break;     case 50u: fast_k = k.k_dec_m1_k3p125; break;
            case 52u: fast_k = k.k_dec_m1_k3p25; break;  case 54u: fast_k = k.k_dec_m1_k3p375; break;
            case 56u: fast_k = k.k_dec_m1_k3p5; break;   case 58u: fast_k = k.k_dec_m1_k3p625; break;
            case 60u: fast_k = k.k_dec_m1_k3p75; break;  case 62u: fast_k = k.k_dec_m1_k3p875; break;
            case 64u: fast_k = k.k_dec_m1_k4; break;     case 66u: fast_k = k.k_dec_m1_k4p125; break;
            case 68u: fast_k = k.k_dec_m1_k4p25; break;  case 70u: fast_k = k.k_dec_m1_k4p375; break;
            case 72u: fast_k = k.k_dec_m1_k4p5; break;   case 74u: fast_k = k.k_dec_m1_k4p625; break;
            case 76u: fast_k = k.k_dec_m1_k4p75; break;  case 78u: fast_k = k.k_dec_m1_k4p875; break;
            case 80u: fast_k = k.k_dec_m1_k5; break;     case 82u: fast_k = k.k_dec_m1_k5p125; break;
            case 84u: fast_k = k.k_dec_m1_k5p25; break;  case 86u: fast_k = k.k_dec_m1_k5p375; break;
            case 88u: fast_k = k.k_dec_m1_k5p5; break;   case 90u: fast_k = k.k_dec_m1_k5p625; break;
            case 92u: fast_k = k.k_dec_m1_k5p75; break;  case 94u: fast_k = k.k_dec_m1_k5p875; break;
            case 96u: fast_k = k.k_dec_m1_k6; break;     default: break;
        }
        if (fast_k != nullptr) {
            l0.launch(fast_k, gx, gy, 1u, 512u, 1u, 1u,
                      w.d_payload, d_x_in, d_suh, w.d_svh_f16, d_out_bf16, partial_ptr,
                      n, n_out, k_dim, use_suh, h_in_mode, h_mode);
            launched = true;
        }
    }
    if (!launched) {
        const int ka = static_cast<int>(w.hdr.n16 >> 4);
        const uint32_t mask16 = static_cast<uint32_t>(w.hdr.mask16);
        const uint32_t total_u16 = w.hdr.n16;
        const int is_b18 = (w.hdr.state_bits == 18u) ? 1 : 0;
        l0.launch(k.k_dec_m1_generic, gx, gy, 1u, 512u, 1u, 1u,
                  w.d_payload, d_x_in, d_suh, w.d_svh_f16, d_out_bf16, partial_ptr,
                  n, n_out, k_dim, ka, mask16, total_u16, is_b18, use_suh, h_in_mode, h_mode);
    }
    if (gy > 1u) {
        l0.launch(k.k_splitk_epilogue, gx, 1u, 1u, 128u, 1u, 1u,
                  partial_ptr, w.d_svh_f16, d_out_bf16, n, n_out, static_cast<int>(gy), h_mode);
    }
}

inline bool xefitq_v4_s32_m1_enabled() {
    static const bool disabled = env_bool("XE_XEFITQ_NO_S32_M1");
    return !disabled;
}

inline void xefitq_v4_launch_rot_x_m1(
    L0Runtime& l0, const XeFitqV4Kernels& k,
    const void* d_x_in,
    const void* d_suh0, const void* d_suh1, const void* d_suh2, const void* d_suh3,
    void* d_out_f32, int k_dim, int n_mats,
    int use_suh0, int use_suh1, int use_suh2, int use_suh3, int h_in_mode) {
    l0.launch(k.k_rot_x_m1, static_cast<uint32_t>(k_dim >> 7), static_cast<uint32_t>(n_mats), 1u, 32u, 1u, 1u,
              d_x_in, d_suh0, d_suh1, d_suh2, d_suh3, d_out_f32,
              k_dim, use_suh0, use_suh1, use_suh2, use_suh3, h_in_mode);
}

inline void xefitq_v4_launch_decode_m1_fused(
    L0Runtime& l0, const XeFitqV4Kernels& k, const XeFitqV4Linear& w,
    const void* d_x_bf16, const void* d_suh, int use_suh,
    void* d_out_bf16, void* d_partial = nullptr, size_t partial_bytes = 0) {
    const int n = static_cast<int>(w.hdr.n_pad);
    const int n_out = static_cast<int>(w.hdr.n_out);
    const int k_dim = static_cast<int>(w.hdr.k_pad);
    const int h_in_mode = (w.h_in == XeFitqV4HMode::H128) ? 2 : (w.h_in == XeFitqV4HMode::H16 ? 1 : 0);
    const int ks = xefitq_v4_choose_m1_ksplits(k, w, n, k_dim, d_partial, partial_bytes);
    if (xefitq_v4_s32_m1_enabled() && w.hdr.state_bits == 16u &&
        (w.hdr.n16 & 1u) == 0u && w.hdr.n16 >= 12u && w.hdr.n16 <= 96u &&
        k_dim > 0 && (k_dim & 127) == 0 && k.k_rot_x_m1 != nullptr && d_partial != nullptr) {
        ze_kernel_handle_t s32_k = nullptr;
        bool is_gen_even = false;
        if (w.hdr.n16 == 64u) s32_k = k.k_dec_m1_s32_k4;
        else if (w.hdr.n16 == 48u) s32_k = k.k_dec_m1_s32_k3;
        else if (w.hdr.n16 == 56u && w.hdr.mask16 == 0xAAAAu) s32_k = k.k_dec_m1_s32_k3p5;
        else if (w.hdr.n16 == 80u) s32_k = k.k_dec_m1_s32_k5;
        else if (w.hdr.n16 == 96u && w.hdr.mask16 == 0u) s32_k = k.k_dec_m1_s32_k6_h2;
        if (s32_k == nullptr && k.k_dec_m1_s32_gen_even != nullptr) {
            s32_k = k.k_dec_m1_s32_gen_even;
            is_gen_even = true;
        }
        const size_t part_bytes = (ks > 1) ? (static_cast<size_t>(n) * static_cast<size_t>(ks) * sizeof(float)) : 0u;
        const size_t xr_off = (part_bytes + 255u) & ~static_cast<size_t>(255u);
        const size_t xr_bytes = static_cast<size_t>(k_dim) * sizeof(float);
        if (s32_k != nullptr && xr_off + xr_bytes <= partial_bytes) {
            k.require_loaded("xefitq_v4_launch_decode_m1_fused");
            const int h_mode = (w.h_out == XeFitqV4HMode::H16) ? 1 : (w.h_out == XeFitqV4HMode::H128 ? 2 : 0);
            if (h_mode == 2 && (n & 127) != 0) {
                throw std::runtime_error("KroQ H_128 decode requires n_pad divisible by 128");
            }
            const uint32_t gx = static_cast<uint32_t>((n + 127) / 128);
            const uint32_t gy = static_cast<uint32_t>(std::max(1, ks));
            void* partial_ptr = (gy > 1u) ? d_partial : nullptr;
            void* d_xrot = static_cast<char*>(d_partial) + xr_off;
            xefitq_v4_launch_rot_x_m1(l0, k, d_x_bf16, d_suh, d_suh, d_suh, d_suh,
                                      d_xrot, k_dim, 1, use_suh, use_suh, use_suh, use_suh, h_in_mode);
            if (is_gen_even) {
                l0.launch(s32_k, gx, gy, 1u, 1024u, 1u, 1u,
                          w.d_payload, d_xrot, w.d_svh_f16, d_out_bf16, partial_ptr,
                          n, n_out, k_dim, h_mode, static_cast<uint32_t>(w.hdr.n16), static_cast<uint32_t>(w.hdr.mask16));
            } else {
                l0.launch(s32_k, gx, gy, 1u, 1024u, 1u, 1u,
                          w.d_payload, d_xrot, w.d_svh_f16, d_out_bf16, partial_ptr,
                          n, n_out, k_dim, h_mode);
            }
            if (gy > 1u) {
                l0.launch(k.k_splitk_epilogue, gx, 1u, 1u, 128u, 1u, 1u,
                          partial_ptr, w.d_svh_f16, d_out_bf16, n, n_out, static_cast<int>(gy), h_mode);
            }
            return;
        }
    }
    xefitq_v4_launch_decode_m1_core(l0, k, w, d_x_bf16, d_suh, use_suh, h_in_mode, d_out_bf16, d_partial, ks);
}

inline void xefitq_v4_launch_decode_m1(
    L0Runtime& l0, const XeFitqV4Kernels& k, const XeFitqV4Linear& w,
    const void* d_x_h16, void* d_out_bf16) {
    xefitq_v4_launch_decode_m1_core(l0, k, w, d_x_h16, nullptr, /*use_suh=*/0, /*h_in_mode=*/-1,
                                    d_out_bf16, nullptr, /*k_splits=*/1);
}

inline bool xefitq_v4_can_pair_gateup_silu(const XeFitqV4Linear& w_gate, const XeFitqV4Linear& w_up,
                                           bool has_down_lora, const XeFitqV4EnvFlags& env) noexcept {
    if (env.no_fuse || has_down_lora) return false;
    return w_gate.valid() && w_up.valid() &&
           w_gate.hdr.n_pad == w_up.hdr.n_pad && w_gate.hdr.k_pad == w_up.hdr.k_pad &&
           w_gate.hdr.n_out == w_gate.hdr.n_pad && w_up.hdr.n_out == w_up.hdr.n_pad &&
           w_gate.hdr.state_bits == 16u && w_up.hdr.state_bits == 16u &&
           w_gate.hdr.n16 == 64u && w_up.hdr.n16 == 64u &&
           !w_gate.hdr.use_h128_out() && !w_up.hdr.use_h128_out();
}

inline void xefitq_v4_launch_pair_gateup_silu(
    L0Runtime& l0, const XeFitqV4Kernels& k,
    const XeFitqV4Linear& w_gate, const XeFitqV4Linear& w_up,
    const void* d_x_raw_f16, const void* d_suh_f16, void* d_out_bf16,
    int apply_in_h16, int apply_out_h16) {
    if (!k.k_pair_gateup_silu) throw std::runtime_error("missing xefitq_v4_pair_dec_gateup_silu");
    const int n = static_cast<int>(w_gate.hdr.n_pad);
    const int k_dim = static_cast<int>(w_gate.hdr.k_pad);
    const uint32_t gx = static_cast<uint32_t>((n + 15) / 16);
    l0.launch(k.k_pair_gateup_silu, gx, 1u, 1u, 256u, 1u, 1u,
              w_gate.d_payload, w_up.d_payload, d_x_raw_f16, d_suh_f16,
              w_gate.d_svh_f16, w_up.d_svh_f16, d_out_bf16, n, k_dim, apply_in_h16, apply_out_h16);
}

inline void xefitq_v4_launch_triple_qkv(
    L0Runtime& l0, const XeFitqV4Kernels& k,
    const XeFitqV4Linear& w_q, const XeFitqV4Linear& w_k, const XeFitqV4Linear& w_v,
    const void* d_x_raw_f16, const void* d_suh_f16,
    void* d_out_q, void* d_out_k, void* d_out_v,
    int apply_in_h16, int apply_out_h16, const XeFitqV4EnvFlags& env) {
    const bool can_fuse = !env.no_fuse && k.k_triple_qkv != nullptr &&
                          w_q.hdr.state_bits == 16u && w_k.hdr.state_bits == 16u && w_v.hdr.state_bits == 16u &&
                          w_q.hdr.n16 == 64u && w_k.hdr.n16 == 64u && w_v.hdr.n16 == 64u &&
                          w_q.hdr.n_out == w_q.hdr.n_pad && w_k.hdr.n_out == w_k.hdr.n_pad && w_v.hdr.n_out == w_v.hdr.n_pad &&
                          w_k.hdr.n_pad == w_v.hdr.n_pad && w_q.hdr.n_pad >= w_k.hdr.n_pad &&
                          !w_q.hdr.use_h128_out() && !w_k.hdr.use_h128_out() && !w_v.hdr.use_h128_out();
    if (can_fuse) {
        const int n_q = static_cast<int>(w_q.hdr.n_pad);
        const int n_kv = static_cast<int>(w_k.hdr.n_pad);
        const int k_dim = static_cast<int>(w_q.hdr.k_pad);
        const uint32_t gx = static_cast<uint32_t>((n_q + 15) / 16);
        l0.launch(k.k_triple_qkv, gx, 1u, 1u, 256u, 1u, 1u,
                  w_q.d_payload, w_k.d_payload, w_v.d_payload, d_x_raw_f16, d_suh_f16,
                  w_q.d_svh_f16, w_k.d_svh_f16, w_v.d_svh_f16, d_out_q, d_out_k, d_out_v,
                  n_q, n_kv, k_dim, apply_in_h16, apply_out_h16);
        return;
    }
    xefitq_v4_launch_decode_m1(l0, k, w_q, d_x_raw_f16, d_out_q);
    xefitq_v4_launch_decode_m1(l0, k, w_k, d_x_raw_f16, d_out_k);
    xefitq_v4_launch_decode_m1(l0, k, w_v, d_x_raw_f16, d_out_v);
}

inline void xefitq_v4_launch_verify_m2_16(
    L0Runtime& l0, const XeFitqV4Kernels& k, const XeFitqV4Linear& w,
    const void* d_a_i8, const void* d_a_sc, void* d_c_bf16, int m_rows,
    int ldc = 0, int col_off = 0) {
    if (m_rows <= 0) return;
    const int n = static_cast<int>(w.hdr.n_pad);
    const int n_out = static_cast<int>(w.hdr.n_out);
    const int k_dim = static_cast<int>(w.hdr.k_pad);
    const int eff_ldc = (ldc > 0) ? ldc : n_out;
    const int apply_h128 = w.hdr.use_h128_out() ? 1 : 0;
    const float eff_g = w.scales_folded_into_svh ? 1.0f : w.g_scale;
    const float w_scale = kXeFitqV4Scale3600 * eff_g;
    const bool need_h128 = (apply_h128 != 0) || eff_ldc != n || col_off != 0 ||
                           n_out != n || !w.scales_folded_into_svh;
    ze_kernel_handle_t vk_plain = (w.hdr.n16 == 32u) ? k.k_verify_m16_k2
                                : ((w.hdr.n16 == 48u) ? k.k_verify_m16_k3 : k.k_verify_m16_k4);
    ze_kernel_handle_t vk_h128  = (w.hdr.n16 == 32u) ? k.k_verify_m16_h128_k2
                                : ((w.hdr.n16 == 48u) ? k.k_verify_m16_h128_k3 : k.k_verify_m16_h128_k4);
    const uint32_t gy = static_cast<uint32_t>((m_rows + 15) / 16);
    if (need_h128 || vk_plain == nullptr) {
        if (!vk_h128) throw std::runtime_error("missing xefitq_v4_xmx_m16_i8_verify_h128 kernel");
        if (apply_h128 != 0 && (n & 127) != 0) {
            throw std::runtime_error("KroQ H_128 verify requires n_pad divisible by 128");
        }
        const uint32_t gx = static_cast<uint32_t>((n + 127) / 128);
        l0.launch(vk_h128, gx, gy, 1u, 128u, 1u, 1u,
                  d_a_i8, d_a_sc, w.d_payload, w.d_svh_f16, d_c_bf16,
                  m_rows, k_dim, n, n_out, eff_ldc, col_off, w_scale, apply_h128);
        return;
    }
    const uint32_t gx = static_cast<uint32_t>((n + 63) / 64);
    l0.launch(vk_plain, gx, gy, 1u, 64u, 1u, 1u,
              d_a_i8, d_a_sc, w.d_payload, w.d_svh_f16, d_c_bf16, m_rows, k_dim, n);
}

// Prefill actq, strip_s8, and FP16 exact launch helpers live in xefitq_v4_prefill_dispatch.hpp (included below).

#endif // XE_SAFETENSORS_CPU_ONLY

} // namespace xe2

#include "xefitq_v4_zipf_dispatch.hpp"
#include "xefitq_v4_prefill_dispatch.hpp"
