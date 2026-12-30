// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "xefitq_v4_dispatch.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>

namespace xe2 {

#ifndef XE_SAFETENSORS_CPU_ONLY

inline void xefitq_v4_launch_prefill_actq(
    L0Runtime& l0, const XeFitqV4Kernels& k,
    const void* d_x_bf16, const void* d_suh_bf16, void* d_out_s8, void* d_sx_f32,
    int m_rows, int k_dim, bool use_h128, int use_suh) {
    if (m_rows <= 0) return;
    ze_kernel_handle_t ak = use_h128 ? k.k_actq_had128 : k.k_actq_had16;
    if (!ak) throw std::runtime_error("missing xefitq_v4_prefill actq kernel");
    l0.launch(ak, static_cast<uint32_t>(m_rows), 1u, 1u, 128u, 1u, 1u,
              d_x_bf16, d_suh_bf16, d_out_s8, d_sx_f32, m_rows, k_dim, use_suh);
}

inline void xefitq_v4_launch_prefill_actq_g128(
    L0Runtime& l0, const XeFitqV4Kernels& k,
    const void* d_x_bf16, const void* d_suh, void* d_out_s8, void* d_sx_g128_f32,
    int m_rows, int k_dim, bool use_h128, int use_suh) {
    if (m_rows <= 0) return;
    ze_kernel_handle_t ak = use_h128 ? k.k_actq_had128_g128 : k.k_actq_had16_g128;
    if (!ak) throw std::runtime_error("missing xefitq_v4_prefill actq g128 kernel");
    const uint32_t m_tiles = static_cast<uint32_t>((m_rows + 15) >> 4);
    const uint32_t n128 = static_cast<uint32_t>(k_dim >> 7);
    const uint32_t gx = (m_tiles * n128 + 7u) >> 3;
    l0.launch(ak, gx, 1u, 1u, 128u, 1u, 1u,
              d_x_bf16, d_suh, d_out_s8, d_sx_g128_f32, m_rows, k_dim, use_suh);
}

inline void xefitq_v4_launch_prefill_actq_g128_multi2(
    L0Runtime& l0, const XeFitqV4Kernels& k,
    const void* d_x_bf16, const void* d_suh0, const void* d_suh1,
    void* d_out0_s8, void* d_sx0_f32, void* d_out1_s8, void* d_sx1_f32,
    int m_rows, int k_dim, int use_suh0, int use_suh1) {
    if (m_rows <= 0) return;
    if (!k.k_actq_had128_g128_multi2) throw std::runtime_error("missing xefitq_v4_prefill_had128_actq_g128_s8_multi2");
    const uint32_t m_tiles = static_cast<uint32_t>((m_rows + 15) >> 4);
    const uint32_t n128 = static_cast<uint32_t>(k_dim >> 7);
    const uint32_t gx = (m_tiles * n128 + 7u) >> 3;
    l0.launch(k.k_actq_had128_g128_multi2, gx, 1u, 1u, 128u, 1u, 1u,
              d_x_bf16, d_suh0, d_suh1, d_out0_s8, d_sx0_f32, d_out1_s8, d_sx1_f32,
              m_rows, k_dim, use_suh0, use_suh1);
}

inline void xefitq_v4_launch_prefill_actq_g128_multi3(
    L0Runtime& l0, const XeFitqV4Kernels& k,
    const void* d_x_bf16, const void* d_suh0, const void* d_suh1, const void* d_suh2,
    void* d_out0_s8, void* d_sx0_f32, void* d_out1_s8, void* d_sx1_f32, void* d_out2_s8, void* d_sx2_f32,
    int m_rows, int k_dim, int use_suh0, int use_suh1, int use_suh2) {
    if (m_rows <= 0) return;
    if (!k.k_actq_had128_g128_multi3) throw std::runtime_error("missing xefitq_v4_prefill_had128_actq_g128_s8_multi3");
    const uint32_t m_tiles = static_cast<uint32_t>((m_rows + 15) >> 4);
    const uint32_t n128 = static_cast<uint32_t>(k_dim >> 7);
    const uint32_t gx = (m_tiles * n128 + 7u) >> 3;
    l0.launch(k.k_actq_had128_g128_multi3, gx, 1u, 1u, 128u, 1u, 1u,
              d_x_bf16, d_suh0, d_suh1, d_suh2,
              d_out0_s8, d_sx0_f32, d_out1_s8, d_sx1_f32, d_out2_s8, d_sx2_f32,
              m_rows, k_dim, use_suh0, use_suh1, use_suh2);
}

inline void xefitq_v4_launch_prefill_gdn_norm_sig_actq_g128(
    L0Runtime& l0, const XeFitqV4Kernels& k,
    const void* d_o_bf16, const void* d_z_bf16, const void* d_norm_w_bf16, const void* d_suh,
    void* d_out_s8, void* d_sx_f32,
    int z_offset, int z_stride, int hv, int ms, int m_off, int m_total, float eps, int use_suh) {
    if (ms <= 0 || hv <= 0) return;
    if (!k.k_gdn_norm_sig_actq_g128) throw std::runtime_error("missing xefitq_v4_prefill_gdn_norm_sig_had128_actq_g128_s8");
    const uint32_t m_tiles = static_cast<uint32_t>((ms + 15) >> 4);
    const uint32_t gx = (m_tiles * static_cast<uint32_t>(hv) + 7u) >> 3;
    l0.launch(k.k_gdn_norm_sig_actq_g128, gx, 1u, 1u, 128u, 1u, 1u,
              d_o_bf16, d_z_bf16, d_norm_w_bf16, d_suh, d_out_s8, d_sx_f32,
              z_offset, z_stride, hv, ms, m_off, m_total, eps, use_suh);
}

inline void xefitq_v4_launch_prefill_attn_gate_actq_g128(
    L0Runtime& l0, const XeFitqV4Kernels& k,
    const void* d_attn_bf16, const void* d_gate_bf16, const void* d_suh,
    void* d_out_s8, void* d_sx_f32, int m_rows, int k_dim, int use_suh) {
    if (m_rows <= 0) return;
    if (!k.k_attn_gate_actq_g128) throw std::runtime_error("missing xefitq_v4_prefill_attn_gate_had128_actq_g128_s8");
    const uint32_t m_tiles = static_cast<uint32_t>((m_rows + 15) >> 4);
    const uint32_t n128 = static_cast<uint32_t>(k_dim >> 7);
    const uint32_t gx = (m_tiles * n128 + 7u) >> 3;
    l0.launch(k.k_attn_gate_actq_g128, gx, 1u, 1u, 128u, 1u, 1u,
              d_attn_bf16, d_gate_bf16, d_suh, d_out_s8, d_sx_f32, m_rows, k_dim, use_suh);
}

inline void xefitq_v4_launch_prefill_silu_mul_actq_g128(
    L0Runtime& l0, const XeFitqV4Kernels& k,
    const void* d_gateup_bf16, const void* d_suh,
    void* d_out_s8, void* d_sx_f32, int m_rows, int k_dim, int row_stride, int use_suh) {
    if (m_rows <= 0) return;
    if (!k.k_silu_mul_actq_g128) throw std::runtime_error("missing xefitq_v4_prefill_silu_mul_had128_actq_g128_s8");
    const uint32_t m_tiles = static_cast<uint32_t>((m_rows + 15) >> 4);
    const uint32_t n128 = static_cast<uint32_t>(k_dim >> 7);
    const uint32_t gx = (m_tiles * n128 + 7u) >> 3;
    l0.launch(k.k_silu_mul_actq_g128, gx, 1u, 1u, 128u, 1u, 1u,
              d_gateup_bf16, d_suh, d_out_s8, d_sx_f32, m_rows, k_dim, row_stride, use_suh);
}

inline void xefitq_v4_launch_prefill_silu_mul_actq(
    L0Runtime& l0, const XeFitqV4Kernels& k,
    const void* d_gate_bf16, const void* d_up_bf16, const void* d_suh,
    void* d_out_s8, void* d_sx_f32, int m_rows, int k_dim, int row_stride, int use_suh, int use_h128) {
    if (m_rows <= 0) return;
    if (!k.k_silu_mul_actq) throw std::runtime_error("missing xefitq_v4_prefill_silu_mul_had128_actq_s8");
    l0.launch(k.k_silu_mul_actq, static_cast<uint32_t>(m_rows), 1u, 1u, 256u, 1u, 1u,
              d_gate_bf16, d_up_bf16, d_suh, d_out_s8, d_sx_f32, m_rows, k_dim, row_stride, use_suh, use_h128);
}

inline void xefitq_v4_launch_strip_s8(
    L0Runtime& l0, const XeFitqV4Kernels& k, const XeFitqV4Linear& w,
    void* d_w_i8, void* d_w_sc, int n_begin, int n_cnt, int write_sc) {
    const int k_dim = static_cast<int>(w.hdr.k_pad), n_tiles_n_tot = static_cast<int>(w.hdr.n_pad >> 4);
    const float w_scale = kXeFitqV4Scale3600 * (w.scales_folded_into_svh ? 1.0f : w.g_scale);
    const uint32_t gx = static_cast<uint32_t>((n_cnt + 127) / 128), gy = static_cast<uint32_t>(k_dim >> 5);
    if (w.hdr.state_bits == 18u && w.hdr.n16 == 64u && k.k_strip_b18_k4 != nullptr) {
        l0.launch(k.k_strip_b18_k4, gx, gy, 1u, 128u, 1u, 1u,
                  w.d_payload, d_w_i8, d_w_sc, n_begin, n_cnt, k_dim, n_tiles_n_tot, w_scale, write_sc);
        return;
    }
    if (w.hdr.state_bits == 16u &&
        (w.hdr.p_extra == 0u || w.hdr.mask16 == xefitq_v4_bresenham_mask16(w.hdr.n16 & 15u))) {
        ze_kernel_handle_t sk = nullptr;
        switch (w.hdr.n16) {
            case 32u: sk = k.k_strip_k2; break;     case 40u: sk = k.k_strip_k2p5; break;   case 42u: sk = k.k_strip_k2p625; break; case 44u: sk = k.k_strip_k2p75; break;
            case 46u: sk = k.k_strip_k2p875; break; case 48u: sk = k.k_strip_k3; break;     case 50u: sk = k.k_strip_k3p125; break; case 52u: sk = k.k_strip_k3p25; break;
            case 54u: sk = k.k_strip_k3p375; break; case 56u: sk = k.k_strip_k3p5; break;   case 58u: sk = k.k_strip_k3p625; break; case 60u: sk = k.k_strip_k3p75; break;
            case 62u: sk = k.k_strip_k3p875; break; case 64u: sk = k.k_strip_k4; break;     case 66u: sk = k.k_strip_k4p125; break; case 68u: sk = k.k_strip_k4p25; break;
            case 70u: sk = k.k_strip_k4p375; break; case 72u: sk = k.k_strip_k4p5; break;   case 74u: sk = k.k_strip_k4p625; break; case 76u: sk = k.k_strip_k4p75; break;
            case 78u: sk = k.k_strip_k4p875; break; case 80u: sk = k.k_strip_k5; break;     case 82u: sk = k.k_strip_k5p125; break; default: break;
        }
        if (sk != nullptr) {
            l0.launch(sk, gx, gy, 1u, 128u, 1u, 1u,
                      w.d_payload, d_w_i8, d_w_sc, n_begin, n_cnt, k_dim, n_tiles_n_tot, w_scale, write_sc);
            return;
        }
    }
    const int ka = static_cast<int>(w.hdr.n16 >> 4);
    const uint32_t frac_mask16 = static_cast<uint32_t>(w.hdr.mask16);
    ze_kernel_handle_t gk = nullptr;
    if (w.hdr.state_bits == 16u && (w.hdr.n16 & 1u) == 0u && w.hdr.n16 >= 24u && w.hdr.n16 <= 96u) {
        gk = (w.hdr.n16 <= 48u) ? k.k_strip_even_le48 : k.k_strip_even_gt48;
    }
    if (!gk) gk = (w.hdr.state_bits == 18u) ? k.k_strip_b18_generic : k.k_strip_generic;
    if (!gk) throw std::runtime_error("missing xefitq_v4_strip_s8_zeroslm generic kernel");
    l0.launch(gk, gx, gy, 1u, 128u, 1u, 1u,
              w.d_payload, d_w_i8, d_w_sc, n_begin, n_cnt, k_dim, n_tiles_n_tot, ka, frac_mask16, w_scale, write_sc);
}

inline void xefitq_v4_launch_prefill_fp16_exact(
    L0Runtime& l0, const XeFitqV4Kernels& k, const XeFitqV4Linear& w,
    const void* d_x_bf16, const void* d_suh_bf16, void* d_a_f16, void* d_strip_f16,
    size_t strip_cap_bytes, const void* d_res_bf16, void* d_y_bf16,
    int m_rows, int ldc, int col_off, int use_suh) {
    if (m_rows <= 0) return;
    if (!k.k_rot_f16 || !k.k_strip_f16 || !k.k_gemm_f16_32x32) {
        throw std::runtime_error("missing xefitq_v4 exact FP16 prefill fallback kernels");
    }
    const int n_tot = static_cast<int>(w.hdr.n_pad), n_out = static_cast<int>(w.hdr.n_out), k_dim = static_cast<int>(w.hdr.k_pad);
    const int h_in_mode = (w.h_in == XeFitqV4HMode::H128) ? 2 : (w.h_in == XeFitqV4HMode::H16 ? 1 : 0);
    l0.launch(k.k_rot_f16, static_cast<uint32_t>(m_rows), 1u, 1u, 128u, 1u, 1u,
              d_x_bf16, d_suh_bf16, d_a_f16, m_rows, k_dim, use_suh, h_in_mode);
    const int n_tiles_n_tot = n_tot >> 4, ka = static_cast<int>(w.hdr.n16 >> 4);
    const uint32_t frac_mask16 = static_cast<uint32_t>(w.hdr.mask16);
    const int is_b18 = (w.hdr.state_bits == 18u) ? 1 : 0, apply_h128 = w.hdr.use_h128_out() ? 1 : 0;
    const int has_res = (d_res_bf16 != nullptr) ? 1 : 0;
    const float eff_g = w.scales_folded_into_svh ? 1.0f : w.g_scale;
    const int strip_n = xefitq_v4_strip_n_for_sku(n_tot, k_dim, k.xe_cores, strip_cap_bytes / 2u);
    for (int n_begin = 0; n_begin < n_tot; n_begin += strip_n) {
        const int n_cnt = std::min(strip_n, n_tot - n_begin);
        const uint32_t sgx = static_cast<uint32_t>((n_cnt + 127) / 128), sgy = static_cast<uint32_t>(k_dim >> 4);
        l0.launch(k.k_strip_f16, sgx, sgy, 1u, 128u, 1u, 1u,
                  w.d_payload, d_strip_f16, n_begin, n_cnt, k_dim, n_tiles_n_tot, ka, frac_mask16, is_b18);
        const uint32_t ggy = static_cast<uint32_t>((m_rows + 255) / 256);
        l0.launch(k.k_gemm_f16_32x32, sgx, ggy, 1u, 512u, 1u, 1u,
                  d_a_f16, d_strip_f16, w.d_svh_f16, d_res_bf16, d_y_bf16,
                  m_rows, n_cnt, k_dim, n_begin, ldc, col_off, n_out, eff_g, apply_h128, has_res);
    }
}

inline ze_kernel_handle_t xefitq_v4_select_batch_xmx_kernel(
    const XeFitqV4Kernels& k, int m_rows, const XeFitqV4Header& hdr) noexcept {
    if (hdr.state_bits != 16u || hdr.n16 < 24u || hdr.n16 > 80u) return nullptr;
    const auto* arr = (m_rows > 16) ? k.k_batch_m32 : k.k_batch_m16;
    const uint32_t m16 = static_cast<uint32_t>(hdr.mask16);
    switch (hdr.n16) {
        case 32u: return arr[0]; case 40u: return (m16 == 0xAAAAu) ? arr[1] : arr[8];
        case 48u: return arr[2]; case 56u: return (m16 == 0xAAAAu) ? arr[3] : arr[9];
        case 60u: return (m16 == 0xEEEEu) ? arr[4] : arr[9]; case 64u: return arr[5];
        case 72u: return (m16 == 0xAAAAu) ? arr[6] : arr[9]; case 80u: return arr[7];
        default:  return ((hdr.n16 & 1u) == 0u) ? ((hdr.n16 <= 46u) ? arr[8] : arr[9]) : arr[10];
    }
}

inline bool xefitq_v4_launch_batch_xmx(
    L0Runtime& l0, const XeFitqV4Kernels& k, const XeFitqV4Linear& w,
    const void* d_a_i8, const void* d_sx_f32, const void* d_res_bf16, void* d_y_bf16,
    int m_rows, int ldc, int col_off, float w_scale, void* d_partial = nullptr, size_t partial_cap_bytes = 0) {
    if (m_rows <= 0 || m_rows > 32 || (w.hdr.use_h128_out() && (w.hdr.n_pad & 127u) != 0u)) return false;
    ze_kernel_handle_t bk = xefitq_v4_select_batch_xmx_kernel(k, m_rows, w.hdr);
    if (bk == nullptr) return false;
    const int n_tot = static_cast<int>(w.hdr.n_pad), n_out = static_cast<int>(w.hdr.n_out), k_dim = static_cast<int>(w.hdr.k_pad);
    const int n16 = static_cast<int>(w.hdr.n16), ka = static_cast<int>(w.hdr.n16 >> 4);
    const uint32_t mask16 = static_cast<uint32_t>(w.hdr.mask16), gx = static_cast<uint32_t>((n_tot + 127) / 128);
    const int apply_h128 = w.hdr.use_h128_out() ? 1 : 0, has_res = (d_res_bf16 != nullptr) ? 1 : 0;
    const uint32_t gy = static_cast<uint32_t>((m_rows + ((m_rows > 16) ? 31 : 15)) / ((m_rows > 16) ? 32 : 16));
    int k_splits = 1;
    if (k.k_batch_splitk_epi && d_partial && k_dim >= 512) {
        const int slots = std::max(1, k.xe_cores * 2), bwgs = static_cast<int>(gx * gy), kp = k_dim >> 5;
        const size_t rbytes = static_cast<size_t>((m_rows + 15) & ~15) * static_cast<size_t>(n_tot) * 4u;
        const int max_s = std::min({12, kp / ((bwgs * 2 <= slots) ? 8 : (bwgs < slots ? 48 : 16)), rbytes ? static_cast<int>(std::min<size_t>(partial_cap_bytes, 6u << 20) / rbytes) : 0});
        auto eff = [&](int g) { return static_cast<float>(g) / static_cast<float>(((g + slots - 1) / slots) * slots); };
        float best = eff(bwgs), thresh = best + 0.05f;
        for (int s = 2; (thresh < 0.99f) && s <= max_s; ++s) {
            const float e = eff(bwgs * s) - 0.008f * static_cast<float>(s);
            if (e > best && e > thresh) { best = e; k_splits = s; }
        }
    }
    l0.launch(bk, gx, gy, static_cast<uint32_t>(k_splits), 512u, 1u, 1u,
              d_a_i8, d_sx_f32, w.d_payload, w.d_svh_f16, d_res_bf16, d_y_bf16, d_partial,
              m_rows, n_tot, k_dim, ldc, col_off, n_out, n16, ka, mask16, w_scale, apply_h128, has_res, k_splits);
    if (k_splits > 1)
        l0.launch(k.k_batch_splitk_epi, gx, static_cast<uint32_t>((m_rows + 15) / 16), 1u, 128u, 1u, 1u,
                  d_partial, d_sx_f32, w.d_svh_f16, d_res_bf16, d_y_bf16,
                  m_rows, n_tot, ldc, col_off, n_out, w_scale, apply_h128, has_res, k_splits);
    return true;
}

inline void xefitq_v4_launch_gemm_s8s8(
    L0Runtime& l0, const XeFitqV4Kernels& k, const void* d_a_i8, const void* d_sx_f32, const void* d_strip_i8,
    const void* d_svh_f16, const void* d_res_bf16, void* d_y_bf16, int m_rows, int n_cnt, int k_dim,
    int n_begin, int ldc, int col_off, int n_out, float w_scale, int apply_h128, int has_res) {
    const uint32_t gx = static_cast<uint32_t>((n_cnt + 127) / 128), gy256 = static_cast<uint32_t>((m_rows + 255) / 256);
    const bool use128 = (k.k_gemm_s8s8_128x128 != nullptr) &&
                        (gx * gy256 < static_cast<uint32_t>(k.xe_cores + (k.xe_cores >> 1)));
    l0.launch(use128 ? k.k_gemm_s8s8_128x128 : k.k_gemm_s8s8_32x32,
              gx, use128 ? static_cast<uint32_t>((m_rows + 127) / 128) : gy256, 1u, use128 ? 256u : 512u, 1u, 1u,
              d_a_i8, d_sx_f32, d_strip_i8, d_svh_f16, d_res_bf16, d_y_bf16,
              m_rows, n_cnt, k_dim, n_begin, ldc, col_off, n_out, w_scale, apply_h128, has_res);
}

inline void xefitq_v4_launch_prefill_linear(
    L0Runtime& l0, const XeFitqV4Kernels& k, const XeFitqV4Linear& w,
    const void* d_a_i8, const void* d_sx_f32, void* d_strip_i8, size_t strip_cap_bytes,
    const void* d_res_bf16, void* d_y_bf16, int m_rows, int ldc, int col_off,
    Exl3PrefillDtype policy, bool is_gemma4_12b, const XeFitqV4EnvFlags& env,
    const std::function<void()>& exact_fp16_fallback = {},
    void* d_kslice_i32 = nullptr, size_t kslice_i32_bytes = 0) {
    if (m_rows <= 0) return;
    const XeFitqV4Route route = select_xefitq_v4_route(m_rows, w.hdr, policy, is_gemma4_12b, env);
    if (route == XeFitqV4Route::ExactFp16) {
        if (!exact_fp16_fallback) {
            throw std::runtime_error("XeFITQ exact FP16 fallback requested (e.g. Gemma-4 12B / XE_XEFITQ_PREFILL_FP16) without fallback handler");
        }
        exact_fp16_fallback();
        return;
    }
    const int n_tot = static_cast<int>(w.hdr.n_pad);
    const int n_out = static_cast<int>(w.hdr.n_out);
    const int k_dim = static_cast<int>(w.hdr.k_pad);
    const float eff_g = w.scales_folded_into_svh ? 1.0f : w.g_scale;
    const float w_scale = kXeFitqV4Scale3600 * eff_g;

    if (route == XeFitqV4Route::VerifyXmxM2_16 && d_res_bf16 == nullptr &&
        k.has_verify_m2_16(w, ldc, col_off)) {
        xefitq_v4_launch_verify_m2_16(l0, k, w, d_a_i8, d_sx_f32, d_y_bf16, m_rows, ldc, col_off);
        return;
    }

    if ((route == XeFitqV4Route::DirectRegBatchXmx ||
         (route == XeFitqV4Route::VerifyXmxM2_16 && !env.no_batch_xmx)) &&
        xefitq_v4_launch_batch_xmx(l0, k, w, d_a_i8, d_sx_f32, d_res_bf16, d_y_bf16,
                                   m_rows, ldc, col_off, w_scale, d_strip_i8, strip_cap_bytes)) {
        return;
    }

    if ((route == XeFitqV4Route::DirectRegM16_32 ||
         (route == XeFitqV4Route::DirectRegBatchXmx && !w.hdr.use_h128_out() &&
          w.hdr.n_out == w.hdr.n_pad && w.hdr.state_bits == 16u && w.hdr.n16 == 64u)) &&
        k.k_direct_reg_m32_k4 != nullptr && d_res_bf16 == nullptr) {
        const uint32_t gx = static_cast<uint32_t>((n_tot + 127) / 128);
        const uint32_t gy = static_cast<uint32_t>((m_rows + 31) / 32);
        l0.launch(k.k_direct_reg_m32_k4, gx, gy, 1u, 128u, 1u, 1u,
                  d_a_i8, d_sx_f32, w.d_payload, w.d_svh_f16, d_y_bf16,
                  m_rows, n_tot, k_dim, ldc, col_off, w_scale);
        return;
    }

    if (!k.k_gemm_s8s8_32x32) throw std::runtime_error("missing xefitq_v4_gemm_s8s8_32x32_h128_epilogue");
    const int apply_h128 = w.hdr.use_h128_out() ? 1 : 0;
    const int has_res = (d_res_bf16 != nullptr) ? 1 : 0;

    // Exact INT32 tile-major K-slicing for tall-K projections (e.g. Muse MLP_D K=19968):
    // When 32 concurrent 256x128 WGs exceed the Xe2 L2 working-set cliff (2048*K > L2),
    // splitting K into slices <= k_l2_max keeps W+A hot in L2 for +27%..+53% speedup with ndiff=0.
    static const bool no_kslice = env_bool("XE_XF_NO_KSLICE");
    const int k_l2_max = (k.xe_cores >= 32) ? 13312 : ((k.xe_cores >= 20) ? 8192 : 4096);
    if (!no_kslice && k.k_gemm_s8s8_kslice != nullptr && d_kslice_i32 != nullptr &&
        m_rows >= 256 && k_dim > k_l2_max && (k_dim & 127) == 0 && w.hdr.words_per_tile > 0u) {
        const int k_chunks = (k_dim + k_l2_max - 1) / k_l2_max;
        const int kc = ((k_dim / k_chunks) / 128) * 128;
        if (kc >= 128 && kc < k_dim) {
            const int sn = xefitq_v4_l2_strip_n_s8(n_tot, kc, k.xe_cores, strip_cap_bytes);
            const size_t max_gx = static_cast<size_t>((std::min(sn, n_tot) + 127) / 128);
            const size_t gy = static_cast<size_t>((m_rows + 255) / 256);
            const size_t p32_need = max_gx * gy * 32u * 4096u;
            if (p32_need <= kslice_i32_bytes) {
                const size_t row_k_bytes = static_cast<size_t>(n_tot >> 4) *
                                           static_cast<size_t>(w.hdr.words_per_tile) * 2u;
                for (int n_begin = 0; n_begin < n_tot; n_begin += sn) {
                    const int n_cnt = std::min(sn, n_tot - n_begin);
                    const uint32_t gx = static_cast<uint32_t>((n_cnt + 127) / 128);
                    for (int ki = 0; ki < k_dim; ) {
                        const bool is_first = (ki == 0);
                        const bool is_last  = (ki + kc + kc > k_dim);
                        const int k_cnt = is_last ? (k_dim - ki) : kc;
                        const int mode  = is_first ? 1 : (is_last ? 3 : 2);
                        XeFitqV4Linear w_sub{};
                        w_sub.hdr = w.hdr;
                        w_sub.hdr.k_in  = static_cast<uint32_t>(k_cnt);
                        w_sub.hdr.k_pad = static_cast<uint32_t>(k_cnt);
                        w_sub.h_in = w.h_in;
                        w_sub.h_out = w.h_out;
                        w_sub.d_svh_f16 = w.d_svh_f16;
                        w_sub.g_scale = w.g_scale;
                        w_sub.scales_folded_into_svh = w.scales_folded_into_svh;
                        w_sub.d_payload = static_cast<uint8_t*>(w.d_payload) +
                                          static_cast<size_t>(ki >> 4) * row_k_bytes;
                        xefitq_v4_launch_strip_s8(l0, k, w_sub, d_strip_i8, nullptr, n_begin, n_cnt, 0);
                        l0.launch(k.k_gemm_s8s8_kslice, gx, static_cast<uint32_t>(gy), 1u, 512u, 1u, 1u,
                                  d_a_i8, d_sx_f32, d_strip_i8, w.d_svh_f16,
                                  is_last ? d_res_bf16 : nullptr, d_y_bf16, d_kslice_i32,
                                  m_rows, n_cnt, k_cnt, n_begin, ldc, col_off, n_out,
                                  w_scale, apply_h128, is_last ? has_res : 0, k_dim, ki, mode);
                        ki += k_cnt;
                    }
                }
                return;
            }
        }
    }

    const int strip_n = xefitq_v4_l2_strip_n_s8(n_tot, k_dim, k.xe_cores, strip_cap_bytes);
    for (int n_begin = 0; n_begin < n_tot; n_begin += strip_n) {
        const int n_cnt = std::min(strip_n, n_tot - n_begin);
        xefitq_v4_launch_strip_s8(l0, k, w, d_strip_i8, nullptr, n_begin, n_cnt, 0);
        xefitq_v4_launch_gemm_s8s8(l0, k, d_a_i8, d_sx_f32, d_strip_i8, w.d_svh_f16, d_res_bf16, d_y_bf16,
                                   m_rows, n_cnt, k_dim, n_begin, ldc, col_off, n_out, w_scale, apply_h128, has_res);
    }
}

inline void xefitq_v4_launch_gemm_s8s8_g128(
    L0Runtime& l0, const XeFitqV4Kernels& k, const void* d_a_i8, const void* d_sx_g128_f32, const void* d_strip_i8,
    const void* d_svh_f16, const void* d_res_bf16, void* d_y_bf16, int m_rows, int n_cnt, int k_dim,
    int n_begin, int ldc, int col_off, int n_out, float w_scale, int apply_h128, int has_res) {
    if (!k.k_gemm_s8s8_g128_32x32) throw std::runtime_error("missing xefitq_v4_gemm_s8s8_g128_32x32_h128_epilogue");
    const uint32_t gx = static_cast<uint32_t>((n_cnt + 127) / 128), gy256 = static_cast<uint32_t>((m_rows + 255) / 256);
    const bool use128 = (k.k_gemm_s8s8_g128_128x128 != nullptr) &&
                        (gx * gy256 < static_cast<uint32_t>(k.xe_cores + (k.xe_cores >> 1)));
    l0.launch(use128 ? k.k_gemm_s8s8_g128_128x128 : k.k_gemm_s8s8_g128_32x32,
              gx, use128 ? static_cast<uint32_t>((m_rows + 127) / 128) : gy256, 1u, use128 ? 256u : 512u, 1u, 1u,
              d_a_i8, d_sx_g128_f32, d_strip_i8, d_svh_f16, d_res_bf16, d_y_bf16,
              m_rows, n_cnt, k_dim, n_begin, ldc, col_off, n_out, w_scale, apply_h128, has_res);
}

inline void xefitq_v4_launch_prefill_linear_g128(
    L0Runtime& l0, const XeFitqV4Kernels& k, const XeFitqV4Linear& w,
    const void* d_a_i8, const void* d_sx_g128_f32, void* d_strip_i8, size_t strip_cap_bytes,
    const void* d_res_bf16, void* d_y_bf16, int m_rows, int ldc, int col_off) {
    if (m_rows <= 0) return;
    const int n_tot = static_cast<int>(w.hdr.n_pad);
    const int n_out = static_cast<int>(w.hdr.n_out);
    const int k_dim = static_cast<int>(w.hdr.k_pad);
    const float eff_g = w.scales_folded_into_svh ? 1.0f : w.g_scale;
    const float w_scale = kXeFitqV4Scale3600 * eff_g;
    const int strip_n = xefitq_v4_l2_strip_n_s8(n_tot, k_dim, k.xe_cores, strip_cap_bytes);
    const int apply_h128 = w.hdr.use_h128_out() ? 1 : 0;
    const int has_res = (d_res_bf16 != nullptr) ? 1 : 0;
    for (int n_begin = 0; n_begin < n_tot; n_begin += strip_n) {
        const int n_cnt = std::min(strip_n, n_tot - n_begin);
        xefitq_v4_launch_strip_s8(l0, k, w, d_strip_i8, nullptr, n_begin, n_cnt, 0);
        xefitq_v4_launch_gemm_s8s8_g128(l0, k, d_a_i8, d_sx_g128_f32, d_strip_i8, w.d_svh_f16, d_res_bf16, d_y_bf16,
                                        m_rows, n_cnt, k_dim, n_begin, ldc, col_off, n_out, w_scale, apply_h128, has_res);
    }
}

struct XeFitqV4RowScratch {
    void* d_h16 = nullptr;
    void* d_a8 = nullptr;
    void* d_sx = nullptr;
    void* d_strip = nullptr;
    size_t strip_bytes = 0;
    int max_rows = 256;
    int a8_max_rows = 0; // Optional independent INT8 activation row cap (0 => use max_rows)
};

// Dense-equivalent KRQ1 linear: M=1 specialized/Horner decode, M>1 verify/strip/FP16 fallback.
// When m_rows <= a8_max_rows on L2StripS8S8, hoists actq once across all N-strips.
// When m_rows > a8_max_rows, chooses strip-outer vs row-chunk-outer by memory-traffic cost.
inline void xefitq_v4_launch_linear_rows_ext(
    L0Runtime& l0, const XeFitqV4Kernels& k, const XeFitqV4Linear& w,
    const void* d_x_bf16, const void* d_suh, int use_suh,
    void* d_out_bf16, int m_rows, int ldc, int col_off,
    const XeFitqV4RowScratch& sc, Exl3PrefillDtype policy,
    bool is_gemma4_12b, const XeFitqV4EnvFlags& env) {
    if (m_rows <= 0) return;
    if (!w.valid() || !sc.d_h16 || !sc.d_a8 || !sc.d_sx || !sc.d_strip) {
        throw std::runtime_error("KroQ linear rows: missing weights or scratch");
    }
    k.require_loaded("xefitq_v4_launch_linear_rows_ext");
    const int k_dim = static_cast<int>(w.hdr.k_pad);
    const int n_tot = static_cast<int>(w.hdr.n_pad);
    const int n_out = static_cast<int>(w.hdr.n_out);
    const int eff_ldc = (ldc > 0) ? ldc : n_out;
    const bool use_h128 = (w.h_in == XeFitqV4HMode::H128);
    const int chunk_rows = xefitq_v4_row_chunk_cap(sc.max_rows);
    const int a8_chunk_rows = xefitq_v4_row_chunk_cap(sc.a8_max_rows > 0 ? sc.a8_max_rows : sc.max_rows);
    const XeFitqV4Route route = select_xefitq_v4_route(m_rows, w.hdr, policy, is_gemma4_12b, env);

    if (route == XeFitqV4Route::DecodeM1) {
        void* dst = (col_off > 0)
            ? static_cast<void*>(static_cast<uint16_t*>(d_out_bf16) + col_off)
            : d_out_bf16;
        xefitq_v4_launch_decode_m1_fused(l0, k, w, d_x_bf16, d_suh, use_suh, dst, sc.d_strip, sc.strip_bytes);
        return;
    }
    if (route == XeFitqV4Route::VerifyXmxM2_16 &&
        k.has_verify_m2_16(w, eff_ldc, col_off)) {
        xefitq_v4_launch_prefill_actq(l0, k, d_x_bf16, d_suh, sc.d_a8, sc.d_sx, m_rows, k_dim, use_h128, use_suh);
        xefitq_v4_launch_verify_m2_16(l0, k, w, sc.d_a8, sc.d_sx, d_out_bf16, m_rows, eff_ldc, col_off);
        return;
    }
    if (route == XeFitqV4Route::ExactFp16) {
        if (m_rows <= chunk_rows) {
            xefitq_v4_launch_prefill_fp16_exact(
                l0, k, w, d_x_bf16, d_suh, sc.d_h16, sc.d_strip, sc.strip_bytes,
                /*d_res_bf16=*/nullptr, d_out_bf16, m_rows, eff_ldc, col_off, use_suh);
            return;
        }
        if (!k.k_rot_f16 || !k.k_strip_f16 || !k.k_gemm_f16_32x32) {
            throw std::runtime_error("missing xefitq_v4 exact FP16 prefill fallback kernels");
        }
        const int h_in_mode = (w.h_in == XeFitqV4HMode::H128) ? 2 : (w.h_in == XeFitqV4HMode::H16 ? 1 : 0);
        const int n_tiles_n_tot = n_tot >> 4;
        const int ka = static_cast<int>(w.hdr.n16 >> 4);
        const uint32_t frac_mask16 = static_cast<uint32_t>(w.hdr.mask16);
        const int is_b18 = (w.hdr.state_bits == 18u) ? 1 : 0;
        const int apply_h128 = w.hdr.use_h128_out() ? 1 : 0;
        const float eff_g = w.scales_folded_into_svh ? 1.0f : w.g_scale;
        const int strip_n = xefitq_v4_strip_n_for_sku(n_tot, k_dim, k.xe_cores, sc.strip_bytes / 2u);
        xefitq_v4_for_each_strip_rows(
            m_rows, chunk_rows, n_tot, strip_n,
            [&](int n_begin, int n_cnt) {
                const uint32_t sgx = static_cast<uint32_t>((n_cnt + 127) / 128);
                const uint32_t sgy = static_cast<uint32_t>(k_dim >> 4);
                l0.launch(k.k_strip_f16, sgx, sgy, 1u, 128u, 1u, 1u,
                          w.d_payload, sc.d_strip, n_begin, n_cnt, k_dim, n_tiles_n_tot, ka, frac_mask16, is_b18);
            },
            [&](int n_begin, int n_cnt, int r0, int rows) {
                const void* xr = static_cast<const uint8_t*>(d_x_bf16) + static_cast<size_t>(r0) * static_cast<size_t>(k_dim) * 2u;
                void* yr = static_cast<uint8_t*>(d_out_bf16) + static_cast<size_t>(r0) * static_cast<size_t>(eff_ldc) * 2u;
                l0.launch(k.k_rot_f16, static_cast<uint32_t>(rows), 1u, 1u, 128u, 1u, 1u,
                          xr, d_suh, sc.d_h16, rows, k_dim, use_suh, h_in_mode);
                const uint32_t ggx = static_cast<uint32_t>((n_cnt + 127) / 128);
                const uint32_t ggy = static_cast<uint32_t>((rows + 255) / 256);
                l0.launch(k.k_gemm_f16_32x32, ggx, ggy, 1u, 512u, 1u, 1u,
                          sc.d_h16, sc.d_strip, w.d_svh_f16, nullptr, yr,
                          rows, n_cnt, k_dim, n_begin, eff_ldc, col_off, n_out, eff_g, apply_h128, 0);
            });
        return;
    }

    static const bool no_bigm_hoist_env = env_bool("XE_XF_NO_BIGM_HOIST");
    const bool no_bigm_hoist = (m_rows > chunk_rows) && no_bigm_hoist_env;
    const int eff_i8_cap = no_bigm_hoist ? chunk_rows : a8_chunk_rows;

    if (m_rows <= eff_i8_cap) {
        xefitq_v4_launch_prefill_actq(l0, k, d_x_bf16, d_suh, sc.d_a8, sc.d_sx, m_rows, k_dim, use_h128, use_suh);
        xefitq_v4_launch_prefill_linear(
            l0, k, w, sc.d_a8, sc.d_sx, sc.d_strip, sc.strip_bytes,
            /*d_res_bf16=*/nullptr, d_out_bf16, m_rows, eff_ldc, col_off, policy,
            is_gemma4_12b, env,
            [&]() {
                for (int r0 = 0; r0 < m_rows; r0 += chunk_rows) {
                    const int rows = std::min(chunk_rows, m_rows - r0);
                    const void* xr = static_cast<const uint8_t*>(d_x_bf16) + static_cast<size_t>(r0) * static_cast<size_t>(k_dim) * 2u;
                    void* yr = static_cast<uint8_t*>(d_out_bf16) + static_cast<size_t>(r0) * static_cast<size_t>(eff_ldc) * 2u;
                    xefitq_v4_launch_prefill_fp16_exact(
                        l0, k, w, xr, d_suh, sc.d_h16, sc.d_strip, sc.strip_bytes,
                        /*d_res_bf16=*/nullptr, yr, rows, eff_ldc, col_off, use_suh);
                }
            });
        return;
    }

    // m_rows > eff_i8_cap on L2StripS8S8: pick row-chunk-outer when repeated actq outweighs repeated strip unpack.
    if (!k.k_gemm_s8s8_32x32) throw std::runtime_error("missing xefitq_v4_gemm_s8s8_32x32_h128_epilogue");
    const float eff_g = w.scales_folded_into_svh ? 1.0f : w.g_scale;
    const float w_scale = kXeFitqV4Scale3600 * eff_g;
    const int apply_h128 = w.hdr.use_h128_out() ? 1 : 0;
    const int strip_n = xefitq_v4_l2_strip_n_s8(n_tot, k_dim, k.xe_cores, sc.strip_bytes);
    const int n_strips = (strip_n > 0) ? ((n_tot + strip_n - 1) / strip_n) : 1;
    const int n_rchunks = (m_rows + eff_i8_cap - 1) / eff_i8_cap;
    const bool row_outer = !no_bigm_hoist && n_strips > 1 &&
        (static_cast<size_t>(n_strips - 1) * static_cast<size_t>(m_rows) * 2ULL >
         static_cast<size_t>(n_rchunks - 1) * static_cast<size_t>(n_tot));
    if (row_outer) {
        for (int r0 = 0; r0 < m_rows; r0 += eff_i8_cap) {
            const int rows = std::min(eff_i8_cap, m_rows - r0);
            const void* xr = static_cast<const uint8_t*>(d_x_bf16) + static_cast<size_t>(r0) * static_cast<size_t>(k_dim) * 2u;
            void* yr = static_cast<uint8_t*>(d_out_bf16) + static_cast<size_t>(r0) * static_cast<size_t>(eff_ldc) * 2u;
            xefitq_v4_launch_prefill_actq(l0, k, xr, d_suh, sc.d_a8, sc.d_sx, rows, k_dim, use_h128, use_suh);
            xefitq_v4_launch_prefill_linear(
                l0, k, w, sc.d_a8, sc.d_sx, sc.d_strip, sc.strip_bytes,
                /*d_res_bf16=*/nullptr, yr, rows, eff_ldc, col_off, policy,
                is_gemma4_12b, env);
        }
        return;
    }
    xefitq_v4_for_each_strip_rows(
        m_rows, eff_i8_cap, n_tot, strip_n,
        [&](int n_begin, int n_cnt) {
            xefitq_v4_launch_strip_s8(l0, k, w, sc.d_strip, nullptr, n_begin, n_cnt, 0);
        },
        [&](int n_begin, int n_cnt, int r0, int rows) {
            const void* xr = static_cast<const uint8_t*>(d_x_bf16) + static_cast<size_t>(r0) * static_cast<size_t>(k_dim) * 2u;
            void* yr = static_cast<uint8_t*>(d_out_bf16) + static_cast<size_t>(r0) * static_cast<size_t>(eff_ldc) * 2u;
            xefitq_v4_launch_prefill_actq(l0, k, xr, d_suh, sc.d_a8, sc.d_sx, rows, k_dim, use_h128, use_suh);
            xefitq_v4_launch_gemm_s8s8(l0, k, sc.d_a8, sc.d_sx, sc.d_strip, w.d_svh_f16, nullptr, yr,
                                       rows, n_cnt, k_dim, n_begin, eff_ldc, col_off, n_out, w_scale, apply_h128, 0);
        });
}

inline void xefitq_v4_launch_linear_rows(
    L0Runtime& l0, const XeFitqV4Kernels& k, const XeFitqV4Linear& w,
    const void* d_x_bf16, void* d_out_bf16, int m_rows, const XeFitqV4RowScratch& sc,
    Exl3PrefillDtype policy, const XeFitqV4EnvFlags& env) {
    int use_suh = 0;
    const void* d_suh = xefitq_v4_suh_ptr(w, use_suh);
    xefitq_v4_launch_linear_rows_ext(l0, k, w, d_x_bf16, d_suh, use_suh, d_out_bf16,
                                     m_rows, /*ldc=*/0, /*col_off=*/0, sc, policy,
                                     /*is_gemma4_12b=*/false, env);
}

#endif // XE_SAFETENSORS_CPU_ONLY

} // namespace xe2
