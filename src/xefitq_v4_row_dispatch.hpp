// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

namespace xe2 {

#ifndef XE_SAFETENSORS_CPU_ONLY

struct XeFitqV4RowScratch {
    void* d_h16 = nullptr;
    void* d_a8 = nullptr;
    void* d_sx = nullptr;
    void* d_strip = nullptr;
    size_t strip_bytes = 0;
    int max_rows = 256;
    int a8_max_rows = 0; // Optional independent INT8 activation row cap (0 => use max_rows)
    size_t sx_bytes = 0; // Byte capacity of d_sx; enables per-128-group g128 ActQ+GEMM when >= rows*(k_dim>>7)*4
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
    if (xefitq_v4_route_is_fp16(route)) {
        const bool allow_batch = (route == XeFitqV4Route::DirectRegBatchXmxF16);
        if (m_rows <= chunk_rows) {
            xefitq_v4_launch_prefill_fp16_exact(
                l0, k, w, d_x_bf16, d_suh, sc.d_h16, sc.d_strip, sc.strip_bytes,
                /*d_res_bf16=*/nullptr, d_out_bf16, m_rows, eff_ldc, col_off, use_suh, allow_batch);
            return;
        }
        const int h_in_mode = (w.h_in == XeFitqV4HMode::H128) ? 2 : (w.h_in == XeFitqV4HMode::H16 ? 1 : 0);
        const int apply_h128 = w.hdr.use_h128_out() ? 1 : 0;
        const float eff_g = w.scales_folded_into_svh ? 1.0f : w.g_scale;
        if (k.k_rot_f16 != nullptr && k.has_prefill_f16_vnni() && (k_dim & 31) == 0) {
            const int strip_n = xefitq_v4_l2_strip_n_f16(n_tot, k_dim, k.xe_cores, sc.strip_bytes);
            xefitq_v4_for_each_strip_rows(
                m_rows, chunk_rows, n_tot, strip_n,
                [&](int n_begin, int n_cnt) {
                    xefitq_v4_launch_strip_f16_vnni(l0, k, w, sc.d_strip, n_begin, n_cnt);
                },
                [&](int n_begin, int n_cnt, int r0, int rows) {
                    const void* xr = static_cast<const uint8_t*>(d_x_bf16) + static_cast<size_t>(r0) * static_cast<size_t>(k_dim) * 2u;
                    void* yr = static_cast<uint8_t*>(d_out_bf16) + static_cast<size_t>(r0) * static_cast<size_t>(eff_ldc) * 2u;
                    l0.launch(k.k_rot_f16, static_cast<uint32_t>(rows), 1u, 1u, 128u, 1u, 1u,
                              xr, d_suh, sc.d_h16, rows, k_dim, use_suh, h_in_mode);
                    xefitq_v4_launch_gemm_f16_vnni(
                        l0, k, sc.d_h16, sc.d_strip, w.d_svh_f16, nullptr, yr,
                        rows, n_cnt, k_dim, n_begin, eff_ldc, col_off, n_out, eff_g, apply_h128, 0);
                });
            return;
        }
        if (!k.k_rot_f16 || !k.k_strip_f16 || !k.k_gemm_f16_32x32) {
            throw std::runtime_error("missing xefitq_v4 exact FP16 prefill fallback kernels");
        }
        const int n_tiles_n_tot = n_tot >> 4;
        const int ka = static_cast<int>(w.hdr.n16 >> 4);
        const uint32_t frac_mask16 = static_cast<uint32_t>(w.hdr.mask16);
        const int is_b18 = (w.hdr.state_bits == 18u) ? 1 : 0;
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
    static const bool no_dense_g128 = env_bool("XE_KROQ_NO_DENSE_G128");
    const bool no_bigm_hoist = (m_rows > chunk_rows) && no_bigm_hoist_env;
    const int eff_i8_cap = no_bigm_hoist ? chunk_rows : a8_chunk_rows;
    auto can_g128 = [&](int rows_now) noexcept -> bool {
        if (no_dense_g128 || !k.has_prefill_g128() || (k_dim & 127) != 0) return false;
        const size_t need = static_cast<size_t>(rows_now) * static_cast<size_t>(k_dim >> 7) * sizeof(float);
        return sc.sx_bytes >= need;
    };

    if (m_rows <= eff_i8_cap) {
        if (route == XeFitqV4Route::L2StripS8S8 && can_g128(m_rows)) {
            xefitq_v4_launch_prefill_actq_g128(l0, k, d_x_bf16, d_suh, sc.d_a8, sc.d_sx, m_rows, k_dim, use_h128, use_suh);
            xefitq_v4_launch_prefill_linear_g128(
                l0, k, w, sc.d_a8, sc.d_sx, sc.d_strip, sc.strip_bytes,
                /*d_res_bf16=*/nullptr, d_out_bf16, m_rows, eff_ldc, col_off);
            return;
        }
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
            if (can_g128(rows)) {
                xefitq_v4_launch_prefill_actq_g128(l0, k, xr, d_suh, sc.d_a8, sc.d_sx, rows, k_dim, use_h128, use_suh);
                xefitq_v4_launch_prefill_linear_g128(
                    l0, k, w, sc.d_a8, sc.d_sx, sc.d_strip, sc.strip_bytes,
                    /*d_res_bf16=*/nullptr, yr, rows, eff_ldc, col_off);
            } else {
                xefitq_v4_launch_prefill_actq(l0, k, xr, d_suh, sc.d_a8, sc.d_sx, rows, k_dim, use_h128, use_suh);
                xefitq_v4_launch_prefill_linear(
                    l0, k, w, sc.d_a8, sc.d_sx, sc.d_strip, sc.strip_bytes,
                    /*d_res_bf16=*/nullptr, yr, rows, eff_ldc, col_off, policy,
                    is_gemma4_12b, env);
            }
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
            if (can_g128(rows)) {
                xefitq_v4_launch_prefill_actq_g128(l0, k, xr, d_suh, sc.d_a8, sc.d_sx, rows, k_dim, use_h128, use_suh);
                xefitq_v4_launch_gemm_s8s8_g128(l0, k, sc.d_a8, sc.d_sx, sc.d_strip, w.d_svh_f16, nullptr, yr,
                                                rows, n_cnt, k_dim, n_begin, eff_ldc, col_off, n_out, w_scale, apply_h128, 0);
            } else {
                xefitq_v4_launch_prefill_actq(l0, k, xr, d_suh, sc.d_a8, sc.d_sx, rows, k_dim, use_h128, use_suh);
                xefitq_v4_launch_gemm_s8s8(l0, k, sc.d_a8, sc.d_sx, sc.d_strip, w.d_svh_f16, nullptr, yr,
                                           rows, n_cnt, k_dim, n_begin, eff_ldc, col_off, n_out, w_scale, apply_h128, 0);
            }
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
