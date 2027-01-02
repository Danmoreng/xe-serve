// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace xe2 {

enum class XeFitqZipfLmhKernelKind : uint8_t {
    GenericM1 = 0,
    K3p5M1    = 1,
    K4M1      = 2,
    K4p5M1    = 3,
    K5M1      = 4,
    K6M1      = 5,
    GenEvenM1 = 6,
    K3p5M16   = 7,
    K4M16     = 8,
    K4p5M16   = 9,
    K5M16     = 10,
    K6M16     = 11,
    GenEvenM16 = 12,
};

// Pure-CPU Zipf lm_head kernel route selector (100% testable without GPU).
inline XeFitqZipfLmhKernelKind select_xefitq_v4_zipf_lmhead_kernel(
    uint32_t n16, uint64_t tier_payload_off, uint32_t z_flags, bool batched_m16) noexcept {
    const bool fast_ok = ((z_flags & (1u << 5)) != 0u) && ((z_flags & (1u << 3)) == 0u);
    const bool aligned_u32 = ((tier_payload_off & 1u) == 0u);
    const bool even_ok = fast_ok && aligned_u32 && ((n16 & 1u) == 0u) && (n16 >= 16u) && (n16 <= 96u);
    if (!even_ok) return XeFitqZipfLmhKernelKind::GenericM1;
    if (batched_m16) {
        switch (n16) {
            case 56u: return XeFitqZipfLmhKernelKind::K3p5M16;
            case 64u: return XeFitqZipfLmhKernelKind::K4M16;
            case 72u: return XeFitqZipfLmhKernelKind::K4p5M16;
            case 80u: return XeFitqZipfLmhKernelKind::K5M16;
            case 96u: return XeFitqZipfLmhKernelKind::K6M16;
            default:  return XeFitqZipfLmhKernelKind::GenEvenM16;
        }
    }
    switch (n16) {
        case 56u: return XeFitqZipfLmhKernelKind::K3p5M1;
        case 64u: return XeFitqZipfLmhKernelKind::K4M1;
        case 72u: return XeFitqZipfLmhKernelKind::K4p5M1;
        case 80u: return XeFitqZipfLmhKernelKind::K5M1;
        case 96u: return XeFitqZipfLmhKernelKind::K6M1;
        default:  return XeFitqZipfLmhKernelKind::GenEvenM1;
    }
}

#ifndef XE_SAFETENSORS_CPU_ONLY

inline void xefitq_v4_launch_zipf_embed(
    L0Runtime& l0, const XeFitqV4Kernels& k,
    const void* d_token_ids, const void* d_row_tier, const void* d_block_prefix,
    const void* d_tier_bpw_n16, const void* d_tier_payload_off, const void* d_payload_all,
    const void* d_row_scale, const void* d_row_offset, const void* d_suh_bit1,
    void* d_out_bf16, int m_rows, int vocab, int k_in, int k_pad, int num_tiers, uint32_t z_flags) {
    if (m_rows <= 0) return;
    if (!k.k_zipf_embed) throw std::runtime_error("missing xefitq_v4_zipf_embed_gather_bf16");
    l0.launch(k.k_zipf_embed, static_cast<uint32_t>(m_rows), 1u, 1u, 128u, 1u, 1u,
              d_token_ids, d_row_tier, d_block_prefix, d_tier_bpw_n16, d_tier_payload_off,
              d_payload_all, d_row_scale, d_row_offset, d_suh_bit1, d_out_bf16,
              m_rows, vocab, k_in, k_pad, num_tiers, z_flags);
}

inline void xefitq_v4_launch_zipf_lmhead_tier_m1(
    L0Runtime& l0, const XeFitqV4Kernels& k, const void* d_x_bf16, const void* tp,
    const void* d_row_scale, const void* d_row_offset, const void* d_suh_bit1,
    const void* d_inv_perm, void* d_logits_f32, uint32_t row0, int rows,
    int k_in, int k_pad, uint32_t n16, uint64_t tp_off, uint32_t z_flags) {
    const uint32_t gx = static_cast<uint32_t>((rows + 63) / 64);
    const auto kind = select_xefitq_v4_zipf_lmhead_kernel(n16, tp_off, z_flags, false);
    ze_kernel_handle_t fk = nullptr;
    switch (kind) {
        case XeFitqZipfLmhKernelKind::K3p5M1:    fk = k.k_zipf_lmh_k3p5; break;
        case XeFitqZipfLmhKernelKind::K4M1:      fk = k.k_zipf_lmh_k4; break;
        case XeFitqZipfLmhKernelKind::K4p5M1:    fk = k.k_zipf_lmh_k4p5; break;
        case XeFitqZipfLmhKernelKind::K5M1:      fk = k.k_zipf_lmh_k5; break;
        case XeFitqZipfLmhKernelKind::K6M1:      fk = k.k_zipf_lmh_k6; break;
        default: break;
    }
    if (fk != nullptr) {
        l0.launch(fk, gx, 1u, 1u, 256u, 1u, 1u,
                  d_x_bf16, tp, d_row_scale, d_suh_bit1, d_inv_perm, d_logits_f32,
                  row0, rows, k_in, k_pad, z_flags);
    } else if (kind == XeFitqZipfLmhKernelKind::GenEvenM1 && k.k_zipf_lmh_gen_even != nullptr) {
        l0.launch(k.k_zipf_lmh_gen_even, gx, 1u, 1u, 256u, 1u, 1u,
                  d_x_bf16, tp, d_row_scale, d_suh_bit1, d_inv_perm, d_logits_f32,
                  row0, rows, k_in, k_pad, n16, z_flags);
    } else {
        l0.launch(k.k_zipf_lmh_generic, gx, 1u, 1u, 256u, 1u, 1u,
                  d_x_bf16, tp, d_row_scale, d_row_offset, d_suh_bit1, d_inv_perm, d_logits_f32,
                  row0, rows, k_in, k_pad, n16, z_flags);
    }
}

inline void xefitq_v4_launch_zipf_lmhead(
    L0Runtime& l0, const XeFitqV4Kernels& k, const void* d_x_bf16, const void* d_payload_all,
    const std::vector<uint16_t>& tier_bpw_n16, const std::vector<uint32_t>& tier_offsets,
    const std::vector<uint64_t>& tier_payload_off, const void* d_row_scale, const void* d_row_offset,
    const void* d_suh_bit1, const void* d_inv_perm, void* d_logits_f32,
    int k_in, int k_pad, uint32_t z_flags,
    void* d_zipf_x_rot = nullptr, size_t zipf_x_rot_bytes = 0) {
    if (!k.k_zipf_lmh_generic) throw std::runtime_error("missing xefitq_v4_zipf_lmhead_generic_m1");
    const auto* base = static_cast<const uint16_t*>(d_payload_all);
    const bool fast_ok = ((z_flags & (1u << 5)) != 0u) && ((z_flags & (1u << 3)) == 0u);
    bool use_prerot = (d_zipf_x_rot != nullptr && k_pad > 0 && (k_pad & 255) == 0 &&
                       zipf_x_rot_bytes >= static_cast<size_t>(k_pad) * sizeof(float) &&
                       fast_ok && k.k_zipf_rot_x_m1_h2 != nullptr);
    if (use_prerot) {
        bool any_h2 = false;
        for (size_t t = 0; t < tier_bpw_n16.size(); ++t) {
            if (tier_offsets[t + 1u] <= tier_offsets[t] || (tier_payload_off[t] & 1u) != 0u) continue;
            if ((tier_bpw_n16[t] == 80u && k.k_zipf_lmh_k5_m1_h2 != nullptr) ||
                (tier_bpw_n16[t] == 96u && k.k_zipf_lmh_k6_m1_h2 != nullptr)) {
                any_h2 = true;
                break;
            }
        }
        use_prerot = any_h2;
    }
    if (use_prerot) {
        l0.launch(k.k_zipf_rot_x_m1_h2, static_cast<uint32_t>(k_pad >> 7), 1u, 1u, 16u, 1u, 1u,
                  d_x_bf16, d_suh_bit1, d_zipf_x_rot, k_in, k_pad, z_flags);
    }
    for (size_t t = 0; t < tier_bpw_n16.size(); ++t) {
        const uint32_t row0 = tier_offsets[t];
        const int rows = static_cast<int>(tier_offsets[t + 1u] - row0);
        if (rows <= 0) continue;
        const uint32_t n16 = tier_bpw_n16[t];
        const uint64_t tp_off = tier_payload_off[t];
        const void* tp = base + tp_off;
        if (use_prerot && (tp_off & 1u) == 0u) {
            ze_kernel_handle_t hk = (n16 == 80u) ? k.k_zipf_lmh_k5_m1_h2
                                  : ((n16 == 96u) ? k.k_zipf_lmh_k6_m1_h2 : nullptr);
            if (hk != nullptr) {
                const uint32_t gx = static_cast<uint32_t>((rows + 63) / 64);
                l0.launch(hk, gx, 1u, 1u, 256u, 1u, 1u,
                          d_zipf_x_rot, tp, d_row_scale, d_inv_perm, d_logits_f32, row0, rows, k_pad);
                continue;
            }
        }
        xefitq_v4_launch_zipf_lmhead_tier_m1(
            l0, k, d_x_bf16, tp, d_row_scale, d_row_offset,
            d_suh_bit1, d_inv_perm, d_logits_f32, row0, rows, k_in, k_pad,
            n16, tp_off, z_flags);
    }
}

inline void xefitq_v4_launch_zipf_lmhead_batched(
    L0Runtime& l0, const XeFitqV4Kernels& k, const void* d_x_bf16, const void* d_payload_all,
    const std::vector<uint16_t>& tier_bpw_n16, const std::vector<uint32_t>& tier_offsets,
    const std::vector<uint64_t>& tier_payload_off, const void* d_row_scale, const void* d_row_offset,
    const void* d_suh_bit1, const void* d_inv_perm, void* d_logits_f32,
    int m_rows, int vocab_stride, int k_in, int k_pad, uint32_t z_flags,
    void* d_zipf_x_rot = nullptr, size_t zipf_x_rot_bytes = 0) {
    if (m_rows <= 0) return;
    if (!k.k_zipf_lmh_generic) throw std::runtime_error("missing xefitq_v4_zipf_lmhead_generic_m1");
    const auto* base = static_cast<const uint16_t*>(d_payload_all);
    const auto* x_base = static_cast<const uint16_t*>(d_x_bf16);
    auto* lg_base = static_cast<float*>(d_logits_f32);
    const bool fast_ok = ((z_flags & (1u << 5)) != 0u) && ((z_flags & (1u << 3)) == 0u);
    bool can_prerot16 = (d_zipf_x_rot != nullptr && k_pad > 0 && (k_pad & 255) == 0 &&
                         zipf_x_rot_bytes >= static_cast<size_t>(k_pad) * 32u &&
                         fast_ok && k.k_zipf_rot_x_m16_h2 != nullptr);
    if (can_prerot16) {
        bool any_h2 = false;
        for (size_t t = 0; t < tier_bpw_n16.size(); ++t) {
            if (tier_offsets[t + 1u] <= tier_offsets[t] || (tier_payload_off[t] & 1u) != 0u) continue;
            if ((tier_bpw_n16[t] == 80u && k.k_zipf_lmh_k5_m16_h2 != nullptr) ||
                (tier_bpw_n16[t] == 96u && k.k_zipf_lmh_k6_m16_h2 != nullptr)) {
                any_h2 = true;
                break;
            }
        }
        can_prerot16 = any_h2;
    }
    for (int r0 = 0; r0 < m_rows; r0 += 16) {
        const int rm = std::min(16, m_rows - r0);
        const void* x_blk = x_base + static_cast<size_t>(r0) * static_cast<size_t>(k_in);
        void* lg_blk = lg_base + static_cast<size_t>(r0) * static_cast<size_t>(vocab_stride);
        if (rm == 1) {
            xefitq_v4_launch_zipf_lmhead(
                l0, k, x_blk, d_payload_all, tier_bpw_n16, tier_offsets, tier_payload_off,
                d_row_scale, d_row_offset, d_suh_bit1, d_inv_perm, lg_blk, k_in, k_pad, z_flags,
                d_zipf_x_rot, zipf_x_rot_bytes);
            continue;
        }
        if (can_prerot16) {
            l0.launch(k.k_zipf_rot_x_m16_h2, static_cast<uint32_t>(k_pad >> 7), static_cast<uint32_t>(rm), 1u, 16u, 1u, 1u,
                      x_blk, d_suh_bit1, d_zipf_x_rot, rm, k_in, k_pad, z_flags);
        }
        for (size_t t = 0; t < tier_bpw_n16.size(); ++t) {
            const uint32_t row0 = tier_offsets[t];
            const int rows = static_cast<int>(tier_offsets[t + 1u] - row0);
            if (rows <= 0) continue;
            const uint32_t n16 = tier_bpw_n16[t];
            const uint64_t tp_off = tier_payload_off[t];
            const void* tp = base + tp_off;
            const uint32_t gx_m16 = static_cast<uint32_t>((rows + 127) / 128);
            if (can_prerot16 && (tp_off & 1u) == 0u) {
                ze_kernel_handle_t hk = (n16 == 80u) ? k.k_zipf_lmh_k5_m16_h2
                                      : ((n16 == 96u) ? k.k_zipf_lmh_k6_m16_h2 : nullptr);
                if (hk != nullptr) {
                    l0.launch(hk, gx_m16, 1u, 1u, 128u, 1u, 1u,
                              d_zipf_x_rot, tp, d_row_scale, d_inv_perm, lg_blk,
                              row0, rows, rm, vocab_stride, k_pad);
                    continue;
                }
            }
            const auto kind = select_xefitq_v4_zipf_lmhead_kernel(n16, tp_off, z_flags, true);
            ze_kernel_handle_t bk = nullptr;
            switch (kind) {
                case XeFitqZipfLmhKernelKind::K3p5M16: bk = k.k_zipf_lmh_k3p5_m16; break;
                case XeFitqZipfLmhKernelKind::K4M16:   bk = k.k_zipf_lmh_k4_m16; break;
                case XeFitqZipfLmhKernelKind::K4p5M16: bk = k.k_zipf_lmh_k4p5_m16; break;
                case XeFitqZipfLmhKernelKind::K5M16:   bk = k.k_zipf_lmh_k5_m16; break;
                case XeFitqZipfLmhKernelKind::K6M16:   bk = k.k_zipf_lmh_k6_m16; break;
                default: break;
            }
            if (bk != nullptr) {
                l0.launch(bk, gx_m16, 1u, 1u, 128u, 1u, 1u,
                          x_blk, tp, d_row_scale, d_suh_bit1, d_inv_perm, lg_blk,
                          row0, rows, rm, vocab_stride, k_in, k_pad, z_flags);
            } else if (kind == XeFitqZipfLmhKernelKind::GenEvenM16 && k.k_zipf_lmh_gen_even_m16 != nullptr) {
                l0.launch(k.k_zipf_lmh_gen_even_m16, gx_m16, 1u, 1u, 128u, 1u, 1u,
                          x_blk, tp, d_row_scale, d_suh_bit1, d_inv_perm, lg_blk,
                          row0, rows, rm, vocab_stride, k_in, k_pad, n16, z_flags);
            } else {
                for (int dr = 0; dr < rm; ++dr) {
                    const void* x_r = x_base + static_cast<size_t>(r0 + dr) * static_cast<size_t>(k_in);
                    void* lg_r = lg_base + static_cast<size_t>(r0 + dr) * static_cast<size_t>(vocab_stride);
                    xefitq_v4_launch_zipf_lmhead_tier_m1(
                        l0, k, x_r, tp, d_row_scale, d_row_offset, d_suh_bit1, d_inv_perm, lg_r,
                        row0, rows, k_in, k_pad, n16, tp_off, z_flags);
                }
            }
        }
    }
}

inline void xefitq_v4_launch_lora_merge(
    L0Runtime& l0, const XeFitqV4Kernels& k,
    const void* d_base_bf16, const void* d_b_mat, const void* d_h_lora,
    const void* d_svh_f16, void* d_out_bf16,
    int m_rows, int n_dim, int rank, float lora_scale, int h_mode) {
    if (m_rows <= 0 || n_dim <= 0) return;
    if (!k.k_lora_merge) throw std::runtime_error("missing xefitq_v4_lora_merge_rot_bf16");
    const uint32_t gx = static_cast<uint32_t>((n_dim + 127) / 128);
    l0.launch(k.k_lora_merge, gx, static_cast<uint32_t>(m_rows), 1u, 128u, 1u, 1u,
              d_base_bf16, d_b_mat, d_h_lora, d_svh_f16, d_out_bf16,
              m_rows, n_dim, rank, lora_scale, h_mode);
}

#endif // XE_SAFETENSORS_CPU_ONLY

} // namespace xe2
