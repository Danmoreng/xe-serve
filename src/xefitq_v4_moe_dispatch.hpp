// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "xefitq_v4_dispatch.hpp"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace xe2 {

// Sprint K4-A: GPU-Driven Zero-Sync Grouped MoE KroQ (XeFITQ v4.1) ABI
inline constexpr uint32_t kXeFitqMoeFlagIsB18 = (1u << 0), kXeFitqMoeFlagShareGuSuh = (1u << 7);
inline constexpr uint32_t kXeFitqMoeFlagW2dLayout = (1u << 8);
inline constexpr uint32_t kXeFitqMoeFlagExactFp16 = (1u << 9);
inline constexpr uint32_t kXeFitqMoeFlagHInShift = 1u, kXeFitqMoeFlagHOutShift = 3u, kXeFitqMoeFlagUseSuhShift = 5u;

// Exact 64-byte ABI matching kernels/xefitq_v4_moe.cl::XeFitqV4MoeExpertDevMeta.
struct XeFitqV4MoeExpertDevMeta {
    uint32_t gate_off = 0, up_off = 0, down_off = 0;
    uint32_t gate_n16 = 0, gate_mask16 = 0, up_n16 = 0, up_mask16 = 0, down_n16 = 0, down_mask16 = 0;
    uint32_t gate_flags = 0, up_flags = 0, down_flags = 0;
    float gate_g = 1.0f, up_g = 1.0f, down_g = 1.0f;
    uint32_t pad = 0;
};
static_assert(sizeof(XeFitqV4MoeExpertDevMeta) == 64, "XeFitqV4MoeExpertDevMeta must match 64-byte OpenCL ABI");

inline uint32_t pack_xefitq_v4_moe_proj_flags(
    const XeFitqV4Header& hdr, XeFitqV4HMode h_in, XeFitqV4HMode h_out,
    uint32_t use_suh, bool share_gu_suh = false) noexcept {
    const uint32_t hi = (h_in == XeFitqV4HMode::H128) ? 2u : (h_in == XeFitqV4HMode::H16 ? 1u : 0u);
    const uint32_t ho = (h_out == XeFitqV4HMode::H128) ? 2u : (h_out == XeFitqV4HMode::H16 ? 1u : 0u);
    return (hdr.state_bits == 18u ? kXeFitqMoeFlagIsB18 : 0u) | ((hi & 3u) << kXeFitqMoeFlagHInShift) |
           ((ho & 3u) << kXeFitqMoeFlagHOutShift) | ((use_suh & 3u) << kXeFitqMoeFlagUseSuhShift) |
           (share_gu_suh ? kXeFitqMoeFlagShareGuSuh : 0u) |
           (!hdr.zeroslm_3600() ? kXeFitqMoeFlagExactFp16 : 0u);
}

inline XeFitqV4MoeExpertDevMeta make_xefitq_v4_moe_dev_meta(
    uint64_t gate_off, uint64_t up_off, uint64_t down_off,
    const XeFitqV4Header& gate_hdr, const XeFitqV4Header& up_hdr, const XeFitqV4Header& down_hdr,
    XeFitqV4HMode gate_hin, XeFitqV4HMode gate_hout, uint32_t gate_use_suh, float gate_g,
    XeFitqV4HMode up_hin, XeFitqV4HMode up_hout, uint32_t up_use_suh, float up_g,
    XeFitqV4HMode down_hin, XeFitqV4HMode down_hout, uint32_t down_use_suh, float down_g,
    bool share_gu_suh) {
    if (gate_off > UINT32_MAX || up_off > UINT32_MAX || down_off > UINT32_MAX) {
        throw std::overflow_error("XeFitqV4MoeExpertDevMeta: per-expert projection offset exceeds uint32_t");
    }
    const bool eff_share = share_gu_suh && (gate_hin == up_hin) && (gate_use_suh == up_use_suh);
    XeFitqV4MoeExpertDevMeta m{};
    m.gate_off = static_cast<uint32_t>(gate_off); m.up_off = static_cast<uint32_t>(up_off); m.down_off = static_cast<uint32_t>(down_off);
    m.gate_n16 = gate_hdr.n16; m.gate_mask16 = gate_hdr.mask16; m.up_n16 = up_hdr.n16; m.up_mask16 = up_hdr.mask16;
    m.down_n16 = down_hdr.n16; m.down_mask16 = down_hdr.mask16;
    m.gate_flags = pack_xefitq_v4_moe_proj_flags(gate_hdr, gate_hin, gate_hout, gate_use_suh, eff_share);
    m.up_flags   = pack_xefitq_v4_moe_proj_flags(up_hdr, up_hin, up_hout, up_use_suh, false);
    m.down_flags = pack_xefitq_v4_moe_proj_flags(down_hdr, down_hin, down_hout, down_use_suh, false);
    m.gate_g = gate_g; m.up_g = up_g; m.down_g = down_g; m.pad = 0u;
    return m;
}

// In-place EXL3-isomorphic 2D weight repack (0 B extra VRAM, exact per-tile bijection):
//   K=4 (n16=64, 32 u32/tile): [kt, n_tile, 32] -> [2*kt + {0,1}, N] uint32 row-major (pitch N*4)
//   K=3 (n16=48, 24 u32/tile): [2*p+{0,1}, n_tile, 24] -> [3*p + {0,1,2}, N] uint32 row-major (pitch N*4)
inline void xefitq_v4_moe_repack_w2d_inplace(uint8_t* payload, int K, int N, int fixed_k) {
    if (!payload || K <= 0 || N <= 0 || (K & 31) != 0 || (N & 15) != 0) return;
    auto* u32 = reinterpret_cast<uint32_t*>(payload);
    const int k_tiles = K >> 4;
    const int n_tiles = N >> 4;
    if (fixed_k == 4) {
        std::vector<uint32_t> tmp(static_cast<size_t>(2) * N);
        for (int kt = 0; kt < k_tiles; ++kt) {
            uint32_t* blk = u32 + static_cast<size_t>(kt) * n_tiles * 32u;
            uint32_t* r0 = tmp.data();
            uint32_t* r1 = tmp.data() + N;
            for (int nt = 0; nt < n_tiles; ++nt) {
                const uint32_t* tw = blk + static_cast<size_t>(nt) * 32u;
                uint32_t* d0 = r0 + nt * 16;
                uint32_t* d1 = r1 + nt * 16;
                for (int lane = 0; lane < 16; ++lane) {
                    const int j = ((lane & 7) << 1) | (lane >> 3);
                    d0[lane] = tw[2 * j + 0];
                    d1[lane] = tw[2 * j + 1];
                }
            }
            std::memcpy(blk, tmp.data(), tmp.size() * sizeof(uint32_t));
        }
    } else if (fixed_k == 3) {
        std::vector<uint32_t> tmp(static_cast<size_t>(3) * N);
        for (int p = 0; p < (k_tiles >> 1); ++p) {
            uint32_t* blk = u32 + static_cast<size_t>(p) * 2u * n_tiles * 24u;
            uint32_t* r0 = tmp.data();
            uint32_t* r1 = tmp.data() + N;
            uint32_t* r2 = tmp.data() + 2 * N;
            const uint32_t* kt0_base = blk;
            const uint32_t* kt1_base = blk + static_cast<size_t>(n_tiles) * 24u;
            for (int nt = 0; nt < n_tiles; ++nt) {
                const uint32_t* tw0 = kt0_base + static_cast<size_t>(nt) * 24u;
                const uint32_t* tw1 = kt1_base + static_cast<size_t>(nt) * 24u;
                uint32_t* d0 = r0 + nt * 16;
                uint32_t* d1 = r1 + nt * 16;
                uint32_t* d2 = r2 + nt * 16;
                for (int k = 0; k < 8; ++k) {
                    d0[k]     = tw0[3 * k + 0];
                    d0[k + 8] = tw0[3 * k + 2];
                    d1[k]     = tw0[3 * k + 1];
                    d1[k + 8] = tw1[3 * k + 1];
                    d2[k]     = tw1[3 * k + 0];
                    d2[k + 8] = tw1[3 * k + 2];
                }
            }
            std::memcpy(blk, tmp.data(), tmp.size() * sizeof(uint32_t));
        }
    }
}

inline bool xefitq_v4_moe_proj_h2_m1_ok(const XeFitqV4Header& hdr) noexcept {
    if (hdr.state_bits != 16u) return false;
    switch (hdr.n16) {
        case 40u: return hdr.mask16 == 0xAAAAu;
        case 48u: return hdr.mask16 == 0u;
        case 56u: return hdr.mask16 == 0xAAAAu;
        case 64u: return hdr.mask16 == 0u;
        case 68u: return hdr.mask16 == 0x8888u;
        case 70u: return hdr.mask16 == 0xA4A4u;
        case 72u: return hdr.mask16 == 0xAAAAu;
        case 80u: return hdr.mask16 == 0u;
        default:  return false;
    }
}

#ifndef XE_SAFETENSORS_CPU_ONLY

inline void xefitq_v4_launch_moe_rot_gu_m1_h2(
    L0Runtime& l0, const XeFitqV4Kernels& k, const void* d_exp_meta, const void* d_suh_all,
    const void* d_topk_ids, const void* d_x_bf16, void* d_x_rot_gu_f16,
    uint32_t suh_stride, int H, int P, int E_total, int E_loc,
    int ep_rank = 0, int ep_size = 1, int top_k = 0) {
    if (P <= 0 || H <= 0) return;
    if (!k.k_moe_rot_gu_m1_h2) throw std::runtime_error("missing xefitq_v4_moe_rot_gu_m1_h2");
    const int eff_tk = (top_k > 0) ? top_k : P;
    l0.launch(k.k_moe_rot_gu_m1_h2, static_cast<uint32_t>(H >> 7), static_cast<uint32_t>(P), 1u, 16u, 1u, 1u,
              d_exp_meta, d_suh_all, d_topk_ids, d_x_bf16, d_x_rot_gu_f16,
              suh_stride, H, E_total, E_loc, ep_rank, ep_size, eff_tk);
}

inline void xefitq_v4_launch_moe_grouped_m1_gateup_silu_prerot_h2(
    L0Runtime& l0, const XeFitqV4Kernels& k, const void* d_slab, const void* d_exp_meta,
    const void* d_suh_all, const void* d_svh_all, const void* d_topk_ids,
    const void* d_x_rot_gu_f16, void* d_act_rot_f16,
    uint64_t expert_stride_bytes, uint32_t suh_stride, uint32_t svh_stride,
    int H, int I_local, int P, int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (P <= 0 || I_local <= 0 || H <= 0) return;
    if (!k.k_moe_grouped_m1_gateup_silu_prerot_h2) throw std::runtime_error("missing xefitq_v4_moe_grouped_m1_gateup_silu_prerot_h2");
    l0.launch(k.k_moe_grouped_m1_gateup_silu_prerot_h2,
              static_cast<uint32_t>((I_local + 127) / 128), static_cast<uint32_t>(P), 1u, 1024u, 1u, 1u,
              d_slab, d_exp_meta, d_suh_all, d_svh_all, d_topk_ids, d_x_rot_gu_f16, d_act_rot_f16,
              static_cast<unsigned long>(expert_stride_bytes), suh_stride, svh_stride, H, I_local, E_total, E_loc, ep_rank, ep_size);
}

inline void xefitq_v4_launch_moe_grouped_m1_down_prerot_h2(
    L0Runtime& l0, const XeFitqV4Kernels& k, const void* d_slab, const void* d_exp_meta,
    const void* d_svh_all, const void* d_topk_ids, const void* d_act_rot_f16, void* d_exp_out,
    uint64_t expert_stride_bytes, uint32_t svh_stride,
    int H, int I_local, int P, int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (P <= 0 || I_local <= 0 || H <= 0) return;
    if (!k.k_moe_grouped_m1_down_prerot_h2) throw std::runtime_error("missing xefitq_v4_moe_grouped_m1_down_prerot_h2");
    l0.launch(k.k_moe_grouped_m1_down_prerot_h2,
              static_cast<uint32_t>((H + 127) / 128), static_cast<uint32_t>(P), 1u, 256u, 1u, 1u,
              d_slab, d_exp_meta, d_svh_all, d_topk_ids, d_act_rot_f16, d_exp_out,
              static_cast<unsigned long>(expert_stride_bytes), svh_stride, H, I_local, E_total, E_loc, ep_rank, ep_size);
}

inline void xefitq_v4_launch_moe_grouped_m1_gateup_silu(
    L0Runtime& l0, const XeFitqV4Kernels& k, const void* d_slab, const void* d_exp_meta,
    const void* d_suh_all, const void* d_svh_all, const void* d_topk_ids, const void* d_x_bf16,
    void* d_exp_act, uint64_t expert_stride_bytes, uint32_t suh_stride, uint32_t svh_stride,
    int H, int I_local, int P, int E_total, int E_loc, int ep_rank = 0, int ep_size = 1, int top_k = 0) {
    if (P <= 0 || I_local <= 0 || H <= 0) return;
    if (!k.k_moe_grouped_m1_gateup_silu) throw std::runtime_error("missing xefitq_v4_moe_grouped_m1_gateup_silu");
    const int eff_tk = (top_k > 0) ? top_k : P;
    l0.launch(k.k_moe_grouped_m1_gateup_silu, static_cast<uint32_t>((I_local + 127) / 128), static_cast<uint32_t>(P), 1u, 1024u, 1u, 1u,
              d_slab, d_exp_meta, d_suh_all, d_svh_all, d_topk_ids, d_x_bf16, d_exp_act,
              static_cast<unsigned long>(expert_stride_bytes), suh_stride, svh_stride, H, I_local, E_total, E_loc, ep_rank, ep_size, eff_tk);
}

inline void xefitq_v4_launch_moe_grouped_m1_down(
    L0Runtime& l0, const XeFitqV4Kernels& k, const void* d_slab, const void* d_exp_meta,
    const void* d_suh_all, const void* d_svh_all, const void* d_topk_ids, const void* d_exp_act,
    void* d_exp_out, uint64_t expert_stride_bytes, uint32_t suh_stride, uint32_t svh_stride,
    int H, int I_local, int P, int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (P <= 0 || I_local <= 0 || H <= 0) return;
    if (!k.k_moe_grouped_m1_down) throw std::runtime_error("missing xefitq_v4_moe_grouped_m1_down");
    l0.launch(k.k_moe_grouped_m1_down, static_cast<uint32_t>((H + 127) / 128), static_cast<uint32_t>(P), 1u, 256u, 1u, 1u,
              d_slab, d_exp_meta, d_suh_all, d_svh_all, d_topk_ids, d_exp_act, d_exp_out,
              static_cast<unsigned long>(expert_stride_bytes), suh_stride, svh_stride, H, I_local, E_total, E_loc, ep_rank, ep_size);
}

inline void xefitq_v4_launch_moe_prerot_m1(
    L0Runtime& l0, const XeFitqV4Kernels& k,
    const void* d_exp_meta, const void* d_suh_all, const void* d_topk_ids,
    const void* d_x_bf16, void* d_x_rot,
    const void* d_sh_suh_g, const void* d_sh_suh_u,
    uint32_t suh_stride, int H, int P_loc, int E_total, int E_loc,
    int ep_rank, int ep_size, int top_k, int has_sh,
    uint32_t sh_g_flags, uint32_t sh_u_flags) {
    const int n_slots = P_loc + ((has_sh != 0) ? 1 : 0);
    if (n_slots <= 0 || H <= 0) return;
    if (!k.k_moe_prerot_m1) throw std::runtime_error("missing xefitq_v4_moe_prerot_m1");
    l0.launch(k.k_moe_prerot_m1, static_cast<uint32_t>(n_slots), 1u, 1u, 256u, 1u, 1u,
              d_exp_meta, d_suh_all, d_topk_ids, d_x_bf16, d_x_rot,
              d_sh_suh_g, d_sh_suh_u,
              suh_stride, H, P_loc, E_total, E_loc, ep_rank, ep_size,
              top_k, has_sh, sh_g_flags, sh_u_flags);
}

inline void xefitq_v4_launch_moe_grouped_m1_gateup_silu_sh(
    L0Runtime& l0, const XeFitqV4Kernels& k,
    const void* d_slab, const void* d_exp_meta, const void* d_svh_all,
    const void* d_topk_ids, const void* d_x_rot, void* d_exp_act,
    const void* d_sh_w_gate, const void* d_sh_w_up,
    const void* d_sh_svh_g, const void* d_sh_svh_u, void* d_sh_act,
    uint64_t expert_stride_bytes, uint32_t svh_stride,
    int H, int I_local, int P_loc, int E_total, int E_loc,
    int ep_rank, int ep_size, int has_sh,
    uint32_t sh_g_n16, uint32_t sh_u_n16,
    uint32_t sh_g_flags, uint32_t sh_u_flags,
    float sh_g_g, float sh_u_g) {
    const int n_slots = P_loc + ((has_sh != 0) ? 1 : 0);
    if (n_slots <= 0 || I_local <= 0 || H <= 0) return;
    if (!k.k_moe_grouped_m1_gateup_silu_sh) throw std::runtime_error("missing xefitq_v4_moe_grouped_m1_gateup_silu_sh");
    l0.launch(k.k_moe_grouped_m1_gateup_silu_sh,
              static_cast<uint32_t>((I_local + 127) / 128), static_cast<uint32_t>(n_slots), 1u, 1024u, 1u, 1u,
              d_slab, d_exp_meta, d_svh_all, d_topk_ids, d_x_rot, d_exp_act,
              d_sh_w_gate, d_sh_w_up, d_sh_svh_g, d_sh_svh_u, d_sh_act,
              static_cast<unsigned long>(expert_stride_bytes), svh_stride,
              H, I_local, P_loc, E_total, E_loc, ep_rank, ep_size, has_sh,
              sh_g_n16, sh_u_n16, sh_g_flags, sh_u_flags, sh_g_g, sh_u_g);
}

inline void xefitq_v4_launch_moe_grouped_m1_down_sh(
    L0Runtime& l0, const XeFitqV4Kernels& k,
    const void* d_slab, const void* d_exp_meta, const void* d_suh_all, const void* d_svh_all,
    const void* d_topk_ids, const void* d_exp_act, void* d_exp_out,
    const void* d_sh_w_down, const void* d_sh_suh_d, const void* d_sh_svh_d,
    const void* d_sh_act, void* d_sh_out,
    uint64_t expert_stride_bytes, uint32_t suh_stride, uint32_t svh_stride,
    int H, int I_local, int P_loc, int E_total, int E_loc,
    int ep_rank, int ep_size, int has_sh,
    uint32_t sh_d_n16, uint32_t sh_d_flags, float sh_d_g) {
    const int n_slots = P_loc + ((has_sh != 0) ? 1 : 0);
    if (n_slots <= 0 || I_local <= 0 || H <= 0) return;
    if (!k.k_moe_grouped_m1_down_sh) throw std::runtime_error("missing xefitq_v4_moe_grouped_m1_down_sh");
    l0.launch(k.k_moe_grouped_m1_down_sh,
              static_cast<uint32_t>((H + 127) / 128), static_cast<uint32_t>(n_slots), 1u, 256u, 1u, 1u,
              d_slab, d_exp_meta, d_suh_all, d_svh_all, d_topk_ids, d_exp_act, d_exp_out,
              d_sh_w_down, d_sh_suh_d, d_sh_svh_d, d_sh_act, d_sh_out,
              static_cast<unsigned long>(expert_stride_bytes), suh_stride, svh_stride,
              H, I_local, P_loc, E_total, E_loc, ep_rank, ep_size, has_sh,
              sh_d_n16, sh_d_flags, sh_d_g);
}

inline void xefitq_v4_launch_moe_verify_m16_gusu(
    L0Runtime& l0, const XeFitqV4Kernels& k, int eff_k,
    const void* d_slab, const void* d_exp_meta, const void* d_svh_all, const void* d_suh_all,
    const void* d_tiles, const void* d_ntiles,
    const void* d_a8_g, const void* d_sx_g, const void* d_a8_u, const void* d_sx_u,
    void* d_out_a8, void* d_out_sx,
    uint64_t expert_stride_bytes, uint32_t svh_stride, uint32_t suh_stride,
    int P, int max_tiles, int K, int I_local,
    int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (P <= 0 || max_tiles <= 0 || K <= 0 || I_local <= 0) return;
    ze_kernel_handle_t kern = nullptr;
    uint32_t lx = 0u;
    if (I_local == 512) {
        kern = (eff_k == 4) ? k.k_moe_verify_m16_gusu_t512_k4 : ((eff_k == 3) ? k.k_moe_verify_m16_gusu_t512_k3 : nullptr);
        lx = 512u;
    } else if (I_local == 256) {
        kern = (eff_k == 4) ? k.k_moe_verify_m16_gusu_t256_k4 : ((eff_k == 3) ? k.k_moe_verify_m16_gusu_t256_k3 : nullptr);
        lx = 256u;
    }
    if (!kern) throw std::runtime_error("missing xefitq_v4_moe_verify_m16_gusu kernel");
    l0.launch(kern, static_cast<uint32_t>(max_tiles), 1u, 1u, lx, 1u, 1u,
              d_slab, d_exp_meta, d_svh_all, d_suh_all, d_tiles, d_ntiles,
              d_a8_g, d_sx_g, d_a8_u, d_sx_u, d_out_a8, d_out_sx,
              static_cast<unsigned long>(expert_stride_bytes), svh_stride, suh_stride,
              P, K, I_local, E_total, E_loc, ep_rank, ep_size);
}

inline void xefitq_v4_launch_moe_repack_silu_mul(
    L0Runtime& l0, const XeFitqV4Kernels& k, const void* d_gate, const void* d_up, void* d_act, int n_rows, int I_local) {
    if (n_rows <= 0 || I_local <= 0) return;
    if (!k.k_moe_repack_silu_mul) throw std::runtime_error("missing xefitq_v4_moe_repack_silu_mul");
    l0.launch(k.k_moe_repack_silu_mul, static_cast<uint32_t>((I_local + 2047) / 2048), static_cast<uint32_t>(n_rows), 1u, 256u, 1u, 1u,
              d_gate, d_up, d_act, I_local);
}

inline void xefitq_v4_launch_moe_scatter_rows(
    L0Runtime& l0, const XeFitqV4Kernels& k, const void* d_src, void* d_dst, const void* d_dst_idx, int n_rows, int H) {
    if (n_rows <= 0 || H <= 0) return;
    if (!k.k_moe_scatter_rows) throw std::runtime_error("missing xefitq_v4_moe_scatter_rows");
    l0.launch(k.k_moe_scatter_rows, static_cast<uint32_t>(n_rows), 1u, 1u, 256u, 1u, 1u, d_src, d_dst, d_dst_idx, H);
}

inline void xefitq_v4_launch_moe_bucket_actq_s8(
    L0Runtime& l0, const XeFitqV4Kernels& k, const void* d_x_bf16, const void* d_perm, const void* d_topk_ids,
    const void* d_exp_meta, const void* d_suh_all, void* d_a8, void* d_sx,
    uint32_t suh_stride, int K, int P, int top_k, int pj, int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (P <= 0 || K <= 0) return;
    if (!k.k_moe_bucket_actq_s8) throw std::runtime_error("missing xefitq_v4_moe_bucket_actq_s8");
    l0.launch(k.k_moe_bucket_actq_s8, static_cast<uint32_t>(P), 1u, 1u, 128u, 1u, 1u,
              d_x_bf16, d_perm, d_topk_ids, d_exp_meta, d_suh_all, d_a8, d_sx,
              suh_stride, K, top_k, pj, E_total, E_loc, ep_rank, ep_size);
}

inline void xefitq_v4_launch_moe_bucket_silu_actq_s8(
    L0Runtime& l0, const XeFitqV4Kernels& k, const void* d_gate, const void* d_up,
    const void* d_perm, const void* d_topk_ids, const void* d_exp_meta, const void* d_suh_all,
    void* d_a8, void* d_sx, uint32_t suh_stride, int H, int I_local, int P,
    int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (P <= 0 || I_local <= 0) return;
    if (!k.k_moe_bucket_silu_actq_s8) throw std::runtime_error("missing xefitq_v4_moe_bucket_silu_actq_s8");
    l0.launch(k.k_moe_bucket_silu_actq_s8, static_cast<uint32_t>(P), 1u, 1u, 128u, 1u, 1u,
              d_gate, d_up, d_perm, d_topk_ids, d_exp_meta, d_suh_all, d_a8, d_sx,
              suh_stride, H, I_local, E_total, E_loc, ep_rank, ep_size);
}

inline void xefitq_v4_launch_moe_bucket_xmx_m32(
    L0Runtime& l0, const XeFitqV4Kernels& k, bool all_k4,
    const void* d_slab, const void* d_exp_meta, const void* d_svh_all,
    const void* d_tiles, const void* d_ntiles, const void* d_perm,
    const void* d_a8, const void* d_sx, void* d_out,
    uint64_t expert_stride_bytes, uint32_t svh_stride,
    int P, int max_tiles, int K, int N, int I_local, int proj_base, int proj_cnt,
    int E_total, int E_loc, int ep_rank = 0, int ep_size = 1, int tile_sz = 32, int fixed_k = 0) {
    if (P <= 0 || max_tiles <= 0 || K <= 0 || N <= 0 || proj_cnt <= 0) return;
    static const bool no_n512 = env_bool("XE_KROQ_NO_N512");
    const int eff_k = (fixed_k != 0) ? fixed_k : (all_k4 ? 4 : 0);
    ze_kernel_handle_t kern = nullptr;
    uint32_t gx = static_cast<uint32_t>((N + 127) / 128);
    if (eff_k == 4 && tile_sz == 128 && !no_n512 && (N & 511) == 0 && k.k_moe_bucket_xmx_m128_n512_k4) {
        kern = k.k_moe_bucket_xmx_m128_n512_k4;
        gx = static_cast<uint32_t>(N >> 9);
    } else if (eff_k == 4 && tile_sz == 128 && k.k_moe_bucket_xmx_m128_k4) kern = k.k_moe_bucket_xmx_m128_k4;
    else if (eff_k == 4 && tile_sz == 64 && !no_n512 && (N & 511) == 0 && k.k_moe_bucket_xmx_m64_n512_k4) {
        kern = k.k_moe_bucket_xmx_m64_n512_k4;
        gx = static_cast<uint32_t>(N >> 9);
    } else if (eff_k == 4 && tile_sz == 64 && k.k_moe_bucket_xmx_m64_k4) kern = k.k_moe_bucket_xmx_m64_k4;
    else if (eff_k == 3 && tile_sz == 128 && !no_n512 && (N & 511) == 0 && k.k_moe_bucket_xmx_m128_n512_k3) {
        kern = k.k_moe_bucket_xmx_m128_n512_k3;
        gx = static_cast<uint32_t>(N >> 9);
    } else if (eff_k == 3 && tile_sz == 64 && !no_n512 && (N & 511) == 0 && k.k_moe_bucket_xmx_m64_n512_k3) {
        kern = k.k_moe_bucket_xmx_m64_n512_k3;
        gx = static_cast<uint32_t>(N >> 9);
    } else if (eff_k == 3 && tile_sz == 64 && k.k_moe_bucket_xmx_m64_k3) kern = k.k_moe_bucket_xmx_m64_k3;
    else kern = (eff_k == 4) ? k.k_moe_bucket_xmx_m32_k4 : k.k_moe_bucket_xmx_m32_generic;
    if (!kern) throw std::runtime_error("missing xefitq_v4_moe_bucket_xmx kernel");
    l0.launch(kern, gx, static_cast<uint32_t>(max_tiles), static_cast<uint32_t>(proj_cnt),
              512u, 1u, 1u,
              d_slab, d_exp_meta, d_svh_all, d_tiles, d_ntiles, d_perm, d_a8, d_sx, d_out,
              static_cast<unsigned long>(expert_stride_bytes), svh_stride,
              P, K, N, I_local, proj_base, E_total, E_loc, ep_rank, ep_size);
}

inline void xefitq_v4_launch_moe_bucket_actq_gu_tok_s8(
    L0Runtime& l0, const XeFitqV4Kernels& k, const void* d_x_bf16, const void* d_inv_perm, const void* d_topk_ids,
    const void* d_exp_meta, const void* d_suh_all, void* d_a8_g, void* d_a8_u, void* d_sx_g, void* d_sx_u,
    uint32_t suh_stride, int M, int K, int top_k, int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (M <= 0 || K <= 0 || top_k <= 0) return;
    if (!k.k_moe_bucket_actq_gu_tok_s8) throw std::runtime_error("missing xefitq_v4_moe_bucket_actq_gu_tok_s8");
    l0.launch(k.k_moe_bucket_actq_gu_tok_s8, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u,
              d_x_bf16, d_inv_perm, d_topk_ids, d_exp_meta, d_suh_all, d_a8_g, d_a8_u, d_sx_g, d_sx_u,
              suh_stride, M, K, top_k, E_total, E_loc, ep_rank, ep_size);
}

inline void xefitq_v4_launch_moe_grp_xmx_m32(
    L0Runtime& l0, const XeFitqV4Kernels& k, int eff_k,
    const void* d_slab, const void* d_exp_meta, const void* d_svh_all,
    const void* d_tiles, const void* d_ntiles, const void* d_perm,
    const void* d_a8_0, const void* d_sx_0, const void* d_a8_1, const void* d_sx_1,
    void* d_out, uint64_t expert_stride_bytes, uint32_t svh_stride,
    int P, int max_tiles, int K, int N, int I_local, int proj_base, int proj_cnt,
    int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (P <= 0 || max_tiles <= 0 || K <= 0 || N <= 0 || proj_cnt <= 0) return;
    ze_kernel_handle_t kern = (eff_k == 4) ? k.k_moe_grp_xmx_m32_k4 : ((eff_k == 3) ? k.k_moe_grp_xmx_m32_k3 : nullptr);
    if (!kern) throw std::runtime_error("missing xefitq_v4_moe_grp_xmx_m32 kernel");
    const void* a8_1 = (d_a8_1 != nullptr) ? d_a8_1 : d_a8_0;
    const void* sx_1 = (d_sx_1 != nullptr) ? d_sx_1 : d_sx_0;
    l0.launch(kern, static_cast<uint32_t>((N + 127) / 128), static_cast<uint32_t>(max_tiles),
              static_cast<uint32_t>(proj_cnt), 128u, 1u, 1u,
              d_slab, d_exp_meta, d_svh_all, d_tiles, d_ntiles, d_perm,
              d_a8_0, d_sx_0, a8_1, sx_1, d_out,
              static_cast<unsigned long>(expert_stride_bytes), svh_stride,
              P, K, N, I_local, proj_base, E_total, E_loc, ep_rank, ep_size);
}

inline void xefitq_v4_launch_moe_grp_xmx_m32_g128(
    L0Runtime& l0, const XeFitqV4Kernels& k, int eff_k,
    const void* d_slab, const void* d_exp_meta, const void* d_svh_all,
    const void* d_tiles, const void* d_ntiles, const void* d_perm,
    const void* d_a8_0, const void* d_sx_0, const void* d_a8_1, const void* d_sx_1,
    void* d_out, uint64_t expert_stride_bytes, uint32_t svh_stride,
    int P, int max_tiles, int K, int N, int I_local, int proj_base, int proj_cnt,
    int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (P <= 0 || max_tiles <= 0 || K <= 0 || N <= 0 || proj_cnt <= 0) return;
    ze_kernel_handle_t kern = (eff_k == 4)  ? k.k_moe_grp_xmx_m32_g128_k4
                            : (eff_k == 3)  ? k.k_moe_grp_xmx_m32_g128_k3
                            : (eff_k == 35) ? (k.k_moe_grp_xmx_m32_g128_k3p5 ? k.k_moe_grp_xmx_m32_g128_k3p5 : k.k_moe_grp_xmx_m32_g128_generic)
                            : (eff_k == 5)  ? (k.k_moe_grp_xmx_m32_g128_k5   ? k.k_moe_grp_xmx_m32_g128_k5   : k.k_moe_grp_xmx_m32_g128_generic)
                                            : k.k_moe_grp_xmx_m32_g128_generic;
    if (!kern) throw std::runtime_error("missing xefitq_v4_moe_grp_xmx_m32_g128 kernel");
    const void* a8_1 = (d_a8_1 != nullptr) ? d_a8_1 : d_a8_0;
    const void* sx_1 = (d_sx_1 != nullptr) ? d_sx_1 : d_sx_0;
    l0.launch(kern, static_cast<uint32_t>((N + 127) / 128), static_cast<uint32_t>(max_tiles),
              static_cast<uint32_t>(proj_cnt), 128u, 1u, 1u,
              d_slab, d_exp_meta, d_svh_all, d_tiles, d_ntiles, d_perm,
              d_a8_0, d_sx_0, a8_1, sx_1, d_out,
              static_cast<unsigned long>(expert_stride_bytes), svh_stride,
              P, K, N, I_local, proj_base, E_total, E_loc, ep_rank, ep_size);
}

inline void xefitq_v4_launch_moe_pre_m128_pure(
    L0Runtime& l0, const XeFitqV4Kernels& k, int eff_k, bool prefer_t512,
    const void* d_slab, const void* d_exp_meta, const void* d_svh_all,
    const void* d_tiles, const void* d_ntiles, const void* d_perm,
    const void* d_a8, const void* d_sx, void* d_out,
    uint64_t expert_stride_bytes, uint32_t svh_stride,
    int P, int max_tiles, int K, int N, int I_local, int proj_base, int proj_cnt,
    int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (P <= 0 || max_tiles <= 0 || K <= 0 || N <= 0 || proj_cnt <= 0) return;
    ze_kernel_handle_t kt512 = (eff_k == 4) ? k.k_moe_pre_m128_t512_k4 : ((eff_k == 3) ? k.k_moe_pre_m128_t512_k3 : nullptr);
    ze_kernel_handle_t kt256 = (eff_k == 4) ? k.k_moe_pre_m128_t256_k4 : ((eff_k == 3) ? k.k_moe_pre_m128_t256_k3 : nullptr);
    const bool use_t512 = prefer_t512 && ((N & 511) == 0) && (kt512 != nullptr);
    ze_kernel_handle_t kern = use_t512 ? kt512 : (((N & 255) == 0) ? kt256 : nullptr);
    if (!kern) throw std::runtime_error("missing xefitq_v4_moe_pre_m128_pure kernel");
    const uint32_t gx = use_t512 ? static_cast<uint32_t>(N >> 9) : static_cast<uint32_t>(N >> 8);
    const uint32_t lx = use_t512 ? 512u : 256u;
    l0.launch(kern, gx, static_cast<uint32_t>(max_tiles), static_cast<uint32_t>(proj_cnt), lx, 1u, 1u,
              d_slab, d_exp_meta, d_svh_all, d_tiles, d_ntiles, d_perm, d_a8, d_sx, d_out,
              static_cast<unsigned long>(expert_stride_bytes), svh_stride,
              P, K, N, I_local, proj_base, E_total, E_loc, ep_rank, ep_size);
}

inline void xefitq_v4_launch_moe_pre_m128_silu(
    L0Runtime& l0, const XeFitqV4Kernels& k, int eff_k,
    const void* d_slab, const void* d_exp_meta, const void* d_svh_all, const void* d_suh_all,
    const void* d_tiles, const void* d_ntiles, const void* d_a8_up, const void* d_sx_up,
    const void* d_gate, void* d_out_a8, void* d_out_sx,
    uint64_t expert_stride_bytes, uint32_t svh_stride, uint32_t suh_stride,
    int P, int max_tiles, int K, int I_local,
    int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (P <= 0 || max_tiles <= 0 || K <= 0 || I_local <= 0) return;
    ze_kernel_handle_t kern = nullptr;
    uint32_t lx = 0u;
    if (I_local == 512) {
        kern = (eff_k == 4) ? k.k_moe_pre_m128_t512_silu_k4 : ((eff_k == 3) ? k.k_moe_pre_m128_t512_silu_k3 : nullptr);
        lx = 512u;
    } else if (I_local == 256) {
        kern = (eff_k == 4) ? k.k_moe_pre_m128_t256_silu_k4 : ((eff_k == 3) ? k.k_moe_pre_m128_t256_silu_k3 : nullptr);
        lx = 256u;
    }
    if (!kern) throw std::runtime_error("missing xefitq_v4_moe_pre_m128_silu kernel");
    l0.launch(kern, static_cast<uint32_t>(max_tiles), 1u, 1u, lx, 1u, 1u,
              d_slab, d_exp_meta, d_svh_all, d_suh_all, d_tiles, d_ntiles, d_a8_up, d_sx_up,
              d_gate, d_out_a8, d_out_sx,
              static_cast<unsigned long>(expert_stride_bytes), svh_stride, suh_stride,
              P, K, I_local, E_total, E_loc, ep_rank, ep_size);
}

inline void xefitq_v4_launch_moe_bucket_actq_g128_s8(
    L0Runtime& l0, const XeFitqV4Kernels& k, const void* d_x_bf16, const void* d_perm, const void* d_topk_ids,
    const void* d_exp_meta, const void* d_suh_all, void* d_a8, void* d_sx,
    uint32_t suh_stride, int K, int P, int top_k, int pj, int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (P <= 0 || K <= 0) return;
    if (!k.k_moe_bucket_actq_g128_s8) throw std::runtime_error("missing xefitq_v4_moe_bucket_actq_g128_s8");
    l0.launch(k.k_moe_bucket_actq_g128_s8, static_cast<uint32_t>(P), 1u, 1u, 128u, 1u, 1u,
              d_x_bf16, d_perm, d_topk_ids, d_exp_meta, d_suh_all, d_a8, d_sx,
              suh_stride, K, P, top_k, pj, E_total, E_loc, ep_rank, ep_size);
}

inline void xefitq_v4_launch_moe_bucket_actq_gu_tok_g128_s8(
    L0Runtime& l0, const XeFitqV4Kernels& k, const void* d_x_bf16, const void* d_inv_perm, const void* d_topk_ids,
    const void* d_exp_meta, const void* d_suh_all, void* d_a8_g, void* d_a8_u, void* d_sx_g, void* d_sx_u,
    uint32_t suh_stride, int M, int K, int top_k, int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (M <= 0 || K <= 0 || top_k <= 0) return;
    if (!k.k_moe_bucket_actq_gu_tok_g128_s8) throw std::runtime_error("missing xefitq_v4_moe_bucket_actq_gu_tok_g128_s8");
    l0.launch(k.k_moe_bucket_actq_gu_tok_g128_s8, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u,
              d_x_bf16, d_inv_perm, d_topk_ids, d_exp_meta, d_suh_all, d_a8_g, d_a8_u, d_sx_g, d_sx_u,
              suh_stride, M, K, top_k, E_total, E_loc, ep_rank, ep_size);
}

inline void xefitq_v4_launch_moe_bucket_silu_actq_g128_s8(
    L0Runtime& l0, const XeFitqV4Kernels& k, const void* d_gate, const void* d_up,
    const void* d_perm, const void* d_topk_ids, const void* d_exp_meta, const void* d_suh_all,
    void* d_a8, void* d_sx, uint32_t suh_stride, int H, int I_local, int P,
    int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (P <= 0 || I_local <= 0) return;
    if (!k.k_moe_bucket_silu_actq_g128_s8) throw std::runtime_error("missing xefitq_v4_moe_bucket_silu_actq_g128_s8");
    l0.launch(k.k_moe_bucket_silu_actq_g128_s8, static_cast<uint32_t>(P), 1u, 1u, 128u, 1u, 1u,
              d_gate, d_up, d_perm, d_topk_ids, d_exp_meta, d_suh_all, d_a8, d_sx,
              suh_stride, H, I_local, P, E_total, E_loc, ep_rank, ep_size);
}

inline void xefitq_v4_launch_moe_pre_m64_g128_pure(
    L0Runtime& l0, const XeFitqV4Kernels& k, int eff_k, bool prefer_t512,
    const void* d_slab, const void* d_exp_meta, const void* d_svh_all,
    const void* d_tiles, const void* d_ntiles, const void* d_perm,
    const void* d_a8, const void* d_sx, void* d_out,
    uint64_t expert_stride_bytes, uint32_t svh_stride,
    int P, int max_tiles, int K, int N, int I_local, int proj_base, int proj_cnt,
    int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (P <= 0 || max_tiles <= 0 || K <= 0 || N <= 0 || proj_cnt <= 0) return;
    ze_kernel_handle_t kt512 = (eff_k == 4) ? k.k_moe_pre_m64_g128_t512_k4
                             : ((eff_k == 3) ? k.k_moe_pre_m64_g128_t512_k3 : k.k_moe_pre_m64_g128_t512_generic);
    ze_kernel_handle_t kt256 = (eff_k == 4) ? k.k_moe_pre_m64_g128_t256_k4
                             : ((eff_k == 3) ? k.k_moe_pre_m64_g128_t256_k3 : k.k_moe_pre_m64_g128_t256_generic);
    const bool use_t512 = prefer_t512 && ((N & 511) == 0) && (kt512 != nullptr);
    ze_kernel_handle_t kern = use_t512 ? kt512 : (((N & 255) == 0) ? kt256 : nullptr);
    if (!kern) throw std::runtime_error("missing xefitq_v4_moe_pre_m64_g128_pure kernel");
    const uint32_t gx = use_t512 ? static_cast<uint32_t>(N >> 9) : static_cast<uint32_t>(N >> 8);
    const uint32_t lx = use_t512 ? 512u : 256u;
    l0.launch(kern, gx, static_cast<uint32_t>(max_tiles), static_cast<uint32_t>(proj_cnt), lx, 1u, 1u,
              d_slab, d_exp_meta, d_svh_all, d_tiles, d_ntiles, d_perm, d_a8, d_sx, d_out,
              static_cast<unsigned long>(expert_stride_bytes), svh_stride,
              P, K, N, I_local, proj_base, E_total, E_loc, ep_rank, ep_size);
}

inline void xefitq_v4_launch_moe_pre_m64_g128_silu(
    L0Runtime& l0, const XeFitqV4Kernels& k, int eff_k,
    const void* d_slab, const void* d_exp_meta, const void* d_svh_all, const void* d_suh_all,
    const void* d_tiles, const void* d_ntiles, const void* d_a8_up, const void* d_sx_up,
    const void* d_gate, void* d_out_a8, void* d_out_sx,
    uint64_t expert_stride_bytes, uint32_t svh_stride, uint32_t suh_stride,
    int P, int max_tiles, int K, int I_local,
    int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (P <= 0 || max_tiles <= 0 || K <= 0 || I_local <= 0) return;
    ze_kernel_handle_t kern = nullptr;
    uint32_t lx = 0u;
    if (I_local == 512) {
        kern = (eff_k == 4) ? k.k_moe_pre_m64_g128_t512_silu_k4
             : ((eff_k == 3) ? k.k_moe_pre_m64_g128_t512_silu_k3 : k.k_moe_pre_m64_g128_t512_silu_generic);
        lx = 512u;
    } else if (I_local == 256) {
        kern = (eff_k == 4) ? k.k_moe_pre_m64_g128_t256_silu_k4
             : ((eff_k == 3) ? k.k_moe_pre_m64_g128_t256_silu_k3 : k.k_moe_pre_m64_g128_t256_silu_generic);
        lx = 256u;
    }
    if (!kern) throw std::runtime_error("missing xefitq_v4_moe_pre_m64_g128_silu kernel");
    l0.launch(kern, static_cast<uint32_t>(max_tiles), 1u, 1u, lx, 1u, 1u,
              d_slab, d_exp_meta, d_svh_all, d_suh_all, d_tiles, d_ntiles, d_a8_up, d_sx_up,
              d_gate, d_out_a8, d_out_sx,
              static_cast<unsigned long>(expert_stride_bytes), svh_stride, suh_stride,
              P, K, I_local, E_total, E_loc, ep_rank, ep_size);
}

inline void xefitq_v4_launch_moe_bucket_actq_gu_tile_s8(
    L0Runtime& l0, const XeFitqV4Kernels& k, const void* d_x_bf16,
    const void* d_tiles, const void* d_ntiles, const void* d_perm,
    const void* d_exp_meta, const void* d_suh_all,
    void* d_a8_g, void* d_a8_u, void* d_sx_g, void* d_sx_u,
    uint32_t suh_stride, int max_tiles, int tile_sz, int rows_per_wg, int K, int top_k,
    int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (max_tiles <= 0 || tile_sz <= 0 || rows_per_wg <= 0 || K != 2048 || top_k <= 0) return;
    if (!k.k_moe_bucket_actq_gu_tile_s8) throw std::runtime_error("missing xefitq_v4_moe_bucket_actq_gu_tile_s8");
    const uint32_t tile_splits = static_cast<uint32_t>((tile_sz + rows_per_wg - 1) / rows_per_wg);
    l0.launch(k.k_moe_bucket_actq_gu_tile_s8, static_cast<uint32_t>(max_tiles), tile_splits, 1u, 256u, 1u, 1u,
              d_x_bf16, d_tiles, d_ntiles, d_perm, d_exp_meta, d_suh_all,
              d_a8_g, d_a8_u, d_sx_g, d_sx_u,
              suh_stride, K, top_k, rows_per_wg, E_total, E_loc, ep_rank, ep_size);
}

inline void xefitq_v4_launch_moe_pre_m64_gusu(
    L0Runtime& l0, const XeFitqV4Kernels& k, int eff_k,
    const void* d_slab, const void* d_exp_meta, const void* d_svh_all, const void* d_suh_all,
    const void* d_tiles, const void* d_ntiles,
    const void* d_a8_g, const void* d_sx_g, const void* d_a8_u, const void* d_sx_u,
    void* d_out_a8, void* d_out_sx,
    uint64_t expert_stride_bytes, uint32_t svh_stride, uint32_t suh_stride,
    int P, int max_tiles, int K, int I_local,
    int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (P <= 0 || max_tiles <= 0 || K <= 0 || I_local <= 0) return;
    ze_kernel_handle_t kern = nullptr;
    uint32_t lx = 0u;
    if (I_local == 512) {
        kern = (eff_k == 4) ? k.k_moe_pre_m64_t512_gusu_k4 : ((eff_k == 3) ? k.k_moe_pre_m64_t512_gusu_k3 : nullptr);
        lx = 512u;
    } else if (I_local == 256) {
        kern = (eff_k == 4) ? k.k_moe_pre_m64_t256_gusu_k4 : ((eff_k == 3) ? k.k_moe_pre_m64_t256_gusu_k3 : nullptr);
        lx = 256u;
    }
    if (!kern) throw std::runtime_error("missing xefitq_v4_moe_pre_m64_gusu kernel");
    l0.launch(kern, static_cast<uint32_t>(max_tiles), 1u, 1u, lx, 1u, 1u,
              d_slab, d_exp_meta, d_svh_all, d_suh_all, d_tiles, d_ntiles,
              d_a8_g, d_sx_g, d_a8_u, d_sx_u, d_out_a8, d_out_sx,
              static_cast<unsigned long>(expert_stride_bytes), svh_stride, suh_stride,
              P, K, I_local, E_total, E_loc, ep_rank, ep_size);
}

inline void xefitq_v4_launch_moe_pre_m64_pure(
    L0Runtime& l0, const XeFitqV4Kernels& k, int eff_k,
    const void* d_slab, const void* d_exp_meta, const void* d_svh_all,
    const void* d_tiles, const void* d_ntiles, const void* d_perm,
    const void* d_a8, const void* d_sx, void* d_out,
    uint64_t expert_stride_bytes, uint32_t svh_stride,
    int P, int max_tiles, int K, int N, int I_local, int proj_base, int proj_cnt,
    int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (P <= 0 || max_tiles <= 0 || K <= 0 || N <= 0 || proj_cnt <= 0) return;
    ze_kernel_handle_t kern = (eff_k == 4) ? k.k_moe_pre_m64_t256_k4 : ((eff_k == 3) ? k.k_moe_pre_m64_t256_k3 : nullptr);
    if (!kern || (N & 255) != 0) throw std::runtime_error("missing xefitq_v4_moe_pre_m64_pure kernel");
    l0.launch(kern, static_cast<uint32_t>(N >> 8), static_cast<uint32_t>(max_tiles), static_cast<uint32_t>(proj_cnt),
              256u, 1u, 1u,
              d_slab, d_exp_meta, d_svh_all, d_tiles, d_ntiles, d_perm, d_a8, d_sx, d_out,
              static_cast<unsigned long>(expert_stride_bytes), svh_stride,
              P, K, N, I_local, proj_base, E_total, E_loc, ep_rank, ep_size);
}

inline void xefitq_v4_launch_moe_pre_m128_down_atomic(
    L0Runtime& l0, const XeFitqV4Kernels& k, int eff_k,
    const void* d_slab, const void* d_exp_meta, const void* d_svh_all,
    const void* d_tiles, const void* d_ntiles, const void* d_perm, const void* d_topk_w,
    const void* d_a8, const void* d_sx, void* d_acc_f32,
    uint64_t expert_stride_bytes, uint32_t svh_stride,
    int P, int max_tiles, int K, int N, int I_local, int top_k,
    int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (P <= 0 || max_tiles <= 0 || K <= 0 || N <= 0 || top_k <= 0) return;
    ze_kernel_handle_t kern = (eff_k == 4) ? k.k_moe_pre_m128_t256_down_atomic_k4
                                           : ((eff_k == 3) ? k.k_moe_pre_m128_t256_down_atomic_k3 : nullptr);
    if (!kern || (N & 255) != 0) throw std::runtime_error("missing xefitq_v4_moe_pre_m128_t256_down_atomic kernel");
    l0.launch(kern, static_cast<uint32_t>(N >> 8), static_cast<uint32_t>(max_tiles), 1u,
              256u, 1u, 1u,
              d_slab, d_exp_meta, d_svh_all, d_tiles, d_ntiles, d_perm, d_topk_w, d_a8, d_sx, d_acc_f32,
              static_cast<unsigned long>(expert_stride_bytes), svh_stride,
              P, K, N, I_local, top_k, E_total, E_loc, ep_rank, ep_size);
}

inline void xefitq_v4_launch_moe_atomic_finish_sh(
    L0Runtime& l0, const XeFitqV4Kernels& k,
    void* d_acc_f32, const void* d_sh_out, const void* d_sh_gate, void* d_out, int M, int H) {
    if (M <= 0 || H <= 0) return;
    if (!k.k_moe_atomic_finish_sh) throw std::runtime_error("missing xefitq_v4_moe_atomic_finish_sh_bf16");
    l0.launch(k.k_moe_atomic_finish_sh, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u,
              d_acc_f32, d_sh_out, d_sh_gate, d_out, M, H);
}

inline void xefitq_v4_launch_moe_silu_mul_actq(
    L0Runtime& l0, const XeFitqV4Kernels& k,
    const void* d_gate, const void* d_up, const void* d_suh,
    void* d_a8, void* d_sx, int M, int K, int row_stride, int use_suh, int use_h128) {
    if (M <= 0 || K <= 0) return;
    if (!k.k_moe_silu_mul_actq) throw std::runtime_error("missing xefitq_v4_moe_silu_mul_actq_s8");
    l0.launch(k.k_moe_silu_mul_actq, static_cast<uint32_t>(M), 1u, 1u, 64u, 1u, 1u,
              d_gate, d_up, d_suh, d_a8, d_sx, M, K, row_stride, use_suh, use_h128);
}

inline void xefitq_v4_launch_moe_gdn_norm_sig_actq(
    L0Runtime& l0, const XeFitqV4Kernels& k,
    const void* d_o_in, const void* d_z_in, const void* d_norm_w, const void* d_suh,
    void* d_a8, void* d_sx, int z_offset, int z_stride, int Hv, int M, float eps, int use_suh, int use_h128) {
    if (M <= 0 || Hv <= 0) return;
    if (!k.k_moe_gdn_norm_sig_actq) throw std::runtime_error("missing xefitq_v4_moe_gdn_norm_sig_actq_s8");
    l0.launch(k.k_moe_gdn_norm_sig_actq, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u,
              d_o_in, d_z_in, d_norm_w, d_suh, d_a8, d_sx, z_offset, z_stride, Hv, M, eps, use_suh, use_h128);
}

inline void xefitq_v4_launch_moe_attn_gate_mul_actq(
    L0Runtime& l0, const XeFitqV4Kernels& k,
    const void* d_attn_out, const void* d_gate, const void* d_suh,
    void* d_a8, void* d_sx, int M, int K, int use_suh, int use_h128) {
    if (M <= 0 || K <= 0) return;
    if (!k.k_moe_attn_gate_mul_actq) throw std::runtime_error("missing xefitq_v4_moe_attn_gate_mul_actq_s8");
    l0.launch(k.k_moe_attn_gate_mul_actq, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u,
              d_attn_out, d_gate, d_suh, d_a8, d_sx, M, K, use_suh, use_h128);
}

inline void xefitq_v4_launch_moe_actq_pair(
    L0Runtime& l0, const XeFitqV4Kernels& k,
    const void* d_x, const void* d_suh0, const void* d_suh1,
    void* d_a8_0, void* d_sx_0, void* d_a8_1, void* d_sx_1,
    int M, int K, int use_suh0, int use_suh1, int use_h128) {
    if (M <= 0 || K <= 0) return;
    if (!k.k_moe_actq_pair) throw std::runtime_error("missing xefitq_v4_moe_actq_pair_s8");
    l0.launch(k.k_moe_actq_pair, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u,
              d_x, d_suh0, d_suh1, d_a8_0, d_sx_0, d_a8_1, d_sx_1, M, K, use_suh0, use_suh1, use_h128);
}

inline void xefitq_v4_launch_moe_actq_triple(
    L0Runtime& l0, const XeFitqV4Kernels& k,
    const void* d_x, const void* d_suh0, const void* d_suh1, const void* d_suh2,
    void* d_a8_0, void* d_sx_0, void* d_a8_1, void* d_sx_1, void* d_a8_2, void* d_sx_2,
    int M, int K, int use_suh0, int use_suh1, int use_suh2, int use_h128) {
    if (M <= 0 || K <= 0) return;
    if (!k.k_moe_actq_triple) throw std::runtime_error("missing xefitq_v4_moe_actq_triple_s8");
    l0.launch(k.k_moe_actq_triple, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u,
              d_x, d_suh0, d_suh1, d_suh2, d_a8_0, d_sx_0, d_a8_1, d_sx_1, d_a8_2, d_sx_2,
              M, K, use_suh0, use_suh1, use_suh2, use_h128);
}

inline void xefitq_v4_launch_moe_bucket_rot_f16(
    L0Runtime& l0, const XeFitqV4Kernels& k, const void* d_x_bf16, const void* d_perm, const void* d_topk_ids,
    const void* d_exp_meta, const void* d_suh_all, void* d_h16,
    uint32_t suh_stride, int K, int P, int top_k, int pj, int filter_exact_only,
    int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (P <= 0 || K <= 0) return;
    if (!k.k_moe_bucket_rot_f16) throw std::runtime_error("missing xefitq_v4_moe_bucket_rot_f16");
    l0.launch(k.k_moe_bucket_rot_f16, static_cast<uint32_t>(P), 1u, 1u, 128u, 1u, 1u,
              d_x_bf16, d_perm, d_topk_ids, d_exp_meta, d_suh_all, d_h16,
              suh_stride, K, top_k, pj, filter_exact_only, E_total, E_loc, ep_rank, ep_size);
}

inline void xefitq_v4_launch_moe_bucket_rot_f16_gu(
    L0Runtime& l0, const XeFitqV4Kernels& k, const void* d_x_bf16, const void* d_perm, const void* d_topk_ids,
    const void* d_exp_meta, const void* d_suh_all, void* d_h16_g, void* d_h16_u,
    uint32_t suh_stride, int K, int P, int top_k, int filter_exact_only,
    int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (P <= 0 || K <= 0) return;
    if (!k.k_moe_bucket_rot_f16_gu) throw std::runtime_error("missing xefitq_v4_moe_bucket_rot_f16_gu");
    l0.launch(k.k_moe_bucket_rot_f16_gu, static_cast<uint32_t>(P), 1u, 1u, 128u, 1u, 1u,
              d_x_bf16, d_perm, d_topk_ids, d_exp_meta, d_suh_all, d_h16_g, d_h16_u,
              suh_stride, K, top_k, filter_exact_only, E_total, E_loc, ep_rank, ep_size);
}

inline void xefitq_v4_launch_moe_bucket_silu_rot_f16(
    L0Runtime& l0, const XeFitqV4Kernels& k, const void* d_gate, const void* d_up,
    const void* d_perm, const void* d_topk_ids, const void* d_exp_meta, const void* d_suh_all,
    void* d_h16, uint32_t suh_stride, int H, int I_local, int P, int filter_exact_only,
    int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (P <= 0 || I_local <= 0) return;
    if (!k.k_moe_bucket_silu_rot_f16) throw std::runtime_error("missing xefitq_v4_moe_bucket_silu_rot_f16");
    l0.launch(k.k_moe_bucket_silu_rot_f16, static_cast<uint32_t>(P), 1u, 1u, 128u, 1u, 1u,
              d_gate, d_up, d_perm, d_topk_ids, d_exp_meta, d_suh_all, d_h16,
              suh_stride, H, I_local, filter_exact_only, E_total, E_loc, ep_rank, ep_size);
}

inline void xefitq_v4_launch_moe_grp_xmx_f16_m32_generic(
    L0Runtime& l0, const XeFitqV4Kernels& k,
    const void* d_slab, const void* d_exp_meta, const void* d_svh_all,
    const void* d_tiles, const void* d_ntiles, const void* d_perm,
    const void* d_h16_0, const void* d_h16_1,
    void* d_out, uint64_t expert_stride_bytes, uint32_t svh_stride,
    int P, int max_tiles, int K, int N, int I_local, int proj_base, int proj_cnt,
    int filter_exact_only, int row_splits,
    int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (P <= 0 || max_tiles <= 0 || K <= 0 || N <= 0 || proj_cnt <= 0) return;
    ze_kernel_handle_t fn = k.k_moe_grp_xmx_f16_m32_h2 ? k.k_moe_grp_xmx_f16_m32_h2 : k.k_moe_grp_xmx_f16_m32_generic;
    if (!fn) throw std::runtime_error("missing xefitq_v4_moe_grp_xmx_f16_m32_generic");
    const int rs = (row_splits > 1) ? row_splits : 1;
    const void* h16_1 = (d_h16_1 != nullptr) ? d_h16_1 : d_h16_0;
    l0.launch(fn, static_cast<uint32_t>((N + 127) / 128), static_cast<uint32_t>(max_tiles),
              static_cast<uint32_t>(proj_cnt * rs), 128u, 1u, 1u,
              d_slab, d_exp_meta, d_svh_all, d_tiles, d_ntiles, d_perm,
              d_h16_0, h16_1, d_out,
              static_cast<unsigned long>(expert_stride_bytes), svh_stride,
              P, K, N, I_local, proj_base, filter_exact_only, rs, E_total, E_loc, ep_rank, ep_size);
}
#endif // XE_SAFETENSORS_CPU_ONLY

} // namespace xe2

#include "xefitq_v4_moe_w10b_dispatch.hpp"
