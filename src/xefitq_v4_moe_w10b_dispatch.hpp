// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

namespace xe2 {

#ifndef XE_SAFETENSORS_CPU_ONLY

// ---------------------------------------------------------------------------
// Wave 10B Rocket 1: Zero-Barrier M192 g128 (T512 / T256)
//   + DownAtomic (opt-in) + Tile-Driven Gate+Up g128 ActQ + Generic Mixed-Bitrate
// ---------------------------------------------------------------------------
struct XeFitqV4MoeW10bKernels {
    ze_kernel_handle_t k_actq_gu_tile_g128 = nullptr;
    ze_kernel_handle_t k_m192_g128_t512_k4 = nullptr, k_m192_g128_t512_silu_k4 = nullptr;
    ze_kernel_handle_t k_m192_g128_t512_down_atomic_k4 = nullptr;
    ze_kernel_handle_t k_m192_g128_t256_k4 = nullptr, k_m192_g128_t256_k3 = nullptr;
    ze_kernel_handle_t k_m192_g128_t256_silu_k4 = nullptr, k_m192_g128_t256_silu_k3 = nullptr;
    ze_kernel_handle_t k_m192_g128_t256_down_atomic_k4 = nullptr, k_m192_g128_t256_down_atomic_k3 = nullptr;
    ze_kernel_handle_t k_m192_g128_t512_generic = nullptr, k_m192_g128_t512_silu_generic = nullptr;
    ze_kernel_handle_t k_m192_g128_t256_generic = nullptr, k_m192_g128_t256_silu_generic = nullptr;

    void load(L0Runtime& l0, const XeFitqV4Kernels& k) {
        ze_module_handle_t mod_moe_256 = k.mod_moe;
        ze_module_handle_t mod_moe_128 = k.mod_moe_128 ? k.mod_moe_128 : k.mod_moe;
        if (mod_moe_128) {
            k_actq_gu_tile_g128 = l0.get_kernel(mod_moe_128, "xefitq_v4_moe_bucket_actq_gu_tile_g128_s8");
        }
        const bool is_acm = (l0.arch_tag_.rfind("acm_", 0) == 0);
        if (mod_moe_256 && !is_acm) {
            k_m192_g128_t512_k4      = l0.get_kernel(mod_moe_256, "xefitq_v4_moe_pre_m192_g128_t512_k4");
            k_m192_g128_t512_silu_k4 = l0.get_kernel(mod_moe_256, "xefitq_v4_moe_pre_m192_g128_t512_silu_k4");
            k_m192_g128_t512_down_atomic_k4 = l0.get_kernel(mod_moe_256, "xefitq_v4_moe_pre_m192_g128_t512_down_atomic_k4");
            k_m192_g128_t256_k4      = l0.get_kernel(mod_moe_256, "xefitq_v4_moe_pre_m192_g128_t256_k4");
            k_m192_g128_t256_k3      = l0.get_kernel(mod_moe_256, "xefitq_v4_moe_pre_m192_g128_t256_k3");
            k_m192_g128_t256_silu_k4 = l0.get_kernel(mod_moe_256, "xefitq_v4_moe_pre_m192_g128_t256_silu_k4");
            k_m192_g128_t256_silu_k3 = l0.get_kernel(mod_moe_256, "xefitq_v4_moe_pre_m192_g128_t256_silu_k3");
            k_m192_g128_t256_down_atomic_k4 = l0.get_kernel(mod_moe_256, "xefitq_v4_moe_pre_m192_g128_t256_down_atomic_k4");
            k_m192_g128_t256_down_atomic_k3 = l0.get_kernel(mod_moe_256, "xefitq_v4_moe_pre_m192_g128_t256_down_atomic_k3");
            k_m192_g128_t512_generic      = l0.get_kernel(mod_moe_256, "xefitq_v4_moe_pre_m128_g128_t512_generic");
            k_m192_g128_t512_silu_generic = l0.get_kernel(mod_moe_256, "xefitq_v4_moe_pre_m128_g128_t512_silu_generic");
            k_m192_g128_t256_generic      = l0.get_kernel(mod_moe_256, "xefitq_v4_moe_pre_m128_g128_t256_generic");
            k_m192_g128_t256_silu_generic = l0.get_kernel(mod_moe_256, "xefitq_v4_moe_pre_m128_g128_t256_silu_generic");
        }
    }

    bool has_m192_g128(int fixed_k) const noexcept {
        if (fixed_k == 4) return k_m192_g128_t256_k4 != nullptr && k_m192_g128_t256_silu_k4 != nullptr;
        if (fixed_k == 3) return k_m192_g128_t256_k3 != nullptr && k_m192_g128_t256_silu_k3 != nullptr;
        if (fixed_k == 0) return k_m192_g128_t256_generic != nullptr && k_m192_g128_t256_silu_generic != nullptr;
        return false;
    }
    bool has_m192_g128_down_atomic(int fixed_k) const noexcept {
        return (fixed_k == 4) ? (k_m192_g128_t256_down_atomic_k4 != nullptr)
                              : (fixed_k == 3 && k_m192_g128_t256_down_atomic_k3 != nullptr);
    }
};

inline void xefitq_v4_launch_moe_bucket_actq_gu_tile_g128_s8(
    L0Runtime& l0, const XeFitqV4MoeW10bKernels& w,
    const void* d_x_bf16, const void* d_tiles, const void* d_ntiles, const void* d_perm,
    const void* d_exp_meta, const void* d_suh_all,
    void* d_a8_g, void* d_a8_u, void* d_sx_g, void* d_sx_u,
    uint32_t suh_stride, int max_tiles, int tile_sz, int rows_per_wg,
    int P, int K, int top_k, int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (max_tiles <= 0 || P <= 0 || K <= 0 || top_k <= 0) return;
    if (!w.k_actq_gu_tile_g128) throw std::runtime_error("missing xefitq_v4_moe_bucket_actq_gu_tile_g128_s8");
    const int rpw = std::max(8, std::min(tile_sz, rows_per_wg));
    const uint32_t splits = static_cast<uint32_t>((tile_sz + rpw - 1) / rpw);
    l0.launch(w.k_actq_gu_tile_g128, static_cast<uint32_t>(max_tiles), splits, 1u, 256u, 1u, 1u,
              d_x_bf16, d_tiles, d_ntiles, d_perm, d_exp_meta, d_suh_all,
              d_a8_g, d_a8_u, d_sx_g, d_sx_u, suh_stride, P, K, top_k, rpw,
              E_total, E_loc, ep_rank, ep_size);
}

// width_mode: 512 (T512) or 256 (T256)
inline void xefitq_v4_launch_moe_pre_m192_g128_pure(
    L0Runtime& l0, const XeFitqV4MoeW10bKernels& w, int fixed_k, int width_mode,
    const void* d_slab, const void* d_exp_meta, const void* d_svh_all,
    const void* d_tiles, const void* d_ntiles, const void* d_perm,
    const void* d_a8, const void* d_sx, void* d_out,
    uint64_t expert_stride_bytes, uint32_t svh_stride,
    int P, int max_tiles, int K, int N, int I_local, int proj_base, int n_proj,
    int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (P <= 0 || max_tiles <= 0 || N <= 0 || K <= 0 || n_proj <= 0) return;
    ze_kernel_handle_t fn = nullptr;
    uint32_t tile_n = 256u, lsz = 256u;
    if (width_mode == 512 && (N & 511) == 0) {
        if (fixed_k == 4 && w.k_m192_g128_t512_k4) { fn = w.k_m192_g128_t512_k4; tile_n = 512u; lsz = 512u; }
        else if (fixed_k == 0 && w.k_m192_g128_t512_generic) { fn = w.k_m192_g128_t512_generic; tile_n = 512u; lsz = 512u; }
    }
    if (!fn) {
        fn = (fixed_k == 4) ? w.k_m192_g128_t256_k4
           : ((fixed_k == 3) ? w.k_m192_g128_t256_k3
                             : ((fixed_k == 0) ? w.k_m192_g128_t256_generic : nullptr));
    }
    if (!fn) throw std::runtime_error("missing xefitq_v4_moe_pre_m192_g128 pure kernel");
    if ((N % static_cast<int>(tile_n)) != 0) throw std::runtime_error("pre_m192_g128_pure requires N % tile_n == 0");
    l0.launch(fn, static_cast<uint32_t>(N) / tile_n, static_cast<uint32_t>(max_tiles), static_cast<uint32_t>(n_proj),
              lsz, 1u, 1u,
              d_slab, d_exp_meta, d_svh_all, d_tiles, d_ntiles, d_perm, d_a8, d_sx, d_out,
              expert_stride_bytes, svh_stride, P, K, N, I_local, proj_base, E_total, E_loc, ep_rank, ep_size);
}

inline void xefitq_v4_launch_moe_pre_m192_g128_silu(
    L0Runtime& l0, const XeFitqV4MoeW10bKernels& w, int fixed_k, int width_mode,
    const void* d_slab, const void* d_exp_meta, const void* d_svh_all, const void* d_suh_all,
    const void* d_tiles, const void* d_ntiles,
    const void* d_a8, const void* d_sx, const void* d_gate,
    void* d_out_a8, void* d_out_sx,
    uint64_t expert_stride_bytes, uint32_t svh_stride, uint32_t suh_stride,
    int P, int max_tiles, int K, int N,
    int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (P <= 0 || max_tiles <= 0 || N <= 0 || K <= 0) return;
    ze_kernel_handle_t fn = nullptr;
    uint32_t tile_n = 256u, lsz = 256u;
    if (width_mode == 512 && (N & 511) == 0) {
        if (fixed_k == 4 && w.k_m192_g128_t512_silu_k4) { fn = w.k_m192_g128_t512_silu_k4; tile_n = 512u; lsz = 512u; }
        else if (fixed_k == 0 && w.k_m192_g128_t512_silu_generic) { fn = w.k_m192_g128_t512_silu_generic; tile_n = 512u; lsz = 512u; }
    }
    if (!fn) {
        fn = (fixed_k == 4) ? w.k_m192_g128_t256_silu_k4
           : ((fixed_k == 3) ? w.k_m192_g128_t256_silu_k3
                             : ((fixed_k == 0) ? w.k_m192_g128_t256_silu_generic : nullptr));
    }
    if (!fn) throw std::runtime_error("missing xefitq_v4_moe_pre_m192_g128 silu kernel");
    if ((N % static_cast<int>(tile_n)) != 0) throw std::runtime_error("pre_m192_g128_silu requires N % tile_n == 0");
    l0.launch(fn, static_cast<uint32_t>(N) / tile_n, static_cast<uint32_t>(max_tiles), 1u,
              lsz, 1u, 1u,
              d_slab, d_exp_meta, d_svh_all, d_suh_all, d_tiles, d_ntiles,
              d_a8, d_sx, d_gate, d_out_a8, d_out_sx,
              expert_stride_bytes, svh_stride, suh_stride, P, K, N, E_total, E_loc, ep_rank, ep_size);
}

inline void xefitq_v4_launch_moe_pre_m192_g128_down_atomic(
    L0Runtime& l0, const XeFitqV4MoeW10bKernels& w, int fixed_k, int width_mode,
    const void* d_slab, const void* d_exp_meta, const void* d_svh_all,
    const void* d_tiles, const void* d_ntiles, const void* d_perm, const void* d_topk_w,
    const void* d_a8, const void* d_sx, void* d_acc_f32,
    uint64_t expert_stride_bytes, uint32_t svh_stride,
    int P, int max_tiles, int K, int N, int I_local, int top_k,
    int E_total, int E_loc, int ep_rank = 0, int ep_size = 1) {
    if (P <= 0 || max_tiles <= 0 || N <= 0 || K <= 0) return;
    ze_kernel_handle_t fn = nullptr;
    uint32_t tile_n = 256u, lsz = 256u;
    if (width_mode == 512 && fixed_k == 4 && (N & 511) == 0 && w.k_m192_g128_t512_down_atomic_k4) {
        fn = w.k_m192_g128_t512_down_atomic_k4; tile_n = 512u; lsz = 512u;
    } else {
        fn = (fixed_k == 4) ? w.k_m192_g128_t256_down_atomic_k4 : ((fixed_k == 3) ? w.k_m192_g128_t256_down_atomic_k3 : nullptr);
    }
    if (!fn) throw std::runtime_error("missing xefitq_v4_moe_pre_m192_g128 down_atomic kernel");
    if ((N % static_cast<int>(tile_n)) != 0) throw std::runtime_error("pre_m192_g128_down_atomic requires N % tile_n == 0");
    l0.launch(fn, static_cast<uint32_t>(N) / tile_n, static_cast<uint32_t>(max_tiles), 1u,
              lsz, 1u, 1u,
              d_slab, d_exp_meta, d_svh_all, d_tiles, d_ntiles, d_perm, d_topk_w, d_a8, d_sx, d_acc_f32,
              expert_stride_bytes, svh_stride, P, K, N, I_local, top_k, E_total, E_loc, ep_rank, ep_size);
}

#endif // XE_SAFETENSORS_CPU_ONLY

} // namespace xe2
