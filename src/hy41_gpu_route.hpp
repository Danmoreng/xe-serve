// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Hy4.1-flash M=1 batched GPU-routed LatentMoE dispatch helpers (header-only C++20).
// Cuts M=1 routed MoE compute from 2*K_active launches/layer (up to 32) to 2 launches/layer
// (1,312 -> 82 launches/token across 41 MoE layers) and avoids per-layer host sync() by
// staging vslots/weights through a persistent pinned host ring buffer before async H2D.

#include "l0_runtime.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>

namespace xe2 {

inline constexpr int kHy41GpuRouteMaxActive = 16;
inline constexpr int kHy41GpuRouteWgSize = 128;
inline constexpr int kHy41GpuRouteSubgroupSize = 16;
inline constexpr int kHy41GpuRouteRowsPerWg = 8;
inline constexpr const char* kHy41GpuRouteBuildFlags =
    "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt";

// Device-slab offsets matching Hy41Engine::expert_off_[0..3] and expert_slot_bytes_.
struct Hy41ExpertSlabLayout {
    const void* expert_slab = nullptr;
    uint64_t slot_bytes = 0;
    uint64_t off_gu_p = 0;  // expert_off_[0]: gate_up_proj_packed
    uint64_t off_gu_s = 0;  // expert_off_[1]: gate_up_proj_scale
    uint64_t off_dn_p = 0;  // expert_off_[2]: down_proj_packed
    uint64_t off_dn_s = 0;  // expert_off_[3]: down_proj_scale

    static Hy41ExpertSlabLayout from_offsets(const void* slab, size_t slot_bytes_in,
                                             const std::array<size_t, 4>& expert_off) noexcept {
        Hy41ExpertSlabLayout out;
        out.expert_slab = slab;
        out.slot_bytes = static_cast<uint64_t>(slot_bytes_in);
        out.off_gu_p = static_cast<uint64_t>(expert_off[0]);
        out.off_gu_s = static_cast<uint64_t>(expert_off[1]);
        out.off_dn_p = static_cast<uint64_t>(expert_off[2]);
        out.off_dn_s = static_cast<uint64_t>(expert_off[3]);
        return out;
    }

    bool valid() const noexcept {
        return expert_slab != nullptr && slot_bytes > 0;
    }
};

struct Hy41GpuRouteKernels {
    ze_module_handle_t mod = nullptr;
    ze_kernel_handle_t gu_swiglu = nullptr;
    ze_kernel_handle_t down_reduce = nullptr;
    ze_kernel_handle_t router_logits = nullptr;
    ze_kernel_handle_t router_topk = nullptr;
    ze_kernel_handle_t ihc_dot = nullptr;
    ze_kernel_handle_t ihc_apply = nullptr;

    bool ready() const noexcept {
        return gu_swiglu != nullptr && down_reduce != nullptr;
    }

    void load(L0Runtime& rt, const std::string& kernel_dir) {
        mod = rt.load_module(kernel_dir, "hy41_gpu_route", kHy41GpuRouteBuildFlags);
        gu_swiglu = rt.get_kernel(mod, "hy41_int4_g128_moe_m1_batched_gu_swiglu");
        down_reduce = rt.get_kernel(mod, "hy41_int4_g128_moe_m1_batched_down_reduce");
        router_logits = rt.get_kernel(mod, "hy41_router_logits_f32");
        router_topk = rt.get_kernel(mod, "hy41_router_topk_from_logits_f32");
        ihc_dot = rt.get_kernel(mod, "hy41_ihc_dot_f32");
        ihc_apply = rt.get_kernel(mod, "hy41_ihc_apply_bf16");
    }

    static std::optional<Hy41GpuRouteKernels> try_load(L0Runtime& rt, const std::string& kernel_dir) noexcept {
        try {
            Hy41GpuRouteKernels k;
            k.load(rt, kernel_dir);
            return k;
        } catch (...) {
            return std::nullopt;
        }
    }
};

// Persistent pinned host ring + device buffers for zero-sync M=1 vslot/weight H2D.
// Rotating across `ring_cap` slots (>= num_moe_layers) guarantees each async h2d() source
// stays untouched until at least a full forward step completes.
class Hy41GpuRouteScratch {
public:
    Hy41GpuRouteScratch() = default;
    ~Hy41GpuRouteScratch() { reset(); }

    Hy41GpuRouteScratch(const Hy41GpuRouteScratch&) = delete;
    Hy41GpuRouteScratch& operator=(const Hy41GpuRouteScratch&) = delete;

    void init(L0Runtime& rt, int max_active = kHy41GpuRouteMaxActive, int ring_cap = 64) {
        if (max_active <= 0 || max_active > 64) {
            throw std::invalid_argument("Hy41GpuRouteScratch: max_active out of range");
        }
        if (ring_cap <= 0) {
            throw std::invalid_argument("Hy41GpuRouteScratch: ring_cap must be positive");
        }
        reset();
        rt_ = &rt;
        max_active_ = max_active;
        ring_cap_ = ring_cap;
        cursor_ = 0;

        const size_t dev_v_bytes = static_cast<size_t>(max_active_) * sizeof(int32_t);
        const size_t dev_w_bytes = static_cast<size_t>(max_active_) * sizeof(float);
        d_vslots_ = rt_->alloc_device(std::max<size_t>(dev_v_bytes, 64), 64);
        d_weights_ = rt_->alloc_device(std::max<size_t>(dev_w_bytes, 64), 64);

        const size_t ring_v_bytes = static_cast<size_t>(ring_cap_) * dev_v_bytes;
        const size_t ring_w_bytes = static_cast<size_t>(ring_cap_) * dev_w_bytes;
        h_vslots_ring_ = rt_->alloc_host(std::max<size_t>(ring_v_bytes, 64), 64);
        h_weights_ring_ = rt_->alloc_host(std::max<size_t>(ring_w_bytes, 64), 64);
    }

    void reset() noexcept {
        if (rt_ != nullptr) {
            if (d_vslots_) rt_->free_device(d_vslots_);
            if (d_weights_) rt_->free_device(d_weights_);
            if (h_vslots_ring_) rt_->free_host(h_vslots_ring_);
            if (h_weights_ring_) rt_->free_host(h_weights_ring_);
        }
        rt_ = nullptr;
        d_vslots_ = nullptr;
        d_weights_ = nullptr;
        h_vslots_ring_ = nullptr;
        h_weights_ring_ = nullptr;
        max_active_ = 0;
        ring_cap_ = 0;
        cursor_ = 0;
    }

    bool ready() const noexcept {
        return rt_ != nullptr && d_vslots_ != nullptr && d_weights_ != nullptr &&
               h_vslots_ring_ != nullptr && h_weights_ring_ != nullptr;
    }

    void* d_vslots() const noexcept { return d_vslots_; }
    void* d_weights() const noexcept { return d_weights_; }
    int max_active() const noexcept { return max_active_; }
    int ring_cap() const noexcept { return ring_cap_; }

    // Stages `vslots` and `weights` into the next pinned host slot and queues async CCS H2D
    // (no host sync() required; CCS executes H2D in-order before subsequent kernel launches).
    int upload_m1_route_async(std::span<const int32_t> vslots, std::span<const float> weights) {
        if (!ready()) throw std::logic_error("Hy41GpuRouteScratch: not initialized");
        if (vslots.size() != weights.size()) {
            throw std::invalid_argument("Hy41GpuRouteScratch: vslots/weights size mismatch");
        }
        const int n = static_cast<int>(vslots.size());
        if (n > max_active_) {
            throw std::invalid_argument("Hy41GpuRouteScratch: K_active exceeds max_active");
        }
        if (n == 0) return 0;

        const size_t off = static_cast<size_t>(cursor_) * static_cast<size_t>(max_active_);
        int32_t* hv = static_cast<int32_t*>(h_vslots_ring_) + off;
        float* hw = static_cast<float*>(h_weights_ring_) + off;
        std::memcpy(hv, vslots.data(), static_cast<size_t>(n) * sizeof(int32_t));
        std::memcpy(hw, weights.data(), static_cast<size_t>(n) * sizeof(float));

        rt_->h2d(d_vslots_, hv, static_cast<size_t>(n) * sizeof(int32_t));
        rt_->h2d(d_weights_, hw, static_cast<size_t>(n) * sizeof(float));
        cursor_ = (cursor_ + 1) % ring_cap_;
        return n;
    }

private:
    L0Runtime* rt_ = nullptr;
    void* d_vslots_ = nullptr;
    void* d_weights_ = nullptr;
    void* h_vslots_ring_ = nullptr;
    void* h_weights_ring_ = nullptr;
    int max_active_ = 0;
    int ring_cap_ = 0;
    int cursor_ = 0;
};

// Pure-CPU helper: builds aligned [K_active] vslot + weight arrays from top-K expert IDs, weights,
// and owned VRAM slot assignments (in top-K owned order). Non-owned experts get vslot = -1.
// Returns the count of owned experts with vslot >= 0.
template <class OwnsFn>
inline int pack_hy41_m1_route_slots(std::span<const int32_t> topk_ids,
                                    std::span<const float> topk_w,
                                    std::span<const int> owned_vslots,
                                    OwnsFn&& owns_expert,
                                    std::span<int32_t> out_vslots,
                                    std::span<float> out_weights) {
    const size_t k_cnt = topk_ids.size();
    if (topk_w.size() != k_cnt || out_vslots.size() < k_cnt || out_weights.size() < k_cnt) {
        throw std::invalid_argument("pack_hy41_m1_route_slots: span size mismatch");
    }
    size_t owned_idx = 0;
    int active_vram = 0;
    for (size_t k = 0; k < k_cnt; ++k) {
        const int32_t eid = topk_ids[k];
        if (!owns_expert(eid)) {
            out_vslots[k] = -1;
            out_weights[k] = 0.0f;
            continue;
        }
        if (owned_idx >= owned_vslots.size()) {
            throw std::out_of_range("pack_hy41_m1_route_slots: owned_vslots shorter than owned experts");
        }
        const int vs = owned_vslots[owned_idx++];
        out_vslots[k] = vs;
        out_weights[k] = (vs >= 0) ? topk_w[k] : 0.0f;
        if (vs >= 0) ++active_vram;
    }
    return active_vram;
}

inline void validate_hy41_moe_m1_dims(int K_active, int inter, int latent) {
    if (K_active < 0 || K_active > kHy41GpuRouteMaxActive) {
        throw std::invalid_argument("hy41_gpu_route: K_active out of range [0, 16]");
    }
    if (inter <= 0 || (inter % 128) != 0) {
        throw std::invalid_argument("hy41_gpu_route: inter must be a positive multiple of 128");
    }
    if (latent <= 0 || (latent % 128) != 0) {
        throw std::invalid_argument("hy41_gpu_route: latent must be a positive multiple of 128");
    }
}

// Launch 1/2: Batched gate_up_proj + clamped SwiGLU across all K_active experts for M=1.
// Grid: (ceil(inter / 8), K_active, 1), Local: (128, 1, 1).
inline void launch_hy41_moe_m1_batched_gu_swiglu(L0Runtime& rt,
                                                 const Hy41GpuRouteKernels& kernels,
                                                 const Hy41ExpertSlabLayout& slab,
                                                 const void* x_latent,
                                                 const void* d_vslots,
                                                 void* h_out,
                                                 int K_active,
                                                 int inter,
                                                 int latent,
                                                 float swiglu_limit) {
    if (!kernels.ready()) throw std::logic_error("launch_hy41_moe_m1_batched_gu_swiglu: kernels not loaded");
    if (!slab.valid()) throw std::invalid_argument("launch_hy41_moe_m1_batched_gu_swiglu: invalid slab");
    validate_hy41_moe_m1_dims(K_active, inter, latent);
    if (K_active == 0) return;

    const uint32_t gx = static_cast<uint32_t>((inter + kHy41GpuRouteRowsPerWg - 1) / kHy41GpuRouteRowsPerWg);
    const uint32_t gy = static_cast<uint32_t>(K_active);
    rt.launch(kernels.gu_swiglu, gx, gy, 1u, static_cast<uint32_t>(kHy41GpuRouteWgSize), 1u, 1u,
              x_latent, d_vslots, slab.expert_slab, slab.slot_bytes, slab.off_gu_p, slab.off_gu_s,
              h_out, inter, latent, swiglu_limit);
}

// Launch 2/2: Batched down_proj + weighted FP32 reduction into acc_out [latent] for M=1.
// Grid: (ceil(latent / 8), 1, 1), Local: (128, 1, 1).
inline void launch_hy41_moe_m1_batched_down_reduce(L0Runtime& rt,
                                                   const Hy41GpuRouteKernels& kernels,
                                                   const Hy41ExpertSlabLayout& slab,
                                                   const void* h_in,
                                                   const void* d_vslots,
                                                   const void* d_weights,
                                                   void* acc_out,
                                                   int K_active,
                                                   int latent,
                                                   int inter) {
    if (!kernels.ready()) throw std::logic_error("launch_hy41_moe_m1_batched_down_reduce: kernels not loaded");
    if (!slab.valid()) throw std::invalid_argument("launch_hy41_moe_m1_batched_down_reduce: invalid slab");
    validate_hy41_moe_m1_dims(K_active, inter, latent);

    const uint32_t gx = static_cast<uint32_t>((latent + kHy41GpuRouteRowsPerWg - 1) / kHy41GpuRouteRowsPerWg);
    rt.launch(kernels.down_reduce, gx, 1u, 1u, static_cast<uint32_t>(kHy41GpuRouteWgSize), 1u, 1u,
              h_in, d_vslots, d_weights, slab.expert_slab, slab.slot_bytes, slab.off_dn_p, slab.off_dn_s,
              acc_out, K_active, latent, inter);
}

// Full M=1 batched MoE dispatch: async pinned-ring H2D + 2 kernel launches (0 host syncs).
inline void run_hy41_moe_m1_batched(L0Runtime& rt,
                                    const Hy41GpuRouteKernels& kernels,
                                    Hy41GpuRouteScratch& scratch,
                                    const Hy41ExpertSlabLayout& slab,
                                    std::span<const int32_t> vslots,
                                    std::span<const float> weights,
                                    const void* x_latent,
                                    void* d_moe_expert_h,
                                    void* d_moe_latent_acc,
                                    int inter,
                                    int latent,
                                    float swiglu_limit) {
    const int k_active = scratch.upload_m1_route_async(vslots, weights);
    launch_hy41_moe_m1_batched_gu_swiglu(rt, kernels, slab, x_latent, scratch.d_vslots(),
                                         d_moe_expert_h, k_active, inter, latent, swiglu_limit);
    launch_hy41_moe_m1_batched_down_reduce(rt, kernels, slab, d_moe_expert_h, scratch.d_vslots(),
                                           scratch.d_weights(), d_moe_latent_acc, k_active, latent, inter);
}

}  // namespace xe2
