// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once

// Pure C++20 planning, slab-loan bin-packing, and GPU-repack offset contracts for
// Qwen4Engine EXL3 layer-major 1-sweep MoE prefill and direct raw-safetensors cold loading.
// Shared between src/qwen4_model.cpp and tests/test_qwen4_exl3_layer_major_cpu.cpp.

#include "dsv41_repack.hpp"
#include "qwen4_exl3.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

inline constexpr size_t kQ4LmLoanAlign = 256;
inline constexpr size_t kQ4Exl3RawAlign = 4096;
inline constexpr size_t kQ4Exl3RawTailPad = 16;   // dsv41_exl3_repack_expert uint4 tail read margin
inline constexpr size_t kQ4Exl3RawMaxGap = 65536;  // max tolerated padding inside a contiguous raw expert span

inline size_t q4_align_up_sz(size_t n, size_t a) noexcept {
    return (n + a - 1u) / a * a;
}

// =========================================================================
// 1. Layer-major prefill eligibility & exact VRAM budget
// =========================================================================

struct Q4LmPrefillGate {
    bool is_exl3 = false;
    bool no_layer_major_env = false;      // XE_NO_LAYER_MAJOR_PREFILL=1
    bool no_exl3_layer_major_env = false; // XE_NO_EXL3_LAYER_MAJOR_PREFILL=1
    int moe_slots = 0;
    int tp_size = 1;
    bool pp_stage = false;
    bool loop_enabled = false;
    bool vision_active = false;
    bool has_dflash_tap = false;
    bool ts_enabled = false;
};

inline bool q4_can_layer_major_prefill(const Q4LmPrefillGate& g) noexcept {
    if (g.no_layer_major_env) return false;
    if (g.is_exl3 && g.no_exl3_layer_major_env) return false;
    return g.moe_slots > 0 && g.tp_size == 1 && !g.pp_stage && !g.loop_enabled &&
           !g.vision_active && !g.has_dflash_tap && !g.ts_enabled;
}

inline int q4_exl3_lm_tile_size(bool all_f16, int pre_tile_override, int p_pairs, int E) noexcept {
    if (all_f16 && (pre_tile_override == 32 || (pre_tile_override == 0 && p_pairs <= 8 * E))) {
        return 32;
    }
    return 128;
}

inline uint64_t q4_lm_tiles_cap_bytes(int sc, int chunk_size, int top_k, int E, int min_tile_sz) noexcept {
    const uint64_t p_sc = static_cast<uint64_t>(sc) * static_cast<uint64_t>(chunk_size) * static_cast<uint64_t>(top_k);
    const uint64_t tdiv = static_cast<uint64_t>(min_tile_sz > 0 ? min_tile_sz : 64);
    const uint64_t max_subwaves = static_cast<uint64_t>(sc) * 2u + 80u;
    // Each expert appears in at most one wave per layer-major group; each subwave split can add <= 1 partial tile.
    return (p_sc / tdiv + static_cast<uint64_t>(E) + max_subwaves) * 3u * sizeof(int);
}

struct Q4LmGroupBytesInput {
    bool is_exl3 = false;
    bool page_state = false;
    int sc = 0;
    int chunk_size = 0;
    int H = 0;
    int hc_dim = 0;
    int hc_count = 0;
    int top_k = 0;
    int E = 0;
    int min_tile_sz = 64;
};

inline uint64_t q4_lm_group_vram_bytes(const Q4LmGroupBytesInput& in) noexcept {
    if (in.sc < 2 || in.chunk_size <= 0) return 0;
    const uint64_t sc = static_cast<uint64_t>(in.sc);
    const uint64_t ch = static_cast<uint64_t>(in.chunk_size);
    const uint64_t H = static_cast<uint64_t>(in.H);
    const uint64_t top_k = static_cast<uint64_t>(in.top_k);
    const uint64_t hc_b = ch * static_cast<uint64_t>(in.hc_dim) * 2u;
    const uint64_t blk_b = ch * H * 2u;
    const uint64_t inj_b = ch * static_cast<uint64_t>(in.hc_count) * sizeof(float);
    const uint64_t topkw_b = ch * top_k * sizeof(float);
    const uint64_t shg_b = ch * sizeof(float);
    const uint64_t exp_b = ch * top_k * H * 2u;
    const uint64_t p_sc = sc * ch * top_k;
    const uint64_t state = in.page_state ? (hc_b + blk_b + inj_b) : (sc - 1u) * (hc_b + blk_b + inj_b);
    // EXL3 holds BF16 x [P_sc, H] + per-pair slot_ids [P_sc * top_k] (each expert has its own suh signs);
    // XeBit holds pre-rotated INT8 xi8 [P_sc, H] + FP32 sx [P_sc].
    const uint64_t act_bytes = in.is_exl3
        ? (sc * ch * H * 2u + p_sc * sizeof(int))
        : (sc * (ch * H + ch * sizeof(float)));
    return state +
           sc * exp_b +
           (sc - 1u) * (topkw_b + shg_b) +
           act_bytes +
           sc * ch * sizeof(int) + // positions
           p_sc * sizeof(int) +    // topk ids
           p_sc * sizeof(int) +    // perm
           q4_lm_tiles_cap_bytes(in.sc, in.chunk_size, in.top_k, in.E, in.min_tile_sz) +
           (sc * 2u + 80u) * sizeof(int); // sub-wave tile counts
}

// =========================================================================
// 2. Prefill Slab Loans planner over multi-slab MoE residency classes
// =========================================================================

struct Q4LmLoanPlacement {
    int slab_idx = -1;
    size_t offset = 0; // byte offset from the start of the loaned tail of slab_idx
    size_t bytes = 0;
};

struct Q4LmLoanPlan {
    bool ok = false;
    int loan_slots = 0;
    std::vector<size_t> slab_used; // bytes used in each slab's loaned tail
    std::vector<Q4LmLoanPlacement> placements;
};

// Maximum slots loanable from a class without violating MoeResidency::check_active(n).
// Keep at least one full layer (E) resident when global, matching the single-sweep working set.
inline int q4_lm_max_loan_slots(int active_slots, int float_slots, int n_layers, int E,
                                bool global_policy, int prob_slots, int max_decode_pairs = 64) noexcept {
    if (prob_slots > 0 || active_slots <= float_slots || n_layers <= 0) return 0;
    const int min_core = global_policy ? std::max(max_decode_pairs, std::min(E, active_slots - float_slots))
                                       : (n_layers * max_decode_pairs);
    const int min_active = float_slots + min_core;
    return active_slots > min_active ? (active_slots - min_active) : 0;
}

// Deterministically packs requested device buffers into the top `loan_slots` slots of a class's tensor slabs.
// Largest requests are placed first; each goes to the slab that minimizes the resulting max(ceil(used / per_expert)).
inline Q4LmLoanPlan q4_lm_plan_slab_loan(const std::vector<size_t>& per_expert_bytes,
                                         int max_loan_slots,
                                         const std::vector<size_t>& req_bytes) {
    Q4LmLoanPlan plan;
    const size_t n_slabs = per_expert_bytes.size();
    if (n_slabs == 0 || max_loan_slots <= 0) return plan;
    plan.slab_used.assign(n_slabs, 0);
    plan.placements.resize(req_bytes.size());

    std::vector<size_t> order(req_bytes.size());
    for (size_t i = 0; i < req_bytes.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (req_bytes[a] != req_bytes[b]) return req_bytes[a] > req_bytes[b];
        return a < b;
    });

    int cur_slots = 0;
    for (size_t idx : order) {
        const size_t need = req_bytes[idx];
        if (need == 0) {
            plan.placements[idx] = {0, 0, 0};
            continue;
        }
        int best_slab = -1;
        int best_slots = max_loan_slots + 1;
        size_t best_off = 0;
        size_t best_end = 0;
        for (size_t s = 0; s < n_slabs; ++s) {
            const size_t pe = per_expert_bytes[s];
            if (pe == 0) continue;
            const size_t off = q4_align_up_sz(plan.slab_used[s], kQ4LmLoanAlign);
            if (need > std::numeric_limits<size_t>::max() - off) continue;
            const size_t end = off + need;
            const uint64_t need_slots = (static_cast<uint64_t>(end) + pe - 1u) / pe;
            if (need_slots > static_cast<uint64_t>(max_loan_slots)) continue;
            const int ns = static_cast<int>(need_slots);
            // Prefer keeping cur_slots unchanged; otherwise pick the smallest resulting loan_slots, then largest slab.
            if (best_slab < 0 ||
                (ns < best_slots) ||
                (ns == best_slots && pe > per_expert_bytes[static_cast<size_t>(best_slab)])) {
                best_slab = static_cast<int>(s);
                best_slots = ns;
                best_off = off;
                best_end = end;
            }
        }
        if (best_slab < 0) return Q4LmLoanPlan{};
        plan.slab_used[static_cast<size_t>(best_slab)] = best_end;
        plan.placements[idx] = {best_slab, best_off, need};
        cur_slots = std::max(cur_slots, best_slots);
    }
    plan.ok = true;
    plan.loan_slots = cur_slots;
    return plan;
}

// =========================================================================
// 3. Direct raw-safetensors EXL3 cold loading + GPU repack offset contract
// =========================================================================

// Per-expert raw safetensors layout for GPU-side dsv41_exl3_repack_expert (zero .xepk file on disk).
// Parts are indexed [0..8]: gate.{trellis,suh,svh}, up.{trellis,suh,svh}, down.{trellis,suh,svh}.
struct Q4Exl3RawExpertDesc {
    uint32_t file_idx = 0;                                        // shard index when contiguous == true
    uint64_t span_off = 0;                                        // min(part_file_off) when contiguous == true
    uint32_t span_bytes = 0;                                      // max(part_file_off + nbytes) - min(part_file_off)
    std::array<uint32_t, kExl3MoeTensorsPerLayer> part_file{};    // shard index per part (used when !contiguous)
    std::array<uint64_t, kExl3MoeTensorsPerLayer> part_off{};     // absolute file offset per part
    std::array<uint32_t, kExl3MoeTensorsPerLayer> raw_off{};      // byte offset inside 4 KiB-aligned O_DIRECT buffer
    bool contiguous = false;
};

inline Q4Exl3RawExpertDesc q4_exl3_build_raw_expert_desc(
    const Exl3MoeExpertLayout& lay,
    const std::array<uint32_t, kExl3MoeTensorsPerLayer>& part_file,
    const std::array<uint64_t, kExl3MoeTensorsPerLayer>& part_off) {
    Q4Exl3RawExpertDesc d;
    d.part_file = part_file;
    d.part_off = part_off;

    bool same_shard = true;
    uint64_t min_off = UINT64_MAX;
    uint64_t max_end = 0;
    for (int t = 0; t < kExl3MoeTensorsPerLayer; ++t) {
        if (part_file[(size_t)t] != part_file[0]) same_shard = false;
        min_off = std::min(min_off, part_off[(size_t)t]);
        max_end = std::max(max_end, part_off[(size_t)t] + lay.tensor_bytes[(size_t)t]);
    }
    const uint64_t span = (max_end > min_off) ? (max_end - min_off) : 0;
    const uint64_t max_contig = static_cast<uint64_t>(lay.vram_bytes) + kQ4Exl3RawMaxGap;
    bool rel_even = true;
    for (int t = 0; t < kExl3MoeTensorsPerLayer; ++t) {
        if (((part_off[(size_t)t] - min_off) & 1u) != 0) rel_even = false;
    }
    if (same_shard && rel_even && span > 0 && span <= max_contig && span <= UINT32_MAX - kQ4Exl3RawAlign) {
        // Store raw_off relative to byte 0 of span_off so H2D strips any odd safetensors header skew
        // (e.g. 8 + header_len % 2 == 1), guaranteeing 2-byte-aligned ushort/uint4 reads in the GPU repack kernel.
        d.contiguous = true;
        d.file_idx = part_file[0];
        d.span_off = min_off;
        d.span_bytes = static_cast<uint32_t>(span);
        for (int t = 0; t < kExl3MoeTensorsPerLayer; ++t) {
            d.raw_off[(size_t)t] = static_cast<uint32_t>(part_off[(size_t)t] - min_off);
        }
    } else {
        // Non-contiguous fallback: H2D copies each part to lay.sub_off[t] (64 B aligned) in d_exl3_raw_stage_.
        d.contiguous = false;
        for (int t = 0; t < kExl3MoeTensorsPerLayer; ++t) {
            d.raw_off[(size_t)t] = static_cast<uint32_t>(lay.sub_off[(size_t)t]);
        }
    }
    return d;
}

inline size_t q4_exl3_raw_slot_bytes(const Exl3MoeExpertLayout& lay, const Q4Exl3RawExpertDesc& d) noexcept {
    if (d.contiguous) {
        const size_t skew = static_cast<size_t>(d.span_off % kQ4Exl3RawAlign);
        return q4_align_up_sz(skew + d.span_bytes + kQ4Exl3RawTailPad, kQ4Exl3RawAlign);
    }
    size_t off = 0;
    for (int t = 0; t < kExl3MoeTensorsPerLayer; ++t) {
        const size_t skew = static_cast<size_t>(d.part_off[(size_t)t] % kQ4Exl3RawAlign);
        off += q4_align_up_sz(skew + lay.tensor_bytes[(size_t)t] + kQ4Exl3RawTailPad, kQ4Exl3RawAlign);
    }
    return off;
}

// Builds the exact Dsv41Repack3 argument block for dsv41_exl3_repack_expert (kernels/deepseek_v41_ops.cl).
// Validates alignment, bounds, and supported Qwen4 EXL3 geometry (H % 128 == 0, I % 128 == 0, b4..b12).
inline Dsv41Repack3 q4_exl3_build_repack_args(const Exl3MoeExpertLayout& lay,
                                              const Q4Exl3RawExpertDesc& d,
                                              size_t raw_buf_bytes) {
    if (lay.H <= 0 || (lay.H & 127) != 0 || lay.I <= 0 || (lay.I & 127) != 0) {
        throw std::runtime_error("Fail-closed: q4_exl3_build_repack_args requires H,I multiples of 128");
    }
    if (!exl3_moe_valid_bits2(lay.bg) || !exl3_moe_valid_bits2(lay.bu) || !exl3_moe_valid_bits2(lay.bd)) {
        throw std::runtime_error("Fail-closed: q4_exl3_build_repack_args unsupported bits2");
    }
    Dsv41Repack3 rp{};
    rp.k[0] = lay.H; rp.n[0] = lay.I; rp.bits2[0] = lay.bg;
    rp.k[1] = lay.H; rp.n[1] = lay.I; rp.bits2[1] = lay.bu;
    rp.k[2] = lay.I; rp.n[2] = lay.H; rp.bits2[2] = lay.bd;
    for (int t = 0; t < kExl3MoeTensorsPerLayer; ++t) {
        const uint64_t ro = d.raw_off[(size_t)t];
        const uint64_t doff = lay.sub_off[(size_t)t];
        const uint64_t nb = lay.tensor_bytes[(size_t)t];
        if ((ro & 1u) != 0 || (doff & (kExl3SubAlign - 1u)) != 0) {
            throw std::runtime_error("Fail-closed: q4_exl3_build_repack_args alignment violation");
        }
        const uint64_t tail = (t % 3 == 0) ? kQ4Exl3RawTailPad : 0;
        if (ro + nb + tail > raw_buf_bytes) {
            throw std::runtime_error("Fail-closed: q4_exl3_build_repack_args raw buffer overrun");
        }
        if (doff + nb > lay.rec_bytes) {
            throw std::runtime_error("Fail-closed: q4_exl3_build_repack_args dst buffer overrun");
        }
        rp.raw_off[t] = ro;
        rp.dst_off[t] = doff;
    }
    return rp;
}

} // namespace xe2
