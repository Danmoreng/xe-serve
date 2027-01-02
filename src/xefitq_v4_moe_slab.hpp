// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "dsv41_ep.hpp"
#include "host_pin_budget.hpp"
#include "qwen4_moe_tiers.hpp"
#include "xefitq_v4_format.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#ifndef XE_SAFETENSORS_CPU_ONLY
#include "l0_runtime.hpp"
#endif

namespace xe2 {

// Cap each pinned host slab chunk at 2 GiB (4 KiB aligned, whole-expert slot multiples)
// to avoid oversized imported-host mappings (> 4 GiB).
inline constexpr uint64_t kXeFitqMaxPinnedChunkBytes = 2ULL << 30;
inline constexpr uint64_t kXeFitqV4HeaderBytes = static_cast<uint64_t>(kXeFitqV4HeaderWords) * 4ULL;

struct XeFitqMoeExpertShape {
    uint32_t hidden_size = 0;  // K for gate/up, N for down
    uint32_t moe_inter = 0;    // N for gate/up, K for down
    uint32_t bpw_n16 = 64;     // 1/16 bpw integer (64 = 4.000 bpw)
    bool bit1_suh = true;      // bit-1 Rademacher suh (K/8 B) vs FP16 (2*K B)
    bool share_gu_suh = true;  // gate & up share one input suh vector
    uint32_t n_proj = 3;       // 3 = gate/up/down; 2 = NemoChonk w1+w2 (no up)

    uint64_t gate_tiles() const noexcept {
        return (uint64_t(moe_inter) * uint64_t(hidden_size)) / static_cast<uint64_t>(kXeFitqV4TileLen);
    }
    uint64_t up_tiles() const noexcept { return (n_proj == 2u) ? 0ULL : gate_tiles(); }
    uint64_t down_tiles() const noexcept { return gate_tiles(); }
    uint64_t total_tiles() const noexcept { return gate_tiles() + up_tiles() + down_tiles(); }
    uint64_t tile_bytes() const noexcept { return static_cast<uint64_t>(bpw_n16) * 2ULL; }
    uint64_t gate_payload_bytes() const noexcept { return gate_tiles() * tile_bytes(); }
    uint64_t up_payload_bytes() const noexcept { return up_tiles() * tile_bytes(); }
    uint64_t down_payload_bytes() const noexcept { return down_tiles() * tile_bytes(); }
    uint64_t raw_payload_bytes() const noexcept { return total_tiles() * tile_bytes(); }

};

inline constexpr XeFitqMoeExpertShape xefitq_qwen4_35b_expert_shape(uint32_t bpw_n16, bool bit1_suh) noexcept {
    return XeFitqMoeExpertShape{2048u, 512u, bpw_n16, bit1_suh, true, 3u};
}

inline constexpr XeFitqMoeExpertShape xefitq_nemochonk_nano_2proj_shape(uint32_t bpw_n16, bool bit1_suh) noexcept {
    return XeFitqMoeExpertShape{768u, 4096u, bpw_n16, bit1_suh, false, 2u};
}

// Canonical GLM-5.3 routed expert: gate[2048,4096]+up[2048,4096]+down[4096,2048] = 98,304 tiles.
// raw_payload(n16) = 98,304 * 2 * n16 = 48 * 4096 * n16 => 0 B O_DIRECT pad for every rung.
inline constexpr XeFitqMoeExpertShape xefitq_glm53_expert_shape(uint32_t bpw_n16) noexcept {
    return XeFitqMoeExpertShape{4096u, 2048u, bpw_n16, true, true};
}

inline constexpr uint64_t xefitq_odirect_pad_bytes(uint64_t payload_bytes) noexcept {
    const uint64_t rem = payload_bytes % kMoeIoAlign;
    return rem == 0ULL ? 0ULL : (kMoeIoAlign - rem);
}

enum class XeFitqMoeProj : uint8_t { GateOrW1 = 0, Up = 1, DownOrW2 = 2 };

// Per-expert independent projection payload sizes (KroQ v4: gate/up/down may carry distinct bpw_n16).
struct XeFitqMoeExpertProjSizes {
    uint64_t gate_bytes = 0;
    uint64_t up_bytes = 0;
    uint64_t down_bytes = 0;
    uint64_t raw_bytes() const noexcept { return gate_bytes + up_bytes + down_bytes; }
};

struct XeFitqMoeSlabLayout {
    uint32_t num_experts = 0;
    uint32_t bpw_n16 = 0;
    uint64_t file_base_offset = 0;
    uint64_t expert_raw_bytes = 0;
    uint64_t expert_stride_bytes = 0;
    uint64_t gate_off = 0;
    uint64_t up_off = 0;
    uint64_t down_off = 0;
    uint64_t host_region_bytes = 0;
    bool zero_pad_odirect = false;
    // Phase B1 / KroQ v4: variable per-expert (and per-projection) bucket slab (zero-ABI: kernel receives
    // expert_stride_bytes == 0ULL and reads absolute byte offsets from XeFitqV4MoeExpertDevMeta.{gate,up,down}_off).
    bool variable_bucket_slab = false;
    uint64_t total_variable_bytes = 0;
    uint64_t max_expert_stride_bytes = 0;
    std::vector<uint64_t> expert_offsets;
    std::vector<uint64_t> expert_strides;
    std::vector<XeFitqMoeExpertProjSizes> expert_proj_sizes;

    uint64_t total_slab_bytes() const noexcept {
        return variable_bucket_slab ? total_variable_bytes : (uint64_t(num_experts) * expert_stride_bytes);
    }
    uint64_t kernel_expert_stride_bytes() const noexcept {
        return variable_bucket_slab ? 0ULL : expert_stride_bytes;
    }
    uint64_t expert_slot_stride(uint32_t expert_idx) const {
        if (expert_idx >= num_experts) throw std::out_of_range("XeFitqMoeSlabLayout: expert_idx out of range");
        return variable_bucket_slab ? expert_strides[expert_idx] : expert_stride_bytes;
    }
    uint64_t expert_slab_offset(uint32_t expert_idx) const {
        if (expert_idx >= num_experts) throw std::out_of_range("XeFitqMoeSlabLayout: expert_idx out of range");
        if (variable_bucket_slab) return expert_offsets[expert_idx];
        if (expert_idx > 0u && expert_stride_bytes > std::numeric_limits<uint64_t>::max() / uint64_t(expert_idx)) {
            throw std::overflow_error("XeFitqMoeSlabLayout: expert_file_offset multiplication overflow");
        }
        return uint64_t(expert_idx) * expert_stride_bytes;
    }
    uint64_t expert_file_offset(uint32_t expert_idx) const {
        const uint64_t off = expert_slab_offset(expert_idx);
        if (file_base_offset > std::numeric_limits<uint64_t>::max() - off) {
            throw std::overflow_error("XeFitqMoeSlabLayout: expert_file_offset overflow");
        }
        return file_base_offset + off;
    }
    uint64_t expert_proj_rel_offset(uint32_t expert_idx, XeFitqMoeProj proj) const {
        if (expert_idx >= num_experts) throw std::out_of_range("XeFitqMoeSlabLayout: expert_idx out of range");
        if (variable_bucket_slab) {
            if (expert_proj_sizes.size() != num_experts) {
                throw std::runtime_error("XeFitqMoeSlabLayout: variable slab missing per-projection sizes");
            }
            const auto& ps = expert_proj_sizes[expert_idx];
            switch (proj) {
                case XeFitqMoeProj::GateOrW1: return 0ULL;
                case XeFitqMoeProj::Up:
                    if (ps.up_bytes == 0ULL) throw std::invalid_argument("XeFitqMoeSlabLayout: 2-proj expert has no up projection");
                    return ps.gate_bytes;
                case XeFitqMoeProj::DownOrW2: return ps.gate_bytes + ps.up_bytes;
            }
            throw std::invalid_argument("XeFitqMoeSlabLayout: unknown projection");
        }
        switch (proj) {
            case XeFitqMoeProj::GateOrW1: return gate_off;
            case XeFitqMoeProj::Up:
                if (up_off == down_off) throw std::invalid_argument("XeFitqMoeSlabLayout: 2-proj layout has no up projection");
                return up_off;
            case XeFitqMoeProj::DownOrW2: return down_off;
        }
        throw std::invalid_argument("XeFitqMoeSlabLayout: unknown projection");
    }
    uint64_t expert_proj_abs_offset(uint32_t expert_idx, XeFitqMoeProj proj) const {
        return expert_slab_offset(expert_idx) + expert_proj_rel_offset(expert_idx, proj);
    }
    uint64_t expert_proj_bytes(uint32_t expert_idx, XeFitqMoeProj proj) const {
        if (expert_idx >= num_experts) throw std::out_of_range("XeFitqMoeSlabLayout: expert_idx out of range");
        if (variable_bucket_slab) {
            if (expert_proj_sizes.size() != num_experts) {
                throw std::runtime_error("XeFitqMoeSlabLayout: variable slab missing per-projection sizes");
            }
            const auto& ps = expert_proj_sizes[expert_idx];
            if (proj == XeFitqMoeProj::GateOrW1) return ps.gate_bytes;
            if (proj == XeFitqMoeProj::Up) {
                if (ps.up_bytes == 0ULL) throw std::invalid_argument("XeFitqMoeSlabLayout: 2-proj expert has no up projection");
                return ps.up_bytes;
            }
            return ps.down_bytes;
        }
        if (proj == XeFitqMoeProj::GateOrW1) return up_off - gate_off;
        if (proj == XeFitqMoeProj::Up) {
            if (up_off == down_off) throw std::invalid_argument("XeFitqMoeSlabLayout: 2-proj layout has no up projection");
            return down_off - up_off;
        }
        return expert_raw_bytes - down_off;
    }
};

// Build a 4 KiB-aligned variable-size per-expert slab with independent per-projection (gate, up, down) byte sizes
// (KroQ v4 ABI §C). Each expert slot is [ gate | up | down | zero pad to 4 KiB ]; kernel_expert_stride_bytes() == 0.
inline XeFitqMoeSlabLayout build_variable_odirect_slab_per_proj(
    std::span<const XeFitqMoeExpertProjSizes> proj_sizes, uint64_t file_base_offset = 0) {
    if (proj_sizes.empty()) {
        throw std::invalid_argument("XeFITQ MoE variable per-proj slab: proj_sizes must be non-empty");
    }
    if ((file_base_offset % kMoeIoAlign) != 0) {
        throw std::runtime_error("XeFITQ MoE variable per-proj slab: file_base_offset is not 4 KiB aligned");
    }
    XeFitqMoeSlabLayout out;
    out.num_experts = static_cast<uint32_t>(proj_sizes.size());
    out.file_base_offset = file_base_offset;
    out.variable_bucket_slab = true;
    out.expert_offsets.resize(proj_sizes.size());
    out.expert_strides.resize(proj_sizes.size());
    out.expert_proj_sizes.assign(proj_sizes.begin(), proj_sizes.end());
    uint64_t cursor = 0;
    uint64_t max_raw = 0;
    uint64_t max_stride = 0;
    bool all_zero_pad = true;
    for (size_t i = 0; i < proj_sizes.size(); ++i) {
        const auto& ps = proj_sizes[i];
        if (ps.gate_bytes == 0 || ps.down_bytes == 0) {
            throw std::invalid_argument("XeFITQ MoE variable per-proj slab: gate_bytes and down_bytes must be > 0");
        }
        const uint64_t raw_b = ps.raw_bytes();
        const uint64_t stride = moe_align_up(raw_b);
        if ((raw_b % kMoeIoAlign) != 0) all_zero_pad = false;
        out.expert_offsets[i] = cursor;
        out.expert_strides[i] = stride;
        cursor += stride;
        max_raw = std::max(max_raw, raw_b);
        max_stride = std::max(max_stride, stride);
    }
    out.expert_raw_bytes = max_raw;
    out.expert_stride_bytes = 0ULL;
    out.max_expert_stride_bytes = max_stride;
    out.total_variable_bytes = cursor;
    out.host_region_bytes = max_stride;
    out.zero_pad_odirect = all_zero_pad;
    return out;
}

// Build a 4 KiB-aligned variable-size per-expert slab layout (Phase B1 4-bucket router-Zipf un-slabbing).
// Every expert slot starts on a 4 KiB boundary; kernel_expert_stride_bytes() returns 0ULL so OpenCL kernels
// use absolute byte offsets stored in XeFitqV4MoeExpertMeta.{gate,up,down}_off without ABI changes.
inline XeFitqMoeSlabLayout build_variable_odirect_slab(
    std::span<const uint64_t> expert_raw_sizes, uint64_t file_base_offset = 0) {
    if (expert_raw_sizes.empty()) {
        throw std::invalid_argument("XeFITQ MoE variable slab: expert_raw_sizes must be non-empty");
    }
    if ((file_base_offset % kMoeIoAlign) != 0) {
        throw std::runtime_error("XeFITQ MoE variable slab: file_base_offset is not 4 KiB aligned");
    }
    XeFitqMoeSlabLayout out;
    out.num_experts = static_cast<uint32_t>(expert_raw_sizes.size());
    out.file_base_offset = file_base_offset;
    out.variable_bucket_slab = true;
    out.expert_offsets.resize(expert_raw_sizes.size());
    out.expert_strides.resize(expert_raw_sizes.size());
    uint64_t cursor = 0;
    uint64_t max_raw = 0;
    uint64_t max_stride = 0;
    bool all_zero_pad = true;
    for (size_t i = 0; i < expert_raw_sizes.size(); ++i) {
        const uint64_t raw_b = expert_raw_sizes[i];
        if (raw_b == 0) {
            throw std::invalid_argument("XeFITQ MoE variable slab: expert raw payload size must be > 0");
        }
        const uint64_t stride = moe_align_up(raw_b);
        if ((raw_b % kMoeIoAlign) != 0) all_zero_pad = false;
        out.expert_offsets[i] = cursor;
        out.expert_strides[i] = stride;
        cursor += stride;
        max_raw = std::max(max_raw, raw_b);
        max_stride = std::max(max_stride, stride);
    }
    out.expert_raw_bytes = max_raw;
    out.expert_stride_bytes = 0ULL;
    out.max_expert_stride_bytes = max_stride;
    out.total_variable_bytes = cursor;
    out.host_region_bytes = max_stride;
    out.zero_pad_odirect = all_zero_pad;
    return out;
}

// Fail-closed 4 KiB O_DIRECT slab validator: rejects unaligned offsets/strides and non-zero pad.
inline XeFitqMoeSlabLayout validate_odirect_slab(
    const XeFitqMoeExpertShape& shape, uint32_t num_experts, uint64_t file_base_offset,
    uint64_t expert_stride_bytes = 0, bool require_zero_pad = true) {
    if (num_experts == 0) throw std::invalid_argument("XeFITQ MoE slab: num_experts must be > 0");
    if (!xefitq_v4_valid_n16_v41(shape.bpw_n16)) throw std::invalid_argument("XeFITQ MoE slab: unsupported bpw_n16");
    if (shape.n_proj != 2u && shape.n_proj != 3u) {
        throw std::invalid_argument("XeFITQ MoE slab: n_proj must be 2 (w1+w2) or 3 (gate/up/down)");
    }
    if (shape.hidden_size == 0 || shape.moe_inter == 0 ||
        (shape.hidden_size % 256u) != 0 || (shape.moe_inter % 256u) != 0) {
        throw std::invalid_argument("XeFITQ MoE slab: hidden_size and moe_inter must be multiples of 256");
    }
    if ((file_base_offset % kMoeIoAlign) != 0) {
        throw std::runtime_error("XeFITQ MoE slab: file_base_offset is not 4 KiB aligned for O_DIRECT");
    }
    const uint64_t g_tiles = shape.gate_tiles();
    const uint64_t tile_b = shape.tile_bytes();
    if (tile_b > 0ULL && g_tiles > std::numeric_limits<uint64_t>::max() / tile_b) {
        throw std::overflow_error("XeFITQ MoE slab: gate_payload_bytes overflows uint64_t");
    }
    const uint64_t gate_b = g_tiles * tile_b;
    const uint64_t up_b = (shape.n_proj == 2u) ? 0ULL : gate_b;
    const uint64_t down_b = gate_b;
    if (gate_b > std::numeric_limits<uint64_t>::max() - up_b ||
        gate_b + up_b > std::numeric_limits<uint64_t>::max() - down_b) {
        throw std::overflow_error("XeFITQ MoE slab: expert raw payload bytes overflow uint64_t");
    }
    const uint64_t raw_b = gate_b + up_b + down_b;
    const bool zero_pad = (raw_b % kMoeIoAlign) == 0;
    if (require_zero_pad && !zero_pad) {
        throw std::runtime_error("XeFITQ MoE slab: raw_payload % 4096 != 0 (O_DIRECT zero-pad violated)");
    }
    if (expert_stride_bytes == 0 && raw_b > std::numeric_limits<uint64_t>::max() - (kMoeIoAlign - 1ULL)) {
        throw std::overflow_error("XeFITQ MoE slab: raw_payload overflows 4 KiB alignment");
    }
    const uint64_t stride = (expert_stride_bytes == 0) ? moe_align_up(raw_b) : expert_stride_bytes;
    if (stride < raw_b || (stride % kMoeIoAlign) != 0) {
        throw std::runtime_error("XeFITQ MoE slab: expert_stride_bytes invalid or not 4 KiB aligned");
    }
    if (require_zero_pad && stride != raw_b) {
        throw std::runtime_error("XeFITQ MoE slab: inter-expert padding violates zero-pad O_DIRECT layout");
    }
    if (stride > std::numeric_limits<uint64_t>::max() / uint64_t(num_experts)) {
        throw std::overflow_error("XeFITQ MoE slab: total slab bytes overflow uint64_t");
    }
    const uint64_t total_slab = uint64_t(num_experts) * stride;
    if (file_base_offset > std::numeric_limits<uint64_t>::max() - total_slab) {
        throw std::overflow_error("XeFITQ MoE slab: file_base_offset + total slab bytes overflow uint64_t");
    }
    XeFitqMoeSlabLayout out;
    out.num_experts = num_experts;
    out.bpw_n16 = shape.bpw_n16;
    out.file_base_offset = file_base_offset;
    out.expert_raw_bytes = raw_b;
    out.expert_stride_bytes = stride;
    out.gate_off = 0;
    out.up_off = gate_b;
    out.down_off = gate_b + up_b;
    out.host_region_bytes = zero_pad ? stride : static_cast<uint64_t>(moe_row_region_bytes(raw_b));
    out.zero_pad_odirect = zero_pad && (stride == raw_b);
    return out;
}

// Fail-closed EP shard plan for KroQ 2-proj (NemoChonk) and 3-proj (Qwen4/GLM/DS) MoE 4 KiB slabs.
// Reuses interleaved ownership (global_e % ep_size == ep_rank) and dense local indexing (global_e / ep_size).
struct XeFitqMoeEpPlan {
    int ep_rank = 0;
    int ep_size = 1;
    uint32_t total_experts = 0;
    uint32_t local_experts = 0;
    XeFitqMoeSlabLayout layout{};

    bool owns(int global_e) const noexcept {
        return (ep_size == 1) ? (global_e >= 0 && uint32_t(global_e) < total_experts)
                              : dsv41_ep_owns(global_e, ep_rank, ep_size);
    }
    int local_expert_id(int global_e) const noexcept {
        if (global_e < 0 || uint32_t(global_e) >= total_experts) return -1;
        if (ep_size == 1) return global_e;
        return dsv41_ep_owns(global_e, ep_rank, ep_size) ? (global_e / ep_size) : -1;
    }
    int global_expert_id(uint32_t local_e) const {
        if (local_e >= local_experts) throw std::out_of_range("XeFitqMoeEpPlan: local_e out of range");
        return (ep_size == 1) ? static_cast<int>(local_e) : (static_cast<int>(local_e) * ep_size + ep_rank);
    }
};

inline XeFitqMoeEpPlan plan_xefitq_moe_ep(
    const XeFitqMoeExpertShape& shape, uint32_t total_experts, int ep_rank, int ep_size,
    uint64_t file_base_offset = 0, uint64_t expert_stride_bytes = 0, bool require_zero_pad = true) {
    if (ep_size != 1 && ep_size != 2 && ep_size != 4) {
        throw std::invalid_argument("XeFITQ MoE EP slab: ep_size must be 1, 2, or 4");
    }
    if (ep_rank < 0 || ep_rank >= ep_size) {
        throw std::invalid_argument("XeFITQ MoE EP slab: ep_rank out of range");
    }
    if (total_experts == 0) {
        throw std::invalid_argument("XeFITQ MoE EP slab: total_experts must be > 0");
    }
    const int e_loc = (ep_size == 1) ? static_cast<int>(total_experts)
                                     : dsv41_ep_local_count(static_cast<int>(total_experts), ep_rank, ep_size);
    if (e_loc <= 0) {
        throw std::runtime_error("XeFITQ MoE EP slab: rank owns 0 experts");
    }
    XeFitqMoeEpPlan out;
    out.ep_rank = ep_rank;
    out.ep_size = ep_size;
    out.total_experts = total_experts;
    out.local_experts = static_cast<uint32_t>(e_loc);
    out.layout = validate_odirect_slab(shape, out.local_experts, file_base_offset, expert_stride_bytes,
                                       require_zero_pad);
    return out;
}

// Fail-closed TP shard plan for KroQ 3-proj (gate/up RowN + down ColK) MoE 4 KiB slabs.
// Enforces 256-col/row trellis-tile alignment on the split intermediate dim so RowN (16/128) and ColK (256)
// agree identically across gate, up, and down projections.
struct XeFitqMoeTpProjPlan {
    int tp_rank = 0;
    int tp_size = 1;
    uint32_t full_hidden = 0;
    uint32_t full_inter = 0;
    uint32_t inter_begin = 0;
    uint32_t local_inter = 0;
    XeFitqMoeExpertShape local_shape{};
    XeFitqMoeSlabLayout layout{};
    bool sharded = false;
};

inline XeFitqMoeTpProjPlan plan_xefitq_moe_tp_3proj(
    const XeFitqMoeExpertShape& full_shape, uint32_t num_experts, int tp_rank, int tp_size,
    uint64_t file_base_offset = 0, uint64_t expert_stride_bytes = 0, bool require_zero_pad = false) {
    if (full_shape.n_proj != 3u) {
        throw std::invalid_argument("XeFITQ MoE TP 3-proj slab: requires n_proj == 3 (use EP for 2-proj)");
    }
    if (tp_size < 1 || tp_rank < 0 || tp_rank >= tp_size) {
        throw std::invalid_argument("XeFITQ MoE TP 3-proj slab: tp_rank/tp_size out of range");
    }
    if (full_shape.hidden_size == 0 || full_shape.moe_inter == 0 ||
        (full_shape.hidden_size % 256u) != 0 || (full_shape.moe_inter % 256u) != 0) {
        throw std::invalid_argument("XeFITQ MoE TP 3-proj slab: hidden_size and moe_inter must be multiples of 256");
    }
    XeFitqMoeTpProjPlan out;
    out.tp_rank = tp_rank;
    out.tp_size = tp_size;
    out.full_hidden = full_shape.hidden_size;
    out.full_inter = full_shape.moe_inter;
    if (tp_size == 1) {
        out.inter_begin = 0;
        out.local_inter = full_shape.moe_inter;
        out.local_shape = full_shape;
        out.sharded = false;
    } else {
        const uint32_t total_blocks = full_shape.moe_inter / 256u;
        if (total_blocks < static_cast<uint32_t>(tp_size)) {
            throw std::runtime_error("XeFITQ MoE TP 3-proj slab: fewer 256-aligned intermediate blocks than TP ranks");
        }
        const uint32_t base = total_blocks / static_cast<uint32_t>(tp_size);
        const uint32_t rem = total_blocks % static_cast<uint32_t>(tp_size);
        const uint32_t r = static_cast<uint32_t>(tp_rank);
        const uint32_t blk_begin = r * base + std::min(r, rem);
        const uint32_t blk_cnt = base + (r < rem ? 1u : 0u);
        out.inter_begin = blk_begin * 256u;
        out.local_inter = blk_cnt * 256u;
        out.local_shape = full_shape;
        out.local_shape.moe_inter = out.local_inter;
        out.sharded = true;
    }
    out.layout = validate_odirect_slab(out.local_shape, num_experts, file_base_offset, expert_stride_bytes,
                                       require_zero_pad);
    return out;
}

// Pack one expert's projection payloads into a 4 KiB-aligned slab slot.
// 3-proj: gate | up | down. 2-proj: w1 (gate slot) | w2 (down slot); up is empty.
inline void pack_xefitq_moe_expert_payload(
    const XeFitqMoeSlabLayout& lay,
    std::span<const uint8_t> gate_or_w1,
    std::span<const uint8_t> up_or_empty,
    std::span<const uint8_t> down_or_w2,
    std::span<uint8_t> dst) {
    if (dst.size() < lay.expert_stride_bytes) {
        throw std::invalid_argument("pack_xefitq_moe_expert_payload: destination shorter than expert stride");
    }
    const uint64_t gate_b = lay.up_off - lay.gate_off;
    const uint64_t up_b = lay.down_off - lay.up_off;
    const uint64_t down_b = lay.expert_raw_bytes - lay.down_off;
    if (gate_or_w1.size() != gate_b || down_or_w2.size() != down_b) {
        throw std::invalid_argument("pack_xefitq_moe_expert_payload: projection payload size mismatch");
    }
    if (up_b == 0) {
        if (!up_or_empty.empty()) {
            throw std::invalid_argument("pack_xefitq_moe_expert_payload: 2-proj slab rejects an up payload");
        }
    } else if (up_or_empty.size() != up_b) {
        throw std::invalid_argument("pack_xefitq_moe_expert_payload: up payload size mismatch");
    }
    std::fill(dst.begin(), dst.begin() + static_cast<std::ptrdiff_t>(lay.expert_stride_bytes), uint8_t{0});
    std::memcpy(dst.data() + lay.gate_off, gate_or_w1.data(), gate_or_w1.size());
    if (up_b != 0) std::memcpy(dst.data() + lay.up_off, up_or_empty.data(), up_or_empty.size());
    std::memcpy(dst.data() + lay.down_off, down_or_w2.data(), down_or_w2.size());
}

// Pack one expert's projection payloads into a 4 KiB-aligned slab slot (supports both uniform
// and variable-bucket per-projection KroQ v4 slabs).
inline void pack_xefitq_moe_expert_payload_at(
    const XeFitqMoeSlabLayout& lay,
    uint32_t expert_idx,
    std::span<const uint8_t> gate_or_w1,
    std::span<const uint8_t> up_or_empty,
    std::span<const uint8_t> down_or_w2,
    std::span<uint8_t> dst) {
    const uint64_t stride = lay.expert_slot_stride(expert_idx);
    if (stride == 0ULL || dst.size() < stride) {
        throw std::invalid_argument("pack_xefitq_moe_expert_payload_at: destination shorter than expert stride");
    }
    const uint64_t g_off = lay.expert_proj_rel_offset(expert_idx, XeFitqMoeProj::GateOrW1);
    const uint64_t g_b   = lay.expert_proj_bytes(expert_idx, XeFitqMoeProj::GateOrW1);
    const uint64_t d_off = lay.expert_proj_rel_offset(expert_idx, XeFitqMoeProj::DownOrW2);
    const uint64_t d_b   = lay.expert_proj_bytes(expert_idx, XeFitqMoeProj::DownOrW2);
    const bool has_up    = lay.variable_bucket_slab
        ? (lay.expert_proj_sizes.at(expert_idx).up_bytes != 0ULL)
        : (lay.up_off != lay.down_off);
    const uint64_t u_off = has_up ? lay.expert_proj_rel_offset(expert_idx, XeFitqMoeProj::Up) : d_off;
    const uint64_t u_b   = has_up ? lay.expert_proj_bytes(expert_idx, XeFitqMoeProj::Up) : 0ULL;
    if (gate_or_w1.size() != g_b || down_or_w2.size() != d_b) {
        throw std::invalid_argument("pack_xefitq_moe_expert_payload_at: projection payload size mismatch");
    }
    if (!has_up) {
        if (!up_or_empty.empty()) {
            throw std::invalid_argument("pack_xefitq_moe_expert_payload_at: 2-proj slab rejects an up payload");
        }
    } else if (up_or_empty.size() != u_b) {
        throw std::invalid_argument("pack_xefitq_moe_expert_payload_at: up payload size mismatch");
    }
    std::fill(dst.begin(), dst.begin() + static_cast<std::ptrdiff_t>(stride), uint8_t{0});
    std::memcpy(dst.data() + g_off, gate_or_w1.data(), gate_or_w1.size());
    if (u_b != 0ULL) std::memcpy(dst.data() + u_off, up_or_empty.data(), up_or_empty.size());
    std::memcpy(dst.data() + d_off, down_or_w2.data(), down_or_w2.size());
}

inline uint64_t xefitq_moe_proj_offset(const XeFitqMoeSlabLayout& lay, XeFitqMoeProj proj) {
    if ((lay.expert_stride_bytes % kMoeIoAlign) != 0 || lay.expert_stride_bytes < lay.expert_raw_bytes) {
        throw std::runtime_error("XeFITQ MoE slab: expert stride is not a 4 KiB-aligned payload span");
    }
    switch (proj) {
        case XeFitqMoeProj::GateOrW1: return lay.gate_off;
        case XeFitqMoeProj::Up:
            if (lay.up_off == lay.down_off) {
                throw std::invalid_argument("XeFITQ MoE slab: 2-proj layout has no up projection");
            }
            return lay.up_off;
        case XeFitqMoeProj::DownOrW2: return lay.down_off;
    }
    throw std::invalid_argument("XeFITQ MoE slab: unknown projection");
}

inline uint64_t xefitq_moe_proj_bytes(const XeFitqMoeSlabLayout& lay, XeFitqMoeProj proj) {
    const uint64_t off = xefitq_moe_proj_offset(lay, proj);
    if (proj == XeFitqMoeProj::GateOrW1) return lay.up_off - lay.gate_off;
    if (proj == XeFitqMoeProj::Up) return lay.down_off - lay.up_off;
    return lay.expert_raw_bytes - off;
}

inline const uint8_t* xefitq_moe_expert_slot_ptr(
    std::span<const uint8_t> slab, const XeFitqMoeSlabLayout& lay, uint32_t expert_idx) {
    if (expert_idx >= lay.num_experts) {
        throw std::out_of_range("XeFITQ MoE slab: expert_idx out of range");
    }
    const uint64_t off = lay.expert_slab_offset(expert_idx);
    const uint64_t stride = lay.expert_slot_stride(expert_idx);
    if (stride == 0ULL || off > slab.size() || stride > slab.size() - off) {
        throw std::runtime_error("XeFITQ MoE slab: packed slab shorter than expert stride span");
    }
    return slab.data() + static_cast<size_t>(off);
}

inline uint8_t* xefitq_moe_expert_slot_ptr(
    std::span<uint8_t> slab, const XeFitqMoeSlabLayout& lay, uint32_t expert_idx) {
    return const_cast<uint8_t*>(xefitq_moe_expert_slot_ptr(
        std::span<const uint8_t>(slab.data(), slab.size()), lay, expert_idx));
}

inline std::span<const uint8_t> xefitq_moe_proj_payload(
    std::span<const uint8_t> slab, const XeFitqMoeSlabLayout& lay, uint32_t expert_idx, XeFitqMoeProj proj) {
    const uint8_t* slot = xefitq_moe_expert_slot_ptr(slab, lay, expert_idx);
    const uint64_t off = lay.expert_proj_rel_offset(expert_idx, proj);
    const uint64_t n = lay.expert_proj_bytes(expert_idx, proj);
    if (n == 0) throw std::runtime_error("XeFITQ MoE slab: empty projection payload");
    return {slot + static_cast<size_t>(off), static_cast<size_t>(n)};
}

// CPU dequant of one packed-slab projection. Payload bytes must match the unpacked KRQ1 stream.
inline bool xefitq_moe_dequant_packed_proj_matvec_f32(
    std::span<const uint8_t> packed_payload, const XeFitqV4Header& hdr,
    std::span<const float> x_in, std::span<float> work_x,
    std::span<const uint8_t> suh_bits, std::span<const uint16_t> suh_f16,
    XeFitqV4HMode h_in, XeFitqV4HMode h_out,
    std::span<const uint16_t> svh_f16, std::span<const float> s_row_f32,
    size_t n_out, float g_scale, bool use_3600_i8, std::span<float> y_out) noexcept {
    if (packed_payload.size() != hdr.payload_bytes() || (packed_payload.size() % 2u) != 0u) return false;
    const auto* words = reinterpret_cast<const uint16_t*>(packed_payload.data());
    return xefitq_v4_decode_linear_matvec_f32(
        std::span<const uint16_t>(words, packed_payload.size() / 2u),
        hdr.n_pad, hdr.k_pad, static_cast<int>(hdr.state_bits), hdr.n16,
        x_in, work_x, suh_bits, suh_f16, h_in, h_out, svh_f16, s_row_f32,
        n_out, g_scale, use_3600_i8, y_out);
}

// Separate RAM metadata arena: decouples headers/svh/suh from the 4 KiB O_DIRECT weight slab.
struct XeFitqMoeExpertMeta {
    XeFitqV4Header gate_hdr, up_hdr, down_hdr;
    uint32_t suh_gu_off = 0, suh_down_off = 0;
    uint32_t svh_gate_off = 0, svh_up_off = 0, svh_down_off = 0;

    const XeFitqV4Header& proj_hdr(XeFitqMoeProj proj) const noexcept {
        if (proj == XeFitqMoeProj::GateOrW1) return gate_hdr;
        if (proj == XeFitqMoeProj::Up) return up_hdr;
        return down_hdr;
    }
    bool has_mixed_proj_n16() const noexcept {
        return gate_hdr.n16 != up_hdr.n16 || gate_hdr.n16 != down_hdr.n16;
    }
    bool any_proj_exact_fp16() const noexcept {
        return !gate_hdr.zeroslm_3600() || !up_hdr.zeroslm_3600() || !down_hdr.zeroslm_3600();
    }
};

class XeFitqMoeMetaArena {
public:
    void init(const XeFitqMoeExpertShape& shape, uint32_t num_experts) {
        if (num_experts == 0) throw std::invalid_argument("XeFitqMoeMetaArena: num_experts must be > 0");
        shape_ = shape;
        num_experts_ = num_experts;
        suh_gu_bytes_ = shape.bit1_suh ? (shape.hidden_size / 8u) : (shape.hidden_size * 2u);
        suh_down_bytes_ = shape.bit1_suh ? (shape.moe_inter / 8u) : (shape.moe_inter * 2u);
        svh_gu_bytes_ = shape.moe_inter * 2u;
        svh_down_bytes_ = shape.hidden_size * 2u;
        const bool two_proj = (shape.n_proj == 2u);
        const uint32_t per_suh = two_proj
            ? (suh_gu_bytes_ + suh_down_bytes_)
            : ((shape.share_gu_suh ? 1u : 2u) * suh_gu_bytes_ + suh_down_bytes_);
        const uint32_t per_svh = two_proj
            ? (svh_gu_bytes_ + svh_down_bytes_)
            : (2u * svh_gu_bytes_ + svh_down_bytes_);
        suh_blob_.assign(size_t(num_experts) * per_suh, 0);
        svh_blob_.assign(size_t(num_experts) * per_svh, 0);
        experts_.assign(num_experts, XeFitqMoeExpertMeta{});
        for (uint32_t e = 0; e < num_experts; ++e) {
            auto& m = experts_[e];
            m.suh_gu_off = e * per_suh;
            m.suh_down_off = m.suh_gu_off + (two_proj || shape.share_gu_suh ? suh_gu_bytes_ : 2u * suh_gu_bytes_);
            m.svh_gate_off = e * per_svh;
            m.svh_up_off = two_proj ? m.svh_gate_off : (m.svh_gate_off + svh_gu_bytes_);
            m.svh_down_off = two_proj ? (m.svh_gate_off + svh_gu_bytes_) : (m.svh_up_off + svh_gu_bytes_);
        }
    }

    void set_expert_meta(uint32_t e, const XeFitqV4Header& gate_h, const XeFitqV4Header& up_h,
                         const XeFitqV4Header& down_h, std::span<const uint8_t> suh_gu,
                         std::span<const uint8_t> suh_down, std::span<const uint16_t> svh_gate,
                         std::span<const uint16_t> svh_up, std::span<const uint16_t> svh_down) {
        if (e >= num_experts_) throw std::out_of_range("XeFitqMoeMetaArena: expert out of range");
        const bool two_proj = (shape_.n_proj == 2u);
        if (suh_gu.size() != suh_gu_bytes_ || suh_down.size() != suh_down_bytes_ ||
            svh_gate.size() * 2u != svh_gu_bytes_ ||
            (!two_proj && svh_up.size() * 2u != svh_gu_bytes_) ||
            svh_down.size() * 2u != svh_down_bytes_) {
            throw std::invalid_argument("XeFitqMoeMetaArena: metadata span size mismatch");
        }
        auto& m = experts_[e];
        m.gate_hdr = gate_h; m.up_hdr = up_h; m.down_hdr = down_h;
        std::memcpy(suh_blob_.data() + m.suh_gu_off, suh_gu.data(), suh_gu.size());
        std::memcpy(suh_blob_.data() + m.suh_down_off, suh_down.data(), suh_down.size());
        std::memcpy(svh_blob_.data() + m.svh_gate_off, svh_gate.data(), svh_gu_bytes_);
        if (!two_proj) std::memcpy(svh_blob_.data() + m.svh_up_off, svh_up.data(), svh_gu_bytes_);
        std::memcpy(svh_blob_.data() + m.svh_down_off, svh_down.data(), svh_down_bytes_);
    }

    const XeFitqMoeExpertMeta& expert(uint32_t e) const { return experts_.at(e); }
    std::span<const uint8_t> suh_gu_bytes(uint32_t e) const { return {suh_blob_.data() + experts_.at(e).suh_gu_off, suh_gu_bytes_}; }
    std::span<const uint8_t> suh_down_bytes(uint32_t e) const { return {suh_blob_.data() + experts_.at(e).suh_down_off, suh_down_bytes_}; }
    uint32_t num_experts() const noexcept { return num_experts_; }

private:
    XeFitqMoeExpertShape shape_{};
    uint32_t num_experts_ = 0, suh_gu_bytes_ = 0, suh_down_bytes_ = 0, svh_gu_bytes_ = 0, svh_down_bytes_ = 0;
    std::vector<uint8_t> suh_blob_, svh_blob_;
    std::vector<XeFitqMoeExpertMeta> experts_;
};

struct XeFitqPinnedChunkPlan {
    uint32_t first_slot = 0;
    uint32_t num_slots = 0;
    uint64_t bytes = 0;
};

inline std::vector<XeFitqPinnedChunkPlan> plan_xefitq_pinned_slab_chunks(
    uint32_t total_slots, uint64_t slot_stride_bytes,
    uint64_t max_chunk_bytes = kXeFitqMaxPinnedChunkBytes) {
    if (total_slots == 0 || slot_stride_bytes == 0) return {};
    if ((slot_stride_bytes % kMoeIoAlign) != 0) {
        throw std::invalid_argument("plan_xefitq_pinned_slab_chunks: slot_stride_bytes not 4 KiB aligned");
    }
    if (max_chunk_bytes == 0 || max_chunk_bytes > kXeFitqMaxPinnedChunkBytes || slot_stride_bytes > max_chunk_bytes) {
        throw std::invalid_argument("plan_xefitq_pinned_slab_chunks: invalid max_chunk_bytes");
    }
    const uint32_t per_chunk = static_cast<uint32_t>(std::min<uint64_t>(total_slots, max_chunk_bytes / slot_stride_bytes));
    std::vector<XeFitqPinnedChunkPlan> plan;
    for (uint32_t cur = 0; cur < total_slots;) {
        const uint32_t n = std::min<uint32_t>(per_chunk, total_slots - cur);
        plan.push_back(XeFitqPinnedChunkPlan{cur, n, uint64_t(n) * slot_stride_bytes});
        cur += n;
    }
    return plan;
}

// Pure-CPU tier-2 budget reservation + MoeHostTier coordinator (unit-tested without GPU).
class XeFitqMoeSlabBudgetGuard {
public:
    XeFitqMoeSlabBudgetGuard(HostPinBudget& budget, int n_keys, uint32_t requested_slots,
                             uint64_t slot_stride_bytes, uint64_t current_available = 0,
                             uint64_t max_chunk_bytes = kXeFitqMaxPinnedChunkBytes)
        : budget_(&budget), slot_stride_(slot_stride_bytes) {
        if (n_keys <= 0 || requested_slots == 0 || slot_stride_bytes == 0) {
            throw std::invalid_argument("XeFitqMoeSlabBudgetGuard: invalid geometry");
        }
        uint32_t granted = 0;
        for (const auto& c : plan_xefitq_pinned_slab_chunks(requested_slots, slot_stride_bytes, max_chunk_bytes)) {
            if (!budget_->try_acquire(c.bytes, current_available)) break;
            chunks_.push_back(c);
            pinned_bytes_ += c.bytes;
            granted += c.num_slots;
        }
        if (granted == 0) throw std::runtime_error("XeFitqMoeSlabBudgetGuard: HostPinBudget refused all chunks");
        tier_ = std::make_unique<MoeHostTier>(n_keys, static_cast<int>(granted));
    }
    XeFitqMoeSlabBudgetGuard(const XeFitqMoeSlabBudgetGuard&) = delete;
    XeFitqMoeSlabBudgetGuard& operator=(const XeFitqMoeSlabBudgetGuard&) = delete;
    XeFitqMoeSlabBudgetGuard(XeFitqMoeSlabBudgetGuard&& o) noexcept
        : budget_(o.budget_), slot_stride_(o.slot_stride_), pinned_bytes_(o.pinned_bytes_),
          chunks_(std::move(o.chunks_)), tier_(std::move(o.tier_)) {
        o.budget_ = nullptr; o.pinned_bytes_ = 0;
    }
    ~XeFitqMoeSlabBudgetGuard() { release(); }

    void release() noexcept {
        if (budget_ && pinned_bytes_ > 0) { budget_->release(pinned_bytes_); pinned_bytes_ = 0; }
        chunks_.clear();
        tier_.reset();
    }
    MoeHostTier& tier() { return *tier_; }
    const MoeHostTier& tier() const { return *tier_; }
    const std::vector<XeFitqPinnedChunkPlan>& chunks() const noexcept { return chunks_; }
    uint64_t pinned_bytes() const noexcept { return pinned_bytes_; }
    uint64_t slot_stride_bytes() const noexcept { return slot_stride_; }

private:
    HostPinBudget* budget_ = nullptr;
    uint64_t slot_stride_ = 0, pinned_bytes_ = 0;
    std::vector<XeFitqPinnedChunkPlan> chunks_;
    std::unique_ptr<MoeHostTier> tier_;
};

#ifndef XE_SAFETENSORS_CPU_ONLY
// RAII Level-Zero <= 2 GiB chunked pinned-host slab pool with partial-allocation rollback.
class XeFitqMoeHostSlabPool {
public:
    XeFitqMoeHostSlabPool() = default;
    XeFitqMoeHostSlabPool(const XeFitqMoeHostSlabPool&) = delete;
    XeFitqMoeHostSlabPool& operator=(const XeFitqMoeHostSlabPool&) = delete;
    XeFitqMoeHostSlabPool(XeFitqMoeHostSlabPool&& o) noexcept { move_from(std::move(o)); }
    XeFitqMoeHostSlabPool& operator=(XeFitqMoeHostSlabPool&& o) noexcept {
        if (this != &o) { reset(); move_from(std::move(o)); }
        return *this;
    }
    ~XeFitqMoeHostSlabPool() { reset(); }

    void allocate(L0Runtime& l0, int n_keys, uint32_t num_slots, uint64_t slot_stride_bytes) {
        reset();
        auto plan = plan_xefitq_pinned_slab_chunks(num_slots, slot_stride_bytes);
        l0_ = &l0;
        slot_stride_ = slot_stride_bytes;
        try {
            // L0Runtime::alloc_host / free_host enforce HostPinBudget::process() internally.
            for (const auto& c : plan) {
                void* p = l0_->alloc_host(c.bytes, kMoeIoAlign);
                chunks_.push_back(Chunk{p, c.first_slot, c.num_slots, c.bytes});
                pinned_bytes_ += c.bytes;
            }
            tier_ = std::make_unique<MoeHostTier>(n_keys, static_cast<int>(num_slots));
        } catch (...) {
            reset();
            throw;
        }
    }

    uint8_t* slot_ptr(uint32_t slot) const {
        for (const auto& c : chunks_) {
            if (slot >= c.first_slot && slot < c.first_slot + c.num_slots) {
                return static_cast<uint8_t*>(c.ptr) + uint64_t(slot - c.first_slot) * slot_stride_;
            }
        }
        throw std::out_of_range("XeFitqMoeHostSlabPool: slot out of range");
    }

    void reset() noexcept {
        tier_.reset();
        if (l0_) { for (auto& c : chunks_) if (c.ptr) l0_->free_host(c.ptr); }
        chunks_.clear();
        pinned_bytes_ = 0; slot_stride_ = 0; l0_ = nullptr;
    }
    MoeHostTier& tier() { return *tier_; }
    uint64_t pinned_bytes() const noexcept { return pinned_bytes_; }

private:
    struct Chunk { void* ptr = nullptr; uint32_t first_slot = 0, num_slots = 0; uint64_t bytes = 0; };
    void move_from(XeFitqMoeHostSlabPool&& o) noexcept {
        l0_ = o.l0_; o.l0_ = nullptr;
        slot_stride_ = o.slot_stride_; o.slot_stride_ = 0;
        pinned_bytes_ = o.pinned_bytes_; o.pinned_bytes_ = 0;
        chunks_ = std::move(o.chunks_); tier_ = std::move(o.tier_);
    }
    L0Runtime* l0_ = nullptr;
    uint64_t slot_stride_ = 0, pinned_bytes_ = 0;
    std::vector<Chunk> chunks_;
    std::unique_ptr<MoeHostTier> tier_;
};
#endif // XE_SAFETENSORS_CPU_ONLY

} // namespace xe2
