// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "env_num.hpp"
#include "safetensors.hpp"
#include "xefitq_v4_format.hpp"
#ifndef XE_SAFETENSORS_CPU_ONLY
#include "l0_runtime.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace xe2 {

enum class XeFitqV4ShardAxis : uint8_t {
    None = 0,
    RowN = 1, // Output-row shard (--tp 2 Q/K/V/Gate/Up; aligned to 128 if H_128_out else 16)
    ColK = 2, // Input-col shard (--tp 2 O/Down; aligned to 256 = 1 trellis tile)
};

struct XeFitqV4ShardSpec {
    XeFitqV4ShardAxis axis = XeFitqV4ShardAxis::None;
    int rank = 0;
    int world = 1;
    uint32_t align_override = 0; // Optional stricter alignment (must be a multiple of base axis align).
    uint32_t explicit_begin = 0; // Optional explicit row/col start (used when explicit_count > 0).
    uint32_t explicit_count = 0; // Optional explicit row/col length; overrides equal rank/world split.
};

struct XeFitqV4SlicePlan {
    uint32_t full_n_pad = 0;
    uint32_t full_k_pad = 0;
    uint32_t row_begin = 0;
    uint32_t row_count = 0;
    uint32_t col_begin = 0;
    uint32_t col_count = 0;
    uint32_t full_k_tiles = 0;
    uint32_t local_k_tiles = 0;
    uint32_t words_per_tile = 0;
    size_t local_payload_bytes = 0;
    bool sharded = false;
};

inline bool plan_xefitq_v4_shard_slice(const XeFitqV4Header& hdr, const XeFitqV4ShardSpec& shard,
                                       XeFitqV4SlicePlan& out, std::string* err = nullptr) {
    auto fail = [&](const char* msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    if (shard.world <= 0 || shard.rank < 0 || shard.rank >= shard.world) {
        return fail("XeFITQ shard rank/world out of range");
    }
    if ((hdr.n_pad % 16u) != 0u || (hdr.k_pad % 256u) != 0u) {
        return fail("XeFITQ header dims not aligned to tile boundaries (N%16, K%256)");
    }
    out = {};
    out.full_n_pad = hdr.n_pad;
    out.full_k_pad = hdr.k_pad;
    out.full_k_tiles = hdr.k_pad / static_cast<uint32_t>(kXeFitqV4TileLen);
    out.words_per_tile = hdr.words_per_tile;
    out.row_begin = 0;
    out.row_count = hdr.n_pad;
    out.col_begin = 0;
    out.col_count = hdr.k_pad;

    const bool has_explicit = (shard.explicit_count > 0u);
    auto finish = [&](bool sharded) {
        out.local_payload_bytes = static_cast<size_t>(out.row_count) * out.local_k_tiles * out.words_per_tile * 2u;
        out.sharded = sharded;
        return true;
    };
    if ((shard.world == 1 && !has_explicit) || shard.axis == XeFitqV4ShardAxis::None) {
        out.local_k_tiles = out.full_k_tiles;
        return finish(false);
    }
    const bool is_row = (shard.axis == XeFitqV4ShardAxis::RowN);
    const uint32_t base_align = is_row ? (hdr.use_h128_out() ? 128u : 16u) : 256u;
    const uint32_t align = (shard.align_override != 0u) ? shard.align_override : base_align;
    if (align < base_align || (align % base_align) != 0u) {
        return fail(is_row ? "XeFITQ RowN shard: align_override invalid for header tile alignment"
                           : "XeFITQ ColK shard: align_override invalid for 256-col tile alignment");
    }
    const uint32_t dim_pad = is_row ? hdr.n_pad : hdr.k_pad;
    uint32_t begin = 0u, count = dim_pad;
    if (has_explicit) {
        if ((shard.explicit_begin % align) != 0u || (shard.explicit_count % align) != 0u)
            return fail(is_row ? "XeFITQ RowN explicit slice not aligned to tile boundary"
                               : "XeFITQ ColK explicit slice not aligned to 256-col tile boundary");
        if (shard.explicit_begin > dim_pad || shard.explicit_count > dim_pad - shard.explicit_begin)
            return fail(is_row ? "XeFITQ RowN explicit slice out of bounds"
                               : "XeFITQ ColK explicit slice out of bounds");
        begin = shard.explicit_begin;
        count = shard.explicit_count;
    } else {
        if ((dim_pad % align) != 0u)
            return fail(is_row ? "XeFITQ RowN shard: n_pad not divisible by row tile alignment"
                               : "XeFITQ ColK shard: k_pad not divisible by col tile alignment");
        const uint32_t total_blocks = dim_pad / align;
        if (total_blocks < static_cast<uint32_t>(shard.world))
            return fail(is_row ? "XeFITQ RowN shard: fewer aligned row blocks than TP ranks"
                               : "XeFITQ ColK shard: fewer 256-col tiles than TP ranks");
        const uint32_t base = total_blocks / static_cast<uint32_t>(shard.world);
        const uint32_t rem = total_blocks % static_cast<uint32_t>(shard.world);
        const uint32_t r = static_cast<uint32_t>(shard.rank);
        begin = (r * base + std::min(r, rem)) * align;
        count = (base + (r < rem ? 1u : 0u)) * align;
    }
    if (is_row) {
        out.row_begin = begin; out.row_count = count; out.local_k_tiles = out.full_k_tiles;
    } else {
        out.col_begin = begin; out.col_count = count;
        out.local_k_tiles = out.col_count / static_cast<uint32_t>(kXeFitqV4TileLen);
    }
    return finish(!has_explicit || begin != 0u || count != dim_pad);
}

inline bool slice_xefitq_v4_payload_host(std::span<const uint16_t> full_payload, const XeFitqV4SlicePlan& plan,
                                         std::span<uint16_t> out_payload) noexcept {
    if ((plan.full_n_pad % 16u) != 0u || (plan.full_k_pad % 16u) != 0u ||
        (plan.row_begin % 16u) != 0u || (plan.row_count % 16u) != 0u ||
        (plan.col_begin % 16u) != 0u || (plan.col_count % 16u) != 0u) return false;
    const size_t full_tiles_k = plan.full_k_pad / 16u;
    const size_t full_tiles_n = plan.full_n_pad / 16u;
    const size_t local_tiles_k = plan.col_count / 16u;
    const size_t local_tiles_n = plan.row_count / 16u;
    const size_t full_words = full_tiles_k * full_tiles_n * plan.words_per_tile;
    const size_t local_words = local_tiles_k * local_tiles_n * plan.words_per_tile;
    if (full_payload.size() < full_words || out_payload.size() < local_words) return false;
    const size_t tk_begin = plan.col_begin / 16u;
    const size_t tn_begin = plan.row_begin / 16u;
    const size_t local_tk_words = local_tiles_n * plan.words_per_tile;
    for (size_t tk = 0; tk < local_tiles_k; ++tk) {
        const size_t src_off = ((tk_begin + tk) * full_tiles_n + tn_begin) * plan.words_per_tile;
        std::copy_n(full_payload.begin() + static_cast<ptrdiff_t>(src_off), local_tk_words,
                    out_payload.begin() + static_cast<ptrdiff_t>(tk * local_tk_words));
    }
    return true;
}

inline const TensorView* find_xefitq_tensor(const SafetensorsStore& st, const std::string& key) noexcept {
    const auto& m = st.tensors();
    const auto it = m.find(key);
    return (it == m.end()) ? nullptr : &it->second;
}

inline void read_xefitq_tensor_fast(const SafetensorsStore& st, const TensorView& tv, void* dst) {
    if (tv.nbytes == 0) return;
    static const bool evict = env_bool("XE_EVICT_WEIGHTS");
    if (!evict && !SafetensorsStore::is_virtual(tv) && tv.data != nullptr) {
        std::memcpy(dst, tv.data, tv.nbytes);
        return;
    }
    st.read_tensor(tv, dst);
}

struct XeFitqV4SuffixHint {
    int8_t hdr = -1;
    int8_t pay = -1;
    int8_t suh = -1;
};

inline std::string find_kroq_linear_header_key(const SafetensorsStore& st, const std::string& prefix) {
    static constexpr const char* kSuffixes[] = {
        ".kroq_v1.header", ".kroq.header", ".xefitq_v4p1.header", ".xefitq_v4.header", ".xefitq.header",
    };
    std::string key;
    key.reserve(prefix.size() + 24u);
    for (const char* suf : kSuffixes) {
        key.assign(prefix).append(suf);
        if (find_xefitq_tensor(st, key) != nullptr) return key;
    }
    return {};
}

inline uint16_t xefitq_v4_f32_to_bf16_rne(float f) noexcept {
    const uint32_t u = xefitq_detail::f32_as_u32(f);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
    }
    const uint32_t rb = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rb) >> 16);
}

inline std::vector<uint16_t> materialize_xefitq_suh_bf16_from_fp16(std::span<const uint16_t> suh_f16) {
    std::vector<uint16_t> out(suh_f16.size(), 0x3F80u);
    for (size_t i = 0; i < suh_f16.size(); ++i) {
        out[i] = xefitq_v4_f32_to_bf16_rne(xefitq_v4_fp16_to_f32(suh_f16[i]));
    }
    return out;
}

// Canonical bit-1 suh polarity: bit == 1 => -1.0f (0xBF80), bit == 0 => +1.0f (0x3F80).
inline std::vector<uint16_t> materialize_xefitq_suh_bf16_from_bit1(std::span<const uint8_t> suh_bit1,
                                                                   uint32_t k_count) {
    std::vector<uint16_t> out(k_count, 0x3F80u);
    for (uint32_t i = 0; i < k_count && (i >> 3) < suh_bit1.size(); ++i) {
        const uint8_t bit = static_cast<uint8_t>((suh_bit1[i >> 3] >> (i & 7u)) & 1u);
        out[i] = bit ? static_cast<uint16_t>(0xBF80u) : static_cast<uint16_t>(0x3F80u);
    }
    return out;
}

struct XeFitqV4ScaleFoldResult {
    bool folded_all = false;
    float residual_g_scale = 1.0f;
};

// Fold per-row s_row[r] and scalar g_scale into FP16 svh[r] with strict finite & FP16 range checks.
// Every KroQ GPU kernel multiplies by (float)Svh[r] after H_out, so folding here ensures M=1 decode,
// pair_gateup_silu, triple_qkv, verify_m2_16, strip_s8, gemm_f16_32x32, and direct_reg_m32_k4
// apply s_row and g_scale identically and exactly once.
inline XeFitqV4ScaleFoldResult fold_xefitq_v4_scales_into_svh(
    std::span<const uint16_t> svh_in, std::span<const float> s_row_local, float g_scale,
    std::span<uint16_t> svh_out, std::string* err = nullptr) noexcept {
    auto fail = [&](const char* msg) -> XeFitqV4ScaleFoldResult {
        if (err) *err = msg;
        const size_t n = std::min(svh_in.size(), svh_out.size());
        for (size_t i = 0; i < n; ++i) svh_out[i] = svh_in[i];
        return {false, g_scale};
    };
    if (svh_out.size() < svh_in.size()) return fail("KroQ svh fold: output buffer smaller than svh_in");
    if (!s_row_local.empty() && s_row_local.size() < svh_in.size()) {
        return fail("KroQ svh fold: s_row buffer smaller than svh_in");
    }
    if (!std::isfinite(g_scale)) return fail("KroQ svh fold: non-finite g_scale");
    constexpr float kFp16MaxFinite = 65504.0f;
    constexpr float kFp16MinNormal = 6.103515625e-5f; // 2^-14

    float max_abs_prod = 0.0f;
    bool had_nonzero_input = false;
    for (size_t r = 0; r < svh_in.size(); ++r) {
        const float sv = xefitq_v4_fp16_to_f32(svh_in[r]);
        const float sr = s_row_local.empty() ? 1.0f : s_row_local[r];
        if (!std::isfinite(sv) || !std::isfinite(sr)) {
            return fail("KroQ svh fold: non-finite svh or s_row entry");
        }
        const float prod = sv * sr * g_scale;
        if (!std::isfinite(prod) || std::fabs(prod) > kFp16MaxFinite) {
            return fail("KroQ svh fold: svh * s_row * g_scale exceeds FP16 finite range (65504)");
        }
        if (sv != 0.0f && sr != 0.0f && g_scale != 0.0f) had_nonzero_input = true;
        max_abs_prod = std::max(max_abs_prod, std::fabs(prod));
        svh_out[r] = xefitq_v4_f32_to_fp16_rne(prod);
    }
    if (had_nonzero_input && max_abs_prod < kFp16MinNormal) {
        return fail("KroQ svh fold: folded svh underflows FP16 normal range (< 2^-14)");
    }
    return {true, 1.0f};
}

// Metadata for one KroQ/XeFITQ v4.1 linear projection staged inside a non-owning MoE expert slab slot.
struct XeFitqV4SlabProjMeta {
    XeFitqV4Header hdr{};
    XeFitqV4SlicePlan slice{};
    size_t payload_bytes = 0;
    size_t suh_bytes = 0;
    size_t suh_bf16_bytes = 0;
    size_t svh_bytes = 0;
    float g_scale = 1.0f;
    float raw_g_scale = 1.0f;
    bool scales_folded_into_svh = false;
    XeFitqV4HMode h_in = XeFitqV4HMode::H128;
    XeFitqV4HMode h_out = XeFitqV4HMode::Identity;
};

struct XeFitqV4SlabExpertMeta {
    std::array<XeFitqV4SlabProjMeta, 3> proj{}; // 0=gate_proj, 1=up_proj, 2=down_proj
    bool populated = false;
};

struct XeFitqV4SlabProjHostPrep {
    XeFitqV4SlabProjMeta meta{};
    const TensorView* tv_payload = nullptr;
    const TensorView* tv_suh = nullptr;
    const TensorView* tv_svh = nullptr;
    std::vector<float> s_row;
};

// Parse and validate one cold MoE expert KroQ/XeFITQ v4.1 projection from a SafetensorsStore before
// reading its payload/suh/svh tensors into a slab staging slot (used by both pread/O_DIRECT and io_uring paths).
inline XeFitqV4SlabProjHostPrep prepare_xefitq_v4_slab_proj_meta(
    const SafetensorsStore& st, const std::string& prefix,
    uint32_t expect_n, uint32_t expect_k, uint64_t max_w_bytes, uint64_t max_aux_bytes,
    XeFitqV4HMode h_in_mode = XeFitqV4HMode::H128,
    const XeFitqV4ShardSpec& shard = {},
    XeFitqV4SuffixHint* hint = nullptr,
    std::string* key_scratch = nullptr) {
    static constexpr const char* kHdrSufs[5] = {
        ".kroq_v1.header", ".kroq.header", ".xefitq_v4p1.header", ".xefitq_v4.header", ".xefitq.header",
    };
    static constexpr const char* kPaySufs[4] = {".stream", ".packed", ".payload", ".trellis"};
    std::string local_key;
    std::string& key = key_scratch ? *key_scratch : local_key;
    auto probe = [&](const std::string& base, const char* const* sufs, int count, int8_t* h_slot, const TensorView** out_tv) -> int {
        if (h_slot && *h_slot >= 0 && *h_slot < count) {
            key.assign(base).append(sufs[*h_slot]);
            if (const TensorView* tv = find_xefitq_tensor(st, key)) { *out_tv = tv; return *h_slot; }
        }
        for (int i = 0; i < count; ++i) {
            if (h_slot && i == *h_slot) continue;
            key.assign(base).append(sufs[i]);
            if (const TensorView* tv = find_xefitq_tensor(st, key)) {
                if (h_slot) *h_slot = static_cast<int8_t>(i);
                *out_tv = tv;
                return i;
            }
        }
        *out_tv = nullptr;
        return -1;
    };

    const TensorView* tv_hdr = nullptr;
    const int hdr_idx = probe(prefix, kHdrSufs, 5, hint ? &hint->hdr : nullptr, &tv_hdr);
    if (hdr_idx < 0) throw std::runtime_error("KroQ slab: missing header tensor for '" + prefix + "'");
    const std::string hdr_key = key;
    const std::string stem = prefix + std::string(kHdrSufs[hdr_idx], std::strlen(kHdrSufs[hdr_idx]) - 7u);
    if (tv_hdr->nbytes != kXeFitqV4HeaderWords * sizeof(uint32_t)) {
        throw std::runtime_error("KroQ slab: header byte count != 48 for '" + hdr_key + "'");
    }
    std::array<uint32_t, kXeFitqV4HeaderWords> raw_hdr{};
    read_xefitq_tensor_fast(st, *tv_hdr, raw_hdr.data());

    XeFitqV4Header parsed{};
    std::string err;
    if (!parse_xefitq_v4_header(raw_hdr, parsed, &err)) {
        throw std::runtime_error("KroQ slab: invalid header '" + hdr_key + "': " + err);
    }
    XeFitqV4SlicePlan plan{};
    if (!plan_xefitq_v4_shard_slice(parsed, shard, plan, &err)) {
        throw std::runtime_error("KroQ slab: slice plan error for '" + prefix + "': " + err);
    }
    if (plan.row_count != expect_n || plan.col_count != expect_k ||
        parsed.n_out > parsed.n_pad || parsed.k_in > parsed.k_pad) {
        throw std::runtime_error("KroQ slab: header shape mismatch for '" + prefix + "'");
    }

    const TensorView* tv_payload = nullptr;
    if (probe(stem, kPaySufs, 4, hint ? &hint->pay : nullptr, &tv_payload) < 0) {
        throw std::runtime_error("KroQ slab: missing payload tensor for '" + prefix + "'");
    }
    if (tv_payload->nbytes != parsed.payload_bytes() || plan.local_payload_bytes > max_w_bytes) {
        throw std::runtime_error("KroQ slab: payload byte size mismatch/overflow for '" + key + "'");
    }

    key.assign(stem).append(".svh");
    const TensorView* tv_svh = find_xefitq_tensor(st, key);
    if (!tv_svh) throw std::runtime_error("KroQ slab: missing svh tensor '" + key + "'");
    if (tv_svh->nbytes != static_cast<size_t>(parsed.n_pad) * sizeof(uint16_t)) {
        throw std::runtime_error("KroQ slab: svh byte size mismatch for '" + key + "'");
    }

    const bool fp16_suh = parsed.suh_is_fp16();
    static constexpr const char* kSuhF16Sufs[2] = {".suh_f16", ".suh"};
    static constexpr const char* kSuhB1Sufs[2]  = {".suh_bit1", ".suh"};
    const TensorView* tv_suh = nullptr;
    if (probe(stem, fp16_suh ? kSuhF16Sufs : kSuhB1Sufs, 2, hint ? &hint->suh : nullptr, &tv_suh) < 0) {
        key.assign(stem).append(".suh");
        throw std::runtime_error("KroQ slab: missing suh tensor '" + key + "'");
    }
    const size_t expect_suh_bytes = fp16_suh
        ? (static_cast<size_t>(parsed.k_pad) * sizeof(uint16_t))
        : (static_cast<size_t>(parsed.k_pad) / 8u);
    const size_t local_suh_bytes = fp16_suh
        ? (static_cast<size_t>(plan.col_count) * sizeof(uint16_t))
        : (static_cast<size_t>(plan.col_count) / 8u);
    if (tv_suh->nbytes != expect_suh_bytes || local_suh_bytes > max_aux_bytes) {
        throw std::runtime_error("KroQ slab: suh byte size mismatch/overflow for '" + key + "'");
    }

    XeFitqV4SlabProjHostPrep prep{};
    prep.tv_payload = tv_payload;
    prep.tv_suh = tv_suh;
    prep.tv_svh = tv_svh;

    key.assign(stem).append(".s_row");
    if (const TensorView* tv_sr = find_xefitq_tensor(st, key)) {
        const size_t sr_n_out_bytes = static_cast<size_t>(parsed.n_out) * sizeof(float);
        const size_t sr_n_pad_bytes = static_cast<size_t>(parsed.n_pad) * sizeof(float);
        if (tv_sr->dtype != "F32" || (tv_sr->nbytes != sr_n_out_bytes && tv_sr->nbytes != sr_n_pad_bytes)) {
            throw std::runtime_error("KroQ slab: s_row dtype/size mismatch for '" + key + "'");
        }
        const size_t sr_elems = tv_sr->nbytes / sizeof(float);
        std::vector<float> full_sr(sr_elems);
        read_xefitq_tensor_fast(st, *tv_sr, full_sr.data());
        prep.s_row.assign(plan.row_count, 1.0f);
        for (uint32_t r = 0; r < plan.row_count; ++r) {
            const uint32_t gr = plan.row_begin + r;
            if (gr < sr_elems) prep.s_row[r] = full_sr[gr];
        }
    } else if (parsed.has_s_row()) {
        throw std::runtime_error("KroQ slab: FLAG_HAS_S_ROW set but missing '" + key + "'");
    }

    float raw_g_scale = 1.0f;
    key.assign(stem).append(".g_scale");
    if (const TensorView* tv_gs = find_xefitq_tensor(st, key)) {
        if (tv_gs->dtype != "F32" || tv_gs->nbytes != sizeof(float)) {
            throw std::runtime_error("KroQ slab: g_scale must be F32 (4 bytes) for '" + key + "'");
        }
        read_xefitq_tensor_fast(st, *tv_gs, &raw_g_scale);
    } else if (parsed.has_g_scale()) {
        throw std::runtime_error("KroQ slab: FLAG_HAS_G_SCALE set but missing '" + key + "'");
    }

    prep.meta.hdr = parsed;
    prep.meta.hdr.n_pad = plan.row_count;
    prep.meta.hdr.k_pad = plan.col_count;
    prep.meta.hdr.n_out = std::min(parsed.n_out, plan.row_count);
    prep.meta.hdr.k_in = std::min(parsed.k_in, plan.col_count);
    prep.meta.hdr.n_tiles = static_cast<uint32_t>(
        (static_cast<uint64_t>(plan.row_count) * plan.col_count) / kXeFitqV4TileLen);
    prep.meta.slice = plan;
    prep.meta.payload_bytes = plan.local_payload_bytes;
    prep.meta.suh_bytes = local_suh_bytes;
    prep.meta.suh_bf16_bytes = static_cast<size_t>(plan.col_count) * sizeof(uint16_t);
    prep.meta.svh_bytes = static_cast<size_t>(plan.row_count) * sizeof(uint16_t);
    prep.meta.raw_g_scale = raw_g_scale;
    prep.meta.g_scale = raw_g_scale;
    prep.meta.scales_folded_into_svh = false;
    prep.meta.h_in = h_in_mode;
    prep.meta.h_out = parsed.use_h128_out() ? XeFitqV4HMode::H128 : XeFitqV4HMode::Identity;
    return prep;
}

// Finalize one staged host slab projection after raw suh/svh I/O completes (zero steady-state heap allocs).
inline void finalize_xefitq_v4_slab_proj_host(
    XeFitqV4SlabProjMeta& meta, std::span<const float> s_row,
    const uint8_t* raw_suh_bytes, uint16_t* dst_suh_bf16, uint16_t* io_svh_f16,
    bool preserve_fp16_suh = false) {
    if (!raw_suh_bytes || !dst_suh_bf16 || !io_svh_f16) {
        throw std::invalid_argument("KroQ slab finalize: null host staging pointer");
    }
    if (meta.hdr.k_pad == 0u || meta.hdr.n_pad == 0u) {
        throw std::invalid_argument("KroQ slab finalize: uninitialized header dimensions");
    }
    const uint32_t k_pad = meta.hdr.k_pad;
    if (meta.hdr.suh_is_fp16() && preserve_fp16_suh) {
        std::memcpy(dst_suh_bf16, raw_suh_bytes, static_cast<size_t>(k_pad) * sizeof(uint16_t));
    } else if (meta.hdr.suh_is_fp16()) {
        for (uint32_t i = 0; i < k_pad; ++i) {
            uint16_t h16 = 0u;
            std::memcpy(&h16, raw_suh_bytes + static_cast<size_t>(i) * 2u, 2u);
            dst_suh_bf16[i] = xefitq_v4_f32_to_bf16_rne(xefitq_v4_fp16_to_f32(h16));
        }
    } else {
        for (uint32_t i = 0; i < k_pad; ++i) {
            const uint8_t bit = static_cast<uint8_t>((raw_suh_bytes[i >> 3] >> (i & 7u)) & 1u);
            dst_suh_bf16[i] = bit ? static_cast<uint16_t>(0xBF80u) : static_cast<uint16_t>(0x3F80u);
        }
    }
    meta.suh_bf16_bytes = static_cast<size_t>(k_pad) * sizeof(uint16_t);

    thread_local std::vector<uint16_t> svh_backup;
    svh_backup.resize(meta.hdr.n_pad);
    std::memcpy(svh_backup.data(), io_svh_f16, static_cast<size_t>(meta.hdr.n_pad) * sizeof(uint16_t));
    std::string fold_err;
    const XeFitqV4ScaleFoldResult fold = fold_xefitq_v4_scales_into_svh(
        svh_backup, s_row, meta.raw_g_scale, std::span<uint16_t>(io_svh_f16, meta.hdr.n_pad), &fold_err);
    if (!fold.folded_all) {
        throw std::runtime_error("KroQ slab finalize: scale folding failed: " + fold_err);
    }
    meta.g_scale = fold.residual_g_scale; // 1.0f
    meta.scales_folded_into_svh = true;
}

// Bind a non-owning slab view (works identically on XeFitqV4Linear and CPU test view structs).
template <typename LinearView>
inline void bind_xefitq_v4_slab_view_fields(
    LinearView& dst, uint8_t* slot_base,
    uint64_t off_w, uint64_t off_aux, uint64_t off_suh_bf16, uint64_t off_svh,
    const XeFitqV4SlabProjMeta& meta) {
    if (!slot_base) throw std::invalid_argument("KroQ slab bind: null slot_base");
    if (meta.hdr.k_pad == 0u || meta.hdr.n_pad == 0u || !meta.scales_folded_into_svh) {
        throw std::invalid_argument("KroQ slab bind: unfinalized KroQ projection metadata");
    }
    dst.hdr = meta.hdr;
    dst.slice = meta.slice;
    dst.d_payload = slot_base + off_w;
    dst.payload_bytes = meta.payload_bytes;
    if (meta.hdr.suh_is_fp16()) {
        dst.d_suh_f16 = slot_base + off_aux;
        dst.suh_f16_bytes = meta.suh_bytes;
        dst.d_suh_bit1 = nullptr;
        dst.suh_bit1_bytes = 0;
    } else {
        dst.d_suh_bit1 = slot_base + off_aux;
        dst.suh_bit1_bytes = meta.suh_bytes;
        dst.d_suh_f16 = nullptr;
        dst.suh_f16_bytes = 0;
    }
    dst.d_suh_bf16 = slot_base + off_suh_bf16;
    dst.suh_bf16_bytes = meta.suh_bf16_bytes;
    dst.d_svh_f16 = slot_base + off_svh;
    dst.svh_f16_bytes = meta.svh_bytes;
    dst.d_s_row = nullptr;
    dst.s_row_bytes = 0;
    dst.d_warped_lut_s8 = nullptr;
    dst.warped_lut_bytes = 0;
    dst.g_scale = meta.g_scale;
    dst.raw_g_scale = meta.raw_g_scale;
    dst.scales_folded_into_svh = meta.scales_folded_into_svh;
    dst.h_in = meta.h_in;
    dst.h_out = meta.h_out;
}

#ifndef XE_SAFETENSORS_CPU_ONLY

// Move-only RAII GPU weight container for one XeFITQ v4.0/v4.1 / KroQ v1.0 linear projection.
// Partial-allocation safety: any exception during load() releases all already-allocated device buffers.
struct XeFitqV4Linear {
    L0Runtime* l0 = nullptr;
    XeFitqV4Header hdr{};
    XeFitqV4SlicePlan slice{};
    void* d_payload = nullptr;
    size_t payload_bytes = 0;
    void* d_suh_bit1 = nullptr;
    size_t suh_bit1_bytes = 0;
    void* d_suh_f16 = nullptr;
    size_t suh_f16_bytes = 0;
    void* d_suh_bf16 = nullptr; // Materialized BF16 suh [k_pad] for prefill actq/rot_f16 (from fp16 or bit1)
    size_t suh_bf16_bytes = 0;
    void* d_svh_f16 = nullptr;  // Contains svh * s_row * g_scale folded at load time
    size_t svh_f16_bytes = 0;
    void* d_s_row = nullptr;
    size_t s_row_bytes = 0;
    void* d_warped_lut_s8 = nullptr; // nullptr (0 B) when FLAG_ZEROSLM_3600 is set
    size_t warped_lut_bytes = 0;
    float g_scale = 1.0f;            // Effective runtime g_scale (1.0f once folded into d_svh_f16)
    float raw_g_scale = 1.0f;        // Original checkpoint g_scale (preserved for diagnostics/LoRA)
    bool scales_folded_into_svh = false;
    XeFitqV4HMode h_in = XeFitqV4HMode::H128;
    XeFitqV4HMode h_out = XeFitqV4HMode::Identity;

    XeFitqV4Linear() = default;
    ~XeFitqV4Linear() noexcept { release(); }
    XeFitqV4Linear(const XeFitqV4Linear&) = delete;
    XeFitqV4Linear& operator=(const XeFitqV4Linear&) = delete;

    XeFitqV4Linear(XeFitqV4Linear&& o) noexcept { move_from(std::move(o)); }
    XeFitqV4Linear& operator=(XeFitqV4Linear&& o) noexcept {
        if (this != &o) {
            release();
            move_from(std::move(o));
        }
        return *this;
    }

    bool valid() const noexcept { return d_payload != nullptr && d_svh_f16 != nullptr; }
    size_t total_vram_bytes() const noexcept {
        return payload_bytes + suh_bit1_bytes + suh_f16_bytes + suh_bf16_bytes +
               svh_f16_bytes + s_row_bytes + warped_lut_bytes;
    }

    void release() noexcept {
        if (!l0) return;
        auto free_buf = [&](void*& p, size_t& sz) noexcept {
            if (p != nullptr) {
                try { l0->free_device(p, sz); } catch (...) {}
                p = nullptr;
                sz = 0;
            }
        };
        free_buf(d_payload, payload_bytes);
        free_buf(d_suh_bit1, suh_bit1_bytes);
        free_buf(d_suh_f16, suh_f16_bytes);
        free_buf(d_suh_bf16, suh_bf16_bytes);
        free_buf(d_svh_f16, svh_f16_bytes);
        free_buf(d_s_row, s_row_bytes);
        free_buf(d_warped_lut_s8, warped_lut_bytes);
        l0 = nullptr;
    }

    static std::string find_header_key(const SafetensorsStore& st, const std::string& prefix) {
        return find_kroq_linear_header_key(st, prefix);
    }

    static bool has_layer(const SafetensorsStore& st, const std::string& prefix) {
        return !find_kroq_linear_header_key(st, prefix).empty();
    }

    void load(L0Runtime& rt, const SafetensorsStore& st, SafetensorsStore::H2DStream* stream,
              const std::string& prefix, const XeFitqV4ShardSpec& shard = {},
              XeFitqV4HMode h_in_mode = XeFitqV4HMode::H128) {
        const std::string hdr_key = find_kroq_linear_header_key(st, prefix);
        if (hdr_key.empty()) {
            throw std::runtime_error("KroQLinear::load: missing header tensor for '" + prefix + "'");
        }
        const std::string stem = hdr_key.substr(0, hdr_key.size() - std::strlen(".header"));
        const TensorView* tv_hdr = find_xefitq_tensor(st, hdr_key);
        if (!tv_hdr || tv_hdr->nbytes != kXeFitqV4HeaderWords * sizeof(uint32_t)) {
            throw std::runtime_error("KroQLinear::load: header byte count != 48 for '" + hdr_key + "'");
        }
        std::array<uint32_t, kXeFitqV4HeaderWords> raw_hdr{};
        read_xefitq_tensor_fast(st, *tv_hdr, raw_hdr.data());

        XeFitqV4Header parsed{};
        std::string err;
        if (!parse_xefitq_v4_header(raw_hdr, parsed, &err)) {
            throw std::runtime_error("KroQLinear::load: invalid header '" + hdr_key + "': " + err);
        }
        XeFitqV4SlicePlan plan{};
        if (!plan_xefitq_v4_shard_slice(parsed, shard, plan, &err)) {
            throw std::runtime_error("KroQLinear::load: shard slice error for '" + prefix + "': " + err);
        }

        std::string key;
        const TensorView* tv_payload = nullptr;
        for (const char* psuf : {".stream", ".packed", ".payload", ".trellis"}) {
            key.assign(stem).append(psuf);
            if ((tv_payload = find_xefitq_tensor(st, key)) != nullptr) break;
        }
        if (!tv_payload) throw std::runtime_error("KroQLinear::load: missing payload tensor for '" + prefix + "'");
        if (tv_payload->nbytes != parsed.payload_bytes()) {
            throw std::runtime_error("KroQLinear::load: payload size mismatch for '" + key + "'");
        }

        key.assign(stem).append(".svh");
        const TensorView* tv_svh = find_xefitq_tensor(st, key);
        if (!tv_svh) throw std::runtime_error("KroQLinear::load: missing svh tensor '" + key + "'");
        if (tv_svh->nbytes != static_cast<size_t>(parsed.n_pad) * sizeof(uint16_t)) {
            throw std::runtime_error("KroQLinear::load: svh byte size mismatch for '" + key + "'");
        }

        const bool fp16_suh = parsed.suh_is_fp16();
        key.assign(stem).append(fp16_suh ? ".suh_f16" : ".suh_bit1");
        const TensorView* tv_suh = find_xefitq_tensor(st, key);
        if (!tv_suh) {
            key.assign(stem).append(".suh");
            tv_suh = find_xefitq_tensor(st, key);
        }
        if (!tv_suh) throw std::runtime_error("KroQLinear::load: missing suh tensor '" + key + "'");
        const size_t expect_suh_bytes = fp16_suh
            ? (static_cast<size_t>(parsed.k_pad) * sizeof(uint16_t))
            : (static_cast<size_t>(parsed.k_pad) / 8u);
        if (tv_suh->nbytes != expect_suh_bytes) {
            throw std::runtime_error("KroQLinear::load: suh byte size mismatch for '" + key + "'");
        }

        std::vector<float> local_sr;
        key.assign(stem).append(".s_row");
        if (const TensorView* tv_sr = find_xefitq_tensor(st, key)) {
            const size_t sr_n_out_b = static_cast<size_t>(parsed.n_out) * sizeof(float);
            const size_t sr_n_pad_b = static_cast<size_t>(parsed.n_pad) * sizeof(float);
            if (tv_sr->dtype != "F32" || (tv_sr->nbytes != sr_n_out_b && tv_sr->nbytes != sr_n_pad_b)) {
                throw std::runtime_error("KroQLinear::load: s_row dtype/size mismatch for '" + key + "'");
            }
            const size_t sr_elems = tv_sr->nbytes / sizeof(float);
            std::vector<float> full_sr(sr_elems);
            read_xefitq_tensor_fast(st, *tv_sr, full_sr.data());
            local_sr.assign(plan.row_count, 1.0f);
            for (uint32_t r = 0; r < plan.row_count; ++r) {
                const uint32_t gr = plan.row_begin + r;
                if (gr < sr_elems) local_sr[r] = full_sr[gr];
            }
        } else if (parsed.has_s_row()) {
            throw std::runtime_error("KroQLinear::load: FLAG_HAS_S_ROW set but missing '" + key + "'");
        }

        float raw_g_scale = 1.0f;
        key.assign(stem).append(".g_scale");
        if (const TensorView* tv_gs = find_xefitq_tensor(st, key)) {
            if (tv_gs->dtype != "F32" || tv_gs->nbytes != sizeof(float)) {
                throw std::runtime_error("KroQLinear::load: g_scale must be F32 (4 bytes) for '" + key + "'");
            }
            read_xefitq_tensor_fast(st, *tv_gs, &raw_g_scale);
        } else if (parsed.has_g_scale()) {
            throw std::runtime_error("KroQLinear::load: FLAG_HAS_G_SCALE set but missing '" + key + "'");
        }

        XeFitqV4Linear tmp;
        tmp.l0 = &rt;
        tmp.hdr = parsed;
        tmp.hdr.n_pad = plan.row_count;
        tmp.hdr.k_pad = plan.col_count;
        tmp.hdr.n_out = std::min(parsed.n_out, plan.row_count);
        tmp.hdr.k_in = std::min(parsed.k_in, plan.col_count);
        tmp.hdr.n_tiles = static_cast<uint32_t>((static_cast<uint64_t>(plan.row_count) * plan.col_count) / kXeFitqV4TileLen);
        tmp.slice = plan;
        tmp.raw_g_scale = raw_g_scale;
        tmp.h_in = h_in_mode;
        tmp.h_out = parsed.use_h128_out() ? XeFitqV4HMode::H128 : XeFitqV4HMode::Identity;

        try {
            std::vector<uint16_t> local_w, folded_svh, local_suh_f16, local_suh_bf16;
            std::vector<uint8_t> local_suh_b1, lut;
            L0Runtime::DmaUnwindGuard dma_guard(rt);

            // 1. Upload payload (streaming H2D when unsharded, batched with aux sync when sharded).
            tmp.payload_bytes = plan.local_payload_bytes;
            tmp.d_payload = rt.alloc_device(tmp.payload_bytes, 64);
            if (!plan.sharded) {
                if (stream != nullptr) stream->upload(st, *tv_payload, tmp.d_payload);
                else st.h2d_from_tensor(rt, *tv_payload, tmp.d_payload);
            } else {
                std::vector<uint16_t> full_w(tv_payload->nbytes / 2u);
                read_xefitq_tensor_fast(st, *tv_payload, full_w.data());
                local_w.resize(tmp.payload_bytes / 2u);
                if (!slice_xefitq_v4_payload_host(full_w, plan, local_w)) {
                    throw std::runtime_error("KroQLinear::load: payload tile slice failed");
                }
                rt.h2d(tmp.d_payload, local_w.data(), tmp.payload_bytes); // h2d-batch-synced
            }
            { // 2. Fold s_row and g_scale into local_svh and queue H2D.
                std::vector<uint16_t> full_svh(parsed.n_pad);
                read_xefitq_tensor_fast(st, *tv_svh, full_svh.data());
                std::span<const uint16_t> local_svh(full_svh.data() + plan.row_begin, plan.row_count);
                folded_svh.resize(local_svh.size());
                std::string fold_err;
                const XeFitqV4ScaleFoldResult fold = fold_xefitq_v4_scales_into_svh(
                    local_svh, local_sr, raw_g_scale, folded_svh, &fold_err);
                if (!fold.folded_all) {
                    throw std::runtime_error("KroQLinear::load: scale folding failed for '" + prefix + "': " + fold_err);
                }
                tmp.g_scale = fold.residual_g_scale; // 1.0f
                tmp.scales_folded_into_svh = true;
                tmp.svh_f16_bytes = folded_svh.size() * sizeof(uint16_t);
                tmp.d_svh_f16 = rt.alloc_device(tmp.svh_f16_bytes, 64);
                rt.h2d(tmp.d_svh_f16, folded_svh.data(), tmp.svh_f16_bytes); // h2d-batch-synced
            }
            if (fp16_suh) { // 3. Queue suh AND materialized d_suh_bf16 H2D.
                std::vector<uint16_t> full_suh(parsed.k_pad);
                read_xefitq_tensor_fast(st, *tv_suh, full_suh.data());
                local_suh_f16.assign(full_suh.begin() + plan.col_begin,
                                     full_suh.begin() + plan.col_begin + plan.col_count);
                tmp.suh_f16_bytes = local_suh_f16.size() * sizeof(uint16_t);
                tmp.d_suh_f16 = rt.alloc_device(tmp.suh_f16_bytes, 64);
                rt.h2d(tmp.d_suh_f16, local_suh_f16.data(), tmp.suh_f16_bytes); // h2d-batch-synced
                local_suh_bf16 = materialize_xefitq_suh_bf16_from_fp16(local_suh_f16);
            } else {
                std::vector<uint8_t> full_suh(parsed.k_pad / 8u);
                read_xefitq_tensor_fast(st, *tv_suh, full_suh.data());
                const size_t b0 = plan.col_begin / 8u, bc = plan.col_count / 8u;
                local_suh_b1.assign(full_suh.begin() + static_cast<ptrdiff_t>(b0),
                                    full_suh.begin() + static_cast<ptrdiff_t>(b0 + bc));
                tmp.suh_bit1_bytes = local_suh_b1.size();
                tmp.d_suh_bit1 = rt.alloc_device(tmp.suh_bit1_bytes, 64);
                rt.h2d(tmp.d_suh_bit1, local_suh_b1.data(), tmp.suh_bit1_bytes); // h2d-batch-synced
                local_suh_bf16 = materialize_xefitq_suh_bf16_from_bit1(local_suh_b1, plan.col_count);
            }
            tmp.suh_bf16_bytes = local_suh_bf16.size() * sizeof(uint16_t);
            tmp.d_suh_bf16 = rt.alloc_device(tmp.suh_bf16_bytes, 64);
            rt.h2d(tmp.d_suh_bf16, local_suh_bf16.data(), tmp.suh_bf16_bytes); // h2d-batch-synced
            key.assign(stem).append(".warped_lut_s8"); // 4. Optional legacy 256 B LUT.
            if (!parsed.zeroslm_3600()) {
                if (const TensorView* tv_lut = find_xefitq_tensor(st, key)) {
                    if (tv_lut->nbytes != 256u) {
                        throw std::runtime_error("KroQLinear::load: warped_lut_s8 must be 256 B for '" + key + "'");
                    }
                    lut.resize(256u);
                    read_xefitq_tensor_fast(st, *tv_lut, lut.data());
                    tmp.warped_lut_bytes = 256u;
                    tmp.d_warped_lut_s8 = rt.alloc_device(256u, 64);
                    rt.h2d(tmp.d_warped_lut_s8, lut.data(), 256u); // h2d-batch-synced
                }
            }
            rt.sync();
        } catch (...) {
            tmp.release();
            throw;
        }

        *this = std::move(tmp);
    }

private:
    void move_from(XeFitqV4Linear&& o) noexcept {
        l0 = std::exchange(o.l0, nullptr);
        hdr = o.hdr;
        slice = o.slice;
        d_payload = std::exchange(o.d_payload, nullptr);
        payload_bytes = std::exchange(o.payload_bytes, 0);
        d_suh_bit1 = std::exchange(o.d_suh_bit1, nullptr);
        suh_bit1_bytes = std::exchange(o.suh_bit1_bytes, 0);
        d_suh_f16 = std::exchange(o.d_suh_f16, nullptr);
        suh_f16_bytes = std::exchange(o.suh_f16_bytes, 0);
        d_suh_bf16 = std::exchange(o.d_suh_bf16, nullptr);
        suh_bf16_bytes = std::exchange(o.suh_bf16_bytes, 0);
        d_svh_f16 = std::exchange(o.d_svh_f16, nullptr);
        svh_f16_bytes = std::exchange(o.svh_f16_bytes, 0);
        d_s_row = std::exchange(o.d_s_row, nullptr);
        s_row_bytes = std::exchange(o.s_row_bytes, 0);
        d_warped_lut_s8 = std::exchange(o.d_warped_lut_s8, nullptr);
        warped_lut_bytes = std::exchange(o.warped_lut_bytes, 0);
        g_scale = o.g_scale;
        raw_g_scale = o.raw_g_scale;
        scales_folded_into_svh = o.scales_folded_into_svh;
        h_in = o.h_in;
        h_out = o.h_out;
    }
};

inline void bind_xefitq_v4_slab_view(
    XeFitqV4Linear& dst, uint8_t* slot_base,
    uint64_t off_w, uint64_t off_aux, uint64_t off_suh_bf16, uint64_t off_svh,
    const XeFitqV4SlabProjMeta& meta) {
    if (dst.l0 != nullptr) {
        throw std::logic_error("bind_xefitq_v4_slab_view: cannot rebind an owning XeFitqV4Linear");
    }
    bind_xefitq_v4_slab_view_fields(dst, slot_base, off_w, off_aux, off_suh_bf16, off_svh, meta);
}

// Bind a non-owning MoE projection whose payload and finalized suh/svh live in separate buffers.
inline void bind_xefitq_v4_moe_proj_ptrs(
    XeFitqV4Linear& dst, void* d_payload, void* d_suh_bf16, void* d_svh_f16,
    const XeFitqV4SlabProjMeta& meta, bool preserve_fp16_suh = false) {
    if (dst.l0 != nullptr) {
        throw std::logic_error("bind_xefitq_v4_moe_proj_ptrs: cannot rebind an owning XeFitqV4Linear");
    }
    if (!d_payload || !d_svh_f16 || !meta.scales_folded_into_svh) {
        throw std::invalid_argument("KroQ MoE bind: unfinalized projection or null payload/svh");
    }
    dst.hdr = meta.hdr;
    dst.slice = meta.slice;
    dst.d_payload = d_payload;
    dst.payload_bytes = meta.payload_bytes;
    dst.d_suh_bit1 = nullptr;
    dst.suh_bit1_bytes = 0;
    if (meta.hdr.suh_is_fp16() && preserve_fp16_suh) {
        dst.d_suh_f16 = d_suh_bf16;
        dst.suh_f16_bytes = meta.suh_bf16_bytes;
        dst.d_suh_bf16 = nullptr;
        dst.suh_bf16_bytes = 0;
    } else {
        dst.d_suh_f16 = nullptr;
        dst.suh_f16_bytes = 0;
        dst.d_suh_bf16 = d_suh_bf16;
        dst.suh_bf16_bytes = meta.suh_bf16_bytes;
    }
    dst.d_svh_f16 = d_svh_f16;
    dst.svh_f16_bytes = meta.svh_bytes;
    dst.d_s_row = nullptr;
    dst.s_row_bytes = 0;
    dst.d_warped_lut_s8 = nullptr;
    dst.warped_lut_bytes = 0;
    dst.g_scale = meta.g_scale;
    dst.raw_g_scale = meta.raw_g_scale;
    dst.scales_folded_into_svh = true;
    dst.h_in = meta.h_in;
    dst.h_out = meta.h_out;
}

struct XeFitqV4LayerParts {
    XeFitqV4Linear q_proj;
    XeFitqV4Linear k_proj;
    XeFitqV4Linear v_proj;
    XeFitqV4Linear o_proj;
    XeFitqV4Linear attn_gate_proj;
    XeFitqV4Linear mlp_gate_proj;
    XeFitqV4Linear mlp_up_proj;
    XeFitqV4Linear mlp_down_proj;

    size_t total_vram_bytes() const noexcept {
        return q_proj.total_vram_bytes() + k_proj.total_vram_bytes() + v_proj.total_vram_bytes() +
               o_proj.total_vram_bytes() + attn_gate_proj.total_vram_bytes() +
               mlp_gate_proj.total_vram_bytes() + mlp_up_proj.total_vram_bytes() + mlp_down_proj.total_vram_bytes();
    }
};

struct XeFitqV4ModelInfo {
    XeFitqDetectResult detect{};
    int num_layers = 0;
    int layer_start = 0;
    int layer_end = 0;
    int tp_rank = 0;
    int tp_world = 1;
    int pp_rank = 0;
    int pp_world = 1;
    size_t total_vram_bytes = 0;
};

struct XeFitqV4EngineState {
    XeFitqV4ModelInfo info{};
    XeFitqV4EnvFlags env{};
    std::vector<XeFitqV4LayerParts> layers;
};

#endif // XE_SAFETENSORS_CPU_ONLY

} // namespace xe2
