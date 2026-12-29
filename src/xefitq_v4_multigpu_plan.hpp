// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Pure-CPU multi-GPU planner for KroQ (KRQ1 / KRZ1 + legacy XEV4 / XEZ4):
//   1. Exact per-layer VRAM byte estimator (linear + MoE + Zipf lm_head + KV + scratch)
//      feeding qwen4_pp_split.hpp::pp_auto_plan() for heterogeneous/homogeneous --pp auto.
//   2. Exact --tp N / --ep N sharding and 256-alignment validator (N in {1, 2, 4}) across 12 families.
//   3. Micro-batched 1F PP concurrency schedule planner eliminating pipeline bubbles (C = 2..32).

#include "qwen4_pp_pipe.hpp"
#include "qwen4_pp_split.hpp"
#include "tp_collective.hpp"
#include "xefitq_v4_format.hpp"
#include "xefitq_v4_loader.hpp"
#include "xefitq_v4_moe_slab.hpp"
#include "xefitq_v4_zipf_lmhead.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

enum class KroqFamily : uint8_t {
    Qwen4Moe = 0, Qwen3Hybrid, MuseGlimmer, NemoChonk, DeepSeekV41, Glm5Next,
    Gemma4, Llama, Lfm3, Inkling2, NemotronH, Hy41,
};

struct KroqFamilyInfo {
    KroqFamily family;
    const char* name;
    const char* layer_prefix;
    bool supports_pp, supports_tp, supports_ep, tp4_core, moe_2proj;
};

inline constexpr KroqFamilyInfo kroq_family_info(KroqFamily f) noexcept {
    switch (f) {
        case KroqFamily::Qwen4Moe:    return {f, "qwen4_moe",    "model.language_model.layers.", true,  true,  true,  true,  false};
        case KroqFamily::Qwen3Hybrid: return {f, "qwen3_hybrid", "model.layers.",                false, true,  false, false, false};
        case KroqFamily::MuseGlimmer: return {f, "muse_glimmer", "model.layers.",                true,  true,  false, false, false};
        case KroqFamily::NemoChonk:   return {f, "nemochonk",    "layers.",                      true,  true,  true,  false, true};
        case KroqFamily::DeepSeekV41: return {f, "deepseek_v41", "model.layers.",                true,  false, true,  false, false};
        case KroqFamily::Glm5Next:    return {f, "glm5_next",    "model.layers.",                true,  false, true,  false, false};
        case KroqFamily::Gemma4:      return {f, "gemma4",       "model.language_model.layers.", false, false, false, false, false};
        case KroqFamily::Llama:       return {f, "llama",        "model.layers.",                false, false, false, false, false};
        case KroqFamily::Lfm3:        return {f, "lfm3",         "model.layers.",                false, false, false, false, false};
        case KroqFamily::Inkling2:    return {f, "inkling2",     "model.layers.",                false, false, false, false, false};
        case KroqFamily::NemotronH:   return {f, "nemotron_h",   "backbone.layers.",             false, false, false, false, false};
        case KroqFamily::Hy41:        return {f, "hy41",         "model.layers.",                false, false, false, false, false};
    }
    return {f, "unknown", "model.layers.", false, false, false, false, false};
}

inline constexpr uint64_t kroq_align_up_u64(uint64_t x, uint64_t a) noexcept { return a ? (((x + a - 1ULL) / a) * a) : x; }
inline constexpr uint32_t kroq_align_up_u32(uint32_t x, uint32_t a) noexcept { return a ? (((x + a - 1u) / a) * a) : x; }

struct KroqLinearBytes {
    uint64_t payload_bytes = 0, svh_bytes = 0, suh_bf16_bytes = 0;
    uint64_t total_bytes() const noexcept { return payload_bytes + svh_bytes + suh_bf16_bytes; }
};

// Device-resident bytes for one KRQ1/XEV4 linear projection (.header/.s_row/.g_scale fold on host;
// both bit-1 and FP16 suh materialize to BF16 [k_pad] on device).
inline KroqLinearBytes kroq_linear_vram_bytes(uint32_t n_out, uint32_t k_in, uint32_t bpw_n16,
                                              bool use_h128_out = false) {
    if (n_out == 0u || k_in == 0u || !xefitq_v4_valid_n16_v41(bpw_n16))
        throw std::invalid_argument("kroq_linear_vram_bytes: invalid dims or bpw_n16");
    const uint32_t n_pad = kroq_align_up_u32(n_out, use_h128_out ? 128u : 16u);
    const uint32_t k_pad = kroq_align_up_u32(k_in, 256u);
    const uint64_t tiles = (uint64_t(n_pad) * uint64_t(k_pad)) / static_cast<uint64_t>(kXeFitqV4TileLen);
    return {pp_census_align64(tiles * uint64_t(bpw_n16) * 2ULL),
            pp_census_align64(uint64_t(n_pad) * 2ULL),
            pp_census_align64(uint64_t(k_pad) * 2ULL)};
}

// Device-resident bytes for a KRZ1/XEZ4 Zipf-MCKP tied embed_tokens / lm_head.
inline uint64_t kroq_zipf_lmhead_vram_bytes(uint32_t vocab_size, uint32_t hidden_size, uint32_t num_tiers,
                                            uint32_t avg_bpw_n16, bool nibble_row_tier = true,
                                            bool has_row_offset = false, bool suh_fp16 = false,
                                            uint32_t block_size = kKrz1DefaultBlockSize) {
    if (vocab_size == 0u || hidden_size == 0u || num_tiers == 0u || num_tiers > 64u ||
        !xefitq_v4_valid_n16_v41(avg_bpw_n16) || block_size < 16u)
        throw std::invalid_argument("kroq_zipf_lmhead_vram_bytes: invalid Zipf geometry");
    const uint32_t k_pad = kroq_align_up_u32(hidden_size, 256u);
    const uint64_t tiles = (uint64_t(vocab_size) * uint64_t(k_pad)) / static_cast<uint64_t>(kXeFitqV4TileLen);
    const uint64_t row_scale = pp_census_align64(uint64_t(vocab_size) * 2ULL);
    const uint64_t n_blocks = (uint64_t(vocab_size) + block_size - 1ULL) / block_size;
    return pp_census_align64(tiles * uint64_t(avg_bpw_n16) * 2ULL)
         + row_scale + (has_row_offset ? row_scale : 0ULL)
         + pp_census_align64(suh_fp16 ? (uint64_t(k_pad) * 2ULL) : (uint64_t(k_pad) / 8ULL))
         + pp_census_align64(nibble_row_tier ? ((uint64_t(vocab_size) + 1ULL) / 2ULL) : uint64_t(vocab_size))
         + pp_census_align64(n_blocks * num_tiers * 4ULL)
         + pp_census_align64(uint64_t(vocab_size) * 4ULL); // inv_perm
}

struct KroqModelGeometry {
    KroqFamily family = KroqFamily::Qwen4Moe;
    uint32_t num_layers = 0, hidden_size = 0, inter_size = 0, moe_inter = 0;
    uint32_t num_experts = 0, moe_n_proj = 3;
    uint32_t n_q_heads = 0, n_kv_heads = 0, head_dim = 0, vocab_size = 0;
    uint32_t linear_bpw_n16 = 64, moe_bpw_n16 = 48, zipf_bpw_n16 = 56;
    bool use_zipf_lmhead = true, tied_embed_lmhead = true, use_h128_out = false, odirect_4k_slab = true;
    uint32_t kv_bytes_per_elem = 2; // 2=BF16/FP16, 1=INT8/k8v4
    uint64_t scratch_per_stage_bytes = 256ULL << 20;
};

struct KroqLayerBytes {
    uint64_t linear_bytes = 0, moe_bytes = 0, kv_bytes = 0;
    uint64_t total_bytes() const noexcept { return linear_bytes + moe_bytes + kv_bytes; }
};

inline KroqLayerBytes estimate_kroq_layer_bytes(const KroqModelGeometry& g, uint32_t kv_seq_len = 8192u,
                                                uint32_t max_batch = 1u) {
    KroqLayerBytes out;
    const uint32_t q_dim = g.n_q_heads * g.head_dim;
    const uint32_t kv_dim = g.n_kv_heads * g.head_dim;
    out.linear_bytes += kroq_linear_vram_bytes(q_dim, g.hidden_size, g.linear_bpw_n16, g.use_h128_out).total_bytes();
    out.linear_bytes += kroq_linear_vram_bytes(kv_dim, g.hidden_size, g.linear_bpw_n16, false).total_bytes() * 2ULL;
    out.linear_bytes += kroq_linear_vram_bytes(g.hidden_size, q_dim, g.linear_bpw_n16, g.use_h128_out).total_bytes();
    if (g.inter_size > 0u) {
        out.linear_bytes += 2ULL * kroq_linear_vram_bytes(g.inter_size, g.hidden_size, g.linear_bpw_n16, g.use_h128_out).total_bytes();
        out.linear_bytes += kroq_linear_vram_bytes(g.hidden_size, g.inter_size, g.linear_bpw_n16, g.use_h128_out).total_bytes();
    }
    if (g.num_experts > 0u && g.moe_inter > 0u) {
        const XeFitqMoeExpertShape sh{g.hidden_size, g.moe_inter, g.moe_bpw_n16, true, true, g.moe_n_proj};
        const uint64_t raw_pay = sh.raw_payload_bytes();
        const uint64_t stride = g.odirect_4k_slab ? kroq_align_up_u64(raw_pay, kMoeIoAlign) : pp_census_align64(raw_pay);
        const bool p2 = (g.moe_n_proj == 2u);
        const uint64_t suh_bf16 = (uint64_t(g.hidden_size) * (p2 ? 2ULL : 4ULL)) + uint64_t(g.moe_inter) * 2ULL;
        const uint64_t svh_f16 = (uint64_t(g.moe_inter) * (p2 ? 2ULL : 4ULL)) + uint64_t(g.hidden_size) * 2ULL;
        out.moe_bytes = uint64_t(g.num_experts) * (stride + pp_census_align64(suh_bf16) + pp_census_align64(svh_f16));
        out.linear_bytes += pp_census_align64(uint64_t(g.num_experts) * uint64_t(g.hidden_size) * 2ULL);
    }
    out.kv_bytes = 2ULL * uint64_t(max_batch) * uint64_t(kv_seq_len) * uint64_t(kv_dim) * uint64_t(g.kv_bytes_per_elem);
    return out;
}

inline uint64_t kroq_lmhead_bytes(const KroqModelGeometry& g) {
    return g.use_zipf_lmhead
        ? kroq_zipf_lmhead_vram_bytes(g.vocab_size, g.hidden_size, 8u, g.zipf_bpw_n16)
        : kroq_linear_vram_bytes(g.vocab_size, g.hidden_size, g.zipf_bpw_n16, false).total_bytes();
}

inline PPCensus build_kroq_pp_census(const KroqModelGeometry& g, uint32_t kv_seq_len = 8192u, uint32_t max_batch = 1u) {
    if (g.num_layers == 0u) throw std::invalid_argument("build_kroq_pp_census: num_layers must be > 0");
    const KroqLayerBytes lb = estimate_kroq_layer_bytes(g, kv_seq_len, max_batch);
    const uint64_t lmh = kroq_lmhead_bytes(g);
    PPCensus c;
    c.layer_bytes.assign(g.num_layers, lb.total_bytes());
    c.expert_bytes.assign(g.num_layers, lb.moe_bytes);
    c.front_extra = g.scratch_per_stage_bytes + (g.tied_embed_lmhead ? 0ULL : lmh);
    c.back_extra = lmh + g.scratch_per_stage_bytes;
    return c;
}

inline PPCensus kroq_pp_census_from_store(const SafetensorsStore& store, bool* out_is_kroq = nullptr) {
    std::vector<PPCensusTensor> infos;
    infos.reserve(store.num_tensors());
    bool is_kroq = false;
    for (const auto& kv : store.tensors()) {
        if (!is_kroq && (pp_census_is_kroq_header(kv.first) || pp_census_is_kroq_zipf_header(kv.first))) {
            is_kroq = true;
        }
        std::vector<uint64_t> shape;
        shape.reserve(kv.second.shape.size());
        for (int64_t d : kv.second.shape) shape.push_back(static_cast<uint64_t>(d));
        infos.push_back({kv.first, kv.second.nbytes, std::move(shape)});
    }
    if (out_is_kroq) *out_is_kroq = is_kroq;
    if (!is_kroq) return {};
    return pp_census_from_tensor_infos(infos, /*is_exl3=*/false, /*exl3_dense_i8=*/false, /*bf16_lm_head=*/false);
}

inline PPCensus kroq_pp_census_dir(const std::string& model_dir, bool* out_is_kroq = nullptr) {
    if (out_is_kroq) *out_is_kroq = false;
    SafetensorsStore store;
    store.open_dir(model_dir);
    return kroq_pp_census_from_store(store, out_is_kroq);
}

struct KroqPPAutoResult {
    PPPlan plan{};
    std::vector<uint64_t> stage_linear_bytes, stage_moe_bytes, stage_kv_bytes, stage_zipf_bytes, stage_scratch_bytes;
    std::vector<double> stage_fill_ratio;
    double max_fill_ratio = 0.0;
};

inline KroqPPAutoResult plan_kroq_pp_auto(const KroqModelGeometry& g, std::vector<PPDevice> pool,
                                          PPCacheMode mode = PPCacheMode::Auto,
                                          uint32_t kv_seq_len = 8192u, uint32_t max_batch = 1u) {
    const KroqLayerBytes lb = estimate_kroq_layer_bytes(g, kv_seq_len, max_batch);
    const uint64_t lmh = kroq_lmhead_bytes(g);
    KroqPPAutoResult res;
    res.plan = pp_auto_plan(build_kroq_pp_census(g, kv_seq_len, max_batch), std::move(pool), mode);
    const int n = res.plan.pp();
    res.stage_linear_bytes.assign(static_cast<size_t>(n), 0ULL);
    res.stage_moe_bytes.assign(static_cast<size_t>(n), 0ULL);
    res.stage_kv_bytes.assign(static_cast<size_t>(n), 0ULL);
    res.stage_zipf_bytes.assign(static_cast<size_t>(n), 0ULL);
    res.stage_scratch_bytes.assign(static_cast<size_t>(n), 0ULL);
    res.stage_fill_ratio.assign(static_cast<size_t>(n), 0.0);
    for (int s = 0; s < n; ++s) {
        const size_t i = static_cast<size_t>(s);
        const uint64_t nl = static_cast<uint64_t>(res.plan.bounds[i + 1] - res.plan.bounds[i]);
        res.stage_linear_bytes[i] = nl * lb.linear_bytes;
        res.stage_moe_bytes[i] = res.plan.moe_cache ? 0ULL : (nl * lb.moe_bytes);
        res.stage_kv_bytes[i] = nl * lb.kv_bytes;
        res.stage_zipf_bytes[i] = ((s == 0 && !g.tied_embed_lmhead) ? lmh : 0ULL) + ((s == n - 1) ? lmh : 0ULL);
        res.stage_scratch_bytes[i] = (s == 0 ? g.scratch_per_stage_bytes : 0ULL) + (s == n - 1 ? g.scratch_per_stage_bytes : 0ULL);
        const uint64_t u = res.plan.stage_usable[i];
        res.stage_fill_ratio[i] = u ? (static_cast<double>(res.plan.stage_bytes[i]) / static_cast<double>(u)) : 0.0;
        res.max_fill_ratio = std::max(res.max_fill_ratio, res.stage_fill_ratio[i]);
    }
    return res;
}

inline constexpr KroqModelGeometry kroq_geom_qwen4_35b(uint32_t lin_n16 = 64u, uint32_t moe_n16 = 56u) noexcept {
    return {KroqFamily::Qwen4Moe, 40u, 2048u, 512u, 512u, 256u, 3u, 16u, 4u, 256u, 248320u, lin_n16, moe_n16, 56u, true, false, false, true, 1u, 256ULL << 20};
}
inline constexpr KroqModelGeometry kroq_geom_muse_30b(uint32_t lin_n16 = 64u) noexcept {
    return {KroqFamily::MuseGlimmer, 64u, 6144u, 16384u, 0u, 0u, 3u, 48u, 8u, 128u, 128256u, lin_n16, 48u, 56u, true, true, true, false, 1u, 384ULL << 20};
}
inline constexpr KroqModelGeometry kroq_geom_nemochonk_95b(uint32_t lin_n16 = 64u, uint32_t moe_n16 = 48u) noexcept {
    return {KroqFamily::NemoChonk, 48u, 4096u, 1024u, 4096u, 128u, 2u, 32u, 4u, 128u, 131072u, lin_n16, moe_n16, 56u, true, false, false, true, 1u, 512ULL << 20};
}
inline constexpr KroqModelGeometry kroq_geom_lfm3_1p7b(uint32_t lin_n16 = 64u) noexcept {
    return {KroqFamily::Lfm3, 24u, 2048u, 8192u, 0u, 0u, 3u, 32u, 8u, 64u, 65536u, lin_n16, 48u, 56u, true, true, false, false, 2u, 128ULL << 20};
}

struct KroqShardReport {
    bool valid = true;
    std::vector<std::string> errors;
    uint32_t local_q_heads = 0, local_kv_heads = 0, local_experts = 0;
    uint64_t local_moe_stride_bytes = 0;
    bool odirect_zero_pad = false;
    TpCollectiveLayout collective{};
};

inline KroqShardReport validate_kroq_multigpu_shard(const KroqModelGeometry& g, int tp_size, int ep_size,
                                                    int pp_size = 1, bool require_odirect_zero_pad = false,
                                                    int max_batch = 1) {
    KroqShardReport r;
    auto err = [&](const std::string& msg) { r.valid = false; r.errors.push_back(msg); };
    if (!tp_size_supported(tp_size)) err("tp_size must be 1, 2, or 4");
    if (ep_size != 1 && ep_size != 2 && ep_size != 4) err("ep_size must be 1, 2, or 4");
    if (pp_size < 1) err("pp_size must be >= 1");
    if (tp_size > 1 && ep_size > 1) err("cannot combine tp_size > 1 and ep_size > 1");
    if (pp_size > 1 && (tp_size > 1 || ep_size > 1)) err("cannot combine pp_size > 1 with tp_size > 1 or ep_size > 1");
    if (!r.valid) return r;

    if ((g.hidden_size % 256u) != 0u) err("hidden_size must be a multiple of 256 for KroQ H_128/tile");
    if (!xefitq_v4_valid_n16_v41(g.linear_bpw_n16)) err("linear_bpw_n16 out of range [24, 96]");
    const uint32_t q_dim = g.n_q_heads * g.head_dim;
    const uint32_t kv_dim = g.n_kv_heads * g.head_dim;
    const uint32_t h_pad = kroq_align_up_u32(g.hidden_size, 256u);
    auto make_hdr = [&](uint32_t n, uint32_t k, uint32_t np, uint32_t kp, bool h128) {
        XeFitqV4Header h{};
        h.magic = kKroqMagicKrq1; h.wire_ver_raw = kKroqWireVer1; h.wire_ver_u32 = kXeFitqV4WireVer41;
        h.n_out = n; h.k_in = k; h.n_pad = np; h.k_pad = kp; h.state_bits = 16u;
        h.n16 = g.linear_bpw_n16; h.ka = h.n16 >> 4; h.frac = h.n16 & 15u; h.words_per_tile = h.n16;
        h.flags = h128 ? kXeFitqV4FlagUseH128Out : 0u;
        h.n_tiles = static_cast<uint32_t>((uint64_t(np) * kp) / kXeFitqV4TileLen);
        return h;
    };

    if (tp_size > 1) {
        if ((g.n_q_heads % static_cast<uint32_t>(tp_size)) != 0u) err("n_q_heads not divisible by tp_size");
        if ((g.n_kv_heads % static_cast<uint32_t>(tp_size)) != 0u) err("n_kv_heads not divisible by tp_size");
        const XeFitqV4Header hq = make_hdr(q_dim, g.hidden_size, kroq_align_up_u32(q_dim, g.use_h128_out ? 128u : 16u), h_pad, g.use_h128_out);
        const XeFitqV4Header hk = make_hdr(kv_dim, g.hidden_size, kroq_align_up_u32(kv_dim, 16u), h_pad, false);
        const XeFitqV4Header ho = make_hdr(g.hidden_size, q_dim, h_pad, kroq_align_up_u32(q_dim, 256u), g.use_h128_out);
        std::string se;
        XeFitqV4SlicePlan pl{};
        for (int rk = 0; rk < tp_size; ++rk) {
            if (!plan_xefitq_v4_shard_slice(hq, {XeFitqV4ShardAxis::RowN, rk, tp_size, 0u}, pl, &se)) err("q_proj: " + se);
            if (!plan_xefitq_v4_shard_slice(hk, {XeFitqV4ShardAxis::RowN, rk, tp_size, 0u}, pl, &se)) err("kv_proj: " + se);
            if (!plan_xefitq_v4_shard_slice(ho, {XeFitqV4ShardAxis::ColK, rk, tp_size, 0u}, pl, &se)) err("o_proj: " + se);
            if (g.inter_size > 0u && g.num_experts == 0u) {
                const XeFitqV4Header hg = make_hdr(g.inter_size, g.hidden_size, kroq_align_up_u32(g.inter_size, g.use_h128_out ? 128u : 16u), h_pad, g.use_h128_out);
                const XeFitqV4Header hd = make_hdr(g.hidden_size, g.inter_size, h_pad, kroq_align_up_u32(g.inter_size, 256u), g.use_h128_out);
                if (!plan_xefitq_v4_shard_slice(hg, {XeFitqV4ShardAxis::RowN, rk, tp_size, 0u}, pl, &se)) err("gate/up: " + se);
                if (!plan_xefitq_v4_shard_slice(hd, {XeFitqV4ShardAxis::ColK, rk, tp_size, 0u}, pl, &se)) err("down_proj: " + se);
            }
        }
        try { r.collective = tp_collective_layout(tp_size, int64_t(max_batch) * g.hidden_size, max_batch, g.hidden_size); }
        catch (const std::exception& e) { err(e.what()); }
        r.local_q_heads = g.n_q_heads / static_cast<uint32_t>(tp_size);
        r.local_kv_heads = g.n_kv_heads / static_cast<uint32_t>(tp_size);
    } else {
        r.local_q_heads = g.n_q_heads;
        r.local_kv_heads = g.n_kv_heads;
    }

    if (g.num_experts > 0u) {
        const XeFitqMoeExpertShape sh{g.hidden_size, g.moe_inter, g.moe_bpw_n16, true, true, g.moe_n_proj};
        if (ep_size > 1) {
            for (int rk = 0; rk < ep_size; ++rk) {
                try {
                    const auto ep = plan_xefitq_moe_ep(sh, g.num_experts, rk, ep_size, 0u, 0u, require_odirect_zero_pad);
                    if (rk == 0) { r.local_experts = ep.local_experts; r.local_moe_stride_bytes = ep.layout.expert_stride_bytes; r.odirect_zero_pad = ep.layout.zero_pad_odirect; }
                } catch (const std::exception& e) { err("EP rank " + std::to_string(rk) + ": " + e.what()); }
            }
        } else if (tp_size > 1) {
            for (int rk = 0; rk < tp_size; ++rk) {
                try {
                    const auto tp = plan_xefitq_moe_tp_3proj(sh, g.num_experts, rk, tp_size, 0u, 0u, require_odirect_zero_pad);
                    if (rk == 0) { r.local_experts = g.num_experts; r.local_moe_stride_bytes = tp.layout.expert_stride_bytes; r.odirect_zero_pad = tp.layout.zero_pad_odirect; }
                } catch (const std::exception& e) { err("MoE TP rank " + std::to_string(rk) + ": " + e.what()); }
            }
        } else {
            r.local_experts = g.num_experts;
        }
    } else if (ep_size > 1) {
        err("ep_size > 1 requires a MoE model (num_experts > 0)");
    }
    return r;
}

struct PPMicroBatchSlot { int microbatch_id = 0; std::vector<int> slot_ids; };
struct PPMicroBatchStep { int wave = 0, stage = 0, microbatch_id = 0, slot_count = 0; };

struct PPMicroBatchSchedule {
    int n_stages = 1, active_slots = 0, max_microbatch = 1, microbatch_size = 1, num_microbatches = 0, total_waves = 0;
    double util_no_microbatch = 0.0, util_with_microbatch = 0.0, bubble_fraction = 0.0;
    double speedup_vs_no_microbatch = 0.0, ideal_slot_util = 0.0, avg_slot_latency_waves = 0.0;
    double estimated_makespan_ms = 0.0, estimated_throughput_slots_per_s = 0.0;
    std::vector<PPMicroBatchSlot> microbatches;
    std::vector<PPMicroBatchStep> steps;
};

// 1F micro-batch pipeline scheduler. When C >= S, splits into K = max(ceil(C / max_microbatch), S)
// micro-batches (so K == C and util == C / (C + S - 1) at max_microbatch == 1, vs 1 / S without).
inline PPMicroBatchSchedule plan_pp_microbatches(int n_stages, int active_slots, int max_microbatch,
                                                 double stage_ms = 1.0, double hop_ms = 0.0) {
    if (n_stages < 1 || active_slots < 0 || max_microbatch < 1 || stage_ms < 0.0 || hop_ms < 0.0)
        throw std::invalid_argument("plan_pp_microbatches: invalid schedule arguments");
    PPMicroBatchSchedule s;
    s.n_stages = n_stages; s.active_slots = active_slots; s.max_microbatch = max_microbatch;
    if (active_slots == 0) return s;

    const int min_k_cap = (active_slots + max_microbatch - 1) / max_microbatch;
    const int k = (n_stages == 1) ? min_k_cap : std::min(active_slots, std::max(min_k_cap, std::min(active_slots, n_stages)));
    s.num_microbatches = k;
    s.microbatch_size = (active_slots + k - 1) / k;
    s.total_waves = k + n_stages - 1;
    s.util_no_microbatch = 1.0 / static_cast<double>(n_stages);
    s.util_with_microbatch = static_cast<double>(k) / static_cast<double>(s.total_waves);
    s.bubble_fraction = static_cast<double>(n_stages - 1) / static_cast<double>(s.total_waves);
    s.speedup_vs_no_microbatch = s.util_with_microbatch / s.util_no_microbatch;
    s.ideal_slot_util = static_cast<double>(active_slots) / static_cast<double>(active_slots + n_stages - 1);

    const int base = active_slots / k, rem = active_slots % k;
    int next_slot = 0;
    double sum_finish = 0.0;
    s.microbatches.reserve(static_cast<size_t>(k));
    for (int mb = 0; mb < k; ++mb) {
        const int sz = base + (mb < rem ? 1 : 0);
        PPMicroBatchSlot e{mb, {}};
        e.slot_ids.reserve(static_cast<size_t>(sz));
        for (int j = 0; j < sz; ++j) e.slot_ids.push_back(next_slot++);
        sum_finish += static_cast<double>(sz) * static_cast<double>(mb + n_stages);
        s.microbatches.push_back(std::move(e));
    }
    s.avg_slot_latency_waves = sum_finish / static_cast<double>(active_slots);
    s.steps.reserve(static_cast<size_t>(k) * static_cast<size_t>(n_stages));
    for (int w = 0; w < s.total_waves; ++w) {
        for (int st = 0; st < n_stages; ++st) {
            const int mb = w - st;
            if (mb >= 0 && mb < k)
                s.steps.push_back({w, st, mb, static_cast<int>(s.microbatches[static_cast<size_t>(mb)].slot_ids.size())});
        }
    }
    s.estimated_makespan_ms = static_cast<double>(s.total_waves) * (stage_ms + (n_stages > 1 ? hop_ms : 0.0));
    s.estimated_throughput_slots_per_s = (s.estimated_makespan_ms > 0.0)
        ? (static_cast<double>(active_slots) * 1000.0 / s.estimated_makespan_ms) : 0.0;
    return s;
}

inline bool verify_pp_microbatch_schedule(const PPMicroBatchSchedule& s) {
    if (s.active_slots == 0) return s.microbatches.empty() && s.steps.empty();
    std::vector<int> seen(static_cast<size_t>(s.active_slots), 0);
    for (const auto& mb : s.microbatches) {
        if (mb.slot_ids.empty() || static_cast<int>(mb.slot_ids.size()) > s.max_microbatch) return false;
        for (int id : mb.slot_ids)
            if (id < 0 || id >= s.active_slots || ++seen[static_cast<size_t>(id)] != 1) return false;
    }
    for (int c : seen) if (c != 1) return false;
    std::vector<int> stage_mb_wave(static_cast<size_t>(s.num_microbatches) * static_cast<size_t>(s.n_stages), -1);
    std::vector<int> wave_stage_occ(static_cast<size_t>(s.total_waves) * static_cast<size_t>(s.n_stages), 0);
    for (const auto& st : s.steps) {
        if (st.wave < 0 || st.wave >= s.total_waves || st.stage < 0 || st.stage >= s.n_stages ||
            st.microbatch_id < 0 || st.microbatch_id >= s.num_microbatches) return false;
        const size_t ws = static_cast<size_t>(st.wave) * static_cast<size_t>(s.n_stages) + static_cast<size_t>(st.stage);
        const size_t ms = static_cast<size_t>(st.microbatch_id) * static_cast<size_t>(s.n_stages) + static_cast<size_t>(st.stage);
        if (++wave_stage_occ[ws] != 1 || stage_mb_wave[ms] != -1) return false;
        stage_mb_wave[ms] = st.wave;
    }
    for (int mb = 0; mb < s.num_microbatches; ++mb) {
        for (int st = 0; st < s.n_stages; ++st) {
            const int w = stage_mb_wave[static_cast<size_t>(mb) * static_cast<size_t>(s.n_stages) + static_cast<size_t>(st)];
            if (w < 0) return false;
            if (st > 0 && w != stage_mb_wave[static_cast<size_t>(mb) * static_cast<size_t>(s.n_stages) + static_cast<size_t>(st - 1)] + 1)
                return false;
        }
    }
    return true;
}

// Dispatches `active_slots` across `pp_size` pipeline stages using `plan_pp_microbatches()` and
// executes every wave through `q4_pp_run_wave_schedule()` when `pp_size >= 2 && K >= 2`.
// For `active_slots == 0` returns true immediately; for `pp_size == 1` or `K == 1` runs serially
// through the same callbacks with matching Q4PPPipeTask metadata.
template <class BeforeWave, class RunMicrobatch>
inline bool q4_pp_run_microbatch_slots(
    int pp_size, int active_slots, int max_microbatch,
    BeforeWave&& before_wave, RunMicrobatch&& run_mb,
    PPMicroBatchSchedule* out_schedule = nullptr) {
    const PPMicroBatchSchedule sch = plan_pp_microbatches(pp_size, active_slots, max_microbatch);
    if (active_slots == 0) {
        if (out_schedule) *out_schedule = sch;
        return true;
    }
    if (!verify_pp_microbatch_schedule(sch)) {
        throw std::runtime_error("Fail-closed: q4_pp_run_microbatch_slots produced invalid schedule");
    }
    if (pp_size >= 2 && sch.num_microbatches >= 2) {
        const bool ok = q4_pp_run_wave_schedule(
            pp_size, sch.num_microbatches,
            std::forward<BeforeWave>(before_wave),
            [&](const Q4PPPipeTask& t) {
                run_mb(t, sch.microbatches[static_cast<size_t>(t.chunk)]);
            });
        if (out_schedule) *out_schedule = sch;
        return ok;
    }
    for (int w = 0; w < sch.total_waves; ++w) {
        if (!before_wave(w)) {
            if (out_schedule) *out_schedule = sch;
            return false;
        }
        for (const auto& step : sch.steps) {
            if (step.wave != w) continue;
            Q4PPPipeTask t;
            t.stage = step.stage;
            t.chunk = step.microbatch_id;
            t.hop_read_slot = (step.stage > 0) ? q4_pp_hop_slot(step.microbatch_id) : -1;
            t.hop_write_slot = (step.stage + 1 < pp_size) ? q4_pp_hop_slot(step.microbatch_id) : -1;
            t.is_first_stage = (step.stage == 0);
            t.is_last_stage = (step.stage + 1 == pp_size);
            t.is_last_chunk = (step.microbatch_id + 1 == sch.num_microbatches);
            run_mb(t, sch.microbatches[static_cast<size_t>(step.microbatch_id)]);
        }
    }
    if (out_schedule) *out_schedule = sch;
    return true;
}

// Resolve NemoChonkPipelineOptions::pp after CLI parsing and optional KroQ census planning.
// `--pp auto` sets both `pp_auto = true` and `pp_set = true` with `pp_size = 1`. KroQ census
// planning clears `pp_auto = false` and stores `pp_size = plan.pp()`. Non-KroQ checkpoints
// (MXFP4, EXL3, BF16) skip that block and still carry `pp_auto == true && pp_set == true`,
// so gating on `!pp_set` wrongly forces single-GPU `po.pp = 1`.
inline constexpr int resolve_nemochonk_pp(int tp_size, int ep_size, int pp_size,
                                          bool pp_auto, bool implicit_moe_pp) noexcept {
    if (tp_size > 1 || ep_size > 1) return 1;
    if (pp_auto || implicit_moe_pp) return 0;
    return pp_size;
}

} // namespace xe2
