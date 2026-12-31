// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// EXL3 mul1 checkpoints of NemoChonk (Transformers and consolidated tensor names).
//
// Dense weights: every tensor the engine loads by its native name (layers.<sublayer>.attention.wq.weight, ...) is added to
// the store as a virtual BF16 tensor that decodes the trellis (or converts the F16 source) when the loader reads it. The
// dense paths (FP8 / BF16 / INT8 head) then run unchanged.
// Routed experts: kept at their trellis bitrate, repacked to the canonical super-tiles of qwen4_exl3.cl.
// Both projections keep their own scales and bitrate, including when those differ within an MoE layer.
// Pure C++20 without Level-Zero dependencies.

#include "dsv41_ep.hpp"
#include "nemochonk_config.hpp"
#include "qwen4_exl3.hpp"
#include "safetensors.hpp"
#include "xefitq_v4_format.hpp"
#include "xefitq_v4_moe_slab.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

[[noreturn]] inline void nc_exl3_fail(const std::string& why) {
    throw std::runtime_error("NemoChonk EXL3: " + why + " (fail-closed)");
}

struct NcExl3Linear {
    const uint16_t* trellis = nullptr;
    const uint16_t* suh = nullptr;
    const uint16_t* svh = nullptr;
    int K = 0, N = 0, bits2 = 0;
};

// One EXL3 linear `base` ([K] in, [N] out). Shapes, dtypes and the codebook marker are checked; bits2 comes from the
// trellis' words per 16x16 tile.
inline NcExl3Linear nc_exl3_linear(const SafetensorsStore& st, const std::string& base, int K, int N,
                                     bool routed = false) {
    const TensorView& tr = st.get(base + ".trellis");
    const TensorView& su = st.get(base + ".suh");
    const TensorView& sv = st.get(base + ".svh");
    const TensorView& mk = st.get(base + ".mul1");
    uint32_t mul = 0;
    if (mk.dtype == "I32" && mk.nbytes == 4) std::memcpy(&mul, mk.data, 4);
    if (mul != kExl3Mul1Const) nc_exl3_fail("'" + base + "' does not use the mul1 codebook");
    if (tr.dtype != "I16" || tr.shape.size() != 3 || tr.shape[0] != K / 16 || tr.shape[1] != N / 16 ||
        K % 16 || N % 16 || tr.shape[2] < 8 || tr.shape[2] > 128 || tr.shape[2] % 8 != 0 ||
        su.dtype != "F16" || su.nbytes != (size_t)K * 2 || sv.dtype != "F16" || sv.nbytes != (size_t)N * 2) {
        nc_exl3_fail("'" + base + "' has an unexpected shape or dtype for a " + std::to_string(K) + " -> " + std::to_string(N) +
                     " linear");
    }
    NcExl3Linear l;
    l.trellis = reinterpret_cast<const uint16_t*>(tr.data);
    l.suh = reinterpret_cast<const uint16_t*>(su.data);
    l.svh = reinterpret_cast<const uint16_t*>(sv.data);
    l.K = K;
    l.N = N;
    l.bits2 = (int)(tr.shape[2] / 8);
    if (!(routed ? exl3_valid_bits2_with_b3(l.bits2) : exl3_valid_bits2(l.bits2)))
        nc_exl3_fail("'" + base + "' has the unsupported bitrate bits2=" + std::to_string(l.bits2));
    return l;
}

// The consolidated EXL3 writer packs GDP K and V in [update, head, channel]
// order even when nemochonk_gdp_reordered=false. The convolutions and beta
// still use [head, update, channel], as do the xe-serve GDP kernels. Permute
// whole rows after the 128-wide transform (a V head has only 64 channels).
inline void nc_exl3_gdp_head_major(uint16_t* dst, const uint16_t* src, int heads, int updates, size_t block) {
    for (int h = 0; h < heads; ++h)
        for (int u = 0; u < updates; ++u)
            std::memcpy(dst + (h * updates + u) * block, src + (u * heads + h) * block, block * sizeof(uint16_t));
}

inline void nc_exl3_add_linear(SafetensorsStore& st, const std::string& native, const std::string& hf, int N, int K,
                               int gdp_heads = 0, int updates = 0) {
    const NcExl3Linear l = nc_exl3_linear(st, hf, K, N);
    st.add_virtual(native + ".weight", "BF16", {N, K}, (size_t)N * (size_t)K * 2, [l, gdp_heads, updates](void* dst) {
        std::vector<float> su((size_t)l.K), sv((size_t)l.N);
        for (int k = 0; k < l.K; ++k) su[(size_t)k] = exl3_f16_to_f32(l.suh[k]);
        for (int n = 0; n < l.N; ++n) sv[(size_t)n] = exl3_f16_to_f32(l.svh[n]);
        auto* out = static_cast<uint16_t*>(dst);
        std::vector<uint16_t> kv;
        if (gdp_heads) kv.resize((size_t)l.N * l.K);
        exl3_unpack_matrix_bf16_crop(l.trellis, su.data(), sv.data(), l.K, l.N, l.K, l.N, l.bits2,
                                    gdp_heads ? kv.data() : out);
        if (gdp_heads)
            nc_exl3_gdp_head_major(out, kv.data(), gdp_heads, updates, (size_t)(l.N / (gdp_heads * updates)) * l.K);
    });
}

// Unquantized tensor, or `rows` leading-dimension rows of it from `row0`, as BF16 (F16 sources are converted).
inline void nc_exl3_add_plain(SafetensorsStore& st, const std::string& native, const std::string& hf,
                              const std::vector<int64_t>& shape, int64_t row0 = 0, int64_t src_rows = -1) {
    const TensorView& tv = st.get(hf);
    size_t elems = 1;
    for (int64_t d : shape) elems *= (size_t)d;
    const size_t row_elems = elems / (size_t)shape[0];
    const size_t want = (src_rows < 0 ? (size_t)shape[0] : (size_t)src_rows) * row_elems * 2;
    if ((tv.dtype != "BF16" && tv.dtype != "F16") || tv.nbytes != want) nc_exl3_fail("'" + hf + "' has an unexpected size or dtype");
    const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data) + (size_t)row0 * row_elems;
    const bool f16 = tv.dtype == "F16";
    st.add_virtual(native, "BF16", shape, elems * 2, [src, f16, elems](void* dst) {
        uint16_t* d = static_cast<uint16_t*>(dst);
        if (!f16) {
            std::memcpy(d, src, elems * 2);
            return;
        }
        for (size_t i = 0; i < elems; ++i) d[i] = exl3_f32_to_bf16_rtne(exl3_f16_to_f32(src[i]));
    });
}

inline void nc_exl3_add_f32(SafetensorsStore& st, const std::string& native, const std::string& hf, int64_t n) {
    const TensorView& tv = st.get(hf);
    if (tv.dtype != "F32" || tv.nbytes != (size_t)n * 4) nc_exl3_fail("'" + hf + "' is not F32 [" + std::to_string(n) + "]");
    const uint8_t* src = tv.data;
    st.add_virtual(native, "F32", {n}, tv.nbytes, [src, n](void* dst) { std::memcpy(dst, src, (size_t)n * 4); });
}

inline std::string nc_exl3_block_prefix(int block_idx) { return "model.language_model.layers." + std::to_string(block_idx) + "."; }

// Registers the native names of every dense tensor. The schema validator then checks them like a native checkpoint.
inline void nc_exl3_attach_dense(SafetensorsStore& st, const NemoChonkConfig& c) {
    const int D = c.dim, I = c.expert_hidden_dim, L = c.expert_latent_dim, R = c.num_residuals;
    // Native BF16 tensors already have the names and shapes checked by nemochonk_validate_schema.
    // The consolidated MTP can retain its embedding projection and both latent projections in BF16.
    const bool native = c.consolidated_exl3;
    auto lin = [&](const std::string& n, const std::string& h, int N, int K) {
        if (native && n.rfind("mtp", 0) == 0 && st.has(n + ".weight")) {
            if (st.has(n + ".trellis")) nc_exl3_fail("ambiguous weight for " + n);
            return;
        }
        nc_exl3_add_linear(st, n, native ? n : h, N, K);
    };
    auto plain = [&](const std::string& n, const std::string& h, const std::vector<int64_t>& s) {
        if (!native) nc_exl3_add_plain(st, n, h, s);
    };

    if (native) {
        if (!st.has("tok_embeddings.weight")) nc_exl3_fail("missing native BF16 token embedding");
    } else if (st.has("model.language_model.embed_tokens.trellis")) {
        const TensorView& tr = st.get("model.language_model.embed_tokens.trellis");
        const TensorView& sg = st.get("model.language_model.embed_tokens.signs");
        if (tr.dtype != "I16" || tr.shape.size() != 2 || tr.shape[0] != c.vocab_size || sg.dtype != "F16" || sg.nbytes != (size_t)D * 2)
            nc_exl3_fail("unexpected embed_tokens layout");
        const uint16_t* t = reinterpret_cast<const uint16_t*>(tr.data);
        const uint16_t* s = reinterpret_cast<const uint16_t*>(sg.data);
        const int V = c.vocab_size, words = (int)tr.shape[1];
        st.add_virtual("tok_embeddings.weight", "BF16", {V, D}, (size_t)V * (size_t)D * 2, [=](void* dst) {
            std::vector<float> sf((size_t)D);
            for (int i = 0; i < D; ++i) sf[(size_t)i] = exl3_f16_to_f32(s[i]);
            exl3_unpack_embed_tokens_bf16(t, V, words, sf.data(), D, static_cast<uint16_t*>(dst));
        });
    } else {
        // Packs that store the embedding as raw BF16/F16 (Honkware Uncensored, GSQ-RCO) instead of trellis.
        nc_exl3_add_plain(st, "tok_embeddings.weight", "model.language_model.embed_tokens.weight", {c.vocab_size, c.dim});
    }
    lin("output", "lm_head", c.vocab_size, D);
    plain("norm.weight", "model.language_model.norm.weight", {D});
    plain("wide_residual_readout.read_logit", "model.language_model.wide_residual_readout.read_logit", {R});

    auto connection = [&](const std::string& n, const std::string& h) {
        plain(n + "reader.read_logit", h + "reader.read_logit", {R});
        plain(n + "writer.write_logit", h + "writer.write_logit", {R});
        plain(n + "writer.discount.retention_logit", h + "writer.retention_logit", {R});
    };
    auto attention = [&](const std::string& n, const std::string& h, bool indexer, int ih, int id) {
        const int Q = c.n_heads * c.head_dim;
        lin(n + "wq", h + "q_proj", Q, D);
        lin(n + "wk", h + "k_proj", c.head_dim, D);
        lin(n + "wv", h + "v_proj", c.head_dim, D);
        lin(n + "wo", h + "o_proj", D, Q);
        if (!indexer) return;
        plain(n + "indexer.q_input_norm.weight", h + "indexer_q_input_norm.weight", {D});
        plain(n + "indexer.q_input_norm.bias", h + "indexer_q_input_norm.bias", {D});
        plain(n + "indexer.wq_b.weight", h + "indexer_wq_b.weight", {ih * id, D});
        plain(n + "indexer.wk.weight", h + "indexer_wk.weight", {id, D});
        plain(n + "indexer.k_norm.weight", h + "indexer_k_norm.weight", {id});
        plain(n + "indexer.k_norm.bias", h + "indexer_k_norm.bias", {id});
        plain(n + "indexer.weights_proj.weight", h + "indexer_weights_proj.weight", {ih, D});
    };
    auto moe = [&](const std::string& n, const std::string& h) {
        plain(n + "gate.weight", h + "gate.weight", {c.num_experts, D});
        if (!native) nc_exl3_add_f32(st, n + "router_biases", h + "router_biases", c.num_experts);
        lin(n + "routed_expert_down_proj", h + "routed_expert_down_proj", L, D);
        plain(n + "routed_expert_norm.weight", h + "routed_expert_norm.weight", {L});
        lin(n + "routed_expert_up_proj", h + "routed_expert_up_proj", D, L);
        lin(n + "shared_experts.w1", h + "shared_w1", I, D);
        lin(n + "shared_experts.w2", h + "shared_w2", D, I);
    };

    for (const auto& b : c.blocks) {
        const std::string h = nc_exl3_block_prefix(b.block_idx);
        const std::string n = "layers." + std::to_string(b.mixer_sublayer) + ".";
        plain(n + "attention_norm.weight", h + "attention_norm.weight", {D});
        connection(n + "attention_connection.", h + "attention_connection.");
        if (b.is_gdp) {
            const int q = c.gdp_q_dim(), k = c.gdp_k_dim(), v = c.gdp_v_dim(), o = c.gdp_out_dim(), H = c.gdp_n_v_heads;
            lin(n + "attention.wq", h + "mixer.q_proj", q, D);
            if (native) {
                nc_exl3_add_linear(st, n + "attention.wk", n + "attention.wk", k, D, c.gdp_n_qk_heads, c.gdp_num_householder);
                nc_exl3_add_linear(st, n + "attention.wv", n + "attention.wv", v, D, H, c.gdp_num_householder);
            } else {
                lin(n + "attention.wk", h + "mixer.k_proj", k, D);
                lin(n + "attention.wv", h + "mixer.v_proj", v, D);
            }
            lin(n + "attention.wo_gate", h + "mixer.o_gate_proj", o, D);
            lin(n + "attention.wo", h + "mixer.o_proj", D, o);
            plain(n + "attention.w_decay.weight", h + "mixer.decay_proj.weight", {H, D});
            plain(n + "attention.w_beta.weight", h + "mixer.beta_proj.weight", {H * c.gdp_num_householder, D});
            if (!native) {
                // conv1d.weight [Q+K+V, 1, W]: the three depthwise filters in q, k, v order
                const int64_t W = c.gdp_conv_kernel, all = c.gdp_conv_channels();
                nc_exl3_add_plain(st, n + "attention.q_conv1d.weight", h + "mixer.conv1d.weight", {q, W}, 0, all);
                nc_exl3_add_plain(st, n + "attention.k_conv1d.weight", h + "mixer.conv1d.weight", {k, W}, q, all);
                nc_exl3_add_plain(st, n + "attention.v_conv1d.weight", h + "mixer.conv1d.weight", {v, W}, q + k, all);
            }
            plain(n + "attention.decay.A_log", h + "mixer.A_log", {H});
            plain(n + "attention.decay.dt_bias", h + "mixer.dt_bias", {H});
            plain(n + "attention.o_norm.weight", h + "mixer.o_norm.weight", {o});
        } else {
            attention(n + "attention.", h + "mixer.", b.has_indexer, c.dsa_n_heads, c.dsa_head_dim);
        }
        if (b.ffn == NemoChonkFfnKind::None) continue;
        const std::string f = "layers." + std::to_string(b.ffn_sublayer) + ".";
        plain(f + "ffn_norm.weight", h + "ffn_norm.weight", {D});
        connection(f + "ffn_connection.", h + "ffn_connection.");
        if (b.ffn == NemoChonkFfnKind::Dense) {
            lin(f + "ffn.ffn.w1", h + "ffn.w1", c.hidden_dim, D);
            lin(f + "ffn.ffn.w2", h + "ffn.w2", D, c.hidden_dim);
        } else {
            plain(f + "shortcut_moe_reader.read_logit", h + "ffn.shortcut_moe_reader.read_logit", {R});
            plain(f + "shortcut_moe_pre_norm.weight", h + "ffn.shortcut_moe_pre_norm.weight", {D});
            moe(f, h + "ffn.");
        }
    }
    const bool has_mtp = native ? st.has("mtp_linear.weight") || st.has("mtp_linear.trellis") : st.has("mtp.fc.trellis");
    if (!c.has_mtp || !has_mtp) return;
    lin("mtp_linear", "mtp.fc", D, 2 * D);
    plain("mtp_norm.weight", "mtp.norm.weight", {D});
    plain("mtp_norm_e.weight", "mtp.pre_fc_norm_embedding.weight", {D});
    plain("mtp_norm_h.weight", "mtp.pre_fc_norm_hidden.weight", {D});
    const std::string n = "mtp_layers.0.", h = "mtp.layers.0.";
    plain(n + "attention_norm.weight", h + "attention_norm.weight", {D});
    plain(n + "ffn_norm.weight", h + "ffn_norm.weight", {D});
    attention(n + "attention.", h + "mixer.", true, c.mtp_dsa_n_heads, c.mtp_dsa_head_dim);
    if (c.mtp_shortcut_moe) plain(n + "shortcut_moe_pre_norm.weight", h + "ffn.shortcut_moe_pre_norm.weight", {D});
    moe(n, h + "ffn.");
}

// Zero rates identify a variable-width layer. Its byte counts describe the largest staging record.
struct NcExl3ExpertLayout {
    bool variable() const { return bits1 == 0 && bits2 == 0; }
    int bits1 = 0, bits2 = 0;                    // bits2 rates of w1 (L -> I) and w2 (I -> L)
    size_t w1 = 0, w1s = 0, w2 = 0, w2s = 0;     // pack bytes and suh + svh bytes of each projection
    size_t w1s_head = 0, w2s_head = 0;           // suh part of w1s / w2s
    size_t total() const { return w1 + w1s + w2 + w2s; }
};

inline std::string nc_exl3_expert_base(const std::string& hf_moe_prefix, int e) {
    return hf_moe_prefix + "experts." + std::to_string(e) + ".";
}

// Builds the canonical record layout for one (bits1, bits2) pair.
inline NcExl3ExpertLayout nc_exl3_layout_for_bits(int bits1, int bits2, int L, int I) {
    if (!exl3_moe_valid_bits2(bits1) || !exl3_moe_valid_bits2(bits2))
        nc_exl3_fail("no expert kernel for bitrate pair (" + std::to_string(bits1) + "," + std::to_string(bits2) + ")");
    NcExl3ExpertLayout y;
    y.bits1 = bits1;
    y.bits2 = bits2;
    y.w1 = exl3_supertile_words(L, I, bits1) * 4;
    y.w2 = exl3_supertile_words(I, L, bits2) * 4;
    y.w1s_head = (size_t)L * 2;
    y.w2s_head = (size_t)I * 2;
    y.w1s = y.w2s = (size_t)(L + I) * 2;
    return y;
}

struct NcExl3Rate {
    int up, down;
    bool operator==(const NcExl3Rate&) const = default;
    int key() const { return (up << 4) | down; }
    bool supported() const { return up >= 3 && up <= 8 && down >= 3 && down <= 8; }
};

inline NcExl3Rate nc_exl3_rate(const SafetensorsStore& st, const NemoChonkConfig& c, const std::string& b) {
    const int L = c.expert_latent_dim, I = c.expert_hidden_dim;
    return {nc_exl3_linear(st, b + "w1", L, I, true).bits2, nc_exl3_linear(st, b + "w2", I, L, true).bits2};
}

// Retain the uniform kernel path for layer-wise mixes. Only variable-width layers
// and 1.5-bit experts require descriptor-based addressing.
inline NcExl3ExpertLayout nc_exl3_layout_for_rates(const std::vector<NcExl3Rate>& layer, int L, int I,
                                                   const std::string& prefix) {
    if (layer.empty()) nc_exl3_fail("no expert bitrates in " + prefix);
    const auto first = layer.front();
    if (first.up != 3 && first.down != 3 && std::all_of(layer.begin(), layer.end(), [&](auto r) { return r == first; }))
        return nc_exl3_layout_for_bits(first.up, first.down, L, I);
    if (L != 768 || I != 4096 || !std::all_of(layer.begin(), layer.end(), [](auto r) { return r.supported(); }))
        nc_exl3_fail("variable-rate experts require 768x4096 and 1.5..4 bpw in " + prefix);
    auto y = nc_exl3_layout_for_bits(8, 8, L, I);
    y.bits1 = y.bits2 = 0;
    return y;
}

inline NcExl3ExpertLayout nc_exl3_expert_layout_for_layer(const SafetensorsStore& st, const NemoChonkConfig& c,
                                                         const std::string& p, std::vector<NcExl3Rate>* rates = nullptr) {
    std::vector<NcExl3Rate> layer;
    layer.reserve(c.num_experts);
    for (int e = 0; e < c.num_experts; ++e)
        layer.push_back(nc_exl3_rate(st, c, nc_exl3_expert_base(p, e)));
    const auto layout = nc_exl3_layout_for_rates(layer, c.expert_latent_dim, c.expert_hidden_dim, p);
    if (rates && layout.variable()) rates->insert(rates->end(), layer.begin(), layer.end());
    return layout;
}

// Rearrange native trellis words only. A stale plan must never trigger re-quantization.
inline void nc_exl3_pack_expert(const SafetensorsStore& st, const NemoChonkConfig& c, const std::string& base,
                                uint8_t* w1, uint8_t* w1s, uint8_t* w2, uint8_t* w2s,
                                int expected_up, int expected_down) {
    const int L = c.expert_latent_dim, I = c.expert_hidden_dim;
    const auto a = nc_exl3_linear(st, base + "w1", L, I, true);
    const auto d = nc_exl3_linear(st, base + "w2", I, L, true);
    if (a.bits2 != expected_up || d.bits2 != expected_down) nc_exl3_fail("wrong slot bitrate for " + base);
    exl3_pack_supertile_into(a.trellis, a.K, a.N, a.bits2, reinterpret_cast<uint32_t*>(w1), 1);
    exl3_pack_supertile_into(d.trellis, d.K, d.N, d.bits2, reinterpret_cast<uint32_t*>(w2), 1);
    std::memcpy(w1s, a.suh, (size_t)L * 2);
    std::memcpy(w1s + (size_t)L * 2, a.svh, (size_t)I * 2);
    std::memcpy(w2s, d.suh, (size_t)I * 2);
    std::memcpy(w2s + (size_t)I * 2, d.svh, (size_t)L * 2);
}

// Host uploads of adjacent EXL3 prefill stripes can overlap even for a
// 5..16-row prompt. Each bank holds every pair ID and the final tile count.
template <typename Runtime>
inline void nc_exl3_ensure_id_banks(Runtime& rt, int required, int32_t*& ids, int& bank_cap) {
    if (required <= bank_cap) return;
    auto* next = static_cast<int32_t*>(rt.alloc_host_cached(2ULL * required * sizeof(int32_t), 4096));
    if (ids) rt.free_host(ids);
    ids = next;
    bank_cap = required;
}

// 96 probation slots hold all experts of a verify step beside the previous ones, plus two 48-expert prefill stripes.
inline constexpr int kNcExl3ProbSlots = 96;
inline constexpr int kNcExl3SpareHostSlots = 64;

struct NcExl3StageLayer {
    int layer_tag = 0;       // block_idx, or 9999 for the built-in MTP block
    std::string hf_prefix;   // e.g. "model.language_model.layers.3.ffn." or "mtp.layers.0.ffn."
};

// MoE layers owned by pipeline stage [block_begin, block_end). MTP (when loaded) lives only on the last stage and is
// listed first so its experts receive first pick of VRAM slots when no usage profile is present.
inline std::vector<NcExl3StageLayer> nc_exl3_stage_moe_layers(const NemoChonkConfig& c, int block_begin, int block_end,
                                                              bool load_mtp) {
    std::vector<NcExl3StageLayer> layers;
    if (load_mtp && block_end == c.num_blocks()) {
        layers.push_back({9999, c.consolidated_exl3 ? "mtp_layers.0." : "mtp.layers.0.ffn."});
    }
    const int lo = std::max(0, block_begin);
    const int hi = std::min(c.num_blocks(), block_end);
    for (int bi = lo; bi < hi; ++bi) {
        const auto& b = c.blocks[(size_t)bi];
        if (b.ffn != NemoChonkFfnKind::ShortcutMoe) continue;
        layers.push_back({b.block_idx, c.consolidated_exl3 ? "layers." + std::to_string(b.ffn_sublayer) + "."
                                                          : nc_exl3_block_prefix(b.block_idx) + "ffn."});
    }
    return layers;
}

inline std::vector<int> nc_exl3_owned_experts(int num_experts, int ep_rank, int ep_size) {
    std::vector<int> out;
    const int local_e = dsv41_ep_local_count(num_experts, ep_rank, ep_size);
    out.reserve((size_t)local_e);
    for (int e = 0; e < num_experts; ++e) {
        if (dsv41_ep_owns(e, ep_rank, ep_size)) out.push_back(e);
    }
    return out;
}

struct NcExl3TierPlan {
    int local_experts_per_layer = 0;
    int total_experts = 0;
    int vram_slots = 0;
    int prob_slots = 0;
    int main_slots = 0;
    int stripe_cap = 0;
    int vram_experts = 0;
    int ram_experts = 0;
    int host_slots = 0;
    uint64_t host_bytes = 0;
};

// Budgets the exclusive VRAM + pinned-RAM tiers for one stage/rank of an EXL3 NemoChonk model.
// When every local expert fits in VRAM (ram_experts == 0), host_tier_disabled omits the spare swap slots so
// --moe-host-gb off remains valid. A positive host_budget_bytes (--moe-host-gb, excluding the caller-supplied
// extra reserve) caps the pinned host tier after reserving the double-buffered prefill stage; experts that no
// longer fit in the host tier stay in the NVMe tier (read from the repacked expert cache on demand).
inline NcExl3TierPlan nc_exl3_plan_tiers(int stage_moe_layers, int num_experts, int ep_rank, int ep_size,
                                         size_t one_exp_bytes, size_t host_slot_bytes, uint64_t avail_vram_bytes,
                                         int opt_vram_slots, int num_experts_per_tok,
                                         bool host_tier_disabled = false, int verify_rows = 0,
                                         uint64_t host_budget_bytes = 0) {
    NcExl3TierPlan p;
    p.local_experts_per_layer = dsv41_ep_local_count(num_experts, ep_rank, ep_size);
    p.total_experts = std::max(0, stage_moe_layers) * p.local_experts_per_layer;
    if (p.total_experts <= 0 || one_exp_bytes == 0) return p;

    int slots = (opt_vram_slots > 0)
                    ? opt_vram_slots
                    : (int)((avail_vram_bytes > one_exp_bytes ? avail_vram_bytes - one_exp_bytes : avail_vram_bytes) /
                            one_exp_bytes);
    slots = std::max(slots, num_experts_per_tok * 4);
    // Reserve room for a verification wave of distinct cold experts before
    // deriving the main tier and its complementary host allocation.
    p.prob_slots = std::max(kNcExl3ProbSlots, verify_rows * num_experts_per_tok);
    slots = std::min(std::max(slots, 4 * kNcExl3ProbSlots), p.total_experts + p.prob_slots);
    p.vram_slots = slots;
    p.main_slots = slots - p.prob_slots;
    p.stripe_cap = (p.prob_slots >= 32) ? std::min(48, p.prob_slots / 2) : 0;
    p.vram_experts = std::min(p.total_experts, p.main_slots);
    p.ram_experts = p.total_experts - p.vram_experts;
    const int spare = (host_tier_disabled && p.ram_experts == 0) ? 0 : kNcExl3SpareHostSlots;
    p.host_slots = p.ram_experts + spare;
    if (!host_tier_disabled && host_budget_bytes > 0 && p.ram_experts > 0) {
        const uint64_t stage_bytes = 2ULL * (uint64_t)p.stripe_cap * (uint64_t)host_slot_bytes;
        const uint64_t usable = (host_budget_bytes > stage_bytes) ? (host_budget_bytes - stage_bytes) : 0ULL;
        const uint64_t budget_slots = usable / (uint64_t)host_slot_bytes;
        if (budget_slots < (uint64_t)p.host_slots) p.host_slots = (int)budget_slots;
    }
    p.host_bytes = (uint64_t)p.host_slots * (uint64_t)host_slot_bytes;
    return p;
}

// ============================================================================================================
// XeFITQ v4.1 NemoChonk validation & MoE slab layout (pure CPU, fail-closed)
// Invariant: codebook_id == 3 (XePAIR-v4) is permitted strictly when bpw <= 2.25 (n16 <= 36).
// ============================================================================================================

inline void nc_xefitq_validate_header(const XeFitqV4Header& hdr, const std::string& label) {
    if (!xefitq_v4_valid_n16_v41(hdr.n16)) {
        nc_exl3_fail("XeFITQ v4.1 '" + label + "' has unsupported n16=" + std::to_string(hdr.n16));
    }
    if (hdr.codebook == XeFitqV4Codebook::XePairV4 && hdr.n16 > kXeFitqV4PairMaxN16) {
        nc_exl3_fail("XeFITQ v4.1 '" + label +
                     "' uses codebook_id=3 (XePAIR-v4) with bpw > 2.25 (n16=" + std::to_string(hdr.n16) +
                     " > " + std::to_string(kXeFitqV4PairMaxN16) + ")");
    }
}

inline std::string nc_xefitq_find_header_key(const SafetensorsStore& st, const std::string& base) {
    static constexpr const char* kSuffixes[] = {
        ".kroq_v1.header",
        ".kroq.header",
        ".xefitq_v4p1.header",
        ".xefitq_v4.header",
        ".xefitq.header",
    };
    for (const char* suf : kSuffixes) {
        const std::string key = base + suf;
        if (st.has(key)) return key;
    }
    return {};
}

inline bool nc_xefitq_has_linear(const SafetensorsStore& st, const std::string& base) {
    return !nc_xefitq_find_header_key(st, base).empty();
}

inline XeFitqV4Header nc_xefitq_read_header(const SafetensorsStore& st, const std::string& base) {
    const std::string hk = nc_xefitq_find_header_key(st, base);
    if (hk.empty()) nc_exl3_fail("missing XeFITQ v4.1 header for '" + base + "'");
    const TensorView& tv = st.get(hk);
    if (tv.nbytes != kXeFitqV4HeaderBytes) {
        nc_exl3_fail("XeFITQ v4.1 header '" + hk + "' has " + std::to_string(tv.nbytes) +
                     " bytes (expected " + std::to_string(kXeFitqV4HeaderBytes) + ")");
    }
    std::array<uint32_t, kXeFitqV4HeaderWords> raw{};
    st.read_tensor(tv, raw.data());
    XeFitqV4Header hdr{};
    std::string err;
    if (!parse_xefitq_v4_header(raw, hdr, &err)) {
        nc_exl3_fail("invalid XeFITQ v4.1 header '" + hk + "': " + err);
    }
    nc_xefitq_validate_header(hdr, base);
    return hdr;
}

struct NcXeFitqMoeLayerSlab {
    XeFitqMoeExpertShape shape{};
    XeFitqMoeSlabLayout layout{};
};

inline std::vector<NcXeFitqMoeLayerSlab> nc_xefitq_expert_layouts(
    const SafetensorsStore& st, const NemoChonkConfig& c,
    const std::vector<std::string>& hf_moe_prefixes) {
    const uint32_t L = static_cast<uint32_t>(c.expert_latent_dim);
    const uint32_t I = static_cast<uint32_t>(c.expert_hidden_dim);
    std::vector<NcXeFitqMoeLayerSlab> layouts;
    layouts.reserve(hf_moe_prefixes.size());
    for (const std::string& p : hf_moe_prefixes) {
        const std::string b0 = nc_exl3_expert_base(p, 0);
        const XeFitqV4Header h1 = nc_xefitq_read_header(st, b0 + "w1");
        const XeFitqV4Header h2 = nc_xefitq_read_header(st, b0 + "w2");
        if (h1.k_in != L || h1.n_out != I || h2.k_in != I || h2.n_out != L) {
            nc_exl3_fail("XeFITQ v4.1 expert '" + b0 + "' shape mismatch");
        }
        // Validate every routed expert header in the layer fail-closed (codebook_id=3 <= 2.25 bpw gate).
        for (int e = 1; e < c.num_experts; ++e) {
            const std::string be = nc_exl3_expert_base(p, e);
            if (!nc_xefitq_has_linear(st, be + "w1")) continue;
            (void)nc_xefitq_read_header(st, be + "w1");
            (void)nc_xefitq_read_header(st, be + "w2");
        }
        XeFitqMoeExpertShape shape{};
        shape.hidden_size = L;
        shape.moe_inter = I;
        shape.bpw_n16 = std::max(h1.n16, h2.n16);
        shape.bit1_suh = !h1.suh_is_fp16();
        shape.share_gu_suh = false;
        shape.n_proj = 2;
        const bool zero_pad = (shape.raw_payload_bytes() % kMoeIoAlign) == 0;
        NcXeFitqMoeLayerSlab entry;
        entry.shape = shape;
        entry.layout = validate_odirect_slab(
            shape, static_cast<uint32_t>(c.num_experts), 0, 0, zero_pad);
        layouts.push_back(entry);
    }
    return layouts;
}

// One bitrate-group of routed experts in a mixed-bit EXL3 checkpoint (e.g. b6 trunk, b7 trunk layers,
// b12 MTP). Each group gets its own compact slot size, VRAM slab pair and pinned host tier.
struct NcExl3BucketSpec {
    int layers = 0;
    size_t expert_bytes = 0;
    size_t host_slot_bytes = 0;
};

struct NcExl3MixedTierPlan {
    std::vector<NcExl3TierPlan> buckets;
    uint64_t stage_bytes = 0;
    uint64_t host_bytes = 0;
    uint64_t vram_bytes = 0;
};

// Sizes one ExpertTierPool per native bitrate group under shared VRAM and pinned-RAM budgets. VRAM slots
// (above each group's probation ring) are split in proportion to each group's expert bytes, then the
// pinned host tier fills the remaining experts (plus spare eviction slots) within host_budget_bytes.
static inline uint64_t nc_mul_div_u64(uint64_t a, uint64_t b, uint64_t d) {
    if (d == 0 || a == 0 || b == 0) return 0;
#if defined(__SIZEOF_INT128__)
    return (uint64_t)((unsigned __int128)a * b / d);
#else
    const uint64_t q = a / d;
    const uint64_t r = a % d;
    if (r == 0 || b <= UINT64_MAX / r) return q * b + (r * b) / d;
    return q * b + (uint64_t)(((long double)r * (long double)b) / (long double)d);
#endif
}

inline NcExl3MixedTierPlan nc_exl3_plan_tiers_mixed(const std::vector<NcExl3BucketSpec>& specs,
                                                     int num_experts, int ep_rank, int ep_size,
                                                     uint64_t avail_vram_bytes, uint64_t host_budget_bytes,
                                                     int num_experts_per_tok, bool host_tier_disabled = false,
                                                     int verify_rows = 0) {
    NcExl3MixedTierPlan out;
    if (specs.size() == 1) {
        NcExl3TierPlan p = nc_exl3_plan_tiers(specs[0].layers, num_experts, ep_rank, ep_size,
                                              specs[0].expert_bytes, specs[0].host_slot_bytes,
                                              avail_vram_bytes, 0, num_experts_per_tok,
                                              host_tier_disabled, verify_rows, host_budget_bytes);
        const int local_e = dsv41_ep_local_count(num_experts, ep_rank, ep_size);
        out.stage_bytes = (uint64_t)p.stripe_cap * 2ULL * (uint64_t)specs[0].host_slot_bytes;
        out.host_bytes = p.host_bytes;
        out.vram_bytes = (uint64_t)p.vram_slots * (uint64_t)specs[0].expert_bytes;
        (void)local_e;
        out.buckets.push_back(p);
        return out;
    }
    struct Work {
        NcExl3BucketSpec spec;
        NcExl3TierPlan plan;
        uint64_t total_bytes = 0;
        uint64_t main_slots = 0;
    };
    std::vector<Work> w;
    const int local_e = dsv41_ep_local_count(num_experts, ep_rank, ep_size);
    uint64_t total_bytes = 0, mandatory_vram = 0;
    for (const auto& s : specs) {
        Work x;
        x.spec = s;
        if (s.layers <= 0 || local_e <= 0 || s.expert_bytes == 0 || s.host_slot_bytes == 0) {
            w.push_back(x);
            continue;
        }
        NcExl3TierPlan p;
        p.local_experts_per_layer = local_e;
        p.total_experts = s.layers * local_e;
        p.prob_slots = std::max(kNcExl3ProbSlots, verify_rows * num_experts_per_tok);
        p.stripe_cap = (p.prob_slots >= 32) ? std::min(48, p.prob_slots / 2) : 0;
        x.plan = p;
        x.total_bytes = (uint64_t)p.total_experts * (uint64_t)s.expert_bytes;
        total_bytes += x.total_bytes;
        mandatory_vram += (uint64_t)p.prob_slots * (uint64_t)s.expert_bytes;
        w.push_back(x);
    }
    if (total_bytes > 0) {
        const uint64_t main_budget = (avail_vram_bytes > mandatory_vram) ? (avail_vram_bytes - mandatory_vram) : 0ULL;
        uint64_t used = mandatory_vram;
        // Proportional main VRAM slots (floor), then hand out leftovers in bucket order.
        for (auto& x : w) {
            if (x.total_bytes == 0) continue;
            const uint64_t slots = nc_mul_div_u64(main_budget, x.total_bytes, total_bytes) /
                                   (uint64_t)x.spec.expert_bytes;
            x.main_slots = std::min<uint64_t>((uint64_t)x.plan.total_experts, slots);
            used += x.main_slots * x.spec.expert_bytes;
        }
        bool progress = true;
        while (progress) {
            progress = false;
            for (auto& x : w) {
                if (x.total_bytes == 0 || x.main_slots >= (uint64_t)x.plan.total_experts) continue;
                if (used + x.spec.expert_bytes <= avail_vram_bytes) {
                    ++x.main_slots;
                    used += x.spec.expert_bytes;
                    progress = true;
                }
            }
        }
        for (auto& x : w) {
            x.plan.vram_slots = x.plan.prob_slots + (int)x.main_slots;
            x.plan.main_slots = (int)x.main_slots;
            x.plan.vram_experts = (int)x.main_slots;
            x.plan.ram_experts = x.plan.total_experts - x.plan.vram_experts;
            out.vram_bytes += (uint64_t)x.plan.vram_slots * x.spec.expert_bytes;
        }
        // Pinned host tier: stage buffers are reserved up front; remaining budget is split in proportion to
        // the bytes each group actually needs in host RAM (+ spare slots).
        for (auto& x : w) out.stage_bytes += (uint64_t)x.plan.stripe_cap * 2ULL * x.spec.host_slot_bytes;
        uint64_t desired_bytes = 0;
        for (auto& x : w) {
            if (x.total_bytes == 0) continue;
            const int spare = (host_tier_disabled && x.plan.ram_experts == 0) ? 0 : kNcExl3SpareHostSlots;
            x.plan.host_slots = x.plan.ram_experts + spare;
            desired_bytes += (uint64_t)x.plan.host_slots * x.spec.host_slot_bytes;
            x.plan.host_bytes = (uint64_t)x.plan.host_slots * x.spec.host_slot_bytes;
        }
        if (!host_tier_disabled && host_budget_bytes > 0) {
            const uint64_t usable = (host_budget_bytes > out.stage_bytes) ? (host_budget_bytes - out.stage_bytes) : 0ULL;
            if (desired_bytes <= usable) {
                // Every group's desired host slots fit unchanged.
            } else {
                uint64_t used_h = 0;
                for (auto& x : w) {
                    if (x.total_bytes == 0) continue;
                    const uint64_t desired = (uint64_t)x.plan.host_slots * x.spec.host_slot_bytes;
                    const uint64_t slots = desired ? nc_mul_div_u64(usable, desired, desired_bytes) /
                                                         (uint64_t)x.spec.host_slot_bytes : 0;
                    x.plan.host_slots = (int)std::min<uint64_t>((uint64_t)x.plan.host_slots, slots);
                    used_h += (uint64_t)x.plan.host_slots * x.spec.host_slot_bytes;
                }
                bool hp = true;
                while (hp) {
                    hp = false;
                    for (auto& x : w) {
                        if (x.total_bytes == 0 || x.plan.host_slots <= 0) continue;
                        const int desired = x.plan.ram_experts + ((host_tier_disabled && x.plan.ram_experts == 0) ? 0 : kNcExl3SpareHostSlots);
                        if (x.plan.host_slots >= desired) continue;
                        if (used_h + x.spec.host_slot_bytes <= usable) {
                            ++x.plan.host_slots;
                            used_h += x.spec.host_slot_bytes;
                            hp = true;
                        }
                    }
                }
            }
        }
    }
    for (auto& x : w) {
        x.plan.host_bytes = (uint64_t)x.plan.host_slots * (uint64_t)x.spec.host_slot_bytes;
        out.host_bytes += x.plan.host_bytes;
        out.buckets.push_back(x.plan);
    }
    return out;
}

}  // namespace xe2
