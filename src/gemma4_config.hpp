// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Gemma-4 text config: parsing, fail-closed geometry checks and small pure helpers shared by the engine,
// the DFlash drafter and the CPU tests. No Level-Zero dependency.
#include "json_mini.hpp"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

struct Gemma4Config {
    int hidden_size = 2816;
    int num_layers = 30;
    int num_heads = 16;
    int num_kv_heads_sliding = 8;
    int num_kv_heads_full = 2;
    int head_dim_sliding = 256;
    int head_dim_full = 512;
    int sliding_window = 1024;
    int intermediate_size = 2112;
    int moe_intermediate_size = 704;
    int num_experts = 128;
    int top_k = 8;
    int vocab_size = 262144;
    int per_layer_input = 0;
    int num_kv_shared_layers = 0;
    float rms_norm_eps = 1e-6f;
    float final_logit_softcapping = 30.0f;
    bool attention_k_eq_v = true;
    bool enable_moe = true; // false: dense Gemma-4 (one GeGLU MLP per layer, no router / experts)
    uint64_t had_seed = 101;
    std::vector<bool> is_sliding;
    std::vector<int> kv_source;
};

// Parses the Gemma-4 text config (config.json "text_config", or the root for a text-only config) and rejects
// any geometry the compiled kernels and static scratch do not cover.
//   MoE vs dense: "enable_moe_block" (bool) when present, else the presence of a numeric "num_experts".
//   A MoE config must carry numeric num_experts, top_k_experts and moe_intermediate_size; a dense config ignores them.
inline Gemma4Config parse_gemma4_text_config(const JsonVal& tc) {
    auto fail = [](const std::string& why) -> void {
        throw std::runtime_error("Gemma-4 config: " + why + " (fail-closed)");
    };
    auto req_int = [&](const char* k) -> int {
        if (!tc.has(k) || tc.at(k).type != JsonVal::Number) fail(std::string("needs integer ") + k);
        return (int)tc.at(k).as_int();
    };
    Gemma4Config c;
    c.hidden_size          = req_int("hidden_size");
    c.num_layers           = req_int("num_hidden_layers");
    c.num_heads            = req_int("num_attention_heads");
    c.num_kv_heads_sliding = req_int("num_key_value_heads");
    c.attention_k_eq_v     = tc.at("attention_k_eq_v").as_bool(true);
    c.num_kv_heads_full    = !c.attention_k_eq_v && (!tc.has("num_global_key_value_heads") ||
                             tc.at("num_global_key_value_heads").type == JsonVal::Null)
                            ? c.num_kv_heads_sliding : req_int("num_global_key_value_heads");
    c.head_dim_sliding     = req_int("head_dim");
    c.head_dim_full        = req_int("global_head_dim");
    c.sliding_window       = req_int("sliding_window");
    c.intermediate_size    = req_int("intermediate_size");
    c.vocab_size           = req_int("vocab_size");
    c.rms_norm_eps         = (float)tc.at("rms_norm_eps").as_double(1e-6);
    c.final_logit_softcapping = (float)tc.at("final_logit_softcapping").as_double(30.0);
    if (tc.has("hidden_size_per_layer_input")) c.per_layer_input = req_int("hidden_size_per_layer_input");
    if (tc.has("num_kv_shared_layers")) c.num_kv_shared_layers = req_int("num_kv_shared_layers");

    if (tc.has("enable_moe_block") && tc.at("enable_moe_block").type != JsonVal::Null) {
        if (tc.at("enable_moe_block").type != JsonVal::Bool) fail("enable_moe_block must be a bool");
        c.enable_moe = tc.at("enable_moe_block").as_bool();
    } else {
        c.enable_moe = tc.has("num_experts") && tc.at("num_experts").type == JsonVal::Number;
    }
    if (c.enable_moe) {
        c.num_experts           = req_int("num_experts");
        c.top_k                 = req_int("top_k_experts");
        c.moe_intermediate_size = req_int("moe_intermediate_size");
    } else {
        c.num_experts = 0;
        c.top_k = 0;
        c.moe_intermediate_size = 0;
    }

    if (!tc.has("layer_types") || tc.at("layer_types").type != JsonVal::Array) fail("needs layer_types");
    for (const auto& lt : tc.at("layer_types").arr) {
        const std::string s = lt.type == JsonVal::String ? lt.str : std::string();
        if (s != "sliding_attention" && s != "full_attention") fail("unknown layer type '" + s + "'");
        c.is_sliding.push_back(s == "sliding_attention");
    }
    if ((int)c.is_sliding.size() != c.num_layers) fail("layer_types size mismatch with num_hidden_layers");

    const bool e4b = !c.enable_moe && !c.attention_k_eq_v && c.num_heads == 8 && c.hidden_size == 2560 &&
                     c.num_layers == 42 && c.num_kv_heads_sliding == 2 && c.num_kv_heads_full == 2 &&
                     c.per_layer_input == 256 && c.num_kv_shared_layers == 18 && c.vocab_size == 262144 &&
                     tc.has("vocab_size_per_layer_input") && req_int("vocab_size_per_layer_input") == c.vocab_size &&
                     (!tc.has("use_bidirectional_attention") || tc.at("use_bidirectional_attention").type == JsonVal::Null);
    if (!e4b && (c.per_layer_input != 0 || c.num_kv_shared_layers != 0)) {
        fail("per-layer embeddings or shared KV need a supported configuration");
    }
    if (tc.has("use_double_wide_mlp") && tc.at("use_double_wide_mlp").as_bool(false)) fail("double-width MLP is unsupported");

    // Limits of the compiled kernels and the static scratch (d_qkv_ = 9216 cols, d_q_ = 16 x 512, MoE scratch).
    if (c.hidden_size <= 0 || c.hidden_size > 4096 || c.hidden_size % 128 != 0 || (!e4b && c.num_heads != 16) ||
        c.num_kv_heads_sliding <= 0 || c.num_kv_heads_sliding > 8 ||
        c.num_kv_heads_full <= 0 || c.num_kv_heads_full > 8 ||
        c.head_dim_sliding != 256 || c.head_dim_full != 512 ||
        (c.num_heads + 2 * c.num_kv_heads_sliding) * c.head_dim_sliding > 9216 ||
        (c.num_heads + (c.attention_k_eq_v ? 1 : 2) * c.num_kv_heads_full) * c.head_dim_full > 9216 ||
        c.intermediate_size <= 0 || c.intermediate_size > 16384 || c.intermediate_size % 64 != 0 ||
        c.sliding_window <= 0 || c.vocab_size <= 0 ||
        (c.enable_moe && (c.hidden_size > 2816 || c.num_experts <= 0 || c.num_experts > 128 ||
                          c.top_k <= 0 || c.top_k > 8 || c.moe_intermediate_size <= 0 ||
                          c.moe_intermediate_size % 64 != 0))) {
        fail("unsupported geometry for the compiled kernels / static scratch");
    }
    int last_by_type[2] = {-1, -1};
    for (int l = 0; l < c.num_layers; ++l) {
        const int type = c.is_sliding[l] ? 1 : 0;
        if (l < c.num_layers - c.num_kv_shared_layers) last_by_type[type] = l;
        if (last_by_type[type] < 0) fail("shared KV layer has no earlier owner with the same attention type");
        c.kv_source.push_back(last_by_type[type]);
    }
    return c;
}

// quantization_config.json algorithm contract (tools/quantize_gemma4_12b_xebit4.py). No "algorithm": a v1 RTN
// artifact. "gptq_full_h_uncentered": manifest_schema 2 with its recipe, calibration and parity arm. Anything else,
// and any "quality" block whose negative control (NC2) was not rejected, is refused.
inline void gemma4_validate_quant_manifest(const JsonVal& qc) {
    auto fail = [](const std::string& why) { throw std::runtime_error("quantization_config.json: " + why + " (fail-closed)"); };
    if (qc.has("algorithm")) {
        const JsonVal& alg = qc.at("algorithm");
        if (alg.type != JsonVal::String || alg.as_str() != "gptq_full_h_uncentered") fail("unknown quantization algorithm");
        if (!qc.has("manifest_schema") || qc.at("manifest_schema").as_int(-1) != 2) fail("GPTQ needs manifest_schema 2");
        if (!qc.has("algorithm_version") || qc.at("algorithm_version").as_int(-1) != 1) fail("unknown algorithm_version");
        for (const char* k : {"calibration", "parity_arm", "damp_by_proj", "recipe_id", "capture_source"}) {
            if (!qc.has(k)) fail(std::string("GPTQ manifest lacks ") + k);
        }
    } else if (qc.has("manifest_schema")) {
        fail("manifest_schema without algorithm");
    }
    if (qc.has("quality")) {
        const JsonVal& q = qc.at("quality");
        if (!q.has("nc2_rejected") || q.at("nc2_rejected").type != JsonVal::Bool || !q.at("nc2_rejected").as_bool())
            fail("quality gate without a rejected negative control (nc2_rejected)");
    }
}

// Split-KV bucket of a decode step whose last row sits at position p: graph_m1_ / graph_verify_ index and the
// (ns_sliding, ns_full) split counts of that step. A verify batch is bit-identical to serial decode only when
// every row maps to the same bucket.
inline int gemma4_decode_bucket(int p) {
    return (p < 128) ? 0 : ((p < 2048) ? 1 : ((p < 8192) ? 2 : ((p < 32768) ? 3 : ((p < 65536) ? 4 : 5))));
}

struct Gemma4DecodeSplitShape {
    int bucket;
    int ns_sliding;
    int ns_full;
};

// Launch-shape table used by both recorded and immediate decode paths. Sliding attention never needs more
// than 16 splits because its sequence is capped by the sliding window; full attention grows to 128 splits.
inline Gemma4DecodeSplitShape gemma4_decode_split_shape_for_bucket(int bucket) {
    switch (bucket) {
        case 0: return {0, 1, 1};
        case 1: return {1, 16, 8};
        case 2: return {2, 16, 16};
        case 3: return {3, 16, 32};
        case 4: return {4, 16, 64};
        case 5: return {5, 16, 128};
        default: throw std::runtime_error("Gemma-4 decode split-KV bucket out of range");
    }
}

inline Gemma4DecodeSplitShape gemma4_decode_split_shape(int p) {
    return gemma4_decode_split_shape_for_bucket(gemma4_decode_bucket(p));
}

// Rows the target sliding-layer ring buffer holds: the window plus one full prefill chunk (every row of a chunk
// writes its K/V before any row attends) plus slack. A ring smaller than window + max_batch - 1 lets a chunk
// overwrite keys its own first rows still need.
inline int gemma4_sliding_ring_cap(int sliding_window, int max_batch) {
    return sliding_window + max_batch + 64;
}

// Short model label for logs and VRAM budget messages.
inline std::string gemma4_model_label(const Gemma4Config& c) {
    char buf[160];
    if (c.enable_moe) {
        std::snprintf(buf, sizeof(buf), "Gemma-4 MoE (%d layers, H=%d, I=%d, %d experts top-%d, I_moe=%d)",
                      c.num_layers, c.hidden_size, c.intermediate_size, c.num_experts, c.top_k, c.moe_intermediate_size);
    } else {
        std::snprintf(buf, sizeof(buf), "Gemma-4 Dense (%d layers, H=%d, I=%d)",
                      c.num_layers, c.hidden_size, c.intermediate_size);
    }
    return buf;
}

// Device bytes of the dense decoder weights (XeBit4 projections at 0.5 B/param + one I16 group scale per 64
// inputs + FP32 row scale; BF16 norms; tied BF16 embedding). Used by the pre-upload VRAM check.
inline uint64_t gemma4_dense_weight_bytes(const Gemma4Config& c) {
    const uint64_t H = (uint64_t)c.hidden_size, I = (uint64_t)c.intermediate_size;
    auto packed = [](uint64_t K, uint64_t N) { return K * N / 2 + (K / 64) * N * 2 + N * 4; };
    uint64_t bytes = (uint64_t)c.vocab_size * H * 2 + H * 2;
    const uint64_t P = (uint64_t)c.per_layer_input;
    if (P) bytes += (uint64_t)c.vocab_size * c.num_layers * P * 2 + c.num_layers * H * P * 2 + P * 2;
    for (int l = 0; l < c.num_layers; ++l) {
        const bool sl = c.is_sliding[l];
        const uint64_t D = (uint64_t)(sl ? c.head_dim_sliding : c.head_dim_full);
        const uint64_t Hkv = (uint64_t)(sl ? c.num_kv_heads_sliding : c.num_kv_heads_full);
        const bool writes_kv = c.kv_source.empty() || c.kv_source[l] == l;
        const uint64_t kv_mult = !writes_kv ? 0 : ((!sl && c.attention_k_eq_v) ? 1 : 2);
        bytes += packed(H, ((uint64_t)c.num_heads + kv_mult * Hkv) * D);
        bytes += packed((uint64_t)c.num_heads * D, H);
        bytes += packed(H, 2 * I) + packed(I, H);
        bytes += 4 * H * 2 + 2 * D * 2 + 2;
        if (P) bytes += (2 * H * P + H) * 2;
    }
    return bytes;
}

} // namespace xe2
