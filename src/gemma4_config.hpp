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
    float rms_norm_eps = 1e-6f;
    float final_logit_softcapping = 30.0f;
    bool attention_k_eq_v = true;
    bool enable_moe = true; // false: dense Gemma-4 (one GeGLU MLP per layer, no router / experts)
    uint64_t had_seed = 101;
    std::vector<bool> is_sliding;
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
    c.num_kv_heads_full    = req_int("num_global_key_value_heads");
    c.head_dim_sliding     = req_int("head_dim");
    c.head_dim_full        = req_int("global_head_dim");
    c.sliding_window       = req_int("sliding_window");
    c.intermediate_size    = req_int("intermediate_size");
    c.vocab_size           = req_int("vocab_size");
    c.rms_norm_eps         = (float)tc.at("rms_norm_eps").as_double(1e-6);
    c.final_logit_softcapping = (float)tc.at("final_logit_softcapping").as_double(30.0);
    c.attention_k_eq_v     = tc.at("attention_k_eq_v").as_bool(true);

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

    // Limits of the compiled kernels and the static scratch (d_qkv_ = 9216 cols, d_q_ = 16 x 512, MoE scratch).
    if (c.hidden_size <= 0 || c.hidden_size > 4096 || c.hidden_size % 128 != 0 || c.num_heads != 16 ||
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
    return c;
}

// Split-KV bucket of a decode step whose last row sits at position p: graph_m1_ / graph_verify_ index and the
// (ns_sliding, ns_full) split counts of that step. A verify batch is bit-identical to serial decode only when
// every row maps to the same bucket.
inline int gemma4_decode_bucket(int p) {
    return (p < 128) ? 0 : ((p < 2048) ? 1 : ((p < 8192) ? 2 : ((p < 32768) ? 3 : ((p < 65536) ? 4 : 5))));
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
    for (int l = 0; l < c.num_layers; ++l) {
        const bool sl = c.is_sliding[l];
        const uint64_t D = (uint64_t)(sl ? c.head_dim_sliding : c.head_dim_full);
        const uint64_t Hkv = (uint64_t)(sl ? c.num_kv_heads_sliding : c.num_kv_heads_full);
        const uint64_t kv_mult = (!sl && c.attention_k_eq_v) ? 1 : 2;
        bytes += packed(H, ((uint64_t)c.num_heads + kv_mult * Hkv) * D);
        bytes += packed((uint64_t)c.num_heads * D, H);
        bytes += packed(H, 2 * I) + packed(I, H);
        bytes += 4 * H * 2 + 2 * D * 2 + 2;
    }
    return bytes;
}

} // namespace xe2
