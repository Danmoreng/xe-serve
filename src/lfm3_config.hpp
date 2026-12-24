// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Pure CPU LFM3 target + DFlash2 draft config contracts. No Level-Zero dependency:
// tests/test_lfm3_cpu.cpp validates the official checkpoint JSONs and malformed variants.

#include "json_mini.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

struct Lfm3Config {
    int hidden_size = 2048;
    int intermediate_size = 7680;
    int num_layers = 24;
    int num_heads = 16;
    int num_kv_heads = 4;
    int head_dim = 128;
    int vocab_size = 128000;
    float rms_norm_eps = 1e-5f;
    int sliding_window = 256;
    int conv_kernel_size = 7;
    int max_position_embeddings = 262144;
    int bos_token_id = 124894;
    int eos_token_id = 124900;
    int pad_token_id = 124893;
    bool tie_word_embeddings = true;
    std::vector<std::string> layer_types;
    double rope_theta_full = 1000000.0;
    double rope_theta_sliding = 10000.0;
    double partial_rotary_full = 0.5;
    double partial_rotary_sliding = 1.0;
};

struct Lfm3DFlash2Config {
    int hidden_size = 2048;
    int intermediate_size = 6144;
    int num_layers = 5;
    int num_heads = 16;
    int num_kv_heads = 4;
    int head_dim = 128;
    int vocab_size = 128000;
    int max_position_embeddings = 128000;
    float rms_norm_eps = 1e-5f;
    double rope_theta = 1000000.0;
    int block_size = 16;
    int prediction_tokens = 15;
    int verified_anchor_tokens = 1;
    int mask_token_id = 124893;
    int conv_kernel_size = 2;
    int conv_group_size = 16;
    int selector_rank = 256;
    int selector_top_k = 16;
    std::vector<int> target_layer_ids;
};

inline std::vector<std::string> lfm3_expected_layer_types() {
    return {"conv", "conv", "full_attention", "conv", "sliding_attention",
            "conv", "full_attention", "conv", "sliding_attention", "conv",
            "full_attention", "conv", "sliding_attention", "conv", "full_attention",
            "conv", "sliding_attention", "conv", "full_attention", "conv",
            "sliding_attention", "conv", "full_attention", "conv"};
}

namespace detail {

[[noreturn]] inline void lfm3_fail(const std::string& what) {
    throw std::runtime_error("LFM3: " + what + " (fail-closed)");
}

inline void need_obj(const JsonVal& o, const char* what) {
    if (o.type != JsonVal::Object) lfm3_fail(std::string(what) + " must be an object");
}

inline int req_int(const JsonVal& o, const char* k) {
    if (!o.has(k) || o.at(k).type != JsonVal::Number) lfm3_fail(std::string("missing integer ") + k);
    const auto n = o.at(k).req_int(k);
    if (n < 0 || n > INT_MAX) lfm3_fail(std::string(k) + " out of int range");
    return static_cast<int>(n);
}

inline double req_num(const JsonVal& o, const char* k) {
    if (!o.has(k) || o.at(k).type != JsonVal::Number) lfm3_fail(std::string("missing number ") + k);
    return o.at(k).as_double();
}

inline bool req_bool(const JsonVal& o, const char* k) {
    if (!o.has(k) || o.at(k).type != JsonVal::Bool) lfm3_fail(std::string("missing boolean ") + k);
    return o.at(k).as_bool();
}

inline std::string req_str(const JsonVal& o, const char* k) {
    if (!o.has(k) || o.at(k).type != JsonVal::String) lfm3_fail(std::string("missing string ") + k);
    return o.at(k).as_str();
}

inline void need_int(const JsonVal& o, const char* k, int want) {
    const int got = req_int(o, k);
    if (got != want) lfm3_fail(std::string(k) + "=" + std::to_string(got) + " != supported " + std::to_string(want));
}

inline void need_bool(const JsonVal& o, const char* k, bool want) {
    const bool got = req_bool(o, k);
    if (got != want) lfm3_fail(std::string(k) + " must be " + (want ? "true" : "false"));
}

inline void need_str(const JsonVal& o, const char* k, const char* want) {
    const std::string got = req_str(o, k);
    if (got != want) lfm3_fail(std::string(k) + "='" + got + "' != supported '" + want + "'");
}

inline void need_num(const JsonVal& o, const char* k, double want) {
    const double got = req_num(o, k);
    if (got != want) lfm3_fail(std::string(k) + " != supported value");
}

inline void absent_or_null(const JsonVal& o, const char* k) {
    if (o.has(k) && o.at(k).type != JsonVal::Null) lfm3_fail(std::string("unsupported non-null ") + k);
}

inline bool arch_has(const JsonVal& root, const char* want) {
    if (!root.has("architectures") || root.at("architectures").type != JsonVal::Array) return false;
    for (const auto& a : root.at("architectures").arr)
        if (a.type == JsonVal::String && a.as_str() == want) return true;
    return false;
}

inline void compare_flat_to_native(const JsonVal& flat, const JsonVal& native, const char* key) {
    if (!native.has(key)) lfm3_fail(std::string("native_model_kwargs missing ") + key);
    const JsonVal& a = flat.at(key);
    const JsonVal& b = native.at(key);
    if (a.type != b.type) lfm3_fail(std::string("native_model_kwargs.") + key + " type mismatch");
    if (a.type == JsonVal::Number && a.as_double() != b.as_double())
        lfm3_fail(std::string("native_model_kwargs.") + key + " mismatch");
    if (a.type == JsonVal::String && a.as_str() != b.as_str())
        lfm3_fail(std::string("native_model_kwargs.") + key + " mismatch");
}

} // namespace detail

inline Lfm3Config parse_lfm3_config(const JsonVal& root) {
    using namespace detail;
    need_obj(root, "target config root");
    if (!arch_has(root, "Lfm3ForCausalLM")) lfm3_fail("architectures must contain Lfm3ForCausalLM");
    need_str(root, "model_type", "lfm3");
    absent_or_null(root, "quantization_config");
    if (root.has("dtype")) need_str(root, "dtype", "bfloat16");
    if (root.has("torch_dtype")) need_str(root, "torch_dtype", "bfloat16");

    Lfm3Config c;
    c.hidden_size = req_int(root, "hidden_size");
    c.intermediate_size = req_int(root, "intermediate_size");
    c.num_layers = req_int(root, "num_hidden_layers");
    c.num_heads = req_int(root, "num_attention_heads");
    c.num_kv_heads = req_int(root, "num_key_value_heads");
    c.head_dim = req_int(root, "head_dim");
    c.vocab_size = req_int(root, "vocab_size");
    c.rms_norm_eps = (float)req_num(root, "norm_eps");
    c.sliding_window = req_int(root, "sliding_window");
    c.conv_kernel_size = req_int(root, "conv_L_cache");
    c.max_position_embeddings = req_int(root, "max_position_embeddings");
    c.bos_token_id = req_int(root, "bos_token_id");
    c.eos_token_id = req_int(root, "eos_token_id");
    c.pad_token_id = req_int(root, "pad_token_id");
    c.tie_word_embeddings = req_bool(root, "tie_word_embeddings");

    need_int(root, "hidden_size", 2048);
    need_int(root, "intermediate_size", 7680);
    need_int(root, "num_hidden_layers", 24);
    need_int(root, "num_attention_heads", 16);
    need_int(root, "num_key_value_heads", 4);
    need_int(root, "head_dim", 128);
    need_int(root, "vocab_size", 128000);
    need_num(root, "norm_eps", 1e-5);
    need_int(root, "sliding_window", 256);
    need_int(root, "conv_L_cache", 7);
    need_int(root, "max_position_embeddings", 262144);
    need_bool(root, "conv_bias", false);
    need_bool(root, "use_cache", true);
    need_bool(root, "use_sandwich_norm", true);
    need_bool(root, "tie_word_embeddings", true);
    absent_or_null(root, "attention_bias");
    absent_or_null(root, "mlp_bias");

    if (!root.has("layer_types") || root.at("layer_types").type != JsonVal::Array)
        lfm3_fail("missing layer_types array");
    for (const auto& x : root.at("layer_types").arr) {
        if (x.type != JsonVal::String) lfm3_fail("layer_types entries must be strings");
        c.layer_types.push_back(x.as_str());
    }
    if (c.layer_types != lfm3_expected_layer_types()) lfm3_fail("unsupported layer_types cadence");

    if (!root.has("rope_parameters") || root.at("rope_parameters").type != JsonVal::Object)
        lfm3_fail("missing rope_parameters object");
    const JsonVal& rp = root.at("rope_parameters");
    if (!rp.has("full_attention") || rp.at("full_attention").type != JsonVal::Object ||
        !rp.has("sliding_attention") || rp.at("sliding_attention").type != JsonVal::Object)
        lfm3_fail("rope_parameters needs full_attention and sliding_attention objects");
    const JsonVal& rf = rp.at("full_attention");
    const JsonVal& rs = rp.at("sliding_attention");
    need_str(rf, "rope_type", "default");
    need_str(rs, "rope_type", "default");
    c.rope_theta_full = req_num(rf, "rope_theta");
    c.rope_theta_sliding = req_num(rs, "rope_theta");
    c.partial_rotary_full = rf.has("partial_rotary_factor") ? req_num(rf, "partial_rotary_factor") : 1.0;
    c.partial_rotary_sliding = rs.has("partial_rotary_factor") ? req_num(rs, "partial_rotary_factor") : 1.0;
    if (c.rope_theta_full != 1000000.0 || c.rope_theta_sliding != 10000.0 ||
        c.partial_rotary_full != 0.5 || c.partial_rotary_sliding != 1.0) {
        lfm3_fail("unsupported rotary parameters");
    }
    if (c.bos_token_id != 124894 || c.eos_token_id != 124900 || c.pad_token_id != 124893)
        lfm3_fail("unsupported special token ids");
    return c;
}

inline Lfm3Config parse_lfm3_config_json(const std::string& txt) {
    return parse_lfm3_config(JsonParser::parse_document(txt));
}

inline Lfm3DFlash2Config parse_lfm3_dflash2_config(const JsonVal& root, const Lfm3Config& target) {
    using namespace detail;
    need_obj(root, "draft config root");
    if (!arch_has(root, "DFlash2DraftLfm3")) lfm3_fail("draft architectures must contain DFlash2DraftLfm3");
    need_str(root, "model_type", "lfm3_dflash2_draft");
    absent_or_null(root, "quantization_config");
    if (root.has("torch_dtype")) need_str(root, "torch_dtype", "bfloat16");
    if (root.has("dtype")) need_str(root, "dtype", "bfloat16");

    Lfm3DFlash2Config c;
    c.hidden_size = req_int(root, "hidden_size");
    c.intermediate_size = req_int(root, "intermediate_size");
    c.num_layers = req_int(root, "num_hidden_layers");
    c.num_heads = req_int(root, "num_attention_heads");
    c.num_kv_heads = req_int(root, "num_key_value_heads");
    c.head_dim = req_int(root, "head_dim");
    c.vocab_size = req_int(root, "vocab_size");
    c.max_position_embeddings = req_int(root, "max_position_embeddings");
    c.rms_norm_eps = (float)req_num(root, "norm_eps");
    c.rope_theta = req_num(root, "rope_theta");
    c.block_size = req_int(root, "block_size");
    c.prediction_tokens = req_int(root, "prediction_tokens");
    c.verified_anchor_tokens = req_int(root, "verified_anchor_tokens");
    c.conv_kernel_size = req_int(root, "conv_kernel_size");
    c.conv_group_size = req_int(root, "conv_group_size");
    c.selector_rank = req_int(root, "selector_rank");
    c.selector_top_k = req_int(root, "selector_top_k");
    c.mask_token_id = target.pad_token_id;

    if (!root.has("target_layer_ids") || root.at("target_layer_ids").type != JsonVal::Array)
        lfm3_fail("draft missing target_layer_ids");
    for (const auto& x : root.at("target_layer_ids").arr) {
        if (x.type != JsonVal::Number) lfm3_fail("target_layer_ids entries must be integers");
        const auto n = x.req_int("target_layer_ids entry");
        if (n < 0 || n > INT_MAX) lfm3_fail("target_layer_ids entry out of int range");
        c.target_layer_ids.push_back(static_cast<int>(n));
    }
    const std::vector<int> want_taps{2, 6, 10, 18, 22};
    if (c.target_layer_ids != want_taps) lfm3_fail("unsupported target_layer_ids");

    need_int(root, "hidden_size", 2048);
    need_int(root, "intermediate_size", 6144);
    need_int(root, "num_hidden_layers", 5);
    need_int(root, "num_attention_heads", 16);
    need_int(root, "num_key_value_heads", 4);
    need_int(root, "head_dim", 128);
    need_int(root, "vocab_size", 128000);
    need_int(root, "max_position_embeddings", 128000);
    need_num(root, "norm_eps", 1e-5);
    need_num(root, "rope_theta", 1000000.0);
    need_int(root, "block_size", 16);
    need_int(root, "prediction_tokens", 15);
    need_int(root, "verified_anchor_tokens", 1);
    need_int(root, "conv_kernel_size", 2);
    need_int(root, "conv_group_size", 16);
    need_int(root, "selector_rank", 256);
    need_int(root, "selector_top_k", 16);
    need_bool(root, "rope_is_neox_style", false);
    need_int(root, "trained_context_length", 32768);
    need_str(root, "target_model", "LiquidAI/LFM3-1.7B");
    need_str(root, "checkpoint_format", "native DFlash2 parameter names; target token embeddings and output head shared at runtime");

    if (c.hidden_size != target.hidden_size || c.vocab_size != target.vocab_size)
        lfm3_fail("draft hidden/vocab geometry does not match target");
    for (int id : c.target_layer_ids)
        if (id < 0 || id >= target.num_layers) lfm3_fail("target_layer_ids out of target range");

    if (!root.has("native_model_kwargs") || root.at("native_model_kwargs").type != JsonVal::Object)
        lfm3_fail("missing native_model_kwargs object");
    const JsonVal& nk = root.at("native_model_kwargs");
    static constexpr const char* kMirror[] = {
        "hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim", "intermediate_size",
        "num_hidden_layers", "block_size", "max_position_embeddings", "rope_theta", "norm_eps",
        "conv_kernel_size", "conv_group_size", "selector_rank", "selector_top_k", "vocab_size"};
    for (const char* key : kMirror) compare_flat_to_native(root, nk, key);
    if (!nk.has("target_layer_ids") || nk.at("target_layer_ids").type != JsonVal::Array ||
        nk.at("target_layer_ids").arr.size() != c.target_layer_ids.size()) {
        lfm3_fail("native_model_kwargs.target_layer_ids mismatch");
    }
    for (size_t i = 0; i < c.target_layer_ids.size(); ++i) {
        const JsonVal& x = nk.at("target_layer_ids").arr[i];
        if (x.type != JsonVal::Number) lfm3_fail("native_model_kwargs.target_layer_ids mismatch");
        const auto n = x.req_int("native_model_kwargs.target_layer_ids entry");
        if (n < 0 || n > INT_MAX || static_cast<int>(n) != c.target_layer_ids[i])
            lfm3_fail("native_model_kwargs.target_layer_ids mismatch");
    }
    return c;
}

inline Lfm3DFlash2Config parse_lfm3_dflash2_config_json(const std::string& txt, const Lfm3Config& target) {
    return parse_lfm3_dflash2_config(JsonParser::parse_document(txt), target);
}

// Reference implementation of the rollback-safe short-conv ring rule used by kernels/lfm3_ops.cl.
// The ring keeps positions modulo 32. While evaluating rows [pos0, pos0+M), history slots before pos0 are read
// from the committed state and current rows are read from the gated projection. Only the trailing min(32,M)
// rows are written back, so rejected speculative tails never need an explicit rollback pass.
inline float lfm3_conv_ring_source(int tp, int pos0, int row, int channel, int H,
                                   const float* committed_state_bf16_as_f32,
                                   const float* gated_rows_bf16_as_f32) {
    if (tp < 0) return 0.0f;
    if (tp < pos0) return committed_state_bf16_as_f32[(size_t)(tp & 31) * H + channel];
    const int r = tp - pos0;
    if (r < 0 || r >= row + 1) return 0.0f;
    return gated_rows_bf16_as_f32[(size_t)r * H + channel];
}

inline bool lfm3_conv_ring_write_row(int row, int M) {
    return row >= 0 && row < M && row >= M - 32;
}

// Deterministic DFlash2 chain selector. unary is the row-local top-k score; pred/succ are BF16 values converted
// to FP32 by the caller. Ties choose the lowest candidate id because comparisons are strict.
inline int lfm3_select_next_candidate(int prev_id, int row,
                                      std::span<const int> cand_ids,
                                      std::span<const float> unary,
                                      const uint16_t* pred_cb,
                                      const uint16_t* succ_cb,
                                      const uint16_t* projection,
                                      int rank, int vocab, int projection_rows,
                                      float (*bf16_to_f32)(uint16_t)) {
    if (prev_id < 0 || prev_id >= vocab) throw std::invalid_argument("LFM3 selector previous token out of range");
    if (row < 0 || row >= projection_rows) throw std::invalid_argument("LFM3 selector row out of range");
    if (rank <= 0 || vocab <= 0) throw std::invalid_argument("LFM3 selector geometry out of range");
    if (cand_ids.empty() || cand_ids.size() != unary.size()) {
        throw std::invalid_argument("LFM3 selector candidate/unary count mismatch");
    }
    int best_id = -1;
    float best_score = -INFINITY;
    for (size_t ci = 0; ci < cand_ids.size(); ++ci) {
        const int cand = cand_ids[ci];
        if (cand < 0 || cand >= vocab) continue;
        float edge = 0.0f;
        for (int r = 0; r < rank; ++r) {
            edge += bf16_to_f32(pred_cb[(size_t)prev_id * rank + r]) *
                    bf16_to_f32(projection[(size_t)row * rank + r]) *
                    bf16_to_f32(succ_cb[(size_t)cand * rank + r]);
        }
        const float score = unary[ci] + edge;
        if (score > best_score) {
            best_score = score;
            best_id = cand;
        }
    }
    return best_id;
}

} // namespace xe2
