// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// NemotronH DFlash drafter config.json contract (pure host code; tests/test_nemotron_h_dflash_cpu.cpp).
#include "json_mini.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

struct NHDFlashConfig {
    int hidden_size = 0;
    int intermediate_size = 0;
    int num_layers = 0;
    int num_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 0;
    int vocab_size = 0;
    float rms_norm_eps = 1e-6f;
    int mask_token_id = 0;
    bool causal = false;
    std::vector<int> target_layer_ids;
    std::vector<float> inv_freq;      // [head_dim / 2], plain RoPE at rope_theta
    bool yarn_listed = false;         // the config lists YaRN, which is not applied (see the parser)
};

namespace nhdf_detail {
[[noreturn]] inline void nhdf_fail(const std::string& why) {
    throw std::runtime_error("DFlash (NemotronH): " + why + " (fail-closed)");
}
inline int req_int(const JsonVal& o, const char* k) {
    if (!o.has(k) || o.at(k).type != JsonVal::Number) nhdf_fail(std::string("config needs integer ") + k);
    return (int)o.at(k).as_int();
}
inline double req_num(const JsonVal& o, const char* k) {
    if (!o.has(k) || o.at(k).type != JsonVal::Number) nhdf_fail(std::string("config needs number ") + k);
    return o.at(k).as_double();
}
inline bool is_null_or_absent(const JsonVal& o, const char* k) { return !o.has(k) || o.at(k).type == JsonVal::Null; }
inline bool flag(const JsonVal& o, const char* k, bool dflt) {
    if (!o.has(k) || o.at(k).type == JsonVal::Null) return dflt;
    if (o.at(k).type != JsonVal::Bool) nhdf_fail(std::string(k) + " must be a boolean");
    return o.at(k).as_bool();
}
inline std::vector<int> int_list(const JsonVal& v, const char* what) {
    if (v.type != JsonVal::Array) nhdf_fail(std::string(what) + " must be a list of integers");
    std::vector<int> out;
    for (const auto& e : v.arr) {
        if (e.type != JsonVal::Number) nhdf_fail(std::string(what) + " must be a list of integers");
        out.push_back((int)e.as_int());
    }
    return out;
}

} // namespace nhdf_detail

// Parse and validate a drafter config.json; every unsupported field fails closed.
inline NHDFlashConfig parse_nemotron_h_dflash_config(const std::string& text) {
    using namespace nhdf_detail;
    const JsonVal root = JsonParser::parse(text);
    if (root.type != JsonVal::Object) nhdf_fail("config.json is not an object");
    if (!root.has("architectures") || root.at("architectures").type != JsonVal::Array ||
        root.at("architectures").arr.size() != 1 || root.at("architectures").arr[0].as_str() != "DFlashDraftModel") {
        nhdf_fail("architectures must be [\"DFlashDraftModel\"]");
    }
    if (!root.has("model_type") || root.at("model_type").as_str() != "qwen3") nhdf_fail("model_type must be qwen3 (Qwen3 draft layers)");
    if (!root.has("hidden_act") || root.at("hidden_act").as_str() != "silu") nhdf_fail("hidden_act must be silu");
    if (flag(root, "attention_bias", false)) nhdf_fail("attention_bias must be false");
    if (flag(root, "attention_sink_bias", false)) nhdf_fail("attention_sink_bias is not supported");
    if (flag(root, "has_lm_head", false)) nhdf_fail("a drafter lm_head is not supported (has_lm_head must be false: the target head drafts)");
    if (!flag(root, "has_embed_tokens", false)) nhdf_fail("the drafter must ship embed_tokens (has_embed_tokens true)");
    for (const char* k : {"draft_vocab_size", "dspark_fixup_head_type", "dspark_markov_rank", "sliding_window", "rope_scaling"}) {
        if (!is_null_or_absent(root, k)) nhdf_fail(std::string(k) + " must be null");
    }
    if (flag(root, "use_sliding_window", false)) nhdf_fail("sliding-window draft layers are not supported");
    if (flag(root, "dflash_query_causal", false)) nhdf_fail("dflash_query_causal is not supported");
    if (!root.has("dflash_config") || root.at("dflash_config").type != JsonVal::Object) nhdf_fail("config needs dflash_config");
    const JsonVal& dc = root.at("dflash_config");
    const std::set<std::string> dc_keys = {"attention_sink_bias", "causal", "mask_token_id", "target_layer_ids", "use_swa",
                                           "sample_from_anchor"};
    for (const auto& kv : dc.obj) {
        if (!dc_keys.count(kv.first)) nhdf_fail("unknown dflash_config field '" + kv.first + "'");
    }
    if (flag(dc, "attention_sink_bias", false)) nhdf_fail("attention_sink_bias is not supported");
    if (flag(dc, "use_swa", false)) nhdf_fail("use_swa is not supported");
    if (flag(dc, "sample_from_anchor", false) || flag(root, "sample_from_anchor", false)) {
        nhdf_fail("sample_from_anchor is not supported");
    }

    NHDFlashConfig c;
    c.causal = flag(dc, "causal", false);
    c.hidden_size = req_int(root, "hidden_size");
    c.intermediate_size = req_int(root, "intermediate_size");
    c.num_layers = req_int(root, "num_hidden_layers");
    c.num_heads = req_int(root, "num_attention_heads");
    c.num_kv_heads = req_int(root, "num_key_value_heads");
    c.head_dim = req_int(root, "head_dim");
    c.vocab_size = req_int(root, "vocab_size");
    c.rms_norm_eps = (float)req_num(root, "rms_norm_eps");
    c.mask_token_id = req_int(dc, "mask_token_id");
    if (root.has("mask_token_id") && req_int(root, "mask_token_id") != c.mask_token_id) nhdf_fail("mask_token_id disagrees");
    if (!dc.has("target_layer_ids")) nhdf_fail("dflash_config needs target_layer_ids");
    c.target_layer_ids = int_list(dc.at("target_layer_ids"), "target_layer_ids");
    if (root.has("target_layer_ids") && int_list(root.at("target_layer_ids"), "target_layer_ids") != c.target_layer_ids) {
        nhdf_fail("target_layer_ids disagree between dflash_config and the top level");
    }
    if (c.target_layer_ids.empty()) nhdf_fail("target_layer_ids is empty");
    if (root.has("num_aux_layers") && req_int(root, "num_aux_layers") != (int)c.target_layer_ids.size()) {
        nhdf_fail("num_aux_layers != the number of target_layer_ids");
    }
    if (root.has("layer_types")) {
        const JsonVal& lt = root.at("layer_types");
        if (lt.type != JsonVal::Array || (int)lt.arr.size() != c.num_layers) nhdf_fail("layer_types size != num_hidden_layers");
        for (const auto& e : lt.arr) {
            if (e.as_str() != "full_attention") nhdf_fail("layer type '" + e.as_str() + "' is not supported (full_attention only)");
        }
    }
    if (c.head_dim != 128) nhdf_fail("head_dim must be 128");
    if (c.num_heads <= 0 || c.num_kv_heads <= 0 || c.num_heads % c.num_kv_heads != 0 || c.num_heads / c.num_kv_heads > 16) {
        nhdf_fail("unsupported GQA ratio");
    }
    if (c.hidden_size % 128 != 0 || c.intermediate_size % 128 != 0) nhdf_fail("hidden_size and intermediate_size must be multiples of 128");
    if (c.num_layers < 1) nhdf_fail("num_hidden_layers must be >= 1");
    if (c.mask_token_id < 0 || c.mask_token_id >= c.vocab_size) nhdf_fail("mask_token_id outside the vocabulary");

    // RoPE: rope_parameters {rope_type default | yarn} or a top-level rope_theta.
    double theta = 0.0;
    std::string rope_type = "default";
    const JsonVal* rp = (root.has("rope_parameters") && root.at("rope_parameters").type == JsonVal::Object) ? &root.at("rope_parameters") : nullptr;
    if (rp) {
        const std::set<std::string> rp_keys = {"rope_type", "rope_theta", "factor", "original_max_position_embeddings",
                                               "beta_fast", "beta_slow", "truncate", "attention_factor"};
        for (const auto& kv : rp->obj) {
            if (!rp_keys.count(kv.first) && kv.second.type != JsonVal::Null) nhdf_fail("unknown rope_parameters field '" + kv.first + "'");
        }
        theta = req_num(*rp, "rope_theta");
        if (rp->has("rope_type")) rope_type = rp->at("rope_type").as_str();
        if (root.has("rope_theta") && req_num(root, "rope_theta") != theta) nhdf_fail("rope_theta disagrees with rope_parameters");
    } else {
        theta = req_num(root, "rope_theta");
    }
    // Plain RoPE at rope_theta for both listed rope types. The NemotronH DFlash checkpoint lists YaRN (factor 128),
    // but its weights expect plain RoPE: with the YaRN frequencies and attention factor, teacher-forced acceptance
    // falls from 75.9% to 53.8% (and 30.7% to 22.8% on a chat answer); the attention factor alone accounts for most of
    // it. Drafts never change the output (the target verifies every token), so this choice only moves speed.
    if (rope_type == "yarn") {
        if (!(req_num(*rp, "factor") >= 1.0) || req_int(*rp, "original_max_position_embeddings") <= 0) {
            nhdf_fail("invalid YaRN parameters");
        }
        c.yarn_listed = true;
    } else if (rope_type != "default") {
        nhdf_fail("rope_type '" + rope_type + "' is not supported (default or yarn)");
    }
    if (!(theta > 1.0)) nhdf_fail("rope_theta must be > 1");
    const int D = c.head_dim;
    c.inv_freq.resize((size_t)D / 2);
    for (int i = 0; i < D / 2; ++i) c.inv_freq[(size_t)i] = (float)(1.0 / std::pow(theta, (double)(2 * i) / (double)D));
    return c;
}

} // namespace xe2
