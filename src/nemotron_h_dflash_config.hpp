// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// NemotronH DFlash drafter config.json contract (pure host code; tests/test_nemotron_h_dflash_cpu.cpp).
#include "json_mini.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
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
    std::vector<float> inv_freq;      // [head_dim / 2]
    float attention_factor = 1.0f;    // YaRN mscale (1 for default RoPE)
    std::string rope_type;            // as listed: default or yarn
    double rope_theta = 0.0;
    double yarn_factor = 0.0;         // yarn only
    int yarn_original_max_pos = 0;    // yarn only
    // DFlash2DraftModel only (dflash2 false: every field below keeps its default and is not used).
    bool dflash2 = false;             // grouped dynamic convolutions + candidate selector, the target's embeddings
    int sliding_window = 0;           // every draft layer: a row sees itself and the sliding_window - 1 positions before it
    int conv_group_size = 0;
    int selector_rank = 0;
    int selector_top_k = 0;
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

// HF _compute_yarn_parameters / vLLM YaRNScalingRotaryEmbedding: inv_freq and the attention factor
// (0.1 ln(factor) + 1, which multiplies cos and sin of both q and k).
inline void nh_dflash_yarn(double theta, int dim, double factor, int original_max_pos, double beta_fast, double beta_slow,
                           bool truncate, std::vector<float>& inv_freq, float& attention_factor) {
    using namespace nhdf_detail;
    if (!(factor >= 1.0) || original_max_pos <= 0 || dim <= 0 || dim % 2 != 0 || !(theta > 1.0)) {
        nhdf_fail("invalid YaRN parameters");
    }
    auto corr_dim = [&](double rot) { return (dim * std::log(original_max_pos / (rot * 2.0 * M_PI))) / (2.0 * std::log(theta)); };
    double low = corr_dim(beta_fast), high = corr_dim(beta_slow);
    if (truncate) {
        low = std::floor(low);
        high = std::ceil(high);
    }
    low = std::max(low, 0.0);
    high = std::min(high, (double)(dim - 1));
    if (low == high) high += 0.001;
    inv_freq.assign((size_t)dim / 2, 0.0f);
    for (int i = 0; i < dim / 2; ++i) {
        const double pos_freq = std::pow(theta, (double)(2 * i) / (double)dim);
        const double extra = 1.0 / pos_freq, inter = 1.0 / (factor * pos_freq);
        const double ramp = std::clamp(((double)i - low) / (high - low), 0.0, 1.0);
        const double extra_w = 1.0 - ramp;
        inv_freq[(size_t)i] = (float)(inter * (1.0 - extra_w) + extra * extra_w);
    }
    attention_factor = (float)(factor <= 1.0 ? 1.0 : 0.1 * std::log(factor) + 1.0);
}

// DFlash2DraftModel config.json (e.g. leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2): sliding-window causal Qwen3
// layers with a grouped two-tap convolution before and after attention and MLP, a rank-256 top-16 candidate selector,
// and the target's own embeddings and lm_head. Only this shape is implemented; everything else fails closed.
inline NHDFlashConfig parse_nemotron_h_dflash2_config(const JsonVal& root) {
    using namespace nhdf_detail;
    if (!root.has("model_type") || root.at("model_type").as_str() != "qwen3") nhdf_fail("model_type must be qwen3 (Qwen3 draft layers)");
    if (!root.has("hidden_act") || root.at("hidden_act").as_str() != "silu") nhdf_fail("hidden_act must be silu");
    for (const char* k : {"attention_bias", "attention_sink_bias", "has_embed_tokens", "has_lm_head", "use_gemma_norm"}) {
        if (flag(root, k, false)) nhdf_fail(std::string("DFlash2: ") + k + " must be false");
    }
    if (!root.has("dflash_config") || root.at("dflash_config").type != JsonVal::Object) nhdf_fail("config needs dflash_config");
    const JsonVal& dc = root.at("dflash_config");
    const std::set<std::string> dc_keys = {"block_size", "target_layer_ids", "num_target_layers", "mask_token_id", "mask_token",
                                           "attention_mode", "conv_kernel_size", "conv_group_size", "selector_rank",
                                           "selector_top_k", "output_multiplier", "final_logit_softcapping", "projector_type",
                                           "attention_sink_bias", "attention_value_scale", "input_embedding_scale"};
    for (const auto& kv : dc.obj) {
        if (!dc_keys.count(kv.first)) nhdf_fail("DFlash2: unknown dflash_config field '" + kv.first + "'");
    }
    for (const char* k : {"final_logit_softcapping", "projector_type", "attention_value_scale"}) {
        if (!is_null_or_absent(dc, k)) nhdf_fail(std::string("DFlash2: ") + k + " must be null");
    }
    if (flag(dc, "attention_sink_bias", false)) nhdf_fail("attention_sink_bias is not supported");
    if (!is_null_or_absent(dc, "attention_mode") && dc.at("attention_mode").as_str() != "gqa") nhdf_fail("DFlash2: attention_mode must be gqa");
    for (const char* k : {"output_multiplier", "input_embedding_scale"}) {
        if (!is_null_or_absent(dc, k) && req_num(dc, k) != 1.0) nhdf_fail(std::string("DFlash2: ") + k + " must be 1");
    }
    NHDFlashConfig c;
    c.dflash2 = true;
    c.causal = flag(root, "is_causal", true);  // the reference default on sliding-window layers
    c.hidden_size = req_int(root, "hidden_size");
    c.intermediate_size = req_int(root, "intermediate_size");
    c.num_layers = req_int(root, "num_hidden_layers");
    c.num_heads = req_int(root, "num_attention_heads");
    c.num_kv_heads = req_int(root, "num_key_value_heads");
    c.head_dim = req_int(root, "head_dim");
    c.vocab_size = req_int(root, "vocab_size");
    c.rms_norm_eps = (float)req_num(root, "rms_norm_eps");
    c.mask_token_id = req_int(dc, "mask_token_id");
    c.sliding_window = req_int(root, "sliding_window");
    c.conv_group_size = req_int(dc, "conv_group_size");
    c.selector_rank = req_int(dc, "selector_rank");
    c.selector_top_k = req_int(dc, "selector_top_k");
    if (!dc.has("target_layer_ids")) nhdf_fail("dflash_config needs target_layer_ids");
    c.target_layer_ids = int_list(dc.at("target_layer_ids"), "target_layer_ids");
    if (c.target_layer_ids.empty()) nhdf_fail("target_layer_ids is empty");
    if (!is_null_or_absent(root, "draft_vocab_size") && req_int(root, "draft_vocab_size") != c.vocab_size) nhdf_fail("DFlash2: draft_vocab_size must equal vocab_size");
    if (req_int(dc, "block_size") != 8) nhdf_fail("DFlash2: block_size must be 8 (anchor + 7 drafts = the 8-row verify)");
    if (req_int(dc, "conv_kernel_size") != 2) nhdf_fail("DFlash2: conv_kernel_size must be 2");
    if (c.selector_rank != 256 || c.selector_top_k != 16) nhdf_fail("DFlash2: the selector must be rank 256, top 16");
    if (c.sliding_window < 16) nhdf_fail("DFlash2: sliding_window is too small");
    if (!root.has("layer_types") || root.at("layer_types").type != JsonVal::Array ||
        (int)root.at("layer_types").arr.size() != c.num_layers) nhdf_fail("layer_types size != num_hidden_layers");
    for (const auto& e : root.at("layer_types").arr) {
        if (e.as_str() != "sliding_attention") nhdf_fail("DFlash2: layer type '" + e.as_str() + "' is not supported (sliding_attention only)");
    }
    if (c.head_dim != 128) nhdf_fail("head_dim must be 128");
    if (c.num_heads <= 0 || c.num_kv_heads <= 0 || c.num_heads % c.num_kv_heads != 0 || c.num_heads / c.num_kv_heads > 16) {
        nhdf_fail("unsupported GQA ratio");
    }
    if (c.hidden_size % 128 != 0 || c.intermediate_size % 128 != 0) nhdf_fail("hidden_size and intermediate_size must be multiples of 128");
    if (c.conv_group_size < 1 || c.hidden_size % c.conv_group_size != 0 || (4 * (c.hidden_size / c.conv_group_size)) % 16 != 0) {
        nhdf_fail("DFlash2: unsupported conv_group_size");
    }
    if (c.num_layers < 1) nhdf_fail("num_hidden_layers must be >= 1");
    if (c.mask_token_id < 0 || c.mask_token_id >= c.vocab_size) nhdf_fail("mask_token_id outside the vocabulary");
    const double theta = req_num(root, "rope_theta");
    for (const char* k : {"rope_parameters", "rope_scaling"}) {
        if (is_null_or_absent(root, k)) continue;
        const JsonVal& rp = root.at(k);
        if (rp.type != JsonVal::Object) nhdf_fail(std::string(k) + " is not an object");
        for (const auto& kv : rp.obj) {
            const bool ok = kv.first == "rope_theta" ? req_num(rp, "rope_theta") == theta
                          : kv.first == "rope_type" ? kv.second.as_str() == "default"
                          : kv.first == "partial_rotary_factor" ? req_num(rp, "partial_rotary_factor") == 1.0
                          : kv.first == "use_fope" ? !flag(rp, "use_fope", false)
                          : kv.second.type == JsonVal::Null;
            if (!ok) nhdf_fail(std::string("DFlash2: unsupported ") + k + " field '" + kv.first + "' (plain RoPE only)");
        }
    }
    c.rope_type = "default";
    c.rope_theta = theta;
    c.inv_freq.resize((size_t)c.head_dim / 2);
    for (int i = 0; i < c.head_dim / 2; ++i) c.inv_freq[(size_t)i] = (float)(1.0 / std::pow(theta, (double)(2 * i) / (double)c.head_dim));
    return c;
}

// Parse and validate a drafter config.json; every unsupported field fails closed.
inline NHDFlashConfig parse_nemotron_h_dflash_config(const std::string& text) {
    using namespace nhdf_detail;
    const JsonVal root = JsonParser::parse(text);
    if (root.type != JsonVal::Object) nhdf_fail("config.json is not an object");
    if (root.has("architectures") && root.at("architectures").type == JsonVal::Array && root.at("architectures").arr.size() == 1 &&
        root.at("architectures").arr[0].as_str() == "DFlash2DraftModel") {
        return parse_nemotron_h_dflash2_config(root);
    }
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
    c.rope_type = rope_type;
    c.rope_theta = theta;
    const int D = c.head_dim;
    if (rope_type == "default") {
        c.inv_freq.resize((size_t)D / 2);
        for (int i = 0; i < D / 2; ++i) c.inv_freq[(size_t)i] = (float)(1.0 / std::pow(theta, (double)(2 * i) / (double)D));
        c.attention_factor = 1.0f;
    } else if (rope_type == "yarn") {
        const double factor = req_num(*rp, "factor");
        const int orig = req_int(*rp, "original_max_position_embeddings");
        c.yarn_factor = factor;
        c.yarn_original_max_pos = orig;
        if (root.has("max_position_embeddings") && std::fabs(req_num(root, "max_position_embeddings") / orig - factor) > 1e-9) {
            nhdf_fail("YaRN factor != max_position_embeddings / original_max_position_embeddings");
        }
        const double bf = is_null_or_absent(*rp, "beta_fast") ? 32.0 : req_num(*rp, "beta_fast");
        const double bs = is_null_or_absent(*rp, "beta_slow") ? 1.0 : req_num(*rp, "beta_slow");
        nh_dflash_yarn(theta, D, factor, orig, bf, bs, flag(*rp, "truncate", true), c.inv_freq, c.attention_factor);
        if (!is_null_or_absent(*rp, "attention_factor")) c.attention_factor = (float)req_num(*rp, "attention_factor");
    } else {
        nhdf_fail("rope_type '" + rope_type + "' is not supported (default or yarn)");
    }
    return c;
}

// Drafter checkpoints whose weights expect plain RoPE although their config lists YaRN. The NVIDIA
// Nemotron-3.5-Lightning-30B-A3B DFlash drafter lists YaRN (factor 128, original 8192, theta 1e4), but with the YaRN
// frequencies and attention factor its teacher-forced acceptance falls from 75.9% to 53.8% (30.7% to 22.8% on a chat
// answer); the attention factor alone accounts for most of it. A checkpoint is matched by its listed YaRN parameters
// and by nh_dflash_norm_fingerprint of its weights; every other drafter keeps its listed RoPE. Drafts never change the
// output (the target verifies every token), so this choice only moves speed.
struct NHDFlashPlainRopeCheckpoint {
    const char* name;
    uint64_t norm_fingerprint;
    double rope_theta, yarn_factor;
    int yarn_original_max_pos;
};
inline constexpr NHDFlashPlainRopeCheckpoint kNhDflashPlainRope[] = {
    {"NVIDIA-Nemotron-3.5-Lightning-30B-A3B DFlash", 0x4b82da465bc56125ull, 10000.0, 128.0, 8192},
};

// FNV-1a 64 over the raw BF16 bytes of hidden_norm.weight, layers.0.self_attn.q_norm.weight and
// layers.0.self_attn.k_norm.weight, in that order. Norm weights stay BF16 in every published packing of a drafter
// (NVFP4 and BF16 alike), so the digest names the trained weights, not the file layout.
inline uint64_t nh_dflash_norm_fingerprint(const std::vector<std::pair<const void*, size_t>>& parts) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (const auto& p : parts) {
        const auto* b = static_cast<const uint8_t*>(p.first);
        for (size_t i = 0; i < p.second; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
    }
    return h;
}

// Switch a matched checkpoint to plain RoPE at rope_theta (attention factor 1). Returns the matched name, or nullptr
// (the listed RoPE stays).
inline const char* nh_dflash_apply_plain_rope_override(NHDFlashConfig& c, uint64_t norm_fingerprint) {
    if (c.rope_type != "yarn") return nullptr;
    for (const auto& k : kNhDflashPlainRope) {
        if (k.norm_fingerprint != norm_fingerprint || k.rope_theta != c.rope_theta || k.yarn_factor != c.yarn_factor ||
            k.yarn_original_max_pos != c.yarn_original_max_pos) {
            continue;
        }
        const int D = c.head_dim;
        c.inv_freq.assign((size_t)D / 2, 0.0f);
        for (int i = 0; i < D / 2; ++i) c.inv_freq[(size_t)i] = (float)(1.0 / std::pow(c.rope_theta, (double)(2 * i) / (double)D));
        c.attention_factor = 1.0f;
        return k.name;
    }
    return nullptr;
}

} // namespace xe2
