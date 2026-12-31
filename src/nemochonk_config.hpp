// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// NemoChonk / Mistral 5 configuration, hybrid layer-pattern parser, and fail-closed schema validator.
// Pure C++20, free of Level-Zero dependencies so every contract is verified in CPU unit tests.

#include "json_mini.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace xe2 {

enum class NemoChonkFfnKind : uint8_t {
    None = 0,
    Dense = 1,
    ShortcutMoe = 2,
};

struct NemoChonkBlockSpec {
    int block_idx = 0;
    int mixer_sublayer = 0;   // index into checkpoint `layers.<N>.*` for mixer (and ShortcutMoe weights)
    int ffn_sublayer = -1;    // index into checkpoint `layers.<N>.*` for FFN (`mixer_sublayer` for ShortcutMoe, separate for Dense, -1 for None)
    bool is_gdp = true;       // true = Gated DeltaProduct ('M'), false = DSA Sparse MQA ('*')
    NemoChonkFfnKind ffn = NemoChonkFfnKind::None;
    bool has_indexer = false; // true for DSA blocks with their own indexer ("full")
    int gdp_idx = -1;         // 0..num_gdp-1 if is_gdp
    int dsa_idx = -1;         // 0..num_dsa-1 if !is_gdp
    int moe_idx = -1;         // 0..num_moe-1 if ffn == ShortcutMoe
};

struct NemoChonkTensorInfo {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t nbytes = 0;
};

struct NemoChonkSchemaReport {
    size_t required_tensors = 0;
    size_t mxfp4_expert_tensors = 0;
    size_t bf16_linear_tensors = 0;
    size_t fp8_qscale_tensors = 0;
    size_t kroq_linear_tensors = 0;
    size_t kroq_expert_tensors = 0;
    uint64_t text_bytes = 0;
    uint64_t mtp_bytes = 0;
    bool has_mtp = false;
};

struct NemoChonkKroqGeometry {
    int num_blocks = 40;
    int num_gdp_layers = 32;
    int num_dsa_layers = 8;
    int num_moe_layers = 28;
    int num_dense_ffn_layers = 4;
    int dim = 3072;
    int hidden_dim = 12288;
    int expert_latent_dim = 768;
    int expert_hidden_dim = 4096;
    int num_experts = 512;
    int num_experts_per_tok = 10;
    int n_heads = 16;
    int n_kv_heads = 1;
    int head_dim = 256;
    int vocab_size = 262144;
    int gdp_n_qk_heads = 24;
    int gdp_n_v_heads = 24;
    int gdp_qk_head_dim = 128;
    int gdp_v_head_dim = 64;
    int gdp_num_householder = 3;
};

inline constexpr NemoChonkKroqGeometry nc_kroq_nano_95b_geometry() noexcept {
    return NemoChonkKroqGeometry{};
}

struct NcKroqColSlice {
    int col_begin = 0;
    int col_count = 0;
};

// Tile-aligned (256-col) ColK sharding for KroQ linear projections under TP=1/2.
// Splits full_K / 256 tiles across ranks (e.g. K=768 -> rank 0 gets [0, 512), rank 1 gets [512, 768)).
inline NcKroqColSlice nc_kroq_tp_col_k_slice(int full_K, int rank, int tp_size) {
    if (tp_size <= 1) return {0, full_K};
    if (rank < 0 || rank >= tp_size)
        throw std::runtime_error("NemoChonk KroQ ColK shard: rank out of range");
    if (full_K <= 0 || (full_K % 256) != 0)
        throw std::runtime_error("NemoChonk KroQ ColK shard: full_K must be a positive multiple of 256");
    const int total_tiles = full_K / 256;
    if (total_tiles < tp_size)
        throw std::runtime_error("NemoChonk KroQ ColK shard: fewer 256-col tiles than tp_size");
    const int base = total_tiles / tp_size;
    const int rem = total_tiles % tp_size;
    const int begin_tiles = rank * base + std::min(rank, rem);
    const int count_tiles = base + (rank < rem ? 1 : 0);
    return {begin_tiles * 256, count_tiles * 256};
}

struct NemoChonkConfig {
    // Core dimensions
    int dim = 0;
    int n_sublayers = 0;
    int head_dim = 0;
    int hidden_dim = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    float norm_eps = 1e-5f;
    int vocab_size = 0;
    bool tied_embeddings = false;
    int max_position_embeddings = 0;
    bool unemb_logits_in_fp32 = true;
    std::string nope;
    std::string ffn_type;
    float squared_relu_tanh_clamp_scale = 16.0f;

    // Hybrid pattern & decoded blocks
    std::string hybrid_layer_pattern;
    std::vector<NemoChonkBlockSpec> blocks;
    int num_gdp_layers = 0;
    int num_dsa_layers = 0;
    int num_moe_layers = 0;
    int num_dense_ffn_layers = 0;

    // Gated DeltaProduct (GDP)
    int gdp_n_qk_heads = 0;
    int gdp_n_v_heads = 0;
    int gdp_qk_head_dim = 0;
    int gdp_v_head_dim = 0;
    int gdp_conv_kernel = 0;
    int gdp_num_householder = 0;
    std::string gdp_output_gate;
    std::string gdp_decay_activation;
    bool gdp_has_decay_lower_bound = false;
    float gdp_decay_lower_bound = 0.0f;

    // Wide Residual
    int num_residuals = 0;
    bool wide_embedding = false;
    float wide_residual_max_forget = 0.1f;

    // DSA Sparse Attention
    int dsa_topk = 0;
    int dsa_n_heads = 0;
    int dsa_head_dim = 0;
    int dsa_rope_head_dim = 0;
    bool dsa_match_nope = false;
    float dsa_norm_eps = 1e-6f;
    bool dsa_fp8_indexer = true;
    bool dsa_fp8_kv_cache = true;
    std::vector<std::string> dsa_sharing;

    // Shortcut Latent MoE
    int num_experts = 0;
    int num_experts_per_tok = 0;
    int num_shared_experts = 0;
    int expert_latent_dim = 0;
    bool expert_latent_rms_norm = true;
    bool shortcut_moe_pos1 = true;
    int expert_hidden_dim = 0;
    float routed_scale = 1.0f;
    std::string renorm_strategy;
    bool use_load_balancing_bias = true;
    bool router_bias_on_logits = false; // true = "logit" (Flash), false = "score" (Nano)
    std::string experts_fake_quant;
    bool packed_mxfp4_routed_experts = false;
    bool exl3_mul1 = false;
    bool consolidated_exl3 = false;  // params.json + native sublayer keys instead of HF block keys
    bool kroq_v1 = false;   // KroQ / XeFITQ v4.1 checkpoint (canonical KRQ1/KRZ1 or legacy XEV4/XEZ4)

    // Optional FP8 quantization metadata (present on Nano, absent on Flash)
    bool has_fp8_qscales_config = false;
    int fp8_block_out = 1;
    int fp8_block_in = 32;

    // Built-in Depth-K MoE MTP
    bool has_mtp = false;
    int mtp_n_layers = 0;
    int mtp_depth = 0;
    bool mtp_is_moe = false;
    bool mtp_shortcut_moe = false;
    std::string mtp_norm_strategy;
    int mtp_dsa_topk = 0;
    int mtp_dsa_n_heads = 0;
    int mtp_dsa_head_dim = 0;
    float mtp_dsa_norm_eps = 1e-6f;
    bool mtp_dsa_fp8_indexer = true;
    bool mtp_dsa_fp8_kv_cache = false;

    int num_blocks() const { return (int)blocks.size(); }
    int gdp_q_dim() const { return gdp_n_qk_heads * gdp_qk_head_dim; }
    int gdp_k_dim() const { return gdp_n_qk_heads * gdp_num_householder * gdp_qk_head_dim; }
    int gdp_v_dim() const { return gdp_n_v_heads * gdp_num_householder * gdp_v_head_dim; }
    int gdp_out_dim() const { return gdp_n_v_heads * gdp_v_head_dim; }
    int gdp_conv_channels() const { return gdp_q_dim() + gdp_k_dim() + gdp_v_dim(); }

    static bool is_nemochonk_params_json(const std::string& json_text) {
        JsonVal j;
        if (!JsonParser::try_parse_strict(json_text, j) || j.type != JsonVal::Object) return false;
        return j.has("hybrid_layer_pattern") && j.has("gdp") && j.has("residual") &&
               j.at("residual").type == JsonVal::Object && j.at("residual").has("wide_residual");
    }

    static bool is_consolidated_exl3(const JsonVal& j) {
        if (!j.has("quantization_config") || j.at("quantization_config").type != JsonVal::Object) return false;
        const auto& q = j.at("quantization_config");
        if (!q.has("quant_method") || q.at("quant_method").type != JsonVal::String || q.at("quant_method").str != "exl3")
            return false;
        // A missing model-wide codebook is fine: each projection must carry a valid .mul1 marker.
        if (q.has("codebook") && (q.at("codebook").type != JsonVal::String || q.at("codebook").str != "mul1"))
            throw std::runtime_error("NemoChonk: consolidated EXL3 requires the mul1 codebook");
        return true;
    }

    // Transformers EXL3 conversions use config.json and per-block tensor names.
    static bool is_hf_exl3_json(const std::string& json_text) {
        JsonVal j;
        if (!JsonParser::try_parse_strict(json_text, j) || j.type != JsonVal::Object) return false;
        return is_hf_exl3_config(j);
    }

    static bool is_hf_exl3_config(const JsonVal& j) {
        return j.has("model_type") && j.at("model_type").type == JsonVal::String && j.at("model_type").str == "nemochonk" &&
               j.has("text_config") && j.has("quantization_config") &&
               j.at("quantization_config").type == JsonVal::Object && j.at("quantization_config").has("quant_method") &&
               j.at("quantization_config").at("quant_method").type == JsonVal::String &&
               j.at("quantization_config").at("quant_method").str == "exl3";
    }

    static std::string read_text(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs) return {};
        return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    }

    static bool is_nemochonk_dir(const std::string& model_dir) {
        std::ifstream ifs(model_dir + "/params.json");
        if (!ifs) return is_hf_exl3_json(read_text(model_dir + "/config.json"));
        std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        return is_nemochonk_params_json(txt);
    }

    static NemoChonkConfig from_dir(const std::string& model_dir) {
        if (std::ifstream(model_dir + "/params.json")) return from_file(model_dir + "/params.json");
        return from_hf_exl3_text(read_text(model_dir + "/config.json"));
    }

    // Hugging Face config.json of an EXL3 conversion. Values the HF config does not carry are fixed by the reference
    // implementation (NoPE, Mamba2-style output gate, softplus decay, sigmoid scores renormalised over the top-k).
    static NemoChonkConfig from_hf_exl3_text(const std::string& json_text) {
        if (!is_hf_exl3_json(json_text)) throw std::runtime_error("NemoChonk: neither params.json nor an EXL3 config.json");
        JsonVal root;
        (void)JsonParser::try_parse_strict(json_text, root);
        if (!root.at("quantization_config").has("codebook") || root.at("quantization_config").at("codebook").type != JsonVal::String ||
            root.at("quantization_config").at("codebook").str != "mul1") {
            throw std::runtime_error("NemoChonk: only the EXL3 mul1 codebook is supported");
        }
        const JsonVal& t = root.at("text_config");
        auto num = [&](const char* k) -> double {
            if (!t.has(k) || t.at(k).type != JsonVal::Number)
                throw std::runtime_error(std::string("NemoChonk: config.json text_config lacks numeric '") + k + "'");
            return t.at(k).num;
        };
        auto i = [&](const char* k) { return (int)num(k); };
        auto f = [&](const char* k) { return (float)num(k); };
        auto b = [&](const char* k) -> bool {
            if (!t.has(k) || t.at(k).type != JsonVal::Bool)
                throw std::runtime_error(std::string("NemoChonk: config.json text_config lacks bool '") + k + "'");
            return t.at(k).b;
        };
        auto s = [&](const char* k) -> std::string {
            if (!t.has(k) || t.at(k).type != JsonVal::String)
                throw std::runtime_error(std::string("NemoChonk: config.json text_config lacks string '") + k + "'");
            return t.at(k).str;
        };
        NemoChonkConfig c;
        c.exl3_mul1 = true;
        c.dim = i("hidden_size");
        c.hybrid_layer_pattern = s("hybrid_layer_pattern");
        c.n_sublayers = (int)c.hybrid_layer_pattern.size();
        c.head_dim = i("head_dim");
        c.hidden_dim = i("intermediate_size");
        c.n_heads = i("num_attention_heads");
        c.n_kv_heads = i("num_key_value_heads");
        c.norm_eps = f("rms_norm_eps");
        c.vocab_size = i("vocab_size");
        c.tied_embeddings = b("tie_word_embeddings");
        c.max_position_embeddings = i("max_position_embeddings");
        c.unemb_logits_in_fp32 = b("unemb_logits_in_fp32");
        c.nope = "nope";
        c.ffn_type = s("ffn_type");
        c.squared_relu_tanh_clamp_scale = f("squared_relu_tanh_clamp_scale");
        c.gdp_n_qk_heads = i("gdp_n_qk_heads");
        c.gdp_n_v_heads = i("gdp_n_v_heads");
        c.gdp_qk_head_dim = i("gdp_qk_head_dim");
        c.gdp_v_head_dim = i("gdp_v_head_dim");
        c.gdp_conv_kernel = i("gdp_conv_kernel_size");
        c.gdp_num_householder = i("gdp_num_householder");
        c.gdp_output_gate = "mamba2";
        c.gdp_decay_activation = "softplus";
        if (t.has("gdp_decay_lower_bound") && t.at("gdp_decay_lower_bound").type == JsonVal::Number) {
            c.gdp_has_decay_lower_bound = true;
            c.gdp_decay_lower_bound = f("gdp_decay_lower_bound");
        }
        c.num_residuals = i("wide_residual_num_streams");
        c.wide_residual_max_forget = f("wide_residual_max_forget");
        c.dsa_topk = i("dsa_topk");
        c.dsa_n_heads = i("dsa_n_heads");
        c.dsa_head_dim = i("dsa_head_dim");
        c.dsa_match_nope = true;
        c.dsa_norm_eps = f("dsa_norm_eps");
        c.num_experts = i("moe_num_experts");
        c.num_experts_per_tok = i("moe_num_experts_per_tok");
        c.num_shared_experts = i("moe_num_shared_experts");
        c.expert_latent_dim = i("moe_expert_latent_dim");
        c.expert_latent_rms_norm = b("moe_expert_latent_rms_norm");
        c.shortcut_moe_pos1 = b("moe_shortcut_pos1");
        c.expert_hidden_dim = i("moe_expert_hidden_dim");
        c.routed_scale = f("moe_routed_scale");
        c.renorm_strategy = "NORMALIZED_SIGMOID";
        const std::string bias_space = s("moe_router_bias_space");
        if (bias_space != "logit" && bias_space != "score")
            throw std::runtime_error("NemoChonk: unsupported moe_router_bias_space '" + bias_space + "'");
        c.router_bias_on_logits = (bias_space == "logit");
        c.experts_fake_quant = "exl3";
        c.mtp_n_layers = i("mtp_num_hidden_layers");
        c.mtp_depth = i("mtp_depth");
        c.has_mtp = (c.mtp_n_layers > 0 && c.mtp_depth > 0);
        c.mtp_is_moe = b("mtp_is_moe");
        c.mtp_shortcut_moe = b("mtp_shortcut_moe");
        c.mtp_norm_strategy = s("mtp_norm_strategy");
        c.mtp_dsa_topk = i("mtp_dsa_topk");
        c.mtp_dsa_n_heads = i("mtp_dsa_n_heads");
        c.mtp_dsa_head_dim = i("mtp_dsa_head_dim");
        c.mtp_dsa_norm_eps = f("mtp_dsa_norm_eps");
        c.parse_blocks();
        c.validate();
        return c;
    }

    static NemoChonkConfig from_file(const std::string& params_json_path) {
        std::ifstream ifs(params_json_path);
        if (!ifs) throw std::runtime_error("NemoChonk: failed to open " + params_json_path);
        std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        return from_json_text(txt);
    }

    static NemoChonkConfig from_json_text(const std::string& json_text) {
        JsonVal j;
        if (!JsonParser::try_parse_strict(json_text, j) || j.type != JsonVal::Object) {
            throw std::runtime_error("NemoChonk: malformed params.json");
        }
        auto req_int = [&](const JsonVal& o, const char* k) -> int {
            if (!o.has(k) || o.at(k).type != JsonVal::Number)
                throw std::runtime_error(std::string("NemoChonk: missing integer field '") + k + "'");
            return (int)o.at(k).as_int();
        };
        auto req_float = [&](const JsonVal& o, const char* k) -> float {
            if (!o.has(k) || o.at(k).type != JsonVal::Number)
                throw std::runtime_error(std::string("NemoChonk: missing numeric field '") + k + "'");
            return (float)o.at(k).num;
        };
        auto req_str = [&](const JsonVal& o, const char* k) -> std::string {
            if (!o.has(k) || o.at(k).type != JsonVal::String)
                throw std::runtime_error(std::string("NemoChonk: missing string field '") + k + "'");
            return o.at(k).str;
        };
        auto opt_bool = [&](const JsonVal& o, const char* k, bool def) -> bool {
            if (!o.has(k) || o.at(k).type == JsonVal::Null) return def;
            if (o.at(k).type != JsonVal::Bool)
                throw std::runtime_error(std::string("NemoChonk: expected bool for '") + k + "'");
            return o.at(k).b;
        };

        NemoChonkConfig c;
        c.dim = req_int(j, "dim");
        c.n_sublayers = req_int(j, "n_layers");
        c.head_dim = req_int(j, "head_dim");
        c.hidden_dim = req_int(j, "hidden_dim");
        c.n_heads = req_int(j, "n_heads");
        c.n_kv_heads = req_int(j, "n_kv_heads");
        c.norm_eps = req_float(j, "norm_eps");
        c.vocab_size = req_int(j, "vocab_size");
        c.tied_embeddings = opt_bool(j, "tied_embeddings", false);
        c.max_position_embeddings = req_int(j, "max_position_embeddings");
        c.unemb_logits_in_fp32 = opt_bool(j, "unemb_logits_in_fp32", true);
        c.nope = req_str(j, "nope");
        c.ffn_type = req_str(j, "ffn_type");
        c.squared_relu_tanh_clamp_scale = req_float(j, "squared_relu_tanh_clamp_scale");
        c.hybrid_layer_pattern = req_str(j, "hybrid_layer_pattern");

        if (!j.has("gdp") || j.at("gdp").type != JsonVal::Object)
            throw std::runtime_error("NemoChonk: missing 'gdp' object");
        const auto& gdp = j.at("gdp");
        c.gdp_n_qk_heads = req_int(gdp, "n_qk_heads");
        c.gdp_n_v_heads = req_int(gdp, "n_v_heads");
        c.gdp_qk_head_dim = req_int(gdp, "qk_head_dim");
        c.gdp_v_head_dim = req_int(gdp, "v_head_dim");
        c.gdp_conv_kernel = req_int(gdp, "conv_kernel_size");
        c.gdp_num_householder = req_int(gdp, "num_householder");
        c.gdp_output_gate = req_str(gdp, "output_gate");
        if (!gdp.has("decay") || gdp.at("decay").type != JsonVal::Object)
            throw std::runtime_error("NemoChonk: missing 'gdp.decay' object");
        const auto& dec = gdp.at("decay");
        c.gdp_decay_activation = req_str(dec, "activation");
        if (dec.has("lower_bound") && dec.at("lower_bound").type == JsonVal::Number) {
            c.gdp_has_decay_lower_bound = true;
            c.gdp_decay_lower_bound = (float)dec.at("lower_bound").num;
        }

        if (!j.has("residual") || j.at("residual").type != JsonVal::Object ||
            !j.at("residual").has("wide_residual") || j.at("residual").at("wide_residual").type != JsonVal::Object)
            throw std::runtime_error("NemoChonk: missing 'residual.wide_residual' object");
        const auto& wr = j.at("residual").at("wide_residual");
        c.num_residuals = req_int(wr, "num_residuals");
        c.wide_embedding = opt_bool(wr, "wide_embedding", false);
        if (wr.has("retention") && wr.at("retention").type == JsonVal::Object &&
            wr.at("retention").has("max_forget") && wr.at("retention").at("max_forget").type == JsonVal::Number) {
            c.wide_residual_max_forget = (float)wr.at("retention").at("max_forget").num;
        }

        if (!j.has("dsa") || j.at("dsa").type != JsonVal::Object)
            throw std::runtime_error("NemoChonk: missing 'dsa' object");
        const auto& dsa = j.at("dsa");
        c.dsa_topk = req_int(dsa, "topk");
        c.dsa_n_heads = req_int(dsa, "n_heads");
        c.dsa_head_dim = req_int(dsa, "head_dim");
        c.dsa_rope_head_dim = dsa.has("rope_head_dim") && dsa.at("rope_head_dim").type == JsonVal::Number
                                  ? (int)dsa.at("rope_head_dim").as_int() : 0;
        c.dsa_match_nope = opt_bool(dsa, "match_nope", true);
        c.dsa_norm_eps = dsa.has("norm_eps") && dsa.at("norm_eps").type == JsonVal::Number
                             ? (float)dsa.at("norm_eps").num : 1e-6f;
        c.dsa_fp8_indexer = opt_bool(dsa, "fp8_indexer", true);
        c.dsa_fp8_kv_cache = opt_bool(dsa, "fp8_kv_cache", true);
        if (dsa.has("sharing") && dsa.at("sharing").type == JsonVal::String) {
            const std::string& sh = dsa.at("sharing").str;
            size_t pos = 0;
            while (pos <= sh.size()) {
                size_t comma = sh.find(',', pos);
                c.dsa_sharing.push_back(comma == std::string::npos ? sh.substr(pos) : sh.substr(pos, comma - pos));
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        }

        if (!j.has("moe") || j.at("moe").type != JsonVal::Object)
            throw std::runtime_error("NemoChonk: missing 'moe' object");
        const auto& moe = j.at("moe");
        c.num_experts = req_int(moe, "num_experts");
        c.num_experts_per_tok = req_int(moe, "num_experts_per_tok");
        c.num_shared_experts = req_int(moe, "num_shared_experts");
        c.expert_latent_dim = req_int(moe, "expert_latent_dim");
        c.expert_latent_rms_norm = opt_bool(moe, "expert_latent_rms_norm", true);
        c.shortcut_moe_pos1 = opt_bool(moe, "shortcut_moe_pos1", true);
        c.expert_hidden_dim = req_int(moe, "expert_hidden_dim");
        c.routed_scale = req_float(moe, "routed_scale");
        c.renorm_strategy = req_str(moe, "renorm_strategy");
        c.use_load_balancing_bias = opt_bool(moe, "use_load_balancing_bias", true);
        const std::string bias_space = req_str(moe, "router_bias_space");
        if (bias_space == "logit") c.router_bias_on_logits = true;
        else if (bias_space == "score") c.router_bias_on_logits = false;
        else throw std::runtime_error("NemoChonk: unsupported router_bias_space '" + bias_space + "'");
        c.experts_fake_quant = req_str(moe, "experts_fake_quant");
        if (is_consolidated_exl3(j)) {
            if (opt_bool(j, "nemochonk_gdp_reordered", false))
                throw std::runtime_error("NemoChonk: reordered GDP tensors are not supported for consolidated EXL3");
            c.exl3_mul1 = c.consolidated_exl3 = true;
        }

        if (j.has("converted") && j.at("converted").type == JsonVal::Object) {
            c.packed_mxfp4_routed_experts = opt_bool(j.at("converted"), "PackMxfp4RoutedExperts", false);
        }
        if (j.has("kroq_v1") && j.at("kroq_v1").type == JsonVal::Object) {
            c.kroq_v1 = true;
        }
        if (c.experts_fake_quant == "kroq_v1" || c.experts_fake_quant == "xefitq_v4" ||
            c.experts_fake_quant == "kroq") {
            c.kroq_v1 = true;
        }
        if (j.has("quantization") && j.at("quantization").type == JsonVal::Object) {
            const auto& q = j.at("quantization");
            const std::string qfmt = (q.has("format") && q.at("format").type == JsonVal::String) ? q.at("format").str
                                   : (q.has("method") && q.at("method").type == JsonVal::String) ? q.at("method").str
                                   : std::string();
            if (qfmt == "kroq_v1" || qfmt == "kroq" || qfmt == "xefitq_v4" || qfmt == "xefitq_v4.1") {
                c.kroq_v1 = true;
            } else {
                c.has_fp8_qscales_config = true;
                if (q.has("block_size_out") && q.at("block_size_out").type == JsonVal::Number)
                    c.fp8_block_out = (int)q.at("block_size_out").as_int();
                if (q.has("block_size_in") && q.at("block_size_in").type == JsonVal::Number)
                    c.fp8_block_in = (int)q.at("block_size_in").as_int();
            }
        }

        if (j.has("mtp") && j.at("mtp").type == JsonVal::Object) {
            const auto& mtp = j.at("mtp");
            c.mtp_n_layers = req_int(mtp, "n_layers");
            c.mtp_depth = req_int(mtp, "depth");
            c.has_mtp = (c.mtp_n_layers > 0 && c.mtp_depth > 0);
            c.mtp_is_moe = opt_bool(mtp, "is_moe", false);
            c.mtp_shortcut_moe = opt_bool(mtp, "shortcut_moe", false);
            c.mtp_norm_strategy = mtp.has("norm_strategy") && mtp.at("norm_strategy").type == JsonVal::String
                                      ? mtp.at("norm_strategy").str : "megatron";
            if (mtp.has("dsa") && mtp.at("dsa").type == JsonVal::Object) {
                const auto& mdsa = mtp.at("dsa");
                c.mtp_dsa_topk = req_int(mdsa, "topk");
                c.mtp_dsa_n_heads = req_int(mdsa, "n_heads");
                c.mtp_dsa_head_dim = req_int(mdsa, "head_dim");
                c.mtp_dsa_norm_eps = mdsa.has("norm_eps") && mdsa.at("norm_eps").type == JsonVal::Number
                                         ? (float)mdsa.at("norm_eps").num : 1e-6f;
                c.mtp_dsa_fp8_indexer = opt_bool(mdsa, "fp8_indexer", true);
                c.mtp_dsa_fp8_kv_cache = opt_bool(mdsa, "fp8_kv_cache", false);
            }
        }

        c.parse_blocks();
        c.validate();
        return c;
    }

    void parse_blocks() {
        blocks.clear();
        num_gdp_layers = 0;
        num_dsa_layers = 0;
        num_moe_layers = 0;
        num_dense_ffn_layers = 0;
        if ((int)hybrid_layer_pattern.size() != n_sublayers) {
            throw std::runtime_error("NemoChonk: hybrid_layer_pattern length (" +
                                     std::to_string(hybrid_layer_pattern.size()) +
                                     ") != n_layers (" + std::to_string(n_sublayers) + ")");
        }
        for (int i = 0; i < n_sublayers; ++i) {
            char sym = hybrid_layer_pattern[(size_t)i];
            if (sym == 'M' || sym == '*') {
                NemoChonkBlockSpec b;
                b.block_idx = (int)blocks.size();
                b.mixer_sublayer = i;
                b.ffn_sublayer = -1;
                b.is_gdp = (sym == 'M');
                b.ffn = NemoChonkFfnKind::None;
                if (b.is_gdp) {
                    b.gdp_idx = num_gdp_layers++;
                } else {
                    b.dsa_idx = num_dsa_layers++;
                    b.has_indexer = dsa_sharing.empty() || ((size_t)i < dsa_sharing.size() && dsa_sharing[(size_t)i] == "full");
                }
                blocks.push_back(b);
            } else if ((sym == '-' || sym == 'E') && !blocks.empty() && blocks.back().ffn == NemoChonkFfnKind::None) {
                auto& b = blocks.back();
                if (sym == '-') {
                    b.ffn = NemoChonkFfnKind::Dense;
                    b.ffn_sublayer = i; // dense FFN weights live at sublayer i
                    ++num_dense_ffn_layers;
                } else {
                    b.ffn = NemoChonkFfnKind::ShortcutMoe;
                    // In NemoChonk consolidated checkpoints with shortcut_moe_pos1=true, MoE weights live at mixer_sublayer.
                    b.ffn_sublayer = shortcut_moe_pos1 ? b.mixer_sublayer : i;
                    b.moe_idx = num_moe_layers++;
                }
            } else {
                throw std::runtime_error(std::string("NemoChonk: invalid hybrid_layer_pattern symbol '") + sym +
                                         "' at position " + std::to_string(i));
            }
        }
    }

    void validate() const {
        if (dim <= 0 || (dim % 128) != 0)
            throw std::runtime_error("NemoChonk: dim must be positive multiple of 128");
        if (vocab_size <= 0 || n_sublayers <= 0 || blocks.empty())
            throw std::runtime_error("NemoChonk: invalid vocab_size or layer count");
        if (tied_embeddings)
            throw std::runtime_error("NemoChonk: tied_embeddings=true is unsupported");
        if (nope != "nope")
            throw std::runtime_error("NemoChonk: only nope='nope' is supported (got '" + nope + "')");
        if (ffn_type != "squared_relu")
            throw std::runtime_error("NemoChonk: only ffn_type='squared_relu' is supported (got '" + ffn_type + "')");
        if (squared_relu_tanh_clamp_scale <= 0.0f)
            throw std::runtime_error("NemoChonk: squared_relu_tanh_clamp_scale must be > 0");
        if (n_kv_heads != 1 || head_dim != 256)
            throw std::runtime_error("NemoChonk: DSA sparse MQA requires n_kv_heads=1 and head_dim=256");
        if (dsa_head_dim != 128 || dsa_rope_head_dim != 0 || !dsa_match_nope)
            throw std::runtime_error("NemoChonk: DSA indexer requires head_dim=128, rope_head_dim=0, match_nope=true");
        if (dsa_n_heads <= 0 || dsa_topk <= 0)
            throw std::runtime_error("NemoChonk: invalid DSA heads/topk");
        if (num_residuals != 3 || wide_embedding)
            throw std::runtime_error("NemoChonk: wide_residual requires num_residuals=3 and wide_embedding=false");
        if (gdp_n_qk_heads <= 0 || gdp_n_v_heads != gdp_n_qk_heads || gdp_qk_head_dim != 128 ||
            gdp_v_head_dim != 64 || gdp_conv_kernel != 4 || gdp_num_householder != 3)
            throw std::runtime_error("NemoChonk: unsupported GDP geometry (requires Hqk=Hv, dk=128, dv=64, conv=4, H=3)");
        if (gdp_output_gate != "mamba2" || gdp_decay_activation != "softplus")
            throw std::runtime_error("NemoChonk: GDP requires output_gate='mamba2' and decay.activation='softplus'");
        if (num_experts <= 0 || num_experts_per_tok <= 0 || num_experts_per_tok > num_experts || num_shared_experts != 1)
            throw std::runtime_error("NemoChonk: invalid MoE expert counts");
        if (expert_latent_dim <= 0 || (expert_latent_dim % 32) != 0 || expert_hidden_dim <= 0 || (expert_hidden_dim % 32) != 0)
            throw std::runtime_error("NemoChonk: MoE latent/hidden dims must be multiples of 32");
        if (!expert_latent_rms_norm || renorm_strategy != "NORMALIZED_SIGMOID")
            throw std::runtime_error("NemoChonk: MoE requires expert_latent_rms_norm=true and NORMALIZED_SIGMOID");
        if (exl3_mul1 && kroq_v1)
            throw std::runtime_error("NemoChonk: exl3_mul1 and kroq_v1 cannot both be enabled");
        if (exl3_mul1 && ((expert_latent_dim % 128) != 0 || (expert_hidden_dim % 128) != 0))
            throw std::runtime_error("NemoChonk: EXL3 experts need latent/hidden dims that are multiples of 128");
        if (kroq_v1 && ((expert_latent_dim % 256) != 0 || (expert_hidden_dim % 256) != 0))
            throw std::runtime_error("NemoChonk: KroQ experts need latent/hidden dims that are multiples of 256");
        if (!exl3_mul1 && !kroq_v1 && (experts_fake_quant != "mxfp4" || !packed_mxfp4_routed_experts))
            throw std::runtime_error("NemoChonk: routed experts must be packed MXFP4 (PackMxfp4RoutedExperts=true)");
        if (has_mtp) {
            if (mtp_n_layers != 1 || mtp_depth < 1 || !mtp_is_moe || mtp_norm_strategy != "megatron")
                throw std::runtime_error("NemoChonk: unsupported MTP configuration");
            if (mtp_dsa_head_dim != 128 || mtp_dsa_n_heads <= 0 || mtp_dsa_topk <= 0)
                throw std::runtime_error("NemoChonk: invalid MTP DSA configuration");
        }
    }
};

inline NemoChonkSchemaReport nemochonk_validate_schema(const NemoChonkConfig& cfg,
                                                       const std::vector<NemoChonkTensorInfo>& tensors) {
    cfg.validate();
    std::unordered_map<std::string, const NemoChonkTensorInfo*> by_name;
    by_name.reserve(tensors.size() * 2);
    for (const auto& t : tensors) by_name[t.name] = &t;

    NemoChonkSchemaReport rep;
    auto check_t = [&](const std::string& name, const char* exp_dtype, std::initializer_list<int64_t> exp_shape,
                       bool is_mtp = false, bool is_mxfp4 = false, bool is_bf16_lin = false) {
        auto it = by_name.find(name);
        if (it == by_name.end())
            throw std::runtime_error("NemoChonk schema: missing required tensor '" + name + "'");
        const auto& t = *it->second;
        if (t.dtype != exp_dtype)
            throw std::runtime_error("NemoChonk schema: tensor '" + name + "' dtype=" + t.dtype + " expected " + exp_dtype);
        std::vector<int64_t> want(exp_shape);
        if (t.shape != want)
            throw std::runtime_error("NemoChonk schema: tensor '" + name + "' shape mismatch");
        ++rep.required_tensors;
        if (is_mxfp4) ++rep.mxfp4_expert_tensors;
        if (is_bf16_lin) ++rep.bf16_linear_tensors;
        if (is_mtp) rep.mtp_bytes += t.nbytes;
        else rep.text_bytes += t.nbytes;
    };
    auto find_kroq_stem = [&](const std::string& base_name) -> std::string {
        static constexpr const char* kSuffixes[] = {
            ".kroq_v1", ".kroq", ".xefitq_v4p1", ".xefitq_v4", ".xefitq",
        };
        for (const char* suf : kSuffixes) {
            const std::string stem = base_name + suf;
            if (by_name.count(stem + ".header")) return stem;
        }
        return {};
    };
    auto check_kroq_proj = [&](const std::string& base_name, int64_t rows, int64_t cols,
                               bool is_mtp, bool is_expert) {
        const std::string stem = find_kroq_stem(base_name);
        if (stem.empty())
            throw std::runtime_error("NemoChonk KroQ schema: missing header tensor for '" + base_name + "'");
        const auto& hdr = *by_name.at(stem + ".header");
        if (hdr.nbytes != 48u)
            throw std::runtime_error("NemoChonk KroQ schema: header '" + stem + ".header' nbytes != 48");
        const NemoChonkTensorInfo* payload = nullptr;
        for (const char* psuf : {".stream", ".packed", ".payload", ".trellis"}) {
            auto pit = by_name.find(stem + psuf);
            if (pit != by_name.end()) { payload = pit->second; break; }
        }
        if (!payload || payload->nbytes == 0)
            throw std::runtime_error("NemoChonk KroQ schema: missing payload tensor for '" + base_name + "'");
        auto svh_it = by_name.find(stem + ".svh");
        if (svh_it == by_name.end())
            throw std::runtime_error("NemoChonk KroQ schema: missing svh tensor '" + stem + ".svh'");
        const uint64_t min_svh_b = (uint64_t)rows * 2ULL;
        const uint64_t max_svh_b = (uint64_t)((rows + 15) & ~15LL) * 2ULL;
        if (svh_it->second->nbytes < min_svh_b || svh_it->second->nbytes > max_svh_b)
            throw std::runtime_error("NemoChonk KroQ schema: svh byte size mismatch for '" + stem + ".svh'");
        const NemoChonkTensorInfo* suh = nullptr;
        for (const char* ssuf : {".suh_f16", ".suh_bit1", ".suh"}) {
            auto sit = by_name.find(stem + ssuf);
            if (sit != by_name.end()) { suh = sit->second; break; }
        }
        if (!suh)
            throw std::runtime_error("NemoChonk KroQ schema: missing suh tensor for '" + base_name + "'");
        const uint64_t k_pad = (uint64_t)((cols + 255) & ~255LL);
        const uint64_t exp_bit1_b = k_pad / 8ULL;
        const uint64_t exp_fp16_b = k_pad * 2ULL;
        if (suh->nbytes != exp_bit1_b && suh->nbytes != exp_fp16_b)
            throw std::runtime_error("NemoChonk KroQ schema: suh byte size mismatch for '" + suh->name + "'");
        uint64_t bytes = hdr.nbytes + payload->nbytes + svh_it->second->nbytes + suh->nbytes;
        auto sr_it = by_name.find(stem + ".s_row");
        if (sr_it != by_name.end()) {
            if (sr_it->second->nbytes != (uint64_t)rows * sizeof(float))
                throw std::runtime_error("NemoChonk KroQ schema: s_row byte size mismatch for '" + stem + ".s_row'");
            bytes += sr_it->second->nbytes;
        }
        rep.required_tensors += 4;
        if (is_expert) ++rep.kroq_expert_tensors;
        else ++rep.kroq_linear_tensors;
        if (is_mtp) rep.mtp_bytes += bytes;
        else rep.text_bytes += bytes;
    };
    auto check_lin = [&](const std::string& base_name, int64_t rows, int64_t cols, bool is_mtp = false) {
        if (cfg.kroq_v1 && !find_kroq_stem(base_name).empty()) {
            check_kroq_proj(base_name, rows, cols, is_mtp, false);
        } else {
            check_t(base_name + ".weight", "BF16", {rows, cols}, is_mtp, false, true);
        }
    };
    auto check_opt_qscale = [&](const std::string& base_name, int64_t rows, int64_t cols) {
        std::string qname = base_name + ".qscale_weight";
        auto it = by_name.find(qname);
        if (it != by_name.end()) {
            const auto& t = *it->second;
            if (t.dtype != "F32" || t.shape.size() != 2 || t.shape[0] != rows || t.shape[1] != cols / 32) {
                throw std::runtime_error("NemoChonk schema: malformed qscale_weight '" + qname + "'");
            }
            ++rep.fp8_qscale_tensors;
        }
    };

    check_t("tok_embeddings.weight", "BF16", {cfg.vocab_size, cfg.dim});
    check_lin("output", cfg.vocab_size, cfg.dim);
    check_t("norm.weight", "BF16", {cfg.dim});
    check_t("wide_residual_readout.read_logit", "BF16", {cfg.num_residuals});

    for (const auto& b : cfg.blocks) {
        const std::string mp = "layers." + std::to_string(b.mixer_sublayer) + ".";
        check_t(mp + "attention_norm.weight", "BF16", {cfg.dim});
        check_t(mp + "attention_connection.reader.read_logit", "BF16", {cfg.num_residuals});
        check_t(mp + "attention_connection.writer.write_logit", "BF16", {cfg.num_residuals});
        check_t(mp + "attention_connection.writer.discount.retention_logit", "BF16", {cfg.num_residuals});
        if (b.is_gdp) {
            check_lin(mp + "attention.wq", cfg.gdp_q_dim(), cfg.dim);
            check_lin(mp + "attention.wk", cfg.gdp_k_dim(), cfg.dim);
            check_lin(mp + "attention.wv", cfg.gdp_v_dim(), cfg.dim);
            check_lin(mp + "attention.wo_gate", cfg.gdp_out_dim(), cfg.dim);
            check_lin(mp + "attention.wo", cfg.dim, cfg.gdp_out_dim());
            check_t(mp + "attention.w_decay.weight", "BF16", {cfg.gdp_n_v_heads, cfg.dim}, false, false, true);
            check_t(mp + "attention.w_beta.weight", "BF16", {cfg.gdp_n_v_heads * cfg.gdp_num_householder, cfg.dim}, false, false, true);
            check_t(mp + "attention.q_conv1d.weight", "BF16", {cfg.gdp_q_dim(), cfg.gdp_conv_kernel});
            check_t(mp + "attention.k_conv1d.weight", "BF16", {cfg.gdp_k_dim(), cfg.gdp_conv_kernel});
            check_t(mp + "attention.v_conv1d.weight", "BF16", {cfg.gdp_v_dim(), cfg.gdp_conv_kernel});
            check_t(mp + "attention.decay.A_log", "BF16", {cfg.gdp_n_v_heads});
            check_t(mp + "attention.decay.dt_bias", "BF16", {cfg.gdp_n_v_heads});
            check_t(mp + "attention.o_norm.weight", "BF16", {cfg.gdp_out_dim()});
        } else {
            check_lin(mp + "attention.wq", cfg.n_heads * cfg.head_dim, cfg.dim);
            check_lin(mp + "attention.wk", cfg.head_dim, cfg.dim);
            check_lin(mp + "attention.wv", cfg.head_dim, cfg.dim);
            check_lin(mp + "attention.wo", cfg.dim, cfg.n_heads * cfg.head_dim);
            check_opt_qscale(mp + "attention.wq", cfg.n_heads * cfg.head_dim, cfg.dim);
            check_opt_qscale(mp + "attention.wk", cfg.head_dim, cfg.dim);
            check_opt_qscale(mp + "attention.wv", cfg.head_dim, cfg.dim);
            check_opt_qscale(mp + "attention.wo", cfg.dim, cfg.n_heads * cfg.head_dim);
            if (b.has_indexer) {
                check_t(mp + "attention.indexer.q_input_norm.weight", "BF16", {cfg.dim});
                check_t(mp + "attention.indexer.q_input_norm.bias", "BF16", {cfg.dim});
                check_lin(mp + "attention.indexer.wq_b", cfg.dsa_n_heads * cfg.dsa_head_dim, cfg.dim);
                check_opt_qscale(mp + "attention.indexer.wq_b", cfg.dsa_n_heads * cfg.dsa_head_dim, cfg.dim);
                check_t(mp + "attention.indexer.wk.weight", "BF16", {cfg.dsa_head_dim, cfg.dim}, false, false, true);
                check_t(mp + "attention.indexer.k_norm.weight", "BF16", {cfg.dsa_head_dim});
                check_t(mp + "attention.indexer.k_norm.bias", "BF16", {cfg.dsa_head_dim});
                check_t(mp + "attention.indexer.weights_proj.weight", "BF16", {cfg.dsa_n_heads, cfg.dim}, false, false, true);
            }
        }
        if (b.ffn != NemoChonkFfnKind::None) {
            const std::string fp = "layers." + std::to_string(b.ffn_sublayer) + ".";
            check_t(fp + "ffn_norm.weight", "BF16", {cfg.dim});
            check_t(fp + "ffn_connection.reader.read_logit", "BF16", {cfg.num_residuals});
            check_t(fp + "ffn_connection.writer.write_logit", "BF16", {cfg.num_residuals});
            check_t(fp + "ffn_connection.writer.discount.retention_logit", "BF16", {cfg.num_residuals});
            if (b.ffn == NemoChonkFfnKind::Dense) {
                check_lin(fp + "ffn.ffn.w1", cfg.hidden_dim, cfg.dim);
                check_lin(fp + "ffn.ffn.w2", cfg.dim, cfg.hidden_dim);
                check_opt_qscale(fp + "ffn.ffn.w1", cfg.hidden_dim, cfg.dim);
                check_opt_qscale(fp + "ffn.ffn.w2", cfg.dim, cfg.hidden_dim);
            } else {
                check_t(fp + "shortcut_moe_reader.read_logit", "BF16", {cfg.num_residuals});
                check_t(fp + "shortcut_moe_pre_norm.weight", "BF16", {cfg.dim});
                check_t(fp + "gate.weight", "BF16", {cfg.num_experts, cfg.dim}, false, false, true);
                if (cfg.use_load_balancing_bias) check_t(fp + "router_biases", "F32", {cfg.num_experts});
                check_lin(fp + "routed_expert_down_proj", cfg.expert_latent_dim, cfg.dim);
                check_t(fp + "routed_expert_norm.weight", "BF16", {cfg.expert_latent_dim});
                check_lin(fp + "routed_expert_up_proj", cfg.dim, cfg.expert_latent_dim);
                check_lin(fp + "shared_experts.w1", cfg.expert_hidden_dim, cfg.dim);
                check_lin(fp + "shared_experts.w2", cfg.dim, cfg.expert_hidden_dim);
                check_opt_qscale(fp + "shared_experts.w1", cfg.expert_hidden_dim, cfg.dim);
                check_opt_qscale(fp + "shared_experts.w2", cfg.dim, cfg.expert_hidden_dim);
                for (int e = 0; e < (cfg.exl3_mul1 ? 0 : cfg.num_experts); ++e) {  // EXL3: nemochonk_exl3.hpp
                    const std::string ep = fp + "experts." + std::to_string(e) + ".";
                    if (cfg.kroq_v1) {
                        if (by_name.count(ep + "w1.weight_scale") || by_name.count(ep + "w2.weight_scale")) {
                            throw std::runtime_error("NemoChonk KroQ schema: unexpected MXFP4 weight_scale on '" + ep + "'");
                        }
                        check_kroq_proj(ep + "w1", cfg.expert_hidden_dim, cfg.expert_latent_dim, false, true);
                        check_kroq_proj(ep + "w2", cfg.expert_latent_dim, cfg.expert_hidden_dim, false, true);
                    } else {
                        check_t(ep + "w1.weight", "U8", {cfg.expert_hidden_dim, cfg.expert_latent_dim / 2}, false, true);
                        check_t(ep + "w1.weight_scale", "U8", {cfg.expert_hidden_dim, cfg.expert_latent_dim / 32}, false, true);
                        check_t(ep + "w2.weight", "U8", {cfg.expert_latent_dim, cfg.expert_hidden_dim / 2}, false, true);
                        check_t(ep + "w2.weight_scale", "U8", {cfg.expert_latent_dim, cfg.expert_hidden_dim / 32}, false, true);
                    }
                }
            }
        }
    }

    if (cfg.has_mtp && (by_name.count("mtp_linear.weight") || (cfg.kroq_v1 && !find_kroq_stem("mtp_linear").empty()))) {
        rep.has_mtp = true;
        check_lin("mtp_linear", cfg.dim, cfg.dim * 2, true);
        check_t("mtp_norm.weight", "BF16", {cfg.dim}, true);
        check_t("mtp_norm_e.weight", "BF16", {cfg.dim}, true);
        check_t("mtp_norm_h.weight", "BF16", {cfg.dim}, true);
        const std::string mp = "mtp_layers.0.";
        check_t(mp + "attention_norm.weight", "BF16", {cfg.dim}, true);
        check_t(mp + "ffn_norm.weight", "BF16", {cfg.dim}, true);
        check_lin(mp + "attention.wq", cfg.n_heads * cfg.head_dim, cfg.dim, true);
        check_lin(mp + "attention.wk", cfg.head_dim, cfg.dim, true);
        check_lin(mp + "attention.wv", cfg.head_dim, cfg.dim, true);
        check_lin(mp + "attention.wo", cfg.dim, cfg.n_heads * cfg.head_dim, true);
        check_t(mp + "attention.indexer.q_input_norm.weight", "BF16", {cfg.dim}, true);
        check_t(mp + "attention.indexer.q_input_norm.bias", "BF16", {cfg.dim}, true);
        check_lin(mp + "attention.indexer.wq_b", cfg.mtp_dsa_n_heads * cfg.mtp_dsa_head_dim, cfg.dim, true);
        check_t(mp + "attention.indexer.wk.weight", "BF16", {cfg.mtp_dsa_head_dim, cfg.dim}, true, false, true);
        check_t(mp + "attention.indexer.k_norm.weight", "BF16", {cfg.mtp_dsa_head_dim}, true);
        check_t(mp + "attention.indexer.k_norm.bias", "BF16", {cfg.mtp_dsa_head_dim}, true);
        check_t(mp + "attention.indexer.weights_proj.weight", "BF16", {cfg.mtp_dsa_n_heads, cfg.dim}, true, false, true);
        if (cfg.mtp_shortcut_moe) check_t(mp + "shortcut_moe_pre_norm.weight", "BF16", {cfg.dim}, true);
        check_t(mp + "gate.weight", "BF16", {cfg.num_experts, cfg.dim}, true, false, true);
        if (cfg.use_load_balancing_bias) check_t(mp + "router_biases", "F32", {cfg.num_experts}, true);
        check_lin(mp + "routed_expert_down_proj", cfg.expert_latent_dim, cfg.dim, true);
        check_t(mp + "routed_expert_norm.weight", "BF16", {cfg.expert_latent_dim}, true);
        check_lin(mp + "routed_expert_up_proj", cfg.dim, cfg.expert_latent_dim, true);
        check_lin(mp + "shared_experts.w1", cfg.expert_hidden_dim, cfg.dim, true);
        check_lin(mp + "shared_experts.w2", cfg.dim, cfg.expert_hidden_dim, true);
        for (int e = 0; e < (cfg.exl3_mul1 ? 0 : cfg.num_experts); ++e) {  // EXL3: nemochonk_exl3.hpp
            const std::string ep = mp + "experts." + std::to_string(e) + ".";
            if (cfg.kroq_v1) {
                if (by_name.count(ep + "w1.weight_scale") || by_name.count(ep + "w2.weight_scale")) {
                    throw std::runtime_error("NemoChonk KroQ schema: unexpected MXFP4 weight_scale on '" + ep + "'");
                }
                check_kroq_proj(ep + "w1", cfg.expert_hidden_dim, cfg.expert_latent_dim, true, true);
                check_kroq_proj(ep + "w2", cfg.expert_latent_dim, cfg.expert_hidden_dim, true, true);
            } else {
                check_t(ep + "w1.weight", "U8", {cfg.expert_hidden_dim, cfg.expert_latent_dim / 2}, true, true);
                check_t(ep + "w1.weight_scale", "U8", {cfg.expert_hidden_dim, cfg.expert_latent_dim / 32}, true, true);
                check_t(ep + "w2.weight", "U8", {cfg.expert_latent_dim, cfg.expert_hidden_dim / 2}, true, true);
                check_t(ep + "w2.weight_scale", "U8", {cfg.expert_latent_dim, cfg.expert_hidden_dim / 32}, true, true);
            }
        }
    }
    return rep;
}

} // namespace xe2
