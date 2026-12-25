// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Pure CPU Hy4.1-flash (model_type == "hy_v4_flash") config contract.
// No Level-Zero dependency so tests/test_hy41_cpu.cpp validates official and malformed configs without a GPU.

#include "json_mini.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

enum class Hy41QuantMode {
    Bf16,
    CompressedTensorsInt4Fp8,
    Exl3,
};

struct Hy41VisionConfig {
    bool enabled = false;
    int hidden_size = 1152;
    int intermediate_size = 4304;
    int num_hidden_layers = 27;
    int num_attention_heads = 16;
    int num_channels = 3;
    int patch_size = 16;
    int max_image_size = 2048;
    int out_hidden_size = 3072;
    int spatial_merge_size = 2;
    float rms_norm_eps = 1e-5f;
};

struct Hy41DflyConfig {
    bool enabled = false;
    int num_hidden_layers = 0;
    int block_size = 8;
    int intermediate_size = 9216;
    int mask_token_id = 120009;
    int target_index_topk = 2048;
    int logit_correction_rank = 128;
    int logit_correction_intermediate_size = 3072;
    int logit_correction_num_slots = 7;
    float rms_norm_eps = 1e-5f;
    bool has_own_lm_head = false;
    bool enable_logit_correction = false;
    bool enable_confidence_head = false;
    bool sample_from_anchor = false;
    std::vector<int> target_kv_layers;
};

struct Hy41Config {
    // Core language backbone
    int vocab_size = 120832;
    int hidden_size = 3072;
    int intermediate_size = 13824;
    int num_hidden_layers = 42;
    int max_position_embeddings = 1048576;
    float rms_norm_eps = 1e-5f;
    bool tie_word_embeddings = false;
    bool sandwich_norm = true;

    // Special tokens
    int bos_token_id = 120000;
    int eos_token_id = 120025;
    int pad_token_id = 120002;
    int image_start_token_id = 120118;
    int image_end_token_id = 120119;
    int image_token_id = 120120;
    int image_newline_token_id = 120121;

    // Identity Hyper-Connections (iHC)
    bool enable_ihc = true;
    int hc_mult = 4;
    float hc_eps = 1e-6f;
    float hc_magnitude = 2.0f;

    // Hybrid Gated MLA + SWA / DSA
    int num_attention_heads = 32;      // DSA layers
    int swa_num_attention_heads = 64;  // SWA layers
    int q_lora_rank = 1024;
    int kv_lora_rank = 512;
    int qk_nope_head_dim = 192;
    int qk_rope_head_dim = 64;
    int v_head_dim = 256;
    int sliding_window = 512;
    bool gated_mla = true;
    bool learnable_sink = true;
    double rope_theta_dsa = 10000000.0;
    double rope_theta_swa = 10000.0;
    std::array<int, 3> mrope_section = {12, 10, 10};
    std::vector<bool> is_swa_layer;    // [num_hidden_layers], true = sliding_attention, false = deepseek_sparse_attention

    // Compressed Indexer (DSA layers)
    int index_n_heads = 16;
    int index_head_dim = 128;
    int index_topk = 2048;
    int index_kpool = 4;               // compressed_indexer_compress_ratio
    int index_group_topk = 512;

    // LatentMoE
    std::vector<bool> is_moe_layer;    // [num_hidden_layers], layer 0 dense, layers 1..41 sparse
    int n_routed_experts = 512;
    int n_shared_experts = 1;
    int num_experts_per_tok = 16;
    int moe_intermediate_size = 1536;
    int routed_expert_hidden_size = 1536;
    float routed_scaling_factor = 3.998f;
    float swiglu_limit = 10.0f;
    bool norm_topk_prob = true;
    bool moe_router_use_sigmoid = true;
    bool moe_router_enable_expert_bias = true;

    // Engram (zero-based layer indices; config.json stores 1-based engram_layer_ids)
    std::vector<int> engram_layer_indices;             // zero-based, e.g. {1, 11, 21, 31}
    std::vector<int> engram_layer_ids_1based;          // 1-based, e.g. {2, 12, 22, 32}
    int engram_max_ngram_size = 3;
    int engram_n_embed_per_ngram = 768;
    int engram_n_head_per_ngram = 8;
    int engram_pad_id = 120002;
    int engram_seed = 0;
    std::vector<std::vector<int64_t>> engram_head_vocab_sizes; // [n_engram_layers][(max_ngram-1)*heads_per_order]

    // Quantization
    Hy41QuantMode quant_mode = Hy41QuantMode::Bf16;
    int moe_int4_group_size = 128;
    int fp8_block_size = 128;
    std::vector<int> fp8_ignored_attn_layers;  // e.g. {0, 42}

    Hy41VisionConfig vision;
    Hy41DflyConfig dfly;

    int attention_heads(int layer_idx) const {
        return is_swa_layer.at((size_t)layer_idx) ? swa_num_attention_heads : num_attention_heads;
    }
    int qk_head_dim() const { return qk_nope_head_dim + qk_rope_head_dim; }
    int kv_latent_dim() const { return kv_lora_rank + qk_rope_head_dim; }
    int engram_index(int layer_idx) const {
        for (size_t i = 0; i < engram_layer_indices.size(); ++i) {
            if (engram_layer_indices[i] == layer_idx) return (int)i;
        }
        return -1;
    }
    bool attn_linear_is_fp8(int layer_idx) const {
        if (quant_mode != Hy41QuantMode::CompressedTensorsInt4Fp8) return false;
        for (int ign : fp8_ignored_attn_layers) {
            if (ign == layer_idx) return false;
        }
        return true;
    }
    int num_dsa_layers() const {
        int c = 0;
        for (bool s : is_swa_layer) if (!s) ++c;
        return c;
    }
    int num_swa_layers() const {
        int c = 0;
        for (bool s : is_swa_layer) if (s) ++c;
        return c;
    }
    int num_moe_layers() const {
        int c = 0;
        for (bool m : is_moe_layer) if (m) ++c;
        return c;
    }

    static Hy41Config from_json(const JsonVal& root) {
        auto fail = [](const std::string& msg) -> void {
            throw std::runtime_error("hy_v4_flash: " + msg + " (fail-closed)");
        };
        if (root.type != JsonVal::Object) fail("config.json root must be an object");
        const std::string mt = root.has("model_type") ? root.at("model_type").as_str() : "";
        if (mt != "hy_v4_flash") fail("expected model_type='hy_v4_flash', got '" + mt + "'");

        const JsonVal& tc = root.has("text_config") ? root.at("text_config") : root;
        if (tc.type != JsonVal::Object) fail("text_config must be an object");

        auto req_int = [&](const JsonVal& o, const char* k) -> int {
            if (!o.has(k) || o.at(k).type != JsonVal::Number) fail(std::string("missing integer ") + k);
            const int64_t v = o.at(k).req_int(k);
            if (v < 0 || v > INT_MAX) fail(std::string(k) + " out of range");
            return (int)v;
        };
        auto opt_int = [&](const JsonVal& o, const char* k, int def) -> int {
            if (!o.has(k) || o.at(k).type == JsonVal::Null) return def;
            if (o.at(k).type != JsonVal::Number) fail(std::string(k) + " must be a number");
            return (int)o.at(k).req_int(k);
        };
        auto opt_num = [&](const JsonVal& o, const char* k, double def) -> double {
            if (!o.has(k) || o.at(k).type == JsonVal::Null) return def;
            if (o.at(k).type != JsonVal::Number) fail(std::string(k) + " must be a number");
            return o.at(k).as_double();
        };
        auto opt_bool = [&](const JsonVal& o, const char* k, bool def) -> bool {
            if (!o.has(k) || o.at(k).type == JsonVal::Null) return def;
            if (o.at(k).type != JsonVal::Bool) fail(std::string(k) + " must be a bool");
            return o.at(k).as_bool();
        };

        Hy41Config c;
        c.vocab_size = req_int(tc, "vocab_size");
        c.hidden_size = req_int(tc, "hidden_size");
        c.intermediate_size = req_int(tc, "intermediate_size");
        c.num_hidden_layers = req_int(tc, "num_hidden_layers");
        c.max_position_embeddings = opt_int(tc, "max_position_embeddings", 1048576);
        c.rms_norm_eps = (float)opt_num(tc, "rms_norm_eps", 1e-5);
        c.tie_word_embeddings = opt_bool(tc, "tie_word_embeddings", false);
        c.sandwich_norm = opt_bool(tc, "sandwich_norm", true);
        if (c.tie_word_embeddings) fail("tie_word_embeddings=true is unsupported");
        if (c.num_hidden_layers <= 0 || c.hidden_size <= 0 || c.vocab_size <= 0) {
            fail("invalid core dimensions");
        }

        c.bos_token_id = opt_int(tc, "bos_token_id", 120000);
        c.eos_token_id = opt_int(tc, "eos_token_id", 120025);
        c.pad_token_id = opt_int(tc, "pad_token_id", 120002);
        c.image_start_token_id = opt_int(root, "image_start_token_id", 120118);
        c.image_end_token_id = opt_int(root, "image_end_token_id", 120119);
        c.image_token_id = opt_int(root, "image_token_id", 120120);
        c.image_newline_token_id = opt_int(root, "image_newline_token_id", 120121);

        c.enable_ihc = opt_bool(tc, "enable_ihc", true);
        c.hc_mult = opt_int(tc, "hc_mult", 4);
        c.hc_eps = (float)opt_num(tc, "hc_eps", 1e-6);
        c.hc_magnitude = (float)opt_num(tc, "hc_magnitude", 2.0);
        if (!c.enable_ihc || c.hc_mult <= 0 || c.hc_mult > 8) fail("unsupported iHC configuration");

        c.num_attention_heads = req_int(tc, "num_attention_heads");
        c.swa_num_attention_heads = opt_int(tc, "swa_num_attention_heads", c.num_attention_heads);
        c.q_lora_rank = req_int(tc, "q_lora_rank");
        c.kv_lora_rank = req_int(tc, "kv_lora_rank");
        c.qk_nope_head_dim = req_int(tc, "qk_nope_head_dim");
        c.qk_rope_head_dim = req_int(tc, "qk_rope_head_dim");
        c.v_head_dim = req_int(tc, "v_head_dim");
        c.sliding_window = opt_int(tc, "sliding_window", 512);
        c.gated_mla = opt_bool(tc, "gated_mla", true);
        c.learnable_sink = opt_bool(tc, "learnable_sink", true);
        if (!c.gated_mla || !c.learnable_sink) fail("gated_mla and learnable_sink must be true");
        if (c.qk_rope_head_dim <= 0 || (c.qk_rope_head_dim & 1) != 0) fail("qk_rope_head_dim must be positive even");

        if (tc.has("rope_parameters") && tc.at("rope_parameters").type == JsonVal::Object) {
            const JsonVal& rp = tc.at("rope_parameters");
            if (rp.has("deepseek_sparse_attention")) {
                c.rope_theta_dsa = opt_num(rp.at("deepseek_sparse_attention"), "rope_theta", 10000000.0);
            }
            if (rp.has("sliding_attention")) {
                const JsonVal& sa = rp.at("sliding_attention");
                c.rope_theta_swa = opt_num(sa, "rope_theta", 10000.0);
                if (sa.has("mrope_section") && sa.at("mrope_section").type == JsonVal::Array &&
                    sa.at("mrope_section").arr.size() == 3) {
                    for (int i = 0; i < 3; ++i) c.mrope_section[i] = (int)sa.at("mrope_section").arr[i].req_int("mrope_section");
                }
            }
        }

        c.is_swa_layer.assign((size_t)c.num_hidden_layers, false);
        if (tc.has("layer_types") && tc.at("layer_types").type == JsonVal::Array) {
            const auto& lt = tc.at("layer_types").arr;
            if ((int)lt.size() != c.num_hidden_layers) fail("layer_types length mismatch");
            for (int i = 0; i < c.num_hidden_layers; ++i) {
                const std::string s = lt[(size_t)i].as_str();
                if (s == "sliding_attention") c.is_swa_layer[(size_t)i] = true;
                else if (s == "deepseek_sparse_attention") c.is_swa_layer[(size_t)i] = false;
                else fail("unknown layer_types entry '" + s + "'");
            }
        } else if (tc.has("swa_pattern") && tc.at("swa_pattern").type == JsonVal::Array) {
            const auto& sp = tc.at("swa_pattern").arr;
            if ((int)sp.size() != c.num_hidden_layers) fail("swa_pattern length mismatch");
            for (int i = 0; i < c.num_hidden_layers; ++i) c.is_swa_layer[(size_t)i] = (sp[(size_t)i].req_int("swa_pattern") != 0);
        } else {
            fail("missing layer_types / swa_pattern");
        }

        c.index_n_heads = opt_int(tc, "index_n_heads", 16);
        c.index_head_dim = opt_int(tc, "index_head_dim", 128);
        c.index_topk = opt_int(tc, "index_topk", 2048);
        c.index_kpool = opt_int(tc, "compressed_indexer_compress_ratio", 4);
        c.index_group_topk = opt_int(tc, "compressed_indexer_group_topk", c.index_topk / std::max(1, c.index_kpool));
        if (c.index_kpool <= 0 || (c.index_topk % c.index_kpool) != 0) fail("invalid compressed_indexer parameters");

        c.is_moe_layer.assign((size_t)c.num_hidden_layers, false);
        if (tc.has("mlp_layer_types") && tc.at("mlp_layer_types").type == JsonVal::Array) {
            const auto& ml = tc.at("mlp_layer_types").arr;
            if ((int)ml.size() != c.num_hidden_layers) fail("mlp_layer_types length mismatch");
            for (int i = 0; i < c.num_hidden_layers; ++i) {
                const std::string s = ml[(size_t)i].as_str();
                if (s == "sparse") c.is_moe_layer[(size_t)i] = true;
                else if (s == "dense") c.is_moe_layer[(size_t)i] = false;
                else fail("unknown mlp_layer_types entry '" + s + "'");
            }
        } else {
            const int first_dense = opt_int(tc, "first_k_dense_replace", 1);
            for (int i = first_dense; i < c.num_hidden_layers; ++i) c.is_moe_layer[(size_t)i] = true;
        }

        c.n_routed_experts = opt_int(tc, "n_routed_experts", 512);
        c.n_shared_experts = opt_int(tc, "n_shared_experts", 1);
        c.num_experts_per_tok = opt_int(tc, "num_experts_per_tok", 16);
        c.moe_intermediate_size = opt_int(tc, "moe_intermediate_size", 1536);
        c.routed_expert_hidden_size = opt_int(tc, "routed_expert_hidden_size", c.hidden_size);
        c.routed_scaling_factor = (float)opt_num(tc, "routed_scaling_factor", 3.998);
        c.swiglu_limit = (float)opt_num(tc, "swiglu_limit", 10.0);
        c.norm_topk_prob = opt_bool(tc, "norm_topk_prob", true);
        c.moe_router_use_sigmoid = opt_bool(tc, "moe_router_use_sigmoid", true);
        c.moe_router_enable_expert_bias = opt_bool(tc, "moe_router_enable_expert_bias", true);
        if (c.num_moe_layers() > 0 && (!c.moe_router_use_sigmoid || c.num_experts_per_tok <= 0 ||
                                       c.num_experts_per_tok > c.n_routed_experts)) {
            fail("invalid MoE router configuration");
        }

        // Engram layers (1-based in config.json -> 0-based layer_idx = id - 1)
        if (tc.has("engram_layer_ids") && tc.at("engram_layer_ids").type == JsonVal::Array &&
            !tc.at("engram_layer_ids").arr.empty()) {
            c.engram_max_ngram_size = opt_int(tc, "engram_max_ngram_size", 3);
            c.engram_n_embed_per_ngram = opt_int(tc, "engram_n_embed_per_ngram", 768);
            c.engram_n_head_per_ngram = opt_int(tc, "engram_n_head_per_ngram", 8);
            c.engram_pad_id = opt_int(tc, "engram_pad_id", c.pad_token_id);
            c.engram_seed = opt_int(tc, "engram_seed", 0);
            if (!tc.has("engram_layer_head_vocab_sizes") ||
                tc.at("engram_layer_head_vocab_sizes").type != JsonVal::Object) {
                fail("engram_layer_ids set but engram_layer_head_vocab_sizes missing");
            }
            const JsonVal& hvs = tc.at("engram_layer_head_vocab_sizes");
            for (const auto& id_val : tc.at("engram_layer_ids").arr) {
                const int id1 = (int)id_val.req_int("engram_layer_ids");
                if (id1 < 1 || id1 > c.num_hidden_layers) fail("engram_layer_ids out of range");
                const std::string key = std::to_string(id1);
                if (!hvs.has(key) || hvs.at(key).type != JsonVal::Array) {
                    fail("missing engram_layer_head_vocab_sizes for layer " + key);
                }
                std::vector<int64_t> flat;
                for (const auto& order_arr : hvs.at(key).arr) {
                    if (order_arr.type != JsonVal::Array) fail("engram_layer_head_vocab_sizes order must be array");
                    for (const auto& sz : order_arr.arr) flat.push_back(sz.req_int("engram_head_vocab_size"));
                }
                const int want_heads = (c.engram_max_ngram_size - 1) * c.engram_n_head_per_ngram;
                if ((int)flat.size() != want_heads) fail("engram head count mismatch");
                c.engram_layer_ids_1based.push_back(id1);
                c.engram_layer_indices.push_back(id1 - 1);
                c.engram_head_vocab_sizes.push_back(std::move(flat));
            }
        }

        // Quantization config (fail-closed)
        if (root.has("quantization_config") && root.at("quantization_config").type == JsonVal::Object) {
            const JsonVal& qc = root.at("quantization_config");
            const std::string qm = qc.has("quant_method") ? qc.at("quant_method").as_str() : "";
            if (qm == "compressed-tensors") {
                if (!qc.has("config_groups") || qc.at("config_groups").type != JsonVal::Object) {
                    fail("compressed-tensors missing config_groups");
                }
                const JsonVal& cg = qc.at("config_groups");
                if (!cg.has("moe_int4") || !cg.has("linear_fp8")) {
                    fail("compressed-tensors must define moe_int4 and linear_fp8 groups");
                }
                const JsonVal& mi = cg.at("moe_int4").at("weights");
                if (mi.at("num_bits").req_int("num_bits") != 4 || mi.at("type").as_str() != "int") {
                    fail("moe_int4 must be 4-bit int");
                }
                c.moe_int4_group_size = (int)mi.at("group_size").req_int("group_size");
                if (c.moe_int4_group_size != 128) fail("only moe_int4 group_size=128 is supported");

                const JsonVal& lf = cg.at("linear_fp8").at("weights");
                if (lf.at("num_bits").req_int("num_bits") != 8 || lf.at("type").as_str() != "float") {
                    fail("linear_fp8 must be 8-bit float");
                }
                c.fp8_block_size = 128;
                c.quant_mode = Hy41QuantMode::CompressedTensorsInt4Fp8;
                // Default ignored attention layer 0 (matches official ignore regex layers.(?:0|42).self_attn.*)
                c.fp8_ignored_attn_layers = {0};
                if (qc.has("ignore") && qc.at("ignore").type == JsonVal::Array) {
                    c.fp8_ignored_attn_layers.clear();
                    for (const auto& iv : qc.at("ignore").arr) {
                        const std::string s = iv.as_str();
                        if (s.find("self_attn") != std::string::npos) {
                            if (s.find("0|") != std::string::npos || s.find("layers\\.0\\.") != std::string::npos) {
                                c.fp8_ignored_attn_layers.push_back(0);
                            }
                        }
                    }
                    if (c.fp8_ignored_attn_layers.empty()) c.fp8_ignored_attn_layers.push_back(0);
                }
            } else if (qm == "exl3") {
                c.quant_mode = Hy41QuantMode::Exl3;
            } else {
                fail("unsupported quant_method '" + qm + "' (expected compressed-tensors INT4+FP8, exl3, or BF16)");
            }
        } else {
            c.quant_mode = Hy41QuantMode::Bf16;
        }

        // Vision config (optional)
        if (root.has("vision_config") && root.at("vision_config").type == JsonVal::Object) {
            const JsonVal& vc = root.at("vision_config");
            const int vlayers = opt_int(vc, "num_hidden_layers", 0);
            if (vlayers > 0) {
                c.vision.enabled = true;
                c.vision.num_hidden_layers = vlayers;
                c.vision.hidden_size = opt_int(vc, "hidden_size", 1152);
                c.vision.intermediate_size = opt_int(vc, "intermediate_size", 4304);
                c.vision.num_attention_heads = opt_int(vc, "num_attention_heads", 16);
                c.vision.num_channels = opt_int(vc, "num_channels", 3);
                c.vision.patch_size = opt_int(vc, "patch_size", 16);
                c.vision.max_image_size = opt_int(vc, "max_image_size", 2048);
                c.vision.out_hidden_size = opt_int(vc, "out_hidden_size", c.hidden_size);
                c.vision.spatial_merge_size = opt_int(vc, "spatial_merge_size", 2);
                c.vision.rms_norm_eps = (float)opt_num(vc, "rms_norm_eps", 1e-5);
            }
        }

        // DFly2.1 drafter config (optional)
        const int dfly_layers = opt_int(root, "dfly_num_hidden_layers", 0);
        if (dfly_layers > 0) {
            c.dfly.enabled = true;
            c.dfly.num_hidden_layers = dfly_layers;
            c.dfly.block_size = opt_int(root, "dfly_block_size", 8);
            c.dfly.intermediate_size = opt_int(root, "dfly_intermediate_size", 9216);
            c.dfly.mask_token_id = opt_int(root, "dfly_mask_token_id", 120009);
            c.dfly.target_index_topk = opt_int(root, "dfly_target_index_topk", 2048);
            c.dfly.logit_correction_rank = opt_int(root, "dfly_logit_correction_rank", 128);
            c.dfly.logit_correction_intermediate_size = opt_int(root, "dfly_logit_correction_intermediate_size", 3072);
            c.dfly.logit_correction_num_slots = opt_int(root, "dfly_logit_correction_num_slots", 7);
            c.dfly.rms_norm_eps = (float)opt_num(root, "dfly_rms_norm_eps", 1e-5);
            c.dfly.has_own_lm_head = opt_bool(root, "dfly_has_own_lm_head", false);
            c.dfly.enable_logit_correction = opt_bool(root, "dfly_enable_logit_correction", false);
            c.dfly.enable_confidence_head = opt_bool(root, "dfly_enable_confidence_head", false);
            c.dfly.sample_from_anchor = opt_bool(root, "dfly_sample_from_anchor", false);
            if (root.has("dfly_target_kv_layers") && root.at("dfly_target_kv_layers").type == JsonVal::Array) {
                for (const auto& lv : root.at("dfly_target_kv_layers").arr) {
                    c.dfly.target_kv_layers.push_back((int)lv.req_int("dfly_target_kv_layers"));
                }
            }
        }

        return c;
    }

    static Hy41Config from_file(const std::string& path) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("hy_v4_flash: cannot open " + path);
        std::ostringstream ss;
        ss << f.rdbuf();
        return from_json(JsonParser::parse(ss.str()));
    }
};

}  // namespace xe2
