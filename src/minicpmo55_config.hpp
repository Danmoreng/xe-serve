// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "json_mini.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

enum class MiniCPMO55ExpertFormat : uint8_t {
    Bf16Dense = 0,          // Base BF16: gate_up_proj [256, 1024, 2048] + down_proj [256, 2048, 512]
    CompressedInt4G128 = 1, // Published GPTQ/AWQ W4A16: weight_packed I32 + weight_scale BF16 + weight_shape I64[2]
};

struct MiniCPMO55VisionConfig {
    int hidden_size = 1152;
    int intermediate_size = 4304;
    int num_hidden_layers = 27;
    int num_attention_heads = 16;
    int patch_size = 14;
    int image_size = 980;        // 70 x 70 learned position grid
    int merge_after_layer = 6;   // 0-based layer index 6 -> 2x2 window-attention merger
    int scale_resolution = 448;
    int max_slice_nums = 1;      // live default unsliced; still images can negotiate up to 9
    bool downsample_16x = true;  // 16x = layer-6 2x2 merger + resampler 2x2 concat
    float layer_norm_eps = 1e-6f;
};

struct MiniCPMO55AudioConfig {
    int d_model = 1024;
    int encoder_layers = 24;
    int encoder_attention_heads = 16;
    int encoder_ffn_dim = 4096;
    int num_mel_bins = 80;
    int max_source_positions = 1500;
    int pool_step = 5;           // AvgPool1d(kernel=5, stride=5) -> 50 -> 10 rows/s
    int sample_rate = 16000;
    float layer_norm_eps = 1e-5f;
};

struct MiniCPMO55TtsConfig {
    int hidden_size = 768;
    int intermediate_size = 3072;
    int num_hidden_layers = 20;
    int num_attention_heads = 12;
    int num_key_value_heads = 12;
    int head_dim = 64;
    int max_position_embeddings = 4096;
    int llm_hidden_size = 2048;
    int num_audio_tokens = 6562; // S3 codes 0..6560 + acoustic EOS 6561
    int num_text_tokens = 248144;// Intentionally excludes 5.5 slot/event IDs 248144..248167
    int audio_bos_token_id = 248100;
    int text_eos_token_id = 248101;
    int s3_stream_chunk_size = 25;
    int s3_stream_prelook_size = 3;
    bool normalize_projected_hidden = true;
    std::string normalize_projected_hidden_type = "l2_norm"; // "l2_norm" or "layer_norm"
    float rms_norm_eps = 1e-6f;
    double rope_theta = 10000.0;
};

struct MiniCPMO55Config {
    std::string model_type = "minicpmo";
    std::string version = "5.5";
    std::string text_model_type = "qwen3_5_moe_text";
    std::string mrope_mode = "canvas";
    bool duplex_slot_protocol = true;

    // Language model (40L Qwen3.5-MoE text backbone, 30 GDN + 10 Full GQA)
    int hidden_size = 2048;
    int num_layers = 40;
    int vocab_size = 248168;
    bool tie_word_embeddings = false;
    float rms_norm_eps = 1e-6f;
    int max_position_embeddings = 262144;

    // Full GQA attention (10 layers: indices 3, 7, 11, ..., 39)
    int num_heads = 16;
    int num_kv_heads = 2;
    int head_dim = 256;
    int rotary_dim = 64;
    double rope_theta = 10000000.0;
    std::array<int, 3> mrope_section = {11, 11, 10};
    bool attn_output_gate = true;

    // Gated DeltaNet linear attention (30 layers)
    int gdn_num_k_heads = 16;
    int gdn_num_v_heads = 32;
    int gdn_head_dim = 128;
    int gdn_conv_kernel = 4;

    // Sparse MoE (all 40 layers: 256 routed experts top-8 + 1 sigmoid-gated shared expert)
    int num_experts = 256;
    int num_experts_per_tok = 8;
    int moe_intermediate_size = 512;
    int shared_expert_intermediate_size = 512;
    bool norm_topk_prob = true;

    // Layer schedule: true => linear_attention (GDN), false => full_attention (GQA)
    std::vector<bool> is_linear;

    // Config-declared MTP count; actual availability MUST be derived from validated tensors (always false on 5.5).
    int config_mtp_layers = 0;
    bool has_mtp = false;

    // Quantization metadata (published compressed-tensors W4A16 or BF16)
    MiniCPMO55ExpertFormat expert_format = MiniCPMO55ExpertFormat::Bf16Dense;
    std::string quant_method;
    std::string quant_format;
    std::string quant_actorder;
    int quant_bits = 16;
    int quant_group_size = 0;
    bool quant_symmetric = true;

    // Modality sub-configs
    MiniCPMO55VisionConfig vision;
    MiniCPMO55AudioConfig audio;
    MiniCPMO55TtsConfig tts;

    // Revision metadata mismatch tracking (e.g. W4 config says version="4.6" before base-5.5 overlay)
    bool needs_base_metadata_overlay = false;
    std::string raw_config_version;

    int num_full_layers() const {
        int c = 0;
        for (bool lin : is_linear) if (!lin) ++c;
        return c;
    }
    int num_linear_layers() const {
        int c = 0;
        for (bool lin : is_linear) if (lin) ++c;
        return c;
    }
    int gdn_c_qkv() const {
        return gdn_num_k_heads * gdn_head_dim * 2 + gdn_num_v_heads * gdn_head_dim; // 2048 + 2048 + 4096 = 8192
    }
    int gdn_v_dim() const {
        return gdn_num_v_heads * gdn_head_dim; // 4096
    }

    // Exact per-token BF16 full-attention KV bytes across the 10 full-attention layers.
    uint64_t kv_bytes_per_token() const {
        return (uint64_t)num_full_layers() * 2ULL * (uint64_t)num_kv_heads * (uint64_t)head_dim * 2ULL; // 20,480 B/tok
    }
    // Live GDN FP32 recurrent state + BF16 16-row conv rings across the 30 linear layers.
    uint64_t gdn_state_bytes() const {
        const uint64_t s_mat = (uint64_t)num_linear_layers() * (uint64_t)gdn_num_v_heads *
                               (uint64_t)gdn_head_dim * (uint64_t)gdn_head_dim * 4ULL; // 60 MiB
        const uint64_t conv = (uint64_t)num_linear_layers() * 16ULL * (uint64_t)gdn_c_qkv() * 2ULL; // 7.5 MiB
        return s_mat + conv;
    }
    uint64_t talker_kv_bytes() const {
        return (uint64_t)tts.num_hidden_layers * 2ULL * (uint64_t)tts.num_key_value_heads *
               (uint64_t)tts.head_dim * (uint64_t)tts.max_position_embeddings * 2ULL; // 240 MiB
    }
    uint64_t audio_kv_bytes() const {
        const int a_head_dim = audio.d_model / std::max(1, audio.encoder_attention_heads);
        return (uint64_t)audio.encoder_layers * 2ULL * (uint64_t)audio.encoder_attention_heads *
               (uint64_t)a_head_dim * (uint64_t)audio.max_source_positions * 2ULL; // 140.625 MiB
    }
};

namespace detail {

inline int mcpo_jint(const JsonVal& obj, const char* key, int def) {
    if (obj.type == JsonVal::Object && obj.has(key) && obj.at(key).type == JsonVal::Number) {
        return static_cast<int>(obj.at(key).as_int(def));
    }
    return def;
}

inline double mcpo_jdbl(const JsonVal& obj, const char* key, double def) {
    if (obj.type == JsonVal::Object && obj.has(key) && obj.at(key).type == JsonVal::Number) {
        return obj.at(key).as_double(def);
    }
    return def;
}

inline bool mcpo_jbool(const JsonVal& obj, const char* key, bool def) {
    if (obj.type == JsonVal::Object && obj.has(key) && obj.at(key).type == JsonVal::Bool) {
        return obj.at(key).as_bool(def);
    }
    return def;
}

inline std::string mcpo_jstr(const JsonVal& obj, const char* key, const std::string& def = "") {
    if (obj.type == JsonVal::Object && obj.has(key) && obj.at(key).type == JsonVal::String) {
        return obj.at(key).as_str();
    }
    return def;
}

inline void parse_mcpo_quant_config(const JsonVal& root, MiniCPMO55Config& cfg) {
    if (!root.has("quantization_config") || root.at("quantization_config").type != JsonVal::Object) {
        cfg.expert_format = MiniCPMO55ExpertFormat::Bf16Dense;
        cfg.quant_bits = 16;
        return;
    }
    const JsonVal& qc = root.at("quantization_config");
    cfg.quant_method = mcpo_jstr(qc, "quant_method");
    cfg.quant_format = mcpo_jstr(qc, "format");
    if (cfg.quant_method != "compressed-tensors") {
        throw std::runtime_error("MiniCPM-o 5.5: unsupported quantization_config.quant_method='" +
                                 cfg.quant_method + "' (expected 'compressed-tensors' or unquantized BF16)");
    }
    if (cfg.quant_format != "pack-quantized") {
        throw std::runtime_error("MiniCPM-o 5.5: unsupported compressed-tensors format='" +
                                 cfg.quant_format + "' (expected 'pack-quantized')");
    }
    if (!qc.has("config_groups") || qc.at("config_groups").type != JsonVal::Object ||
        qc.at("config_groups").obj.empty()) {
        throw std::runtime_error("MiniCPM-o 5.5: compressed-tensors quantization_config missing config_groups");
    }
    bool first_group = true;
    for (const auto& [grp_name, grp] : qc.at("config_groups").obj) {
        if (grp.type != JsonVal::Object) {
            throw std::runtime_error("MiniCPM-o 5.5: compressed-tensors config_group '" + grp_name + "' must be an object");
        }
        if (grp.has("input_activations") && grp.at("input_activations").type != JsonVal::Null) {
            throw std::runtime_error("MiniCPM-o 5.5: activation quantization in config_group '" + grp_name +
                                     "' is not supported (expected weight-only W4A16)");
        }
        if (!grp.has("weights") || grp.at("weights").type != JsonVal::Object) {
            throw std::runtime_error("MiniCPM-o 5.5: compressed-tensors config_group '" + grp_name + "' missing weights spec");
        }
        const JsonVal& w = grp.at("weights");
        const int bits = mcpo_jint(w, "num_bits", 0);
        const int group_size = mcpo_jint(w, "group_size", 0);
        const bool symmetric = mcpo_jbool(w, "symmetric", false);
        std::string actorder;
        if (w.has("actorder") && w.at("actorder").type == JsonVal::String) {
            actorder = w.at("actorder").as_str();
        } else if (w.has("actorder") && w.at("actorder").type == JsonVal::Null) {
            actorder = "null";
        }
        const std::string strategy = mcpo_jstr(w, "strategy");
        const std::string wtype = mcpo_jstr(w, "type");
        if (bits != 4 || group_size != 128 || !symmetric || strategy != "group" || wtype != "int") {
            throw std::runtime_error("MiniCPM-o 5.5: unsupported W4 recipe in config_group '" + grp_name +
                                     "' (bits=" + std::to_string(bits) +
                                     ", group_size=" + std::to_string(group_size) +
                                     ", symmetric=" + std::to_string(symmetric) +
                                     ", strategy=" + strategy + ", type=" + wtype +
                                     "; expected symmetric INT4 group_size=128)");
        }
        if (!actorder.empty() && actorder != "static" && actorder != "null") {
            throw std::runtime_error("MiniCPM-o 5.5: unsupported actorder='" + actorder +
                                     "' in config_group '" + grp_name +
                                     "' (only 'static' GPTQ or null AWQ without permutation tables is supported)");
        }
        if (first_group) {
            cfg.quant_bits = bits;
            cfg.quant_group_size = group_size;
            cfg.quant_symmetric = symmetric;
            cfg.quant_actorder = actorder;
            first_group = false;
        }
    }
    cfg.expert_format = MiniCPMO55ExpertFormat::CompressedInt4G128;
}

} // namespace detail

inline MiniCPMO55Config parse_minicpmo55_config(const JsonVal& root,
                                                const JsonVal* base_meta_override = nullptr) {
    if (root.type != JsonVal::Object) {
        throw std::runtime_error("MiniCPM-o 5.5: config.json root must be a JSON object");
    }
    const JsonVal& meta = (base_meta_override && base_meta_override->type == JsonVal::Object)
                              ? *base_meta_override : root;

    MiniCPMO55Config cfg;
    cfg.model_type = detail::mcpo_jstr(meta, "model_type", detail::mcpo_jstr(root, "model_type"));
    if (cfg.model_type != "minicpmo") {
        throw std::runtime_error("MiniCPM-o 5.5: expected model_type='minicpmo', got '" + cfg.model_type + "'");
    }

    // Track raw config version (W4 revisions ship version="4.6" without duplex_slot_protocol).
    if (root.has("version")) {
        const auto& v = root.at("version");
        cfg.raw_config_version = (v.type == JsonVal::String) ? v.as_str()
                               : (v.type == JsonVal::Number) ? std::to_string(v.as_double()) : "";
    }
    if (meta.has("version")) {
        const auto& v = meta.at("version");
        cfg.version = (v.type == JsonVal::String) ? v.as_str()
                    : (v.type == JsonVal::Number) ? std::to_string(v.as_double()) : "";
    }
    cfg.duplex_slot_protocol = detail::mcpo_jbool(meta, "duplex_slot_protocol", false);
    if (!base_meta_override && (!cfg.duplex_slot_protocol || cfg.raw_config_version.rfind("5.5", 0) != 0)) {
        cfg.needs_base_metadata_overlay = true;
    }

    const JsonVal& tc = meta.has("text_config") && meta.at("text_config").type == JsonVal::Object
                            ? meta.at("text_config")
                            : (meta.has("llm_config") && meta.at("llm_config").type == JsonVal::Object
                                   ? meta.at("llm_config")
                                   : (root.has("text_config") && root.at("text_config").type == JsonVal::Object
                                          ? root.at("text_config") : meta));

    cfg.text_model_type = detail::mcpo_jstr(
        meta, "text_model_type",
        detail::mcpo_jstr(root, "text_model_type", detail::mcpo_jstr(tc, "model_type", "qwen3_5_moe_text")));
    if (cfg.text_model_type != "qwen3_5_moe_text") {
        throw std::runtime_error("MiniCPM-o 5.5: expected text_model_type='qwen3_5_moe_text', got '" +
                                 cfg.text_model_type + "'");
    }
    cfg.mrope_mode = detail::mcpo_jstr(meta, "mrope_mode", "canvas");

    cfg.hidden_size = detail::mcpo_jint(tc, "hidden_size", 2048);
    cfg.num_layers = detail::mcpo_jint(tc, "num_hidden_layers", 40);
    cfg.vocab_size = detail::mcpo_jint(tc, "vocab_size", 248168);
    cfg.tie_word_embeddings = detail::mcpo_jbool(tc, "tie_word_embeddings", false);
    cfg.rms_norm_eps = static_cast<float>(detail::mcpo_jdbl(tc, "rms_norm_eps", 1e-6));
    cfg.max_position_embeddings = detail::mcpo_jint(tc, "max_position_embeddings", 262144);

    cfg.num_heads = detail::mcpo_jint(tc, "num_attention_heads", 16);
    cfg.num_kv_heads = detail::mcpo_jint(tc, "num_key_value_heads", 2);
    cfg.head_dim = detail::mcpo_jint(tc, "head_dim", 256);
    cfg.attn_output_gate = detail::mcpo_jbool(tc, "attn_output_gate", true);

    if (tc.has("rope_parameters") && tc.at("rope_parameters").type == JsonVal::Object) {
        const JsonVal& rp = tc.at("rope_parameters");
        cfg.rope_theta = detail::mcpo_jdbl(rp, "rope_theta", 10000000.0);
        const double pf = detail::mcpo_jdbl(rp, "partial_rotary_factor", 0.25);
        cfg.rotary_dim = static_cast<int>(cfg.head_dim * pf + 0.5);
        if (rp.has("mrope_section") && rp.at("mrope_section").type == JsonVal::Array &&
            rp.at("mrope_section").arr.size() == 3) {
            for (int i = 0; i < 3; ++i) {
                cfg.mrope_section[i] = static_cast<int>(rp.at("mrope_section").arr[i].as_int(cfg.mrope_section[i]));
            }
        }
    }

    cfg.gdn_num_k_heads = detail::mcpo_jint(tc, "linear_num_key_heads", 16);
    cfg.gdn_num_v_heads = detail::mcpo_jint(tc, "linear_num_value_heads", 32);
    cfg.gdn_head_dim = detail::mcpo_jint(tc, "linear_key_head_dim", 128);
    cfg.gdn_conv_kernel = detail::mcpo_jint(tc, "linear_conv_kernel_dim", 4);

    cfg.num_experts = detail::mcpo_jint(tc, "num_experts", 256);
    cfg.num_experts_per_tok = detail::mcpo_jint(tc, "num_experts_per_tok", 8);
    cfg.moe_intermediate_size = detail::mcpo_jint(tc, "moe_intermediate_size", 512);
    cfg.shared_expert_intermediate_size = detail::mcpo_jint(tc, "shared_expert_intermediate_size", 512);
    cfg.config_mtp_layers = detail::mcpo_jint(tc, "mtp_num_hidden_layers", 0);
    cfg.has_mtp = false; // Always derived from actual tensors at load time.

    cfg.is_linear.clear();
    if (tc.has("layer_types") && tc.at("layer_types").type == JsonVal::Array && !tc.at("layer_types").arr.empty()) {
        cfg.is_linear.reserve(tc.at("layer_types").arr.size());
        for (const auto& item : tc.at("layer_types").arr) {
            const std::string s = item.as_str();
            if (s == "linear_attention") {
                cfg.is_linear.push_back(true);
            } else if (s == "full_attention") {
                cfg.is_linear.push_back(false);
            } else {
                throw std::runtime_error("MiniCPM-o 5.5: unexpected layer_type='" + s + "'");
            }
        }
    } else {
        const int interval = std::max(1, detail::mcpo_jint(tc, "full_attention_interval", 4));
        cfg.is_linear.resize(static_cast<size_t>(cfg.num_layers), true);
        for (int l = 0; l < cfg.num_layers; ++l) {
            cfg.is_linear[static_cast<size_t>(l)] = ((l + 1) % interval != 0);
        }
    }

    // Fail-closed geometry assertions for MiniCPM-o 5.5
    if (cfg.num_layers != 40 || (int)cfg.is_linear.size() != 40 || cfg.hidden_size != 2048 ||
        cfg.num_heads != 16 || cfg.num_kv_heads != 2 || cfg.head_dim != 256 || cfg.rotary_dim != 64 ||
        cfg.gdn_num_k_heads != 16 || cfg.gdn_num_v_heads != 32 || cfg.gdn_head_dim != 128 ||
        cfg.gdn_conv_kernel != 4 || cfg.num_experts != 256 || cfg.num_experts_per_tok != 8 ||
        cfg.moe_intermediate_size != 512 || cfg.shared_expert_intermediate_size != 512 ||
        cfg.tie_word_embeddings) {
        throw std::runtime_error("MiniCPM-o 5.5: unsupported language backbone geometry (expected 40L H=2048 "
                                 "30xGDN + 10xGQA-16/2/D256, 256E top-8 I=512 + shared I=512, untied head)");
    }
    if (cfg.num_full_layers() != 10 || cfg.num_linear_layers() != 30) {
        throw std::runtime_error("MiniCPM-o 5.5: expected 30 linear + 10 full layers, got " +
                                 std::to_string(cfg.num_linear_layers()) + " + " +
                                 std::to_string(cfg.num_full_layers()));
    }
    if (cfg.mrope_section[0] != 11 || cfg.mrope_section[1] != 11 || cfg.mrope_section[2] != 10) {
        throw std::runtime_error("MiniCPM-o 5.5: expected interleaved mrope_section [11, 11, 10]");
    }

    // Vision sub-config
    if (meta.has("vision_config") && meta.at("vision_config").type == JsonVal::Object) {
        const JsonVal& vc = meta.at("vision_config");
        cfg.vision.hidden_size = detail::mcpo_jint(vc, "hidden_size", 1152);
        cfg.vision.intermediate_size = detail::mcpo_jint(vc, "intermediate_size", 4304);
        cfg.vision.num_hidden_layers = detail::mcpo_jint(vc, "num_hidden_layers", 27);
        cfg.vision.num_attention_heads = detail::mcpo_jint(vc, "num_attention_heads", 16);
        cfg.vision.patch_size = detail::mcpo_jint(vc, "patch_size", 14);
        cfg.vision.image_size = detail::mcpo_jint(vc, "image_size", 980);
        cfg.vision.layer_norm_eps = static_cast<float>(detail::mcpo_jdbl(vc, "layer_norm_eps", 1e-6));
    }

    // Audio sub-config
    if (meta.has("audio_config") && meta.at("audio_config").type == JsonVal::Object) {
        const JsonVal& ac = meta.at("audio_config");
        cfg.audio.d_model = detail::mcpo_jint(ac, "d_model", 1024);
        cfg.audio.encoder_layers = detail::mcpo_jint(ac, "encoder_layers", 24);
        cfg.audio.encoder_attention_heads = detail::mcpo_jint(ac, "encoder_attention_heads", 16);
        cfg.audio.encoder_ffn_dim = detail::mcpo_jint(ac, "encoder_ffn_dim", 4096);
        cfg.audio.num_mel_bins = detail::mcpo_jint(ac, "num_mel_bins", 80);
        cfg.audio.max_source_positions = detail::mcpo_jint(ac, "max_source_positions", 1500);
    }
    cfg.audio.pool_step = detail::mcpo_jint(meta, "audio_pool_step", 5);

    // TTS / Talker sub-config
    if (meta.has("tts_config") && meta.at("tts_config").type == JsonVal::Object) {
        const JsonVal& tt = meta.at("tts_config");
        cfg.tts.hidden_size = detail::mcpo_jint(tt, "hidden_size", 768);
        cfg.tts.intermediate_size = detail::mcpo_jint(tt, "intermediate_size", 3072);
        cfg.tts.num_hidden_layers = detail::mcpo_jint(tt, "num_hidden_layers", 20);
        cfg.tts.num_attention_heads = detail::mcpo_jint(tt, "num_attention_heads", 12);
        cfg.tts.num_key_value_heads = detail::mcpo_jint(tt, "num_key_value_heads", 12);
        cfg.tts.head_dim = cfg.tts.hidden_size / std::max(1, cfg.tts.num_attention_heads);
        cfg.tts.max_position_embeddings = detail::mcpo_jint(tt, "max_position_embeddings", 4096);
        cfg.tts.num_audio_tokens = detail::mcpo_jint(tt, "num_audio_tokens", 6562);
        cfg.tts.num_text_tokens = detail::mcpo_jint(tt, "num_text_tokens", 248144);
        cfg.tts.audio_bos_token_id = detail::mcpo_jint(tt, "audio_bos_token_id", 248100);
        cfg.tts.text_eos_token_id = detail::mcpo_jint(tt, "text_eos_token_id", 248101);
        cfg.tts.s3_stream_chunk_size = detail::mcpo_jint(tt, "s3_stream_chunk_size", 25);
        cfg.tts.s3_stream_prelook_size = detail::mcpo_jint(tt, "s3_stream_prelook_size", 3);
        cfg.tts.normalize_projected_hidden = detail::mcpo_jbool(tt, "normalize_projected_hidden", true);
        cfg.tts.normalize_projected_hidden_type =
            detail::mcpo_jstr(tt, "normalize_projected_hidden_type", "l2_norm");
        if (cfg.tts.normalize_projected_hidden_type != "l2_norm" &&
            cfg.tts.normalize_projected_hidden_type != "layer_norm") {
            throw std::runtime_error("MiniCPM-o 5.5: unsupported tts.normalize_projected_hidden_type='" +
                                     cfg.tts.normalize_projected_hidden_type + "'");
        }
    }

    // Quantization recipe ALWAYS comes from the weights checkpoint (root), never the base metadata overlay!
    detail::parse_mcpo_quant_config(root, cfg);
    return cfg;
}

inline MiniCPMO55Config load_minicpmo55_config(const std::string& model_dir,
                                               const std::string& base_metadata_dir = "") {
    auto read_json_file = [](const std::filesystem::path& p) -> JsonVal {
        std::ifstream ifs(p);
        if (!ifs) throw std::runtime_error("MiniCPM-o 5.5: cannot open " + p.string());
        std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        return JsonParser::parse(txt);
    };
    const JsonVal root = read_json_file(std::filesystem::path(model_dir) / "config.json");
    if (!base_metadata_dir.empty()) {
        const JsonVal meta = read_json_file(std::filesystem::path(base_metadata_dir) / "config.json");
        return parse_minicpmo55_config(root, &meta);
    }
    return parse_minicpmo55_config(root, nullptr);
}

} // namespace xe2
