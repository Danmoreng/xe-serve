// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Muse Glimmer (text + multimodal wrapper + DFlash-2 assistant) configuration parser
// and fail-closed quantization format validator.
// Pure C++20, free of Level-Zero dependencies so every contract is verified in CPU unit tests.

#include "json_mini.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

enum class MuseQuantFormat : uint8_t {
    BF16 = 0,
    FRACTIONAL_Q4 = 1,
    NVFP4 = 2,
    EXL3_MUL1 = 3,
};

inline const char* muse_quant_format_name(MuseQuantFormat fmt) noexcept {
    switch (fmt) {
        case MuseQuantFormat::BF16:          return "BF16";
        case MuseQuantFormat::FRACTIONAL_Q4: return "fractional_q4";
        case MuseQuantFormat::NVFP4:         return "NVFP4";
        case MuseQuantFormat::EXL3_MUL1:     return "EXL3-mul1";
    }
    return "unknown";
}

namespace muse_detail {

inline bool read_optional_json_file(const std::filesystem::path& path, JsonVal& out) {
    if (!std::filesystem::exists(path)) return false;
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("MuseGlimmer: failed to open " + path.string());
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (!JsonParser::try_parse_strict(txt, out) || out.type != JsonVal::Object) {
        throw std::runtime_error("MuseGlimmer: malformed JSON object in " + path.string());
    }
    return true;
}

inline int req_int(const JsonVal& o, const char* key, const char* ctx) {
    if (!o.has(key) || !o.at(key).is_integral_number()) {
        throw std::runtime_error(std::string(ctx) + ": missing or non-integer field '" + key + "'");
    }
    return (int)o.at(key).as_int();
}

inline double req_num(const JsonVal& o, const char* key, const char* ctx) {
    if (!o.has(key) || o.at(key).type != JsonVal::Number || !std::isfinite(o.at(key).num)) {
        throw std::runtime_error(std::string(ctx) + ": missing or non-numeric field '" + key + "'");
    }
    return o.at(key).num;
}

inline double opt_num(const JsonVal& o, const char* key, double def, const char* ctx) {
    if (!o.has(key) || o.at(key).type == JsonVal::Null) return def;
    if (o.at(key).type != JsonVal::Number || !std::isfinite(o.at(key).num)) {
        throw std::runtime_error(std::string(ctx) + ": expected finite number for '" + key + "'");
    }
    return o.at(key).num;
}

inline int opt_int(const JsonVal& o, const char* key, int def, const char* ctx) {
    if (!o.has(key) || o.at(key).type == JsonVal::Null) return def;
    if (!o.at(key).is_integral_number()) {
        throw std::runtime_error(std::string(ctx) + ": expected integer for '" + key + "'");
    }
    return (int)o.at(key).as_int();
}

inline bool opt_bool(const JsonVal& o, const char* key, bool def, const char* ctx) {
    if (!o.has(key) || o.at(key).type == JsonVal::Null) return def;
    if (o.at(key).type != JsonVal::Bool) {
        throw std::runtime_error(std::string(ctx) + ": expected boolean for '" + key + "'");
    }
    return o.at(key).b;
}

inline std::string opt_str(const JsonVal& o, const char* key, const std::string& def, const char* ctx) {
    if (!o.has(key) || o.at(key).type == JsonVal::Null) return def;
    if (o.at(key).type != JsonVal::String) {
        throw std::runtime_error(std::string(ctx) + ": expected string for '" + key + "'");
    }
    return o.at(key).str;
}

inline std::string detect_dtype_str(const JsonVal& root, const JsonVal& text) {
    for (const JsonVal* src : {&text, &root}) {
        for (const char* k : {"dtype", "torch_dtype"}) {
            if (src->has(k) && src->at(k).type == JsonVal::String && !src->at(k).str.empty()) {
                return src->at(k).str;
            }
        }
    }
    return "";
}

// Fail-closed quantization format detector shared by MuseGlimmerConfig and MuseDFlashConfig.
// Examines quantization_config (root or text_config), packed_quant_config.json, and hf_quant_config.json.
inline void detect_quant_format(const JsonVal& root,
                                const JsonVal& text,
                                const JsonVal* packed_quant,
                                const JsonVal* hf_quant,
                                MuseQuantFormat& out_fmt,
                                int& out_weight_group_size,
                                int& out_kv_group_size,
                                const char* ctx) {
    const JsonVal* qcfg = nullptr;
    if (root.has("quantization_config") && root.at("quantization_config").type != JsonVal::Null) {
        if (root.at("quantization_config").type != JsonVal::Object) {
            throw std::runtime_error(std::string(ctx) + ": quantization_config must be a JSON object");
        }
        qcfg = &root.at("quantization_config");
    } else if (&text != &root && text.has("quantization_config") && text.at("quantization_config").type != JsonVal::Null) {
        if (text.at("quantization_config").type != JsonVal::Object) {
            throw std::runtime_error(std::string(ctx) + ": text_config.quantization_config must be a JSON object");
        }
        qcfg = &text.at("quantization_config");
    }

    auto extract_group_size = [&](const JsonVal& obj, int& gs_out) -> bool {
        for (const char* k : {"group_size", "weight_group_size", "default_group_size"}) {
            if (obj.has(k) && obj.at(k).type != JsonVal::Null) {
                if (!obj.at(k).is_integral_number()) {
                    throw std::runtime_error(std::string(ctx) + ": non-integer '" + k + "' in quant config");
                }
                gs_out = (int)obj.at(k).as_int();
                return true;
            }
        }
        if (obj.has("quantization") && obj.at("quantization").type == JsonVal::Object) {
            const auto& inner = obj.at("quantization");
            for (const char* k : {"group_size", "weight_group_size"}) {
                if (inner.has(k) && inner.at(k).type != JsonVal::Null) {
                    if (!inner.at(k).is_integral_number()) {
                        throw std::runtime_error(std::string(ctx) + ": non-integer '" + k + "' in quant config");
                    }
                    gs_out = (int)inner.at(k).as_int();
                    return true;
                }
            }
        }
        return false;
    };

    auto extract_kv_group_size = [&](const JsonVal& obj) {
        for (const char* k : {"kv_group_size", "kv_cache_group_size"}) {
            if (obj.has(k) && obj.at(k).type != JsonVal::Null) {
                if (!obj.at(k).is_integral_number()) {
                    throw std::runtime_error(std::string(ctx) + ": non-integer '" + k + "' in quant config");
                }
                out_kv_group_size = (int)obj.at(k).as_int();
                return;
            }
        }
    };

    auto classify_obj = [&](const JsonVal& obj, bool& matched) {
        const JsonVal* lm_obj = nullptr;
        if (obj.has("language_model") && obj.at("language_model").type == JsonVal::Object) {
            lm_obj = &obj.at("language_model");
        }
        std::string method;
        if (obj.has("quant_method") && obj.at("quant_method").type == JsonVal::String) {
            method = obj.at("quant_method").str;
        } else if (lm_obj && lm_obj->has("scheme") && lm_obj->at("scheme").type == JsonVal::String) {
            method = lm_obj->at("scheme").str;
        }
        std::string algo;
        if (obj.has("quant_algo") && obj.at("quant_algo").type == JsonVal::String) {
            algo = obj.at("quant_algo").str;
        } else if (obj.has("quantization") && obj.at("quantization").type == JsonVal::Object) {
            const auto& inner = obj.at("quantization");
            if (inner.has("quant_algo") && inner.at("quant_algo").type == JsonVal::String) {
                algo = inner.at("quant_algo").str;
            }
            if (method.empty() && obj.has("producer") && obj.at("producer").type == JsonVal::Object &&
                obj.at("producer").has("name") && obj.at("producer").at("name").type == JsonVal::String) {
                method = obj.at("producer").at("name").str;
            }
        }
        if (method.empty() && obj.has("format") && obj.at("format").type == JsonVal::String) {
            method = obj.at("format").str;
        }

        const bool is_frac_q4 = (method == "fractional_q4" || method.rfind("fractional_q4 ", 0) == 0);
        if (is_frac_q4) {
            int gs = 256;
            const bool has_gs = (lm_obj && extract_group_size(*lm_obj, gs)) || extract_group_size(obj, gs);
            if (has_gs && gs != 256) {
                throw std::runtime_error(std::string(ctx) + ": fractional_q4 requires group_size=256 (got " +
                                         std::to_string(gs) + ")");
            }
            if (lm_obj) extract_kv_group_size(*lm_obj);
            extract_kv_group_size(obj);
            out_fmt = MuseQuantFormat::FRACTIONAL_Q4;
            out_weight_group_size = 256;
            matched = true;
            return;
        }
        if (method == "modelopt" || (!algo.empty() && algo.find("NVFP4") != std::string::npos)) {
            if (algo.find("NVFP4") == std::string::npos) {
                throw std::runtime_error(std::string(ctx) + ": modelopt quant_algo '" + algo +
                                         "' is unsupported (expected NVFP4)");
            }
            int gs = 16;
            const bool has_gs = extract_group_size(obj, gs);
            if (has_gs && gs != 16) {
                throw std::runtime_error(std::string(ctx) + ": NVFP4 requires group_size=16 (got " +
                                         std::to_string(gs) + ")");
            }
            out_fmt = MuseQuantFormat::NVFP4;
            out_weight_group_size = 16;
            matched = true;
            return;
        }
        if (method == "exl3") {
            if (obj.has("codebook") && obj.at("codebook").type == JsonVal::String &&
                obj.at("codebook").str != "mul1") {
                throw std::runtime_error(std::string(ctx) + ": EXL3 requires codebook='mul1' (got '" +
                                         obj.at("codebook").str + "')");
            }
            out_fmt = MuseQuantFormat::EXL3_MUL1;
            out_weight_group_size = 128;
            matched = true;
            return;
        }
        throw std::runtime_error(std::string(ctx) + ": unsupported quantization config (quant_method='" +
                                 method + "', quant_algo='" + algo + "')");
    };

    bool found = false;
    MuseQuantFormat first_fmt = MuseQuantFormat::BF16;
    int first_gs = 0;
    auto check_source = [&](const JsonVal* src) {
        if (!src) return;
        bool matched = false;
        MuseQuantFormat fmt = MuseQuantFormat::BF16;
        int gs = 0;
        // Classify into temporary locals first so conflicting sidecars fail closed.
        MuseQuantFormat saved_fmt = out_fmt;
        int saved_gs = out_weight_group_size;
        classify_obj(*src, matched);
        fmt = out_fmt;
        gs = out_weight_group_size;
        if (matched) {
            if (found && (fmt != first_fmt || gs != first_gs)) {
                out_fmt = saved_fmt;
                out_weight_group_size = saved_gs;
                throw std::runtime_error(std::string(ctx) + ": conflicting quantization configs across files");
            }
            found = true;
            first_fmt = fmt;
            first_gs = gs;
        }
    };

    check_source(qcfg);
    check_source(packed_quant);
    check_source(hf_quant);

    if (found) return;

    // No quant config -> BF16 only, strictly fail-closed on dtype / torch_dtype.
    const std::string dt = detect_dtype_str(root, text);
    if (dt != "bfloat16") {
        throw std::runtime_error(std::string(ctx) + ": unquantized checkpoint requires dtype/torch_dtype='bfloat16' (got '" +
                                 dt + "')");
    }
    out_fmt = MuseQuantFormat::BF16;
    out_weight_group_size = 0;
}

} // namespace muse_detail

struct MuseGlimmerConfig {
    std::string model_type = "muse_glimmer";
    int hidden_size = 6656;
    int intermediate_size = 19968;
    int num_hidden_layers = 52;
    int num_attention_heads = 32;
    int num_key_value_heads = 2;
    int head_dim = 128;
    int vocab_size = 202048;
    int max_position_embeddings = 1048576;
    int sliding_window = 2048;
    float rms_norm_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float qk_scale_factor = 3.87f;
    double output_multiplier = 0.19611613513818404;
    float final_logit_softcapping = 20.0f;
    double rope_theta = 500000.0;
    bool rope_is_neox_style = true;
    std::string hidden_act = "silu";
    bool use_qk_norm = true;
    bool use_attn_output_gate = true;
    bool normalize_tok_embeddings = true;
    int bos_token_id = 200000;
    int eos_token_id = 200001;
    std::vector<int> eos_token_ids = {200001, 200008};
    int pad_token_id = 200018;
    bool tie_word_embeddings = false;
    std::vector<std::string> layer_types;
    std::vector<float> layer_rope_theta;
    bool has_vision = false;
    int image_token_id = 200012;
    int video_token_id = 200013;

    MuseQuantFormat quant_format = MuseQuantFormat::BF16;
    int weight_group_size = 0; // 0 = BF16, 256 = FRACTIONAL_Q4, 16 = NVFP4
    int kv_group_size = 32;

    bool is_global_layer(int l) const {
        return l >= 0 && l < (int)layer_types.size() && layer_types[(size_t)l] == "full_attention";
    }

    bool layer_uses_rope(int l) const {
        return l >= 0 && l < (int)layer_rope_theta.size() && layer_rope_theta[(size_t)l] > 0.0f;
    }

    int num_global_layers() const {
        int n = 0;
        for (int l = 0; l < (int)layer_types.size(); ++l) {
            if (is_global_layer(l)) ++n;
        }
        return n;
    }

    int num_swa_layers() const {
        int n = 0;
        for (int l = 0; l < (int)layer_types.size(); ++l) {
            if (layer_types[(size_t)l] == "sliding_attention") ++n;
        }
        return n;
    }

    int num_nope_layers() const {
        int n = 0;
        for (int l = 0; l < (int)layer_rope_theta.size(); ++l) {
            if (!layer_uses_rope(l)) ++n;
        }
        return n;
    }

    static bool is_muse_glimmer_config_json(const std::string& json_text) {
        JsonVal j;
        if (!JsonParser::try_parse_strict(json_text, j) || j.type != JsonVal::Object) return false;
        if (j.has("model_type") && j.at("model_type").type == JsonVal::String) {
            const auto& mt = j.at("model_type").str;
            if (mt == "muse_glimmer" || mt == "muse_glimmer_text") return true;
        }
        if (j.has("text_config") && j.at("text_config").type == JsonVal::Object &&
            j.at("text_config").has("model_type") && j.at("text_config").at("model_type").type == JsonVal::String) {
            const auto& mt = j.at("text_config").at("model_type").str;
            if (mt == "muse_glimmer" || mt == "muse_glimmer_text") return true;
        }
        return false;
    }

    static MuseGlimmerConfig from_dir(const std::string& model_dir) {
        const std::filesystem::path dir(model_dir);
        JsonVal root;
        if (!muse_detail::read_optional_json_file(dir / "config.json", root)) {
            throw std::runtime_error("MuseGlimmer: missing config.json in " + model_dir);
        }
        JsonVal packed_q, hf_q, exl3_q;
        const bool has_packed = muse_detail::read_optional_json_file(dir / "packed_quant_config.json", packed_q);
        const bool has_hf_q = muse_detail::read_optional_json_file(dir / "hf_quant_config.json", hf_q);
        const bool has_exl3_q = !has_hf_q && muse_detail::read_optional_json_file(dir / "quantization_config.json", exl3_q);
        return from_json(root, has_packed ? &packed_q : nullptr,
                         has_hf_q ? &hf_q : (has_exl3_q ? &exl3_q : nullptr));
    }

    static MuseGlimmerConfig from_json_text(const std::string& config_json,
                                            const std::string& packed_quant_json = "",
                                            const std::string& hf_quant_json = "") {
        JsonVal root;
        if (!JsonParser::try_parse_strict(config_json, root) || root.type != JsonVal::Object) {
            throw std::runtime_error("MuseGlimmer: malformed config.json");
        }
        JsonVal packed_q, hf_q;
        const JsonVal* pq_ptr = nullptr;
        const JsonVal* hq_ptr = nullptr;
        if (!packed_quant_json.empty()) {
            if (!JsonParser::try_parse_strict(packed_quant_json, packed_q) || packed_q.type != JsonVal::Object) {
                throw std::runtime_error("MuseGlimmer: malformed packed_quant_config.json");
            }
            pq_ptr = &packed_q;
        }
        if (!hf_quant_json.empty()) {
            if (!JsonParser::try_parse_strict(hf_quant_json, hf_q) || hf_q.type != JsonVal::Object) {
                throw std::runtime_error("MuseGlimmer: malformed hf_quant_config.json");
            }
            hq_ptr = &hf_q;
        }
        return from_json(root, pq_ptr, hq_ptr);
    }

    static MuseGlimmerConfig from_json(const JsonVal& root,
                                       const JsonVal* packed_quant = nullptr,
                                       const JsonVal* hf_quant = nullptr) {
        constexpr const char* kCtx = "MuseGlimmer";
        if (root.type != JsonVal::Object) {
            throw std::runtime_error("MuseGlimmer: config root must be a JSON object");
        }
        if (!root.has("model_type") || root.at("model_type").type != JsonVal::String) {
            throw std::runtime_error("MuseGlimmer: missing string 'model_type'");
        }
        const std::string root_mt = root.at("model_type").str;
        const JsonVal* text_ptr = nullptr;
        bool has_vision = false;

        if (root_mt == "muse_glimmer") {
            if (!root.has("text_config") || root.at("text_config").type != JsonVal::Object) {
                throw std::runtime_error("MuseGlimmer: wrapper model_type='muse_glimmer' requires 'text_config' object");
            }
            text_ptr = &root.at("text_config");
            if (text_ptr->has("model_type") && text_ptr->at("model_type").type == JsonVal::String) {
                const auto& tmt = text_ptr->at("model_type").str;
                if (tmt != "muse_glimmer_text" && tmt != "muse_glimmer") {
                    throw std::runtime_error("MuseGlimmer: unexpected text_config.model_type '" + tmt + "'");
                }
            }
            const bool lm_only = muse_detail::opt_bool(root, "language_model_only", false, kCtx);
            has_vision = !lm_only && root.has("vision_config") && root.at("vision_config").type == JsonVal::Object;
        } else if (root_mt == "muse_glimmer_text") {
            text_ptr = &root;
            has_vision = false;
        } else {
            throw std::runtime_error("MuseGlimmer: unsupported model_type '" + root_mt + "'");
        }

        const JsonVal& text = *text_ptr;
        MuseGlimmerConfig c;
        c.model_type = root_mt;
        c.has_vision = has_vision;

        c.hidden_size             = muse_detail::req_int(text, "hidden_size", kCtx);
        c.intermediate_size       = muse_detail::req_int(text, "intermediate_size", kCtx);
        c.num_hidden_layers       = muse_detail::req_int(text, "num_hidden_layers", kCtx);
        c.num_attention_heads     = muse_detail::req_int(text, "num_attention_heads", kCtx);
        c.num_key_value_heads     = muse_detail::req_int(text, "num_key_value_heads", kCtx);
        c.head_dim                = muse_detail::req_int(text, "head_dim", kCtx);
        c.vocab_size              = muse_detail::req_int(text, "vocab_size", kCtx);
        c.max_position_embeddings = muse_detail::req_int(text, "max_position_embeddings", kCtx);
        c.sliding_window          = muse_detail::req_int(text, "sliding_window", kCtx);

        c.rms_norm_eps            = (float)muse_detail::opt_num(text, "rms_norm_eps", 1e-5, kCtx);
        c.post_norm_eps           = (float)muse_detail::opt_num(text, "post_norm_eps", 1e-8, kCtx);
        c.qk_scale_factor         = (float)muse_detail::opt_num(text, "qk_scale_factor", 3.87, kCtx);
        c.output_multiplier       = muse_detail::opt_num(text, "output_multiplier", 0.19611613513818404, kCtx);

        if (text.has("final_logit_softcapping") && text.at("final_logit_softcapping").type != JsonVal::Null) {
            c.final_logit_softcapping = (float)muse_detail::req_num(text, "final_logit_softcapping", kCtx);
        } else if (text.has("output_soft_cap_temp") && text.at("output_soft_cap_temp").type != JsonVal::Null) {
            c.final_logit_softcapping = (float)muse_detail::req_num(text, "output_soft_cap_temp", kCtx);
        } else {
            c.final_logit_softcapping = 20.0f;
        }

        if (text.has("rope_parameters") && text.at("rope_parameters").type == JsonVal::Object &&
            text.at("rope_parameters").has("rope_theta")) {
            c.rope_theta = muse_detail::req_num(text.at("rope_parameters"), "rope_theta", kCtx);
        } else if (text.has("rope_theta") && text.at("rope_theta").type != JsonVal::Null) {
            c.rope_theta = muse_detail::req_num(text, "rope_theta", kCtx);
        } else {
            c.rope_theta = 500000.0;
        }

        c.rope_is_neox_style       = muse_detail::opt_bool(text, "rope_is_neox_style", true, kCtx);
        c.use_qk_norm              = muse_detail::opt_bool(text, "use_qk_norm", true, kCtx);
        c.use_attn_output_gate     = muse_detail::opt_bool(text, "use_attn_output_gate", true, kCtx);
        c.normalize_tok_embeddings = muse_detail::opt_bool(text, "normalize_tok_embeddings", true, kCtx);

        if (text.has("hidden_activation") && text.at("hidden_activation").type == JsonVal::String) {
            c.hidden_act = text.at("hidden_activation").str;
        } else {
            c.hidden_act = muse_detail::opt_str(text, "hidden_act", "silu", kCtx);
        }

        // Token IDs: prefer text_config, fall back to root wrapper, then official defaults.
        auto opt_tok_id = [&](const char* k, int def) -> int {
            if (text.has(k) && text.at(k).type != JsonVal::Null) return muse_detail::req_int(text, k, kCtx);
            if (&root != &text && root.has(k) && root.at(k).type != JsonVal::Null) return muse_detail::req_int(root, k, kCtx);
            return def;
        };
        c.bos_token_id   = opt_tok_id("bos_token_id", 200000);
        c.pad_token_id   = opt_tok_id("pad_token_id", 200018);
        c.image_token_id = opt_tok_id("image_token_id", 200012);
        c.video_token_id = opt_tok_id("video_token_id", 200013);

        // eos_token_id may be a scalar integer (200001) or an array ([200001, 200008]).
        const JsonVal* eos_val = nullptr;
        if (text.has("eos_token_id") && text.at("eos_token_id").type != JsonVal::Null) eos_val = &text.at("eos_token_id");
        else if (&root != &text && root.has("eos_token_id") && root.at("eos_token_id").type != JsonVal::Null) eos_val = &root.at("eos_token_id");
        if (eos_val) {
            c.eos_token_ids.clear();
            if (eos_val->is_integral_number()) {
                c.eos_token_id = (int)eos_val->as_int();
                c.eos_token_ids.push_back(c.eos_token_id);
            } else if (eos_val->type == JsonVal::Array && !eos_val->arr.empty()) {
                for (const auto& item : eos_val->arr) {
                    if (!item.is_integral_number()) {
                        throw std::runtime_error("MuseGlimmer: eos_token_id array must contain integers");
                    }
                    c.eos_token_ids.push_back((int)item.as_int());
                }
                c.eos_token_id = c.eos_token_ids[0];
            } else {
                throw std::runtime_error("MuseGlimmer: invalid eos_token_id");
            }
        }

        if (text.has("tie_word_embeddings") && text.at("tie_word_embeddings").type != JsonVal::Null) {
            c.tie_word_embeddings = muse_detail::opt_bool(text, "tie_word_embeddings", false, kCtx);
        } else {
            c.tie_word_embeddings = muse_detail::opt_bool(root, "tie_word_embeddings", false, kCtx);
        }

        // layer_types: required array of length num_hidden_layers ("sliding_attention" | "full_attention").
        if (!text.has("layer_types") || text.at("layer_types").type != JsonVal::Array) {
            throw std::runtime_error("MuseGlimmer: missing required array 'layer_types'");
        }
        c.layer_types.clear();
        c.layer_types.reserve(text.at("layer_types").arr.size());
        for (const auto& lt : text.at("layer_types").arr) {
            if (lt.type != JsonVal::String) {
                throw std::runtime_error("MuseGlimmer: layer_types entries must be strings");
            }
            if (lt.str != "sliding_attention" && lt.str != "full_attention") {
                throw std::runtime_error("MuseGlimmer: unsupported layer_types entry '" + lt.str + "'");
            }
            c.layer_types.push_back(lt.str);
        }

        // layer_rope_theta: vector<float> (0.0 = NoPE). Also accepts SGLang/HF `no_rope_layers` if layer_rope_theta absent.
        c.layer_rope_theta.clear();
        if (text.has("layer_rope_theta") && text.at("layer_rope_theta").type != JsonVal::Null) {
            if (text.at("layer_rope_theta").type != JsonVal::Array) {
                throw std::runtime_error("MuseGlimmer: layer_rope_theta must be an array");
            }
            c.layer_rope_theta.reserve(text.at("layer_rope_theta").arr.size());
            for (const auto& v : text.at("layer_rope_theta").arr) {
                if (v.type != JsonVal::Number || !std::isfinite(v.num) || v.num < 0.0) {
                    throw std::runtime_error("MuseGlimmer: layer_rope_theta entries must be non-negative numbers");
                }
                c.layer_rope_theta.push_back((float)v.num);
            }
        } else if (text.has("no_rope_layers") && text.at("no_rope_layers").type == JsonVal::Array) {
            c.layer_rope_theta.reserve(text.at("no_rope_layers").arr.size());
            for (const auto& v : text.at("no_rope_layers").arr) {
                if (!v.is_integral_number() || (v.as_int() != 0 && v.as_int() != 1)) {
                    throw std::runtime_error("MuseGlimmer: no_rope_layers entries must be 0 or 1");
                }
                c.layer_rope_theta.push_back(v.as_int() == 1 ? (float)c.rope_theta : 0.0f);
            }
        } else {
            throw std::runtime_error("MuseGlimmer: missing required array 'layer_rope_theta'");
        }

        muse_detail::detect_quant_format(root, text, packed_quant, hf_quant,
                                         c.quant_format, c.weight_group_size, c.kv_group_size, kCtx);
        c.validate();
        return c;
    }

    void validate() const {
        if (hidden_size <= 0 || intermediate_size <= 0 || num_hidden_layers <= 0) {
            throw std::runtime_error("MuseGlimmer: hidden_size, intermediate_size, num_hidden_layers must be > 0");
        }
        if (num_attention_heads <= 0 || num_key_value_heads <= 0 ||
            (num_attention_heads % num_key_value_heads) != 0) {
            throw std::runtime_error("MuseGlimmer: invalid attention/KV head counts");
        }
        if (head_dim <= 0 || (head_dim % 2) != 0) {
            throw std::runtime_error("MuseGlimmer: head_dim must be a positive even integer");
        }
        if (vocab_size <= 0 || max_position_embeddings <= 0 || sliding_window <= 0) {
            throw std::runtime_error("MuseGlimmer: vocab_size, max_position_embeddings, sliding_window must be > 0");
        }
        if (!(rms_norm_eps > 0.0f) || !(post_norm_eps > 0.0f) || !(qk_scale_factor > 0.0f) ||
            !(output_multiplier > 0.0) || !(final_logit_softcapping > 0.0f) || !(rope_theta > 0.0)) {
            throw std::runtime_error("MuseGlimmer: norm eps / scaling / softcap / rope_theta must be > 0");
        }
        if (hidden_act != "silu") {
            throw std::runtime_error("MuseGlimmer: unsupported hidden_act '" + hidden_act + "' (expected 'silu')");
        }
        if ((int)layer_types.size() != num_hidden_layers) {
            throw std::runtime_error("MuseGlimmer: layer_types length (" + std::to_string(layer_types.size()) +
                                     ") != num_hidden_layers (" + std::to_string(num_hidden_layers) + ")");
        }
        if ((int)layer_rope_theta.size() != num_hidden_layers) {
            throw std::runtime_error("MuseGlimmer: layer_rope_theta length (" + std::to_string(layer_rope_theta.size()) +
                                     ") != num_hidden_layers (" + std::to_string(num_hidden_layers) + ")");
        }
        if (bos_token_id < 0 || bos_token_id >= vocab_size ||
            pad_token_id < 0 || pad_token_id >= vocab_size) {
            throw std::runtime_error("MuseGlimmer: bos_token_id / pad_token_id out of vocab_size range");
        }
        for (int eid : eos_token_ids) {
            if (eid < 0 || eid >= vocab_size) {
                throw std::runtime_error("MuseGlimmer: eos_token_id out of vocab_size range");
            }
        }
        if (quant_format == MuseQuantFormat::FRACTIONAL_Q4 && weight_group_size != 256) {
            throw std::runtime_error("MuseGlimmer: fractional_q4 requires weight_group_size=256");
        }
        if (quant_format == MuseQuantFormat::NVFP4 && weight_group_size != 16) {
            throw std::runtime_error("MuseGlimmer: NVFP4 requires weight_group_size=16");
        }
    }
};

struct MuseDFlashConfig {
    int hidden_size = 6656;
    int intermediate_size = 19968;
    int num_hidden_layers = 5;
    int num_attention_heads = 32;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int vocab_size = 202048;
    float rms_norm_eps = 1e-5f;
    double rope_theta = 500000.0;
    int sliding_window = 2048;
    int block_size = 16;
    int mask_token_id = 201818;
    std::vector<int> target_layer_ids = {1, 13, 25, 37, 49};
    int conv_kernel_size = 2;
    int conv_group_size = 16;
    int selector_rank = 256;
    int selector_top_k = 16;
    bool is_causal = false;
    double output_multiplier = 0.19611613513818404;
    float final_logit_softcapping = 20.0f;
    MuseQuantFormat quant_format = MuseQuantFormat::BF16;
    int weight_group_size = 0;

    static MuseDFlashConfig from_dir(const std::string& draft_dir, const MuseGlimmerConfig* target = nullptr) {
        const std::filesystem::path dir(draft_dir);
        JsonVal root;
        if (!muse_detail::read_optional_json_file(dir / "config.json", root)) {
            throw std::runtime_error("MuseDFlash: missing config.json in " + draft_dir);
        }
        JsonVal packed_q, hf_q, exl3_q;
        const bool has_packed = muse_detail::read_optional_json_file(dir / "packed_quant_config.json", packed_q);
        const bool has_hf_q = muse_detail::read_optional_json_file(dir / "hf_quant_config.json", hf_q);
        const bool has_exl3_q = !has_hf_q && muse_detail::read_optional_json_file(dir / "quantization_config.json", exl3_q);
        return from_json(root, target, has_packed ? &packed_q : nullptr,
                         has_hf_q ? &hf_q : (has_exl3_q ? &exl3_q : nullptr));
    }

    static MuseDFlashConfig from_json_text(const std::string& config_json,
                                           const MuseGlimmerConfig* target = nullptr,
                                           const std::string& packed_quant_json = "",
                                           const std::string& hf_quant_json = "") {
        JsonVal root;
        if (!JsonParser::try_parse_strict(config_json, root) || root.type != JsonVal::Object) {
            throw std::runtime_error("MuseDFlash: malformed config.json");
        }
        JsonVal packed_q, hf_q;
        const JsonVal* pq_ptr = nullptr;
        const JsonVal* hq_ptr = nullptr;
        if (!packed_quant_json.empty()) {
            if (!JsonParser::try_parse_strict(packed_quant_json, packed_q) || packed_q.type != JsonVal::Object) {
                throw std::runtime_error("MuseDFlash: malformed packed_quant_config.json");
            }
            pq_ptr = &packed_q;
        }
        if (!hf_quant_json.empty()) {
            if (!JsonParser::try_parse_strict(hf_quant_json, hf_q) || hf_q.type != JsonVal::Object) {
                throw std::runtime_error("MuseDFlash: malformed hf_quant_config.json");
            }
            hq_ptr = &hf_q;
        }
        return from_json(root, target, pq_ptr, hq_ptr);
    }

    static MuseDFlashConfig from_json(const JsonVal& root,
                                      const MuseGlimmerConfig* target = nullptr,
                                      const JsonVal* packed_quant = nullptr,
                                      const JsonVal* hf_quant = nullptr) {
        constexpr const char* kCtx = "MuseDFlash";
        if (root.type != JsonVal::Object) {
            throw std::runtime_error("MuseDFlash: config root must be a JSON object");
        }
        bool valid_arch = false;
        if (root.has("architectures") && root.at("architectures").type == JsonVal::Array) {
            for (const auto& a : root.at("architectures").arr) {
                if (a.type == JsonVal::String &&
                    (a.str == "DFlash2DraftModel" || a.str == "MuseGlimmerAssistantModel" ||
                     a.str == "DFlash2BeamDraftModel" || a.str == "DFlashDraftModel")) {
                    valid_arch = true;
                }
            }
        }
        if (!valid_arch) {
            throw std::runtime_error("MuseDFlash: architectures must contain DFlash2DraftModel or MuseGlimmerAssistantModel");
        }

        MuseDFlashConfig c;
        c.hidden_size         = muse_detail::req_int(root, "hidden_size", kCtx);
        c.intermediate_size   = muse_detail::req_int(root, "intermediate_size", kCtx);
        c.num_hidden_layers   = muse_detail::req_int(root, "num_hidden_layers", kCtx);
        c.num_attention_heads = muse_detail::req_int(root, "num_attention_heads", kCtx);
        c.num_key_value_heads = muse_detail::req_int(root, "num_key_value_heads", kCtx);
        c.head_dim            = muse_detail::req_int(root, "head_dim", kCtx);
        c.vocab_size          = muse_detail::opt_int(root, "vocab_size", target ? target->vocab_size : 202048, kCtx);
        c.rms_norm_eps        = (float)muse_detail::opt_num(root, "rms_norm_eps", 1e-5, kCtx);
        c.sliding_window      = muse_detail::opt_int(root, "sliding_window", 2048, kCtx);

        if (root.has("rope_parameters") && root.at("rope_parameters").type == JsonVal::Object &&
            root.at("rope_parameters").has("rope_theta")) {
            c.rope_theta = muse_detail::req_num(root.at("rope_parameters"), "rope_theta", kCtx);
        } else {
            c.rope_theta = muse_detail::opt_num(root, "rope_theta", 500000.0, kCtx);
        }

        if (!root.has("dflash_config") || root.at("dflash_config").type != JsonVal::Object) {
            throw std::runtime_error("MuseDFlash: missing required 'dflash_config' object");
        }
        const auto& dc = root.at("dflash_config");
        c.block_size       = muse_detail::req_int(dc, "block_size", kCtx);
        c.mask_token_id    = muse_detail::req_int(dc, "mask_token_id", kCtx);
        c.conv_kernel_size = muse_detail::opt_int(dc, "conv_kernel_size", 2, kCtx);
        c.conv_group_size  = muse_detail::opt_int(dc, "conv_group_size", 16, kCtx);
        c.selector_rank    = muse_detail::req_int(dc, "selector_rank", kCtx);
        c.selector_top_k   = muse_detail::req_int(dc, "selector_top_k", kCtx);
        c.is_causal        = muse_detail::opt_bool(dc, "is_causal",
                                 muse_detail::opt_bool(root, "is_causal", false, kCtx), kCtx);
        c.output_multiplier = muse_detail::opt_num(dc, "output_multiplier",
                                  target ? target->output_multiplier : 0.19611613513818404, kCtx);
        c.final_logit_softcapping = (float)muse_detail::opt_num(dc, "final_logit_softcapping",
                                        target ? (double)target->final_logit_softcapping : 20.0, kCtx);

        if (!dc.has("target_layer_ids") || dc.at("target_layer_ids").type != JsonVal::Array ||
            dc.at("target_layer_ids").arr.empty()) {
            throw std::runtime_error("MuseDFlash: dflash_config requires non-empty 'target_layer_ids'");
        }
        c.target_layer_ids.clear();
        for (const auto& v : dc.at("target_layer_ids").arr) {
            if (!v.is_integral_number()) {
                throw std::runtime_error("MuseDFlash: target_layer_ids must contain integers");
            }
            c.target_layer_ids.push_back((int)v.as_int());
        }

        int kv_gs_unused = 32;
        muse_detail::detect_quant_format(root, root, packed_quant, hf_quant,
                                         c.quant_format, c.weight_group_size, kv_gs_unused, kCtx);
        c.validate(target);
        return c;
    }

    void validate(const MuseGlimmerConfig* target = nullptr) const {
        if (hidden_size <= 0 || intermediate_size <= 0 || num_hidden_layers <= 0) {
            throw std::runtime_error("MuseDFlash: invalid layer/hidden dimensions");
        }
        if (num_attention_heads <= 0 || num_key_value_heads <= 0 ||
            (num_attention_heads % num_key_value_heads) != 0) {
            throw std::runtime_error("MuseDFlash: invalid attention/KV head counts");
        }
        if (head_dim <= 0 || (head_dim % 2) != 0) {
            throw std::runtime_error("MuseDFlash: head_dim must be a positive even integer");
        }
        if (block_size < 2 || sliding_window <= 0 || !(rms_norm_eps > 0.0f) || !(rope_theta > 0.0)) {
            throw std::runtime_error("MuseDFlash: invalid block_size / sliding_window / eps / rope_theta");
        }
        if (mask_token_id < 0 || mask_token_id >= vocab_size) {
            throw std::runtime_error("MuseDFlash: mask_token_id out of vocab range");
        }
        if (conv_kernel_size < 1 || conv_group_size <= 0 || (hidden_size % conv_group_size) != 0) {
            throw std::runtime_error("MuseDFlash: invalid conv_kernel_size or conv_group_size does not divide hidden_size");
        }
        if (selector_rank <= 0 || selector_top_k < 1) {
            throw std::runtime_error("MuseDFlash: selector_rank and selector_top_k must be > 0");
        }
        if (target_layer_ids.empty()) {
            throw std::runtime_error("MuseDFlash: target_layer_ids must be non-empty");
        }
        for (size_t i = 0; i < target_layer_ids.size(); ++i) {
            const int L = target_layer_ids[i];
            if (L < 0) throw std::runtime_error("MuseDFlash: negative target_layer_id");
            if (target && L >= target->num_hidden_layers) {
                throw std::runtime_error("MuseDFlash: target_layer_id " + std::to_string(L) +
                                         " out of range for target num_hidden_layers=" +
                                         std::to_string(target->num_hidden_layers));
            }
            for (size_t j = 0; j < i; ++j) {
                if (target_layer_ids[j] == L) {
                    throw std::runtime_error("MuseDFlash: duplicate target_layer_id " + std::to_string(L));
                }
            }
        }
        if (target) {
            if (hidden_size != target->hidden_size) {
                throw std::runtime_error("MuseDFlash: hidden_size != target hidden_size");
            }
            if (vocab_size != target->vocab_size) {
                throw std::runtime_error("MuseDFlash: vocab_size != target vocab_size");
            }
        }
    }
};

} // namespace xe2
