// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Runtime PEFT LoRA loader for Meta Muse Glimmer 1.5 (dense hybrid 52L, all 8 linear projections + optional lm_head).
// Fail-closed: every tensor in adapter_model.safetensors must be a complete LoRA A/B pair on one of the 8 dense
// layer projections or lm_head, with exact geometry checks against MuseGlimmerConfig. Embeddings and vision tensors
// are rejected cleanly.

#include "qwen4_lora.hpp"
#include "xefitq_v4_lora.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <map>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace xe2 {

inline constexpr int kMuseLoraMaxRank = kQwen4LoraMaxRank;

enum class MuseLoraModule : int {
    QProj = 0,       // self_attn.q_proj
    KProj = 1,       // self_attn.k_proj
    VProj = 2,       // self_attn.v_proj
    AttnGateProj = 3,// self_attn.gate_proj or self_attn.output_gate_proj
    OProj = 4,       // self_attn.o_proj
    MlpGateProj = 5, // mlp.gate_proj
    MlpUpProj = 6,   // mlp.up_proj
    MlpDownProj = 7, // mlp.down_proj
    Count = 8
};

inline constexpr int muse_lora_module_index(MuseLoraModule m) { return static_cast<int>(m); }
inline constexpr size_t muse_lora_module_count() { return static_cast<size_t>(MuseLoraModule::Count); }

inline const char* muse_lora_module_name(MuseLoraModule m) {
    switch (m) {
        case MuseLoraModule::QProj: return "self_attn.q_proj";
        case MuseLoraModule::KProj: return "self_attn.k_proj";
        case MuseLoraModule::VProj: return "self_attn.v_proj";
        case MuseLoraModule::AttnGateProj: return "self_attn.gate_proj";
        case MuseLoraModule::OProj: return "self_attn.o_proj";
        case MuseLoraModule::MlpGateProj: return "mlp.gate_proj";
        case MuseLoraModule::MlpUpProj: return "mlp.up_proj";
        case MuseLoraModule::MlpDownProj: return "mlp.down_proj";
        case MuseLoraModule::Count: break;
    }
    return "unknown";
}

struct MuseLoraModelSpec {
    int hidden_size = 6656;
    int num_layers = 52;
    int num_heads = 32;
    int num_kv_heads = 2;
    int head_dim = 128;
    int intermediate_size = 19968;
    int vocab_size = 202048;

    int q_dim() const { return num_heads * head_dim; }
    int kv_dim() const { return num_kv_heads * head_dim; }
};

struct MuseLoraProjection {
    int layer = -1;
    MuseLoraModule module = MuseLoraModule::QProj;
    int rank = 0;
    int in_dim = 0;
    int out_dim = 0;
    std::vector<float> a; // [rank, in_dim], row-major FP32
    std::vector<float> b; // [out_dim, rank], row-major FP32
};

struct MuseLoraAdapter {
    int rank = 0;
    double lora_alpha = 0.0;
    float scale = 0.0f; // (lora_alpha / rank) * user_scale
    std::vector<MuseLoraProjection> projections;
    bool has_lm_head = false;
    MuseLoraProjection lm_head;

    size_t param_count() const {
        size_t n = 0;
        for (const auto& p : projections) n += p.a.size() + p.b.size();
        if (has_lm_head) n += lm_head.a.size() + lm_head.b.size();
        return n;
    }
};

namespace detail {

struct MuseLoraKey {
    int layer = -1;
    MuseLoraModule module = MuseLoraModule::QProj;
    bool b_matrix = false;
};

inline bool parse_muse_lora_key(const std::string& key, MuseLoraKey& out) {
    static const char* kPrefixes[] = {
        "base_model.model.model.language_model.layers.",
        "base_model.model.model.layers.",
        "model.language_model.layers.",
        "model.layers.",
    };
    for (const char* pfx_c : kPrefixes) {
        const std::string pfx(pfx_c);
        if (key.rfind(pfx, 0) != 0) continue;
        size_t pos = pfx.size();
        int layer = -1;
        if (!parse_decimal_int(key, pos, layer)) return false;
        if (pos >= key.size() || key[pos] != '.') return false;
        ++pos;

        MuseLoraModule module = MuseLoraModule::QProj;
        bool section_ok = false;
        auto match_tok = [&](const char* tok) -> bool {
            const size_t len = std::strlen(tok);
            if (key.compare(pos, len, tok) == 0) {
                pos += len;
                return true;
            }
            return false;
        };
        if (match_tok("self_attn.")) {
            if (match_tok("q_proj")) { module = MuseLoraModule::QProj; section_ok = true; }
            else if (match_tok("k_proj")) { module = MuseLoraModule::KProj; section_ok = true; }
            else if (match_tok("v_proj")) { module = MuseLoraModule::VProj; section_ok = true; }
            else if (match_tok("gate_proj") || match_tok("output_gate_proj")) { module = MuseLoraModule::AttnGateProj; section_ok = true; }
            else if (match_tok("o_proj")) { module = MuseLoraModule::OProj; section_ok = true; }
        } else if (match_tok("mlp.")) {
            if (match_tok("gate_proj")) { module = MuseLoraModule::MlpGateProj; section_ok = true; }
            else if (match_tok("up_proj")) { module = MuseLoraModule::MlpUpProj; section_ok = true; }
            else if (match_tok("down_proj")) { module = MuseLoraModule::MlpDownProj; section_ok = true; }
        }
        if (!section_ok) return false;
        if (pos >= key.size() || key[pos] != '.') return false;
        ++pos;

        bool b_matrix = false;
        if (match_tok("lora_A.weight") || match_tok("lora_A.default.weight")) {
            b_matrix = false;
        } else if (match_tok("lora_B.weight") || match_tok("lora_B.default.weight")) {
            b_matrix = true;
        } else {
            return false;
        }
        if (pos != key.size()) return false;
        out = {layer, module, b_matrix};
        return true;
    }
    return false;
}

inline bool is_muse_supported_target_name(const std::string& t) {
    return t == "q_proj" || t == "k_proj" || t == "v_proj" || t == "o_proj" ||
           t == "gate_proj" || t == "output_gate_proj" ||
           t == "up_proj" || t == "down_proj" || t == "lm_head";
}

inline void muse_expected_shape(const MuseLoraModelSpec& spec, MuseLoraModule module, int& in_dim, int& out_dim) {
    switch (module) {
        case MuseLoraModule::QProj:
        case MuseLoraModule::AttnGateProj:
            in_dim = spec.hidden_size; out_dim = spec.q_dim(); return;
        case MuseLoraModule::KProj:
        case MuseLoraModule::VProj:
            in_dim = spec.hidden_size; out_dim = spec.kv_dim(); return;
        case MuseLoraModule::OProj:
            in_dim = spec.q_dim(); out_dim = spec.hidden_size; return;
        case MuseLoraModule::MlpGateProj:
        case MuseLoraModule::MlpUpProj:
            in_dim = spec.hidden_size; out_dim = spec.intermediate_size; return;
        case MuseLoraModule::MlpDownProj:
            in_dim = spec.intermediate_size; out_dim = spec.hidden_size; return;
        case MuseLoraModule::Count: break;
    }
    throw std::runtime_error("Fail-closed: invalid Muse LoRA module enum");
}

} // namespace detail

inline MuseLoraAdapter load_muse_lora_adapter(const std::string& adapter_dir,
                                              const MuseLoraModelSpec& spec,
                                              float user_scale = 1.0f) {
    if (adapter_dir.empty()) throw std::runtime_error("Fail-closed: empty Muse LoRA adapter directory");
    if (!std::isfinite(user_scale)) throw std::runtime_error("Fail-closed: --lora-scale must be finite");
    if (spec.hidden_size <= 0 || spec.num_layers <= 0 || spec.intermediate_size <= 0 || spec.vocab_size <= 0) {
        throw std::runtime_error("Fail-closed: invalid MuseLoraModelSpec");
    }

    const std::string cfg_path = adapter_dir + "/adapter_config.json";
    std::ifstream cf(cfg_path);
    if (!cf) throw std::runtime_error("Fail-closed: Muse LoRA adapter_config.json not found in " + adapter_dir);
    std::string cfg_text((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    JsonVal cfg;
    if (!JsonParser::try_parse_strict(cfg_text, cfg, true) || cfg.type != JsonVal::Object) {
        throw std::runtime_error("Fail-closed: Muse LoRA adapter_config.json must be a valid JSON object");
    }

    if (cfg.has("peft_type") && cfg.at("peft_type").type == JsonVal::String && cfg.at("peft_type").str != "LORA") {
        throw std::runtime_error("Fail-closed: unsupported PEFT type '" + cfg.at("peft_type").str + "' (expected LORA)");
    }
    if (cfg.has("use_rslora") && cfg.at("use_rslora").type == JsonVal::Bool && cfg.at("use_rslora").b) {
        throw std::runtime_error("Fail-closed: use_rslora=true is not supported");
    }
    if (cfg.has("use_dora") && cfg.at("use_dora").type == JsonVal::Bool && cfg.at("use_dora").b) {
        throw std::runtime_error("Fail-closed: use_dora=true is not supported");
    }
    if (cfg.has("bias") && cfg.at("bias").type == JsonVal::String &&
        cfg.at("bias").str != "none" && cfg.at("bias").str != "None") {
        throw std::runtime_error("Fail-closed: LoRA bias='" + cfg.at("bias").str + "' is not supported (expected 'none')");
    }

    const int64_t r64 = detail::json_required_int(cfg, "r");
    if (r64 < 1 || r64 > kMuseLoraMaxRank) {
        throw std::runtime_error("Fail-closed: Muse LoRA rank r=" + std::to_string(r64) +
                                 " out of range [1, " + std::to_string(kMuseLoraMaxRank) + "]");
    }
    if (!cfg.has("lora_alpha") || cfg.at("lora_alpha").type != JsonVal::Number) {
        throw std::runtime_error("Fail-closed: Muse LoRA adapter_config.json missing numeric 'lora_alpha'");
    }
    const double alpha = cfg.at("lora_alpha").num;
    if (!std::isfinite(alpha)) throw std::runtime_error("Fail-closed: Muse LoRA lora_alpha must be finite");

    if (cfg.has("target_modules")) {
        const JsonVal& tm = cfg.at("target_modules");
        auto check_tm = [](const std::string& s, bool allow_regex) {
            if (detail::is_muse_supported_target_name(s)) return;
            if (allow_regex) {
                // PEFT regex target_modules: validate it compiles and never matches embed_tokens / vision_tower.
                // Every tensor key in adapter_model.safetensors is still strictly parsed & shape-checked below.
                try {
                    const std::regex re(s);
                    static const char* kForbidden[] = {
                        "model.language_model.embed_tokens",
                        "model.vision_tower.layers.0.self_attn.q_proj",
                        "embed_tokens",
                    };
                    for (const char* f : kForbidden) {
                        if (std::regex_search(f, re)) {
                            throw std::runtime_error("Fail-closed: Muse LoRA target_modules regex matches forbidden path '" + std::string(f) + "'");
                        }
                    }
                    return;
                } catch (const std::regex_error&) {}
            }
            throw std::runtime_error("Fail-closed: unsupported Muse LoRA target module '" + s +
                "' (supported: q_proj, k_proj, v_proj, o_proj, gate_proj, output_gate_proj, up_proj, down_proj, lm_head)");
        };
        if (tm.type == JsonVal::Array) {
            for (const auto& v : tm.arr) {
                if (v.type != JsonVal::String) throw std::runtime_error("Fail-closed: target_modules entries must be strings");
                check_tm(v.str, false);
            }
        } else if (tm.type == JsonVal::String) {
            check_tm(tm.str, true);
        }
    }

    const std::string st_path = adapter_dir + "/adapter_model.safetensors";
    SafetensorsStore st;
    st.open_file(st_path);
    if (st.num_tensors() == 0) {
        throw std::runtime_error("Fail-closed: Muse LoRA adapter_model.safetensors is empty in " + adapter_dir);
    }

    MuseLoraAdapter out;
    out.rank = (int)r64;
    out.lora_alpha = alpha;
    out.scale = (float)((alpha / (double)out.rank) * (double)user_scale);

    struct Pair {
        bool has_a = false, has_b = false;
        std::vector<float> a, b;
        int rank_a = 0, in_dim = 0, out_dim = 0, rank_b = 0;
    };
    std::map<std::pair<int, int>, Pair> pairs;
    Pair lmh_pair;

    for (const auto& kv : st.tensors()) {
        const std::string& key = kv.first;
        const TensorView& tv = kv.second;
        if (tv.shape.size() != 2) {
            throw std::runtime_error("Fail-closed: Muse LoRA tensor '" + key + "' must be 2D");
        }
        bool is_b = false;
        if (detail::parse_lm_head_key(key, is_b)) {
            if (is_b) {
                if (lmh_pair.has_b) throw std::runtime_error("Fail-closed: duplicate lm_head lora_B");
                lmh_pair.has_b = true;
                lmh_pair.out_dim = (int)tv.shape[0];
                lmh_pair.rank_b = (int)tv.shape[1];
                lmh_pair.b = detail::tensor_to_f32(tv, key);
            } else {
                if (lmh_pair.has_a) throw std::runtime_error("Fail-closed: duplicate lm_head lora_A");
                lmh_pair.has_a = true;
                lmh_pair.rank_a = (int)tv.shape[0];
                lmh_pair.in_dim = (int)tv.shape[1];
                lmh_pair.a = detail::tensor_to_f32(tv, key);
            }
            continue;
        }
        detail::MuseLoraKey lk;
        if (!detail::parse_muse_lora_key(key, lk)) {
            throw std::runtime_error("Fail-closed: unsupported Muse LoRA tensor key '" + key + "'");
        }
        if (lk.layer < 0 || lk.layer >= spec.num_layers) {
            throw std::runtime_error("Fail-closed: Muse LoRA layer " + std::to_string(lk.layer) +
                                     " out of range [0, " + std::to_string(spec.num_layers) + ")");
        }
        auto& pr = pairs[{lk.layer, muse_lora_module_index(lk.module)}];
        if (lk.b_matrix) {
            if (pr.has_b) throw std::runtime_error("Fail-closed: duplicate lora_B for " + key);
            pr.has_b = true;
            pr.out_dim = (int)tv.shape[0];
            pr.rank_b = (int)tv.shape[1];
            pr.b = detail::tensor_to_f32(tv, key);
        } else {
            if (pr.has_a) throw std::runtime_error("Fail-closed: duplicate lora_A for " + key);
            pr.has_a = true;
            pr.rank_a = (int)tv.shape[0];
            pr.in_dim = (int)tv.shape[1];
            pr.a = detail::tensor_to_f32(tv, key);
        }
    }

    if (pairs.empty() && !lmh_pair.has_a && !lmh_pair.has_b) {
        throw std::runtime_error("Fail-closed: Muse LoRA adapter_model.safetensors contains no adapter weights");
    }

    for (auto& kv : pairs) {
        const int layer = kv.first.first;
        const auto mod = static_cast<MuseLoraModule>(kv.first.second);
        auto& pr = kv.second;
        if (!pr.has_a || !pr.has_b) {
            throw std::runtime_error("Fail-closed: incomplete Muse LoRA A/B pair at layer " +
                                     std::to_string(layer) + " " + muse_lora_module_name(mod));
        }
        int exp_in = 0, exp_out = 0;
        detail::muse_expected_shape(spec, mod, exp_in, exp_out);
        if (pr.rank_a != out.rank || pr.rank_b != out.rank || pr.in_dim != exp_in || pr.out_dim != exp_out) {
            throw std::runtime_error("Fail-closed: Muse LoRA shape mismatch at layer " + std::to_string(layer) + " " +
                                     muse_lora_module_name(mod) + ": got A[" + std::to_string(pr.rank_a) + "," +
                                     std::to_string(pr.in_dim) + "] B[" + std::to_string(pr.out_dim) + "," +
                                     std::to_string(pr.rank_b) + "], expected r=" + std::to_string(out.rank) +
                                     " in=" + std::to_string(exp_in) + " out=" + std::to_string(exp_out));
        }
        MuseLoraProjection proj;
        proj.layer = layer;
        proj.module = mod;
        proj.rank = out.rank;
        proj.in_dim = exp_in;
        proj.out_dim = exp_out;
        proj.a = std::move(pr.a);
        proj.b = std::move(pr.b);
        out.projections.push_back(std::move(proj));
    }

    if (lmh_pair.has_a || lmh_pair.has_b) {
        if (!lmh_pair.has_a || !lmh_pair.has_b) {
            throw std::runtime_error("Fail-closed: incomplete Muse LoRA lm_head A/B pair");
        }
        if (lmh_pair.rank_a != out.rank || lmh_pair.rank_b != out.rank ||
            lmh_pair.in_dim != spec.hidden_size || lmh_pair.out_dim != spec.vocab_size) {
            throw std::runtime_error("Fail-closed: Muse LoRA lm_head shape mismatch");
        }
        out.has_lm_head = true;
        out.lm_head.layer = -1;
        out.lm_head.rank = out.rank;
        out.lm_head.in_dim = spec.hidden_size;
        out.lm_head.out_dim = spec.vocab_size;
        out.lm_head.a = std::move(lmh_pair.a);
        out.lm_head.b = std::move(lmh_pair.b);
    }
    return out;
}

// Guard for fused pair_dec_gateup_silu / silu_down on Muse-30B (#431/#435):
// disabled whenever mlp.down_proj carries an active LoRA adapter or XE_XEFITQ_NO_FUSE=1.
inline constexpr bool muse_xefitq_can_fuse_mlp_down(bool has_down_lora,
                                                    const XeFitqV4EnvFlags& env) noexcept {
    return xefitq_can_fuse_silu_down(has_down_lora, env);
}

// Load-time rotated XeFITQ v4 LoRA plan for one Muse projection.
struct MuseXeFitqLoraPlan {
    XeFitqLoraMode mode = XeFitqLoraMode::Disabled;
    int h_mode = 0;
    uint32_t rank = 0;
    uint32_t in_dim = 0;
    uint32_t out_dim = 0;
    std::vector<float> a_rot; // [rank, in_dim] = H_in(A * suh_inv)
    std::vector<float> b_rot; // [out_dim, rank] = H_out(B / svh) when DoubleFused, else empty
    std::vector<float> b_raw; // [out_dim, rank] unrotated B for post-H_out merge (h_mode == 0)

    bool active() const noexcept { return mode != XeFitqLoraMode::Disabled && rank > 0; }
};

inline MuseXeFitqLoraPlan prepare_muse_xefitq_lora(
    const MuseLoraProjection& proj,
    float lora_scale,
    uint32_t in_hadamard_dim,
    uint8_t out_hadamard_dim,
    std::span<const float> suh_f32,
    std::span<const float> svh_f32,
    const XeFitqV4EnvFlags& env = read_xefitq_v4_env_flags()) {
    MuseXeFitqLoraPlan plan;
    bool svh_has_zero = false;
    for (float v : svh_f32) {
        if (v == 0.0f) { svh_has_zero = true; break; }
    }
    const uint32_t r = (proj.rank > 0) ? static_cast<uint32_t>(proj.rank) : 0u;
    plan.mode = select_xefitq_lora_mode(r, lora_scale, out_hadamard_dim, svh_has_zero, env);
    plan.h_mode = xefitq_lora_h_mode(plan.mode, out_hadamard_dim);
    if (plan.mode == XeFitqLoraMode::Disabled) return plan;

    plan.rank = r;
    plan.in_dim = static_cast<uint32_t>(proj.in_dim);
    plan.out_dim = static_cast<uint32_t>(proj.out_dim);
    const std::span<const float> suh_in =
        (suh_f32.size() >= plan.in_dim) ? suh_f32.first(plan.in_dim) : std::span<const float>{};
    const std::span<const float> svh_out =
        (svh_f32.size() >= plan.out_dim) ? svh_f32.first(plan.out_dim) : std::span<const float>{};
    plan.a_rot = precompute_xefitq_lora_a_rot(proj.a, plan.rank, plan.in_dim, 1.0f, in_hadamard_dim, suh_in);
    plan.b_raw = proj.b;
    if (plan.mode == XeFitqLoraMode::DoubleFused && out_hadamard_dim != 0u &&
        (plan.out_dim % out_hadamard_dim) == 0u) {
        plan.b_rot = precompute_xefitq_lora_b_rot(proj.b, plan.out_dim, plan.rank, out_hadamard_dim, svh_out);
    }
    return plan;
}

} // namespace xe2
