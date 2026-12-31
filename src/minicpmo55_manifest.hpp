// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "minicpmo55_config.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xe2 {

// Canonical MiniCPM-o 5.5 duplex special token IDs (base revision 34ee18cb).
// Resolved and verified against the active tokenizer / base-5.5 metadata overlay before admission.
struct MiniCPMO55TokenTable {
    int32_t endoftext = 248044;
    int32_t im_start = 248045;
    int32_t im_end = 248046;
    int32_t tool_call_start = 248058;
    int32_t tool_call_end = 248059;
    int32_t tool_response_start = 248066;
    int32_t tool_response_end = 248067;
    int32_t think_start = 248068;
    int32_t think_end = 248069;
    int32_t unk_image_placeholder = 248077; // FC display alias: image placeholder (<unk>)
    int32_t image_start = 248078;           // <image>
    int32_t image_end = 248079;             // </image>
    int32_t slice_start = 248088;           // <slice>
    int32_t slice_end = 248089;             // </slice>
    int32_t unit_start = 248094;            // <unit>
    int32_t unit_end = 248095;              // </unit>
    int32_t audio_placeholder = 248096;     // FC display alias: audio placeholder (<|audio|>)
    int32_t spk_bos = 248097;
    int32_t spk = 248098;
    int32_t spk_eos = 248099;
    int32_t tts_bos = 248100;               // <|tts_bos|> (audio BOS for Talker)
    int32_t tts_eos = 248101;               // <|tts_eos|> (text EOS for Talker)
    int32_t listen = 248102;                // <|listen|>
    int32_t speak = 248103;                 // <|speak|>
    int32_t interrupt = 248104;             // <|interrupt|>
    int32_t chunk_bos = 248113;             // <|chunk_bos|>
    int32_t chunk_eos = 248114;             // <|chunk_eos|> (FC display alias: SPOKEN_SLOT_EOS)
    int32_t chunk_tts_bos = 248115;         // <|chunk_tts_bos|>
    int32_t chunk_tts_eos = 248116;         // <|chunk_tts_eos|>
    int32_t tts_pad = 248117;               // <|tts_pad|>
    int32_t turn_eos = 248143;              // <|turn_eos|> (FC display alias: SPOKEN_TURN_EOS)
    // 5.5 slot & event tokens (IDs 248144..248167, intentionally outside tts.emb_text[248144])
    int32_t user_video_slot_start = 248144; // <user_video_slot>
    int32_t user_video_slot_end = 248145;   // </user_video_slot>
    int32_t user_audio_slot_start = 248146; // <user_audio_slot>
    int32_t user_audio_slot_end = 248147;   // </user_audio_slot>
    int32_t input_event_slot_start = 248148;// <input_event_slot>
    int32_t input_event_slot_end = 248149;  // </input_event_slot>
    int32_t tool_response_event_start = 248150;
    int32_t tool_response_event_end = 248151;
    int32_t tool_call_id_start = 248152;
    int32_t tool_call_id_end = 248153;
    int32_t tool_started = 248154;
    int32_t event_budget_reached = 248155;
    int32_t tool_response_streaming = 248156;
    int32_t standalone_event_start = 248157;
    int32_t standalone_event_end = 248158;
    int32_t ai_spoken_slot_start = 248159;  // <ai_spoken_slot>
    int32_t ai_spoken_slot_end = 248160;    // </ai_spoken_slot>
    int32_t ai_non_spoken_slot_start = 248161;
    int32_t ai_non_spoken_slot_end = 248162;
    int32_t no_action = 248163;             // <|no_action|>
    int32_t non_spoken_eos = 248164;        // <|non_spoken_eos|>
    int32_t non_spoken_budget_reached = 248165;
    int32_t non_spoken_hold = 248166;
    int32_t non_spoken_abort = 248167;

    static constexpr int32_t kTtsTextVocabLimit = 248144;
    static constexpr int32_t kLlmVocabSize = 248168;

    bool is_valid_tts_text_id(int32_t id) const {
        return id >= 0 && id < kTtsTextVocabLimit;
    }

    // No-FC slot boundary mask covers exactly these 6 IDs (excludes non-spoken slot pair).
    std::array<int32_t, 6> nofc_slot_mask_ids() const {
        return {
            user_video_slot_start, user_video_slot_end,
            user_audio_slot_start, user_audio_slot_end,
            ai_spoken_slot_start, ai_spoken_slot_end
        };
    }

    // Validate every required 5.5 added token against a tokenizer.json added_tokens array.
    static MiniCPMO55TokenTable validate_from_tokenizer_json(const JsonVal& tok_root) {
        if (tok_root.type != JsonVal::Object || !tok_root.has("added_tokens") ||
            tok_root.at("added_tokens").type != JsonVal::Array) {
            throw std::runtime_error("MiniCPM-o 5.5 manifest: tokenizer.json missing added_tokens array");
        }
        std::unordered_map<std::string, int32_t> by_name;
        int32_t max_id = -1;
        for (const auto& entry : tok_root.at("added_tokens").arr) {
            if (entry.type != JsonVal::Object || !entry.has("content") || !entry.has("id")) continue;
            const std::string content = entry.at("content").as_str();
            const int32_t id = static_cast<int32_t>(entry.at("id").as_int(-1));
            by_name[content] = id;
            if (id > max_id) max_id = id;
        }
        MiniCPMO55TokenTable t;
        auto req = [&](const char* name, int32_t expected_id) {
            auto it = by_name.find(name);
            if (it == by_name.end()) {
                throw std::runtime_error(std::string("MiniCPM-o 5.5 manifest: tokenizer missing required 5.5 token ") +
                                         name + " (expected ID " + std::to_string(expected_id) +
                                         "; W4 revisions need --base-metadata <base-5.5-dir>)");
            }
            if (it->second != expected_id) {
                throw std::runtime_error(std::string("MiniCPM-o 5.5 manifest: token ") + name + " has ID " +
                                         std::to_string(it->second) + ", expected " + std::to_string(expected_id));
            }
        };
        req("<|im_start|>", t.im_start);
        req("<|im_end|>", t.im_end);
        req("<unk>", t.unk_image_placeholder);
        req("<image>", t.image_start);
        req("</image>", t.image_end);
        req("<unit>", t.unit_start);
        req("</unit>", t.unit_end);
        req("<|audio|>", t.audio_placeholder);
        req("<|tts_bos|>", t.tts_bos);
        req("<|tts_eos|>", t.tts_eos);
        req("<|listen|>", t.listen);
        req("<|speak|>", t.speak);
        req("<|chunk_eos|>", t.chunk_eos);
        req("<|chunk_tts_eos|>", t.chunk_tts_eos);
        req("<|tts_pad|>", t.tts_pad);
        req("<|turn_eos|>", t.turn_eos);
        req("<user_video_slot>", t.user_video_slot_start);
        req("</user_video_slot>", t.user_video_slot_end);
        req("<user_audio_slot>", t.user_audio_slot_start);
        req("</user_audio_slot>", t.user_audio_slot_end);
        req("<input_event_slot>", t.input_event_slot_start);
        req("</input_event_slot>", t.input_event_slot_end);
        req("<tool_call>", t.tool_call_start);
        req("</tool_call>", t.tool_call_end);
        req("<think>", t.think_start);
        req("</think>", t.think_end);
        req("<tool_response>", t.tool_response_start);
        req("</tool_response>", t.tool_response_end);
        req("<tool_response_event>", t.tool_response_event_start);
        req("</tool_response_event>", t.tool_response_event_end);
        req("<tool_call_id>", t.tool_call_id_start);
        req("</tool_call_id>", t.tool_call_id_end);
        req("<|tool_started|>", t.tool_started);
        req("<|event_budget_reached|>", t.event_budget_reached);
        req("<|tool_response_streaming|>", t.tool_response_streaming);
        req("<standalone_event>", t.standalone_event_start);
        req("</standalone_event>", t.standalone_event_end);
        req("<ai_spoken_slot>", t.ai_spoken_slot_start);
        req("</ai_spoken_slot>", t.ai_spoken_slot_end);
        req("<ai_non_spoken_slot>", t.ai_non_spoken_slot_start);
        req("</ai_non_spoken_slot>", t.ai_non_spoken_slot_end);
        req("<|no_action|>", t.no_action);
        req("<|non_spoken_eos|>", t.non_spoken_eos);
        req("<|non_spoken_budget_reached|>", t.non_spoken_budget_reached);
        req("<|non_spoken_hold|>", t.non_spoken_hold);
        req("<|non_spoken_abort|>", t.non_spoken_abort);
        if (max_id + 1 != kLlmVocabSize) {
            throw std::runtime_error("MiniCPM-o 5.5 manifest: tokenizer max_id+1=" +
                                     std::to_string(max_id + 1) + ", expected 248168");
        }
        return t;
    }
};

// Exact compatibility weight name remapping for published W4 revisions (Appendix A.1).
// Returns std::nullopt ONLY for the 6 documented obsolete tensors; otherwise returns the canonical name.
inline std::optional<std::string> canonicalize_minicpmo55_tensor_name(const std::string& raw_name) {
    static const std::unordered_set<std::string> kObsoleteW4Names = {
        "vit_merger.layer_norm2.weight",
        "vit_merger.layer_norm2.bias",
        "vit_merger.mlp.fc1.weight",
        "vit_merger.mlp.fc1.bias",
        "vit_merger.mlp.fc2.weight",
        "vit_merger.mlp.fc2.bias",
    };
    if (kObsoleteW4Names.count(raw_name)) {
        return std::nullopt;
    }
    // vit_merger.{self_attn,layer_norm1,pre_norm,linear_1,linear_2}.* -> vpm.vit_merger.*
    constexpr const char* kVitPrefixes[] = {
        "vit_merger.self_attn.",
        "vit_merger.layer_norm1.",
        "vit_merger.pre_norm.",
        "vit_merger.linear_1.",
        "vit_merger.linear_2.",
    };
    for (const char* p : kVitPrefixes) {
        if (raw_name.rfind(p, 0) == 0) {
            return std::string("vpm.") + raw_name;
        }
    }
    // resampler.mlp.0.mlp.0.* -> resampler.mlp.0.linear_1.*
    // resampler.mlp.0.mlp.2.* -> resampler.mlp.0.linear_2.*
    const std::string kRes0 = "resampler.mlp.0.mlp.0.";
    if (raw_name.rfind(kRes0, 0) == 0) {
        return "resampler.mlp.0.linear_1." + raw_name.substr(kRes0.size());
    }
    const std::string kRes2 = "resampler.mlp.0.mlp.2.";
    if (raw_name.rfind(kRes2, 0) == 0) {
        return "resampler.mlp.0.linear_2." + raw_name.substr(kRes2.size());
    }
    return raw_name;
}

// Reference BF16 helpers (exact round-to-nearest-even matching IEEE 754 / PyTorch).
inline float mcpo_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t mcpo_f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u); // qNaN
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// Reference unpack of compressed-tensors symmetric INT4 group_size=128 (Appendix A.2).
// weight_packed: uint32[N, K/8], weight_scale: bf16[N, K/128] -> out_f32[N, K].
inline void unpack_compressed_int4_g128_ref(const uint32_t* weight_packed,
                                            const uint16_t* weight_scale,
                                            int N, int K,
                                            float* out_f32) {
    if (N <= 0 || K <= 0 || (K % 128) != 0) {
        throw std::invalid_argument("unpack_compressed_int4_g128_ref: K must be a positive multiple of 128");
    }
    const int k_words = K / 8;
    const int k_groups = K / 128;
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < k_groups; ++g) {
            const float sc = mcpo_bf16_to_f32(weight_scale[(size_t)n * (size_t)k_groups + (size_t)g]);
            if (!std::isfinite(sc)) {
                throw std::runtime_error("MiniCPM-o 5.5: non-finite INT4 group scale detected");
            }
            for (int w = 0; w < 16; ++w) {
                const uint32_t word = weight_packed[(size_t)n * (size_t)k_words + (size_t)(g * 16 + w)];
                const size_t k_base = (size_t)g * 128 + (size_t)w * 8;
                for (int j = 0; j < 8; ++j) {
                    const int q = static_cast<int>((word >> (4 * j)) & 0xFu) - 8;
                    out_f32[(size_t)n * (size_t)K + k_base + (size_t)j] = static_cast<float>(q) * sc;
                }
            }
        }
    }
}

// Materialize PyTorch weight_norm parametrization for tts.head_code:
// original0 (g): BF16[rows, 1], original1 (v): BF16[rows, cols] -> W[i] = g[i] * v[i] / ||v[i]||_2 (BF16[rows, cols]).
inline void materialize_weight_norm_bf16(const uint16_t* original0_g,
                                         const uint16_t* original1_v,
                                         int rows, int cols,
                                         uint16_t* out_bf16) {
    if (rows <= 0 || cols <= 0) {
        throw std::invalid_argument("materialize_weight_norm_bf16: invalid dimensions");
    }
    for (int r = 0; r < rows; ++r) {
        const float g = mcpo_bf16_to_f32(original0_g[r]);
        if (!std::isfinite(g)) {
            throw std::runtime_error("MiniCPM-o 5.5: non-finite weight_norm gain at row " + std::to_string(r));
        }
        double sum_sq = 0.0;
        const size_t off = static_cast<size_t>(r) * static_cast<size_t>(cols);
        for (int c = 0; c < cols; ++c) {
            const float v = mcpo_bf16_to_f32(original1_v[off + (size_t)c]);
            if (!std::isfinite(v)) {
                throw std::runtime_error("MiniCPM-o 5.5: non-finite weight_norm vector at row " + std::to_string(r));
            }
            sum_sq += static_cast<double>(v) * static_cast<double>(v);
        }
        const double norm = std::sqrt(sum_sq);
        if (!(norm > 0.0) || !std::isfinite(norm)) {
            throw std::runtime_error("MiniCPM-o 5.5: zero/non-finite weight_norm L2 norm at row " + std::to_string(r));
        }
        const float scale = static_cast<float>(static_cast<double>(g) / norm);
        for (int c = 0; c < cols; ++c) {
            const float v = mcpo_bf16_to_f32(original1_v[off + (size_t)c]);
            out_bf16[off + (size_t)c] = mcpo_f32_to_bf16(v * scale);
        }
    }
}

struct MiniCPMO55TensorDesc {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t nbytes = 0;
    std::optional<std::array<int64_t, 2>> weight_shape_vals;
};

struct MiniCPMO55ManifestReport {
    bool valid = false;
    bool is_w4 = false;
    bool has_vision = false;
    bool has_audio = false;
    bool has_tts = false;
    bool has_mtp = false;
    bool has_vocoder_assets = false;
    bool tokenizer_validated = false;
    bool remapped_w4_layout = false;
    int remapped_count = 0;
    int discarded_obsolete_tensors = 0;
    int w4_expert_projections = 0;
    int canonical_non_routed_tensors = 0;
    uint64_t routed_expert_bytes = 0;
    uint64_t language_bf16_bytes = 0;
    uint64_t vision_bytes = 0;
    uint64_t audio_bytes = 0;
    uint64_t tts_bytes = 0;
    std::unordered_map<std::string, std::string> canonical_to_raw;
    std::string base_metadata_dir;
    std::string vocoder_dir;
    std::string tokenizer_status = "skipped (no model_dir)";
    MiniCPMO55TokenTable tokens;
};

using MiniCPMO55Manifest = MiniCPMO55ManifestReport;

// Auto-discover a sibling base-5.5 metadata directory when a W4 checkpoint has version="4.6" / 248144 tokenizer.
inline std::string resolve_minicpmo55_base_metadata_dir(const std::string& model_dir,
                                                        const std::string& explicit_base_meta = "") {
    if (!explicit_base_meta.empty()) {
        if (!std::filesystem::is_directory(explicit_base_meta)) {
            throw std::runtime_error("MiniCPM-o 5.5: --base-metadata directory does not exist: " + explicit_base_meta);
        }
        return explicit_base_meta;
    }
    const std::filesystem::path p(model_dir);
    const std::filesystem::path parent = p.parent_path();
    const std::array<std::filesystem::path, 4> candidates = {
        p / "base_metadata",
        parent / "MiniCPM-o-5_5-base-meta",
        parent / "MiniCPM-o-5_5",
        parent / "openbmb_MiniCPM-o-5_5",
    };
    for (const auto& cand : candidates) {
        if (cand != p && std::filesystem::exists(cand / "config.json") &&
            std::filesystem::exists(cand / "tokenizer.json")) {
            return cand.string();
        }
    }
    return "";
}

// Validate a full tensor inventory against the MiniCPM-o 5.5 manifest contract (Appendix A.1 & A.2).
// Works identically on real SafetensorsStore inventories and synthetic CPU test maps.
inline MiniCPMO55ManifestReport validate_minicpmo55_manifest(
    const MiniCPMO55Config& cfg,
    const std::unordered_map<std::string, MiniCPMO55TensorDesc>& raw_tensors,
    const std::string& model_dir = "",
    const std::string& explicit_base_meta = "") {

    MiniCPMO55ManifestReport rep;
    rep.is_w4 = (cfg.expert_format == MiniCPMO55ExpertFormat::CompressedInt4G128);
    rep.base_metadata_dir = cfg.needs_base_metadata_overlay
                                ? resolve_minicpmo55_base_metadata_dir(model_dir, explicit_base_meta)
                                : explicit_base_meta;

    bool any_vision = false;
    bool any_audio = false;
    bool any_tts = false;

    // Canonicalize names, discard ONLY the 6 documented obsolete W4 names, reject collisions.
    for (const auto& [raw_name, desc] : raw_tensors) {
        if (raw_name.rfind("mtp.", 0) == 0 || raw_name.find(".mtp.") != std::string::npos) {
            rep.has_mtp = true;
        }
        auto canon = canonicalize_minicpmo55_tensor_name(raw_name);
        if (!canon.has_value()) {
            ++rep.discarded_obsolete_tensors;
            rep.remapped_w4_layout = true;
            continue;
        }
        if (*canon != raw_name) {
            rep.remapped_w4_layout = true;
            ++rep.remapped_count;
        }
        if (rep.canonical_to_raw.count(*canon)) {
            throw std::runtime_error("MiniCPM-o 5.5 manifest: canonical tensor collision on '" + *canon +
                                     "' (from '" + rep.canonical_to_raw[*canon] + "' and '" + raw_name + "')");
        }
        rep.canonical_to_raw[*canon] = raw_name;

        const bool is_routed = (canon->find(".mlp.experts.") != std::string::npos);
        if (is_routed) {
            rep.routed_expert_bytes += desc.nbytes;
        } else {
            ++rep.canonical_non_routed_tensors;
            if (canon->rfind("llm.", 0) == 0) rep.language_bf16_bytes += desc.nbytes;
            else if (canon->rfind("vpm.", 0) == 0 || canon->rfind("resampler.", 0) == 0) {
                any_vision = true;
                rep.vision_bytes += desc.nbytes;
            } else if (canon->rfind("apm.", 0) == 0 || canon->rfind("audio_projection_layer.", 0) == 0) {
                any_audio = true;
                rep.audio_bytes += desc.nbytes;
            } else if (canon->rfind("tts.", 0) == 0) {
                any_tts = true;
                rep.tts_bytes += desc.nbytes;
            }
        }
    }

    auto require_tensor = [&](const std::string& cname, const std::string& expected_dtype,
                              const std::vector<int64_t>& expected_shape) -> const MiniCPMO55TensorDesc& {
        auto it = rep.canonical_to_raw.find(cname);
        if (it == rep.canonical_to_raw.end()) {
            throw std::runtime_error("MiniCPM-o 5.5 manifest: missing required tensor '" + cname + "'");
        }
        const auto& d = raw_tensors.at(it->second);
        if (!expected_dtype.empty() && d.dtype != expected_dtype) {
            throw std::runtime_error("MiniCPM-o 5.5 manifest: tensor '" + cname + "' has dtype " + d.dtype +
                                     ", expected " + expected_dtype);
        }
        if (!expected_shape.empty() && d.shape != expected_shape) {
            throw std::runtime_error("MiniCPM-o 5.5 manifest: tensor '" + cname + "' shape mismatch");
        }
        return d;
    };

    auto require_weight_shape = [&](const std::string& cname, int64_t expected_rows, int64_t expected_cols) {
        const auto& d = require_tensor(cname, "I64", {2});
        if (d.weight_shape_vals.has_value()) {
            const auto vals = *d.weight_shape_vals;
            if (vals[0] != expected_rows || vals[1] != expected_cols) {
                throw std::runtime_error("MiniCPM-o 5.5 manifest: tensor '" + cname + "' logical shape [" +
                                         std::to_string(vals[0]) + ", " + std::to_string(vals[1]) +
                                         "] != expected [" + std::to_string(expected_rows) + ", " +
                                         std::to_string(expected_cols) + "]");
            }
        }
    };

    // Language embeddings, final norm, untied LM head (248,168 rows!)
    require_tensor("llm.model.embed_tokens.weight", "BF16", {cfg.vocab_size, cfg.hidden_size});
    require_tensor("llm.model.norm.weight", "BF16", {cfg.hidden_size});
    require_tensor("llm.lm_head.weight", "BF16", {cfg.vocab_size, cfg.hidden_size});

    // Check every layer's attention + MoE weights
    for (int l = 0; l < cfg.num_layers; ++l) {
        const std::string lp = "llm.model.layers." + std::to_string(l) + ".";
        require_tensor(lp + "input_layernorm.weight", "BF16", {cfg.hidden_size});
        require_tensor(lp + "post_attention_layernorm.weight", "BF16", {cfg.hidden_size});
        if (cfg.is_linear[static_cast<size_t>(l)]) {
            require_tensor(lp + "linear_attn.in_proj_qkv.weight", "BF16", {cfg.gdn_c_qkv(), cfg.hidden_size});
            require_tensor(lp + "linear_attn.in_proj_z.weight", "BF16", {cfg.gdn_v_dim(), cfg.hidden_size});
            require_tensor(lp + "linear_attn.in_proj_a.weight", "BF16", {cfg.gdn_num_v_heads, cfg.hidden_size});
            require_tensor(lp + "linear_attn.in_proj_b.weight", "BF16", {cfg.gdn_num_v_heads, cfg.hidden_size});
            require_tensor(lp + "linear_attn.conv1d.weight", "BF16", {cfg.gdn_c_qkv(), 1, cfg.gdn_conv_kernel});
            require_tensor(lp + "linear_attn.out_proj.weight", "BF16", {cfg.hidden_size, cfg.gdn_v_dim()});
            require_tensor(lp + "linear_attn.norm.weight", "BF16", {cfg.gdn_head_dim});
            // A_log and dt_bias may be F32 (base) or BF16 (W4); validate shape only.
            require_tensor(lp + "linear_attn.A_log", "", {cfg.gdn_num_v_heads});
            require_tensor(lp + "linear_attn.dt_bias", "", {cfg.gdn_num_v_heads});
        } else {
            require_tensor(lp + "self_attn.q_proj.weight", "BF16", {cfg.num_heads * cfg.head_dim * 2, cfg.hidden_size});
            require_tensor(lp + "self_attn.k_proj.weight", "BF16", {cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size});
            require_tensor(lp + "self_attn.v_proj.weight", "BF16", {cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size});
            require_tensor(lp + "self_attn.o_proj.weight", "BF16", {cfg.hidden_size, cfg.num_heads * cfg.head_dim});
            require_tensor(lp + "self_attn.q_norm.weight", "BF16", {cfg.head_dim});
            require_tensor(lp + "self_attn.k_norm.weight", "BF16", {cfg.head_dim});
        }
        require_tensor(lp + "mlp.gate.weight", "BF16", {cfg.num_experts, cfg.hidden_size});
        require_tensor(lp + "mlp.shared_expert_gate.weight", "BF16", {1, cfg.hidden_size});
        require_tensor(lp + "mlp.shared_expert.gate_proj.weight", "BF16", {cfg.shared_expert_intermediate_size, cfg.hidden_size});
        require_tensor(lp + "mlp.shared_expert.up_proj.weight", "BF16", {cfg.shared_expert_intermediate_size, cfg.hidden_size});
        require_tensor(lp + "mlp.shared_expert.down_proj.weight", "BF16", {cfg.hidden_size, cfg.shared_expert_intermediate_size});

        if (cfg.expert_format == MiniCPMO55ExpertFormat::CompressedInt4G128) {
            for (int e = 0; e < cfg.num_experts; ++e) {
                const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
                // Reject any unexpected permutation or asymmetric zero-point table fail-closed.
                for (const char* proj : {"gate_proj", "up_proj", "down_proj"}) {
                    const std::string pp = ep + proj;
                    if (rep.canonical_to_raw.count(pp + ".weight_zero_point") ||
                        rep.canonical_to_raw.count(pp + ".weight_g_idx") ||
                        rep.canonical_to_raw.count(pp + ".g_idx")) {
                        throw std::runtime_error("MiniCPM-o 5.5 manifest: unsupported zero-point or permutation tensor on " + pp);
                    }
                }
                require_tensor(ep + "gate_proj.weight_packed", "I32", {cfg.moe_intermediate_size, cfg.hidden_size / 8});
                require_tensor(ep + "gate_proj.weight_scale", "BF16", {cfg.moe_intermediate_size, cfg.hidden_size / 128});
                require_weight_shape(ep + "gate_proj.weight_shape", cfg.moe_intermediate_size, cfg.hidden_size);
                require_tensor(ep + "up_proj.weight_packed", "I32", {cfg.moe_intermediate_size, cfg.hidden_size / 8});
                require_tensor(ep + "up_proj.weight_scale", "BF16", {cfg.moe_intermediate_size, cfg.hidden_size / 128});
                require_weight_shape(ep + "up_proj.weight_shape", cfg.moe_intermediate_size, cfg.hidden_size);
                require_tensor(ep + "down_proj.weight_packed", "I32", {cfg.hidden_size, cfg.moe_intermediate_size / 8});
                require_tensor(ep + "down_proj.weight_scale", "BF16", {cfg.hidden_size, cfg.moe_intermediate_size / 128});
                require_weight_shape(ep + "down_proj.weight_shape", cfg.hidden_size, cfg.moe_intermediate_size);
                rep.w4_expert_projections += 3;
            }
        } else {
            require_tensor(lp + "mlp.experts.gate_up_proj", "BF16",
                           {cfg.num_experts, cfg.moe_intermediate_size * 2, cfg.hidden_size});
            require_tensor(lp + "mlp.experts.down_proj", "BF16",
                           {cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size});
        }
    }

    // Full modality inventory validation whenever a modality is present in the checkpoint.
    rep.has_vision = any_vision;
    if (rep.has_vision) {
        const int64_t Dv = cfg.vision.hidden_size;       // 1152
        const int64_t Iv = cfg.vision.intermediate_size; // 4304
        const int64_t P = cfg.vision.patch_size;         // 14
        const int64_t pos_side = cfg.vision.image_size / std::max<int64_t>(1, P);
        require_tensor("vpm.embeddings.patch_embedding.weight", "BF16", {Dv, 3, P, P});
        require_tensor("vpm.embeddings.patch_embedding.bias", "BF16", {Dv});
        require_tensor("vpm.embeddings.position_embedding.weight", "BF16", {pos_side * pos_side, Dv});
        for (int l = 0; l < cfg.vision.num_hidden_layers; ++l) {
            const std::string vp = "vpm.encoder.layers." + std::to_string(l) + ".";
            require_tensor(vp + "layer_norm1.weight", "BF16", {Dv});
            require_tensor(vp + "layer_norm1.bias", "BF16", {Dv});
            for (const char* p : {"q_proj", "k_proj", "v_proj", "out_proj"}) {
                require_tensor(vp + "self_attn." + p + ".weight", "BF16", {Dv, Dv});
                require_tensor(vp + "self_attn." + p + ".bias", "BF16", {Dv});
            }
            require_tensor(vp + "layer_norm2.weight", "BF16", {Dv});
            require_tensor(vp + "layer_norm2.bias", "BF16", {Dv});
            require_tensor(vp + "mlp.fc1.weight", "BF16", {Iv, Dv});
            require_tensor(vp + "mlp.fc1.bias", "BF16", {Iv});
            require_tensor(vp + "mlp.fc2.weight", "BF16", {Dv, Iv});
            require_tensor(vp + "mlp.fc2.bias", "BF16", {Dv});
        }
        require_tensor("vpm.vit_merger.layer_norm1.weight", "BF16", {Dv});
        require_tensor("vpm.vit_merger.layer_norm1.bias", "BF16", {Dv});
        for (const char* p : {"q_proj", "k_proj", "v_proj", "out_proj"}) {
            require_tensor(std::string("vpm.vit_merger.self_attn.") + p + ".weight", "BF16", {Dv, Dv});
            require_tensor(std::string("vpm.vit_merger.self_attn.") + p + ".bias", "BF16", {Dv});
        }
        require_tensor("vpm.vit_merger.pre_norm.weight", "BF16", {4 * Dv});
        require_tensor("vpm.vit_merger.pre_norm.bias", "BF16", {4 * Dv});
        require_tensor("vpm.vit_merger.linear_1.weight", "BF16", {4 * Iv, 4 * Dv});
        require_tensor("vpm.vit_merger.linear_1.bias", "BF16", {4 * Iv});
        require_tensor("vpm.vit_merger.linear_2.weight", "BF16", {Dv, 4 * Iv});
        require_tensor("vpm.vit_merger.linear_2.bias", "BF16", {Dv});
        require_tensor("vpm.post_layernorm.weight", "BF16", {Dv});
        require_tensor("vpm.post_layernorm.bias", "BF16", {Dv});
        require_tensor("resampler.mlp.0.pre_norm.weight", "BF16", {4 * Dv});
        require_tensor("resampler.mlp.0.pre_norm.bias", "BF16", {4 * Dv});
        require_tensor("resampler.mlp.0.linear_1.weight", "BF16", {4 * Dv, 4 * Dv});
        require_tensor("resampler.mlp.0.linear_1.bias", "BF16", {4 * Dv});
        require_tensor("resampler.mlp.0.linear_2.weight", "BF16", {cfg.hidden_size, 4 * Dv});
        require_tensor("resampler.mlp.0.linear_2.bias", "BF16", {cfg.hidden_size});
    }

    rep.has_audio = any_audio;
    if (rep.has_audio) {
        const int64_t Da = cfg.audio.d_model;         // 1024
        const int64_t Fa = cfg.audio.encoder_ffn_dim; // 4096
        require_tensor("apm.conv1.weight", "BF16", {Da, cfg.audio.num_mel_bins, 3});
        require_tensor("apm.conv1.bias", "BF16", {Da});
        require_tensor("apm.conv2.weight", "BF16", {Da, Da, 3});
        require_tensor("apm.conv2.bias", "BF16", {Da});
        require_tensor("apm.embed_positions.weight", "BF16", {cfg.audio.max_source_positions, Da});
        for (int l = 0; l < cfg.audio.encoder_layers; ++l) {
            const std::string ap = "apm.layers." + std::to_string(l) + ".";
            require_tensor(ap + "self_attn_layer_norm.weight", "BF16", {Da});
            require_tensor(ap + "self_attn_layer_norm.bias", "BF16", {Da});
            require_tensor(ap + "self_attn.q_proj.weight", "BF16", {Da, Da});
            require_tensor(ap + "self_attn.q_proj.bias", "BF16", {Da});
            require_tensor(ap + "self_attn.k_proj.weight", "BF16", {Da, Da});
            require_tensor(ap + "self_attn.v_proj.weight", "BF16", {Da, Da});
            require_tensor(ap + "self_attn.v_proj.bias", "BF16", {Da});
            require_tensor(ap + "self_attn.out_proj.weight", "BF16", {Da, Da});
            require_tensor(ap + "self_attn.out_proj.bias", "BF16", {Da});
            require_tensor(ap + "final_layer_norm.weight", "BF16", {Da});
            require_tensor(ap + "final_layer_norm.bias", "BF16", {Da});
            require_tensor(ap + "fc1.weight", "BF16", {Fa, Da});
            require_tensor(ap + "fc1.bias", "BF16", {Fa});
            require_tensor(ap + "fc2.weight", "BF16", {Da, Fa});
            require_tensor(ap + "fc2.bias", "BF16", {Da});
        }
        require_tensor("apm.layer_norm.weight", "BF16", {Da});
        require_tensor("apm.layer_norm.bias", "BF16", {Da});
        require_tensor("audio_projection_layer.linear1.weight", "BF16", {cfg.hidden_size, Da});
        require_tensor("audio_projection_layer.linear1.bias", "BF16", {cfg.hidden_size});
        require_tensor("audio_projection_layer.linear2.weight", "BF16", {cfg.hidden_size, cfg.hidden_size});
        require_tensor("audio_projection_layer.linear2.bias", "BF16", {cfg.hidden_size});
    }

    rep.has_tts = any_tts;
    if (rep.has_tts) {
        const int64_t Dt = cfg.tts.hidden_size;       // 768
        const int64_t It = cfg.tts.intermediate_size; // 3072
        const int64_t Vt = cfg.tts.num_audio_tokens;  // 6562
        const int64_t kv_dim = static_cast<int64_t>(cfg.tts.num_key_value_heads) * cfg.tts.head_dim;
        // Enforce intentional 248,144-row TTS table (must NEVER be resized to 248,168).
        require_tensor("tts.emb_text.weight", "BF16", {MiniCPMO55TokenTable::kTtsTextVocabLimit, Dt});
        require_tensor("tts.emb_code.0.weight", "BF16", {Vt, Dt});
        require_tensor("tts.head_code.0.parametrizations.weight.original0", "BF16", {Vt, 1});
        require_tensor("tts.head_code.0.parametrizations.weight.original1", "BF16", {Vt, Dt});
        for (int l = 0; l < cfg.tts.num_hidden_layers; ++l) {
            const std::string tp = "tts.model.layers." + std::to_string(l) + ".";
            require_tensor(tp + "input_layernorm.weight", "BF16", {Dt});
            require_tensor(tp + "self_attn.q_proj.weight", "BF16", {Dt, Dt});
            require_tensor(tp + "self_attn.k_proj.weight", "BF16", {kv_dim, Dt});
            require_tensor(tp + "self_attn.v_proj.weight", "BF16", {kv_dim, Dt});
            require_tensor(tp + "self_attn.o_proj.weight", "BF16", {Dt, Dt});
            require_tensor(tp + "post_attention_layernorm.weight", "BF16", {Dt});
            require_tensor(tp + "mlp.gate_proj.weight", "BF16", {It, Dt});
            require_tensor(tp + "mlp.up_proj.weight", "BF16", {It, Dt});
            require_tensor(tp + "mlp.down_proj.weight", "BF16", {Dt, It});
        }
        require_tensor("tts.model.norm.weight", "BF16", {Dt});
        require_tensor("tts.projector_semantic.linear1.weight", "BF16", {Dt, cfg.hidden_size});
        require_tensor("tts.projector_semantic.linear1.bias", "BF16", {Dt});
        require_tensor("tts.projector_semantic.linear2.weight", "BF16", {Dt, Dt});
        require_tensor("tts.projector_semantic.linear2.bias", "BF16", {Dt});
        require_tensor("tts.projector_spk.linear1.weight", "BF16", {Dt, cfg.hidden_size});
        require_tensor("tts.projector_spk.linear1.bias", "BF16", {Dt});
        require_tensor("tts.projector_spk.linear2.weight", "BF16", {Dt, Dt});
        require_tensor("tts.projector_spk.linear2.bias", "BF16", {Dt});
        if (cfg.tts.normalize_projected_hidden && cfg.tts.normalize_projected_hidden_type == "layer_norm") {
            require_tensor("tts.projector_semantic_norm.weight", "BF16", {Dt});
            require_tensor("tts.projector_semantic_norm.bias", "BF16", {Dt});
            require_tensor("tts.projector_spk_norm.weight", "BF16", {Dt});
            require_tensor("tts.projector_spk_norm.bias", "BF16", {Dt});
        }
    }

    // Validate tokenizer JSON & vocoder assets if model_dir is supplied
    if (!model_dir.empty()) {
        const std::filesystem::path tok_path =
            !rep.base_metadata_dir.empty()
                ? (std::filesystem::path(rep.base_metadata_dir) / "tokenizer.json")
                : (std::filesystem::path(model_dir) / "tokenizer.json");
        if (std::filesystem::exists(tok_path)) {
            std::ifstream ifs(tok_path);
            std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            const JsonVal tok_root = JsonParser::parse(txt);
            rep.tokens = MiniCPMO55TokenTable::validate_from_tokenizer_json(tok_root);
            rep.tokenizer_validated = true;
            rep.tokenizer_status = "validated";
        } else {
            rep.tokenizer_validated = false;
            rep.tokenizer_status = "incomplete (tokenizer.json not found)";
        }
        const std::array<std::filesystem::path, 2> voc_cands = {
            std::filesystem::path(model_dir) / "assets" / "token2wav_causal_vocoder",
            !rep.base_metadata_dir.empty()
                ? (std::filesystem::path(rep.base_metadata_dir) / "assets" / "token2wav_causal_vocoder")
                : std::filesystem::path(),
        };
        for (const auto& vc : voc_cands) {
            if (!vc.empty() && std::filesystem::exists(vc / "flow.pt") &&
                std::filesystem::exists(vc / "hift.pt") &&
                std::filesystem::exists(vc / "campplus.onnx")) {
                rep.has_vocoder_assets = true;
                rep.vocoder_dir = vc.string();
                break;
            }
        }
    }

    rep.valid = true;
    return rep;
}

} // namespace xe2
