// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "minicpmo55_config.hpp"
#include "minicpmo55_manifest.hpp"
#include "minicpmo55_canvas.hpp"
#include "minicpmo55_duplex.hpp"
#include "minicpmo55_fc.hpp"
#include "tokenizer.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace xe2;

namespace {

template <typename Fn>
void expect_throw(Fn&& fn, const char* label) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    if (!threw) {
        std::fprintf(stderr, "FAIL: expected exception for %s\n", label);
        std::exit(1);
    }
}

JsonVal make_base_55_config_json() {
    const std::string s = R"({
        "model_type": "minicpmo",
        "version": "5.5",
        "duplex_slot_protocol": true,
        "mrope_mode": "canvas",
        "audio_pool_step": 5,
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "vocab_size": 248168,
            "tie_word_embeddings": false,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 262144,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "attn_output_gate": true,
            "rope_parameters": {
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25,
                "mrope_section": [11, 11, 10]
            },
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "full_attention_interval": 4,
            "mtp_num_hidden_layers": 1
        },
        "vision_config": {"hidden_size": 1152, "intermediate_size": 4304, "num_hidden_layers": 27, "num_attention_heads": 16, "patch_size": 14, "image_size": 980},
        "audio_config": {"d_model": 1024, "encoder_layers": 24, "encoder_attention_heads": 16, "encoder_ffn_dim": 4096, "num_mel_bins": 80, "max_source_positions": 1500},
        "tts_config": {"hidden_size": 768, "intermediate_size": 3072, "num_hidden_layers": 20, "num_attention_heads": 12, "num_key_value_heads": 12, "max_position_embeddings": 4096, "num_audio_tokens": 6562, "num_text_tokens": 248144, "normalize_projected_hidden": true, "normalize_projected_hidden_type": "l2_norm"}
    })";
    return JsonParser::parse(s);
}

JsonVal make_w4_46_config_json() {
    const std::string s = R"({
        "model_type": "minicpmo",
        "version": "4.6",
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "vocab_size": 248168,
            "tie_word_embeddings": false,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]},
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "full_attention_interval": 4
        },
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "config_groups": {
                "group_0": {
                    "input_activations": null,
                    "weights": {
                        "num_bits": 4,
                        "group_size": 128,
                        "symmetric": true,
                        "strategy": "group",
                        "type": "int",
                        "actorder": "static"
                    }
                }
            }
        }
    })";
    return JsonParser::parse(s);
}

std::unordered_map<std::string, MiniCPMO55TensorDesc> build_synthetic_inventory(
    const MiniCPMO55Config& cfg, bool w4_remapped_layout) {
    std::unordered_map<std::string, MiniCPMO55TensorDesc> m;
    auto add = [&](const std::string& name, const std::string& dtype, std::vector<int64_t> shape,
                   std::optional<std::array<int64_t, 2>> ws = std::nullopt) {
        uint64_t elem = (dtype == "BF16") ? 2ULL : (dtype == "I32" || dtype == "F32") ? 4ULL : 8ULL;
        uint64_t n = 1;
        for (int64_t d : shape) n *= static_cast<uint64_t>(d);
        m[name] = {dtype, std::move(shape), n * elem, ws};
    };

    add("llm.model.embed_tokens.weight", "BF16", {cfg.vocab_size, cfg.hidden_size});
    add("llm.model.norm.weight", "BF16", {cfg.hidden_size});
    add("llm.lm_head.weight", "BF16", {cfg.vocab_size, cfg.hidden_size});

    for (int l = 0; l < cfg.num_layers; ++l) {
        const std::string lp = "llm.model.layers." + std::to_string(l) + ".";
        add(lp + "input_layernorm.weight", "BF16", {cfg.hidden_size});
        add(lp + "post_attention_layernorm.weight", "BF16", {cfg.hidden_size});
        if (cfg.is_linear[static_cast<size_t>(l)]) {
            add(lp + "linear_attn.in_proj_qkv.weight", "BF16", {cfg.gdn_c_qkv(), cfg.hidden_size});
            add(lp + "linear_attn.in_proj_z.weight", "BF16", {cfg.gdn_v_dim(), cfg.hidden_size});
            add(lp + "linear_attn.in_proj_a.weight", "BF16", {cfg.gdn_num_v_heads, cfg.hidden_size});
            add(lp + "linear_attn.in_proj_b.weight", "BF16", {cfg.gdn_num_v_heads, cfg.hidden_size});
            add(lp + "linear_attn.conv1d.weight", "BF16", {cfg.gdn_c_qkv(), 1, cfg.gdn_conv_kernel});
            add(lp + "linear_attn.out_proj.weight", "BF16", {cfg.hidden_size, cfg.gdn_v_dim()});
            add(lp + "linear_attn.norm.weight", "BF16", {cfg.gdn_head_dim});
            add(lp + "linear_attn.A_log", w4_remapped_layout ? "BF16" : "F32", {cfg.gdn_num_v_heads});
            add(lp + "linear_attn.dt_bias", w4_remapped_layout ? "BF16" : "F32", {cfg.gdn_num_v_heads});
        } else {
            add(lp + "self_attn.q_proj.weight", "BF16", {cfg.num_heads * cfg.head_dim * 2, cfg.hidden_size});
            add(lp + "self_attn.k_proj.weight", "BF16", {cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size});
            add(lp + "self_attn.v_proj.weight", "BF16", {cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size});
            add(lp + "self_attn.o_proj.weight", "BF16", {cfg.hidden_size, cfg.num_heads * cfg.head_dim});
            add(lp + "self_attn.q_norm.weight", "BF16", {cfg.head_dim});
            add(lp + "self_attn.k_norm.weight", "BF16", {cfg.head_dim});
        }
        add(lp + "mlp.gate.weight", "BF16", {cfg.num_experts, cfg.hidden_size});
        add(lp + "mlp.shared_expert_gate.weight", "BF16", {1, cfg.hidden_size});
        add(lp + "mlp.shared_expert.gate_proj.weight", "BF16", {cfg.shared_expert_intermediate_size, cfg.hidden_size});
        add(lp + "mlp.shared_expert.up_proj.weight", "BF16", {cfg.shared_expert_intermediate_size, cfg.hidden_size});
        add(lp + "mlp.shared_expert.down_proj.weight", "BF16", {cfg.hidden_size, cfg.shared_expert_intermediate_size});

        if (cfg.expert_format == MiniCPMO55ExpertFormat::CompressedInt4G128) {
            for (int e = 0; e < cfg.num_experts; ++e) {
                const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
                add(ep + "gate_proj.weight_packed", "I32", {cfg.moe_intermediate_size, cfg.hidden_size / 8});
                add(ep + "gate_proj.weight_scale", "BF16", {cfg.moe_intermediate_size, cfg.hidden_size / 128});
                add(ep + "gate_proj.weight_shape", "I64", {2},
                    std::array<int64_t, 2>{cfg.moe_intermediate_size, cfg.hidden_size});
                add(ep + "up_proj.weight_packed", "I32", {cfg.moe_intermediate_size, cfg.hidden_size / 8});
                add(ep + "up_proj.weight_scale", "BF16", {cfg.moe_intermediate_size, cfg.hidden_size / 128});
                add(ep + "up_proj.weight_shape", "I64", {2},
                    std::array<int64_t, 2>{cfg.moe_intermediate_size, cfg.hidden_size});
                add(ep + "down_proj.weight_packed", "I32", {cfg.hidden_size, cfg.moe_intermediate_size / 8});
                add(ep + "down_proj.weight_scale", "BF16", {cfg.hidden_size, cfg.moe_intermediate_size / 128});
                add(ep + "down_proj.weight_shape", "I64", {2},
                    std::array<int64_t, 2>{cfg.hidden_size, cfg.moe_intermediate_size});
            }
        } else {
            add(lp + "mlp.experts.gate_up_proj", "BF16", {cfg.num_experts, cfg.moe_intermediate_size * 2, cfg.hidden_size});
            add(lp + "mlp.experts.down_proj", "BF16", {cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size});
        }
    }

    // Full Vision inventory (SigLIP2-So400m + vit_merger + resampler)
    const int64_t Dv = cfg.vision.hidden_size;       // 1152
    const int64_t Iv = cfg.vision.intermediate_size; // 4304
    const int64_t P = cfg.vision.patch_size;         // 14
    const int64_t pos_side = cfg.vision.image_size / P;
    add("vpm.embeddings.patch_embedding.weight", "BF16", {Dv, 3, P, P});
    add("vpm.embeddings.patch_embedding.bias", "BF16", {Dv});
    add("vpm.embeddings.position_embedding.weight", "BF16", {pos_side * pos_side, Dv});
    for (int l = 0; l < cfg.vision.num_hidden_layers; ++l) {
        const std::string vp = "vpm.encoder.layers." + std::to_string(l) + ".";
        add(vp + "layer_norm1.weight", "BF16", {Dv});
        add(vp + "layer_norm1.bias", "BF16", {Dv});
        for (const char* p : {"q_proj", "k_proj", "v_proj", "out_proj"}) {
            add(vp + "self_attn." + p + ".weight", "BF16", {Dv, Dv});
            add(vp + "self_attn." + p + ".bias", "BF16", {Dv});
        }
        add(vp + "layer_norm2.weight", "BF16", {Dv});
        add(vp + "layer_norm2.bias", "BF16", {Dv});
        add(vp + "mlp.fc1.weight", "BF16", {Iv, Dv});
        add(vp + "mlp.fc1.bias", "BF16", {Iv});
        add(vp + "mlp.fc2.weight", "BF16", {Dv, Iv});
        add(vp + "mlp.fc2.bias", "BF16", {Dv});
    }
    const std::string vm = w4_remapped_layout ? "vit_merger." : "vpm.vit_merger.";
    add(vm + "layer_norm1.weight", "BF16", {Dv});
    add(vm + "layer_norm1.bias", "BF16", {Dv});
    for (const char* p : {"q_proj", "k_proj", "v_proj", "out_proj"}) {
        add(vm + "self_attn." + p + ".weight", "BF16", {Dv, Dv});
        add(vm + "self_attn." + p + ".bias", "BF16", {Dv});
    }
    add(vm + "pre_norm.weight", "BF16", {4 * Dv});
    add(vm + "pre_norm.bias", "BF16", {4 * Dv});
    add(vm + "linear_1.weight", "BF16", {4 * Iv, 4 * Dv});
    add(vm + "linear_1.bias", "BF16", {4 * Iv});
    add(vm + "linear_2.weight", "BF16", {Dv, 4 * Iv});
    add(vm + "linear_2.bias", "BF16", {Dv});
    add("vpm.post_layernorm.weight", "BF16", {Dv});
    add("vpm.post_layernorm.bias", "BF16", {Dv});
    add("resampler.mlp.0.pre_norm.weight", "BF16", {4 * Dv});
    add("resampler.mlp.0.pre_norm.bias", "BF16", {4 * Dv});
    if (w4_remapped_layout) {
        add("resampler.mlp.0.mlp.0.weight", "BF16", {4 * Dv, 4 * Dv});
        add("resampler.mlp.0.mlp.0.bias", "BF16", {4 * Dv});
        add("resampler.mlp.0.mlp.2.weight", "BF16", {cfg.hidden_size, 4 * Dv});
        add("resampler.mlp.0.mlp.2.bias", "BF16", {cfg.hidden_size});
        // All 6 documented obsolete W4 names
        add("vit_merger.layer_norm2.weight", "BF16", {Dv});
        add("vit_merger.layer_norm2.bias", "BF16", {Dv});
        add("vit_merger.mlp.fc1.weight", "BF16", {Iv, Dv});
        add("vit_merger.mlp.fc1.bias", "BF16", {Iv});
        add("vit_merger.mlp.fc2.weight", "BF16", {Dv, Iv});
        add("vit_merger.mlp.fc2.bias", "BF16", {Dv});
    } else {
        add("resampler.mlp.0.linear_1.weight", "BF16", {4 * Dv, 4 * Dv});
        add("resampler.mlp.0.linear_1.bias", "BF16", {4 * Dv});
        add("resampler.mlp.0.linear_2.weight", "BF16", {cfg.hidden_size, 4 * Dv});
        add("resampler.mlp.0.linear_2.bias", "BF16", {cfg.hidden_size});
    }

    // Full Whisper-medium Audio inventory (24 layers + conv1/2 + embed_positions + projection)
    const int64_t Da = cfg.audio.d_model;
    const int64_t Fa = cfg.audio.encoder_ffn_dim;
    add("apm.conv1.weight", "BF16", {Da, cfg.audio.num_mel_bins, 3});
    add("apm.conv1.bias", "BF16", {Da});
    add("apm.conv2.weight", "BF16", {Da, Da, 3});
    add("apm.conv2.bias", "BF16", {Da});
    add("apm.embed_positions.weight", "BF16", {cfg.audio.max_source_positions, Da});
    for (int l = 0; l < cfg.audio.encoder_layers; ++l) {
        const std::string ap = "apm.layers." + std::to_string(l) + ".";
        add(ap + "self_attn_layer_norm.weight", "BF16", {Da});
        add(ap + "self_attn_layer_norm.bias", "BF16", {Da});
        add(ap + "self_attn.q_proj.weight", "BF16", {Da, Da});
        add(ap + "self_attn.q_proj.bias", "BF16", {Da});
        add(ap + "self_attn.k_proj.weight", "BF16", {Da, Da});
        add(ap + "self_attn.v_proj.weight", "BF16", {Da, Da});
        add(ap + "self_attn.v_proj.bias", "BF16", {Da});
        add(ap + "self_attn.out_proj.weight", "BF16", {Da, Da});
        add(ap + "self_attn.out_proj.bias", "BF16", {Da});
        add(ap + "final_layer_norm.weight", "BF16", {Da});
        add(ap + "final_layer_norm.bias", "BF16", {Da});
        add(ap + "fc1.weight", "BF16", {Fa, Da});
        add(ap + "fc1.bias", "BF16", {Fa});
        add(ap + "fc2.weight", "BF16", {Da, Fa});
        add(ap + "fc2.bias", "BF16", {Da});
    }
    add("apm.layer_norm.weight", "BF16", {Da});
    add("apm.layer_norm.bias", "BF16", {Da});
    add("audio_projection_layer.linear1.weight", "BF16", {cfg.hidden_size, Da});
    add("audio_projection_layer.linear1.bias", "BF16", {cfg.hidden_size});
    add("audio_projection_layer.linear2.weight", "BF16", {cfg.hidden_size, cfg.hidden_size});
    add("audio_projection_layer.linear2.bias", "BF16", {cfg.hidden_size});

    // Full 20L Llama Talker inventory
    const int64_t Dt = cfg.tts.hidden_size;
    const int64_t It = cfg.tts.intermediate_size;
    const int64_t Vt = cfg.tts.num_audio_tokens;
    const int64_t kv_dim = static_cast<int64_t>(cfg.tts.num_key_value_heads) * cfg.tts.head_dim;
    add("tts.emb_text.weight", "BF16", {MiniCPMO55TokenTable::kTtsTextVocabLimit, Dt});
    add("tts.emb_code.0.weight", "BF16", {Vt, Dt});
    add("tts.head_code.0.parametrizations.weight.original0", "BF16", {Vt, 1});
    add("tts.head_code.0.parametrizations.weight.original1", "BF16", {Vt, Dt});
    for (int l = 0; l < cfg.tts.num_hidden_layers; ++l) {
        const std::string tp = "tts.model.layers." + std::to_string(l) + ".";
        add(tp + "input_layernorm.weight", "BF16", {Dt});
        add(tp + "self_attn.q_proj.weight", "BF16", {Dt, Dt});
        add(tp + "self_attn.k_proj.weight", "BF16", {kv_dim, Dt});
        add(tp + "self_attn.v_proj.weight", "BF16", {kv_dim, Dt});
        add(tp + "self_attn.o_proj.weight", "BF16", {Dt, Dt});
        add(tp + "post_attention_layernorm.weight", "BF16", {Dt});
        add(tp + "mlp.gate_proj.weight", "BF16", {It, Dt});
        add(tp + "mlp.up_proj.weight", "BF16", {It, Dt});
        add(tp + "mlp.down_proj.weight", "BF16", {Dt, It});
    }
    add("tts.model.norm.weight", "BF16", {Dt});
    add("tts.projector_semantic.linear1.weight", "BF16", {Dt, cfg.hidden_size});
    add("tts.projector_semantic.linear1.bias", "BF16", {Dt});
    add("tts.projector_semantic.linear2.weight", "BF16", {Dt, Dt});
    add("tts.projector_semantic.linear2.bias", "BF16", {Dt});
    add("tts.projector_spk.linear1.weight", "BF16", {Dt, cfg.hidden_size});
    add("tts.projector_spk.linear1.bias", "BF16", {Dt});
    add("tts.projector_spk.linear2.weight", "BF16", {Dt, Dt});
    add("tts.projector_spk.linear2.bias", "BF16", {Dt});
    add("tts.projector_semantic_norm.weight", "BF16", {Dt});
    add("tts.projector_semantic_norm.bias", "BF16", {Dt});
    add("tts.projector_spk_norm.weight", "BF16", {Dt});
    add("tts.projector_spk_norm.bias", "BF16", {Dt});
    return m;
}

void test_config_and_manifest() {
    const JsonVal base = make_base_55_config_json();
    const JsonVal w4 = make_w4_46_config_json();

    // Base BF16 config
    const MiniCPMO55Config c_base = parse_minicpmo55_config(base);
    assert(c_base.num_layers == 40);
    assert(c_base.num_linear_layers() == 30);
    assert(c_base.num_full_layers() == 10);
    assert(c_base.gdn_c_qkv() == 8192);
    assert(c_base.kv_bytes_per_token() == 20480ULL);
    assert(!c_base.has_mtp); // Derived from tensors, not config!
    assert(c_base.expert_format == MiniCPMO55ExpertFormat::Bf16Dense);
    assert(!c_base.needs_base_metadata_overlay);
    assert(c_base.tts.normalize_projected_hidden_type == "l2_norm");

    // Unknown normalize_projected_hidden_type must fail closed
    {
        JsonVal bad_norm = base;
        bad_norm.obj["tts_config"].obj["normalize_projected_hidden_type"].str = "rms_norm";
        expect_throw([&]() { (void)parse_minicpmo55_config(bad_norm); }, "unknown normalize_projected_hidden_type");
    }

    // W4 config alone flags needs_base_metadata_overlay
    const MiniCPMO55Config c_w4_raw = parse_minicpmo55_config(w4);
    assert(c_w4_raw.expert_format == MiniCPMO55ExpertFormat::CompressedInt4G128);
    assert(c_w4_raw.needs_base_metadata_overlay);

    // W4 config with base-5.5 overlay keeps W4 quant recipe + gets 5.5 protocol flags
    const MiniCPMO55Config c_w4 = parse_minicpmo55_config(w4, &base);
    assert(c_w4.expert_format == MiniCPMO55ExpertFormat::CompressedInt4G128);
    assert(c_w4.duplex_slot_protocol);
    assert(!c_w4.needs_base_metadata_overlay);

    // Fail-closed on unsupported quantization recipes in ANY group (not just group_0)
    {
        JsonVal bad_q = w4;
        bad_q.obj["quantization_config"].obj["config_groups"].obj["group_0"].obj["weights"].obj["symmetric"].b = false;
        expect_throw([&]() { (void)parse_minicpmo55_config(bad_q, &base); }, "asymmetric INT4 group_0");

        JsonVal bad_g1 = w4;
        JsonVal g1 = bad_g1.obj["quantization_config"].obj["config_groups"].obj["group_0"];
        g1.obj["weights"].obj["group_size"].i64 = 64;
        g1.obj["weights"].obj["group_size"].num = 64;
        bad_g1.obj["quantization_config"].obj["config_groups"].obj["group_1"] = g1;
        expect_throw([&]() { (void)parse_minicpmo55_config(bad_g1, &base); }, "bad group_1 group_size");
    }

    // Validate W4 manifest remapping + 6 obsolete discards + full modality inventory
    auto inv_w4 = build_synthetic_inventory(c_w4, true);
    const auto rep = validate_minicpmo55_manifest(c_w4, inv_w4);
    assert(rep.valid && rep.is_w4 && rep.has_vision && rep.has_audio && rep.has_tts && !rep.has_mtp);
    assert(rep.discarded_obsolete_tensors == 6);
    assert(rep.remapped_count == 20);
    assert(rep.w4_expert_projections == 40 * 256 * 3);
    assert(rep.canonical_to_raw.at("vpm.vit_merger.self_attn.q_proj.weight") == "vit_merger.self_attn.q_proj.weight");
    assert(rep.canonical_to_raw.at("resampler.mlp.0.linear_1.weight") == "resampler.mlp.0.mlp.0.weight");

    // Missing Whisper layer must fail closed when audio is present
    {
        auto inv_no_wh = inv_w4;
        inv_no_wh.erase("apm.layers.23.fc2.weight");
        expect_throw([&]() { (void)validate_minicpmo55_manifest(c_w4, inv_no_wh); }, "missing Whisper layer");
    }

    // Wrong resampler shape ([2048, 4608] instead of [4608, 4608]) must fail closed
    {
        auto inv_bad_res = inv_w4;
        inv_bad_res["resampler.mlp.0.mlp.0.weight"] = {"BF16", {2048, 4608}, 2048ULL * 4608 * 2, std::nullopt};
        expect_throw([&]() { (void)validate_minicpmo55_manifest(c_w4, inv_bad_res); }, "wrong resampler linear_1 shape");
    }

    // Wrong logical weight_shape value must fail closed
    {
        auto inv_bad_ws = inv_w4;
        inv_bad_ws["llm.model.layers.0.mlp.experts.0.gate_proj.weight_shape"].weight_shape_vals =
            std::array<int64_t, 2>{256, 2048};
        expect_throw([&]() { (void)validate_minicpmo55_manifest(c_w4, inv_bad_ws); }, "wrong logical weight_shape");
    }

    // Missing tokenizer.json in a real directory marks tokenizer check incomplete (never silently validated)
    {
        const auto tmp_dir = std::filesystem::temp_directory_path() / "xe_mcpo55_no_tok_test";
        std::filesystem::create_directories(tmp_dir);
        const auto rep_no_tok = validate_minicpmo55_manifest(c_w4, inv_w4, tmp_dir.string());
        assert(rep_no_tok.valid);
        assert(!rep_no_tok.tokenizer_validated);
        assert(rep_no_tok.tokenizer_status.find("incomplete") != std::string::npos);
        std::filesystem::remove_all(tmp_dir);
    }

    // Canonical collision must fail closed
    auto inv_coll = inv_w4;
    inv_coll["vpm.vit_merger.self_attn.q_proj.weight"] = {"BF16", {1152, 1152}, 1152 * 1152 * 2, std::nullopt};
    expect_throw([&]() { (void)validate_minicpmo55_manifest(c_w4, inv_coll); }, "canonical collision");

    // Unexpected zero_point or g_idx must fail closed
    auto inv_zp = inv_w4;
    inv_zp["llm.model.layers.0.mlp.experts.0.gate_proj.weight_zero_point"] = {"I32", {512, 2}, 4096, std::nullopt};
    expect_throw([&]() { (void)validate_minicpmo55_manifest(c_w4, inv_zp); }, "unexpected zero_point");

    // TTS 248,144 row invariant: resized to 248,168 must fail closed
    auto inv_tts = inv_w4;
    inv_tts["tts.emb_text.weight"] = {"BF16", {248168, 768}, 248168ULL * 768 * 2, std::nullopt};
    expect_throw([&]() { (void)validate_minicpmo55_manifest(c_w4, inv_tts); }, "resized tts.emb_text");

    // INT4 g128 reference unpack exactness
    std::vector<uint32_t> packed(16, 0u);
    packed[0] = 0x76543210u;
    packed[1] = 0xFEDCBA98u;
    const uint16_t sc = mcpo_f32_to_bf16(0.25f);
    std::vector<float> out(128, 0.0f);
    unpack_compressed_int4_g128_ref(packed.data(), &sc, 1, 128, out.data());
    for (int j = 0; j < 16; ++j) {
        const float expected = static_cast<float>(j - 8) * 0.25f;
        assert(std::fabs(out[static_cast<size_t>(j)] - expected) < 1e-6f);
    }

    // PyTorch weight_norm BF16 materialization
    const uint16_t g[1] = {mcpo_f32_to_bf16(5.0f)};
    const uint16_t v[2] = {mcpo_f32_to_bf16(3.0f), mcpo_f32_to_bf16(4.0f)};
    uint16_t w_out[2] = {0, 0};
    materialize_weight_norm_bf16(g, v, 1, 2, w_out);
    assert(std::fabs(mcpo_bf16_to_f32(w_out[0]) - 3.0f) < 1e-3f);
    assert(std::fabs(mcpo_bf16_to_f32(w_out[1]) - 4.0f) < 1e-3f);

    // Native Qwen-XML tool-calling support for minicpmo chat (matches upstream chat_template.jinja)
    Tokenizer tok_check;
    assert(tok_check.supports_tool_calling("minicpmo"));
    assert(tok_check.supports_tool_calling("minicpmo55"));
    {
        ChatTemplateOptions opt;
        opt.add_generation_prompt = true;
        opt.enable_thinking = false;
        opt.tools_json = {
            R"({"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})"
        };
        std::vector<ChatMessage> msgs;
        msgs.push_back({"system", "Be concise.", ""});
        msgs.push_back({"user", "First question", ""});
        ChatMessage old_asst;
        old_asst.role = "assistant";
        old_asst.reasoning = "old secret thought";
        old_asst.content = "First answer";
        msgs.push_back(std::move(old_asst));
        msgs.push_back({"user", "Weather in Madrid?", ""});
        ChatMessage call_asst;
        call_asst.role = "assistant";
        call_asst.reasoning = "need weather tool";
        ChatToolCall tc;
        tc.id = "call_1";
        tc.name = "get_weather";
        tc.arguments_json = R"({"city":"Madrid"})";
        call_asst.tool_calls.push_back(tc);
        msgs.push_back(std::move(call_asst));
        msgs.push_back({"tool", R"({"temp_c":22})", ""});

        const std::string rendered = tok_check.apply_chat_template("minicpmo", msgs, opt);
        assert(rendered.find("# Tools\n\nYou have access to the following functions:\n\n<tools>\n") != std::string::npos);
        assert(rendered.find("Be concise.<|im_end|>\n") != std::string::npos);
        assert(rendered.find("old secret thought") == std::string::npos);
        assert(rendered.find("<|im_start|>assistant\n<think>\n\n</think>\n\nFirst answer<|im_end|>\n") != std::string::npos);
        assert(rendered.find("<think>\nneed weather tool\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nMadrid\n</parameter>\n</function>\n</tool_call><|im_end|>\n") != std::string::npos);
        assert(rendered.find("<|im_start|>user\n<tool_response>\n{\"temp_c\":22}\n</tool_response><|im_end|>\n") != std::string::npos);
        assert(rendered.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));

        opt.tool_choice_mode = "function";
        opt.tool_choice_name = "get_weather";
        const std::string forced = tok_check.apply_chat_template("minicpmo", msgs, opt);
        assert(forced.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n<function=get_weather>\n"));
        assert(tok_check.chat_tool_choice_prefill("minicpmo", opt) == "<tool_call>\n<function=get_weather>\n");
    }
    std::printf("[PASS] test_config_and_manifest\n");
}

void test_vision_grid_and_canvas_positions() {
    auto g448 = compute_minicpmo55_vision_grid(448, 448);
    assert(g448.out_h == 8 && g448.out_w == 8 && g448.num_vision_rows() == 64);

    // OpenBMB processing_minicpmo.py:148-167 parity: 1130x1000 -> int height 421, int width 475 -> 8x8=64
    auto g1130 = compute_minicpmo55_vision_grid(1130, 1000);
    assert(g1130.out_h == 8 && g1130.out_w == 8 && g1130.num_vision_rows() == 64);

    auto g720 = compute_minicpmo55_vision_grid(1280, 720);
    assert(g720.out_h == 6 && g720.out_w == 11 && g720.num_vision_rows() == 66);

    auto g480 = compute_minicpmo55_vision_grid(640, 480);
    assert(g480.out_h == 7 && g480.out_w == 9 && g480.num_vision_rows() == 63);

    auto gport = compute_minicpmo55_vision_grid(720, 1280);
    assert(gport.out_h == 11 && gport.out_w == 6 && gport.num_vision_rows() == 66);

    expect_throw([]() { (void)compute_minicpmo55_vision_grid(0, 448); }, "zero width");

    // 720p Omni unit: <unit>, <user_video_slot>, [<image>, 66 rows, </image>], </user_video_slot>,
    //                 <user_audio_slot>, 10 audio rows, </user_audio_slot>, <ai_spoken_slot>
    // Total KV rows = 1 + 1 + 68 + 1 + 1 + 10 + 1 + 1 = 84; canvas delta = 2 + (11+1) + 14 = 28!
    CanvasStreamPositions cs;
    std::vector<MiniCPMO55RowPos> rows;
    cs.append_scalar_run(2, rows);
    const int p_before_img = cs.canvas_cursor();
    assert(p_before_img == 2);
    cs.append_unsliced_image_group(g720.out_h, g720.out_w, rows);
    assert(rows[2].t == 2 && rows[2].h == 1 && rows[2].w == 1);     // <image>
    assert(rows[3].t == 2 && rows[3].h == 2 && rows[3].w == 2);     // (0,0)
    assert(rows[68].t == 2 && rows[68].h == 7 && rows[68].w == 12); // (5,10)
    assert(rows[69].t == 2 && rows[69].h == 8 && rows[69].w == 13); // </image>
    assert(cs.canvas_cursor() == 2 + 11 + 1);                       // 14

    cs.append_scalar_run(14, rows);
    assert(static_cast<int>(rows.size()) == 84);
    assert(cs.kv_cursor() == 84);
    assert(cs.canvas_cursor() == 28);

    // Snapshot & restore round-trip
    const auto snap = cs.snapshot();
    cs.next_scalar();
    assert(cs.kv_cursor() == 85 && cs.canvas_cursor() == 29);
    cs.restore(snap);
    assert(cs.kv_cursor() == 84 && cs.canvas_cursor() == 28);
    std::printf("[PASS] test_vision_grid_and_canvas_positions\n");
}

void test_rolling_mel_and_whisper_30_blocks() {
    MiniCPMO55RollingMel mel;
    std::vector<float> one_sec(16000, 0.0f);
    for (int i = 0; i < 16000; ++i) {
        one_sec[static_cast<size_t>(i)] =
            0.25f * std::sin(2.0f * 3.14159265f * 440.0f * i / 16000.0f) +
            0.10f * std::cos(2.0f * 3.14159265f * 1230.0f * i / 16000.0f);
    }

    // Non-finite PCM must fail closed
    auto bad = one_sec;
    bad[100] = std::numeric_limits<float>::quiet_NaN();
    expect_throw([&]() { (void)mel.push_pcm(bad.data(), static_cast<int>(bad.size())); }, "NaN PCM");

    // Verify 30 consecutive 16,000-sample blocks through RollingMel + Whisper chunk plan:
    // Every block yields 50 valid CNN frames -> 10 LLM rows; ONLY reset is before block 30 (1450 + 52 >= 1500).
    int whisper_kv = 0;
    int reset_count = 0;
    int reset_block = -1;
    bool saw_5s = false;
    bool saw_30s_slide = false;

    for (int block = 1; block <= 30; ++block) {
        const auto c = mel.push_pcm(one_sec.data(), 16000);
        if (block == 1) {
            assert(mel.mic_block_count() == 1);
            assert(mel.carry_size() == 80);
            assert(c.num_mel_frames == 102);
            assert(c.left_trim_cnn == 0 && c.right_trim_cnn == 1 && c.valid_cnn_frames == 50);
            assert(!mel.norm_dynamic());

            // Snapshot/restore check right after block 1
            const auto snap1 = mel.snapshot();
            const auto c2_tmp = mel.push_pcm(one_sec.data(), 16000);
            assert(c2_tmp.num_mel_frames == 104 && c2_tmp.left_trim_cnn == 1 && c2_tmp.right_trim_cnn == 1);
            mel.restore(snap1);
            assert(mel.mic_block_count() == 1 && mel.whisper_cached_pos() == c.whisper_cached_pos_after);
        } else {
            assert(c.num_mel_frames == 104);
            assert(c.left_trim_cnn == 1 && c.right_trim_cnn == 1 && c.valid_cnn_frames == 50);
        }

        const auto plan = plan_minicpmo55_whisper_chunk(
            whisper_kv, c.num_mel_frames, c.left_trim_cnn, c.right_trim_cnn, false, 1500, 5);
        assert(plan.pre_trim_cnn == (block == 1 ? 51 : 52));
        assert(plan.valid_cnn_frames == 50);
        assert(plan.num_audio_tokens == 10);
        assert(plan.whisper_cache_reset == c.whisper_cache_reset);

        if (plan.whisper_cache_reset) {
            ++reset_count;
            reset_block = block;
            assert(whisper_kv == 1450);
            assert(plan.kv_start == 0);
            assert(plan.kv_total == 50);
        } else {
            assert(plan.kv_total == whisper_kv + 50);
        }
        whisper_kv = plan.kv_total;
        assert(whisper_kv == c.whisper_cached_pos_after);

        if (c.triggered_5s_norm) saw_5s = true;
        if (c.triggered_30s_slide) saw_30s_slide = true;
    }

    assert(saw_5s);
    assert(reset_count == 1 && reset_block == 30);
    assert(whisper_kv == 50);

    // Push 2 more blocks to trigger 30s rolling window slide
    for (int block = 31; block <= 32; ++block) {
        const auto c = mel.push_pcm(one_sec.data(), 16000);
        if (c.triggered_30s_slide) saw_30s_slide = true;
    }
    assert(saw_30s_slide);
    assert(mel.base_frame() > 0);
    std::printf("[PASS] test_rolling_mel_and_whisper_30_blocks\n");
}

void test_nofc_and_fc_controllers() {
    MiniCPMO55TokenTable tok;

    // 1. Binary FP32 threshold tie -> LISTEN, > threshold -> SPEAK
    {
        auto d_tie = evaluate_minicpmo55_ls_decision(1.0f, 1.0f, 0.5, false, false, 0, false, tok);
        assert(!d_tie.speak && d_tie.selected_token == tok.listen);

        const float delta = std::log(0.4f / 0.6f);
        auto d_spk = evaluate_minicpmo55_ls_decision(0.0f, delta, 0.3, false, false, 0, false, tok);
        assert(d_spk.speak && d_spk.selected_token == tok.speak);
    }

    // 2. No-FC slot mask (6 IDs), speech eligibility (< 248144), and strict epoch interrupt
    {
        MiniCPMO55NoFcController::Config nc;
        nc.force_listen_count = 1;
        MiniCPMO55NoFcController ctrl(tok, nc);
        auto mask6 = tok.nofc_slot_mask_ids();
        assert(mask6.size() == 6);
        for (int32_t id : mask6) {
            assert(id != tok.ai_non_spoken_slot_start && id != tok.ai_non_spoken_slot_end);
        }
        assert(ctrl.is_speech_eligible(tok.turn_eos));
        assert(!ctrl.is_speech_eligible(tok.listen));
        assert(!ctrl.is_speech_eligible(tok.chunk_eos));
        expect_throw([&]() { (void)ctrl.is_speech_eligible(tok.user_video_slot_start); }, "5.5 slot id in TTS stream");

        auto d0 = ctrl.decide(0.0f, 10.0f);
        assert(!d0.speak && d0.forced_listen);
        auto d1 = ctrl.decide(0.0f, 10.0f);
        assert(d1.speak && ctrl.open_turn());

        // Future epoch must fail closed; current epoch retires (1 -> 2); stale epoch is idempotent
        expect_throw([&]() { (void)ctrl.interrupt(2); }, "No-FC future interrupt epoch");
        auto ack1 = ctrl.interrupt(1);
        assert(ack1.retired_epoch == 1 && ack1.new_epoch == 2 && !ctrl.open_turn());
        auto ack_stale = ctrl.interrupt(1);
        assert(ack_stale.recovery == "already_retired" && ack_stale.new_epoch == 2);
    }

    // 3. minicpm4_xml parser: attribute syntax, entities, CDATA, schema casting, explicit parse errors
    {
        std::string name, args, err;
        assert(MiniCPMO55FcController::parse_minicpm4_xml_call(
            R"(<function name="show_note"><param name="text">Hello &amp; &lt;5.5&gt; &#65; &#x42; <![CDATA[<raw&tag>]]></param></function>)",
            name, args, &err, nullptr));
        assert(name == "show_note");
        std::string note_text;
        assert(MiniCPMO55FcController::validate_show_note_args(args, note_text));
        assert(note_text == "Hello & <5.5> A B <raw&tag>");

        // Reject Qwen-style <function=...> syntax with explicit error
        assert(!MiniCPMO55FcController::parse_minicpm4_xml_call(
            "<function=show_note><parameter=text>Hello 5.5</parameter></function>",
            name, args, &err, nullptr));
        assert(!err.empty());

        // Schema-guided casting: string, integer, number, boolean, array, object, nullable
        std::unordered_map<std::string, MiniCPMO55FcController::ToolDefinition> defs;
        MiniCPMO55FcController::ToolDefinition td;
        td.name = "schedule_task";
        td.properties["title"] = {"string", false};
        td.properties["count"] = {"integer", false};
        td.properties["ratio"] = {"number", false};
        td.properties["urgent"] = {"boolean", false};
        td.properties["tags"] = {"array", false};
        td.properties["meta"] = {"object", false};
        td.properties["note"] = {"string", true};
        td.required = {"title", "count"};
        defs[td.name] = td;

        const std::string xml_typed =
            "<function name='schedule_task'>"
            "<param name='title'>Deploy</param>"
            "<param name='count'>42</param>"
            "<param name='ratio'>0.75</param>"
            "<param name='urgent'>true</param>"
            "<param name='tags'>[\"b70\",\"mcpo\"]</param>"
            "<param name='meta'>{\"ok\":true}</param>"
            "<param name='note'/>"
            "</function>";
        assert(MiniCPMO55FcController::parse_minicpm4_xml_call(xml_typed, name, args, &err, &defs));
        const JsonVal parsed = JsonParser::parse(args);
        assert(parsed.at("title").as_str() == "Deploy");
        assert(parsed.at("count").as_int() == 42);
        assert(std::fabs(parsed.at("ratio").as_double() - 0.75) < 1e-6);
        assert(parsed.at("urgent").as_bool() == true);
        assert(parsed.at("tags").type == JsonVal::Array && parsed.at("tags").arr.size() == 2);
        assert(parsed.at("meta").type == JsonVal::Object && parsed.at("meta").at("ok").as_bool());
        assert(parsed.at("note").type == JsonVal::Null);

        // Missing required / invalid integer / unknown param all fail closed
        assert(!MiniCPMO55FcController::parse_minicpm4_xml_call(
            R"(<function name="schedule_task"><param name="title">Deploy</param></function>)",
            name, args, &err, &defs));
        assert(!MiniCPMO55FcController::parse_minicpm4_xml_call(
            R"(<function name="schedule_task"><param name="title">Deploy</param><param name="count">abc</param></function>)",
            name, args, &err, &defs));
        assert(!MiniCPMO55FcController::parse_minicpm4_xml_call(
            R"(<function name="schedule_task"><param name="title">Deploy</param><param name="count">1</param><param name="extra">x</param></function>)",
            name, args, &err, &defs));
    }

    // 4. FC Protocol FSM: AfterPad, bare continuation EOS rejection, non_spoken_eos_owed,
    //    invalid XML not staged, duplicate terminal callback rejection, exact 512-row event budget
    {
        MiniCPMO55FcController::Config fc;
        fc.omni_mode = true;
        fc.max_event_rows_per_unit = 512;
        MiniCPMO55FcController ctrl(42, tok, fc);

        // Lock geometry to 6x11, reject mid-session change to 8x8
        ctrl.validate_media_geometry(true, 6, 11);
        ctrl.validate_media_geometry(true, 6, 11);
        expect_throw([&]() { ctrl.validate_media_geometry(true, 8, 8); }, "FC geometry change");

        // Spoken new turn forbids TTS_PAD & wrong actor
        auto d_new = ctrl.begin_spoken_track(0.0f, 5.0f);
        assert(d_new.speak);
        expect_throw([&]() { ctrl.step_spoken(tok.tts_pad, MiniCPMO55FcController::Actor::Model); }, "TTS_PAD on new turn");
        expect_throw([&]() { ctrl.step_spoken(100, MiniCPMO55FcController::Actor::Framework); }, "Framework emitting spoken text");
        ctrl.step_spoken(100, MiniCPMO55FcController::Actor::Model);
        ctrl.step_spoken(tok.chunk_eos, MiniCPMO55FcController::Actor::Model);
        expect_throw([&]() { ctrl.step_spoken(tok.ai_spoken_slot_end, MiniCPMO55FcController::Actor::Model); }, "Model closing spoken slot");
        ctrl.step_spoken(tok.ai_spoken_slot_end, MiniCPMO55FcController::Actor::Framework);

        // Non-spoken: malformed <tool_call> returns parse_ok=false and is NOT staged; valid <tool_call> stages & commits
        ctrl.begin_non_spoken_track();
        ctrl.step_non_spoken(tok.think_start, MiniCPMO55FcController::Actor::Model);
        ctrl.step_non_spoken(tok.think_end, MiniCPMO55FcController::Actor::Model);
        ctrl.step_non_spoken(tok.tool_call_start, MiniCPMO55FcController::Actor::Model);
        expect_throw([&]() { ctrl.step_non_spoken(tok.tool_call_end, MiniCPMO55FcController::Actor::Model); }, "empty tool_call");
        // First tool_call: malformed Qwen syntax -> parse_ok=false, not staged
        ctrl.step_non_spoken(200, MiniCPMO55FcController::Actor::Model,
                             "<function=show_note><parameter=text>Bad</parameter></function>");
        auto bad_call = ctrl.step_non_spoken(tok.tool_call_end, MiniCPMO55FcController::Actor::Model);
        assert(bad_call.has_value() && !bad_call->parse_ok && !bad_call->parse_error.empty());
        // Second tool_call: canonical minicpm4_xml attribute syntax -> parse_ok=true, staged
        ctrl.step_non_spoken(tok.tool_call_start, MiniCPMO55FcController::Actor::Model);
        ctrl.step_non_spoken(201, MiniCPMO55FcController::Actor::Model,
                             R"(<function name="show_note"><param name="text">Hello 5.5</param></function>)");
        auto maybe_call = ctrl.step_non_spoken(tok.tool_call_end, MiniCPMO55FcController::Actor::Model);
        assert(maybe_call.has_value() && maybe_call->parse_ok);
        assert(maybe_call->name == "show_note");
        std::string note_text;
        assert(MiniCPMO55FcController::validate_show_note_args(maybe_call->arguments_json, note_text));
        assert(note_text == "Hello 5.5");
        ctrl.step_non_spoken(tok.non_spoken_eos, MiniCPMO55FcController::Actor::Model);
        ctrl.step_non_spoken(tok.ai_non_spoken_slot_end, MiniCPMO55FcController::Actor::Framework);

        auto empty_lease = ctrl.lease_pending_events();
        auto ready = ctrl.commit_unit(empty_lease);
        assert(ready.size() == 1); // Only the validated call was staged!

        // Exact 512-row budget: 505, 506, 507 must be rejected at enqueue (6 wrapper + 2 outer markers = 8)
        expect_throw([&]() { (void)ctrl.enqueue_tool_result(42, ready[0].call_id, "x", 507); }, "507 > 504 event budget");
        expect_throw([&]() { (void)ctrl.enqueue_tool_result(42, ready[0].call_id, "x", 506); }, "506 > 504 event budget");
        expect_throw([&]() { (void)ctrl.enqueue_tool_result(42, ready[0].call_id, "x", 505); }, "505 > 504 event budget");

        // Stale session rejected; live 504-row result fits exactly; duplicate terminal callback before commit rejected!
        assert(!ctrl.enqueue_tool_result(999, ready[0].call_id, "ok", 10));
        assert(ctrl.enqueue_tool_result(42, ready[0].call_id, "ok", 504));
        assert(!ctrl.enqueue_tool_result(42, ready[0].call_id, "dup", 10));
        assert(ctrl.pending_event_count() == 1);
        auto lease = ctrl.lease_pending_events();
        assert(lease.count == 1 && lease.total_rows == 512 && ctrl.pending_event_count() == 1);

        // Continuation turn: rejects bare SPEAK -> SPOKEN_SLOT_EOS; TTS_PAD enters AfterPad requiring SPOKEN_SLOT_EOS!
        auto d_cont = ctrl.begin_spoken_track(5.0f, 0.0f);
        assert(d_cont.speak && d_cont.locked_continuation);
        expect_throw([&]() { ctrl.step_spoken(tok.chunk_eos, MiniCPMO55FcController::Actor::Model); },
                     "bare SPEAK -> SPOKEN_SLOT_EOS on continuation");
        ctrl.step_spoken(tok.tts_pad, MiniCPMO55FcController::Actor::Model);
        assert(ctrl.spoken_state() == MiniCPMO55FcController::SpokenState::AfterPad);
        expect_throw([&]() { ctrl.step_spoken(tok.turn_eos, MiniCPMO55FcController::Actor::Model); },
                     "TTS_PAD -> TURN_EOS forbidden in AfterPad");
        expect_throw([&]() { ctrl.step_spoken(100, MiniCPMO55FcController::Actor::Model); },
                     "TTS_PAD -> ordinary text forbidden in AfterPad");
        ctrl.step_spoken(tok.chunk_eos, MiniCPMO55FcController::Actor::Model);
        ctrl.step_spoken(tok.ai_spoken_slot_end, MiniCPMO55FcController::Actor::Framework);

        // Budget hit immediately after </think> sets non_spoken_eos_owed across unit + Snapshot!
        ctrl.begin_non_spoken_track();
        const int budget = ctrl.non_spoken_budget(); // 25 on speak unit
        assert(budget == fc.max_non_spoken_speak);
        ctrl.step_non_spoken(tok.think_start, MiniCPMO55FcController::Actor::Model);
        for (int s = 0; s < budget - 2; ++s) {
            ctrl.step_non_spoken(300 + s, MiniCPMO55FcController::Actor::Model);
        }
        ctrl.step_non_spoken(tok.think_end, MiniCPMO55FcController::Actor::Model);
        assert(ctrl.non_spoken_state() == MiniCPMO55FcController::NonSpokenState::AfterWrapper);
        // Step budget is now exhausted -> Model cannot take another step; Framework must emit BUDGET_REACHED
        expect_throw([&]() { ctrl.step_non_spoken(tok.non_spoken_eos, MiniCPMO55FcController::Actor::Model); },
                     "non-spoken step past budget");
        ctrl.step_non_spoken(tok.non_spoken_budget_reached, MiniCPMO55FcController::Actor::Framework);
        assert(ctrl.non_spoken_state() == MiniCPMO55FcController::NonSpokenState::AfterEosOrBudget);
        assert(ctrl.non_spoken_eos_owed());
        ctrl.step_non_spoken(tok.ai_non_spoken_slot_end, MiniCPMO55FcController::Actor::Framework);
        (void)ctrl.commit_unit(lease);
        assert(ctrl.pending_event_count() == 0);

        // Snapshot & restore preserves non_spoken_eos_owed
        const auto snap = ctrl.snapshot();
        assert(snap.non_spoken_eos_owed);
        ctrl.restore(snap);
        assert(ctrl.non_spoken_eos_owed());

        // Next unit: finish spoken turn, then non-spoken starts in EosOwed (forbids NO_ACTION, allows NON_SPOKEN_EOS!)
        auto d_cont2 = ctrl.begin_spoken_track(5.0f, 0.0f);
        assert(d_cont2.speak && d_cont2.locked_continuation);
        ctrl.step_spoken(tok.turn_eos, MiniCPMO55FcController::Actor::Model);
        ctrl.step_spoken(tok.chunk_eos, MiniCPMO55FcController::Actor::Model);
        ctrl.step_spoken(tok.ai_spoken_slot_end, MiniCPMO55FcController::Actor::Framework);

        ctrl.begin_non_spoken_track();
        assert(ctrl.non_spoken_state() == MiniCPMO55FcController::NonSpokenState::EosOwed);
        expect_throw([&]() { ctrl.step_non_spoken(tok.no_action, MiniCPMO55FcController::Actor::Model); },
                     "NO_ACTION forbidden while non_spoken_eos_owed");
        ctrl.step_non_spoken(tok.non_spoken_eos, MiniCPMO55FcController::Actor::Model);
        assert(!ctrl.non_spoken_eos_owed());
        ctrl.step_non_spoken(tok.ai_non_spoken_slot_end, MiniCPMO55FcController::Actor::Framework);
        (void)ctrl.commit_unit(ctrl.lease_pending_events());

        // FC interrupt rejects future epoch
        expect_throw([&]() { (void)ctrl.interrupt(ctrl.epoch() + 1); }, "FC future interrupt epoch");
    }
    std::printf("[PASS] test_nofc_and_fc_controllers\n");
}

void test_talker_driver_and_flush_policy() {
    MiniCPMO55TalkerSampleParams p;
    std::vector<float> logits(static_cast<size_t>(p.acoustic_vocab_size), 0.0f);
    logits[10] = 2.0f;
    logits[11] = -2.0f;
    logits[6561] = 10.0f; // Acoustic EOS

    // While step_t < min_new_tokens, EOS 6561 must have exact probability 0
    auto pr0 = compute_talker_step_probs(logits.data(), {}, 0, 5, p);
    assert(pr0[6561] == 0.0f);
    assert(pr0[10] > pr0[11]);

    // Repeat penalty shrinks positive logit[10] and lowers its prob relative to unpenalized
    auto pr1 = compute_talker_step_probs(logits.data(), {10, 10, 10}, 3, 5, p);
    assert(pr1[10] < pr0[10]);

    // Deterministic Talker 26-draw driver: KV advances by L + emitted_codes (NEVER feeding discarded 26th draw!)
    {
        const int L = 5;
        // 1. Continuing non-final chunk: min_new_tokens=26 masks EOS across all 26 draws -> 25 codes, kv_delta = L + 25
        std::vector<int32_t> draws_cont(26, 42);
        auto r_cont = run_minicpmo55_talker_chunk_driver(
            L, /*max_codes=*/25, /*min_new_tokens=*/26, /*force_no_stop=*/true, /*acoustic_eos_id=*/6561,
            [&](int draw_idx, bool eos_masked, const std::vector<int32_t>&) {
                assert(eos_masked);
                return draws_cont[static_cast<size_t>(draw_idx)];
            });
        assert(r_cont.audio_codes.size() == 25);
        assert(!r_cont.reached_eos);
        assert(r_cont.kv_delta == L + 25);
        assert(r_cont.draws_performed == 26);

        // 2. Ordinary 26 non-EOS draws with min_new_tokens=0 -> 25 codes, kv_delta = L + 25
        auto r_26 = run_minicpmo55_talker_chunk_driver(
            L, 25, 0, false, 6561,
            [&](int draw_idx, bool eos_masked, const std::vector<int32_t>&) {
                assert(!eos_masked);
                return 100 + draw_idx;
            });
        assert(r_26.audio_codes.size() == 25);
        assert(!r_26.reached_eos);
        assert(r_26.kv_delta == L + 25);

        // 3. EOS at draw 0 -> 0 codes, kv_delta = L
        auto r_e0 = run_minicpmo55_talker_chunk_driver(
            L, 25, 0, false, 6561,
            [](int, bool, const std::vector<int32_t>&) { return 6561; });
        assert(r_e0.audio_codes.empty() && r_e0.reached_eos && r_e0.kv_delta == L);

        // 4. EOS at draw 7 -> 7 codes, kv_delta = L + 7
        auto r_e7 = run_minicpmo55_talker_chunk_driver(
            L, 25, 0, false, 6561,
            [](int d, bool, const std::vector<int32_t>&) { return (d == 7) ? 6561 : (200 + d); });
        assert(r_e7.audio_codes.size() == 7 && r_e7.reached_eos && r_e7.kv_delta == L + 7);
    }

    // No-FC Token2wav flush policy: early first flush (3 silence + 7 = 10), mel-floor carryover,
    // one-shot turn-start seam, multi-batch draining, and one-shot tail drain
    {
        MiniCPMO55Token2WavFlushPolicy nofc;
        nofc.fc_mode = false;
        nofc.reset_turn();
        // Arm a multi-chunk mel floor budget (20 frames) to verify carryover across calls
        // (7 consumed codes produce 14 mel frames -> 6 frames carry over to call 2!)
        nofc.set_mel_floor_frames_remaining(20);

        // 7 generated codes + 3 silence = 10 -> early flush! Retain 3 lookahead, 6 mel-floor frames remaining
        std::vector<int32_t> c7(7, 100);
        auto b1 = nofc.push_codes(c7, /*is_turn_end=*/false);
        assert(b1.size() == 1);
        assert(b1[0].emit_codes.size() == 10);
        assert(b1[0].consumed_codes == 7);
        assert(b1[0].pad_audio_left_to_1s);
        assert(b1[0].apply_turn_start_seam_notch);
        assert(b1[0].mel_floor_frames_budget == 20);
        assert(nofc.buffered_codes.size() == 3);
        assert(nofc.mel_floor_frames_remaining == 6);

        // Next 25 codes (3 + 25 = 28) -> steady flush, seam NOT re-applied, carries remaining 6 mel-floor frames
        std::vector<int32_t> c25(25, 101);
        auto b2 = nofc.push_codes(c25, /*is_turn_end=*/false);
        assert(b2.size() == 1);
        assert(b2[0].emit_codes.size() == 28);
        assert(!b2[0].apply_turn_start_seam_notch);
        assert(b2[0].mel_floor_frames_budget == 6);
        assert(nofc.buffered_codes.size() == 3);
        assert(nofc.mel_floor_frames_remaining == 0);

        // Multi-batch push: 50 new codes -> 53 buffered -> flushes 2 batches of 28 (consuming 25 each), keeps 3
        std::vector<int32_t> c50(50, 102);
        auto b3 = nofc.push_codes(c50, /*is_turn_end=*/false);
        assert(b3.size() == 2);
        assert(b3[0].emit_codes.size() == 28 && b3[0].mel_floor_frames_budget == 0);
        assert(b3[1].emit_codes.size() == 28 && b3[1].mel_floor_frames_budget == 0);
        assert(nofc.buffered_codes.size() == 3);

        // Final drain happens ONCE; second final call emits nothing!
        auto bf1 = nofc.push_codes({}, /*is_turn_end=*/true);
        assert(bf1.size() == 1 && bf1[0].is_final && bf1[0].emit_codes.size() == 3);
        auto bf2 = nofc.push_codes({}, /*is_turn_end=*/true);
        assert(bf2.empty());
    }

    // FC Token2wav flush policy stays separate: no early 10-code flush, no short-turn left-pad
    {
        MiniCPMO55Token2WavFlushPolicy fc;
        fc.fc_mode = true;
        fc.reset_turn();
        std::vector<int32_t> c7(7, 100);
        auto b0 = fc.push_codes(c7, false);
        assert(b0.empty()); // Waits for chunk_size + prelook = 28
        std::vector<int32_t> c18(18, 100);
        auto b1 = fc.push_codes(c18, false);
        assert(b1.size() == 1 && b1[0].emit_codes.size() == 28);
        assert(!b1[0].pad_audio_left_to_1s && b1[0].apply_turn_start_seam_notch && b1[0].mel_floor_frames_budget == 2);
        std::vector<int32_t> c25(25, 101);
        auto b2 = fc.push_codes(c25, false);
        assert(b2.size() == 1 && !b2[0].apply_turn_start_seam_notch && b2[0].mel_floor_frames_budget == 0);
    }

    std::printf("[PASS] test_talker_driver_and_flush_policy\n");
}

} // namespace

int main() {
    test_config_and_manifest();
    test_vision_grid_and_canvas_positions();
    test_rolling_mel_and_whisper_30_blocks();
    test_nofc_and_fc_controllers();
    test_talker_driver_and_flush_policy();
    std::printf("ALL MiniCPM-o 5.5 CPU TESTS PASSED\n");
    return 0;
}
