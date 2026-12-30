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
        "tts_config": {"hidden_size": 768, "intermediate_size": 3072, "num_hidden_layers": 20, "num_attention_heads": 12, "num_key_value_heads": 12, "max_position_embeddings": 4096, "num_audio_tokens": 6562, "num_text_tokens": 248144}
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
    auto add = [&](const std::string& name, const std::string& dtype, std::vector<int64_t> shape) {
        uint64_t elem = (dtype == "BF16") ? 2ULL : (dtype == "I32" || dtype == "F32") ? 4ULL : 8ULL;
        uint64_t n = 1;
        for (int64_t d : shape) n *= static_cast<uint64_t>(d);
        m[name] = {dtype, std::move(shape), n * elem};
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
                add(ep + "gate_proj.weight_shape", "I64", {2});
                add(ep + "up_proj.weight_packed", "I32", {cfg.moe_intermediate_size, cfg.hidden_size / 8});
                add(ep + "up_proj.weight_scale", "BF16", {cfg.moe_intermediate_size, cfg.hidden_size / 128});
                add(ep + "up_proj.weight_shape", "I64", {2});
                add(ep + "down_proj.weight_packed", "I32", {cfg.hidden_size, cfg.moe_intermediate_size / 8});
                add(ep + "down_proj.weight_scale", "BF16", {cfg.hidden_size, cfg.moe_intermediate_size / 128});
                add(ep + "down_proj.weight_shape", "I64", {2});
            }
        } else {
            add(lp + "mlp.experts.gate_up_proj", "BF16", {cfg.num_experts, cfg.moe_intermediate_size * 2, cfg.hidden_size});
            add(lp + "mlp.experts.down_proj", "BF16", {cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size});
        }
    }

    // Vision + Audio + TTS markers
    add("vpm.embeddings.patch_embedding.weight", "BF16", {1152, 3, 14, 14});
    if (w4_remapped_layout) {
        add("vit_merger.self_attn.q_proj.weight", "BF16", {1152, 1152});
        add("resampler.mlp.0.mlp.0.weight", "BF16", {2048, 4608});
        add("resampler.mlp.0.mlp.2.weight", "BF16", {2048, 2048});
        // All 6 documented obsolete W4 names
        add("vit_merger.layer_norm2.weight", "BF16", {1152});
        add("vit_merger.layer_norm2.bias", "BF16", {1152});
        add("vit_merger.mlp.fc1.weight", "BF16", {4304, 1152});
        add("vit_merger.mlp.fc1.bias", "BF16", {4304});
        add("vit_merger.mlp.fc2.weight", "BF16", {1152, 4304});
        add("vit_merger.mlp.fc2.bias", "BF16", {1152});
    } else {
        add("vpm.vit_merger.self_attn.q_proj.weight", "BF16", {1152, 1152});
        add("resampler.mlp.0.linear_1.weight", "BF16", {2048, 4608});
        add("resampler.mlp.0.linear_2.weight", "BF16", {2048, 2048});
    }
    add("apm.conv1.weight", "BF16", {1024, 80, 3});
    add("audio_projection_layer.linear1.weight", "BF16", {2048, 1024});
    add("tts.emb_text.weight", "BF16", {248144, 768});
    add("tts.head_code.0.parametrizations.weight.original0", "BF16", {6562, 1});
    add("tts.head_code.0.parametrizations.weight.original1", "BF16", {6562, 768});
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

    // W4 config alone flags needs_base_metadata_overlay
    const MiniCPMO55Config c_w4_raw = parse_minicpmo55_config(w4);
    assert(c_w4_raw.expert_format == MiniCPMO55ExpertFormat::CompressedInt4G128);
    assert(c_w4_raw.needs_base_metadata_overlay);

    // W4 config with base-5.5 overlay keeps W4 quant recipe + gets 5.5 protocol flags
    const MiniCPMO55Config c_w4 = parse_minicpmo55_config(w4, &base);
    assert(c_w4.expert_format == MiniCPMO55ExpertFormat::CompressedInt4G128);
    assert(c_w4.duplex_slot_protocol);
    assert(!c_w4.needs_base_metadata_overlay);

    // Fail-closed on unsupported quantization recipes (asymmetric / activation quant)
    JsonVal bad_q = w4;
    bad_q.obj["quantization_config"].obj["config_groups"].obj["group_0"].obj["weights"].obj["symmetric"].b = false;
    expect_throw([&]() { (void)parse_minicpmo55_config(bad_q, &base); }, "asymmetric INT4");

    // Validate W4 manifest remapping + 6 obsolete discards
    auto inv_w4 = build_synthetic_inventory(c_w4, true);
    const auto rep = validate_minicpmo55_manifest(c_w4, inv_w4);
    assert(rep.valid && rep.is_w4 && rep.has_vision && rep.has_audio && rep.has_tts && !rep.has_mtp);
    assert(rep.discarded_obsolete_tensors == 6);
    assert(rep.remapped_count == 3);
    assert(rep.w4_expert_projections == 40 * 256 * 3);
    assert(rep.canonical_to_raw.at("vpm.vit_merger.self_attn.q_proj.weight") == "vit_merger.self_attn.q_proj.weight");
    assert(rep.canonical_to_raw.at("resampler.mlp.0.linear_1.weight") == "resampler.mlp.0.mlp.0.weight");

    // Canonical collision must fail closed
    auto inv_coll = inv_w4;
    inv_coll["vpm.vit_merger.self_attn.q_proj.weight"] = {"BF16", {1152, 1152}, 1152 * 1152 * 2};
    expect_throw([&]() { (void)validate_minicpmo55_manifest(c_w4, inv_coll); }, "canonical collision");

    // Unexpected zero_point or g_idx must fail closed
    auto inv_zp = inv_w4;
    inv_zp["llm.model.layers.0.mlp.experts.0.gate_proj.weight_zero_point"] = {"I32", {512, 2}, 4096};
    expect_throw([&]() { (void)validate_minicpmo55_manifest(c_w4, inv_zp); }, "unexpected zero_point");

    // TTS 248,144 row invariant: resized to 248,168 must fail closed
    auto inv_tts = inv_w4;
    inv_tts["tts.emb_text.weight"] = {"BF16", {248168, 768}, 248168ULL * 768 * 2};
    expect_throw([&]() { (void)validate_minicpmo55_manifest(c_w4, inv_tts); }, "resized tts.emb_text");

    // INT4 g128 reference unpack exactness
    std::vector<uint32_t> packed(16, 0u);
    // Pack nibbles [0,1,2,3,4,5,6,7] -> q=[-8,-7,-6,-5,-4,-3,-2,-1] into word 0, [8..15] -> q=[0..7] into word 1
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

    // Native Qwen-XML tool-calling support for minicpmo family (matches upstream chat_template.jinja)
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
        // Historical turn before last_query_index strips thinking into empty <think> block; post-query turn preserves it.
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
    cs.append_scalar_run(2, rows); // <unit>, <user_video_slot>
    const int p_before_img = cs.canvas_cursor();
    assert(p_before_img == 2);
    cs.append_unsliced_image_group(g720.out_h, g720.out_w, rows);
    assert(rows[2].t == 2 && rows[2].h == 1 && rows[2].w == 1);     // <image>
    assert(rows[3].t == 2 && rows[3].h == 2 && rows[3].w == 2);     // (0,0)
    assert(rows[68].t == 2 && rows[68].h == 7 && rows[68].w == 12); // (5,10)
    assert(rows[69].t == 2 && rows[69].h == 8 && rows[69].w == 13); // </image>
    assert(cs.canvas_cursor() == 2 + 11 + 1);                       // 14

    cs.append_scalar_run(14, rows); // </user_video_slot> + <user_audio_slot> + 10 audio + </user_audio_slot> + <ai_spoken_slot>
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

void test_rolling_mel_streaming() {
    MiniCPMO55RollingMel mel;
    std::vector<float> one_sec(16000, 0.0f);
    for (int i = 0; i < 16000; ++i) {
        one_sec[static_cast<size_t>(i)] = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * i / 16000.0f);
    }

    // Non-finite PCM must fail closed
    auto bad = one_sec;
    bad[100] = std::numeric_limits<float>::quiet_NaN();
    expect_throw([&]() { (void)mel.push_pcm(bad.data(), static_cast<int>(bad.size())); }, "NaN PCM");

    // Block 1: 560 zero startup pad -> 16,560 -> 16,480 consumed + 80 carry, 102 mel frames, 50 CNN frames
    const auto c1 = mel.push_pcm(one_sec.data(), 16000);
    assert(mel.mic_block_count() == 1);
    assert(mel.carry_size() == 80);
    assert(c1.num_mel_frames == 102);
    assert(c1.left_trim_cnn == 0 && c1.right_trim_cnn == 1 && c1.valid_cnn_frames == 50);
    assert(!mel.norm_dynamic());

    // Snapshot before block 2, advance, then verify exact restore
    const auto snap1 = mel.snapshot();
    const auto c2 = mel.push_pcm(one_sec.data(), 16000);
    assert(c2.num_mel_frames == 104);
    assert(c2.left_trim_cnn == 1 && c2.right_trim_cnn == 1 && c2.valid_cnn_frames == 50);
    mel.restore(snap1);
    assert(mel.mic_block_count() == 1 && mel.whisper_cached_pos() == c1.whisper_cached_pos_after);

    // Run 31 seconds to verify 5s norm switch, 1500-pos Whisper reset, and 30s -> drop 10s slide
    bool saw_5s = false, saw_30s_slide = false, saw_whisper_reset = false;
    for (int sec = 2; sec <= 32; ++sec) {
        const auto c = mel.push_pcm(one_sec.data(), 16000);
        if (c.triggered_5s_norm) saw_5s = true;
        if (c.triggered_30s_slide) saw_30s_slide = true;
        if (c.whisper_cache_reset) saw_whisper_reset = true;
    }
    assert(saw_5s);
    assert(saw_30s_slide);
    assert(saw_whisper_reset);
    assert(mel.base_frame() > 0);
    std::printf("[PASS] test_rolling_mel_streaming\n");
}

void test_nofc_and_fc_controllers() {
    MiniCPMO55TokenTable tok;

    // 1. Binary FP32 threshold tie -> LISTEN, > threshold -> SPEAK
    {
        auto d_tie = evaluate_minicpmo55_ls_decision(1.0f, 1.0f, 0.5, false, false, 0, false, tok);
        assert(!d_tie.speak && d_tie.selected_token == tok.listen);

        // logit_speak - logit_listen = ln(0.4/0.6) => p_speak = 0.4 > 0.3 => SPEAK
        const float delta = std::log(0.4f / 0.6f);
        auto d_spk = evaluate_minicpmo55_ls_decision(0.0f, delta, 0.3, false, false, 0, false, tok);
        assert(d_spk.speak && d_spk.selected_token == tok.speak);
    }

    // 2. No-FC slot mask (6 IDs), speech eligibility (< 248144), and idempotent xe.interrupt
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

        // Force listen on unit 0 even with huge speak logit
        auto d0 = ctrl.decide(0.0f, 10.0f);
        assert(!d0.speak && d0.forced_listen);
        // Unit 1 speaks
        auto d1 = ctrl.decide(0.0f, 10.0f);
        assert(d1.speak && ctrl.open_turn());
        // Interrupt current epoch (1 -> 2), stale epoch 1 is idempotent
        auto ack1 = ctrl.interrupt(1);
        assert(ack1.retired_epoch == 1 && ack1.new_epoch == 2 && !ctrl.open_turn());
        auto ack_stale = ctrl.interrupt(1);
        assert(ack_stale.recovery == "already_retired" && ack_stale.new_epoch == 2);
    }

    // 3. FC Protocol FSM, geometry lock, event lease, call ledger, XML parser, show_note
    {
        MiniCPMO55FcController::Config fc;
        fc.omni_mode = true;
        MiniCPMO55FcController ctrl(42, tok, fc);

        // Lock geometry to 6x11, reject mid-session change to 8x8
        ctrl.validate_media_geometry(true, 6, 11);
        ctrl.validate_media_geometry(true, 6, 11);
        expect_throw([&]() { ctrl.validate_media_geometry(true, 8, 8); }, "FC geometry change");

        // Spoken new turn forbids TTS_PAD; continuation allows TTS_PAD
        auto d_new = ctrl.begin_spoken_track(0.0f, 5.0f);
        assert(d_new.speak);
        expect_throw([&]() { ctrl.step_spoken(tok.tts_pad, MiniCPMO55FcController::Actor::Model); }, "TTS_PAD on new turn");
        ctrl.step_spoken(100, MiniCPMO55FcController::Actor::Model);
        ctrl.step_spoken(tok.chunk_eos, MiniCPMO55FcController::Actor::Model);
        ctrl.step_spoken(tok.ai_spoken_slot_end, MiniCPMO55FcController::Actor::Framework);

        // Non-spoken: empty <think> allowed, empty <tool_call> forbidden, valid <tool_call> commits
        ctrl.begin_non_spoken_track();
        ctrl.step_non_spoken(tok.think_start, MiniCPMO55FcController::Actor::Model);
        ctrl.step_non_spoken(tok.think_end, MiniCPMO55FcController::Actor::Model);
        ctrl.step_non_spoken(tok.tool_call_start, MiniCPMO55FcController::Actor::Model);
        expect_throw([&]() { ctrl.step_non_spoken(tok.tool_call_end, MiniCPMO55FcController::Actor::Model); }, "empty tool_call");
        ctrl.step_non_spoken(200, MiniCPMO55FcController::Actor::Model,
                             "<function=show_note><parameter=text>Hello 5.5</parameter></function>");
        auto maybe_call = ctrl.step_non_spoken(tok.tool_call_end, MiniCPMO55FcController::Actor::Model);
        assert(maybe_call.has_value());
        assert(maybe_call->name == "show_note");
        std::string note_text;
        assert(MiniCPMO55FcController::validate_show_note_args(maybe_call->arguments_json, note_text));
        assert(note_text == "Hello 5.5");
        ctrl.step_non_spoken(tok.non_spoken_eos, MiniCPMO55FcController::Actor::Model);
        ctrl.step_non_spoken(tok.ai_non_spoken_slot_end, MiniCPMO55FcController::Actor::Framework);

        auto empty_lease = ctrl.lease_pending_events();
        auto ready = ctrl.commit_unit(empty_lease);
        assert(ready.size() == 1);

        // Stale session callback rejected; live session callback enqueues + leases FIFO + commits
        assert(!ctrl.enqueue_tool_result(999, ready[0].call_id, "ok", 10));
        assert(ctrl.enqueue_tool_result(42, ready[0].call_id, "ok", 10));
        assert(ctrl.pending_event_count() == 1);
        auto lease = ctrl.lease_pending_events();
        assert(lease.count == 1 && ctrl.pending_event_count() == 1); // Non-destructive until commit!

        // Continuation turn allows TTS_PAD
        auto d_cont = ctrl.begin_spoken_track(5.0f, 0.0f);
        assert(d_cont.speak && d_cont.locked_continuation);
        ctrl.step_spoken(tok.tts_pad, MiniCPMO55FcController::Actor::Model);
        ctrl.step_spoken(tok.turn_eos, MiniCPMO55FcController::Actor::Model);
        ctrl.step_spoken(tok.chunk_eos, MiniCPMO55FcController::Actor::Model);
        ctrl.step_spoken(tok.ai_spoken_slot_end, MiniCPMO55FcController::Actor::Framework);
        ctrl.begin_non_spoken_track();
        ctrl.step_non_spoken(tok.no_action, MiniCPMO55FcController::Actor::Model);
        ctrl.step_non_spoken(tok.ai_non_spoken_slot_end, MiniCPMO55FcController::Actor::Framework);
        (void)ctrl.commit_unit(lease);
        assert(ctrl.pending_event_count() == 0);
    }
    std::printf("[PASS] test_nofc_and_fc_controllers\n");
}

void test_talker_sampler_and_flush_policy() {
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

    // No-FC vs FC Token2wav flush policy divergence
    MiniCPMO55Token2WavFlushPolicy nofc;
    nofc.fc_mode = false;
    nofc.reset_turn();
    std::vector<int32_t> c25(25, 100);
    auto b_nofc = nofc.push_codes(c25, false); // 3 silence + 25 = 28 -> flush 28, keep 3 lookahead
    assert(b_nofc.has_value() && b_nofc->emit_codes.size() == 28);
    assert(b_nofc->pad_audio_left_to_1s && b_nofc->apply_initial_mel_floor);
    assert(nofc.buffered_codes.size() == 3);

    MiniCPMO55Token2WavFlushPolicy fc;
    fc.fc_mode = true;
    fc.reset_turn();
    auto b_fc1 = fc.push_codes(c25, false);
    assert(b_fc1.has_value() && !b_fc1->pad_audio_left_to_1s && b_fc1->apply_initial_mel_floor);
    auto b_fc2 = fc.push_codes(c25, false);
    assert(b_fc2.has_value() && !b_fc2->apply_initial_mel_floor); // Only first flush arms mel floor in FC!

    std::printf("[PASS] test_talker_sampler_and_flush_policy\n");
}

} // namespace

int main() {
    test_config_and_manifest();
    test_vision_grid_and_canvas_positions();
    test_rolling_mel_streaming();
    test_nofc_and_fc_controllers();
    test_talker_sampler_and_flush_policy();
    std::printf("ALL MiniCPM-o 5.5 CPU TESTS PASSED\n");
    return 0;
}
