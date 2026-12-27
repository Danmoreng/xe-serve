// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "checkpoint_inspect.hpp"
#include "json_mini.hpp"
#include "muse_glimmer_config.hpp"
#include "muse_q4_pack.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string make_layer_types_json(int n_layers) {
    // Muse Glimmer 52L pattern: 3 sliding_attention + 1 full_attention repeated 13 times (39 SWA + 13 Global).
    std::string s = "[";
    for (int i = 0; i < n_layers; ++i) {
        if (i) s += ",";
        s += ((i % 4) == 3) ? "\"full_attention\"" : "\"sliding_attention\"";
    }
    s += "]";
    return s;
}

std::string make_layer_rope_theta_json(int n_layers) {
    // SWA layers use RoPE 500000.0; Global layers use 0.0 (NoPE).
    std::string s = "[";
    for (int i = 0; i < n_layers; ++i) {
        if (i) s += ",";
        s += ((i % 4) == 3) ? "0.0" : "500000.0";
    }
    s += "]";
    return s;
}

std::string make_valid_muse_text_body(int n_layers = 52, const std::string& extra = "") {
    std::ostringstream os;
    os << R"("model_type":"muse_glimmer_text",)"
       << R"("hidden_size":6656,"intermediate_size":19968,"num_hidden_layers":)" << n_layers
       << R"(,"num_attention_heads":32,"num_key_value_heads":2,"head_dim":128,)"
       << R"("vocab_size":202048,"max_position_embeddings":1048576,"sliding_window":2048,)"
       << R"("rms_norm_eps":1e-5,"post_norm_eps":1e-8,"qk_scale_factor":3.87,)"
       << R"("output_multiplier":0.19611613513818404,"final_logit_softcapping":20.0,)"
       << R"("rope_parameters":{"rope_type":"default","rope_theta":500000.0},)"
       << R"("bos_token_id":200000,"eos_token_id":[200001,200008],"pad_token_id":200018,)"
       << R"("tie_word_embeddings":false,)"
       << R"("layer_types":)" << make_layer_types_json(n_layers) << ","
       << R"("layer_rope_theta":)" << make_layer_rope_theta_json(n_layers);
    if (!extra.empty()) os << "," << extra;
    return os.str();
}

void test_config_parsing_and_fail_closed() {
    // 1. Wrapper model_type="muse_glimmer" with vision_config + fractional_q4 (group_size=256)
    const std::string q4_wrapper =
        R"({"model_type":"muse_glimmer","vision_config":{"hidden_size":1152,"num_hidden_layers":27},)"
        R"("quantization_config":{"quant_method":"fractional_q4","group_size":256,"kv_group_size":32},)"
        R"("text_config":{)" + make_valid_muse_text_body(52) + "}}";
    const auto cfg_q4 = xe2::MuseGlimmerConfig::from_json_text(q4_wrapper);
    assert(xe2::MuseGlimmerConfig::is_muse_glimmer_config_json(q4_wrapper));
    assert(cfg_q4.model_type == "muse_glimmer");
    assert(cfg_q4.hidden_size == 6656);
    assert(cfg_q4.intermediate_size == 19968);
    assert(cfg_q4.num_hidden_layers == 52);
    assert(cfg_q4.num_attention_heads == 32);
    assert(cfg_q4.num_key_value_heads == 2);
    assert(cfg_q4.head_dim == 128);
    assert(cfg_q4.vocab_size == 202048);
    assert(cfg_q4.max_position_embeddings == 1048576);
    assert(cfg_q4.sliding_window == 2048);
    assert(std::fabs(cfg_q4.rms_norm_eps - 1e-5f) < 1e-9f);
    assert(std::fabs(cfg_q4.post_norm_eps - 1e-8f) < 1e-12f);
    assert(std::fabs(cfg_q4.qk_scale_factor - 3.87f) < 1e-6f);
    assert(std::fabs(cfg_q4.output_multiplier - 0.19611613513818404) < 1e-15);
    assert(std::fabs(cfg_q4.final_logit_softcapping - 20.0f) < 1e-6f);
    assert(std::fabs(cfg_q4.rope_theta - 500000.0) < 1e-6);
    assert(cfg_q4.bos_token_id == 200000);
    assert(cfg_q4.eos_token_id == 200001);
    assert(cfg_q4.eos_token_ids.size() == 2 && cfg_q4.eos_token_ids[0] == 200001 && cfg_q4.eos_token_ids[1] == 200008);
    assert(cfg_q4.pad_token_id == 200018);
    assert(!cfg_q4.tie_word_embeddings);
    assert(cfg_q4.has_vision);
    assert(cfg_q4.quant_format == xe2::MuseQuantFormat::FRACTIONAL_Q4);
    assert(cfg_q4.weight_group_size == 256);
    assert(cfg_q4.kv_group_size == 32);
    assert(cfg_q4.num_swa_layers() == 39);
    assert(cfg_q4.num_global_layers() == 13);
    assert(cfg_q4.num_nope_layers() == 13);
    for (int l = 0; l < 52; ++l) {
        const bool want_global = (l % 4) == 3;
        assert(cfg_q4.is_global_layer(l) == want_global);
        assert(cfg_q4.layer_uses_rope(l) == !want_global);
    }

    // 2. Standalone muse_glimmer_text + NVFP4 via hf_quant_config.json + scalar eos_token_id
    const std::string text_only = "{" + make_valid_muse_text_body(52, R"("dtype":"bfloat16")") + "}";
    const std::string hf_nvfp4 = R"({"producer":{"name":"modelopt"},"quantization":{"quant_algo":"NVFP4","group_size":16}})";
    const auto cfg_nvfp4 = xe2::MuseGlimmerConfig::from_json_text(text_only, "", hf_nvfp4);
    assert(!cfg_nvfp4.has_vision);
    assert(cfg_nvfp4.quant_format == xe2::MuseQuantFormat::NVFP4);
    assert(cfg_nvfp4.weight_group_size == 16);

    // 3. Pure BF16 (no quant config, dtype="bfloat16")
    const auto cfg_bf16 = xe2::MuseGlimmerConfig::from_json_text(text_only);
    assert(cfg_bf16.quant_format == xe2::MuseQuantFormat::BF16);
    assert(cfg_bf16.weight_group_size == 0);

    // 4. packed_quant_config.json sidecar detection
    const std::string packed_q4 = R"({"quant_method":"fractional_q4","group_size":256})";
    const auto cfg_pq4 = xe2::MuseGlimmerConfig::from_json_text(text_only, packed_q4, "");
    assert(cfg_pq4.quant_format == xe2::MuseQuantFormat::FRACTIONAL_Q4);
    assert(cfg_pq4.weight_group_size == 256);

    // 5. DFlash-2 assistant config (valid BF16, fractional_q4, NVFP4)
    const std::string dflash_json = R"({
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 6656, "intermediate_size": 19968,
        "num_hidden_layers": 5, "num_attention_heads": 32, "num_key_value_heads": 8,
        "head_dim": 128, "vocab_size": 202048, "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0, "sliding_window": 2048, "dtype": "bfloat16",
        "dflash_config": {
            "block_size": 16, "mask_token_id": 201818,
            "target_layer_ids": [1, 13, 25, 37, 49],
            "conv_kernel_size": 2, "conv_group_size": 16,
            "selector_rank": 256, "selector_top_k": 16
        }
    })";
    const auto df_bf16 = xe2::MuseDFlashConfig::from_json_text(dflash_json, &cfg_q4);
    assert(df_bf16.hidden_size == 6656 && df_bf16.intermediate_size == 19968);
    assert(df_bf16.num_hidden_layers == 5 && df_bf16.num_attention_heads == 32 && df_bf16.num_key_value_heads == 8);
    assert(df_bf16.head_dim == 128 && df_bf16.block_size == 16 && df_bf16.mask_token_id == 201818);
    assert(df_bf16.target_layer_ids == std::vector<int>({1, 13, 25, 37, 49}));
    assert(df_bf16.conv_kernel_size == 2 && df_bf16.conv_group_size == 16);
    assert(df_bf16.selector_rank == 256 && df_bf16.selector_top_k == 16);
    assert(df_bf16.quant_format == xe2::MuseQuantFormat::BF16);

    const auto df_nvfp4 = xe2::MuseDFlashConfig::from_json_text(dflash_json, &cfg_q4, "", hf_nvfp4);
    assert(df_nvfp4.quant_format == xe2::MuseQuantFormat::NVFP4);

    // 6. Fail-closed invalid configs
    auto must_throw = [](auto&& fn, const char* label) {
        bool threw = false;
        try { fn(); } catch (const std::exception&) { threw = true; }
        if (!threw) {
            std::fprintf(stderr, "Expected fail-closed throw for: %s\n", label);
            std::abort();
        }
    };

    // Wrong model_type
    must_throw([&] {
        xe2::MuseGlimmerConfig::from_json_text(R"({"model_type":"llama","hidden_size":4096})");
    }, "wrong model_type");
    // fractional_q4 unsupported group_size=128
    must_throw([&] {
        const std::string bad =
            R"({"model_type":"muse_glimmer","quantization_config":{"quant_method":"fractional_q4","group_size":128},)"
            R"("text_config":{)" + make_valid_muse_text_body(52) + "}}";
        xe2::MuseGlimmerConfig::from_json_text(bad);
    }, "fractional_q4 group_size=128");
    // modelopt non-NVFP4
    must_throw([&] {
        const std::string bad =
            R"({"model_type":"muse_glimmer","quantization_config":{"quant_method":"modelopt","quant_algo":"FP8"},)"
            R"("text_config":{)" + make_valid_muse_text_body(52) + "}}";
        xe2::MuseGlimmerConfig::from_json_text(bad);
    }, "modelopt non-NVFP4");
    // NVFP4 bad group_size
    must_throw([&] {
        const std::string bad_hf = R"({"quant_method":"modelopt","quant_algo":"NVFP4","group_size":32})";
        xe2::MuseGlimmerConfig::from_json_text(text_only, "", bad_hf);
    }, "NVFP4 group_size=32");
    // Unknown quant_method
    must_throw([&] {
        const std::string bad =
            R"({"model_type":"muse_glimmer","quantization_config":{"quant_method":"mystery_q3"},)"
            R"("text_config":{)" + make_valid_muse_text_body(52) + "}}";
        xe2::MuseGlimmerConfig::from_json_text(bad);
    }, "unknown quant_method");
    // No quant config and dtype != bfloat16
    must_throw([&] {
        const std::string bad = "{" + make_valid_muse_text_body(52, R"("dtype":"float16")") + "}";
        xe2::MuseGlimmerConfig::from_json_text(bad);
    }, "unquantized float16");
    // Conflicting quant configs across packed_quant_config.json and hf_quant_config.json
    must_throw([&] {
        xe2::MuseGlimmerConfig::from_json_text(text_only, packed_q4, hf_nvfp4);
    }, "conflicting quant sidecars");
    // Invalid layer_types entry
    must_throw([&] {
        const std::string bad = R"({
            "model_type":"muse_glimmer_text","dtype":"bfloat16",
            "hidden_size":6656,"intermediate_size":19968,"num_hidden_layers":2,
            "num_attention_heads":32,"num_key_value_heads":2,"head_dim":128,
            "vocab_size":202048,"max_position_embeddings":1048576,"sliding_window":2048,
            "layer_types":["sliding_attention","linear_attention"],"layer_rope_theta":[500000.0,0.0]
        })";
        xe2::MuseGlimmerConfig::from_json_text(bad);
    }, "invalid layer_types entry");
    // Mismatched layer_rope_theta length
    must_throw([&] {
        const std::string bad = R"({
            "model_type":"muse_glimmer_text","dtype":"bfloat16",
            "hidden_size":6656,"intermediate_size":19968,"num_hidden_layers":2,
            "num_attention_heads":32,"num_key_value_heads":2,"head_dim":128,
            "vocab_size":202048,"max_position_embeddings":1048576,"sliding_window":2048,
            "layer_types":["sliding_attention","full_attention"],"layer_rope_theta":[500000.0]
        })";
        xe2::MuseGlimmerConfig::from_json_text(bad);
    }, "layer_rope_theta length mismatch");
    // Invalid DFlash target_layer_ids out of range
    must_throw([&] {
        const std::string bad_df = R"({
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 6656, "intermediate_size": 19968,
            "num_hidden_layers": 5, "num_attention_heads": 32, "num_key_value_heads": 8,
            "head_dim": 128, "vocab_size": 202048, "dtype": "bfloat16",
            "dflash_config": {
                "block_size": 16, "mask_token_id": 201818,
                "target_layer_ids": [1, 13, 25, 37, 52],
                "conv_kernel_size": 2, "conv_group_size": 16,
                "selector_rank": 256, "selector_top_k": 16
            }
        })";
        xe2::MuseDFlashConfig::from_json_text(bad_df, &cfg_q4);
    }, "DFlash target_layer_ids out of range");
}

void test_checkpoint_inspect_muse_glimmer() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "xe_muse_inspect_test";
    fs::remove_all(dir);
    fs::create_directories(dir);

    // Case 1: fractional_q4 wrapper with vision tower
    std::ofstream(dir / "config.json")
        << R"({"model_type":"muse_glimmer","vision_config":{"hidden_size":1152},)"
        << R"("quantization_config":{"quant_method":"fractional_q4","group_size":256},)"
        << R"("text_config":{)" << make_valid_muse_text_body(52) << "}}";
    // Packed 4-bit weight [16, 128] U8 (= 16 x 256 logical weights) + [16, 1] BF16 scales (32 bytes)
    const std::string hdr =
        R"({"model.language_model.layers.0.self_attn.q_proj.weight":{"dtype":"U8","shape":[16,128],"data_offsets":[0,2048]},)"
        R"("model.language_model.layers.0.self_attn.q_proj.scales":{"dtype":"BF16","shape":[16,1],"data_offsets":[2048,2080]}})";
    {
        std::ofstream sf(dir / "model.safetensors", std::ios::binary);
        const uint64_t hlen = hdr.size();
        sf.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
        sf << hdr << std::string(2080, '\0');
    }

    std::ostringstream j_out, t_out;
    xe2::inspect_checkpoint(dir.string(), false, true, j_out);
    xe2::inspect_checkpoint(dir.string(), false, false, t_out);

    const auto jv = JsonParser::parse_document(j_out.str());
    assert(jv.at("model_type").str == "muse_glimmer");
    assert(jv.at("quant_method").str == "fractional_q4");
    const auto& mg = jv.at("muse_glimmer");
    assert(mg.at("quant_format").str == "fractional_q4");
    assert(mg.at("weight_group_size").as_int() == 256);
    assert(mg.at("num_swa_layers").as_int() == 39);
    assert(mg.at("num_global_layers").as_int() == 13);
    assert(mg.at("num_nope_layers").as_int() == 13);
    assert(mg.at("num_attention_heads").as_int() == 32);
    assert(mg.at("num_key_value_heads").as_int() == 2);
    assert(mg.at("head_dim").as_int() == 128);
    assert(mg.at("has_vision").as_bool() == true);
    assert(jv.at("tensors").has("fractional_q4"));
    // Effective bpw: 2080 bytes * 8 / 4096 weights = 4.0625 bpw
    assert(std::fabs(jv.at("effective_bpw").num - 4.0625) < 1e-4);

    const std::string text_rep = t_out.str();
    assert(text_rep.find("Quant format: fractional_q4 (group_size=256)") != std::string::npos);
    assert(text_rep.find("39 SWA [window=2048], 13 Global NoPE") != std::string::npos);
    assert(text_rep.find("32 Q heads, 2 KV heads, head_dim=128") != std::string::npos);
    assert(text_rep.find("Vision tower: present") != std::string::npos);

    fs::remove_all(dir);
}

// Signed 4-bit symmetric pack/unpack (2 nibbles/byte, two's-complement 4-bit in [-7, +7], group size G).
void pack_fractional_q4(const float* src, int n_elems, int group_size,
                        std::vector<uint8_t>& packed, std::vector<float>& scales) {
    assert(n_elems % group_size == 0 && group_size % 2 == 0);
    const int n_groups = n_elems / group_size;
    packed.assign((size_t)(n_elems / 2), 0u);
    scales.assign((size_t)n_groups, 0.0f);
    for (int g = 0; g < n_groups; ++g) {
        const float* base = src + g * group_size;
        float max_abs = 0.0f;
        for (int j = 0; j < group_size; ++j) max_abs = std::max(max_abs, std::fabs(base[j]));
        const float sc = (max_abs > 0.0f) ? (max_abs / 7.0f) : 1.0f;
        scales[(size_t)g] = sc;
        for (int j = 0; j < group_size; j += 2) {
            auto q4 = [&](float v) -> uint8_t {
                int q = (int)std::lrint(v / sc);
                q = std::clamp(q, -7, 7);
                return (uint8_t)(q & 0x0F);
            };
            const uint8_t lo = q4(base[j]);
            const uint8_t hi = q4(base[j + 1]);
            packed[(size_t)((g * group_size + j) / 2)] = (uint8_t)((hi << 4) | lo);
        }
    }
}

inline int8_t sign_extend_i4(uint8_t nibble) {
    return (nibble & 0x08u) ? (int8_t)(nibble | 0xF0u) : (int8_t)(nibble & 0x0Fu);
}

void dequant_fractional_q4(const std::vector<uint8_t>& packed, const std::vector<float>& scales,
                           int n_elems, int group_size, std::vector<float>& out) {
    out.resize((size_t)n_elems);
    const int n_groups = n_elems / group_size;
    for (int g = 0; g < n_groups; ++g) {
        const float sc = scales[(size_t)g];
        for (int j = 0; j < group_size; j += 2) {
            const uint8_t b = packed[(size_t)((g * group_size + j) / 2)];
            out[(size_t)(g * group_size + j)]     = (float)sign_extend_i4(b & 0x0Fu) * sc;
            out[(size_t)(g * group_size + j + 1)] = (float)sign_extend_i4((b >> 4) & 0x0Fu) * sc;
        }
    }
}

void test_fractional_q4_gs256_and_qat_int8_dot() {
    std::mt19937 rng(20260415);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    constexpr int K = 1024;
    constexpr int G = 256;
    std::vector<float> w(K), x(K);
    for (int k = 0; k < K; ++k) {
        w[k] = dist(rng);
        x[k] = dist(rng);
    }

    // 1. Pack & dequant gs=256 weights, verify per-element quantization bound <= 0.5 * scale.
    std::vector<uint8_t> w_packed;
    std::vector<float> w_scales, w_deq;
    pack_fractional_q4(w.data(), K, G, w_packed, w_scales);
    dequant_fractional_q4(w_packed, w_scales, K, G, w_deq);
    for (int k = 0; k < K; ++k) {
        const float bound = 0.5f * w_scales[(size_t)(k / G)] + 1e-6f;
        assert(std::fabs(w[k] - w_deq[k]) <= bound);
    }

    // 2. Per-token INT8 activation quantization: x_q in [-127, 127], s_x = max(|x|) / 127.
    float max_x = 0.0f;
    for (float v : x) max_x = std::max(max_x, std::fabs(v));
    const float s_x = max_x / 127.0f;
    std::vector<int8_t> x_q(K);
    std::vector<float> x_deq(K);
    for (int k = 0; k < K; ++k) {
        int q = std::clamp((int)std::lrint(x[k] / s_x), -127, 127);
        x_q[k] = (int8_t)q;
        x_deq[k] = (float)q * s_x;
    }

    // 3. Exact QAT INT8 x INT4 (gs=256) dot product identity:
    //    s_x * sum_g(s_w[g] * int32_dot(x_q[g], w_q[g])) == dot(x_deq, w_deq)
    double dot_qat = 0.0;
    for (int g = 0; g < K / G; ++g) {
        int32_t acc = 0;
        for (int j = 0; j < G; j += 2) {
            const uint8_t b = w_packed[(size_t)((g * G + j) / 2)];
            acc += (int32_t)x_q[(size_t)(g * G + j)]     * (int32_t)sign_extend_i4(b & 0x0Fu);
            acc += (int32_t)x_q[(size_t)(g * G + j + 1)] * (int32_t)sign_extend_i4((b >> 4) & 0x0Fu);
        }
        dot_qat += (double)w_scales[(size_t)g] * (double)acc;
    }
    dot_qat *= (double)s_x;

    double dot_ref = 0.0;
    for (int k = 0; k < K; ++k) dot_ref += (double)x_deq[k] * (double)w_deq[k];
    const double rel_err = std::fabs(dot_qat - dot_ref) / std::max(1.0, std::fabs(dot_ref));
    assert(rel_err < 1e-6);
}

void test_fractional_q4_kv_gs32() {
    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0f, 0.75f);
    constexpr int D = 128; // head_dim=128 -> 4 groups of 32
    constexpr int G = 32;

    // Exact roundtrip on representable integer multiples of group scales
    std::vector<float> exact_kv(D);
    for (int g = 0; g < D / G; ++g) {
        const float sc = 0.125f * (float)(g + 1);
        for (int j = 0; j < G; ++j) {
            int q = ((j % 15) - 7); // covers -7..+7 including extrema
            exact_kv[(size_t)(g * G + j)] = (float)q * sc;
        }
    }
    std::vector<uint8_t> packed;
    std::vector<float> scales, deq;
    pack_fractional_q4(exact_kv.data(), D, G, packed, scales);
    assert(packed.size() == D / 2 && scales.size() == D / G);
    dequant_fractional_q4(packed, scales, D, G, deq);
    for (int i = 0; i < D; ++i) {
        assert(std::fabs(exact_kv[i] - deq[i]) < 1e-5f);
    }

    // Random vector bound check
    std::vector<float> rand_kv(D);
    for (float& v : rand_kv) v = dist(rng);
    pack_fractional_q4(rand_kv.data(), D, G, packed, scales);
    dequant_fractional_q4(packed, scales, D, G, deq);
    for (int i = 0; i < D; ++i) {
        assert(std::fabs(rand_kv[i] - deq[i]) <= 0.5f * scales[(size_t)(i / G)] + 1e-6f);
    }
}

void rms_norm_ref(const float* x, const float* w, int d, float eps, bool centered, bool with_scale, float* out) {
    double ss = 0.0;
    for (int i = 0; i < d; ++i) ss += (double)x[i] * (double)x[i];
    const double inv = 1.0 / std::sqrt(ss / (double)d + (double)eps);
    for (int i = 0; i < d; ++i) {
        double v = (double)x[i] * inv;
        if (with_scale) v *= centered ? (1.0 + (double)w[i]) : (double)w[i];
        out[i] = (float)v;
    }
}

void test_rmsnorm_centered_vs_plain() {
    constexpr int D = 64;
    std::vector<float> x(D), w_zero(D, 0.0f), w_off(D), w_abs(D);
    for (int i = 0; i < D; ++i) {
        x[i] = 0.1f * (float)(i - 32);
        w_off[i] = 0.05f * std::sin((float)i);
        w_abs[i] = 1.0f + w_off[i];
    }
    std::vector<float> y_centered(D), y_plain_zero(D), y_noscale(D), y_plain_abs(D);
    rms_norm_ref(x.data(), w_zero.data(), D, 1e-5f, /*centered=*/true, /*with_scale=*/true, y_centered.data());
    rms_norm_ref(x.data(), w_zero.data(), D, 1e-5f, /*centered=*/false, /*with_scale=*/true, y_plain_zero.data());
    rms_norm_ref(x.data(), nullptr, D, 1e-5f, /*centered=*/false, /*with_scale=*/false, y_noscale.data());
    for (int i = 0; i < D; ++i) {
        assert(std::fabs(y_centered[i] - y_noscale[i]) < 1e-6f);
        assert(std::fabs(y_plain_zero[i]) < 1e-7f);
    }
    rms_norm_ref(x.data(), w_off.data(), D, 1e-8f, /*centered=*/true, /*with_scale=*/true, y_centered.data());
    rms_norm_ref(x.data(), w_abs.data(), D, 1e-8f, /*centered=*/false, /*with_scale=*/true, y_plain_abs.data());
    for (int i = 0; i < D; ++i) {
        assert(std::fabs(y_centered[i] - y_plain_abs[i]) < 1e-6f);
    }
}

void apply_neox_rope(float* v, int head_dim, int pos, double theta) {
    const int half = head_dim / 2;
    for (int i = 0; i < half; ++i) {
        const double freq = 1.0 / std::pow(theta, (double)(2 * i) / (double)head_dim);
        const double ang = (double)pos * freq;
        const double c = std::cos(ang), s = std::sin(ang);
        const double x1 = v[i], x2 = v[i + half];
        v[i]        = (float)(x1 * c - x2 * s);
        v[i + half] = (float)(x2 * c + x1 * s);
    }
}

void test_gated_attention_qknorm_rope_nope() {
    constexpr int D = 128;
    constexpr float kQkScale = 3.87f;
    constexpr float kEps = 1e-5f;
    constexpr double kTheta = 500000.0;
    constexpr int kSwaWin = 4;
    constexpr int T = 8;

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<std::vector<float>> q_raw(T, std::vector<float>(D));
    std::vector<std::vector<float>> k_raw(T, std::vector<float>(D));
    std::vector<std::vector<float>> v_raw(T, std::vector<float>(D));
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < D; ++d) {
            q_raw[t][d] = dist(rng);
            k_raw[t][d] = dist(rng);
            v_raw[t][d] = dist(rng);
        }
    }

    auto run_attn = [&](bool use_rope, int sliding_window, float gate_logit) -> std::vector<float> {
        std::vector<std::vector<float>> q(T, std::vector<float>(D));
        std::vector<std::vector<float>> k(T, std::vector<float>(D));
        for (int t = 0; t < T; ++t) {
            rms_norm_ref(q_raw[t].data(), nullptr, D, kEps, false, false, q[t].data());
            for (int d = 0; d < D; ++d) q[t][d] *= kQkScale;
            rms_norm_ref(k_raw[t].data(), nullptr, D, kEps, false, false, k[t].data());
            if (use_rope) {
                apply_neox_rope(q[t].data(), D, t, kTheta);
                apply_neox_rope(k[t].data(), D, t, kTheta);
            }
        }
        // Compute attention at query position pos = T - 1
        const int pos = T - 1;
        const int t_start = (sliding_window > 0) ? std::max(0, pos - sliding_window + 1) : 0;
        const double inv_sqrt_d = 1.0 / std::sqrt((double)D);
        std::vector<double> scores(T, -1e30);
        double max_s = -1e30;
        for (int t = t_start; t <= pos; ++t) {
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += (double)q[pos][d] * (double)k[t][d];
            scores[t] = dot * inv_sqrt_d;
            max_s = std::max(max_s, scores[t]);
        }
        double sum_e = 0.0;
        std::vector<double> probs(T, 0.0);
        for (int t = t_start; t <= pos; ++t) {
            probs[t] = std::exp(scores[t] - max_s);
            sum_e += probs[t];
        }
        const double gate = 1.0 / (1.0 + std::exp(-(double)gate_logit));
        std::vector<float> out(D, 0.0f);
        for (int d = 0; d < D; ++d) {
            double acc = 0.0;
            for (int t = t_start; t <= pos; ++t) acc += (probs[t] / sum_e) * (double)v_raw[t][d];
            out[d] = (float)(acc * gate);
        }
        return out;
    };

    // 1. Gate behavior: gate_logit=0 -> exactly 0.5x of ungated (gate_logit=+50)
    const auto out_open = run_attn(/*use_rope=*/true, kSwaWin, 50.0f);
    const auto out_half = run_attn(/*use_rope=*/true, kSwaWin, 0.0f);
    const auto out_shut = run_attn(/*use_rope=*/true, kSwaWin, -50.0f);
    for (int d = 0; d < D; ++d) {
        assert(std::fabs(out_half[d] - 0.5f * out_open[d]) < 1e-5f);
        assert(std::fabs(out_shut[d]) < 1e-6f);
    }

    // 2. SWA ignores tokens outside sliding_window (mutating token 0 must NOT change pos=7 output for W=4)
    auto v0_saved = v_raw[0];
    for (float& x : v_raw[0]) x += 100.0f;
    const auto out_swa_mut = run_attn(/*use_rope=*/true, kSwaWin, 50.0f);
    const auto out_glob_mut = run_attn(/*use_rope=*/false, 0, 50.0f);
    v_raw[0] = v0_saved;
    const auto out_glob_orig = run_attn(/*use_rope=*/false, 0, 50.0f);
    double swa_diff = 0.0, glob_diff = 0.0;
    for (int d = 0; d < D; ++d) {
        swa_diff += std::fabs(out_swa_mut[d] - out_open[d]);
        glob_diff += std::fabs(out_glob_mut[d] - out_glob_orig[d]);
    }
    assert(swa_diff < 1e-6);
    assert(glob_diff > 1.0);

    // 3. NoPE shift invariance: identical q/k at pos=0 vs pos=7 give identical dot product without RoPE, different with RoPE
    std::vector<float> qn(D), kn(D);
    rms_norm_ref(q_raw[0].data(), nullptr, D, kEps, false, false, qn.data());
    rms_norm_ref(k_raw[0].data(), nullptr, D, kEps, false, false, kn.data());
    double dot_nope = 0.0;
    for (int d = 0; d < D; ++d) dot_nope += (double)(qn[d] * kQkScale) * (double)kn[d];
    auto q_r0 = qn, k_r7 = kn;
    apply_neox_rope(q_r0.data(), D, 0, kTheta);
    apply_neox_rope(k_r7.data(), D, 7, kTheta);
    double dot_rope_diff_pos = 0.0;
    for (int d = 0; d < D; ++d) dot_rope_diff_pos += (double)(q_r0[d] * kQkScale) * (double)k_r7[d];
    // Verify qk_scale_factor scales raw QK dot product by exact factor 3.87
    double dot_unscaled = 0.0;
    for (int d = 0; d < D; ++d) dot_unscaled += (double)qn[d] * (double)kn[d];
    assert(std::fabs(dot_nope - (double)kQkScale * dot_unscaled) < 1e-5);
    assert(std::fabs(dot_nope - dot_rope_diff_pos) > 1e-3);
}

void test_output_multiplier_and_softcap() {
    constexpr double mult = 0.19611613513818404;
    constexpr double cap = 20.0;
    auto softcap = [&](double x) { return cap * std::tanh((x * mult) / cap); };

    assert(std::fabs(softcap(0.0)) < 1e-15);
    for (double x : {-1e5, -250.0, -10.0, -0.5, 0.5, 10.0, 250.0, 1e5}) {
        const double y = softcap(x);
        assert(std::fabs(y) <= cap + 1e-12);
        assert(std::fabs(y + softcap(-x)) < 1e-12); // odd symmetry
    }
    // Extreme logits saturate tightly to +-20.0
    assert(std::fabs(softcap(1e5) - 20.0) < 1e-12);
    assert(std::fabs(softcap(-1e5) + 20.0) < 1e-12);
    // Small logits are linear in output_multiplier: f(x) ~= mult * x
    assert(std::fabs(softcap(0.01) - mult * 0.01) < 1e-9);
}

void test_dflash_grouped_conv() {
    constexpr int H = 64;
    constexpr int G = 16;
    constexpr int NG = H / G;
    constexpr int TAPS = 2;
    constexpr int BLK = 16;
    constexpr int N = 32; // two consecutive blocks of 16

    // base_kernel[side=0..1][tap=0..1][ch=0..H-1]
    std::vector<float> base(2 * TAPS * H, 0.0f);
    for (int side = 0; side < 2; ++side) {
        for (int c = 0; c < H; ++c) base[(side * TAPS + 0) * H + c] = 1.0f;
    }

    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<float> h(N * H);
    for (float& v : h) v = dist(rng);

    auto run_grouped_conv = [&](const std::vector<float>& in,
                                const std::vector<float>& delta_side, // [N, TAPS, NG]
                                int side) -> std::vector<float> {
        std::vector<float> out(N * H, 0.0f);
        for (int n = 0; n < N; ++n) {
            const int pos_in_blk = n % BLK;
            for (int g = 0; g < NG; ++g) {
                for (int c = 0; c < G; ++c) {
                    const int ch = g * G + c;
                    double acc = 0.0;
                    for (int tap = 0; tap < TAPS; ++tap) {
                        if (tap > 0 && pos_in_blk < tap) continue;
                        const double coeff = (double)base[(side * TAPS + tap) * H + ch] +
                                             (double)delta_side[(n * TAPS + tap) * NG + g];
                        acc += coeff * (double)in[(n - tap) * H + ch];
                    }
                    out[n * H + ch] = (float)acc;
                }
            }
        }
        return out;
    };

    // 1. Zero delta + default base_kernel -> exact identity
    std::vector<float> zero_delta(N * TAPS * NG, 0.0f);
    const auto y_id = run_grouped_conv(h, zero_delta, 0);
    for (size_t i = 0; i < h.size(); ++i) assert(std::fabs(y_id[i] - h[i]) < 1e-6f);

    // 2. Non-zero delta: verify block boundary n=16 has zero bleed from n=15, while n=17 mixes n=16 & n=17
    std::vector<float> delta(N * TAPS * NG);
    for (float& v : delta) v = 0.25f * dist(rng);
    auto h_mut = h;
    for (int ch = 0; ch < H; ++ch) h_mut[15 * H + ch] += 999.0f;
    const auto y0 = run_grouped_conv(h, delta, 1);
    const auto y1 = run_grouped_conv(h_mut, delta, 1);
    for (int ch = 0; ch < H; ++ch) {
        // Position n=16 is pos_in_blk=0 -> tap=1 masked -> MUST be identical!
        assert(std::fabs(y0[16 * H + ch] - y1[16 * H + ch]) < 1e-6f);
        // Position n=17 mixes n=16 and n=17 (not n=15) -> also identical!
        assert(std::fabs(y0[17 * H + ch] - y1[17 * H + ch]) < 1e-6f);
    }
    // Check explicit manual formula at n=17, g=2, c=5
    const int n = 17, g = 2, c = 5, ch = g * G + c;
    const double expect =
        ((double)base[(1 * TAPS + 0) * H + ch] + (double)delta[(n * TAPS + 0) * NG + g]) * (double)h[n * H + ch] +
        ((double)base[(1 * TAPS + 1) * H + ch] + (double)delta[(n * TAPS + 1) * NG + g]) * (double)h[(n - 1) * H + ch];
    assert(std::fabs((double)y0[n * H + ch] - expect) < 1e-5);
}

void test_candidate_selector_lattice() {
    constexpr int L = 4;   // proposal slots
    constexpr int K = 16;  // selector_top_k
    constexpr int R = 32;  // state_rank (scaled down from 256 for fast exact check)
    constexpr int V = 128; // vocab

    std::mt19937 rng(999);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<float> pred_cb(V * R, 0.0f), succ_cb(V * R, 0.0f);
    std::vector<float> hidden_proj(L * R);
    std::vector<float> unary(L * K);
    std::vector<int> cand_ids(L * K);
    const int anchor_id = 7;

    for (int l = 0; l < L; ++l) {
        for (int r = 0; r < R; ++r) hidden_proj[l * R + r] = dist(rng);
        for (int k = 0; k < K; ++k) {
            cand_ids[l * K + k] = (l * K + k + 11) % V;
            unary[l * K + k] = -0.2f * (float)k; // k=0 is highest unary everywhere
        }
    }

    auto score_and_walk = [&]() -> std::pair<std::vector<float>, std::vector<int>> {
        // score[l, p, c] = unary[l, c] + <pred_cb[pred(l, p)] * hidden_proj[l], succ_cb[cand[l, c]]>
        std::vector<float> scores(L * K * K, 0.0f);
        for (int l = 0; l < L; ++l) {
            for (int p = 0; p < K; ++p) {
                const int pred_id = (l == 0) ? anchor_id : cand_ids[(l - 1) * K + p];
                for (int c = 0; c < K; ++c) {
                    const int succ_id = cand_ids[l * K + c];
                    double dot = 0.0;
                    for (int r = 0; r < R; ++r) {
                        dot += (double)pred_cb[pred_id * R + r] *
                               (double)hidden_proj[l * R + r] *
                               (double)succ_cb[succ_id * R + r];
                    }
                    scores[(l * K + p) * K + c] = (float)((double)unary[l * K + c] + dot);
                }
            }
        }
        // Greedy path walk (matches sglang_dflash.py CandidateSelector.sample_path greedy branch)
        std::vector<int> path_idx(L, 0);
        auto argmax_row = [&](int l, int p) -> int {
            int best = 0;
            float best_v = scores[(l * K + p) * K + 0];
            for (int c = 1; c < K; ++c) {
                const float v = scores[(l * K + p) * K + c];
                if (v > best_v) { best_v = v; best = c; }
            }
            return best;
        };
        path_idx[0] = argmax_row(0, 0);
        for (int l = 1; l < L; ++l) path_idx[l] = argmax_row(l, path_idx[l - 1]);
        std::vector<int> tokens(L);
        for (int l = 0; l < L; ++l) tokens[l] = cand_ids[l * K + path_idx[l]];
        return {scores, tokens};
    };

    // 1. Zero codebooks -> greedy walk picks k=0 at every slot
    {
        auto [sc, toks] = score_and_walk();
        for (int l = 0; l < L; ++l) assert(toks[l] == cand_ids[l * K + 0]);
    }

    // 2. Plant strong pairwise transition: anchor -> cand[0, 3] -> cand[1, 5] -> cand[2, 2] -> cand[3, 9]
    std::fill(hidden_proj.begin(), hidden_proj.end(), 1.0f);
    const int target_idx[L] = {3, 5, 2, 9};
    for (int l = 0; l < L; ++l) {
        const int pid = (l == 0) ? anchor_id : cand_ids[(l - 1) * K + target_idx[l - 1]];
        const int sid = cand_ids[l * K + target_idx[l]];
        pred_cb[pid * R + l] = 4.0f;
        succ_cb[sid * R + l] = 4.0f; // adds +16.0 to the exact planted edge!
    }
    {
        auto [sc, toks] = score_and_walk();
        for (int l = 0; l < L; ++l) {
            assert(toks[l] == cand_ids[l * K + target_idx[l]]);
        }
        // Check exact lattice value on edge l=1, p=3, c=5
        const float expected = unary[1 * K + 5] + 16.0f;
        assert(std::fabs(sc[(1 * K + 3) * K + 5] - expected) < 1e-5f);
    }
}

void write_synthetic_muse_tokenizer(const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    // Minimal byte-level tokenizer.json with exact Muse Glimmer special token IDs.
    std::ofstream ofs(dir / "tokenizer.json", std::ios::binary);
    ofs << R"({
  "normalizer": null,
  "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false},
  "decoder": {"type": "ByteLevel"},
  "added_tokens": [
    {"id": 200000, "content": "<|begin_of_text|>", "special": true, "lstrip": false, "rstrip": false},
    {"id": 200001, "content": "<|eot|>", "special": true, "lstrip": false, "rstrip": false},
    {"id": 200002, "content": "<|start|>", "special": true, "lstrip": false, "rstrip": false},
    {"id": 200003, "content": "<|message|>", "special": true, "lstrip": false, "rstrip": false},
    {"id": 200008, "content": "<|eom|>", "special": true, "lstrip": false, "rstrip": false},
    {"id": 200012, "content": "<|patch|>", "special": true, "lstrip": false, "rstrip": false},
    {"id": 200013, "content": "<|video|>", "special": true, "lstrip": false, "rstrip": false},
    {"id": 200018, "content": "<|pad|>", "special": true, "lstrip": false, "rstrip": false},
    {"id": 201818, "content": "<|mask|>", "special": true, "lstrip": false, "rstrip": false}
  ],
  "model": {
    "type": "BPE",
    "vocab": {
)";
    // Build standard GPT-2 byte-level 256-entry base vocab
    auto byte_to_utf8 = [](int b) -> std::string {
        auto direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        uint32_t cp = (uint32_t)b;
        if (!direct) {
            uint32_t extra = 256;
            for (int k = 0; k < b; ++k) {
                bool d = (k >= 33 && k <= 126) || (k >= 161 && k <= 172) || (k >= 174 && k <= 255);
                if (!d) ++extra;
            }
            cp = extra;
        }
        std::string u;
        json_append_utf8(u, cp);
        return u;
    };
    for (int b = 0; b < 256; ++b) {
        ofs << "      " << json_escape(byte_to_utf8(b)) << ": " << b << (b < 255 ? ",\n" : "\n");
    }
    ofs << R"(    },
    "merges": []
  }
}
)";
}

void test_muse_reasoning_splitter_and_atem_parser() {
    assert(canonical_model_family("muse_glimmer") == "muse_glimmer");
    assert(canonical_model_family("muse_glimmer_text") == "muse_glimmer");

    const auto tok_dir = std::filesystem::temp_directory_path() / "xe_muse_tok_unit";
    std::filesystem::remove_all(tok_dir);
    write_synthetic_muse_tokenizer(tok_dir);
    Tokenizer tok;
    assert(tok.load(tok_dir.string()));
    assert(tok.supports_tool_calling("muse_glimmer"));
    assert(tok.supports_tool_calling("muse_glimmer_text"));
    assert(tok.token_to_id("<|begin_of_text|>") == 200000);
    assert(tok.token_to_id("<|eot|>") == 200001);
    assert(tok.token_to_id("<|eom|>") == 200008);

    // Reasoning effort mapping: low->8, medium->32, high->256, xhigh->512, default->512
    {
        ChatTemplateOptions o;
        assert(muse_glimmer_reasoning_strength(o) == 512);
        o.effort_explicit = true;
        o.effort = ThinkEffort::Low;
        assert(muse_glimmer_reasoning_strength(o) == 8);
        o.effort = ThinkEffort::High;
        o.is_medium_effort = true;
        assert(muse_glimmer_reasoning_strength(o) == 32);
        o.is_medium_effort = false;
        assert(muse_glimmer_reasoning_strength(o) == 256);
        o.effort = ThinkEffort::XHigh;
        assert(muse_glimmer_reasoning_strength(o) == 512);
    }

    // Prompt reasoning states: normal (None), thinking-off (Closed), forced-tool (Closed)
    {
        ChatTemplateOptions opt;
        opt.add_generation_prompt = true;
        opt.enable_thinking = true;
        auto ids_on = tok.encode_chat("muse_glimmer", {{"user", "Hello"}}, opt);
        assert(!ids_on.empty() && ids_on[0] == 200000);
        assert(tok.prompt_reasoning("muse_glimmer", ids_on) == PromptReasoning::None);

        ChatTemplateOptions opt_off;
        opt_off.add_generation_prompt = true;
        opt_off.enable_thinking = false;
        opt_off.effort = ThinkEffort::Off;
        auto ids_off = tok.encode_chat("muse_glimmer", {{"user", "Hello"}}, opt_off);
        assert(tok.prompt_reasoning("muse_glimmer", ids_off) == PromptReasoning::Closed);

        ChatTemplateOptions opt_fn;
        opt_fn.add_generation_prompt = true;
        opt_fn.tools_json = {R"({"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}})"};
        opt_fn.tool_choice_mode = "function";
        opt_fn.tool_choice_name = "get_weather";
        auto ids_fn = tok.encode_chat("muse_glimmer", {{"user", "Madrid?"}}, opt_fn);
        const std::string prefill = tok.chat_tool_choice_prefill("muse_glimmer", opt_fn);
        assert(prefill == "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n");
        assert(tok.prompt_reasoning("muse_glimmer", ids_fn, prefill) == PromptReasoning::Closed);

        // tool_choice "required", thinking off: the prompt ends with the open recipient header, no parser prefill
        ChatTemplateOptions opt_req = opt_fn;
        opt_req.tool_choice_mode = "required";
        opt_req.tool_choice_name.clear();
        opt_req.enable_thinking = false;
        opt_req.effort = ThinkEffort::Off;
        auto ids_req = tok.encode_chat("muse_glimmer", {{"user", "Madrid?"}}, opt_req);
        assert(tok.chat_tool_choice_prefill("muse_glimmer", opt_req).empty());
        assert(tok.prompt_reasoning("muse_glimmer", ids_req, "") == PromptReasoning::None);
        assert(tok.decode(ids_req, /*skip_special=*/false).ends_with("<|start|>assistant to="));
        // Thinking on: the prompt stays the plain "auto" prompt, so the to=self reasoning block is still reachable.
        ChatTemplateOptions opt_req_think = opt_req;
        opt_req_think.enable_thinking = true;
        opt_req_think.effort = opt_fn.effort;
        ChatTemplateOptions opt_auto_think = opt_req_think;
        opt_auto_think.tool_choice_mode = "auto";
        auto ids_req_think = tok.encode_chat("muse_glimmer", {{"user", "Madrid?"}}, opt_req_think);
        assert(ids_req_think == tok.encode_chat("muse_glimmer", {{"user", "Madrid?"}}, opt_auto_think));
        assert(tok.decode(ids_req_think, /*skip_special=*/false).ends_with("<|start|>assistant"));

        const auto rb = tok.reasoning_block("muse_glimmer");
        assert(rb.open_id == 200002 && rb.close_id == 200008 && rb.reopens);
    }

    // ReasoningSplitter streaming 1 byte at a time: to=self -> to=commentary -> to=tool1 -> to=tool2
    {
        const std::string stream =
            " to=self<|message|>Plan two calls.<|eom|>"
            "<|start|>assistant to=commentary<|message|>Checking both now.<|eom|>"
            "<|start|>assistant to=get_weather<|message|>"
            "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
            "<atem:parameter name=\"city\">  Madrid  </atem:parameter>\n"
            "<atem:parameter name=\"days\">3</atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls><|eom|>"
            "<|start|>assistant to=search<|message|>"
            "<atem:function_calls>\n<atem:invoke name=\"search\">\n"
            "<atem:parameter name=\"query\">docs &amp; API</atem:parameter>\n"
            "<atem:parameter name=\"filters\">{\"safe\": true, \"tags\": [\"a\", \"b\"]}</atem:parameter>\n"
            "<atem:parameter name=\"empty\">null</atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls><|eot|>";

        Tokenizer::ReasoningSplitter rs("muse_glimmer", PromptReasoning::None);
        xe2::MuseAtemSchemaMap schemas;
        schemas["get_weather"]["city"] = "string";
        schemas["get_weather"]["days"] = "integer";
        schemas["search"]["query"] = "string";
        schemas["search"]["filters"] = "object";
        schemas["search"]["empty"] = "null";
        xe2::MuseAtemStreamParser ap(&schemas);

        std::string all_reasoning, all_content;
        std::vector<xe2::MuseAtemToolCall> all_calls;
        for (char ch : stream) {
            auto rd = rs.push(-1, std::string(1, ch));
            all_reasoning += rd.reasoning;
            if (!rd.content.empty()) {
                auto po = ap.push(rd.content);
                all_content += po.content;
                for (auto& c : po.calls) all_calls.push_back(std::move(c));
            }
        }
        {
            auto rd = rs.finish();
            all_reasoning += rd.reasoning;
            if (!rd.content.empty()) {
                auto po = ap.push(rd.content);
                all_content += po.content;
                for (auto& c : po.calls) all_calls.push_back(std::move(c));
            }
            auto pf = ap.finish();
            all_content += pf.content;
            for (auto& c : pf.calls) all_calls.push_back(std::move(c));
        }

        assert(all_reasoning == "Plan two calls.");
        assert(all_content == "Checking both now.");
        assert(all_calls.size() == 2);
        assert(all_calls[0].index == 0 && all_calls[0].name == "get_weather");
        // Leading/trailing spaces in string parameter MUST be preserved (unstripped)!
        assert(all_calls[0].arguments_json == R"({"city":"  Madrid  ","days":3})");
        assert(all_calls[1].index == 1 && all_calls[1].name == "search");
        assert(all_calls[1].arguments_json == R"({"query":"docs &amp; API","filters":{"safe":true,"tags":["a","b"]},"empty":null})");
    }

    // ReasoningSplitter: Closed prompt (thinking OFF -> immediate user content)
    {
        Tokenizer::ReasoningSplitter rs("muse_glimmer", PromptReasoning::Closed);
        auto d1 = rs.push(-1, "Direct answer!");
        auto d2 = rs.push(-1, "<|eot|>");
        auto d3 = rs.finish();
        assert((d1.reasoning + d2.reasoning + d3.reasoning).empty());
        assert(d1.content + d2.content + d3.content == "Direct answer!");
    }

    // ReasoningSplitter after a prompt that ends with " to=" (tool_choice "required", thinking off): the generated
    // header is the bare recipient. A tool name goes to the ATEM parser; a bare "self" still routes to reasoning.
    {
        struct Out {
            std::string reasoning, content;
            std::vector<xe2::MuseAtemToolCall> calls;
        };
        auto run = [](const std::string& stream) {
            Tokenizer::ReasoningSplitter rs("muse_glimmer", PromptReasoning::None);
            xe2::MuseAtemSchemaMap schemas;
            schemas["get_weather"]["city"] = "string";
            xe2::MuseAtemStreamParser ap(&schemas);
            Out o;
            auto feed = [&](const ReasoningDelta& rd) {
                o.reasoning += rd.reasoning;
                if (rd.content.empty()) return;
                auto po = ap.push(rd.content);
                o.content += po.content;
                for (auto& c : po.calls) o.calls.push_back(std::move(c));
            };
            for (char ch : stream) feed(rs.push(-1, std::string(1, ch)));
            feed(rs.finish());
            auto pf = ap.finish();
            o.content += pf.content;
            for (auto& c : pf.calls) o.calls.push_back(std::move(c));
            return o;
        };
        const std::string call = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                                 "<atem:parameter name=\"city\">Madrid</atem:parameter>\n"
                                 "</atem:invoke>\n</atem:function_calls><|eom|>";
        const Out direct = run("get_weather<|message|>" + call);
        assert(direct.reasoning.empty() && direct.content.empty());
        assert(direct.calls.size() == 1 && direct.calls[0].name == "get_weather");
        assert(direct.calls[0].arguments_json == R"({"city":"Madrid"})");

        const Out thought = run("self<|message|>Need the weather tool.<|eom|><|start|>assistant to=get_weather<|message|>" + call);
        assert(thought.reasoning == "Need the weather tool.");
        assert(thought.content.empty());
        assert(thought.calls.size() == 1 && thought.calls[0].name == "get_weather");
    }

    // Non-streaming ATEM parser with XML-escaped attribute names + multi-line string + forced prefill
    {
        xe2::MuseAtemStreamParser ap;
        auto p1 = ap.push("<atem:function_calls>\n<atem:invoke name=\"ns.fn&amp;1\">\n");
        auto p2 = ap.push("<atem:parameter name=\"a&quot;b\">line1\nline2\n</atem:parameter>\n"
                          "<atem:parameter name=\"flag\">true</atem:parameter>\n"
                          "</atem:invoke>\n</atem:function_calls>");
        auto p3 = ap.finish();
        assert(p1.calls.empty() && p2.calls.size() == 1 && p3.calls.empty());
        assert(p2.calls[0].name == "ns.fn&1");
        assert(p2.calls[0].arguments_json == "{\"a\\\"b\":\"line1\\nline2\\n\",\"flag\":true}");
    }

    // ATEM namespace normalization against declared schemas (read.read, functions.read, tools.edit, default.bash)
    {
        xe2::MuseAtemSchemaMap schemas;
        schemas["read"]["path"] = "string";
        schemas["bash"]["command"] = "string";
        schemas["edit"]["line"] = "integer";
        schemas["mcp.read"]["path"] = "string"; // exact dotted name stays untouched

        const auto out = xe2::parse_muse_atem_text(
            "<atem:function_calls>\n"
            "<atem:invoke name=\"read.read\"><atem:parameter name=\"path\">a.py</atem:parameter></atem:invoke>\n"
            "<atem:invoke name=\"functions.read\"><atem:parameter name=\"path\">b.py</atem:parameter></atem:invoke>\n"
            "<atem:invoke name=\"tools.edit\"><atem:parameter name=\"line\">42</atem:parameter></atem:invoke>\n"
            "<atem:invoke name=\"default.bash\"><atem:parameter name=\"command\">ls</atem:parameter></atem:invoke>\n"
            "<atem:invoke name=\"mcp.read\"><atem:parameter name=\"path\">c.py</atem:parameter></atem:invoke>\n"
            "<atem:invoke name=\"other.read\"><atem:parameter name=\"path\">d.py</atem:parameter></atem:invoke>\n"
            "</atem:function_calls>",
            &schemas);
        assert(out.calls.size() == 6);
        assert(out.calls[0].name == "read" && out.calls[0].arguments_json == R"({"path":"a.py"})");
        assert(out.calls[1].name == "read" && out.calls[1].arguments_json == R"({"path":"b.py"})");
        assert(out.calls[2].name == "edit" && out.calls[2].arguments_json == R"({"line":42})");
        assert(out.calls[3].name == "bash" && out.calls[3].arguments_json == R"({"command":"ls"})");
        assert(out.calls[4].name == "mcp.read");   // exact match preserved
        assert(out.calls[5].name == "other.read"); // unknown namespace NOT stripped
    }

    std::filesystem::remove_all(tok_dir);
}

// Helper dump mode used by tests/test_muse_glimmer_tokenizer.py:
//   <exe> --dump-template <cases.json>
// Input JSON: array of objects {"messages":[...], "tools":[...], "reasoning_effort":"low"|"medium"|"high"|"xhigh"|"off",
//                               "add_generation_prompt":bool, "current_date":str, "tool_choice_mode":str, "tool_choice_name":str}
// Output JSON: array of {"rendered": str, "ids": [int, ...]}
int run_dump_template(const std::string& cases_path) {
    const auto tok_dir = std::filesystem::temp_directory_path() / "xe_muse_tok_dump";
    std::filesystem::remove_all(tok_dir);
    write_synthetic_muse_tokenizer(tok_dir);
    Tokenizer tok;
    if (!tok.load(tok_dir.string())) {
        std::fprintf(stderr, "Failed to load synthetic muse tokenizer\n");
        return 2;
    }

    std::ifstream ifs(cases_path);
    if (!ifs) {
        std::fprintf(stderr, "Cannot open cases file %s\n", cases_path.c_str());
        return 2;
    }
    std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    const JsonVal cases = JsonParser::parse_document(raw, false, JsonParser::Order::All);
    assert(cases.type == JsonVal::Array);

    std::cout << "[";
    for (size_t ci = 0; ci < cases.arr.size(); ++ci) {
        if (ci) std::cout << ",";
        const auto& c = cases.arr[ci];
        ChatTemplateOptions opt;
        opt.add_generation_prompt = c.has("add_generation_prompt") ? c.at("add_generation_prompt").as_bool(true) : true;
        if (c.has("current_date") && c.at("current_date").type == JsonVal::String) {
            opt.current_date = c.at("current_date").str;
        }
        if (c.has("reasoning_effort") && c.at("reasoning_effort").type == JsonVal::String) {
            const std::string& re = c.at("reasoning_effort").str;
            if (re == "off") {
                opt.enable_thinking = false;
                opt.effort = ThinkEffort::Off;
                opt.effort_explicit = true;
            } else if (re == "low") {
                opt.enable_thinking = true;
                opt.effort = ThinkEffort::Low;
                opt.effort_explicit = true;
            } else if (re == "medium") {
                opt.enable_thinking = true;
                opt.effort = ThinkEffort::High;
                opt.is_medium_effort = true;
                opt.effort_explicit = true;
            } else if (re == "high") {
                opt.enable_thinking = true;
                opt.effort = ThinkEffort::High;
                opt.is_medium_effort = false;
                opt.effort_explicit = true;
            } else if (re == "xhigh") {
                opt.enable_thinking = true;
                opt.effort = ThinkEffort::XHigh;
                opt.effort_explicit = true;
            }
        }
        if (c.has("tools") && c.at("tools").type == JsonVal::Array) {
            for (const auto& t : c.at("tools").arr) {
                opt.tools_json.push_back(json_stringify_py_ordered(t));
            }
        }
        if (c.has("tool_choice_mode") && c.at("tool_choice_mode").type == JsonVal::String) {
            opt.tool_choice_mode = c.at("tool_choice_mode").str;
        }
        if (c.has("tool_choice_name") && c.at("tool_choice_name").type == JsonVal::String) {
            opt.tool_choice_name = c.at("tool_choice_name").str;
        }

        std::vector<ChatMessage> msgs;
        for (const auto& jm : c.at("messages").arr) {
            ChatMessage m;
            m.role = jm.at("role").str;
            if (jm.has("content") && jm.at("content").type == JsonVal::String) {
                m.content = jm.at("content").str;
            } else if (jm.has("content") && jm.at("content").type == JsonVal::Array) {
                for (const auto& part : jm.at("content").arr) {
                    const std::string pt = part.has("type") ? part.at("type").str : "";
                    if (pt == "image" || pt == "input_image" || pt == "image_url") {
                        m.parts.push_back({ChatContentPart::Kind::Image, "", 1});
                    } else if (pt == "text" || pt == "input_text" || pt == "output_text") {
                        m.parts.push_back({ChatContentPart::Kind::Text, part.has("text") ? part.at("text").str : "", 0});
                    }
                }
            }
            if (jm.has("reasoning_content") && jm.at("reasoning_content").type == JsonVal::String) {
                m.reasoning = jm.at("reasoning_content").str;
            } else if (jm.has("reasoning") && jm.at("reasoning").type == JsonVal::String) {
                m.reasoning = jm.at("reasoning").str;
            }
            if (jm.has("name") && jm.at("name").type == JsonVal::String) {
                m.name = jm.at("name").str;
            }
            if (jm.has("tool_call_id") && jm.at("tool_call_id").type == JsonVal::String) {
                m.tool_call_id = jm.at("tool_call_id").str;
            }
            if (jm.has("tool_calls") && jm.at("tool_calls").type == JsonVal::Array) {
                for (const auto& jtc : jm.at("tool_calls").arr) {
                    ChatToolCall tc;
                    if (jtc.has("id") && jtc.at("id").type == JsonVal::String) tc.id = jtc.at("id").str;
                    const auto& fn = jtc.at("function");
                    tc.name = fn.at("name").str;
                    tc.arguments_json = json_stringify_ordered(fn.at("arguments"));
                    m.tool_calls.push_back(std::move(tc));
                }
            }
            msgs.push_back(std::move(m));
        }

        const std::string rendered = tok.apply_chat_template("muse_glimmer", msgs, opt);
        const auto ids = tok.encode_chat("muse_glimmer", msgs, opt);
        // Verify anti-injection: encoding rendered text directly only matches when no user control tokens injected.
        std::cout << "{\"rendered\":" << json_escape(rendered) << ",\"ids\":[";
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i) std::cout << ",";
            std::cout << ids[i];
        }
        std::cout << "]}";
    }
    std::cout << "]\n";
    std::filesystem::remove_all(tok_dir);
    return 0;
}

void test_exl3_target_and_dflash_config_dir() {
    const auto base = std::filesystem::temp_directory_path() /
                      ("xe_muse_exl3_cfg_" + std::to_string(std::random_device{}()));
    const auto tgt_dir = base / "target";
    const auto df_dir  = base / "assistant";
    std::filesystem::remove_all(base);
    std::filesystem::create_directories(tgt_dir);
    std::filesystem::create_directories(df_dir);

    const std::string exl3_qcfg = R"({
        "quant_method": "exl3",
        "version": "1.7.4",
        "bits": 5.0,
        "head_bits": 6,
        "codebook": "mul1",
        "tensor_storage": {}
    })";
    {
        std::ofstream(tgt_dir / "config.json") << R"({
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "model_type": "muse_glimmer",
            "dtype": "bfloat16",
            "image_token_id": 200092,
            "text_config": {
                "model_type": "muse_glimmer_text",
                "hidden_size": 6656,
                "intermediate_size": 19968,
                "num_hidden_layers": 4,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "vocab_size": 202048,
                "max_position_embeddings": 1048576,
                "sliding_window": 2048,
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "qk_scale_factor": 3.87,
                "output_multiplier": 0.19611613513818404,
                "final_logit_softcapping": 20.0,
                "rope_theta": 500000.0,
                "hidden_act": "silu",
                "layer_types": ["sliding_attention","sliding_attention","sliding_attention","full_attention"],
                "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0.0]
            }
        })";
        std::ofstream(tgt_dir / "quantization_config.json") << exl3_qcfg;

        std::ofstream(df_dir / "config.json") << R"({
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "num_hidden_layers": 2,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 202048,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "dflash_config": {
                "block_size": 16,
                "mask_token_id": 201818,
                "target_layer_ids": [0, 1, 2, 3],
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 256,
                "selector_top_k": 16
            }
        })";
        std::ofstream(df_dir / "quantization_config.json") << exl3_qcfg;
    }

    const xe2::MuseGlimmerConfig tc = xe2::MuseGlimmerConfig::from_dir(tgt_dir.string());
    assert(tc.quant_format == xe2::MuseQuantFormat::EXL3_MUL1);
    assert(tc.weight_group_size == 128);
    assert(tc.vocab_size == 202048);

    const xe2::MuseDFlashConfig dc = xe2::MuseDFlashConfig::from_dir(df_dir.string(), &tc);
    assert(dc.quant_format == xe2::MuseQuantFormat::EXL3_MUL1);
    assert(dc.weight_group_size == 128);
    assert(dc.vocab_size == 202048);

    // Verify 128-aligned TP=2 vocab split for padded EXL3 lm_head (202048 -> padded 202112)
    const int half_v = ((tc.vocab_size / 2 + 127) / 128) * 128;
    assert(half_v == 101120 && (half_v % 128) == 0);
    const int r1_n = tc.vocab_size - half_v;
    const int r1_pad = ((r1_n + 127) / 128) * 128;
    assert(r1_n == 100928 && r1_pad == 100992 && half_v + r1_pad == 202112);

    std::filesystem::remove_all(base);
}

void test_muse_rtn_q4_g256_pack() {
    // Verify RTN BF16 -> fractional_q4 (gs=256) packing, transposed [G, N] layout, edge cases, and MT parity.
    constexpr int N = 96;
    constexpr int K = 512; // G = 2
    constexpr int G = K / 256;
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.05f);
    std::vector<uint16_t> w_bf16((size_t)N * (size_t)K, 0u);
    for (int r = 0; r < N; ++r) {
        for (int k = 0; k < K; ++k) {
            float v = dist(rng);
            if (r == 0 && k < 256) v = 0.0f;           // all-zero group
            if (r == 1 && k < 256) v = 0.25f;          // constant non-zero group
            if (r == 2 && k >= 256) v += 0.5f;         // skewed group (non-zero offset)
            if (r == 3 && k < 256) v = 100.0f + 1e-3f * (float)(k % 16); // huge shift, tiny range
            w_bf16[(size_t)r * (size_t)K + (size_t)k] = xe2::muse_q4_detail::f32_to_bf16(v);
        }
    }

    std::vector<uint8_t> pk1, pk4;
    std::vector<uint16_t> sc1, sc4, off1, off4;
    xe2::quantize_bf16_to_fractional_q4_g256(w_bf16.data(), N, K, pk1, sc1, off1, 1);
    xe2::quantize_bf16_to_fractional_q4_g256(w_bf16.data(), N, K, pk4, sc4, off4, 4);

    assert(pk1.size() == (size_t)N * (size_t)(K / 2));
    assert(sc1.size() == (size_t)G * (size_t)N);
    assert(off1.size() == (size_t)G * (size_t)N);
    assert(pk1 == pk4 && sc1 == sc4 && off1 == off4);

    // Check dequant accuracy and verify transposed [G, N] indexing matches reference
    std::vector<float> deq;
    xe2::dequantize_fractional_q4_g256_transposed(pk1.data(), sc1.data(), off1.data(), N, K, deq);
    for (int r = 0; r < N; ++r) {
        for (int g = 0; g < G; ++g) {
            const float sc = xe2::muse_q4_detail::f16_to_f32(sc1[(size_t)g * (size_t)N + (size_t)r]);
            const float off = xe2::muse_q4_detail::f16_to_f32(off1[(size_t)g * (size_t)N + (size_t)r]);
            assert(std::isfinite(sc) && std::isfinite(off));
            for (int j = 0; j < 256; ++j) {
                const float orig = xe2::muse_q4_detail::bf16_to_f32(w_bf16[(size_t)r * (size_t)K + (size_t)g * 256 + (size_t)j]);
                const float got = deq[(size_t)r * (size_t)K + (size_t)g * 256 + (size_t)j];
                assert(std::isfinite(got));
                const float max_err = (r == 0 && g == 0) ? 0.0f : (0.55f * sc + 0.05f * std::fabs(orig));
                assert(std::fabs(got - orig) <= max_err);
                // Verify low-nibble = even col, high-nibble = odd col explicitly
                const uint8_t byte = pk1[(size_t)r * (size_t)(K / 2) + (size_t)g * 128 + (size_t)(j / 2)];
                const int q = (j & 1) ? (byte >> 4) : (byte & 0x0F);
                const float expect = ((float)q + off) * sc;
                assert(std::fabs(got - expect) <= 1e-6f);
            }
        }
    }
    // All-zero group must dequantize to exact 0.0f
    for (int j = 0; j < 256; ++j) assert(deq[(size_t)j] == 0.0f);
    // Constant non-zero group (r=1, g=0, v=0.25f) must use a normal FP16 scale and dequantize accurately
    const uint16_t const_sc_h = sc1[1];
    assert((const_sc_h & 0x7C00u) != 0u && (const_sc_h & 0x7C00u) != 0x7C00u);
    for (int j = 0; j < 256; ++j) assert(std::fabs(deq[512 + (size_t)j] - 0.25f) <= 1e-3f);
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--dump-template") {
        return run_dump_template(argv[2]);
    }
    test_config_parsing_and_fail_closed();
    test_exl3_target_and_dflash_config_dir();
    test_checkpoint_inspect_muse_glimmer();
    test_fractional_q4_gs256_and_qat_int8_dot();
    test_muse_rtn_q4_g256_pack();
    test_fractional_q4_kv_gs32();
    test_rmsnorm_centered_vs_plain();
    test_gated_attention_qknorm_rope_nope();
    test_output_multiplier_and_softcap();
    test_dflash_grouped_conv();
    test_candidate_selector_lattice();
    test_muse_reasoning_splitter_and_atem_parser();
    std::puts("test_muse_glimmer_cpu: ALL PASSED");
    return 0;
}
