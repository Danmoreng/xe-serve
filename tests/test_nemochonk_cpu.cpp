// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "nemochonk_config.hpp"
#include "nemochonk_cpu_cold.hpp"
#include "nemochonk_memory.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

inline uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
inline float bf2f(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline float bfr(float f) { return bf2f(f2bf(f)); }
inline float sigmoidf_ref(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float siluf_ref(float x) { return x * sigmoidf_ref(x); }
inline float softplus_ref(float x) { return x <= 20.0f ? std::log(1.0f + std::exp(x)) : x; }

// Exact OCP E2M1 table (4-bit signed float: bit3=sign, bits2..0=mag)
inline float e2m1_to_f(uint8_t c) {
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = kMag[c & 7u];
    return (c & 8u) ? -v : v;
}
inline float e8m0_to_f(uint8_t c) {
    if (c == 0u) return std::ldexp(1.0f, -127);
    uint32_t u = ((uint32_t)c) << 23;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline float pow2_ceil(float v) {
    if (v <= 0.0f) return 0.0f;
    uint32_t b;
    std::memcpy(&b, &v, 4);
    uint32_t bits = (b + 0x007FFFFFu) & 0x7F800000u;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
inline uint8_t f_to_e4m3(float x) {
    uint32_t ux;
    std::memcpy(&ux, &x, 4);
    uint32_t sign = (ux >> 24) & 0x80u;
    float a = std::fabs(x);
    if (a > 448.0f) a = 448.0f;
    if (a < std::ldexp(1.0f, -6)) {
        uint32_t m = (uint32_t)std::nearbyint(a * 512.0f);
        return (uint8_t)(sign | m);
    }
    uint32_t b;
    std::memcpy(&b, &a, 4);
    uint32_t r = (b + 0x7FFFFu + ((b >> 20) & 1u)) & 0xFFF00000u;
    uint32_t e = (r >> 23) - 120u;
    return (uint8_t)(sign | (e << 3) | ((r >> 20) & 7u));
}
inline float e4m3_to_f(uint8_t c) {
    uint32_t sign = c & 0x80u;
    uint32_t exp = (c >> 3) & 0x0Fu;
    uint32_t man = c & 0x07u;
    float val = (exp == 0) ? std::ldexp((float)man, -9) : std::ldexp(1.0f + (float)man / 8.0f, (int)exp - 7);
    return sign ? -val : val;
}

void test_config_nano_and_flash() {
    const std::string nano_json = R"({
      "dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288,
      "n_heads": 16, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 262144,
      "tied_embeddings": false, "max_position_embeddings": 1048576,
      "nope": "nope", "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
      "unemb_logits_in_fp32": true,
      "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
      "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64,
              "conv_kernel_size": 4, "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": null},
              "num_householder": 3},
      "residual": {"wide_residual": {"num_residuals": 3, "wide_embedding": false, "retention": {"init": 0.999, "max_forget": 0.1}}},
      "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0, "match_nope": true,
              "norm_eps": 1e-6, "fp8_indexer": true, "fp8_kv_cache": true},
      "moe": {"num_experts": 512, "num_experts_per_tok": 10, "num_shared_experts": 1,
              "expert_latent_dim": 768, "expert_latent_rms_norm": true, "shortcut_moe_pos1": true,
              "expert_hidden_dim": 4096, "routed_scale": 3.16, "renorm_strategy": "NORMALIZED_SIGMOID",
              "use_load_balancing_bias": true, "router_bias_space": "score", "experts_fake_quant": "mxfp4"},
      "mtp": {"n_layers": 1, "depth": 3, "is_moe": true, "shortcut_moe": true, "norm_strategy": "megatron",
              "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-6, "fp8_indexer": true, "fp8_kv_cache": false}},
      "converted": {"PackMxfp4RoutedExperts": true}
    })";
    auto nano = xe2::NemoChonkConfig::from_json_text(nano_json);
    assert(nano.num_blocks() == 40);
    assert(nano.num_gdp_layers == 32);
    assert(nano.num_dsa_layers == 8);
    assert(nano.num_moe_layers == 28);
    assert(nano.num_dense_ffn_layers == 4);
    assert(!nano.router_bias_on_logits);
    assert(!nano.gdp_has_decay_lower_bound);
    assert(nano.blocks[0].is_gdp && nano.blocks[0].ffn == xe2::NemoChonkFfnKind::Dense && nano.blocks[0].ffn_sublayer == 1);
    assert(nano.blocks[2].is_gdp && nano.blocks[2].ffn == xe2::NemoChonkFfnKind::None && nano.blocks[2].ffn_sublayer == -1);
    assert(!nano.blocks[3].is_gdp && nano.blocks[3].mixer_sublayer == 5 &&
           nano.blocks[3].ffn == xe2::NemoChonkFfnKind::ShortcutMoe && nano.blocks[3].ffn_sublayer == 5);

    // params.json + EXL3 uses native sublayer keys and has no MXFP4 conversion metadata.
    auto native = nano_json;
    native.replace(native.find("\"converted\""), native.find_last_of('}') - native.find("\"converted\""),
                   R"("quantization_config":{"quant_method":"exl3","bits":3.27},"nemochonk_gdp_reordered":false)");
    const auto mixed = xe2::NemoChonkConfig::from_json_text(native);
    assert(mixed.exl3_mul1 && mixed.consolidated_exl3 && !mixed.packed_mxfp4_routed_experts);
    assert(mixed.has_mtp && mixed.num_moe_layers == nano.num_moe_layers);
    for (auto bad : {R"("quant_method":"exl3","codebook":"unknown")", R"("quant_method":"gptq")"}) {
        auto wrong = native;
        wrong.replace(wrong.find("\"quant_method\""), std::string(R"("quant_method":"exl3")").size(), bad);
        bool failed = false;
        try { (void)xe2::NemoChonkConfig::from_json_text(wrong); } catch (const std::runtime_error&) { failed = true; }
        assert(failed);
    }
    native.replace(native.rfind("false"), 5, "true");
    bool reordered = false;
    try { (void)xe2::NemoChonkConfig::from_json_text(native); } catch (const std::runtime_error&) { reordered = true; }
    assert(reordered);

    const std::string flash_json = R"({
      "dim": 5632, "n_layers": 92, "head_dim": 256, "hidden_dim": 22528,
      "n_heads": 32, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 262144,
      "tied_embeddings": false, "max_position_embeddings": 1048576,
      "nope": "nope", "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
      "unemb_logits_in_fp32": true,
      "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-",
      "gdp": {"n_qk_heads": 40, "n_v_heads": 40, "qk_head_dim": 128, "v_head_dim": 64,
              "conv_kernel_size": 4, "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": -20.0},
              "num_householder": 3},
      "residual": {"wide_residual": {"num_residuals": 3, "wide_embedding": false, "retention": {"init": 0.999, "max_forget": 0.1}}},
      "dsa": {"topk": 2048, "n_heads": 8, "head_dim": 128, "rope_head_dim": 0, "match_nope": true,
              "norm_eps": 1e-6, "fp8_indexer": true, "fp8_kv_cache": true},
      "moe": {"num_experts": 512, "num_experts_per_tok": 10, "num_shared_experts": 1,
              "expert_latent_dim": 1536, "expert_latent_rms_norm": true, "shortcut_moe_pos1": true,
              "expert_hidden_dim": 7168, "routed_scale": 3.16, "renorm_strategy": "NORMALIZED_SIGMOID",
              "use_load_balancing_bias": true, "router_bias_space": "logit", "experts_fake_quant": "mxfp4"},
      "mtp": {"n_layers": 1, "depth": 3, "is_moe": true, "norm_strategy": "megatron",
              "dsa": {"topk": 2048, "n_heads": 8, "head_dim": 128, "norm_eps": 1e-6, "fp8_indexer": true, "fp8_kv_cache": false}},
      "converted": {"PackMxfp4RoutedExperts": true}
    })";
    auto flash = xe2::NemoChonkConfig::from_json_text(flash_json);
    assert(flash.num_blocks() == 52);
    assert(flash.num_gdp_layers == 40);
    assert(flash.num_dsa_layers == 12);
    assert(flash.num_moe_layers == 36);
    assert(flash.num_dense_ffn_layers == 4);
    assert(flash.router_bias_on_logits);
    assert(flash.gdp_has_decay_lower_bound && flash.gdp_decay_lower_bound == -20.0f);
    assert(!flash.mtp_shortcut_moe);

    // Fail-closed test: reject unsupported ffn_type
    bool caught = false;
    try {
        std::string bad = nano_json;
        auto pos = bad.find("squared_relu");
        bad.replace(pos, 12, "swiglu");
        (void)xe2::NemoChonkConfig::from_json_text(bad);
    } catch (const std::runtime_error&) {
        caught = true;
    }
    assert(caught);
}




void test_indexer_batch_rows() {
    using xe2::nc_indexer_batch_rows;
    assert(nc_indexer_batch_rows(0, 524288, 65536, 64, false) == 1);
    assert(nc_indexer_batch_rows(-1, 524288, 65536, 64, true) == 1);
    auto step = [](int seq, int rows = 2048) { return nc_indexer_batch_rows(32, 524288, seq, rows, false); };
    assert(step(0) == 32 && step(32768, 32) == 32);
    assert(step(65536) == 256 && step(65537) == 128);
    assert(step(131072) == 128 && step(131073) == 64);
    assert(step(262144) == 64 && step(262145) == 32);
    assert(step(524288) == 32 && step(32768, 96) == 64);
    assert(step(32768, 48) == 32 && step(32768, 257) == 32);
    assert(nc_indexer_batch_rows(32, 524288, 32768, 2048, true) == 32);
    assert(nc_indexer_batch_rows(33, 524288, 32768, 2048, false) == 33);
    assert(nc_indexer_batch_rows(64, 131072, 4096, 2048, false) == 64);
    assert(nc_indexer_batch_rows(32, 1048576, 262144, 2048, false) == 128);
    for (int seq = 1; seq <= 524288; seq += 97) {
        const int rows = step(seq);
        assert(rows >= 32 && rows <= 256 && rows % 32 == 0);
        assert(int64_t{rows} * seq <= 32LL * 524288);
    }
    using xe2::nc_indexer_dynamic_batch_rows;
    assert(nc_indexer_dynamic_batch_rows(0, 270336, 4096, 2048, false) == 1);
    assert(nc_indexer_dynamic_batch_rows(62, 270336, 4096, 2048, false) == 256);
    assert(nc_indexer_dynamic_batch_rows(62, 270336, 36454, 2048, false) == 256);
    assert(nc_indexer_dynamic_batch_rows(62, 270336, 136689, 2048, false) == 96);
    assert(nc_indexer_dynamic_batch_rows(124, 270336, 136689, 2048, false) == 224);
    assert(nc_indexer_dynamic_batch_rows(124, 270336, 261974, 2048, false) == 124);
    assert(nc_indexer_dynamic_batch_rows(124, 270336, 4096, 2048, true) == 124);
}


void test_cpu_cold_mxfp4_parity() {
    static constexpr float kE2M1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    const int M = 4, L = 128, I = 256;
    const float clamp = 16.0f, inv_clamp = 1.0f / 16.0f;
    std::mt19937 rng(777);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_int_distribution<int> exp_d(120, 130);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    std::vector<uint16_t> u_bf16((size_t)M * L);
    for (auto& v : u_bf16) v = f2bf(nd(rng));

    std::vector<uint8_t> w1((size_t)I * (L / 2)), w1s((size_t)I * (L / 32));
    std::vector<uint8_t> w2((size_t)L * (I / 2)), w2s((size_t)L * (I / 32));
    for (auto& b : w1) b = (uint8_t)byte_d(rng);
    for (auto& b : w1s) b = (uint8_t)exp_d(rng);
    for (auto& b : w2) b = (uint8_t)byte_d(rng);
    for (auto& b : w2s) b = (uint8_t)exp_d(rng);

    xe2::NcCpuColdPool pool(4);
    xe2::NcCpuColdExpertJob job;
    job.w1 = w1.data(); job.w1s = w1s.data();
    job.w2 = w2.data(); job.w2s = w2s.data();
    job.count = 4;
    for (int c = 0; c < 4; ++c) { job.tok_idx[c] = c; job.mk_idx[c] = c; }
    std::vector<uint16_t> y_out((size_t)M * L, 0);
    pool.start_async(u_bf16.data(), M, L, I, clamp, inv_clamp, {job}, y_out.data());
    pool.wait();

    // Scalar reference check
    float max_err = 0.0f;
    for (int c = 0; c < M; ++c) {
        std::vector<float> h(I, 0.0f);
        for (int r = 0; r < I; ++r) {
            float acc = 0.0f;
            for (int kb = 0; kb < L / 32; ++kb) {
                float sc = std::ldexp(1.0f, (int)w1s[(size_t)r * (L / 32) + kb] - 127);
                for (int i = 0; i < 16; ++i) {
                    uint8_t b = w1[(size_t)r * (L / 2) + kb * 16 + i];
                    acc += bf2f(u_bf16[(size_t)c * L + kb * 32 + 2 * i]) * (kE2M1[b & 15] * sc);
                    acc += bf2f(u_bf16[(size_t)c * L + kb * 32 + 2 * i + 1]) * (kE2M1[b >> 4] * sc);
                }
            }
            if (acc > 0.0f) {
                float cc = bf2f(f2bf(clamp * std::tanh(acc * inv_clamp)));
                h[r] = bf2f(f2bf(cc * cc));
            }
        }
        for (int r = 0; r < L; ++r) {
            float acc = 0.0f;
            for (int kb = 0; kb < I / 32; ++kb) {
                float sc = std::ldexp(1.0f, (int)w2s[(size_t)r * (I / 32) + kb] - 127);
                for (int i = 0; i < 16; ++i) {
                    uint8_t b = w2[(size_t)r * (I / 2) + kb * 16 + i];
                    acc += h[kb * 32 + 2 * i] * (kE2M1[b & 15] * sc);
                    acc += h[kb * 32 + 2 * i + 1] * (kE2M1[b >> 4] * sc);
                }
            }
            float ref = bf2f(f2bf(acc));
            float got = bf2f(y_out[(size_t)c * L + r]);
            max_err = std::max(max_err, std::fabs(ref - got));
        }
    }
    assert(max_err <= 1e-2f);
}

// config.json of an EXL3 conversion must give the same model as Mistral's params.json, and unknown formats must fail.
void test_config_hf_exl3() {
    const std::string text = R"json({
 "model_type": "nemochonk",
 "text_config": {
  "hidden_size": 3072,
  "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
  "head_dim": 256,
  "intermediate_size": 12288,
  "num_attention_heads": 16,
  "num_key_value_heads": 1,
  "rms_norm_eps": 1e-05,
  "vocab_size": 262144,
  "tie_word_embeddings": false,
  "max_position_embeddings": 1048576,
  "unemb_logits_in_fp32": true,
  "ffn_type": "squared_relu",
  "squared_relu_tanh_clamp_scale": 16.0,
  "gdp_n_qk_heads": 24,
  "gdp_n_v_heads": 24,
  "gdp_qk_head_dim": 128,
  "gdp_v_head_dim": 64,
  "gdp_conv_kernel_size": 4,
  "gdp_num_householder": 3,
  "gdp_decay_lower_bound": null,
  "wide_residual_num_streams": 3,
  "wide_residual_max_forget": 0.1,
  "dsa_topk": 2048,
  "dsa_n_heads": 4,
  "dsa_head_dim": 128,
  "dsa_norm_eps": 1e-06,
  "moe_num_experts": 512,
  "moe_num_experts_per_tok": 10,
  "moe_num_shared_experts": 1,
  "moe_expert_latent_dim": 768,
  "moe_expert_latent_rms_norm": true,
  "moe_shortcut_pos1": true,
  "moe_expert_hidden_dim": 4096,
  "moe_routed_scale": 3.16,
  "moe_router_bias_space": "score",
  "mtp_num_hidden_layers": 1,
  "mtp_depth": 3,
  "mtp_is_moe": true,
  "mtp_shortcut_moe": true,
  "mtp_norm_strategy": "megatron",
  "mtp_dsa_topk": 2048,
  "mtp_dsa_n_heads": 4,
  "mtp_dsa_head_dim": 128,
  "mtp_dsa_norm_eps": 1e-06
 },
 "quantization_config": {
  "quant_method": "exl3",
  "codebook": "mul1"
 }
})json";
    assert(xe2::NemoChonkConfig::is_hf_exl3_json(text));
    const xe2::NemoChonkConfig c = xe2::NemoChonkConfig::from_hf_exl3_text(text);
    assert(c.exl3_mul1 && c.has_mtp && c.shortcut_moe_pos1 && !c.router_bias_on_logits);
    assert(c.num_blocks() == 40 && c.num_gdp_layers == 32 && c.num_dsa_layers == 8 && c.num_moe_layers == 28);
    assert(c.dim == 3072 && c.num_experts == 512 && c.num_experts_per_tok == 10);
    assert(c.expert_latent_dim == 768 && c.expert_hidden_dim == 4096 && c.vocab_size == 262144);
    assert(c.blocks[7].mixer_sublayer == 12 && c.blocks[7].ffn == xe2::NemoChonkFfnKind::ShortcutMoe && !c.blocks[7].is_gdp);
    auto fails = [](std::string s, const std::string& from, const std::string& to) {
        const size_t p = s.find(from);
        assert(p != std::string::npos);
        s.replace(p, from.size(), to);
        try {
            (void)xe2::NemoChonkConfig::from_hf_exl3_text(s);
        } catch (const std::runtime_error&) {
            return true;
        }
        return false;
    };
    assert(fails(text, "\"mul1\"", "\"other\""));
    assert(fails(text, "\"exl3\"", "\"gptq\""));
    assert(fails(text, "\"moe_num_experts\"", "\"absent\""));
    assert(fails(text, "\"moe_expert_latent_dim\": 768", "\"moe_expert_latent_dim\": 800"));
}

} // namespace

int main() {
    test_config_hf_exl3();
    test_config_nano_and_flash();
    test_indexer_batch_rows();
    test_cpu_cold_mxfp4_parity();
    std::puts("test_nemochonk_cpu: ALL PASSED");
    return 0;
}
