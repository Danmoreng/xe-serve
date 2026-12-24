// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "../src/lfm3_config.hpp"

#include <cmath>
#include <cstring>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::cerr << "FAIL line " << __LINE__ << ": " #x "\n"; ++failures; } } while (0)
#define CHECK_THROW(x) do { bool threw=false; try { (void)(x); } catch (...) { threw=true; } if (!threw) { std::cerr << "FAIL line " << __LINE__ << ": expected throw " #x "\n"; ++failures; } } while (false)

static float bf16(uint16_t x) {
    uint32_t u = (uint32_t)x << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}


static void replace_exact(std::string& text, size_t pos, std::string_view from, std::string_view to) {
    CHECK(pos != std::string::npos);
    text.replace(pos, from.size(), to);
}

static void check_valid_json(const std::string& text) {
    bool ok = true;
    try {
        (void)JsonParser::parse_document(text);
    } catch (...) {
        ok = false;
    }
    CHECK(ok);
}

static std::string target_json() {
    return R"JSON({
"architectures":["Lfm3ForCausalLM"],"model_type":"lfm3","dtype":"bfloat16",
"bos_token_id":124894,"eos_token_id":124900,"pad_token_id":124893,
"conv_L_cache":7,"conv_bias":false,"head_dim":128,"hidden_size":2048,"intermediate_size":7680,
"layer_types":["conv","conv","full_attention","conv","sliding_attention","conv","full_attention","conv","sliding_attention","conv","full_attention","conv","sliding_attention","conv","full_attention","conv","sliding_attention","conv","full_attention","conv","sliding_attention","conv","full_attention","conv"],
"max_position_embeddings":262144,"norm_eps":1e-5,"num_attention_heads":16,"num_hidden_layers":24,"num_key_value_heads":4,
"rope_parameters":{"full_attention":{"partial_rotary_factor":0.5,"rope_theta":1000000.0,"rope_type":"default"},"sliding_attention":{"rope_theta":10000,"rope_type":"default"}},
"sliding_window":256,"tie_word_embeddings":true,"use_cache":true,"use_sandwich_norm":true,"vocab_size":128000
})JSON";
}

static std::string draft_json() {
    return R"JSON({
"hidden_size":2048,"num_attention_heads":16,"num_key_value_heads":4,"head_dim":128,"intermediate_size":6144,
"num_hidden_layers":5,"block_size":16,"target_layer_ids":[2,6,10,18,22],"max_position_embeddings":128000,
"rope_theta":1000000.0,"norm_eps":1e-5,"conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"selector_top_k":16,
"vocab_size":128000,"architectures":["DFlash2DraftLfm3"],"model_type":"lfm3_dflash2_draft","torch_dtype":"bfloat16",
"prediction_tokens":15,"verified_anchor_tokens":1,"rope_is_neox_style":false,"trained_context_length":32768,
"target_model":"LiquidAI/LFM3-1.7B","checkpoint_format":"native DFlash2 parameter names; target token embeddings and output head shared at runtime",
"native_model_kwargs":{"hidden_size":2048,"num_attention_heads":16,"num_key_value_heads":4,"head_dim":128,"intermediate_size":6144,"num_hidden_layers":5,"block_size":16,"target_layer_ids":[2,6,10,18,22],"max_position_embeddings":128000,"rope_theta":1000000.0,"norm_eps":1e-5,"conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"selector_top_k":16,"vocab_size":128000}
})JSON";
}

static void test_config() {
    const auto c = xe2::parse_lfm3_config_json(target_json());
    CHECK(c.hidden_size == 2048);
    CHECK(c.layer_types.size() == 24);
    CHECK(c.partial_rotary_full == 0.5);
    CHECK(c.partial_rotary_sliding == 1.0);

    std::string bad = target_json();
    replace_exact(bad, bad.find("\"sliding_window\":256"), "\"sliding_window\":256", "\"sliding_window\":255");
    check_valid_json(bad);
    CHECK_THROW(xe2::parse_lfm3_config_json(bad));
    bad = target_json();
    replace_exact(bad, bad.find("\"dtype\":\"bfloat16\""), "\"dtype\":\"bfloat16\"", "\"quantization_config\":{\"bits\":4},\"dtype\":\"bfloat16\"");
    check_valid_json(bad);
    CHECK_THROW(xe2::parse_lfm3_config_json(bad));
    bad = target_json();
    const size_t p = bad.find("\"full_attention\"");
    CHECK(p != std::string::npos);
    replace_exact(bad, p, "\"full_attention\"", "\"linear_attention\"");
    check_valid_json(bad);
    CHECK_THROW(xe2::parse_lfm3_config_json(bad));
    bad = target_json();
    replace_exact(bad, bad.find("\"hidden_size\":2048"), "\"hidden_size\":2048", "\"hidden_size\":2048.5");
    check_valid_json(bad);
    CHECK_THROW(xe2::parse_lfm3_config_json(bad));
    bad = target_json();
    replace_exact(bad, bad.find("\"hidden_size\":2048"), "\"hidden_size\":2048", "\"hidden_size\":4294969344");
    check_valid_json(bad);
    CHECK_THROW(xe2::parse_lfm3_config_json(bad));

    const auto d = xe2::parse_lfm3_dflash2_config_json(draft_json(), c);
    CHECK(d.target_layer_ids == std::vector<int>({2,6,10,18,22}));
    CHECK(d.block_size == 16 && d.prediction_tokens == 15);
    bad = draft_json();
    replace_exact(bad, bad.find("[2,6,10,18,22]"), "[2,6,10,18,22]", "[3,7,11,19,23]");
    // The first list is the top-level contract; native_model_kwargs still has the exact list, so this must fail.
    check_valid_json(bad);
    CHECK_THROW(xe2::parse_lfm3_dflash2_config_json(bad, c));
    bad = draft_json();
    replace_exact(bad, bad.find("\"rope_is_neox_style\":false"), "\"rope_is_neox_style\":false", "\"rope_is_neox_style\":true");
    check_valid_json(bad);
    CHECK_THROW(xe2::parse_lfm3_dflash2_config_json(bad, c));
    bad = draft_json();
    replace_exact(bad, bad.find("[2,6,10,18,22]"), "[2,6,10,18,22]", "[2.5,6,10,18,22]");
    check_valid_json(bad);
    CHECK_THROW(xe2::parse_lfm3_dflash2_config_json(bad, c));
    bad = draft_json();
    replace_exact(bad, bad.rfind("[2,6,10,18,22]"), "[2,6,10,18,22]", "[2,6,10,18,22.5]");
    check_valid_json(bad);
    CHECK_THROW(xe2::parse_lfm3_dflash2_config_json(bad, c));
}

static void test_conv_ring() {
    constexpr int H = 2;
    std::vector<float> state(32 * H, -1000.0f);
    std::vector<float> rows(40 * H, 0.0f);
    for (int p = 0; p < 32; ++p) for (int c = 0; c < H; ++c) state[(size_t)p * H + c] = (float)(p * 10 + c);
    for (int r = 0; r < 40; ++r) for (int c = 0; c < H; ++c) rows[(size_t)r * H + c] = (float)(1000 + r * 10 + c);

    for (int pos0 : {255, 256, 257}) {
        for (int row = 0; row < 3; ++row) {
            const int pos = pos0 + row;
            for (int k = 0; k < 7; ++k) {
                const int tp = pos - 6 + k;
                const float v = xe2::lfm3_conv_ring_source(tp, pos0, row, 0, H, state.data(), rows.data());
                if (tp < pos0) CHECK(v == (float)((tp & 31) * 10));
                else CHECK(v == (float)(1000 + (tp - pos0) * 10));
            }
        }
    }
    for (int M : {1, 16, 32, 40}) {
        for (int r = 0; r < M; ++r) {
            const bool want = r >= M - 32;
            CHECK(xe2::lfm3_conv_ring_write_row(r, M) == want);
        }
    }
}

static void test_selector() {
    constexpr int R = 2, V = 5;
    std::vector<uint16_t> pred((size_t)V * R, to_bf16(0.0f));
    std::vector<uint16_t> succ((size_t)V * R, to_bf16(0.0f));
    std::vector<uint16_t> proj((size_t)15 * R, to_bf16(0.0f));
    pred[0] = to_bf16(1.0f); pred[1] = to_bf16(0.5f);
    proj[0] = to_bf16(2.0f); proj[1] = to_bf16(1.0f);
    succ[(size_t)2 * R] = to_bf16(3.0f);
    succ[(size_t)3 * R] = to_bf16(4.0f);
    succ[(size_t)3 * R + 1] = to_bf16(2.0f);
    const std::vector<int> cand{2, 3};
    const std::vector<float> unary{1.0f, 1.0f};
    const int got = xe2::lfm3_select_next_candidate(0, 0, cand, unary, pred.data(), succ.data(), proj.data(), R, V, 15, bf16);
    CHECK(got == 3); // edge 8+1 > edge 6+1
    const std::vector<float> unary2{20.0f, 1.0f};
    CHECK(xe2::lfm3_select_next_candidate(0, 0, cand, unary2, pred.data(), succ.data(), proj.data(), R, V, 15, bf16) == 2);
    const std::vector<int> bad{-1};
    const std::vector<float> u0{0.0f};
    CHECK(xe2::lfm3_select_next_candidate(0, 0, bad, u0, pred.data(), succ.data(), proj.data(), R, V, 15, bf16) == -1);
    CHECK_THROW(xe2::lfm3_select_next_candidate(-1, 0, cand, unary, pred.data(), succ.data(), proj.data(), R, V, 15, bf16));
    CHECK_THROW(xe2::lfm3_select_next_candidate(0, 15, cand, unary, pred.data(), succ.data(), proj.data(), R, V, 15, bf16));
    const std::vector<float> short_unary{1.0f};
    CHECK_THROW(xe2::lfm3_select_next_candidate(0, 0, cand, short_unary, pred.data(), succ.data(), proj.data(), R, V, 15, bf16));
}

int main() {
    test_config();
    test_conv_ring();
    test_selector();
    if (failures) {
        std::cerr << failures << " failures\n";
        return 1;
    }
    std::cout << "test_lfm3_cpu: PASS\n";
    return 0;
}
