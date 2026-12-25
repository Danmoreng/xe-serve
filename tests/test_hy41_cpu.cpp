// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Pure CPU unit tests for Hy4.1-flash (hy_v4_flash):
//  1. Hy41Config official JSON contract + fail-closed rejection on malformed/unsupported variants.
//  2. Exact bit-for-bit NumPy PCG64 hash multiplier derivation (`hy41_draw_hash_multipliers`).
//  3. Hy41EngramHash document-local n-gram hashing & history truncation.

#ifndef XE_HY41_DFLY_VERIFY_ONLY
#define XE_HY41_DFLY_VERIFY_ONLY
#endif
#include "hy41_config.hpp"
#include "hy41_dfly.hpp"
#include "hy41_engram.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;

static std::string make_valid_hy41_json() {
    return R"({
      "model_type": "hy_v4_flash",
      "image_start_token_id": 120118,
      "image_end_token_id": 120119,
      "image_token_id": 120120,
      "image_newline_token_id": 120121,
      "text_config": {
        "vocab_size": 120832,
        "hidden_size": 3072,
        "intermediate_size": 13824,
        "num_hidden_layers": 4,
        "max_position_embeddings": 1048576,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": false,
        "sandwich_norm": true,
        "enable_ihc": true,
        "hc_mult": 4,
        "hc_eps": 1e-6,
        "hc_magnitude": 2.0,
        "num_attention_heads": 32,
        "swa_num_attention_heads": 64,
        "q_lora_rank": 1024,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "v_head_dim": 256,
        "sliding_window": 512,
        "gated_mla": true,
        "learnable_sink": true,
        "layer_types": ["deepseek_sparse_attention", "deepseek_sparse_attention", "sliding_attention", "sliding_attention"],
        "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
        "n_routed_experts": 512,
        "n_shared_experts": 1,
        "num_experts_per_tok": 16,
        "moe_intermediate_size": 1536,
        "routed_expert_hidden_size": 1536,
        "routed_scaling_factor": 3.998,
        "swiglu_limit": 10.0,
        "norm_topk_prob": true,
        "moe_router_use_sigmoid": true,
        "moe_router_enable_expert_bias": true,
        "index_n_heads": 16,
        "index_head_dim": 128,
        "index_topk": 2048,
        "compressed_indexer_compress_ratio": 4,
        "compressed_indexer_group_topk": 512,
        "engram_layer_ids": [2],
        "engram_max_ngram_size": 3,
        "engram_n_embed_per_ngram": 768,
        "engram_n_head_per_ngram": 8,
        "engram_pad_id": 120002,
        "engram_seed": 0,
        "engram_layer_head_vocab_sizes": {
          "2": [
            [101, 103, 107, 109, 113, 127, 131, 137],
            [139, 149, 151, 157, 163, 167, 173, 179]
          ]
        }
      },
      "quantization_config": {
        "quant_method": "compressed-tensors",
        "config_groups": {
          "linear_fp8": {
            "weights": {"num_bits": 8, "type": "float"}
          },
          "moe_int4": {
            "weights": {"num_bits": 4, "type": "int", "group_size": 128}
          }
        },
        "ignore": ["re:.*model\\.layers\\.(?:0|42)\\.self_attn\\.(?:linear_gate|o_proj|q_b_proj)$"]
      }
    })";
}

static void test_config_valid() {
    auto cfg = Hy41Config::from_json(JsonParser::parse(make_valid_hy41_json()));
    assert(cfg.vocab_size == 120832);
    assert(cfg.hidden_size == 3072);
    assert(cfg.num_hidden_layers == 4);
    assert(cfg.num_dsa_layers() == 2);
    assert(cfg.num_swa_layers() == 2);
    assert(cfg.num_moe_layers() == 3);
    assert(cfg.attention_heads(0) == 32);
    assert(cfg.attention_heads(2) == 64);
    assert(cfg.quant_mode == Hy41QuantMode::CompressedTensorsInt4Fp8);
    assert(!cfg.attn_linear_is_fp8(0));
    assert(cfg.attn_linear_is_fp8(1));
    assert(cfg.engram_layer_indices.size() == 1);
    assert(cfg.engram_layer_indices[0] == 1);  // 1-based id=2 -> 0-based idx=1
    assert(cfg.engram_index(1) == 0);
    assert(cfg.engram_index(2) == -1);
}

static void test_config_fail_closed() {
    // Unknown model_type
    bool threw = false;
    try {
        Hy41Config::from_json(JsonParser::parse(R"({"model_type":"other"})"));
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);

    // Unsupported quant_method
    threw = false;
    try {
        std::string bad = make_valid_hy41_json();
        auto pos = bad.find("compressed-tensors");
        bad.replace(pos, 18, "modelopt");
        Hy41Config::from_json(JsonParser::parse(bad));
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);
}

static void test_engram_pcg64_exact() {
    // Exact reference values from `numpy.random.default_rng(0 + 10007 * layer_id).integers(0, half_bound, size=3) * 2 + 1`
    auto m2_50k = hy41_draw_hash_multipliers(0, 2, 3, 50000);
    assert(m2_50k.size() == 3);
    assert(m2_50k[0] == 151625563810655ll);
    assert(m2_50k[1] == 73521914385541ll);
    assert(m2_50k[2] == 44883494579647ll);

    auto m12_100k = hy41_draw_hash_multipliers(0, 12, 3, 100000);
    assert(m12_100k[0] == 18021951479945ll);
    assert(m12_100k[1] == 41428515239949ll);
    assert(m12_100k[2] == 78522636676649ll);

    auto m32_50k = hy41_draw_hash_multipliers(0, 32, 3, 50000);
    assert(m32_50k[0] == 53957651114107ll);
    assert(m32_50k[1] == 31018725360075ll);
    assert(m32_50k[2] == 41631927371985ll);
}

static void test_engram_hash_streaming() {
    auto cfg = Hy41Config::from_json(JsonParser::parse(make_valid_hy41_json()));
    std::vector<int32_t> lut(120832);
    for (int i = 0; i < 120832; ++i) lut[(size_t)i] = i % 50000;

    Hy41EngramHash h_batch, h_stream;
    h_batch.init_from_config(cfg, {lut});
    h_stream.init_from_config(cfg, {lut});

    const int32_t toks[4] = {10, 20, 30, 40};
    std::vector<int64_t> out_batch, out_s0, out_s1;
    h_batch.hash(toks, 4, 0, out_batch);

    h_stream.hash(toks, 2, 0, out_s0);
    h_stream.hash(toks + 2, 2, 2, out_s1);
    assert(out_batch.size() == 4u * 16u);
    for (size_t i = 0; i < 2u * 16u; ++i) {
        assert(out_batch[i] == out_s0[i]);
        assert(out_batch[2u * 16u + i] == out_s1[i]);
    }
}

static GpuTop64Mass make_shard_top64_mass(const float* logits, int V, int vocab_offset, float temp) {
    GpuTop64Mass gm{};
    std::vector<int> ord((size_t)V);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        const float va = std::isfinite(logits[a]) ? logits[a] : -std::numeric_limits<float>::infinity();
        const float vb = std::isfinite(logits[b]) ? logits[b] : -std::numeric_limits<float>::infinity();
        return (va != vb) ? (va > vb) : (a < b);
    });
    for (int i = 0; i < GpuTop64Mass::K; ++i) {
        if (i < V) {
            gm.val[i] = logits[ord[(size_t)i]];
            gm.idx[i] = vocab_offset + ord[(size_t)i];
        } else {
            gm.val[i] = -std::numeric_limits<float>::infinity();
            gm.idx[i] = vocab_offset + V;
        }
    }
    const float mx = gm.val[0];
    float mass = 0.0f;
    bool has_nan = false;
    for (int i = 0; i < V; ++i) {
        const float v = logits[i];
        if (std::isnan(v)) { has_nan = true; continue; }
        if (std::isfinite(v) && temp > 0.0f) {
            const float d = (v - mx) / temp;
            if (d > -30.0f) mass += std::exp(d);
        }
    }
    gm.mass = mass;
    gm.row_has_nan = has_nan;
    return gm;
}

static void test_dfly_top64_mass_exact_parity() {
    constexpr int V = 2048;
    constexpr int V0 = V / 2;
    constexpr int V1 = V - V0;
    constexpr int K = 8;
    constexpr int n_drafts = K - 1;
    std::vector<float> logits((size_t)K * (size_t)V, -25.0f);
    std::mt19937 gen(1337u);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    for (int r = 0; r < K; ++r) {
        for (int i = 0; i < V; ++i) {
            logits[(size_t)r * V + (size_t)i] = -12.0f + nd(gen);
        }
        // Sharp peaks so nucleus top_p=0.95 certifies inside top-64 on rows 0..5,
        // and leave row 6 flat across 200 tokens to force exact single-row fallback.
        if (r < 6) {
            for (int j = 0; j < 8; ++j) {
                const int idx = (r * 317 + j * 131) % V;
                logits[(size_t)r * V + (size_t)idx] = 8.0f - 0.6f * (float)j;
            }
        } else {
            for (int j = 0; j < 200; ++j) {
                logits[(size_t)r * V + (size_t)(j * 7)] = 4.0f;
            }
        }
    }

    const int drafts[n_drafts] = {0, 317, 634, 951, 1268, 1585, 1902};
    const std::set<int> eos_ids{2047};

    auto run_case = [&](const SamplingParams& sp, bool expect_fallback_possible) {
        std::vector<GpuTop64Mass> single((size_t)K);
        std::vector<GpuTop64Mass> s0((size_t)K), s1((size_t)K);
        for (int r = 0; r < K; ++r) {
            const float* row = logits.data() + (size_t)r * V;
            single[(size_t)r] = make_shard_top64_mass(row, V, 0, sp.temperature);
            s0[(size_t)r] = make_shard_top64_mass(row, V0, 0, sp.temperature);
            s1[(size_t)r] = make_shard_top64_mass(row + V0, V1, V0, sp.temperature);
        }
        auto fetch = [&](int r, std::vector<float>& out) {
            out.assign(logits.begin() + (ptrdiff_t)((size_t)r * V),
                       logits.begin() + (ptrdiff_t)((size_t)(r + 1) * V));
        };

        for (uint32_t seed : {42u, 101u, 999u}) {
            Sampler ref_s(seed), s_1x(seed), s_tp2(seed);
            const auto ref = verify_hy41_dfly_block(drafts, n_drafts, logits.data(), V,
                                                    sp, ref_s, false, 0, 64, true, eos_ids);
            int fb1 = 0, fb2 = 0;
            const auto got1 = verify_hy41_dfly_from_top64_mass(
                drafts, n_drafts, single.data(), V, nullptr, 0,
                sp, s_1x, fetch, 0, 64, true, eos_ids, &fb1);
            const auto got2 = verify_hy41_dfly_from_top64_mass(
                drafts, n_drafts, s0.data(), V0, s1.data(), V1,
                sp, s_tp2, fetch, 0, 64, true, eos_ids, &fb2);
            assert(got1.accepted == ref.accepted && got1.bonus == ref.bonus &&
                   got1.n_commit == ref.n_commit && got1.emitted == ref.emitted);
            assert(got2.accepted == ref.accepted && got2.bonus == ref.bonus &&
                   got2.n_commit == ref.n_commit && got2.emitted == ref.emitted);
            if (!expect_fallback_possible) {
                assert(fb1 == 0 && fb2 == 0);
            }
        }
    };

    // Case 1: Model-card nucleus sampling (T=1.0, top_p=0.95, top_k=0) — certified zero-fallback on peaked rows
    {
        SamplingParams sp;
        sp.temperature = 1.0f;
        sp.top_p = 0.95f;
        sp.top_k = 0;
        run_case(sp, true);
    }
    // Case 2: Model-card top_k<=64 + top_p=0.95 — strictly zero fallback
    {
        SamplingParams sp;
        sp.temperature = 1.0f;
        sp.top_p = 0.95f;
        sp.top_k = 40;
        run_case(sp, false);
    }
}

static void test_dfly_backoff_k7_policy() {
    const SpecBackoffConfig cfg = hy41_dfly_backoff_config(/*strict_override=*/false);
    assert(cfg.collapse_rate <= 0.11 + 1e-9);
    assert(cfg.recover_rate <= 0.14 + 1e-9);
    assert(cfg.zero_streak_limit == 4);
    assert(cfg.max_cool == 8);

    // Sustained 1/7 (14.3% -> 2.0 tok/step) must NEVER trigger low-EMA collapse under K=7 policy
    SpecAdaptiveBackoff bo(cfg);
    for (int i = 0; i < 40; ++i) {
        assert(bo.choose_k(7) == 7);
        bo.on_round(7, 1);
    }
    assert(!bo.blocked());

    // After 4 consecutive 0/7 rounds, enters cooldown, ticks 2 steps, then a single 1/7 probe recovers!
    for (int i = 0; i < 4; ++i) bo.on_round(7, 0);
    assert(bo.blocked());
    assert(bo.choose_k(7) == 0);
    while (bo.blocked()) bo.tick();
    assert(bo.probing());
    bo.on_round(7, 1);
    assert(!bo.blocked());
    assert(!bo.probing());
    assert(bo.recoveries() == 1);

    // Strict override preserves legacy SpecBackoffConfig::default_config() (recover_rate=0.25)
    const SpecBackoffConfig strict = hy41_dfly_backoff_config(/*strict_override=*/true);
    assert(strict.recover_rate >= 0.25 - 1e-9);
    SpecAdaptiveBackoff bo_strict(strict);
    for (int i = 0; i < strict.zero_streak_limit; ++i) bo_strict.on_round(7, 0);
    assert(bo_strict.blocked());
    while (bo_strict.blocked()) bo_strict.tick();
    bo_strict.on_round(7, 1); // 1/7 = 0.143 < 0.25 -> re-enters cooldown under strict policy
    assert(bo_strict.blocked());
}

int main() {
    test_config_valid();
    test_config_fail_closed();
    test_engram_pcg64_exact();
    test_engram_hash_streaming();
    test_dfly_top64_mass_exact_parity();
    test_dfly_backoff_k7_policy();
    std::printf("test_hy41_cpu: ALL PASSED\n");
    return 0;
}
