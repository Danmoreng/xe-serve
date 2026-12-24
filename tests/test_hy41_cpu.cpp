// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Pure CPU unit tests for Hy4.1-flash (hy_v4_flash):
//  1. Hy41Config official JSON contract + fail-closed rejection on malformed/unsupported variants.
//  2. Exact bit-for-bit NumPy PCG64 hash multiplier derivation (`hy41_draw_hash_multipliers`).
//  3. Hy41EngramHash document-local n-gram hashing & history truncation.

#include "hy41_config.hpp"
#include "hy41_engram.hpp"

#include <cassert>
#include <cstdio>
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

int main() {
    test_config_valid();
    test_config_fail_closed();
    test_engram_pcg64_exact();
    test_engram_hash_streaming();
    std::printf("test_hy41_cpu: ALL PASSED\n");
    return 0;
}
