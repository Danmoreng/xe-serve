// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU test: NemotronH DFlash drafter config contract (src/nemotron_h_dflash_config.hpp).
//   - The published Nemotron-3.5 Lightning DFlash config parses: taps, mask id, non-causal block, YaRN RoPE.
//   - YaRN inv_freq and attention factor match the HF _compute_yarn_parameters formula (values computed with that
//     formula in double precision: theta 1e4, dim 128, factor 128, original 8192, beta 32 / 1, ramp dims 25..50).
//   - The plain-RoPE override applies only to a checkpoint in kNhDflashPlainRope (norm-weights fingerprint and listed
//     YaRN parameters); any other drafter that lists YaRN keeps it.
//   - The published Cascade-3 DFlash2 config parses: sliding window, convolution groups, selector, plain RoPE.
//   - Every unsupported field fails closed, for both architectures.
#include "nemotron_h_dflash_config.hpp"

#include <cmath>
#include <cstdio>
#include <functional>
#include <string>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, msg)                                                                     \
    do {                                                                                     \
        if (cond) { ++g_pass; } else { ++g_fail; std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); } \
    } while (0)

static const std::string kConfig = R"({
  "architectures": ["DFlashDraftModel"], "attention_bias": false, "attention_sink_bias": false,
  "dflash_config": {"attention_sink_bias": false, "causal": false, "mask_token_id": 990,
                    "target_layer_ids": [1, 5, 19, 29, 41, 51], "use_swa": false, "sample_from_anchor": false},
  "dflash_query_causal": false, "draft_vocab_size": null, "dspark_fixup_head_type": null, "dspark_markov_rank": null,
  "dtype": "bfloat16", "eagle_aux_hidden_state_layer_ids": [2, 6, 20, 30, 42, 52], "has_embed_tokens": true,
  "has_lm_head": false, "head_dim": 128, "hidden_act": "silu", "hidden_size": 2688, "intermediate_size": 6144,
  "layer_types": ["full_attention", "full_attention", "full_attention", "full_attention", "full_attention", "full_attention"],
  "mask_token_id": 990, "max_position_embeddings": 1048576, "model_type": "qwen3", "num_attention_heads": 32,
  "num_aux_layers": 6, "num_hidden_layers": 6, "num_key_value_heads": 2, "pard_token": 990, "rms_norm_eps": 1e-06,
  "rope_parameters": {"factor": 128.0, "original_max_position_embeddings": 8192, "rope_theta": 10000, "rope_type": "yarn"},
  "rope_theta": 10000, "sliding_window": null, "target_layer_ids": [1, 5, 19, 29, 41, 51],
  "train_embed_tokens": false, "use_cache": false, "vocab_size": 131072, "sample_from_anchor": false
})";

// leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2 config.json, without the generation defaults.
static const std::string kDflash2 = R"({
  "architectures": ["DFlash2DraftModel"], "attention_bias": false, "attention_dropout": 0.0, "attention_sink_bias": false,
  "block_size": 8, "draft_vocab_size": 131072, "has_embed_tokens": false, "head_dim": 128, "hidden_act": "silu",
  "hidden_size": 2688, "intermediate_size": 7168, "is_causal": true, "max_position_embeddings": 1048576,
  "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention"],
  "max_window_layers": 5, "model_type": "qwen3", "num_attention_heads": 32, "num_hidden_layers": 5, "num_key_value_heads": 2,
  "num_target_layers": null, "partial_rotary_factor": 1.0, "rms_norm_eps": 1e-05,
  "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 1.0, "rope_type": "default", "use_fope": false},
  "rope_theta": 10000000, "sliding_window": 2048, "tie_word_embeddings": false, "use_gemma_norm": false,
  "use_sliding_window": true, "vocab_size": 131072,
  "dflash_config": {"block_size": 8, "target_layer_ids": [20, 27, 34, 43, 49], "num_target_layers": null, "mask_token_id": 18,
                    "mask_token": "<|MASK|>", "attention_mode": "gqa", "conv_kernel_size": 2, "conv_group_size": 16,
                    "selector_rank": 256, "selector_top_k": 16, "output_multiplier": 1.0, "final_logit_softcapping": null,
                    "projector_type": null, "attention_sink_bias": false, "attention_value_scale": null}
})";

static std::string edit(const std::string& from, const std::string& to, const std::string& base = kConfig) {
    std::string s = base;
    const size_t at = s.find(from);
    if (at == std::string::npos) {
        std::printf("  fixture edit not found: %s\n", from.c_str());
        return "";
    }
    return s.replace(at, from.size(), to);
}

static bool rejects(const std::string& text) {
    if (text.empty()) return false;
    try {
        (void)parse_nemotron_h_dflash_config(text);
    } catch (const std::runtime_error&) {
        return true;
    }
    return false;
}

int main() {
    const NHDFlashConfig c = parse_nemotron_h_dflash_config(kConfig);
    CHECK(c.hidden_size == 2688 && c.intermediate_size == 6144 && c.num_layers == 6, "geometry");
    CHECK(c.num_heads == 32 && c.num_kv_heads == 2 && c.head_dim == 128 && c.vocab_size == 131072, "heads / vocab");
    CHECK(c.mask_token_id == 990 && !c.causal, "mask id / non-causal");
    CHECK((c.target_layer_ids == std::vector<int>{1, 5, 19, 29, 41, 51}), "target layer ids");
    CHECK(c.inv_freq.size() == 64, "inv_freq size");
    const struct { int i; double v; } want[] = {{0, 1.0}, {10, 0.23713737056616555}, {25, 0.02738419634264361},
                                                {37, 0.0025504924130562083}, {50, 5.8585485104098105e-06},
                                                {63, 9.021734255386392e-07}};
    for (const auto& w : want) {
        CHECK(std::fabs(c.inv_freq[(size_t)w.i] - w.v) <= 1e-6 * w.v, ("yarn inv_freq[" + std::to_string(w.i) + "]").c_str());
    }
    CHECK(std::fabs(c.attention_factor - 1.4852030263919618) < 1e-6, "yarn attention factor 0.1 ln(128) + 1");

    // Default RoPE: theta^(-2i / D), attention factor 1.
    const NHDFlashConfig d = parse_nemotron_h_dflash_config(
        edit(R"("rope_parameters": {"factor": 128.0, "original_max_position_embeddings": 8192, "rope_theta": 10000, "rope_type": "yarn"},)",
             R"("rope_parameters": {"rope_theta": 10000, "rope_type": "default"},)"));
    CHECK(d.attention_factor == 1.0f && std::fabs(d.inv_freq[1] - std::pow(10000.0, -2.0 / 128.0)) < 1e-6, "default rope");

    // Plain-RoPE override: the listed Nemotron-3.5 Lightning drafter switches to plain RoPE, attention factor 1.
    const double plain[] = {1.0, std::pow(10000.0, -2.0 / 128.0), std::pow(10000.0, -50.0 / 128.0), std::pow(10000.0, -126.0 / 128.0)};
    const int plain_i[] = {0, 1, 25, 63};
    {
        NHDFlashConfig o = c;
        const char* name = nh_dflash_apply_plain_rope_override(o, 0x4b82da465bc56125ull);
        CHECK(name != nullptr && std::string(name).find("Nemotron-3.5-Lightning") != std::string::npos, "override matches the listed drafter");
        CHECK(o.attention_factor == 1.0f, "override: attention factor 1");
        bool ok = true;
        for (int j = 0; j < 4; ++j) ok = ok && std::fabs(o.inv_freq[(size_t)plain_i[j]] - plain[j]) <= 1e-6 * plain[j];
        CHECK(ok, "override: plain theta^(-2i / D) frequencies");
    }
    // Another drafter that lists YaRN keeps it: different weights, or the same weights with other YaRN parameters.
    {
        NHDFlashConfig o = c;
        CHECK(nh_dflash_apply_plain_rope_override(o, 0x4b82da465bc56124ull) == nullptr, "other weights: no override");
        CHECK(o.inv_freq == c.inv_freq && o.attention_factor == c.attention_factor, "other weights keep YaRN");
        NHDFlashConfig y = parse_nemotron_h_dflash_config(edit(R"("factor": 128.0, "original_max_position_embeddings": 8192)",
                                                               R"("factor": 64.0, "original_max_position_embeddings": 16384)"));
        const std::vector<float> y_freq = y.inv_freq;
        const float y_af = y.attention_factor;
        CHECK(nh_dflash_apply_plain_rope_override(y, 0x4b82da465bc56125ull) == nullptr, "same weights, other YaRN: no override");
        CHECK(y.inv_freq == y_freq && y.attention_factor == y_af && std::fabs(y_af - (0.1 * std::log(64.0) + 1.0)) < 1e-6,
              "other YaRN parameters keep YaRN");
    }
    {
        NHDFlashConfig d = parse_nemotron_h_dflash_config(
            edit(R"("rope_parameters": {"factor": 128.0, "original_max_position_embeddings": 8192, "rope_theta": 10000, "rope_type": "yarn"},)",
                 R"("rope_parameters": {"rope_theta": 10000, "rope_type": "default"},)"));
        CHECK(nh_dflash_apply_plain_rope_override(d, 0x4b82da465bc56125ull) == nullptr, "default rope: nothing to override");
    }
    // The fingerprint is FNV-1a 64 over the parts in order (pins the digest the table entry was computed with).
    {
        const uint8_t a[] = {'a'}, bc[] = {'b', 'c'};
        CHECK(nh_dflash_norm_fingerprint({}) == 0xcbf29ce484222325ull, "fingerprint of nothing = FNV offset basis");
        CHECK(nh_dflash_norm_fingerprint({{a, 1}}) == 0xaf63dc4c8601ec8cull, "FNV-1a 64 of 'a'");
        CHECK(nh_dflash_norm_fingerprint({{a, 1}, {bc, 2}}) == 0xe71fa2190541574bull, "parts hash as one stream ('abc')");
    }

    // Fail closed.
    CHECK(rejects(edit(R"("has_lm_head": false)", R"("has_lm_head": true)")), "has_lm_head true");
    CHECK(rejects(edit(R"("has_embed_tokens": true)", R"("has_embed_tokens": false)")), "no embed_tokens");
    CHECK(rejects(edit(R"("use_swa": false)", R"("use_swa": false, "block_mask": 1)")), "unknown dflash_config field");
    CHECK(rejects(edit(R"("use_swa": false)", R"("use_swa": true)")), "use_swa");
    CHECK(rejects(edit(R"(, "sample_from_anchor": false})", R"(, "sample_from_anchor": true})")), "sample_from_anchor");
    CHECK(rejects(edit(R"(["full_attention", "full_attention", "full_attention")", R"(["sliding_attention", "full_attention", "full_attention")")), "sliding layer");
    CHECK(rejects(edit(R"("rope_type": "yarn")", R"("rope_type": "longrope")")), "unknown rope type");
    CHECK(rejects(edit(R"("max_position_embeddings": 1048576)", R"("max_position_embeddings": 524288)")), "yarn factor mismatch");
    CHECK(rejects(edit(R"("rope_type": "yarn")", R"("rope_type": "yarn", "mscale": 0.7)")), "unknown rope field");
    CHECK(rejects(edit(R"(["DFlashDraftModel"])", R"(["DFlash2DraftModel"])")), "architecture");
    CHECK(rejects(edit(R"("model_type": "qwen3")", R"("model_type": "llama")")), "model_type");
    CHECK(rejects(edit(R"("head_dim": 128)", R"("head_dim": 64)")), "head_dim");
    CHECK(rejects(edit(R"("attention_bias": false)", R"("attention_bias": true)")), "attention_bias");
    CHECK(rejects(edit(R"("num_aux_layers": 6)", R"("num_aux_layers": 5)")), "num_aux_layers mismatch");
    CHECK(rejects(edit(R"("sliding_window": null, "target_layer_ids": [1, 5, 19, 29, 41, 51])",
                       R"("sliding_window": null, "target_layer_ids": [1, 5, 19, 29, 41, 50])")),
          "top-level target_layer_ids disagree");
    CHECK(rejects(edit(R"("mask_token_id": 990, "max_pos)", R"("mask_token_id": 991, "max_pos)")), "mask id disagree");
    CHECK(rejects(edit(R"("draft_vocab_size": null)", R"("draft_vocab_size": 32768)")), "draft vocab");
    CHECK(rejects(edit(R"("dflash_query_causal": false)", R"("dflash_query_causal": true)")), "query causal");
    CHECK(rejects(edit(R"("causal": false)", R"("causal": 0)")), "causal must be a boolean");
    CHECK(rejects(edit(R"("vocab_size": 131072)", R"("vocab_size": 900)")), "mask id outside the vocabulary");
    CHECK(rejects("[1, 2]"), "not an object");

    // DFlash2.
    const NHDFlashConfig e = parse_nemotron_h_dflash_config(kDflash2);
    CHECK(e.dflash2 && !c.dflash2, "architecture selects DFlash2");
    CHECK(e.hidden_size == 2688 && e.intermediate_size == 7168 && e.num_layers == 5 && e.num_heads == 32 && e.num_kv_heads == 2, "DFlash2 geometry");
    CHECK(e.causal && e.sliding_window == 2048 && e.mask_token_id == 18, "DFlash2 causal window / mask id");
    CHECK(e.conv_group_size == 16 && e.selector_rank == 256 && e.selector_top_k == 16, "DFlash2 convolution / selector");
    CHECK((e.target_layer_ids == std::vector<int>{20, 27, 34, 43, 49}), "DFlash2 target layer ids");
    CHECK(e.attention_factor == 1.0f && std::fabs(e.inv_freq[1] - std::pow(1e7, -2.0 / 128.0)) < 1e-6, "DFlash2 plain rope, theta 1e7");
    const struct { const char *from, *to, *what; } bad[] = {
        {R"("sliding_window": 2048)", R"("sliding_window": null)", "no window"},
        {R"(["sliding_attention", "sliding_attention",)", R"(["full_attention", "sliding_attention",)", "full-attention layer"},
        {R"(["sliding_attention", "sliding_attention",)", R"(["sliding_attention",)", "layer_types size"},
        {R"("mask_token_id": 18)", R"("mask_token_id": 131072)", "mask id outside the vocabulary"},
        {R"("dflash_config": {"block_size": 8)", R"("dflash_config": {"block_size": 16)", "block size"},
        {R"("conv_kernel_size": 2)", R"("conv_kernel_size": 3)", "convolution taps"},
        {R"("conv_group_size": 16)", R"("conv_group_size": 5)", "convolution groups"},
        {R"("selector_rank": 256)", R"("selector_rank": 128)", "selector rank"},
        {R"("selector_top_k": 16)", R"("selector_top_k": 8)", "selector top-k"},
        {R"("output_multiplier": 1.0)", R"("output_multiplier": 0.5)", "output multiplier"},
        {R"("projector_type": null)", R"("projector_type": "mlp")", "projector"},
        {R"("attention_mode": "gqa")", R"("attention_mode": "mla")", "attention mode"},
        {R"("has_embed_tokens": false)", R"("has_embed_tokens": true)", "own embeddings"},
        {R"("draft_vocab_size": 131072)", R"("draft_vocab_size": 32768)", "draft vocabulary"},
        {R"("rope_type": "default")", R"("rope_type": "yarn")", "scaled rope"},
        {R"("use_fope": false)", R"("use_fope": true)", "fope"},
        {R"("selector_rank": 256)", R"("selector_rank": 256, "new_field": 1)", "unknown dflash_config field"},
    };
    for (const auto& b : bad) CHECK(rejects(edit(b.from, b.to, kDflash2)), (std::string("DFlash2 refuses: ") + b.what).c_str());

    std::printf("test_nemotron_h_dflash_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
