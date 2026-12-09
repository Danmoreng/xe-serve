// GPU-free test of the NemotronH config parser (src/nemotron_h_config.hpp).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_nemotron_h_config_cpu.cpp -o /tmp/t_nh_cfg && /tmp/t_nh_cfg [model_dir]
//
// With a model directory argument (or XE_NEMOTRON_H_DIR set) the test also parses that checkpoint's config.json.
// What a failure means: a config that changes the math would load silently, or the published config would be refused.
#include "../src/nemotron_h_config.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>

static int g_checks = 0, g_failed = 0;
#define CHECK(cond, ...) do { ++g_checks; if (!(cond)) { ++g_failed; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

// Field values of the public NVIDIA-Nemotron-3.5-Lightning-30B-A3B config.json (BF16 release).
static const char* kBase = R"({
  "architectures": ["NemotronHForCausalLM"], "attention_bias": false, "attention_dropout": 0.0, "bos_token_id": 1,
  "chunk_size": 128, "conv_kernel": 4, "dtype": "bfloat16", "eos_token_id": [2, 11], "expand": 2, "head_dim": 128,
  "hidden_dropout": 0.0, "hidden_size": 2688, "initializer_range": 0.02, "intermediate_size": 1856,
  "layer_norm_epsilon": 1e-05,
  "layers_block_type": ["mamba","moe","mamba","moe","mamba","attention","moe","mamba","moe","mamba","moe","mamba",
    "attention","moe","mamba","moe","mamba","moe","mamba","attention","moe","mamba","moe","mamba","moe","mamba",
    "attention","moe","mamba","moe","mamba","moe","mamba","attention","moe","mamba","moe","mamba","moe","mamba","moe",
    "mamba","attention","moe","mamba","moe","mamba","moe","mamba","moe","mamba","moe"],
  "mamba_head_dim": 64, "mamba_hidden_act": "silu", "mamba_num_heads": 64, "mamba_proj_bias": false,
  "mamba_ssm_cache_dtype": "float32", "max_position_embeddings": 262144, "mlp_bias": false, "mlp_hidden_act": "relu2",
  "model_type": "nemotron_h", "moe_intermediate_size": 1856, "moe_latent_size": null,
  "moe_shared_expert_intermediate_size": 3712, "moe_shared_expert_overlap": true,
  "mtp_layers_block_type": ["attention", "moe"], "n_group": 1, "n_groups": 8, "n_routed_experts": 128,
  "n_shared_experts": 1, "norm_eps": 1e-05, "norm_topk_prob": true, "num_attention_heads": 32,
  "num_experts_per_tok": 6, "num_hidden_layers": 52, "num_key_value_heads": 2, "num_logits_to_keep": 1,
  "num_nextn_predict_layers": 1, "pad_token_id": 0, "partial_rotary_factor": 1.0, "rescale_prenorm_residual": true,
  "residual_in_fp32": false, "rope_theta": 10000, "routed_scaling_factor": 2.5, "sliding_window": null,
  "ssm_state_size": 128, "tie_word_embeddings": false, "time_step_floor": 0.0001, "time_step_max": 0.1,
  "time_step_min": 0.001, "topk_group": 1, "transformers_version": "4.57.6", "use_bias": false, "use_cache": true,
  "use_conv_bias": true, "use_mamba_kernels": true, "vocab_size": 131072
})";

static const char* kGptq = R"("quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 64, "sym": true,
  "desc_act": false, "damp_percent": 0.01, "lm_head_quantized": false,
  "modules_to_not_convert": ["backbone.embeddings", "lm_head"]}, )";

static std::string replace_once(std::string s, const std::string& from, const std::string& to) {
    const size_t p = s.find(from);
    if (p == std::string::npos) { std::printf("test bug: '%s' not in base config\n", from.c_str()); std::exit(2); }
    return s.replace(p, from.size(), to);
}

static std::string with_gptq(std::string s, const std::string& from = "", const std::string& to = "") {
    std::string q = kGptq;
    if (!from.empty()) q = replace_once(q, from, to);
    return replace_once(s, "\"architectures\"", q + "\"architectures\"");
}

static xe2::NemotronHConfig parse(const std::string& txt) { return xe2::parse_nemotron_h_config(JsonParser::parse(txt)); }

// Returns the exception text, or "" when parsing succeeded.
static std::string error_of(const std::string& txt) {
    try { (void)parse(txt); } catch (const std::exception& e) { return e.what(); }
    return "";
}

static void expect_reject(const std::string& txt, const char* needle, const char* what) {
    const std::string e = error_of(txt);
    CHECK(!e.empty() && e.find(needle) != std::string::npos && e.find("fail-closed") != std::string::npos,
          "%s: expected rejection containing '%s', got '%s'", what, needle, e.c_str());
}

int main(int argc, char** argv) {
    using namespace xe2;
    const std::string base = kBase;

    // 1. The published config parses to the published geometry.
    {
        const NemotronHConfig c = parse(base);
        CHECK(c.hidden_size == 2688 && c.num_layers == 52 && c.vocab_size == 131072, "dims");
        CHECK(c.count(NemotronHLayer::Mamba) == 23 && c.count(NemotronHLayer::Moe) == 23 &&
              c.count(NemotronHLayer::Attention) == 6, "schedule counts %d %d %d", c.count(NemotronHLayer::Mamba),
              c.count(NemotronHLayer::Moe), c.count(NemotronHLayer::Attention));
        CHECK(c.layers[0] == NemotronHLayer::Mamba && c.layers[5] == NemotronHLayer::Attention &&
              c.layers[51] == NemotronHLayer::Moe, "schedule order");
        // in_proj width 10304 and conv width 6144 are the tensor shapes of the published checkpoint.
        CHECK(c.mamba_inner() == 4096 && c.mamba_conv_dim() == 6144 && c.mamba_in_proj_n() == 10304,
              "mamba widths %d %d %d", c.mamba_inner(), c.mamba_conv_dim(), c.mamba_in_proj_n());
        CHECK(c.q_dim() == 4096 && c.kv_dim() == 256, "attention widths");
        CHECK(c.n_routed_experts == 128 && c.top_k == 6 && c.moe_intermediate_size == 1856 &&
              c.shared_intermediate_size == 3712, "moe dims");
        CHECK(c.routed_scaling_factor == 2.5f && c.norm_topk_prob, "router rules");
        CHECK(c.num_mtp_layers == 1 && c.quant == NemotronHQuant::None, "mtp / quant");
        CHECK(c.time_step_limit_min == 0.0f && std::isinf(c.time_step_limit_max), "time_step_limit default (0, inf)");
        CHECK(std::fabs(c.norm_eps - 1e-5f) < 1e-12f, "eps");
    }

    // 2. GPTQ W4 symmetric g64 is a declared format; every other GPTQ variant is refused.
    {
        const NemotronHConfig c = parse(with_gptq(base));
        CHECK(c.quant == NemotronHQuant::GptqW4Sym && c.quant_group_size == 64, "gptq parse");
        expect_reject(with_gptq(base, "\"sym\": true", "\"sym\": false"), "asymmetric", "gptq asym");
        expect_reject(with_gptq(base, "\"desc_act\": false", "\"desc_act\": true"), "desc_act", "gptq desc_act");
        expect_reject(with_gptq(base, "\"bits\": 4", "\"bits\": 8"), "bits", "gptq 8-bit");
        expect_reject(with_gptq(base, "\"group_size\": 64", "\"group_size\": 128"), "group_size", "g128 does not divide 1856");
        expect_reject(with_gptq(base, "\"quant_method\": \"gptq\"", "\"quant_method\": \"awq\""), "awq", "awq");
        expect_reject(with_gptq(base, "\"lm_head_quantized\": false", "\"lm_head_quantized\": true"), "lm_head", "q head");
        expect_reject(with_gptq(base, "\"backbone.embeddings\", ", ""), "modules_to_not_convert", "not_convert list");
        expect_reject(with_gptq(base, "\"damp_percent\"", "\"checkpoint_format\": \"gptq_v2\", \"damp_percent\""),
                      "checkpoint_format", "unknown quant field");
    }

    // 3. Unknown keys and keys whose other values change the math are refused by name.
    expect_reject(replace_once(base, "\"use_cache\": true", "\"use_cache\": true, \"attn_logit_softcapping\": 30"),
                  "attn_logit_softcapping", "unknown key");
    expect_reject(replace_once(base, "\"model_type\": \"nemotron_h\"", "\"model_type\": \"nemotron\""), "model_type", "type");
    expect_reject(replace_once(base, "\"mlp_hidden_act\": \"relu2\"", "\"mlp_hidden_act\": \"silu\""), "mlp_hidden_act", "act");
    expect_reject(replace_once(base, "\"mamba_hidden_act\": \"silu\"", "\"mamba_hidden_act\": \"gelu\""), "mamba_hidden_act", "mact");
    expect_reject(replace_once(base, "\"n_group\": 1", "\"n_group\": 8"), "n_group", "grouped routing");
    expect_reject(replace_once(base, "\"moe_latent_size\": null", "\"moe_latent_size\": 1024"), "moe_latent_size", "latent moe");
    expect_reject(replace_once(base, "\"sliding_window\": null", "\"sliding_window\": 4096"), "sliding_window", "swa");
    expect_reject(replace_once(base, "\"residual_in_fp32\": false", "\"residual_in_fp32\": true"), "residual_in_fp32", "fp32 res");
    expect_reject(replace_once(base, "\"tie_word_embeddings\": false", "\"tie_word_embeddings\": true"), "tie_word", "tied");
    expect_reject(replace_once(base, "\"attention_bias\": false", "\"attention_bias\": true"), "attention_bias", "bias");
    expect_reject(replace_once(base, "\"use_conv_bias\": true", "\"use_conv_bias\": false"), "use_conv_bias", "conv bias");
    expect_reject(replace_once(base, "\"mamba_ssm_cache_dtype\": \"float32\"", "\"mamba_ssm_cache_dtype\": \"bfloat16\""),
                  "mamba_ssm_cache_dtype", "ssm cache dtype");
    expect_reject(replace_once(base, "\"n_shared_experts\": 1", "\"n_shared_experts\": 2"), "n_shared_experts", "shared x2");
    expect_reject(replace_once(base, "\"use_cache\": true", "\"use_cache\": true, \"rope_scaling\": {\"type\": \"yarn\"}"),
                  "rope_scaling", "rope scaling");
    expect_reject(replace_once(base, "\"use_cache\": true", "\"use_cache\": true, \"time_step_limit\": [0.1, 0.01]"),
                  "time_step_limit", "bad dt limit");
    {
        const NemotronHConfig c = parse(replace_once(base, "\"use_cache\": true", "\"use_cache\": true, \"time_step_limit\": [0.0, 0.5]"));
        CHECK(c.time_step_limit_min == 0.0f && c.time_step_limit_max == 0.5f, "explicit dt limit");
    }

    // 4. Shape and schedule mismatches.
    expect_reject(replace_once(base, "\"num_hidden_layers\": 52", "\"num_hidden_layers\": 51"), "num_hidden_layers", "len");
    expect_reject(replace_once(base, "[\"mamba\",\"moe\",\"mamba\",\"moe\"", "[\"mamba\",\"mlp\",\"mamba\",\"moe\""), "mlp", "dense");
    expect_reject(replace_once(base, "\"n_groups\": 8", "\"n_groups\": 7"), "n_groups", "heads % groups");
    expect_reject(replace_once(base, "\"num_key_value_heads\": 2", "\"num_key_value_heads\": 3"), "num_key_value_heads", "gqa");
    expect_reject(replace_once(base, "\"num_experts_per_tok\": 6", "\"num_experts_per_tok\": 129"), "num_experts_per_tok", "top_k");
    expect_reject(replace_once(base, "\"chunk_size\": 128", "\"chunk_size\": 96"), "chunk_size", "chunk pow2");
    expect_reject(replace_once(base, "\"norm_eps\": 1e-05", "\"norm_eps\": 1e-06"), "disagree", "eps mismatch");
    expect_reject(replace_once(base, "\"hidden_size\": 2688", "\"hidden_size\": 2688.5"), "integer", "non-int");
    expect_reject(replace_once(base, "\"num_nextn_predict_layers\": 1", "\"num_nextn_predict_layers\": 2"), "num_nextn", "mtp 2");
    expect_reject(replace_once(base, "\"mtp_layers_block_type\": [\"attention\", \"moe\"]", "\"mtp_layers_block_type\": [\"moe\"]"),
                  "mtp_layers_block_type", "mtp types");
    expect_reject(replace_once(base, "\"architectures\": [\"NemotronHForCausalLM\"]", "\"architectures\": [\"NemotronHForSequenceClassification\"]"),
                  "architectures", "arch");

    // 5. hybrid_override_pattern (older configs) must agree with layers_block_type when both are present.
    {
        const std::string pat = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";
        const NemotronHConfig c = parse(replace_once(base, "\"use_cache\": true", "\"use_cache\": true, \"hybrid_override_pattern\": \"" + pat + "\""));
        CHECK(c.num_layers == 52, "pattern agrees");
        std::string bad = pat;
        bad[1] = 'M';
        expect_reject(replace_once(base, "\"use_cache\": true", "\"use_cache\": true, \"hybrid_override_pattern\": \"" + bad + "\""),
                      "disagrees", "pattern mismatch");
    }

    // 6. Optional: a real checkpoint's config.json.
    const char* dir = argc > 1 ? argv[1] : std::getenv("XE_NEMOTRON_H_DIR");
    if (dir && *dir) {
        std::ifstream in(std::string(dir) + "/config.json");
        CHECK((bool)in, "cannot open %s/config.json", dir);
        if (in) {
            const std::string txt((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            const std::string e = error_of(txt);
            CHECK(e.empty(), "real config rejected: %s", e.c_str());
            if (e.empty()) {
                const NemotronHConfig c = parse(txt);
                std::printf("real config: %d layers (%d mamba, %d moe, %d attention), quant=%s g%d, mtp_layers=%d\n",
                            c.num_layers, c.count(NemotronHLayer::Mamba), c.count(NemotronHLayer::Moe),
                            c.count(NemotronHLayer::Attention), c.quant == NemotronHQuant::None        ? "none"
                            : c.quant == NemotronHQuant::GptqW4Sym ? "gptq_w4_sym"
                                                                    : "gptq_sym4_g64",
                            c.quant_group_size, c.num_mtp_layers);
            }
        }
    } else {
        std::printf("real config: skipped (pass a model dir or set XE_NEMOTRON_H_DIR)\n");
    }

    std::printf("%s: %d checks, %d failed\n", g_failed ? "FAIL" : "PASS", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
