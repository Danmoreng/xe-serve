// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free test of the Qwen4 MLP geometry (src/qwen4_mlp_geometry.hpp) for a dense checkpoint (no experts): config parsing,
// the tensor names the loader reads, the --tp width contract, and the width of the activation staging buffers.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc -o test_qwen4_dense_mlp_cpu tests/test_qwen4_dense_mlp_cpu.cpp && ./test_qwen4_dense_mlp_cpu
//
// What a failure means: a dense checkpoint is rejected at load, reads expert tensors that do not exist, splits an MLP width
// that a --tp rank cannot rotate, or stages down_proj inputs in a buffer narrower than the MLP (device memory overrun).
#include "../src/qwen4_mlp_geometry.hpp"

#include <cstdio>

static int g_checks = 0, g_failed = 0;
#define CHECK(cond, ...) do { ++g_checks; if (!(cond)) { ++g_failed; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static xe2::Q4MlpGeometry parse(const char* json) { return xe2::q4_parse_mlp_geometry(JsonParser::parse(std::string(json))); }

int main() {
    using namespace xe2;
    // 1. A config without experts is dense and takes its width from intermediate_size. Expert fields left over are ignored.
    for (const char* json : {R"({"intermediate_size": 17408})",
                             R"({"num_experts": 0, "intermediate_size": 17408, "moe_intermediate_size": 512})",
                             R"({"num_experts": null, "intermediate_size": 17408})"}) {
        const auto g = parse(json);
        CHECK(g.dense() && g.num_experts == 0 && g.top_k == 0 && g.expert_intermediate == 0 && g.shared_intermediate == 17408,
              "dense parse of %s: E=%d k=%d Ie=%d Is=%d", json, g.num_experts, g.top_k, g.expert_intermediate, g.shared_intermediate);
    }
    // 2. Without experts and without intermediate_size there is no MLP width to guess.
    bool threw = false;
    try { parse(R"({"num_experts": 0})"); } catch (const std::exception&) { threw = true; }
    CHECK(threw, "dense config without intermediate_size must fail");
    // 3. The MoE fields are read as before.
    const auto moe = parse(R"({"num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
                               "shared_expert_intermediate_size": 512, "intermediate_size": 9999})");
    CHECK(!moe.dense() && moe.num_experts == 256 && moe.top_k == 8 && moe.expert_intermediate == 512 && moe.shared_intermediate == 512,
          "MoE parse");

    // 4. Loader tensor names: dense reads mlp.{gate,up,down}_proj, MoE reads the shared expert.
    const auto dense = parse(R"({"intermediate_size": 17408})");
    CHECK(q4_mlp_proj_prefix(dense, "model.language_model.layers.3") == "model.language_model.layers.3.mlp", "dense prefix");
    CHECK(q4_mlp_proj_prefix(moe, "mtp.layers.0") == "mtp.layers.0.mlp.shared_expert", "MoE prefix");

    // 5. Width contracts. A dense config must pass without any expert check; --tp needs 128-wide slices per rank.
    CHECK(q4_mlp_geometry_errors(dense, 1).empty(), "dense 17408 on one GPU");
    CHECK(q4_mlp_geometry_errors(dense, 2).empty(), "dense 17408 on --tp 2 (8704 per rank)");
    CHECK(q4_mlp_geometry_errors(parse(R"({"intermediate_size": 17280})"), 1).empty(), "17280 = 135 * 128 on one GPU");
    CHECK(q4_mlp_geometry_errors(parse(R"({"intermediate_size": 17280})"), 2).size() == 1, "17280 cannot split in two 128-wide halves");
    CHECK(q4_mlp_geometry_errors(parse(R"({"intermediate_size": 17400})"), 1).size() == 1, "width not a multiple of 128");
    CHECK(q4_mlp_geometry_errors(parse(R"({"intermediate_size": 0})"), 1).size() == 1, "zero width");
    CHECK(q4_mlp_geometry_errors(moe, 1).empty() && q4_mlp_geometry_errors(moe, 2).empty(), "reference MoE geometry");
    CHECK(q4_mlp_geometry_errors({1024, 8, 512, 512}, 1).size() == 1, "too many experts");
    CHECK(q4_mlp_geometry_errors({256, 20, 512, 512}, 1).size() == 1, "top_k above 16");
    CHECK(q4_mlp_geometry_errors({256, 8, 384, 512}, 1).empty(), "384-wide expert on one GPU");
    CHECK(q4_mlp_geometry_errors({256, 8, 384, 512}, 2).size() == 1, "384-wide expert cannot split in two");

    // 6. Activation staging width: a dense down_proj reads [M, I], wider than the HC, GDN and attention inputs
    //    (H = 2048: hc_dim 8192). An MoE's MLP never widens it.
    CHECK(q4_max_linear_k(dense, 2048, 8192, 4096, 3072) == 17408, "dense I is the widest linear input");
    CHECK(q4_max_linear_k(parse(R"({"intermediate_size": 4096})"), 2048, 8192, 4096, 3072) == 8192, "narrow dense MLP");
    CHECK(q4_max_linear_k(moe, 2048, 8192, 4096, 3072) == 8192, "MoE keeps the previous width");

    std::printf("%s: %d checks, %d failed\n", g_failed ? "FAIL" : "PASS", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
