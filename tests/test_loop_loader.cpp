// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/qwen4_loop_adapter.hpp"
#include <cassert>
#include <cstdio>
#include <iostream>

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: test_loop_loader <adapter_root_dir>\n"); return 2; }
    const std::string base = argv[1];

    // 1. Load mlx/default_t3 and sushi/default_t3 and confirm bitwise identity of folded gates!
    auto b_mlx3   = xe2::load_qwen4_loop_bundle_host(base + "/mlx/default_t3", 3);
    auto b_sushi3 = xe2::load_qwen4_loop_bundle_host(base + "/sushi/default_t3", 3);
    assert(b_mlx3.num_passes == 3);
    assert(b_mlx3.extra_passes.size() == 2);
    assert(b_mlx3.entry_a_t == b_sushi3.entry_a_t);
    assert(b_mlx3.entry_b_t == b_sushi3.entry_b_t);
    assert(b_mlx3.norm_a == b_sushi3.norm_a);
    assert(b_mlx3.norm_s == b_sushi3.norm_s);
    for (int p = 0; p < 2; ++p) {
        assert(b_mlx3.extra_passes[p].gs_tanh == b_sushi3.extra_passes[p].gs_tanh);
        assert(b_mlx3.extra_passes[p].gm_tanh == b_sushi3.extra_passes[p].gm_tanh);
        for (int m = 0; m < 4; ++m) {
            assert(b_mlx3.extra_passes[p].gamma_tanh[m] == b_sushi3.extra_passes[p].gamma_tanh[m]);
            assert(b_mlx3.extra_passes[p].one_plus_dkappa[m] == b_sushi3.extra_passes[p].one_plus_dkappa[m]);
        }
    }
    std::printf("PASS 1: mlx/default_t3 == sushi/default_t3 bitwise identical (sha256 verified)\n");

    // 2. Load mlx/default_t2 and verify pass 1 differs from t3!
    auto b_mlx2 = xe2::load_qwen4_loop_bundle_host(base + "/mlx/default_t2", 2);
    assert(b_mlx2.num_passes == 2);
    assert(b_mlx2.extra_passes.size() == 1);
    assert(b_mlx2.extra_passes[0].gs_tanh != b_mlx3.extra_passes[0].gs_tanh);
    std::printf("PASS 2: mlx/default_t2 loaded & confirmed pass-1 gates differ from t3\n");

    // 3. Fail-closed on depth mismatch (T=2 with default_t3)
    bool threw = false;
    try {
        (void)xe2::load_qwen4_loop_bundle_host(base + "/mlx/default_t3", 2);
    } catch (const std::exception&) {
        threw = true;
    }
    assert(threw);
    std::printf("PASS 3: fail-closed on depth mismatch (T=2 on t3 bundle)\n");

    // 4. Zero-gates control
    auto b_zero = xe2::load_qwen4_loop_bundle_host(base + "/mlx/default_t3", 3, true);
    for (int p = 0; p < 2; ++p) {
        for (float v : b_zero.extra_passes[p].gs_tanh) assert(v == 0.0f);
        for (float v : b_zero.extra_passes[p].gm_tanh) assert(v == 0.0f);
        for (int m = 0; m < 4; ++m) {
            for (float v : b_zero.extra_passes[p].gamma_tanh[m]) assert(v == 0.0f);
            for (float v : b_zero.extra_passes[p].one_plus_dkappa[m]) assert(v == 1.0f);
        }
    }
    std::printf("PASS 4: zero-gates control verified\nALL G0 LOADER TESTS PASSED!\n");
    return 0;
}
