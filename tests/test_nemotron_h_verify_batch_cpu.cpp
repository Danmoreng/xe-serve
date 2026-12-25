// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free checks for the NemotronH batched verify readback layout (src/nemotron_h_model.hpp):
//   - nh_topk_batch_layout sizes one topk_f32_stage1/2 pass over all verify rows from the idle verify
//     attention scratch (d_vmid_o_), with val/idx spans disjoint and inside the scratch.
//   - Rows/K/num_wg outside the verify contract fail closed (rows <= kMaxSlots, K in 1..64).
//   - A scratch smaller than 2 * rows * num_wg * K * 4 bytes is rejected instead of overflowing.
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_nemotron_h_verify_batch_cpu.cpp -o /tmp/t_nh_batch && /tmp/t_nh_batch
#include "nemotron_h_model.hpp"

#include <cstdio>
#include <functional>
#include <string>

using namespace xe2;

static int g_pass = 0, g_fail = 0;

static void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    } else {
        ++g_pass;
    }
}

static bool throws_layout(int rows, int K, int num_wg, size_t scratch) {
    try {
        (void)nh_topk_batch_layout(rows, K, num_wg, scratch);
        return false;
    } catch (const std::runtime_error&) {
        return true;
    }
}

int main() {
    // Shared split-attention/top-k scratch: kMaxSlots * num_heads(32) * 128 * head_dim(128) * 4 = 32 MiB.
    const size_t vmid_bytes = (size_t)NemotronHEngine::kMaxSlots * 32u * 128u * 128u * 4u;
    const auto full = nh_topk_batch_layout(8, 64, 128, vmid_bytes);
    check(full.num_wg == 128, "num_wg preserved");
    check(full.n_cand == 128 * 64, "n_cand = num_wg * K");
    check(full.part_val_off == 0, "partial values start at offset 0");
    check(full.part_idx_off == full.part_bytes, "partial indices follow values without overlap");
    check(full.part_bytes == (size_t)8 * 128 * 64 * sizeof(float), "val span = rows * num_wg * K * 4");
    check(full.part_bytes * 2u <= vmid_bytes, "8-row top-64 partials fit the verify attention scratch");
    const auto full16 = nh_topk_batch_layout(NemotronHEngine::kMaxSlots, 64, 128, vmid_bytes);
    check(full16.part_bytes * 2u <= vmid_bytes, "16-slot top-64 partials fit the shared split-attention scratch");

    const auto one = nh_topk_batch_layout(1, 8, 128, 8192);
    check(one.part_bytes == (size_t)128 * 8 * sizeof(float), "single-row small K span");
    check(one.part_bytes * 2u <= 8192, "small scratch fits");

    // Fail-closed bounds and scratch checks.
    check(throws_layout(0, 8, 128, vmid_bytes), "zero rows rejected");
    check(throws_layout(NemotronHEngine::kMaxSlots + 1, 8, 128, vmid_bytes), "rows above kMaxSlots rejected");
    check(throws_layout(1, 0, 128, vmid_bytes), "K == 0 rejected");
    check(throws_layout(1, 65, 128, vmid_bytes), "K > 64 rejected");
    check(throws_layout(1, 8, 0, vmid_bytes), "num_wg == 0 rejected");
    const size_t need = (size_t)2 * 128 * 8 * sizeof(float) * 2u;
    check(throws_layout(2, 8, 128, need - 1u), "scratch one byte short rejected");
    const auto exact_fit = nh_topk_batch_layout(2, 8, 128, need);
    check(exact_fit.part_idx_off + exact_fit.part_bytes == need, "exact scratch fits");

    std::printf("test_nemotron_h_verify_batch_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
