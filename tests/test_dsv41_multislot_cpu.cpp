// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/deepseek_v41_model.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

static int g_fail = 0;

static void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    }
}

template <class Fn>
static void check_throws(Fn&& fn, const char* msg) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    if (!threw) {
        std::fprintf(stderr, "[FAIL] expected throw: %s\n", msg);
        ++g_fail;
    }
}

static xe2::DeepseekV41Config make_v41_cfg() {
    xe2::DeepseekV41Config c;
    c.vocab = 129280;
    c.H = 5120;
    c.inter = 2304;
    c.n_layers = 40;
    c.n_heads = 64;
    c.head_dim = 512;
    c.rope_dim = 64;
    c.q_lora = 1280;
    c.o_lora = 1024;
    c.o_groups = 8;
    c.E = 384;
    c.top_k = 6;
    c.window = 128;
    c.compress_ratios.assign(40, 0);
    for (int l = 2; l <= 19; ++l) c.compress_ratios[(size_t)l] = 2;
    for (int l = 20; l <= 39; ++l) c.compress_ratios[(size_t)l] = 1;
    c.kv_src = {2, 8, 14, 20};
    c.idx_src = {2, 8, 14, 20, 24, 28, 32, 36};
    c.idx_heads = 32;
    c.idx_dim = 128;
    c.idx_topk = 512;
    c.cand_src = 20;
    c.cand_blocks = 2048;
    c.cand_bs = 8;
    c.hc = 4;
    c.sinkhorn = 20;
    c.engram_layers = {1, 14};
    c.engram_rows = {1000, 1000};
    c.engram_max_ngram = 4;
    c.engram_heads = 8;
    c.engram_dim = 256;
    c.dspark_n_layers = 3;
    c.dspark_block_size = 5;
    c.dspark_target_layers = {37, 38, 39};
    c.dspark_markov_rank = 256;
    c.dspark_E = 128;
    c.dspark_top_k = 3;
    return c;
}

int main() {
    // 1. Slot validation: accept valid 1..8 distinct sets, reject empty/dup/OOB/token-OOB/oversized.
    check(xe2::DeepseekV41Model::kMaxSlots == 8, "kMaxSlots must be 8");
    static_assert(xe2::DeepseekV41Model::kMaxSlots <= xe2::DeepseekV41Model::kMaxVerify);
    xe2::dsv41_validate_slot_steps({{0, 10, 5}}, 1, 129280);
    xe2::dsv41_validate_slot_steps({{3, 1, 12}, {0, 42, 99}, {2, 7, 1}, {1, 129279, 500}}, 4, 129280);
    xe2::dsv41_validate_slot_steps(
        {{0, 0, -1}, {1, 1, -1}, {2, 2, -1}, {3, 3, -1}, {4, 4, -1}, {5, 5, -1}, {6, 6, -1}, {7, 7, -1}},
        8, 129280);

    check_throws([] { xe2::dsv41_validate_slot_steps({}, 4, 129280); }, "empty active list");
    check_throws([] { xe2::dsv41_validate_slot_steps({{0, 1, 1}}, 0, 129280); }, "num_slots == 0");
    check_throws([] { xe2::dsv41_validate_slot_steps({{0, 1, 1}}, 9, 129280); }, "num_slots > kMaxSlots");
    check_throws([] { xe2::dsv41_validate_slot_steps({{4, 1, 1}}, 4, 129280); }, "slot == num_slots");
    check_throws([] { xe2::dsv41_validate_slot_steps({{-1, 1, 1}}, 4, 129280); }, "negative slot");
    check_throws([] { xe2::dsv41_validate_slot_steps({{1, 1, 1}, {1, 2, 2}}, 4, 129280); }, "duplicate slot");
    check_throws([] { xe2::dsv41_validate_slot_steps({{0, -1, 1}}, 4, 129280); }, "negative token");
    check_throws([] { xe2::dsv41_validate_slot_steps({{0, 129280, 1}}, 4, 129280); }, "token == vocab");
    check_throws([] {
        xe2::dsv41_validate_slot_steps({{0, 1, 1}, {1, 2, 1}, {2, 3, 1}}, 2, 129280);
    }, "batch larger than num_slots");

    // 2. Canonical chronological sliding-window ring indices (short, exact fill, wrapped).
    std::vector<int32_t> iw(128, 0);
    xe2::dsv41_slot_win_indices(0, 128, iw.data());
    check(iw[0] == 0 && iw[1] == -1 && iw[127] == -1, "win_indices pos=0");

    xe2::dsv41_slot_win_indices(5, 128, iw.data());
    bool ok5 = true;
    for (int i = 0; i <= 5; ++i) ok5 = ok5 && (iw[(size_t)i] == i);
    for (int i = 6; i < 128; ++i) ok5 = ok5 && (iw[(size_t)i] == -1);
    check(ok5, "win_indices pos=5");

    xe2::dsv41_slot_win_indices(127, 128, iw.data());
    bool ok127 = true;
    for (int i = 0; i < 128; ++i) ok127 = ok127 && (iw[(size_t)i] == i);
    check(ok127, "win_indices pos=127");

    xe2::dsv41_slot_win_indices(130, 128, iw.data());
    bool ok130 = true;
    for (int i = 0; i < 128; ++i) ok130 = ok130 && (iw[(size_t)i] == (3 + i) % 128);
    check(ok130, "win_indices pos=130 wrap");

    check_throws([&] { xe2::dsv41_slot_win_indices(-1, 128, iw.data()); }, "negative slot_pos");
    check_throws([&] { xe2::dsv41_slot_win_indices(0, 0, iw.data()); }, "zero window");

    // 3. Per-slot KV byte accounting and scratch bound coverage across C = 1..8.
    const auto cfg = make_v41_cfg();
    const uint64_t kv_4k = xe2::dsv41_slot_kv_bytes(cfg, 4096, 0, cfg.n_layers);
    // 40 * 128 * 512 * 2 = 5 MiB win_kv
    // (3 * 2048 + 4096) * 512 * 2 = 10 MiB cmp_kv
    // (3 * 2048 + 4096) * 128 * 2 = 2.5 MiB idx_k
    // 3 * 2 * 2 * 512 * 4 = 24 KiB c_state_kv/sc
    const uint64_t exp_4k = (40ULL * 128ULL * 512ULL * 2ULL) +
                            (10240ULL * 512ULL * 2ULL) +
                            (10240ULL * 128ULL * 2ULL) +
                            (3ULL * 2ULL * 2ULL * 512ULL * 4ULL);
    check(kv_4k == exp_4k, "4K per-slot KV byte formula exact match");
    const uint64_t kv_64k = xe2::dsv41_slot_kv_bytes(cfg, 65536, 0, cfg.n_layers);
    check(kv_64k < (210ULL << 20), "64K per-slot KV stays compact (< 210 MiB)");

    xe2::DsScratchParams sp1;
    sp1.cfg = &cfg;
    sp1.max_top_k = cfg.top_k;
    sp1.max_experts = cfg.E;
    sp1.exl3_moe = true;
    sp1.has_engram = true;
    sp1.use_bcs = true;
    sp1.rows = 1;
    sp1.ctx_end = 65536;
    xe2::DsScratchParams sp8 = sp1;
    sp8.rows = 8;
    const uint64_t b1 = xe2::ds_scratch_bound_bytes(sp1);
    const uint64_t b8 = xe2::ds_scratch_bound_bytes(sp8);
    const uint64_t hr = xe2::ds_scratch_headroom_bytes(sp1, xe2::DeepseekV41Model::kMaxVerify);
    check(b8 > b1, "8-slot scratch bound exceeds 1-slot bound");
    check(hr >= b8, "verify headroom covers 8-slot batched decode");

    if (g_fail) {
        std::fprintf(stderr, "test_dsv41_multislot_cpu FAILED (%d)\n", g_fail);
        return 1;
    }
    std::printf("[PASS] test_dsv41_multislot_cpu (kv_4k=%.2f MiB, kv_64k=%.2f MiB, headroom=%.1f MiB)\n",
                kv_4k / 1048576.0, kv_64k / 1048576.0, hr / 1048576.0);
    return 0;
}
