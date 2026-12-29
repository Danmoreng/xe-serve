// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/qwen4_ep.hpp"

#include <array>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace xe2;

template <typename Fn>
static bool throws_runtime(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::runtime_error&) {
        return true;
    }
}

static void test_sharding_exact_50_50(int E) {
    const int c0 = q4_ep_local_count(E, 0, 2);
    const int c1 = q4_ep_local_count(E, 1, 2);
    assert(c0 == E / 2);
    assert(c1 == E / 2);
    assert(c0 + c1 == E);

    std::vector<int> seen0(c0, 0), seen1(c1, 0);
    for (int e = 0; e < E; ++e) {
        const bool o0 = q4_ep_owns(e, 0, 2);
        const bool o1 = q4_ep_owns(e, 1, 2);
        assert(o0 != o1);  // strictly disjoint partition covering all E experts
        const int l0 = q4_ep_map_expert_id(e, 0, 2);
        const int l1 = q4_ep_map_expert_id(e, 1, 2);
        if (o0) {
            assert(l0 >= 0 && l0 < c0);
            assert(l1 == -1);
            ++seen0[(size_t)l0];
        } else {
            assert(l1 >= 0 && l1 < c1);
            assert(l0 == -1);
            ++seen1[(size_t)l1];
        }
    }
    for (int v : seen0) assert(v == 1);
    for (int v : seen1) assert(v == 1);

    // Out-of-range / sentinel expert IDs never map to any owned local expert.
    assert(!q4_ep_owns(-1, 0, 2));
    assert(!q4_ep_owns(-1, 1, 2));
    assert(q4_ep_map_expert_id(-1, 0, 2) == -1);
    assert(q4_ep_map_expert_id(-1, 1, 2) == -1);
}

static void test_row_exchange_and_p2p_parsing() {
    assert(q4_ep_use_row_exch(1, 8));
    assert(q4_ep_use_row_exch(16, 8));
    assert(q4_ep_use_row_exch(16, 16));
    assert(!q4_ep_use_row_exch(0, 8));
    assert(!q4_ep_use_row_exch(17, 8));
    assert(!q4_ep_use_row_exch(32, 8));
    assert(!q4_ep_use_row_exch(1, 0));
    assert(!q4_ep_use_row_exch(1, 17));

    assert(!q4_ep_no_p2p(nullptr, nullptr));
    assert(!q4_ep_no_p2p("", ""));
    assert(!q4_ep_no_p2p("0", "0"));
    assert(q4_ep_no_p2p("1", nullptr));
    assert(q4_ep_no_p2p(nullptr, "1"));
    assert(q4_ep_no_p2p("0", "1"));
    assert(q4_ep_no_p2p("1", "0"));
    assert(throws_runtime([]() { (void)q4_ep_no_p2p("true", nullptr); }));
    assert(throws_runtime([]() { (void)q4_ep_no_p2p(nullptr, "2"); }));
}

static void test_geometry_validation() {
    Q4MlpGeometry q4_35b{};
    q4_35b.num_experts = 256;
    q4_35b.expert_intermediate = 512;
    assert(q4_ep_geometry_errors(q4_35b, 2, 2048, 256).empty());
    assert(q4_ep_geometry_errors(q4_35b, 4, 2048, 256).empty());
    assert(q4_ep_geometry_errors(q4_35b, 1, 2048, 256).empty());

    Q4MlpGeometry q38_180b{};
    q38_180b.num_experts = 512;
    q38_180b.expert_intermediate = 640;
    assert(q4_ep_geometry_errors(q38_180b, 2, 2560, 320).empty());
    assert(q4_ep_geometry_errors(q38_180b, 4, 2560, 320).empty());

    // Fail-closed cases: ep=3/5, dense, indivisible expert count, bad hidden size, bad hc_lowrank.
    assert(!q4_ep_geometry_errors(q38_180b, 3, 2560, 320).empty());
    assert(!q4_ep_geometry_errors(q38_180b, 5, 2560, 320).empty());
    Q4MlpGeometry dense{};
    dense.num_experts = 0;
    dense.shared_intermediate = 17408;
    assert(!q4_ep_geometry_errors(dense, 2, 2048, 256).empty());
    assert(!q4_ep_geometry_errors(dense, 4, 2048, 256).empty());
    Q4MlpGeometry odd{};
    odd.num_experts = 255;
    assert(!q4_ep_geometry_errors(odd, 2, 2048, 256).empty());
    Q4MlpGeometry not_div4{};
    not_div4.num_experts = 254;
    assert(q4_ep_geometry_errors(not_div4, 2, 2048, 256).empty());
    assert(!q4_ep_geometry_errors(not_div4, 4, 2048, 256).empty());
    assert(!q4_ep_geometry_errors(q38_180b, 2, 2500, 320).empty());
    assert(!q4_ep_geometry_errors(q38_180b, 2, 2560, 128).empty());
}

static void test_pp_mtp_eligibility() {
    // Only final PP stage (pp_back == true) hosts MTP when not --no-mtp (both PP and EP=2).
    assert(q4_pp_mtp_stage_ok(/*pp_back=*/true, /*ep_active=*/false, /*no_mtp=*/false));
    assert(!q4_pp_mtp_stage_ok(/*pp_back=*/false, /*ep_active=*/false, /*no_mtp=*/false));
    assert(q4_pp_mtp_stage_ok(/*pp_back=*/true, /*ep_active=*/true, /*no_mtp=*/false));
    assert(!q4_pp_mtp_stage_ok(/*pp_back=*/false, /*ep_active=*/true, /*no_mtp=*/false));
    assert(!q4_pp_mtp_stage_ok(/*pp_back=*/true, /*ep_active=*/false, /*no_mtp=*/true));
    assert(!q4_pp_mtp_stage_ok(/*pp_back=*/true, /*ep_active=*/true, /*no_mtp=*/true));

    // Stage 0 always needs host embed_tokens; final PP stage and EP=2 ranks need it iff MTP is active; middle stages never.
    assert(q4_pp_embed_load_needed(true, false, false, false, false, 0));
    assert(!q4_pp_embed_load_needed(true, false, false, false, false, 1));
    assert(!q4_pp_embed_load_needed(false, false, false, false, true, 0));
    assert(q4_pp_embed_load_needed(false, true, false, false, true, 0));
    assert(!q4_pp_embed_load_needed(false, true, false, false, false, 0));
    assert(!q4_pp_embed_load_needed(false, true, false, true, true, 0));
    assert(q4_pp_embed_load_needed(false, true, true, false, true, 0));
    assert(!q4_pp_embed_load_needed(false, true, true, true, true, 0));
}

static void test_slot_bytes() {
    const size_t b_35b = q4_ep_slot_bytes(1024, 2048, 8);
    assert(b_35b >= (size_t)1024 * 2048 * sizeof(float));
    assert(b_35b >= (size_t)kQ4EpRowExchMaxM * 8 * 2048 * sizeof(uint16_t));

    const size_t b_180b = q4_ep_slot_bytes(1024, 2560, 10);
    assert(b_180b >= (size_t)1024 * 2560 * sizeof(float));
    assert(b_180b >= (size_t)kQ4EpRowExchMaxM * 10 * 2560 * sizeof(uint16_t));

    assert(throws_runtime([]() { (void)q4_ep_slot_bytes(0, 2048, 8); }));
    assert(throws_runtime([]() { (void)q4_ep_slot_bytes(1024, 0, 8); }));
    assert(throws_runtime([]() { (void)q4_ep_slot_bytes(1024, -2048, 8); }));
    assert(throws_runtime([]() { (void)q4_ep_slot_bytes(1024, 2048, 0); }));
    assert(throws_runtime([]() { (void)q4_ep_slot_bytes(1024, 2048, 17); }));
}

static void test_parallel_rank_load_contract() {
    assert(!q4_ep_no_parallel_load(nullptr));
    assert(!q4_ep_no_parallel_load(""));
    assert(!q4_ep_no_parallel_load("0"));
    assert(q4_ep_no_parallel_load("1"));
    assert(throws_runtime([]() { (void)q4_ep_no_parallel_load("true"); }));
    assert(throws_runtime([]() { (void)q4_ep_no_parallel_load("2"); }));

    const Q4EpRankLoadPlan par = q4_ep_rank_load_plan(2, nullptr);
    assert(par.parallel && par.shared_metadata && par.rank0_first);
    const Q4EpRankLoadPlan par4 = q4_ep_rank_load_plan(4, nullptr);
    assert(par4.parallel && par4.shared_metadata && par4.rank0_first);
    const Q4EpRankLoadPlan ser = q4_ep_rank_load_plan(2, "1");
    assert(!ser.parallel && ser.shared_metadata && ser.rank0_first);
    const Q4EpRankLoadPlan ser4 = q4_ep_rank_load_plan(4, "1");
    assert(!ser4.parallel && ser4.shared_metadata && ser4.rank0_first);
    const Q4EpRankLoadPlan one = q4_ep_rank_load_plan(1, nullptr);
    assert(!one.parallel && !one.shared_metadata && !one.rank0_first);
    assert(throws_runtime([]() { (void)q4_ep_rank_load_plan(3, nullptr); }));
    assert(throws_runtime([]() { (void)q4_ep_rank_load_plan(5, nullptr); }));
    assert(throws_runtime([]() { q4_ep_run_rank_loads(2, true, {}); }));
    assert(throws_runtime([]() { q4_ep_run_rank_loads(4, true, {}); }));

    std::vector<int> serial_order;
    q4_ep_run_rank_loads(2, false, [&](int rank) { serial_order.push_back(rank); });
    assert((serial_order == std::vector<int>{0, 1}));

    std::vector<int> serial_order4;
    q4_ep_run_rank_loads(4, false, [&](int rank) { serial_order4.push_back(rank); });
    assert((serial_order4 == std::vector<int>{0, 1, 2, 3}));

    std::atomic<int> entered{0};
    std::atomic<int> active{0};
    std::atomic<int> max_active{0};
    std::array<int, 2> parallel_seen{0, 0};
    q4_ep_run_rank_loads(2, true, [&](int rank) {
        const int cur = active.fetch_add(1) + 1;
        int prev = max_active.load();
        while (prev < cur && !max_active.compare_exchange_weak(prev, cur)) {}
        entered.fetch_add(1);
        while (entered.load() < 2) std::this_thread::yield();
        parallel_seen[(size_t)rank] = 1;
        active.fetch_sub(1);
    });
    assert(max_active.load() == 2);
    assert(parallel_seen[0] == 1 && parallel_seen[1] == 1);

    std::atomic<int> entered4{0};
    std::atomic<int> active4{0};
    std::atomic<int> max_active4{0};
    std::array<int, 4> parallel_seen4{0, 0, 0, 0};
    q4_ep_run_rank_loads(4, true, [&](int rank) {
        const int cur = active4.fetch_add(1) + 1;
        int prev = max_active4.load();
        while (prev < cur && !max_active4.compare_exchange_weak(prev, cur)) {}
        entered4.fetch_add(1);
        while (entered4.load() < 4) std::this_thread::yield();
        parallel_seen4[(size_t)rank] = 1;
        active4.fetch_sub(1);
    });
    assert(max_active4.load() == 4);
    assert(parallel_seen4[0] == 1 && parallel_seen4[1] == 1 && parallel_seen4[2] == 1 && parallel_seen4[3] == 1);

    bool rank0_done = false;
    bool rank1_done = false;
    assert(throws_runtime([&]() {
        q4_ep_run_rank_loads(2, true, [&](int rank) {
            if (rank == 0) rank0_done = true;
            if (rank == 1) {
                rank1_done = true;
                throw std::runtime_error("rank1 failure");
            }
        });
    }));
    assert(rank0_done && rank1_done);

    std::array<std::atomic<int>, 4> done4{};
    assert(throws_runtime([&]() {
        q4_ep_run_rank_loads(4, true, [&](int rank) {
            done4[(size_t)rank].store(1);
            if (rank == 2) throw std::runtime_error("rank2 failure");
        });
    }));
    for (int r = 0; r < 4; ++r) assert(done4[(size_t)r].load() == 1);

    bool rank1_still_done = false;
    assert(throws_runtime([&]() {
        q4_ep_run_rank_loads(2, true, [&](int rank) {
            if (rank == 0) throw std::runtime_error("rank0 failure");
            rank1_still_done = true;
        });
    }));
    assert(rank1_still_done);

    int ep1_calls = 0;
    q4_ep_run_rank_loads(1, true, [&](int rank) {
        assert(rank == 0);
        ++ep1_calls;
    });
    assert(ep1_calls == 1);
    assert(throws_runtime([]() { q4_ep_run_rank_loads(3, true, [](int) {}); }));
    assert(throws_runtime([]() { q4_ep_run_rank_loads(0, true, [](int) {}); }));
}

static void test_shared_store_contract() {
    assert(!q4_ep_no_shared_store(nullptr));
    assert(!q4_ep_no_shared_store(""));
    assert(!q4_ep_no_shared_store("0"));
    assert(q4_ep_no_shared_store("1"));
    assert(throws_runtime([]() { (void)q4_ep_no_shared_store("true"); }));
    assert(throws_runtime([]() { (void)q4_ep_no_shared_store("2"); }));

    assert(!q4_ep_use_shared_store(1, nullptr));
    assert(q4_ep_use_shared_store(2, nullptr));
    assert(q4_ep_use_shared_store(4, nullptr));
    assert(q4_ep_use_shared_store(2, ""));
    assert(q4_ep_use_shared_store(2, "0"));
    assert(!q4_ep_use_shared_store(2, "1"));
    assert(!q4_ep_use_shared_store(4, "1"));
    assert(throws_runtime([]() { (void)q4_ep_use_shared_store(2, "yes"); }));
    assert(throws_runtime([]() { (void)q4_ep_use_shared_store(3, nullptr); }));
    assert(throws_runtime([]() { (void)q4_ep_use_shared_store(0, nullptr); }));
}

static void test_speculative_ep_contract() {
    for (int ep : {2, 4}) {
        for (int k = 3; k <= 7; ++k) {
            assert(q4_ep_speculative_errors(ep, k, false, 1).empty());
        }
        assert(q4_ep_speculative_errors(ep, 0, false, 1).empty());
        assert(!q4_ep_speculative_errors(ep, -1, false, 1).empty());
        assert(!q4_ep_speculative_errors(ep, 8, false, 1).empty());
        assert(!q4_ep_speculative_errors(ep, 3, true, 1).empty());
        assert(!q4_ep_speculative_errors(ep, 3, false, 2).empty());
    }
    assert(q4_ep_speculative_errors(1, 7, true, 8).empty());  // EP-specific checks are inert outside EP.
    assert(!q4_ep_speculative_errors(3, 3, false, 1).empty());
}

static void test_sharding_exact_4way(int E) {
    std::array<int, 4> counts{};
    int sum = 0;
    for (int r = 0; r < 4; ++r) {
        counts[(size_t)r] = q4_ep_local_count(E, r, 4);
        assert(counts[(size_t)r] == E / 4);
        sum += counts[(size_t)r];
    }
    assert(sum == E);
    std::array<std::vector<int>, 4> seen;
    for (int r = 0; r < 4; ++r) seen[(size_t)r].assign((size_t)counts[(size_t)r], 0);
    for (int e = 0; e < E; ++e) {
        int owners = 0;
        for (int r = 0; r < 4; ++r) {
            const bool own = q4_ep_owns(e, r, 4);
            const int le = q4_ep_map_expert_id(e, r, 4);
            if (own) {
                ++owners;
                assert(le >= 0 && le < counts[(size_t)r]);
                ++seen[(size_t)r][(size_t)le];
            } else {
                assert(le == -1);
            }
        }
        assert(owners == 1);
    }
    for (int r = 0; r < 4; ++r) {
        for (int v : seen[(size_t)r]) assert(v == 1);
    }
}

int main() {
    test_sharding_exact_50_50(256);
    test_sharding_exact_50_50(384);
    test_sharding_exact_50_50(512);
    test_sharding_exact_4way(256);
    test_sharding_exact_4way(384);
    test_sharding_exact_4way(512);
    test_row_exchange_and_p2p_parsing();
    test_geometry_validation();
    test_pp_mtp_eligibility();
    test_slot_bytes();
    test_parallel_rank_load_contract();
    test_shared_store_contract();
    test_speculative_ep_contract();
    std::printf("[qwen4-ep-pp-mtp] ALL PASS\n");
    return 0;
}
