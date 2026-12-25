// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Pure CPU unit tests for Hy4.1-flash 2x B70 Tensor Parallelism (--tp 2):
//  1. Exact sharding geometry across all 42 layers (12 DSA 32->16h + 30 SWA 64->32h, layer 0 dense, layers 1..41 LatentMoE).
//  2. EP=2 inside TP=2 expert partitioning (512 -> 256/GPU, disjoint, complete, bijective local<->global mapping).
//  3. Vocab-sharded lm_head (120,832 -> 60,416/GPU) + deterministic argmax and 512 B top-64 gather.
//  4. Exact multi-threaded BF16 AllReduce math & 3-phase adaptive Dekker barrier (plus abort wakeup).
//  5. Fail-closed validation on bad tp_size / indivisible dimensions.

#define XE_HY41_STEP_GRAPH_NO_L0
#include "hy41_step_graph.hpp"
#include "hy41_tp.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <vector>

using namespace xe2;

static Hy41Config make_official_42l_config() {
    Hy41Config c;
    c.vocab_size = 120832;
    c.hidden_size = 3072;
    c.intermediate_size = 13824;
    c.num_hidden_layers = 42;
    c.num_attention_heads = 32;
    c.swa_num_attention_heads = 64;
    c.q_lora_rank = 1024;
    c.kv_lora_rank = 512;
    c.qk_nope_head_dim = 192;
    c.qk_rope_head_dim = 64;
    c.v_head_dim = 256;
    c.n_routed_experts = 512;
    c.moe_intermediate_size = 1536;
    c.routed_expert_hidden_size = 1536;
    c.quant_mode = Hy41QuantMode::CompressedTensorsInt4Fp8;
    c.fp8_block_size = 128;

    // Official pattern: 12 DSA + 30 SWA across 42 layers (e.g. DSA every 3rd-4th layer: indices 0,3,7,10,14,17,21,24,28,31,35,38)
    c.is_swa_layer.assign(42, true);
    const int dsa_layers[12] = {0, 3, 7, 10, 14, 17, 21, 24, 28, 31, 35, 38};
    for (int L : dsa_layers) c.is_swa_layer[(size_t)L] = false;

    c.is_moe_layer.assign(42, true);
    c.is_moe_layer[0] = false;
    return c;
}

static void test_42_layer_sharding_geometry() {
    const auto cfg = make_official_42l_config();
    assert(cfg.num_dsa_layers() == 12);
    assert(cfg.num_swa_layers() == 30);
    assert(cfg.num_moe_layers() == 41);

    const auto p0 = Hy41TpPlan::build(cfg, 0, 2);
    const auto p1 = Hy41TpPlan::build(cfg, 1, 2);

    assert(p0.layers.size() == 42 && p1.layers.size() == 42);
    assert(p0.local_vocab == 60416 && p0.vocab_offset == 0);
    assert(p1.local_vocab == 60416 && p1.vocab_offset == 60416);
    assert(p0.local_vocab + p1.local_vocab == 120832);

    int dsa_seen = 0, swa_seen = 0, moe_seen = 0;
    for (int L = 0; L < 42; ++L) {
        const auto& s0 = p0.layers[(size_t)L];
        const auto& s1 = p1.layers[(size_t)L];
        assert(s0.layer_idx == L && s1.layer_idx == L);
        assert(s0.is_swa == s1.is_swa && s0.is_moe == s1.is_moe);

        if (!s0.is_swa) {
            ++dsa_seen;
            assert(s0.total_heads == 32 && s0.local_heads == 16 && s0.head_offset == 0);
            assert(s1.total_heads == 32 && s1.local_heads == 16 && s1.head_offset == 16);
            assert(s0.qb_row_off == 0 && s0.qb_rows == 4096);
            assert(s1.qb_row_off == 4096 && s1.qb_rows == 4096);
            assert(s0.kvb_row_off == 0 && s0.kvb_rows == 16 * 448);
            assert(s1.kvb_row_off == 16 * 448 && s1.kvb_rows == 16 * 448);
            assert(s0.gate_row_off == 0 && s0.gate_rows == 4096);
            assert(s1.gate_row_off == 4096 && s1.gate_rows == 4096);
            assert(s0.o_col_off == 0 && s0.o_cols == 4096);
            assert(s1.o_col_off == 4096 && s1.o_cols == 4096);
        } else {
            ++swa_seen;
            assert(s0.total_heads == 64 && s0.local_heads == 32 && s0.head_offset == 0);
            assert(s1.total_heads == 64 && s1.local_heads == 32 && s1.head_offset == 32);
            assert(s0.qb_row_off == 0 && s0.qb_rows == 8192);
            assert(s1.qb_row_off == 8192 && s1.qb_rows == 8192);
            assert(s0.kvb_row_off == 0 && s0.kvb_rows == 32 * 448);
            assert(s1.kvb_row_off == 32 * 448 && s1.kvb_rows == 32 * 448);
            assert(s0.gate_row_off == 0 && s0.gate_rows == 8192);
            assert(s1.gate_row_off == 8192 && s1.gate_rows == 8192);
            assert(s0.o_col_off == 0 && s0.o_cols == 8192);
            assert(s1.o_col_off == 8192 && s1.o_cols == 8192);
        }
        // Every FP8 shard boundary must be exact multiple of 128
        assert((s0.qb_rows % 128) == 0 && (s0.gate_rows % 128) == 0 && (s0.o_cols % 128) == 0);

        if (!s0.is_moe) {
            assert(L == 0);
            assert(s0.dense_inter_off == 0 && s0.dense_inter_local == 6912);
            assert(s1.dense_inter_off == 6912 && s1.dense_inter_local == 6912);
            assert(s0.local_experts == 0 && s1.local_experts == 0);
        } else {
            ++moe_seen;
            assert(s0.total_experts == 512 && s0.local_experts == 256);
            assert(s1.total_experts == 512 && s1.local_experts == 256);
            assert(s0.shared_inter_off == 0 && s0.shared_inter_local == 768);
            assert(s1.shared_inter_off == 768 && s1.shared_inter_local == 768);
        }
    }
    assert(dsa_seen == 12 && swa_seen == 30 && moe_seen == 41);
}

static void test_expert_partitioning() {
    const auto cfg = make_official_42l_config();
    const auto p0 = Hy41TpPlan::build(cfg, 0, 2);
    const auto p1 = Hy41TpPlan::build(cfg, 1, 2);

    int c0 = 0, c1 = 0;
    std::vector<int> seen(512, 0);
    for (int e = 0; e < 512; ++e) {
        const bool o0 = p0.owns_expert(e);
        const bool o1 = p1.owns_expert(e);
        assert(o0 != o1);  // disjoint and complete
        if (o0) {
            const int le = p0.local_expert_id(e);
            assert(le >= 0 && le < 256);
            assert(p0.global_expert_id(le) == e);
            ++c0;
        } else {
            const int le = p1.local_expert_id(e);
            assert(le >= 0 && le < 256);
            assert(p1.global_expert_id(le) == e);
            ++c1;
        }
        seen[(size_t)e] = 1;
    }
    assert(c0 == 256 && c1 == 256);
    for (int s : seen) assert(s == 1);
}

static void test_allreduce_and_lm_head_gather() {
    constexpr int M = 4;
    constexpr int H = 3072;
    std::vector<uint16_t> r0((size_t)M * H), r1((size_t)M * H), ref((size_t)M * H);
    for (size_t i = 0; i < r0.size(); ++i) {
        const float a = std::sin(static_cast<float>(i) * 0.013f) * 2.5f;
        const float b = std::cos(static_cast<float>(i) * 0.029f) * 1.75f;
        r0[i] = hy41_f32_to_bf16(a);
        r1[i] = hy41_f32_to_bf16(b);
        ref[i] = hy41_f32_to_bf16(hy41_bf16_to_f32(r0[i]) + hy41_bf16_to_f32(r1[i]));
    }

    Hy41TpComm comm(/*p2p_enabled=*/false, /*spin_us=*/50u, /*yield_us=*/200u);
    int32_t argmax_out[2] = {-1, -1};
    std::array<float, 64> top_v[2]{};
    std::array<int32_t, 64> top_i[2]{};

    auto worker = [&](int rank) {
        uint16_t* buf = (rank == 0) ? r0.data() : r1.data();
        comm.allreduce_bf16_cpu(rank, buf, M, H);

        // Test exact argmax tie-break (same value -> smaller global id wins)
        argmax_out[rank] = comm.gather_argmax(rank, 9.5f, rank == 0 ? 12345 : 70000);

        // Test 512 B top-64 gather
        std::array<float, 64> lv{};
        std::array<int32_t, 64> li{};
        for (int j = 0; j < 64; ++j) {
            lv[(size_t)j] = 100.0f - static_cast<float>(j * 2 + rank);
            li[(size_t)j] = rank * 60416 + j;
        }
        const int n = comm.gather_topk64(rank, lv.data(), li.data(), 64, top_v[rank].data(), top_i[rank].data());
        assert(n == 64);
    };

    std::thread t0(worker, 0);
    std::thread t1(worker, 1);
    t0.join();
    t1.join();

    // Bit-identical BF16 AllReduce across both ranks and exact match against reference
    for (size_t i = 0; i < ref.size(); ++i) {
        assert(r0[i] == ref[i]);
        assert(r1[i] == ref[i]);
    }
    assert(argmax_out[0] == 12345 && argmax_out[1] == 12345);
    for (int j = 0; j < 64; ++j) {
        assert(top_v[0][(size_t)j] == top_v[1][(size_t)j]);
        assert(top_i[0][(size_t)j] == top_i[1][(size_t)j]);
        const float expected_v = 100.0f - static_cast<float>(j);
        const int32_t expected_id = ((j & 1) == 0) ? (j / 2) : (60416 + j / 2);
        assert(top_v[0][(size_t)j] == expected_v);
        assert(top_i[0][(size_t)j] == expected_id);
    }
    assert(comm.barrier_calls() == 6);
}

static void test_barrier_abort_and_fail_closed() {
    // Peer abort must wake waiter immediately without hanging
    Hy41TpComm comm(false, 20u, 100u);
    bool caught = false;
    std::thread waiter([&] {
        try {
            comm.host_barrier();
        } catch (const std::runtime_error&) {
            caught = true;
        }
    });
    comm.notify_failure();
    waiter.join();
    assert(caught);

    // Fail-closed checks
    auto cfg = make_official_42l_config();
    auto must_throw = [](auto&& fn) {
        bool threw = false;
        try { fn(); } catch (const std::runtime_error&) { threw = true; }
        assert(threw);
    };
    must_throw([&] { (void)Hy41TpPlan::build(cfg, 0, 3); });
    must_throw([&] { (void)Hy41TpPlan::build(cfg, 2, 2); });
    cfg.num_attention_heads = 31;
    must_throw([&] { (void)Hy41TpPlan::build(cfg, 0, 2); });
    cfg.num_attention_heads = 32;
    cfg.vocab_size = 120831;
    must_throw([&] { (void)Hy41TpPlan::build(cfg, 0, 2); });
}

struct MockL0 {
    struct DmaUnwindGuard { explicit DmaUnwindGuard(MockL0&) noexcept {} };
    std::vector<std::vector<uint8_t>> allocs;
    int d2d_calls = 0, d2h_calls = 0, h2d_calls = 0, barrier_calls = 0, sync_calls = 0, launch_calls = 0;
    void* alloc_device_peer(size_t n, size_t) { allocs.emplace_back(n, 0); return allocs.back().data(); }
    void* alloc_host(size_t n) { allocs.emplace_back(n, 0); return allocs.back().data(); }
    void memset_zero(void* p, size_t n) { std::memset(p, 0, n); }
    void h2d(void* d, const void* s, size_t n) { std::memcpy(d, s, n); ++h2d_calls; }
    void d2h(void* d, const void* s, size_t n) { std::memcpy(d, s, n); ++d2h_calls; }
    void d2d(void* d, const void* s, size_t n) { std::memcpy(d, s, n); ++d2d_calls; }
    void barrier() { ++barrier_calls; }
    void sync() { ++sync_calls; }
    template <class K, class... Args>
    void launch(K, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const Args&...) { ++launch_calls; }
};

static void test_l0_p2p_and_host_fallback_paths() {
    int dummy_k = 1;
    // 1. P2P path: M=1 single-kernel zero-host-sync, M=32 d2d + barrier + add
    {
        Hy41TpComm comm(/*p2p_enabled=*/true);
        MockL0 rt0, rt1;
        Hy41TpComm::RankState st0, st1;
        comm.init_rank_l0(rt0, 0, 128, 3072, st0);
        comm.init_rank_l0(rt1, 1, 128, 3072, st1);
        comm.link_rank_l0(rt0, 0, st0);
        comm.link_rank_l0(rt1, 1, st1);
        std::vector<uint16_t> buf(32u * 3072u, 0);
        comm.allreduce_bf16_l0(rt0, 0, st0, buf.data(), 1, 3072, &dummy_k, &dummy_k, &dummy_k);
        assert(rt0.launch_calls == 1 && rt0.d2d_calls == 0 && comm.barrier_calls() == 0);
        comm.allreduce_bf16_l0(rt0, 0, st0, buf.data(), 32, 3072, &dummy_k, &dummy_k, &dummy_k);
        assert(rt0.d2d_calls == 1 && rt0.barrier_calls == 1 && rt0.launch_calls == 3);
    }
    // 2. Non-P2P pinned-host fallback across 2 threads
    {
        Hy41TpComm comm(/*p2p_enabled=*/false);
        MockL0 rt0, rt1;
        Hy41TpComm::RankState st0, st1;
        comm.init_rank_l0(rt0, 0, 128, 3072, st0);
        comm.init_rank_l0(rt1, 1, 128, 3072, st1);
        comm.link_rank_l0(rt0, 0, st0);
        comm.link_rank_l0(rt1, 1, st1);
        std::vector<uint16_t> b0(4u * 3072u, hy41_f32_to_bf16(1.0f));
        std::vector<uint16_t> b1(4u * 3072u, hy41_f32_to_bf16(2.0f));
        std::thread t0([&] { comm.allreduce_bf16_l0(rt0, 0, st0, b0.data(), 4, 3072, &dummy_k, &dummy_k, &dummy_k); });
        std::thread t1([&] { comm.allreduce_bf16_l0(rt1, 1, st1, b1.data(), 4, 3072, &dummy_k, &dummy_k, &dummy_k); });
        t0.join();
        t1.join();
        assert(rt0.d2h_calls == 1 && rt0.h2d_calls == 1 && rt0.launch_calls == 1);
        assert(rt1.d2h_calls == 1 && rt1.h2d_calls == 1 && rt1.launch_calls == 1);
        assert(comm.barrier_calls() == 2);
    }
}

static void test_step_graph_keys_and_buckets() {
    // 1. hy41_kv_bucket boundary checks (index_topk = 2048; dense <= index_topk vs sparse > index_topk)
    assert(hy41_kv_bucket(0, 2048) == 0);
    assert(hy41_kv_bucket(1, 2048) == 0);
    assert(hy41_kv_bucket(128, 2048) == 0);
    assert(hy41_kv_bucket(129, 2048) == 0);
    assert(hy41_kv_bucket(512, 2048) == 0);
    assert(hy41_kv_bucket(2048, 2048) == 0);
    assert(hy41_kv_bucket(2049, 2048) == 1);
    assert(hy41_kv_bucket(32768, 2048) == 1);

    // 2. hy41_mla_splits M-invariance checks (constant 8 splits across all kv_len for SWA & DSA)
    assert(hy41_mla_splits(1, 2048, false) == 8);
    assert(hy41_mla_splits(128, 2048, false) == 8);
    assert(hy41_mla_splits(129, 2048, false) == 8);
    assert(hy41_mla_splits(512, 2048, false) == 8);
    assert(hy41_mla_splits(513, 2048, false) == 8);
    assert(hy41_mla_splits(2048, 2048, false) == 8);
    assert(hy41_mla_splits(4096, 2048, false) == 8);

    assert(hy41_mla_splits(1, 2048, true) == 8);
    assert(hy41_mla_splits(128, 2048, true) == 8);
    assert(hy41_mla_splits(129, 2048, true) == 8);
    assert(hy41_mla_splits(512, 2048, true) == 8);

    // 3. Hy41StepGraphKey equality & hash distinctness across all control-plane fields
    std::unordered_set<Hy41StepGraphKey, Hy41StepGraphKeyHash> seen;
    const int Ms[3] = {1, 8, 9};
    const int buckets[3] = {0, 1, 2};
    const int splits[3] = {1, 4, 8};
    for (int M : Ms) {
        for (int b : buckets) {
            for (int s : splits) {
                for (int lm = 0; lm <= 1; ++lm) {
                    for (int ver = 0; ver <= 1; ++ver) {
                        for (int vram = 0; vram <= 1; ++vram) {
                            for (uint32_t gen = 0; gen <= 1; ++gen) {
                                Hy41StepGraphKey k;
                                k.M = M;
                                k.kv_bucket = b;
                                k.n_splits = s;
                                k.lm_head = (lm != 0);
                                k.verify = (ver != 0);
                                k.all_vram = (vram != 0);
                                k.layout_gen = gen;
                                auto [it, inserted] = seen.insert(k);
                                assert(inserted);
                                assert(*it == k);
                            }
                        }
                    }
                }
            }
        }
    }
    assert(seen.size() == 3u * 3u * 3u * 2u * 2u * 2u * 2u);

    // 4. Hy41StepMeta ABI runtime sanity
    Hy41StepMeta meta{};
    meta.pos = 42;
    meta.kv_len = 43;
    meta.n_splits = 1;
    meta.commit_row = 7;
    meta.tok_ids[0] = 999;
    meta.engram_mask[15] = 1;
    const auto* raw = reinterpret_cast<const int32_t*>(&meta);
    assert(raw[0] == 42 && raw[1] == 43 && raw[2] == 1 && raw[3] == 7);
    assert(raw[4] == 999 && raw[35] == 1);
}

static void test_tp_graph_coordinator_barrier_and_abort() {
    // 1. Standalone 2-thread multi-round barrier
    {
        Hy41TpGraphCoordinator coord(/*comm=*/nullptr, /*spin_us=*/20u, /*yield_us=*/100u);
        constexpr int kRounds = 16;
        std::atomic<int> phase_sum{0};
        auto run_rank = [&](int rank) {
            for (int r = 0; r < kRounds; ++r) {
                phase_sum.fetch_add(1, std::memory_order_relaxed);
                coord.phase1_barrier();
                // After barrier, both ranks must have incremented phase_sum for this round
                assert(phase_sum.load(std::memory_order_acquire) >= (r + 1) * 2);
                coord.phase1_barrier();
                (void)rank;
            }
        };
        std::thread t0(run_rank, 0);
        std::thread t1(run_rank, 1);
        t0.join();
        t1.join();
        assert(phase_sum.load() == kRounds * 2);
    }

    // 2. Standalone abort wakes waiting peer immediately + reset_abort restores barrier
    {
        Hy41TpGraphCoordinator coord(/*comm=*/nullptr, /*spin_us=*/20u, /*yield_us=*/100u);
        std::atomic<bool> caught{false};
        std::thread waiter([&] {
            try {
                coord.phase1_barrier();
            } catch (const std::runtime_error&) {
                caught.store(true, std::memory_order_release);
            }
        });
        coord.notify_failure();
        waiter.join();
        assert(caught.load(std::memory_order_acquire));

        coord.reset_abort();
        std::atomic<int> passed{0};
        std::thread t0([&] { coord.phase1_barrier(); passed.fetch_add(1); });
        std::thread t1([&] { coord.phase1_barrier(); passed.fetch_add(1); });
        t0.join();
        t1.join();
        assert(passed.load() == 2);
    }

    // 3. Hy41TpComm-backed coordinator delegates barrier and abort cleanly
    {
        Hy41TpComm comm(/*p2p_enabled=*/false, /*spin_us=*/20u, /*yield_us=*/100u);
        Hy41TpGraphCoordinator coord(&comm);
        std::thread t0([&] { coord.phase1_barrier(); });
        std::thread t1([&] { coord.phase1_barrier(); });
        t0.join();
        t1.join();
        assert(comm.barrier_calls() == 1);

        bool caught = false;
        std::thread waiter([&] {
            try {
                coord.phase1_barrier();
            } catch (const std::runtime_error&) {
                caught = true;
            }
        });
        coord.notify_failure();
        waiter.join();
        assert(caught);
    }
}

int main() {
    test_42_layer_sharding_geometry();
    test_expert_partitioning();
    test_allreduce_and_lm_head_gather();
    test_barrier_abort_and_fail_closed();
    test_l0_p2p_and_host_fallback_paths();
    test_step_graph_keys_and_buckets();
    test_tp_graph_coordinator_barrier_and_abort();
    std::printf("test_hy41_tp_cpu: ALL PASSED\n");
    return 0;
}
