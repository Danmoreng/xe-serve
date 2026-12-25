// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// CPU-only tests for Track Q38-T1 (src/qwen4_moe_iouring_policy.hpp, src/qwen4_moe_tiers.hpp,
// src/qwen4_moe_residency.hpp):
//   1. Strict env parsers (XE_MOE_IO_URING, XE_MOE_EXCLUSIVE_SLAB, XE_MOE_BCS1, XE_MOE_PRE_COLD)
//   2. Safe <= 2 GiB alloc_host chunk planning (boundary & fail-closed checks)
//   3. Full-duplex BCS1 routing contract
//   4. Raw-syscall 128-QD io_uring read parity vs synchronous pread (Direct, Bounce, Buffered)
//   5. Graceful fallback on disabled io_uring / tmpfs (no O_DIRECT)
//   6. Exclusive L1<->L2 demotion/promotion invariants (evicted_key tracking + duplicate-first eviction)
//   7. PRE_COLD decode lookahead predictor, staging ingest parity, and adaptive cooldown
//   8. Source wiring contract (no alloc_imported_host passed to MoeTierStore)
#include "../src/qwen4_moe_residency.hpp"
#include "../src/qwen4_moe_tiers.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace xe2;

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

static bool throws_any(const std::function<void()>& f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

static uint8_t* aligned_4k_alloc(size_t n) {
    void* p = nullptr;
    CHECK(posix_memalign(&p, kMoeIoAlign, std::max<size_t>(kMoeIoAlign, n)) == 0 && p != nullptr);
    std::memset(p, 0x5A, std::max<size_t>(kMoeIoAlign, n));
    return static_cast<uint8_t*>(p);
}

struct TrackedPool {
    std::vector<std::pair<uint8_t*, size_t>> allocs;
    ~TrackedPool() {
        for (auto& a : allocs) std::free(a.first);
    }
    uint8_t* alloc(size_t n) {
        uint8_t* p = aligned_4k_alloc(n);
        CHECK((reinterpret_cast<uintptr_t>(p) % kMoeIoAlign) == 0);
        allocs.push_back({p, n});
        return p;
    }
};

struct TestShard {
    std::string path;
    std::vector<uint8_t> bytes;
    std::vector<std::vector<MoeColdRow>> cold;
    int L = 0, E = 0, T = 0;
};

static TestShard make_test_shard(const std::string& dir, const char* name, int L, int E,
                                 const std::vector<size_t>& per_expert, bool aligned_rows) {
    TestShard sh;
    sh.L = L; sh.E = E; sh.T = (int)per_expert.size();
    sh.path = dir + "/" + name;
    uint64_t off = aligned_rows ? 4096 : 1337;
    sh.cold.assign((size_t)L, {});
    for (int l = 0; l < L; ++l) {
        for (int t = 0; t < sh.T; ++t) {
            const size_t pe = aligned_rows ? per_expert[(size_t)t] : per_expert[(size_t)t] + 13;
            sh.cold[(size_t)l].push_back({0u, off, pe});
            off += (uint64_t)E * pe + (aligned_rows ? 0ULL : 73ULL);
        }
    }
    sh.bytes.resize((size_t)off);
    std::mt19937_64 rng(0xC0FFEE42ULL);
    for (auto& b : sh.bytes) b = (uint8_t)(rng() & 0xFFu);
    std::ofstream f(sh.path, std::ios::binary | std::ios::trunc);
    CHECK(f.good());
    f.write(reinterpret_cast<const char*>(sh.bytes.data()), (std::streamsize)sh.bytes.size());
    f.close();
    return sh;
}

static void check_expert_bytes(const TestShard& sh, int layer, int e, const uint8_t* const* ptrs) {
    for (int t = 0; t < sh.T; ++t) {
        const auto& row = sh.cold[(size_t)layer][(size_t)t];
        const uint64_t off = row.base_off + (uint64_t)e * row.per_expert;
        CHECK(ptrs[t] != nullptr);
        CHECK((reinterpret_cast<uintptr_t>(ptrs[t]) % kMoeIoAlign) == 0);
        CHECK(std::memcmp(ptrs[t], sh.bytes.data() + off, row.per_expert) == 0);
    }
}

static bool fs_o_direct_ok(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) return false;
    uint8_t* buf = aligned_4k_alloc(4096);
    const ssize_t n = ::pread(fd, buf, 4096, 0);
    std::free(buf);
    ::close(fd);
    return n > 0;
}

static void test_env_parsers() {
    CHECK(moe_io_uring_parse_switch(nullptr) == true);
    CHECK(moe_io_uring_parse_switch("1") == true);
    CHECK(moe_io_uring_parse_switch("0") == false);
    CHECK(throws_any([] { moe_io_uring_parse_switch(""); }));
    CHECK(throws_any([] { moe_io_uring_parse_switch("yes"); }));

    CHECK(moe_exclusive_slab_parse_switch(nullptr) == true);
    CHECK(moe_exclusive_slab_parse_switch("1") == true);
    CHECK(moe_exclusive_slab_parse_switch("0") == false);
    CHECK(throws_any([] { moe_exclusive_slab_parse_switch(""); }));
    CHECK(throws_any([] { moe_exclusive_slab_parse_switch("2"); }));

    CHECK(moe_bcs1_parse_switch(nullptr) == true);
    CHECK(moe_bcs1_parse_switch("1") == true);
    CHECK(moe_bcs1_parse_switch("0") == false);
    CHECK(throws_any([] { moe_bcs1_parse_switch(""); }));
    CHECK(throws_any([] { moe_bcs1_parse_switch("true"); }));

    CHECK(moe_pre_cold_parse_switch(nullptr) == true);
    CHECK(moe_pre_cold_parse_switch("1") == true);
    CHECK(moe_pre_cold_parse_switch("0") == false);
    CHECK(throws_any([] { moe_pre_cold_parse_switch(""); }));
    CHECK(throws_any([] { moe_pre_cold_parse_switch("-1"); }));
    std::puts("  [PASS] strict env parsers");
}

static void test_chunk_planning_2gib_cap() {
    // 1. Standard 35B EXL3 expert (~1.6 MiB): capped at 256 slots (~400 MiB << 2 GiB).
    const size_t sb35 = 1638400;
    CHECK(moe_host_chunk_slots(sb35) == 256);
    auto p35 = moe_plan_host_chunks(600, sb35);
    CHECK(p35.size() == 3 && p35[0] == 256 && p35[1] == 256 && p35[2] == 88);
    for (int n : p35) CHECK((uint64_t)n * sb35 <= kMoeMaxHostChunkBytes);

    // 2. Large expert (16 MiB): 2 GiB / 16 MiB = 128 slots per chunk (< 256!).
    const size_t sb_big = 16ULL << 20;
    CHECK(moe_host_chunk_slots(sb_big) == 128);
    auto p_big = moe_plan_host_chunks(300, sb_big);
    CHECK(p_big.size() == 3 && p_big[0] == 128 && p_big[1] == 128 && p_big[2] == 44);
    for (int n : p_big) CHECK((uint64_t)n * sb_big <= kMoeMaxHostChunkBytes);

    // 3. Huge expert (1.5 GiB): 1 slot per chunk.
    const size_t sb_huge = (1536ULL << 20);
    CHECK(moe_host_chunk_slots(sb_huge) == 1);
    auto p_huge = moe_plan_host_chunks(3, sb_huge);
    CHECK(p_huge.size() == 3 && p_huge[0] == 1 && p_huge[1] == 1 && p_huge[2] == 1);

    // 4. Exact 2 GiB boundary allowed; > 2 GiB single slot rejected fail-closed.
    CHECK(moe_host_chunk_slots(kMoeMaxHostChunkBytes) == 1);
    CHECK(throws_any([] { moe_host_chunk_slots(kMoeMaxHostChunkBytes + 4096); }));
    CHECK(throws_any([] { moe_host_chunk_slots(0); }));
    CHECK(throws_any([] { moe_plan_host_chunks(-1, 4096); }));
    CHECK(moe_plan_host_chunks(0, 4096).empty());
    std::puts("  [PASS] <= 2 GiB host chunk planner");
}

static void test_bcs1_routing_contract() {
    CHECK(moe_select_copy_engine({false, false, false}) == MoeCopyEngine::ComputeList);
    CHECK(moe_select_copy_engine({true, false, true}) == MoeCopyEngine::ComputeList);
    CHECK(moe_select_copy_engine({false, true, false}) == MoeCopyEngine::Bcs0);
    CHECK(moe_select_copy_engine({true, true, false}) == MoeCopyEngine::Bcs0);
    CHECK(moe_select_copy_engine({false, true, true}) == MoeCopyEngine::Bcs0);
    CHECK(moe_select_copy_engine({true, true, true}) == MoeCopyEngine::Bcs1);
    CHECK(moe_use_bcs1({true, true, true}) == true);
    CHECK(moe_bcs_wait_uses_cl2({true, true, true}) == true);
    CHECK(moe_use_bcs1({false, true, true}) == false);
    CHECK(std::string(moe_copy_engine_name(MoeCopyEngine::Bcs1)) == "BCS1");
    std::puts("  [PASS] BCS1 full-duplex routing policy");
}

static void test_iouring_parity_and_fallback(const std::string& dir) {
    const int L = 3, E = 24;
    TestShard sh = make_test_shard(dir, "xe_q38_iouring_test.bin", L, E, {8192, 4096, 12288}, /*aligned_rows=*/false);
    const bool direct_ok = fs_o_direct_ok(sh.path);

    auto run_mode = [&](const char* mode, bool use_uring, bool force_bounce, bool expect_uring_batches) {
        TrackedPool pool;
        MoeTierStore st(E, sh.cold, {sh.path}, /*host_slots=*/20, /*ring_slots=*/8,
                        [&](size_t n) { return pool.alloc(n); },
                        sh.bytes.data() + sh.cold[0][0].base_off, 4, mode,
                        nullptr, nullptr, {}, use_uring, force_bounce);
        if (!use_uring) CHECK(!st.io_uring_active());
        if (use_uring && st.io_uring_active()) {
            CHECK(st.chunk_slots() == 256);
        }
        std::mt19937 rng(99);
        std::vector<const uint8_t*> out((size_t)8 * sh.T);
        for (int it = 0; it < 120; ++it) {
            const int l = (int)(rng() % L);
            std::set<int> pick;
            while ((int)pick.size() < 8) pick.insert((int)(rng() % E));
            std::vector<int> ex(pick.begin(), pick.end());
            st.resolve_decode(l, ex.data(), 8, out.data());
            for (int i = 0; i < 8; ++i) check_expert_bytes(sh, l, ex[(size_t)i], &out[(size_t)i * sh.T]);
        }
        // Prefill wave through bounce ring (tests multi-job io_uring submission).
        std::vector<const uint8_t*> pout((size_t)4 * sh.T);
        const int pex[4] = {0, 5, 11, 23};
        st.resolve_prefill(1, pex, 4, 0, pout.data());
        for (int i = 0; i < 4; ++i) check_expert_bytes(sh, 1, pex[i], &pout[(size_t)i * sh.T]);
        if (expect_uring_batches && st.io_uring_active()) {
            CHECK(st.io_uring_batches() > 0);
            CHECK(st.io_uring_peak_inflight() > 0);
        }
        st.host().check_invariants();
        std::printf("    mode=%-8s uring=%d batches=%llu peak_qd=%zu fallbacks=%llu\n",
                    moe_io_mode_name(st.mode()), st.io_uring_active() ? 1 : 0,
                    (unsigned long long)st.io_uring_batches(), st.io_uring_peak_inflight(),
                    (unsigned long long)st.io_uring_fallbacks());
    };

    run_mode("buffered", /*use_uring=*/true, /*force_bounce=*/false, /*expect_uring=*/true);
    run_mode("buffered", /*use_uring=*/false, /*force_bounce=*/false, /*expect_uring=*/false);
    if (direct_ok) {
        run_mode("direct", /*use_uring=*/true, /*force_bounce=*/false, /*expect_uring=*/true);
        run_mode("bounce", /*use_uring=*/true, /*force_bounce=*/true, /*expect_uring=*/true);
        run_mode("direct", /*use_uring=*/false, /*force_bounce=*/false, /*expect_uring=*/false);
    }

    // Explicit fallback test: force-disable io_uring mid-session (simulates ENOSYS/runtime refusal).
    {
        TrackedPool pool;
        MoeTierStore st(E, sh.cold, {sh.path}, 12, 4, [&](size_t n) { return pool.alloc(n); },
                        sh.bytes.data() + sh.cold[0][0].base_off, 2, "buffered", nullptr, nullptr, {}, true, false);
        st.force_disable_io_uring();
        CHECK(!st.io_uring_active());
        std::vector<const uint8_t*> out((size_t)sh.T);
        const int e = E - 1;
        st.resolve_decode(L - 1, &e, 1, out.data());
        check_expert_bytes(sh, L - 1, e, out.data());
    }
    // tmpfs fallback test (buffered when O_DIRECT is rejected, direct if kernel supports tmpfs O_DIRECT).
    {
        TestShard tsh = make_test_shard("/dev/shm", "xe_q38_tmpfs_test.bin", 2, 8, {4096, 4096}, true);
        const bool shm_direct = fs_o_direct_ok(tsh.path);
        TrackedPool pool;
        MoeTierStore st(8, tsh.cold, {tsh.path}, 8, 4, [&](size_t n) { return pool.alloc(n); },
                        tsh.bytes.data() + tsh.cold[0][0].base_off, 2, nullptr, nullptr, nullptr, {}, true, false);
        CHECK(st.mode() == (shm_direct ? MoeIoMode::Direct : MoeIoMode::Buffered));
        std::vector<const uint8_t*> out((size_t)tsh.T);
        const int e = 3;
        st.resolve_decode(1, &e, 1, out.data());
        check_expert_bytes(tsh, 1, e, out.data());
        std::remove(tsh.path.c_str());
    }
    std::remove(sh.path.c_str());
    std::puts("  [PASS] io_uring parity vs pread & graceful fallback");
}

static void test_exclusive_l1_l2_invariants(const std::string& dir) {
    // 1. MoeResidency reports exact evicted_key on decode misses.
    {
        MoeResidency res(/*L=*/1, /*E=*/256, /*S=*/160, /*W=*/16, /*global=*/true, /*float_slots=*/32);
        uint64_t clk = 1;
        std::vector<int32_t> batch(8);
        int saw_evict = 0;
        for (int step = 0; step < 30; ++step) {
            for (int k = 0; k < 8; ++k) batch[(size_t)k] = (step * 7 + k) % 256;
            auto plan = res.route_decode(0, batch.data(), 8, 8, clk++);
            for (const auto& ld : plan.loads) {
                if (ld.evicted_key >= 0) {
                    ++saw_evict;
                    CHECK(!res.resident(0, ld.evicted_key));
                }
                CHECK(res.resident(0, ld.key));
            }
            res.check_invariants();
        }
        CHECK(saw_evict > 0);
    }

    // 2. Exclusive demote/promote keeps L1<->L2 free of duplicates and preserves bit-exact bytes.
    const int L = 2, E = 16;
    TestShard sh = make_test_shard(dir, "xe_q38_excl_test.bin", L, E, {4096, 8192}, /*aligned_rows=*/false);
    TrackedPool pool;
    MoeTierStore st(E, sh.cold, {sh.path}, /*host_slots=*/6, /*ring_slots=*/4,
                    [&](size_t n) { return pool.alloc(n); },
                    sh.bytes.data() + sh.cold[0][0].base_off, 2, "buffered", nullptr, nullptr, {}, true, false);
    std::set<int> l1_keys;
    auto in_l1 = [&](int k) { return l1_keys.count(k) > 0; };

    // Fill L2 with keys 0..5 (epoch 1), then touch key 0 (epoch 2) so 1..5 are unpinned from epoch 1.
    std::vector<const uint8_t*> out((size_t)6 * sh.T);
    const int init_e[6] = {0, 1, 2, 3, 4, 5};
    st.resolve_decode(0, init_e, 6, out.data());
    const int touch0 = 0;
    st.resolve_decode(0, &touch0, 1, out.data());
    l1_keys.insert(1); l1_keys.insert(3); l1_keys.insert(5);

    // Demoting key 10 (evicted from L1) MUST evict a redundant L1 duplicate (1, 3, or 5), NEVER an L2-only key (0, 2, 4).
    std::vector<const uint8_t*> dst((size_t)sh.T, nullptr);
    int hs = -1;
    CHECK(st.prepare_demote(0, 10, in_l1, dst.data(), hs));
    CHECK(hs >= 0);
    // Copy exact bytes into the held demote slot (simulates BCS1 D2H drain).
    for (int t = 0; t < sh.T; ++t) {
        const auto& row = sh.cold[0][(size_t)t];
        std::memcpy(const_cast<uint8_t*>(dst[(size_t)t]), sh.bytes.data() + row.base_off + 10ULL * row.per_expert, row.per_expert);
    }
    st.finish_demote_hold(hs);
    CHECK(st.host().lookup(0) >= 0 && st.host().lookup(2) >= 0 && st.host().lookup(4) >= 0);
    CHECK(st.host().lookup(10) >= 0);

    // Promoting key 10 to L1 and evicting from L2 frees its slot immediately.
    CHECK(st.evict_host_key(10) >= 0);
    CHECK(st.host().lookup(10) < 0);
    CHECK(st.free_slots() == 1);

    // Verify demoting key 11 reuses the freed slot in O(1) without losing keys 0, 2, 4.
    CHECK(st.prepare_demote(0, 11, in_l1, dst.data(), hs));
    st.finish_demote_hold(hs);
    CHECK(st.host().lookup(11) >= 0 && st.host().lookup(0) >= 0 && st.host().lookup(2) >= 0 && st.host().lookup(4) >= 0);
    st.host().check_invariants();
    std::remove(sh.path.c_str());
    std::puts("  [PASS] exclusive L1<->L2 demotion/promotion invariants");
}

static void test_pre_cold_predictor_and_ingest(const std::string& dir) {
    MoePreColdPredictor pred;
    pred.init(4, 4);
    const int r1[6] = {1, 3, 5, 7, 3, 9};
    pred.record_route(2, r1, 6);
    auto p = pred.predict_cold(2, [](int e) { return e == 3 || e == 5 || e == 9; });
    CHECK(p.size() == 3 && p[0] == 3 && p[1] == 5 && p[2] == 9);
    // Low hit rate triggers adaptive cooldown after 64 samples.
    for (int i = 0; i < 20; ++i) pred.note_outcome(4, 0, 4096);
    CHECK(pred.paused());
    CHECK(pred.paused_events() >= 1);
    CHECK(pred.predict_cold(2, [](int) { return true; }).empty());

    // End-to-end PRE_COLD staging read + ingest into Tier-2 RAM.
    const int L = 2, E = 8;
    TestShard sh = make_test_shard(dir, "xe_q38_precold_test.bin", L, E, {4096, 8192}, false);
    TrackedPool pool;
    MoeTierStore st(E, sh.cold, {sh.path}, 8, 4, [&](size_t n) { return pool.alloc(n); },
                    sh.bytes.data() + sh.cold[0][0].base_off, 2, "buffered", nullptr, nullptr, {}, true, false);
    MoePreColdStage stg;
    stg.init(4, st.slot_bytes());
    stg.target_layer = 1;
    stg.experts = {2, 6};
    for (size_t i = 0; i < stg.experts.size(); ++i) {
        stg.job_begin.push_back(stg.jobs.size());
        st.fill_read_jobs(1, stg.experts[i], stg.slot_ptrs[i], stg.jobs);
        stg.job_end.push_back(stg.jobs.size());
    }
    MoeIoUringBackend ring(16, true);
    if (!ring.run(stg.jobs.data(), stg.jobs.size())) {
        MoePreadPool pp(2);
        pp.run(stg.jobs.data(), stg.jobs.size());
    }
    const int demand[3] = {2, 4, 6};
    const size_t hits = st.ingest_pre_cold_batch(1, demand, 3, stg, [](int) { return false; });
    CHECK(hits == 2);
    CHECK(st.host().lookup(1 * E + 2) >= 0 && st.host().lookup(1 * E + 6) >= 0);
    std::vector<const uint8_t*> out((size_t)3 * sh.T);
    const auto t3_before = st.stats_decode().t3_reads;
    st.resolve_decode(1, demand, 3, out.data());
    CHECK(st.stats_decode().t3_reads == t3_before + 1); // only expert 4 hit Tier 3!
    for (int i = 0; i < 3; ++i) check_expert_bytes(sh, 1, demand[i], &out[(size_t)i * sh.T]);
    std::remove(sh.path.c_str());

    // Unaligned PRE_COLD: O_DIRECT/bounce lands at region+skew; ingest must compact to the aligned region start.
    {
        TestShard ush = make_test_shard(dir, "xe_q38_precold_unaligned.bin", L, E, {4097, 8191}, false);
        TrackedPool pool2;
        MoeTierStore st2(E, ush.cold, {ush.path}, 8, 4, [&](size_t n) { return pool2.alloc(n); },
                         ush.bytes.data() + ush.cold[0][0].base_off, 2, nullptr, nullptr, nullptr, {}, true, false);
        CHECK(st2.mode() == (fs_o_direct_ok(ush.path) ? MoeIoMode::Direct : MoeIoMode::Buffered));
        MoePreColdStage stg2;
        stg2.init(4, st2.slot_bytes());
        stg2.target_layer = 1;
        stg2.experts = {2, 6};
        for (size_t i = 0; i < stg2.experts.size(); ++i) {
            stg2.job_begin.push_back(stg2.jobs.size());
            st2.fill_read_jobs(1, stg2.experts[i], stg2.slot_ptrs[i], stg2.jobs);
            stg2.job_end.push_back(stg2.jobs.size());
        }
        MoeIoUringBackend ring2(16, true);
        if (!ring2.run(stg2.jobs.data(), stg2.jobs.size())) {
            MoePreadPool pp(2);
            pp.run(stg2.jobs.data(), stg2.jobs.size());
        }
        const int demand2[3] = {2, 4, 6};
        const size_t hits2 = st2.ingest_pre_cold_batch(1, demand2, 3, stg2, [](int) { return false; });
        CHECK(hits2 == 2);
        std::vector<const uint8_t*> out2((size_t)3 * ush.T);
        st2.resolve_decode(1, demand2, 3, out2.data());
        for (int i = 0; i < 3; ++i) check_expert_bytes(ush, 1, demand2[i], &out2[(size_t)i * ush.T]);
        std::remove(ush.path.c_str());
    }
    std::puts("  [PASS] PRE_COLD lookahead predictor, staging & adaptive cooldown");
}

static void test_source_wiring_contract() {
    std::ifstream mf("src/qwen4_model.cpp");
    CHECK(mf.good());
    std::string src((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
    // Ensure MoeTierStore never receives l0_.alloc_imported_host() in qwen4_model.cpp.
    CHECK(src.find("l0_.alloc_imported_host(") == std::string::npos);
    CHECK(src.find("moe_io_uring_parse_switch(") != std::string::npos);
    CHECK(src.find("moe_exclusive_slab_parse_switch(") != std::string::npos);
    CHECK(src.find("moe_bcs1_parse_switch(") != std::string::npos);
    CHECK(src.find("moe_pre_cold_parse_switch(") != std::string::npos);
    CHECK(src.find("d2h_bcs2(") != std::string::npos);
    CHECK(src.find("h2d_bcs2(") != std::string::npos);
    std::puts("  [PASS] qwen4_model.cpp wiring contract (zero alloc_imported_host in MoeTierStore)");
}

int main() {
    const char* env_dir = std::getenv("XE_TIER_TEST_DIR");
    const std::string dir = (env_dir && *env_dir) ? env_dir : ".";
    test_env_parsers();
    test_chunk_planning_2gib_cap();
    test_bcs1_routing_contract();
    test_iouring_parity_and_fallback(dir);
    test_exclusive_l1_l2_invariants(dir);
    test_pre_cold_predictor_and_ingest(dir);
    test_source_wiring_contract();
    std::puts("test_qwen4_moe_iouring_cpu: all checks passed");
    return 0;
}
