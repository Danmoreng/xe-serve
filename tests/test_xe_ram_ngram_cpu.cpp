// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Pure-CPU unit tests for XeRamNgramPool (host-RAM suffix pool, persistence, seeding)
// and lossless suffix-branch tree grafting into MuseTreePlan.
#include "muse_spec_policy.hpp"
#include "muse_tree_spec.hpp"
#include "xe_ram_ngram.hpp"

#include <atomic>
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace xe2;

static void test_pool_basic_and_isolation() {
    XeRamNgramPool pool(1ULL << 20); // 1 MiB
    assert(pool.enabled());
    assert(pool.token_count() == 0);

    std::vector<int32_t> doc1 = {10, 20, 30, 40, 50, 60, 70, 80, 90};
    std::vector<int32_t> doc2 = {100, 110, 120, 130, 140, 150};
    pool.ingest_document(doc1.data(), doc1.size());
    pool.ingest_document(doc2.data(), doc2.size());

    // 5-gram exact match from doc1.
    std::vector<int32_t> tail = {10, 20, 30, 40, 50};
    std::vector<int32_t> out;
    const int m = pool.lookup(tail.data(), (int)tail.size(), 8, out, 5);
    assert(m == 5);
    assert(out.size() == 4);
    assert(out[0] == 60 && out[1] == 70 && out[2] == 80 && out[3] == 90);

    // Continuation must stop cleanly at kSep boundary (never bleed from doc1 into doc2).
    std::vector<int32_t> tail_end = {40, 50, 60, 70, 80};
    const int m2 = pool.lookup(tail_end.data(), (int)tail_end.size(), 8, out, 5);
    assert(m2 == 5);
    assert(out.size() == 1 && out[0] == 90);

    // Match ending at last token of doc1 has zero continuation -> returns 0 (never returns kSep or doc2[0]).
    std::vector<int32_t> tail_last = {50, 60, 70, 80, 90};
    const int m3 = pool.lookup(tail_last.data(), (int)tail_last.size(), 8, out, 5);
    assert(m3 == 0 && out.empty());

    // 3-gram fallback when min_match=3.
    std::vector<int32_t> tail3 = {110, 120, 130};
    const int m4 = pool.lookup(tail3.data(), (int)tail3.size(), 4, out, 3);
    assert(m4 == 3 && out.size() == 2 && out[0] == 140 && out[1] == 150);

    // Recency + longest match preference: longer earlier match beats shorter newer match.
    std::vector<int32_t> doc3 = {999, 30, 40, 50, 777};
    pool.ingest_document(doc3.data(), doc3.size());
    const int m5 = pool.lookup(tail.data(), (int)tail.size(), 4, out, 3);
    assert(m5 == 5 && out.size() == 4 && out[0] == 60);

    // Disabled pool (0 bytes) is a safe no-op.
    XeRamNgramPool off(0);
    assert(!off.enabled());
    off.ingest_document(doc1.data(), doc1.size());
    assert(off.lookup(tail.data(), (int)tail.size(), 4, out, 3) == 0);
}

static void test_pool_compaction_and_budget() {
    // Small 64 KiB budget forces repeated compactions.
    XeRamNgramPool pool(64ULL << 10);
    assert(pool.enabled());
    const size_t cap = pool.max_tokens();
    assert(cap >= 64);

    for (int d = 0; d < 200; ++d) {
        std::vector<int32_t> doc(128);
        for (int i = 0; i < 128; ++i) doc[(size_t)i] = d * 1000 + i;
        pool.ingest_document(doc.data(), doc.size());
        assert(pool.token_count() <= cap);
    }
    const auto st = pool.stats();
    assert(st.compactions > 0);

    // Most recently ingested document must still resolve cleanly after compaction.
    std::vector<int32_t> tail = {199000, 199001, 199002, 199003, 199004};
    std::vector<int32_t> out;
    const int m = pool.lookup(tail.data(), (int)tail.size(), 6, out, 5);
    assert(m == 5 && out.size() == 6 && out[0] == 199005 && out[5] == 199010);
}

static void test_pool_persistence_and_seeding() {
    const fs::path tmp = fs::temp_directory_path() / ("xe_ram_ngram_test_" + std::to_string((long)::getpid()));
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp / "src");
    fs::create_directories(tmp / ".git");

    {
        std::ofstream f1(tmp / "src" / "hello.cpp");
        f1 << "int compute_sum(int a, int b) { return a + b; }\n";
        std::ofstream f2(tmp / ".git" / "ignored.cpp");
        f2 << "should never be seeded\n";
        std::ofstream f3(tmp / "src" / "bin.py", std::ios::binary);
        const char bin_data[] = {'\0', 'a', 'b', 'c', 'd', 'e', 'f', 'g'};
        f3.write(bin_data, sizeof(bin_data));
    }

    XeRamNgramPool pool(1ULL << 20);
    auto byte_tok = [](const std::string& s) {
        std::vector<int> ids;
        ids.reserve(s.size());
        for (unsigned char c : s) ids.push_back((int)c + 10);
        return ids;
    };
    const auto sr = pool.seed_directory(tmp.string(), byte_tok);
    assert(sr.files_seeded == 1);
    assert(sr.tokens_seeded > 20);

    const std::string pfile = (tmp / "pool.xeng").string();
    const uint64_t fp = 0x123456789ABCDEF0ULL;
    assert(pool.save_file(pfile, fp));

    // Reload with matching fingerprint succeeds.
    XeRamNgramPool pool2(1ULL << 20);
    assert(pool2.load_file(pfile, fp));
    std::string q = "compute_sum(";
    std::vector<int32_t> qtok;
    for (unsigned char c : q) qtok.push_back((int32_t)c + 10);
    std::vector<int32_t> out;
    const int m = pool2.lookup(qtok.data(), (int)qtok.size(), 8, out, 5);
    assert(m >= 5 && out.size() >= 5);
    assert(out[0] == (int32_t)'i' + 10 && out[1] == (int32_t)'n' + 10 && out[2] == (int32_t)'t' + 10);

    // Wrong fingerprint fails closed.
    XeRamNgramPool pool_bad_fp(1ULL << 20);
    assert(!pool_bad_fp.load_file(pfile, fp ^ 1ULL));

    // Corrupted payload fails CRC32C closed.
    {
        std::fstream cf(pfile, std::ios::in | std::ios::out | std::ios::binary);
        cf.seekp(36);
        char b = 0;
        cf.read(&b, 1);
        b ^= 0x55;
        cf.seekp(36);
        cf.write(&b, 1);
    }
    XeRamNgramPool pool_bad_crc(1ULL << 20);
    assert(!pool_bad_crc.load_file(pfile, fp));

    fs::remove_all(tmp, ec);
}

static void test_pool_thread_safety() {
    XeRamNgramPool pool(1ULL << 20);
    std::atomic<bool> stop{false};
    std::thread writer([&] {
        for (int iter = 0; iter < 150; ++iter) {
            std::vector<int32_t> doc = {1, 2, 3, 4, 5, iter + 100, iter + 200, iter + 300};
            pool.ingest_document(doc.data(), doc.size());
        }
        stop.store(true);
    });
    std::vector<std::thread> readers;
    for (int r = 0; r < 4; ++r) {
        readers.emplace_back([&] {
            std::vector<int32_t> tail = {1, 2, 3, 4, 5};
            std::vector<int32_t> out;
            while (!stop.load()) {
                (void)pool.lookup(tail.data(), (int)tail.size(), 4, out, 5);
            }
        });
    }
    writer.join();
    for (auto& t : readers) t.join();
    assert(pool.stats().documents_ingested == 150);
}

static void assert_tree_valid(const MuseTreePlan& p, int max_nodes) {
    assert(p.num_nodes >= 1 && p.num_nodes <= max_nodes);
    assert(p.parents[0] == -1 && p.depths[0] == 0 && p.anc_mask[0] == 1u);
    for (int i = 1; i < p.num_nodes; ++i) {
        const int par = p.parents[(size_t)i];
        assert(par >= 0 && par < i);
        assert(p.depths[(size_t)i] == p.depths[(size_t)par] + 1);
        const uint32_t expect_mask = p.anc_mask[(size_t)par] | (1u << (unsigned)i);
        assert(p.anc_mask[(size_t)i] == expect_mask);
        // No duplicate siblings under same parent.
        for (int j = i + 1; j < p.num_nodes; ++j) {
            if (p.parents[(size_t)j] == par) {
                assert(p.tokens[(size_t)j] != p.tokens[(size_t)i]);
            }
        }
    }
}

static void test_tree_graft_and_lossless_parity() {
    // Build a full 16-node DFlash-like tree with a strong spine and weak tail leaves.
    MuseTreePlan plan;
    plan.init_root(100);
    // Strong spine: 100 -> 101 -> 102 -> 103
    int n1 = plan.add_child(0, 101, -0.10f);
    int n2 = plan.add_child(n1, 102, -0.20f);
    int n3 = plan.add_child(n2, 103, -0.35f);
    (void)n3;
    // Weak DFlash leaves with very low reach logp (-3.0 .. -5.0)
    for (int k = 0; k < 12; ++k) {
        plan.add_child(0, 200 + k, -3.0f - 0.15f * (float)k);
    }
    assert(plan.num_nodes == 16);
    assert_tree_valid(plan, 16);

    // Graft suffix [101, 102, 500, 501, 502] with high per-step accept prob 0.80.
    // Tokens 101 and 102 already exist along the spine (0 slots spent); 500, 501, 502 graft onto n2!
    const int32_t suf[] = {101, 102, 500, 501, 502};
    const int g = muse_graft_suffix_into_tree(plan, 16, suf, 5, 0.80f, 6);
    assert(g == 3);
    assert(plan.num_nodes == 16);
    assert_tree_valid(plan, 16);

    // Verify lossless tree walk matches target path [101, 102, 500, 501, 502] -> 5 accepted + bonus 999!
    const int target_seq[] = {101, 102, 500, 501, 502, 999};
    auto vr = muse_verify_tree_walk(plan, 42, [&](int node, int abs_pos) {
        const int d = abs_pos - 42;
        assert(d == plan.depths[(size_t)node]);
        return (d >= 0 && d < 6) ? target_seq[d] : 0;
    });
    assert(vr.n_acc == 5);
    assert(vr.bonus == 999);
    for (int i = 0; i < 5; ++i) assert(vr.accepted_tokens[(size_t)i] == target_seq[i]);

    // Strong spine node 103 (-0.35) must NOT have been evicted!
    bool has_103 = false;
    for (int i = 1; i < plan.num_nodes; ++i) {
        if (plan.tokens[(size_t)i] == 103) has_103 = true;
    }
    assert(has_103);

    // Weak suffix (step_prob=0.10 -> logp=-2.30) must NOT evict strong leaves (-0.50).
    MuseTreePlan strong_plan;
    strong_plan.init_root(10);
    for (int k = 0; k < 15; ++k) strong_plan.add_child(0, 20 + k, -0.50f);
    const int32_t weak_suf[] = {900, 901, 902};
    const int g_weak = muse_graft_suffix_into_tree(strong_plan, 16, weak_suf, 3, 0.10f, 6);
    assert(g_weak == 0);
    assert_tree_valid(strong_plan, 16);
}

static void test_policy_with_ram_pool() {
    XeRamNgramPool pool(1ULL << 20);
    // Simulate a previous turn / seeded repo file stored in the host-RAM pool.
    std::vector<int32_t> repo_fn = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25};
    pool.ingest_document(repo_fn.data(), repo_fn.size());

    MuseSpecPolicy pol(15);
    pol.set_ram_pool(&pool);
    // New request ends with 8 tokens matching repo_fn (NOT repeated inside this request!).
    const int prompt[] = {10, 11, 12, 13, 14, 15, 16, 17};
    pol.observe(prompt, 8);

    std::vector<int32_t> copy_drafts;
    pol.propose_copy(15, copy_drafts);
    // 8-token RAM match has prior 5.5 vs draft prior 2.0 -> should propose zero-draft copy!
    assert(!copy_drafts.empty());
    assert(copy_drafts[0] == 18 && copy_drafts[1] == 19);
    pol.on_copy_round((int)copy_drafts.size(), (int)copy_drafts.size());

    // Shorter 6-token match does not bypass or graft (< 8 tokens required for shared pool).
    MuseSpecPolicy pol2(15);
    pol2.set_ram_pool(&pool);
    const int p6[] = {900, 901, 10, 11, 12, 13, 14, 15};
    pol2.observe(p6, 8);
    std::vector<int32_t> skip_out;
    pol2.propose_copy(15, skip_out);
    assert(skip_out.empty()); // < 8 tokens in pool -> never skips DFlash-2!
    std::vector<int32_t> graft_out;
    float graft_p = 0.0f;
    assert(pol2.suggest_tree_graft(8, &pool, graft_out, graft_p) == 0);

    // 8-token match in pool suggests a high-confidence tree graft when needed.
    const int p8[] = {900, 10, 11, 12, 13, 14, 15, 16, 17};
    MuseSpecPolicy pol3(15);
    pol3.set_ram_pool(&pool);
    pol3.observe(p8, 9);
    const int gm = pol3.suggest_tree_graft(8, &pool, graft_out, graft_p);
    assert(gm == 8);
    assert(!graft_out.empty() && graft_out[0] == 18 && graft_out[1] == 19);
    assert(graft_p >= 0.35f && graft_p <= 0.90f);
}

int main() {
    test_pool_basic_and_isolation();
    test_pool_compaction_and_budget();
    test_pool_persistence_and_seeding();
    test_pool_thread_safety();
    test_tree_graft_and_lossless_parity();
    test_policy_with_ram_pool();
    std::printf("[PASS] test_xe_ram_ngram_cpu (6/6)\n");
    return 0;
}
