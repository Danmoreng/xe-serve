// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free test of elastic KV <-> MoE page lending (src/qwen4_moe_kv_lend.hpp), the elastic window and warm start of
// the residency planner (src/qwen4_moe_residency.hpp), the XEH1 hot-expert profile (src/qwen4_moe_hot_profile.hpp)
// and tier-2 pre-staging (src/qwen4_moe_tiers.hpp).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc -pthread tests/test_moe_kv_lend_hot_profile_cpu.cpp -o t && ./t
//
// What a failure means:
//   lender     the loan could make a KV grow fail that would succeed without lending, or eat the reserve;
//   residency  a shrink left a key in a retired slot, or a plan read a slot that does not hold the routed expert
//              (on the GPU: a wrong expert, so greedy output would differ from the resident path, ndiff != 0);
//   profile    a corrupt or foreign XEH1 file was accepted, or a save was not atomic;
//   prestage   tier 2 maps a slot to bytes that are not the expert's checkpoint bytes.
#include "../src/qwen4_moe_hot_profile.hpp"
#include "../src/qwen4_moe_kv_lend.hpp"
#include "../src/qwen4_moe_residency.hpp"
#include "../src/qwen4_moe_tiers.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace xe2;

static int g_failures = 0;
#define CHECK(cond)                                                                                  \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            ++g_failures;                                                                            \
            std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);                     \
            if (g_failures > 25) std::exit(1);                                                       \
        }                                                                                            \
    } while (0)

static bool throws_with(const std::function<void()>& f, const char* needle) {
    try { f(); } catch (const std::exception& ex) { return needle == nullptr || std::string(ex.what()).find(needle) != std::string::npos; }
    return false;
}

// ---- 1. strict parser ---------------------------------------------------------------------------------------------
static void test_parser() {
    CHECK(!parse_moe_kv_lend(nullptr));
    CHECK(!parse_moe_kv_lend("0"));
    CHECK(parse_moe_kv_lend("1"));
    for (const char* bad : {"", "2", "true", "on", " 1", "1 ", "01", "-1"}) {
        CHECK(throws_with([&] { parse_moe_kv_lend(bad, "XE_MOE_KV_LEND"); }, "Fail-closed: XE_MOE_KV_LEND must be 0 or 1"));
    }
    std::puts("parser: 0/1/unset accepted, 8 malformed values fail closed");
}

static void test_lend_class_index() {
    CHECK(moe_lend_class_index({40}) == 0);
    CHECK(moe_lend_class_index({5, 35}) == 1);   // mixed 5/4-bit checkpoint whose first layer is in the small class
    CHECK(moe_lend_class_index({35, 5}) == 0);
    CHECK(moe_lend_class_index({20, 20}) == 0);  // the first class wins a tie
    CHECK(throws_with([] { (void)moe_lend_class_index({}); }, "no residency class"));
    std::puts("lend class: the class with the most layers borrows");
}

// ---- 2. geometry: hand-computed page counts ----------------------------------------------------------------------
static void test_geometry() {
    // chunk 100 B, two tensors of 30 B and 7 B per slot, 10 fixed slots, capacity 20.
    MoeLendGeometry g{10, 20, 100, {30, 7}};
    g.validate();
    CHECK(g.fixed_chunks(0) == 3);        // 300 B
    CHECK(g.fixed_chunks(1) == 1);        // 70 B
    CHECK(g.lend_chunks(0) == 0);
    CHECK(g.lend_chunks(1) == 1);         // 330 B -> 4 pages (+1); 77 B -> 1 page (+0)
    CHECK(g.lend_chunks(4) == 2);         // 420 B -> 5 (+2); 98 B -> 1 (+0)
    CHECK(g.lend_chunks(5) == 2 + 1);     // 450 B -> 5 (+2); 105 B -> 2 (+1)
    CHECK(g.lend_chunks(10) == 3 + 1);    // 600 B -> 6 (+3); 140 B -> 2 (+1)
    for (int n = 0; n < g.max_extra(); ++n) CHECK(g.lend_chunks(n) <= g.lend_chunks(n + 1));   // monotone
    for (uint64_t b = 0; b <= 6; ++b) {
        const int n = g.extra_within(b);
        CHECK(g.lend_chunks(n) <= b);
        CHECK(n == g.max_extra() || g.lend_chunks(n + 1) > b);
    }
    CHECK(moe_lend_slot_cap({1u << 20, 3u << 20}, (4ULL << 30) - (64ULL << 10)) == 1365);
    CHECK(moe_kv_lend_reserve_chunks(100) == 32 && moe_kv_lend_reserve_chunks(1600) == 100);
    CHECK(throws_with([] { MoeLendGeometry{0, 4, 100, {1}}.validate(); }, nullptr));
    CHECK(throws_with([] { MoeLendGeometry{4, 3, 100, {1}}.validate(); }, nullptr));
    CHECK(throws_with([] { MoeLendGeometry{1, 4, 100, {0}}.validate(); }, nullptr));
    std::puts("geometry: page counts match hand computation, extra_within is the exact inverse");
}

// ---- 3. lender budget against a fake pool ------------------------------------------------------------------------
// The pool has P pages. KV maps and unmaps pages; the lender lends the rest. Every KV grow runs the reclaim first, as
// Qwen4Engine::ensure_slot_kv_capacity does. The same KV trace runs without lending: success must match exactly.
static void test_lender_pool(uint64_t seed) {
    std::mt19937_64 rng(seed);
    const uint64_t P = 400 + rng() % 400;
    MoeLendGeometry g{200, 200 + 600, 1 << 21, {(1u << 20) + 4096, 700u << 10, 1u << 12}};
    MoeKvLender lend(g, moe_kv_lend_reserve_chunks(P), kMoeKvLendQuantum);
    uint64_t kv = 0, kv_plain = 0;
    uint64_t fails = 0, fails_plain = 0, grows = 0, reclaims = 0;
    for (int it = 0; it < 20000; ++it) {
        const int op = (int)(rng() % 3);
        if (op == 0) {   // forward start: grow
            const uint64_t free = P - kv - lend.lent_chunks();
            const int t = lend.grow_target(free);
            CHECK(t >= lend.lent());
            if (t > lend.lent()) {
                CHECK(kv + g.lend_chunks(t) + lend.reserve_chunks() <= P);   // growth never eats the reserve
                CHECK(t - lend.lent() >= kMoeKvLendQuantum || t == g.max_extra());
                lend.commit(t);
                ++grows;
            }
        } else if (op == 1) {   // KV grows by `need` pages (a prompt chunk)
            const uint64_t need = 1 + rng() % 48;
            const uint64_t free = P - kv - lend.lent_chunks();
            const int t = lend.reclaim_target(free, need);
            CHECK(t <= lend.lent());
            if (t < lend.lent()) { lend.commit(t); ++reclaims; }
            const uint64_t free2 = P - kv - lend.lent_chunks();
            if (P - kv >= need + lend.reserve_chunks()) CHECK(free2 >= need + lend.reserve_chunks());   // reserve restored when possible
            if (free2 >= need) kv += need; else { ++fails; CHECK(lend.lent() == 0); }   // a fail only with nothing lent
            if (P - kv_plain >= need) kv_plain += need; else ++fails_plain;
        } else {   // idle slot evicted: KV pages return
            const uint64_t back = std::min<uint64_t>(kv, rng() % 96);
            kv -= back;
            kv_plain -= back;
        }
        CHECK(kv == kv_plain);
        CHECK(kv + lend.lent_chunks() <= P);   // never more pages than the pool
    }
    CHECK(fails == fails_plain);
    CHECK(grows > 0 && reclaims > 0);
    std::printf("lender pool seed %llu: P=%llu, %llu grows, %llu reclaims, KV failures %llu == %llu without lending\n",
                (unsigned long long)seed, (unsigned long long)P, (unsigned long long)grows, (unsigned long long)reclaims,
                (unsigned long long)fails, (unsigned long long)fails_plain);
}

// Exact reserve boundary: growth by one quantum needs exactly reserve + lend_chunks(quantum) free pages.
static void test_lender_reserve_edge() {
    MoeLendGeometry g{128, 128 + 1024, 2u << 20, {1u << 20, 1u << 20}};   // 2 slots per page per tensor
    const uint64_t R = 32;
    MoeKvLender lend(g, R, 64);
    const uint64_t q = g.lend_chunks(64);   // 64 pages
    CHECK(q == 64);
    CHECK(lend.grow_target(R + q - 1) == 0);
    CHECK(lend.grow_target(R + q) == 64);
    CHECK(lend.grow_target(R) == 0);
    CHECK(lend.grow_target(0) == 0);
    lend.commit(64);
    CHECK(lend.grow_target(R + q - 1) == 64);   // under one more quantum: hysteresis holds
    CHECK(lend.grow_target(R + q) == 128);
    // reclaim: free 10, need 5 -> deficit 27 pages -> release 54 slots, rounded down to the quantum -> keep 0
    CHECK(lend.reclaim_target(10, 5) == 0);
    CHECK(lend.reclaim_target(R + 5, 5) == 64);     // free covers need + reserve: no reclaim
    CHECK(lend.reclaim_target(R + 4, 5) == 0);      // one page short: a whole quantum goes
    lend.commit(0);
    CHECK(lend.reclaim_target(0, 1000) == 0);       // nothing lent: nothing to do
    CHECK(throws_with([&] { lend.commit(-1); }, nullptr));
    CHECK(throws_with([&] { lend.commit(g.max_extra() + 1); }, nullptr));
    // At the capacity bound a partial quantum still grows to max.
    MoeLendGeometry small{128, 128 + 70, 2u << 20, {1u << 20}};
    MoeKvLender l2(small, 0, 64);
    l2.commit(64);
    CHECK(l2.grow_target(1000) == 70);
    std::puts("lender reserve edge: growth needs exactly reserve + one quantum; reclaim keeps need + reserve free");
}

// ---- 4. elastic residency with a slab-content model --------------------------------------------------------------
struct Slab {
    std::vector<int32_t> content;   // key the slot's bytes hold; -1 = never written
    explicit Slab(int S) : content(S, -1) {}
};

// Expert e of layer l "computes" a value; a plan output sums them in router order. Bitwise equality with the resident
// reference is the CPU form of ndiff = 0: the cache moves bytes between slots but never changes which expert runs.
static float expert_fn(int32_t key, int p) { return (float)((key * 2654435761u) % 9973u) * 0.001f + (float)p * 1e-7f; }

static void check_decode(Slab& sl, const MoeResidency& r, int layer, const int32_t* ids, int P, const MoeDecodePlan& plan) {
    for (const auto& ld : plan.loads) {
        CHECK(ld.slot >= 0 && ld.slot < r.active_slots());
        sl.content[ld.slot] = ld.key;
    }
    float out = 0.f, ref = 0.f;
    for (int p = 0; p < P; ++p) {
        const int s = plan.slot_ids[p];
        CHECK(s >= 0 && s < r.active_slots());
        const int32_t key = layer * r.experts() + ids[p];
        out += expert_fn(s >= 0 ? sl.content[s] : -1, p);
        ref += expert_fn(key, p);
    }
    CHECK(out == ref);
}

static void check_prefill(Slab& sl, const MoeResidency& r, int layer, const MoePrefillPlan& plan) {
    for (size_t w = 0; w < plan.waves.size(); ++w) {
        const auto& wv = plan.waves[w];
        for (const auto& ld : wv.loads) { CHECK(ld.slot < r.active_slots()); sl.content[ld.slot] = ld.key; }
        for (size_t i = 0; i < wv.experts.size(); ++i) {
            CHECK(wv.slots[i] < r.active_slots());
            CHECK(sl.content[wv.slots[i]] == layer * r.experts() + wv.experts[i]);
        }
    }
}

// Decode and prefill traffic with the window resized between forward calls (as the engine does: grow at forward start,
// shrink after a drain before KV maps pages). Skewed routing so a hot set exists.
static void test_elastic_random(bool global, bool rrip, uint64_t seed) {
    std::mt19937_64 rng(seed);
    const int L = 6, E = 128, W = 16, top_k = 8;
    const int F = 2 * W;
    const int s_base = global ? 64 + F + 64 + 40 : L * 64 + F;
    const int s_max = s_base + 4 * 64;
    MoeResidency r(L, E, s_max, W, global, -1, rrip);
    r.set_active_slots(s_base);
    r.check_invariants();
    Slab sl(s_max);
    uint64_t clock = 1;
    int resizes = 0, evicted_total = 0;
    auto draw = [&](int32_t* ids, int M) {
        for (int m = 0; m < M; ++m) {
            std::set<int> used;
            for (int k = 0; k < top_k; ++k) {
                int e;
                do { e = (rng() % 4 == 0) ? (int)(rng() % E) : (int)(rng() % 24); } while (!used.insert(e).second);
                ids[m * top_k + k] = e;
            }
        }
    };
    for (int it = 0; it < 1500; ++it) {
        if (it % 25 == 0) {
            const int n = s_base + 64 * (int)(rng() % 5);
            std::vector<int32_t> keyed_retired;
            for (int s = n; s < r.active_slots(); ++s) if (sl.content[s] >= 0 && r.slot_of(sl.content[s] / E, sl.content[s] % E) == s) keyed_retired.push_back(sl.content[s]);
            const std::vector<int32_t> ev = r.set_active_slots(n);
            CHECK(std::multiset<int32_t>(ev.begin(), ev.end()) == std::multiset<int32_t>(keyed_retired.begin(), keyed_retired.end()));
            for (int32_t k : ev) CHECK(!r.resident(k / E, k % E));
            r.check_invariants();
            evicted_total += (int)ev.size();
            ++resizes;
        }
        const bool pre = rng() % 6 == 0;
        for (int l = 0; l < L; ++l) {
            if (pre) {
                const int M = 16 + (int)(rng() % 48);
                std::vector<int32_t> ids((size_t)M * top_k);
                draw(ids.data(), M);
                const MoePrefillPlan plan = r.plan_prefill(l, ids.data(), M * top_k, top_k, clock);
                check_prefill(sl, r, l, plan);
            } else {
                const int M = 1 + (int)(rng() % 4);   // concurrent rows share one step
                std::vector<int32_t> ids((size_t)M * top_k);
                draw(ids.data(), M);
                const MoeDecodePlan plan = r.route_decode(l, ids.data(), M * top_k, top_k, clock);
                check_decode(sl, r, l, ids.data(), M * top_k, plan);
            }
        }
        r.check_invariants();
        clock += pre ? 64 : 4;
    }
    CHECK(resizes > 0 && evicted_total > 0);
    CHECK(throws_with([&] { r.set_active_slots(s_max + 1); }, "capacity"));
    CHECK(throws_with([&] { r.set_active_slots(global ? 64 + F + 63 : L * 64 + F - 1); }, "MoeResidency"));
    std::printf("elastic %s%s seed %llu: %d resizes, %d keys evicted by shrinks, every plan bit-exact vs resident\n",
                global ? "global" : "per-layer", rrip ? "+rrip" : "", (unsigned long long)seed, resizes, evicted_total);
}

// After a shrink the survivors keep their LRU order: the next decode misses evict them oldest first.
static void test_eviction_order_after_shrink() {
    const int L = 1, E = 1024, W = 32, top_k = 8;   // F = 64: global minimum S = 192
    const int s_max = 320, s_base = 256;
    MoeResidency r(L, E, s_max, W, true);
    r.set_active_slots(s_base);
    Slab sl(s_max);
    std::map<int32_t, uint64_t> last_use;
    uint64_t clock = 1;
    int next_e = 0;
    auto step = [&](std::vector<int32_t> ids, bool expect_lru) {
        // test-side LRU prediction among resident keys not used by this step
        std::set<int32_t> step_keys(ids.begin(), ids.end());
        std::vector<std::pair<uint64_t, int32_t>> cands;
        for (auto [k, t] : last_use) if (r.resident(0, k) && !step_keys.count(k)) cands.push_back({t, k});
        std::sort(cands.begin(), cands.end());
        std::vector<int32_t> prev(r.slots(), -1);
        for (int s = 0; s < r.active_slots(); ++s) prev[s] = sl.content[s];
        const MoeDecodePlan plan = r.route_decode(0, ids.data(), (int)ids.size(), top_k, clock);
        check_decode(sl, r, 0, ids.data(), (int)ids.size(), plan);
        if (expect_lru && r.free_count() == 0) {
            size_t vi = 0;
            for (const auto& ld : plan.loads) {
                if (prev[ld.slot] < 0) continue;   // was a free slot
                CHECK(vi < cands.size() && prev[ld.slot] == cands[vi].second);
                ++vi;
            }
        }
        for (size_t i = 0; i < ids.size(); ++i) last_use[ids[i]] = clock * 64 + i;
        ++clock;
    };
    // Fill the cache: 32 steps x 8 new experts = 256 keys.
    for (int i = 0; i < 32; ++i) {
        std::vector<int32_t> ids;
        for (int k = 0; k < top_k; ++k) ids.push_back(next_e++);
        step(ids, false);
    }
    CHECK(r.free_count() == 0);
    // Touch a scattered subset so the LRU order differs from the slot order.
    for (int i = 0; i < 8; ++i) step({i * 31 % 256, i * 17 % 256 + 1, 200 + i, 3 * i + 50, 7 * i + 100, 255 - i, 128 + i, 64 + 2 * i}, false);
    const std::vector<int32_t> ev = r.set_active_slots(192);
    CHECK(ev.size() == 64);
    for (int32_t k : ev) last_use.erase(k);
    r.check_invariants();
    // Survivors fill the window; new misses must evict exactly in LRU order.
    for (int i = 0; i < 20; ++i) {
        std::vector<int32_t> ids;
        for (int k = 0; k < top_k; ++k) ids.push_back(next_e++);
        step(ids, true);
    }
    r.check_invariants();
    std::puts("eviction order: after a shrink of 64 slots the next 160 misses evict survivors in exact LRU order");
}

// ---- 5. warm start ------------------------------------------------------------------------------------------------
static void test_warm_start() {
    const int L = 4, E = 64, W = 16, top_k = 8;
    MoeHotProfile prof(0x1234, L, E);
    std::mt19937_64 rng(5);
    for (int it = 0; it < 4000; ++it) {
        const int l = (int)(rng() % L);
        int32_t ids[top_k];
        for (int k = 0; k < top_k; ++k) ids[k] = (int32_t)((l * 7 + (int)(rng() % 20) * (k + 1)) % E);
        prof.record(l, ids, top_k);
    }
    const std::vector<int32_t> ranked = prof.ranked_keys();
    CHECK(!ranked.empty());
    for (size_t i = 1; i < ranked.size(); ++i) {
        const uint32_t a = prof.count(ranked[i - 1] / E, ranked[i - 1] % E), b = prof.count(ranked[i] / E, ranked[i] % E);
        CHECK(a > b || (a == b && ranked[i - 1] < ranked[i]));
    }
    // global: the top S - F keys land, nothing else; the float stays free
    {
        const int S = 64 + 32 + 64 + 30;
        MoeResidency r(L, E, S, W, true);
        uint64_t min_clock = 0;
        const std::vector<MoeLoad> loads = r.warm_start(ranked, min_clock);
        const size_t want = std::min<size_t>(ranked.size(), (size_t)(S - 2 * W));
        CHECK(loads.size() == want);
        std::set<int32_t> loaded;
        for (const auto& ld : loads) loaded.insert(ld.key);
        for (size_t i = 0; i < ranked.size(); ++i) CHECK((i < want) == (loaded.count(ranked[i]) == 1));
        CHECK(r.free_count() == S - (int)want);
        CHECK(min_clock * (uint64_t)L >= want);
        r.check_invariants();
        CHECK(throws_with([&] { uint64_t c; r.warm_start(ranked, c); }, "not empty"));
        // Real use from min_clock on: the coldest warm key goes first, a used key outlives every unused warm key.
        Slab sl(S);
        for (const auto& ld : loads) sl.content[ld.slot] = ld.key;
        const int32_t hot_key = ranked[want - 1];   // the coldest warm key, now used
        int32_t ids[top_k];
        ids[0] = hot_key % E;
        int fill = 1;
        for (int e = 0; e < E && fill < top_k; ++e) if (e != ids[0] && !r.resident(hot_key / E, e)) ids[fill++] = e;
        CHECK(fill == top_k);
        uint64_t clock = min_clock;
        const MoeDecodePlan p1 = r.route_decode(hot_key / E, ids, top_k, top_k, clock);
        check_decode(sl, r, hot_key / E, ids, top_k, p1);
        CHECK(r.resident(hot_key / E, hot_key % E));
        // Keep missing until every unused warm key is gone: once the free list is empty the victims are exactly the
        // unused warm keys, coldest first (ranked[want-2], ranked[want-3], ...), and never the used hot_key.
        int expect = (int)want - 2;
        int evicted_warm = 0;
        for (int round = 0; round < 400 && expect >= 0; ++round) {
            const int layer = round % L;
            int32_t miss[top_k];
            int n = 0;
            for (int e = 0; e < E && n < top_k; ++e) if (!r.resident(layer, e)) miss[n++] = e;
            if (n < top_k) continue;
            const std::vector<int32_t> prev(sl.content);
            const MoeDecodePlan p = r.route_decode(layer, miss, top_k, top_k, ++clock);
            check_decode(sl, r, layer, miss, top_k, p);
            for (const auto& ld : p.loads) {
                if (prev[ld.slot] < 0 || expect < 0) continue;   // a free slot, or warm keys exhausted
                CHECK(prev[ld.slot] == ranked[(size_t)expect]);
                --expect;
                ++evicted_warm;
            }
        }
        CHECK(expect < 0 && evicted_warm == (int)want - 1);   // hot_key (used) outlived every unused warm key
        r.check_invariants();
    }
    // per-layer: every layer within its quota
    {
        const int S = L * 70 + 32;
        MoeResidency r(L, E, S, W, false);
        uint64_t mc = 0;
        r.warm_start(ranked, mc);
        for (int l = 0; l < L; ++l) CHECK(r.owned(l) <= r.quota());
        r.check_invariants();
    }
    // rrip and elastic window: warm start fills the active window only
    {
        const int S = 64 + 32 + 64 + 100;
        MoeResidency r(L, E, S + 128, W, true, -1, true);
        r.set_active_slots(S);
        uint64_t mc = 0;
        const auto loads = r.warm_start(ranked, mc);
        for (const auto& ld : loads) CHECK(ld.slot < S);
        r.check_invariants();
    }
    {
        MoeResidency r(L, E, 200, W, true);
        uint64_t mc = 0;
        CHECK(throws_with([&] { const int32_t bad[] = {5, L * E}; r.warm_start(bad, mc); }, "out of range"));
        MoeResidency r2(L, E, 200, W, true);
        CHECK(throws_with([&] { const int32_t dup[] = {5, 6, 5}; r2.warm_start(dup, mc); }, "duplicate"));
    }
    // warm start puts hottest keys in lowest physical slots and refill=true refills freed tail slots only.
    {
        const int S = 64 + 32 + 64 + 64;
        MoeResidency r(L, E, S, W, true);
        uint64_t min_clock = 0;
        const auto first = r.warm_start(ranked, min_clock);
        CHECK(!first.empty() && first.back().key == ranked[0] && first.back().slot == 0);
        CHECK(first.front().slot == (int)first.size() - 1);
        const int shrunk = (int)first.size() - 16;
        (void)r.set_active_slots(shrunk);
        r.set_active_slots(S);
        uint64_t rw_clock = min_clock + 10;
        const auto refilled = r.warm_start(ranked, rw_clock, /*refill=*/true);
        CHECK(refilled.size() == 16 && rw_clock == min_clock + 10);
        for (const auto& ld : refilled) CHECK(ld.slot >= shrunk && ld.slot < shrunk + 16);
        r.check_invariants();
    }
    std::puts("warm start: hottest S-F keys resident at token 0, coldest warm key evicted first, used keys outlive warm ones");
}

// ---- 6. XEH1 profile file ------------------------------------------------------------------------------------------
static std::string g_dir;

static void test_profile_format() {
    const int L = 5, E = 32;
    const uint64_t H = 0xDEADBEEFCAFEF00DULL;
    MoeHotProfile p(H, L, E);
    const int32_t ids[] = {3, 9, 3, 31, 0, 3};
    p.record(2, ids, 6);
    p.record(4, ids + 2, 3);
    CHECK(p.count(2, 3) == 3 && p.count(4, 3) == 1 && p.count(2, 31) == 1 && p.pairs() == 9);
    CHECK(throws_with([&] { const int32_t bad[] = {32}; p.record(0, bad, 1); }, "Fail-closed: router produced expert id 32"));
    CHECK(throws_with([&] { p.record(5, ids, 1); }, "out of range"));
    const std::vector<uint8_t> img = p.serialize();
    CHECK(img.size() == 36 + 4u * L * E);
    CHECK(img[0] == 'X' && img[1] == 'E' && img[2] == 'H' && img[3] == '1');
    const MoeHotProfile q = MoeHotProfile::parse(img, H, L, E, "img");
    CHECK(q.serialize() == img);
    CHECK(q.ranked_keys() == p.ranked_keys());
    // Every byte of the file is covered: flipping any byte fails closed (header fields by their own check, counts and
    // the trailer by the CRC).
    int rejected = 0;
    for (size_t i = 0; i < img.size(); ++i) {
        std::vector<uint8_t> bad = img;
        bad[i] ^= 0x5A;
        rejected += throws_with([&] { MoeHotProfile::parse(bad, H, L, E, "img"); }, "Fail-closed: hot-expert profile");
    }
    CHECK(rejected == (int)img.size());
    std::vector<uint8_t> cut(img.begin(), img.end() - 1);
    CHECK(throws_with([&] { MoeHotProfile::parse(cut, H, L, E, "img"); }, "size"));
    CHECK(throws_with([&] { MoeHotProfile::parse(std::span<const uint8_t>(img.data(), 10), H, L, E, "img"); }, "truncated"));
    CHECK(throws_with([&] { MoeHotProfile::parse(img, H ^ 1, L, E, "img"); }, "different model"));
    CHECK(throws_with([&] { MoeHotProfile::parse(img, H, L + 1, E, "img"); }, "size"));
    // Same byte size, other shape: the shape check names it.
    MoeHotProfile t(H, 10, 16);
    CHECK(throws_with([&] { MoeHotProfile::parse(t.serialize(), H, 5, 32, "img"); }, "shape 10 layers x 16 experts"));
    // Version bump with a valid CRC is still rejected.
    std::vector<uint8_t> v2 = img;
    v2[4] = 2;
    const uint32_t crc = xe_crc32c(v2.data(), v2.size() - 4);
    std::memcpy(v2.data() + v2.size() - 4, &crc, 4);
    CHECK(throws_with([&] { MoeHotProfile::parse(v2, H, L, E, "img"); }, "version 2"));
    // Saturation halves every count and keeps the order.
    MoeHotProfile s(H, 1, 4);
    {
        std::vector<uint8_t> raw = s.serialize();
        const uint32_t big = UINT32_MAX, small = 1000;
        std::memcpy(raw.data() + 32 + 0, &big, 4);
        std::memcpy(raw.data() + 32 + 4, &small, 4);
        const uint32_t c2 = xe_crc32c(raw.data(), raw.size() - 4);
        std::memcpy(raw.data() + raw.size() - 4, &c2, 4);
        MoeHotProfile sat = MoeHotProfile::parse(raw, H, 1, 4, "sat");
        const int32_t z[] = {0};
        sat.record(0, z, 1);
        CHECK(sat.count(0, 0) == UINT32_MAX / 2 + 1 && sat.count(0, 1) == 500);
        CHECK(sat.ranked_keys().front() == 0);
    }
    std::printf("XEH1: round trip exact; %d/%zu single-byte corruptions, truncation, foreign model, shape and version fail closed\n",
                rejected, img.size());
}

static void test_profile_atomic_io() {
    const int L = 3, E = 16;
    const uint64_t H = 77;
    const std::string path = g_dir + "/hot.xeh1";
    std::filesystem::remove(path);
    CHECK(!MoeHotProfile::load(path, H, L, E).has_value());   // first run
    MoeHotProfile p(H, L, E);
    const int32_t ids[] = {1, 2, 3, 1};
    p.record(1, ids, 4);
    p.save_atomic(path);
    CHECK(!std::filesystem::exists(path + ".tmp"));
    auto r1 = MoeHotProfile::load(path, H, L, E);
    CHECK(r1 && r1->serialize() == p.serialize());
    // A stale .tmp from a crashed save never affects the live file, and the next save replaces both.
    { std::ofstream(path + ".tmp", std::ios::binary) << "garbage from a crash"; }
    auto r2 = MoeHotProfile::load(path, H, L, E);
    CHECK(r2 && r2->serialize() == p.serialize());
    p.record(2, ids, 2);
    p.save_atomic(path);
    CHECK(!std::filesystem::exists(path + ".tmp"));
    auto r3 = MoeHotProfile::load(path, H, L, E);
    CHECK(r3 && r3->pairs() == 6 && r3->count(2, 1) == 1);
    // On-disk corruption and a foreign model fail closed at load.
    {
        std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(40);
        f.put('\x7f');
    }
    CHECK(throws_with([&] { MoeHotProfile::load(path, H, L, E); }, "CRC32C mismatch"));
    p.save_atomic(path);
    CHECK(throws_with([&] { MoeHotProfile::load(path, H + 1, L, E); }, "different model"));
    // An unwritable directory reports the failed step and leaves no .tmp behind.
    CHECK(throws_with([&] { p.save_atomic(g_dir + "/no-such-dir/hot.xeh1"); }, "cannot create"));
    // Identity: path canonicalisation, layer range and signatures all bind.
    const uint64_t a = moe_hot_profile_identity(g_dir, 0, 40, 256, 8, {"gu:3", "dn:4"});
    CHECK(a == moe_hot_profile_identity(g_dir + "/.", 0, 40, 256, 8, {"gu:3", "dn:4"}));
    CHECK(a != moe_hot_profile_identity(g_dir, 0, 20, 256, 8, {"gu:3", "dn:4"}));
    CHECK(a != moe_hot_profile_identity(g_dir, 0, 40, 256, 8, {"gu:4", "dn:4"}));
    CHECK(a != moe_hot_profile_identity(g_dir + "/other", 0, 40, 256, 8, {"gu:3", "dn:4"}));
    std::filesystem::remove(path);
    std::puts("XEH1 I/O: missing = first run, atomic rename leaves no .tmp, stale .tmp harmless, on-disk corruption fails closed");
}

// ---- 7. tier-2 pre-staging over a real file -------------------------------------------------------------------------
static uint8_t* heap_alloc(size_t n) {
    void* p = nullptr;
    if (posix_memalign(&p, kMoeIoAlign, n) != 0) std::abort();
    std::memset(p, 0xA5, n);
    return static_cast<uint8_t*>(p);
}

static void test_prestage() {
    const int L = 3, E = 16, T = 2;
    const size_t pe[T] = {8192 + 8, 4096 + 8};
    const std::string path = g_dir + "/prestage_shard.bin";
    std::vector<std::vector<MoeColdRow>> cold(L);
    uint64_t off = 1234;
    for (int l = 0; l < L; ++l)
        for (int t = 0; t < T; ++t) { cold[l].push_back({0, off, pe[t]}); off += (uint64_t)E * pe[t] + 40; }
    std::vector<uint8_t> bytes(off);
    std::mt19937_64 rng(3);
    for (auto& b : bytes) b = (uint8_t)rng();
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()), (std::streamsize)bytes.size());
    const int host_slots = 10;
    MoeTierStore st(E, cold, {path}, host_slots, 4, heap_alloc, nullptr, 3, "buffered");
    // Ranking: 14 keys hottest first, one duplicate-free list; key 5 already in tier 2 (a prior decode miss).
    const int warm_layer = 0, warm_e = 5;
    {
        std::vector<const uint8_t*> out(T);
        st.resolve_decode(warm_layer, &warm_e, 1, out.data());
    }
    const std::vector<int32_t> ranked = {17, 5, 33, 2, 40, 18, 7, 47, 30, 1, 9, 21, 44, 12};
    MoeIoPlan io;
    const size_t n = st.start_prestage(ranked, io);
    CHECK(n == (size_t)host_slots - 1);   // one slot already held key 5
    st.finish_io();
    st.host().check_invariants();
    std::vector<int32_t> staged;
    for (int32_t k : ranked) if (k != warm_layer * E + warm_e && staged.size() < n) staged.push_back(k);
    {   // LRU order: the earlier decode miss is oldest, then the staged keys coldest first, the hottest at the tail.
        const MoeHostTier snap = st.host();
        MoeHostTier probe = st.host();
        const uint64_t ep = 1u << 30;
        std::vector<int32_t> order;
        for (int i = 0; i < host_slots; ++i) {
            const int v = probe.take_victim(ep);
            CHECK(v >= 0);
            if (v < 0) break;
            order.push_back(snap.key_of(v));
            probe.pin(v, ep);
        }
        std::vector<int32_t> want = {warm_layer * E + warm_e};
        for (size_t i = staged.size(); i-- > 0;) want.push_back(staged[i]);
        CHECK(order == want);
    }
    for (int32_t k : staged) {
        std::vector<const uint8_t*> src(T);
        int slot = -1;
        CHECK(st.try_acquire_tier2(k / E, k % E, src.data(), slot));
        for (int t = 0; t < T; ++t) {
            const auto& row = cold[(size_t)(k / E)][(size_t)t];
            CHECK(std::memcmp(src[(size_t)t], bytes.data() + row.base_off + (uint64_t)(k % E) * row.per_expert, row.per_expert) == 0);
        }
        st.release_tier2_hold(slot);
    }
    CHECK(st.stats_prestage().t3_reads == n);
    // No free slot left: a second pre-stage queues nothing; a bad key fails closed; pending I/O is refused.
    MoeIoPlan io2;
    CHECK(st.start_prestage(ranked, io2) == 0);
    CHECK(throws_with([&] { const int32_t bad[] = {L * E}; MoeIoPlan io3; st.reset(); st.start_prestage(bad, io3); }, "out of range"));
    {
        st.reset();
        MoeIoPlan a, b;
        const int32_t one[] = {3};
        const int32_t two[] = {4};
        CHECK(st.start_prestage(one, a) == 1);
        CHECK(throws_with([&] { st.start_prestage(two, b); }, "already pending"));
        st.finish_io();
    }
    std::filesystem::remove(path);
    std::printf("prestage: %zu experts read async into free tier-2 slots, bytes match the checkpoint, LRU order hottest-last\n", n);
}

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    char tmpl[] = "/tmp/xe_kvlend_XXXXXX";
    if (const char* d = std::getenv("XE_TIER_TEST_DIR")) {
        g_dir = d;
    } else {
        const char* made = mkdtemp(tmpl);
        if (made == nullptr) { std::perror("mkdtemp"); return 1; }
        g_dir = made;
    }
    test_parser();
    test_lend_class_index();
    test_geometry();
    for (uint64_t seed : {1, 2, 3, 4}) test_lender_pool(seed);
    test_lender_reserve_edge();
    test_elastic_random(true, false, 11);
    test_elastic_random(true, true, 12);
    test_elastic_random(false, false, 13);
    test_eviction_order_after_shrink();
    test_warm_start();
    test_profile_format();
    test_profile_atomic_io();
    test_prestage();
    if (!std::getenv("XE_TIER_TEST_DIR")) std::filesystem::remove_all(g_dir);
    if (g_failures) { std::fprintf(stderr, "%d check(s) failed\n", g_failures); return 1; }
    std::puts("ALL MOE KV-LEND / HOT-PROFILE CHECKS PASSED");
    return 0;
}
