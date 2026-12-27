// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Union residency of the routed-expert tiers (src/qwen4_moe_union.hpp): fill order, hole/victim planning, background
// tier-3 reads, speculative VRAM residents, and a byte-checked end-to-end run in which decode never reads tier 3.
#include "qwen4_moe_residency.hpp"
#include "qwen4_moe_tiers.hpp"

#include <cstdio>
#include <map>
#include <random>

using namespace xe2;

static int g_checks = 0;
#define CHECK(c, m) do { ++g_checks; if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, m); return 1; } } while (0)

static uint8_t byte_of(int key, size_t i) { return (uint8_t)((unsigned)key * 131u + i * 7u + (i >> 8)); }

struct Fixture {
    int L, E;
    size_t per;
    std::string path;
    std::vector<std::vector<uint8_t>> mem;
    std::vector<uint8_t*> aligned;
    Fixture(int l, int e, size_t p) : L(l), E(e), per(p) {
        char t[] = "/tmp/xe_moe_union_XXXXXX";
        const int fd = ::mkstemp(t);
        if (fd < 0) throw std::runtime_error("mkstemp");
        path = t;
        std::vector<uint8_t> b(per);
        for (int k = 0; k < L * E; ++k) {
            for (size_t i = 0; i < per; ++i) b[i] = byte_of(k, i);
            if (::write(fd, b.data(), per) != (ssize_t)per) throw std::runtime_error("write");
        }
        ::close(fd);
    }
    ~Fixture() { ::unlink(path.c_str()); }
    std::unique_ptr<MoeTierStore> store(int slots) {
        std::vector<std::vector<MoeColdRow>> cold((size_t)L);
        for (int l = 0; l < L; ++l) cold[(size_t)l].push_back({0u, (uint64_t)l * E * per, per});
        return std::make_unique<MoeTierStore>(E, cold, std::vector<std::string>{path}, slots, 8, [this](size_t n) {
            mem.emplace_back(n + 4096);
            const auto a = (reinterpret_cast<uintptr_t>(mem.back().data()) + 4095u) & ~uintptr_t(4095u);
            return reinterpret_cast<uint8_t*>(a);
        }, nullptr, 2);
    }
    bool same(const uint8_t* p, int key) const {
        for (size_t i = 0; i < per; ++i) if (p[i] != byte_of(key, i)) return false;
        return true;
    }
};

static int test_policy() {
    CHECK(moe_union_parse_switch(nullptr) && moe_union_parse_switch("1") && !moe_union_parse_switch("0"), "switch values");
    bool threw = false;
    try { (void)moe_union_parse_switch("yes"); } catch (const std::exception&) { threw = true; }
    CHECK(threw, "XE_MOE_UNION fails closed on anything but 0/1");

    const std::vector<int32_t> ranked{5, 2};
    const auto o = moe_union_order(ranked, 2, 4);
    CHECK((o == std::vector<int32_t>{5, 2, 0, 4, 1, 6, 3, 7}), "ranked keys first, then an even share of every layer");

    // VRAM {0,1}, RAM {1,2,3}: 1 is a duplicate; 4 and 5 are holes.
    const int freq[6] = {9, 8, 1, 4, 3, 2};
    auto plan = [&](int free_slots, int moves) {
        return moe_union_plan(2, 3, free_slots, moves, [](int l, int e) { return l * 3 + e <= 1; },
                              [](int l, int e) { const int k = l * 3 + e; return k >= 1 && k <= 3; }, [](int) { return false; },
                              [&](int l, int e) { return freq[l * 3 + e]; });
    };
    auto m = plan(0, 8);
    CHECK(m.size() == 2 && m[0].fill == 4 && m[0].drop == 1, "the hottest hole takes the duplicate");
    CHECK(m[1].fill == 5 && m[1].drop == 2, "the next hole displaces a strictly colder expert");
    CHECK(plan(0, 1).size() == 1, "move budget");
    m = plan(1, 8);
    CHECK(m[0].drop == -1 && m[1].drop == 1, "free slots go first");
    const auto flat = moe_union_plan(1, 3, 0, 8, [](int, int) { return false; }, [](int, int e) { return e < 2; },
                                     [](int) { return false; }, [](int, int) { return 1; });
    CHECK(flat.empty(), "equal heat never swaps (no churn)");
    return 0;
}

static int test_speculative() {
    const int L = 4, E = 256, W = 32, S = 640;
    const int prob = qwen4_prob_slots(L, S, W, true, true);
    MoeResidency r(L, E, S, W, true, -1, false, prob, true, 2, true);
    uint64_t clock = 0;
    const auto loads = r.warm_start(moe_union_order({}, L, E), clock);
    std::vector<int32_t> spec;
    for (const auto& ld : loads) spec.push_back(ld.key);
    r.mark_speculative(spec);
    const int n0 = r.speculative();
    CHECK(n0 == (int)loads.size() && r.free_count() == r.float_slots(), "every filled slot is speculative, the float stays free");
    r.check_invariants();

    std::vector<int32_t> ids{0, 1, 2, 3, 4, 5, 6, 7};
    auto p = r.route_decode(0, ids.data(), 8, 8, clock);
    CHECK(p.loads.empty() && r.speculative() == n0 - 8, "a speculative resident is a hit and stops being speculative");
    for (int i = 0; i < 8; ++i) ids[(size_t)i] = 200 + i;
    p = r.route_decode(0, ids.data(), 8, 8, clock + 1);
    CHECK(p.loads.size() == 8 && r.speculative() == n0 - 16, "a miss takes a speculative slot");
    for (const auto& ld : p.loads) CHECK(ld.evicted_key == -1 || ld.evicted_key / E == 0, "it comes from the same layer");
    for (int e = 0; e < 8; ++e) CHECK(r.resident(0, e), "routed experts are not displaced while speculative ones remain");
    CHECK(r.free_count() == r.float_slots(), "the float is untouched");
    r.check_invariants();

    // A prefill chunk keeps its experts within the layer's unchanged share.
    const int owned = r.owned(1);
    std::vector<int32_t> pre;
    for (int t = 0; t < 16; ++t) for (int k = 0; k < 8; ++k) pre.push_back(160 + (t * 8 + k) % 64);
    const auto pp = r.plan_prefill(1, pre.data(), (int)pre.size(), 8, clock + 2);
    CHECK(pp.n_misses == 64 && r.owned(1) == owned, "prefill swaps speculative residents one for one");
    for (int e = 160; e < 224; ++e) CHECK(r.resident(1, e), "every prompt expert stays resident");
    r.check_invariants();

    std::mt19937 rng(7);
    for (int step = 0; step < 3000; ++step) {
        const int l = step % L;
        std::vector<int32_t> v;
        while (v.size() < 8) { const int e = (int)(rng() % E); if (std::find(v.begin(), v.end(), e) == v.end()) v.push_back(e); }
        const auto q = r.route_decode(l, v.data(), 8, 8, clock + 18 + (uint64_t)step);
        for (int i = 0; i < 8; ++i) CHECK(q.slot_ids[i] >= 0 && q.slot_ids[i] < S, "slot range");
        if (step % 100 == 0) r.check_invariants();
    }
    CHECK(r.speculative() == 0, "speculative residents drain first");
    r.reset();
    CHECK(r.speculative() == 0 && r.free_count() == r.active_slots(), "reset");
    r.check_invariants();
    return 0;
}

static int test_backfill() {
    Fixture fx(2, 32, 5000);
    auto st = fx.store(16);
    st->enable_backfill(2);
    auto* bf = st->backfill();
    bf->set_demand(true);   // workers may not start: every read stays queued
    for (int k = 0; k < 16; ++k) {
        const int s = st->host().take_free_unpinned(UINT64_MAX);
        CHECK(s >= 0, "free slot");
        st->backfill_queue(k, s);
    }
    CHECK(st->host().unheld_free() == 0 && st->host().resident() == 0, "queued reads hold their slots, unmapped");
    const auto no_l1 = [](int) { return false; };
    int ex[2] = {3, 20};
    const uint8_t* out[2] = {};
    MoeIoPlan io;
    st->backfill_settle(0, ex, 2);
    CHECK(!bf->pending(3) && bf->pending(4), "demand cancels its own queued read");
    st->prepare_decode_ex(0, ex, 2, out, io, true, true, no_l1);
    CHECK(io.n_t3 == 2 && bf->in_flight() == 14, "a second miss takes the slot of the coldest queued read");
    st->run_decode_io(io, 0, 2);
    CHECK(fx.same(out[0], 3) && fx.same(out[1], 20), "demand bytes");
    bf->wait_all();
    st->backfill_commit();
    CHECK(bf->empty() && st->host().resident() == 16, "finished reads are mapped");
    st->host().check_invariants();
    for (int e = 0; e < 15; ++e) {
        ex[0] = e;
        st->prepare_decode_ex(0, ex, 1, out, io, true, true, no_l1);
        CHECK(io.n_t3 == 0 && fx.same(out[0], e), "background bytes match the checkpoint");
    }
    CHECK(st->backfill_release_slot(14) < 0, "a slot this step reads cannot be released");
    CHECK(st->backfill_release_slot(2) >= 0 && st->host().lookup(2) < 0, "an idle slot can");
    st->backfill_queue(40, st->host().take_free_unpinned(st->epoch()));
    st->reset();
    CHECK(bf->empty() && st->host().resident() == 0 && st->host().unheld_free() == 16, "reset drops reads and holds");
    st->host().check_invariants();

    CHECK(::truncate(fx.path.c_str(), 4096) == 0, "truncate the checkpoint");
    st->backfill_queue(50, st->host().take_free_unpinned(UINT64_MAX));
    bf->wait_all();
    bool threw = false;
    try { st->backfill_commit(); } catch (const std::exception&) { threw = true; }
    CHECK(threw, "a failed background read is reported, never mapped");
    CHECK(st->host().lookup(50) < 0, "no mapping after the failure");
    CHECK(st->host().unheld_free() == 16, "a failed background read releases its hold");
    st->reset();
    return 0;
}

// VRAM + RAM slots >= experts: decode misses are served from RAM and every slot holds the right bytes. The only tier-3
// demand read left is an expert evicted earlier in the same step.
static int test_no_tier3() {
    const int L = 3, E = 256, W = 32, S = 520, H = 400;
    Fixture fx(L, E, 4096);
    auto st = fx.store(H);
    st->enable_backfill(3);
    const int prob = qwen4_prob_slots(L, S, W, true, true);
    MoeResidency r(L, E, S, W, true, -1, false, prob, true, 2, true);
    const auto order = moe_union_order({}, L, E);
    uint64_t clock = 0;
    const auto loads = r.warm_start(order, clock);
    std::vector<int> vram((size_t)S, -1);
    std::vector<int32_t> spec;
    for (const auto& ld : loads) { vram[(size_t)ld.slot] = ld.key; spec.push_back(ld.key); }
    r.mark_speculative(spec);
    std::vector<int32_t> rest;
    for (int32_t k : order) if (!r.resident(k / E, k % E)) rest.push_back(k);
    rest.insert(rest.end(), spec.begin(), spec.end());
    for (int32_t k : rest) {
        const int s = st->host().take_free_unpinned(UINT64_MAX);
        if (s < 0) break;
        st->backfill_queue(k, s);
    }
    st->backfill()->wait_all();
    st->backfill_commit();
    st->backfill()->set_max_running(1);
    const auto in_l1 = [&](int k) { return r.resident(k / E, k % E); };
    std::mt19937 rng(11);
    std::vector<const uint8_t*> src(8);
    MoeIoPlan io;
    uint64_t promoted = 0;
    for (int step = 0; step < 1500; ++step) {
        for (int l = 0; l < L; ++l) {
            st->backfill_commit();
            if (l == 0) {
                const auto mv = moe_union_plan(L, E, st->host().unheld_free(), 16,
                    [&](int m, int e) { return r.resident(m, e); }, [&](int m, int e) { return st->host().lookup(m * E + e) >= 0; },
                    [&](int k) { return st->backfill()->pending(k); }, [&](int m, int e) { return (int)r.hit_freq(m, e); });
                for (const auto& m : mv) {
                    const int s = m.drop >= 0 ? st->backfill_release_slot(m.drop) : st->host().take_free_unpinned(st->epoch());
                    if (s >= 0) st->backfill_queue(m.fill, s);
                }
                st->backfill()->wait_all();   // a real step lasts longer than these reads
            }
            std::vector<int32_t> v;
            const int base = (step / 200 * 40) % E;   // the hot set drifts
            while (v.size() < 8) {
                const int e = (base + (int)(rng() % (rng() % 8 ? 60 : E))) % E;
                if (std::find(v.begin(), v.end(), e) == v.end()) v.push_back(e);
            }
            const auto p = r.route_decode(l, v.data(), 8, 8, clock + 1 + (uint64_t)step);
            if (!p.loads.empty()) {
                std::vector<int> ex;
                for (const auto& ld : p.loads) ex.push_back(ld.key % E);
                st->backfill_settle(l, ex.data(), (int)ex.size());
                st->prepare_decode_ex(l, ex.data(), (int)ex.size(), src.data(), io, true, true, in_l1);
                st->run_decode_io(io, 0, (int)ex.size());
                for (size_t i = 0; i < p.loads.size(); ++i) {
                    CHECK(fx.same(src[i], p.loads[i].key), "tier-2 bytes");
                    vram[(size_t)p.loads[i].slot] = p.loads[i].key;
                    ++promoted;
                }
            }
            for (int i = 0; i < 8; ++i) CHECK(vram[(size_t)p.slot_ids[i]] == l * E + v[(size_t)i], "slot holds the routed expert");
        }
        if (step % 100 == 0) { st->host().check_invariants(); r.check_invariants(); }
    }
    CHECK(promoted > 500 && st->stats_decode().t3_reads * 100 <= promoted, "RAM serves at least 99% of the decode misses");
    std::printf("union: %llu tier-2 loads, %llu tier-3 demand reads, %llu background reads (%llu waited for)\n", (unsigned long long)promoted, (unsigned long long)st->stats_decode().t3_reads,
                (unsigned long long)st->backfill()->landed(), (unsigned long long)st->backfill()->waits());
    return 0;
}

// Issue #524: PRE_COLD must not map an expert still owned by an unreaped union backfill read, while still admitting
// independent staged experts so a subsequent decode hits both without re-reading tier 3.
static int test_precold_backfill_ownership() {
    Fixture fx(2, 8, 4096);
    auto st = fx.store(4);
    st->enable_backfill(1);
    const int e = 2, e_ind = 3;
    const int key = 8 + e, key_ind = 8 + e_ind;
    st->backfill_queue(key, st->host().take_free_unpinned(UINT64_MAX));
    st->backfill()->wait_all();
    MoePreColdStage stage;
    stage.init(2, st->slot_bytes());
    stage.target_layer = 1;
    stage.experts = {e, e_ind};
    st->fill_read_jobs(1, e, stage.slot_ptrs[0], stage.jobs);
    st->fill_read_jobs(1, e_ind, stage.slot_ptrs[1], stage.jobs);
    MoePreadPool pool(1);
    pool.run(stage.jobs.data(), stage.jobs.size());
    const int ex[2] = {e, e_ind};
    const auto no_l1 = [](int) { return false; };
    const size_t hits = st->ingest_pre_cold_batch(1, ex, 2, stage, no_l1);
    CHECK(hits == 1, "PRE_COLD skips pending backfill expert and admits independent expert");
    CHECK(st->host().lookup(key) < 0 && st->host().lookup(key_ind) >= 0, "only independent expert mapped before settle");
    bool threw = false;
    try { st->backfill_settle(1, ex, 2); } catch (const std::exception&) { threw = true; }
    CHECK(!threw, "backfill_settle does not throw on overlapping PRE_COLD batch");
    CHECK(st->host().lookup(key) >= 0 && st->host().lookup(key_ind) >= 0, "both experts resident after settle");
    const uint8_t* out[2] = {};
    MoeIoPlan io;
    st->prepare_decode_ex(1, ex, 2, out, io, true, true, no_l1);
    CHECK(io.n_t3 == 0 && fx.same(out[0], key) && fx.same(out[1], key_ind), "subsequent decode hits both experts with exact bytes");
    st->host().check_invariants();
    return 0;
}

int main() {
    if (test_policy() || test_speculative() || test_backfill() || test_no_tier3() || test_precold_backfill_ownership()) return 1;
    std::printf("QWEN4-MOE-UNION-PASS (%d checks)\n", g_checks);
    return 0;
}
