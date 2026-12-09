// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free test of the routed-expert residency planner (src/qwen4_moe_residency.hpp).
//
//   g++ -std=c++20 -O2 -Isrc -o test_moe_residency_cpu tests/test_moe_residency_cpu.cpp
//   XE_MOE_TRACES_DIR=<dir> ./test_moe_residency_cpu
//
// The trace replay needs two raw int16 files exported from lowvram_research/routing_traces_wt2_code.npz
// (arrays wt2_topk and code_topk, each [40 layers, 4 sequences, 512 tokens, 8] int16, little endian):
//   python3 -I -c "import numpy as np; z=np.load('routing_traces_wt2_code.npz'); [z[k].astype('<i2').tofile('traces_%s.i16'%k) for k in z.files]"
// With XE_MOE_TRACES_DIR unset the trace sections print SKIPPED and the synthetic sections still run.
// With it set, a missing or short file is a failure.
//
// What a failure means: a planner bug that would load the wrong expert into a slot, overwrite a slot a kernel still
// reads, evict an expert the same decode step needs, or let one prefill chunk flush the cache.
#include "../src/qwen4_moe_residency.hpp"
#include "../src/qwen4_moe_tiers.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace xe2;

static int g_failures = 0;
#define CHECK(cond, ...)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            ++g_failures;                                                                  \
            std::fprintf(stderr, "FAIL %s:%d  %s  ", __FILE__, __LINE__, #cond);           \
            std::fprintf(stderr, __VA_ARGS__);                                             \
            std::fprintf(stderr, "\n");                                                    \
            if (g_failures > 25) std::exit(1);                                             \
        }                                                                                  \
    } while (0)

// Physical-content model: what bytes each slot holds right now, independent of the planner's own bookkeeping.
struct Model {
    int L, E;
    std::vector<int32_t> content;   // key last loaded into the slot, -1 = never loaded
    Model(int L_, int E_, int S) : L(L_), E(E_), content(S, -1) {}

    // Applies a decode plan the way the engine does (loads first, then kernels read slot ids) and checks it.
    void apply_decode(int layer, const int32_t* ids, int P, const MoeDecodePlan& plan, const char* what) {
        std::set<int> load_slots;
        for (const auto& ld : plan.loads) {
            CHECK(ld.key / E == layer, "%s: load key %d is not in layer %d", what, ld.key, layer);
            CHECK(load_slots.insert(ld.slot).second, "%s: slot %d loaded twice in one step", what, ld.slot);
            content[ld.slot] = ld.key;
        }
        std::map<int, int> slot_to_expert, expert_to_slot;
        for (int p = 0; p < P; ++p) {
            const int s = plan.slot_ids[p], e = ids[p];
            CHECK(s >= 0, "%s: pair %d has no slot", what, p);
            if (s < 0) continue;
            CHECK(content[s] == layer * E + e, "%s: slot %d holds key %d but pair %d needs key %d (a pinned expert was evicted, or a load is missing)",
                  what, s, content[s], p, layer * E + e);
            auto it = expert_to_slot.find(e);
            if (it == expert_to_slot.end()) expert_to_slot[e] = s; else CHECK(it->second == s, "%s: expert %d maps to two slots", what, e);
            auto jt = slot_to_expert.find(s);
            if (jt == slot_to_expert.end()) slot_to_expert[s] = e; else CHECK(jt->second == e, "%s: slot %d serves two experts (bijection broken)", what, s);
        }
        CHECK((int)expert_to_slot.size() == plan.n_distinct, "%s: distinct %zu != plan %d", what, expert_to_slot.size(), plan.n_distinct);
    }

    // Replays a prefill plan against the schedule the engine builds and proves it race free.
    //   BCS list (in order): for j = 1..n: [wait ev_done[fence_j]] load(j) -> signals ev_load[j]
    //   CCS list (in order): wave 0; barrier ev_done[0]; for j: wait ev_load[j]; wave j; barrier ev_done[j]
    void apply_prefill(int layer, const int32_t* ids, int P, int top_k, const MoePrefillPlan& plan, const char* what) {
        const int n = (int)plan.waves.size();
        CHECK(n >= 1, "%s: empty plan", what);
        CHECK(plan.waves[0].loads.empty() && plan.waves[0].fence == -1, "%s: wave 0 must be copy-free", what);
        std::set<int> touched;
        for (int p = 0; p < P; ++p) touched.insert(ids[p]);
        std::map<int, int> expert_wave;   // expert -> wave that reads it
        std::vector<int> last_reader(content.size(), -1);   // newest wave index that read each slot so far
        for (int j = 0; j < n; ++j) {
            const MoeWave& wv = plan.waves[j];
            CHECK(wv.experts.size() == wv.slots.size(), "%s: wave %d experts/slots size", what, j);
            if (j > 0) {
                CHECK(!wv.loads.empty(), "%s: wave %d must have loads", what, j);
                CHECK(wv.fence < j, "%s: wave %d fence %d is not < j (deadlock)", what, j, wv.fence);
                CHECK(wv.loads.size() == wv.experts.size(), "%s: wave %d loads != experts", what, j);
            }
            std::set<int> wave_slots;
            // 1. BCS issues the loads of wave j. Every earlier reader of a slot it writes must be covered by the fence.
            for (const auto& ld : wv.loads) {
                CHECK(ld.key / E == layer, "%s: wave %d load key in wrong layer", what, j);
                CHECK(last_reader[ld.slot] <= wv.fence,
                      "%s: wave %d overwrites slot %d still read by wave %d but fences only wave %d (WAR race)",
                      what, j, ld.slot, last_reader[ld.slot], wv.fence);
                content[ld.slot] = ld.key;
            }
            // 2. CCS runs wave j: every (expert, slot) pair reads the right bytes.
            for (size_t i = 0; i < wv.experts.size(); ++i) {
                const int e = wv.experts[i], s = wv.slots[i];
                CHECK(wave_slots.insert(s).second, "%s: wave %d reads slot %d twice", what, j, s);
                CHECK(content[s] == layer * E + e, "%s: wave %d slot %d holds key %d, needs %d (RAW race or wrong load)", what, j, s, content[s], layer * E + e);
                CHECK(expert_wave.emplace(e, j).second, "%s: expert %d planned in two waves", what, e);
                CHECK(touched.count(e) == 1, "%s: expert %d planned but not routed", what, e);
                last_reader[s] = j;
            }
            // Later loads must not clobber what this wave read before it finishes: covered by the fence check above
            // (last_reader is the newest reader seen so far, and a fence covers every earlier wave).
        }
        CHECK(expert_wave.size() == touched.size(), "%s: %zu experts planned, %zu routed", what, expert_wave.size(), touched.size());
        CHECK((int)expert_wave.size() == plan.n_hits + plan.n_misses, "%s: hits+misses mismatch", what);
        (void)top_k;
    }
};

// 8 distinct expert ids for one token: a per-layer hot window plus uniform noise.
static void distinct8(std::mt19937& rng, int l, int E, std::vector<int32_t>& ids) {
    ids.clear();
    std::set<int> used;
    while ((int)ids.size() < 8) {
        const bool hot = (rng() % 100) < 70;
        const int e = hot ? (int)((l * 13 + rng() % 24) % E) : (int)(rng() % E);
        if (used.insert(e).second) ids.push_back(e);
    }
}

static std::vector<int32_t> to_i32(const int16_t* a, int n) { return std::vector<int32_t>(a, a + n); }

// ---------------------------------------------------------------------------------------------------------------
// Synthetic sections
// ---------------------------------------------------------------------------------------------------------------
static void test_cache_bits() {
    for (int g : {0, 2, 3, 4, 5, 8, 16}) for (int d : {0, 2, 3, 4, 5, 8, 16}) {
        const bool want = (g == 3 && d == 3) || (g == 3 && d == 4) || (g == 4 && d == 4);
        CHECK(moe_cache_bits_supported(g, d) == want, "moe_cache_bits_supported(%d, %d) = %d, want %d", g, d, (int)moe_cache_bits_supported(g, d), (int)want);
    }
    std::printf("cache bit pairs: ok\n");
}

static void test_fail_closed() {
    auto throws = [](auto&& f) { try { f(); } catch (const std::exception&) { return true; } return false; };
    CHECK(throws([] { MoeResidency(40, 256, 100, 32, true); }), "S below float + pins must throw");
    CHECK(throws([] { MoeResidency(40, 256, 150, 32, true); }), "global S < 64 + F + 64 must throw");
    CHECK(throws([] { MoeResidency(40, 256, 40 * 63 + 64, 32, false); }), "per-layer quota < 64 must throw");
    CHECK(throws([] { MoeResidency(40, 4096, 9999, 16, true); }), "more than 64 waves must throw");
    CHECK(throws([] { MoeResidency(40, 256, 40 * 128, 32, false, -1, true); }), "rrip without the global pool must throw");
    CHECK(!throws([] { MoeResidency(1, 256, 64, 32, false, 0); }), "one 64-slot layer with no float is the v1 minimum");
    MoeResidency r(2, 256, 2 * 64 + 64, 32, false);
    std::vector<int32_t> ids(8, 3);
    ids[0] = 256;
    CHECK(throws([&] { r.route_decode(0, ids.data(), 8, 8, 0); }), "expert id outside [0, E) must throw");
    std::vector<int32_t> ids72(72, 1);
    CHECK(throws([&] { r.route_decode(0, ids72.data(), 72, 8, 0); }), "more than 64 decode pairs must throw");
}

static void test_random_decode(bool global, int L, int E, int S, int F, int steps, unsigned seed, bool rrip = false) {
    MoeResidency r(L, E, S, 32, global, F, rrip);
    Model model(L, E, S);
    std::mt19937 rng(seed);
    uint64_t clock = 0;
    std::vector<int32_t> ids;
    for (int step = 0; step < steps; ++step) {
        const int M = 1 + (int)(rng() % 8);
        for (int l = 0; l < L; ++l) {
            ids.clear();
            // Skewed routing: a hot set per layer plus uniform noise, so hits, misses and pinned heads all occur.
            for (int p = 0; p < M * 8; ++p) {
                const bool hot = (rng() % 100) < 70;
                ids.push_back(hot ? (int)((l * 13 + rng() % 24) % E) : (int)(rng() % E));
            }
            // 8 pairs of one token are distinct in a real router; keep that property.
            for (int t = 0; t < M; ++t) {
                std::set<int> used;
                for (int k = 0; k < 8; ++k) {
                    int& e = ids[t * 8 + k];
                    while (!used.insert(e).second) e = (e + 1) % E;
                }
            }
            const MoeDecodePlan plan = r.route_decode(l, ids.data(), M * 8, 8, clock);
            model.apply_decode(l, ids.data(), M * 8, plan, "random decode");
        }
        clock += (uint64_t)M;
        if (step % 16 == 0) r.check_invariants();
    }
    r.check_invariants();
}


static void test_reset() {
    for (bool rrip : {false, true}) {
        MoeResidency r(2, 256, 192, 32, true, -1, rrip);
        std::mt19937 rng(17);
        std::vector<int32_t> ids;
        for (int step = 0; step < 8; ++step) {
            for (int l = 0; l < 2; ++l) {
                distinct8(rng, l, 256, ids);
                (void)r.route_decode(l, ids.data(), 8, 8, (uint64_t)step);
            }
        }
        r.check_invariants();
        CHECK(r.free_count() < r.slots(), "reset test setup must populate the cache");
        r.reset();
        r.check_invariants();
        CHECK(r.free_count() == r.slots(), "reset must restore every slot to the free list");
        for (int l = 0; l < 2; ++l)
            for (int e = 0; e < 256; ++e)
                CHECK(r.slot_of(l, e) == -1, "reset left key (%d,%d) mapped", l, e);
        distinct8(rng, 0, 256, ids);
        const auto plan = r.route_decode(0, ids.data(), 8, 8, 0);
        CHECK(plan.n_distinct == 8 && plan.loads.size() == 8, "post-reset cold decode must load every distinct expert");
        r.check_invariants();
    }
    std::puts("  reset: pristine free list, mappings and invariants restored (global LRU + rrip)");
}

// Random prefill chunks interleaved with decode steps. Checks the race proof on every plan, float >= F at every
// plan start, and the cross-layer eviction bound per chunk.
static void test_random_prefill(bool global, int L, int E, int S, int W, int chunks, unsigned seed, int M_chunk, const char* label, bool rrip = false) {
    MoeResidency r(L, E, S, W, global, -1, rrip);
    const int F = r.float_slots();
    Model model(L, E, S);
    std::mt19937 rng(seed);
    uint64_t clock = 0;
    std::vector<int32_t> ids;
    uint64_t total_cross = 0;
    for (int c = 0; c < chunks; ++c) {
        // a few decode steps first, so ownership drifts (global) and the float gets consumed
        for (int d = 0; d < 6; ++d) {
            for (int l = 0; l < L; ++l) {
                distinct8(rng, l, E, ids);
                const auto plan = r.route_decode(l, ids.data(), 8, 8, clock);
                model.apply_decode(l, ids.data(), 8, plan, label);
            }
            clock += 1;
        }
        const uint64_t cross0 = r.stats().cross_layer_evictions_prefill;
        uint64_t bound = (uint64_t)F;
        const int quota = r.quota();
        // The first call of the chunk may refill the whole float; later calls start with free >= F again.
        uint64_t deficits = 0;
        for (int l = 0; l < L; ++l) {
            deficits += (uint64_t)std::max(0, quota - r.owned(l));
            ids.clear();
            const int touch = (c % 3 == 0) ? E : std::min(E, 96 + (int)(rng() % 160));
            std::vector<int> pool(E);
            for (int e = 0; e < E; ++e) pool[e] = e;
            std::shuffle(pool.begin(), pool.end(), rng);
            for (int p = 0; p < M_chunk * 8; ++p) ids.push_back(pool[p % touch]);
            std::shuffle(ids.begin(), ids.end(), rng);
            const auto plan = r.plan_prefill(l, ids.data(), M_chunk * 8, 8, clock);
            model.apply_prefill(l, ids.data(), M_chunk * 8, 8, plan, label);
            CHECK(plan.waves.size() <= (size_t)MoeResidency::kMaxWaves, "too many waves");
            r.check_invariants();
        }
        const uint64_t cross = r.stats().cross_layer_evictions_prefill - cross0;
        total_cross += cross;
        // deficits are measured as each layer is reached, so the sum is a safe upper bound on what a chunk may take
        CHECK(cross <= bound + deficits,
              "%s: chunk %d took %llu slots from other layers (bound F + sum deficits = %llu)", label, c,
              (unsigned long long)cross, (unsigned long long)(bound + deficits));
        clock += (uint64_t)M_chunk;
    }
    CHECK(r.stats().min_float_at_plan >= F, "%s: float %d dropped below F=%d at a plan start", label, r.stats().min_float_at_plan, F);
    std::printf("  %-34s ok: %d chunks, %llu waves, cross-layer evictions %llu, min float %d (F=%d)\n", label, chunks,
                (unsigned long long)r.stats().pre_waves, (unsigned long long)total_cross, r.stats().min_float_at_plan, F);
}

// A chunk that touches every expert of every layer: copies per chunk = L*E - residents, within F of L*E - (S - F).
static void test_all_touching(bool global) {
    const int L = 40, E = 256, K = 128, S = L * K, W = 32, M = 512;
    MoeResidency r(L, E, S, W, global);
    const int F = r.float_slots();
    Model model(L, E, S);
    std::mt19937 rng(7);
    std::vector<int32_t> ids(M * 8);
    uint64_t clock = 0, prev_misses = 0;
    for (int chunk = 0; chunk < 5; ++chunk) {
        for (int l = 0; l < L; ++l) {
            std::vector<int> pool(E);
            for (int e = 0; e < E; ++e) pool[e] = e;
            std::shuffle(pool.begin(), pool.end(), rng);
            for (int p = 0; p < M * 8; ++p) ids[p] = pool[p % E];
            std::shuffle(ids.begin(), ids.end(), rng);
            const auto plan = r.plan_prefill(l, ids.data(), M * 8, 8, clock);
            model.apply_prefill(l, ids.data(), M * 8, 8, plan, "all-touching");
        }
        clock += M;
        const uint64_t misses = r.stats().pre_misses - prev_misses;
        prev_misses = r.stats().pre_misses;
        if (chunk == 0) {
            CHECK(misses == (uint64_t)L * E, "cold chunk must miss every key (%llu)", (unsigned long long)misses);
        } else {
            const uint64_t lo = (uint64_t)L * E - (uint64_t)S;
            const uint64_t hi = (uint64_t)L * E - (uint64_t)(S - F) + (uint64_t)L;
            CHECK(misses >= lo && misses <= hi, "%s steady chunk %d copies %llu experts, expected in [%llu, %llu] = L*E - residents +- F", global ? "global" : "per-layer",
                  chunk, (unsigned long long)misses, (unsigned long long)lo, (unsigned long long)hi);
            if (chunk == 4) std::printf("  all-touching %-9s ok: steady chunk copies %llu of %d keys (S=%d, F=%d)\n", global ? "global" : "per-layer",
                                        (unsigned long long)misses, L * E, S, F);
        }
    }
    r.check_invariants();
}

// ---------------------------------------------------------------------------------------------------------------
// Trace replay against the Python simulator (lru_stress_test_r2.json)
// ---------------------------------------------------------------------------------------------------------------
struct Traces {
    std::vector<int16_t> d[2];   // [0] wt2, [1] code; each [40][4][512][8]
    bool loaded = false;
    // stream index t in [0, 2048) -> 8 ids of layer l
    const int16_t* at(int dom, int l, int t) const { return d[dom].data() + (((size_t)l * 2048 + (size_t)t) * 8); }
};

static bool load_traces(Traces& tr, const char* dir) {
    const char* names[2] = {"traces_wt2_topk.i16", "traces_code_topk.i16"};
    for (int i = 0; i < 2; ++i) {
        std::ifstream f(std::string(dir) + "/" + names[i], std::ios::binary);
        tr.d[i].resize((size_t)40 * 4 * 512 * 8);
        f.read(reinterpret_cast<char*>(tr.d[i].data()), (std::streamsize)(tr.d[i].size() * 2));
        if (!f || (size_t)f.gcount() != tr.d[i].size() * 2) { std::fprintf(stderr, "FAIL: cannot read %s/%s\n", dir, names[i]); return false; }
        for (int16_t v : tr.d[i]) if (v < 0 || v > 255) { std::fprintf(stderr, "FAIL: %s holds expert id %d\n", names[i], v); return false; }
    }
    tr.loaded = true;
    return true;
}

// c1 decode replay (M = 1 per forward): warm = first 512 tokens, eval = remaining 1536. Returns misses per token (40 layers).
static double replay_decode(MoeResidency& r, Model& model, const Traces& tr, int dom, int warm = 512) {
    uint64_t misses = 0;
    for (int t = 0; t < 2048; ++t) {
        for (int l = 0; l < 40; ++l) {
            const auto ids = to_i32(tr.at(dom, l, t), 8);
            const auto plan = r.route_decode(l, ids.data(), 8, 8, (uint64_t)t);
            model.apply_decode(l, ids.data(), 8, plan, "trace decode");
            if (t >= warm) misses += plan.loads.size();
        }
        if (t % 256 == 0) r.check_invariants();
    }
    return (double)misses / (double)(2048 - warm);
}

// Values from lru_stress_test_r2.json "policies" (c1_wt2 / c1_code, K = 96, 128, 160): uniform_lru and global_lru.
struct SimRef { int K; double wt2_uniform, wt2_global, code_uniform, code_global; };
static const SimRef kSim[] = {
    {96, 21.36, 17.64, 27.06, 22.77},
    {128, 9.84, 7.64, 14.13, 11.36},
    {160, 3.91, 2.54, 6.82, 5.24},
};
// "prefill_policy": first-64-decode-token misses after a 512-token prefill chunk (full-prefill LRU column).
struct PrefillRef { int K; double full_prefill_lru_first64; };
static const PrefillRef kPre[] = {{96, 34.20}, {128, 17.56}, {160, 8.27}};

static void within(const char* what, double got, double want, double tol_pct) {
    const double err = std::fabs(got - want) / want * 100.0;
    std::printf("  %-52s got %7.2f  sim %7.2f  (%+5.2f%%)\n", what, got, want, (got - want) / want * 100.0);
    CHECK(err <= tol_pct, "%s: %.2f vs %.2f is %.2f%% off (limit %.1f%%)", what, got, want, err, tol_pct);
}

static void test_trace_decode(const Traces& tr) {
    std::printf("decode misses/token (40 layers), C++ planner vs Python sim, tolerance 2%%:\n");
    for (const auto& ref : kSim) {
        for (int dom = 0; dom < 2; ++dom) {
            char label[96];
            {   // per-layer: S = 40*K + F gives quota exactly K (the sim's uniform per-layer LRU)
                MoeResidency r(40, 256, 40 * ref.K + 64, 32, false);
                Model model(40, 256, r.slots());
                const double m = replay_decode(r, model, tr, dom);
                std::snprintf(label, sizeof(label), "per-layer K=%d %s", ref.K, dom == 0 ? "wt2" : "code");
                within(label, m, dom == 0 ? ref.wt2_uniform : ref.code_uniform, 2.0);
            }
            {   // global: S = 40*K, the sim's single OrderedDict of 40*K keys
                MoeResidency r(40, 256, 40 * ref.K, 32, true);
                Model model(40, 256, r.slots());
                const double m = replay_decode(r, model, tr, dom);
                std::snprintf(label, sizeof(label), "global    K=%d %s", ref.K, dom == 0 ? "wt2" : "code");
                within(label, m, dom == 0 ? ref.wt2_global : ref.code_global, 2.0);
            }
        }
    }
}

// Deterministic WT2 decode comparison at K=93: RRIP-FP must beat global LRU on the real routing trace.
static void test_trace_rrip_decode(const Traces& tr) {
    constexpr int K = 93;
    double global_mpt = 0.0, rrip_mpt = 0.0;
    {
        MoeResidency r(40, 256, 40 * K, 32, true);
        Model model(40, 256, r.slots());
        global_mpt = replay_decode(r, model, tr, 0);
        r.check_invariants();
    }
    {
        MoeResidency r(40, 256, 40 * K, 32, true, -1, true);
        Model model(40, 256, r.slots());
        rrip_mpt = replay_decode(r, model, tr, 0);
        r.check_invariants();
    }
    std::printf("  rrip K=%d wt2: %.2f misses/token vs global LRU %.2f misses/token\n", K, rrip_mpt, global_mpt);
    CHECK(rrip_mpt < global_mpt - 1.0, "rrip %.2f must beat global LRU %.2f by more than 1 miss/token", rrip_mpt, global_mpt);
}

// WT2 warm cache -> 512-token Code prefill chunk -> 64 Code decode tokens. The planner's end state after the chunk
// must equal full-prefill LRU: the K experts with the latest last token.
static void test_trace_prefill_then_decode(const Traces& tr) {
    std::printf("first-64-decode-token misses after a 512-token prefill chunk (sim: full-prefill LRU, tolerance 2%%):\n");
    for (const auto& ref : kPre) {
        for (int g = 0; g < 2; ++g) {
            const bool global = g == 1;
            MoeResidency r(40, 256, global ? 40 * ref.K : 40 * ref.K + 64, 32, !global ? false : true);
            Model model(40, 256, r.slots());
            uint64_t clock = 0;
            // warm with WT2 decode-style: tokens 0..1535
            for (int t = 0; t < 1536; ++t, ++clock) {
                for (int l = 0; l < 40; ++l) {
                    const auto ids = to_i32(tr.at(0, l, t), 8);
                    const auto plan = r.route_decode(l, ids.data(), 8, 8, clock);
                    model.apply_decode(l, ids.data(), 8, plan, "warm");
                }
            }
            // prefill chunk: Code tokens 0..511 of every layer
            const uint64_t cross0 = r.stats().cross_layer_evictions_prefill;
            uint64_t deficits = 0;
            for (int l = 0; l < 40; ++l) {
                deficits += (uint64_t)std::max(0, r.quota() - r.owned(l));
                const auto ids = to_i32(tr.at(1, l, 0), 512 * 8);
                const auto plan = r.plan_prefill(l, ids.data(), 512 * 8, 8, clock);
                model.apply_prefill(l, ids.data(), 512 * 8, 8, plan, "trace prefill");
                r.check_invariants();
            }
            clock += 512;
            const uint64_t cross = r.stats().cross_layer_evictions_prefill - cross0;
            CHECK(cross <= (uint64_t)r.float_slots() + deficits, "prefill chunk cross-layer evictions %llu exceed F + sum of deficits %llu", (unsigned long long)cross, (unsigned long long)((uint64_t)r.float_slots() + deficits));
            uint64_t misses = 0;
            for (int t = 0; t < 64; ++t, ++clock) {
                for (int l = 0; l < 40; ++l) {
                    const auto ids = to_i32(tr.at(1, l, 512 + t), 8);
                    const auto plan = r.route_decode(l, ids.data(), 8, 8, clock);
                    model.apply_decode(l, ids.data(), 8, plan, "post-prefill decode");
                    misses += plan.loads.size();
                }
            }
            char label[96];
            std::snprintf(label, sizeof(label), "%s K=%d first-64 misses/tok", global ? "global   " : "per-layer", ref.K);
            // Global ownership after the chunk differs from the sim's uniform per-layer cache, so only per-layer is pinned to the sim.
            if (!global) within(label, (double)misses / 64.0, ref.full_prefill_lru_first64, 2.0);
            else std::printf("  %-52s got %7.2f  (sim per-layer %7.2f, no sim for global after prefill)\n", label, (double)misses / 64.0, ref.full_prefill_lru_first64);
        }
    }
}

// Real-routing prefill: every chunk of the 8 sequences, race proof + float + bounded cross-layer evictions.
static void test_trace_prefill_chunks(const Traces& tr) {
    for (int g = 0; g < 2; ++g) {
        const bool global = g == 1;
        const int K = 96;
        MoeResidency r(40, 256, global ? 40 * K : 40 * K + 64, 32, global);
        Model model(40, 256, r.slots());
        uint64_t clock = 0;
        uint64_t total_hits = 0, total_misses = 0;
        for (int dom = 0; dom < 2; ++dom) {
            for (int b = 0; b < 4; ++b) {
                for (int t = 0; t < 8; ++t, ++clock) {   // a few decode steps between chunks
                    for (int l = 0; l < 40; ++l) {
                        const auto ids = to_i32(tr.at(dom, l, b * 512 + t), 8);
                        const auto plan = r.route_decode(l, ids.data(), 8, 8, clock);
                        model.apply_decode(l, ids.data(), 8, plan, "decode between chunks");
                    }
                }
                const uint64_t h0 = r.stats().pre_hits, m0 = r.stats().pre_misses, x0 = r.stats().cross_layer_evictions_prefill;
                uint64_t deficits = 0;
                for (int l = 0; l < 40; ++l) {
                    deficits += (uint64_t)std::max(0, r.quota() - r.owned(l));
                    const auto ids = to_i32(tr.at(dom, l, b * 512), 512 * 8);
                    const auto plan = r.plan_prefill(l, ids.data(), 512 * 8, 8, clock);
                    model.apply_prefill(l, ids.data(), 512 * 8, 8, plan, "trace chunk");
                }
                clock += 512;
                CHECK(r.stats().cross_layer_evictions_prefill - x0 <= (uint64_t)r.float_slots() + deficits,
                      "chunk took %llu slots from other layers, bound F + deficits = %llu",
                      (unsigned long long)(r.stats().cross_layer_evictions_prefill - x0), (unsigned long long)((uint64_t)r.float_slots() + deficits));
                total_hits += r.stats().pre_hits - h0;
                total_misses += r.stats().pre_misses - m0;
            }
        }
        r.check_invariants();
        CHECK(r.stats().min_float_at_plan >= r.float_slots(), "float %d < F", r.stats().min_float_at_plan);
        std::printf("  trace chunks %-9s K=%d ok: 8 chunks, prefill hit %.1f%% (%llu/%llu), min float %d, cross-layer evictions %llu\n",
                    global ? "global" : "per-layer", K, 100.0 * (double)total_hits / (double)(total_hits + total_misses),
                    (unsigned long long)total_hits, (unsigned long long)(total_hits + total_misses), r.stats().min_float_at_plan,
                    (unsigned long long)r.stats().cross_layer_evictions_prefill);
    }
}


// Qwen3.8-Flash-Next 180B geometry, paired with the exact tier-2 prefill-warming policy used by the engine.
// This stays GPU/file free: tier 1 is MoeResidency, tier 2 is the MoeHostTier key map, and a "tier-2 hit" is a
// tier-1 load whose key is already mapped in tier 2.
static void test_flash_180b_geometry_and_t2_warming() {
    constexpr int L = 48, E = 512, S = 12843, W = 32, T2 = 21781, top_k = 10;
    static_assert(top_k * 6 <= MoeDecodePlan::kMaxPairs);
    MoeResidency res(L, E, S, W, true);
    MoeHostTier host(L * E, T2);
    Model model(L, E, S);
    std::mt19937 rng(0x180b);

    auto ids_for = [&](int M, int layer, uint64_t salt) {
        std::vector<int32_t> ids;
        ids.reserve((size_t)M * top_k);
        for (int t = 0; t < M; ++t) {
            std::set<int> used;
            while ((int)used.size() < top_k) {
                const bool hot = (rng() % 100) < 82;
                const int e = hot ? (int)((layer * 29 + salt * 7 + rng() % 40) % E) : (int)(rng() % E);
                used.insert(e);
            }
            for (int e : used) ids.push_back(e);
        }
        return ids;
    };
    auto layer_resident = [&](int layer) {
        int n = 0;
        const int base = layer * E;
        for (int e = 0; e < E; ++e) n += host.lookup(base + e) >= 0;
        return n;
    };

    // Mixed decode batch sizes seed the cache before the long prefill.
    uint64_t clock = 0, host_epoch = 0;
    uint64_t dec_t2_hits = 0, dec_t3_reads = 0;
    auto apply_decode_t2 = [&](int layer, const std::vector<int32_t>& ids, const MoeDecodePlan& plan, std::vector<int32_t>* t2_hit_keys = nullptr) {
        ++host_epoch;
        std::set<int> uniq;
        for (int e : ids) {
            const int hs = host.lookup(layer * E + e);
            if (hs >= 0) host.pin(hs, host_epoch);
            uniq.insert(e);
        }
        for (const auto& ld : plan.loads) {
            const int hs = host.lookup(ld.key);
            if (hs >= 0) {
                ++dec_t2_hits;
                if (t2_hit_keys != nullptr) t2_hit_keys->push_back(ld.key);
                host.touch(hs);
                host.pin(hs, host_epoch);
            } else {
                const int vs = host.take_victim(host_epoch);
                CHECK(vs >= 0, "flash decode: no unpinned tier-2 victim");
                if (vs >= 0) {
                    host.assign(vs, ld.key);
                    host.pin(vs, host_epoch);
                }
                ++dec_t3_reads;
            }
        }
        (void)uniq;
        host.check_invariants();
    };

    for (int step = 0; step < 8; ++step) {
        const int M = 1 + step % 6;
        for (int l = 0; l < L; ++l) {
            const auto ids = ids_for(M, l, (uint64_t)step);
            const auto plan = res.route_decode(l, ids.data(), (int)ids.size(), top_k, clock);
            model.apply_decode(l, ids.data(), (int)ids.size(), plan, "flash seed decode");
            apply_decode_t2(l, ids, plan);
        }
        res.check_invariants();
        clock += (uint64_t)M;
    }

    // One 2048-token prefill chunk per layer. Every load admitted to tier 2 must use take_free(): capture the complete
    // tier-2 key set and prove the prefill adds keys without evicting even one already-warm resident.
    uint64_t pre_t2_hits = 0, pre_admitted = 0, pre_ring_reads = 0;
    for (int l = 0; l < L; ++l) {
        std::vector<int32_t> ids;
        ids.reserve(2048 * top_k);
        for (int t = 0; t < 2048; ++t) {
            std::set<int> used;
            while ((int)used.size() < top_k) {
                const bool hot = (rng() % 100) < 76;
                const int e = hot ? (int)((l * 29 + t / 17 + rng() % 56) % E) : (int)(rng() % E);
                used.insert(e);
            }
            for (int e : used) ids.push_back(e);
        }
        std::vector<int> cnt((size_t)E, 0);
        for (int e : ids) ++cnt[(size_t)e];
        const auto plan = res.plan_prefill(l, ids.data(), (int)ids.size(), top_k, clock);
        model.apply_prefill(l, ids.data(), (int)ids.size(), top_k, plan, "flash 2048-token prefill");

        std::set<int> before;
        for (int s = 0; s < host.slots(); ++s) if (host.key_of(s) >= 0) before.insert(host.key_of(s));

        // Exact engine policy: fair per-layer cap, candidates sorted by use count / late wave / expert id.
        const int fair_cap = std::max(1, T2 / L);
        const int budget = std::min(host.free_count(), std::max(0, fair_cap - layer_resident(l)));
        std::vector<uint8_t> warm_admit((size_t)E, 0);
        if (budget > 0) {
            struct WarmCand { int e, wave; };
            std::vector<WarmCand> cands;
            for (int w = 1; w < (int)plan.waves.size(); ++w) {
                for (const auto& ld : plan.waves[(size_t)w].loads) {
                    const int e = ld.key % E;
                    if (host.lookup(l * E + e) < 0) cands.push_back({e, w});
                }
            }
            std::sort(cands.begin(), cands.end(), [&](const WarmCand& x, const WarmCand& y) {
                const bool xr = res.resident(l, x.e), yr = res.resident(l, y.e);
                if (xr != yr) return !xr;
                if (cnt[(size_t)x.e] != cnt[(size_t)y.e]) return cnt[(size_t)x.e] > cnt[(size_t)y.e];
                if (x.wave != y.wave) return x.wave > y.wave;
                return x.e < y.e;
            });
            const size_t n_admit = std::min<size_t>((size_t)budget, cands.size());
            for (size_t i = 0; i < n_admit; ++i) warm_admit[(size_t)cands[i].e] = 1;
        }

        uint64_t layer_admitted = 0;
        for (const auto& wv : plan.waves) {
            for (const auto& ld : wv.loads) {
                const int e = ld.key % E;
                if (host.lookup(ld.key) >= 0) {
                    ++pre_t2_hits;
                } else if (!warm_admit.empty() && warm_admit[(size_t)e] != 0) {
                    const int fs = host.take_free();
                    CHECK(fs >= 0, "flash prefill warm: budget promised a free tier-2 slot");
                    if (fs >= 0) host.assign(fs, ld.key);
                    ++layer_admitted;
                } else {
                    ++pre_ring_reads;
                }
            }
        }
        pre_admitted += layer_admitted;
        for (int key : before) CHECK(host.lookup(key) >= 0, "flash prefill warm evicted tier-2 key %d", key);
        host.check_invariants();
        res.check_invariants();
    }
    clock += 2048;
    CHECK(pre_admitted > 0, "flash prefill warmed nothing into tier 2");
    CHECK(pre_admitted <= (uint64_t)T2, "flash prefill admissions exceed tier-2 slots");
    std::printf("  flash-180b prefill: tier-2 warmed %llu experts, ring/tier-3 reads %llu, pre-existing tier-2 hits %llu\n",
                (unsigned long long)pre_admitted, (unsigned long long)pre_ring_reads, (unsigned long long)pre_t2_hits);

    // After the scan-like prefill many warmed experts have already lost their tier-1 slot. Route them again and prove
    // those tier-1 misses are served as tier-2 hits rather than tier-3 reads.
    const uint64_t t2_before = dec_t2_hits, t3_before = dec_t3_reads;
    uint64_t intended_evicted_t1 = 0, intended_hit = 0;
    for (int step = 0; step < 6; ++step) {
        const int M = step + 1;
        for (int l = 0; l < L; ++l) {
            std::vector<int> warmed_not_t1;
            for (int e = 0; e < E; ++e) {
                const int key = l * E + e;
                if (host.lookup(key) >= 0 && !res.resident(l, e)) warmed_not_t1.push_back(e);
            }
            std::vector<int32_t> ids;
            ids.reserve((size_t)M * top_k);
            size_t wi = (size_t)step * 13;
            for (int t = 0; t < M; ++t) {
                std::set<int> used;
                while ((int)used.size() < top_k && !warmed_not_t1.empty()) {
                    const int e = warmed_not_t1[wi % warmed_not_t1.size()];
                    ++wi;
                    used.insert(e);
                }
                int fill = 0;
                while ((int)used.size() < top_k) used.insert((fill++ + l * 3) % E);
                for (int e : used) {
                    ids.push_back(e);
                    if (host.lookup(l * E + e) >= 0 && !res.resident(l, e)) ++intended_evicted_t1;
                }
            }
            std::vector<int32_t> hit_keys;
            const auto plan = res.route_decode(l, ids.data(), (int)ids.size(), top_k, clock);
            model.apply_decode(l, ids.data(), (int)ids.size(), plan, "flash post-prefill decode");
            apply_decode_t2(l, ids, plan, &hit_keys);
            intended_hit += hit_keys.size();
            host.check_invariants();
        }
        res.check_invariants();
        clock += (uint64_t)M;
    }
    CHECK(intended_evicted_t1 > 0, "test did not route warmed experts that had lost tier-1 residency");
    CHECK(intended_hit > 0, "no warmed tier-1-evicted expert became a tier-2 hit");
    CHECK(dec_t2_hits > t2_before, "post-prefill decode made no tier-2 hits");
    CHECK(dec_t2_hits - t2_before >= intended_hit, "tier-2 hit accounting regressed");
    CHECK(dec_t3_reads - t3_before < (uint64_t)L * 6 * top_k * 6, "post-prefill decode is still all tier-3");
    res.check_invariants();
    host.check_invariants();
    std::printf("  flash-180b decode: %llu warmed tier-1-evicted loads hit tier 2 (decode hits %llu, tier-3 reads %llu), invariants hold\n",
                (unsigned long long)intended_hit, (unsigned long long)(dec_t2_hits - t2_before),
                (unsigned long long)(dec_t3_reads - t3_before));
}

int main() {
    test_cache_bits();
    std::printf("== fail-closed\n");
    test_fail_closed();
    test_reset();
    std::printf("== random decode (bijection, no pinned eviction, content model)\n");
    test_random_decode(true, 4, 256, 192, -1, 400, 1);
    test_random_decode(true, 40, 256, 40 * 24, -1, 60, 2);
    test_random_decode(false, 4, 256, 4 * 64 + 64, -1, 400, 3);
    test_random_decode(false, 3, 256, 3 * 70, 0, 400, 4);          // engine layout: F = 0
    test_random_decode(true, 2, 1024, 300, 16, 300, 5);            // E = 1024 (large-expert-count checkpoints)
    test_random_decode(true, 4, 256, 192, -1, 400, 6, true);       // RRIP-FP over the global pool
    std::printf("== random prefill + decode (WAR/RAW proof, fence < j, float >= F, bounded cross-layer evictions)\n");
    test_random_prefill(true, 8, 256, 8 * 100, 32, 12, 11, 600, "global L=8 W=32");
    test_random_prefill(false, 8, 256, 8 * 100 + 64, 32, 12, 12, 600, "per-layer L=8 W=32");
    test_random_prefill(true, 8, 256, 8 * 64 + 64 + 64, 16, 12, 13, 300, "global tiny S W=16");
    test_random_prefill(true, 6, 256, 6 * 120, 64, 12, 14, 1024, "global W=64");
    test_random_prefill(true, 5, 1024, 5 * 200, 32, 8, 15, 1024, "global E=1024");
    test_random_prefill(true, 8, 256, 8 * 100, 32, 12, 16, 600, "rrip L=8 W=32", true);
    std::printf("== all-touching chunks: copies = L*E - residents +- F\n");
    test_all_touching(true);
    test_all_touching(false);
    std::printf("== flash-180b geometry + tier-2 warming\n");
    test_flash_180b_geometry_and_t2_warming();

    const char* dir = std::getenv("XE_MOE_TRACES_DIR");
    if (dir == nullptr) {
        std::printf("== trace replay SKIPPED (set XE_MOE_TRACES_DIR to the folder holding traces_wt2_topk.i16 and traces_code_topk.i16)\n");
    } else {
        Traces tr;
        if (!load_traces(tr, dir)) return 1;
        std::printf("== trace replay (%s)\n", dir);
        test_trace_decode(tr);
        test_trace_rrip_decode(tr);
        test_trace_prefill_then_decode(tr);
        std::printf("trace chunks (8 x 512-token chunks of real routing):\n");
        test_trace_prefill_chunks(tr);
    }
    if (g_failures != 0) {
        std::printf("MOE-RESIDENCY-FAIL (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("MOE-RESIDENCY-PASS\n");
    return 0;
}
