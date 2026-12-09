// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free test of the pipeline stage split and the zero-config topology planner (src/qwen4_pp_split.hpp): the auto split behind
// `--pp N`, the VRAM-proportional split and the fit / offload decisions behind `--pp auto`.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc -o test_qwen4_pp_split_cpu tests/test_qwen4_pp_split_cpu.cpp && ./test_qwen4_pp_split_cpu
//
// What a failure means: a stage would get an empty or out-of-order layer range (the engine rejects it at load), or the auto split
// would leave one GPU holding more weights than a better split needs, so a model that fits across the cards would not load.
#include "../src/qwen4_pp_split.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>

static int g_checks = 0, g_failed = 0;
#define CHECK(cond, ...) do { ++g_checks; if (!(cond)) { ++g_failed; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static uint64_t max_stage(const std::vector<uint64_t>& w, uint64_t fe, uint64_t be, const std::vector<int>& b) {
    const int pp = (int)b.size() - 1;
    uint64_t m = 0;
    for (int s = 0; s < pp; ++s) {
        uint64_t t = (s == 0 ? fe : 0) + (s == pp - 1 ? be : 0);
        for (int l = b[(size_t)s]; l < b[(size_t)s + 1]; ++l) t += w[(size_t)l];
        m = std::max(m, t);
    }
    return m;
}

// Exhaustive minimum of the heaviest stage over every choice of pp - 1 cut points.
static uint64_t brute_min(const std::vector<uint64_t>& w, uint64_t fe, uint64_t be, int pp) {
    const int L = (int)w.size();
    uint64_t best = ~0ULL;
    std::vector<int> b((size_t)pp + 1, 0);
    b[(size_t)pp] = L;
    auto rec = [&](auto&& self, int k, int from) -> void {
        if (k == pp) { best = std::min(best, max_stage(w, fe, be, b)); return; }
        for (int c = from + 1; c <= L - (pp - k); ++c) { b[(size_t)k] = c; self(self, k + 1, c); }
    };
    rec(rec, 1, 0);
    return best;
}

static bool valid(const std::vector<int>& b, int L, int pp) {
    if ((int)b.size() != pp + 1 || b.front() != 0 || b.back() != L) return false;
    for (int s = 0; s < pp; ++s) if (b[(size_t)s + 1] <= b[(size_t)s]) return false;
    return true;
}

int main() {
    using namespace xe2;
    // 1. Uniform layers split in half; pp = 1 keeps the whole stack.
    CHECK(pp_balanced_bounds(std::vector<uint64_t>(40, 100), 0, 0, 2) == (std::vector<int>{0, 20, 40}), "uniform 40 layers, pp 2");
    CHECK(pp_balanced_bounds(std::vector<uint64_t>(40, 100), 0, 0, 1) == (std::vector<int>{0, 40}), "pp 1");
    CHECK(pp_balanced_bounds(std::vector<uint64_t>(4, 7), 0, 0, 4) == (std::vector<int>{0, 1, 2, 3, 4}), "pp == layers");
    // 2. A heavy lm_head on the last stage moves layers to the first stage.
    {
        const auto b = pp_balanced_bounds(std::vector<uint64_t>(40, 100), 0, 800, 2);   // lm_head = 8 layers
        CHECK(b == (std::vector<int>{0, 24, 40}), "lm_head on the back stage: got [%d, %d, %d]", b[0], b[1], b[2]);
    }
    // 3. Input errors fail closed.
    bool threw = false;
    try { pp_balanced_bounds(std::vector<uint64_t>(3, 1), 0, 0, 4); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw, "pp > layers must throw");
    threw = false;
    try { pp_balanced_bounds(std::vector<uint64_t>(3, 1), 0, 0, 0); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw, "pp 0 must throw");
    // 4. Optimality against exhaustive search on random layer weights, extras and stage counts.
    std::mt19937_64 rng(2026);
    for (int it = 0; it < 400; ++it) {
        const int L = 2 + (int)(rng() % 9);
        const int pp = 1 + (int)(rng() % (uint64_t)std::min(L, 4));
        std::vector<uint64_t> w((size_t)L);
        for (auto& x : w) x = 1 + rng() % 1000;
        const uint64_t fe = rng() % 1500, be = rng() % 1500;
        const auto b = pp_balanced_bounds(w, fe, be, pp);
        CHECK(valid(b, L, pp), "iteration %d: invalid bounds for L=%d pp=%d", it, L, pp);
        CHECK(max_stage(w, fe, be, b) == brute_min(w, fe, be, pp), "iteration %d: L=%d pp=%d heaviest stage %llu, optimum %llu", it, L, pp,
              (unsigned long long)max_stage(w, fe, be, b), (unsigned long long)brute_min(w, fe, be, pp));
    }
    // 5. Qwen4-35B-A3B XeBit4.3 profile (40 layers, lm_head 1.2 GiB INT8 on the last stage): both halves within one layer of each other.
    {
        std::vector<uint64_t> w(40, 410ULL << 20);
        const auto b = pp_balanced_bounds(w, 0, 1230ULL << 20, 2);
        const uint64_t s0 = max_stage(w, 0, 0, {0, b[1]}), s1 = max_stage(w, 0, 1230ULL << 20, {b[1], 40});
        CHECK(valid(b, 40, 2) && (s0 > s1 ? s0 - s1 : s1 - s0) <= (410ULL << 20), "35B profile: stage bytes %llu / %llu", (unsigned long long)s0, (unsigned long long)s1);
    }
    // 6. VRAM-proportional split: every stage fills the same fraction of its own card (within one layer).
    constexpr uint64_t GiB = 1ULL << 30;
    auto gib = [](double g) { return (uint64_t)(g * 1073741824.0); };
    auto caps_of = [&](std::initializer_list<double> gs) { std::vector<uint64_t> v; for (double g : gs) v.push_back(gib(g)); return v; };
    auto stage_sum = [&](const std::vector<uint64_t>& w, uint64_t fe, uint64_t be, const std::vector<int>& b, int s) {
        const int pp = (int)b.size() - 1;
        uint64_t t = (s == 0 ? fe : 0) + (s == pp - 1 ? be : 0);
        for (int l = b[(size_t)s]; l < b[(size_t)s + 1]; ++l) t += w[(size_t)l];
        return t;
    };
    auto balanced_within_a_layer = [&](const std::vector<uint64_t>& w, uint64_t fe, uint64_t be, const std::vector<int>& b, const std::vector<uint64_t>& caps) {
        // Moving one boundary by one layer must not lower the fullest stage: the DP result is a minimax optimum, so check the fill spread.
        double lo = 1e300, hi = 0, layer = 0;
        for (uint64_t x : w) layer = std::max(layer, (double)x);
        for (size_t s = 0; s < caps.size(); ++s) {
            const double f = (double)stage_sum(w, fe, be, b, (int)s) / (double)caps[s];
            lo = std::min(lo, f); hi = std::max(hi, f);
        }
        double min_cap = 1e300;
        for (uint64_t c : caps) min_cap = std::min(min_cap, (double)c);
        return (hi - lo) <= layer / min_cap + 1e-12;
    };
    // Flash-Next-like model: 48 layers of 1.06 GiB plus a 1.2 GiB lm_head on the last stage = 52 GiB.
    const std::vector<uint64_t> fn(48, gib(1.0625));
    const uint64_t fn_be = gib(1.0);
    {   // [30.3, 22.5]: 57 : 43
        const auto caps = caps_of({30.3, 22.5});
        const auto b = pp_capacity_bounds(fn, 0, fn_be, caps);
        CHECK(valid(b, 48, 2), "[30.3, 22.5] bounds valid");
        CHECK(b[1] == 28, "[30.3, 22.5]: stage 0 takes 28 of 48 layers, fills 98.2%% vs 98.9%% (got %d)", b[1]);
        CHECK(balanced_within_a_layer(fn, 0, fn_be, b, caps), "[30.3, 22.5] fill spread within one layer");
        CHECK(stage_sum(fn, 0, fn_be, b, 0) < caps[0] && stage_sum(fn, 0, fn_be, b, 1) < caps[1], "[30.3, 22.5] both stages fit a 52 GiB model's share");
    }
    for (const auto& caps : {caps_of({22.5, 22.5, 22.5}), caps_of({30.3, 30.3, 30.3, 30.3}), caps_of({30.3, 30.3, 30.3, 30.3, 30.3, 30.3, 30.3, 30.3})}) {
        const int pp = (int)caps.size();
        const auto b = pp_capacity_bounds(fn, 0, fn_be, caps);
        CHECK(valid(b, 48, pp), "equal caps x%d bounds valid", pp);
        CHECK(b == pp_balanced_bounds(fn, 0, fn_be, pp), "equal caps x%d match the byte-balanced split", pp);
        CHECK(balanced_within_a_layer(fn, 0, fn_be, b, caps), "equal caps x%d fill spread within one layer", pp);
    }
    {   // Mixed 3-card rig: B70 + B60 + B60 splits 30.3 : 22.5 : 22.5; the lm_head card (last) gets fewer layers.
        const auto caps = caps_of({30.3, 22.5, 22.5});
        const auto b = pp_capacity_bounds(fn, 0, fn_be, caps);
        CHECK(valid(b, 48, 3), "[30.3, 22.5, 22.5] bounds valid");
        CHECK((b[1] - b[0]) > (b[2] - b[1]) && (b[2] - b[1]) >= (b[3] - b[2]), "[30.3, 22.5, 22.5] layer counts follow capacity: %d %d %d", b[1] - b[0], b[2] - b[1], b[3] - b[2]);
        CHECK(balanced_within_a_layer(fn, 0, fn_be, b, caps), "[30.3, 22.5, 22.5] fill spread within one layer");
    }
    {   // Optimality against exhaustive search for random capacities (fill fraction compared in exact cross-multiplied form).
        std::mt19937_64 r2(77);
        for (int it = 0; it < 300; ++it) {
            const int L = 2 + (int)(r2() % 8);
            const int pp = 1 + (int)(r2() % (uint64_t)std::min(L, 4));
            std::vector<uint64_t> w((size_t)L), caps((size_t)pp);
            for (auto& x : w) x = 1 + r2() % 1000;
            for (auto& c : caps) c = 500 + r2() % 3000;
            const uint64_t fe = r2() % 800, be = r2() % 800;
            const auto b = pp_capacity_bounds(w, fe, be, caps);
            double got = 0;
            for (int s = 0; s < pp; ++s) got = std::max(got, (double)stage_sum(w, fe, be, b, s) / (double)caps[(size_t)s]);
            double best = 1e300;
            std::vector<int> c((size_t)pp + 1, 0);
            c[(size_t)pp] = L;
            auto rec = [&](auto&& self, int k, int from) -> void {
                if (k == pp) { double m = 0; for (int s = 0; s < pp; ++s) m = std::max(m, (double)stage_sum(w, fe, be, c, s) / (double)caps[(size_t)s]); best = std::min(best, m); return; }
                for (int x = from + 1; x <= L - (pp - k); ++x) { c[(size_t)k] = x; self(self, k + 1, x); }
            };
            rec(rec, 1, 0);
            CHECK(valid(b, L, pp) && got <= best * (1 + 1e-12), "iteration %d: fill %.6f vs optimum %.6f", it, got, best);
        }
    }
    threw = false;
    try { pp_capacity_bounds(fn, 0, 0, {gib(30.3), 0}); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw, "a stage with no usable VRAM must throw");

    // 7. Topology planner (--pp auto). Sizes are census bytes; the planner subtracts a 3 GiB per-stage reserve from each card.
    auto model = [&](int layers, double layer_gib, double expert_share, double lm_gib) {
        PPCensus c;
        c.layer_bytes.assign((size_t)layers, gib(layer_gib));
        c.expert_bytes.assign((size_t)layers, gib(layer_gib * expert_share));
        c.back_extra = gib(lm_gib);
        return c;
    };
    const PPDevice B70{0, gib(30.3)}, B60{1, gib(22.5)};
    auto dev = [&](int idx, double g) { return PPDevice{idx, gib(g)}; };
    {   // Single card, model fits: pp 1, nothing streams.
        const auto p = pp_auto_plan(model(40, 0.45, 0.9, 1.2), {B70}, PPCacheMode::Auto);
        CHECK(p.pp() == 1 && p.resident && !p.moe_cache && p.devices[0] == 0, "35B on 1x B70: pp 1 resident");
    }
    {   // Single card, 180B-class model (Flash-Next XeBit3 52 GiB): auto offload.
        const auto p = pp_auto_plan(model(48, 1.0625, 0.9, 1.0), {B70}, PPCacheMode::Auto);
        CHECK(p.pp() == 1 && !p.resident && p.moe_cache, "180B on 1x B70: expert cache on");
        CHECK(p.stage_bytes[0] + kPPMinSlotRoomBytes <= p.stage_usable[0], "180B on 1x B70: non-expert weights leave slot room");
    }
    {   // Single card with the cache forbidden: fail closed with the numbers.
        bool t = false; std::string msg;
        try { pp_auto_plan(model(48, 1.0625, 0.9, 1.0), {B70}, PPCacheMode::Off); } catch (const std::runtime_error& e) { t = true; msg = e.what(); }
        CHECK(t && msg.find("--moe-cache-slots off") != std::string::npos, "180B on 1x B70 with cache off must fail closed: %s", msg.c_str());
    }
    {   // 2x B70 hold the 52 GiB model resident: pp 2, no cache.
        const auto p = pp_auto_plan(model(48, 1.0625, 0.9, 1.0), {B70, dev(1, 30.3)}, PPCacheMode::Auto);
        CHECK(p.pp() == 2 && p.resident && !p.moe_cache && p.bounds == (std::vector<int>{0, p.bounds[1], 48}), "180B on 2x B70: pp 2 resident");
        CHECK(p.bounds[1] > 22 && p.bounds[1] < 26, "180B on 2x B70: near-even split (stage 0 has %d layers)", p.bounds[1]);
    }
    {   // 2x B70 and a 65.5 GiB model (XeBit4 tier): 54.6 GiB usable < 65.5 -> both cards stream experts through the cache.
        const auto p = pp_auto_plan(model(48, 1.3, 0.92, 1.5), {B70, dev(1, 30.3)}, PPCacheMode::Auto);
        CHECK(p.pp() == 2 && !p.resident && p.moe_cache, "65.5 GiB on 2x B70: pp 2 with the expert cache");
    }
    {   // 4x B60 and 65.5 GiB: 3 cards hold 58.5 GiB usable (too little), 4 cards hold 78 GiB -> pp 4 resident.
        const auto p = pp_auto_plan(model(48, 1.3, 0.92, 1.5), {dev(0, 22.5), dev(1, 22.5), dev(2, 22.5), dev(3, 22.5)}, PPCacheMode::Auto);
        CHECK(p.pp() == 4 && p.resident && !p.moe_cache, "65.5 GiB on 4x B60: pp 4 resident (got pp %d)", p.pp());
    }
    {   // 8x B70 and the 52 GiB model: the fewest cards that fit (2), not all 8.
        std::vector<PPDevice> pool;
        for (int i = 0; i < 8; ++i) pool.push_back(dev(i, 30.3));
        const auto p = pp_auto_plan(model(48, 1.0625, 0.9, 1.0), pool, PPCacheMode::Auto);
        CHECK(p.pp() == 2 && p.resident && p.devices == (std::vector<int>{0, 1}), "52 GiB on 8x B70: pp 2 on devices 0,1");
    }
    {   // 8x B70 and a 200 GiB model: 8 stages resident (7 x 27.3 = 191 GiB is too little).
        std::vector<PPDevice> pool;
        for (int i = 0; i < 8; ++i) pool.push_back(dev(i, 30.3));
        const auto p = pp_auto_plan(model(64, 3.0, 0.9, 4.0), pool, PPCacheMode::Auto);   // 196 GiB
        CHECK(p.pp() == 8 && p.resident, "196 GiB on 8x B70: pp 8 resident (got pp %d)", p.pp());
        for (int k = 0; k < 8; ++k) CHECK(p.stage_bytes[(size_t)k] <= p.stage_usable[(size_t)k], "8x B70 stage %d fits", k);
    }
    {   // Heterogeneous pool in non-index order: B60 first. 40 GiB model on {B60, B70}: both cards, split 57 : 43 by capacity.
        const auto m = model(40, 0.975, 0.9, 1.0);   // 40 GiB
        const auto p = pp_auto_plan(m, {dev(0, 22.5), dev(1, 30.3)}, PPCacheMode::Auto);
        CHECK(p.pp() == 2 && p.resident && p.devices == (std::vector<int>{0, 1}), "40 GiB on B60+B70: pp 2 resident in device order");
        CHECK(p.stage_bytes[1] > p.stage_bytes[0], "B70 (stage 1) holds more than the B60: %.1f vs %.1f GiB", (double)p.stage_bytes[1] / GiB, (double)p.stage_bytes[0] / GiB);
        CHECK(p.stage_bytes[0] <= p.stage_usable[0] && p.stage_bytes[1] <= p.stage_usable[1], "B60+B70 stages fit");
    }
    {   // A 25 GiB model on {B60, B70}: the bigger card alone (device 1), pp 1.
        const auto p = pp_auto_plan(model(40, 0.6, 0.9, 1.0), {dev(0, 22.5), dev(1, 30.3)}, PPCacheMode::Auto);
        CHECK(p.pp() == 1 && p.devices[0] == 1 && p.resident, "25 GiB on B60+B70: pp 1 on the B70 (device 1)");
    }
    {   // B70 + B60 and the 52 GiB model: 27.3 + 19.5 = 46.8 GiB usable -> stream experts, both cards, split by capacity.
        const auto p = pp_auto_plan(model(48, 1.0625, 0.9, 1.0), {B70, B60}, PPCacheMode::Auto);
        CHECK(p.pp() == 2 && p.moe_cache && !p.resident, "52 GiB on B70+B60: pp 2 with the expert cache");
        CHECK(p.stage_bytes[0] <= p.stage_usable[0] && p.stage_bytes[1] <= p.stage_usable[1], "B70+B60 non-expert stages fit");
    }
    {   // An explicit cache request keeps the cache on, and uses every card (more slots).
        std::vector<PPDevice> pool;
        for (int i = 0; i < 4; ++i) pool.push_back(dev(i, 30.3));
        const auto p = pp_auto_plan(model(48, 1.0625, 0.9, 1.0), pool, PPCacheMode::On);
        CHECK(p.pp() == 4 && p.moe_cache, "explicit cache on 4x B70: all four cards, cache kept (pp %d)", p.pp());
        const auto small = pp_auto_plan(model(40, 0.45, 0.9, 1.2), pool, PPCacheMode::On);
        CHECK(small.pp() == 1 && small.moe_cache, "explicit cache on a model that fits one card: pp 1, cache kept");
    }
    {   // Cards smaller than the reserve are ignored; an empty pool fails closed.
        const auto p = pp_auto_plan(model(40, 0.45, 0.9, 1.2), {dev(0, 2.0), dev(1, 30.3)}, PPCacheMode::Auto);
        CHECK(p.pp() == 1 && p.devices[0] == 1, "a 2 GiB card is ignored, the B70 (device 1) runs the model");
        bool t = false;
        try { pp_auto_plan(model(40, 0.45, 0.9, 1.2), {}, PPCacheMode::Auto); } catch (const std::runtime_error&) { t = true; }
        CHECK(t, "empty pool must throw");
        t = false;
        try { pp_auto_plan(model(40, 0.45, 0.9, 1.2), {dev(0, 2.0)}, PPCacheMode::Auto); } catch (const std::runtime_error&) { t = true; }
        CHECK(t, "a pool of only tiny cards must throw");
    }
    {   // Non-expert weights alone exceed the pool: fail closed even with the cache.
        bool t = false;
        try { pp_auto_plan(model(48, 3.0, 0.1, 1.0), {B70}, PPCacheMode::Auto); } catch (const std::runtime_error&) { t = true; }
        CHECK(t, "non-expert weights above usable VRAM must throw");
    }
    {   // The plan is deterministic and independent of the order the pool is given in.
        const auto a = pp_auto_plan(model(48, 1.0625, 0.9, 1.0), {B70, dev(1, 30.3), dev(2, 30.3)}, PPCacheMode::Auto);
        const auto b = pp_auto_plan(model(48, 1.0625, 0.9, 1.0), {dev(2, 30.3), dev(1, 30.3), B70}, PPCacheMode::Auto);
        CHECK(a.devices == b.devices && a.bounds == b.bounds, "pool order does not change the plan");
        bool t = false;
        try { pp_auto_plan(model(48, 1.0625, 0.9, 1.0), {B70, dev(0, 30.3)}, PPCacheMode::Auto); } catch (const std::runtime_error&) { t = true; }
        CHECK(t, "a GPU listed twice must throw");
    }
    std::printf("[pp-split] %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
