// GPU-free test of the pipeline stage split (src/qwen4_pp_split.hpp), the auto split behind `--pp N`.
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
    std::printf("[pp-split] %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
