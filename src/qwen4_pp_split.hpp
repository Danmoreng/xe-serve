#pragma once
// Pipeline-parallel stage split (--pp N). Pure host logic, so a CPU test covers it (tests/test_qwen4_pp_split_cpu.cpp).
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

// Balanced split of `layer_bytes` over `pp` stages minimising the heaviest stage. `front_extra` / `back_extra` are the bytes only
// the first / last stage hold (lm_head, final mixer). Returns pp + 1 layer boundaries: stage s owns [b[s], b[s + 1]).
// Ties take the earliest cut, so the result is deterministic.
inline std::vector<int> pp_balanced_bounds(const std::vector<uint64_t>& layer_bytes, uint64_t front_extra, uint64_t back_extra, int pp) {
    const int L = (int)layer_bytes.size();
    if (pp < 1 || pp > L) throw std::runtime_error("Fail-closed: --pp " + std::to_string(pp) + " needs 1.." + std::to_string(L) + " stages");
    std::vector<uint64_t> pre((size_t)L + 1, 0);
    for (int l = 0; l < L; ++l) pre[(size_t)l + 1] = pre[(size_t)l] + layer_bytes[(size_t)l];
    auto cost = [&](int a, int b, int stage) -> uint64_t {   // layers [a, b) as stage `stage`
        return pre[(size_t)b] - pre[(size_t)a] + (stage == 0 ? front_extra : 0) + (stage == pp - 1 ? back_extra : 0);
    };
    // best[k][i]: smallest possible heaviest stage when the first i layers fill k stages.
    const uint64_t INF = ~0ULL;
    std::vector<std::vector<uint64_t>> best((size_t)pp + 1, std::vector<uint64_t>((size_t)L + 1, INF));
    std::vector<std::vector<int>> cut((size_t)pp + 1, std::vector<int>((size_t)L + 1, 0));
    for (int i = 1; i <= L; ++i) best[1][(size_t)i] = cost(0, i, 0);
    for (int k = 2; k <= pp; ++k) {
        for (int i = k; i <= L; ++i) {
            for (int j = k - 1; j < i; ++j) {
                if (best[(size_t)k - 1][(size_t)j] == INF) continue;
                const uint64_t c = std::max(best[(size_t)k - 1][(size_t)j], cost(j, i, k - 1));
                if (c < best[(size_t)k][(size_t)i]) { best[(size_t)k][(size_t)i] = c; cut[(size_t)k][(size_t)i] = j; }
            }
        }
    }
    std::vector<int> b((size_t)pp + 1, 0);
    b[(size_t)pp] = L;
    for (int k = pp, i = L; k >= 2; --k) { b[(size_t)k - 1] = cut[(size_t)k][(size_t)i]; i = b[(size_t)k - 1]; }
    return b;
}

} // namespace xe2
