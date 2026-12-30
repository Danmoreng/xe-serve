// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// CPU test: strip width of the Muse Glimmer INT4 prefill GEMM (src/muse_q4_strip.hpp).
#include "muse_q4_strip.hpp"

#include <cstdio>

using namespace xe2;

int main() {
    int failed = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) {
            std::printf("[FAIL] %s\n", what);
            ++failed;
        }
    };
    const int shapes[][2] = {{8704, 6656}, {6656, 4096}, {39936, 6656}, {6656, 19968}, {4352, 6656}, {200, 6656}};
    for (int cores : {5, 10, 20, 32}) {
        for (size_t cap : {size_t(2) << 20, size_t(14) << 20, size_t(20) << 20}) {
            for (int M = 17; M <= 4096; M += 61) {
                for (const auto& s : shapes) {
                    const int n = muse_q4_strip_columns(M, s[0], s[1], cores, cap);
                    check(n >= 128 && n % 128 == 0, "width is a positive multiple of 128");
                    check(n == 128 || (size_t)n * (size_t)s[1] <= cap, "strip fits its buffer");
                    const int64_t cost = muse_q4_strip_cost(M, s[0], s[1], cores, n);
                    for (int o = 128; (size_t)o * (size_t)s[1] <= cap && o <= s[0]; o += 128)
                        check(cost <= muse_q4_strip_cost(M, s[0], s[1], cores, o), "no cheaper width exists");
                }
            }
        }
    }
    // mlp_down, 1165 rows = 10 row groups: 6 columns groups fill one round of 64 on 32 Xe-cores, 4 fill one on 20.
    check(muse_q4_strip_columns(1165, 6656, 19968, 32, size_t(20) << 20) == 768, "B70 mlp_down");
    check(muse_q4_strip_columns(1165, 6656, 19968, 20, size_t(15) << 20) == 512, "B580 mlp_down");
    check(muse_q4_strip_small_groups(128, 1024, 32) && !muse_q4_strip_small_groups(1165, 768, 32), "group size");
    // Weights and scales share one buffer: 33/32 of the weight budget covers every strip that fits the budget, and a tile
    // set is exactly as large as the 4-bit weights plus the two half scale tensors it replaces.
    for (const auto& s : shapes) {
        const size_t K = (size_t)s[1];
        for (size_t cap : {size_t(2) << 20, size_t(14) << 20, size_t(20) << 20}) {
            const size_t columns = std::max<size_t>(cap / K / 128, 1) * 128;
            if (columns * K <= cap)
                check(columns / 16 * (K / 256) * 4224 <= muse_q4_strip_buffer_bytes(cap), "scales fit behind the weights");
        }
        if (s[0] % 16 == 0)
            check(muse_q4_tiled_bytes(s[0], s[1]) == (size_t)s[0] * K / 2 + 2 * (size_t)s[0] * (K / 256) * 2, "tile bytes");
    }
    check(muse_q4_strip_buffer_bytes(1) == 2 && muse_q4_strip_buffer_bytes(4096) == 4224, "buffer size rounds up");
    if (failed) return 1;
    std::printf("[PASS] muse_q4_strip_columns: valid, cheapest and as measured\n");
    return 0;
}
