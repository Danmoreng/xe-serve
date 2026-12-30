// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU check of the QSA top-512 selection contract: the radix-level model of qwen4_qsa_topk512_select
// (level-0 histogram, row levels above the 2048-candidate bound, SLM levels, ordered emission) must equal the
// stable-sort spec on adversarial rows from 0 to 524288 groups (a 2M-token context), including ties,
// positive NaN/Inf, subnormals and sign-bit scratch words.
// It also checks the host launch shape in src/qwen4_qsa_topk.hpp.
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_qwen4_qsa_top512_cpu.cpp -o /tmp/test_qwen4_qsa_top512_cpu
#include "qwen4_qsa_top512_ref.hpp"
#include "qwen4_qsa_score_stride.hpp"
#include "qwen4_qsa_topk.hpp"

#include <cstdio>
#include <map>

int main() {
    using namespace qsa_ref;
    // Histogram grid: 32 slices for one decode row, ~128 WGs per launch, one slice per row for big prefill tiles,
    // select alone for short strides, few short-context rows, and more rows than the buffer holds.
    const int shape_cases[][3] = {{0, 16384, 0}, {1, 16384, 32}, {4, 16384, 32}, {5, 16384, 25}, {8, 16384, 16},
                                  {16, 16384, 8}, {32, 16384, 4}, {64, 16384, 2}, {128, 16384, 1}, {129, 16384, 1},
                                  {384, 16384, 1}, {512, 16384, 1}, {513, 16384, 0}, {1536, 16384, 0},
                                  {1, 2048, 0}, {1, 512, 0}, {512, 4096, 0}, {16, 4096, 0}, {16, 4097, 8}, {1, 2049, 0}, {1, 8192, 0},
                                  {15, 8192, 0}, {16, 8192, 8}, {384, 8192, 1}, {1, 8193, 32}, {1, 262144, 32}};
    for (const auto& c : shape_cases) {
        const int got = xe2::qwen4_qsa_topk_hist_groups(c[0], c[1]);
        if (got != c[2]) {
            std::fprintf(stderr, "FAIL qwen4_qsa_topk_hist_groups(%d, %d) = %d, want %d\n", c[0], c[1], got, c[2]);
            return 1;
        }
    }
    // E4: when max_comp_g <= 4096 (<= 16K tokens), every row fits in SLM whole regardless of score_stride or M=16.
    const int comp_cases[][4] = {{16, 8192, 2300, 0}, {16, 8192, 4096, 0}, {16, 8192, 4097, 8},
                                 {16, 16384, 3072, 0}, {1, 16384, 4096, 0}, {8, 16384, 8192, 0},
                                 {8, 16384, 8193, 16}, {16, 16384, 8192, 8}};
    for (const auto& c : comp_cases) {
        const int got = xe2::qwen4_qsa_topk_hist_groups(c[0], c[1], c[2]);
        if (got != c[3]) {
            std::fprintf(stderr, "FAIL qwen4_qsa_topk_hist_groups(%d, %d, %d) = %d, want %d\n", c[0], c[1], c[2], got, c[3]);
            return 1;
        }
    }
    for (int r = 1; r <= xe2::kQsaTopkHistRows; ++r) {
        if (r * xe2::qwen4_qsa_topk_hist_groups(r, 1 << 20) > xe2::kQsaTopkCandRegions) {
            std::fprintf(stderr, "FAIL rows=%d overflow the candidate regions\n", r);
            return 1;
        }
    }
    // Above --max-seq 1M the deepest score-stride bucket spans the whole index (qwen4_qsa_score_stride), so a row
    // can exceed 262144 groups: it must still take the sliced route inside the candidate regions.
    const int wide_stride = xe2::qwen4_qsa_score_stride(5, 2 * 1048576, 4);
    if (wide_stride != 524288 || xe2::qwen4_qsa_topk_hist_groups(1, wide_stride) != 32) {
        std::fprintf(stderr, "FAIL 2M-token row: stride %d, hist groups %d\n", wide_stride,
                     xe2::qwen4_qsa_topk_hist_groups(1, wide_stride));
        return 1;
    }
    const int counts[] = {0, 1, 511, 512, 513, 514, 700, 1023, 1024, 1025, 2047, 2048, 2049, 2050, 2051, 3000, 4097,
                          2560, 4095, 4096, 8191, 8192, 16384, 32767, 32768, 65536, 131072, 262144, 524288};
    std::map<Path, int> coverage;
    int rows = 0;
    std::vector<uint32_t> row;
    for (const int n : counts) {
        for (int s = 0; s < (int)Shape::kCount; ++s) {
            const int seeds = n >= 65536 ? 1 : 3;
            for (int seed = 0; seed < seeds; ++seed) {
                std::mt19937 prng(1000003u * (uint32_t)n + 7919u * (uint32_t)s + (uint32_t)seed);
                row.assign(std::max(n, 1), 0u);
                fill_row(row.data(), n, (Shape)s, prng);
                Path path{};
                const Selection spec = top512_spec(row.data(), n);
                const Selection model = top512_radix_model(row.data(), n, &path);
                if (spec != model) {
                    for (int i = 0; i < kTop; ++i) {
                        if (spec[i] != model[i]) {
                            std::fprintf(stderr, "FAIL n=%d shape=%s seed=%d path=%s index=%d spec=%d model=%d\n", n,
                                         shape_name((Shape)s), seed, path_name(path), i, spec[i], model[i]);
                            return 1;
                        }
                    }
                }
                ++coverage[path];
                ++rows;
            }
        }
    }
    // Random comp_g, including odd counts, against the realistic and tie-heavy shapes.
    std::mt19937 prng(42);
    for (int t = 0; t < 400; ++t) {
        const int n = 513 + (int)(prng() % 40000u);
        const Shape s = (Shape)(prng() % (uint32_t)Shape::kCount);
        row.assign(n, 0u);
        fill_row(row.data(), n, s, prng);
        Path path{};
        if (top512_spec(row.data(), n) != top512_radix_model(row.data(), n, &path)) {
            std::fprintf(stderr, "FAIL random n=%d shape=%s\n", n, shape_name(s));
            return 1;
        }
        ++coverage[path];
        ++rows;
    }
    const Path all[] = {Path::Short, Path::WholeRow, Path::SlmLevel0, Path::SlmLevel1, Path::SlmLevel2, Path::StreamTies};
    for (const Path p : all) {
        if (coverage[p] == 0) {
            std::fprintf(stderr, "FAIL no row reached path %s\n", path_name(p));
            return 1;
        }
    }
    std::printf("PASS: %d rows, radix model == stable-sort spec; paths:", rows);
    for (const auto& [p, c] : coverage) std::printf(" %s=%d", path_name(p), c);
    std::printf("\n");
    return 0;
}
