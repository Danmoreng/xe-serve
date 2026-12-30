// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU plan contract for the split-KV DeepSeek-V4.1 sparse attention.
#include "dsv41_sa_split.hpp"

#include <cstdio>
#include <vector>

constexpr int TK = 128;
constexpr int SG = 16;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                          \
    do {                                                                                                          \
        if (cond) { ++g_pass; }                                                                                   \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

int main() {
    using xe2::dsv41_sa_segments;
    using xe2::dsv41_sa_split_plan;
    using xe2::Dsv41SaSplitPlan;
    // ----------------------------------------------------------------------------------------------------------
    // P1: plan
    // ----------------------------------------------------------------------------------------------------------
    {
        const struct { int keys, seg; } segs[] = {{1, 1}, {64, 1}, {128, 1}, {129, 2}, {133, 2}, {512, 4}, {640, 5},
                                                  {1024, 8}, {2048, 16}, {2176, 17}};
        for (const auto& c : segs) CHECK(dsv41_sa_segments(c.keys) == c.seg, "segments(%d) = %d, expected %d", c.keys, dsv41_sa_segments(c.keys), c.seg);
        // DeepSeek-V4.1-Flash decode: 64 heads x 512, 128 window + 512 top-k ids.
        const Dsv41SaSplitPlan p1 = dsv41_sa_split_plan(1, 64, 512, 640);
        CHECK(p1.n_seg == 5 && p1.s1_gx == 4 && p1.s1_gy == 1 && p1.s1_gz == 5 && p1.s2_gx == 64 && p1.s2_gy == 1, "decode plan grid");
        CHECK(p1.s1_sub_groups() == 320, "decode: %llu sub-groups on the scan, expected 320 (64 without the split)",
              (unsigned long long)p1.s1_sub_groups());
        CHECK(p1.o_bytes == (size_t)64 * 5 * 512 * 4 && p1.ml_bytes == (size_t)64 * 5 * 8, "decode partial bytes");
        const Dsv41SaSplitPlan p16 = dsv41_sa_split_plan(16, 64, 512, 640);
        CHECK(p16.o_bytes == 16 * p1.o_bytes && p16.ml_bytes == 16 * p1.ml_bytes && p16.s1_gy == 16 && p16.s2_gy == 16,
              "the partials and both grids scale with the rows only");
        CHECK(p16.o_bytes + p16.ml_bytes == 10526720, "16-row partial scratch is %zu bytes", p16.o_bytes + p16.ml_bytes);
        const Dsv41SaSplitPlan pb = dsv41_sa_split_plan(1, 64, 512, 2176);
        CHECK(pb.n_seg == 17 && pb.s1_sub_groups() == 1088, "2176 indices: 17 segments, 1088 sub-groups");
        CHECK(dsv41_sa_split_plan(5, 64, 512, 133).n_seg == 2, "DSpark block list (128 window + 5 block rows): 2 segments");
        CHECK(dsv41_sa_split_plan(1, 24, 512, 640).s1_gx == 2, "24 heads: 2 work-groups of 16 heads per segment");
        // The segment count never depends on the row count.
        bool rows_free = true;
        for (int keys = 1; keys <= 2176; keys += 61)
            for (int rows : {1, 6, 16}) rows_free = rows_free && dsv41_sa_split_plan(rows, 64, 512, keys).n_seg == dsv41_sa_segments(keys);
        CHECK(rows_free, "the segment count must depend on the index count only");
        CHECK(xe2::kDsv41SaSegKeys == TK && xe2::kDsv41SaWgSubGroups == SG, "plan constants match the kernel source");
    }
    std::printf("test_dsv41_sa_split_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
