// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// CPU test: tree width and prefill chunk defaults of Muse Glimmer (src/muse_int4_defaults.hpp).
#include "muse_int4_defaults.hpp"

#include <cstdio>
#include <vector>

using namespace xe2;

int main() {
    int failed = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) {
            std::printf("[FAIL] %s\n", what);
            ++failed;
        }
    };
    check(muse_default_tree_width(MuseQuantFormat::EXL3_MUL1) == 15, "EXL3 stays within 16 verify rows");
    check(muse_default_tree_width(MuseQuantFormat::FRACTIONAL_Q4) + 1 <= 16, "INT4 stays within 16 verify rows");
    check(muse_default_tree_width(MuseQuantFormat::NVFP4) == 23, "NVFP4 unchanged");
    check(muse_default_tree_width(MuseQuantFormat::BF16) == 23, "BF16 unchanged");

    std::vector<int> tried;
    auto fits = [&](int limit) {
        return [&tried, limit](int rows) { tried.push_back(rows); return rows <= limit; };
    };
    check(muse_settle_prefill_chunk(8192, fits(8192)) == 8192, "8192 rows kept when they fit");
    check(tried == std::vector<int>{8192}, "the full chunk is reserved, not the prompt length");
    tried.clear();
    check(muse_settle_prefill_chunk(8192, fits(8191)) == 4096, "8192 rows drop to 4096 when they do not fit");
    check(tried == std::vector<int>{8192}, "one attempt");
    tried.clear();
    for (int cap : {1024, 2048, 4096}) check(muse_settle_prefill_chunk(cap, fits(0)) == cap, "small caps stay");
    check(tried.empty(), "small caps reserve nothing early");
    if (failed) return 1;
    std::printf("[PASS] muse_int4_defaults: tree width per format, prefill chunk settles once\n");
    return 0;
}
