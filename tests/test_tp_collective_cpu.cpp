// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU unit tests for shared TP collective geometry and TP4 readiness guards.
//   g++ -std=c++20 -O2 -I src tests/test_tp_collective_cpu.cpp -o /tmp/t && /tmp/t
#include "../src/tp_collective.hpp"

#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

static int g_checks = 0, g_failed = 0;
#define CHECK(cond, ...)                                                        \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) {                                                          \
            ++g_failed;                                                         \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                    \
            std::printf(__VA_ARGS__);                                           \
            std::printf("\n");                                                  \
        }                                                                       \
    } while (0)

template <class Fn>
static bool throws_with(Fn&& fn, const char* needle) {
    try {
        fn();
    } catch (const std::exception& e) {
        return std::string(e.what()).find(needle) != std::string::npos;
    }
    return false;
}

int main() {
    using namespace xe2;

    // Live-engine TP admission stays fail-closed on {1, 2, 4} until engines consume TpShardPlan.
    CHECK(tp_size_supported(1) && tp_size_supported(2) && tp_size_supported(4), "TP1/TP2/TP4 supported");
    for (int tp : {-1, 0, 3, 5, 6, 7, 8, 9}) {
        CHECK(!tp_size_supported(tp), "live-engine tp_size_supported(%d) fails closed", tp);
    }
    // Planner world-size predicate covers arbitrary N in 1..8 (including odd counts 3, 5, 6, 7).
    for (int n = 1; n <= 8; ++n) {
        CHECK(tp_plan_world_size_supported(n), "planner world size N=%d supported", n);
    }
    CHECK(!tp_plan_world_size_supported(0) && !tp_plan_world_size_supported(-1) && !tp_plan_world_size_supported(9),
          "out-of-range planner sizes rejected");

    // TP2 layout reproduces the historical hand-computed sizes byte for byte (no TP2 regression).
    {
        const int64_t slot = 4096LL * 2048LL;  // max_batch 4096 x H 2048
        const int64_t hc = 4LL * 2048LL;
        const auto lay = tp_collective_layout(2, slot, 4096, hc);
        CHECK(lay.valid(), "TP2 layout valid");
        CHECK(lay.recv_elems == 2 * 2 * slot, "TP2 recv elems (got %lld)", (long long)lay.recv_elems);
        CHECK(lay.recv_host_bytes == (int64_t)2 * 2 * slot * 2, "TP2 recv host bytes");
        CHECK(lay.device_flag_words == 2, "TP2 device flags");
        CHECK(lay.host_flags_bytes == 2LL * 64 * 32 * 4, "TP2 host flags bytes");
        CHECK(lay.ag_stride_elems == 4096LL * hc, "TP2 ag stride");
        CHECK(lay.ag_host_bytes == 2LL * 4096 * hc * 2, "TP2 ag host bytes");
    }

    // TP4 scales linearly with rank count and keeps the double-buffer epoch factor.
    {
        const int64_t slot = 2048LL * 2048LL;
        const auto lay = tp_collective_layout(4, slot, 2048, 4LL * 2048LL);
        CHECK(lay.valid(), "TP4 layout valid");
        CHECK(lay.recv_elems == 2LL * 4 * slot, "TP4 recv elems = 2 epochs * 4 ranks * slot");
        CHECK(lay.recv_host_bytes == 2LL * 4 * slot * 2, "TP4 recv host bytes");
        CHECK(lay.device_flag_words == 4, "TP4 device flag words");
        CHECK(lay.host_flags_bytes == 4LL * 64 * 128, "TP4 host flag bytes");
        CHECK(lay.ag_host_bytes == 2LL * 2048 * (4 * 2048) * 2, "TP4 ag host bytes");
    }

    // Invalid and unsupported odd TP dimensions fail closed; huge sizes report overflow instead of wrapping.
    CHECK(throws_with([] { (void)tp_collective_layout(0, 1, 1, 1); }, "1, 2 or 4"),
          "TP0 layout rejected");
    CHECK(throws_with([] { (void)tp_collective_layout(3, 1, 1, 1); }, "1, 2 or 4"),
          "TP3 layout rejected until engines consume TpShardPlan");
    CHECK(throws_with([] { (void)tp_collective_layout(9, 1, 1, 1); }, "1, 2 or 4"),
          "TP9 layout rejected");
    CHECK(throws_with([] { (void)tp_collective_layout(2, -1, 1, 1); }, "non-negative"),
          "negative slot rejected");
    CHECK(throws_with([] { (void)tp_collective_layout(2, std::numeric_limits<int64_t>::max(), 1, 1); }, "overflow"),
          "overflowing recv slab rejected");

    // Feature guards: TP1/TP2 unchanged; TP4 allows the generic core and rejects TP2-only flags.
    for (TpFeature f : {TpFeature::PrefillInt8Collectives, TpFeature::OverlappedPrefillPipeline,
                        TpFeature::AsymmetricRatio, TpFeature::DrafterShard, TpFeature::LoopAdapter,
                        TpFeature::SoloSpec, TpFeature::DflashDrafter, TpFeature::SuffixDrafter}) {
        CHECK(tp_feature_supported(1, f) && tp_feature_supported(2, f), "TP1/TP2 keep feature %s",
              tp_feature_name(f));
        CHECK(!tp_feature_supported(4, f), "TP4 fails closed for %s", tp_feature_name(f));
        CHECK(tp_feature_name(f)[0] == '-' || tp_feature_name(f)[0] == 'X', "feature %s is named",
              tp_feature_name(f));
    }
    CHECK(throws_with([] { tp_require_feature(4, TpFeature::DflashDrafter); }, "TP2-only"),
          "TP4 --dflash rejected with TP2-only reason");
    bool ok = true;
    try {
        tp_require_feature(2, TpFeature::DflashDrafter);
        tp_require_feature(1, TpFeature::LoopAdapter);
    } catch (...) {
        ok = false;
    }
    CHECK(ok, "TP1/TP2 feature guard accepts supported flags");

    std::printf("[tp-collective] %d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
