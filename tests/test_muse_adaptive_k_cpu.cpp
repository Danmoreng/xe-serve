// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only unit tests for Muse adaptive-K, ratio-optimal joint admission, and MuseVerifyCost (#441).
#include "muse_verify_cost.hpp"
#include "qwen4_adaptive_k.hpp"

#include <cstdio>
#include <span>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* msg) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", msg);
    if (!ok) ++failures;
}

int total_rows(const std::vector<int>& ks) {
    int m = 0;
    for (int k : ks) m += k + 1;
    return m;
}

} // namespace

int main() {
    using xe2::MuseVerifyCost;
    using xe2::MuseAdaptiveK;

    // 1. MuseVerifyCost bounds, small max_rows safety, submit/finish round lifecycle.
    {
        MuseVerifyCost small_cost(2, 4);
        check(small_cost.max_rows() == 4, "MuseVerifyCost handles max_rows < kMaxM safely");

        MuseVerifyCost cost(2, 64);
        check(cost.drafting_slots() == 0, "initial drafting_slots is 0");
        cost.note_submit();
        check(cost.drafting_slots() == 1, "note_submit increments drafting_slots to 1");
        cost.note_finish(~0u);
        cost.note_submit();
        check(cost.drafting_slots() == 1, "note_finish closes round so next note_submit resets slots to 1");

        const double v16_before = cost.ver_ms(16);
        const double v48_before = cost.ver_ms(48);
        check(v48_before > v16_before, "extrapolated verify prior is strictly increasing past M=16");
        for (int i = 0; i < 4; ++i) cost.observe(48, 25.0, 2.0);
        check(cost.ver_ms(48) > 20.0 && cost.ver_ms(48) <= 30.0, "observe updates high-M bins above kMaxM=16");
    }

    // 2. Short/empty std::span confidences in choose() and choose_joint() (ASan OOB regression guard).
    {
        MuseVerifyCost cost(2, 64);
        MuseAdaptiveK policy;
        cost.note_submit();
        cost.note_finish(~0u);
        std::vector<float> short_conf = {0.92f, 0.85f}; // shorter than k_cap=7
        std::vector<float> empty_conf;
        for (int step = 0; step < 12; ++step) {
            cost.note_submit();
            int k1 = policy.choose(std::span<const float>(short_conf), 7, cost);
            int k2 = policy.choose(std::span<const float>(empty_conf), 7, cost);
            check(k1 >= 1 && k1 <= 7 && k2 >= 1 && k2 <= 7, "choose(span) stays in [1, k_cap] for short/empty conf");
            cost.note_finish(~0u);
        }
    }

    // 3. choose_joint() respects the hard M <= 64 row cap across warmup and steady state (C=4, 12, 16, 32).
    for (int C : {1, 4, 8, 12, 16, 32}) {
        MuseVerifyCost cost(2, 64);
        MuseAdaptiveK policy;
        std::vector<std::vector<float>> backing((size_t)C);
        for (int s = 0; s < C; ++s) {
            // Mix empty, short, and full confidence histories
            if (s % 3 == 0) backing[(size_t)s] = {};
            else if (s % 3 == 1) backing[(size_t)s] = {0.95f, 0.90f};
            else backing[(size_t)s] = {0.99f, 0.98f, 0.97f, 0.96f, 0.95f, 0.94f, 0.93f};
        }
        std::vector<std::span<const float>> spans;
        spans.reserve((size_t)C);
        for (const auto& v : backing) spans.emplace_back(v);

        bool all_ok = true;
        for (int step = 0; step < 16; ++step) {
            auto ks = policy.choose_joint(spans, 7, cost);
            if ((int)ks.size() != C) all_ok = false;
            for (int k : ks) if (k < 1 || k > 7) all_ok = false;
            if (total_rows(ks) > 64) all_ok = false;
        }
        char label[96];
        std::snprintf(label, sizeof(label), "choose_joint C=%d K=7 stays within [1,7] and sum(k+1) <= 64", C);
        check(all_ok, label);
    }

    // 4. Confident slot receives >= depth of doubtful slot under choose_joint() after warmup.
    {
        MuseVerifyCost cost(2, 64);
        MuseAdaptiveK policy;
        std::vector<float> hi(7, 0.98f);
        std::vector<float> lo(7, 0.05f);
        std::vector<std::span<const float>> spans = {hi, lo};
        for (int i = 0; i < 6; ++i) (void)policy.choose_joint(spans, 7, cost);
        auto ks = policy.choose_joint(spans, 7, cost);
        check(ks.size() == 2 && ks[0] >= ks[1], "choose_joint gives confident slot >= depth of doubtful slot");
    }

    // 5. observe_full() drops deep EMAs fast on rejection while staying bounded.
    {
        MuseAdaptiveK policy;
        const double before = policy.ema_acc(4);
        for (int i = 0; i < 6; ++i) policy.observe_full(7, 1); // depth 0 accepted, depths 1..6 rejected
        const double after = policy.ema_acc(4);
        check(after < before * 0.4, "observe_full rapidly lowers rejected deep-position EMA");
        check(policy.ema_acc(0) > 0.75, "observe_full keeps accepted depth-0 EMA high");
    }

    if (failures) {
        std::printf("test_muse_adaptive_k_cpu: %d FAILED\n", failures);
        return 1;
    }
    std::printf("test_muse_adaptive_k_cpu: PASS\n");
    return 0;
}
