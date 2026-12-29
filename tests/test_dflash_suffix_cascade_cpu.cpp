// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Pure CPU unit tests for:
//   1. Opt-in suffix-first cascade (XE_DFLASH_SUFFIX_LOOKUP=1) before DFlash-2, including
//      >=2-token matching, step-0 bypass, EMA backoff/recovery, fail-closed env validation,
//      and greedy exactness (ndiff = 0).
//   2. DFlash-2 ring-window context ingest trimming (q4_dflash2_trim_ingest_span), ensuring
//      chained 2x-ring drafters never ingest unreadable tokens older than sliding_window while
//      retaining every context key read by both stock and XeDraft attention (ndiff = 0).
//
//   g++ -std=c++20 -O3 -Wall -Wextra -Werror -Isrc -o /tmp/test_dflash_suffix_cascade_cpu tests/test_dflash_suffix_cascade_cpu.cpp && /tmp/test_dflash_suffix_cascade_cpu
#include "qwen4_dflash2_config.hpp"
#include "qwen4_suffix_cascade.hpp"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

using namespace xe2;

static int g_pass = 0;
static int g_fail = 0;

static void check(bool ok, const std::string& msg) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

static bool throws(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

static int toy_next(const std::vector<int>& h) {
    const size_t n = h.size();
    const int a = h[n - 1];
    const int b = n > 1 ? h[n - 2] : 0;
    if ((a * 5 + b * 3) % 7 == 0) return (a * 17 + 13) % 64;
    return (a * 3 + b + 2) % 31;
}

static void test_suffix_lookup_env_and_config() {
    unsetenv("XE_DFLASH_SUFFIX_LOOKUP");
    unsetenv("XE_DFLASH_SUFFIX");
    unsetenv("XE_DFLASH_SUFFIX_SKIP");
    check(!suffix_lookup_enabled(), "XE_DFLASH_SUFFIX_LOOKUP unset -> false (opt-in)");
    check(suffix_ext_enabled(), "XE_DFLASH_SUFFIX unset -> true (default ON zero-GPU extension)");

    setenv("XE_DFLASH_SUFFIX", "0", 1);
    check(!suffix_ext_enabled(), "XE_DFLASH_SUFFIX=0 -> false");
    setenv("XE_DFLASH_SUFFIX", "1", 1);
    check(suffix_ext_enabled(), "XE_DFLASH_SUFFIX=1 -> true");
    setenv("XE_DFLASH_SUFFIX", "badval", 1);
    check(throws([] { (void)suffix_ext_enabled(); }), "XE_DFLASH_SUFFIX=badval fails closed");
    unsetenv("XE_DFLASH_SUFFIX");

    setenv("XE_DFLASH_SUFFIX_LOOKUP", "0", 1);
    check(!suffix_lookup_enabled(), "XE_DFLASH_SUFFIX_LOOKUP=0 -> false");
    setenv("XE_DFLASH_SUFFIX_LOOKUP", "false", 1);
    check(!suffix_lookup_enabled(), "XE_DFLASH_SUFFIX_LOOKUP=false -> false");
    setenv("XE_DFLASH_SUFFIX_LOOKUP", "1", 1);
    check(suffix_lookup_enabled(), "XE_DFLASH_SUFFIX_LOOKUP=1 -> true");
    setenv("XE_DFLASH_SUFFIX_LOOKUP", "on", 1);
    check(suffix_lookup_enabled(), "XE_DFLASH_SUFFIX_LOOKUP=on -> true");
    setenv("XE_DFLASH_SUFFIX_LOOKUP", "2", 1);
    check(throws([] { (void)suffix_lookup_enabled(); }), "XE_DFLASH_SUFFIX_LOOKUP=2 fails closed");
    setenv("XE_DFLASH_SUFFIX_LOOKUP", "maybe", 1);
    check(throws([] { (void)suffix_lookup_enabled(); }), "XE_DFLASH_SUFFIX_LOOKUP=maybe fails closed");
    unsetenv("XE_DFLASH_SUFFIX_LOOKUP");

    // Default suffix_lookup=false stays 100% identical to historical behavior.
    const SuffixCascadeConfig off = suffix_cascade_config(0, false, false);
    check(!off.enabled, "default off without --suffix-draft or legacy fast path");
    const SuffixCascadeConfig legacy = suffix_cascade_config(0, true, false);
    check(legacy.enabled && legacy.min_match_n == 6 && legacy.min_draft == 8 && !legacy.backoff,
          "legacy fast path unchanged");
    const SuffixCascadeConfig flag_only = suffix_cascade_config(8, false, false);
    check(flag_only.enabled && flag_only.min_match_n == 4 && flag_only.min_draft == 4 && flag_only.backoff,
          "--suffix-draft without lookup keeps K_skip=4");

    // Default-ON suffix_lookup=true uses K_skip=3 / >=2 continuation tokens with backoff.
    const SuffixCascadeConfig lu = suffix_cascade_config(0, false, false, /*suffix_lookup=*/true);
    check(lu.enabled && lu.min_match_n == kSuffixLookupDefaultSkip && lu.min_draft == 2 && lu.backoff,
          "suffix_lookup enables cascade at min_match_n=3, min_draft=2 with backoff");
    const SuffixCascadeConfig lu_k1 = suffix_cascade_config(1, false, false, /*suffix_lookup=*/true);
    check(lu_k1.enabled && lu_k1.min_match_n == kSuffixLookupDefaultSkip && lu_k1.min_draft == 1 && lu_k1.backoff,
          "suffix_lookup clamps min_draft to --suffix-draft when suffix_k=1");
    const SuffixCascadeConfig lu_kill = suffix_cascade_config(0, true, true, /*suffix_lookup=*/true);
    check(!lu_kill.enabled, "XE_DFLASH_NO_SUFFIX_FIRST=1 overrides suffix_lookup");

    setenv("XE_DFLASH_SUFFIX_SKIP", "2", 1);
    const SuffixCascadeConfig lu_skip2 = suffix_cascade_config(0, false, false, /*suffix_lookup=*/true);
    check(lu_skip2.min_match_n == 2 && lu_skip2.min_draft == 2 && lu_skip2.backoff,
          "XE_DFLASH_SUFFIX_SKIP=2 overrides suffix_lookup min_match_n down to 2");
    setenv("XE_DFLASH_SUFFIX_SKIP", "5", 1);
    const SuffixCascadeConfig lu_skip5 = suffix_cascade_config(0, false, false, /*suffix_lookup=*/true);
    check(lu_skip5.min_match_n == 5 && lu_skip5.min_draft == 2 && lu_skip5.backoff,
          "XE_DFLASH_SUFFIX_SKIP=5 overrides suffix_lookup min_match_n");
    setenv("XE_DFLASH_SUFFIX_SKIP", "1", 1);
    check(throws([] { (void)suffix_cascade_config(0, false, false, true); }),
          "XE_DFLASH_SUFFIX_SKIP=1 rejected under suffix_lookup (min 2)");
    unsetenv("XE_DFLASH_SUFFIX_SKIP");

    // Smart 3-gram cap: weak 3-gram matches cap at <= 4 draft tokens; >= 4-gram exact copies use full k_cap.
    SuffixMatch m3{};
    m3.match_len = 3;
    m3.num_draft = 7;
    check(cap_suffix_draft_len(m3, 7) == 4, "3-gram match caps draft len to 4");
    check(cap_suffix_draft_len(m3, 3) == 3, "3-gram match respects smaller k_cap");
    SuffixMatch m4{};
    m4.match_len = 4;
    m4.num_draft = 7;
    check(cap_suffix_draft_len(m4, 7) == 7, ">=4-gram match uses full k_cap");
}

static void test_suffix_lookup_step0_and_greedy_parity() {
    unsetenv("XE_DFLASH_SUFFIX_SKIP");
    const SuffixCascadeConfig cfg = suffix_cascade_config(0, false, false, /*suffix_lookup=*/true);

    // 1. Exact 3-token repeat with period >= 2 must bypass step 0; period == 1 must not; 2-token repeat must not at default K_skip=3.
    {
        SuffixDrafter sd(kSuffixLookupDefaultSkip, 8);
        const std::vector<int> p_ok = {10, 20, 30, 40, 50, 10, 20, 30};
        sd.ingest(p_ok.data(), p_ok.size());
        SuffixCascade casc(cfg);
        const SuffixMatch sm = sd.match_tail(nullptr, 0, casc.budget(7, 7), casc.config().min_match_n);
        check(casc.take(sm) && sm.match_len == 3 && sm.num_draft >= 2 &&
                  sm.tokens[0] == 40 && sm.tokens[1] == 50,
              "3-gram repeat with period >= 2 bypasses GPU draft on step 0");
    }
    {
        SuffixDrafter sd(kSuffixLookupMinMatch, 8);
        const std::vector<int> p_2gram = {10, 20, 30, 40, 50, 10, 20};
        sd.ingest(p_2gram.data(), p_2gram.size());
        SuffixCascade casc(cfg);
        const SuffixMatch sm = sd.match_tail(nullptr, 0, casc.budget(7, 7), casc.config().min_match_n);
        check(!casc.take(sm), "2-gram repeat does not bypass at default K_skip=3");
    }
    {
        SuffixDrafter sd(kSuffixLookupDefaultSkip, 8);
        const std::vector<int> p_short = {7, 7, 7, 7};
        sd.ingest(p_short.data(), p_short.size());
        SuffixCascade casc(cfg);
        const SuffixMatch sm = sd.match_tail(nullptr, 0, casc.budget(7, 7), casc.config().min_match_n);
        check(!casc.take(sm), "period-1 3-gram match with only 1 continuation token does not bypass");
    }

    // 2. Full cascade decode loop matches serial greedy output token-for-token (ndiff = 0),
    //    bypasses GPU drafting on step 0 and subsequent repetitive spans, and stands down on misses.
    const std::vector<int> prompt = {11, 22, 33, 44, 55, 66, 11, 22, 33};
    const int n_gen = 300;
    std::vector<int> serial = prompt;
    while ((int)serial.size() < (int)prompt.size() + n_gen) serial.push_back(toy_next(serial));

    SuffixDrafter suffix(kSuffixLookupDefaultSkip, 8);
    suffix.ingest(prompt.data(), prompt.size());
    SuffixCascade casc(cfg);
    SuffixMatch prefetched{};
    if (const int sb = casc.budget(7, 7); sb > 0) {
        const SuffixMatch sm = suffix.match_tail(nullptr, 0, sb, casc.config().min_match_n);
        if (casc.take(sm)) prefetched = sm;
    }
    check(prefetched.num_draft >= 2, "prefill probe armed step-0 suffix bypass");

    std::vector<int> out = prompt;
    int bypass_steps = 0;
    int gpu_steps = 0;
    while ((int)out.size() < (int)prompt.size() + n_gen) {
        const int k_cap = 7;
        std::vector<int> draft;
        bool bypass = false;
        if (prefetched.num_draft > 0) {
            const int take = cap_suffix_draft_len(prefetched, k_cap);
            draft.assign(prefetched.tokens.begin(), prefetched.tokens.begin() + take);
            prefetched = {};
            bypass = true;
        } else {
            // Mock GPU drafter (wrong every 4th token to exercise partial accepts + bonus).
            std::vector<int> h = out;
            for (int d = 0; d < k_cap; ++d) {
                int t = toy_next(h);
                if ((h.size() + 1) % 4 == 0) t = (t + 3) % 64;
                draft.push_back(t);
                h.push_back(t);
            }
        }
        std::vector<int> h = out;
        int n_acc = 0;
        while (n_acc < (int)draft.size() && toy_next(h) == draft[(size_t)n_acc]) {
            h.push_back(draft[(size_t)n_acc++]);
        }
        const int bonus = toy_next(h);
        for (int d = 0; d < n_acc; ++d) out.push_back(draft[(size_t)d]);
        out.push_back(bonus);
        suffix.ingest(draft.data(), (size_t)n_acc);
        suffix.ingest(&bonus, 1);
        if (bypass) {
            casc.observe_bypass((int)draft.size(), n_acc);
            ++bypass_steps;
        } else {
            casc.observe_gpu_step();
            ++gpu_steps;
        }
        if (const int sb = casc.budget(k_cap, 7); sb > 0) {
            const SuffixMatch sm = suffix.match_tail(nullptr, 0, sb, casc.config().min_match_n);
            if (casc.take(sm)) prefetched = sm;
        }
    }
    out.resize(serial.size());
    check(out == serial, "suffix-lookup cascade greedy stream == serial greedy (ndiff = 0)");
    check(bypass_steps > 0, "suffix-lookup bypassed GPU draft at least once");
    check(gpu_steps > 0, "suffix-lookup fell back to GPU draft when appropriate");

    // 3. Diverging 3-gram hits trigger EMA backoff and recover after cooldown.
    SuffixCascade bc(cfg);
    for (int i = 0; i < 6 && bc.cooldown() == 0; ++i) bc.observe_bypass(4, 0);
    check(bc.cooldown() == SuffixCascade::kCooldownSteps && bc.standdowns() == 1,
          "repeated rejected 3-gram bypasses trigger cooldown");
    for (int i = 0; i < SuffixCascade::kCooldownSteps; ++i) bc.observe_gpu_step();
    check(bc.cooldown() == 0 && bc.budget(7, 7) == 7, "cascade recovers after cooldown");
}

static void test_ring_window_ingest_trim() {
    // Stock DFlash-2: ring_cap == sliding_window == 2048.
    {
        int pos0 = 0, n = 4096, r0 = 0;
        check(q4_dflash2_trim_ingest_span(pos0, n, r0, 2048, 2048), "stock trim succeeds");
        check(pos0 == 2048 && r0 == 2048 && n == 2048, "stock trim keeps trailing 2048");
    }
    // Chained DFlash-2: ring_cap = 2 * sliding_window = 4096; only last 2048 are readable by attention.
    {
        int pos0 = 0, n = 4096, r0 = 0;
        check(q4_dflash2_trim_ingest_span(pos0, n, r0, 4096, 2048), "chained 4096 trim succeeds");
        check(pos0 == 2048 && r0 == 2048 && n == 2048,
              "chained trim drops 2048 unreadable rows instead of keeping 4096");
        // Verify coverage for both stock ([anchor_pos - (W - 1), anchor_pos)) and XeDraft ([anchor_pos - W, anchor_pos)).
        const int anchor_pos = 4096;
        const int stock_lo = anchor_pos - (2048 - 1);
        const int xedraft_lo = anchor_pos - 2048;
        check(pos0 <= stock_lo && pos0 <= xedraft_lo && pos0 + n == anchor_pos,
              "trimmed span covers 100% of stock and XeDraft attention windows (ndiff = 0)");
    }
    // Non-zero offsets shift identically.
    {
        int pos0 = 1000, n = 3000, r0 = 128;
        check(q4_dflash2_trim_ingest_span(pos0, n, r0, 4096, 2048), "offset trim succeeds");
        check(pos0 == 1952 && r0 == 1080 && n == 2048, "offset trim shifts pos0 and r0 by drop=952");
    }
    // Smaller spans remain completely untouched.
    {
        int pos0 = 512, n = 2048, r0 = 0;
        check(q4_dflash2_trim_ingest_span(pos0, n, r0, 4096, 2048), "exact window succeeds");
        check(pos0 == 512 && r0 == 0 && n == 2048, "exact window untouched");
        pos0 = 17; n = 64; r0 = 3;
        check(q4_dflash2_trim_ingest_span(pos0, n, r0, 4096, 2048), "short span succeeds");
        check(pos0 == 17 && r0 == 3 && n == 64, "short span untouched");
    }
    // Smaller sliding_window than ring_cap (e.g. non-power-of-two window < 2048 floor).
    {
        int pos0 = 0, n = 2048, r0 = 0;
        check(q4_dflash2_trim_ingest_span(pos0, n, r0, 2048, 1024), "sub-2048 window trim succeeds");
        check(pos0 == 1024 && r0 == 1024 && n == 1024, "sub-2048 window trims to sliding_window=1024");
    }
    // Non-positive n returns false without modifying offsets.
    {
        int pos0 = 5, n = 0, r0 = 2;
        check(!q4_dflash2_trim_ingest_span(pos0, n, r0, 4096, 2048) && pos0 == 5 && r0 == 2,
              "n=0 returns false");
        n = -3;
        check(!q4_dflash2_trim_ingest_span(pos0, n, r0, 4096, 2048) && pos0 == 5 && r0 == 2,
              "n<0 returns false");
    }
}

int main() {
    test_suffix_lookup_env_and_config();
    test_suffix_lookup_step0_and_greedy_parity();
    test_ring_window_ingest_trim();
    std::printf("test_dflash_suffix_cascade_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
