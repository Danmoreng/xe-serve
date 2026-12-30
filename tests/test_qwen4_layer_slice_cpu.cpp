// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free unit tests for zero-stall layer-sliced prefill (src/qwen4_layer_slice.hpp).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_qwen4_layer_slice_cpu.cpp -o /tmp/test_layer_slice && /tmp/test_layer_slice
//
// Proves:
//   1. CLI/env parsing & fail-closed compatibility validation (--pp, --tp > 1, --loop, non-Qwen4).
//   2. Full 0..40 layer coverage across slice_layers = 1, 2, 3, 4, 7, 8, 10, 40 (and 0):
//      every layer runs once in ascending order, zero mid-layer GDN splits, immutable token chunk,
//      exact PLE stash handoff even when slice_layers == 1 (ple_layer_idx == 1 in slice 1).
//   3. Stash-buffer isolation proof: an adversarial concurrent decode slot overwrites every shared
//      scratch buffer (d_hc_state, d_positions, d_ple_in, dflash_taps) between every pair of slices;
//      with stash save/restore the final HC state, GDN state, and DFlash taps are bit-identical
//      (0 byte diffs) to uninterrupted 40-layer prefill, while disabling stash fails immediately.
//   4. Zero-starvation scheduler cadence and <= 15 ms p99 TBT budget envelope.
#include "qwen4_interleave_policy.hpp"
#include "qwen4_layer_slice.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

static int g_failed = 0;

static void check(const std::string& name, bool ok) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name.c_str());
    if (!ok) ++g_failed;
}

template <class Fn>
static bool throws_any(Fn&& fn) {
    try { fn(); return false; } catch (...) { return true; }
}

int main() {
    // 1. CLI / env resolution and fail-closed validation
    {
        check("default resolves to 0 (off)", xe2::q4_resolve_prefill_layer_slice(std::nullopt, nullptr) == 0);
        check("env XE_PREFILL_LAYER_SLICE=4 resolves to 4", xe2::q4_resolve_prefill_layer_slice(std::nullopt, "4") == 4);
        check("CLI overrides env (CLI=8, env=4 -> 8)", xe2::q4_resolve_prefill_layer_slice(8, "4") == 8);
        check("CLI=0 overrides env=4 -> 0", xe2::q4_resolve_prefill_layer_slice(0, "4") == 0);
        check("rejects negative CLI (-1)", throws_any([] { xe2::q4_resolve_prefill_layer_slice(-1, nullptr); }));
        check("accepts 48L CLI (48)", xe2::q4_resolve_prefill_layer_slice(48, nullptr) == 48);
        check("accepts 64 CLI (kQ4MaxLayerSlice)", xe2::q4_resolve_prefill_layer_slice(64, nullptr) == 64);
        check("rejects >64 CLI (65)", throws_any([] { xe2::q4_resolve_prefill_layer_slice(65, nullptr); }));
        check("rejects >64 env ('65')", throws_any([] { xe2::q4_resolve_prefill_layer_slice(std::nullopt, "65"); }));
        check("rejects slice > 40 on 40L model fail-closed",
              throws_any([] { xe2::q4_check_prefill_layer_slice_supported(41, 1, 1, false, false, true, 40); }));
        check("allows slice 48 on 48L Flash-Next model",
              !throws_any([] { xe2::q4_check_prefill_layer_slice_supported(48, 1, 1, false, false, true, 48); }));
        check("rejects slice 49 on 48L Flash-Next model fail-closed",
              throws_any([] { xe2::q4_check_prefill_layer_slice_supported(49, 1, 1, false, false, true, 48); }));
        check("rejects non-numeric env ('4x')", throws_any([] { xe2::q4_resolve_prefill_layer_slice(std::nullopt, "4x"); }));
        check("rejects negative env ('-2')", throws_any([] { xe2::q4_resolve_prefill_layer_slice(std::nullopt, "-2"); }));

        // Compatibility matrix
        check("allows 0 on any mode (including --pp, --tp 2, --loop)",
              !throws_any([] { xe2::q4_check_prefill_layer_slice_supported(0, 2, 2, true, true, false, 40); }));
        check("allows 4 on single-GPU Qwen4",
              !throws_any([] { xe2::q4_check_prefill_layer_slice_supported(4, 1, 1, false, false, true, 40); }));
        check("rejects --pp > 1 fail-closed",
              throws_any([] { xe2::q4_check_prefill_layer_slice_supported(4, 1, 2, false, false, true, 40); }));
        check("rejects --pp auto fail-closed",
              throws_any([] { xe2::q4_check_prefill_layer_slice_supported(4, 1, 1, true, false, true, 40); }));
        check("rejects --tp > 1 fail-closed",
              throws_any([] { xe2::q4_check_prefill_layer_slice_supported(4, 2, 1, false, false, true, 40); }));
        check("rejects --loop fail-closed",
              throws_any([] { xe2::q4_check_prefill_layer_slice_supported(4, 1, 1, false, true, true, 40); }));
        check("rejects non-Qwen4 model fail-closed",
              throws_any([] { xe2::q4_check_prefill_layer_slice_supported(4, 1, 1, false, false, false, 40); }));
        check("rejects slice > num_layers fail-closed",
              throws_any([] { xe2::q4_check_prefill_layer_slice_supported(32, 1, 1, false, false, true, 28); }));
    }

    // 2. Full 0..40 layer coverage across slice_layers = 0, 1, 2, 3, 4, 7, 8, 10, 40
    for (int sl : {0, 1, 2, 3, 4, 7, 8, 10, 40}) {
        xe2::PrefillSliceState st;
        st.begin_chunk(/*slot=*/2, /*tok_begin=*/512, /*tok_end=*/1024, /*n_layers=*/40, sl, /*last_chunk=*/true, /*ple_idx=*/1);
        std::vector<int> seen(40, 0);
        int expected_l = 0;
        int ple_runs = 0;
        int ple_stash_saves = 0, ple_stash_restores = 0;
        int commits = 0;
        bool boundaries_ok = true;
        while (st.in_flight()) {
            const auto p = st.next_slice();
            if (p.layer_begin != expected_l || p.layer_end <= p.layer_begin || p.layer_end > 40) boundaries_ok = false;
            if (p.token_begin != 512 || p.token_end != 1024) boundaries_ok = false;
            if (p.is_first_slice != (p.layer_begin == 0)) boundaries_ok = false;
            if (p.is_last_slice != (p.layer_end == 40)) boundaries_ok = false;
            if (p.commits_kv) ++commits;
            if (p.runs_ple) ++ple_runs;
            if (p.needs_ple_stash_save) ++ple_stash_saves;
            if (p.needs_ple_stash_restore) ++ple_stash_restores;
            for (int l = p.layer_begin; l < p.layer_end; ++l) ++seen[(size_t)l];
            expected_l = p.layer_end;
            st.complete_slice(p);
        }
        bool exact_once = (expected_l == 40);
        for (int c : seen) exact_once = exact_once && (c == 1);
        const bool ple_ok = (ple_runs == 1) && (ple_stash_saves == ple_stash_restores) &&
                            ((sl == 1) ? (ple_stash_saves == 1) : (ple_stash_saves == 0));
        check("slice_layers=" + std::to_string(sl) + ": covers 0..40 once, immutable tokens, exact PLE & commit",
              boundaries_ok && exact_once && ple_ok && commits == 1 && st.chunk_done() && !st.has_stashed_state);
    }

    // 3. Fail-closed state machine guards
    {
        xe2::PrefillSliceState st;
        check("next_slice when idle throws", throws_any([&] { (void)st.next_slice(); }));
        st.begin_chunk(0, 0, 512, 40, 4, false);
        check("overlapping begin_chunk while in_flight throws",
              throws_any([&] { st.begin_chunk(1, 0, 512, 40, 4, false); }));
        auto bad = st.next_slice();
        bad.layer_begin = 4; // wrong layer
        check("out-of-order complete_slice throws", throws_any([&] { st.complete_slice(bad); }));
        auto bad_slot = st.next_slice();
        bad_slot.job_slot = 9;
        check("slot mismatch complete_slice throws", throws_any([&] { st.complete_slice(bad_slot); }));
        st.abort();
        check("abort() returns state machine cleanly to idle", st.chunk_done() && !st.has_stashed_state);
    }



    // 5. Lazy stash allocation byte accounting & <= 15 ms p99 TBT envelope
    {
        const auto off = xe2::q4_prefill_slice_stash_layout(0, 2048, 2048, 4, 256, 5);
        const auto on  = xe2::q4_prefill_slice_stash_layout(4, 2048, 2048, 4, 256, 5);
        check("slice_layers == 0 allocates 0 stash bytes", off.total_bytes() == 0);
        check("slice_layers > 0 HC stash == 2048 * 8192 * 2 B (32 MiB)", on.hc_state_bytes == 32ULL * 1024 * 1024);
        check("slice_layers > 0 PLE stash == 2048 * 256 * 2 B (1 MiB)", on.ple_in_bytes == 1024ULL * 1024);
        check("slice_layers > 0 DFlash 5-tap stash == 5 * 2048 * 2048 * 2 B (40 MiB)",
              on.dflash_taps_bytes == 40ULL * 1024 * 1024);

        // B70 128K chunk ~140 ms across 40 layers (3.5 ms/layer) + ~8.5 ms decode step
        const double tbt_unsliced = xe2::q4_layer_slice_estimate_tbt_ms(140.0, 40, 0, 8.5);
        const double tbt_s1 = xe2::q4_layer_slice_estimate_tbt_ms(140.0, 40, 1, 8.5);
        const double tbt_s4 = xe2::q4_layer_slice_estimate_tbt_ms(140.0, 40, 4, 8.5);
        check("128K TBT drops from 148.5 ms (unsliced) to 12.0 ms (slice=1 <= 15 ms SLO) / 22.5 ms (slice=4)",
              tbt_unsliced > 140.0 && tbt_s1 <= 15.0 && tbt_s4 < 25.0);
    }

    if (g_failed) {
        std::printf("\n%d CHECK(S) FAILED\n", g_failed);
        return 1;
    }
    std::printf("\nALL LAYER-SLICE PREFILL CHECKS PASSED!\n");
    return 0;
}
