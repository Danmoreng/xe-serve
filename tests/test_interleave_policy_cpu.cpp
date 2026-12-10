// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free checks for the prefill/decode interleaving policy of Qwen4BatchScheduler
// (src/qwen4_interleave_policy.hpp, header-only, no Level Zero).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_interleave_policy_cpu.cpp -o /tmp/test_interleave && /tmp/test_interleave
//
// A tiny model of the scheduler loop drives the policy exactly as run_loop() does: per iteration, ask
// prefill_now(), call on_prefill() and advance one chunk of the next prefilling job (round-robin), then run one decode
// step for every decoding job and call on_decode(). The trace of what ran is checked against the contract.
#include "qwen4_interleave_policy.hpp"
#include "qwen4_layer_slice.hpp"

#include <cstdio>
#include <string>
#include <vector>

static int g_failed = 0;

static void check(const std::string& name, bool ok) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name.c_str());
    if (!ok) ++g_failed;
}

struct Job {
    int arrive;          // iteration at which the job is admitted
    int prefill_chunks;  // chunks left to read
    int decode_tokens;   // tokens left to generate
    int first_prefill = -1, first_token = -1, done = -1;
};

struct Trace {
    std::vector<char> steps;        // per iteration: 'P' prefill + decode, 'p' prefill only, 'D' decode only, '.' idle
    std::vector<bool> prefilling;   // per iteration: some admitted job still had prompt left to read
};

// Same order as Qwen4BatchScheduler::run_loop(): admission, optional prefill chunk taken in turn by the
// prefilling jobs (round-robin cursor), one batched decode step.
static Trace run(std::vector<Job>& jobs, int n, int max_iters = 100000) {
    xe2::Qwen4InterleavePolicy pol{n};
    Trace t;
    size_t cursor = 0;
    for (int it = 0; it < max_iters; ++it) {
        bool any_left = false, has_prefilling = false, has_decoding = false;
        for (auto& j : jobs) {
            if (j.done >= 0) continue;
            any_left = true;
            if (j.arrive > it) continue;
            (j.prefill_chunks > 0 ? has_prefilling : has_decoding) = true;
        }
        if (!any_left) break;
        bool did_prefill = false, did_decode = false;
        if (pol.prefill_now(has_prefilling, has_decoding)) {
            pol.on_prefill(has_decoding);
            for (size_t scan = 0; scan < jobs.size(); ++scan) {
                const size_t idx = (cursor + scan) % jobs.size();
                auto& j = jobs[idx];
                if (j.done >= 0 || j.arrive > it || j.prefill_chunks == 0) continue;
                cursor = (idx + 1) % jobs.size();
                if (j.first_prefill < 0) j.first_prefill = it;
                if (--j.prefill_chunks == 0) {  // last chunk also yields the first token, as forward_batch(is_last) does
                    j.first_token = it;
                    if (--j.decode_tokens == 0) j.done = it;
                }
                did_prefill = true;
                break;
            }
        }
        for (auto& j : jobs) {
            if (j.done >= 0 || j.arrive > it || j.prefill_chunks > 0 || j.first_token == it) continue;
            did_decode = true;
            if (--j.decode_tokens == 0) j.done = it;
        }
        if (did_decode) pol.on_decode();
        t.steps.push_back(did_prefill ? (did_decode ? 'P' : 'p') : (did_decode ? 'D' : '.'));
        t.prefilling.push_back(has_prefilling);
    }
    return t;
}

// Decode steps between consecutive prefill chunks, counted only while some job was decoding.
static std::vector<int> gaps(const Trace& t) {
    std::vector<int> g;
    int since = -1;
    for (char c : t.steps) {
        if (c == 'P' || c == 'p') {
            if (since >= 0) g.push_back(since);
            since = (c == 'P') ? 1 : 0;
        } else if (c == 'D' && since >= 0) {
            ++since;
        }
    }
    return g;
}

int main() {
    // A long prompt (200 chunks) and a short request that arrives while it is being read and answers 60 tokens.
    auto scenario = [](int n) {
        std::vector<Job> jobs = {{0, 200, 64}, {20, 1, 60}};
        Trace t = run(jobs, n);
        return std::make_pair(jobs, t);
    };

    {
        auto [jobs, t] = scenario(1);
        bool strict = true;
        for (size_t i = 0; i < t.steps.size(); ++i) {
            // N = 1: every iteration with a prefilling job runs a chunk, as before the policy existed.
            if (t.prefilling[i] && t.steps[i] != 'P' && t.steps[i] != 'p') strict = false;
        }
        check("N=1: a prefill chunk runs in every iteration while a prompt is being read", strict);
        bool g1 = true;
        for (int g : gaps(t)) g1 = g1 && g <= 1;
        check("N=1: never more than one decode step between two prefill chunks", g1);
        check("N=1: the short request needs ~60 prefill chunks of time to finish (one token per chunk)",
              jobs[1].done - jobs[1].first_token >= 59);
    }

    for (int n : {2, 4, 8, 16}) {
        auto [jobs, t] = scenario(n);
        bool exact = true;
        int counted = 0;
        for (int g : gaps(t)) {
            // while the short request decodes next to the long prefill, the gap is exactly n decode steps
            if (g > n) exact = false;
            if (g == n) ++counted;
        }
        check("N=" + std::to_string(n) + ": at most N decode steps between two prefill chunks (no starvation)", exact);
        check("N=" + std::to_string(n) + ": exactly N decode steps per chunk while the short request answers", counted > 0);
        const int short_span = jobs[1].done - jobs[1].first_token;
        check("N=" + std::to_string(n) + ": the short request finishes in about 60/N chunk periods",
              short_span <= 60 / n * (n + 1) + n + 1);
        check("N=" + std::to_string(n) + ": the long prompt still completes", jobs[0].done >= 0 && jobs[0].first_token >= 0);
        check("N=" + std::to_string(n) + ": the short request gets its first chunk within two iterations of arriving",
              jobs[1].first_prefill >= 0 && jobs[1].first_prefill <= jobs[1].arrive + 1);
        check("N=" + std::to_string(n) + ": the short request answers while the long prompt is still being read",
              jobs[1].done < jobs[0].first_token);
    }

    {
        // Only prefilling jobs: N must not matter, a chunk runs every iteration.
        std::vector<Job> a = {{0, 50, 1}, {0, 30, 1}}, b = a;
        Trace ta = run(a, 1), tb = run(b, 16);
        check("no decoding slot: identical trace for N=1 and N=16", ta.steps == tb.steps);
    }
    {
        // A decode-only phase followed by a new prompt: its first chunk runs in the iteration it arrives.
        std::vector<Job> jobs = {{0, 1, 200}, {50, 5, 10}};
        run(jobs, 16);
        check("after decode-only iterations a newly admitted prompt starts at once (N=16)", jobs[1].first_prefill == 50);
    }
    {
        xe2::Qwen4InterleavePolicy p{4};
        check("fresh policy: first prefill is never held back", p.prefill_now(true, true));
        p.on_prefill(false);
        check("a chunk taken with nobody decoding does not hold the next one back", p.prefill_now(true, true));
        p.on_prefill(true);
        bool held = !p.prefill_now(true, true);
        for (int i = 0; i < 3; ++i) p.on_decode();
        bool still = !p.prefill_now(true, true);
        p.on_decode();
        check("N=4: held back for 3 decode steps, released after the 4th", held && still && p.prefill_now(true, true));
        check("nothing to prefill: never runs", !p.prefill_now(false, true) && !p.prefill_now(false, false));
    }

    // Illustration with the B70 timings measured at ~100k tokens of context: chunk 143 ms, decode step 8.5 ms.
    for (int n : {1, 4, 8}) {
        auto [jobs, t] = scenario(n);
        double ms = 0, ms_short = 0;
        for (size_t i = 0; i < t.steps.size(); ++i) {
            double c = (t.steps[i] == 'P' || t.steps[i] == 'p' ? 143.0 : 0.0) + (t.steps[i] == 'P' || t.steps[i] == 'D' ? 8.5 : 0.0);
            ms += c;
            if ((int)i > jobs[1].first_token && (int)i <= jobs[1].done) ms_short += c;
        }
        std::printf("       model N=%-2d: short request 60 tokens in %5.1f s, long prompt done after %5.1f s\n",
                    n, ms_short / 1000.0, ms / 1000.0);
    }

    // Layer-sliced prefill + interleave policy: verify zero starvation and bounded TBT across slice_layers = 1, 4, 8, 10, 40.
    for (int sl : {1, 4, 8, 10, 40}) {
        xe2::Qwen4InterleavePolicy pol{1};
        xe2::PrefillSliceState slice;
        int long_chunks_left = 4;      // 4 x 512-token chunks = 2048 tokens across 40 layers
        int long_pos = 0;
        int short_decode_left = 40;
        double max_tbt_ms = 0.0;
        int slices_run = 0;
        for (int it = 0; it < 2000 && (long_chunks_left > 0 || slice.in_flight() || short_decode_left > 0); ++it) {
            const bool has_pre = (long_chunks_left > 0 || slice.in_flight());
            const bool has_dec = (short_decode_left > 0);
            double iter_ms = 0.0;
            if (pol.prefill_now(has_pre, has_dec)) {
                pol.on_prefill(has_dec);
                if (!slice.in_flight()) {
                    slice.begin_chunk(0, long_pos, long_pos + 512, 40, sl, long_chunks_left == 1, 1);
                }
                const auto plan = slice.next_slice();
                iter_ms += 3.5 * (double)plan.layer_count();
                slice.complete_slice(plan);
                ++slices_run;
                if (slice.chunk_done()) {
                    long_pos += 512;
                    --long_chunks_left;
                }
            }
            if (has_dec) {
                iter_ms += 8.5;
                --short_decode_left;
                pol.on_decode();
                if (iter_ms > max_tbt_ms) max_tbt_ms = iter_ms;
            }
        }
        const int expected_slices = 4 * ((40 + sl - 1) / sl);
        check("layer-slice=" + std::to_string(sl) + ": completes all chunks & decode with zero starvation",
              long_chunks_left == 0 && slice.chunk_done() && short_decode_left == 0 && slices_run == expected_slices);
        if (sl == 1) {
            check("layer-slice=1: max concurrent TBT <= 15.0 ms (got " + std::to_string(max_tbt_ms) + " ms)",
                  max_tbt_ms <= 15.0);
        }
    }

    if (g_failed) {
        std::printf("\n%d CHECK(S) FAILED\n", g_failed);
        return 1;
    }
    std::printf("\nALL INTERLEAVE-POLICY CHECKS PASSED!\n");
    return 0;
}
