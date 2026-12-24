// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Plan records, environment switches and slot arithmetic of the Qwen4 routed-expert planner (qwen4_moe_residency.hpp). GPU-free.
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

struct MoeLoad {
    int32_t key = -1;   // layer * E + expert
    int32_t slot = -1;
    int32_t evicted_key = -1;   // previous resident displaced from `slot`, or -1 if slot was free/probation
};

struct MoeWave {
    std::vector<int32_t> experts;  // experts the wave's tiles read (expert id within the layer), in tile order
    std::vector<int32_t> slots;    // slots[i] holds experts[i] when the wave runs
    std::vector<MoeLoad> loads;    // empty for wave 0 (hits)
    int fence = -1;                // the copy engine waits for wave `fence` to finish before these loads; always < wave index
};

struct MoeDecodePlan {
    static constexpr int kMaxPairs = 128; // matches Q4_GRP_PAIRS_MAX (M=8 * top_k=16)
    int32_t slot_ids[kMaxPairs];   // slot per routed pair, in router order
    int n_pairs = 0;
    int n_distinct = 0;            // distinct experts of this step
    std::vector<MoeLoad> loads;    // misses, in the order they were assigned (ascending last-use token)
};

struct MoePrefillPlan {
    std::vector<MoeWave> waves;    // waves[0] = hits (may be empty), waves[1..] = loads
    int n_hits = 0, n_misses = 0;  // distinct experts of the chunk: resident vs loaded
};

struct MoeResidencyStats {
    uint64_t dec_hits = 0, dec_misses = 0;       // distinct (layer, step, expert) lookups
    uint64_t pre_hits = 0, pre_misses = 0;       // distinct (layer, chunk, expert) lookups
    uint64_t pre_calls = 0, pre_waves = 0;
    uint64_t cross_layer_evictions_prefill = 0;  // slots taken from another layer to refill the float / grow a layer to quota
    uint64_t float_refills = 0;                  // prefill plans that had to refill the float
    int min_float_at_plan = INT32_MAX;           // smallest free-slot count right after the float refill of any prefill plan
    // Zero-Belady prefill tail-streaming (XE_QWEN4_PREFILL_STREAM=1, dedicated probation window):
    uint64_t pre_streamed = 0;                   // prefill misses streamed through a probation slot (zero persistent evictions)
    uint64_t pre_same_slot = 0;                  // prefill misses that recycled a same-plan persistent stream slot (fenced)
    uint64_t pre_warm_evicted = 0;               // prefill misses that had to replace a warm resident (fallback when the window is exhausted)
    uint64_t pre_tail_kept = 0;                  // persistent stream slots left resident at the end of a chunk (tail of the prompt)
    // Decode / verify LFU victim gate + probation streaming:
    uint64_t dec_free_promotions = 0;            // decode misses promoted into a genuinely free persistent slot
    uint64_t dec_lfu_evictions = 0;              // decode misses promoted through the LFU victim gate
    uint64_t dec_streamed = 0;                   // decode/verify misses streamed into a probation slot (no persistent resident evicted)
};

// XE_QWEN4_PREFILL_STREAM: whole number in [0, 1]; unset/empty is 1. Fails closed on anything else.
inline bool qwen4_parse_prefill_stream(const char* value) {
    if (value == nullptr || *value == '\0') return true;
    if (value[0] == '0' && value[1] == '\0') return false;
    if (value[0] == '1' && value[1] == '\0') return true;
    throw std::runtime_error(std::string("Fail-closed: XE_QWEN4_PREFILL_STREAM must be 0 or 1 (got '") + value + "')");
}

// XE_NO_PREFILL_FREQ_RESIDENCY: unset/empty/0 enables frequency-guided prefill residency; 1 rolls back.
inline bool qwen4_parse_prefill_freq_residency(const char* v) {
    if (!v || !*v || (v[0] == '0' && !v[1])) return true;
    if (v[0] == '1' && !v[1]) return false;
    throw std::runtime_error(std::string("Fail-closed: XE_NO_PREFILL_FREQ_RESIDENCY must be 0 or 1 (got '") + v + "')");
}

// Probation (tail-streaming) slots carved from a class slab sized S. Two banks of at most W slots let every prefill
// miss wave run in its parity bank and reuse the same slots two waves later with a fence; decode/verify streams
// low-frequency misses through the same window without evicting a persistent resident. Never takes the pool below
// the policy minimum, and wedges at most 1/16 of the slab (slack/8 when tighter).
inline constexpr int kQwen4ProbSlotsMax = 128;
inline int qwen4_prob_slots(int L, int S, int W, bool global, bool enable) {
    if (!enable || S <= 0) return 0;
    const int F = 2 * W;
    const int min_S = global ? (64 + F + 64) : (64 * L + F);
    if (S <= min_S) return 0;
    const int slack = S - min_S;
    const int want = std::min(kQwen4ProbSlotsMax, 2 * W);
    const int p = std::min(want, std::min(slack / 8, S / 16));
    return std::max(0, p);
}

}  // namespace xe2
