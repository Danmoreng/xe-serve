// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Row-budget planner for batched DFlash speculative rounds (header-only, no Level Zero, CPU-testable:
// tests/test_qwen4_swarm_scheduler_cpu.cpp).
//
// One round verifies active decoding slots in ONE packed forward: slot i contributes an anchor row plus
// k_i draft rows, contiguous, in lane order. The packed batch is capped by the multi-slot verify width
// (kMaxMultiSlotVerifyM = 32 rows, the engine's kMsRows / kGraphSlots extent) and by the engine's
// max_decode_batch_ (32 on 32 GiB B70; 16 on 12-16 GiB B580, where weighted deficit selection serves
// 8 lanes/round with zero starvation). Across up to kSwarmMaxSlots = 16 participants:
//
//   - Default-ON (`use_conf_rows` for C >= 2 across speculative quants — EXL3, KroQ, etc.): every
//     active lane gets its anchor row first, then remaining verify rows are assigned greedily by
//     confidence-weighted marginal expected accepted tokens (priority_weight * alpha^(k+1)), failing
//     closed (`rows = 0`, `InvalidTelemetry`) on NaN/Inf/out-of-range telemetry.
//   - Opt-in `--swarm-row-alloc dp`: exact finite-DP allocator with the same fail-closed contract.
//   - Opt-in (`XE_ENABLE_ADAPTIVE_SWARM_M32=1`): enables `conf_rows` + EXL3 `M <= 32` swarm verify (default OFF: keeps baseline EXL3 `exl3_exact16` `M <= 16`,
//     `C <= 8`) and the legacy uniform + deficit-round-robin planner across quants (1: every active
//     lane gets its anchor row; 2: uniform cap `(budget - active) / drafting`; 3: for C > 4, leftover
//     rows rotate one at a time via a persisted cursor).
//
// C == 1 keeps the single-slot ceiling only. The plan is an upper bound: adaptive K may lower a lane's
// k after propose, never raise it.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>

#include "swarm_row_allocator.hpp"

namespace xe2 {

inline constexpr int kSwarmMaxSlots = 16;        // lanes per round (one bit each in RoundPlan::active_mask)
inline constexpr int kMaxMultiSlotVerifyM = 32;  // packed verify rows per round (== Qwen4Engine::kMsRows)
inline constexpr int kSwarmMaxDraftK = 15;       // per-lane draft rows (DFlash-2 K=7 / Glimpse B=16 K=15)
inline constexpr int kSwarmLegacyMaxSlots = 4;   // C <= 4: uniform cap only (legacy rollback behaviour)

struct SwarmCaps {
    int max_active_slots = kSwarmMaxSlots;
    int max_verify_rows = kMaxMultiSlotVerifyM;
    int max_draft_k = kSwarmMaxDraftK;
};

// Inputs for deciding the verify row budget and participant cap of a DFlash swarm round.
// Default-ON enables confidence-weighted unequal-row allocation (`conf_rows`) for C >= 2 across
// speculative quants (EXL3, KroQ, etc.) and lifts EXL3 batched verify up to
// min(engine_max_decode_batch, 32): 32 rows on 32 GiB B70 (all C <= 16 lanes in one round), and
// 16 rows on 12-16 GiB B580 (where weighted deficit round-robin serves 8 lanes/round with zero
// starvation). Default disable_adaptive_m32=true (enable via XE_ENABLE_ADAPTIVE_SWARM_M32=1) preserves exact
// baseline scheduling (EXL3 exact16 M <= 16 / C <= 8 and legacy uniform/deficit row planning).
struct SwarmVerifyBudgetPolicy {
    bool is_exl3 = false;
    int engine_max_decode_batch = kMaxMultiSlotVerifyM;
    int input_slots = 0;
    bool swarm_row_alloc_dp = false;
    bool disable_adaptive_m32 = true;
    bool force_m32 = false;
};

struct SwarmVerifyBudgetDecision {
    bool allow_round = false;
    int max_verify_rows = 0;
    int participant_capacity = 0;
    bool need_participant_selection = false;
    bool use_conf_rows = false;
};

// One compact lane offered to the EXL3 DP participant selector.  lane_index is
// the position in the scheduler's current decode batch; slot_id is the stable
// physical slot used for the persisted deficit/lag state.
struct SwarmParticipantCandidate {
    size_t lane_index = 0;
    int slot_id = -1;
    double priority_weight = 1.0;
};

// Weighted deficit selection for narrow exact-verify budgets.  A lane's score
// is weight * (rounds_since_selected + 1), so high-priority lanes win capacity
// while every bypassed low-priority lane eventually becomes impossible to
// starve.  Selected lanes are returned in their original lane order because
// the verify packer expects stable lane-order row blocks.  No heap allocation:
// the production scheduler keeps the output in a fixed-size array.
inline size_t select_swarm_participants(std::span<const SwarmParticipantCandidate> candidates,
                                        std::array<uint8_t, 32>& lag_by_slot,
                                        size_t capacity,
                                        std::span<size_t> out_lane_indices) noexcept {
    if (candidates.empty() || capacity == 0 || out_lane_indices.empty()) return 0;
    const size_t n = std::min<size_t>(candidates.size(), 32);
    capacity = std::min({capacity, n, out_lane_indices.size()});
    struct Entry {
        size_t order = 0;
        size_t lane_index = 0;
        int slot_id = -1;
        double score = 0.0;
        uint32_t lag = 0;
    };
    std::array<Entry, 32> entries{};
    for (size_t i = 0; i < n; ++i) {
        const auto& c = candidates[i];
        if (c.slot_id < 0 || c.slot_id >= 32) return 0;
        const uint32_t lag = lag_by_slot[(size_t)c.slot_id];
        entries[i] = Entry{i, c.lane_index, c.slot_id, c.priority_weight * (double)(lag + 1), lag};
    }
    std::sort(entries.begin(), entries.begin() + (ptrdiff_t)n, [](const Entry& a, const Entry& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.lag != b.lag) return a.lag > b.lag;
        return a.order < b.order;
    });
    std::array<Entry, 32> chosen{};
    for (size_t i = 0; i < capacity; ++i) chosen[i] = entries[i];
    std::sort(chosen.begin(), chosen.begin() + (ptrdiff_t)capacity, [](const Entry& a, const Entry& b) {
        return a.order < b.order;
    });
    std::array<bool, 32> selected{};
    for (size_t i = 0; i < capacity; ++i) {
        out_lane_indices[i] = chosen[i].lane_index;
        selected[(size_t)chosen[i].slot_id] = true;
    }
    for (size_t i = 0; i < n; ++i) {
        const int slot = entries[i].slot_id;
        if (selected[(size_t)slot]) {
            lag_by_slot[(size_t)slot] = 0;
        } else if (lag_by_slot[(size_t)slot] < 255) {
            ++lag_by_slot[(size_t)slot];
        }
    }
    return capacity;
}

// Capacity used only by the opt-in DP mode when the exact verify width cannot
// anchor every waiting lane and still leave useful draft rows.  Half of a
// 16-row EXL3 budget gives the DP eight spare rows to assign by priority;
// wider 32-row budgets keep all sixteen production lanes.
inline int swarm_dp_participant_capacity(int slots, int max_verify_rows) noexcept {
    if (slots <= 0 || max_verify_rows <= 0) return 0;
    return std::min({slots, kSwarmMaxSlots, std::max(1, max_verify_rows / 2)});
}

inline SwarmVerifyBudgetDecision resolve_swarm_verify_budget(const SwarmVerifyBudgetPolicy& p) noexcept {
    SwarmVerifyBudgetDecision out{};
    if (p.input_slots < 1 || p.engine_max_decode_batch < 2) return out;

    const int arena_cap = std::min(p.engine_max_decode_batch, kMaxMultiSlotVerifyM);
    if (p.disable_adaptive_m32) {
        if (p.input_slots > kSwarmMaxSlots) return out;
        const bool exl3_exact16 = p.is_exl3 && p.input_slots >= 2 && !p.force_m32;
        const int verify_rows = exl3_exact16 ? std::min(arena_cap, 16) : arena_cap;
        if (exl3_exact16 && p.input_slots > 8) {
            if (!p.swarm_row_alloc_dp) return out;
            const int cap = swarm_dp_participant_capacity(p.input_slots, verify_rows);
            out.allow_round = cap > 0;
            out.max_verify_rows = verify_rows;
            out.participant_capacity = cap;
            out.need_participant_selection = cap < p.input_slots;
            out.use_conf_rows = false;
            return out;
        }
        if (p.input_slots > verify_rows) return out;
        out.allow_round = true;
        out.max_verify_rows = verify_rows;
        out.participant_capacity = p.input_slots;
        out.need_participant_selection = false;
        out.use_conf_rows = false;
        return out;
    }

    // Default-ON adaptive M<=32 policy (fail-closed to arena_cap when scratch/arena < 32).
    const int verify_rows = arena_cap;
    const int max_participants = std::min(kSwarmMaxSlots, std::max(1, verify_rows / 2));
    const int cap = std::min(p.input_slots, max_participants);
    if (cap <= 0 || cap > verify_rows) return out;
    out.allow_round = true;
    out.max_verify_rows = verify_rows;
    out.participant_capacity = cap;
    out.need_participant_selection = cap < p.input_slots;
    out.use_conf_rows = !p.swarm_row_alloc_dp && cap >= 2;
    return out;
}

// Slot identity is {slot_id, epoch}. The epoch increments every time the slot is recycled, so a completion
// tagged with an older epoch belongs to a finished request and must be dropped.
struct SlotLease {
    int slot_id = -1;
    uint64_t req_id = 0;
    uint32_t epoch = 0;
    bool active = false;
    bool prefilling = false;
    bool drafting = false;

    void acquire(int slot, uint64_t req) {
        slot_id = slot;
        req_id = req;
        ++epoch;
        active = true;
        prefilling = true;
        drafting = false;
    }
    void release() {
        ++epoch;
        active = false;
        prefilling = false;
        drafting = false;
    }
    bool accepts(uint32_t event_epoch) const { return active && event_epoch == epoch; }
};

struct RoundPlan {
    uint16_t active_mask = 0;               // bit per lane (C <= 16)
    PlanStatus status = PlanStatus::InvalidTelemetry;  // why rows is zero; uniform never reports InvalidTelemetry
    uint8_t rows = 0;                       // sum(row_count) <= 32; 0 => no valid plan (caller falls back)
    uint8_t drafting_slots = 0;             // active lanes with a drafter
    std::array<int8_t, kSwarmMaxSlots> k_plan{};    // -1 = no drafter / inactive, else 0..7
    std::array<uint8_t, kSwarmMaxSlots> row_base{};  // row of the lane's anchor token
    std::array<uint8_t, kSwarmMaxSlots> row_count{}; // 1 + k_plan for active lanes, 0 otherwise
    uint64_t round_id = 0;
};

// Persisted across rounds by the owning scheduler.
struct SwarmRoundState {
    uint8_t rr_cursor = 0;   // first lane offered a spare row next round
    uint64_t round_id = 0;   // rounds planned so far
};

// Opt-in controls for the exact finite-DP row allocator and confidence-weighted
// unequal-row allocation (`use_conf_rows`).  When both flags are false,
// `plan_swarm_round` keeps the legacy uniform/deficit-round-robin planner bit-for-bit.
// Invalid telemetry makes the allocator return rows=0 (fail-closed) rather than
// silently clamping or falling back to a different policy.
struct SwarmRoundTuning {
    bool use_finite_dp = false;
    bool use_conf_rows = false;
    AllocatorConfig allocator_config{};
    std::array<double, kSwarmMaxSlots> priority_weight{};
    std::array<double, kSwarmMaxSlots> acceptance{};

    SwarmRoundTuning() {
        priority_weight.fill(1.0);
        acceptance.fill(0.5);
    }
};

// Compatibility-shaped per-lane input for callers of the original PR 1.2
// integration adapter.  SwarmRoundTuning is the production wired control path;
// this struct remains a small type-safe lane-offer interface for tests and
// embedders that already construct allocator inputs explicitly.
struct SwarmAllocatorOffer {
    bool drafting = true;
    double priority_weight = 1.0;
    double acceptance = 0.5;
    int max_k = kSwarmMaxDraftK;
};

inline RoundPlan invalid_round_plan(PlanStatus status, uint16_t active_mask = 0, uint64_t round_id = 0) {
    RoundPlan plan;
    plan.k_plan.fill(-1);
    plan.active_mask = active_mask;
    plan.status = status;
    plan.round_id = round_id;
    return plan;
}

inline RoundPlan round_plan_from_allocation(const AllocationPlan& a, uint16_t active_mask) {
    RoundPlan plan;
    plan.k_plan.fill(-1);
    plan.active_mask = active_mask;
    plan.round_id = a.round_id;
    plan.status = a.status;
    if (!a.valid || a.rows == 0 || a.rows > kMaxMultiSlotVerifyM) {
        if (a.status == PlanStatus::Ok) plan.status = PlanStatus::InvalidTelemetry;
        return plan;
    }
    uint8_t expected_row = 0;
    for (int i = 0; i < kSwarmMaxSlots; ++i) {
        if (!(active_mask >> i & 1u)) continue;
        const int k = a.k_plan[(size_t)i];
        if (k < -1 || k > kSwarmMaxDraftK) {
            return invalid_round_plan(PlanStatus::InvalidTelemetry, active_mask, a.round_id);
        }
        const int expected_count = 1 + (k > 0 ? k : 0);
        if (a.row_base[(size_t)i] != expected_row || a.row_count[(size_t)i] != expected_count) {
            return invalid_round_plan(PlanStatus::InvalidTelemetry, active_mask, a.round_id);
        }
        plan.k_plan[(size_t)i] = (int8_t)k;
        plan.row_base[(size_t)i] = a.row_base[(size_t)i];
        plan.row_count[(size_t)i] = a.row_count[(size_t)i];
        expected_row = (uint8_t)(expected_row + a.row_count[(size_t)i]);
    }
    if (expected_row != a.rows) {
        return invalid_round_plan(PlanStatus::InvalidTelemetry, active_mask, a.round_id);
    }
    plan.rows = a.rows;
    plan.drafting_slots = a.drafting_slots;
    plan.status = PlanStatus::Ok;
    return plan;
}

inline RoundPlan round_plan_from_allocation(const AllocationPlan& alloc, uint16_t active_mask,
                                            uint64_t round_id) {
    RoundPlan plan = round_plan_from_allocation(alloc, active_mask);
    plan.round_id = round_id;
    return plan;
}

inline RoundPlan plan_swarm_round_finite_dp(const SwarmCaps& caps, int row_budget, uint16_t active_mask,
                                            const std::array<int8_t, kSwarmMaxSlots>& k_want,
                                            SwarmRoundState& state, const SwarmRoundTuning& tuning) {
    const uint64_t round_id = state.round_id++;
    std::array<SlotOffer, kAllocatorMaxSlots> offers{};
    for (int i = 0; i < kSwarmMaxSlots; ++i) {
        const bool drafting = k_want[(size_t)i] >= 0;
        int ceiling = 0;
        if (drafting) {
            ceiling = (int)k_want[(size_t)i];
            if (ceiling > caps.max_draft_k) ceiling = caps.max_draft_k;
            if (ceiling > kSwarmMaxDraftK) ceiling = kSwarmMaxDraftK;
        }
        offers[(size_t)i].drafting = drafting;
        offers[(size_t)i].priority_weight = tuning.priority_weight[(size_t)i];
        offers[(size_t)i].acceptance = tuning.acceptance[(size_t)i];
        offers[(size_t)i].max_k = ceiling;
    }
    AllocatorConfig cfg = tuning.allocator_config;
    cfg.max_verify_rows = caps.max_verify_rows;
    AllocationPlan allocation = allocate_swarm_rows(cfg, (uint32_t)active_mask, offers, row_budget);
    allocation.round_id = round_id;
    return round_plan_from_allocation(allocation, active_mask);
}

// Original adapter-shaped exact finite-DP entry point.  It shares the same
// hardened allocator and fail-closed conversion contract; production serving
// uses the SwarmRoundTuning overload through plan_swarm_round below.
inline RoundPlan plan_swarm_round_finite_dp(
        const SwarmCaps& caps, int row_budget, uint16_t active_mask,
        const std::array<SwarmAllocatorOffer, kSwarmMaxSlots>& lane_offers,
        SwarmRoundState& state, const AllocatorConfig& allocator_cfg = {}) {
    std::array<SlotOffer, kAllocatorMaxSlots> offers{};
    for (int i = 0; i < kSwarmMaxSlots; ++i) {
        offers[(size_t)i].drafting = lane_offers[(size_t)i].drafting;
        offers[(size_t)i].priority_weight = lane_offers[(size_t)i].priority_weight;
        offers[(size_t)i].acceptance = lane_offers[(size_t)i].acceptance;
        offers[(size_t)i].max_k = lane_offers[(size_t)i].max_k < caps.max_draft_k
                                      ? lane_offers[(size_t)i].max_k : caps.max_draft_k;
    }
    AllocatorConfig cfg = allocator_cfg;
    cfg.max_verify_rows = caps.max_verify_rows;
    const uint64_t round_id = state.round_id++;
    const AllocationPlan alloc = allocate_swarm_rows(cfg, active_mask, offers, row_budget);
    return round_plan_from_allocation(alloc, active_mask, round_id);
}

// Confidence-weighted unequal-row verify allocator (`conf_rows`).
// Maximizes expected accepted draft tokens sum_i w_i * sum_{j=1..k_i} alpha_i^j
// under the hard verify row budget min(row_budget, caps.max_verify_rows, kMaxMultiSlotVerifyM).
// Because alpha_i in [0, 1], marginal gain w_i * alpha_i^(k+1) is concave in k, so greedy
// marginal-gain allocation is globally exact, strictly monotonic in alpha_i for equal weights,
// O(budget * C) with zero heap allocations, and fail-closed on invalid telemetry.
inline RoundPlan plan_swarm_round_conf_rows(const SwarmCaps& caps, int row_budget, uint16_t active_mask,
                                            const std::array<int8_t, kSwarmMaxSlots>& k_want,
                                            SwarmRoundState& state, const SwarmRoundTuning& tuning) {
    RoundPlan plan;
    plan.k_plan.fill(-1);
    plan.round_id = state.round_id++;
    int budget = row_budget < caps.max_verify_rows ? row_budget : caps.max_verify_rows;
    if (budget > kMaxMultiSlotVerifyM) budget = kMaxMultiSlotVerifyM;
    const int max_k = caps.max_draft_k < kSwarmMaxDraftK ? caps.max_draft_k : kSwarmMaxDraftK;

    int active = 0, drafting = 0;
    std::array<int, kSwarmMaxSlots> ceiling{};
    std::array<double, kSwarmMaxSlots> alpha{};
    std::array<double, kSwarmMaxSlots> next_gain{};
    for (int i = 0; i < kSwarmMaxSlots; ++i) {
        if (!(active_mask >> i & 1u)) continue;
        ++active;
        if (k_want[i] < 0) continue;
        const double w = tuning.priority_weight[(size_t)i];
        const double a = tuning.acceptance[(size_t)i];
        if (!std::isfinite(w) || w <= 0.0 || !std::isfinite(a) || a < 0.0 || a > 1.0) {
            return invalid_round_plan(PlanStatus::InvalidTelemetry, active_mask, plan.round_id);
        }
        ++drafting;
        ceiling[i] = k_want[i] < max_k ? k_want[i] : max_k;
        plan.k_plan[i] = 0;
        alpha[i] = a;
        next_gain[i] = w * a;
    }
    if (active == 0 || active > caps.max_active_slots || active > budget) {
        plan.status = PlanStatus::ZeroCapacity;
        return plan;
    }

    int spare = budget - active;
    while (spare > 0 && drafting > 0) {
        int best_lane = -1;
        double best_gain = -1.0;
        int best_k = kSwarmMaxDraftK + 1;
        int best_dist = kSwarmMaxSlots + 1;
        const int cursor = state.rr_cursor % kSwarmMaxSlots;
        for (int i = 0; i < kSwarmMaxSlots; ++i) {
            if (!(active_mask >> i & 1u) || k_want[i] < 0 || plan.k_plan[i] >= ceiling[i]) continue;
            const double g = next_gain[i];
            const int cur_k = plan.k_plan[i];
            const int dist = (i - cursor + kSwarmMaxSlots) % kSwarmMaxSlots;
            bool better = false;
            if (best_lane < 0 || g > best_gain + 1e-12) {
                better = true;
            } else if (std::fabs(g - best_gain) <= 1e-12) {
                if (cur_k < best_k || (cur_k == best_k && dist < best_dist)) {
                    better = true;
                }
            }
            if (better) {
                best_lane = i;
                best_gain = g;
                best_k = cur_k;
                best_dist = dist;
            }
        }
        if (best_lane < 0) break;
        ++plan.k_plan[best_lane];
        next_gain[best_lane] *= alpha[best_lane];
        state.rr_cursor = (uint8_t)((best_lane + 1) % kSwarmMaxSlots);
        --spare;
    }

    int row = 0;
    for (int i = 0; i < kSwarmMaxSlots; ++i) {
        if (!(active_mask >> i & 1u)) continue;
        const int n = 1 + (plan.k_plan[i] > 0 ? plan.k_plan[i] : 0);
        plan.row_base[i] = (uint8_t)row;
        plan.row_count[i] = (uint8_t)n;
        row += n;
    }
    plan.active_mask = active_mask;
    plan.drafting_slots = (uint8_t)drafting;
    plan.rows = (uint8_t)row;
    plan.status = PlanStatus::Ok;
    return plan;
}

// k_want[i]: -1 => lane i has no drafter (anchor only); 0..7 => the lane's own draft ceiling before the
// row budget (dflash K, drafter max, remaining tokens, sequence room; 0 when drafting is paused).
// row_budget: the engine's max decode batch. Returns rows == 0 when the active lanes do not fit.
inline RoundPlan plan_swarm_round(const SwarmCaps& caps, int row_budget, uint16_t active_mask,
                                  const std::array<int8_t, kSwarmMaxSlots>& k_want, SwarmRoundState& state,
                                  const SwarmRoundTuning* tuning = nullptr) {
    if (tuning != nullptr && tuning->use_finite_dp) {
        return plan_swarm_round_finite_dp(caps, row_budget, active_mask, k_want, state, *tuning);
    }
    if (tuning != nullptr && tuning->use_conf_rows) {
        return plan_swarm_round_conf_rows(caps, row_budget, active_mask, k_want, state, *tuning);
    }
    RoundPlan plan;
    plan.k_plan.fill(-1);
    plan.round_id = state.round_id++;
    int budget = row_budget < caps.max_verify_rows ? row_budget : caps.max_verify_rows;
    if (budget > kMaxMultiSlotVerifyM) budget = kMaxMultiSlotVerifyM;
    const int max_k = caps.max_draft_k < kSwarmMaxDraftK ? caps.max_draft_k : kSwarmMaxDraftK;

    int active = 0, drafting = 0;
    std::array<int, kSwarmMaxSlots> ceiling{};
    for (int i = 0; i < kSwarmMaxSlots; ++i) {
        if (!(active_mask >> i & 1u)) continue;
        ++active;
        if (k_want[i] < 0) continue;
        ++drafting;
        ceiling[i] = k_want[i] < max_k ? k_want[i] : max_k;
    }
    if (active == 0 || active > caps.max_active_slots || active > budget) {
        plan.status = PlanStatus::ZeroCapacity;
        return plan;  // fail closed: rows = 0
    }

    const int cap = drafting ? (budget - active) / drafting : 0;
    int used = active;
    for (int i = 0; i < kSwarmMaxSlots; ++i) {
        if (!(active_mask >> i & 1u) || k_want[i] < 0) continue;
        plan.k_plan[i] = (int8_t)(ceiling[i] < cap ? ceiling[i] : cap);
        used += plan.k_plan[i];
    }

    if (active > kSwarmLegacyMaxSlots) {
        int spare = budget - used;
        bool progress = true;
        int lane = state.rr_cursor % kSwarmMaxSlots;
        while (spare > 0 && progress) {
            progress = false;
            for (int n = 0; n < kSwarmMaxSlots && spare > 0; ++n, lane = (lane + 1) % kSwarmMaxSlots) {
                if (!(active_mask >> lane & 1u) || k_want[lane] < 0 || plan.k_plan[lane] >= ceiling[lane]) continue;
                ++plan.k_plan[lane];
                --spare;
                progress = true;
                state.rr_cursor = (uint8_t)((lane + 1) % kSwarmMaxSlots);
            }
        }
    }

    int row = 0;
    for (int i = 0; i < kSwarmMaxSlots; ++i) {
        if (!(active_mask >> i & 1u)) continue;
        const int n = 1 + (plan.k_plan[i] > 0 ? plan.k_plan[i] : 0);
        plan.row_base[i] = (uint8_t)row;
        plan.row_count[i] = (uint8_t)n;
        row += n;
    }
    plan.active_mask = active_mask;
    plan.drafting_slots = (uint8_t)drafting;
    plan.rows = (uint8_t)row;
    plan.status = PlanStatus::Ok;
    return plan;
}

}  // namespace xe2
