// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only exactness, latency, starvation, backoff, and calibrated-throughput
// verification for swarm_row_allocator.hpp.  No xe-serve production headers,
// no GPU, no dynamic test dependencies.

#include "swarm_row_allocator.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace xe2;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(const std::string& name, bool ok) {
    if (ok) {
        ++g_passed;
    } else {
        ++g_failed;
        std::printf("[FAIL] %s\n", name.c_str());
    }
}

double percentile(std::vector<double>& xs, double q) {
    if (xs.empty()) return 0.0;
    std::sort(xs.begin(), xs.end());
    const size_t idx = (size_t)std::ceil((q / 100.0) * (double)xs.size()) - 1;
    return xs[std::min(idx, xs.size() - 1)];
}

struct OptimalityResult {
    int instances = 0;
    int exact = 0;
    int suboptimal = 0;
    long double max_relative_error = 0.0;
    uint32_t max_relaxations = 0;
};

struct LatencyRow {
    int slots = 0;
    double p50_us = 0.0;
    double p99_us = 0.0;
    double mean_us = 0.0;
    uint32_t relaxations = 0;
};

struct StarvationResult {
    std::string name;
    int slots = 0;
    int foreground = 0;
    int rounds = 0;
    uint64_t min_anchor_opportunities = 0;
    bool pass = false;
};

struct BackoffResult {
    int initial_k = 0;
    int backoff_k = 0;
    int released_k = 0;
    double ema_after_zero = 0.0;
    bool pass = false;
};

struct CalibratedResult {
    double uniform_aggregate = 0.0;
    double uniform_foreground = 0.0;
    double adaptive_aggregate = 0.0;
    double adaptive_foreground = 0.0;
    double aggregate_gain_pct = 0.0;
    double foreground_gain_pct = 0.0;
    int adaptive_rows = 0;
    double adaptive_round_ms = 0.0;
    double uniform_round_ms = 0.0;
    std::string allocation;
    bool pass = false;
};

struct AllResults {
    bool structural_pass = false;
    OptimalityResult optimality;
    std::vector<LatencyRow> latency;
    std::vector<StarvationResult> starvation;
    BackoffResult backoff;
    CalibratedResult calibrated;
    bool all_pass = false;
};

uint32_t contiguous_mask(int c) {
    return c == 32 ? 0xffffffffu : ((1u << c) - 1u);
}

bool depth_allowed(const std::vector<int>& depths, int k) {
    return std::find(depths.begin(), depths.end(), k) != depths.end();
}

bool structural_plan_ok(const AllocationPlan& p, uint32_t mask, int budget, SpecDepthProfile profile) {
    if (!p.valid || p.rows == 0 || p.rows > budget || p.rows > kAllocatorMaxRows || p.active_mask != mask) return false;
    const std::vector<int> depths(allowed_depths(profile).begin(), allowed_depths(profile).end());
    int row = 0;
    int active = 0;
    for (int slot = 0; slot < kAllocatorMaxSlots; ++slot) {
        const bool on = (mask & (1u << slot)) != 0;
        if (!on) {
            if (p.row_count[(size_t)slot] != 0 || p.row_base[(size_t)slot] != 0 || p.k_plan[(size_t)slot] != -1) return false;
            continue;
        }
        ++active;
        if (p.row_base[(size_t)slot] != row) return false;
        if (p.row_count[(size_t)slot] < 1) return false;
        const int inferred_k = (int)p.row_count[(size_t)slot] - 1;
        if (p.k_plan[(size_t)slot] >= 0) {
            if ((int)p.k_plan[(size_t)slot] != inferred_k || !depth_allowed(depths, inferred_k)) return false;
        } else if (inferred_k != 0) {
            return false;
        }
        row += p.row_count[(size_t)slot];
    }
    return active == p.active_slots && row == p.rows && p.dp_relaxations <= 32768;
}

bool test_structural() {
    bool ok = true;
    const uint32_t masks[] = {0x1u, 0x3u, 0xfu, 0xffffu, 0xffffffffu, 0x80000001u, 0x55555555u, 0xaaaaaaaau, 0x0f0f0f0fu};
    for (SpecDepthProfile profile : {SpecDepthProfile::Qwen4Block, SpecDepthProfile::DenseFlatVerify}) {
        AllocatorConfig cfg;
        cfg.depth_profile = profile;
        for (uint32_t mask : masks) {
            const int c = (int)std::popcount(mask);
            for (int budget : {1, 4, 8, 16, 24, 32}) {
                std::array<SlotOffer, kAllocatorMaxSlots> offers{};
                for (int slot = 0; slot < kAllocatorMaxSlots; ++slot) {
                    offers[(size_t)slot].drafting = (slot % 5) != 2;
                    offers[(size_t)slot].priority_weight = priority_weight(slot % 4 == 0 ? PriorityClass::Interactive : PriorityClass::Normal);
                    offers[(size_t)slot].acceptance = 0.35 + 0.01 * (double)(slot % 57);
                    offers[(size_t)slot].max_k = profile == SpecDepthProfile::DenseFlatVerify ? kDenseFlatMaxDraftK : kQwen4MaxDraftK;
                }
                const AllocationPlan p = allocate_swarm_rows(cfg, mask, offers, budget);
                if (c > budget) {
                    ok &= !p.valid && p.rows == 0;
                } else {
                    ok &= structural_plan_ok(p, mask, budget, profile);
                }
            }
        }
    }

    // Sparse non-drafting lanes keep their anchor row and production-shaped k_plan=-1.
    AllocatorConfig cfg;
    std::array<SlotOffer, kAllocatorMaxSlots> offers{};
    offers[1].drafting = false;
    offers[3].drafting = true;
    offers[3].max_k = 0;
    const AllocationPlan mixed = allocate_swarm_rows(cfg, 0xau, offers, 32);
    ok &= mixed.valid && mixed.row_count[1] == 1 && mixed.k_plan[1] == -1 &&
          mixed.row_count[3] == 1 && mixed.k_plan[3] == 0;
    check("structural invariants: contiguous blocks, anchors, sparse masks, dense profile, <=32,768 relaxations", ok);
    return ok;
}

long double brute_force_objective(const std::vector<SlotOffer>& lanes, const AllocatorConfig& cfg, int budget) {
    const std::vector<int> depths(allowed_depths(cfg.depth_profile).begin(), allowed_depths(cfg.depth_profile).end());
    const int c = (int)lanes.size();
    const int spare_cap = budget - c;
    long double best = -1.0L;
    int best_rows = 1 << 30;
    std::function<void(int, int, long double)> rec = [&](int lane, int used, long double benefit) {
        if (lane == c) {
            const int rows = c + used;
            const long double objective = benefit / (long double)cfg.step_cost_ms[(size_t)rows];
            if (objective > best + 1e-18L || (std::abs(objective - best) <= 1e-18L && rows < best_rows)) {
                best = objective;
                best_rows = rows;
            }
            return;
        }
        for (int k : depths) {
            if (!lanes[(size_t)lane].drafting && k != 0) continue;
            if (k > lanes[(size_t)lane].max_k || used + k > spare_cap) continue;
            const long double gain = (long double)lanes[(size_t)lane].priority_weight *
                (long double)expected_accepted_tokens(lanes[(size_t)lane].acceptance, k);
            rec(lane + 1, used + k, benefit + gain);
        }
    };
    rec(0, 0, 0.0L);
    return best;
}

OptimalityResult test_exact_optimality() {
    OptimalityResult r;
    std::mt19937_64 rng(0xC0FFEE1234ull);
    std::uniform_real_distribution<double> alpha_dist(0.04, 0.96);
    std::uniform_int_distribution<int> weight_pick(0, 3);
    std::uniform_int_distribution<int> maxk_dist(0, 7);
    std::uniform_int_distribution<int> c_dist(1, 8);
    std::uniform_int_distribution<int> drafting_dist(0, 9);
    constexpr double weights[] = {2.0, 1.5, 1.0, 0.5};

    for (int instance = 0; instance < 500; ++instance) {
        ++r.instances;
        const int c = c_dist(rng);
        const uint32_t mask = contiguous_mask(c);
        std::array<SlotOffer, kAllocatorMaxSlots> offers{};
        std::vector<SlotOffer> lanes;
        for (int i = 0; i < c; ++i) {
            SlotOffer offer;
            offer.drafting = drafting_dist(rng) != 0;
            offer.priority_weight = weights[weight_pick(rng)];
            offer.acceptance = alpha_dist(rng);
            offer.max_k = maxk_dist(rng);
            if (!offer.drafting) offer.max_k = 0;
            offers[(size_t)i] = offer;
            lanes.push_back(offer);
        }
        AllocatorConfig cfg;
        const AllocationPlan p = allocate_swarm_rows(cfg, mask, offers, 32);
        const long double brute = brute_force_objective(lanes, cfg, 32);
        const long double got = (long double)p.objective_value;
        const long double scale = std::max((long double)1.0, std::abs(brute));
        const long double rel = std::abs(got - brute) / scale;
        r.max_relative_error = std::max(r.max_relative_error, rel);
        r.max_relaxations = std::max(r.max_relaxations, p.dp_relaxations);
        const bool exact = p.valid && rel <= 5e-11L && structural_plan_ok(p, mask, 32, cfg.depth_profile);
        if (exact) ++r.exact;
        else {
            ++r.suboptimal;
            std::printf("[FAIL] optimality instance %d C=%d got %.15Lf brute %.15Lf rel %.3Le\n",
                        instance, c, got, brute, rel);
        }
    }
    check("exact optimality: 500/500 random C=1..8 instances match brute force, 0 suboptimal",
          r.instances == 500 && r.exact == 500 && r.suboptimal == 0);
    check("finite-DP operation bound: max relaxations <= 32,768", r.max_relaxations <= 32768);
    return r;
}

std::array<SlotOffer, kAllocatorMaxSlots> latency_offers(int c) {
    std::array<SlotOffer, kAllocatorMaxSlots> offers{};
    for (int i = 0; i < c; ++i) {
        offers[(size_t)i].drafting = true;
        offers[(size_t)i].priority_weight = i % 8 == 0 ? 2.0 : (i % 3 == 0 ? 1.5 : (i % 3 == 1 ? 1.0 : 0.5));
        offers[(size_t)i].acceptance = 0.48 + 0.31 * (double)((i * 37 + 11) % 17) / 16.0;
        offers[(size_t)i].max_k = kQwen4MaxDraftK;
    }
    return offers;
}

volatile uint64_t g_latency_sink = 0;

LatencyRow measure_latency(int c) {
    AllocatorConfig cfg;
    const uint32_t mask = contiguous_mask(c);
    auto offers = latency_offers(c);
    for (int warm = 0; warm < 1000; ++warm) {
        const AllocationPlan p = allocate_swarm_rows(cfg, mask, offers, 32);
        g_latency_sink += p.rows;
    }

    // Shared benchmark hosts can have unrelated browser/GPU workloads.  Report the
    // median batch percentile from five independent batches rather than letting
    // a whole-program scheduler hiccup define either the optimistic or
    // pessimistic result.  Total iteration count remains 3000 per C.
    constexpr int batches = 5;
    constexpr int iterations_per_batch = 600;
    std::array<double, batches> p50s{};
    std::array<double, batches> p99s{};
    std::array<double, batches> means{};
    uint32_t relax = 0;
    for (int batch = 0; batch < batches; ++batch) {
        std::vector<double> us;
        us.reserve(iterations_per_batch);
        double sum = 0.0;
        for (int it = 0; it < iterations_per_batch; ++it) {
            offers[0].acceptance = 0.61 + (double)((batch + it) & 1) * 1e-9;
            const auto t0 = std::chrono::steady_clock::now();
            const AllocationPlan p = allocate_swarm_rows(cfg, mask, offers, 32);
            const auto t1 = std::chrono::steady_clock::now();
            g_latency_sink += p.rows + (uint64_t)p.k_plan[0];
            relax = std::max(relax, p.dp_relaxations);
            const double elapsed = std::chrono::duration<double, std::micro>(t1 - t0).count();
            us.push_back(elapsed);
            sum += elapsed;
        }
        p50s[(size_t)batch] = percentile(us, 50.0);
        p99s[(size_t)batch] = percentile(us, 99.0);
        means[(size_t)batch] = sum / (double)iterations_per_batch;
    }
    const auto median_of = [](std::array<double, batches> xs) {
        std::sort(xs.begin(), xs.end());
        return xs[xs.size() / 2];
    };
    LatencyRow row;
    row.slots = c;
    row.p50_us = median_of(p50s);
    row.p99_us = median_of(p99s);
    row.mean_us = median_of(means);
    row.relaxations = relax;
    return row;
}

std::vector<LatencyRow> test_latency() {
    std::vector<LatencyRow> rows;
    for (int c : {4, 8, 16, 32}) {
        rows.push_back(measure_latency(c));
    }
    return rows;
}

int binomial_accepted(std::mt19937_64& rng, int k, double alpha) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    int accepted = 0;
    for (int i = 0; i < k; ++i) accepted += u(rng) < alpha ? 1 : 0;
    return accepted;
}

StarvationResult run_starvation(const std::string& name, int c, int fg, int rounds) {
    SwarmRowAllocator allocator;
    for (int i = 0; i < c; ++i) {
        const bool foreground = i < fg;
        allocator.configure_slot(i, true, foreground ? priority_weight(PriorityClass::Interactive)
                                                     : priority_weight(PriorityClass::Background),
                                 kQwen4MaxDraftK, foreground ? 0.79 : 0.59);
        allocator.set_active(i, true);
    }
    std::mt19937_64 rng(0xB70B70u + (uint64_t)c * 977u);
    std::array<uint64_t, kAllocatorMaxSlots> opportunities{};
    bool shape_ok = true;
    for (int round = 0; round < rounds; ++round) {
        const AllocationPlan p = allocator.plan(32);
        shape_ok &= p.valid;
        for (int i = 0; i < c; ++i) {
            shape_ok &= p.row_count[(size_t)i] >= 1;
            if (p.row_count[(size_t)i] >= 1) ++opportunities[(size_t)i];
            const int k = std::max(0, (int)p.k_plan[(size_t)i]);
            const double true_alpha = i < fg ? 0.76 : 0.56;
            allocator.record_acceptance(i, k, binomial_accepted(rng, k, true_alpha));
        }
    }
    uint64_t min_opportunities = rounds;
    for (int i = 0; i < c; ++i) min_opportunities = std::min(min_opportunities, opportunities[(size_t)i]);
    StarvationResult r;
    r.name = name;
    r.slots = c;
    r.foreground = fg;
    r.rounds = rounds;
    r.min_anchor_opportunities = min_opportunities;
    r.pass = shape_ok && min_opportunities == (uint64_t)rounds;
    return r;
}

std::vector<StarvationResult> test_starvation() {
    std::vector<StarvationResult> rows;
    rows.push_back(run_starvation("2 FG + 14 BG", 16, 2, 10000));
    rows.push_back(run_starvation("4 FG + 28 BG", 32, 4, 10000));
    const bool ok = rows[0].pass && rows[1].pass;
    check("zero starvation: 10,000 rounds each for 2FG+14BG and 4FG+28BG", ok);
    return rows;
}

BackoffResult test_backoff_and_ema() {
    SwarmRowAllocator allocator;
    allocator.configure_slot(0, true, priority_weight(PriorityClass::Interactive), kQwen4MaxDraftK, 0.95);
    allocator.set_active(0, true);
    BackoffResult r;
    const AllocationPlan first = allocator.plan(32);
    r.initial_k = first.k_plan[0];
    allocator.record_acceptance(0, r.initial_k, 0);
    r.ema_after_zero = allocator.slot_state(0).acceptance_ema;
    const AllocationPlan capped = allocator.plan(32);
    r.backoff_k = capped.k_plan[0];
    allocator.record_acceptance(0, std::max(0, (int)r.backoff_k), std::max(0, (int)r.backoff_k));
    allocator.set_acceptance_ema(0, 0.99);
    const AllocationPlan released = allocator.plan(32);
    r.released_k = released.k_plan[0];
    const double expected_ema = 0.7 * 0.95;
    r.pass = first.valid && capped.valid && released.valid && r.initial_k > 2 && r.backoff_k <= 2 &&
             allocator.slot_state(0).backoff_rounds == 0 && std::abs(r.ema_after_zero - expected_ema) < 1e-12;
    check("fast EMA beta=0.7 and exactly one active-round K<=2 zero-acceptance backoff", r.pass);
    return r;
}

struct TraceLane {
    bool foreground = false;
    double acceptance = 0.0;
    int private_tokens = 0;
    int cluster = 0;
};

std::vector<TraceLane> make_wave4_trace(int c) {
    std::vector<TraceLane> lanes;
    for (int i = 0; i < c; ++i) {
        const bool fg = i % 4 == 0;
        const double jitter = (double)((i * 37 + 11) % 17) / 16.0;
        const double p = fg ? 0.74 + 0.06 * jitter : 0.54 + 0.10 * jitter;
        TraceLane lane;
        lane.foreground = fg;
        lane.acceptance = std::min(0.86, p);
        lane.private_tokens = 1024 + (int)((8192 - 1024) * (((double)((i * 53 + 7) % 31)) / 30.0));
        lane.cluster = (fg || i % 5 != 3) ? 0 : (1 + (i % 2));
        lanes.push_back(lane);
    }
    return lanes;
}

double wave4_expert_union(const std::vector<int>& rows_per_lane, const std::vector<TraceLane>& lanes) {
    constexpr double intra = 0.58;
    constexpr double same = 0.32;
    constexpr double diff = 0.04;
    double u = 0.0;
    int prev_lane = -1;
    for (int lane = 0; lane < (int)rows_per_lane.size(); ++lane) {
        for (int row = 0; row < rows_per_lane[(size_t)lane]; ++row) {
            double reuse = 0.0;
            if (row > 0) reuse = intra;
            else if (prev_lane >= 0) reuse = lanes[(size_t)lane].cluster == lanes[(size_t)prev_lane].cluster ? same : diff;
            u += 8.0 * (1.0 - reuse) * (1.0 - u / 256.0);
            prev_lane = lane;
        }
    }
    return u;
}

struct SwarmModelResult {
    double aggregate = 0.0;
    double foreground = 0.0;
    double round_ms = 0.0;
    double rows = 0.0;
    double expert_union = 0.0;
};

SwarmModelResult simulate_wave4_round(const std::vector<TraceLane>& lanes, const std::vector<int>& ks) {
    constexpr double alpha_fixed = 7.014469172762991;
    constexpr double beta_expert = 0.025187607154331583;
    constexpr double rho_row = 0.5940299700023556;
    constexpr double draft_lane_ms = 1.522191163887461;
    constexpr double draft_row_ms = 1.0147941092583073;
    constexpr double bandwidth_gbs = 590.0;
    constexpr double bpt = 10880.0;
    constexpr int shared_tokens = 131072;

    std::vector<int> rows_per_lane;
    double tokens = 0.0;
    double fg_tokens = 0.0;
    int rows = 0;
    int draft_rows = 0;
    int drafting_lanes = 0;
    double private_sum = 0.0;
    for (int i = 0; i < (int)lanes.size(); ++i) {
        const int k = ks[(size_t)i];
        rows_per_lane.push_back(1 + k);
        rows += 1 + k;
        draft_rows += k;
        drafting_lanes += k > 0 ? 1 : 0;
        private_sum += (double)lanes[(size_t)i].private_tokens;
        const double tok = expected_accepted_tokens(lanes[(size_t)i].acceptance, k);
        tokens += tok;
        if (lanes[(size_t)i].foreground) fg_tokens += tok;
    }
    const double u = wave4_expert_union(rows_per_lane, lanes);
    const double target_ms = alpha_fixed + beta_expert * u + rho_row * (double)rows;
    const double draft_ms = draft_lane_ms * (double)drafting_lanes + draft_row_ms * (double)draft_rows;
    const double shared_bytes = (double)shared_tokens * bpt;
    const double split_bytes = shared_bytes + private_sum * bpt;
    const double baseline = (double)lanes.size() * 4096.0 * bpt;
    const double attention_ms = std::max(0.0, split_bytes - baseline) / (bandwidth_gbs * 1e9) * 1e3;
    const double round_ms = target_ms + draft_ms + attention_ms;
    SwarmModelResult r;
    r.aggregate = tokens * 1000.0 / round_ms;
    r.foreground = fg_tokens * 1000.0 / round_ms;
    r.round_ms = round_ms;
    r.rows = (double)rows;
    r.expert_union = u;
    return r;
}

CalibratedResult test_calibrated_b70() {
    CalibratedResult r;
    const std::vector<TraceLane> trace = make_wave4_trace(16);
    std::array<SlotOffer, kAllocatorMaxSlots> offers{};
    for (int i = 0; i < 16; ++i) {
        offers[(size_t)i].drafting = true;
        offers[(size_t)i].priority_weight = trace[(size_t)i].foreground ? priority_weight(PriorityClass::Interactive)
                                                                        : priority_weight(PriorityClass::Background);
        offers[(size_t)i].acceptance = trace[(size_t)i].acceptance;
        offers[(size_t)i].max_k = kQwen4MaxDraftK;
    }
    AllocatorConfig cfg;
    const AllocationPlan adaptive = allocate_swarm_rows(cfg, contiguous_mask(16), offers, 32);
    std::vector<int> uniform(16, 1);
    std::vector<int> adaptive_ks;
    std::ostringstream alloc;
    for (int i = 0; i < 16; ++i) {
        adaptive_ks.push_back(std::max(0, (int)adaptive.k_plan[(size_t)i]));
        if (i) alloc << ',';
        alloc << adaptive_ks.back();
    }
    const SwarmModelResult uniform_model = simulate_wave4_round(trace, uniform);
    const SwarmModelResult adaptive_model = simulate_wave4_round(trace, adaptive_ks);
    r.uniform_aggregate = uniform_model.aggregate;
    r.uniform_foreground = uniform_model.foreground;
    r.adaptive_aggregate = adaptive_model.aggregate;
    r.adaptive_foreground = adaptive_model.foreground;
    r.aggregate_gain_pct = (r.adaptive_aggregate / r.uniform_aggregate - 1.0) * 100.0;
    r.foreground_gain_pct = (r.adaptive_foreground / r.uniform_foreground - 1.0) * 100.0;
    r.adaptive_rows = adaptive.rows;
    r.adaptive_round_ms = adaptive_model.round_ms;
    r.uniform_round_ms = uniform_model.round_ms;
    r.allocation = alloc.str();

    const std::string expected_alloc = "4,0,0,0,4,0,0,0,2,0,0,0,4,0,0,0";
    const bool values_ok =
        std::abs(r.uniform_aggregate - 362.85767614349) < 2e-6 &&
        std::abs(r.uniform_foreground - 98.14320614659802) < 2e-6 &&
        std::abs(r.adaptive_aggregate - 474.0793075640991) < 2e-6 &&
        std::abs(r.adaptive_foreground - 236.5622839063185) < 2e-6;
    r.pass = adaptive.valid && r.allocation == expected_alloc && adaptive.rows == 30 && values_ok &&
             r.aggregate_gain_pct > 30.0 && r.aggregate_gain_pct < 31.0 &&
             r.foreground_gain_pct > 141.0 && r.foreground_gain_pct < 142.0;
    check("calibrated 1x B70 reproduction: +30% aggregate and +141% foreground vs uniform DFlash", r.pass);
    return r;
}

std::string json_escape(const std::string& s) {
    std::string out;
    for (char ch : s) {
        if (ch == '"' || ch == '\\') out += '\\';
        out += ch;
    }
    return out;
}


bool test_redteam_hardening() {
    bool ok = true;
    AllocatorConfig cfg;
    cfg.objective = AllocatorObjective::WeightedThroughput;
    std::array<SlotOffer, kAllocatorMaxSlots> offers{};
    offers[0].drafting = true;
    offers[0].priority_weight = 1.0;
    offers[0].acceptance = 0.8;
    offers[0].max_k = 7;
    const uint32_t mask = 1u;

    auto valid_baseline = allocate_swarm_rows(cfg, mask, offers, 8);
    ok &= valid_baseline.valid && valid_baseline.rows > 0;

    for (double bad_lambda : {-1.0, std::numeric_limits<double>::quiet_NaN(),
                              std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()}) {
        AllocatorConfig bad = cfg;
        bad.lagrangian_lambda = bad_lambda;
        const auto p = allocate_swarm_rows(bad, mask, offers, 8);
        ok &= !p.valid && p.rows == 0;
    }

    // B4: a decreasing step-cost table is impossible telemetry and must fail
    // closed in both objectives, not become a row-count reward.
    for (AllocatorObjective objective : {AllocatorObjective::WeightedThroughput, AllocatorObjective::LagrangianPenalty}) {
        AllocatorConfig bad = cfg;
        bad.objective = objective;
        bad.step_cost_ms[1] = 10.0;
        bad.step_cost_ms[2] = 1.0;
        const auto p = allocate_swarm_rows(bad, mask, offers, 8);
        ok &= !p.valid && p.rows == 0;
    }
    {
        AllocatorConfig flat = cfg;
        flat.step_cost_ms[2] = flat.step_cost_ms[1];
        const auto p = allocate_swarm_rows(flat, mask, offers, 8);
        ok &= p.valid;  // a flat marginal-cost plateau is monotone non-decreasing
    }

    // B5: corrupt acceptance telemetry is rejected, never clamped.
    for (double bad_alpha : {-0.5, 1.01, std::numeric_limits<double>::quiet_NaN(),
                             std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()}) {
        auto bad_offers = offers;
        bad_offers[0].acceptance = bad_alpha;
        const auto p = allocate_swarm_rows(cfg, mask, bad_offers, 8);
        ok &= !p.valid && p.rows == 0;
    }

    // B2: large finite weights must not overflow the DP.  Uniform scaling is
    // mathematically irrelevant for the throughput objective, so 1 and 1e9
    // choose the same depths and every exported scalar stays finite.
    auto zero_offers = offers;
    zero_offers[0].priority_weight = 0.0;
    const auto zero_weight = allocate_swarm_rows(cfg, mask, zero_offers, 8);
    ok &= zero_weight.valid && std::isfinite(zero_weight.weighted_expected_tokens) &&
          std::isfinite(zero_weight.objective_value);

    auto scaled_offers = offers;
    scaled_offers[0].priority_weight = 1e9;
    const auto scaled = allocate_swarm_rows(cfg, mask, scaled_offers, 8);
    ok &= scaled.valid && std::isfinite(scaled.weighted_expected_tokens) && std::isfinite(scaled.objective_value);
    ok &= scaled.k_plan[0] == valid_baseline.k_plan[0] && scaled.rows == valid_baseline.rows;
    AllocatorConfig lagrangian_cfg = cfg;
    lagrangian_cfg.objective = AllocatorObjective::LagrangianPenalty;
    const auto scaled_lagrangian = allocate_swarm_rows(lagrangian_cfg, mask, scaled_offers, 8);
    ok &= scaled_lagrangian.valid && std::isfinite(scaled_lagrangian.weighted_expected_tokens) &&
          std::isfinite(scaled_lagrangian.objective_value);

    // At the outermost finite-double edge the only requirements are memory
    // safety and the finite-output contract: either a valid finite plan or a
    // fail-closed empty plan, never inf/NaN disguised as valid.
    auto huge_offers = offers;
    huge_offers[0].priority_weight = std::numeric_limits<double>::max();
    const auto huge = allocate_swarm_rows(cfg, mask, huge_offers, 8);
    ok &= !huge.valid || (std::isfinite(huge.weighted_expected_tokens) && std::isfinite(huge.objective_value));

    AllocatorConfig bad_tie = cfg;
    bad_tie.tie_tolerance = std::numeric_limits<double>::quiet_NaN();
    ok &= !allocate_swarm_rows(bad_tie, mask, offers, 8).valid;

    return ok;
}

void write_json(const AllResults& r, const std::string& path) {
    std::ofstream f(path);
    f << std::fixed << std::setprecision(6);
    f << "{\n";
    f << "  \"schema\": \"xe-serve/wave6-pr12-swarm-row-allocator-v1\",\n";
    f << "  \"cpu_only\": true,\n";
    f << "  \"structural_pass\": " << (r.structural_pass ? "true" : "false") << ",\n";
    f << "  \"optimality\": {\"instances\": " << r.optimality.instances
      << ", \"exact\": " << r.optimality.exact << ", \"suboptimal\": " << r.optimality.suboptimal
      << ", \"max_relative_error\": " << (double)r.optimality.max_relative_error
      << ", \"max_relaxations\": " << r.optimality.max_relaxations << "},\n";
    f << "  \"latency_us\": [";
    for (size_t i = 0; i < r.latency.size(); ++i) {
        if (i) f << ", ";
        f << "{\"slots\": " << r.latency[i].slots << ", \"p50\": " << r.latency[i].p50_us
          << ", \"p99\": " << r.latency[i].p99_us << ", \"mean\": " << r.latency[i].mean_us
          << ", \"relaxations\": " << r.latency[i].relaxations << "}";
    }
    f << "],\n";
    f << "  \"starvation\": [";
    for (size_t i = 0; i < r.starvation.size(); ++i) {
        if (i) f << ", ";
        f << "{\"scenario\": \"" << json_escape(r.starvation[i].name) << "\", \"slots\": " << r.starvation[i].slots
          << ", \"foreground\": " << r.starvation[i].foreground << ", \"rounds\": " << r.starvation[i].rounds
          << ", \"min_anchor_opportunities\": " << r.starvation[i].min_anchor_opportunities
          << ", \"pass\": " << (r.starvation[i].pass ? "true" : "false") << "}";
    }
    f << "],\n";
    f << "  \"backoff\": {\"initial_k\": " << r.backoff.initial_k << ", \"backoff_k\": " << r.backoff.backoff_k
      << ", \"released_k\": " << r.backoff.released_k << ", \"ema_after_zero\": " << r.backoff.ema_after_zero
      << ", \"pass\": " << (r.backoff.pass ? "true" : "false") << "},\n";
    f << "  \"calibrated_b70\": {\"uniform_aggregate_toks\": " << r.calibrated.uniform_aggregate
      << ", \"uniform_foreground_toks\": " << r.calibrated.uniform_foreground
      << ", \"adaptive_aggregate_toks\": " << r.calibrated.adaptive_aggregate
      << ", \"adaptive_foreground_toks\": " << r.calibrated.adaptive_foreground
      << ", \"aggregate_gain_pct\": " << r.calibrated.aggregate_gain_pct
      << ", \"foreground_gain_pct\": " << r.calibrated.foreground_gain_pct
      << ", \"adaptive_rows\": " << r.calibrated.adaptive_rows
      << ", \"uniform_round_ms\": " << r.calibrated.uniform_round_ms
      << ", \"adaptive_round_ms\": " << r.calibrated.adaptive_round_ms
      << ", \"allocation\": \"" << json_escape(r.calibrated.allocation) << "\""
      << ", \"pass\": " << (r.calibrated.pass ? "true" : "false") << "},\n";
    f << "  \"all_pass\": " << (r.all_pass ? "true" : "false") << "\n";
    f << "}\n";
}

void write_markdown(const AllResults& r, const std::string& path) {
    std::ofstream f(path);
    f << std::fixed << std::setprecision(3);
    f << "# Wave 6 PR 1.2 — Swarm Row Allocator Results\n\n";
    f << "Generated by `test_swarm_row_allocator` on CPU. Re-run `./build_and_test.sh` to reproduce.\n\n";
    f << "## Exact optimality and control-plane latency\n\n";
    f << "| check | result |\n|---|---:|\n";
    f << "| brute-force exact instances | " << r.optimality.exact << " / " << r.optimality.instances << " |\n";
    f << "| suboptimal instances | " << r.optimality.suboptimal << " |\n";
    f << "| max relative objective error | " << (double)r.optimality.max_relative_error << " |\n";
    f << "| max DP relaxations | " << r.optimality.max_relaxations << " / 32768 |\n\n";
    f << "| active slots C | p50 us | p99 us | mean us | DP relaxations |\n|---:|---:|---:|---:|---:|\n";
    for (const LatencyRow& x : r.latency) {
        f << "| " << x.slots << " | " << x.p50_us << " | " << x.p99_us << " | " << x.mean_us << " | " << x.relaxations << " |\n";
    }
    f << "\n## Fairness and adaptation\n\n";
    f << "| scenario | rounds | minimum anchor opportunities per slot | pass |\n|---|---:|---:|---|\n";
    for (const StarvationResult& x : r.starvation) {
        f << "| " << x.name << " | " << x.rounds << " | " << x.min_anchor_opportunities << " | " << (x.pass ? "yes" : "no") << " |\n";
    }
    f << "\nZero-acceptance backoff: initial K=" << r.backoff.initial_k << ", next-round K=" << r.backoff.backoff_k
      << ", released K=" << r.backoff.released_k << ".\n\n";
    f << "## Calibrated 1x B70 C=16 model reproduction\n\n";
    f << "| policy | aggregate tok/s | foreground tok/s | rows | round ms |\n|---|---:|---:|---:|---:|\n";
    f << "| uniform DFlash | " << r.calibrated.uniform_aggregate << " | " << r.calibrated.uniform_foreground
      << " | 32 | " << r.calibrated.uniform_round_ms << " |\n";
    f << "| finite-DP allocator | " << r.calibrated.adaptive_aggregate << " | " << r.calibrated.adaptive_foreground
      << " | " << r.calibrated.adaptive_rows << " | " << r.calibrated.adaptive_round_ms << " |\n\n";
    f << "Gains: aggregate **+" << r.calibrated.aggregate_gain_pct << "%**, foreground **+"
      << r.calibrated.foreground_gain_pct << "%**. Allocation `[" << r.calibrated.allocation << "]`.\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string json_path = "results/swarm_row_allocator_results.json";
    std::string markdown_path = "results/BENCHMARKS.md";
    bool write_artifacts = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--json" && i + 1 < argc) { json_path = argv[++i]; write_artifacts = true; }
        else if (arg == "--markdown" && i + 1 < argc) { markdown_path = argv[++i]; write_artifacts = true; }
    }

    AllResults results;
    results.structural_pass = test_structural();
    results.optimality = test_exact_optimality();
    results.latency = test_latency();
    results.starvation = test_starvation();
    results.backoff = test_backoff_and_ema();
    results.calibrated = test_calibrated_b70();
    check("red-team hardening: lambda/V(M)/acceptance reject and normalized weights stay finite", test_redteam_hardening());
    results.all_pass = g_failed == 0;
    if (write_artifacts) {
        write_json(results, json_path);
        write_markdown(results, markdown_path);
    }

    std::printf("swarm_row_allocator: %d passed, %d failed\n", g_passed, g_failed);
    std::printf("optimality: %d/%d exact, max_rel_err %.3Le, max_relaxations %u\n",
                results.optimality.exact, results.optimality.instances,
                results.optimality.max_relative_error, results.optimality.max_relaxations);
    for (const LatencyRow& row : results.latency) {
        std::printf("latency C=%d: p50 %.3f us p99 %.3f us mean %.3f us\n",
                    row.slots, row.p50_us, row.p99_us, row.mean_us);
    }
    std::printf("calibrated B70: uniform %.6f/%.6f adaptive %.6f/%.6f tok/s, gains +%.3f%% aggregate +%.3f%% foreground\n",
                results.calibrated.uniform_aggregate, results.calibrated.uniform_foreground,
                results.calibrated.adaptive_aggregate, results.calibrated.adaptive_foreground,
                results.calibrated.aggregate_gain_pct, results.calibrated.foreground_gain_pct);
    return g_failed ? 1 : 0;
}
