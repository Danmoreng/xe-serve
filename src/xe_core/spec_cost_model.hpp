// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// xe-core v2: Shared Xe2 Step-Scheduler Speculation & Chunked-Prefill Cost Model.
//
// Engine-agnostic, zero-allocation online cost model unifying:
//   1. EWMA tracking of serial decode latency t_decode(C), speculative verify latency t_verify(C, K),
//      prefill chunk latency t_prefill(N), and unbiased geometric per-token acceptance rate alpha.
//   2. Closed-form continuous K*(C) optimality solver + exact global discrete maximizer of
//        R(C, K) = (1 + E[accepted(K)]) / t_verify(C, K)
//      across concurrency C = 1..32, modeling both dense Xe2 XMX row-knee saturation and MoE
//      expert-union growth U(C * (1 + K), rho), with anti-thrashing hysteresis.
//   3. Target inter-token latency (ITL) budgeted prefill chunk sizing aligned to Xe2 XMX tiles.
//
// Zero virtual dispatch, zero heap allocations, zero <string>/<iostream>/<mutex>/<unordered_map>/<functional>.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace xe2::core {

struct SpecCostConfig {
    static constexpr int kMaxConcurrency = 32;
    static constexpr int kMaxDraftK = 16;

    // Architecture regime: dense XMX vs routed MoE.
    bool is_moe = false;
    int num_experts = 256;
    int moe_top_k = 8;

    // Xe2 XMX compute-bound knee in total batch rows M_total = C * (1 + K).
    // Below M_total <= xmx_row_knee, dense weight-dequant/DRAM bandwidth dominates;
    // above the knee, per-row XMX compute and activation traffic grow linearly.
    int xmx_row_knee = 16;

    // Latency priors (milliseconds), refined online via EWMA observations.
    double base_decode_ms = 8.0;       // fixed step floor (weights + launch overhead)
    double per_slot_decode_ms = 0.25;  // marginal per-slot KV/attention cost at K = 0
    double per_row_compute_ms = 0.45;  // marginal compute/activation ms per row past xmx_row_knee
    double per_row_kv_ms = 0.08;       // marginal KV/attention ms per extra verify row
    double moe_ref_ms = 12.0;          // MoE expert weight-read ms at M = 16 under random routing
    double draft_fixed_ms = 0.0;       // drafter overhead per round (0.0 for zero-sidecar SAM)
    double draft_per_slot_ms = 0.0;    // marginal drafter overhead per active slot

    // Prefill chunk latency priors (milliseconds).
    double prefill_fixed_ms = 2.0;
    double prefill_ms_per_tok = 0.04;  // 25,000 tok/s prior

    // Acceptance & EWMA adaptation controls.
    double init_alpha = 0.65;          // initial geometric per-token acceptance probability
    double ewma_gamma = 0.15;          // EWMA smoothing weight for latency measurements
    double alpha_decay = 0.92;         // exponential forgetting factor for geometric MLE counts
    double hysteresis_margin = 0.025;  // +2.5% rate gain required before changing K*(C)

    // Prefill chunk bounds (aligned to Xe2 XMX tile width).
    int min_prefill_chunk = 64;
    int max_prefill_chunk = 2048;
    int prefill_chunk_align = 64;
};

struct SpecCostSnapshot {
    double alpha = 0.0;
    double base_decode_ms = 0.0;
    double per_slot_decode_ms = 0.0;
    double per_row_compute_ms = 0.0;
    double per_row_kv_ms = 0.0;
    double draft_fixed_ms = 0.0;
    double prefill_ms_per_tok = 0.0;
    uint64_t decode_obs = 0;
    uint64_t verify_obs = 0;
    uint64_t accept_obs = 0;
    uint64_t prefill_obs = 0;
};

class SpecCostModel {
public:
    static constexpr int kMaxConcurrency = SpecCostConfig::kMaxConcurrency;
    static constexpr int kMaxDraftK = SpecCostConfig::kMaxDraftK;
    static constexpr double kMinAlpha = 0.01;
    static constexpr double kMaxAlpha = 0.99;
    static constexpr double kRhoMin = 0.35;
    static constexpr double kRhoMax = 1.15;

    explicit SpecCostModel(SpecCostConfig cfg = {}) noexcept : cfg_(sanitize(cfg)) {
        reset();
    }

    void reset() noexcept {
        base_decode_ms_ = cfg_.base_decode_ms;
        per_slot_decode_ms_ = cfg_.per_slot_decode_ms;
        per_row_compute_ms_ = cfg_.per_row_compute_ms;
        per_row_kv_ms_ = cfg_.per_row_kv_ms;
        moe_ref_ms_ = cfg_.moe_ref_ms;
        draft_fixed_ms_ = cfg_.draft_fixed_ms;
        draft_per_slot_ms_ = cfg_.draft_per_slot_ms;
        prefill_fixed_ms_ = cfg_.prefill_fixed_ms;
        prefill_ms_per_tok_ = cfg_.prefill_ms_per_tok;

        // Seed unbiased geometric MLE sufficient statistics with moderate prior weight (10 trials).
        constexpr double kPriorTrials = 10.0;
        ewma_trials_ = kPriorTrials;
        ewma_succ_ = cfg_.init_alpha * kPriorTrials;

        decode_bin_.fill(LatencyBin{});
        verify_slope_bin_.fill(LatencyBin{});
        last_k_.fill(-1);

        decode_obs_ = 0;
        verify_obs_ = 0;
        accept_obs_ = 0;
        prefill_obs_ = 0;
    }

    const SpecCostConfig& config() const noexcept { return cfg_; }

    // Expected distinct experts touched by `m` rows in one routed MoE layer: E * (1 - (1 - k/E)^m).
    static double expected_unique_experts(int m, int num_experts, int top_k) noexcept {
        if (m < 1 || num_experts < 1 || top_k < 1 || top_k > num_experts) return 0.0;
        return static_cast<double>(num_experts) *
               (1.0 - std::pow(1.0 - static_cast<double>(top_k) / static_cast<double>(num_experts),
                               static_cast<double>(m)));
    }

    // Current geometric per-token acceptance probability estimate alpha in [0.01, 0.99].
    double alpha() const noexcept {
        if (ewma_trials_ <= 1e-9) return cfg_.init_alpha;
        return std::clamp(ewma_succ_ / ewma_trials_, kMinAlpha, kMaxAlpha);
    }

    // Expected accepted draft tokens for depth K (excluding the mandatory 1 bonus/serial token).
    // With optional tree_boost in [0, 1), branching trees raise effective acceptance toward 1.
    double expected_accepted(int K, double tree_boost = 0.0) const noexcept {
        if (K <= 0) return 0.0;
        const double tb = std::clamp(tree_boost, 0.0, 0.95);
        const double a = std::clamp(alpha() + tb * (1.0 - alpha()), kMinAlpha, kMaxAlpha);
        if (1.0 - a < 1e-6) return static_cast<double>(K);
        return a * (1.0 - std::pow(a, static_cast<double>(K))) / (1.0 - a);
    }

    // Record a serial decode step duration (K = 0) at concurrency C.
    void observe_decode(int C, double step_ms) noexcept {
        if (C < 1 || C > kMaxConcurrency || !usable_ms(step_ms)) return;
        const size_t ci = static_cast<size_t>(C);
        decode_bin_[ci].add(step_ms, cfg_.ewma_gamma);
        ++decode_obs_;

        if (C == 1) {
            base_decode_ms_ = blend(base_decode_ms_, std::max(0.05, step_ms - per_slot_decode_ms_), cfg_.ewma_gamma);
        } else {
            const double excess = step_ms - base_decode_ms_;
            if (excess > 0.0) {
                const double slot_est = excess / static_cast<double>(C);
                per_slot_decode_ms_ = blend(per_slot_decode_ms_, std::clamp(slot_est, 0.005, 50.0), cfg_.ewma_gamma);
            }
        }
    }

    // Record a speculative verify step duration at concurrency C and draft depth K >= 1.
    // `verify_ms` is the target verify forward time; `draft_ms` (>= 0) is the drafter pass time.
    void observe_verify(int C, int K, double verify_ms, double draft_ms = -1.0, double rho = 1.0) noexcept {
        if (C < 1 || C > kMaxConcurrency || K < 1 || K > kMaxDraftK || !usable_ms(verify_ms)) return;
        ++verify_obs_;

        if (draft_ms >= 0.0 && std::isfinite(draft_ms)) {
            if (C == 1) {
                draft_fixed_ms_ = blend(draft_fixed_ms_, draft_ms, cfg_.ewma_gamma);
            } else {
                const double extra_d = std::max(0.0, draft_ms - draft_fixed_ms_) / static_cast<double>(C - 1);
                draft_per_slot_ms_ = blend(draft_per_slot_ms_, std::clamp(extra_d, 0.0, 20.0), cfg_.ewma_gamma);
            }
        }

        const double t0 = t_decode(C);
        const double extra_ms = std::max(0.0, verify_ms - t0);
        const double r = std::clamp(rho, kRhoMin, kRhoMax);
        const double moe_extra = cfg_.is_moe ? moe_verify_overhead_ms(C, K, r) : 0.0;
        const double dense_extra = std::max(0.0, extra_ms - moe_extra);

        const int m_total = C * (1 + K);
        const int extra_rows = C * K;
        const int knee_excess = std::max(0, m_total - cfg_.xmx_row_knee) - std::max(0, C - cfg_.xmx_row_knee);

        if (knee_excess > 0) {
            const double kv_part = static_cast<double>(extra_rows) * per_row_kv_ms_;
            const double comp_est = std::max(0.01, (dense_extra - kv_part) / static_cast<double>(knee_excess));
            per_row_compute_ms_ = blend(per_row_compute_ms_, std::clamp(comp_est, 0.01, 20.0), cfg_.ewma_gamma);
        } else if (extra_rows > 0) {
            const double kv_est = dense_extra / static_cast<double>(extra_rows);
            per_row_kv_ms_ = blend(per_row_kv_ms_, std::clamp(kv_est, 0.002, 10.0), cfg_.ewma_gamma);
        }

        // Also track direct per-C observed marginal ms per draft step K for local calibration.
        const double ms_per_k = extra_ms / static_cast<double>(K);
        verify_slope_bin_[static_cast<size_t>(C)].add(ms_per_k, cfg_.ewma_gamma);
    }

    // Record a completed speculative round (drafted = K >= 1, accepted in [0 .. drafted]).
    // Uses the exact geometric MLE sufficient statistics (successes = accepted, trials = min(K, accepted + 1))
    // so alpha remains unbiased even as K varies dynamically across steps and concurrencies.
    void observe_acceptance(int drafted, int accepted) noexcept {
        if (drafted <= 0) return;
        const int acc = std::clamp(accepted, 0, drafted);
        const int trials = (acc < drafted) ? (acc + 1) : drafted;
        ewma_succ_ = ewma_succ_ * cfg_.alpha_decay + static_cast<double>(acc);
        ewma_trials_ = ewma_trials_ * cfg_.alpha_decay + static_cast<double>(trials);
        ++accept_obs_;
    }

    // Record an interleaved prefill chunk duration (ms) for `chunk_tokens` tokens.
    void observe_prefill(int chunk_tokens, double chunk_ms) noexcept {
        if (chunk_tokens <= 0 || !usable_ms(chunk_ms)) return;
        ++prefill_obs_;
        const double net = std::max(0.05, chunk_ms - prefill_fixed_ms_);
        const double per_tok = net / static_cast<double>(chunk_tokens);
        prefill_ms_per_tok_ = blend(prefill_ms_per_tok_, std::clamp(per_tok, 1e-4, 10.0), cfg_.ewma_gamma);
    }

    // Estimated serial decode latency t_decode(C) in ms.
    double t_decode(int C) const noexcept {
        const int c = std::clamp(C, 1, kMaxConcurrency);
        const double model = base_decode_ms_ + static_cast<double>(c) * per_slot_decode_ms_;
        const LatencyBin& bin = decode_bin_[static_cast<size_t>(c)];
        if (bin.measured()) {
            return 0.5 * model + 0.5 * bin.value;
        }
        return model;
    }

    // Estimated total round latency t_verify(C, K) in ms (including drafter overhead when K > 0).
    double t_verify(int C, int K, double rho = 1.0) const noexcept {
        const int c = std::clamp(C, 1, kMaxConcurrency);
        const int k = std::clamp(K, 0, kMaxDraftK);
        const double t0 = t_decode(c);
        if (k == 0) return t0;

        const double draft_oh = draft_fixed_ms_ + static_cast<double>(c - 1) * draft_per_slot_ms_;
        const int m_total = c * (1 + k);
        const int extra_rows = c * k;
        const int knee_excess = std::max(0, m_total - cfg_.xmx_row_knee) - std::max(0, c - cfg_.xmx_row_knee);
        const double dense_extra = static_cast<double>(extra_rows) * per_row_kv_ms_ +
                                   static_cast<double>(knee_excess) * per_row_compute_ms_;
        const double moe_extra = cfg_.is_moe ? moe_verify_overhead_ms(c, k, std::clamp(rho, kRhoMin, kRhoMax)) : 0.0;
        const double model_extra = dense_extra + moe_extra;

        const LatencyBin& sbin = verify_slope_bin_[static_cast<size_t>(c)];
        const double eff_extra = sbin.measured() ? (0.65 * model_extra + 0.35 * (sbin.value * static_cast<double>(k)))
                                                 : model_extra;
        return t0 + draft_oh + std::max(0.0, eff_extra);
    }

    // Effective per-slot token generation rate (tokens/ms) at concurrency C and draft depth K.
    double throughput_rate(int C, int K, double rho = 1.0, double tree_boost = 0.0) const noexcept {
        const int k = std::clamp(K, 0, kMaxDraftK);
        const double dt = t_verify(C, k, rho);
        if (dt <= 1e-9) return 0.0;
        return (1.0 + expected_accepted(k, tree_boost)) / dt;
    }

    // Exact closed-form / Newton-solved continuous optimum K*(C) for the linear tangent cost
    // t(K) = a + b * K: solves alpha^(K+1) * (1 - (K + a/b) * ln(alpha)) = 1.
    double solve_continuous_k_star(int C, double rho = 1.0, double tree_boost = 0.0) const noexcept {
        const double tb = std::clamp(tree_boost, 0.0, 0.95);
        const double a_prob = std::clamp(alpha() + tb * (1.0 - alpha()), kMinAlpha, kMaxAlpha);
        const double t1 = t_verify(C, 1, rho);
        const double t2 = t_verify(C, 2, rho);
        const double b = std::max(1e-4, t2 - t1);
        const double a_cost = std::max(1e-4, t1 - b);

        // If even K=1 does not beat serial K=0, continuous optimum is 0.
        if (throughput_rate(C, 1, rho, tree_boost) <= throughput_rate(C, 0, rho, tree_boost)) {
            return 0.0;
        }
        if (1.0 - a_prob < 1e-5) return static_cast<double>(kMaxDraftK);

        const double ln_a = std::log(a_prob);  // strictly negative
        const double r = a_cost / b;
        // Analytical initial guess from asymptotic expansion: a^(K+1) * (-(K+r)*ln(a)) ~ 1.
        double k = std::max(0.5, std::log(b / (-a_cost * ln_a)) / ln_a - 1.0);
        k = std::clamp(k, 0.0, static_cast<double>(kMaxDraftK));

        // 6 Newton steps converge to machine precision (~1e-12) since g(K) is strictly monotone for K >= 0.
        for (int it = 0; it < 6; ++it) {
            const double p = std::pow(a_prob, k + 1.0);
            const double g = p * (1.0 - (k + r) * ln_a) - 1.0;
            const double dg = p * (-ln_a * ln_a * (k + r));
            if (std::fabs(dg) < 1e-12) break;
            const double next_k = std::clamp(k - g / dg, 0.0, static_cast<double>(kMaxDraftK));
            if (std::fabs(next_k - k) < 1e-7) {
                k = next_k;
                break;
            }
            k = next_k;
        }
        return k;
    }

    // Exact global discrete maximizer over K in [0 .. k_cap] without mutating hysteresis state.
    int optimal_k_stateless(int C, int k_cap = kMaxDraftK, double rho = 1.0,
                            double tree_boost = 0.0) const noexcept {
        const int cap = std::clamp(k_cap, 0, kMaxDraftK);
        int best_k = 0;
        double best_rate = throughput_rate(C, 0, rho, tree_boost);
        for (int k = 1; k <= cap; ++k) {
            const double rate = throughput_rate(C, k, rho, tree_boost);
            if (rate > best_rate) {
                best_rate = rate;
                best_k = k;
            }
        }
        return best_k;
    }

    // Exact global discrete maximizer with per-concurrency anti-thrashing hysteresis.
    // Switches K*(C) immediately to 0 if speculation falls below serial, or to best_k if
    // rate(best_k) beats rate(prev_k) by > hysteresis_margin.
    int optimal_k(int C, int k_cap = kMaxDraftK, double rho = 1.0, double tree_boost = 0.0) noexcept {
        const int c = std::clamp(C, 1, kMaxConcurrency);
        const int cap = std::clamp(k_cap, 0, kMaxDraftK);
        const int best_k = optimal_k_stateless(c, cap, rho, tree_boost);

        int& prev_k = last_k_[static_cast<size_t>(c)];
        if (prev_k < 0 || prev_k > cap) {
            prev_k = best_k;
            return best_k;
        }
        if (best_k == prev_k) return prev_k;

        const double rate_serial = throughput_rate(c, 0, rho, tree_boost);
        const double rate_prev = throughput_rate(c, prev_k, rho, tree_boost);
        const double rate_best = throughput_rate(c, best_k, rho, tree_boost);

        // Immediately drop to K = 0 if previous K is slower than serial decode.
        if (best_k == 0 && rate_prev < rate_serial) {
            prev_k = 0;
            return 0;
        }
        if (rate_best > rate_prev * (1.0 + cfg_.hysteresis_margin)) {
            prev_k = best_k;
        }
        return prev_k;
    }

    // Compute optimal interleaved prefill chunk size (tokens) from target inter-token latency (ITL) budget.
    // Leaves headroom for the active decode/verify step at concurrency C, then aligns down to Xe2 XMX tile width.
    int optimal_prefill_chunk(int C, double target_itl_ms, int k_active = -1, double rho = 1.0) const noexcept {
        const int c = std::clamp(C, 1, kMaxConcurrency);
        const int k = (k_active >= 0) ? std::clamp(k_active, 0, kMaxDraftK) : optimal_k_stateless(c, kMaxDraftK, rho);
        const double decode_step_ms = (k > 0) ? t_verify(c, k, rho) : t_decode(c);
        const double budget_ms = target_itl_ms - decode_step_ms - prefill_fixed_ms_;
        if (budget_ms <= 0.0 || prefill_ms_per_tok_ <= 1e-9) {
            return cfg_.min_prefill_chunk;
        }
        const int raw = static_cast<int>(std::floor(budget_ms / prefill_ms_per_tok_));
        const int align = std::max(1, cfg_.prefill_chunk_align);
        const int aligned = (raw / align) * align;
        return std::clamp(aligned, cfg_.min_prefill_chunk, cfg_.max_prefill_chunk);
    }

    SpecCostSnapshot snapshot() const noexcept {
        return SpecCostSnapshot{
            alpha(),
            base_decode_ms_,
            per_slot_decode_ms_,
            per_row_compute_ms_,
            per_row_kv_ms_,
            draft_fixed_ms_,
            prefill_ms_per_tok_,
            decode_obs_,
            verify_obs_,
            accept_obs_,
            prefill_obs_,
        };
    }

private:
    struct LatencyBin {
        double last[3] = {};
        double value = 0.0;
        int n = 0;

        bool measured() const noexcept { return n >= 3; }

        void add(double x, double gamma) noexcept {
            last[n % 3] = x;
            ++n;
            if (n < 3) return;
            const double med = std::max(std::min(last[0], last[1]), std::min(std::max(last[0], last[1]), last[2]));
            value = (n == 3) ? med : (value + gamma * (med - value));
        }
    };

    static bool usable_ms(double ms) noexcept { return ms > 0.0 && std::isfinite(ms); }

    static double blend(double cur, double obs, double gamma) noexcept {
        return cur + gamma * (obs - cur);
    }

    static SpecCostConfig sanitize(SpecCostConfig cfg) noexcept {
        cfg.num_experts = std::clamp(cfg.num_experts, 1, 1024);
        cfg.moe_top_k = std::clamp(cfg.moe_top_k, 1, cfg.num_experts);
        cfg.xmx_row_knee = std::clamp(cfg.xmx_row_knee, 1, 256);
        cfg.base_decode_ms = std::clamp(cfg.base_decode_ms, 0.05, 5000.0);
        cfg.per_slot_decode_ms = std::clamp(cfg.per_slot_decode_ms, 0.0, 500.0);
        cfg.per_row_compute_ms = std::clamp(cfg.per_row_compute_ms, 0.001, 500.0);
        cfg.per_row_kv_ms = std::clamp(cfg.per_row_kv_ms, 0.0, 500.0);
        cfg.moe_ref_ms = std::clamp(cfg.moe_ref_ms, 0.0, 5000.0);
        cfg.draft_fixed_ms = std::clamp(cfg.draft_fixed_ms, 0.0, 500.0);
        cfg.draft_per_slot_ms = std::clamp(cfg.draft_per_slot_ms, 0.0, 200.0);
        cfg.prefill_fixed_ms = std::clamp(cfg.prefill_fixed_ms, 0.0, 500.0);
        cfg.prefill_ms_per_tok = std::clamp(cfg.prefill_ms_per_tok, 1e-4, 50.0);
        cfg.init_alpha = std::clamp(cfg.init_alpha, kMinAlpha, kMaxAlpha);
        cfg.ewma_gamma = std::clamp(cfg.ewma_gamma, 0.01, 0.90);
        cfg.alpha_decay = std::clamp(cfg.alpha_decay, 0.50, 0.999);
        cfg.hysteresis_margin = std::clamp(cfg.hysteresis_margin, 0.0, 0.25);
        cfg.prefill_chunk_align = std::clamp(cfg.prefill_chunk_align, 1, 256);
        cfg.min_prefill_chunk = std::clamp(cfg.min_prefill_chunk, cfg.prefill_chunk_align, 4096);
        cfg.max_prefill_chunk = std::clamp(cfg.max_prefill_chunk, cfg.min_prefill_chunk, 32768);
        return cfg;
    }

    double moe_verify_overhead_ms(int C, int K, double rho) const noexcept {
        const double u16 = expected_unique_experts(16, cfg_.num_experts, cfg_.moe_top_k);
        if (u16 <= 1e-9 || moe_ref_ms_ <= 0.0) return 0.0;
        const double u_base = expected_unique_experts(C, cfg_.num_experts, cfg_.moe_top_k);
        const double u_ver = expected_unique_experts(C * (1 + K), cfg_.num_experts, cfg_.moe_top_k) * rho;
        const double delta_u = std::max(0.0, u_ver - u_base);
        return moe_ref_ms_ * (delta_u / u16);
    }

    SpecCostConfig cfg_{};
    double base_decode_ms_ = 8.0;
    double per_slot_decode_ms_ = 0.25;
    double per_row_compute_ms_ = 0.45;
    double per_row_kv_ms_ = 0.08;
    double moe_ref_ms_ = 12.0;
    double draft_fixed_ms_ = 0.0;
    double draft_per_slot_ms_ = 0.0;
    double prefill_fixed_ms_ = 2.0;
    double prefill_ms_per_tok_ = 0.04;

    double ewma_succ_ = 6.5;
    double ewma_trials_ = 10.0;

    std::array<LatencyBin, kMaxConcurrency + 1> decode_bin_{};
    std::array<LatencyBin, kMaxConcurrency + 1> verify_slope_bin_{};
    std::array<int, kMaxConcurrency + 1> last_k_{};

    uint64_t decode_obs_ = 0;
    uint64_t verify_obs_ = 0;
    uint64_t accept_obs_ = 0;
    uint64_t prefill_obs_ = 0;
};

}  // namespace xe2::core
