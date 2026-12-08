#pragma once
#include <algorithm>
#include <cmath>
#include <limits>

namespace xe2 {

// T = 1 softmax probability of the best finite score in a DFlash-2 selector row: the drafter's own
// confidence in that step. 0 when no score is finite. Under greedy decoding the chosen candidate is the
// best one, so this is also the T = 1 probability of the chosen candidate.
inline float top_prob_t1(const float* scores, int n) {
    float mx = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < n; ++i) {
        if (std::isfinite(scores[i]) && scores[i] > mx) mx = scores[i];
    }
    if (!std::isfinite(mx)) return 0.0f;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        if (std::isfinite(scores[i])) sum += std::exp((double)scores[i] - (double)mx);
    }
    return (float)(1.0 / sum);
}

// XE_DFLASH_ADAPTIVE_K=1: how many of the k_cap drafts of a step the target verifies.
//
//   E_tok(k) = 1 + sum_{j<k} prod_{d<=j} p_hat[d]       expected tokens a step emits when it verifies k drafts
//   score(k) = E_tok(k) / (fixed_ms + ver_ms[k + 1])     tokens per ms; ver_ms is indexed by verify rows M = 1 + k
//   p_hat[d] = clamp(0.55 ema_acc[d] + 0.45 conf[d], 0.05, 0.98)
//
// ver_ms and fixed_ms (draft + commit + ingest) start from the measured Wave-2 curves and follow an EMA (0.25)
// of clean steps. ema_acc[d] is the accept rate at depth d given that depth d was verified: prior 0.78 worth
// 4 observations, then an EMA (0.12). The first 3 steps verify every draft.
//
// Exactness. Which drafts are verified is a stopping rule: verifying depth d may depend only on what is fixed
// before draft d is drawn, i.e. history and conf[0..d], where conf[d] is top_prob_t1 of the row draft d is
// drawn from (a function of drafts 0..d-1). choose() therefore walks the depths in order and, at depth d,
// compares stopping (k = d) with the best k > d, taking p_hat of depths it has not reached from history alone.
// Looking at draft d's own probability, or at a later row (which depends on draft d), conditions the test at
// depth d on its own draw and biases sampled output (tests/test_wave3_cpu.cpp measures both). Greedy output
// is the same for every k, as long as the verify rows are M-invariant.
class Qwen4AdaptiveK {
public:
    static constexpr int kMaxK = 7;  // drafts per step (block_size - 1): verify rows M = 1 + k <= 8
    static constexpr int kWarmupSteps = 3;

    explicit Qwen4AdaptiveK(bool tp) {
        static constexpr double v1[kMaxK + 1] = {9.0, 10.2, 11.4, 12.8, 14.4, 16.0, 17.5, 18.8}; // 1x B70 W8A16 HC, M = 1..8
        static constexpr double v2[kMaxK + 1] = {7.0, 7.6, 8.4, 9.8, 11.8, 13.4, 14.8, 16.2};   // TP=2 W8A16 HC, M = 1..8
        for (int m = 1; m <= kMaxK + 1; ++m) ver_ms_[m] = tp ? v2[m - 1] : v1[m - 1];
        mid_ms_ = ver_ms_[5];
        slope_ms_ = (ver_ms_[kMaxK + 1] - ver_ms_[2]) / (double)(kMaxK - 1);
        for (int d = 0; d < kMaxK; ++d) ema_acc_[d] = kAccPrior;
    }

    // conf[0..k_cap-1]: top_prob_t1 of each step's selector row (propose's conf_out). Returns k in [1, k_cap].
    int choose(const float* conf, int k_cap) {
        k_cap = std::clamp(k_cap, 1, kMaxK);
        if (steps_++ < kWarmupSteps) return k_cap;
        double p[kMaxK];
        for (int d = 0; d < k_cap; ++d) p[d] = blend(ema_acc_[d], ema_acc_[d]); // not reached yet: history only
        p[0] = blend(ema_acc_[0], conf[0]);
        int k = 1;
        for (int d = 1; d < k_cap; ++d) {
            p[d] = blend(ema_acc_[d], conf[d]);
            double reach = 1.0, e_tok = 1.0, stop = 0.0, cont = 0.0;
            for (int j = 0; j < k_cap; ++j) {
                reach *= p[j];
                e_tok += reach; // E_tok(j + 1)
                const double s = e_tok / (fixed_ms_ + ver_ms_[j + 2]);
                if (j + 1 == d) stop = s;
                else if (j + 1 > d) cont = std::max(cont, s);
            }
            if (!(cont > stop)) break; // ties stop: the shorter verify
            k = d + 1;
        }
        return k;
    }

    // A step verified k drafts and accepted n_acc of them: depths 0..n_acc-1 accepted, depth n_acc rejected.
    void observe(int k, int n_acc) {
        const int last = std::min({n_acc, k - 1, kMaxK - 1});
        for (int d = 0; d <= last; ++d) {
            const double w = std::max(kAccAlpha, 1.0 / (kAccPriorN + n_obs_[d] + 1));
            ema_acc_[d] += w * ((d < n_acc ? 1.0 : 0.0) - ema_acc_[d]);
            ++n_obs_[d];
        }
    }

    // Wall time of a step with m_ver verify rows. clean = nothing was recorded during the step (the first replay
    // of a shape includes recording it). Updates a strictly monotonic 2-parameter linear model centered at m = 5
    // (mid_ms_ + slope_ms_ * (m - 5)) so noisy individual bins can never invert ver_ms(m) ordering.
    void observe_time(int m_ver, double verify_ms, double fixed_ms, bool clean) {
        if (!clean || m_ver < 2 || m_ver > kMaxK + 1) return;
        if (verify_ms > 0.0 && std::isfinite(verify_ms)) {
            const double dm = (double)(m_ver - 5);
            const double pred = std::max(1.0, mid_ms_ + slope_ms_ * dm);
            const double sample = std::clamp(verify_ms, 0.5 * pred, 2.0 * pred);
            const double err = sample - pred;
            mid_ms_ = std::max(2.0, mid_ms_ + kTimeAlpha * err);
            if (m_ver != 5) {
                const double step_s = kSlopeAlpha * err * dm / (dm * dm + 4.0);
                slope_ms_ = std::clamp(slope_ms_ + step_s, kMinSlopeMs, kMaxSlopeMs);
            }
            sync_ver_table();
        }
        ema_time(fixed_ms_, fixed_ms);
    }

    double ema_acc(int d) const { return ema_acc_[d]; }
    double ver_ms(int m) const { return ver_ms_[m]; }
    double fixed_ms() const { return fixed_ms_; }
    double slope_ms() const { return slope_ms_; }

private:
    static constexpr double kAccPrior = 0.78, kAccPriorN = 4.0, kAccAlpha = 0.12;
    static constexpr double kTimeAlpha = 0.25, kSlopeAlpha = 0.20;
    static constexpr double kMinSlopeMs = 0.55, kMaxSlopeMs = 2.50;

    void sync_ver_table() {
        for (int m = 1; m <= kMaxK + 1; ++m) {
            ver_ms_[m] = std::max(1.0, mid_ms_ + slope_ms_ * (double)(m - 5));
        }
    }

    static double blend(double acc, double conf) {
        if (!(conf >= 0.0)) conf = 0.0; // NaN
        return std::clamp(0.55 * acc + 0.45 * conf, 0.05, 0.98);
    }
    static void ema_time(double& est, double ms) {
        if (!(ms > 0.0) || !std::isfinite(ms)) return;
        est += kTimeAlpha * (std::clamp(ms, 0.5 * est, 2.0 * est) - est);
    }

    double mid_ms_ = 14.4;
    double slope_ms_ = 1.25;
    double ver_ms_[kMaxK + 2] = {};
    double fixed_ms_ = 2.0;
    double ema_acc_[kMaxK] = {};
    int n_obs_[kMaxK] = {};
    int steps_ = 0;
};

} // namespace xe2
