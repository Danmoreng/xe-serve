// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "qwen4_adaptive_k.hpp" // expected_unique_experts, kMinM/kMaxM constants
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <array>
#include <span>
#include <vector>

namespace xe2 {

// Muse-only runtime-sized verify-cost model (XE_MUSE_ADAPTIVE_K).
//
// Why this exists instead of extending Qwen4VerifyCost: the shared model's bins are fixed at
// kMaxM=16 and it is shared by Qwen4/Qwen3/generic DFlash2 paths. Muse TP2 joint admission
// (Option C) verifies M = sum over slots of (1 + k) rows in ONE step — at C=4, K=15 that is
// 64 rows, far past kMaxM. The shared model's observe() drops those samples and its curve
// cannot price them. Rather than refactor the shared class (blast radius: 3+ model families),
// Muse gets its own model with the SAME semantics but bins sized at construction:
//
//   - max_rows ctor param: the deployment's maximum M = max_concurrent * (block_size).
//     Default = Qwen4VerifyCost::kMaxM (16), which reproduces the shared model exactly.
//   - Priors: the measured TP2 curve (2x B70, slope 0.27 ms/row from the M=4/M=8 profiles)
//     for M <= 16, extrapolated by the same slope beyond it. Extrapolation is a starting
//     point only: three samples of an M replace its entry, exactly as in the shared model.
//   - EMA(0.25) of the median of the last 3 samples per bin, measured-bin clipping to keep
//     the curve non-decreasing, interpolation between measured bins, prior-shape scaling
//     outside the measured range: all identical to Qwen4VerifyCost (proven logic).
//
// The policy-facing interface matches what Qwen4AdaptiveK's methods call: ver_ms, observe,
// fixed_ms, recorded/note_submit/note_finish, drafting_slots, samples. The joint-admission
// method is a template over the cost model, so this class drops in without touching any
// existing signature.
class MuseVerifyCost {
public:
    static constexpr int kMinM = Qwen4VerifyCost::kMinM; // 2
    static constexpr double kRecordMs = Qwen4VerifyCost::kRecordMs;
    static constexpr double kRhoMin = Qwen4VerifyCost::kRhoMin, kRhoMax = Qwen4VerifyCost::kRhoMax;

    // tp_world > 1 selects the TP2 prior (2x B70). max_rows: largest M one step can verify
    // (deployment property: max_concurrent * (block_size)). Default 16 = shared-model range.
    explicit MuseVerifyCost(int tp_world, int max_rows = Qwen4VerifyCost::kMaxM)
        : max_m_(std::max(max_rows, kMinM)),
          prior_(std::size_t(max_m_ - kMinM + 1)),
          ver_(std::size_t(max_m_ - kMinM + 1)),
          bin_(std::size_t(max_m_ - kMinM + 1)),
          fixed_prior_(tp_world > 1 ? 1.5 : 1.7) {
        // TP2 prior for M = 2..16 (the shared model's measured-anchored array), then the same
        // 0.27 ms/row slope extrapolated beyond M = 16. 1x prior: +0.85 ms/row from M=1/M=8.
        static constexpr double tp16[] = {
            8.55, 8.82, 9.10, 9.37, 9.64, 9.91, 10.18,
            10.45, 10.72, 10.99, 11.26, 11.53, 11.80, 12.07, 12.34
        };
        static constexpr double one16[] = {
            9.20, 10.00, 10.85, 11.70, 12.55, 13.40, 14.25,
            15.10, 15.95, 16.80, 17.65, 18.50, 19.35, 20.20, 21.05
        };
        const double slope = tp_world > 1 ? 0.271 : 0.85;
        const double* base = tp_world > 1 ? tp16 : one16;
        for (int m = kMinM; m <= max_m_; ++m) {
            const size_t i = size_t(m - kMinM);
            if (m <= kMinM + 14) {
                prior_[i] = base[m - kMinM];
            } else {
                prior_[i] = base[14] + slope * (double)(m - (kMinM + 14));
            }
            ver_[i] = prior_[i];
        }
        moe_ref_ms_ = (tp_world > 1 ? 0.575 : 0.67) * prior_[std::min<size_t>(size_t(Qwen4VerifyCost::kMaxM - kMinM), prior_.size() - 1)];
    }

    int max_rows() const { return max_m_; }

    // One step that recorded no command list: m_ver verify rows took verify_ms, the rest fixed_ms.
    // Identical semantics to Qwen4VerifyCost::observe — samples outside [kMinM, max_m_] are dropped.
    void observe(int m_ver, double verify_ms, double fixed_ms) {
        if (usable(fixed_ms)) fixed_.add(fixed_ms);
        if (m_ver < kMinM || m_ver > max_m_ || !usable(verify_ms)) return;
        const size_t i = size_t(m_ver - kMinM);
        bin_[i].add(verify_ms);
        if (!bin_[i].measured()) return;
        for (size_t j = 0; j < bin_.size(); ++j) {
            if (j == i || !bin_[j].measured()) continue;
            bin_[j].value = j < i ? std::min(bin_[j].value, bin_[i].value) : std::max(bin_[j].value, bin_[i].value);
        }
        rebuild();
    }

    double ver_ms(int m) const {
        return ver_[size_t(std::clamp(m, kMinM, max_m_) - kMinM)];
    }
    // MoE part of ver_ms(m) under random routing: moe_ref_ms * U(m) / U(16).
    double moe_ms(int m) const {
        m = std::clamp(m, kMinM, max_m_);
        return moe_ref_ms_ * expected_unique_experts(m) / expected_unique_experts(Qwen4VerifyCost::kMaxM);
    }
    double ver_ms_at(int m, double rho) const {
        m = std::clamp(m, kMinM, max_m_);
        rho = std::clamp(rho, kRhoMin, kRhoMax);
        double v = 0.0;
        for (int j = kMinM; j <= m; ++j) v = std::max(v, ver_ms(j) + moe_ms(j) * (rho - 1.0));
        return v;
    }
    double fixed_ms() const { return fixed_.measured() ? fixed_.value : fixed_prior_; }
    int samples(int m) const { return bin_[size_t(std::clamp(m, kMinM, max_m_) - kMinM)].n; }

    // Recording-constraint interface (identical semantics to Qwen4VerifyCost).
    // The Muse path calls note_finish(~0u) after each verify forward: the verify
    // is a single batched forward with no per-M command-list recording, so
    // recorded() stays all-ones and the constraint is inactive — but the round
    // must still close, or slots_ grows every step and choose() bails to k_cap.
    void note_submit() {
        if (round_done_) { slots_ = 0; round_done_ = false; }
        ++slots_;
    }
    void note_finish(unsigned recorded) {
        round_done_ = true;
        recorded_ = recorded;
    }
    unsigned recorded() const { return recorded_; }
    int drafting_slots() const { return slots_; }

private:
    static constexpr double kTimeAlpha = 0.25;

    struct MedianEma {
        double last[3] = {};
        double value = 0.0;
        int n = 0;
        bool measured() const { return n >= 3; }
        void add(double x) {
            last[n % 3] = x;
            if (++n < 3) return;
            const double med = std::max(std::min(last[0], last[1]), std::min(std::max(last[0], last[1]), last[2]));
            value = n == 3 ? med : value + kTimeAlpha * (med - value);
        }
    };

    static bool usable(double ms) { return ms > 0.0 && std::isfinite(ms); }

    void rebuild() {
        int lo = -1; // the measured bin below i
        for (size_t i = 0; i < bin_.size(); ++i) {
            if (!bin_[i].measured()) continue;
            const double v = bin_[i].value;
            for (size_t j = size_t(lo + 1); j < i; ++j) {
                ver_[j] = lo < 0 ? prior_[j] * (v / prior_[i])
                                 : bin_[size_t(lo)].value + (v - bin_[size_t(lo)].value) * (double)(j - size_t(lo)) / (double)(i - size_t(lo));
            }
            ver_[i] = v;
            lo = (int)i;
        }
        for (size_t j = size_t(lo + 1); lo >= 0 && j < bin_.size(); ++j) {
            ver_[j] = prior_[j] * (bin_[size_t(lo)].value / prior_[size_t(lo)]);
        }
    }

    int max_m_;
    std::vector<double> prior_;
    std::vector<double> ver_;
    std::vector<MedianEma> bin_;
    double fixed_prior_;
    double moe_ref_ms_ = 0.0;
    unsigned recorded_ = ~0u;
    int slots_ = 0;
    bool round_done_ = false;
    MedianEma fixed_;
};


// Conservative logistic recalibration of drafter self-confidence (fitted on Muse Glimmer INT4 TP2
// telemetry): maps raw conf in [0, 1] through sigmoid(a * conf + b).
inline double adaptive_k_calibrate_conf(double conf, double a, double b) {
    if (!(conf >= 0.0)) conf = 0.0;
    const double z = a * std::clamp(conf, 0.0, 1.0) + b;
    return 1.0 / (1.0 + std::exp(-z));
}

// Muse-specific adaptive-K + ratio-optimal joint admission policy (XE_MUSE_ADAPTIVE_K / XE_MUSE_JOINT_ADMIT).
// Subclasses Qwen4AdaptiveK so Qwen4/Qwen3/generic DFlash paths remain byte-for-byte unchanged.
class MuseAdaptiveK : public Qwen4AdaptiveK {
public:
    void set_conf_weight(double w) { if (w >= 0.0 && w <= 1.0) conf_w_ = w; }
    void set_calibrate(bool on) { calib_ = on; }

    template <typename CostModel>
    int choose(std::span<const float> conf, int k_cap, const CostModel& cost) {
        k_cap = std::clamp(k_cap, 1, kMaxK);
        const int step = steps_++;
        if (step < kWarmupSteps || cost.drafting_slots() > 1) return k_cap;

        const unsigned cand = (kCandidates & upto(k_cap)) | (1u << k_cap);
        const unsigned ready = cand & cost.recorded();
        unsigned avail = ready ? ready : cand;
        for (unsigned m = cand & ~avail; m; m &= m - 1) {
            const int k = std::countr_zero(m);
            if (saved_ms_[k] >= Qwen4VerifyCost::kRecordMs) avail |= 1u << k;
        }

        int k = std::countr_zero(avail);
        if (step % kProbePeriod == 0) {
            const unsigned half = avail & upto(std::max(1, k_cap / 2));
            if ((step / kProbePeriod) % 2) k = highest(avail);
            else if (half) k = highest(half);
        } else {
            double p[kMaxK];
            for (int d = 0; d < k_cap; ++d) p[d] = muse_blend(ema_acc_[d], ema_acc_[d]);
            p[0] = muse_blend(ema_acc_[0], conf.size() > 0 ? conf[0] : 0.0f);
            int seen = 0;
            for (unsigned m = avail & (avail - 1); m; m &= m - 1) {
                while (seen < k) {
                    ++seen;
                    p[seen] = muse_blend(ema_acc_[seen], seen < (int)conf.size() ? conf[seen] : 0.0f);
                }
                const double stop = score_t(p, k, cost);
                double cont = 0.0;
                for (unsigned a = m; a; a &= a - 1) cont = std::max(cont, score_t(p, std::countr_zero(a), cost));
                if (!(cont > stop)) break;
                k = std::countr_zero(m);
            }
        }

        if (!((cost.recorded() >> k) & 1u)) saved_ms_[k] = 0.0;
        if (cand & ~avail) {
            double p[kMaxK];
            for (int d = 0; d < k_cap; ++d) p[d] = muse_blend(ema_acc_[d], d < (int)conf.size() ? conf[d] : 0.0f);
            const double rate = score_t(p, k, cost);
            for (unsigned m = cand & ~avail; m; m &= m - 1) {
                const int a = std::countr_zero(m);
                const double ms = cost.fixed_ms() + joint_ver(cost, a + 1);
                saved_ms_[a] += std::max(0.0, expected_tokens(p, a) / rate - ms);
            }
        }
        return k;
    }

    // Ratio-optimal joint admission across all active decoding slots under sum_s (k_s + 1) <= 64.
    template <typename CostModel>
    std::vector<int> choose_joint(const std::vector<std::span<const float>>& conf, int k_cap, const CostModel& cost) {
        const int C = (int)conf.size();
        std::vector<int> k(size_t(C), 1);
        if (C == 0 || k_cap < 1) return k;
        k_cap = std::clamp(k_cap, 1, kMaxK);
        const int step = steps_++;
        if (step < kWarmupSteps) {
            std::vector<int> warm(size_t(C), 1);
            int rows = 2 * C;
            for (int s = 0; s < C && rows + (k_cap - 1) <= 64; ++s) {
                warm[size_t(s)] = k_cap;
                rows += k_cap - 1;
            }
            return warm;
        }

        std::vector<std::array<double, kMaxK>> prob(static_cast<size_t>(C));
        for (int s = 0; s < C; ++s) {
            const int have = (int)conf[size_t(s)].size();
            for (int d = 0; d < k_cap; ++d) {
                const double cf = d < have ? (double)conf[size_t(s)][size_t(d)] : 0.0;
                prob[size_t(s)][size_t(d)] = muse_blend(ema_acc_[d], cf);
            }
        }
        auto e_tok = [&](int s, int kk) {
            double reach = 1.0, e = 1.0;
            for (int j = 0; j < kk; ++j) { reach *= prob[size_t(s)][size_t(j)]; e += reach; }
            return e;
        };
        auto m_total = [&]() {
            int m = 0;
            for (int s = 0; s < C; ++s) m += k[size_t(s)] + 1;
            return m;
        };
        auto batch_score = [&](const CostModel& c) {
            double e = 0.0;
            for (int s = 0; s < C; ++s) e += e_tok(s, k[size_t(s)]);
            return e / (c.fixed_ms() + joint_ver(c, m_total()));
        };

        const int m_cap = 64;
        double r = batch_score(cost);
        for (;;) {
            if (m_total() >= m_cap) break;
            int best_s = -1;
            double best_val = 1e-9;
            for (int s = 0; s < C; ++s) {
                if (k[size_t(s)] >= k_cap) continue;
                const double de = e_tok(s, k[size_t(s)] + 1) - e_tok(s, k[size_t(s)]);
                const int saved = k[size_t(s)];
                k[size_t(s)] = saved + 1;
                const double dms = joint_ver(cost, m_total()) - joint_ver(cost, m_total() - 1);
                k[size_t(s)] = saved;
                const double val = de - r * dms;
                if (val > best_val) { best_val = val; best_s = s; }
            }
            if (best_s < 0) break;
            k[size_t(best_s)] += 1;
            r = batch_score(cost);
        }
        return k;
    }

    // Full-coverage asymmetric EMA: every verified depth d < k updates (fast on rejection, slow on accept).
    void observe_full(int k, int n_acc) {
        const int last = std::min(k, kMaxK);
        for (int d = 0; d < last; ++d) {
            const bool accepted = d < n_acc;
            const double alpha = accepted ? kAccAlpha : kAccAlphaFast;
            const double w = std::max(alpha, 1.0 / (kAccPriorN + n_obs_[d] + 1));
            ema_acc_[d] += w * ((accepted ? 1.0 : 0.0) - ema_acc_[d]);
            ++n_obs_[d];
        }
    }

private:
    static constexpr double kAccAlphaFast = 0.35;
    static constexpr double kCalibA = 3.58;
    static constexpr double kCalibB = -4.45;

    template <typename CostModel>
    double joint_ver(const CostModel& cost, int m) const {
        return expert_union() ? cost.ver_ms_at(m, rho_) : cost.ver_ms(m);
    }
    template <typename CostModel>
    double score_t(const double* p, int k, const CostModel& cost) const {
        return expected_tokens(p, k) / (cost.fixed_ms() + joint_ver(cost, k + 1));
    }
    double muse_blend(double acc, double conf) const {
        if (!(conf >= 0.0)) conf = 0.0;
        if (calib_) conf = adaptive_k_calibrate_conf(conf, kCalibA, kCalibB);
        return std::clamp((1.0 - conf_w_) * acc + conf_w_ * conf, 0.05, 0.98);
    }

    double conf_w_ = 0.45;
    bool calib_ = false;
};

} // namespace xe2