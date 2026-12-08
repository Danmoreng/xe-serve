#pragma once
#include <algorithm>
#include <bit>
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

// Wall time of one DFlash-2 step: verify time by row count M = 1 + k, plus the fixed part (draft + commit +
// ingest). It belongs to the machine and the checkpoint, not to a request, so the drafter owns one and the
// policies of all requests and slots read it.
//
// It also carries what a k costs the first time. The target records one verify command list per M, depth bucket
// and slot, and pays for it on first use: startup records them for positions below 8192 only. With several
// drafting slots the list is keyed on the whole row mix. The drafter reports both facts (note_submit,
// note_finish) before the policy chooses.
//
// Each M keeps an EMA (0.25) of the median of its last 3 samples, so one slow step never reaches it. A bin
// counts as measured from its third sample. The newest measurement wins: measured bins on either side are
// clipped to keep the curve non-decreasing in M (a bin the policy stopped visiting cannot hold the others up).
// Unmeasured bins are interpolated between measured ones; outside the measured range they keep the prior's
// shape scaled to the nearest measured bin. With no measured bin the curve is the prior.
class Qwen4VerifyCost {
public:
    static constexpr int kMinM = 2, kMaxM = 8;
    // Recording one verify list, ms. 2x B70, 2026-12-08: three of them cost ~78 ms of a 56-step run.
    static constexpr double kRecordMs = 25.0;

    // Priors for M = 2..8 in ms, Arc Pro B70, Qwen4-35B-A3B-XeBit4.9, 2026-12-08. They only start the model:
    // three samples of an M replace its entry. M = 2..7 are interpolated, not measured.
    //   1x : endpoints from M = 1 serial (8.3 ms wall) and M = 8 verify (13.6 ms GPU active).
    //   TP : 2x B70. Slope 0.27 ms per row from the M = 4 and M = 8 timestamp profiles. The M = 8 level is
    //        anchored on the 10.1 ms mean verify wall time of a K = 7 run, whose mix of M was not logged.
    explicit Qwen4VerifyCost(int tp_world) : fixed_prior_(tp_world > 1 ? 1.5 : 1.7) {
        static constexpr double one[kBins] = {9.20, 10.00, 10.85, 11.70, 12.55, 13.40, 14.25};
        static constexpr double tp[kBins] = {8.55, 8.82, 9.10, 9.37, 9.64, 9.91, 10.18};
        for (int i = 0; i < kBins; ++i) prior_[i] = ver_[i] = tp_world > 1 ? tp[i] : one[i];
    }

    // One step that recorded no command list: m_ver verify rows took verify_ms, the rest of the step fixed_ms.
    void observe(int m_ver, double verify_ms, double fixed_ms) {
        if (usable(fixed_ms)) fixed_.add(fixed_ms);
        if (m_ver < kMinM || m_ver > kMaxM || !usable(verify_ms)) return;
        const int i = m_ver - kMinM;
        bin_[i].add(verify_ms);
        if (!bin_[i].measured()) return;
        for (int j = 0; j < kBins; ++j) {
            if (j == i || !bin_[j].measured()) continue;
            bin_[j].value = j < i ? std::min(bin_[j].value, bin_[i].value) : std::max(bin_[j].value, bin_[i].value);
        }
        rebuild();
    }

    double ver_ms(int m) const { return ver_[std::clamp(m, kMinM, kMaxM) - kMinM]; }
    double fixed_ms() const { return fixed_.measured() ? fixed_.value : fixed_prior_; }
    int samples(int m) const { return bin_[std::clamp(m, kMinM, kMaxM) - kMinM].n; }
    // A slot's draft was submitted. The submits between two finishes are the slots of one round.
    void note_submit() {
        if (round_done_) { slots_ = 0; round_done_ = false; }
        ++slots_;
    }
    // A slot's draft is about to be chosen from. Bit k of `recorded`: the target already holds the list that
    // verifies k drafts at this depth; a target that records no lists passes every bit.
    void note_finish(unsigned recorded) {
        round_done_ = true;
        recorded_ = recorded;
    }
    unsigned recorded() const { return recorded_; }
    int drafting_slots() const { return slots_; }

private:
    static constexpr int kBins = kMaxM - kMinM + 1;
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
        for (int i = 0; i < kBins; ++i) {
            if (!bin_[i].measured()) continue;
            const double v = bin_[i].value;
            for (int j = lo + 1; j < i; ++j) {
                ver_[j] = lo < 0 ? prior_[j] * (v / prior_[i])
                                 : bin_[lo].value + (v - bin_[lo].value) * (double)(j - lo) / (double)(i - lo);
            }
            ver_[i] = v;
            lo = i;
        }
        for (int j = lo + 1; lo >= 0 && j < kBins; ++j) ver_[j] = prior_[j] * (bin_[lo].value / prior_[lo]);
    }

    double prior_[kBins] = {};
    double ver_[kBins] = {};
    double fixed_prior_;
    unsigned recorded_ = ~0u;
    int slots_ = 0;
    bool round_done_ = false;
    MedianEma bin_[kBins];
    MedianEma fixed_;
};

// XE_DFLASH_ADAPTIVE_K=1: how many of the k_cap drafts of a step the target verifies.
//
//   E_tok(k) = 1 + sum_{j<k} prod_{d<=j} p_hat[d]       expected tokens a step emits when it verifies k drafts
//   score(k) = E_tok(k) / (fixed_ms + ver_ms(k + 1))     tokens per ms, from Qwen4VerifyCost
//   p_hat[d] = clamp(0.55 ema_acc[d] + 0.45 conf[d], 0.05, 0.98)
//
// ema_acc[d] is the accept rate at depth d given that depth d was verified: prior 0.78 worth 4 observations,
// then an EMA (0.12). The first 3 steps verify every draft. Every 64th step is a probe, alternating between
// every draft and half of them: the cost model needs two different M to learn the slope, and a policy that
// settled on one k would otherwise never measure another.
//
// The candidates are {1, 2, 3, 5, 7} plus k_cap. One whose list is not recorded yet becomes available only
// after the steps so far would have saved kRecordMs with it (rent or buy), so a short run records no more lists
// than a fixed k and a long run still moves to the better k. Probes never record one. When no candidate is
// recorded, a step has to record some list, and all of them are available. With two or more drafting slots the
// policy verifies k_cap: one list per row mix, and the drafter cannot see which mixes are recorded.
//
// Exactness. Which drafts are verified is a stopping rule: verifying depth d may depend only on what is fixed
// before draft d is drawn, i.e. history and conf[0..d], where conf[d] is top_prob_t1 of the row draft d is
// drawn from (a function of drafts 0..d-1). choose() therefore walks the candidates in order and, at k = d,
// compares stopping with the best candidate above d, taking p_hat of depths past d from history alone. Which
// candidates exist depends on history only (recorded lists and savings of earlier steps).
// Looking at draft d's own probability, or at a later row (which depends on draft d), conditions the test at
// depth d on its own draw and biases sampled output (tests/test_wave3_cpu.cpp measures both). Greedy output
// is the same for every k, as long as the verify rows are M-invariant.
class Qwen4AdaptiveK {
public:
    static constexpr int kMaxK = Qwen4VerifyCost::kMaxM - 1;  // drafts per step (block_size - 1)
    static constexpr int kWarmupSteps = 3;
    static constexpr int kProbePeriod = 64;
    static constexpr unsigned kCandidates = 0xAEu; // bit k: {1, 2, 3, 5, 7}

    Qwen4AdaptiveK() {
        for (int d = 0; d < kMaxK; ++d) ema_acc_[d] = kAccPrior;
    }

    // conf[0..k_cap-1]: top_prob_t1 of each step's selector row (propose's conf_out). Returns k in [1, k_cap].
    int choose(const float* conf, int k_cap, const Qwen4VerifyCost& cost) {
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
            for (int d = 0; d < k_cap; ++d) p[d] = blend(ema_acc_[d], ema_acc_[d]); // not reached yet: history only
            p[0] = blend(ema_acc_[0], conf[0]);
            int seen = 0; // p[0..seen] include this step's confidence
            for (unsigned m = avail & (avail - 1); m; m &= m - 1) {
                while (seen < k) { ++seen; p[seen] = blend(ema_acc_[seen], conf[seen]); }
                const double stop = score(p, k, cost);
                double cont = 0.0;
                for (unsigned a = m; a; a &= a - 1) cont = std::max(cont, score(p, std::countr_zero(a), cost));
                if (!(cont > stop)) break; // ties stop: the shorter verify
                k = std::countr_zero(m);
            }
        }

        if (!((cost.recorded() >> k) & 1u)) saved_ms_[k] = 0.0; // this step records it
        // What each unavailable candidate would have saved on this step. It only affects later steps, so every
        // confidence of this step may enter.
        if (cand & ~avail) {
            double p[kMaxK];
            for (int d = 0; d < k_cap; ++d) p[d] = blend(ema_acc_[d], conf[d]);
            const double rate = score(p, k, cost);
            for (unsigned m = cand & ~avail; m; m &= m - 1) {
                const int a = std::countr_zero(m);
                const double ms = cost.fixed_ms() + cost.ver_ms(a + 1);
                saved_ms_[a] += std::max(0.0, expected_tokens(p, a) / rate - ms);
            }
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

    double ema_acc(int d) const { return ema_acc_[d]; }

private:
    static constexpr double kAccPrior = 0.78, kAccPriorN = 4.0, kAccAlpha = 0.12;

    static unsigned upto(int k) { return ((2u << k) - 1u) & ~1u; } // bits 1..k
    static int highest(unsigned m) { return std::bit_width(m) - 1; }

    static double expected_tokens(const double* p, int k) {
        double reach = 1.0, e_tok = 1.0;
        for (int j = 0; j < k; ++j) { reach *= p[j]; e_tok += reach; }
        return e_tok;
    }
    static double score(const double* p, int k, const Qwen4VerifyCost& cost) {
        return expected_tokens(p, k) / (cost.fixed_ms() + cost.ver_ms(k + 1));
    }

    static double blend(double acc, double conf) {
        if (!(conf >= 0.0)) conf = 0.0; // NaN
        return std::clamp(0.55 * acc + 0.45 * conf, 0.05, 0.98);
    }

    double ema_acc_[kMaxK] = {};
    int n_obs_[kMaxK] = {};
    double saved_ms_[kMaxK + 1] = {}; // [k]: time k would have saved while its list was missing
    int steps_ = 0;
};

} // namespace xe2
