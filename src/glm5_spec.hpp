// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// GLM-5.3-Flash speculative decoding plan and decode driver. Host only (no Level-Zero types), so the CPU suite
// tests/test_glm5_spec_cpu.cpp runs the exact loop the engine runs against a mock target.
//
// Two drafters share one exact verify:
//   SoloSpec  the echo memory of src/solospec.hpp (host RAM, no VRAM, no kernel).
//   MTP       the layer-45 NextN block of the checkpoint (src/glm5_mtp_seq.hpp for its bookkeeping).
//
// Exactness. A draft is a function of committed history only. One target pass runs the pending token and the drafts
// after it; solospec_verify() then makes, row by row, the call serial decoding makes at that position (the argmax, or
// one sampler draw) and stops at the first row whose token is not the draft. A row past the first rejection never
// reaches pick(), so greedy output is the serial greedy output (ndiff = 0) and a sampled run emits the serial stream of
// the same seed. Which chain a round verifies, and whether it verifies one at all, is decided from history and wall
// time only.
//
// Default policy ("auto"): never worse than serial on prose. A SoloSpec chain is verified only when its first draft
// comes from evidence that the memory knows this text (a context of order >= 3, an entry the target repeated at
// least once, or the carry once its measured hit rate is >= 0.5); every drafter that gets two rounds in a row with
// no accepted draft sits out a cool-down of serial steps that doubles on every further failure.
#include "glm5_mtp_seq.hpp"
#include "solospec.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

enum class Glm5SoloMode { Off, Auto, On };

// What the command line says. mtp_* mirror --mtp-k; have_block = a sidecar was given or the checkpoint keeps layer 45.
struct Glm5SpecCli {
    bool solospec = false;        // --solospec
    bool solospec_k_set = false;  // --solospec-k was given
    int solospec_k = 0;
    bool mtp_k_set = false;       // --mtp-k was given
    int mtp_k = 0;
    bool have_block = false;
};

struct Glm5SpecPlan {
    Glm5SoloMode mode = Glm5SoloMode::Auto;
    int solo_k = 0;       // most drafts one SoloSpec round verifies (0 when SoloSpec is off)
    bool adaptive = true; // SoloSpec's cost model picks the row count
    int mtp_k = 0;        // most drafts one MTP round verifies (0 = no draft block in use)
    bool have_block = false;

    bool solo_on() const { return mode != Glm5SoloMode::Off; }
    bool conservative() const { return mode == Glm5SoloMode::Auto; }
    bool mtp_on() const { return mtp_k > 0; }
    // Speculative verify rolls the target's state back after a rejection: the engine allocates its snapshots.
    bool needs_rollback() const { return solo_on() || mtp_k > 0; }
    std::string describe() const {
        std::string s = "solospec=";
        s += mode == Glm5SoloMode::Auto ? "auto" : (mode == Glm5SoloMode::On ? "on" : "off");
        if (solo_on()) {
            s += " k=" + std::to_string(solo_k) + " adaptive=" + (adaptive ? "1" : "0");
        }
        s += mtp_k > 0 ? ", mtp=layer45 k=" + std::to_string(mtp_k) : std::string(", mtp=off");
        return s;
    }
};

namespace glm5_spec_detail {
// Strict decimal integer: optional sign, digits, nothing else (no blanks, no trailing junk).
inline bool parse_int(const char* s, long& out) {
    if (s == nullptr || s[0] == '\0') return false;
    const char* p = s;
    if (*p == '-' || *p == '+') ++p;
    if (*p == '\0') return false;
    for (const char* q = p; *q; ++q) {
        if (*q < '0' || *q > '9') return false;
    }
    if (std::strlen(p) > 9) return false;
    char* end = nullptr;
    out = std::strtol(s, &end, 10);
    return end != nullptr && *end == '\0';
}
} // namespace glm5_spec_detail

// env_mode = XE_GLM5_SOLOSPEC (auto | 0 | 1; unset or empty = auto), env_k = XE_GLM5_SOLOSPEC_K (1..15),
// env_adaptive = XE_GLM5_SOLOSPEC_ADAPTIVE_K (0 | 1, default 1). The command line wins over the environment:
// --solospec forces mode 1, --solospec-k replaces XE_GLM5_SOLOSPEC_K. Every malformed value fails closed, whether or
// not SoloSpec ends up on.
inline Glm5SpecPlan glm5_resolve_spec_plan(const Glm5SpecCli& c, const char* env_mode, const char* env_k,
                                           const char* env_adaptive) {
    Glm5SpecPlan plan;
    Glm5SoloMode env = Glm5SoloMode::Auto;
    if (env_mode != nullptr && env_mode[0] != '\0') {
        if (std::strcmp(env_mode, "auto") == 0) env = Glm5SoloMode::Auto;
        else if (std::strcmp(env_mode, "1") == 0) env = Glm5SoloMode::On;
        else if (std::strcmp(env_mode, "0") == 0) env = Glm5SoloMode::Off;
        else {
            throw std::invalid_argument(std::string("Fail-closed: XE_GLM5_SOLOSPEC must be auto, 0 or 1 (got '") +
                                        env_mode + "')");
        }
    }
    int env_k_val = 0;
    if (env_k != nullptr && env_k[0] != '\0') {
        long v = 0;
        if (!glm5_spec_detail::parse_int(env_k, v) || v < 1 || v > kSoloSpecMaxDraft) {
            throw std::invalid_argument(std::string("Fail-closed: XE_GLM5_SOLOSPEC_K must be an integer in 1..") +
                                        std::to_string(kSoloSpecMaxDraft) + " (got '" + env_k + "')");
        }
        env_k_val = (int)v;
    }
    plan.adaptive = solospec_switch("XE_GLM5_SOLOSPEC_ADAPTIVE_K", env_adaptive, true);
    if (c.solospec_k_set && (c.solospec_k < 1 || c.solospec_k > kSoloSpecMaxDraft)) {
        throw std::invalid_argument("--solospec-k must be in 1.." + std::to_string(kSoloSpecMaxDraft) + " (got " +
                                    std::to_string(c.solospec_k) + ")");
    }
    plan.mode = c.solospec ? Glm5SoloMode::On : env;
    if (c.solospec_k_set && plan.mode == Glm5SoloMode::Off) {
        throw std::invalid_argument("--solospec-k needs SoloSpec: XE_GLM5_SOLOSPEC=0 turns it off (use --solospec or "
                                    "drop the variable)");
    }
    plan.have_block = c.have_block;
    plan.mtp_k = glm5_resolve_mtp_k(c.have_block, c.mtp_k_set, c.mtp_k);
    if (plan.solo_on()) {
        plan.solo_k = c.solospec_k_set ? c.solospec_k : (env_k_val > 0 ? env_k_val : kSoloSpecDefaultDraft);
    }
    return plan;
}

// SoloSpec / MTP stay off for a request that selects tokens some other way than one argmax or one sampler draw per
// row: grammar-constrained output, a thinking budget, logprob reporting.
inline bool glm5_spec_request_ok(bool structured, bool thinking_budget, bool reports_logprobs) {
    return !structured && !thinking_budget && !reports_logprobs;
}

// The conservative gate of mode "auto": the first draft row of a SoloSpec chain must come from evidence.
//   class = 2 * order_index + (entry confirmed ? 1 : 0), orders {1, 2, 3, 4, 6, 8}; the carry has its own class.
inline bool glm5_solospec_gate(const SoloDraft& d, const SoloSpecDrafter& s) {
    if (d.tree.num_draft < 1) return false;
    const int cls = d.tag[1];
    if (cls == SoloSpecDrafter::kCarryClass) return s.hit_rate(cls) >= 0.5f;
    if (cls < 0 || cls >= SoloSpecDrafter::kClasses) return false;
    return cls >= 4 || (cls & 1) != 0;
}

// Zero-accept back-off. After `failures_` consecutive rounds without an accepted draft the drafter sits out
// `cool` rounds (`first_cool_`, then doubled on every further consecutive failure up to `max_cool_`); any
// accepted draft resets it.
class Glm5SpecBackoff {
public:
    static constexpr int kFailures = 2;
    static constexpr int kFirstCool = 8;
    static constexpr int kMaxCool = 64;
    explicit Glm5SpecBackoff(int failures = kFailures, int first_cool = kFirstCool, int max_cool = kMaxCool)
        : failures_(failures), first_cool_(first_cool), max_cool_(max_cool), next_cool_(first_cool) {}
    bool blocked() const { return cool_ > 0; }
    // One round passed while the drafter was blocked.
    void tick() {
        if (cool_ > 0) --cool_;
    }
    void on_round(int accepted) {
        if (accepted > 0) {
            fails_ = 0;
            next_cool_ = first_cool_;
            cool_ = 0;
            return;
        }
        if (++fails_ >= failures_) {
            cool_ = next_cool_;
            next_cool_ = std::min(max_cool_, next_cool_ * 2);
        }
    }
    int cool() const { return cool_; }

private:
    int failures_ = kFailures;
    int first_cool_ = kFirstCool;
    int max_cool_ = kMaxCool;
    int fails_ = 0;
    int cool_ = 0;
    int next_cool_ = kFirstCool;
};

// A drafter slot with no draft block behind it (SoloSpec-only or serial decoding).
struct Glm5NoMtp {
    int mtp_propose(const std::vector<int32_t>&, int, int, std::vector<int32_t>&) { return 0; }
};

struct Glm5SpecStats {
    long long rounds = 0;         // verify rounds (a chain of >= 1 drafts)
    long long drafted = 0;
    long long accepted = 0;
    long long verify_rows = 0;    // rows the verify passes ran (1 + drafts each)
    long long serial_steps = 0;
    long long solo_rounds = 0;    // rounds whose chain came from SoloSpec
    long long solo_drafted = 0;
    long long solo_accepted = 0;
    long long mtp_proposals = 0;  // mtp_propose calls that returned drafts
    long long mtp_rounds = 0;     // rounds that verified the MTP chain
    long long mtp_drafted = 0;    // drafts graded for the block (also when SoloSpec extended its chain)
    long long mtp_accepted = 0;
    long long gated_out = 0;      // SoloSpec chains the conservative gate dropped
    long long solo_backoff_skips = 0;
    long long mtp_backoff_skips = 0;
    long long steps() const { return rounds + serial_steps; }
};

struct Glm5SpecConfig {
    Glm5SpecPlan plan;
    int max_tokens = 0;           // stop at this many generated tokens (the first one included)
    int max_seq = 0;              // positions 0 .. max_seq - 1 exist
    int vocab = 0;
    bool greedy = true;           // true: every selection is the row's argmax and pick is never called
    const std::set<int>* eos = nullptr;
    std::function<bool()> abort;      // polled once per round; true ends the session
    std::function<double()> clock_ms; // wall clock in ms (default steady_clock); tests inject a deterministic one
    // Optional lossless Leviathan/Chen rejection sampling hooks for sampled mode (!greedy).
    std::function<int(const std::vector<int32_t>&, int, int, std::vector<int32_t>&,
                      std::vector<std::vector<int>>&, std::vector<std::vector<float>>&)> mtp_propose_dist;
    std::function<bool(const float*, int, const int*, const float*, int, int&)> verify_dist;
    // Optional zero-full-vocab-D2H fast hooks (GPU multi-row argmax for greedy; GPU top-K for sampled):
    std::function<void(const std::vector<int32_t>&, int, std::vector<int>&)> forward_argmax_rows;
    // A block drafter consumes only committed rows, including single-token backoff steps.
    std::function<void(int, int)> commit_rows;
    std::function<int(const std::vector<int32_t>&, int)> serial_sample_fast;
    std::function<void(const std::vector<int32_t>&)> before_single;
    std::function<void(const std::vector<int32_t>&, int, const int*, int,
                       const std::vector<std::vector<int>>&, const std::vector<std::vector<float>>&,
                       int& out_acc, int& out_bonus)> verify_dist_fast;
    Glm5SpecBackoff mtp_backoff{5, 4, 32};  // copied per decode, independent of the SoloSpec gate
};

namespace glm5_spec_detail {
// First-max-wins argmax with no isfinite filter: the call Glm5NextModel::finish_logits makes.
inline int argmax_row(const float* row, int vocab) {
    float bv = -std::numeric_limits<float>::infinity();
    int sel = 0;
    for (int v = 0; v < vocab; ++v) {
        if (row[v] > bv) {
            bv = row[v];
            sel = v;
        }
    }
    return sel;
}
inline double steady_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
} // namespace glm5_spec_detail

// The whole decode after the prefill. gen holds the first generated token on entry (already selected and emitted by
// the caller, hit_eos set if it ended the stream); first_argmax is the target's argmax on the prompt's last row.
// Target:  int forward(const std::vector<int32_t>& tokens, int pos, std::vector<float>* logits, bool all_logits)
//          void rollback(int keep_pos)
// Mtp:     int mtp_propose(const std::vector<int32_t>& hist, int pos, int k, std::vector<int32_t>& out)
// Pick:    int pick(const float* row)        one selection, sampled mode only
// Emit:    void emit(int token, bool& hit_eos)
template <class Target, class Mtp, class Pick, class Emit>
Glm5SpecStats glm5_spec_decode(Target& target, Mtp& mtp, Pick&& pick, Emit&& emit, const Glm5SpecConfig& cfg,
                               const std::vector<int>& prompt, std::vector<int>& gen, bool& hit_eos,
                               int first_argmax) {
    const Glm5SpecPlan& plan = cfg.plan;
    const int n_prompt = (int)prompt.size();
    if (n_prompt < 1 || gen.size() != 1) throw std::logic_error("glm5 spec: decode starts after the first token");
    if (cfg.vocab < 1 || cfg.max_seq <= n_prompt) throw std::logic_error("glm5 spec: bad vocab / max_seq");
    static const std::set<int> kNoEos;
    const std::set<int>& eos = cfg.eos ? *cfg.eos : kNoEos;
    const auto now_ms = [&]() { return cfg.clock_ms ? cfg.clock_ms() : glm5_spec_detail::steady_ms(); };
    const int vocab = cfg.vocab;

    Glm5SpecStats st;
    std::optional<SoloSpecDrafter> solo;
    if (plan.solo_on()) {
        solo.emplace(plan.solo_k, plan.adaptive, !cfg.greedy);
        solo->ingest_prompt(prompt.data(), n_prompt);
        solo->observe_step(first_argmax, gen[0]);
    }
    // Neural layer-45 MTP at T=1.0 naturally sees occasional 2-round zero-accept streaks even at 60% acceptance;
    // require 5 consecutive zero-accept rounds before cooling off so a healthy drafter stays active while a
    // broken 0% drafter still backs off promptly.
    Glm5SpecBackoff solo_bo;
    auto mtp_bo = cfg.mtp_backoff;

    std::vector<int32_t> hist(prompt.begin(), prompt.end());  // committed tokens 0..pos, the pending token last
    hist.push_back(gen[0]);
    int tok = gen[0];
    int pos = n_prompt;
    std::vector<float> logits, vlogits;
    std::vector<int32_t> vtoks, m;
    std::vector<std::vector<int>> m_q_ids;
    std::vector<std::vector<float>> m_q_probs;
    std::vector<int> row_argmax;

    while (!hit_eos && (int)gen.size() < cfg.max_tokens && pos < cfg.max_seq) {
        if (cfg.abort && cfg.abort()) {
            hit_eos = true;
            break;
        }
        if (solo && solo->generated() != (long long)gen.size())
            throw std::logic_error("glm5 spec: SoloSpec context is out of step with the session");
        if ((int)hist.size() != pos + 1) throw std::logic_error("glm5 spec: history is out of step with the position");
        const int remaining = cfg.max_tokens - (int)gen.size();
        const int cap = std::min({remaining - 1, cfg.max_seq - pos - 1, kSoloSpecMaxDraft});

        SoloDraft sd;
        bool have_solo = false;
        int solo_len = 0;
        if (solo && cap >= 1) {
            if (solo_bo.blocked()) {
                ++st.solo_backoff_skips;
                solo_bo.tick();
            } else {
                sd = solo->propose(std::min(cap, plan.solo_k));
                solo_len = sd.tree.num_draft;
                if (solo_len > 0) {
                    if (!plan.conservative() || glm5_solospec_gate(sd, *solo)) have_solo = true;
                    else ++st.gated_out;
                }
            }
        }

        m.clear();
        m_q_ids.clear();
        m_q_probs.clear();
        double mtp_ms = 0.0;
        if (plan.mtp_on() && cap >= 1) {
            if (mtp_bo.blocked()) {
                ++st.mtp_backoff_skips;
                mtp_bo.tick();
            } else if (!(have_solo && solo_len >= 4 && solo_len > plan.mtp_k)) {
                const int k_req = std::min(plan.mtp_k, cap);
                const double t0 = now_ms();
                const int got = (!cfg.greedy && cfg.mtp_propose_dist && cfg.verify_dist)
                    ? cfg.mtp_propose_dist(hist, pos, k_req, m, m_q_ids, m_q_probs)
                    : mtp.mtp_propose(hist, pos, k_req, m);
                mtp_ms = now_ms() - t0;
                if (got < 0 || got > k_req || (int)m.size() != got)
                    throw std::logic_error("glm5 spec: mtp_propose broke its contract");
                if (got > 0) ++st.mtp_proposals;
            }
        }

        // The chain this round verifies.
        const int* drafts = nullptr;
        int k = 0;
        bool use_solo = false;
        if (have_solo && m.empty()) {
            use_solo = true;
        } else if (!m.empty()) {
            // A SoloSpec chain that repeats the whole MTP chain and runs past it extends its tail.
            use_solo = have_solo && solo_len >= 3 && solo_len > (int)m.size() &&
                       std::equal(m.begin(), m.end(), sd.tree.tokens.begin() + 1);
        }
        if (use_solo) {
            drafts = sd.tree.tokens.data() + 1;
            k = solo_len;
        } else if (!m.empty()) {
            drafts = m.data();
            k = (int)m.size();
        }

        if (k == 0) {
            // A skipped proposal or the last token can still owe the draft
            // model a committed hidden tail. The next forward overwrites it.
            if (cfg.before_single) cfg.before_single(hist);
            const bool want = !cfg.greedy;
            vtoks.assign(1, (int32_t)tok);
            const double t0 = now_ms();
            int argmax = 0;
            int emitted = 0;
            if (want && !solo && cfg.serial_sample_fast) {
                emitted = cfg.serial_sample_fast(vtoks, pos);
                argmax = emitted;
            } else {
                argmax = target.forward(vtoks, pos, want ? &logits : nullptr, false);
                emitted = argmax;
                if (want) {
                    if ((int)logits.size() < vocab) throw std::logic_error("glm5 spec: forward returned a short logits row");
                    emitted = pick((const float*)logits.data());
                }
            }
            const double ms = now_ms() - t0;
            if (solo) {
                solo->observe_step(argmax, emitted);
                solo->observe_ms(1, ms);
            }
            if (cfg.commit_rows) cfg.commit_rows(pos, 1);
            ++pos;
            tok = emitted;
            gen.push_back(emitted);
            hist.push_back(emitted);
            ++st.serial_steps;
            emit(emitted, hit_eos);
            continue;
        }

        vtoks.resize((size_t)k + 1);
        vtoks[0] = (int32_t)tok;
        for (int d = 0; d < k; ++d) vtoks[(size_t)d + 1] = (int32_t)drafts[d];
        const double v0 = now_ms();
        int acc = 0;
        int bonus = 0;
        const bool use_dist_verify = !cfg.greedy && !use_solo && cfg.verify_dist &&
                                     (int)m_q_ids.size() == k && (int)m_q_probs.size() == k;
        double verify_ms = 0.0;
        if (cfg.greedy && !solo && cfg.forward_argmax_rows) {
            cfg.forward_argmax_rows(vtoks, pos, row_argmax);
            verify_ms = now_ms() - v0;
            const SoloVerdict verdict = solospec_verify(
                drafts, k, [&](int i) { return row_argmax[(size_t)i]; }, eos);
            acc = verdict.accepted;
            bonus = verdict.bonus;
        } else if (use_dist_verify && !solo && cfg.verify_dist_fast) {
            cfg.verify_dist_fast(vtoks, pos, drafts, k, m_q_ids, m_q_probs, acc, bonus);
            verify_ms = now_ms() - v0;
        } else {
            target.forward(vtoks, pos, &vlogits, true);
            verify_ms = now_ms() - v0;
            if (vlogits.size() < (size_t)(k + 1) * (size_t)vocab)
                throw std::logic_error("glm5 spec: verify returned fewer than 1 + k logits rows");
            if (cfg.greedy || solo) {
                row_argmax.resize((size_t)k + 1);
                for (int i = 0; i <= k; ++i)
                    row_argmax[(size_t)i] = glm5_spec_detail::argmax_row(vlogits.data() + (size_t)i * (size_t)vocab, vocab);
            }
            if (use_dist_verify) {
                bool rejected = false;
                for (int d = 0; d < k; ++d) {
                    const float* row = vlogits.data() + (size_t)d * (size_t)vocab;
                    int repl = 0;
                    if (cfg.verify_dist(row, drafts[d], m_q_ids[(size_t)d].data(), m_q_probs[(size_t)d].data(),
                                        (int)m_q_ids[(size_t)d].size(), repl)) {
                        if (eos.count(drafts[d])) {
                            bonus = drafts[d];
                            rejected = true;
                            break;
                        }
                        ++acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) bonus = (int)pick((const float*)(vlogits.data() + (size_t)k * (size_t)vocab));
            } else {
                const SoloVerdict verdict = solospec_verify(
                    drafts, k,
                    [&](int i) {
                        if (cfg.greedy) return row_argmax[(size_t)i];
                        return (int)pick((const float*)(vlogits.data() + (size_t)i * (size_t)vocab));
                    },
                    eos);
                acc = verdict.accepted;
                bonus = verdict.bonus;
            }
        }

        // Emit the accepted drafts, then the bonus. Only emitted tokens advance the stream.
        int emitted = 0;
        for (int d = 0; d <= acc && (int)gen.size() < cfg.max_tokens; ++d) {
            const int t = d < acc ? drafts[d] : bonus;
            gen.push_back(t);
            hist.push_back(t);
            ++emitted;
            emit(t, hit_eos);
            if (hit_eos) break;
        }
        if (emitted < 1) throw std::logic_error("glm5 spec: a verify round emitted nothing");
        const int next_pos = pos + emitted;
        tok = gen.back();
        if (next_pos < pos + k + 1) target.rollback(next_pos);
        if (cfg.commit_rows) cfg.commit_rows(pos, emitted);
        pos = next_pos;

        if (solo) {
            const SoloDraft chain = use_solo ? sd : SoloSpecDrafter::foreign_chain(drafts, k);
            solo->observe_chain(chain, row_argmax.data(), acc, bonus, false);
            solo->observe_ms(1 + k, verify_ms);
            if (!use_solo) solo->observe_alt(emitted, mtp_ms + verify_ms);
        }
        // Never count verified drafts that were rolled back past an early stop (non-EOS stop, client abort, max_tokens).
        const int committed_acc = std::min(acc, emitted);
        ++st.rounds;
        st.drafted += k;
        st.accepted += committed_acc;
        st.verify_rows += 1 + k;
        if (use_solo) {
            ++st.solo_rounds;
            st.solo_drafted += k;
            st.solo_accepted += committed_acc;
            solo_bo.on_round(committed_acc);
        } else {
            ++st.mtp_rounds;
        }
        if (!m.empty()) {
            const int graded = std::min(committed_acc, (int)m.size());
            st.mtp_drafted += (long long)m.size();
            st.mtp_accepted += graded;
            mtp_bo.on_round(graded);
        }
    }
    return st;
}

// "[solospec] ..." and "[mtp] ..." summary lines of the [decode] block.
inline std::string glm5_spec_summary(const Glm5SpecPlan& plan, const Glm5SpecStats& st, const std::string& mtp_stats) {
    std::string out;
    char buf[256];
    if (plan.solo_on() && st.solo_rounds > 0) {
        std::snprintf(buf, sizeof buf, "[solospec] rounds=%lld drafted=%lld accepted=%lld accept_rate=%.1f%%\n",
                      st.solo_rounds, st.solo_drafted, st.solo_accepted,
                      st.solo_drafted > 0 ? 100.0 * (double)st.solo_accepted / (double)st.solo_drafted : 0.0);
        out += buf;
    }
    if (plan.mtp_on()) {
        std::snprintf(buf, sizeof buf, "[mtp] k=%d rounds=%lld drafted=%lld accepted=%lld accept_rate=%.1f%%", plan.mtp_k,
                      st.mtp_rounds, st.mtp_drafted, st.mtp_accepted,
                      st.mtp_drafted > 0 ? 100.0 * (double)st.mtp_accepted / (double)st.mtp_drafted : 0.0);
        out += buf;
        if (!mtp_stats.empty()) out += " " + mtp_stats;
        out += "\n";
    }
    return out;
}

} // namespace xe2
