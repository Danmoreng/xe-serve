// SPDX-License-Identifier: Apache-2.0

#pragma once

// Shared scheduler state, job types, concepts, and COW RAM prefix/parking helpers for Muse unified batching.
#include "spec_adaptive_backoff.hpp"
#include "exl3_dense_prefill_plan.hpp"
#include "http_server.hpp"
#include "lineage_prefix_cache.hpp"
#include "muse_batch_vision.hpp"
#include "muse_glimmer_model.hpp"
#include "muse_ram_cache.hpp"
#include "muse_spec_policy.hpp"
#include "muse_verify_cost.hpp" // MuseVerifyCost: runtime-sized cost model (XE_MUSE_JOINT_ADMIT)
#include "qwen4_adaptive_k.hpp" // Qwen4AdaptiveK + Qwen4VerifyCost (XE_MUSE_ADAPTIVE_K)
#include "env_flag.hpp" // env_flag_on / env_double / env_str (XE_MUSE_ADAPTIVE_K knobs)
#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <concepts>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <thread>
#include <utility>

namespace xe2::muse_batch {
using namespace std;
using Clock = chrono::steady_clock;
using Model = MuseGlimmerModel;
static inline double since(Clock::time_point t) { return chrono::duration<double, milli>(Clock::now() - t).count(); }

// Yield to active decoders halfway through a large prefill. Keep the
// original chunk boundaries even if the other client leaves mid-chunk.
// Both halves must stay above the FP16 strip dispatch threshold.
inline int prefill_rows(int limit, int pos, int remaining, bool decoding) {
    const int rows = min(limit - pos % limit, remaining);
    if (decoding && limit >= 4096 && rows >= 2048 + kExl3DpMinRowsFp16)
        return 2048;
    return rows;
}

inline bool strict_prefix_replay_enabled() {
    return env_flag_on("XE_MUSE_STRICT_PREFIX_REPLAY");
}

// Unified prefill segment planner shared by single-slot and continuous-batching Muse paths.
// By default (strict_replay == false), segments align on the 1-3 LineageBreakpoints
// (system_pos, history_think_pos, pre_think_pos) so cold prefill matches across single-slot,
// batch, cache-on, and cache-off modes without slicing cold turns into 16-token decode chunks
// or rejecting live KV hits after >128-token assistant replies.
// When strict_replay == true (diagnostic XE_MUSE_STRICT_PREFIX_REPLAY=1), short assistant turns
// (<= 128 tok) replay in 16-token decode chunks and >128-token turns disallow mid-turn resume
// via can_resume() so warm live KV matches cold bulk prefill bit-for-bit.
struct PrefillPlan {
    LineageBreakpoints bp{};
    vector<int> ends;
    vector<pair<int, int>> bulk_replies;

    bool can_resume(int len) const {
        for (auto [start, end] : bulk_replies)
            if (start < len && len <= end) return false;
        return true;
    }
    bool checkpoint(int pos) const {
        return pos > 0 && (pos == bp.system_pos || pos == bp.history_think_pos || pos == bp.pre_think_pos);
    }
    int next_checkpoint(int pos) const {
        int best = 0;
        for (int end : {bp.system_pos, bp.history_think_pos, bp.pre_think_pos}) {
            if (end > pos && (best == 0 || end < best)) best = end;
        }
        return best;
    }
};

inline PrefillPlan plan_prefill(const vector<int>& ids, int system, int start_id, int assistant_id,
                                bool strict_replay = false) {
    PrefillPlan plan;
    plan.bp = plan_lineage_breakpoints(ids, 0, system, start_id, /*allow_checkpoints=*/true);
    const int n = int(ids.size());
    if (strict_replay && assistant_id >= 0 && start_id >= 0) {
        for (int i = 0; i + 1 < n; ) {
            if (ids[i] != start_id || ids[i + 1] != assistant_id) {
                ++i;
                continue;
            }
            // Reasoning, commentary, tool calls and the final reply can all
            // belong to one generation. A hit in the last part includes the rest.
            const int start = i;
            if (start > 0) plan.ends.push_back(start);
            ++i;
            while (i < n && (ids[i] != start_id || (i + 1 < n && ids[i + 1] == assistant_id))) ++i;
            constexpr int max_replay = 128; // bound the cost to eight decode-sized chunks
            if (i - start > max_replay) {
                plan.bulk_replies.emplace_back(start, i);
            } else {
                for (int p = start + 16; p < i; p += 16) plan.ends.push_back(p);
            }
            if (i < n) plan.ends.push_back(i);
        }
    }
    // Explicit cache_control may put the system boundary after earlier replies.
    const auto& bp = plan.bp;
    for (int end : {bp.system_pos, bp.history_think_pos, bp.pre_think_pos}) {
        if (end <= 0) continue;
        auto at = lower_bound(plan.ends.begin(), plan.ends.end(), end);
        if (at == plan.ends.end() || *at != end) plan.ends.insert(at, end);
    }
    return plan;
}

inline int env_k(const char* nm, int dflt) {
    const char* s = getenv(nm);
    return (s && s[0]) ? max(0, atoi(s)) : dflt;
}

// Longest draft of the adaptive mode: 7, or more if XE_MUSE_C1_K / XE_MUSE_C2_K ask for it.
inline int adaptive_draft_ceiling() {
    return clamp(max(env_k("XE_MUSE_C1_K", 7), env_k("XE_MUSE_C2_K", 7)), 7, 15);
}


// XE_MUSE_ADAPTIVE_K=1: the adaptive-K stopping rule (Qwen4AdaptiveK) chooses how many
// of the k_cap drafts each step verifies, from the drafter's own per-step confidence
// (top_prob_t1) and a machine-level verify-cost model (Qwen4VerifyCost). Off by default;
// the static depth() caps apply unchanged when off.
inline bool muse_adaptive_k_enabled() {
    return env_flag_on("XE_MUSE_ADAPTIVE_K");
}
// XE_MUSE_JOINT_ADMIT=1: joint admission (Option C). Requires XE_MUSE_ADAPTIVE_K=1.
// Instead of each slot choosing its depth independently (which bypasses the policy at
// C>1 — choose() returns k_cap whenever drafting_slots() > 1), one batched decision
// (Qwen4AdaptiveK::choose_joint) prices every slot's marginal depth against the shared
// batched-verify cost and admits the ratio-optimal allocation. Off by default so the
// per-slot policy stays the A/B reference.
inline bool muse_joint_admit_enabled() {
    return env_flag_on("XE_MUSE_JOINT_ADMIT");
}
// XE_MUSE_ADAPTIVE_K_TELEMETRY: per-step adaptive-K diagnostic. Off by default while
// adaptive-K is being validated; once it is a proven win this becomes on-by-default for
// any Muse run with XE_MUSE_ADAPTIVE_K=1 (see the follow-up gate). The worker appends one
// CSV line per (step, slot): step,slot,k,accepted,m_ver,then per-position "conf:accepted"
// pairs. Used to measure the conf->acceptance correlation directly and to validate the
// joint-admission policy against the per-slot one.
//
// Two env vars, kept separate so "is it on" is never confused with "where does it go":
//   XE_MUSE_ADAPTIVE_K_TELEMETRY=1   enable (any value other than unset/empty/"0")
//   XE_MUSE_ADAPTIVE_K_TELEMETRY_FILE=<path>   override the output path
// Default path is muse_adaptive_k_telemetry.csv in the current working
// directory. Returns nullptr when telemetry is off.
inline const char* muse_adaptive_k_telemetry_path() {
    if (!env_flag_on("XE_MUSE_ADAPTIVE_K_TELEMETRY")) return nullptr; // unset/empty/"0": off
    if (const char* f = env_str("XE_MUSE_ADAPTIVE_K_TELEMETRY_FILE")) return f; // explicit path
    return "muse_adaptive_k_telemetry.csv";       // default: cwd-relative
}

// XE_MUSE_ADAPTIVE_K: machine-level verify-cost model + per-step adaptive-K
// policy, plus the opt-in telemetry sink. Owned by the single GPU worker
// thread; read by depth() on that same thread.
struct AdaptiveKState {
    bool adaptive_k = false;
    bool joint_admit = false;
    MuseVerifyCost verify_cost;
    MuseAdaptiveK adaptive_policy;
    FILE* telemetry = nullptr;
    uint64_t telemetry_step = 0;

    AdaptiveKState(int n_slots, int K) : verify_cost(2, max(16, n_slots * (K + 1))) {
        adaptive_k = muse_adaptive_k_enabled();
        // XE_MUSE_JOINT_ADMIT=1 (requires adaptive_k): one batched ratio-optimal
        // depth decision across all slots per step (choose_joint) instead of the
        // per-slot choose() (which is bypassed at C>1). The cost model is
        // runtime-sized to the deployment's max M so its observe() keeps the
        // C=4 samples (m_ver up to n_slots*(K+1)) the shared model drops.
        joint_admit = adaptive_k && muse_joint_admit_enabled();
        // Confidence-handling levers (Muse-only; both default to the validated
        // behaviour):
        //   XE_MUSE_ADAPTIVE_K_CONF_W=<0..1>  down-weight self-confidence in the
        //                                     blend (default 0.45)
        //   XE_MUSE_ADAPTIVE_K_CALIB=1        conservative logistic recalibration
        //                                     of conf (default off)
        // Applied once at construction; the policy is owned by this worker thread.
        // env_double/env_flag_on fail closed on malformed values (startup error),
        // matching the rest of the XE_* tuning surface.
        adaptive_policy.set_conf_weight(env_double("XE_MUSE_ADAPTIVE_K_CONF_W", 0.45, 0.0, 1.0));
        adaptive_policy.set_calibrate(env_flag_on("XE_MUSE_ADAPTIVE_K_CALIB"));
        // XE_MUSE_ADAPTIVE_K_TELEMETRY: opt-in per-step diagnostic. Owned by the
        // GPU worker thread (the only writer). nullptr when telemetry is off, so
        // the hot path pays one null check per step and nothing else.
        const char* const telemetry_path = muse_adaptive_k_telemetry_path();
        if (telemetry_path != nullptr) {
            telemetry = fopen(telemetry_path, "a");
            if (telemetry != nullptr) {
                fprintf(telemetry, "# step,slot,k,accepted,m_ver,conf_accepted_pairs\n");
                fflush(telemetry); // line-buffered visibility: analysis reads this live
            }
        }
    }

    // XE_MUSE_ADAPTIVE_K_TELEMETRY: one CSV line per (step, slot). conf[]
    // holds this step's per-position selector confidence (refilled by the
    // selector walk during propose_batch); accepted is the verify result.
    // Positions 0..accepted-1 were accepted, accepted..k-1 rejected.
    // conf is only populated when adaptive_k is on (Proposal::conf is
    // passed only then), so telemetry alone reports 0.0000 per position.
    void write_telemetry(int slot, int k, int accepted, size_t m_ver,
                         const vector<float>& conf) {
        if (telemetry == nullptr || k <= 0) return;
        fprintf(telemetry, "%llu,%d,%d,%d,%d,",
                (unsigned long long)telemetry_step, slot, k, accepted, (int)m_ver);
        for (int d = 0; d < k; ++d)
            fprintf(telemetry, "%s%.4f:%d", d ? ";" : "",
                    adaptive_k && (size_t)d < conf.size() ? (double)conf[(size_t)d] : 0.0,
                    d < accepted ? 1 : 0);
        fputc('\n', telemetry);
        fflush(telemetry); // line-buffered visibility: analysis reads this live
    }

    void on_verified(int slot, int k, int accepted, size_t m_ver, const vector<float>& conf) {
        if (adaptive_k) {
            if (joint_admit) adaptive_policy.observe_full(k, accepted);
            else adaptive_policy.observe(k, accepted);
        }
        write_telemetry(slot, k, accepted, m_ver, conf);
    }

    // XE_MUSE_ADAPTIVE_K: override the static cap with the exact stopping
    // rule. conf[] is the PREVIOUS step's confidence (history-only, so the
    // rule stays exact); the selector walk refills j.conf via Proposal::conf
    // for the next step. Depth adapts WITHIN [1, K], never above the ceiling.
    // Skipped on the spec-copy path: the copy depth is the policy's own.
    int choose_depth(int k, int rem_cap, bool backoff_blocked, const vector<float>& conf,
                     int K, const vector<int>& joint_k, size_t di) {
        if (!adaptive_k) return k;
        if (!joint_k.empty()) {
            // Joint admission already budgets total rows <= 64 across all decoding slots;
            // still clamp to remaining max_tokens and respect backoff so we never over-draft.
            if (rem_cap <= 0 || backoff_blocked) return 0;
            return min(joint_k[di], rem_cap);
        }
        if (k <= 0) return k;
        verify_cost.note_submit();
        return min(k, adaptive_policy.choose(conf, min(K, k), verify_cost));
    }

    // Time one verify forward so the cost model can learn the real
    // verify-vs-rows curve on this machine (the TP4 "lower n is faster"
    // effect is exactly what this measures). The fixed part (draft +
    // commit + ingest) is the step minus verify; the cost model separates
    // them so the policy prices marginal rows. Close the round: the next
    // note_submit() resets slots_ to 1. Without this, slots_ grows every
    // step and choose() bails to k_cap forever (drafting_slots() > 1). The
    // Muse verify is a single batched forward with no per-M
    // command-list recording, so recorded() stays all-ones (~0u).
    template<class F>
    void time_verify(F&& forward, size_t m_ver) {
        if (!adaptive_k || m_ver == 0) { forward(); return; }
        const auto t0 = Clock::now();
        forward();
        const double step_ms = since(t0);
        verify_cost.observe((int)m_ver, step_ms * 0.8, step_ms * 0.2);
        verify_cost.note_finish(~0u);
    }

    ~AdaptiveKState() {
        if (telemetry != nullptr) fclose(telemetry);
    }
    AdaptiveKState(const AdaptiveKState&) = delete;
    AdaptiveKState& operator=(const AdaptiveKState&) = delete;
};

// XE_MUSE_JOINT_ADMIT: one batched depth decision across all decoding slots.
// Collected before the per-slot loop; each slot's k then comes from the joint
// allocation instead of the per-slot choose() (bypassed at C>1). Empty when
// joint admission is off, so the per-slot path below is unchanged.
template<class JobPtr>
inline vector<int> joint_admission_k(AdaptiveKState& state, const vector<JobPtr>& slots,
                                     const vector<int>& decoding, int K) {
    vector<int> joint_k;
    if (!state.joint_admit || decoding.empty()) return joint_k;
    std::vector<std::span<const float>> confs;
    confs.reserve(decoding.size());
    for (int i : decoding) confs.emplace_back(slots[size_t(i)]->conf);
    state.verify_cost.note_submit(); // one round = the whole batched step
    joint_k = state.adaptive_policy.choose_joint(confs, K, state.verify_cost);
    return joint_k;
}
struct Job {
    const GenerateRequest &req;
    mutex output_mu;
    condition_variable output_ready;
    deque<int> tokens;
    PromptProgressSlot progress;
    atomic<bool> cancelled{false};
    bool finished = false;
    void publish_progress(int processed, int64_t elapsed_ms) {
        if (!req.on_prompt_progress) return;
        bool notify = false;
        {
            lock_guard lock(output_mu);
            notify = progress.publish_locked({(int)req.prompt_ids.size(), stats.cached_tokens, processed, elapsed_ms});
        }
        if (notify) output_ready.notify_one();
    }
    // Give each consumer its own diagnostic. Do not rethrow a single
    // worker exception concurrently on all client threads.
    array<char, 512> error{};
    // A slow client can buffer at most 64 tokens before the scheduler skips it.
    bool writable() {
        lock_guard lock(output_mu);
        return tokens.size() <= 56;
    }
    void finish(const char* message = nullptr) {
        // Cancellation and worker failures may terminate before the last chunk.
        if (req.muse_vision) req.muse_vision->release();
        {
            lock_guard lock(output_mu);
            finished = true;
            if (message)
                snprintf(error.data(), error.size(), "%s", *message ? message : "Muse worker failed");
        }
        output_ready.notify_one();
    }
    // No type erasure or heap allocation for the callback after queue admission.
    // The GPU worker borrows req until finish() and consume must wait for it.
    template<class QueueEvent>
    GenerateStats consume(TokenCallback emit, QueueEvent&& queue_event) {
        exception_ptr failure;
        int observed = 0;
        bool stopped = false;
        bool notified = false;
        unique_lock lock(output_mu);
        while (true) {
            if (!progress.pending && tokens.empty() && finished)
                break;
            if (!progress.pending && tokens.empty()) {
                auto ready = [&] { return progress.pending || !tokens.empty() || finished; };
                if (req.abort_probe) {
                    output_ready.wait_for(lock, chrono::milliseconds(100), ready);
                } else {
                    output_ready.wait(lock, ready);
                }
            }
            if (!progress.pending && tokens.empty() && finished)
                break;
            PromptProgress prog{};
            const bool has_prog = progress.take_locked(prog);
            const bool has = !has_prog && !tokens.empty();
            int t = has ? tokens.front() : 0;
            if (has)
                tokens.pop_front();
            const bool resumed = has && tokens.size() == 56;
            lock.unlock();
            if (resumed) queue_event(false);
            try {
                if (!cancelled && !stopped) {
                    if (has_prog) {
                        if (req.on_prompt_progress && !req.on_prompt_progress(prog))
                            cancelled = true;
                    } else if (has) {
                        ++observed;
                        if (req.on_generated_token) req.on_generated_token();
                        if (t < 0)
                            stopped = true;
                        else if (!emit(t, nullptr))
                            cancelled = true;
                    } else if (req.abort_probe && req.abort_probe())
                        cancelled = true;
                }
            } catch (...) {
                failure = current_exception();
                cancelled = true;
            }
            // The queue and the worker own mutually exclusive completion rights.
            // Never take the queue lock while holding output_mu.
            if (cancelled && !notified) {
                notified = true;
                queue_event(true);
            }
            lock.lock();
        }
        if (failure)
            rethrow_exception(failure);
        if (error[0])
            throw runtime_error(error.data());
        // EOS counts as a generated token under the server contract.
        if (stopped || (cancelled && observed < req.max_tokens)) stats.finish_reason = "stop";
        stats.completion_tokens = observed;
        return stats;
    }
    GenerateStats stats;
    Sampler sampler;
    vector<int32_t> drafts;
    vector<vector<int>> ids;
    vector<vector<float>> probs;
    // XE_MUSE_ADAPTIVE_K: per-step drafter confidence (top_prob_t1 of each scored
    // row), written by the selector walk via Proposal::conf and consumed by the
    // adaptive-K stopping rule. Empty when adaptive-K is off.
    vector<float> conf;
    static SpecBackoffConfig config(int depth) {
        if (depth >= 4) return break_even_backoff_config(depth, 0.35);
        return SpecAdaptiveBackoff::default_config();
    }
    SpecAdaptiveBackoff backoff;
    MuseSpecPolicy spec_policy;
    bool spec_policy_on = false;
    bool spec_copy_active = false;
    int pressure = 0;
    bool reduced = false;
    bool started = false;
    bool pc_checked = false;
    bool pc_active = false;
    bool save_checkpoints = false;
    int segment_start = 0;
    bool prefill_done = false;
    LineageBreakpoints bp{};
    PrefillPlan plan;
    vector<int> committed_tokens;
    vector<MuseImageTag> image_tags;
    shared_ptr<const MuseSlotSnapshot> cache_donor;
    int cache_donor_len = 0;
    shared_ptr<MuseSlotSnapshot> parked_snap;
    int slice_tokens = 0;
    Clock::time_point slice_start{};
    bool encoding() const { return req.muse_vision && req.muse_vision->pending(); }
    // Hint for scheduling only. The prefix cache still validates the actual restore.
    int admission_reuse = 0;
    int next = 0, pos = 0;
    Clock::time_point start, decode;
    Job(const GenerateRequest &r, int k)
        : req(r), sampler(r.sampling, r.prompt_ids), backoff(config(k)),
          spec_policy(max(1, k)), spec_policy_on(k > 0 && MuseSpecPolicy::env_enabled()) {
        if (r.muse_vision) image_tags = r.muse_vision->image_tags;
        if (spec_policy_on && !r.prompt_ids.empty()) {
            spec_policy.observe(r.prompt_ids.data(), r.prompt_ids.size());
        }
    }
    int depth(int active, int K, bool adaptive) const {
        if (K <= 0) return 0;
        int cap = K;
        if (adaptive) {
            const int max_row_k = max(0, (64 / max(1, active)) - 1);
            static const int c1_k  = env_k("XE_MUSE_C1_K", 7);
            static const int c2_k  = env_k("XE_MUSE_C2_K", 7);
            static const int c4_k  = env_k("XE_MUSE_C4_K", 3);
            static const int c8_k  = env_k("XE_MUSE_C8_K", 1);
            static const int c16_k = env_k("XE_MUSE_C16_K", 0);
            int want = K;
            if (active == 1) want = min(K, c1_k);
            else if (active == 2) want = min(K, c2_k);
            else if (active == 3) want = min(K, 4);
            else if (active == 4) want = min(K, c4_k);
            else if (active <= 6) want = max(min(K, (16 / active) - 1), min(K, c8_k));
            else if (active <= 8) want = min(K, c8_k);
            else want = min(K, c16_k);
            cap = (reduced && active > 1) ? min(want, 3) : want;
            cap = min(cap, max_row_k);
        } else if (active * (cap + 1) > 64) {
            cap = max(0, (64 / active) - 1);
        }
        return backoff.choose_k(min(cap, req.max_tokens - stats.completion_tokens - 1));
    }
    void observe(int k, int accepted) {
        if (k <= 0)
            return;
        backoff.on_round(k, accepted);
        pressure = clamp(pressure + (accepted == 0 ? 2 : accepted >= 2 ? -2 : -1), 0, 8);
        if (pressure >= 6)
            reduced = true;
        if (pressure == 0)
            reduced = false;
    }
};

// Presence, frequency and repetition penalties the scheduler can apply: the top-64 list of the raw row
// usually proves the penalized decision (PenalizedTopK). Logit bias may raise an unlisted token.
inline bool penalties_supported(const SamplingParams& p) {
    return !p.has_penalties() || PenalizedTopK::eligible(p);
}

// Target decisions for one row of the last forward or prefill call. `row` is its index in that call.
// With penalties, a row the top-64 list cannot prove is read back in full.
template<class Device>
struct TargetRows {
    Device& model;
    const vector<MuseGlimmerTopKRow>& rows;
    vector<float> full{};

    int sample(Job& j, int row) {
        const auto& r = rows.at(size_t(row));
        const auto& sp = j.req.sampling;
        if (!sp.has_penalties()) return j.sampler.sample_from_topk(r.val, r.idx, r.count, sp);
        int tok = 0;
        if (!j.sampler.sample_penalized_topk(r.val, r.idx, r.count, r.tail_bound, sp, tok)) {
            model.read_last_logits_row(row, full);
            tok = j.sampler.sample_one(full.data(), int(full.size()), sp);
        }
        return tok;
    }
    // Draft `d` of the job against `row`. On rejection `bonus` holds the replacement token.
    bool verify(Job& j, int row, int d, int& bonus) {
        const auto& r = rows.at(size_t(row));
        const auto& sp = j.req.sampling;
        const int draft = j.drafts.at(size_t(d));
        if (sp.temperature <= 0) { // greedy, with or without penalties: the draft must be the argmax
            const int want = sp.has_penalties() ? sample(j, row) : r.idx[0];
            if (want == draft) return true;
            bonus = want;
            return false;
        }
        const auto& q_ids = j.ids.at(size_t(d));
        const auto& q = j.probs.at(size_t(d));
        if (!sp.has_penalties())
            return j.sampler.verify_draft_token_dist_topk(r.val, r.idx, r.count, draft, q_ids.data(), q.data(),
                                                          int(q_ids.size()), sp, bonus);
        bool ok = false;
        if (!j.sampler.verify_penalized_topk(r.val, r.idx, r.count, r.tail_bound, draft, q_ids.data(), q.data(),
                                             int(q_ids.size()), sp, ok, bonus)) {
            model.read_last_logits_row(row, full);
            ok = j.sampler.verify_draft_token_dist(full.data(), int(full.size()), draft, q_ids.data(), q.data(),
                                                   int(q_ids.size()), sp, bonus);
        }
        return ok;
    }
};

// Give a long-context decoder a head start when the queued prefill work
// dwarfs its remaining output budget. At roughly 1k prefill vs 30-45 decode
// tokens/s on B70, 128 input tokens cost several times one decode token.
// The threshold preserves joint decode opportunities for longer answers.
// A bypassing short prompt never extends a window.
struct DecodeWindow {
    Clock::time_point until{};
    // Grant one bounded window per large turn, never refresh it on arrivals.
    bool granted = false;
    static constexpr int heavy_backlog = 32768;
    void short_ready(int64_t backlog, int remaining, Clock::time_point now) {
        if (!granted && backlog >= heavy_backlog && under_pressure(backlog, remaining)) {
            granted = true;
            // Upgrade a 100/400 ms gap once, even if it is still active.
            until = now + chrono::seconds(4);
        }
    }
    static bool under_pressure(int64_t pending_rows, int remaining) {
        return remaining > 0 && pending_rows >= int64_t(remaining) * 128;
    }
    // `chunk` is how long the chunk ran. Decoders get about as long before the next one, so that an answer keeps moving
    // next to a long prompt.
    void after_chunk(bool large, bool last, bool pressure, Clock::time_point now, Clock::duration chunk = {}) {
        if (!large) return;
        granted = pressure && last;
        const Clock::duration gap = pressure ? (last ? chrono::seconds(4) : chrono::milliseconds(400))
                                             : chrono::milliseconds(100);
        until = now + max(gap, min<Clock::duration>(chunk, chrono::seconds(1)));
    }
    bool defer(bool large, bool has_decoder, Clock::time_point now) {
        if (!has_decoder) {
            until = {};
            granted = false;
        }
        return large && now < until;
    }
};

// A separate clock for decode windows keeps scheduling tests deterministic.
// Cancellation and stall callbacks run under the queue lock and must not
// block, throw or re-enter.
struct NoEvents {
    Clock::time_point window_now() const noexcept { return Clock::now(); }
    void cancelled() const noexcept {}
    void stalled() const noexcept {}
    void pending_pushed() const noexcept {}
};

// A cached conversation shorter than this is given up before any longer one.
inline constexpr int kCheapLineage = 1024;

struct PrefixCacheOptions {
    bool enabled = false;
    uint64_t total_budget_bytes = 0; // total host-RAM checkpoint budget across all slots
    int think_open_id = -1;
    int assistant_id = -1;
};

struct RamBatchConfig {
    MuseRamPrefixCache* ram_cache = nullptr;
    XeRamNgramPool* ngram_pool = nullptr;
    bool enable_parking = false;
    int think_open_id = -1;
    int park_slice_tokens = 128;
    double park_slice_ms = 3000.0;
    size_t max_queue = 64;
    uint64_t (*avail_mem_fn)() = &mem_available_bytes;
};

template <class Device>
concept HasMuseRamOps = requires(Device& m, int slot, int pos,
                                 std::vector<int32_t> toks,
                                 std::vector<MuseImageTag> tags,
                                 const MuseSlotSnapshot& snap,
                                 uint64_t* bytes, std::string* why) {
    m.set_slot_position(slot, pos);
    { m.estimate_slot_snapshot_bytes(pos) } -> std::convertible_to<size_t>;
    { m.capture_slot_snapshot(slot, pos, std::move(toks), std::move(tags), &snap, pos, bytes) }
        -> std::same_as<std::shared_ptr<MuseSlotSnapshot>>;
    { m.restore_slot_snapshot(slot, snap, pos, pos, bytes, why) } -> std::convertible_to<bool>;
};

template <class Device>
concept HasDFlashTargetPrefill = requires(Device& m, Model::Span sp, const std::vector<int32_t>& ids,
                                          int total, std::vector<MuseGlimmerTopKRow>& rows,
                                          const MuseGlimmerVisionContext* vis, bool cap_full, int df_target) {
    m.prefill_batch(sp, ids, total, rows, vis, cap_full, df_target);
};

template <class Device>
concept HasMultiPrefill = requires(Device& m, const std::vector<Model::PrefillSpanReq>& reqs,
                                   const std::vector<int32_t>& ids,
                                   std::vector<MuseGlimmerTopKRow>& fin_rows,
                                   std::vector<int>& fin_indices) {
    m.prefill_batch_multi(reqs, ids, fin_rows, fin_indices);
};

inline bool muse_pos_cuts_image(const std::vector<MuseImageTag>& tags, int pos) {
    for (const auto& t : tags) {
        if (t.prompt_pos < pos && pos < t.prompt_pos + t.num_tokens) return true;
    }
    return false;
}

inline int muse_next_breakpoint(const LineageBreakpoints& bp, int pos, int prompt_len) {
    int best = 0;
    auto consider = [&](int p) {
        if (p > pos && p < prompt_len && (best == 0 || p < best)) best = p;
    };
    consider(bp.system_pos);
    consider(bp.history_think_pos);
    consider(bp.pre_think_pos);
    return best;
}

struct SlotMeta {
    bool valid = false;
    uint64_t lru_tick = 0;
    vector<int32_t> tokens;
    vector<MuseImageTag> image_tags;
};

template <class Device, class Events>
struct RamSlotManager {
    Device& model;
    const RamBatchConfig& ram_cfg;
    const Events& events;
    vector<shared_ptr<Job>>& slots;
    vector<SlotMeta>& meta;
    deque<shared_ptr<Job>>& parked;
    deque<shared_ptr<Job>>& pending;
    int n_slots;
    int K;
    bool ram_cache_on;
    bool parking_on;

    void capture_to_cache(int slot_idx, Job& j, int len) {
        if constexpr (HasMuseRamOps<Device>) {
            if (!ram_cache_on || len <= 0) return;
            if ((int)j.committed_tokens.size() < len) return;
            const size_t est = model.estimate_slot_snapshot_bytes(len);
            if (est > ram_cfg.ram_cache->budget_bytes()) return;
            vector<int32_t> toks(j.committed_tokens.begin(), j.committed_tokens.begin() + len);
            auto tags = muse_slice_image_tags(j.image_tags, len);
            if (ram_cfg.ram_cache->contains_exact(toks, tags)) return;
            const MuseSlotSnapshot* donor = j.cache_donor.get();
            int donor_common = j.cache_donor_len;
            shared_ptr<const MuseSlotSnapshot> cache_donor_hold;
            auto [cd, cc] = ram_cfg.ram_cache->find_donor(toks, tags);
            if (cd && cc > donor_common) {
                cache_donor_hold = std::move(cd);
                donor = cache_donor_hold.get();
                donor_common = cc;
            }
            uint64_t d2h_b = 0;
            auto snap = model.capture_slot_snapshot(slot_idx, len, std::move(toks), std::move(tags),
                                                    donor, donor_common, &d2h_b);
            ram_cfg.ram_cache->stats().d2h_bytes += d2h_b;
            if (ram_cfg.ram_cache->insert(snap)) {
                j.cache_donor = snap;
                j.cache_donor_len = len;
            }
        }
    }

    bool park_slot(int slot_idx) {
        if constexpr (HasMuseRamOps<Device>) {
            if (!parking_on || !slots[slot_idx]) return false;
            auto& j = *slots[slot_idx];
            if (!j.prefill_done || j.pos <= 0 || (int)j.committed_tokens.size() < j.pos) return false;
            const size_t est = model.estimate_slot_snapshot_bytes(j.pos);
            if (ram_cache_on) ram_cfg.ram_cache->evict_for_headroom(est, ram_cfg.avail_mem_fn);
            const uint64_t avail = ram_cfg.avail_mem_fn ? ram_cfg.avail_mem_fn() : 0;
            const uint64_t floor_b = ram_cfg.ram_cache ? ram_cfg.ram_cache->safety_floor_bytes() : kMuseRamSafetyFloorBytes;
            if (avail > 0 && (avail < est || avail - est < floor_b)) return false;

            vector<int32_t> toks(j.committed_tokens.begin(), j.committed_tokens.begin() + j.pos);
            auto tags = muse_slice_image_tags(j.image_tags, j.pos);
            const MuseSlotSnapshot* donor = j.cache_donor.get();
            int donor_common = j.cache_donor_len;
            shared_ptr<const MuseSlotSnapshot> cache_donor_hold;
            if (ram_cache_on) {
                auto [cd, cc] = ram_cfg.ram_cache->find_donor(toks, tags);
                if (cd && cc > donor_common) {
                    cache_donor_hold = std::move(cd);
                    donor = cache_donor_hold.get();
                    donor_common = cc;
                }
            }
            uint64_t d2h_b = 0;
            j.parked_snap = model.capture_slot_snapshot(slot_idx, j.pos, std::move(toks), std::move(tags),
                                                        donor, donor_common, &d2h_b);
            j.cache_donor = j.parked_snap;
            j.cache_donor_len = j.pos;
            if (ram_cfg.ram_cache) {
                ram_cfg.ram_cache->stats().parks += 1;
                ram_cfg.ram_cache->stats().d2h_bytes += d2h_b;
            }
            meta[(size_t)slot_idx].valid = false;
            parked.push_back(exchange(slots[slot_idx], nullptr));
            return true;
        }
        return false;
    }

    void unpark_into(int slot_idx, shared_ptr<Job> j) {
        if constexpr (HasMuseRamOps<Device>) {
            uint64_t h2d_b = 0;
            string why;
            if (!j->parked_snap || !model.restore_slot_snapshot(slot_idx, *j->parked_snap, j->pos, 0, &h2d_b, &why)) {
                j->parked_snap.reset();
                j->cache_donor.reset();
                j->finish(why.empty() ? "parked session restore failed" : why.c_str());
                return;
            }
            if (ram_cfg.ram_cache) {
                ram_cfg.ram_cache->stats().unparks += 1;
                ram_cfg.ram_cache->stats().h2d_bytes += h2d_b;
            }
            if (parked.empty() && pending.empty()) {
                j->cache_donor.reset();
                j->cache_donor_len = 0;
            }
            j->parked_snap.reset();
            j->slice_tokens = 0;
            j->slice_start = events.window_now();
            meta[(size_t)slot_idx].valid = false;
            slots[slot_idx] = std::move(j);
        }
    }

    int pick_lru_free_slot() const {
        int best = -1;
        for (int s = 0; s < n_slots; ++s) {
            if (slots[s]) continue;
            if (!meta[(size_t)s].valid) return s;
            if (best < 0 || meta[(size_t)s].lru_tick < meta[(size_t)best].lru_tick) best = s;
        }
        return best;
    }

    void admit_ram_job(shared_ptr<Job> j) {
        if constexpr (!HasMuseRamOps<Device>) {
            int s = pick_lru_free_slot();
            slots[s] = std::move(j);
            return;
        } else {
            if (!ram_cache_on) {
                int s = pick_lru_free_slot();
                if (parking_on) model.set_slot_position(s, 0);
                meta[(size_t)s].valid = false;
                j->slice_tokens = 0;
                j->slice_start = events.window_now();
                slots[s] = std::move(j);
                return;
            }
            const auto& p = j->req.prompt_ids;
            vector<int32_t> p32(p.begin(), p.end());
            int best_live_slot = -1;
            int best_live_len = 0;
            for (int s = 0; s < n_slots; ++s) {
                if (slots[s] || !meta[(size_t)s].valid || meta[(size_t)s].tokens.empty()) continue;
                if ((int)meta[(size_t)s].tokens.size() >= (int)p32.size()) continue;
                const int c = muse_prefix_lcp(meta[(size_t)s].tokens, meta[(size_t)s].image_tags, p32, j->image_tags,
                                              (int)meta[(size_t)s].tokens.size());
                if (c == (int)meta[(size_t)s].tokens.size() && c > best_live_len) {
                    best_live_len = c;
                    best_live_slot = s;
                }
            }
            auto [ram_snap, ram_len] = ram_cfg.ram_cache->find_best(p32, j->image_tags, K > 0);
            int chosen = -1;
            if (best_live_len >= ram_len && best_live_len > 0) {
                chosen = best_live_slot;
                model.set_slot_position(chosen, best_live_len);
                j->pos = best_live_len;
                j->stats.cached_tokens = best_live_len;
                j->stats.prefix_result = PrefixCacheResult::Live;
                j->committed_tokens.assign(p32.begin(), p32.begin() + best_live_len);
                auto [cd, cc] = ram_cfg.ram_cache->find_donor(j->committed_tokens,
                                                              muse_slice_image_tags(j->image_tags, best_live_len));
                if (cd) {
                    j->cache_donor = std::move(cd);
                    j->cache_donor_len = cc;
                }
                ram_cfg.ram_cache->stats().hits_live += 1;
                ram_cfg.ram_cache->stats().saved_tokens += (uint64_t)best_live_len;
            } else if (ram_snap && ram_len > 0) {
                int skip_global = 0;
                for (int s = 0; s < n_slots; ++s) {
                    if (slots[s] || !meta[(size_t)s].valid) continue;
                    const int sg = muse_prefix_lcp(meta[(size_t)s].tokens, meta[(size_t)s].image_tags,
                                                   ram_snap->tokens, ram_snap->image_tags, ram_len);
                    if (sg > skip_global) {
                        skip_global = sg;
                        chosen = s;
                    }
                }
                if (chosen < 0) chosen = pick_lru_free_slot();
                uint64_t h2d_b = 0;
                string why;
                if (model.restore_slot_snapshot(chosen, *ram_snap, ram_len, skip_global, &h2d_b, &why)) {
                    j->pos = ram_len;
                    j->stats.cached_tokens = ram_len;
                    j->stats.prefix_result = PrefixCacheResult::Snapshot;
                    j->committed_tokens.assign(p32.begin(), p32.begin() + ram_len);
                    j->cache_donor = ram_snap;
                    j->cache_donor_len = ram_len;
                    ram_cfg.ram_cache->stats().hits_ram += 1;
                    ram_cfg.ram_cache->stats().saved_tokens += (uint64_t)ram_len;
                    ram_cfg.ram_cache->stats().h2d_bytes += h2d_b;
                } else {
                    model.set_slot_position(chosen, 0);
                    j->pos = 0;
                    j->stats.prefix_result = PrefixCacheResult::Miss;
                    ram_cfg.ram_cache->stats().misses += 1;
                }
            } else {
                chosen = pick_lru_free_slot();
                model.set_slot_position(chosen, 0);
                j->pos = 0;
                j->stats.prefix_result = PrefixCacheResult::Miss;
                ram_cfg.ram_cache->stats().misses += 1;
            }
            if (j->pos > 0 && j->req.muse_vision) {
                j->req.muse_vision->skip_before(j->pos);
            }
            j->bp = plan_lineage_breakpoints(p, j->pos, j->req.system_prefix_tokens, ram_cfg.think_open_id, true);
            if (muse_pos_cuts_image(j->image_tags, j->bp.system_pos)) j->bp.system_pos = 0;
            if (muse_pos_cuts_image(j->image_tags, j->bp.history_think_pos)) j->bp.history_think_pos = 0;
            if (muse_pos_cuts_image(j->image_tags, j->bp.pre_think_pos)) j->bp.pre_think_pos = 0;
            j->slice_tokens = 0;
            j->slice_start = events.window_now();
            meta[(size_t)chosen].valid = false;
            slots[chosen] = std::move(j);
        }
    }
};

inline void try_propose_spec_copy(Job& j, int& k, int rem_toks, int& extra_copy_budget) {
    j.drafts.clear();
    j.ids.clear();
    j.probs.clear();
    j.spec_copy_active = false;
    if (!j.spec_policy_on || rem_toks <= 0) return;
    const int copy_cap = (k > 0) ? std::min(k, rem_toks)
                                 : std::min({extra_copy_budget, 4, rem_toks});
    if (copy_cap <= 0) return;
    j.spec_policy.propose_copy(copy_cap, j.drafts);
    if (j.drafts.empty()) return;
    j.spec_copy_active = true;
    if (k == 0) extra_copy_budget -= (int)j.drafts.size();
    k = (int)j.drafts.size();
    if (j.req.sampling.temperature > 0) {
        j.ids.reserve((size_t)k);
        j.probs.reserve((size_t)k);
        for (int d = 0; d < k; ++d) {
            j.ids.push_back({j.drafts[(size_t)d]});
            j.probs.push_back({1.0f});
        }
    }
}

} // namespace xe2::muse_batch
