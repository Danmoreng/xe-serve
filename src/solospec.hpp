// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// SoloSpec: Qwen4 self-speculative decoding with no drafter model and no extra VRAM (--solospec).
//
// RFC #160 describes SoloSpec as two target passes per block: a draft pass that may read the committed prefix but
// never writes it, then a causal verify pass that commits the accepted prefix. The RFC's draft pass needs a trained
// adapter. This is the form that needs none: the draft pass of round r + 1 is the verify pass of round r. A verify
// pass runs the target on up to 16 contexts (the pending token and each draft after it) and returns the target's
// own next token for every one of them. Speculative decoding normally keeps the accepted prefix and drops the
// rest. SoloSpec keeps every row:
//
//   echo memory  context n-gram -> the target's next token, orders 1, 2, 3, 4, 6, 8, learned from every row the
//                target computes: serial steps, accepted verify rows and rejected verify rows (a rejected row is
//                still the target's answer for the context it was given). The prompt is indexed the same way with
//                its own next token, so text the model copies is drafted from the first round.
//   carry        the target's token on the row right after a rejection. That row ran one token off the committed
//                path (a Jacobi iteration reuses exactly this row); it competes for the first draft only.
//
// A round proposes the chain the memory predicts, the target verifies it in one exact pass (qwen4_verify_rows.hpp),
// commit_verify keeps the accepted prefix, and every row of the pass feeds the memory again.
//
// Exactness. A draft is a function of history only: committed tokens and rows of earlier passes. It never reads
// the pass that verifies it, so it cannot move the token the target selects. solospec_verify() makes, on each row
// of the accepted path, the call serial decoding makes at that position (the argmax, or one sampler draw) and stops
// at the first row whose token is not the draft. With M-invariant verify rows (the engine contract) greedy output
// is the serial greedy output (ndiff = 0) and a sampled run emits the serial stream of the same seed. How many
// drafts a round verifies is decided from history and wall time only, so it cannot bias a sampled run either.
//
// Cost. Host RAM: 6 tables x 2^17 entries x 16 B = 12 MiB per request. No VRAM, no kernel, no drafter pass.
#include "qwen4_verify_rows.hpp"
#include "spec_tree_verify.hpp"
#include "thinking_budget.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

// 15 drafts and the pending token fill the 16 exact verify rows. The default 7 keeps a round inside the 8-row decode
// batch every Qwen4 engine already allocates, so it adds no scratch VRAM.
inline constexpr int kSoloSpecMaxDraft = kQ4ExactVerifyRows - 1;
inline constexpr int kSoloSpecDefaultDraft = 7;
// Prompt tail the echo memory indexes (the DFlash-2 suffix index uses the same window).
inline constexpr int kSoloSpecPromptWindow = 32768;

// XE_SOLOSPEC, XE_SOLOSPEC_ADAPTIVE_K: unset or empty keeps the default; "0" and "1" only.
inline bool solospec_switch(const char* name, const char* value, bool dflt) {
    if (value == nullptr || value[0] == '\0') return dflt;
    if (std::strcmp(value, "1") == 0) return true;
    if (std::strcmp(value, "0") == 0) return false;
    throw std::invalid_argument(std::string("Fail-closed: ") + name + " must be 0 or 1 (got '" + value + "')");
}

// What the command line says about SoloSpec and about the options it cannot run with.
struct SoloSpecCli {
    bool flag = false;        // --solospec
    bool k_set = false;       // --solospec-k was given
    int k = 0;                // its value
    bool qwen4_moe = false;   // the model is a Qwen4 MoE checkpoint
    bool dflash = false;      // --dflash
    bool pipeline = false;    // --pp > 1 or --pp auto
    bool loop = false;        // --loop
    bool multi_slot = false;  // serve with --max-concurrent > 1
};

struct SoloSpecPlan {
    int k = 0;  // most drafts one round verifies; 0 = SoloSpec is off
    bool adaptive = true;
    bool on() const { return k > 0; }
};

// env_on = XE_SOLOSPEC: "1" turns SoloSpec on without the flag, "0" turns it off with the flag (same-command
// rollback). The command line is checked as if SoloSpec were on before a rollback applies, so XE_SOLOSPEC=0 never
// hides an invalid combination. env_adaptive = XE_SOLOSPEC_ADAPTIVE_K (default 1).
inline SoloSpecPlan resolve_solospec(const SoloSpecCli& c, const char* env_on, const char* env_adaptive) {
    const bool env_set = env_on != nullptr && env_on[0] != '\0';
    const bool env_value = solospec_switch("XE_SOLOSPEC", env_on, false);
    SoloSpecPlan plan;
    plan.adaptive = solospec_switch("XE_SOLOSPEC_ADAPTIVE_K", env_adaptive, true);
    const bool wanted = c.flag || (env_set && env_value);
    if (c.k_set && (c.k < 1 || c.k > kSoloSpecMaxDraft)) {
        throw std::invalid_argument("--solospec-k must be in 1.." + std::to_string(kSoloSpecMaxDraft) + " (got " + std::to_string(c.k) + ")");
    }
    if (c.k_set && !wanted) throw std::invalid_argument("--solospec-k needs --solospec");
    if (!wanted) return plan;
    if (!c.qwen4_moe) throw std::invalid_argument("--solospec is supported on Qwen4 MoE only");
    if (c.dflash) throw std::invalid_argument("--solospec and --dflash are mutually exclusive: the DFlash-2 session drafts with its own suffix cascade");
    if (c.pipeline) throw std::invalid_argument("--solospec cannot combine with --pp: speculative verify needs one engine");
    if (c.loop) throw std::invalid_argument("--solospec cannot combine with --loop");
    if (c.multi_slot) throw std::invalid_argument("--solospec needs --max-concurrent 1: the multi-slot scheduler has no SoloSpec drafter");
    if (env_set && !env_value) return plan;
    plan.k = c.k_set ? c.k : kSoloSpecDefaultDraft;
    return plan;
}

struct SoloVerdict {
    int accepted = 0;     // drafts[0 .. accepted) are emitted
    int bonus = 0;        // then this token
    bool forced = false;  // bonus is the thinking budget's close token, not a target selection
};

// Row i of a verify pass holds the target's law for the token after drafts[0 .. i). pick(i) is the call serial
// decoding makes on that row. It runs only while every earlier draft matched, so the emitted tokens, the sampler
// state and the budget after the span are those of serial decoding. EOS and a forced close end the span as its bonus.
template <class Pick>
inline SoloVerdict solospec_verify(const int* drafts, int k, Pick&& pick, const std::set<int>& eos,
                                   ThinkingBudget* budget = nullptr) {
    for (int i = 0;; ++i) {
        bool forced = false;
        const int token = budget ? budget->step([&] { return pick(i); }, forced) : pick(i);
        if (forced || i >= k || token != drafts[i] || eos.contains(token)) return {i, token, forced};
    }
}

// Wall time of one round by verify rows (1 row = a serial step). Each row count keeps an EMA (0.25) of the median
// of its last 3 samples, so one slow round (a recorded command list, a page fault) never reaches it, and counts as
// measured from its third sample. Unmeasured row counts are interpolated between measured ones, or follow the prior
// shape from the nearest one.
class SoloSpecCost {
public:
    static constexpr int kMaxRows = kQ4ExactVerifyRows;
    // Prior: one more verify row adds this fraction of a serial step. 1x Arc Pro B70, Qwen4-35B-A3B: 7.81 ms at
    // 1 row and 12.52 ms at 8 rows (docs/DRAFTING-ARCHITECTURE.md), so (12.52 / 7.81 - 1) / 7.
    static constexpr double kRowRatio = 0.086;

    void observe(int rows, double ms) {
        if (rows < 1 || rows > kMaxRows || !(ms > 0.0) || !std::isfinite(ms)) return;
        bin_[rows - 1].add(ms);
    }
    bool calibrated() const {
        for (const MedianEma& b : bin_) {
            if (b.measured()) return true;
        }
        return false;
    }
    // In ms once any row count is measured; before that in units of one serial step.
    double ms(int rows) const {
        const int i = std::clamp(rows, 1, kMaxRows) - 1;
        if (bin_[i].measured()) return bin_[i].value;
        int lo = -1, hi = -1;
        for (int j = i - 1; j >= 0 && lo < 0; --j) {
            if (bin_[j].measured()) lo = j;
        }
        for (int j = i + 1; j < kMaxRows && hi < 0; ++j) {
            if (bin_[j].measured()) hi = j;
        }
        if (lo >= 0 && hi >= 0) return bin_[lo].value + (bin_[hi].value - bin_[lo].value) * (double)(i - lo) / (double)(hi - lo);
        const int ref = lo >= 0 ? lo : hi;
        return ref < 0 ? shape(i) : bin_[ref].value * shape(i) / shape(ref);
    }

private:
    static double shape(int i) { return 1.0 + kRowRatio * (double)i; }
    struct MedianEma {
        double last[3] = {};
        double value = 0.0;
        int n = 0;
        bool measured() const { return n >= 3; }
        void add(double x) {
            last[n % 3] = x;
            if (++n < 3) return;
            const double med = std::max(std::min(last[0], last[1]), std::min(std::max(last[0], last[1]), last[2]));
            value = n == 3 ? med : value + 0.25 * (med - value);
        }
    };
    MedianEma bin_[kMaxRows];
};

// A SoloSpec proposal. propose() returns a chain (row i follows row i - 1); propose_tree() a fused tree.
// tree.tokens[1 .. tree.num_draft] are the drafts and tag[i] the statistics class row i was proposed from.
using SoloDraft = SpecTree;

class SoloSpecDrafter {
public:
    static constexpr int kOrders = 6;
    static constexpr std::array<int, kOrders> kOrder{1, 2, 3, 4, 6, 8};
    static constexpr int kMaxOrder = 8;
    static constexpr int kTableBits = 17;
    // Statistics classes: (order, entry confirmed at least once), then the carry.
    static constexpr int kCarryClass = 2 * kOrders;
    static constexpr int kClasses = kCarryClass + 1;
    // Tag of a draft another drafter proposed (an MTP round): its rows are learned from, its class is not graded.
    static constexpr uint8_t kForeign = 255;
    // Draft counts a round may verify under the adaptive rule. Each row count is one recorded verify list per
    // depth bucket on engines that replay graphs, so the set is Qwen4AdaptiveK's: {1, 2, 3, 5, 7, 9, 11, 13, 15}.
    static constexpr unsigned kCandidates = 0xAAAEu;

    // sampled: the request samples (temperature > 0), so a draft that equals the argmax can still be rejected.
    SoloSpecDrafter(int k_max, bool adaptive, bool sampled)
        : k_max_(std::clamp(k_max, 1, kSoloSpecMaxDraft)), adaptive_(adaptive), tab_((size_t)kOrders << kTableBits) {
        // Guesses worth kPriorWeight observations each; measured hit rates replace them within a few rounds.
        static constexpr float prior[kClasses] = {0.20f, 0.35f, 0.30f, 0.50f, 0.40f, 0.62f, 0.50f, 0.72f,
                                                  0.60f, 0.80f, 0.70f, 0.86f, 0.15f};
        for (int c = 0; c < kClasses; ++c) stat_[c].p = prior[c];
        sample_.p = sampled ? 0.7f : 1.0f;
    }

    // The request's prompt: every (context, next prompt token) pair of its last kSoloSpecPromptWindow tokens.
    void ingest_prompt(const int* toks, int n) {
        const int start = std::max(0, n - kSoloSpecPromptWindow);
        for (int i = start; i + 1 < n; ++i) learn(toks + i + 1, i + 1 - start, toks[i + 1]);
        for (int i = std::max(start, n - kMaxOrder); i < n; ++i) push_tail(toks[i]);
    }

    // A token that joins the committed stream without a target selection (a grammar-forced run).
    void commit(int tok) {
        push_tail(tok);
        ++generated_;
        carry_ = -1;
    }

    // One serial target step on the committed stream: the target's argmax and the token that was emitted.
    // forced: the thinking budget replaced the selection, so `emitted` says nothing about the target's law.
    void observe_step(int argmax, int emitted, bool forced = false) {
        const Hit h = predict(tail_ + tail_len_, tail_len_);
        if (h.tok >= 0) stat_[h.cls].add(h.tok == argmax);
        if (carry_ >= 0) stat_[kCarryClass].add(carry_ == argmax);
        if (!forced) sample_.add(emitted == argmax);
        learn(tail_ + tail_len_, tail_len_, argmax);
        commit(emitted);
    }

    // Up to min(k_cap, k_max) drafts after the committed stream, as a chain. Reads history only and changes nothing.
    SoloDraft propose(int k_cap) const {
        SoloDraft d = empty_draft();
        DraftTree& t = d.tree;
        const int cap = std::min({k_cap, k_max_, kSoloSpecMaxDraft});
        float p[kSoloSpecMaxDraft];
        int ctx[kMaxOrder + kSoloSpecMaxDraft];
        int len = copy_tail(ctx);
        int n = 0;
        for (; n < cap; ++n) {
            Hit h = predict(ctx + len, len);
            if (n == 0 && carry_ >= 0 && (h.tok < 0 || stat_[kCarryClass].p > stat_[h.cls].p)) h = {carry_, kCarryClass};
            if (h.tok < 0) break;
            const int row = n + 1;
            p[n] = p_hat(h.cls);
            t.tokens[(size_t)row] = h.tok;
            t.parent[(size_t)row] = n;
            t.depth[(size_t)row] = row;
            t.score[(size_t)row] = t.score[(size_t)n] * p[n];
            t.mask[(size_t)row] = (uint16_t)(t.mask[(size_t)n] | (1u << row));
            d.tag[(size_t)row] = (uint8_t)h.cls;
            ctx[len++] = h.tok;
        }
        t.num_draft = adaptive_ ? choose_rows(p, n) : n;
        return d;
    }

    // Multi-branch form for a tree verify (spec_tree_verify.hpp): one chain per distinct first token the memory or
    // the carry proposes, fused into at most max_rows rows including the root.
    SoloDraft propose_tree(int k_cap, int max_rows) const {
        const int cap = std::min({k_cap, k_max_, kSoloSpecMaxDraft});
        max_rows = std::min({max_rows, kMaxDraftNodes, k_max_ + 1});
        if (cap < 1 || max_rows < 2) return empty_draft();
        int ctx[kMaxOrder + kSoloSpecMaxDraft];
        const int len0 = copy_tail(ctx);
        Hit first[kOrders + 1];
        int n_first = hits(ctx + len0, len0, first);
        if (carry_ >= 0) first[n_first++] = {carry_, kCarryClass};
        std::stable_sort(first, first + n_first, [&](const Hit& a, const Hit& b) { return stat_[a.cls].p > stat_[b.cls].p; });
        SpecBranch branches[kOrders + 1];
        int n_branches = 0;
        for (int f = 0; f < n_first; ++f) {
            bool dup = false;
            for (int g = 0; g < f; ++g) dup = dup || first[g].tok == first[f].tok;
            if (dup) continue;
            SpecBranch& br = branches[n_branches++];
            int len = len0;
            for (Hit h = first[f]; h.tok >= 0 && br.n < cap; h = predict(ctx + len, len)) {
                br.tok[(size_t)br.n] = h.tok;
                br.p[(size_t)br.n] = p_hat(h.cls);
                br.tag[(size_t)br.n] = (uint8_t)h.cls;
                ++br.n;
                ctx[len++] = h.tok;
            }
        }
        SoloDraft d = fuse_spec_branches(branches, n_branches, max_rows);
        if (!adaptive_ || d.tree.num_draft == 0) return d;
        float reach[kSoloSpecMaxDraft];
        const int n = d.tree.num_draft;
        for (int i = 0; i < n; ++i) reach[i] = d.tree.score[(size_t)i + 1];
        std::sort(reach, reach + n, [](float a, float b) { return a > b; });
        const int rows = best_rows(reach, n);
        if (rows == n) return d;
        return rows == 0 ? empty_draft() : fuse_spec_branches(branches, n_branches, rows + 1);
    }

    // One verify pass over d (rows 0 .. d.tree.num_draft; a foreign chain carries tag kForeign).
    // row_argmax[i]: the target's argmax on row i. path[0 .. accepted): the accepted rows after the root.
    // bonus: the token emitted after them. forced: the thinking budget chose bonus.
    void observe_pass(const SoloDraft& d, const int* row_argmax, const int* path, int accepted, int bonus, bool forced) {
        const DraftTree& t = d.tree;
        const int n = t.num_draft;
        bool own = false, carry_drafted = false;
        for (int i = 1; i <= n; ++i) {
            own = own || d.tag[(size_t)i] != kForeign;
            carry_drafted = carry_drafted || (t.parent[(size_t)i] == 0 && d.tag[(size_t)i] == kCarryClass);
        }
        if (carry_ >= 0 && !carry_drafted) stat_[kCarryClass].add(carry_ == row_argmax[0]);
        for (int i = 0; i <= n; ++i) {
            int ctx[kMaxOrder + kMaxDraftNodes];
            int len = copy_tail(ctx);
            const GdnTreePath route = gdn_tree_path(t, i);
            for (int j = 1; j < route.n; ++j) ctx[len++] = t.tokens[(size_t)route.rows[(size_t)j]];
            bool graded = false;
            for (int c = i + 1; c <= n; ++c) {
                if (t.parent[(size_t)c] != i || d.tag[(size_t)c] >= kClasses) continue;
                stat_[d.tag[(size_t)c]].add(t.tokens[(size_t)c] == row_argmax[i]);
                graded = true;
            }
            if (!graded) {
                const Hit h = predict(ctx + len, len);
                if (h.tok >= 0) stat_[h.cls].add(h.tok == row_argmax[i]);
            }
            learn(ctx + len, len, row_argmax[i]);
        }
        // Every row on the accepted path made one target selection: the next accepted token, or the bonus.
        int last = 0;
        for (int j = 0; j <= accepted; ++j) {
            const int row = j == 0 ? 0 : path[j - 1];
            const int selected = j < accepted ? t.tokens[(size_t)path[j]] : bonus;
            if (!(forced && j == accepted)) sample_.add(selected == row_argmax[row]);
            last = row;
        }
        // The carry: the target's token after the first draft the walk rejected.
        int carry = -1;
        for (int c = last + 1; c <= n && carry < 0 && !forced; ++c) {
            if (t.parent[(size_t)c] == last && t.tokens[(size_t)c] != bonus) carry = row_argmax[c];
        }
        for (int j = 0; j < accepted; ++j) commit(t.tokens[(size_t)path[j]]);
        commit(bonus);
        carry_ = carry;
        if (own) {
            ++rounds_;
            drafted_ += n;
            accepted_ += accepted;
        }
    }

    // Chain form: drafts[0 .. accepted) were accepted in order.
    void observe_chain(const SoloDraft& d, const int* row_argmax, int accepted, int bonus, bool forced) {
        int path[kSoloSpecMaxDraft]{};
        for (int j = 0; j < accepted; ++j) path[j] = j + 1;
        observe_pass(d, row_argmax, path, accepted, bonus, forced);
    }

    // A chain another drafter proposed, in the shape observe_chain reads.
    static SoloDraft foreign_chain(const int* toks, int k) {
        SoloDraft d = empty_draft();
        DraftTree& t = d.tree;
        t.num_draft = std::clamp(k, 0, kSoloSpecMaxDraft);
        for (int row = 1; row <= t.num_draft; ++row) {
            t.tokens[(size_t)row] = toks[row - 1];
            t.parent[(size_t)row] = row - 1;
            t.depth[(size_t)row] = row;
            t.mask[(size_t)row] = (uint16_t)(t.mask[(size_t)row - 1] | (1u << row));
            d.tag[(size_t)row] = kForeign;
        }
        return d;
    }

    // Wall time of one target pass of `rows` rows, with its commit (rows = 1: a serial step).
    void observe_ms(int rows, double ms) { cost_.observe(rows, ms); }
    // A round the session ran instead of a SoloSpec round (an MTP round): tokens emitted and wall ms, draft included.
    void observe_alt(int tokens, double ms) {
        if (tokens < 1 || !(ms > 0.0) || !std::isfinite(ms)) return;
        const double rate = (double)tokens / ms;
        alt_rate_ = alt_rate_ > 0.0 ? alt_rate_ + 0.125 * (rate - alt_rate_) : rate;
    }

    int rounds() const { return rounds_; }
    int drafted() const { return drafted_; }
    int accepted() const { return accepted_; }
    // Tokens committed since the prompt: the session checks it against its own count.
    long long generated() const { return generated_; }
    float hit_rate(int cls) const { return stat_[std::clamp(cls, 0, kClasses - 1)].p; }
    const SoloSpecCost& cost() const { return cost_; }
    static constexpr size_t table_bytes() { return ((size_t)kOrders << kTableBits) * sizeof(Entry); }

private:
    struct Entry {
        uint64_t key = 0;  // 0 = empty
        int32_t tok = 0;
        uint32_t conf = 0;  // times in a row the target repeated tok for this context
    };
    struct Hit {
        int tok = -1;
        int cls = 0;
    };
    struct Stat {
        static constexpr int kPriorWeight = 4;
        float p = 0.0f;
        int n = 0;
        // A running mean that starts at the prior, then an EMA (1/32).
        void add(bool hit) {
            const float a = std::max(1.0f / 32.0f, 1.0f / (float)(n + kPriorWeight + 1));
            p += a * ((hit ? 1.0f : 0.0f) - p);
            ++n;
        }
    };

    static SoloDraft empty_draft() {
        SoloDraft d;
        d.tree.parent[0] = -1;
        d.tree.mask[0] = 1u;
        d.tree.score[0] = 1.0f;
        return d;
    }

    // Key of the n tokens that end at end[-1]. 0 is reserved for an empty slot.
    static uint64_t key_of(const int* end, int n, int order_idx) {
        uint64_t h = 0x9E3779B97F4A7C15ULL * (uint64_t)(order_idx + 1);
        for (int i = -n; i < 0; ++i) {
            h ^= (uint64_t)(uint32_t)end[i];
            h *= 0x100000001B3ULL;
            h ^= h >> 32;
        }
        h ^= h >> 29;
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 32;
        return h != 0 ? h : 1;
    }
    size_t slot_of(int order_idx, uint64_t key) const {
        return ((size_t)order_idx << kTableBits) + (size_t)(key >> (64 - kTableBits));
    }

    // Every order whose context is in the memory, longest first. Returns the count.
    int hits(const int* end, int len, Hit* out) const {
        int n = 0;
        for (int o = kOrders - 1; o >= 0; --o) {
            if (kOrder[(size_t)o] > len) continue;
            const uint64_t key = key_of(end, kOrder[(size_t)o], o);
            const Entry& e = tab_[slot_of(o, key)];
            if (e.key == key) out[n++] = {e.tok, 2 * o + (e.conf > 0 ? 1 : 0)};
        }
        return n;
    }
    // The hit whose class has the best measured rate; a tie keeps the longer context.
    Hit predict(const int* end, int len) const {
        Hit all[kOrders];
        const int n = hits(end, len, all);
        Hit best;
        for (int i = 0; i < n; ++i) {
            if (best.tok < 0 || stat_[all[i].cls].p > stat_[best.cls].p) best = all[i];
        }
        return best;
    }
    // The newest answer replaces an older one: text follows its recent past more than its distant past.
    void learn(const int* end, int len, int next) {
        for (int o = 0; o < kOrders && kOrder[(size_t)o] <= len; ++o) {
            const uint64_t key = key_of(end, kOrder[(size_t)o], o);
            Entry& e = tab_[slot_of(o, key)];
            if (e.key == key && e.tok == next) {
                if (e.conf < 255) ++e.conf;
            } else {
                e = {key, next, 0};
            }
        }
    }

    void push_tail(int tok) {
        if (tail_len_ == kMaxOrder) {
            std::memmove(tail_, tail_ + 1, (kMaxOrder - 1) * sizeof(int));
            --tail_len_;
        }
        tail_[tail_len_++] = tok;
    }
    int copy_tail(int* ctx) const {
        std::memcpy(ctx, tail_, (size_t)tail_len_ * sizeof(int));
        return tail_len_;
    }

    // Probability that the target emits a draft of this class: it equals the argmax, and the argmax is selected.
    float p_hat(int cls) const { return std::clamp(stat_[cls].p * sample_.p, 0.0f, 1.0f); }

    // Rows that maximize expected tokens per ms, given the reach of each row in the order the rows are added:
    //   tokens(m) = 1 + reach[0] + .. + reach[m - 1],   rate(m) = tokens(m) / ms(1 + m)
    // against the step the session runs when SoloSpec passes (an MTP round when one was measured, else a serial step).
    int best_rows(const float* reach, int n) const {
        double best = 1.0 / cost_.ms(1);
        if (cost_.calibrated() && alt_rate_ > best) best = alt_rate_;
        int best_m = 0;
        double tokens = 1.0;
        for (int m = 1; m <= n; ++m) {
            tokens += (double)reach[m - 1];
            if (!((kCandidates >> m) & 1u)) continue;
            const double rate = tokens / cost_.ms(1 + m);
            if (rate > best) {
                best = rate;
                best_m = m;
            }
        }
        return best_m;
    }
    // Chain form: p[i] is the acceptance of draft i given the drafts before it.
    int choose_rows(const float* p, int n) const {
        float reach[kSoloSpecMaxDraft];
        float r = 1.0f;
        for (int i = 0; i < n; ++i) reach[i] = r *= p[i];
        return best_rows(reach, n);
    }

    int k_max_;
    bool adaptive_;
    std::vector<Entry> tab_;
    Stat stat_[kClasses];
    Stat sample_;  // how often the emitted token is the target's argmax (1 under greedy)
    SoloSpecCost cost_;
    double alt_rate_ = 0.0;
    int tail_[kMaxOrder] = {};
    int tail_len_ = 0;
    int carry_ = -1;
    long long generated_ = 0;
    int rounds_ = 0, drafted_ = 0, accepted_ = 0;
};

} // namespace xe2
