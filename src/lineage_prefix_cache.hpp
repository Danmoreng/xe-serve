// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace xe2 {

// Breakpoints inside a prompt (strictly between cached_prefix and prompt_len) where a single-slot
// lineage prefix cache should capture lightweight host checkpoints.
//
// Why these three positions matter for real agentic / multi-turn workloads:
//   1. `system_prefix_tokens`: shared system prompt + tool schema boundary across separate sessions.
//   2. `prompt_len - 1` when `prompt.back() == think_open_id`: many coding agents strip `<think>...</think>`
//      from prior assistant turns before sending Turn N+1, so Turn N+1 diverges right BEFORE `<think>`.
//      Snapping at `prompt_len - 1` turns a 0% miss into a 99.99% hit (~35x faster TTFT).
//   3. `prompt_len`: prompt-end fallback when no pre-think split applies (e.g. --no-think or plain chat).
struct LineageBreakpoints {
    int system_pos = 0;    // 0 = disabled
    int pre_think_pos = 0; // 0 = disabled (otherwise prompt_len - 1)
    int history_think_pos = 0; // 0 = disabled (otherwise the last reasoning block inside the prompt, see below)
    bool capture_prompt_end = false;
};

inline LineageBreakpoints plan_lineage_breakpoints(const std::vector<int>& prompt,
                                                   int matched_len,
                                                   int system_prefix_tokens,
                                                   int think_open_id,
                                                   bool allow_checkpoints) {
    LineageBreakpoints bp;
    if (!allow_checkpoints) return bp;
    const int n = (int)prompt.size();
    if (n < 2) return bp;

    // System+tools boundary: split whenever the suffix leaves at least one token to evaluate.
    // A short user turn still benefits: the next session restores the system snapshot instead of
    // re-prefilling it.
    if (system_prefix_tokens > matched_len &&
        system_prefix_tokens >= 1024 &&
        n - system_prefix_tokens >= 1) {
        bp.system_pos = system_prefix_tokens;
    }

    // Reasoning of the latest assistant turn: clients often send it once and drop it on the next call, so that call
    // shares the prompt only up to this block. Without a checkpoint here it would fall back to the system boundary.
    if (think_open_id >= 0) {
        for (int i = n - 2; i > std::max(matched_len, bp.system_pos); --i) {
            if (prompt[(size_t)i] != think_open_id) continue;
            bp.history_think_pos = i;
            break;
        }
    }

    // Pre-think boundary: right before a trailing `<think>` open token on multi-token prompts.
    if (n >= 16 && think_open_id >= 0 && prompt.back() == think_open_id && matched_len < n - 1) {
        bp.pre_think_pos = n - 1;
    } else if (matched_len < n) {
        bp.capture_prompt_end = true;
    }
    return bp;
}

// Single-slot lineage prefix cache for engines whose large KV caches (DeepSeek-V4.1 compressed KV +
// indexer keys, GLM-5.3 sparse MLA KV + indexer keys) remain resident in VRAM indexed by position
// 0..pos-1 while only compact recurrent/ring state (5–85 MiB) is snapshotted in host RAM.
//
// Invariant:
//   - Every stored checkpoint `c` has `c.tokens` as a strict prefix of `live_tokens_`
//     (and strictly ascending lengths `ckpt[0].len < ckpt[1].len < ... <= live_tokens_.size()`).
//   - Therefore VRAM KV rows `0 .. c.tokens.size()-1` are guaranteed untouched as long as we have
//     only appended tokens >= `c.tokens.size()`.
//   - When restoring checkpoint `c`, all deeper checkpoints (`len > c.tokens.size()`) are dropped
//     before suffix prefill overwrites VRAM rows `>= c.tokens.size()`.
//   - On any aborted/failed forward, call `invalidate_live()` (fail-closed) so corrupted GPU state
//     is never reused.
template <typename SnapshotT>
class LineagePrefixCache {
public:
    enum class MatchKind { Miss, Live, Snapshot };

    struct Match {
        MatchKind kind = MatchKind::Miss;
        int matched_len = 0;
        const SnapshotT* snapshot = nullptr;
        int miss_pos = -1;
        std::string miss_reason;
    };

    explicit LineagePrefixCache(bool enabled = true, uint64_t max_bytes = 512ULL << 20, size_t max_checkpoints = 4)
        : enabled_(enabled), max_bytes_(max_bytes), max_checkpoints_(max_checkpoints) {}

    bool enabled() const { return enabled_; }
    uint64_t max_bytes() const { return max_bytes_; }
    uint64_t cur_bytes() const { return byte_counter().load(std::memory_order_relaxed); }
    size_t num_checkpoints() const { return checkpoints_.size(); }
    bool live_valid() const { return live_valid_; }
    int live_len() const { return (int)live_tokens_.size(); }

    // Counters for observability / telemetry.
    uint64_t hits_live = 0;
    uint64_t hits_snap = 0;
    uint64_t misses = 0;
    uint64_t saved_tokens = 0;

    static int lcp_len(const std::vector<int>& a, const std::vector<int>& b, int limit) {
        const int lim = std::min({(int)a.size(), (int)b.size(), limit});
        int i = 0;
        while (i < lim && a[(size_t)i] == b[(size_t)i]) ++i;
        return i;
    }

    // One conversation: its checkpoints and the live tokens. LineageParkingLot moves it out of the cache and back.
    struct Entry {
        std::vector<int> tokens;
        bool has_spec = false;
        uint64_t bytes = 0;
        SnapshotT snap;
    };
    struct Lineage {
        std::vector<Entry> checkpoints;
        std::vector<int> live_tokens;
        bool live_has_spec = false;
        bool live_valid = false;
        uint64_t bytes() const {
            uint64_t b = 0;
            for (const auto& c : checkpoints) b += c.bytes;
            return b;
        }
        int reusable_len(const std::vector<int>& prompt, bool need_spec) const {
            return LineagePrefixCache::longest_reusable(checkpoints, live_tokens, live_valid && (!need_spec || live_has_spec),
                                                        prompt, need_spec);
        }
    };

    // Moves the whole lineage out and leaves the cache empty.
    Lineage take_lineage() {
        Lineage l{std::move(checkpoints_), std::move(live_tokens_), live_has_spec_, live_valid_};
        clear();
        return l;
    }
    void put_lineage(Lineage l) {
        clear();
        if (!enabled_) return;
        checkpoints_ = std::move(l.checkpoints);
        live_tokens_ = std::move(l.live_tokens);
        live_has_spec_ = l.live_has_spec;
        live_valid_ = l.live_valid;
        uint64_t b = 0;
        for (const auto& c : checkpoints_) b += c.bytes;
        byte_counter().store(b, std::memory_order_relaxed);
    }
    // Copy of the checkpoints of at most `max_len` tokens: the part another conversation shares with this one.
    Lineage shared_prefix(int max_len) const {
        Lineage l;
        for (const auto& c : checkpoints_)
            if ((int)c.tokens.size() <= max_len) l.checkpoints.push_back(c);
        return l;
    }
    const std::vector<int>& live_tokens() const { return live_tokens_; }
    bool live_has_spec() const { return live_has_spec_; }

    // Tokens match_and_prepare() could reuse, without changing anything.
    int reusable_len(const std::vector<int>& prompt, bool need_spec = false) const {
        return enabled_ ? longest_reusable(checkpoints_, live_tokens_, live_valid_ && (!need_spec || live_has_spec_),
                                           prompt, need_spec) : 0;
    }

    // Deepest checkpoint that is a strict prefix of `prompt`. The KV rows below `len` belong to this cache's slot, so
    // another slot can only use the snapshot together with a copy of those rows. `snap` is valid until the next change.
    struct Shareable {
        int len = 0;
        bool has_spec = false;
        uint64_t bytes = 0;
        const SnapshotT* snap = nullptr;
    };
    Shareable shareable(const std::vector<int>& prompt, bool need_spec) const {
        if (!enabled_) return {};
        for (size_t i = checkpoints_.size(); i-- > 0;) {
            const Entry& c = checkpoints_[i];
            const int len = (int)c.tokens.size();
            if (len >= (int)prompt.size() || (need_spec && !c.has_spec)) continue;
            if (lcp_len(c.tokens, prompt, len) == len) return {len, c.has_spec, c.bytes, &c.snap};
        }
        return {};
    }

    template <typename Fn>
    void for_each_checkpoint(Fn&& fn) const {
        for (const auto& c : checkpoints_) fn(c.snap, c.bytes);
    }

    // Longest sequence held here: what a prompt that does not continue it would push out.
    int held_tokens() const {
        size_t n = live_valid_ ? live_tokens_.size() : 0;
        for (const auto& c : checkpoints_) n = std::max(n, c.tokens.size());
        return (int)n;
    }

    // Find the longest reusable strict prefix (< prompt.size()) of `prompt`.
    // Must leave at least 1 token to evaluate so the engine produces logits for the first output token.
    // On a Snapshot hit, returns a pointer into an internal stable copy (copied out by caller before
    // any subsequent mutation) and truncates deeper lineage checkpoints that will be overwritten.
    // A caller can reject numerically incompatible splits before any restore
    // or truncation. Continue looking for the deepest compatible ancestor.
    Match match_and_prepare(const std::vector<int>& prompt, bool need_spec, SnapshotT* out_snap,
                            const std::function<bool(int)>& can_resume = {}) {
        Match m;
        if (!enabled_) {
            clear();
            m.miss_pos = -1;
            return m;
        }
        const int n_prompt = (int)prompt.size();
        if (n_prompt <= 1) {
            clear();
            m.miss_pos = 0;
            m.miss_reason = "empty";
            ++misses;
            return m;
        }

        // 1. Live VRAM extension (zero H2D restore!).
        if (live_valid_ && (!need_spec || live_has_spec_) &&
            !live_tokens_.empty() && (int)live_tokens_.size() < n_prompt) {
            const int n_live = (int)live_tokens_.size();
            if (lcp_len(live_tokens_, prompt, n_live) == n_live && (!can_resume || can_resume(n_live))) {
                m.kind = MatchKind::Live;
                m.matched_len = n_live;
                ++hits_live;
                saved_tokens += (uint64_t)n_live;
                return m;
            }
        }

        // 2. Deepest matching host-RAM lineage checkpoint.
        bool saw_mode_mismatch = false;
        int best_lcp = 0;
        if (live_valid_ && !live_tokens_.empty()) {
            best_lcp = std::max(best_lcp, lcp_len(live_tokens_, prompt, n_prompt - 1));
            if (need_spec && !live_has_spec_ && best_lcp == (int)live_tokens_.size()) saw_mode_mismatch = true;
        }
        for (int i = (int)checkpoints_.size() - 1; i >= 0; --i) {
            const auto& c = checkpoints_[(size_t)i];
            const int clen = (int)c.tokens.size();
            if (clen <= 0) continue;
            const int common = lcp_len(c.tokens, prompt, std::min(clen, n_prompt - 1));
            best_lcp = std::max(best_lcp, common);
            if (clen < n_prompt && common == clen && (!can_resume || can_resume(clen))) {
                if (need_spec && !c.has_spec) {
                    saw_mode_mismatch = true;
                    continue;
                }
                if (out_snap) *out_snap = c.snap;
                // Truncate lineage after `clen` because upcoming suffix prefill overwrites VRAM >= clen.
                truncate_after(clen);
                live_tokens_ = c.tokens;
                live_has_spec_ = c.has_spec;
                live_valid_ = true;
                m.kind = MatchKind::Snapshot;
                m.matched_len = clen;
                m.snapshot = out_snap;
                ++hits_snap;
                saved_tokens += (uint64_t)clen;
                return m;
            }
        }

        // 3. Miss: upcoming fresh prefill from 0 overwrites VRAM from position 0.
        const bool was_empty = !live_valid_ && checkpoints_.empty();
        m.miss_pos = was_empty ? 0 : best_lcp;
        m.miss_reason = was_empty ? "empty" : (saw_mode_mismatch ? "mode_mismatch_spec" : "token_mismatch");
        clear();
        ++misses;
        return m;
    }

    // Record a lightweight boundary checkpoint along the active lineage.
    // Preserves strict ascending length order and enforces `max_bytes_` and `max_checkpoints_`.
    bool record_checkpoint(const std::vector<int>& tokens_prefix, bool has_spec, uint64_t bytes, SnapshotT snap) {
        if (!enabled_ || max_bytes_ == 0 || max_checkpoints_ == 0) return false;
        if (tokens_prefix.empty() || bytes > max_bytes_) return false;
        const int len = (int)tokens_prefix.size();

        // Remove any existing checkpoint at >= len so strict ascending lineage invariant holds.
        truncate_after(len - 1);

        // Enforce checkpoint count & byte budget; prefer keeping the earliest (system) checkpoint when evicting.
        while (!checkpoints_.empty() &&
               (checkpoints_.size() >= max_checkpoints_ || cur_bytes() + bytes > max_bytes_)) {
            const size_t victim = (checkpoints_.size() >= 2) ? 1 : 0;
            byte_counter().fetch_sub(checkpoints_[victim].bytes, std::memory_order_relaxed);
            checkpoints_.erase(checkpoints_.begin() + (ptrdiff_t)victim);
        }
        if (cur_bytes() + bytes > max_bytes_) return false;

        checkpoints_.push_back(Entry{tokens_prefix, has_spec, bytes, std::move(snap)});
        byte_counter().fetch_add(bytes, std::memory_order_relaxed);
        return true;
    }

    // Commit live VRAM state at the end of a completed turn.
    void set_live(std::vector<int> tokens, bool has_spec) {
        if (!enabled_) return;
        // Drop any checkpoint that is no longer a prefix of `tokens`.
        const int n = (int)tokens.size();
        size_t keep = 0;
        while (keep < checkpoints_.size()) {
            const int clen = (int)checkpoints_[keep].tokens.size();
            if (clen > n || lcp_len(checkpoints_[keep].tokens, tokens, clen) != clen) break;
            ++keep;
        }
        while (checkpoints_.size() > keep) {
            byte_counter().fetch_sub(checkpoints_.back().bytes, std::memory_order_relaxed);
            checkpoints_.pop_back();
        }
        live_tokens_ = std::move(tokens);
        live_has_spec_ = has_spec;
        live_valid_ = true;
    }

    // Fail-closed invalidation of the in-flight live state only. Host checkpoints are immutable snapshots of
    // prefixes already committed; subsequent prefill only writes VRAM rows >= the matched prefix, so those rows
    // stay valid even when the current request aborts or throws.
    void invalidate_live() {
        live_tokens_.clear();
        live_has_spec_ = false;
        live_valid_ = false;
    }

    // Full reset (eviction, layout change, or a fresh prefill from position 0 that overwrites every row).
    void invalidate_all() { clear(); }

    void clear() {
        checkpoints_.clear();
        byte_counter().store(0, std::memory_order_relaxed);
        live_tokens_.clear();
        live_has_spec_ = false;
        live_valid_ = false;
    }

private:
    // Same rule as match_and_prepare(): the live tokens first, then the deepest checkpoint that is a strict prefix.
    static int longest_reusable(const std::vector<Entry>& checkpoints, const std::vector<int>& live, bool live_ok,
                                const std::vector<int>& prompt, bool need_spec) {
        const int n = (int)prompt.size(), n_live = (int)live.size();
        if (live_ok && n_live > 0 && n_live < n && lcp_len(live, prompt, n_live) == n_live) return n_live;
        for (size_t i = checkpoints.size(); i-- > 0;) {
            const int len = (int)checkpoints[i].tokens.size();
            if ((!need_spec || checkpoints[i].has_spec) && len < n && lcp_len(checkpoints[i].tokens, prompt, len) == len)
                return len;
        }
        return 0;
    }

    std::atomic_ref<uint64_t> byte_counter() const noexcept { return std::atomic_ref<uint64_t>(cur_bytes_); }

    void truncate_after(int max_len) {
        while (!checkpoints_.empty() && (int)checkpoints_.back().tokens.size() > max_len) {
            byte_counter().fetch_sub(checkpoints_.back().bytes, std::memory_order_relaxed);
            checkpoints_.pop_back();
        }
    }

    bool enabled_ = true;
    uint64_t max_bytes_ = 512ULL << 20;
    size_t max_checkpoints_ = 4;
    // Only this gauge is thread-safe for concurrent readers; the owner remains the sole writer of the cache.
    alignas(std::atomic_ref<uint64_t>::required_alignment) mutable uint64_t cur_bytes_ = 0;
    std::vector<Entry> checkpoints_;
    std::vector<int> live_tokens_;
    bool live_has_spec_ = false;
    bool live_valid_ = false;
};

} // namespace xe2
