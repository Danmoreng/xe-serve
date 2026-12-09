// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace xe2 {

constexpr int kMaxDraftNodes = 16;

// Structured draft tree (covers linear chains as parent[i] = i - 1 and arbitrary trees up to 15 draft nodes).
// Node 0 is always the committed root token; draft proposals occupy indices [1..num_draft].
struct DraftTree {
    int num_draft = 0;
    int tier_id = 0; // 0 = SuffixDrafter, 1 = DFlash/DFlash2, 2 = EAGLE-3/MTP
    std::array<int, kMaxDraftNodes> tokens{};     // draft token IDs at [1..num_draft]
    std::array<int, kMaxDraftNodes> parent{};     // parent node index in [0..i-1]
    std::array<int, kMaxDraftNodes> depth{};      // depth from root (root=0, direct child=1, ...)
    std::array<float, kMaxDraftNodes> score{};    // cumulative log-prob / acceptance estimate
    std::array<uint16_t, kMaxDraftNodes> mask{};  // bit j set iff node j is an ancestor of node i (incl. i)
};

// Post-verification feedback passed back to drafters (supports online EWMA & future DFlow rejected-state reuse).
struct VerifyFeedback {
    int num_draft = 0;
    int num_accepted = 0;
    std::array<int, kMaxDraftNodes> accepted_nodes{}; // node indices along accepted path (root=0 first)
    const void* target_hidden_taps = nullptr;         // optional GPU ptr for neural drafters
    double verify_ms = 0.0;
    int unique_experts = 0;
};

// Unified Draft-Verify interface baked into xe2-serve (ADR-001).
// Owns single-source-of-truth committed token history via ingest().
class IDrafter {
public:
    virtual ~IDrafter() = default;
    virtual void reset() = 0;
    virtual void ingest(const int* tokens, size_t n) = 0;
    virtual DraftTree propose(int max_nodes) = 0;
    virtual void on_verify_result(const VerifyFeedback& /*fb*/) {}
};

// Result of an n-gram suffix lookup against the committed history (optionally extended by a
// speculative draft prefix). match_len records the longest exact n-gram matched in [min_n..max_n].
struct SuffixMatch {
    int num_draft = 0;
    int match_len = 0;
    std::array<int, kMaxDraftNodes> tokens{}; // continuation tokens at [0..num_draft-1]
};

// Tier 0: Zero-VRAM Universal Suffix / N-gram Prompt Lookup Drafter (PLD).
// Indexes all n-grams (n = min_n..max_n) from committed prompt + generated stream in O(1) CPU time.
// Verifies exact token equality on 64-bit FNV-1a hash hits (no false matches).
class SuffixDrafter final : public IDrafter {
    int min_n_;
    int max_n_;
    std::vector<int> stream_;
    std::vector<std::unordered_map<uint64_t, size_t>> tables_;

    static uint64_t hash_ngram(const int* ptr, int n) {
        uint64_t h = 14695981039346656037ULL;
        for (int i = 0; i < n; ++i) {
            h ^= (uint64_t)(uint32_t)ptr[i];
            h *= 1099511628211ULL;
        }
        return h;
    }

public:
    explicit SuffixDrafter(int min_n = 2, int max_n = 5)
        : min_n_(min_n), max_n_(max_n), tables_(max_n + 1) {}

    size_t size() const { return stream_.size(); }

    void reset() override {
        stream_.clear();
        for (auto& t : tables_) t.clear();
    }

    void ingest(const int* tokens, size_t n) override {
        for (size_t i = 0; i < n; ++i) {
            stream_.push_back(tokens[i]);
            size_t len = stream_.size();
            for (int k = min_n_; k <= max_n_; ++k) {
                if (len >= (size_t)k + 1) {
                    size_t end_pos = len - 2;
                    uint64_t h = hash_ngram(&stream_[end_pos + 1 - k], k);
                    tables_[k][h] = end_pos;
                }
            }
        }
    }

    // Match the tail of (stream_ || ext[0..ext_len-1]) against the indexed committed stream_.
    // Returns up to max_draft continuation tokens (0 GPU cost) and the exact matched n-gram length.
    // Supports periodic continuation into ext / emitted tokens when a repeating pattern matches near the tail.
    SuffixMatch match_tail(const int* ext, int ext_len, int max_draft, int min_match_n = 0) const {
        SuffixMatch res;
        const int cap = std::min(max_draft, kMaxDraftNodes - 1);
        const int lo_n = std::max(min_n_, min_match_n);
        if (cap <= 0 || ext_len < 0) return res;
        const size_t s_len = stream_.size();
        const size_t tot_len = s_len + (size_t)ext_len;
        if (s_len < (size_t)lo_n + 1 || tot_len < (size_t)lo_n) return res;

        auto tok_at = [&](size_t idx) -> int {
            return (idx < s_len) ? stream_[idx] : ext[idx - s_len];
        };

        std::array<int, 32> qbuf{};
        const int hi_n = std::min({max_n_, (int)tot_len, (int)qbuf.size()});
        for (int n = hi_n; n >= lo_n; --n) {
            const size_t q0 = tot_len - (size_t)n;
            for (int j = 0; j < n; ++j) qbuf[(size_t)j] = tok_at(q0 + (size_t)j);
            const uint64_t h = hash_ngram(qbuf.data(), n);
            const auto it = tables_[(size_t)n].find(h);
            if (it == tables_[(size_t)n].end()) continue;

            const size_t match_end = it->second;
            if (match_end + 1 < (size_t)n || match_end + 1 >= s_len) continue;
            // Verify exact token equality to prevent FNV-1a collision waste.
            bool exact = true;
            for (int j = 0; j < n; ++j) {
                if (stream_[match_end + 1 - (size_t)n + (size_t)j] != qbuf[(size_t)j]) {
                    exact = false;
                    break;
                }
            }
            if (!exact) continue;

            const size_t src0 = match_end + 1;
            const size_t period = tot_len - src0;
            if (period == 0) continue;
            // Cap at available history unless the match is a genuine repeating pattern (n >= 4).
            const int take = (n >= 4) ? cap : std::min<int>(cap, (int)std::min<size_t>((size_t)cap, period));
            if (take <= 0) continue;

            res.num_draft = take;
            res.match_len = n;
            for (int j = 0; j < take; ++j) {
                const size_t p = src0 + (size_t)j;
                res.tokens[(size_t)j] = (p < tot_len) ? tok_at(p) : res.tokens[p - tot_len];
            }
            return res;
        }
        return res;
    }

    DraftTree propose(int max_nodes) override {
        DraftTree tree;
        tree.tier_id = 0;
        tree.parent[0] = -1;
        tree.depth[0] = 0;
        tree.mask[0] = 1u;

        int cap = std::min(max_nodes, kMaxDraftNodes - 1);
        if (cap <= 0 || stream_.size() < (size_t)min_n_) return tree;

        for (int n = std::min(max_n_, (int)stream_.size()); n >= min_n_; --n) {
            const int* query = &stream_[stream_.size() - (size_t)n];
            uint64_t h = hash_ngram(query, n);
            auto it = tables_[n].find(h);
            if (it == tables_[n].end()) continue;

            size_t match_end = it->second;
            if (match_end + 1 < (size_t)n || match_end + 1 >= stream_.size()) continue;
            // Verify exact token equality to prevent FNV-1a collision waste
            bool exact = true;
            for (int j = 0; j < n; ++j) {
                if (stream_[match_end + 1 - (size_t)n + (size_t)j] != query[j]) {
                    exact = false;
                    break;
                }
            }
            if (!exact) continue;

            size_t avail = stream_.size() - (match_end + 1);
            int take = std::min<int>(cap, (int)avail);
            if (take <= 0) continue;

            tree.num_draft = take;
            uint16_t m = 1u;
            for (int j = 1; j <= take; ++j) {
                m |= (uint16_t)(1u << j);
                tree.tokens[j] = stream_[match_end + (size_t)j];
                tree.parent[j] = j - 1;
                tree.depth[j] = j;
                tree.score[j] = 1.0f;
                tree.mask[j] = m;
            }
            return tree;
        }
        return tree;
    }
};

} // namespace xe2
