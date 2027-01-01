// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "index_cache.hpp"
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <gpu_sampler_filter.hpp>

namespace xe2::m5 {

enum class UniqueCloseTerminalPolicy : uint8_t {
    // Sound production default: if occ(state) never collapses to one, generation
    // fails closed instead of emitting an ambiguous edit target.
    FailClosed = 0,
    // Compatibility escape valve for legacy clients: permit a terminal close only
    // when EOF or the configured max-span makes further disambiguation impossible.
    // This mode is explicitly outside the Lean unique-close soundness theorem.
    PermitAmbiguousTerminal = 1,
};

struct TargetSubstringOptions {
    bool require_unique_close = false;          // `x-xe-require-unique-close`
    uint32_t max_span_bytes = 0;                // 0 = unlimited
    UniqueCloseTerminalPolicy terminal_policy = UniqueCloseTerminalPolicy::FailClosed;
};

enum class MaskRegime : uint8_t {
    HeavyPrecomputed = 0, // O(V/32) memcpy + sparse close/dangling (~0.8-1.5 us)
    LinearUnique,         // occ == 1 direct file_bytes walk (~0.7-1.2 us)
    MediumDfs,            // 2 <= occ <= T double-sided pruned (Trie x SAM) DFS
    AfterBackslash,       // Split escape '\' across BPE boundary
    UnicodeEscape,        // Split \uXXXX or UTF-16 surrogate pair across BPE boundary
};

class TargetSubstringCore {
public:
    TargetSubstringCore(std::shared_ptr<const LiveFileSamIndex> index,
                          OuterFollowMask outer_follow,
                          uint32_t min_target_bytes = 1,
                          TargetSubstringOptions options = {})
        : index_(std::move(index)),
          vocab_(index_->vocab),
          outer_(std::move(outer_follow)),
          min_target_bytes_(min_target_bytes),
          options_(options),
          mask_words_(static_cast<size_t>(vocab_->num_words), 0u) {
        dfs_stack_.reserve(1024);
    }

    TargetCursor save_state() const noexcept { return cursor_; }
    void restore_state(const TargetCursor& c) noexcept { cursor_ = c; }
    bool closed() const noexcept { return cursor_.closed(); }
    uint32_t matched_bytes() const noexcept { return cursor_.matched_bytes; }
    const std::string& outer_suffix_emitted() const noexcept { return outer_suffix_emitted_; }

    void reset() noexcept {
        cursor_ = {};
        outer_suffix_emitted_.clear();
    }

    // Advances cursor by one emitted raw file byte (in SAM or linear mode) with UTF-8 validation.
    bool advance_raw_byte(TargetCursor& c, uint8_t b) const noexcept {
        if (!utf8_step(b, c.utf8_rem, c.utf8_lead_hi)) return false;
        if (c.linear_mode()) {
            if (c.file_pos >= index_->file_bytes.size() ||
                static_cast<uint8_t>(index_->file_bytes[c.file_pos]) != b) return false;
            ++c.file_pos;
            ++c.matched_bytes;
            return true;
        }
        const int32_t nxt = index_->next_state(c.sam_state, b);
        if (nxt < 0) return false;
        ++c.matched_bytes;
        if (index_->nodes[nxt].occ == 1) {
            c.set_linear(true);
            c.file_pos = static_cast<uint32_t>(index_->nodes[nxt].first_pos + 1);
            c.sam_state = nxt;
        } else {
            c.sam_state = nxt;
        }
        return true;
    }

    // Simulates feeding JSON string bytes into `c`. Returns false if invalid.
    // If an unescaped '"' closes the string, sets c.closed() = true and stores remaining suffix in `closing_suffix`.
    bool simulate_json_bytes(TargetCursor& c, std::string_view bytes, std::string_view* closing_suffix = nullptr) const noexcept {
        if (c.closed()) return false;
        for (size_t i = 0; i < bytes.size(); ++i) {
            const uint8_t ch = static_cast<uint8_t>(bytes[i]);
            if (c.esc == EscapePhase::Normal) {
                if (ch < 0x20u) return false;
                if (ch == '"') {
                    if (c.utf8_rem != 0 || c.matched_bytes < min_target_bytes_ ||
                        !close_permitted_in_state(c)) return false;
                    c.set_closed(true);
                    if (closing_suffix) *closing_suffix = bytes.substr(i + 1);
                    return true;
                }
                if (ch == '\\') {
                    if (c.utf8_rem != 0) return false;
                    c.esc = EscapePhase::AfterBackslash;
                    continue;
                }
                if (!advance_raw_byte(c, ch)) return false;
            } else if (c.esc == EscapePhase::AfterBackslash) {
                const int ek = single_escape_index(ch);
                if (ek >= 0) {
                    if (!advance_raw_byte(c, kSingleEscapeByte[ek])) return false;
                    c.esc = EscapePhase::Normal;
                } else if (ch == 'u') {
                    c.esc = EscapePhase::UHex0;
                    c.u_accum = 0;
                } else {
                    return false;
                }
            } else if (c.esc >= EscapePhase::UHex0 && c.esc <= EscapePhase::UHex3) {
                const int hv = hex_digit_val(ch);
                if (hv < 0) return false;
                c.u_accum = static_cast<uint16_t>((c.u_accum << 4) | hv);
                if (c.esc == EscapePhase::UHex3) {
                    const uint16_t u = c.u_accum;
                    if (u >= 0xD800u && u <= 0xDBFFu) {
                        if (!index_->config.allow_unicode_escapes) return false;
                        c.high_surr = u;
                        c.esc = EscapePhase::SurrNeedBs;
                        c.u_accum = 0;
                    } else if (u >= 0xDC00u && u <= 0xDFFFu) {
                        return false;
                    } else {
                        if (!index_->config.allow_unicode_escapes &&
                            (u >= 0x20u || is_single_escapable_raw(static_cast<uint8_t>(u)))) return false;
                        uint8_t enc[4];
                        const int n = encode_utf8_cp(u, enc);
                        if (n <= 0) return false;
                        for (int k = 0; k < n; ++k) if (!advance_raw_byte(c, enc[k])) return false;
                        c.esc = EscapePhase::Normal;
                    }
                } else {
                    c.esc = static_cast<EscapePhase>(static_cast<uint8_t>(c.esc) + 1);
                }
            } else if (c.esc == EscapePhase::SurrNeedBs) {
                if (ch != '\\') return false;
                c.esc = EscapePhase::SurrNeedU;
            } else if (c.esc == EscapePhase::SurrNeedU) {
                if (ch != 'u') return false;
                c.esc = EscapePhase::SurrU0;
                c.u_accum = 0;
            } else { // SurrU0..SurrU3
                const int hv = hex_digit_val(ch);
                if (hv < 0) return false;
                c.u_accum = static_cast<uint16_t>((c.u_accum << 4) | hv);
                if (c.esc == EscapePhase::SurrU3) {
                    if (c.u_accum < 0xDC00u || c.u_accum > 0xDFFFu) return false;
                    const uint32_t cp = 0x10000u + ((static_cast<uint32_t>(c.high_surr - 0xD800u) << 10) |
                                                    static_cast<uint32_t>(c.u_accum - 0xDC00u));
                    uint8_t enc[4];
                    const int n = encode_utf8_cp(cp, enc);
                    if (n <= 0) return false;
                    for (int k = 0; k < n; ++k) if (!advance_raw_byte(c, enc[k])) return false;
                    c.high_surr = 0;
                    c.esc = EscapePhase::Normal;
                } else {
                    c.esc = static_cast<EscapePhase>(static_cast<uint8_t>(c.esc) + 1);
                }
            }
        }
        return true;
    }

protected:
    struct DfsFrame {
        int32_t tn;
        int32_t sn;
        uint32_t depth;
        uint8_t rem;
        uint8_t lead;
    };

    std::shared_ptr<const LiveFileSamIndex> index_;
    std::shared_ptr<const TargetVocabIndex> vocab_;
    OuterFollowMask outer_;
    uint32_t min_target_bytes_ = 1;
    TargetSubstringOptions options_{};
    TargetCursor cursor_{};
    std::string outer_suffix_emitted_;
    std::vector<uint32_t> mask_words_;
    mutable std::vector<DfsFrame> dfs_stack_;
    MaskRegime last_regime_ = MaskRegime::HeavyPrecomputed;

    static inline void set_bit(uint32_t* out, int32_t V, int32_t id) noexcept {
        if (id >= 0 && id < V) out[id >> 5] |= 1u << (id & 31);
    }
    static inline void clear_bit(uint32_t* out, int32_t V, int32_t id) noexcept {
        if (id >= 0 && id < V) out[id >> 5] &= ~(1u << (id & 31));
    }

    inline int32_t occurrence_count(const TargetCursor& c) const noexcept {
        if (c.linear_mode()) return 1;
        return index_->occurrence_count(c.sam_state);
    }

    inline bool terminal_close_exception_applies(const TargetCursor& c) const noexcept {
        if (options_.terminal_policy != UniqueCloseTerminalPolicy::PermitAmbiguousTerminal) return false;
        if (options_.max_span_bytes != 0 && c.matched_bytes >= options_.max_span_bytes) return true;
        if (c.linear_mode()) return c.file_pos >= index_->file_bytes.size();
        const int32_t sn = c.sam_state;
        if (sn < 0 || static_cast<size_t>(sn) + 1 >= index_->nodes.size()) return false;
        return index_->edge_end(sn) == index_->nodes[sn].edge_begin;
    }

    // Central exact unique-close predicate. In production FailClosed mode a close is
    // permitted iff the active suffix-automaton state has exactly one endpos entry.
    inline bool close_permitted_in_state(const TargetCursor& c) const noexcept {
        if (!options_.require_unique_close) return true;
        if (occurrence_count(c) == 1) return true;
        return terminal_close_exception_applies(c);
    }

    inline bool close_permitted_at_sam(int32_t sn, uint32_t total_matched_bytes) const noexcept {
        if (!options_.require_unique_close) return true;
        if (index_->occurrence_count(sn) == 1) return true;
        if (options_.terminal_policy != UniqueCloseTerminalPolicy::PermitAmbiguousTerminal) return false;
        if (options_.max_span_bytes != 0 && total_matched_bytes >= options_.max_span_bytes) return true;
        return sn >= 0 && static_cast<size_t>(sn) + 1 < index_->nodes.size() &&
               index_->edge_end(sn) == index_->nodes[sn].edge_begin;
    }

    // Heavy-state close bitsets are occurrence-agnostic. Re-simulate the short raw
    // prefix of a candidate closing token to obtain the exact post-prefix SAM state.
    inline bool closing_candidate_permitted(const ClosingTokenEntry& ce) const noexcept {
        if (!options_.require_unique_close) return true;
        TargetCursor c = cursor_;
        for (unsigned char b : ce.raw_prefix) {
            if (!advance_raw_byte(c, b)) return false;
        }
        return close_permitted_in_state(c);
    }

    // Checks if a token with leading UTF-8 continuation bytes is compatible with current utf8_rem.
    inline bool body_token_utf8_compatible(int32_t tid, uint8_t start_rem) const noexcept {
        const auto& m = vocab_->body_meta[tid];
        if (m.lead_cont_bytes == 0) return start_rem == 0;
        if (m.all_cont_bytes) return start_rem >= m.lead_cont_bytes;
        return start_rem == m.lead_cont_bytes;
    }

    inline void emit_body_node(uint32_t* out, int32_t V, const CompactByteTrie& trie, int32_t tn,
                               uint8_t start_rem, bool check_lead_cont) const noexcept {
        const auto& node = trie.nodes[tn];
        if (node.body_tok >= 0) {
            const int32_t tid = node.body_tok;
            if (!check_lead_cont || body_token_utf8_compatible(tid, start_rem)) set_bit(out, V, tid);
        } else if (node.body_tok <= -2) {
            const auto& ov = trie.body_overflow[-(node.body_tok + 2)].toks;
            for (int32_t tid : ov) {
                if (!check_lead_cont || body_token_utf8_compatible(tid, start_rem)) set_bit(out, V, tid);
            }
        }
    }

    // Direct linear walk along file_bytes[pos ..] (Regime 2 and occ==1 DFS leaves!)
    void walk_linear_into(uint32_t* out, int32_t V,
                          const CompactByteTrie& trie,
                          const std::vector<uint64_t>& outer_close_bits,
                          const std::vector<ClosingTokenEntry>& close_tbl,
                          const std::vector<DanglingTokenEntry>& dang_tbl,
                          uint32_t pos, uint32_t base_matched,
                          uint8_t start_rem, uint8_t start_lead,
                          bool allow_u, bool at_root_trie,
                          int32_t start_tn = 0, uint32_t start_depth = 0) const noexcept {
        const size_t N = index_->file_bytes.size();
        const bool check_lead = (start_rem > 0) && at_root_trie;

        // Dangling tokens with empty raw_prefix (only when starting at root with utf8_rem == 0)
        if (start_tn == 0 && start_rem == 0 && trie.nodes[0].extra_idx >= 0) {
            const auto& ex0 = trie.extras_vec[trie.nodes[0].extra_idx];
            for (uint32_t di = ex0.dang_begin; di < ex0.dang_end; ++di) {
                const uint32_t didx = trie.dang_indices[di];
                if (index_->has_valid_escape_after_pos(pos, dang_tbl[didx], allow_u)) {
                    set_bit(out, V, dang_tbl[didx].token_id);
                }
            }
        }

        int32_t tn = start_tn;
        uint8_t rem = start_rem, lead = start_lead;
        for (size_t d = 0; pos + d < N; ++d) {
            const uint8_t c = static_cast<uint8_t>(index_->file_bytes[pos + d]);
            if (!utf8_step(c, rem, lead)) break;
            tn = trie.child(tn, c);
            if (tn < 0) break;

            emit_body_node(out, V, trie, tn, start_rem, check_lead || (trie.nodes[tn].extra_flags & 4u));

            const auto& node = trie.nodes[tn];
            if (rem == 0 && node.extra_idx >= 0) {
                const auto& ex = trie.extras_vec[node.extra_idx];
                const uint32_t total_matched = base_matched + start_depth + static_cast<uint32_t>(d) + 1u;
                for (uint32_t ci = ex.close_begin; ci < ex.close_end; ++ci) {
                    const uint32_t cidx = trie.close_indices[ci];
                    const auto& ce = close_tbl[cidx];
                    if ((outer_close_bits[cidx >> 6] & (1ull << (cidx & 63))) &&
                        total_matched >= min_target_bytes_ &&
                        ce.lead_cont_bytes == start_rem) {
                        set_bit(out, V, ce.token_id);
                    }
                }
                for (uint32_t di = ex.dang_begin; di < ex.dang_end; ++di) {
                    const uint32_t didx = trie.dang_indices[di];
                    const auto& de = dang_tbl[didx];
                    if (de.lead_cont_bytes == start_rem &&
                        index_->has_valid_escape_after_pos(pos + d + 1, de, allow_u)) {
                        set_bit(out, V, de.token_id);
                    }
                }
            }
        }
    }

    // Checks if a dangling escape is completable starting from a SAM state `sn` (with utf8_rem == 0).
    bool sam_has_valid_escape(int32_t sn, const DanglingTokenEntry& de, bool allow_u) const noexcept {
        if (index_->nodes[sn].occ == 1) {
            return index_->has_valid_escape_after_pos(static_cast<size_t>(index_->nodes[sn].first_pos + 1), de, allow_u);
        }
        const uint32_t beg = index_->nodes[sn].edge_begin;
        const uint32_t end = index_->nodes[sn + 1].edge_begin;
        if (de.kind == ParsedJsonToken::Kind::DanglingBs) {
            for (uint32_t e = beg; e < end; ++e) {
                const uint8_t b = index_->edge_ch[e];
                if (is_single_escapable_raw(b)) return true;
                if (!allow_u) {
                    if (b < 0x20u) return true;
                } else {
                    if (b < 0x80u) return true;
                    // Multi-byte UTF-8 lead byte: verify complete UTF-8 sequence exists in SAM
                    if (sam_has_complete_utf8_from_edge(index_->edge_to[e], b)) return true;
                }
            }
            return false;
        }
        // DanglingU or DanglingSurr: enumerate reachable valid UTF-8 codepoints from sn
        return sam_has_matching_unicode_cp(sn, de, allow_u);
    }

    bool sam_has_complete_utf8_from_edge(int32_t s1, uint8_t b0) const noexcept {
        uint8_t rem = 0, lead = 0;
        if (!utf8_step(b0, rem, lead)) return false;
        if (rem == 0) return true;
        if (index_->nodes[s1].occ == 1) {
            size_t pos = static_cast<size_t>(index_->nodes[s1].first_pos + 1);
            while (rem > 0) {
                if (pos >= index_->file_bytes.size()) return false;
                if (!utf8_step(static_cast<uint8_t>(index_->file_bytes[pos++]), rem, lead)) return false;
            }
            return true;
        }
        return sam_utf8_dfs(s1, rem, lead);
    }

    bool sam_utf8_dfs(int32_t sn, uint8_t rem, uint8_t lead) const noexcept {
        if (rem == 0) return true;
        if (index_->nodes[sn].occ == 1) {
            size_t pos = static_cast<size_t>(index_->nodes[sn].first_pos + 1);
            while (rem > 0) {
                if (pos >= index_->file_bytes.size()) return false;
                if (!utf8_step(static_cast<uint8_t>(index_->file_bytes[pos++]), rem, lead)) return false;
            }
            return true;
        }
        const uint32_t beg = index_->nodes[sn].edge_begin;
        const uint32_t end = index_->nodes[sn + 1].edge_begin;
        for (uint32_t e = beg; e < end; ++e) {
            uint8_t r2 = rem, l2 = lead;
            if (utf8_step(index_->edge_ch[e], r2, l2)) {
                if (sam_utf8_dfs(index_->edge_to[e], r2, l2)) return true;
            }
        }
        return false;
    }

    // Collects all valid next Unicode codepoints reachable from (sn / linear pos) that match a predicate.
    template <class Fn>
    void for_each_next_codepoint(const TargetCursor& c, Fn&& fn) const {
        if (c.linear_mode()) {
            uint32_t cp = 0;
            const int n = decode_utf8_cp_at(index_->file_bytes, c.file_pos, cp);
            if (n > 0) {
                TargetCursor nxt = c;
                nxt.file_pos += static_cast<uint32_t>(n);
                nxt.matched_bytes += static_cast<uint32_t>(n);
                fn(cp, nxt);
            }
            return;
        }
        const int32_t sn = c.sam_state;
        const uint32_t beg = index_->nodes[sn].edge_begin;
        const uint32_t end = index_->nodes[sn + 1].edge_begin;
        for (uint32_t e = beg; e < end; ++e) {
            const uint8_t b0 = index_->edge_ch[e];
            const int32_t s1 = index_->edge_to[e];
            if (b0 < 0x80u) {
                TargetCursor nxt = c;
                nxt.matched_bytes += 1;
                if (index_->nodes[s1].occ == 1) {
                    nxt.set_linear(true);
                    nxt.file_pos = static_cast<uint32_t>(index_->nodes[s1].first_pos + 1);
                }
                nxt.sam_state = s1;
                fn(static_cast<uint32_t>(b0), nxt);
            } else {
                uint8_t rem = 0, lead = 0;
                if (!utf8_step(b0, rem, lead)) continue;
                const uint32_t cp_init = (rem == 1) ? (b0 & 0x1Fu) : (rem == 2) ? (b0 & 0x0Fu) : (b0 & 0x07u);
                TargetCursor c1 = c;
                c1.matched_bytes += 1;
                if (index_->nodes[s1].occ == 1) {
                    c1.set_linear(true);
                    c1.file_pos = static_cast<uint32_t>(index_->nodes[s1].first_pos + 1);
                }
                c1.sam_state = s1;
                collect_utf8_cp_rec(c1, cp_init, rem, lead, fn);
            }
        }
    }

    template <class Fn>
    void collect_utf8_cp_rec(const TargetCursor& c, uint32_t cp, uint8_t rem, uint8_t lead, Fn&& fn) const {
        if (rem == 0) {
            fn(cp, c);
            return;
        }
        if (c.linear_mode()) {
            TargetCursor nxt = c;
            while (rem > 0) {
                if (nxt.file_pos >= index_->file_bytes.size()) return;
                const uint8_t b = static_cast<uint8_t>(index_->file_bytes[nxt.file_pos]);
                if (!utf8_step(b, rem, lead)) return;
                cp = (cp << 6) | (b & 0x3Fu);
                ++nxt.file_pos;
                ++nxt.matched_bytes;
            }
            fn(cp, nxt);
            return;
        }
        const uint32_t beg = index_->nodes[c.sam_state].edge_begin;
        const uint32_t end = index_->nodes[c.sam_state + 1].edge_begin;
        for (uint32_t e = beg; e < end; ++e) {
            uint8_t r2 = rem, l2 = lead;
            const uint8_t b = index_->edge_ch[e];
            if (!utf8_step(b, r2, l2)) continue;
            const int32_t s2 = index_->edge_to[e];
            TargetCursor nxt = c;
            nxt.matched_bytes += 1;
            if (index_->nodes[s2].occ == 1) {
                nxt.set_linear(true);
                nxt.file_pos = static_cast<uint32_t>(index_->nodes[s2].first_pos + 1);
            }
            nxt.sam_state = s2;
            collect_utf8_cp_rec(nxt, (cp << 6) | (b & 0x3Fu), r2, l2, fn);
        }
    }

    bool sam_has_matching_unicode_cp(int32_t sn, const DanglingTokenEntry& de, bool allow_u) const noexcept {
        TargetCursor tmp;
        tmp.sam_state = sn;
        bool found = false;
        for_each_next_codepoint(tmp, [&](uint32_t cp, const TargetCursor&) {
            if (found) return;
            if (de.kind == ParsedJsonToken::Kind::DanglingU) {
                if (!allow_u && (cp >= 0x20u || is_single_escapable_raw(static_cast<uint8_t>(cp)))) return;
                const uint16_t unit = (cp < 0x10000u)
                                          ? static_cast<uint16_t>(cp)
                                          : static_cast<uint16_t>(0xD800u + ((cp - 0x10000u) >> 10));
                const int shift = 4 * (4 - de.u_hex_count);
                if ((unit >> shift) == de.u_accum) found = true;
            } else if (de.kind == ParsedJsonToken::Kind::DanglingSurr) {
                if (!allow_u || cp < 0x10000u) return;
                const uint16_t hi = static_cast<uint16_t>(0xD800u + ((cp - 0x10000u) >> 10));
                if (hi != de.high_surr) return;
                if (de.end_phase == EscapePhase::SurrNeedBs || de.end_phase == EscapePhase::SurrNeedU) {
                    found = true;
                    return;
                }
                const uint16_t lo = static_cast<uint16_t>(0xDC00u + ((cp - 0x10000u) & 0x3FFu));
                const int shift = 4 * (4 - de.u_hex_count);
                if ((lo >> shift) == de.u_accum) found = true;
            }
        });
        return found;
    }

    bool dangling_valid_from_cursor(const TargetCursor& c, const DanglingTokenEntry& de, bool allow_u) const noexcept {
        if (c.linear_mode()) return index_->has_valid_escape_after_pos(c.file_pos, de, allow_u);
        return sam_has_valid_escape(c.sam_state, de, allow_u);
    }

};


} // namespace xe2::m5
