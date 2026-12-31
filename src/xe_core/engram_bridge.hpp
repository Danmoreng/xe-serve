// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// xe-core v2: clean-room cross-model conditional memory (Engram) bridge and fail-closed
// Layer-1 sparse gated injection contract.
//
// Original Apache-2.0 implementation built from first principles:
//   * DonorByteTrie + Utf8SuffixBridge: causal UTF-8 trailing-suffix retokenization from
//     recipient token pieces into donor canonical IDs and 64-bit N-gram hash row indices,
//     matching xe-serve's DsEngramHash floor-modulo arithmetic with zero hot-path allocations.
//   * EngramGraftConfig + engram_validate_adapter_tensors: fail-closed Layer-1 adapter contract
//     with post-sigmoid trunk-stream masking (multi-stream residual backbones) and hard
//     threshold sentinel gating max(0, g - tau) so untouched tokens/streams stay bit-exact.
//
// Pure C++20, zero virtual dispatch, zero Level-Zero dependency, zero model-specific
// identifiers, zero <string>/<iostream>/<mutex>/<unordered_map>/<functional> includes.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string_view>
#include <vector>

namespace xe2::core {

inline constexpr uint32_t kEngramMaxNgram = 8;
inline constexpr uint32_t kEngramMaxStreams = 16;
inline constexpr uint32_t kEngramMaxSuffixBytes = 512;
inline constexpr uint32_t kEngramDefaultSuffixBytes = 128;
inline constexpr uint32_t kEngramMinSuffixBytes = 16;
inline constexpr uint32_t kEngramMaxPieceBytes = 256;
inline constexpr int32_t kEngramInvalidToken = -1;

enum class EngramBridgeStatus : uint8_t {
    Ok = 0,
    Disabled,
    InvalidConfig,
    InvalidLayer,
    InvalidDim,
    InvalidStreamMask,
    InvalidTau,
    InvalidAlpha,
    InvalidEps,
    InvalidSuffixBytes,
    InvalidAdapterRank,
    InvalidVocab,
    InvalidHashSpec,
    InvalidTokenId,
    InvalidTensorSchema,
    DuplicateTensor,
    MissingTensor,
    TensorShapeMismatch,
    TensorDtypeMismatch,
    UnmappedByte,
    OutputTooSmall,
    NullPointer,
};

constexpr const char* engram_bridge_status_str(EngramBridgeStatus s) noexcept {
    switch (s) {
        case EngramBridgeStatus::Ok: return "ok";
        case EngramBridgeStatus::Disabled: return "disabled";
        case EngramBridgeStatus::InvalidConfig: return "invalid config";
        case EngramBridgeStatus::InvalidLayer: return "invalid layer index";
        case EngramBridgeStatus::InvalidDim: return "invalid dimension";
        case EngramBridgeStatus::InvalidStreamMask: return "invalid trunk stream mask";
        case EngramBridgeStatus::InvalidTau: return "invalid gate threshold tau";
        case EngramBridgeStatus::InvalidAlpha: return "invalid adapter scale alpha";
        case EngramBridgeStatus::InvalidEps: return "invalid norm epsilon";
        case EngramBridgeStatus::InvalidSuffixBytes: return "invalid max_suffix_bytes";
        case EngramBridgeStatus::InvalidAdapterRank: return "invalid adapter rank";
        case EngramBridgeStatus::InvalidVocab: return "invalid packed vocabulary";
        case EngramBridgeStatus::InvalidHashSpec: return "invalid donor hash specification";
        case EngramBridgeStatus::InvalidTokenId: return "token id out of range";
        case EngramBridgeStatus::InvalidTensorSchema: return "invalid or unknown adapter tensor";
        case EngramBridgeStatus::DuplicateTensor: return "duplicate adapter tensor name";
        case EngramBridgeStatus::MissingTensor: return "missing required adapter tensor";
        case EngramBridgeStatus::TensorShapeMismatch: return "adapter tensor shape mismatch";
        case EngramBridgeStatus::TensorDtypeMismatch: return "adapter tensor dtype mismatch";
        case EngramBridgeStatus::UnmappedByte: return "unmapped byte in donor vocabulary";
        case EngramBridgeStatus::OutputTooSmall: return "output buffer too small";
        case EngramBridgeStatus::NullPointer: return "unexpected null pointer";
    }
    return "unknown";
}

// ---------------------------------------------------------------- Packed UTF-8 vocabulary

// Zero-copy CSR view over a tokenizer's raw byte pieces.
// Token t owns bytes [offsets[t], offsets[t + 1]), with offsets.size() == vocab_size + 1.
// Optional is_special[t] != 0 marks control/special/image tokens that reset causal history.
struct PackedByteVocab {
    std::span<const uint8_t> bytes{};
    std::span<const uint32_t> offsets{};
    std::span<const uint8_t> is_special{};

    constexpr size_t vocab_size() const noexcept {
        return offsets.size() > 0 ? offsets.size() - 1 : 0;
    }
    constexpr bool valid_id(int32_t id) const noexcept {
        return id >= 0 && static_cast<size_t>(id) < vocab_size();
    }
    constexpr bool special(int32_t id) const noexcept {
        return !is_special.empty() && static_cast<size_t>(id) < is_special.size() &&
               is_special[static_cast<size_t>(id)] != 0;
    }
    constexpr std::span<const uint8_t> piece(int32_t id) const noexcept {
        const auto i = static_cast<size_t>(id);
        return bytes.subspan(offsets[i], offsets[i + 1] - offsets[i]);
    }
};

inline EngramBridgeStatus engram_validate_packed_vocab(const PackedByteVocab& v) noexcept {
    if (v.offsets.size() < 2 || v.offsets[0] != 0) return EngramBridgeStatus::InvalidVocab;
    for (size_t i = 0; i + 1 < v.offsets.size(); ++i) {
        if (v.offsets[i] > v.offsets[i + 1]) return EngramBridgeStatus::InvalidVocab;
    }
    if (v.offsets.back() != v.bytes.size()) return EngramBridgeStatus::InvalidVocab;
    if (!v.is_special.empty() && v.is_special.size() != v.vocab_size()) {
        return EngramBridgeStatus::InvalidVocab;
    }
    return EngramBridgeStatus::Ok;
}

// Returns the length of the longest prefix ending on a complete UTF-8 codepoint boundary.
// Holds back 1..3 trailing bytes only when they form a valid incomplete lead/continuation sequence;
// invalid/orphaned high bytes are treated as complete so streaming never wedges.
inline uint32_t engram_utf8_complete_prefix_len(const uint8_t* data, uint32_t len) noexcept {
    if (len == 0) return 0;
    uint32_t lead_pos = len;
    uint32_t cont = 0;
    while (lead_pos > 0 && cont < 3 && (data[lead_pos - 1] & 0xC0u) == 0x80u) {
        --lead_pos;
        ++cont;
    }
    if (cont == 0) {
        const uint8_t b = data[len - 1];
        if ((b & 0x80u) == 0u) return len;
        if ((b & 0xE0u) == 0xC0u || (b & 0xF0u) == 0xE0u || (b & 0xF8u) == 0xF0u) {
            return len - 1;
        }
        return len;
    }
    if (lead_pos == 0) return len;
    const uint8_t lead = data[lead_pos - 1];
    uint32_t need = 0;
    if ((lead & 0xE0u) == 0xC0u) need = 2;
    else if ((lead & 0xF0u) == 0xE0u) need = 3;
    else if ((lead & 0xF8u) == 0xF0u) need = 4;
    else return len;
    return (1u + cont < need) ? (lead_pos - 1u) : len;
}

// Advances `pos` past any leading UTF-8 continuation bytes so a trimmed suffix starts cleanly.
inline uint32_t engram_utf8_skip_continuations(const uint8_t* data, uint32_t pos, uint32_t len) noexcept {
    uint32_t skipped = 0;
    while (pos < len && skipped < 3 && (data[pos] & 0xC0u) == 0x80u) {
        ++pos;
        ++skipped;
    }
    return pos;
}

// ---------------------------------------------------------------- Donor N-gram hash spec

struct EngramHashSpec {
    int32_t n_layers = 0;
    int32_t max_ngram = 0;                      // orders 2..max_ngram
    int32_t n_heads = 0;
    int32_t pad_id = 0;                         // compressed pad id
    int32_t donor_vocab_size = 0;
    std::span<const int32_t> token_map{};       // optional [donor_vocab_size]; empty => identity
    std::span<const int64_t> multipliers{};     // [n_layers * max_ngram]
    std::span<const int64_t> primes{};          // [n_layers * (max_ngram - 1) * n_heads]
    std::span<const int64_t> offsets{};         // [n_layers * (max_ngram - 1) * n_heads]
    std::span<const int64_t> rows_per_layer{};  // optional [n_layers] bounds proof

    constexpr int32_t cols() const noexcept {
        return (max_ngram >= 2 && n_heads >= 1) ? (max_ngram - 1) * n_heads : 0;
    }
};

namespace detail {
inline bool mul_overflow(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0 && b > (static_cast<size_t>(-1) / a)) return true;
    out = a * b;
    return false;
}
}  // namespace detail

inline EngramBridgeStatus engram_validate_hash_spec(const EngramHashSpec& spec) noexcept {
    if (spec.n_layers < 1 || spec.max_ngram < 2 || spec.max_ngram > static_cast<int32_t>(kEngramMaxNgram) ||
        spec.n_heads < 1 || spec.donor_vocab_size < 1 || spec.pad_id < 0) {
        return EngramBridgeStatus::InvalidHashSpec;
    }
    const auto nl = static_cast<size_t>(spec.n_layers);
    const auto ng = static_cast<size_t>(spec.max_ngram);
    const auto nh = static_cast<size_t>(spec.n_heads);
    size_t mul_n = 0, cols_n = 0, prime_n = 0;
    if (detail::mul_overflow(nl, ng, mul_n) ||
        detail::mul_overflow(ng - 1u, nh, cols_n) ||
        detail::mul_overflow(nl, cols_n, prime_n)) {
        return EngramBridgeStatus::InvalidHashSpec;
    }
    if (spec.multipliers.size() != mul_n || spec.primes.size() != prime_n || spec.offsets.size() != prime_n) {
        return EngramBridgeStatus::InvalidHashSpec;
    }
    if (!spec.token_map.empty()) {
        if (spec.token_map.size() != static_cast<size_t>(spec.donor_vocab_size)) {
            return EngramBridgeStatus::InvalidHashSpec;
        }
        for (int32_t mapped : spec.token_map) {
            if (mapped < 0) return EngramBridgeStatus::InvalidHashSpec;
        }
    }
    for (size_t i = 0; i < prime_n; ++i) {
        if (spec.primes[i] <= 0 || spec.offsets[i] < 0) return EngramBridgeStatus::InvalidHashSpec;
    }
    if (!spec.rows_per_layer.empty()) {
        if (spec.rows_per_layer.size() != nl) return EngramBridgeStatus::InvalidHashSpec;
        for (size_t l = 0; l < nl; ++l) {
            const int64_t cap = spec.rows_per_layer[l];
            if (cap <= 0) return EngramBridgeStatus::InvalidHashSpec;
            for (size_t c = 0; c < cols_n; ++c) {
                const size_t idx = l * cols_n + c;
                if (spec.offsets[idx] >= cap || spec.primes[idx] > cap - spec.offsets[idx]) {
                    return EngramBridgeStatus::InvalidHashSpec;
                }
            }
        }
    }
    return EngramBridgeStatus::Ok;
}

// Floor modulo matching Python/PyTorch semantics for positive `modulus`.
inline int64_t engram_floor_mod(int64_t value, int64_t modulus) noexcept {
    int64_t r = value % modulus;
    if (r < 0) r += modulus;
    return r;
}

// ---------------------------------------------------------------- Flat BFS byte trie

struct DonorTrieEdge {
    uint8_t byte = 0;
    uint32_t child = 0;
};

struct DonorTrieNode {
    uint32_t edge_start = 0;
    uint16_t edge_count = 0;  // [0, 256]
    int32_t token_id = kEngramInvalidToken;
};

// Read-only CSR byte trie built once by sorting non-special donor pieces lexicographically.
// Lookup is zero-allocation and exact (no hashing or false positives).
class DonorByteTrie {
    std::array<int32_t, 256> root_child_{};
    std::vector<DonorTrieNode> nodes_;
    std::vector<DonorTrieEdge> edges_;
    uint32_t max_piece_bytes_ = 0;

    int32_t find_child(const DonorTrieNode& node, uint8_t b) const noexcept {
        const uint32_t start = node.edge_start;
        const uint32_t count = node.edge_count;
        if (count <= 8u) {
            for (uint32_t i = 0; i < count; ++i) {
                if (edges_[start + i].byte == b) return static_cast<int32_t>(edges_[start + i].child);
            }
            return -1;
        }
        uint32_t lo = 0, hi = count;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1);
            const uint8_t mb = edges_[start + mid].byte;
            if (mb == b) return static_cast<int32_t>(edges_[start + mid].child);
            if (mb < b) lo = mid + 1;
            else hi = mid;
        }
        return -1;
    }

public:
    DonorByteTrie() noexcept { root_child_.fill(-1); }

    EngramBridgeStatus build(const PackedByteVocab& vocab) {
        const EngramBridgeStatus vst = engram_validate_packed_vocab(vocab);
        if (vst != EngramBridgeStatus::Ok) return vst;

        root_child_.fill(-1);
        nodes_.clear();
        edges_.clear();
        max_piece_bytes_ = 0;

        std::vector<int32_t> sorted_ids;
        sorted_ids.reserve(vocab.vocab_size());
        for (size_t id = 0; id < vocab.vocab_size(); ++id) {
            const auto tid = static_cast<int32_t>(id);
            if (vocab.special(tid)) continue;
            const auto p = vocab.piece(tid);
            if (p.empty() || p.size() > kEngramMaxPieceBytes) continue;
            sorted_ids.push_back(tid);
            if (p.size() > max_piece_bytes_) max_piece_bytes_ = static_cast<uint32_t>(p.size());
        }
        if (sorted_ids.empty()) return EngramBridgeStatus::InvalidVocab;

        std::sort(sorted_ids.begin(), sorted_ids.end(), [&](int32_t a, int32_t b) {
            const auto pa = vocab.piece(a);
            const auto pb = vocab.piece(b);
            const size_t n = std::min(pa.size(), pb.size());
            const int cmp = std::memcmp(pa.data(), pb.data(), n);
            if (cmp != 0) return cmp < 0;
            if (pa.size() != pb.size()) return pa.size() < pb.size();
            return a < b;
        });

        struct WorkItem {
            uint32_t node_idx = 0;
            uint32_t begin = 0;
            uint32_t end = 0;
            uint32_t depth = 0;
        };

        nodes_.reserve(sorted_ids.size() * 2u + 1u);
        edges_.reserve(sorted_ids.size() * 2u);
        nodes_.push_back(DonorTrieNode{});

        std::vector<WorkItem> queue;
        queue.reserve(sorted_ids.size() * 2u + 1u);
        queue.push_back(WorkItem{0u, 0u, static_cast<uint32_t>(sorted_ids.size()), 0u});

        for (size_t q = 0; q < queue.size(); ++q) {
            const WorkItem w = queue[q];
            uint32_t cur = w.begin;
            // Pieces terminating at this depth: sorted by ascending token id, so lowest non-special id wins.
            if (cur < w.end && vocab.piece(sorted_ids[cur]).size() == w.depth) {
                nodes_[w.node_idx].token_id = sorted_ids[cur];
                while (cur < w.end && vocab.piece(sorted_ids[cur]).size() == w.depth) ++cur;
            }
            const uint32_t e_start = static_cast<uint32_t>(edges_.size());
            while (cur < w.end) {
                const uint8_t b = vocab.piece(sorted_ids[cur])[w.depth];
                uint32_t run_end = cur + 1u;
                while (run_end < w.end && vocab.piece(sorted_ids[run_end])[w.depth] == b) ++run_end;
                const uint32_t child = static_cast<uint32_t>(nodes_.size());
                nodes_.push_back(DonorTrieNode{});
                edges_.push_back(DonorTrieEdge{b, child});
                if (w.node_idx == 0u) root_child_[b] = static_cast<int32_t>(child);
                queue.push_back(WorkItem{child, cur, run_end, w.depth + 1u});
                cur = run_end;
            }
            nodes_[w.node_idx].edge_start = e_start;
            nodes_[w.node_idx].edge_count = static_cast<uint16_t>(edges_.size() - e_start);
        }
        return EngramBridgeStatus::Ok;
    }

    int32_t longest_match(const uint8_t* data, uint32_t pos, uint32_t end, uint32_t& out_len) const noexcept {
        if (pos >= end || nodes_.empty()) {
            out_len = 0;
            return kEngramInvalidToken;
        }
        int32_t cur = root_child_[data[pos]];
        if (cur < 0) {
            out_len = 0;
            return kEngramInvalidToken;
        }
        int32_t best_id = nodes_[static_cast<size_t>(cur)].token_id;
        uint32_t best_len = (best_id >= 0) ? 1u : 0u;
        const uint32_t limit = std::min(end, pos + max_piece_bytes_);
        for (uint32_t p = pos + 1u; p < limit; ++p) {
            cur = find_child(nodes_[static_cast<size_t>(cur)], data[p]);
            if (cur < 0) break;
            const int32_t tid = nodes_[static_cast<size_t>(cur)].token_id;
            if (tid >= 0) {
                best_id = tid;
                best_len = (p - pos) + 1u;
            }
        }
        out_len = best_len;
        return best_id;
    }

    size_t node_count() const noexcept { return nodes_.size(); }
    size_t edge_count() const noexcept { return edges_.size(); }
    uint32_t max_piece_bytes() const noexcept { return max_piece_bytes_; }
};

// ---------------------------------------------------------------- Causal UTF-8 suffix bridge

// Trivially copyable per-slot state (supports O(1) speculative rollback & prefix-cache snapshots).
struct EngramSuffixState {
    uint8_t bytes[kEngramMaxSuffixBytes]{};
    uint32_t byte_len = 0;
    int64_t donor_history[kEngramMaxNgram]{};  // [0] = newest canonical id
    uint32_t donor_len = 0;
    uint64_t total_tokens = 0;
    uint64_t boundary_resets = 0;
    uint64_t unmapped_bytes = 0;

    void reset() noexcept {
        byte_len = 0;
        donor_len = 0;
        for (uint32_t i = 0; i < kEngramMaxNgram; ++i) donor_history[i] = 0;
    }
};

struct EngramBridgeOptions {
    uint32_t max_suffix_bytes = kEngramDefaultSuffixBytes;
    bool fail_on_unmapped_byte = true;
};

// Immutable, thread-safe read-only bridge shared across concurrent serving slots.
// Hot step_token() allocates zero heap memory.
class Utf8SuffixBridge {
    PackedByteVocab recipient_{};
    DonorByteTrie donor_trie_{};
    EngramHashSpec spec_{};
    EngramBridgeOptions opts_{};
    bool ready_ = false;

    int64_t canonicalize(int32_t donor_id) const noexcept {
        if (spec_.token_map.empty()) return static_cast<int64_t>(donor_id);
        return static_cast<int64_t>(spec_.token_map[static_cast<size_t>(donor_id)]);
    }

    void append_bytes(EngramSuffixState& st, std::span<const uint8_t> piece) const noexcept {
        const uint32_t cap = opts_.max_suffix_bytes;
        if (piece.empty()) return;
        if (piece.size() >= cap) {
            const size_t src_off = piece.size() - cap;
            std::memcpy(st.bytes, piece.data() + src_off, cap);
            const uint32_t lead = engram_utf8_skip_continuations(st.bytes, 0u, cap);
            if (lead > 0u) {
                std::memmove(st.bytes, st.bytes + lead, cap - lead);
            }
            st.byte_len = cap - lead;
            return;
        }
        const auto plen = static_cast<uint32_t>(piece.size());
        if (st.byte_len + plen > cap) {
            uint32_t drop = (st.byte_len + plen) - cap;
            drop = engram_utf8_skip_continuations(st.bytes, drop, st.byte_len);
            if (drop < st.byte_len) {
                std::memmove(st.bytes, st.bytes + drop, st.byte_len - drop);
                st.byte_len -= drop;
            } else {
                st.byte_len = 0;
            }
        }
        std::memcpy(st.bytes + st.byte_len, piece.data(), plen);
        st.byte_len += plen;
    }

    void write_hashes(const int64_t* newest_first, std::span<int64_t> out_rows,
                      std::span<uint64_t> out_hash64) const noexcept {
        const int32_t nl = spec_.n_layers;
        const int32_t ng = spec_.max_ngram;
        const int32_t nh = spec_.n_heads;
        const int32_t cols = spec_.cols();
        for (int32_t l = 0; l < nl; ++l) {
            const int64_t* mul = spec_.multipliers.data() + static_cast<size_t>(l) * static_cast<size_t>(ng);
            uint64_t rolling = static_cast<uint64_t>(newest_first[0]) * static_cast<uint64_t>(mul[0]);
            for (int32_t i = 1; i < ng; ++i) {
                rolling ^= static_cast<uint64_t>(newest_first[i]) * static_cast<uint64_t>(mul[i]);
                if (!out_hash64.empty()) {
                    out_hash64[static_cast<size_t>(l) * static_cast<size_t>(ng - 1) + static_cast<size_t>(i - 1)] =
                        rolling;
                }
                const int64_t sr = static_cast<int64_t>(rolling);
                for (int32_t h = 0; h < nh; ++h) {
                    const int32_t c = (i - 1) * nh + h;
                    const size_t idx = static_cast<size_t>(l) * static_cast<size_t>(cols) + static_cast<size_t>(c);
                    const int64_t r = engram_floor_mod(sr, spec_.primes[idx]);
                    out_rows[idx] = r + spec_.offsets[idx];
                }
            }
        }
    }

public:
    Utf8SuffixBridge() noexcept = default;

    EngramBridgeStatus init(const PackedByteVocab& recipient, const PackedByteVocab& donor,
                            const EngramHashSpec& spec, const EngramBridgeOptions& opts = {}) {
        ready_ = false;
        if (opts.max_suffix_bytes < kEngramMinSuffixBytes || opts.max_suffix_bytes > kEngramMaxSuffixBytes) {
            return EngramBridgeStatus::InvalidSuffixBytes;
        }
        EngramBridgeStatus st = engram_validate_packed_vocab(recipient);
        if (st != EngramBridgeStatus::Ok) return st;
        st = engram_validate_packed_vocab(donor);
        if (st != EngramBridgeStatus::Ok) return st;
        st = engram_validate_hash_spec(spec);
        if (st != EngramBridgeStatus::Ok) return st;
        if (static_cast<size_t>(spec.donor_vocab_size) != donor.vocab_size()) {
            return EngramBridgeStatus::InvalidHashSpec;
        }
        st = donor_trie_.build(donor);
        if (st != EngramBridgeStatus::Ok) return st;
        recipient_ = recipient;
        spec_ = spec;
        opts_ = opts;
        ready_ = true;
        return EngramBridgeStatus::Ok;
    }

    bool ready() const noexcept { return ready_; }
    const EngramHashSpec& hash_spec() const noexcept { return spec_; }
    const DonorByteTrie& donor_trie() const noexcept { return donor_trie_; }
    size_t row_count_per_token() const noexcept {
        return ready_ ? static_cast<size_t>(spec_.n_layers) * static_cast<size_t>(spec_.cols()) : 0;
    }
    size_t hash64_count_per_token() const noexcept {
        return ready_ ? static_cast<size_t>(spec_.n_layers) * static_cast<size_t>(spec_.max_ngram - 1) : 0;
    }

    // Advances one causal recipient token, retokenizes the trailing complete UTF-8 suffix into
    // donor canonical IDs, and writes N-gram row indices to out_rows (plus optional 64-bit hashes).
    EngramBridgeStatus step_token(EngramSuffixState& state, int32_t recipient_id, std::span<int64_t> out_rows,
                                  std::span<uint64_t> out_hash64 = {}, bool* out_is_boundary = nullptr) const noexcept {
        if (!ready_) return EngramBridgeStatus::InvalidConfig;
        if (out_rows.size() < row_count_per_token()) return EngramBridgeStatus::OutputTooSmall;
        if (!out_hash64.empty() && out_hash64.size() < hash64_count_per_token()) {
            return EngramBridgeStatus::OutputTooSmall;
        }
        if (!recipient_.valid_id(recipient_id)) return EngramBridgeStatus::InvalidTokenId;
        if (out_is_boundary) *out_is_boundary = false;

        int64_t newest_first[kEngramMaxNgram];
        for (int32_t i = 0; i < spec_.max_ngram; ++i) newest_first[i] = spec_.pad_id;

        ++state.total_tokens;
        if (recipient_.special(recipient_id)) {
            state.reset();
            ++state.boundary_resets;
            if (out_is_boundary) *out_is_boundary = true;
            write_hashes(newest_first, out_rows, out_hash64);
            return EngramBridgeStatus::Ok;
        }

        append_bytes(state, recipient_.piece(recipient_id));
        const uint32_t complete_len = engram_utf8_complete_prefix_len(state.bytes, state.byte_len);

        // Ring buffer captures only the trailing max_ngram canonical donor IDs (zero allocation).
        int64_t ring[kEngramMaxNgram]{};
        uint32_t count = 0;
        uint32_t pos = 0;
        const auto ng = static_cast<uint32_t>(spec_.max_ngram);
        while (pos < complete_len) {
            uint32_t mlen = 0;
            const int32_t did = donor_trie_.longest_match(state.bytes, pos, complete_len, mlen);
            if (did < 0 || mlen == 0) {
                if (opts_.fail_on_unmapped_byte) return EngramBridgeStatus::UnmappedByte;
                ++state.unmapped_bytes;
                ring[count % ng] = static_cast<int64_t>(spec_.pad_id);
                ++count;
                ++pos;
                continue;
            }
            ring[count % ng] = canonicalize(did);
            ++count;
            pos += mlen;
        }

        const uint32_t keep = std::min(count, ng);
        for (uint32_t i = 0; i < keep; ++i) {
            newest_first[i] = ring[(count - 1u - i) % ng];
            state.donor_history[i] = newest_first[i];
        }
        for (uint32_t i = keep; i < ng; ++i) state.donor_history[i] = spec_.pad_id;
        state.donor_len = keep;
        write_hashes(newest_first, out_rows, out_hash64);
        return EngramBridgeStatus::Ok;
    }

    // Convenience helper to retokenize a complete UTF-8 byte buffer using the same donor trie.
    EngramBridgeStatus retokenize_utf8(std::span<const uint8_t> utf8, std::vector<int32_t>& out_ids,
                                       uint64_t* out_unmapped = nullptr) const {
        if (!ready_) return EngramBridgeStatus::InvalidConfig;
        out_ids.clear();
        uint64_t unmapped = 0;
        uint32_t pos = 0;
        const auto end = static_cast<uint32_t>(utf8.size());
        while (pos < end) {
            uint32_t mlen = 0;
            const int32_t did = donor_trie_.longest_match(utf8.data(), pos, end, mlen);
            if (did < 0 || mlen == 0) {
                if (opts_.fail_on_unmapped_byte) return EngramBridgeStatus::UnmappedByte;
                ++unmapped;
                ++pos;
                continue;
            }
            out_ids.push_back(did);
            pos += mlen;
        }
        if (out_unmapped) *out_unmapped = unmapped;
        return EngramBridgeStatus::Ok;
    }
};

// ---------------------------------------------------------------- Layer-1 sparse gated graft contract

struct EngramAdapterTensorDesc {
    std::string_view name{};
    std::string_view dtype{};  // "BF16", "F16", or "F32"
    uint32_t rank = 0;
    std::array<int64_t, 4> shape{};
};

struct EngramGraftConfig {
    bool enabled = false;
    int32_t target_layer = 1;
    int32_t donor_layer_id = 1;
    int32_t n_streams = 1;
    int32_t hidden_dim = 0;
    int32_t donor_dim = 0;
    uint32_t trunk_stream_mask = 1u;  // bit s == 1 enables injection into residual stream s
    float gate_tau = 0.5f;            // sparse sentinel threshold: max(0, g - tau)
    float adapter_alpha = 1.0f;       // post-threshold scale >= 0
    float norm_eps = 1e-5f;           // RMSNorm epsilon > 0
    uint32_t max_suffix_bytes = kEngramDefaultSuffixBytes;
    int32_t adapter_rank = 0;         // 0 = full [H, donor_dim]; > 0 = low-rank bottleneck
    bool use_signed_sqrt_gate = true;
};

struct EngramInjectionStats {
    EngramBridgeStatus status = EngramBridgeStatus::Ok;
    uint32_t tokens_total = 0;
    uint32_t tokens_injected = 0;
    uint32_t streams_injected = 0;
    float max_gate = 0.0f;
    float mean_gate = 0.0f;
};

inline EngramBridgeStatus engram_validate_graft_config(const EngramGraftConfig& cfg) noexcept {
    if (!cfg.enabled) return EngramBridgeStatus::Disabled;
    if (cfg.target_layer < 0 || cfg.donor_layer_id < 0) return EngramBridgeStatus::InvalidLayer;
    if (cfg.n_streams < 1 || cfg.n_streams > static_cast<int32_t>(kEngramMaxStreams) ||
        cfg.hidden_dim <= 0 || cfg.donor_dim <= 0) {
        return EngramBridgeStatus::InvalidDim;
    }
    const uint32_t valid_mask = (cfg.n_streams == 32) ? 0xFFFFFFFFu : ((1u << cfg.n_streams) - 1u);
    if (cfg.trunk_stream_mask == 0u || (cfg.trunk_stream_mask & ~valid_mask) != 0u) {
        return EngramBridgeStatus::InvalidStreamMask;
    }
    if (!std::isfinite(cfg.gate_tau) || cfg.gate_tau < 0.0f || cfg.gate_tau > 1.0f) {
        return EngramBridgeStatus::InvalidTau;
    }
    if (!std::isfinite(cfg.adapter_alpha) || cfg.adapter_alpha < 0.0f) {
        return EngramBridgeStatus::InvalidAlpha;
    }
    if (!std::isfinite(cfg.norm_eps) || cfg.norm_eps <= 0.0f) {
        return EngramBridgeStatus::InvalidEps;
    }
    if (cfg.max_suffix_bytes < kEngramMinSuffixBytes || cfg.max_suffix_bytes > kEngramMaxSuffixBytes) {
        return EngramBridgeStatus::InvalidSuffixBytes;
    }
    if (cfg.adapter_rank < 0) return EngramBridgeStatus::InvalidAdapterRank;
    return EngramBridgeStatus::Ok;
}

inline bool engram_is_float_dtype(std::string_view dtype) noexcept {
    return dtype == "BF16" || dtype == "F16" || dtype == "F32";
}

// Fail-closed validator for Layer-1 adapter safetensors metadata.
// Dense schema (adapter_rank == 0):
//   engram_graft.proj_k    [H, donor_dim]   (BF16|F16|F32)
//   engram_graft.proj_v    [H, donor_dim]   (BF16|F16|F32)
//   engram_graft.q_weight  [H] or [S, H]    (BF16|F16|F32)
// Low-rank schema (adapter_rank == r > 0):
//   engram_graft.down_k    [r, donor_dim]   (BF16|F16|F32)
//   engram_graft.up_k      [H, r]           (BF16|F16|F32)
//   engram_graft.down_v    [r, donor_dim]   (BF16|F16|F32)
//   engram_graft.up_v      [H, r]           (BF16|F16|F32)
//   engram_graft.q_weight  [H] or [S, H]    (BF16|F16|F32)
// Optional on both schemas:
//   engram_graft.gate_tau  [1]              (F32)
inline EngramBridgeStatus engram_validate_adapter_tensors(
    const EngramGraftConfig& cfg, std::span<const EngramAdapterTensorDesc> tensors) noexcept {
    const EngramBridgeStatus cst = engram_validate_graft_config(cfg);
    if (cst != EngramBridgeStatus::Ok) return cst;

    struct Req {
        std::string_view name;
        int64_t d0 = 0;
        int64_t d1 = 0;
        bool seen = false;
    };

    std::array<Req, 5> reqs{};
    size_t req_count = 0;
    const auto H = static_cast<int64_t>(cfg.hidden_dim);
    const auto D = static_cast<int64_t>(cfg.donor_dim);
    const auto S = static_cast<int64_t>(cfg.n_streams);
    if (cfg.adapter_rank == 0) {
        reqs[req_count++] = {"engram_graft.proj_k", H, D, false};
        reqs[req_count++] = {"engram_graft.proj_v", H, D, false};
    } else {
        const auto R = static_cast<int64_t>(cfg.adapter_rank);
        reqs[req_count++] = {"engram_graft.down_k", R, D, false};
        reqs[req_count++] = {"engram_graft.up_k", H, R, false};
        reqs[req_count++] = {"engram_graft.down_v", R, D, false};
        reqs[req_count++] = {"engram_graft.up_v", H, R, false};
    }
    bool seen_q = false;
    bool seen_tau = false;

    for (const auto& t : tensors) {
        if (t.name == "engram_graft.q_weight") {
            if (seen_q) return EngramBridgeStatus::DuplicateTensor;
            seen_q = true;
            if (!engram_is_float_dtype(t.dtype)) return EngramBridgeStatus::TensorDtypeMismatch;
            const bool ok1 = (t.rank == 1 && t.shape[0] == H);
            const bool ok2 = (t.rank == 2 && t.shape[0] == S && t.shape[1] == H);
            if (!ok1 && !ok2) return EngramBridgeStatus::TensorShapeMismatch;
            continue;
        }
        if (t.name == "engram_graft.gate_tau") {
            if (seen_tau) return EngramBridgeStatus::DuplicateTensor;
            seen_tau = true;
            if (t.dtype != "F32") return EngramBridgeStatus::TensorDtypeMismatch;
            if (t.rank != 1 || t.shape[0] != 1) return EngramBridgeStatus::TensorShapeMismatch;
            continue;
        }
        bool matched = false;
        for (size_t i = 0; i < req_count; ++i) {
            if (t.name == reqs[i].name) {
                if (reqs[i].seen) return EngramBridgeStatus::DuplicateTensor;
                reqs[i].seen = true;
                matched = true;
                if (!engram_is_float_dtype(t.dtype)) return EngramBridgeStatus::TensorDtypeMismatch;
                if (t.rank != 2 || t.shape[0] != reqs[i].d0 || t.shape[1] != reqs[i].d1) {
                    return EngramBridgeStatus::TensorShapeMismatch;
                }
                break;
            }
        }
        if (!matched) return EngramBridgeStatus::InvalidTensorSchema;
    }

    if (!seen_q) return EngramBridgeStatus::MissingTensor;
    for (size_t i = 0; i < req_count; ++i) {
        if (!reqs[i].seen) return EngramBridgeStatus::MissingTensor;
    }
    return EngramBridgeStatus::Ok;
}

// Numerically stable sigmoid without exp overflow for large |z|.
inline float engram_sigmoid(float z) noexcept {
    if (!std::isfinite(z)) return std::isnan(z) ? 0.0f : (z > 0.0f ? 1.0f : 0.0f);
    if (z >= 0.0f) {
        const float e = std::exp(-z);
        return 1.0f / (1.0f + e);
    }
    const float e = std::exp(z);
    return e / (1.0f + e);
}

// Hard-threshold sparse sentinel gate: alpha * max(0, sigmoid(z) - tau).
// Returns exact +0.0f whenever sigmoid(z) <= tau, tau >= 1, alpha <= 0, or any input is non-finite.
inline float engram_sparse_gate(float dot, float tau, float alpha, bool use_signed_sqrt) noexcept {
    if (!std::isfinite(dot) || !std::isfinite(tau) || !std::isfinite(alpha)) return 0.0f;
    if (tau >= 1.0f || alpha <= 0.0f) return 0.0f;
    const float z = use_signed_sqrt
        ? std::copysign(std::sqrt(std::max(std::fabs(dot), 1e-6f)), dot)
        : dot;
    const float g = engram_sigmoid(z);
    return (g > tau) ? ((g - tau) * alpha) : 0.0f;
}

// Reference CPU execution of post-sigmoid trunk-stream-masked sparse Layer-1 injection.
// Layouts:
//   x_streams: [n_tokens, n_streams, hidden_dim]  (updated strictly when mask bit == 1 && gate > 0)
//   keys:      [n_tokens, n_streams, hidden_dim]
//   values:    [n_tokens, hidden_dim]
//   q_weight:  [q_weight_streams, hidden_dim]     (q_weight_streams == 1 or n_streams)
inline EngramInjectionStats engram_apply_layer1_injection(
    const EngramGraftConfig& cfg, float* x_streams, const float* keys, const float* values,
    const float* q_weight, int32_t n_tokens, int32_t q_weight_streams) noexcept {
    EngramInjectionStats stats;
    stats.status = engram_validate_graft_config(cfg);
    if (stats.status != EngramBridgeStatus::Ok) return stats;
    if (n_tokens < 0 || (q_weight_streams != 1 && q_weight_streams != cfg.n_streams)) {
        stats.status = EngramBridgeStatus::InvalidDim;
        return stats;
    }
    if (n_tokens == 0) return stats;
    if (!x_streams || !keys || !values || !q_weight) {
        stats.status = EngramBridgeStatus::NullPointer;
        return stats;
    }

    const int32_t H = cfg.hidden_dim;
    const int32_t S = cfg.n_streams;
    const float inv_h = 1.0f / static_cast<float>(H);
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
    stats.tokens_total = static_cast<uint32_t>(n_tokens);
    double gate_sum = 0.0;
    uint32_t active_pairs = 0;

    for (int32_t t = 0; t < n_tokens; ++t) {
        bool tok_hit = false;
        const float* val = values + static_cast<size_t>(t) * static_cast<size_t>(H);
        for (int32_t s = 0; s < S; ++s) {
            if (((cfg.trunk_stream_mask >> s) & 1u) == 0u) continue;
            ++active_pairs;
            float* xr = x_streams + (static_cast<size_t>(t) * static_cast<size_t>(S) + static_cast<size_t>(s)) *
                                        static_cast<size_t>(H);
            const float* kr = keys + (static_cast<size_t>(t) * static_cast<size_t>(S) + static_cast<size_t>(s)) *
                                         static_cast<size_t>(H);
            const int32_t qs = (q_weight_streams == 1) ? 0 : s;
            const float* qr = q_weight + static_cast<size_t>(qs) * static_cast<size_t>(H);

            double sum_x2 = 0.0;
            double sum_k2 = 0.0;
            double sum_dot = 0.0;
            for (int32_t d = 0; d < H; ++d) {
                const double xv = static_cast<double>(xr[d]);
                const double kv = static_cast<double>(kr[d]);
                const double qv = static_cast<double>(qr[d]);
                sum_x2 += xv * xv;
                sum_k2 += kv * kv;
                sum_dot += (xv * qv) * kv;
            }
            const float rstd_x = 1.0f / std::sqrt(static_cast<float>(sum_x2) * inv_h + cfg.norm_eps);
            const float rstd_k = 1.0f / std::sqrt(static_cast<float>(sum_k2) * inv_h + cfg.norm_eps);
            const float dot = static_cast<float>(sum_dot) * rstd_x * rstd_k * inv_sqrt_h;
            const float gate = engram_sparse_gate(dot, cfg.gate_tau, cfg.adapter_alpha, cfg.use_signed_sqrt_gate);
            gate_sum += static_cast<double>(gate);
            if (gate > stats.max_gate) stats.max_gate = gate;
            // Exact zero-skip preserves signed zero, subnormals, and ignores value payload on sentinel hits.
            if (gate == 0.0f) continue;
            tok_hit = true;
            ++stats.streams_injected;
            for (int32_t d = 0; d < H; ++d) {
                xr[d] += gate * val[d];
            }
        }
        if (tok_hit) ++stats.tokens_injected;
    }
    if (active_pairs > 0u) stats.mean_gate = static_cast<float>(gate_sum / static_cast<double>(active_pairs));
    return stats;
}

}  // namespace xe2::core
