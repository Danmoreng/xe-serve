// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Core value types for Tier-2/Tier-3 Qwen4 prefix caching (Qwen4ImageKey, Q4CowBuf,
// Q4RankSnapshot, Q4PrefixEntry). Kept out of qwen4_prefix_cache.hpp so that header
// stays inside its G6 modularity ceiling.
#include "crc32c.hpp"
#include "host_page_alloc.hpp"
#include "qwen4_gdn_state.hpp"
#include "sha256.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

struct Qwen4ImageKey {
    Sha256Digest digest{};
    int prompt_pos = 0;
    int num_tokens = 0;
    int grid_h = 0;
    int grid_w = 0;

    bool operator==(const Qwen4ImageKey&) const = default;
};

inline std::span<const Qwen4ImageKey> q4_prefix_images(std::span<const Qwen4ImageKey> images, int len) {
    const auto end = std::ranges::lower_bound(images, len, {}, &Qwen4ImageKey::prompt_pos);
    return images.first(static_cast<size_t>(end - images.begin()));
}

inline bool q4_image_prefix_boundary(std::span<const Qwen4ImageKey> images, int len, bool with_mtp) {
    const auto prefix = q4_prefix_images(images, len);
    if (!prefix.empty() && prefix.back().num_tokens > len - prefix.back().prompt_pos) return false;
    // MTP can consume the next token's embedding while prefilling the last token of a snapshot.
    return !with_mtp || prefix.size() == images.size() || images[prefix.size()].prompt_pos != len;
}

inline bool q4_match_prefix_images(std::span<const Qwen4ImageKey> stored,
                                    std::span<const Qwen4ImageKey> requested, int len, bool with_mtp) {
    return q4_image_prefix_boundary(requested, len, with_mtp) &&
           std::ranges::equal(stored, q4_prefix_images(requested, len));
}

// Copy-on-write 1024-token chunked buffer for Tier-2 QSA KV / indexer snapshots.
// Snapshots sharing an identical prefix (tokens, images, split_len) share the exact immutable
// shared_ptr blocks in host RAM, eliminating ladder & multi-turn KV duplication (#50).
struct Q4CowBuf {
    static constexpr int kBlockTokens = 1024;
    std::vector<std::shared_ptr<const Q4PageBytes>> blocks; // mmap-backed: unmapped when the last owner drops it
    size_t block_bytes = 0; // bytes per full kBlockTokens block (0 => unsplit single block)
    size_t total_bytes = 0;

    Q4CowBuf() = default;
    Q4CowBuf(const std::vector<uint8_t>& flat) { assign_flat(flat.data(), flat.size(), 0); }
    Q4CowBuf& operator=(const std::vector<uint8_t>& flat) {
        assign_flat(flat.data(), flat.size(), 0);
        return *this;
    }

    bool empty() const { return total_bytes == 0; }
    size_t size() const { return total_bytes; }

    void clear() {
        blocks.clear();
        block_bytes = 0;
        total_bytes = 0;
    }

    void assign_flat(const uint8_t* data, size_t nbytes, size_t blk_bytes = 0) {
        blocks.clear();
        total_bytes = nbytes;
        block_bytes = blk_bytes;
        if (nbytes == 0) return;
        const size_t step = (blk_bytes > 0) ? blk_bytes : nbytes;
        blocks.reserve((nbytes + step - 1) / step);
        for (size_t off = 0; off < nbytes; off += step) {
            const size_t len = std::min(step, nbytes - off);
            auto blk = std::make_shared<Q4PageBytes>(len);
            if (data) std::memcpy(blk->data(), data + off, len);
            blocks.push_back(std::move(blk));
        }
    }

    bool operator==(const std::vector<uint8_t>& other) const {
        if (other.size() != total_bytes) return false;
        size_t off = 0;
        for (const auto& b : blocks) {
            if (!b || std::memcmp(other.data() + off, b->data(), b->size()) != 0) return false;
            off += b->size();
        }
        return true;
    }
};

// Complete per-rank hybrid state snapshot for Qwen4-35B-A3B at exact prefix length `len` (tokens [0..len-1]).
// Covers every mutable GPU buffer read by subsequent forward_batch / mtp_forward calls:
//   - Layer 1 PLE conv1d ring
//   - 30 GDN linear layers: recurrent S_state + conv_ring
//   - 10 QSA sparse-attention layers: k_cache[0..len-1], v_cache[0..len-1], idx_raw_k_ring, idx_k_pool[0..ceil(len/4)-1]
//   - Optional rank-0 MTP layer: k_cache, v_cache, idx_raw_k_ring, idx_k_pool
struct Q4RankSnapshot {
    int len = 0;
    bool has_mtp = false;
    GdnStateDtype gdn_state_dtype = GdnStateDtype::F32;
    std::vector<uint8_t> ple_conv_ring;
    std::vector<std::vector<uint8_t>> S_state;        // [num_layers] (non-empty for linear layers)
    std::vector<std::vector<uint8_t>> conv_ring;      // [num_layers]
    std::vector<Q4CowBuf> k_cache;                    // [num_layers] (non-empty for QSA layers)
    std::vector<Q4CowBuf> v_cache;                    // [num_layers]
    std::vector<Q4CowBuf> k_scale;                    // [num_layers] (non-empty for INT8/INT4/ManifoldKV QSA layers)
    std::vector<Q4CowBuf> v_scale;                    // [num_layers]
    std::vector<std::vector<uint8_t>> k_sink;         // [num_layers] (non-empty for ManifoldKV: 4 exact BF16 sink tokens)
    std::vector<std::vector<uint8_t>> v_sink;         // [num_layers]
    std::vector<std::vector<uint8_t>> idx_raw_k_ring; // [num_layers]
    std::vector<Q4CowBuf> idx_k_pool;                 // [num_layers]
    Q4CowBuf mtp_k_cache;
    Q4CowBuf mtp_v_cache;
    Q4CowBuf mtp_k_scale;
    Q4CowBuf mtp_v_scale;
    std::vector<uint8_t> mtp_k_sink;
    std::vector<uint8_t> mtp_v_sink;
    std::vector<uint8_t> mtp_idx_raw_k_ring;
    Q4CowBuf mtp_idx_k_pool;

    size_t non_cow_bytes() const {
        size_t tot = ple_conv_ring.size() + mtp_idx_raw_k_ring.size() + mtp_k_sink.size() + mtp_v_sink.size();
        for (const auto& v : S_state) tot += v.size();
        for (const auto& v : conv_ring) tot += v.size();
        for (const auto& v : k_sink) tot += v.size();
        for (const auto& v : v_sink) tot += v.size();
        for (const auto& v : idx_raw_k_ring) tot += v.size();
        return tot;
    }

    size_t bytes() const {
        size_t tot = non_cow_bytes() + mtp_k_cache.size() + mtp_v_cache.size() +
                     mtp_k_scale.size() + mtp_v_scale.size() + mtp_idx_k_pool.size();
        for (const auto& v : k_cache) tot += v.size();
        for (const auto& v : v_cache) tot += v.size();
        for (const auto& v : k_scale) tot += v.size();
        for (const auto& v : v_scale) tot += v.size();
        for (const auto& v : idx_k_pool) tot += v.size();
        return tot;
    }
};

struct Q4PrefixEntry {
    std::vector<int32_t> tokens;
    std::vector<Qwen4ImageKey> images;
    bool has_mtp = false;
    // At position n-1 the MTP layer consumes the embedding of token n. The target
    // prefix still has length n. A missing lookahead (-1) permits target-only reuse.
    int32_t mtp_next_token = -1;
    bool has_dflash = false;
    GdnStateDtype gdn_state_dtype = GdnStateDtype::F32;
    // System-boundary split (Tier2CheckpointPlan) that was in force when this state was computed, 0 when
    // the captured rows were all processed as plain 64-row blocks. Restoring is only bit-exact for a
    // request that groups the GDN rows the same way below the restore point (q4_split_compatible).
    int split_len = 0;
    std::vector<Q4RankSnapshot> ranks;
    std::vector<std::vector<uint8_t>> df_k_cache; // [num_df_layers] when has_dflash
    std::vector<std::vector<uint8_t>> df_v_cache;
    uint64_t lru_tick = 0;
    // System-map state (qwen4_prefix_cache.hpp): a pinned system base is protected from LRU eviction
    // and immediately spilled to Tier-3 when attached. Not serialized.
    bool pinned = false;
    uint64_t pinned_tick = 0;
    size_t total_bytes = 0;
    // Cached hardware CRC32C over tokens (total + cumulative per Q4CowBuf::kBlockTokens block). Not serialized.
    uint32_t token_crc32c = 0;
    std::vector<uint32_t> block_crcs;

    void recompute_token_hashes() {
        const size_t n = tokens.size();
        const size_t n_blks = n / static_cast<size_t>(Q4CowBuf::kBlockTokens);
        block_crcs.resize(n_blks);
        uint32_t crc = 0;
        const auto* raw = reinterpret_cast<const uint8_t*>(tokens.data());
        constexpr size_t kBlkBytes = static_cast<size_t>(Q4CowBuf::kBlockTokens) * sizeof(int32_t);
        for (size_t b = 0; b < n_blks; ++b) {
            crc = xe_crc32c(raw + b * kBlkBytes, kBlkBytes, crc);
            block_crcs[b] = crc;
        }
        const size_t done_bytes = n_blks * kBlkBytes;
        const size_t rem_bytes = n * sizeof(int32_t) - done_bytes;
        if (rem_bytes > 0) crc = xe_crc32c(raw + done_bytes, rem_bytes, crc);
        token_crc32c = crc;
    }

    int32_t mtp_lookahead(size_t n) const {
        return n < tokens.size() ? tokens[n] : mtp_next_token;
    }

    bool matches_mtp(const std::vector<int>& prompt) const {
        return has_mtp && mtp_next_token >= 0 && tokens.size() < prompt.size() &&
               prompt[tokens.size()] == mtp_next_token;
    }

    size_t non_cow_bytes() const {
        size_t tot = tokens.size() * sizeof(int32_t) + images.size() * sizeof(Qwen4ImageKey);
        for (const auto& r : ranks) tot += r.non_cow_bytes();
        for (const auto& v : df_k_cache) tot += v.size();
        for (const auto& v : df_v_cache) tot += v.size();
        return tot;
    }

    void recompute_bytes() {
        size_t tot = tokens.size() * sizeof(int32_t) + images.size() * sizeof(Qwen4ImageKey);
        for (const auto& r : ranks) tot += r.bytes();
        for (const auto& v : df_k_cache) tot += v.size();
        for (const auto& v : df_v_cache) tot += v.size();
        total_bytes = tot;
    }
};

// Fail-closed validation before restoring a rank snapshot into device buffers: FP32 and BF16 S_state
// snapshots must never mix (prevents half-garbage restore or 2x DMA overflow).
inline void validate_q4_rank_snapshot_gdn_dtype(const Q4RankSnapshot& snap,
                                                GdnStateDtype expected_dtype,
                                                size_t expected_layer_bytes) {
    if (snap.gdn_state_dtype != expected_dtype) {
        throw std::runtime_error(
            std::string("Fail-closed: Q4RankSnapshot GDN S_state dtype mismatch (snapshot=") +
            gdn_sstate_dtype_name(snap.gdn_state_dtype) + ", engine=" +
            gdn_sstate_dtype_name(expected_dtype) + ")");
    }
    for (size_t l = 0; l < snap.S_state.size(); ++l) {
        if (!snap.S_state[l].empty() && snap.S_state[l].size() != expected_layer_bytes) {
            throw std::runtime_error(
                "Fail-closed: Q4RankSnapshot GDN S_state byte size mismatch at layer " + std::to_string(l) +
                " (got " + std::to_string(snap.S_state[l].size()) + ", expected " +
                std::to_string(expected_layer_bytes) + ")");
        }
    }
}

// Paged zero-copy KV shares only target-model QSA blocks. A non-live snapshot carrying MTP state
// is therefore not a complete restorable state for a paged engine; live slots are unaffected.
inline bool q4_paged_skip_snapshot_lookup(bool paged_kv, bool want_mtp) noexcept {
    return paged_kv && want_mtp;
}
inline bool q4_ranks_any_mtp(const std::vector<Q4RankSnapshot>& ranks) noexcept {
    for (const auto& rank : ranks)
        if (rank.has_mtp) return true;
    return false;
}
inline bool q4_entry_any_rank_mtp(const Q4PrefixEntry& entry) noexcept {
    return entry.has_mtp || q4_ranks_any_mtp(entry.ranks);
}
inline bool q4_paged_snapshot_hit_allowed(bool paged_kv, const Q4PrefixEntry& entry) noexcept {
    return !paged_kv || !q4_entry_any_rank_mtp(entry);
}
template <class Engine>
inline bool q4_engine_paged_kv(const Engine& engine) {
    if constexpr (requires { engine.kv_zc_enabled(); }) return engine.kv_zc_enabled();
    return false;
}

} // namespace xe2
