// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Chunk-exact admission for the hardware-MMU unified KV pool.
//
// The pool maps physical memory in whole chunks (2 MiB on Xe2) per reserved range, and a slot owns about
// 31 ranges (K, V, indexer pool and, when quantized, K/V scales per QSA layer, plus the MTP layer on
// rank 0). Each range rounds up on its own, so "pool bytes / bytes per token" overstates what one request
// can hold. Everything here counts chunks the way L0Runtime::vmem_ensure_mapped_all maps them.
//
// Admission rule. A job serving up to `tokens` positions holds, for its whole life,
//   commit = sum over ranges of max(chunks mapped now, ceil(bytes(tokens) / chunk)).
// Ranges never shrink while a job runs, and pages of idle slots are evicted on demand, so a set of jobs
// can always grow to its targets iff the sum of their commits is at most the pool's chunk count.
// Header-only and free of Level-Zero so CPU tests can drive it.

#include <algorithm>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace xe2 {

// One reserved range of a slot: bytes(tokens) = ceil(tokens / group_tokens) * group_bytes.
struct KvRangeShape {
    uint64_t group_tokens = 1;
    uint64_t group_bytes = 0;
};

inline uint64_t kv_range_bytes(const KvRangeShape& r, uint64_t tokens) {
    return (tokens + r.group_tokens - 1) / r.group_tokens * r.group_bytes;
}

inline uint64_t kv_chunks_for_bytes(uint64_t bytes, uint64_t chunk_bytes) {
    return (bytes + chunk_bytes - 1) / chunk_bytes;
}

// Ranges of one Qwen4 slot on one rank, in the order the engine grows them: per QSA layer K, V, indexer
// pool, then K and V scales when the KV format has scales; then the same five for the MTP layer.
struct KvSlotGeometry {
    int qsa_layers = 0;       // QSA layers owned by this rank
    uint64_t kv_row_bytes = 0;    // K (or V) bytes per token in a QSA layer of this rank (heads x row data)
    uint64_t kv_v_row_bytes = 0;  // V bytes per token when asymmetric (0 = same as kv_row_bytes)
    bool scaled = false;          // the KV format has scale rows (every format but BF16)
    uint64_t kv_scale_bytes = 0;  // scale bytes per token per K (or V)
    uint64_t idx_group_tokens = 1;  // indexer compress ratio
    uint64_t idx_group_bytes = 0;   // indexer pool bytes per compressed row
    bool mtp = false;             // this rank holds the MTP layer
    uint64_t mtp_row_bytes = 0;
    uint64_t mtp_v_row_bytes = 0; // MTP V bytes per token when asymmetric (0 = same as mtp_row_bytes)
    uint64_t mtp_scale_bytes = 0;
};

inline std::vector<KvRangeShape> kv_slot_ranges(const KvSlotGeometry& g) {
    std::vector<KvRangeShape> out;
    const auto layer = [&](uint64_t k_row, uint64_t v_row, uint64_t scale) {
        out.push_back({1, k_row});
        out.push_back({1, v_row ? v_row : k_row});
        out.push_back({g.idx_group_tokens, g.idx_group_bytes});
        if (g.scaled) {
            out.push_back({1, scale});
            out.push_back({1, scale});
        }
    };
    for (int l = 0; l < g.qsa_layers; ++l) layer(g.kv_row_bytes, g.kv_v_row_bytes, g.kv_scale_bytes);
    if (g.mtp) layer(g.mtp_row_bytes, g.mtp_v_row_bytes, g.mtp_scale_bytes);
    return out;
}

// Chunks a slot holds once grown to `tokens`. `mapped` is the chunk count each range holds now (same
// order as `ranges`); empty means a fresh slot.
inline uint64_t kv_slot_commit_chunks(std::span<const KvRangeShape> ranges, std::span<const uint64_t> mapped,
                                      uint64_t tokens, uint64_t chunk_bytes) {
    uint64_t total = 0;
    for (size_t i = 0; i < ranges.size(); ++i) {
        const uint64_t want = tokens ? kv_chunks_for_bytes(kv_range_bytes(ranges[i], tokens), chunk_bytes) : 0;
        total += std::max(want, i < mapped.size() ? mapped[i] : 0);
    }
    return total;
}

// Largest token count in [0, max_tokens] whose fresh slot fits `max_chunks`. Commit is monotone in tokens.
inline uint64_t kv_max_tokens_alone(std::span<const KvRangeShape> ranges, uint64_t chunk_bytes, uint64_t max_chunks,
                                    uint64_t max_tokens) {
    uint64_t lo = 0, hi = max_tokens;
    while (lo < hi) {
        const uint64_t mid = lo + (hi - lo + 1) / 2;
        if (kv_slot_commit_chunks(ranges, {}, mid, chunk_bytes) <= max_chunks) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

enum class KvAdmit { Fits, Wait, Never };

struct KvAdmitVerdict {
    KvAdmit kind = KvAdmit::Fits;
    uint64_t need_chunks = 0;       // commit of the incoming job
    uint64_t committed_chunks = 0;  // sum of the commits of the jobs already running
    uint64_t max_chunks = 0;        // pool size

    uint64_t available_chunks() const { return max_chunks > committed_chunks ? max_chunks - committed_chunks : 0; }
};

// Never: the job cannot fit even with the pool to itself. Wait: it fits once running jobs finish.
inline KvAdmitVerdict kv_admit(uint64_t committed_chunks, uint64_t need_chunks, uint64_t max_chunks) {
    KvAdmitVerdict v{KvAdmit::Fits, need_chunks, committed_chunks, max_chunks};
    if (need_chunks > max_chunks) v.kind = KvAdmit::Never;
    else if (committed_chunks > max_chunks - need_chunks) v.kind = KvAdmit::Wait;
    return v;
}

// The more restrictive of two ranks' verdicts (Never > Wait > Fits; ties keep the smaller headroom).
inline KvAdmitVerdict kv_admit_worse(const KvAdmitVerdict& a, const KvAdmitVerdict& b) {
    if (a.kind != b.kind) return (int)a.kind > (int)b.kind ? a : b;
    const int64_t ha = (int64_t)a.available_chunks() - (int64_t)a.need_chunks;
    const int64_t hb = (int64_t)b.available_chunks() - (int64_t)b.need_chunks;
    return ha <= hb ? a : b;
}

// One job's claim on the pool: its slot, the positions it may write, and whether its slot is reset first
// (fresh) or keeps the pages it has (live prefix reuse, or a job already running).
struct KvSlotTarget {
    int slot_id = -1;
    int tokens = 0;
    bool fresh = false;
};

inline std::string kv_admit_message(const KvAdmitVerdict& v, int request_tokens, int capacity_tokens, uint64_t chunk_bytes) {
    const std::string mib = std::to_string(chunk_bytes >> 20);
    return "Unified KV pool: " + std::to_string(request_tokens) + " tokens (prompt + generation) need " +
           std::to_string(v.need_chunks) + " x " + mib + " MiB chunks; " + std::to_string(v.available_chunks()) +
           " of the pool's " + std::to_string(v.max_chunks) + " chunks are free for this request; the largest single request is " +
           std::to_string(capacity_tokens) + " tokens";
}

} // namespace xe2
