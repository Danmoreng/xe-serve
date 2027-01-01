// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Host-side rules of the NemoChonk shared decode step (several sequence slots in one forward): row chunking that
// keeps every row bit-identical to a step of at most four rows, the draft policy, the slot configuration gate,
// and the KV reservation across the two ranks of --tp 2. Pure logic, no GPU; tests/test_nemochonk_slot_rows_cpu.cpp.

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

// Linear GEMVs (BF16, FP8, INT8 head) and the routed MoE decode kernels give the same bits per row for any
// M <= 4; above that run_linear / run_moe switch to XMX or grouped kernels with another reduction order.
inline constexpr int kNemoChonkRowChunk = 4;
// Largest shared step: the forward scratch and the pinned top-K readback hold NemoChonkModel::kMaxVerify rows.
inline constexpr int kNemoChonkSlotRowsMax = 16;

// When the shared hidden-state buffer fills, move the pending suffix to
// the front only if the two device ranges are disjoint. A slot that has
// stopped proposing for a long time retains the old reset behavior. During
// verification, still keep the part that rollback may need to expose.
struct NcMtpAppend {
    int start;
    int row;
    int copy;
};

inline NcMtpAppend nc_mtp_append(int start, int count, int pos, int synced, int verify_start, int capacity) {
    if (start + count != pos) return {pos, 0, 0};
    if (count < capacity) return {start, count, 0};
    const int pending = pos - synced;
    const int rollback = verify_start >= 0 ? std::clamp(pos - verify_start, 0, capacity / 2) : 0;
    const int keep = pending >= 0 && pending <= capacity / 2 ? pending : rollback;
    return {pos - keep, keep, keep};
}

// MTP pairs target row p with token p+1. A live prefix has no next token
// for its final row. A pending decode or prefill token supplies that pair.
inline int nc_mtp_sync_end(int pos, int history, int synced, int start, int count) {
    if (pos < 1 || history < pos || start < 0 || count < 1 || start + count != pos) return -1;
    const int end = history == pos ? pos - 1 : pos;
    return synced >= start && synced <= end ? end : -1;
}

// A slice must use the same dot-product reduction as the parent projection.
// The physical width still controls output addressing and the launch grid.
inline bool nc_fp8_narrow(int n, int k, int parent_n = 0) {
    return (parent_n > 0 ? parent_n : n) <= 1024 && k % 512 == 0;
}

// A recorded single-sequence graph captures the live GDP ring index.
// K15 needs 17 slots. A shared graph reads its slot indices from device
// tables instead, so it only needs a distinct mode bit.
inline constexpr uint64_t nc_forward_replay_key(int rows, int ring, bool verify, bool sparse, bool radix,
                                                 bool shared, uint64_t mode, uint64_t splits, uint64_t score_bucket,
                                                 bool tree = false) {
    return (uint64_t(rows) & 31ULL)
         | ((uint64_t(shared ? 0 : ring) & 31ULL) << 5)
         | (uint64_t(verify) << 10)
         | (uint64_t(sparse) << 11)
         | (uint64_t(radix) << 12)
         | (uint64_t(shared) << 13)
         | ((mode & 7ULL) << 14)
         | ((splits & 255ULL) << 17)
         | ((score_bucket & 65535ULL) << 25)
         | (uint64_t(tree) << 41);
}

// A validated topological tree is a chain iff every row is an ancestor
// of the final row. Count the pending token in both rows and last_mask.
inline bool nc_verify_is_chain(int rows, uint32_t last_mask) {
    return rows >= 1 && rows <= kNemoChonkSlotRowsMax && last_mask == (1u << rows) - 1u;
}

// Includes the complete support for T=1, Min-P=.005. Like the default
// 8-logit gather it still requires a tail check for each sampled row.
inline constexpr float kNcTightGatherMargin = 5.5f;
inline float nc_dflash_gather_margin(float temperature, float min_p) {
    // Limit the fast window to requests whose cut is inside it, leaving
    // headroom for FP32 rounding. Other requests keep the original width.
    if (!(temperature > 0.f && std::isfinite(temperature) && min_p > 0.f && min_p <= 1.f))
        return 8.f;
    return -temperature * std::log(min_p) <= kNcTightGatherMargin - .1f ? kNcTightGatherMargin : 8.f;
}

// Exactly K tight matches may hide an overflow of the original gather.
// Its uncertified top-K path samples the full distribution in token-ID
// order. Repeat the gather in that ambiguous case to preserve seeded draws.
template<class Gather>
float nc_verify_gather(float margin, const int* counts, int rows, int capacity, Gather gather) {
    gather(margin);
    if (margin < 8.f && std::find(counts, counts + rows, capacity) != counts + rows) {
        margin = 8.f;
        gather(margin);
    }
    return margin;
}

// The existing GDP and causal-convolution kernels wrap their snapshot output
// at five entries. For longer verify passes point them at contiguous slices
// of the full ring, always with write_snap=1. Each slice starts from the
// preceding slice's last state, and never overwrites the original live slot.
inline constexpr int kNcGdpKernelSlots = 5;

template<class Emit>
inline void nc_verify_slices(int slots, int live, int rows, Emit emit) {
    if (slots < kNcGdpKernelSlots || slots > kNemoChonkSlotRowsMax + 1 ||
        live < 0 || live >= slots || rows < 1 || rows >= slots)
        throw std::logic_error("NemoChonk: invalid recurrent verify range");
    for (int first = 0; first < rows;) {
        const int dst = live + 1 == slots ? 0 : live + 1;
        const int n = std::min({rows - first, slots - dst, kNcGdpKernelSlots});
        emit(first, n, live, dst);
        first += n;
        live = dst + n - 1;
    }
}

struct NcRowChunk {
    int r0 = 0;
    int n = 0;
};

// Consecutive chunks of at most kNemoChonkRowChunk rows covering [0, M) in order.
inline std::vector<NcRowChunk> nc_row_chunks(int M) {
    std::vector<NcRowChunk> out;
    for (int r0 = 0; r0 < M; r0 += kNemoChonkRowChunk) {
        const int n = (M - r0 < kNemoChonkRowChunk) ? (M - r0) : kNemoChonkRowChunk;
        out.push_back({r0, n});
    }
    return out;
}

// A shared step gives every writer an MTP draft only while all rows (pending token + draft) fit in one chunk:
// a second chunk would cost every large linear layer again.
inline bool nc_slot_step_drafts(size_t writers) {
    return writers > 0 && 2 * writers <= (size_t)kNemoChonkRowChunk;
}

// Deciding whether to submit a proposal must be independent of the draw
// from q. Otherwise verification against q uses the wrong proposal law.
inline bool nc_confident_proposal(const std::vector<float>& probs, float threshold) {
    return !probs.empty() && *std::max_element(probs.begin(), probs.end()) >= threshold;
}

// A threshold gather can return fewer than k entries. The omitted tail must
// either miss the sampler cutoff, or rank below at least k retained entries.
// Treat a tie conservatively, including equality at the Min-P threshold.
template<class Row>
inline bool nc_row_certified(const Row& row, float min_p, float temperature, int top_k = 0) {
    if (row.count <= 0 || (size_t)row.count > sizeof(row.val) / sizeof(row.val[0])) return false;
    if (!(min_p >= 0.0f && min_p <= 1.0f && temperature > 0.0f) ||
        !std::isfinite(temperature) || !std::isfinite(row.tail_bound)) return false;
    float mx = -INFINITY;
    for (int i = 0; i < row.count; ++i) {
        if (!std::isfinite(row.val[i])) continue;
        mx = std::max(mx, row.val[i]);
    }
    if (!std::isfinite(mx)) return false;
    const float cutoff = mx - 30.0f * temperature;
    const float threshold = min_p > 0.0f ? std::max(cutoff, mx + temperature * std::log(min_p)) : cutoff;
    if (row.tail_bound < threshold) return true;
    if (top_k <= 0 || top_k > row.count) return false;
    // Sampler::build_dist ranks FP32 weights, breaking ties by token ID.
    // A strict logit gap can disappear after exponentiation.
    const float inv_t = 1.0f / temperature;
    const float tail_weight = std::exp((row.tail_bound - mx) * inv_t);
    int above_tail = 0;
    for (int i = 0; i < row.count; ++i) {
        const float v = row.val[i];
        if (!std::isfinite(v) || v <= row.tail_bound) continue;
        if (std::exp((v - mx) * inv_t) > tail_weight && ++above_tail >= top_k) return true;
    }
    return false;
}

// The gather of a shared step keeps the logits within 8 of the best one. With Top-K and no Min-P a confident row holds
// fewer than top_k of them and is not certified, which costs a read of its full logits. These rows gather again, wider,
// from the logits still on the GPU.
inline constexpr float kNcWiderGathers[] = {16.f, 32.f};

// Whether sampling the certified candidates draws the same token as the full logits. Sampler::build_dist keeps token-ID
// order when Top-P is off and no more than top_k tokens pass the cutoff; sample_from_topk always sorts by weight.
template<class Row>
inline bool nc_topk_draw_matches_full(const Row& row, float min_p, float temperature, float top_p, int top_k) {
    if (top_p < 1.f) return true;
    float mx = -INFINITY;
    for (int i = 0; i < row.count; ++i) if (std::isfinite(row.val[i])) mx = std::max(mx, row.val[i]);
    const float cutoff = mx - 30.f * temperature;
    const float threshold = min_p > 0.f ? std::max(cutoff, mx + temperature * std::log(min_p)) : cutoff;
    int pass = 0;
    for (int i = 0; i < row.count; ++i) pass += std::isfinite(row.val[i]) && row.val[i] > threshold;
    return pass > top_k;
}

struct NcRowSampling {
    float min_p = 0.f, temperature = 1.f, top_p = 1.f;
    int top_k = 0;  // 0: never gathers again
};

// Replaces the rows of a finished step that Top-K could not certify. `gather(width, wide)` returns every row of the step
// for a wider window, merged over the ranks. A row that still does not qualify is left as it was, for the full read.
template<class Row, class Gather>
inline int nc_widen_topk_rows(std::vector<Row>& rows, const std::vector<NcRowSampling>& how, int capacity, Gather gather) {
    if (rows.size() != how.size()) throw std::logic_error("nemochonk: one sampling entry per shared row");
    std::vector<size_t> open;
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& h = how[i];
        if (h.top_k > 0 && h.top_k < capacity && h.temperature > 0.f &&
            !nc_row_certified(rows[i], h.min_p, h.temperature, h.top_k)) open.push_back(i);
    }
    int passes = 0;
    std::vector<Row> wide;
    for (const float width : kNcWiderGathers) {
        if (open.empty()) break;
        gather(width, wide);
        if (wide.size() != rows.size()) throw std::logic_error("nemochonk: wrong number of gathered rows");
        ++passes;
        std::erase_if(open, [&](size_t i) {
            const auto& h = how[i];
            if (!nc_row_certified(wide[i], h.min_p, h.temperature, h.top_k) ||
                !nc_topk_draw_matches_full(wide[i], h.min_p, h.temperature, h.top_p, h.top_k)) return false;
            rows[i] = wide[i];
            return true;
        });
    }
    return passes;
}

// A request owns its pending row and optional bonus row. Capture full logits
// by global batch index while the engine is still held. The next step can
// overwrite the device buffer before this writer gets to sample its rows.
template<class Row>
struct NcStepOutput {
    std::array<Row, 2> rows;
    std::array<std::vector<float>, 2> full;
    float min_p = 0.0f, temperature = 1.0f, top_p = 1.0f;
    int top_k = 0;
    bool keep_full = false;  // a tool grammar masks these rows: certification of the unmasked row is not enough
    int shared = 0, draft_rows = 0, fallbacks = 0;

    template<class Read>
    void capture(const std::vector<Row>& batch, size_t first, int drafts, Read read) {
        if (drafts < 0 || drafts > 1 || first >= batch.size() || batch.size() - first <= (size_t)drafts)
            throw std::logic_error("nemochonk: invalid shared row span");
        ++shared;
        draft_rows += drafts;
        for (auto& v : full) v.clear();
        for (int i = 0; i <= drafts; ++i) {
            rows[i] = batch[first + i];
            if (keep_full ||
                ((min_p > 0.0f || top_k > 0) && !nc_row_certified(rows[i], min_p, temperature, top_k))) {
                read((int)first + i, full[i]);
                ++fallbacks;
            }
        }
    }
};

// Default active-writer occupancy ceiling for NemoChonkSlotPool MTP drafting (validated via live 2x B70 AB/BA).
// At active_writers <= 2, solo (C=1) runs full Depth-K MTP and C=2 fits 1 draft/slot in one 4-row chunk;
// above 2 active writers, MTP drafting stays off even if a partial rendezvous batch has <= 2 writers.
inline constexpr int kNemoChonkAdaptiveMtpDefaultMaxActive = 2;

// Parse XE_NC_ADAPTIVE_MTP_MAX_ACTIVE (fail-closed):
//   unset / empty / "auto" -> default_max_active
//   "0"                    -> disable MTP drafting in NemoChonkSlotPool for all occupancies
//   "1" .. "16"            -> permit MTP drafting only while active decoding writers <= threshold
inline int nc_adaptive_mtp_max_active(const char* env_val,
                                      int default_max_active = kNemoChonkAdaptiveMtpDefaultMaxActive) {
    if (env_val == nullptr || env_val[0] == '\0' || std::strcmp(env_val, "auto") == 0) {
        return default_max_active;
    }
    const char* p = env_val;
    for (const char* q = p; *q; ++q) {
        if (*q < '0' || *q > '9') {
            throw std::invalid_argument(
                std::string("Fail-closed: XE_NC_ADAPTIVE_MTP_MAX_ACTIVE must be 'auto' or an integer in 0..") +
                std::to_string(kNemoChonkSlotRowsMax) + " (got '" + env_val + "')");
        }
    }
    if (std::strlen(p) > 4) {
        throw std::invalid_argument(
            std::string("Fail-closed: XE_NC_ADAPTIVE_MTP_MAX_ACTIVE must be 'auto' or an integer in 0..") +
            std::to_string(kNemoChonkSlotRowsMax) + " (got '" + env_val + "')");
    }
    char* end = nullptr;
    const long v = std::strtol(p, &end, 10);
    if (end == nullptr || *end != '\0' || v < 0 || v > kNemoChonkSlotRowsMax) {
        throw std::invalid_argument(
            std::string("Fail-closed: XE_NC_ADAPTIVE_MTP_MAX_ACTIVE must be 'auto' or an integer in 0..") +
            std::to_string(kNemoChonkSlotRowsMax) + " (got '" + env_val + "')");
    }
    return (int)v;
}

// Occupancy-aware MTP draft gates for NemoChonkSlotPool:
// - Solo turn: active_writers == 1 (or 0 if non-shared writer), permitted iff max_active >= 1 and active_writers <= max_active.
// - Shared step: checks total active decoding writers (not only the current rendezvous batch size) against max_active
//   so partial rendezvous batches under C >= 3 load never fire mtp_propose_slots and lose slot-kernel/graph-replay paths.
inline bool nc_adaptive_mtp_allow_solo(int active_writers, int max_active) {
    if (max_active <= 0) return false;
    return active_writers <= max_active;
}

inline bool nc_adaptive_mtp_allow_shared(size_t step_writers, int active_writers, int max_active) {
    if (max_active <= 0 || active_writers <= 0 || active_writers > max_active) return false;
    return nc_slot_step_drafts(step_writers);
}

struct NcSlotsConfig {
    int slots = 1;
    int tp_size = 1;
    int ep_size = 1;            // pure expert parallelism (--ep), not the expert split inside --tp
    int block_begin = 0;
    int block_end = 0;
    int num_blocks = 0;
};

// Empty when the engine may hold several slots with this layout; otherwise the reason (fail-closed).
inline std::string nc_slots_config_error(const NcSlotsConfig& c) {
    if (c.slots <= 1) return {};
    if (c.slots > kNemoChonkSlotRowsMax) return "NemoChonk: at most 16 sequence slots";
    if (c.block_begin != 0 || c.block_end != c.num_blocks) return "NemoChonk: several slots do not run with --pp";
    if (c.ep_size > 1) return "NemoChonk: several slots do not run with --ep";
    if (c.tp_size > 2) return "NemoChonk: several slots run on one GPU or --tp 2";
    // EXL3 on --tp 2 (vocab-sharded head, experts e % 2 == rank in each rank's tier) runs a shared step through the
    // per-row kernels of its serial decode: grouped EXL3 expert decode with 1..4 tokens per expert, the per-row
    // cross-rank expert sum and the EXL3 head (tests/test_nemochonk_exl3_rowinv_ocl_cpu.cpp).
    return {};
}

// What a slot-mode load should lower when the memory does not fit.
inline constexpr const char* kNcSlotsFitHint =
    "lower --max-seq, XE_NC_KV_POOL_TOKENS, --max-concurrent or --prefill-chunk / XE_NC_PREFILL_CHUNK, or use --mtp-k 0";

// Checked once the expert tier is decided: the streamed (3-tier) expert path is validated only for EXL3.
inline std::string nc_slots_residency_error(int slots, bool exl3, bool tier_active, double need_gib = 0.0,
                                            double avail_gib = 0.0) {
    if (slots > 1 && !exl3 && tier_active) {
        std::string msg = "NemoChonk: several slots on a non-EXL3 checkpoint need every routed expert resident in VRAM";
        if (need_gib > 0.0) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), " (experts %.2f GiB, %.2f GiB left after KV and scratch)", need_gib, avail_gib);
            msg += buf;
        }
        return msg + ": " + kNcSlotsFitHint;
    }
    return {};
}

// Whether EXL3 experts may skip the tier when all of them fit in VRAM. One slot does by default, several slots only with
// XE_NC_X3_SLOT_RESIDENT=1 (`slot_opt_in`). XE_NC_X3_TIER=1 (`force_tier`) always keeps the tier.
inline bool nc_exl3_can_reside(bool resident_kernels, int slots, bool slot_opt_in, bool force_tier) {
    return resident_kernels && !force_tier && (slots <= 1 || slot_opt_in);
}

// Rows of one prefill forward, the same rule NemoChonkPipeline::prefill_from applies: XE_NC_PREFILL_CHUNK
// (`env_chunk`, 0 = unset), else --prefill-chunk capped to 2048 (3-tier) or 4096, else 2048 / 4096 (TP) / 1024.
// Resident EXL3 experts take 2048: decoding a trellis tile costs the same for 20 rows as for 128.
inline int nc_prefill_step(int env_chunk, int chunk, bool is_3tier, bool tp, bool exl3 = false) {
    if (env_chunk > 0) return env_chunk;
    if (chunk > 0) return chunk < (is_3tier ? 2048 : 4096) ? chunk : (is_3tier ? 2048 : 4096);
    return is_3tier ? 2048 : (tp ? 4096 : (exl3 ? 2048 : 1024));
}

// Wide EXL3 reuses two allocations that are otherwise idle during the expert sweep.
// The phase arena holds BF16 results for every (token, routing rank) plus IDs and
// weights. The ordinary MoE pair buffer holds one BF16 latent per input token.
// Round down to whole mixer strips so each new sweep starts at a strip boundary.
inline constexpr int kNcWideStrip = 2048;
inline int nc_exl3_wide_rows(int requested, size_t arena_bytes, size_t latent_rows, int latent, int top_k) {
    if (requested < kNcWideStrip || latent <= 0 || top_k <= 0) return 0;
    if (top_k > 32) throw std::runtime_error("NemoChonk: EXL3 reduction supports at most 32 experts per token");
    const size_t pair_bytes = (size_t)latent * sizeof(uint16_t) + sizeof(int32_t) + sizeof(float);
    size_t cap = arena_bytes / pair_bytes / (size_t)top_k;
    if (cap > latent_rows) cap = latent_rows;
    if (cap > (size_t)requested) cap = (size_t)requested;
    return (int)(cap / kNcWideStrip) * kNcWideStrip;
}

inline int nc_env_prefill_chunk() {
    if (const char* ev = std::getenv("XE_NC_PREFILL_CHUNK")) {
        const int v = std::atoi(ev);
        if (v >= 256 && v <= 32768) return v;
    }
    return 0;
}

// --tp 2 collectives of more than 32 rows (prompt chunks) through P2P: INT8 (lossy, half the bytes) or BF16, which adds
// in the same order and precision as the host relay (XE_TP_NO_P2P=1), so both transports give the same bits.
// XE_NC_TP_I8_AR (0/off or anything else) wins; then --tp-collective-dtype (opt: 1 int8, 0 bf16); not given: INT8.
inline bool nc_tp_i8_collectives(const char* env, int opt) {
    if (env != nullptr && *env) {
        const std::string v(env);
        return v != "0" && v != "off";
    }
    return opt != 0;
}

// Rows the forward scratch must hold from load on with several slots, so that no request allocates device memory:
// a prefill chunk, an MTP catch-up of `mtp_catchup_rows` hidden states, or a shared / verify step of `step_rows`.
// With the wide sweep enabled (`wide_sweep`, see nc_wide_sweep_enabled) the wide prefill runs strips of kNcWideStrip
// rows whatever the prefill chunk, so the frozen scratch holds at least that many rows.
inline int nc_slot_scratch_rows(int prefill_step, int mtp_catchup_rows, int step_rows, bool wide_sweep = false) {
    int r = prefill_step;
    if (mtp_catchup_rows > r) r = mtp_catchup_rows;
    if (step_rows > r) r = step_rows;
    if (wide_sweep && kNcWideStrip > r) r = kNcWideStrip;
    return r;
}

// Device bytes a slot-mode load still allocates after the routed experts are sized, with every expert resident: one
// int32 slot map of `num_experts` per MoE layer (MTP's included), the peer buffers of --tp 2 / --ep (two all-reduce
// slots of `ar_rows` rows, the INT8 pack buffer, flags, sync word and the two peer tables) and the 64-byte position
// buffer. The scratch and the whole KV memory are taken before the experts, so no request allocates afterwards.
inline uint64_t nc_slot_after_experts_bytes(int moe_layers, int num_experts, bool peer_bufs, int dim, int latent,
                                            int ar_rows) {
    uint64_t b = (uint64_t)moe_layers * (uint64_t)num_experts * sizeof(int32_t) + 64;
    if (peer_bufs) {
        const uint64_t row_b = ((uint64_t)dim * 2 > (uint64_t)latent * 4) ? (uint64_t)dim * 2 : (uint64_t)latent * 4;
        const uint64_t wide = (uint64_t)(dim > latent ? dim : latent);
        const uint64_t pack = ((((uint64_t)ar_rows * wide) + 15ULL) & ~15ULL) + (uint64_t)ar_rows * sizeof(float);
        b += 2ULL * (uint64_t)ar_rows * row_b + pack + 64 + 256 + 2 * sizeof(uint64_t) + 2 * sizeof(uint64_t);
    }
    return b;
}

// Device memory a slot-mode load keeps free after the experts: the driver margin (--vram-reserve-mb /
// XE_VRAM_RESERVE_MB, which L0Runtime also enforces on every allocation) plus any extra reserve, each counted once, plus
// what the load allocates after the experts. The scratch is already allocated, so no scratch term remains.
inline uint64_t nc_slot_vram_reserve(uint64_t driver_margin, uint64_t after_experts) {
    return driver_margin + after_experts;
}

// KV memory of one slot: every KV array of the slot (FP8 / BF16 KV rows, indexer keys, key scales of every DSA layer
// and of MTP) in one virtual range, so that the range rounds up to whole pages once instead of once per array. The range
// is cut in blocks of kNcKvBlockTokens tokens; inside a block each array keeps its rows contiguous. Row `pos` of array
// `a` is at off[a] + (pos >> kNcKvBlockShift) * block + (pos % kNcKvBlockTokens) * row[a] (nc_kv_off in
// kernels/nemochonk_ops.cl). An array of its own ([max_seq, row]) is the same formula with block = kNcKvBlockTokens * row.
inline constexpr int kNcKvBlockShift = 7;  // NC_KV_BLK_SHIFT in kernels/nemochonk_ops.cl
inline constexpr int kNcKvBlockTokens = 1 << kNcKvBlockShift;

struct NcKvLayout {
    std::vector<uint64_t> row;  // bytes per token of each array (0 = the array does not exist)
    std::vector<uint64_t> off;  // byte offset of each array inside a block
    uint64_t block = 0;         // bytes of one block (all arrays, kNcKvBlockTokens tokens)
    uint64_t row_sum() const { return block / (uint64_t)kNcKvBlockTokens; }
    // Bytes from the start of the range that hold tokens [0, tokens) of every array.
    uint64_t bytes_for(int tokens) const {
        return tokens <= 0 ? 0 : ((uint64_t)tokens + kNcKvBlockTokens - 1) / kNcKvBlockTokens * block;
    }
};

// Rows must be multiples of 4 bytes, so that every array of every block starts 512-byte aligned (the kernels read
// 16-byte vectors); block must stay below 4 GiB (a 32-bit kernel argument). Throws otherwise (fail-closed).
inline NcKvLayout nc_kv_layout(const std::vector<uint64_t>& rows) {
    NcKvLayout l;
    l.row = rows;
    for (uint64_t r : rows) {
        if (r % 4 != 0) throw std::runtime_error("NemoChonk: a KV row of the slots' layout is not a multiple of 4 bytes");
        l.off.push_back(l.block);
        l.block += r * (uint64_t)kNcKvBlockTokens;
    }
    if (l.block >= (1ULL << 32)) throw std::runtime_error("NemoChonk: the slots' KV block exceeds 4 GiB");
    return l;
}

// Byte offset of row `pos` of an array in a range laid out in blocks (the kernels' nc_kv_off).
inline uint64_t nc_kv_off(int pos, uint64_t block, uint64_t row) {
    return (uint64_t)(pos >> kNcKvBlockShift) * block + (uint64_t)(pos & (kNcKvBlockTokens - 1)) * row;
}

// Physical memory of the slots' KV pool: `pool_tokens` tokens of every array shared by all slots, plus per slot one block
// and one page, the most a slot's range can round up (so `pool_tokens` tokens always fit, however they are spread).
inline uint64_t nc_kv_pool_bytes(uint64_t pool_tokens, const NcKvLayout& l, int slots, uint64_t page) {
    return pool_tokens * l.row_sum() + (uint64_t)slots * (l.block + page);
}

// Pages that hold `tokens` tokens of one slot's range.
inline uint64_t nc_kv_slot_pages(const NcKvLayout& l, int tokens, uint64_t page) {
    return (l.bytes_for(tokens) + page - 1) / page;
}

// How the wide sweep adds the experts of a token. Atomic: float atomics, the bits follow the GPU's scheduling. Ordered:
// router order, exact (EXL3 with every expert of a layer on one rank). None: no reduction exists (EXL3 across ranks).
enum class NcWideReduce { Atomic, Ordered, None };

// Whether a stage may run the 1-sweep wide 3-tier prefill at all. The sweep reads every expert once across up to 32K
// tokens, which pays when experts stream from RAM or disk (`all_vram` false: EXL3 has not loaded every local expert in
// VRAM; the non-EXL3 pool always loads on demand). With atomic sums a request's logits depend on what else runs, so a
// shared batch is no longer the serial run row by row: that sweep runs only with one slot. The ordered one runs with any
// number of slots. Otherwise the chunked prefill runs (fixed reduction order, exact). XE_NC_WIDE_PREFILL=1 (`env_force`)
// runs an existing sweep anyway; XE_NC_NO_WIDE_PREFILL=1 (`env_off`) never runs it. A stage with the sweep disabled
// keeps no scratch for it (its phase arena and second stream buffer).
inline bool nc_wide_sweep_enabled(bool tier_active, bool all_vram, int slots, bool env_off, bool env_force,
                                  NcWideReduce reduce = NcWideReduce::Atomic) {
    if (!tier_active || env_off || reduce == NcWideReduce::None) return false;
    if (env_force) return true;
    return !all_vram && (slots <= 1 || reduce == NcWideReduce::Ordered);
}

// Whether a prompt runs the wide sweep: every stage has it enabled (one decision for every rank), no pure --ep, more
// than one strip left, and `scratch_rows`, the smallest scratch any rank froze at load (0: none frozen, the scratch
// grows on demand), holds a whole strip.
inline bool nc_use_wide_prefill(bool every_stage_enabled, bool ep_mode, int rem_toks, int scratch_rows = 0) {
    if (!every_stage_enabled || ep_mode || rem_toks <= kNcWideStrip) return false;
    return scratch_rows == 0 || scratch_rows >= kNcWideStrip;
}

// Cancellation of a forward that two ranks run in parallel. Both must leave at the same block: if each asked the client's
// state itself, one could stop just before the other sees the cancel, and the other would wait in its next collective
// for ever. The first rank to reach check number n asks; the other takes that answer, so both ranks must make the same
// checks in the same order.
class NcRankAbort {
public:
    // Empty when there is nothing to ask, like the callback it wraps.
    explicit NcRankAbort(const std::function<bool()>& ask) : ask_(ask) {
        if (!ask_) return;
        for (int r = 0; r < 2; ++r) rank_[r] = [this, r] { return check(r); };
    }
    NcRankAbort(const NcRankAbort&) = delete;
    NcRankAbort& operator=(const NcRankAbort&) = delete;
    const std::function<bool()>* rank(int r) const { return &rank_[r]; }

private:
    bool check(int r) {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t n = next_[r]++;
        if (n == answers_.size()) answers_.push_back(ask_());
        return answers_[n];
    }
    const std::function<bool()>& ask_;
    std::function<bool()> rank_[2];
    std::mutex mu_;
    std::vector<bool> answers_;
    size_t next_[2] = {0, 0};
};

// Grows the KV memory of one slot on every rank before a parallel forward. `fits(rank)` maps the memory on that rank
// (each rank must try, so no short-circuit), `make_room()` frees an idle slot on every rank and returns false when
// there is none. Returns false when the memory stays short.
template <class Fits, class MakeRoom>
inline bool nc_reserve_all_ranks(int n_ranks, Fits&& fits, MakeRoom&& make_room) {
    for (int guard = 0; guard < (1 << 16); ++guard) {
        bool ok = true;
        for (int r = 0; r < n_ranks; ++r) ok = fits(r) && ok;
        if (ok) return true;
        if (!make_room()) return false;
    }
    return false;
}

} // namespace xe2
