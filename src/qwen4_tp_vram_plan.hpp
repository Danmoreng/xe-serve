// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// GPU-free VRAM planning helpers for Qwen4 tensor-parallel serving (#535).
//
// Two decisions previously oversubscribed 2x 24 GiB cards by a small margin:
//   1. q4_tp_sp_moe_eligible() only compared full-MoE bytes against `total - 6 GiB`, ignoring the
//      actual non-MoE/MTP/KV/scratch resident set.  `q4_tp_sp_moe_fits()` accounts for every bucket.
//   2. The unified KV pool target took every remaining byte before the deferred TP2 EXL3 MoE
//      weights were allocated, and the default 2048-token prefill arena pushed rank 0 over the
//      1 GiB driver reserve by 0.18 GiB.  `q4_tp_pick_prefill_chunk()` sizes the cold prefill
//      chunk from the real deferred-MoE + scratch + reserve budget, and
//      `q4_kv_pool_target_bytes()` subtracts the deferred weights from the VMEM pool cap.
//
// All inputs are byte counts/dimensions; the header has no Level-Zero or model dependencies so
// CPU unit tests can exercise the exact dispatch math.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <vector>

namespace xe2 {

inline constexpr uint64_t q4_align64k(uint64_t bytes) noexcept {
    return (bytes + 65535ULL) & ~65535ULL;
}

inline constexpr uint64_t q4_sat_add(uint64_t a, uint64_t b) noexcept {
    return a > std::numeric_limits<uint64_t>::max() - b ? std::numeric_limits<uint64_t>::max() : a + b;
}

// Complete accounting of the device allocations made by Qwen4Engine::alloc_scratch_and_kv()
// before deferred TP MoE weights are loaded.  Mirrors src/qwen4_model.cpp so the planner can
// reserve headroom without touching a GPU.
struct Q4PrefillScratchShape {
    int max_batch = 2048;
    int hidden_size = 2048;
    int hc_count = 4;
    int hc_lowrank = 256;
    int ple_embed_dim = 2048;
    int num_heads = 16;
    int head_dim = 256;
    int num_kv_heads = 2;
    int vocab_size = 248320;
    int gdn_num_k_heads = 16;
    int gdn_num_v_heads = 32;
    int gdn_k_head_dim = 128;
    int gdn_v_head_dim = 128;
    int num_experts = 256;
    int top_k = 8;
    int moe_intermediate_size = 512;
    int shared_expert_intermediate_size = 512;
    int indexer_n_heads = 4;
    int indexer_head_dim = 128;
    int indexer_compress_ratio = 4;
    int indexer_budget = 2048;
    int max_seq = 4096;
    int max_decode_batch = 8;
    int max_splits = 128;
    int tp_size = 1;
    int tp_rank = 0;
    int num_layers = 40;
    int num_linear_layers = 0;
    int num_ple_layers = 0;
    bool has_mtp = false;
    bool sp_moe = false;
    bool has_i8_had128 = false;
    bool use_int8_bf16_prefill = false;
    bool use_crht2b_idx = false;
    bool is_exl3 = false;
    bool any_multi_part_exl3 = false;
    bool has_lora = false;
    int lora_max_rank = 0;
    bool kv_asym_ratio12 = false;
    bool gdn_sstate_bf16 = false;
    bool has_shadow_lm_head = false;
    bool ue_device_count = false;
    // Manifold-KV sink rows, crht2b RMS planes, and any other fixed per-layer device constants.
    uint64_t static_extra_bytes = 0;
};

inline uint64_t q4_prefill_scratch_bytes(const Q4PrefillScratchShape& s) {
    const auto u = [](int v) -> uint64_t { return v > 0 ? static_cast<uint64_t>(v) : 0ULL; };
    const uint64_t M = u(s.max_batch);
    const uint64_t H = u(s.hidden_size);
    const uint64_t hc_dim = u(s.hc_count) * H;
    const uint64_t hc_lr = u(s.hc_lowrank);
    const uint64_t ple_dim = u(s.ple_embed_dim);
    const uint64_t gdn_k = u(s.gdn_num_k_heads) * u(s.gdn_k_head_dim);
    const uint64_t gdn_v = u(s.gdn_num_v_heads) * u(s.gdn_v_head_dim);
    const uint64_t gdn_qkv = 2 * gdn_k + gdn_v;
    const uint64_t gdn_qkvz = gdn_qkv + gdn_v;
    const uint64_t gdn_ab = 2 * u(s.gdn_num_v_heads);
    const int tp = std::max(1, s.tp_size);
    const uint64_t hk_local = u(std::max(1, s.gdn_num_k_heads / tp));
    const uint64_t hv_local = u(std::max(1, s.gdn_num_v_heads / tp));
    const uint64_t gdn_k_loc = hk_local * u(s.gdn_k_head_dim);
    const uint64_t gdn_v_loc = hv_local * u(s.gdn_v_head_dim);
    const uint64_t gdn_c_qkv = 2 * gdn_k_loc + gdn_v_loc;
    const uint64_t qsa_q = u(s.num_heads) * u(s.head_dim);
    const uint64_t qsa_qkvg = 2 * qsa_q + 2 * u(s.num_kv_heads) * u(s.head_dim);
    const uint64_t idx_q = u(s.indexer_n_heads) * u(s.indexer_head_dim);
    const uint64_t idx_qk =
        u(s.indexer_n_heads + 1) * u(s.indexer_head_dim);
    const uint64_t idx_sel_groups = u(s.indexer_budget / std::max(1, s.indexer_compress_ratio));
    const uint64_t E = u(s.num_experts);
    const uint64_t I_moe = u(s.moe_intermediate_size);
    const uint64_t I_sh = u(s.shared_expert_intermediate_size);
    const uint64_t P = M * u(s.top_k);
    const uint64_t max_lin_k = [&] {
        uint64_t k = std::max({H, hc_dim, gdn_v, qsa_q});
        if (s.num_experts == 0) k = std::max(k, I_sh);
        return k;
    }();
    const uint64_t max_groups =
        (u(s.max_seq) + u(std::max(1, s.indexer_compress_ratio)) - 1) / u(std::max(1, s.indexer_compress_ratio));
    const uint64_t n_qsa_tiles = ((M + 15) / 16) * 2;
    const uint64_t wy_chunks = (M + 63) / 64;
    const uint64_t wy_pad = wy_chunks * 64;

    // Shared phase arena: only the largest phase is resident.
    uint64_t ph_hc = q4_align64k(M * hc_dim * 2);
    uint64_t ph_ple = q4_align64k(M * hc_dim * 2) + q4_align64k(M * H * 2) + q4_align64k(M * hc_dim * 2);
    uint64_t ph_gdn = 0;
    for (uint64_t b : {
             M * gdn_qkvz * 2,
             M * gdn_qkv * 2,
             M * gdn_ab * 2,
             M * gdn_v * 2,
             M * gdn_v * 2,
             M * u(s.gdn_num_k_heads) * u(s.gdn_k_head_dim) * 4,
             M * u(s.gdn_num_k_heads) * u(s.gdn_k_head_dim) * 4,
             M * u(s.gdn_num_v_heads) * 4,
             M * u(s.gdn_num_v_heads) * 4,
             hv_local * wy_pad * u(s.gdn_k_head_dim) * 2,
             hv_local * wy_pad * u(s.gdn_k_head_dim) * 2,
             hv_local * wy_pad * u(s.gdn_k_head_dim) * 2,
             hv_local * wy_pad * u(s.gdn_k_head_dim) * 2,
             hv_local * wy_chunks * 64 * 64 * 2,
             hv_local * wy_chunks * 4,
         }) {
        ph_gdn += q4_align64k(b);
    }
    const uint64_t idx_scores_floats =
        std::min(M * max_groups, std::max<uint64_t>(128 * max_groups, (12ULL << 20) / sizeof(float)));
    uint64_t ph_qsa = 0;
    for (uint64_t b : {
             M * qsa_qkvg * 2,
             M * qsa_q * 2,
             M * qsa_q * 2,
             M * qsa_q * 2,
             M * idx_qk * 2,
             M * idx_q * 2,
             idx_scores_floats * 4,
             M * idx_sel_groups * 4,
             n_qsa_tiles * 8 * idx_sel_groups * 4,
             n_qsa_tiles * 8 * idx_sel_groups,
         }) {
        ph_qsa += q4_align64k(b);
    }
    if (s.kv_asym_ratio12) ph_qsa += q4_align64k((n_qsa_tiles / 2) * 8192 * 2);
    const uint64_t max_tiles = P / 32 + E + 1;
    uint64_t ph_moe = 0;
    for (uint64_t b : {
             M * (E + 1) * 2,
             P * 4,
             M * 2 * I_sh * 2,
             M * I_sh * 2,
             M * H * 2,
             P * 2 * I_moe * 2,
             (P + M) * I_moe * 2,
             P * H * 2,
             std::max<uint64_t>(1, (P + 2047) / 2048) * (E + 1) * 4,
             P * 4,
             P * 4,
             max_tiles * 3 * 4,
             uint64_t{64} * 4,
             P * H,
             P * 4,
         }) {
        ph_moe += q4_align64k(b);
    }
    uint64_t bytes = std::max({ph_hc, ph_ple, ph_gdn, ph_qsa, ph_moe});

    // Fixed non-KV layer states (S_state, conv ring, raw save, indexer ring, MTP).
    const uint64_t save_rows = u(std::min(s.max_decode_batch, 16));
    if (s.num_linear_layers > 0) {
        const uint64_t state_bytes = hv_local * u(s.gdn_k_head_dim) * u(s.gdn_v_head_dim) *
                                     (s.gdn_sstate_bf16 ? 2ULL : 4ULL);
        bytes += u(s.num_linear_layers) *
                 (state_bytes + 16 * gdn_c_qkv * 2 + save_rows * gdn_c_qkv * 2 + save_rows * (2 * hv_local) * 2);
    }
    const int qsa_layers = std::max(0, s.num_layers - s.num_linear_layers);
    bytes += u(qsa_layers) * 64 * u(s.indexer_head_dim) * 2;
    bytes += u(s.num_ple_layers) * 32 * hc_dim * 2;
    if (s.has_mtp && s.tp_rank == 0) bytes += 64 * u(s.indexer_head_dim) * 2 + u(s.max_decode_batch) * hc_dim * 2;

    // TP collective receive slab + SP-MoE buffers.
    if (s.tp_size > 1) bytes += 2 * u(s.tp_size) * M * H * 2;
    if (s.sp_moe) bytes += u(s.max_decode_batch) * H * 2 + 2 * ((M + u(tp) - 1) / u(tp)) * H * 2;
    // Dedicated MoE plumbing held outside the shared phase arena (#535 M3).
    bytes += P * 4; // d_topk_w_
    bytes += M * 4; // d_sh_gate_
    const uint64_t moe_grp_stride16 = (16ULL * u(s.top_k) <= 128) ? 128ULL : 256ULL;
    bytes += std::max<uint64_t>(4ULL * moe_grp_stride16, 6ULL * 256ULL) * sizeof(int);
    if (s.num_experts > 0 && s.moe_intermediate_size >= 128) {
        const uint64_t dec_rows = std::max<uint64_t>(8, u(s.max_decode_batch));
        const uint64_t n_rows = dec_rows * std::max<uint64_t>(1, u(s.top_k)) + dec_rows + 1u;
        const uint64_t n_blks = I_moe / 128u;
        bytes += std::max<uint64_t>(64, n_rows * n_blks * 4u); // d_moe_gu_cnt_
    }
    if (s.ue_device_count) bytes += u(s.num_layers) * 16u * 4u + 16u; // d_ue_bitmap_ + d_ue_out_

    // Layer input / HC buffers.
    bytes += M * 4 + M * 3 * 4 + M * H * 2 + M * ple_dim * 2;
    bytes += M * hc_dim * 2 * 2 + M * hc_dim + M * u(s.hc_count) * 4 + M * hc_lr + M * 4 + M * hc_lr * 2;
    bytes += M * u(s.hc_count) * 4 + M * u(s.hc_count) * 16; // d_hc_inj + d_hc_partial_inj
    bytes += M * H * 2 * 2;                                  // d_mixed + d_blk_out
    bytes += M * hc_dim * 2;            // d_ple_gvn
    if (s.has_mtp && s.tp_rank == 0) {
        bytes += M * hc_dim * 2 + u(s.max_decode_batch) * hc_dim * 2 + M * H * 2 + M * hc_dim * 2 + M * H * 2;
    }
    if (s.has_lora) bytes += M * u(std::max(1, s.lora_max_rank)) * 4;

    // Mid attention output buffers.
    const uint64_t mid_slots =
        std::max(u(std::max(s.max_decode_batch, 16)) * u(s.num_heads) * u(s.max_splits), M * u(s.num_heads));
    bytes += mid_slots * u(s.head_dim) * 4 + mid_slots * 2 * 4;
    bytes += n_qsa_tiles * 4;

    // QSA top-k histograms/candidates.
    const uint64_t topk_hist_rows = std::min<uint64_t>(M, 512);
    bytes += topk_hist_rows * 2048 * 4;
    bytes += 512ULL * 2048 * 4 + 512ULL * 4;
    const uint64_t total_state_layers = u(s.num_layers) + ((s.has_mtp && s.tp_rank == 0) ? 1u : 0u);
    bytes += total_state_layers * 2 * idx_qk * 2;
    if (s.use_crht2b_idx) bytes += M * 4 * 128 + M * 4 * 4 * 2 + 128 * 4 * 2;

    // Dense/EXL3 scratch.
    bytes += q4_align64k(std::max<uint64_t>(M, 16) * max_lin_k);
    const uint64_t sx_rows = std::max<uint64_t>(s.has_mtp ? u(s.hc_count) * M : M, 16);
    bytes += sx_rows * 4;
    if (s.use_int8_bf16_prefill) bytes += std::max<uint64_t>(8ULL << 20, 256 * max_lin_k) + 32768ULL * 4;
    bytes += 64;
    if (s.has_i8_had128) bytes += M * max_lin_k * 2;
    if (s.is_exl3) {
        const uint64_t max_k_moe = std::max(H, I_moe);
        const uint64_t min_dec_gu = 2 * std::min<uint64_t>(M, 16) * u(s.top_k) * H;
        const uint64_t a_f16 = std::max({M * max_lin_k, P * max_k_moe, min_dec_gu});
        const uint64_t sx_elems =
            std::max((max_lin_k / 128) * M, (max_k_moe / 128) * P);
        const uint64_t xhat = std::max(M, P);
        bytes += a_f16 * 2 + sx_elems * 4 + xhat * 4;
        if (s.any_multi_part_exl3) {
            const uint64_t max_part_n = std::max({gdn_qkv, gdn_v, 2 * qsa_q, I_sh});
            bytes += M * max_part_n * 2;
        }
    }

    // Fixed decode-batch buffers (LM head, top-k mass, HC helpers).
    bytes += u(s.max_decode_batch) * u(s.vocab_size) * 4;
    bytes += (s.has_shadow_lm_head ? u(s.max_decode_batch) : 1ULL) * u(s.vocab_size) * 2;
    const uint64_t max_lm_wg = std::max<uint64_t>((u(s.vocab_size) + 7) / 8, 1);
    bytes += u(s.max_decode_batch) * max_lm_wg * 4 * 2;
    bytes += u(s.max_decode_batch) * 4;
    bytes += u(s.max_decode_batch) * 128 * 64 * 4 * 2;
    bytes += u(s.max_decode_batch) * (128 * 4 * 3 + 64 * 4 * 2);
    const uint64_t dec_max16 = u(std::max(s.max_decode_batch, 16));
    bytes += dec_max16 * (H * 2 + u(s.top_k + 1) * I_moe * 2);
    bytes += dec_max16 * max_lin_k * 2;
    bytes += u(s.max_decode_batch) * (H + 4);
    const uint64_t n_dn = hc_lr / 16;
    bytes += n_dn * 16 * 16 * 16 * 4 + (n_dn + H / 128) * 4;
    bytes += 64;
    bytes += 64;
    bytes += s.static_extra_bytes;
    return bytes;
}

// The per-rank unified KV pool cap may only use VRAM left after the driver reserve AND the
// deferred TP2 MoE weight allocation that happens later in Qwen4TPGroup's dual-rank loader.
inline uint64_t q4_kv_pool_target_bytes(uint64_t total_vram_bytes, uint64_t used_bytes,
                                        uint64_t safety_bytes, uint64_t pending_weight_bytes,
                                        uint64_t explicit_pool_bytes) {
    const uint64_t fixed = q4_sat_add(q4_sat_add(used_bytes, safety_bytes), pending_weight_bytes);
    const uint64_t avail = total_vram_bytes > fixed ? total_vram_bytes - fixed : 0ULL;
    if (explicit_pool_bytes > 0) return std::min(explicit_pool_bytes, avail);
    return avail;
}

// Minimum viable unified-KV pool reserved before picking the prefill chunk (#535 H2): an explicit
// --kv-pool is honored as-is, otherwise keep up to one slot's static KV bytes (<= 256 MiB).
inline uint64_t q4_unified_kv_pool_floor_bytes(uint64_t one_slot_kv_bytes, uint64_t explicit_pool_bytes) noexcept {
    if (explicit_pool_bytes > 0) return explicit_pool_bytes;
    const uint64_t cap = 256ULL << 20;
    return one_slot_kv_bytes > 0 ? std::min(one_slot_kv_bytes, cap) : cap;
}

// Pick the largest halving of the requested prefill chunk whose loaded weights + deferred MoE
// weights + scratch(M) + reserve + unified-KV floor fit in VRAM.  Returns 0 when even 8 rows cannot fit.
template <typename ScratchFn>
inline int q4_tp_pick_prefill_chunk(int requested_chunk, uint64_t total_vram_bytes, uint64_t reserve_bytes,
                                    uint64_t loaded_bytes, uint64_t deferred_moe_bytes, ScratchFn&& scratch_for,
                                    uint64_t kv_floor_bytes = 0) {
    int chunk = std::clamp(requested_chunk, 8, 8192);
    for (;;) {
        const uint64_t base = q4_sat_add(q4_sat_add(loaded_bytes, deferred_moe_bytes),
                                         q4_sat_add(reserve_bytes, kv_floor_bytes));
        const uint64_t need = q4_sat_add(base, scratch_for(chunk));
        if (need <= total_vram_bytes) return chunk;
        if (chunk <= 8) return 0;
        chunk = std::max(8, chunk / 2);
    }
}

// Accurate Sequence-Parallel MoE eligibility budget: full-MoE resident bytes plus the actual
// non-MoE/MTP weights, KV cache headroom, prefill scratch, and driver reserve must fit.
struct Q4TpSpMoeBudget {
    uint64_t total_vram_bytes = 0;
    uint64_t moe_full_bytes = 0;
    uint64_t non_moe_bytes = 0;
    uint64_t mtp_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t scratch_bytes = 0;
    uint64_t driver_reserve_bytes = 0;

    bool fits() const noexcept {
        if (total_vram_bytes == 0) return false;
        uint64_t rem = total_vram_bytes;
        const uint64_t parts[6] = {moe_full_bytes, non_moe_bytes, mtp_bytes,
                                   kv_bytes, scratch_bytes, driver_reserve_bytes};
        for (uint64_t part : parts) {
            if (part > rem) return false;
            rem -= part;
        }
        return true;
    }
};

inline bool q4_tp_sp_moe_fits(const Q4TpSpMoeBudget& b) noexcept { return b.fits(); }

// Rank-invariant TP-group decisions (#535 B1/B2): every rank is planned against the minimum VRAM
// across the group using rank 0's worst-case footprint (MTP KV/scratch), and all ranks must agree.
inline uint64_t q4_tp_group_min_vram(const std::vector<uint64_t>& rank_vrams) noexcept {
    uint64_t m = std::numeric_limits<uint64_t>::max();
    for (uint64_t v : rank_vrams) m = std::min(m, v);
    return m == std::numeric_limits<uint64_t>::max() ? 0ULL : m;
}

inline uint64_t q4_tp_group_min_vram(std::initializer_list<uint64_t> rank_vrams) noexcept {
    return q4_tp_group_min_vram(std::vector<uint64_t>(rank_vrams));
}

inline bool q4_tp_rank_arena_matches(int r0_max_batch, int r0_max_decode_batch,
                                     int r_max_batch, int r_max_decode_batch) noexcept {
    return r0_max_batch == r_max_batch && r0_max_decode_batch == r_max_decode_batch;
}

inline bool q4_tp_sp_moe_fits_group(const Q4TpSpMoeBudget& b,
                                    const std::vector<uint64_t>& rank_vrams) noexcept {
    Q4TpSpMoeBudget g = b;
    g.total_vram_bytes = q4_tp_group_min_vram(rank_vrams);
    return g.fits();
}

template <typename ScratchFn>
inline int q4_tp_group_pick_max_batch(const std::vector<uint64_t>& rank_vrams,
                                      int requested_chunk, uint64_t reserve_bytes,
                                      uint64_t loaded_bytes, uint64_t deferred_moe_bytes,
                                      ScratchFn&& scratch_for, uint64_t kv_floor_bytes = 0) {
    return q4_tp_pick_prefill_chunk(requested_chunk, q4_tp_group_min_vram(rank_vrams), reserve_bytes,
                                     loaded_bytes, deferred_moe_bytes, scratch_for, kv_floor_bytes);
}

} // namespace xe2
