// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Hy4.1-flash (hy_v4_flash) 2-GPU Tensor Parallelism (--tp 2) sharding plan and P2P AllReduce communicator.
// Header-only and device-free by default; L0 methods are templated on L0Runtime so pure CPU tests compile without L0.

#include "env_num.hpp"
#include "hy41_config.hpp"
#include "sampler_topk.hpp"
#include "spin_wait.hpp"
#include "xe_core/tp_prefill_overlap.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace xe2 {

inline constexpr int kHy41TpSmallMaxRows = 16;
inline constexpr int kHy41TpTopK = 64;
inline constexpr int kHy41TpOverlapMinRows = 128;

// Dedicated BCS copy-event range for Hy4.1 TP prefill overlap, strictly disjoint from:
//   0..11  : bcs_mover_ / bcs_ring_[0..1] / EXL3 demote & ring bank events
//   14     : EXL3 ev_topk
//   16..95 : EXL3 miss waves (mw = 0..39)
inline constexpr uint32_t kHy41TpBcsEvBase = 96u;
inline constexpr uint32_t kHy41TpBcsMaxSlices = 14u;
inline constexpr uint32_t kHy41TpBcsEvEarly = kHy41TpBcsEvBase + kHy41TpBcsMaxSlices;       // 110
inline constexpr uint32_t kHy41TpBcsEvDone = kHy41TpBcsEvBase + kHy41TpBcsMaxSlices + 1u;   // 111
inline constexpr uint32_t kHy41TpBcsMinEvents = kHy41TpBcsEvDone + 1u;                      // 112

#ifndef XE_HY41_BF16_TO_F32_DEFINED
#define XE_HY41_BF16_TO_F32_DEFINED
inline float hy41_bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}
#endif

inline uint16_t hy41_f32_to_bf16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline uint16_t hy41_f32_to_f16(float f) noexcept {
    uint32_t u = 0; std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u, exp = (u >> 23) & 0xFFu, mant = u & 0x7FFFFFu;
    if (exp == 0xFFu) return static_cast<uint16_t>(sign | (mant ? (0x7E00u | (mant >> 13)) : 0x7C00u));
    const int unbiased = static_cast<int>(exp) - 127;
    if (unbiased > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    if (unbiased < -25) return static_cast<uint16_t>(sign);
    if (unbiased < -14) {
        const uint32_t full_m = 0x800000u | mant;
        const int sh = -1 - unbiased;  // [14, 24]
        uint32_t hm = full_m >> sh;
        const uint32_t rem = full_m & ((1u << sh) - 1u), hb = 1u << (sh - 1);
        if (rem > hb || (rem == hb && (hm & 1u))) ++hm;
        return static_cast<uint16_t>(sign | hm);
    }
    uint32_t he = static_cast<uint32_t>(unbiased + 15), hm = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
        if (++hm == 0x400u) { hm = 0u; if (++he >= 31u) return static_cast<uint16_t>(sign | 0x7C00u); }
    }
    return static_cast<uint16_t>(sign | (he << 10) | hm);
}

inline float hy41_f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu, mant = h & 0x3FFu, u = sign;
    if (exp == 0u) {
        if (mant != 0u) {
            exp = 113u;
            while ((mant & 0x400u) == 0u) { mant <<= 1; --exp; }
            u |= (exp << 23) | ((mant & 0x3FFu) << 13);
        }
    } else if (exp == 31u) {
        u |= 0x7F800000u | (mant << 13);
    } else {
        u |= ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f; std::memcpy(&f, &u, sizeof(f)); return f;
}

// Runtime policy for Hy4.1 prefill TP BCS/CCS overlap + INT8 g128 collectives.
// Default ON (INT8 g128 FP16-scale) for tp_size >= 2, M >= 128; clean rollbacks:
//   XE_NO_HY41_TP_OVERLAP=1 -> exact pre-W11C blocking CCS BF16 allreduce_bf16_l0
//   XE_HY41_TP_BF16=1       -> BCS/CCS slice overlap using exact BF16 (ndiff=0)
struct Hy41TpPrefillConfig {
    bool overlap_enabled = true;
    core::TpCollectiveDtype dtype = core::TpCollectiveDtype::Int8;
    int min_overlap_rows = kHy41TpOverlapMinRows;
};

inline Hy41TpPrefillConfig hy41_tp_prefill_config_from_env(const char* no_overlap_env,
                                                           const char* bf16_env) noexcept {
    Hy41TpPrefillConfig cfg{};
    if (no_overlap_env && no_overlap_env[0] == '1' && no_overlap_env[1] == '\0') cfg.overlap_enabled = false;
    if (bf16_env && bf16_env[0] == '1' && bf16_env[1] == '\0') cfg.dtype = core::TpCollectiveDtype::Bf16;
    return cfg;
}

inline Hy41TpPrefillConfig hy41_tp_prefill_config() noexcept {
    static const Hy41TpPrefillConfig cfg =
        hy41_tp_prefill_config_from_env(env_str("XE_NO_HY41_TP_OVERLAP"), env_str("XE_HY41_TP_BF16"));
    return cfg;
}

inline size_t hy41_tp_slice_wire_bytes(int nr, int H, core::TpCollectiveDtype dtype) noexcept {
    if (nr <= 0 || H <= 0) return 0u;
    return (dtype == core::TpCollectiveDtype::Int8)
               ? core::tp_int8_g128_fp16_slice_bytes(nr, H)
               : core::tp_bf16_wire_bytes(static_cast<size_t>(nr) * static_cast<size_t>(H));
}

// Plans contiguous row slices (every slice nr >= 32 so dense GEMMs keep identical XMX reduction order).
inline bool hy41_tp_plan_prefill_slices(int M, int H, core::TpCollectiveDtype dtype, size_t max_slot_bytes,
                                        core::TpSliceRec* recs, int max_recs,
                                        int& out_n_slices, size_t& out_total_bytes) noexcept {
    out_n_slices = 0; out_total_bytes = 0u;
    if (M < kHy41TpOverlapMinRows || H <= 0 || recs == nullptr || max_recs < 2) return false;
    if (dtype == core::TpCollectiveDtype::Int8 && (H % core::kTpInt8Block) != 0) return false;
    const int lim = std::min(max_recs, static_cast<int>(kHy41TpBcsMaxSlices));
    if (lim < 2) return false;
    auto pack_bytes_fn = [H, dtype](int nr) noexcept { return hy41_tp_slice_wire_bytes(nr, H, dtype); };
    bool ok = false;
    if (M >= 1024) {
        ok = core::tp_plan_tapered_slices(M, 2048, pack_bytes_fn, recs, lim, out_n_slices, out_total_bytes, 512);
    } else {
        const int slice_rows = (M >= 512) ? 256 : ((M >= 256) ? 128 : 64);
        ok = core::tp_plan_uniform_slices(M, slice_rows, pack_bytes_fn, recs, lim, out_n_slices, out_total_bytes);
        if (ok && out_n_slices >= 3 && recs[out_n_slices - 1].nr < 32) {
            recs[out_n_slices - 2].nr += recs[out_n_slices - 1].nr;
            --out_n_slices;
        }
    }
    if (!ok || out_n_slices < 2 || out_total_bytes == 0u || out_total_bytes > max_slot_bytes) {
        out_n_slices = 0; out_total_bytes = 0u; return false;
    }
    return true;
}

// Bit-exact CPU references for hy41_tp_ar_{pack,unpack_add}_i8_g128* (kernels/hy41_ops.cl).
inline void hy41_tp_pack_i8_g128_cpu(const uint16_t* src_bf16, uint8_t* dst_packed, int M, int H) noexcept {
    if (M <= 0 || H <= 0 || (H % core::kTpInt8Block) != 0) return;
    const int n_grp = H >> 7;
    const size_t row_stride = core::tp_int8_g128_fp16_row_stride(H);
    for (int m = 0; m < M; ++m) {
        const uint16_t* srow = src_bf16 + static_cast<size_t>(m) * static_cast<size_t>(H);
        uint8_t* row_base = dst_packed + static_cast<size_t>(m) * row_stride;
        auto* qrow = reinterpret_cast<int8_t*>(row_base);
        auto* sc_row = reinterpret_cast<uint16_t*>(row_base + H);
        for (int g = 0; g < n_grp; ++g) {
            const int d0 = g << 7;
            float gmax = 0.0f;
            for (int k = 0; k < 128; ++k) gmax = std::fmax(gmax, std::fabs(hy41_bf16_to_f32(srow[d0 + k])));
            const uint16_t sc_h = hy41_f32_to_f16((gmax > 0.0f) ? std::fmin(gmax * (1.0f / 127.0f), 65504.0f) : 0.0f);
            const float sc_f = hy41_f16_to_f32(sc_h), inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
            sc_row[g] = sc_h;
            for (int k = 0; k < 128; ++k) {
                const int q = std::clamp(static_cast<int>(std::nearbyint(hy41_bf16_to_f32(srow[d0 + k]) * inv_sc)), -127, 127);
                qrow[d0 + k] = static_cast<int8_t>(q);
            }
        }
    }
}

inline void hy41_tp_unpack_add_i8_g128_cpu(uint16_t* buf_bf16, const uint8_t* peer_packed, int M, int H) noexcept {
    if (M <= 0 || H <= 0 || (H % core::kTpInt8Block) != 0) return;
    const int n_grp = H >> 7;
    const size_t row_stride = core::tp_int8_g128_fp16_row_stride(H);
    for (int m = 0; m < M; ++m) {
        uint16_t* arow = buf_bf16 + static_cast<size_t>(m) * static_cast<size_t>(H);
        const uint8_t* row_base = peer_packed + static_cast<size_t>(m) * row_stride;
        const auto* qrow = reinterpret_cast<const int8_t*>(row_base);
        const auto* sc_row = reinterpret_cast<const uint16_t*>(row_base + H);
        for (int g = 0; g < n_grp; ++g) {
            const int d0 = g << 7;
            const float sc = hy41_f16_to_f32(sc_row[g]);
            for (int k = 0; k < 128; ++k) {
                arow[d0 + k] = hy41_f32_to_bf16(std::fma(static_cast<float>(qrow[d0 + k]), sc, hy41_bf16_to_f32(arow[d0 + k])));
            }
        }
    }
}

// Per-layer TP=2 shard geometry for Hy4.1-flash (Gated Absorbed MLA + Dense/LatentMoE).
struct Hy41LayerTpSpec {
    int layer_idx = 0;
    bool is_swa = false;
    bool is_moe = false;
    // Attention head split (DSA: 32->16/GPU, SWA: 64->32/GPU)
    int total_heads = 0, local_heads = 0, head_offset = 0;
    // Row-sharded q_b_proj, kv_b_proj, linear_gate; col-sharded o_proj -> 1 P2P AllReduce [M, 3072] BF16
    int qb_row_off = 0, qb_rows = 0;
    int kvb_row_off = 0, kvb_rows = 0;
    int gate_row_off = 0, gate_rows = 0;
    int o_col_off = 0, o_cols = 0;
    // Layer 0 Dense MLP: gate/up row-sharded [6912, H], down col-sharded [H, 6912] -> 1 AR [M, 3072] BF16
    int dense_inter_off = 0, dense_inter_local = 0;
    // Layers 1..41 LatentMoE: EP=2 inside TP=2 (256 experts/GPU, e % tp_size == tp_rank, 0 duplication)
    // + shared expert row/col-sharded [768] -> 1 P2P AllReduce [M, 3072] BF16 after combine
    int total_experts = 0, local_experts = 0;
    int shared_inter_off = 0, shared_inter_local = 0;
};

struct Hy41TpPlan {
    int tp_rank = 0, tp_size = 1, hidden_size = 0;
    int total_vocab = 0, vocab_offset = 0, local_vocab = 0;
    std::vector<Hy41LayerTpSpec> layers;

    bool owns_expert(int expert_id) const noexcept { return expert_id >= 0 && (expert_id % tp_size) == tp_rank; }
    int local_expert_id(int expert_id) const noexcept { return expert_id / tp_size; }
    int global_expert_id(int local_id) const noexcept { return local_id * tp_size + tp_rank; }

    static Hy41TpPlan build(const Hy41Config& cfg, int rank, int size) {
        if (size != 1 && size != 2)
            throw std::runtime_error("hy_v4_flash: fail-closed --tp must be 1 or 2 (got " + std::to_string(size) + ")");
        if (rank < 0 || rank >= size)
            throw std::runtime_error("hy_v4_flash: fail-closed tp_rank out of range");
        auto check_div = [&](int val, int d, const char* name) {
            if (val <= 0 || (val % d) != 0)
                throw std::runtime_error(std::string("hy_v4_flash: fail-closed ") + name + " (" + std::to_string(val) +
                                         ") not divisible by " + std::to_string(d));
        };
        check_div(cfg.hidden_size, 8, "hidden_size");
        check_div(cfg.num_attention_heads, size, "num_attention_heads");
        check_div(cfg.swa_num_attention_heads, size, "swa_num_attention_heads");
        check_div(cfg.intermediate_size, size, "intermediate_size");
        check_div(cfg.vocab_size, size, "vocab_size");
        if (cfg.num_moe_layers() > 0) {
            check_div(cfg.n_routed_experts, size, "n_routed_experts");
            check_div(cfg.moe_intermediate_size, size, "moe_intermediate_size");
        }
        const int qk_dim = cfg.qk_head_dim(), kvb_per_head = cfg.qk_nope_head_dim + cfg.v_head_dim;
        if (cfg.quant_mode == Hy41QuantMode::CompressedTensorsInt4Fp8 && size > 1) {
            check_div((cfg.num_attention_heads / size) * qk_dim, cfg.fp8_block_size, "dsa q_b shard");
            check_div((cfg.swa_num_attention_heads / size) * qk_dim, cfg.fp8_block_size, "swa q_b shard");
            check_div((cfg.num_attention_heads / size) * cfg.v_head_dim, cfg.fp8_block_size, "dsa o_proj shard");
            check_div((cfg.swa_num_attention_heads / size) * cfg.v_head_dim, cfg.fp8_block_size, "swa o_proj shard");
        }

        Hy41TpPlan p{rank, size, cfg.hidden_size, cfg.vocab_size, rank * (cfg.vocab_size / size), cfg.vocab_size / size, {}};
        p.layers.reserve((size_t)cfg.num_hidden_layers);
        for (int L = 0; L < cfg.num_hidden_layers; ++L) {
            Hy41LayerTpSpec s;
            s.layer_idx = L;
            s.is_swa = cfg.is_swa_layer[(size_t)L];
            s.is_moe = cfg.is_moe_layer[(size_t)L];
            s.total_heads = cfg.attention_heads(L);
            s.local_heads = s.total_heads / size;
            s.head_offset = rank * s.local_heads;
            s.qb_row_off = s.head_offset * qk_dim;           s.qb_rows = s.local_heads * qk_dim;
            s.kvb_row_off = s.head_offset * kvb_per_head;    s.kvb_rows = s.local_heads * kvb_per_head;
            s.gate_row_off = s.head_offset * cfg.v_head_dim; s.gate_rows = s.local_heads * cfg.v_head_dim;
            s.o_col_off = s.head_offset * cfg.v_head_dim;    s.o_cols = s.local_heads * cfg.v_head_dim;
            if (!s.is_moe) {
                s.dense_inter_local = cfg.intermediate_size / size;
                s.dense_inter_off = rank * s.dense_inter_local;
            } else {
                s.total_experts = cfg.n_routed_experts;
                s.local_experts = cfg.n_routed_experts / size;
                s.shared_inter_local = cfg.moe_intermediate_size / size;
                s.shared_inter_off = rank * s.shared_inter_local;
            }
            p.layers.push_back(s);
        }
        return p;
    }
};

// Shared N-rank (2..8) coordinator for Hy4.1-flash TP P2P AllReduce, BCS/CCS prefill overlap,
// INT8 g128 collectives, pinned-host fallback, and tiny 512 B lm_head gather.
class Hy41TpComm {
public:
    struct RankState {
        void* recv_dev[2] = {nullptr, nullptr};
        void* peer_recv[2] = {nullptr, nullptr};
        void* flags_dev = nullptr, *sync_dev = nullptr, *peer_bufs_dev = nullptr, *peer_flags_dev = nullptr;
        void* host_buf[2] = {nullptr, nullptr};
        void* peer_host[2] = {nullptr, nullptr};
        size_t slot_bytes = 0;
        int max_rows = 0;
        uint64_t seq = 0;

        // N=2..8 BCS/CCS overlap & INT8 g128 collective staging (reusing xe2::core::TpInt8P2pLayoutN).
        int tp_size = 2;
        int hidden_size = 0;
        bool bcs_ready = false;
        core::TpInt8P2pLayoutN int8_layout{};
        size_t int8_slab_bytes = 0;
        void* int8_slab_dev = nullptr;
        void* int8_host_slab = nullptr;
        void* int8_send_dev[2] = {nullptr, nullptr};
        void* int8_recv_dev[2][core::kMaxTpPipeRanks]{};
        void* int8_peer_recv[2][core::kMaxTpPipeRanks]{};
        void* int8_host_send[2] = {nullptr, nullptr};
        void* int8_peer_host[2][core::kMaxTpPipeRanks]{};
        void* bf16_recv_dev[2][core::kMaxTpPipeRanks]{};
        void* bf16_peer_recv[2][core::kMaxTpPipeRanks]{};
        void* bf16_peer_host[2][core::kMaxTpPipeRanks]{};
        // Prefill INT8 collective kernels (populated in Hy41Engine::load_kernels; preserved by init_rank_l0).
        void* k_pack_i8_g128_ = nullptr;
        void* k_unpack_add_i8_g128_ = nullptr;
    };

    explicit Hy41TpComm(bool p2p_enabled = false, uint32_t spin_us = 50u, uint32_t yield_us = 200u, int tp_size = 2)
        : p2p_(p2p_enabled), spin_us_(spin_us), yield_us_(yield_us), tp_size_(tp_size) {
        if (tp_size_ < 2 || tp_size_ > core::kMaxTpPipeRanks) {
            throw std::runtime_error("hy_v4_flash: fail-closed Hy41TpComm tp_size must be in [2, 8] (got " +
                                     std::to_string(tp_size_) + ")");
        }
    }

    bool p2p_enabled() const noexcept { return p2p_; }
    int tp_size() const noexcept { return tp_size_; }
    uint64_t barrier_calls() const noexcept { return barrier_calls_.load(std::memory_order_relaxed); }

    void publish_rank(int rank, void* recv_slab, void* flags_dev, void* host_slab,
                      size_t slot_bytes, int max_rows, int hidden_size,
                      void* int8_slab = nullptr, void* int8_host_slab = nullptr,
                      size_t int8_slab_bytes = 0, const core::TpInt8P2pLayoutN* int8_layout = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        if (rank < 0 || rank >= tp_size_) throw std::runtime_error("hy_v4_flash: bad TP rank");
        if (slot_bytes_ == 0) {
            slot_bytes_ = slot_bytes; max_rows_ = max_rows; hidden_size_ = hidden_size;
            int8_slab_bytes_ = int8_slab_bytes;
            if (int8_layout != nullptr) int8_layout_ = *int8_layout;
        } else if (slot_bytes_ != slot_bytes || max_rows_ != max_rows || hidden_size_ != hidden_size ||
                   int8_slab_bytes_ != int8_slab_bytes) {
            throw std::runtime_error("hy_v4_flash: TP rank buffer geometry mismatch");
        }
        rank_recv_[rank] = recv_slab;
        rank_flags_[rank] = flags_dev;
        rank_host_[rank] = host_slab;
        rank_int8_slab_[rank] = int8_slab;
        rank_int8_host_[rank] = int8_host_slab;
    }

    // 3-phase adaptive Dekker barrier (pause-spin -> yield -> seq_cst cv.wait; zero sleep) across N=2..8 ranks.
    void host_barrier() {
        if (abort_.load(std::memory_order_acquire)) throw std::runtime_error("hy_v4_flash: TP peer aborted");
        const int gen = gen_.load(std::memory_order_acquire);
        if (arrived_.fetch_add(1, std::memory_order_acq_rel) + 1 >= tp_size_) {
            arrived_.store(0, std::memory_order_relaxed);
            gen_.store(gen + 1, std::memory_order_seq_cst);
            if (waiters_.load(std::memory_order_seq_cst) > 0) {
                std::lock_guard<std::mutex> lk(mu_);
                cv_.notify_all();
            }
            barrier_calls_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (gen_.load(std::memory_order_acquire) == gen && !abort_.load(std::memory_order_acquire)) {
            (void)spin_then_block_batched<std::chrono::steady_clock, 32, bool>(
                false, std::chrono::microseconds(spin_us_), std::chrono::microseconds(yield_us_),
                [&] { return gen_.load(std::memory_order_acquire) != gen || abort_.load(std::memory_order_acquire); },
                [&] {
                    std::unique_lock<std::mutex> lk(mu_);
                    waiters_.fetch_add(1, std::memory_order_seq_cst);
                    cv_.wait(lk, [&] {
                        return gen_.load(std::memory_order_seq_cst) != gen || abort_.load(std::memory_order_seq_cst);
                    });
                    waiters_.fetch_sub(1, std::memory_order_relaxed);
                    return true;
                });
        }
        if (abort_.load(std::memory_order_acquire)) throw std::runtime_error("hy_v4_flash: TP peer aborted");
    }

    void notify_failure() noexcept {
        abort_.store(true, std::memory_order_seq_cst);
        std::lock_guard<std::mutex> lk(mu_);
        cv_.notify_all();
    }

    // Pure CPU ordered BF16 AllReduce across N=2..8 ranks (deterministic rank 0..N-1 accumulation).
    void allreduce_bf16_cpu(int rank, uint16_t* local_buf, int M, int H) {
        const size_t n = (size_t)M * (size_t)H;
        cpu_staging_[(size_t)rank].assign(local_buf, local_buf + n);
        host_barrier();
        for (size_t i = 0; i < n; ++i) {
            float acc = hy41_bf16_to_f32(cpu_staging_[0][i]);
            for (int r = 1; r < tp_size_; ++r) {
                acc += hy41_bf16_to_f32(cpu_staging_[(size_t)r][i]);
            }
            local_buf[i] = hy41_f32_to_bf16(acc);
        }
        host_barrier();
    }

    // Tiny 8 B argmax gather across vocab-sharded lm_head ranks (deterministic smaller-id tie-break).
    int32_t gather_argmax(int rank, float local_val, int32_t local_global_id) {
        argmax_val_[(size_t)rank] = local_val;
        argmax_id_[(size_t)rank] = local_global_id;
        host_barrier();
        float best_v = argmax_val_[0];
        int32_t best_id = argmax_id_[0];
        for (int r = 1; r < tp_size_; ++r) {
            const float v = argmax_val_[(size_t)r];
            const int32_t id = argmax_id_[(size_t)r];
            if (v > best_v || (v == best_v && id < best_id)) {
                best_v = v;
                best_id = id;
            }
        }
        host_barrier();
        return best_id;
    }

    // Tiny <= 512 B top-64 gather & deterministic merge across vocab-sharded lm_head ranks.
    int gather_topk64(int rank, const float* local_vals, const int32_t* local_ids, int k,
                      float* out_vals, int32_t* out_ids) {
        const int kk = std::clamp(k, 1, kHy41TpTopK);
        topk_k_[(size_t)rank] = kk;
        std::memcpy(topk_vals_[(size_t)rank].data(), local_vals, (size_t)kk * sizeof(float));
        std::memcpy(topk_ids_[(size_t)rank].data(), local_ids, (size_t)kk * sizeof(int32_t));
        host_barrier();
        struct Cand { float v; int32_t id; };
        std::array<Cand, core::kMaxTpPipeRanks * kHy41TpTopK> merged{};
        int total = 0;
        for (int r = 0; r < tp_size_; ++r) {
            for (int i = 0; i < topk_k_[(size_t)r]; ++i) {
                merged[(size_t)total++] = {topk_vals_[(size_t)r][(size_t)i], topk_ids_[(size_t)r][(size_t)i]};
            }
        }
        std::sort(merged.begin(), merged.begin() + total, [](const Cand& a, const Cand& b) {
            return (a.v != b.v) ? (a.v > b.v) : (a.id < b.id);
        });
        const int out_n = std::min(kk, total);
        for (int i = 0; i < out_n; ++i) { out_vals[i] = merged[(size_t)i].v; out_ids[i] = merged[(size_t)i].id; }
        host_barrier();
        return out_n;
    }

    // Exchange per-rank GpuTop64Mass + local_vocab for exact TP=2 certified top-p/top-k sampling.
    void gather_top64_mass(int rank, const GpuTop64Mass& local_gm, int local_vocab,
                           GpuTop64Mass& out_s0, int& out_v0, GpuTop64Mass& out_s1, int& out_v1) {
        top64_mass_[(size_t)rank] = local_gm;
        top64_vocab_[(size_t)rank] = local_vocab;
        host_barrier();
        out_s0 = top64_mass_[0];
        out_v0 = top64_vocab_[0];
        out_s1 = top64_mass_[1];
        out_v1 = top64_vocab_[1];
        host_barrier();
    }

    // Exchange full local vocab logits across ranks for exact fallback Sampler::sample_one.
    void gather_full_logits(int rank, const float* local_logits, int local_vocab, std::vector<float>& out_full) {
        logits_staging_[(size_t)rank].assign(local_logits, local_logits + local_vocab);
        host_barrier();
        size_t total = 0;
        for (int r = 0; r < tp_size_; ++r) total += logits_staging_[(size_t)r].size();
        out_full.resize(total);
        size_t off = 0;
        for (int r = 0; r < tp_size_; ++r) {
            const size_t nr = logits_staging_[(size_t)r].size();
            if (nr > 0) {
                std::memcpy(out_full.data() + off, logits_staging_[(size_t)r].data(), nr * sizeof(float));
                off += nr;
            }
        }
        host_barrier();
    }

    // Level-Zero rank buffer + BCS copy-engine + N-rank INT8 staging init.
    // Preserves pre-populated kernel handles (k_pack_i8_g128_, k_unpack_add_i8_g128_).
    template <class L0>
    void init_rank_l0(L0& rt, int rank, int max_rows, int H, RankState& st) {
        if (rank < 0 || rank >= tp_size_) throw std::runtime_error("hy_v4_flash: bad TP rank");
        const int n_peers = tp_size_ - 1;
        st.tp_size = tp_size_;
        st.hidden_size = H;
        st.max_rows = std::max(kHy41TpSmallMaxRows, max_rows);
        st.slot_bytes = (size_t)st.max_rows * (size_t)H * sizeof(uint16_t);
        const size_t bf16_slab_bytes = 2u * static_cast<size_t>(n_peers) * st.slot_bytes;
        void* recv_slab = rt.alloc_device_peer(bf16_slab_bytes, 4096);
        for (int s = 0; s < 2; ++s) {
            for (int d = 0; d < n_peers; ++d) {
                const size_t off = (static_cast<size_t>(s) * static_cast<size_t>(n_peers) + static_cast<size_t>(d)) *
                                   st.slot_bytes;
                st.bf16_recv_dev[s][d] = static_cast<uint8_t*>(recv_slab) + off;
            }
            st.recv_dev[s] = st.bf16_recv_dev[s][0];
        }

        // Size N-rank INT8 P2P/staged layout via xe2::core::tp_int8_p2p_layout_n.
        const size_t i8_bytes = std::max(core::tp_int8_g128_fp16_slice_bytes(st.max_rows, H),
                                         core::tp_int8_row_f32_slice_bytes(st.max_rows, H));
        const size_t i8_stride = std::max<size_t>(128u, i8_bytes);
        st.int8_layout = core::tp_int8_p2p_layout_n(i8_stride, tp_size_);
        // For N=2, TpInt8P2pLayoutN already provides recv_off[0..1] (2 epoch banks) + send_off;
        // for N=3..8, allocate 2 epoch banks of total_bytes so peer receives never alias across epochs.
        const size_t i8_banks = (tp_size_ == 2) ? 1u : 2u;
        st.int8_slab_bytes = i8_banks * st.int8_layout.total_bytes;
        if (p2p_) {
            st.int8_slab_dev = rt.alloc_device_peer(st.int8_slab_bytes, 4096);
        } else if constexpr (requires(L0& r, size_t b, size_t a) { r.alloc_device(b, a); }) {
            st.int8_slab_dev = rt.alloc_device(st.int8_slab_bytes, 4096);
        } else {
            st.int8_slab_dev = rt.alloc_device_peer(st.int8_slab_bytes, 4096);
        }
        auto* i8_u8 = static_cast<uint8_t*>(st.int8_slab_dev);
        for (int s = 0; s < 2; ++s) {
            if (tp_size_ == 2) {
                st.int8_send_dev[s] = i8_u8 + st.int8_layout.send_off;
                st.int8_recv_dev[s][0] = i8_u8 + st.int8_layout.recv_off[s];
            } else {
                const size_t bank_off = static_cast<size_t>(s) * st.int8_layout.total_bytes;
                st.int8_send_dev[s] = i8_u8 + bank_off + st.int8_layout.send_off;
                for (int d = 0; d < n_peers; ++d) {
                    st.int8_recv_dev[s][d] = i8_u8 + bank_off + st.int8_layout.recv_off[d];
                }
            }
        }

        st.bcs_ready = false;
        void* host_slab = nullptr;
        st.int8_host_slab = nullptr;
        if (p2p_) {
            st.flags_dev = rt.alloc_device_peer(64, 64);
            st.sync_dev = rt.alloc_device_peer(256, 64);
            st.peer_bufs_dev = rt.alloc_device_peer(static_cast<size_t>(tp_size_) * sizeof(uint64_t), 64);
            st.peer_flags_dev = rt.alloc_device_peer(static_cast<size_t>(tp_size_) * sizeof(uint64_t), 64);
            rt.memset_zero(st.flags_dev, 64);
            rt.memset_zero(st.sync_dev, 256);
            if constexpr (requires(L0& r, uint32_t n) { r.init_copy_engine(n); }) {
                st.bcs_ready = rt.init_copy_engine(kHy41TpBcsMinEvents);
                if constexpr (requires(L0& r, uint32_t n) { r.init_copy_gpu_events(n); }) {
                    if (st.bcs_ready) (void)rt.init_copy_gpu_events(kHy41TpBcsMinEvents);  // device-only hand-off bank
                }
            } else if constexpr (core::XeTpBcsRuntimeLike<L0>) {
                st.bcs_ready = rt.has_copy_engine();
            }
        } else {
            host_slab = rt.alloc_host(2u * st.slot_bytes);
            st.host_buf[0] = host_slab;
            st.host_buf[1] = static_cast<uint8_t*>(host_slab) + st.slot_bytes;
            st.int8_host_slab = rt.alloc_host(2u * st.int8_layout.slot_bytes);
            st.int8_host_send[0] = st.int8_host_slab;
            st.int8_host_send[1] = static_cast<uint8_t*>(st.int8_host_slab) + st.int8_layout.slot_bytes;
        }
        publish_rank(rank, recv_slab, st.flags_dev, host_slab, st.slot_bytes, st.max_rows, H,
                     st.int8_slab_dev, st.int8_host_slab, st.int8_slab_bytes, &st.int8_layout);
    }

    template <class L0>
    void link_rank_l0(L0& rt, int rank, RankState& st) {
        if (rank < 0 || rank >= tp_size_) throw std::runtime_error("hy_v4_flash: bad TP rank");
        const int n_peers = tp_size_ - 1;
        if (p2p_) {
            for (int d = 0; d < n_peers; ++d) {
                const int peer = core::tp_pipe_peer_at(rank, tp_size_, d);
                const int peer_d = core::tp_pipe_peer_idx(peer, rank, tp_size_);
                auto* pr_bf16 = static_cast<uint8_t*>(rank_recv_[peer]);
                auto* pr_i8 = static_cast<uint8_t*>(rank_int8_slab_[peer]);
                for (int s = 0; s < 2; ++s) {
                    const size_t bf16_off =
                        (static_cast<size_t>(s) * static_cast<size_t>(n_peers) + static_cast<size_t>(peer_d)) *
                        st.slot_bytes;
                    st.bf16_peer_recv[s][d] = pr_bf16 + bf16_off;
                    if (pr_i8 != nullptr) {
                        st.int8_peer_recv[s][d] = (tp_size_ == 2)
                            ? (pr_i8 + st.int8_layout.recv_off[s])
                            : (pr_i8 + static_cast<size_t>(s) * st.int8_layout.total_bytes +
                               st.int8_layout.recv_off[peer_d]);
                    }
                }
            }
            st.peer_recv[0] = st.bf16_peer_recv[0][0];
            st.peer_recv[1] = st.bf16_peer_recv[1][0];

            uint64_t bufs[core::kMaxTpPipeRanks]{};
            uint64_t flags[core::kMaxTpPipeRanks]{};
            for (int r = 0; r < tp_size_; ++r) {
                bufs[r] = reinterpret_cast<uint64_t>(rank_recv_[r]);
                flags[r] = reinterpret_cast<uint64_t>(rank_flags_[r]);
            }
            const size_t tbl_bytes = static_cast<size_t>(tp_size_) * sizeof(uint64_t);
            {
                typename L0::DmaUnwindGuard guard(rt);
                rt.h2d(st.peer_bufs_dev, bufs, tbl_bytes);
                rt.h2d(st.peer_flags_dev, flags, tbl_bytes);
                rt.sync();
            }
#if defined(_ZE_API_H)
            const size_t bf16_slab_bytes = 2u * static_cast<size_t>(n_peers) * st.slot_bytes;
            for (int r = 0; r < tp_size_; ++r) {
                if (zeContextMakeMemoryResident(rt.context_, rt.device_, rank_recv_[r], bf16_slab_bytes) != ZE_RESULT_SUCCESS) {
                    throw std::runtime_error("hy_v4_flash: zeContextMakeMemoryResident(hy41_tp_recv) failed");
                }
                if (zeContextMakeMemoryResident(rt.context_, rt.device_, rank_flags_[r], 64) != ZE_RESULT_SUCCESS) {
                    throw std::runtime_error("hy_v4_flash: zeContextMakeMemoryResident(hy41_tp_flags) failed");
                }
                if (rank_int8_slab_[r] != nullptr && st.int8_slab_bytes > 0u) {
                    if (zeContextMakeMemoryResident(rt.context_, rt.device_, rank_int8_slab_[r], st.int8_slab_bytes) !=
                        ZE_RESULT_SUCCESS) {
                        throw std::runtime_error("hy_v4_flash: zeContextMakeMemoryResident(hy41_tp_int8) failed");
                    }
                }
            }
#endif
        } else {
            for (int d = 0; d < n_peers; ++d) {
                const int peer = core::tp_pipe_peer_at(rank, tp_size_, d);
                auto* ph_bf16 = static_cast<uint8_t*>(rank_host_[peer]);
                auto* ph_i8 = static_cast<uint8_t*>(rank_int8_host_[peer]);
                for (int s = 0; s < 2; ++s) {
                    st.bf16_peer_host[s][d] = ph_bf16 + static_cast<size_t>(s) * st.slot_bytes;
                    if (ph_i8 != nullptr) {
                        st.int8_peer_host[s][d] = ph_i8 + static_cast<size_t>(s) * st.int8_layout.slot_bytes;
                    }
                }
            }
            st.peer_host[0] = st.bf16_peer_host[0][0];
            st.peer_host[1] = st.bf16_peer_host[1][0];
        }
    }

    template <class L0>
    static void free_rank_l0(L0& rt, RankState& st) {
        if (st.recv_dev[0]) { rt.free_device(st.recv_dev[0]); st.recv_dev[0] = nullptr; }
        st.recv_dev[1] = nullptr;
        if (st.int8_slab_dev) { rt.free_device(st.int8_slab_dev); st.int8_slab_dev = nullptr; }
        if (st.flags_dev) { rt.free_device(st.flags_dev); st.flags_dev = nullptr; }
        if (st.sync_dev) { rt.free_device(st.sync_dev); st.sync_dev = nullptr; }
        if (st.peer_bufs_dev) { rt.free_device(st.peer_bufs_dev); st.peer_bufs_dev = nullptr; }
        if (st.peer_flags_dev) { rt.free_device(st.peer_flags_dev); st.peer_flags_dev = nullptr; }
        if (st.host_buf[0]) { rt.free_host(st.host_buf[0]); st.host_buf[0] = nullptr; }
        st.host_buf[1] = nullptr;
        if (st.int8_host_slab) { rt.free_host(st.int8_host_slab); st.int8_host_slab = nullptr; }
        st.int8_host_send[0] = st.int8_host_send[1] = nullptr;
        st.int8_send_dev[0] = st.int8_send_dev[1] = nullptr;
        st.bcs_ready = false;
    }

    // In-place [M, H] BF16 AllReduce: zero-host-sync P2P for M<=16, P2P d2d+barrier for M>16, pinned-host fallback if !p2p.
    // Preserved as the exact pre-W11C baseline (also used for XE_NO_HY41_TP_OVERLAP=1 rollback).
    template <class L0, class KHandle>
    void allreduce_bf16_l0(L0& rt, int rank, RankState& st, void* local_dev, int M, int H,
                           KHandle k_ar_p2p_bf16, KHandle k_barrier_peer, KHandle k_add_bf16) {
        if (p2p_ && tp_size_ == 2 && M <= kHy41TpSmallMaxRows && (H % 8) == 0 && k_ar_p2p_bf16 != nullptr) {
            ++st.seq;
            rt.launch(k_ar_p2p_bf16, (uint32_t)M, 1u, 1u, 256u, 1u, 1u, local_dev, st.peer_bufs_dev,
                      st.peer_flags_dev, st.sync_dev, rank, M, H, static_cast<int>(st.slot_bytes / sizeof(uint16_t)));
            return;
        }
        const int n_peers = tp_size_ - 1;
        for (int r0 = 0; r0 < M; r0 += st.max_rows) {
            const int nr = std::min(st.max_rows, M - r0), elems = nr * H;
            const size_t bytes = (size_t)elems * sizeof(uint16_t);
            void* src = static_cast<uint8_t*>(local_dev) + (size_t)r0 * (size_t)H * sizeof(uint16_t);
            const int slot = static_cast<int>((++st.seq) & 1ULL);
            if (p2p_) {
                for (int d = 0; d < n_peers; ++d) rt.d2d(st.bf16_peer_recv[slot][d], src, bytes);
                peer_barrier_l0(rt, rank, st, k_barrier_peer);
                rt.barrier(); // invalidate L1/L2 after peer P2P write
                reduce_peers_l0(rt, st, slot, false, src, 0u, nr, H, k_add_bf16, KHandle{});
            } else {
                staged_bf16_chunk_l0(rt, st, slot, src, bytes, elems, k_add_bf16);
            }
        }
    }

    // Overlapped BCS/CCS prefill compute + AllReduce via xe2::core::TpBcsSliceOverlap (N=2..8).
    template <class L0, class KHandle, class SliceComputeFn, class TailCcsFn>
    bool allreduce_prefill_overlap_l0(
        L0& rt, int rank, RankState& st, void* local_dev, int M, int H, const Hy41TpPrefillConfig& cfg,
        KHandle k_barrier_peer, KHandle k_add_bf16, KHandle k_pack_i8_g128, KHandle k_unpack_add_i8_g128,
        SliceComputeFn&& slice_compute_fn, TailCcsFn&& tail_ccs_fn) {
        if constexpr (!core::XeTpBcsRuntimeLike<L0>) {
            (void)rt; (void)rank; (void)st; (void)local_dev; (void)M; (void)H; (void)cfg;
            (void)k_barrier_peer; (void)k_add_bf16; (void)k_pack_i8_g128; (void)k_unpack_add_i8_g128;
            (void)slice_compute_fn; (void)tail_ccs_fn;
            return false;
        } else {
            if (!cfg.overlap_enabled || !p2p_ || !st.bcs_ready || !rt.has_copy_engine()) return false;
            if (M < cfg.min_overlap_rows || M > st.max_rows || (tp_size_ == 2 && k_barrier_peer == nullptr)) return false;

            const bool use_i8 = can_use_int8_g128(cfg, st, M, H, k_pack_i8_g128, k_unpack_add_i8_g128);
            const core::TpCollectiveDtype eff_dtype = use_i8 ? core::TpCollectiveDtype::Int8 : core::TpCollectiveDtype::Bf16;
            const size_t max_slot_bytes = use_i8 ? st.int8_layout.slot_bytes : st.slot_bytes;

            core::TpSliceRec recs[kHy41TpBcsMaxSlices]{};
            int n_slices = 0;
            size_t total_packed = 0u;
            if (!hy41_tp_plan_prefill_slices(M, H, eff_dtype, max_slot_bytes, recs,
                                             static_cast<int>(kHy41TpBcsMaxSlices), n_slices, total_packed)) {
                return false;
            }

            const int slot = static_cast<int>((++st.seq) & 1ULL);
            const void* local_pack_base = use_i8 ? st.int8_send_dev[slot] : local_dev;
            void* const* peer_recv_bases = use_i8 ? st.int8_peer_recv[slot] : st.bf16_peer_recv[slot];
            auto pack_bytes_fn = [H, eff_dtype](int nr) noexcept { return hy41_tp_slice_wire_bytes(nr, H, eff_dtype); };

            core::TpBcsSliceOverlap<L0> ov(rt, tp_size_, kHy41TpBcsEvEarly, kHy41TpBcsEvDone, kHy41TpBcsEvBase);
            ov.run(
                M, recs, n_slices, local_pack_base, peer_recv_bases, pack_bytes_fn,
                [&](int /*si*/, const core::TpSliceRec& rec) {
                    slice_compute_fn(rec.r0, rec.nr);
                    if (use_i8) {
                        const void* src_s = static_cast<const uint8_t*>(local_dev) + (size_t)rec.r0 * (size_t)H * sizeof(uint16_t);
                        void* dst_s = static_cast<uint8_t*>(st.int8_send_dev[slot]) + rec.byte_off;
                        rt.launch(k_pack_i8_g128, (uint32_t)rec.nr, 1u, 1u, 256u, 1u, 1u, src_s, dst_s, rec.nr, H);
                    }
                },
                tail_ccs_fn,
                [&]() { peer_barrier_l0(rt, rank, st, k_barrier_peer); },
                [&](int r0, int nr) {
                    void* dst_rows = static_cast<uint8_t*>(local_dev) + (size_t)r0 * (size_t)H * sizeof(uint16_t);
                    const size_t recv_off = hy41_tp_slice_wire_bytes(r0, H, eff_dtype);
                    reduce_peers_l0(rt, st, slot, use_i8, dst_rows, recv_off, nr, H, k_add_bf16, k_unpack_add_i8_g128);
                },
                [&](int /*si*/, const core::TpSliceRec& rec) {
                    void* dst_rows = static_cast<uint8_t*>(local_dev) + (size_t)rec.r0 * (size_t)H * sizeof(uint16_t);
                    reduce_peers_l0(rt, st, slot, use_i8, dst_rows, rec.byte_off, rec.nr, H, k_add_bf16, k_unpack_add_i8_g128);
                },
                /*cache_invalidate=*/true);
            return true;
        }
    }

    // Non-sliced prefill/fallback AllReduce (17..127 rows BCS handoff, !p2p_ staged INT8, and exact rollback).
    template <class L0, class KHandle>
    void allreduce_prefill_l0(L0& rt, int rank, RankState& st, void* local_dev, int M, int H,
                              const Hy41TpPrefillConfig& cfg,
                              KHandle k_ar_p2p_bf16, KHandle k_barrier_peer, KHandle k_add_bf16,
                              KHandle k_pack_i8_g128, KHandle k_unpack_add_i8_g128) {
        if (!cfg.overlap_enabled || M <= kHy41TpSmallMaxRows) {
            allreduce_bf16_l0(rt, rank, st, local_dev, M, H, k_ar_p2p_bf16, k_barrier_peer, k_add_bf16);
            return;
        }
        const bool use_i8 = can_use_int8_g128(cfg, st, M, H, k_pack_i8_g128, k_unpack_add_i8_g128);
        const int n_peers = tp_size_ - 1;
        for (int r0 = 0; r0 < M; r0 += st.max_rows) {
            const int nr = std::min(st.max_rows, M - r0), elems = nr * H;
            void* src = static_cast<uint8_t*>(local_dev) + (size_t)r0 * (size_t)H * sizeof(uint16_t);
            const int slot = static_cast<int>((++st.seq) & 1ULL);
            const bool chunk_i8 = use_i8 && core::tp_use_int8(true, nr) &&
                                  (core::tp_int8_g128_fp16_slice_bytes(nr, H) <= st.int8_layout.slot_bytes);
            if (p2p_) {
                if constexpr (core::XeTpBcsRuntimeLike<L0>) {
                    if (st.bcs_ready && rt.has_copy_engine()) {
                        const void* dma_src = chunk_i8 ? st.int8_send_dev[slot] : src;
                        const size_t dma_bytes = chunk_i8 ? core::tp_int8_g128_fp16_slice_bytes(nr, H)
                                                          : core::tp_bf16_wire_bytes((size_t)elems);
                        void* const* peer_dsts = chunk_i8 ? st.int8_peer_recv[slot] : st.bf16_peer_recv[slot];
                        if (chunk_i8) {
                            rt.launch(k_pack_i8_g128, (uint32_t)nr, 1u, 1u, 256u, 1u, 1u,
                                      src, st.int8_send_dev[slot], nr, H);
                        }
                        const auto ev_base = core::tp_bcs_handoff_event(rt, kHy41TpBcsEvBase);
                        const auto ev_done = core::tp_bcs_handoff_event(rt, kHy41TpBcsEvDone);
                        core::tp_bcs_handoff_copy_n(rt, ev_base, peer_dsts, n_peers,
                                                    dma_src, dma_bytes, ev_done);
                        core::tp_ccs_finish_bcs_and_barrier(
                            rt, ev_done,
                            [&]() { peer_barrier_l0(rt, rank, st, k_barrier_peer); }, /*cache_invalidate=*/true);
                        reduce_peers_l0(rt, st, slot, chunk_i8, src, 0u, nr, H, k_add_bf16, k_unpack_add_i8_g128);
                        continue;
                    }
                }
                const size_t bytes = (size_t)elems * sizeof(uint16_t);
                for (int d = 0; d < n_peers; ++d) rt.d2d(st.bf16_peer_recv[slot][d], src, bytes);
                peer_barrier_l0(rt, rank, st, k_barrier_peer);
                rt.barrier();
                reduce_peers_l0(rt, st, slot, false, src, 0u, nr, H, k_add_bf16, k_unpack_add_i8_g128);
            } else if (chunk_i8 && st.int8_host_slab != nullptr) {
                const size_t bytes = core::tp_int8_g128_fp16_slice_bytes(nr, H);
                rt.launch(k_pack_i8_g128, (uint32_t)nr, 1u, 1u, 256u, 1u, 1u, src, st.int8_send_dev[slot], nr, H);
                rt.d2h(st.int8_host_send[slot], st.int8_send_dev[slot], bytes);
                rt.sync(); host_barrier();
                for (int d = 0; d < n_peers; ++d) {
                    rt.h2d(st.int8_recv_dev[slot][d], st.int8_peer_host[slot][d], bytes);
                    rt.launch(k_unpack_add_i8_g128, (uint32_t)nr, 1u, 1u, 256u, 1u, 1u,
                              src, st.int8_recv_dev[slot][d], nr, H);
                }
                rt.sync(); host_barrier();
            } else {
                staged_bf16_chunk_l0(rt, st, slot, src, (size_t)elems * sizeof(uint16_t), elems, k_add_bf16);
            }
        }
    }

private:
    template <class KHandle>
    static bool can_use_int8_g128(const Hy41TpPrefillConfig& cfg, const RankState& st, int M, int H,
                                  KHandle k_pack, KHandle k_unpack) noexcept {
        return (cfg.dtype == core::TpCollectiveDtype::Int8) && core::tp_use_int8(true, M) &&
               ((H % core::kTpInt8Block) == 0) && (st.int8_slab_dev != nullptr) &&
               (k_pack != nullptr) && (k_unpack != nullptr);
    }

    template <class L0, class KHandle>
    void peer_barrier_l0(L0& rt, int rank, RankState& st, KHandle k_barrier_peer) {
        if (tp_size_ == 2 && k_barrier_peer != nullptr) {
            rt.launch(k_barrier_peer, 1u, 1u, 1u, 1u, 1u, 1u, st.peer_flags_dev, st.sync_dev, rank);
        } else {
            rt.sync(); host_barrier();
        }
    }

    template <class L0, class KHandle>
    void reduce_peers_l0(L0& rt, const RankState& st, int slot, bool use_i8, void* dst_rows, size_t recv_off,
                         int nr, int H, KHandle k_add_bf16, KHandle k_unpack_add_i8_g128) const {
        const int n_peers = tp_size_ - 1, elems = nr * H;
        for (int d = 0; d < n_peers; ++d) {
            if (use_i8) {
                const void* recv_rows = static_cast<const uint8_t*>(st.int8_recv_dev[slot][d]) + recv_off;
                rt.launch(k_unpack_add_i8_g128, (uint32_t)nr, 1u, 1u, 256u, 1u, 1u, dst_rows, recv_rows, nr, H);
            } else {
                const void* recv_rows = static_cast<const uint8_t*>(st.bf16_recv_dev[slot][d]) + recv_off;
                rt.launch(k_add_bf16, (uint32_t)((elems + 127) / 128), 1u, 1u, 128u, 1u, 1u,
                          dst_rows, recv_rows, dst_rows, elems);
            }
        }
    }

    template <class L0, class KHandle>
    void staged_bf16_chunk_l0(L0& rt, RankState& st, int slot, void* src, size_t bytes, int elems, KHandle k_add_bf16) {
        const int n_peers = tp_size_ - 1;
        rt.d2h(st.host_buf[slot], src, bytes);
        rt.sync(); host_barrier();
        for (int d = 0; d < n_peers; ++d) {
            rt.h2d(st.bf16_recv_dev[slot][d], st.bf16_peer_host[slot][d], bytes);
            rt.launch(k_add_bf16, (uint32_t)((elems + 127) / 128), 1u, 1u, 128u, 1u, 1u,
                      src, st.bf16_recv_dev[slot][d], src, elems);
        }
        rt.sync(); host_barrier();
    }
    bool p2p_ = false;
    uint32_t spin_us_ = 50u, yield_us_ = 200u;
    int tp_size_ = 2;
    size_t slot_bytes_ = 0;
    size_t int8_slab_bytes_ = 0;
    core::TpInt8P2pLayoutN int8_layout_{};
    int max_rows_ = 0, hidden_size_ = 0;
    void* rank_recv_[core::kMaxTpPipeRanks]{};
    void* rank_flags_[core::kMaxTpPipeRanks]{};
    void* rank_host_[core::kMaxTpPipeRanks]{};
    void* rank_int8_slab_[core::kMaxTpPipeRanks]{};
    void* rank_int8_host_[core::kMaxTpPipeRanks]{};
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<int> arrived_{0}, gen_{0}, waiters_{0};
    std::atomic<bool> abort_{false};
    std::atomic<uint64_t> barrier_calls_{0};
    std::array<std::vector<uint16_t>, core::kMaxTpPipeRanks> cpu_staging_;
    std::array<float, core::kMaxTpPipeRanks> argmax_val_{};
    std::array<int32_t, core::kMaxTpPipeRanks> argmax_id_{};
    std::array<int, core::kMaxTpPipeRanks> topk_k_{};
    std::array<std::array<float, kHy41TpTopK>, core::kMaxTpPipeRanks> topk_vals_{};
    std::array<std::array<int32_t, kHy41TpTopK>, core::kMaxTpPipeRanks> topk_ids_{};
    std::array<GpuTop64Mass, core::kMaxTpPipeRanks> top64_mass_{};
    std::array<int, core::kMaxTpPipeRanks> top64_vocab_{};
    std::array<std::vector<float>, core::kMaxTpPipeRanks> logits_staging_;
};

}  // namespace xe2
