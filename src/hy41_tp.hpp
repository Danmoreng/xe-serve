// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Hy4.1-flash (hy_v4_flash) 2-GPU Tensor Parallelism (--tp 2) sharding plan and P2P AllReduce communicator.
// Header-only and device-free by default; L0 methods are templated on L0Runtime so pure CPU tests compile without L0.

#include "hy41_config.hpp"
#include "sampler_topk.hpp"
#include "spin_wait.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace xe2 {

inline constexpr int kHy41TpSmallMaxRows = 16;
inline constexpr int kHy41TpTopK = 64;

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

// Shared 2-rank coordinator for Hy4.1-flash TP=2 P2P AllReduce, pinned-host fallback, and tiny 512 B lm_head gather.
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
    };

    explicit Hy41TpComm(bool p2p_enabled = false, uint32_t spin_us = 50u, uint32_t yield_us = 200u)
        : p2p_(p2p_enabled), spin_us_(spin_us), yield_us_(yield_us) {}

    bool p2p_enabled() const noexcept { return p2p_; }
    uint64_t barrier_calls() const noexcept { return barrier_calls_.load(std::memory_order_relaxed); }

    void publish_rank(int rank, void* recv_slab, void* flags_dev, void* host_slab,
                      size_t slot_bytes, int max_rows, int hidden_size) {
        std::lock_guard<std::mutex> lk(mu_);
        if (rank < 0 || rank >= 2) throw std::runtime_error("hy_v4_flash: bad TP rank");
        if (slot_bytes_ == 0) {
            slot_bytes_ = slot_bytes; max_rows_ = max_rows; hidden_size_ = hidden_size;
        } else if (slot_bytes_ != slot_bytes || max_rows_ != max_rows || hidden_size_ != hidden_size) {
            throw std::runtime_error("hy_v4_flash: TP rank buffer geometry mismatch");
        }
        rank_recv_[rank] = recv_slab; rank_flags_[rank] = flags_dev; rank_host_[rank] = host_slab;
    }

    // 3-phase adaptive Dekker barrier (pause-spin -> yield -> seq_cst cv.wait; zero sleep).
    void host_barrier() {
        if (abort_.load(std::memory_order_acquire)) throw std::runtime_error("hy_v4_flash: TP peer aborted");
        const int gen = gen_.load(std::memory_order_acquire);
        if (arrived_.fetch_add(1, std::memory_order_acq_rel) + 1 >= 2) {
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

    // Pure CPU ordered BF16 AllReduce (rank 0: a+b, rank 1: b+a -> bit-identical to mg_tp2_ar_p2p_bf16).
    void allreduce_bf16_cpu(int rank, uint16_t* local_buf, int M, int H) {
        const size_t n = (size_t)M * (size_t)H;
        cpu_staging_[rank].assign(local_buf, local_buf + n);
        host_barrier();
        const uint16_t* pbuf = cpu_staging_[1 - rank].data();
        for (size_t i = 0; i < n; ++i) {
            const float a = hy41_bf16_to_f32(local_buf[i]);
            const float b = hy41_bf16_to_f32(pbuf[i]);
            local_buf[i] = hy41_f32_to_bf16(rank == 0 ? (a + b) : (b + a));
        }
        host_barrier();
    }

    // Tiny 8 B argmax gather across vocab-sharded lm_head ranks (deterministic smaller-id tie-break).
    int32_t gather_argmax(int rank, float local_val, int32_t local_global_id) {
        argmax_val_[rank] = local_val;
        argmax_id_[rank] = local_global_id;
        host_barrier();
        const bool pick0 = (argmax_val_[0] > argmax_val_[1]) ||
                           (argmax_val_[0] == argmax_val_[1] && argmax_id_[0] <= argmax_id_[1]);
        const int32_t winner = pick0 ? argmax_id_[0] : argmax_id_[1];
        host_barrier();
        return winner;
    }

    // Tiny <= 512 B top-64 gather & deterministic merge across vocab-sharded lm_head ranks.
    int gather_topk64(int rank, const float* local_vals, const int32_t* local_ids, int k,
                      float* out_vals, int32_t* out_ids) {
        const int kk = std::clamp(k, 1, kHy41TpTopK);
        topk_k_[rank] = kk;
        std::memcpy(topk_vals_[rank].data(), local_vals, (size_t)kk * sizeof(float));
        std::memcpy(topk_ids_[rank].data(), local_ids, (size_t)kk * sizeof(int32_t));
        host_barrier();
        struct Cand { float v; int32_t id; };
        std::array<Cand, 2 * kHy41TpTopK> merged{};
        int total = 0;
        for (int r = 0; r < 2; ++r)
            for (int i = 0; i < topk_k_[r]; ++i) merged[(size_t)total++] = {topk_vals_[r][(size_t)i], topk_ids_[r][(size_t)i]};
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
        top64_mass_[rank] = local_gm;
        top64_vocab_[rank] = local_vocab;
        host_barrier();
        out_s0 = top64_mass_[0];
        out_v0 = top64_vocab_[0];
        out_s1 = top64_mass_[1];
        out_v1 = top64_vocab_[1];
        host_barrier();
    }

    // Exchange full local vocab logits across TP=2 ranks for exact fallback Sampler::sample_one.
    void gather_full_logits(int rank, const float* local_logits, int local_vocab, std::vector<float>& out_full) {
        logits_staging_[rank].assign(local_logits, local_logits + local_vocab);
        host_barrier();
        const size_t n0 = logits_staging_[0].size();
        const size_t n1 = logits_staging_[1].size();
        out_full.resize(n0 + n1);
        if (n0 > 0) std::memcpy(out_full.data(), logits_staging_[0].data(), n0 * sizeof(float));
        if (n1 > 0) std::memcpy(out_full.data() + n0, logits_staging_[1].data(), n1 * sizeof(float));
        host_barrier();
    }

    // Level-Zero rank buffer init (alloc_device_peer for P2P, alloc_host fallback when !p2p).
    template <class L0>
    void init_rank_l0(L0& rt, int rank, int max_rows, int H, RankState& st) {
        st.max_rows = std::max(kHy41TpSmallMaxRows, max_rows);
        st.slot_bytes = (size_t)st.max_rows * (size_t)H * sizeof(uint16_t);
        void* recv_slab = rt.alloc_device_peer(2 * st.slot_bytes, 4096);
        st.recv_dev[0] = recv_slab; st.recv_dev[1] = static_cast<uint8_t*>(recv_slab) + st.slot_bytes;
        void* host_slab = nullptr;
        if (p2p_) {
            st.flags_dev = rt.alloc_device_peer(64, 64); st.sync_dev = rt.alloc_device_peer(256, 64);
            st.peer_bufs_dev = rt.alloc_device_peer(2 * sizeof(uint64_t), 64);
            st.peer_flags_dev = rt.alloc_device_peer(2 * sizeof(uint64_t), 64);
            rt.memset_zero(st.flags_dev, 64); rt.memset_zero(st.sync_dev, 256);
        } else {
            host_slab = rt.alloc_host(2 * st.slot_bytes);
            st.host_buf[0] = host_slab; st.host_buf[1] = static_cast<uint8_t*>(host_slab) + st.slot_bytes;
        }
        publish_rank(rank, recv_slab, st.flags_dev, host_slab, st.slot_bytes, st.max_rows, H);
    }

    template <class L0>
    void link_rank_l0(L0& rt, int rank, RankState& st) {
        const int peer = 1 - rank;
        if (p2p_) {
            void* pr = rank_recv_[peer];
            st.peer_recv[0] = pr;
            st.peer_recv[1] = static_cast<uint8_t*>(pr) + st.slot_bytes;
            const uint64_t bufs[2] = {reinterpret_cast<uint64_t>(rank_recv_[0]), reinterpret_cast<uint64_t>(rank_recv_[1])};
            const uint64_t flags[2] = {reinterpret_cast<uint64_t>(rank_flags_[0]), reinterpret_cast<uint64_t>(rank_flags_[1])};
            {
                typename L0::DmaUnwindGuard guard(rt);
                rt.h2d(st.peer_bufs_dev, bufs, sizeof(bufs));
                rt.h2d(st.peer_flags_dev, flags, sizeof(flags));
                rt.sync();
            }
#if defined(_ZE_API_H)
            for (int r = 0; r < 2; ++r) {
                if (zeContextMakeMemoryResident(rt.context_, rt.device_, rank_recv_[r], 2 * st.slot_bytes) != ZE_RESULT_SUCCESS) {
                    throw std::runtime_error("hy_v4_flash: zeContextMakeMemoryResident(hy41_tp_recv) failed");
                }
                if (zeContextMakeMemoryResident(rt.context_, rt.device_, rank_flags_[r], 64) != ZE_RESULT_SUCCESS) {
                    throw std::runtime_error("hy_v4_flash: zeContextMakeMemoryResident(hy41_tp_flags) failed");
                }
            }
#endif
        } else {
            void* ph = rank_host_[peer];
            st.peer_host[0] = ph;
            st.peer_host[1] = static_cast<uint8_t*>(ph) + st.slot_bytes;
        }
    }

    // In-place [M, H] BF16 AllReduce: zero-host-sync P2P for M<=16, P2P d2d+barrier for M>16, pinned-host fallback if !p2p.
    template <class L0, class KHandle>
    void allreduce_bf16_l0(L0& rt, int rank, RankState& st, void* local_dev, int M, int H,
                           KHandle k_ar_p2p_bf16, KHandle k_barrier_peer, KHandle k_add_bf16) {
        if (p2p_ && M <= kHy41TpSmallMaxRows && (H % 8) == 0 && k_ar_p2p_bf16 != nullptr) {
            ++st.seq;
            rt.launch(k_ar_p2p_bf16, (uint32_t)M, 1u, 1u, 256u, 1u, 1u, local_dev, st.peer_bufs_dev,
                      st.peer_flags_dev, st.sync_dev, rank, M, H, static_cast<int>(st.slot_bytes / sizeof(uint16_t)));
            return;
        }
        for (int r0 = 0; r0 < M; r0 += st.max_rows) {
            const int nr = std::min(st.max_rows, M - r0), elems = nr * H;
            const size_t bytes = (size_t)elems * sizeof(uint16_t);
            void* src = static_cast<uint8_t*>(local_dev) + (size_t)r0 * (size_t)H * sizeof(uint16_t);
            const int slot = static_cast<int>((++st.seq) & 1ULL);
            if (p2p_) {
                rt.d2d(st.peer_recv[slot], src, bytes); // zeCommandListAppendMemoryCopy P2P
                rt.launch(k_barrier_peer, 1u, 1u, 1u, 1u, 1u, 1u, st.peer_flags_dev, st.sync_dev, rank);
                rt.barrier(); // invalidate L1/L2 after peer P2P write
                rt.launch(k_add_bf16, (uint32_t)((elems + 127) / 128), 1u, 1u, 128u, 1u, 1u, src, st.recv_dev[slot], src, elems);
            } else {
                rt.d2h(st.host_buf[slot], src, bytes);
                rt.sync();
                host_barrier();
                rt.h2d(st.recv_dev[slot], st.peer_host[slot], bytes);
                rt.launch(k_add_bf16, (uint32_t)((elems + 127) / 128), 1u, 1u, 128u, 1u, 1u, src, st.recv_dev[slot], src, elems);
                rt.sync();
                host_barrier();
            }
        }
    }

private:
    bool p2p_ = false;
    uint32_t spin_us_ = 50u, yield_us_ = 200u;
    size_t slot_bytes_ = 0;
    int max_rows_ = 0, hidden_size_ = 0;
    void* rank_recv_[2] = {nullptr, nullptr}, *rank_flags_[2] = {nullptr, nullptr}, *rank_host_[2] = {nullptr, nullptr};
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<int> arrived_{0}, gen_{0}, waiters_{0};
    std::atomic<bool> abort_{false};
    std::atomic<uint64_t> barrier_calls_{0};
    std::array<std::vector<uint16_t>, 2> cpu_staging_;
    std::array<float, 2> argmax_val_{0.0f, 0.0f};
    std::array<int32_t, 2> argmax_id_{0, 0};
    std::array<int, 2> topk_k_{0, 0};
    std::array<std::array<float, kHy41TpTopK>, 2> topk_vals_{};
    std::array<std::array<int32_t, kHy41TpTopK>, 2> topk_ids_{};
    std::array<GpuTop64Mass, 2> top64_mass_{};
    std::array<int, 2> top64_vocab_{0, 0};
    std::array<std::vector<float>, 2> logits_staging_;
};

}  // namespace xe2
