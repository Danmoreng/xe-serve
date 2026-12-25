// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Zero-sync Level-Zero recorded command-list graph manager and 2-phase TP=2 barrier coordinator
// for Hy4.1-flash (decode M=1, DFly2.1 propose B=8, and DFly2.1 verify K=9).

#include "env_flag.hpp"
#include "hy41_tp.hpp"
#ifndef XE_HY41_STEP_GRAPH_NO_L0
#include "l0_runtime.hpp"
#endif
#include "spin_wait.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace xe2 {

// Aligned pinned Host USM metadata block readable directly by Xe2 GPU kernels without host syncs.
// Layout ABI (matches `const global int* step_meta` in kernels/hy41_dfly_ops.cl):
//   step_meta[0]       = pos
//   step_meta[1]       = kv_len
//   step_meta[2]       = n_splits
//   step_meta[3]       = commit_row
//   step_meta[4..19]   = tok_ids[0..15]
//   step_meta[20..35]  = engram_mask[0..15]
struct alignas(64) Hy41StepMeta {
    int32_t pos = 0;              // starting sequence position
    int32_t kv_len = 0;           // pos + 1 (for M=1) or pos + M
    int32_t n_splits = 1;         // MLA split-KV splits
    int32_t commit_row = 0;       // row to read/commit (0 for M=1, or 0..K for DFly)
    int32_t tok_ids[16] = {};     // input token IDs for M <= 16
    int32_t engram_mask[16] = {}; // 1 if valid token, 0 if pad/image
};

static_assert(alignof(Hy41StepMeta) == 64, "Hy41StepMeta must be 64-byte cache-line aligned");
static_assert(std::is_trivially_copyable_v<Hy41StepMeta>, "Hy41StepMeta must be trivially copyable");
static_assert(offsetof(Hy41StepMeta, pos) == 0);
static_assert(offsetof(Hy41StepMeta, kv_len) == 4);
static_assert(offsetof(Hy41StepMeta, n_splits) == 8);
static_assert(offsetof(Hy41StepMeta, commit_row) == 12);
static_assert(offsetof(Hy41StepMeta, tok_ids) == 16);
static_assert(offsetof(Hy41StepMeta, engram_mask) == 80);

// KV-length bucket for Hy4.1 recorded step graphs:
//   0 = dense context (kv_len <= index_topk, constant 8-split MLA for strict M=1..16 bit-exactness)
//   1 = sparse DSA context (kv_len > index_topk, uses top-k index table)
inline int hy41_kv_bucket(int kv_len, int index_topk) noexcept {
    return (kv_len <= index_topk) ? 0 : 1;
}

// Constant MLA split-KV split count across all kv_len so row r of an M=2..16 verify block
// executes the exact same split partitioning and FP32 reduction order as M=1 serial decode
// even when crossing kv_len=128/512/index_topk (also eliminates 128/512 L0 graph re-records).
inline int hy41_mla_splits(int kv_len, int index_topk, bool is_swa = false) noexcept {
    (void)kv_len;
    (void)index_topk;
    (void)is_swa;
    return 8;
}

// Cache key capturing every control-plane parameter baked into a recorded L0 command list.
// Data-plane values (pos, token IDs, engram masks) live in pinned `Hy41StepMeta` and never enter the key.
struct Hy41StepGraphKey {
    int M = 0;                // 1 for decode, 8 for DFly propose, 9 for DFly verify
    int kv_bucket = 0;        // 0 = dense <=128 (1-split), 1 = dense 129..index_topk, 2 = sparse >index_topk
    int n_splits = 1;         // MLA split-KV splits
    bool lm_head = false;     // true if lm_head is included in the recorded step
    bool verify = false;      // true if speculative verify path
    bool all_vram = true;     // true if all weights/experts are VRAM-resident (no host offload)
    uint32_t layout_gen = 0;  // bumped whenever KV/slab/target pointers change

    bool operator==(const Hy41StepGraphKey&) const = default;
};

struct Hy41StepGraphKeyHash {
    size_t operator()(const Hy41StepGraphKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        const uint32_t flags = (k.lm_head ? 1u : 0u) | (k.verify ? 2u : 0u) | (k.all_vram ? 4u : 0u);
        const uint32_t fields[5] = {
            static_cast<uint32_t>(k.M),
            static_cast<uint32_t>(k.kv_bucket),
            static_cast<uint32_t>(k.n_splits),
            flags,
            k.layout_gen,
        };
        for (uint32_t v : fields) {
            h = (h ^ static_cast<uint64_t>(v)) * 1099511628211ULL;
        }
        return static_cast<size_t>(h);
    }
};

#ifndef XE_HY41_STEP_GRAPH_NO_L0
// RAII cache of Level-Zero recorded command lists + pinned Host USM `Hy41StepMeta`.
class Hy41StepGraphCache {
public:
    static constexpr size_t kDefaultMaxEntries = 64;

    Hy41StepGraphCache() noexcept = default;
    ~Hy41StepGraphCache() noexcept { destroy(); }

    Hy41StepGraphCache(const Hy41StepGraphCache&) = delete;
    Hy41StepGraphCache& operator=(const Hy41StepGraphCache&) = delete;

    Hy41StepGraphCache(Hy41StepGraphCache&& other) noexcept
        : l0_(std::exchange(other.l0_, nullptr)),
          meta_(std::exchange(other.meta_, nullptr)),
          graphs_(std::move(other.graphs_)),
          enabled_(std::exchange(other.enabled_, false)),
          layout_gen_(std::exchange(other.layout_gen_, 0)),
          max_entries_(other.max_entries_),
          hits_(std::exchange(other.hits_, 0)),
          misses_(std::exchange(other.misses_, 0)),
          records_(std::exchange(other.records_, 0)) {}

    Hy41StepGraphCache& operator=(Hy41StepGraphCache&& other) noexcept {
        if (this == &other) return *this;
        destroy();
        l0_ = std::exchange(other.l0_, nullptr);
        meta_ = std::exchange(other.meta_, nullptr);
        graphs_ = std::move(other.graphs_);
        enabled_ = std::exchange(other.enabled_, false);
        layout_gen_ = std::exchange(other.layout_gen_, 0);
        max_entries_ = other.max_entries_;
        hits_ = std::exchange(other.hits_, 0);
        misses_ = std::exchange(other.misses_, 0);
        records_ = std::exchange(other.records_, 0);
        return *this;
    }

    void init(L0Runtime& l0, bool enable = true, size_t max_entries = kDefaultMaxEntries) {
        destroy();
        l0_ = &l0;
        max_entries_ = (max_entries > 0) ? max_entries : kDefaultMaxEntries;
        const bool env_off = env_flag_on("XE_HY41_NO_GRAPH") || env_flag_on("XE_NO_GRAPH") || l0.ts_enabled_;
        enabled_ = enable && !env_off;
        void* raw = l0_->alloc_host(sizeof(Hy41StepMeta), 64);
        const Hy41StepMeta init_meta{};
        std::memcpy(raw, &init_meta, sizeof(Hy41StepMeta));
        meta_ = static_cast<Hy41StepMeta*>(raw);
    }

    // Destroys every cached recorded command list after draining the replay queue, and bumps layout_gen.
    void invalidate() {
        if (!l0_) {
            graphs_.clear();
            ++layout_gen_;
            return;
        }
        if (!graphs_.empty()) {
            l0_->sync_queue();
            for (auto& kv : graphs_) {
                if (kv.second) l0_->destroy_recorded(kv.second);
            }
            graphs_.clear();
        }
        ++layout_gen_;
    }

    // Full RAII teardown (safe to call multiple times or from destructor).
    void destroy() noexcept {
        if (l0_) {
            try {
                if (!graphs_.empty()) {
                    l0_->sync_queue();
                    for (auto& kv : graphs_) {
                        if (kv.second) l0_->destroy_recorded(kv.second);
                    }
                    graphs_.clear();
                }
            } catch (...) {
                graphs_.clear();
            }
            if (meta_) {
                try {
                    l0_->free_host(meta_);
                } catch (...) {
                }
                meta_ = nullptr;
            }
            l0_ = nullptr;
        } else {
            graphs_.clear();
            meta_ = nullptr;
        }
        enabled_ = false;
    }

    ze_command_list_handle_t lookup(const Hy41StepGraphKey& key) noexcept {
        auto it = graphs_.find(key);
        if (it == graphs_.end()) {
            ++misses_;
            return nullptr;
        }
        ++hits_;
        return it->second;
    }

    void store(const Hy41StepGraphKey& key, ze_command_list_handle_t graph) {
        if (!l0_ || !graph) return;
        auto it = graphs_.find(key);
        if (it != graphs_.end()) {
            if (it->second == graph) return;
            l0_->sync_queue();
            if (it->second) l0_->destroy_recorded(it->second);
            it->second = graph;
            ++records_;
            return;
        }
        if (graphs_.size() >= max_entries_) {
            // Bounded capacity: drain and clear before inserting a fresh graph.
            l0_->sync_queue();
            for (auto& kv : graphs_) {
                if (kv.second) l0_->destroy_recorded(kv.second);
            }
            graphs_.clear();
        }
        graphs_.emplace(key, graph);
        ++records_;
    }

    // Looks up `key`; on miss, records a new command list via `record_fn()` with full exception safety.
    template <class RecordFn>
    ze_command_list_handle_t get_or_record(const Hy41StepGraphKey& key, RecordFn&& record_fn) {
        if (!l0_) throw std::runtime_error("Hy41StepGraphCache: not initialized");
        if (ze_command_list_handle_t cached = lookup(key)) return cached;
        ze_command_list_handle_t cl = l0_->begin_record();
        try {
            record_fn();
            l0_->end_record(cl);
        } catch (...) {
            l0_->abort_record();
            try {
                l0_->destroy_recorded(cl);
            } catch (...) {
            }
            throw;
        }
        store(key, cl);
        return cl;
    }

    void replay(ze_command_list_handle_t graph, bool sync_imm_first = true) {
        if (!l0_ || !graph) return;
        if (sync_imm_first) l0_->sync();
        l0_->execute_recorded(graph);
    }

    void submit(ze_command_list_handle_t graph, bool sync_imm_first = true) {
        if (!l0_ || !graph) return;
        if (sync_imm_first) l0_->sync();
        l0_->submit_recorded(graph);
    }

    void sync_replay() {
        if (l0_) l0_->sync_queue();
    }

    Hy41StepMeta* meta() noexcept { return meta_; }
    const Hy41StepMeta* meta() const noexcept { return meta_; }
    L0Runtime* runtime() noexcept { return l0_; }
    const L0Runtime* runtime() const noexcept { return l0_; }

    bool enabled() const noexcept {
        return l0_ != nullptr && meta_ != nullptr && enabled_ && !l0_->ts_enabled_;
    }
    void set_enabled(bool e) noexcept { enabled_ = e; }

    uint32_t layout_gen() const noexcept { return layout_gen_; }
    uint32_t bump_layout_gen() noexcept { return ++layout_gen_; }
    size_t size() const noexcept { return graphs_.size(); }
    uint64_t hits() const noexcept { return hits_; }
    uint64_t misses() const noexcept { return misses_; }
    uint64_t records() const noexcept { return records_; }

private:
    L0Runtime* l0_ = nullptr;
    Hy41StepMeta* meta_ = nullptr;
    std::unordered_map<Hy41StepGraphKey, ze_command_list_handle_t, Hy41StepGraphKeyHash> graphs_;
    bool enabled_ = false;
    uint32_t layout_gen_ = 0;
    size_t max_entries_ = kDefaultMaxEntries;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t records_ = 0;
};
#endif  // XE_HY41_STEP_GRAPH_NO_L0

// 2-phase TP=2 graph recording & replay coordinator.
// Prevents the classic TP=2 P2P graph-record deadlock where Rank 0 replays a cached graph containing
// `mg_tp2_ar_p2p_bf16` while Rank 1 is still recording its command list (or draining its immediate list).
//
// Protocol:
//   Phase 1: Both ranks lookup/record their command lists and drain immediate lists, then meet at `phase1_barrier()`.
//   Phase 2: Both ranks submit their recorded command lists concurrently (`submit_recorded`) and call `sync_queue()`.
//
// If a rank throws during Phase 1, it calls `notify_failure()` so its peer aborts out of `phase1_barrier()`
// instead of submitting a graph whose peer will never enter P2P AllReduce.
class Hy41TpGraphCoordinator {
public:
    explicit Hy41TpGraphCoordinator(Hy41TpComm* comm = nullptr, uint32_t spin_us = 50u, uint32_t yield_us = 200u) noexcept
        : comm_(comm), spin_us_(spin_us), yield_us_(yield_us) {}

    Hy41TpGraphCoordinator(const Hy41TpGraphCoordinator&) = delete;
    Hy41TpGraphCoordinator& operator=(const Hy41TpGraphCoordinator&) = delete;

    void set_comm(Hy41TpComm* comm) noexcept { comm_ = comm; }

    void reset_abort() noexcept {
        arrived_.store(0, std::memory_order_seq_cst);
        abort_.store(false, std::memory_order_seq_cst);
    }

    void notify_failure() noexcept {
        if (comm_) {
            comm_->notify_failure();
            return;
        }
        abort_.store(true, std::memory_order_seq_cst);
        std::lock_guard<std::mutex> lk(mu_);
        cv_.notify_all();
    }

    // Host barrier between Phase 1 (record + immediate drain) and Phase 2 (replay submit).
    void phase1_barrier() {
        if (comm_) {
            comm_->host_barrier();
            return;
        }
        if (abort_.load(std::memory_order_acquire)) {
            throw std::runtime_error("hy41_step_graph: TP peer aborted during graph recording");
        }
        const int gen = gen_.load(std::memory_order_acquire);
        if (arrived_.fetch_add(1, std::memory_order_acq_rel) + 1 >= 2) {
            arrived_.store(0, std::memory_order_relaxed);
            gen_.store(gen + 1, std::memory_order_seq_cst);
            if (waiters_.load(std::memory_order_seq_cst) > 0) {
                std::lock_guard<std::mutex> lk(mu_);
                cv_.notify_all();
            }
            return;
        }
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
        if (abort_.load(std::memory_order_acquire)) {
            throw std::runtime_error("hy41_step_graph: TP peer aborted during graph recording");
        }
    }

#ifndef XE_HY41_STEP_GRAPH_NO_L0
    // Complete 2-phase record-or-lookup + simultaneous replay helper.
    // On tp_size <= 1, skips host barriers entirely.
    template <class RecordFn>
    ze_command_list_handle_t record_and_replay(Hy41StepGraphCache& cache,
                                               const Hy41StepGraphKey& key,
                                               int tp_size,
                                               RecordFn&& record_fn,
                                               bool sync_imm_first = true,
                                               bool sync_after_submit = true) {
        if (tp_size <= 1) {
            ze_command_list_handle_t g = cache.get_or_record(key, std::forward<RecordFn>(record_fn));
            if (sync_after_submit) {
                cache.replay(g, sync_imm_first);
            } else {
                cache.submit(g, sync_imm_first);
            }
            return g;
        }

        // Phase 1: Record (on miss) + drain immediate list BEFORE barrier.
        ze_command_list_handle_t g = nullptr;
        try {
            g = cache.get_or_record(key, std::forward<RecordFn>(record_fn));
            if (sync_imm_first && cache.runtime()) cache.runtime()->sync();
        } catch (...) {
            notify_failure();
            throw;
        }

        // Both ranks have finished recording and quiescing immediate lists.
        phase1_barrier();

        // Phase 2: Submit recorded graph concurrently on both GPUs.
        cache.submit(g, /*sync_imm_first=*/false);
        if (sync_after_submit) {
            cache.sync_replay();
        }
        return g;
    }
#endif  // XE_HY41_STEP_GRAPH_NO_L0

private:
    Hy41TpComm* comm_ = nullptr;
    uint32_t spin_us_ = 50u;
    uint32_t yield_us_ = 200u;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<int> arrived_{0};
    std::atomic<int> gen_{0};
    std::atomic<int> waiters_{0};
    std::atomic<bool> abort_{false};
};

}  // namespace xe2
