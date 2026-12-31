// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Pure Expert Parallelism (--ep 2) group for Qwen4 (qwen4_exp / qwen4_moe).
// Included at the end of src/qwen4_model.hpp after Qwen4Engine is complete.

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace xe2 {

// Every layer, dense spine, shared expert, embed_tokens, final_mixer, and lm_head are replicated on both GPUs.
// Routed experts are sharded disjointly by `expert_id % 2 == ep_rank` (exact 50/50 split on E=256/384/512).
// Decode / verify (M <= 16) exchanges owned BF16 rows for 0-ULP bit-exact parity with 1-GPU; prefill (M > 16)
// reduces FP32 [M, H] routed partials via direct P2P AllReduce (or XE_EP_NO_P2P=1 Host-USM fallback).
// The public surface mirrors Qwen4TPGroup / Qwen4PPGroup so serve_qwen4_group in main.cpp accepts it directly.
class Qwen4EPGroup {
public:
    std::vector<std::unique_ptr<L0Runtime>> l0s_;
    std::vector<std::unique_ptr<Qwen4Engine>> ranks_;
    Qwen4Config cfg_;
    int ep_size_ = 2;
    int tp_size_ = 1;
    int max_seq_ = 32768;
    int max_decode_batch_ = 8;
    bool use_graph_replay_ = false;
    bool peer_p2p_ = false;
    bool last_was_mtp_ = false;
    Dsv41EpPeer ep_peer_;

    struct EpWorker {
        std::mutex mu;
        std::condition_variable cv_go, cv_done;
        std::function<void()> task;
        std::exception_ptr err;
        std::atomic<bool> busy{false};
        std::atomic<bool> stopping{false};
        std::atomic<bool> worker_sleeping{false};
        std::atomic<bool> caller_sleeping{false};
        std::thread th;
        static constexpr int kSpinIters = 512;
        static inline void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
            __builtin_ia32_pause();
#elif defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
        }
        void start() {
            if (th.joinable()) return;
            th = std::thread([this]() {
                for (;;) {
                    if (!busy.load(std::memory_order_acquire) && !stopping.load(std::memory_order_acquire)) {
                        for (int s = 0; s < kSpinIters; ++s) {
                            if (busy.load(std::memory_order_acquire) || stopping.load(std::memory_order_acquire)) break;
                            cpu_pause();
                        }
                    }
                    if (!busy.load(std::memory_order_acquire) && !stopping.load(std::memory_order_acquire)) {
                        std::unique_lock<std::mutex> lk(mu);
                        worker_sleeping.store(true, std::memory_order_relaxed);
                        std::atomic_thread_fence(std::memory_order_seq_cst);
                        cv_go.wait(lk, [this]() {
                            return busy.load(std::memory_order_acquire) || stopping.load(std::memory_order_acquire);
                        });
                        worker_sleeping.store(false, std::memory_order_relaxed);
                    }
                    if (stopping.load(std::memory_order_acquire) && !busy.load(std::memory_order_acquire)) return;
                    std::function<void()> fn = std::move(task);
                    std::exception_ptr e;
                    try { fn(); } catch (...) { e = std::current_exception(); }
                    err = e;
                    busy.store(false, std::memory_order_release);
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    if (caller_sleeping.load(std::memory_order_relaxed)) {
                        { std::lock_guard<std::mutex> lk(mu); }
                        cv_done.notify_one();
                    }
                }
            });
        }
        void submit(std::function<void()> fn) {
            if (!th.joinable()) start();
            task = std::move(fn);
            err = nullptr;
            busy.store(true, std::memory_order_release);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            if (worker_sleeping.load(std::memory_order_relaxed)) {
                { std::lock_guard<std::mutex> lk(mu); }
                cv_go.notify_one();
            }
        }
        std::exception_ptr wait() {
            if (busy.load(std::memory_order_acquire)) {
                for (int s = 0; s < kSpinIters; ++s) {
                    if (!busy.load(std::memory_order_acquire)) break;
                    cpu_pause();
                }
            }
            if (busy.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(mu);
                caller_sleeping.store(true, std::memory_order_relaxed);
                std::atomic_thread_fence(std::memory_order_seq_cst);
                cv_done.wait(lk, [this]() { return !busy.load(std::memory_order_acquire); });
                caller_sleeping.store(false, std::memory_order_relaxed);
            }
            return std::exchange(err, nullptr);
        }
        void stop() {
            if (!th.joinable()) return;
            stopping.store(true, std::memory_order_release);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            { std::lock_guard<std::mutex> lk(mu); }
            cv_go.notify_one();
            th.join();
        }
    } worker_;

    Qwen4EPGroup(const std::vector<int>& device_indices, bool force_spirv, const std::string& kernel_dir,
                 const std::string& model_dir, const std::string& ngram_path, int max_seq, int max_batch,
                 Q4KvLayout kv_layout, bool kv_unified = false, size_t kv_pool_bytes = 0,
                 int max_decode_batch = 8);
    ~Qwen4EPGroup();

    void set_use_graph_replay(bool v) {
        const bool disabled = xe2::env_flag_on("XE_NO_EP_REPLAY");
        use_graph_replay_ = v && peer_p2p_ && !disabled;
        for (auto& rk : ranks_) rk->use_graph_replay_ = false;
    }
    uint64_t graph_records() const {
        return ranks_.empty() ? 0 : (uint64_t)ranks_[0]->graph_step_.size();
    }
    void warmup_graphs(int, bool) {}
    void check_tp_errors();
    void attach_loop_adapter(const std::string&, const std::string&, int) {
        throw std::runtime_error("Fail-closed: --loop cannot combine with --ep 2");
    }
    void reset_state();
    void set_vision_context(const Qwen4VisionContext& ctx);
    void clear_vision_context();
    size_t prefix_snapshot_bytes(int len, bool include_mtp) const;
    std::shared_ptr<Q4PrefixEntry> capture_prefix_entry(const std::vector<int32_t>& tokens, bool include_mtp);
    void restore_prefix_entry(const Q4PrefixEntry& entry);
    std::shared_ptr<Q4PrefixEntry> capture_prefix_prefix(const std::vector<int32_t>& prompt, int len, bool include_mtp);
    void enqueue_async_prefix_entry(Q4PrefixCache& cache, std::vector<int32_t> tokens, bool include_mtp,
                                    int split_len = 0, std::vector<Qwen4ImageKey> images = {}, int mtp_next_token = -1);
    void flush_async_prefix_entry();
    void cancel_async_prefix_entry() noexcept;
    void init_slot_pool(int max_slots);
    void select_slot(int slot_id);
    void reset_slot(int slot_id);
    bool kv_unified() const { return !ranks_.empty() && ranks_[0]->kv_unified(); }
    GdnStateDtype gdn_state_dtype() const { return ranks_.empty() ? GdnStateDtype::F32 : ranks_[0]->gdn_state_dtype(); }
    void set_kv_evict_callback(std::function<bool()> cb) {
        for (auto& rk : ranks_) rk->set_kv_evict_callback(cb);
    }
    size_t reclaim_slot_kv(int slot_id) {
        size_t freed = 0;
        for (auto& rk : ranks_) freed += rk->reclaim_slot_kv(slot_id);
        return freed;
    }
    int slot_mapped_kv_tokens(int slot_id) const {
        return ranks_.empty() ? max_seq_ : ranks_[0]->slot_mapped_kv_tokens(slot_id);
    }
    int kv_pool_capacity_tokens() const {
        int m = max_seq_;
        for (const auto& rk : ranks_) m = std::min(m, rk->kv_pool_capacity_tokens());
        return m;
    }
    int kv_pool_free_tokens() const {
        if (!kv_unified()) return -1;
        int m = max_seq_;
        for (const auto& rk : ranks_) {
            const int f = rk->kv_pool_free_tokens();
            if (f < 0) return -1;
            m = std::min(m, f);
        }
        return m;
    }
    KvAdmitVerdict kv_pool_admit(std::span<const KvSlotTarget> active, const KvSlotTarget& incoming) const {
        KvAdmitVerdict v;
        for (size_t r = 0; r < ranks_.size(); ++r) {
            const KvAdmitVerdict rv = ranks_[r]->kv_pool_admit(active, incoming);
            v = r == 0 ? rv : kv_admit_worse(v, rv);
        }
        return v;
    }
    KvAdmitVerdict kv_pool_alone(int tokens) const {
        KvAdmitVerdict v;
        for (size_t r = 0; r < ranks_.size(); ++r) v = r == 0 ? ranks_[r]->kv_pool_alone(tokens) : kv_admit_worse(v, ranks_[r]->kv_pool_alone(tokens));
        return v;
    }
    size_t kv_pool_chunk_bytes() const { return ranks_.empty() ? 0 : ranks_[0]->kv_pool_chunk_bytes(); }
    void copy_slot_mtp_h(int, int) {}
    void forward_slots_batch(const int* slot_ids, const int* tok_ids, const int* positions, int M,
                             int* out_next_tokens, bool compute_topk = true, bool verify = false);
    bool has_tree_verify() const { return false; }
    void set_tree_verify(bool) {}
    void promote_tree_fork(int, int, int) {}
    void forward_batch(const int* tok_ids, const int* positions, int M, int* out_next_tokens,
                       bool compute_lm_head = true, float* dump_last_logits = nullptr, bool is_verify = false,
                       bool compute_topk = true);
    void prefill_chunk_layer_slice(const int* tok_ids, const int* positions, int M,
                                   int layer_start, int layer_stop,
                                   int* out_next_tokens, bool compute_lm_head = true,
                                   float* dump_last_logits = nullptr,
                                   bool compute_topk = true) {
        if (layer_start == 0 && layer_stop == cfg_.num_layers) {
            forward_batch(tok_ids, positions, M, out_next_tokens, compute_lm_head, dump_last_logits, false, compute_topk);
            return;
        }
        throw std::runtime_error("Fail-closed: prefill_chunk_layer_slice is not supported with --ep 2");
    }
    void abort_prefill_layer_slice() noexcept {}
    bool can_layer_major_prefill() const { return false; }
    void set_next_prefill_hint(const int*, int, int, int) {}
    int forward_prefill_layer_major(const int*, int, int, int, int*, bool, float*, bool = false,
                                    const std::function<bool()>& = nullptr, bool = false,
                                    const std::function<bool(int)>& = {}) { return 0; }
    void commit_verify(const int* tok_ids, int pos0, int n_commit, bool defer = false, int verify_row = 0);
    void commit_verify_batch(const Qwen4Engine::CommitSlot*, int, bool = false) {
        throw std::runtime_error("Fail-closed: batched commit_verify_batch is not supported with --ep 2");
    }
    void drain_deferred() {}
    bool kv_asym() const { return ranks_.front()->kv_asym(); }
    bool mtp_batch_draft_enabled() const { return false; }
    int mtp_batch_host_stride() const { return cfg_.vocab_size; }
    int mtp_draft_vocab() const { return (cfg_.has_mtp && !ranks_.empty()) ? ranks_[0]->mtp_draft_vocab() : cfg_.vocab_size; }
    void mtp_forward(const int* tok_ids, const int* positions, int M, bool from_target_h,
                     int* out_next_tok, bool compute_lm_head = true, bool compute_topk = true);
    void mtp_forward_slots(const Qwen4Engine::MtpSlotRequest*, int, bool, int*, bool = true) {
        throw std::runtime_error("Fail-closed: batched MTP is not supported with --ep 2");
    }
    void read_topk_logits(int M, int K, float* out_vals, int* out_idxs) { ranks_[0]->read_topk_logits(M, K, out_vals, out_idxs); }
    int read_mtp_logits(float* dst, int rows = 1) {
        if (!cfg_.has_mtp) throw std::runtime_error("Fail-closed: MTP is not loaded on this --ep group");
        return ranks_[0]->read_mtp_logits(dst, rows);
    }
    void read_all_logits(float* dst, int rows) { ranks_[0]->read_all_logits(dst, rows); }
    void read_logits_row(int row, float* dst) { ranks_[0]->read_logits_row(row, dst); }
    bool zero_wait_device_ready() const noexcept {
        return !ranks_.empty() && ranks_[0] && ranks_[0]->d_logits_ != nullptr &&
               ranks_[0]->vocab_local_ == cfg_.vocab_size;
    }
    L0Runtime& zero_wait_l0() { return ranks_[0]->l0_; }
    ze_module_handle_t zero_wait_mod_ops() const { return ranks_[0]->mod_ops_; }
    ze_module_handle_t zero_wait_mod_ops_128() const { return ranks_[0]->mod_ops_128_; }
    const void* zero_wait_device_logits(int rows) const noexcept {
        if (!zero_wait_device_ready() || rows < 1 || rows > max_decode_batch_) return nullptr;
        if (last_was_mtp_ && ranks_[0]->mtp_draft_vocab() != cfg_.vocab_size) return nullptr;
        return ranks_[0]->d_logits_;
    }

private:
    struct PendingGroupSnap {
        bool active = false;
        Q4PrefixCache* cache = nullptr;
        std::vector<int32_t> tokens;
        bool include_mtp = false;
        int split_len = 0;
        std::vector<Qwen4ImageKey> images;
    } pending_group_snap_;
};

} // namespace xe2
