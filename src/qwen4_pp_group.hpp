// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Pipeline-parallel group declaration. This header is included at the end of qwen4_model.hpp because Qwen4Config
// and Qwen4Engine are defined there; keeping the PP surface separate contains the size of the main engine header.
#include "qwen4_model.hpp"
#include "qwen4_pp_pipe.hpp"
#include "qwen4_pp_replay.hpp"

#include <unordered_map>

namespace xe2 {

class Qwen4PPGroup {
public:
    std::vector<std::unique_ptr<L0Runtime>> l0s_;
    std::vector<std::unique_ptr<Qwen4Engine>> ranks_;   // one engine per stage; the name keeps template parity with Qwen4TPGroup
    Qwen4Config cfg_;
    int pp_size_ = 1;
    int tp_size_ = 1;
    int max_seq_ = 32768;
    int max_decode_batch_ = 8;
    bool use_graph_replay_ = true;                      // resident M=1 decode stages replay recorded command lists
    bool peer_p2p_ = false;
    bool last_was_mtp_ = false;
    std::vector<int> bounds_;                           // pp_size_ + 1 layer boundaries, bounds_[0] = 0, bounds_.back() = num_layers
    void* h_hop_ = nullptr;                             // pinned host bounce buffer for the no-P2P hop
    std::vector<void*> d_pp_hop_;                       // [2 * (pp_size - 1)] double-buffered P2P hop slots (on src stage)
    std::vector<void*> h_pp_hop_;                       // [2 * (pp_size - 1)] double-buffered pinned host hop slots (!peer_p2p_)
    size_t pp_hop_bytes_ = 0;
    uint64_t hop_count_ = 0;
    struct PendingGroupSnap {
        bool active = false;
        Q4PrefixCache* cache = nullptr;
        std::vector<int32_t> tokens;
        bool include_mtp = false;
        int split_len = 0;
        std::vector<Qwen4ImageKey> images;
    } pending_group_snap_;
    double hop_ms_total_ = 0.0;                         // XE_PP_HOP_STATS=1 only (adds a sync per hop)

    struct CachedPPReplayGraph {
        ze_command_list_handle_t commands = nullptr;
        uint64_t last_submission = 0;
        int stage = 0;
    };
    // One command list per stage and frozen decode shape. Entries are independent because each list owns the wait,
    // boundary copy and signal for that stage; replay submission walks stages in order.
    std::unordered_map<Q4PPReplayKey, CachedPPReplayGraph, Q4PPReplayKeyHash> pp_replay_graphs_;
    // Natural per-engine replay capability captured before the group pins high-level engine operations to immediate
    // mode. PP replay itself records enqueue_step_body directly; this bit only vetoes engines that construction
    // already proved host-dependent (profiling, host expert collection, missing device kernels, ...).
    std::vector<bool> pp_engine_graph_capable_;
    ze_event_pool_handle_t pp_replay_event_pool_ = nullptr;
    std::vector<ze_event_handle_t> pp_replay_events_;   // [pp_size - 1], boundary s is signaled by stage s
    bool pp_replay_events_ready_ = false;

    // `split` holds the first layer of stages 1..pp-1 (--pp-split); empty picks the split that balances resident bytes.
    // `moe_cache` applies to every stage (its slot sizing and host budget are divided per stage).
    Qwen4PPGroup(const std::vector<int>& device_indices, bool force_spirv, const std::string& kernel_dir,
                 const std::string& model_dir, const std::string& ngram_path, int max_seq, int max_batch, Q4KvLayout kv_layout,
                 const std::vector<int>& split, const MoeCacheOptions& moe_cache,
                 bool kv_unified = false, size_t kv_pool_bytes = 0,
                 int max_decode_batch = 8);
    ~Qwen4PPGroup();

    // Hop timing: copies M rows of hc state stage 0 -> 1 `iters` times, each followed by a sync; microseconds.
    void bench_hop(int M, int iters, double& mean_us, double& min_us);
    void hop(int from_stage, int M);
    void ensure_pp_pipe_hops(size_t bytes);
    void free_pp_pipe_hops() noexcept;
    bool can_pp_prefill_pipe(int n_chunks) const;
    // Returns tokens processed (>0), 0 if ineligible (caller falls back to serial forward_batch), or -1 if aborted.
    int forward_prefill_pp_pipe(const int* tok_ids, int pos0, int n_tokens, int chunk_size,
                                int* out_next_token, bool compute_lm_head,
                                float* dump_last_logits = nullptr, bool compute_topk = true,
                                const std::function<bool()>& abort_probe = nullptr,
                                bool feed_mtp = false,
                                const std::function<bool(int)>& on_progress = {});

    void init_pp_replay_events() noexcept;
    void reset_pp_replay_events();
    void clear_pp_replay_graphs() noexcept;
    void destroy_pp_replay_events() noexcept;
    bool pp_replay_step_eligible(int stage, int M, bool is_verify, bool has_dump_logits) const;
    ze_command_list_handle_t get_or_record_pp_m1_graph(int stage, int bucket, bool compute_lm_head, bool compute_topk);
    void set_use_graph_replay(bool v);
    void warmup_graphs(int max_verify_m, bool include_topk);
    void check_tp_errors() {}
    void attach_loop_adapter(const std::string&, const std::string&, int) {
        throw std::runtime_error("Fail-closed: --loop cannot combine with --pp");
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
    // Every rank maps its own copy of a slot's ranges, so a job must fit on each rank.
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
    void copy_slot_mtp_h(int slot_id, int n_rows) { if (cfg_.has_mtp && !ranks_.empty()) ranks_.back()->copy_slot_mtp_h(slot_id, n_rows); }
    void forward_slots_batch(const int* slot_ids, const int* tok_ids, const int* positions, int M,
                             int* out_next_tokens, bool compute_topk = true, bool verify = false);
    bool has_tree_verify() const { return false; }
    void set_tree_verify(bool) {}
    void promote_tree_fork(int, int, int) {}
    void forward_batch(const int* tok_ids, const int* positions, int M, int* out_next_tokens,
                       bool compute_lm_head = true, float* dump_last_logits = nullptr, bool is_verify = false,
                       bool compute_topk = true);
    void prefill_chunk_layer_slice(const int* tok_ids, const int* positions, int M, int layer_start, int layer_stop,
                                   int* out_next_tokens, bool compute_lm_head = true, float* dump_last_logits = nullptr, bool compute_topk = true) {
        if (layer_start == 0 && layer_stop == cfg_.num_layers) { forward_batch(tok_ids, positions, M, out_next_tokens, compute_lm_head, dump_last_logits, false, compute_topk); return; }
        throw std::runtime_error("Fail-closed: prefill_chunk_layer_slice is not supported with --pp");
    }
    void abort_prefill_layer_slice() noexcept {} bool can_layer_major_prefill() const { return false; }
    void set_next_prefill_hint(const int*, int, int, int) {} int forward_prefill_layer_major(const int*, int, int, int, int*, bool, float*, bool = false,
                                    const std::function<bool()>& = nullptr, bool = false,
                                    const std::function<bool(int)>& = {}) { return 0; }
    // Final-stage MTP runs on ranks_.back(); verify/commit span all stages. DFlash/SoloSpec require 1 engine.
    void commit_verify(const int* tok_ids, int pos0, int n_commit, bool defer = false, int verify_row = 0);
    void commit_verify_batch(const Qwen4Engine::CommitSlot*, int, bool = false) { throw std::runtime_error("Fail-closed: batched commit_verify_batch is not supported with --pp"); }
    void drain_deferred() {} bool kv_asym() const { return ranks_.front()->kv_asym(); } bool mtp_batch_draft_enabled() const { return false; }
    int mtp_draft_vocab() const { return (cfg_.has_mtp && !ranks_.empty()) ? ranks_.back()->mtp_draft_vocab() : cfg_.vocab_size; }
    void mtp_forward(const int* tok_ids, const int* positions, int M, bool from_target_h, int* out_next_tok, bool compute_lm_head = true, bool compute_topk = true);
    void mtp_forward_slots(const Qwen4Engine::MtpSlotRequest*, int, bool, int*, bool = true) { throw std::runtime_error("Fail-closed: batched MTP is not supported with --pp"); }
    void read_topk_logits(int M, int K, float* out_vals, int* out_idxs) { ranks_.back()->read_topk_logits(M, K, out_vals, out_idxs); }
    int read_mtp_logits(float* dst, int rows = 1) { if (!cfg_.has_mtp) throw std::runtime_error("Fail-closed: MTP is not loaded on this --pp group"); return ranks_.back()->read_mtp_logits(dst, rows); }
    void read_all_logits(float* dst, int rows) { ranks_.back()->read_all_logits(dst, rows); } void read_logits_row(int row, float* dst) { ranks_.back()->read_logits_row(row, dst); }
    bool zero_wait_device_ready() const noexcept {
        return !ranks_.empty() && ranks_.back() && ranks_.back()->d_logits_ != nullptr &&
               ranks_.back()->vocab_local_ == cfg_.vocab_size;
    }
    L0Runtime& zero_wait_l0() { return ranks_.back()->l0_; }
    ze_module_handle_t zero_wait_mod_ops() const { return ranks_.back()->mod_ops_; }
    ze_module_handle_t zero_wait_mod_ops_128() const { return ranks_.back()->mod_ops_128_; }
    const void* zero_wait_device_logits(int rows) const noexcept {
        if (!zero_wait_device_ready() || rows < 1 || rows > max_decode_batch_) return nullptr;
        if (last_was_mtp_ && ranks_.back()->mtp_draft_vocab() != cfg_.vocab_size) return nullptr;
        return ranks_.back()->d_logits_;
    }
};
} // namespace xe2
