// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Native Muse Glimmer 1.5 (30B dense hybrid SWA-2048/Global-NoPE + gated attention + sandwich centered RMSNorm)
// Xe2 execution engine with native DFlash-2 assistant (--dflash), 1x GPU, --tp 2, and general N-stage --pp auto
// (2x/4x/8x GPUs), lineage prefix caching (ndiff = 0), GPU top-64 sampling, and [TS-MBU] profiling.

#include "dsv41_ep.hpp"
#include "exl3_dense_prefill_plan.hpp"
#include "l0_runtime.hpp"
#include "muse_glimmer_config.hpp"
#include "muse_glimmer_vision.hpp"
#include "muse_ram_cache.hpp"
#include "muse_tree_spec.hpp"
#include "sampler.hpp"
#include "spec_adaptive_backoff.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace xe2 {

// An EXL3 prefill may share the projection GEMMs only when all spans
// would choose the same precision on their own. Keep both Xe2 INT8
// thresholds so TP stages with different core counts agree as well.
constexpr bool muse_exl3_prefill_compatible(int first, int next, int joined, bool tp2 = false) noexcept {
    // Decode uses the same tiled path through 16 rows. Do not mix it with
    // prefill or cross the split-KV (32) and quad projection (64) cutoffs.
    if (first <= 64 || next <= 64) return joined <= 16;
    // With TP2, the sliced P2P path can quantize once per row while
    // the fallback uses groups of 128. Preserve eligibility for each
    // constituent, including when two unsliced spans would form a slice.
    if (tp2) {
        const bool sliced = exl3_dp_choose_tp_slices(first) > 1;
        if ((exl3_dp_choose_tp_slices(next) > 1) != sliced ||
            (exl3_dp_choose_tp_slices(joined) > 1) != sliced) return false;
    }
    return (first < kExl3DpMinRowsInt8Small) == (next < kExl3DpMinRowsInt8Small) &&
           (first < kExl3DpMinRowsInt8) == (next < kExl3DpMinRowsInt8) &&
           (first < kExl3DpMinRowsFp16) == (next < kExl3DpMinRowsFp16);
}

enum class MuseKvQuant {
    BF16 = 0,
    Q4 = 1, // QAT fractional_q4 (group_size=32) on global attention layers; SWA layers stay BF16
};

struct MuseGlimmerOptions {
    std::string kernel_dir = "kernels";
    int device = 0;
    int max_seq_len = 32768;
    MuseKvQuant kv_quant = MuseKvQuant::BF16;
    int layer_begin = 0;
    int layer_end = -1; // half-open layer range [layer_begin, layer_end); -1 = all layers
    int tp_size = 1;
    int tp_rank = 0;
    Dsv41EpPeer* tp_peer = nullptr;
    std::string dflash_dir; // optional path to Muse DFlash-2 assistant directory
    int dflash_k = 15;      // default K=15 (block_size=16)
    bool dflash_int4 = false; // load-time RTN INT4 (fractional_q4 gs=256) for BF16 DFlash-2 drafters
    bool verbose = false;
    int batch_slots = 1; // opt-in single-GPU continuous batching (2..32 slots across INT4 & EXL3)
};

struct MuseGlimmerStageState {
    int start_pos = 0;
    std::vector<uint16_t> hidden;      // [M, H] BF16 fallback host relay
    uint16_t* hidden_pinned = nullptr; // optional pinned host input staging buffer
    uint16_t* out_hidden_pinned = nullptr; // optional separate pinned output buffer (N-stage wave PP prefill)
    size_t hidden_pinned_elems = 0;
    bool via_p2p = false;
    bool allow_p2p = true;
    int p2p_slot = 0; // double-buffered PP P2P slot (0 or 1)
    // Optional target tap capture across multi-stage PP (pair of (layer_id, [M, H] BF16)).
    std::vector<std::pair<int, std::vector<uint16_t>>> taps_host;
};

// Exact GPU top-K readback row for fast zero-full-vocab-D2H sampling (greedy, top_k <= 64, or min_p certificate).
struct MuseGlimmerTopKRow {
    static constexpr int kShardK = 64;
    static constexpr int kMaxCand = 128; // 64 on 1 GPU, 128 on TP=2 (two 64-element shards)
    float val[kMaxCand] = {};
    int idx[kMaxCand] = {};
    int count = 0;
    float tail_bound = -1e38f;
};

// Result of one DFlash-2 speculative verification round (with clamp_spec_accepted_tokens + SpecAdaptiveBackoff).
class MuseSpecPolicy; // src/muse_spec_policy.hpp

struct MuseSpecStepResult {
    int drafted = 0;
    int accepted = 0;
    int bonus = 0;
    int n_commit = 0;
    bool used_draft = false;
    bool copied = false;      // the drafts are a context copy, no DFlash-2 pass ran
    std::vector<int> emitted; // accepted draft tokens + bonus (clamped at EOS/max_tokens)
};

class MuseGlimmerModel {
public:
    static constexpr int kMaxVerify = 32;
    static constexpr int kMaxPrefill = 8192;

    MuseGlimmerModel(const std::string& model_dir, const MuseGlimmerOptions& opt);
    MuseGlimmerModel(L0Runtime& rt, const std::string& model_dir, const MuseGlimmerOptions& opt);
    ~MuseGlimmerModel();
    MuseGlimmerModel(const MuseGlimmerModel&) = delete;
    MuseGlimmerModel& operator=(const MuseGlimmerModel&) = delete;

    // One entry per independent sequence.
    struct Span { int slot, position, rows; };
    struct PrefillSpanReq {
        Span span;
        int total = 0;
        bool capture_dflash_full = false;
        int dflash_target_pos = -1;
    };
    void layout(std::vector<Span> spans);
    struct Proposal {
        Span span; // anchor plus masks
        int anchor;
        const SamplingParams* sampling;
        Sampler* sampler;
        std::vector<int32_t>* drafts;
        std::vector<std::vector<int>>* ids;
        std::vector<std::vector<float>>* probs;
        // XE_MUSE_ADAPTIVE_K: optional out-param. When non-null, the selector walk
        // writes top_prob_t1 of each step's scored row here (one entry per draft,
        // length = span.rows - 1). This is the drafter's own confidence in each
        // step and is the input to the adaptive-K stopping rule. Null = disabled.
        std::vector<float>* conf;
    };
    void propose_batch(const std::vector<Proposal>& jobs);
    // Each count commits a prefix of the corresponding most recent target span.
    void commit_batch(const std::vector<int>& counts);
    void prefill_batch(Span span, const std::vector<int32_t>& tokens, int prompt_size,
                       std::vector<MuseGlimmerTopKRow>& rows,
                       const MuseGlimmerVisionContext* vision = nullptr,
                       bool capture_dflash_full = false,
                       int dflash_target_pos = -1);
    void validate_prefill_batch(Span span, const std::vector<int32_t>& tokens, int prompt_size) const;
    void finish_prefill_batch(Span span, int prompt_size, bool capture_dflash_full = false, int dflash_target_pos = -1);
    void validate_prefill_batch_multi(const std::vector<PrefillSpanReq>& reqs, const std::vector<int32_t>& ids) const;
    void forward_prefill_multi(const std::vector<PrefillSpanReq>& reqs, const std::vector<int32_t>& ids,
                               std::vector<MuseGlimmerTopKRow>& fin_rows, std::vector<int>& fin_indices);
    void finish_prefill_batch_multi(const std::vector<PrefillSpanReq>& reqs);
    void prefill_batch_multi(const std::vector<PrefillSpanReq>& reqs, const std::vector<int32_t>& ids,
                             std::vector<MuseGlimmerTopKRow>& fin_rows, std::vector<int>& fin_indices);
    void sync_device();
    int validate_propose_batch(const std::vector<Proposal>& jobs) const;
    void propose_batch_shard(const std::vector<Proposal>& jobs, int total_rows,
                             std::vector<MuseGlimmerTopKRow>& out_unary,
                             std::vector<uint16_t>& out_sel_h);
    void finish_batch_selector(const std::vector<Proposal>& jobs,
                               const std::vector<MuseGlimmerTopKRow>& merged_unary,
                               const std::vector<uint16_t>& sel_h);
    void set_slot_position(int slot, int pos);
    int dflash_sliding_window() const;
    size_t estimate_slot_rank_bytes(int len) const;
    MuseRankSlotSnap capture_slot_rank(int slot, int len,
                                       const MuseRankSlotSnap* donor = nullptr,
                                       int donor_common = 0,
                                       uint64_t* out_d2h_bytes = nullptr);
    bool restore_slot_rank(int slot, const MuseRankSlotSnap& snap, int restore_len,
                           int skip_global_prefix = 0,
                           uint64_t* out_h2d_bytes = nullptr,
                           std::string* out_why = nullptr);
    int chunk_limit() const;
    int slot_pos(int slot) const;
    void reset_slot_kv(int slot);

    // Single-active-slot turbo API for batched models (slots >= 1, non-ZC):
    // unlocks per-slot L0 recorded graphs, DFlash-2 tree verify, and async post-verify commit.
    bool can_spec_tree() const;
    void dflash_propose_shard_slot(int slot, int anchor_tok, int anchor_pos, int k_depth,
                                   std::vector<MuseGlimmerTopKRow>& out_unary_shards,
                                   std::vector<uint16_t>& out_sel_h);
    int dflash_propose_tree_slot(int slot, int anchor_tok, int anchor_pos, int k_depth, int tree_width,
                                 const SamplingParams& sp, float tree_temp, bool use_tree_noise,
                                 uint64_t seed_key, MuseTreePlan& out_plan, float tree_slope = 0.0f);
    void forward_topk_tree_slot(int slot, const MuseTreePlan& plan, int start_pos,
                                std::vector<MuseGlimmerTopKRow>& out_rows);
    void forward_argmax_tree_slot(int slot, const MuseTreePlan& plan, int start_pos,
                                  std::vector<int>& out_toks, std::vector<float>* out_vals = nullptr);
    void forward_topk_slot(int slot, const std::vector<int32_t>& tokens, int start_pos,
                           bool all_rows, std::vector<MuseGlimmerTopKRow>& out_rows);
    void post_verify_commit_slot(int slot, int pos0, const int32_t* path_nodes, int n_commit, bool do_compact);

    // Zero-copy shared-prefix paged global KV (opt-in XE_MUSE_KV_ZEROCOPY=1).
    bool kv_zc_enabled() const;
    size_t zc_try_attach_prefix(int slot, const std::vector<int32_t>& prompt_tokens, int sys_prefix_tokens = 0);
    void zc_publish_prefix(int slot, const std::vector<int32_t>& prompt_tokens, int full_end_tokens);
    void zc_prepare_slot_write(int slot, int start_pos, int end_pos);
    void zc_release_slot(int slot);
    uint64_t zc_cache_bytes() const;
    void zc_log_stats(const char* tag) const;

    // Core execution entry points
    int forward(const std::vector<int32_t>& tokens, int start_pos, std::vector<float>* logits,
                bool all_logits = false, bool skip_logits = false,
                const MuseGlimmerVisionContext* vision = nullptr);
    int forward_stage(const std::vector<int32_t>& tokens, int start_pos, MuseGlimmerStageState* io,
                      std::vector<float>* logits, bool all_logits = false, bool skip_logits = false,
                      const std::function<bool()>* abort_fn = nullptr,
                      const MuseGlimmerVisionContext* vision = nullptr);
    void forward_argmax_rows(const std::vector<int32_t>& tokens, int start_pos, MuseGlimmerStageState* io,
                             std::vector<int>& out_toks, std::vector<float>* out_vals = nullptr);
    void forward_topk(const std::vector<int32_t>& tokens, int start_pos, MuseGlimmerStageState* io,
                      bool all_rows, std::vector<MuseGlimmerTopKRow>& out_rows,
                      const MuseGlimmerVisionContext* vision = nullptr);
    void forward_topk_tree(const MuseTreePlan& plan, int start_pos, MuseGlimmerStageState* io,
                           std::vector<MuseGlimmerTopKRow>& out_rows);
    void forward_argmax_tree(const MuseTreePlan& plan, int start_pos, MuseGlimmerStageState* io,
                             std::vector<int>& out_toks, std::vector<float>* out_vals = nullptr);
    void compact_kv_tree(int pos0, const int32_t* path_nodes, int n_commit);
    void read_last_logits_row(int row, float* dst_shard);

    // Engine interface convenience helpers (decode_step / decode_verify_block / reset_kv / rollback_kv)
    int decode_step(int32_t tok, int pos, std::vector<float>* logits = nullptr);
    void decode_verify_block(const std::vector<int32_t>& tokens, int start_pos,
                             std::vector<int>& out_argmax, std::vector<float>* all_logits = nullptr);

    // Compact host-RAM lineage prefix checkpoint:
    // Global KV layers stay resident in VRAM at 0..cur_pos-1 along token lineage;
    // only the bounded SWA-2048 ring buffers (and DFlash-2 SWA context rings if attached) are snapshotted.
    struct StagePrefixSnap {
        int lb = 0, le = 0;
        bool has_dflash = false;
        int cur_pos = 0;
        struct SwaRingSnap {
            int layer_idx = 0;
            int valid_rows = 0; // min(cur_pos, ring_cap)
            std::vector<uint8_t> k_ring;
            std::vector<uint8_t> v_ring;
        };
        std::vector<SwaRingSnap> swa_rings;
        std::vector<SwaRingSnap> df_rings;
        int df_ctx_pos = 0;
        // TP2 only: rank 1's own snapshot (its KV shards differ from rank 0's).
        // Present iff this snap was captured by MuseGlimmerPipeline in TP2 mode;
        // restore must use it for stages_[1], never rank 0's rings. A vector (not
        // unique_ptr) keeps StagePrefixSnap copyable for the prefix cache.
        std::vector<StagePrefixSnap> peer;
        uint64_t bytes() const {
            uint64_t b = 0;
            for (const auto& s : swa_rings) b += s.k_ring.size() + s.v_ring.size();
            for (const auto& s : df_rings) b += s.k_ring.size() + s.v_ring.size();
            for (const auto& p : peer) b += p.bytes();
            return b;
        }
    };

    // Rows [first, last) of every global-KV layer in host RAM (single slot; the SWA rings are in StagePrefixSnap).
    struct GlobalKvRows {
        int first = 0, last = 0;
        std::unique_ptr<uint8_t[]> data; // buffer after buffer in for_each_global_kv() order
    };
    uint64_t global_kv_row_bytes() const; // 0: this KV layout has no linear rows to copy
    GlobalKvRows read_global_kv_rows(int first, int last);
    void write_global_kv_rows(const GlobalKvRows& rows, int limit); // only rows below `limit`

    StagePrefixSnap capture_prefix_snapshot();
    void restore_prefix_snapshot(const StagePrefixSnap& snap);
    StagePrefixSnap capture_slot_prefix_snapshot(int slot);
    void restore_slot_prefix_snapshot(int slot, const StagePrefixSnap& snap);
    void rollback_kv(int keep_pos);
    void rollback(int keep_pos) { rollback_kv(keep_pos); }
    void reset_kv();
    void reset() { reset_kv(); }

    // Native DFlash-2 assistant API (attached on last stage / 1x GPU / TP2 ranks)
    bool has_dflash() const;
    int dflash_max_k() const;
    int dflash_block_size() const;
    void dflash_reset();
    void dflash_observe_tokens(const int32_t* ids, int n);
    void dflash_ingest_last(int pos0, int n_rows, int row_offset = 0);
    void dflash_ingest_tree_path(int pos0, const int32_t* path_nodes, int n_commit);
    void post_verify_commit(int pos0, const int32_t* path_nodes, int n_commit, bool do_compact);
    void dflash_ingest_host_taps(int pos0, int n_rows,
                                 const std::vector<std::pair<int, std::vector<uint16_t>>>& taps_host,
                                 int row_offset = 0);
    // Proposes K draft tokens after anchor_tok at anchor_pos.
    // On TP=2, both ranks call dflash_propose_shard() in parallel and the pipeline merges top-K unary candidates
    // before running the candidate selector walk via dflash_finish_selector().
    int dflash_propose(int anchor_tok, int anchor_pos, int k, std::vector<int32_t>& out_drafts,
                       const SamplingParams* sp = nullptr, Sampler* sampler = nullptr,
                       std::vector<std::vector<int>>* out_q_ids = nullptr,
                       std::vector<std::vector<float>>* out_q_probs = nullptr,
                       std::vector<float>* out_conf = nullptr);
    void dflash_propose_shard(int anchor_tok, int anchor_pos, int k,
                              std::vector<MuseGlimmerTopKRow>& out_unary_shards,
                              std::vector<uint16_t>& out_mask_hidden);
    int dflash_finish_selector(int anchor_tok, int k,
                               const std::vector<MuseGlimmerTopKRow>& merged_unary,
                               const std::vector<uint16_t>& mask_hidden,
                               std::vector<int32_t>& out_drafts,
                               const SamplingParams* sp = nullptr, Sampler* sampler = nullptr,
                               std::vector<std::vector<int>>* out_q_ids = nullptr,
                               std::vector<std::vector<float>>* out_q_probs = nullptr,
                       std::vector<float>* out_conf = nullptr);
    int dflash_finish_tree(int anchor_tok, int anchor_pos, int k_depth, int tree_width,
                           const std::vector<MuseGlimmerTopKRow>& merged_unary,
                           const std::vector<uint16_t>& mask_hidden,
                           const SamplingParams& sp, float tree_temp, bool use_tree_noise,
                           uint64_t seed_key, MuseTreePlan& out_plan, float tree_slope = 0.0f);
    int dflash_propose_tree(int anchor_tok, int anchor_pos, int k_depth, int tree_width,
                            const SamplingParams& sp, float tree_temp, bool use_tree_noise,
                            uint64_t seed_key, MuseTreePlan& out_plan, float tree_slope = 0.0f);
    std::string dflash_stats() const;

    // Multi-GPU PP/TP linking (2 double-buffered P2P slots for async pipelined prefill + decode)
    void link_producer(MuseGlimmerModel* next, ze_event_handle_t ready, ze_event_handle_t free_ev) {
        link_producer_slot(0, next, ready, free_ev);
    }
    void link_consumer(const L0Runtime* peer, ze_event_handle_t ready, ze_event_handle_t free_ev) {
        link_consumer_slot(0, peer, ready, free_ev);
    }
    void link_producer_slot(int slot, MuseGlimmerModel* next, ze_event_handle_t ready, ze_event_handle_t free_ev);
    void link_consumer_slot(int slot, const L0Runtime* peer, ze_event_handle_t ready, ze_event_handle_t free_ev);
    bool ensure_link_inbox(size_t bytes);
    void link_reset();
    bool link_inbox_ready(size_t bytes, int slot = 0) const;
    void link_tp_peers();
    bool tp2() const { return opt_.tp_size > 1; }
    float last_argmax_val() const;
    int vocab_shard_offset() const;
    int vocab_shard_size() const;

    const MuseGlimmerConfig& config() const { return cfg_; }
    int max_seq_len() const { return opt_.max_seq_len; }
    int layer_begin() const { return lb_; }
    int layer_end() const { return le_; }
    bool is_last_stage() const { return le_ == cfg_.num_hidden_layers; }
    std::string describe() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    L0Runtime* rt_ = nullptr;
    std::unique_ptr<L0Runtime> owned_rt_;
    MuseGlimmerConfig cfg_;
    MuseGlimmerOptions opt_;
    int lb_ = 0, le_ = 0;
};

struct MuseGlimmerPipelineOptions {
    int pp = 1; // 1, 2, 4, 8, or 0 = auto across available GPUs
    int tp = 1; // 1 or 2 (--tp 2 across 2 GPUs)
    std::vector<int> devices;
    bool force_spirv = false;
    MuseGlimmerOptions model;
};

class MuseGlimmerTpWorkers;
class MuseGlimmerPpWorkers;

class MuseGlimmerPipeline {
public:
    explicit MuseGlimmerPipeline(const std::string& model_dir, const MuseGlimmerPipelineOptions& opt);
    ~MuseGlimmerPipeline();
    MuseGlimmerPipeline(const MuseGlimmerPipeline&) = delete;
    MuseGlimmerPipeline& operator=(const MuseGlimmerPipeline&) = delete;

    struct PrefixSnap {
        bool has_dflash = false;
        std::vector<MuseGlimmerModel::StagePrefixSnap> stages;
        uint64_t bytes() const {
            uint64_t b = 0;
            for (const auto& s : stages) b += s.bytes();
            return b;
        }
    };

    int prefill(const std::vector<int32_t>& prompt, int chunk = 0, std::vector<float>* logits = nullptr,
                bool capture_dflash = false, const std::function<bool()>& abort_fn = {},
                const MuseGlimmerVisionContext* vision = nullptr);
    int prefill_from(std::span<const int32_t> prompt, int start_pos, int chunk = 0,
                     std::vector<float>* logits = nullptr, bool capture_dflash = false,
                     const std::function<bool()>& abort_fn = {}, bool skip_output = false,
                     const MuseGlimmerVisionContext* vision = nullptr,
                     const std::function<bool(int)>& on_progress = {});
    PrefixSnap capture_prefix_snapshot();
    void restore_prefix_snapshot(const PrefixSnap& snap);

    int forward(const std::vector<int32_t>& tokens, int pos, std::vector<float>* logits = nullptr,
                bool all_logits = false, bool skip_logits = false,
                const MuseGlimmerVisionContext* vision = nullptr);
    int decode_step(int32_t tok, int pos, std::vector<float>* logits = nullptr);
    void decode_verify_block(const std::vector<int32_t>& tokens, int pos,
                             std::vector<int>& out_argmax, std::vector<float>* all_logits = nullptr);
    void forward_argmax_rows(const std::vector<int32_t>& tokens, int pos, std::vector<int>& out_toks);
    void forward_topk(const std::vector<int32_t>& tokens, int pos, bool all_rows,
                      std::vector<MuseGlimmerTopKRow>& out_rows,
                      const MuseGlimmerVisionContext* vision = nullptr);
    // muse_batch::run Device interface (1x GPU 2..32 slots or TP=2 2..16 slots)
    using Span = MuseGlimmerModel::Span;
    using PrefillSpanReq = MuseGlimmerModel::PrefillSpanReq;
    using Proposal = MuseGlimmerModel::Proposal;
    int chunk_limit() const;
    int slot_pos(int slot) const;
    void reset_slot_kv(int slot);
    bool kv_zc_enabled() const;
    size_t zc_try_attach_prefix(int slot, const std::vector<int32_t>& prompt_tokens, int sys_prefix_tokens = 0);
    void zc_publish_prefix(int slot, const std::vector<int32_t>& prompt_tokens, int full_end_tokens);
    void zc_prepare_slot_write(int slot, int start_pos, int end_pos);
    void zc_release_slot(int slot);
    uint64_t zc_cache_bytes() const;
    void zc_log_stats(const char* tag) const;
    MuseGlimmerModel::StagePrefixSnap capture_slot_prefix_snapshot(int slot);
    void restore_slot_prefix_snapshot(int slot, const MuseGlimmerModel::StagePrefixSnap& snap);
    void layout(std::vector<Span> spans);
    void prefill_batch(Span span, const std::vector<int32_t>& tokens, int prompt_size,
                       std::vector<MuseGlimmerTopKRow>& rows,
                       const MuseGlimmerVisionContext* vision = nullptr,
                       bool capture_dflash_full = false,
                       int dflash_target_pos = -1);
    void prefill_batch_multi(const std::vector<PrefillSpanReq>& reqs, const std::vector<int32_t>& ids,
                             std::vector<MuseGlimmerTopKRow>& fin_rows, std::vector<int>& fin_indices);
    void propose_batch(const std::vector<Proposal>& jobs);
    void commit_batch(const std::vector<int>& counts);
    bool can_spec_tree() const;
    int dflash_propose_tree_slot(int slot, int anchor_tok, int anchor_pos, int k_depth, int tree_width,
                                 const SamplingParams& sp, float tree_temp, bool use_tree_noise,
                                 uint64_t seed_key, MuseTreePlan& out_plan, float tree_slope = 0.0f);
    void forward_topk_tree_slot(int slot, const MuseTreePlan& plan, int start_pos,
                                std::vector<MuseGlimmerTopKRow>& out_rows);
    void forward_argmax_tree_slot(int slot, const MuseTreePlan& plan, int start_pos,
                                  std::vector<int>& out_toks);
    void forward_topk_slot(int slot, const std::vector<int32_t>& tokens, int start_pos,
                           bool all_rows, std::vector<MuseGlimmerTopKRow>& out_rows);
    void post_verify_commit_slot(int slot, int pos0, const int32_t* path_nodes, int n_commit, bool do_compact);
    void forward_topk(const std::vector<int32_t>& tokens, int pos, MuseGlimmerStageState* /*unused*/,
                      bool all_rows, std::vector<MuseGlimmerTopKRow>& out_rows,
                      const MuseGlimmerVisionContext* vision = nullptr) {
        forward_topk(tokens, pos, all_rows, out_rows, vision);
    }
    void set_slot_position(int slot, int pos);
    int dflash_sliding_window() const;
    size_t estimate_slot_snapshot_bytes(int len) const;
    std::shared_ptr<MuseSlotSnapshot> capture_slot_snapshot(
        int slot, int len,
        std::vector<int32_t> tokens,
        std::vector<MuseImageTag> image_tags,
        const MuseSlotSnapshot* donor = nullptr,
        int donor_common = 0,
        uint64_t* out_d2h_bytes = nullptr);
    bool restore_slot_snapshot(int slot, const MuseSlotSnapshot& snap,
                               int restore_len = -1,
                               int skip_global_prefix = 0,
                               uint64_t* out_h2d_bytes = nullptr,
                               std::string* out_why = nullptr);
    void forward_argmax_tree(const MuseTreePlan& plan, int pos, std::vector<int>& out_toks);
    void forward_topk_tree(const MuseTreePlan& plan, int pos, std::vector<MuseGlimmerTopKRow>& out_rows);
    void compact_kv_tree(int pos0, const int32_t* path_nodes, int n_commit);
    void read_last_logits_row(int row, std::vector<float>& out_row);
    void rollback_kv(int keep_pos);
    void rollback(int keep_pos) { rollback_kv(keep_pos); }
    void reset_kv();
    void reset() { reset_kv(); }

    // DFlash-2 speculative helpers
    bool has_dflash() const;
    int dflash_max_k() const;
    void dflash_ingest_committed(int pos0, int n_rows, int row_offset = 0);
    void dflash_ingest_tree_path(int pos0, const int32_t* path_nodes, int n_commit);
    void post_verify_commit(int pos0, const int32_t* path_nodes, int n_commit, bool do_compact);
    int dflash_propose(int anchor_tok, int anchor_pos, int k, std::vector<int32_t>& out_drafts,
                       const SamplingParams* sp = nullptr, Sampler* sampler = nullptr,
                       std::vector<std::vector<int>>* out_q_ids = nullptr,
                       std::vector<std::vector<float>>* out_q_probs = nullptr,
                       std::vector<float>* out_conf = nullptr);
    int dflash_propose_tree(int anchor_tok, int anchor_pos, int k_depth, int tree_width,
                            const SamplingParams& sp, float tree_temp, bool use_tree_noise,
                            uint64_t seed_key, MuseTreePlan& out_plan, float tree_slope = 0.0f);

    // Self-contained speculative decode round with SpecAdaptiveBackoff + clamp_spec_accepted_tokens.
    MuseSpecStepResult dflash_spec_step(int anchor_tok, int anchor_pos, int k_cap,
                                        int emitted_so_far, int max_tokens,
                                        bool stop_on_eos, const std::set<int>& eos_ids,
                                        const SamplingParams& sp, Sampler& sampler,
                                        SpecAdaptiveBackoff& backoff, MuseSpecPolicy* policy = nullptr);

    const MuseGlimmerConfig& config() const;
    L0Runtime& primary_runtime() { return *runtimes_.at(0); }
    uint64_t allocated_vram_bytes() const {
        uint64_t sum = 0;
        for (const auto& rt : runtimes_) {
            if (rt) sum += rt->alloc_device_bytes_.load(std::memory_order_relaxed);
        }
        return sum;
    }
    int max_seq_len() const;
    MuseGlimmerModel& batch_model() {
        if (stages_.size() != 1 || (!tp_mode_ && opt_.model.batch_slots < 2))
            throw std::logic_error("Muse batching requires a single GPU or TP2 with multiple slots");
        return *stages_.front();
    }
    MuseGlimmerModel* single_model() { return (stages_.size() == 1 && !tp_mode_) ? stages_.front().get() : nullptr; }
    // MUSE_TP2_BATCH: TP2 multi-slot batch facade. Under --tp 2 the pipeline itself
    // acts as the muse_batch::run Device: every batch call fans out to both ranks
    // via tp_parallel and merges per-rank top-64 shards (merge_tp2_topk_row).
    // Single-GPU paths forward straight to the owning stage.
    void layout(std::vector<MuseGlimmerModel::Span> spans);
    void propose_batch(const std::vector<MuseGlimmerModel::Proposal>& jobs);
    void commit_batch(const std::vector<int>& counts);
    void prefill_batch(MuseGlimmerModel::Span span, const std::vector<int32_t>& tokens, int prompt_size,
                       std::vector<MuseGlimmerTopKRow>& rows,
                       const MuseGlimmerVisionContext* vision = nullptr,
                       bool capture_dflash_full = false);
    int chunk_limit() const;
    int slot_pos(int slot) const;
    void reset_slot_kv(int slot);
    bool kv_zc_enabled() const;
    // zc_* exist on the facade so the scheduler's unguarded zc_release_slot call
    // compiles for this Device (kv_zc_enabled() is false under TP2, so they no-op).
    void zc_release_slot(int slot);
    MuseGlimmerModel::StagePrefixSnap capture_slot_prefix_snapshot(int slot);
    void restore_slot_prefix_snapshot(int slot, const MuseGlimmerModel::StagePrefixSnap& snap);
    // Batch-shaped verify forward (the scheduler's decode loop calls this exact
    // overload with a null StageState; the serial pipeline's 4-arg forward_topk
    // does not match). Fans out to both ranks under TP2 and merges top-k shards.
    void forward_topk(const std::vector<int32_t>& tokens, int start_pos,
                      MuseGlimmerStageState* io, bool all_rows,
                      std::vector<MuseGlimmerTopKRow>& out_rows,
                      const MuseGlimmerVisionContext* vision = nullptr);
    int num_stages() const { return (int)stages_.size(); }
    bool tp2() const { return tp_mode_; }
    std::string describe() const;
    std::string dflash_stats() const;

private:
    void tp_parallel(std::function<void()> rank0_job, std::function<void()> rank1_job);
    void ensure_decode_pinned(size_t elems, size_t n_bufs = 2);
    void release_pinned();
    bool setup_link();

    std::vector<std::unique_ptr<L0Runtime>> runtimes_;
    std::vector<std::unique_ptr<MuseGlimmerModel>> stages_;
    MuseGlimmerPipelineOptions opt_;
    std::vector<void*> decode_pinned_;
    size_t decode_pinned_elems_ = 0;
    std::vector<ze_event_pool_handle_t> link_pools_;
    std::vector<ze_event_handle_t> link_ready_evs_;
    std::vector<ze_event_handle_t> link_free_evs_;
    std::vector<uint8_t> link_p2p_;
    bool peer_p2p_ = false;
    bool tp_mode_ = false;
    Dsv41EpPeer tp_peer_;
    std::unique_ptr<MuseGlimmerTpWorkers> tp_workers_;
    std::unique_ptr<MuseGlimmerPpWorkers> pp_workers_;
    std::vector<std::pair<int, std::vector<uint16_t>>> last_pp_taps_;
};

} // namespace xe2
