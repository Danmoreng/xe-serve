// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Native Mistral 5 / NemoChonk (Nano 95B-A7B & Flash 422B-A24B) Xe2 execution engine.
// Supports single-GPU, multi-GPU --pp auto (with P2P hand-off), pure --ep 2 (concurrent 2-GPU
// routed-expert sharding over 768-dim latent AllReduce), 3-tier VRAM->RAM->O_DIRECT NVMe MoE
// streaming, built-in Depth-3 MoE MTP (ndiff = 0), and lineage prefix caching.

#include "dsv41_ep.hpp"
#include "l0_runtime.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_slot_rows.hpp"
#include "sampler.hpp"
#include "nc_dflash_tree.hpp"
#include "nc_dflash_prefix.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace xe2 {

inline constexpr int kNemoChonkMtpMaxK = 3;

// A run of consecutive prompt positions whose input embeddings come from `rows_bf16` ([count, dim] BF16,
// owned by the caller and alive until cleared) instead of tok_embeddings: Pixtral vision [IMG] rows.
struct NemoChonkEmbedSpan {
    int pos = 0;
    int count = 0;
    const uint16_t* rows_bf16 = nullptr;
};

struct NemoChonkOptions {
    std::string dflash2_dir;
    std::string kernel_dir = "kernels";
    int device = 0;
    int max_seq_len = 8192;
    int expert_vram_slots = 0;                 // 0 = auto-size (100% resident when free VRAM suffices)
    uint64_t expert_host_bytes = 16ULL << 30;  // warm pinned RAM tier when spilling experts
    bool host_tier_disabled = false;
    int block_begin = 0;
    int block_end = -1;                        // half-open block range [block_begin, block_end); -1 = all blocks
    uint64_t vram_reserve_bytes = 0;
    bool rollback = false;                     // allocate GDP/conv verify snapshots for rollback()
    int verify_rows = kNemoChonkMtpMaxK + 1;   // pending token plus proposal rows, at most 16
    int slots = 1;                             // independent sequences (KV, recurrent and MTP state each); see activate_slot()
    int prefill_chunk = 0;                     // --prefill-chunk the pipeline prefills with (sizes the slot-mode scratch)
    bool mtp_disable = false;                  // --no-mtp: skip loading built-in MTP block
    int tp_collective_i8 = -1;                 // --tp-collective-dtype: 1 int8, 0 bf16 (exact), -1 not given (int8)
    bool use_fp8_dense = true;                 // quantize qscale_weight BF16 linears to FP8 1x32 UE8M0 on load
    std::string moe_hot_profile;               // --moe-hot-profile: preload/save hottest VRAM+RAM experts (.nchp)
    bool verbose = false;
    int ep_size = 1;
    int ep_rank = 0;
    int tp_size = 1;
    int tp_rank = 0;
    Dsv41EpPeer* ep_peer = nullptr;
};

struct NemoChonkStageState {
    int start_pos = 0;
    std::vector<uint16_t> streams;             // [S, 3*dim] BF16 wide residual streams (fallback relay)
    uint16_t* streams_pinned = nullptr;        // optional pinned host input staging buffer
    uint16_t* out_streams_pinned = nullptr;    // optional separate pinned output buffer (for N-stage wave PP prefill)
    size_t streams_pinned_elems = 0;
    bool via_p2p = false;
    bool allow_p2p = true;
};

struct NemoChonkValidateReport {
    NemoChonkSchemaReport schema;
    std::string summary;
};

// Exact GPU top-K readback row for fast zero-full-vocab-D2H sampling (greedy, top_k <= 64, or min_p certificate).
// Every unreturned vocabulary logit is strictly <= tail_bound (max of shard kTopK-th logits).
// Next token of one sequence slot for a shared decode step. Several rows of one slot are its pending token and the drafts
// after it: consecutive rows, consecutive positions.
struct NemoChonkSlotRow {
    int slot = 0;
    int32_t token = 0;
    int pos = 0;
};
// Steps above kNemoChonkRowChunk rows run their linear layers and routed experts in chunks of at most that many rows.
constexpr int kNemoChonkMaxSlotRows = kNemoChonkSlotRowsMax;
// One MTP draft for a slot: `hist` holds the tokens 0..pos, the pending token last.
struct NemoChonkSlotDraft {
    int slot = 0;
    const std::vector<int32_t>* hist = nullptr;
    int pos = 0;
};

struct NemoChonkTopKRow {
    static constexpr int kShardK = 64;
    static constexpr int kMaxCand = 128; // 64 on 1 GPU, 128 on TP=2 (two 64-element shards)
    float val[kMaxCand] = {};
    int   idx[kMaxCand] = {};
    int   count = 0;
    float tail_bound = -1e38f;
};

struct NemoChonkTop64MassRow {
    GpuTop64Mass s0{};
    GpuTop64Mass s1{};
    int v0 = 0;
    int v1 = 0;
    bool is_tp2 = false;
};

// Strict total order for GPU top-K candidates: descending value, smaller token id on ties, NaNs last.
inline bool nc_topk_better(float av, int aid, float bv, int bid) noexcept {
    const bool a_nan = (av != av);
    const bool b_nan = (bv != bv);
    if (a_nan != b_nan) return !a_nan;
    if (a_nan) return aid < bid;
    if (av != bv) return av > bv;
    return aid < bid;
}

// Sort a NemoChonkTopKRow in-place by nc_topk_better so idx[0] is guaranteed exact argmax.
inline void nc_sort_topk_row(NemoChonkTopKRow& row) noexcept {
    const int n = (row.count < 0) ? 0 : (row.count > NemoChonkTopKRow::kMaxCand ? NemoChonkTopKRow::kMaxCand : row.count);
    row.count = n;
    for (int i = 1; i < n; ++i) {
        const float v = row.val[i];
        const int id = row.idx[i];
        int j = i - 1;
        while (j >= 0 && nc_topk_better(v, id, row.val[j], row.idx[j])) {
            row.val[j + 1] = row.val[j];
            row.idx[j + 1] = row.idx[j];
            --j;
        }
        row.val[j + 1] = v;
        row.idx[j + 1] = id;
    }
}

class NemoChonkModel {
public:
    static constexpr int kMaxVerify = 16;
    static constexpr int kMaxPrefill = 32768;

    NemoChonkModel(const std::string& model_dir, const NemoChonkOptions& opt);
    NemoChonkModel(L0Runtime& rt, const std::string& model_dir, const NemoChonkOptions& opt);
    ~NemoChonkModel();
    NemoChonkModel(const NemoChonkModel&) = delete;
    NemoChonkModel& operator=(const NemoChonkModel&) = delete;

    static NemoChonkValidateReport validate(const std::string& model_dir);

    int forward(const std::vector<int32_t>& tokens, int start_pos, std::vector<float>* logits,
                bool all_logits = false, bool skip_logits = false);
    int forward_stage(const std::vector<int32_t>& tokens, int start_pos, NemoChonkStageState* io,
                      std::vector<float>* logits, bool all_logits = false, bool skip_logits = false,
                      const std::function<bool()>* abort_fn = nullptr);
    // Prepare the standard mixer scratch and return its safe deterministic EXL3 sweep width.
    int prepare_exl3_wide_rows();
    int forward_stage_wide_3tier(const std::vector<int32_t>& tokens, int start_pos, uint16_t* h_streams,
                                 std::vector<float>* logits, bool skip_logits = false,
                                 const std::function<bool()>* abort_fn = nullptr);
    void forward_argmax_rows(const std::vector<int32_t>& tokens, int start_pos, NemoChonkStageState* io,
                             std::vector<int>& out_toks, std::vector<float>* out_vals = nullptr);
    // One token for each of several sequence slots in one step; out_rows[i] belongs to rows[i].
    void forward_slots_topk(const std::vector<NemoChonkSlotRow>& rows, std::vector<NemoChonkTopKRow>& out_rows);
    void forward_topk(const std::vector<int32_t>& tokens, int start_pos, NemoChonkStageState* io,
                      bool all_rows, std::vector<NemoChonkTopKRow>& out_rows);
    bool regather_topk(int rows, float width, std::vector<NemoChonkTopKRow>& out_rows);
    void read_last_logits_row(int row, float* dst_shard);
    void read_top64_and_mass_rows(int rows, const float* temperatures, GpuTop64Mass* out);
    // Input-embedding overrides for prompt positions this stage embeds (sorted, non-overlapping spans).
    void set_embed_overrides(std::vector<NemoChonkEmbedSpan> spans);
    void clear_embed_overrides();

    // Compact host-RAM checkpoint of the stage's recurrent/ring state (GDP FP32 states + conv rings +
    // MTP hidden state). Large DSA FP8 KV and indexer caches stay in VRAM at 0..pos-1 along token lineage.
    struct StagePrefixSnap {
        int bb = 0, be = 0;
        bool has_mtp = false;
        int cur_pos = 0;
        struct GdpSnap {
            int gdp_idx = 0;
            std::vector<uint8_t> state;        // [n_v_heads, 64, 128] FP32
            std::vector<uint8_t> conv_ring;    // [3, conv_channels] BF16
        };
        std::vector<GdpSnap> gdp;
        std::vector<uint8_t> mtp_last_h;       // [dim] BF16 (last committed target hidden state)
        int mtp_kv_len = 0;
        NcDraftPrefix draft;
        uint64_t bytes() const {
            uint64_t b = mtp_last_h.size() + draft.data.size();
            for (const auto& g : gdp) b += g.state.size() + g.conv_ring.size();
            return b;
        }
    };

    StagePrefixSnap capture_prefix_snapshot();
    void activate_slot(int slot);
    // Several slots share one KV memory. slot_memory_fits gives the slot memory for that many tokens, false when the pool
    // is short; the make-room callback runs when a request outgrows its memory and frees an idle slot's.
    bool slot_memory_fits(int slot, int tokens);
    // Maps the slot memory a forward writing positions below `tokens` needs (same rounding as the forward's own check),
    // without the make-room callback. --tp 2 reserves this way on both ranks before a parallel forward.
    bool reserve_slot_memory(int slot, int tokens);
    // With several slots the forward scratch is allocated once at load for this many rows and never grows;
    // 0 = it grows on demand (one slot).
    int scratch_rows_reserved() const;
    // First MTP draft of several slots in one pass. ok[i] is false when the slot has no hidden state to draft from.
    void mtp_propose_slots(const std::vector<NemoChonkSlotDraft>& reqs, std::vector<NemoChonkTopKRow>& out_rows, std::vector<bool>& ok);
    void rollback_slot(int slot, int keep_pos);
    void release_slot_memory(int slot);
    // Whether the slot has memory for the KV rows of positions [0, tokens).
    bool slot_prefix_mapped(int slot, int tokens) const;
    // Copies those rows (every DSA layer and MTP: FP8 rows, indexer keys, key scales) to another slot on this GPU. The
    // recurrent state is not part of it: restore a snapshot taken at `tokens` in the destination afterwards.
    void copy_slot_prefix(int src, int dst, int tokens);
    void set_make_room(std::function<bool()> fn);
    int slot_memory_tokens() const;
    void restore_prefix_snapshot(const StagePrefixSnap& snap);
    void rollback(int keep_pos);
    void reset();

    // Built-in Depth-3 MoE MTP (last stage; no-op elsewhere).
    bool has_dflash() const;
    void dflash_sampling(float temperature, float min_p);
    void dflash_commit(int pos, int count);
    int dflash_propose(int anchor, int pos, int k, std::vector<int32_t>& out);
    void dflash_predict_candidates(int anchor, int pos, int k, std::vector<NemoChonkTopKRow>& out_candidates);
    NcDFlashTree dflash_propose_from_candidates(int anchor, int k, const std::vector<NemoChonkTopKRow>& candidates,
                                                bool branch, float temperature, const NcDFlashDraw& draw = {});
    NcDFlashTree dflash_plan(int anchor, int pos, int k, bool branch, float temperature,
                             const NcDFlashDraw& draw = {});
    void tree_forward(int anchor, int pos, const NcDFlashTree& plan, std::vector<NemoChonkTopKRow>& rows);
    void tree_commit(int pos, const NcDFlashTree& plan, int last);
    bool has_mtp() const;
    void mtp_begin(int n_prompt);
    void mtp_catchup(const std::vector<int32_t>& hist, int up_to_pos);
    int mtp_step(int32_t tok, bool from_target_h, int target_h_pos, int kv_pos, std::vector<float>* logits);
    bool mtp_step_topk(int32_t tok, bool from_target_h, int target_h_pos, int kv_pos, NemoChonkTopKRow& out_row);
    int mtp_propose(const std::vector<int32_t>& hist, int pos, int k, std::vector<int32_t>& out_drafts);
    using MtpSampleFn = std::function<int(const float* logits, int vocab, std::vector<int>& q_ids, std::vector<float>& q_probs)>;
    using MtpTopKSampleFn = std::function<int(const NemoChonkTopKRow& row, std::vector<int>& q_ids, std::vector<float>& q_probs)>;
    int mtp_propose_sampled(const std::vector<int32_t>& hist, int pos, int k, const MtpSampleFn& sample_fn,
                            std::vector<int32_t>& out_drafts, std::vector<std::vector<int>>& out_q_ids,
                            std::vector<std::vector<float>>& out_q_probs);
    int mtp_propose_sampled_topk(const std::vector<int32_t>& hist, int pos, int k, const MtpTopKSampleFn& sample_fn,
                                 std::vector<int32_t>& out_drafts, std::vector<std::vector<int>>& out_q_ids,
                                 std::vector<std::vector<float>>& out_q_probs);
    std::string mtp_stats() const;

    void link_producer(NemoChonkModel* next, ze_event_handle_t ready, ze_event_handle_t free_ev);
    void link_consumer(const L0Runtime* peer, ze_event_handle_t ready, ze_event_handle_t free_ev);
    void link_reset();
    bool link_inbox_ready(size_t bytes) const;
    void link_ep_peers();
    bool ep2() const { return opt_.ep_size > 1; }
    bool tp2() const { return opt_.tp_size > 1; }
    float last_argmax_val() const;
    int vocab_shard_offset() const;

    const NemoChonkConfig& config() const { return cfg_; }
    int max_seq_len() const { return opt_.max_seq_len; }
    int block_begin() const { return bb_; }
    int block_end() const { return be_; }
    bool is_last_stage() const { return be_ == cfg_.num_blocks(); }
    bool is_3tier() const;
    // This stage may run the wide 3-tier prefill sweep (nc_wide_sweep_enabled).
    bool wide_sweep_enabled() const;
    void save_hot_profile() const;
    std::string describe() const;
    std::string tier_stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    L0Runtime* rt_ = nullptr;
    std::unique_ptr<L0Runtime> owned_rt_;
    NemoChonkConfig cfg_;
    NemoChonkOptions opt_;
    int bb_ = 0, be_ = 0;
};

struct NemoChonkPipelineOptions {
    int pp = 1;                                // 1, 2, or 0 = auto
    int ep = 1;                                // --ep 2: pure expert parallelism across 2 GPUs
    int tp = 1;                                // --tp 2: full 2-GPU tensor parallelism (1,216 GB/s on 2x B70!)
    std::vector<int> devices;
    bool force_spirv = false;
    uint64_t host_budget_bytes = 0;
    bool host_tier_disabled = false;
    uint64_t primary_vram_reserve_bytes = 0;  // vision encoder reserve, charged to the first/primary GPU only
    NemoChonkOptions model;
};

class NemoChonkEpWorkers;
class NemoChonkPpWorkers;

class NemoChonkPipeline {
public:
    explicit NemoChonkPipeline(const std::string& model_dir, const NemoChonkPipelineOptions& opt);
    ~NemoChonkPipeline();
    NemoChonkPipeline(const NemoChonkPipeline&) = delete;
    NemoChonkPipeline& operator=(const NemoChonkPipeline&) = delete;

    struct PrefixSnap {
        bool has_mtp = false;
        std::vector<NemoChonkModel::StagePrefixSnap> stages;
        uint64_t bytes() const {
            uint64_t b = 0;
            for (const auto& s : stages) b += s.bytes();
            return b;
        }
    };

    int prefill(const std::vector<int32_t>& prompt, int chunk, std::vector<float>* logits = nullptr,
                bool capture_mtp = false, const std::function<bool()>& abort_fn = {});
    int prefill_from(const std::vector<int32_t>& prompt, int start_pos, int chunk, std::vector<float>* logits = nullptr,
                     bool capture_mtp = false, const std::function<bool()>& abort_fn = {},
                     bool skip_output = false, const std::function<bool(int)>& on_progress = {});
    PrefixSnap capture_prefix_snapshot();
    void restore_prefix_snapshot(const PrefixSnap& snap);
    int forward(const std::vector<int32_t>& tokens, int pos, std::vector<float>* logits = nullptr,
                bool all_logits = false, bool skip_logits = false);
    void forward_argmax_rows(const std::vector<int32_t>& tokens, int pos, std::vector<int>& out_toks);
    void forward_slots_topk(const std::vector<NemoChonkSlotRow>& rows, std::vector<NemoChonkTopKRow>& out_rows);
    void forward_topk(const std::vector<int32_t>& tokens, int pos, bool all_rows,
                      std::vector<NemoChonkTopKRow>& out_rows);
    void regather_topk(int rows, float width, std::vector<NemoChonkTopKRow>& out_rows);
    void read_last_logits_row(int row, std::vector<float>& out_row);
    void read_top64_and_mass_rows(int rows, const float* temperatures, NemoChonkTop64MassRow* out);
    // Vision: replace the input embeddings of prompt positions (applied on every stage that embeds tokens).
    void set_embed_overrides(const std::vector<NemoChonkEmbedSpan>& spans);
    void clear_embed_overrides();
    L0Runtime& primary_runtime() { return *runtimes_.at(0); }
    void rollback(int keep_pos);
    void reset();
    // All later calls work on this sequence. The caller serialises calls and switches only between whole calls.
    void activate_slot(int slot);
    int num_slots() const { return opt_.model.slots; }
    void mtp_propose_slots(const std::vector<NemoChonkSlotDraft>& reqs, std::vector<NemoChonkTopKRow>& out_rows, std::vector<bool>& ok);
    void rollback_slot(int slot, int keep_pos);
    bool slot_memory_fits(int slot, int tokens);
    void release_slot_memory(int slot);
    // On every rank; see NemoChonkModel. The caller holds the engine and checks both slots before copying.
    bool slot_prefix_mapped(int slot, int tokens) const;
    void copy_slot_prefix(int src, int dst, int tokens);
    // --tp 2 keeps the callback here and reserves on both ranks before every parallel forward: freeing a slot from
    // inside a rank's forward would synchronise the other rank's runtime mid-step.
    void set_make_room(std::function<bool()> fn);
    int slot_memory_tokens() const;

    const NemoChonkConfig& config() const;
    int max_seq_len() const;
    int num_stages() const { return (int)stages_.size(); }
    bool has_dflash() const;
    int dflash_prefill_step(int chunk) const;
    void dflash_sampling(float temperature, float min_p);
    void dflash_commit(int pos, int count);
    int dflash_propose(int anchor, int pos, int k, std::vector<int32_t>& out);
    NcDFlashTree dflash_plan(int anchor, int pos, int k, bool branch, float temperature,
                             const NcDFlashDraw& draw = {});
    void tree_forward(int anchor, int pos, const NcDFlashTree& plan, std::vector<NemoChonkTopKRow>& rows);
    void tree_commit(int pos, const NcDFlashTree& plan, int last);
    bool has_mtp() const;
    int mtp_propose(const std::vector<int32_t>& hist, int pos, int k, std::vector<int32_t>& out_drafts);
    int mtp_propose_sampled(const std::vector<int32_t>& hist, int pos, int k, const NemoChonkModel::MtpSampleFn& sample_fn,
                            std::vector<int32_t>& out_drafts, std::vector<std::vector<int>>& out_q_ids,
                            std::vector<std::vector<float>>& out_q_probs);
    int mtp_propose_sampled_topk(const std::vector<int32_t>& hist, int pos, int k,
                                 const NemoChonkModel::MtpTopKSampleFn& sample_fn,
                                 std::vector<int32_t>& out_drafts, std::vector<std::vector<int>>& out_q_ids,
                                 std::vector<std::vector<float>>& out_q_probs);
    std::string mtp_stats() const;
    std::string describe() const;
    std::string tier_stats() const;
    bool ep2() const { return ep_mode_; }
    bool tp2() const { return tp_mode_; }

private:
    void ep_parallel(std::function<void()> rank0_job, std::function<void()> rank1_job);
    // --tp 2 with several slots: map the memory slot `slot` needs below `tokens` on both ranks (fail-closed).
    void tp_reserve_slot(int slot, int tokens);
    // Several slots: a forward of `rows` must fit the scratch reserved at load; checked before any rank runs, since a
    // failure inside a parallel call aborts the TP group for good.
    void check_scratch_rows(int rows) const;
    void ensure_decode_pinned(size_t elems, size_t n_bufs = 2);
    void release_pinned();
    bool setup_link();

    std::vector<std::unique_ptr<L0Runtime>> runtimes_;
    std::vector<std::unique_ptr<NemoChonkModel>> stages_;
    NemoChonkPipelineOptions opt_;
    std::vector<void*> decode_pinned_;
    size_t decode_pinned_elems_ = 0;
    std::vector<ze_event_pool_handle_t> link_pools_;
    std::vector<ze_event_handle_t> link_ready_evs_;
    std::vector<ze_event_handle_t> link_free_evs_;
    std::vector<uint8_t> link_p2p_;
    bool peer_p2p_ = false;
    bool ep_mode_ = false;
    bool tp_mode_ = false;
    int active_slot_ = 0;
    std::function<bool()> make_room_;          // --tp 2 with several slots (see set_make_room)
    Dsv41EpPeer ep_peer_;
    std::unique_ptr<NemoChonkEpWorkers> ep_workers_;
    std::unique_ptr<NemoChonkPpWorkers> pp_workers_;
};

} // namespace xe2
