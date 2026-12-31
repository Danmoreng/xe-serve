// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// GLM-5.3-Flash native Xe2 execution engine. The public contract intentionally follows
// DeepseekV41Model/Pipeline so serve/CLI routing can treat glm5_next as another batch-1
// hybrid-MoE pipeline family.

#include "glm5_mtp_seq.hpp"
#include "glm5_next_model.hpp"
#include "l0_runtime.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace xe2 {

struct Glm5NextOptions {
    std::string kernel_dir = "kernels";
    int device = 0;
    int max_seq_len = 4096;
    int expert_vram_slots = 0;         // 0 = auto-size fixed VRAM slab to fill free VRAM; >0 = explicit slot cap
    uint64_t expert_host_bytes = 16ULL << 30; // warm host tier; 0 disables it
    bool host_tier_disabled = false;
    // Optional --moe-hot-profile XEH1 file: persistent hot-expert counts used to seed the LFU residency tiers.
    std::string moe_hot_profile;
    int io_threads = 4;
    int layer_begin = 0;
    int layer_end = -1;                 // half-open stage range; -1 = num_hidden_layers
    uint64_t vram_reserve_bytes = 0;
    // Optional official NextN draft-block sidecar for checkpoints that stripped layer N (empty = none). The
    // sidecar is validated fail-closed at load and, on the last pipeline stage, loaded as the layer-45 drafter
    // (FP8 e4m3 [128,128] + BF16). A checkpoint whose config keeps layer N (num_nextn_predict_layers = 1) loads its
    // own block with no sidecar.
    std::string mtp_weights_dir;
    // Allocate the verify snapshots rollback() needs. Speculative verify (SoloSpec, layer-45 MTP) turns this on;
    // XE_GLM5_SOLOSPEC=1 still forces it.
    bool rollback = false;
    // --no-mtp: skip loading the draft block even when the checkpoint bundles layer N or a sidecar is given.
    bool mtp_disable = false;
    // Layer-45 drafter budget (last stage only). The block follows the last `mtp_context` prompt positions, keeps a
    // small VRAM cache of its 288 routed experts and the rest in pinned host RAM (0 = host room for all of them).
    int mtp_context = kGlm5MtpDefaultContext;
    int mtp_vram_mb = 1536;
    uint64_t mtp_host_bytes = 0;
    bool verbose = false;
    // Pure expert parallelism (--ep 2, GLM-5.3-Flash): routed experts are sharded by e % ep_size == ep_rank across
    // the two model instances, which both run the full layer stack concurrently. Set by Glm5NextPipeline.
    int ep_size = 1;
    int ep_rank = 0;
    Dsv41EpPeer* ep_peer = nullptr;
};

struct Glm5StageState {
    int start_pos = 0;
    std::vector<uint16_t> h;            // [S,hc*H] BF16 stream state (fallback when no pinned buffer is supplied)
    uint16_t* h_pinned = nullptr;       // optional pinned host staging buffer owned by the caller
    size_t h_pinned_elems = 0;
    // Set by the producing stage when it pushed this chunk over P2P into this stage's inbox (link_consumer): the
    // consumer then takes it on the device and h_pinned is not read.
    bool via_p2p = false;
};

struct Glm5ValidateReport {
    Glm5SchemaReport schema;
    Glm5MemoryEstimate memory;
    std::string summary;
};

class Glm5NextModel {
public:
    static constexpr int kMaxVerify = 16;
    // Prefill forward passes may use wider row batches than the decode/verify path: larger M amortizes
    // weight-streaming reads across the memory-bound GEMMs (the dominant prefill cost). All row-parallel
    // kernels tile arbitrarily in M and the token-serial KDA recurrence iterates rows in order inside the
    // kernel. Wide prompts agree across chunk sizes and expert-residency states to rounding only: the chunkwise
    // KDA (64-row tiles from the first row of each call; XE_GLM5_KDA_CHUNK=0 restores the token loop) and the
    // XMX mHC mix (M >= 32; XE_GLM5_HC_XMX=0 restores the per-token mix) reorder the rounding, and grouped
    // prefill adds a token's experts in VRAM-hit-first order. Decode, verify and other small calls are unchanged.
    static constexpr int kMaxPrefill = 32768;

    Glm5NextModel(const std::string& model_dir, const Glm5NextOptions& opt);
    Glm5NextModel(L0Runtime& rt, const std::string& model_dir, const Glm5NextOptions& opt);
    ~Glm5NextModel();
    Glm5NextModel(const Glm5NextModel&) = delete;
    Glm5NextModel& operator=(const Glm5NextModel&) = delete;

    // Validates config + complete tensor schema without constructing a GPU runtime.
    static Glm5ValidateReport validate(const std::string& model_dir);
    // Reads the safetensors headers of `sidecar_dir` and validates its layer-N NextN tensors against `cfg`.
    static Glm5SchemaReport validate_mtp_sidecar(const Glm5NextConfig& cfg, const std::string& sidecar_dir);

    // Batch-1 forward. start_pos == 0 is prefill; otherwise one decode row or a verify block.
    // logits is [vocab] or [S*vocab] when all_logits. Returns the greedy token of the last row (the LM head runs
    // even with logits == nullptr: greedy decoding reads the token). skip_logits is for the intermediate chunks of
    // a prompt, whose token nobody reads: no LM head, no sync, returns -1.
    int forward(const std::vector<int32_t>& tokens, int start_pos, std::vector<float>* logits,
                bool all_logits = false, bool skip_logits = false);
    int forward_stage(const std::vector<int32_t>& tokens, int start_pos, Glm5StageState* io,
                      std::vector<float>* logits, bool all_logits = false, bool skip_logits = false,
                      const std::function<bool()>* abort_fn = nullptr, bool skip_readback = false);
    void forward_argmax_rows(const std::vector<int32_t>& tokens, int start_pos, Glm5StageState* io,
                             std::vector<int>& out_argmax);
    // Certified 2-stage GPU top-64 + exp-mass readback (516 B/row D2H vs 606 KB full-vocab D2H).
    // Operates on the logits written by the most recent forward/forward_stage call on this stage.
    bool has_gpu_topk64() const;
    void read_top64_and_mass(float temperature, GpuTop64Mass& out);
    void read_top64_and_mass_batch(int rows, float temperature, GpuTop64Mass* out);
    void read_last_logits_row(int row, std::vector<float>& out);
    // Compact host-RAM checkpoint of the stage's recurrent/ring state (KDA states + conv rings, sparse indexer
    // partial tails, and layer-45 MTP hidden ring). Large sparse MLA KV and compressed indexer key tables stay
    // in VRAM at 0..pos-1 and are reused in place along the same token lineage.
    struct StagePrefixSnap {
        int lb = 0, le = 0;
        bool has_mtp = false;
        struct KdaSnap {
            int layer = 0;
            std::vector<uint8_t> state;     // [linear_num_heads, 128, 128] f32
            std::vector<uint8_t> conv_ring; // [16, 3*qkv] bf16
        };
        struct SparseSnap {
            int layer = 0;
            int compressed_rows = 0;
            int tail_len = 0;
            std::vector<uint8_t> stage_k;   // [tail_len, index_head_dim] bf16
            std::vector<uint8_t> stage_g;   // [tail_len, index_head_dim] f32
        };
        std::vector<KdaSnap> kda;
        std::vector<SparseSnap> sparse;
        std::vector<uint8_t> mtp_ring;      // [ring_rows, hidden] bf16 (when has_mtp)
        uint64_t bytes() const {
            uint64_t b = mtp_ring.size();
            for (const auto& k : kda) b += k.state.size() + k.conv_ring.size();
            for (const auto& s : sparse) b += s.stage_k.size() + s.stage_g.size();
            return b;
        }
    };
    StagePrefixSnap capture_prefix_snapshot();
    void restore_prefix_snapshot(const StagePrefixSnap& snap);
    void rollback(int keep_pos);
    void reset();
    // Persist the XEH1 hot-expert profile when --moe-hot-profile is active (no-op otherwise).
    void save_hot_profile();
    // Layer-45 drafter (last stage only; every call is a no-op / false elsewhere).
    bool has_mtp() const;
    // A new sequence of n_prompt tokens is about to prefill: start capturing the backbone hidden states.
    void mtp_begin(int n_prompt);
    // hist = committed tokens 0..pos inclusive (the pending token is hist[pos]; the target's next forward runs at
    // `pos`). Appends up to k greedy drafts for positions pos + 1 .. pos + k to out_drafts.
    int mtp_propose(const std::vector<int32_t>& hist, int pos, int k, std::vector<int32_t>& out_drafts);
    // Sampled layer-45 drafts with per-step draft distributions (q_ids, q_probs) for lossless rejection sampling.
    using MtpSampleFn = std::function<int(const float* logits, int vocab, std::vector<int>& q_ids, std::vector<float>& q_probs)>;
    int mtp_propose_sampled(const std::vector<int32_t>& hist, int pos, int k, const MtpSampleFn& sample_fn,
                            std::vector<int32_t>& out_drafts, std::vector<std::vector<int>>& out_q_ids,
                            std::vector<std::vector<float>>& out_q_probs);
    int mtp_propose_sampled_topk(const std::vector<int32_t>& hist, int pos, int k, Sampler& sampler,
                                 const SamplingParams& sp, std::vector<int32_t>& out_drafts,
                                 std::vector<std::vector<int>>& out_q_ids,
                                 std::vector<std::vector<float>>& out_q_probs);
    std::string mtp_stats() const;
    void prepare_prefill_rows(int rows);
    // Prefill scratch planning: whether `rows` fits in free VRAM plus a temporary loan of the
    // expert slab tail, and releasing that loan (shrinking back to decode scratch) after prefill.
    bool can_prepare_prefill_rows(int rows) const;
    void end_prefill_loan();
    // Pipeline hand-off between two stages of Glm5NextPipeline (both stages in one Level Zero context).
    //  link_producer: this stage's residual stream is consumed by `next`.
    //  link_consumer: this stage starts where the stage on runtime `peer` ends; `peer`'s device writes the inbox.
    //  link_reset: forget a push the consumer never took (an aborted sequence).
    // Events are owned by the pipeline, signalled and waited on the device, host-visible. Without them, or when
    // the consumer cannot provide an inbox, every hand-off goes through the pinned host relay.
    void link_producer(Glm5NextModel* next, ze_event_handle_t ready, ze_event_handle_t free_ev);
    void link_consumer(const L0Runtime* peer, ze_event_handle_t ready, ze_event_handle_t free_ev);
    void link_reset();
    // link_consumer stage: whether its inbox can take a hand-off of `bytes` right now.
    bool link_inbox_ready(size_t bytes) const;
    // Pure Expert Parallelism (--ep 2): resolve the peer recv/flag buffers of both ranks after both models exist.
    void link_ep_peers();
    bool ep2() const { return opt_.ep_size > 1; }

    const Glm5NextConfig& config() const { return cfg_; }
    int max_seq_len() const { return opt_.max_seq_len; }
    int layer_begin() const { return lb_; }
    int layer_end() const { return le_; }
    bool is_last_stage() const { return le_ == cfg_.layers; }
    std::string describe() const;
    std::string tier_stats() const;
    // Which optional prefill paths are live on this stage, for logs and parity tests: "kda=chunkwise|serial
    // mhc=xmx|scalar". A path is on only when its kernels are in the loaded pack (and XE_GLM5_KDA_CHUNK /
    // XE_GLM5_HC_XMX allow it).
    std::string prefill_features() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    L0Runtime* rt_ = nullptr;
    std::unique_ptr<L0Runtime> owned_rt_;
    Glm5NextConfig cfg_;
    Glm5NextOptions opt_;
    int lb_ = 0, le_ = 0;
};

struct Glm5NextPipelineOptions {
    int pp = 1;                         // 1, 2, or 0=auto
    int ep = 1;                         // --ep N: pure expert parallelism ranks (2 = two GPUs, full stack on both)
    std::vector<int> devices;
    bool force_spirv = false;
    uint64_t host_budget_bytes = 0;
    bool host_tier_disabled = false;
    Glm5NextOptions model;
};

class Glm5EpWorkers;

class Glm5NextPipeline {
public:
    explicit Glm5NextPipeline(const std::string& model_dir, const Glm5NextPipelineOptions& opt);
    ~Glm5NextPipeline();
    Glm5NextPipeline(const Glm5NextPipeline&) = delete;
    Glm5NextPipeline& operator=(const Glm5NextPipeline&) = delete;

    struct PrefixSnap {
        bool has_mtp = false;
        std::vector<Glm5NextModel::StagePrefixSnap> stages;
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
    // skip_logits: an intermediate prompt chunk (no LM head, returns -1); see Glm5NextModel::forward.
    int forward(const std::vector<int32_t>& tokens, int pos, std::vector<float>* logits = nullptr,
                bool all_logits = false, bool skip_logits = false, bool skip_readback = false);
    void forward_argmax_rows(const std::vector<int32_t>& tokens, int pos, std::vector<int>& out_argmax);
    // Certified GPU top-64 + exp-mass readback & fast sampled decode/verify (516 B/row D2H, clean fallback).
    bool has_gpu_topk64() const;
    void read_top64_and_mass(float temperature, GpuTop64Mass& out);
    void read_top64_and_mass_batch(int rows, float temperature, GpuTop64Mass* out);
    void read_last_logits_row(int row, std::vector<float>& out);
    int forward_sample_topk64(const std::vector<int32_t>& tokens, int pos, Sampler& sampler,
                              const SamplingParams& sp, bool structured_active = false);
    void forward_verify_dist_topk64(const std::vector<int32_t>& tokens, int pos, const int* drafts, int k,
                                    const std::vector<std::vector<int>>& q_ids,
                                    const std::vector<std::vector<float>>& q_probs,
                                    Sampler& sampler, const SamplingParams& sp, const std::set<int>& eos_ids,
                                    int& out_acc, int& out_bonus);
    void rollback(int keep_pos);
    void reset();
    void save_hot_profile();
    const Glm5NextConfig& config() const;
    int max_seq_len() const;
    int num_stages() const { return (int)stages_.size(); }
    bool has_mtp() const;
    // Greedy layer-45 drafts for the positions after hist.back() (see Glm5NextModel::mtp_propose). Needs a prefill
    // with capture_mtp = true on this sequence. Returns the number of drafts appended to out_drafts (0..k).
    int mtp_propose(const std::vector<int32_t>& hist, int pos, int k, std::vector<int32_t>& out_drafts);
    int mtp_propose_sampled(const std::vector<int32_t>& hist, int pos, int k, const Glm5NextModel::MtpSampleFn& sample_fn,
                            std::vector<int32_t>& out_drafts, std::vector<std::vector<int>>& out_q_ids,
                            std::vector<std::vector<float>>& out_q_probs);
    int mtp_propose_sampled_topk(const std::vector<int32_t>& hist, int pos, int k, Sampler& sampler,
                                 const SamplingParams& sp, std::vector<int32_t>& out_drafts,
                                 std::vector<std::vector<int>>& out_q_ids,
                                 std::vector<std::vector<float>>& out_q_probs);
    std::string mtp_stats() const;
    std::string describe() const;
    std::string tier_stats() const;
    bool ep2() const { return ep_mode_; }

private:
    // Pure EP=2: launches the two full-stack rank jobs concurrently on persistent workers (no per-step thread spawn).
    void ep_parallel(std::function<void()> rank0_job, std::function<void()> rank1_job);
    void ensure_decode_pinned(size_t elems);
    void ensure_prefill_pinned(size_t slots, size_t elems);
    void release_prefill_pinned();
    void release_pinned();
    bool setup_link();
    std::vector<std::unique_ptr<L0Runtime>> runtimes_;
    std::vector<std::unique_ptr<Glm5NextModel>> stages_;
    Glm5NextPipelineOptions opt_;
    std::vector<void*> pinned_ring_;
    size_t pinned_ring_elems_ = 0;
    void* decode_pinned_ = nullptr;
    size_t decode_pinned_elems_ = 0;
    // Stage hand-off events (shared Level Zero context); null with the pinned host relay.
    ze_event_pool_handle_t link_pool_ = nullptr;
    ze_event_handle_t link_ready_ev_ = nullptr;
    ze_event_handle_t link_free_ev_ = nullptr;
    bool peer_p2p_ = false;
    bool ep_mode_ = false;
    Dsv41EpPeer ep_peer_;
    std::unique_ptr<Glm5EpWorkers> ep_workers_;
};

} // namespace xe2
