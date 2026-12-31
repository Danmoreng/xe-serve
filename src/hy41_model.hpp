// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Hy4.1-flash (model_type == "hy_v4_flash") Level-Zero inference engine.
// Supports 42-layer iHC + Hybrid Gated Absorbed MLA (30 SWA-512 + 12 DSA-2048 w/ Compressed Indexer)
// + 41-layer LatentMoE (512E top-16, INT4 g128 I32-packed) w/ async 3-tier VRAM->RAM->O_DIRECT NVMe offload
// + 4-layer zero-VRAM Engram (layers 1, 11, 21, 31) w/ background prefetch
// + Runtime INT8 dense weights + Xe2 XMX DPAS prefill
// + Built-in DFly2.1 5-layer speculative drafter (K=8, ndiff=0 greedy + unbiased sampled)
// + 1x GPU, --pp N|auto, and --tp 2 (with EP=2 & P2P AllReduce).

#include "exl3_cpu_cold_moe.hpp"
#include "hy41_config.hpp"
#include "hy41_cpu_cold_moe.hpp"
#include "hy41_dense_int8.hpp"
#include "hy41_dfly.hpp"
#include "hy41_engram.hpp"
#include "hy41_exl3.hpp"
#include "hy41_exl3_runtime.hpp"
#include "hy41_gpu_route.hpp"
#include "hy41_moe_async.hpp"
#include "hy41_step_graph.hpp"
#include "hy41_tp.hpp"
#include "l0_runtime.hpp"
#include "qwen4_moe_hot_profile.hpp"
#include "qwen4_moe_tiers.hpp"
#include "safetensors.hpp"
#include "sampler.hpp"
#include "ts_mbu.hpp"
#include "xefitq_v4_dispatch.hpp"
#include "xefitq_v4_loader.hpp"
#include "xefitq_v4_moe_slab.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace xe2 {

struct Hy41Linear {
    void* w = nullptr;         // BF16 [N, K], FP8 E4M3 [N, K], or INT8 [N, K]
    void* scale = nullptr;     // BF16 [ceil(N/128), ceil(K/128)] when is_fp8
    void* scale_f32 = nullptr;   // F32  [ceil(N/128), ceil(K/128)] (FP8 XMX) or [N, ceil(K/128)] (INT8 g128)
    void* scale_f32_t = nullptr; // F32  [ceil(K/128), N] transposed coalesced INT8 g128 scales for K8 XMX
    void* bias = nullptr;        // optional BF16 [N]
    Hy41Exl3DenseLinear exl3;  // native EXL3 (mul1) dense weight when loaded from EXL3 checkpoint
    std::shared_ptr<XeFitqV4Linear> xefitq; // native XeFITQ v4.1 dense weight
    int N = 0;
    int K = 0;
    bool is_fp8 = false;
    bool is_int8 = false;
    int i8_group_size = 128;
};

struct Hy41HcWeights {
    void* fn = nullptr;        // F32 [2*hc_mult, hc_mult*H] (or [hc_mult, hc_mult*H] for hc_head)
    void* base = nullptr;      // F32 [2*hc_mult] (or [hc_mult])
    void* scale = nullptr;     // F32 [2] (or [1])
};

struct Hy41IndexerWeights {
    Hy41Linear query_proj;     // [index_n_heads * index_head_dim, q_lora_rank]
    Hy41Linear head_w_proj;    // [index_n_heads, H]
    Hy41Linear token_key_proj; // [index_head_dim, H]
    void* token_key_norm = nullptr;  // BF16 [index_head_dim]
    void* key_val_proj = nullptr;    // F32 [index_head_dim, index_head_dim]
    void* key_gate_proj = nullptr;   // F32 [index_head_dim, index_head_dim]
    void* key_norm = nullptr;        // F32 [index_head_dim]
    void* intra_group_ape = nullptr; // F32 [kpool, index_head_dim]
    void* token_keys_cache = nullptr;// BF16 [max_seq, index_head_dim]
    void* group_keys_cache = nullptr;// BF16 [max_seq / kpool, index_head_dim]
    int pooled_groups = 0;
};

struct Hy41EngramGpuWeights {
    void* lookup_per_head_norms = nullptr; // BF16 [16, 96] stacked
    Hy41Linear value_proj;                 // BF16 [H, 1536] + bias [H]
    std::array<Hy41Linear, 4> key_projs;   // BF16 [H, 1536] + bias [H] (unused when key_projs_stacked valid)
    Hy41Linear key_projs_stacked;          // BF16 [4*H, 1536] + bias [4*H] (1-launch stacked keys, 0 extra VRAM)
    void* norm_key = nullptr;              // BF16 [4, H] stacked
    void* norm_query = nullptr;            // BF16 [4, H] stacked
    void* pre_gamma = nullptr;             // BF16 [H]
    void* hc_scales = nullptr;             // BF16 [4, H] stacked
};

struct Hy41LayerWeights {
    int layer_idx = 0;
    bool is_swa = false;
    bool is_moe = false;
    int engram_idx = -1;

    Hy41HcWeights hc_attn;
    Hy41HcWeights hc_mlp;
    void* input_layernorm = nullptr;
    void* post_proj_norm = nullptr;
    void* post_attention_layernorm = nullptr;
    void* post_mlp_norm = nullptr;  // post_fc2_norm (layer 0) or combine_output_norm (layers 1..41)

    // Gated Absorbed MLA
    Hy41Linear q_a_proj;
    void* q_a_layernorm = nullptr;
    Hy41Linear q_b_proj;
    Hy41Linear kv_a_proj_with_mqa;
    void* kv_a_layernorm = nullptr;
    void* kv_b_wk_t = nullptr;      // BF16 [local_heads, kv_lora_rank, nope_dim] (coalesced W_k^T, 0 extra VRAM)
    void* kv_b_wv = nullptr;        // BF16 [local_heads, v_dim, kv_lora_rank] (pure W_v)
    Hy41Linear linear_gate;
    Hy41Linear o_proj;
    void* learnable_sink = nullptr; // F32 [local_heads]
    void* kv_cache = nullptr;       // BF16 [ring_cap or max_seq, kv_lora_rank + rope_dim]

    Hy41IndexerWeights indexer;
    Hy41EngramGpuWeights engram;

    // Layer 0 dense MLP
    Hy41Linear dense_gate;
    Hy41Linear dense_up;
    Hy41Linear dense_down;

    // Layers 1..41 LatentMoE
    void* router_w = nullptr;       // BF16 [E, H]
    void* router_bias = nullptr;    // F32 [E]
    Hy41Linear routed_down_proj;    // [latent, H]
    Hy41Linear routed_up_proj;      // [H, latent]
    Hy41Linear shared_gate;
    Hy41Linear shared_up;
    Hy41Linear shared_down;

    // Tier-3 cold file coordinates for 4 tensors per routed expert:
    //   [0]=gate_up_packed, [1]=gate_up_scale, [2]=down_packed, [3]=down_scale
    std::array<MoeColdRow, 4> cold_rows;

    // 100% VRAM-resident EXL3 (mul1) routed expert weights (when exl3_moe_active_)
    Hy41Exl3MoeWeights exl3_moe;

    // Pinned Host-RAM EXL3 (mul1) routed expert weights (for 2-tier 1x GPU overflow layers)
    struct Exl3HostMoe {
        bool fused_gate_up = false;
        int local_E = 0;
        int gate_bits2 = 0;
        int up_bits2 = 0;
        int down_bits2 = 0;
        size_t g_w_bytes_e = 0;
        size_t u_w_bytes_e = 0;
        size_t d_w_bytes_e = 0;
        void* gate_w = nullptr;
        void* gate_suh = nullptr;
        void* gate_svh = nullptr;
        void* up_w = nullptr;
        void* up_suh = nullptr;
        void* up_svh = nullptr;
        void* down_w = nullptr;
        void* down_suh = nullptr;
        void* down_svh = nullptr;
        bool valid() const noexcept { return local_E > 0 && gate_w != nullptr && down_w != nullptr; }
    } exl3_host_moe;
};

struct Hy41Options {
    int max_seq = 32768;
    int prefill_chunk = 256;
    double moe_host_gb = -1.0;      // < 0: auto, 0: off
    int expert_vram_slots = -1;     // < 0: auto
    size_t engram_cache_rows = 0;   // 0: auto-size from MemAvailable / 16 (128 MiB..2 GiB) or XE_HY41_ENGRAM_CACHE_MB
    bool disable_engram = false;
    bool greedy = false;
    bool int8_dense = true;         // runtime-quantize large BF16 dense linears + lm_head to INT8 g128
    bool prewarm_experts = true;    // startup parallel O_DIRECT pre-warm of VRAM + Host RAM slabs
    bool enable_dfly = true;        // load built-in DFly2.1 5-layer drafter when present
    bool no_graph = false;          // disable L0 recorded command-list graph replay (--no-graph)
    int layer_start = 0;            // pipeline stage start layer (inclusive)
    int layer_end = -1;             // pipeline stage end layer (exclusive; -1 = all)
    int tp_rank = 0;
    int tp_size = 1;
    Hy41TpComm* tp_comm = nullptr;
    Hy41TpGraphCoordinator* tp_graph_coord = nullptr;
    std::string moe_hot_profile;    // optional persistent XEH1 hot-expert profile path (--moe-hot-profile)
};

class Hy41Engine {
public:
    Hy41Engine(L0Runtime& l0, const std::string& model_dir, const std::string& kernel_dir, const Hy41Options& opt);
    ~Hy41Engine();
    Hy41Engine(const Hy41Engine&) = delete;
    Hy41Engine& operator=(const Hy41Engine&) = delete;

    const Hy41Config& config() const { return cfg_; }
    int max_seq() const { return max_seq_; }
    int max_chunk() const { return max_chunk_; }
    int pos() const { return pos_; }
    void reset();
    void save_hot_profile();

    void link_tp();
    std::shared_ptr<Hy41EngramStore> engram_store_shared() const { return engram_store_; }
    std::shared_ptr<Hy41EngramPrefetch> engram_prefetch_shared() const { return engram_prefetch_; }
    void attach_shared_engram(std::shared_ptr<Hy41EngramStore> store,
                              std::shared_ptr<Hy41EngramPrefetch> prefetch);
    uint64_t start_shared_engram_chunk(const int32_t* cur_toks, int chunk, int cur_pos);
    void set_external_engram_chunk(uint64_t chunk_id) { external_engram_chunk_id_ = chunk_id; }
    void drain_shared_engram_chunk();

    // Prefill `n` tokens starting at current pos_ (returns next token id if sample_last is true).
    int prefill(const int32_t* tokens, int n, const SamplingParams& sp, Sampler& sampler,
                bool sample_last = true, std::vector<float>* out_logits = nullptr,
                const std::function<bool(int)>& on_progress = {});

    // Single-token decode step at pos_ (advances pos_ by 1, returns sampled next token id).
    int decode_step(int32_t token_id, const SamplingParams& sp, Sampler& sampler,
                    std::vector<float>* out_logits = nullptr);

    // Pipeline stage forward for one chunk of M tokens starting at cur_pos.
    int run_stage_chunk(const int32_t* cur_toks, const uint16_t* in_streams_host, uint16_t* out_streams_host,
                        int M, int cur_pos, bool sample_last, const SamplingParams& sp, Sampler& sampler,
                        std::vector<float>* out_logits = nullptr);

    // DFly2.1 speculative decoding support
    bool has_dfly() const { return dfly_ != nullptr && dfly_->ready(); }
    Hy41DflyDrafter* dfly() { return dfly_.get(); }
    std::vector<int32_t> propose_dfly(int32_t anchor_tok);
    void verify_block(const int32_t* block_tokens, int K, std::vector<float>& out_local_logits);
    // Zero-4.35MB-D2H GPU-side greedy verify: runs target verify_block forward and computes per-row local argmax
    // (out_vals[K], out_global_ids[K]) on GPU (72 B D2H instead of 4.35 MB logits!).
    void verify_block_argmax(const int32_t* block_tokens, int K, float* out_vals, int32_t* out_global_ids);
    Hy41DflyVerifyResult verify_block_greedy_gpu(const int32_t* block_tokens, int K,
                                                 int emitted_so_far, int max_tokens,
                                                 bool stop_on_eos, const std::set<int>& eos_ids);
    // Zero-4.35MB-D2H GPU-side sampled (T > 0) verify: computes per-row top-64 + logit mass (520 B/row D2H)
    // and only falls back to read_logits_row() for uncertified rows (<1% at T=1.0, top_p=0.95).
    void compute_top64_mass_rows(int n_rows, float temperature, GpuTop64Mass* out_rows);
    void verify_block_top64_mass(const int32_t* block_tokens, int K, float temperature, GpuTop64Mass* out_rows);
    void read_logits_row(int row, std::vector<float>& out_local_logits);
    Hy41DflyVerifyResult verify_block_sampled_gpu(const int32_t* block_tokens, int K,
                                                  const SamplingParams& sp, Sampler& sampler,
                                                  int emitted_so_far, int max_tokens,
                                                  bool stop_on_eos, const std::set<int>& eos_ids);
    void rollback_to(int new_pos, int commit_row_idx);

    bool is_first_stage() const { return layer_start_ == 0; }
    bool is_last_stage() const { return layer_end_ == cfg_.num_hidden_layers; }
    int layer_start() const { return layer_start_; }
    int layer_end() const { return layer_end_; }
    const Hy41TpPlan& tp_plan() const { return tp_plan_; }

    // Cache stats
    uint64_t moe_vram_hits() const { return moe_vram_hits_; }
    uint64_t moe_ram_hits() const { return moe_ram_hits_; }
    uint64_t moe_nvme_reads() const { return moe_nvme_reads_; }

private:
    void load_kernels(const std::string& kernel_dir);
    void load_weights(const SafetensorsStore& store);
    void init_moe_tiers(const SafetensorsStore& store);
    void init_exl3_moe(const SafetensorsStore& store, const std::string& kernel_dir);
    void alloc_scratch();
    void free_all();

    void launch_linear(const Hy41Linear& lin, void* x, void* y, int M);
    void launch_linear_pair(const Hy41Linear& a, const Hy41Linear& b, void* x, void* ya, void* yb, int M);
    void launch_linear_triple(const Hy41Linear& a, const Hy41Linear& b, const Hy41Linear& c,
                              void* x, void* ya, void* yb, void* yc, int M);
    void launch_lm_head(void* x, void* logits_out, int M);
    void run_layer(int layer_idx, int M, int start_pos, const int32_t* tok_ids, const int64_t* engram_rows,
                   bool pre_norm_ready = false, bool* out_next_pre_norm_ready = nullptr,
                   bool capture_dfly_idx = true);
    void prepare_engram_for_graph(const int32_t* tok_ids, int M, int cur_pos);
    void run_engram(int layer_idx, int M, const int32_t* tok_ids, const int64_t* engram_rows);
    void run_attention(int layer_idx, int M, int start_pos, bool skip_allreduce = false,
                       bool capture_dfly_idx = true);
    void run_moe(int layer_idx, int M, bool skip_allreduce = false);
    void run_moe_exl3_slab(int layer_idx, int M, bool skip_allreduce = false);
    void prepare_layer_experts(int moe_layer_idx, const std::vector<int>& unique_eids, uint64_t epoch,
                               std::vector<int>& out_vslots, bool wait_ccs_first);
    void verify_block_forward(const int32_t* block_tokens, int K);
    bool can_use_target_graph(int M, int cur_pos, bool sample_last) const noexcept;
    int sample_from_logits(const SamplingParams& sp, Sampler& sampler, std::vector<float>* out_logits);

    L0Runtime& l0_;
    std::string model_dir_;
    Hy41Config cfg_;
    Hy41Options opt_;
    Hy41TpPlan tp_plan_;
    Hy41TpComm* tp_comm_ = nullptr;
    Hy41TpGraphCoordinator* tp_graph_coord_ = nullptr;
    Hy41TpComm::RankState tp_state_;
    Hy41StepGraphCache target_graph_;
    bool graph_recording_ = false;
    int max_seq_ = 32768;
    int max_chunk_ = 256;
    int idx_score_tile_rows_ = 1;
    int idx_score_max_groups_ = 1;
    int swa_ring_cap_ = 512;
    int layer_start_ = 0;
    int layer_end_ = 0;
    int pos_ = 0;
    uint64_t step_epoch_ = 1;

    ze_module_handle_t mod_hy41_ = nullptr;
    ze_module_handle_t mod_hy41_128_ = nullptr;
    ze_module_handle_t mod_hy41_xmx_ = nullptr;
    ze_module_handle_t mod_hy41_xmx_128_ = nullptr;
    ze_module_handle_t mod_xe2_ = nullptr;
    ze_module_handle_t mod_glm5_ = nullptr;
    ze_module_handle_t mod_mg_ = nullptr;
    ze_module_handle_t mod_mg_128_ = nullptr;

    ze_kernel_handle_t k_embed_ = nullptr;
    ze_kernel_handle_t k_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_rmsnorm_at_pos_ = nullptr;
    ze_kernel_handle_t k_ihc_collapse_ = nullptr;
    ze_kernel_handle_t k_ihc_expand_ = nullptr;
    ze_kernel_handle_t k_ihc_head_ = nullptr;
    ze_kernel_handle_t k_post_norm_ihc_bridge_ = nullptr;
    ze_kernel_handle_t k_tp2_ar_post_ihc_pre_ = nullptr;
    ze_kernel_handle_t k_post_norm_ihc_expand_ = nullptr;
    ze_kernel_handle_t k_tp2_ar_post_expand_ = nullptr;
    ze_kernel_handle_t k_ihc_dot_multiwg_ = nullptr;
    ze_kernel_handle_t k_ihc_reduce_collapse_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_rope_ = nullptr;
    ze_kernel_handle_t k_rope_dynpos_ = nullptr;
    ze_kernel_handle_t k_kv_store_ = nullptr;
    ze_kernel_handle_t k_kv_norm_rope_store_ = nullptr;
    ze_kernel_handle_t k_kv_norm_rope_store_dynpos_ = nullptr;
    ze_kernel_handle_t k_mla_absorb_q_ = nullptr;
    ze_kernel_handle_t k_mla_absorb_q_rope_t_ = nullptr;
    ze_kernel_handle_t k_mla_absorb_q_rope_t_dynpos_ = nullptr;
    ze_kernel_handle_t k_mla_absorb_q_rope_t_mr_ = nullptr;
    ze_kernel_handle_t k_mla_absorb_q_rope_t_mr_dynpos_ = nullptr;
    ze_kernel_handle_t k_mla_absorb_q_rope_t_xmx_m8_ = nullptr;
    ze_kernel_handle_t k_mla_absorb_q_rope_t_xmx_m8_dynpos_ = nullptr;
    ze_kernel_handle_t k_mla_attn_ = nullptr;
    ze_kernel_handle_t k_mla_attn_g8_split_ = nullptr;
    ze_kernel_handle_t k_mla_attn_g8_split_dynpos_ = nullptr;
    ze_kernel_handle_t k_mla_attn_g8_single_dynpos_ = nullptr;
    ze_kernel_handle_t k_mla_attn_h1_single_dynpos_ = nullptr;
    ze_kernel_handle_t k_mla_attn_g8_reduce_ = nullptr;
    ze_kernel_handle_t k_mla_out_gate_ = nullptr;
    ze_kernel_handle_t k_mla_absorb_q_xmx_ = nullptr;
    ze_kernel_handle_t k_mla_attn_prefill_ = nullptr;
    ze_kernel_handle_t k_mla_attn_prefill_swa_m4_ = nullptr;
    ze_kernel_handle_t k_mla_attn_prefill_dsa_h32_ = nullptr;
    ze_kernel_handle_t k_mla_out_gate_xmx_ = nullptr;
    ze_kernel_handle_t k_mla_out_gate_xmx_m8_ = nullptr;
    ze_kernel_handle_t k_idx_pool_ = nullptr;
    ze_kernel_handle_t k_idx_score_ = nullptr;
    ze_kernel_handle_t k_idx_score_xmx_ = nullptr;
    ze_kernel_handle_t k_idx_topk_ = nullptr;
    ze_kernel_handle_t k_exl3_plan_slab_small_ = nullptr;
    ze_kernel_handle_t k_fp8_linear_ = nullptr;
    ze_kernel_handle_t k_fp8_xmx_ = nullptr;
    ze_kernel_handle_t k_fp8_xmx_512_ = nullptr;
    ze_kernel_handle_t k_bf16_linear_ = nullptr;
    ze_kernel_handle_t k_bf16_xmx_ = nullptr;
    ze_kernel_handle_t k_bf16_xmx_m8_ = nullptr;
    ze_kernel_handle_t k_bf16_xmx_m8_k16_ = nullptr;
    ze_kernel_handle_t k_i8_gemv_ = nullptr;
    ze_kernel_handle_t k_i8_lm_head_ = nullptr;
    ze_kernel_handle_t k_i8_xmx_ = nullptr;
    ze_kernel_handle_t k_i8_xmx_m8_ = nullptr;
    ze_kernel_handle_t k_i8_xmx_m8_k4_ = nullptr;
    ze_kernel_handle_t k_i8_xmx_m8_k8_ = nullptr;
    ze_kernel_handle_t k_lm_head_ = nullptr;
    ze_kernel_handle_t k_swiglu_ = nullptr;
    ze_kernel_handle_t k_router_topk_ = nullptr;
    ze_kernel_handle_t k_router_topk_fast_sg16_ = nullptr;
    ze_kernel_handle_t k_moe_gate_up_ = nullptr;
    ze_kernel_handle_t k_moe_down_ = nullptr;
    ze_kernel_handle_t k_moe_xmx_gate_up_ = nullptr;
    ze_kernel_handle_t k_moe_xmx_down_ = nullptr;
    ze_kernel_handle_t k_moe_xmx32_gu_ = nullptr;
    ze_kernel_handle_t k_moe_xmx32_down_ = nullptr;
    ze_kernel_handle_t k_zero_f32_ = nullptr;
    ze_kernel_handle_t k_engram_hnorm_ = nullptr;
    ze_kernel_handle_t k_engram_gate_add_ = nullptr;
    ze_kernel_handle_t k_add_bf16_ = nullptr;
    ze_kernel_handle_t k_f32_to_bf16_ = nullptr;
    ze_kernel_handle_t k_argmax_s1_ = nullptr;
    ze_kernel_handle_t k_argmax_s2_ = nullptr;
    ze_kernel_handle_t k_topk_s1_ = nullptr;
    ze_kernel_handle_t k_topk_s2_ = nullptr;
    ze_kernel_handle_t k_mass_s1_ = nullptr;
    ze_kernel_handle_t k_mass_s2_ = nullptr;
    ze_kernel_handle_t k_tp2_ar_p2p_ = nullptr;
    ze_kernel_handle_t k_tp2_barrier_ = nullptr;
    ze_kernel_handle_t k_router_logits_ = nullptr;
    ze_kernel_handle_t k_router_logits_xmx_m8_ = nullptr;
    ze_kernel_handle_t k_router_logits_xmx_m8_k16_ = nullptr;
    ze_kernel_handle_t k_router_logits_xmx_prefill_ = nullptr;
    ze_kernel_handle_t k_router_topk_fast_ = nullptr;
    ze_kernel_handle_t k_ihc_dot_ = nullptr;
    ze_kernel_handle_t k_ihc_apply_ = nullptr;
    void* d_router_probs_ = nullptr;     // [M, E] f32
    void* d_router_scores_ = nullptr;    // [M, E] f32
    void* d_ihc_dots_ = nullptr;         // [M, 2*hc_mult + 1] f32
    void* d_ihc_part_ = nullptr;         // [M, 32, 9] f32 partial reductions for multi-WG iHC dot

    // Global weights
    void* embed_tokens_ = nullptr;
    void* h_embed_tokens_pinned_ = nullptr; // optional pinned Host USM embed_tokens (GPU-readable, 0 VRAM!)
    std::vector<uint16_t> h_embed_tokens_; // optional host-RAM embed_tokens (saves 0.71 GiB VRAM/GPU)
    void* h_embed_stage_ = nullptr;        // pinned staging [M, hc_mult, H] BF16 for host embed lookup
    Hy41HcWeights hc_head_;
    void* final_norm_ = nullptr;
    void* lm_head_ = nullptr;            // BF16 [local_vocab, H] (when !int8_dense)
    void* lm_head_i8_ = nullptr;         // INT8 [local_vocab, H] (when int8_dense)
    void* lm_head_i8_scale_ = nullptr;   // F32  [local_vocab, ceil(H/128)]
    Hy41Exl3DenseLinear lm_head_exl3_;   // native EXL3 (mul1) lm_head when loaded from EXL3 checkpoint
    void* d_inv_freq_dsa_ = nullptr;
    void* d_inv_freq_swa_ = nullptr;
    void* d_dummy_ = nullptr;
    std::vector<Hy41LayerWeights> layers_;
    std::vector<void*> owned_dev_ptrs_;

    // DFly2.1 built-in drafter
    std::unique_ptr<Hy41DflyDrafter> dfly_;
    void* d_last_hidden_ = nullptr;      // BF16 [H] saved post-final_norm hidden state for DFly2.1

    // Engram host state & background prefetch (shared across TP=2 ranks via Hy41TpGroup)
    Hy41EngramHash engram_hash_;
    std::shared_ptr<Hy41EngramStore> engram_store_;
    std::shared_ptr<Hy41EngramPrefetch> engram_prefetch_;
    bool engram_prefetch_active_ = false;
    uint64_t engram_chunk_id_ = 0;
    uint64_t external_engram_chunk_id_ = 0;
    std::array<void*, 4> h_engram_pinned_layers_{nullptr, nullptr, nullptr, nullptr}; // per-Engram-layer pinned staging (zero race!)
    void* h_engram_mask_pinned_ = nullptr;

    // 100% VRAM-resident or exclusive global-LRU VRAM+Host-RAM EXL3 (mul1) routed MoE runtime
    Hy41Exl3DetectResult exl3_det_;
    bool exl3_moe_active_ = false;
    bool exl3_slab_active_ = false;
    Hy41Exl3Kernels exl3_k_;
    Hy41Exl3Scratch exl3_scratch_;
    Hy41Exl3ExpertLayout exl3_slab_layout_;
    std::array<uint64_t, 9> exl3_slab_off_{};
    std::vector<std::array<int, 3>> exl3_layer_bits2_; // [num_hidden_layers] -> {g_b2, u_b2, d_b2}
    std::vector<int> exl3_e2local_;                    // [E] -> [0, exl3_local_E_) or -1
    std::vector<int> exl3_local2eid_;                  // [exl3_local_E_] -> global eid
    int exl3_local_E_ = 0;
    // Compact 2-slab mixed-bitrate packing (static VRAM hi-bpw slab + compact global-LRU lo-bpw slab)
    void* d_expert_slab_hi_ = nullptr;
    size_t exl3_hi_slot_bytes_ = 0;
    std::array<uint64_t, 9> exl3_hi_slab_off_{};
    std::vector<int> exl3_hi_layer_base_;              // [num_hidden_layers] -> base slot in d_expert_slab_hi_, or -1
    std::vector<int> exl3_lo_moe_idx_;                 // [num_hidden_layers] -> [0, exl3_n_lo_layers_), or -1
    int exl3_n_lo_layers_ = 0;
    // Dynamic per-layer VRAM slot map [exl3_n_lo_layers_ * E] (zero-H2D GPU planner on n_miss==0!)
    int32_t* h_exl3_vslot_map_ = nullptr;
    void* d_exl3_vslot_map_ = nullptr;
    int exl3_ring_base_ = 0;                           // ping-pong prefill ring start slot in d_expert_slab_ (32 slots)
    int exl3_demote_base_ = 0;                         // BCS0 D2H victim staging start slot in d_expert_slab_ (16 slots)
    bool exl3_demote_live_ = false;
    bool exl3_bcs1_live_ = false;
    bool exl3_bcs_bank1_live_ = false;
    std::vector<int> exl3_pending_evict_host_keys_;
    Dsv41MoePrefillBufs exl3_pre_bufs_;
    Dsv41MoePlan exl3_pre_plan_;
    int32_t* h_exl3_topk_ids_ = nullptr;
    float* h_exl3_topk_w_ = nullptr;
    int32_t* h_exl3_tok_ = nullptr;
    float* h_exl3_pw_ = nullptr;
    int32_t* h_exl3_ord_ = nullptr;
    int32_t* h_exl3_slot_ = nullptr;
    int32_t* h_exl3_grp_ = nullptr;
    std::array<int32_t*, 2> h_exl3_ptab_{nullptr, nullptr};
    std::array<size_t, 2> h_exl3_ptab_cap_{0, 0};
    std::array<void*, 2> d_exl3_ptab_{nullptr, nullptr};
    std::array<bool, 2> exl3_ptab_live_{false, false};
    int exl3_ptab_lane_ = 0;
    void* d_exl3_tok_ = nullptr;
    void* d_exl3_pw_ = nullptr;
    void* d_exl3_ord_ = nullptr;
    void* d_exl3_slot_ = nullptr;
    void* d_exl3_grp_ = nullptr;
    void* d_exl3_all_toks_ = nullptr;
    Hy41Exl3MoeWeights exl3_stream_buf_;
    int exl3_stream_cap_ = 0;
    std::vector<void*> exl3_host_ptrs_;
    void* d_exl3_slot_map_ = nullptr;
    void* d_exl3_stream_slot_map_ = nullptr;
    void* d_exl3_pair_slots_ = nullptr;
    void* d_exl3_pair_tok_ = nullptr;
    void* d_exl3_pair_mk_ = nullptr;
    void* d_exl3_tiles_ = nullptr;
    void* d_exl3_ntiles_ = nullptr;
    void* d_exl3_asum_g_ = nullptr;
    void* d_exl3_asum_u_ = nullptr;
    void* d_exl3_asum_d_ = nullptr;

    // 3-tier MoE expert slab (VRAM + pinned Host RAM + parallel O_DIRECT / io_uring + BCS1 mover)
    size_t expert_slot_bytes_ = 0;
    std::array<size_t, 4> expert_off_{};
    std::array<size_t, 4> expert_bytes_{};
    int vram_slots_ = 0;
    void* d_expert_slab_ = nullptr;
    static constexpr int kStreamRingHalf = 16;
    void* d_stream_ring_ = nullptr;      // 32-slot double-buffered streaming ring for zero-thrash prefill
    std::unique_ptr<MoeHostTier> vram_lru_;
    std::unique_ptr<MoeHostTier> host_lru_;
    std::vector<void*> host_chunks_;
    int slots_per_host_chunk_ = 0;
    void* h_staging_slab_ = nullptr;     // pinned host staging for no-host-tier fallback
    int staging_slots_ = 0;
    std::vector<int> shard_fds_buf_;
    std::vector<int> shard_fds_dir_;
    std::vector<size_t> shard_align_;
    std::unique_ptr<Hy41ColdExpertPool> cold_pool_;
    std::unique_ptr<Hy41CpuColdMoePool> cpu_cold_pool_;
    std::unique_ptr<Exl3CpuColdMoePool> exl3_cpu_cold_pool_;
    int exl3_cpu_cold_max_ = 0;
    double exl3_cpu_ema_ms_ = 0.16;
    double exl3_bcs_ema_ms_ = 0.26;
    std::vector<Exl3CpuColdTask> exl3_cpu_tasks_;
    std::vector<int> exl3_cpu_miss_lsl_;
    std::vector<int> exl3_gpu_miss_lsl_;
    bool use_cpu_cold_ = true;
    void* h_latent_in_ = nullptr;        // pinned BF16 [16, 1536] for CPU cold-expert input
    void* h_latent_acc_ = nullptr;       // pinned F32  [16, 1536] for CPU cold-expert output
    void* d_moe_cpu_acc_ = nullptr;      // device F32  [16, 1536]
    Hy41GpuRouteKernels gpu_route_k_;
    Hy41GpuRouteScratch gpu_route_scratch_;
    Hy41BcsExpertMover<L0Runtime> bcs_mover_;
    Hy41BcsExpertMover<L0Runtime> bcs_ring_[2];
    uint64_t moe_vram_hits_ = 0;
    uint64_t moe_ram_hits_ = 0;
    uint64_t moe_nvme_reads_ = 0;

    // Scratch buffers
    void* d_tok_ids_ = nullptr;
    void* h_tok_ids_ = nullptr;
    void* d_streams_ = nullptr;          // [M, 4, H]
    void* d_post_ = nullptr;             // [M, 4] f32
    void* d_post_alt_ = nullptr;         // [M, 4] f32 (double-buffered for zero-UB restrict bridge kernels)
    void* d_collapsed_ = nullptr;        // [M, H]
    void* d_norm_ = nullptr;             // [M, H]
    void* d_q_a_ = nullptr;              // [M, q_lora]
    void* d_q_a_norm_ = nullptr;         // [M, q_lora]
    void* d_q_b_ = nullptr;              // [M, max_local_heads * 256]
    void* d_q_full_ = nullptr;           // [M, max_local_heads * 576]
    void* d_kv_a_ = nullptr;             // [M, 576]
    void* d_kv_norm_ = nullptr;          // [M, 512]
    void* d_attn_gate_ = nullptr;        // [M, max_local_heads * 256]
    void* d_attn_latent_ = nullptr;      // [M, max_local_heads * 512]
    void* d_mla_split_meta_ = nullptr;   // [kHy41MaxVerifyK, max_head_splits] float2
    void* d_mla_split_acc_ = nullptr;    // [kHy41MaxVerifyK, max_head_splits, 512] f32
    void* d_attn_out_ = nullptr;         // [M, max_local_heads * 256]
    void* d_sub_out_ = nullptr;          // [M, H]
    void* d_sub_norm_ = nullptr;         // [M, H]
    void* d_idx_q_ = nullptr;            // [M, 16 * 128]
    void* d_idx_hw_ = nullptr;           // [M, 16]
    void* d_idx_tk_ = nullptr;           // [M, 128]
    void* d_idx_scores_ = nullptr;       // [M, max_seq / 4] f32
    void* d_idx_table_ = nullptr;        // [M, index_topk] int32
    void* d_idx_lens_ = nullptr;         // [M] int32
    void* d_dense_g_ = nullptr;          // [M, local_inter]
    void* d_dense_u_ = nullptr;          // [M, local_inter]
    void* d_dense_act_ = nullptr;        // [M, local_inter]
    void* d_moe_latent_in_ = nullptr;    // [M, 1536]
    void* d_moe_expert_h_ = nullptr;     // [M, 1536]
    void* d_moe_latent_acc_ = nullptr;   // [M, 1536] f32
    void* d_moe_latent_out_ = nullptr;   // [M, 1536] bf16
    void* d_moe_routed_ = nullptr;       // [M, H]
    void* d_moe_topk_ids_ = nullptr;     // [M, top_k] int32
    void* d_moe_topk_w_ = nullptr;       // [M, top_k] f32
    void* d_moe_grp_tids_ = nullptr;     // [M * top_k] int32
    void* d_moe_grp_tw_ = nullptr;       // [M * top_k] f32
    void* d_engram_raw_ = nullptr;       // [M, 16 * 96]
    void* d_engram_norm_ = nullptr;      // [M, 16 * 96]
    void* d_engram_k_ = nullptr;         // [M, 4 * H]
    void* d_engram_v_ = nullptr;         // [M, H]
    void* d_engram_mask_ = nullptr;      // [M] int32
    void* d_logits_ = nullptr;           // [max_verify_k * local_vocab] f32
    void* d_wg_max_val_ = nullptr;
    void* d_wg_max_idx_ = nullptr;
    void* d_out_tok_ = nullptr;
    void* d_topk_val_ = nullptr;
    void* d_topk_idx_ = nullptr;
    void* d_mass_part_ = nullptr;
    void* d_mass_out_ = nullptr;

    std::vector<int32_t> h_topk_ids_;
    std::vector<float> h_topk_w_;
    std::vector<int64_t> h_engram_rows_;
    std::vector<float> h_idx_scores_;
    std::vector<int32_t> h_idx_table_;
    std::vector<int32_t> h_idx_lens_;
    // Zero-sync pinned host buffers for DFly2.1 DSA indexer table (filled via async D2H in run_attention)
    int32_t* h_last_dsa_idx_row_ = nullptr;
    int32_t* h_last_dsa_idx_len_ = nullptr;

    // Persistent hot-expert profile (--moe-hot-profile) + reusable EXL3 slab scratch (zero per-token heap churn)
    std::unique_ptr<MoeHotProfile> hot_profile_;
    std::vector<int> exl3_e_count_;
    std::vector<int> exl3_hit_lsl_;
    std::vector<int> exl3_miss_lsl_;
    std::vector<int> exl3_experts_;
    std::vector<int> exl3_lsl_to_idx_;
    std::vector<int> exl3_first_;
    std::vector<int> exl3_cur_;
    std::vector<int> exl3_hit_vslots_;
    std::vector<int> exl3_miss_vslots_;
    std::vector<std::pair<int, int>> exl3_tok_pairs_;

    // XeFITQ v4.1 native state, kernels, scratch, and per-layer O_DIRECT MoE slab/metadata arenas
    void init_xefitq_moe(const SafetensorsStore& store, const std::string& kernel_dir);
    bool xefitq_active_ = false;
    std::unique_ptr<XeFitqV4EngineState> xefitq_state_;
    XeFitqV4Kernels xefitq_kernels_;
    Exl3PrefillDtype xefitq_prefill_policy_ = Exl3PrefillDtype::Auto;
    void* xf_h16_ = nullptr;
    size_t xf_h16_bytes_ = 0;
    void* xf_a8_ = nullptr;
    size_t xf_a8_bytes_ = 0;
    void* xf_sx_ = nullptr;
    size_t xf_sx_bytes_ = 0;
    void* xf_strip_ = nullptr;
    size_t xf_strip_bytes_ = 0;
    std::vector<XeFitqMoeSlabLayout> xf_moe_slabs_;
    std::vector<XeFitqMoeMetaArena> xf_moe_meta_;
};

// 2-GPU Tensor Parallel + Expert Parallel (TP=2, EP=2) lockstep runner with P2P AllReduce & DFly2.1.
class Hy41TpGroup {
public:
    Hy41TpGroup(std::array<L0Runtime*, 2> runtimes, const std::string& model_dir,
                const std::string& kernel_dir, const Hy41Options& opt);
    ~Hy41TpGroup();
    Hy41TpGroup(const Hy41TpGroup&) = delete;
    Hy41TpGroup& operator=(const Hy41TpGroup&) = delete;

    const Hy41Config& config() const { return ranks_[0]->config(); }
    int max_seq() const { return ranks_[0]->max_seq(); }
    int pos() const { return ranks_[0]->pos(); }
    bool has_dfly() const { return ranks_[0]->has_dfly(); }
    Hy41DflyDrafter* dfly() { return ranks_[0]->dfly(); }
    void reset();
    void save_hot_profile();

    int prefill(const int32_t* tokens, int n, const SamplingParams& sp, Sampler& sampler,
                bool sample_last = true, std::vector<float>* out_logits = nullptr,
                const std::function<bool(int)>& on_progress = {});
    int decode_step(int32_t token_id, const SamplingParams& sp, Sampler& sampler,
                    std::vector<float>* out_logits = nullptr);

    std::vector<int32_t> propose_dfly(int32_t anchor_tok);
    void verify_block(const int32_t* block_tokens, int K, std::vector<float>& out_full_logits);
    Hy41DflyVerifyResult verify_block_greedy_gpu(const int32_t* block_tokens, int K,
                                                 int emitted_so_far, int max_tokens,
                                                 bool stop_on_eos, const std::set<int>& eos_ids);
    Hy41DflyVerifyResult verify_block_sampled_gpu(const int32_t* block_tokens, int K,
                                                  const SamplingParams& sp, Sampler& sampler,
                                                  int emitted_so_far, int max_tokens,
                                                  bool stop_on_eos, const std::set<int>& eos_ids);
    void rollback_to(int new_pos, int commit_row_idx);

    uint64_t moe_vram_hits() const;
    uint64_t moe_ram_hits() const;
    uint64_t moe_nvme_reads() const;

private:
    enum class Cmd : int { None = 0, Prefill, ProposeDfly, Verify, VerifyArgmax, VerifyTop64Mass, ReadLogitsRow, Rollback, Reset, Stop };
    void worker_loop();
    void dispatch_rank1(Cmd cmd);
    void wait_rank1();

    std::unique_ptr<Hy41TpComm> comm_;
    std::unique_ptr<Hy41TpGraphCoordinator> graph_coord_;
    std::array<std::unique_ptr<Hy41Engine>, 2> ranks_;

    std::mutex cmd_mu_;
    std::condition_variable cmd_cv_, done_cv_;
    std::thread worker1_;
    Cmd cur_cmd_ = Cmd::None;
    std::atomic<uint64_t> cmd_gen_{0};
    std::atomic<bool> worker_busy_{false};
    std::atomic<int> cmd_waiters_{0};
    std::atomic<int> done_waiters_{0};
    std::exception_ptr worker_err_;

    // Shared command payload for rank 1
    const int32_t* cmd_tokens_ = nullptr;
    int cmd_n_ = 0;
    int cmd_cur_pos_ = 0;
    bool cmd_sample_last_ = false;
    bool cmd_want_logits_ = false;
    float cmd_temp_ = 0.0f;
    int cmd_row_idx_ = 0;
    SamplingParams cmd_sp_{};
    int32_t cmd_anchor_tok_ = 0;
    std::vector<float> rank1_logits_;
    std::array<float, 16> rank1_argmax_vals_{};
    std::array<int32_t, 16> rank1_argmax_ids_{};
    std::array<GpuTop64Mass, 16> rank1_top64_{};
    int cmd_new_pos_ = 0;
    int cmd_commit_row_ = 0;
};

// Unified multi-GPU wrapper supporting 1x GPU, --pp N|auto, and --tp 2 (+ DFly2.1).
class Hy41Pipeline {
public:
    Hy41Pipeline(std::vector<L0Runtime*> runtimes, const std::string& model_dir,
                 const std::string& kernel_dir, const Hy41Options& opt, bool use_tp = false);

    const Hy41Config& config() const { return tp_group_ ? tp_group_->config() : stages_.front()->config(); }
    int max_seq() const { return tp_group_ ? tp_group_->max_seq() : stages_.front()->max_seq(); }
    int pos() const { return tp_group_ ? tp_group_->pos() : pos_; }
    bool has_dfly() const {
        if (tp_group_) return tp_group_->has_dfly();
        return stages_.size() == 1 && stages_[0]->has_dfly();
    }
    Hy41DflyDrafter* dfly() {
        if (tp_group_) return tp_group_->dfly();
        return (stages_.size() == 1) ? stages_[0]->dfly() : nullptr;
    }
    void reset();
    void save_hot_profile();

    int prefill(const int32_t* tokens, int n, const SamplingParams& sp, Sampler& sampler,
                bool sample_last = true, std::vector<float>* out_logits = nullptr,
                const std::function<bool(int)>& on_progress = {});
    int decode_step(int32_t token_id, const SamplingParams& sp, Sampler& sampler,
                    std::vector<float>* out_logits = nullptr);

    std::vector<int32_t> propose_dfly(int32_t anchor_tok);
    void verify_block(const int32_t* block_tokens, int K, std::vector<float>& out_full_logits);
    Hy41DflyVerifyResult verify_block_greedy_gpu(const int32_t* block_tokens, int K,
                                                 int emitted_so_far, int max_tokens,
                                                 bool stop_on_eos, const std::set<int>& eos_ids);
    Hy41DflyVerifyResult verify_block_sampled_gpu(const int32_t* block_tokens, int K,
                                                  const SamplingParams& sp, Sampler& sampler,
                                                  int emitted_so_far, int max_tokens,
                                                  bool stop_on_eos, const std::set<int>& eos_ids);
    void rollback_to(int new_pos, int commit_row_idx);

    uint64_t moe_vram_hits() const;
    uint64_t moe_ram_hits() const;
    uint64_t moe_nvme_reads() const;

private:
    std::unique_ptr<Hy41TpGroup> tp_group_;
    std::vector<std::unique_ptr<Hy41Engine>> stages_;
    std::vector<uint16_t> stage_buf_;
    int pos_ = 0;
    int max_chunk_ = 256;
};

}  // namespace xe2
