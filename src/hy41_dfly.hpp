// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Hy4.1-flash built-in DFly2.1 5-layer speculative drafter (0.85B, K=8, fuse012, INT4 g128 logit_correction,
// FP8 128x128 private lm_head, reusing target DSA KV caches of layers [25, 29, 33, 37, 41]).
//
// Moonshot capabilities:
//   - Accepts Device USM or Pinned Host USM `shared_embed_tokens` (saves 708 MiB VRAM on Rank 0)
//   - Multi-row weight-reusing FP8 kernels for M<=16 + M>16 XMX threshold (eliminates M=8/9 32-row XMX cliff)
//   - 8-head shared-KV split-KV MLA (`hy41_dfly_mla_attn_g8_split_meta_bf16` + `hy41_mla_attn_g8_reduce_bf16`)
//   - GPU-side sparse index table builder (`hy41_dfly_build_idx_table`, zero host syncs)
//   - GPU-side greedy verifier (`hy41_dfly_verify_from_argmax`, 64 B D2H instead of 4.35 MB logits!)
//   - Optional `offload_lm_head_host` (saves 354 MiB VRAM) & optional TP=2 sharding (~491..668 MiB/GPU)
//   - Zero-sync L0 recorded command-list graph replay via `Hy41StepGraphCache` + `Hy41TpGraphCoordinator`

#include "hy41_config.hpp"
#include "sampler.hpp"
#include "spec_adaptive_backoff.hpp"
#ifndef XE_HY41_DFLY_VERIFY_ONLY
#include "hy41_step_graph.hpp"
#include "hy41_tp.hpp"
#include "l0_runtime.hpp"
#include "safetensors.hpp"
#endif

#include <cstddef>
#include <cstdint>
#include <functional>
#include <set>
#include <string>
#include <vector>

namespace xe2 {

struct Hy41DflyLinear {
    void* w = nullptr;         // BF16 [N, K] or FP8 E4M3 [N, K] (device or pinned Host USM)
    void* scale = nullptr;     // BF16 [ceil(N/128), ceil(K/128)] when is_fp8
    void* scale_f32 = nullptr; // F32  [ceil(N/128), ceil(K/128)] for XMX FP8 DPAS
    int N = 0;
    int K = 0;
    bool is_fp8 = false;
    bool on_host = false;
};

struct Hy41DflyInt4Linear {
    void* w_packed = nullptr;  // uint32 [N, K/8] (8x 4-bit symmetric offset-8)
    void* w_scale = nullptr;   // BF16   [N, K/128]
    int N = 0;
    int K = 0;
};

struct Hy41DflyLayerWeights {
    int layer_idx = 0;
    int target_kv_layer = 0;

    void* input_layernorm = nullptr;          // BF16 [H]
    void* post_proj_norm = nullptr;           // optional BF16 [H]
    void* post_attention_layernorm = nullptr; // BF16 [H]

    // Gated Absorbed MLA (reuses target DSA layer's KV cache; head-sharded when tp_size == 2)
    Hy41DflyLinear q_a_proj;                  // BF16 [q_lora, H]
    void* q_a_layernorm = nullptr;            // BF16 [q_lora]
    Hy41DflyLinear q_b_proj;                  // FP8  [local_heads * 256, q_lora]
    Hy41DflyLinear kv_a_proj_with_mqa;        // BF16 [576, H]
    void* kv_a_layernorm = nullptr;           // BF16 [512]
    void* kv_b_wk_t = nullptr;                // BF16 [local_heads, 512, 192] transposed coalesced W_k^T
    void* kv_b_wv = nullptr;                  // BF16 [local_heads, 256, 512] pure W_v
    Hy41DflyLinear linear_gate;               // FP8  [local_heads * 256, H]
    Hy41DflyLinear o_proj;                    // FP8  [H, local_heads * 256]
    void* learnable_sink = nullptr;           // F32  [local_heads] (converted from BF16 if stored BF16)

    // Dense FP8 SwiGLU MLP (local_inter = 9216 / tp_size)
    Hy41DflyLinear mlp_gate;
    Hy41DflyLinear mlp_up;
    Hy41DflyLinear mlp_down;
};

struct Hy41DflyVerifyResult {
    int accepted = 0;          // accepted draft tokens before bonus (0 <= accepted <= n_drafts)
    int bonus = 0;             // final emitted token when n_commit > 0
    int n_commit = 0;          // target rows [anchor, drafts[0..accepted-1]] to commit (1 + accepted, or 0)
    bool clamped = false;      // true if clamped by EOS or max_tokens
    std::vector<int> emitted;  // exact tokens to emit: drafts[0..accepted-1] + bonus
};

#ifndef XE_HY41_DFLY_VERIFY_ONLY
struct Hy41DflyOptions {
    bool offload_lm_head_host = false;                 // keep private FP8 dfly_lm_head_ in pinned Host USM (saves 354 MiB VRAM)
    bool use_graph = true;                             // enable zero-sync L0 recorded graph replay in propose()
    const uint16_t* host_embed_raw = nullptr;          // optional raw host embed_tokens (pinned if shared_embed_tokens == nullptr)
    int tp_rank = 0;                                   // 0 or 1 for TP=2 sharded DFly2.1
    int tp_size = 1;                                   // 1 (default) or 2 (shards 5 layers + lm_head + lc_out across both GPUs)
    Hy41TpComm* tp_comm = nullptr;                     // shared Hy41TpComm for TP=2 P2P AllReduce & argmax gather
    Hy41TpComm::RankState* tp_state = nullptr;         // rank's linked Hy41TpComm::RankState
    Hy41TpGraphCoordinator* tp_graph_coord = nullptr;  // optional 2-phase TP=2 graph barrier coordinator
};
#endif

// DFly2.1 K=7 adaptive backoff config calibrated to measured M=8 verify (~30 ms) vs M=1 (~17.2 ms)
// break-even (~1.74 tok/step = 10.6% accept): collapse_rate=0.11 stops wasting verify rounds on
// low-acceptance creative spans while recover_rate=0.14 (1/7 = 14.3%) & max_cool=8 (vs legacy 32)
// recover immediately once structured/high-acceptance tokens return.
// Escape hatch: XE_HY41_DFLY_STRICT_BACKOFF=1 restores SpecAdaptiveBackoff::default_config().
inline SpecBackoffConfig hy41_dfly_backoff_config(bool strict_override = false) {
    if (strict_override || env_flag_on("XE_HY41_DFLY_STRICT_BACKOFF")) {
        return SpecAdaptiveBackoff::default_config();
    }
    SpecBackoffConfig cfg = SpecAdaptiveBackoff::default_config();
    cfg.zero_streak_limit = 4;
    cfg.first_cool = 2;
    cfg.max_cool = 8;
    cfg.min_window_rounds = 10;
    cfg.collapse_rate = 0.11;
    cfg.recover_rate = 0.14;
    cfg.ema_alpha = 0.20;
    return cfg;
}

// Bit-exact greedy (ndiff=0) & unbiased sampled verification of a DFly2.1 K-token verify block.
// `target_logits` has shape [(n_drafts + 1), vocab_size] where row i is target logits after verifying token i.
// Always applies `clamp_spec_accepted_tokens` so tokens past EOS or max_tokens never commit to KV/Engram state.
Hy41DflyVerifyResult verify_hy41_dfly_block(const int* drafts,
                                            int n_drafts,
                                            const float* target_logits,
                                            int vocab_size,
                                            const SamplingParams& sp,
                                            Sampler& sampler,
                                            bool greedy,
                                            int emitted_so_far,
                                            int max_tokens,
                                            bool stop_on_eos,
                                            const std::set<int>& eos_ids);

// Bit-exact greedy (ndiff=0) verification directly from GPU-computed argmax token predictions `pred_tokens[0..n_drafts]`.
// Applies `clamp_spec_accepted_tokens` identically to `verify_hy41_dfly_block`.
Hy41DflyVerifyResult verify_hy41_dfly_from_preds(const int* drafts,
                                                 int n_drafts,
                                                 const int* pred_tokens,
                                                 int emitted_so_far,
                                                 int max_tokens,
                                                 bool stop_on_eos,
                                                 const std::set<int>& eos_ids);

// Bit-exact greedy (ndiff=0) TP=2 verification from per-rank GPU argmax `(val, global_id)` arrays of length `n_drafts + 1`.
// Transfers only 72 bytes/rank instead of 4.35 MB logits D2H!
Hy41DflyVerifyResult verify_hy41_dfly_tp2_preds(const int* drafts,
                                                int n_drafts,
                                                const float* r0_vals,
                                                const int32_t* r0_ids,
                                                const float* r1_vals,
                                                const int32_t* r1_ids,
                                                int emitted_so_far,
                                                int max_tokens,
                                                bool stop_on_eos,
                                                const std::set<int>& eos_ids);

// Bit-exact sampled (T > 0) verification of a DFly2.1 K-token verify block from GPU-computed top-64 + logit mass
// (`GpuTop64Mass`, 520 B/row instead of 524 KiB/row full logits D2H — 1,008x less PCIe traffic + 0 CPU full-vocab
// softmax). Supports both 1x GPU (`s1 == nullptr`, `V0 == vocab_size`) and TP=2 (`s1 != nullptr`, `V0 + V1 == vocab`).
// Whenever a row is not strictly certified by the GPU top-64 + mass bound (0 RNG draws consumed), `fetch_full_row(row, buf)`
// fetches ONLY that single row's full vocab logits for exact `Sampler::sample_one`.
Hy41DflyVerifyResult verify_hy41_dfly_from_top64_mass(
    const int* drafts,
    int n_drafts,
    const GpuTop64Mass* s0,
    int V0,
    const GpuTop64Mass* s1,
    int V1,
    const SamplingParams& sp,
    Sampler& sampler,
    const std::function<void(int, std::vector<float>&)>& fetch_full_row,
    int emitted_so_far,
    int max_tokens,
    bool stop_on_eos,
    const std::set<int>& eos_ids,
    int* out_fallback_rows = nullptr);

#ifndef XE_HY41_DFLY_VERIFY_ONLY
class Hy41DflyDrafter {
public:
    static constexpr int kMaxVerifyRows = 16;

    Hy41DflyDrafter(L0Runtime& l0,
                    const Hy41Config& cfg,
                    const SafetensorsStore& store,
                    const std::string& kernel_dir,
                    void* shared_embed_tokens,
                    void* shared_lm_head_bf16,
                    void* d_inv_freq_dsa,
                    int max_seq,
                    const Hy41DflyOptions& opt = {});
    ~Hy41DflyDrafter();
    Hy41DflyDrafter(const Hy41DflyDrafter&) = delete;
    Hy41DflyDrafter& operator=(const Hy41DflyDrafter&) = delete;

    bool ready() const noexcept { return ready_; }
    int block_size() const noexcept { return cfg_.dfly.block_size; }
    int num_draft_tokens() const noexcept { return std::max(0, cfg_.dfly.block_size - 1); }
    int num_layers() const noexcept { return cfg_.dfly.num_hidden_layers; }
    int tp_rank() const noexcept { return tp_rank_; }
    int tp_size() const noexcept { return tp_size_; }
    size_t vram_bytes() const noexcept { return vram_bytes_; }
    size_t host_bytes() const noexcept { return host_bytes_; }
    bool graph_enabled() const noexcept { return graph_cache_.enabled(); }
    Hy41StepGraphCache& graph_cache() noexcept { return graph_cache_; }
    void invalidate_graphs() { graph_cache_.invalidate(); }
    const std::vector<int>& target_kv_layers() const noexcept { return cfg_.dfly.target_kv_layers; }
    SpecAdaptiveBackoff& backoff() noexcept { return backoff_; }
    const SpecAdaptiveBackoff& backoff() const noexcept { return backoff_; }

    // Propose up to (block_size - 1) draft tokens from `anchor_tok` at sequence position `pos`.
    // - `target_hidden_dev`: BF16 [H] device pointer (target post-final_norm hidden state for anchor step).
    // - `target_kv_caches`: `num_layers()` device pointers to target DSA KV caches for `target_kv_layers()`.
    // - `target_idx_tables` / `target_idx_lens`: optional host sparse-index rows from target DSA layers
    //   at `pos - 1` when `pos + block_size > index_topk` (when empty, attends densely over [0 .. pos + row]).
    //   Built on-GPU via `hy41_dfly_build_idx_table` with ZERO mid-step host syncs!
    std::vector<int32_t> propose(int32_t anchor_tok,
                                 void* target_hidden_dev,
                                 const std::vector<void*>& target_kv_caches,
                                 int pos,
                                 const std::vector<const int32_t*>& target_idx_tables = {},
                                 const std::vector<int>& target_idx_lens = {});

    // Zero-D2H sparse-index overload accepting GPU-resident index row & length pointers per DFly layer.
    std::vector<int32_t> propose_with_dev_indices(int32_t anchor_tok,
                                                  void* target_hidden_dev,
                                                  const std::vector<void*>& target_kv_caches,
                                                  int pos,
                                                  const std::vector<void*>& target_idx_rows_dev,
                                                  const std::vector<void*>& target_idx_lens_dev);

    // GPU-side greedy verification for TP=1: runs batched argmax + 1-WG `hy41_dfly_verify_from_argmax`
    // and transfers ONLY 64 bytes D2H instead of 4.35 MB target logits! Bit-exact (ndiff=0) vs CPU verify.
    Hy41DflyVerifyResult verify_greedy_gpu(void* d_target_logits,
                                           const int* drafts,
                                           int n_drafts,
                                           int emitted_so_far,
                                           int max_tokens,
                                           bool stop_on_eos,
                                           const std::set<int>& eos_ids);

    // GPU-side batched argmax outputting `(max_val, global_id)` for `n_rows <= 16` rows of local vocab logits.
    // Used by TP=2 vocab-sharded `verify_block` (transfers only `n_rows * 8` bytes D2H per rank!).
    void argmax_rows_gpu(void* d_local_logits,
                         int n_rows,
                         int local_vocab,
                         int vocab_offset,
                         float* out_vals,
                         int32_t* out_global_ids);

private:
    void load_kernels(const std::string& kernel_dir);
    void load_weights(const SafetensorsStore& store);
    void alloc_scratch();
    void free_all() noexcept;
    void launch_linear(const Hy41DflyLinear& lin, void* x, void* y, int M);
    void run_layer(int layer_idx, int B, int kv_len, int n_splits, void* target_kv_cache, int use_indices,
                   void* src_idx_row, void* src_idx_len);
    void enqueue_backbone_and_lm_head(int B, int kv_len, int n_splits, int n_drafts, void* target_hidden_dev,
                                      const std::vector<void*>& target_kv_caches, int use_indices,
                                      const std::vector<void*>& src_idx_rows,
                                      const std::vector<void*>& src_idx_lens);
    void enqueue_logit_correction_tp1(int B, int n_drafts);
    void enqueue_logit_correction_tp2_p2p(int B, int n_drafts);
    std::vector<int32_t> run_logit_correction_tp2(int B, int n_drafts);
    void sync_layout_gen(void* target_hidden_dev, const std::vector<void*>& target_kv_caches,
                         int use_indices, const std::vector<void*>& src_idx_rows,
                         const std::vector<void*>& src_idx_lens);

    L0Runtime& l0_;
    Hy41Config cfg_;
    Hy41DflyOptions opt_;
    int max_seq_ = 32768;
    int tp_rank_ = 0;
    int tp_size_ = 1;
    int local_heads_ = 0;
    int head_offset_ = 0;
    int local_inter_ = 0;
    int inter_offset_ = 0;
    int local_vocab_ = 0;
    int vocab_offset_ = 0;
    bool ready_ = false;
    bool use_fuse012_ = false;
    bool has_post_proj_norm_ = false;
    bool embed_on_host_usm_ = false;
    size_t vram_bytes_ = 0;
    size_t host_bytes_ = 0;
    SpecAdaptiveBackoff backoff_;
    Hy41StepGraphCache graph_cache_;

    // Track bound pointers so graph cache auto-invalidates if KV/hidden/index pointers change.
    void* last_target_hidden_ = nullptr;
    std::vector<void*> last_target_kv_caches_;
    std::vector<void*> last_src_idx_rows_;
    std::vector<void*> last_src_idx_lens_;
    int last_use_indices_ = -1;

    // Borrowed (or self-pinned Host USM) pointers from Hy41Engine
    void* embed_tokens_ = nullptr;
    void* shared_lm_head_bf16_ = nullptr;
    void* d_inv_freq_dsa_ = nullptr;

    // Modules & kernels
    ze_module_handle_t mod_dfly_ = nullptr;
    ze_module_handle_t mod_hy41_128_ = nullptr;
    ze_module_handle_t mod_hy41_xmx_ = nullptr;
    ze_module_handle_t mod_hy41_xmx_128_ = nullptr;
    ze_module_handle_t mod_glm5_ = nullptr;
    ze_module_handle_t mod_mg_ = nullptr;
    ze_module_handle_t mod_mg_128_ = nullptr;
    ze_module_handle_t mod_xe2_ = nullptr;

    ze_kernel_handle_t k_embed_block_ = nullptr;
    ze_kernel_handle_t k_fuse012_prep_ = nullptr;
    ze_kernel_handle_t k_fuse012_apply_ = nullptr;
    ze_kernel_handle_t k_lc_prep_ = nullptr;
    ze_kernel_handle_t k_lc_gate_up_ = nullptr;
    ze_kernel_handle_t k_lc_down_ = nullptr;
    ze_kernel_handle_t k_lc_out_add_ = nullptr;
    ze_kernel_handle_t k_lc_out_add_argmax_s1_ = nullptr;
    ze_kernel_handle_t k_dfly_fp8_lm_head_ = nullptr;
    ze_kernel_handle_t k_dfly_fp8_linear_mr_ = nullptr;
    ze_kernel_handle_t k_dfly_fp8_lm_head_mr_ = nullptr;
    ze_kernel_handle_t k_dfly_fp8_xmx_m8_ = nullptr;
    ze_kernel_handle_t k_dfly_fp8_xmx_f16_m8_ = nullptr;
    ze_kernel_handle_t k_dfly_fp8_gu_swiglu_xmx_f16_m8_ = nullptr;
    ze_kernel_handle_t k_argmax_val_s2_ = nullptr;
    ze_kernel_handle_t k_tp2_argmax_p2p_ = nullptr;
    ze_kernel_handle_t k_verify_from_argmax_ = nullptr;
    ze_kernel_handle_t k_build_idx_table_ = nullptr;
    ze_kernel_handle_t k_rope_meta_ = nullptr;
    ze_kernel_handle_t k_kv_store_meta_ = nullptr;
    ze_kernel_handle_t k_mla_attn_g8_split_meta_ = nullptr;

    // Shared Hy4.1 / Xe2 kernels
    ze_kernel_handle_t k_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_kv_norm_rope_store_dynpos_ = nullptr;
    ze_kernel_handle_t k_mla_absorb_q_ = nullptr;
    ze_kernel_handle_t k_mla_absorb_q_rope_t_mr_dynpos_ = nullptr;
    ze_kernel_handle_t k_mla_absorb_q_rope_t_xmx_m8_dynpos_ = nullptr;
    ze_kernel_handle_t k_mla_attn_ = nullptr;
    ze_kernel_handle_t k_mla_attn_h1_single_dynpos_ = nullptr;
    ze_kernel_handle_t k_mla_attn_g8_reduce_ = nullptr;
    ze_kernel_handle_t k_mla_out_gate_ = nullptr;
    ze_kernel_handle_t k_mla_out_gate_xmx_ = nullptr;
    ze_kernel_handle_t k_mla_out_gate_xmx_m8_ = nullptr;
    ze_kernel_handle_t k_fp8_linear_ = nullptr;
    ze_kernel_handle_t k_fp8_xmx_ = nullptr;
    ze_kernel_handle_t k_fp8_xmx_512_ = nullptr;
    ze_kernel_handle_t k_bf16_linear_ = nullptr;
    ze_kernel_handle_t k_bf16_xmx_m8_ = nullptr;
    ze_kernel_handle_t k_bf16_xmx_m8_k16_ = nullptr;
    ze_kernel_handle_t k_bf16_xmx_ = nullptr;
    ze_kernel_handle_t k_bf16_lm_head_ = nullptr;
    ze_kernel_handle_t k_swiglu_ = nullptr;
    ze_kernel_handle_t k_add_bf16_ = nullptr;
    ze_kernel_handle_t k_argmax_s1_ = nullptr;
    ze_kernel_handle_t k_argmax_s2_ = nullptr;
    ze_kernel_handle_t k_tp2_ar_p2p_ = nullptr;
    ze_kernel_handle_t k_tp2_barrier_ = nullptr;

    // Owned DFly weights
    std::vector<Hy41DflyLayerWeights> layers_;
    void* final_norm_ = nullptr;
    void* d_dummy_ = nullptr;

    // mtp_fusion (fuse012)
    void* fuse_enorm_ = nullptr;
    void* fuse_hnorm_ = nullptr;
    Hy41DflyLinear fuse_eh_proj_;
    void* fuse_gate0_ = nullptr;
    void* fuse_gate1_ = nullptr;
    void* fuse_gate2_ = nullptr;

    // Private FP8 lm_head (vocab-sharded when tp_size == 2; pinned Host USM when offload_lm_head_host)
    Hy41DflyLinear dfly_lm_head_;

    // INT4 g128 logit_correction
    void* lc_hidden_norm_ = nullptr;
    void* lc_embed_norm_ = nullptr;
    Hy41DflyInt4Linear lc_gate_proj_;
    Hy41DflyInt4Linear lc_up_proj_;
    Hy41DflyInt4Linear lc_down_proj_;
    Hy41DflyInt4Linear lc_out_proj_;
    void* lc_slot_scale_ = nullptr;

    std::vector<void*> owned_dev_ptrs_;
    std::vector<void*> owned_host_ptrs_;

    // Scratch buffers (sized for B = cfg_.dfly.block_size)
    void* d_draft_ids_ = nullptr;       // int32 [B]
    void* d_hidden_ = nullptr;          // BF16 [B, H]
    void* d_norm_ = nullptr;            // BF16 [B, H]
    void* d_fuse_cat_ = nullptr;        // BF16 [2 * H]
    void* d_fuse_out_ = nullptr;        // BF16 [H]
    void* d_q_a_ = nullptr;             // BF16 [B, q_lora]
    void* d_q_a_norm_ = nullptr;        // BF16 [B, q_lora]
    void* d_q_b_ = nullptr;             // BF16 [B, local_heads * 256]
    void* d_q_full_ = nullptr;          // BF16 [B, local_heads * 576]
    void* d_kv_a_ = nullptr;            // BF16 [B, 576]
    void* d_kv_norm_ = nullptr;         // BF16 [B, 512]
    void* d_attn_gate_ = nullptr;       // BF16 [B, local_heads * 256]
    void* d_attn_latent_ = nullptr;     // BF16 [B, local_heads * 512]
    void* d_mla_split_meta_ = nullptr;  // F32  [B * local_heads * 16 * 2]
    void* d_mla_split_acc_ = nullptr;   // F32  [B * local_heads * 16 * 512]
    void* d_attn_out_ = nullptr;        // BF16 [B, local_heads * 256]
    void* d_sub_out_ = nullptr;         // BF16 [B, H]
    void* d_sub_norm_ = nullptr;        // BF16 [B, H]
    void* d_mlp_g_ = nullptr;           // BF16 [B, local_inter]
    void* d_mlp_u_ = nullptr;           // BF16 [B, local_inter]
    void* d_mlp_act_ = nullptr;         // BF16 [B, local_inter]
    void* d_idx_table_ = nullptr;       // int32 [B, index_topk]
    void* d_idx_lens_ = nullptr;        // int32 [B]
    void* d_base_logits_ = nullptr;     // F32  [B - 1, local_vocab]
    void* d_step_logits_ = nullptr;     // F32  [local_vocab]
    void* d_lc_cat_ = nullptr;          // BF16 [2 * H]
    void* d_lc_act_ = nullptr;          // BF16 [lc_inter]
    void* d_lc_low_ = nullptr;          // BF16 [lc_rank]
    void* d_wg_max_val_ = nullptr;      // F32  [max(4096, 16 * ceil(V/1024))]
    void* d_wg_max_idx_ = nullptr;      // int32 [max(4096, 16 * ceil(V/1024))]
    void* d_verify_preds_ = nullptr;    // int32 [kMaxVerifyRows]
    void* d_verify_vals_ = nullptr;     // F32  [kMaxVerifyRows]

    // Pinned Host USM scratch (zero-sync GPU-readable / GPU-writable!)
    int32_t* h_draft_ids_ = nullptr;      // int32 [B]
    int32_t* h_src_idx_rows_ = nullptr;   // int32 [num_layers, index_topk]
    int32_t* h_src_idx_lens_ = nullptr;   // int32 [num_layers]
    int32_t* h_verify_drafts_ = nullptr;  // int32 [kMaxVerifyRows]
    int32_t* h_verify_meta_ = nullptr;    // int32 [kMaxVerifyRows + 4] (64..80 B D2H!)
    float* h_argmax_vals_ = nullptr;      // F32  [kMaxVerifyRows]
    int32_t* h_argmax_ids_ = nullptr;     // int32 [kMaxVerifyRows]
    int32_t* h_tp2_prev_tok_ = nullptr;   // int32 [1] for TP=2 LC chain
};
#endif  // XE_HY41_DFLY_VERIFY_ONLY

}  // namespace xe2
