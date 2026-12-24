// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Hy4.1-flash built-in DFly2.1 5-layer speculative drafter (0.85B, K=8, fuse012, INT4 g128 logit_correction,
// FP8 128x128 private lm_head, reusing target DSA KV caches of layers [25, 29, 33, 37, 41]).

#include "hy41_config.hpp"
#include "l0_runtime.hpp"
#include "safetensors.hpp"
#include "sampler.hpp"
#include "spec_adaptive_backoff.hpp"

#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace xe2 {

struct Hy41DflyLinear {
    void* w = nullptr;         // BF16 [N, K] or FP8 E4M3 [N, K]
    void* scale = nullptr;     // BF16 [ceil(N/128), ceil(K/128)] when is_fp8
    void* scale_f32 = nullptr; // F32  [ceil(N/128), ceil(K/128)] for XMX FP8 DPAS
    int N = 0;
    int K = 0;
    bool is_fp8 = false;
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

    // Gated Absorbed MLA (reuses target DSA layer's KV cache)
    Hy41DflyLinear q_a_proj;                  // BF16 [q_lora, H]
    void* q_a_layernorm = nullptr;            // BF16 [q_lora]
    Hy41DflyLinear q_b_proj;                  // FP8  [n_heads * 256, q_lora]
    Hy41DflyLinear kv_a_proj_with_mqa;        // BF16 [576, H]
    void* kv_a_layernorm = nullptr;           // BF16 [512]
    void* kv_b_weight = nullptr;              // BF16 [n_heads * 448, 512]
    Hy41DflyLinear linear_gate;               // FP8  [n_heads * 256, H]
    Hy41DflyLinear o_proj;                    // FP8  [H, n_heads * 256]
    void* learnable_sink = nullptr;           // F32  [n_heads] (converted from BF16 if stored BF16)

    // Dense FP8 SwiGLU MLP (inter = 9216)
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

class Hy41DflyDrafter {
public:
    Hy41DflyDrafter(L0Runtime& l0,
                    const Hy41Config& cfg,
                    const SafetensorsStore& store,
                    const std::string& kernel_dir,
                    void* shared_embed_tokens,
                    void* shared_lm_head_bf16,
                    void* d_inv_freq_dsa,
                    int max_seq);
    ~Hy41DflyDrafter();
    Hy41DflyDrafter(const Hy41DflyDrafter&) = delete;
    Hy41DflyDrafter& operator=(const Hy41DflyDrafter&) = delete;

    bool ready() const { return ready_; }
    int block_size() const { return cfg_.dfly.block_size; }
    int num_draft_tokens() const { return std::max(0, cfg_.dfly.block_size - 1); }
    int num_layers() const { return cfg_.dfly.num_hidden_layers; }
    const std::vector<int>& target_kv_layers() const { return cfg_.dfly.target_kv_layers; }
    SpecAdaptiveBackoff& backoff() { return backoff_; }
    const SpecAdaptiveBackoff& backoff() const { return backoff_; }

    // Propose up to (block_size - 1) draft tokens from `anchor_tok` at sequence position `pos`.
    // - `target_hidden_dev`: BF16 [H] device pointer (target post-final_norm hidden state for anchor step).
    // - `target_kv_caches`: `num_layers()` device pointers to target DSA KV caches for `target_kv_layers()`.
    // - `target_idx_tables` / `target_idx_lens`: optional host sparse-index rows from target DSA layers
    //   at `pos - 1` when `pos + block_size > index_topk` (when empty, attends densely over [0 .. pos + row]).
    std::vector<int32_t> propose(int32_t anchor_tok,
                                 void* target_hidden_dev,
                                 const std::vector<void*>& target_kv_caches,
                                 int pos,
                                 const std::vector<const int32_t*>& target_idx_tables = {},
                                 const std::vector<int>& target_idx_lens = {});

private:
    void load_kernels(const std::string& kernel_dir);
    void load_weights(const SafetensorsStore& store);
    void alloc_scratch();
    void free_all();
    void launch_linear(const Hy41DflyLinear& lin, void* x, void* y, int M);
    void run_layer(int layer_idx, int B, int pos, void* target_kv_cache, int use_indices);

    L0Runtime& l0_;
    Hy41Config cfg_;
    int max_seq_ = 32768;
    bool ready_ = false;
    bool use_fuse012_ = false;
    bool has_post_proj_norm_ = false;
    SpecAdaptiveBackoff backoff_;

    // Borrowed non-owning device pointers from Hy41Engine
    void* embed_tokens_ = nullptr;
    void* shared_lm_head_bf16_ = nullptr;
    void* d_inv_freq_dsa_ = nullptr;

    // Modules & kernels
    ze_module_handle_t mod_dfly_ = nullptr;
    ze_module_handle_t mod_hy41_128_ = nullptr;
    ze_module_handle_t mod_glm5_ = nullptr;
    ze_module_handle_t mod_mg_ = nullptr;
    ze_module_handle_t mod_xe2_ = nullptr;

    ze_kernel_handle_t k_embed_block_ = nullptr;
    ze_kernel_handle_t k_fuse012_prep_ = nullptr;
    ze_kernel_handle_t k_fuse012_apply_ = nullptr;
    ze_kernel_handle_t k_lc_prep_ = nullptr;
    ze_kernel_handle_t k_lc_gate_up_ = nullptr;
    ze_kernel_handle_t k_lc_down_ = nullptr;
    ze_kernel_handle_t k_lc_out_add_ = nullptr;
    ze_kernel_handle_t k_dfly_fp8_lm_head_ = nullptr;

    // Shared Hy4.1 / Xe2 kernels
    ze_kernel_handle_t k_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_rope_ = nullptr;
    ze_kernel_handle_t k_kv_store_ = nullptr;
    ze_kernel_handle_t k_mla_absorb_q_ = nullptr;
    ze_kernel_handle_t k_mla_attn_ = nullptr;
    ze_kernel_handle_t k_mla_out_gate_ = nullptr;
    ze_kernel_handle_t k_fp8_linear_ = nullptr;
    ze_kernel_handle_t k_fp8_xmx_ = nullptr;
    ze_kernel_handle_t k_bf16_linear_ = nullptr;
    ze_kernel_handle_t k_bf16_xmx_ = nullptr;
    ze_kernel_handle_t k_bf16_lm_head_ = nullptr;
    ze_kernel_handle_t k_swiglu_ = nullptr;
    ze_kernel_handle_t k_add_bf16_ = nullptr;
    ze_kernel_handle_t k_argmax_s1_ = nullptr;
    ze_kernel_handle_t k_argmax_s2_ = nullptr;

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

    // Private FP8 lm_head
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

    // Scratch buffers (sized for B = cfg_.dfly.block_size)
    void* d_block_ids_ = nullptr;      // int32 [B]
    void* d_draft_ids_ = nullptr;      // int32 [B]
    void* d_hidden_ = nullptr;         // BF16 [B, H]
    void* d_norm_ = nullptr;           // BF16 [B, H]
    void* d_fuse_cat_ = nullptr;       // BF16 [2 * H]
    void* d_fuse_out_ = nullptr;       // BF16 [H]
    void* d_q_a_ = nullptr;            // BF16 [B, q_lora]
    void* d_q_a_norm_ = nullptr;       // BF16 [B, q_lora]
    void* d_q_b_ = nullptr;            // BF16 [B, n_heads * 256]
    void* d_q_full_ = nullptr;         // BF16 [B, n_heads * 576]
    void* d_kv_a_ = nullptr;           // BF16 [B, 576]
    void* d_kv_norm_ = nullptr;        // BF16 [B, 512]
    void* d_attn_gate_ = nullptr;      // BF16 [B, n_heads * 256]
    void* d_attn_latent_ = nullptr;    // BF16 [B, n_heads * 512]
    void* d_attn_out_ = nullptr;       // BF16 [B, n_heads * 256]
    void* d_sub_out_ = nullptr;        // BF16 [B, H]
    void* d_sub_norm_ = nullptr;       // BF16 [B, H]
    void* d_mlp_g_ = nullptr;          // BF16 [B, dfly_inter]
    void* d_mlp_u_ = nullptr;          // BF16 [B, dfly_inter]
    void* d_mlp_act_ = nullptr;        // BF16 [B, dfly_inter]
    void* d_idx_table_ = nullptr;      // int32 [B, index_topk]
    void* d_idx_lens_ = nullptr;       // int32 [B]
    void* d_base_logits_ = nullptr;    // F32  [B - 1, vocab_size]
    void* d_step_logits_ = nullptr;    // F32  [vocab_size]
    void* d_lc_cat_ = nullptr;         // BF16 [2 * H]
    void* d_lc_act_ = nullptr;         // BF16 [lc_inter]
    void* d_lc_low_ = nullptr;         // BF16 [lc_rank]
    void* d_wg_max_val_ = nullptr;     // F32  [4096]
    void* d_wg_max_idx_ = nullptr;     // int32 [4096]

    std::vector<int32_t> h_block_ids_;
    std::vector<int32_t> h_idx_table_;
    std::vector<int32_t> h_idx_lens_;
};

}  // namespace xe2
