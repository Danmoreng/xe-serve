// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "inkling2_model.hpp"
#include "sampler.hpp"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace xe2 {

struct DSparkLayerWeights {
    bool is_local = true;
    int kv_cap = 1216;

    void* dflare_norm_w = nullptr;   // BF16 [2304]
    void* input_ln_w = nullptr;      // BF16 [2304]
    void* post_attn_ln_w = nullptr;  // BF16 [2304]
    void* q_norm_w = nullptr;        // BF16 [128]
    void* k_norm_w = nullptr;        // BF16 [128]
    void* k_norm_ctx_w = nullptr;    // BF16 [128]

    void* qkv_proj = nullptr;        // BF16 [5120, 2304]
    void* kv_proj_ctx = nullptr;     // BF16 [2048, 2304]
    void* o_proj = nullptr;          // BF16 [2304, 3072]
    void* gate_up_proj = nullptr;    // BF16 [18432, 2304]
    void* down_proj = nullptr;       // BF16 [2304, 9216]

    void* k_cache = nullptr;         // BF16 [8, kv_cap, 128]
    void* v_cache = nullptr;         // BF16 [8, kv_cap, 128]
};

class Inkling2DSparkDrafter {
public:
    Inkling2Engine& engine_;
    L0Runtime& l0_;
    int D_ = 2304;
    int I_ = 9216;
    int V_ = 200058;
    int max_seq_ = 32768;
    int ring_cap_ = 1216;
    float eps_ = 1e-6f;
    float softcap_ = 30.0f;

    // Kernels
    ze_module_handle_t mod_ = nullptr;
    ze_kernel_handle_t k_mix_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_ctx_kv_store_ = nullptr;
    ze_kernel_handle_t k_embed_block_ = nullptr;
    ze_kernel_handle_t k_res_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_block_qk_norm_rope_ = nullptr;
    ze_kernel_handle_t k_block_attn_ = nullptr;
    ze_kernel_handle_t k_silu_mul_ = nullptr;
    ze_kernel_handle_t k_markov_ctx_ = nullptr;
    ze_kernel_handle_t k_markov_step_gate_ = nullptr;
    ze_kernel_handle_t k_fold_bias_init_ = nullptr;
    ze_kernel_handle_t k_quant_row_i8_ = nullptr;
    ze_kernel_handle_t k_markov_argmax_i8_s1_ = nullptr;
    ze_kernel_handle_t k_markov_argmax_s2_ = nullptr;
    ze_kernel_handle_t k_markov_logits_i8_ = nullptr;
    ze_module_handle_t mod_xe2_ = nullptr;
    ze_kernel_handle_t k_topk_s1_ = nullptr;
    ze_kernel_handle_t k_topk_s2_ = nullptr;

    // Weights
    void* fuse_alpha_ = nullptr;             // F32  [4, 4]
    void* mask_embed_ = nullptr;             // BF16 [2304]
    void* final_norm_w_ = nullptr;           // BF16 [2304]
    std::vector<DSparkLayerWeights> layers_; // 3 layers

    // Markov head + draft-only INT8 heads (target verify stays 100% BF16!)
    void* markov_dflare_norm_w_ = nullptr;   // BF16 [2304]
    void* markov_w1_ = nullptr;              // BF16 [vocab_padded, 256]
    void* rnn_bias_f32_ = nullptr;           // F32  [768]
    void* w_rec_ = nullptr;                  // BF16 [768, 512]
    void* w_ctx_ = nullptr;                  // BF16 [768, 4608]
    void* fold_w_i8_ = nullptr;              // I8   [V, 256]
    void* fold_sc_ = nullptr;                // F32  [V]
    void* fold_bias_ = nullptr;              // BF16 [V]

    // Scratch buffers
    void* meta_dev_ = nullptr;               // I32  [2]: {anchor_tok, pos_anchor}
    void* ctx_mix_buf_ = nullptr;            // BF16 [max_m, 2304]
    void* ctx_kv_buf_ = nullptr;             // BF16 [max_m, 2048]
    void* f_rnn_buf_ = nullptr;              // BF16 [2304]

    void* x_buf_ = nullptr;                  // BF16 [8, 2304]
    void* res_buf_ = nullptr;                // BF16 [8, 2304]
    void* norm_buf_ = nullptr;               // BF16 [8, 2304]
    void* qkv_buf_ = nullptr;                // BF16 [8, 5120]
    void* attn_out_buf_ = nullptr;           // BF16 [8, 3072]
    void* gate_up_buf_ = nullptr;            // BF16 [8, 18432]
    void* mlp_act_buf_ = nullptr;            // BF16 [8, 9216]
    void* h_draft_buf_ = nullptr;            // BF16 [8, 2304]

    void* base_logits_buf_ = nullptr;        // BF16 [7, V]
    void* markov_ctx_buf_ = nullptr;         // F32  [7, 768]
    void* rnn_state_buf_ = nullptr;          // BF16 [256]
    void* latent_buf_ = nullptr;             // BF16 [256]
    void* prev_tok_dev_ = nullptr;           // I32  [1]
    void* draft_toks_dev_ = nullptr;         // I32  [7]
    void* part_val_buf_ = nullptr;           // F32  [n_parts]
    void* part_idx_buf_ = nullptr;           // I32  [n_parts]
    int n_parts_ = 0;
    void* draft_logits_f32_ = nullptr;       // F32  [V]
    void* topk_part_val_ = nullptr;          // F32  [128 * 64]
    void* topk_part_idx_ = nullptr;          // I32  [128 * 64]
    void* topk_val_ = nullptr;               // F32  [64]
    void* topk_idx_ = nullptr;               // I32  [64]

    std::unordered_map<int, ze_command_list_handle_t> propose_graphs_;
    std::unordered_map<int, ze_command_list_handle_t> propose_prefix_graphs_;

    Inkling2DSparkDrafter(Inkling2Engine& engine,
                          const std::string& kernel_dir,
                          const std::string& model_dir);

    void ingest_taps(int n_tokens, int pos0);
    void propose(int anchor_tok, int pos_anchor, int K, int* draft_out);
    void propose_sampled(int anchor_tok, int pos_anchor, int K,
                         const SamplingParams& sp, Sampler& sampler,
                         int* draft_out,
                         std::vector<int>* q_ids_out,
                         std::vector<float>* q_probs_out);

private:
    void encode_propose_prefix(int K);
    void encode_propose(int K);
};

} // namespace xe2
