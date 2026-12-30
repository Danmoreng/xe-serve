// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "lfm3_model.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace xe2 {

struct Lfm3DfLayer {
    void* input_layernorm = nullptr;
    void* post_attention_layernorm = nullptr;
    void* q_norm = nullptr;
    void* k_norm = nullptr;
    void* attn_base_kernel = nullptr;
    void* mlp_base_kernel = nullptr;
    Lfm3Linear attn_conv_proj;
    Lfm3Linear mlp_conv_proj;
    Lfm3Linear qkv_proj;
    Lfm3Linear kv_proj_ctx;
    Lfm3Linear o_proj;
    Lfm3Linear mlp_gate_up;
    Lfm3Linear mlp_down;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
};

// BF16 full-vocab LFM3 DFlash2 block drafter. The chain selector is deterministic and host-side,
// exactly as the native LiquidAI reference; no reduced vocabulary or tree drafting is involved.
class Lfm3DFlash2Drafter {
public:
    Lfm3Engine& target_;
    L0Runtime& l0_;
    Lfm3DFlash2Config cfg_;
    int ring_cap_ = 128000;
    int window_ = 128016;

    ze_module_handle_t mod_df2_ = nullptr;
    ze_module_handle_t mod_q4df_ = nullptr;
    ze_kernel_handle_t k_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_add_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_gconv_ = nullptr;
    ze_kernel_handle_t k_ctx_kv_ = nullptr;
    ze_kernel_handle_t k_qkv_rope_ = nullptr;
    ze_kernel_handle_t k_blk_attn_ = nullptr;
    ze_kernel_handle_t k_attn_merge_ = nullptr;
    ze_kernel_handle_t k_topk16_s1_ = nullptr;
    ze_kernel_handle_t k_topk16_s2_ = nullptr;

    void* fc_weight_ = nullptr;
    void* hidden_norm_w_ = nullptr;
    void* final_norm_w_ = nullptr;
    void* sel_hidden_proj_ = nullptr;
    void* d_inv_freq_ = nullptr;
    std::vector<Lfm3DfLayer> layers_;
    std::vector<uint16_t> h_pred_cb_;
    std::vector<uint16_t> h_succ_cb_;

    void* d_fc_out_ = nullptr;
    void* d_ctx_norm_ = nullptr;
    void* d_ctx_kv_ = nullptr;
    void* d_h_ = nullptr;
    void* d_norm_ = nullptr;
    void* d_conv_coeff_ = nullptr;
    void* d_conv_out_ = nullptr;
    void* d_qkv_ = nullptr;
    void* d_q_ = nullptr;
    void* d_kb_ = nullptr;
    void* d_vb_ = nullptr;
    void* d_attn_part_o_ = nullptr;
    void* d_attn_part_ml_ = nullptr;
    void* d_attn_out_ = nullptr;
    void* d_o_out_ = nullptr;
    void* d_mlp_gu_ = nullptr;
    void* d_mlp_act_ = nullptr;
    void* d_mlp_out_ = nullptr;
    void* d_logits_ = nullptr;
    void* d_topk_part_val_ = nullptr;
    void* d_topk_part_idx_ = nullptr;
    void* d_cand_val_ = nullptr;
    void* d_cand_idx_ = nullptr;
    void* d_sel_hproj_ = nullptr;
    int* d_anchor_ = nullptr;
    int* h_anchor_ = nullptr;
    int* h_block_ids_ = nullptr;
    int* d_block_ids_ = nullptr;
    float* h_cand_val_ = nullptr;
    int* h_cand_idx_ = nullptr;
    uint16_t* h_sel_hproj_ = nullptr;

    ze_command_list_handle_t graph_propose_ = nullptr;
    bool use_graph_ = true;
    struct XeFitqState;
    std::unique_ptr<XeFitqState> xefitq_;

    Lfm3DFlash2Drafter(Lfm3Engine& target, const std::string& kernel_dir, const std::string& draft_dir);
    ~Lfm3DFlash2Drafter();
    int max_draft() const { return cfg_.block_size - 1; }
    void reset_state();
    void ingest_context(int pos0, int n_ctx);
    void propose(int anchor_tok, int anchor_pos, int* draft15_out);

private:
    void load_kernels(const std::string& kernel_dir);
    void load_config_and_weights(const std::string& draft_dir);
    void alloc_scratch();
    void launch_linear(const Lfm3Linear& lin, void* x, void* out, int M);
    void enqueue_ingest_chunk(int pos0, int n_ctx);
    void enqueue_propose();
    void finish_select(int* draft15_out);
};

} // namespace xe2
