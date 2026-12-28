// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "l0_runtime.hpp"
#include "lfm3_config.hpp"
#include "safetensors.hpp"
#include "sampler.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace xe2 {

struct Lfm3Linear {
    void* bf16_w = nullptr;  // [N, K] BF16, row-major; attn_gate is zero-padded to N=32
    int K = 0;
    int N = 0;
};

struct Lfm3LayerWeights {
    void* operator_norm = nullptr;
    void* post_operator_norm = nullptr;
    void* ffn_norm = nullptr;
    void* post_ffn_norm = nullptr;
    void* q_norm = nullptr;
    void* k_norm = nullptr;
    bool is_attention = false;
    bool is_sliding = false;
    Lfm3Linear qkv_proj;
    Lfm3Linear attn_gate;
    Lfm3Linear o_proj;
    Lfm3Linear conv_in;
    Lfm3Linear conv_out;
    void* conv_w = nullptr;      // [H, 1, 7] BF16, used as [H,7]
    void* conv_w_lh = nullptr;   // [7, H] BF16 transposed coalesced weights
    void* conv_state = nullptr;  // [32, H] BF16 rollback-safe position ring
    Lfm3Linear mlp_gate_up;
    Lfm3Linear mlp_down;
    void* k_cache = nullptr;     // [max_seq, Hkv, 128] BF16
    void* v_cache = nullptr;     // [max_seq, Hkv, 128] BF16
};

class Lfm3DFlash2Drafter;

// Dense LiquidAI LFM3 hybrid short-conv/attention target engine, BF16 only.
class Lfm3Engine {
public:
    L0Runtime& l0_;
    Lfm3Config cfg_;
    int max_seq_ = 32768;
    int max_batch_ = 2048;
    int max_decode_batch_ = 16;
    int max_logits_rows_ = 16;
    bool use_graph_replay_ = true;
    bool imm_dirty_ = false;

    ze_module_handle_t mod_xe2_ = nullptr;
    ze_module_handle_t mod_xe2_128_ = nullptr;
    ze_module_handle_t mod_lfm_ = nullptr;
    ze_module_handle_t mod_q4_ = nullptr;

    ze_kernel_handle_t k_embed_ = nullptr;
    ze_kernel_handle_t k_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_qkv_rope_ = nullptr;
    ze_kernel_handle_t k_attn_dec_ = nullptr;
    ze_kernel_handle_t k_attn_pre_ = nullptr;
    ze_kernel_handle_t k_attn_pre_xmx_ = nullptr;
    ze_kernel_handle_t k_attn_pre_gqa4_xmx_ = nullptr;
    ze_kernel_handle_t k_attn_s2_ = nullptr;
    ze_kernel_handle_t k_silu_mul_ = nullptr;
    ze_kernel_handle_t k_lm_head_xmx_ = nullptr;
    ze_kernel_handle_t k_lm_head_i8_row_ = nullptr;
    ze_kernel_handle_t k_argmax_s1_ = nullptr;
    ze_kernel_handle_t k_argmax_s2_ = nullptr;
    ze_kernel_handle_t k_topk_s1_ = nullptr;
    ze_kernel_handle_t k_topk_s2_ = nullptr;
    ze_kernel_handle_t k_mass_s1_ = nullptr;
    ze_kernel_handle_t k_mass_s2_ = nullptr;
    ze_kernel_handle_t k_conv_prefill_ = nullptr;
    ze_kernel_handle_t k_conv_state_update_ = nullptr;
    ze_kernel_handle_t k_conv_fused_small_l7_ = nullptr;
    ze_kernel_handle_t k_conv_prefill_tiled_l7_ = nullptr;
    ze_kernel_handle_t k_attn_gate_mul_ = nullptr;
    ze_kernel_handle_t k_attn_gate_mul_vec_ = nullptr;
    ze_kernel_handle_t k_sandwich_fused_ = nullptr;
    ze_kernel_handle_t k_linear_m16_ = nullptr;
    ze_kernel_handle_t k_bf16_gemm_fast_ = nullptr;
    ze_kernel_handle_t k_bf16_gemm_v2_ = nullptr;
    ze_kernel_handle_t k_bf16_actq_i8_ = nullptr;
    ze_kernel_handle_t k_bf16_w_strip_i8_ = nullptr;
    ze_kernel_handle_t k_i8_gemm_s8s8_ = nullptr;
    ze_kernel_handle_t k_copy_taps_ = nullptr;
    ze_kernel_handle_t k_zipf_lmh_k4_m16_ = nullptr;
    ze_kernel_handle_t k_zipf_lmh_k3p5_m16_ = nullptr;
    ze_kernel_handle_t k_zipf_lmh_k6_m16_ = nullptr;
    bool use_int8_prefill_ = false;
    size_t pre_wi8_bytes_ = 0;

    void* embed_tokens_ = nullptr;
    void* lm_head_ = nullptr;
    void* lm_head_i8_w_ = nullptr;
    void* lm_head_i8_sc_ = nullptr;
    bool use_int8_lmh_ = false;
    void* final_norm_ = nullptr;
    void* d_inv_freq_full_ = nullptr;
    void* d_inv_freq_sliding_ = nullptr;
    void* d_dummy_ = nullptr;
    std::vector<Lfm3LayerWeights> layers_;

    void* d_tok_ids_ = nullptr;
    void* d_positions_ = nullptr;
    void* d_hidden_ = nullptr;
    void* d_norm_ = nullptr;
    void* d_qkv_ = nullptr;
    void* d_q_ = nullptr;
    void* d_attn_out_ = nullptr;
    void* d_mid_o_ = nullptr;
    void* d_mid_ml_ = nullptr;
    void* d_o_out_ = nullptr;
    void* d_mlp_gu_ = nullptr;
    void* d_mlp_act_ = nullptr;
    void* d_mlp_out_ = nullptr;
    void* d_attn_gate_ = nullptr;
    void* d_conv_bcx_ = nullptr;
    void* d_conv_y_ = nullptr;
    void* d_pre_ai8_ = nullptr;
    void* d_pre_sx_ = nullptr;
    void* d_pre_wi8_ = nullptr;
    void* d_pre_wsc_ = nullptr;
    void* d_wg_max_val_ = nullptr;
    void* d_wg_max_idx_ = nullptr;
    void* d_out_tok_ = nullptr;
    void* d_logits_ = nullptr;

    // DFlash2 target taps: post-FFN residuals at exact zero-based layers [2,6,10,18,22], [M,5H] BF16.
    std::vector<int> aux_tap_layers_;
    void* d_aux_taps_ = nullptr;

    int* h_tok_ids_ = nullptr;
    int* h_positions_ = nullptr;
    int* h_out_tok_ = nullptr;
    int host_ring_idx_ = 0;

    ze_command_list_handle_t graph_m1_ = nullptr;
    ze_command_list_handle_t graph_verify_[17]{};       // immutable key M, no drifting split bucket
    ze_command_list_handle_t graph_m1_topk_ = nullptr;
    ze_command_list_handle_t graph_verify_topk_[17]{};
    ze_command_list_handle_t graph_verify_mass_[17]{};  // forward + top-K + mass + D2H, one sync
    float graph_mass_temp_ = -1.0f;
    bool graph_mass_ready_ = false;
    int graph_mass_rows_ = 0;
    bool graph_topk64_valid_ = false;
    int graph_topk64_rows_ = 0; // rows held in h_topk_* by the last graph/eager forward
    void* d_topk_part_val_ = nullptr;
    void* d_topk_part_idx_ = nullptr;
    void* d_topk_val_ = nullptr;
    void* d_topk_idx_ = nullptr;
    void* d_mass_part_ = nullptr;
    void* d_mass_ = nullptr;
    int* h_graph_tok_ = nullptr;
    int* h_graph_pos_ = nullptr;
    int* h_graph_out_ = nullptr;
    float* h_topk_val_ = nullptr;
    int* h_topk_idx_ = nullptr;
    float* h_mass_ = nullptr;
    int num_lm_wg_ = 0;

    std::unique_ptr<Lfm3DFlash2Drafter> drafter_;
    struct XeFitqState;
    std::unique_ptr<XeFitqState> xefitq_;

    Lfm3Engine(L0Runtime& l0, const std::string& kernel_dir,
               const std::string& model_dir, int max_seq = 32768,
               const std::string& draft_dir = "", bool graph = true,
               bool int8_lm_head = false);
    ~Lfm3Engine();

    bool is_xefitq() const noexcept { return xefitq_ != nullptr; }
    void launch_embed(void* d_tok_ids, void* d_out, int M);
    void launch_lm_head(void* norm_in, void* logits_out, int lm_M);

    // General prefill/decode entry used by the serial session. Positions must be contiguous.
    void forward_batch(const int* tok_ids, const int* positions, int M,
                       int* out_next_tokens, bool compute_lm_head = true,
                       float* dump_last_logits = nullptr, bool want_topk = false,
                       float verify_mass_temp = -1.0f);

    void enqueue_step_body(int M, bool compute_lm_head, void* logits_ptr, bool want_topk = false);
    void enable_aux_taps(const std::vector<int>& layer_ids);
    void reset_state();
    void read_topk_logits(int rows, int K, float* out_val, int* out_idx);
    // One row of the last forward's logits (D2H + sync); used only when a GPU top-K row cannot certify the penalties.
    void read_logits_row(int row, float* dst);
    void read_top64_and_mass(float temperature, GpuTop64Mass& out);
    void read_top64_and_mass_row(int row, float temperature, GpuTop64Mass& out);
    void read_top64_and_mass_batch(int rows, float temperature, GpuTop64Mass* out);
    void read_all_logits(float* dst, int rows) {
        l0_.d2h(dst, d_logits_, (size_t)rows * cfg_.vocab_size * sizeof(float));
        l0_.sync();
    }

private:
    void load_kernels(const std::string& kernel_dir);
    void load_config_and_weights(const std::string& model_dir, const std::string& kernel_dir, bool int8_lm_head);
    void alloc_scratch_and_kv();
    ze_command_list_handle_t get_or_record_graph(int M, bool topk);
    ze_command_list_handle_t get_or_record_mass_graph(int M, float temperature);
    void launch_dense_linear(const Lfm3Linear& lin, void* x, void* out, int M);
};

} // namespace xe2
