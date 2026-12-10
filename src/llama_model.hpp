// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "l0_runtime.hpp"
#include "safetensors.hpp"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace xe2 {

struct LlamaConfig {
    std::string model_type = "llama";
    int hidden_size = 0;
    int intermediate_size = 0;
    int num_layers = 0;
    int num_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 128;
    int vocab_size = 0;
    float rms_norm_eps = 1e-5f;
    double rope_theta = 10000.0;
    bool tie_word_embeddings = false;
    bool has_qk_norm = false;
    int default_had_block = 128;
    uint64_t had_seed = 101;
};

struct LlamaPackedLinear {
    void* q_pack = nullptr;    // [K/8, N] int32
    void* u_pack = nullptr;    // [K/64, N] int16
    void* d_row  = nullptr;    // [N] float32
    void* bias_corr = nullptr; // optional [N] float32
    int K = 0;
    int N = 0;
    int had_block = 128;
    int bits = 4;
};

struct LlamaLayerWeights {
    void* input_layernorm = nullptr;
    void* post_attention_layernorm = nullptr;
    void* q_norm = nullptr; // optional (Qwen3)
    void* k_norm = nullptr; // optional (Qwen3)
    LlamaPackedLinear qkv_proj;
    LlamaPackedLinear o_proj;
    LlamaPackedLinear mlp_gate_up;
    LlamaPackedLinear mlp_down;

    void* k_cache = nullptr; // [max_seq, Hkv, D] BF16 or INT8
    void* v_cache = nullptr; // [max_seq, Hkv, D] BF16 or INT8
    void* k_scale = nullptr; // [max_seq, Hkv] FP32 when kv_int8_
    void* v_scale = nullptr; // [max_seq, Hkv] FP32 when kv_int8_
};

// Generic dense Llama / Qwen2 / Qwen3 / Nanbeige / Mistral XeBit4 (hf_int4_g16) engine.
class LlamaDenseEngine {
public:
    L0Runtime& l0_;
    LlamaConfig cfg_;
    int max_seq_ = 32768;
    int max_batch_ = 128;
    int max_decode_batch_ = 8;
    int max_splits_ = 128;
    bool kv_int8_ = false;
    bool use_graph_replay_ = true;
    bool imm_dirty_ = false;

    ze_module_handle_t mod_xe2_ = nullptr;
    ze_module_handle_t mod_dec_ = nullptr;
    ze_module_handle_t mod_xmx_ = nullptr;

    ze_kernel_handle_t k_embed_ = nullptr;
    ze_kernel_handle_t k_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_add_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_res_add_ = nullptr;
    ze_kernel_handle_t k_qkv_rope_ = nullptr;
    ze_kernel_handle_t k_qkv_rope_i8_ = nullptr;
    ze_kernel_handle_t k_attn_dec_ = nullptr;
    ze_kernel_handle_t k_attn_pre_ = nullptr;
    ze_kernel_handle_t k_attn_dec_i8_ = nullptr;
    ze_kernel_handle_t k_attn_pre_i8_ = nullptr;
    ze_kernel_handle_t k_attn_s2_ = nullptr;
    ze_kernel_handle_t k_silu_mul_ = nullptr;
    ze_kernel_handle_t k_lm_head_xmx_ = nullptr;
    ze_kernel_handle_t k_argmax_s1_ = nullptr;
    ze_kernel_handle_t k_argmax_s2_ = nullptr;
    ze_kernel_handle_t k_topk_s1_ = nullptr;
    ze_kernel_handle_t k_topk_s2_ = nullptr;

    ze_kernel_handle_t k_dec128_[9]{};
    ze_kernel_handle_t k_dec64_[9]{};
    ze_kernel_handle_t k_fwht128_actq_ = nullptr;
    ze_kernel_handle_t k_fwht64_actq_ = nullptr;
    ze_kernel_handle_t k_fwht128_actq16_ = nullptr;
    ze_kernel_handle_t k_fwht64_actq16_ = nullptr;
    ze_kernel_handle_t k_dpas_m8_sk4_128_ = nullptr;
    ze_kernel_handle_t k_dpas_m16_sk4_128_ = nullptr;
    ze_kernel_handle_t k_dpas_m16_sk4_ = nullptr;
    ze_kernel_handle_t k_dpas_m32_sk4_ = nullptr;
    ze_kernel_handle_t k_dpas_m64_ = nullptr;
    ze_kernel_handle_t k_dpas_m128_wg8_ = nullptr;
    ze_kernel_handle_t k_dpas_m128_ = nullptr;

    std::unordered_map<int, void*> signs_by_k_;
    void* embed_tokens_ = nullptr;
    void* lm_head_ = nullptr;
    void* final_norm_ = nullptr;
    void* d_inv_freq_ = nullptr;
    void* d_dummy_ = nullptr;
    std::vector<LlamaLayerWeights> layers_;

    // Reusable activation scratch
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
    void* d_wg_max_val_ = nullptr;
    void* d_wg_max_idx_ = nullptr;
    void* d_out_tok_ = nullptr;
    void* d_logits_ = nullptr;

    void* d_xi8_ = nullptr;
    void* d_sx_ = nullptr;
    void* d_ci32_dummy_ = nullptr;

    int* h_tok_ids_ = nullptr;
    int* h_positions_ = nullptr;
    int* h_out_tok_ = nullptr;
    int host_ring_idx_ = 0;

    ze_command_list_handle_t graph_m1_[6]{};
    ze_command_list_handle_t graph_verify_[9][6]{};
    bool verify_w4a8_ = false;
    void* d_topk_part_val_ = nullptr;
    void* d_topk_part_idx_ = nullptr;
    void* d_topk_val_ = nullptr;
    void* d_topk_idx_ = nullptr;
    int* h_graph_tok_ = nullptr;
    int* h_graph_pos_ = nullptr;
    int* h_graph_out_ = nullptr;
    int num_lm_wg_ = 0;

    LlamaDenseEngine(L0Runtime& l0, const std::string& kernel_dir,
                     const std::string& model_dir, int max_seq = 32768, bool kv_int8 = false);

    void forward_batch(const int* tok_ids, const int* positions, int M,
                       int* out_next_tokens, bool compute_lm_head = true,
                       float* dump_last_logits = nullptr);

    void read_topk_logits(int rows, int K, float* out_val, int* out_idx);
    void read_all_logits(float* dst, int rows) {
        l0_.d2h(dst, d_logits_, (size_t)rows * cfg_.vocab_size * sizeof(float));
        l0_.sync();
    }

private:
    void load_kernels(const std::string& kernel_dir);
    void load_config_and_weights(const std::string& model_dir);
    void alloc_scratch_and_kv();
    void record_m1_graphs();
    ze_command_list_handle_t get_or_record_verify_graph(int M, int bucket);
    void launch_dense_linear(const LlamaPackedLinear& lin, void* x, void* out, int M);
    void enqueue_step_body(int M, int num_splits, bool compute_lm_head, void* logits_ptr);
};

} // namespace xe2
