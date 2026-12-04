#pragma once
#include "l0_runtime.hpp"
#include "safetensors.hpp"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace xe2 {

struct Qwen3HybridConfig {
    std::string model_type = "qwen3_5";
    int hidden_size = 5120;
    int intermediate_size = 17408;
    int num_layers = 64;
    int num_heads = 24;
    int num_kv_heads = 4;
    int head_dim = 256;
    int rotary_dim = 64;
    int vocab_size = 248320;
    float rms_norm_eps = 1e-6f;
    double rope_theta = 10000000.0;
    bool tie_word_embeddings = false;
    bool attn_output_gate = true;

    // GDN (linear_attention) geometry
    int gdn_num_k_heads = 16;
    int gdn_k_head_dim = 128;
    int gdn_num_v_heads = 48;
    int gdn_v_head_dim = 128;
    int gdn_conv_kernel = 4;

    uint64_t had_seed = 101;
    std::vector<bool> is_linear; // true => GDN linear_attention, false => full_attention
};

struct Q3PackedLinear {
    void* q_pack = nullptr;
    void* u_pack = nullptr;
    void* d_row  = nullptr;
    void* bias_corr = nullptr;
    int K = 0;
    int N = 0;
    int had_block = 128;
    int bits = 4;
};

struct Q3LayerWeights {
    bool is_linear = false;
    void* input_layernorm = nullptr;          // (1+w) BF16 [H]
    void* post_attention_layernorm = nullptr; // (1+w) BF16 [H]

    // GDN linear_attention weights & persistent states
    Q3PackedLinear in_proj_qkvz; // [H -> C_qkv + Hv*Dv (+ 2*Hv if ab_fused)]
    Q3PackedLinear in_proj_ab;   // [H -> 2*Hv] (unused when ab_fused)
    bool ab_fused = false;
    Q3PackedLinear gdn_out_proj; // [Hv*Dv -> H]
    void* conv1d_w = nullptr;    // BF16 [C_qkv, 4]
    void* A_log = nullptr;       // FP32 [Hv]
    void* dt_bias = nullptr;     // FP32 [Hv]
    void* gdn_norm_w = nullptr;  // BF16 [Dv] (plain w, NOT 1+w!)
    void* S_state = nullptr;     // FP32 [Hv, 128, 128]
    void* conv_ring = nullptr;   // BF16 [16, C_qkv]
    void* raw_qkv_save = nullptr;// BF16 [8, C_qkv] (for speculative verify->commit)
    void* ab_save = nullptr;     // BF16 [8, 2*Hv]

    // Full attention weights & KV cache
    Q3PackedLinear qkv_gate_proj;// [H -> Hq*2*D + 2*Hkv*D]
    Q3PackedLinear attn_o_proj;  // [Hq*D -> H]
    void* q_norm = nullptr;      // (1+w) BF16 [D]
    void* k_norm = nullptr;      // (1+w) BF16 [D]
    void* k_cache = nullptr;     // BF16 [max_seq, Hkv, D]
    void* v_cache = nullptr;     // BF16 [max_seq, Hkv, D]

    // Dense SwiGLU MLP
    Q3PackedLinear mlp_gate_up;
    Q3PackedLinear mlp_down;
};

// Qwen3.5 / Qwen3.6 / Qwen3.8 Hybrid GDN + Full-Attention XeBit4 Engine (ADR-006).
class Qwen3HybridEngine {
public:
    L0Runtime& l0_;
    Qwen3HybridConfig cfg_;
    int max_seq_ = 32768;
    int max_batch_ = 128;
    int max_decode_batch_ = 8;
    int max_splits_ = 128;
    bool use_graph_replay_ = true;
    bool imm_dirty_ = false;

    ze_module_handle_t mod_xe2_ = nullptr;
    ze_module_handle_t mod_gdn_ = nullptr;
    ze_module_handle_t mod_dec_ = nullptr;
    ze_module_handle_t mod_xmx_ = nullptr;
    ze_module_handle_t mod_x3_dec_ = nullptr;
    ze_module_handle_t mod_x3_xmx_ = nullptr;
    std::string xebit_tier_ = "XeBit4";

    ze_kernel_handle_t k_embed_ = nullptr;
    ze_kernel_handle_t k_rmsnorm_1pw_ = nullptr;
    ze_kernel_handle_t k_add_rmsnorm_1pw_ = nullptr;
    ze_kernel_handle_t k_add_rmsnorm_1pw_tap_ = nullptr;
    ze_kernel_handle_t k_res_add_ = nullptr;
    ze_kernel_handle_t k_gdn_conv_ = nullptr;
    ze_kernel_handle_t k_gdn_step_ = nullptr;
    ze_kernel_handle_t k_gdn_norm_gate_ = nullptr;
    ze_kernel_handle_t k_qkv_gate_rope_ = nullptr;
    ze_kernel_handle_t k_attn_gate_mul_ = nullptr;
    ze_kernel_handle_t k_attn_dec_ = nullptr;
    ze_kernel_handle_t k_attn_pre_ = nullptr;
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
    ze_kernel_handle_t k_x3_dec128_m1_ = nullptr;
    ze_kernel_handle_t k_x3_dec64_m1_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m8_128_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m16_128_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m32_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m64_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m128_wg8_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m128_ = nullptr;

    std::unordered_map<int, void*> signs_by_k_;
    void* embed_tokens_ = nullptr;
    void* lm_head_ = nullptr;
    void* final_norm_ = nullptr;
    void* d_inv_freq_ = nullptr;
    void* d_dummy_ = nullptr;
    std::vector<Q3LayerWeights> layers_;

    // Reusable activation scratch
    void* d_tok_ids_ = nullptr;
    void* d_positions_ = nullptr;
    void* d_hidden_ = nullptr;
    void* d_norm_ = nullptr;
    void* d_qkvz_ = nullptr;     // [M, C_qkv + Hv*Dv]
    void* d_qkv_conv_ = nullptr; // [M, C_qkv]
    void* d_ab_ = nullptr;       // [M, 2*Hv]
    void* d_gdn_o_ = nullptr;    // [M, Hv*Dv]
    void* d_gdn_y_ = nullptr;    // [M, Hv*Dv]
    void* d_qkv_gate_ = nullptr; // [M, Hq*2*D + 2*Hkv*D]
    void* d_q_ = nullptr;        // [M, Hq*D]
    void* d_gate_ = nullptr;     // [M, Hq*D]
    void* d_attn_out_ = nullptr; // [M, Hq*D]
    void* d_mid_o_ = nullptr;
    void* d_mid_ml_ = nullptr;
    void* d_o_out_ = nullptr;    // [M, H]
    void* d_mlp_gu_ = nullptr;   // [M, 2*I]
    void* d_mlp_act_ = nullptr;  // [M, I]
    void* d_mlp_out_ = nullptr;  // [M, H]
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
    ze_command_list_handle_t graph_verify_[9][6]{}; // lazy-recorded verify graphs for M=2..8 x 6 split buckets
    bool verify_w4a8_ = false;                      // opt-in W4A8 verify arm (default: W4A16 16-bit digit-split DPAS)
    bool use_dpas_m1_ = false;                      // match verify DPAS numerics at M=1 for exact ndiff=0 parity
    std::vector<int> aux_tap_layers_;               // 0-based post-layer residual tap IDs (e.g. {5,19,33,47,61})
    void* d_aux_taps_ = nullptr;                    // BF16 [max_batch_, num_taps * H]
    void* d_topk_part_val_ = nullptr;               // FP32 [max_decode_batch_, 128 * 64]
    void* d_topk_part_idx_ = nullptr;               // I32  [max_decode_batch_, 128 * 64]
    void* d_topk_val_ = nullptr;                    // FP32 [max_decode_batch_, 64]
    void* d_topk_idx_ = nullptr;                    // I32  [max_decode_batch_, 64]
    int* h_graph_tok_ = nullptr;
    int* h_graph_pos_ = nullptr;
    int* h_graph_out_ = nullptr;
    int num_lm_wg_ = 0;
    int c_qkv_ = 0;

    Qwen3HybridEngine(L0Runtime& l0, const std::string& kernel_dir,
                      const std::string& model_dir, int max_seq = 32768);

    void reset_state();

    void forward_batch(const int* tok_ids, const int* positions, int M,
                       int* out_next_tokens, bool compute_lm_head = true,
                       float* dump_last_logits = nullptr, bool is_verify = false);

    // Commit n_commit accepted tokens from speculative verify scratch onto S_state & conv_ring
    void commit_gdn_state(int pos0, int n_commit);

    void enable_aux_taps(const std::vector<int>& layer_ids);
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
    void launch_dense_linear(const Q3PackedLinear& lin, void* x, void* out, int M);
    void enqueue_step_body(int M, int num_splits, bool compute_lm_head, void* logits_ptr, bool is_verify);
};

} // namespace xe2
