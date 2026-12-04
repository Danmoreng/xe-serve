#pragma once
#include "qwen3_hybrid_model.hpp"
#include "sampler.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace xe2 {

struct DFlash2Config {
    int hidden_size = 5120;
    int intermediate_size = 17408;
    int num_layers = 5;
    int num_heads = 32;
    int num_kv_heads = 8;
    int head_dim = 128;
    int vocab_size = 248320;
    int num_target_layers = 64;
    int sliding_window = 2048;
    float rms_norm_eps = 1e-6f;
    double rope_theta = 10000000.0;

    int block_size = 8;
    int mask_token_id = 248070;
    int conv_group_size = 16;
    int conv_kernel_size = 2;
    int selector_rank = 256;
    int selector_top_k = 16;
    float input_embedding_scale = 1.0f;
    std::vector<int> target_layer_ids;
    uint64_t had_seed = 101;
};

struct DFlash2LayerWeights {
    void* input_layernorm = nullptr;          // BF16 [H] (plain w)
    void* post_attention_layernorm = nullptr; // BF16 [H] (plain w)
    void* q_norm = nullptr;                   // BF16 [128] (plain w)
    void* k_norm = nullptr;                   // BF16 [128] (plain w)
    void* attn_base_kernel = nullptr;         // BF16 [2, 2, H]
    void* mlp_base_kernel = nullptr;          // BF16 [2, 2, H]

    Q3PackedLinear attn_conv_proj; // [H -> 2*2*G = 1280]
    Q3PackedLinear mlp_conv_proj;  // [H -> 2*2*G = 1280]
    Q3PackedLinear qkv_proj;       // fused Q+K+V [H -> (Hq+2*Hkv)*128 = 6144]
    Q3PackedLinear kv_proj_ctx;    // fused K+V   [H -> 2*Hkv*128 = 2048]
    Q3PackedLinear o_proj;         // [Hq*128 -> H]
    Q3PackedLinear mlp_gate_up;    // fused gate+up [H -> 2*I]
    Q3PackedLinear mlp_down;       // [I -> H]

    void* k_cache = nullptr;       // BF16 [ring_cap, Hkv, 128]
    void* v_cache = nullptr;       // BF16 [ring_cap, Hkv, 128]
};

class Qwen3DFlash2Drafter {
public:
    Qwen3HybridEngine& target_;
    L0Runtime& l0_;
    DFlash2Config cfg_;
    int ring_cap_ = 2048;

    ze_module_handle_t mod_df2_ = nullptr;
    ze_kernel_handle_t k_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_add_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_embed_blk_ = nullptr;
    ze_kernel_handle_t k_gconv_ = nullptr;
    ze_kernel_handle_t k_ctx_kv_ = nullptr;
    ze_kernel_handle_t k_qkv_rope_ = nullptr;
    ze_kernel_handle_t k_blk_attn_ = nullptr;
    ze_kernel_handle_t k_bf16_m64_ = nullptr;
    ze_kernel_handle_t k_score_edges_ = nullptr;
    ze_kernel_handle_t k_bf16_to_f32_ = nullptr;
    ze_kernel_handle_t k_remap_ids_ = nullptr;

    // Weights
    void* fc_weight_ = nullptr;          // BF16 [H, num_taps * H]
    void* hidden_norm_w_ = nullptr;      // BF16 [H]
    void* final_norm_w_ = nullptr;       // BF16 [H]
    void* sel_hidden_proj_ = nullptr;    // BF16 [256, H]
    void* sel_pred_cb_ = nullptr;        // BF16 [V, 256]
    void* sel_succ_cb_ = nullptr;        // BF16 [V, 256]
    void* d_inv_freq_ = nullptr;         // FP32 [64]
    std::vector<DFlash2LayerWeights> layers_;

    // Optional compact C-INT4 draft-only lm_head (target verify stays 100% BF16!)
    bool has_c_lmhead_ = false;
    Q3PackedLinear c_lmhead_;
    void* d_c_id_map_ = nullptr;         // I32 [c_lmhead_.N]

    // Scratch buffers
    void* d_fc_out_ = nullptr;           // BF16 [max_ctx, H]
    void* d_ctx_norm_ = nullptr;         // BF16 [max_ctx, H]
    void* d_ctx_kv_ = nullptr;           // BF16 [max_ctx, 2*Hkv*128]
    void* d_h_ = nullptr;                // BF16 [8, H]
    void* d_norm_ = nullptr;             // BF16 [8, H]
    void* d_conv_coeff_ = nullptr;       // BF16 [8, 1280]
    void* d_conv_out_ = nullptr;         // BF16 [8, H]
    void* d_qkv_ = nullptr;              // BF16 [8, 6144]
    void* d_q_ = nullptr;                // BF16 [8, Hq, 128]
    void* d_kb_ = nullptr;               // BF16 [8, Hkv, 128]
    void* d_vb_ = nullptr;               // BF16 [8, Hkv, 128]
    void* d_attn_out_ = nullptr;         // BF16 [8, Hq*128]
    void* d_o_out_ = nullptr;            // BF16 [8, H]
    void* d_mlp_gu_ = nullptr;           // BF16 [8, 2*I]
    void* d_mlp_act_ = nullptr;          // BF16 [8, I]
    void* d_mlp_out_ = nullptr;          // BF16 [8, H]
    void* d_c_logits_bf16_ = nullptr;    // BF16 [8, c_lmhead_.N]
    void* d_unary_logits_ = nullptr;     // FP32 [8, V_eff]
    void* d_topk_part_val_ = nullptr;    // FP32 [8, 128 * 16]
    void* d_topk_part_idx_ = nullptr;    // I32  [8, 128 * 16]
    void* d_cand_val_ = nullptr;         // FP32 [8, 16]
    void* d_cand_idx_ = nullptr;         // I32  [8, 16]
    void* d_sel_hproj_ = nullptr;        // BF16 [8, 256]
    void* d_edge_scores_ = nullptr;      // FP32 [8, 16, 16]
    void* d_xi8_ = nullptr;              // I8   [max_ctx, max_k]
    void* d_sx_ = nullptr;               // FP32 [max_ctx]

    int* h_cand_idx_ = nullptr;
    float* h_edge_scores_ = nullptr;

    Qwen3DFlash2Drafter(Qwen3HybridEngine& target,
                        const std::string& kernel_dir,
                        const std::string& draft_dir,
                        const std::string& c_lmhead_path = "");

    void reset_state();
    void ingest_context(int pos0, int n_ctx);
    void propose(int anchor_tok, int anchor_pos, int K,
                 const SamplingParams& sp, Sampler& sampler,
                 int* draft_out, int* q_ids_out = nullptr, float* q_probs_out = nullptr);

private:
    void load_kernels(const std::string& kernel_dir);
    void load_config_and_weights(const std::string& draft_dir, const std::string& c_lmhead_path);
    void alloc_scratch();
    void launch_draft_linear(const Q3PackedLinear& lin, void* x, void* out, int M);
};

} // namespace xe2
