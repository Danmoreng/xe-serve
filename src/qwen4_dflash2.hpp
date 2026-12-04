#pragma once
#include "qwen4_model.hpp"
#include "sampler.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace xe2 {

// DFlash-2 block drafter for Qwen4-35B-A3B (RadixArk/Qwen4-35B-A3B-Dflash2: DFlash2DraftModel, BF16, 5 layers).
// Context: the HC-mixed attention input of target layer L+1 for each target layer L (feat_tap=1), captured by
// Qwen4Engine::enable_dflash_taps on TP rank 0. The drafter runs on rank 0 only (zero cross-GPU traffic).
struct Q4DFlash2Config {
    int hidden_size = 2048;
    int intermediate_size = 6144;
    int num_layers = 5;
    int num_heads = 16;
    int num_kv_heads = 2;
    int head_dim = 128;
    int vocab_size = 248320;
    int sliding_window = 2048;
    float rms_norm_eps = 1e-6f;
    double rope_theta = 10000000.0;
    bool is_causal = true;
    int block_size = 8;
    int mask_token_id = 248077;
    int conv_group_size = 16;
    int selector_rank = 256;
    int selector_top_k = 16;
    std::vector<int> target_layer_ids;
};

struct Q4DFlash2Layer {
    void* input_layernorm = nullptr;          // BF16 [H] (plain w)
    void* post_attention_layernorm = nullptr; // BF16 [H] (plain w)
    void* q_norm = nullptr;                   // BF16 [128] (plain w)
    void* k_norm = nullptr;                   // BF16 [128] (plain w)
    void* attn_base_kernel = nullptr;         // BF16 [2, 2, H]
    void* mlp_base_kernel = nullptr;          // BF16 [2, 2, H]
    void* attn_conv_proj = nullptr;           // BF16 [4G, H]
    void* mlp_conv_proj = nullptr;            // BF16 [4G, H]
    void* qkv_proj = nullptr;                 // BF16 [(Hq + 2 Hkv) * 128, H]; rows from Hq*128 on = context K|V projection
    void* o_proj = nullptr;                   // BF16 [H, Hq * 128]
    void* gate_up = nullptr;                  // BF16 [2 I, H]
    void* down = nullptr;                     // BF16 [H, I]
    // Default propose path: row-wise INT8 (bits = 8, VNNI). o_proj, gate_up and down then exist only here;
    // qkv_proj keeps its BF16 rows for ingest_context. XE_DFLASH_BF16=1 leaves these empty.
    Q4Linear qkv_i8, o_i8, gate_up_i8, down_i8;
    void* k_cache = nullptr;                  // BF16 [ring_cap, Hkv, 128]
    void* v_cache = nullptr;                  // BF16 [ring_cap, Hkv, 128]
};

class Qwen4DFlash2Drafter {
public:
    Qwen4DFlash2Drafter(Qwen4Engine& target, const std::string& kernel_dir, const std::string& draft_dir);

    const Q4DFlash2Config& cfg() const { return cfg_; }
    int max_draft() const { return cfg_.block_size - 1; }

    void reset_state();
    // Project the taps of the last target forward (tap rows r0 .. r0+n-1) into drafter context K/V
    // for target positions [pos0, pos0 + n). Call only for rows whose tokens are committed.
    void ingest_context(int pos0, int n, int r0);
    // Draft K tokens after anchor_tok (sitting at anchor_pos, no target features yet).
    // q_ids_out / q_probs_out: [K, selector_top_k] draft distribution (for sampled verification).
    void propose(int anchor_tok, int anchor_pos, int K, const SamplingParams& sp, Sampler& sampler,
                 int* draft_out, int* q_ids_out, float* q_probs_out);

private:
    enum class Head { Shadow, TargetInt8, TargetBf16 };

    Qwen4Engine& target_;
    L0Runtime& l0_;
    Q4DFlash2Config cfg_;
    int ring_cap_ = 2048;
    int n_taps_ = 0;
    Head head_ = Head::Shadow;
    int head_v_ = 0;        // draft head vocab (ids [0, head_v_) are global token ids)
    int topk_chunks_ = 0;   // qwen4_topk64_s1 chunks (2048 logits each) covering head_v_
    bool use_i8_ = true;    // XE_DFLASH_BF16=1: BF16 GEMV projections (A/B reference)
    int lm_wg_ = 0;         // target lm-head work-groups (TargetInt8 / TargetBf16)
    int attn_splits_ = 16;  // max key splits for block attention

    ze_module_handle_t mod_df2_ = nullptr;  // qwen3_dflash2 (shared DFlash2DraftModel kernels)
    ze_module_handle_t mod_q4df_ = nullptr; // qwen4_dflash2
    ze_kernel_handle_t k_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_add_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_gconv_ = nullptr;
    ze_kernel_handle_t k_ctx_kv_ = nullptr;
    ze_kernel_handle_t k_qkv_rope_ = nullptr;
    ze_kernel_handle_t k_score_edges_ = nullptr;
    ze_kernel_handle_t k_bf16_to_f32_ = nullptr;
    ze_kernel_handle_t k_taps_gather_ = nullptr;
    ze_kernel_handle_t k_attn_split_ = nullptr;
    ze_kernel_handle_t k_attn_merge_ = nullptr;
    ze_kernel_handle_t k_silu_mul_ = nullptr;
    ze_kernel_handle_t k_topk64_s1_ = nullptr;
    ze_kernel_handle_t k_topk64_s2_ = nullptr;
    ze_kernel_handle_t k_actq8_ = nullptr;
    ze_kernel_handle_t k_i8_dpas_ = nullptr;
    ze_kernel_handle_t k_lmh_actq8_ = nullptr;
    ze_kernel_handle_t k_lmh_i8_ = nullptr;
    ze_kernel_handle_t k_lmh_bf16_ = nullptr;

    // Weights
    void* fc_w_ = nullptr;              // BF16 [H, n_taps * H]
    void* hidden_norm_w_ = nullptr;     // BF16 [H]
    void* final_norm_w_ = nullptr;      // BF16 [H]
    void* sel_hidden_proj_ = nullptr;   // BF16 [256, H]
    void* sel_pred_cb_ = nullptr;       // BF16 [V, 256]
    void* sel_succ_cb_ = nullptr;       // BF16 [V, 256]
    void* d_inv_freq_ = nullptr;        // FP32 [64]
    std::vector<Q4DFlash2Layer> layers_;

    // Scratch
    void* d_ctx_in_ = nullptr;          // BF16 [max_batch, n_taps * H]
    void* d_fc_out_ = nullptr;          // BF16 [max_batch, H]
    void* d_ctx_norm_ = nullptr;        // BF16 [max_batch, H]
    void* d_ctx_kv_ = nullptr;          // BF16 [max_batch, 2 * Hkv * 128]
    void* d_h_ = nullptr;               // BF16 [8, H] residual stream
    void* d_norm_ = nullptr;            // BF16 [8, H]
    void* d_conv_coeff_ = nullptr;      // BF16 [8, 4G]
    void* d_conv_out_ = nullptr;        // BF16 [8, H]
    void* d_qkv_ = nullptr;             // BF16 [8, (Hq + 2 Hkv) * 128]
    void* d_q_ = nullptr;               // BF16 [8, Hq, 128]
    void* d_kb_ = nullptr;              // BF16 [8, Hkv, 128]
    void* d_vb_ = nullptr;              // BF16 [8, Hkv, 128]
    void* d_attn_part_o_ = nullptr;     // FP32 [8, Hq, splits, 128]
    void* d_attn_part_ml_ = nullptr;    // FP32 [8, Hq, splits, 2]
    void* d_attn_out_ = nullptr;        // BF16 [8, Hq * 128]
    void* d_o_out_ = nullptr;           // BF16 [8, H]
    void* d_mlp_gu_ = nullptr;          // BF16 [8, 2 I]
    void* d_mlp_act_ = nullptr;         // BF16 [8, I]
    void* d_mlp_out_ = nullptr;         // BF16 [8, H]
    void* d_logits_bf16_ = nullptr;     // BF16 [8, head_v] (shadow head)
    void* d_logits_ = nullptr;          // FP32 [8, head_v]
    void* d_lm_xi8_ = nullptr;          // I8   [8, H]
    void* d_lm_sx_ = nullptr;           // FP32 [8]
    void* d_lm_wg_val_ = nullptr;       // FP32 [8, lm_wg]
    void* d_lm_wg_idx_ = nullptr;       // I32  [8, lm_wg]
    void* d_topk_part_val_ = nullptr;   // FP32 [8, topk_chunks, 64]
    void* d_topk_part_idx_ = nullptr;   // I32  [8, topk_chunks, 64]
    void* d_xi8_ = nullptr;             // I8   [8, max projection K] (INT8 path)
    void* d_xsx_ = nullptr;             // FP32 [8]
    void* d_cand_val_ = nullptr;        // FP32 [8, top_k]
    void* d_cand_idx_ = nullptr;        // I32  [8, top_k]
    void* d_sel_hproj_ = nullptr;       // BF16 [8, 256]
    void* d_edge_scores_ = nullptr;     // FP32 [8, top_k, top_k]

    uint16_t* h_blk_emb_ = nullptr;     // pinned [8, H]: row 0 = anchor embedding, rows 1..7 = mask embedding
    int* h_cand_idx_ = nullptr;         // pinned [8, top_k]
    float* h_edge_scores_ = nullptr;    // pinned [8, top_k, top_k]

    void load_kernels(const std::string& kernel_dir);
    void load_config(const std::string& draft_dir);
    void load_weights(const std::string& draft_dir);
    void alloc_scratch();
    void enqueue_draft_logits(void* h_rows, int K);
    void launch_proj(void* x, void* w_bf16, const Q4Linear& w_i8, void* y, int B, int N, int K);
};

} // namespace xe2
