// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "dspine_b16.hpp"
#include "qwen3_hybrid_model.hpp"
#include "qwen4_adaptive_k.hpp"
#include "sampler.hpp"
#include <array>
#include <cstdint>
#include <memory>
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
    // dspine_config {"transfer": "elementwise_gate", "gate_tensor": "layers.{l}.<name>"}: after every layer, row i
    // of the residual adds g_l * (layer input of row i - 1). Empty = no injection (DFlash-2).
    std::string dspine_gate_tensor;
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

    void* k_cache = nullptr;       // BF16 [ring_cap, Hkv, 128]; INT8 with XE_DF_KV_INT8=1
    void* v_cache = nullptr;       // BF16 [ring_cap, Hkv, 128]; INT8 with XE_DF_KV_INT8=1
    void* k_scale = nullptr;       // FP32 [ring_cap, Hkv] (XE_DF_KV_INT8=1)
    void* v_scale = nullptr;       // FP32 [ring_cap, Hkv] (XE_DF_KV_INT8=1)
    void* inj_gate = nullptr;      // BF16 [H] (dspine_config only)
};

class Qwen3DFlash2Drafter {
public:
    Qwen3HybridEngine& target_;
    L0Runtime& l0_;
    DFlash2Config cfg_;
    int ring_cap_ = 2048;

    ze_module_handle_t mod_df2_ = nullptr;
    ze_module_handle_t mod_q4df_ = nullptr;
    ze_module_handle_t mod_q4df_128_ = nullptr;
    ze_module_handle_t mod_i8_tiers_ = nullptr;
    ze_kernel_handle_t k_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_add_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_gconv_ = nullptr;
    ze_kernel_handle_t k_ctx_kv_ = nullptr;
    ze_kernel_handle_t k_ctx_kv_dev_ = nullptr;
    ze_kernel_handle_t k_qkv_rope_dev_ = nullptr;
    ze_kernel_handle_t k_blk_attn_xmx_ = nullptr;
    ze_kernel_handle_t k_blk_attn_split_ = nullptr;
    ze_kernel_handle_t k_attn_merge_ = nullptr;
    ze_kernel_handle_t k_bf16_m64_ = nullptr;
    ze_kernel_handle_t k_score_edges_dev_ = nullptr;
    ze_kernel_handle_t k_topk16_s1_ = nullptr;
    ze_kernel_handle_t k_topk16_s2_ = nullptr;
    ze_kernel_handle_t k_head_gather_ = nullptr;
    ze_kernel_handle_t k_bf16_to_f32_ = nullptr;
    ze_kernel_handle_t k_remap_ids_ = nullptr;
    ze_kernel_handle_t k_df_i8_m8_nosplit_ = nullptr;
    ze_kernel_handle_t k_df_i8_m8_ks8_ = nullptr;
    ze_kernel_handle_t k_df_i8_m16_nosplit_ = nullptr;
    ze_kernel_handle_t k_df_i8_m16_ks8_ = nullptr;
    ze_kernel_handle_t k_df_i8_m16_ks16_ = nullptr;
    ze_kernel_handle_t k_i8_prefill_ = nullptr;
    ze_kernel_handle_t k_blk_attn_m16_ = nullptr;     // b16_ without XE_DF_KV_INT8 (XMX attention)
    ze_kernel_handle_t k_blk_attn_m16_i8_ = nullptr;  // XE_DF_KV_INT8=1
    ze_kernel_handle_t k_ctx_kv_dev_i8_ = nullptr;    // XE_DF_KV_INT8=1
    ze_kernel_handle_t k_add_rmsnorm_inj_ = nullptr;  // dspine_config

    enum class HeadKind { CompactCInt4, CompactInt8, TargetInt8, TargetBf16 };
    HeadKind head_kind_ = HeadKind::TargetBf16;

    // Weights
    void* fc_weight_ = nullptr;          // BF16 [H, num_taps * H] (when !fc_is_i8_)
    Q3PackedLinear fc_i8_;               // INT8 VNNI [H, num_taps * H] (default fast ingest)
    bool fc_is_i8_ = false;
    void* hidden_norm_w_ = nullptr;      // BF16 [H]
    void* final_norm_w_ = nullptr;       // BF16 [H]
    void* sel_hidden_proj_ = nullptr;    // BF16 [256, H]
    void* sel_pred_cb_ = nullptr;        // BF16 [V, 256]
    void* sel_succ_cb_ = nullptr;        // BF16 [V, 256]
    void* d_inv_freq_ = nullptr;         // FP32 [64]
    std::vector<DFlash2LayerWeights> layers_;

    // Optional compact C-INT4 draft-only lm_head (--dflash2-lmhead)
    bool has_c_lmhead_ = false;
    Q3PackedLinear c_lmhead_;
    void* d_c_id_map_ = nullptr;         // I32 [c_lmhead_.N]

    // Compact INT8 LRU draft head (default on V > 65536 when target INT8 head fits)
    int head_v_ = 0;
    int static_n_ = 0;
    int ring_n_ = 0;
    int topk16_chunks_ = 0;
    int lm_wg_ = 0;
    void* head_w_ = nullptr;             // INT8 VNNI [head_v / 16, H / 32, 8, 16]
    void* head_sc_ = nullptr;            // FP32 [head_v]
    int*  d_head_ids_ = nullptr;         // I32  [head_v]
    int*  d_head_pairs_ = nullptr;       // I32  [max_gather * 2]
    int*  h_head_pairs_ = nullptr;       // pinned host [max_gather * 2]
    void* d_lm_wg_val_ = nullptr;        // FP32 [8, lm_wg]
    void* d_lm_wg_idx_ = nullptr;        // I32  [8, lm_wg]
    std::vector<int> id_to_slot_;
    struct LruNode { int id = -1, prev = -1, next = -1; };
    std::vector<LruNode> lru_;
    int lru_head_ = -1;
    int lru_tail_ = -1;

    // Scratch & graph-control buffers
    void* d_fc_out_ = nullptr;           // BF16 [max_ctx, H]
    void* d_ctx_norm_ = nullptr;         // BF16 [max_ctx, H]
    void* d_ctx_kv_ = nullptr;           // BF16 [max_ctx, 2*Hkv*128]
    void* d_h_ = nullptr;                // BF16 [rows, H]
    void* d_h_alt_ = nullptr;            // BF16 [rows, H] DSpine ping-pong partner of d_h_ (dspine_config only)
    void* d_mask_rows_ = nullptr;        // BF16 [block_size - 1, H] pre-scaled mask embeddings
    void* d_mask_ids_ = nullptr;         // I32  [block_size - 1]
    void* d_norm_ = nullptr;             // BF16 [8, H]
    void* d_conv_coeff_ = nullptr;       // BF16 [8, 1280]
    void* d_conv_out_ = nullptr;         // BF16 [8, H]
    void* d_qkv_ = nullptr;              // BF16 [8, 6144]
    void* d_q_ = nullptr;                // BF16 [8, Hq, 128]
    void* d_kb_ = nullptr;               // BF16 [8, Hkv, 128]
    void* d_vb_ = nullptr;               // BF16 [8, Hkv, 128]
    void* d_attn_part_o_ = nullptr;      // FP32 [8, Hq, 32, 128]
    void* d_attn_part_ml_ = nullptr;     // FP32 [8, Hq, 32, 2]
    void* d_attn_out_ = nullptr;         // BF16 [8, Hq*128]
    void* d_o_out_ = nullptr;            // BF16 [8, H]
    void* d_mlp_gu_ = nullptr;           // BF16 [8, 2*I]
    void* d_mlp_act_ = nullptr;          // BF16 [8, I]
    void* d_mlp_out_ = nullptr;          // BF16 [8, H]
    void* d_c_logits_bf16_ = nullptr;    // BF16 [8, c_lmhead_.N]
    void* d_unary_logits_ = nullptr;     // FP32 [8, V_eff]
    void* d_topk_part_val_ = nullptr;    // FP32 [8, topk16_chunks * 16] (or 128 * top_k)
    void* d_topk_part_idx_ = nullptr;    // I32  [8, topk16_chunks * 16] (or 128 * top_k)
    void* d_cand_val_ = nullptr;         // FP32 [8, top_k]
    void* d_cand_idx_ = nullptr;         // I32  [8, top_k]
    void* d_sel_hproj_ = nullptr;        // BF16 [8, 256]
    void* d_edge_scores_ = nullptr;      // FP32 [8, top_k, top_k]
    void* d_xi8_ = nullptr;              // I8   [max_ctx, max_k]
    void* d_sx_ = nullptr;               // FP32 [max_ctx]
    int*  d_anchor_ = nullptr;           // I32  [2] {anchor_pos, anchor_tok}
    int*  d_ingest_args_ = nullptr;      // I32  [2] {pos0, r0}
    int*  h_anchor_ = nullptr;           // pinned host I32 [2]
    int*  h_ingest_args_ = nullptr;      // pinned host I32 [2]

    int* h_cand_idx_ = nullptr;
    float* h_edge_scores_ = nullptr;

    static constexpr int kMaxSplitBuckets = 4;
    ze_command_list_handle_t graph_ingest_[9]{};
    ze_command_list_handle_t graph_propose_[kQ4DraftMaxRows][kMaxSplitBuckets]{}; // [K][split bucket]
    uint64_t ingest_seq_ = 0;
    bool use_graph_ = true;
    bool use_xmx_attn_ = true;
    bool adaptive_k_ = false;
    bool async_commit_ = false;
    bool defer_ctx_ = false;
    bool last_propose_was_graph_ = false;
    // XE_DF_B16=1 (or a checkpoint block_size > 8): 16-row propose scratch, and with XMX attention
    // q4df_block_attn_xmx_m16_bf16. On a block_size <= 8 checkpoint the m16 kernel issues the 8-row kernel's
    // operations, so XE_DF_B16=1 there is an exact A/B control.
    bool b16_ = false;
    // XE_DF_KV_INT8=1: INT8 context K/V rings with FP32 per-(slot, kv head) scales, read by the m16 kernel.
    bool kv_i8_ = false;
    // XE_DF_M16_PROJ (default 1; =0 falls back to prefill/m8): single-pass M=9..16 INT8 XMX DPAS fc_i8_.
    bool m16_proj_ = true;
    int draft_rows_ = kDraftSliceRows; // rows of the propose scratch: 8, or 16 with b16_
    std::shared_ptr<Qwen4VerifyCost> verify_cost_;

    Qwen3DFlash2Drafter(Qwen3HybridEngine& target,
                        const std::string& kernel_dir,
                        const std::string& draft_dir,
                        const std::string& c_lmhead_path = "",
                        const std::string& vocab_map_path = "");

    int max_draft() const { return cfg_.block_size - 1; }
    bool b16() const { return b16_; }
    bool kv_int8() const { return kv_i8_; }
    bool m16_proj() const { return m16_proj_; }
    size_t kv_ring_bytes() const;  // one K (or V) ring of one layer
    size_t kv_scale_bytes() const; // its FP32 scales (XE_DF_KV_INT8=1, else 0)
    bool adaptive_k() const { return adaptive_k_; }
    bool async_commit() const { return async_commit_; }
    bool defer_ctx() const { return defer_ctx_; }
    bool last_propose_was_graph() const { return last_propose_was_graph_; }
    std::shared_ptr<Qwen4VerifyCost> verify_cost() const { return verify_cost_; }

    void reset_state();
    void observe_tokens(const int* ids, int n);
    void ingest_wait() { if (ingest_seq_ != 0) { l0_.wait_submission(ingest_seq_); ingest_seq_ = 0; } }
    void ingest_context(int pos0, int n_ctx, bool defer = false);

    bool propose_submit(int anchor_tok, int anchor_pos, int K);
    void propose_finish(int K, const SamplingParams& sp, Sampler& sampler,
                        int* draft_out, int* q_ids_out = nullptr, float* q_probs_out = nullptr,
                        float* conf_out = nullptr);
    void propose(int anchor_tok, int anchor_pos, int K,
                 const SamplingParams& sp, Sampler& sampler,
                 int* draft_out, int* q_ids_out = nullptr, float* q_probs_out = nullptr,
                 float* conf_out = nullptr);

private:
    void load_kernels(const std::string& kernel_dir);
    void load_config_and_weights(const std::string& draft_dir, const std::string& c_lmhead_path);
    void init_compact_head(const std::string& vocab_map_path);
    void put_head_rows(int n);
    void lru_reset();
    void lru_touch(int r);
    void alloc_scratch();
    void launch_draft_linear(const Q3PackedLinear& lin, void* x, void* out, int M);
    void launch_fc_i8(int n_ctx);
    void enqueue_ingest(int n_ctx, bool is_graph);
    void enqueue_propose(int K, int splits);
    void enqueue_ctx_kv_store(const DFlash2LayerWeights& lw, int n_ctx);
    void finish_sample(int K, const SamplingParams& sp, Sampler& sampler,
                       int* draft_out, int* q_ids_out, float* q_probs_out, float* conf_out);
};

} // namespace xe2
