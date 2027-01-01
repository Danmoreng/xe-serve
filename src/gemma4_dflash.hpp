// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "dspine_b16.hpp"
#include "gemma4_model.hpp"
#include "xe_core/linear_desc.hpp"
#include "sampler.hpp"
#include <algorithm>
#include <map>
#include <string>
#include <vector>

namespace xe2 {

// DFlash block drafter for dense Gemma-4 (z-lab/gemma4-12B-it-DFlash: DFlashDraftModel, Qwen3 layers, BF16).
// Reference: z-lab/dflash dflash/model.py (DFlashDraftModel, dflash_generate).
//   context  : concat of target hidden states AFTER target layers target_layer_ids (HF hidden_states[L + 1]),
//              projected by fc, then hidden_norm; every layer projects it with k_proj / v_proj (+ k_norm, RoPE at
//              the context positions) into its own K/V cache.
//   block    : [anchor, mask x K] target token embeddings times the target embed scale (Gemma: bf16(sqrt(H)), as in
//              z-lab/dflash model_mlx.py) times input_embedding_scale (default 1),
//              q/k/v + q_norm/k_norm + RoPE at positions [anchor_pos, anchor_pos + K].
//   attention: sliding layers are causal inside the block with a context window; full layers see every context
//              key and every block key (config is_causal overrides both).
//   logits   : norm -> target tied embedding head -> tanh softcap (final_logit_softcapping).
// Projections run as row-wise INT8 VNNI (XMX DPAS, M <= 8); the draft head is the target BF16 head, or with
// XE_G4DF_COMPACT_V=N a row-wise INT8 VNNI copy of the first N rows of it (q4df_i8_lm_head_inplace_m8: N * H bytes
// per propose instead of V * H * 2). Drafts then come from ids [0, N); the target verify is unchanged.
struct G4DFlashConfig {
    int hidden_size = 3840;
    int intermediate_size = 7680;
    int num_layers = 5;
    int num_heads = 32;
    int num_kv_heads = 8;
    int head_dim = 128;
    int vocab_size = 262144;
    int sliding_window = 2048;
    float rms_norm_eps = 1e-6f;
    double rope_theta = 1000000.0;
    int block_size = 16;
    int mask_token_id = 4;
    float final_logit_softcapping = 30.0f;
    float input_embedding_scale = 1.0f;
    std::vector<int> target_layer_ids;
    std::vector<bool> is_sliding; // per draft layer
    std::vector<bool> is_causal;  // per draft layer
    // dspine_config {"transfer": "elementwise_gate", "gate_tensor": "layers.{l}.<name>"}: after every layer, row i
    // of the residual adds g_l * (layer input of row i - 1). Empty = no injection (DFlash).
    std::string dspine_gate_tensor;
};

struct G4DFlashLayer {
    void* input_layernorm = nullptr;          // BF16 [H]
    void* post_attention_layernorm = nullptr; // BF16 [H]
    void* q_norm = nullptr;                   // BF16 [128]
    void* k_norm = nullptr;                   // BF16 [128]
    core::XeLinear qkv;                             // INT8 VNNI [(Hq + 2 Hkv) * 128, H]
    core::XeLinear kv;                              // zero-copy view of qkv's K|V rows (context projection)
    core::XeLinear o;                               // INT8 VNNI [H, Hq * 128]
    core::XeLinear gate_up;                         // INT8 VNNI [2 I, H] (gate rows, then up rows)
    core::XeLinear down;                            // INT8 VNNI [H, I]
    void* k_cache = nullptr;                  // BF16 [ring_cap, Hkv, 128]; INT8 with XE_DF_KV_INT8=1
    void* v_cache = nullptr;                  // BF16 [ring_cap, Hkv, 128]; INT8 with XE_DF_KV_INT8=1
    void* k_scale = nullptr;                  // FP32 [ring_cap, Hkv] (XE_DF_KV_INT8=1)
    void* v_scale = nullptr;                  // FP32 [ring_cap, Hkv] (XE_DF_KV_INT8=1)
    void* inj_gate = nullptr;                 // BF16 [H] (dspine_config only)
    int ring_cap = 0;
    int window = 0;                           // context keys visible to block row b: positions > anchor + b - window
    int causal = 0;                           // 1: block row b sees block rows 0..b only
};

class Gemma4DFlashDrafter {
public:
    Gemma4DFlashDrafter(Gemma4Engine& target, const std::string& kernel_dir, const std::string& draft_dir);
    ~Gemma4DFlashDrafter();

    const G4DFlashConfig& cfg() const { return cfg_; }
    // Drafts per step: the trained block holds the anchor plus block_size - 1 masks; the verify batch holds 8 rows.
    // A 16-row block (XE_DF_B16=1, or XE_G4DF_BLOCK) shapes attention with its extra mask rows; drafts stay <= 7.
    int max_draft() const { return std::min(7, cfg_.block_size - 1); }
    bool b16() const { return b16_; }
    bool kv_int8() const { return kv_i8_; }
    bool m16_proj() const { return m16_proj_; }

    // Project target tap rows r0 .. r0+n-1 of the last forward into the context K/V of every draft layer,
    // for target positions [pos0, pos0 + n). Call only for rows whose tokens are committed.
    void ingest_context(int pos0, int n, int r0);

    // Draft K tokens after anchor_tok at anchor_pos.
    //   q_top_k == 0: greedy drafts (argmax of the draft logits).
    //   q_top_k in 1..64: each draft is sampled from the filtered draft distribution over the draft top-q_top_k
    //   (same temperature / top_p filter as the target); q_ids / q_probs receive that sparse law per row
    //   ([K][q_top_k] ids, probs; q_n[i] entries are valid).
    void propose(int anchor_tok, int anchor_pos, int K, int* draft_out,
                 const SamplingParams* sp = nullptr, Sampler* sampler = nullptr, int q_top_k = 0,
                 std::vector<std::vector<int>>* q_ids = nullptr, std::vector<std::vector<float>>* q_probs = nullptr);

private:
    Gemma4Engine& target_;
    L0Runtime& l0_;
    G4DFlashConfig cfg_;
    int n_taps_ = 0;
    int num_lm_wg_ = 0;

    ze_module_handle_t mod_df2_ = nullptr;      // qwen3_dflash2 (256-GRF): plain norms, embed, context K/V store
    ze_module_handle_t mod_q4df_ = nullptr;     // qwen4_dflash2 (256-GRF): tap gather, block attention, block QKV RoPE
    ze_module_handle_t mod_q4df_128_ = nullptr; // qwen4_dflash2_decode128: INT8 VNNI DPAS M <= 8
    ze_module_handle_t mod_q4_128_ = nullptr;   // qwen4_ops_decode128: row-wise INT8 activation quant
    ze_kernel_handle_t k_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_add_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_ctx_kv_ = nullptr;
    ze_kernel_handle_t k_taps_gather_ = nullptr;
    ze_kernel_handle_t k_taps_gather_dev_ = nullptr; // q4df_taps_gather_dev_bf16 (recorded ingest)
    ze_kernel_handle_t k_ctx_kv_dev_ = nullptr;      // q4df_ctx_kv_norm_rope_store_dev_bf16 (recorded ingest)
    ze_kernel_handle_t k_qkv_rope_ = nullptr;
    ze_kernel_handle_t k_attn_split_ = nullptr;
    ze_kernel_handle_t k_attn_merge_ = nullptr;
    ze_kernel_handle_t k_actq8_ = nullptr;
    ze_kernel_handle_t k_i8_nosplit_ = nullptr;
    ze_kernel_handle_t k_i8_ks8_ = nullptr;
    ze_kernel_handle_t k_i8_ks16_ = nullptr;
    ze_kernel_handle_t k_i8_m16_nosplit_ = nullptr;  // q4df_i8_dpas_m16_nosplit (mod_q4df_128_)
    ze_kernel_handle_t k_i8_m16_ks8_ = nullptr;      // q4df_i8_dpas_m16_ks8 (mod_q4df_128_)
    ze_kernel_handle_t k_i8_m16_ks16_ = nullptr;     // q4df_i8_dpas_m16_ks16 (mod_q4df_128_)
    ze_kernel_handle_t k_silu_mul_ = nullptr;
    ze_kernel_handle_t k_add_rmsnorm_inj_ = nullptr; // dspine_config
    ze_kernel_handle_t k_attn_xmx_bf16_ = nullptr;   // q4df_block_attn_xmx_bf16 (B <= 8, head_dim=128)
    ze_kernel_handle_t k_attn_m16_bf16_ = nullptr;   // q4df_block_attn_xmx_m16_bf16 (B <= 16, head_dim=128)
    ze_kernel_handle_t k_attn_m16_i8_ = nullptr;     // XE_DF_KV_INT8=1 (XMX, reads the INT8 rings)
    ze_kernel_handle_t k_ctx_kv_dev_i8_ = nullptr;   // XE_DF_KV_INT8=1
    ze_kernel_handle_t k_lmh_blk_m8_ = nullptr;      // q4df_i8_lm_head_inplace_m8 (XE_G4DF_COMPACT_V)

    // Weights
    core::XeLinear fc_;                 // INT8 VNNI [H, n_taps * H]
    void* hidden_norm_w_ = nullptr;
    void* final_norm_w_ = nullptr;
    void* d_inv_freq_ = nullptr;  // FP32 [64]
    std::vector<G4DFlashLayer> layers_;

    // Scratch (block rows <= kMaxBlock; context ingest in 8-row slices)
    void* d_ctx_in_ = nullptr;    // BF16 [8, n_taps * H]
    void* d_fc_out_ = nullptr;    // BF16 [8, H]
    void* d_ctx_norm_ = nullptr;  // BF16 [8, H]
    void* d_ctx_kv_ = nullptr;    // BF16 [8, 2 * Hkv * 128]
    void* d_h_ = nullptr;         // BF16 [16, H] residual stream
    void* d_h_alt_ = nullptr;     // BF16 [16, H] DSpine ping-pong partner of d_h_ (dspine_config only)
    void* d_ing_args_ = nullptr;  // I32  [2 * ingest slices] {pos0 + 8 s, 0} (XE_DF_KV_INT8=1)
    int* h_ing_args_ = nullptr;   // pinned mirror of d_ing_args_
    void* d_norm_ = nullptr;      // BF16 [8, H]
    void* d_qkv_ = nullptr;       // BF16 [8, (Hq + 2 Hkv) * 128]
    void* d_q_ = nullptr;         // BF16 [8, Hq, 128]
    void* d_kb_ = nullptr;        // BF16 [8, Hkv, 128]
    void* d_vb_ = nullptr;        // BF16 [8, Hkv, 128]
    void* d_part_o_ = nullptr;    // FP32 [8, Hq, kMaxSplits, 128]
    void* d_part_ml_ = nullptr;   // FP32 [8, Hq, kMaxSplits, 2]
    void* d_attn_out_ = nullptr;  // BF16 [8, Hq * 128]
    void* d_o_out_ = nullptr;     // BF16 [8, H]
    void* d_mlp_gu_ = nullptr;    // BF16 [8, 2 I]
    void* d_mlp_act_ = nullptr;   // BF16 [8, I]
    void* d_mlp_out_ = nullptr;   // BF16 [8, H]
    void* d_xi8_ = nullptr;       // I8   [8, max K]
    void* d_xsx_ = nullptr;       // FP32 [8]
    void* d_anchor_ = nullptr;    // I32  [2] {anchor_pos, anchor_tok}
    void* d_blk_toks_ = nullptr;  // I32  [16] {anchor_tok, mask_tok x (B-1)}
    void* d_logits_ = nullptr;    // FP32 [8, V]
    void* d_wg_val_ = nullptr;    // FP32 [8, num_lm_wg]
    void* d_wg_idx_ = nullptr;    // I32  [8, num_lm_wg]
    void* d_out_tok_ = nullptr;   // I32  [8]
    void* d_tk_part_val_ = nullptr; // FP32 [8, 128 * 64]
    void* d_tk_part_idx_ = nullptr; // I32  [8, 128 * 64]
    void* d_tk_val_ = nullptr;    // FP32 [8, 64]
    void* d_tk_idx_ = nullptr;    // I32  [8, 64]
    int* h_anchor_ = nullptr;     // pinned [2]
    int* h_blk_toks_ = nullptr;   // pinned [16]
    int* h_out_tok_ = nullptr;    // pinned [8]
    float* h_tk_val_ = nullptr;   // pinned [8, 64]
    int* h_tk_idx_ = nullptr;     // pinned [8, 64]

    struct ProposeGraphKey {
        int K = 0;
        int q_top_k = 0;
        int splits_sl = 0;
        int splits_fl = 0;
        bool operator<(const ProposeGraphKey& o) const {
            if (K != o.K) return K < o.K;
            if (q_top_k != o.q_top_k) return q_top_k < o.q_top_k;
            if (splits_sl != o.splits_sl) return splits_sl < o.splits_sl;
            return splits_fl < o.splits_fl;
        }
    };
    bool use_graph_ = true;       // XE_DFLASH_NO_GRAPH=1 / XE_NO_GRAPH=1: eager fallback
    ze_command_list_handle_t graph_ingest_[9] = {}; // [n] for n = 1..8, recorded lazily
    std::map<ProposeGraphKey, ze_command_list_handle_t> graph_propose_;

    static constexpr int kMaxSplits = 16;
    static constexpr int kMaxBlock = 16;
    int draft_block_ = 0; // XE_G4DF_BLOCK or XE_DF_B16=1: 0 = anchor + K rows
    bool b16_ = false;    // XE_DF_B16=1: draft the full trained block, up to 16 rows
    bool kv_i8_ = false;  // XE_DF_KV_INT8=1: INT8 context rings with FP32 per-(slot, kv head) scales
    bool m16_proj_ = true; // XE_DF_M16_PROJ (default 1; =0 falls back to 2x m8 slices)
    bool use_xmx_attn_ = true; // BF16 KV XMX block attention (XE_G4DF_NO_XMX_ATTN=1 rolls back to scalar split)

    // XE_G4DF_COMPACT_V=N (0 = off, else a multiple of 16 in [16, V]): compact INT8 draft head over ids [0, N).
    // Compact row r is token r, so its indices need no remap.
    int compact_v_ = 0;
    core::XeLinear head_i8_;               // INT8 VNNI [compact_v_, H] + FP32 row scales
    void* d_head_blk_ = nullptr;     // I32 [compact_v_ / 16] block table: every entry a copied block
    void* d_head_logits_ = nullptr;  // FP32 [kMaxBlock, compact_v_] raw logits (softcap applied on the host)
    int head_lm_wg_ = 0;             // argmax stage-1 work-groups over compact_v_

    void load_config(const std::string& draft_dir);
    void load_kernels(const std::string& kernel_dir);
    void load_weights(const std::string& draft_dir);
    void alloc_scratch();
    void build_compact_head();
    void launch_proj(void* x, const core::XeLinear& w, void* y, int B);
    void enqueue_ingest_dev(int n);
    ze_command_list_handle_t get_or_record_ingest_graph(int n);
    void enqueue_propose_body(int K, int q_top_k, int splits_sl, int splits_fl);
    ze_command_list_handle_t get_or_record_propose_graph(int K, int q_top_k, int splits_sl, int splits_fl);
};

} // namespace xe2
