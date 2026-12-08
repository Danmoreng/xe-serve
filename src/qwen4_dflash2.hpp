#pragma once
#include "qwen4_adaptive_k.hpp"
#include "qwen4_model.hpp"
#include "sampler.hpp"
#include <cstdint>
#include <memory>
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

struct Q4DFW4 {
    void* words = nullptr;
    void* scales = nullptr;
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
    // qkv_proj keeps its BF16 rows for prefill / BF16 ingest_context. kv_i8 is a zero-copy view of qkv_i8's K|V rows.
    // XE_DFLASH_BF16=1 leaves these empty.
    Q4Linear qkv_i8, kv_i8, o_i8, gate_up_i8, down_i8;
    Q4DFW4 qkv_w4, kv_w4, o_w4, gate_up_w4, down_w4;
    void* k_cache = nullptr;                  // BF16 [ring_cap, Hkv, 128]
    void* v_cache = nullptr;                  // BF16 [ring_cap, Hkv, 128]
    void* blk_k_save = nullptr;               // BF16 [8, Hkv, 128] (2-block chained DFlash-2 only)
    void* blk_v_save = nullptr;               // BF16 [8, Hkv, 128] (2-block chained DFlash-2 only)
};

class Qwen4DFlash2Drafter {
public:
    // target_dir: the target checkpoint (BF16 lm_head.weight rows for compact-head ids beyond this rank's shard).
    // vocab_map: "" or a raw little-endian int32 token id file for the compact draft head (see CompactInt8).
    // enable_chain: allocate 2x sliding-window ring slack + Block-1 KV save buffers for 2-block chained DFlash-2 (K=8..14).
    Qwen4DFlash2Drafter(Qwen4Engine& target, const std::string& kernel_dir, const std::string& draft_dir,
                        const std::string& target_dir, const std::string& vocab_map,
                        const Qwen4DFlash2Drafter* shared_weights = nullptr,
                        bool enable_chain = false);

    const Q4DFlash2Config& cfg() const { return cfg_; }
    int max_draft() const { return cfg_.block_size - 1; }
    bool adaptive_k() const { return adaptive_k_; }     // XE_DFLASH_ADAPTIVE_K (default 1; =0 disables): confidence-calibrated adaptive K stopping rule.
    bool async_commit() const { return async_commit_; } // XE_ASYNC_COMMIT (default 1; =0 disables): single-sync deferred commit + ingest + propose pipeline.
    bool defer_ctx() const { return defer_ctx_; }
    bool chain_enabled() const { return chain_enabled_; }
    int ring_cap() const { return ring_cap_; }
    // Step timing model for adaptive K. Slot drafters share the first drafter's, and it outlives every request.
    Qwen4VerifyCost& verify_cost() { return *verify_cost_; }

    void reset_state();
    size_t kv_snapshot_bytes(int valid_tokens = -1) const;
    void capture_kv_snapshot(std::vector<std::vector<uint8_t>>& k_out,
                             std::vector<std::vector<uint8_t>>& v_out,
                             int valid_tokens = -1);
    void restore_kv_snapshot(const std::vector<std::vector<uint8_t>>& k_in,
                             const std::vector<std::vector<uint8_t>>& v_in);
    // Compact head only: put the ids of a new prompt into the context ring (a no-op for the other heads).
    // Call after reset_state(). propose() adds each anchor token itself.
    void observe_tokens(const int* ids, int n);
    // Project the taps of the last target forward (tap rows r0 .. r0+n-1) into drafter context K/V
    // for target positions [pos0, pos0 + n). Call only for rows whose tokens are committed.
    // defer (honoured with XE_ASYNC_COMMIT=1 on the recorded n <= 8 path): submit without the host wait; the
    // next propose() syncs the replay queue. Every other path runs synchronously.
    void ingest_context(int pos0, int n, int r0, bool defer = false);
    // Draft K tokens after anchor_tok (sitting at anchor_pos, no target features yet).
    // q_ids_out / q_probs_out: [K, selector_top_k] draft distribution (for sampled verification).
    // conf_out (optional): [K] top_prob_t1 of the selector row each draft is drawn from, taken before the draw.
    // Replays one recorded command list per (K, key splits). XE_DFLASH_NO_GRAPH=1, --no-graph and the
    // timestamp profiler enqueue the same commands on the immediate list instead (same bits).
    // Split propose() into GPU submit + host sampling so multi-slot serving (C>=2) can submit all active
    // slots' propose graphs onto the replay queue behind a single sync_replay_queue() call.
    // propose_submit returns true when work was submitted asynchronously on the replay queue (caller must
    // sync the replay queue before propose_finish); returns false when eager path already synced.
    bool propose_submit(int anchor_tok, int anchor_pos, int K);
    void sync_propose() { l0_.sync_queue(); }
    void propose_finish(int K, const SamplingParams& sp, Sampler& sampler,
                        int* draft_out, int* q_ids_out, float* q_probs_out, float* conf_out = nullptr);
    void propose(int anchor_tok, int anchor_pos, int K, const SamplingParams& sp, Sampler& sampler,
                 int* draft_out, int* q_ids_out, float* q_probs_out, float* conf_out = nullptr);
    // 2-Block Chained DFlash-2: stages Block 1's saved self-attention K/V into uncommitted ring slots
    // [blk1_pos .. blk1_pos + blk1_k - 1] (disjoint from the live sliding window since ring_cap >= 2*window)
    // and runs Block 2 anchored at (anchor_tok, blk1_pos + blk1_k) to draft K2 additional tokens.
    void propose_chained(int blk1_pos, int blk1_k, int anchor_tok, int K2,
                         const SamplingParams& sp, Sampler& sampler,
                         int* draft_out, int* q_ids_out, float* q_probs_out, float* conf_out = nullptr);

private:
    size_t kv_ring_bytes(int valid_tokens = -1) const;
    // Bit k (1 <= k <= K): verifying k drafts from the anchor replays a list the target already holds. Every bit
    // is set when the target records no list for this step (eager path, mrope, profiler, engine slot >= 8).
    unsigned recorded_verify_mask(int K, bool topk) const;

    // CompactInt8: an INT8 head over a token subset. Rows [0, static_n_) hold fixed ids (the first ids, or a
    // --dflash-vocab-map prefix); rows [static_n_, head_v_) are a ring of the ids seen last (prompt and anchors)
    // outside the fixed rows, least recently seen evicted first. By default each row is a bit copy of the target
    // INT8 head row. XE_DFLASH_HEAD_W4 requantizes these same rows by groups of 128, including LRU updates.
    enum class Head { Shadow, TargetInt8, TargetBf16, CompactInt8 };
    static constexpr int kMaxSplits = 16; // key splits for block attention

    Qwen4Engine& target_;
    L0Runtime& l0_;
    Q4DFlash2Config cfg_;
    int ring_cap_ = 2048;
    int n_taps_ = 0;
    Head head_ = Head::Shadow;
    int head_v_ = 0;        // draft head rows = global token ids [0, head_v_) (CompactInt8: rows, see slot_id_)
    int topk_chunks_ = 0;   // qwen4_topk64_s1 chunks (2048 logits each) covering head_v_
    int topk16_chunks_ = 0; // lists per row: 1024 logits each, or 128 for the fused head
    bool use_i8_ = true;        // XE_DFLASH_BF16=1: BF16 GEMV projections (A/B reference)
    bool use_w4_ = false, head_w4_ = false, fused_head_ = false, small_xmx_ = false;
    bool use_ingest_i8_ = true; // XE_DFLASH_INGEST_BF16=1: BF16 fc_w_ + kv_proj in ingest_context (n <= 8)
    bool use_fast_proj_ = true; // XE_DFLASH_FAST_PROJ=0: unfused + qwen4_i8_vnni_dpas_m8 (A/B switch)
    bool use_xmx_attn_ = true;  // XE_DFLASH_NO_XMX_ATTN=1: scalar q4df_block_attn_split_bf16 fallback
    bool use_graph_ = true;     // XE_DFLASH_NO_GRAPH=1: eager propose() / ingest_context() (same-session A/B)
    bool use_topk16_ = true;    // XE_DFLASH_TOPK64=1 (or selector_top_k > 16): qwen4_topk64_s1/s2
    bool adaptive_k_ = false;   // XE_DFLASH_ADAPTIVE_K (default 1; =0 disables): confidence-calibrated adaptive K stopping rule.
    // XE_ASYNC_COMMIT (default 1; =0 disables): single-sync deferred commit + ingest + propose pipeline.
    // propose lists then start with a barrier, which orders them after all earlier work on the replay queue.
    bool async_commit_ = false;
    bool defer_ctx_ = false;
    bool chain_enabled_ = false;
    std::shared_ptr<Qwen4VerifyCost> verify_cost_;
    int target_slot_ = 0;       // engine slot this drafter serves: the one selected at its latest ingest_context
    uint64_t ingest_seq_ = 0;   // newest deferred ingest submission (reads h_ingest_args_)
    int lm_wg_ = 0;             // target lm-head work-groups (TargetInt8 / TargetBf16)
    ze_command_list_handle_t graph_propose_[8][kMaxSplits + 1]{}; // [K][splits], recorded on first use
    ze_command_list_handle_t graph_ingest_[17]{};                 // [n] for n = 1..16, recorded on first use

    ze_module_handle_t mod_df2_ = nullptr;      // qwen3_dflash2 (shared DFlash2DraftModel kernels)
    ze_module_handle_t mod_q4df_ = nullptr;     // qwen4_dflash2 (256-GRF)
    ze_module_handle_t mod_q4df_128_ = nullptr; // qwen4_dflash2_decode128 (128-GRF)
    ze_kernel_handle_t k_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_add_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_gconv_ = nullptr;
    ze_kernel_handle_t k_ctx_kv_ = nullptr;
    ze_kernel_handle_t k_qkv_rope_ = nullptr;
    ze_kernel_handle_t k_score_edges_ = nullptr;
    ze_kernel_handle_t k_bf16_to_f32_ = nullptr;
    ze_kernel_handle_t k_taps_gather_ = nullptr;
    ze_kernel_handle_t k_taps_gather_dev_ = nullptr;
    ze_kernel_handle_t k_ctx_kv_dev_ = nullptr;
    ze_kernel_handle_t k_taps_actq8_dev_ = nullptr;
    ze_kernel_handle_t k_rmsnorm_actq8_ = nullptr;
    ze_kernel_handle_t k_gconv_pre_actq8_ = nullptr;
    ze_kernel_handle_t k_silu_mul_actq8_ = nullptr;
    ze_kernel_handle_t k_attn_merge_actq8_ = nullptr;
    ze_kernel_handle_t k_gconv_post_add_rms_ = nullptr;
    ze_kernel_handle_t k_i8_dpas_nosplit_ = nullptr;
    ze_kernel_handle_t k_i8_dpas_ks8_ = nullptr;
    ze_kernel_handle_t k_i8_dpas_ks16_ = nullptr;
    ze_kernel_handle_t k_block_attn_xmx_ = nullptr;
    ze_kernel_handle_t k_attn_split_ = nullptr;
    ze_kernel_handle_t k_attn_merge_ = nullptr;
    ze_kernel_handle_t k_silu_mul_ = nullptr;
    ze_kernel_handle_t k_topk64_s1_ = nullptr;
    ze_kernel_handle_t k_topk64_s2_ = nullptr;
    ze_kernel_handle_t k_topk16_s1_ = nullptr;
    ze_kernel_handle_t k_topk16_s2_ = nullptr;
    ze_kernel_handle_t k_actq8_ = nullptr;
    ze_kernel_handle_t k_i8_dpas_ = nullptr;
    ze_kernel_handle_t k_lmh_actq8_ = nullptr;
    ze_kernel_handle_t k_lmh_i8_ = nullptr;
    ze_kernel_handle_t k_lmh_bf16_ = nullptr;
    ze_kernel_handle_t k_head_gather_ = nullptr;
    ze_kernel_handle_t k_remap_ids_ = nullptr;
    ze_kernel_handle_t k_w4_m8_ = nullptr, k_w4_m16_ = nullptr, k_w4_swiglu_ = nullptr, k_small_xmx_ = nullptr;
    ze_kernel_handle_t k_head_w4_ = nullptr, k_head_i8_top16_ = nullptr, k_gather_w4_ = nullptr;

    // CompactInt8 head
    int static_n_ = 0;               // fixed rows
    int ring_n_ = 0;                 // ring rows (XE_DFLASH_COMPACT_RING, default 4096)
    int lru_old_ = -1;               // ring index (row - static_n_) seen longest ago: replaced next
    int lru_new_ = -1;               // ring index seen last
    std::vector<int> lru_older_;     // [ring_n_] recency list: next older ring index, -1 at lru_old_
    std::vector<int> lru_newer_;     // [ring_n_] next newer ring index, -1 at lru_new_
    std::vector<char> ring_dirty_;   // [ring_n_] rewritten during the current observe_tokens() call
    int far_split_ = 0;              // ids >= far_split_ come from far_ (TP), the rest from the target head
    std::vector<int> slot_id_;       // [head_v_] row -> token id (host mirror of d_head_ids_)
    std::vector<int> id_slot_;       // [V] token id -> row, -1 = not in the head
    std::vector<int> ring_init_;     // [ring_n_] ring ids after reset_state(): the smallest ids outside the fixed rows
                                     // (recency: index 0 newest, the last index replaced first)
    Q4Linear far_;                   // TP > 1: INT8 VNNI rows [far_split_, V) quantized from the target checkpoint
    void* d_head_w_ = nullptr;       // INT8 VNNI, or tiled W4 [head_v_pad/16, H/8, 16] dwords
    void* d_head_sc_ = nullptr;      // FP32 row scales, or [head_v_pad/16, H/128, 16]
    void* d_head_ids_ = nullptr;     // I32  [head_v_pad] row -> token id (remaps the top-k indices)
    void* d_head_pairs_ = nullptr;   // I32  [head_v_, 2] {row, id} for q4df_head_gather_rows
    int* h_head_pairs_ = nullptr;    // pinned [head_v_, 2]

    // Weights
    void* fc_w_ = nullptr;              // BF16 [H, n_taps * H]
    Q4Linear fc_i8_;                    // INT8 VNNI [H, n_taps * H] (n <= 8 ingest when use_ingest_i8_)
    Q4DFW4 fc_w4_;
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
    void* d_topk_part_val_ = nullptr;   // FP32 [8, topk_chunks, 64] or [8, topk16_chunks, 16]
    void* d_topk_part_idx_ = nullptr;   // I32  [8, topk_chunks, 64] or [8, topk16_chunks, 16]
    void* d_xi8_ = nullptr;             // I8   [8, max projection K] (INT8 path)
    void* d_xsx_ = nullptr;             // FP32 [8]
    void* d_cand_val_ = nullptr;        // FP32 [8, top_k]
    void* d_cand_idx_ = nullptr;        // I32  [8, top_k]
    void* d_sel_hproj_ = nullptr;       // BF16 [8, 256]
    void* d_edge_scores_ = nullptr;     // FP32 [8, top_k, top_k]
    void* d_anchor_ = nullptr;          // I32  [2] {anchor_pos, anchor_tok}, copied from h_anchor_ each step
    void* d_ingest_args_ = nullptr;     // I32  [2] {pos0, r0}, copied from h_ingest_args_ each ingest step
    void* d_ingest_args2_ = nullptr;    // I32  [2] {pos0+8, r0+8} for n = 9..16 recorded ingest

    uint16_t* h_blk_emb_ = nullptr;     // pinned [8, H]: row 0 = anchor embedding, rows 1..7 = mask embedding
    int* h_anchor_ = nullptr;           // pinned [2] {anchor_pos, anchor_tok}
    int* h_ingest_args_ = nullptr;      // pinned [2] {pos0, r0}
    int* h_ingest_args2_ = nullptr;     // pinned [2] {pos0+8, r0+8} for n = 9..16 recorded ingest
    int* h_cand_idx_ = nullptr;         // pinned [8, top_k]
    float* h_edge_scores_ = nullptr;    // pinned [8, top_k, top_k]

    void load_kernels(const std::string& kernel_dir);
    void init_compact_head(int n_fixed, const std::string& target_dir, const std::string& vocab_map);
    void put_head_rows(int n);       // gather h_head_pairs_[0, n) into the compact head, then sync
    void lru_reset();
    void lru_touch(int r);
    void load_config(const std::string& draft_dir);
    void load_weights(const std::string& draft_dir);
    void alloc_scratch();
    void stage_chain_kv(int blk1_pos, int blk1_k);
    void enqueue_ingest_slice(int n, void* d_args, const int* h_args);
    // Everything ingest_context() runs on the GPU for n = 1..16: H2D of h_ingest_args_, tap gather + fc + norm,
    // and 5 layers of context KV projection + K-norm/RoPE/ring store. No per-step value is a by-value kernel arg.
    void enqueue_ingest(int n);
    // Everything propose() runs on the GPU for one step: H2D of h_blk_emb_ / h_anchor_, 5 layers, head,
    // top-k, selector, D2H of h_cand_idx_ / h_edge_scores_. No per-step value is a by-value kernel argument.
    void enqueue_propose(int K, int splits);
    void enqueue_draft_logits(void* h_rows, int K);
    void launch_i8_dpas(const Q4Linear& w_i8, void* y, int B, int N, int K);
    void launch_w4(void* x, const Q4DFW4& w, void* y, int M, int N, int K);
    void launch_small(void* x, void* w, void* y, int M, int N, int K);
    void launch_proj(void* x, void* w_bf16, const Q4Linear& w_i8, void* y, int B, int N, int K);
};

} // namespace xe2
