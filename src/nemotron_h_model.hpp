// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// NemotronH (model_type nemotron_h) on one GPU for xebit4_mixed checkpoints (docs/QUANTIZING-MODELS.md 1.7) and
// unmodified exllamav3 EXL3 mul1 checkpoints (src/nemotron_h_exl3.hpp: dense spine unpacked to int8_had128 at load,
// routed relu2 experts and lm_head on the native mul1 trellis kernels of kernels/qwen4_exl3.cl).
// Decode: one token per step through all layers (Mamba-2 conv + SSM state, BF16 KV for the attention layers, XeBit4
// routed experts + int8_had128 everything else, BF16 lm_head), then a greedy argmax or the full FP32 logits.
// Prompt: chunks of up to kMaxChunk tokens per pass (int8 linears as W8A16 XMX GEMMs, the Mamba conv and SSM scan
// in token order inside one launch, XMX causal prefill attention, routed experts sorted by expert into tiles of up to
// kMoeTile (token, expert) pairs that each read their expert's weights once).
// The recurrent state only moves forward: a call must continue the sequence (positions[0] == the next position) or
// restart it at position 0. With one slot (the default) `serve` runs one request at a time: every request restarts at
// position 0, and the single-slot lineage prefix cache (src/nemotron_h_prefix_cache.hpp) may continue a shared prefix.
// Speculative verify (src/nemotron_h_verify.cpp) checks 1 + K rows with the decode kernels and leaves the Mamba state
// alone until commit_verify advances the accepted rows. With nh_mamba_ssm_rows128_bf16 the default verify scan is
// read-only and commit rescans the accepted prefix in place. XE_NH_SSM_CHECKPOINTS=1 is the single-pass alternative:
// verify stores one exact state per row and commit promotes one checkpoint. Every rows128 path keeps the step
// kernel's FP32 update, FMA and reduction order.
// Multi-slot (num_slots = 2..kMaxSlots, serve --max-concurrent): every slot owns its conv / SSM state and K/V cache
// (the Layer state pointers address [num_slots, ...] arrays, slot 0 first) and its position. prefill_slot runs the
// prompt of one slot; decode_slots runs one token of every active slot in one pass (step_rows: the decode kernels
// over M rows, the Mamba step and attention kernels reading each row's own slot state), so each sequence decodes
// exactly as it does alone. DFlash and the prefix cache are single-slot (serial) and are rejected with several slots.
#include "l0_runtime.hpp"
#include "nemotron_h_config.hpp"
#include "qwen4_exl3.hpp"
#include "sampler.hpp"
#include "xefitq_v4_dispatch.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace xe2 {

// Split-KV decode attention: split count per position bucket. Serial decode and every verify row use the bucket of
// their own position, so a row's attention arithmetic does not depend on the batch.
inline constexpr int kNhSplits[6] = {1, 8, 16, 32, 64, 128};
// Key splits of the shared-pass XMX attention for the same position buckets (work-groups of 256).
inline constexpr int kNhXmxSplits[6] = {2, 8, 16, 32, 64, 64};
inline int nh_split_index(int splits) {
    int b = 0;
    while (b < 5 && kNhSplits[b] != splits) ++b;
    return b;
}
inline int nh_split_bucket(int pos) {
    return pos < 128 ? 0 : pos < 2048 ? 1 : pos < 8192 ? 2 : pos < 32768 ? 3 : pos < 65536 ? 4 : 5;
}

class NemotronHEngine {
public:
    struct I8Linear {  // int8_had128: VNNI-packed [N/16, K/32, 128] uint32 + FP32 row scale; input FWHT128-rotated
        void* w = nullptr;
        void* sc = nullptr;
        int K = 0, N = 0, ks = 1;
    };
    struct X4Stack {  // stacked XeBit4 routed experts [E, K/8, N] / [E, K/64, N] / [E, N]
        void* q = nullptr;
        void* u = nullptr;
        void* d = nullptr;
    };
    struct X3Stack {  // EXL3 mul1 routed experts of one projection: trellis [E, (K/128) * 2 * bits2, N] u32,
        void* w = nullptr;  // suh [E, K] and svh [E, N] F16 (K, N padded to 128; padded output columns have svh 0)
        void* suh = nullptr;
        void* svh = nullptr;
        int bits2 = 0, K = 0, N = 0;
    };
    struct Layer {
        NemotronHLayer type = NemotronHLayer::Mamba;
        void* norm = nullptr;
        // Mamba-2
        I8Linear in_proj, out_proj;
        XeFitqV4Linear xf_in_proj, xf_out_proj;
        void* conv_w = nullptr;
        void* conv_b = nullptr;
        void* A_log = nullptr;
        void* Dskip = nullptr;
        void* dt_bias = nullptr;
        void* gnorm = nullptr;
        void* conv_state = nullptr;  // [num_slots, conv_k - 1, conv_dim] BF16
        void* ssm_state = nullptr;   // [num_slots, heads, head_dim, state] FP32
        // attention (q | k | v fused into one int8 linear)
        I8Linear qkv, o;
        XeFitqV4Linear xf_q, xf_k, xf_v, xf_o;
        void* k_cache = nullptr;  // [num_slots, max_seq, Hkv, D] BF16
        void* v_cache = nullptr;
        // MoE
        void* router = nullptr;       // BF16 [E, H]
        void* router_bias = nullptr;  // F32 [E]
        I8Linear sh_up, sh_down;
        XeFitqV4Linear xf_sh_up, xf_sh_down;
        X4Stack up, down;
        X3Stack x3_up, x3_down;  // Exl3Mul1 only
    };

    // Prompt rows per batched pass (scratch is sized for it, about 0.9 GiB): 4,096 rows keep the int8 GEMMs and the
    // expert tiles fuller than 1,024 (4K prompt 6,187 -> 7,184 tok/s on 1x B70, TS profile).
    static constexpr int kMaxChunk = 4096;
    static constexpr int kMoeTileI8 = 128;  // pairs per expert tile of qwen4_moe_w4a8_dpas_tile256_bf16
    static constexpr int kMoeTile = 16;     // pairs per expert tile (NH_X4T_ROWS in kernels/qwen4_moe_kernels.cl)
    static constexpr int kBucketChunk = 2048;  // Q4_BUCKET_CHUNK in kernels/qwen4_moe_kernels.cl

    L0Runtime& l0_;
    NemotronHConfig cfg_;
    int max_seq_ = 0;
    int num_slots_ = 1;  // independent sequences (state arrays and positions); 1 = the serial engine
    bool use_graph_replay_ = true;

    // num_slots > 1 needs no DFlash and no prefix cache (both stay on slot 0); throws outside [1, kMaxSlots].
    NemotronHEngine(L0Runtime& l0, const std::string& kernel_dir, const std::string& model_dir, int max_seq, int num_slots = 1);

    // Runs tok_ids[0..M) at positions[0..M): M == 1 as one decode step, M >= 2 in batched chunks of <= kMaxChunk rows.
    // positions must be contiguous and either continue the current sequence or start a new one at 0 (which clears the
    // recurrent state). With compute_lm_head, the greedy next token of the last row goes to out_next_tokens[M - 1] and
    // its logits to dump_last_logits when given.
    void forward_batch(const int* tok_ids, const int* positions, int M, int* out_next_tokens, bool compute_lm_head = true,
                       float* dump_last_logits = nullptr);
    void read_topk_logits(int rows, int K, float* out_val, int* out_idx);
    // The 64 largest last-row logits (descending, ties by lower id), the softmax mass the CPU top-p sampler would sum
    // over the whole vocabulary at this temperature and whether the row holds a NaN (kernels/xe2_ops.cl
    // logit_mass_f32_stage1/2), for Sampler::sample_nucleus_from_topk.
    void read_top64_and_mass(float temperature, GpuTop64Mass& out);
    void read_all_logits(float* dst, int rows);

    // ---- Multi-slot contract of src/dense_batch_scheduler.hpp (num_slots > 1) ----
    // Prompt rows of one slot, continuing its sequence or (positions[0] == 0) restarting it: forward_batch on the
    // slot's state. The greedy next token of the last row goes to out_next_tokens[M - 1] (compute_lm_head) and the
    // last row's logits to dump_last_logits when given.
    void prefill_slot(int slot, const int* tok_ids, const int* positions, int M, int* out_next_tokens, bool compute_lm_head,
                      float* dump_last_logits);
    // One decode step of n (1 <= n <= num_slots_) sequences: row i is token tok_ids[i] of slot_ids[i] at positions[i],
    // which must be that slot's next position; every slot's position moves to positions[i] + 1 before this returns.
    // out_next_tokens[i] is the greedy token of row i; out_logits (when given) receives the n FP32 logit rows in the
    // same order (n * vocab_size floats), and read_topk_logits(n, K, ...) reads the GPU top-k of the same rows.
    void decode_slots(int n, const int* slot_ids, const int* tok_ids, const int* positions, int* out_next_tokens,
                      float* out_logits);
    // GPU top-64 and softmax mass of the n rows of the last decode_slots call, each row at its own temperature
    // (GpuTop64Mass, the read_top64_and_mass of serial decode), for Sampler::sample_nucleus_from_topk: one batched
    // top-k, one mass pass per row, one sync. row order: decode_slots input order.
    void read_top64_and_mass_rows(int n, const float* temperatures, GpuTop64Mass* out);
    // FP32 logits of one row of the last decode_slots call (the full-row fallback of a nucleus draw).
    void read_last_logits_row(int row, float* dst);

    // ---- Speculative verify (src/nemotron_h_verify.cpp) ----
    static constexpr int kMaxVerifyRows = 8;  // the anchor + up to 7 DFlash drafts
    static constexpr int kMaxSlots = 16;      // serve --max-concurrent 1..kMaxSlots: one row per slot in step_rows
    // Copy the output of each listed layer (residual stream after that layer, HF hidden_states[L + 1]) for every row of
    // every later forward into tap slot j: d_taps_ [n_taps][kMaxChunk][H] BF16. Call before the first forward.
    void enable_taps(const std::vector<int>& layer_ids);
    // Rows pos..pos+M-1 (pos == the next position, 1 <= M <= kMaxVerifyRows) with the arithmetic of M serial decode
    // steps: greedy next token of row r -> out_next[r]. The Mamba conv/SSM state does not move; commit_verify(n) must
    // follow before any other forward. K/V of all M rows are written; rows past the commit are overwritten later.
    void verify_rows(const int* tok_ids, int pos, int M, int* out_next);
    // Advance the Mamba state over the first n verified rows (1 <= n <= M), as n serial steps would.
    void commit_verify(int n);
    // Logits of verify row r (same bits as the serial step's logits for that token).
    void read_verify_logits(int row, float* dst);
    void read_verify_topk(int row, int K, float* out_val, int* out_idx);
    void read_verify_top64_and_mass(int row, float temperature, GpuTop64Mass& out);
    // Batched variants: enqueue all n_rows in-order and pay one l0_.sync() instead of n_rows sequential syncs.
    void read_verify_topk_batch(int n_rows, int K, float* out_val, int* out_idx);
    void read_verify_top64_and_mass_batch(int n_rows, float temperature, GpuTop64Mass* out);
    // Debug / tests: every Mamba conv state then every SSM state of one slot, layer order (bytes as on the device).
    std::vector<uint8_t> read_recurrent_state(int slot = 0);
    int next_pos() const { return slot_pos_[0]; }  // slot 0: the serial sequence's next position
    int slot_pos(int slot) const { return slot_pos_[(size_t)slot]; }
    bool verify_pending() const { return verify_m_ != 0; }
    bool zero_wait_device_ready() const noexcept { return d_logits_ != nullptr && mod_xe2_ != nullptr; }
    L0Runtime& zero_wait_l0() noexcept { return l0_; }
    ze_module_handle_t zero_wait_mod_ops() const noexcept { return mod_xe2_; }
    ze_module_handle_t zero_wait_mod_ops_128() const noexcept { return nullptr; }
    void* zero_wait_device_logits(int rows) const noexcept { return (rows == 1) ? d_logits_ : d_vlogits_; }
    void* verify_logits_device() const noexcept { return d_vlogits_; }

private:
    friend class NemotronHDFlashDrafter;
    friend struct NemotronHPrefixAccess;
    ze_module_handle_t mod_xe2_ = nullptr, mod_moe_ = nullptr, mod_moe_pre_ = nullptr, mod_i8_ = nullptr, mod_i8_pre_ = nullptr,
                       mod_hf128_ = nullptr;
    ze_kernel_handle_t k_embed_ = nullptr, k_rmsnorm_ = nullptr, k_add_rmsnorm_ = nullptr, k_fwht_ = nullptr,
                       k_i8_ = nullptr, k_conv_ = nullptr, k_ssm_ = nullptr, k_gnorm_ = nullptr, k_relu2_ = nullptr,
                       k_router_ = nullptr, k_up_ = nullptr, k_down_ = nullptr, k_qkv_store_ = nullptr, k_attn_ = nullptr,
                       k_attn_s2_ = nullptr, k_gemv_f32_ = nullptr, k_argmax_s1_ = nullptr, k_argmax_s2_ = nullptr,
                       k_topk_s1_ = nullptr, k_topk_s2_ = nullptr, k_conv_chunk_ = nullptr, k_conv_state_ = nullptr,
                       k_ssm_chunk_ = nullptr, k_ssm_rows128_ = nullptr, k_attn_pre_ = nullptr, k_i8_pre_ = nullptr,
                       k_i8_w8a8_pre_ = nullptr, k_actq_g128_ = nullptr, k_relu2_actq_g128_ = nullptr,
                       k_gnorm_actq_g128_ = nullptr, k_fwht128_actq_ = nullptr, k_gather_i8_ = nullptr,
                       k_relu2_actq_ = nullptr, k_x4_tile_i8_ = nullptr,
                       k_bucket_hist_ = nullptr,
                       k_bucket_scatter_ = nullptr, k_up_tile_ = nullptr, k_down_tile_ = nullptr, k_moe_reduce_ = nullptr,
                       k_mass_s1_ = nullptr, k_mass_s2_ = nullptr;
    // multi-slot decode (kernels/xe2_ops.cl *_slots_*): conv step, SSM step, QKV store, split-KV attention stage 1
    ze_kernel_handle_t k_conv_slots_ = nullptr, k_ssm_slots_ = nullptr, k_qkv_store_slots_ = nullptr,
                       k_attn_slots_ = nullptr;
    // Exl3Mul1 kernels (kernels/qwen4_exl3.cl): 128-GRF decode / glue module and 256-GRF prefill module
    ze_module_handle_t mod_x3_ = nullptr, mod_x3_128_ = nullptr;
    ze_kernel_handle_t k_x3_in_ = nullptr, k_x3_moe_in_ = nullptr, k_x3_red_ = nullptr, k_x3_grp_ = nullptr;
    std::array<ze_kernel_handle_t, 9> k_x3_moe_dec_{}, k_x3_moe_pre_{}, k_x3_moe_pre32_{}, k_x3_lm_{};  // by bits2 index
    void* d_x3_a_ = nullptr;  // FP16 rotated rows [kMaxChunk * top_k, max(H, routed_down_k_pad)]
    void* d_x3_grp_ = nullptr;  // verify rows' unique-expert table [3 * x3_grp_stride_] (qwen4_moe_group_m8)
    int x3_grp_stride_ = 0;     // 64 when kMaxVerifyRows * top_k <= 64, else 128

    std::vector<Layer> layers_;
    void* embed_ = nullptr;
    void* norm_f_ = nullptr;
    void* lm_head_ = nullptr;      // BF16 [V, H] (xebit4_mixed); nullptr for Exl3Mul1
    Q4Exl3Part lm_x3_;             // Exl3Mul1: native mul1 lm_head (FP32 logits)
    bool exl3_ = false;            // cfg_.quant == Exl3Mul1
    bool xefitq_v4_ = false;       // XeFITQ v4.0/v4.1 safetensors detected
    Exl3PrefillDtype xefitq_prefill_policy_ = Exl3PrefillDtype::Auto;
    std::unique_ptr<XeFitqV4EngineState> xefitq_state_;
    XeFitqV4Kernels xefitq_kernels_{};
    void* d_xf_h16_ = nullptr;
    void* d_xf_a8_ = nullptr;
    void* d_xf_sx_ = nullptr;
    void* d_xf_strip_ = nullptr;
    size_t xf_sx_bytes_ = 0;
    size_t xf_strip_bytes_ = 0;
    int xf_max_rows_ = 0;
    void* d_xf_part_ = nullptr;
    bool prefill_w8a8_ = true;      // prompt int8_had128 rows use native INT8 DPAS unless XE_NO_NH_W8A8_PREFILL is set
    bool prefill_moe_w4a8_ = true;  // routed XeBit4 prompt tiles use W4A8 INT8 DPAS unless XE_NO_NH_MOE_W4A8 is set
    int zx_n_ = 0;                 // row width of in_proj's output rows: mamba_in_proj_n, or its 128-padded EXL3 width
    std::map<int, void*> signs_;  // Hadamard-128 sign vector per rotated input width K
    void* zero_inv_freq_ = nullptr;  // [head_dim / 2] zeros: the RoPE store with angle 0 is an exact copy (no RoPE)
    void* dummy_ = nullptr;
    void* ones_ = nullptr;  // FP32 1.0 per row: the shared expert is ungated

    // scratch: kMaxChunk rows (a decode step uses row 0)
    void* d_tok_ = nullptr;
    void* d_pos_ = nullptr;
    void* d_hidden_ = nullptr;
    void* d_norm_ = nullptr;
    void* d_xr_ = nullptr;
    void* d_xi8_ = nullptr;
    void* d_sx_ = nullptr;
    void* d_moe_sx_ = nullptr;
    void* d_zx_ = nullptr;
    void* d_conv_ = nullptr;
    void* d_y_ = nullptr;
    void* d_g_ = nullptr;
    void* d_gr_ = nullptr;
    void* d_delta_ = nullptr;
    void* d_qkv_ = nullptr;
    void* d_q_ = nullptr;
    void* d_attn_ = nullptr;
    void* d_mid_o_ = nullptr;
    void* d_mid_ml_ = nullptr;
    void* d_rlogits_ = nullptr;
    void* d_ids_ = nullptr;
    void* d_wts_ = nullptr;
    void* d_su_ = nullptr;
    void* d_sa_ = nullptr;
    void* d_sar_ = nullptr;
    void* d_sh_ = nullptr;
    void* d_act_ = nullptr;
    void* d_actr_ = nullptr;
    void* d_logits_ = nullptr;
    void* d_wg_val_ = nullptr;
    void* d_wg_idx_ = nullptr;
    void* d_out_tok_ = nullptr;
    void* d_topk_part_val_ = nullptr;
    void* d_topk_part_idx_ = nullptr;
    void* d_topk_val_ = nullptr;
    void* d_topk_idx_ = nullptr;
    void* d_mass_part_ = nullptr;
    void* d_mass_ = nullptr;
    // prompt-chunk routed experts grouped by expert (qwen4 bucket sort): counts, tiles, slot permutations, per-slot rows
    void* d_bk_counts_ = nullptr;
    void* d_bk_tiles_ = nullptr;
    void* d_bk_ntiles_ = nullptr;
    void* d_bk_perm_ = nullptr;
    void* d_bk_inv_ = nullptr;
    void* d_moe_y_ = nullptr;
    int num_lm_wg_ = 0;
    std::vector<int> slot_pos_;  // per slot: the next position of its sequence (slot 0 = the serial sequence)
    void set_pos(int slot, int pos) { slot_pos_[(size_t)slot] = pos; }
    void set_next_pos(int pos) { set_pos(0, pos); }  // NemotronHPrefixAccess::restore_prefix_snapshot

    int* h_tok_ = nullptr;  // pinned ring for the immediate path
    int* h_pos_ = nullptr;
    int ring_ = 0;
    int* h_graph_tok_ = nullptr;
    int* h_graph_pos_ = nullptr;
    int* h_graph_out_ = nullptr;
    int* h_out_ = nullptr;
    // Pinned ring for prompt-chunk token/position staging: lets up to kChunkStaging chunks run back-to-back on the
    // in-order list without a host sync between them (a sync is only needed when a ring slot is reused).
    static constexpr int kChunkStaging = 4;
    int* h_chunk_tok_ = nullptr;  // pinned [kChunkStaging * kMaxChunk]
    int* h_chunk_pos_ = nullptr;
    int chunk_stage_ = 0;
    ze_command_list_handle_t graphs_[6][2]{};  // [attention split bucket][with lm_head]

    // multi-slot decode state
    void* d_slot_ = nullptr;  // [kMaxSlots] I32: slot of each row of step_rows
    int* h_slot_tok_ = nullptr;  // pinned [kMaxSlots] staging of one decode_slots call
    int* h_slot_pos_ = nullptr;
    int* h_slot_out_ = nullptr;
    int* h_graph_slot_ = nullptr;  // pinned: the slot of the recorded one-row graph
    ze_command_list_handle_t slot_graphs_[6]{};  // one-row step_rows, by attention split bucket
    std::map<std::vector<int>, ze_command_list_handle_t> slot_multi_graphs_;  // head step_rows graphs keyed by (n, run pattern)
    int last_rows_ = 0;         // rows of the last decode_slots call: read_topk_logits(last_rows_, K) reads their logits
    std::vector<int> row_rank_;  // decode_slots input row -> row of the step (rows ordered by attention split bucket)
    int* h_slot_ids_ = nullptr;  // pinned [kMaxSlots]: slot of each step row (immediate path)
    float* h_slot_tkv_ = nullptr;  // pinned [kMaxSlots * 64]: GPU top-k of one decode_slots call, step row order
    int* h_slot_tki_ = nullptr;

    // speculative verify state
    ze_command_list_handle_t verify_graphs_[6][kMaxVerifyRows]{};  // [split bucket][M - 1]; one bucket per recorded call
    ze_command_list_handle_t commit_graphs_[kMaxVerifyRows]{};     // [n - 1]
    std::vector<int> tap_slot_;     // per layer: tap slot or -1
    std::vector<int> tap_layers_;
    void* d_taps_ = nullptr;        // [n_taps][kMaxChunk][H] BF16
    // Decode and verify attention through q4df_cache_attn_xmx_rows_bf16, which reads the K/V cache of a sequence once for
    // up to 8 rows instead of once per row. Same function as attn_gqa_bf16_d128 up to FP32 rounding.
    // XE_NO_NH_XMX_ATTN=1 keeps the per-row kernels.
    ze_kernel_handle_t k_attn_x_ = nullptr, k_attn_xm_ = nullptr;
    void* d_slot0_ = nullptr;  // I32: slot id 0
    void load_xmx_attn(const std::string& kernel_dir);
    void attn_xmx_rows(const Layer& L, int splits, int r0, int n, int B, void* slots, void* part_o, void* part_ml);
    std::vector<void*> v_zx_;       // per Mamba layer: verify rows of in_proj's output [kMaxVerifyRows, NP] BF16
    std::vector<void*> v_conv_;     // per Mamba layer: verify rows of the conv output [kMaxVerifyRows, CD] BF16
    std::vector<void*> v_ssm_;      // XE_NH_SSM_CHECKPOINTS: per Mamba layer, one FP32 state per verify row
    void* d_ssm_tmp_ = nullptr;     // legacy verify path only: one layer's SSM state copy
    void* d_vmid_o_ = nullptr;      // shared split-attention/top-k partials [kMaxSlots, Hq, 128, D] FP32
    void* d_vmid_ml_ = nullptr;
    void* d_vlogits_ = nullptr;     // [kMaxSlots, V] FP32
    void* d_vwg_val_ = nullptr;
    void* d_vwg_idx_ = nullptr;
    void* d_vout_ = nullptr;        // [kMaxVerifyRows] I32
    int* h_vtok_ = nullptr;         // pinned [kMaxVerifyRows]
    int* h_vpos_ = nullptr;
    int* h_vout_ = nullptr;
    float* h_vmass_ = nullptr;      // pinned [kMaxVerifyRows * 2]: verify nucleus mass + NaN flag staging
    size_t verify_vmid_bytes_ = 0;  // bytes of d_vmid_o_, idle after verify_body: reused for batched top-k partials
    int verify_m_ = 0;              // rows of the pending verify (0: none)
    int verify_pos_ = 0;
    bool imm_dirty_ = true;         // conservative: tracks un-synced immediate-list work before graph replay

    void alloc_verify();
    void verify_body(int M);
    void commit_body(int n);
    void capture_tap(int layer, int rows);
    void i8_dec_rows(const I8Linear& lin, void* x, void* y, int M);
    void xefitq_linear_rows(const XeFitqV4Linear& lin, const void* x_bf16, void* y_bf16, int M,
                            int out_stride = 0, int col_off = 0);

    void load(const std::string& kernel_dir, const std::string& model_dir);
    void load_exl3_kernels(const std::string& kernel_dir);
    // The one launch site of the lm_head (BF16 GEMV or the EXL3 mul1 kernel): FP32 logits of M rows (M <= 16).
    void lm_head_rows(void* x, void* logits, int M);
    // Exl3Mul1 routed experts + shared-expert combine into d_delta_ (d_ids_ / d_wts_ / d_sh_ ready). Decode / verify:
    // one (row, expert) pair per work-group z (arithmetic independent of M); prompt chunks: pairs sorted by expert
    // into tiles that each read their expert's weights once.
    void moe_x3_rows(const Layer& L, int M);
    void moe_x3_chunk(const Layer& L, int M);
    void reset_state();
    void reset_slot(int slot);  // clear one slot's Mamba conv + SSM state
    // State of one slot inside the [num_slots, ...] arrays of a layer (slot 0: the layer's base pointer).
    void* conv_state_at(const Layer& L, int slot) const;
    void* ssm_state_at(const Layer& L, int slot) const;
    void* k_cache_at(const Layer& L, int slot) const;
    void* v_cache_at(const Layer& L, int slot) const;
    void step_body(int num_splits, bool head);
    void chunk_body(int M, bool head, int slot = 0);
    // Attention rows of step_rows in runs of one split bucket (rows r0..r1 - 1 of the step share splits).
    struct SlotRun {
        int r1, splits;
    };
    // One decode step of M rows (1 <= M <= kMaxVerifyRows): d_tok_[r] at d_pos_[r] is the next token of slot d_slot_[r].
    // runs describes the rows grouped by split bucket, ascending (their concatenation is 0..M). Every kernel is the
    // decode kernel of step_body with an M dimension whose per-row arithmetic does not depend on M; the conv and SSM
    // steps and the K/V store and attention read and write the row's own slot state. Logits of row r go to d_vlogits_
    // row r and its greedy token to d_vout_[r]. No host sync, so one row records into slot_graphs_.
    void step_rows(int M, bool head, const SlotRun* runs, int n_runs);
    // The n rows staged in h_slot_tok_ / h_slot_pos_ / h_slot_ids_ through step_rows: one row with the lm_head replays
    // the recorded step of its split bucket (slot_graphs_), otherwise the immediate list. With head, the greedy tokens
    // are in h_slot_out_ after a sync (the graph path syncs itself).
    bool run_slot_rows(int n, const SlotRun* runs, int n_runs, bool head);
    void i8(const I8Linear& lin, void* x, void* y);
    bool use_w8a8_pre(const I8Linear& lin, int M) const;
    void i8_rows(const I8Linear& lin, void* x, void* y, int M);
    void w8a8_rows(const I8Linear& lin, void* y, int M);  // d_xi8_ / d_sx_ [K/128, M] -> y
    void i8_rows_unrotated(const I8Linear& lin, void* x, void* signs, void* rot, void* y, int M);
    void fwht(void* x, void* signs, void* y, int K, int rows);
    // Mamba-2 chunk kernels over M rows in token order; the one call site of each kernel's launch ABI.
    // GPU top-k / top-64 + softmax mass of one FP32 logits row (d_logits_ or a verify row); one launch site each.
    void topk_of_row(void* logits, int K, float* out_val, int* out_idx);
    void top64_and_mass_of_row(void* logits, float temperature, GpuTop64Mass& out);
    // conv_state / ssm_state name the state the rows continue (a slot's slice of the [num_slots, ...] arrays, or a copy).
    void mamba_conv_rows(const Layer& L, void* conv_state, void* xbc, void* conv_out, int M);  // conv + SiLU; reads conv_state only
    void mamba_conv_state_rows(void* conv_state, void* xbc, int M);                          // shift M rows into conv_state
    void mamba_ssm_rows(const Layer& L, void* conv, void* dt, void* ssm_state, int M);  // scan; updates ssm_state
    // Direct register scan at state size 128. dst == nullptr is read-only; dst == src commits in place; a nonzero
    // stride instead writes the exact state after every row for speculative checkpointing.
    void ssm_rows128(const Layer& L, void* conv, void* dt, void* src, void* dst, void* y, int M, int stride);
};

// Layout of one batched top-k pass over n_rows verify logits rows (topk_f32_stage1/2 already carry an M dimension).
// The partial buffers reuse the verify attention scratch (d_vmid_o_), which is idle once verify_body has returned;
// throws fail-closed when the scratch is too small or the row/K count is outside the verify contract.
struct NhTopkBatchLayout {
    int num_wg = 128;
    int n_cand = 0;
    size_t part_val_off = 0;
    size_t part_idx_off = 0;
    size_t part_bytes = 0;
};
inline NhTopkBatchLayout nh_topk_batch_layout(int n_rows, int K, int num_wg, size_t scratch_bytes) {
    if (n_rows < 1 || n_rows > NemotronHEngine::kMaxSlots || K < 1 || K > 64 || num_wg < 1) {
        throw std::runtime_error("NemotronH verify: batched top-k rows/K/num_wg out of range (fail-closed)");
    }
    NhTopkBatchLayout lay;
    lay.num_wg = num_wg;
    lay.n_cand = num_wg * K;
    lay.part_bytes = (size_t)n_rows * (size_t)lay.n_cand * sizeof(float);
    lay.part_val_off = 0;
    lay.part_idx_off = lay.part_bytes;
    if (lay.part_bytes * 2u > scratch_bytes) {
        throw std::runtime_error("NemotronH verify: batched top-k scratch exceeds the verify attention scratch (fail-closed)");
    }
    return lay;
}

} // namespace xe2
