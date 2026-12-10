// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "qwen4_dflash2.hpp"
#include "json_mini.hpp"
#include "qwen4_dflash_w4.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numeric>
#include <stdexcept>

namespace xe2 {

namespace {

[[noreturn]] void df_fail(const std::string& why) {
    throw std::runtime_error("DFlash2 (Qwen4): " + why + " (fail-closed)");
}

// A/B switch: unset or "0" -> false, "1" -> true, anything else stops startup.
bool env_switch(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr) return false;
    const std::string s(v);
    if (s != "0" && s != "1") df_fail(std::string(name) + " must be 0 or 1 (got '" + s + "')");
    return s == "1";
}

// A/B switch with explicit default when unset; non-{0,1} stops startup.
bool env_switch_default(const char* name, bool dflt) {
    const char* v = std::getenv(name);
    if (v == nullptr) return dflt;
    const std::string s(v);
    if (s != "0" && s != "1") df_fail(std::string(name) + " must be 0 or 1 (got '" + s + "')");
    return s == "1";
}

// Integer setting: unset -> dflt; anything but plain digits within [lo, hi] stops startup.
int env_int(const char* name, int dflt, int lo, int hi) {
    const char* v = std::getenv(name);
    if (v == nullptr) return dflt;
    const std::string s(v);
    const bool digits = !s.empty() && s.size() <= 9 &&
                        std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; });
    const int x = digits ? std::stoi(s) : -1;
    if (x < lo || x > hi) {
        df_fail(std::string(name) + " must be an integer in [" + std::to_string(lo) + ", " + std::to_string(hi) +
                "] (got '" + s + "')");
    }
    return x;
}

const TensorView& expect_bf16(const SafetensorsStore& st, const std::string& name, const std::vector<int64_t>& shape) {
    if (!st.has(name)) df_fail("missing tensor " + name);
    const auto& ti = st.get(name);
    if (ti.dtype != "BF16") df_fail(name + " is " + ti.dtype + ", expected BF16");
    if (ti.shape != shape) {
        std::string got, want;
        for (auto d : ti.shape) got += std::to_string(d) + ",";
        for (auto d : shape) want += std::to_string(d) + ",";
        df_fail(name + " has shape [" + got + "], expected [" + want + "]");
    }
    return ti;
}

// Row-wise INT8 VNNI of BF16 row blocks [n_i, K] concatenated along dim 0.
Q4Linear int8_rows(L0Runtime& l0, const std::vector<Q4DFRows>& parts, int64_t K) {
    if (parts.size() == 1) return upload_bf16_rows_as_int8_vnni(l0, parts[0].data, parts[0].n, (int)K);
    std::vector<uint16_t> rows;
    for (const auto& p : parts) rows.insert(rows.end(), p.data, p.data + (size_t)p.n * K);
    return upload_bf16_rows_as_int8_vnni(l0, rows.data(), (int)(rows.size() / K), (int)K);
}

Q4DFW4 w4_rows(L0Runtime& l0, const std::vector<Q4DFRows>& parts, int k) {
    size_t elems = 0;
    for (const auto& p : parts) elems += (size_t)p.n * k;
    Q4DFW4 w{l0.alloc_device(elems / 2, 64), l0.alloc_device(elems / 128 * sizeof(float), 64)};
    size_t offset = 0;
    for (const auto& p : parts) {
        auto packed = dflash::pack_w4(p.data, p.n, k);
        l0.h2d(static_cast<uint32_t*>(w.words) + offset / 8, packed.words.data(), packed.words.size()*sizeof(uint32_t));
        l0.h2d(static_cast<float*>(w.scales) + offset / 128, packed.scales.data(), packed.scales.size()*sizeof(float));
        l0.sync();
        offset += (size_t)p.n * k;
    }
    return w;
}

// Uploads BF16 row blocks [n_i, K] concatenated along dim 0 into one device buffer.
void* upload_rows(L0Runtime& l0, const std::vector<Q4DFRows>& parts, int64_t K) {
    size_t total = 0;
    for (const auto& p : parts) total += (size_t)p.n * K * 2;
    void* d = l0.alloc_device(total, 64);
    size_t off = 0;
    for (const auto& p : parts) {
        l0.h2d(static_cast<uint8_t*>(d) + off, p.data, (size_t)p.n * K * 2);
        off += (size_t)p.n * K * 2;
    }
    l0.sync();
    return d;
}

// Uploads BF16 tensors concatenated along dim 0 (rows) into one device buffer.
void* upload_rows(L0Runtime& l0, const std::vector<const TensorView*>& parts) {
    size_t total = 0;
    for (const auto* p : parts) total += p->nbytes;
    void* d = l0.alloc_device(total, 64);
    size_t off = 0;
    for (const auto* p : parts) {
        l0.h2d(static_cast<uint8_t*>(d) + off, p->data, p->nbytes);
        off += p->nbytes;
    }
    l0.sync();
    return d;
}

// XE_SERVE_TS_PROFILE=1: per-kernel GPU times of one eager drafter pass (a no-op without the profiler).
void ts_report(L0Runtime& l0, const char* what, int a, std::chrono::steady_clock::time_point t0) {
    if (!l0.ts_enabled_) return;
    char tag[64];
    std::snprintf(tag, sizeof(tag), "DFlash %s=%d", what, a);
    l0.ts_dump(tag, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

} // namespace

// Per-GPU drafter state. One instance on TP rank 0 (the default), one per rank with XE_DFLASH_TP=1.
struct Qwen4DFlash2Drafter::RankCtx {
    const Qwen4DFlash2Drafter& d_;
    Qwen4Engine& target_;
    L0Runtime& l0_;
    const int rank_;

    uint64_t ingest_seq_ = 0;   // newest deferred ingest submission (reads h_ingest_args_)
    ze_command_list_handle_t graph_propose_[kQ4DraftMaxRows][kMaxSplits + 1]{}; // [K][splits], recorded on first use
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
    ze_kernel_handle_t k_i8_dpas_m16_nosplit_ = nullptr;
    ze_kernel_handle_t k_i8_dpas_m16_ks8_ = nullptr;
    ze_kernel_handle_t k_i8_dpas_m16_ks16_ = nullptr;
    ze_kernel_handle_t k_block_attn_xmx_ = nullptr;
    ze_kernel_handle_t k_block_attn_m16_ = nullptr;    // b16_ without XE_DF_KV_INT8
    ze_kernel_handle_t k_block_attn_m16_i8_ = nullptr; // XE_DF_KV_INT8=1
    ze_kernel_handle_t k_ctx_kv_dev_i8_ = nullptr;     // XE_DF_KV_INT8=1
    ze_kernel_handle_t k_post_inj_ = nullptr;          // dspine_config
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
    // XE_DFLASH_TP=1 only
    ze_kernel_handle_t k_tp_ar_host_small_ = nullptr;
    ze_kernel_handle_t k_tp_ar_small_rows_ = nullptr;
    ze_kernel_handle_t k_tp_ar_small_ = nullptr;

    // XE_DFLASH_TP=1: all-reduce state of its own, so drafter epochs never meet the target's.
    void* d_tp_recv_ = nullptr;       // P2P: [2 * tp * tp_slot_stride_] BF16 (peer-written)
    void* d_tp_flags_ = nullptr;      // P2P: [tp] atomic_uint (peer-written)
    void* d_tp_epoch_ = nullptr;      // kTpEpochBytes
    void* d_tp_err_ = nullptr;        // host USM [64 B] spin timeout flag
    void* d_tp_peer_bufs_ = nullptr;  // P2P: [tp] device pointers
    void* d_tp_peer_flags_ = nullptr; // P2P: [tp] device pointers

    // Draft head rows on this GPU. head_v_ == 0 on rank 1 for the shadow head.
    int head_v_ = 0;
    int head_id_offset_ = 0; // XE_DFLASH_TP=1 target heads: added to this shard's top-k indices on the host
    int lm_wg_ = 0;          // lm-head work-groups (TargetInt8 / TargetBf16 / CompactInt8)
    int topk_chunks_ = 0;    // qwen4_topk64_s1 chunks (2048 logits each) covering head_v_
    int topk16_chunks_ = 0;  // lists per row: 1024 logits each, or 128 for the fused head

    // CompactInt8 head. compact_ is the host mirror of d_head_ids_ (row -> token id) plus the ring LRU.
    // Rows are gathered from two INT8 sources: id < head_split_ reads w0[id], else w1[id - head_split_].
    DflashCompactState compact_;
    int head_split_ = 0;
    void* head_w0_ = nullptr;
    void* head_sc0_ = nullptr;
    void* head_w1_ = nullptr;
    void* head_sc1_ = nullptr;
    Q4Linear far_;                   // one-GPU drafter under TP: INT8 VNNI rows [head_split_, V), shared across slots
    void* d_head_w_ = nullptr;       // INT8 VNNI, or tiled W4 [head_v_pad/16, H/8, 16] dwords
    void* d_head_sc_ = nullptr;      // FP32 row scales, or [head_v_pad/16, H/128, 16]
    void* d_head_ids_ = nullptr;     // I32  [head_v_pad] row -> token id (remaps the top-k indices)
    void* d_head_pairs_ = nullptr;   // I32  [head_v_, 2] {row, id} for q4df_head_gather_rows
    int* h_head_pairs_ = nullptr;    // pinned [head_v_, 2]

    // Weights (this GPU's shard)
    void* fc_w_ = nullptr;              // BF16 [H, n_taps * H]
    Q4Linear fc_i8_;                    // INT8 VNNI [H, n_taps * H] (n <= 8 ingest when use_ingest_i8_)
    Q4DFW4 fc_w4_;
    void* hidden_norm_w_ = nullptr;     // BF16 [H]
    void* final_norm_w_ = nullptr;      // BF16 [H]
    void* sel_hidden_proj_ = nullptr;   // BF16 [256, H] (rank 0)
    void* sel_pred_cb_ = nullptr;       // BF16 [V, 256] (one-GPU drafter)
    void* sel_succ_cb_ = nullptr;       // BF16 [V, 256] (one-GPU drafter)
    void* d_inv_freq_ = nullptr;        // FP32 [64]
    std::vector<Q4DFlash2Layer> layers_;

    // Scratch (Hq, Hkv, I are this GPU's)
    void* d_ctx_in_ = nullptr;          // BF16 [max_batch, n_taps * H]
    void* d_fc_out_ = nullptr;          // BF16 [max_batch, H]
    void* d_ctx_norm_ = nullptr;        // BF16 [max_batch, H]
    void* d_ctx_kv_ = nullptr;          // BF16 [max_batch, 2 * Hkv * 128]
    void* d_h_ = nullptr;               // BF16 [8, H] residual stream (scratch rows: draft_rows_)
    void* d_h_alt_ = nullptr;           // BF16 [rows, H] DSpine ping-pong partner of d_h_ (dspine_config only)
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
    void* d_lm_sx_ = nullptr;           // FP32 [rows]
    void* d_lm_wg_val_ = nullptr;       // FP32 [8, lm_wg]
    void* d_lm_wg_idx_ = nullptr;       // I32  [8, lm_wg]
    void* d_topk_part_val_ = nullptr;   // FP32 [8, topk_chunks, 64] or [8, topk16_chunks, 16]
    void* d_topk_part_idx_ = nullptr;   // I32  [8, topk_chunks, 64] or [8, topk16_chunks, 16]
    void* d_xi8_ = nullptr;             // I8   [8, max projection K] (INT8 path)
    void* d_xsx_ = nullptr;             // FP32 [rows]
    void* d_cand_val_ = nullptr;        // FP32 [8, top_k]
    void* d_cand_idx_ = nullptr;        // I32  [8, top_k]
    void* d_sel_hproj_ = nullptr;       // BF16 [8, 256]
    void* d_edge_scores_ = nullptr;     // FP32 [8, top_k, top_k]
    void* d_anchor_ = nullptr;          // I32  [2] {anchor_pos, anchor_tok}, copied from h_anchor_ each step
    void* d_ingest_args_ = nullptr;     // I32  [2] {pos0, r0}, copied from h_ingest_args_ each ingest step
    void* d_ingest_args2_ = nullptr;    // I32  [2] {pos0+8, r0+8} for n = 9..16 recorded ingest

    int* h_cand_idx_ = nullptr;           // pinned [8, top_k]
    float* h_cand_val_ = nullptr;         // pinned [8, top_k] (XE_DFLASH_TP=1)
    uint16_t* h_sel_hproj_ = nullptr;     // pinned [8, 256] (XE_DFLASH_TP=1, rank 0)
    float* h_edge_scores_ = nullptr;      // pinned [8, top_k, top_k] (one-GPU drafter)

    RankCtx(const Qwen4DFlash2Drafter& d, Qwen4Engine& target, int rank)
        : d_(d), target_(target), l0_(target.l0_), rank_(rank) {}

    void load_kernels(const std::string& kernel_dir);
    void load_weights(const SafetensorsStore& st);
    void alloc_scratch();
    void build_compact_head(DflashCompactState state); // head_split_ / head_w0_.. must already be set
    void put_head_rows(int n);       // gather h_head_pairs_[0, n) into the compact head, then sync
    void update_head_rows(const std::vector<int>& rows);
    void enqueue_ingest_slice(int n, void* d_args, const int* h_args);
    void enqueue_ctx_kv_store(const Q4DFlash2Layer& lw, int n, void* d_args);
    // Everything ingest_context() runs on the GPU for n = 1..16: H2D of h_ingest_args_, tap gather + fc + norm,
    // and 5 layers of context KV projection + K-norm/RoPE/ring store. No per-step value is a by-value kernel arg.
    void enqueue_ingest(int n);
    void enqueue_prefill_ingest(int pos0, int n, int r0);
    // Everything propose() runs on the GPU for one step: H2D of h_blk_emb_ / h_anchor_, 5 layers, head,
    // top-k, selector, D2H of the candidates. No per-step value is a by-value kernel argument.
    void enqueue_propose(int K, int splits);
    void enqueue_block_attn(const Q4DFlash2Layer& lw, int B, int splits);
    void enqueue_draft_logits(void* h_rows, int K);
    void enqueue_tp_allreduce(void* buf, int B);
    void launch_i8_dpas(const Q4Linear& w_i8, void* y, int B, int N, int K);
    void launch_w4(void* x, const Q4DFW4& w, void* y, int M, int N, int K);
    void launch_small(void* x, void* w, void* y, int M, int N, int K);
    void launch_proj(void* x, void* w_bf16, const Q4Linear& w_i8, void* y, int B, int N, int K);
};

Qwen4DFlash2Drafter::Qwen4DFlash2Drafter(Qwen4Engine& target, const std::string& kernel_dir,
                                         const std::string& draft_dir, const std::string& target_dir,
                                         const std::string& vocab_map, const Qwen4DFlash2Drafter* shared_weights,
                                         bool enable_chain)
    : Qwen4DFlash2Drafter(target, nullptr, kernel_dir, draft_dir, target_dir, vocab_map, shared_weights,
                          enable_chain) {}

Qwen4DFlash2Drafter::Qwen4DFlash2Drafter(Qwen4TPGroup& tp_target, const std::string& kernel_dir,
                                         const std::string& draft_dir, const std::string& target_dir,
                                         const std::string& vocab_map, const Qwen4DFlash2Drafter* shared_weights,
                                         bool enable_chain)
    : Qwen4DFlash2Drafter(*tp_target.ranks_[0], &tp_target, kernel_dir, draft_dir, target_dir, vocab_map,
                          shared_weights, enable_chain) {}

Qwen4DFlash2Drafter::~Qwen4DFlash2Drafter() = default;

Qwen4DFlash2Drafter::Qwen4DFlash2Drafter(Qwen4Engine& target, Qwen4TPGroup* tp_group, const std::string& kernel_dir,
                                         const std::string& draft_dir, const std::string& target_dir,
                                         const std::string& vocab_map, const Qwen4DFlash2Drafter* shared_weights,
                                         bool enable_chain)
    : target_(target), tp_group_(tp_group), l0_(target.l0_) {
    auto t0 = std::chrono::steady_clock::now();
    if (target_.tp_rank_ != 0) df_fail("the drafter is rooted on TP rank 0");
    if (target_.h_embed_tokens_.size() != (size_t)target_.cfg_.vocab_size * target_.cfg_.hidden_size) {
        df_fail("target token embeddings are not resident on the host");
    }
    chain_enabled_ = env_switch_default("XE_DFLASH_CHAIN", enable_chain);
    if (shared_weights) {
        if (&shared_weights->target_ != &target_) df_fail("shared weights require the same target engine");
        cfg_ = shared_weights->cfg_;
        ring_cap_ = shared_weights->ring_cap_;
        n_taps_ = shared_weights->n_taps_;
        chain_enabled_ = shared_weights->chain_enabled_;
    } else {
        load_config(draft_dir);
        if (chain_enabled_) {
            // Double the ring capacity (2048 -> 4096, power-of-2 preserved) so speculative Block-1 KV
            // writes at [pos .. pos + K1 - 1] never collide with live sliding-window positions [pos - W + 1 .. pos - 1].
            ring_cap_ = std::max(ring_cap_, 2 * cfg_.sliding_window);
        }
    }
    use_w4_ = env_switch("XE_DFLASH_W4");
    head_w4_ = env_switch("XE_DFLASH_HEAD_W4");
    fused_head_ = env_switch_default("XE_DFLASH_FUSED_HEAD", head_w4_);
    small_xmx_ = env_switch("XE_DFLASH_SMALL_XMX");
    const bool bf16 = env_switch("XE_DFLASH_BF16");
    if (use_w4_ && (bf16 || env_switch("XE_DFLASH_INGEST_BF16") || !env_switch_default("XE_DFLASH_FAST_PROJ", true)))
        df_fail("XE_DFLASH_W4 is incompatible with BF16 projection/ingest or FAST_PROJ=0");
    const DspineEnv ds_env = dspine_env();
    b16_ = dspine_b16(ds_env.b16, cfg_.block_size);
    kv_i8_ = ds_env.kv_i8;
    m16_proj_ = dspine_m16_proj_enabled();
    draft_rows_ = dspine_draft_rows(b16_);
    // The 8-row projection and head kernels run 9..16-row blocks as 8-row slices (for_each_row_slice). The
    // drafter TP all-reduce slots hold 8 rows; a 16-row block over XE_DFLASH_TP=1 is not wired.
    if (b16_ && env_switch("XE_DFLASH_TP")) {
        df_fail("XE_DF_B16=1 / block_size " + std::to_string(cfg_.block_size) + " is not wired for XE_DFLASH_TP=1 "
                "(8-row all-reduce slots)");
    }
    if (kv_i8_ && chain_enabled_) df_fail("XE_DF_KV_INT8=1 and XE_DFLASH_CHAIN stage BF16 block K/V into the ring: pick one");
    if (kv_i8_ && env_switch("XE_DFLASH_NO_XMX_ATTN")) df_fail("XE_DF_KV_INT8=1 reads the rings with the XMX m16 kernel only");
    if (kv_i8_ && env_switch("XE_DFLASH_TP")) df_fail("XE_DF_KV_INT8=1 is not wired for XE_DFLASH_TP=1");
    if (shared_weights && (shared_weights->b16_ != b16_ || shared_weights->kv_i8_ != kv_i8_ ||
                           shared_weights->m16_proj_ != m16_proj_)) {
        df_fail("shared drafter XE_DF_B16 / XE_DF_KV_INT8 / XE_DF_M16_PROJ differ");
    }
    if (small_xmx_ && (4 * (cfg_.hidden_size / cfg_.conv_group_size)) % 16) df_fail("small XMX requires N%16=0");
    if (shared_weights && shared_weights->use_w4_ != use_w4_) df_fail("shared drafter projection precision differs");
    use_i8_        = !bf16 && !use_w4_;
    use_ingest_i8_ = use_i8_ && !env_switch("XE_DFLASH_INGEST_BF16");
    use_fast_proj_ = use_i8_ && env_switch_default("XE_DFLASH_FAST_PROJ", true);
    use_xmx_attn_  = !env_switch("XE_DFLASH_NO_XMX_ATTN");
    use_graph_     = !env_switch("XE_DFLASH_NO_GRAPH");
    use_topk16_    = !env_switch("XE_DFLASH_TOPK64") && cfg_.selector_top_k <= 16;
    if ((head_w4_ && !fused_head_) || (fused_head_ && !use_topk16_))
        df_fail("W4 compact head requires fused head; fused head requires top-k <= 16 and TOPK64=0");
    if (!cfg_.dspine_gate_tensor.empty() && !(use_fast_proj_ || use_w4_)) {
        df_fail("dspine_config injection runs in the fused INT8/W4 propose path: unset XE_DFLASH_BF16 / XE_DFLASH_FAST_PROJ=0");
    }

    // Opt-in: split the drafter across both --tp GPUs. Unset or 0 keeps it on rank 0.
    int drafter_tp = 1;
    if (env_switch("XE_DFLASH_TP")) {
        if (tp_group_ == nullptr || tp_group_->tp_size_ != 2) df_fail("XE_DFLASH_TP=1 requires --tp 2");
        drafter_tp = 2;
    }
    if (shared_weights && shared_weights->tp_size() != drafter_tp) df_fail("shared drafter TP split differs");
    std::string plan_err;
    if (!make_dflash2_tp_plan(cfg_.hidden_size, cfg_.intermediate_size, cfg_.num_heads, cfg_.num_kv_heads,
                              cfg_.head_dim, drafter_tp, tp_plan_, plan_err)) {
        df_fail("XE_DFLASH_TP=1: " + plan_err);
    }
    for (int r = 0; r < tp_size(); ++r) {
        ranks_.push_back(std::make_unique<RankCtx>(*this, r == 0 ? target_ : *tp_group_->ranks_[(size_t)r], r));
        ranks_.back()->load_kernels(kernel_dir);
    }
    adaptive_k_    = env_switch_default("XE_DFLASH_ADAPTIVE_K", true);
    async_commit_  = env_switch_default("XE_ASYNC_COMMIT", true);
    defer_ctx_     = env_switch_default("XE_DFLASH_DEFER_CTX", true);
    if (adaptive_k_ && max_draft() > Qwen4AdaptiveK::kMaxK) df_fail("XE_DFLASH_ADAPTIVE_K=1 covers block_size <= 8");
    verify_cost_ = shared_weights ? shared_weights->verify_cost_ : std::make_shared<Qwen4VerifyCost>(target_.tp_size_);

    // Draft head: the compact INT8 head when asked for, the XeBit4 shadow head when the target ships one
    // (no TP exchange), else the target head (rank 0's shard, or both shards with XE_DFLASH_TP=1).
    const char* sh_env = std::getenv("XE_DFLASH_SHADOW_HEAD");
    const bool want_shadow = target_.has_shadow_lm_head_ && sh_env && std::string(sh_env) == "1";
    const int default_compact_v = (!want_shadow && target_.use_int8_lmh_ && vocab_map.empty() && cfg_.vocab_size > 65536) ? 65536 : 0;
    const int n_fixed = env_int("XE_DFLASH_COMPACT_V", default_compact_v, 0, cfg_.vocab_size);
    if (fused_head_ && n_fixed == 0 && vocab_map.empty()) df_fail("fused head requires the compact draft head");
    if (n_fixed > 0 || !vocab_map.empty()) {
        if (want_shadow) df_fail("XE_DFLASH_COMPACT_V / --dflash-vocab-map and XE_DFLASH_SHADOW_HEAD=1 exclude each other");
        head_ = Head::CompactInt8;
        init_compact_head(n_fixed, target_dir, vocab_map, shared_weights);
    } else if (want_shadow) {
        head_ = Head::Shadow;
        head_v_ = ranks_[0]->head_v_ = target_.lm_head_draft_.N;
    } else {
        head_ = target_.use_int8_lmh_ ? Head::TargetInt8 : Head::TargetBf16;
        for (auto& rk : ranks_) {
            rk->head_v_ = rk->target_.vocab_local_;
            rk->head_id_offset_ = rk->target_.vocab_start_;
            rk->lm_wg_ = (head_ == Head::TargetInt8) ? (rk->head_v_ + 127) / 128 : (rk->head_v_ + 7) / 8;
            head_v_ += rk->head_v_;
        }
    }
    for (auto& rk : ranks_) {
        rk->topk_chunks_ = (rk->head_v_ + 2047) / 2048;
        rk->topk16_chunks_ = fused_head_ ? rk->lm_wg_ : (rk->head_v_ + 1023) / 1024;
    }

    if (shared_weights) {
        // The second slot has independent mutable K/V, compact vocab rows, scratch, and graphs.
        // Immutable tensors belong to the same target runtime, so their device handles can be reused.
        h_sel_pred_cb_ = shared_weights->h_sel_pred_cb_;
        h_sel_succ_cb_ = shared_weights->h_sel_succ_cb_;
        const size_t bytes = kv_ring_bytes();
        const size_t sc_bytes = kv_scale_bytes();
        const size_t blk_bytes = chain_enabled_ ? (size_t)draft_rows_ * tp_plan_.kv_dim_local * sizeof(uint16_t) : 0;
        for (auto& rk : ranks_) {
            const RankCtx& src = *shared_weights->ranks_[(size_t)rk->rank_];
            rk->fc_w_ = src.fc_w_;
            rk->fc_i8_ = src.fc_i8_;
            rk->fc_w4_ = src.fc_w4_;
            rk->hidden_norm_w_ = src.hidden_norm_w_;
            rk->final_norm_w_ = src.final_norm_w_;
            rk->sel_hidden_proj_ = src.sel_hidden_proj_;
            rk->sel_pred_cb_ = src.sel_pred_cb_;
            rk->sel_succ_cb_ = src.sel_succ_cb_;
            rk->d_inv_freq_ = src.d_inv_freq_;
            rk->layers_ = src.layers_;
            rk->l0_.check_vram_budget(2 * (bytes + sc_bytes + blk_bytes) * rk->layers_.size(), "DFlash2 slot KV");
            for (auto& layer : rk->layers_) {
                layer.k_cache = rk->l0_.alloc_device(bytes, 64);
                layer.v_cache = rk->l0_.alloc_device(bytes, 64);
                layer.k_scale = kv_i8_ ? rk->l0_.alloc_device(sc_bytes, 64) : nullptr;
                layer.v_scale = kv_i8_ ? rk->l0_.alloc_device(sc_bytes, 64) : nullptr;
                layer.blk_k_save = chain_enabled_ ? rk->l0_.alloc_device(blk_bytes, 64) : nullptr;
                layer.blk_v_save = chain_enabled_ ? rk->l0_.alloc_device(blk_bytes, 64) : nullptr;
            }
        }
    } else {
        load_weights(draft_dir);
    }
    if (tp_size() > 1) setup_tp_allreduce();

    const size_t H = (size_t)cfg_.hidden_size, B = (size_t)draft_rows_;
    h_blk_emb_      = static_cast<uint16_t*>(l0_.alloc_host(B * H * 2, 64));
    h_anchor_       = static_cast<int*>(l0_.alloc_host(2 * sizeof(int), 64));
    h_ingest_args_  = static_cast<int*>(l0_.alloc_host(2 * sizeof(int), 64));
    h_ingest_args2_ = static_cast<int*>(l0_.alloc_host(2 * sizeof(int), 64));
    const uint16_t* mask_row = target_.h_embed_tokens_.data() + (size_t)cfg_.mask_token_id * H;
    for (size_t r = 1; r < B; ++r) std::memcpy(h_blk_emb_ + r * H, mask_row, H * 2);
    for (auto& rk : ranks_) rk->alloc_scratch();

    reset_state();
    // Every drafter GPU taps its own d_mixed_, which the TP ranks hold identically: no cross-GPU tap copy.
    if (!shared_weights) {
        for (auto& rk : ranks_) rk->target_.enable_dflash_taps(cfg_.target_layer_ids);
    }

    std::string taps;
    for (int L : cfg_.target_layer_ids) taps += (taps.empty() ? "" : ",") + std::to_string(L);
    const char* head_name = (head_ == Head::Shadow)     ? "shadow-xebit4"
                          : (head_ == Head::TargetInt8) ? "target-int8"
                          : (head_ == Head::TargetBf16) ? "target-bf16" : (head_w4_ ? "compact-w4" : "compact-int8");
    std::string head_cover;
    if (head_ == Head::CompactInt8) {
        head_cover = " (" + std::to_string(static_n_) + (vocab_map.empty() ? " first ids" : " map ids") + " + " +
                     std::to_string(ring_n_) + " ring" + (ranks_[0]->far_.q_pack ? ", far rows from the target checkpoint" : "") + ")";
    } else if (head_ != Head::Shadow && target_.tp_size_ > 1 && tp_size() == 1) {
        // Under TP the target head on rank 0 holds ids [0, V/2) only: drafts never propose ids above it.
        head_cover = " (TP rank-0 shard: draft ids < V only)";
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const char* proj_name = use_w4_ ? "w4a16" : !use_i8_ ? "bf16" : (use_fast_proj_ ? "int8-fast" : "int8-dpas");
    const char* ingest_name = use_w4_ ? "w4a16" : use_ingest_i8_ ? (use_graph_ ? "int8-graph" : "int8-eager")
                                             : (use_graph_ ? "bf16-graph" : "bf16-eager");
    std::printf("[dflash2-q4] %d layers (H=%d I=%d Hq=%d Hkv=%d block=%d window=%d causal=%d) taps=[%s] (+1 = HC-mixed "
                "input of layer L+1) head=%s V=%d%s proj=%s attn=%s ingest=%s topk=%s propose=%s in %.1f ms | GPU alloc: %.2f GiB\n",
                cfg_.num_layers, cfg_.hidden_size, cfg_.intermediate_size, cfg_.num_heads, cfg_.num_kv_heads,
                cfg_.block_size, cfg_.sliding_window, cfg_.is_causal ? 1 : 0, taps.c_str(), head_name, head_v_,
                head_cover.c_str(), proj_name,
                kv_i8_ ? "xmx-m16-kv-int8" : !use_xmx_attn_ ? "scalar" : b16_ ? "xmx-m16" : "xmx", ingest_name,
                fused_head_ ? "fused-top16" : use_topk16_ ? "q4df_topk16" : "qwen4_topk64",
                use_graph_ ? "graph" : "eager", ms, l0_.alloc_device_bytes_ / 1073741824.0);
    if (tp_size() > 1) {
        std::printf("[dflash2-q4] XE_DFLASH_TP=1: split over %d GPUs (%s all-reduce), per GPU Hq=%d Hkv=%d I=%d, "
                    "head rows %d + %d, selector codebooks in host RAM | GPU 1 alloc: %.2f GiB\n",
                    tp_size(), tp_group_->peer_p2p_ ? "P2P" : "host-WC", tp_plan_.num_heads_local,
                    tp_plan_.num_kv_heads_local, tp_plan_.intermediate_local, ranks_[0]->head_v_, ranks_[1]->head_v_,
                    ranks_[1]->l0_.alloc_device_bytes_ / 1073741824.0);
    }
    if (small_xmx_) std::printf("[dflash2-q4] small BF16 XMX conv and selector projections enabled\n");
    if (!cfg_.dspine_gate_tensor.empty()) {
        std::printf("[dflash2-q4] DSpine injection: elementwise gate %s, ping-pong residual\n", cfg_.dspine_gate_tensor.c_str());
    }
    if (adaptive_k_ || async_commit_ || defer_ctx_ || chain_enabled_) {
        std::printf("[dflash2-q4-flags] adaptive_k=%d async_commit=%d defer_ctx=%d chain=%d ring_cap=%d\n",
                    adaptive_k_ ? 1 : 0, async_commit_ ? 1 : 0, defer_ctx_ ? 1 : 0,
                    chain_enabled_ ? 1 : 0, ring_cap_);
    }
}

void Qwen4DFlash2Drafter::RankCtx::load_kernels(const std::string& kernel_dir) {
    const std::string flags = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread";
    const std::string flags128 = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt";
    mod_df2_      = l0_.load_module(kernel_dir, "qwen3_dflash2", flags);
    mod_q4df_     = l0_.load_module(kernel_dir, "qwen4_dflash2", flags);
    mod_q4df_128_ = l0_.load_module(kernel_dir, "qwen4_dflash2_decode128", flags128);
    k_rmsnorm_            = l0_.get_kernel(mod_df2_, "dflash2_rmsnorm_plain_bf16");
    k_add_rmsnorm_        = l0_.get_kernel(mod_df2_, "dflash2_add_rmsnorm_plain_bf16");
    k_gconv_              = l0_.get_kernel(mod_df2_, "dflash2_grouped_conv_bf16");
    k_ctx_kv_             = l0_.get_kernel(mod_df2_, "dflash2_ctx_kv_norm_rope_store_bf16");
    k_bf16_to_f32_        = l0_.get_kernel(mod_df2_, "dflash2_bf16_to_f32");
    k_taps_gather_        = l0_.get_kernel(mod_q4df_, "q4df_taps_gather_bf16");
    k_taps_gather_dev_    = l0_.get_kernel(mod_q4df_128_, "q4df_taps_gather_dev_bf16");
    k_ctx_kv_dev_         = l0_.get_kernel(mod_q4df_128_, "q4df_ctx_kv_norm_rope_store_dev_bf16");
    k_taps_actq8_dev_     = l0_.get_kernel(mod_q4df_128_, "q4df_taps_gather_actq8_dev");
    k_rmsnorm_actq8_      = l0_.get_kernel(mod_q4df_128_, "q4df_rmsnorm_actq8");
    k_gconv_pre_actq8_    = l0_.get_kernel(mod_q4df_128_, "q4df_gconv_pre_actq8");
    k_silu_mul_actq8_     = l0_.get_kernel(mod_q4df_128_, "q4df_silu_mul_actq8");
    k_attn_merge_actq8_   = l0_.get_kernel(mod_q4df_128_, "q4df_attn_merge_actq8");
    k_gconv_post_add_rms_ = l0_.get_kernel(mod_q4df_128_, "q4df_gconv_post_add_rmsnorm_bf16");
    k_i8_dpas_nosplit_    = l0_.get_kernel(mod_q4df_128_, "q4df_i8_dpas_m8_nosplit");
    k_i8_dpas_ks8_        = l0_.get_kernel(mod_q4df_128_, "q4df_i8_dpas_m8_ks8");
    k_i8_dpas_ks16_       = l0_.get_kernel(mod_q4df_128_, "q4df_i8_dpas_m8_ks16");
    // 256-GRF build: IGC 2.41 and 2.43 spill this kernel at 128 GRF. The drafter launches at most 32 of its
    // 16-thread work-groups, so the smaller thread count per Xe-core costs no occupancy.
    k_block_attn_xmx_     = l0_.get_kernel(mod_q4df_, "q4df_block_attn_xmx_bf16");
    // Opt-in kernels: looked up only when used, so packs built before them still serve the default path.
    const auto need = [](ze_kernel_handle_t k, const char* name) {
        if (k == nullptr) df_fail(std::string("kernel pack lacks ") + name + ": rebuild with kernels/build_all.sh");
    };
    if (d_.kv_i8_) {
        // 256-GRF build: the 16-row accumulators spill at 128 GRF (kernels/build_all.sh records the counts).
        k_block_attn_m16_i8_ = l0_.try_get_kernel(mod_q4df_, "q4df_block_attn_xmx_m16_i8kv");
        need(k_block_attn_m16_i8_, "q4df_block_attn_xmx_m16_i8kv");
        k_ctx_kv_dev_i8_ = l0_.try_get_kernel(mod_q4df_128_, "q4df_ctx_kv_norm_rope_store_dev_i8");
        need(k_ctx_kv_dev_i8_, "q4df_ctx_kv_norm_rope_store_dev_i8");
    } else if (d_.b16_) {
        k_block_attn_m16_ = l0_.try_get_kernel(mod_q4df_, "q4df_block_attn_xmx_m16_bf16");
        need(k_block_attn_m16_, "q4df_block_attn_xmx_m16_bf16");
    }
    if (!d_.cfg_.dspine_gate_tensor.empty()) {
        k_post_inj_ = l0_.try_get_kernel(mod_q4df_128_, "q4df_gconv_post_add_rmsnorm_inj_bf16");
        need(k_post_inj_, "q4df_gconv_post_add_rmsnorm_inj_bf16");
    }
    if (d_.m16_proj_ && d_.use_fast_proj_ && (d_.b16_ || dspine_m16_proj_explicit_on())) {
        k_i8_dpas_m16_nosplit_ = l0_.try_get_kernel(mod_q4df_128_, "q4df_i8_dpas_m16_nosplit");
        need(k_i8_dpas_m16_nosplit_, "q4df_i8_dpas_m16_nosplit");
        k_i8_dpas_m16_ks8_ = l0_.try_get_kernel(mod_q4df_128_, "q4df_i8_dpas_m16_ks8");
        need(k_i8_dpas_m16_ks8_, "q4df_i8_dpas_m16_ks8");
        k_i8_dpas_m16_ks16_ = l0_.try_get_kernel(mod_q4df_128_, "q4df_i8_dpas_m16_ks16");
        need(k_i8_dpas_m16_ks16_, "q4df_i8_dpas_m16_ks16");
    }
    k_attn_split_         = l0_.get_kernel(mod_q4df_, "q4df_block_attn_split_bf16");
    k_attn_merge_         = l0_.get_kernel(mod_q4df_, "q4df_attn_merge_bf16");
    k_qkv_rope_           = l0_.get_kernel(mod_q4df_, "q4df_qkv_norm_rope_bf16");
    k_score_edges_        = l0_.get_kernel(mod_q4df_, "q4df_score_all_edges_f32");
    k_topk16_s1_          = l0_.get_kernel(mod_q4df_, "q4df_topk16_s1");
    k_topk16_s2_          = l0_.get_kernel(mod_q4df_, "q4df_topk16_s2");
    k_head_gather_        = l0_.get_kernel(mod_q4df_, "q4df_head_gather_rows");
    k_remap_ids_          = l0_.get_kernel(mod_df2_, "dflash2_remap_ids");
    k_silu_mul_           = l0_.get_kernel(target_.mod_ops_, "silu_mul_bf16");
    k_topk64_s1_          = l0_.get_kernel(target_.mod_q4_128_, "qwen4_topk64_s1");
    k_topk64_s2_          = l0_.get_kernel(target_.mod_q4_128_, "qwen4_topk64_s2");
    k_actq8_              = l0_.get_kernel(target_.mod_q4_128_, "qwen4_actq8_rows");
    k_i8_dpas_            = l0_.get_kernel(target_.mod_q4_128_, "qwen4_i8_vnni_dpas_m8");
    k_lmh_actq8_          = l0_.get_kernel(target_.mod_q4_128_, "qwen4_lm_head_actq8");
    k_lmh_i8_             = l0_.get_kernel(target_.mod_q4_128_, "qwen4_lm_head_i8_vnni_dpas");
    k_lmh_bf16_           = l0_.get_kernel(target_.mod_ops_, "lm_head_bf16_gemv_softcap");
    if (d_.tp_size() > 1) {
        k_tp_ar_host_small_ = l0_.get_kernel(target_.mod_q4_128_, "qwen4_tp_ar_host_small_bf16");
        k_tp_ar_small_rows_ = l0_.try_get_kernel(target_.mod_q4_128_, "qwen4_tp_ar_small_rows_bf16");
        k_tp_ar_small_      = l0_.get_kernel(target_.mod_q4_128_, "qwen4_tp_ar_small_bf16");
    }
    if (!(d_.use_w4_ || d_.small_xmx_ || d_.fused_head_)) return;
    const auto xmx = l0_.load_module(kernel_dir, "dflash_xmx", flags128);
    if (d_.use_w4_) {
        k_w4_m8_ = l0_.get_kernel(xmx, "q4df_w4_m8");
        k_w4_m16_ = l0_.get_kernel(xmx, "q4df_w4_m16");
        k_w4_swiglu_ = l0_.get_kernel(xmx, "q4df_w4_swiglu_m8");
    }
    if (d_.small_xmx_) k_small_xmx_ = l0_.get_kernel(xmx, "q4df_small_bf16_m8");
    if (d_.head_w4_) {
        k_head_w4_ = l0_.get_kernel(xmx, "q4df_head_w4_top16");
        k_gather_w4_ = l0_.get_kernel(xmx, "q4df_head_gather_w4");
    } else if (d_.fused_head_) {
        k_head_i8_top16_ = l0_.get_kernel(xmx, "q4df_head_i8_top16");
    }
}

void Qwen4DFlash2Drafter::init_compact_head(int n_fixed, const std::string& target_dir, const std::string& vocab_map,
                                            const Qwen4DFlash2Drafter* shared) {
    const int V = cfg_.vocab_size;
    const int H = cfg_.hidden_size;
    if (!target_.use_int8_lmh_) df_fail("the compact draft head copies INT8 target head rows: unset XE_BF16_LMH");
    if (target_.vocab_start_ != 0) df_fail("the compact draft head needs the head shard that starts at id 0");

    std::vector<int> mapped;
    if (!vocab_map.empty()) {
        mapped = load_dflash_vocab_map(vocab_map, V);
    } else {
        mapped.resize(n_fixed);
        std::iota(mapped.begin(), mapped.end(), 0);
    }
    // n_fixed == 0 with a map keeps every file id. The no-map path always passes n_fixed == mapped.size().
    const int ring_n = env_int("XE_DFLASH_COMPACT_RING", 4096, 0, 4096);
    // Validates the whole map. A one-GPU drafter runs this table as is.
    DflashCompactState whole = make_dflash_compact_state(mapped, n_fixed, ring_n, V);
    static_n_ = whole.static_n;
    ring_n_ = whole.ring_n;
    if (!vocab_map.empty() && (int)mapped.size() > static_n_ && ring_n_ > 0) {
        const int from_tail = std::min(ring_n_, (int)mapped.size() - static_n_);
        std::printf("[dflash2-q4] compact ring keeps the next %d vocab-map ids after the %d fixed rows\n",
                    from_tail, static_n_);
    }
    const auto head_bytes = [&](size_t rows) {
        const size_t pad = (rows + 15) / 16 * 16;
        return pad * (head_w4_ ? H / 2 : H) + pad * (head_w4_ ? H / 128 : 1) * sizeof(float) + pad * 4 + rows * 8;
    };
    const TensorView* lm = nullptr;
    SafetensorsStore st;
    const auto target_lm_head = [&]() {
        if (lm == nullptr) {
            if (target_dir.empty()) df_fail("the compact draft head under TP needs the target checkpoint dir");
            st.open_dir(target_dir);
            lm = &expect_bf16(st, "lm_head.weight", {V, H});
        }
        return reinterpret_cast<const uint16_t*>(lm->data);
    };
    const auto read_local_rows = [](RankCtx& rk, int split) {
        rk.head_split_ = split;
        rk.head_w0_ = rk.head_w1_ = rk.target_.lm_head_i8_w_;
        rk.head_sc0_ = rk.head_sc1_ = rk.target_.lm_head_i8_sc_;
    };

    if (tp_size() == 1) {
        // Under TP this rank's target head holds ids [0, vocab_local_) only. Higher ids the head can hold (a fixed id,
        // or any ring id) come from INT8 rows of lm_head.weight [vocab_local_, V), quantized by the same row-wise
        // routine as the owning rank's head, so their bits match it. Later slots reuse that block.
        RankCtx& rk = *ranks_[0];
        const int split = target_.vocab_local_;
        read_local_rows(rk, split);
        bool need_far = false;
        if (split < V) {
            if (ring_n_ > 0) need_far = true;
            else {
                for (int s = 0; s < static_n_; ++s) {
                    if (whole.slot_id[s] >= split) { need_far = true; break; }
                }
            }
        }
        const RankCtx* src = shared ? shared->ranks_[0].get() : nullptr;
        const bool reuse_far = need_far && src && src->far_.q_pack && src->head_split_ == split;
        const size_t far_bytes = (need_far && !reuse_far) ? (size_t)(V - split) * (H + 4) : 0;
        l0_.check_vram_budget(head_bytes(whole.slot_id.size()) + far_bytes, "DFlash2 (Qwen4) compact draft head");
        if (reuse_far) {
            rk.far_ = src->far_;
        } else if (need_far) {
            rk.far_ = upload_bf16_rows_as_int8_vnni(l0_, target_lm_head() + (size_t)split * H, V - split, H);
        }
        if (rk.far_.q_pack) {
            rk.head_w1_ = rk.far_.q_pack;
            rk.head_sc1_ = rk.far_.d_row;
        }
        rk.build_compact_head(std::move(whole));
        head_v_ = rk.head_v_;
        return;
    }

    // XE_DFLASH_TP=1: half the fixed rows and an owner-local ring per GPU, so no GPU keeps far rows.
    if (static_n_ < 32) df_fail("XE_DFLASH_TP=1 needs at least 32 fixed compact-head ids (16 per GPU)");
    const int split = ranks_[1]->target_.vocab_start_;
    if (split != ranks_[0]->target_.vocab_local_ || split + ranks_[1]->target_.vocab_local_ != V) {
        df_fail("TP vocab shards do not tile [0, V)");
    }
    std::vector<int> starts, locals;
    for (auto& rk : ranks_) {
        if (!rk->target_.use_int8_lmh_) df_fail("the compact draft head needs the INT8 target head on every rank");
        starts.push_back(rk->target_.vocab_start_);
        locals.push_back(rk->target_.vocab_local_);
    }
    const auto shards = df_partition_compact_head(mapped, static_n_, ring_n_, V, starts, locals);
    fixed_mask_.assign((size_t)V, 0);
    for (int s = 0; s < static_n_; ++s) fixed_mask_[(size_t)whole.slot_id[s]] = 1;
    ring_n_ = 0;
    for (int r = 0; r < 2; ++r) {
        RankCtx& rk = *ranks_[(size_t)r];
        const Q4DFlash2CompactShard& sh = shards[(size_t)r];
        DflashCompactState state = make_dflash_compact_state(sh.mapped, sh.static_n, sh.ring_n(), V);
        ring_n_ += state.ring_n;
        read_local_rows(rk, split);
        // Fixed rows owned by the peer are read only now: quantize them from the checkpoint into a temporary
        // block (same routine, same bits as the owner's head), gather, free.
        int max_remote = -1;
        for (int s = 0; s < state.static_n; ++s) {
            const int id = state.slot_id[(size_t)s];
            if ((id < split) != (r == 0)) max_remote = std::max(max_remote, id);
        }
        Q4Linear remote;
        const int lo = (r == 0) ? split : 0;
        const int rows = max_remote < 0 ? 0 : std::min(V, (max_remote + 16) / 16 * 16) - lo;
        rk.l0_.check_vram_budget(head_bytes(state.slot_id.size()) + (size_t)rows * (H + 4),
                                 "DFlash2 (Qwen4) compact draft head shard");
        if (rows > 0) {
            remote = upload_bf16_rows_as_int8_vnni(rk.l0_, target_lm_head() + (size_t)lo * H, rows, H);
            (r == 0 ? rk.head_w1_ : rk.head_w0_) = remote.q_pack;
            (r == 0 ? rk.head_sc1_ : rk.head_sc0_) = remote.d_row;
        }
        rk.build_compact_head(std::move(state));
        if (rows > 0) {
            read_local_rows(rk, split); // ring ids are all local from here on
            rk.l0_.free_device(remote.q_pack, (size_t)rows * H);
            rk.l0_.free_device(remote.d_row, (size_t)rows * sizeof(float));
        }
        head_v_ += rk.head_v_;
    }
}

void Qwen4DFlash2Drafter::RankCtx::build_compact_head(DflashCompactState state) {
    compact_ = std::move(state);
    head_v_ = (int)compact_.slot_id.size();
    lm_wg_ = (head_v_ + 127) / 128;
    const size_t H = (size_t)d_.cfg_.hidden_size;
    const size_t head_v_pad = ((size_t)head_v_ + 15) / 16 * 16;
    const size_t weight_bytes = head_v_pad * (d_.head_w4_ ? H / 2 : H);
    const size_t scale_bytes = head_v_pad * (d_.head_w4_ ? H / 128 : 1) * sizeof(float);
    d_head_w_     = l0_.alloc_device(weight_bytes, 64);
    d_head_sc_    = l0_.alloc_device(scale_bytes, 64);
    d_head_ids_   = l0_.alloc_device(head_v_pad * sizeof(int), 64);
    d_head_pairs_ = l0_.alloc_device((size_t)head_v_ * 2 * sizeof(int), 64);
    h_head_pairs_ = static_cast<int*>(l0_.alloc_host((size_t)head_v_ * 2 * sizeof(int), 64));
    // The lm-head kernel reads whole 16-row blocks and masks rows >= head_v_: keep the padding rows zero.
    l0_.memset_zero(d_head_w_, weight_bytes);
    l0_.memset_zero(d_head_sc_, scale_bytes);
    l0_.memset_zero(d_head_ids_, head_v_pad * sizeof(int));
    for (int s = 0; s < head_v_; ++s) {
        h_head_pairs_[2 * s] = s;
        h_head_pairs_[2 * s + 1] = compact_.slot_id[s];
    }
    put_head_rows(head_v_);
}

void Qwen4DFlash2Drafter::RankCtx::put_head_rows(int n) {
    const int H = d_.cfg_.hidden_size;
    l0_.h2d(d_head_pairs_, h_head_pairs_, (size_t)n * 2 * sizeof(int));
    if (d_.head_w4_)
        l0_.launch(k_gather_w4_, (uint32_t)n, (uint32_t)(H / 128), 1, 16, 1, 1,
                   head_w0_, head_sc0_, head_w1_, head_sc1_, d_head_pairs_,
                   d_head_w_, d_head_sc_, d_head_ids_, head_split_, H);
    else l0_.launch(k_head_gather_, (uint32_t)n, 1, 1, 64, 1, 1,
               head_w0_, head_sc0_, head_w1_, head_sc1_, d_head_pairs_,
               d_head_w_, d_head_sc_, d_head_ids_, head_split_, H / 32);
    // Sync before h_head_pairs_ is refilled and before a recorded propose() reads the head.
    l0_.sync();
    target_.imm_dirty_ = false;
}

void Qwen4DFlash2Drafter::RankCtx::update_head_rows(const std::vector<int>& rows) {
    if (rows.empty()) return;
    for (size_t m = 0; m < rows.size(); ++m) {
        h_head_pairs_[2 * m] = rows[m];
        h_head_pairs_[2 * m + 1] = compact_.slot_id[rows[m]];
    }
    put_head_rows((int)rows.size());
}

void Qwen4DFlash2Drafter::observe_tokens(const int* ids, int n) {
    if (head_ != Head::CompactInt8 || n <= 0) return;
    if (tp_size() == 1) {
        ranks_[0]->update_head_rows(dflash_compact_observe(ranks_[0]->compact_, ids, n));
        return;
    }
    const auto routed = df_route_observed(ids, n, fixed_mask_, ranks_[1]->head_split_);
    for (auto& rk : ranks_) {
        const std::vector<int>& mine = routed[(size_t)rk->rank_];
        rk->update_head_rows(dflash_compact_observe(rk->compact_, mine.data(), (int)mine.size()));
    }
}

void Qwen4DFlash2Drafter::setup_tp_allreduce() {
    tp_slot_stride_ = 8 * cfg_.hidden_size; // largest block: 8 rows x H BF16 per rank per slot
    const int tp = tp_size();
    const size_t recv_bytes = (size_t)2 * tp * tp_slot_stride_ * 2u;
    const ze_kernel_indirect_access_flags_t ind =
        ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE | ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST | ZE_KERNEL_INDIRECT_ACCESS_FLAG_SHARED;
    for (auto& rk : ranks_) {
        rk->d_tp_epoch_ = rk->l0_.alloc_device(Qwen4Engine::kTpEpochBytes, 64);
        rk->d_tp_err_   = rk->l0_.alloc_host(64, 64);
        rk->l0_.memset_zero(rk->d_tp_epoch_, Qwen4Engine::kTpEpochBytes);
        std::memset(rk->d_tp_err_, 0, 64);
    }
    if (!tp_group_->peer_p2p_) {
        h_tp_flags_bytes_ = (size_t)tp * 64u * 32u * sizeof(uint32_t);
        h_tp_recv_  = l0_.alloc_host_wc(recv_bytes, 64);
        h_tp_flags_ = l0_.alloc_host_wc(h_tp_flags_bytes_, 64);
        std::memset(h_tp_flags_, 0, h_tp_flags_bytes_);
        for (auto& rk : ranks_) {
            ze_check(zeKernelSetIndirectAccess(rk->k_tp_ar_host_small_, ind), "zeKernelSetIndirectAccess(df_tp_host)");
            rk->l0_.sync();
        }
        return;
    }
    const size_t flag_bytes = (size_t)tp * sizeof(uint32_t);
    std::vector<uint64_t> recv_ptrs((size_t)tp), flag_ptrs((size_t)tp);
    for (auto& rk : ranks_) {
        rk->d_tp_recv_       = rk->l0_.alloc_device_peer(recv_bytes, 64);
        rk->d_tp_flags_      = rk->l0_.alloc_device_peer(flag_bytes, 64);
        rk->d_tp_peer_bufs_  = rk->l0_.alloc_device((size_t)tp * sizeof(uint64_t), 64);
        rk->d_tp_peer_flags_ = rk->l0_.alloc_device((size_t)tp * sizeof(uint64_t), 64);
        rk->l0_.memset_zero(rk->d_tp_flags_, flag_bytes);
        recv_ptrs[(size_t)rk->rank_] = reinterpret_cast<uint64_t>(rk->d_tp_recv_);
        flag_ptrs[(size_t)rk->rank_] = reinterpret_cast<uint64_t>(rk->d_tp_flags_);
    }
    for (auto& rk : ranks_) {
        ze_check(zeKernelSetIndirectAccess(rk->k_tp_ar_small_, ind), "zeKernelSetIndirectAccess(df_tp_small)");
        if (rk->k_tp_ar_small_rows_ != nullptr) {
            ze_check(zeKernelSetIndirectAccess(rk->k_tp_ar_small_rows_, ind), "zeKernelSetIndirectAccess(df_tp_rows)");
        }
        for (auto& peer : ranks_) {
            ze_check(zeContextMakeMemoryResident(rk->l0_.context_, rk->l0_.device_, peer->d_tp_recv_, recv_bytes),
                     "zeContextMakeMemoryResident(df_peer_recv)");
            ze_check(zeContextMakeMemoryResident(rk->l0_.context_, rk->l0_.device_, peer->d_tp_flags_, flag_bytes),
                     "zeContextMakeMemoryResident(df_peer_flags)");
        }
        rk->l0_.h2d(rk->d_tp_peer_bufs_, recv_ptrs.data(), (size_t)tp * sizeof(uint64_t));
        rk->l0_.h2d(rk->d_tp_peer_flags_, flag_ptrs.data(), (size_t)tp * sizeof(uint64_t));
        rk->l0_.sync();
    }
}

void Qwen4DFlash2Drafter::reset_tp_sync_state() {
    for (auto& rk : ranks_) {
        rk->l0_.sync_queue();
        rk->l0_.sync();
        rk->target_.imm_dirty_ = false;
        if (rk->d_tp_flags_) rk->l0_.memset_zero(rk->d_tp_flags_, (size_t)tp_size() * sizeof(uint32_t));
        rk->l0_.memset_zero(rk->d_tp_epoch_, Qwen4Engine::kTpEpochBytes);
        std::memset(rk->d_tp_err_, 0, 64);
        rk->l0_.sync();
    }
    if (h_tp_flags_) std::memset(h_tp_flags_, 0, h_tp_flags_bytes_);
}

// Call only after every drafter queue is synced.
void Qwen4DFlash2Drafter::check_tp_errors() {
    for (auto& rk : ranks_) {
        const uint32_t e = *static_cast<const volatile uint32_t*>(rk->d_tp_err_);
        if (e == 0u) continue;
        const int bad_rank = rk->rank_;
        reset_tp_sync_state();
        df_fail("TP peer barrier timeout on drafter rank " + std::to_string(bad_rank) +
                " (err=" + std::to_string(e) + "); drafter TP sync state reset");
    }
}

void Qwen4DFlash2Drafter::load_config(const std::string& draft_dir) {
    std::ifstream ifs(draft_dir + "/config.json");
    if (!ifs) df_fail("cannot open " + draft_dir + "/config.json");
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonVal root = JsonParser::parse(txt);

    auto req_int = [](const JsonVal& o, const char* k) -> int {
        if (!o.has(k) || o.at(k).type != JsonVal::Number) df_fail(std::string("config needs integer ") + k);
        return (int)o.at(k).as_int();
    };
    auto req_num = [](const JsonVal& o, const char* k) -> double {
        if (!o.has(k) || o.at(k).type != JsonVal::Number) df_fail(std::string("config needs number ") + k);
        return o.at(k).as_double();
    };
    // Keys this port does not implement must be absent or carry their neutral value.
    auto neutral_null = [](const JsonVal& o, const char* k) {
        if (o.has(k) && o.at(k).type != JsonVal::Null) df_fail(std::string("unsupported non-null ") + k);
    };
    auto neutral_bool = [](const JsonVal& o, const char* k, bool want) {
        if (o.has(k) && (o.at(k).type != JsonVal::Bool || o.at(k).as_bool() != want)) {
            df_fail(std::string("unsupported ") + k + " (need " + (want ? "true" : "false") + ")");
        }
    };
    auto neutral_num = [](const JsonVal& o, const char* k, double want) {
        if (o.has(k) && o.at(k).type != JsonVal::Null &&
            (o.at(k).type != JsonVal::Number || o.at(k).as_double() != want)) {
            df_fail(std::string("unsupported ") + k + " (need " + std::to_string(want) + ")");
        }
    };
    auto neutral_str = [](const JsonVal& o, const char* k, const char* want) {
        if (o.has(k) && (o.at(k).type != JsonVal::String || o.at(k).as_str() != want)) {
            df_fail(std::string("unsupported ") + k + " (need " + want + ")");
        }
    };

    bool is_df2 = false;
    if (root.has("architectures") && root.at("architectures").type == JsonVal::Array) {
        for (const auto& a : root.at("architectures").arr) {
            if (a.type == JsonVal::String && a.as_str() == "DFlash2DraftModel") is_df2 = true;
        }
    }
    if (!is_df2) df_fail("architectures must contain DFlash2DraftModel");
    if (root.has("quantization_config")) df_fail("quantized drafter checkpoints are not supported (BF16 only)");

    cfg_.hidden_size       = req_int(root, "hidden_size");
    cfg_.intermediate_size = req_int(root, "intermediate_size");
    cfg_.num_layers        = req_int(root, "num_hidden_layers");
    cfg_.num_heads         = req_int(root, "num_attention_heads");
    cfg_.num_kv_heads      = req_int(root, "num_key_value_heads");
    cfg_.head_dim          = req_int(root, "head_dim");
    cfg_.vocab_size        = req_int(root, "vocab_size");
    cfg_.sliding_window    = req_int(root, "sliding_window");
    cfg_.rms_norm_eps      = (float)req_num(root, "rms_norm_eps");
    if (!root.has("is_causal") || root.at("is_causal").type != JsonVal::Bool) df_fail("config needs boolean is_causal");
    cfg_.is_causal = root.at("is_causal").as_bool();
    neutral_str(root, "hidden_act", "silu");
    neutral_bool(root, "use_gemma_norm", false);
    neutral_bool(root, "attention_bias", false);
    neutral_bool(root, "attention_sink_bias", false);
    neutral_bool(root, "rope_is_neox_style", true);
    if (!root.has("rope_parameters") || root.at("rope_parameters").type != JsonVal::Object) {
        df_fail("config needs rope_parameters");
    }
    const auto& rp = root.at("rope_parameters");
    cfg_.rope_theta = req_num(rp, "rope_theta");
    neutral_str(rp, "rope_type", "default");
    neutral_num(rp, "partial_rotary_factor", 1.0);
    neutral_bool(rp, "use_fope", false);
    if (root.has("layer_types")) {
        const auto& lt = root.at("layer_types");
        if (lt.type != JsonVal::Array || (int)lt.arr.size() != cfg_.num_layers) df_fail("layer_types size != num_hidden_layers");
        for (const auto& t : lt.arr) {
            if (t.type != JsonVal::String || t.as_str() != "sliding_attention") df_fail("only sliding_attention layers are supported");
        }
    }

    if (!root.has("dflash_config") || root.at("dflash_config").type != JsonVal::Object) df_fail("config needs dflash_config");
    const auto& dc = root.at("dflash_config");
    cfg_.block_size      = req_int(dc, "block_size");
    cfg_.mask_token_id   = req_int(dc, "mask_token_id");
    cfg_.conv_group_size = req_int(dc, "conv_group_size");
    cfg_.selector_rank   = req_int(dc, "selector_rank");
    cfg_.selector_top_k  = req_int(dc, "selector_top_k");
    if (req_int(dc, "conv_kernel_size") != 2) df_fail("only conv_kernel_size=2 is supported");
    if (dc.has("num_target_layers") && dc.at("num_target_layers").type != JsonVal::Null &&
        dc.at("num_target_layers").as_int(-1) != target_.cfg_.num_layers) {
        df_fail("dflash_config.num_target_layers != target num_layers");
    }
    if (root.has("num_target_layers") && root.at("num_target_layers").type != JsonVal::Null &&
        root.at("num_target_layers").as_int(-1) != target_.cfg_.num_layers) {
        df_fail("num_target_layers != target num_layers");
    }
    neutral_str(dc, "attention_mode", "gqa");
    neutral_null(dc, "projector_type");
    neutral_null(dc, "attention_value_scale");
    neutral_null(dc, "final_logit_softcapping");
    neutral_num(dc, "output_multiplier", 1.0);
    neutral_num(dc, "input_embedding_scale", 1.0);
    neutral_bool(dc, "attention_sink_bias", false);
    if (dc.has("block_size") && root.has("block_size") && root.at("block_size").as_int(-1) != cfg_.block_size) {
        df_fail("block_size disagrees between config and dflash_config");
    }
    cfg_.dspine_gate_tensor = parse_dspine_config(root, "DFlash2 (Qwen4)").gate_tensor;
    if (!dc.has("target_layer_ids") || dc.at("target_layer_ids").type != JsonVal::Array) df_fail("dflash_config needs target_layer_ids");
    for (const auto& v : dc.at("target_layer_ids").arr) {
        if (v.type != JsonVal::Number) df_fail("target_layer_ids must be integers");
        cfg_.target_layer_ids.push_back((int)v.as_int());
    }

    const auto& tc = target_.cfg_;
    if (cfg_.hidden_size != tc.hidden_size) df_fail("hidden_size != target hidden_size");
    if (cfg_.vocab_size != tc.vocab_size) df_fail("vocab_size != target vocab_size");
    if (cfg_.head_dim != 128) df_fail("only head_dim=128 is supported");
    if (cfg_.num_heads <= 0 || cfg_.num_kv_heads <= 0 || cfg_.num_heads % cfg_.num_kv_heads != 0 ||
        cfg_.num_heads / cfg_.num_kv_heads > 16) {
        df_fail("need num_attention_heads % num_key_value_heads == 0 and a GQA group of at most 16");
    }
    if (cfg_.hidden_size % 128 != 0 || cfg_.intermediate_size % 128 != 0) df_fail("hidden/intermediate size must be multiples of 128");
    if (cfg_.conv_group_size <= 0 || cfg_.hidden_size % cfg_.conv_group_size != 0) df_fail("conv_group_size must divide hidden_size");
    if (cfg_.selector_rank != 256) df_fail("only selector_rank=256 is supported");
    if (cfg_.selector_top_k < 1 || cfg_.selector_top_k > 64) df_fail("selector_top_k out of [1..64]");
    if (cfg_.block_size < 2 || cfg_.block_size > kQ4DraftMaxRows || cfg_.block_size > target_.max_decode_batch_) {
        df_fail("block_size " + std::to_string(cfg_.block_size) + " out of [2.." +
                std::to_string(std::min(kQ4DraftMaxRows, target_.max_decode_batch_)) + "] (drafter rows, max verify batch)");
    }
    if (cfg_.mask_token_id < 0 || cfg_.mask_token_id >= cfg_.vocab_size) df_fail("mask_token_id out of vocab range");
    if (cfg_.sliding_window < 1) df_fail("sliding_window must be >= 1");
    if (cfg_.target_layer_ids.empty()) df_fail("target_layer_ids is empty");
    for (size_t i = 0; i < cfg_.target_layer_ids.size(); ++i) {
        const int L = cfg_.target_layer_ids[i];
        // feat_tap=1 reads the HC-mixed attention input of layer L+1, so L+1 must exist.
        if (L < 0 || L + 1 >= tc.num_layers) df_fail("target layer " + std::to_string(L) + " has no layer L+1 to tap");
        for (size_t j = 0; j < i; ++j) {
            if (cfg_.target_layer_ids[j] == L) df_fail("duplicate target layer " + std::to_string(L));
        }
    }
    n_taps_ = (int)cfg_.target_layer_ids.size();
    ring_cap_ = std::max(2048, cfg_.sliding_window);
}

void Qwen4DFlash2Drafter::load_weights(const std::string& draft_dir) {
    SafetensorsStore st;
    st.open_dir(draft_dir);

    // Tensor census: 6 global + 15 per layer, all BF16. Anything else (GPTQ qweight/scales, extra heads) fails closed.
    if (st.has("layers.0.self_attn.q_proj.qweight")) df_fail("GPTQ drafter checkpoints are not supported (use the BF16 checkpoint)");
    const size_t expect_tensors = 6 + (cfg_.dspine_gate_tensor.empty() ? 15 : 16) * (size_t)cfg_.num_layers;
    if (st.num_tensors() != expect_tensors) {
        df_fail("checkpoint has " + std::to_string(st.num_tensors()) + " tensors, expected " + std::to_string(expect_tensors));
    }

    if (tp_size() > 1) {
        const int64_t V = cfg_.vocab_size, R = cfg_.selector_rank;
        const auto host_codebook = [&](const char* name) {
            const auto* p = reinterpret_cast<const uint16_t*>(expect_bf16(st, name, {V, R}).data);
            return std::make_shared<const std::vector<uint16_t>>(p, p + (size_t)(V * R));
        };
        h_sel_pred_cb_ = host_codebook("candidate_selector.predecessor_codebook");
        h_sel_succ_cb_ = host_codebook("candidate_selector.successor_codebook");
    }
    for (auto& rk : ranks_) rk->load_weights(st);
}

void Qwen4DFlash2Drafter::RankCtx::load_weights(const SafetensorsStore& st) {
    const Q4DFlash2Config& cfg = d_.cfg_;
    const int64_t H = cfg.hidden_size, I = cfg.intermediate_size, V = cfg.vocab_size;
    const int64_t q_dim = (int64_t)cfg.num_heads * 128, kv_dim = (int64_t)cfg.num_kv_heads * 128;
    // This GPU's share (the whole tensor on a one-GPU drafter).
    const int64_t q_l = d_.tp_plan_.q_dim_local, kv_l = d_.tp_plan_.kv_dim_local, I_l = d_.tp_plan_.intermediate_local;
    const bool sharded = d_.tp_size() > 1;
    const int64_t conv_n = 2 * 2 * (H / cfg.conv_group_size);
    const int64_t R = cfg.selector_rank;
    const int n_taps = d_.n_taps_;

    // Weights + per-layer context K/V rings, checked before the first allocation. The INT8 path keeps
    // o_proj/gate_up/down as INT8 only (+ FP32 row scales) and adds an INT8 copy of q|k|v, whose BF16
    // rows ingest_context still reads.
    const int64_t qkv_e  = (q_l + 2 * kv_l) * H;
    const int64_t proj_e = H * q_l + 3 * I_l * H;
    const int64_t inj_e  = cfg.dspine_gate_tensor.empty() ? 0 : H;
    const int64_t bf16_e = 2 * H + 2 * 4 * H + 256 + 2 * conv_n * H + qkv_e + inj_e;
    const int64_t ring_bytes = 2 * (int64_t)(d_.kv_ring_bytes() + d_.kv_scale_bytes());
    const int64_t i8_sc  = 4 * (q_l + 2 * kv_l + H + 2 * I_l + H);
    const auto w4_bytes = [](int64_t n) { return n / 2 + n / 128 * 4; };
    const int64_t per_layer_bytes = ring_bytes +
                                    (d_.use_w4_ ? 2 * (bf16_e - qkv_e) + w4_bytes(proj_e + qkv_e) :
                                                  2 * bf16_e + (d_.use_i8_ ? proj_e + qkv_e + i8_sc : 2 * proj_e));
    const int64_t fc_e = H * n_taps * H;
    const int64_t sel_e = rank_ == 0 ? R * H + (sharded ? 0 : 2 * V * R) : 0;
    const int64_t global_bytes = (d_.use_w4_ ? w4_bytes(fc_e) : 2 * fc_e) + 2 * (2 * H + sel_e) +
                                 (d_.use_ingest_i8_ ? (H * n_taps * H + 4 * H) : 0);
    l0_.check_vram_budget((size_t)(global_bytes + cfg.num_layers * per_layer_bytes), "DFlash2 (Qwen4) drafter weights");

    const TensorView* tfc = &expect_bf16(st, "fc.weight", {H, H * n_taps});
    const Q4DFRows fc{reinterpret_cast<const uint16_t*>(tfc->data), (int)H};
    if (d_.use_w4_) fc_w4_ = w4_rows(l0_, {fc}, (int)(H * n_taps));
    else fc_w_ = upload_rows(l0_, {tfc});
    if (d_.use_ingest_i8_) fc_i8_ = int8_rows(l0_, {fc}, H * n_taps);
    hidden_norm_w_   = upload_rows(l0_, {&expect_bf16(st, "hidden_norm.weight", {H})});
    final_norm_w_    = upload_rows(l0_, {&expect_bf16(st, "norm.weight", {H})});
    if (rank_ == 0) {
        sel_hidden_proj_ = upload_rows(l0_, {&expect_bf16(st, "candidate_selector.hidden_projection.weight", {R, H})});
        if (!sharded) {
            sel_pred_cb_ = upload_rows(l0_, {&expect_bf16(st, "candidate_selector.predecessor_codebook", {V, R})});
            sel_succ_cb_ = upload_rows(l0_, {&expect_bf16(st, "candidate_selector.successor_codebook", {V, R})});
        }
    }

    layers_.resize(cfg.num_layers);
    for (int l = 0; l < cfg.num_layers; ++l) {
        auto& lw = layers_[l];
        const std::string lp = "layers." + std::to_string(l);
        lw.input_layernorm          = upload_rows(l0_, {&expect_bf16(st, lp + ".input_layernorm.weight", {H})});
        lw.post_attention_layernorm = upload_rows(l0_, {&expect_bf16(st, lp + ".post_attention_layernorm.weight", {H})});
        lw.q_norm                   = upload_rows(l0_, {&expect_bf16(st, lp + ".self_attn.q_norm.weight", {128})});
        lw.k_norm                   = upload_rows(l0_, {&expect_bf16(st, lp + ".self_attn.k_norm.weight", {128})});
        lw.attn_base_kernel         = upload_rows(l0_, {&expect_bf16(st, lp + ".attention_conv.base_kernel", {2, 2, H})});
        lw.mlp_base_kernel          = upload_rows(l0_, {&expect_bf16(st, lp + ".mlp_conv.base_kernel", {2, 2, H})});
        lw.attn_conv_proj = upload_rows(l0_, {&expect_bf16(st, lp + ".attention_conv.kernel_projection.weight", {conv_n, H})});
        lw.mlp_conv_proj  = upload_rows(l0_, {&expect_bf16(st, lp + ".mlp_conv.kernel_projection.weight", {conv_n, H})});
        if (!cfg.dspine_gate_tensor.empty()) {
            lw.inj_gate = upload_rows(l0_, {&expect_bf16(st, dspine_gate_name(cfg.dspine_gate_tensor, l), {H})});
        }
        const auto bf16 = [&](const char* name, const std::vector<int64_t>& shape) {
            return reinterpret_cast<const uint16_t*>(expect_bf16(st, lp + name, shape).data);
        };
        const uint16_t* wq = bf16(".self_attn.q_proj.weight", {q_dim, H});
        const uint16_t* wk = bf16(".self_attn.k_proj.weight", {kv_dim, H});
        const uint16_t* wv = bf16(".self_attn.v_proj.weight", {kv_dim, H});
        const uint16_t* wo = bf16(".self_attn.o_proj.weight", {H, q_dim});
        const uint16_t* wg = bf16(".mlp.gate_proj.weight", {I, H});
        const uint16_t* wu = bf16(".mlp.up_proj.weight", {I, H});
        const uint16_t* wd = bf16(".mlp.down_proj.weight", {H, I});

        // Column-parallel Q|K|V and gate|up: this GPU's output rows. Row-parallel o and down: its input columns.
        const std::vector<Q4DFRows> qkv{df_rank_rows(wq, (int)H, rank_, (int)q_l),
                                        df_rank_rows(wk, (int)H, rank_, (int)kv_l),
                                        df_rank_rows(wv, (int)H, rank_, (int)kv_l)};
        const std::vector<Q4DFRows> gate_up{df_rank_rows(wg, (int)H, rank_, (int)I_l),
                                            df_rank_rows(wu, (int)H, rank_, (int)I_l)};
        std::vector<uint16_t> o_cols, down_cols;
        if (sharded) {
            o_cols = df_slice_bf16_cols(wo, (int)H, (int)q_dim, (int)(rank_ * q_l), (int)q_l);
            down_cols = df_slice_bf16_cols(wd, (int)H, (int)I, (int)(rank_ * I_l), (int)I_l);
        }
        const std::vector<Q4DFRows> o{{sharded ? o_cols.data() : wo, (int)H}};
        const std::vector<Q4DFRows> down{{sharded ? down_cols.data() : wd, (int)H}};

        if (d_.use_w4_) {
            lw.qkv_w4 = w4_rows(l0_, qkv, (int)H);
            // Both arrays are N-tile-major. q_l starts a fresh tile.
            lw.kv_w4 = {static_cast<uint32_t*>(lw.qkv_w4.words) + q_l*H/8,
                        static_cast<float*>(lw.qkv_w4.scales) + q_l*H/128};
            lw.o_w4 = w4_rows(l0_, o, (int)q_l);
            lw.gate_up_w4 = w4_rows(l0_, gate_up, (int)H);
            lw.down_w4 = w4_rows(l0_, down, (int)I_l);
        } else {
            lw.qkv_proj = upload_rows(l0_, qkv, H);
            if (d_.use_i8_) {
                lw.qkv_i8     = int8_rows(l0_, qkv, H);
                // Zero-copy view of K|V rows [q_l, q_l + 2*kv_l) inside VNNI-packed qkv_i8 (q_l % 16 == 0).
                lw.kv_i8.bits   = 8;
                lw.kv_i8.K      = (int)H;
                lw.kv_i8.N      = (int)(2 * kv_l);
                lw.kv_i8.q_pack = static_cast<uint8_t*>(lw.qkv_i8.q_pack) + (size_t)q_l * (size_t)H;
                lw.kv_i8.d_row  = static_cast<float*>(lw.qkv_i8.d_row) + q_l;
                lw.o_i8       = int8_rows(l0_, o, q_l);
                lw.gate_up_i8 = int8_rows(l0_, gate_up, H);
                lw.down_i8    = int8_rows(l0_, down, I_l);
            } else {
                lw.o_proj  = upload_rows(l0_, o, q_l);
                lw.gate_up = upload_rows(l0_, gate_up, H);
                lw.down    = upload_rows(l0_, down, I_l);
            }
        }
        const size_t kv_bytes = d_.kv_ring_bytes();
        lw.k_cache = l0_.alloc_device(kv_bytes, 64);
        lw.v_cache = l0_.alloc_device(kv_bytes, 64);
        if (d_.kv_i8_) {
            lw.k_scale = l0_.alloc_device(d_.kv_scale_bytes(), 64);
            lw.v_scale = l0_.alloc_device(d_.kv_scale_bytes(), 64);
        }
        if (d_.chain_enabled_) {
            const size_t blk_bytes = (size_t)d_.draft_rows_ * kv_l * 2;
            lw.blk_k_save = l0_.alloc_device(blk_bytes, 64);
            lw.blk_v_save = l0_.alloc_device(blk_bytes, 64);
        }
    }

    std::vector<float> inv_f(64);
    for (int i = 0; i < 64; ++i) {
        inv_f[i] = 1.0f / std::pow((float)cfg.rope_theta, (float)(2 * i) / 128.0f);
    }
    d_inv_freq_ = l0_.alloc_device(64 * sizeof(float), 64);
    l0_.h2d(d_inv_freq_, inv_f.data(), 64 * sizeof(float));
    l0_.sync();
}

void Qwen4DFlash2Drafter::RankCtx::alloc_scratch() {
    const Q4DFlash2Config& cfg = d_.cfg_;
    const size_t H = (size_t)cfg.hidden_size, I = (size_t)d_.tp_plan_.intermediate_local;
    const size_t Hq = (size_t)d_.tp_plan_.num_heads_local;
    const size_t q_dim = Hq * 128, kv_dim = (size_t)d_.tp_plan_.kv_dim_local;
    const size_t conv_n = 4 * (H / (size_t)cfg.conv_group_size);
    const size_t rows = (size_t)target_.max_batch_;
    const size_t tk = (size_t)cfg.selector_top_k;
    const size_t B = (size_t)d_.draft_rows_;
    const bool sharded = d_.tp_size() > 1;

    d_ctx_in_   = l0_.alloc_device(rows * d_.n_taps_ * H * 2, 64);
    d_fc_out_   = l0_.alloc_device(rows * H * 2, 64);
    d_ctx_norm_ = l0_.alloc_device(rows * H * 2, 64);
    d_ctx_kv_   = l0_.alloc_device(rows * 2 * kv_dim * 2, 64);

    d_h_            = l0_.alloc_device(B * H * 2, 64);
    if (!cfg.dspine_gate_tensor.empty()) d_h_alt_ = l0_.alloc_device(B * H * 2, 64);
    d_norm_         = l0_.alloc_device(B * H * 2, 64);
    d_conv_coeff_   = l0_.alloc_device(B * conv_n * 2, 64);
    d_conv_out_     = l0_.alloc_device(B * H * 2, 64);
    d_qkv_          = l0_.alloc_device(B * (q_dim + 2 * kv_dim) * 2, 64);
    d_q_            = l0_.alloc_device(B * q_dim * 2, 64);
    d_kb_           = l0_.alloc_device(B * kv_dim * 2, 64);
    d_vb_           = l0_.alloc_device(B * kv_dim * 2, 64);
    d_attn_part_o_  = l0_.alloc_device(B * Hq * (size_t)kMaxSplits * 128 * sizeof(float), 64);
    d_attn_part_ml_ = l0_.alloc_device(B * Hq * (size_t)kMaxSplits * 2 * sizeof(float), 64);
    d_attn_out_     = l0_.alloc_device(B * q_dim * 2, 64);
    d_o_out_        = l0_.alloc_device(B * H * 2, 64);
    if (!d_.use_w4_) d_mlp_gu_ = l0_.alloc_device(B * 2 * I * 2, 64);
    d_mlp_act_      = l0_.alloc_device(B * I * 2, 64);
    d_mlp_out_      = l0_.alloc_device(B * H * 2, 64);

    if (head_v_ > 0) {
        if (d_.head_ == Head::Shadow) d_logits_bf16_ = l0_.alloc_device(B * (size_t)head_v_ * 2, 64);
        if (!d_.fused_head_) d_logits_ = l0_.alloc_device(B * (size_t)head_v_ * sizeof(float), 64);
        if (d_.head_ != Head::Shadow) {
            if (!d_.head_w4_) {
                d_lm_xi8_ = l0_.alloc_device(B * H, 64);
                d_lm_sx_ = l0_.alloc_device(B * sizeof(float), 64);
            }
            if (!d_.fused_head_) {
                d_lm_wg_val_ = l0_.alloc_device(B * (size_t)lm_wg_ * sizeof(float), 64);
                d_lm_wg_idx_ = l0_.alloc_device(B * (size_t)lm_wg_ * sizeof(int), 64);
            }
        }
        const size_t part_n = std::max((size_t)topk_chunks_ * 64, (size_t)topk16_chunks_ * 16);
        d_topk_part_val_ = l0_.alloc_device(B * part_n * sizeof(float), 64);
        d_topk_part_idx_ = l0_.alloc_device(B * part_n * sizeof(int), 64);
        d_cand_val_      = l0_.alloc_device(B * tk * sizeof(float), 64);
        d_cand_idx_      = l0_.alloc_device(B * tk * sizeof(int), 64);
        h_cand_idx_      = static_cast<int*>(l0_.alloc_host(B * tk * sizeof(int), 64));
        if (sharded) h_cand_val_ = static_cast<float*>(l0_.alloc_host(B * tk * sizeof(float), 64));
    }
    if (d_.use_i8_) {
        d_xi8_ = l0_.alloc_device(B * std::max({H, I, q_dim, (size_t)d_.n_taps_ * H}), 64);
        d_xsx_ = l0_.alloc_device(B * sizeof(float), 64);
    }
    if (rank_ == 0) {
        d_sel_hproj_ = l0_.alloc_device(B * (size_t)cfg.selector_rank * 2, 64);
        if (sharded) {
            h_sel_hproj_ = static_cast<uint16_t*>(l0_.alloc_host(B * (size_t)cfg.selector_rank * 2, 64));
        } else {
            d_edge_scores_ = l0_.alloc_device(B * tk * tk * sizeof(float), 64);
            h_edge_scores_ = static_cast<float*>(l0_.alloc_host(B * tk * tk * sizeof(float), 64));
        }
    }
    d_anchor_        = l0_.alloc_device(2 * sizeof(int), 64);
    d_ingest_args_   = l0_.alloc_device(2 * sizeof(int), 64);
    d_ingest_args2_  = l0_.alloc_device(2 * sizeof(int), 64);
}

size_t Qwen4DFlash2Drafter::kv_ring_bytes(int valid_tokens) const {
    const int n_pos = (valid_tokens >= 0) ? std::min(valid_tokens, ring_cap_) : ring_cap_;
    return (size_t)n_pos * (size_t)tp_plan_.num_kv_heads_local * (size_t)cfg_.head_dim * (kv_i8_ ? 1ULL : 2ULL);
}

size_t Qwen4DFlash2Drafter::kv_scale_bytes(int valid_tokens) const {
    if (!kv_i8_) return 0;
    const int n_pos = (valid_tokens >= 0) ? std::min(valid_tokens, ring_cap_) : ring_cap_;
    return (size_t)n_pos * (size_t)tp_plan_.num_kv_heads_local * sizeof(float);
}

// One layer's K (or V) snapshot: per GPU, the ring rows then (XE_DF_KV_INT8=1) their scales.
size_t Qwen4DFlash2Drafter::kv_snapshot_bytes(int valid_tokens) const {
    return 2ULL * (size_t)cfg_.num_layers * (size_t)tp_size() * (kv_ring_bytes(valid_tokens) + kv_scale_bytes(valid_tokens));
}

// A layer's snapshot is the GPUs' rings back to back. It is only restored by the drafter that took it.
void Qwen4DFlash2Drafter::capture_kv_snapshot(std::vector<std::vector<uint8_t>>& k_out,
                                              std::vector<std::vector<uint8_t>>& v_out,
                                              int valid_tokens) {
    for (auto& rk : ranks_) {
        rk->l0_.drain_deferred();
        rk->l0_.sync();
    }
    const size_t kv_bytes = kv_ring_bytes(valid_tokens);
    const size_t sc_bytes = kv_scale_bytes(valid_tokens);
    const size_t rank_bytes = kv_bytes + sc_bytes;
    const size_t total_bytes = rank_bytes * (size_t)tp_size();
    k_out.resize((size_t)cfg_.num_layers);
    v_out.resize((size_t)cfg_.num_layers);
    // Pre-allocate every destination buffer before queuing any D2H so an allocation failure cannot leave DMA in flight.
    for (size_t l = 0; l < k_out.size(); ++l) {
        k_out[l].resize(total_bytes);
        v_out[l].resize(total_bytes);
    }
    struct SyncOnExit {
        std::vector<std::unique_ptr<RankCtx>>& ranks;
        bool active = true;
        ~SyncOnExit() {
            if (!active) return;
            for (auto& rk : ranks) {
                try { rk->l0_.sync(); } catch (...) {}
            }
        }
    } guard{ranks_};
    for (size_t l = 0; l < k_out.size(); ++l) {
        for (auto& rk : ranks_) {
            uint8_t* kd = k_out[l].data() + (size_t)rk->rank_ * rank_bytes;
            uint8_t* vd = v_out[l].data() + (size_t)rk->rank_ * rank_bytes;
            rk->l0_.d2h(kd, rk->layers_[l].k_cache, kv_bytes);
            rk->l0_.d2h(vd, rk->layers_[l].v_cache, kv_bytes);
            if (sc_bytes) {
                rk->l0_.d2h(kd + kv_bytes, rk->layers_[l].k_scale, sc_bytes);
                rk->l0_.d2h(vd + kv_bytes, rk->layers_[l].v_scale, sc_bytes);
            }
        }
    }
    for (auto& rk : ranks_) rk->l0_.sync();
    guard.active = false;
}

void Qwen4DFlash2Drafter::restore_kv_snapshot(const std::vector<std::vector<uint8_t>>& k_in,
                                              const std::vector<std::vector<uint8_t>>& v_in) {
    if (k_in.size() != (size_t)cfg_.num_layers || v_in.size() != (size_t)cfg_.num_layers) {
        throw std::runtime_error("Qwen4DFlash2Drafter::restore_kv_snapshot: layer count mismatch");
    }
    const size_t tp = (size_t)tp_size();
    // Validate every layer before queuing any H2D so a mismatch cannot throw with DMA in flight.
    // XE_DF_KV_INT8=1: a GPU's slice is n_pos rows of Hkv * (128 INT8 + one FP32 scale).
    const size_t pos_bytes = kv_ring_bytes(1) + kv_scale_bytes(1);
    for (size_t l = 0; l < k_in.size(); ++l) {
        if (k_in[l].size() % tp != 0 || v_in[l].size() % tp != 0) {
            throw std::runtime_error("Qwen4DFlash2Drafter::restore_kv_snapshot: shard byte size mismatch");
        }
        if (kv_i8_) {
            const size_t ks = k_in[l].size() / tp, vs = v_in[l].size() / tp;
            if (ks != vs || ks % pos_bytes != 0 || ks / pos_bytes > (size_t)ring_cap_) {
                throw std::runtime_error("Qwen4DFlash2Drafter::restore_kv_snapshot: INT8 ring slice size mismatch");
            }
        }
    }
    for (auto& rk : ranks_) rk->l0_.drain_deferred();
    struct SyncOnExit {
        std::vector<std::unique_ptr<RankCtx>>& ranks;
        bool active = true;
        ~SyncOnExit() {
            if (!active) return;
            for (auto& rk : ranks) {
                try { rk->l0_.sync(); } catch (...) {}
            }
        }
    } guard{ranks_};
    for (size_t l = 0; l < k_in.size(); ++l) {
        const size_t k_slice = k_in[l].size() / tp, v_slice = v_in[l].size() / tp;
        for (auto& rk : ranks_) {
            const void* kp = k_in[l].data() + (size_t)rk->rank_ * k_slice;
            const void* vp = v_in[l].data() + (size_t)rk->rank_ * v_slice;
            if (kv_i8_) {
                const int n_pos = (int)(k_slice / pos_bytes);
                const size_t data = kv_ring_bytes(n_pos), sc = kv_scale_bytes(n_pos);
                rk->l0_.h2d(rk->layers_[l].k_cache, kp, data);
                rk->l0_.h2d(rk->layers_[l].v_cache, vp, data);
                rk->l0_.h2d(rk->layers_[l].k_scale, static_cast<const uint8_t*>(kp) + data, sc);
                rk->l0_.h2d(rk->layers_[l].v_scale, static_cast<const uint8_t*>(vp) + data, sc);
                continue;
            }
            rk->l0_.h2d(rk->layers_[l].k_cache, kp, k_slice);
            rk->l0_.h2d(rk->layers_[l].v_cache, vp, v_slice);
        }
    }
    for (auto& rk : ranks_) rk->l0_.sync();
    guard.active = false;
}

void Qwen4DFlash2Drafter::reset_state() {
    const size_t kv_bytes = kv_ring_bytes();
    for (auto& rk : ranks_) {
        rk->l0_.drain_deferred();
        for (auto& lw : rk->layers_) {
            rk->l0_.memset_zero(lw.k_cache, kv_bytes);
            rk->l0_.memset_zero(lw.v_cache, kv_bytes);
            if (kv_i8_) {
                rk->l0_.memset_zero(lw.k_scale, kv_scale_bytes());
                rk->l0_.memset_zero(lw.v_scale, kv_scale_bytes());
            }
        }
    }
    for (auto& rk : ranks_) {
        rk->l0_.sync();
        rk->target_.imm_dirty_ = false;
    }

    // Compact head: every request starts from the same ring, whatever earlier requests saw.
    if (head_ != Head::CompactInt8) return;
    for (auto& rk : ranks_) rk->update_head_rows(dflash_compact_reset(rk->compact_));
}

void Qwen4DFlash2Drafter::RankCtx::enqueue_ingest_slice(int n, void* d_args, const int* h_args) {
    const int H = d_.cfg_.hidden_size;
    const int Hkv = d_.tp_plan_.num_kv_heads_local;
    const int fc_k = d_.n_taps_ * H;
    const int kv_n = 2 * Hkv * 128;

    // Pinned {pos0, r0}: a recorded list reads it on replay, so ingest_context() refills h_ingest_args_ first.
    l0_.h2d(d_args, h_args, 2 * sizeof(int));

    if (d_.use_ingest_i8_) {
        l0_.launch(k_taps_actq8_dev_, (uint32_t)n, 1, 1, 256, 1, 1,
                   target_.dflash_taps_, d_xi8_, d_xsx_, d_args, H, d_.n_taps_, target_.max_batch_);
        launch_i8_dpas(fc_i8_, d_fc_out_, n, H, fc_k);
        // Quantize hidden_norm output once for all 5 layers' kv_i8 projections.
        l0_.launch(k_rmsnorm_actq8_, (uint32_t)n, 1, 1, 256, 1, 1,
                   d_fc_out_, hidden_norm_w_, d_xi8_, d_xsx_, H, d_.cfg_.rms_norm_eps);
        for (auto& lw : layers_) {
            launch_i8_dpas(lw.kv_i8, d_ctx_kv_, n, kv_n, H);
            enqueue_ctx_kv_store(lw, n, d_args);
        }
    } else {
        l0_.launch(k_taps_gather_dev_, (uint32_t)((fc_k / 8 + 63) / 64), (uint32_t)n, 1, 64, 1, 1,
                   target_.dflash_taps_, d_ctx_in_, d_args, H, d_.n_taps_, target_.max_batch_);
        if (d_.use_w4_) launch_w4(d_ctx_in_, fc_w4_, d_fc_out_, n, H, fc_k);
        else target_.launch_bf16_linear(d_ctx_in_, fc_w_, d_fc_out_, n, H, fc_k);
        l0_.launch(k_rmsnorm_, (uint32_t)n, 1, 1, 256, 1, 1,
                   d_fc_out_, hidden_norm_w_, d_ctx_norm_, H, d_.cfg_.rms_norm_eps);
        const size_t kv_row0 = (size_t)d_.tp_plan_.q_dim_local * (size_t)H;
        for (auto& lw : layers_) {
            if (d_.use_w4_) launch_w4(d_ctx_norm_, lw.kv_w4, d_ctx_kv_, n, kv_n, H);
            else target_.launch_bf16_linear(d_ctx_norm_, static_cast<uint16_t*>(lw.qkv_proj) + kv_row0, d_ctx_kv_,
                                            n, kv_n, H);
            enqueue_ctx_kv_store(lw, n, d_args);
        }
    }
}

// Context K-norm + RoPE + ring store of n projected rows at positions d_args[0] .. d_args[0] + n - 1.
void Qwen4DFlash2Drafter::RankCtx::enqueue_ctx_kv_store(const Q4DFlash2Layer& lw, int n, void* d_args) {
    const int Hkv = d_.tp_plan_.num_kv_heads_local;
    if (d_.kv_i8_) {
        l0_.launch(k_ctx_kv_dev_i8_, (uint32_t)Hkv, (uint32_t)n, 1, 64, 1, 1,
                   d_ctx_kv_, lw.k_norm, d_inv_freq_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale,
                   d_args, Hkv, d_.ring_cap_, d_.cfg_.rms_norm_eps);
        return;
    }
    l0_.launch(k_ctx_kv_dev_, (uint32_t)Hkv, (uint32_t)n, 1, 64, 1, 1,
               d_ctx_kv_, lw.k_norm, d_inv_freq_, lw.k_cache, lw.v_cache,
               d_args, Hkv, d_.ring_cap_, d_.cfg_.rms_norm_eps);
}

void Qwen4DFlash2Drafter::RankCtx::enqueue_ingest(int n) {
    // XE_ASYNC_COMMIT: this list may follow a deferred commit on the replay queue. A barrier without wait events
    // waits for all earlier work on the queue (Level Zero spec), so the order does not rest on driver behaviour.
    if (d_.async_commit_) l0_.barrier();
    if (n <= 8) {
        enqueue_ingest_slice(n, d_ingest_args_, d_.h_ingest_args_);
    } else {
        // n in 9..16: two <=8-row slices inside ONE recorded command list (zero eager fallback, full async defer!).
        enqueue_ingest_slice(8, d_ingest_args_, d_.h_ingest_args_);
        enqueue_ingest_slice(n - 8, d_ingest_args2_, d_.h_ingest_args2_);
    }
}

void Qwen4DFlash2Drafter::RankCtx::enqueue_prefill_ingest(int pos0, int n, int r0) {
    const int H = d_.cfg_.hidden_size;
    const int Hkv = d_.tp_plan_.num_kv_heads_local;
    const int fc_k = d_.n_taps_ * H;
    if (d_.kv_i8_) l0_.h2d(d_ingest_args_, d_.h_ingest_args_, 2 * sizeof(int));
    l0_.launch(k_taps_gather_, (uint32_t)((fc_k / 8 + 63) / 64), (uint32_t)n, 1, 64, 1, 1,
               target_.dflash_taps_, d_ctx_in_, H, d_.n_taps_, target_.max_batch_, r0);
    if (d_.use_w4_) launch_w4(d_ctx_in_, fc_w4_, d_fc_out_, n, H, fc_k);
    else target_.launch_bf16_linear(d_ctx_in_, fc_w_, d_fc_out_, n, H, fc_k);
    l0_.launch(k_rmsnorm_, (uint32_t)n, 1, 1, 256, 1, 1,
               d_fc_out_, hidden_norm_w_, d_ctx_norm_, H, d_.cfg_.rms_norm_eps);
    // Context K|V reuse the k_proj|v_proj rows of the fused q|k|v weight.
    const size_t kv_row0 = (size_t)d_.tp_plan_.q_dim_local * (size_t)H;
    for (auto& lw : layers_) {
        if (d_.use_w4_) launch_w4(d_ctx_norm_, lw.kv_w4, d_ctx_kv_, n, 2 * Hkv * 128, H);
        else target_.launch_bf16_linear(d_ctx_norm_, static_cast<uint16_t*>(lw.qkv_proj) + kv_row0, d_ctx_kv_,
                                        n, 2 * Hkv * 128, H);
        if (d_.kv_i8_) {
            enqueue_ctx_kv_store(lw, n, d_ingest_args_); // ingest_context() filled h_ingest_args_ = {pos0, r0}
            continue;
        }
        l0_.launch(k_ctx_kv_, (uint32_t)Hkv, (uint32_t)n, 1, 64, 1, 1,
                   d_ctx_kv_, lw.k_norm, d_inv_freq_, lw.k_cache, lw.v_cache,
                   pos0, Hkv, d_.ring_cap_, d_.cfg_.rms_norm_eps);
    }
    target_.imm_dirty_ = true;
}

void Qwen4DFlash2Drafter::ingest_context(int pos0, int n, int r0, bool defer) {
    if (n <= 0) return;
    if (r0 < 0 || pos0 < 0 || r0 + n > target_.max_batch_) df_fail("ingest_context rows out of range");
    target_slot_ = target_.active_slot_; // callers ingest with their own slot selected
    if (n > ring_cap_) { // only the last ring_cap positions can ever be attended to
        r0 += n - ring_cap_;
        pos0 += n - ring_cap_;
        n = ring_cap_;
    }
    if (n > 16) { // Prefill ingest: eager, with the same W4 weights as decode.
        if (kv_i8_) { // the INT8 store reads {pos0, r0} from the device, like the recorded ingest
            for (auto& rk : ranks_) rk->l0_.wait_submission(rk->ingest_seq_);
            h_ingest_args_[0] = pos0;
            h_ingest_args_[1] = r0;
        }
        for (auto& rk : ranks_) rk->enqueue_prefill_ingest(pos0, n, r0);
        if (kv_i8_) { // the H2D reads pinned h_ingest_args_ when it runs: finish before anyone refills it
            for (auto& rk : ranks_) {
                rk->l0_.sync();
                rk->target_.imm_dirty_ = false;
            }
        }
        return;
    }
    // a deferred ingest list still reads h_ingest_args_ / h_ingest_args2_
    for (auto& rk : ranks_) rk->l0_.wait_submission(rk->ingest_seq_);
    h_ingest_args_[0] = pos0;
    h_ingest_args_[1] = r0;
    if (n > 8) {
        h_ingest_args2_[0] = pos0 + 8;
        h_ingest_args2_[1] = r0 + 8;
    }
    if (use_graph_ && target_.use_graph_replay_ && !l0_.ts_enabled_) {
        for (auto& rk : ranks_) {
            ze_command_list_handle_t& g = rk->graph_ingest_[n];
            if (g == nullptr) {
                g = rk->l0_.begin_record();
                rk->enqueue_ingest(n);
                rk->l0_.end_record(g);
            }
            if (rk->target_.imm_dirty_) { rk->l0_.sync(); rk->target_.imm_dirty_ = false; }
        }
        for (auto& rk : ranks_) rk->l0_.submit_recorded(rk->graph_ingest_[n]);
        for (auto& rk : ranks_) {
            if (defer && async_commit_) rk->ingest_seq_ = rk->l0_.defer_last_submission(); // the list starts with the ordering barrier only then
            else rk->l0_.sync_queue();
        }
    } else {
        const auto t0 = std::chrono::steady_clock::now();
        l0_.ts_begin();
        for (auto& rk : ranks_) rk->enqueue_ingest(n);
        for (auto& rk : ranks_) {
            rk->l0_.sync();
            rk->target_.imm_dirty_ = false;
        }
        ts_report(l0_, "ingest n", n, t0);
    }
}

void Qwen4DFlash2Drafter::RankCtx::enqueue_draft_logits(void* h_rows, int K) {
    const int H = d_.cfg_.hidden_size;
    // Every head kernel but the shadow linear covers 8 rows; rows 8.. of a 16-row block run as a second slice
    // into the same [K, ...] outputs. K <= 8 is one slice: the launches the 8-row drafter issued.
    const auto bf16_row = [&](void* base, int r0) { return static_cast<void*>(static_cast<uint16_t*>(base) + (size_t)r0 * H); };
    const auto f32_at = [](void* base, size_t off) { return static_cast<void*>(static_cast<float*>(base) + off); };
    const auto i32_at = [](void* base, size_t off) { return static_cast<void*>(static_cast<int*>(base) + off); };
    const size_t part_row = (size_t)lm_wg_ * 16; // q4df_head_*_top16: [K, lm_wg, 16] candidates
    if (d_.head_w4_) {
        for_each_row_slice(K, [&](int r0, int m) {
            l0_.launch(k_head_w4_, (uint32_t)lm_wg_, 1, 1, 128, 1, 1, bf16_row(h_rows, r0), d_head_w_, d_head_sc_,
                       f32_at(d_topk_part_val_, r0 * part_row), i32_at(d_topk_part_idx_, r0 * part_row), m, head_v_, H);
        });
    } else if (d_.head_ == Head::Shadow) {
        target_.launch_linear(target_.lm_head_draft_, h_rows, d_logits_bf16_, K);
        const int tot = K * head_v_;
        l0_.launch(k_bf16_to_f32_, (uint32_t)((tot + 255) / 256), 1, 1, 256, 1, 1,
                   d_logits_bf16_, d_logits_, tot);
    } else if (d_.head_ == Head::TargetInt8 || d_.head_ == Head::CompactInt8) {
        const bool compact = (d_.head_ == Head::CompactInt8);
        l0_.launch(k_lmh_actq8_, (uint32_t)K, 1, 1, 256, 1, 1, h_rows, d_lm_xi8_, d_lm_sx_, H);
        for_each_row_slice(K, [&](int r0, int m) {
            void* xi = static_cast<int8_t*>(d_lm_xi8_) + (size_t)r0 * H;
            void* sx = f32_at(d_lm_sx_, (size_t)r0);
            if (d_.fused_head_) l0_.launch(k_head_i8_top16_, (uint32_t)lm_wg_, 1, 1, 128, 1, 1,
                       xi, sx, d_head_w_, d_head_sc_, f32_at(d_topk_part_val_, r0 * part_row),
                       i32_at(d_topk_part_idx_, r0 * part_row), m, head_v_, H);
            else l0_.launch(k_lmh_i8_, (uint32_t)lm_wg_, 1, 1, 128, 1, 1,
                       xi, sx, compact ? d_head_w_ : target_.lm_head_i8_w_,
                       compact ? d_head_sc_ : target_.lm_head_i8_sc_, f32_at(d_logits_, (size_t)r0 * head_v_),
                       f32_at(d_lm_wg_val_, (size_t)r0 * lm_wg_), i32_at(d_lm_wg_idx_, (size_t)r0 * lm_wg_), m, head_v_, H);
        });
    } else {
        const float softcap = 0.0f;
        for_each_row_slice(K, [&](int r0, int m) {
            l0_.launch(k_lmh_bf16_, (uint32_t)lm_wg_, 1, 1, 128, 1, 1,
                       bf16_row(h_rows, r0), target_.lm_head_bf16_, f32_at(d_logits_, (size_t)r0 * head_v_),
                       f32_at(d_lm_wg_val_, (size_t)r0 * lm_wg_), i32_at(d_lm_wg_idx_, (size_t)r0 * lm_wg_),
                       m, head_v_, H, softcap);
        });
    }
}

// INT8 VNNI DPAS matmul using already-quantized d_xi8_ / d_xsx_. Uses single-pass M=9..16 kernels when
// B in 9..16, XE_DF_M16_PROJ != 0 and use_fast_proj_, else 8-row slices (exact int32 sums per row).
void Qwen4DFlash2Drafter::RankCtx::launch_i8_dpas(const Q4Linear& w_i8, void* y, int B, int N, int K) {
    if ((N & 15) != 0 || (K & 63) != 0) df_fail("fast INT8 DPAS needs N%16==0 and K%64==0");
    if (B > 8 && B <= 16 && d_.m16_proj_ && d_.use_fast_proj_) {
        if (k_i8_dpas_m16_nosplit_ == nullptr || k_i8_dpas_m16_ks8_ == nullptr || k_i8_dpas_m16_ks16_ == nullptr) {
            df_fail("kernel pack lacks q4df_i8_dpas_m16_*: rebuild with kernels/build_all.sh");
        }
        if (N >= 4096) {
            l0_.launch(k_i8_dpas_m16_nosplit_, (uint32_t)((N + 127) / 128), 1, 1, 128, 1, 1,
                       d_xi8_, d_xsx_, w_i8.q_pack, w_i8.d_row, y, B, N, K);
        } else if (N >= 1024) {
            l0_.launch(k_i8_dpas_m16_ks8_, (uint32_t)((N + 31) / 32), 1, 1, 256, 1, 1,
                       d_xi8_, d_xsx_, w_i8.q_pack, w_i8.d_row, y, B, N, K);
        } else {
            l0_.launch(k_i8_dpas_m16_ks16_, (uint32_t)(N / 16), 1, 1, 256, 1, 1,
                       d_xi8_, d_xsx_, w_i8.q_pack, w_i8.d_row, y, B, N, K);
        }
        return;
    }
    for_each_row_slice(B, [&](int r0, int m) {
        void* xi = static_cast<int8_t*>(d_xi8_) + (size_t)r0 * K;
        void* sx = static_cast<float*>(d_xsx_) + r0;
        void* ys = static_cast<uint16_t*>(y) + (size_t)r0 * N;
        if (!d_.use_fast_proj_) {
            l0_.launch(k_i8_dpas_, (uint32_t)(N / 16), 1, 1, (K >= 4096) ? 256u : 128u, 1, 1,
                       xi, sx, w_i8.q_pack, w_i8.d_row, ys, m, N, K);
        } else if (N >= 4096) {
            l0_.launch(k_i8_dpas_nosplit_, (uint32_t)((N + 127) / 128), 1, 1, 128, 1, 1,
                       xi, sx, w_i8.q_pack, w_i8.d_row, ys, m, N, K);
        } else if (N >= 1024) {
            l0_.launch(k_i8_dpas_ks8_, (uint32_t)((N + 31) / 32), 1, 1, 256, 1, 1,
                       xi, sx, w_i8.q_pack, w_i8.d_row, ys, m, N, K);
        } else {
            l0_.launch(k_i8_dpas_ks16_, (uint32_t)(N / 16), 1, 1, 256, 1, 1,
                       xi, sx, w_i8.q_pack, w_i8.d_row, ys, m, N, K);
        }
    });
}

// y[B, N] = x[B, K] W^T. INT8 path: per-row INT8 activations, then XMX i8 DPAS with exact int32 sums.
void Qwen4DFlash2Drafter::RankCtx::launch_proj(void* x, void* w_bf16, const Q4Linear& w_i8, void* y, int B, int N, int K) {
    if (!d_.use_i8_) {
        target_.launch_bf16_linear(x, w_bf16, y, B, N, K);
        return;
    }
    l0_.launch(k_actq8_, (uint32_t)B, 1, 1, 256, 1, 1, x, d_xi8_, d_xsx_, K);
    launch_i8_dpas(w_i8, y, B, N, K);
}

void Qwen4DFlash2Drafter::RankCtx::launch_w4(void* x, const Q4DFW4& w, void* y, int M, int N, int K) {
    const int tile = M <= 8 ? 8 : 16;
    l0_.launch(tile == 8 ? k_w4_m8_ : k_w4_m16_, (uint32_t)(N/16), (uint32_t)((M+tile-1)/tile), 1, 128, 1, 1,
               x, w.words, w.scales, y, M, N, K);
}

void Qwen4DFlash2Drafter::RankCtx::launch_small(void* x, void* w, void* y, int M, int N, int K) {
    if (!d_.small_xmx_) {
        target_.launch_bf16_linear(x, w, y, M, N, K);
        return;
    }
    for_each_row_slice(M, [&](int r0, int m) { // q4df_small_bf16_m8 covers 8 rows
        l0_.launch(k_small_xmx_, (uint32_t)(N/16), 1, 1, 128, 1, 1, static_cast<uint16_t*>(x) + (size_t)r0 * K, w,
                   static_cast<uint16_t*>(y) + (size_t)r0 * N, m, N, K);
    });
}

// XE_DFLASH_TP=1: sums the GPUs' row-parallel partial [B, H] in place. A no-op on a one-GPU drafter.
void Qwen4DFlash2Drafter::RankCtx::enqueue_tp_allreduce(void* buf, int B) {
    const int tp = d_.tp_size();
    if (tp <= 1) return;
    const int H = d_.cfg_.hidden_size;
    if (!d_.tp_group_->peer_p2p_) {
        l0_.launch(k_tp_ar_host_small_, (uint32_t)B, 1u, 1u, 256u, 1u, 1u,
                   buf, d_.h_tp_recv_, d_.h_tp_flags_, d_tp_epoch_, d_tp_err_,
                   rank_, tp, H, d_.tp_slot_stride_);
        return;
    }
    if (!target_.tp_ar_small_1wg_) {
        l0_.launch(k_tp_ar_small_rows_, (uint32_t)B, 1u, 1u, 256u, 1u, 1u,
                   buf, d_tp_peer_bufs_, d_tp_peer_flags_, d_tp_epoch_, d_tp_err_,
                   rank_, tp, H, d_.tp_slot_stride_, target_.tp_p2p_posted_flag_);
    } else {
        l0_.launch(k_tp_ar_small_, 1u, 1u, 1u, 256u, 1u, 1u,
                   buf, d_tp_peer_bufs_, d_tp_peer_flags_, d_tp_epoch_, d_tp_err_,
                   rank_, tp, B * H, d_.tp_slot_stride_);
    }
}

// Block attention partials of B rows into d_attn_part_o_ / d_attn_part_ml_. Every variant has the same grid
// per (kv head group, split), so the recorded lists key on (K, splits) alone.
void Qwen4DFlash2Drafter::RankCtx::enqueue_block_attn(const Q4DFlash2Layer& lw, int B, int splits) {
    const Q4DFlash2Config& cfg = d_.cfg_;
    const int Hq = d_.tp_plan_.num_heads_local;
    const int Hkv = d_.tp_plan_.num_kv_heads_local;
    const int G = Hq / Hkv;
    const int n_hg = (G + 7) / 8;
    const int causal = cfg.is_causal ? 1 : 0;
    const float attn_scale = 1.0f / std::sqrt(128.0f);
    if (B > kQ4DraftMaxRows) df_fail("block attention covers at most 16 rows");
    if (d_.kv_i8_) {
        l0_.launch(k_block_attn_m16_i8_, (uint32_t)(Hkv * n_hg), (uint32_t)splits, 1, 256, 1, 1,
                   d_q_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, d_kb_, d_vb_, d_attn_part_o_, d_attn_part_ml_,
                   d_anchor_, B, Hq, Hkv, cfg.sliding_window, d_.ring_cap_, causal, attn_scale);
    } else if (!d_.use_xmx_attn_) {
        l0_.launch(k_attn_split_, (uint32_t)Hkv, (uint32_t)B, (uint32_t)splits, (uint32_t)(16 * G), 1, 1,
                   d_q_, lw.k_cache, lw.v_cache, d_kb_, d_vb_, d_attn_part_o_, d_attn_part_ml_,
                   d_anchor_, B, Hq, Hkv, cfg.sliding_window, d_.ring_cap_, causal, attn_scale);
    } else if (d_.b16_) {
        l0_.launch(k_block_attn_m16_, (uint32_t)(Hkv * n_hg), (uint32_t)splits, 1, 256, 1, 1,
                   d_q_, lw.k_cache, lw.v_cache, d_kb_, d_vb_, d_attn_part_o_, d_attn_part_ml_,
                   d_anchor_, B, Hq, Hkv, cfg.sliding_window, d_.ring_cap_, causal, attn_scale);
    } else {
        if (B > 8) df_fail("q4df_block_attn_xmx_bf16 covers at most 8 rows");
        l0_.launch(k_block_attn_xmx_, (uint32_t)(Hkv * n_hg), (uint32_t)splits, 1, 256, 1, 1,
                   d_q_, lw.k_cache, lw.v_cache, d_kb_, d_vb_, d_attn_part_o_, d_attn_part_ml_,
                   d_anchor_, B, Hq, Hkv, cfg.sliding_window, d_.ring_cap_, causal, attn_scale);
    }
}

void Qwen4DFlash2Drafter::RankCtx::enqueue_propose(int K, int splits) {
    const Q4DFlash2Config& cfg = d_.cfg_;
    const int B = 1 + K;
    const int H = cfg.hidden_size;
    const int I = d_.tp_plan_.intermediate_local;
    const int Hq = d_.tp_plan_.num_heads_local;
    const int Hkv = d_.tp_plan_.num_kv_heads_local;
    const int qkv_n = (Hq + 2 * Hkv) * 128;
    const int conv_n = 4 * (H / cfg.conv_group_size);
    const int pre_side = 0, post_side = 1;

    // Always order behind earlier replay-queue work (deferred commit/ingest or another slot's propose_submit).
    l0_.barrier();
    // Pinned sources: a recorded list reads them when it runs, so propose() refills them before each replay.
    l0_.h2d(d_h_, d_.h_blk_emb_, (size_t)B * H * 2);
    l0_.h2d(d_anchor_, d_.h_anchor_, 2 * sizeof(int));

    if (d_.use_fast_proj_ || d_.use_w4_) {
        const bool inject = !cfg.dspine_gate_tensor.empty();
        void* const hbuf[2] = {d_h_, d_h_alt_}; // DSpine ping-pong: hbuf[0] receives the H2D above
        auto pre_conv = [&](void* base) {
            if (d_.use_w4_) {
                l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                           d_norm_, d_conv_coeff_, base, d_conv_out_, B, H, cfg.conv_group_size, pre_side);
            } else {
                l0_.launch(k_gconv_pre_actq8_, (uint32_t)B, 1, 1, 256, 1, 1,
                           d_norm_, d_conv_coeff_, base, d_xi8_, d_xsx_, H, cfg.conv_group_size);
            }
        };
        l0_.launch(k_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                   d_h_, layers_[0].input_layernorm, d_norm_, H, cfg.rms_norm_eps);
        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& lw = layers_[l];
            launch_small(d_norm_, lw.attn_conv_proj, d_conv_coeff_, B, conv_n, H);
            pre_conv(lw.attn_base_kernel);
            if (d_.use_w4_) launch_w4(d_conv_out_, lw.qkv_w4, d_qkv_, B, qkv_n, H);
            else launch_i8_dpas(lw.qkv_i8, d_qkv_, B, qkv_n, H);

            l0_.launch(k_qkv_rope_, (uint32_t)(Hq + Hkv), (uint32_t)B, 1, 64, 1, 1,
                       d_qkv_, lw.q_norm, lw.k_norm, d_inv_freq_, d_q_, d_kb_, d_vb_,
                       d_anchor_, Hq, Hkv, cfg.rms_norm_eps);
            if (d_.chain_enabled_ && lw.blk_k_save && lw.blk_v_save) {
                const size_t save_bytes = (size_t)K * (size_t)Hkv * 128 * 2;
                l0_.d2d(lw.blk_k_save, d_kb_, save_bytes);
                l0_.d2d(lw.blk_v_save, d_vb_, save_bytes);
            }
            enqueue_block_attn(lw, B, splits);
            if (Hq <= 16 && !d_.use_w4_) {
                l0_.launch(k_attn_merge_actq8_, (uint32_t)B, 1, 1, (uint32_t)(16 * Hq), 1, 1,
                           d_attn_part_o_, d_attn_part_ml_, d_xi8_, d_xsx_, Hq, splits);
                launch_i8_dpas(lw.o_i8, d_o_out_, B, H, Hq * 128);
            } else {
                l0_.launch(k_attn_merge_, (uint32_t)Hq, (uint32_t)B, 1, 16, 1, 1,
                           d_attn_part_o_, d_attn_part_ml_, d_attn_out_, Hq, splits);
                if (d_.use_w4_) launch_w4(d_attn_out_, lw.o_w4, d_o_out_, B, H, Hq * 128);
                else launch_proj(d_attn_out_, lw.o_proj, lw.o_i8, d_o_out_, B, H, Hq * 128);
            }
            enqueue_tp_allreduce(d_o_out_, B);

            // DSpine: the layer input stays in hbuf[layer_in] for the whole layer, so the injection rows the MLP
            // post-add reads are never written by a concurrent work-group (no in-place race).
            const DspineLayerBufs hb = dspine_layer_bufs(l);
            if (inject) {
                l0_.launch(k_post_inj_, (uint32_t)B, 1, 1, 256, 1, 1,
                           d_o_out_, d_conv_coeff_, lw.attn_base_kernel, hbuf[hb.layer_in], hbuf[hb.layer_out],
                           hbuf[hb.layer_in], lw.inj_gate, lw.post_attention_layernorm, d_norm_,
                           H, cfg.conv_group_size, cfg.rms_norm_eps, 0);
            } else {
                l0_.launch(k_gconv_post_add_rms_, (uint32_t)B, 1, 1, 256, 1, 1,
                           d_o_out_, d_conv_coeff_, lw.attn_base_kernel, d_h_, lw.post_attention_layernorm,
                           d_norm_, H, cfg.conv_group_size, cfg.rms_norm_eps);
            }

            launch_small(d_norm_, lw.mlp_conv_proj, d_conv_coeff_, B, conv_n, H);
            pre_conv(lw.mlp_base_kernel);
            if (d_.use_w4_) {
                for_each_row_slice(B, [&](int r0, int m) { // q4df_w4_swiglu_m8 covers 8 rows
                    l0_.launch(k_w4_swiglu_, (uint32_t)(I/16), 1, 1, 256, 1, 1,
                               static_cast<uint16_t*>(d_conv_out_) + (size_t)r0 * H, lw.gate_up_w4.words,
                               lw.gate_up_w4.scales, static_cast<uint16_t*>(d_mlp_act_) + (size_t)r0 * I, m, I, H);
                });
                launch_w4(d_mlp_act_, lw.down_w4, d_o_out_, B, H, I);
            } else {
                launch_i8_dpas(lw.gate_up_i8, d_mlp_gu_, B, 2 * I, H);
                l0_.launch(k_silu_mul_actq8_, (uint32_t)B, 1, 1, 256, 1, 1, d_mlp_gu_, d_xi8_, d_xsx_, I);
                launch_i8_dpas(lw.down_i8, d_o_out_, B, H, I);
            }
            enqueue_tp_allreduce(d_o_out_, B);

            void* next_norm_w = (l + 1 < cfg.num_layers) ? layers_[l + 1].input_layernorm : final_norm_w_;
            if (inject) {
                l0_.launch(k_post_inj_, (uint32_t)B, 1, 1, 256, 1, 1,
                           d_o_out_, d_conv_coeff_, lw.mlp_base_kernel, hbuf[hb.layer_out], hbuf[hb.layer_out],
                           hbuf[hb.layer_in], lw.inj_gate, next_norm_w, d_norm_,
                           H, cfg.conv_group_size, cfg.rms_norm_eps, 1);
            } else {
                l0_.launch(k_gconv_post_add_rms_, (uint32_t)B, 1, 1, 256, 1, 1,
                           d_o_out_, d_conv_coeff_, lw.mlp_base_kernel, d_h_, next_norm_w,
                           d_norm_, H, cfg.conv_group_size, cfg.rms_norm_eps);
            }
        }
    } else {
        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& lw = layers_[l];
            if (l == 0) {
                l0_.launch(k_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                           d_h_, lw.input_layernorm, d_norm_, H, cfg.rms_norm_eps);
            } else {
                l0_.launch(k_add_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                           d_h_, d_mlp_out_, lw.input_layernorm, d_norm_, H, cfg.rms_norm_eps);
            }

            launch_small(d_norm_, lw.attn_conv_proj, d_conv_coeff_, B, conv_n, H);
            l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                       d_norm_, d_conv_coeff_, lw.attn_base_kernel, d_conv_out_,
                       B, H, cfg.conv_group_size, pre_side);

            launch_proj(d_conv_out_, lw.qkv_proj, lw.qkv_i8, d_qkv_, B, qkv_n, H);
            l0_.launch(k_qkv_rope_, (uint32_t)(Hq + Hkv), (uint32_t)B, 1, 64, 1, 1,
                       d_qkv_, lw.q_norm, lw.k_norm, d_inv_freq_, d_q_, d_kb_, d_vb_,
                       d_anchor_, Hq, Hkv, cfg.rms_norm_eps);
            if (d_.chain_enabled_ && lw.blk_k_save && lw.blk_v_save) {
                const size_t save_bytes = (size_t)K * (size_t)Hkv * 128 * 2;
                l0_.d2d(lw.blk_k_save, d_kb_, save_bytes);
                l0_.d2d(lw.blk_v_save, d_vb_, save_bytes);
            }
            enqueue_block_attn(lw, B, splits);
            l0_.launch(k_attn_merge_, (uint32_t)Hq, (uint32_t)B, 1, 16, 1, 1,
                       d_attn_part_o_, d_attn_part_ml_, d_attn_out_, Hq, splits);
            launch_proj(d_attn_out_, lw.o_proj, lw.o_i8, d_o_out_, B, H, Hq * 128);
            enqueue_tp_allreduce(d_o_out_, B);

            l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                       d_o_out_, d_conv_coeff_, lw.attn_base_kernel, d_conv_out_,
                       B, H, cfg.conv_group_size, post_side);
            l0_.launch(k_add_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                       d_h_, d_conv_out_, lw.post_attention_layernorm, d_norm_, H, cfg.rms_norm_eps);

            launch_small(d_norm_, lw.mlp_conv_proj, d_conv_coeff_, B, conv_n, H);
            l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                       d_norm_, d_conv_coeff_, lw.mlp_base_kernel, d_conv_out_,
                       B, H, cfg.conv_group_size, pre_side);
            launch_proj(d_conv_out_, lw.gate_up, lw.gate_up_i8, d_mlp_gu_, B, 2 * I, H);
            l0_.launch(k_silu_mul_, (uint32_t)((I + 2047) / 2048), (uint32_t)B, 1, 256, 1, 1,
                       d_mlp_gu_, d_mlp_act_, I);
            launch_proj(d_mlp_act_, lw.down, lw.down_i8, d_o_out_, B, H, I);
            enqueue_tp_allreduce(d_o_out_, B);
            l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                       d_o_out_, d_conv_coeff_, lw.mlp_base_kernel, d_mlp_out_,
                       B, H, cfg.conv_group_size, post_side);
        }

        l0_.launch(k_add_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                   d_h_, d_mlp_out_, final_norm_w_, d_norm_, H, cfg.rms_norm_eps);
    }
    void* h_mask = static_cast<uint16_t*>(d_norm_) + H; // rows 1..K predict positions anchor_pos+1 .. anchor_pos+K

    const int top_k = cfg.selector_top_k;
    if (head_v_ > 0) {
        enqueue_draft_logits(h_mask, K);
        if (d_.use_topk16_) {
            if (!d_.fused_head_) l0_.launch(k_topk16_s1_, (uint32_t)((topk16_chunks_ + 3) / 4), (uint32_t)K, 1, 64, 1, 1,
                       d_logits_, d_topk_part_val_, d_topk_part_idx_, head_v_, topk16_chunks_);
            l0_.launch(k_topk16_s2_, 1, (uint32_t)K, 1, 256, 1, 1,
                       d_topk_part_val_, d_topk_part_idx_, d_cand_val_, d_cand_idx_, topk16_chunks_, top_k);
        } else {
            l0_.launch(k_topk64_s1_, (uint32_t)((topk_chunks_ + 3) / 4), (uint32_t)K, 1, 64, 1, 1,
                       d_logits_, d_topk_part_val_, d_topk_part_idx_, head_v_, topk_chunks_);
            l0_.launch(k_topk64_s2_, 1, (uint32_t)K, 1, 256, 1, 1,
                       d_topk_part_val_, d_topk_part_idx_, d_cand_val_, d_cand_idx_, topk_chunks_, top_k);
        }
        // Compact head: top-k indices are head rows; the selector and the host need token ids.
        if (d_.head_ == Head::CompactInt8) {
            l0_.launch(k_remap_ids_, (uint32_t)((K * top_k + 255) / 256), 1, 1, 256, 1, 1,
                       d_cand_idx_, d_head_ids_, K * top_k);
        }
    }

    if (d_.tp_size() == 1) {
        launch_small(h_mask, sel_hidden_proj_, d_sel_hproj_, K, cfg.selector_rank, H);
        l0_.launch(k_score_edges_, (uint32_t)K, (uint32_t)top_k, 1, 16, 1, 1,
                   sel_pred_cb_, sel_succ_cb_, d_sel_hproj_, d_cand_idx_, d_cand_val_,
                   d_edge_scores_, d_anchor_, top_k);
        l0_.d2h(h_cand_idx_,    d_cand_idx_,    (size_t)K * top_k * sizeof(int));
        l0_.d2h(h_edge_scores_, d_edge_scores_, (size_t)K * top_k * top_k * sizeof(float));
        return;
    }
    // XE_DFLASH_TP=1: each GPU returns its shard's candidates; the host merges them and scores the selector.
    if (head_v_ > 0) {
        l0_.d2h(h_cand_val_, d_cand_val_, (size_t)K * top_k * sizeof(float));
        l0_.d2h(h_cand_idx_, d_cand_idx_, (size_t)K * top_k * sizeof(int));
    }
    if (rank_ == 0) {
        launch_small(h_mask, sel_hidden_proj_, d_sel_hproj_, K, cfg.selector_rank, H);
        l0_.d2h(h_sel_hproj_, d_sel_hproj_, (size_t)K * cfg.selector_rank * sizeof(uint16_t));
    }
}

bool Qwen4DFlash2Drafter::propose_submit(int anchor_tok, int anchor_pos, int K) {
    if (K < 1 || K > cfg_.block_size - 1) df_fail("propose K out of range [1 .. block_size-1]");
    if (anchor_tok < 0 || anchor_tok >= cfg_.vocab_size) df_fail("anchor token out of vocab range");
    if (anchor_pos < 0) df_fail("negative anchor position");
    const int H = cfg_.hidden_size;
    // The key split count follows the deepest block row and fixes the attention grid, so it keys the graph.
    const int max_keys = std::min(anchor_pos, cfg_.sliding_window - 1) + 1 + K;
    const int splits = std::clamp((max_keys + 127) / 128, 1, kMaxSplits);

    std::memcpy(h_blk_emb_, target_.h_embed_tokens_.data() + (size_t)anchor_tok * H, (size_t)H * 2);
    h_anchor_[0] = anchor_pos;
    h_anchor_[1] = anchor_tok;
    observe_tokens(&anchor_tok, 1); // compact head: the anchor joins the ring before drafting
    verify_cost_->note_submit();
    // With two drafter GPUs every list is recorded on both before either is submitted: a GPU never spins in the
    // all-reduce while the host still records its peer.
    if (use_graph_ && target_.use_graph_replay_ && !l0_.ts_enabled_) {
        for (auto& rk : ranks_) {
            ze_command_list_handle_t& g = rk->graph_propose_[K][splits];
            if (g == nullptr) {
                g = rk->l0_.begin_record();
                rk->enqueue_propose(K, splits);
                rk->l0_.end_record(g);
            }
            // ingest_context leaves work on the immediate list; the replay queue does not order behind it.
            if (rk->target_.imm_dirty_) { rk->l0_.sync(); rk->target_.imm_dirty_ = false; }
        }
        for (auto& rk : ranks_) rk->l0_.submit_recorded(rk->graph_propose_[K][splits]);
        return true;
    }
    for (auto& rk : ranks_) rk->l0_.drain_deferred();
    const auto t0 = std::chrono::steady_clock::now();
    l0_.ts_begin();
    if (tp_size() == 1) {
        ranks_[0]->enqueue_propose(K, splits);
        l0_.sync();
        target_.imm_dirty_ = false;
    } else {
        // Eager / profiled: the immediate lists cannot be used, so record throwaway lists.
        std::vector<ze_command_list_handle_t> cls;
        const auto destroy = [&] {
            for (size_t r = 0; r < cls.size(); ++r) ranks_[r]->l0_.destroy_recorded(cls[r]);
        };
        try {
            for (auto& rk : ranks_) {
                if (rk->target_.imm_dirty_) { rk->l0_.sync(); rk->target_.imm_dirty_ = false; }
                cls.push_back(rk->l0_.begin_record());
                rk->enqueue_propose(K, splits);
                rk->l0_.end_record(cls.back());
            }
            for (size_t r = 0; r < cls.size(); ++r) ranks_[r]->l0_.submit_recorded(cls[r]);
            sync_propose();
        } catch (...) {
            for (auto& rk : ranks_) rk->l0_.abort_record();
            destroy();
            throw;
        }
        destroy();
    }
    ts_report(l0_, "propose K", K, t0);
    return false;
}

void Qwen4DFlash2Drafter::sync_propose() {
    for (auto& rk : ranks_) rk->l0_.sync_queue();
}

unsigned Qwen4DFlash2Drafter::recorded_verify_mask(int K, bool topk) const {
    if (!target_.use_graph_replay_ || l0_.ts_enabled_ || target_.mrope_step_active_ ||
        target_slot_ < 0 || target_slot_ >= 8) {
        return ~0u;
    }
    unsigned mask = 0;
    for (int k = 1; k <= K; ++k) {
        const int bucket = target_.depth_bucket(h_anchor_[0] + k); // the deepest verify row picks the list
        if (target_.graph_verify_[target_slot_][1 + k][bucket][topk ? 1 : 0]) mask |= 1u << k;
    }
    return mask;
}

void Qwen4DFlash2Drafter::propose_finish(int K, const SamplingParams& sp, Sampler& sampler,
                                         int* draft_out, int* q_ids_out, float* q_probs_out,
                                         float* conf_out) {
    // TP ranks always take the top-k list; one GPU takes it only for GPU top-k sampling.
    verify_cost_->note_finish(recorded_verify_mask(K, target_.tp_size_ > 1 || sp.uses_gpu_topk()));
    const int top_k = cfg_.selector_top_k;
    const RankCtx& root = *ranks_[0];
    // XE_DFLASH_TP=1: merge the GPUs' candidate shards here and score only the active predecessor row of each
    // step on the host (K x top_k edges instead of K x top_k^2, no second GPU round trip).
    const bool sharded = tp_size() > 1;
    float merged_val[kQ4DraftMaxRows * 64];
    int merged_id[kQ4DraftMaxRows * 64];
    if (sharded) {
        check_tp_errors();
        std::vector<Q4DFlash2CandShard> shards;
        for (const auto& rk : ranks_) {
            if (rk->head_v_ == 0) continue;
            const int offset = head_ == Head::CompactInt8 ? 0 : rk->head_id_offset_;
            shards.push_back({rk->h_cand_val_, rk->h_cand_idx_, offset});
        }
        df_merge_vocab_topk(shards, K, top_k, merged_val, merged_id);
    }
    const int* cand_ids = sharded ? merged_id : root.h_cand_idx_;

    // Greedy (T=0) or sampled chain over the selector's edge scores; q = the distribution each draft was drawn from.
    int prev_idx = 0;
    float local_probs[64];
    float host_scores[64];
    for (int step = 0; step < K; ++step) {
        const int* ids = cand_ids + (size_t)step * top_k;
        const float* row = host_scores;
        if (sharded) {
            df_score_selector_row_f32(h_sel_pred_cb_->data(), h_sel_succ_cb_->data(), root.h_sel_hproj_ + (size_t)step * 256,
                                      step == 0 ? h_anchor_[1] : draft_out[step - 1], ids,
                                      merged_val + (size_t)step * top_k, top_k, host_scores);
        } else {
            row = root.h_edge_scores_ + ((size_t)step * top_k + prev_idx) * top_k;
        }
        // Taken before this step's draw: an adaptive-K rule may use it to decide whether this draft is verified
        // (the drawn candidate's own q may not; see qwen4_adaptive_k.hpp).
        if (conf_out) conf_out[step] = top_prob_t1(row, top_k);
        float* p_dst = q_probs_out ? (q_probs_out + (size_t)step * top_k) : local_probs;
        const int chosen = sampler.sample_small_logits(row, top_k, sp.temperature, p_dst);
        draft_out[step] = ids[chosen];
        if (q_ids_out) std::memcpy(q_ids_out + (size_t)step * top_k, ids, (size_t)top_k * sizeof(int));
        prev_idx = chosen;
    }
}

void Qwen4DFlash2Drafter::stage_chain_kv(int blk1_pos, int blk1_k) {
    if (!chain_enabled_) df_fail("stage_chain_kv called without chain_enabled");
    if (blk1_pos < 0 || blk1_k < 1 || blk1_k > max_draft()) df_fail("stage_chain_kv args out of range");
    if (ring_cap_ < cfg_.sliding_window + blk1_k) df_fail("ring_cap too small for non-destructive 2-block chaining");
    const size_t row_bytes = (size_t)tp_plan_.kv_dim_local * 2;
    const int slot0 = blk1_pos % ring_cap_;
    const int n1 = std::min(blk1_k, ring_cap_ - slot0);
    const int n2 = blk1_k - n1;
    for (auto& rk : ranks_) {
        L0Runtime& l0 = rk->l0_;
        for (auto& lw : rk->layers_) {
            l0.d2d(static_cast<uint8_t*>(lw.k_cache) + (size_t)slot0 * row_bytes, lw.blk_k_save, (size_t)n1 * row_bytes);
            l0.d2d(static_cast<uint8_t*>(lw.v_cache) + (size_t)slot0 * row_bytes, lw.blk_v_save, (size_t)n1 * row_bytes);
            if (n2 > 0) {
                l0.d2d(lw.k_cache, static_cast<const uint8_t*>(lw.blk_k_save) + (size_t)n1 * row_bytes, (size_t)n2 * row_bytes);
                l0.d2d(lw.v_cache, static_cast<const uint8_t*>(lw.blk_v_save) + (size_t)n1 * row_bytes, (size_t)n2 * row_bytes);
            }
        }
    }
    for (auto& rk : ranks_) {
        rk->l0_.sync();
        rk->target_.imm_dirty_ = false;
    }
}

void Qwen4DFlash2Drafter::propose(int anchor_tok, int anchor_pos, int K, const SamplingParams& sp,
                                  Sampler& sampler, int* draft_out, int* q_ids_out, float* q_probs_out,
                                  float* conf_out) {
    if (propose_submit(anchor_tok, anchor_pos, K)) {
        sync_propose();
    }
    propose_finish(K, sp, sampler, draft_out, q_ids_out, q_probs_out, conf_out);
}

void Qwen4DFlash2Drafter::propose_chained(int blk1_pos, int blk1_k, int anchor_tok, int K2,
                                          const SamplingParams& sp, Sampler& sampler,
                                          int* draft_out, int* q_ids_out, float* q_probs_out,
                                          float* conf_out) {
    if (!chain_enabled_) df_fail("propose_chained requires chain_enabled");
    stage_chain_kv(blk1_pos, blk1_k);
    propose(anchor_tok, blk1_pos + blk1_k, K2, sp, sampler, draft_out, q_ids_out, q_probs_out, conf_out);
}

} // namespace xe2
