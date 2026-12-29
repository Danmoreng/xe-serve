// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "l0_runtime.hpp"
#include "exl3_dense_dec_sk.hpp"
#include "exl3_dense_prefill.hpp"
#include "qwen4_exl3.hpp"
#include "safetensors.hpp"
#include "sampler.hpp"
#include "xefitq_v4_dispatch.hpp"
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace xe2 {

struct Inkling2Config {
    int hidden_size = 2304;
    int num_layers = 24;
    int vocab_size = 201024;
    int unpadded_vocab_size = 200058;
    int num_heads = 24;
    int num_kv_heads = 8;
    int head_dim = 128;
    int d_rel = 16;
    int rel_extent = 1024;
    int sliding_window = 1024;
    int sconv_kernel = 4;
    int n_layers_per_block = 6;
    bool attn_res_normalize_values = true;
    int n_experts = 128;
    int top_k = 8;
    int intermediate_size = 1152;
    float mlp_gate_softcap = 4.0f;
    float mlp_up_softcap = 25.0f;
    float route_scale = 8.0f;
    float final_logit_softcapping = 30.0f;
    float rms_norm_eps = 1e-6f;
    int core_start = 6;
    int core_end = 18;
    int num_passes = 3;
    int gate_rank = 64;
    int eos_token_id = 200006;
    bool is_exl3 = false;
    bool is_xefitq_v4 = false;
    Exl3PrefillDtype exl3_prefill_dtype = Exl3PrefillDtype::Auto;
    std::vector<bool> is_local;
};

struct Ink2Exl3Part {
    Q4Exl3Part base;
    bool reuse_prev_suh = false;
};

struct Ink2Exl3Linear {
    bool is_exl3 = false;
    int K = 0;
    int N = 0;
    std::vector<Ink2Exl3Part> parts;
};

struct Ink2Exl3Moe {
    bool is_exl3 = false;
    int bg = 0; // gate bits2
    int bu = 0; // up bits2
    int bd = 0; // down bits2
    void* w_gate = nullptr;   // [E, (D/128)*(2*bg), I] uint32
    void* suh_gate = nullptr; // [E, D] fp16
    void* svh_gate = nullptr; // [E, I] fp16
    void* w_up = nullptr;     // [E, (D/128)*(2*bu), I] uint32
    void* suh_up = nullptr;   // [E, D] fp16
    void* svh_up = nullptr;   // [E, I] fp16
    void* w_down = nullptr;   // [E, (I/128)*(2*bd), D] uint32
    void* suh_down = nullptr; // [E, I] fp16
    void* svh_down = nullptr; // [E, D] fp16
};

struct Inkling2LayerWeights {
    bool is_local = true;
    bool is_mxfp8 = false;
    bool is_core = false;
    bool attn_is_exl3 = false;
    bool attn_is_xefitq = false;

    void* attn_norm_w = nullptr;   // BF16 [1 or 3, 2304]
    void* mlp_norm_w = nullptr;    // BF16 [2304]
    void* w_all_qkv = nullptr;     // BF16 [8608 or 8672, 2304] (BF16 path)
    int   n_all_qkv = 8608;
    void* wo_ud = nullptr;         // BF16 [2304, 3072] (BF16 path)

    // Native EXL3 (mul1) attention projections
    Ink2Exl3Linear qside_exl3;     // [wq(3072), wr(384), gate(3072)] -> N=6528, K=2304
    Ink2Exl3Linear wk_exl3;        // N=1024, K=2304
    Ink2Exl3Linear wv_exl3;        // N=1024, K=2304
    Ink2Exl3Linear wo_exl3;        // N=2304, K=3072
    // Native XeFITQ v4.1 attention projections (0 B SLM)
    XeFitqV4Linear wq_xefitq;
    XeFitqV4Linear wr_xefitq;
    XeFitqV4Linear wgate_attn_xefitq;
    XeFitqV4Linear wk_xefitq;
    XeFitqV4Linear wv_xefitq;
    XeFitqV4Linear wo_xefitq;
    void* w_sink_bf16 = nullptr;   // BF16 [24, 2304]
    void* w_dk_bf16 = nullptr;     // BF16 [32, 2304] (global layers)
    void* w_dv_bf16 = nullptr;     // BF16 [32, 2304] (global layers)

    void* q_scale = nullptr;       // BF16 [24, 128]
    void* r_scale = nullptr;       // BF16 [24, 16]
    void* rel_proj = nullptr;      // BF16 [16, 1024]

    void* k_sconv_w = nullptr;     // static BF16 [1024, 4] or dynamic [4, 1024]
    void* v_sconv_w = nullptr;
    void* attn_sconv_w = nullptr;  // BF16 [2304, 4]
    void* mlp_sconv_w = nullptr;   // BF16 [2304, 4]

    void* gate_w = nullptr;        // BF16 [128, 2304]
    void* gate_bias = nullptr;     // F32  [128]

    // NVFP4 / MXFP8 MoE weights
    void* w13_w = nullptr;
    void* w13_s = nullptr;
    void* w13_outer = nullptr;
    void* w2_w = nullptr;
    void* w2_s = nullptr;
    void* w2_outer = nullptr;

    // Native EXL3 (mul1) MoE weights
    Ink2Exl3Moe moe_exl3;

    // Loop core controllers (only for l in [core_start, core_end))
    void* ctrl_down = nullptr;     // BF16 [4, 64, 4608] (attn, k, v, mlp)
    void* ctrl_gf = nullptr;       // BF16 [4, 4608, 64] ([gain; forget])
};

struct Inkling2Visit {
    int layer_id = 0;
    int pass_idx = 0;
    bool is_local = true;
    int kv_cap = 0;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    void* k_ring = nullptr;
    void* v_ring = nullptr;
    void* attn_ring = nullptr;
    void* mlp_ring = nullptr;
};

// Host-side prefix snapshot of one slot's full state at a token count (Tier-2 prefix cache).
// Local visits store only the sliding window rows [w0, n_tokens) (restore scatters them back by
// pos % kv_cap); global visits store rows [0, n_tokens); every visit adds its four short-conv rings.
struct Ink2VisitPrefixBlob {
    bool is_local = true;
    int rows = 0;          // rows captured of this visit's cache ([0, n) global, window local)
    std::vector<uint8_t> k, v;
};
struct Ink2VisitRingBlob {
    std::vector<uint8_t> k_ring, v_ring, attn_ring, mlp_ring;
};
struct Ink2SlotPrefix {
    int n_tokens = 0;
    std::vector<Ink2VisitPrefixBlob> visits;
    std::vector<Ink2VisitRingBlob> rings;
    size_t bytes() const {
        size_t b = 0;
        for (const auto& v : visits) b += v.k.size() + v.v.size();
        for (const auto& r : rings)
            b += r.k_ring.size() + r.v_ring.size() + r.attn_ring.size() + r.mlp_ring.size();
        return b;
    }
};

class Inkling2Engine {
public:
    L0Runtime& l0_;
    Inkling2Config cfg_;
    int max_seq_ = 32768;
    // max_m_: largest forward_batch (prompt chunk). Local KV rings keep the 1024-key window plus one chunk
    // (and DSpark slack), so ring_cap_ follows it: 1152 + max_m_ (1216 at the former max_m_ = 64).
    int ring_cap_ = 1152 + 2048;
    int max_m_ = 2048;
    int num_slots_ = 1;
    bool use_graph_replay_ = true;

    // Kernels
    ze_module_handle_t mod_ = nullptr;
    ze_module_handle_t mod_dec128_ = nullptr;
    ze_module_handle_t mod_xe2_ = nullptr;
    ze_module_handle_t mod_exl3_ = nullptr;
    ze_module_handle_t mod_exl3_128_ = nullptr;
    ze_kernel_handle_t k_topk_s1_ = nullptr;
    ze_kernel_handle_t k_topk_s2_ = nullptr;
    ze_kernel_handle_t k_mass_s1_ = nullptr;
    ze_kernel_handle_t k_mass_s2_ = nullptr;
    bool use_dec128_ = false;
    ze_kernel_handle_t k_embed_norm_128_ = nullptr;
    ze_kernel_handle_t k_rms_norm_128_ = nullptr;
    ze_kernel_handle_t k_attn_res_128_ = nullptr;
    ze_kernel_handle_t k_pair_rms_norm_128_ = nullptr;
    ze_kernel_handle_t k_blend_rms_norm_128_ = nullptr;
    ze_kernel_handle_t k_bf16_gemv_f32_128_ = nullptr;
    ze_kernel_handle_t k_ctrl_down_bf16_128_ = nullptr;
    ze_kernel_handle_t k_ctrl_up_f32_128_ = nullptr;
    ze_kernel_handle_t k_nvfp4_w2_expert_128_ = nullptr;
    ze_kernel_handle_t k_moe_reduce_sconv_128_ = nullptr;
    ze_kernel_handle_t k_prologue_all_128_ = nullptr;
    ze_kernel_handle_t k_attn_local_1pass_128_ = nullptr;
    ze_kernel_handle_t k_sconv_attn_res_m1_128_ = nullptr;
    ze_kernel_handle_t k_moe_red_sconv_ar_m1_128_ = nullptr;
    ze_kernel_handle_t k_msg_pair_rms_128_ = nullptr;
    ze_kernel_handle_t k_router_topk_128_ = nullptr;
    ze_kernel_handle_t k_nvfp4_w13_128_ = nullptr;
    ze_kernel_handle_t k_mxfp8_w13_128_ = nullptr;
    ze_kernel_handle_t k_mxfp8_w2_128_ = nullptr;
    ze_kernel_handle_t k_sconv_static_128_ = nullptr;
    ze_kernel_handle_t k_attn_splitkv_128_ = nullptr;
    ze_kernel_handle_t k_attn_combine_128_ = nullptr;
    ze_kernel_handle_t k_argmax_128_ = nullptr;
    ze_kernel_handle_t k_exl3_swiglu_sc_128_ = nullptr;
    ze_kernel_handle_t k_logit_softcap_128_ = nullptr;

    ze_kernel_handle_t k_embed_norm_ = nullptr;
    ze_kernel_handle_t k_rms_norm_ = nullptr;
    ze_kernel_handle_t k_attn_res_ = nullptr;
    ze_kernel_handle_t k_pair_rms_norm_ = nullptr;
    ze_kernel_handle_t k_blend_rms_norm_ = nullptr;
    ze_kernel_handle_t k_bf16_gemv_bf16_ = nullptr;
    ze_kernel_handle_t k_bf16_gemv_f32_ = nullptr;
    ze_kernel_handle_t k_ctrl_down_bf16_ = nullptr;
    ze_kernel_handle_t k_ctrl_up_f32_ = nullptr;
    ze_kernel_handle_t k_nvfp4_w2_expert_ = nullptr;
    ze_kernel_handle_t k_moe_reduce_sconv_ = nullptr;
    ze_kernel_handle_t k_prologue_all_ = nullptr;
    ze_kernel_handle_t k_attn_local_1pass_ = nullptr;
    ze_kernel_handle_t k_attn_dec_split_ = nullptr;   // decode / verify split-KV attention (M <= 16)
    ze_kernel_handle_t k_ar_stats_ = nullptr;   // decode / verify block AttnRes (M <= 16)
    ze_kernel_handle_t k_ar_mix_ = nullptr;
    ze_kernel_handle_t k_ar_norm_ = nullptr;
    ze_kernel_handle_t k_gemv_splitk_ = nullptr;    // decode / verify ctrl down + router
    ze_kernel_handle_t k_blend_part_ = nullptr;
    ze_kernel_handle_t k_argmax_part_ = nullptr;
    ze_kernel_handle_t k_argmax_final_ = nullptr;
    ze_kernel_handle_t k_ctrl_up_lane_ = nullptr;   // decode / verify ctrl up (M <= 16)
    ze_kernel_handle_t k_wo_xmx_k4_ = nullptr;      // decode / verify wo (M <= 16)
    ze_kernel_handle_t k_sconv_attn_res_m1_ = nullptr;
    ze_kernel_handle_t k_moe_red_sconv_ar_m1_ = nullptr;
    ze_kernel_handle_t k_msg_pair_rms_ = nullptr;
    ze_kernel_handle_t k_moe_group_routes_ = nullptr;
    ze_kernel_handle_t k_nvfp4_w13_grp_ = nullptr;
    ze_kernel_handle_t k_nvfp4_w2_grp_ = nullptr;
    ze_kernel_handle_t k_mxfp8_w13_grp_ = nullptr;
    ze_kernel_handle_t k_mxfp8_w2_grp_ = nullptr;
    ze_kernel_handle_t k_bf16_xmx_bf16_ = nullptr;
    ze_kernel_handle_t k_bf16_xmx_bf16_32_ = nullptr;
    ze_kernel_handle_t k_bf16_xmx_f32_ = nullptr;
    ze_kernel_handle_t k_qkv_xmx_fused_ = nullptr;
    ze_kernel_handle_t k_copy_tap_ = nullptr;
    // Prompt-chunk MoE (M > 16): expert-sorted routes + XMX grouped GEMMs
    ze_kernel_handle_t k_moe_sort_xmx_ = nullptr;
    ze_kernel_handle_t k_moe_gather_rows_ = nullptr;
    ze_kernel_handle_t k_nvfp4_w13_xmx_ = nullptr;
    ze_kernel_handle_t k_nvfp4_w2_xmx_ = nullptr;
    ze_kernel_handle_t k_mxfp8_w13_xmx_ = nullptr;
    ze_kernel_handle_t k_mxfp8_w2_xmx_ = nullptr;
    ze_kernel_handle_t k_prefill_attn_xmx_ = nullptr;  // prompt-chunk XMX flash attention (M > 16)
    ze_kernel_handle_t k_xmx_gemm_nt_ = nullptr;       // prompt-chunk router / loop-controller GEMMs (M > 16)
    ze_kernel_handle_t k_sconv_par_ = nullptr;         // prompt-chunk short convs in 16-row blocks (M > 16)
    ze_kernel_handle_t k_ring_commit_ = nullptr;
    ze_kernel_handle_t k_prologue_kv_par_ = nullptr;
    ze_kernel_handle_t k_router_topk_ = nullptr;
    ze_kernel_handle_t k_nvfp4_w13_ = nullptr;
    ze_kernel_handle_t k_mxfp8_w13_ = nullptr;
    ze_kernel_handle_t k_mxfp8_w2_ = nullptr;
    ze_kernel_handle_t k_sconv_static_ = nullptr;
    ze_kernel_handle_t k_attn_splitkv_ = nullptr;
    ze_kernel_handle_t k_attn_combine_ = nullptr;
    ze_kernel_handle_t k_attn_pre_xmx_ = nullptr;
    ze_kernel_handle_t k_moe_build_tiles32_ = nullptr;
    ze_kernel_handle_t k_gather_f16_rows_ = nullptr;
    ze_kernel_handle_t k_argmax_ = nullptr;
    ze_kernel_handle_t k_exl3_swiglu_sc_ = nullptr;
    ze_kernel_handle_t k_logit_softcap_ = nullptr;

    // Native EXL3 (mul1) kernels (reused from qwen4_exl3 & qwen4_exl3_decode128, 0 B spill)
    ze_kernel_handle_t k_exl3_in_f16_ = nullptr;
    ze_kernel_handle_t k_exl3_in_i8_ = nullptr;
    ze_kernel_handle_t k_exl3_moe_in_gu_f16_ = nullptr;
    // Qwen4 grouped EXL3 MoE prefill (prefill chunks M > 16 only; exact-FP16 raw1024 + i8u8 gate/up)
    ze_kernel_handle_t k_exl3_moe_in_gu_pos_f16_ = nullptr;   // sorted FP16 gate/up prep + per-row sums
    ze_kernel_handle_t k_exl3_moe_in_gu_pos_i8_ = nullptr;    // sorted per-row-INT8 gate/up prep
    std::array<ze_kernel_handle_t, kExl3NumMoeBitrates> k_exl3_moe_pre_raw_t128_{};  // 128Mx128N gate/up (any N%128)
    std::array<ze_kernel_handle_t, kExl3NumMoeBitrates> k_exl3_moe_pre_raw_t256_{};  // 128Mx256N down (N%256==0)
    std::array<ze_kernel_handle_t, 6> k_exl3_moe_pre_i8u8_t128_{};                   // 128Mx128N i8xu8 gate/up (bits2<=10)
    ze_kernel_handle_t k_exl3_swiglu_sorted_asum_ = nullptr;  // sorted softcap SwiGLU -> FP16 + per-row sum
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> k_exl3_dense_dec_{};
    Exl3DecSk exl3_sk_;   // Split-K dense decode for narrow-N projections (src/exl3_dense_dec_sk.hpp)
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> k_exl3_lmhead_dec_{};
    std::array<ze_kernel_handle_t, kExl3NumMoeBitrates> k_exl3_moe_dec_{};
    std::array<ze_kernel_handle_t, kExl3NumMoeBitrates> k_exl3_moe_pre32_f16_{};
    std::array<ze_kernel_handle_t, kExl3NumI8Bitrates>  k_exl3_dense_pre_i8_{};
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> k_exl3_dense_pre_f16_{};
    // L2-strip dequant-once dense EXL3 prefill (kernels/exl3_dense_prefill_l2.cl, M >= exl3_dp_min_rows)
    Exl3DpKernels exl3_dp_;
    Exl3DpScratch exl3_dp_scratch_{};
    bool exl3_dp_enabled_ = false;
    bool exl3_dp_int8_ = false;

    // Model weights
    void* w_embed_ = nullptr;
    void* w_embed_norm_ = nullptr;
    void* w_final_norm_ = nullptr;
    void* w_unembed_ = nullptr;
    Ink2Exl3Linear unembed_exl3_;
    std::vector<void*> attn_queries_;    // [23], F32 pre-scaled
    std::vector<void*> mlp_queries_;     // [24], F32 pre-scaled
    void* output_query_ = nullptr;       // [1, 2304] F32 pre-scaled
    std::vector<void*> message_queries_; // [12], F32 [4, 2304] pre-scaled
    std::vector<Inkling2LayerWeights> layers_;
    std::vector<Inkling2Visit> visits_; // slot 0 visits (backwards-compatible)
    std::vector<std::vector<Inkling2Visit>> visits_by_slot_; // [num_slots][48]

    // Scratch buffers
    void* tok_ids_dev_ = nullptr;
    void* pos_dev_ = nullptr;
    void* slot_pos_dev_ = nullptr;       // I32 [32] per-slot positions for decode_slots
    void* slot_ids_dev_ = nullptr;       // I32 [32] per-row slot ids for the batched slot kernels
    void* out_tok_dev_ = nullptr;
    void* dummy_dev_ = nullptr;

    void* ar_part_ = nullptr;            // F32 [3, 16, 6, 9, 2] ink2_ar_stats slice sums
    void* ar_norm_part_ = nullptr;       // F32 [3, 16, 9]
    void* argmax_pv_ = nullptr;          // F32 [max_m, 64] argmax stage 1
    void* argmax_pi_ = nullptr;
    void* ar_mix_ = nullptr;             // F32 [3, 16, 2304]
    void* stack_buf_ = nullptr;          // BF16 [5, max_m, 2304]
    void* prelude_partial_ = nullptr;    // BF16 [max_m, 2304]
    void* bank_buf_ = nullptr;           // BF16 [2, max_m, 2304]
    void* prelude_dests_ = nullptr;      // F32  [1, max_m, 2304]
    void* inputs_bf16_ = nullptr;        // BF16 [3, max_m, 2304]
    void* inputs_fp32_ = nullptr;        // F32  [3, max_m, 2304]
    void* messages_fp32_ = nullptr;      // F32  [4, max_m, 2304]
    void* pair_bf16_ = nullptr;          // BF16 [3, max_m, 4608]
    void* ctrl_hid_ = nullptr;           // BF16 [3, max_m, 64]
    void* ctrl_gf_out_ = nullptr;        // F32  [3, max_m, 4608]

    void* qside_buf_ = nullptr;          // BF16 [max_m, 6552]
    void* k_buf_ = nullptr;              // BF16 [max_m, 1024]
    void* v_buf_ = nullptr;              // BF16 [max_m, 1024]
    void* dk_buf_ = nullptr;             // BF16 [max_m, 32]
    void* dv_buf_ = nullptr;             // BF16 [max_m, 32]
    void* sink_tmp_buf_ = nullptr;       // BF16 [max_m, 24]
    void* q_clip_buf_ = nullptr;         // BF16 [max_m, 3072]
    void* rel_bias_buf_ = nullptr;       // BF16 [max_m, 24, 1024]
    void* o_part_buf_ = nullptr;         // F32  [max_m, 32, 24, 128]
    void* lse_part_buf_ = nullptr;       // F32  [max_m, 32, 24]
    void* attn_gated_buf_ = nullptr;     // BF16 [max_m, 3072]
    void* attn_partial_buf_ = nullptr;   // BF16 [max_m, 2304]
    void* attn_out_buf_ = nullptr;       // BF16 [max_m, 2304]

    void* mlp_in_bf16_ = nullptr;        // BF16 [max_m, 2304]
    void* mlp_in_fp32_ = nullptr;        // F32  [max_m, 2304]
    void* router_logits_ = nullptr;      // F32  [max_m, 128]
    void* router_ids_ = nullptr;         // I32  [max_m, 8]
    void* router_w_ = nullptr;           // F32  [max_m, 8]
    void* moe_unique_exp_ = nullptr;     // I32 [128]
    void* moe_exp_start_ = nullptr;      // I32 [128]
    void* moe_exp_len_ = nullptr;        // I32 [128]
    void* moe_sorted_routes_ = nullptr;  // I32 [max_m * 8]
    void* moe_num_unique_ = nullptr;     // I32 [1]
    void* moe_tiles_ = nullptr;          // I32 [(max_m * 8 + 128) * 3]
    void* moe_ntiles_ = nullptr;         // I32 [1]
    void* moe_act_ = nullptr;            // BF16 [max_m * 8, 1152]
    void* moe_w2_part_ = nullptr;        // BF16 [max_m * 8, 2304]
    void* moe_out_ = nullptr;            // BF16 [max_m, 2304]
    void* logits_buf_ = nullptr;         // F32  [16, unpadded_vocab_size]
    void* d_topk_part_val_ = nullptr;
    void* d_topk_part_idx_ = nullptr;
    void* d_topk_val_ = nullptr;
    void* d_topk_idx_ = nullptr;
    void* d_mass_part_ = nullptr;
    void* d_mass_ = nullptr;
    void* target_taps_buf_ = nullptr;    // BF16 [max_m, 4, 2304]

    // EXL3 scratch buffers
    void* exl3_a_f16_ = nullptr;         // FP16 [max_m, 3072]
    void* exl3_a_i8_ = nullptr;          // I8   [max_m, 3072]
    void* exl3_sx_ = nullptr;            // F32  [24, max_m]
    void* exl3_xhat_ = nullptr;          // F32  [max_m]
    void* exl3_part_out_ = nullptr;      // BF16 [max_m, 6528]
    void* exl3_moe_ag_ = nullptr;        // FP16 [max_m * 8, 2304]
    void* exl3_moe_au_ = nullptr;        // FP16 [max_m * 8, 2304]
    void* exl3_moe_gate_ = nullptr;      // BF16 [max_m * 8, 1152]
    void* exl3_moe_up_ = nullptr;        // BF16 [max_m * 8, 1152]
    void* exl3_moe_ad_ = nullptr;        // FP16 [max_m * 8, 1152]
    void* exl3_moe_ad_asum_ = nullptr;   // F32  [max_m * 8] raw down_proj per-row affine-cancel sums
    void* exl3_moe_ag_i8_ = nullptr;     // I8   [max_m * 8, 2304] i8u8 gate activations (sorted)
    void* exl3_moe_au_i8_ = nullptr;     // I8   [max_m * 8, 2304] i8u8 up activations (sorted)
    void* exl3_moe_gu_scales_ = nullptr; // F32  [4, max_m * 8] sx_g/sx_u/asum_g/asum_u
    void* exl3_logits_pad_ = nullptr;    // F32  [32, unembed_exl3_.N] when padded

    int* h_slot_toks_ = nullptr;         // pinned host [32]
    int* h_slot_pos_ = nullptr;          // pinned host [32]
    int* h_slot_ids_ = nullptr;          // pinned host [32] batched-row slot ids
    int* h_slot_out_ = nullptr;          // pinned host [32]
    void* moe_xmx_sorted_ = nullptr;     // I32  [max_m * 8] original route per sorted row
    void* moe_xmx_tiles_ = nullptr;      // I32x4 [max_m * 8 / 32 + 128] (expert, row0, count, 0)
    void* moe_xmx_ntiles_ = nullptr;     // I32  [1]
    void* moe_xmx_xg_ = nullptr;         // BF16 [max_m * 8, 2304] gathered MoE inputs (sorted order)
    void* moe_xmx_act_ = nullptr;        // BF16 [max_m * 8, 1152] SwiGLU output (sorted order)
    float* h_topk_val_ = nullptr;        // pinned host [32 * 64]
    int*   h_topk_idx_ = nullptr;        // pinned host [32 * 64]
    float* h_mass_ = nullptr;            // pinned host [16 * 2]
    float* h_logits_pinned_ = nullptr;   // pinned host [unpadded_vocab_size] for single-sync full-logits graph replay

    std::unordered_map<int, ze_command_list_handle_t> replay_graphs_;
    std::unordered_map<int, ze_command_list_handle_t> slot_graphs_;
    ze_command_list_handle_t graph_m1_mass_[2]{}; // indexed by capture_taps (0/1)
    float graph_m1_mass_temp_ = 0.0f;
    int   m1_sample_hint_ = 0;           // 0 = argmax, 1 = topk64, 2 = topk64+mass
    float m1_mass_hint_temp_ = 0.0f;
    bool  m1_topk_ready_ = false;
    bool  m1_mass_ready_ = false;
    float m1_mass_ready_temp_ = 0.0f;
    bool  m1_topk_consumed_ = false;
    // Contiguous per-visit KV/ring slabs across all slots: batched slot kernels index
    // slab base + slot_id * stride, and per-slot views point into the same slabs.
    std::vector<void*> slab_k_, slab_v_, slab_kring_, slab_vring_, slab_attnring_, slab_mlpring_;

    Inkling2Engine(L0Runtime& l0,
                   const std::string& kernel_dir,
                   const std::string& model_dir,
                   int max_seq = 32768,
                   int num_slots = 1);

    void reset_state();
    void reset_slot(int slot);
    void forward_batch(const int* tok_ids, const int* positions, int M,
                       int* next_toks_out, bool all_logits = false,
                       float* logits_out = nullptr, bool is_verify = false,
                       bool capture_taps = false, bool compute_topk = false);

    // Multi-slot concurrent inference API (slots 0 .. num_slots-1, bit-exact ndiff=0 vs C=1).
    void prefill_slot(int slot, const int* tok_ids, const int* positions, int M,
                      int* next_toks_out, bool all_logits = false,
                      float* logits_out = nullptr);
    void decode_slots(int num_active, const int* slot_ids, const int* tok_ids,
                      const int* positions, int* next_toks_out,
                      float* logits_out = nullptr);

    void read_topk_logits(int rows, int K, float* out_val, int* out_idx);
    void read_top64_and_mass(float temperature, GpuTop64Mass& out);
    void read_all_logits(float* dst, int rows) {
        l0_.d2h(dst, logits_buf_, (size_t)rows * cfg_.unpadded_vocab_size * sizeof(float));
        l0_.sync();
    }

    // Tier-2 prefix cache support: capture a slot's restoreable state at n_tokens, or restore one
    // into a slot (reset + h2d). The caller owns the snapshot storage; capture syncs once at the end.
    void capture_slot_prefix(int slot, int n_tokens, Ink2SlotPrefix& out);
    void restore_slot_prefix(int slot, const Ink2SlotPrefix& snap);

private:
    void load_config(const std::string& model_dir);
    void load_kernels(const std::string& kernel_dir);
    void load_exl3_kernels(const std::string& kernel_dir);
    void upload_weights(const SafetensorsStore& st, const Exl3Config* ecfg);
    void alloc_state_and_scratch();
    void pre_record_m1_graph();
    ze_command_list_handle_t get_or_record_m1_mass_graph(bool capture_taps, float temperature);
    // XeFITQ v4.1 runtime state, kernels & scratch (non-XeFITQ NVFP4/MXFP8 path untouched)
    std::unique_ptr<XeFitqV4EngineState> xefitq_state_;
    XeFitqV4Kernels xefitq_kernels_{};
    void* xefitq_x_h16_ = nullptr;
    void* xefitq_a_i8_ = nullptr;
    void* xefitq_sx_ = nullptr;
    void* xefitq_strip_ = nullptr;
    size_t xefitq_strip_bytes_ = 0;
    void* xefitq_part_out_ = nullptr;

    void launch_exl3_linear(const Ink2Exl3Linear& lin, void* x, void* out, int M, int out_stride = 0);
    void launch_xefitq_linear(const XeFitqV4Linear& lin, const void* x, void* out, int M,
                              int out_stride = 0, int col_off = 0);
    void launch_exl3_moe(const Inkling2LayerWeights& lw, int M, bool prefill = true);
    void encode_forward(int M, bool compute_all_logits, bool capture_taps, int slot = 0,
                        int out_mode = 0, float mass_temp = 0.0f);
    // Batched C-slot forward: slot assignment is data (slot_ids_dev_), so any slot set —
    // canonical or not — replays the same recorded command list per C.
    void encode_slots_forward(int C);
    void invalidate_m1_sample_cache() noexcept {
        if (m1_topk_ready_ && !m1_topk_consumed_) m1_sample_hint_ = 0;
        m1_topk_ready_ = false;
        m1_mass_ready_ = false;
        m1_topk_consumed_ = false;
    }
};

} // namespace xe2
