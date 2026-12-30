// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "exl3_dense_dec_sk.hpp"
#include "exl3_dense_prefill.hpp"
#include "gemma4_config.hpp"
#include "gemma4_exl3.hpp"
#include "gemma4_ple_residency.hpp"
#include "gemma4_prefix_cache.hpp"
#include "nvme_host_blob_store.hpp"
#include "l0_runtime.hpp"
#include "safetensors.hpp"
#include "sampler.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace xe2 {

// ---- Gemma-4 routed-expert cache policy (pure host index helpers, no device calls) ----
//
// The routed experts are mirrored in pinned host RAM once at load; VRAM holds K slots per layer. Every load is a
// host -> device copy from that mirror, and an eviction only drops a slot mapping: the host copy is authoritative,
// so no D2H overwrite is ever issued (and none may be added).
//
// Victim selection is LFU with periodic decay (ties by oldest stamp), not plain LRU: decoded tokens keep reusing a
// hot expert every step, and plain LRU wipes that set on the first prefill wave. Frequencies are counts of routed
// uses (decode steps and prefill chunks); every kGemma4MoeLfuDecayOps uses every entry is halved so a once-hot
// expert eventually fades and cannot pin a slot forever.
inline constexpr uint32_t kGemma4MoeLfuCap = 65000u;
inline constexpr uint32_t kGemma4MoeLfuDecayOps = 2048u;

inline void gemma4_moe_lfu_add(std::vector<uint16_t>& freq, uint32_t& ops, int expert, uint32_t weight = 1u,
                               uint32_t decay_ops = kGemma4MoeLfuDecayOps) {
    if (expert < 0 || expert >= (int)freq.size()) return;
    uint16_t& f = freq[(size_t)expert];
    const uint64_t sum = (uint64_t)f + weight;
    f = (uint16_t)std::min<uint64_t>(sum, kGemma4MoeLfuCap);
    ops += weight;
    if (decay_ops != 0 && ops >= decay_ops) {
        for (uint16_t& x : freq) x >>= 1;
        ops = 0;
    }
}

// Colder slot: lower expert frequency first, then older stamp, then lower slot index (deterministic).
inline bool gemma4_moe_lfu_colder(int slot_a, int slot_b, const std::vector<uint64_t>& stamp,
                                  const std::vector<int32_t>& expert_of, const std::vector<uint16_t>& freq) {
    const auto f = [&](int s) -> uint16_t {
        const int e = expert_of[(size_t)s];
        return (e >= 0 && e < (int)freq.size()) ? freq[(size_t)e] : (uint16_t)0;
    };
    const uint16_t fa = f(slot_a), fb = f(slot_b);
    if (fa != fb) return fa < fb;
    if (stamp[(size_t)slot_a] != stamp[(size_t)slot_b]) return stamp[(size_t)slot_a] < stamp[(size_t)slot_b];
    return slot_a < slot_b;
}

// Victim slot for a load: slots touched at/after protect_tick belong to the current step and are never evicted.
// Returns -1 when every slot is protected (the caller fails closed).
inline int gemma4_moe_lfu_victim(const std::vector<uint64_t>& stamp, const std::vector<int32_t>& expert_of,
                                 const std::vector<uint16_t>& freq, int slots, uint64_t protect_tick) {
    int best = -1;
    for (int s = 0; s < slots; ++s) {
        if (stamp[(size_t)s] >= protect_tick) continue;
        if (best < 0 || gemma4_moe_lfu_colder(s, best, stamp, expert_of, freq)) best = s;
    }
    return best;
}

inline int gemma4_moe_cache_slots(int requested, int experts, int num_slots, uint64_t free_bytes, uint64_t bytes_per_expert) {
    const int k = requested ? requested : (int)std::min<uint64_t>(experts, free_bytes / bytes_per_expert);
    if (num_slots > 1 && k < experts)
        throw std::runtime_error("Fail-closed: Gemma-4 partial MoE cache requires --max-concurrent 1; multi-slot decode needs all experts resident");
    return k;
}

// Split-K partial scratch only needs the split count of the deepest bucket reachable up to max_seq (sliding layers
// never exceed 16 splits); allocating 128 for a 32K context wastes ~25 MiB on 12-16 GB cards.
inline int gemma4_decode_alloc_splits(int max_seq) {
    if (max_seq <= 0) return 16;
    return std::max(16, gemma4_decode_split_shape(max_seq - 1).ns_full);
}

enum class KvDtype { BF16 = 0, BF16_SHARED = 1, INT8_SHARED = 2 };

struct PackedLinear {
    void* q_pack = nullptr;   // [K/8, N] int32
    void* u_pack = nullptr;   // [K/64, N] int16
    void* d_row = nullptr;    // [N] fp32
    void* bias_corr = nullptr;// [N] fp32 or nullptr
    int K = 0;
    int N = 0;
    int had_block = 128;      // 128 or 64
    bool is_exl3 = false;
    std::vector<Q4Exl3Part> exl3_parts; // native EXL3 (mul1) parts (1..3)
};

struct PackedMoE {
    void* q_pack = nullptr;   // [E, K/8, N] int32 (XeBit4) or [E, (K/128)*(2*bits2), N] uint32 (EXL3)
    void* u_pack = nullptr;   // [E, K/64, N] int16
    void* d_row = nullptr;    // [E, N] fp32
    void* bias_corr = nullptr;// [E, N] fp32 or nullptr
    void* suh = nullptr;      // [E, K] fp16 (EXL3)
    void* svh = nullptr;      // [E, N] fp16 (EXL3)
    int E = 0;
    int K = 0;
    int N = 0;
    int had_block = 128;
    bool is_exl3 = false;
    int exl3_bits2 = 0;
};

struct Gemma4LayerWeights {
    bool is_sliding = true;
    int head_dim = 256;
    int num_kv_heads = 8;
    int rope_angles = 128;
    float rope_theta = 10000.0f;
    bool k_eq_v = false;

    void* input_layernorm = nullptr;          // [H] bf16
    void* post_attention_layernorm = nullptr; // [H] bf16
    void* pre_ffn_norm = nullptr;             // [H] bf16
    void* post_ffn_norm = nullptr;            // [H] bf16
    void* post_ffn_norm_1 = nullptr;          // [H] bf16
    void* pre_ffn_norm_2 = nullptr;           // [H] bf16
    void* post_ffn_norm_2 = nullptr;          // [H] bf16
    void* layer_scalar = nullptr;             // [1] bf16

    void* q_norm = nullptr;                   // [D] bf16
    void* k_norm = nullptr;                   // [D] bf16

    PackedLinear qkv_proj;                    // fused Q+K+V (sliding) or Q+K (full k_eq_v)
    PackedLinear o_proj;
    void* ple_gate = nullptr;                 // [P, H] bf16
    void* ple_projection = nullptr;           // [H, P] bf16
    void* ple_norm = nullptr;                 // [H] bf16
    PackedLinear mlp_gate_up;                 // fused gate+up
    PackedLinear mlp_down;

    void* router_scale = nullptr;             // [H] bf16
    void* router_proj = nullptr;              // [E, H] bf16
    void* router_per_expert_scale = nullptr;  // [E] bf16

    PackedMoE exp_gate_up;                    // [E, H/8, 2*I_moe] (XeBit4) or gate_proj (EXL3)
    PackedMoE exp_exl3_up;                    // up_proj (EXL3 MoE)
    PackedMoE exp_down;                       // [E, I_moe/8, H]
    int moe_cache_idx = -1;                  // index into Gemma4Engine::moe_caches_ when cached, else -1

    // KV Cache (BF16):
    //   sliding: [ring_cap, Hkv, 256] (~8.5 MiB/layer -> 212 MiB for all 25 sliding layers!)
    //   full:    [max_seq,  Hkv, 512]
    void* k_cache = nullptr;  // BF16 K, BF16 shared-u, or INT8 shared-u (slot 0)
    void* v_cache = nullptr;  // BF16 V (nullptr in shared-u modes) (slot 0)
    void* u_scales = nullptr; // fp32 [max_seq, Hkv] in INT8_SHARED mode (slot 0)
    std::vector<void*> slot_k;        // per-slot K pointers ([num_slots_])
    std::vector<void*> slot_v;        // per-slot V pointers ([num_slots_], nullptr in shared-u modes)
    std::vector<void*> slot_u_scales; // per-slot scale pointers ([num_slots_], nullptr unless INT8_SHARED)
    int kv_cap = 0;
    int ring_cap = 0; // >0 for sliding ring buffer, 0 for linear full cache
};

template<class Engine>
inline void gemma4_prepare_ple(Engine& e, int M) {
    const int H = e.cfg_.hidden_size;
    const int width = e.cfg_.num_layers * e.cfg_.per_layer_input;
    e.launch_ple_project(e.d_hidden_, e.ple_model_projection_, e.d_ple_projected_, M, H, width,
                         1.0f / std::sqrt((float)H));
    if (e.ple_dtype_ == Gemma4PleDtype::Int8) {
        e.l0_.launch(e.k_ple_inputs_i8_, (uint32_t)e.cfg_.num_layers, (uint32_t)M, 1, 256, 1, 1,
                     e.d_ple_projected_, e.ple_projection_norm_, e.ple_embeddings_[0], e.ple_embeddings_[1],
                     e.ple_scales_[0], e.ple_scales_[1], e.d_tok_ids_,
                     e.d_ple_inputs_, e.cfg_.num_layers, e.cfg_.vocab_size / 2, e.cfg_.rms_norm_eps);
    } else {
        e.l0_.launch(e.k_ple_inputs_, (uint32_t)e.cfg_.num_layers, (uint32_t)M, 1, 256, 1, 1,
                     e.d_ple_projected_, e.ple_projection_norm_, e.ple_embeddings_[0], e.ple_embeddings_[1],
                     e.d_tok_ids_, e.d_ple_inputs_, e.cfg_.num_layers, e.cfg_.vocab_size / 2,
                     e.cfg_.rms_norm_eps);
    }
}

class Gemma4Engine {
public:
    L0Runtime& l0_;
    Gemma4Config cfg_;
    int max_seq_ = 32768;
    KvDtype kv_dtype_ = KvDtype::BF16;
    int max_batch_ = 128; // M=1..8 decode/verify + M=9..max_batch_ XMX prefill
    int requested_prefill_chunk_ = 0; // prefill rows per forward (0 = default)
    int max_decode_batch_ = 8;
    int max_decode_slots_ = 16;
    int max_logits_rows_ = 16;
    int num_slots_ = 1;
    int decode_rows_ = 8; // allocated decode-output rows: max(max_decode_batch_, min(num_slots_, max_decode_slots_))

    // Loaded zebin modules & cached kernels
    std::string kernel_dir_;
    ze_module_handle_t mod_ops_ = nullptr;
    ze_module_handle_t mod_ops_128_ = nullptr;
    ze_module_handle_t mod_dec_ = nullptr;
    ze_module_handle_t mod_dpas_ = nullptr;
    ze_module_handle_t mod_exl3_ = nullptr;
    ze_module_handle_t mod_exl3_128_ = nullptr;
    ze_module_handle_t mod_q4m128_ = nullptr;

    bool is_exl3_ = false;
    bool exl3_loaded_ = false;
    bool has_drafter_ = false;
    Exl3PrefillDtype exl3_prefill_dtype_ = Exl3PrefillDtype::Auto;
    bool exl3_dp_enabled_ = false;
    bool exl3_dp_int8_ = false;
    Exl3DpKernels exl3_dp_{};
    Exl3DpScratch exl3_dp_scratch_{};
    int mlp_inter_stride_ = 0;
    int moe_inter_stride_ = 0;

    ze_kernel_handle_t k_exl3_in_f16_ = nullptr;
    ze_kernel_handle_t k_exl3_in_i8_ = nullptr;
    ze_kernel_handle_t k_exl3_moe_in_f16_ = nullptr;
    ze_kernel_handle_t k_exl3_moe_in_gu_f16_ = nullptr;
    ze_kernel_handle_t k_exl3_moe_in_i8_ = nullptr;
    ze_kernel_handle_t k_exl3_dense_dec_[kExl3NumAllBitrates] = {};
    Exl3DecSk exl3_sk_;   // Split-K dense decode for narrow-N projections (src/exl3_dense_dec_sk.hpp)
    ze_kernel_handle_t k_exl3_lmhead_dec_[kExl3NumAllBitrates] = {};
    ze_kernel_handle_t k_exl3_dense_pre_i8_[kExl3NumI8Bitrates] = {};
    ze_kernel_handle_t k_exl3_dense_pre_f16_[kExl3NumAllBitrates] = {};
    ze_kernel_handle_t k_exl3_moe_dec_[kExl3NumMoeBitrates] = {};
    ze_kernel_handle_t k_exl3_moe_pre_i8_[kExl3NumI8Bitrates] = {};
    ze_kernel_handle_t k_exl3_moe_pre_f16_[kExl3NumMoeBitrates] = {};
    ze_kernel_handle_t k_exl3_moe_pre32_f16_[kExl3NumMoeBitrates] = {};

    ze_kernel_handle_t k_embed_ = nullptr;
    ze_kernel_handle_t k_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_rmsnorm_add_ = nullptr;
    ze_kernel_handle_t k_qkv_rope_ = nullptr;
    ze_kernel_handle_t k_attn_d256_ = nullptr;
    ze_kernel_handle_t k_attn_d512_ = nullptr;
    ze_kernel_handle_t k_attn_pre_d256_ = nullptr;
    ze_kernel_handle_t k_attn_pre_d512_ = nullptr;
    ze_kernel_handle_t k_attn_s2_ = nullptr;
    ze_kernel_handle_t k_qkv_rope_su_bf16_ = nullptr;
    ze_kernel_handle_t k_qkv_rope_su_int8_ = nullptr;
    ze_kernel_handle_t k_attn_su_bf16_ = nullptr;
    ze_kernel_handle_t k_attn_su_int8_ = nullptr;
    ze_kernel_handle_t k_attn_pre_su_bf16_ = nullptr;
    ze_kernel_handle_t k_attn_pre_su_int8_ = nullptr;
    ze_kernel_handle_t k_attn_pre_xmx_su_bf16_ = nullptr;
    ze_kernel_handle_t k_attn_pre_xmx_su_int8_ = nullptr;
    ze_kernel_handle_t k_gelu_mul_ = nullptr;
    ze_kernel_handle_t k_gelu_mul_split_ = nullptr;
    ze_kernel_handle_t k_moe_group_m8_ = nullptr;
    ze_kernel_handle_t k_pre_ffn_triple_ = nullptr;
    ze_kernel_handle_t k_router_gemv_ = nullptr;
    // 26B-A4B prefill (M > max_decode_batch_): 8-row router and table RoPE, bit-identical to the M = 1 kernels.
    ze_kernel_handle_t k_router_rows8_ = nullptr;
    ze_kernel_handle_t k_qkv_rope_tab_ = nullptr;
    void* d_rope_tab_[2] = {};   // (cos, sin) [max_seq, rope_angles] for sliding [0] and full [1] layers
    ze_kernel_handle_t k_router_topk_ = nullptr;
    ze_kernel_handle_t k_moe_reduce_ = nullptr;
    ze_kernel_handle_t k_post_ffn_ = nullptr;
    ze_kernel_handle_t k_dense_post_ffn_ = nullptr;
    ze_kernel_handle_t k_ple_project_xmx_ = nullptr;  // PLE projections on XMX for prefill (M > 8)
    void launch_ple_project(void* in, void* w, void* out, int M, int K, int N, float scale);
    ze_kernel_handle_t k_attn_pre_xmx_d512_ = nullptr;
    ze_kernel_handle_t k_attn_dec_xmx_d512_ = nullptr;     // full-attention XMX decode / verify (split-K)
    ze_kernel_handle_t k_attn_s2_e4b_ = nullptr;           // E4B split-KV stage 2
    ze_kernel_handle_t k_rmsnorm_actq16_ = nullptr;        // E4B decode fusions (W4A8 linear path)
    ze_kernel_handle_t k_add_rmsnorm_actq16_ = nullptr;
    bool dec_fuse_ = true;                                 // XE_G4_DEC_FUSE=0 turns the fusions off
    bool attn_dec_xmx_ = true;
    bool dec_w4a8_ = false;          // W4A16 digit-split DPAS for M <= 8 (default ON on dense 12B and E4B)
    bool dec_w4a8_forced_ = false;   // XE_G4_DEC_W4A8 overrides it
    bool use_sk8_wgn1_ = true;       // XE_NO_SK8_WGN1=1 forces sk4 fallback for A/B
    int dec_split_len_ = 512;                              // keys per split-K block of the XMX decode kernel
    ze_kernel_handle_t k_attn_pre_swa_xmx_d256_ = nullptr; // sliding-window XMX prefill (BF16 ring K/V) // full-attention XMX prefill (separate BF16 K/V)
    bool attn_pre_xmx_ = true;
    bool ts_decode_ = false;
    ze_kernel_handle_t k_ple_project_ = nullptr;
    ze_kernel_handle_t k_ple_inputs_ = nullptr;
    ze_kernel_handle_t k_ple_inputs_i8_ = nullptr;       // gemma4_ple_inputs_int8, XE_G4_PLE_DTYPE=int8 only
    ze_kernel_handle_t k_ple_gate_ = nullptr;
    ze_kernel_handle_t k_lm_head_ = nullptr;
    ze_kernel_handle_t k_lm_head_xmx_ = nullptr;
    ze_kernel_handle_t k_argmax_s1_ = nullptr;
    ze_kernel_handle_t k_argmax_s2_ = nullptr;
    ze_kernel_handle_t k_topk_s1_ = nullptr;
    ze_kernel_handle_t k_topk_s2_ = nullptr;
    ze_kernel_handle_t k_mass_s1_ = nullptr;
    ze_kernel_handle_t k_mass_s2_ = nullptr;
    ze_kernel_handle_t k_dpas_m8_sk4_128_ = nullptr;
    ze_kernel_handle_t k_dpas_m8_sk8_128_ = nullptr;
    ze_kernel_handle_t k_dpas_m16_sk4_128_ = nullptr;
    ze_kernel_handle_t k_dpas_m16_sk8_128_ = nullptr;
    ze_kernel_handle_t k_fwht64_actq16_ = nullptr;

    ze_kernel_handle_t k_dec128_[9] = {};
    ze_kernel_handle_t k_dec64_[9] = {};
    ze_kernel_handle_t k_moe128_ = nullptr;
    ze_kernel_handle_t k_moe64_ = nullptr;

    // v0.5.0 XMX prefill (W4A8 dense + bucketed W4A16 Digit-DPAS MoE)
    ze_kernel_handle_t k_fwht128_actq_ = nullptr;
    ze_kernel_handle_t k_fwht64_actq_ = nullptr;
    ze_kernel_handle_t k_dpas_m16_sk4_ = nullptr;
    ze_kernel_handle_t k_dpas_m32_sk4_ = nullptr;
    ze_kernel_handle_t k_dpas_m64_ = nullptr;
    ze_kernel_handle_t k_dpas_m128_wg8_ = nullptr;
    ze_kernel_handle_t k_dpas_m128_ = nullptr;

    ze_kernel_handle_t k_moe_bzero_ = nullptr;
    ze_kernel_handle_t k_moe_bcount_ = nullptr;
    ze_kernel_handle_t k_moe_bscan_ = nullptr;
    ze_kernel_handle_t k_moe_bscatter_ = nullptr;
    ze_kernel_handle_t k_fwht128_actq16_ = nullptr;
    ze_kernel_handle_t k_moe_i8_scatter_ = nullptr;
    ze_kernel_handle_t k_moe_actq16_had64_ = nullptr;
    ze_kernel_handle_t k_moe_dpas_bf16_ = nullptr;

    // Global weights
    void* ple_embeddings_[2] = {}; // token table split at vocab_size / 2 (BF16, or INT8 with XE_G4_PLE_DTYPE=int8)
    void* ple_scales_[2] = {};     // FP32 group-128 scales of the INT8 table, same split
    Gemma4PleDtype ple_dtype_ = Gemma4PleDtype::Bf16;
    void upload_ple_table(const uint16_t* table_host); // both halves, in ple_dtype_
    // The pre-upload estimates price the token table as BF16; swap in the configured residency before checking.
    size_t ple_residency_adjust(size_t est_weights) const {
        if (!cfg_.per_layer_input || ple_dtype_ != Gemma4PleDtype::Int8) return est_weights;
        const int64_t v = cfg_.vocab_size, l = cfg_.num_layers, p = cfg_.per_layer_input;
        return est_weights - (size_t)gemma4_ple_table_bytes(Gemma4PleDtype::Bf16, v, l, p)
                           + (size_t)gemma4_ple_table_bytes(Gemma4PleDtype::Int8, v, l, p);
    }
    void* ple_model_projection_ = nullptr;
    void* ple_projection_norm_ = nullptr;
    void* embed_tokens_ = nullptr; // [V, H] bf16 (GPU tied lm_head / DFlash, or nullptr when host-resident EXL3)
    PackedLinear lm_head_exl3_;    // native EXL3 lm_head when present in checkpoint (bits2 in {8,10,12,16})
    std::vector<uint16_t> h_embed_tokens_; // host-resident [V, H] BF16 when embed_tokens_ == nullptr
    void* final_norm_ = nullptr;   // [H] bf16
    std::unordered_map<int, void*> signs_by_k_; // K -> int8[K] on device
    std::vector<Gemma4LayerWeights> layers_;

    // Reusable scratch buffers (zero runtime allocations!)
    void* d_ple_projected_ = nullptr;  // bf16[max_batch, layers, P]
    void* d_ple_inputs_ = nullptr;     // bf16[max_batch, layers, P]
    void* d_ple_gate_ = nullptr;       // bf16[max_batch, P]
    void* d_tok_ids_ = nullptr;      // int[max_batch]
    void* d_positions_ = nullptr;    // int[max_batch]
    void* d_hidden_ = nullptr;       // bf16[max_batch, H]
    void* d_norm_ = nullptr;         // bf16[max_batch, H]
    void* d_qkv_ = nullptr;          // bf16[max_batch, 9216]
    void* d_q_ = nullptr;            // bf16[max_batch, 16 * 512]
    void* d_attn_out_ = nullptr;     // bf16[max_batch, 16 * 512]
    void* d_mid_o_ = nullptr;        // fp32[max_batch, 16, max_splits, 512]
    void* d_mid_ml_ = nullptr;       // fp32[max_batch, 16, max_splits, 2]
    void* d_o_out_ = nullptr;        // bf16[max_batch, H]
    void* d_mlp_gu_ = nullptr;       // bf16[max_batch, 2 * 2112]
    void* d_mlp_act_ = nullptr;      // bf16[max_batch, 2112]
    void* d_mlp_out_ = nullptr;      // bf16[max_batch, H]
    void* d_moe_in_ = nullptr;       // bf16[max_batch, H]
    void* d_router_in_ = nullptr;    // bf16[max_batch, H]
    void* d_router_logits_ = nullptr;// fp32[max_batch, 128]
    void* d_topk_ids_ = nullptr;     // int[max_batch * 8]
    void* d_topk_w_ = nullptr;       // fp32[max_batch * 8]
    void* d_exp_gu_ = nullptr;       // bf16[max_batch * 8, 2 * 704]
    void* d_exp_act_ = nullptr;      // bf16[max_batch * 8, 704]
    void* d_exp_down_ = nullptr;     // bf16[max_batch * 8, H]
    void* d_moe_out_ = nullptr;      // bf16[max_batch, H]
    void* d_wg_max_val_ = nullptr;   // fp32[max_batch, num_lm_wg]
    void* d_wg_max_idx_ = nullptr;   // int[max_batch, num_lm_wg]
    void* d_out_tok_ = nullptr;      // int[max_batch]
    void* d_logits_ = nullptr;       // fp32[max_decode_batch, V]
    void* d_topk_part_val_ = nullptr;
    void* d_topk_part_idx_ = nullptr;
    void* d_topk_val_ = nullptr;
    void* d_topk_idx_ = nullptr;
    void* d_mass_part_ = nullptr;
    void* d_mass_ = nullptr;

    // Pre-allocated XMX prefill & bucketed-MoE scratch (zero per-chunk allocs!)
    void* d_xi8_ = nullptr;          // int8[max_batch, 8192]
    void* d_sx_ = nullptr;           // fp32[max_batch]
    void* d_ci32_dummy_ = nullptr;   // int32[16]
    void* d_full_inv_freq_ = nullptr;// fp32[64] precomputed double-precision RoPE inv_freq
    void* d_moe_counts_ = nullptr;   // int[E + 1]
    void* d_moe_perm_ = nullptr;     // int[max_batch * top_k]
    void* d_moe_tiles_ = nullptr;    // int[max_tiles, 3]
    void* d_moe_ntiles_ = nullptr;   // int[1]
    void* d_moe_xi8_in_ = nullptr;   // int8[2 * max_batch, H]
    void* d_moe_sx_in_ = nullptr;    // fp32[max_batch]
    void* d_moe_xi8_ = nullptr;      // int8[2 * max_batch * top_k, H]
    void* d_moe_sx_ = nullptr;       // fp32[max_batch * top_k]

    // Native EXL3 static scratch buffers (allocated only when is_exl3_)
    void* d_exl3_strip_ = nullptr;     // exl3_dp_scratch_bytes() L2-resident dequantized weight strip
    void* d_exl3_a_f16_ = nullptr;     // fp16[max_batch, max_k]
    void* d_exl3_sx_ = nullptr;        // fp32[(max_k/128) * max_batch]
    void* d_exl3_xhat_ = nullptr;      // fp32[max_batch]
    void* d_exl3_part_out_ = nullptr;  // bf16[max_batch, max_part_n]
    void* d_exl3_zero_id_ = nullptr;   // int32[16] all zeros for fused single-expert EXL3 decode
    void* d_exl3_grp_table_ = nullptr; // int32[17 * 4] constant group descriptors for M=1..16 fused EXL3 decode
    void* d_exl3_moe_a_f16_ = nullptr; // fp16[2 * P_max, max(H, moe_inter_stride_)]
    void* d_exl3_moe_sx_ = nullptr;    // fp32[(max_k_moe/128) * P_max]
    void* d_exl3_moe_xhat_ = nullptr;  // fp32[P_max]
    void* d_exl3_moe_g_ = nullptr;     // bf16[P_max, moe_inter_stride_]
    void* d_exl3_moe_u_ = nullptr;     // bf16[P_max, moe_inter_stride_]
    void* d_exl3_moe_grp_ = nullptr;   // int32[3 * exl3_moe_grp_stride_] grouped verify table (qwen4_moe_group_m8)
    int exl3_moe_grp_stride_ = 0;

    // Pinned host staging for zero-overhead step I/O
    int* h_tok_ids_ = nullptr;
    int* h_positions_ = nullptr;
    int* h_out_tok_ = nullptr;
    int host_ring_idx_ = 0;
    uint16_t* h_graph_embed_ = nullptr;   // pinned [max_decode_batch, H] BF16 for host-embed graph replay
    uint16_t* h_prefill_embed_ = nullptr; // pinned [8 * max_batch, H] BF16 ring for host-embed prefill
    int embed_ring_idx_ = 0;
    // Pre-recorded M=1 decode Graph Replay command lists for 6 split-KV buckets:
    // bucket 0: 0..127 (ns_sliding=1, ns_full=1); bucket 1: 128..2047 (16/8);
    // bucket 2: 2048..8191 (16/16); bucket 3: 8192..32767 (16/32);
    // bucket 4: 32768..65535 (16/64); bucket 5: >= 65536 (16/128).
    ze_command_list_handle_t graph_m1_[6] = {};
    ze_command_list_handle_t graph_m1_topk_[6] = {};
    ze_command_list_handle_t graph_m1_mass_[6] = {};
    float graph_m1_mass_temp_ = 0.0f;
    int   m1_sample_hint_ = 0;       // 0 = argmax, 1 = topk64, 2 = topk64+mass
    float m1_mass_hint_temp_ = 0.0f;
    bool  m1_topk_ready_ = false;
    bool  m1_mass_ready_ = false;
    float m1_mass_ready_temp_ = 0.0f;
    bool  m1_topk_consumed_ = false;
    ze_command_list_handle_t graph_verify_[9][6] = {};
    ze_command_list_handle_t graph_verify_inv_[9][6] = {}; // m_invariant verify graphs
    // Verify graphs that also run topk_s1/s2 (K = 64) on every row and copy the sorted rows to h_topk_val_/idx_:
    // read_topk_logits(rows > 1) after such a replay is a memcpy, not an immediate launch + host sync.
    ze_command_list_handle_t graph_verify_topk_[9][6] = {};
    ze_command_list_handle_t graph_verify_topk_inv_[9][6] = {};
    core::VerifyTopkCache verify_topk_cache_{};
    core::VerifyTopkHint verify_topk_hint_{};
    std::map<std::vector<int>, ze_command_list_handle_t> slot_graphs_; // slot-exact multi-slot decode graphs (key = bucket, n, slot ids)
    int* h_graph_tok_ = nullptr;
    int* h_graph_pos_ = nullptr;
    int* h_graph_out_ = nullptr;
    float* h_topk_val_ = nullptr;
    int*   h_topk_idx_ = nullptr;
    float* h_mass_ = nullptr;
    bool use_graph_replay_ = true;
    bool imm_dirty_ = true;

    int max_splits_ = 128;
    int num_lm_wg_ = 0;
    int num_lm_wg_xmx_ = 0;

    // GPU LRU routed-expert cache state (moe_slots_ == 0: every expert resident and graph replay stays on).
    struct MoeCacheTensor { uint8_t* host = nullptr; void* dev = nullptr; size_t per_expert = 0; };
    struct MoeLayerCache {
        std::vector<MoeCacheTensor> tensors; // gate_up q/u/d, then down q/u/d
        std::vector<int32_t> slot_of;        // [num_experts] -> slot, -1 = not resident
        std::vector<int32_t> expert_of;      // [K] -> expert, -1 = empty
        std::vector<uint64_t> stamp;         // [K] tick of last use
        std::vector<uint64_t> mark;          // [num_experts] tick that last counted this expert in a step
        std::vector<uint16_t> freq;          // [num_experts] decayed LFU routed-use frequency
        uint32_t freq_ops = 0;               // routed uses since the last frequency halving
    };
    struct MoeWave { int rows0 = 0, rows1 = 0, tiles0 = 0, tiles1 = 0; std::vector<std::pair<int,int>> loads; };
    struct MoeCacheStats {
        uint64_t hits = 0, misses = 0;
        uint64_t dec_steps = 0, dec_tokens = 0;
        uint64_t pre_hits = 0, pre_misses = 0, pre_waves = 0, pre_chunks = 0;
        uint64_t bytes_h2d = 0;
        double stage_ms = 0.0;
        double route_ms = 0.0;
    };
    MoeCacheOptions moe_opt_;
    std::vector<MoeLayerCache> moe_caches_;
    std::unique_ptr<SafetensorsStore> moe_owned_store_;
    std::string moe_pfx_;
    int moe_slots_ = 0;
    uint64_t moe_tick_ = 0;
    bool moe_loads_pending_ = false;
    uint64_t moe_pinned_bytes_ = 0;
    uint64_t moe_slot_vram_bytes_ = 0;
    void* d_slot_ids_ = nullptr;   // [64] I32: cache slot per routed decode pair
    int* h_topk_ids_ = nullptr;    // pinned [P_max] router ids
    int* h_slot_ids_ = nullptr;    // pinned [64] decode cache slots
    int* h_moe_perm_ = nullptr;    // pinned [P_max] prefill sorted row -> pair
    int* h_moe_tiles_ = nullptr;   // pinned [max_tiles * 3] prefill (slot, start, len)
    int* h_moe_nt_ = nullptr;      // pinned [64] tiles per wave
    std::vector<MoeWave> moe_waves_;
    // Reused host staging for moe_cache_route_range (no per-layer heap allocations in decode).
    std::vector<uint8_t> moe_route_seen_;
    std::vector<int> moe_route_uniq_;
    std::vector<std::pair<int,int>> moe_route_loads_;
    MoeCacheStats moe_stats_;

    // DFlash target taps (enable_dflash_taps): every forward copies the hidden state AFTER target layer L
    // (HF hidden_states[L + 1]) of each tapped layer into d_tap_buf_ [n_taps, max_batch_, H] BF16, rows 0..M-1.
    std::vector<int> tap_slot_; // [num_layers] -> tap slot or -1
    int n_taps_ = 0;
    void* d_tap_buf_ = nullptr;
    // Allocates the tap buffer and re-records the step graphs so they carry the tap copies.
    void enable_dflash_taps(const std::vector<int>& layer_ids);

    // Tier-2 host prefix cache (format gemma4_t2_v2, src/gemma4_prefix_cache.hpp). Default ON when
    // XE_GEMMA4_PREFIX_CACHE is unset and --no-prefix-cache is not set (supports both plain serve and
    // --dflash / --mtp-k drafters; DFlash attaches its own K/V planes via attach_t2_drafter_owners).
    // Set XE_GEMMA4_PREFIX_CACHE=0 (or --no-prefix-cache) to disable. Host budget XE_GEMMA4_PREFIX_CACHE_MB
    // (default min(4096 MiB, 25% of MemAvailable)). nullptr when off, and then nothing below runs.
    std::unique_ptr<Gemma4PrefixCache> t2_cache_;
    std::shared_ptr<NvmeHostBlobStore> t2_nvme_;
    std::string t2_model_dir_;
    size_t t2_budget_bytes_ = 0;
    uint64_t t2_model_fp_ = 0;
    bool t2_enabled_ = false;
    void attach_t2_drafter_owners(const std::vector<Gemma4T2OwnerLayout>& owners,
                                  const std::vector<std::array<void*, kGemma4T2Planes>>& planes,
                                  uint64_t drafter_fp);
    // Restores the longest cached prefix of `prompt` into the KV cache when it is longer than `min_len`
    // (the prefix Tier-1 already holds). Returns {0, 0} when nothing was restored.
    Gemma4T2Hit t2_restore(const std::vector<int>& prompt, int min_len);
    // Snapshots the KV of positions [0, tokens.size()) right after `tokens` were prefilled.
    void t2_capture(const std::vector<int>& tokens, bool dflash_ready = false);
    Gemma4PrefixCache* t2_cache() { return t2_cache_.get(); }
    void attach_t2_nvme(std::shared_ptr<NvmeHostBlobStore> store) { t2_nvme_ = std::move(store); }

    struct XeFitqState;
    std::unique_ptr<XeFitqState> xefitq_;

    Gemma4Engine(L0Runtime& l0, const std::string& kernel_dir, const std::string& model_dir,
                 int max_seq = 32768, KvDtype kv_dtype = KvDtype::BF16,
                 const MoeCacheOptions& moe_cache = MoeCacheOptions{}, int prefill_chunk = 0,
                 bool allow_t2_default = true, bool has_drafter = false, int num_slots = 1);
    ~Gemma4Engine();
    bool is_xefitq() const noexcept { return xefitq_ != nullptr; }
    std::string moe_cache_summary() const;

    // Multi-slot continuous batching contract (DenseBatchScheduler; non-ring so prefill_slot computes lm_head).
    void prefill_slot(int slot, const int* tok_ids, const int* positions, int M,
                      int* out_next_tokens, bool compute_lm_head = true,
                      float* dump_last_logits = nullptr);
    void decode_slots(int num_active, const int* slot_ids, const int* tok_ids,
                      const int* positions, int* out_next_tokens,
                      float* dump_all_logits = nullptr);

    // Run M tokens (1 <= M <= 8) at given positions through all 30 layers + tied lm_head.
    // Returns argmax next-token IDs for all M positions in out_next_tokens[0..M-1].
    // If compute_lm_head == false (e.g. intermediate prefill chunks), skips lm_head completely!
    // m_invariant (2 <= M <= 8 decode-sized batches only): every row runs the M=1 decode kernels (per-row W4A16 GEMV,
    // GEMV lm-head + argmax), so a verify row gives the bits serial M=1 decode gives at the same position, as long as
    // all rows share decode_bucket() (the split-KV bucket of the step).
    void forward_batch(const int* tok_ids, const int* positions, int M,
                       int* out_next_tokens, bool compute_lm_head = true,
                       float* dump_last_logits = nullptr, bool force_prefill_w4a8 = false,
                       bool m_invariant = false, bool compute_topk = false);
    // Split-KV bucket of a decode step whose last row sits at position p (graph_m1_ / graph_verify_ index).
    static int decode_bucket(int p) { return gemma4_decode_bucket(p); }
    // Full-attention decode / verify (M <= 8) of one layer into `out`: the split-K XMX kernel for E4B
    // (separate BF16 K/V, D = 512), else the scalar split kernel. ns_full is the bucket's split count.
    // W4A8 linear whose INT8 digit rows and scales are already in d_xi8_ / d_sx_.
    void launch_dpas_preq(const PackedLinear& lin, void* out, int M);
    void launch_full_attn_decode(const Gemma4LayerWeights& lw, void* q, void* positions, void* out, int M, int Hq, int ns_full);
    void read_topk_logits(int rows, int K, float* out_val, int* out_idx);
    void read_top64_and_mass(float temperature, GpuTop64Mass& out);
    void read_all_logits(float* dst, int rows) {
        l0_.d2h(dst, d_logits_, (size_t)rows * cfg_.vocab_size * sizeof(float));
        l0_.sync();
        if (lm_head_exl3_.is_exl3 && cfg_.final_logit_softcapping > 0.0f) {
            gemma4_apply_logit_softcap(dst, (size_t)rows * (size_t)cfg_.vocab_size, cfg_.final_logit_softcapping);
        }
    }
    // Scores rows [row0, row0 + rows) of the latest non-verify prefill forward.
    void read_prefill_logits_rows(int row0, int rows, float* dst);
    bool exl3_deferred_softcap() const noexcept {
        return lm_head_exl3_.is_exl3 && cfg_.final_logit_softcapping > 0.0f;
    }
    void clear_verify_topk_hint() noexcept {
        verify_topk_hint_.clear();
        verify_topk_cache_.invalidate();
    }

private:
    int eval_prefill_rows_ = 0; // rows in d_hidden_ from the latest successful non-verify forward
    void load_kernels(const std::string& kernel_dir);
    void load_exl3_kernels();
    void load_config_and_weights(const std::string& model_dir);
    void alloc_scratch_and_kv();
    void init_t2_cache(const std::string& model_dir, bool allow_t2_default, bool has_drafter);
    std::vector<std::array<void*, kGemma4T2Planes>> t2_planes_; // device K / V / scale buffer per t2 owner
    void fill_host_embed_rows(const int* tok_ids, int M, uint16_t* dst_bf16) const;
    void launch_dense_linear(const PackedLinear& lin, void* x, void* out, int M, bool force_w4a8 = false, bool m_inv = false);
    void launch_exl3_linear(const PackedLinear& lin, void* x, void* out, int M, bool m_inv);
    void launch_exl3_lm_head(void* h_norm, void* logits_out, int M);
    void launch_exl3_moe(const Gemma4LayerWeights& lw, int M, bool force_prefill);
    void init_moe_cache();
    bool moe_cache_route(const Gemma4LayerWeights& lw, int M);
    bool moe_cache_route_range(const Gemma4LayerWeights& lw, int pair0, int pairs, bool count_stats, bool via_bcs);
    void moe_cache_wait_loads();
    void moe_cache_issue_loads(MoeLayerCache& lc, const std::vector<std::pair<int,int>>& loads, bool via_bcs);
    void moe_cache_decode_microbatched(const Gemma4LayerWeights& lw, int M);
    void moe_cache_prefill(const Gemma4LayerWeights& lw, int M);
    int moe_cache_victim(MoeLayerCache& lc) const;
    void record_m1_graphs();
    ze_command_list_handle_t get_or_record_m1_topk_graph(int bucket);
    ze_command_list_handle_t get_or_record_m1_mass_graph(int bucket, float temperature);
    ze_command_list_handle_t get_or_record_verify_graph(int M, int bucket, bool m_inv);
    ze_command_list_handle_t get_or_record_slots_graph(int n, const int* slot_ids, int bucket);
    void launch_layer_attn(const Gemma4LayerWeights& lw, int l, void* qkv_p, void* q_p, void* pos_p,
                           void* out_p, void* k_c, void* v_c, void* u_sc, int M,
                           int ns_sliding, int ns_full, bool m_inv);
    void enqueue_step_body(int M, int ns_sliding, int ns_full, bool compute_lm_head, void* logits_ptr, bool force_w4a8 = false,
                           bool m_inv = false, int out_mode = 0, float mass_temp = 0.0f, int slot = 0);
    void enqueue_slots_body(int n, const int* slot_ids, int ns_sliding, int ns_full, bool full_logits);
    ze_command_list_handle_t get_or_record_verify_topk_graph(int M, int bucket, bool m_inv);
    void invalidate_m1_sample_cache() noexcept {
        if (m1_topk_ready_ && !m1_topk_consumed_) m1_sample_hint_ = 0;
        m1_topk_ready_ = false;
        m1_mass_ready_ = false;
        m1_topk_consumed_ = false;
        verify_topk_hint_.on_invalidate();
        verify_topk_cache_.invalidate();
    }
};

} // namespace xe2
