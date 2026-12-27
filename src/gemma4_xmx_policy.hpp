// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "gemma4_config.hpp"

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace xe2 {

inline bool gemma4_parse_bool_switch(const char* name, const char* value, bool dflt) {
    if (!value) return dflt;
    const std::string v(value);
    if (v != "0" && v != "1") {
        throw std::runtime_error(std::string(name) + " must be 0 or 1 (got '" + v + "')");
    }
    return v == "1";
}

inline bool gemma4_env_switch(const char* name, bool dflt) {
    return gemma4_parse_bool_switch(name, std::getenv(name), dflt);
}

inline bool gemma4_is_e4b(const Gemma4Config& cfg) {
    return cfg.per_layer_input > 0;
}

inline bool gemma4_is_dense(const Gemma4Config& cfg) {
    return !cfg.enable_moe;
}

// Gemma-4 26B-A4B MoE: XMX attention prefill and large prefill chunks, like E4B. Its full-attention layers
// are K=V (attention_k_eq_v); in BF16 KV mode they still hold separate post-norm K and V caches, which is the
// layout the XMX kernels read. The shared-u KV modes (v_cache == nullptr) keep the scalar kernels.
inline bool gemma4_xmx_attn_family(const Gemma4Config& cfg) {
    return gemma4_is_e4b(cfg) || cfg.enable_moe;
}

// Default W4A16 16-bit digit-split XMX DPAS decode/verify path: enabled by default on dense Gemma-4
// (12B and E4B) so M = 1 serial decode and M = 2..8 speculative verify run the exact same
// integer-accumulated XMX DPAS path (bit-identical ndiff = 0, flat V(8)/V(1) scaling). The choice must not
// depend on whether a drafter is loaded: the float M = 1 path differs from it by more than a greedy
// near-tie, so a target-only launch and a drafter launch would give different text. XE_G4_DEC_W4A8=0
// selects the float path for both; MoE keeps SIMT decode.
inline bool gemma4_default_decode_w4a16_dpas(const Gemma4Config& cfg, bool decode_xmx) {
    return decode_xmx && gemma4_is_dense(cfg);
}

// Narrow-N / tall-K split-K=8 WG_N=1 DPAS schedule (bit-identical to sk4 under exact int32 accumulation):
// doubles workgroup count and K-parallelism for N <= 6144 when K has at least 8 64-element blocks (K >= 512).
inline bool gemma4_use_sk8_wgn1(int N, int K) {
    return N > 0 && N <= 6144 && (K >> 6) >= 8;
}

// Estimated per-row VRAM cost (bytes) for Gemma-4 prefill activation scratch + sliding-window ring slack.
// Used by the default prefill-chunk VRAM headroom guard so 10-12 GB cards stay safe while 24-32 GB cards
// run large XMX prefill chunks (1024..2048).
inline uint64_t gemma4_prefill_bytes_per_row(const Gemma4Config& cfg, bool is_exl3 = false) {
    const uint64_t H = (uint64_t)cfg.hidden_size;
    const uint64_t I = (uint64_t)(is_exl3 ? ((cfg.intermediate_size + 127) & ~127) : cfg.intermediate_size);
    const uint64_t qkv_sl = (uint64_t)(cfg.num_heads + 2 * cfg.num_kv_heads_sliding) * (uint64_t)cfg.head_dim_sliding;
    const uint64_t qkv_fl = (uint64_t)(cfg.num_heads + (cfg.attention_k_eq_v ? 1 : 2) * cfg.num_kv_heads_full) *
                            (uint64_t)cfg.head_dim_full;
    const uint64_t max_qkv = qkv_sl > qkv_fl ? qkv_sl : qkv_fl;
    const uint64_t max_d = (uint64_t)(cfg.head_dim_sliding > cfg.head_dim_full ? cfg.head_dim_sliding : cfg.head_dim_full);
    const uint64_t max_k_act = (I > 8192ULL ? (I > H ? I : H) : (H > 8192ULL ? H : 8192ULL));
    // hidden, norm, o_out, mlp_out (4*H*2) + qkv (max_qkv*2) + q, attn_out (2*Hq*max_d*2)
    // + mlp_gu, mlp_act (3*I*2) + d_xi8 (max_k_act).
    uint64_t bpr = 8ULL * H + 2ULL * max_qkv + 4ULL * (uint64_t)cfg.num_heads * max_d + 6ULL * I + max_k_act;
    if (cfg.per_layer_input > 0) bpr += 4ULL * (uint64_t)cfg.num_layers * (uint64_t)cfg.per_layer_input;
    if (cfg.enable_moe) {
        const uint64_t Im = (uint64_t)(is_exl3 ? ((cfg.moe_intermediate_size + 127) & ~127) : cfg.moe_intermediate_size);
        const uint64_t P = (uint64_t)cfg.top_k;
        bpr += 6ULL * H + P * (6ULL * Im + 2ULL * H + 2ULL * (H > Im ? H : Im));
    }
    // Sliding-window KV ring grows by max_batch rows per unique sliding KV owner.
    for (int l = 0; l < cfg.num_layers; ++l) {
        if (cfg.kv_source[l] == l && cfg.is_sliding[l]) {
            bpr += 4ULL * (uint64_t)cfg.num_kv_heads_sliding * (uint64_t)cfg.head_dim_sliding;
        }
    }
    return bpr;
}

// Clamps an auto-selected default chunk down along 1024 -> 512 -> 256 -> 128 (or 1536 -> 768 -> 384 -> 192 -> 128
// for EXL3 dense) when free VRAM headroom is tight.
inline int gemma4_clamp_prefill_chunk_for_vram(const Gemma4Config& cfg, int chunk, uint64_t free_bytes,
                                               bool is_exl3 = false, int min_chunk = 128) {
    if (chunk <= min_chunk) return chunk;
    const uint64_t bpr = gemma4_prefill_bytes_per_row(cfg, is_exl3);
    if (bpr == 0) return chunk;
    // Never spend more than 35% of post-weight/post-KV free VRAM on extra prefill chunk rows.
    const uint64_t budget = free_bytes / 3ULL;
    while (chunk > min_chunk && (uint64_t)chunk * bpr > budget) {
        chunk /= 2;
    }
    return chunk < min_chunk ? min_chunk : chunk;
}

// Gemma-4 EXL3 dense prefill chunk selector: explicit overrides in [1, 2048] keep the >= 128 floor;
// auto mode starts at 1536 (so FP16 L2-strip prefill fires on roomy cards) and clamps down for tight
// 10-16 GiB / UMA VRAM headroom before KV/scratch allocation.
inline int gemma4_exl3_dense_prefill_chunk(const Gemma4Config& cfg, int requested, uint64_t free_bytes) {
    constexpr int kExl3DenseDefaultChunk = 1536;
    if (requested == 0) {
        return gemma4_clamp_prefill_chunk_for_vram(cfg, kExl3DenseDefaultChunk, free_bytes, /*is_exl3=*/true, 128);
    }
    if (requested >= 1 && requested <= 2048) {
        return requested < 128 ? 128 : requested;
    }
    throw std::runtime_error("Fail-closed: Gemma-4 EXL3 --prefill-chunk must be in [1, 2048]");
}

inline int gemma4_prefill_max_batch(const Gemma4Config& cfg, int requested, int base_max_batch = 128) {
    if (gemma4_xmx_attn_family(cfg) || gemma4_is_dense(cfg)) {
        constexpr int kDefaultChunk = 1024;
        const int chunk = requested > 0 ? requested : kDefaultChunk;
        if (chunk < 16 || chunk > 4096 || chunk % 16 != 0) {
            throw std::runtime_error("Gemma-4 --prefill-chunk must be a multiple of 16 in [16, 4096]");
        }
        return chunk;
    }
    return base_max_batch;
}

inline bool gemma4_use_xmx_prefill_full(const Gemma4Config& /*cfg*/, bool enabled, int M, int max_decode_batch,
                                        int head_dim, bool is_sliding, int ring_cap, bool k_eq_v, bool has_v_cache) {
    (void)k_eq_v;
    return enabled && M > max_decode_batch && head_dim == 512 && !is_sliding && ring_cap == 0 && has_v_cache;
}

inline bool gemma4_use_xmx_prefill_swa(const Gemma4Config& /*cfg*/, bool enabled, int M, int max_decode_batch,
                                       int head_dim, bool is_sliding, int ring_cap, bool k_eq_v, bool has_v_cache) {
    return enabled && M > max_decode_batch && head_dim == 256 && is_sliding &&
           ring_cap > 0 && !k_eq_v && has_v_cache;
}

inline bool gemma4_use_xmx_decode_full(const Gemma4Config& /*cfg*/, bool enabled, int M, int max_decode_batch,
                                       int head_dim, bool is_sliding, int ring_cap, bool k_eq_v, bool has_v_cache) {
    (void)k_eq_v;
    return enabled && M >= 1 && M <= max_decode_batch && head_dim == 512 && !is_sliding &&
           ring_cap == 0 && has_v_cache;
}

inline bool gemma4_use_xmx_lm_head(const Gemma4Config& cfg, bool decode_xmx, bool default_logits) {
    return decode_xmx && (gemma4_is_dense(cfg) || cfg.enable_moe) && default_logits;
}

inline bool gemma4_use_xmx_ple(const Gemma4Config& cfg, bool prefill_xmx, bool decode_xmx,
                               int M, int max_decode_batch, int K, int N) {
    if (!gemma4_is_e4b(cfg) || K % 32 != 0 || N % 32 != 0) return false;
    return (M > max_decode_batch && prefill_xmx) || (M <= max_decode_batch && decode_xmx);
}

inline bool gemma4_use_decode_fusions(const Gemma4Config& cfg, bool dec_fuse, bool dec_w4a8,
                                      int M, int max_decode_batch, bool force_w4a8) {
    return gemma4_is_dense(cfg) && dec_fuse && dec_w4a8 && M <= max_decode_batch && !force_w4a8 &&
           cfg.hidden_size <= 4096 && (cfg.hidden_size % 128) == 0;
}

inline bool gemma4_prune_shared_prefill(const Gemma4Config& cfg, bool prefill_xmx, int M, int max_decode_batch,
                                        int n_taps, bool m_inv) {
    return gemma4_is_e4b(cfg) && prefill_xmx && cfg.num_kv_shared_layers > 0 && M > max_decode_batch &&
           n_taps == 0 && !m_inv;
}

inline bool gemma4_use_e4b_stage2(const Gemma4Config& cfg, bool decode_xmx) {
    return gemma4_is_dense(cfg) && decode_xmx;
}

} // namespace xe2
