// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Native zero-conversion EXL3 (mul1) contract, LatentMoE expert layout, VRAM/RAM fit planner,
// and fail-closed checkpoint detector for Hy4.1-flash (model_type == "hy_v4_flash").
//
// Pure header-only C++20 with zero Level-Zero dependency so CPU unit tests validate every
// layout, bitrate gate, codebook gate, and fit calculation without a GPU.

#include "hy41_config.hpp"
#include "qwen4_exl3.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

inline constexpr size_t kHy41Exl3PartAlign = 256;
inline constexpr size_t kHy41Exl3SlotAlign = 4096;

// Usable VRAM budgets per B70 card (32 GiB physical minus ~1.7 GiB driver/page-table overhead).
inline constexpr uint64_t kHy41Exl3B70UsableVramBytes = 32534377267ULL;      // 30.3 GiB
inline constexpr uint64_t kHy41Exl3TwoB70UsableVramBytes = 65068754534ULL;   // 60.6 GiB

inline constexpr std::array<double, kExl3NumMoeBitrates> kHy41Exl3SupportedBpws = {
    2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0,
};

inline constexpr std::array<int, kExl3NumMoeBitrates> kHy41Exl3SupportedBits2 = {
    4, 5, 6, 7, 8, 10, 12,
};

[[noreturn]] inline void hy41_exl3_fail(const std::string& msg) {
    throw std::runtime_error("hy_v4_flash EXL3: " + msg + " (fail-closed)");
}

inline constexpr size_t hy41_exl3_align_up(size_t v, size_t align) noexcept {
    return (v + align - 1u) & ~(align - 1u);
}

inline void hy41_exl3_check_codebook(const std::string& codebook, const std::string& ctx) {
    if (codebook != "mul1") {
        hy41_exl3_fail(ctx + ": unsupported EXL3 codebook '" + codebook +
                       "' (only 'mul1' 0x83DCD12D is supported)");
    }
}

inline void hy41_exl3_check_mul1_marker(const void* data, size_t nbytes, const std::string& name) {
    if (data == nullptr || nbytes != sizeof(uint32_t)) {
        hy41_exl3_fail("'" + name + ".mul1' must be a 4-byte I32 scalar");
    }
    uint32_t val = 0;
    std::memcpy(&val, data, sizeof(val));
    if (val != kExl3Mul1Const) {
        hy41_exl3_fail("'" + name + ".mul1' marker " + std::to_string(val) +
                       " != 0x83DCD12D (only 'mul1' codebook is supported)");
    }
}

inline int hy41_exl3_bpw_to_bits2(double bpw) {
    if (!std::isfinite(bpw) || bpw <= 0.0) {
        hy41_exl3_fail("unsupported expert bitrate bpw=" + std::to_string(bpw) +
                       " (supported: 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0)");
    }
    const double scaled = bpw * 2.0;
    const int bits2 = static_cast<int>(std::llround(scaled));
    if (std::fabs(scaled - static_cast<double>(bits2)) > 1e-6 || !exl3_moe_valid_bits2(bits2)) {
        hy41_exl3_fail("unsupported expert bitrate bpw=" + std::to_string(bpw) +
                       " (supported: 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0)");
    }
    return bits2;
}

inline void hy41_exl3_check_bits2(int bits2, const std::string& ctx) {
    if (!exl3_moe_valid_bits2(bits2)) {
        hy41_exl3_fail(ctx + ": unsupported expert bitrate bits2=" + std::to_string(bits2) +
                       " (supported bits2: 4, 5, 6, 7, 8, 10, 12)");
    }
}

inline void hy41_exl3_validate_dims(int K, int N, const std::string& ctx) {
    if (K <= 0 || (K % 128) != 0 || N <= 0 || (N % 128) != 0) {
        hy41_exl3_fail(ctx + ": EXL3 mul1 requires K and N multiples of 128 (got K=" +
                       std::to_string(K) + ", N=" + std::to_string(N) + ")");
    }
}

// Per-projection EXL3 byte sizes and 256-byte-aligned slot offsets.
// Note: raw HF trellis [K/16, N/16, 8*bits2] uint16 has exact same byte size as
// repacked Xe2 super-tiles [(K/128)*(2*bits2), N] uint32: K * N * bits2 / 16 bytes.
struct Hy41Exl3ProjBytes {
    int K = 0;
    int N = 0;
    int bits2 = 0;
    size_t trellis_bytes = 0;
    size_t suh_bytes = 0;
    size_t svh_bytes = 0;
    size_t trellis_off = 0;
    size_t suh_off = 0;
    size_t svh_off = 0;

    size_t total_raw_bytes() const noexcept { return trellis_bytes + suh_bytes + svh_bytes; }
};

// Exact byte sizes and 256-byte-aligned offsets for one Hy4.1 LatentMoE routed expert.
// Supports both:
//   - unfused: gate_proj [I, L], up_proj [I, L], down_proj [L, I] (9 parts)
//   - fused:   gate_up_proj [2*I, L], down_proj [L, I] (6 parts)
// Standard Hy4.1-flash dimensions: L = routed_expert_hidden_size = 1536, I = moe_intermediate_size = 1536.
struct Hy41Exl3ExpertLayout {
    bool fused_gate_up = false;
    int latent_dim = 1536;
    int moe_inter_dim = 1536;
    double bpw = 0.0;
    int bits2 = 0;

    Hy41Exl3ProjBytes gate;     // [L -> I] when !fused_gate_up
    Hy41Exl3ProjBytes up;       // [L -> I] when !fused_gate_up
    Hy41Exl3ProjBytes gate_up;  // [L -> 2*I] when fused_gate_up
    Hy41Exl3ProjBytes down;     // [I -> L]

    size_t raw_bytes = 0;       // Sum of trellis + suh + svh bytes without alignment padding
    size_t aligned_bytes = 0;   // End offset after 256-byte aligning every part
    size_t slot_bytes_4k = 0;   // 4096-byte aligned slab slot size for O_DIRECT / L0

    static Hy41Exl3ExpertLayout from_bits2(int gate_bits2, int up_bits2, int down_bits2,
                                           bool fused_gate_up = false,
                                           int latent_dim = 1536,
                                           int moe_inter_dim = 1536) {
        hy41_exl3_validate_dims(latent_dim, moe_inter_dim, "Hy41Exl3ExpertLayout");
        hy41_exl3_check_bits2(gate_bits2, "gate");
        hy41_exl3_check_bits2(up_bits2, "up");
        hy41_exl3_check_bits2(down_bits2, "down");
        if (fused_gate_up && gate_bits2 != up_bits2) {
            hy41_exl3_fail("fused gate_up requires uniform gate/up bits2");
        }

        Hy41Exl3ExpertLayout layout;
        layout.fused_gate_up = fused_gate_up;
        layout.latent_dim = latent_dim;
        layout.moe_inter_dim = moe_inter_dim;
        layout.bits2 = (gate_bits2 == up_bits2 && gate_bits2 == down_bits2) ? gate_bits2 : 0;
        layout.bpw = (layout.bits2 > 0) ? (static_cast<double>(layout.bits2) * 0.5)
                                        : (static_cast<double>(gate_bits2 + up_bits2 + down_bits2) / 6.0);

        size_t cur = 0;
        auto place_proj = [&](int K, int N, int b2) -> Hy41Exl3ProjBytes {
            Hy41Exl3ProjBytes p;
            p.K = K;
            p.N = N;
            p.bits2 = b2;
            p.trellis_bytes = exl3_supertile_words(K, N, b2) * sizeof(uint32_t);
            p.suh_bytes = static_cast<size_t>(K) * sizeof(uint16_t);
            p.svh_bytes = static_cast<size_t>(N) * sizeof(uint16_t);

            p.trellis_off = cur;
            cur = hy41_exl3_align_up(cur + p.trellis_bytes, kHy41Exl3PartAlign);
            p.suh_off = cur;
            cur = hy41_exl3_align_up(cur + p.suh_bytes, kHy41Exl3PartAlign);
            p.svh_off = cur;
            cur = hy41_exl3_align_up(cur + p.svh_bytes, kHy41Exl3PartAlign);
            return p;
        };

        if (fused_gate_up) {
            layout.gate_up = place_proj(latent_dim, 2 * moe_inter_dim, gate_bits2);
            layout.down = place_proj(moe_inter_dim, latent_dim, down_bits2);
            layout.raw_bytes = layout.gate_up.total_raw_bytes() + layout.down.total_raw_bytes();
        } else {
            layout.gate = place_proj(latent_dim, moe_inter_dim, gate_bits2);
            layout.up = place_proj(latent_dim, moe_inter_dim, up_bits2);
            layout.down = place_proj(moe_inter_dim, latent_dim, down_bits2);
            layout.raw_bytes = layout.gate.total_raw_bytes() + layout.up.total_raw_bytes() +
                               layout.down.total_raw_bytes();
        }
        layout.aligned_bytes = cur;
        layout.slot_bytes_4k = hy41_exl3_align_up(cur, kHy41Exl3SlotAlign);
        return layout;
    }

    static Hy41Exl3ExpertLayout from_bpw(double bpw, bool fused_gate_up = false,
                                         int latent_dim = 1536, int moe_inter_dim = 1536) {
        const int b2 = hy41_exl3_bpw_to_bits2(bpw);
        return from_bits2(b2, b2, b2, fused_gate_up, latent_dim, moe_inter_dim);
    }

    static Hy41Exl3ExpertLayout from_config(const Hy41Config& cfg, double bpw, bool fused_gate_up = false) {
        return from_bpw(bpw, fused_gate_up, cfg.routed_expert_hidden_size, cfg.moe_intermediate_size);
    }

    // Returns part offsets in canonical slab order: [trellis, suh, svh] per projection.
    std::vector<size_t> part_offsets() const {
        if (fused_gate_up) {
            return {gate_up.trellis_off, gate_up.suh_off, gate_up.svh_off,
                    down.trellis_off, down.suh_off, down.svh_off};
        }
        return {gate.trellis_off, gate.suh_off, gate.svh_off,
                up.trellis_off, up.suh_off, up.svh_off,
                down.trellis_off, down.suh_off, down.svh_off};
    }

    // Returns part byte sizes in canonical slab order: [trellis, suh, svh] per projection.
    std::vector<size_t> part_sizes() const {
        if (fused_gate_up) {
            return {gate_up.trellis_bytes, gate_up.suh_bytes, gate_up.svh_bytes,
                    down.trellis_bytes, down.suh_bytes, down.svh_bytes};
        }
        return {gate.trellis_bytes, gate.suh_bytes, gate.svh_bytes,
                up.trellis_bytes, up.suh_bytes, up.svh_bytes,
                down.trellis_bytes, down.suh_bytes, down.svh_bytes};
    }
};

enum class Hy41DenseSpineMode : uint8_t {
    Exl3 = 0,     // EXL3 dense linears (4.0 bpw default, lm_head 6.0 bpw) + BF16 embed_tokens/kv_b + INT8 kv_a
    Int8Fp8 = 1,  // Current Hy41Engine INT8/FP8 dense spine + BF16 embed_tokens/kv_b
};

struct Hy41Exl3FitOptions {
    int max_seq = 32768;
    int prefill_chunk = 256;
    bool fused_gate_up = false;
    Hy41DenseSpineMode dense_mode = Hy41DenseSpineMode::Exl3;
    int dense_bits2 = 8;      // 4.0 bpw for EXL3 dense linears
    int lm_head_bits2 = 12;   // 6.0 bpw for EXL3 lm_head
    bool int8_kv = false;
    bool align_slots_4k = false;
    uint64_t b70_usable_vram_bytes = kHy41Exl3B70UsableVramBytes;
};

struct Hy41Exl3RigFit {
    int tp_size = 1;
    uint64_t vram_budget_per_gpu_bytes = 0;
    uint64_t total_vram_budget_bytes = 0;

    uint64_t non_expert_bytes_per_gpu = 0;
    uint64_t kv_cache_bytes_per_gpu = 0;
    uint64_t scratch_bytes_per_gpu = 0;
    uint64_t fixed_overhead_per_gpu = 0;
    uint64_t expert_vram_avail_per_gpu = 0;

    size_t expert_slot_bytes = 0;
    int total_experts = 0;
    int experts_owned_per_gpu = 0;
    uint64_t total_expert_bytes = 0;
    uint64_t expert_bytes_owned_per_gpu = 0;

    int vram_resident_experts_per_gpu = 0;
    int vram_resident_experts_total = 0;
    int host_offloaded_experts_total = 0;
    uint64_t host_ram_needed_bytes = 0;

    bool fits_100pct_vram = false;
    bool zero_pcie_streaming = false;
    double vram_resident_pct = 0.0;

    double vram_used_per_gpu_gib() const noexcept {
        const uint64_t res_bytes =
            static_cast<uint64_t>(vram_resident_experts_per_gpu) * static_cast<uint64_t>(expert_slot_bytes);
        return static_cast<double>(fixed_overhead_per_gpu + res_bytes) / static_cast<double>(1ULL << 30);
    }
    double total_vram_used_gib() const noexcept { return vram_used_per_gpu_gib() * static_cast<double>(tp_size); }
    double total_expert_gib() const noexcept {
        return static_cast<double>(total_expert_bytes) / static_cast<double>(1ULL << 30);
    }
    double host_ram_needed_gib() const noexcept {
        return static_cast<double>(host_ram_needed_bytes) / static_cast<double>(1ULL << 30);
    }
};

namespace detail {

inline uint64_t hy41_i8_bytes(int N, int K) noexcept {
    return static_cast<uint64_t>(N) * static_cast<uint64_t>(K) +
           static_cast<uint64_t>(N) * static_cast<uint64_t>((K + 127) / 128) * 4ULL;
}

inline void hy41_count_layer_kinds(const Hy41Config& cfg, int& n_dsa, int& n_swa, int& n_moe) noexcept {
    if (static_cast<int>(cfg.is_swa_layer.size()) == cfg.num_hidden_layers) {
        n_dsa = cfg.num_dsa_layers();
        n_swa = cfg.num_swa_layers();
    } else if (cfg.num_hidden_layers == 42) {
        n_dsa = 12;
        n_swa = 30;
    } else {
        n_dsa = std::max(1, cfg.num_hidden_layers / 4);
        n_swa = std::max(0, cfg.num_hidden_layers - n_dsa);
    }
    if (static_cast<int>(cfg.is_moe_layer.size()) == cfg.num_hidden_layers) {
        n_moe = cfg.num_moe_layers();
    } else {
        n_moe = std::max(0, cfg.num_hidden_layers - 1);
    }
}

inline uint64_t hy41_estimate_non_expert_per_gpu(const Hy41Config& cfg, int tp_size,
                                                 const Hy41Exl3FitOptions& opt) noexcept {
    int n_dsa = 0, n_swa = 0, n_moe = 0;
    hy41_count_layer_kinds(cfg, n_dsa, n_swa, n_moe);
    const int n_dense = cfg.num_hidden_layers - n_moe;
    const int n_eng = cfg.engram_layer_indices.empty() ? (cfg.num_hidden_layers == 42 ? 4 : 0)
                                                       : static_cast<int>(cfg.engram_layer_indices.size());

    const int H = cfg.hidden_size;
    const int V = cfg.vocab_size;
    const int I0 = cfg.intermediate_size;
    const int L_moe = cfg.routed_expert_hidden_size;
    const int I_moe = cfg.moe_intermediate_size;
    const int E = cfg.n_routed_experts;
    const int hc = cfg.hc_mult;
    const int q_lora = cfg.q_lora_rank;
    const int kv_lora = cfg.kv_lora_rank;
    const int qk_d = cfg.qk_head_dim();
    const int v_d = cfg.v_head_dim;
    const int kvb_per_head = cfg.qk_nope_head_dim + v_d;
    const int dsa_heads_loc = cfg.num_attention_heads / tp_size;
    const int swa_heads_loc = cfg.swa_num_attention_heads / tp_size;
    const int eng_dim = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_embed_per_ngram;

    // Replicated per GPU
    uint64_t rep = 0;
    rep += static_cast<uint64_t>(V) * H * 2ULL;  // embed_tokens BF16
    rep += static_cast<uint64_t>(cfg.num_hidden_layers) * 2ULL *
           (2ULL * hc * hc * H * 4ULL + 2ULL * hc * 4ULL + 8ULL);
    rep += static_cast<uint64_t>(hc) * hc * H * 4ULL + static_cast<uint64_t>(hc) * 4ULL + 4ULL;  // hc_head
    rep += static_cast<uint64_t>(cfg.num_hidden_layers) * 6ULL * H * 2ULL + static_cast<uint64_t>(H) * 2ULL;
    rep += static_cast<uint64_t>(n_dsa) * (static_cast<uint64_t>(cfg.index_n_heads * cfg.index_head_dim) * q_lora * 2ULL +
                                           static_cast<uint64_t>(cfg.index_n_heads) * H * 2ULL +
                                           static_cast<uint64_t>(cfg.index_head_dim) * H * 2ULL +
                                           static_cast<uint64_t>(cfg.index_head_dim) * 2ULL +
                                           (2ULL * cfg.index_head_dim * cfg.index_head_dim + cfg.index_head_dim +
                                            static_cast<uint64_t>(cfg.index_kpool) * cfg.index_head_dim) * 4ULL);
    rep += static_cast<uint64_t>(n_eng) * (static_cast<uint64_t>(eng_dim) * 2ULL +
                                           static_cast<uint64_t>(H) * eng_dim * 2ULL +
                                           static_cast<uint64_t>(hc) * H * eng_dim * 2ULL +
                                           3ULL * hc * H * 2ULL + H * 2ULL);
    rep += static_cast<uint64_t>(n_moe) * (static_cast<uint64_t>(E) * H * 2ULL + static_cast<uint64_t>(E) * 4ULL);

    // Sharded across TP ranks
    uint64_t sh = 0;
    sh += (static_cast<uint64_t>(n_dsa) * dsa_heads_loc + static_cast<uint64_t>(n_swa) * swa_heads_loc) *
          static_cast<uint64_t>(kvb_per_head) * kv_lora * 2ULL;  // kv_b_proj BF16

    if (opt.dense_mode == Hy41DenseSpineMode::Exl3) {
        const int b2 = opt.dense_bits2;
        const int lmb2 = opt.lm_head_bits2;
        rep += static_cast<uint64_t>(cfg.num_hidden_layers) * exl3_weight_bytes(H, q_lora, b2);
        rep += static_cast<uint64_t>(cfg.num_hidden_layers) * hy41_i8_bytes(cfg.kv_latent_dim(), H);
        rep += static_cast<uint64_t>(n_moe) * (exl3_weight_bytes(H, L_moe, b2) + exl3_weight_bytes(L_moe, H, b2));

        sh += exl3_weight_bytes(H, V / tp_size, lmb2);
        sh += static_cast<uint64_t>(n_dsa) * exl3_weight_bytes(q_lora, dsa_heads_loc * qk_d, b2) +
              static_cast<uint64_t>(n_swa) * exl3_weight_bytes(q_lora, swa_heads_loc * qk_d, b2);
        sh += static_cast<uint64_t>(n_dsa) * exl3_weight_bytes(H, dsa_heads_loc * v_d, b2) +
              static_cast<uint64_t>(n_swa) * exl3_weight_bytes(H, swa_heads_loc * v_d, b2);
        sh += static_cast<uint64_t>(n_dsa) * exl3_weight_bytes(dsa_heads_loc * v_d, H, b2) +
              static_cast<uint64_t>(n_swa) * exl3_weight_bytes(swa_heads_loc * v_d, H, b2);
        sh += static_cast<uint64_t>(n_dense) * (2ULL * exl3_weight_bytes(H, I0 / tp_size, b2) +
                                                exl3_weight_bytes(I0 / tp_size, H, b2));
        sh += static_cast<uint64_t>(n_moe) * (2ULL * exl3_weight_bytes(H, I_moe / tp_size, b2) +
                                              exl3_weight_bytes(I_moe / tp_size, H, b2));
    } else {
        rep += static_cast<uint64_t>(cfg.num_hidden_layers) * static_cast<uint64_t>(q_lora) * H * 2ULL;
        rep += static_cast<uint64_t>(cfg.num_hidden_layers) * static_cast<uint64_t>(cfg.kv_latent_dim()) * H * 2ULL;
        rep += static_cast<uint64_t>(n_moe) * (hy41_i8_bytes(L_moe, H) + hy41_i8_bytes(H, L_moe));

        sh += hy41_i8_bytes(V / tp_size, H);
        sh += (static_cast<uint64_t>(n_dsa) * dsa_heads_loc + static_cast<uint64_t>(n_swa) * swa_heads_loc) *
              static_cast<uint64_t>(qk_d) * q_lora;
        sh += 2ULL * (static_cast<uint64_t>(n_dsa) * dsa_heads_loc + static_cast<uint64_t>(n_swa) * swa_heads_loc) *
              static_cast<uint64_t>(v_d) * H;
        sh += static_cast<uint64_t>(n_dense) * 3ULL * hy41_i8_bytes(I0 / tp_size, H);
        sh += static_cast<uint64_t>(n_moe) * (2ULL * hy41_i8_bytes(I_moe / tp_size, H) +
                                              hy41_i8_bytes(H, I_moe / tp_size));
    }
    return rep + sh;
}

inline uint64_t hy41_estimate_kv_bytes_per_gpu(const Hy41Config& cfg, const Hy41Exl3FitOptions& opt) noexcept {
    int n_dsa = 0, n_swa = 0, n_moe = 0;
    hy41_count_layer_kinds(cfg, n_dsa, n_swa, n_moe);
    const uint64_t kv_elem = opt.int8_kv ? 1ULL : 2ULL;
    const uint64_t seq = static_cast<uint64_t>(std::max(1, opt.max_seq));
    const uint64_t swa_cap = std::min(
        seq, static_cast<uint64_t>(cfg.sliding_window) + static_cast<uint64_t>(std::max(16, opt.prefill_chunk)));
    const uint64_t swa = static_cast<uint64_t>(n_swa) * swa_cap * cfg.kv_latent_dim() * kv_elem;
    const uint64_t dsa_kv = static_cast<uint64_t>(n_dsa) * seq * cfg.kv_latent_dim() * kv_elem;
    const uint64_t dsa_idx = static_cast<uint64_t>(n_dsa) *
                             (seq * cfg.index_head_dim * 2ULL +
                              (seq / static_cast<uint64_t>(std::max(1, cfg.index_kpool)) + 1ULL) *
                                  cfg.index_head_dim * 2ULL);
    return swa + dsa_kv + dsa_idx;
}

inline uint64_t hy41_estimate_scratch_per_gpu(const Hy41Config& cfg, int tp_size,
                                              const Hy41Exl3FitOptions& opt) noexcept {
    const uint64_t M = static_cast<uint64_t>(std::max(16, opt.prefill_chunk));
    const uint64_t H = static_cast<uint64_t>(cfg.hidden_size);
    const uint64_t mlh = static_cast<uint64_t>(std::max(cfg.num_attention_heads, cfg.swa_num_attention_heads) / tp_size);
    const uint64_t li = static_cast<uint64_t>(cfg.intermediate_size / tp_size);
    const uint64_t lv = static_cast<uint64_t>(cfg.vocab_size / tp_size);
    const uint64_t seq = static_cast<uint64_t>(std::max(1, opt.max_seq));
    const uint64_t eng_dim = static_cast<uint64_t>((cfg.engram_max_ngram_size - 1) * cfg.engram_n_embed_per_ngram);

    uint64_t b = std::max(seq, M) * 4ULL;
    b += M * cfg.hc_mult * H * 2ULL + M * cfg.hc_mult * 4ULL;
    b += M * H * 8ULL + H * 2ULL;
    b += M * cfg.q_lora_rank * 4ULL;
    b += M * mlh * cfg.qk_head_dim() * 2ULL + M * mlh * cfg.kv_latent_dim() * 2ULL;
    b += M * cfg.kv_latent_dim() * 2ULL + M * cfg.kv_lora_rank * 2ULL;
    b += M * mlh * (cfg.v_head_dim * 2ULL + cfg.kv_lora_rank) * 2ULL;
    b += M * cfg.index_n_heads * cfg.index_head_dim * 2ULL + M * cfg.index_n_heads * 2ULL +
         M * cfg.index_head_dim * 2ULL + M * (seq / std::max(1, cfg.index_kpool) + 1ULL) * 4ULL +
         M * cfg.index_topk * 4ULL + M * 4ULL;
    b += M * li * 6ULL;
    b += M * cfg.routed_expert_hidden_size * 8ULL + M * cfg.moe_intermediate_size * 2ULL + M * H * 2ULL;
    b += M * cfg.num_experts_per_tok * 16ULL;
    b += M * eng_dim * 4ULL + M * cfg.hc_mult * H * 2ULL + M * H * 2ULL + M * 4ULL;
    b += 16ULL * lv * 4ULL + 4096ULL * 8ULL + 4ULL + 4096ULL * 64ULL * 8ULL;
    if (tp_size > 1) b += 2ULL * M * H * 2ULL + 4096ULL;
    return b;
}

inline Hy41Exl3RigFit hy41_compute_rig_fit(const Hy41Config& cfg,
                                            const Hy41Exl3ExpertLayout& layout,
                                            int tp_size,
                                            const Hy41Exl3FitOptions& opt) {
    if (tp_size != 1 && tp_size != 2) {
        hy41_exl3_fail("Hy41Exl3FitPlan supports tp_size 1 or 2");
    }
    int n_dsa = 0, n_swa = 0, n_moe = 0;
    hy41_count_layer_kinds(cfg, n_dsa, n_swa, n_moe);
    if (n_moe <= 0 || cfg.n_routed_experts <= 0) {
        hy41_exl3_fail("Hy41Exl3FitPlan requires at least 1 MoE layer and >0 routed experts");
    }
    if ((cfg.n_routed_experts % tp_size) != 0) {
        hy41_exl3_fail("n_routed_experts not divisible by tp_size");
    }

    Hy41Exl3RigFit fit;
    fit.tp_size = tp_size;
    fit.vram_budget_per_gpu_bytes = opt.b70_usable_vram_bytes;
    fit.total_vram_budget_bytes = opt.b70_usable_vram_bytes * static_cast<uint64_t>(tp_size);
    fit.non_expert_bytes_per_gpu = hy41_estimate_non_expert_per_gpu(cfg, tp_size, opt);
    fit.kv_cache_bytes_per_gpu = hy41_estimate_kv_bytes_per_gpu(cfg, opt);
    fit.scratch_bytes_per_gpu = hy41_estimate_scratch_per_gpu(cfg, tp_size, opt);
    fit.fixed_overhead_per_gpu =
        fit.non_expert_bytes_per_gpu + fit.kv_cache_bytes_per_gpu + fit.scratch_bytes_per_gpu;
    fit.expert_vram_avail_per_gpu = (fit.vram_budget_per_gpu_bytes > fit.fixed_overhead_per_gpu)
                                        ? (fit.vram_budget_per_gpu_bytes - fit.fixed_overhead_per_gpu)
                                        : 0ULL;

    fit.expert_slot_bytes = opt.align_slots_4k ? layout.slot_bytes_4k : layout.aligned_bytes;
    fit.total_experts = n_moe * cfg.n_routed_experts;
    fit.experts_owned_per_gpu = fit.total_experts / tp_size;
    fit.total_expert_bytes = static_cast<uint64_t>(fit.total_experts) * static_cast<uint64_t>(fit.expert_slot_bytes);
    fit.expert_bytes_owned_per_gpu =
        static_cast<uint64_t>(fit.experts_owned_per_gpu) * static_cast<uint64_t>(fit.expert_slot_bytes);

    const int max_slots = static_cast<int>(fit.expert_vram_avail_per_gpu / fit.expert_slot_bytes);
    fit.vram_resident_experts_per_gpu = std::min(fit.experts_owned_per_gpu, max_slots);
    fit.vram_resident_experts_total = fit.vram_resident_experts_per_gpu * tp_size;
    fit.host_offloaded_experts_total = fit.total_experts - fit.vram_resident_experts_total;
    fit.host_ram_needed_bytes =
        static_cast<uint64_t>(fit.host_offloaded_experts_total) * static_cast<uint64_t>(fit.expert_slot_bytes);
    fit.fits_100pct_vram = (fit.host_offloaded_experts_total == 0);
    fit.zero_pcie_streaming = fit.fits_100pct_vram;
    fit.vram_resident_pct =
        100.0 * static_cast<double>(fit.vram_resident_experts_total) / static_cast<double>(fit.total_experts);
    return fit;
}

}  // namespace detail

// Computes exact VRAM/RAM fit for Hy4.1-flash EXL3 across 1x B70 (30.3 GiB) and 2x B70 --tp 2 (60.6 GiB).
struct Hy41Exl3FitPlan {
    double bpw = 0.0;
    int bits2 = 0;
    Hy41Exl3ExpertLayout expert_layout;
    Hy41Exl3RigFit single_b70;
    Hy41Exl3RigFit dual_b70_tp2;

    static Hy41Exl3FitPlan build(const Hy41Config& cfg, double bpw, const Hy41Exl3FitOptions& opt = {}) {
        Hy41Exl3FitPlan plan;
        plan.bits2 = hy41_exl3_bpw_to_bits2(bpw);
        plan.bpw = static_cast<double>(plan.bits2) * 0.5;
        plan.expert_layout = Hy41Exl3ExpertLayout::from_config(cfg, plan.bpw, opt.fused_gate_up);
        plan.single_b70 = detail::hy41_compute_rig_fit(cfg, plan.expert_layout, 1, opt);
        plan.dual_b70_tp2 = detail::hy41_compute_rig_fit(cfg, plan.expert_layout, 2, opt);
        return plan;
    }

    static std::vector<Hy41Exl3FitPlan> sweep_all_bitrates(const Hy41Config& cfg,
                                                           const Hy41Exl3FitOptions& opt = {}) {
        std::vector<Hy41Exl3FitPlan> out;
        out.reserve(kHy41Exl3SupportedBpws.size());
        for (double bpw : kHy41Exl3SupportedBpws) {
            out.push_back(build(cfg, bpw, opt));
        }
        return out;
    }

    std::string format_summary() const {
        std::ostringstream os;
        os << std::fixed << std::setprecision(2)
           << "bpw=" << std::setprecision(1) << bpw << std::setprecision(2)
           << " | slot=" << (static_cast<double>(expert_layout.aligned_bytes) / (1024.0 * 1024.0)) << " MiB"
           << " | experts=" << single_b70.total_expert_gib() << " GiB"
           << " | 1xB70: " << single_b70.vram_resident_experts_total << "/" << single_b70.total_experts
           << " (" << std::setprecision(1) << single_b70.vram_resident_pct << "% VRAM, host="
           << std::setprecision(2) << single_b70.host_ram_needed_gib() << " GiB)"
           << " | 2xB70(--tp 2): " << dual_b70_tp2.vram_resident_experts_total << "/" << dual_b70_tp2.total_experts
           << " (" << std::setprecision(1) << dual_b70_tp2.vram_resident_pct << "% VRAM, ";
        if (dual_b70_tp2.zero_pcie_streaming) {
            os << "0 PCIe streaming";
        } else {
            os << "host=" << std::setprecision(2) << dual_b70_tp2.host_ram_needed_gib() << " GiB";
        }
        os << ")";
        return os.str();
    }
};

enum class Hy41Exl3ExpertScheme : uint8_t {
    None = 0,
    SplitGateUpDown = 1,  // model.layers.<L>.mlp.experts.<E>.{gate_proj,up_proj,down_proj}
    FusedGateUpDown = 2,  // model.layers.<L>.mlp.experts.<E>.{gate_up_proj|gate_up,down_proj}
};

struct Hy41Exl3DetectResult {
    bool is_exl3 = false;
    std::string codebook;
    Hy41Exl3ExpertScheme scheme = Hy41Exl3ExpertScheme::None;
    int first_moe_layer = -1;
    int gate_bits2 = 0;
    int up_bits2 = 0;
    int down_bits2 = 0;
    double expert_bpw = 0.0;
    Hy41Exl3ExpertLayout expert_layout;
};

namespace detail {

template <class Store>
inline void hy41_check_exl3_tensor_triple(const Store& store,
                                          const std::string& base,
                                          int K,
                                          int N,
                                          bool has_meta_mul1,
                                          int& out_bits2,
                                          bool& out_saw_mul1_marker) {
    if (store.has(base + ".mcg") || store.has(base + ".3inst")) {
        hy41_exl3_fail("unsupported codebook marker (.mcg/.3inst) at '" + base +
                       "' (only 'mul1' 0x83DCD12D is supported)");
    }
    const bool has_mul1_tensor = store.has(base + ".mul1");
    if (has_mul1_tensor) {
        const auto& mk = store.get(base + ".mul1");
        hy41_exl3_check_mul1_marker(mk.data, mk.nbytes, base);
        out_saw_mul1_marker = true;
    } else if (!has_meta_mul1) {
        hy41_exl3_fail("EXL3 tensor '" + base + "' lacks both exl3_codebook='mul1' metadata and '.mul1' marker");
    }

    if (!store.has(base + ".trellis") || !store.has(base + ".suh") || !store.has(base + ".svh")) {
        hy41_exl3_fail("incomplete EXL3 tensor set at '" + base + "' (need .trellis, .suh, .svh)");
    }

    const auto& tr = store.get(base + ".trellis");
    const auto& suh = store.get(base + ".suh");
    const auto& svh = store.get(base + ".svh");

    hy41_exl3_validate_dims(K, N, base);
    if ((tr.dtype != "I16" && tr.dtype != "U16") || tr.shape.size() != 3 ||
        tr.shape[0] != static_cast<int64_t>(K / 16) ||
        tr.shape[1] != static_cast<int64_t>(N / 16) ||
        tr.shape[2] <= 0 || (tr.shape[2] % 8) != 0) {
        hy41_exl3_fail("invalid EXL3 trellis dtype/shape at '" + base + ".trellis'");
    }
    const int bits2 = static_cast<int>(tr.shape[2] / 8);
    hy41_exl3_check_bits2(bits2, base);

    const size_t expected_trellis_bytes =
        static_cast<size_t>(tr.shape[0]) * static_cast<size_t>(tr.shape[1]) *
        static_cast<size_t>(tr.shape[2]) * sizeof(uint16_t);
    if (tr.nbytes != expected_trellis_bytes) {
        hy41_exl3_fail("EXL3 trellis byte size mismatch at '" + base + ".trellis'");
    }
    if (suh.dtype != "F16" || suh.shape != std::vector<int64_t>{K} ||
        suh.nbytes != static_cast<size_t>(K) * sizeof(uint16_t)) {
        hy41_exl3_fail("EXL3 '" + base + ".suh' must be F16 [" + std::to_string(K) + "]");
    }
    if (svh.dtype != "F16" || svh.shape != std::vector<int64_t>{N} ||
        svh.nbytes != static_cast<size_t>(N) * sizeof(uint16_t)) {
        hy41_exl3_fail("EXL3 '" + base + ".svh' must be F16 [" + std::to_string(N) + "]");
    }
    out_bits2 = bits2;
}

}  // namespace detail

// Fail-closed EXL3 (mul1) checkpoint detector for Hy4.1-flash.
// Templated on Store (accepts SafetensorsStore or a lightweight CPU test store) so CPU tests run without L0.
// Inspects `exl3_codebook` metadata and `model.layers.<first_moe>.mlp.experts.*.{trellis,suh,svh,mul1}`.
// Never infers quantization from filenames or shapes alone.
template <class Store>
inline Hy41Exl3DetectResult hy41_detect_exl3_checkpoint(const Store& store, const Hy41Config& cfg) {
    Hy41Exl3DetectResult res;

    // 1. Validate store metadata first (reject bad exl3_codebook / quant_method immediately).
    const auto& meta = store.metadata();
    bool has_meta_mul1 = false;
    if (auto it = meta.find("exl3_codebook"); it != meta.end()) {
        hy41_exl3_check_codebook(it->second, "metadata['exl3_codebook']");
        has_meta_mul1 = true;
    }
    if (auto it = meta.find("quant_method"); it != meta.end()) {
        if (it->second == "exl3" && !has_meta_mul1) {
            hy41_exl3_fail("metadata['quant_method']=='exl3' requires explicit metadata['exl3_codebook']=='mul1'");
        }
        if (has_meta_mul1 && it->second != "exl3") {
            hy41_exl3_fail("conflicting metadata quant_method='" + it->second + "' with exl3_codebook='mul1'");
        }
    }

    // 2. Scan for any forbidden codebook markers across the store.
    for (const auto& kv : store.tensors()) {
        const std::string& name = kv.first;
        if ((name.size() > 4 && name.compare(name.size() - 4, 4, ".mcg") == 0) ||
            (name.size() > 6 && name.compare(name.size() - 6, 6, ".3inst") == 0)) {
            hy41_exl3_fail("unsupported EXL3 codebook tensor '" + name + "' (only 'mul1' 0x83DCD12D is supported)");
        }
    }

    // 3. Locate first MoE layer (layer 1 in standard 42-layer Hy4.1-flash).
    int first_moe = -1;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (l < static_cast<int>(cfg.is_moe_layer.size()) && cfg.is_moe_layer[static_cast<size_t>(l)]) {
            first_moe = l;
            break;
        }
    }
    if (first_moe < 0) {
        if (has_meta_mul1) {
            hy41_exl3_fail("exl3_codebook='mul1' set on config with zero MoE layers");
        }
        return res;
    }
    res.first_moe_layer = first_moe;

    const std::string ep = "model.layers." + std::to_string(first_moe) + ".mlp.experts.";
    const std::string e0 = ep + "0.";
    const bool has_split_gate = store.has(e0 + "gate_proj.trellis");
    const bool has_split_up = store.has(e0 + "up_proj.trellis");
    const bool has_fused_proj = store.has(e0 + "gate_up_proj.trellis");
    const bool has_fused_short = store.has(e0 + "gate_up.trellis");
    const bool has_down = store.has(e0 + "down_proj.trellis") || store.has(e0 + "down.trellis");
    const bool any_trellis = has_split_gate || has_split_up || has_fused_proj || has_fused_short || has_down;

    if (!any_trellis) {
        if (has_meta_mul1) {
            hy41_exl3_fail("metadata exl3_codebook='mul1' set but '" + e0 + "*.trellis' missing");
        }
        return res;  // Clean non-EXL3 checkpoint (BF16 / compressed-tensors)
    }

    if ((has_split_gate || has_split_up) && (has_fused_proj || has_fused_short)) {
        hy41_exl3_fail("mixed split (gate_proj/up_proj) and fused (gate_up) EXL3 tensors at '" + e0 + "'");
    }
    if (has_fused_proj && has_fused_short) {
        hy41_exl3_fail("ambiguous gate_up_proj + gate_up EXL3 tensors at '" + e0 + "'");
    }

    const bool is_fused = (has_fused_proj || has_fused_short);
    const std::string fused_name = has_fused_proj ? "gate_up_proj" : "gate_up";
    const std::string down_name = store.has(e0 + "down_proj.trellis") ? "down_proj" : "down";
    const int L = cfg.routed_expert_hidden_size;
    const int I = cfg.moe_intermediate_size;

    bool saw_mul1_marker = false;
    int g_b2 = 0, u_b2 = 0, d_b2 = 0;

    if (is_fused) {
        detail::hy41_check_exl3_tensor_triple(store, e0 + fused_name, L, 2 * I, has_meta_mul1, g_b2, saw_mul1_marker);
        u_b2 = g_b2;
        detail::hy41_check_exl3_tensor_triple(store, e0 + down_name, I, L, has_meta_mul1, d_b2, saw_mul1_marker);
    } else {
        detail::hy41_check_exl3_tensor_triple(store, e0 + "gate_proj", L, I, has_meta_mul1, g_b2, saw_mul1_marker);
        detail::hy41_check_exl3_tensor_triple(store, e0 + "up_proj", L, I, has_meta_mul1, u_b2, saw_mul1_marker);
        detail::hy41_check_exl3_tensor_triple(store, e0 + "down_proj", I, L, has_meta_mul1, d_b2, saw_mul1_marker);
    }

    if (!has_meta_mul1 && !saw_mul1_marker) {
        hy41_exl3_fail("missing explicit 'mul1' codebook provenance");
    }

    // Also validate any additional experts in first_moe that happen to exist in `store` match expert 0's scheme & bits2.
    for (int e = 1; e < cfg.n_routed_experts; ++e) {
        const std::string ei = ep + std::to_string(e) + ".";
        const bool present = is_fused ? (store.has(ei + fused_name + ".trellis") || store.has(ei + down_name + ".trellis"))
                                      : (store.has(ei + "gate_proj.trellis") || store.has(ei + "up_proj.trellis") ||
                                         store.has(ei + "down_proj.trellis"));
        if (!present) continue;
        int eg = 0, eu = 0, ed = 0;
        if (is_fused) {
            detail::hy41_check_exl3_tensor_triple(store, ei + fused_name, L, 2 * I, has_meta_mul1, eg, saw_mul1_marker);
            eu = eg;
            detail::hy41_check_exl3_tensor_triple(store, ei + down_name, I, L, has_meta_mul1, ed, saw_mul1_marker);
        } else {
            detail::hy41_check_exl3_tensor_triple(store, ei + "gate_proj", L, I, has_meta_mul1, eg, saw_mul1_marker);
            detail::hy41_check_exl3_tensor_triple(store, ei + "up_proj", L, I, has_meta_mul1, eu, saw_mul1_marker);
            detail::hy41_check_exl3_tensor_triple(store, ei + "down_proj", I, L, has_meta_mul1, ed, saw_mul1_marker);
        }
        if (eg != g_b2 || eu != u_b2 || ed != d_b2) {
            hy41_exl3_fail("mixed EXL3 expert bitrates in layer " + std::to_string(first_moe) +
                           " at expert " + std::to_string(e));
        }
    }

    res.is_exl3 = true;
    res.codebook = "mul1";
    res.scheme = is_fused ? Hy41Exl3ExpertScheme::FusedGateUpDown : Hy41Exl3ExpertScheme::SplitGateUpDown;
    res.gate_bits2 = g_b2;
    res.up_bits2 = u_b2;
    res.down_bits2 = d_b2;
    res.expert_layout = Hy41Exl3ExpertLayout::from_bits2(g_b2, u_b2, d_b2, is_fused, L, I);
    res.expert_bpw = res.expert_layout.bpw;
    return res;
}

// Pure CPU expert super-tile repacker into one 256-byte-aligned expert slot buffer.
inline void hy41_exl3_pack_expert_slot(const Hy41Exl3ExpertLayout& layout,
                                       const uint16_t* gate_or_gu_trellis,
                                       const uint16_t* gate_or_gu_suh,
                                       const uint16_t* gate_or_gu_svh,
                                       const uint16_t* up_trellis,
                                       const uint16_t* up_suh,
                                       const uint16_t* up_svh,
                                       const uint16_t* down_trellis,
                                       const uint16_t* down_suh,
                                       const uint16_t* down_svh,
                                       uint8_t* dst_slot,
                                       size_t dst_cap,
                                       int num_threads = 1) {
    if (!dst_slot || dst_cap < layout.aligned_bytes) {
        hy41_exl3_fail("expert slot destination buffer too small");
    }
    auto pack_one = [&](const Hy41Exl3ProjBytes& p, const uint16_t* tr, const uint16_t* su, const uint16_t* sv) {
        if (!tr || !su || !sv) hy41_exl3_fail("null EXL3 expert source pointer");
        exl3_pack_supertile_into(tr, p.K, p.N, p.bits2,
                                 reinterpret_cast<uint32_t*>(dst_slot + p.trellis_off), num_threads);
        std::memcpy(dst_slot + p.suh_off, su, p.suh_bytes);
        std::memcpy(dst_slot + p.svh_off, sv, p.svh_bytes);
    };
    if (layout.fused_gate_up) {
        pack_one(layout.gate_up, gate_or_gu_trellis, gate_or_gu_suh, gate_or_gu_svh);
    } else {
        pack_one(layout.gate, gate_or_gu_trellis, gate_or_gu_suh, gate_or_gu_svh);
        pack_one(layout.up, up_trellis, up_suh, up_svh);
    }
    pack_one(layout.down, down_trellis, down_suh, down_svh);
}

}  // namespace xe2
