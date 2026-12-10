// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// DSpine / DFlash B = 16 drafter contracts shared by the three DFlash drafter families (Qwen4 DFlash-2,
// Qwen3.5/3.8 hybrid DFlash-2, dense Gemma-4 DFlash): the dspine_config parser, the 16-row block rules, the
// 8-row projection slices, INT8 drafter KV geometry and the host mirrors of the kernel-side rules in
// kernels/qwen4_dflash2.cl and kernels/qwen3_dflash2.cl. tests/test_dspine_b16_cpu.cpp checks them without a GPU.
#include "env_num.hpp"
#include "json_mini.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace xe2 {

// Most block rows one drafter pass carries (q4df_block_attn_xmx_m16_* and the 16-row scratch).
inline constexpr int kQ4DraftMaxRows = 16;
// Rows one launch of the 8-row projection / head kernels covers (q4df_i8_dpas_m8_*, qwen4_lm_head_i8_vnni_dpas,
// lm_head_bf16_gemv_softcap, q4df_w4_swiglu_m8, q4df_small_bf16_m8, q4df_head_*_top16).
inline constexpr int kDraftSliceRows = 8;

// The two opt-in drafter switches, read the same way by all three families (env_bool: 0/1, true/false, yes/no,
// on/off; anything else stops startup). XE_DF_B16=1: 16-row drafter blocks. XE_DF_KV_INT8=1: INT8 context rings.
struct DspineEnv {
    bool b16 = false;
    bool kv_i8 = false;
};
inline DspineEnv dspine_env() { return {env_bool("XE_DF_B16"), env_bool("XE_DF_KV_INT8")}; }

// Strict A/B switch for single-pass M=9..16 INT8 XMX DPAS drafter projections (q4df_i8_dpas_m16_*).
// Unset or empty -> true; "1" -> true; "0" -> false (2x 8-row slice rollback); anything else fails closed.
inline bool dspine_m16_proj_enabled() {
    const char* v = std::getenv("XE_DF_M16_PROJ");
    if (v == nullptr || v[0] == '\0') return true;
    if (std::strcmp(v, "1") == 0) return true;
    if (std::strcmp(v, "0") == 0) return false;
    throw std::runtime_error("Fail-closed: XE_DF_M16_PROJ must be 0 or 1 (got '" + std::string(v) + "')");
}

inline bool dspine_m16_proj_explicit_on() {
    const char* v = std::getenv("XE_DF_M16_PROJ");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

// Rows of a drafter's propose scratch: 16 with XE_DF_B16=1 or a block_size 9..16 checkpoint, else 8.
// A block_size <= 8 checkpoint under XE_DF_B16=1 runs the same rows as without it (the A/B control).
constexpr bool dspine_b16(bool env_b16, int block_size) { return env_b16 || block_size > kDraftSliceRows; }
constexpr int dspine_draft_rows(bool b16) { return b16 ? kQ4DraftMaxRows : kDraftSliceRows; }

// Calls f(r0, m) for rows [r0, r0 + m) of a `rows`-row block, m <= 8, in ascending order. Every row of the 8-row
// kernels depends only on its own input row, so a 9..16-row block run as two slices gives each row the bits it
// gets in a block of <= 8 rows. rows <= 8 is one call f(0, rows): the launch the 8-row path always issued.
template <class F>
void for_each_row_slice(int rows, F&& f) {
    for (int r0 = 0; r0 < rows; r0 += kDraftSliceRows) f(r0, std::min(kDraftSliceRows, rows - r0));
}

// dspine_config {"transfer": "elementwise_gate", "gate_tensor": "layers.{l}.<name>"} of a drafter config.json.
// Absent: DFlash / DFlash-2 without injection. Every key is declared or the load fails; nothing is inferred
// from tensor names. `who` prefixes the error ("DFlash2 (Qwen4)", ...).
struct DspineConfig {
    std::string gate_tensor; // empty = no injection
    bool inject() const { return !gate_tensor.empty(); }
};

[[noreturn]] inline void dspine_config_fail(const std::string& who, const std::string& why) {
    throw std::runtime_error(who + ": dspine_config " + why + " (fail-closed)");
}

inline DspineConfig parse_dspine_config(const JsonVal& root, const std::string& who) {
    DspineConfig dc;
    if (!root.has("dspine_config")) return dc;
    const JsonVal& ds = root.at("dspine_config");
    if (ds.type != JsonVal::Object) dspine_config_fail(who, "must be an object");
    for (const auto& kv : ds.obj) {
        if (kv.first != "transfer" && kv.first != "gate_tensor") dspine_config_fail(who, "key '" + kv.first + "' is not supported");
    }
    if (!ds.has("transfer") || ds.at("transfer").type != JsonVal::String) dspine_config_fail(who, "needs a string transfer");
    const std::string transfer = ds.at("transfer").as_str();
    if (transfer != "elementwise_gate") {
        dspine_config_fail(who, "transfer '" + transfer + "' is not implemented (supported: elementwise_gate)");
    }
    if (!ds.has("gate_tensor") || ds.at("gate_tensor").type != JsonVal::String) dspine_config_fail(who, "needs a string gate_tensor");
    dc.gate_tensor = ds.at("gate_tensor").as_str();
    const size_t at = dc.gate_tensor.find("{l}");
    if (at == std::string::npos || dc.gate_tensor.find("{l}", at + 1) != std::string::npos) {
        dspine_config_fail(who, "gate_tensor must contain {l} exactly once");
    }
    return dc;
}

// Tensor name of layer l's gate: the {l} of the pattern replaced by l.
inline std::string dspine_gate_name(const std::string& pattern, int layer) {
    std::string name = pattern;
    name.replace(name.find("{l}"), 3, std::to_string(layer));
    return name;
}

// q4df_inv_rows16: bit r is set for block rows r >= B (rows that do not exist). B in 1..16.
constexpr uint32_t dspine_inv_rows16(int B) { return (0xFFFFu << B) & 0xFFFFu; }

// The 8-row kernel's form. Valid for B <= 8 only: at B = 16 it is 0, which is the silent-2x landmine.
constexpr uint32_t dflash_inv_rows8(int B) { return (0xFFu << B) & 0xFFu; }

// q4df_xmx_key_mask: bit r is set when block row r may attend key u of the union key list
// (context positions c_lo_min .. anchor_pos - 1, then block rows 0 .. B - 1).
constexpr uint32_t dspine_key_mask(int u, int c_lo_min, int n_ctx_union, int n_tot_union, int anchor_pos, int B,
                                   int window, bool causal) {
    if (u >= n_tot_union) return 0u;
    const int k_pos = (u < n_ctx_union) ? (c_lo_min + u) : (anchor_pos + (u - n_ctx_union));
    const int mb = std::min(B - 1, k_pos - anchor_pos + (window - 1));
    uint32_t m = (mb >= 0) ? ((2u << mb) - 1u) : 0u;
    if (causal && u >= n_ctx_union) {
        const int j = u - n_ctx_union;
        m &= ~((1u << j) - 1u);
    }
    return m;
}

// The m16 kernel's per-lane fast-path test for the SG that finishes rows 8*half .. 8*half+7.
// True: no row of that half needs masking for this key, so the tile may skip the masked path.
constexpr bool dspine_half_unmasked(uint32_t key_mask, int B, int half) {
    const uint32_t m = ((key_mask | dspine_inv_rows16(B)) >> (8 * half)) & 0xFFu;
    return m == 0xFFu;
}

// BF16 round-to-nearest-even and widening, bit-identical to q4df_f32_to_bf16 / q4df_bf16.
inline uint16_t dspine_f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}
inline float dspine_bf16(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// INT8 drafter KV (XE_DF_KV_INT8=1): one FP32 scale per (ring slot, kv head) for K and one for V.
// q4df_ctx_kv_norm_rope_store_dev_i8 writes; q4df_block_attn_xmx_m16_i8kv reads back bf16(q * s).
inline float dspine_kv_i8_scale(const float* row, int n) {
    float amax = 0.0f;
    for (int i = 0; i < n; ++i) amax = std::max(amax, std::fabs(row[i]));
    return amax / 127.0f;
}
inline int8_t dspine_kv_i8_quant(float x, float s) {
    if (!(s > 0.0f)) return 0;
    return static_cast<int8_t>(static_cast<int>(std::nearbyint(std::clamp(x / s, -127.0f, 127.0f))));
}
inline uint16_t dspine_kv_i8_dequant_bf16(int8_t q, float s) {
    return dspine_f32_to_bf16(static_cast<float>(q) * s);
}

// One K (or V) ring of one layer: n_pos positions x Hkv heads x head_dim, BF16 or INT8, and its FP32 scales.
constexpr uint64_t draft_kv_ring_bytes(int64_t n_pos, int kv_heads, int head_dim, bool int8) {
    return static_cast<uint64_t>(n_pos) * static_cast<uint64_t>(kv_heads) * static_cast<uint64_t>(head_dim) *
           (int8 ? 1u : 2u);
}
constexpr uint64_t draft_kv_scale_bytes(int64_t n_pos, int kv_heads, bool int8) {
    return int8 ? static_cast<uint64_t>(n_pos) * static_cast<uint64_t>(kv_heads) * 4u : 0u;
}

// Bytes one propose pass streams from the drafter context K/V rings (all layers, K and V).
struct DraftKvPassBytes {
    uint64_t data = 0;
    uint64_t scales = 0;
    uint64_t total() const { return data + scales; }
};
constexpr DraftKvPassBytes draft_kv_pass_bytes(int64_t window, int layers, int kv_heads, int head_dim, bool int8) {
    const uint64_t rows = static_cast<uint64_t>(window) * static_cast<uint64_t>(layers) *
                          static_cast<uint64_t>(kv_heads) * 2u; // K and V
    DraftKvPassBytes b;
    b.data = rows * static_cast<uint64_t>(head_dim) * (int8 ? 1u : 2u);
    b.scales = int8 ? rows * 4u : 0u;
    return b;
}

// DSpine residual ping-pong. Buffer 0 is d_h_ (the H2D target of each propose), buffer 1 is d_h_alt_.
// Layer l: the attention post-add reads layer_in and writes layer_out; the MLP post-add updates layer_out in place
// and reads the injection rows (position i - 1) from layer_in, which no launch of layer l writes.
struct DspineLayerBufs {
    int layer_in;
    int layer_out;
};
constexpr DspineLayerBufs dspine_layer_bufs(int layer) { return {layer & 1, (layer & 1) ^ 1}; }
// Buffer that holds the residual after `layers` layers.
constexpr int dspine_final_buf(int layers) { return layers & 1; }

// Host mirror of the q4df_gconv_post_add_rmsnorm_inj_bf16 residual update of one element:
// bf16(h + delta + g * src). src is the layer input at position i - 1; pass inj = false for row 0.
inline uint16_t dspine_inj_residual(uint16_t h, uint16_t delta, uint16_t gate, uint16_t src, bool inj) {
    float t = dspine_bf16(h) + dspine_bf16(delta);
    if (inj) t = t + dspine_bf16(gate) * dspine_bf16(src);
    return dspine_f32_to_bf16(t);
}

} // namespace xe2
