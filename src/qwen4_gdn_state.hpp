// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// GDN recurrent S_state storage dtype (XE_GDN_SSTATE, VER-014 canary). Header-only, CPU-testable:
// tests/test_qwen4_swarm_scheduler_cpu.cpp.
//
// The logical shape is unchanged: [slots, n_gdn_layers, n_v_heads, d_k, d_v]. FP32 is the default.
// BF16 (`XE_GDN_SSTATE=bf16`) halves resident S_state bytes and per-step traffic (60 -> 30 MiB/slot,
// 4.03 -> 2.01 GB/step at C=32) while keeping all recurrence math in FP32 and converting at load/store
// boundaries. FP32 remains the default until VER-014 passes on GPU (65K tokens, 3 seeds, C=32, DFlash on/off).
#include <cstdint>
#include <stdexcept>
#include <string>

namespace xe2 {

enum class GdnStateDtype : uint8_t { F32, BF16 };

// Strict parse: unset or "fp32" -> F32, "bf16" -> BF16, anything else throws.
inline GdnStateDtype parse_gdn_sstate_dtype(const char* v) {
    if (!v) return GdnStateDtype::F32;
    const std::string s(v);
    if (s == "fp32") return GdnStateDtype::F32;
    if (s == "bf16") return GdnStateDtype::BF16;
    throw std::runtime_error("Fail-closed: XE_GDN_SSTATE='" + s + "' (expected fp32 or bf16)");
}

inline const char* gdn_sstate_dtype_name(GdnStateDtype d) { return d == GdnStateDtype::BF16 ? "bf16" : "fp32"; }

inline uint64_t gdn_sstate_elem_bytes(GdnStateDtype d) { return d == GdnStateDtype::BF16 ? 2 : 4; }

// Resident S_state bytes for one linear layer of one slot (local v-heads on this rank).
inline uint64_t gdn_sstate_layer_bytes(GdnStateDtype d, int n_v_heads, int d_k, int d_v) {
    return (uint64_t)n_v_heads * (uint64_t)d_k * (uint64_t)d_v * gdn_sstate_elem_bytes(d);
}

// Resident S_state bytes for `slots` slots.
inline uint64_t gdn_sstate_bytes(GdnStateDtype d, int n_gdn_layers, int n_v_heads, int d_k, int d_v, int slots) {
    return (uint64_t)slots * (uint64_t)n_gdn_layers * (uint64_t)n_v_heads * (uint64_t)d_k * (uint64_t)d_v *
           gdn_sstate_elem_bytes(d);
}

// Device traffic of one decode step over `slots` active slots: every state is read once and written once.
inline uint64_t gdn_sstate_step_traffic_bytes(GdnStateDtype d, int n_gdn_layers, int n_v_heads, int d_k, int d_v,
                                              int slots) {
    return 2 * gdn_sstate_bytes(d, n_gdn_layers, n_v_heads, d_k, d_v, slots);
}

}  // namespace xe2
