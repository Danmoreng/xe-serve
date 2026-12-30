// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Thin backward-compatible wrapper forwarding to cross-engine xe-core v2 INT8 collective layouts.

#include "xe_core/tp_prefill_overlap.hpp"

#include <stdexcept>
#include <string>
#include <string_view>

namespace xe2 {

using Q4TpCollectiveDtype = core::TpCollectiveDtype;
using Q4TpInt8P2pLayout = core::TpInt8P2pLayout;
using Q4TpInt8P2pLayoutN = core::TpInt8P2pLayoutN;

inline constexpr int kQ4TpInt8Block = core::kTpInt8Block;
inline constexpr int kQ4TpInt8MaxExactRows = core::kTpInt8MaxExactRows;
inline constexpr uint32_t kQ4TpErrInt8NonFinite = core::kTpErrInt8NonFinite;

inline Q4TpCollectiveDtype q4_parse_tp_collective_dtype(std::string_view s) {
    Q4TpCollectiveDtype out = Q4TpCollectiveDtype::Bf16;
    if (core::tp_try_parse_collective_dtype(s, out)) return out;
    throw std::invalid_argument("--tp-collective-dtype must be bf16 or int8 (got '" + std::string(s) + "')");
}

// The CLI flag wins when given (non-null). Otherwise XE_TP_PREFILL_INT8 must be unset, "0" or "1".
inline Q4TpCollectiveDtype q4_resolve_tp_collective_dtype(const char* cli_value, const char* env_value) {
    if (cli_value != nullptr) return q4_parse_tp_collective_dtype(cli_value);
    if (env_value == nullptr) return Q4TpCollectiveDtype::Bf16;
    const std::string_view e(env_value);
    if (e == "0") return Q4TpCollectiveDtype::Bf16;
    if (e == "1") return Q4TpCollectiveDtype::Int8;
    throw std::invalid_argument("XE_TP_PREFILL_INT8 must be 0 or 1 (got '" + std::string(e) + "')");
}

inline constexpr bool q4_tp_use_int8(bool prefill_int8, int M) noexcept {
    return core::tp_use_int8(prefill_int8, M);
}

inline constexpr size_t q4_tp_int8_scale_offset(size_t n_elems) noexcept {
    return core::tp_int8_scale_offset(n_elems);
}

inline constexpr size_t q4_tp_int8_wire_bytes(size_t n_elems) noexcept {
    return core::tp_int8_wire_bytes(n_elems);
}

inline constexpr size_t q4_tp_bf16_wire_bytes(size_t n_elems) noexcept {
    return core::tp_bf16_wire_bytes(n_elems);
}

inline constexpr Q4TpInt8P2pLayout q4_tp_int8_p2p_layout(size_t tp_slot_stride) noexcept {
    return core::tp_int8_p2p_layout(tp_slot_stride);
}

inline constexpr Q4TpInt8P2pLayoutN q4_tp_int8_p2p_layout_n(size_t tp_slot_stride, int tp_size) noexcept {
    return core::tp_int8_p2p_layout_n(tp_slot_stride, tp_size);
}

} // namespace xe2
