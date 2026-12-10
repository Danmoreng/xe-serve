// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Opt-in INT8 TP prefill collectives (--tp-collective-dtype int8, env alias XE_TP_PREFILL_INT8=1).
//
// Wire format of one rank's contribution in a recv slot of `n` BF16 elements (n % 128 == 0):
//   bytes [0, n)            INT8 values, row-major, symmetric (zero point 0) in [-127, 127]
//   bytes [n, n + n/32)     FP32 scale per 128-element block (block b covers elements [128b, 128b+128))
// Dequant: x = q * scale (wire reduction: 2n -> n + n/32 = 1.9394x).
//   - All-reduce: each rank quantizes its own partial too and sums all ranks' dequantized blocks in
//     rank order 0..tp-1 in FP32, keeping replicated rows bit-identical across ranks.
//   - Sequence-parallel Reduce-Scatter: each rank quantizes peer-owned rows into the peer's recv
//     region and sums its own exact BF16 partial + peer's dequantized INT8 partial in ascending rank
//     order (0 then 1) in FP32.
//   - Sequence-parallel All-Gather: each rank quantizes its own rows into the peer's recv region and
//     writes the dequantized BF16 back to its own slice in-place, while the peer dequantizes the
//     identical bytes into its mirror slice, keeping replicated inputs bit-identical across ranks.
//
// Decode and speculative verify (M <= 32) always use the exact BF16 collectives: q4_tp_use_int8
// is the single gate and the engine calls nothing else.

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace xe2 {

enum class Q4TpCollectiveDtype : uint8_t { Bf16, Int8 };

inline constexpr int kQ4TpInt8Block = 128;
inline constexpr int kQ4TpInt8MaxExactRows = 32; // M <= 32: decode / verify, BF16 forced
// d_tp_err_ value a quantize kernel stores when a block holds NaN or Inf (barrier timeout stores 1).
inline constexpr uint32_t kQ4TpErrInt8NonFinite = 2u;

inline Q4TpCollectiveDtype q4_parse_tp_collective_dtype(std::string_view s) {
    if (s == "bf16") return Q4TpCollectiveDtype::Bf16;
    if (s == "int8") return Q4TpCollectiveDtype::Int8;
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

// The only switch between INT8 and BF16 collectives. M <= 32 rows is decode or speculative verify.
inline constexpr bool q4_tp_use_int8(bool prefill_int8, int M) {
    return prefill_int8 && M > kQ4TpInt8MaxExactRows;
}

inline constexpr size_t q4_tp_int8_scale_offset(size_t n_elems) { return n_elems; }
inline constexpr size_t q4_tp_int8_wire_bytes(size_t n_elems) {
    return n_elems + (n_elems / kQ4TpInt8Block) * sizeof(float);
}
inline constexpr size_t q4_tp_bf16_wire_bytes(size_t n_elems) { return n_elems * 2u; }

} // namespace xe2
