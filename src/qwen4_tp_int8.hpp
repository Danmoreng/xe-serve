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

// Non-overlap P2P INT8 staging layout inside d_tp_recv_ (allocated as 8 * tp_slot_stride bytes for TP=2).
// Each rank quantizes locally into `send_off` (never passing a remote peer pointer to a CCS kernel),
// transfers `wire_bytes` to peer's `recv_off[slot]` via l0_.d2d(), synchronizes via k_tp_barrier_ +
// l0_.barrier(), and dequantizes locally from `recv_off[slot]` with slot_byte_stride = 0.
// Each region holds 2.5 * tp_slot_stride bytes (rounded down to 64 B), fitting up to max_batch/2 * 4H
// INT8+scale bytes (<= 2.0625 * tp_slot_stride) with 3 * 2.5 = 7.5 <= 8.0 * tp_slot_stride total.
struct Q4TpInt8P2pLayout {
    size_t slot_bytes = 0;
    size_t recv_off[2]{};
    size_t send_off = 0;
    size_t total_bytes = 0;
};

inline constexpr Q4TpInt8P2pLayout q4_tp_int8_p2p_layout(size_t tp_slot_stride) {
    const size_t slot = ((tp_slot_stride * 5u) / 2u) & ~size_t(63u);
    Q4TpInt8P2pLayout lay{};
    lay.slot_bytes = slot;
    lay.recv_off[0] = 0;
    lay.recv_off[1] = slot;
    lay.send_off = 2u * slot;
    lay.total_bytes = 3u * slot;
    return lay;
}

// Generalized N-rank (tp_size = 2..8) non-overlap P2P INT8 staging layout inside d_tp_recv_.
// Allocates `tp_size` receive slots plus 1 local send staging slot, each 64-byte aligned.
struct Q4TpInt8P2pLayoutN {
    int tp_size = 0;
    size_t slot_bytes = 0;
    size_t recv_off[8]{};
    size_t send_off = 0;
    size_t total_bytes = 0;
};

inline constexpr Q4TpInt8P2pLayoutN q4_tp_int8_p2p_layout_n(size_t tp_slot_stride, int tp_size) {
    Q4TpInt8P2pLayoutN lay{};
    if (tp_size < 2 || tp_size > 8) return lay;
    lay.tp_size = tp_size;
    // Per-rank slice of 4H is (4 / tp_size) * tp_slot_stride BF16 elems -> INT8+scale wire <= (4.125 / tp_size).
    // Round up with margin to fit both full all-reduce (1.03125 * stride) and 4H SP flush ((4.125 / tp_size) * stride).
    const size_t sp_flush_num = (tp_size == 2) ? 5u : ((tp_size == 4) ? 3u : 3u);
    const size_t slot = ((tp_slot_stride * sp_flush_num) / 2u) & ~size_t(63u);
    lay.slot_bytes = slot;
    for (int r = 0; r < tp_size; ++r) lay.recv_off[r] = static_cast<size_t>(r) * slot;
    lay.send_off = static_cast<size_t>(tp_size) * slot;
    lay.total_bytes = static_cast<size_t>(tp_size + 1) * slot;
    return lay;
}

} // namespace xe2
