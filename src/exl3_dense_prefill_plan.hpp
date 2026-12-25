// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// L2-strip dequant-once dense EXL3 prefill: pure host policy and strip planner.
//
// Pairs with kernels/exl3_dense_prefill_l2.cl (see src/exl3_dense_prefill.hpp for the Level-Zero launch wrapper).
// Kept free of Level-Zero so CPU unit tests can pin the policy, the strip geometry and the kernel-source constants.
//
//   Y = ((X * suh) H128 * T) H128 * diag(svh)       (the rotations are never applied to the weights)
//
// A projection [K, N] is decoded once per N-strip into an L2-resident scratch (INT8 VNNI: K * n bytes, exact FP16
// VNNI: 2 * K * n bytes) and multiplied against all M rows by one XMX GEMM per strip.

#include "qwen4_exl3.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace xe2 {

// Pinned to EXL3_DP_SG_M / EXL3_DP_SG_N in kernels/exl3_dense_prefill_l2.cl (SG tile = 32 x 32, sub-group size 16).
inline constexpr int kExl3DpSgM        = 8;
inline constexpr int kExl3DpSgN        = 4;
inline constexpr int kExl3DpWgTileM    = 32 * kExl3DpSgM;       // output rows per work-group
inline constexpr int kExl3DpWgTileN    = 32 * kExl3DpSgN;       // output columns per work-group (one aligned H128 group)
inline constexpr int kExl3DpWgThreads  = 16 * kExl3DpSgM * kExl3DpSgN;
inline constexpr int kExl3DpStripAlign = 128;                   // strips are whole H128 groups
inline constexpr int kExl3DpBlocksPerItem = 2;                  // 128-K blocks decoded per sub-group in the strip kernels
inline constexpr int kExl3DpCores      = 32;                    // Xe cores of an Arc Pro B70 (default wave size; the loader reads the real count)
// MoE expert-slab cache budget (GLM-5.3 / DeepSeek grouped expert strips). Kept at the originally measured 12 MiB;
// the dense-projection strip planner uses kExl3DpStripBytesMax below.
inline constexpr size_t kExl3DpStripBytes = 12u << 20;

// Dense strip scratch ceiling. Silicon measurement (1x Intel Arc Pro B70, Qwen3.8-27B EXL3 prefill, n=3 alternating
// medians, ndiff = 0 greedy): production strip launches pipeline back-to-back on the in-order queue, so per-launch
// wave geometry barely matters end-to-end, but fewer and wider strips amortize the per-strip dequant and launch
// overheads — a 40 MiB byte-cap-only budget beats the residency-derived 12 MiB one by +1.0% prefill tok/s while
// narrower geometries are flat. The cap exists to bound the scratch allocation.
inline constexpr size_t kExl3DpStripBytesMax = 40u << 20;

inline constexpr size_t exl3_dp_default_max_strip_bytes(uint32_t device_id, size_t l2_cache_bytes) noexcept {
    if (!l2_cache_bytes) {
        if ((device_id & 0xFFE0u) == 0x64A0u || (device_id & 0xFFC0u) == 0xB080u) {
            return 4u << 20;  // Lunar Lake / Panther Lake iGPU conservative fallback (when NEO reports no L2)
        }
        switch (device_id) {
            case 0xE212: return 2u << 20;  // B50
            case 0xE20B: case 0xE20C: case 0xE211: return 9u << 20;  // B570/B580/B60
            default: return kExl3DpStripBytesMax;  // B65/B70 or unknown
        }
    }
    // Wave-filling strips are silicon-verified on the 24 MiB L2 workstation cards; smaller SKUs keep the
    // residency-conservative half-L2 cap until measured.
    if (l2_cache_bytes >= (22u << 20)) return kExl3DpStripBytesMax;
    return std::min(kExl3DpStripBytes, l2_cache_bytes / 2);
}
enum class Exl3DpPath { Legacy = 0, StripInt8 = 1, StripFp16 = 2, StripInt4 = 3 };

// Fewest prompt rows of a chunk for which a strip path beats the existing per-tile kernels. Measured on a B70, prefill wall
// time of one Qwen3.8-27B chunk, per-tile -> strips: INT8 263 -> 229 ms at 256 rows and 806 -> 432 ms at 1024; exact FP16
// 263 -> 597 ms at 256 rows, 806 -> 884 ms at 1024 and 1187 -> 1153 ms at 1536. A strip of exact FP16 weights is twice as
// wide in bytes, so few work-groups share each strip and short chunks cannot fill the GPU.
inline constexpr int kExl3DpMinRowsInt4 = 256;
inline constexpr int kExl3DpMinRowsInt8 = 256;
inline constexpr int kExl3DpMinRowsFp16 = 1536;
// INT8 on 16 Xe cores (Arc Pro B50, Muse Glimmer 30B EXL3 4.0 bpw): 120 rows 277 -> 303 ms, 146 rows 379 -> 344 ms,
// 172 rows 414 -> 356 ms. The per-tile kernels step up at every 128 rows, so the strips start right after the first step.
inline constexpr int kExl3DpMinRowsInt8Small = 129;
inline constexpr int exl3_dp_min_rows_i8(int cores) noexcept {
    return cores <= 16 ? kExl3DpMinRowsInt8Small : kExl3DpMinRowsInt8;
}

// Optimal 65536-state EXL3 MUL1 -> signed INT4 bridge constants (exact match with kernels/exl3_dense_prefill_l2.cl).
inline constexpr float kExl3I4ScaleF32    = 0.311207248f;
inline constexpr float kExl3I4ZeroBiasF32 = 0.150497086f;

inline const char* exl3_dp_path_name(Exl3DpPath p) noexcept {
    switch (p) {
        case Exl3DpPath::Legacy:    return "legacy";
        case Exl3DpPath::StripInt8: return "strip-int8";
        case Exl3DpPath::StripFp16: return "strip-fp16";
        case Exl3DpPath::StripInt4: return "strip-int4";
    }
    return "legacy";
}

// Opt-out for same-binary A/B control: XE_EXL3_DENSE_STRIP=0 keeps every projection on the per-tile decode kernels.
inline bool exl3_dp_parse_enable_env(const char* raw) {
    if (raw == nullptr || raw[0] == '\0' || raw[0] == '1') return true;
    if (raw[0] == '0') return false;
    throw std::runtime_error("Fail-closed: XE_EXL3_DENSE_STRIP must be 0 or 1 (got '" + std::string(raw) + "')");
}

// Opt-in 734 TOPS INT4xINT4 DPAS (K=64) L2-strip switch: XE_EXL3_DP_INT4=1, XE_PREFILL_W4A4=1,
// or XE_EXL3_PREFILL_DTYPE=int4 (--exl3-prefill-dtype int4 / --prefill-precision int4).
// Keeps default auto policy untouched (StripInt8/StripFp16) unless explicitly requested.
inline bool exl3_dp_parse_int4_env(const char* raw_dp_int4, const char* raw_prefill_dtype = nullptr,
                                   const char* raw_w4a4 = nullptr) {
    if (raw_dp_int4 != nullptr && raw_dp_int4[0] != '\0') {
        if (raw_dp_int4[0] == '1' && raw_dp_int4[1] == '\0') return true;
        if (raw_dp_int4[0] == '0' && raw_dp_int4[1] == '\0') return false;
        throw std::runtime_error("Fail-closed: XE_EXL3_DP_INT4 must be 0 or 1 (got '" + std::string(raw_dp_int4) + "')");
    }
    if (raw_w4a4 != nullptr && raw_w4a4[0] != '\0') {
        if (raw_w4a4[0] == '1' && raw_w4a4[1] == '\0') return true;
        if (raw_w4a4[0] == '0' && raw_w4a4[1] == '\0') return false;
        throw std::runtime_error("Fail-closed: XE_PREFILL_W4A4 must be 0 or 1 (got '" + std::string(raw_w4a4) + "')");
    }
    if (raw_prefill_dtype != nullptr && raw_prefill_dtype[0] != '\0') {
        std::string s(raw_prefill_dtype);
        for (char& ch : s) if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        if (s == "int4" || s == "i4") return true;
    }
    return false;
}

// W4A4 (s4xs4 K=64) quantization granularity:
//   G256: default — 4x pure-int32 DPAS/rescale + XMX/FPU overlap
//   G512: 8x pure-int32 DPAS/rescale (K % 512 == 0)
//   Row:  pure-int32 inner K-loop (0 rescales in K-loop)
//   G64:  legacy per-64 FP16-scale kernel (A/B rollback)
enum class Exl3I4Mode { G256 = 0, G512 = 1, Row = 2, G64 = 3 };
using Exl3DpI4Mode = Exl3I4Mode;

inline const char* exl3_dp_i4_mode_name(Exl3I4Mode m) noexcept {
    switch (m) {
        case Exl3I4Mode::G256: return "g256";
        case Exl3I4Mode::G512: return "g512";
        case Exl3I4Mode::Row:  return "row";
        case Exl3I4Mode::G64:  return "g64";
    }
    return "g256";
}

inline Exl3I4Mode exl3_dp_parse_int4_mode_env(const char* raw) {
    if (raw == nullptr || raw[0] == '\0') return Exl3I4Mode::G256;
    std::string s(raw);
    for (char& ch : s) if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    if (s == "g256" || s == "256" || s == "auto") return Exl3I4Mode::G256;
    if (s == "g512" || s == "512")                return Exl3I4Mode::G512;
    if (s == "row"  || s == "per_row")            return Exl3I4Mode::Row;
    if (s == "g64"  || s == "64")                 return Exl3I4Mode::G64;
    throw std::runtime_error("Fail-closed: XE_EXL3_I4_MODE / XE_EXL3_DP_INT4_MODE must be g256|g512|row|g64 (got '" + std::string(raw) + "')");
}

// Chooses how many 256-row-aligned slices to split a TP=2 row-parallel projection into for CCS/BCS P2P overlap.
// Returns 1 when overlap is disabled or unprofitable; otherwise 2 or 4 (always dividing M into multiples of 256 rows).
inline constexpr int exl3_dp_choose_tp_slices(int M, int req_slices = 0) noexcept {
    if (M < 512 || (M % 256) != 0) return 1;
    if (req_slices == 8) {
        if (M >= 2048 && (M % 2048) == 0) return 8;
        return (M >= 1024 && (M % 1024) == 0) ? 4 : ((M % 512) == 0 ? 2 : 1);
    }
    if (req_slices == 4) return (M >= 1024 && (M % 1024) == 0) ? 4 : ((M % 512) == 0 ? 2 : 1);
    if (req_slices == 2) return (M % 512) == 0 ? 2 : 1;
    if (req_slices == 1) return 1;
    // Auto: prefer S=4 (75% PCIe hidden; silicon-measured +11.5% vs +6.8% for S=2 on 2x B70 TP=2) when M % 1024 == 0.
    if (M >= 1024 && (M % 1024) == 0) return 4;
    return (M % 512) == 0 ? 2 : 1;
}

inline constexpr bool exl3_dp_shape_ok(int N, int K) noexcept {
    return N > 0 && K > 0 && N % kExl3DpStripAlign == 0 && K % 128 == 0;
}

// Picks the prefill path of one dense projection part (a decode batch never reaches this function).
//   Fp16 policy  -> exact FP16 strips for every bitrate (cos >= 0.99999 against the per-tile FP16 kernels).
//   Int8 policy  -> INT8 W8 x g128 A8 strips for bits2 <= 10, exact FP16 strips for bits2 >= 12.
//   Auto policy  -> auto_int8 selects INT8 for bits2 <= 10. kExl3DpAutoInt8 is true: the INT8 strip path passed the
//                   real-logit quality gate (Qwen3.8-27B 4.0 bpw, WT2 and code, KL mean 8.8e-4 / 1.3e-3 against the
//                   exact FP16 prefill, below the +2.0e-3 limit) and matches the existing INT8 kernels' numerics.
//   The lm_head, shapes that are not whole H128 groups and chunks shorter than the path's minimum rows stay on the
//   existing per-tile kernels (fail closed).
inline constexpr bool kExl3DpAutoInt8 = true;

inline constexpr int exl3_dp_min_rows(Exl3DpPath p) noexcept {
    if (p == Exl3DpPath::StripInt4) return kExl3DpMinRowsInt4;
    return p == Exl3DpPath::StripInt8 ? kExl3DpMinRowsInt8 : kExl3DpMinRowsFp16;
}

inline constexpr Exl3DpPath exl3_dp_choose(Exl3PrefillDtype policy, bool auto_int8, int bits2, int M, int N, int K,
                                           bool is_lm_head = false,
                                           int min_rows_i8 = kExl3DpMinRowsInt8) noexcept {
    if (is_lm_head || !exl3_dp_shape_ok(N, K) || !exl3_valid_bits2(bits2)) return Exl3DpPath::Legacy;
    const bool i8_ok = bits2 <= 10;
    Exl3DpPath path = Exl3DpPath::StripFp16;
    switch (policy) {
        case Exl3PrefillDtype::Fp16: break;
        case Exl3PrefillDtype::Int8: if (i8_ok) path = Exl3DpPath::StripInt8; break;
        case Exl3PrefillDtype::Int4: if (i8_ok) path = Exl3DpPath::StripInt4; break;
        case Exl3PrefillDtype::Auto: if (auto_int8 && i8_ok) path = Exl3DpPath::StripInt8; break;
    }
    const int min_rows = path == Exl3DpPath::StripInt8 ? min_rows_i8 : exl3_dp_min_rows(path);
    return M >= min_rows ? path : Exl3DpPath::Legacy;
}

// Opt-in selector unlocking StripInt4 (0.5 B/wt, 734 TOPS K=64 INT4xINT4 DPAS) while leaving Auto unchanged
// and honoring explicit Fp16 policy fail-closed.
inline constexpr Exl3DpPath exl3_dp_choose_opt(Exl3PrefillDtype policy, bool auto_int8, bool want_int4,
                                               int bits2, int M, int N, int K, bool is_lm_head = false,
                                               int min_rows_i8 = kExl3DpMinRowsInt8) noexcept {
    const bool use_i4 = want_int4 || policy == Exl3PrefillDtype::Int4;
    if (!use_i4 || policy == Exl3PrefillDtype::Fp16) {
        return exl3_dp_choose(policy, auto_int8, bits2, M, N, K, is_lm_head, min_rows_i8);
    }
    if (is_lm_head || !exl3_dp_shape_ok(N, K) || !exl3_valid_bits2(bits2)) return Exl3DpPath::Legacy;
    const Exl3DpPath path = (bits2 <= 10) ? Exl3DpPath::StripInt4 : Exl3DpPath::StripFp16;
    return M >= exl3_dp_min_rows(path) ? path : Exl3DpPath::Legacy;
}

inline constexpr size_t exl3_dp_bytes_per_weight(Exl3DpPath p) noexcept {
    return p == Exl3DpPath::StripInt8 ? 1 : 2;
}

// Exact L2-strip bytes per output column (K % 128 == 0): StripInt4 = K / 2 (0.5 B/wt, 2x L2 capacity vs INT8!).
inline constexpr size_t exl3_dp_bytes_per_col(int K, Exl3DpPath p) noexcept {
    if (p == Exl3DpPath::StripInt4) return static_cast<size_t>(K) / 2u;
    return static_cast<size_t>(K) * exl3_dp_bytes_per_weight(p);
}

struct Exl3DpStripPlan {
    int    strip_cols = 0;   // columns of every strip but the last (multiple of 128)
    int    num_strips = 0;
    size_t strip_bytes = 0;  // scratch bytes of the widest strip
    int    waves      = 0;   // GEMM waves over the whole projection (one 8x4 work-group fills one Xe core)
};

// Waves of one strip: wg_cols x wg_rows work-groups over `cores` Xe cores (one 8x4 work-group fills a core at 256 GRF).
// A partly filled wave costs as much as a full one.
inline constexpr int exl3_dp_strip_waves(int wg_cols, int wg_rows, int cores) noexcept {
    return (wg_cols * wg_rows + cores - 1) / cores;
}

// Strips of c groups of 128 columns (all but a possibly narrower last strip) that fit max_bytes. The width is the one
// with the fewest GEMM waves for M rows, and among those the fewest strips: on 32 cores a 2048-row chunk lands on multiples
// of 512 columns (4 work-group columns x 8 row tiles = 32 work-groups = exactly one wave). Requires exl3_dp_shape_ok(N, K).
inline constexpr Exl3DpStripPlan exl3_dp_plan_strips(int N, int K, Exl3DpPath path, int M = 2048, int cores = kExl3DpCores,
                                                     size_t max_bytes = kExl3DpStripBytesMax) noexcept {
    Exl3DpStripPlan plan;
    if (path == Exl3DpPath::Legacy || !exl3_dp_shape_ok(N, K) || M < 1 || cores < 1) return plan;
    const size_t per_col = exl3_dp_bytes_per_col(K, path);
    int groups = N / kExl3DpStripAlign;
    const int wg_rows = (M + kExl3DpWgTileM - 1) / kExl3DpWgTileM;
    // One H128 group is indivisible even if it exceeds the cache target.
    const int cap = static_cast<int>(std::clamp<size_t>(max_bytes / per_col / kExl3DpStripAlign, 1, groups));
    constexpr int kColsPerGroup = kExl3DpStripAlign / kExl3DpWgTileN;  // work-group columns per 128-column group (1)
    int best_c = cap, best_waves = 0, best_strips = 0;
    for (int c = cap; c >= 1; --c) {
        const int full = groups / c, rem = groups % c;
        const int waves = full * exl3_dp_strip_waves(c * kColsPerGroup, wg_rows, cores) +
                          (rem > 0 ? exl3_dp_strip_waves(rem * kColsPerGroup, wg_rows, cores) : 0);
        const int strips = full + (rem > 0 ? 1 : 0);
        if (c == cap || waves < best_waves || (waves == best_waves && strips < best_strips)) {
            best_c = c; best_waves = waves; best_strips = strips;
        }
    }
    plan.strip_cols  = best_c * kExl3DpStripAlign;
    plan.num_strips  = (groups + best_c - 1) / best_c;
    plan.strip_bytes = static_cast<size_t>(plan.strip_cols) * per_col;
    plan.waves       = best_waves;
    return plan;
}

// Scratch the strip engine needs per engine: the widest strip over both dtypes at the default cap.
inline constexpr size_t exl3_dp_scratch_bytes() noexcept { return kExl3DpStripBytesMax + 4096; }

// Index of a bitrate in the 6 INT8 strip kernels (b4, b5, b6, b7, b8, b10); -1 when INT8 strips do not exist for it.
inline constexpr int exl3_dp_i8_slot(int bits2) noexcept { return exl3_i8_bits2_index(bits2); }
inline constexpr int exl3_dp_f16_slot(int bits2) noexcept { return exl3_bits2_index(bits2); }

}  // namespace xe2
