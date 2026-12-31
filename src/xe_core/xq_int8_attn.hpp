// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// XQ-I8: exact-integer shared-KV attention over a raw INT8 KV cache (CPU model of kernels/qwen4_ops.cl
// qwen4_qsa_xq_i8_{q_digits,max,attn,finalize}; Moonshot M4).
//
// Multi-plane s8 x s8 Q.K (no K dequantization)
//   Per (row, head) take e = frexp exponent of max|q| (max|q| < 2^e) and T_d = rint(q_d * 2^(F - e)) with
//   F = 8 * planes - 2, so |T_d| <= 2^F. Every such T splits exactly into signed base-256 digits
//       T = sum_p 256^(planes-1-p) * d_p,   d_0 in [-64, 64],  d_p in [-128, 127] for p > 0
//   and with int8 K, sum_d T_d K_d = sum_p 256^(planes-1-p) * D_p, D_p = sum_d d_p,d K_d (exact int32 s8 x s8 DPAS
//   sums), recombined exactly in int64. The score is ldexp(float_rte(int64 sum), e - F) * (k_scale * scale).
//   q_d is represented exactly iff |q_d| >= 2^(e - F + 7) (8 significant bits): 3 planes (F = 22) cover a 2^14 range
//   below max|q|, 4 planes (F = 30) a 2^22 range (any realistic Q row, including extreme outlier channels). Smaller
//   elements carry an absolute error <= 2^(e - F - 1). The int64 sum is exact, so the only roundings are the
//   int64 -> FP32 conversion and two FP32 multiplies (the scalar FP32 FMA chain rounds 256 times, and loses all
//   relative accuracy under cancellation).
//
// Multi-plane P'.V (no V dequantization) and bit invariance
//   Pass 1 takes, per row, the score max m and u = max_t(s_t * log2e + log2(v_scale_t)) (both exact, order-free
//   maxima). Pass 2 forms p = exp2((s - m) * log2e) <= 1 and P' = p * v_scale, bounded by 2^(u - m * log2e); the row
//   exponent ev = floor(u - m * log2e) + 2 leaves a 2x margin over that bound, t = rint(P' * 2^(F - ev)) is clamped
//   to [0, 2^F] and split into digits, P'.V accumulates as exact int32 DPAS planes and sum(p) as exact int64 of
//   rint(p * 2^30). Every quantity is a function of (row, token) alone and every sum is an exact integer, so the BF16
//   output does not depend on M, on which other rows share the KV tile, on tile order or on the split count.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace xe2::core {

inline constexpr int kXqHeadDim = 256;  // QSA head dim served by the kernels
inline constexpr int kXqStepTokens = 32;
inline constexpr int kXqMaxPlanes = 4;
inline constexpr int kXqQPlanes = 3;    // shipped 3-plane kernel configuration
inline constexpr int kXqPPlanes = 3;
inline constexpr int kXqLBits = 30;     // sum(p) fixed point: rint(p * 2^30), p <= 1
inline constexpr float kXqLog2e = 1.4426950408889634f;

inline constexpr int xq_fx_bits(int planes) noexcept { return 8 * planes - 2; }

inline float xq_bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Round-to-nearest-even FP32 -> BF16 (intel_convert_bfloat16_as_ushort semantics for finite values).
inline uint16_t xq_f32_to_bf16(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)((u >> 16) | ((u & 0xffffu) ? 0x40u : 0u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// Exact signed base-256 split of |t| <= 2^(8 * planes - 2); d[0] is the most significant digit (same integer ops
// as xq_split in the kernel: division, not >>, so negative t stays portable).
inline void xq_split(int t, int planes, int* d) noexcept {
    for (int p = planes - 1; p > 0; --p) {
        const int lo = ((t + 128) & 255) - 128;
        d[p] = lo;
        t = (t - lo) / 256;
    }
    d[0] = t;
}

inline int xq_frexp_exp(float x) noexcept {
    int e = 0;
    (void)std::frexp(x, &e);
    return e;
}

// rint(x * 2^k) as int (every call site bounds the result by 2^30).
inline int xq_fixed(float x, int k) noexcept { return (int)std::nearbyint(std::ldexp(x, k)); }

// Quantize a single Q element to a clamped signed fixed-point integer in [-2^F, 2^F], matching
// kernels/qwen4_ops.cl qwen4_qsa_xq_i8_q_digits: clamp((int)rint(ldexp(x, F - e)), -(1 << F), 1 << F).
inline int xq_quant_clamp(float x, int e, int planes = kXqQPlanes) noexcept {
    const int F = xq_fx_bits(planes);
    const int lim = 1 << F;
    const float r = std::nearbyint(std::ldexp(x, F - e));
    if (!std::isfinite(r)) return (r > 0.0f) ? lim : (r < 0.0f ? -lim : 0);
    if (r <= (float)(-lim)) return -lim;
    if (r >= (float)lim) return lim;
    return std::clamp((int)r, -lim, lim);
}

struct XqQPlanes {
    int planes = kXqQPlanes;
    int e = 0;
    std::vector<int8_t> d;  // [planes, D], plane 0 most significant
};

inline XqQPlanes xq_q_digits(const uint16_t* q_bf16, int D, int planes = kXqQPlanes) {
    XqQPlanes out;
    out.planes = planes;
    out.d.assign((size_t)planes * D, 0);
    float amax = 0.0f;
    for (int i = 0; i < D; ++i) amax = std::fmax(amax, std::fabs(xq_bf16_to_f32(q_bf16[i])));
    out.e = xq_frexp_exp(amax);
    for (int i = 0; i < D; ++i) {
        int g[kXqMaxPlanes];
        xq_split(xq_quant_clamp(xq_bf16_to_f32(q_bf16[i]), out.e, planes), planes, g);
        for (int p = 0; p < planes; ++p) out.d[(size_t)p * D + i] = (int8_t)g[p];
    }
    return out;
}

// Exact sum_d T_d K_d from the digit planes (int32 per plane, as the DPAS accumulates), recombined in int64.
inline int64_t xq_dot_planes(const XqQPlanes& q, const int8_t* k, int D) noexcept {
    int64_t s = 0;
    for (int p = 0; p < q.planes; ++p) {
        int32_t acc = 0;  // |acc| <= D * 128 * 128 = 2^22 at D = 256
        for (int i = 0; i < D; ++i) acc += (int32_t)q.d[(size_t)p * D + i] * (int32_t)k[i];
        s = s * 256 + acc;
    }
    return s;
}

inline float xq_score(const XqQPlanes& q, const int8_t* k, int D, float k_scale, float scale) {
    const float s = (float)xq_dot_planes(q, k, D);  // int64 -> FP32, round to nearest even
    return std::ldexp(s, q.e - xq_fx_bits(q.planes)) * (k_scale * scale);
}

// ------------------------------------------------------------------------------------------------------------------
// Faithful model of one query row through pass 1 / pass 2 / finalize for an arbitrary token stream.
//
// `stream` is the union token order the work-group visits (the row's own tokens interleaved with tokens that only
// other rows selected); `mine[i]` says whether stream[i] is attended by this row. The stream is cut into 32-token
// steps; steps are split into `splits` contiguous ranges (s_per = ceil(steps / splits)), each with its own pass-1
// maxima per 16-token sub-tile and its own pass-2 integer partials, exactly like the kernel grid. `exp2_fn` and
// `log2_fn` stand in for native_exp2 / native_log2 (any deterministic elementwise function keeps the invariance).
// ------------------------------------------------------------------------------------------------------------------
struct XqKv {
    int D = kXqHeadDim;
    std::vector<int8_t> k, v;       // [tokens, D]
    std::vector<float> ks, vs;      // [tokens]
};

struct XqRowCfg {
    int splits = 16;
    int p_planes = kXqPPlanes;
    float scale = 0.0625f;
};

template <class Exp2, class Log2>
std::vector<uint16_t> xq_attend_row(const XqQPlanes& q, const XqKv& kv, const std::vector<int>& stream,
                                    const std::vector<uint8_t>& mine, const XqRowCfg& cfg, Exp2&& exp2_fn,
                                    Log2&& log2_fn, std::vector<float>* out_f32 = nullptr) {
    const int D = kv.D;
    const int splits = cfg.splits;
    const int fp = xq_fx_bits(cfg.p_planes);
    const int n_steps = (int)((stream.size() + kXqStepTokens - 1) / kXqStepTokens);
    const int s_per = (n_steps + splits - 1) / splits;
    auto score_of = [&](int tok) { return xq_score(q, &kv.k[(size_t)tok * D], D, kv.ks[tok], cfg.scale); };
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    // Pass 1: per (split, sub-tile) maxima of s and of s * log2e + log2(v_scale).
    std::vector<float> smax((size_t)splits * 2, kNegInf), umax((size_t)splits * 2, kNegInf);
    for (int sid = 0; sid < splits; ++sid) {
        const int i_beg = sid * s_per, i_end = std::min(i_beg + s_per, n_steps);
        for (int i = i_beg; i < i_end; ++i) {
            for (int s = 0; s < kXqStepTokens; ++s) {
                const size_t idx = (size_t)i * kXqStepTokens + s;
                if (idx >= stream.size() || !mine[idx]) continue;
                const int tok = stream[idx];
                const float sc = score_of(tok);
                float& m = smax[(size_t)sid * 2 + (s >> 4)];
                float& u = umax[(size_t)sid * 2 + (s >> 4)];
                m = std::fmax(m, sc);
                u = std::fmax(u, sc * kXqLog2e + log2_fn(kv.vs[tok]));
            }
        }
    }
    float m = kNegInf, u = kNegInf;
    for (float x : smax) m = std::fmax(m, x);
    for (float x : umax) u = std::fmax(u, x);
    const int ev = (std::isfinite(u) && std::isfinite(m)) ? (int)std::floor(u - m * kXqLog2e) + 2 : 0;
    // Pass 2: exact integer partials per split.
    std::vector<int64_t> T((size_t)D, 0);
    int64_t L = 0;
    for (int sid = 0; sid < splits; ++sid) {
        std::vector<int32_t> c((size_t)kXqMaxPlanes * D, 0);  // int32 DPAS accumulators of this split
        int64_t lsplit = 0;
        const int i_beg = sid * s_per, i_end = std::min(i_beg + s_per, n_steps);
        for (int i = i_beg; i < i_end; ++i) {
            for (int s = 0; s < kXqStepTokens; ++s) {
                const size_t idx = (size_t)i * kXqStepTokens + s;
                if (idx >= stream.size() || !mine[idx]) continue;
                const int tok = stream[idx];
                const float p = exp2_fn((score_of(tok) - m) * kXqLog2e);
                lsplit += (int64_t)xq_fixed(p, kXqLBits);
                const int t = std::clamp(xq_fixed(p * kv.vs[tok], fp - ev), 0, 1 << fp);
                int g[kXqMaxPlanes];
                xq_split(t, cfg.p_planes, g);
                const int8_t* vr = &kv.v[(size_t)tok * D];
                for (int pl = 0; pl < cfg.p_planes; ++pl)
                    for (int dd = 0; dd < D; ++dd) c[(size_t)pl * D + dd] += g[pl] * (int32_t)vr[dd];
            }
        }
        for (int dd = 0; dd < D; ++dd) {
            int64_t acc = 0;
            for (int pl = 0; pl < cfg.p_planes; ++pl) acc = acc * 256 + c[(size_t)pl * D + dd];
            T[dd] += acc;
        }
        L += lsplit;
    }
    // Finalize.
    std::vector<uint16_t> out((size_t)D);
    if (out_f32) out_f32->assign((size_t)D, 0.0f);
    for (int dd = 0; dd < D; ++dd) {
        const float o = (L > 0) ? std::ldexp((float)T[dd], ev - fp) / std::ldexp((float)L, -kXqLBits) : 0.0f;
        out[dd] = xq_f32_to_bf16(o);
        if (out_f32) (*out_f32)[dd] = o;
    }
    return out;
}

// Shared-KV verify minimum-row dispatch gate (used by Qwen4Engine::launch_qsa_shared_verify and CPU tests).
// Every format requires M >= 2, so M=1 stays on the per-row kernels. Int8Xq is also off by default: it is M-invariant
// in itself, but the serial, multi-slot and zero-copy INT8 paths run per-row FP32 kernels that round differently, so a
// mix of the two breaks greedy spec-vs-serial parity.
enum class QsaSharedVerifyFormat : uint8_t {
    Bf16 = 0,
    Int8Xq = 1,
    Int4 = 2,
    Manifold = 3,
    K8V4 = 4,
};

struct QsaSharedVerifyGate {
    bool shared_kv_enabled = true;  // !XE_DISABLE_SHARED_KV_VERIFY && !XE_NO_QSA_SPARSE_XMX
    bool xq_i8_enabled = false;     // XE_DISABLE_3PLANE_INT8_ATTN=0 opts in
    int min_m_override = 0;         // 0 = auto (2 for every format); >= 1 overrides
};

inline constexpr int qsa_shared_verify_min_m(QsaSharedVerifyFormat fmt, int min_m_override = 0) noexcept {
    (void)fmt;
    if (min_m_override >= 1) return min_m_override;
    return 2; // Pro B70 silicon: M=1 stays on fast per-row kernel (0.49x-0.74x in XQ-I8); M>=2 wins up to 2.00x
}

inline constexpr bool qsa_shared_verify_allows(QsaSharedVerifyFormat fmt, int n, int max_batch,
                                               const QsaSharedVerifyGate& gate) noexcept {
    if (!gate.shared_kv_enabled || n < 1 || n > max_batch) return false;
    if (fmt == QsaSharedVerifyFormat::Int8Xq && !gate.xq_i8_enabled) return false;
    return n >= qsa_shared_verify_min_m(fmt, gate.min_m_override);
}

}  // namespace xe2::core
