// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Provably lossless two-stage certified lm_head (CPU reference + packer).
//
// For a BF16 head weight row w_v in R^D and post-final-RMSNorm activation x:
//   w_hat_v = INT6-g128 quantization of w_v  (symmetric range -31..31, biased code u = q + 32 in 1..63)
//   r_v     = w_v - w_hat_v,  eps_v >= ||r_v||_2 plus analytic FP32 accumulation/sqrt margins
// Then for the exact BF16 GPU GEMV logit fl(x.W) and the certified coarse logit fl(x.W_hat):
//   |fl(x.W) - fl(x.W_hat)| <= ||x||_2 * eps_v.
// Stage 1 computes [lb_v, ub_v] = shat_v +/- B_v for every row with directed rounding;
// tau is the K-th largest lb.  Every true top-K row satisfies ub_v >= tau, so rescoring
// only S = {v : ub_v >= tau} with the exact BF16 dot product is bit-identical to the full
// BF16 head for all top-K candidates (ndiff = 0).  If |S| / V exceeds the fail-closed
// threshold, x is non-finite/zero-norm, n_surv <= 0, or the caller needs the full softmax
// distribution or a pre-logit mask/penalty/bias, the step falls back to the full head.
//
// The packed layout matches kernels/xe_certified_lm_head.cl exactly:
//   per row, per 128-weight group:
//     16 lanes x 8 weights, each weight biased 6-bit unsigned (u = q + 32, 1..63;
//     q in -31..31 symmetric INT6, u == 0 is never written, decode tolerates -32)
//     packed as three ushort words per lane, laid out [word=0..2][lane=0..15]
//     so each SIMD16 lane load is coalesced across the subgroup.
//   scales: BF16 per group (2 bytes / 128 weights).
//   eps_row: one certified FP32 radius per row.
// Zero dynamic allocations on the per-step hot path (reuse a prepared workspace).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace xe2::core {

inline constexpr int kCertLmHeadGroupSize = 128;
inline constexpr int kCertLmHeadLaneGroup = 8;
inline constexpr int kCertLmHeadInt6Bits = 6;
inline constexpr int kCertLmHeadInt6Max = 31;
inline constexpr int kCertLmHeadWordsPerLane = 3;
inline constexpr int kCertLmHeadMaxSurvivorK = 64;
inline constexpr float kCertLmHeadMaxSurvivorFraction = 0.12f;
// 2^-24: FP32 unit roundoff for the Higham gamma_H accumulation radius.
inline constexpr double kCertLmHeadUnitRoundoff = 5.960464477539063e-08;

inline float cert_bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t cert_f32_to_bf16_rn(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

inline bool certified_lm_head_supported(int hidden) noexcept {
    return hidden > 0 && (hidden % kCertLmHeadGroupSize) == 0;
}

// Higham gamma_n = n*u / (1 - n*u): relative error bound of an n-term FP32
// FMA/sum reduction (and conservative for the lane/tree reduction orders).
inline double cert_fp32_gamma(int n) noexcept {
    const double nu = static_cast<double>(n) * kCertLmHeadUnitRoundoff;
    return (nu <= 0.0 || nu >= 0.5) ? 0.5 : nu / (1.0 - nu);
}

// Round a non-negative double UP to the next representable FP32 value (directed rounding).
inline float cert_round_up_f32(double v) noexcept {
    if (std::isnan(v)) return std::numeric_limits<float>::quiet_NaN();
    if (v == 0.0) return 0.0f;
    if (v < 0.0) return -cert_round_up_f32(-v);
    if (!std::isfinite(v) || v >= static_cast<double>(std::numeric_limits<float>::max())) {
        return std::numeric_limits<float>::infinity();
    }
    float f = static_cast<float>(v);
    if (static_cast<double>(f) < v) f = std::nextafter(f, std::numeric_limits<float>::infinity());
    return std::isfinite(f) ? f : std::numeric_limits<float>::infinity();
}

// Load-time quantization result. Vectors are sized once; no hot-path allocations.
struct CertifiedLmHeadPack {
    int vocab = 0;
    int hidden = 0;
    int groups = 0;
    std::vector<uint16_t> packed_w; // [vocab, groups, 3, 16]
    std::vector<uint16_t> scales;   // [vocab, groups] BF16
    std::vector<float> eps_row;     // [vocab] certified FP32 row radius (residual + FP32 GEMV margins)
};

inline constexpr size_t cert_packed_words_per_row(int groups) noexcept {
    return static_cast<size_t>(groups) * 48u;
}

inline size_t cert_packed_bytes(const CertifiedLmHeadPack& p) noexcept {
    return p.packed_w.size() * sizeof(uint16_t) + p.scales.size() * sizeof(uint16_t) +
           p.eps_row.size() * sizeof(float);
}

// Pack one BF16 row.  Returns the exact residual L2 norm in double for tests and diagnostics.
inline double cert_quantize_row(const uint16_t* w_bf16, int hidden, uint16_t* packed_row,
                                uint16_t* scales_row, float* eps_out,
                                double* what_norm_out = nullptr) noexcept {
    const int groups = hidden / kCertLmHeadGroupSize;
    double residual_sq = 0.0;
    double what_sq = 0.0;
    double w_sq = 0.0;
    for (int g = 0; g < groups; ++g) {
        const int base = g * kCertLmHeadGroupSize;
        float wf[kCertLmHeadGroupSize];
        float amax = 0.0f;
        for (int i = 0; i < kCertLmHeadGroupSize; ++i) {
            wf[i] = cert_bf16_to_f32(w_bf16[base + i]);
            w_sq += static_cast<double>(wf[i]) * static_cast<double>(wf[i]);
            const float a = std::fabs(wf[i]);
            if (a > amax) amax = a;
        }
        const float raw_scale = amax / static_cast<float>(kCertLmHeadInt6Max);
        const uint16_t scale_bits = cert_f32_to_bf16_rn(raw_scale);
        const float scale = cert_bf16_to_f32(scale_bits);
        scales_row[g] = scale_bits;
        int q[kCertLmHeadGroupSize];
        for (int i = 0; i < kCertLmHeadGroupSize; ++i) {
            int qi = 0;
            if (scale > 0.0f) {
                const float v = wf[i] / scale;
                const float r = std::nearbyintf(v);
                const int ri = static_cast<int>(std::max(-static_cast<float>(kCertLmHeadInt6Max),
                                                         std::min(static_cast<float>(kCertLmHeadInt6Max), r)));
                qi = ri;
            }
            q[i] = qi;
            const float what = static_cast<float>(qi) * scale;
            const double r = static_cast<double>(wf[i]) - static_cast<double>(what);
            residual_sq += r * r;
            what_sq += static_cast<double>(what) * static_cast<double>(what);
        }
        // Lane l owns coordinates l*8 .. l*8+7 inside the 128-weight group.
        uint16_t* grp = packed_row + static_cast<size_t>(g) * 48u;
        for (int lane = 0; lane < 16; ++lane) {
            uint64_t bits = 0;
            for (int j = 0; j < 8; ++j) {
                const int u = q[lane * 8 + j] + 32; // biased unsigned 6-bit (1..63, never 0)
                bits |= (static_cast<uint64_t>(static_cast<uint32_t>(u) & 63u)) << (6 * j);
            }
            grp[lane] = static_cast<uint16_t>(bits & 0xFFFFu);
            grp[16 + lane] = static_cast<uint16_t>((bits >> 16) & 0xFFFFu);
            grp[32 + lane] = static_cast<uint16_t>((bits >> 32) & 0xFFFFu);
        }
    }
    const double residual_l2 = std::sqrt(residual_sq);
    const double what_l2 = std::sqrt(what_sq);
    const double w_l2 = std::sqrt(w_sq);
    if (what_norm_out) *what_norm_out = what_l2;
    // Sound FP32 certificate radius:
    //  - residual_l2 =\|\|W - W_hat\|\|_2 (exact quantization residual)
    //  - gamma_H * (||W||_2 + ||W_hat||_2) covers BOTH BF16 x.W and coarse x.W_hat GPU
    //    accumulation errors (Higham's |fl(a.b) - a.b| <= gamma_H ||a|| ||b||).
    //  - 1 / (1 - gamma_H - u) covers the FP32 sum-of-squares + sqrt rounding in ||x||_2,
    //    where the kernel computes normx from a rounded FP32 reduction.
    const double gamma = cert_fp32_gamma(hidden);
    const double norm_rel = std::min(0.5, gamma + kCertLmHeadUnitRoundoff);
    const double rho = residual_l2 + gamma * (w_l2 + what_l2);
    const double rho_total = rho / (1.0 - norm_rel);
    const double up = std::nextafter(rho_total, std::numeric_limits<double>::infinity());
    float eps = cert_round_up_f32(up);
    if (!std::isfinite(eps)) eps = std::numeric_limits<float>::infinity();
    *eps_out = eps;
    return residual_l2;
}

inline CertifiedLmHeadPack pack_certified_lm_head(const uint16_t* w_bf16, int vocab, int hidden) {
    if (!w_bf16 || vocab <= 0 || !certified_lm_head_supported(hidden)) {
        return {};
    }
    CertifiedLmHeadPack pack;
    pack.vocab = vocab;
    pack.hidden = hidden;
    pack.groups = hidden / kCertLmHeadGroupSize;
    const size_t words_per_row = cert_packed_words_per_row(pack.groups);
    pack.packed_w.resize(static_cast<size_t>(vocab) * words_per_row);
    pack.scales.resize(static_cast<size_t>(vocab) * static_cast<size_t>(pack.groups));
    pack.eps_row.resize(static_cast<size_t>(vocab));
    for (int v = 0; v < vocab; ++v) {
        cert_quantize_row(w_bf16 + static_cast<size_t>(v) * hidden, hidden,
                          pack.packed_w.data() + static_cast<size_t>(v) * words_per_row,
                          pack.scales.data() + static_cast<size_t>(v) * pack.groups,
                          &pack.eps_row[static_cast<size_t>(v)]);
    }
    return pack;
}

// Reconstruct one packed row in FP32 (test/reference helper).
inline void cert_dequant_row(const CertifiedLmHeadPack& pack, int row, float* out) noexcept {
    const int groups = pack.groups;
    const uint16_t* packed_row = pack.packed_w.data() + static_cast<size_t>(row) * cert_packed_words_per_row(groups);
    const uint16_t* scales_row = pack.scales.data() + static_cast<size_t>(row) * groups;
    for (int g = 0; g < groups; ++g) {
        const float scale = cert_bf16_to_f32(scales_row[g]);
        const uint16_t* grp = packed_row + static_cast<size_t>(g) * 48u;
        for (int lane = 0; lane < 16; ++lane) {
            const uint64_t bits = static_cast<uint64_t>(grp[lane]) |
                                  (static_cast<uint64_t>(grp[16 + lane]) << 16) |
                                  (static_cast<uint64_t>(grp[32 + lane]) << 32);
            for (int j = 0; j < 8; ++j) {
                const int q = static_cast<int>((bits >> (6 * j)) & 63u) - 32;
                out[g * kCertLmHeadGroupSize + lane * 8 + j] = static_cast<float>(q) * scale;
            }
        }
    }
}

// Canonical CPU BF16 dot product.  Mirrors the 16-lane SIMD16 accumulation order of
// lm_head_bf16_gemv_softcap / xe_lmhead_rescore_bf16_sparse (lane owns chunks c = lane,
// lane + 16, ...; each chunk is 8 BF16 weights, accumulated in order j = 0..7).
inline float bf16_dot_row_ref(const uint16_t* wrow, const uint16_t* x, int hidden) noexcept {
    const int chunks = hidden >> 3;
    float lane_acc[16];
    for (int k = 0; k < 16; ++k) lane_acc[k] = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        const int lane = c & 15;
        float s = lane_acc[lane];
        const uint16_t* wp = wrow + static_cast<size_t>(c) * 8u;
        const uint16_t* xp = x + static_cast<size_t>(c) * 8u;
        for (int j = 0; j < 8; ++j) {
            s = std::fma(cert_bf16_to_f32(xp[j]), cert_bf16_to_f32(wp[j]), s);
        }
        lane_acc[lane] = s;
    }
    float sum = 0.0f;
    for (int k = 0; k < 16; ++k) sum += lane_acc[k];
    return sum;
}

inline void bf16_lm_head_logits_ref(const uint16_t* w_bf16, const uint16_t* x, int vocab,
                                    int hidden, float* out_logits) noexcept {
    for (int v = 0; v < vocab; ++v) {
        out_logits[v] = bf16_dot_row_ref(w_bf16 + static_cast<size_t>(v) * hidden, x, hidden);
    }
}

// Cert interval from a coarse score, GPU-reduced ||x||, and row radius (mirrors the OpenCL
// kernel exactly, with directed nextafter rounding on bound/lb/ub and NaN/zero-norm fail-closed).
inline void cert_bound_interval(float shat, float normx, float eps, float& lb, float& ub) noexcept {
    const float prod = normx * eps;
    const float bound = std::isfinite(prod) ? std::nextafter(prod, std::numeric_limits<float>::infinity())
                                            : std::numeric_limits<float>::infinity();
    if (!std::isfinite(shat) || !std::isfinite(normx) || normx == 0.0f || !std::isfinite(eps) ||
        !std::isfinite(bound)) {
        lb = -std::numeric_limits<float>::infinity();
        ub = std::numeric_limits<float>::infinity();
        return;
    }
    lb = std::nextafter(shat - bound, -std::numeric_limits<float>::infinity());
    ub = std::nextafter(shat + bound, std::numeric_limits<float>::infinity());
}

struct CertifiedLmHeadTelemetry {
    int vocab_rows = 0;
    int threshold_k = 1;
    int survivor_count = 0;
    double survivor_fraction = 0.0;
    float tau_lb = -std::numeric_limits<float>::infinity();
    uint64_t certified_steps = 0;
    uint64_t fallback_count = 0;
    bool fell_back_full = false;
    bool certified_exact = true; // the interval certificate included every top-K row
};

struct CertifiedLmHeadWorkspace {
    std::vector<float> shat;
    std::vector<float> lb;
    std::vector<float> ub;
    std::vector<int> survivors;
    std::vector<float> order_scratch; // K-th largest selection scratch
    uint64_t certified_steps = 0;
    uint64_t fallback_count = 0;

    void prepare(int vocab) {
        shat.resize(static_cast<size_t>(vocab));
        lb.resize(static_cast<size_t>(vocab));
        ub.resize(static_cast<size_t>(vocab));
        order_scratch.resize(static_cast<size_t>(vocab));
        survivors.clear();
        survivors.reserve(static_cast<size_t>(vocab));
    }
    bool ready(int vocab) const noexcept {
        return static_cast<int>(lb.size()) >= vocab && static_cast<int>(ub.size()) >= vocab &&
               static_cast<int>(order_scratch.size()) >= vocab &&
               survivors.capacity() >= static_cast<size_t>(vocab);
    }
};

// Fail-closed sampling predicate: certified 2-stage lm_head is skipped BEFORE stage 1
// (full BF16 head instead) whenever the request needs the full distribution or any
// pre-logit mask/penalty/bias that could promote a token outside the unmasked top-K.
struct CertifiedSamplingRequest {
    bool has_grammar = false;
    bool has_penalties = false; // repetition / presence / frequency history penalties
    bool has_logit_bias = false;
    bool has_suppressed_token = false; // server hard veto treated as a pre-logit mask
    bool wants_logprobs = false;
    float min_p = 0.0f;
    float top_p = 1.0f;
    float temperature = 0.0f;
    int top_k = 0;
    bool uses_gumbel_max = false;
    bool coupled_gumbel = false;
    bool requires_full_logits = false;
};

inline bool sampling_needs_full_distribution(const CertifiedSamplingRequest& s) noexcept {
    if (s.has_grammar || s.has_penalties || s.has_logit_bias || s.has_suppressed_token ||
        s.wants_logprobs || s.requires_full_logits || s.uses_gumbel_max || s.coupled_gumbel) {
        return true;
    }
    if (s.min_p > 0.0f) return true;
    if (s.top_p < 1.0f) return true;
    if (s.temperature > 0.0f) {
        if (s.top_k <= 0 || s.top_k > kCertLmHeadMaxSurvivorK) return true;
    }
    return false;
}

// Exact Stage-1 threshold K for a request that passed sampling_needs_full_distribution:
// 1 for greedy (T == 0) or top_k == 1, top_k (bounded 2..64) for bounded temperature
// sampling; 0 means certified must not run.
inline int certified_tau_k_for_request(const CertifiedSamplingRequest& s) noexcept {
    if (sampling_needs_full_distribution(s)) return 0;
    if (s.temperature <= 0.0f) return 1;
    return std::clamp(s.top_k, 1, kCertLmHeadMaxSurvivorK);
}

inline bool certified_survivor_within_limit(int survivor_count, int vocab,
                                            float max_fraction = kCertLmHeadMaxSurvivorFraction) noexcept {
    if (vocab <= 0 || survivor_count <= 0 || survivor_count > vocab) return false;
    return static_cast<double>(survivor_count) <=
           static_cast<double>(vocab) * static_cast<double>(max_fraction) + 1e-9;
}

// Stage 1 (CPU reference): GPU-like FP32 coarse scores + directed interval bounds, then
// compact survivors with tau = K-th largest lower bound (K in 1..64).  Fails closed on
// non-finite/zero-norm x, n_surv <= 0, or survivor fraction > max_fraction; the caller then
// rescores the full BF16 head (exact parity with the OpenCL path).
inline CertifiedLmHeadTelemetry certified_bounds_and_survivors(
    const CertifiedLmHeadPack& pack, const uint16_t* x_bf16, int threshold_k,
    CertifiedLmHeadWorkspace& ws,
    float max_fraction = kCertLmHeadMaxSurvivorFraction) {
    CertifiedLmHeadTelemetry t;
    const int V = pack.vocab;
    const int H = pack.hidden;
    t.vocab_rows = V;
    t.threshold_k = std::max(1, std::min(kCertLmHeadMaxSurvivorK, threshold_k));
    if (V <= 0 || !ws.ready(V) || !certified_lm_head_supported(H)) {
        t.certified_exact = false;
        return t;
    }
    // Fail closed before any bounds work when x holds NaN/Inf or has zero L2 norm.
    bool x_bad = false;
    double nx2_d = 0.0;
    for (int i = 0; i < H; ++i) {
        const float xi = cert_bf16_to_f32(x_bf16[i]);
        if (!std::isfinite(xi)) x_bad = true;
        nx2_d += static_cast<double>(xi) * static_cast<double>(xi);
    }
    if (x_bad || !(nx2_d > 0.0)) {
        t.fell_back_full = true;
        t.certified_exact = false;
        t.survivor_count = 0;
        ++ws.fallback_count;
        ++ws.certified_steps;
        t.fallback_count = ws.fallback_count;
        t.certified_steps = ws.certified_steps;
        ws.survivors.clear();
        return t;
    }
    const int groups = pack.groups;
    // Mirror the OpenCL kernel's FP32 norm reduction: lane l accumulates x*x with fma
    // over its own 8-element chunks across groups, then lanes reduce to nx2 and sqrt.
    float lane_nx2[16];
    for (int lane = 0; lane < 16; ++lane) lane_nx2[lane] = 0.0f;
    for (int g = 0; g < groups; ++g) {
        for (int lane = 0; lane < 16; ++lane) {
            const int xb = g * kCertLmHeadGroupSize + lane * 8;
            for (int j = 0; j < 8; ++j) {
                const float xf = cert_bf16_to_f32(x_bf16[xb + j]);
                lane_nx2[lane] = std::fma(xf, xf, lane_nx2[lane]);
            }
        }
    }
    float nx2 = 0.0f;
    for (int lane = 0; lane < 16; ++lane) nx2 += lane_nx2[lane];
    const float normx = std::sqrt(nx2);
    if (!std::isfinite(normx) || normx == 0.0f) {
        t.fell_back_full = true;
        t.certified_exact = false;
        t.survivor_count = 0;
        ++ws.fallback_count;
        ++ws.certified_steps;
        t.fallback_count = ws.fallback_count;
        t.certified_steps = ws.certified_steps;
        ws.survivors.clear();
        return t;
    }
    // Coarse scores mirroring xe_lmhead_int6_bounds_bf16: per lane, d = fma(q, x) over j=0..7,
    // then lane_acc = fma(d, scale, lane_acc); lanes sum (sub_group_reduce_add) to shat.
    for (int v = 0; v < V; ++v) {
        const uint16_t* packed_row = pack.packed_w.data() + static_cast<size_t>(v) * cert_packed_words_per_row(groups);
        const uint16_t* scales_row = pack.scales.data() + static_cast<size_t>(v) * groups;
        float lane_acc[16];
        for (int lane = 0; lane < 16; ++lane) lane_acc[lane] = 0.0f;
        for (int g = 0; g < groups; ++g) {
            const float scale = cert_bf16_to_f32(scales_row[g]);
            const uint16_t* grp = packed_row + static_cast<size_t>(g) * 48u;
            for (int lane = 0; lane < 16; ++lane) {
                const uint64_t bits = static_cast<uint64_t>(grp[lane]) |
                                      (static_cast<uint64_t>(grp[16 + lane]) << 16) |
                                      (static_cast<uint64_t>(grp[32 + lane]) << 32);
                const int base = g * kCertLmHeadGroupSize + lane * 8;
                float d = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    const int q = static_cast<int>((bits >> (6 * j)) & 63u) - 32;
                    const float xf = cert_bf16_to_f32(x_bf16[base + j]);
                    d = std::fma(static_cast<float>(q), xf, d);
                }
                lane_acc[lane] = std::fma(d, scale, lane_acc[lane]);
            }
        }
        float shat = 0.0f;
        for (int lane = 0; lane < 16; ++lane) shat += lane_acc[lane];
        float lb = 0.0f, ub = 0.0f;
        cert_bound_interval(shat, normx, pack.eps_row[static_cast<size_t>(v)], lb, ub);
        ws.shat[static_cast<size_t>(v)] = shat;
        ws.lb[static_cast<size_t>(v)] = lb;
        ws.ub[static_cast<size_t>(v)] = ub;
    }
    // tau = K-th largest lower bound (deterministic nth_element on a copy).
    std::memcpy(ws.order_scratch.data(), ws.lb.data(), static_cast<size_t>(V) * sizeof(float));
    const int k1 = t.threshold_k - 1;
    std::nth_element(ws.order_scratch.begin(), ws.order_scratch.begin() + k1, ws.order_scratch.end(),
                     [](float a, float b) { return a > b; });
    const float tau = ws.order_scratch[static_cast<size_t>(k1)];
    t.tau_lb = tau;
    ws.survivors.clear();
    for (int v = 0; v < V; ++v) {
        if (ws.ub[static_cast<size_t>(v)] >= tau) ws.survivors.push_back(v);
    }
    t.survivor_count = static_cast<int>(ws.survivors.size());
    t.survivor_fraction = static_cast<double>(t.survivor_count) / static_cast<double>(V);
    if (t.survivor_count <= 0 || !std::isfinite(tau) ||
        !certified_survivor_within_limit(t.survivor_count, V, max_fraction)) {
        t.fell_back_full = true;
        ++ws.fallback_count;
        t.fallback_count = ws.fallback_count;
        ++ws.certified_steps;
        t.certified_steps = ws.certified_steps;
        ws.survivors.clear();
        return t;
    }
    ++ws.certified_steps;
    t.certified_steps = ws.certified_steps;
    t.fallback_count = ws.fallback_count;
    return t;
}

// Stage 2 (CPU reference): exact BF16 rescoring of survivor rows only.  On a fail-closed
// fallback the full BF16 head is rescored.  Writes exact reference logits to out_logits;
// non-survivors are left untouched (the GPU kernel pre-fills them with -inf in stage 1).
inline int certified_rescore_logits(const uint16_t* w_bf16, const uint16_t* x_bf16, int vocab,
                                    int hidden, const CertifiedLmHeadWorkspace& ws,
                                    const CertifiedLmHeadTelemetry& t, float* out_logits) noexcept {
    int rescored = 0;
    if (t.fell_back_full) {
        for (int v = 0; v < vocab; ++v) {
            out_logits[v] = bf16_dot_row_ref(w_bf16 + static_cast<size_t>(v) * hidden, x_bf16, hidden);
            ++rescored;
        }
        return rescored;
    }
    for (int v : ws.survivors) {
        out_logits[v] = bf16_dot_row_ref(w_bf16 + static_cast<size_t>(v) * hidden, x_bf16, hidden);
        ++rescored;
    }
    return rescored;
}

} // namespace xe2::core
