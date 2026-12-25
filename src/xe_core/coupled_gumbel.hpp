// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Deterministic position-keyed Coupled Gumbel-Max sampling (CPU reference & exact GPU parity contract).
//
// Mathematical basis:
//   For categorical distribution p_i proportional to exp(logit_i / T) and independent Gumbel(0, 1)
//   noise g_i = -log(-log(u_i)) with u_i ~ Uniform(0, 1), argmax_i (logit_i / T + g_i) is an exact
//   draw from p_i. Keying u_i deterministically by (request_key, sequence_pos, token_id) makes the
//   T > 0 draw invariant to batch size, draft depth, and verification tree shape, enabling single-pass
//   in-graph GPU sampling and lossless speculative verification.
//
// Numerical safety:
//   The 24-bit uniform u = (k + 0.5f) * 2^-24 is clamped to <= 0x1.fffffep-1f so rounding the top
//   code (k = 2^24 - 1) never produces u == 1.0f -> -log(-log(1.0f)) == +inf (which would otherwise
//   force a spurious win on ~1.5% of 248K-vocabulary steps).

#include <cmath>
#include <cstdint>
#include <limits>

namespace xe2::core {

inline constexpr uint64_t kGumbelGoldenGamma = 0x9e3779b97f4a7c15ULL;
inline constexpr float kGumbelUniformMaxOpen1 = 0x1.fffffep-1f;

inline constexpr uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline constexpr uint64_t gumbel_token_hash(uint64_t key, uint64_t pos, uint32_t token_id) noexcept {
    const uint64_t pos_tok = pos * kGumbelGoldenGamma ^ static_cast<uint64_t>(token_id);
    return splitmix64(key ^ splitmix64(pos_tok));
}

inline constexpr float gumbel_uniform_open01(uint64_t h) noexcept {
    const uint32_t k = static_cast<uint32_t>(h >> 40);
    const float u = (static_cast<float>(k) + 0.5f) * 0x1.0p-24f;
    return u < kGumbelUniformMaxOpen1 ? u : kGumbelUniformMaxOpen1;
}

inline float gumbel_noise(uint64_t key, uint64_t pos, uint32_t token_id) noexcept {
    const float u = gumbel_uniform_open01(gumbel_token_hash(key, pos, token_id));
    return -std::log(-std::log(u));
}

inline float gumbel_perturbed_score(float logit, float inv_temp, uint64_t key, uint64_t pos,
                                    uint32_t token_id) noexcept {
    if (!std::isfinite(logit)) return -std::numeric_limits<float>::infinity();
    return logit * inv_temp + gumbel_noise(key, pos, token_id);
}

struct CoupledGumbelPick {
    int32_t token_id = 0;
    float score = -std::numeric_limits<float>::infinity();
    float logit = -std::numeric_limits<float>::infinity();
};

// Reference single-pass CPU Coupled Gumbel-Max argmax (matches OpenCL xe2_sample_gumbel_argmax_s1/s2).
inline CoupledGumbelPick coupled_gumbel_argmax(const float* logits, int32_t vocab, float inv_temp,
                                               uint64_t key, uint64_t pos) noexcept {
    CoupledGumbelPick best{};
    if (!logits || vocab <= 0) return best;
    for (int32_t tok = 0; tok < vocab; ++tok) {
        const float lv = logits[tok];
        const float sc = gumbel_perturbed_score(lv, inv_temp, key, pos, static_cast<uint32_t>(tok));
        if (sc > best.score) {
            best.score = sc;
            best.token_id = tok;
            best.logit = lv;
        }
    }
    return best;
}

// Reference deterministic uniform draw in [0, 1) for GPU top-64 nucleus/min-p sampling.
inline constexpr float sample_step_uniform01(uint64_t key, uint64_t pos) noexcept {
    return gumbel_uniform_open01(splitmix64(key ^ splitmix64(pos * kGumbelGoldenGamma ^ 0x517cc1b727220a95ULL)));
}

}  // namespace xe2::core
