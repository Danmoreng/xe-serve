// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// --tp-ratio planner for heterogeneous TP=2 (two cards with different speed or VRAM).
//
// v1.0 scope: parse and validate the ratio, and compute the 128-aligned column split and
// contiguous row bounds the asymmetric sharding will use. Only the symmetric 1:1 ratio is
// wired into the engine; it reproduces the legacy `D / tp` and `(M * rank) / tp` splits
// exactly. Any other ratio, and `auto`, fail closed before model load
// (q4_tp_ratio_check_supported) until the loader shards weights per rank.

#include <array>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>

namespace xe2 {

struct TpRatio {
    std::array<int, 2> w{1, 1}; // rank0:rank1, reduced by gcd
    bool auto_profile = false;  // --tp-ratio auto: pick w from a startup GEMM probe

    bool symmetric() const { return !auto_profile && w[0] == w[1]; }
    std::string str() const {
        return auto_profile ? std::string("auto") : std::to_string(w[0]) + ":" + std::to_string(w[1]);
    }
};

inline constexpr int kTpRatioAlign = 128;
inline constexpr int kTpRatioMaxWeight = 64;

// Parses "auto" or "A:B" with A, B positive decimal integers in 1..64. Throws std::invalid_argument.
inline TpRatio q4_parse_tp_ratio(std::string_view s) {
    const auto bad = [&](const char* why) {
        return std::invalid_argument("--tp-ratio must be auto or A:B with A, B in 1.." +
                                     std::to_string(kTpRatioMaxWeight) + " (got '" + std::string(s) + "': " + why + ")");
    };
    TpRatio r;
    if (s == "auto") {
        r.auto_profile = true;
        return r;
    }
    const size_t colon = s.find(':');
    if (colon == std::string_view::npos) throw bad("missing ':'");
    const auto parse_part = [&](std::string_view p) {
        if (p.empty() || p.size() > 2) throw bad("each weight needs 1-2 digits");
        int v = 0;
        for (char c : p) {
            if (c < '0' || c > '9') throw bad("weights must be decimal digits");
            v = v * 10 + (c - '0');
        }
        if (v < 1 || v > kTpRatioMaxWeight) throw bad("weight out of range");
        return v;
    };
    const int a = parse_part(s.substr(0, colon));
    const int b = parse_part(s.substr(colon + 1));
    const int g = std::gcd(a, b);
    r.w = {a / g, b / g};
    return r;
}

// Column split of a TP-sharded dimension D. 1:1 returns the legacy {D/2, D/2}. Any other ratio
// returns the 128-aligned split nearest to D * w0 / (w0 + w1), with both parts >= 128.
// Throws std::invalid_argument when D cannot be split that way.
inline std::array<int, 2> q4_tp_col_split(int D, const TpRatio& r) {
    if (r.auto_profile) throw std::invalid_argument("q4_tp_col_split: resolve --tp-ratio auto before splitting");
    if (D <= 0) throw std::invalid_argument("q4_tp_col_split: D must be positive (got " + std::to_string(D) + ")");
    if (r.symmetric()) {
        if (D % 2 != 0) throw std::invalid_argument("q4_tp_col_split: D=" + std::to_string(D) + " is odd");
        return {D / 2, D / 2};
    }
    if (D % kTpRatioAlign != 0 || D < 2 * kTpRatioAlign) {
        throw std::invalid_argument("q4_tp_col_split: asymmetric --tp-ratio needs D % 128 == 0 and D >= 256 (got D=" +
                                    std::to_string(D) + ")");
    }
    const int64_t num = (int64_t)D * r.w[0];
    const int64_t den = (int64_t)(r.w[0] + r.w[1]) * kTpRatioAlign;
    int64_t blocks0 = (2 * num + den) / (2 * den); // round half up to whole 128-column blocks
    const int64_t total = D / kTpRatioAlign;
    if (blocks0 < 1) blocks0 = 1;
    if (blocks0 > total - 1) blocks0 = total - 1;
    const int d0 = (int)(blocks0 * kTpRatioAlign);
    return {d0, D - d0};
}

struct TpBounds {
    int row0_begin, row0_end, row1_begin, row1_end;
};

// Contiguous, hole-free row bounds: rank0 owns [0, r0_rows), rank1 owns [r0_rows, m).
// Throws std::invalid_argument unless r0_rows + r1_rows == m with both non-negative.
inline TpBounds q4_pipe_bounds(int m, int r0_rows, int r1_rows) {
    if (m < 0 || r0_rows < 0 || r1_rows < 0 || r0_rows + r1_rows != m) {
        throw std::invalid_argument("q4_pipe_bounds: rows " + std::to_string(r0_rows) + " + " + std::to_string(r1_rows) +
                                    " must equal m=" + std::to_string(m));
    }
    return {0, r0_rows, r0_rows, m};
}

// Rows of an M-row sequence-parallel batch owned by rank 0 under ratio r. 1:1 gives the legacy
// floor(M/2) (the engine's `(M * rank) / tp` split for rank 1's start).
inline int q4_tp_ratio_rows0(int m, const TpRatio& r) {
    if (r.auto_profile) throw std::invalid_argument("q4_tp_ratio_rows0: resolve --tp-ratio auto first");
    if (m < 0) throw std::invalid_argument("q4_tp_ratio_rows0: m must be >= 0");
    return (int)(((int64_t)m * r.w[0]) / (r.w[0] + r.w[1]));
}

// Startup gate, run before any model load. Returns normally only for configurations the engine
// shards correctly today: no --tp-ratio flag, or 1:1 with --tp 2. Throws std::invalid_argument otherwise.
inline void q4_tp_ratio_check_supported(const TpRatio& r, int tp_size) {
    if (tp_size != 2) {
        throw std::invalid_argument("--tp-ratio requires --tp 2 (got --tp " + std::to_string(tp_size) + ")");
    }
    if (r.auto_profile) {
        throw std::invalid_argument("--tp-ratio auto is not available yet: the startup GEMM profiler and per-rank weight "
                                    "sharding are not wired. Use --tp-ratio 1:1 or omit the flag.");
    }
    if (!r.symmetric()) {
        throw std::invalid_argument("--tp-ratio " + r.str() + " is not available yet: per-rank asymmetric weight sharding "
                                    "is not wired, and running it would mis-shard the model. Use --tp-ratio 1:1 or omit the flag.");
    }
}

} // namespace xe2
