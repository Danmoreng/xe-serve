// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// EXL3 trellis re-encode helpers (nearest-Codebook rows + cross-bitrate repack).
// Kept separate from qwen4_exl3.hpp to stay within the header modularity budget.

#include "qwen4_exl3.hpp"

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace xe2 {

// Nearest-candidate rows for EXL3 re-encode: for field width k, row `ctx` holds the 2^k mul1 LUT values of the
// windows (ctx << k) | c sorted by value, with their codes. One row per high-bit context pattern.
struct Exl3NearestRows {
    int k = 0, width = 0;
    std::vector<float> vals;     // [2^(16-k) rows][width]
    std::vector<uint16_t> codes; // same layout
};

// Shared cache state so prewarm and the hot lookup see the same tables/flags.
// (Function-local statics in two different functions are NOT shared, so both must go through this.)
struct Exl3NearestRowsState {
    std::array<Exl3NearestRows, 9> cache{};
    std::mutex mu;
    std::atomic<bool> prewarmed{false};
};

inline Exl3NearestRowsState& exl3_nearest_rows_state() {
    static Exl3NearestRowsState s;
    return s;
}

inline void exl3_nearest_rows_build(Exl3NearestRows& t, int k) {
    t.k = k;
    t.width = 1 << k;
    const int rows = 1 << (16 - k);
    t.vals.assign(static_cast<size_t>(rows) * t.width, 0.0f);
    t.codes.resize(static_cast<size_t>(rows) * t.width);
    const auto& lut = exl3_mul1_lut();
    std::vector<int> idx(static_cast<size_t>(t.width));
    std::vector<float> sv(static_cast<size_t>(t.width));
    std::vector<uint16_t> sc(static_cast<size_t>(t.width));
    for (int r = 0; r < rows; ++r) {
        float* v = &t.vals[static_cast<size_t>(r) * t.width];
        uint16_t* c = &t.codes[static_cast<size_t>(r) * t.width];
        for (int i = 0; i < t.width; ++i) {
            v[i] = lut[static_cast<uint32_t>(r) << k | static_cast<uint32_t>(i)];
            c[i] = static_cast<uint16_t>(i);
            idx[static_cast<size_t>(i)] = i;
        }
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return v[a] < v[b]; });
        for (int i = 0; i < t.width; ++i) {
            sv[static_cast<size_t>(i)] = v[idx[static_cast<size_t>(i)]];
            sc[static_cast<size_t>(i)] = c[idx[static_cast<size_t>(i)]];
        }
        for (int i = 0; i < t.width; ++i) {
            v[i] = sv[static_cast<size_t>(i)];
            c[i] = sc[static_cast<size_t>(i)];
        }
    }
}

// Pre-build nearest-rows caches for the given field widths before spawning pack threads.
// After prewarm, exl3_nearest_rows() is lock-free (no mutex on the hot path).
inline void exl3_prewarm_nearest_rows(std::initializer_list<int> ks) {
    auto& s = exl3_nearest_rows_state();
    std::lock_guard<std::mutex> lk(s.mu);
    for (int k : ks) {
        Exl3NearestRows& t = s.cache[static_cast<size_t>(k)];
        if (t.k == k) continue;
        exl3_nearest_rows_build(t, k);
    }
    s.prewarmed.store(true, std::memory_order_release);
}

inline const Exl3NearestRows& exl3_nearest_rows(int k) {
    auto& s = exl3_nearest_rows_state();
    Exl3NearestRows& t = s.cache[static_cast<size_t>(k)];
    if (s.prewarmed.load(std::memory_order_acquire) && t.k == k) return t;
    const std::lock_guard<std::mutex> lk(s.mu);
    if (t.k != k) exl3_nearest_rows_build(t, k);
    return t;
}

// Code c in [0, 2^k) whose window (ctx << k) | c decodes nearest to x. ctx carries the high bits already shifted
// up by k, so rows are indexed by ctx >> k.
inline uint16_t exl3_nearest_code(int k, uint32_t ctx, float x) {
    const Exl3NearestRows& t = exl3_nearest_rows(k);
    const size_t row = static_cast<size_t>(ctx >> k) * t.width;
    const float* v = &t.vals[row];
    int lo = 0, hi = t.width - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (v[mid] < x) lo = mid + 1; else hi = mid;
    }
    int best = lo;
    if (lo > 0 && std::fabs(v[lo - 1] - x) < std::fabs(v[lo] - x)) --best;
    return t.codes[row + best];
}

// Re-encode one raw EXL3 trellis [K/16, N/16, 8*src_bits2] u16 into the same geometry at dst_bits2.
// Each 16x16 tile is decoded with the source codebook, then every weight is re-inserted into the destination
// bitstream at the nearest mul1 code for its (fixed-context, field) window; overlapping windows are swept
// until stable. The result is a valid raw trellis for exl3_pack_supertile_into at dst_bits2.
inline void exl3_repack_trellis_bits2(const uint16_t* src, int K, int N, int src_bits2, int dst_bits2,
                                      std::vector<uint16_t>& dst) {
    if (!exl3_valid_bits2_with_b3(src_bits2) || !exl3_moe_valid_bits2(dst_bits2) ||
        K <= 0 || (K & 15) != 0 || N <= 0 || (N & 15) != 0) {
        throw std::runtime_error("Fail-closed: exl3_repack_trellis_bits2 invalid geometry/bits2");
    }
    const int tb_k = K / 16, tb_n = N / 16;
    const int src_words = 4 * src_bits2, dst_words = 4 * dst_bits2;
    const int nbits = 128 * dst_bits2;
    const auto& lut = exl3_mul1_lut();
    const auto s_win = exl3_make_bit_windows(src_bits2);
    const auto& perm = exl3_tensor_core_perm();
    const auto d_ends = exl3_bit_end_positions(dst_bits2);

    // Per-weight destination window: start bit (wrapped), field width k, context mask (high 16-k bits), and the
    // precomputed (word, bit) position of every window bit t (= stream bit start+15-t, wrapped into the tile).
    int w_k[256];
    uint32_t w_ctxmask[256];
    uint8_t w_wp[256][16], w_bp[256][16];
    for (int j = 0; j < 256; ++j) {
        int start = d_ends[static_cast<size_t>(j)] - 16;
        if (start < 0) start += nbits;
        const int k = d_ends[static_cast<size_t>(j)] - (j ? d_ends[static_cast<size_t>(j - 1)] : 0);
        w_k[j] = k;
        w_ctxmask[j] = ((1u << (16 - k)) - 1u) << k;
        for (int t = 0; t < 16; ++t) {
            int p = start + 15 - t;
            if (p >= nbits) p -= nbits; // the window wraps past the end of the tile stream
            w_wp[j][t] = static_cast<uint8_t>(p >> 5);
            w_bp[j][t] = static_cast<uint8_t>(31 - (p & 31));
        }
    }

    dst.assign(static_cast<size_t>(tb_k) * tb_n * 8 * dst_bits2, 0);
    std::vector<uint32_t> words(static_cast<size_t>(dst_words));
    std::vector<float> tile_out(256);
    float dec[256];

    for (int tk = 0; tk < tb_k; ++tk) {
        for (int tn = 0; tn < tb_n; ++tn) {
            const size_t tile = static_cast<size_t>(tk) * tb_n + tn;
            const uint16_t* stile = src + tile * 8 * src_bits2;
            exl3_decode_tile16_fast(stile, src_words, s_win, lut, tile_out.data(), 16);
            for (int j = 0; j < 256; ++j) dec[j] = tile_out[static_cast<size_t>(perm[j])];

            std::fill(words.begin(), words.end(), 0u);
            // Coordinate descent: alternate forward and reverse sweeps. The wrapped weights (ends[j] < 16) read the
            // tail of the tile stream, so a forward-only order never sees their final neighbours.
            for (int sweep = 0; sweep < 10; ++sweep) {
                bool changed = false;
                const int jlo = (sweep & 1) ? 255 : 0, jhi = (sweep & 1) ? -1 : 255;
                const int jstep = (sweep & 1) ? -1 : 1;
                for (int j = jlo; j != jhi; j += jstep) {
                    const int k = w_k[j];
                    const uint8_t* wp = w_wp[j];
                    const uint8_t* bp = w_bp[j];
                    uint32_t st = 0;
                    for (int t = 0; t < 16; ++t) st |= ((words[wp[t]] >> bp[t]) & 1u) << t;
                    const uint32_t ctx = st & w_ctxmask[j];
                    const uint32_t nst = ctx | exl3_nearest_code(k, ctx, dec[j]);
                    if (nst == st) continue;
                    changed = true;
                    for (int t = 0; t < 16; ++t) {
                        uint32_t& wd = words[wp[t]];
                        const uint32_t m = 1u << bp[t];
                        if ((nst >> t) & 1u) wd |= m; else wd &= ~m;
                    }
                }
                if (!changed) break;
            }

            uint16_t* dtile = &dst[tile * 8 * dst_bits2];
            for (int w = 0; w < dst_words; ++w) {
                dtile[2 * w] = static_cast<uint16_t>(words[static_cast<size_t>(w)] & 0xFFFFu);
                dtile[2 * w + 1] = static_cast<uint16_t>(words[static_cast<size_t>(w)] >> 16);
            }
        }
    }
}

}  // namespace xe2
