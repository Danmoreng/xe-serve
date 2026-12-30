// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace xe2 {

// Strip width for the INT4 prefill GEMM (mg_q4_*strip_dequant_* + mg_dp_gemm_sc_i8). The strip is a schedule only: every
// width gives the same bytes. One work-group covers 128 rows x 128 columns, and two per Xe-core run at full speed, so
// a launch costs ceil(groups / (2 * xe_cores)) rounds of K. A width that needs 1.1 rounds pays for 2; before this, the
// width followed an L2 budget alone and mlp_down (K = 19968) landed on such widths at most prompt lengths.
inline int64_t muse_q4_strip_cost(int M, int N, int K, int xe_cores, int strip_n) {
    constexpr int64_t kLaunchCost = 1000; // dequant + launch overhead of one strip, in units of K (B70, B580: ~10 us)
    const int64_t per_round = 2 * (int64_t)std::max(1, xe_cores);
    const int64_t rows = (M + 127) / 128;
    auto rounds = [&](int columns) { return (rows * ((columns + 127) / 128) + per_round - 1) / per_round; };
    const int64_t full = N / strip_n;
    const int rest = N % strip_n;
    return (full + (rest ? 1 : 0)) * kLaunchCost + (full * rounds(strip_n) + (rest ? rounds(rest) : 0)) * K;
}

// Widest strip wins a tie; `cap_bytes` is the budget for the INT8 weights of a strip.
inline int muse_q4_strip_columns(int M, int N, int K, int xe_cores, size_t cap_bytes) {
    const int widest = std::max(128, (int)std::min<size_t>(cap_bytes / (size_t)K / 128 * 128, (size_t)(N + 127) / 128 * 128));
    int best = widest;
    int64_t best_cost = muse_q4_strip_cost(M, N, K, xe_cores, widest);
    for (int n = widest - 128; n >= 128; n -= 128) {
        const int64_t cost = muse_q4_strip_cost(M, N, K, xe_cores, n);
        if (cost < best_cost) {
            best = n;
            best_cost = cost;
        }
    }
    return best;
}

// A strip and a tile keep each group of 16 output x 256 input columns next to its scales. The strip has 4096 bytes of int8
// weights and 2 x 64 bytes of FP32 scales per group (MG_STRIP_GROUP); `cap_bytes` above counts the weights only.
inline constexpr size_t muse_q4_strip_buffer_bytes(size_t cap_bytes) { return cap_bytes + (cap_bytes + 31) / 32; }

// 2048 bytes of 4-bit weights and 64 bytes of half scales and offsets per group (MG_T16S_GROUP): exactly the size of the
// three row-major tensors.
inline constexpr size_t muse_q4_tiled_bytes(int N, int K) { return (size_t)(N / 16) * (size_t)(K / 256) * 2112; }

// Rebuilds one projection as tiles inside its own allocation: `w` holds the 4-bit rows, then the [K/256, N] half scales,
// then the offsets. Chunks run from the last tile to the first, so a grown chunk only lands on rows already moved; the
// scales behind the rows go to the bounce buffer first. Freeing the row-major buffers instead would cost VRAM: the driver
// keeps freed blocks for reuse. Returns false, with `w` untouched, if the bounce buffer cannot hold the scales and a tile.
template <class Runtime, class Kernel>
bool muse_q4_tile_in_place(Runtime& rt, Kernel repack, void* w, int N, int K, void* bounce, size_t bounce_bytes) {
    const size_t groups = (size_t)(K / 256), tiles = (size_t)(N / 16);
    const size_t row_tile_b = groups * 2048, tile_b = groups * 2112;
    const size_t scale_b = (size_t)N * groups * 4;
    if (bounce_bytes < scale_b + tile_b) return false;
    const size_t step = (bounce_bytes - scale_b) / tile_b;
    uint8_t* base = static_cast<uint8_t*>(w);
    uint8_t* sc = static_cast<uint8_t*>(bounce);
    uint8_t* chunk = sc + scale_b;
    rt.d2d(sc, base + tiles * row_tile_b, scale_b);
    for (size_t end = tiles; end > 0;) {
        const size_t n = std::min(step, end);
        end -= n;
        uint8_t* chunk_sc = sc + end * 32; // 16 half scales per tile
        rt.launch(repack, (uint32_t)n, (uint32_t)groups, 1, 16, 1, 1, base + end * row_tile_b, chunk_sc,
                  chunk_sc + scale_b / 2, chunk, K, N);
        rt.d2d(base + end * tile_b, chunk, n * tile_b);
    }
    return true;
}

// 64-row groups (mg_dp_gemm_sc_i8_sm) spread a strip that would leave half of the Xe-cores idle.
inline bool muse_q4_strip_small_groups(int M, int columns, int xe_cores) {
    return ((M + 127) / 128) * ((columns + 127) / 128) <= xe_cores;
}

} // namespace xe2
