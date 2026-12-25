// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <cstdint>

namespace xe2 {

// The indexer allocates rows at max_seq_len but both score and top-k
// kernels use seq_len as the row stride. Batch whole groups of 32 on
// long-context configurations while that same allocation has room.
// Keep the original grouping for tails (different kernels below 17
// rows), decode graphs with a device-side stride, and other layouts.
inline int nc_indexer_batch_rows(int allocated_rows, int max_seq_len, int seq_len,
                                 int sparse_rows, bool device_position) {
    if (allocated_rows < 1) return 1;
    if (device_position || allocated_rows != 32 || sparse_rows < 64 || sparse_rows % 32 || seq_len <= 0)
        return allocated_rows;
    int rows = allocated_rows;
    while (rows < 256 && rows * 2 <= sparse_rows &&
           int64_t{rows} * 2 * seq_len <= int64_t{allocated_rows} * max_seq_len)
        rows *= 2;
    return rows;
}

// Dynamic row batching for any allocated_rows >= 1: packs up to 256 query rows per
// score+topk launch whenever rows * seq_len fits inside allocated_rows * max_seq_len.
inline int nc_indexer_dynamic_batch_rows(int allocated_rows, int max_seq_len, int seq_len,
                                         int sparse_rows, bool device_position) {
    if (allocated_rows < 1) return 1;
    if (device_position || seq_len <= 0 || sparse_rows <= allocated_rows) return allocated_rows;
    const int64_t cap_floats = int64_t{allocated_rows} * int64_t{max_seq_len};
    int64_t fit = cap_floats / int64_t{seq_len};
    if (fit > 256) fit = 256;
    const int64_t need = ((int64_t{sparse_rows} + 31) / 32) * 32;
    if (fit > need) fit = need;
    int rows = (int)((fit / 32) * 32);
    if (rows < allocated_rows) rows = allocated_rows;
    return rows;
}

} // namespace xe2
