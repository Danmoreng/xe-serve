// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU test of the QSA prefill chunk shape for indexer compress ratios other than the shipped 4 (issue #90).
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_qwen4_qsa_chunk_shape_cpu.cpp -o /tmp/test_qsa_chunk_shape && /tmp/test_qsa_chunk_shape
#include "qwen4_idx_rows.hpp"
#include "qwen4_step_graph.hpp"

#include <cstdio>
#include <stdexcept>
#include <unordered_map>

static int g_fail = 0;
static long g_checks = 0;
#define CHECK(cond) do { ++g_checks; if (!(cond)) { ++g_fail; std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } } while (0)

using namespace xe2;

// q4_qsa_chunk_shape as it was before issue #90: compress ratio 4 and the 4 / 2048 boundary written into the code.
static Q4QsaChunkShape ratio4_shape(int M, int max_decode_batch, int pos_max, int max_groups) {
    Q4QsaChunkShape s;
    if (M <= max_decode_batch || pos_max < 0) return s;
    const int pos0 = pos_max - M + 1;
    if (pos0 >= 0 && pos0 < 2051 && pos_max >= 2051) s.m_dense = std::min(M, (2051 - pos0) & ~7);
    s.score_stride = std::min(max_groups, std::max(64, (((pos_max + 1) >> 2) + 63) & ~63));
    return s;
}

// Groups a query at `pos` has to score, counted token by token.
static int groups_by_count(int pos, int ratio) {
    int groups = 0;
    for (int tok = 0; tok + ratio - 1 <= pos; tok += ratio) ++groups;
    return groups;
}

static int bucket_of(int pos_max, Q4QsaIndexGeometry idx) {
    return pos_max < 128 ? 0 : pos_max < idx.first_sparse_pos() ? 1 : pos_max < 8192 ? 2 : pos_max < 32768 ? 3 : pos_max < 65536 ? 4 : 5;
}

static const int kChunks[] = {16, 64, 128, 256, 512, 1000, 1024, 2048, 4096, 8192};

// Ratio 4 / budget 2048 is every shipped checkpoint: the shape must not move.
static void test_ratio4_unchanged() {
    const Q4QsaIndexGeometry idx{4, 2048};
    for (int max_groups : {1500, 8192, 262144}) {
        for (int M : kChunks) {
            for (int pos_max = -1; pos_max < 70000; pos_max += (pos_max < 4200 ? 1 : 251)) {
                CHECK(q4_qsa_chunk_shape(M, 8, pos_max, max_groups, idx) == ratio4_shape(M, 8, pos_max, max_groups));
            }
            CHECK(q4_qsa_chunk_shape(M, 8, 1048575, max_groups, idx) == ratio4_shape(M, 8, 1048575, max_groups));
        }
    }
}

// The properties the prefill dispatch relies on, for a ratio the code never had written in.
static void test_ratio(Q4QsaIndexGeometry idx) {
    const int r = idx.compress_ratio;
    const int sparse0 = idx.first_sparse_pos();
    // The boundary is the first position whose group count no longer fits the selection.
    CHECK(groups_by_count(sparse0 - 1, r) == idx.sel_groups());
    CHECK(groups_by_count(sparse0, r) == idx.sel_groups() + 1);
    for (int pos : {0, r - 2, r - 1, r, 2047, 2048, sparse0 - 1, sparse0, 8191, 8192, 65535, 100001}) {
        if (pos >= 0) CHECK(idx.groups_at(pos) == groups_by_count(pos, r));
    }

    const int max_groups = 1048576 / r;
    for (int M : kChunks) {
        for (int pos_max = M - 1; pos_max < 70000; pos_max += (pos_max < 4200 ? 1 : 251)) {
            const Q4QsaChunkShape s = q4_qsa_chunk_shape(M, 8, pos_max, max_groups, idx);
            const int pos0 = pos_max - M + 1;
            // Score stride: every group the last row scores, in 64-group steps, no wider than needed.
            CHECK(s.score_stride >= idx.groups_at(pos_max));
            CHECK(s.score_stride % 64 == 0 && s.score_stride >= 64);
            CHECK(s.score_stride < idx.groups_at(pos_max) + 64 || s.score_stride == 64);
            // Dense rows: whole tiles of 8, only positions before the boundary, and no full tile left behind.
            CHECK(s.m_dense % 8 == 0 && s.m_dense >= 0 && s.m_dense <= M);
            if (s.m_dense > 0) CHECK(pos0 + s.m_dense - 1 < sparse0);
            if (pos0 < sparse0 && pos_max >= sparse0) CHECK(pos0 + s.m_dense + 8 > sparse0);
            else CHECK(s.m_dense == 0);
        }
    }
    // --max-seq clamps the stride to the key pool, and decode / verify steps keep the default shape.
    CHECK(q4_qsa_chunk_shape(2048, 8, 60000, 1500, idx).score_stride == 1500);
    CHECK(q4_qsa_chunk_shape(8, 8, 100000, max_groups, idx) == Q4QsaChunkShape{});
    CHECK(q4_qsa_chunk_shape(16, 16, 100000, max_groups, idx) == Q4QsaChunkShape{});
    CHECK(q4_qsa_chunk_shape(2048, 8, -1, max_groups, idx) == Q4QsaChunkShape{});
}

// A prefill replayed through the step-graph cache (as in test_host_pipeline_cpu.cpp, issue #65): every list a chunk
// replays covers the chunk's groups and its indexer tile fits d_idx_scores_.
static void test_replay(Q4QsaIndexGeometry idx) {
    const int max_seq = 1048576;
    const int max_groups = (max_seq + idx.compress_ratio - 1) / idx.compress_ratio;
    for (int chunk : {512, 1024, 2048, 4096, 8192}) {
        for (int n_prompt : {6000, 131072, 243000, 799101, 1048576}) {
            std::unordered_map<Q4StepGraphKey, Q4QsaChunkShape, Q4StepGraphKeyHash> cache;
            for (int pos = 0; pos < n_prompt; pos += chunk) {
                const int M = std::min(chunk, n_prompt - pos);
                const int pos_max = pos + M - 1;
                const int bucket = bucket_of(pos_max, idx);
                const Q4QsaChunkShape exact = q4_qsa_chunk_shape(M, 8, pos_max, max_groups, idx);
                const Q4QsaChunkShape replay = q4_qsa_replay_shape(exact, bucket, max_groups);
                const Q4StepGraphKey key{M, 0, bucket, pos + M == n_prompt, false, replay, (pos / chunk) & 1};
                const Q4QsaChunkShape recorded = cache.emplace(key, replay).first->second;
                if (bucket < 2) continue;
                CHECK(recorded.score_stride >= idx.groups_at(pos_max));
                CHECK(recorded.score_stride <= max_groups);
                CHECK(recorded.m_dense == exact.m_dense);
                const size_t rows = (size_t)std::min(qwen4_idx_q_tile(M, true, recorded.score_stride), M);
                CHECK(rows * (size_t)recorded.score_stride <= qwen4_idx_scores_floats(chunk, (size_t)max_groups));
                // A decode step of the same bucket reads the bucket's default stride: it covers the bucket too.
                if (bucket < 5) CHECK(qwen4_qsa_score_stride(bucket, max_seq, idx.compress_ratio) >= idx.groups_at(pos_max));
            }
        }
    }
}

// What the hard-coded ratio 4 did to another ratio: these are the two errors of issue #90.
static void test_ratio4_code_is_wrong_elsewhere() {
    const int max_groups = 524288;
    // Ratio 2: a chunk ending at token 4096 has 2048 groups; the ratio-4 stride left half of them unscored.
    CHECK(ratio4_shape(2048, 8, 4095, max_groups).score_stride == 1024);
    CHECK(q4_qsa_chunk_shape(2048, 8, 4095, max_groups, {2, 2048}).score_stride == 2048);
    CHECK(q4_qsa_chunk_shape(2048, 8, 4095, max_groups, {4, 2048}).score_stride == 1024);
    CHECK(q4_qsa_chunk_shape(2048, 8, 4095, max_groups, {8, 2048}).score_stride == 512);
    // Ratio 2 turns sparse at position 2049: the ratio-4 boundary ran rows 2049 and 2050 through dense attention.
    CHECK(ratio4_shape(512, 8, 2043 + 511, max_groups).m_dense == 8);
    CHECK(q4_qsa_chunk_shape(512, 8, 2043 + 511, max_groups, {2, 2048}).m_dense == 0);
    // Ratio 8 stays dense up to position 2054: the ratio-4 boundary gave up a full dense tile.
    CHECK(ratio4_shape(512, 8, 2039 + 511, max_groups).m_dense == 8);
    CHECK(q4_qsa_chunk_shape(512, 8, 2039 + 511, max_groups, {8, 2048}).m_dense == 16);
}

static bool refuses(Q4QsaIndexGeometry idx) {
    try {
        (void)q4_qsa_chunk_shape(2048, 8, 4095, 262144, idx);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

static void test_fail_closed() {
    CHECK(refuses({0, 2048}));    // a missing ratio must not divide
    CHECK(refuses({-4, 2048}));
    CHECK(refuses({4, 0}));
    CHECK(refuses({8, 4}));       // budget below one group
    CHECK(refuses({}));           // a geometry nobody filled in
    CHECK(!refuses({1, 2048}) && !refuses({2, 2048}) && !refuses({4, 2048}) && !refuses({8, 2048}));
    // Load gate (Qwen4Engine::load): the compiled kernels serve 4 / 2048 only, so ratios 2 and 8 stop there.
    CHECK(Q4QsaIndexGeometry({4, 2048}).kernels_support());
    for (int r : {1, 2, 3, 8, 16}) CHECK(!Q4QsaIndexGeometry({r, 2048}).kernels_support());
    CHECK(!Q4QsaIndexGeometry({4, 4096}).kernels_support());
}

int main() {
    test_ratio4_unchanged();
    for (int r : {2, 4, 8}) {
        test_ratio({r, 2048});
        test_replay({r, 2048});
    }
    test_ratio({3, 2048});  // a ratio that divides neither the budget nor the bucket ends
    test_ratio({8, 4096});
    test_ratio4_code_is_wrong_elsewhere();
    test_fail_closed();
    if (g_fail) {
        std::fprintf(stderr, "%d of %ld checks FAILED\n", g_fail, g_checks);
        return 1;
    }
    std::printf("test_qwen4_qsa_chunk_shape_cpu: %ld checks passed\n", g_checks);
    return 0;
}
