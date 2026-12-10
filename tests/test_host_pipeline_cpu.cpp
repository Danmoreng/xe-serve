// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU test of the host pipeline pieces: step-graph cache keys, phase timing and the spin wait.
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc -pthread tests/test_host_pipeline_cpu.cpp -o /tmp/test_host_pipeline_cpu && /tmp/test_host_pipeline_cpu
#include "host_profile.hpp"
#include "qwen4_idx_rows.hpp"
#include "qwen4_step_graph.hpp"
#include "spin_wait.hpp"

#include <chrono>
#include <cstdio>
#include <string>
#include <unordered_map>

static int g_fail = 0;
#define CHECK(cond) do { if (!(cond)) { ++g_fail; std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } } while (0)

using namespace xe2;

// Indexer geometry of every shipped Qwen4 checkpoint. Other compress ratios: tests/test_qwen4_qsa_chunk_shape_cpu.cpp.
static constexpr Q4QsaIndexGeometry kIdx{4, 2048};

static int bucket_of(int pos_max) {
    return pos_max < 128 ? 0 : pos_max < kIdx.first_sparse_pos() ? 1 : pos_max < 8192 ? 2 : pos_max < 32768 ? 3 : pos_max < 65536 ? 4 : 5;
}

// Replays a --tp prefill of `n_prompt` tokens through a step-graph cache and checks that every list a chunk replays
// was recorded with a stride that covers the chunk and with the chunk's dense row count, and that the recorded
// [q_tile, stride] indexer tile fits d_idx_scores_ (--prefill-chunk = max_batch = chunk). A list replayed with a
// narrower stride than its chunk needs made topk512 read unwritten scratch: issue #65.
static int replay_prompt(std::unordered_map<Q4StepGraphKey, Q4QsaChunkShape, Q4StepGraphKeyHash>& cache,
                         int n_prompt, int chunk, int slot, int max_groups) {
    int records = 0;
    for (int pos = 0; pos < n_prompt; pos += chunk) {
        const int M = std::min(chunk, n_prompt - pos);
        const int pos_max = pos + M - 1;
        const int bucket = bucket_of(pos_max);
        const Q4QsaChunkShape exact = q4_qsa_chunk_shape(M, 8, pos_max, max_groups, kIdx);
        const Q4QsaChunkShape replay = q4_qsa_replay_shape(exact, bucket, max_groups);
        const int stage_bank = (pos / chunk) & 1; // the prefetch alternates the host staging bank every chunk
        const Q4StepGraphKey key{M, slot, bucket, pos + M == n_prompt, false, replay, stage_bank};
        auto it = cache.find(key);
        if (it == cache.end()) {
            it = cache.emplace(key, replay).first;
            ++records;
        }
        if (bucket >= 2) {
            const int stride = it->second.score_stride;
            CHECK(stride >= (pos_max + 1) / 4);
            CHECK(stride <= max_groups);
            CHECK(it->second.m_dense == exact.m_dense);
            const size_t rows = (size_t)std::min(qwen4_idx_q_tile(M, true, stride), M);
            CHECK(rows * (size_t)stride <= qwen4_idx_scores_floats(chunk, (size_t)max_groups));
        }
    }
    return records;
}

static void test_step_graph_keys() {
    const int max_groups = 262144; // max_seq 1M
    // Two chunks of one bucket need different strides: (M, bucket, lm_head, verify) alone cannot key the list.
    const Q4QsaChunkShape a = q4_qsa_chunk_shape(2048, 8, 4095, max_groups, kIdx);
    const Q4QsaChunkShape b = q4_qsa_chunk_shape(2048, 8, 6143, max_groups, kIdx);
    CHECK(bucket_of(4095) == bucket_of(6143));
    CHECK(a.score_stride == 1024 && b.score_stride == 1536);

    // A decode or verify step has the default shape.
    CHECK(q4_qsa_chunk_shape(8, 8, 100000, max_groups, kIdx) == Q4QsaChunkShape{});
    // The chunk that straddles 2051 keeps its dense rows, in multiples of 8.
    CHECK(q4_qsa_chunk_shape(512, 8, 2047 + 256, max_groups, kIdx).m_dense == 256);
    CHECK(q4_qsa_chunk_shape(512, 8, 2047 + 256, max_groups, kIdx).m_dense % 8 == 0);

    for (int chunk : {512, 1024, 2048, 4096}) {
        std::unordered_map<Q4StepGraphKey, Q4QsaChunkShape, Q4StepGraphKeyHash> cache;
        const int first = replay_prompt(cache, 131072, chunk, 0, max_groups);
        CHECK(first <= 16);                                              // a 128K prompt needs few lists
        CHECK(replay_prompt(cache, 131072, chunk, 0, max_groups) == 0);  // and the next request records none
        CHECK(replay_prompt(cache, 131072, chunk, 5, max_groups) == first); // another slot has its own pointers
    }
    // Issue #65 failed at 128K, 243K and 799K tokens on --tp 2: cover every chunk size up to --max-seq 1M.
    for (int chunk : {512, 1024, 2048, 4096, 8192}) {
        for (int n_prompt : {131072, 243000, 799101, 1048576}) {
            std::unordered_map<Q4StepGraphKey, Q4QsaChunkShape, Q4StepGraphKeyHash> cache;
            CHECK(replay_prompt(cache, n_prompt, chunk, 0, max_groups) > 0);
        }
    }
    // A small --max-seq clamps the stride to the key-pool size.
    std::unordered_map<Q4StepGraphKey, Q4QsaChunkShape, Q4StepGraphKeyHash> small;
    replay_prompt(small, 6000, 2048, 0, 1500);
}

static void test_host_profile() {
    using namespace std::chrono_literals;
    const HostProfile::Clock::time_point start{};
    HostProfile p;
    p.reset(start);
    const HostPhase outer = p.enter(HostPhase::Commit, start + 4ms);
    const HostPhase inner = p.enter(HostPhase::Sync, start + 6ms);
    p.leave(inner, start + 26ms);
    p.leave(outer, start + 29ms);
    CHECK(p.count(HostPhase::Commit) == 1 && p.count(HostPhase::Sync) == 1);
    CHECK(p.ms(HostPhase::Sync) == 20.0);
    CHECK(p.ms(HostPhase::Commit) == 5.0); // 2ms before Sync, 3ms after it
    const std::string s = p.summary(start + 35ms);
    CHECK(s.find("sync=20.00ms/1") != std::string::npos && s.find("commit=5.00ms/1") != std::string::npos);
    CHECK(s.find("other=10.00ms") != std::string::npos && s.rfind("wall=35.00ms |", 0) == 0);
}

struct SpinTestClock {
    static inline std::chrono::microseconds elapsed{};
    static auto now() { return elapsed; }
};

static void test_spin_wait() {
    using namespace std::chrono_literals;
    int queries = 0, blocks = 0;
    auto block = [&] { ++blocks; return 7; };
    auto query = [&](int result) {
        ++queries;
        SpinTestClock::elapsed += 10us;
        return result;
    };
    // Completes while polling, across the spin-to-yield transition.
    SpinTestClock::elapsed = 0us;
    CHECK(spin_then_block<SpinTestClock>(1, 20us, 100us, [&] { return query(queries < 4 ? 1 : 0); }, block) == 0);
    CHECK(queries == 5 && blocks == 0);
    // Still busy at the limit: blocks once and returns the blocking result.
    queries = 0;
    SpinTestClock::elapsed = 0us;
    CHECK(spin_then_block<SpinTestClock>(1, 20us, 50us, [&] { return query(1); }, block) == 7);
    CHECK(queries == 5 && blocks == 1);
    // An error from the query comes straight back.
    CHECK(spin_then_block<SpinTestClock>(1, 20us, 100us, [] { return -3; }, block) == -3);
    CHECK(blocks == 1);
}

int main() {
    test_step_graph_keys();
    test_host_profile();
    test_spin_wait();
    if (g_fail) {
        std::fprintf(stderr, "test_host_pipeline_cpu: %d failures\n", g_fail);
        return 1;
    }
    std::printf("test_host_pipeline_cpu: PASS\n");
    return 0;
}
