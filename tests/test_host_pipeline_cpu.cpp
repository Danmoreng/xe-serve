// CPU test of the step-graph cache keys.
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_host_pipeline_cpu.cpp -o /tmp/test_host_pipeline_cpu && /tmp/test_host_pipeline_cpu
#include "qwen4_step_graph.hpp"

#include <algorithm>
#include <cstdio>
#include <unordered_map>

static int g_fail = 0;
#define CHECK(cond) do { if (!(cond)) { ++g_fail; std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } } while (0)

using namespace xe2;

static int bucket_of(int pos_max) {
    return pos_max < 128 ? 0 : pos_max < 2051 ? 1 : pos_max < 8192 ? 2 : pos_max < 32768 ? 3 : pos_max < 65536 ? 4 : 5;
}

// Replays a --tp prefill of `n_prompt` tokens through a step-graph cache and checks that every list a chunk replays
// was recorded with a stride that covers the chunk and with the chunk's dense row count.
static int replay_prompt(std::unordered_map<Q4StepGraphKey, Q4QsaChunkShape, Q4StepGraphKeyHash>& cache,
                         int n_prompt, int chunk, int slot, int max_groups) {
    int records = 0;
    for (int pos = 0; pos < n_prompt; pos += chunk) {
        const int M = std::min(chunk, n_prompt - pos);
        const int pos_max = pos + M - 1;
        const int bucket = bucket_of(pos_max);
        const Q4QsaChunkShape exact = q4_qsa_chunk_shape(M, 8, pos_max, max_groups);
        const Q4QsaChunkShape replay = q4_qsa_replay_shape(exact, bucket, max_groups);
        const Q4StepGraphKey key{M, slot, bucket, pos + M == n_prompt, false, replay};
        auto it = cache.find(key);
        if (it == cache.end()) {
            it = cache.emplace(key, replay).first;
            ++records;
        }
        if (bucket >= 2) {
            CHECK(it->second.score_stride >= (pos_max + 1) / 4);
            CHECK(it->second.score_stride <= max_groups);
            CHECK(it->second.m_dense == exact.m_dense);
        }
    }
    return records;
}

static void test_step_graph_keys() {
    const int max_groups = 262144; // max_seq 1M
    // Two chunks of one bucket need different strides: (M, bucket, lm_head, verify) alone cannot key the list.
    const Q4QsaChunkShape a = q4_qsa_chunk_shape(2048, 8, 4095, max_groups);
    const Q4QsaChunkShape b = q4_qsa_chunk_shape(2048, 8, 6143, max_groups);
    CHECK(bucket_of(4095) == bucket_of(6143));
    CHECK(a.score_stride == 1024 && b.score_stride == 1536);

    // A decode or verify step has the default shape.
    CHECK(q4_qsa_chunk_shape(8, 8, 100000, max_groups) == Q4QsaChunkShape{});
    // The chunk that straddles 2051 keeps its dense rows, in multiples of 8.
    CHECK(q4_qsa_chunk_shape(512, 8, 2047 + 256, max_groups).m_dense == 256);
    CHECK(q4_qsa_chunk_shape(512, 8, 2047 + 256, max_groups).m_dense % 8 == 0);

    for (int chunk : {512, 1024, 2048, 4096}) {
        std::unordered_map<Q4StepGraphKey, Q4QsaChunkShape, Q4StepGraphKeyHash> cache;
        const int first = replay_prompt(cache, 131072, chunk, 0, max_groups);
        CHECK(first <= 16);                                              // a 128K prompt needs few lists
        CHECK(replay_prompt(cache, 131072, chunk, 0, max_groups) == 0);  // and the next request records none
        CHECK(replay_prompt(cache, 131072, chunk, 5, max_groups) == first); // another slot has its own pointers
    }
    // A small --max-seq clamps the stride to the key-pool size.
    std::unordered_map<Q4StepGraphKey, Q4QsaChunkShape, Q4StepGraphKeyHash> small;
    replay_prompt(small, 6000, 2048, 0, 1500);
}

int main() {
    test_step_graph_keys();
    if (g_fail) {
        std::fprintf(stderr, "test_host_pipeline_cpu: %d failures\n", g_fail);
        return 1;
    }
    std::printf("test_host_pipeline_cpu: PASS\n");
    return 0;
}
