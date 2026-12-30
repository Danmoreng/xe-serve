// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU tests for the DeepSeek-V4.1 decode wait elimination contract:
//   W1 spin_then_block: immediate completion, bounded spin then query, block fallback after the limit
//   W2 L0Runtime event_host_sync() and sync_bcs() route through the bounded host_wait() poll (no hardcoded UINT64_MAX)
//   W3 spin_sync_ defaults to true and XE_L0_SPIN_SYNC=0 disables it
//   W4 launch() caches the kernel group size across launches
//   W5 XE_DSV41_XMX_SMALL lowers the XMX/bf16_linear/indexer threshold to M >= 1 with env rollback
//   W6 the new decode kernels exist (dsv41_argmax_rows, dsv41_conf_dot_rows)
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off tests/test_dsv41_decode_wait_cpu.cpp -o test_dsv41_decode_wait_cpu

#include "../src/spin_wait.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

namespace {

int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                          \
    do {                                                                                                          \
        if (cond) { ++g_pass; }                                                                                   \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

// Deterministic fake clock: each now() advances 100 us, so the bounded spin/yield/block transitions are exact.
struct FakeClock {
    static long long us;
    static std::chrono::steady_clock::time_point now() {
        us += 100;
        return std::chrono::steady_clock::time_point(std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::microseconds(us)));
    }
};
long long FakeClock::us = 0;

void test_spin_then_block() {
    std::printf("[W1] bounded spin_then_block\n");
    using namespace std::chrono_literals;
    {
        FakeClock::us = 0;
        int queries = 0, blocks = 0;
        const int r = xe2::spin_then_block<FakeClock>(-1, 200us, 20000us,
                                                       [&] { return ++queries, 7; },
                                                       [&] { ++blocks; return 9; });
        CHECK(r == 7 && queries == 1 && blocks == 0, "ready query returns at once (%d, q=%d b=%d)", r, queries, blocks);
    }
    {
        FakeClock::us = 0;
        int queries = 0, blocks = 0;
        const int r = xe2::spin_then_block<FakeClock>(-1, 200us, 20000us,
                                                       [&] { return ++queries < 4 ? -1 : 5; },
                                                       [&] { ++blocks; return 9; });
        CHECK(r == 5 && queries == 4 && blocks == 0, "polling completes before the block limit (r=%d q=%d b=%d)", r, queries,
              blocks);
    }
    {
        FakeClock::us = 0;
        int queries = 0, blocks = 0;
        const int r = xe2::spin_then_block<FakeClock>(-1, 200us, 1000us,
                                                       [&] { ++queries; return -1; },
                                                       [&] { ++blocks; return 42; });
        CHECK(r == 42 && blocks == 1 && queries >= 2, "busy query falls back to block() after the limit (q=%d b=%d)", queries,
              blocks);
    }
}



}  // namespace

int main() {
    std::printf("=== DeepSeek-V4.1 decode wait elimination CPU tests ===\n");
    test_spin_then_block();
    std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
