// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Build from the repository root with the usual Level Zero SDK:
// g++ -std=c++20 -O2 tests/test_qwen4_multi_slot_graph_cache.cpp src/{qwen4_model,qwen4_vision,l0_runtime,safetensors}.cpp -lze_loader -pthread -o /tmp/test_qwen4_multi_slot_graph_cache
// Run with a Qwen4 checkpoint and the installed kernel pack:
// /tmp/test_qwen4_multi_slot_graph_cache <kernels> <model> [device]
#include "../src/qwen4_model.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>

static void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        std::fprintf(stderr, "Usage: %s <kernels> <model> [device]\n", argv[0]);
        return 2;
    }
    try {
        xe2::L0Runtime runtime(argc == 4 ? std::stoi(argv[3]) : 0);
        xe2::Qwen4Engine engine(runtime, argv[1], argv[2], "", 128, 128);
        engine.init_slot_pool(4);
        check(engine.use_graph_replay_, "Test requires graph replay");
        check(engine.max_decode_batch_ >= 4, "Test requires at least four decode rows");

        std::array<int, 4> input;
        input.fill(engine.cfg_.eos_token_id);
        check(input[0] >= 0, "Test requires a valid input token");
        const std::array<int, 4> positions{};
        std::array<int, 4> next{};
        // Ordered subsets of four slots give 4 + 12 + 24 + 24 unique graph keys
        // in depth bucket 0, without long prompts or extra KV memory.
        for (int rows = 1; rows <= 4; ++rows) {
            std::array<int, 4> slots{0, 1, 2, 3};
            do {
                if (!std::is_sorted(slots.begin() + rows, slots.end())) continue;
                engine.forward_slots_batch(slots.data(), input.data(), positions.data(), rows,
                                           next.data(), true);
            } while (std::next_permutation(slots.begin(), slots.end()));
        }
        check(engine.graph_multi_slot_.size() == 64, "Replay cache did not fill");

        const int slot = 0;
        engine.reset_slot(slot);
        engine.use_graph_replay_ = false;
        int expected = -1;
        engine.forward_slots_batch(&slot, input.data(), positions.data(), 1, &expected, false);
        check(expected >= 0, "Immediate decode did not return a token");

        engine.reset_slot(slot);
        engine.use_graph_replay_ = true;
        const auto recordings = runtime.records_;
        // Promote the oldest graph, proving eviction follows use order.
        engine.forward_slots_batch(&slot, input.data(), positions.data(), 1, next.data(), true);
        check(runtime.records_ == recordings, "Expected a cache hit on the first graph");
        const int cold_slot = 1;
        xe2::Qwen4Engine::MultiSlotGraphKey hot_key{};
        hot_key.M = 1; hot_key.flags = 1; hot_key.slots[0] = static_cast<uint8_t>(slot);
        xe2::Qwen4Engine::MultiSlotGraphKey cold_key{};
        cold_key.M = 1; cold_key.flags = 1; cold_key.slots[0] = static_cast<uint8_t>(cold_slot);
        check(engine.graph_multi_slot_.contains(hot_key) && engine.graph_multi_slot_.contains(cold_key),
              "Expected the first two graphs to be cached");

        engine.reset_slot(slot);
        int actual = -1;
        engine.h_out_tok_[0] = -1;
        // compute_topk=false gives a miss with replay enabled and all 64 entries present.
        engine.forward_slots_batch(&slot, input.data(), positions.data(), 1, &actual, false);
        check(runtime.records_ == recordings + 1, "The miss did not record its own graph");
        check(actual == expected && !engine.imm_dirty_, "New graph diverged from immediate decode");
        check(engine.graph_multi_slot_.size() == 64, "The cache exceeded its capacity");
        check(engine.graph_multi_slot_.contains(hot_key), "Eviction dropped the recently reused graph");
        check(!engine.graph_multi_slot_.contains(cold_key), "The least recently used graph was retained");

        engine.reset_slot(slot);
        actual = -1;
        engine.h_out_tok_[0] = -1;
        engine.forward_slots_batch(&slot, input.data(), positions.data(), 1, &actual, false);
        check(runtime.records_ == recordings + 1 && actual == expected,
              "The new graph did not replay the expected output");
        std::printf("PASS: cache filled, touched the oldest graph, evicted the cold graph and replayed the replacement\n");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
