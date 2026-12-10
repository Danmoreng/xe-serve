// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Bit-exact BF16 stage-1/stage-2 comparison against the stock Verify kernel.
// No model files are required. Run with a pack built by kernels/build_all.sh.
#include "../src/l0_runtime.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int heads_kv = 4;
constexpr int dim = 256;
constexpr int max_rows = 16; // kQ3MaxVerifyRows: single-pass Verify covers M = 1..16
constexpr int max_splits = 128;
constexpr int capacity = 65536 + 2 * max_rows;
constexpr float scale = 1.0f / 16.0f;

int split_count(int pos) {
    if (pos < 128) return 1;
    if (pos < 2048) return 8;
    if (pos < 8192) return 16;
    if (pos < 32768) return 32;
    if (pos < 65536) return 64;
    return 128;
}

uint16_t bf16(float x) {
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

void fill_values(std::vector<uint16_t>& data, uint32_t seed) {
    for (auto& v : data) {
        seed = seed * 1664525u + 1013904223u;
        v = bf16((static_cast<float>(seed >> 16) / 32768.0f - 1.0f) * 2.0f);
    }
}

int main(int argc, char** argv) {
    bool force_spirv = false;
    bool dense = false;
    bool paired_heads = false;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--force-spirv") force_spirv = true;
        else if (arg == "--dense") dense = true;
        else if (arg == "--dense-2x2") dense = paired_heads = true;
        else return 2;
    }
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_qwen3_shared_kv_gpu KERNELS [--force-spirv] [--dense|--dense-2x2]\n");
        return 2;
    }
    const int heads_q = dense ? 16 : 24;
    const uint32_t local_size = heads_q * 16 / heads_kv;
    try {
        xe2::L0Runtime l0;
        l0.force_spirv_ = force_spirv;
        auto stock = l0.load_module(argv[1], "xe2_ops");
        auto candidate = l0.load_module(argv[1], "qwen3_verify_shared_kv");
        auto stage1 = l0.get_kernel(stock, "attn_gqa_bf16_d256_pf");
        auto stage2 = l0.get_kernel(stock, "attn_gqa_bf16_stage2");
        auto shared = l0.get_kernel(candidate, paired_heads ? "q3_attn_verify_shared_kv_2x2"
            : dense ? "q3_attn_verify_shared_kv_16h" : "q3_attn_verify_shared_kv");
        const size_t query_elements = max_rows * heads_q * dim;
        const size_t kv_elements = static_cast<size_t>(capacity) * heads_kv * dim;
        auto d_query = l0.alloc_device(query_elements * sizeof(uint16_t));
        auto d_key = l0.alloc_device(kv_elements * sizeof(uint16_t));
        auto d_value = l0.alloc_device(kv_elements * sizeof(uint16_t));
        auto d_pos = l0.alloc_device(max_rows * sizeof(int));
        auto d_mid = l0.alloc_device(query_elements * max_splits * sizeof(float));
        auto d_stats = l0.alloc_device(max_rows * heads_q * max_splits * 2 * sizeof(float));
        auto d_out = l0.alloc_device(query_elements * sizeof(uint16_t));
        std::vector<uint16_t> query(query_elements), key(kv_elements), value(kv_elements);
        const float unwritten = std::numeric_limits<float>::quiet_NaN();
        const std::vector<float> mid_sentinel(query_elements * max_splits, unwritten);
        const std::vector<float> stat_sentinel(max_rows * heads_q * max_splits * 2, unwritten);
        constexpr uint16_t unwritten_bf16 = 0x7FC1;
        const std::vector<uint16_t> out_sentinel(query_elements, unwritten_bf16);
        fill_values(query, 109);
        fill_values(key, 123);
        fill_values(value, 210);
        l0.h2d(d_query, query.data(), query.size() * sizeof(uint16_t));
        l0.h2d(d_key, key.data(), key.size() * sizeof(uint16_t));
        l0.h2d(d_value, value.data(), value.size() * sizeof(uint16_t));
        l0.sync();

        auto run = [&](bool use_shared, int first, int m, int repeat, bool read_output,
                       float score_scale = scale) {
            int positions[max_rows];
            for (int i = 0; i < m; ++i) positions[i] = first + i;
            l0.h2d(d_pos, positions, static_cast<size_t>(m) * sizeof(int));
            if (read_output) {
                const size_t heads = static_cast<size_t>(m) * heads_q;
                const size_t splits = split_count(positions[m - 1]);
                if (splits > 1) {
                    l0.h2d(d_mid, mid_sentinel.data(), heads * splits * dim * sizeof(float));
                    l0.h2d(d_stats, stat_sentinel.data(), heads * splits * 2 * sizeof(float));
                }
                l0.h2d(d_out, out_sentinel.data(), heads * dim * sizeof(uint16_t));
            }
            l0.sync();
            const auto start = std::chrono::steady_clock::now();
            if (repeat >= 0) l0.ts_begin();
            const int splits = split_count(positions[m - 1]);
            if (use_shared && m >= 2) {
                l0.launch(shared, splits, heads_kv, (m + 1) / 2, paired_heads ? 32u : local_size, 1, 1,
                          d_query, d_key, d_value, d_pos, d_mid, d_stats, d_out, m, splits, score_scale);
            } else {
                l0.launch(stage1, splits, heads_kv, m, local_size, 1, 1,
                          d_query, d_key, d_value, d_pos, d_mid, d_stats, d_out,
                          heads_q, heads_kv, dim, splits, 0, 0, score_scale);
            }
            if (splits > 1)
                l0.launch(stage2, heads_q, m, 1, 256, 1, 1, d_mid, d_stats, d_out, heads_q, dim, splits);
            l0.sync();
            if (repeat >= 0) {
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start).count();
                char tag[100];
                std::snprintf(tag, sizeof(tag), "Q3-KERNEL M=%d pos0=%d splits=%d arm=%d r=%d",
                              m, first, splits, static_cast<int>(use_shared), repeat);
                l0.ts_dump(tag, ms);
            }
            std::vector<uint16_t> output;
            if (read_output) {
                output.resize(static_cast<size_t>(m) * heads_q * dim);
                l0.d2h(output.data(), d_out, output.size() * sizeof(uint16_t));
                l0.sync();
                if (std::find(output.begin(), output.end(), unwritten_bf16) != output.end()) {
                    throw std::runtime_error("unwritten output at pos=" + std::to_string(first) +
                                             " M=" + std::to_string(m) +
                                             " shared=" + std::to_string(use_shared));
                }
            }
            return output;
        };

        // Include windows which straddle allocation-page offsets, split-count changes and padded rows.
        int exact_cases = 0;
        for (int first : {0, 123, 127, 128, 2043, 2047, 2048, 8188, 8191, 8192,
                          16380, 16383, 16384, 32763, 32767, 32768, 65531, 65535, 65536}) {
            for (int m : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}) {
                const auto a = run(false, first, m, -1, true);
                const auto b = run(true, first, m, -1, true);
                if (a != b) {
                    const auto diff = std::mismatch(a.begin(), a.end(), b.begin());
                    std::fprintf(stderr, "BF16 mismatch pos=%d M=%d element=%zu off=%04x shared=%04x\n",
                                 first, m, static_cast<size_t>(diff.first - a.begin()), *diff.first, *diff.second);
                    return 1;
                }
                ++exact_cases;
            }
        }

        // Compare uniform attention and large logits in both output layouts.
        for (int first : {123, 2047, 8191}) {
            for (float score_scale : {0.0f, 16.0f}) {
                const auto reference = run(false, first, 3, -1, true, score_scale);
                const auto candidate = run(true, first, 3, -1, true, score_scale);
                if (reference != candidate)
                    throw std::runtime_error("scaled BF16 comparison failed at pos=" +
                                             std::to_string(first) +
                                             " scale=" + std::to_string(score_scale));
                ++exact_cases;
            }
        }

        // Poison each query row's future within the same Verify group, which keeps the union read live.
        int causal_cases = 0;
        for (int first : {0, 127, 2047, 8191, 16383, 32767, 65535}) {
            for (int m : {2, 3, 4, 5, 7, 8, 9, 15, 16}) {
                const auto original = run(true, first, m, -1, true);
                for (int row = 0; row < m - 1; ++row) {
                    const int future_rows = m - row - 1;
                    const size_t offset = static_cast<size_t>(first + row + 1) * heads_kv * dim;
                    const size_t count = static_cast<size_t>(future_rows) * heads_kv * dim;
                    std::vector<uint16_t> poison_key(count, bf16(9.0f));
                    std::vector<uint16_t> poison_value(count, bf16(13.0f));
                    l0.h2d(static_cast<uint16_t*>(d_key) + offset, poison_key.data(), count * sizeof(uint16_t));
                    l0.h2d(static_cast<uint16_t*>(d_value) + offset, poison_value.data(), count * sizeof(uint16_t));
                    const auto result = run(true, first, m, -1, true);
                    const auto earlier_end = original.begin() + static_cast<size_t>(row + 1) * heads_q * dim;
                    if (!std::equal(original.begin(), earlier_end, result.begin()) || original == result)
                        throw std::runtime_error("causal poison test failed at pos=" + std::to_string(first) +
                                                 " M=" + std::to_string(m) + " row=" + std::to_string(row));
                    l0.h2d(static_cast<uint16_t*>(d_key) + offset, key.data() + offset, count * sizeof(uint16_t));
                    l0.h2d(static_cast<uint16_t*>(d_value) + offset, value.data() + offset, count * sizeof(uint16_t));
                    l0.sync();
                    ++causal_cases;
                }

                // Tokens outside the Verify batch cannot affect any query.
                const size_t offset = static_cast<size_t>(first + m) * heads_kv * dim;
                const std::vector<uint16_t> poison(max_rows * heads_kv * dim, unwritten_bf16);
                const size_t bytes = poison.size() * sizeof(uint16_t);
                l0.h2d(static_cast<uint16_t*>(d_key) + offset, poison.data(), bytes);
                l0.h2d(static_cast<uint16_t*>(d_value) + offset, poison.data(), bytes);
                if (run(true, first, m, -1, true) != original)
                    throw std::runtime_error("post-batch KV affected output at pos=" + std::to_string(first) +
                                             " M=" + std::to_string(m));
                l0.h2d(static_cast<uint16_t*>(d_key) + offset, key.data() + offset, bytes);
                l0.h2d(static_cast<uint16_t*>(d_value) + offset, value.data() + offset, bytes);
                l0.sync();
                ++causal_cases;
            }
        }
        std::printf("PASS: %d BF16 comparisons and %d causal poison cases.\n", exact_cases, causal_cases);

        if (!l0.ts_enabled_) return 0;
        for (int first : {64, 512, 1024, 2048, 8192, 16384, 32768}) {
            for (int m : {1, 2, 4, 8, 16}) {
                for (int i = 0; i < 2; ++i) {
                    run(false, first, m, -1, false);
                    run(true, first, m, -1, false);
                }
                for (int r = 0; r < 11; ++r) {
                    run(r % 2, first, m, r, false);
                    run(!(r % 2), first, m, r, false);
                }
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
