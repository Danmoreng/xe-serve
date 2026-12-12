// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Real Qwen4 MTP differential test. Usage: test_pair_gpu KERNELS MODEL NGRAM MTP_WEIGHTS [DEVICE]
#include "qwen4_model.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using Engine = xe2::Qwen4Engine;
using Lane = Engine::MtpLane;
struct Result {
    int greedy = -1;
    std::array<int, 64> ids{};
    std::array<float, 64> vals{};
    std::vector<uint16_t> logits, chain;
};

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

int main(int argc, char** argv) {
    if (argc != 5 && argc != 6) {
        std::fprintf(stderr, "Usage: %s KERNELS MODEL NGRAM MTP_WEIGHTS [DEVICE]\n", argv[0]);
        return 2;
    }
    try {
        setenv("XE_MTP_DRAFT_PAIR", "1", 1);
        setenv("XE_MTP_WEIGHTS", argv[4], 1);
        setenv("XE_NGRAM_RESIDENCY", "nvme", 1);
        xe2::L0Runtime runtime(argc == 6 ? std::stoi(argv[5]) : 0);
        Engine engine(runtime, argv[1], argv[2], argv[3], 128, 128, 0, 1, nullptr, {},
                      xe2::Q4KvLayout::symmetric(xe2::Q4KvQuant::Int8));
        engine.init_slot_pool(2);
        check(engine.can_pair_mtp() && engine.has_shadow_lm_head_, "Requires paired replay and a shadow head");
        const int n = engine.lm_head_draft_.N, hc = engine.cfg_.hc_dim();
        check(n >= 64 && n <= engine.cfg_.vocab_size / 2, "Two shadow rows must fit");
        std::printf("Testing two MTP lanes, N=%d, HC=%d, K=3\n", n, hc);
        // Runtime-owned pinned staging survives a failed DMA. Never reuse before sync.
        auto* host = static_cast<uint16_t*>(runtime.alloc_host(2 * sizeof(uint16_t) * std::max(n, hc)));
        auto read_row = [&](void* base, int width, int row) {
            runtime.d2h(host, static_cast<uint16_t*>(base) + row * width, width * sizeof(uint16_t));
            runtime.sync();
            return std::vector<uint16_t>(host, host + width);
        };
        int checked = 0, sampled = 0;
        for (int first : {0, 1}) for (bool topk : {false, true}) for (int trial = 0; trial < 4; ++trial) {
            // Different histories and lengths, including a replay with new input on the same graph.
            const int count[2]{trial == 1 ? 4 : trial == 2 ? 3 : 1, trial == 1 ? 2 : 4};
            const int offset[2]{0, count[0]};
            int slots[8]{}, source[8]{}, shifted[8]{}, positions[8]{}, next[8]{};
            for (int i = 0; i < 2; ++i) for (int j = 0; j < count[i]; ++j) {
                const int r = offset[i] + j;
                slots[r] = first ^ i;
                positions[r] = j;
                source[r] = 100 + 311 * i + trial * 17 + j;
                shifted[r] = source[r] + 1;
            }
            auto prepare = [&] {
                engine.reset_slot(0);
                engine.reset_slot(1);
                // The real multi-slot target writes each slot's saved HC rows for proposal zero.
                engine.forward_slots_batch(slots, source, positions, count[0] + count[1], next, false, true);
            };
            std::array<std::array<Result, 3>, 2> ref;
            int pos[2][3]{};
            auto lane = [&](int i, int d) -> Lane {
                if (!d) return {first ^ i, shifted + offset[i], positions + offset[i], count[i]};
                pos[i][d] = count[i] + d - 1;
                return {first ^ i, &ref[i][d - 1].greedy, &pos[i][d], 1};
            };
            prepare();
            for (int i = 0; i < 2; ++i) {
                engine.select_slot(first ^ i);
                engine.copy_slot_mtp_h(first ^ i, count[i]);
                for (int d = 0; d < 3; ++d) {
                    auto& r = ref[i][d];
                    const Lane in = lane(i, d);
                    engine.mtp_forward(in.tokens, in.positions, in.rows, d == 0, &r.greedy, true, topk);
                    check(r.greedy >= 0 && r.greedy < n, "Invalid reference token");
                    if (topk) {
                        engine.read_topk_logits(1, 64, r.vals.data(), r.ids.data());
                        check(std::isfinite(r.vals[0]) && r.ids[0] == r.greedy, "Invalid reference top-64");
                    }
                    r.logits = read_row(engine.d_draft_logits_bf16_, n, 0);
                    r.chain = read_row(engine.d_mtp_h_, hc, 0);
                }
            }
            prepare();
            for (int d = 0; d < 3; ++d) {
                // Both single-row heads overwrite row zero only. A NaN sentinel
                // surviving in row one therefore catches a silent M=1 fallback.
                std::fill_n(host, 2 * n, uint16_t{0x7fc0});
                runtime.h2d(engine.d_draft_logits_bf16_, host, 2 * n * sizeof(uint16_t));
                runtime.sync();
                std::array<Lane, 2> inputs{lane(0, d), lane(1, d)};
                int greedy[2]{-1, -1}, ids[128]{};
                float vals[128]{};
                const auto before = runtime.submit_seq_;
                engine.mtp_forward_pair(inputs, d == 0, greedy, topk);
                check(runtime.submit_seq_ == before + 1, "Expected one submission per paired depth");
                check(engine.topk_ready_ == topk, "Incorrect top-k readback mode");
                if (topk) engine.read_topk_logits(2, 64, vals, ids);
                for (int i = 0; i < 2; ++i) {
                    const auto& r = ref[i][d];
                    const auto logits = read_row(engine.d_draft_logits_bf16_, n, i);
                    const auto chain = read_row(engine.d_mtp_h_, hc, i);
                    const bool top_ok = !topk || (std::memcmp(ids + 64 * i, r.ids.data(), 64 * sizeof(int)) == 0 &&
                                                  std::memcmp(vals + 64 * i, r.vals.data(), 64 * sizeof(float)) == 0);
                    const bool sentinel = std::all_of(logits.begin(), logits.end(), [](uint16_t v){ return v == 0x7fc0; });
                    if (sentinel || greedy[i] != r.greedy || !top_ok || logits != r.logits || chain != r.chain) {
                        std::fprintf(stderr, "FAIL first=%d trial=%d d=%d lane=%d greedy=%d/%d topk=%d top_ok=%d "
                                     "bf16_ok=%d chain_ok=%d untouched=%d\n", first, trial, d, i, greedy[i], r.greedy,
                                     topk, top_ok, logits == r.logits, chain == r.chain, sentinel);
                        throw std::runtime_error("M=2 shadow head missing or mismatched");
                    }
                    ++checked;
                    sampled += topk;
                }
            }
        }
        runtime.free_host(host);
        std::printf("PASS M=2 shadow head, %d greedy + full BF16 logits + HC rows, %d byte-exact top-64 rows\n",
                    checked, sampled);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
