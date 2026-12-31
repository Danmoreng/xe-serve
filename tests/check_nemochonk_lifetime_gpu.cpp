// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Manual GPU regression: the standalone model owns its Level Zero runtime.
// The server's pipeline owns a separate runtime per stage and cannot cover this path.
// Usage: check_nemochonk_lifetime_gpu <model_dir> <kernel_dir> [device]

#include "nemochonk_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        std::fprintf(stderr, "usage: %s <model_dir> <kernel_dir> [device]\n", argv[0]);
        return 2;
    }
    try {
        xe2::NemoChonkOptions opt;
        opt.kernel_dir = argv[2];
        if (argc == 4) opt.device = std::atoi(argv[3]);
        opt.mtp_disable = true;
        opt.max_seq_len = 8192;
        opt.expert_host_bytes = 24ULL << 30;
        {
            xe2::NemoChonkModel model(argv[1], opt);
            model.reset();
            std::vector<float> logits;
            model.forward({1, 1000}, 0, &logits, true);
            if (logits.size() != 2ULL * model.config().vocab_size ||
                !std::all_of(logits.begin(), logits.end(), [](float v) { return std::isfinite(v); })) {
                std::fprintf(stderr, "expected two complete rows of finite logits\n");
                return 1;
            }
        }
        std::puts("PASS check_nemochonk_lifetime_gpu");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "NemoChonk lifetime check: %s\n", e.what());
        return 1;
    }
}
