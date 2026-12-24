// SPDX-License-Identifier: Apache-2.0
// Run once per checkpoint. Compare the same greedy inputs, not detokenized text.
#include "muse_batch.hpp"
#include <barrier>
#include <cstdlib>
#include <future>
#include <iostream>

namespace {
constexpr int kSlots = 8, kPrefix = 4096, kOutput = 32;
using Trace = std::vector<int>;
using Wave = std::array<Trace, kSlots>;

Wave run(const char* dir, const char* kernels, const std::string& format, bool paged, bool seeded) {
    if (setenv("XE_MUSE_KV_ZEROCOPY", paged ? "1" : "0", 1))
        throw std::runtime_error("cannot select KV layout");
    xe2::MuseGlimmerOptions opt;
    opt.kernel_dir = kernels;
    opt.batch_slots = kSlots;
    opt.max_seq_len = 8192;
    xe2::MuseGlimmerModel model(dir, opt);
    if (format != xe2::muse_quant_format_name(model.config().quant_format) || model.kv_zc_enabled() != paged)
        throw std::runtime_error("checkpoint format or KV layout mismatch");
    HttpServerConfig cfg;
    cfg.max_concurrent = kSlots;
    cfg.max_seq = opt.max_seq_len;
    xe2::muse_batch::PrefixCacheOptions pc;
    pc.enabled = seeded;
    Wave result;
    xe2::muse_batch::run(model, cfg, {}, 0, false, [&](auto submit) {
        GenerateRequest request;
        request.sampling.temperature = 0;
        request.stop_on_eos = false;
        request.max_tokens = kOutput;
        for (int i = 0; i < 4332; ++i) request.prompt_ids.push_back(100 + (i * 37) % 3000);
        if (seeded) {
            auto seed = request;
            seed.prompt_ids.resize(kPrefix);
            seed.max_tokens = 1;
            if (submit(seed, [](int, auto*) { return true; }).cached_tokens != 0)
                throw std::runtime_error("seed was not cold");
        }
        std::barrier ready(kSlots);
        std::array<std::future<GenerateStats>, kSlots> jobs;
        for (int i = 0; i < kSlots; ++i) {
            jobs[i] = std::async(std::launch::async, [&, i] {
                auto row = request;
                row.prompt_ids.back() += i;
                ready.arrive_and_wait();
                return submit(row, [&](int token, auto*) { result[i].push_back(token); return true; });
            });
        }
        for (int i = 0; i < kSlots; ++i) {
            auto stats = jobs[i].get();
            std::cout << format << " paged=" << paged << " seeded=" << seeded << " row=" << i
                      << " cached=" << stats.cached_tokens << " ids:";
            for (int id : result[i]) std::cout << ' ' << id;
            std::cout << std::endl;
            if (stats.cached_tokens != (seeded ? kPrefix : 0) || result[i].size() != kOutput)
                throw std::runtime_error("unexpected cache depth or generation length");
        }
        return 0;
    }, xe2::muse_batch::NoEvents{}, pc);
    return result;
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: test_muse_prefix_gpu MODEL KERNELS EXPECTED_FORMAT\n";
        return 2;
    }
    const auto baseline = run(argv[1], argv[2], argv[3], false, false);
    const auto cold = run(argv[1], argv[2], argv[3], true, false);
    const auto warm = run(argv[1], argv[2], argv[3], true, true);
    if (baseline != cold || baseline != warm) {
        std::cerr << "Muse prefix token mismatch; compare per-row traces\n";
        return 1;
    }
    return 0;
}
