// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "cohere_asr.hpp"
#include "l0_runtime.hpp"
#include <chrono>
#include <fstream>
#include <iostream>

static std::vector<float> read_clip(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    auto n = in.tellg();
    if (n < 640 || n > xe2::CohereAsrNano::max_samples * 2 || n % 2 != 0)
        throw std::invalid_argument("Expected a bounded mono PCM16LE clip");
    in.seekg(0);
    std::vector<int16_t> pcm(n / 2);
    if (!in.read(reinterpret_cast<char*>(pcm.data()), n)) throw std::runtime_error("Cannot read clip");
    std::vector<float> audio;
    for (auto x : pcm) audio.push_back(x / 32768.f);
    return audio;
}

int main(int argc, char** argv) try {
    using namespace xe2;
    using Clock = std::chrono::steady_clock;
    if (argc < 5 || (argc - 3) % 2)
        throw std::invalid_argument("kernels checkpoint [auto|de|en clip.s16le]...");
    L0Runtime rt;
    CohereAsrNano::Modules m{rt.load_module(argv[1], "xe2_ops"), rt.load_module(argv[1], "qwen4_vision"),
                             rt.load_module(argv[1], "qwen4_ops_decode128",
                                            "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt"),
                             rt.load_module(argv[1], "minicpmo55_ops"),
                             rt.load_module(argv[1], "muse_glimmer_ops")};
    CohereAsrNano asr(rt, m, argv[2]);
    std::cout << "allocated MiB " << asr.vram_bytes() / 1048576 << std::endl;
    std::string first;
    for (int i = 3; i < argc; i += 2) {
        auto audio = read_clip(argv[i + 1]);
        auto start = Clock::now();
        auto text = asr.transcribe(audio, argv[i]);
        std::cout << "segment " << (i - 1) / 2 << " " << argv[i] << " ms "
                  << std::chrono::duration<double, std::milli>(Clock::now() - start).count() << " " << text
                  << std::endl;
        if (i == 3) first = text;
    }
    if (first.empty() || first != asr.transcribe(read_clip(argv[4]), argv[3]))
        throw std::runtime_error("nonempty fixture or repeatability check failed");
    std::puts("PASS repeatable first caption after segment reuse");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
