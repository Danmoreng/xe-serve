// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "cohere_asr.hpp"
#include "l0_runtime.hpp"
#include "microphone_captions.hpp"
#include "silero_vad.hpp"
#include <chrono>
#include <fstream>
#include <iostream>

template <class T> std::vector<T> load(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    auto n = in.tellg();
    if (n <= 0 || n > 16000 * 2 * 120 || size_t(n) % sizeof(T))
        throw std::invalid_argument("Invalid fixture length");
    in.seekg(0);
    std::vector<T> data(size_t(n) / sizeof(T));
    if (!in.read(reinterpret_cast<char*>(data.data()), n)) throw std::runtime_error("Cannot read clip");
    return data;
}

int main(int argc, char** argv) try {
    using namespace xe2;
    using Clock = std::chrono::steady_clock;
    if (argc < 7 || (argc - 4) % 3)
        throw std::invalid_argument("kernels checkpoint vad [clip.s16le scores.f32|- count]...");
    L0Runtime rt;
    CohereAsrNano::Modules m{rt.load_module(argv[1], "xe2_ops"), rt.load_module(argv[1], "qwen4_vision"),
                             rt.load_module(argv[1], "qwen4_ops_decode128",
                                            "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt"),
                             rt.load_module(argv[1], "minicpmo55_ops"),
                             rt.load_module(argv[1], "muse_glimmer_ops")};
    CohereAsrNano asr(rt, m, argv[2]);
    SileroVad vad(rt, m.mod_mcpo_, argv[3]);
    for (int i = 4; i < argc; i += 3) {
        auto samples = load<int16_t>(argv[i]);
        std::vector<float> audio;
        for (auto x : samples) audio.push_back(x / 32768.f);
        if (audio.size() % 16000) throw std::invalid_argument("Pad the audio to full seconds");
        std::vector<float> expected, scores;
        if (std::string(argv[i + 1]) != "-") expected = load<float>(argv[i + 1]);
        int finals = 0;
        MicrophoneCaptions captions(
            [&](auto x) {
                auto p = vad.score(x);
                scores.insert(scores.end(), p.begin(), p.end());
                return p;
            },
            [&](auto x) { return asr.transcribe(x, "auto"); }, [&] { vad.reset(); });
        auto check = [&](const auto& events) {
            for (const auto& e : events) {
                if (e.id != uint64_t(finals + 1) || e.input_id.empty())
                    throw std::runtime_error("invalid revision identity");
                if (e.final) {
                    if (e.text.empty()) throw std::runtime_error("unexpected retraction");
                    ++finals;
                    std::cout << "caption " << e.id << " from " << e.input_id << " " << e.text << std::endl;
                }
            }
        };
        auto start = Clock::now();
        for (size_t j = 0; j < audio.size(); j += 16000)
            check(captions.append(std::to_string(j / 16000 + 1), {audio.data() + j, 16000}));
        check(captions.finish());
        if (!captions.finish().empty()) throw std::runtime_error("duplicate close");
        float error = 0;
        if (!expected.empty()) {
            if (expected.size() != audio.size() / 512 || scores.size() < expected.size())
                throw std::runtime_error("invalid posterior count");
            for (size_t j = 0; j < expected.size(); ++j) {
                float d = std::abs(expected[j] - scores[j]);
                if (!std::isfinite(d)) throw std::runtime_error("nonfinite posterior");
                error = std::max(error, d);
            }
        }
        std::cout << "fixture " << (i - 4) / 3 + 1 << " finals " << finals << " VAD max error " << error
                  << " ms " << std::chrono::duration<double, std::milli>(Clock::now() - start).count()
                  << std::endl;
        if (error > 1e-4f || finals != std::stoi(argv[i + 2]))
            throw std::runtime_error("endpoint regression");
    }
    std::puts("PASS VAD, segment revisions and reset");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
