// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "minicpmo55_voice.hpp"
#include "l0_runtime.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>

namespace {
using Voice = xe2::MiniCPMO55Voice;

// Check the public flush interface, including cancellation after an early
// flush, without distributing prompts, learned codes or reference audio.
void self_test(Voice& voice) {
    xe2::MiniCPMO55Token2WavFlushPolicy flush;
    auto turn = [&] {
        voice.reset();
        flush.reset_turn();
        auto first = voice.render(flush.push_codes({1709, 719, 2573, 867, 6380, 5661, 2333}, false));
        if (first.size() != 24000 ||
            std::any_of(first.begin(), first.begin() + 17280, [](float sample) { return sample != 0; }))
            throw std::runtime_error("first flush/padding");
        auto tail = voice.render(flush.push_codes({}, true));
        if (tail.size() != 14 * 480 || !voice.render(flush.push_codes({}, true)).empty())
            throw std::runtime_error("drain length");
        first.insert(first.end(), tail.begin(), tail.end());
        return first;
    };
    auto a = turn();
    voice.reset();
    flush.reset_turn();
    if (!voice.render(flush.push_codes({123}, false)).empty()) throw std::runtime_error("early emit");
    if (voice.render(flush.push_codes({}, true)).size() != 8 * 960) throw std::runtime_error("short turn");
    voice.reset();
    flush.reset_turn();
    std::vector<int32_t> codes(25, 314);
    for (int i = 0; i < 8; i++) {
        if (voice.render(flush.push_codes(codes, false)).size() != 24000)
            throw std::runtime_error("steady state length");
    }
    Voice::Batch maximum;
    maximum.emit_codes.assign(28, 314);
    maximum.is_final = true;
    const auto full = voice.render({&maximum, 1});
    if (full.size() != (8 + 56) * 480 || !std::all_of(full.begin(), full.end(), [](float x) {
            return std::isfinite(x) && std::abs(x) <= .99f;
        }))
        throw std::runtime_error("maximal 112-frame HiFT window");
    if (a != turn()) throw std::runtime_error("state leaked across reset");

    // Four non-final codes produce two mel frames. The first PCM appears
    // only in the final batch so there is no 160 ms delay on the notch.
    Voice::Batch pair[2];
    pair[0].emit_codes = {1709, 719, 2573, 867};
    pair[0].seam_notch_mel_frame = 2;
    pair[0].seam_notch_half_ms = 25.f;
    pair[1].emit_codes = {719, 2573, 867, 6380, 5661, 2333};
    pair[1].is_final = true;
    voice.reset();
    const auto plain = voice.render(pair);
    voice.reset();
    pair[0].apply_turn_start_seam_notch = true;
    if (!voice.render({pair, 1}).empty()) throw std::runtime_error("premature speech");
    const auto notched = voice.render({pair + 1, 1});
    if (notched.size() != 14 * 480 || plain.size() != notched.size() || notched[960] != 0 ||
        plain[960] == 0 || !std::equal(notched.begin() + 1560, notched.end(), plain.begin() + 1560))
        throw std::runtime_error("notch after short first chunk");
    voice.reset();
    pair[1].emit_codes = {314};
    if (voice.render({pair + 1, 1}).size() != 960) throw std::runtime_error("one-code final");
    voice.reset();
    Voice::Batch end;
    end.is_final = true;
    if (!voice.render({&end, 1}).empty() || !voice.render({&end, 1}).empty())
        throw std::runtime_error("empty end");
    voice.reset();
    // A non-final batch including three lookahead codes can delay the
    // first nonempty PCM. A later seam request uses the actual first delay.
    for (int first : {4, 10}) {
        Voice::Batch stream[2];
        stream[0].emit_codes.assign(first, 314);
        stream[1].emit_codes.assign(20 - first, 314);
        voice.reset();
        auto reference = voice.render(stream);
        auto& marker = stream[first == 4 ? 0 : 1];
        marker.apply_turn_start_seam_notch = true;
        marker.seam_notch_mel_frame = 2 * (first - 3);
        marker.seam_notch_half_ms = 25.f;
        size_t center = Voice::delay + marker.seam_notch_mel_frame * 480;
        voice.reset();
        auto wave = voice.render(stream);
        if (reference.size() != wave.size() || wave.size() <= center || reference[center] == 0 ||
            wave[center] != 0)
            throw std::runtime_error("delayed non-final seam");
    }
    voice.reset();
    Voice::Batch padded[2];
    padded[0].is_final = padded[1].is_final = true;
    padded[0].emit_codes = {314};
    padded[0].pad_audio_left_to_1s = true;
    if (voice.render(padded).size() != Voice::sample_rate) throw std::runtime_error("redundant final padding");
    voice.reset();
    Voice::Batch invalid;
    invalid.emit_codes = {1, 2, 3, 6561};
    try {
        voice.render({&invalid, 1});
        throw std::runtime_error("accepted acoustic EOS");
    } catch (const std::invalid_argument&) {
    }
    std::cerr << "PASS reset, early flush, short and long turns, max window, delayed notch, single code, "
                 "padding, drain, invalid code\n";
}
} // namespace

// Offline Level Zero replay. Each input line contains the final flag, prefix
// floor, seam frame (-1 to skip), half-ms, left pad flag, and acoustic IDs.
// Output is mono float32 at 24 kHz. No runtime model other than the voice.
int main(int argc, char** argv) try {
    using namespace std::chrono;
    const bool check = argc == 4 && std::string(argv[3]) == "--self-test";
    if (argc != 5 && !check)
        throw std::invalid_argument("kernels voice.safetensors {--self-test | batches.txt output.f32}");
    xe2::L0Runtime rt;
    auto before = steady_clock::now();
    xe2::MiniCPMO55Voice voice(rt, argv[1], argv[2]);
    std::cerr << "ready " << duration_cast<milliseconds>(steady_clock::now() - before).count() << "ms VRAM "
              << voice.vram_bytes() / (1024 * 1024) << " MiB\n";
    if (check) {
        self_test(voice);
        return 0;
    }
    std::ifstream input(argv[3]);
    std::ofstream out(argv[4], std::ios::binary);
    if (!input || !out) throw std::runtime_error("invalid input/output files");
    std::string line;
    bool reset = true;
    size_t count = 0;
    while (std::getline(input, line)) {
        xe2::MiniCPMO55Voice::Batch b;
        std::istringstream ss(line);
        if (!(ss >> b.is_final >> b.mel_floor_frames_budget >> b.seam_notch_mel_frame >>
              b.seam_notch_half_ms >> b.pad_audio_left_to_1s))
            throw std::invalid_argument("bad flush header");
        b.apply_turn_start_seam_notch = b.seam_notch_mel_frame >= 0;
        for (int code; ss >> code;) b.emit_codes.push_back(code);
        if (!ss.eof()) throw std::invalid_argument("bad code");
        before = steady_clock::now();
        if (reset) voice.reset();
        auto pcm = voice.render({&b, 1});
        reset = b.is_final;
        auto ms = duration<double, std::milli>(steady_clock::now() - before).count();
        double sq = 0;
        for (float a : pcm) {
            if (!std::isfinite(a) || std::abs(a) > 1) throw std::runtime_error("invalid PCM");
            sq += a * a;
        }
        count += pcm.size();
        out.write(reinterpret_cast<const char*>(pcm.data()), pcm.size() * sizeof(float));
        std::cerr << "codes=" << b.emit_codes.size() << " samples=" << pcm.size()
                  << " rms=" << std::sqrt(sq / std::max<size_t>(1, pcm.size())) << " ms=" << ms << "\n";
    }
    out.flush();
    if (!out || !count) throw std::runtime_error("no output");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
