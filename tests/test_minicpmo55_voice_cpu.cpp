// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "minicpmo55_voice_dsp.hpp"

#include <cassert>
#include <limits>

using namespace xe2::voice55;

template <class F> void reject(F&& f) {
    try {
        f();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("expected rejection");
}

int main() {
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<int32_t> codes{0, 4218, 6521, 6560};
    validate_codes(codes, false);
    validate_codes({}, true);
    reject([&] { validate_codes({}, false); });
    reject([&] { validate_codes({codes.data(), 3}, false); });
    codes[1] = -1;
    reject([&] { validate_codes(codes, true); });
    codes[1] = 6561;
    reject([&] { validate_codes(codes, true); });
    codes.assign(29, 0);
    reject([&] { validate_codes(codes, false); });

    Spectrum transform;
    for (int frames : {9, 17, 121, 601, 1201}) {
        std::vector<float> waveform(4 * (frames - 1));
        for (size_t i = 0; i < waveform.size(); ++i)
            waveform[i] = 0.1f * std::cos(i * 0.03f) + 0.4f * std::sin(i * 0.7f);
        auto spectrum = transform.stft(waveform, frames);
        auto restored = transform.istft(spectrum, false);
        assert(restored.size() == waveform.size());
        for (size_t i = 0; i < waveform.size(); ++i) assert(std::abs(waveform[i] - restored[i]) < 3e-7f);
        reject([&] { transform.stft(waveform, frames + 1); });
        spectrum.front() = nan;
        reject([&] { transform.istft(spectrum, true); });
    }
    reject([&] { transform.istft({}, false); });
    reject([&] { transform.stft({}, 1); });
    std::vector<float> predicted(18 * 20, 42.f);
    auto clipped = transform.istft(predicted, true);
    for (float sample : clipped) assert(std::abs(sample) <= 0.99f);

    std::vector<float> whole, parts;
    std::array<float, 7> pitch{0, 140, 196, 10, 300, 232, 0};
    Excitation one, split;
    one.append(whole, pitch);
    split.append(parts, {pitch.data(), 2});
    split.append(parts, {pitch.data() + 2, 5});
    assert(whole == parts && split.phase == one.phase);
    assert(parts.size() == 70 && parts[0] == 0 && parts[19] == 0.003f);
    // Causal CV3 takes the sine after one whole hop. In particular a
    // 200 Hz row has four full cycles, then the 137.5 Hz row ends at .75.
    Excitation causal;
    std::array<float, 2> hz{200.f, 137.5f};
    std::vector<float> harmonic;
    causal.append(harmonic, hz);
    for (int k = 0; k < 9; ++k) {
        assert(std::abs(harmonic[k]) < 3e-6f);
        const double ref = .1 * std::sin((k + 1) * .75 * 2 * std::numbers::pi);
        assert(std::abs(harmonic[k + 10] - ref) < 3e-6);
    }
    split = {};
    parts.clear();
    split.append(parts, pitch);
    assert(parts == whole);
    reject([&] { one.append(whole, {&nan, 1}); });

    Seam seam;
    std::vector<float> wave(9600, 1.0f);
    seam.arm(6, 30, 3840);
    seam.apply({wave.data(), 6600});
    seam.apply({wave.data() + 6600, 3000});
    assert(wave[6720] == 0 && wave[6000] == 1 && wave[7440] == 1);
    assert(std::abs(wave[6360] - 0.5f) < 1e-6f && wave[6360] == wave[7080]);
    reject([&] { seam.arm(-1, 30, 0); });
    reject([&] { seam.arm(6, nan, 0); });
    return 0;
}
