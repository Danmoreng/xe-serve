// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Causal CV3 streaming geometry from OpenBMB's MiniCPM-o-5_5 Token2wav.
// Only host-format DSP is done here. Learned convolutions run on Level Zero.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>

namespace xe2::voice55 {

inline void require_finite(std::span<const float> data) {
    for (float v : data)
        if (!std::isfinite(v)) throw std::runtime_error("Token2wav: non-finite signal");
}

inline void validate_codes(std::span<const int32_t> codes, bool final) {
    if (codes.size() > 28 || (!final && codes.size() <= 3))
        throw std::invalid_argument("Token2wav: invalid lookahead or chunk length");
    for (int32_t id : codes)
        if (id < 0 || id >= 6561) throw std::invalid_argument("Token2wav: invalid acoustic code");
}

// Centered, periodic Hann STFT. The small (16,4) transform is shared
// by the excitation and ISTFT output. Spectral rows are [real, imaginary].
struct Spectrum {
    float hann[16]{}, re[9][16]{}, im[9][16]{};

    Spectrum() {
        for (int j = 0; j < 16; ++j) {
            double theta = 2 * std::numbers::pi * j / 16;
            hann[j] = static_cast<float>(0.5 - 0.5 * std::cos(theta));
            for (int k = 0; k < 9; ++k) {
                re[k][j] = static_cast<float>(std::cos(theta * k));
                im[k][j] = static_cast<float>(std::sin(theta * k));
            }
        }
    }

    std::vector<float> stft(std::span<const float> samples, int frames) const {
        const int length = static_cast<int>(samples.size());
        if (length <= 8 || frames <= 0 || frames > 1 + length / 4)
            throw std::invalid_argument("Token2wav: invalid source span");
        std::vector<float> result(18 * frames);
        for (int t = 0; t < frames; ++t) {
            float buf[16];
            for (int j = 0; j < 16; ++j) {
                int i = std::abs(t * 4 + j - 8);
                if (i >= length) i = 2 * length - 2 - i;
                buf[j] = samples[i] * hann[j];
            }
            for (int k = 0; k <= 8; ++k) {
                float a = 0, b = 0;
                for (int j = 0; j < 16; ++j) {
                    a += buf[j] * re[k][j];
                    b -= buf[j] * im[k][j];
                }
                result[t * 18 + k] = a;
                result[t * 18 + k + 9] = b;
            }
        }
        return result;
    }

    std::vector<float> istft(std::span<const float> spectrum, bool predicted) const {
        if (spectrum.size() % 18 || spectrum.size() < 36)
            throw std::invalid_argument("Token2wav: invalid spectrum");
        require_finite(spectrum);
        int n = static_cast<int>(spectrum.size() / 18);
        std::vector<float> out((n - 1) * 4), norm(out.size());
        for (int t = 0; t < n; ++t) {
            float a[9], b[9];
            for (int k = 0; k <= 8; ++k) {
                float x = spectrum[t * 18 + k], y = spectrum[t * 18 + k + 9];
                if (predicted) {
                    float mag = std::min(std::exp(x), 100.f), phase = std::sin(y);
                    x = mag * std::cos(phase);
                    y = mag * std::sin(phase);
                }
                float scale = (k == 0 || k == 8) ? 1.f : 2.f;
                a[k] = scale * x;
                b[k] = scale * y;
            }
            for (int j = 0; j < 16; ++j) {
                int i = t * 4 + j - 8;
                if (i < 0 || i >= static_cast<int>(out.size())) continue;
                float z = 0;
                for (int k = 0; k <= 8; ++k) z += a[k] * re[k][j] - b[k] * im[k][j];
                out[i] += z * hann[j];
                norm[i] += hann[j] * hann[j];
            }
        }
        for (size_t i = 0; i < out.size(); ++i) {
            out[i] /= 16 * norm[i];
            if (predicted) out[i] = std::clamp(out[i], -0.99f, 0.99f);
        }
        require_finite(out);
        return out;
    }
};

// One phase value per harmonic. Keep the accumulator in host double precision
// across chunks without introducing Float64 into portable SPIR-V.
struct Excitation {
    std::array<double, 9> phase{};
    // Each row is the 9 voiced harmonics and the noise amplitude.
    // Causal CV3 takes the sine *after* accumulating a full hop, then
    // repeats that value at all 480 positions (bounded_vocoder._source).
    // Only the noise and learned projection are evaluated per sample.
    void append(std::vector<float>& out, std::span<const float> f0) {
        require_finite(f0);
        out.reserve(out.size() + f0.size() * 10);
        for (float pitch : f0) {
            bool voiced = pitch > 10;
            for (int k = 0; k < 9; ++k) {
                float delta = std::fmod(pitch * (k + 1) / 24000.f, 1.f);
                phase[k] = std::fmod(phase[k] + static_cast<double>(delta) * 480, 1.0);
                out.push_back(voiced ? 0.1f * static_cast<float>(std::sin(phase[k] * 2 * std::numbers::pi))
                                     : 0.f);
            }
            out.push_back(voiced ? 0.003f : 0.1f / 3);
        }
        require_finite(out);
    }
};

struct Seam {
    int64_t center = -1, position = 0;
    int radius = 0;
    void arm(int frame, float half_ms, int delay) {
        if (frame < 0 || frame > 50 || !(half_ms >= 0 && half_ms <= 120))
            throw std::invalid_argument("Token2wav: invalid seam");
        center = frame * 480 + delay;
        radius = static_cast<int>(std::round(half_ms * 24));
    }
    void apply(std::span<float> wave) {
        if (center >= 0 && radius > 0) {
            for (size_t i = 0; i < wave.size(); ++i) {
                int64_t d = std::abs(position + static_cast<int64_t>(i) - center);
                if (d >= radius) continue;
                float gain = std::sin(std::numbers::pi_v<float> * 0.5f * static_cast<float>(d) / radius);
                wave[i] *= gain * gain;
            }
        }
        position += static_cast<int64_t>(wave.size());
    }
};
} // namespace xe2::voice55
