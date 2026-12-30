// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstdint>
#include <numbers>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace xe2::cohere {
inline uint16_t bf16(float x) {
    auto u = std::bit_cast<uint32_t>(x);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Reference frontend: symmetric Hann(400), centered zero-padded 512 FFT,
// power spectrum and area-normalized Slaney triangles, 0 to 8 kHz.
// Only floor(samples/160) frames take part in the sample variance.
class LogMel {
    static constexpr int size = 512, bins = 128;
    using Complex = std::complex<float>;
    struct Filter {
        int begin = 0;
        std::vector<float> weights;
    };
    std::array<Filter, bins> filters;
    std::array<float, 400> window{};
    std::array<Complex, size / 2> twiddle{};
    std::array<int, size> reverse{};

    void transform(std::array<Complex, size>& x) const {
        for (int step = 1; step < size; step *= 2) {
            for (int i = 0; i < size; i += step * 2) {
                for (int j = 0; j < step; ++j) {
                    const auto a = x[i + j];
                    const auto b = x[i + j + step] * twiddle[j * (size / 2 / step)];
                    x[i + j] = a + b;
                    x[i + j + step] = a - b;
                }
            }
        }
    }

  public:
    LogMel() {
        for (int i = 0; i < size; ++i) {
            reverse[i] = (reverse[i / 2] >> 1) | ((i & 1) << 8);
            if (i < size / 2) twiddle[i] = std::polar(1.f, float(-2 * std::numbers::pi * i / size));
            if (i < 400) window[i] = float(.5 - .5 * std::cos(2 * std::numbers::pi * i / 399));
        }
        const double step = std::log(6.4) / 27;
        const double upper = 15 + std::log(8.) / step;
        auto edge = [&](int n) {
            double mel = n * upper / (bins + 1);
            return mel <= 15 ? mel * (200. / 3) : 1000 * std::exp(step * (mel - 15));
        };
        for (int b = 0; b < bins; ++b) {
            const double a = edge(b), m = edge(b + 1), z = edge(b + 2);
            auto& f = filters[b];
            for (int k = 0; k <= size / 2; ++k) {
                const double hz = 16000. * k / size;
                if (hz <= a || hz >= z) continue;
                if (f.weights.empty()) f.begin = k;
                f.weights.push_back(float(std::min((hz - a) / (m - a), (z - hz) / (z - m)) * 2 / (z - a)));
            }
        }
    }
    std::vector<uint16_t> operator()(std::span<const float> pcm) const {
        if (pcm.size() < 320 || pcm.size() > 545 * 512)
            throw std::invalid_argument("Cohere: segment length out of range");
        int n = int(pcm.size()), frames = n / 160;
        std::vector<float> samples(n), output(frames * bins);
        // Same seed and sigma as the processor. The native normal generator
        // does not claim sample-for-sample identity with other runtimes.
        std::mt19937 rng(n);
        std::normal_distribution<float> dither(0, 1e-5f);
        float previous = 0;
        for (int i = 0; i < n; ++i) {
            if (!(pcm[i] >= -1 && pcm[i] <= 1))
                throw std::invalid_argument("Cohere: expected normalized PCM");
            float sample = pcm[i] + dither(rng);
            samples[i] = sample - .97f * previous;
            previous = sample;
        }
        for (int t = 0; t < frames; ++t) {
            std::array<Complex, size> x{};
            for (int j = 0; j < 400; ++j) {
                int i = t * 160 + j - 200;
                if (i >= 0 && i < n) x[reverse[j + 56]] = window[j] * samples[i];
            }
            transform(x);
            std::array<float, size / 2 + 1> power;
            for (int k = 0; k <= size / 2; ++k) power[k] = std::norm(x[k]);
            for (int b = 0; b < bins; ++b) {
                const auto& f = filters[b];
                float energy = 0;
                for (size_t j = 0; j < f.weights.size(); ++j) energy += power[f.begin + j] * f.weights[j];
                output[t * bins + b] = std::log(energy + 0x1p-24f);
            }
        }
        std::vector<uint16_t> result(output.size());
        for (int b = 0; b < bins; ++b) {
            double mean = 0, ss = 0;
            for (int t = 0; t < frames; ++t) mean += output[t * bins + b];
            mean /= frames;
            for (int t = 0; t < frames; ++t) {
                double d = output[t * bins + b] - mean;
                ss += d * d;
            }
            double inv = 1. / (std::sqrt(ss / (frames - 1)) + 1e-5);
            for (int t = 0; t < frames; ++t)
                result[t * bins + b] = bf16(float((output[t * bins + b] - mean) * inv));
        }
        return result;
    }
};
} // namespace xe2::cohere
