// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once

#include "block.hpp"
#include "host_util.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

namespace xe2::imagegen {

// Invert Ideogram46.process_in in FP32, then the Flux2 VAE batch
// normalization in BF16. Comfy rounds each operation before the next.
inline std::vector<uint16_t> unpack_vae(std::span<const float> packed, const SafetensorsStore& vae,
                                       std::span<const float> scale, std::span<const float> shift,
                                       int width = 1024, int height = 1024) {
    const int image_rows = int(IdeogramGeometry(width, height).image_rows());
    static_assert(std::endian::native == std::endian::little);
    if (packed.size() != size_t(image_rows) * 128 || scale.size() != 128 || shift.size() != 128)
        throw std::invalid_argument("invalid packed latent or normalization dimensions");
    auto statistics = [&](const char* key) {
        const auto& t = vae.get(key);
        std::array<float, 128> v;
        if (t.dtype != "F32" || t.shape != Shape{128} || t.nbytes != sizeof(v))
            throw std::invalid_argument(std::string("invalid VAE statistics: ") + key);
        std::memcpy(v.data(), t.data, sizeof(v));
        return v;
    };
    auto to_bf16 = [](float x) {
        const uint16_t bits = f32_to_bf16_rn(x);
        if (!std::isfinite(x) || !std::isfinite(from_bf16(bits)))
            throw std::invalid_argument("nonfinite VAE latent or statistics");
        return bits;
    };
    auto rounded = [&](float x) { return from_bf16(to_bf16(x)); };
    auto mean = statistics("bn.running_mean");
    auto stddev = statistics("bn.running_var");
    for (int k = 0; k < 128; ++k) {
        if (!(scale[k] > 0) || !std::isfinite(scale[k]) || !std::isfinite(shift[k]) || stddev[k] < 0)
            throw std::invalid_argument("invalid VAE normalization parameters");
        mean[k] = rounded(mean[k]);
        const float adjusted = rounded(rounded(stddev[k]) + 1.0e-4f);
        stddev[k] = rounded(std::sqrt(adjusted));
    }

    // DiT order [y,x,dy,dx,c], statistics [c,dy,dx], decoder [2y+dy,2x+dx,c].
    std::vector<uint16_t> nhwc(packed.size());
    for (int row = 0; row < image_rows; ++row) {
        for (int p = 0; p < 4; ++p) {
            const int y = 2 * (row / (width/16)) + p / 2;
            const int x = 2 * (row % (width/16)) + p % 2;
            for (int c = 0; c < 32; ++c) {
                const int k = c * 4 + p;
                const float v = packed[row * 128 + p * 32 + c];
                const float z = rounded((v - shift[k]) / scale[k]);
                nhwc[(y * (width/8) + x) * 32 + c] = to_bf16(rounded(z * stddev[k]) + mean[k]);
            }
        }
    }
    return nhwc;
}

// Comfy's VAE postprocessing operates on FP32 output. SaveImage truncates
// the clamped, scaled values to bytes, so e.g. a decoder zero maps to 127.
inline std::vector<uint8_t> rgb8(std::span<const uint16_t> rgb) {
    if (rgb.size() != 1024 * 1024 * 3)
        throw std::invalid_argument("expected BF16 HWC 1024x1024 RGB");
    std::vector<uint8_t> bytes(rgb.size());
    for (size_t i = 0; i < rgb.size(); ++i) {
        const float value = from_bf16(rgb[i]);
        if (!std::isfinite(value)) throw std::invalid_argument("nonfinite RGB");
        bytes[i] = static_cast<uint8_t>(255.f * std::clamp((value + 1.f) * 0.5f, 0.f, 1.f));
    }
    return bytes;
}

} // namespace xe2::imagegen
