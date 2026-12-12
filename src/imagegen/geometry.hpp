// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once

// CPU reference for batch-one Ideogram 4.6 Dev text-to-image.
// See ideogram-oss/ideogram4.6 at 8d4685d, src/ideogram4/{constants,
// sampler_configs,scheduler,pipeline_ideogram4_6}.py.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace xe2::imagegen {

inline constexpr std::array<int, 13> encoder_tap_layers{
    0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35
};

// Qwen3-VL uses 128 channels per head (64 frequency pairs), half the
// DiT head width. For image tokens only the first 20 H/W pairs interleave.
inline std::array<float, 2> qwen_rotary(const std::array<std::int32_t, 3>& pos, int bin) {
    const int axis = bin < 60 ? bin % 3 : 0;
    const float angle = pos[axis] * (1.0f / std::pow(5000000.0f, bin / 64.0f));
    return {std::cos(angle), std::sin(angle)};
}

inline void check_text_rows(std::size_t rows) {
    if (rows == 0 || rows > 2048)
        throw std::invalid_argument("Ideogram needs 1..2048 rendered text tokens");
}

struct EncoderTap {
    int layer; // Zero-based decoder block output, before the final model norm.
    std::span<const float> hidden;
};

// Keep only real text positions. The caption projector consumes [token, hidden, tap].
inline std::vector<float> interleave_encoder_taps(std::size_t text_rows, std::span<const EncoderTap> taps) {
    check_text_rows(text_rows);
    if (taps.size() != encoder_tap_layers.size())
        throw std::invalid_argument("Ideogram needs 13 Qwen3-VL activations");
    const auto elements = text_rows * 4096;
    for (std::size_t k = 0; k < taps.size(); ++k) {
        if (taps[k].layer != encoder_tap_layers[k] || taps[k].hidden.size() != elements)
            throw std::invalid_argument("wrong Ideogram encoder tap order or shape");
    }

    std::vector<float> result(elements * taps.size());
    for (std::size_t i = 0; i < elements; ++i) {
        for (std::size_t k = 0; k < taps.size(); ++k) {
            const float value = taps[k].hidden[i];
            if (!std::isfinite(value)) throw std::invalid_argument("non-finite encoder activation");
            result[i * taps.size() + k] = value;
        }
    }
    return result;
}

class IdeogramGeometry {
public:
    static constexpr std::size_t steps = 12;
    static constexpr std::size_t patch_features = 128;
    using Position = std::array<std::int32_t, 3>;

    IdeogramGeometry(int width, int height) : width_(width), height_(height) {
        if (width < 256 || height < 256 || width > 8192 || height > 8192 ||
            width % 16 || height % 16 || width > 6 * height || height > 6 * width ||
            width * height > 4096 * 4096)
            throw std::invalid_argument("unsupported Ideogram image dimensions");
    }

    std::size_t image_rows() const { return (width_ / 16) * (height_ / 16); }
    std::size_t latent_elements() const { return image_rows() * patch_features; }

    // One segment, compact text first, no padding or reference images.
    std::vector<Position> positions(std::size_t text_rows) const {
        check_text_rows(text_rows);
        std::vector<Position> result;
        result.reserve(text_rows + image_rows());
        for (int i = 0; i < static_cast<int>(text_rows); ++i)
            result.push_back({i, i, i});
        constexpr int offset = 65536;
        for (int y = 0; y < height_ / 16; ++y)
            for (int x = 0; x < width_ / 16; ++x)
                result.push_back({offset, offset + y, offset + x});
        return result;
    }

    // V4_6_TURBO_12, noise to clean. Both endpoints are clamped model
    // times, including the final Euler target. No ComfyUI sigma conversion.
    std::array<float, steps + 1> times() const {
        // The vendor constructs its uniform grid in FP32 before promoting
        // to FP64. For the one supported preset cache its interior quantiles
        // exactly: torch.special.ndtri(torch.linspace(0,1,13,dtype=torch.float32)
        //     .double())[1:-1].flip(0), converted with float.hex.
        constexpr std::array<double, steps - 1> z{
             0x1.620be95f0db7bp+0,  0x1.ef51de7ca1412p-1,  0x1.5956b87528a49p-1,
             0x1.b9108c6a59f37p-2,  0x1.aef50e260e9e8p-3,  0.0,
            -0x1.aef50e260e9e8p-3, -0x1.b91091ea7e365p-2, -0x1.5956b87528a49p-1,
            -0x1.ef51e07cef71fp-1, -0x1.620be6ece1fe0p+0
        };
        const double mu = 1.25 + 0.25 * std::log((width_ * height_) / (512.0 * 512.0));
        const double low = 1.0 / (1.0 + std::exp(0.5 * 18.0));
        const double high = 1.0 / (1.0 + std::exp(0.5 * -15.0));
        std::array<float, steps + 1> result{};
        result.front() = static_cast<float>(low);
        result.back() = static_cast<float>(high);
        for (std::size_t i = 0; i < z.size(); ++i) {
            const double t = 1.0 - 1.0 / (1.0 + std::exp(-(mu + 2.25 * z[i])));
            result[i + 1] = static_cast<float>(std::clamp(t, low, high));
        }
        return result;
    }

    // Model velocity on the output rows only. Preserve separate FP32
    // multiply and add operations even on hosts that can contract them.
    std::vector<float> euler_step(std::span<const float> latent, std::span<const float> velocity,
                                  std::size_t step) const {
        if (step >= steps || latent.size() != latent_elements() || velocity.size() != latent.size())
            throw std::invalid_argument("invalid Ideogram Euler step or tensor shape");
        const auto grid = times();
        const float delta = grid[step + 1] - grid[step];
        std::vector<float> next(latent.size());
        for (std::size_t i = 0; i < next.size(); ++i) {
            const volatile float change = velocity[i] * delta;
            next[i] = latent[i] + change;
            if (!std::isfinite(next[i])) throw std::invalid_argument("non-finite Euler result");
        }
        return next;
    }

    // Pure layout change from [32, H/8, W/8] to [H/16, W/16, 2, 2, 32].
    std::vector<float> pack_latent(std::span<const float> chw) const {
        if (chw.size() != latent_elements()) throw std::invalid_argument("wrong VAE latent size");
        std::vector<float> packed(chw.size());
        for_each_feature([&](std::size_t p, std::size_t c) {
            if (!std::isfinite(chw[c])) throw std::invalid_argument("non-finite VAE latent");
            packed[p] = chw[c];
        });
        return packed;
    }

    // Reverse the permutation. When preparing decoder input, supply the
    // vendor's LATENT_SCALE and LATENT_SHIFT from latent_norm.py in packed order.
    std::vector<float> unpack_latent(std::span<const float> packed, std::span<const float> scale = {},
                                     std::span<const float> shift = {}) const {
        if (packed.size() != latent_elements()) throw std::invalid_argument("wrong packed latent size");
        if (!scale.empty() || !shift.empty()) {
            if (scale.size() != patch_features || shift.size() != patch_features)
                throw std::invalid_argument("expected 128 latent scales and shifts");
            for (std::size_t i = 0; i < patch_features; ++i)
                if (!std::isfinite(scale[i]) || scale[i] <= 0 || !std::isfinite(shift[i]))
                    throw std::invalid_argument("invalid latent statistics");
        }
        std::vector<float> chw(packed.size());
        for_each_feature([&](std::size_t p, std::size_t c) {
            float value = packed[p];
            if (!scale.empty()) {
                const auto f = p % patch_features;
                const volatile float scaled = value * scale[f];
                value = scaled + shift[f];
            }
            if (!std::isfinite(value)) throw std::invalid_argument("non-finite decoder input");
            chw[c] = value;
        });
        return chw;
    }

private:
    int width_, height_;

    template <class Fn>
    void for_each_feature(Fn fn) const {
        const int h = height_ / 8, w = width_ / 8;
        std::size_t packed = 0;
        for (int y = 0; y < h; y += 2)
            for (int x = 0; x < w; x += 2)
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx)
                        for (int channel = 0; channel < 32; ++channel)
                            fn(packed++, (channel * h + y + dy) * w + x + dx);
    }
};

} // namespace xe2::imagegen
