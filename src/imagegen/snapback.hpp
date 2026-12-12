// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace xe2::imagegen {

// Single frame, interleaved HWC sRGB in [0,1]. Alpha, when present,
// is straight (unassociated), stored in a separate HW plane.
struct Image {
    int height = 0, width = 0;
    std::vector<float> rgb, alpha{};
};

struct Mask {
    int height = 0, width = 0;
    std::vector<float> values;
};

enum class MaskChannel { Alpha, Red, Green, Blue };
enum class Resize { Bicubic, Area, Nearest, Bilinear };

struct SnapbackOptions {
    float change_threshold = 15.f;  // 0..255
    float blur = 8.f;               // standard deviation, pixels
    float feather = 60.f;           // blend radius, pixels
    bool shade_match = true;
};

Image load_image(const std::filesystem::path& path);
void save_png(const std::filesystem::path& path, const Image& image);
Image decoder_image(std::span<const uint16_t> bf16_hwc, int height = 1024, int width = 1024);
// LoadImageMask uses transparency (1 - alpha) or one of the RGB channels.
Mask image_mask(const Image& image, MaskChannel channel = MaskChannel::Alpha);
Image resize_image(const Image& image, int height, int width, Resize mode = Resize::Bicubic);
// Feed unquantized decoder_image() pixels. Like Ideogram46Snapback, this
// processes one RGB edit against the first reference and emits RGB only.
Image snapback(const Image& image, const Image& reference, const SnapbackOptions& options = {},
               const Mask* mask = nullptr);

} // namespace xe2::imagegen
