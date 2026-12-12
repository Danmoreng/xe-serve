// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once

#include "pixel_math.hpp"
#include <png.h>
#include <cerrno>
#include <cstdio>
#include <filesystem>
#include <system_error>

namespace xe2::imagegen {

inline void save_png(const std::filesystem::path& path, std::span<const uint16_t> rgb) {
    const auto bytes = rgb8(rgb);
    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    image.width = image.height = 1024;
    image.format = PNG_FORMAT_RGB;
    auto* out = std::fopen(path.c_str(), "wbx");
    if (!out) throw std::system_error(errno, std::generic_category(), "create PNG " + path.string());
    const bool written = png_image_write_to_stdio(&image, out, 0, bytes.data(), 0, nullptr);
    const bool closed = std::fclose(out) == 0;
    png_image_free(&image);
    if (!written || !closed) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        throw std::runtime_error(std::string("failed to write PNG: ") +
                                 (written ? "flush failed" : image.message));
    }
}

} // namespace xe2::imagegen
