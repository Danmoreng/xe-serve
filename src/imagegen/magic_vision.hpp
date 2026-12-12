// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once

#include "snapback.hpp"
#include <array>
#include <cstddef>
#include <string>

namespace xe2 {
class SafetensorsStore;
namespace imagegen {
struct Device;

// Qwen3-VL image positions are a grid of merged 2x2 ViT patches. Each
// feature matrix is row-major [height * width, 4096], widened from BF16.
struct VisionInput {
    int width = 0, height = 0;
    std::vector<float> main;
    std::array<std::vector<float>, 3> deep;
};

struct MagicReferences {
    std::vector<VisionInput> features;
    // MagicTemplates uses the original aspect ratios, never the resized
    // patch grid. Keep just the dimensions and release the decoded pixels.
    std::vector<Image> dimensions;
};

MagicReferences magic_vision(Device& gpu, const SafetensorsStore& encoder,
                             const SafetensorsStore& lora, const std::string& kernel_dir,
                             std::span<const std::filesystem::path> paths);

namespace magic_detail {
// CPU boundaries for comparing preprocessing and layout without a device.
struct Patches {
    int width, height;   // /16 patch grid before merging
    std::vector<uint16_t> data;
    int source_width, source_height;
};
Patches patches(const Image& image);
std::vector<uint16_t> transpose_adapter(std::span<const uint16_t> a, int cols, float alpha);

// Text and merged image patches share one bounded language cache.
inline constexpr int context_limit = 32768;
int context_capacity(std::size_t prefill, int max_length);
bool emit_token(int id, int past);
} // namespace magic_detail
} // namespace imagegen
} // namespace xe2
