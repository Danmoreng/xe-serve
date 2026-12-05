#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace xe2::qwen4_vision {

inline constexpr int patch = 16;
inline constexpr int merge = 2;
inline constexpr int temporal = 2;
inline constexpr int patch_width = 3 * temporal * patch * patch;
inline constexpr int hidden = 1152;
inline constexpr int heads = 16;
inline constexpr int head_dim = hidden / heads;
inline constexpr int position_side = 48;
inline constexpr int intermediate = 4304;
inline constexpr int padded_intermediate = 4320;
inline constexpr int depth = 27;
inline constexpr int output = 2048;
inline constexpr int tokens_per_merge = merge * merge;
inline constexpr int max_image_rows = 1024;
inline constexpr int max_patches = tokens_per_merge * max_image_rows;

using Digest = std::array<unsigned char, 32>;

struct ImageInput {
    int grid_h, grid_w;
    std::vector<uint16_t> patches;
    Digest digest;
};

struct VisionPositions {
    std::vector<std::array<int, 4>> indices;
    std::vector<std::array<float, 4>> weights;
    std::vector<std::array<float, 2>> rope;
};

std::array<int, 2> smart_resize(int height, int width);
ImageInput preprocess_rgb(const uint8_t* rgb, int height, int width);
ImageInput preprocess_image(std::string_view data_url);
VisionPositions make_positions(int grid_h, int grid_w);

// The span is valid only for the duration of the callback.
using WeightSink = std::function<void(const std::string&, std::span<const uint16_t>)>;
void load_weights(const std::string& checkpoint, const WeightSink& upload);

} // namespace xe2::qwen4_vision
