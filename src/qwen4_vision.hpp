#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace xe2 {

struct Qwen4Image {
    int rows = 0;
    int grid_h = 0;
    int grid_w = 0;
    std::vector<uint16_t> embeddings;
    // SHA-256 of the original encoded image bytes, sent by the trusted local encoder.
    std::array<unsigned char, 32> digest{};
};

struct Qwen4ImageSpan {
    int start;
    Qwen4Image image;
};

struct Qwen4ImageKey {
    int start;
    int grid_h;
    int grid_w;
    std::array<unsigned char, 32> digest;

    bool operator==(const Qwen4ImageKey&) const = default;
};

struct Qwen4VisionPrompt {
    std::vector<Qwen4ImageSpan> images;

    static constexpr int hidden_size = 2048;
    static constexpr int image_token = 248056;
    static constexpr int vision_start = 248053;
    static constexpr int vision_end = 248054;

    std::vector<int> rope_positions(int max_seq) const;
    const uint16_t* embedding_at(int position) const;
    std::vector<Qwen4ImageKey> image_keys() const;
};

Qwen4Image encode_qwen4_image(const std::string& socket, const std::string& data_url);
Qwen4VisionPrompt expand_qwen4_images(std::vector<int32_t>& tokens,
                                     std::vector<Qwen4Image> images, int max_seq);

} // namespace xe2
