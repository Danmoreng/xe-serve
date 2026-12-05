#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace xe2 {

class L0Runtime;

struct Qwen4Image {
    int rows = 0;
    int grid_h = 0;
    int grid_w = 0;
    std::vector<uint16_t> embeddings;
    // SHA-256 of the original encoded image bytes.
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

// The HTTP server serializes encoding and decoder use of the shared runtime.
class Qwen4VisionEncoder {
public:
    Qwen4VisionEncoder(L0Runtime& l0, const std::string& kernels, const std::string& checkpoint);
    ~Qwen4VisionEncoder();
    Qwen4Image encode(std::string_view data_url);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

Qwen4VisionPrompt expand_qwen4_images(std::vector<int32_t>& tokens,
                                     std::vector<Qwen4Image> images, int max_seq);

} // namespace xe2
