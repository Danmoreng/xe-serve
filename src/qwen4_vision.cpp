#include "qwen4_vision.hpp"

#include <algorithm>
#include <stdexcept>

namespace xe2 {

Qwen4VisionPrompt expand_qwen4_images(std::vector<int32_t>& tokens,
                                     std::vector<Qwen4Image> images, int max_seq) {
    Qwen4VisionPrompt prompt;
    std::vector<int32_t> expanded;
    expanded.reserve(tokens.size());
    size_t image_index = 0;
    int64_t total = tokens.size();
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] != Qwen4VisionPrompt::image_token) {
            expanded.push_back(tokens[i]);
            continue;
        }
        if (image_index >= images.size() || i == 0 || i + 1 >= tokens.size() ||
            tokens[i - 1] != Qwen4VisionPrompt::vision_start ||
            tokens[i + 1] != Qwen4VisionPrompt::vision_end)
            throw std::runtime_error("Image marker does not match the chat's image data");
        auto& image = images[image_index++];
        total += image.rows - 1;
        if (total >= max_seq) throw std::runtime_error("Prompt with image tokens exceeds context");
        auto start = static_cast<int>(expanded.size());
        expanded.insert(expanded.end(), image.rows, Qwen4VisionPrompt::image_token);
        prompt.images.push_back({start, std::move(image)});
    }
    if (image_index != images.size()) throw std::runtime_error("Image marker missing from rendered chat");
    tokens.swap(expanded);
    return prompt;
}

std::vector<int> Qwen4VisionPrompt::rope_positions(int max_seq) const {
    std::vector<int> positions((size_t)max_seq * 3);
    int index = 0;
    int position = 0;
    auto append_text = [&](int end) {
        for (; index < end; ++index, ++position)
            std::fill_n(positions.data() + (size_t)index * 3, 3, position);
    };
    for (const auto& span : images) {
        append_text(span.start);
        const auto& image = span.image;
        for (int row = 0; row < image.rows; ++row, ++index) {
            auto* axes = positions.data() + (size_t)index * 3;
            axes[0] = position;
            axes[1] = position + row / image.grid_w;
            axes[2] = position + row % image.grid_w;
        }
        position += std::max(image.grid_h, image.grid_w);
    }
    append_text(max_seq);
    return positions;
}

const uint16_t* Qwen4VisionPrompt::embedding_at(int position) const {
    auto it = std::upper_bound(images.begin(), images.end(), position,
                               [](int index, const Qwen4ImageSpan& span) { return index < span.start; });
    if (it == images.begin()) return nullptr;
    const auto& span = *--it;
    int row = position - span.start;
    return row < span.image.rows ? span.image.embeddings.data() + (size_t)row * hidden_size : nullptr;
}

std::vector<Qwen4ImageKey> Qwen4VisionPrompt::image_keys() const {
    std::vector<Qwen4ImageKey> keys;
    keys.reserve(images.size());
    for (const auto& span : images)
        keys.push_back({span.start, span.image.grid_h, span.image.grid_w, span.image.digest});
    return keys;
}

} // namespace xe2
