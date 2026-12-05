#include "qwen4_prefix_cache.hpp"
#include "qwen4_vision.hpp"
#include "tokenizer.hpp"

#include <iostream>
#include <stdexcept>

namespace {

void check(bool passed, const char* message) {
    if (!passed) throw std::runtime_error(message);
}

xe2::Qwen4Image make_image(int height, int width, unsigned char hash) {
    xe2::Qwen4Image image;
    image.grid_h = height;
    image.grid_w = width;
    image.rows = height * width;
    image.digest[0] = hash;
    image.embeddings.resize((size_t)image.rows * xe2::Qwen4VisionPrompt::hidden_size);
    return image;
}

void check_geometry_and_cache() {
    using Prompt = xe2::Qwen4VisionPrompt;
    std::vector<int32_t> tokens{
        1, Prompt::vision_start, Prompt::image_token, Prompt::vision_end, 2,
        Prompt::vision_start, Prompt::image_token, Prompt::vision_end, 3,
    };
    auto prompt = xe2::expand_qwen4_images(tokens, {make_image(2, 3, 10), make_image(3, 2, 20)}, 32);
    check(tokens.size() == 19 && prompt.images[0].start == 2 && prompt.images[1].start == 11,
          "image spans do not match the expanded token stream");
    const auto rope = prompt.rope_positions(32);
    auto position = [&](int slot) {
        return std::array<int, 3>{rope[slot * 3], rope[slot * 3 + 1], rope[slot * 3 + 2]};
    };
    check(position(2) == std::array{2, 2, 2} && position(7) == std::array{2, 3, 4},
          "first image is not row-major");
    check(position(8) == std::array{5, 5, 5} && position(16) == std::array{8, 10, 9},
          "continuation does not use the spatial extent of each image");
    check(position(19) == std::array{13, 13, 13}, "decode positions do not continue M-RoPE");
    check(prompt.embedding_at(7) != nullptr && prompt.embedding_at(8) == nullptr,
          "an image embedding escaped its span");
    const auto images = prompt.image_keys();
    xe2::Q4LiveSlotState cache;
    cache.tokens = tokens;
    cache.images = images;
    cache.valid = true;
    tokens.push_back(4);
    check(cache.match_strict_prefix(tokens, false, false, images) == 19,
          "same image prefix was missed");
    auto swapped = images;
    ++swapped[0].digest[0];
    check(cache.match_strict_prefix(tokens, false, false, swapped) == 0,
          "same-sized image with different bytes reused stale KV");
    check(cache.match_strict_prefix(tokens, false, false) == 0,
          "text reused visual KV");
}

void check_template(const char* checkpoint) {
    using Prompt = xe2::Qwen4VisionPrompt;
    Tokenizer tokenizer;
    check(tokenizer.load(checkpoint), "could not load the Qwen4 tokenizer");
    ChatMessage user{"user", "A literal <|image_pad|> in the prompt."};
    ChatMessage assistant{"assistant", "", "", "", {{"first", "lookup", "{}"},
                                                    {"second", "lookup", "{}"}}};
    ChatMessage second{"tool", "second", "", "second"};
    ChatMessage first{"tool", "first", "", "first"};
    second.image_parts.emplace_back(0, 0);
    first.image_parts.emplace_back(0, 1);
    std::vector<size_t> order;
    auto ids = tokenizer.encode_chat("qwen4_moe", {user, assistant, second, first},
                                     ChatTemplateOptions{}, &order);
    check(order == std::vector<size_t>{1, 0}, "tool reordering detached an image from its message");
    check(std::count(ids.begin(), ids.end(), Prompt::image_token) == 2,
          "literal user text was accepted as an image control token");
    auto expanded = xe2::expand_qwen4_images(ids, {make_image(1, 2, 10), make_image(1, 3, 20)}, 2048);
    check(expanded.images.size() == 2 && expanded.images[0].image.rows == 2 &&
          expanded.images[1].image.rows == 3, "the rendered image positions did not expand");
}

} // namespace

int main(int argc, char** argv) {
    check(argc == 2, "supply the XeBit4 model directory");
    check_geometry_and_cache();
    check_template(argv[1]);
    std::cout << "Qwen4 vision geometry, chat order and cache identity passed\n";
}
