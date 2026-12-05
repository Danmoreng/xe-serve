#include "qwen4_prefix_cache.hpp"
#include "qwen4_vision.hpp"
#include "qwen4_vision_preprocess.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <cmath>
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

void check_preprocessing() {
    using namespace xe2::qwen4_vision;
    check(smart_resize(768, 1024) == std::array{768, 1024}, "aligned image was resized");
    check(smart_resize(784, 1040) == std::array{768, 1024}, "tie-to-even resize changed");
    check(smart_resize(192, 384) == std::array{192, 384}, "unnecessary resize");
    check(smart_resize(2160, 3840) == std::array{768, 1344}, "large-image cap changed");
    auto invalid_image = [](auto&& run) {
        try {
            run();
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    check(invalid_image([] { smart_resize(1, 201); }), "extreme aspect ratio accepted");
    check(invalid_image([] { preprocess_image("data:image/png;base64,AA==A==="); }), "bad base64 accepted");
    check(invalid_image([] { preprocess_image("data:image/png;base64,YQ=="); }), "bad image accepted");

    std::vector<uint8_t> rgb(256 * 256 * 3);
    for (int y = 0; y < 256; ++y) {
        for (int x = 0; x < 256; ++x) {
            rgb[(256 * y + x) * 3] = y >= 16 ? 255 : 0;
            rgb[(256 * y + x) * 3 + 1] = x >= 16 ? 255 : 0;
        }
    }
    auto image = preprocess_rgb(rgb.data(), 256, 256);
    check(image.grid_h == 16 && image.grid_w == 16, "invalid preprocessor grid");
    const auto& p = image.patches;
    check(p[0] == 0xbf80 && p[patch_width] == 0xbf80 && p[2 * patch_width] == 0x3f80,
          "height does not follow spatial merge order");
    check(p[512] == 0xbf80 && p[patch_width + 512] == 0x3f80 &&
          p[2 * patch_width + 512] == 0xbf80 && p[4 * patch_width + 512] == 0x3f80,
          "width or channel does not follow spatial merge order");
    check(std::equal(p.begin(), p.begin() + 256, p.begin() + 256), "temporal patch was not duplicated");

    const auto pos = make_positions(4, 4);
    const auto near = [](float a, float b) { return std::abs(a - b) < 1e-6f; };
    check(pos.weights[0] == std::array{1.0f, 0.0f, 0.0f, 0.0f} &&
          pos.indices[15][0] == 2303, "position grid does not align its corners");
    check(pos.indices[3] == std::array{735, 736, 783, 784} &&
          near(pos.weights[3][0], 1.0f / 9) && near(pos.weights[3][3], 4.0f / 9),
          "bilinear weights or indices do not follow spatial merge order");
    check(pos.rope[0] == std::array{1.0f, 0.0f} &&
          pos.rope[36] == pos.rope[72 + 18] && pos.rope[36 + 18] == pos.rope[72] &&
          near(pos.rope[72][1], std::sin(1.0f)), "height/width RoPE axes are inconsistent");
}

void check_weights(const char* checkpoint) {
    using namespace xe2::qwen4_vision;
    int count = 0, padded = 0;
    load_weights(checkpoint, [&](const std::string& key, std::span<const uint16_t> data) {
        ++count;
        if (key.ends_with("mlp.linear_fc1.weight") || key.ends_with("mlp.linear_fc1.bias")) {
            ++padded;
            const size_t width = key.ends_with("weight") ? hidden : 1;
            check(data.size() == padded_intermediate * width, "fc1 output width was not padded");
            check(std::ranges::all_of(data.subspan(intermediate * width), [](auto v) { return v == 0; }),
                  "fc1 padding contains nonzero bits");
        } else if (key.ends_with("mlp.linear_fc2.weight")) {
            ++padded;
            check(data.size() == hidden * padded_intermediate, "fc2 input width was not padded");
            for (int row = 0; row < hidden; ++row)
                check(std::ranges::all_of(data.subspan(row * padded_intermediate + intermediate,
                    padded_intermediate - intermediate), [](auto v) { return v == 0; }),
                    "fc2 padding contains nonzero bits");
        }
    });
    check(count == 333 && padded == 3 * depth, "not all 333 vision weights were loaded");
}

} // namespace

int main(int argc, char** argv) {
    check(argc == 3, "supply the XeBit4 model directory and the BF16 vision checkpoint");
    check_preprocessing();
    check_weights(argv[2]);
    check_geometry_and_cache();
    check_template(argv[1]);
    std::cout << "Qwen4 vision CPU gates passed (preprocessing, positions, 333 BF16 weights, chat and cache)\n";
}
