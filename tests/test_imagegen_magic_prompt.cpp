// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/imagegen/magic_prompt.hpp"
#include "../src/json_mini.hpp"

#include <array>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace xe2::imagegen;
const MagicTemplates templates{"Brief", "Caption", "Edit"};

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <class Fn>
void rejects(Fn fn) {
    try { fn(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid Magic Prompt input accepted");
}

MagicOptions options(std::vector<std::string> arguments) {
    std::vector<char*> raw;
    for (auto& arg : arguments) raw.push_back(arg.data());
    return magic_options(static_cast<int>(raw.size()), raw.data());
}

void test_options() {
    const auto defaults = options({"--prompt", ""});
    check(defaults.prompt.empty() && !defaults.width && !defaults.height && !defaults.seed &&
          defaults.temperature == .7 && defaults.max_length == 2048 && defaults.top_k == 20 &&
          defaults.top_p == .8, "default options");
    const auto full = options({"--prompt", "猫", "--width", "1440", "--height", "960", "--image", "first.png",
                               "--max-length", "32768", "--top-k", "0", "--seed", "18446744073709551615",
                               "--top-p", "1", "--image", "2.png", "--temperature", "0"});
    check(full.seed == std::numeric_limits<std::uint64_t>::max() && full.prompt == "猫" &&
          full.width == 1440 && full.height == 960 && full.max_length == 32768 && !full.top_k &&
          full.top_p == 1 && full.temperature == 0 && full.images.size() == 2 &&
          full.images[0] == "first.png" && full.images[1] == "2.png", "explicit options");
    rejects([] { options({}); });
    rejects([] { options({"--prompt"}); });
    rejects([] { options({"--prompt", "x", "--prompt", "y"}); });
    rejects([] { options({"--prompt", "x", "--width", "1024"}); });
    rejects([] { options({"--prompt", "x", "--width", "1025", "--height", "1024"}); });
    rejects([] { options({"--prompt", "x", "--temperature", "nan"}); });
    rejects([] { options({"--prompt", "x", "--top-p", "1.1"}); });
    rejects([] { options({"--prompt", "x", "--max-length", "32769"}); });
    rejects([] { options({"--prompt", "x", "--top-k", "-1"}); });
    rejects([] { options({"--prompt", "x", "--seed", "18446744073709551616"}); });
    rejects([] { options({"--prompt", "x", "--seed", "42abc"}); });
    rejects([] { options({"--prompt", "x", "--image", ""}); });
    rejects([] { options({"--prompt", "x", "--other", "0"}); });
}

void test_text() {
    MagicOptions request;
    request.prompt = "Paint \\(cat\\)";
    std::vector<std::string> raw;
    auto answer = [&](const std::string& chat) {
        raw.push_back(chat);
        if (raw.size() == 1)
            return std::string("prelude {bad} {\"aspect_ratio\":\"4:5\",\"prompt\":\"猫\\nblue\"} trailing");
        return std::string(R"({"aspect_ratio":"1:2","high_level_description":"a } and a {","compositional_deconstruction":{"background":"🟦","elements":[{"z":7,"desc":"旅行","type":"text","bbox":[1,2,3,4],"color_palette":["fff"],"text":"A","a":true}]},"end":null})");
    };
    const auto result = templates.compose(request, {}, answer);
    check(raw.size() == 2, "text-only request requires two generations");
    check(raw[0] == "<|im_start|>system\nBrief<|im_end|>\n<|im_start|>user\nAspect ratio: auto\nPrompt: Paint (cat)"
                    "<|im_end|>\n<|im_start|>assistant\n", "first user chat");
    check(raw[1] == "<|im_start|>system\nCaption<|im_end|>\n<|im_start|>user\nAspect ratio: auto\nPrompt: 猫\nblue"
                    "<|im_end|>\n<|im_start|>assistant\n", "second user chat");
    check(result == R"({"high_level_description":"a } and a {","compositional_deconstruction":{"background":"🟦","elements":[{"type":"text","text":"A","desc":"旅行","color_palette":["fff"],"z":7,"a":true}]},"end":null})",
          "ordered T2I members, extras and removed bbox");
    request.width = 1344;
    request.height = 768;
    raw.clear();
    templates.compose(request, {}, answer);
    check(raw[0].find("Aspect ratio: 7:4\n") != std::string::npos &&
          raw[1].find("Aspect ratio: 7:4\n") != std::string::npos, "reduced ratio on both passes");
    rejects([&] { templates.compose(request, {}, [](auto&) { return "no JSON"; }); });
    rejects([&] { templates.compose(request, {}, [](auto&) { return "{\"prompt\":false}"; }); });
    rejects([&] { templates.compose(request, {}, [](auto&) { return R"({"prompt":"x","compositional_deconstruction":{"elements":[false]}})"; }); });
    rejects([&] { templates.compose(request, {}, [](auto&) { return std::string(129, '{'); }); });
}

void test_edit() {
    MagicOptions request;
    request.prompt = "Recolor";
    std::array<Image, 2> images{};
    images[0].width = images[1].height = 2000;
    images[0].height = images[1].width = 100;
    int calls = 0;
    auto edit = [&](const std::string& chat) {
        ++calls;
        check(chat == "<|im_start|>system\nEdit<|im_end|>\n<|im_start|>user\n"
                      "<|vision_start|><|image_pad|><|vision_end|><|vision_start|><|image_pad|><|vision_end|>"
                      "REFERENCE IMAGE ASPECT RATIOS:\n  image 1: 6:1\n  image 2: 1:6\n\nUSER PROMPT:\nRecolor"
                      "<|im_end|>\n<|im_start|>assistant\n", "edit chat");
        return R"({"target_canvas":"4:3","instruction_caption":{"style_that_stay_the_same":["bad"]}})";
    };
    rejects([&] { templates.compose(request, images, edit); });
    check(calls == 1, "edit uses a single generation");
    auto result = templates.compose(request, images, [](auto&) {
        return R"({"target_canvas":"1:4","instruction_caption":{"style_that_stay_the_same":[],"content_change_instructions":[{"desc":"red","type":"obj","color_palette":[],"bbox":[1,2,3,4]}],"ignored":7,"high_level_instruction":"edit"}})";
    });
    check(result == R"({"instruction_caption":{"high_level_instruction":"edit","content_change_instructions":[{"type":"obj","desc":"red"}],"style_that_stay_the_same":[]}})",
          "ordered edit instruction");
    rejects([&] { templates.compose(request, images, [](auto&) { return "{}"; }); });
    images[1].height = 0;
    rejects([&] { templates.compose(request, images, edit); });
}

// Additional offline differential checks can supply pinned local assets and
// scripted model answers. The test binary never loads an inference model.
void probe(const char* tokenizer_dir) {
    std::string line;
    while (std::getline(std::cin, line)) {
        const auto data = JsonParser::parse_document(line);
        MagicOptions request;
        request.prompt = data.at("prompt").as_str();
        request.width = static_cast<int>(data.at("width").as_int());
        request.height = static_cast<int>(data.at("height").as_int());
        std::vector<Image> images;
        for (const auto& size : data.at("images").arr) {
            auto& image = images.emplace_back();
            image.width = static_cast<int>(size.arr.at(0).as_int());
            image.height = static_cast<int>(size.arr.at(1).as_int());
        }
        std::vector<std::string> turns;
        auto answer = [&](const std::string& raw) {
            turns.push_back(raw);
            return data.at("answers").arr.at(turns.size()-1).as_str();
        };
        auto output = magic_caption(tokenizer_dir, request, images, answer);
        std::cout << '[' << json_escape(output);
        for (const auto& chat : turns) std::cout << ',' << json_escape(chat);
        std::cout << "]\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        test_options();
        test_text();
        test_edit();
        if (argc == 3 && std::string(argv[1]) == "--probe") probe(argv[2]);
        else {
            check(argc == 1, "usage: test_imagegen_magic_prompt [--probe TOKENIZER_DIR]");
            std::cout << "test_imagegen_magic_prompt: PASS\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "test_imagegen_magic_prompt: " << e.what() << '\n';
        return 1;
    }
}
