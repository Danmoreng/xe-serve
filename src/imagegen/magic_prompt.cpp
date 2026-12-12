// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "magic_prompt.hpp"
#include "../sha256.hpp"

#include <nlohmann/json.hpp>
#include <charconv>
#include <fstream>
#include <numeric>
#include <set>
#include <stdexcept>

namespace xe2::imagegen {
namespace {

// Key order is part of the text seen by the encoder. Keep the order of
// generated members except where Ideogram explicitly reorders a list.
using Json = nlohmann::ordered_json;

void require(bool ok, const std::string& reason) {
    if (!ok) throw std::invalid_argument("Magic Prompt: " + reason);
}

std::string read_text(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const auto length = input.tellg();
    require(input && length >= 0 && length <= (1 << 20), "missing or oversized file " + path.string());
    std::string text(static_cast<std::size_t>(length), '\0');
    input.seekg(0);
    require(bool(input.read(text.data(), length)), "cannot read " + path.string());
    return text;
}

template <class T>
void parse_number(const std::string& arg, T& out, const std::string& key) {
    auto end = arg.data() + arg.size();
    auto [p, ec] = std::from_chars(arg.data(), end, out);
    require(ec == std::errc{} && p == end, "invalid " + key);
}

void validate(const MagicOptions& options) {
    const auto valid_size = [](int v) { return v >= 16 && v <= 16384 && v % 16 == 0; };
    require((!options.width && !options.height) || (valid_size(options.width) && valid_size(options.height)),
            "provide both width and height as multiples of 16 in 16..16384, or neither");
    require(options.max_length >= 1 && options.max_length <= 32768, "max-length outside 1..32768");
    require(options.top_k >= 0 && options.top_k <= 1000, "top-k outside 0..1000");
    require(options.top_p >= 0 && options.top_p <= 1, "top-p outside 0..1");
    require(options.temperature >= 0 && options.temperature <= 2, "temperature outside 0..2");
    require(options.images.size() <= 50, "at most 50 reference images");
    require(options.prompt.size() <= (1u << 20), "prompt exceeds 1 MiB");
}

std::string ratio(int width, int height) {
    require(width > 0 && height > 0, "empty image");
    if (width > 6LL * height) return "6:1";
    if (height > 6LL * width) return "1:6";
    const auto divisor = std::gcd(width, height);
    return std::to_string(width / divisor) + ":" + std::to_string(height / divisor);
}

// Find the first complete, valid object even inside prose or a code fence.
// Bound depth and total work on malformed responses with many opening braces.
Json first_object(const std::string& answer) {
    require(answer.size() <= 32768 * 128, "oversized response");
    std::size_t budget = answer.size() * 16;
    for (auto start = answer.find('{'); start != std::string::npos; start = answer.find('{', start+1)) {
        bool quoted = false;
        int depth = 0;
        for (auto i = start; i < answer.size(); ++i) {
            if (!budget--) throw std::invalid_argument("Magic Prompt: malformed JSON response");
            const char c = answer[i];
            if (quoted && c == '\\') ++i;
            else if (c == '"') quoted = !quoted;
            else if (!quoted && (c == '{' || c == '[')) {
                if (++depth > 128) throw std::invalid_argument("Magic Prompt: excessive JSON nesting");
            } else if (!quoted && (c == '}' || c == ']') && --depth == 0) {
                Json parsed = Json::parse(answer.begin()+start, answer.begin()+i+1, nullptr, false);
                if (parsed.is_object()) return parsed;
                break;
            }
        }
    }
    throw std::invalid_argument("Magic Prompt returned no JSON object, try another seed or a longer max-length");
}

Json select(const Json& source, std::initializer_list<const char*> keys) {
    require(source.is_object(), "expected an object in generated caption");
    Json result = Json::object();
    for (const char* key : keys)
        if (source.contains(key)) result[key] = source.at(key);
    return result;
}

std::string normalize_edit(const Json& response) {
    require(response.contains("instruction_caption"), "missing instruction_caption");
    auto instruction = select(response.at("instruction_caption"),
        {"high_level_instruction", "content_change_instructions", "content_that_stay_the_same",
         "style_change_instructions", "style_that_stay_the_same"});
    for (auto& value : instruction)
        if (value.is_array())
            for (auto& item : value) item = select(item, {"type", "desc"});
    return Json{{"instruction_caption", std::move(instruction)}}.dump();
}

std::string normalize_caption(Json response) {
    response.erase("aspect_ratio");
    if (response.contains("compositional_deconstruction")) {
        auto& composition = response.at("compositional_deconstruction");
        require(composition.is_object(), "invalid compositional_deconstruction");
        if (composition.contains("elements")) {
            auto& elements = composition.at("elements");
            require(elements.is_array(), "elements must be an array");
            for (auto& element : elements) {
                auto sorted = select(element, {"type", "text", "desc", "color_palette"});
                for (const auto& [key, value] : element.items())
                    if (key != "bbox" && !sorted.contains(key)) sorted[key] = value;
                element = std::move(sorted);
            }
        }
    }
    return response.dump();
}

} // namespace

MagicOptions magic_options(int count, char** args) {
    MagicOptions options;
    std::set<std::string> seen;
    for (int i = 0; i < count; ++i) {
        const std::string key = args[i];
        require(i+1 < count, "missing value for " + key);
        const std::string value = args[++i];
        require(key == "--image" || seen.insert(key).second, "duplicate " + key);
        if (key == "--prompt") options.prompt = value;
        else if (key == "--prompt-file") options.prompt = read_text(value);
        else if (key == "--width") parse_number(value, options.width, key);
        else if (key == "--height") parse_number(value, options.height, key);
        else if (key == "--max-length") parse_number(value, options.max_length, key);
        else if (key == "--top-k") parse_number(value, options.top_k, key);
        else if (key == "--seed") parse_number(value, options.seed, key);
        else if (key == "--temperature") parse_number(value, options.temperature, key);
        else if (key == "--top-p") parse_number(value, options.top_p, key);
        else if (key == "--image") {
            require(!value.empty(), "empty image path");
            options.images.emplace_back(value);
        } else throw std::invalid_argument("Magic Prompt: unknown option " + key);
    }
    require(seen.contains("--prompt") != seen.contains("--prompt-file"), "choose --prompt or --prompt-file");
    validate(options);
    return options;
}

std::string MagicTemplates::compose(const MagicOptions& options, std::span<const Image> images,
                                    const MagicGenerate& generate) const {
    validate(options);
    require(images.size() <= 50, "at most 50 reference images");
    auto ask = [&](const std::string& system, const std::string& text) {
        std::string raw = "<|im_start|>system\n" + system + "<|im_end|>\n<|im_start|>user\n";
        for (std::size_t i = 0; i < images.size(); ++i)
            raw += "<|vision_start|><|image_pad|><|vision_end|>";
        // Qwen3VLTokenizer disables weighting. SDTokenizer still unescapes parentheses.
        for (std::size_t i = 0; i < text.size(); ++i) {
            if (text[i] == '\\' && (text[i+1] == '(' || text[i+1] == ')')) ++i;
            raw += text[i];
        }
        raw += "<|im_end|>\n<|im_start|>assistant\n";
        return first_object(generate(raw));
    };
    if (!images.empty()) {
        std::string text = "REFERENCE IMAGE ASPECT RATIOS:";
        for (std::size_t i = 0; i < images.size(); ++i)
            text += "\n  image " + std::to_string(i+1) + ": " + ratio(images[i].width, images[i].height);
        return normalize_edit(ask(edit, text + "\n\nUSER PROMPT:\n" + options.prompt));
    }
    const auto aspect = options.width ? ratio(options.width, options.height) : "auto";
    const auto prefix = "Aspect ratio: " + aspect + "\nPrompt: ";
    const auto first = ask(brief, prefix + options.prompt);
    require(first.contains("prompt") && first.at("prompt").is_string(), "missing or invalid brief prompt");
    return normalize_caption(ask(caption, prefix + first.at("prompt").get<std::string>()));
}

std::string magic_caption(const std::filesystem::path& tokenizer_dir, const MagicOptions& options,
                          std::span<const Image> images, const MagicGenerate& generate) {
    const auto data = read_text(tokenizer_dir / "ideogram46-magic.json");
    const auto bytes = reinterpret_cast<const std::uint8_t*>(data.data());
    require(sha256_hex(sha256_bytes({bytes, data.size()})) ==
            "67143fee2a4cf7bbd2936c00887ebe9d6857af0941cf5da1a7f012e8be23c334",
            "template checksum mismatch, run tools/imagegen/prepare.py with the pinned ComfyUI checkout");
    const auto source = Json::parse(data);
    const MagicTemplates templates{source.at("brief"), source.at("caption"), source.at("edit")};
    return templates.compose(options, images, generate);
}

} // namespace xe2::imagegen
