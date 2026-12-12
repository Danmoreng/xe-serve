// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace xe2::imagegen {

// ComfyUI's text-only Ideogram4Tokenizer. The directory must contain the
// pinned qwen25_tokenizer files. Captions starting with <|im_start|> are raw.
class PromptTokenizer {
    struct Model;
    std::shared_ptr<const Model> model_;

public:
    explicit PromptTokenizer(const std::filesystem::path& dir);
    std::vector<std::int64_t> tokenize(const std::string& caption) const;
    // Magic Prompt passes an already formatted Qwen sequence. decode() skips
    // special tokens and returns bytes, including incomplete UTF-8 fragments.
    std::vector<std::int64_t> encode_raw(const std::string& raw) const;
    std::string decode(std::span<const std::int64_t> ids) const;
};

// Contiguous CPU FP32 draws in Comfy's [1,128,H/16,W/16] order. PyTorch's
// CPU MT19937 uses the low 32 bits of manual_seed even for a 64-bit seed.
class NoiseStream {
    std::mt19937 engine_;

public:
    explicit NoiseStream(std::uint64_t seed) : engine_(static_cast<std::uint32_t>(seed)) {}
    std::vector<float> next(std::size_t count);
};

std::vector<float> noise(std::uint64_t seed, std::size_t count);

} // namespace xe2::imagegen
