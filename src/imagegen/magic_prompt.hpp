// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once

#include "snapback.hpp"
#include <functional>
#include <string>

namespace xe2::imagegen {

struct MagicOptions {
    std::string prompt;
    int width = 0, height = 0, max_length = 2048, top_k = 20;
    std::uint64_t seed = 0;
    double top_p = 0.8, temperature = 0.7;
    std::vector<std::filesystem::path> images;
};

using MagicGenerate = std::function<std::string(const std::string& raw)>;

// Keep system instructions separate from the model. The generator receives
// a complete chat for encode_raw(), with one image pad per source image.
struct MagicTemplates {
    std::string brief, caption, edit;
    std::string compose(const MagicOptions& options, std::span<const Image> images,
                        const MagicGenerate& generate) const;
};

MagicOptions magic_options(int count, char** args);
std::string magic_caption(const std::filesystem::path& tokenizer_dir, const MagicOptions& options,
                          std::span<const Image> images, const MagicGenerate& generate);

} // namespace xe2::imagegen
