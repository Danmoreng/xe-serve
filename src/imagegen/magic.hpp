// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once
#include "magic_prompt.hpp"

namespace xe2::imagegen {
// Separate device lifetime: never apply a Magic Prompt adapter to the
// unpatched thirteen-tap image conditioning encoder.
std::string expand_prompt(const std::filesystem::path& manifest, const std::string& kernels,
                          const std::filesystem::path& lora, const std::filesystem::path& output,
                          const MagicOptions& options);
int magic(const std::filesystem::path& manifest, const std::string& kernels,
          const std::filesystem::path& lora, const std::filesystem::path& output, int count, char** args);
} // namespace xe2::imagegen
