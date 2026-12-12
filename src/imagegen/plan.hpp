// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "json_mini.hpp"
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace xe2::imagegen {

// One BF16 SiLU result per possible BF16 gate encoding.
inline constexpr uint64_t silu_table_bytes = (1ULL << 16) * sizeof(uint16_t);

// Inventory and budget checks only. These do not replace a loader's exact
// tensor mapping, tokenizer validation or device-side allocation checks.
struct TensorSpec {
    std::string dtype;
    std::vector<uint64_t> shape;
    unsigned rotation_group = 0; // Parsed from a U8 .comfy_quant record.
};
using Inventory = std::map<std::string, TensorSpec>;

struct Components {
    Inventory encoder, dit, vae;
    std::string precision = "bf16";
};

// In-memory estimate for a previously inspected inventory or a CPU test.
JsonVal estimate(const JsonVal& request, const JsonVal& profile, const Components& weights);

// Read a local v1 manifest, verify all named files and estimate residency.
// Invalid input throws. A valid plan outside the profile returns fits=false.
void verify_magic_weights(const std::filesystem::path& encoder, const std::filesystem::path& adapter);
JsonVal plan(const std::filesystem::path& manifest);

} // namespace xe2::imagegen
