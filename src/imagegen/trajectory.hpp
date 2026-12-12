// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once
#include "block.hpp"

namespace xe2::imagegen {

// ComfyUI stores channels [c, patch_y, patch_x] before both grid axes.
// The model consumes rows in [grid_y, grid_x, patch_y, patch_x, c] order.
inline std::vector<float> pack_comfy(std::span<const float> input, int rows = image_rows) {
    if (rows <= 0 || input.size() != size_t(rows) * 128) throw std::invalid_argument("invalid Comfy latent");
    std::vector<float> result(input.size());
    for (int i = 0; i < rows; ++i)
        for (int p = 0; p < 4; ++p)
            for (int c = 0; c < 32; ++c) {
                const float v = input[(4*c+p)*rows + i];
                if (!std::isfinite(v)) throw std::invalid_argument("nonfinite latent");
                result[i*128 + p*32 + c] = v;
            }
    return result;
}

inline void validate_sigmas(std::span<const float> sigmas) {
    if (sigmas.size() != 13 || sigmas.back() != 0)
        throw std::invalid_argument("expected 12 Comfy Euler intervals ending at zero");
    const auto vendor = IdeogramGeometry(1024, 1024).times();
    for (int i = 0; i < 12; ++i) {
        if (!(sigmas[i] > sigmas[i+1] && std::abs(sigmas[i] - (1.0f - vendor[i])) < 2e-6f))
            throw std::invalid_argument("unexpected Ideogram 4.6 Comfy schedule");
    }
}

inline double relative_error(std::span<const float> x, std::span<const float> target) {
    if (x.size() != target.size() || x.empty()) throw std::invalid_argument("wrong reference shape");
    double error = 0, power = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        const double v = target[i], diff = x[i] - v;
        error += diff*diff;
        power += v*v;
    }
    if (!std::isfinite(error) || !std::isfinite(power) || power == 0)
        throw std::runtime_error("invalid reference or nonfinite output");
    return std::sqrt(error/power);
}


// Local outputs can contain model-derived tensors and must stay outside
// worktrees. Resolve relative paths and existing symlinks before checking.
inline void check_output(const std::filesystem::path& output) {
    namespace fs = std::filesystem;
    if (output.empty() || fs::exists(output)) throw std::invalid_argument("use a new run directory");
    const auto path = fs::weakly_canonical(fs::absolute(output));
    for (auto p = path.parent_path(); p.has_relative_path(); p = p.parent_path()) {
        const auto git = p / ".git";
        if (fs::is_regular_file(git) || fs::exists(git / "HEAD"))
            throw std::invalid_argument("output must be outside Git");
    }
}

} // namespace xe2::imagegen
