// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "minicpmo55_duplex.hpp"
#include <level_zero/ze_api.h>
#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace xe2 {
class L0Runtime;

// Owns the StepAudio2 flow, streaming HiFT and immutable prompt snapshot.
// Call on the same thread that owns the supplied in-order L0Runtime.
class MiniCPMO55Voice {
  public:
    using Batch = MiniCPMO55Token2WavFlushPolicy::FlushBatch;
    static constexpr int sample_rate = 24000;
    static constexpr int hop = 480;
    static constexpr int delay = 8 * hop;

    MiniCPMO55Voice(L0Runtime& rt, const std::string& kernel_dir, const std::string& voice_file);
    MiniCPMO55Voice(L0Runtime& rt, ze_module_handle_t module, const std::string& voice_file);
    ~MiniCPMO55Voice();
    MiniCPMO55Voice(const MiniCPMO55Voice&) = delete;
    MiniCPMO55Voice& operator=(const MiniCPMO55Voice&) = delete;

    // Cheap file/format check before uploading the backbone. The complete
    // tensor inventory and shapes are revalidated on the actual load.
    static void check_header(const std::string& path);
    void reset();
    // Return only the newly committed waveform, in mono sample order.
    // A turn boundary is a protocol event independent of the sample count.
    std::vector<float> render(std::span<const Batch> batches);
    size_t vram_bytes() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace xe2
