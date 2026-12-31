// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <level_zero/ze_api.h>
#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace xe2 {
class L0Runtime;

// Silero v6 16 kHz. Feed 1..32 full hops in chronological order.
// The previous 64 samples and both recurrent states persist across calls.
class SileroVad {
  public:
    static constexpr int hop = 512;
    SileroVad(L0Runtime& runtime, ze_module_handle_t module, const std::string& file);
    ~SileroVad();
    SileroVad(const SileroVad&) = delete;
    SileroVad& operator=(const SileroVad&) = delete;
    size_t vram_bytes() const;
    void reset();
    std::vector<float> score(std::span<const float> pcm);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace xe2
