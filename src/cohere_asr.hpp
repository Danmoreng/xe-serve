// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <level_zero/ze_api.h>
#include <memory>
#include <span>
#include <string>

namespace xe2 {
class L0Runtime;

// Optional, independent microphone captions. All learned layers and both
// attention caches live on the same Level Zero device as the conversation.
// One owner thread. Audio segments are bounded by the endpoint detector.
class CohereAsrNano {
  public:
    struct Modules {
        // Match the engine handle names for the cross-file spill audit.
        ze_module_handle_t mod_ops_, mod_vis_, mod_q4_128_, mod_mcpo_, muse;
    };
    static constexpr int max_samples = 545 * 512;
    CohereAsrNano(L0Runtime& runtime, Modules modules, const std::string& model_dir);
    ~CohereAsrNano();
    CohereAsrNano(const CohereAsrNano&) = delete;
    CohereAsrNano& operator=(const CohereAsrNano&) = delete;
    size_t vram_bytes() const;
    // Mono 16 kHz, verbatim with punctuation. Supported hints are auto, de and en.
    std::string transcribe(std::span<const float> pcm, const std::string& language);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace xe2
