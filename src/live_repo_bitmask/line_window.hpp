// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace xe2::m5 {

// ============================================================================
// Optional `x-xe-line-window` Scoping
// ============================================================================

struct XeLineWindow {
    uint32_t start_line = 1; // 1-based, inclusive
    uint32_t end_line = std::numeric_limits<uint32_t>::max(); // 1-based, inclusive

    bool active() const noexcept {
        return start_line != 1 || end_line != std::numeric_limits<uint32_t>::max();
    }
    bool operator==(const XeLineWindow&) const = default;
};

struct XeLineWindowSlice {
    std::string bytes;
    size_t start_byte = 0;
    size_t end_byte = 0;
    uint32_t start_line = 1;
    uint32_t end_line = 1;
};

// Extracts the byte range covering complete 1-based inclusive lines
// [start_line, end_line]. end_line may extend past EOF (clamped); start_line
// must exist. Lines retain their trailing newline bytes exactly.
inline XeLineWindowSlice slice_line_window(std::string_view bytes, XeLineWindow window) {
    if (window.start_line == 0 || window.end_line < window.start_line) {
        throw std::runtime_error("x-xe-line-window: invalid line range");
    }
    size_t pos = 0;
    uint32_t line = 1;
    while (line < window.start_line) {
        if (pos >= bytes.size()) throw std::runtime_error("x-xe-line-window: start_line beyond EOF");
        if (bytes[pos++] == '\n') ++line;
    }
    // Newline is a terminator, not a separator: a trailing newline does not create
    // a phantom empty next line. The sole compatibility exception is an empty file,
    // which keeps the historical one-empty-line behavior for start_line == 1.
    if (!bytes.empty() && pos >= bytes.size() && window.start_line > 1) {
        throw std::runtime_error("x-xe-line-window: start_line beyond EOF");
    }
    const size_t start_byte = pos;
    const uint32_t actual_start = line;

    while (line < window.end_line && pos < bytes.size()) {
        if (bytes[pos++] == '\n') ++line;
    }
    // Consume the remainder of the inclusive end line (or EOF).
    while (pos < bytes.size()) {
        const char c = bytes[pos++];
        if (c == '\n') break;
    }
    const uint32_t actual_end = std::min(window.end_line, line);
    XeLineWindowSlice out;
    out.bytes = std::string(bytes.substr(start_byte, pos - start_byte));
    out.start_byte = start_byte;
    out.end_byte = pos;
    out.start_line = actual_start;
    out.end_line = actual_end;
    return out;
}


inline std::shared_ptr<class LiveFileSamIndex> build_scoped_live_file_sam(
    std::string path, std::string raw_bytes, XeLineWindow window,
    std::shared_ptr<const TargetVocabIndex> vocab_idx,
    struct LiveFileSamConfig cfg);



} // namespace xe2::m5
