// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Llama-server-compatible prompt processing (prefill) progress reporting for streaming OpenAI
// /v1/chat/completions and /v1/completions requests (`return_progress: true`).
//
// Wire contract:
//   "prompt_progress": {
//     "total": <int>,      // total prompt tokens
//     "cache": <int>,      // prompt tokens reused from prefix cache
//     "processed": <int>,  // cumulative prompt tokens processed so far (including cache)
//     "time_ms": <int64>   // elapsed milliseconds since prompt processing started
//   }
// Invariants: 0 <= cache <= processed <= total, time_ms >= 0.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>

namespace xe2 {

struct PromptProgress {
    int total = 0;
    int cache = 0;
    int processed = 0;
    int64_t time_ms = 0;
};

// Callback invoked during prefill when the client enabled return_progress on a streaming request.
// Returns false if the client disconnected or the socket write failed (signals prefill abort).
using PromptProgressCallback = std::function<bool(const PromptProgress&)>;

inline PromptProgress clamp_prompt_progress(PromptProgress p) {
    if (p.total < 0) p.total = 0;
    p.cache = std::clamp(p.cache, 0, p.total);
    p.processed = std::clamp(p.processed, p.cache, p.total);
    if (p.time_ms < 0) p.time_ms = 0;
    return p;
}

inline std::string build_prompt_progress_json(const PromptProgress& raw) {
    const PromptProgress p = clamp_prompt_progress(raw);
    return "{\"total\":" + std::to_string(p.total) +
           ",\"cache\":" + std::to_string(p.cache) +
           ",\"processed\":" + std::to_string(p.processed) +
           ",\"time_ms\":" + std::to_string(p.time_ms) + "}";
}

// Formats one SSE data frame carrying prompt_progress. req_id_json and model_id_json must already
// be JSON-escaped string literals (e.g. from json_escape).
inline std::string build_prompt_progress_sse(bool is_chat,
                                             std::string_view req_id_json,
                                             long long created,
                                             std::string_view model_id_json,
                                             const PromptProgress& raw) {
    std::string out;
    out.reserve(256);
    out += "data: {\"id\":";
    out += req_id_json;
    out += is_chat ? ",\"object\":\"chat.completion.chunk\",\"created\":"
                   : ",\"object\":\"text_completion\",\"created\":";
    out += std::to_string(created);
    out += ",\"model\":";
    out += model_id_json;
    out += is_chat ? ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":null}],\"prompt_progress\":"
                   : ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":null}],\"prompt_progress\":";
    out += build_prompt_progress_json(raw);
    out += "}\n\n";
    return out;
}

// Monotonic, deduplicating emitter used by serial sessions. Shared via std::shared_ptr inside
// SessionIO so value copies share the same high-water mark and abort latch.
class PromptProgressReporter {
    PromptProgressCallback cb_;
    int last_processed_ = -1;
    bool aborted_ = false;

public:
    PromptProgressReporter() = default;
    explicit PromptProgressReporter(PromptProgressCallback cb) : cb_(std::move(cb)) {}

    explicit operator bool() const noexcept { return static_cast<bool>(cb_); }
    bool aborted() const noexcept { return aborted_; }
    int last_processed() const noexcept { return last_processed_; }

    bool emit(int total, int cache, int processed, int64_t time_ms) {
        if (!cb_) return true;
        if (aborted_) return false;
        const PromptProgress p = clamp_prompt_progress(PromptProgress{total, cache, processed, time_ms});
        if (p.processed <= last_processed_) return true;
        last_processed_ = p.processed;
        if (!cb_(p)) {
            aborted_ = true;
            return false;
        }
        return true;
    }
};

// Coalescing single-slot progress mailbox for continuous-batching schedulers.
// Protected by the job's existing output mutex: the GPU worker thread overwrites with the latest
// snapshot without allocating or blocking on socket I/O; the HTTP worker thread drains it before
// popping tokens so progress events never arrive after generated text starts.
struct PromptProgressSlot {
    bool pending = false;
    PromptProgress latest{};
    int last_delivered_processed = -1;

    bool publish_locked(const PromptProgress& raw) {
        const PromptProgress p = clamp_prompt_progress(raw);
        if (p.processed <= last_delivered_processed) return false;
        if (pending && p.processed <= latest.processed) {
            latest.time_ms = std::max(latest.time_ms, p.time_ms);
            return false;
        }
        latest = p;
        pending = true;
        return true;
    }

    bool take_locked(PromptProgress& out) {
        if (!pending) return false;
        out = latest;
        pending = false;
        last_delivered_processed = out.processed;
        return true;
    }
};

} // namespace xe2
