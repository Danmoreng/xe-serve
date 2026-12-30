// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace xe2 {

// Session-local microphone segmentation. Captions are display-only and
// never enter the conversation's token stream. Drafts replace the text for
// the same id. An empty final revision retracts an inaudible utterance.
class MicrophoneCaptions {
  public:
    struct Event {
        uint64_t id;
        std::string input_id;
        bool final;
        std::string text;
    };
    using Events = std::vector<Event>;
    using Score = std::function<std::vector<float>(std::span<const float>)>;
    using Recognize = std::function<std::string(std::span<const float>)>;
    using Reset = std::function<void()>;
    static constexpr int hop = 512, max_hops = 545;

    MicrophoneCaptions(Score score, Recognize recognize, Reset reset)
        : score_(std::move(score)), recognize_(std::move(recognize)), reset_(std::move(reset)) {
        clear();
    }

    void clear() {
        buffer.clear();
        history.clear();
        begin.clear();
        last_id.clear();
        reset_segment();
        reset_();
    }
    Events append(const std::string& id, std::span<const float> pcm) { return ingest(id, pcm, false); }
    Events finish(const std::string& id, std::span<const float> tail) { return ingest(id, tail, true); }
    Events finish() {
        Events out;
        flush(out);
        return out;
    }

  private:
    void discard_failed_segment() noexcept {
        // Preserve the original callback error even if device reset fails.
        try {
            clear();
        } catch (...) {
        }
    }
    Events ingest(const std::string& id, std::span<const float> pcm, bool closing) {
        if (id.empty() || pcm.size() != 16000)
            throw std::invalid_argument("Captions: expected one sealed microphone unit");
        for (float x : pcm)
            if (!(x >= -1 && x <= 1)) throw std::invalid_argument("Captions: invalid microphone PCM");
        Events out;
        const size_t carry = buffer.size();
        buffer.insert(buffer.end(), pcm.begin(), pcm.end());
        const size_t n = buffer.size() / hop;
        try {
            auto scores = score_(std::span<const float>(buffer.data(), n * hop));
            if (scores.size() != n) throw std::runtime_error("Captions: wrong VAD count");
            for (size_t i = 0; i < n; ++i)
                consume(i == 0 && carry >= hop / 2 ? last_id : id, buffer.data() + i * hop, scores[i], out);
        } catch (...) {
            // Callbacks can have advanced the recurrent state. Do not retry
            // the same samples against that state or retain oversized carry.
            discard_failed_segment();
            throw;
        }
        buffer.erase(buffer.begin(), buffer.begin() + n * hop);
        last_id = id;
        if (closing) {
            flush(out);
            return out;
        }
        const int interval = count() < 225 ? 28 : 58;
        if (voiced >= 10 && count() - last_draft >= interval) {
            last_draft = count();
            std::string draft;
            try {
                draft = recognize_(segment);
            } catch (...) {
                discard_failed_segment();
                throw;
            }
            if (!draft.empty() && draft != last_text) {
                last_text = draft;
                out.push_back({serial, begin, false, std::move(draft)});
            }
        }
        return out;
    }
    void flush(Events& out) {
        try {
            if (!buffer.empty()) {
                buffer.resize(hop, 0);
                auto scores = score_(buffer);
                if (scores.size() != 1) throw std::runtime_error("Captions: missing tail VAD");
                consume(last_id, buffer.data(), scores.front(), out);
            }
            finalize(out);
        } catch (...) {
            discard_failed_segment();
            throw;
        }
        clear();
    }
    struct Frame {
        std::string id;
        std::array<float, hop> audio;
    };
    Score score_;
    Recognize recognize_;
    Reset reset_;
    std::deque<Frame> history;
    std::vector<float> buffer, segment;
    std::string begin, last_id, last_text;
    uint64_t serial = 0;
    int hits = 0, voiced = 0, silence = 0, last_draft = 0;
    int count() const { return int(segment.size() / hop); }

    void reset_segment() {
        segment.clear();
        last_text.clear();
        hits = voiced = silence = last_draft = 0;
    }
    void remember(const std::string& id, const float* row) {
        if (history.size() == 13) history.pop_front();
        auto& f = history.emplace_back();
        f.id = id;
        std::copy_n(row, hop, f.audio.begin());
    }
    void consume(const std::string& id, const float* row, float score, Events& out) {
        if (!(score >= 0 && score <= 1)) throw std::runtime_error("Captions: invalid speech probability");
        remember(id, row);
        if (segment.empty()) {
            hits = score >= .54f ? hits + 1 : std::max(0, hits - 1);
            if (hits < 3) return;
            ++serial;
            begin = history[history.size() - std::min<size_t>(4, history.size())].id;
            for (const auto& f : history) segment.insert(segment.end(), f.audio.begin(), f.audio.end());
            voiced = 3;
            out.push_back({serial, begin, false, {}});
            return;
        }
        segment.insert(segment.end(), row, row + hop);
        if (score >= .35f) {
            silence = 0;
            ++voiced;
        } else {
            ++silence;
        }
        // 576 ms pause, or 192 ms after ~12 s. Hard cap at 17.44 s.
        if (silence >= 18 || (count() >= 380 && silence >= 6) || count() >= max_hops) finalize(out);
    }
    void finalize(Events& out) {
        if (segment.empty()) return;
        auto pcm = std::span<const float>(segment).first(segment.size() - hop * std::max(0, silence - 7));
        double sum = 0, square = 0;
        for (double x : pcm) {
            sum += x;
            square += x * x;
        }
        double mean = sum / pcm.size(), var = square / pcm.size() - mean * mean;
        bool valid = voiced >= 5 && var >= .0014 * .0014;
        out.push_back({serial, begin, true, valid ? recognize_(pcm) : std::string{}});
        while (history.size() > size_t(std::min(8, silence))) history.pop_front();
        reset_segment();
    }
};
} // namespace xe2
