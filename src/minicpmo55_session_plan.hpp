// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "minicpmo55_session.hpp"
#include <algorithm>
#include <span>
#include <unordered_set>

namespace xe2::mcpo_live {

// Preflight the complete ordered unit, including reserved spoken suffix,
// before mutating the rolling audio encoder, the language KV or GDN.
struct UnitPlan {
    std::vector<int> ids;
    int img_start = 0, aud_start = 0, audio_rows = 0;
    MiniCPMO55VisionGrid grid;
    bool rollover = false;
};

inline int microphone_rows(const MiniCPMO55Config& cfg) {
    if (cfg.audio.pool_step < 1 || cfg.audio.pool_step > 50)
        throw std::invalid_argument("MiniCPM-o: invalid audio pool step");
    return 50 / cfg.audio.pool_step;
}

// FC init must at least admit a complete microphone unit. Omni always
// requires one frame. A larger grid is checked before each actual append.
inline int minimum_fc_rows(const MiniCPMO55Config& cfg, bool omni) {
    const auto& spec = cfg.vision;
    int rows = 4 + microphone_rows(cfg);
    if (omni)
        rows += 4 + compute_minicpmo55_vision_grid(32, 32, 448, spec.patch_size, spec.downsample_16x)
                        .num_vision_rows();
    return rows;
}

template <class Controller>
inline UnitPlan plan_unit(const MiniCPMO55Input& in, std::span<const int> text,
                          const std::unordered_set<std::string>& seen, const Controller& ctrl,
                          const MiniCPMO55Config& cfg, bool vision, int prefix_rows, int kv, int capacity) {
    if (seen.size() >= MiniCPMO55Session::max_inputs)
        throw std::length_error("MiniCPM-o: session input limit reached");
    if (in.id.empty() || in.id.size() > 128 || seen.contains(in.id))
        throw std::invalid_argument("MiniCPM-o: invalid or repeated input ID");
    if (in.audio.empty() && in.rgb.empty() && text.empty())
        throw std::invalid_argument("MiniCPM-o: empty input");
    if (!in.audio.empty() &&
        (in.audio.size() != 16000 ||
         std::any_of(in.audio.begin(), in.audio.end(), [](float f) { return !(f >= -1 && f <= 1); })))
        throw std::invalid_argument("MiniCPM-o: expected 16000 normalized samples");
    if (in.rgb.empty()
            ? (in.width != 0 || in.height != 0)
            : (!vision || in.width < 32 || in.height < 32 || in.width > 1920 || in.height > 1920 ||
               in.width * in.height > 1920 * 1080 || in.rgb.size() != size_t(in.width) * in.height * 3 ||
               in.width > 4 * in.height || in.height > 4 * in.width))
        throw std::invalid_argument("MiniCPM-o: unsupported frame geometry or vision disabled");
    const auto& t = ctrl.tokens();
    UnitPlan plan;
    auto& ids = plan.ids;
    ids.push_back(t.unit_start);
    if (!in.rgb.empty()) {
        const auto& spec = cfg.vision;
        plan.grid =
            compute_minicpmo55_vision_grid(in.width, in.height, 448, spec.patch_size, spec.downsample_16x);
        ids.insert(ids.end(), {t.user_video_slot_start, t.image_start});
        plan.img_start = int(ids.size());
        ids.insert(ids.end(), plan.grid.num_vision_rows(), t.unk_image_placeholder);
        ids.insert(ids.end(), {t.image_end, t.user_video_slot_end});
    }
    if (!in.audio.empty()) {
        plan.audio_rows = microphone_rows(cfg);
        ids.push_back(t.user_audio_slot_start);
        plan.aud_start = int(ids.size());
        ids.insert(ids.end(), plan.audio_rows, t.audio_placeholder);
        ids.push_back(t.user_audio_slot_end);
    }
    ids.insert(ids.end(), text.begin(), text.end());
    ids.push_back(t.ai_spoken_slot_start);
    const int rows = ctrl.max_unit_rows(int(ids.size()));
    if (rows > capacity - prefix_rows)
        throw std::length_error("MiniCPM-o: input cannot fit even in a fresh context");
    plan.rollover = rows > capacity - kv;
    return plan;
}

inline uint64_t rollover_turn(MiniCPMO55NoFcController& ctrl) {
    auto state = ctrl.snapshot();
    const auto aborted = state.open_turn ? state.turn_id : 0;
    state.open_turn = state.turn_interrupted = false;
    ctrl.restore(state); // Preserve input, remaining warmup, turn and cancellation counters.
    return aborted;
}

inline constexpr int acoustic_rows = 25;
// Up to 18 eligible rows, plain text EOS, audio BOS and 25 S3 codes.
// The discarded 26th draw does not advance KV. Reserve the *next* closing
// suffix as well, so even a worst-case continuation can end cleanly.
inline bool must_finish(int room, int rows, int max_spoken_steps) {
    const int reserve = rows + 2 + acoustic_rows;
    if (reserve > room) throw std::length_error("MiniCPM-o: insufficient Talker context");
    return room - reserve < max_spoken_steps + acoustic_rows;
}

} // namespace xe2::mcpo_live
