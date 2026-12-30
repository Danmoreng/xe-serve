// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "minicpmo55_spoken.hpp"
#include <cassert>
#include <limits>

using namespace xe2;
namespace {
using Ids = std::vector<int>;
using Controller = MiniCPMO55NoFcController;
const MiniCPMO55TokenTable t;

struct Trace {
    Ids consumed;
    std::pair<float, float> decision{0, 7};
    auto read_last_listen_speak_logits() { return decision; }
    void step_token(int id) { consumed.push_back(id); }
    void prefill_tokens(const Ids& ids) { consumed.insert(consumed.end(), ids.begin(), ids.end()); }
    void read_final_hidden_bf16(std::vector<uint16_t>& data) {
        data.assign(2048, static_cast<uint16_t>(consumed.back()));
    }
};

void sampler() {
    Controller c(t, {});
    const float masked = -std::numeric_limits<float>::infinity();
    std::vector<float> logits(t.kLlmVocabSize, masked);
    logits[1] = 0;
    logits[t.user_video_slot_start] = logits[t.listen] = logits[t.speak] = 50;
    logits[t.chunk_eos] = 0;
    int draws = 0;
    auto uniform = [&]() {
        ++draws;
        return 0.75;
    };
    auto sample = [&](bool greedy, Ids history = Ids{}) {
        auto copy = logits;
        return mcpo_live::sample_spoken(copy, c, history, greedy, uniform);
    };
    assert(sample(false) == t.chunk_eos && draws == 1);
    // Padding counts in the pre-draw only. Its large mass makes EOS unlikely.
    logits[t.tts_pad] = 8;
    assert(sample(false) == 1 && draws == 3);
    logits[t.tts_pad] = masked;
    logits[1] = 10;
    logits[2] = 9.6f;
    assert(sample(true, {1, 1}) == 2 && draws == 3);
    logits[2] = 9.3f;
    assert(sample(true, {1, 1}) == 1);
    logits[1] = -10;
    logits[2] = -10.4f;
    logits[t.chunk_eos] = masked;
    assert(sample(true, {1, 1}) == 2);
    Ids history(513, 15);
    history.front() = 1;
    assert(sample(true, history) == 1);
    logits.assign(t.kLlmVocabSize, masked);
    for (int i = 0; i < 101; ++i) logits[i] = 0;
    assert(sample(false) == 60 && draws == 5); // keep 81, ties across top-k
    logits[0] = std::numeric_limits<float>::quiet_NaN();
    try {
        sample(true);
        assert(false);
    } catch (const std::runtime_error&) {
    }
}

void tracks() {
    Controller c(t, {});
    Trace e;
    Ids scripted{33, 34, t.turn_eos, t.chunk_tts_eos};
    size_t index = 0;
    auto x = mcpo_live::spoken_track(e, c, [&] { return scripted.at(index++); });
    assert(x.decision.speak && x.end && !c.open_turn());
    assert(e.consumed ==
           Ids({t.speak, 33, 34, t.turn_eos, t.chunk_tts_eos, t.ai_spoken_slot_end, t.unit_end}));
    assert(x.speech == Ids({33, 34, t.turn_eos}) && x.caption == Ids({33, 34}));
    assert(x.hidden.size() == 6144 && x.hidden[0] == 33 && x.hidden[2048] == 34 &&
           x.hidden[4096] == static_cast<uint16_t>(t.turn_eos));
    c.commit_unit("first");

    e.consumed.clear();
    auto empty = mcpo_live::spoken_track(e, c, [&] { return t.chunk_eos; });
    assert(empty.speech.empty() && empty.hidden.empty() && !empty.end && c.open_turn());
    e.decision = {7, 0};
    e.consumed.clear();
    int sampled = 0;
    auto locked = mcpo_live::spoken_track(e, c, [&] {
        ++sampled;
        return 35;
    });
    assert(locked.decision.locked_continuation && sampled == 18 && e.consumed.size() == 22);
    assert(e.consumed[19] == t.chunk_eos && e.consumed.back() == t.unit_end);
    c.commit_unit("last");
    auto ack = c.interrupt(1);
    assert(ack.last_committed_input_id == "last" && ack.new_epoch == 2);
    assert(c.interrupt(1).recovery == "already_retired");
    e.consumed.clear();
    auto listen = mcpo_live::spoken_track(e, c, [] {
        assert(false);
        return 1;
    });
    assert(!listen.decision.speak && e.consumed == Ids({t.listen, t.ai_spoken_slot_end, t.unit_end}));
    Controller::Config cfg;
    cfg.generate_audio = false;
    cfg.force_listen_count = 1;
    Controller silent(t, cfg);
    e.decision = {0, 7};
    assert(mcpo_live::spoken_track(e, silent, [] { return 1; }).decision.forced_listen);
    auto caption = mcpo_live::spoken_track(e, silent, [] { return 1; });
    assert(caption.caption.size() == 18 && caption.speech.empty() && caption.hidden.empty());
}
} // namespace
int main() {
    sampler();
    tracks();
}
