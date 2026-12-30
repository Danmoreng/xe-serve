// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "minicpmo55_spoken.hpp"
#include "minicpmo55_session_plan.hpp"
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
void boundaries() {
    // A turn terminal is the last eligible speech row. A subsequent
    // unexpected text/control draw cannot advance KV or repetition history.
    for (int extra : {97, t.turn_eos, t.unit_end, t.ai_spoken_slot_start, t.chunk_eos, t.chunk_tts_eos}) {
        Controller c(t, {});
        Trace e;
        Ids draws{33, t.turn_eos, extra}, history(512, 32);
        size_t i = 0;
        auto out = mcpo_live::spoken_track(e, c, [&] { return draws.at(i++); }, &history);
        int end = extra == t.chunk_tts_eos ? t.chunk_tts_eos : t.chunk_eos;
        assert(e.consumed == Ids({t.speak, 33, t.turn_eos, end, t.ai_spoken_slot_end, t.unit_end}));
        assert(out.end && !c.open_turn() && out.hidden.size() == 4096);
        assert(out.caption == Ids({33}) && out.speech == Ids({33, t.turn_eos}));
        assert(history.size() == 512 && history[510] == 32 && history[511] == 33);
    }
    Controller::Config bad;
    bad.max_spoken_steps = 1;
    Controller c(t, bad);
    Trace e;
    try {
        mcpo_live::spoken_track(e, c, [] { return 0; });
        assert(false);
    } catch (const std::invalid_argument&) {
    }
    assert(e.consumed.empty() && !c.open_turn());
    for (float f : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                    -std::numeric_limits<float>::infinity()}) {
        float logits[] = {0.f, f, 1.f};
        try {
            mcpo_live::check_raw_logits(logits);
            assert(false);
        } catch (const std::runtime_error&) {
        }
    }
    try {
        mcpo_live::check_raw_logits({});
        assert(false);
    } catch (const std::runtime_error&) {
    }
    assert(!mcpo_live::must_finish(90, 18, 20));
    assert(mcpo_live::must_finish(89, 18, 20));
    assert(mcpo_live::must_finish(45, 18, 20));
    try {
        mcpo_live::must_finish(44, 18, 20);
        assert(false);
    } catch (const std::length_error&) {
    }
}

void layout() {
    Controller::Config opt;
    opt.force_listen_count = 2;
    Controller c(t, opt);
    MiniCPMO55Config cfg;
    std::unordered_set<std::string> seen;
    MiniCPMO55Input in;
    in.id = "u";
    Ids text{18};
    auto plan = [&](int kv, int n, bool camera = true) {
        return mcpo_live::plan_unit(in, text, seen, c, cfg, camera, 10, kv, n);
    };
    auto reject = [&](bool camera = true) {
        try {
            plan(10, 512, camera);
            assert(false);
        } catch (const std::invalid_argument&) {
        }
    };
    auto first = plan(10, 35);
    assert(first.ids == Ids({t.unit_start, 18, t.ai_spoken_slot_start}) && !first.rollover);
    assert(plan(11, 35).rollover);
    try {
        plan(10, 34);
        assert(false);
    } catch (const std::length_error&) {
    }
    assert(c.decide(0, 7).forced_listen);
    assert(!mcpo_live::rollover_turn(c));
    assert(c.decide(0, 7).forced_listen);
    assert(c.decide(0, 7).speak);
    c.commit_unit("prev");
    assert(mcpo_live::rollover_turn(c) == 1);
    assert(!c.open_turn() && c.epoch() == 1 && c.unit_index() == 1 && c.turn_id() == 1);
    assert(c.snapshot().last_committed_input_id == "prev");
    seen.insert(in.id);
    reject();
    seen.clear();
    text.clear();
    reject();
    in.audio.resize(15999);
    reject();
    in.audio.resize(16000);
    in.audio.back() = std::numeric_limits<float>::quiet_NaN();
    reject();
    in.audio.back() = 1.01f;
    reject();
    in.audio.back() = 0.f;
    auto mic = plan(10, 512);
    assert(mic.aud_start == 2 && mic.img_start == 0 && mic.audio_rows == 10);
    for (int step : {0, -1, 51}) {
        cfg.audio.pool_step = step;
        reject();
    }
    cfg.audio.pool_step = 4;
    assert(plan(10, 512).audio_rows == 12);
    cfg.audio.pool_step = 5;
    assert(mcpo_live::minimum_fc_rows(cfg, false) == 14);
    in.width = in.height = 32;
    in.rgb.resize(32 * 32 * 3);
    assert(int(plan(10, 1024).ids.size()) == mcpo_live::minimum_fc_rows(cfg, true));
    in.rgb.clear();
    in.width = 512;
    in.height = 384;
    reject();
    in.rgb.resize(in.width * in.height * 3);
    reject(false);
    text = {12, 13};
    auto all = plan(10, 512);
    assert(all.img_start == 3 && all.grid.num_vision_rows() == 63 && all.aud_start == 69);
    Ids ids{t.unit_start, t.user_video_slot_start, t.image_start};
    ids.insert(ids.end(), 63, t.unk_image_placeholder);
    ids.insert(ids.end(), {t.image_end, t.user_video_slot_end, t.user_audio_slot_start});
    ids.insert(ids.end(), 10, t.audio_placeholder);
    ids.insert(ids.end(), {t.user_audio_slot_end, 12, 13, t.ai_spoken_slot_start});
    assert(all.ids == ids);
    for (size_t i = 0; i < MiniCPMO55Session::max_inputs; ++i) seen.insert(std::to_string(i));
    try {
        plan(10, 512);
        assert(false);
    } catch (const std::length_error&) {
    }
}
} // namespace
int main() {
    sampler();
    tracks();
    boundaries();
    layout();
}
