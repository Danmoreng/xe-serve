// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "minicpmo55_live_tools.hpp"
#include "minicpmo55_spoken.hpp"

namespace xe2::mcpo_live {

// Legal token set at one model-owned step. Forced framework markers never
// enter a sample, a public caption or a Talker input embedding.
struct FcChoices {
    bool text = false;
    int a = -1, b = -1, c = -1;
    bool allows(int id, const MiniCPMO55TokenTable& t) const {
        return id >= 0 && ((text && id < t.endoftext) || id == a || id == b || id == c);
    }
    template <class Draw>
    int sample(std::span<float> logits, const MiniCPMO55TokenTable& t, std::span<const int> history,
               bool greedy, Draw&& draw) const {
        if (logits.size() != MiniCPMO55TokenTable::kLlmVocabSize)
            throw std::invalid_argument("MiniCPM-o: wrong FC vocabulary");
        check_raw_logits(logits);
        for (int i = text ? t.endoftext : 0; i < int(logits.size()); ++i)
            if (i != a && i != b && i != c) logits[i] = -std::numeric_limits<float>::infinity();
        // OpenBMB greedy FC bypasses all repetition penalties.
        return sample_filtered(logits, t, greedy ? std::span<const int>{} : history, greedy, draw);
    }
};

inline FcChoices spoken_choices(const Fc& ctrl) {
    using S = Fc::SpokenState;
    const auto& t = ctrl.tokens();
    switch (ctrl.spoken_state()) {
    case S::AfterSpeakNewTurn:
        return {true, t.turn_eos};
    case S::AfterSpeakCont:
        return {true, t.turn_eos, t.tts_pad};
    case S::SpokenTextBody:
        return {true, t.turn_eos, t.chunk_eos};
    default:
        throw std::logic_error("MiniCPM-o: invalid FC spoken step");
    }
}

inline FcChoices private_choices(const LiveTools& fc) {
    using S = Fc::NonSpokenState;
    const auto& t = fc.ctrl.tokens();
    const auto tool = fc.can_open_tool() ? t.tool_call_start : -1;
    switch (fc.ctrl.non_spoken_state()) {
    case S::Entry:
        return {false, t.no_action, t.think_start, tool};
    case S::AfterWrapper:
    case S::EosOwed:
        return {false, t.non_spoken_eos, t.think_start, tool};
    case S::InThink:
        return {true, t.think_end};
    case S::InToolCallEmpty:
        return {true};
    case S::InToolCallBody:
        return {true, t.tool_call_end};
    default:
        throw std::logic_error("MiniCPM-o: invalid FC private step");
    }
}

// The last prefill row is <ai_spoken_slot>. Leave the next set of
// logits on the non-spoken opener, even when the decision was LISTEN.
template <class Backend, class Next>
SpokenChunk fc_spoken(Backend& engine, LiveTools& fc, MiniCPMO55Output& out, bool audio,
                      std::vector<int>& history, Next&& next) {
    auto& ctrl = fc.ctrl;
    const auto& t = ctrl.tokens();
    auto [listen, speak] = engine.read_last_listen_speak_logits();
    SpokenChunk chunk;
    chunk.decision = ctrl.begin_spoken_track(listen, speak);
    const auto model = Fc::Actor::Model;
    const auto framework = Fc::Actor::Framework;
    if (!chunk.decision.speak) {
        ctrl.step_spoken(t.ai_spoken_slot_end, framework);
        engine.prefill_tokens({t.listen, t.ai_spoken_slot_end, t.ai_non_spoken_slot_start});
        return chunk;
    }
    if (fc.close_speech) {
        if (!chunk.decision.locked_continuation) throw std::logic_error("MiniCPM-o: unexpected FC interrupt");
        ctrl.step_spoken(t.turn_eos, model);
        ctrl.step_spoken(t.chunk_eos, model);
        ctrl.step_spoken(t.ai_spoken_slot_end, framework);
        engine.prefill_tokens(
            {t.speak, t.turn_eos, t.chunk_eos, t.ai_spoken_slot_end, t.ai_non_spoken_slot_start});
        fc.close_speech = false;
        out.muted_close = chunk.end = true;
        return chunk;
    }
    engine.step_token(t.speak);
    std::vector<uint16_t> row;
    for (int j = 1; j < ctrl.config().max_spoken_steps; ++j) {
        auto choices = spoken_choices(ctrl);
        const int id = next(choices, history);
        if (!choices.allows(id, t)) throw std::logic_error("MiniCPM-o: illegal FC speech choice");
        if (id == t.chunk_eos) break;
        ctrl.step_spoken(id, model);
        engine.step_token(id);
        if (audio) {
            engine.read_final_hidden_bf16(row);
            if (row.size() != 2048) throw std::runtime_error("MiniCPM-o: missing FC hidden row");
            chunk.speech.push_back(id);
            chunk.hidden.insert(chunk.hidden.end(), row.begin(), row.end());
        }
        if (id == t.turn_eos) {
            chunk.end = true;
            break;
        }
        if (id == t.tts_pad) {
            out.pad = true;
            break;
        }
        chunk.caption.push_back(id);
        if (history.size() >= 512) history.erase(history.begin(), history.end() - 511);
        history.push_back(id);
    }
    // Sampled or runtime-supplied EOS has the same legal FSM role.
    ctrl.step_spoken(t.chunk_eos, model);
    ctrl.step_spoken(t.ai_spoken_slot_end, framework);
    engine.prefill_tokens({t.chunk_eos, t.ai_spoken_slot_end, t.ai_non_spoken_slot_start});
    return chunk;
}

template <class Backend, class Next, class Decode>
void fc_non_spoken(Backend& engine, LiveTools& fc, MiniCPMO55Output& out, Next&& next, Decode&& decode) {
    using S = Fc::NonSpokenState;
    auto& ctrl = fc.ctrl;
    const auto& t = ctrl.tokens();
    const auto model = Fc::Actor::Model;
    const auto framework = Fc::Actor::Framework;
    ctrl.begin_non_spoken_track();
    for (int j = 0; j < ctrl.non_spoken_budget(); ++j) {
        const auto state = ctrl.non_spoken_state();
        const auto choices = private_choices(fc);
        const bool thinking = state == S::InThink;
        int id = -1;
        if (fc.drain_partial) {
            if (state == S::InThink)
                id = t.think_end;
            else if (state == S::InToolCallBody)
                id = t.tool_call_end;
            else if (state == S::AfterWrapper || state == S::EosOwed)
                id = t.non_spoken_eos;
            // An empty tool wrapper needs one ordinary model step first.
        }
        if (id < 0)
            id = next(choices, thinking ? std::span<const int>(fc.reasoning) : std::span<const int>{});
        if (!choices.allows(id, t)) throw std::logic_error("MiniCPM-o: illegal non-spoken choice");
        const bool payload =
            (state == S::InToolCallBody || state == S::InToolCallEmpty) && ctrl.is_ordinary_token(id);
        auto piece = payload ? decode(id) : std::string{};
        if (piece.size() + ctrl.tool_bytes() > 16384)
            throw std::length_error("MiniCPM-o: tool wrapper limit reached");
        auto call = ctrl.step_non_spoken(id, model, piece);
        if (call && !call->parse_ok && !fc.drain_partial) out.rejected_call = true;
        if (fc.drain_partial) ctrl.discard_uncommitted();
        if (id == t.think_start || id == t.think_end) {
            fc.reasoning.clear();
        } else if (thinking) {
            if (fc.reasoning.size() == 512) fc.reasoning.erase(fc.reasoning.begin());
            fc.reasoning.push_back(id);
        }
        if (ctrl.non_spoken_state() == S::AfterEosOrBudget) {
            out.non_spoken_reason = id == t.no_action ? "no_action" : "eos";
            fc.drain_partial = false;
            ctrl.step_non_spoken(t.ai_non_spoken_slot_end, framework);
            engine.prefill_tokens({id, t.ai_non_spoken_slot_end, t.unit_end});
            return;
        }
        engine.step_token(id);
    }
    ctrl.step_non_spoken(t.non_spoken_budget_reached, framework);
    ctrl.step_non_spoken(t.ai_non_spoken_slot_end, framework);
    engine.prefill_tokens({t.non_spoken_budget_reached, t.ai_non_spoken_slot_end, t.unit_end});
    out.non_spoken_reason = "budget_reached";
}
} // namespace xe2::mcpo_live
