// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "minicpmo55_duplex.hpp"
#include "minicpmo55_fc_xml.hpp"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xe2 {

// FC duplex protocol finite-state machine & tool call ledger (Section 7.2, Appendix F.4).
// Implements:
// - Separate spoken and non-spoken tracks with strict framework vs model actor & step-budget tracking
// - Revised padding protocol: TTS_PAD allowed after SPEAK on continuation only (never on a new turn),
//   followed strictly by SPOKEN_SLOT_EOS (AfterPad); bare SPEAK -> SPOKEN_SLOT_EOS rejected
// - Non-spoken track: <|no_action|>, <tool_call>...</tool_call> (min 1 ordinary payload token),
//   <think>...</think> (empty reasoning allowed), multi-wrapper, budget cut across units, and
//   persisted eos_owed across units & snapshots when a budget cut lands right after a wrapper closes
// - OpenBMB minicpm4_xml attribute syntax (<function name="..."><param name="...">...</param></function>),
//   CDATA & XML entity unescaping, schema-guided casting, explicit parse_ok/parse_error, validated-only staging
// - FIFO input-event lease with exact wrapper + outer-marker row accounting and duplicate pending-result rejection
// - Session-scoped call ledger and FC Omni fixed vision-grid lock
class MiniCPMO55FcController {
public:
    static constexpr int kPerEventWrapperRows = 6;
    static constexpr int kOuterEventSlotMarkerRows = 2;

    enum class Actor : uint8_t { Framework, Model };

    enum class SpokenState : uint8_t {
        ExpectDecision,      // Must emit LISTEN or SPEAK (binary rule, open-turn locked to SPEAK)
        AfterListen,         // Must consume AI_SPOKEN_SLOT_END (Framework)
        AfterSpeakNewTurn,   // Ordinary text or SPOKEN_TURN_EOS (TTS_PAD & SPOKEN_SLOT_EOS forbidden)
        AfterSpeakCont,      // Ordinary text, TTS_PAD (-> AfterPad), or SPOKEN_TURN_EOS (bare SPOKEN_SLOT_EOS forbidden)
        SpokenTextBody,      // Ordinary text, SPOKEN_TURN_EOS, or SPOKEN_SLOT_EOS
        AfterPad,            // Just emitted TTS_PAD: ONLY SPOKEN_SLOT_EOS allowed (pad & turn_eos never share a slot)
        AfterTurnEos,        // Must emit SPOKEN_SLOT_EOS (Model)
        AfterSlotEos,        // Must consume AI_SPOKEN_SLOT_END (Framework)
        Closed
    };

    enum class NonSpokenState : uint8_t {
        Entry,               // <|no_action|>, <think>, or <tool_call>
        EosOwed,             // Previous unit ended by budget right after a wrapper closed: <|non_spoken_eos|> or opener
        InThink,             // Ordinary tokens or </think> (empty allowed)
        InToolCallEmpty,     // Must emit >= 1 ordinary token before </tool_call>
        InToolCallBody,      // Ordinary tokens or </tool_call>
        AfterWrapper,        // <|non_spoken_eos|>, or (<think>/<tool_call> when allow_multi_wrapper_per_slot)
        AfterEosOrBudget,    // Must consume AI_NON_SPOKEN_SLOT_END (Framework)
        Closed
    };

    struct Config {
        double ls_threshold = 0.3;
        int force_listen_count = 0;
        int max_spoken_steps = 24;        // Must be >= 2 so budget cut cannot illegally close after SPEAK
        int max_non_spoken_listen = 45;   // Positive budget on listen units
        int max_non_spoken_speak = 25;    // Positive budget on speak units
        int max_event_rows_per_unit = 512;
        bool omni_mode = true;            // true => require 1 frame with locked geometry; false => audio-only
        bool allow_multi_wrapper_per_slot = true;
    };

    using ToolParamSchema = MiniCPMO55ToolParamSchema;
    using ToolDefinition = MiniCPMO55ToolDefinition;

    struct PendingToolEvent {
        std::string call_id;
        std::string content;
        int estimated_rows = 0;
        bool is_standalone = false;
    };

    struct CommittedToolCall {
        uint64_t session_id = 0;
        uint64_t epoch = 0;
        uint64_t unit_index = 0;
        std::string call_id;
        std::string raw_xml;
        std::string name;
        std::string arguments_json;
        bool parse_ok = false;
        std::string parse_error;
    };

    struct Snapshot {
        bool open_turn = false;
        int remaining_force_listen = 0;
        uint64_t unit_index = 0;
        uint64_t turn_id = 0;
        bool open_tool_wrapper = false;
        bool open_tool_has_payload = false;
        bool open_think_wrapper = false;
        bool non_spoken_eos_owed = false;
        std::string pending_tool_payload;
        bool geometry_locked = false;
        int locked_out_h = 0;
        int locked_out_w = 0;
    };

    MiniCPMO55FcController(uint64_t session_id, MiniCPMO55TokenTable tokens, Config cfg)
        : session_id_(session_id), tok_(tokens), cfg_(cfg), remaining_force_listen_(cfg.force_listen_count) {
        if (cfg_.max_spoken_steps < 2 || cfg_.max_non_spoken_listen <= 0 || cfg_.max_non_spoken_speak <= 0) {
            throw std::invalid_argument("MiniCPM-o 5.5 FC: spoken budget must be >= 2 and non-spoken budgets > 0");
        }
    }

    void register_tool_definition(ToolDefinition def) {
        if (def.name.empty()) {
            throw std::invalid_argument("MiniCPM-o 5.5 FC: tool definition name cannot be empty");
        }
        tool_defs_[def.name] = std::move(def);
    }

    void clear_tool_definitions() { tool_defs_.clear(); }

    // Lock / validate vision geometry for FC Omni mode (Appendix D.1 item 1).
    void validate_media_geometry(bool has_frame, int out_h, int out_w) {
        if (!cfg_.omni_mode) {
            if (has_frame) {
                throw std::invalid_argument("MiniCPM-o 5.5 FC audio-only mode rejects video frames");
            }
            return;
        }
        if (!has_frame || out_h <= 0 || out_w <= 0) {
            throw std::invalid_argument("MiniCPM-o 5.5 FC omni mode requires exactly one valid frame per unit");
        }
        if (!geometry_locked_) {
            geometry_locked_ = true;
            locked_out_h_ = out_h;
            locked_out_w_ = out_w;
        } else if (out_h != locked_out_h_ || out_w != locked_out_w_) {
            throw std::invalid_argument("MiniCPM-o 5.5 FC: mid-session frame geometry change rejected (" +
                                        std::to_string(out_h) + "x" + std::to_string(out_w) +
                                        " != locked " + std::to_string(locked_out_h_) + "x" +
                                        std::to_string(locked_out_w_) + ")");
        }
    }

    // Conservative FC unit row budget (Section 11.2):
    //   prefill_rows + event_rows + max_spoken_steps + 2 + 1 + max(listen, speak) + 1 + 2
    int max_unit_rows(int prefill_rows, int leased_event_rows = 0) const {
        const int non_spoken_max = std::max(cfg_.max_non_spoken_listen, cfg_.max_non_spoken_speak);
        return prefill_rows + leased_event_rows + cfg_.max_spoken_steps + 2 + 1 + non_spoken_max + 1 + 2;
    }

    // Queue a completed tool result (validates live session ID, matching outstanding call,
    // no duplicate pending terminal result, and exact single-event fit including outer slot markers).
    bool enqueue_tool_result(uint64_t callback_session_id, const std::string& call_id,
                             const std::string& content, int estimated_rows) {
        if (callback_session_id != session_id_) return false; // Reject stale session callback
        if (!outstanding_calls_.count(call_id)) return false; // Unknown or already committed call
        if (pending_result_call_ids_.count(call_id)) return false; // Duplicate terminal callback before commit
        const int min_slot_rows = estimated_rows + kPerEventWrapperRows + kOuterEventSlotMarkerRows;
        if (estimated_rows <= 0 || min_slot_rows > cfg_.max_event_rows_per_unit) {
            throw std::invalid_argument("MiniCPM-o 5.5 FC: single tool result (" +
                                        std::to_string(estimated_rows) + " + " +
                                        std::to_string(kPerEventWrapperRows + kOuterEventSlotMarkerRows) +
                                        " wrapper/slot rows) exceeds event row budget " +
                                        std::to_string(cfg_.max_event_rows_per_unit));
        }
        pending_result_call_ids_.insert(call_id);
        pending_events_.push_back({call_id, content, estimated_rows, false});
        return true;
    }

    // Lease a bounded FIFO prefix of complete pending events WITHOUT deleting them.
    // Accounts for both per-event wrappers (+6) and the outer <input_event_slot>..</input_event_slot> (+2)
    // during admission so total_rows is guaranteed <= max_event_rows_per_unit.
    struct EventLease {
        size_t count = 0;
        int total_rows = 0;
        std::vector<PendingToolEvent> events;
    };

    EventLease lease_pending_events(int other_rows = 0) const {
        if (other_rows < 0 || (other_rows && other_rows > cfg_.max_event_rows_per_unit - kOuterEventSlotMarkerRows))
            throw std::invalid_argument("MiniCPM-o 5.5 FC: invalid standalone event size");
        EventLease lease;
        int rows = 0;
        for (const auto& ev : pending_events_) {
            const int extra = ev.estimated_rows + kPerEventWrapperRows +
                              (lease.count == 0 ? kOuterEventSlotMarkerRows : 0);
            if (rows + extra > cfg_.max_event_rows_per_unit - other_rows && (other_rows || lease.count)) break;
            if (lease.count == 0 && extra > cfg_.max_event_rows_per_unit) {
                throw std::invalid_argument("MiniCPM-o 5.5 FC: single event cannot fit in empty event slot");
            }
            rows += extra;
            lease.events.push_back(ev);
            ++lease.count;
        }
        lease.total_rows = rows;
        return lease;
    }

    void commit_event_lease(const EventLease& lease) {
        const size_t n = std::min(lease.count, pending_events_.size());
        for (size_t i = 0; i < n; ++i) {
            if (!pending_events_.front().is_standalone) {
                const std::string& cid = pending_events_.front().call_id;
                outstanding_calls_.erase(cid);
                pending_result_call_ids_.erase(cid);
            }
            pending_events_.pop_front();
        }
    }

    size_t pending_event_count() const { return pending_events_.size(); }

    // Begin spoken track for a unit (step 0 uses binary FP32 rule even under greedy FC decoding!).
    MiniCPMO55LsDecision begin_spoken_track(float logit_listen, float logit_speak) {
        spoken_state_ = SpokenState::ExpectDecision;
        spoken_steps_ = 0;
        unit_spoke_ = false;
        const bool was_open = open_turn_;
        auto d = evaluate_minicpmo55_ls_decision(logit_listen, logit_speak, cfg_.ls_threshold,
                                                 open_turn_, /*turn_interrupted=*/false,
                                                 remaining_force_listen_,
                                                 /*revised_open_turn_priority=*/true, tok_);
        if (!was_open && remaining_force_listen_ > 0) --remaining_force_listen_;
        if (d.speak) {
            unit_spoke_ = true;
            if (!was_open) {
                ++turn_id_;
                open_turn_ = true;
                spoken_state_ = SpokenState::AfterSpeakNewTurn;
            } else {
                spoken_state_ = SpokenState::AfterSpeakCont;
            }
        } else {
            spoken_state_ = SpokenState::AfterListen;
        }
        ++spoken_steps_;
        return d;
    }

    // Validate and advance spoken FSM on one emitted/forced token.
    // Enforces actor ownership (Model inside spoken slot, Framework for </ai_spoken_slot>)
    // and max_spoken_steps budget.
    void step_spoken(int32_t token_id, Actor actor) {
        const bool is_ordinary = is_ordinary_token(token_id);
        auto require_model = [&]() {
            if (actor != Actor::Model) {
                throw std::runtime_error("MiniCPM-o 5.5 FC FSM: spoken slot symbol must be supplied by Actor::Model");
            }
        };
        switch (spoken_state_) {
            case SpokenState::AfterListen:
                if (actor != Actor::Framework || token_id != tok_.ai_spoken_slot_end) {
                    throw std::runtime_error("MiniCPM-o 5.5 FC FSM: expected framework </ai_spoken_slot> after LISTEN");
                }
                spoken_state_ = SpokenState::Closed;
                return;
            case SpokenState::AfterSpeakNewTurn:
                require_model();
                if (spoken_steps_ >= cfg_.max_spoken_steps) {
                    throw std::runtime_error("MiniCPM-o 5.5 FC FSM: spoken step budget exhausted after SPEAK");
                }
                if (token_id == tok_.tts_pad) {
                    throw std::runtime_error("MiniCPM-o 5.5 FC FSM: TTS_PAD is illegal at start of a new turn");
                }
                if (token_id == tok_.turn_eos) {
                    open_turn_ = false;
                    spoken_state_ = SpokenState::AfterTurnEos;
                } else if (is_ordinary) {
                    spoken_state_ = SpokenState::SpokenTextBody;
                } else {
                    throw std::runtime_error("MiniCPM-o 5.5 FC FSM: illegal token after SPEAK on new turn");
                }
                ++spoken_steps_;
                return;
            case SpokenState::AfterSpeakCont:
                require_model();
                if (spoken_steps_ >= cfg_.max_spoken_steps) {
                    throw std::runtime_error("MiniCPM-o 5.5 FC FSM: spoken step budget exhausted after SPEAK continuation");
                }
                if (token_id == tok_.tts_pad) {
                    spoken_state_ = SpokenState::AfterPad;
                } else if (is_ordinary) {
                    spoken_state_ = SpokenState::SpokenTextBody;
                } else if (token_id == tok_.turn_eos) {
                    open_turn_ = false;
                    spoken_state_ = SpokenState::AfterTurnEos;
                } else {
                    // Bare SPEAK -> SPOKEN_SLOT_EOS is illegal under the revised FC grammar!
                    throw std::runtime_error("MiniCPM-o 5.5 FC FSM: illegal token after SPEAK on continuation");
                }
                ++spoken_steps_;
                return;
            case SpokenState::SpokenTextBody:
                require_model();
                if (is_ordinary) {
                    if (spoken_steps_ >= cfg_.max_spoken_steps) {
                        throw std::runtime_error("MiniCPM-o 5.5 FC FSM: spoken step budget exhausted; must close slot");
                    }
                    ++spoken_steps_;
                    return;
                }
                if (token_id == tok_.turn_eos) {
                    if (spoken_steps_ >= cfg_.max_spoken_steps) {
                        throw std::runtime_error("MiniCPM-o 5.5 FC FSM: spoken step budget exhausted before TURN_EOS");
                    }
                    open_turn_ = false;
                    spoken_state_ = SpokenState::AfterTurnEos;
                    ++spoken_steps_;
                    return;
                }
                if (token_id == tok_.chunk_eos) {
                    spoken_state_ = SpokenState::AfterSlotEos;
                    ++spoken_steps_;
                    return;
                }
                throw std::runtime_error("MiniCPM-o 5.5 FC FSM: illegal token in SpokenTextBody");
            case SpokenState::AfterPad:
                require_model();
                if (token_id != tok_.chunk_eos) {
                    throw std::runtime_error("MiniCPM-o 5.5 FC FSM: expected SPOKEN_SLOT_EOS (<|chunk_eos|>) immediately after TTS_PAD");
                }
                spoken_state_ = SpokenState::AfterSlotEos;
                ++spoken_steps_;
                return;
            case SpokenState::AfterTurnEos:
                require_model();
                if (token_id != tok_.chunk_eos) {
                    throw std::runtime_error("MiniCPM-o 5.5 FC FSM: expected SPOKEN_SLOT_EOS (<|chunk_eos|>) after SPOKEN_TURN_EOS");
                }
                spoken_state_ = SpokenState::AfterSlotEos;
                ++spoken_steps_;
                return;
            case SpokenState::AfterSlotEos:
                if (actor != Actor::Framework || token_id != tok_.ai_spoken_slot_end) {
                    throw std::runtime_error("MiniCPM-o 5.5 FC FSM: expected framework </ai_spoken_slot> after SPOKEN_SLOT_EOS");
                }
                spoken_state_ = SpokenState::Closed;
                return;
            default:
                throw std::runtime_error("MiniCPM-o 5.5 FC FSM: spoken track already closed or uninitialized");
        }
    }

    // Legal revised cancellation sequence for an open turn on xe.interrupt (Section 9.2 item 5):
    //   SPEAK -> SPOKEN_TURN_EOS -> SPOKEN_SLOT_EOS -> AI_SPOKEN_SLOT_END.
    std::vector<int32_t> legal_interrupt_spoken_close() const {
        return {tok_.speak, tok_.turn_eos, tok_.chunk_eos, tok_.ai_spoken_slot_end};
    }

    // Open non-spoken track (even on a listen unit!). Resumes open wrapper or owed EOS across budget cuts.
    void begin_non_spoken_track() {
        non_spoken_steps_ = 0;
        non_spoken_budget_ = unit_spoke_ ? cfg_.max_non_spoken_speak : cfg_.max_non_spoken_listen;
        if (open_tool_wrapper_) {
            non_spoken_state_ = open_tool_has_payload_ ? NonSpokenState::InToolCallBody : NonSpokenState::InToolCallEmpty;
        } else if (open_think_wrapper_) {
            non_spoken_state_ = NonSpokenState::InThink;
        } else if (non_spoken_eos_owed_) {
            non_spoken_state_ = NonSpokenState::EosOwed;
        } else {
            non_spoken_state_ = NonSpokenState::Entry;
        }
    }

    // Advance non-spoken FSM; returns a tool call record when </tool_call> closes legally.
    // Only validated calls (call.parse_ok == true) are staged for dispatch on commit_unit().
    std::optional<CommittedToolCall> step_non_spoken(int32_t token_id, Actor actor, const std::string& decoded_piece = "") {
        const bool is_ordinary = is_ordinary_token(token_id);
        if (token_id == tok_.non_spoken_budget_reached) {
            if (actor != Actor::Framework) {
                throw std::runtime_error("MiniCPM-o 5.5 FC FSM: NON_SPOKEN_BUDGET_REACHED must be supplied by Actor::Framework");
            }
            if (non_spoken_state_ == NonSpokenState::AfterEosOrBudget || non_spoken_state_ == NonSpokenState::Closed) {
                throw std::runtime_error("MiniCPM-o 5.5 FC FSM: budget marker illegal after non-spoken slot already ended");
            }
            if (non_spoken_steps_ <= 0) {
                throw std::runtime_error("MiniCPM-o 5.5 FC FSM: budget marker requires >= 1 model step");
            }
            // Match OpenBMB fc_protocol.py:1422-1427: if budget cuts right after a wrapper closed
            // (no open wrapper), the next unit owes NON_SPOKEN_EOS (or another permitted opener).
            non_spoken_eos_owed_ = (!open_tool_wrapper_ && !open_think_wrapper_);
            if (!open_tool_wrapper_) {
                open_tool_has_payload_ = false;
            }
            non_spoken_state_ = NonSpokenState::AfterEosOrBudget;
            return std::nullopt;
        }
        if (non_spoken_state_ == NonSpokenState::AfterEosOrBudget) {
            if (actor != Actor::Framework || token_id != tok_.ai_non_spoken_slot_end) {
                throw std::runtime_error("MiniCPM-o 5.5 FC FSM: expected framework </ai_non_spoken_slot>");
            }
            non_spoken_state_ = NonSpokenState::Closed;
            return std::nullopt;
        }
        if (non_spoken_state_ == NonSpokenState::Closed) {
            throw std::runtime_error("MiniCPM-o 5.5 FC FSM: non-spoken track closed");
        }
        if (actor != Actor::Model) {
            throw std::runtime_error("MiniCPM-o 5.5 FC FSM: non-spoken model symbol must be supplied by Actor::Model");
        }
        if (non_spoken_steps_ >= non_spoken_budget_) {
            throw std::runtime_error("MiniCPM-o 5.5 FC FSM: non-spoken step budget (" +
                                     std::to_string(non_spoken_budget_) +
                                     ") reached; framework must emit NON_SPOKEN_BUDGET_REACHED");
        }

        switch (non_spoken_state_) {
            case NonSpokenState::Entry:
                if (token_id == tok_.no_action) {
                    non_spoken_eos_owed_ = false;
                    non_spoken_state_ = NonSpokenState::AfterEosOrBudget;
                } else if (token_id == tok_.think_start) {
                    open_think_wrapper_ = true;
                    non_spoken_eos_owed_ = false;
                    non_spoken_state_ = NonSpokenState::InThink;
                } else if (token_id == tok_.tool_call_start) {
                    open_tool_wrapper_ = true;
                    open_tool_has_payload_ = false;
                    non_spoken_eos_owed_ = false;
                    pending_tool_payload_.clear();
                    non_spoken_state_ = NonSpokenState::InToolCallEmpty;
                } else {
                    throw std::runtime_error("MiniCPM-o 5.5 FC FSM: illegal token at non-spoken Entry");
                }
                ++non_spoken_steps_;
                return std::nullopt;
            case NonSpokenState::EosOwed:
                if (token_id == tok_.non_spoken_eos) {
                    non_spoken_eos_owed_ = false;
                    non_spoken_state_ = NonSpokenState::AfterEosOrBudget;
                } else if (cfg_.allow_multi_wrapper_per_slot && token_id == tok_.think_start) {
                    open_think_wrapper_ = true;
                    non_spoken_eos_owed_ = false;
                    non_spoken_state_ = NonSpokenState::InThink;
                } else if (cfg_.allow_multi_wrapper_per_slot && token_id == tok_.tool_call_start) {
                    open_tool_wrapper_ = true;
                    open_tool_has_payload_ = false;
                    non_spoken_eos_owed_ = false;
                    pending_tool_payload_.clear();
                    non_spoken_state_ = NonSpokenState::InToolCallEmpty;
                } else {
                    throw std::runtime_error("MiniCPM-o 5.5 FC FSM: previous unit owes NON_SPOKEN_EOS (NO_ACTION forbidden)");
                }
                ++non_spoken_steps_;
                return std::nullopt;
            case NonSpokenState::InThink:
                if (token_id == tok_.think_end) {
                    open_think_wrapper_ = false;
                    non_spoken_eos_owed_ = false;
                    non_spoken_state_ = NonSpokenState::AfterWrapper;
                } else if (!is_ordinary) {
                    throw std::runtime_error("MiniCPM-o 5.5 FC FSM: non-ordinary control token inside <think>");
                }
                ++non_spoken_steps_;
                return std::nullopt;
            case NonSpokenState::InToolCallEmpty:
                if (token_id == tok_.tool_call_end) {
                    throw std::runtime_error("MiniCPM-o 5.5 FC FSM: tool wrapper requires >= 1 ordinary payload token before closing");
                }
                if (!is_ordinary) {
                    throw std::runtime_error("MiniCPM-o 5.5 FC FSM: illegal control token inside empty <tool_call>");
                }
                open_tool_has_payload_ = true;
                pending_tool_payload_ += decoded_piece;
                non_spoken_state_ = NonSpokenState::InToolCallBody;
                ++non_spoken_steps_;
                return std::nullopt;
            case NonSpokenState::InToolCallBody:
                if (token_id == tok_.tool_call_end) {
                    open_tool_wrapper_ = false;
                    open_tool_has_payload_ = false;
                    non_spoken_eos_owed_ = false;
                    non_spoken_state_ = NonSpokenState::AfterWrapper;
                    ++non_spoken_steps_;
                    CommittedToolCall call;
                    call.session_id = session_id_;
                    call.epoch = epoch_;
                    call.unit_index = unit_index_;
                    call.call_id = next_call_id();
                    call.raw_xml = pending_tool_payload_;
                    call.parse_ok = parse_minicpm4_xml_call(
                        call.raw_xml, call.name, call.arguments_json, &call.parse_error,
                        tool_defs_.empty() ? nullptr : &tool_defs_);
                    pending_tool_payload_.clear();
                    if (call.parse_ok) {
                        uncommitted_calls_.push_back(call);
                    }
                    return call;
                }
                if (!is_ordinary) {
                    throw std::runtime_error("MiniCPM-o 5.5 FC FSM: illegal control token inside <tool_call>");
                }
                pending_tool_payload_ += decoded_piece;
                ++non_spoken_steps_;
                return std::nullopt;
            case NonSpokenState::AfterWrapper:
                if (token_id == tok_.non_spoken_eos) {
                    non_spoken_eos_owed_ = false;
                    non_spoken_state_ = NonSpokenState::AfterEosOrBudget;
                } else if (cfg_.allow_multi_wrapper_per_slot && token_id == tok_.think_start) {
                    open_think_wrapper_ = true;
                    non_spoken_state_ = NonSpokenState::InThink;
                } else if (cfg_.allow_multi_wrapper_per_slot && token_id == tok_.tool_call_start) {
                    open_tool_wrapper_ = true;
                    open_tool_has_payload_ = false;
                    pending_tool_payload_.clear();
                    non_spoken_state_ = NonSpokenState::InToolCallEmpty;
                } else {
                    throw std::runtime_error("MiniCPM-o 5.5 FC FSM: illegal token after non-spoken wrapper");
                }
                ++non_spoken_steps_;
                return std::nullopt;
            default:
                throw std::runtime_error("MiniCPM-o 5.5 FC FSM: invalid non-spoken state");
        }
    }

    // Commit unit: promote validated completed tool calls from the current live epoch to outstanding ledger.
    std::vector<CommittedToolCall> commit_unit(const EventLease& lease) {
        if (spoken_state_ != SpokenState::Closed || non_spoken_state_ != NonSpokenState::Closed) {
            throw std::runtime_error("MiniCPM-o 5.5 FC: cannot commit unit with open spoken or non-spoken track");
        }
        commit_event_lease(lease);
        std::vector<CommittedToolCall> ready;
        for (auto& c : uncommitted_calls_) {
            if (c.epoch == epoch_ && c.parse_ok) {
                outstanding_calls_.insert(c.call_id);
                ready.push_back(std::move(c));
            }
        }
        uncommitted_calls_.clear();
        ++unit_index_;
        return ready;
    }

    // Retire speech epoch on xe.interrupt without clearing already-dispatched outstanding call IDs.
    uint64_t interrupt_epoch() {
        uncommitted_calls_.clear();
        return ++epoch_;
    }

    // Epoch-checked interrupt matching No-FC fail-closed semantics: stale returns false, future throws.
    bool interrupt(uint64_t target_epoch) {
        if (target_epoch < epoch_) return false;
        if (target_epoch > epoch_) {
            throw std::invalid_argument("MiniCPMO55FcController::interrupt: future target_epoch " +
                                        std::to_string(target_epoch) + " > current epoch " +
                                        std::to_string(epoch_));
        }
        uncommitted_calls_.clear();
        ++epoch_;
        return true;
    }

    Snapshot snapshot() const {
        return {open_turn_, remaining_force_listen_, unit_index_, turn_id_,
                open_tool_wrapper_, open_tool_has_payload_, open_think_wrapper_,
                non_spoken_eos_owed_, pending_tool_payload_,
                geometry_locked_, locked_out_h_, locked_out_w_};
    }

    void restore(const Snapshot& s) {
        open_turn_ = s.open_turn;
        remaining_force_listen_ = s.remaining_force_listen;
        unit_index_ = s.unit_index;
        turn_id_ = s.turn_id;
        open_tool_wrapper_ = s.open_tool_wrapper;
        open_tool_has_payload_ = s.open_tool_has_payload;
        open_think_wrapper_ = s.open_think_wrapper;
        non_spoken_eos_owed_ = s.non_spoken_eos_owed;
        pending_tool_payload_ = s.pending_tool_payload;
        geometry_locked_ = s.geometry_locked;
        locked_out_h_ = s.locked_out_h;
        locked_out_w_ = s.locked_out_w;
        uncommitted_calls_.clear();
    }

    // Parse OpenBMB minicpm4_xml tool call (fc_protocol.py:939-1011):
    //   <function name="fn"><param name="k">val</param></function>
    // Supports double/single-quoted XML attributes, XML entities (&amp;, &lt;, &gt;, &quot;, &apos;,
    // &#DEC;, &#xHEX;), <![CDATA[...]]>, self-closing <param name="k"/>, and optional schema-guided
    // type casting + required/unknown parameter validation. Returns true on valid call; sets out_error on failure.
    static bool parse_minicpm4_xml_call(
        const std::string& xml,
        std::string& out_name,
        std::string& out_args_json,
        std::string* out_error = nullptr,
        const std::unordered_map<std::string, ToolDefinition>* defs = nullptr) {
        return parse_minicpm4_xml_call_impl(xml, out_name, out_args_json, out_error, defs);
    }

    // Validate the reference acceptance tool schema (`show_note`: plain text <= 2000 chars).
    static bool validate_show_note_args(const std::string& args_json, std::string& out_text) {
        return validate_minicpmo55_show_note_args(args_json, out_text);
    }

    bool is_ordinary_token(int32_t id) const {
        return id >= 0 && id < 248044;
    }

    const MiniCPMO55TokenTable& tokens() const { return tok_; }
    const Config& config() const { return cfg_; }
    uint64_t unit_index() const { return unit_index_; }
    uint64_t turn_id() const { return turn_id_; }
    size_t tool_bytes() const { return pending_tool_payload_.size(); }
    size_t staged_calls() const { return uncommitted_calls_.size(); }
    bool has_tools() const { return !tool_defs_.empty(); }
    bool has_partial_track() const { return open_tool_wrapper_ || open_think_wrapper_ || non_spoken_eos_owed_; }
    void discard_uncommitted() { uncommitted_calls_.clear(); }
    // A user reset discards the entire prefix and all in-flight tools.
    // Keep counters and call_seq_ monotone so stale callbacks stay invalid.
    void reset_context(bool rollover = false) {
        const auto unit = unit_index_, turn = turn_id_;
        Snapshot fresh;
        fresh.remaining_force_listen = rollover ? remaining_force_listen_ : cfg_.force_listen_count;
        fresh.unit_index = unit;
        fresh.turn_id = turn;
        restore(fresh);
        pending_events_.clear();
        outstanding_calls_.clear();
        pending_result_call_ids_.clear();
        spoken_state_ = SpokenState::Closed;
        non_spoken_state_ = NonSpokenState::Closed;
    }
    SpokenState spoken_state() const { return spoken_state_; }
    NonSpokenState non_spoken_state() const { return non_spoken_state_; }
    bool open_turn() const { return open_turn_; }
    bool open_tool_wrapper() const { return open_tool_wrapper_; }
    bool non_spoken_eos_owed() const { return non_spoken_eos_owed_; }
    uint64_t epoch() const { return epoch_; }
    int non_spoken_budget() const { return non_spoken_budget_; }
    const std::unordered_set<std::string>& outstanding_calls() const { return outstanding_calls_; }

private:
    std::string next_call_id() {
        ++call_seq_;
        char buf[32];
        std::snprintf(buf, sizeof(buf), "tc_%06llu", static_cast<unsigned long long>(call_seq_));
        return std::string(buf);
    }

    uint64_t session_id_ = 1;
    MiniCPMO55TokenTable tok_;
    Config cfg_;
    int remaining_force_listen_ = 0;
    bool open_turn_ = false;
    bool unit_spoke_ = false;
    uint64_t unit_index_ = 0;
    uint64_t turn_id_ = 0;
    uint64_t epoch_ = 1;
    uint64_t call_seq_ = 0;

    SpokenState spoken_state_ = SpokenState::Closed;
    int spoken_steps_ = 0;
    NonSpokenState non_spoken_state_ = NonSpokenState::Closed;
    int non_spoken_steps_ = 0;
    int non_spoken_budget_ = 45;

    bool open_tool_wrapper_ = false;
    bool open_tool_has_payload_ = false;
    bool open_think_wrapper_ = false;
    bool non_spoken_eos_owed_ = false;
    std::string pending_tool_payload_;

    bool geometry_locked_ = false;
    int locked_out_h_ = 0;
    int locked_out_w_ = 0;

    std::unordered_map<std::string, ToolDefinition> tool_defs_;
    std::deque<PendingToolEvent> pending_events_;
    std::vector<CommittedToolCall> uncommitted_calls_;
    std::unordered_set<std::string> outstanding_calls_;
    std::unordered_set<std::string> pending_result_call_ids_;
};

} // namespace xe2
