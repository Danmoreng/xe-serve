// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "minicpmo55_duplex.hpp"
#include <cstdint>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

class Tokenizer;
namespace xe2 {
class MiniCPMO55Engine;

struct MiniCPMO55SessionOptions {
    bool generate_audio = true;
    bool greedy = false;
    uint32_t seed = 1;
    double speak_threshold = 0.3;
    int force_listen_count = 0;
    std::string system_prompt = "Streaming Omni Conversation.";
    // Independent FC protocol. The caller supplies OpenAI function schemas.
    bool fc_duplex = false, omni = true;
    int spoken_steps = 24, listening_budget = 45, speaking_budget = 25;
    uint64_t session_id = 1;
    std::string tools = "[]";
};

// A sealed input unit. Empty audio is distinct from a second of silence.
// RGB888 is unsliced. No client file names, raw token IDs or precomputed embeddings.
struct MiniCPMO55Input {
    std::string id, text;
    std::vector<float> audio;
    std::vector<uint8_t> rgb;
    int width = 0, height = 0;
};

struct MiniCPMO55Call {
    std::string id, name, arguments_json;
};

enum class MiniCPMO55Result { Complete, Delta, Done, Cancel };

struct MiniCPMO55Output {
    std::string input_id;
    // turn is the last allocated turn number, including while listening.
    // Zero until first speech. Check speak to identify an active speech unit.
    uint64_t epoch = 0, unit = 0, turn = 0;
    MiniCPMO55LsDecision decision;
    std::string text;
    std::vector<float> pcm;
    bool turn_end = false, turn_limit = false, context_reset = false;
    // On automatic context rollover, abandon this earlier open turn before
    // handling the current unit. Zero means no turn was interrupted. The
    // epoch stays live, and turn_end refers only to the current decision.
    uint64_t aborted_turn = 0;
    int image_rows = 0, audio_rows = 0, kv = 0;
    // Commit-only FC events. No raw XML or private track content.
    std::vector<MiniCPMO55Call> calls;
    std::vector<std::string> results;
    std::string non_spoken_reason;
    bool pad = false, muted_close = false, rejected_call = false;
};

// One exclusive owner of a resident MiniCPMO55Engine. Serialize calls on the
// inference thread. Close at unit boundaries. After an execution failure only
// close is legal. Invalid inputs rejected before prefill do not mutate caches.
class MiniCPMO55Session {
  public:
    using Ack = MiniCPMO55NoFcController::InterruptAck;
    // IDs remain unique across context rolls and explicit resets.
    static constexpr std::size_t max_inputs = 16384;
    MiniCPMO55Session(MiniCPMO55Engine& engine, const Tokenizer& tok,
                      const MiniCPMO55SessionOptions& options);
    ~MiniCPMO55Session();
    MiniCPMO55Session(const MiniCPMO55Session&) = delete;
    MiniCPMO55Session& operator=(const MiniCPMO55Session&) = delete;

    MiniCPMO55Output append(const MiniCPMO55Input& input);
    Ack interrupt(uint64_t epoch, bool reset_context = false);
    bool submit(uint64_t session_id, const std::string& call_id, MiniCPMO55Result kind,
                const std::string& content);
    void close();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace xe2
