// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <memory>
#include <set>
#include <string>
#include <string_view>

struct JsonVal;
class Tokenizer;

namespace xe2 {

class JsonGrammar;
class StructuredVocabulary;
class Sampler;
struct SamplingParams;

struct StructuredConstraintSpec {
    enum class Mode { None, JsonObject, JsonSchema };
    Mode mode = Mode::None;
    std::shared_ptr<const JsonGrammar> grammar;
};

StructuredConstraintSpec parse_response_format(const JsonVal& body);
std::shared_ptr<const StructuredVocabulary> build_structured_vocabulary(const Tokenizer& tokenizer);

class StructuredOutput {
public:
    StructuredOutput(const StructuredConstraintSpec& spec, const Tokenizer& tokenizer,
                     std::shared_ptr<const StructuredVocabulary> vocabulary, bool starts_in_thinking,
                     std::string_view thinking_end = "</think>", int thinking_start = -1);
    ~StructuredOutput();

    // The grammar position. Valid only for the object that saved it.
    struct Checkpoint {
        bool thinking = false;
        int thinking_start = -1;
        int current = 0;
        std::string pending;
        std::string text;
    };
    Checkpoint save_state() const;
    void restore_state(const Checkpoint& checkpoint);

    void mask(float* logits, int size, const std::set<int>& eos);
    void accept(int token);
    bool prefix_is_valid(std::string_view text);
    bool complete() const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

int sample_structured_target(Sampler& sampler, float* row, int size, const SamplingParams& params,
                             StructuredOutput* structured, const std::set<int>& eos);

} // namespace xe2
