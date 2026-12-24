// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "env_flag.hpp"
#include "structured_output.hpp"
#include "tokenizer.hpp"

#include <cstdlib>
#include <map>
#include <memory>
#include <set>
#include <vector>

namespace xe2 {

inline bool mistral_tool_grammar_enabled() {
    constexpr auto name = "XE_NC_TOOL_GRAMMAR";
    const char* value = std::getenv(name);
    return !value || !*value || env_flag_on(name);
}

// Per-request Mistral v15 decoder. Ordinary text and reasoning stay unconstrained.
// The template owns the opener and [ARGS] IDs. A name is a path through ordinary
// tokens, including the case where one declared name is a prefix of another.
class MistralToolConstraint {
public:
    MistralToolConstraint(const Tokenizer& tok, std::shared_ptr<const StructuredVocabulary> vocab,
                          const JsonVal& chat_tools, const ChatTemplateOptions& opt);

    int opener() const { return open_id_; }
    bool active() const { return node_ >= 0 || arguments_ != nullptr; }
    void mask(float* logits, int size, const std::set<int>& eos);
    // Compact in place, preserving order. The caller must certify the omitted
    // tail against the remaining scores before sampling this row.
    int filter_candidates(float* scores, int* ids, int count, int vocab, const std::set<int>& eos);
    void accept(int token);

private:
    struct Name {
        std::map<int, int> next;
        StructuredConstraintSpec spec;
    };
    const Tokenizer& tok_;
    std::shared_ptr<const StructuredVocabulary> vocab_;
    const int open_id_, args_id_;
    std::vector<Name> names_{1};
    int node_ = -1;
    std::unique_ptr<StructuredOutput> arguments_;
    std::vector<std::pair<int, float>> allowed_;
};

} // namespace xe2
