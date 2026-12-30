// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

struct JsonVal;
class Tokenizer;

namespace xe2 {

class JsonGrammar;
class StructuredVocabulary;
class Sampler;
struct SamplingParams;

// Opaque process-wide runtime for descriptor-confined live-repository constraints.
// Implementations are private to structured_output.cpp; servers construct one runtime
// per tokenizer/repository root and pass it to every constrained StructuredOutput.
class LiveRepoConstraintRuntime {
public:
    virtual ~LiveRepoConstraintRuntime() = default;
};

// Creates a fail-closed live-repository runtime rooted at an existing directory.
// The root is pinned as an already-open directory file descriptor; all constrained
// file opens use beneath/no-symlink descriptor resolution.
std::shared_ptr<LiveRepoConstraintRuntime> create_live_repo_runtime(const Tokenizer& tokenizer,
                                                                    const std::string& root);

struct StructuredConstraintSpec {
    enum class Mode { None, JsonObject, JsonSchema, Ril };
    Mode mode = Mode::None;
    std::shared_ptr<const JsonGrammar> grammar;
};

struct StructuredGrammarStats {
    size_t dfa_states = 0;
    size_t cached_masks = 0;
    uint64_t mask_hits = 0;
    uint64_t mask_misses = 0;
};

struct GrammarGpuMaskView {
    enum class Kind { Passthrough, ForcedSingle, Bitmask };
    Kind kind = Kind::Passthrough;
    int forced_token_id = -1;
    int suppressed_token_id = -1;
    const uint32_t* bitmask_words = nullptr;
    int num_words = 0;
    int vocab_size = 0;
};

StructuredConstraintSpec parse_response_format(const JsonVal& body);
// Fail-closed structural safety check for user-supplied JSON Schemas (cycles, unresolved refs, malformed maxLength, nesting depth > 64).
// Throws std::invalid_argument; unlike the grammar compiler it tolerates unsupported keywords.
void validate_json_schema_safety(const JsonVal& schema);
StructuredGrammarStats grammar_cache_stats(const StructuredConstraintSpec& spec);
std::shared_ptr<const StructuredVocabulary> build_structured_vocabulary(const Tokenizer& tokenizer);

class StructuredOutput {
public:
    StructuredOutput(const StructuredConstraintSpec& spec, const Tokenizer& tokenizer,
                     std::shared_ptr<const StructuredVocabulary> vocabulary, bool starts_in_thinking,
                     std::string_view thinking_end = "</think>", int thinking_start = -1,
                     std::shared_ptr<LiveRepoConstraintRuntime> live_repo = nullptr);
    ~StructuredOutput();

    // The grammar position. Valid only for the object that saved it.
    struct Checkpoint {
        bool thinking = false;
        int thinking_start = -1;
        int current = 0;
        std::string pending;
        std::string text;
        // Type-erased deep copy of the live-repository controller. It is created and
        // interpreted only inside structured_output.cpp, keeping the public ABI opaque.
        std::shared_ptr<void> live_state;
    };
    Checkpoint save_state() const;
    void restore_state(const Checkpoint& checkpoint);

    void mask(float* logits, int size, const std::set<int>& eos);
    // Borrowed until the next prepare. While thinking, validate this fast top-k view
    // with thinking_topk_unblocked before drawing. Use the EOS overload for an exact mask.
    GrammarGpuMaskView prepare_gpu_bitmask(int suppressed_token_id = -1);
    GrammarGpuMaskView prepare_gpu_bitmask(const std::set<int>& eos, int suppressed_token_id = -1,
                                           int vocab_size = 0);
    void accept(int token);
    bool prefix_is_valid(std::string_view text);
    bool complete() const;
    bool is_thinking() const;
    // Returns true when thinking is active AND none of the top-k candidate tokens are blocked by
    // EOS or an invalid post-delimiter JSON suffix. When true, sampling directly from GPU top-k
    // is mathematically identical to masking the full vocabulary first.
    bool thinking_topk_unblocked(const float* vals, const int* ids, int k, const std::set<int>& eos);

    // Agentic Turbo jump-forward. A row is forced when mask() would leave exactly one finite logit and that
    // token is not in `eos` (|A| == 1, EOS not in A): masked greedy and masked sampling both emit it with
    // probability 1. Returns up to max_run such tokens in order, derived from the committed state only; the
    // live state is unchanged on return. Empty while a reasoning block is open or a reasoning-start token is
    // still allowed, so jump-forward starts only after the close tag.
    std::vector<int> probe_forced_run(int max_run, const std::set<int>& eos);
    // Accepts a run from probe_forced_run. Each token is derived again from the committed state; a token that
    // is not the forced one throws std::logic_error and leaves the state as it was before the call.
    void commit_forced_run(std::span<const int> tokens, const std::set<int>& eos);
    // Jump-forward skips the target logits of forced rows: off when the response reports logprobs, and while
    // reasoning is open or can still open.
    bool can_jump_forward(bool reports_logprobs) const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

int sample_structured_target(Sampler& sampler, float* row, int size, const SamplingParams& params,
                             StructuredOutput* structured, const std::set<int>& eos);

} // namespace xe2
