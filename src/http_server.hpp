#pragma once
#include "sampler.hpp"
#include "tokenizer.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

struct GenerateRequest {
    std::vector<int32_t> prompt_ids;
    int max_tokens = 512;
    xe2::SamplingParams sampling;
    std::vector<std::string> stop_strings;
    bool stop_on_eos = true;
    // Polled by backends on their owning thread between prefill chunks / queue waits: true means the
    // client is gone or the server is stopping, so the slot can be released before the first token.
    std::function<bool()> abort_probe;
    std::function<void()> on_start;
};

enum class PrefixCacheResult { Disabled, Live, Snapshot, Miss };

struct GenerateStats {
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int prefill_tokens = 0; // Newly computed tokens. May be partial when prefill is cancelled.
    int completion_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    std::string finish_reason = "stop"; // "stop" or "length"
    int spec_drafted = 0;
    int spec_accepted = 0;
    PrefixCacheResult prefix_result = PrefixCacheResult::Disabled;
};

// Callback invoked for each generated token id. Return false to abort early (e.g. client disconnect or stop string).
using TokenCallback = std::function<bool(int32_t token_id, const xe2::TokenLogprobInfo*)>;

// Backend inference callback provided by main.cpp for the loaded model
using GenerateFn = std::function<GenerateStats(const GenerateRequest& req, TokenCallback on_token)>;

struct HttpServerConfig {
    std::string host = "127.0.0.1";
    int port = 8000;
    std::string cors_origin; // Empty by default (no wildcard CORS on localhost); opt-in via --cors-origin
    std::string model_id;
    std::string model_family;
    std::string device_name;
    double vram_gib = 0.0;
    int max_seq = 4096;
    int max_concurrent = 1;
    xe2::SamplingParams default_sampling;
    bool default_thinking = true;
    std::function<uint64_t()> prefix_cache_bytes;
};

int run_openai_http_server(
    const HttpServerConfig& cfg,
    const Tokenizer& tok,
    GenerateFn generate_fn);
