// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "hesitation_dampener.hpp"
#include "prompt_progress.hpp"
#include "qwen4_image_cache.hpp"
#include "qwen4_prefix_cache.hpp"
#include "queue_wait_stats.hpp"
#include "response_history.hpp"
#include "sampler.hpp"
#include "structured_output.hpp"
#include "tokenizer.hpp"
#include "version.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 { class MistralToolConstraint; struct HttpRequest; }

struct RequestImage {
    std::vector<uint8_t> bytes;
    int grid_h = 0;
    int grid_w = 0;
    int num_tokens = 0;
    uint64_t content_hash = 0;
    // Optional pre-ingested visual embeddings (via POST /v1/frame_ingest or --frame-socket + xe-frame://<id>).
    std::vector<int32_t> sparse_tile_ids{};
    xe2::Qwen4ImageCache::Embeddings precomputed_embeds{};
    xe2::Sha256Digest precomputed_digest{};
    double precomputed_total_ms = 0.0;
    double precomputed_decode_ms = 0.0;
    double precomputed_resize_ms = 0.0;
    double precomputed_patchify_ms = 0.0;
    double precomputed_diff_ms = 0.0;
    double precomputed_vit_ms = 0.0;
    int precomputed_dirty_tokens = 0;
};

namespace xe2::muse_batch { struct Vision; }

struct GenerateRequest {
    std::vector<int32_t> prompt_ids;
    std::vector<RequestImage> images;
    std::shared_ptr<xe2::muse_batch::Vision> muse_vision;
    int max_tokens = 512;
    bool max_tokens_defaulted = false; // the client sent no max_tokens / max_completion_tokens (observability only)
    xe2::SamplingParams sampling;
    std::shared_ptr<xe2::StructuredOutput> structured;
    std::shared_ptr<xe2::MistralToolConstraint> mistral_tools;
    std::vector<std::string> stop_strings;
    bool stop_on_eos = true;
    // Optional xe-serve scheduling hint parsed from x_priority. 1.0 is the
    // ordinary default; experimental DP swarm allocation uses it only when
    // explicitly enabled, so the uniform scheduler remains unchanged.
    double priority_weight = 1.0;
    // Polled by backends on their owning thread between prefill chunks / queue waits: true means the
    // client is gone or the server is stopping, so the slot can be released before the first token.
    std::function<bool()> abort_probe;
    // Chat requests only: token length of the leading system / developer block (system prompt + tool
    // definitions). The engine ends a prefill chunk there so requests sharing the block restore the
    // Tier-2 prefix-cache state at that boundary; 0 = none (raw completions, CLI prompts).
    int system_prefix_tokens = 0;
    std::function<void()> on_start;
    // Reports each token counted in completion_tokens, before EOS or socket handling.
    std::function<void()> on_generated_token;
    // Opt-in hard token budget for reasoning blocks (RFC #24), in its starting state; Disabled = uncapped.
    // Built by request_thinking_budget. Each session works on its own copy.
    xe2::ThinkingBudget thinking_budget;
    xe2::HesitationConfig hesitation;
    int thinking_close_id = -1;
    // Tool requests on <think> families: the <tool_call> token, which also ends a reasoning block; -1 = none.
    int thinking_tool_call_id = -1;
    // Anthropic Messages only: the request carries explicit cache_control breakpoints. The backend
    // publishes the resolved prefix-hit length here as soon as admission/lookup knows it (-1 = unknown).
    bool cache_control_present = false;
    std::shared_ptr<std::atomic<int>> cache_read_tokens;
    // Optional llama-server-style prefill progress callback (set only when stream && return_progress).
    xe2::PromptProgressCallback on_prompt_progress;
};

// Backends call this when prefix-cache lookup resolves. It is deliberately atomic: continuous
// batching resolves on the GPU scheduler thread while the HTTP worker is already waiting for tokens.
inline void report_cache_read_tokens(const GenerateRequest& req, int tokens) {
    if (req.cache_read_tokens) req.cache_read_tokens->store(std::max(0, tokens), std::memory_order_release);
}

inline bool report_prompt_progress(const GenerateRequest& req, int total, int cache, int processed, int64_t time_ms) {
    if (!req.on_prompt_progress) return true;
    return req.on_prompt_progress(xe2::clamp_prompt_progress(xe2::PromptProgress{total, cache, processed, time_ms}));
}

enum class PrefixCacheResult { Disabled, Live, Snapshot, Miss };

struct GenerateStats {
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int prefill_tokens = 0; // Newly computed tokens. May be partial when prefill is cancelled.
    int completion_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double vision_ms = 0.0;
    double vision_decode_ms = 0.0;
    double vision_resize_ms = 0.0;
    double vision_patchify_ms = 0.0;
    double vision_diff_ms = 0.0;
    double vision_vit_ms = 0.0;
    int vision_tokens = 0;
    int vision_dirty_tokens = 0;
    std::string finish_reason = "stop"; // "stop", "length", "repetition" (n-gram loop guard), "timeout" (generation budget)
    int spec_drafted = 0;
    int spec_accepted = 0;
    int spec_batched_steps = 0; // verify passes with drafts from two independent requests
    int spec_rounds = 0; // speculative decoding rounds: verify passes that drafted (k > 0)
    PrefixCacheResult prefix_result = PrefixCacheResult::Disabled;
    int cache_miss_pos = -1;            // Cache-Miss Inspector: first diverging token index (-1 when hit/disabled)
    std::string cache_miss_reason;      // Cache-Miss Inspector: empty/token_mismatch/mode_mismatch_*/split_mismatch/image_mismatch/budget_zero/evicted_by_budget/capture_refused
    double tier2_restore_ms = 0.0;      // Tier-2 host-snapshot restore time (0 = no Tier-2 restore ran)
    double tier2_capture_ms = 0.0;      // Tier-2 host-snapshot capture time (0 = no Tier-2 capture ran)
    // Set by the backend when the decode path that actually ran is outside the greedy parity
    // guarantee (ndiff = 0 vs serial greedy), e.g. "g4df_batch_verify". Empty = covered.
    // The server reports it as X-Xe-Exact: false + X-Xe-Exact-Reason.
    std::string inexact_reason;
    // Opt-in hesitation dampener / SpiralMonitor telemetry (emitted in timings only when enabled).
    bool hesitation_enabled = false;
    int hesitation_count = 0;
    uint64_t hesitation_bias_steps = 0;
    bool hesitation_close_tripped = false;
    bool hesitation_spiral_tripped = false;

    // Tokens produced inside decode_ms. The first completion token comes from prefill.
    int decode_tokens() const { return completion_tokens > 1 ? completion_tokens - 1 : 0; }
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
    // Dynamic VRAM observability. vram_bytes is the accurate live total (including demand-paged KV);
    // kv_pool_vram_bytes reports the physical pages currently held by unified KV pools. Both optional.
    std::function<uint64_t()> vram_bytes;
    std::function<uint64_t()> kv_pool_vram_bytes;
    // Optional realtime implementation. It runs under a residency pin and
    // exclusive GPU lease. A busy upgrade only sends a protocol-level refusal.
    std::function<void(int, const xe2::HttpRequest&, bool)> realtime;
    std::string realtime_capabilities;
    int max_seq = 4096;
    int n_ctx_train = 0;
    int default_max_tokens = 0; // --default-max-tokens N (0 = fill remaining context up to max_seq / KV pool)
    int max_concurrent = 1;
    size_t max_body_bytes = 64ULL * 1024ULL * 1024ULL; // --max-body-mb (default 64 MiB for Vision & 256K+ prompts)
    std::chrono::milliseconds sse_keep_alive_interval{std::chrono::seconds(15)};
    // Request-read budgets. A worker serves one connection at a time and there are only max(8, 4 x --max-concurrent)
    // of them, so a socket that connects and says nothing must not keep one for minutes.
    // header_timeout_seconds: from the moment a worker starts reading a request until its headers are complete.
    // keep_alive_idle_seconds: how long a finished connection may wait for its next request.
    // request_timeout_seconds: headers plus body, for a slow upload. Streams are not bound by any of them.
    double header_timeout_seconds = 60.0;
    double keep_alive_idle_seconds = 60.0;
    double request_timeout_seconds = 300.0;
    xe2::SamplingParams default_sampling;
    // Model-card top_k from generation_config.json (preserved even when the server starts with --greedy
    // so OpenAI HTTP requests that raise temperature > 0 without setting top_k inherit the model card's
    // top_k for fast exact GPU top-64 DFlash-2, while explicit top_k=0 requests are never distorted).
    int model_card_top_k = 0;
    bool default_thinking = true;
    ThinkEffort default_reasoning_effort = ThinkEffort::High;
    bool default_effort_explicit = false;
    bool default_effort_medium = false;
    int default_thinking_token_budget = -1;
    std::string default_thinking_budget_message;
    bool default_thinking_budget_message_explicit = false;
    xe2::HesitationConfig default_hesitation;
    // Set by a serve path whose sessions apply GenerateRequest::thinking_budget. Off, a positive budget is
    // refused with HTTP 400 (xe2::thinking_budget_supported) instead of being ignored.
    bool thinking_budget_enforced = false;
    bool hesitation_enforced = false;
    // Empty = no authentication. Otherwise every route except GET /health, GET /v1/health and CORS
    // preflight requires "Authorization: Bearer <api_key>" or "x-api-key: <api_key>" (--api-key / XE_API_KEY / XE_SERVE_API_KEY).
    std::string api_key;
    // Empty disables live-repository grounding. When set, response_format schemas may use
    // x-xe-live-path / x-xe-live-substring; without it those schemas fail closed at request time.
    std::string repo_grounding_root;
    // Exit the serve loop after this many seconds with no requests in flight (0 = never).
    double idle_exit_seconds = 0.0;
    // True when the backend restores prompt prefixes (reported via GenerateStats::cached_tokens).
    bool prefix_cache = false;
    std::function<uint64_t()> prefix_cache_bytes;
    // Capture-refusal telemetry. Null when the backend has no Tier-2 cache to report on.
    std::function<xe2::Q4CaptureRefusalStats()> prefix_cache_refusals;
    // Idle Tier-3 write-behind: pause background NVMe checkpointing while a request is in flight.
    std::function<void()> prefix_idle_request_begin;
    std::function<void()> prefix_idle_request_end;
    struct PrefixIdlePersistStats {
        uint64_t idle_persisted = 0;
        uint64_t idle_skipped_dedup = 0;
        uint64_t idle_write_bytes = 0;
    };
    std::function<PrefixIdlePersistStats()> prefix_cache_idle_persist;
    // Unified KV pool scheduler counter. Null when the backend has no unified paged KV pool.
    std::function<uint64_t()> kv_pool_exhausted;
    struct MoeMetricsSnapshot {
        uint64_t decode_hits = 0, decode_misses = 0, prefill_hits = 0, prefill_misses = 0;
        uint64_t active_slots = 0, total_slots = 0;
    };
    std::function<MoeMetricsSnapshot()> moe_metrics;
    std::shared_ptr<const xe2::QueueWaitStats> queue_wait; // scheduler queue gauges/histogram for /metrics; null = not exported
    // Largest prompt+generation (tokens) the backend's unified KV pool can hold for one request; 0 or a null
    // function = no limit beyond max_seq. A prompt that cannot fit is the client's input, so it is refused
    // with HTTP 400 before any response header is sent, and max_tokens is clamped to what remains.
    std::function<int()> kv_pool_capacity_tokens;
    // Live free KV-pool capacity (tokens available right now for a new sequence across unmapped pages);
    // null or negative = not reported. Used by /health for live context headroom visibility.
    std::function<int()> kv_pool_free_tokens;
    // Chunk-level reason for that refusal: what `tokens` positions need against the pool (optional).
    std::function<std::string(int tokens)> kv_pool_explain;
    // Fraction of effective_max_seq at which the server advises clients to compact/summarize context
    // via X-Xe-Compact-Recommended and preflight endpoints (0.0 = disabled, default 0.85, range [0, 1]).
    double compact_threshold = 0.85;
    bool vision = false;
    bool constrain_mistral_tools = false;
    int vision_vram_mib = 0;
    int loop_depth = 1;
    std::string loop_sha256;
    bool loop_zero_gates = false;
    std::string drafter = "none";
    // Behavioral cross-turn & intra-turn tool-loop guard (#167): 0 = disabled, 3..16 = consecutive identical
    // canonical tool-call multisets before HTTP 400 history refusal or intra-turn finish_reason="tool_loop".
    int tool_loop_guard = 0;
    // CPU-only image header + smart_resize probe (validates image and computes exact merged token count
    // before touching the GPU, so /v1/messages/count_tokens and 400 validation need no GPU lock).
    using VisionProbeFn = std::function<bool(const uint8_t* bytes, size_t len,
                                             int& out_grid_h, int& out_grid_w, int& out_num_tokens,
                                             std::string& err)>;
    VisionProbeFn vision_probe;
    // Optional async frame pre-ingestion callbacks (POST /v1/frame_ingest + xe-frame://<id> resolution).
    using FrameResolveFn = std::function<bool(std::string_view frame_id, RequestImage& out_img, std::string& err)>;
    using FrameIngestHttpFn = std::function<bool(
        bool is_raw, const std::string& session_id, int width, int height, int stride_bytes,
        int pixel_fmt, bool sparse_delta, bool force_full, bool async,
        std::vector<uint8_t>&& payload, std::string& out_json, std::string& err)>;
    FrameResolveFn frame_resolve;
    FrameIngestHttpFn frame_ingest_http;
    std::function<bool(GenerateRequest&)> prepare_muse_vision;
    xe2::responses::HistoryLimits response_history;
    size_t vision_image_cache_bytes = xe2::Qwen4ImageCache::default_capacity_bytes;
    std::function<xe2::Qwen4ImageCache::Stats()> vision_image_cache_stats;
    std::string version = XE_SERVE_VERSION;
};

// Resolved CLI / process-level defaults shared across every engine serve path (#547).
struct HttpServerCliDefaults {
    std::string host = "127.0.0.1";
    int port = 8000;
    std::string cors_origin;
    std::string model_id;
    std::string model_family;
    std::string repo_grounding_root;
    int default_max_tokens = 0;
    double compact_threshold = 0.85;
    int max_body_mb = 64;
    std::chrono::milliseconds sse_keep_alive_interval{std::chrono::seconds(15)};
    double header_timeout_seconds = 60.0;
    double keep_alive_idle_seconds = 60.0;
    double request_timeout_seconds = 300.0;
    xe2::SamplingParams default_sampling;
    int model_card_top_k = 0;
    bool enable_thinking = true;
    ThinkEffort default_reasoning_effort = ThinkEffort::High;
    bool cli_effort_explicit = false;
    bool cli_effort_medium = false;
    int thinking_token_budget = -1;
    std::string thinking_budget_message;
    bool thinking_budget_message_explicit = false;
    xe2::HesitationConfig default_hesitation;
    std::string api_key;
    double idle_exit_seconds = 0.0;
};

// Build the common baseline HttpServerConfig once so every engine serve branch inherits
// identical body limits, timeouts, sampling, thinking/effort metadata, and budget messages.
inline HttpServerConfig build_http_server_config(const HttpServerCliDefaults& d,
                                                 const std::string& device_name,
                                                 uint64_t alloc_bytes,
                                                 int engine_max_seq) {
    HttpServerConfig hc;
    hc.host = d.host;
    hc.port = d.port;
    hc.cors_origin = d.cors_origin;
    hc.model_id = d.model_id;
    hc.model_family = d.model_family;
    hc.repo_grounding_root = d.repo_grounding_root;
    hc.device_name = device_name;
    hc.vram_gib = (double)alloc_bytes / (1024.0 * 1024.0 * 1024.0);
    hc.max_seq = engine_max_seq;
    hc.default_max_tokens = d.default_max_tokens;
    hc.compact_threshold = d.compact_threshold;
    if (d.max_body_mb > 0) hc.max_body_bytes = (size_t)d.max_body_mb * 1024ULL * 1024ULL;
    hc.sse_keep_alive_interval = d.sse_keep_alive_interval;
    hc.header_timeout_seconds = d.header_timeout_seconds;
    hc.keep_alive_idle_seconds = d.keep_alive_idle_seconds;
    hc.request_timeout_seconds = d.request_timeout_seconds;
    hc.default_sampling = d.default_sampling;
    hc.model_card_top_k = d.model_card_top_k;
    hc.default_thinking = (d.model_family != "gemma4") ? d.enable_thinking : false;
    hc.default_reasoning_effort = hc.default_thinking ? d.default_reasoning_effort : ThinkEffort::Off;
    hc.default_effort_explicit = hc.default_thinking && d.cli_effort_explicit;
    hc.default_effort_medium = hc.default_thinking && d.cli_effort_medium;
    hc.default_thinking_token_budget = d.thinking_token_budget;
    hc.default_thinking_budget_message = d.thinking_budget_message;
    hc.default_thinking_budget_message_explicit = d.thinking_budget_message_explicit;
    hc.default_hesitation = d.default_hesitation;
    hc.api_key = d.api_key;
    hc.idle_exit_seconds = d.idle_exit_seconds;
    hc.version = XE_SERVE_VERSION;
    return hc;
}

// A request's reasoning budget in its starting state: `budget` (-1 = none) on the family's reasoning block, starting
// where the final prompt ids leave the reasoning (Tokenizer::prompt_reasoning). The one constructor for the HTTP
// request path, the REPL and CLI prompts. false sets err (HTTP 400 before headers, or a CLI / startup error): a budget
// is applied exactly or refused, never accepted and ignored.
inline bool request_thinking_budget(const Tokenizer& tok, const std::string& family, PromptReasoning prompt, int budget,
                                    bool path_enforces, xe2::ThinkingBudget& out, std::string& err, int tool_call_id = -1,
                                    const std::string& close_message = "") {
    if (prompt == PromptReasoning::Unknown && budget >= 0) {
        err = "thinking budget " + std::to_string(budget) + " cannot be enforced: the prompt ends inside the '" + family +
              "' reasoning open tag; end the prompt before or after the whole tag, or omit the budget";
        return false;
    }
    std::vector<int> prefix_toks;
    const std::string norm_msg = xe2::normalize_thinking_budget_message(close_message);
    if (budget > 0 && !norm_msg.empty()) {
        prefix_toks = tok.encode(norm_msg, /*add_special=*/false);
    }
    out = xe2::ThinkingBudget(budget, prompt == PromptReasoning::Open, tok.reasoning_block(family), tool_call_id,
                              std::move(prefix_toks));
    return xe2::thinking_budget_supported(out, path_enforces, family, err);
}

// Where a one-message chat prompt rendered with `opt` leaves the reasoning: the server defaults, for the startup budget
// check and /v1/capabilities.
inline PromptReasoning default_prompt_reasoning(const Tokenizer& tok, const std::string& family,
                                                const ChatTemplateOptions& opt) {
    return tok.prompt_reasoning(family, tok.encode_chat(family, {ChatMessage{"user", "hi", ""}}, opt));
}

// --thinking-token-budget is the default of every request, so a value the serve path cannot apply fails at startup
// instead of turning every request into an HTTP 400. Throws std::invalid_argument.
inline void check_default_thinking_budget(const HttpServerConfig& cfg, const Tokenizer& tok) {
    ChatTemplateOptions opt;
    opt.enable_thinking = cfg.default_thinking;
    opt.effort = cfg.default_reasoning_effort;
    opt.effort_explicit = cfg.default_effort_explicit;
    opt.is_medium_effort = cfg.default_effort_medium;
    xe2::ThinkingBudget probe;
    std::string err;
    if (!request_thinking_budget(tok, cfg.model_family, default_prompt_reasoning(tok, cfg.model_family, opt),
                                 cfg.default_thinking_token_budget, cfg.thinking_budget_enforced, probe, err))
        throw std::invalid_argument("--thinking-token-budget: " + err);
}

inline void check_default_hesitation(const HttpServerConfig& cfg, const Tokenizer& tok) {
    if (!cfg.default_hesitation.enabled()) return;
    std::string err;
    if (!cfg.default_hesitation.validate(err))
        throw std::invalid_argument("--hesitation-*: " + err);
    if (!cfg.hesitation_enforced)
        throw std::invalid_argument(
            "--hesitation-* / --spiral-monitor is only supported on the Qwen4 non-DFlash batched serve path (--max-concurrent > 1)");
    if (cfg.default_hesitation.dampen_at > 0 ||
        (cfg.default_hesitation.close_at > 0 && !cfg.default_hesitation.word_match)) {
        const auto words = cfg.default_hesitation.words.empty()
                               ? xe2::hesitation_preset_words(cfg.default_hesitation.phrases)
                               : cfg.default_hesitation.words;
        const auto ids = cfg.default_hesitation.bias_ids.empty()
                             ? xe2::resolve_hesitation_bias_ids(tok, words)
                             : cfg.default_hesitation.bias_ids;
        if (ids.empty()) {
            throw std::invalid_argument(
                "--hesitation-* resolved zero single-token IDs for this tokenizer; adjust --hesitation-phrases or drop --no-hesitation-word-match");
        }
    }
}

class ModelResidency;
int run_openai_http_server(
    const HttpServerConfig& cfg,
    const Tokenizer& tok,
    GenerateFn generate_fn, ModelResidency* residency = nullptr);
