// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "http_server.hpp"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <string_view>

namespace xe2 {

enum class ReplCommand { Text, Ignore, Clear, ThinkOn, ThinkOff, Stats, Exit, Unknown };

inline ReplCommand parse_repl_command(std::string_view line) {
    const auto first = line.find_first_not_of(" \t\r");
    if (first == std::string_view::npos) return ReplCommand::Ignore;
    line = line.substr(first, line.find_last_not_of(" \t\r") - first + 1);
    if (line.front() != '/') return ReplCommand::Text;
    if (line == "/exit") return ReplCommand::Exit;
    if (line == "/clear") return ReplCommand::Clear;
    if (line == "/stats") return ReplCommand::Stats;
    if (line == "/think on") return ReplCommand::ThinkOn;
    if (line == "/think off") return ReplCommand::ThinkOff;
    return ReplCommand::Unknown;
}

inline int run_cli_repl(const HttpServerConfig& cfg, const Tokenizer& tok, const GenerateFn& generate,
                        const std::string& system, int max_tokens, std::istream& in, std::ostream& out) {
    check_default_thinking_budget(cfg, tok);
    std::vector<ChatMessage> history;
    const auto reset = [&] {
        history.clear();
        if (!system.empty()) history.push_back({"system", system});
    };
    reset();
    bool thinking = cfg.default_thinking;
    GenerateStats last;
    bool has_stats = false;
    for (std::string line; out << "> " << std::flush, std::getline(in, line);) {
        switch (parse_repl_command(line)) {
            case ReplCommand::Ignore: continue;
            case ReplCommand::Exit: return 0;
            case ReplCommand::Clear:
                reset();
                has_stats = false;
                continue;
            case ReplCommand::ThinkOn:
                thinking = true;
                continue;
            case ReplCommand::ThinkOff:
                thinking = false;
                continue;
            case ReplCommand::Stats:
                if (has_stats) {
                    out << "prompt=" << last.prompt_tokens << " cached=" << last.cached_tokens
                        << " generated=" << last.completion_tokens << " prefill=" << std::fixed
                        << std::setprecision(1) << last.prefill_ms << "ms decode=" << last.decode_ms << "ms\n";
                } else out << "No completed turn.\n";
                continue;
            case ReplCommand::Unknown:
                out << "Available commands are /clear, /think on, /think off, /stats and /exit.\n";
                continue;
            case ReplCommand::Text: break;
        }

        history.push_back({"user", std::move(line)});
        ChatTemplateOptions opt;
        opt.enable_thinking = thinking;
        GenerateRequest request;
        request.prompt_ids = tok.encode_chat(cfg.model_family, history, opt);
        if (request.prompt_ids.empty() || request.prompt_ids.size() >= (size_t)cfg.max_seq) {
            out << "The prompt is empty or exceeds the context limit. Use /clear to begin a new conversation.\n";
            history.pop_back();
            continue;
        }
        request.max_tokens = std::min(max_tokens, cfg.max_seq - (int)request.prompt_ids.size());
        request.sampling = cfg.default_sampling;
        const PromptReasoning prompt_reasoning = tok.prompt_reasoning(cfg.model_family, request.prompt_ids);
        std::string budget_err;
        if (!request_thinking_budget(tok, cfg.model_family, prompt_reasoning, cfg.default_thinking_token_budget,
                                     cfg.thinking_budget_enforced, request.thinking_budget, budget_err)) {
            out << "--thinking-token-budget: " << budget_err << '\n';
            history.pop_back();
            continue;
        }
        Tokenizer::StreamDecoder stream(tok, false);
        Tokenizer::ReasoningSplitter splitter(cfg.model_family, prompt_reasoning);
        ChatMessage assistant{"assistant", ""};
        const auto append = [&](const ReasoningDelta& part) {
            assistant.reasoning += part.reasoning;
            assistant.content += part.content;
            out << part.reasoning << part.content << std::flush;
        };
        try {
            last = generate(request, [&](int32_t id, const TokenLogprobInfo*) {
                const auto raw = tok.decode_token_raw(id, false);
                const bool tag = raw == "<think>" || raw == "</think>" || raw == "<|channel>" ||
                                 raw == "<channel|>" || raw == "<|content_thinking|>" || raw == "<|content_text|>";
                if (tag) {
                    append(splitter.push(-1, stream.finish()));
                    append(splitter.push(id, raw));
                } else if (!tok.is_special_token(id)) append(splitter.push(id, stream.push(id)));
                return out.good();
            });
            append(splitter.push(-1, stream.finish()));
            append(splitter.finish());
            out << '\n';
            history.push_back(std::move(assistant));
            has_stats = true;
        } catch (const std::exception& e) {
            out << "\nGeneration failed: " << e.what() << '\n';
            history.pop_back();
        }
    }
    return in.bad() ? 1 : 0;
}

} // namespace xe2
