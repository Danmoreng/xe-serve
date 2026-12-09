// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free checks for the EOS id lookup (src/eos_ids.hpp, header-only, no Level Zero).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_eos_ids_cpu.cpp -o /tmp/test_eos_ids_cpu && /tmp/test_eos_ids_cpu
//
// Each case writes the JSON files of a checkpoint directory into a fresh temp folder and checks which
// ids come back. The Qwen3.5 case mirrors Qwen/Qwen3.5-9B: no generation_config.json, <|endoftext|>
// under text_config, <|im_end|> as the tokenizer's eos_token.
#include "eos_ids.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>

namespace fs = std::filesystem;

static int g_failed = 0;
static int g_case = 0;

static void check(const char* name, bool ok) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) ++g_failed;
}

// Fresh checkpoint directory holding the given files (name -> content).
static std::string make_dir(const fs::path& root, const std::map<std::string, std::string>& files) {
    fs::path d = root / ("case" + std::to_string(++g_case));
    fs::create_directories(d);
    for (const auto& [name, content] : files) {
        std::ofstream(d / name) << content;
    }
    return d.string();
}

int main() {
    const fs::path root = fs::temp_directory_path() / ("xe_eos_ids_" + std::to_string((long long)std::rand()) + "_" +
                                                       std::to_string((long long)fs::file_time_type::clock::now().time_since_epoch().count()));
    fs::create_directories(root);

    const std::map<std::string, int> vocab = {{"<|endoftext|>", 248044}, {"<|im_end|>", 248046}, {"</s>", 2}};
    auto tok = [&](const std::string& t) -> int {
        auto it = vocab.find(t);
        return it == vocab.end() ? -1 : it->second;
    };
    auto no_tok = [](const std::string&) -> int { return -1; };
    using S = std::set<int>;

    {
        auto r = xe2::load_eos_ids(make_dir(root, {{"generation_config.json", R"({"eos_token_id": [248046, 248044]})"},
                                                    {"config.json", R"({"eos_token_id": 7})"},
                                                    {"tokenizer_config.json", R"({"eos_token": "</s>"})"}}),
                                   "qwen3_5", tok);
        check("generation_config.json array wins over every other source", r.ids == S{248044, 248046} && r.source == "generation_config.json");
    }
    {
        auto r = xe2::load_eos_ids(make_dir(root, {{"generation_config.json", R"({"eos_token_id": 2})"}}), "llama", tok);
        check("generation_config.json single number", r.ids == S{2} && r.source == "generation_config.json");
    }
    {
        // Qwen/Qwen3.5-9B as published: without the tokenizer's <|im_end|> a chat turn never ends.
        auto r = xe2::load_eos_ids(make_dir(root, {{"config.json", R"({"model_type": "qwen3_5", "text_config": {"eos_token_id": 248044}})"},
                                                    {"tokenizer_config.json", R"({"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>"})"}}),
                                   "qwen3_5", tok);
        check("Qwen3.5 layout: text_config id plus tokenizer eos_token", r.ids == S{248044, 248046});
        check("Qwen3.5 layout: source names both files", r.source == "config.json + tokenizer_config.json");
    }
    {
        auto r = xe2::load_eos_ids(make_dir(root, {{"config.json", R"({"eos_token_id": 2, "text_config": {"eos_token_id": 99}})"}}), "llama", no_tok);
        check("top-level config.json id is preferred over text_config", r.ids == S{2} && r.source == "config.json");
    }
    {
        auto r = xe2::load_eos_ids(make_dir(root, {{"config.json", R"({"model_type": "llama"})"},
                                                    {"tokenizer_config.json", R"({"eos_token": {"content": "</s>", "special": true}})"}}),
                                   "llama", tok);
        check("eos_token given as an AddedToken object", r.ids == S{2} && r.source == "tokenizer_config.json");
    }
    {
        auto r = xe2::load_eos_ids(make_dir(root, {{"config.json", R"({"text_config": {"eos_token_id": 248044}})"},
                                                    {"tokenizer_config.json", R"({"eos_token": "<|unknown|>"})"}}),
                                   "qwen3_5", tok);
        check("unknown eos_token name is ignored", r.ids == S{248044} && r.source == "config.json");
    }
    {
        auto r = xe2::load_eos_ids(make_dir(root, {{"config.json", R"({"text_config": {"eos_token_id": 248044}})"},
                                                    {"tokenizer_config.json", R"({"eos_token": "<|im_end|>"})"}}),
                                   "qwen3_5", no_tok);
        check("no tokenizer loaded: config.json id only", r.ids == S{248044});
    }
    {
        auto r = xe2::load_eos_ids(make_dir(root, {{"generation_config.json", R"({"temperature": 0.7})"},
                                                    {"config.json", R"({"eos_token_id": [5, 6]})"}}),
                                   "llama", tok);
        check("generation_config.json without eos_token_id falls through", r.ids == S{5, 6} && r.source == "config.json");
    }
    {
        auto r = xe2::load_eos_ids(make_dir(root, {{"generation_config.json", "{ this is not json"},
                                                    {"config.json", R"({"eos_token_id": 5})"}}),
                                   "llama", tok);
        check("broken generation_config.json falls through", r.ids == S{5});
    }
    {
        auto r = xe2::load_eos_ids(make_dir(root, {{"config.json", R"({"model_type": "gemma4"})"}}), "gemma4", no_tok);
        check("Gemma-4 keeps its built-in ids", r.ids == S{1, 50, 106});
        r = xe2::load_eos_ids(make_dir(root, {{"config.json", R"({"model_type": "gemma4"})"}}), "gemma4_text", no_tok);
        check("gemma4_text keeps its built-in ids", r.ids == S{1, 50, 106});
        r = xe2::load_eos_ids(make_dir(root, {{"config.json", R"({"model_type": "inkling2_loop"})"}}), "inkling2_loop", no_tok);
        check("Inkling-2 keeps its built-in id", r.ids == S{200006});
    }
    {
        auto r = xe2::load_eos_ids(make_dir(root, {{"config.json", R"({"model_type": "qwen3_5"})"}}), "qwen3_5", tok);
        check("no source at all: empty set, never another family's ids", r.ids.empty() && r.source.empty());
        r = xe2::load_eos_ids(make_dir(root, {}), "llama", tok);
        check("empty directory: empty set", r.ids.empty());
    }

    fs::remove_all(root);
    if (g_failed) {
        std::printf("\n%d CHECK(S) FAILED\n", g_failed);
        return 1;
    }
    std::printf("\nALL EOS-ID CHECKS PASSED!\n");
    return 0;
}
