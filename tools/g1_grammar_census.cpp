// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// G1 forced-token grammar census (W0-G1): CPU only, no GPU, no weights. See g1_grammar_census.hpp.
//
// Build (from the repository root):
//   cmake --build build --target g1_grammar_census
//   or: g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tools/g1_grammar_census.cpp src/structured_output.cpp
//       src/tokenizer.cpp -o build/g1_grammar_census
// Run against a model's tokenizer:
//   build/g1_grammar_census --model-dir <dir with tokenizer.json> --seed 0xC0FFEE --instances 40 --out g1.json
// Self-test on the built-in synthetic BPE vocabulary (fails unless probe and mask agree everywhere):
//   build/g1_grammar_census --self-test
//
// The JSON receipt is deterministic (byte-identical on re-run); timings go to stderr only.

#include "g1_grammar_census.hpp"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <unistd.h>

using namespace xe2;

namespace {

std::vector<std::string> split_list(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream in(s);
    for (std::string item; std::getline(in, item, ',');)
        if (!item.empty()) out.push_back(item);
    return out;
}

[[noreturn]] void usage(const std::string& error) {
    std::cerr << "g1_grammar_census: " << error << "\n"
              << "usage: g1_grammar_census (--model-dir DIR | --self-test) [--schemas weather,time,server_time,booking,evil]\n"
              << "       [--forms compact,spaced,pretty] [--envelopes arguments,hermes_json] [--instances 40]\n"
              << "       [--seed 0xC0FFEE] [--eos ID,ID] [--out FILE]\n";
    std::exit(2);
}

} // namespace

int main(int argc, char** argv) {
    std::string model_dir, out_path, schemas = "weather,time,server_time,booking,evil";
    std::string forms = "compact,spaced,pretty", envelopes = "arguments,hermes_json", eos_list;
    bool self_test = false;
    g1::CensusConfig cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc) usage("missing value for " + arg);
            return argv[++i];
        };
        if (arg == "--model-dir") model_dir = value();
        else if (arg == "--self-test") self_test = true;
        else if (arg == "--schemas") schemas = value();
        else if (arg == "--forms") forms = value();
        else if (arg == "--envelopes") envelopes = value();
        else if (arg == "--instances") cfg.instances = std::stoi(value());
        else if (arg == "--seed") cfg.seed = std::stoull(value(), nullptr, 0);
        else if (arg == "--eos") eos_list = value();
        else if (arg == "--out") out_path = value();
        else usage("unknown argument " + arg);
    }
    if (self_test == !model_dir.empty()) usage("pass exactly one of --model-dir or --self-test");
    if (cfg.instances <= 0) usage("--instances must be positive");

    cfg.schemas.clear();
    for (const auto& key : split_list(schemas)) {
        const auto it = std::ranges::find_if(g1::kToolSchemas, [&](const g1::ToolSchema& s) { return key == s.key; });
        if (it == g1::kToolSchemas.end()) usage("unknown schema " + key);
        cfg.schemas.push_back(&*it);
    }
    cfg.forms.clear();
    for (const auto& f : split_list(forms)) {
        const auto it = std::ranges::find_if(g1::kForms, [&](g1::Form x) { return f == g1::name(x); });
        if (it == g1::kForms.end()) usage("unknown form " + f);
        cfg.forms.push_back(*it);
    }
    cfg.envelopes.clear();
    for (const auto& e : split_list(envelopes)) {
        const auto it = std::ranges::find_if(g1::kEnvelopes, [&](g1::Envelope x) { return e == g1::name(x); });
        if (it == g1::kEnvelopes.end()) usage("unknown envelope " + e);
        cfg.envelopes.push_back(*it);
    }
    if (cfg.schemas.empty() || cfg.forms.empty() || cfg.envelopes.empty()) usage("empty schema, form or envelope list");

    std::filesystem::path temp;
    if (self_test) {
        temp = std::filesystem::temp_directory_path() / ("xe-g1-" + std::to_string(getpid()));
        std::filesystem::create_directory(temp);
        std::ofstream(temp / "tokenizer.json") << g1::synthetic_tokenizer_json();
        model_dir = temp.string();
    }
    std::string tokenizer_bytes;
    {
        std::ifstream in(std::filesystem::path(model_dir) / "tokenizer.json", std::ios::binary);
        if (!in) usage("no tokenizer.json in --model-dir");
        tokenizer_bytes.assign(std::istreambuf_iterator<char>(in), {});
    }
    Tokenizer tok;
    const bool loaded = tok.load(model_dir);
    if (!temp.empty()) std::filesystem::remove_all(temp);
    if (!loaded) usage("tokenizer.json failed to load");

    std::set<int> eos;
    for (const auto& id : split_list(eos_list)) eos.insert(std::stoi(id));
    if (eos.empty())
        for (const char* name : {"<|im_end|>", "<|endoftext|>", "<eos>", "</s>"})
            if (const int id = tok.token_to_id(name); id >= 0) eos.insert(id);
    if (eos.empty()) usage("no EOS token found; pass --eos");

    const auto t0 = std::chrono::steady_clock::now();
    g1::Census census;
    try {
        census = g1::run_census(cfg, tok, eos);
    } catch (const std::exception& ex) {
        std::cerr << "g1_grammar_census: " << ex.what() << "\n";
        return 1;
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const std::string receipt = g1::census_json(census, cfg, tok.vocab_size(), g1::fnv1a64(tokenizer_bytes));
    if (out_path.empty()) std::cout << receipt;
    else std::ofstream(out_path) << receipt;
    std::cerr << "G1: " << census.instances << " documents, " << census.all.positions << " positions, phi="
              << census.all.phi() << " phi_span=" << census.all.phi_span() << " median_run="
              << census.all.median_run() << " grammar_draft_tokens_per_step=" << census.all.draft_tokens_per_step()
              << " verdict=" << g1::verdict(census.all) << " probe_mismatches="
              << census.mismatches << " run_mismatches=" << census.run_mismatches << " (" << seconds << " s)\n";
    return census.mismatches || census.run_mismatches ? 1 : 0;
}
