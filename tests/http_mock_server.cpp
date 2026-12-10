// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free harness for the OpenAI HTTP layer: runs the real src/http_server.cpp against a stub
// backend that generates nothing. No Level Zero, no model, no tokenizer file, so everything the
// server decides before it reaches the model (routing, authentication, request validation, limits,
// shutdown) can be tested on any machine and in CI.
//
// Build (tests/test_http_auth.py does this itself):
//   g++ -std=c++20 -O1 -Wall -Wextra -Isrc tests/http_mock_server.cpp src/http_server.cpp
//       src/tokenizer.cpp -o build/http_mock_server -lpthread   (one command line)
// Run:
//   build/http_mock_server --port 18081 [--host 127.0.0.1] [--api-key <key>] [--cors-origin <origin>]
#include "http_server.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

int main(int argc, char** argv) {
    HttpServerConfig cfg;
    cfg.model_id = "mock";
    cfg.model_family = "mock";
    cfg.device_name = "none";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (i + 1 >= argc) {
            std::fprintf(stderr, "http_mock_server: missing value for %s\n", a.c_str());
            return 2;
        }
        const std::string v = argv[++i];
        if (a == "--port") cfg.port = std::atoi(v.c_str());
        else if (a == "--host") cfg.host = v;
        else if (a == "--api-key") cfg.api_key = v;
        else if (a == "--cors-origin") cfg.cors_origin = v;
        else {
            std::fprintf(stderr, "http_mock_server: unknown flag %s\n", a.c_str());
            return 2;
        }
    }
    Tokenizer tok; // deliberately not loaded: requests that need it are refused by the HTTP layer
    return run_openai_http_server(cfg, tok, [](const GenerateRequest&, TokenCallback) {
        return GenerateStats{};
    });
}
