// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/http_server.hpp"
#include "../src/json_mini.hpp"
#include "../src/structured_output.hpp"
#include "http_test_client.hpp"

#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

using namespace std::chrono_literals;
using namespace http_test;

int main() {
    const auto temp = std::filesystem::temp_directory_path() / ("xe-http-pool-" + std::to_string(getpid()));
    std::filesystem::create_directory(temp);
    std::ofstream(temp / "tokenizer.json") << R"({"model":{"type":"BPE","vocab":{"a":0,"{":1,"}":2},"merges":[]}})";
    Tokenizer tok;
    assert(tok.load(temp.string()));
    std::filesystem::remove_all(temp);

    HttpServerConfig cfg;
    cfg.port = test_port();
    cfg.model_id = "stub";
    cfg.model_family = "qwen4";
    cfg.default_thinking = false;
    assert(cfg.sse_keep_alive_interval == 30s);
    cfg.sse_keep_alive_interval = 45ms;
    std::atomic<int> calls{0};
    std::atomic<bool> pause{false};
    std::atomic<bool> block_prefill{false};
    const auto generate = [&](const GenerateRequest& req, TokenCallback cb) {
        ++calls;
        block_prefill.wait(true); // Simulate one long backend call without any polling.
        while (pause && !req.abort_probe()) std::this_thread::sleep_for(5ms);
        GenerateStats s;
        s.prompt_tokens = (int)req.prompt_ids.size();
        if (!req.abort_probe()) {
            if (req.structured) {
                assert(req.structured->prefix_is_valid("{}"));
                assert(!req.structured->prefix_is_valid(R"({"extra":1})"));
                assert(req.sampling.temperature == 0.5f && req.sampling.top_p == 0.75f &&
                       req.sampling.top_k == 12 && req.sampling.min_p == 0.125f &&
                       req.sampling.presence_penalty == 0.25f && req.sampling.frequency_penalty == 0.125f &&
                       req.sampling.repetition_penalty == 1.25f && req.sampling.seed == 42);
                cb(1, nullptr);
                cb(2, nullptr);
                s.completion_tokens = 2;
            } else {
                cb(0, nullptr);
                s.completion_tokens = 1;
            }
        }
        return s;
    };
    int exit_code = -1;
    std::thread server([&] {
        exit_code = run_openai_http_server(cfg, tok, generate);
    });

    {
        Client c(cfg.port);
        for (int i = 0; i < 20; ++i) {
            c.send(health);
            const auto response = c.response();
            assert(response.starts_with("HTTP/1.1 200"));
            assert(response.find("Connection: keep-alive") != std::string::npos);
        }
        const std::string chunked = "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n"
            "e\r\n{\"prompt\":\"a\"}\r\n0\r\nX-Test: trailer\r\n\r\n";
        c.send(chunked + std::string(health));
        assert(c.response().find("text_completion") != std::string::npos);
        assert(c.response().starts_with("HTTP/1.1 200"));
        c.send("GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: foo, CLOSE\r\n\r\n");
        assert(c.response().find("Connection: close") != std::string::npos);
        assert(c.until_closed().empty());
    }
    {
        Client c(cfg.port);
        c.send("GET /v1/capabilities HTTP/1.1\r\nHost: localhost\r\n\r\n");
        const auto response = c.response();
        assert(response.starts_with("HTTP/1.1 200"));
        const auto caps = JsonParser::parse(response.substr(response.find("\r\n\r\n") + 4));
        const auto& endpoints = caps.at("endpoints").arr;
        for (const char* path : {"/metrics", "/tokenize", "/detokenize"})
            assert(std::ranges::any_of(endpoints, [path](const JsonVal& endpoint) { return endpoint.as_str() == path; }));
        // v1 frozen capabilities schema: additive keys on top of the v0.12/v0.13 payload.
        assert(caps.at("schema_version").as_int() == 1);
        assert(caps.at("api_version").as_str() == "v1");
        assert(caps.at("responses_stability").as_str() == "beta");
        assert(caps.at("exact").as_bool() && !caps.at("sessions").as_bool(true));
        assert(caps.at("kernel_pack").at("schema").as_int() == XE_SERVE_KERNEL_PACK_SCHEMA);
        assert(caps.at("kernel_pack").at("version").as_str() == XE_SERVE_KERNEL_PACK_VERSION);
        assert(caps.at("kernel_pack").at("sha256").as_str().size() == 64);
        assert(caps.at("build").at("version").as_str() == XE_SERVE_VERSION);
        assert(caps.at("version").as_str() == XE_SERVE_VERSION);
    }
    {
        // X-Xe-Exact follows the request that ran: greedy => true, sampled => false + reason.
        Client greedy(cfg.port);
        greedy.send(post(R"({"prompt":"a","max_tokens":1})"));
        const auto g = greedy.response();
        assert(g.starts_with("HTTP/1.1 200") && g.find("X-Xe-Exact: true\r\n") != std::string::npos);
        assert(g.find("X-Xe-Exact-Reason") == std::string::npos);
        Client sampled(cfg.port);
        sampled.send(post(R"({"prompt":"a","max_tokens":1,"temperature":0.7})"));
        const auto s = sampled.response();
        assert(s.find("X-Xe-Exact: false\r\nX-Xe-Exact-Reason: sampling\r\n") != std::string::npos);
    }
    {
        // Reserved v1 session-branching route: fails closed with 501 until COW branching ships.
        Client c(cfg.port);
        c.send(post(R"({"from_prefix_tokens":16,"n":2})", "/v1/sessions/abc/branches"));
        const auto r = c.response();
        assert(r.starts_with("HTTP/1.1 501 Not Implemented"));
        const auto err = JsonParser::parse(r.substr(r.find("\r\n\r\n") + 4)).at("error");
        assert(err.at("type").as_str() == "not_implemented_error" && err.at("code").as_str() == "branches_unavailable");
        for (const char* bad : {"/v1/sessions//branches", "/v1/sessions/a/b/branches", "/v1/sessions/branches"}) {
            Client n(cfg.port);
            n.send(post("{}", bad));
            assert(n.response().starts_with("HTTP/1.1 404"));
        }
    }
    {
        const auto send_responses = [&](std::string_view body) {
            Client c(cfg.port);
            c.send(post(body, "/v1/responses"));
            return c.response();
        };
        const std::string body = R"({"input":"a","text":{"format":{"type":"json_schema","name":"empty",
            "schema":{"type":"object","properties":{},"additionalProperties":false}}},
            "temperature":0.5,"top_p":0.75,"top_k":12,"min_p":0.125,"presence_penalty":0.25,
            "frequency_penalty":0.125,"repetition_penalty":1.25,"typical_p":1.0,"seed":42)";
        const int before = calls;
        const auto good = send_responses(body + "}");
        assert(good.starts_with("HTTP/1.1 200"));
        assert(good.find(R"("text":"{}")") != std::string::npos);
        const auto with_tools = send_responses(body + R"(,"tools":[{"type":"function","name":"lookup"}]})");
        assert(with_tools.starts_with("HTTP/1.1 400"));
        assert(with_tools.find("structured response_format cannot be combined with tools") != std::string::npos);
        for (const char* bad_text : {R"("json_object")", "7", "[]", "true"}) {
            const auto bad = send_responses(std::string(R"({"input":"a","text":)") + bad_text + "}");
            assert(bad.starts_with("HTTP/1.1 400"));
            assert(bad.find("text must be an object") != std::string::npos);
        }
        for (const char* key : {"temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty",
                                "repetition_penalty", "typical_p", "seed"}) {
            const auto bad = send_responses(std::string(R"({"input":"a",")") + key + R"(":"bad"})");
            assert(bad.starts_with("HTTP/1.1 400"));
            assert(bad.find(std::string(key) + " must be") != std::string::npos);
        }
        assert(calls == before + 1);
    }
    {
        Client old(cfg.port);
        old.send("GET /health HTTP/1.0\r\n\r\n");
        assert(old.response().find("Connection: close") != std::string::npos);
        assert(old.until_closed().empty());
        Client stream(cfg.port);
        stream.send(post(R"({"prompt":"a","stream":true})"));
        assert(stream.response().find("Connection: close") != std::string::npos);
        assert(stream.until_closed().find("data: [DONE]") != std::string::npos);
    }
    {
        const int before = calls;
        pause = true;
        Client first(cfg.port);
        first.send(post(R"({"prompt":"a"})"));
        for (int i = 0; i < 100 && calls == before; ++i) std::this_thread::sleep_for(5ms);
        assert(calls == before + 1);
        {
            Client queued(cfg.port);
            queued.send(post(R"({"prompt":"a"})"));
            std::this_thread::sleep_for(75ms);
        }
        std::this_thread::sleep_for(250ms);
        pause = false;
        assert(first.response().starts_with("HTTP/1.1 200"));
        assert(calls == before + 1);
    }
    {
        const int before = calls;
        block_prefill = true;
        Client prefilling(cfg.port);
        prefilling.send(post(R"({"prompt":"a","stream":true})"));
        assert(prefilling.response().find("text/event-stream") != std::string::npos);
        for (int i = 0; i < 100 && calls == before; ++i) std::this_thread::sleep_for(5ms);
        assert(calls == before + 1);
        assert(prefilling.event() == ": keep-alive\n\n");

        Client cancelled(cfg.port);
        cancelled.send(post(R"({"prompt":"a","stream":true})"));
        assert(cancelled.response().starts_with("HTTP/1.1 200"));
        assert(cancelled.event() == ": keep-alive\n\n");
        cancelled.close();

        Client queued(cfg.port);
        queued.send(post(R"({"prompt":"a","stream":true})"));
        assert(queued.response().find("text/event-stream") != std::string::npos);
        assert(queued.event() == ": keep-alive\n\n");
        assert(queued.event() == ": keep-alive\n\n");
        assert(calls == before + 1);

        block_prefill = false;
        block_prefill.notify_all();
        for (Client* c : {&prefilling, &queued}) {
            const auto body = c->until_closed();
            assert(body.find("\"text\":\"a\"") != std::string::npos);
            assert(body.ends_with("data: [DONE]\n\n"));
        }
        assert(calls == before + 2);
    }
    {
        // Eight workers and eight pending fds. Leave each client connected without a request.
        std::vector<std::unique_ptr<Client>> sockets;
        for (int i = 0; i < 16; ++i) {
            sockets.push_back(std::make_unique<Client>(cfg.port));
            // Give the accept loop time to place each descriptor deterministically.
            std::this_thread::sleep_for(10ms);
        }
        Client overflow(cfg.port);
        assert(overflow.response().starts_with("HTTP/1.1 429"));
        assert(::kill(getpid(), SIGINT) == 0);
        server.join();
        assert(exit_code == 0);
        assert(sockets.front()->until_closed().empty());
    }
    cfg.port = test_port();
    cfg.sse_keep_alive_interval = 0ms;
    server = std::thread([&] { exit_code = run_openai_http_server(cfg, tok, generate); });
    {
        block_prefill = true;
        Client stream(cfg.port);
        stream.send(post(R"({"prompt":"a","stream":true})"));
        assert(stream.response().starts_with("HTTP/1.1 200"));
        assert(!stream.readable(150));
        block_prefill = false;
        block_prefill.notify_all();
        const auto body = stream.until_closed();
        assert(body.find(": keep-alive") == std::string::npos);
        assert(body.ends_with("data: [DONE]\n\n"));
    }
    assert(::kill(getpid(), SIGINT) == 0);
    server.join();
    assert(exit_code == 0);
}
