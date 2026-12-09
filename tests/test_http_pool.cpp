// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/http_server.hpp"
#include "../src/json_mini.hpp"
#include "../src/structured_output.hpp"

#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>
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

namespace {

int test_port() {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in local{};
    local.sin_family = AF_INET;
    local.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    assert(::bind(fd, (sockaddr*)&local, sizeof(local)) == 0);
    socklen_t len = sizeof(local);
    assert(::getsockname(fd, (sockaddr*)&local, &len) == 0);
    ::close(fd);
    return ntohs(local.sin_port);
}

class Client {
    int fd_;
    std::string unread_;

    void read_some() {
        std::array<char, 4096> buf;
        const auto got = ::recv(fd_, buf.data(), buf.size(), 0);
        assert(got > 0);
        unread_ += std::string_view(buf.data(), (size_t)got);
    }

public:
    explicit Client(int port) : fd_(::socket(AF_INET, SOCK_STREAM, 0)) {
        assert(fd_ >= 0);
        sockaddr_in local{};
        local.sin_family = AF_INET;
        local.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        local.sin_port = htons(port);
        for (int attempt = 0; ; ++attempt) {
            if (::connect(fd_, (sockaddr*)&local, sizeof(local)) == 0) break;
            assert(attempt < 100);
            std::this_thread::sleep_for(5ms);
        }
        timeval limit{2, 0};
        assert(::setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof(limit)) == 0);
    }
    Client(const Client&) = delete;
    ~Client() { close(); }
    void close() {
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
    }
    void send(std::string_view request) {
        while (!request.empty()) {
            const auto sent = ::send(fd_, request.data(), request.size(), MSG_NOSIGNAL);
            assert(sent > 0);
            request.remove_prefix((size_t)sent);
        }
    }
    std::string response() {
        size_t end;
        while ((end = unread_.find("\r\n\r\n")) == std::string::npos) read_some();
        const size_t start = unread_.find("Content-Length:");
        size_t bytes = 0;
        if (start < end) bytes = std::stoul(unread_.substr(start + 15));
        while (unread_.size() < end + 4 + bytes) read_some();
        auto response = unread_.substr(0, end + 4 + bytes);
        unread_.erase(0, response.size());
        return response;
    }
    std::string event() {
        size_t end;
        while ((end = unread_.find("\n\n")) == std::string::npos) read_some();
        auto event = unread_.substr(0, end + 2);
        unread_.erase(0, event.size());
        return event;
    }
    bool readable(int timeout_ms) const {
        pollfd pfd{fd_, POLLIN, 0};
        return !unread_.empty() || ::poll(&pfd, 1, timeout_ms) > 0;
    }
    std::string until_closed() {
        auto body = std::move(unread_);
        std::array<char, 4096> buf;
        ssize_t got;
        while ((got = ::recv(fd_, buf.data(), buf.size(), 0)) > 0)
            body += std::string_view(buf.data(), (size_t)got);
        assert(got == 0);
        return body;
    }
};

std::string post(std::string_view body, std::string_view path = "/v1/completions") {
    return "POST " + std::string(path) + " HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
           std::to_string(body.size()) + "\r\n\r\n" + std::string(body);
}

constexpr std::string_view health = "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n";

} // namespace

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
