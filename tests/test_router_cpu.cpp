// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Comprehensive CPU tests for Design-C multi-process Router Mode (Issue #525):
// catalog fail-closed validation, alias sharing, device-overlap LRU eviction, dedicated multi-GPU
// concurrency, single-flight lazy loading, queue limits, SSE streaming proxy, previous_response_id
// survival across eviction, unconfirmed device release, and loopback controller routes.

#include "../src/platform_process.hpp"
#include "../src/router_config.hpp"
#include "../src/router_responses_store.hpp"
#include "../src/router_server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <latch>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace xe2::router;

namespace {

struct HttpReply {
    int status = 0;
    std::string headers;
    std::string body;
};

HttpReply http_call(int port,
                    const std::string& method,
                    const std::string& target,
                    const std::string& body = {},
                    const std::string& auth_header = {}) {
    HttpReply r;
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    assert(fd >= 0);
    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_port = htons(static_cast<uint16_t>(port));
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    const int rc = ::connect(fd, reinterpret_cast<sockaddr*>(&sa), sizeof(sa));
    assert(rc == 0);

    std::string wire = method + " " + target + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
    if (!auth_header.empty()) wire += auth_header + "\r\n";
    if (!body.empty() || method == "POST") {
        wire += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    }
    wire += "\r\n" + body;
    size_t off = 0;
    while (off < wire.size()) {
        const ssize_t n = ::send(fd, wire.data() + off, wire.size() - off, 0);
        assert(n > 0);
        off += static_cast<size_t>(n);
    }

    std::string raw;
    char buf[4096];
    for (;;) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);

    const size_t hend = raw.find("\r\n\r\n");
    assert(hend != std::string::npos);
    r.headers = raw.substr(0, hend);
    r.body = raw.substr(hend + 4);
    if (r.headers.find("Transfer-Encoding: chunked") != std::string::npos) {
        std::string dec;
        size_t pos = 0;
        while (pos < r.body.size()) {
            const size_t crlf = r.body.find("\r\n", pos);
            assert(crlf != std::string::npos);
            const size_t sz = std::stoull(r.body.substr(pos, crlf - pos), nullptr, 16);
            pos = crlf + 2;
            if (sz == 0) break;
            assert(pos + sz + 2 <= r.body.size());
            dec.append(r.body.data() + pos, sz);
            pos += sz + 2;
        }
        r.body = std::move(dec);
    }
    const size_t sp1 = r.headers.find(' ');
    assert(sp1 != std::string::npos);
    r.status = std::atoi(r.headers.c_str() + sp1 + 1);
    return r;
}

int http_status_of(const std::string& raw_response) {
    const size_t sp = raw_response.find(' ');
    assert(sp != std::string::npos);
    return std::atoi(raw_response.c_str() + sp + 1);
}

std::string raw_http_exchange(int port, const std::string& wire) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    assert(fd >= 0);
    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_port = htons(static_cast<uint16_t>(port));
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    assert(::connect(fd, reinterpret_cast<sockaddr*>(&sa), sizeof(sa)) == 0);
    size_t off = 0;
    while (off < wire.size()) {
        const ssize_t n = ::send(fd, wire.data() + off, wire.size() - off, 0);
        assert(n > 0);
        off += static_cast<size_t>(n);
    }
    ::shutdown(fd, SHUT_WR);
    std::string raw;
    char buf[4096];
    for (;;) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    return raw;
}

std::string encode_chunked(const std::string& payload, size_t chunk_sz = 19) {
    std::string out;
    for (size_t off = 0; off < payload.size(); off += chunk_sz) {
        const size_t len = std::min(chunk_sz, payload.size() - off);
        char hex[32];
        std::snprintf(hex, sizeof(hex), "%zx\r\n", len);
        out += hex;
        out.append(payload.data() + off, len);
        out += "\r\n";
    }
    out += "0\r\n\r\n";
    return out;
}

// Lightweight loopback mock worker HTTP server.
class MockHttpWorker {
public:
    explicit MockHttpWorker(std::string profile_id, std::function<void()> on_request = {})
        : on_request_(std::move(on_request)), profile_id_(std::move(profile_id)) {
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        assert(listen_fd_ >= 0);
        int one = 1;
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in sa{};
        sa.sin_family = AF_INET;
        sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        sa.sin_port = 0;
        assert(::bind(listen_fd_, reinterpret_cast<sockaddr*>(&sa), sizeof(sa)) == 0);
        socklen_t slen = sizeof(sa);
        assert(::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&sa), &slen) == 0);
        port_ = ntohs(sa.sin_port);
        assert(::listen(listen_fd_, 32) == 0);
        thr_ = std::thread(&MockHttpWorker::serve, this);
    }

    ~MockHttpWorker() { stop(); }

    void stop() {
        if (!stop_.exchange(true)) {
            if (listen_fd_ >= 0) ::shutdown(listen_fd_, SHUT_RDWR);
            if (thr_.joinable()) thr_.join();
            if (listen_fd_ >= 0) { ::close(listen_fd_); listen_fd_ = -1; }
        }
    }

    int port() const noexcept { return port_; }

private:
    void serve() {
        std::atomic<int> resp_seq{1};
        while (!stop_.load()) {
            pollfd p{listen_fd_, POLLIN, 0};
            if (::poll(&p, 1, 50) <= 0) continue;
            const int cfd = ::accept(listen_fd_, nullptr, nullptr);
            if (cfd < 0) continue;

            std::string raw;
            char buf[4096];
            size_t hend = std::string::npos;
            while (hend == std::string::npos) {
                const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
                if (n <= 0) break;
                raw.append(buf, static_cast<size_t>(n));
                hend = raw.find("\r\n\r\n");
            }
            if (hend == std::string::npos) { ::close(cfd); continue; }

            size_t cl = 0;
            const std::string hdrs = raw.substr(0, hend);
            const size_t clpos = hdrs.find("Content-Length:");
            if (clpos != std::string::npos) cl = static_cast<size_t>(std::stoull(hdrs.substr(clpos + 15)));
            std::string body = raw.substr(hend + 4);
            while (body.size() < cl) {
                const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
                if (n <= 0) break;
                body.append(buf, static_cast<size_t>(n));
            }
            if (body.size() > cl) body.resize(cl);

            if (hdrs.rfind("GET /metrics ", 0) == 0 || hdrs.rfind("GET /v1/models ", 0) == 0 ||
                hdrs.rfind("GET /v1/capabilities ", 0) == 0) {
                assert(hdrs.find("Bearer infer") == std::string::npos);
                assert(hdrs.find("Authorization: Bearer mock-worker") != std::string::npos);
                const std::string out = "{\"worker\":" + json_escape(profile_id_) + "}";
                const std::string r = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                                      std::to_string(out.size()) + "\r\nConnection: close\r\n\r\n" + out;
                (void)::send(cfd, r.data(), r.size(), 0);
                ::close(cfd);
                continue;
            }

            if (hdrs.rfind("GET /health ", 0) == 0) {
                const std::string ok = "{\"status\":\"ok\"}";
                const std::string r = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                                      std::to_string(ok.size()) + "\r\nConnection: close\r\n\r\n" + ok;
                (void)::send(cfd, r.data(), r.size(), 0);
                ::close(cfd);
                continue;
            }

            if (on_request_) on_request_();
            JsonVal req_j;
            try { req_j = JsonParser::parse_document(body, false, JsonParser::Order::Arguments); } catch (...) {}

            if (req_j.type == JsonVal::Object && req_j.has("slow_ms")) {
                const int ms = req_j.at("slow_ms").as_int(0);
                if (ms > 0) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
                }
            }

            if (hdrs.rfind("POST /v1/tokenize ", 0) == 0 || hdrs.rfind("POST /tokenize ", 0) == 0) {
                const std::string out = "{\"worker\":" + json_escape(profile_id_) + ",\"tokens\":[1,2,3]}";
                const std::string r = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                                      std::to_string(out.size()) + "\r\nConnection: close\r\n\r\n" + out;
                (void)::send(cfd, r.data(), r.size(), 0);
                ::close(cfd);
                continue;
            }
            if (hdrs.rfind("POST /v1/detokenize ", 0) == 0 || hdrs.rfind("POST /detokenize ", 0) == 0) {
                const std::string out = "{\"worker\":" + json_escape(profile_id_) + ",\"text\":\"hello\"}";
                const std::string r = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                                      std::to_string(out.size()) + "\r\nConnection: close\r\n\r\n" + out;
                (void)::send(cfd, r.data(), r.size(), 0);
                ::close(cfd);
                continue;
            }
            if (hdrs.rfind("POST /v1/messages/count_tokens ", 0) == 0) {
                const std::string out = "{\"worker\":" + json_escape(profile_id_) + ",\"input_tokens\":42}";
                const std::string r = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                                      std::to_string(out.size()) + "\r\nConnection: close\r\n\r\n" + out;
                (void)::send(cfd, r.data(), r.size(), 0);
                ::close(cfd);
                continue;
            }

            if (hdrs.rfind("POST /v1/responses ", 0) == 0) {
                const std::string rid = "resp_" + profile_id_ + "_" + std::to_string(resp_seq.fetch_add(1));
                int input_count = 0;
                std::string echoed_input = "null";
                if (req_j.has("input")) {
                    echoed_input = json_stringify_ordered(req_j.at("input"));
                    if (req_j.at("input").type == JsonVal::Array) {
                        input_count = static_cast<int>(req_j.at("input").arr.size());
                    } else if (req_j.at("input").type == JsonVal::String) {
                        input_count = 1;
                    }
                }
                const bool saw_ams = req_j.has("allow_model_switch");
                const bool rich = req_j.has("rich_output") && req_j.at("rich_output").as_bool(false);
                std::string out;
                if (rich) {
                    out = "{\"id\":" + json_escape(rid) +
                          ",\"model\":" + json_escape(profile_id_) +
                          ",\"input_items\":" + std::to_string(input_count) +
                          ",\"saw_allow_model_switch\":" + std::string(saw_ams ? "true" : "false") +
                          ",\"received_input\":" + echoed_input +
                          ",\"output\":["
                          "{\"type\":\"reasoning\",\"id\":\"rs_1\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"thinking step\"}]},"
                          "{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_42\",\"name\":\"get_weather\",\"arguments\":\"{\\\"z\\\":1,\\\"a\\\":2}\"},"
                          "{\"type\":\"custom_tool_call\",\"id\":\"ctc_1\",\"call_id\":\"custom_7\",\"name\":\"apply_patch\",\"input\":\"@@ -1 +1 @@\"},"
                          "{\"type\":\"message\",\"id\":\"msg_1\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"done\"}]}"
                          "]}";
                } else {
                    out = "{\"id\":" + json_escape(rid) +
                          ",\"model\":" + json_escape(profile_id_) +
                          ",\"input_items\":" + std::to_string(input_count) +
                          ",\"saw_allow_model_switch\":" + std::string(saw_ams ? "true" : "false") +
                          ",\"received_input\":" + echoed_input +
                          ",\"output_text\":\"reply_from_" + profile_id_ + "\"}";
                }
                if (req_j.has("stream") && req_j.at("stream").as_bool(false)) {
                    const bool compact_sse =
                        req_j.has("compact_sse") && req_j.at("compact_sse").as_bool(false);
                    const bool chunked =
                        req_j.has("chunked_resp") && req_j.at("chunked_resp").as_bool(false);
                    const std::string data_prefix = compact_sse ? "data:" : "data: ";
                    const std::string sse_payload =
                        "event: response.created\n" + data_prefix + "{\"type\":\"response.created\"}\n\n"
                        "event: response.completed\n" + data_prefix +
                        "{\"type\":\"response.completed\",\"response\":" + out + "}\n\n";
                    if (chunked) {
                        const std::string head =
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                            "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                        const std::string chunked_body = encode_chunked(sse_payload);
                        (void)::send(cfd, head.data(), head.size(), 0);
                        (void)::send(cfd, chunked_body.data(), chunked_body.size(), 0);
                    } else {
                        const std::string head =
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                        (void)::send(cfd, head.data(), head.size(), 0);
                        (void)::send(cfd, sse_payload.data(), sse_payload.size(), 0);
                    }
                    ::close(cfd);
                    continue;
                }
                if (req_j.has("chunked_resp") && req_j.at("chunked_resp").as_bool(false)) {
                    const std::string head =
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                        "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                    const std::string chunked_body = encode_chunked(out);
                    (void)::send(cfd, head.data(), head.size(), 0);
                    (void)::send(cfd, chunked_body.data(), chunked_body.size(), 0);
                    ::close(cfd);
                    continue;
                }
                const std::string r = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                                      std::to_string(out.size()) + "\r\nConnection: close\r\n\r\n" + out;
                (void)::send(cfd, r.data(), r.size(), 0);
                ::close(cfd);
                continue;
            }

            if (req_j.has("stream") && req_j.at("stream").as_bool(false)) {
                const std::string head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                (void)::send(cfd, head.data(), head.size(), 0);
                const std::string c1 = "data: {\"worker\":" + json_escape(profile_id_) + ",\"delta\":\"hi\"}\n\n";
                const std::string c2 = "data: [DONE]\n\n";
                (void)::send(cfd, c1.data(), c1.size(), 0);
                (void)::send(cfd, c2.data(), c2.size(), 0);
                ::close(cfd);
                continue;
            }

            // Echo worker id + temperature received so alias defaults can be asserted.
            const double temp = req_j.has("temperature") ? req_j.at("temperature").as_double(-1.0) : -1.0;
            char tbuf[64];
            std::snprintf(tbuf, sizeof(tbuf), "%.2f", temp);
            const std::string out = "{\"worker\":" + json_escape(profile_id_) +
                                    ",\"temperature\":" + std::string(tbuf) + "}";
            const std::string r = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                                  std::to_string(out.size()) + "\r\nConnection: close\r\n\r\n" + out;
            (void)::send(cfd, r.data(), r.size(), 0);
            ::close(cfd);
        }
    }

    std::function<void()> on_request_;
    std::string profile_id_;
    int listen_fd_ = -1;
    int port_ = 0;
    std::atomic<bool> stop_{false};
    std::thread thr_;
};

class MockSpawner final : public WorkerSpawner {
public:
    std::mutex mu;
    std::map<std::string, int> start_counts;
    std::map<std::string, int> stop_counts;
    std::map<int, int> active_starts_by_device;
    std::map<int, int> max_concurrent_starts_by_device;
    std::string fail_validate_id;
    std::string fail_start_id;
    std::string fail_stop_id;
    std::function<void()> on_request;
    std::function<void()> on_stop;
    int start_delay_ms = 0;

    bool validate_profile(const ProfileSpec& canonical,
                          const RouterServerConfig&,
                          std::string& error) const override {
        std::string blocked;
        {
            std::lock_guard<std::mutex> lk(const_cast<std::mutex&>(mu));
            blocked = fail_validate_id;
        }
        if (!blocked.empty() && canonical.id == blocked) {
            error = "simulated profile validation failure for " + canonical.id;
            return false;
        }
        return validate_worker_args(canonical.args, error);
    }

    bool start(const ProfileSpec& canonical,
               const RouterServerConfig&,
               int,
               const std::atomic<bool>&,
               WorkerHandle& out,
               std::string& error) override {
        int delay = 0;
        bool should_fail = false;
        {
            std::lock_guard<std::mutex> lk(mu);
            ++start_counts[canonical.id];
            delay = start_delay_ms;
            should_fail = (canonical.id == fail_start_id);
            for (int d : canonical.devices) {
                const int cur = ++active_starts_by_device[d];
                if (cur > max_concurrent_starts_by_device[d]) {
                    max_concurrent_starts_by_device[d] = cur;
                }
            }
        }
        struct DevStartGuard {
            MockSpawner* self;
            std::vector<int> devs;
            ~DevStartGuard() {
                std::lock_guard<std::mutex> lk(self->mu);
                for (int d : devs) --self->active_starts_by_device[d];
            }
        } dguard{this, canonical.devices};

        if (delay > 0) {
            std::mutex dm;
            std::condition_variable dcv;
            std::unique_lock<std::mutex> lk(dm);
            dcv.wait_for(lk, std::chrono::milliseconds(delay));
        }
        if (should_fail) {
            error = "simulated load failure for " + canonical.id;
            return false;
        }
        auto w = std::make_shared<MockHttpWorker>(canonical.id, on_request);
        out.port = w->port();
        out.pid = 10000 + w->port();
        out.internal_api_key = "mock-worker";
        out.opaque = w;
        return true;
    }

    bool stop(WorkerHandle& handle, int, std::string& error) override {
        auto w = std::static_pointer_cast<MockHttpWorker>(handle.opaque);
        std::string blocked;
        {
            std::lock_guard<std::mutex> lk(mu);
            blocked = fail_stop_id;
            ++stop_counts["all"];
        }
        if (on_stop) on_stop();
        if (w) w->stop();
        handle = WorkerHandle{};
        if (!blocked.empty()) {
            error = "simulated unconfirmed device release";
            return false;
        }
        return true;
    }

    bool is_alive(const WorkerHandle& handle) override {
        return handle.opaque != nullptr && handle.port > 0;
    }
};

void test_catalog_validation_and_rewrites() {
    RouterCatalog cat;
    std::string err;

    // 1. Valid catalog with canonical profiles + two aliases sharing one canonical worker.
    const std::string valid_json = R"({
      "version": 1,
      "default_model": "m_a",
      "activation": "on_demand",
      "max_queue": 16,
      "load_timeout_s": 30,
      "profiles": [
        {"id": "m_a", "model": "/models/a", "devices": [0], "args": ["--max-seq", "8192", "--kv-quant", "q8_0", "--thinking", "auto"], "env": {"XE_TEST_FLAG": "1"}},
        {"id": "m_a_cool", "alias_of": "m_a", "defaults": {"temperature": 0.1}},
        {"id": "m_a_warm", "alias_of": "m_a", "defaults": {"temperature": 0.9}},
        {"id": "m_b", "model": "/models/b", "devices": [0]},
        {"id": "m_gpu1", "model": "/models/c", "devices": [1]}
      ]
    })";
    assert(parse_router_catalog_json(valid_json, cat, err));
    assert(cat.profiles.size() == 5);
    assert(cat.find("m_a_cool")->canonical_id == "m_a");
    assert(devices_overlap(cat.find("m_a")->devices, cat.find("m_b")->devices));
    assert(!devices_overlap(cat.find("m_a")->devices, cat.find("m_gpu1")->devices));

    // Request rewrites: alias defaults apply only when client omitted field; model rewritten to canonical;
    // router-only `allow_model_switch` stripped; tool arguments key order preserved.
    const JsonVal req1 = JsonParser::parse_document(
        R"({"model":"m_a_cool","allow_model_switch":true,"messages":[],"arguments":{"z":1,"a":2}})",
        false, JsonParser::Order::Arguments);
    const std::string r1_str = apply_profile_request_rewrites(req1, *cat.find("m_a_cool"), "m_a");
    const JsonVal r1 = JsonParser::parse_document(r1_str, false, JsonParser::Order::Arguments);
    assert(r1.at("model").str == "m_a");
    assert(r1.at("temperature").as_double() == 0.1);
    assert(!r1.has("allow_model_switch"));
    assert(r1_str.find("{\"z\":1,\"a\":2}") != std::string::npos);

    const JsonVal req2 = JsonParser::parse(R"({"model":"m_a_cool","temperature":0.5,"messages":[]})");
    const JsonVal r2 = JsonParser::parse(apply_profile_request_rewrites(req2, *cat.find("m_a_cool"), "m_a"));
    assert(r2.at("temperature").as_double() == 0.5);

    // Worker argv builder includes --device, --kernels, and internal --api-key in correct positions.
    const auto argv = build_worker_argv("/usr/bin/xe-serve", *cat.find("m_a"), 19001, "/opt/kernels", "tok123");
    assert(argv[0] == "/usr/bin/xe-serve" && argv[1] == "serve");

    // diff_catalogs detects non-launch metadata edits (defaults/capabilities/preload/idle_timeout_s)
    // while profile_worker_plan_equal remains true for request-only changes.
    RouterCatalog cat_meta;
    const std::string meta_json = R"({
      "version": 1,
      "default_model": "m_a",
      "activation": "on_demand",
      "max_queue": 16,
      "load_timeout_s": 30,
      "profiles": [
        {"id": "m_a", "model": "/models/a", "devices": [0], "args": ["--max-seq", "8192", "--kv-quant", "q8_0", "--thinking", "auto"], "env": {"XE_TEST_FLAG": "1"}, "defaults": {"temperature": 0.3}},
        {"id": "m_a_cool", "alias_of": "m_a", "defaults": {"temperature": 0.2}},
        {"id": "m_a_warm", "alias_of": "m_a", "defaults": {"temperature": 0.9}},
        {"id": "m_b", "model": "/models/b", "devices": [0]},
        {"id": "m_gpu1", "model": "/models/c", "devices": [1]}
      ]
    })";
    assert(parse_router_catalog_json(meta_json, cat_meta, err));
    const CatalogDiff meta_diff = diff_catalogs(cat, cat_meta);
    assert(meta_diff.changed.size() == 2);
    assert(profile_worker_plan_equal(*cat.find("m_a"), *cat_meta.find("m_a")));

    // 2. Fail-closed invalid catalogs & strict worker arg validation.
#if !defined(XE_SERVE_REALTIME)
    assert(!validate_worker_args({"--minicpm-realtime"}, err));
    assert(!validate_worker_args({"--minicpm-voice", "voice"}, err));
    assert(!validate_worker_args({"--minicpm-asr", "nano", "--minicpm-vad", "vad"}, err));
#endif
    assert(!parse_router_catalog_json(R"({"unknown_top": 1, "profiles": [{"id":"a","model":"/m"}]})", cat, err));
    assert(!parse_router_catalog_json(R"({"profiles": [{"id":"a","model":"/m"},{"id":"a","model":"/m2"}]})", cat, err));
    assert(!parse_router_catalog_json(R"({"profiles": [{"id":"a","alias_of":"missing"}]})", cat, err));
    assert(!parse_router_catalog_json(R"({"profiles": [{"id":"a","model":"/m","args":["--port","9000"]}]})", cat, err));
    assert(!parse_router_catalog_json(R"({"profiles": [{"id":"a","model":"/m","args":["--model","/other"]}]})", cat, err));
    assert(!parse_router_catalog_json(R"({"profiles": [{"id":"a","model":"/m","args":["--devices","0,1"]}]})", cat, err));
    assert(!parse_router_catalog_json(R"({"profiles": [{"id":"a","model":"/m","args":["--definitely-bogus"]}]})", cat, err));
    assert(!parse_router_catalog_json(R"({"profiles": [{"id":"a","model":"/m","args":["--max-seq=8192"]}]})", cat, err));
    assert(!parse_router_catalog_json(R"({"profiles": [{"id":"a","model":"/m","args":["--help"]}]})", cat, err));
    assert(!parse_router_catalog_json(R"({"profiles": [{"id":"a","model":"/m","args":["--max-seq"]}]})", cat, err));
    assert(!parse_router_catalog_json(R"({"profiles": [{"id":"a","model":"/m","defaults":{"model":"b"}}]})", cat, err));
    assert(!parse_router_catalog_json(R"({"default_model":"nope","profiles":[{"id":"a","model":"/m"}]})", cat, err));

    std::printf("[PASS] test_catalog_validation_and_rewrites\n");
}

void test_responses_store_isolation() {
    RouterResponsesStore store(4, 3600, 1024 * 1024);
    StoredResponseEntry e;
    e.response_id = "resp_1";
    e.profile_id = "m_a_cool";
    e.canonical_id = "m_a";
    e.model_path = "/models/a";
    e.access_scope = "scope_A";
    JsonVal u; u.type = JsonVal::Object;
    JsonVal r; r.type = JsonVal::String; r.str = "user";
    JsonVal c; c.type = JsonVal::String; c.str = "hello";
    u.obj["role"] = r; u.obj["content"] = c;
    e.transcript.push_back(u);
    store.put(e);

    // Overwriting an existing key must keep size == 1 and not leak duplicate LRU entries.
    store.put(e);
    assert(store.size() == 1 && store.bytes() > 0);

    // Wrong scope -> 404 NotFound.
    assert(store.resolve("resp_1", "", "scope_B").status == ResolveResponseStatus::NotFound);
    // Conflicting model -> 409 ModelMismatch.
    assert(store.resolve("resp_1", "m_b", "scope_A").status == ResolveResponseStatus::ModelMismatch);
    // Valid match (omitted model or matching profile/canonical).
    const auto ok = store.resolve("resp_1", "", "scope_A");
    assert(ok.status == ResolveResponseStatus::Ok && ok.entry.canonical_id == "m_a");

    // Materialization strips previous_response_id and allow_model_switch, prepends prior transcript.
    const JsonVal cont_req = JsonParser::parse(
        R"({"previous_response_id":"resp_1","allow_model_switch":true,"input":"next turn"})");
    const JsonVal mat = RouterResponsesStore::materialize_continuation_body(cont_req, ok.entry);
    assert(!mat.has("previous_response_id"));
    assert(!mat.has("allow_model_switch"));
    assert(mat.at("input").type == JsonVal::Array && mat.at("input").arr.size() == 2);

    // Structured output items (`reasoning`, `function_call`, `custom_tool_call`, `message`) are preserved in order.
    const JsonVal rich_req = JsonParser::parse(R"({"input":"run tool"})");
    const JsonVal rich_resp = JsonParser::parse_document(
        R"({"id":"r_rich","output":[
          {"type":"reasoning","id":"rs1","summary":[{"type":"summary_text","text":"think"}]},
          {"type":"function_call","call_id":"c1","name":"lookup","arguments":"{\"b\":2,\"a\":1}"},
          {"type":"custom_tool_call","call_id":"c2","name":"patch","input":"diff"},
          {"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}
        ]})", false, JsonParser::Order::Arguments);
    const auto next_t = RouterResponsesStore::build_next_transcript({}, rich_req, rich_resp);
    assert(next_t.size() == 5);
    assert(next_t[0].at("type").str == "message" && next_t[0].at("role").str == "user");
    assert(next_t[1].at("type").str == "reasoning");
    assert(next_t[2].at("type").str == "function_call" && next_t[2].at("call_id").str == "c1");
    assert(next_t[3].at("type").str == "custom_tool_call" && next_t[3].at("call_id").str == "c2");
    assert(next_t[4].at("type").str == "message" && next_t[4].at("role").str == "assistant");

    // Byte-capped LRU eviction: small budget evicts least-recently-used entry, and oversized entry is skipped
    // without evicting existing entries.
    auto make_sized = [](const std::string& id, size_t payload_len) {
        StoredResponseEntry x;
        x.response_id = id;
        x.profile_id = "m_a";
        x.canonical_id = "m_a";
        x.access_scope = "s";
        JsonVal msg; msg.type = JsonVal::Object;
        JsonVal txt; txt.type = JsonVal::String; txt.str.assign(payload_len, 'x');
        msg.obj["content"] = txt;
        x.transcript.push_back(std::move(msg));
        return x;
    };
    const size_t one_sz = RouterResponsesStore::estimate_entry_bytes(make_sized("k1", 350));
    RouterResponsesStore small_store(100, 3600, one_sz * 2 + 64);
    small_store.put(make_sized("k1", 350));
    small_store.put(make_sized("k2", 350));
    assert(small_store.size() == 2);
    // Touch k1 so k2 becomes LRU.
    assert(small_store.lookup("k1", "s").status == ResolveResponseStatus::Ok);
    // Adding k3 forces eviction of k2 while keeping k1.
    small_store.put(make_sized("k3", 350));
    assert(small_store.lookup("k1", "s").status == ResolveResponseStatus::Ok);
    assert(small_store.lookup("k2", "s").status == ResolveResponseStatus::NotFound);
    assert(small_store.lookup("k3", "s").status == ResolveResponseStatus::Ok);
    // Oversized entry (> budget) must be ignored without wiping k1/k3.
    small_store.put(make_sized("huge", one_sz * 3));
    assert(small_store.size() == 2);
    assert(small_store.lookup("k1", "s").status == ResolveResponseStatus::Ok);
    assert(small_store.lookup("k3", "s").status == ResolveResponseStatus::Ok);

    std::printf("[PASS] test_responses_store_isolation\n");
}

void test_named_worker_probes() {
    RouterServerConfig cfg;
    cfg.port = 0;
    cfg.api_key = "infer";
    cfg.control_api_key = "control";
    cfg.allow_control = true;
    const std::string auth = "Authorization: Bearer infer", ctrl = "Authorization: Bearer control";
    RouterCatalog cat;
    std::string err;
    // On-demand mode with a default is intentional. Probes must not load it.
    assert(parse_router_catalog_json(R"({"default_model":"a","profiles":[
        {"id":"a","model":"/a"},{"id":"b","model":"/b","devices":[1]},
        {"id":"group/chat","alias_of":"a"},{"id":"a%2","alias_of":"a"},
        {"id":"cold","model":"/cold"}]})", cat, err));
    auto spawner = std::make_unique<MockSpawner>();
    auto* mock = spawner.get();
    RouterServer srv(cfg, std::move(cat), std::move(spawner));
    assert(srv.start(err));
    const int port = srv.bound_port();
    auto probe = [&](const std::string& suffix) {
        return http_call(port, "GET", "/v1/worker/" + suffix, {}, auth);
    };
    assert(http_call(port, "GET", "/health").status == 200);
    assert(http_call(port, "GET", "/v1/worker/health?model=a").status == 401);
    assert(probe("health").status == 400 && probe("health?model=").status == 400);
    assert(probe("metrics?model=a&model=b").status == 400);
    assert(probe("models?model=a&extra=true").status == 400);
    for (const auto* invalid : {"a%", "a%2", "a%ZZ", "a%00", "a%20", "a+b", "a%7F"})
        assert(probe(std::string("health?model=") + invalid).status == 400);
    assert(probe("load?model=a").status == 404);
    assert(probe("models?model=unknown").status == 404);
    assert(probe("capabilities?model=a").status == 409);
    assert(http_call(port, "GET", "/v1/capabilities?model=a", {}, auth).status == 200);
    assert(http_call(port, "POST", "/v1/router/activate", R"({"model":"a"})", ctrl).status == 200);
    assert(http_call(port, "POST", "/v1/router/activate", R"({"model":"b"})", ctrl).status == 200);
    assert(probe("health?model=a").body == R"({"status":"ok"})");
    assert(probe("health?model=a%2").status == 400);
    assert(probe("health?model=a%252").status == 200);
    for (const std::string kind : {"metrics", "models", "capabilities"}) {
        assert(probe(kind + "?model=group%2Fchat").body == R"({"worker":"a"})");
        assert(probe(kind + "?model=b").body == R"({"worker":"b"})");
        assert(probe(kind + "?model=cold").status == 409);
    }
    assert(http_call(port, "GET", "/metrics", {}, auth).body.find("xe_serve_router_") != std::string::npos);
    assert(http_call(port, "GET", "/v1/models", {}, auth).body.find("group/chat") != std::string::npos);
    {
        std::lock_guard<std::mutex> lk(mock->mu);
        assert(mock->start_counts["a"] == 1 && mock->start_counts["b"] == 1);
        assert(!mock->start_counts.count("cold") && mock->stop_counts.empty());
    }
    assert(http_call(port, "POST", "/v1/router/unload", R"({"model":"a"})", ctrl).status == 200);
    assert(probe("health?model=group%2Fchat").status == 409);
    assert(probe("health?model=b").status == 200);
    srv.stop();

    // Explicit mode likewise requires the selector. No implicit routing for
    // model-less inference, even with exactly one worker running.
    assert(parse_router_catalog_json(R"({"activation":"explicit","profiles":[{"id":"a","model":"/a"}]})", cat, err));
    RouterServer explicit_srv(cfg, std::move(cat), std::make_unique<MockSpawner>());
    assert(explicit_srv.start(err));
    const int single = explicit_srv.bound_port();
    assert(http_call(single, "GET", "/v1/worker/health?model=a", {}, auth).status == 409);
    assert(http_call(single, "POST", "/v1/router/activate", R"({"model":"a"})", ctrl).status == 200);
    assert(http_call(single, "GET", "/v1/worker/metrics", {}, auth).status == 400);
    assert(http_call(single, "GET", "/v1/worker/metrics?model=a", {}, auth).status == 200);
    assert(http_call(single, "POST", "/tokenize", R"({"prompt":"test"})", auth).status == 400);
    explicit_srv.stop();
}

void test_router_server_end_to_end() {
    const std::string cat_json = R"({
      "version": 1,
      "activation": "on_demand",
      "max_queue": 8,
      "load_timeout_s": 10,
      "profiles": [
        {"id": "m_a", "model": "/models/a", "devices": [0]},
        {"id": "m_a_cool", "alias_of": "m_a", "defaults": {"temperature": 0.1}},
        {"id": "m_a_warm", "alias_of": "m_a", "defaults": {"temperature": 0.9}},
        {"id": "m_b", "model": "/models/b", "devices": [0]},
        {"id": "m_gpu1", "model": "/models/c", "devices": [1]},
        {"id": "m_broken", "model": "/models/broken", "devices": [2]}
      ]
    })";
    RouterCatalog cat;
    std::string err;
    assert(parse_router_catalog_json(cat_json, cat, err));

    auto spawner_up = std::make_unique<MockSpawner>();
    MockSpawner* spawner = spawner_up.get();
    spawner->fail_start_id = "m_broken";
    spawner->start_delay_ms = 40;

    RouterServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.api_key = "secret_infer";
    cfg.control_api_key = "secret_ctrl";
    cfg.allow_control = true;

    RouterServer srv(cfg, std::move(cat), std::move(spawner_up));
    assert(srv.start(err));
    const int port = srv.bound_port();
    assert(port > 0);
    const std::string auth = "Authorization: Bearer secret_infer";
    const std::string ctrl = "Authorization: Bearer secret_ctrl";

    // 1. Health, UI, models, capabilities, metrics never trigger worker load.
    const auto h = http_call(port, "GET", "/health");
    assert(h.status == 200 && h.body.find("\"ready_profiles\":0") != std::string::npos);
    const auto ui_root = http_call(port, "GET", "/");
    assert(ui_root.status == 200 && ui_root.headers.find("text/html") != std::string::npos &&
           ui_root.body.find("xe-serve chat") != std::string::npos);
    const auto ui_path = http_call(port, "GET", "/ui");
    assert(ui_path.status == 200 && ui_path.body.find("<!DOCTYPE html>") != std::string::npos &&
           ui_path.body.find("modelSelect") != std::string::npos &&
           ui_path.body.find("fetch(\"/v1/models\", { headers })") != std::string::npos);

    // /metrics and /v1/sessions/*/branches require API key when --api-key is configured.
    assert(http_call(port, "GET", "/metrics").status == 401);
    const auto met0 = http_call(port, "GET", "/metrics", {}, auth);
    assert(met0.status == 200 && met0.headers.find("text/plain") != std::string::npos &&
           met0.body.find("xe_serve_router_catalog_revision") != std::string::npos);
    assert(http_call(port, "POST", "/v1/sessions/s1/branches", "{}").status == 401);
    assert(http_call(port, "POST", "/v1/sessions/s1/branches", "{}", auth).status == 501);

    const auto m = http_call(port, "GET", "/v1/models", {}, auth);
    assert(m.status == 200 && m.body.find("\"m_a_cool\"") != std::string::npos);
    const auto cap = http_call(port, "GET", "/v1/capabilities?model=m_a_cool", {}, auth);
    assert(cap.status == 200 && cap.body.find("\"canonical_id\":\"m_a\"") != std::string::npos);
    assert(http_call(port, "GET", "/v1/capabilities?model=nope", {}, auth).status == 404);
    assert(http_call(port, "GET", "/v1/models").status == 401);
    assert(http_call(port, "POST", "/v1/chat/completions", "{}", auth).status == 400);
    assert(http_call(port, "POST", "/v1/chat/completions", R"({"model":"nope"})", auth).status == 404);

    // 2. Single-flight deduplication: 4 concurrent requests to unloaded m_a spawn m_a ONCE.
    std::vector<std::thread> racers;
    std::atomic<int> ok_count{0};
    for (int i = 0; i < 4; ++i) {
        racers.emplace_back([&]() {
            const auto rep = http_call(port, "POST", "/v1/chat/completions", R"({"model":"m_a"})", auth);
            if (rep.status == 200 && rep.body.find("\"worker\":\"m_a\"") != std::string::npos) {
                ++ok_count;
            }
        });
    }
    for (auto& t : racers) t.join();
    assert(ok_count.load() == 4);
    {
        std::lock_guard<std::mutex> lk(spawner->mu);
        assert(spawner->start_counts["m_a"] == 1);
    }

    // 2b. Tokenizer & Anthropic count_tokens endpoints route to the active profile.
    const auto tok1 = http_call(port, "POST", "/v1/tokenize", R"({"model":"m_a","content":"hi"})", auth);
    assert(tok1.status == 200 && tok1.body.find("\"worker\":\"m_a\"") != std::string::npos);
    const auto tok2 = http_call(port, "POST", "/tokenize", R"({"model":"m_a","content":"hi"})", auth);
    assert(tok2.status == 200 && tok2.body.find("\"tokens\"") != std::string::npos);
    const auto det1 = http_call(port, "POST", "/v1/detokenize", R"({"model":"m_a","tokens":[1,2]})", auth);
    assert(det1.status == 200 && det1.body.find("\"text\":\"hello\"") != std::string::npos);
    const auto det2 = http_call(port, "POST", "/detokenize", R"({"model":"m_a","tokens":[1,2]})", auth);
    assert(det2.status == 200);
    const auto cnt = http_call(port, "POST", "/v1/messages/count_tokens", R"({"model":"m_a","messages":[]})", auth);
    assert(cnt.status == 200 && cnt.body.find("\"input_tokens\":42") != std::string::npos);
    // Wrong key on /v1/messages/count_tokens uses Anthropic error envelope.
    const auto cnt_401 = http_call(port, "POST", "/v1/messages/count_tokens", R"({"model":"m_a"})");
    assert(cnt_401.status == 401 && cnt_401.body.find("\"type\":\"error\"") != std::string::npos);

    // 3. Two aliases share the same loaded worker without reloading and apply distinct defaults.
    const auto r_cool = http_call(port, "POST", "/v1/chat/completions", R"({"model":"m_a_cool"})", auth);
    const auto r_warm = http_call(port, "POST", "/v1/chat/completions", R"({"model":"m_a_warm"})", auth);
    assert(r_cool.status == 200 && r_cool.body.find("\"temperature\":0.10") != std::string::npos);
    assert(r_warm.status == 200 && r_warm.body.find("\"temperature\":0.90") != std::string::npos);
    {
        std::lock_guard<std::mutex> lk(spawner->mu);
        assert(spawner->start_counts["m_a"] == 1);
    }

    // 4. SSE streaming proxy.
    const auto sse = http_call(port, "POST", "/v1/chat/completions", R"({"model":"m_a","stream":true})", auth);
    assert(sse.status == 200 && sse.body.find("data: [DONE]") != std::string::npos);

    // 5. Create stored Response (`store: true`) on m_a, then evict m_a by loading m_b on same GPU [0].
    const auto resp1 = http_call(port, "POST", "/v1/responses",
                                 R"({"model":"m_a","input":"first turn","store":true})", auth);
    assert(resp1.status == 200);
    const std::string rid1 = JsonParser::parse(resp1.body).at("id").str;

    const auto rb = http_call(port, "POST", "/v1/chat/completions", R"({"model":"m_b"})", auth);
    assert(rb.status == 200 && rb.body.find("\"worker\":\"m_b\"") != std::string::npos);
    // m_a was evicted, m_b is ready.
    const auto st1 = http_call(port, "GET", "/v1/router/status", {}, ctrl);
    assert(st1.status == 200 && st1.body.find("\"id\":\"m_a\",\"phase\":\"stopped\"") != std::string::npos);
    assert(st1.body.find("\"stored_response_bytes\":") != std::string::npos);

    // 6. Dedicated multi-GPU concurrency: loading m_gpu1 on GPU [1] keeps m_b on GPU [0] ready!
    const auto rg1 = http_call(port, "POST", "/v1/chat/completions", R"({"model":"m_gpu1"})", auth);
    assert(rg1.status == 200 && rg1.body.find("\"worker\":\"m_gpu1\"") != std::string::npos);
    const auto h2 = http_call(port, "GET", "/health");
    assert(h2.status == 200 && h2.body.find("\"ready_profiles\":2") != std::string::npos);

    // 7. Continue previous_response_id after m_a was evicted -> router reloads m_a & replays transcript!
    const auto bad_cont = http_call(port, "POST", "/v1/responses",
                                    "{\"previous_response_id\":" + json_escape(rid1) +
                                    ",\"model\":\"m_b\",\"input\":\"conflict\"}", auth);
    assert(bad_cont.status == 409);
    const auto miss_cont = http_call(port, "POST", "/v1/responses",
                                     R"({"previous_response_id":"resp_nonexistent","input":"hi"})", auth);
    assert(miss_cont.status == 404);
    const auto ok_cont = http_call(port, "POST", "/v1/responses",
                                   "{\"previous_response_id\":" + json_escape(rid1) +
                                   ",\"input\":\"second turn\"}", auth);
    assert(ok_cont.status == 200);
    const JsonVal ok_cont_j = JsonParser::parse(ok_cont.body);
    assert(ok_cont_j.at("model").str == "m_a");
    // Prior user + prior assistant + new user = 3 materialized input items!
    assert(ok_cont_j.at("input_items").as_int() == 3);

    // 8. Load failure returns 503 without harming other ready workers.
    const auto broken = http_call(port, "POST", "/v1/chat/completions", R"({"model":"m_broken"})", auth);
    assert(broken.status == 503);
    assert(http_call(port, "POST", "/v1/chat/completions", R"({"model":"m_gpu1"})", auth).status == 200);

    // 9. Controller validate & reload: invalid reload leaves old catalog intact; valid reload bumps revision.
    assert(http_call(port, "GET", "/v1/router/status", {}, auth).status == 401); // wrong key (infer != ctrl)
    assert(http_call(port, "POST", "/v1/router/reload", R"({"bad_key":1})", ctrl).status == 400);
    const auto val = http_call(port, "POST", "/v1/router/validate",
                               R"({"profiles":[{"id":"m_a","model":"/models/a","devices":[0]},{"id":"m_new","model":"/models/n","devices":[3]}]})",
                               ctrl);
    assert(val.status == 200 && val.body.find("\"applied\":false") != std::string::npos);
    const auto rel = http_call(port, "POST", "/v1/router/reload",
                               R"({"profiles":[{"id":"m_a","model":"/models/a","devices":[0]},{"id":"m_b","model":"/models/b","devices":[0]},{"id":"m_gpu1","model":"/models/c","devices":[1]},{"id":"m_new","model":"/models/n","devices":[3]}]})",
                               ctrl);
    assert(rel.status == 200 && rel.body.find("\"applied\":true") != std::string::npos);
    assert(http_call(port, "GET", "/v1/models", {}, auth).body.find("\"m_new\"") != std::string::npos);

    // 10. Activate & unload idempotency + unconfirmed device release returns 503.
    assert(http_call(port, "POST", "/v1/router/unload", R"({"model":"m_a"})", ctrl).status == 200);
    assert(http_call(port, "POST", "/v1/router/unload", R"({"model":"m_a"})", ctrl).status == 200); // idempotent
    assert(http_call(port, "POST", "/v1/router/activate", R"({"model":"m_a"})", ctrl).status == 200);
    {
        std::lock_guard<std::mutex> lk(spawner->mu);
        spawner->fail_stop_id = "m_a";
    }
    const auto unconf = http_call(port, "POST", "/v1/chat/completions", R"({"model":"m_b"})", auth);
    assert(unconf.status == 503 && unconf.body.find("device_release_unconfirmed") != std::string::npos);
    {
        std::lock_guard<std::mutex> lk(spawner->mu);
        spawner->fail_stop_id.clear();
    }

    // Metrics reflect live traffic and evictions.
    const auto met1 = http_call(port, "GET", "/metrics", {}, auth);
    assert(met1.status == 200 && met1.body.find("xe_serve_router_evictions_total ") != std::string::npos &&
           met1.body.find("xe_serve_router_worker_phase{profile=\"m_gpu1\",phase=\"ready\"} 1") != std::string::npos);

    // 11. Strict HTTP/1.1 body framing: malformed chunk sizes/lengths/conflicts return 4xx and keep the
    // router process alive instead of stranding or aborting on a size_t wrap in the chunked decoder.
    {
        const std::string head = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
        auto status = [&](const std::string& headers, const std::string& body) {
            return http_status_of(raw_http_exchange(port, head + headers + "\r\n" + body));
        };
        assert(status("Transfer-Encoding: chunked\r\n", "0\r\n\r\n") == 200);
        assert(status("Transfer-Encoding: chunked\r\n", "1;a=b\r\nA\r\n0\r\n\r\n") == 200);
        // Old parser: 1 + SIZE_MAX wrapped past the body cap, chunk_sz + 2 wrapped to 1, and append(SIZE_MAX)
        // threw std::length_error uncaught in a detached connection thread (process abort).
        assert(status("Transfer-Encoding: chunked\r\n", "1\r\nA\r\nffffffffffffffff\r\nX") == 413);
        assert(status("Transfer-Encoding: chunked\r\n", "1\r\nA\r\n-1\r\nX") == 400);
        assert(status("Transfer-Encoding: chunked\r\n", "1\r\nAQQ\r\n0\r\n\r\n") == 400);
        assert(status("Transfer-Encoding: chunked\r\n", "1\r\nAXX0\r\n\r\n") == 400);
        assert(status("Transfer-Encoding: chunked\r\nContent-Length: 1\r\n", "0\r\n\r\n") == 400);
        assert(status("Transfer-Encoding: xchunked\r\n", "0\r\n\r\n") == 400);
        assert(status("Content-Length: 1abc\r\n", "X") == 400);
        assert(status("Content-Length: 1\r\nContent-Length: 1\r\n", "X") == 400);
        assert(http_call(port, "GET", "/health").status == 200);
    }

    srv.stop();
    std::printf("[PASS] test_router_server_end_to_end\n");
}

void test_queue_limit_429() {
    const std::string cat_json = R"({
      "version": 1,
      "max_queue": 1,
      "load_timeout_s": 10,
      "profiles": [{"id": "slow", "model": "/models/slow", "devices": [0]}]
    })";
    RouterCatalog cat;
    std::string err;
    assert(parse_router_catalog_json(cat_json, cat, err));

    auto spawner_up = std::make_unique<MockSpawner>();
    spawner_up->start_delay_ms = 250;

    RouterServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;

    RouterServer srv(cfg, std::move(cat), std::move(spawner_up));
    assert(srv.start(err));
    const int port = srv.bound_port();

    int st1 = 0, st2 = 0;
    std::thread t1([&]() { st1 = http_call(port, "POST", "/v1/chat/completions", R"({"model":"slow"})").status; });
    {
        std::mutex dm;
        std::condition_variable dcv;
        std::unique_lock<std::mutex> lk(dm);
        dcv.wait_for(lk, std::chrono::milliseconds(40));
    }
    st2 = http_call(port, "POST", "/v1/chat/completions", R"({"model":"slow"})").status;
    t1.join();
    assert(st1 == 200);
    assert(st2 == 429);

    srv.stop();
    std::printf("[PASS] test_queue_limit_429\n");
}

void test_router_credentials() {
    constexpr const char* var = "XE_ROUTER_CONTROL_API_KEY";
    constexpr const char* primary = "XE_API_KEY";
    constexpr const char* legacy = "XE_SERVE_API_KEY";
    auto parse = [](std::vector<std::string> args, bool valid,
                    const char* expected_control = "", const char* expected_inference = "") {
        args.insert(args.begin(), "--profiles=test.json");
        std::vector<char*> argv;
        for (auto& s : args) argv.push_back(s.data());
        RouterServerConfig cfg;
        std::string error;
        assert(parse_router_args(static_cast<int>(argv.size()), argv.data(), cfg, error) == (valid ? 0 : 2));
        if (valid) {
            assert(cfg.control_api_key == expected_control);
            assert(cfg.api_key == expected_inference);
        } else {
            assert(!error.empty() && error.find("test-value") == std::string::npos);
        }
        return cfg;
    };
    for (auto name : {var, primary, legacy}) assert(::unsetenv(name) == 0);
    parse({}, true);
    for (auto name : {var, primary, legacy}) {
        for (const char* bad : {"", "test-value ", "\ttest-value", "test-value\n", "test-value\x7f"}) {
            assert(::setenv(name, bad, 1) == 0);
            parse({}, false);
        }
        assert(::unsetenv(name) == 0);
    }
    assert(::setenv(legacy, "legacy", 1) == 0);
    parse({}, true, "", "legacy");
    assert(::setenv(primary, "", 1) == 0);
    parse({}, false);  // Never fall through to legacy on an empty primary.
    parse({"--api-key", "override"}, true, "", "override");
    assert(::setenv(primary, "infer", 1) == 0);
    assert(::setenv(legacy, "", 1) == 0);
    parse({}, true, "", "infer");  // An unselected source is ignored.
    assert(::setenv(var, "", 1) == 0);
    parse({}, false);  // An empty controller key cannot fall back to inference.
    parse({"--control-api-key", "override"}, true, "override", "infer");
    assert(::setenv(var, "test-value", 1) == 0);
    assert(!parse({}, true, "test-value", "infer").allow_control);
    parse({"--control-api-key=ctrl", "--api-key=cli"}, true, "ctrl", "cli");
    for (const auto& flag : {std::string("--api-key"), std::string("--control-api-key")}) {
        parse({flag + "="}, false);
        parse({flag, "test-value "}, false);
        parse({flag}, false);
    }
    auto cfg = parse({"--allow-control"}, true, "test-value", "infer");

    // Re-exec this test as a short-lived real worker. It exits before
    // readiness and reports only the result of its credential checks.
    assert(::unsetenv("ROUTER_TEST_EXTRA") == 0);
    cfg.xe_serve_exe = "/proc/self/exe";
    auto spawner = make_process_worker_spawner();
    ProfileSpec spec;
    spec.id = "env-test";
    spec.devices = {0};
    for (const char* inherited : {"test-value", ""}) {
        for (auto name : {var, primary, legacy}) assert(::setenv(name, inherited, 1) == 0);
        for (bool with_overrides : {false, true}) {
            // A dedicated pipe avoids depending on asynchronous worker log collection.
            int report[2];
            assert(::pipe(report) == 0);
            spec.model = "env-check:" + std::to_string(report[1]);
            spec.env.clear();
            if (with_overrides) {
                spec.env = {{var, "override"}, {primary, "a"}, {legacy, "b"}, {"ROUTER_TEST_EXTRA", "keep"}};
            }
            WorkerHandle child;
            std::string error;
            const std::atomic<bool> cancel{false};
            assert(!spawner->start(spec, cfg, 3000, cancel, child, error));
            ::close(report[1]);
            char result = 0;
            assert(::read(report[0], &result, 1) == 1);
            ::close(report[0]);
            assert(result == (with_overrides ? '1' : '0'));
        }
    }
    const auto block = xe_win_merge_env_block({{"xe_router_control_api_key", "test-value"}, {"Xe_Api_Key", "a"}},
                                              {{var, "override"}, {"xe_serve_api_key", "b"}, {"OTHER", "keep"}},
                                              {primary, legacy, var});
    assert(block == std::string("OTHER=keep\0\0", 12));
    assert(xe_win_merge_env_block({{var, ""}}, {{legacy, ""}}, {primary, legacy, var}) == std::string(2, '\0'));
    for (auto name : {var, primary, legacy}) {
        assert(std::getenv(name) && std::getenv(name)[0] == '\0');
        assert(::unsetenv(name) == 0);
    }
    cfg.port = 0;
    RouterCatalog cat;
    std::string err;
    assert(parse_router_catalog_json(R"({"profiles":[{"id":"a","model":"/a"}]})", cat, err));
    RouterServer srv(cfg, std::move(cat), std::make_unique<MockSpawner>());
    assert(srv.start(err));
    const auto port = srv.bound_port();
    assert(http_call(port, "GET", "/v1/router/status").status == 401);
    assert(http_call(port, "GET", "/v1/router/status", {}, "Authorization: Bearer infer").status == 401);
    assert(http_call(port, "GET", "/v1/router/status", {}, "Authorization: Bearer test-value").status == 200);
    assert(http_call(port, "GET", "/v1/models").status == 401);
    assert(http_call(port, "GET", "/v1/models", {}, "Authorization: Bearer test-value").status == 401);
    assert(http_call(port, "GET", "/v1/models", {}, "x-api-key: infer").status == 200);
    srv.stop();

    // Without a separate controller credential the existing fallback applies.
    cfg.control_api_key.clear();
    RouterCatalog fallback;
    assert(parse_router_catalog_json(R"({"profiles":[{"id":"a","model":"/a"}]})", fallback, err));
    RouterServer shared(cfg, std::move(fallback), std::make_unique<MockSpawner>());
    assert(shared.start(err));
    assert(http_call(shared.bound_port(), "GET", "/v1/router/status").status == 401);
    assert(http_call(shared.bound_port(), "GET", "/v1/router/status", {}, "Authorization: Bearer infer").status == 200);
    shared.stop();
}

void test_router_e2e_regressions() {
    // 1. CLI `--flag=value` parsing + `--response-history-mb` + `--cors-origin` forwarding into worker argv.
    {
        std::vector<std::string> arg_storage = {
            "--profiles=/tmp/demo.json",
            "--port=8099",
            "--cors-origin=https://app.local",
            "--idle-timeout-s=45",
            "--load-timeout-s=90",
            "--max-queue=12",
            "--response-history-mb=64",
            "--default-model=m_a",
            "--allow-control"
        };
        std::vector<char*> argv;
        for (auto& s : arg_storage) argv.push_back(s.data());
        RouterServerConfig parsed;
        std::string perr;
        assert(parse_router_args(static_cast<int>(argv.size()), argv.data(), parsed, perr) == 0);
        assert(parsed.profiles_path == "/tmp/demo.json");
        assert(parsed.port == 8099);
        assert(parsed.cors_origin == "https://app.local");
        assert(parsed.idle_timeout_s_override == 45);
        assert(parsed.load_timeout_s_override == 90);
        assert(parsed.max_queue_override == 12);
        assert(parsed.max_stored_response_bytes == 64ull * 1024ull * 1024ull);
        assert(parsed.default_model_override == "m_a");
        assert(parsed.allow_control);

        ProfileSpec ps;
        ps.id = "m_a";
        ps.model = "/models/a";
        ps.devices = {0};
        const auto wargv = build_worker_argv("/bin/xe-serve", ps, 12345, "/kernels", "key1", "https://app.local");
        bool found_cors = false;
        bool found_kernels = false;
        bool found_key = false;
        for (size_t i = 0; i + 1 < wargv.size(); ++i) {
            if (wargv[i] == "--cors-origin" && wargv[i + 1] == "https://app.local") found_cors = true;
            if (wargv[i] == "--kernels" && wargv[i + 1] == "/kernels") found_kernels = true;
            if (wargv[i] == "--api-key" && wargv[i + 1] == "key1") found_key = true;
        }
        assert(found_cors && found_kernels && found_key);
    }

    // 2. Write a temp profiles file to test `POST /v1/router/reload` with `{}` body, worker removal & spec update.
    const std::string tmp_path = "/tmp/xe_router_regression_" + std::to_string(::getpid()) + ".json";
    auto write_file = [&](const std::string& content) {
        FILE* f = std::fopen(tmp_path.c_str(), "wb");
        assert(f != nullptr);
        assert(std::fwrite(content.data(), 1, content.size(), f) == content.size());
        std::fclose(f);
    };
    const std::string cat_v1 = R"({
      "version": 1,
      "activation": "on_demand",
      "max_queue": 8,
      "profiles": [
        {"id": "m_a", "model": "/models/a_v1", "devices": [0]},
        {"id": "m_alias", "alias_of": "m_a"},
        {"id": "m_b", "model": "/models/b", "devices": [1]}
      ]
    })";
    write_file(cat_v1);

    RouterCatalog cat;
    std::string err;
    assert(load_router_catalog_file(tmp_path, cat, err, 1));

    auto spawner_up = std::make_unique<MockSpawner>();
    MockSpawner* spawner = spawner_up.get();

    RouterServerConfig cfg;
    cfg.profiles_path = tmp_path;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.cors_origin = "*";
    cfg.allow_control = true;
    cfg.max_queue_override = 16;

    RouterServer srv(cfg, std::move(cat), std::move(spawner_up));
    assert(srv.start(err));
    const int port = srv.bound_port();
    assert(port > 0);

    // 3. `GET /v1/models` includes `created`, and `GET /v1/models/<id>` works for canonical & alias.
    const auto list_r = http_call(port, "GET", "/v1/models");
    assert(list_r.status == 200);
    assert(list_r.body.find("\"created\":") != std::string::npos);
    assert(list_r.headers.find("Access-Control-Allow-Origin: *") != std::string::npos);

    const auto one_r = http_call(port, "GET", "/v1/models/m_a");
    assert(one_r.status == 200 && one_r.body.find("\"id\":\"m_a\"") != std::string::npos &&
           one_r.body.find("\"created\":") != std::string::npos);
    const auto alias_r = http_call(port, "GET", "/v1/models/m_alias");
    assert(alias_r.status == 200 && alias_r.body.find("\"canonical_id\":\"m_a\"") != std::string::npos);
    assert(http_call(port, "GET", "/v1/models/does_not_exist").status == 404);

    // 4. CORS preflight allows Anthropic & OpenAI SDK headers and echoes safe stainless headers.
    const auto opt_def = http_call(port, "OPTIONS", "/v1/messages");
    assert(opt_def.status == 204);
    assert(opt_def.headers.find("anthropic-version") != std::string::npos);
    const auto opt_echo = http_call(port, "OPTIONS", "/v1/chat/completions", {},
                                    "Access-Control-Request-Headers: authorization, content-type, x-stainless-os");
    assert(opt_echo.status == 204);
    assert(opt_echo.headers.find("x-stainless-os") != std::string::npos);

    // 5. Streaming `/v1/responses` (`stream: true`, `store: true`) captures `response.completed` so Turn-2
    //    `previous_response_id` succeeds even after worker unload/eviction!
    const auto s1 = http_call(port, "POST", "/v1/responses",
                              R"({"model":"m_a","input":"turn 1 stream","stream":true,"store":true})");
    assert(s1.status == 200);
    assert(s1.body.find("event: response.completed") != std::string::npos);
    const size_t id_pos = s1.body.find("\"id\":\"resp_m_a_");
    assert(id_pos != std::string::npos);
    const size_t id_start = id_pos + 6;
    const size_t id_end = s1.body.find('"', id_start);
    const std::string stream_rid = s1.body.substr(id_start, id_end - id_start);

    // Unload m_a, then continue using the streamed response ID -> must reload m_a and materialize 3 items!
    assert(http_call(port, "POST", "/v1/router/unload", R"({"model":"m_a"})").status == 200);
    const auto s2 = http_call(port, "POST", "/v1/responses",
                              "{\"previous_response_id\":" + json_escape(stream_rid) +
                              ",\"input\":\"turn 2 after stream\"}");
    assert(s2.status == 200);
    const JsonVal s2j = JsonParser::parse(s2.body);
    assert(s2j.at("model").str == "m_a");
    assert(s2j.at("input_items").as_int() == 3);

    // 6. Start m_b, then reload with `{}` from updated file that removes m_b and changes m_a's model_path.
    assert(http_call(port, "POST", "/v1/chat/completions", R"({"model":"m_b"})").status == 200);
    const std::string cat_v2 = R"({
      "version": 1,
      "activation": "on_demand",
      "max_queue": 4,
      "profiles": [
        {"id": "m_a", "model": "/models/a_v2", "devices": [0]}
      ]
    })";
    write_file(cat_v2);
    const auto rel_empty = http_call(port, "POST", "/v1/router/reload", "{}");
    assert(rel_empty.status == 200 && rel_empty.body.find("\"applied\":true") != std::string::npos);
    // m_b must be stopped & erased from status; m_a must be unloaded so next request spawns fresh v2;
    // max_queue_override (16) must survive reload!
    const auto st_after = http_call(port, "GET", "/v1/router/status");
    assert(st_after.status == 200);
    assert(st_after.body.find("\"id\":\"m_b\"") == std::string::npos);
    assert(st_after.body.find("\"id\":\"m_a\",\"phase\":\"stopped\"") != std::string::npos);
    assert(st_after.body.find("\"max_queue\":16") != std::string::npos);

    int m_a_starts_before = 0;
    {
        std::lock_guard<std::mutex> lk(spawner->mu);
        m_a_starts_before = spawner->start_counts["m_a"];
    }
    assert(http_call(port, "POST", "/v1/chat/completions", R"({"model":"m_a"})").status == 200);
    {
        std::lock_guard<std::mutex> lk(spawner->mu);
        assert(spawner->start_counts["m_a"] == m_a_starts_before + 1);
    }

    // 7. Open an idle TCP client that never sends bytes and verify `srv.stop()` finishes promptly (< 1.5s).
    const int idle_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    assert(idle_fd >= 0);
    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_port = htons(static_cast<uint16_t>(port));
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    assert(::connect(idle_fd, reinterpret_cast<sockaddr*>(&sa), sizeof(sa)) == 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    const auto t_stop0 = std::chrono::steady_clock::now();
    srv.stop();
    const auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - t_stop0).count();
    ::close(idle_fd);
    std::remove(tmp_path.c_str());
    assert(stop_ms < 1500);
    std::printf("[PASS] test_router_e2e_regressions (stop_with_idle_client=%lld ms)\n",
                static_cast<long long>(stop_ms));
}

// Reproduces Issue #525 Bug 1: competing switches on the same GPU while a third model is actively
// streaming must serialize cleanly without deadlocking, and client disconnect during drain must
// restore the victim to Ready without evicting it.
void test_competing_switch_no_deadlock_and_drain_cancel() {
    const std::string cat_json = R"({
      "version": 1,
      "activation": "on_demand",
      "max_queue": 16,
      "load_timeout_s": 10,
      "profiles": [
        {"id": "muse", "model": "/models/muse", "devices": [0]},
        {"id": "nemo", "model": "/models/nemo", "devices": [0]},
        {"id": "qwen4", "model": "/models/qwen4", "devices": [0]}
      ]
    })";
    RouterCatalog cat;
    std::string err;
    assert(parse_router_catalog_json(cat_json, cat, err));

    auto spawner_up = std::make_unique<MockSpawner>();
    MockSpawner* spawner = spawner_up.get();
    spawner->start_delay_ms = 35;

    RouterServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.allow_control = true;

    RouterServer srv(cfg, std::move(cat), std::move(spawner_up));
    assert(srv.start(err));
    const int port = srv.bound_port();

    // Warm up `muse`.
    assert(http_call(port, "POST", "/v1/chat/completions", R"({"model":"muse"})").status == 200);

    // Part A: Client disconnect during drain restores `muse` from Draining -> Ready without evicting.
    HttpReply slow_muse_a;
    std::thread t_muse_a([&]() {
        slow_muse_a = http_call(port, "POST", "/v1/chat/completions",
                                R"({"model":"muse","slow_ms":300})");
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    // Send a raw request for `nemo` and abort the client socket while `muse` is draining.
    {
        const int cfd = ::socket(AF_INET, SOCK_STREAM, 0);
        assert(cfd >= 0);
        sockaddr_in sa{};
        sa.sin_family = AF_INET;
        sa.sin_port = htons(static_cast<uint16_t>(port));
        sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        assert(::connect(cfd, reinterpret_cast<sockaddr*>(&sa), sizeof(sa)) == 0);
        const std::string body = R"({"model":"nemo"})";
        const std::string req =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
            "Content-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
        assert(::send(cfd, req.data(), req.size(), 0) == static_cast<ssize_t>(req.size()));
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        ::close(cfd);
    }
    t_muse_a.join();
    assert(slow_muse_a.status == 200);
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    {
        const auto st = http_call(port, "GET", "/v1/router/status");
        assert(st.status == 200);
        assert(st.body.find("\"id\":\"muse\",\"phase\":\"ready\"") != std::string::npos);
        assert(st.body.find("\"queue_depth\":0") != std::string::npos);
        std::lock_guard<std::mutex> lk(spawner->mu);
        assert(spawner->start_counts["nemo"] == 0);
    }

    // Part B: Competing switches (`nemo` + 2x `qwen4`) while `muse` is actively running must all return 200.
    HttpReply rep_muse, rep_nemo, rep_q1, rep_q2;
    std::thread tm([&]() {
        rep_muse = http_call(port, "POST", "/v1/chat/completions", R"({"model":"muse","slow_ms":220})");
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    std::thread tn([&]() {
        rep_nemo = http_call(port, "POST", "/v1/chat/completions", R"({"model":"nemo"})");
    });
    std::thread tq1([&]() {
        rep_q1 = http_call(port, "POST", "/v1/chat/completions", R"({"model":"qwen4"})");
    });
    std::thread tq2([&]() {
        rep_q2 = http_call(port, "POST", "/v1/chat/completions", R"({"model":"qwen4"})");
    });

    tm.join();
    tn.join();
    tq1.join();
    tq2.join();

    assert(rep_muse.status == 200 && rep_muse.body.find("\"worker\":\"muse\"") != std::string::npos);
    assert(rep_nemo.status == 200 && rep_nemo.body.find("\"worker\":\"nemo\"") != std::string::npos);
    assert(rep_q1.status == 200 && rep_q1.body.find("\"worker\":\"qwen4\"") != std::string::npos);
    assert(rep_q2.status == 200 && rep_q2.body.find("\"worker\":\"qwen4\"") != std::string::npos);
    {
        const auto st = http_call(port, "GET", "/v1/router/status");
        assert(st.status == 200 && st.body.find("\"queue_depth\":0") != std::string::npos);
    }

    srv.stop();
    std::printf("[PASS] test_competing_switch_no_deadlock_and_drain_cancel\n");
}

// Reproduces Issue #525 Bug 2 + store:false default parity + chunked/compact SSE capture +
// alias repointing protection + explicit `allow_model_switch: true`.
void test_responses_tool_calls_store_default_and_model_switch() {
    const std::string cat_json = R"({
      "version": 1,
      "activation": "on_demand",
      "max_queue": 8,
      "load_timeout_s": 10,
      "profiles": [
        {"id": "m_a", "model": "/models/a", "devices": [0]},
        {"id": "chat", "alias_of": "m_a"},
        {"id": "m_b", "model": "/models/b", "devices": [0]}
      ]
    })";
    RouterCatalog cat;
    std::string err;
    assert(parse_router_catalog_json(cat_json, cat, err));

    auto spawner_up = std::make_unique<MockSpawner>();
    RouterServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.allow_control = true;

    RouterServer srv(cfg, std::move(cat), std::move(spawner_up));
    assert(srv.start(err));
    const int port = srv.bound_port();

    // 1. Default `store` is false (matching native xe-serve): omitted or `store: false` must NOT persist.
    const auto nostore1 = http_call(port, "POST", "/v1/responses",
                                     R"({"model":"m_a","input":"ephemeral"})");
    assert(nostore1.status == 200);
    const std::string no_rid1 = JsonParser::parse(nostore1.body).at("id").str;
    assert(http_call(port, "POST", "/v1/responses",
                     "{\"previous_response_id\":" + json_escape(no_rid1) + ",\"input\":\"next\"}").status == 404);

    const auto nostore2 = http_call(port, "POST", "/v1/responses",
                                     R"({"model":"m_a","input":"ephemeral2","store":false})");
    assert(nostore2.status == 200);
    const std::string no_rid2 = JsonParser::parse(nostore2.body).at("id").str;
    assert(http_call(port, "POST", "/v1/responses",
                     "{\"previous_response_id\":" + json_escape(no_rid2) + ",\"input\":\"next\"}").status == 404);

    // Validation errors -> 400.
    assert(http_call(port, "POST", "/v1/responses", R"({"model":"m_a","input":"x","store":"yes"})").status == 400);
    assert(http_call(port, "POST", "/v1/responses", R"({"model":"m_a","input":"x","allow_model_switch":1})").status == 400);
    assert(http_call(port, "POST", "/v1/responses", R"({"model":"m_a","input":"x","previous_response_id":123})").status == 400);

    // 2. Non-streaming structured tool-call + reasoning + custom_tool_call survival across eviction.
    const auto r1 = http_call(port, "POST", "/v1/responses",
                              R"({"model":"chat","input":"check weather","rich_output":true,"store":true})");
    assert(r1.status == 200);
    const std::string rid1 = JsonParser::parse(r1.body).at("id").str;

    // `allow_model_switch: true` without explicit `model` -> 400.
    assert(http_call(port, "POST", "/v1/responses",
                     "{\"previous_response_id\":" + json_escape(rid1) +
                     ",\"allow_model_switch\":true,\"input\":\"x\"}").status == 400);

    // Evict m_a by loading m_b.
    assert(http_call(port, "POST", "/v1/chat/completions", R"({"model":"m_b"})").status == 200);

    // Continue with function_call_output on m_a -> reloads m_a and replays all 5 prior items + new item = 6 items.
    const auto r2 = http_call(
        port, "POST", "/v1/responses",
        "{\"previous_response_id\":" + json_escape(rid1) +
            ",\"input\":[{\"type\":\"function_call_output\",\"call_id\":\"call_42\",\"output\":\"22C\"}]}");
    assert(r2.status == 200);
    const JsonVal r2j = JsonParser::parse_document(r2.body, false, JsonParser::Order::Arguments);
    assert(r2j.at("model").str == "m_a");
    assert(r2j.at("input_items").as_int() == 6);
    const auto& rec = r2j.at("received_input").arr;
    assert(rec.size() == 6);
    assert(rec[0].at("type").str == "message" && rec[0].at("role").str == "user");
    assert(rec[1].at("type").str == "reasoning");
    assert(rec[2].at("type").str == "function_call" && rec[2].at("call_id").str == "call_42");
    assert(rec[2].at("arguments").str == "{\"z\":1,\"a\":2}");
    assert(rec[3].at("type").str == "custom_tool_call" && rec[3].at("call_id").str == "custom_7");
    assert(rec[4].at("type").str == "message" && rec[4].at("role").str == "assistant");
    assert(rec[5].at("type").str == "function_call_output" && rec[5].at("call_id").str == "call_42");

    // 3. Chunked + compact SSE (`data:{...}` without space) structured capture survives eviction.
    const auto rsse = http_call(
        port, "POST", "/v1/responses",
        R"({"model":"m_a","input":"streamed tool","rich_output":true,"stream":true,"compact_sse":true,"chunked_resp":true,"store":true})");
    assert(rsse.status == 200);
    const size_t p_id = rsse.body.find("\"id\":\"resp_m_a_");
    assert(p_id != std::string::npos);
    const std::string sse_rid = rsse.body.substr(p_id + 6, rsse.body.find('"', p_id + 6) - (p_id + 6));
    assert(http_call(port, "POST", "/v1/router/unload", R"({"model":"m_a"})").status == 200);
    const auto rsse_cont = http_call(port, "POST", "/v1/responses",
                                     "{\"previous_response_id\":" + json_escape(sse_rid) +
                                     ",\"input\":\"follow up\"}");
    assert(rsse_cont.status == 200);
    const JsonVal rsse_j = JsonParser::parse(rsse_cont.body);
    assert(rsse_j.at("input_items").as_int() == 6);
    assert(rsse_j.at("received_input").arr[2].at("type").str == "function_call");

    // 4. Chunked non-SSE JSON response capture also works.
    const auto rchk = http_call(
        port, "POST", "/v1/responses",
        R"({"model":"m_a","input":"chunked json","rich_output":true,"chunked_resp":true,"store":true})");
    assert(rchk.status == 200);
    const size_t chk_id_pos = rchk.body.find("\"id\":\"resp_m_a_");
    assert(chk_id_pos != std::string::npos);
    const std::string chk_rid = rchk.body.substr(chk_id_pos + 6, rchk.body.find('"', chk_id_pos + 6) - (chk_id_pos + 6));
    const auto rchk_cont = http_call(port, "POST", "/v1/responses",
                                     "{\"previous_response_id\":" + json_escape(chk_rid) + ",\"input\":\"ok\"}");
    assert(rchk_cont.status == 200 && JsonParser::parse(rchk_cont.body).at("input_items").as_int() == 6);

    // 5. Repointing alias `chat` from `m_a` to `m_b` via hot reload must NOT silently switch `rid1` to `m_b`.
    const auto rel_repoint = http_call(
        port, "POST", "/v1/router/reload",
        R"({"profiles":[
          {"id":"m_a","model":"/models/a","devices":[0]},
          {"id":"chat","alias_of":"m_b"},
          {"id":"m_b","model":"/models/b","devices":[0]}
        ]})");
    assert(rel_repoint.status == 200);
    const auto alias_mismatch = http_call(
        port, "POST", "/v1/responses",
        "{\"previous_response_id\":" + json_escape(rid1) + ",\"input\":\"should fail\"}");
    assert(alias_mismatch.status == 409 &&
           alias_mismatch.body.find("response_model_mismatch") != std::string::npos);

    // 6. Explicit `"allow_model_switch": true` with `"model": "m_b"` succeeds, strips `allow_model_switch`,
    //    replays structured history to `m_b`, binds new ID to `m_b`, and leaves `rid1` bound to `m_a`.
    const auto sw = http_call(
        port, "POST", "/v1/responses",
        "{\"previous_response_id\":" + json_escape(rid1) +
            ",\"model\":\"m_b\",\"allow_model_switch\":true,\"store\":true,\"input\":\"handoff to b\"}");
    assert(sw.status == 200);
    const JsonVal sw_j = JsonParser::parse(sw.body);
    assert(sw_j.at("model").str == "m_b");
    assert(!sw_j.at("saw_allow_model_switch").as_bool(true));
    assert(sw_j.at("input_items").as_int() == 6);
    assert(sw_j.at("received_input").arr[2].at("call_id").str == "call_42");
    const std::string rid_b = sw_j.at("id").str;

    // New response ID is pinned to `m_b` (rejects `m_a` without allow_model_switch);
    // original `rid1` is still pinned to `m_a` (accepts explicit `m_a`, rejects `m_b`).
    assert(http_call(port, "POST", "/v1/responses",
                     "{\"previous_response_id\":" + json_escape(rid_b) +
                     ",\"model\":\"m_a\",\"input\":\"no\"}").status == 409);
    assert(http_call(port, "POST", "/v1/responses",
                     "{\"previous_response_id\":" + json_escape(rid_b) +
                     ",\"input\":\"stay on b\"}").status == 200);
    assert(http_call(port, "POST", "/v1/responses",
                     "{\"previous_response_id\":" + json_escape(rid1) +
                     ",\"model\":\"m_a\",\"input\":\"still on a\"}").status == 200);

    srv.stop();
    std::printf("[PASS] test_responses_tool_calls_store_default_and_model_switch\n");
}

void test_guarded_worker_unload() {
    RouterServerConfig cfg;
    cfg.port = 0;
    cfg.allow_control = true;
    cfg.control_api_key = "control";
    const std::string ctrl = "Authorization: Bearer control";
    RouterCatalog cat;
    std::string err;
    assert(parse_router_catalog_json(R"({"activation":"explicit","profiles":[
        {"id":"a","model":"/a"},{"id":"alias","alias_of":"a"}]})", cat, err));
    auto spawner = std::make_unique<MockSpawner>();
    auto* mock = spawner.get();
    std::promise<void> request_started;
    auto started = request_started.get_future();
    std::latch release_request{1};
    mock->on_request = [&] {
        request_started.set_value();
        release_request.wait();
    };
    RouterServer srv(cfg, std::move(cat), std::move(spawner));
    assert(srv.start(err));
    const int port = srv.bound_port();
    auto generation = [&](bool ready = true) {
        auto status = http_call(port, "GET", "/v1/router/status", {}, ctrl);
        assert(status.status == 200);
        const auto json = JsonParser::parse_document(status.body);
        const auto& workers = json.at("workers").arr;
        assert(workers.size() == 1 && workers[0].at("id").str == "a");
        assert(workers[0].at("phase").str == (ready ? "ready" : "stopped"));
        const auto uptime = workers[0].at("uptime_s").as_int(-1);
        assert(ready ? uptime >= 0 : uptime == 0);
        return workers[0].at("generation").as_int();
    };
    auto action = [&](const std::string& verb, std::string value = {}) {
        std::string body = R"({"model":"alias")";
        if (!value.empty()) body += ",\"if_generation\":" + value;
        return http_call(port, "POST", "/v1/router/" + verb, body + "}", ctrl).status;
    };
    assert(action("activate") == 200);
    const auto first = generation();
    assert(first > 0);
    for (const auto* invalid : {"0", "-1", "1.5", "true", "null", "\"1\"", "9223372036854775808",
                                "1,\"if_generation\":1"})
        assert(action("unload", invalid) == 400);
    assert(action("activate", "1") == 400);
    for (const auto* path : {"/v1/router/unload", "/v1/router/activate"}) {
        for (const auto* body : {R"({"model":"alias","generation":1})",
                                 R"({"model":"alias","if_generaton":1})",
                                 R"({"model":"alias","if_generation":1,"extra":false})"})
            assert(http_call(port, "POST", path, body, ctrl).status == 400);
    }
    assert(generation() == first);
    std::thread busy([&] {
        assert(http_call(port, "POST", "/v1/chat/completions", R"({"model":"a"})").status == 200);
    });
    assert(started.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    assert(action("unload", std::to_string(first)) == 409);
    release_request.count_down();
    busy.join();
    assert(action("unload", std::to_string(first)) == 200);
    generation(false);
    assert(action("activate") == 200);
    const auto second = generation();
    assert(second > first);
    assert(action("unload", std::to_string(first)) == 409);
    assert(generation() == second);
    {
        std::lock_guard<std::mutex> lk(mock->mu);
        assert(mock->start_counts["a"] == 2 && mock->stop_counts["all"] == 1);
    }
    assert(action("unload", std::to_string(second)) == 200);
    assert(action("unload") == 200);
    srv.stop();
}

// Let the reaper collect two idle workers in one pass. Disabling eviction
// while it stops the first must protect the second, even at the same generation.
void test_deferred_worker_reap() {
    RouterServerConfig cfg;
    cfg.port = 0;
    cfg.allow_control = true;
    const auto catalog = [](int timeout) {
        return R"({"idle_timeout_s":)" + std::to_string(timeout) + R"(,"profiles":[
            {"id":"a","model":"/a","devices":[0]}, {"id":"b","model":"/b","devices":[1]}]})";
    };
    RouterCatalog cat;
    std::string err;
    assert(parse_router_catalog_json(catalog(0), cat, err));
    std::promise<void> refreshed;
    auto done = refreshed.get_future();
    auto spawner = std::make_unique<MockSpawner>();
    std::atomic<int> port{0};
    std::atomic<int> automatic_stops{0};
    const auto main_thread = std::this_thread::get_id();
    spawner->on_stop = [&] {
        if (std::this_thread::get_id() == main_thread) return; // Normal server shutdown.
        if (++automatic_stops == 1) {
            assert(http_call(port, "POST", "/v1/router/reload", catalog(0)).status == 200);
            refreshed.set_value();
        }
    };
    RouterServer srv(cfg, std::move(cat), std::move(spawner));
    assert(srv.start(err));
    port = srv.bound_port();
    for (const auto* body : {R"({"model":"a"})", R"({"model":"b"})"})
        assert(http_call(port, "POST", "/v1/router/activate", body).status == 200);
    // Both workers must already qualify before the first reaper tick with a timeout.
    std::this_thread::sleep_for(std::chrono::milliseconds(1010));
    assert(http_call(port, "POST", "/v1/router/reload", catalog(1)).status == 200);
    assert(done.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    srv.stop(); // Joins the full reaper pass before stopping the remaining worker.
    assert(automatic_stops == 1);
}

// Reproduces Issue #525 Bug 3 (pre-eviction validation), single-flight failure sharing,
// real ProcessWorkerSpawner::validate_profile filesystem checks, and reload-during-Starting orphan cleanup.
void test_pre_eviction_validation_and_single_flight_failure() {
    // 1. Real ProcessWorkerSpawner::validate_profile checks checkpoint dir + config.json/params.json + --base-metadata.
    {
        auto real_spawner = make_process_worker_spawner();
        RouterServerConfig rcfg;
        const std::filesystem::path base_tmp =
            std::filesystem::temp_directory_path() / ("xe_router_val_" + std::to_string(::getpid()));
        std::filesystem::remove_all(base_tmp);
        std::filesystem::create_directories(base_tmp / "good_model");
        std::filesystem::create_directories(base_tmp / "empty_model");
        std::filesystem::create_directories(base_tmp / "meta_dir");
        {
            std::ofstream f(base_tmp / "good_model" / "config.json");
            f << "{}";
        }
        {
            std::ofstream f(base_tmp / "meta_dir" / "params.json");
            f << "{}";
        }

        std::string verr;
        ProfileSpec good;
        good.id = "good";
        good.model = (base_tmp / "good_model").string();
        good.args = {"--max-seq", "4096"};
        assert(real_spawner->validate_profile(good, rcfg, verr));

        ProfileSpec missing = good;
        missing.model = (base_tmp / "does_not_exist").string();
        assert(!real_spawner->validate_profile(missing, rcfg, verr));

        ProfileSpec empty = good;
        empty.model = (base_tmp / "empty_model").string();
        assert(!real_spawner->validate_profile(empty, rcfg, verr));

        ProfileSpec with_meta = empty;
        with_meta.args = {"--base-metadata", (base_tmp / "meta_dir").string()};
        assert(real_spawner->validate_profile(with_meta, rcfg, verr));

        ProfileSpec bad_arg = good;
        bad_arg.args = {"--unknown-flag"};
        assert(!real_spawner->validate_profile(bad_arg, rcfg, verr));

        std::filesystem::remove_all(base_tmp);
    }

    // 2. Pre-eviction validation leaves healthy worker untouched when target fails validation.
    const std::string cat_json = R"({
      "version": 1,
      "activation": "on_demand",
      "max_queue": 16,
      "load_timeout_s": 10,
      "profiles": [
        {"id": "healthy", "model": "/models/healthy", "devices": [0]},
        {"id": "bad_target", "model": "/models/bad", "devices": [0]},
        {"id": "broken_start", "model": "/models/broken", "devices": [1]},
        {"id": "slow_start", "model": "/models/slow", "devices": [2]}
      ]
    })";
    RouterCatalog cat;
    std::string err;
    assert(parse_router_catalog_json(cat_json, cat, err));

    auto spawner_up = std::make_unique<MockSpawner>();
    MockSpawner* spawner = spawner_up.get();
    spawner->fail_start_id = "broken_start";
    spawner->start_delay_ms = 80;

    RouterServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.allow_control = true;

    RouterServer srv(cfg, std::move(cat), std::move(spawner_up));
    assert(srv.start(err));
    const int port = srv.bound_port();

    // Load `healthy` on GPU 0.
    assert(http_call(port, "POST", "/v1/chat/completions", R"({"model":"healthy"})").status == 200);

    // Now mark `bad_target` as failing validation (e.g. model dir disappeared on disk).
    {
        std::lock_guard<std::mutex> lk(spawner->mu);
        spawner->fail_validate_id = "bad_target";
    }
    const auto r_bad = http_call(port, "POST", "/v1/chat/completions", R"({"model":"bad_target"})");
    assert(r_bad.status == 503 && r_bad.body.find("profile_invalid") != std::string::npos);
    const auto r_act = http_call(port, "POST", "/v1/router/activate", R"({"model":"bad_target"})");
    assert(r_act.status == 400);
    // Validate & reload must also reject a catalog containing `bad_target`.
    const auto r_val = http_call(port, "POST", "/v1/router/validate",
                                 R"({"profiles":[{"id":"bad_target","model":"/models/bad","devices":[0]}]})");
    assert(r_val.status == 400);
    // Crucial Bug 3 invariant: `healthy` was NEVER evicted or stopped!
    {
        const auto st = http_call(port, "GET", "/v1/router/status");
        assert(st.body.find("\"id\":\"healthy\",\"phase\":\"ready\"") != std::string::npos);
        std::lock_guard<std::mutex> lk(spawner->mu);
        assert(spawner->stop_counts["all"] == 0);
        assert(spawner->start_counts["bad_target"] == 0);
        spawner->fail_validate_id.clear();
    }

    // 3. Single-flight failure sharing: 4 concurrent requests to `broken_start` share ONE spawn attempt.
    // Hold the spawn long enough that all four racers queue behind the same attempt before it fails.
    {
        std::lock_guard<std::mutex> lk(spawner->mu);
        spawner->start_delay_ms = 500;
    }
    std::latch fail_racers_go{4};
    std::vector<std::thread> fail_racers;
    std::atomic<int> got_503{0};
    for (int i = 0; i < 4; ++i) {
        fail_racers.emplace_back([&]() {
            fail_racers_go.arrive_and_wait();
            const auto rep = http_call(port, "POST", "/v1/chat/completions", R"({"model":"broken_start"})");
            if (rep.status == 503) ++got_503;
        });
    }
    for (auto& t : fail_racers) t.join();
    assert(got_503.load() == 4);
    {
        std::lock_guard<std::mutex> lk(spawner->mu);
        assert(spawner->start_counts["broken_start"] == 1);
    }

    // 4. Reload removing a profile while it is `Starting` must stop the newly-spawned orphan worker.
    {
        std::lock_guard<std::mutex> lk(spawner->mu);
        spawner->start_delay_ms = 220;
    }
    int stops_before = 0;
    {
        std::lock_guard<std::mutex> lk(spawner->mu);
        stops_before = spawner->stop_counts["all"];
    }
    HttpReply slow_rep;
    std::thread t_slow([&]() {
        slow_rep = http_call(port, "POST", "/v1/chat/completions", R"({"model":"slow_start"})");
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const auto rel_rm = http_call(
        port, "POST", "/v1/router/reload",
        R"({"profiles":[{"id":"healthy","model":"/models/healthy","devices":[0]}]})");
    assert(rel_rm.status == 200);
    t_slow.join();
    assert(slow_rep.status == 404 || slow_rep.status == 409 || slow_rep.status == 503);
    {
        std::lock_guard<std::mutex> lk(spawner->mu);
        assert(spawner->stop_counts["all"] == stops_before + 1);
    }

    srv.stop();
    std::printf("[PASS] test_pre_eviction_validation_and_single_flight_failure\n");
}

// Verifies preload wave partitioning sorts `claimed_devices` so unsorted device orders `[1], [0], [0]`
// never launch two GPU-0 workers simultaneously.
void test_unsorted_preload_waves() {
    const std::string cat_json = R"({
      "version": 1,
      "activation": "on_demand",
      "load_timeout_s": 10,
      "profiles": [
        {"id": "p_gpu1", "model": "/models/g1", "devices": [1], "preload": true},
        {"id": "p_gpu0_a", "model": "/models/g0a", "devices": [0], "preload": true},
        {"id": "p_gpu0_b", "model": "/models/g0b", "devices": [0], "preload": true}
      ]
    })";
    RouterCatalog cat;
    std::string err;
    assert(parse_router_catalog_json(cat_json, cat, err));

    auto spawner_up = std::make_unique<MockSpawner>();
    MockSpawner* spawner = spawner_up.get();
    spawner->start_delay_ms = 60;

    RouterServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;

    RouterServer srv(cfg, std::move(cat), std::move(spawner_up));
    assert(srv.start(err));
    {
        std::lock_guard<std::mutex> lk(spawner->mu);
        assert(spawner->start_counts["p_gpu1"] == 1);
        assert(spawner->start_counts["p_gpu0_a"] == 1);
        assert(spawner->start_counts["p_gpu0_b"] == 1);
        assert(spawner->max_concurrent_starts_by_device[0] == 1);
        assert(spawner->max_concurrent_starts_by_device[1] == 1);
    }
    srv.stop();
    std::printf("[PASS] test_unsorted_preload_waves\n");
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "serve") == 0) {
        if (std::getenv("XE_ROUTER_CONTROL_API_KEY") || std::getenv("XE_API_KEY") ||
            std::getenv("XE_SERVE_API_KEY")) return 1;
        // The worker needs its own non-empty token, distinct from both
        // parent credentials. Report success only when it is present once.
        const char* token = nullptr;
        for (int i = 2; i < argc; ++i) {
            if (std::strcmp(argv[i], "--api-key") != 0) continue;
            if (token || i + 1 == argc) return 1;
            token = argv[++i];
        }
        if (!token || !*token || std::strcmp(token, "infer") == 0 ||
            std::strcmp(token, "test-value") == 0) return 1;
        const auto* extra = std::getenv("ROUTER_TEST_EXTRA");
        if (extra && std::strcmp(extra, "keep") != 0) return 1;
        int report = -1;
        if (argc < 4 || std::strcmp(argv[2], "--model") != 0 ||
            std::sscanf(argv[3], "env-check:%d", &report) != 1 || report < 3) return 1;
        const char result = extra ? '1' : '0';
        return ::write(report, &result, 1) == 1 ? 0 : 1;
    }
    test_catalog_validation_and_rewrites();
    test_responses_store_isolation();
    test_named_worker_probes();
    test_router_server_end_to_end();
    test_queue_limit_429();
    test_router_credentials();
    test_router_e2e_regressions();
    test_competing_switch_no_deadlock_and_drain_cancel();
    test_responses_tool_calls_store_default_and_model_switch();
    test_guarded_worker_unload();
    test_deferred_worker_reap();
    test_pre_eviction_validation_and_single_flight_failure();
    test_unsorted_preload_waves();
    std::printf("ALL ROUTER MODE CPU TESTS PASSED!\n");
    return 0;
}
