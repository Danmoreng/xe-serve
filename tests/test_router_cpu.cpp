// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Comprehensive CPU tests for Design-C multi-process Router Mode (Issue #525):
// catalog fail-closed validation, alias sharing, device-overlap LRU eviction, dedicated multi-GPU
// concurrency, single-flight lazy loading, queue limits, SSE streaming proxy, previous_response_id
// survival across eviction, unconfirmed device release, and loopback controller routes.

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
#include <cstring>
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
    const size_t sp1 = r.headers.find(' ');
    assert(sp1 != std::string::npos);
    r.status = std::atoi(r.headers.c_str() + sp1 + 1);
    return r;
}

// Lightweight loopback mock worker HTTP server.
class MockHttpWorker {
public:
    explicit MockHttpWorker(std::string profile_id) : profile_id_(std::move(profile_id)) {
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

            if (hdrs.rfind("GET /health ", 0) == 0) {
                const std::string ok = "{\"status\":\"ok\"}";
                const std::string r = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                                      std::to_string(ok.size()) + "\r\nConnection: close\r\n\r\n" + ok;
                (void)::send(cfd, r.data(), r.size(), 0);
                ::close(cfd);
                continue;
            }

            JsonVal req_j;
            try { req_j = JsonParser::parse(body); } catch (...) {}

            if (hdrs.rfind("POST /v1/responses ", 0) == 0) {
                const std::string rid = "resp_" + profile_id_ + "_" + std::to_string(resp_seq.fetch_add(1));
                int input_count = 0;
                if (req_j.has("input") && req_j.at("input").type == JsonVal::Array) {
                    input_count = static_cast<int>(req_j.at("input").arr.size());
                } else if (req_j.has("input") && req_j.at("input").type == JsonVal::String) {
                    input_count = 1;
                }
                const std::string out = "{\"id\":" + json_escape(rid) +
                                        ",\"model\":" + json_escape(profile_id_) +
                                        ",\"input_items\":" + std::to_string(input_count) +
                                        ",\"output_text\":\"reply_from_" + profile_id_ + "\"}";
                if (req_j.has("stream") && req_j.at("stream").as_bool(false)) {
                    const std::string head =
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                    const std::string ev1 = "event: response.created\ndata: {\"type\":\"response.created\"}\n\n";
                    const std::string ev2 = "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":" + out + "}\n\n";
                    (void)::send(cfd, head.data(), head.size(), 0);
                    (void)::send(cfd, ev1.data(), ev1.size(), 0);
                    (void)::send(cfd, ev2.data(), ev2.size(), 0);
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
    std::string fail_start_id;
    std::string fail_stop_id;
    int start_delay_ms = 0;

    bool start(const ProfileSpec& canonical,
               const RouterServerConfig&,
               int,
               const std::atomic<bool>&,
               WorkerHandle& out,
               std::string& error) override {
        int delay = 0;
        {
            std::lock_guard<std::mutex> lk(mu);
            ++start_counts[canonical.id];
            delay = start_delay_ms;
            if (canonical.id == fail_start_id) {
                error = "simulated load failure for " + canonical.id;
                return false;
            }
        }
        if (delay > 0) {
            std::mutex dm;
            std::condition_variable dcv;
            std::unique_lock<std::mutex> lk(dm);
            dcv.wait_for(lk, std::chrono::milliseconds(delay));
        }
        auto w = std::make_shared<MockHttpWorker>(canonical.id);
        out.port = w->port();
        out.pid = 10000 + w->port();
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
        {"id": "m_a", "model": "/models/a", "devices": [0], "args": ["--max-seq", "8192"], "env": {"XE_TEST_FLAG": "1"}},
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

    // Request rewrites: alias defaults apply only when client omitted field; model rewritten to canonical.
    const JsonVal req1 = JsonParser::parse(R"({"model":"m_a_cool","messages":[]})");
    const JsonVal r1 = JsonParser::parse(apply_profile_request_rewrites(req1, *cat.find("m_a_cool"), "m_a"));
    assert(r1.at("model").str == "m_a");
    assert(r1.at("temperature").as_double() == 0.1);

    const JsonVal req2 = JsonParser::parse(R"({"model":"m_a_cool","temperature":0.5,"messages":[]})");
    const JsonVal r2 = JsonParser::parse(apply_profile_request_rewrites(req2, *cat.find("m_a_cool"), "m_a"));
    assert(r2.at("temperature").as_double() == 0.5);

    // Worker argv builder includes --device and internal api-key.
    const auto argv = build_worker_argv("/usr/bin/xe-serve", *cat.find("m_a"), 19001, "/opt/kernels", "tok123");
    assert(argv[0] == "/usr/bin/xe-serve" && argv[1] == "serve");

    // 2. Fail-closed invalid catalogs.
    assert(!parse_router_catalog_json(R"({"unknown_top": 1, "profiles": [{"id":"a","model":"/m"}]})", cat, err));
    assert(!parse_router_catalog_json(R"({"profiles": [{"id":"a","model":"/m"},{"id":"a","model":"/m2"}]})", cat, err));
    assert(!parse_router_catalog_json(R"({"profiles": [{"id":"a","alias_of":"missing"}]})", cat, err));
    assert(!parse_router_catalog_json(R"({"profiles": [{"id":"a","model":"/m","args":["--port","9000"]}]})", cat, err));
    assert(!parse_router_catalog_json(R"({"profiles": [{"id":"a","model":"/m","args":["--devices","0,1"]}]})", cat, err));
    assert(!parse_router_catalog_json(R"({"profiles": [{"id":"a","model":"/m","defaults":{"model":"b"}}]})", cat, err));
    assert(!parse_router_catalog_json(R"({"default_model":"nope","profiles":[{"id":"a","model":"/m"}]})", cat, err));

    std::printf("[PASS] test_catalog_validation_and_rewrites\n");
}

void test_responses_store_isolation() {
    RouterResponsesStore store(4, 3600);
    StoredResponseEntry e;
    e.response_id = "resp_1";
    e.profile_id = "m_a_cool";
    e.canonical_id = "m_a";
    e.access_scope = "scope_A";
    JsonVal u; u.type = JsonVal::Object;
    JsonVal r; r.type = JsonVal::String; r.str = "user";
    JsonVal c; c.type = JsonVal::String; c.str = "hello";
    u.obj["role"] = r; u.obj["content"] = c;
    e.transcript.push_back(u);
    store.put(e);

    // Wrong scope -> 404 NotFound.
    assert(store.resolve("resp_1", "", "scope_B").status == ResolveResponseStatus::NotFound);
    // Conflicting model -> 409 ModelMismatch.
    assert(store.resolve("resp_1", "m_b", "scope_A").status == ResolveResponseStatus::ModelMismatch);
    // Valid match (omitted model or matching profile/canonical).
    const auto ok = store.resolve("resp_1", "", "scope_A");
    assert(ok.status == ResolveResponseStatus::Ok && ok.entry.canonical_id == "m_a");

    // Materialization strips previous_response_id and prepends prior transcript.
    const JsonVal cont_req = JsonParser::parse(R"({"previous_response_id":"resp_1","input":"next turn"})");
    const JsonVal mat = RouterResponsesStore::materialize_continuation_body(cont_req, ok.entry);
    assert(!mat.has("previous_response_id"));
    assert(mat.at("input").type == JsonVal::Array && mat.at("input").arr.size() == 2);

    std::printf("[PASS] test_responses_store_isolation\n");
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

    // 1. Health, models, capabilities never trigger worker load.
    const auto h = http_call(port, "GET", "/health");
    assert(h.status == 200 && h.body.find("\"ready_profiles\":0") != std::string::npos);
    const auto m = http_call(port, "GET", "/v1/models", {}, auth);
    assert(m.status == 200 && m.body.find("\"m_a_cool\"") != std::string::npos);
    const auto cap = http_call(port, "GET", "/v1/capabilities?model=m_a_cool", {}, auth);
    assert(cap.status == 200 && cap.body.find("\"canonical_id\":\"m_a\"") != std::string::npos);
    assert(http_call(port, "GET", "/v1/capabilities?model=nope", {}, auth).status == 404);
    assert(http_call(port, "POST", "/v1/sessions/s1/branches", "{}", auth).status == 501);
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

    // 5. Create stored Response on m_a, then evict m_a by loading m_b on same GPU [0].
    const auto resp1 = http_call(port, "POST", "/v1/responses",
                                 R"({"model":"m_a","input":"first turn"})", auth);
    assert(resp1.status == 200);
    const std::string rid1 = JsonParser::parse(resp1.body).at("id").str;

    const auto rb = http_call(port, "POST", "/v1/chat/completions", R"({"model":"m_b"})", auth);
    assert(rb.status == 200 && rb.body.find("\"worker\":\"m_b\"") != std::string::npos);
    // m_a was evicted, m_b is ready.
    const auto st1 = http_call(port, "GET", "/v1/router/status", {}, ctrl);
    assert(st1.status == 200 && st1.body.find("\"id\":\"m_a\",\"phase\":\"stopped\"") != std::string::npos);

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

void test_router_e2e_regressions() {
    // 1. CLI `--flag=value` parsing + `--cors-origin` forwarding into worker argv.
    {
        std::vector<std::string> arg_storage = {
            "--profiles=/tmp/demo.json",
            "--port=8099",
            "--cors-origin=https://app.local",
            "--idle-timeout-s=45",
            "--load-timeout-s=90",
            "--max-queue=12",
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
        assert(parsed.default_model_override == "m_a");
        assert(parsed.allow_control);

        ProfileSpec ps;
        ps.id = "m_a";
        ps.model = "/models/a";
        ps.devices = {0};
        const auto wargv = build_worker_argv("/bin/xe-serve", ps, 12345, "key1", "/kernels", "https://app.local");
        bool found_cors = false;
        for (size_t i = 0; i + 1 < wargv.size(); ++i) {
            if (wargv[i] == "--cors-origin" && wargv[i + 1] == "https://app.local") found_cors = true;
        }
        assert(found_cors);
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

    // 5. Streaming `/v1/responses` (`stream: true`) captures `response.completed` so Turn-2
    //    `previous_response_id` succeeds even after worker unload/eviction!
    const auto s1 = http_call(port, "POST", "/v1/responses",
                              R"({"model":"m_a","input":"turn 1 stream","stream":true})");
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

} // namespace

int main() {
    test_catalog_validation_and_rewrites();
    test_responses_store_isolation();
    test_router_server_end_to_end();
    test_queue_limit_429();
    test_router_e2e_regressions();
    std::printf("ALL ROUTER MODE CPU TESTS PASSED!\n");
    return 0;
}
