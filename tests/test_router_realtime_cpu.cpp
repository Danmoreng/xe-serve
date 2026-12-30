// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// No GPU or WebSocket library needed. The test drives both ends of a
// real router socket, including a coalesced handshake and first frame.
#if defined(__linux__)
#ifdef NDEBUG
#undef NDEBUG // Raw test clients use assert for socket operations.
#endif
#include "router_server.hpp"
#include "router_realtime.hpp"
#include "http_test_client.hpp"
#include "json_mini.hpp"

#include <cassert>
#include <cstdio>
#include <future>
#include <thread>

using namespace xe2::router;
using namespace std::chrono_literals;
using http_test::Client;
using std::string;

namespace {
const string ok =
    "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
    "Sec-WebSocket-Protocol: map.realtime\r\nSec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\r\n";
const string auth = "Authorization: Bearer front\r\n";
const string fields =
    "Upgrade: WebSocket\r\nConnection: keep-alive, Upgrade\r\n"
    "Sec-WebSocket-Protocol: other\r\nSec-WebSocket-Protocol: map.realtime\r\n"
    "Sec-WebSocket-Extensions: none\r\nSec-WebSocket-Extensions: ignored\r\nSec-WebSocket-Version: 13\r\n"
    "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n";
const string path = "/v1/realtime?mode=audio&model=short&ref_audio_lang=en";
const string probe = "/v1/realtime/status";

string get(const string& target, const string& headers = auth) {
    return "GET " + target + " HTTP/1.1\r\nHost: localhost\r\n" + headers + "\r\n";
}

string control(const string& verb, const string& body = R"({"model":"voice"})") {
    return "POST /v1/router/" + verb + " HTTP/1.1\r\nHost: localhost\r\n" + auth +
           "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
}

string check(int port, const string& wire, int expected) {
    Client c(port);
    c.send(wire);
    auto result = c.response();
    if (!result.starts_with("HTTP/1.1 " + std::to_string(expected) + " ")) {
        std::fprintf(stderr, "expected %d, received %s\n", expected, result.c_str());
        std::abort();
    }
    return result;
}

int64_t active_voice_requests(int port) {
    const auto response = check(port, string(http_test::health), 200);
    const auto split = response.find("\r\n\r\n");
    assert(split != string::npos);
    const auto body = JsonParser::parse_document(response.substr(split + 4));
    return body.at("profiles").at("voice").at("active_requests").req_int("active_requests");
}

struct Listener {
    int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0), port = 0;
    Listener() {
        sockaddr_in local{};
        local.sin_family = AF_INET;
        local.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        assert(fd >= 0 && ::bind(fd, (sockaddr*)&local, sizeof(local)) == 0);
        socklen_t len = sizeof(local);
        assert(::getsockname(fd, (sockaddr*)&local, &len) == 0);
        assert(::listen(fd, 8) == 0);
        port = ntohs(local.sin_port);
    }
    ~Listener() { ::close(fd); }
};

struct Spawner final : WorkerSpawner {
    int port;
    std::atomic<int> starts{0}, stops{0};
    explicit Spawner(int p) : port(p) {}
    bool start(const ProfileSpec& p, const RouterServerConfig&, int, const std::atomic<bool>&,
               WorkerHandle& out, string&) override {
        assert(p.id == "voice");
        ++starts;
        out.port = port;
        out.internal_api_key = "worker";
        return true;
    }
    bool stop(WorkerHandle&, int, string&) override {
        ++stops;
        return true;
    }
    bool is_alive(const WorkerHandle&) override { return true; }
};

struct Peer {
    int fd;
    string headers;
    explicit Peer(const Listener& listener, bool status = false) {
        pollfd p{listener.fd, POLLIN, 0};
        assert(::poll(&p, 1, 2000) == 1);
        fd = ::accept(listener.fd, nullptr, nullptr);
        timeval timeout{2, 0};
        assert(fd >= 0 && ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) == 0);
        assert(::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) == 0);
        while (!headers.ends_with("\r\n\r\n")) headers += read(1);
        assert(headers.find("Authorization: Bearer worker\r\n") != string::npos);
        for (auto v : {"front", "Cookie:", "Origin:", "other", "model=", "X-Api-Key", "X-Marker"})
            assert(headers.find(v) == string::npos);
        if (status) {
            assert(headers.starts_with("GET /v1/realtime/status HTTP/1.1\r\n"));
        } else {
            assert(headers.starts_with("GET /v1/realtime?mode=audio&ref_audio_lang=en HTTP/1.1\r\n"));
            assert(headers.find("Sec-WebSocket-Protocol: map.realtime\r\n") != string::npos);
        }
    }
    string read(size_t n) const {
        string data(n, '\0');
        auto got = ::recv(fd, data.data(), n, MSG_WAITALL);
        assert(got == ssize_t(n));
        return data;
    }
    void send(std::string_view bytes) const {
        while (!bytes.empty()) {
            auto n = ::send(fd, bytes.data(), bytes.size(), MSG_NOSIGNAL);
            assert(n > 0);
            bytes.remove_prefix(n);
        }
    }
    void eof() const {
        char c;
        assert(::recv(fd, &c, 1, 0) == 0);
    }
    ~Peer() { ::close(fd); }
};

struct Pair {
    int fds[2]{-1, -1};
    Pair() {
        assert(!::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, fds));
        timeval t{2, 0};
        for (int fd : fds) {
            assert(!::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &t, sizeof(t)));
            assert(!::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &t, sizeof(t)));
        }
    }
    ~Pair() {
        for (int fd : fds) ::close(fd);
    }
    int relay() const { return fds[0]; }
    int end() const { return fds[1]; }
    void half_close() const { assert(!::shutdown(end(), SHUT_WR)); }
    void send(const string& s) const {
        assert(::send(end(), s.data(), s.size(), MSG_NOSIGNAL) == ssize_t(s.size()));
    }
    string read(size_t n) const {
        string data(n, '\0');
        assert(::recv(end(), data.data(), n, MSG_WAITALL) == ssize_t(n));
        return data;
    }
    void eof() const {
        char c;
        assert(::recv(end(), &c, 1, 0) == 0);
    }
};

void transport() {
    // Half-close after session.close and EPIPE on outstanding microphone
    // writes must both let the reverse path drain through the final frame.
    for (bool epipe : {false, true}) {
        Pair browser, worker;
        std::atomic<bool> stop{false};
        std::array<live::Pipe, 2> pipes;
        const string prefix = "already buffered";
        std::copy(prefix.begin(), prefix.end(), pipes[1].bytes.begin());
        pipes[1].end = prefix.size();
        if (epipe) assert(!::shutdown(worker.end(), SHUT_RD));
        browser.send("last input");
        browser.half_close();
        auto relay = std::async(std::launch::async,
                                [&] { live::relay(browser.relay(), worker.relay(), pipes, stop); });
        if (!epipe) {
            assert(worker.read(10) == "last input");
            worker.eof();
        }
        const string final = string(76000, 'e') + "error + WS close";
        worker.send(final);
        worker.half_close();
        assert(browser.read(prefix.size() + final.size()) == prefix + final);
        browser.eof();
        assert(relay.wait_for(1s) == std::future_status::ready);
        relay.get();
    }
    // A disconnected client and router shutdown both cancel the upgrade
    // before the 5 s timeout without sending a second HTTP response.
    for (bool stopping : {false, true}) {
        Pair browser, worker;
        std::atomic<bool> stop{false};
        auto pending = std::async(std::launch::async,
                                  [&] { return live::proxy(browser.relay(), worker.relay(), "GET", stop); });
        assert(worker.read(3) == "GET");
        if (stopping)
            stop = true;
        else
            browser.half_close();
        assert(pending.wait_for(1s) == std::future_status::ready);
        assert(pending.get());
    }
}

void validation() {
    string err;
    assert(!validate_worker_args({"--minicpm-voice", "test"}, err));
    assert(!validate_worker_args({"--minicpm-realtime", "--minicpm-asr", "asr"}, err));
    assert(!validate_worker_args({"--minicpm-realtime", "--minicpm-voice", "--no-vision"}, err));
    assert(!validate_worker_args({"--system", "--minicpm-realtime"}, err));
    assert(!validate_worker_args({"--minicpm-realtime", "--minicpm-realtime"}, err));
    assert(validate_worker_args(
        {"--minicpm-realtime", "--minicpm-voice", "file", "--minicpm-asr", "nano", "--minicpm-vad", "vad"},
        err));
    auto worker = make_process_worker_spawner();
    ProfileSpec p;
    p.id = "check";
    p.devices = {0};
    p.args = {"--minicpm-realtime"};
    namespace fs = std::filesystem;
    auto tmp = fs::temp_directory_path() / ("xe-router-realtime-" + std::to_string(::getpid()));
    assert(fs::create_directory(tmp));
    p.model = tmp.string();
    const auto config = tmp / "config.json";
    std::ofstream(config) << R"({"model_type":"different"})";
    assert(!worker->validate_profile(p, {}, err));
    std::ofstream(config) << R"({"model_type":"minicpmo"})";
    assert(worker->validate_profile(p, {}, err));
    auto has_auto_flag = [&] {
        auto argv = build_worker_argv("xe-serve", p, 8123, {}, "token");
        return std::find(argv.begin(), argv.end(), "--no-auto") != argv.end();
    };
    assert(has_auto_flag());
    p.args.clear();
    assert(!has_auto_flag());
    p.args = {"--minicpm-realtime", "--system", "--base-metadata", "--no-vision"};
    assert(worker->validate_profile(p, {}, err));
    p.args = {"--minicpm-realtime", "--base-metadata", "missing", "--base-metadata", tmp.string()};
    assert(worker->validate_profile(p, {}, err));
    const auto nano = tmp / "nano";
    assert(fs::create_directory(nano));
    p.model = nano.string();
    assert(worker->validate_profile(p, {}, err));
    p.args.insert(p.args.end(), {"--minicpm-vad", config.string(), "--minicpm-asr", nano.string()});
    const std::array<std::string, 4> names{"model.safetensors", "config.json", "processor_config.json",
                                           "tokenizer.json"};
    for (const auto& name : names) {
        assert(!worker->validate_profile(p, {}, err));
        std::ofstream(nano / name) << "fixture";
    }
    p.model = tmp.string();
    assert(worker->validate_profile(p, {}, err));
    for (const auto& name : names) fs::remove(nano / name);
    fs::remove(nano);
    p.args = {"--minicpm-realtime"};
    p.devices.push_back(1);
    assert(!worker->validate_profile(p, {}, err));
    p.devices.pop_back();
    p.args.insert(p.args.end(), {"--minicpm-voice", (tmp / "absent").string()});
    assert(!worker->validate_profile(p, {}, err));
    fs::remove(config);
    fs::remove(tmp);
    assert(live::upgrade_response(ok) == ok);
    for (const string h : {"Content-Length: 0", "Transfer-Encoding: chunked"})
        assert(live::upgrade_response(ok.substr(0, ok.size() - 2) + h + "\r\n\r\n").empty());
    assert(live::upgrade_response(ok.substr(0, ok.find("Sec-WebSocket-Accept")) +
                                  "Sec-WebSocket-Accept: bad\r\n\r\n")
               .empty());
    assert(live::upgrade_response("HTTP/1.1 200 OK\r\n").empty());
    assert(live::upgrade_response(ok.substr(0, ok.size() - 2) + "Upgrade: websocket\r\n\r\n").empty());
    assert(live::upgrade_response(ok.substr(0, ok.size() - 2) + "Sec-WebSocket-Extensions: unknown\r\n\r\n")
               .empty());
    assert(live::upgrade_response(ok.substr(0, ok.find("Sec-WebSocket-Accept"))).empty());
}

void exercise() {
    Listener listener;
    RouterServerConfig cfg;
    cfg.port = 0;
    cfg.api_key = "front";
    cfg.cors_origin = "https://allowed.invalid";
    cfg.allow_control = true;
    auto backend = std::make_unique<Spawner>(listener.port);
    auto* opened = backend.get();
    RouterCatalog catalog;
    string err;
    const string profiles = R"({"version":1,"default_model":"short","activation":"on_demand","profiles":[
        {"id":"voice","model":"voice","devices":[0],"args":["--minicpm-realtime"]},
        {"id":"short","alias_of":"voice"},{"id":"plain","model":"plain","devices":[0]}]})";
    assert(parse_router_catalog_json(profiles, catalog, err, 1));
    RouterServer router(cfg, std::move(catalog), std::move(backend));
    assert(router.start(err));
    const int port = router.bound_port();
    const string ws =
        get(path, auth + fields +
                      "Cookie: private\r\nCookie: other\r\nOrigin: https://allowed.invalid\r\n"
                      "X-Forwarded-For: first\r\nX-Forwarded-For: second\r\nVia: gateway\r\nVia: next\r\n"
                      "Cache-Control: no-store\r\nCache-Control: no-cache\r\nX-Marker: x\r\n");
    check(port, get(probe, ""), 401);
    check(port, get(path, fields), 401);
    assert(check(port, get(path, auth + fields + "Origin: https://elsewhere.invalid\r\n"), 403)
               .find("Access-Control-Allow-Origin:") == string::npos);
    check(port, get(path, auth), 400);
    check(port, get(path, auth + fields + "Content-Length: 33554433\r\n"), 400);
    auto oversized = get(path, auth + fields + "X-Pad: \r\n");
    oversized.insert(oversized.size() - 4, 65537 - oversized.size(), 'a');
    check(port, oversized, 413);
    check(port, get(path + "&mode=omni", auth + fields), 400);
    check(port, get(probe + "?mode=omni"), 400);
    check(port, get(probe + "?model=plain"), 404);
    for (auto h : {"Content-Length: 1", "Transfer-Encoding: chunked", "Expect: 100-continue",
                   "Authorization: Bearer front", "X-Api-Key: front", "Origin : invalid", "Host: localhost",
                   "Sec-WebSocket-Version: 13"})
        check(port, get(path, auth + fields + h + "\r\n"), 400);
    check(port, "GET /v1/realtime HTTP/1.0\r\nHost: localhost\r\n" + auth + fields + "\r\n", 400);
    check(port, get(probe), 409);
    check(port, ws, 409);
    assert(opened->starts == 0);
    check(port, control("activate"), 200);
    assert(opened->starts == 1);

    {
        Client bad(port);
        bad.send(ws);
        Peer peer(listener);
        peer.send("HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n");
        assert(bad.response().starts_with("HTTP/1.1 502 "));
        peer.eof();
    }
    {
        Client c(port);
        c.send(ws);
        Peer peer(listener);
        peer.send(ok.substr(0, 19));
        peer.send(ok.substr(19) + "first");
        assert(c.response() == ok && c.bytes(5) == "first");
        check(port, control("unload"), 409);
        assert(opened->stops == 0);
        Client status(port);
        status.send(get(probe));
        {
            Peer p(listener, true);
            p.send("HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}");
        }
        assert(status.response().ends_with("{}"));
        Client second(port);
        second.send(ws);
        Peer busy(listener);
        busy.send(ok);
        assert(second.response() == ok);
        check(port, ws, 503);
        assert(active_voice_requests(port) >= 2);
        second.close();
        busy.eof();
        // Force many partial reads in both directions. Keep embedded NULs.
        string audio(400000, 'x');
        for (size_t i = 0; i < audio.size(); ++i) audio[i] = char(i % 251);
        auto sending = std::async(std::launch::async, [&] { peer.send(audio); });
        c.send("interrupt");
        assert(peer.read(9) == "interrupt");
        assert(c.bytes(audio.size()) == audio);
        sending.get();
        auto upload = std::async(std::launch::async, [&] { c.send(audio); });
        assert(peer.read(audio.size()) == audio);
        upload.get();
        c.close();
        peer.eof();
    }
    // A FIN closes one relay direction. Both upgrades can still pin the
    // worker while the other direction drains, so wait for an explicit zero.
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (active_voice_requests(port) != 0) {
        assert(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(5ms);
    }
    check(port, control("unload"), 200);
    assert(opened->stops == 1);
    check(port, get(probe), 409);
    check(port, control("activate"), 200);
    Client active(port);
    active.send(ws);
    Peer last(listener);
    last.send(ok);
    assert(active.response() == ok);
    // Changed catalog cannot acquire the old worker. Ongoing call drains.
    auto next = profiles;
    next.replace(next.find("\"--minicpm-realtime\""), 20, "\"--minicpm-realtime\",\"--no-vision\"");
    check(port, control("reload", next), 200);
    check(port, ws, 409);
    last.send("still here");
    assert(active.bytes(10) == "still here");
    router.stop();
    last.eof();
    assert(active.until_closed().empty());
    assert(opened->starts == 2 && opened->stops == 2);
}
} // namespace

int main() {
    validation();
    transport();
    exercise();
    std::puts("PASS realtime profile, auth, worker pin, relay, reload and shutdown");
}
#else
int main() { return 0; }
#endif
