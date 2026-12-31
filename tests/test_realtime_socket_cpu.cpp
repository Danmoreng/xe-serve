// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Run the real optional Beast transport on loopback with a deterministic
// model callback. The ordinary HTTP boundary is tested independently.
#ifdef NDEBUG
#undef NDEBUG // Raw test clients use assert for socket operations.
#endif
#include <cstdio>
#if defined(__linux__) && __has_include(<boost/version.hpp>) && __has_include(<boost/beast/websocket.hpp>)
#include <boost/version.hpp>
#endif
#if defined(BOOST_VERSION) && BOOST_VERSION >= 108100
#define XE_SERVE_REALTIME 1
#include "../src/realtime_socket.cpp"
#include "http_test_client.hpp"
#include <future>
#include <csignal>

using namespace xe2::realtime;
using namespace http_test;
using std::string;

static string frame(string payload, int opcode = 1) {
    assert(payload.size() <= 65535);
    string bytes{char(128 | opcode), char(128 | std::min<size_t>(126, payload.size()))};
    if (payload.size() > 125) {
        bytes += char(payload.size() >> 8);
        bytes += char(payload.size());
    }
    const auto key = bytes.size();
    bytes += "abcd";
    for (size_t i = 0; i < payload.size(); ++i) bytes += char(payload[i] ^ bytes[key + i % 4]);
    return bytes;
}
static string receive(Client& c, int opcode = 1) {
    auto h = c.bytes(2);
    assert(static_cast<unsigned char>(h[0]) == 128 + opcode);
    int n = static_cast<unsigned char>(h[1]);
    assert(n < 128);
    if (n == 126) {
        auto len = c.bytes(2);
        n = static_cast<unsigned char>(len[0]) * 256 + static_cast<unsigned char>(len[1]);
    }
    return c.bytes(n);
}
static void closed(Client& c, int expected) {
    auto message = receive(c, 8);
    assert(message.size() >= 2);
    assert(static_cast<unsigned char>(message[0]) * 256 + static_cast<unsigned char>(message[1]) == expected);
    c.send(frame(message, 8));
    assert(c.until_closed().empty());
}

template <class Test> void fixture(const Process& process, Test test, bool admitted = true) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in local{};
    local.sin_family = AF_INET;
    local.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    assert(::bind(fd, reinterpret_cast<sockaddr*>(&local), sizeof(local)) == 0);
    assert(::listen(fd, 1) == 0);
    socklen_t len = sizeof(local);
    assert(::getsockname(fd, reinterpret_cast<sockaddr*>(&local), &len) == 0);
    std::thread worker([&] {
        int peer = ::accept(fd, nullptr, nullptr);
        assert(peer >= 0);
        xe2::HttpRequest req;
        req.headers = {{"host", "localhost"},
                       {"upgrade", "websocket"},
                       {"connection", "Upgrade"},
                       {"sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ=="},
                       {"sec-websocket-version", "13"}};
        run_socket(peer, req, admitted, process);
        ::close(peer);
    });
    Client c(ntohs(local.sin_port));
    assert(c.response().find("101 Switching Protocols") != string::npos);
    assert(receive(c).find("session.queue_done") != string::npos);
    test(c);
    c.close();
    worker.join();
    ::close(fd);
}

int main() {
    std::signal(SIGPIPE, SIG_IGN);
    string dense = R"({"type":"input.tool_result","content":{"values":[0)";
    for (int i = 0; i < 700; i++) dense += ",0";
    assert(bounded_json(dense + "]}}"));
    const auto tool = frame(dense + "]}}");
    for (int i = 0; i < 3500; i++) dense += ",0";
    assert(!bounded_json(dense + "]}}"));
    const auto init = frame(R"({"type":"session.init","payload":{"xe":{"version":1}}})");
    const auto media = frame(R"({"type":"input.append"})");
    const auto cut = frame(R"({"type":"xe.interrupt","epoch":1})");
    const auto stop = frame(R"({"type":"session.close"})");
    const auto reset = frame(R"({"type":"xe.reset","epoch":2})");
    for (int overflow : {0, 1, 2, 3, 4, 5}) {
        std::promise<void> release;
        auto allow = release.get_future();
        int units = 0;
        fixture(
            [&](const JsonVal& cmd) -> Reply {
                auto type = cmd.at("type").str;
                if (type == "input.append") {
                    if (++units == 1) assert(allow.wait_for(4s) == std::future_status::ready);
                    return {{"stale", 1}, {"speech and full text", 1, "boundary"}, {"receipt"}};
                }
                return {{type}};
            },
            [&](Client& c) {
                c.send(init);
                assert(receive(c) == "session.init");
                c.send(media + media + media + media + media);
                if (overflow != 5)
                    for (int i = 0; i < 8; ++i) c.send(tool);
                if (overflow == 3)
                    c.send(frame(R"({"type":"xe.reset","epoch":1})" + string(4096, ' ')));
                else
                    c.send(cut + reset);
                if (overflow) {
                    if (overflow == 1) c.send(media);
                    if (overflow == 2) c.send(cut);
                    if (overflow == 4) c.send(tool);
                    if (overflow == 5)
                        c.send(frame(R"({"type":"input.tool_result.delta"})" + string(12288, ' ')));
                    assert(receive(c).find("input_overflow") != string::npos);
                    release.set_value();
                    closed(c, 1013);
                } else {
                    // Pong establishes that the I/O thread consumed the cut while
                    // the model was still blocked on the first input.
                    c.send(frame("barrier", 9));
                    assert(receive(c, 10) == "barrier");
                    c.send(stop);
                    release.set_value();
                    for (int i = 0; i < 5; ++i) {
                        assert(receive(c) == "boundary");
                        assert(receive(c) == "receipt");
                    }
                    for (int i = 0; i < 8; ++i) assert(receive(c) == "input.tool_result");
                    assert(receive(c) == "xe.interrupt");
                    assert(receive(c) == "xe.reset");
                    assert(receive(c) == "session.close");
                    closed(c, 1000);
                }
            });
        assert(units == (overflow ? 1 : 5));
    }
    for (auto body : {R"({"nested":[{"result":1e999}]})", R"({"value":"\x20"})",
                      R"({"value":"\ud800"})", "{\"control\":\"a\nb\"}"}) {
        fixture(
            [](const JsonVal& cmd) -> Reply {
                assert(cmd.at("type").str == "session.init");
                return {{"ready"}};
            },
            [&](Client& c) {
                c.send(init);
                assert(receive(c) == "ready");
                c.send(frame(string(R"({"type":"input.tool_result","content":)") + body + "}"));
                assert(receive(c).find("invalid_request") != string::npos);
                closed(c, 1008);
            });
    }
    auto unused = [](const JsonVal&) -> Reply {
        assert(false);
        return {};
    };
    for (auto invalid : {frame("{}", 2), frame(R"({"type":"session.init","type":"session.init"})"), media})
        fixture(unused, [&](Client& c) {
            c.send(invalid);
            assert(receive(c).find("invalid_request") != string::npos);
            closed(c, invalid[0] == char(130) ? 1003 : 1008);
        });
    fixture(
        unused,
        [&](Client& c) {
            assert(receive(c).find("worker_busy") != string::npos);
            closed(c, 1013);
        },
        false);
    fixture([](const JsonVal&) -> Reply { throw ProtocolError{"rejected", "owner rejected the message"}; },
            [&](Client& c) {
                c.send(init);
                assert(receive(c).find("rejected") != string::npos);
                closed(c, 1008);
            });
    // Peer loss still joins the owner before the model lease is released.
    std::promise<void> started;
    bool complete = false;
    fixture(
        [&](const JsonVal&) -> Reply {
            started.set_value();
            std::this_thread::sleep_for(20ms);
            complete = true;
            return {{"ignored"}};
        },
        [&](Client& c) {
            c.send(init);
            assert(started.get_future().wait_for(2s) == std::future_status::ready);
        });
    assert(complete);
    std::puts("PASS realtime FIFO, control quota, suppression, overload, invalid messages and disconnect");
}
#else
int main() { std::puts("SKIP realtime transport requires Linux and Boost 1.81+ headers"); }
#endif
