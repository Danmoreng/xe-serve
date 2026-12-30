// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Raw-socket client for the GPU-free HTTP tests: one connection, byte-exact requests, SSE events.
#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <cassert>
#include <chrono>
#include <string>
#include <string_view>
#include <thread>

namespace http_test {

using namespace std::chrono_literals;

inline int test_port() {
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
    // Read exactly n bytes, including any WebSocket frame coalesced with 101.
    std::string bytes(size_t n) {
        while (unread_.size() < n) read_some();
        auto out = unread_.substr(0, n);
        unread_.erase(0, n);
        return out;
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

inline std::string post(std::string_view body, std::string_view path = "/v1/completions", bool close = false) {
    return "POST " + std::string(path) + " HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
           std::to_string(body.size()) + "\r\n" + (close ? "Connection: close\r\n" : "") +
           "\r\n" + std::string(body);
}

inline constexpr std::string_view health = "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n";

} // namespace http_test
