// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

// Linux only. One router connection thread owns both fds. Frames remain
// opaque, masked in the client direction, and are parsed by the worker.
#include "realtime_upgrade.hpp"
#include "router_config.hpp"

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <filesystem>
#include <poll.h>
#include <sys/socket.h>

namespace xe2::router::live {

inline bool check_assets(const ProfileSpec& profile, std::string& error) {
    namespace fs = std::filesystem;
    if (!realtime_profile(profile)) return true;
    auto bad = [&](const std::string& detail) {
        error = "profile '" + profile.id + "': " + detail;
        return false;
    };
    if (profile.devices.size() != 1) return bad("MiniCPM realtime requires one device");
    std::error_code ec;
    auto file = [&](const fs::path& path) {
        if (!fs::is_regular_file(path, ec) || ec) return false;
        auto size = fs::file_size(path, ec);
        return !ec && size > 0;
    };
    // Validate explicit assets before a transition. The worker remains
    // responsible for complete checkpoint and tensor validation.
    fs::path config = fs::path(profile.model) / "config.json";
    std::map<std::string, std::string> values;
    if (!validate_worker_args(profile.args, error, &values)) return false;
    for (const auto& [flag, value] : values) {
        fs::path path(value);
        if (flag == "--minicpm-voice" || flag == "--minicpm-vad") {
            if (!file(path)) return bad("missing or empty " + flag + " file");
        } else if (flag == "--minicpm-asr") {
            for (const char* name :
                 {"model.safetensors", "config.json", "processor_config.json", "tokenizer.json"})
                if (!file(path / name)) return bad(std::string("missing or empty Nano ") + name);
        } else if (flag == "--base-metadata") {
            if (!file(path / "config.json")) return bad("missing --base-metadata config.json");
            if (!file(config)) config = path / "config.json";
        }
    }
    if (!file(config)) return bad("missing config.json");
    const auto length = fs::file_size(config, ec);
    if (ec || length > (8u << 20)) return bad("invalid config.json size");
    std::ifstream in(config, std::ios::binary);
    std::string text(length, '\0');
    if (!in.read(text.data(), text.size())) return bad("cannot read config.json");
    try {
        if (JsonParser::parse_document(text, true).at("model_type").str != "minicpmo")
            return bad("expected minicpmo model_type");
    } catch (const std::exception&) {
        return bad("invalid model config.json");
    }
    return true;
}

inline bool valid_header(std::string_view name, std::string_view value) {
    constexpr std::string_view token =
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!#$%&'*+-.^_\x60|~";
    if (name.empty() || name.find_first_not_of(token) != std::string_view::npos) return false;
    for (unsigned char c : value)
        if ((c < 32 && c != '\t') || c == 127) return false;
    return true;
}

// Rebuild both HTTP messages from validated fields. Do not copy client
// credentials, cookies, arbitrary options, extensions or the alias. Only
// a verified 101 permits any client payload to reach the worker.
inline std::string upgrade_request(int port, const std::string& token, const std::string& key,
                                   const realtime::Query& query) {
    std::string target = "/v1/realtime";
    if (query.contains("mode")) target += "?mode=" + query.at("mode");
    if (query.contains("ref_audio_lang")) {
        target += query.contains("mode") ? "&ref_audio_lang=" : "?ref_audio_lang=";
        target += query.at("ref_audio_lang");
    }
    std::string wire = "GET " + target + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port);
    if (!token.empty()) wire += "\r\nAuthorization: Bearer " + token;
    return wire +
           "\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\n"
           "Sec-WebSocket-Protocol: map.realtime\r\nSec-WebSocket-Key: " +
           key + "\r\n\r\n";
}

inline std::string upgrade_response(std::string_view head) {
    auto line = [&] {
        auto sep = head.find("\r\n");
        auto part = head.substr(0, sep);
        head.remove_prefix(sep == head.npos ? head.size() : sep + 2);
        return part;
    };
    if (!line().starts_with("HTTP/1.1 101 ")) return {};
    std::map<std::string, std::string> headers;
    while (!head.empty()) {
        auto h = line();
        if (h.empty()) break;
        auto colon = h.find(':');
        if (colon == h.npos || !valid_header(h.substr(0, colon), h.substr(colon + 1))) return {};
        std::string key(h.substr(0, colon));
        auto lower = [](unsigned char c) { return static_cast<char>(std::tolower(c)); };
        std::transform(key.begin(), key.end(), key.begin(), lower);
        auto val = h.substr(colon + 1);
        while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) val.remove_prefix(1);
        while (!val.empty() && (val.back() == ' ' || val.back() == '\t')) val.remove_suffix(1);
        auto [it, ok] = headers.emplace(key, val);
        if (!ok) return {};
        if (key == "connection" || key == "upgrade")
            std::transform(it->second.begin(), it->second.end(), it->second.begin(), lower);
    }
    // The client validates the nonce response. Never negotiate extensions
    // in the relay or forward worker headers into the browser.
    const auto& accept = headers["sec-websocket-accept"];
    if (headers["upgrade"] != "websocket" || headers["connection"] != "upgrade" ||
        headers["sec-websocket-protocol"] != "map.realtime" || headers.contains("sec-websocket-extensions") ||
        headers.contains("content-length") || headers.contains("transfer-encoding") || accept.size() != 28 ||
        !accept.ends_with('=') ||
        accept.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+/") != 27)
        return {};
    return "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
           "Sec-WebSocket-Protocol: map.realtime\r\nSec-WebSocket-Accept: " +
           accept + "\r\n\r\n";
}

using Clock = std::chrono::steady_clock;

struct Pipe {
    std::array<char, 32768> bytes;
    size_t off = 0, end = 0;
    Clock::time_point progress = Clock::now();
    bool pending() const { return end > off; }
};

inline bool retryable() { return errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK; }

// A pending write disables reads only in that direction. Retire each
// direction independently. An EOF or EPIPE must not swallow a queued
// session.closed, protocol error, or WebSocket close on the reverse path.
inline void relay(int client, int worker, std::array<Pipe, 2>& pipes, const std::atomic<bool>& stop) {
    using namespace std::chrono_literals;
    const int fd[2] = {client, worker};
    auto activity = Clock::now();
    auto drain_until = Clock::time_point::max();
    bool finished[2]{};
    auto finish = [&](int source) {
        finished[source] = true;
        pipes[source].off = pipes[source].end = 0;
        // The last buffered bytes from this source are fully written or
        // their destination has failed. Propagate only this half-close.
        ::shutdown(fd[1 - source], SHUT_WR);
        drain_until = std::min(drain_until, Clock::now() + 3s);
    };
    while (!stop.load(std::memory_order_relaxed) && !(finished[0] && finished[1])) {
        const auto now = Clock::now();
        if (now - activity > 45s || now >= drain_until) return;
        pollfd fds[2]{};
        for (int i = 0; i < 2; ++i) {
            if (pipes[i].pending() && now - pipes[i].progress > 10s) return;
            if (!finished[i] && !pipes[i].pending()) fds[i].events |= POLLIN;
            if (pipes[1 - i].pending()) fds[i].events |= POLLOUT;
            fds[i].fd = fds[i].events ? fd[i] : -1;
        }
        if (::poll(fds, 2, 100) < 0) {
            if (errno == EINTR) continue;
            return;
        }
        for (int i = 0; i < 2; ++i) {
            const short events = fds[i].revents;
            if (!events) continue;
            if (events & POLLNVAL) return;
            // POLLHUP and POLLERR can coincide with readable bytes. Always
            // attempt recv() before deciding whether the source is done.
            auto& in = pipes[i];
            if (!finished[i] && !in.pending() && (events & (POLLIN | POLLHUP | POLLERR))) {
                auto n = ::recv(fd[i], in.bytes.data(), in.bytes.size(), MSG_DONTWAIT);
                if (n > 0) {
                    in.off = 0;
                    in.end = size_t(n);
                    activity = in.progress = Clock::now();
                } else if (!n || (errno != EINTR && (!retryable() || (events & (POLLHUP | POLLERR))))) {
                    finish(i);
                }
            }
            auto& out = pipes[1 - i];
            if (out.pending() && (events & (POLLOUT | POLLHUP | POLLERR))) {
                auto n =
                    ::send(fd[i], out.bytes.data() + out.off, out.end - out.off, MSG_DONTWAIT | MSG_NOSIGNAL);
                if (n > 0) {
                    out.off += size_t(n);
                    activity = out.progress = Clock::now();
                } else if (!n || (errno != EINTR && (!retryable() || (events & (POLLHUP | POLLERR))))) {
                    finish(1 - i);
                }
            }
        }
    }
}

// Return false only on worker failure while an HTTP reply is still
// appropriate. A cancelled handshake or upgraded socket gets no HTTP error.
inline bool proxy(int client, int worker, std::string_view request, const std::atomic<bool>& stop) {
    using namespace std::chrono_literals;
    const auto deadline = Clock::now() + 5s;
    std::array<Pipe, 2> pipes;
    auto& inbound = pipes[1];
    size_t used = 0;
    constexpr size_t max_header = 8192;
    while (!stop.load(std::memory_order_relaxed) && Clock::now() < deadline) {
        pollfd fds[2]{{worker, short(request.empty() ? POLLIN : POLLOUT), 0}, {client, POLLIN, 0}};
        const int ready = ::poll(fds, 2, 100);
        if (!ready || (ready < 0 && errno == EINTR)) continue;
        // No pipelined bytes are valid before the upgrade response. This
        // also catches FIN/reset without waiting out the worker timeout.
        if (fds[1].revents || stop.load(std::memory_order_relaxed)) return true;
        const auto& fd = fds[0];
        if (ready < 0 || (fd.revents & POLLNVAL)) return false;
        if (!request.empty()) {
            auto n = ::send(worker, request.data(), request.size(), MSG_NOSIGNAL | MSG_DONTWAIT);
            if (n > 0)
                request.remove_prefix(size_t(n));
            else if (!n || !retryable() || (fd.revents & POLLHUP))
                return false;
            continue;
        }
        auto n = ::recv(worker, inbound.bytes.data() + used, max_header - used, MSG_DONTWAIT);
        if (n < 0 && retryable() && !(fd.revents & POLLHUP)) continue;
        if (n <= 0) return false;
        used += size_t(n);
        std::string_view reply(inbound.bytes.data(), used);
        auto sep = reply.find("\r\n\r\n");
        if (sep == reply.npos) {
            if (used == max_header) return false;
            continue;
        }
        auto accepted = upgrade_response(reply.substr(0, sep));
        if (accepted.empty()) return false;
        // The worker can send session.queue_done in the very same packet.
        accepted.append(reply.substr(sep + 4));
        std::copy(accepted.begin(), accepted.end(), inbound.bytes.begin());
        inbound.end = accepted.size();
        inbound.progress = Clock::now();
        relay(client, worker, pipes, stop);
        return true;
    }
    return stop.load(std::memory_order_relaxed);
}

} // namespace xe2::router::live
