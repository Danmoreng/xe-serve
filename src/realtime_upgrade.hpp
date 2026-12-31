// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>

namespace xe2::realtime {

// Extend the normal short-request FIFO with exclusive, long-lived ownership.
// Count ordinary requests before they enter the queue or start SSE. This
// makes a live call mutually exclusive with HTTP inference even under races.
class Admission {
    mutable std::mutex mu;
    int requests = 0;
    bool live = false;

  public:
    bool busy() const {
        std::lock_guard lock(mu);
        return live || requests != 0;
    }
    class Lease {
        Admission* gate = nullptr;

      public:
        Lease(Admission& owner, bool exclusive) {
            std::lock_guard lock(owner.mu);
            if (owner.live || (exclusive && owner.requests)) return;
            gate = &owner;
            ++gate->requests;
            gate->live = exclusive;
        }
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        explicit operator bool() const { return gate != nullptr; }
        ~Lease() {
            if (!gate) return;
            std::lock_guard lock(gate->mu);
            --gate->requests;
            gate->live = false;
        }
    };
};

using Query = std::map<std::string, std::string>;

inline bool parse_query(std::string_view raw, Query& result) {
    if (raw.size() > 1024) return false;
    auto hex = [](char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    result.clear();
    while (!raw.empty()) {
        auto sep = raw.find('&');
        auto part = raw.substr(0, sep);
        auto eq = part.find('=');
        if (eq == std::string_view::npos || eq == 0 || eq + 1 == part.size()) return false;
        std::string key(part.substr(0, eq)), value;
        if (key != "model" && key != "mode" && key != "ref_audio_lang") return false;
        for (size_t i = eq + 1; i < part.size(); ++i) {
            unsigned char c = part[i];
            if (c == '%') {
                if (i + 2 >= part.size()) return false;
                int a = hex(part[i + 1]), b = hex(part[i + 2]);
                if (a < 0 || b < 0) return false;
                c = static_cast<unsigned char>(a * 16 + b);
                i += 2;
            }
            if (c < 0x21 || c >= 0x7f || c == '?' || c == '#' || c == '&') return false;
            value += static_cast<char>(c);
        }
        if (!result.emplace(key, value).second) return false;
        if (sep == std::string_view::npos) break;
        raw.remove_prefix(sep + 1);
        if (raw.empty()) return false;
    }
    return (!result.count("mode") || result.at("mode") == "omni" || result.at("mode") == "audio") &&
           (!result.count("ref_audio_lang") || result.at("ref_audio_lang") == "en");
}

// CORS response headers do not govern WebSocket upgrades. Browser clients
// must use the exact configured origin or a loopback origin on this port.
// Non-browser clients still pass through the normal server authentication.
template <class Headers> bool allow_origin(const Headers& headers, int port, const std::string& allowed) {
    auto o = headers.find("origin");
    if (o == headers.end()) return true;
    if (!allowed.empty() && allowed != "*" && o->second == allowed) return true;
    if (!headers.count("host")) return false;
    const auto& host = headers.at("host");
    auto suffix = ":" + std::to_string(port);
    for (const std::string name : {"localhost", "127.0.0.1", "[::1]"}) {
        if (host != name + suffix && !(port == 80 && host == name)) continue;
        if (o->second == "http://" + host || (port == 80 && o->second == "http://" + name)) return true;
    }
    return false;
}

template <class Headers> bool valid_upgrade(const Headers& headers) {
    auto has = [&](const char* name) { return headers.count(name) && !headers.at(name).empty(); };
    if (!has("host") || !has("upgrade") || !has("connection") || !has("sec-websocket-key") ||
        !has("sec-websocket-version") || !has("sec-websocket-protocol"))
        return false;
    auto token = [](std::string_view list, std::string_view wanted, bool exact = false) {
        while (!list.empty()) {
            auto sep = list.find(',');
            auto part = list.substr(0, sep);
            while (!part.empty() && (part.front() == ' ' || part.front() == '\t')) part.remove_prefix(1);
            while (!part.empty() && (part.back() == ' ' || part.back() == '\t')) part.remove_suffix(1);
            bool match = part.size() == wanted.size();
            for (size_t j = 0; match && j < part.size(); ++j) {
                char c = part[j];
                match = (!exact && c >= 'A' && c <= 'Z' ? c + 32 : c) == wanted[j];
            }
            if (match) return true;
            if (sep == std::string_view::npos) break;
            list.remove_prefix(sep + 1);
        }
        return false;
    };
    const auto& key = headers.at("sec-websocket-key");
    return token(headers.at("connection"), "upgrade") && token(headers.at("upgrade"), "websocket") &&
           token(headers.at("sec-websocket-protocol"), "map.realtime", true) &&
           headers.at("sec-websocket-version") == "13" && key.size() == 24 &&
           key.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+/") == 22 &&
           key.ends_with("==") && std::string_view("AQgw").find(key[21]) != std::string_view::npos;
}
} // namespace xe2::realtime
