// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "http_server.hpp"
#include "model_residency.hpp"
#include "thinking_budget.hpp"
#include "qwen4_vision.hpp"
#include "anthropic_api.hpp"
#include "gemma_tool_format.hpp"
#include "mistral_tool_constraint.hpp"
#include "http_connection.hpp"
#include "realtime_upgrade.hpp"
#include "http_metrics.hpp"
#include "http_observability.hpp"
#include "http_sse.hpp"
#include "http_worker_pool.hpp"
#include "sampling_filter_json.hpp"
#include "json_mini.hpp"
#include "response_history.hpp"
#include "responses_api.hpp"
#include "tool_loop_guard.hpp"
#include "web_ui_asset.hpp"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace {

// Shutdown flag written from a signal handler and read from every connection thread. It must be a
// lock-free atomic: that is the only object the C++ standard lets a handler and other threads share
// without a data race, and a plain volatile integer gives no such guarantee.
auto& g_stop_server = xe2::serve_stop;

bool stop_requested() {
    return g_stop_server.load(std::memory_order_relaxed) != 0;
}

using xe2::to_lower_ascii;

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

// Request headers a browser may send cross-origin. The official OpenAI and Anthropic SDKs add the
// x-stainless-* family (platform, runtime, retry, timeout), anthropic-* and openai-* headers to every call,
// so a preflight that omits them blocks the SDK before the request is made. Access-Control-Allow-Headers
// has no prefix wildcard, so a preflight echoes the requested names once every one of them is allowed.
const char* const kCorsDefaultHeaders =
    "Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta, anthropic-dangerous-direct-browser-access, "
    "openai-organization, openai-project";

bool cors_header_allowed(const std::string& lower_name) {
    static const char* const exact[] = {"content-type", "authorization", "x-api-key", "anthropic-version", "anthropic-beta",
                                        "anthropic-dangerous-direct-browser-access", "openai-organization", "openai-project"};
    for (const char* e : exact) if (lower_name == e) return true;
    constexpr std::string_view stainless = "x-stainless-";
    if (lower_name.size() <= stainless.size() || lower_name.compare(0, stainless.size(), stainless) != 0) return false;
    for (char c : lower_name) {
        if (!(std::islower((unsigned char)c) || std::isdigit((unsigned char)c) || c == '-')) return false;
    }
    return true;
}

// Value for Access-Control-Allow-Headers on a preflight: the requested list when every name is allowed,
// else the fixed list (the browser then refuses the unlisted header, as before).
std::string cors_preflight_allow_headers(const std::string& requested) {
    std::string echoed;
    std::istringstream names(requested);
    std::string name;
    while (std::getline(names, name, ',')) {
        const size_t b = name.find_first_not_of(" \t"), e = name.find_last_not_of(" \t");
        if (b == std::string::npos) continue;
        name = name.substr(b, e - b + 1);
        if (!cors_header_allowed(to_lower_ascii(name))) return kCorsDefaultHeaders;
        echoed += (echoed.empty() ? "" : ", ") + name;
    }
    return echoed.empty() ? std::string(kCorsDefaultHeaders) : echoed;
}

// The origin is whatever --cors-origin names, unchanged; with none configured no CORS header is sent.
std::string build_cors_headers(const std::string& cors_origin, const std::string& allow_headers = kCorsDefaultHeaders,
                               bool preflight = false) {
    if (cors_origin.empty()) return "";
    return "Access-Control-Allow-Origin: " + cors_origin + "\r\n"
           "Access-Control-Allow-Headers: " + allow_headers + "\r\n"
           "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" +
           (preflight
                ? "Access-Control-Max-Age: 600\r\nVary: Access-Control-Request-Headers\r\n"
                : "Access-Control-Expose-Headers: X-Xe-Exact, X-Xe-Exact-Reason, X-Xe-Cache-Status, "
                  "X-Xe-Cache-Matched, X-Xe-Cache-Miss-Pos, X-Xe-Cache-Miss-Reason, X-Xe-Context-Limit, "
                  "X-Xe-Context-Used, X-Xe-Context-Remaining, X-Xe-Context-Pressure, X-Xe-Compact-Recommended\r\n");
}

bool send_http_body(int fd, int status, const char* status_text, const std::string& body,
                    const std::string& cors_origin, const char* content_type, bool keep_alive = false,
                    const std::string& extra_headers = "") {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << build_cors_headers(cors_origin)
        << extra_headers
        << (keep_alive ? "Connection: keep-alive\r\nKeep-Alive: timeout=60, max=100\r\n" : "Connection: close\r\n")
        << "\r\n" << body;
    return send_str(fd, oss.str());
}

bool send_http_json(int fd, int status, const char* status_text, const std::string& body,
                    const std::string& cors_origin, bool keep_alive = false,
                    const std::string& extra_headers = "") {
    return send_http_body(fd, status, status_text, body, cors_origin, "application/json; charset=utf-8",
                          keep_alive, extra_headers);
}

const char* prefix_cache_status_str(PrefixCacheResult r) {
    switch (r) {
        case PrefixCacheResult::Live:     return "live";
        case PrefixCacheResult::Snapshot: return "snapshot";
        case PrefixCacheResult::Miss:     return "miss";
        default:                          return "disabled";
    }
}

// Why the served path is outside the greedy parity guarantee, or nullptr when it is covered.
// Derived from what ran (backend stats + the request's own sampling), never from CLI flags:
// a drafter flag on a sampled request must not claim exactness.
const char* response_inexact_reason(const GenerateStats& st, const xe2::SamplingParams& sp) {
    if (!st.inexact_reason.empty()) return st.inexact_reason.c_str();
    if (sp.temperature > 0.0f) return "sampling";
    return nullptr;
}

struct ContextBudget {
    int max_seq = 0;
    int kv_pool_capacity = 0;    // 0 when not reported or no unified KV pool
    int effective_max_seq = 0;   // min(max_seq, kv_pool_capacity) when kv_pool_capacity > 0
    int kv_pool_free = -1;       // live free tokens in the pool (-1 when not reported)
    int kv_pool_used = -1;       // live used tokens in the pool (-1 when not reported)
    double compact_threshold = 0.0;
    int compact_at_tokens = 0;   // 0 when disabled
};

ContextBudget compute_context_budget(const HttpServerConfig& cfg) {
    ContextBudget b;
    b.max_seq = cfg.max_seq > 0 ? cfg.max_seq : 0;
    b.effective_max_seq = b.max_seq;
    if (cfg.kv_pool_capacity_tokens) {
        const int pool = cfg.kv_pool_capacity_tokens();
        if (pool > 0) {
            b.kv_pool_capacity = pool;
            if (b.effective_max_seq == 0 || pool < b.effective_max_seq) b.effective_max_seq = pool;
        }
    }
    if (cfg.kv_pool_free_tokens) {
        const int free_tok = cfg.kv_pool_free_tokens();
        if (free_tok >= 0) {
            const int cap = (b.kv_pool_capacity > 0) ? b.kv_pool_capacity : b.effective_max_seq;
            b.kv_pool_free = (cap > 0 && free_tok > cap) ? cap : free_tok;
            b.kv_pool_used = (cap > b.kv_pool_free) ? (cap - b.kv_pool_free) : 0;
        }
    }
    if (cfg.compact_threshold > 0.0 && cfg.compact_threshold <= 1.0 && b.effective_max_seq > 0) {
        b.compact_threshold = cfg.compact_threshold;
        const int at = (int)std::floor((double)b.effective_max_seq * b.compact_threshold);
        b.compact_at_tokens = std::clamp(at, 1, b.effective_max_seq);
    }
    return b;
}

std::string build_context_headers(const ContextBudget& b, int used_tokens) {
    if (b.effective_max_seq <= 0) return "";
    const int used = used_tokens > 0 ? used_tokens : 0;
    const int remaining = (b.effective_max_seq > used) ? (b.effective_max_seq - used) : 0;
    const double ratio = std::clamp((double)used / (double)b.effective_max_seq, 0.0, 1.0);
    char pbuf[24];
    std::snprintf(pbuf, sizeof(pbuf), "%.3f", ratio);
    std::string h = "X-Xe-Context-Limit: " + std::to_string(b.effective_max_seq) + "\r\n" +
                    "X-Xe-Context-Used: " + std::to_string(used) + "\r\n" +
                    "X-Xe-Context-Remaining: " + std::to_string(remaining) + "\r\n" +
                    "X-Xe-Context-Pressure: " + std::string(pbuf) + "\r\n";
    if ((b.compact_at_tokens > 0 && used >= b.compact_at_tokens) || used >= b.effective_max_seq) {
        h += "X-Xe-Compact-Recommended: true\r\n";
    }
    return h;
}

// Headers of a completed non-streaming generation: X-Xe-Exact always, X-Xe-Cache-* when the
// prefix cache is enabled, and X-Xe-Context-* budget/compaction signals. Streaming responses send
// X-Xe-Context-* on the initial SSE header using prompt_tokens (before decode starts).
std::string build_generation_headers(const HttpServerConfig& cfg, const GenerateStats& st, const xe2::SamplingParams& sp) {
    std::string h;
    if (const char* reason = response_inexact_reason(st, sp)) {
        h += "X-Xe-Exact: false\r\nX-Xe-Exact-Reason: ";
        h += reason;
        h += "\r\n";
    } else {
        h += "X-Xe-Exact: true\r\n";
    }
    if (st.prefix_result != PrefixCacheResult::Disabled) {
        h += "X-Xe-Cache-Status: ";
        h += prefix_cache_status_str(st.prefix_result);
        h += "\r\nX-Xe-Cache-Matched: " + std::to_string(st.cached_tokens) + "\r\n";
        if (st.prefix_result == PrefixCacheResult::Miss && st.cache_miss_pos >= 0) {
            h += "X-Xe-Cache-Miss-Pos: " + std::to_string(st.cache_miss_pos) + "\r\n";
            if (!st.cache_miss_reason.empty()) {
                h += "X-Xe-Cache-Miss-Reason: " + st.cache_miss_reason + "\r\n";
            }
        }
    }
    if (st.vision_ms > 0.0) {
        char vbuf[32];
        std::snprintf(vbuf, sizeof(vbuf), "%.2f", st.vision_ms);
        h += "X-Xe-Vision-Ms: ";
        h += vbuf;
        h += "\r\n";
    }
    h += build_context_headers(compute_context_budget(cfg), st.prompt_tokens + st.completion_tokens);
    return h;
}

void send_http_error(int fd, int status, const char* status_text, const std::string& message,
                     const std::string& cors_origin, const char* type = "invalid_request_error") {
    std::string body = "{\"error\":{\"message\":" + json_escape(message) +
                       ",\"type\":" + json_escape(type) + "}}";
    send_http_json(fd, status, status_text, body, cors_origin);
}

// 401 for a missing or wrong API key. One message for both cases: the response must not tell a
// caller whether a key was close.
void send_http_unauthorized(int fd, const std::string& cors_origin) {
    const std::string body =
        "{\"error\":{\"message\":\"Missing or invalid API key (expected 'Authorization: Bearer <key>')\","
        "\"type\":\"authentication_error\",\"code\":\"invalid_api_key\"}}";
    std::ostringstream oss;
    oss << "HTTP/1.1 401 Unauthorized\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "WWW-Authenticate: Bearer\r\n"
        << build_cors_headers(cors_origin)
        << "Connection: close\r\n\r\n"
        << body;
    send_str(fd, oss.str());
}

bool send_sse_headers(int fd, const std::string& cors_origin, const std::string& extra_headers = "") {
    std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n"
        "X-Accel-Buffering: no\r\n" +
        build_cors_headers(cors_origin) +
        extra_headers +
        "\r\n";
    return send_str(fd, hdr);
}

using xe2::HttpRequest;

bool is_health_path(const std::string& path) { return path == "/health" || path == "/v1/health"; }

bool residency_route(const std::string& path) {
    return path == "/v1/residency" || path == "/v1/load" || path == "/v1/unload";
}

bool controller_authorized(const HttpRequest& req, const ModelResidency& model) {
    const auto key = req.headers.find("x-xe-residency-key");
    return !req.headers.contains("origin") && key != req.headers.end() &&
           xe2::proto::constant_time_equal(key->second, model.key);
}

// Cheap read-only routes that a watchdog or a scraper polls. They are answered even while every worker is busy.
bool is_probe_path(const std::string& path) { return is_health_path(path) || path == "/metrics"; }

bool is_ui_path(const std::string& path) {
    return path == "/" || path == "/ui" || path == "/ui/";
}

// Routes that answer without credentials even when --api-key is set: CORS preflight, the health probe,
// and the static chat page (whose own API calls still require the key).
bool is_public_route(const HttpRequest& req) {
    return req.method == "OPTIONS" ||
           (req.method == "GET" && (is_health_path(req.path) || is_ui_path(req.path)));
}

constexpr size_t kMaxHeaderBytes = 64 * 1024;
constexpr size_t kMaxBodyBytes = 16 * 1024 * 1024;
// Budgets for reading one request. The per-recv socket timeout alone lets a trickle feed hold a worker
// thread for as long as it likes; these bound it (HttpServerConfig documents the defaults).
struct ReadLimits {
    double header_seconds = 60.0;  // until the request line and headers are complete
    double request_seconds = 300.0; // until the body is complete (counted from the start of the read)
};

// Returns 0 on success, or HTTP status code (400/408/413, 503 while the server is stopping) on error.
int read_http_request(int fd, HttpRequest& req, std::string& read_ahead, size_t max_body_bytes = kMaxBodyBytes,
                      const std::string& api_key = "", const ReadLimits& limits = {},
                      const ModelResidency* residency = nullptr, bool realtime = false) {
    std::string raw;
    raw.swap(read_ahead);
    raw.reserve(16384);
    char buf[65536];
    size_t hdr_end = raw.find("\r\n\r\n");
    const auto t_start = std::chrono::steady_clock::now();
    bool headers_done = false;
    auto read_expired = [&]() {
        const double budget = headers_done ? limits.request_seconds : limits.header_seconds;
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() > budget;
    };
    // Waits for the next bytes in short slices so a shutdown is noticed even when the peer never
    // sends anything (a blocking recv would hold its thread, and the drain, for the socket timeout).
    // Returns 0 with n > 0 on data, otherwise the HTTP status to reply with.
    auto recv_step = [&](ssize_t& n) -> int {
        while (true) {
            if (stop_requested()) return 503;
            if (read_expired()) return 408;
            pollfd pfd{fd, POLLIN, 0};
            int pr = ::poll(&pfd, 1, 200);
            if (pr < 0) {
                if (errno == EINTR) continue;
                return 400;
            }
            if (pr == 0) continue;
            n = ::recv(fd, buf, sizeof(buf), 0);
            return n > 0 ? 0 : 400;
        }
    };

    while (hdr_end == std::string::npos) {
        ssize_t n = 0;
        int st = recv_step(n);
        if (st != 0) return st;
        raw.append(buf, (size_t)n);
        hdr_end = raw.find("\r\n\r\n");
        if (hdr_end == std::string::npos && raw.size() > kMaxHeaderBytes) return 413;
    }
    if (hdr_end > kMaxHeaderBytes) return 413;
    headers_done = true;

    std::string hdr_block = raw.substr(0, hdr_end);
    std::string rest = raw.substr(hdr_end + 4);

    size_t line_end = hdr_block.find("\r\n");
    std::string req_line = (line_end == std::string::npos) ? hdr_block : hdr_block.substr(0, line_end);
    bool http11 = false;
    {
        std::istringstream iss(req_line);
        std::string version, extra;
        if (!(iss >> req.method >> req.path >> version) || iss >> extra) return 400;
        if (version != "HTTP/1.1" && version != "HTTP/1.0") return 400;
        http11 = version == "HTTP/1.1";
        req.keep_alive = http11;
        size_t qpos = req.path.find('?');
        req.has_query = qpos != std::string::npos;
        if (req.has_query) {
            if (realtime && req.path.compare(0, qpos, "/v1/realtime") == 0)
                req.realtime_query = req.path.substr(qpos + 1);
            req.path.resize(qpos);
        }
    }

    size_t pos = (line_end == std::string::npos) ? hdr_block.size() : line_end + 2;
    while (pos < hdr_block.size()) {
        size_t next = hdr_block.find("\r\n", pos);
        std::string line = (next == std::string::npos) ? hdr_block.substr(pos) : hdr_block.substr(pos, next - pos);
        pos = (next == std::string::npos) ? hdr_block.size() : next + 2;
        if (realtime && (req.path == "/v1/realtime" || req.path == "/v1/realtime/status")) {
            const auto key = to_lower_ascii(line.substr(0, line.find(':')));
            if (req.headers.contains(key) && (key == "host" || key == "origin" ||
                key == "upgrade" || key == "authorization" || key == "x-api-key" ||
                key == "sec-websocket-key" || key == "sec-websocket-version")) return 400;
        }
        if (!xe2::add_request_header(req.headers, line)) return 400;
    }
    if (auto it = req.headers.find("connection"); it != req.headers.end())
        req.keep_alive = req.keep_alive && !xe2::connection_closes(it->second);

    // A caller that cannot authenticate never gets its body buffered: one announced 64 MiB upload that
    // is never sent used to hold a worker for the whole read budget. The handler sees the same
    // headers, answers 401 and closes the connection.
    if (!api_key.empty() && !is_public_route(req) && !xe2::proto::is_authorized_headers(req.headers, api_key)) {
        read_ahead.clear();
        req.keep_alive = false;
        return 0;
    }

    // Upgrades are HTTP/1.1 GETs without a body. Do not lose pipelined
    // bytes when switching to WebSocket framing. Wait for 101 first.
    if (realtime && req.path == "/v1/realtime" && req.method != "OPTIONS" && (!http11 || req.method != "GET" || !rest.empty() ||
        req.headers.contains("transfer-encoding") || (req.headers.contains("content-length") &&
        req.headers.at("content-length") != "0"))) return 400;

    if (residency && residency_route(req.path)) {
        req.keep_alive = false;
        if (!controller_authorized(req, *residency)) return 0;
        max_body_bytes = std::min<size_t>(64, max_body_bytes);
    }

    auto te_it = req.headers.find("transfer-encoding");
    bool is_chunked = te_it != req.headers.end();
    if (is_chunked && (to_lower_ascii(te_it->second) != "chunked" || req.headers.contains("content-length")))
        return 400;
    auto ex_it = req.headers.find("expect");
    const bool wants_continue = (ex_it != req.headers.end() &&
                                 to_lower_ascii(ex_it->second).find("100-continue") != std::string::npos);
    // A client that sent Expect: 100-continue waits for this before uploading its body.
    auto send_continue = [&]() -> bool {
        return !wants_continue || send_str(fd, "HTTP/1.1 100 Continue\r\n\r\n");
    };

    if (is_chunked) {
        if (!send_continue()) return 400;
        std::string decoded;
        std::string stream = std::move(rest);
        auto ensure_bytes = [&](size_t need) -> int {
            if (need > max_body_bytes + 2) return 413;
            while (stream.size() < need) {
                ssize_t n = 0;
                int st = recv_step(n);
                if (st != 0) return st;
                stream.append(buf, (size_t)n);
            }
            return 0;
        };
        while (true) {
            size_t crlf = stream.find("\r\n");
            while (crlf == std::string::npos) {
                if (stream.size() > 64) return 400; // chunk-size line too long
                ssize_t n = 0;
                int st = recv_step(n);
                if (st != 0) return st;

                stream.append(buf, (size_t)n);
                crlf = stream.find("\r\n");
            }
            if (crlf > 64) return 400;
            std::string hex = stream.substr(0, crlf);
            size_t semi = hex.find(';');
            if (semi != std::string::npos) hex = hex.substr(0, semi);
            // Trim whitespace around chunk size hex
            size_t hs = 0, he = hex.size();
            while (hs < he && (hex[hs] == ' ' || hex[hs] == '\t')) ++hs;
            while (he > hs && (hex[he - 1] == ' ' || hex[he - 1] == '\t')) --he;
            hex = hex.substr(hs, he - hs);
            if (hex.empty() || hex.size() > 16) return 400;
            for (char ch : hex) {
                if (!std::isxdigit((unsigned char)ch)) return 400;
            }
            size_t chunk_len = 0;
            try {
                size_t idx = 0;
                chunk_len = std::stoull(hex, &idx, 16);
                if (idx != hex.size()) return 400;
            } catch (...) {
                return 400;
            }
            stream.erase(0, crlf + 2);
            if (chunk_len == 0) break;
            // Overflow-safe body limit check
            if (chunk_len > max_body_bytes || decoded.size() > max_body_bytes - chunk_len) return 413;

            int erc = ensure_bytes(chunk_len + 2);
            if (erc != 0) return erc;
            if (stream[chunk_len] != '\r' || stream[chunk_len + 1] != '\n') return 400;
            decoded.append(stream.data(), chunk_len);
            stream.erase(0, chunk_len + 2);
        }
        if (const int st = xe2::read_chunk_trailers(stream, read_ahead, kMaxHeaderBytes, ensure_bytes)) return st;
        req.body = std::move(decoded);
        return 0;
    }

    auto cl_it = req.headers.find("content-length");
    if (cl_it != req.headers.end()) {
        std::string cls = cl_it->second;
        while (!cls.empty() && (cls.back() == ' ' || cls.back() == '\t')) cls.pop_back();
        if (cls.empty()) return 400;
        for (char ch : cls) if (!std::isdigit((unsigned char)ch)) return 400;
        size_t content_len = 0;
        try {
            size_t idx = 0;
            content_len = std::stoull(cls, &idx, 10);
            if (idx != cls.size()) return 400;
        } catch (...) {
            return 400;
        }
        if (content_len > max_body_bytes) return 413;
        if (content_len > rest.size() && !send_continue()) return 400;
        while (rest.size() < content_len) {
            ssize_t n = 0;
            int st = recv_step(n);
            if (st != 0) return st;

            rest.append(buf, (size_t)n);
        }
        req.body.assign(rest, 0, content_len);
        read_ahead = rest.substr(content_len);
    } else {
        read_ahead = std::move(rest);
    }
    return 0;
}

std::string make_request_id(const char* prefix) {
    static std::atomic<uint64_t> counter{1};
    uint64_t n = counter.fetch_add(1);
    uint64_t ts = (uint64_t)std::time(nullptr);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s-%llx-%llx", prefix, (unsigned long long)ts, (unsigned long long)n);
    return std::string(buf);
}

bool is_reasoning_tag_token(const std::string& raw, const std::string& model_family = "") {
    if (raw == "<think>" || raw == "</think>"
        || raw == "[THINK]" || raw == "[/THINK]"
        || raw == "<|channel>" || raw == "<channel|>"
        || raw == "<|content_thinking|>" || raw == "<|content_text|>") {
        return true;
    }
    if (model_family == "muse_glimmer" || model_family == "muse_glimmer_text") {
        return raw == "<|start|>" || raw == "<|message|>" || raw == "<|eom|>";
    }
    return false;
}

// How a family's chat template writes tool calls, and so how the model's output is parsed back.
enum class ToolFormat {
    Qwen,         // <tool_call>...</tool_call> (Qwen4 XML or Hermes JSON body)
    Gemma,        // <|tool_call>call:name{...}<tool_call|>
    GemmaLegacy,  // <|call>call:name{...}<call|>
    DeepSeekDsml, // <｜DSML｜ calls><｜DSML｜ invoke name="..."><｜DSML｜ parameter ...>...</｜DSML｜ calls>
    Glm,          // <tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value>...</tool_call>
    Hy41,         // <tool_call:opensource>name<arg_key:opensource>k</arg_key:opensource><arg_value:opensource>v</arg_value:opensource></tool_call:opensource>
    MistralV15,   // [TOOL_CALLS]name[ARGS]{...}
    MuseAtem,     // <atem:function_calls><atem:invoke name="..."><atem:parameter ...>...</atem:function_calls>
};

constexpr std::string_view kDsml = "\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C";

ToolFormat tool_format_for(const std::string& model_family, const Tokenizer& tok) {
    if (model_family == "gemma4")
        return tok.token_to_id("<|tool_call>") < 0 && tok.token_to_id("<|call>") >= 0 ? ToolFormat::GemmaLegacy
                                                                                       : ToolFormat::Gemma;
    if (model_family == "deepseek_v41" || model_family == "deepseek_v41_text") return ToolFormat::DeepSeekDsml;
    if (model_family == "glm5_next" || model_family == "glm5_next_text") return ToolFormat::Glm;
    if (model_family == "hy_v4_flash") return ToolFormat::Hy41;
    if (model_family == "nemochonk" || model_family == "nemochonk_text" ||
        model_family == "mistral5" || model_family == "mistral_large5") return ToolFormat::MistralV15;
    if (model_family == "muse_glimmer" || model_family == "muse_glimmer_text") return ToolFormat::MuseAtem;
    if (model_family == "nemotron_h" || model_family == "nemotron_h_cascade3") return ToolFormat::Qwen;
    return ToolFormat::Qwen;
}

bool is_tool_tag_token(const std::string& raw, ToolFormat fmt) {
    switch (fmt) {
        case ToolFormat::Qwen: return raw == "<tool_call>" || raw == "</tool_call>";
        case ToolFormat::DeepSeekDsml: return raw == kDsml;
        case ToolFormat::Glm:
            return raw == "<tool_call>" || raw == "</tool_call>" || raw == "<arg_key>" || raw == "</arg_key>" ||
                   raw == "<arg_value>" || raw == "</arg_value>";
        case ToolFormat::Hy41:
            return raw == "<tool_calls:opensource>" || raw == "</tool_calls:opensource>" ||
                   raw == "<tool_call:opensource>" || raw == "</tool_call:opensource>" ||
                   raw == "<arg_key:opensource>" || raw == "</arg_key:opensource>" ||
                   raw == "<arg_value:opensource>" || raw == "</arg_value:opensource>";
        case ToolFormat::MistralV15:
            return raw == "[TOOL_CALLS]" || raw == "[ARGS]" || raw == "[CALL_ID]";
        case ToolFormat::Gemma:
        case ToolFormat::GemmaLegacy:
            return raw == "<|tool_call>" || raw == "<tool_call|>" || raw == "<|call>" || raw == "<call|>" ||
                   raw == xe2::gemma_quote;
        case ToolFormat::MuseAtem:
            return false; // <atem:function_calls> is ordinary BPE text, not a special control token
    }
    return false;
}

std::string make_tool_call_id() {
    static std::atomic<uint64_t> counter{1};
    uint64_t n = counter.fetch_add(1);
    uint64_t ts = (uint64_t)std::time(nullptr);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "call_%llx%04llx", (unsigned long long)(ts & 0xFFFFFFFFULL), (unsigned long long)(n & 0xFFFFULL));
    return std::string(buf);
}

struct ToolParamSchema {
    std::unordered_map<std::string, std::string> param_types;
    // Keep legacy coercion for unions. Only a single explicit container
    // type can justify recovering a duplicated delimiter.
    std::unordered_set<std::string> ambiguous_types{};
};

struct ParsedToolCall {
    int index = 0;
    std::string id;
    std::string name;
    std::string arguments_json;
};

// A Qwen XML call reported while it decodes (ToolCallStreamParser::stream_calls), with the text and whole calls around it,
// in the order the model wrote them. Start: the call's index, id and name, once <function=NAME> names a known tool. Args:
// the next piece of its arguments' JSON, each time a parameter is delimited. End: the call; cut when the output ended
// inside it or its whole body does not parse, and then it holds only the parameters already delimited. The Args pieces
// of a call concatenate to End's arguments_json.
struct ToolStreamEvent {
    enum Kind { Text, Call, Start, Args, End };
    Kind kind = Text;
    std::string text;    // Text: content; Args: the piece
    ParsedToolCall call; // Call: a whole call; Start, Args: index, id, name; End: the call
    bool cut = false;    // End
};

struct ToolParseOut {
    std::string content;
    std::vector<ParsedToolCall> calls;
    std::vector<ToolStreamEvent> events; // only while streaming calls: everything above, in order, plus Start/Args/End
};

std::string ascii_trim(std::string_view in) {
    size_t a = 0, b = in.size();
    while (a < b && (in[a] == ' ' || in[a] == '\t' || in[a] == '\r' || in[a] == '\n')) ++a;
    while (b > a && (in[b - 1] == ' ' || in[b - 1] == '\t' || in[b - 1] == '\r' || in[b - 1] == '\n')) --b;
    return std::string(in.substr(a, b - a));
}

bool is_all_ascii_ws(std::string_view in) {
    for (char c : in) {
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') return false;
    }
    return true;
}

std::string strip_one_outer_newline(std::string_view in) {
    size_t a = 0, b = in.size();
    if (a < b && in[a] == '\r') ++a;
    if (a < b && in[a] == '\n') ++a;
    if (b > a && in[b - 1] == '\n') --b;
    if (b > a && in[b - 1] == '\r') --b;
    return std::string(in.substr(a, b - a));
}

std::string schema_type_of_prop(const JsonVal& prop) {
    if (prop.type != JsonVal::Object || !prop.has("type")) return "";
    const auto& tv = prop.at("type");
    if (tv.type == JsonVal::String) return tv.str;
    if (tv.type == JsonVal::Array) {
        for (const auto& item : tv.arr) {
            if (item.type == JsonVal::String && item.str != "null") return item.str;
        }
    }
    return "";
}

JsonVal coerce_tool_param_value(const std::string& raw, const std::string& declared_type, bool preserve_nested_order = false) {
    JsonVal str_val;
    str_val.type = JsonVal::String;
    str_val.str = raw;

    if (declared_type == "string") return str_val;

    std::string trimmed = ascii_trim(raw);
    if (trimmed.empty()) return str_val;

    auto try_bool = [&](const std::string& t, JsonVal& out_b) -> bool {
        if (t == "true" || t == "True" || t == "TRUE") {
            out_b = JsonVal{}; out_b.type = JsonVal::Bool; out_b.b = true; return true;
        }
        if (t == "false" || t == "False" || t == "FALSE") {
            out_b = JsonVal{}; out_b.type = JsonVal::Bool; out_b.b = false; return true;
        }
        return false;
    };

    if (!declared_type.empty()) {
        JsonVal parsed;
        if (declared_type == "boolean" && try_bool(trimmed, parsed)) return parsed;
        if (declared_type == "null" && (trimmed == "null" || trimmed == "None")) {
            return JsonVal{};
        }
        if (JsonParser::try_parse_strict(trimmed, parsed, false, preserve_nested_order ? JsonParser::Order::All : JsonParser::Order::None)) {
            if ((declared_type == "integer" || declared_type == "number") && parsed.type == JsonVal::Number) return parsed;
            if (declared_type == "boolean" && parsed.type == JsonVal::Bool) return parsed;
            if (declared_type == "array" && parsed.type == JsonVal::Array) return parsed;
            if (declared_type == "object" && parsed.type == JsonVal::Object) return parsed;
            if (declared_type == "null" && parsed.type == JsonVal::Null) return parsed;
        }
        return str_val;
    }

    // Untyped parameter: parse clean JSON / Python booleans, null, objects, arrays, and numbers
    JsonVal bval;
    if (try_bool(trimmed, bval)) return bval;
    if (trimmed == "null" || trimmed == "None") return JsonVal{};
    char c0 = trimmed[0];
    if (c0 == '{' || c0 == '[' || c0 == '-' || (c0 >= '0' && c0 <= '9')) {
        JsonVal parsed;
        if (JsonParser::try_parse_strict(trimmed, parsed, false, preserve_nested_order ? JsonParser::Order::All : JsonParser::Order::None) && parsed.type != JsonVal::String) {
            return parsed;
        }
    }
    return str_val;
}

// The model can stop inside a parameter value and begin another call there: "<parameter=command>\nls\nWait, first:\n
// <tool_call>\n<function=Read>...</function>". Read as part of the value, that call becomes a command nobody wrote. A value
// may also QUOTE a whole call; then the closing tags of the value and of its function follow the quotation. BODY (what
// follows the outer <tool_call>) holds an abandoned call when a call opened inside a value ends and no closing tag of the
// outer one comes after it. A quotation that stops halfway looks the same: its missing closing tags are taken from the
// outer call. So such a body is no call at all, and the inner one is not run either.
bool holds_abandoned_qwen_call(std::string_view body) {
    constexpr std::string_view open = "<tool_call>", fn_open = "<function=", fn_close = "</function>";
    constexpr std::string_view param_open = "<parameter=", param_close = "</parameter>";
    bool in_value = false;                                // of the outer call
    bool in_call = false, in_param = false, ended = false; // of the calls inside that value
    for (size_t at = body.find('<'); at != body.npos; at = body.find('<', at + 1)) {
        const std::string_view rest = body.substr(at);
        if (rest.starts_with(open)) {
            const size_t fn = rest.find_first_not_of(" \t\r\n", open.size());
            if (in_value && fn != rest.npos && rest.substr(fn).starts_with(fn_open)) { in_call = true; in_param = false; }
        } else if (rest.starts_with(param_open)) {
            in_param = in_call;
            in_value = true;
        } else if (rest.starts_with(param_close)) {
            if (!in_param) in_value = in_call = ended = false; // the outer value ends: what stood in it was a quotation
            in_param = false;
        } else if (rest.starts_with(fn_close) && !in_param) {
            ended = in_call; // else the outer function ends, or the tag is text
            in_call = false;
        }
    }
    return ended;
}

// Qwen4 XML. Consume the entire body so a truncated parameter cannot turn into a zero-argument call.
bool parse_xml_tool_call(std::string_view body,
                         const std::unordered_map<std::string, ToolParamSchema>& schemas,
                         ParsedToolCall& out, bool framed = true) {
    if (holds_abandoned_qwen_call(body)) return false;
    constexpr std::string_view fn_open = "<function=", fn_close = "</function>";
    constexpr std::string_view param_open = "<parameter=", param_close = "</parameter>";
    if (!body.starts_with(fn_open) || !body.ends_with(fn_close)) return false;
    body.remove_prefix(fn_open.size());
    body.remove_suffix(fn_close.size());
    const size_t gt = body.find('>');
    if (gt == std::string_view::npos) return false;
    const auto name = ascii_trim(body.substr(0, gt));
    const auto schema = schemas.find(name);
    if (schema == schemas.end()) return false;
    body.remove_prefix(gt + 1);

    // A value may quote the model's own call format. Qwen4 has no control ID for </parameter>, so a
    // closing tag ends its parameter only when the tail is whitespace or a "<parameter=" whose
    // remaining list parses: candidates are tried left to right and the first structurally valid one
    // wins, keeping embedded tags inside the value. Inline (not newline-delimited) values stay strict:
    // an embedded parameter tag never survives.
    const auto& types = schema->second.param_types;
    const auto container_type = [&](const std::string& key) {
        const auto it = types.find(key);
        if (it == types.end()) return JsonVal::Null;
        return it->second == "array" ? JsonVal::Array : it->second == "object" ? JsonVal::Object : JsonVal::Null;
    };
    struct RawParam {
        std::string key;
        std::string_view value;
        bool explicit_close;
        bool own_line;
    };
    std::vector<RawParam> raw;
    const auto parse_params = [&](auto&& self, std::string_view rest) -> bool {
        while (true) {
            const size_t start = rest.find_first_not_of(" \t\r\n");
            if (start == std::string_view::npos) return true;
            rest.remove_prefix(start);
            if (!rest.starts_with(param_open)) return false;
            rest.remove_prefix(param_open.size());
            const size_t param_gt = rest.find('>');
            if (param_gt == std::string_view::npos) return false;
            const std::string key = ascii_trim(rest.substr(0, param_gt));
            if (key.empty() || key.find('<') != std::string::npos ||
                std::any_of(raw.begin(), raw.end(), [&](const RawParam& p) { return p.key == key; })) return false;
            rest.remove_prefix(param_gt + 1);
            const size_t mark = raw.size();
            for (size_t end = rest.find(param_close); end != std::string_view::npos;
                 end = rest.find(param_close, end + param_close.size())) {
                const std::string_view value = rest.substr(0, end);
                const std::string_view rem = rest.substr(end + param_close.size());
                if (value.starts_with('\n') || value.starts_with("\r\n")) {
                    // Multi-line value: a literal closing tag may sit inside it, but the accepted one
                    // must still close its own line. A literal parameter opener survives only inside a
                    // quoted function call; anywhere else it is the malformed repeat it reads as --
                    // unless the model simply omitted this parameter's closer and the embedded opener
                    // names a known, not-yet-collected parameter whose continuation parses whole.
                    if (value.find(param_close) != std::string_view::npos && value.back() != '\n') continue;
                    if (value.find(param_open) != std::string_view::npos &&
                        value.find(fn_open) == std::string_view::npos) {
                        bool recovered = false;
                        for (size_t occ = value.find(param_open); occ != std::string_view::npos;
                             occ = value.find(param_open, occ + 1)) {
                            const size_t eg = value.find('>', occ + param_open.size());
                            if (eg == std::string_view::npos) continue;
                            const std::string ekey = ascii_trim(
                                value.substr(occ + param_open.size(), eg - occ - param_open.size()));
                            if (ekey.empty() || ekey.find('<') != std::string::npos ||
                                !schema->second.param_types.contains(ekey) ||
                                std::any_of(raw.begin(), raw.end(),
                                            [&](const RawParam& p) { return p.key == ekey; })) continue;
                            // Keep the existing missing-close recovery after a complete
                            // container. An opener inside a JSON string cannot start a
                            // new argument: the prefix would be incomplete.
                            if (const auto expected = container_type(key); expected != JsonVal::Null) {
                                if (occ == 0 || value[occ - 1] != '\n') continue;
                                JsonVal prefix;
                                if (!xe2::ToolLoopGuard::try_parse_tool_value(std::string(value.substr(0, occ)), prefix) ||
                                    prefix.type != expected) continue;
                            } else if (occ == 0 || value[occ - 1] != '\n' || occ != value.find(param_open) ||
                                       value.find(param_close) < occ) {
                                // A missing closer can only precede the first
                                // new parameter line. Never absorb an earlier
                                // delimiter or split a quoted inline string.
                                continue;
                            }
                            raw.push_back({key, value.substr(0, occ), false, false});
                            // value is a prefix of rest, so the continuation from the embedded opener
                            // carries the embedded parameter plus everything after the candidate closer.
                            if (self(self, rest.substr(occ))) { recovered = true; break; }
                            raw.resize(mark);
                        }
                        if (recovered) return true;
                        // A literal opener in a container survives only if the
                        // entire value parses as that type below.
                        if (container_type(key) == JsonVal::Null) continue;
                    }
                } else if (value.find(param_close) != std::string_view::npos ||
                           value.find(param_open) != std::string_view::npos) {
                    continue;
                }
                const size_t rem_start = rem.find_first_not_of(" \t\r\n");
                if (rem_start != std::string_view::npos && !rem.substr(rem_start).starts_with(param_open)) continue;
                // A quoted "</parameter><parameter=...>" inside JSON can
                // otherwise look like the start of another real argument.
                if (rem_start != rem.npos && !value.ends_with('\n') && container_type(key) != JsonVal::Null) {
                    JsonVal prefix;
                    if (!xe2::ToolLoopGuard::try_parse_tool_value(std::string(value), prefix) ||
                        prefix.type != container_type(key)) continue;
                }
                raw.push_back({key, value, true, rem.starts_with('\n') || rem.starts_with("\r\n")});
                if (rem_start != std::string_view::npos && !self(self, rem)) { raw.resize(mark); continue; }
                return true;
            }
            raw.resize(mark);
            return false;
        }
    };
    if (!parse_params(parse_params, body)) return false;
    JsonVal args;
    args.type = JsonVal::Object;
    bool repaired = false;
    for (const auto& p : raw) {
        args.key_order.push_back(p.key);
        const auto type = types.find(p.key);
        const auto expected = container_type(p.key);
        const auto value = strip_one_outer_newline(p.value);
        if (expected != JsonVal::Null && (p.value.find(param_close) != p.value.npos ||
                                         p.value.find(param_open) != p.value.npos)) {
            JsonVal parsed;
            if (!xe2::ToolLoopGuard::try_parse_tool_value(value, parsed) || parsed.type != expected) {
                // A complete, independently framed call may contain one extra
                // closing line after a typed JSON value. Never combine this
                // recovery with a missing delimiter or a second call.
                if (!framed || repaired || !p.own_line || schema->second.ambiguous_types.contains(p.key) ||
                    !(p.value.starts_with('\n') || p.value.starts_with("\r\n")) ||
                    !p.value.ends_with('\n') || !value.ends_with(param_close) ||
                    body.find("<tool_call>") != body.npos || body.find("</tool_call>") != body.npos ||
                    body.find(fn_open) != body.npos || body.find(fn_close) != body.npos ||
                    std::any_of(raw.begin(), raw.end(), [](const RawParam& r) { return !r.explicit_close; })) return false;
                const auto json = value.substr(0, value.size() - param_close.size());
                if (!json.ends_with('\n') ||
                    !xe2::ToolLoopGuard::try_parse_tool_value(json, parsed) || parsed.type != expected)
                    return false;
                repaired = true;
            }
            args.obj[p.key] = std::move(parsed);
        } else {
            args.obj[p.key] = coerce_tool_param_value(value, type == types.end() ? "" : type->second);
            // A partial JSON string can contain both delimiter spellings.
            // Never stream a coerced string that a later chunk can turn into a container.
            if (!framed && expected != JsonVal::Null && args.obj[p.key].type != expected) return false;
        }
    }
    out.name = name;
    out.arguments_json = json_stringify_ordered(args);
    return true;
}

bool parse_tool_call_body(const std::string& body,
                          const std::unordered_map<std::string, ToolParamSchema>& schemas,
                          ParsedToolCall& out, bool framed = true) {
    // Qwen3 / Hermes JSON arguments may contain literal Qwen4 markup.
    const std::string trimmed = ascii_trim(body);
    if (!trimmed.empty() && trimmed[0] == '{') {
        JsonVal jv;
        if (!JsonParser::try_parse_strict(trimmed, jv, /*unique_fields=*/true, JsonParser::Order::Arguments) || jv.type != JsonVal::Object) return false;
        if (!jv.has("name") || jv.at("name").type != JsonVal::String || !schemas.contains(jv.at("name").str)) return false;
        out.name = jv.at("name").str;
        if (!jv.has("arguments") || jv.at("arguments").type == JsonVal::Null) {
            out.arguments_json = "{}";
        } else if (jv.at("arguments").type == JsonVal::Object) {
            out.arguments_json = json_stringify_ordered(jv.at("arguments"));
        } else if (jv.at("arguments").type == JsonVal::String) {
            const std::string& raw_args = jv.at("arguments").str;
            std::string astr = ascii_trim(raw_args);
            JsonVal parsed_args;
            if (astr.empty()) {
                // An explicit empty string is an empty argument payload, not the same as "{}".
                out.arguments_json = raw_args;
            } else if (JsonParser::try_parse_strict(astr, parsed_args, /*unique_fields=*/true, JsonParser::Order::All) &&
                       parsed_args.type == JsonVal::Object) {
                out.arguments_json = json_stringify_ordered(parsed_args);
            } else {
                return false;
            }
        } else {
            return false;
        }
        return true;
    }
    return parse_xml_tool_call(trimmed, schemas, out, framed);
}

// GLM-5.3 XML body: the function name as bare text, then alternating <arg_key>/<arg_value> pairs.
// String parameters are written raw by the template; non-strings are JSON. The schema decides when both parse.
bool parse_glm_tool_call_body_tags(const std::string& body,
                                   const std::unordered_map<std::string, ToolParamSchema>& schemas,
                                   ParsedToolCall& out,
                                   std::string_view ak_open, std::string_view ak_close,
                                   std::string_view av_open, std::string_view av_close) {
    const size_t first_key = body.find(ak_open);
    const std::string name = ascii_trim(body.substr(0, first_key));
    if (name.empty() || name.find('<') != std::string::npos) return false;
    const auto sit = schemas.find(name);
    JsonVal args;
    args.type = JsonVal::Object;
    size_t cur = first_key;
    while (cur != std::string::npos) {
        if (cur != first_key && cur != body.find(ak_open, cur)) return false;
        const size_t key_open = cur;
        if (body.compare(key_open, ak_open.size(), ak_open) != 0) return false;
        const size_t key_close = body.find(ak_close, key_open + ak_open.size());
        if (key_close == std::string::npos) return false;
        const std::string key = body.substr(key_open + ak_open.size(), key_close - (key_open + ak_open.size()));
        if (key.empty()) return false;
        const size_t val_open = key_close + ak_close.size();
        if (body.compare(val_open, av_open.size(), av_open) != 0) return false;
        const size_t val_close = body.find(av_close, val_open + av_open.size());
        if (val_close == std::string::npos) return false;
        const std::string raw = body.substr(val_open + av_open.size(), val_close - (val_open + av_open.size()));
        std::string declared;
        if (sit != schemas.end()) {
            const auto pit = sit->second.param_types.find(key);
            if (pit != sit->second.param_types.end()) declared = pit->second;
        }
        if (!args.obj.count(key)) args.key_order.push_back(key);
        args.obj[key] = coerce_tool_param_value(raw, declared, true);
        cur = val_close + av_close.size();
        if (cur == body.size()) break;
        if (body.compare(cur, ak_open.size(), ak_open) != 0) return false;
    }
    if (first_key == std::string::npos && !is_all_ascii_ws(body.substr(name.size()))) return false;
    out.name = name;
    out.arguments_json = json_stringify_ordered(args);
    return true;
}

bool parse_glm_tool_call_body(const std::string& body,
                              const std::unordered_map<std::string, ToolParamSchema>& schemas,
                              ParsedToolCall& out) {
    return parse_glm_tool_call_body_tags(body, schemas, out, "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>");
}

bool parse_hy41_tool_call_body(const std::string& body,
                               const std::unordered_map<std::string, ToolParamSchema>& schemas,
                               ParsedToolCall& out) {
    return parse_glm_tool_call_body_tags(body, schemas, out, "<arg_key:opensource>", "</arg_key:opensource>",
                                         "<arg_value:opensource>", "</arg_value:opensource>");
}

// DeepSeek DSML tags: "<｜DSML｜" (or "</｜DSML｜"), optional spaces, a tag name, then '>' or, with `attrs`,
// space-separated attributes up to '>'. Partial: `s` ends before the tag at `at` is decided.
enum class TagMatch { None, Partial, Full };

TagMatch dsml_tag_at(std::string_view s, size_t at, bool closing, std::initializer_list<std::string_view> names,
                     bool attrs, size_t& end) {
    const std::string head = std::string(closing ? "</" : "<") + std::string(kDsml);
    const size_t n = std::min(head.size(), s.size() - at);
    if (s.substr(at, n) != std::string_view(head).substr(0, n)) return TagMatch::None;
    if (n < head.size()) return TagMatch::Partial;
    size_t p = at + head.size();
    while (p < s.size() && s[p] == ' ') ++p;
    if (p == s.size()) return TagMatch::Partial;
    for (const std::string_view name : names) {
        const size_t m = std::min(name.size(), s.size() - p);
        if (s.substr(p, m) != name.substr(0, m)) continue;
        if (m < name.size()) return TagMatch::Partial;
        size_t q = p + name.size();
        if (q == s.size()) return TagMatch::Partial;
        if (s[q] == '>') {
            end = q + 1;
            return TagMatch::Full;
        }
        if (!attrs || s[q] != ' ') continue;
        for (bool quoted = false; q < s.size(); ++q) {
            if (s[q] == '"') quoted = !quoted;
            else if (s[q] == '>' && !quoted) {
                end = q + 1;
                return TagMatch::Full;
            }
        }
        return TagMatch::Partial;
    }
    return TagMatch::None;
}

// First tag in `s` from `from` (Partial ones included). npos when there is none.
size_t find_dsml_tag(std::string_view s, size_t from, bool closing, std::initializer_list<std::string_view> names,
                     bool attrs, size_t& end, TagMatch& kind) {
    for (size_t at = s.find('<', from); at != std::string_view::npos; at = s.find('<', at + 1)) {
        kind = dsml_tag_at(s, at, closing, names, attrs, end);
        if (kind != TagMatch::None) return at;
    }
    kind = TagMatch::None;
    return std::string_view::npos;
}

// `key="value"` in a DSML tag. `present` reports whether the attribute is there at all.
std::string dsml_attr(std::string_view tag, std::string_view key, bool* present = nullptr) {
    for (size_t i = tag.find(key); i != std::string_view::npos; i = tag.find(key, i + 1)) {
        if (i == 0 || tag[i - 1] != ' ' || tag.substr(i + key.size(), 2) != "=\"") continue;
        const size_t v = i + key.size() + 2, q = tag.find('"', v);
        if (q == std::string_view::npos) break;
        if (present) *present = true;
        return std::string(tag.substr(v, q - v));
    }
    if (present) *present = false;
    return "";
}

// One `<｜DSML｜ invoke name="...">` ... (up to, not including, its closing tag). Parameters keep the order the model
// wrote them in. string="true": the text as is; string="false": JSON; no string attribute: typed by the schema.
bool parse_dsml_invoke(std::string_view body, const std::unordered_map<std::string, ToolParamSchema>& schemas,
                       ParsedToolCall& out) {
    size_t end = 0;
    TagMatch kind;
    const size_t at = find_dsml_tag(body, 0, false, {"invoke"}, true, end, kind);
    if (at == std::string_view::npos || kind != TagMatch::Full || !is_all_ascii_ws(std::string(body.substr(0, at)))) return false;
    const std::string name = dsml_attr(body.substr(at, end - at), "name");
    if (name.empty()) return false;
    const auto sit = schemas.find(name);
    JsonVal args;
    args.type = JsonVal::Object;
    for (size_t cur = end;;) {
        size_t pend = 0;
        const size_t p = find_dsml_tag(body, cur, false, {"parameter"}, true, pend, kind);
        if (p == std::string_view::npos) {
            if (!is_all_ascii_ws(std::string(body.substr(cur)))) return false;
            break;
        }
        if (kind != TagMatch::Full || !is_all_ascii_ws(std::string(body.substr(cur, p - cur)))) return false;
        size_t cend = 0;
        const size_t c = find_dsml_tag(body, pend, true, {"parameter"}, false, cend, kind);
        if (c == std::string_view::npos || kind != TagMatch::Full) return false;
        const std::string_view tag = body.substr(p, pend - p);
        const std::string pname = dsml_attr(tag, "name");
        bool has_string = false;
        const std::string string_attr = dsml_attr(tag, "string", &has_string);
        const std::string raw(body.substr(pend, c - pend));
        std::string declared;
        if (sit != schemas.end()) {
            const auto pit = sit->second.param_types.find(pname);
            if (pit != sit->second.param_types.end()) declared = pit->second;
        }
        JsonVal v;
        if (has_string && string_attr == "true") {
            v.type = JsonVal::String;
            v.str = raw;
        } else if (!(has_string && string_attr == "false" &&
                     JsonParser::try_parse_strict(raw, v, false, JsonParser::Order::All))) {
            v = coerce_tool_param_value(raw, declared);
        }
        if (!pname.empty()) {
            if (!args.obj.count(pname)) args.key_order.push_back(pname);
            args.obj[pname] = std::move(v);
        }
        cur = cend;
    }
    out.name = name;
    out.arguments_json = json_stringify_ordered(args);
    return true;
}

class ToolCallStreamParser {
public:
    explicit ToolCallStreamParser(const std::unordered_map<std::string, ToolParamSchema>& schemas,
                                  ToolFormat format = ToolFormat::Qwen)
        : schemas_(schemas), format_(format),
          open_(format == ToolFormat::Gemma ? "<|tool_call>" : format == ToolFormat::GemmaLegacy ? "<|call>" : format == ToolFormat::Hy41 ? "<tool_call:opensource>" : "<tool_call>"),
          close_(format == ToolFormat::Gemma ? "<tool_call|>" : format == ToolFormat::GemmaLegacy ? "<call|>" : format == ToolFormat::Hy41 ? "</tool_call:opensource>" : "</tool_call>") {
        if (format_ == ToolFormat::MistralV15) open_ = "[TOOL_CALLS]";
        if (format_ == ToolFormat::MuseAtem) {
            for (const auto& [name, sc] : schemas_) muse_schemas_[name] = sc.param_types;
            muse_parser_ = std::make_unique<xe2::MuseAtemStreamParser>(&muse_schemas_);
        }
    }

    // Enable after consuming the template's synthetic tool_choice prefix. Only
    // generated control tokens can frame a call from here on.
    void use_control_tokens(const Tokenizer& tok) {
        const auto open = tok.token_to_id(open_);
        if (open < 0 || !tok.is_special_token(open)) return;
        if (format_ != ToolFormat::MistralV15) {
            const auto close = tok.token_to_id(close_);
            if (close < 0 || !tok.is_special_token(close)) return;
            close_id_ = close;
        }
        open_id_ = open;
        visible_bytes_ = received_bytes_;
    }

    // Test seam: frame calls by control-token IDs without a Tokenizer (the state use_control_tokens sets).
    void use_control_token_ids(int32_t open_id, int32_t close_id) { open_id_ = open_id; close_id_ = close_id; }

    bool invalid_call() const { return invalid_call_; }
    const std::string& invalid_call_text() const { return invalid_call_text_; }

    // Report Qwen XML calls while they decode, as ToolParseOut::events: Start once <function=NAME> names a known tool,
    // an Args piece each time a parameter is delimited, End at </tool_call>. Other formats, and Qwen calls with a Hermes
    // JSON body, still arrive whole (as Call events).
    void stream_calls(bool on) { stream_ = on && format_ == ToolFormat::Qwen; }
    bool streams_calls() const { return stream_; }

    // Stop strings can delay or split a tag. Mark its end in visible UTF-8 bytes
    // before filtering and consume it only once all its bytes cleared the filter.
    void note_visible_token(int32_t id, std::string_view piece) {
        if (open_id_ < 0) return;
        visible_bytes_ += piece.size();
        if ((id == open_id_ && piece.ends_with(open_)) || (close_id_ >= 0 && id == close_id_ && piece.ends_with(close_))) {
            if (next_control_ == control_ends_.size()) {
                control_ends_.clear();
                next_control_ = 0;
            }
            control_ends_.push_back(visible_bytes_);
        }
    }

    ToolParseOut push(const std::string& text) {
        ToolParseOut out;
        // A leading malformed Mistral call stays fail-closed; once a valid call has been parsed,
        // malformed siblings are recovered instead of latching and dropping later calls.
        if (text.empty() || (invalid_call_ && next_index_ == 0)) return out;
        if (format_ == ToolFormat::MuseAtem) {
            auto mo = muse_parser_->push(text);
            out.content = std::move(mo.content);
            for (auto& mc : mo.calls) {
                ParsedToolCall tc;
                tc.index = next_index_++;
                tc.id = make_tool_call_id();
                tc.name = std::move(mc.name);
                tc.arguments_json = std::move(mc.arguments_json);
                out.calls.push_back(std::move(tc));
            }
            return out;
        }
        hold_ += text;
        if (format_ == ToolFormat::DeepSeekDsml) {
            push_dsml(out);
            return out;
        }
        received_bytes_ += text.size();
        if (format_ == ToolFormat::MistralV15) {
            push_mistral_v15(out);
            return out;
        }
        const bool gemma = format_ == ToolFormat::Gemma || format_ == ToolFormat::GemmaLegacy;

        while (true) {
            if (!in_call_) {
                size_t pos = std::string::npos;
                bool literal = false;
                if (open_id_ >= 0) {
                    pos = find_control(open_);
                    // The model can imitate its own call format as plain text: a long agent history shows it
                    // literal markup, and sampling can prefer text pieces over the control token. Outside a
                    // call a literal opener frames one just the same; that call closes by text scan.
                    const size_t lit = hold_.find(open_);
                    if (lit != std::string::npos && (pos == std::string::npos || lit < pos)) {
                        pos = lit;
                        literal = true;
                    }
                } else {
                    pos = hold_.find(open_);
                }
                if (pos != std::string::npos) {
                    std::string pre = hold_.substr(0, pos);
                    if (!pre.empty() && !(next_index_ > 0 && is_all_ascii_ws(pre))) {
                        add_text(out, pre);
                    }
                    hold_.erase(0, pos + open_.size());
                    in_call_ = true;
                    literal_call_ = literal;
                    qwen_close_scan_ = 0;
                    pending_end_ = 0;
                    continue;
                }
                size_t keep = 0;
                for (size_t k = std::min(hold_.size(), open_.size() - 1); k > 0; --k) {
                    if (hold_.compare(hold_.size() - k, k, open_, 0, k) == 0) { keep = k; break; }
                }
                // Also hold whitespace before a partial second opener. A stop
                // filter can split the tag even if it was a single control ID.
                if (next_index_ > 0 && is_all_ascii_ws(std::string_view(hold_).substr(0, hold_.size() - keep))) break;
                if (hold_.size() > keep) {
                    add_text(out, hold_.substr(0, hold_.size() - keep));
                    hold_.erase(0, hold_.size() - keep);
                }
                break;
            } else if (format_ == ToolFormat::Qwen && open_id_ >= 0 && !literal_call_) {
                // Control-token mode: the model can quote its own call format, emitting <tool_call> and
                // </tool_call> as real control tokens inside an argument value. A parseable closing token
                // only becomes PENDING; it commits when an opening token follows it (the next call starts)
                // or at end of stream. A later closing token that also parses extends the value instead:
                // the earlier close was literal markup inside that value.
                while (true) {
                    size_t pos = 0;
                    const int ev = next_control_event(qwen_close_scan_, pos);
                    if (ev == 0) break;
                    if (ev == 2) {
                        ParsedToolCall probe;
                        if (parse_tool_call_body(hold_.substr(0, pos), schemas_, probe)) {
                            pending_end_ = pos + close_.size();
                            qwen_close_scan_ = pending_end_;
                        } else {
                            qwen_close_scan_ = pos + close_.size();
                        }
                    } else if (!pending_end_ || pos < pending_end_) {
                        continue; // an opening token inside the open body is literal markup
                    } else {
                        // The pending call closed before this opening token: emit it, keep the text between
                        // the two tags, and open the next call at this token.
                        const std::string body = hold_.substr(0, pending_end_ - close_.size());
                        const std::string gap = hold_.substr(pending_end_, pos - pending_end_);
                        if (!gap.empty() && !is_all_ascii_ws(gap)) add_text(out, gap);
                        hold_.erase(0, pos + open_.size());
                        in_call_ = true;
                        literal_call_ = false;
                        pending_end_ = 0;
                        qwen_close_scan_ = 0;
                        if (started_) end_stream(body, out);
                        else {
                            ParsedToolCall tc;
                            if (parse_tool_call_body(body, schemas_, tc)) {
                                tc.index = next_index_++;
                                tc.id = make_tool_call_id();
                                add_call(out, std::move(tc));
                            }
                        }
                        continue;
                    }
                }
                if (stream_) step_stream(out);
                break;
            } else {
                // A literal-framed Qwen call (or a direct-parser user without control IDs) may carry an
                // argument that quotes nested close spellings, so the first textual candidate is not
                // necessarily the end. A quoted block ending in its own function close can make a
                // truncated prefix parse, so take the LAST candidate whose body parses as a whole call
                // (bodies spanning a second opener never parse, so sequential calls are unaffected);
                // cap the probes and fall back to the textual heuristic when none does.
                // A body that seems to hold an abandoned call may turn out to quote one: wait for more closing tags or the end.
                size_t pos = std::string::npos;
                bool undecided = false;
                if (format_ == ToolFormat::Qwen && (open_id_ < 0 || literal_call_)) {
                    for (size_t cand = hold_.find(close_), probes = 0;
                         cand != std::string::npos && probes < 64;
                         cand = hold_.find(close_, cand + close_.size()), ++probes) {
                        ParsedToolCall probe;
                        const std::string body = hold_.substr(0, cand);
                        if (parse_tool_call_body(body, schemas_, probe)) pos = cand;
                        else undecided = holds_abandoned_qwen_call(ascii_trim(body));
                    }
                }
                if (pos == std::string::npos && !undecided)
                    pos = gemma ? xe2::find_gemma_call_end(hold_, close_)
                          : (format_ == ToolFormat::Glm || format_ == ToolFormat::Hy41) ? hold_.find(close_)
                          : open_id_ >= 0 && !literal_call_ ? find_control(close_) : find_text_close();
                if (pos != std::string::npos) {
                    std::string body = hold_.substr(0, pos);
                    hold_.erase(0, pos + close_.size());
                    in_call_ = false;
                    literal_call_ = false;
                    if (started_) {
                        end_stream(body, out);
                        continue;
                    }
                    ParsedToolCall tc;
                    const bool valid = gemma
                        ? xe2::parse_gemma_tool_call(body, tc.name, tc.arguments_json) && schemas_.contains(tc.name)
                        : format_ == ToolFormat::Glm ? parse_glm_tool_call_body(body, schemas_, tc)
                        : format_ == ToolFormat::Hy41 ? parse_hy41_tool_call_body(body, schemas_, tc)
                                                     : parse_tool_call_body(body, schemas_, tc);
                    if (valid) {
                        tc.index = next_index_++;
                        tc.id = make_tool_call_id();
                        add_call(out, std::move(tc));
                    } else {
                        add_text(out, open_ + body + close_);
                    }
                    continue;
                }
                if (stream_) step_stream(out);
                break;
            }
        }
        return out;
    }

    ToolParseOut finish(bool length_limited = false) {
        ToolParseOut out;
        if (format_ == ToolFormat::MuseAtem) {
            auto mo = muse_parser_->finish(length_limited);
            out.content = std::move(mo.content);
            for (auto& mc : mo.calls) {
                ParsedToolCall tc;
                tc.index = next_index_++;
                tc.id = make_tool_call_id();
                tc.name = std::move(mc.name);
                tc.arguments_json = std::move(mc.arguments_json);
                out.calls.push_back(std::move(tc));
            }
            return out;
        }
        if (format_ == ToolFormat::DeepSeekDsml) {
            finish_dsml(out);
            return out;
        }
        if (format_ == ToolFormat::MistralV15) {
            finish_mistral_v15(out);
            return out;
        }
        if (in_call_) {
            ParsedToolCall tc;
            if (started_ && pending_end_ && !parse_tool_call_body(ascii_trim(hold_), schemas_, tc)) {
                // The stream ended after a parseable closing token that no opening token confirmed: end
                // the call there, whole; whatever follows it is text.
                end_stream(hold_.substr(0, pending_end_ - close_.size()), out);
                hold_.erase(0, pending_end_);
                pending_end_ = 0;
                if (!hold_.empty() && !(next_index_ > 0 && is_all_ascii_ws(hold_))) add_text(out, hold_);
            } else if (started_) {
                // The client already has this call open: it ends here, whole if its body parses, else cut.
                end_stream(hold_, out, /*framed=*/false);
            } else if (format_ == ToolFormat::Qwen && parse_xml_tool_call(ascii_trim(hold_), schemas_, tc, /*framed=*/false)) {
                // Recover only a complete XML function when the model omitted the outer closing tag.
                tc.index = next_index_++;
                tc.id = make_tool_call_id();
                add_call(out, std::move(tc));
            } else if (pending_end_ && parse_tool_call_body(hold_.substr(0, pending_end_ - close_.size()), schemas_, tc)) {
                tc.index = next_index_++;
                tc.id = make_tool_call_id();
                add_call(out, std::move(tc));
                hold_.erase(0, pending_end_);
                pending_end_ = 0;
                if (!hold_.empty() && !(next_index_ > 0 && is_all_ascii_ws(hold_))) add_text(out, hold_);
            } else if (!(length_limited && format_ == ToolFormat::Qwen)) {
                add_text(out, open_ + hold_);
            }
            hold_.clear();
            in_call_ = false;
            literal_call_ = false;
        } else if (!hold_.empty()) {
            if (!(next_index_ > 0 && is_all_ascii_ws(hold_))) {
                add_text(out, hold_);
            }
            hold_.clear();
        }
        return out;
    }

private:
    void add_text(ToolParseOut& out, const std::string& text) {
        out.content += text;
        if (stream_ && !text.empty()) out.events.push_back({ToolStreamEvent::Text, text, {}, false});
    }

    void add_call(ToolParseOut& out, ParsedToolCall tc) {
        if (stream_) out.events.push_back({ToolStreamEvent::Call, "", tc, false});
        out.calls.push_back(std::move(tc));
    }

    // The open call's body up to END parsed as a whole call: the parameters before END, closed with </function>.
    bool parse_stream_prefix(std::string_view body, size_t end, ParsedToolCall& tc) const {
        std::string head = ascii_trim(body.substr(0, end));
        if (!head.ends_with("</function>")) head += "</function>";
        return parse_xml_tool_call(head, schemas_, tc, /*framed=*/false);
    }

    // The next Args piece: TC's arguments JSON less its closing brace, past what was sent, if it extends it.
    void send_args(ToolParseOut& out, const ParsedToolCall& tc) {
        const std::string_view json = tc.arguments_json;
        if (json.size() < 3) return; // "{}": nothing delimited yet
        const std::string_view head = json.substr(0, json.size() - 1);
        if (head.size() <= sent_.size() || !head.starts_with(sent_)) return;
        out.events.push_back({ToolStreamEvent::Args, std::string(head.substr(sent_.size())), stream_call_, false});
        sent_ = head;
    }

    // hold_ is the open call's body so far, and only grows until the call closes. Start once <function=NAME> names a
    // tool of the request (parse_xml_tool_call refuses any other name, and such a call still ends as text). The whole
    // parse reads a value up to the first </parameter> whose tail is trailing whitespace or a next <parameter= whose
    // list parses, so a parameter is delimited once a structurally valid closer follows it; the body up to there then
    // parses as a whole call, and its JSON
    // less the closing brace extends what was sent. So the pieces are always a prefix of the whole parse.
    void step_stream(ToolParseOut& out) {
        static constexpr std::string_view fn_open = "<function=", param_open = "<parameter=", fn_close = "</function>";
        const std::string_view body = hold_;
        if (!started_) {
            const size_t at = body.find_first_not_of(" \t\r\n");
            if (at == body.npos || !body.substr(at).starts_with(fn_open)) return;
            const size_t gt = body.find('>', at + fn_open.size());
            if (gt == body.npos) return;
            std::string name = ascii_trim(body.substr(at + fn_open.size(), gt - at - fn_open.size()));
            if (!schemas_.contains(name)) return;
            started_ = true;
            stream_call_ = ParsedToolCall{};
            stream_call_.index = next_index_++;
            stream_call_.id = make_tool_call_id();
            stream_call_.name = std::move(name);
            sent_.clear();
            scan_ = gt + 1;
            out.events.push_back({ToolStreamEvent::Start, "", stream_call_, false});
        }
        // The last delimiter since the previous push; a tag can straddle two pushes.
        const size_t from = scan_ > param_open.size() ? scan_ - param_open.size() + 1 : 0;
        scan_ = body.size();
        size_t end = body.npos;
        for (size_t at = body.find(param_open, from); at != body.npos; at = body.find(param_open, at + 1)) end = at;
        if (const size_t fc = body.find(fn_close, from); fc != body.npos) end = fc + fn_close.size();
        ParsedToolCall tc;
        if (end != body.npos && parse_stream_prefix(body, end, tc)) send_args(out, tc);
    }

    // The streamed call ends, at </tool_call> (BODY is its body) or at the end of the output (BODY is what arrived).
    // Whole when BODY parses as this call. Else cut: it keeps the parameters up to the last </parameter> when they
    // parse and extend what was sent, otherwise exactly what was sent.
    void end_stream(const std::string& body, ToolParseOut& out, bool framed = true) {
        ParsedToolCall tc;
        const bool whole = parse_tool_call_body(body, schemas_, tc, framed) && tc.name == stream_call_.name &&
                           std::string_view(tc.arguments_json).starts_with(sent_);
        if (!whole) {
            const size_t pe = body.rfind("</parameter>");
            if (pe == body.npos || !parse_stream_prefix(body, pe + 12, tc) ||
                !std::string_view(tc.arguments_json).starts_with(sent_)) {
                tc.arguments_json = sent_.empty() ? "{}" : sent_ + "}";
            }
        }
        tc.index = stream_call_.index;
        tc.id = stream_call_.id;
        tc.name = stream_call_.name;
        if (tc.arguments_json.size() > sent_.size()) {
            out.events.push_back({ToolStreamEvent::Args, tc.arguments_json.substr(sent_.size()), stream_call_, false});
        }
        if (whole) out.calls.push_back(tc);
        out.events.push_back({ToolStreamEvent::End, "", std::move(tc), !whole});
        started_ = false;
        sent_.clear();
        scan_ = 0;
    }

    // DSML: text before a calls block is content, without the whitespace the template writes before the block
    // ("\n\n<｜DSML｜ calls>"), so a client that sends the reply back re-renders the same prompt. Each invoke becomes a
    // tool call as soon as its closing tag arrives.
    void push_dsml(ToolParseOut& out) {
        while (true) {
            if (!in_call_) {
                size_t end = 0;
                TagMatch kind;
                const size_t at = find_dsml_tag(hold_, 0, false, {"calls", "function_calls"}, false, end, kind);
                if (at != std::string::npos && kind == TagMatch::Full) {
                    std::string pre = hold_.substr(0, at);
                    size_t text_end = pre.size();
                    while (text_end > 0 && is_all_ascii_ws(std::string(1, pre[text_end - 1]))) --text_end;
                    emit_dsml_text(out, pre.substr(0, text_end));
                    open_ = pre.substr(text_end) + hold_.substr(at, end - at);
                    hold_.erase(0, end);
                    in_call_ = true;
                    block_out_ = 0;
                    continue;
                }
                // Hold a partial open tag and the whitespace before it (or trailing whitespace that may precede one).
                size_t keep = at == std::string::npos ? hold_.size() : at;
                while (keep > 0 && is_all_ascii_ws(std::string(1, hold_[keep - 1]))) --keep;
                emit_dsml_text(out, hold_.substr(0, keep));
                hold_.erase(0, keep);
                return;
            }
            size_t iend = 0, cend = 0;
            TagMatch ikind, ckind;
            const size_t ic = find_dsml_tag(hold_, 0, true, {"invoke"}, false, iend, ikind);
            const size_t cc = find_dsml_tag(hold_, 0, true, {"calls", "function_calls"}, false, cend, ckind);
            if (ic != std::string::npos && ikind == TagMatch::Full && (cc == std::string::npos || ic < cc)) {
                ParsedToolCall tc;
                if (parse_dsml_invoke(std::string_view(hold_).substr(0, ic), schemas_, tc)) {
                    tc.index = next_index_++;
                    tc.id = make_tool_call_id();
                    out.calls.push_back(std::move(tc));
                } else {
                    out.content += (block_out_ == 0 ? open_ : "") + hold_.substr(0, iend);
                }
                ++block_out_;
                hold_.erase(0, iend);
                continue;
            }
            if (cc != std::string::npos && ckind == TagMatch::Full && (ic == std::string::npos || cc < ic)) {
                const std::string rest = hold_.substr(0, cc);
                if (!is_all_ascii_ws(rest)) out.content += (block_out_ == 0 ? open_ : "") + rest + hold_.substr(cc, cend - cc);
                hold_.erase(0, cend);
                in_call_ = false;
                continue;
            }
            return;
        }
    }

    void emit_dsml_text(ToolParseOut& out, const std::string& text) {
        if (text.empty() || (next_index_ > 0 && is_all_ascii_ws(text))) return;
        out.content += text;
    }

    // End of output: a calls block cut short keeps the invokes that closed; anything else left is content.
    void finish_dsml(ToolParseOut& out) {
        if (in_call_) {
            const size_t start = hold_.find_first_not_of(" \t\r\n");
            size_t end = 0;
            const bool cut_close = start != std::string::npos &&
                                   dsml_tag_at(hold_, start, true, {"calls", "function_calls"}, false, end) == TagMatch::Partial;
            if (start != std::string::npos && !cut_close) out.content += (block_out_ == 0 ? open_ : "") + hold_;
            else if (block_out_ == 0) out.content += open_;
        } else {
            emit_dsml_text(out, hold_);
        }
        hold_.clear();
        in_call_ = false;
    }

    // Mistral v15 tool-call parser: [TOOL_CALLS]name[ARGS]{json_object} (optionally repeated).
    static size_t find_complete_json_object_end(const std::string& s, size_t start) {
        size_t i = start;
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
        if (i >= s.size() || s[i] != '{') return std::string::npos;
        int depth = 0;
        bool in_str = false;
        bool esc = false;
        for (; i < s.size(); ++i) {
            char c = s[i];
            if (in_str) {
                if (esc) { esc = false; }
                else if (c == '\\') { esc = true; }
                else if (c == '"') { in_str = false; }
            } else {
                if (c == '"') in_str = true;
                else if (c == '{') ++depth;
                else if (c == '}') {
                    if (--depth == 0) return i + 1;
                }
            }
        }
        return std::string::npos;
    }

    // The next control mark at or after MIN_POS: 0 = none (or all consumed), 1 = opening tag at POS,
    // 2 = closing tag at POS. Closing tags end with the opening tag's text, so check them first.
    int next_control_event(size_t min_pos, size_t& pos) {
        while (next_control_ < control_ends_.size() && control_ends_[next_control_] <= received_bytes_) {
            const size_t end = control_ends_[next_control_++];
            const size_t base = received_bytes_ - hold_.size();
            const std::string_view text(hold_);
            if (end >= base + close_.size() && text.substr(0, end - base).ends_with(close_)) {
                const size_t p = end - base - close_.size();
                if (p >= min_pos) { pos = p; return 2; }
            } else if (end >= base + open_.size() && text.substr(0, end - base).ends_with(open_)) {
                const size_t p = end - base - open_.size();
                if (p >= min_pos) { pos = p; return 1; }
            }
        }
        return 0;
    }

    size_t find_control(std::string_view tag, size_t min_pos = 0) {
        while (next_control_ < control_ends_.size() && control_ends_[next_control_] <= received_bytes_) {
            const size_t end = control_ends_[next_control_++];
            const size_t base = received_bytes_ - hold_.size();
            if (end >= base + tag.size() && std::string_view(hold_).substr(0, end - base).ends_with(tag)) {
                const size_t pos = end - base - tag.size();
                if (pos >= min_pos) return pos;
            }
        }
        return std::string::npos;
    }

    // Non-consuming lookahead for the next opener inside the current hold buffer.
    size_t peek_mistral_opener(size_t min_pos, size_t max_pos = std::string::npos) const {
        if (open_id_ >= 0) {
            const size_t base = received_bytes_ - hold_.size();
            const std::string_view text(hold_);
            for (size_t i = next_control_; i < control_ends_.size(); ++i) {
                const size_t end = control_ends_[i];
                if (end > received_bytes_) break;
                if (end < base + open_.size()) continue;
                if (text.substr(0, end - base).ends_with(open_)) {
                    const size_t pos = end - base - open_.size();
                    if (pos < min_pos) continue;
                    if (max_pos != std::string::npos && pos >= max_pos) break;
                    return pos;
                }
            }
            return std::string::npos;
        }
        const size_t pos = hold_.find(open_, min_pos);
        if (pos == std::string::npos) return pos;
        if (max_pos != std::string::npos && pos >= max_pos) return std::string::npos;
        return pos;
    }

    // Plain-text Mistral opener scan starting at a JSON argument payload: ignore literal
    // "[TOOL_CALLS]" sequences inside JSON string values while streaming so split chunks
    // never abort a valid call mid-string (control-token mode is already unambiguous).
    size_t peek_mistral_opener_in_json(size_t json_start, size_t max_pos = std::string::npos) const {
        if (open_id_ >= 0) return peek_mistral_opener(json_start, max_pos);
        const size_t limit = max_pos == std::string::npos ? hold_.size() : std::min(hold_.size(), max_pos);
        bool in_str = false;
        bool esc = false;
        for (size_t i = json_start; i < limit; ++i) {
            const char c = hold_[i];
            if (in_str) {
                if (esc) esc = false;
                else if (c == '\\') esc = true;
                else if (c == '"') in_str = false;
                continue;
            }
            if (c == '"') { in_str = true; continue; }
            if (i + open_.size() <= limit && hold_.compare(i, open_.size(), open_) == 0) return i;
        }
        return std::string::npos;
    }

    void record_invalid_mistral(size_t raw_len) {
        if (raw_len == std::string::npos || raw_len > hold_.size()) raw_len = hold_.size();
        invalid_call_text_ += open_ + hold_.substr(0, raw_len);
        invalid_call_ = true;
    }

    // Discard the malformed in-flight call before NEXT_POS and start a fresh call at the
    // next opener so a later valid sibling is never swallowed. Returns false when the
    // malformed call leads the turn (fail-closed, no valid sibling to preserve).
    bool resume_mistral_call_at(size_t next_pos) {
        record_invalid_mistral(next_pos);
        if (next_index_ == 0) {
            hold_.clear();
            in_call_ = false;
            return false;
        }
        if (open_id_ >= 0) (void)find_control(open_, next_pos);
        hold_.erase(0, next_pos + open_.size());
        in_call_ = true;
        return true;
    }

    void push_mistral_v15(ToolParseOut& out) {
        const std::string_view kCalls = open_;
        static constexpr std::string_view kArgs = "[ARGS]";
        while (true) {
            if (!in_call_) {
                size_t pos = open_id_ >= 0 ? find_control(kCalls) : hold_.find(kCalls);
                if (pos != std::string::npos) {
                    std::string pre = hold_.substr(0, pos);
                    if (!pre.empty() && !(next_index_ > 0 && is_all_ascii_ws(pre))) out.content += pre;
                    hold_.erase(0, pos + kCalls.size());
                    in_call_ = true;
                    continue;
                }
                size_t keep = 0;
                for (size_t k = std::min(hold_.size(), kCalls.size() - 1); k > 0; --k) {
                    if (hold_.compare(hold_.size() - k, k, kCalls.data(), k) == 0) { keep = k; break; }
                }
                if (next_index_ > 0 && is_all_ascii_ws(std::string_view(hold_).substr(0, hold_.size() - keep))) break;
                if (hold_.size() > keep) {
                    out.content += hold_.substr(0, hold_.size() - keep);
                    hold_.erase(0, hold_.size() - keep);
                }
                break;
            }
            size_t args_pos = hold_.find(kArgs);
            if (args_pos == std::string::npos) {
                const size_t next_open = peek_mistral_opener(0);
                if (next_open != std::string::npos) {
                    if (!resume_mistral_call_at(next_open)) return;
                    continue;
                }
                break;
            }
            const size_t early_open = peek_mistral_opener(0, args_pos);
            if (early_open != std::string::npos) {
                if (!resume_mistral_call_at(early_open)) return;
                continue;
            }
            size_t json_start = args_pos + kArgs.size();
            size_t json_end = find_complete_json_object_end(hold_, json_start);
            if (json_end == std::string::npos) {
                const size_t next_open = peek_mistral_opener_in_json(json_start);
                if (next_open != std::string::npos) {
                    if (!resume_mistral_call_at(next_open)) return;
                    continue;
                }
                break;
            }
            const size_t inside_open = peek_mistral_opener_in_json(json_start, json_end);
            std::string name_raw = ascii_trim(hold_.substr(0, args_pos));
            // A second opener cannot supply a missing [ARGS] for the first call, even
            // if it would otherwise be consumed as part of an optional call ID.
            bool valid_header = name_raw.find(kCalls) == std::string::npos;
            std::string call_id;
            size_t cid_pos = name_raw.find("[CALL_ID]");
            if (cid_pos != std::string::npos) {
                call_id = ascii_trim(name_raw.substr(cid_pos + 9));
                name_raw = ascii_trim(name_raw.substr(0, cid_pos));
                valid_header &= !call_id.empty() && call_id.find("[CALL_ID]") == std::string::npos;
            }
            std::string args_raw = ascii_trim(hold_.substr(json_start, json_end - json_start));
            JsonVal parsed;
            bool ok = valid_header && !name_raw.empty() && (schemas_.empty() || schemas_.contains(name_raw)) &&
                      JsonParser::try_parse_strict(args_raw, parsed, /*unique_fields=*/true, JsonParser::Order::All) &&
                      parsed.type == JsonVal::Object;
            if (ok) {
                ParsedToolCall tc;
                tc.index = next_index_++;
                tc.id = call_id.empty() ? make_tool_call_id() : std::move(call_id);
                tc.name = std::move(name_raw);
                tc.arguments_json = json_stringify_ordered(parsed);
                out.calls.push_back(std::move(tc));
                hold_.erase(0, json_end);
                in_call_ = false;
                continue;
            }
            if (inside_open != std::string::npos) {
                // The candidate merged a truncated call with the next valid call. Resync there.
                if (!resume_mistral_call_at(inside_open)) return;
                continue;
            }
            record_invalid_mistral(json_end);
            hold_.erase(0, json_end);
            in_call_ = false;
            if (next_index_ == 0) { hold_.clear(); return; }
            continue;
        }
    }

    void finish_mistral_v15(ToolParseOut& out) {
        // A user stop can cut a registered control token in the middle. Preserve
        // literal fragments and stops that removed the entire opener.
        const bool cut_opener = next_control_ < control_ends_.size() &&
                                control_ends_[next_control_] > received_bytes_ &&
                                control_ends_[next_control_] - received_bytes_ < open_.size();
        while (in_call_ && next_index_ > 0) {
            const size_t next_open = peek_mistral_opener(0);
            if (next_open == std::string::npos) break;
            if (!resume_mistral_call_at(next_open)) break;
            push_mistral_v15(out);
        }
        if (in_call_) {
            // Once the control token opens a call, its body is never assistant prose.
            record_invalid_mistral(hold_.size());
        } else if (cut_opener) {
            // A stop sequence cut the next opener mid-control-token: drop the partial prefix
            // instead of surfacing raw [TOOL_CALLS]/[ARGS] control tokens or duplicating open_.
        } else if (!hold_.empty() && !(next_index_ > 0 && is_all_ascii_ws(hold_))) {
            out.content += hold_;
        }
        hold_.clear();
        in_call_ = false;
    }

    // Text-only tokenizers and direct parser users have no control IDs. Ignore
    // close spellings inside quoted JSON strings or an unfinished XML parameter.
    size_t find_text_close() const {
        const std::string_view text = hold_;
        size_t pos = text.find(close_);
        if (pos == text.npos) return pos;
        const size_t start = text.find_first_not_of(" \t\r\n");
        if (text.substr(start).starts_with('{')) {
            bool quoted = false;
            for (size_t i = start; i < text.size(); ++i) {
                if (quoted && text[i] == '\\') ++i;
                else if (quoted && (text[i] == '\r' || text[i] == '\n')) return pos; // malformed string
                else if (text[i] == '"') {
                    quoted = !quoted;
                    // A broken string can run into the first key of the next
                    // call. A real end quote must be followed by JSON punctuation.
                    if (!quoted && i > pos) {
                        const size_t next = text.find_first_not_of(" \t\r\n", i + 1);
                        if (next != text.npos && std::string_view(":,]}").find(text[next]) == text.npos) return pos;
                    }
                } else if (!quoted && text.substr(i).starts_with(close_)) return i;
            }
            return text.npos;
        }
        if (!text.substr(start).starts_with("<function=")) return pos;
        while (pos != text.npos) {
            const size_t param = text.rfind("<parameter=", pos);
            if (param == text.npos || text.substr(param, pos - param).find("</parameter>") != text.npos) break;
            const size_t next = text.find(close_, pos + close_.size());
            if (text.find(open_, pos + close_.size()) < next) break; // next call after a truncated parameter
            pos = next;
        }
        return pos;
    }

    int32_t open_id_ = -1, close_id_ = -1;
    size_t visible_bytes_ = 0, received_bytes_ = 0, next_control_ = 0;
    std::vector<size_t> control_ends_;
    const std::unordered_map<std::string, ToolParamSchema>& schemas_;
    ToolFormat format_;
    std::string open_, close_; // DSML: open_ is the calls tag as the model wrote it, with the whitespace before it
    bool in_call_ = false;
    bool literal_call_ = false; // control mode: the open call was framed by literal <tool_call> text, not a control token
    bool invalid_call_ = false;
    std::string invalid_call_text_; // raw malformed call fragment, surfaced only when valid siblings exist
    std::string hold_;
    size_t qwen_close_scan_ = 0; // Qwen control mode: marks below this offset in hold_ were consumed
    size_t pending_end_ = 0;     // Qwen control mode: byte past the last parseable, uncommitted close
    int next_index_ = 0;
    int block_out_ = 0; // DSML: invokes of the open calls block already returned (as calls, or as text)
    xe2::MuseAtemSchemaMap muse_schemas_;
    std::unique_ptr<xe2::MuseAtemStreamParser> muse_parser_;
    bool stream_ = false;        // stream_calls()
    bool started_ = false;       // a streamed call's Start is out and its End is not
    ParsedToolCall stream_call_; // its index, id and name
    std::string sent_;           // its Args pieces so far
    size_t scan_ = 0;            // bytes of hold_ step_stream has searched for delimiters
};

// Families whose chat template renders OpenAI tools and whose output the tool-call parser understands.
bool family_supports_tools(const std::string& model_family, const Tokenizer& tok) {
    return tok.supports_tool_calling(model_family);
}

bool parse_tools_and_choice(const JsonVal& jbody,
                            bool is_chat,
                            const std::string& model_family,
                            const Tokenizer& tok,
                            ChatTemplateOptions& chat_opt,
                            std::unordered_map<std::string, ToolParamSchema>& tool_schemas,
                            std::string& err) {
    if (!is_chat) return true;
    tool_schemas.clear();
    chat_opt.tools_json.clear();
    chat_opt.tool_choice_mode.clear();
    chat_opt.tool_choice_name.clear();

    if (jbody.has("tools") && jbody.at("tools").type != JsonVal::Null) {
        const auto& jtools = jbody.at("tools");
        if (jtools.type != JsonVal::Array) {
            err = "'tools' must be an array";
            return false;
        }
        for (size_t i = 0; i < jtools.arr.size(); ++i) {
            const auto& t = jtools.arr[i];
            if (t.type != JsonVal::Object) {
                err = "tools[" + std::to_string(i) + "] must be an object";
                return false;
            }
            if (!t.has("type") || t.at("type").type != JsonVal::String || t.at("type").str != "function") {
                err = "tools[" + std::to_string(i) + "].type must be \"function\"";
                return false;
            }
            if (!t.has("function") || t.at("function").type != JsonVal::Object) {
                err = "tools[" + std::to_string(i) + "].function must be an object";
                return false;
            }
            const auto& fn = t.at("function");
            if (!fn.has("name") || fn.at("name").type != JsonVal::String || fn.at("name").str.empty()) {
                err = "tools[" + std::to_string(i) + "].function.name must be a non-empty string";
                return false;
            }
            if (fn.has("description") && fn.at("description").type != JsonVal::Null && fn.at("description").type != JsonVal::String) {
                err = "tools[" + std::to_string(i) + "].function.description must be a string";
                return false;
            }
            ToolParamSchema schema;
            if (fn.has("parameters") && fn.at("parameters").type != JsonVal::Null) {
                if (fn.at("parameters").type != JsonVal::Object) {
                    err = "tools[" + std::to_string(i) + "].function.parameters must be a JSON Schema object";
                    return false;
                }
                const auto& params = fn.at("parameters");
                try {
                    xe2::validate_json_schema_safety(params);
                } catch (const std::invalid_argument& ex) {
                    err = "tools[" + std::to_string(i) + "].function.parameters: " + ex.what();
                    return false;
                }
                if (params.has("properties") && params.at("properties").type == JsonVal::Object) {
                    for (const auto& kv : params.at("properties").obj) {
                        std::string ty = schema_type_of_prop(kv.second);
                        if (!ty.empty()) {
                            const auto& prop = kv.second;
                            if (prop.at("type").type != JsonVal::String || prop.has("anyOf") ||
                                prop.has("oneOf") || prop.has("allOf") || prop.has("$ref"))
                                schema.ambiguous_types.insert(kv.first);
                            schema.param_types[kv.first] = std::move(ty);
                        }
                    }
                }
            }
            tool_schemas[fn.at("name").str] = std::move(schema);
            chat_opt.tools_json.push_back(json_stringify_py(t));
        }
    }

    if (jbody.has("tool_choice") && jbody.at("tool_choice").type != JsonVal::Null) {
        const auto& tc = jbody.at("tool_choice");
        if (tc.type == JsonVal::String) {
            if (tc.str != "auto" && tc.str != "none" && tc.str != "required") {
                err = "Invalid 'tool_choice': expected \"auto\", \"none\", \"required\", or a function object";
                return false;
            }
            chat_opt.tool_choice_mode = tc.str;
        } else if (tc.type == JsonVal::Object) {
            if (!tc.has("type") || tc.at("type").type != JsonVal::String || tc.at("type").str != "function" ||
                !tc.has("function") || tc.at("function").type != JsonVal::Object ||
                !tc.at("function").has("name") || tc.at("function").at("name").type != JsonVal::String ||
                tc.at("function").at("name").str.empty()) {
                err = "Invalid 'tool_choice' object: expected {\"type\":\"function\",\"function\":{\"name\":\"...\"}}";
                return false;
            }
            chat_opt.tool_choice_mode = "function";
            chat_opt.tool_choice_name = tc.at("function").at("name").str;
        } else {
            err = "Invalid 'tool_choice': expected string or object";
            return false;
        }
    }

    if (!chat_opt.tools_json.empty() && !tok.supports_tool_calling(model_family)) {
        err = "Tool calling is unavailable for model family '" + model_family + "'";
        return false;
    }
    if (chat_opt.tool_choice_mode == "none") {
        chat_opt.tools_json.clear();
        tool_schemas.clear();
        return true;
    }

    if ((chat_opt.tool_choice_mode == "required" || chat_opt.tool_choice_mode == "function") &&
        chat_opt.tools_json.empty()) {
        err = "'tool_choice' requires a non-empty 'tools' array";
        return false;
    }

    if (chat_opt.tool_choice_mode == "function" &&
        tool_schemas.find(chat_opt.tool_choice_name) == tool_schemas.end()) {
        err = "'tool_choice' references unknown function '" + chat_opt.tool_choice_name + "'";
        return false;
    }


    return true;
}

// True when `s` is strict JSON text in the sense of RFC 8259 for what JsonParser accepts leniently: no unescaped
// control characters inside strings, only the defined escapes (backslash-u with four hex digits) and no duplicate
// object keys. Only such text is kept verbatim for the O11y-1 Flash renderer.
static bool strict_json_text(const std::string& s) {
    bool in_str = false;
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = (unsigned char)s[i];
        if (!in_str) {
            if (c == '"') in_str = true;
            continue;
        }
        if (c == '"') {
            in_str = false;
        } else if (c < 0x20) {
            return false;
        } else if (c == '\\') {
            if (++i >= s.size()) return false;
            const char e = s[i];
            if (e == 'u') {
                for (int k = 0; k < 4; ++k) {
                    if (++i >= s.size() || !std::isxdigit((unsigned char)s[i])) return false;
                }
            } else if (std::string_view("\"\\/bfnrt").find(e) == std::string_view::npos) {
                return false;
            }
        }
    }
    JsonVal unique;
    return !in_str && JsonParser::try_parse_strict(s, unique, /*unique_fields=*/true);
}

bool parse_message_tool_calls(const JsonVal& jtc_arr, std::vector<ChatToolCall>& out, std::string& err) {
    if (jtc_arr.type != JsonVal::Array) {
        err = "tool_calls must be an array";
        return false;
    }
    for (size_t i = 0; i < jtc_arr.arr.size(); ++i) {
        const auto& item = jtc_arr.arr[i];
        if (item.type != JsonVal::Object) {
            err = "tool_calls[" + std::to_string(i) + "] must be an object";
            return false;
        }
        ChatToolCall tc;
        if (item.has("id") && item.at("id").type == JsonVal::String) {
            tc.id = item.at("id").str;
        }
        const JsonVal* fn = &item;
        if (item.has("function") && item.at("function").type == JsonVal::Object) {
            fn = &item.at("function");
        }
        if (!fn->has("name") || fn->at("name").type != JsonVal::String || fn->at("name").str.empty()) {
            err = "tool_calls[" + std::to_string(i) + "].function.name must be a non-empty string";
            return false;
        }
        tc.name = fn->at("name").str;
        if (!fn->has("arguments") || fn->at("arguments").type == JsonVal::Null) {
            tc.arguments_json = "{}";
        } else if (fn->at("arguments").type == JsonVal::Object) {
            tc.arguments_json = json_stringify_ordered(fn->at("arguments"));
        } else if (fn->at("arguments").type == JsonVal::String) {
            const std::string& raw_args = fn->at("arguments").str;
            std::string astr = ascii_trim(raw_args);
            if (astr.empty()) {
                tc.arguments_json = raw_args;
            } else {
                JsonVal parsed;
                if (!JsonParser::try_parse_strict(astr, parsed, false, JsonParser::Order::All) || parsed.type != JsonVal::Object) {
                    err = "tool_calls[" + std::to_string(i) + "].function.arguments must be a valid JSON object string";
                    return false;
                } else {
                    tc.arguments_json = json_stringify_ordered(parsed);
                    // The O11y-1 Flash template passes a string `arguments` through as text (numbers such as 1.0 or
                    // 1e2 and escapes stay as written), so keep the client text, compacted outside strings, for that
                    // renderer when it is strict JSON. Otherwise (control characters, invalid escapes, duplicate keys)
                    // it renders the re-serialized arguments_json above, like every other path.
                    const bool keep_raw = strict_json_text(astr);
                    std::string compact;
                    compact.reserve(astr.size());
                    bool in_s = false, esc = false;
                    for (char ch : astr) {
                        if (in_s) {
                            compact.push_back(ch);
                            if (esc) esc = false;
                            else if (ch == '\\') esc = true;
                            else if (ch == '"') in_s = false;
                        } else if (ch == '"') {
                            compact.push_back(ch);
                            in_s = true;
                        } else if (ch != ' ' && ch != '\n' && ch != '\r' && ch != '\t') {
                            compact.push_back(ch);
                        }
                    }
                    if (keep_raw) tc.arguments_raw = std::move(compact);
                }
            }
        } else {
            err = "tool_calls[" + std::to_string(i) + "].function.arguments must be a JSON string or object";
            return false;
        }
        out.push_back(std::move(tc));
    }
    return true;
}

// Parses the ordered assistant block metadata emitted by the Anthropic adapter, keeping every
// thinking/text/tool_use block exact and in order for renderers that support block sequences.
bool parse_message_blocks(const JsonVal& jarr, ChatMessage& msg, std::string& err) {
    if (jarr.type != JsonVal::Array) {
        err = "_xe_content_blocks must be an array";
        return false;
    }
    std::vector<size_t> used_tools;
    auto claim_tool = [&](const std::string& id) -> int {
        if (!id.empty()) {
            for (size_t k = 0; k < msg.tool_calls.size(); ++k) {
                if (std::ranges::find(used_tools, k) == used_tools.end() && msg.tool_calls[k].id == id) {
                    used_tools.push_back(k);
                    return (int)k;
                }
            }
        }
        for (size_t k = 0; k < msg.tool_calls.size(); ++k) {
            if (std::ranges::find(used_tools, k) == used_tools.end()) {
                used_tools.push_back(k);
                return (int)k;
            }
        }
        return -1;
    };
    for (const auto& b : jarr.arr) {
        if (b.type != JsonVal::Object) continue;
        const std::string ty = b.has("type") && b.at("type").type == JsonVal::String ? b.at("type").str : "";
        if (ty == "thinking") {
            if (b.has("thinking") && b.at("thinking").type == JsonVal::String)
                msg.blocks.push_back({ChatAssistantBlock::Kind::Thinking, b.at("thinking").str, -1});
        } else if (ty == "text") {
            if (b.has("text") && b.at("text").type == JsonVal::String)
                msg.blocks.push_back({ChatAssistantBlock::Kind::Text, b.at("text").str, -1});
        } else if (ty == "tool_use") {
            const std::string id = b.has("id") && b.at("id").type == JsonVal::String ? b.at("id").str : "";
            const int ti = claim_tool(id);
            if (ti >= 0) msg.blocks.push_back({ChatAssistantBlock::Kind::ToolCall, "", ti});
        }
    }
    return true;
}

std::string format_tool_call_json(const ParsedToolCall& tc, bool include_index) {
    std::string out = "{";
    if (include_index) out += "\"index\":" + std::to_string(tc.index) + ",";
    out += "\"id\":" + json_escape(tc.id) +
           ",\"type\":\"function\",\"function\":{\"name\":" + json_escape(tc.name) +
           ",\"arguments\":" + json_escape(tc.arguments_json) + "}}";
    return out;
}

// Message content -> text or multimodal parts. On failure returns false with a client-facing reason.
bool extract_message_content(const JsonVal& content_val, bool vision_enabled,
                             const HttpServerConfig::VisionProbeFn& vision_probe,
                             const HttpServerConfig::FrameResolveFn& frame_resolve,
                             ChatMessage& msg, std::vector<RequestImage>& images, std::string& err) {
    if (content_val.type == JsonVal::String) {
        msg.content = content_val.str;
        return true;
    }
    if (content_val.type == JsonVal::Array) {
        bool has_image = false;
        std::vector<ChatContentPart> parts;
        auto push_text = [&](const std::string& t) {
            msg.content += t;
            if (!t.empty()) {
                if (!parts.empty() && parts.back().kind == ChatContentPart::Kind::Text) {
                    parts.back().text += t;
                } else {
                    parts.push_back(ChatContentPart{ChatContentPart::Kind::Text, t, 0});
                }
            }
        };
        for (const auto& part : content_val.arr) {
            if (part.type == JsonVal::String) {
                push_text(part.str);
                continue;
            }
            if (part.type == JsonVal::Object) {
                if (part.has("type") && part.at("type").type == JsonVal::String) {
                    const std::string& ty = part.at("type").str;
                    if (ty == "image_url") {
                        if (!vision_enabled || !vision_probe) {
                            err = "Chat content part type 'image_url' is not supported (this server is text only)";
                            return false;
                        }
                        std::string_view url;
                        if (part.has("image_url")) {
                            const auto& iu = part.at("image_url");
                            if (iu.type == JsonVal::String) url = iu.str;
                            else if (iu.type == JsonVal::Object && iu.has("url") && iu.at("url").type == JsonVal::String) {
                                url = iu.at("url").str;
                            }
                        }
                        if (url.empty()) {
                            err = "image_url content part requires a non-empty 'image_url.url' string";
                            return false;
                        }
                        RequestImage img;
                        constexpr std::string_view kFramePrefix = "xe-frame://";
                        if (url.size() > kFramePrefix.size() && url.substr(0, kFramePrefix.size()) == kFramePrefix) {
                            if (!frame_resolve) {
                                err = "xe-frame:// URIs are not enabled on this server";
                                return false;
                            }
                            if (!frame_resolve(url.substr(kFramePrefix.size()), img, err)) return false;
                        } else {
                            if (!xe2::vision::parse_image_data_uri(url, img.bytes, err)) return false;
                            if (!vision_probe(img.bytes.data(), img.bytes.size(),
                                              img.grid_h, img.grid_w, img.num_tokens, err)) {
                                return false;
                            }
                            img.content_hash = xe2::vision::hash_bytes_fnv1a64(img.bytes.data(), img.bytes.size());
                        }
                        images.push_back(std::move(img));
                        parts.push_back(ChatContentPart{ChatContentPart::Kind::Image, "", images.back().num_tokens,
                                                        images.back().grid_w / 2});
                        has_image = true;
                        continue;
                    }
                    if (ty != "text" && ty != "refusal") {
                        err = "Chat content part type '" + ty.substr(0, 32) + "' is not supported (this server is text only)";
                        return false;
                    }
                    if (ty == "refusal" && part.has("refusal") && part.at("refusal").type == JsonVal::String) {
                        push_text(part.at("refusal").str);
                        continue;
                    }
                }
                if (part.has("text") && part.at("text").type == JsonVal::String) push_text(part.at("text").str);
            }
        }
        if (has_image) msg.parts = std::move(parts);
        return true;
    }
    return true;
}

// Scalar request knobs. Absent and null mean "use the default"; any other JSON type is a client bug
// and is refused. Falling back to the default hid it: "stream":"true" returned a plain body and
// "max_tokens":"64" generated up to the context limit.
bool read_optional_bool(const JsonVal& obj, const char* key, bool& out, bool& present, std::string& err) {
    present = false;
    if (!obj.has(key) || obj.at(key).type == JsonVal::Null) return true;
    if (obj.at(key).type != JsonVal::Bool) {
        err = std::string(key) + " must be a boolean";
        return false;
    }
    out = obj.at(key).b;
    present = true;
    return true;
}

bool check_optional_number(const JsonVal& obj, const char* key, std::string& err) {
    if (!obj.has(key) || obj.at(key).type == JsonVal::Null || obj.at(key).type == JsonVal::Number) return true;
    err = std::string(key) + " must be a number";
    return false;
}

// Resolves a request's thinking controls into chat-template options. Any explicit "off" wins over any
// "on": a client that disables thinking never pays for it because of an effort word, and an effort of
// off/none/false/0 wins over enable_thinking=true.
//   effort source : reasoning_effort > reasoning.effort (OpenRouter style) > chat_template_kwargs.reasoning_effort
//   switch source : enable_thinking > chat_template_kwargs.enable_thinking (JSON booleans only)
bool parse_thinking_options(const JsonVal& body, bool default_thinking, ThinkEffort default_effort,
                            ChatTemplateOptions& opt, std::string& err,
                            bool default_effort_explicit = false, bool default_effort_medium = false) {
    if (body.has("chat_template_kwargs") && body.at("chat_template_kwargs").type != JsonVal::Null &&
        body.at("chat_template_kwargs").type != JsonVal::Object) {
        err = "chat_template_kwargs must be an object";
        return false;
    }
    const JsonVal* ctk = (body.has("chat_template_kwargs") && body.at("chat_template_kwargs").type == JsonVal::Object)
                             ? &body.at("chat_template_kwargs") : nullptr;
    const JsonVal* eff = nullptr;
    if (body.has("reasoning_effort") && body.at("reasoning_effort").type != JsonVal::Null) {
        eff = &body.at("reasoning_effort");
    } else if (body.has("reasoning") && body.at("reasoning").type == JsonVal::Object &&
               body.at("reasoning").has("effort") && body.at("reasoning").at("effort").type != JsonVal::Null) {
        eff = &body.at("reasoning").at("effort");
    } else if (ctk && ctk->has("reasoning_effort") && ctk->at("reasoning_effort").type != JsonVal::Null) {
        eff = &ctk->at("reasoning_effort");
    }

    bool eff_off = false;
    bool eff_on = false;
    bool is_explicit = default_effort_explicit;
    bool is_medium = default_effort_medium;
    int numeric_effort = 0;
    ThinkEffort level = (default_effort == ThinkEffort::Off) ? ThinkEffort::High : default_effort;
    if (eff) {
        if (eff->type == JsonVal::Bool) {
            if (eff->b) eff_on = true; else eff_off = true;
        } else if (eff->type == JsonVal::Number) {
            if (eff->num == 0.0) {
                eff_off = true;
            } else if (std::isfinite(eff->num) && eff->num >= 1.0 && eff->num <= 100.0 && std::floor(eff->num) == eff->num) {
                eff_on = true;
                numeric_effort = static_cast<int>(eff->num);
                level = (numeric_effort <= 50) ? ThinkEffort::Low
                      : (numeric_effort >= 90) ? ThinkEffort::XHigh
                                               : ThinkEffort::High;
            } else {
                err = "reasoning_effort numeric value must be 0 or an integer in [1, 100]";
                return false;
            }
        } else if (eff->type == JsonVal::String) {
            std::string k = to_lower_ascii(eff->str);
            size_t a = k.find_first_not_of(" \t\r\n"), b = k.find_last_not_of(" \t\r\n");
            k = (a == std::string::npos) ? "" : k.substr(a, b - a + 1);
            if (k == "off" || k == "none" || k == "false" || k == "0" || k == "disabled") { eff_off = true; is_explicit = true; is_medium = false; }
            else if (k == "minimal" || k == "low") { eff_on = true; level = ThinkEffort::Low; is_explicit = true; is_medium = false; }
            else if (k == "medium") { eff_on = true; level = ThinkEffort::High; is_explicit = true; is_medium = true; }
            else if (k == "high") { eff_on = true; level = ThinkEffort::High; is_explicit = true; is_medium = false; }
            else if (k == "xhigh" || k == "max" || k == "ultra") { eff_on = true; level = ThinkEffort::XHigh; is_explicit = true; is_medium = false; }
            else if (!k.empty() && std::all_of(k.begin(), k.end(), [](unsigned char ch) { return ch >= '0' && ch <= '9'; })) {
                int v = 0;
                bool overflow = false;
                for (char ch : k) {
                    v = v * 10 + (ch - '0');
                    if (v > 100) { overflow = true; break; }
                }
                if (overflow || v < 1 || v > 100) {
                    err = "reasoning_effort numeric value must be 0 or an integer in [1, 100]";
                    return false;
                }
                eff_on = true;
                is_explicit = true;
                is_medium = false;
                numeric_effort = v;
                level = (numeric_effort <= 50) ? ThinkEffort::Low
                      : (numeric_effort >= 90) ? ThinkEffort::XHigh
                                               : ThinkEffort::High;
            }
            // anything else ("auto", "default", unknown) carries no signal: the switch decides
        }
    }

    bool have_et = false;
    bool et = false;
    // A string such as "false" used to be ignored, which left thinking ON for a client that asked it off.
    if (!read_optional_bool(body, "enable_thinking", et, have_et, err)) return false;
    if (!have_et && ctk && !read_optional_bool(*ctk, "enable_thinking", et, have_et, err)) return false;

    bool thinking;
    if (eff_off) thinking = false;
    else if (have_et) thinking = et;
    else if (eff_on) thinking = true;
    else thinking = default_thinking && (default_effort != ThinkEffort::Off);

    opt.enable_thinking = thinking;
    opt.effort = thinking ? level : ThinkEffort::Off;
    opt.effort_explicit = thinking && is_explicit;
    opt.is_medium_effort = thinking && is_medium;
    opt.effort_numeric = thinking ? numeric_effort : 0;
    if (ctk) {
        bool preserve = false, have_preserve = false;
        if (!read_optional_bool(*ctk, "preserve_thinking", preserve, have_preserve, err)) return false;
        if (have_preserve) opt.preserve_thinking = preserve;
    }
    return true;
}

constexpr double kMaxTemperature = 2.0;

std::string json_number_text(const JsonVal& v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.6g", v.num);
    return buf;
}

// Applies per-request sampling overrides. Returns false (with a client-facing reason) on values the
// sampler could not honour, instead of silently substituting a different distribution.
bool parse_sampling_overrides(const JsonVal& body, const xe2::SamplingParams& defaults, xe2::SamplingParams& s,
                              std::string& err, size_t vocab_size, int model_card_top_k = 0) {
    s = defaults;
    for (const char* key : {"temperature", "top_p", "top_k", "seed"}) {
        if (!check_optional_number(body, key, err)) return false;
    }
    // Ranges of the OpenAI API (Responses shares them); the Messages adapter narrows temperature to 0..1.
    // A value outside them used to be clamped, so a client typo changed the distribution without a word.
    if (body.has("temperature") && body.at("temperature").type == JsonVal::Number) {
        const double t = body.at("temperature").as_double(defaults.temperature);
        if (!(t >= 0.0 && t <= kMaxTemperature)) {
            err = "temperature must be between 0 and 2 (got " + json_number_text(body.at("temperature")) + ")";
            return false;
        }
        s.temperature = (float)t;
        if (s.temperature == 0.0f) {
            s.top_k = 0;
            s.top_p = 1.0f;
        }
    }
    if (body.has("top_p") && body.at("top_p").type == JsonVal::Number) {
        const double p = body.at("top_p").as_double(defaults.top_p);
        if (!(p >= 0.0 && p <= 1.0)) {
            err = "top_p must be between 0 and 1 (got " + json_number_text(body.at("top_p")) + ")";
            return false;
        }
        // Both nucleus filters keep the first candidate before testing the cumulative mass.
        // Zero therefore selects just the best token, even with an unrestricted vocabulary.
        s.top_p = (float)p;
    }
    const bool explicit_top_k = body.has("top_k") && body.at("top_k").type == JsonVal::Number;
    if (explicit_top_k) {
        int64_t k = body.at("top_k").as_int(defaults.top_k);
        // Out-of-int values used to wrap through the (int) cast (2^32 became 0 = "disabled").
        if (k < 0) k = 0;
        if (k > 2147483647LL) k = 2147483647LL;
        s.top_k = (int)k;
    } else if (s.temperature > 0.0f && s.top_k == 0 && model_card_top_k > 0) {
        // OpenAI clients omit top_k; inherit the model-card top_k when sampling is enabled and the
        // server default had top_k=0 (e.g. started with --greedy), never altering explicit top_k=0.
        s.top_k = model_card_top_k;
    }
    if (!xe2::parse_sampling_filters(body, s, err, vocab_size)) return false;
    if (body.has("typical_p") && body.at("typical_p").type != JsonVal::Null) {
        if (body.at("typical_p").type != JsonVal::Number || !std::isfinite(body.at("typical_p").as_double(1.0))) {
            err = "typical_p must be a finite number";
            return false;
        }
        if (std::fabs(body.at("typical_p").as_double(1.0) - 1.0) > 1e-6) {
            err = "typical_p is not supported by xe-serve (omit or pass 1.0)";
            return false;
        }
    }
    if (body.has("seed") && body.at("seed").type == JsonVal::Number) {
        s.seed = (uint64_t)body.at("seed").as_int((int64_t)defaults.seed);
    } else {
        auto now = std::chrono::high_resolution_clock::now().time_since_epoch().count();
        s.seed = (uint64_t)now ^ 0x9E3779B97F4A7C15ULL;
    }
    return true;
}

// Every generated piece is scanned against every stop string on the backend's token callback, so an
// unbounded list is an unbounded per-token cost for the whole scheduler, and a long stop string holds
// output back until that many bytes exist. Both are capped.
constexpr size_t kMaxStopStrings = 16;
constexpr size_t kMaxStopStringBytes = 1024;

bool parse_stop_strings(const JsonVal& body, std::vector<std::string>& stops, std::string& err) {
    stops.clear();
    if (!body.has("stop") || body.at("stop").type == JsonVal::Null) return true;
    const auto& sv = body.at("stop");
    const std::vector<JsonVal> single = {sv};
    if (sv.type != JsonVal::String && sv.type != JsonVal::Array) {
        err = "stop must be a string or an array of strings";
        return false;
    }
    const auto& items = sv.type == JsonVal::Array ? sv.arr : single;
    if (items.size() > kMaxStopStrings) {
        err = "stop accepts at most " + std::to_string(kMaxStopStrings) + " strings";
        return false;
    }
    for (const auto& item : items) {
        if (item.type != JsonVal::String) {
            err = "stop must be a string or an array of strings";
            return false;
        }
        if (item.str.size() > kMaxStopStringBytes) {
            err = "each stop string must be at most " + std::to_string(kMaxStopStringBytes) + " bytes";
            return false;
        }
        if (!item.str.empty()) stops.push_back(item.str);
    }
    return true;
}

std::string build_timings_json(const GenerateStats& st) {
    // cache_n/processed follow the http_metrics.hpp contract: cached clamped to [0, prompt].
    const int cache_n = st.cached_tokens < 0 ? 0 : std::min(st.cached_tokens, std::max(0, st.prompt_tokens));
    const int new_prompt_toks = std::max(0, st.prompt_tokens - cache_n);
    const double pre_token_ms = (new_prompt_toks > 0 && st.prefill_ms > 0.0)
                                    ? st.prefill_ms / new_prompt_toks : 0.0;
    const double pre_tps = (new_prompt_toks > 0 && st.prefill_ms > 0.0)
                               ? 1000.0 * new_prompt_toks / st.prefill_ms : 0.0;
    const int decoded = st.decode_tokens();
    const double dec_token_ms = (decoded > 0 && st.decode_ms > 0.0)
                                    ? st.decode_ms / decoded : 0.0;
    const double dec_tps = (decoded > 0 && st.decode_ms > 0.0)
                               ? 1000.0 * decoded / st.decode_ms : 0.0;
    // prompt_n is the llama-server contract: tokens actually processed
    // (prompt_tokens - cached_tokens); the whole prompt is prompt_n + cache_n.
    char buf[1024];
    std::string json;
    if (st.spec_drafted > 0) {
        double acc = 100.0 * (double)st.spec_accepted / (double)st.spec_drafted;
        std::snprintf(buf, sizeof(buf),
            "{\"prompt_n\":%d,\"cache_n\":%d,\"prompt_ms\":%.2f,\"prompt_per_token_ms\":%.2f,\"prompt_per_second\":%.2f,"
            "\"predicted_n\":%d,\"predicted_ms\":%.2f,\"predicted_per_token_ms\":%.2f,\"predicted_per_second\":%.2f,"
            "\"spec_drafted\":%d,\"spec_accepted\":%d,\"spec_accept_rate\":%.2f,"
            "\"draft_n\":%d,\"draft_n_accepted\":%d",
            new_prompt_toks, cache_n, st.prefill_ms, pre_token_ms, pre_tps,
            st.completion_tokens, st.decode_ms, dec_token_ms, dec_tps,
            st.spec_drafted, st.spec_accepted, acc,
            st.spec_drafted, st.spec_accepted);
        json = buf;
        if (st.spec_batched_steps > 0)
            json += ",\"spec_batched_steps\":" + std::to_string(st.spec_batched_steps);
        if (st.spec_rounds > 0)
            json += ",\"draft_rounds\":" + std::to_string(st.spec_rounds);
    } else {
        std::snprintf(buf, sizeof(buf),
            "{\"prompt_n\":%d,\"cache_n\":%d,\"prompt_ms\":%.2f,\"prompt_per_token_ms\":%.2f,\"prompt_per_second\":%.2f,"
            "\"predicted_n\":%d,\"predicted_ms\":%.2f,\"predicted_per_token_ms\":%.2f,\"predicted_per_second\":%.2f",
            new_prompt_toks, cache_n, st.prefill_ms, pre_token_ms, pre_tps,
            st.completion_tokens, st.decode_ms, dec_token_ms, dec_tps);
        json = buf;
    }
    if (st.prefix_result != PrefixCacheResult::Disabled) {
        json += ",\"cache_status\":\"";
        json += prefix_cache_status_str(st.prefix_result);
        json += "\",\"cache_matched\":" + std::to_string(st.cached_tokens);
        if (st.prefix_result == PrefixCacheResult::Miss && st.cache_miss_pos >= 0) {
            json += ",\"cache_miss_pos\":" + std::to_string(st.cache_miss_pos);
            if (!st.cache_miss_reason.empty()) {
                json += ",\"cache_miss_reason\":" + json_escape(st.cache_miss_reason);
            }
        }
    }
    if (st.vision_ms > 0.0 || st.vision_tokens > 0) {
        char vbuf[256];
        std::snprintf(vbuf, sizeof(vbuf),
            ",\"vision_ms\":%.2f,\"vision_decode_ms\":%.2f,\"vision_resize_ms\":%.2f,"
            "\"vision_patchify_ms\":%.2f,\"vision_diff_ms\":%.2f,\"vision_vit_ms\":%.2f,"
            "\"vision_tokens\":%d,\"vision_dirty_tokens\":%d",
            st.vision_ms, st.vision_decode_ms, st.vision_resize_ms,
            st.vision_patchify_ms, st.vision_diff_ms, st.vision_vit_ms,
            st.vision_tokens, st.vision_dirty_tokens);
        json += vbuf;
    }
    if (st.hesitation_enabled) {
        char hbuf[192];
        std::snprintf(hbuf, sizeof(hbuf),
            ",\"hesitation_count\":%d,\"hesitation_bias_steps\":%llu,"
            "\"hesitation_close_tripped\":%s,\"hesitation_spiral_tripped\":%s",
            st.hesitation_count, (unsigned long long)st.hesitation_bias_steps,
            st.hesitation_close_tripped ? "true" : "false",
            st.hesitation_spiral_tripped ? "true" : "false");
        json += hbuf;
    }
    return json + '}';
}

// Holdback filter ensuring stop strings spanning multiple tokens NEVER leak their prefix.
class StopStringFilter {
public:
    explicit StopStringFilter(const std::vector<std::string>& stops) : stops_(stops) {
        for (const auto& s : stops_) max_len_ = std::max(max_len_, s.size());
    }
    bool active() const { return max_len_ > 0; }
    bool stopped() const { return stopped_; }
    const std::string& matched() const { return matched_; } // the stop string that ended generation

    // Feeds a piece, returns safe-to-emit prefix (guaranteed not to contain or begin a matched stop string).
    std::string push(const std::string& piece) {
        if (!active() || piece.empty()) return piece;
        buf_ += piece;
        size_t earliest = std::string::npos;
        const std::string* hit = nullptr;
        for (const auto& st : stops_) {
            size_t pos = buf_.find(st);
            if (pos != std::string::npos && pos < earliest) { earliest = pos; hit = &st; }
        }
        if (earliest != std::string::npos) {
            stopped_ = true;
            if (hit) matched_ = *hit;
            std::string safe = buf_.substr(0, earliest);
            buf_.clear();
            return safe;
        }
        size_t hold = max_len_ - 1;
        if (buf_.size() <= hold) return "";
        size_t emit_len = buf_.size() - hold;
        // Back up to a UTF-8 character boundary so multi-byte glyphs are never split across SSE chunks
        while (emit_len > 0 && ((unsigned char)buf_[emit_len] & 0xC0) == 0x80) --emit_len;
        if (emit_len == 0) return "";
        std::string safe = buf_.substr(0, emit_len);
        buf_.erase(0, emit_len);
        return safe;
    }

    std::string finish() {
        std::string rem = std::move(buf_);
        buf_.clear();
        return rem;
    }

private:
    std::vector<std::string> stops_;
    size_t max_len_ = 0;
    bool stopped_ = false;
    std::string matched_;
    std::string buf_;
};


// ---- shared request pipeline -----------------------------------------------------------------
// Every protocol (chat/completions, Messages, Responses) is validated and rendered through one
// OpenAI-shaped body, and generated through one loop; protocols differ only in how they encode
// the resulting events.

const char* http_status_text(int status) {
    switch (status) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 404: return "Not Found";
        case 413: return "Payload Too Large";
        case 429: return "Too Many Requests";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        default: return "Internal Server Error";
    }
}

void send_anthropic_error(int fd, int status, const std::string& message, const std::string& cors_origin,
                          const std::string& extra_headers = "") {
    send_http_json(fd, status, http_status_text(status),
                   xe2::anthropic::error_body(xe2::anthropic::error_type_for_status(status), message),
                   cors_origin, /*keep_alive=*/false, extra_headers);
}

void send_openai_error(int fd, int status, const std::string& message, const std::string& type,
                       const std::string& code, const std::string& cors_origin,
                       const std::string& extra_headers = "") {
    send_http_json(fd, status, http_status_text(status), xe2::responses::error_body(message, type, code),
                   cors_origin, /*keep_alive=*/false, extra_headers);
}

// A response ID grants access to its continuation. Use unguessable IDs, including on loopback.
std::string random_response_id() {
    uint8_t bytes[24];
    ssize_t n;
    do { n = ::getrandom(bytes, sizeof(bytes), 0); } while (n < 0 && errno == EINTR);
    if (n != sizeof(bytes)) throw std::runtime_error("Could not allocate a response ID");
    const char* hex = "0123456789abcdef";
    std::string id = "resp_";
    for (uint8_t b : bytes) {
        id += hex[b >> 4];
        id += hex[b & 15];
    }
    return id;
}

struct PreparedChat {
    bool is_chat = true;
    bool stream = false;
    bool include_usage = false;
    bool return_progress = false;
    ChatTemplateOptions chat_opt;
    std::unordered_map<std::string, ToolParamSchema> tool_schemas;
    bool tools_enabled = false;
    PromptReasoning prompt_reasoning = PromptReasoning::None; // Tokenizer::prompt_reasoning of greq.prompt_ids
    GenerateRequest greq;
};

struct PrepError {
    bool vision_busy = false;
    std::string message;
    bool context_overflow = false; // prompt does not leave room for one generated token
    bool pool_limited = false;     // the limit is the KV pool capacity, not max_seq (message names the remedies)
    int prompt_tokens = 0;
    int context_limit = 0;         // largest accepted prompt length (tokens), set with context_overflow
};

// Token length of a chat prompt's leading system / developer block (system prompt + tool definitions).
// The chat templates encode span by span, so encoding that block alone reproduces an exact token prefix
// of the full prompt; when it does not (other templates), there is no boundary to hand out and this
// returns 0. The engine splits every prefill of the prompt there (qwen4_prefix_cache.hpp), so requests
// that share the block but differ in the user turn restore the Tier-2 prefix-cache state at the split.
static int chat_system_prefix_tokens(const Tokenizer& tok, const std::string& model_family,
                                     const std::vector<ChatMessage>& msgs, const ChatTemplateOptions& opt,
                                     const std::vector<int32_t>& full_ids, int explicit_bp_msg_idx = -1) {
    auto encode_prefix_n = [&](size_t n_msgs) -> int {
        if (n_msgs == 0 || n_msgs >= msgs.size()) return 0;
        ChatTemplateOptions head_opt = opt;
        head_opt.add_generation_prompt = false;
        const std::vector<int32_t> head = tok.encode_chat(
            model_family, std::vector<ChatMessage>(msgs.begin(), msgs.begin() + (ptrdiff_t)n_msgs), head_opt);
        if (head.empty() || head.size() >= full_ids.size()) return 0;
        if (std::memcmp(head.data(), full_ids.data(), head.size() * sizeof(int32_t)) != 0) return 0;
        return (int)head.size();
    };
    if (explicit_bp_msg_idx >= 0 && (size_t)(explicit_bp_msg_idx + 1) < msgs.size()) {
        int bp_tok = encode_prefix_n((size_t)(explicit_bp_msg_idx + 1));
        if (bp_tok > 0) return bp_tok;
    }
    size_t n_sys = 0;
    while (n_sys < msgs.size() && (msgs[n_sys].role == "system" || msgs[n_sys].role == "developer")) ++n_sys;
    return encode_prefix_n(n_sys);
}

// Token length of the template-owned tool-definition preamble (Anthropic render order starts with
// tools). It only counts when the zero-message rendering is an exact token prefix of this request.
static int chat_tools_prefix_tokens(const Tokenizer& tok, const std::string& model_family,
                                    const ChatTemplateOptions& opt, const std::vector<int32_t>& full_ids) {
    if (opt.tools_json.empty()) return 0;
    ChatTemplateOptions head_opt = opt;
    head_opt.add_generation_prompt = false;
    const std::vector<int32_t> head = tok.encode_chat(model_family, {}, head_opt);
    if (head.empty() || head.size() >= full_ids.size()) return 0;
    if (std::memcmp(head.data(), full_ids.data(), head.size() * sizeof(int32_t)) != 0) return 0;
    return (int)head.size();
}

// Validates an OpenAI-shaped body and renders its prompt. All failures are client errors (HTTP 400).
// `count_only` stops once the prompt is rendered (token counting needs no generation limits).
struct StructuredVocabCache {
    std::once_flag once;
    std::shared_ptr<const xe2::StructuredVocabulary> vocab;
};


inline std::shared_ptr<xe2::LiveRepoConstraintRuntime> live_repo_runtime_for(
    const HttpServerConfig& cfg, const Tokenizer& tok) {
    if (cfg.repo_grounding_root.empty()) return nullptr;
    // Keep one strong runtime per (root, model family, tokenizer shape) for the server
    // lifetime. This is what makes the 256 MiB asynchronous SAM cache warm across
    // requests instead of being rebuilt after every response.
    static std::mutex mu;
    static std::unordered_map<std::string, std::shared_ptr<xe2::LiveRepoConstraintRuntime>> cache;
    const std::string key = cfg.repo_grounding_root + "\x1f" + cfg.model_family + "\x1f" +
                            std::to_string(tok.vocab_size());
    std::lock_guard<std::mutex> lock(mu);
    auto& slot = cache[key];
    if (!slot) slot = xe2::create_live_repo_runtime(tok, cfg.repo_grounding_root);
    return slot;
}

bool prepare_openai_request(const HttpServerConfig& cfg, const Tokenizer& tok, const JsonVal& jbody, bool is_chat,
                            bool count_only, PreparedChat& p, PrepError& e,
                            StructuredVocabCache* vocab_cache = nullptr,
                            bool allow_prompt_ids = true, bool allow_empty_prompt = false,
                            Tokenizer::ChatReuse* reuse = nullptr) {
    p.is_chat = is_chat;
    // Options that change the shape of the answer cannot be ignored: n=3 used to return one choice.
    // Only the value that matches what the server does (one plain completion) is accepted.
    for (const char* key : {"n", "best_of"}) {
        if (!jbody.has(key) || jbody.at(key).type == JsonVal::Null) continue;
        const JsonVal& v = jbody.at(key);
        if (v.type != JsonVal::Number || !v.is_int || v.i64 != 1) {
            e.message = std::string(key) + " is not supported: xe-serve returns exactly one choice (omit it or pass 1)";
            return false;
        }
    }
    if (!is_chat) {
        if (jbody.has("echo") && jbody.at("echo").type != JsonVal::Null &&
            !(jbody.at("echo").type == JsonVal::Bool && !jbody.at("echo").b)) {
            e.message = "echo is not supported (omit it or pass false)";
            return false;
        }
        if (jbody.has("suffix") && jbody.at("suffix").type != JsonVal::Null) {
            e.message = "suffix is not supported (omit it)";
            return false;
        }
    }
    bool have_flag = false;
    if (!read_optional_bool(jbody, "stream", p.stream, have_flag, e.message)) return false;
    if (!read_optional_bool(jbody, "return_progress", p.return_progress, have_flag, e.message)) return false;
    if (jbody.has("stream_options") && jbody.at("stream_options").type != JsonVal::Null) {
        const auto& so = jbody.at("stream_options");
        if (so.type != JsonVal::Object) {
            e.message = "stream_options must be an object";
            return false;
        }
        if (!read_optional_bool(so, "include_usage", p.include_usage, have_flag, e.message)) {
            e.message = "stream_options." + e.message;
            return false;
        }
    }

    p.chat_opt.add_generation_prompt = true;
    if (!parse_thinking_options(jbody, cfg.default_thinking, cfg.default_reasoning_effort, p.chat_opt, e.message,
                                cfg.default_effort_explicit, cfg.default_effort_medium)) return false;
    int req_think_budget = -1;
    if (!xe2::parse_thinking_token_budget(jbody, cfg.default_thinking_token_budget, req_think_budget, e.message)) {
        return false;
    }
    std::string req_think_budget_msg;
    if (!xe2::parse_thinking_budget_message(jbody, cfg.default_thinking_budget_message, req_think_budget_msg, e.message)) {
        return false;
    }
    const bool req_think_msg_explicit =
        (jbody.has("thinking_budget_message") && jbody.at("thinking_budget_message").type != JsonVal::Null) ||
        (jbody.has("reasoning") && jbody.at("reasoning").type == JsonVal::Object &&
         jbody.at("reasoning").has("budget_message") && jbody.at("reasoning").at("budget_message").type != JsonVal::Null) ||
        (jbody.has("chat_template_kwargs") && jbody.at("chat_template_kwargs").type == JsonVal::Object &&
         jbody.at("chat_template_kwargs").has("thinking_budget_message") &&
         jbody.at("chat_template_kwargs").at("thinking_budget_message").type != JsonVal::Null);
    xe2::HesitationConfig req_hesitation;
    if (!xe2::parse_hesitation_config(jbody, cfg.default_hesitation, req_hesitation, e.message)) {
        return false;
    }
    if (req_think_budget == 0) {
        p.chat_opt.enable_thinking = false;
        p.chat_opt.effort = ThinkEffort::Off;
        p.chat_opt.effort_numeric = 0;
    }
    if (is_chat && jbody.has("functions") && jbody.at("functions").type == JsonVal::Array && !jbody.at("functions").arr.empty()) {
        e.message = "Legacy 'functions' / 'function_call' are not supported by xe-serve; use OpenAI 'tools' / 'tool_choice' instead.";
        return false;
    }
    if (!parse_tools_and_choice(jbody, is_chat, cfg.model_family, tok, p.chat_opt, p.tool_schemas, e.message)) return false;
    p.tools_enabled = is_chat && !p.chat_opt.tools_json.empty();

    GenerateRequest& greq = p.greq;
    if (!xe2::proto::parse_priority_weight(jbody, greq.priority_weight, e.message)) return false;
    if (is_chat) {
        if (!jbody.has("messages") || jbody.at("messages").type != JsonVal::Array || jbody.at("messages").arr.empty()) {
            e.message = "Missing non-empty 'messages' array";
            return false;
        }
        std::vector<ChatMessage> msgs;
        std::vector<std::pair<size_t, size_t>> msg_images; // per message: [first, count) into greq.images
        const auto& jmsgs = jbody.at("messages");
        for (size_t mi = 0; mi < jmsgs.arr.size(); ++mi) {
            const auto& jm = jmsgs.arr[mi];
            if (jm.type != JsonVal::Object || !jm.has("role") || jm.at("role").type != JsonVal::String) {
                e.message = "messages[" + std::to_string(mi) + "] must be an object with a string 'role'";
                return false;
            }
            ChatMessage m;
            m.role = jm.at("role").str;
            // The role name is spliced into control-token scaffolding, so only known roles
            // may pass: anything else could open or close turns of its own.
            if (!Tokenizer::is_supported_role(m.role)) {
                e.message = "Unsupported message role at messages[" + std::to_string(mi) +
                            "]: expected system, user, assistant, tool or developer";
                return false;
            }
            const size_t first_image = greq.images.size();
            if (jm.has("content")) {
                std::string cerr;
                if (!extract_message_content(jm.at("content"), cfg.vision, cfg.vision_probe, cfg.frame_resolve,
                                             m, greq.images, cerr)) {
                    e.message = "messages[" + std::to_string(mi) + "]." + cerr;
                    return false;
                }
            }
            msg_images.emplace_back(first_image, greq.images.size() - first_image);
            if (m.role == "assistant") {
                // Prior-turn reasoning is rendered back into the template; `reasoning` wins
                // over the deprecated `reasoning_content` spelling.
                if (jm.has("reasoning") && jm.at("reasoning").type == JsonVal::String) {
                    m.reasoning = jm.at("reasoning").str;
                } else if (jm.has("reasoning_content") && jm.at("reasoning_content").type == JsonVal::String) {
                    m.reasoning = jm.at("reasoning_content").str;
                }
                if (jm.has("tool_calls") && jm.at("tool_calls").type != JsonVal::Null) {
                    std::string tc_err;
                    if (!parse_message_tool_calls(jm.at("tool_calls"), m.tool_calls, tc_err)) {
                        e.message = "messages[" + std::to_string(mi) + "]." + tc_err;
                        return false;
                    }
                }
                if (jm.has("_xe_content_blocks") && jm.at("_xe_content_blocks").type != JsonVal::Null) {
                    std::string blk_err;
                    if (!parse_message_blocks(jm.at("_xe_content_blocks"), m, blk_err)) {
                        e.message = "messages[" + std::to_string(mi) + "]." + blk_err;
                        return false;
                    }
                }
            } else if (m.role == "tool") {
                if (jm.has("tool_call_id") && jm.at("tool_call_id").type == JsonVal::String) {
                    m.tool_call_id = jm.at("tool_call_id").str;
                }
                if (jm.has("name") && jm.at("name").type == JsonVal::String) {
                    m.name = jm.at("name").str;
                }
            }
            msgs.push_back(std::move(m));
        }
        if (!count_only && cfg.tool_loop_guard > 0) {
            if (!xe2::ToolLoopGuard::valid_threshold(cfg.tool_loop_guard)) {
                e.message = "tool_loop_guard threshold must be 0 or in [3, 16]";
                return false;
            }
            xe2::ToolLoopGuard hist_guard(cfg.tool_loop_guard, xe2::ToolLoopGuard::Action::Refuse);
            if (const auto trig = hist_guard.check_history(msgs)) {
                e.message = std::string(trig->diagnostic);
                return false;
            }
        }
        std::vector<int> explicit_bps;
        if (jbody.has("_xe_cache_breakpoints_msg_idx") && jbody.at("_xe_cache_breakpoints_msg_idx").type == JsonVal::Array) {
            for (const auto& v : jbody.at("_xe_cache_breakpoints_msg_idx").arr) {
                if (v.type == JsonVal::Number && explicit_bps.size() < 4) explicit_bps.push_back((int)v.as_int(0));
            }
        } else if (jbody.has("_xe_cache_breakpoint_msg_idx") &&
                   jbody.at("_xe_cache_breakpoint_msg_idx").type == JsonVal::Number) {
            explicit_bps.push_back((int)jbody.at("_xe_cache_breakpoint_msg_idx").as_int(-1));
        }
        greq.cache_control_present = !explicit_bps.empty();
        const int explicit_bp = explicit_bps.empty() ? -2 : explicit_bps.front();
        size_t n_sys = 0;
        while (n_sys < msgs.size() && (msgs[n_sys].role == "system" || msgs[n_sys].role == "developer")) ++n_sys;
        const size_t desired_prefix_msgs =
            (explicit_bp >= 0 && (size_t)(explicit_bp + 1) < msgs.size())
                ? (size_t)(explicit_bp + 1)
                : n_sys;
        try {
            int prefix_tokens = 0;
            greq.prompt_ids = tok.encode_chat_with_prefix(cfg.model_family, msgs, p.chat_opt,
                                                          desired_prefix_msgs, &prefix_tokens, reuse);
            if (explicit_bp == -1) {
                prefix_tokens = chat_tools_prefix_tokens(tok, cfg.model_family, p.chat_opt, greq.prompt_ids);
            }
            if (prefix_tokens == 0 && !explicit_bps.empty() && n_sys > 0) {
                prefix_tokens = chat_system_prefix_tokens(tok, cfg.model_family, msgs, p.chat_opt, greq.prompt_ids, -1);
            }
            greq.system_prefix_tokens = prefix_tokens;
            if (!greq.cache_read_tokens) greq.cache_read_tokens = std::make_shared<std::atomic<int>>(-1);
        } catch (const std::invalid_argument& ex) {
            e.message = ex.what();
            return false;
        }
        if (!greq.images.empty()) {
            // The vision encoder pairs images with <|image_pad|> runs by position, so images follow the
            // rendered order (tool turns may be reordered to match assistant.tool_calls[].id).
            std::vector<RequestImage> rendered;
            rendered.reserve(greq.images.size());
            for (size_t mi : tok.chat_image_message_order(cfg.model_family, msgs, p.chat_opt)) {
                const auto [first, count] = msg_images[mi];
                for (size_t k = 0; k < count; ++k) rendered.push_back(std::move(greq.images[first + k]));
            }
            greq.images = std::move(rendered);
        }
    } else {
        if (!xe2::parse_completion_prompt(tok, jbody, allow_prompt_ids, greq.prompt_ids, e.message)) {
            return false;
        }
    }
    if (greq.prompt_ids.empty() && !allow_empty_prompt) {
        e.message = "Prompt encoded to 0 tokens";
        return false;
    }
    if (count_only) return xe2::parse_logit_bias(jbody, greq.sampling, e.message, tok.vocab_size());
    // Room for prompt + generation: max_seq, or the unified KV pool when it is smaller. A prompt that
    // cannot prefill is the client's input (HTTP 400 here, before any SSE header), not an engine failure.
    int context = cfg.max_seq;
    if (cfg.kv_pool_capacity_tokens) {
        const int pool = cfg.kv_pool_capacity_tokens();
        if (pool > 0 && pool < context) {
            context = pool;
            e.pool_limited = true;
        }
    }
    if ((int)greq.prompt_ids.size() >= context) {
        e.context_overflow = true;
        e.prompt_tokens = (int)greq.prompt_ids.size();
        e.context_limit = context - 1;
        e.message = e.pool_limited
            ? "Prompt length (" + std::to_string(greq.prompt_ids.size()) + " tokens) does not fit the unified KV pool (capacity " +
                  std::to_string(context) + " tokens, one must stay free to generate" +
                  (cfg.kv_pool_explain ? "; " + cfg.kv_pool_explain((int)greq.prompt_ids.size() + 1) : std::string()) +
                  "); shorten the prompt, start the server with "
                  "--kv-quant int8 or int4, lower --max-concurrent, or raise --kv-pool-mb"
            : "Prompt length (" + std::to_string(greq.prompt_ids.size()) +
                  ") exceeds server max_seq (" + std::to_string(cfg.max_seq) + ")";
        return false;
    }

    int avail = context - (int)greq.prompt_ids.size();
    int64_t max_tok64 = (cfg.default_max_tokens > 0) ? (int64_t)cfg.default_max_tokens : (int64_t)avail;
    greq.max_tokens_defaulted = true;
    if (!check_optional_number(jbody, "max_completion_tokens", e.message) ||
        !check_optional_number(jbody, "max_tokens", e.message)) return false;
    if (jbody.has("max_completion_tokens") && jbody.at("max_completion_tokens").type == JsonVal::Number) {
        max_tok64 = jbody.at("max_completion_tokens").as_int(avail);
        greq.max_tokens_defaulted = false;
    } else if (jbody.has("max_tokens") && jbody.at("max_tokens").type == JsonVal::Number) {
        max_tok64 = jbody.at("max_tokens").as_int(avail);
        greq.max_tokens_defaulted = false;
    }
    if (max_tok64 < 1) {
        e.message = "max_tokens must be >= 1";
        return false;
    }
    greq.max_tokens = (max_tok64 > (int64_t)avail) ? avail : (int)max_tok64;
    if (!parse_sampling_overrides(jbody, cfg.default_sampling, greq.sampling, e.message, tok.vocab_size(),
                                  cfg.model_card_top_k) ||
        !xe2::parse_logprobs(jbody, is_chat, greq.sampling, e.message)) return false;
    if (!parse_stop_strings(jbody, greq.stop_strings, e.message)) return false;
    greq.stop_on_eos = true;
    // Read from the final prompt ids, so chat, completions, Messages, Responses and tool continuations agree.
    p.prompt_reasoning = tok.prompt_reasoning(cfg.model_family, greq.prompt_ids,
                                              is_chat ? tok.chat_tool_choice_prefill(cfg.model_family, p.chat_opt) : "");
    const PromptReasoning prompt_reasoning = p.prompt_reasoning;
    const Tokenizer::ReasoningSplitter rsplit(cfg.model_family, prompt_reasoning);
    greq.thinking_close_id = rsplit.end_tag().empty() ? -1 : tok.token_to_id(rsplit.end_tag());
    // Tool requests: a tool call that starts before </think> (or [/THINK]) also ends the reasoning block (#48).
    {
        const ToolFormat tf = tool_format_for(cfg.model_family, tok);
        if (p.tools_enabled && rsplit.start_tag() == "<think>" && (tf == ToolFormat::Qwen || tf == ToolFormat::Glm)) {
            greq.thinking_tool_call_id = tok.token_to_id("<tool_call>");
        } else if (p.tools_enabled && rsplit.start_tag() == "[THINK]" && tf == ToolFormat::MistralV15) {
            greq.thinking_tool_call_id = tok.token_to_id("[TOOL_CALLS]");
        } else {
            greq.thinking_tool_call_id = -1;
        }
    }
    if (!request_thinking_budget(tok, cfg.model_family, prompt_reasoning, req_think_budget, cfg.thinking_budget_enforced,
                                 greq.thinking_budget, e.message, greq.thinking_tool_call_id, req_think_budget_msg)) return false;
    if (req_hesitation.enabled()) {
        if (!cfg.hesitation_enforced) {
            e.message = "hesitation_dampen / spiral_monitor is only supported on the Qwen4 non-DFlash batched serve path (--max-concurrent > 1)";
            return false;
        }
        if (prompt_reasoning == PromptReasoning::Unknown) {
            e.message = "hesitation_dampen / spiral_monitor cannot be enforced: prompt ends inside reasoning open tag";
            return false;
        }
        if (req_hesitation.words.empty()) {
            req_hesitation.words = xe2::hesitation_preset_words(req_hesitation.phrases);
        }
        if (req_hesitation.bias_ids.empty() && !req_hesitation.words.empty()) {
            req_hesitation.bias_ids = xe2::resolve_hesitation_bias_ids(tok, req_hesitation.words);
        }
        if ((req_hesitation.dampen_at > 0 || (req_hesitation.close_at > 0 && !req_hesitation.word_match)) &&
            req_hesitation.bias_ids.empty()) {
            e.message = "hesitation rule resolved zero single-token IDs for this tokenizer; adjust hesitation_phrases or enable hesitation_word_match";
            return false;
        }
        // Ensure ThinkingBudget tracks BeforeThink -> InThink -> Closed and can honor trigger_spiral()
        // even when no explicit --thinking-token-budget was supplied.
        if (req_think_budget < 0 && prompt_reasoning != PromptReasoning::Closed) {
            const std::string eff_msg = (req_think_msg_explicit || cfg.default_thinking_budget_message_explicit)
                                            ? req_think_budget_msg
                                            : (req_think_budget_msg.empty() ? std::string(xe2::kDefaultThinkingBudgetMessage)
                                                                            : req_think_budget_msg);
            if (!request_thinking_budget(tok, cfg.model_family, prompt_reasoning, xe2::kHesitationSentinelBudget,
                                         cfg.thinking_budget_enforced, greq.thinking_budget, e.message,
                                         greq.thinking_tool_call_id, eff_msg)) return false;
        }
        greq.hesitation = std::move(req_hesitation);
    }
    if (vocab_cache) {
        const bool starts_in_thinking = prompt_reasoning == PromptReasoning::Open;
        try {
            const auto format = xe2::parse_response_format(jbody);
            const bool constrain_tools = cfg.constrain_mistral_tools && p.tools_enabled &&
                tool_format_for(cfg.model_family, tok) == ToolFormat::MistralV15;
            if (format.grammar && (p.tools_enabled || !greq.stop_strings.empty()))
                throw std::invalid_argument("structured response_format cannot be combined with tools or stop strings");
            if (format.grammar || constrain_tools) {
                std::call_once(vocab_cache->once, [&] {
                    vocab_cache->vocab = xe2::build_structured_vocabulary(tok);
                });
            }
            if (constrain_tools) {
                greq.mistral_tools = std::make_shared<xe2::MistralToolConstraint>(
                    tok, vocab_cache->vocab, jbody.at("tools"), p.chat_opt);
            } else if (format.grammar) {
                const bool inkling = cfg.model_family == "inkling2" || cfg.model_family == "inkling2_loop";
                const int thinking_start = is_chat && inkling && p.chat_opt.enable_thinking &&
                    p.chat_opt.effort != ThinkEffort::Off ? tok.token_to_id(rsplit.start_tag()) : -1;
                // In a pre-closed reasoning prompt the close control token is impossible in the
                // continuation. Structured requests always use full-vocabulary CPU selection, so
                // this veto is exact there (including while the grammar is in its reasoning phase).
                if (prompt_reasoning == PromptReasoning::Closed)
                    greq.sampling.suppressed_token_id = greq.thinking_close_id;
                std::shared_ptr<xe2::LiveRepoConstraintRuntime> live_repo;
                try {
                    live_repo = live_repo_runtime_for(cfg, tok);
                } catch (const std::exception& ex) {
                    throw std::invalid_argument(std::string("repo grounding root unavailable: ") + ex.what());
                }
                greq.structured = std::make_shared<xe2::StructuredOutput>(format, tok,
                    vocab_cache->vocab, starts_in_thinking, rsplit.end_tag(), thinking_start, std::move(live_repo));
            }
        } catch (const std::invalid_argument& ex) {
            e.message = ex.what();
            return false;
        }
    }
    if (cfg.model_family == "muse_glimmer" && cfg.max_concurrent > 1) {
        const auto& sampling = greq.sampling;
        if (sampling.repetition_guard || sampling.max_generation_seconds > 0) {
            e.message = "Muse batching does not support repetition_guard or max_generation_seconds";
            return false;
        }
        const bool penalties_ok = !sampling.has_penalties() || xe2::PenalizedTopK::eligible(sampling);
        if (greq.structured || !penalties_ok || sampling.reports_logprobs() ||
            sampling.suppressed_token_id >= 0 ||
            (sampling.temperature > 0 && (sampling.top_k <= 0 || sampling.top_k > 64))) {
            e.message = "Muse batching supports greedy or top_k 1..64, without negative penalties, "
                        "repetition_penalty below 1, logit bias, structured output or logprobs";
            return false;
        }
        if (!greq.images.empty()) {
            if (!cfg.vision || !cfg.prepare_muse_vision) {
                e.message = "Muse Vision is disabled";
                return false;
            }
            try {
                if (!cfg.prepare_muse_vision(greq)) {
                    e.vision_busy = true;
                    e.message = "Muse vision prefill capacity exhausted, retry later";
                    return false;
                }
            } catch (const std::exception& ex) {
                e.message = ex.what();
                return false;
            }
        }
    }
    return true;
}

// Event callbacks for one generation. A callback returning false means the client is gone.
struct GenSink {
    std::function<bool(const std::string&)> on_reasoning;
    std::function<bool(const std::string&)> on_content;
    std::function<bool(const ParsedToolCall&)> on_tool_call;
    // Set by an adapter that streams Qwen XML calls while they decode: on_tool_start when the call's name is read (index,
    // id, name), on_tool_args with each piece of its arguments' JSON, on_tool_end with the call. on_tool_call then sees
    // only the calls that arrive whole.
    std::function<bool(const ParsedToolCall&)> on_tool_start;
    std::function<bool(const std::string&)> on_tool_args;
    std::function<bool(const ParsedToolCall&)> on_tool_end;
    std::function<bool()> on_wait; // polled while the request is queued or prefilling (keep-alives)
    std::function<bool(const xe2::PromptProgress&)> on_prompt_progress;
    xe2::HttpLogprobReports* logprobs = nullptr;
};

struct GenResult {
    GenerateStats stats;
    bool client_disconnected = false;
    bool failed = false;
    std::string error;
    std::string error_code;
    std::string matched_stop; // stop string that ended generation, if any
    std::string full_reasoning;
    std::string full_content;
    int reasoning_tokens = 0; // O(1) incrementally tracked reasoning tokens
    std::vector<ParsedToolCall> tool_calls;
    bool tool_call_cut = false; // a streamed call ended cut (output ended inside it, or its body did not parse)
};

// Runs generation for a prepared request: token stream -> UTF-8 decode -> reasoning split ->
// stop strings (visible text only) -> tool-call parsing -> sink events.
GenResult run_generation(const HttpServerConfig& cfg, const Tokenizer& tok, const GenerateFn& generate_fn,
                         PreparedChat& p, int cfd, const GenSink& sink, xe2::HttpMetricsRegistry& metrics) {
    GenResult r;
    const bool is_chat = p.is_chat;
    const bool tools_enabled = p.tools_enabled;
    Tokenizer::StreamDecoder sdec(tok, /*skip_special=*/false);
    Tokenizer::ReasoningSplitter rsplit(cfg.model_family, p.prompt_reasoning);
    rsplit.set_tool_call_token(p.greq.thinking_tool_call_id);
    rsplit.set_end_tag_token(p.greq.thinking_close_id);
    StopStringFilter stop_filter(p.greq.stop_strings);
    std::optional<xe2::StopLogprobBuffer> stop_reports;
    if (sink.logprobs && stop_filter.active()) stop_reports.emplace(*sink.logprobs);
    const ToolFormat tool_format = tool_format_for(cfg.model_family, tok);
    ToolCallStreamParser tool_parser(p.tool_schemas, tool_format);
    tool_parser.stream_calls(static_cast<bool>(sink.on_tool_start));

    auto emit_delta = [&](const ReasoningDelta& d) -> bool {
        if (d.reasoning.empty() && d.content.empty()) return true;
        r.full_reasoning += d.reasoning;
        r.full_content += d.content;
        if (!d.reasoning.empty() && sink.on_reasoning && !sink.on_reasoning(d.reasoning)) {
            r.client_disconnected = true;
            return false;
        }
        if (!d.content.empty() && sink.on_content && !sink.on_content(d.content)) {
            r.client_disconnected = true;
            return false;
        }
        return true;
    };

    const int loop_thresh = (tools_enabled && xe2::ToolLoopGuard::valid_threshold(cfg.tool_loop_guard))
        ? cfg.tool_loop_guard : 0;
    xe2::ToolLoopGuard turn_loop_guard(loop_thresh, xe2::ToolLoopGuard::Action::Finish);
    bool tool_loop_triggered = false;

    // A Mistral turn can end with a broken call after several valid ones. Check the loop guard
    // immediately, but publish calls and the text following each only once the turn parses.
    std::vector<std::string> mistral_following_text;
    auto emit_tool_calls = [&](const std::vector<ParsedToolCall>& calls) -> bool {
        for (const auto& tc : calls) {
            if (turn_loop_guard.observe(tc.name, tc.arguments_json)) {
                tool_loop_triggered = true;
                return false;
            }
            r.tool_calls.push_back(tc);
            if (tool_format == ToolFormat::MistralV15) {
                mistral_following_text.emplace_back();
            } else if (sink.on_tool_call && !sink.on_tool_call(tc)) {
                r.client_disconnected = true;
                return false;
            }
        }
        return true;
    };

    // Streaming calls: the parser's events in order. A call that may be the one that trips the loop guard is held until
    // it is whole, so a call the guard refuses never reaches the client, as when calls arrive whole.
    std::vector<ToolStreamEvent> held;
    auto emit_tool_out = [&](const ToolParseOut& out) -> bool {
        if (!tool_parser.streams_calls()) {
            if (!mistral_following_text.empty()) mistral_following_text.back() += out.content;
            else if (!out.content.empty() && !emit_delta(ReasoningDelta{"", out.content})) return false;
            return out.calls.empty() || emit_tool_calls(out.calls);
        }
        auto send = [&](const ToolStreamEvent& ev) -> bool {
            const bool ok = ev.kind == ToolStreamEvent::Start ? sink.on_tool_start(ev.call)
                          : ev.kind == ToolStreamEvent::Args  ? !sink.on_tool_args || sink.on_tool_args(ev.text)
                                                              : !sink.on_tool_end || sink.on_tool_end(ev.call);
            if (!ok) r.client_disconnected = true;
            return ok;
        };
        for (const auto& ev : out.events) {
            switch (ev.kind) {
                case ToolStreamEvent::Text:
                    if (!emit_delta(ReasoningDelta{"", ev.text})) return false;
                    break;
                case ToolStreamEvent::Call:
                    if (!emit_tool_calls({ev.call})) return false;
                    break;
                case ToolStreamEvent::Start:
                    if (turn_loop_guard.may_trigger(ev.call.name)) held.push_back(ev);
                    else if (!send(ev)) return false;
                    break;
                case ToolStreamEvent::Args:
                    if (!held.empty()) held.push_back(ev);
                    else if (!send(ev)) return false;
                    break;
                case ToolStreamEvent::End:
                    if (!ev.cut && turn_loop_guard.observe(ev.call.name, ev.call.arguments_json)) {
                        tool_loop_triggered = true;
                        held.clear();
                        return false;
                    }
                    for (const auto& h : held) {
                        if (!send(h)) return false;
                    }
                    held.clear();
                    if (!ev.cut) r.tool_calls.push_back(ev.call);
                    r.tool_call_cut |= ev.cut;
                    if (!send(ev)) return false;
                    break;
            }
        }
        return true;
    };
    bool mistral_body = false;
    if (tools_enabled) {
        // A named tool_choice puts the call's opening in the prompt, so a streamed call opens before the first token.
        const std::string tc_prefill = tok.chat_tool_choice_prefill(cfg.model_family, p.chat_opt);
        if (!tc_prefill.empty()) {
            mistral_body = tool_format == ToolFormat::MistralV15;
            const ToolParseOut opened = tool_parser.push(tc_prefill);
            if (tool_parser.streams_calls()) emit_tool_out(opened);
        }
        if (cfg.model_family.starts_with("qwen4") ||
            cfg.model_family == "minicpmo" || cfg.model_family == "minicpmo55" ||
            tool_format == ToolFormat::MistralV15)
            tool_parser.use_control_tokens(tok);
    }

    auto emit_safe_content = [&](const std::string& safe) -> bool {
        if (safe.empty()) return true;
        if (stop_reports) stop_reports->release(safe.size());
        if (!tools_enabled) {
            return emit_delta(ReasoningDelta{"", safe});
        }
        return emit_tool_out(tool_parser.push(safe));
    };

    // P1-7: Split reasoning BEFORE stop-string filtering so stop strings only match visible content!
    auto feed_split = [&](int32_t tid, const ReasoningDelta& d) -> bool {
        if (stop_reports) stop_reports->split(d, sdec.buffered_bytes() + rsplit.buffered_bytes());
        if (!d.reasoning.empty()) {
            if (!emit_delta(ReasoningDelta{d.reasoning, ""})) return false;
        }
        if (!d.content.empty()) {
            if (tools_enabled) tool_parser.note_visible_token(tid, d.content);
            std::string safe = stop_filter.push(d.content);
            if (!safe.empty()) {
                if (!emit_safe_content(safe)) return false;
            }
        }
        return !stop_filter.stopped();
    };
    auto feed_visible = [&](int32_t tid, const std::string& text, int token_units = 1) -> bool {
        if (text.empty()) return true;
        // The native opener ends reasoning. In the rest of the turn, literal
        // [THINK] text in JSON arguments must reach the tool parser verbatim.
        if (!is_chat || mistral_body) return feed_split(tid, ReasoningDelta{"", text});
        const auto delta = rsplit.push(tid, text, token_units);
        if (tools_enabled && tool_format == ToolFormat::MistralV15 &&
            tid >= 0 && tid == p.greq.thinking_tool_call_id && tok.is_special_token(tid)) mistral_body = true;
        return feed_split(tid, delta);
    };

    int cb_tok_count = 0;
    int pending_sdec_tokens = 0;
    auto peer_disconnected = [&]() -> bool {
        struct pollfd pfd{};
        pfd.fd = cfd;
        pfd.events = POLLRDHUP | POLLHUP | POLLERR;
        if (::poll(&pfd, 1, 0) > 0 && (pfd.revents & (POLLRDHUP | POLLHUP | POLLERR))) {
            r.client_disconnected = true;
            return true;
        }
        return false;
    };
    // Backends poll this while a slot is queued or prefilling (before any token exists).
    p.greq.abort_probe = [&]() {
        if (sink.on_wait && !sink.on_wait()) {
            r.client_disconnected = true;
            return true;
        }
        return stop_requested() || peer_disconnected();
    };
    if (sink.on_prompt_progress) {
        p.greq.on_prompt_progress = [&](const xe2::PromptProgress& prog) -> bool {
            if (stop_requested() || peer_disconnected()) return false;
            if (!sink.on_prompt_progress(prog)) {
                r.client_disconnected = true;
                return false;
            }
            return true;
        };
    }

    p.greq.on_generated_token = [&metrics] { metrics.record_live_token(); };
    try {
        r.stats = generate_fn(p.greq, [&](int32_t tid, const xe2::TokenLogprobInfo* info) -> bool {
            if (stop_requested()) return false;
            if ((++cb_tok_count & 3) == 0) {
                if (peer_disconnected()) return false;
                if (sink.on_wait && !sink.on_wait()) { r.client_disconnected = true; return false; }
            }
            std::string raw_tok = tok.decode_token_raw(tid, /*skip_special=*/false);
            const bool keep_reason = is_reasoning_tag_token(raw_tok, cfg.model_family);
            const bool keep_tool = tools_enabled && is_tool_tag_token(raw_tok, tool_format);
            if (tok.is_special_token(tid) && !keep_reason && !keep_tool) {
                return true;
            }
            if (keep_reason || keep_tool) {
                // P2-9: Flush pending UTF-8 bytes from StreamDecoder BEFORE the control tag!
                if (is_chat) {
                    std::string pre = sdec.finish();
                    const int pre_units = pending_sdec_tokens;
                    pending_sdec_tokens = 0;
                    if (!pre.empty() && !feed_visible(-1, pre, pre_units)) return false;
                    if (stop_reports) stop_reports->record(nullptr, raw_tok);
                    if (!feed_visible(tid, raw_tok, /*token_units=*/0)) return false;
                }
                return true;
            }
            std::string piece = sdec.push(tid);
            if (stop_reports) stop_reports->record(info, raw_tok);
            else if (sink.logprobs) sink.logprobs->record(info, raw_tok);
            if (piece.empty()) {
                ++pending_sdec_tokens;
                return true;
            }
            const int piece_units = 1 + pending_sdec_tokens;
            pending_sdec_tokens = 0;
            return feed_visible(tid, piece, piece_units);
        });
    } catch (const std::exception& ex) {
        p.greq.abort_probe = nullptr;
        p.greq.on_prompt_progress = nullptr;
        r.failed = true;
        r.error = ex.what();
        return r;
    }
    p.greq.abort_probe = nullptr;
    p.greq.on_prompt_progress = nullptr;

    if (stop_filter.stopped()) r.stats.finish_reason = "stop";

    if (!r.client_disconnected && !tool_loop_triggered) {
        std::string tail = sdec.finish();
        const int tail_units = pending_sdec_tokens;
        pending_sdec_tokens = 0;
        if (!tail.empty() && !stop_filter.stopped() && !tool_loop_triggered) {
            feed_visible(-1, tail, tail_units);
        }
        if (is_chat && !stop_filter.stopped() && !tool_loop_triggered) {
            feed_split(-1, rsplit.finish());
        }
        if (stop_filter.stopped()) r.stats.finish_reason = "stop";
        if (!stop_filter.stopped() && !tool_loop_triggered) {
            std::string rem = stop_filter.finish();
            if (!rem.empty()) emit_safe_content(rem);
        }
        if (tools_enabled && !r.client_disconnected && !tool_loop_triggered) {
            emit_tool_out(tool_parser.finish(r.stats.finish_reason == "length"));
        }
    }
    if (tool_loop_triggered) r.stats.finish_reason = "tool_loop";
    if (stop_filter.stopped()) r.matched_stop = stop_filter.matched();
    if (tool_parser.invalid_call() && r.tool_calls.empty()) {
        r.tool_calls.clear();
        r.tool_call_cut = true;
        // Preserve actual output limits and user stop sequences. A natural stop with a broken
        // tool frame is a generation failure. Keep the payload out of errors and request logs.
        if (r.stats.finish_reason == "stop" && !stop_filter.stopped() && !r.client_disconnected) {
            r.failed = true;
            r.error_code = "invalid_tool_call";
            r.error = "Model produced a malformed or incomplete tool call.";
        }
    } else if (!r.client_disconnected) {
        if (tool_parser.invalid_call() && !mistral_following_text.empty()) {
            // A malformed Mistral sibling never wipes already-parsed valid calls. Surface its
            // fragment in assistant content without raw [TOOL_CALLS]/[ARGS]/[CALL_ID] control tags.
            std::string recovered = tool_parser.invalid_call_text();
            for (const char* tag : {"[TOOL_CALLS]", "[ARGS]", "[CALL_ID]"}) {
                const size_t tlen = std::strlen(tag);
                for (size_t p; (p = recovered.find(tag)) != std::string::npos;) recovered.erase(p, tlen);
            }
            mistral_following_text.back() += recovered;
        }
        for (size_t i = 0; i < mistral_following_text.size(); ++i) {
            if (sink.on_tool_call && !sink.on_tool_call(r.tool_calls[i])) {
                r.client_disconnected = true;
                break;
            }
            if (!emit_delta(ReasoningDelta{"", mistral_following_text[i]})) break;
        }
    }
    if (r.stats.prompt_tokens <= 0) r.stats.prompt_tokens = (int)p.greq.prompt_ids.size();
    if (!r.full_reasoning.empty()) {
        r.reasoning_tokens = std::min(r.stats.completion_tokens, std::max(0, rsplit.reasoning_tokens()));
    } else {
        r.reasoning_tokens = 0;
    }
    return r;
}

// Anthropic cache accounting for pinned breakpoint #0 is explicit: ordinary prefix reuse inside the
// engine is invisible to clients unless the request carried cache_control breakpoints. `system_prefix_tokens`
// is the token position of that breakpoint when cache_control was present (despite the historical field name).
// clients unless the request carried cache_control breakpoints.
static int anthropic_cache_read_tokens(const PreparedChat& prep, int prompt_tokens, int cached_tokens) {
    if (!prep.greq.cache_control_present) return 0;
    return std::max(0, std::min(cached_tokens, prompt_tokens));
}

static int anthropic_cache_creation_tokens(const HttpServerConfig& cfg, const PreparedChat& prep,
                                           int prompt_tokens, int cached_tokens) {
    if (!cfg.prefix_cache || !prep.greq.cache_control_present) return 0;
    const int boundary = std::max(0, std::min(prep.greq.system_prefix_tokens, prompt_tokens));
    return std::max(0, boundary - anthropic_cache_read_tokens(prep, prompt_tokens, cached_tokens));
}

xe2::proto::UsageCounts usage_from(const GenerateStats& st) {
    xe2::proto::UsageCounts u;
    u.prompt_tokens = st.prompt_tokens;
    u.cached_tokens = std::max(0, std::min(st.cached_tokens, st.prompt_tokens));
    u.completion_tokens = st.completion_tokens;
    return u;
}

void log_warnings(const char* tag, const std::vector<std::string>& warnings) {
    std::set<std::string> seen;
    for (const auto& w : warnings) {
        if (seen.insert(w).second) std::fprintf(stderr, "[%s] warning: %s\n", tag, w.c_str());
    }
}

// ---- auth ------------------------------------------------------------------------------------

// Accepts `Authorization: Bearer <key>` or `x-api-key: <key>`.
bool request_authorized(const HttpRequest& req, const std::string& api_key) {
    return xe2::proto::is_authorized_headers(req.headers, api_key);
}

bool is_loopback_host(const std::string& host) {
    return host == "127.0.0.1" || host == "localhost" || host.rfind("127.", 0) == 0;
}

// "/v1/sessions/{id}/branches" with a non-empty id that contains no '/'.
bool is_session_branches_path(const std::string& path) {
    constexpr std::string_view head = "/v1/sessions/", tail = "/branches";
    if (path.size() <= head.size() + tail.size() || !path.starts_with(head) || !path.ends_with(tail)) return false;
    const std::string_view id = std::string_view(path).substr(head.size(), path.size() - head.size() - tail.size());
    return id.find('/') == std::string_view::npos;
}

void handle_residency(int fd, const HttpRequest& req, ModelResidency& model, const std::string& id) {
    if (!controller_authorized(req, model))
        return send_http_error(fd, 403, "Forbidden", "Local controller required", "");
    const bool probe = req.path == "/v1/residency";
    if (req.method != (probe ? "GET" : "POST"))
        return send_http_error(fd, 405, "Method Not Allowed", "Unexpected method", "");
    if (req.has_query || (!req.body.empty() && (probe || req.body != "{}")))
        return send_http_error(fd, 400, "Bad Request", "Residency accepts no parameters", "");
    const bool load = req.path == "/v1/load";
    if (!probe) {
        const int result = stop_requested() ? 503 : model.change(load);
        if (result == 409)
            return send_http_error(fd, 409, "Conflict", "Model in use or changing state", "");
        if (result != 200)
            return send_http_error(fd, 503, "Service Unavailable", "Model transition failed", "");
    }
    const char* state = probe ? model.status() : (load ? "loaded" : "sleeping");
    send_http_json(fd, 200, "OK", std::string("{\"state\":\"") + state +
                   "\",\"model\":" + json_escape(id) + "}", "");
}

std::string build_capabilities_json(const HttpServerConfig& cfg, const Tokenizer& tok, bool residency = false) {
    ChatTemplateOptions think_opt;
    think_opt.enable_thinking = true;
    think_opt.effort = ThinkEffort::High;
    const bool is_nemochonk = cfg.model_family == "nemochonk";
    const bool is_muse = cfg.model_family == "muse_glimmer" || cfg.model_family == "muse_glimmer_text";
    const bool reasoning = (default_prompt_reasoning(tok, cfg.model_family, think_opt) == PromptReasoning::Open) ||
                           ((is_nemochonk || is_muse) && tok.reasoning_block(cfg.model_family).open_id >= 0);
    const bool tools = family_supports_tools(cfg.model_family, tok);
    char idle[32];
    std::snprintf(idle, sizeof(idle), "%.0f", cfg.idle_exit_seconds > 0 ? cfg.idle_exit_seconds : 0.0);
    const bool multi_effort =
        (cfg.model_family == "qwen4_moe" || cfg.model_family == "qwen4_moe_text" ||
         cfg.model_family == "qwen4_exp" || cfg.model_family == "qwen4_exp_text" ||
         cfg.model_family == "qwen4" ||
         cfg.model_family == "deepseek_v41" || cfg.model_family == "deepseek_v41_text" ||
         cfg.model_family == "inkling2" || cfg.model_family == "inkling2_loop");
    // O11y-1 Flash: the template knows low, medium (its default) and xhigh; "high" renders as xhigh.
    const bool is_o11y = tok.is_o11y_flash_template() &&
                         (cfg.model_family == "qwen3_5" || cfg.model_family == "qwen3_5_text" || cfg.model_family == "qwen3_next");
    // Qwen3.8-Flash-Next: xhigh (template default), medium, and low; "high" renders as xhigh.
    const bool is_qwen38 = tok.is_qwen38_flash_template() &&
                           (cfg.model_family == "qwen4_exp" || cfg.model_family == "qwen4_exp_text");
    const bool is_glm5 = cfg.model_family == "glm5_next" || cfg.model_family == "glm5_next_text";
    const std::string efforts_json = !reasoning ? "[]"
        : (is_glm5 || is_nemochonk) ? "[\"off\",\"low\",\"high\",\"max\"]"
        : (is_o11y || is_qwen38 || is_muse) ? "[\"off\",\"low\",\"medium\",\"high\",\"xhigh\"]"
        : multi_effort ? "[\"off\",\"low\",\"high\",\"xhigh\"]"
                       : "[\"off\",\"high\"]";
    const ThinkEffort eff_def = (!reasoning || !cfg.default_thinking) ? ThinkEffort::Off : cfg.default_reasoning_effort;
    // Without an explicit --reasoning-effort: O11y renders medium, Qwen3.8/Muse render xhigh, GLM renders Max, NemoChonk renders High.
    const std::string eff_def_name = (is_o11y && eff_def != ThinkEffort::Off &&
                                      (!cfg.default_effort_explicit || cfg.default_effort_medium))
                                         ? std::string("medium")
                                     : (is_qwen38 && eff_def != ThinkEffort::Off && !cfg.default_effort_explicit)
                                         ? std::string("xhigh")
                                     : (is_qwen38 && eff_def != ThinkEffort::Off && cfg.default_effort_medium)
                                         ? std::string("medium")
                                     : (is_muse && eff_def != ThinkEffort::Off && !cfg.default_effort_explicit)
                                         ? std::string("xhigh")
                                     : (is_muse && eff_def != ThinkEffort::Off && cfg.default_effort_medium)
                                         ? std::string("medium")
                                     : (is_glm5 && eff_def == ThinkEffort::XHigh) ||
                                       (is_glm5 && eff_def != ThinkEffort::Off && !cfg.default_effort_explicit)
                                         ? std::string("max")
                                     : (is_nemochonk && eff_def == ThinkEffort::XHigh)
                                         ? std::string("max") : think_effort_name(eff_def);
    const ContextBudget cb = compute_context_budget(cfg);
    char ctbuf[24];
    std::snprintf(ctbuf, sizeof(ctbuf), "%.2f", cb.compact_threshold);
    return std::string("{\"object\":\"capabilities\"") +
           ",\"schema_version\":" + std::to_string(XE_SERVE_CAPABILITIES_SCHEMA) +
           ",\"protocols\":[\"chat\",\"completions\",\"messages\",\"responses\"]" +
           ",\"endpoints\":[\"/v1/chat/completions\",\"/v1/completions\",\"/v1/messages\",\"/v1/messages/count_tokens\","
           "\"/v1/responses\",\"/v1/models\",\"/v1/capabilities\",\"/health\",\"/metrics\",\"/tokenize\",\"/detokenize\"" +
           (cfg.realtime ? ",\"/v1/realtime\",\"/v1/realtime/status\"" : "") +
           (residency ? ",\"/v1/residency\",\"/v1/load\",\"/v1/unload\"]" : "]") +
           ",\"model\":" + json_escape(cfg.model_id) +
           ",\"family\":" + json_escape(cfg.model_family) +
           ",\"max_seq\":" + std::to_string(cfg.max_seq) +
           ",\"effective_max_seq\":" + std::to_string(cb.effective_max_seq) +
           ",\"kv_pool_capacity_tokens\":" + (cb.kv_pool_capacity > 0 ? std::to_string(cb.kv_pool_capacity) : std::string("null")) +
           ",\"compact_threshold\":" + std::string(ctbuf) +
           ",\"compact_at_tokens\":" + (cb.compact_at_tokens > 0 ? std::to_string(cb.compact_at_tokens) : std::string("null")) +
           ",\"default_max_tokens\":" + (cfg.default_max_tokens > 0 ? std::to_string(cfg.default_max_tokens) : std::string("null")) +
           ",\"max_concurrent\":" + std::to_string(cfg.max_concurrent) +
           ",\"tools\":" + (tools ? "true" : "false") +
           ",\"reasoning\":" + (reasoning ? "true" : "false") +
           ",\"reasoning_efforts\":" + efforts_json +
           ",\"default_reasoning_effort\":" + json_escape(eff_def_name) +
           ",\"prefix_cache\":" + (cfg.prefix_cache ? "true" : "false") +
           ",\"prompt_progress\":true" +
           (cfg.realtime ? ",\"realtime\":" + cfg.realtime_capabilities : std::string{}) +
           ",\"vision\":" + (cfg.vision ? "true" : "false") +
           ",\"vision_vram_mib\":" + std::to_string(cfg.vision ? cfg.vision_vram_mib : 0) +
           ",\"loop_depth\":" + std::to_string(cfg.loop_depth > 1 ? cfg.loop_depth : 1) +
           ",\"loop\":" + (cfg.loop_depth > 1
               ? (std::string("{\"sha256\":") + json_escape(cfg.loop_sha256) +
                  ",\"zero_gates\":" + (cfg.loop_zero_gates ? "true" : "false") + "}")
               : std::string("null")) +
           ",\"drafter\":" + json_escape(cfg.drafter.empty() ? "none" : cfg.drafter) +
           ",\"auth\":" + (cfg.api_key.empty() ? "false" : "true") +
           ",\"idle_exit_seconds\":" + idle +
           ",\"version\":" + json_escape(cfg.version) +
           ",\"api_version\":\"" XE_SERVE_API_VERSION "\"" +
           ",\"responses_stability\":\"beta\"" +
           ",\"exact\":true" +      // non-streaming generations carry X-Xe-Exact
           ",\"sessions\":false" +  // POST /v1/sessions/{id}/branches answers 501 until COW branching ships
           ",\"kernel_pack\":{\"version\":\"" XE_SERVE_KERNEL_PACK_VERSION "\",\"schema\":" +
           std::to_string(XE_SERVE_KERNEL_PACK_SCHEMA) + ",\"sha256\":\"" XE_SERVE_KERNEL_PACK_SHA256 "\"}" +
           ",\"build\":{\"version\":\"" XE_SERVE_VERSION "\",\"commit\":" + json_escape(xe_serve_build_commit()) + "}}";
}

} // namespace

int run_openai_http_server(
    const HttpServerConfig& cfg,
    const Tokenizer& tok,
    GenerateFn initial_generate, ModelResidency* residency) {
    check_default_thinking_budget(cfg, tok);
    check_default_hesitation(cfg, tok);
    struct StopReset { ~StopReset() { xe2::serve_stop.store(0, std::memory_order_relaxed); } } reset_stop;
    ::signal(SIGPIPE, SIG_IGN);
    xe2::install_serve_signals();
    if (xe2::serve_stop.load(std::memory_order_relaxed)) return 0;

    int srv_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv_fd < 0) {
        std::cerr << "[http] socket() failed\n";
        return 1;
    }
    int opt = 1;
    ::setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)cfg.port);
    std::string bind_host = (cfg.host == "localhost") ? "127.0.0.1" : cfg.host;
    if (::inet_pton(AF_INET, bind_host.c_str(), &addr.sin_addr) != 1) {
        addrinfo hints{}, *res = nullptr;
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        if (::getaddrinfo(bind_host.c_str(), nullptr, &hints, &res) == 0 && res) {
            addr.sin_addr = reinterpret_cast<sockaddr_in*>(res->ai_addr)->sin_addr;
            ::freeaddrinfo(res);
        } else {
            if (res) ::freeaddrinfo(res);
            std::cerr << "[http] Invalid bind host IPv4 address: " << cfg.host << "\n";
            xe_close_socket(srv_fd);
            return 1;
        }
    }
    if (::bind(srv_fd, (sockaddr*)&addr, sizeof(addr)) < 0) {
        std::cerr << "[http] bind(" << cfg.host << ":" << cfg.port << ") failed: " << std::strerror(errno) << "\n";
        xe_close_socket(srv_fd);
        return 1;
    }
    if (::listen(srv_fd, 64) < 0) {
        std::cerr << "[http] listen() failed\n";
        xe_close_socket(srv_fd);
        return 1;
    }

    std::cout << "[http] Listening on http://" << cfg.host << ":" << cfg.port
              << " | model=" << cfg.model_id
              << " | family=" << cfg.model_family
              << " | max_seq=" << cfg.max_seq
              << (cfg.default_max_tokens > 0 ? (" | default_max_tokens=" + std::to_string(cfg.default_max_tokens)) : std::string())
              << " | max_concurrent=" << cfg.max_concurrent
              << " | auth=" << (cfg.api_key.empty() ? "none" : "api-key") << "\n"
              << "[http] Web UI: http://" << cfg.host << ":" << cfg.port << "/ui\n"
              << "[http] Endpoints: GET /ui, GET /health, GET /metrics, GET /v1/models, GET /v1/capabilities, "
                 "POST /tokenize, POST /detokenize, POST /v1/chat/completions, POST /v1/completions, "
                 "POST /v1/messages, POST /v1/messages/count_tokens, POST /v1/responses"
              << (cfg.realtime ? ", GET /v1/realtime/status, WS /v1/realtime" : "") << "\n"
              << std::flush;
    if (!cfg.api_key.empty()) {
        std::cout << "[http] API key required on all API routes except /health and /ui (Authorization: Bearer <key> or x-api-key)\n" << std::flush;
    } else if (!is_loopback_host(cfg.host)) {
        std::cerr << "[WARNING] --host " << cfg.host << " without --api-key: anyone who can reach port "
                  << cfg.port << " can use this server. Set --api-key <key>, XE_API_KEY, or XE_SERVE_API_KEY.\n";
    }
    if (cfg.idle_exit_seconds > 0) {
        std::cout << "[http] Idle exit after " << (long long)cfg.idle_exit_seconds << " s without requests\n" << std::flush;
    }

    const int n_ctx = compute_context_budget(cfg).effective_max_seq;
    std::string meta;
    if (n_ctx > 0) meta = "\"n_ctx\":" + std::to_string(n_ctx);
    if (cfg.n_ctx_train > 0) {
        if (!meta.empty()) meta += ',';
        meta += "\"n_ctx_train\":" + std::to_string(cfg.n_ctx_train);
    }
    const std::string model_info = "{\"id\":" + json_escape(cfg.model_id) +
        ",\"object\":\"model\",\"created\":" + std::to_string(std::time(nullptr)) +
        ",\"owned_by\":\"xe-serve\",\"type\":\"model\",\"display_name\":" + json_escape(cfg.model_id) +
        (n_ctx > 0 ? ",\"max_model_len\":" + std::to_string(n_ctx) : "") +
        ",\"meta\":{" + meta +
        "},\"architecture\":{\"input_modalities\":[\"text\"" +
        (cfg.vision && cfg.vision_probe ? ",\"image\"" : "") +
        "],\"output_modalities\":[\"text\"]}}";
    const std::string models_list =
        "{\"object\":\"list\",\"data\":[" + model_info + "],\"has_more\":false}";

    StructuredVocabCache structured_vocab_cache;
    auto metrics = std::make_shared<xe2::HttpMetricsRegistry>(cfg.prefix_cache_bytes, cfg.prefix_cache_refusals,
                                                              cfg.kv_pool_exhausted, cfg.queue_wait, cfg.moe_metrics,
                                                              cfg.prefix_cache_idle_persist);
    const auto& listener = cfg;
    xe2::GpuRequestGate gpu_gate;
    xe2::realtime::Admission realtime_admission;
    const auto& history_limits = cfg.response_history;
    xe2::responses::ResponseHistory response_history(history_limits);
    xe2::responses::HistoryAdmission response_admission(history_limits.in_flight_bytes);
    const size_t workers = (size_t)std::max(8, cfg.max_concurrent * 4);
    std::cout << "[responses] history=" << (history_limits.enabled() ? "on" : "off")
              << " bytes=" << history_limits.bytes << " count=" << history_limits.responses
              << " expanded_bytes=" << history_limits.expanded_bytes
              << " in_flight_bytes=" << history_limits.in_flight_bytes
              << " token_cache_bytes=" << history_limits.token_cache_bytes
              << " ttl=" << (history_limits.ttl.count() ? std::to_string(history_limits.ttl.count()) + "s" : "off")
              << " store_default=false http_workers=" << workers
              << " vision_cache_bytes=" << (cfg.vision_image_cache_stats ? cfg.vision_image_cache_bytes : 0)
              << '\n' << std::flush;
    std::mutex conn_mu;
    int active_conns = 0;
    // Last time a non-health request finished (guarded by conn_mu); drives --idle-exit.
    auto last_activity = std::chrono::steady_clock::now();

    auto handle_request = [&](int cfd, HttpRequest& req, bool keep_alive, bool& reused) {
        struct ActivityGuard {
            std::mutex& mu;
            int& count;
            std::chrono::steady_clock::time_point& last_activity;
            bool touch = true; // false for health probes: they must not keep an idle server alive
            ActivityGuard(std::mutex& m, int& c, std::chrono::steady_clock::time_point& t)
                : mu(m), count(c), last_activity(t) {
                std::lock_guard<std::mutex> lk(mu);
                ++count;
            }
            ~ActivityGuard() {
                std::lock_guard<std::mutex> lk(mu);
                if (touch) last_activity = std::chrono::steady_clock::now();
                --count;
            }
        } guard{conn_mu, active_conns, last_activity};

        bool sse_started = false;
        // Every backend failure goes through here first: the client may only see it as an event inside
        // a 200 stream, so the server has to log and count it itself.
        const auto note_failure = [&](const std::string& message) {
            metrics->record_failure();
            std::fprintf(stderr, "[http] %s %s failed: %s\n", req.method.c_str(), req.path.c_str(), message.c_str());
        };
        const auto send_server_error = [&](const std::string& message, const std::string& code = "") {
            note_failure(message);
            if (sse_started) {
                // No "[DONE]": it is the success terminator, and a client that sees it after an error
                // chunk can treat a failed request as complete.
                send_str(cfd, "data: " + xe2::responses::error_body(message, "server_error", code) + "\n\n");
            } else {
                send_openai_error(cfd, 500, message, "server_error", code, cfg.cors_origin);
            }
        };
        try {
            const bool control = residency && residency_route(req.path);
            if (req.method == "OPTIONS" && !control) {
                const auto requested = req.headers.find("access-control-request-headers");
                std::string resp =
                    "HTTP/1.1 204 No Content\r\n" +
                    build_cors_headers(cfg.cors_origin,
                                       requested == req.headers.end() ? std::string(kCorsDefaultHeaders)
                                                                      : cors_preflight_allow_headers(requested->second),
                                       /*preflight=*/true) +
                    "Connection: close\r\n\r\n";
                send_str(cfd, resp);
                return;
            }

            const bool is_health = is_health_path(req.path);
            if (is_health) guard.touch = false;
            if (!is_public_route(req) && !cfg.api_key.empty() && !request_authorized(req, cfg.api_key)) {
                if (req.path.rfind("/v1/messages", 0) == 0) {
                    send_anthropic_error(cfd, 401, "invalid x-api-key", cfg.cors_origin);
                } else {
                    send_http_unauthorized(cfd, control ? "" : cfg.cors_origin);
                }
                return;
            }

            if (control) {
                if (req.path == "/v1/residency") guard.touch = false;
                handle_residency(cfd, req, *residency, cfg.model_id);
                return;
            }

            if (req.method == "GET" && req.path == "/metrics") {
                const auto images = cfg.vision_image_cache_stats
                    ? cfg.vision_image_cache_stats() : xe2::Qwen4ImageCache::Stats{};
                reused = send_http_body(cfd, 200, "OK",
                    metrics->prometheus(response_history.stats(), images,
                                        response_admission.used_bytes(), response_admission.rejected()), cfg.cors_origin,
                                        "text/plain; version=0.0.4; charset=utf-8", keep_alive) && keep_alive;
                return;
            }

            if (req.method == "GET" && is_ui_path(req.path)) {
                reused = send_http_body(cfd, 200, "OK", xe2::kServeChatHtml, cfg.cors_origin,
                                        "text/html; charset=utf-8", keep_alive) && keep_alive;
                return;
            }

            ModelResidency::Lease model(residency);
            // Tokenizer-only requests can use the listener without any device callbacks.
            const bool tokenize = req.path == "/tokenize" || req.path == "/v1/tokenize";
            const bool detokenize = req.path == "/detokenize" || req.path == "/v1/detokenize";
            if (residency && !model && !(req.method == "POST" && (tokenize || detokenize))) {
                send_http_error(cfd, 503, "Service Unavailable", "Model unavailable", cfg.cors_origin);
                return;
            }
            const auto& cfg = model ? model.config() : listener;
            const auto& generate_fn = model ? model.generate() : initial_generate;
            // Arm against the live session, after the residency lease pins the owner stack.
            // The long-lived listener must not keep idle-persist hooks into an unloaded model.
            struct IdleRequestGuard {
                const HttpServerConfig& cfg;
                bool armed = false;
                void arm() {
                    if (armed || !cfg.prefix_idle_request_begin) return;
                    cfg.prefix_idle_request_begin();
                    armed = true;
                }
                ~IdleRequestGuard() {
                    if (armed && cfg.prefix_idle_request_end) cfg.prefix_idle_request_end();
                }
            } idle_guard{cfg};
            if (!is_probe_path(req.path) && !(cfg.realtime && req.path == "/v1/realtime/status")) idle_guard.arm();
            std::optional<xe2::realtime::Admission::Lease> http_access;
            if (cfg.realtime && req.method == "POST" && !tokenize && !detokenize &&
                req.path != "/v1/messages/count_tokens") {
                http_access.emplace(realtime_admission, false);
                if (!*http_access) {
                    if (req.path == "/v1/messages")
                        send_anthropic_error(cfd, 503, "Realtime session active", cfg.cors_origin);
                    else
                        send_http_error(cfd, 503, "Service Unavailable", "Realtime session active", cfg.cors_origin, "server_error");
                    return;
                }
            }
            if (req.method == "GET" && is_health) {
                const double live_vram_gib = cfg.vram_bytes ? (double)cfg.vram_bytes() / 1073741824.0 : cfg.vram_gib;
                const double kv_pool_gib = cfg.kv_pool_vram_bytes ? (double)cfg.kv_pool_vram_bytes() / 1073741824.0 : 0.0;
                const ContextBudget cb = compute_context_budget(cfg);
                char vbuf[32], kvbuf[32];
                std::snprintf(vbuf, sizeof(vbuf), "%.2f", live_vram_gib);
                std::snprintf(kvbuf, sizeof(kvbuf), "%.2f", kv_pool_gib);
                std::string body = "{\"status\":\"ok\",\"model\":" + json_escape(cfg.model_id) +
                                   ",\"architecture\":" + json_escape(cfg.model_family) +
                                   ",\"device\":" + json_escape(cfg.device_name) +
                                   ",\"vram_gib\":" + std::string(vbuf) +
                                   ",\"vram_kv_pool_gib\":" + std::string(kvbuf) +
                                   ",\"max_seq\":" + std::to_string(cfg.max_seq) +
                                   ",\"effective_max_seq\":" + std::to_string(cb.effective_max_seq) +
                                   ",\"kv_pool_capacity_tokens\":" + (cb.kv_pool_capacity > 0 ? std::to_string(cb.kv_pool_capacity) : std::string("null")) +
                                   ",\"kv_pool_used_tokens\":" + (cb.kv_pool_used >= 0 ? std::to_string(cb.kv_pool_used) : std::string("null")) +
                                   ",\"kv_pool_free_tokens\":" + (cb.kv_pool_free >= 0 ? std::to_string(cb.kv_pool_free) : std::string("null")) +
                                   ",\"compact_at_tokens\":" + (cb.compact_at_tokens > 0 ? std::to_string(cb.compact_at_tokens) : std::string("null")) +
                                   ",\"loop_depth\":" + std::to_string(cfg.loop_depth > 1 ? cfg.loop_depth : 1) +
                                   ",\"version\":" + json_escape(cfg.version) + "}";
                reused = send_http_json(cfd, 200, "OK", body, cfg.cors_origin, keep_alive) && keep_alive;
                return;
            }

            if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/v1/models/" + cfg.model_id)) {
                const std::string& body = req.path == "/v1/models" ? models_list : model_info;
                reused = send_http_json(cfd, 200, "OK", body, cfg.cors_origin, keep_alive) && keep_alive;
                return;
            }

            if (req.method == "GET" && cfg.realtime && req.path == "/v1/realtime/status") {
                guard.touch = false;
                const std::string body = "{\"state\":\"ready\",\"busy\":" +
                    std::string(realtime_admission.busy() ? "true" : "false") +
                    ",\"model\":" + json_escape(cfg.model_id) +
                    ",\"context\":" + std::to_string(cfg.max_seq) +
                    ",\"realtime\":" + cfg.realtime_capabilities + "}";
                reused = send_http_json(cfd, 200, "OK", body, cfg.cors_origin, keep_alive) && keep_alive;
                return;
            }
            if (req.method == "GET" && cfg.realtime && req.path == "/v1/realtime") {
                if (!xe2::realtime::allow_origin(req.headers, cfg.port, cfg.cors_origin)) {
                    send_http_error(cfd, 403, "Forbidden", "Realtime origin not permitted", "");
                    return;
                }
                xe2::realtime::Query query;
                if (!xe2::realtime::valid_upgrade(req.headers) ||
                    !xe2::realtime::parse_query(req.realtime_query, query) ||
                    (query.contains("model") && query.at("model") != cfg.model_id)) {
                    send_http_error(cfd, 400, "Bad Request", "Invalid realtime upgrade or model", cfg.cors_origin);
                    return;
                }
                xe2::realtime::Admission::Lease lease(realtime_admission, true);
                if (!stop_requested()) cfg.realtime(cfd, req, bool(lease));
                return; // The connection can no longer be reused for HTTP.
            }

            if (req.method == "GET" && req.path == "/v1/capabilities") {
                reused = send_http_json(cfd, 200, "OK", build_capabilities_json(cfg, tok, residency != nullptr), cfg.cors_origin, keep_alive) && keep_alive;
                return;
            }

            if (req.method == "POST" && req.path == "/v1/frame_ingest") {
                if (!cfg.vision || !cfg.frame_ingest_http) {
                    send_http_error(cfd, 400, "Bad Request",
                                    "Frame pre-ingestion requires a loaded vision encoder", cfg.cors_origin);
                    return;
                }
                auto hdr_str = [&](const char* k) -> std::string {
                    auto it = req.headers.find(k);
                    return it != req.headers.end() ? it->second : std::string{};
                };
                auto hdr_int = [&](const char* k, int def) -> int {
                    auto it = req.headers.find(k);
                    if (it == req.headers.end() || it->second.empty()) return def;
                    try { return std::stoi(it->second); } catch (...) { return def; }
                };
                auto hdr_bool = [&](const char* k, bool def) -> bool {
                    auto it = req.headers.find(k);
                    if (it == req.headers.end() || it->second.empty()) return def;
                    const std::string v = to_lower_ascii(it->second);
                    return v == "1" || v == "true" || v == "yes";
                };
                const std::string ct = to_lower_ascii(hdr_str("content-type"));
                const int width = hdr_int("x-xe-width", 0);
                const int height = hdr_int("x-xe-height", 0);
                const int stride = hdr_int("x-xe-stride", 0);
                const std::string fmt_s = to_lower_ascii(hdr_str("x-xe-format"));
                const bool is_raw = (width > 0 && height > 0) || ct.find("application/octet-stream") != std::string::npos;
                int pixel_fmt = 0;
                if (is_raw) {
                    if (fmt_s.empty() || fmt_s == "rgb24" || fmt_s == "rgb") pixel_fmt = 0;
                    else if (fmt_s == "rgbx32" || fmt_s == "rgba") pixel_fmt = 1;
                    else if (fmt_s == "bgrx32" || fmt_s == "bgra") pixel_fmt = 2;
                    else {
                        send_http_error(cfd, 400, "Bad Request",
                                        "X-Xe-Format must be rgb24, rgbx32, or bgrx32", cfg.cors_origin);
                        return;
                    }
                    if (width <= 0 || height <= 0 || width > 16384 || height > 16384) {
                        send_http_error(cfd, 400, "Bad Request",
                                        "Raw frame ingest requires valid X-Xe-Width and X-Xe-Height headers",
                                        cfg.cors_origin);
                        return;
                    }
                }
                const std::string session_id = hdr_str("x-xe-session");
                const bool sparse_delta = hdr_bool("x-xe-sparse", true);
                const bool force_full = hdr_bool("x-xe-force-full", false);
                const bool is_async = hdr_bool("x-xe-async", false);
                std::vector<uint8_t> payload(req.body.begin(), req.body.end());
                std::string out_json, ferr;
                if (!cfg.frame_ingest_http(is_raw, session_id, width, height, stride, pixel_fmt,
                                           sparse_delta, force_full, is_async, std::move(payload), out_json, ferr)) {
                    send_http_error(cfd, 400, "Bad Request", ferr, cfg.cors_origin);
                    return;
                }
                reused = send_http_json(cfd, 200, "OK", out_json, cfg.cors_origin, keep_alive) && keep_alive;
                return;
            }

            if (req.method == "POST" && (tokenize || detokenize || req.path == "/v1/chat/completions" ||
                                         req.path == "/v1/completions")) {
                JsonVal jbody;
                try {
                    jbody = JsonParser::parse_document(req.body, false, JsonParser::Order::Arguments);
                    if (jbody.type != JsonVal::Object) throw std::runtime_error("Body must be a JSON object");
                } catch (const std::exception& e) {
                    send_http_error(cfd, 400, "Bad Request", std::string("Invalid JSON: ") + e.what(), cfg.cors_origin);
                    return;
                }

                if (detokenize) {
                    std::string response, error;
                    if (xe2::make_detokenize_response(tok, jbody, response, error))
                        reused = send_http_json(cfd, 200, "OK", response, cfg.cors_origin, keep_alive) && keep_alive;
                    else send_http_error(cfd, 400, "Bad Request", error, cfg.cors_origin);
                    return;
                }
                const bool is_chat = (req.path == "/v1/chat/completions") || (tokenize && jbody.has("messages"));

                PreparedChat prep;
                PrepError perr;
                if (!prepare_openai_request(cfg, tok, jbody, is_chat, /*count_only=*/tokenize, prep, perr,
                                            tokenize ? nullptr : &structured_vocab_cache,
                                            /*allow_prompt_ids=*/!tokenize, /*allow_empty_prompt=*/tokenize)) {
                    if (perr.context_overflow) {
                        send_openai_error(cfd, 400, perr.message, "invalid_request_error", "context_length_exceeded",
                                          cfg.cors_origin,
                                          build_context_headers(compute_context_budget(cfg), perr.prompt_tokens));
                    } else {
                        send_http_error(cfd, perr.vision_busy ? 503 : 400,
                                        perr.vision_busy ? "Service Unavailable" : "Bad Request", perr.message, cfg.cors_origin);
                    }
                    return;
                }
                if (tokenize) {
                    const ContextBudget cb = compute_context_budget(cfg);
                    reused = send_http_json(cfd, 200, "OK",
                                            xe2::tokenize_result(prep.greq.prompt_ids, cb.effective_max_seq, cb.compact_at_tokens),
                                            cfg.cors_origin, keep_alive) && keep_alive;
                    return;
                }
                const bool stream = prep.stream;

                std::string req_id = make_request_id(is_chat ? "chatcmpl" : "cmpl");
                long long created = (long long)std::time(nullptr);

                auto metric_request = std::make_shared<xe2::HttpMetricsRegistry::Request>(metrics);
                prep.greq.on_start = [metric_request] { metric_request->start(); };
                const auto heartbeat_interval = stream ? cfg.sse_keep_alive_interval : std::chrono::milliseconds(0);
                std::optional<xe2::GpuRequestGate::Lease> lease;
                if (heartbeat_interval.count() == 0) {
                    lease.emplace(gpu_gate, cfg.max_concurrent <= 1, cfd, stop_requested);
                    if (!lease->allowed) return;
                    if (cfg.max_concurrent <= 1) prep.greq.on_start();
                }

                if (stream) {
                    if (!send_sse_headers(cfd, cfg.cors_origin,
                                          build_context_headers(compute_context_budget(cfg), (int)prep.greq.prompt_ids.size())))
                        return;
                    sse_started = true;
                }

                // Pre-format invariant SSE JSON prefix (req_id, created, model_id) once per streaming
                // request and reuse a single frame buffer across tokens to avoid per-token re-escaping.
                xe2::HttpSsePrefix sse_prefix;
                std::string sse_buf;
                if (stream) {
                    sse_prefix = xe2::HttpSsePrefix::make(json_escape(req_id), created, json_escape(cfg.model_id));
                    sse_buf.reserve(512);
                }

                // Defer the initial role chunk until the first generated token arrives (or finish
                // on empty output) so streaming clients and benchmarks (e.g. llama-benchy ttfr)
                // measure real post-prefill TTFT while SSE keepalive comments still cover prefill.
                bool chat_init_sent = !(stream && is_chat);
                auto emit_chat_init = [&](auto&& writer) -> bool {
                    if (chat_init_sent) return true;
                    chat_init_sent = true;
                    sse_prefix.format_chat_init(sse_buf);
                    return writer(sse_buf);
                };

                xe2::HttpSseHeartbeat heartbeat(cfd, heartbeat_interval);
                if (!lease) {
                    // Send the streaming headers before waiting for a model slot so
                    // the idle timer can cover both that wait and model prefill.
                    lease.emplace(gpu_gate, cfg.max_concurrent <= 1, cfd, stop_requested);
                    if (!lease->allowed) return;
                    if (cfg.max_concurrent <= 1) prep.greq.on_start();
                }
                const auto send_sse_frame = [&](const std::string& frame) {
                    return heartbeat.write([&] { return send_str(cfd, frame); });
                };

                xe2::HttpLogprobReports token_reports;
                auto chat_field_chunk = [&](std::string_view field_prefix, const std::string& raw_val) -> bool {
                    if (!emit_chat_init(send_sse_frame)) return false;
                    const auto logprobs_field = token_reports.deliver(tok, true, true);
                    sse_prefix.format_chat_field_delta_raw(sse_buf, field_prefix, raw_val, logprobs_field);
                    return send_sse_frame(sse_buf);
                };
                auto chat_chunk = [&](std::string_view delta_obj) -> bool {
                    if (!emit_chat_init(send_sse_frame)) return false;
                    const auto logprobs_field = token_reports.deliver(tok, true, true);
                    sse_prefix.format_chat_delta(sse_buf, delta_obj, logprobs_field);
                    return send_sse_frame(sse_buf);
                };
                auto text_chunk = [&](const std::string& txt) -> bool {
                    const auto logprobs_field = token_reports.deliver(tok, false, true);
                    sse_prefix.format_text_delta_raw(sse_buf, txt, logprobs_field);
                    return send_sse_frame(sse_buf);
                };
                GenSink sink;
                if (prep.greq.sampling.reports_logprobs()) sink.logprobs = &token_reports;
                if (stream) {
                    if (prep.return_progress) {
                        sink.on_prompt_progress = [&, is_chat, created](const xe2::PromptProgress& prog) -> bool {
                            return send_sse_frame(xe2::build_prompt_progress_sse(
                                is_chat, sse_prefix.req_id_json, created, sse_prefix.model_id_json, prog));
                        };
                    }
                    sink.on_reasoning = [&](const std::string& st) -> bool {
                        return is_chat ? chat_field_chunk("\"reasoning_content\":", st) : text_chunk(st);
                    };
                    sink.on_content = [&](const std::string& st) -> bool {
                        return is_chat ? chat_field_chunk("\"content\":", st) : text_chunk(st);
                    };
                    sink.on_tool_call = [&](const ParsedToolCall& tc) -> bool {
                        return chat_chunk("{\"tool_calls\":[" + format_tool_call_json(tc, /*include_index=*/true) + "]}");
                    };
                } else {
                    sink.on_reasoning = [&](const std::string&) -> bool {
                        token_reports.deliver(tok, is_chat, false);
                        return true;
                    };
                    sink.on_content = [&](const std::string&) -> bool {
                        token_reports.deliver(tok, is_chat, false);
                        return true;
                    };
                    sink.on_tool_call = [&](const ParsedToolCall&) -> bool {
                        token_reports.deliver(tok, is_chat, false);
                        return true;
                    };
                }

                GenResult gen = run_generation(cfg, tok, generate_fn, prep, cfd, sink, *metrics);
                heartbeat.stop();
                if (gen.failed) {
                    send_server_error(gen.error, gen.error_code);
                    return;
                }
                metrics->record(gen.stats);
                metrics->record_success();
                prep.greq.on_start = {};
                metric_request.reset();
                GenerateStats& stats = gen.stats;
                const bool client_disconnected = gen.client_disconnected;
                const std::string& full_reasoning = gen.full_reasoning;
                const std::string& full_content = gen.full_content;
                const std::vector<ParsedToolCall>& all_tool_calls = gen.tool_calls;

                // O(1) incrementally tracked reasoning-token count from ReasoningSplitter
                // (avoids full BPE re-tokenization of full_reasoning on the request thread).
                const int reasoning_tokens = gen.reasoning_tokens;

                if (is_chat && !all_tool_calls.empty() && stats.finish_reason == "stop") {
                    stats.finish_reason = "tool_calls";
                }

                if (stream) {
                    if (!client_disconnected && !xe2::peer_disconnected(cfd)) {
                        if (is_chat) {
                            emit_chat_init([&](const std::string& s) { return send_str(cfd, s); });
                        }
                        sse_prefix.format_finish(sse_buf, is_chat, json_escape(stats.finish_reason));
                        send_str(cfd, sse_buf);
                        sse_prefix.format_usage_prefix(sse_buf, is_chat);
                        if (prep.include_usage) {
                            sse_buf += ",\"usage\":{\"prompt_tokens\":" + std::to_string(stats.prompt_tokens) +
                                       ",\"completion_tokens\":" + std::to_string(stats.completion_tokens) +
                                       ",\"total_tokens\":" + std::to_string(stats.prompt_tokens + stats.completion_tokens) +
                                       ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(stats.cached_tokens) +
                                       "},\"completion_tokens_details\":{\"reasoning_tokens\":" + std::to_string(reasoning_tokens) +
                                       "}}";
                        }
                        sse_buf += ",\"timings\":" + build_timings_json(stats) + "}\n\n";
                        send_str(cfd, sse_buf);
                        send_str(cfd, "data: [DONE]\n\n");
                    }
                } else {
                    const std::string logprobs_field = prep.greq.sampling.reports_logprobs()
                        ? token_reports.response_field(tok, is_chat) : "";
                    std::string body;
                    if (is_chat) {
                        std::string content_json = (!all_tool_calls.empty() && full_content.empty())
                                                       ? "null"
                                                       : json_escape(full_content);
                        std::string msg = "{\"role\":\"assistant\",\"content\":" + content_json;
                        if (!all_tool_calls.empty()) {
                            msg += ",\"tool_calls\":[";
                            for (size_t i = 0; i < all_tool_calls.size(); ++i) {
                                if (i) msg += ",";
                                msg += format_tool_call_json(all_tool_calls[i], /*include_index=*/false);
                            }
                            msg += "]";
                        }
                        if (!full_reasoning.empty()) {
                            msg += ",\"reasoning_content\":" + json_escape(full_reasoning);
                        }
                        msg += "}";
                        body = "{\"id\":" + json_escape(req_id) +
                               ",\"object\":\"chat.completion\",\"created\":" + std::to_string(created) +
                               ",\"model\":" + json_escape(cfg.model_id) +
                               ",\"choices\":[{\"index\":0,\"message\":" + msg +
                               ",\"finish_reason\":" + json_escape(stats.finish_reason) + logprobs_field + "}]," +
                               "\"usage\":{\"prompt_tokens\":" + std::to_string(stats.prompt_tokens) +
                               ",\"completion_tokens\":" + std::to_string(stats.completion_tokens) +
                               ",\"total_tokens\":" + std::to_string(stats.prompt_tokens + stats.completion_tokens) +
                               ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(stats.cached_tokens) +
                               "},\"completion_tokens_details\":{\"reasoning_tokens\":" + std::to_string(reasoning_tokens) +
                               "}}," +
                               "\"timings\":" + build_timings_json(stats) + "}";
                    } else {
                        body = "{\"id\":" + json_escape(req_id) +
                               ",\"object\":\"text_completion\",\"created\":" + std::to_string(created) +
                               ",\"model\":" + json_escape(cfg.model_id) +
                               ",\"choices\":[{\"index\":0,\"text\":" + json_escape(full_content) +
                               ",\"finish_reason\":" + json_escape(stats.finish_reason) + logprobs_field + "}]," +
                               "\"usage\":{\"prompt_tokens\":" + std::to_string(stats.prompt_tokens) +
                               ",\"completion_tokens\":" + std::to_string(stats.completion_tokens) +
                               ",\"total_tokens\":" + std::to_string(stats.prompt_tokens + stats.completion_tokens) +
                               ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(stats.cached_tokens) +
                               "},\"completion_tokens_details\":{\"reasoning_tokens\":" + std::to_string(reasoning_tokens) +
                               "}}," +
                               "\"timings\":" + build_timings_json(stats) + "}";
                    }
                    reused = send_http_json(cfd, 200, "OK", body, cfg.cors_origin, keep_alive,
                                            build_generation_headers(cfg, stats, prep.greq.sampling)) && keep_alive;
                }
                return;
            }

            if (req.method == "POST" && (req.path == "/v1/messages" || req.path == "/v1/messages/count_tokens")) {
                const bool count_only = (req.path == "/v1/messages/count_tokens");
                JsonVal jbody;
                try {
                    jbody = JsonParser::parse_document(req.body, false, JsonParser::Order::Arguments);
                    if (jbody.type != JsonVal::Object) throw std::runtime_error("Body must be a JSON object");
                } catch (const std::exception& e) {
                    send_anthropic_error(cfd, 400, std::string("Invalid JSON: ") + e.what(), cfg.cors_origin);
                    return;
                }
                JsonVal chat_body;
                std::string terr;
                std::vector<std::string> warnings;
                if (!xe2::anthropic::translate_request(jbody, chat_body, terr, warnings, /*require_max_tokens=*/!count_only, cfg.vision)) {
                    send_anthropic_error(cfd, 400, terr, cfg.cors_origin);
                    return;
                }
                if (!count_only) log_warnings("messages", warnings);
                PreparedChat prep;
                PrepError perr;
                if (!prepare_openai_request(cfg, tok, chat_body, /*is_chat=*/true, count_only, prep, perr,
                                            count_only ? nullptr : &structured_vocab_cache)) {
                    const std::string ctx_hdrs = perr.context_overflow
                        ? build_context_headers(compute_context_budget(cfg), perr.prompt_tokens)
                        : std::string();
                    const std::string msg = perr.context_overflow
                        ? (perr.pool_limited
                               ? xe2::anthropic::prompt_too_long_message(perr.prompt_tokens, perr.context_limit) +
                                     " (" + perr.message + ")"
                               : xe2::anthropic::prompt_too_long_message(perr.prompt_tokens, perr.context_limit))
                        : perr.message;
                    send_anthropic_error(cfd, perr.vision_busy ? 503 : 400, msg, cfg.cors_origin, ctx_hdrs);
                    return;
                }
                if (count_only) {
                    const ContextBudget cb = compute_context_budget(cfg);
                    const int n_in = (int)prep.greq.prompt_ids.size();
                    const int rem = (cb.effective_max_seq > n_in) ? (cb.effective_max_seq - n_in) : 0;
                    const bool fits = (cb.effective_max_seq <= 0) || (n_in < cb.effective_max_seq);
                    const bool compact_rec = (cb.compact_at_tokens > 0 && n_in >= cb.compact_at_tokens);
                    std::string body = "{\"input_tokens\":" + std::to_string(n_in) +
                                       ",\"effective_max_seq\":" + std::to_string(cb.effective_max_seq) +
                                       ",\"remaining_tokens\":" + std::to_string(rem) +
                                       ",\"fits\":" + (fits ? "true" : "false") +
                                       ",\"compact_at_tokens\":" +
                                       (cb.compact_at_tokens > 0 ? std::to_string(cb.compact_at_tokens) : std::string("null")) +
                                       ",\"compact_recommended\":" + (compact_rec ? "true" : "false") + "}";
                    reused = send_http_json(cfd, 200, "OK", body, cfg.cors_origin, keep_alive) && keep_alive;
                    return;
                }
                const bool stream = prep.stream;
                xe2::anthropic::MessageAssembler asm_msg(xe2::proto::make_id("msg_"), cfg.model_id);

                auto metric_request = std::make_shared<xe2::HttpMetricsRegistry::Request>(metrics);
                prep.greq.on_start = [metric_request] { metric_request->start(); };
                const auto heartbeat_interval = stream ? cfg.sse_keep_alive_interval : std::chrono::milliseconds(0);
                std::optional<xe2::GpuRequestGate::Lease> lease;
                if (heartbeat_interval.count() == 0) {
                    lease.emplace(gpu_gate, cfg.max_concurrent <= 1, cfd, stop_requested);
                    if (!lease->allowed) return;
                    if (cfg.max_concurrent <= 1) prep.greq.on_start();
                }

                bool message_start_sent = false;
                const int anthropic_prompt_tokens = (int)prep.greq.prompt_ids.size();
                auto resolved_cache_read = [&]() -> int {
                    if (!prep.greq.cache_read_tokens) return 0;
                    return prep.greq.cache_read_tokens->load(std::memory_order_acquire);
                };
                auto send_message_start = [&](int cached_override = -1) -> bool {
                    if (!stream || message_start_sent) return true;
                    const int raw_cached = cached_override >= 0 ? cached_override : resolved_cache_read();
                    const int cached = anthropic_cache_read_tokens(prep, anthropic_prompt_tokens, raw_cached);
                    const int created = anthropic_cache_creation_tokens(cfg, prep, anthropic_prompt_tokens, raw_cached);
                    message_start_sent = true;
                    return send_str(cfd, asm_msg.start(anthropic_prompt_tokens, cached, created));
                };
                if (stream) {
                    if (!send_sse_headers(cfd, cfg.cors_origin,
                                          build_context_headers(compute_context_budget(cfg), anthropic_prompt_tokens)))
                        return;
                    sse_started = true;
                }
                xe2::HttpSseHeartbeat heartbeat(cfd, heartbeat_interval,
                                                xe2::anthropic::MessageAssembler::ping_event());
                if (!lease) {
                    lease.emplace(gpu_gate, cfg.max_concurrent <= 1, cfd, stop_requested);
                    if (!lease->allowed) return;
                    if (cfg.max_concurrent <= 1) prep.greq.on_start();
                }
                auto send_ev = [&](const std::string& ev) -> bool {
                    if (!stream || ev.empty()) return true;
                    return heartbeat.write([&] {
                        if (!send_message_start()) return false;
                        return send_str(cfd, ev);
                    });
                };
                GenSink sink;
                sink.on_reasoning = [&](const std::string& st) { return send_ev(asm_msg.thinking(st)); };
                sink.on_content = [&](const std::string& st) { return send_ev(asm_msg.text(st)); };
                sink.on_tool_call = [&](const ParsedToolCall& tc) {
                    return send_ev(asm_msg.tool_use(xe2::proto::ToolCallOut{tc.id, tc.name, tc.arguments_json}));
                };
                if (stream) {
                    // A tool_use block opens when the call's name is read and its input arrives a parameter at a
                    // time, as on Anthropic's own stream, instead of whole when the call has ended.
                    sink.on_tool_start = [&](const ParsedToolCall& tc) { return send_ev(asm_msg.tool_start(tc.id, tc.name)); };
                    sink.on_tool_args = [&](const std::string& piece) { return send_ev(asm_msg.tool_args(piece)); };
                    sink.on_tool_end = [&](const ParsedToolCall& tc) { return send_ev(asm_msg.tool_end(tc.arguments_json)); };
                }

                GenResult gen = run_generation(cfg, tok, generate_fn, prep, cfd, sink, *metrics);
                heartbeat.stop();
                if (gen.failed) {
                    note_failure(gen.error);
                    if (stream) {
                        if (!send_message_start(gen.stats.cached_tokens)) return;
                        send_str(cfd, xe2::anthropic::MessageAssembler::error_event("api_error", gen.error));
                    } else {
                        send_anthropic_error(cfd, 500, gen.error, cfg.cors_origin);
                    }
                    return;
                }
                metrics->record(gen.stats);
                metrics->record_success();
                prep.greq.on_start = {};
                metric_request.reset();
                if (gen.client_disconnected) return;
                xe2::proto::UsageCounts usage = usage_from(gen.stats);
                usage.cache_creation_tokens = anthropic_cache_creation_tokens(
                    cfg, prep, usage.prompt_tokens, usage.cached_tokens);
                usage.cached_tokens = anthropic_cache_read_tokens(prep, usage.prompt_tokens, usage.cached_tokens);
                // A streamed call the output ended inside is not a call to run: the reply stops for its length (or its
                // stop string), as Anthropic's does when max_tokens cuts a tool_use block.
                const std::string stop_reason = xe2::anthropic::stop_reason_for(
                    gen.stats.finish_reason, asm_msg.tool_call_count() > 0 && !gen.tool_call_cut, !gen.matched_stop.empty());
                const std::string stop_seq = (stop_reason == "stop_sequence") ? gen.matched_stop : std::string();
                if (stream) {
                    if (!send_message_start(usage.cached_tokens)) return;
                    send_str(cfd, asm_msg.finish(stop_reason, stop_seq, usage));
                } else {
                    reused = send_http_json(cfd, 200, "OK", asm_msg.message_json(stop_reason, stop_seq, usage),
                                            cfg.cors_origin, keep_alive, build_generation_headers(cfg, gen.stats, prep.greq.sampling)) && keep_alive;
                }
                return;
            }

            if (req.method == "POST" && req.path == "/v1/responses") {
                JsonVal jbody;
                try {
                    jbody = JsonParser::parse_document(req.body, false, JsonParser::Order::Arguments);
                    if (jbody.type != JsonVal::Object) throw std::runtime_error("Body must be a JSON object");
                } catch (const std::exception& e) {
                    send_openai_error(cfd, 400, std::string("Invalid JSON: ") + e.what(), "invalid_request_error", "", cfg.cors_origin);
                    return;
                }
                std::string{}.swap(req.body);
                // Keep the reservation until history and prepared input are destroyed.
                std::optional<xe2::responses::HistoryAdmission::Lease> history_lease;
                xe2::responses::ResponseHistory::Request history;
                using HistoryError = xe2::responses::ResponseHistory::Error;
                switch (response_history.resolve(jbody, history)) {
                    case HistoryError::None:
                        break;
                    case HistoryError::UnknownResponse:
                        send_openai_error(cfd, 404, "Previous response is no longer available.",
                                          "invalid_request_error", "previous_response_not_found", cfg.cors_origin);
                        return;
                    case HistoryError::TooLarge:
                        send_openai_error(cfd, 413, "Expanded Responses input exceeds the server's memory limit.",
                                          "invalid_request_error", "request_too_large", cfg.cors_origin);
                        return;
                    case HistoryError::InvalidInput:
                        send_openai_error(cfd, 400, "Invalid input, store, or previous_response_id.",
                                          "invalid_request_error", "", cfg.cors_origin);
                        return;
                }
                if (history.workspace_bytes) {
                    history_lease.emplace(response_admission, history.workspace_bytes);
                    if (!*history_lease) {
                        send_openai_error(cfd, 503, "Responses history preparation budget is busy.",
                                          "server_error", "response_history_busy", cfg.cors_origin);
                        return;
                    }
                }
                JsonVal chat_body;
                std::string terr;
                std::vector<std::string> warnings;
                std::set<std::string> custom_tools;
                if (!xe2::responses::translate_request(jbody, chat_body, terr, warnings, custom_tools,
                                                       cfg.vision, history.input_segments())) {
                    send_openai_error(cfd, 400, terr, "invalid_request_error", "", cfg.cors_origin);
                    return;
                }
                if (jbody.has("logit_bias")) chat_body.obj["logit_bias"] = std::move(jbody.obj.at("logit_bias"));
                jbody = {};
                if (!history.store) {
                    history.previous.reset();
                    std::vector<JsonVal>{}.swap(history.items);
                }
                log_warnings("responses", warnings);
                Tokenizer::ChatEncoding capture;
                Tokenizer::ChatReuse reuse;
                if (history.prior_tokens) reuse.previous = &history.prior_tokens->encoding;
                if (history.store && history_limits.token_cache_bytes) {
                    reuse.capture = &capture;
                    reuse.capture_limit = history_limits.token_cache_bytes;
                }
                PreparedChat prep;
                PrepError perr;
                if (!prepare_openai_request(cfg, tok, chat_body, /*is_chat=*/true, /*count_only=*/false, prep, perr,
                                            &structured_vocab_cache, /*allow_prompt_ids=*/true,
                                            /*allow_empty_prompt=*/false,
                                            (reuse.previous || reuse.capture) ? &reuse : nullptr)) {
                    if (perr.context_overflow) {
                        send_openai_error(cfd, 400,
                                          perr.pool_limited ? perr.message
                                                            : xe2::responses::context_exceeded_message(perr.prompt_tokens, perr.context_limit),
                                          "invalid_request_error", "context_length_exceeded", cfg.cors_origin,
                                          build_context_headers(compute_context_budget(cfg), perr.prompt_tokens));
                    } else {
                        send_openai_error(cfd, perr.vision_busy ? 503 : 400, perr.message,
                                          perr.vision_busy ? "server_error" : "invalid_request_error", "", cfg.cors_origin);
                    }
                    return;
                }
                if (reuse.previous || reuse.capture)
                    response_history.stage_tokens(history, std::move(capture), reuse.reused_tokens);
                chat_body = {};
                const bool stream = prep.stream;
                xe2::responses::ResponseAssembler asm_resp(random_response_id(), cfg.model_id,
                                                           (long long)std::time(nullptr), custom_tools);
                asm_resp.history(history.previous_id, history.store);

                auto metric_request = std::make_shared<xe2::HttpMetricsRegistry::Request>(metrics);
                prep.greq.on_start = [metric_request] { metric_request->start(); };
                const auto heartbeat_interval = stream ? cfg.sse_keep_alive_interval : std::chrono::milliseconds(0);
                std::optional<xe2::GpuRequestGate::Lease> lease;
                if (heartbeat_interval.count() == 0) {
                    lease.emplace(gpu_gate, cfg.max_concurrent <= 1, cfd, stop_requested);
                    if (!lease->allowed) return;
                    if (cfg.max_concurrent <= 1) prep.greq.on_start();
                }

                if (stream) {
                    if (!send_sse_headers(cfd, cfg.cors_origin,
                                          build_context_headers(compute_context_budget(cfg), (int)prep.greq.prompt_ids.size())))
                        return;
                    sse_started = true;
                    if (!send_str(cfd, asm_resp.begin())) return;
                }
                xe2::HttpSseHeartbeat heartbeat(cfd, heartbeat_interval);
                if (!lease) {
                    lease.emplace(gpu_gate, cfg.max_concurrent <= 1, cfd, stop_requested);
                    if (!lease->allowed) return;
                    if (cfg.max_concurrent <= 1) prep.greq.on_start();
                }
                auto send_ev = [&](const std::string& ev) -> bool {
                    if (!stream || ev.empty()) return true;
                    return heartbeat.write([&] { return send_str(cfd, ev); });
                };
                GenSink sink;
                sink.on_reasoning = [&](const std::string& st) { return send_ev(asm_resp.reasoning(st)); };
                sink.on_content = [&](const std::string& st) { return send_ev(asm_resp.text(st)); };
                sink.on_tool_call = [&](const ParsedToolCall& tc) {
                    return send_ev(asm_resp.tool_call(xe2::proto::ToolCallOut{tc.id, tc.name, tc.arguments_json}));
                };

                GenResult gen = run_generation(cfg, tok, generate_fn, prep, cfd, sink, *metrics);
                heartbeat.stop();
                if (gen.failed) {
                    note_failure(gen.error);
                    if (stream) send_str(cfd, asm_resp.failed(gen.error, gen.error_code));
                    else send_openai_error(cfd, 500, gen.error, "server_error", gen.error_code, cfg.cors_origin);
                    return;
                }
                metrics->record(gen.stats);
                metrics->record_success();
                prep.greq.on_start = {};
                metric_request.reset();
                if (gen.client_disconnected) return;
                xe2::proto::UsageCounts usage = usage_from(gen.stats);
                usage.reasoning_tokens = gen.reasoning_tokens;
                std::string inc_reason;
                if (gen.stats.finish_reason == "length") inc_reason = "max_output_tokens";
                else if (gen.stats.finish_reason == "tool_loop" || gen.stats.finish_reason == "repetition" ||
                         gen.stats.finish_reason == "timeout") inc_reason = gen.stats.finish_reason;
                const bool incomplete = !inc_reason.empty();
                const std::string timings = build_timings_json(gen.stats);
                const std::string final_items = asm_resp.finish_items();
                asm_resp.stored(response_history.remember(asm_resp.id(), std::move(history), asm_resp.output_items()));
                const auto gen_headers = build_generation_headers(cfg, gen.stats, prep.greq.sampling);
                history = {};
                prep = {};
                history_lease.reset();
                if (stream) {
                    send_str(cfd, final_items + asm_resp.finish(usage, incomplete, timings, inc_reason));
                } else {
                    const std::string json = asm_resp.response_json(
                        incomplete ? "incomplete" : "completed", &usage, incomplete, timings, inc_reason);
                    reused = send_http_json(cfd, 200, "OK", json,
                                            cfg.cors_origin, keep_alive,
                                            gen_headers) && keep_alive;
                }
                return;
            }

            // Reserved v1 route for copy-on-write session branching. Fails closed until the engine has
            // a COW KV pool; /v1/capabilities reports "sessions":false meanwhile.
            if (req.method == "POST" && is_session_branches_path(req.path)) {
                send_openai_error(cfd, 501, "Session branching is not available in this build",
                                  "not_implemented_error", "branches_unavailable", cfg.cors_origin);
                return;
            }

            send_http_error(cfd, 404, "Not Found", "Unknown endpoint: " + req.method + " " + req.path, cfg.cors_origin);
        } catch (const std::exception& e) {
            try { send_server_error(e.what()); } catch (...) {}
        } catch (...) {
            try { send_server_error("Unhandled internal error"); } catch (...) {}
        }
    };

    const auto read_request = [&](int fd, HttpRequest& req, std::string& ra) {
        // A residency listener drops model callbacks. Parse any upgrade
        // strictly before the active session is leased and can handle it.
        return read_http_request(fd, req, ra, cfg.max_body_bytes, cfg.api_key,
                                 ReadLimits{cfg.header_timeout_seconds, cfg.request_timeout_seconds},
                                 residency, bool(cfg.realtime) || residency != nullptr);
    };
    const auto read_failed = [&](int cfd, int rc) {
        if (rc == 413) send_http_error(cfd, 413, "Payload Too Large", "Request exceeds size limit", cfg.cors_origin);
        else if (rc == 408) send_http_error(cfd, 408, "Request Timeout", "Timed out while reading the request", cfg.cors_origin);
        else send_http_error(cfd, 400, "Bad Request", "Malformed HTTP request", cfg.cors_origin);
    };
    const auto reject_busy = [&](int cfd) {
        timeval write_timeout{0, 200000};
        ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &write_timeout, sizeof(write_timeout));
        send_http_error(cfd, 429, "Too Many Requests", "Server concurrency limit reached", cfg.cors_origin, "rate_limit_error");
    };

    auto handle_client = [&](int cfd) {
        xe2::run_http_connection(cfd, stop_requested, read_request, handle_request,
                                 [&](int rc) { read_failed(cfd, rc); }, cfg.keep_alive_idle_seconds);
    };

    // Probe lane (#370). Every worker can be held at once: by generations, by clients that stopped reading, by idle
    // keep-alive connections. A liveness probe or a metrics scrape then waited in the queue behind them or got the 429,
    // and a watchdog could not tell a busy server from a dead one. While no worker is free, a new connection is looked
    // at here first: GET /health and GET /metrics are answered on this lane (one request, then close), anything else
    // joins the queue as before. A connection that sends nothing costs the lane a quarter of a second, so the lane has
    // as many threads as the pool, and a probe gets two seconds to finish its headers.
    std::unique_ptr<xe2::HttpWorkerPool> pool;
    const auto read_probe = [&](int fd, HttpRequest& req, std::string& ra) {
        return read_http_request(fd, req, ra, cfg.max_body_bytes, cfg.api_key, ReadLimits{2.0, 2.0}, residency);
    };
    auto handle_probe = [&](int cfd) {
        if (is_probe_path(xe2::peek_get_target(cfd, stop_requested))) {
            xe2::run_http_connection(cfd, stop_requested, read_probe,
                [&](int fd, HttpRequest& req, bool, bool& reused) {
                    bool unused = false;
                    if (req.method == "GET" && is_probe_path(req.path)) handle_request(fd, req, /*keep_alive=*/false, unused);
                    else reject_busy(fd);
                    reused = false;
                },
                [&](int rc) { read_failed(cfd, rc); }, 0.0);
            return;
        }
        // The lane closes its descriptor when this returns; the connection lives on in the queue through a duplicate.
        const int queued = xe_dup_socket(cfd);
        if (queued >= 0 && pool->enqueue(queued)) return;
        if (queued >= 0) xe_close_socket(queued);
        // Take what the client already sent off the socket: closing with unread bytes resets the connection and the
        // client would lose the 429.
        char sink[4096];
        for (size_t got = 0; got < kMaxHeaderBytes;) {
            pollfd pfd{cfd, POLLIN, 0}; // Windows has no MSG_DONTWAIT: only read what is already there
            if (::poll(&pfd, 1, 0) <= 0) break;
            const ssize_t n = ::recv(cfd, sink, sizeof(sink), MSG_DONTWAIT);
            if (n <= 0) break;
            got += static_cast<size_t>(n);
        }
        reject_busy(cfd);
    };

    std::unique_ptr<xe2::HttpWorkerPool> probes;
    try {
        pool = std::make_unique<xe2::HttpWorkerPool>(workers, workers, handle_client);
        probes = std::make_unique<xe2::HttpWorkerPool>(workers, workers, handle_probe);
    } catch (const std::exception& e) {
        xe_close_socket(srv_fd);
        std::cerr << "[http] Cannot start worker pool: " << e.what() << '\n';
        return 1;
    }

    auto next_history_expiry = xe2::responses::ResponseHistory::Clock::now();
    const int wake_fd = xe2::serve_wake_fd();
    if (!stop_requested()) xe2::serve_wake_drain();
    while (!stop_requested()) {
        int poll_ms = (wake_fd >= 0) ? -1 : 200;
        if (history_limits.enabled() && history_limits.ttl.count()) {
            const auto now = xe2::responses::ResponseHistory::Clock::now();
            if (now >= next_history_expiry) {
                response_history.stats(now);
                next_history_expiry = now + std::chrono::seconds(1);
            }
            const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(next_history_expiry - now).count();
            const int wait_ms = static_cast<int>(std::clamp<long long>(rem_ms, 1LL, 1000LL));
            poll_ms = (poll_ms < 0) ? wait_ms : std::min(poll_ms, wait_ms);
        }
        if (cfg.idle_exit_seconds > 0) {
            std::lock_guard<std::mutex> lk(conn_mu);
            const double idle_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - last_activity).count();
            if (active_conns == 0 && idle_s >= cfg.idle_exit_seconds) {
                std::cout << "[http] No requests for " << (long long)idle_s << " s: exiting (--idle-exit)\n" << std::flush;
                break;
            }
            const long long rem_ms = (active_conns == 0)
                ? static_cast<long long>((cfg.idle_exit_seconds - idle_s) * 1000.0) + 1
                : 1000LL;
            const int wait_ms = static_cast<int>(std::clamp<long long>(rem_ms, 1LL, 1000LL));
            poll_ms = (poll_ms < 0) ? wait_ms : std::min(poll_ms, wait_ms);
        }
        pollfd pfds[2] = {{srv_fd, POLLIN, 0}, {wake_fd, POLLIN, 0}};
        const nfds_t nfds = (wake_fd >= 0) ? 2u : 1u;
        int pr = ::poll(pfds, nfds, poll_ms);
        if (wake_fd >= 0 && (pfds[1].revents & POLLIN)) xe2::serve_wake_drain();
        if (pr <= 0 || !(pfds[0].revents & POLLIN)) continue;
        sockaddr_in caddr{};
        socklen_t clen = sizeof(caddr);
        int cfd = ::accept(srv_fd, (sockaddr*)&caddr, &clen);
        if (cfd < 0) continue;
        {
            int one = 1;
            (void)::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        }
        if (stop_requested()) {
            xe_close_socket(cfd);
            continue;
        }

        if (!(pool->saturated() && probes->enqueue(cfd)) && !pool->enqueue(cfd)) {
            reject_busy(cfd);
            xe_close_socket(cfd);
        }
    }

    xe_close_socket(srv_fd);
    gpu_gate.shutdown();
    probes->stop(); // first: its handler queues connections on the pool
    pool->stop();
    std::cout << "\n[http] Shutdown complete.\n" << std::flush;
    return 0;
}
