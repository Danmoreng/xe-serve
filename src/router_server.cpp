// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "router_server.hpp"
#if defined(XE_SERVE_REALTIME)
#include "router_realtime.hpp"
#endif

#include "api_key.hpp"
#include "platform_compat.hpp"
#include "platform_process.hpp"
#include "version.hpp"
#include "web_ui_asset.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <sstream>

namespace xe2::router {
namespace {

constexpr size_t kMaxHeaderBytes = 64 * 1024;
constexpr size_t kMaxBodyBytes = 32 * 1024 * 1024;
constexpr size_t kMaxCapturedResponseBytes = 16 * 1024 * 1024;
constexpr size_t kWorkerLogLines = 250;
constexpr size_t kMaxLogLineBytes = 4096;
constexpr int kHealthProbeTimeoutMs = 300;
constexpr int kWaitPollSliceMs = 50;

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim_ascii(std::string_view sv) {
    size_t b = 0, e = sv.size();
    while (b < e && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    return std::string(sv.substr(b, e - b));
}

bool constant_time_equal(const std::string& a, const std::string& b) noexcept {
    const size_t n = std::max(a.size(), b.size());
    unsigned diff = static_cast<unsigned>(a.size() ^ b.size());
    for (size_t i = 0; i < n; ++i) {
        const unsigned char x = i < a.size() ? static_cast<unsigned char>(a[i]) : 0u;
        const unsigned char y = i < b.size() ? static_cast<unsigned char>(b[i]) : 0u;
        diff |= static_cast<unsigned>(x ^ y);
    }
    return diff == 0;
}

bool is_loopback_peer(const std::string& addr) noexcept {
    return addr == "127.0.0.1" || addr == "::1" || addr == "::ffff:127.0.0.1" ||
           addr == "localhost" || addr.rfind("127.", 0) == 0;
}

std::string random_hex_token() {
    std::random_device rd;
    char buf[33];
    for (int i = 0; i < 4; ++i) {
        const uint32_t v = rd();
        std::snprintf(buf + i * 8, 9, "%08x", v);
    }
    buf[32] = '\0';
    return std::string(buf, 32);
}

std::string fnv1a_scope_tag(const std::string& key) {
    if (key.empty()) return {};
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : key) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return std::string(buf, 16);
}

std::string escape_prom_label(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else out.push_back(c);
    }
    return out;
}

struct SocketGuard {
    int fd = -1;
    ~SocketGuard() {
        if (fd >= 0) xe_close_socket(fd);
    }
    SocketGuard() = default;
    explicit SocketGuard(int f) : fd(f) {}
    SocketGuard(const SocketGuard&) = delete;
    SocketGuard& operator=(const SocketGuard&) = delete;
    int release() noexcept { int f = fd; fd = -1; return f; }
};

bool send_all_sock(int fd, const char* data, size_t len) noexcept {
    size_t off = 0;
    while (off < len) {
        const ssize_t n = ::send(fd, data + off, len - off, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

bool send_str_sock(int fd, const std::string& s) noexcept {
    return send_all_sock(fd, s.data(), s.size());
}

const char* http_reason(int status) noexcept {
    switch (status) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 409: return "Conflict";
        case 413: return "Payload Too Large";
        case 429: return "Too Many Requests";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 502: return "Bad Gateway";
        case 503: return "Service Unavailable";
        default:  return "Error";
    }
}

void send_raw_response(int fd, int status, const char* content_type,
                       std::string_view body,
                       const std::string& cors_origin,
                       const std::string& extra_headers = {}) noexcept {
    std::string resp = "HTTP/1.1 " + std::to_string(status) + " " + http_reason(status) + "\r\n";
    resp += "Content-Type: " + std::string(content_type) + "\r\n";
    resp += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    resp += "Connection: close\r\n";
    if (!cors_origin.empty()) {
        resp += "Access-Control-Allow-Origin: " + cors_origin + "\r\n";
    }
    resp += extra_headers;
    resp += "\r\n";
    if (send_str_sock(fd, resp) && !body.empty()) {
        send_all_sock(fd, body.data(), body.size());
    }
}

void send_json_response(int fd, int status, const std::string& body,
                        const std::string& cors_origin,
                        const std::string& extra_headers = {}) noexcept {
    send_raw_response(fd, status, "application/json", body, cors_origin, extra_headers);
}

std::string make_api_error_body(bool anthropic_style, const std::string& code, const std::string& msg) {
    if (anthropic_style) {
        return "{\"type\":\"error\",\"error\":{\"type\":" + json_escape(code) +
               ",\"message\":" + json_escape(msg) + "}}";
    }
    return "{\"error\":{\"message\":" + json_escape(msg) +
           ",\"type\":\"router_error\",\"code\":" + json_escape(code) + "}}";
}

bool client_disconnected(int fd) noexcept {
    if (fd < 0) return false;
    pollfd p{};
    p.fd = fd;
    p.events = POLLIN | POLLERR | POLLHUP | POLLRDHUP;
    const int r = ::poll(&p, 1, 0);
    if (r <= 0) return false;
    if (p.revents & (POLLERR | POLLHUP | POLLRDHUP)) return true;
    if (p.revents & POLLIN) {
        char ch = 0;
        const ssize_t n = ::recv(fd, &ch, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true;
    }
    return false;
}

int connect_loopback(int port, int timeout_ms) {
    if (port <= 0 || port > 65535) return -1;
    const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;
#if !defined(_WIN32)
    const int orig_flags = ::fcntl(fd, F_GETFL, 0);
    if (orig_flags >= 0) ::fcntl(fd, F_SETFL, orig_flags | O_NONBLOCK);
#endif
    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_port = htons(static_cast<uint16_t>(port));
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int rc = ::connect(fd, reinterpret_cast<sockaddr*>(&sa), sizeof(sa));
#if !defined(_WIN32)
    if (rc != 0) {
        if (errno != EINPROGRESS) {
            xe_close_socket(fd);
            return -1;
        }
        pollfd p{fd, POLLOUT, 0};
        if (::poll(&p, 1, timeout_ms) != 1) {
            xe_close_socket(fd);
            return -1;
        }
        int soerr = 0;
        socklen_t slen = sizeof(soerr);
        if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &soerr, &slen) != 0 || soerr != 0) {
            xe_close_socket(fd);
            return -1;
        }
    }
    if (orig_flags >= 0) ::fcntl(fd, F_SETFL, orig_flags);
#else
    (void)timeout_ms;
    if (rc != 0) {
        xe_close_socket(fd);
        return -1;
    }
#endif
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    return fd;
}

bool probe_worker_health(int port) {
    const int fd = connect_loopback(port, kHealthProbeTimeoutMs);
    if (fd < 0) return false;
    SocketGuard guard(fd);
    const std::string req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                            "\r\nConnection: close\r\n\r\n";
    if (!send_str_sock(fd, req)) return false;
    pollfd p{fd, POLLIN, 0};
    if (::poll(&p, 1, kHealthProbeTimeoutMs) <= 0) return false;
    char buf[512];
    const ssize_t n = ::recv(fd, buf, sizeof(buf) - 1, 0);
    if (n <= 0) return false;
    buf[n] = '\0';
    return std::strstr(buf, " 200 ") != nullptr;
}

int allocate_ephemeral_loopback_port() {
    const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return 0;
    SocketGuard guard(fd);
    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sa.sin_port = 0;
    if (::bind(fd, reinterpret_cast<sockaddr*>(&sa), sizeof(sa)) != 0) return 0;
    socklen_t len = sizeof(sa);
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&sa), &len) != 0) return 0;
    return static_cast<int>(ntohs(sa.sin_port));
}

struct ParsedHttpRequest {
    std::string method;
    std::string target; // Full raw target including query.
    std::string path;   // Path without query string.
    std::string query;  // Raw query string after '?'.
    std::unordered_map<std::string, std::string> headers;
    std::string body;
};

std::string url_decode(std::string_view sv, bool plus_as_space = true) {
    std::string out;
    out.reserve(sv.size());
    for (size_t i = 0; i < sv.size(); ++i) {
        if (plus_as_space && sv[i] == '+') {
            out.push_back(' ');
        } else if (sv[i] == '%' && i + 2 < sv.size()) {
            auto hex = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                return -1;
            };
            const int hi = hex(sv[i + 1]);
            const int lo = hex(sv[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
            out.push_back(sv[i]);
        } else {
            out.push_back(sv[i]);
        }
    }
    return out;
}

std::string query_param(const std::string& query, const std::string& key) {
    size_t pos = 0;
    while (pos < query.size()) {
        size_t amp = query.find('&', pos);
        if (amp == std::string::npos) amp = query.size();
        const std::string_view part(query.data() + pos, amp - pos);
        const size_t eq = part.find('=');
        if (eq != std::string_view::npos && part.substr(0, eq) == key) {
            return url_decode(part.substr(eq + 1));
        }
        pos = amp + 1;
    }
    return {};
}

// Keep legacy URL decoding permissive for its existing callers. A live
// worker selector must be unambiguous, including escaped percent signs.
std::string worker_probe_model(std::string_view query) {
    constexpr std::string_view prefix = "model=";
    if (!query.starts_with(prefix) || query.find('&') != std::string_view::npos) return {};
    query.remove_prefix(prefix.size());
    for (size_t i = 0; i < query.size(); ++i) {
        if (query[i] != '%') continue;
        if (i + 2 >= query.size() || !std::isxdigit(static_cast<unsigned char>(query[i + 1])) ||
            !std::isxdigit(static_cast<unsigned char>(query[i + 2]))) return {};
        i += 2;
    }
    return url_decode(query);
}

bool poll_readable_interruptible(int fd, int total_timeout_ms, const std::atomic<bool>& stop_flag,
                                 bool& stopped_out) noexcept {
    stopped_out = false;
    const int64_t deadline = now_ms() + std::max(1, total_timeout_ms);
    while (!stop_flag.load(std::memory_order_acquire)) {
        const int64_t rem = deadline - now_ms();
        if (rem <= 0) return false;
        pollfd p{fd, POLLIN, 0};
        const int slice = static_cast<int>(std::min<int64_t>(rem, 200));
        const int pr = ::poll(&p, 1, slice);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (pr > 0) return true;
    }
    stopped_out = true;
    return false;
}

const char* const kRouterCorsDefaultHeaders =
    "Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta, "
    "anthropic-dangerous-direct-browser-access, openai-organization, openai-project";

bool router_cors_header_allowed(const std::string& lower_name) {
    static const char* const exact[] = {
        "content-type", "authorization", "x-api-key", "anthropic-version", "anthropic-beta",
        "anthropic-dangerous-direct-browser-access", "openai-organization", "openai-project",
        "x-request-id"
    };
    for (const char* e : exact) {
        if (lower_name == e) return true;
    }
    constexpr std::string_view stainless = "x-stainless-";
    if (lower_name.size() <= stainless.size() || lower_name.compare(0, stainless.size(), stainless) != 0) {
        return false;
    }
    for (char c : lower_name) {
        if (!(std::islower(static_cast<unsigned char>(c)) || std::isdigit(static_cast<unsigned char>(c)) || c == '-')) {
            return false;
        }
    }
    return true;
}

std::string build_cors_allow_headers(const std::unordered_map<std::string, std::string>& req_headers) {
    const auto it = req_headers.find("access-control-request-headers");
    if (it == req_headers.end() || it->second.empty()) return kRouterCorsDefaultHeaders;
    std::string echoed;
    size_t pos = 0;
    while (pos < it->second.size()) {
        size_t comma = it->second.find(',', pos);
        if (comma == std::string::npos) comma = it->second.size();
        const std::string tok = trim_ascii(std::string_view(it->second.data() + pos, comma - pos));
        const std::string low = lower_ascii(tok);
        if (!low.empty()) {
            if (!router_cors_header_allowed(low)) return kRouterCorsDefaultHeaders;
            if (!echoed.empty()) echoed += ", ";
            echoed += tok;
        }
        pos = comma + 1;
    }
    return echoed.empty() ? std::string(kRouterCorsDefaultHeaders) : echoed;
}

// Strict RFC 9112 chunk-size / Content-Length tokens: digits only, no sign or trailing junk, no overflow.
bool parse_hex_size(std::string_view raw, size_t& out) {
    if (raw.empty() || raw.size() > 16) return false;
    size_t v = 0;
    for (const unsigned char c : raw) {
        unsigned d = 0;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (c >= 'a' && c <= 'f') d = c - 'a' + 10u;
        else if (c >= 'A' && c <= 'F') d = c - 'A' + 10u;
        else return false;
        if (v > (std::numeric_limits<size_t>::max() >> 4)) return false;
        v = (v << 4) | d;
    }
    out = v;
    return true;
}

bool parse_chunk_size_line(std::string_view line, size_t& out) {
    if (const size_t semi = line.find(';'); semi != std::string_view::npos) line = line.substr(0, semi);
    while (!line.empty() && (line.front() == ' ' || line.front() == '\t')) line.remove_prefix(1);
    while (!line.empty() && (line.back() == ' ' || line.back() == '\t')) line.remove_suffix(1);
    return parse_hex_size(line, out);
}

bool parse_decimal_size(std::string_view raw, size_t& out) {
    if (raw.empty()) return false;
    size_t v = 0;
    for (const unsigned char c : raw) {
        if (c < '0' || c > '9') return false;
        const unsigned d = c - '0';
        if (v > (std::numeric_limits<size_t>::max() - d) / 10) return false;
        v = v * 10 + d;
    }
    out = v;
    return true;
}

bool read_http_request(int fd, const std::atomic<bool>& stop_flag,
                       ParsedHttpRequest& req, int& err_status, std::string& err_msg) {
    req = ParsedHttpRequest{};
    err_status = 400;
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t header_end = std::string::npos;

    while (header_end == std::string::npos) {
        bool stopped = false;
        if (!poll_readable_interruptible(fd, 30000, stop_flag, stopped)) {
            if (stopped) { err_status = 0; err_msg = "router stopping"; return false; }
            err_msg = "request read timeout";
            return false;
        }
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { err_status = 0; err_msg = "client closed connection"; return false; }
        raw.append(buf, static_cast<size_t>(n));
        header_end = raw.find("\r\n\r\n");
        if (raw.size() > kMaxHeaderBytes && header_end == std::string::npos) {
            err_status = 413;
            err_msg = "request headers too large";
            return false;
        }
    }

    const std::string head = raw.substr(0, header_end);
    std::string rem = raw.substr(header_end + 4);
    const size_t first_eol = head.find("\r\n");
    const std::string req_line = (first_eol == std::string::npos) ? head : head.substr(0, first_eol);
    {
        std::istringstream iss(req_line);
        std::string version;
        if (!(iss >> req.method >> req.target >> version)) {
            err_msg = "malformed HTTP request line";
            return false;
        }
    }
    const size_t qm = req.target.find('?');
    if (qm == std::string::npos) {
        req.path = req.target;
    } else {
        req.path = req.target.substr(0, qm);
        req.query = req.target.substr(qm + 1);
    }

#if defined(XE_SERVE_REALTIME)
    const bool live_path = req.path == "/v1/realtime" || req.path == "/v1/realtime/status";
    if (live_path && header_end + 4 > kMaxHeaderBytes) {
        err_status = 413;
        err_msg = "request headers too large";
        return false;
    }
    if (live_path && (!rem.empty() || req_line != req.method + " " + req.target + " HTTP/1.1")) {
        err_msg = "expected an unpipelined HTTP/1.1 request";
        return false;
    }
#endif
    if (first_eol != std::string::npos) {
        size_t pos = first_eol + 2;
        while (pos < head.size()) {
            size_t next = head.find("\r\n", pos);
            if (next == std::string::npos) next = head.size();
            const std::string_view line(head.data() + pos, next - pos);
            pos = next + 2;
            const size_t colon = line.find(':');
            if (colon == std::string_view::npos || colon == 0) {
                err_msg = "malformed HTTP header";
                return false;
            }
            const std::string k = lower_ascii(trim_ascii(line.substr(0, colon)));
            const std::string v = trim_ascii(line.substr(colon + 1));
#if defined(XE_SERVE_REALTIME)
            if (live_path) {
                if (!live::valid_header(line.substr(0, colon), line.substr(colon + 1))) {
                    err_msg = "invalid realtime header";
                    return false;
                }
                if (auto h = req.headers.find(k); h != req.headers.end()) {
                    if (k == "host" || k == "origin" || k == "authorization" || k == "x-api-key" ||
                        k == "upgrade" || k == "sec-websocket-key" || k == "sec-websocket-version" ||
                        k == "content-length" || k == "transfer-encoding" || k == "x-xe-residency-key") {
                        err_msg = "duplicate realtime header";
                        return false;
                    }
                    // Only these lists participate in the upgrade. Other
                    // repeated headers are ignored and never reach the worker.
                    if (k == "connection" || k == "sec-websocket-protocol") h->second += "," + v;
                    continue;
                }
            }
#endif
            if ((k == "content-length" || k == "transfer-encoding") && req.headers.contains(k)) {
                err_msg = "duplicate " + k + " header";
                return false;
            }
            req.headers[k] = v;
        }
    }

    const auto cl_it = req.headers.find("content-length");
    const auto te_it = req.headers.find("transfer-encoding");
#if defined(XE_SERVE_REALTIME)
    if (live_path && (te_it != req.headers.end() || req.headers.contains("expect") ||
                      (cl_it != req.headers.end() && cl_it->second != "0") ||
                      (req.headers.contains("authorization") && req.headers.contains("x-api-key")))) {
        err_msg = "unexpected realtime body or conflicting authentication";
        return false;
    }
#endif
    if (te_it != req.headers.end() && cl_it != req.headers.end()) {
        err_msg = "conflicting Transfer-Encoding and Content-Length";
        return false;
    }
    if (te_it != req.headers.end() && lower_ascii(trim_ascii(te_it->second)) != "chunked") {
        err_msg = "unsupported Transfer-Encoding";
        return false;
    }
    if (te_it != req.headers.end()) {
        // Decode chunked request body up to kMaxBodyBytes.
        std::string decoded;
        size_t off = 0;
        for (;;) {
            while (rem.find("\r\n", off) == std::string::npos) {
                bool stopped = false;
                if (!poll_readable_interruptible(fd, 30000, stop_flag, stopped)) {
                    if (stopped) err_status = 0;
                    err_msg = stopped ? "router stopping" : "chunked body timeout";
                    return false;
                }
                const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) { err_msg = "truncated chunked body"; return false; }
                rem.append(buf, static_cast<size_t>(n));
                if (rem.size() > kMaxBodyBytes + 65536) { err_status = 413; err_msg = "body too large"; return false; }
            }
            const size_t crlf = rem.find("\r\n", off);
            size_t chunk_sz = 0;
            if (!parse_chunk_size_line(std::string_view(rem.data() + off, crlf - off), chunk_sz)) {
                err_msg = "invalid chunk size";
                return false;
            }
            off = crlf + 2;
            if (chunk_sz == 0) break;
            if (chunk_sz > kMaxBodyBytes || decoded.size() > kMaxBodyBytes - chunk_sz) {
                err_status = 413;
                err_msg = "request body too large";
                return false;
            }
            const size_t need_chunk = chunk_sz + 2; // chunk_sz <= kMaxBodyBytes, so no overflow
            while (rem.size() - off < need_chunk) {
                bool stopped = false;
                if (!poll_readable_interruptible(fd, 30000, stop_flag, stopped)) {
                    if (stopped) err_status = 0;
                    err_msg = stopped ? "router stopping" : "chunked body timeout";
                    return false;
                }
                const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) { err_msg = "truncated chunked body"; return false; }
                rem.append(buf, static_cast<size_t>(n));
            }
            if (rem[off + chunk_sz] != '\r' || rem[off + chunk_sz + 1] != '\n') {
                err_msg = "malformed chunk terminator";
                return false;
            }
            decoded.append(rem.data() + off, chunk_sz);
            off += need_chunk;
        }
        req.body = std::move(decoded);
    } else if (cl_it != req.headers.end()) {
        size_t need = 0;
        if (!parse_decimal_size(cl_it->second, need)) {
            err_msg = "invalid Content-Length";
            return false;
        }
        if (need > kMaxBodyBytes) {
            err_status = 413;
            err_msg = "request body too large";
            return false;
        }
        req.body = std::move(rem);
        while (req.body.size() < need) {
            bool stopped = false;
            if (!poll_readable_interruptible(fd, 30000, stop_flag, stopped)) {
                if (stopped) err_status = 0;
                err_msg = stopped ? "router stopping" : "request body timeout";
                return false;
            }
            const ssize_t n = ::recv(fd, buf, std::min(sizeof(buf), need - req.body.size()), 0);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) { err_msg = "truncated request body"; return false; }
            req.body.append(buf, static_cast<size_t>(n));
        }
        if (req.body.size() > need) req.body.resize(need);
    }
    return true;
}

std::string extract_bearer_or_api_key(const std::unordered_map<std::string, std::string>& hdrs) {
    if (const auto it = hdrs.find("authorization"); it != hdrs.end()) {
        const std::string& v = it->second;
        if (v.size() > 7 && lower_ascii(v.substr(0, 7)) == "bearer ") {
            return trim_ascii(std::string_view(v).substr(7));
        }
    }
    if (const auto it = hdrs.find("x-api-key"); it != hdrs.end()) {
        return trim_ascii(it->second);
    }
    return {};
}

// Forward an HTTP request to `127.0.0.1:<worker_port>` and stream the raw response straight back
// to `client_fd` while watching for client disconnect. If `capture_response_body` is non-null:
// - for `200 OK` JSON (non-SSE), captures the JSON body;
// - for `200 OK` `text/event-stream` (`/v1/responses` with `stream: true`), scans SSE `data:`
//   lines and captures the JSON payload of the `response.completed` event's `"response"` object.
bool proxy_http_request(int client_fd,
                        int worker_port,
                        const std::string& internal_api_key,
                        const std::string& method,
                        const std::string& target,
                        const std::unordered_map<std::string, std::string>& client_headers,
                        const std::string& body,
                        const std::atomic<bool>& stop_flag,
                        std::string* capture_response_body,
                        std::string& err_out) {
    const int up_fd = connect_loopback(worker_port, 5000);
    if (up_fd < 0) {
        err_out = "failed to connect to worker on 127.0.0.1:" + std::to_string(worker_port);
        return false;
    }
    SocketGuard up_guard(up_fd);

    const auto ct_it = client_headers.find("content-type");
    const std::string ct = (ct_it != client_headers.end()) ? ct_it->second : "application/json";

    std::string wire = method + " " + target + " HTTP/1.1\r\n";
    wire += "Host: 127.0.0.1:" + std::to_string(worker_port) + "\r\n";
    wire += "Connection: close\r\n";
    if (!ct.empty()) wire += "Content-Type: " + ct + "\r\n";
    if (!internal_api_key.empty()) wire += "Authorization: Bearer " + internal_api_key + "\r\n";
    static const char* const kForwardHeaders[] = {
        "anthropic-version", "anthropic-beta", "x-request-id"
    };
    for (const char* hk : kForwardHeaders) {
        if (const auto hit = client_headers.find(hk); hit != client_headers.end() && !hit->second.empty()) {
            wire += std::string(hk) + ": " + hit->second + "\r\n";
        }
    }
    wire += "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n";

    if (!send_str_sock(up_fd, wire) || (!body.empty() && !send_str_sock(up_fd, body))) {
        err_out = "failed to write request to worker";
        return false;
    }

    std::string header_accum;
    std::string sse_line_buf;
    std::string chunk_raw_buf;
    bool headers_parsed = false;
    bool capture_json = (capture_response_body != nullptr);
    bool capture_sse = false;
    bool capture_chunked = false;
    bool capture_overflow = false;
    bool chunk_done = false;
    size_t chunk_rem = 0;
    bool chunk_need_crlf = false;
    bool sent_any = false;
    char buf[8192];

    auto scan_sse_chunk = [&](const char* data, size_t len) {
        if (!capture_sse || !capture_response_body) return;
        sse_line_buf.append(data, len);
        size_t pos = 0;
        for (;;) {
            const size_t nl = sse_line_buf.find('\n', pos);
            if (nl == std::string::npos) break;
            std::string_view line(sse_line_buf.data() + pos, nl - pos);
            if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
            pos = nl + 1;
            if (line.size() > 5 && line.substr(0, 5) == "data:") {
                std::string_view payload = line.substr(5);
                if (!payload.empty() && payload.front() == ' ') payload.remove_prefix(1);
                if (payload.find("\"response.completed\"") != std::string_view::npos) {
                    try {
                        const JsonVal ev = JsonParser::parse_document(
                            std::string(payload), false, JsonParser::Order::Arguments);
                        if (ev.type == JsonVal::Object && ev.has("type") &&
                            ev.at("type").type == JsonVal::String &&
                            ev.at("type").str == "response.completed" &&
                            ev.has("response") && ev.at("response").type == JsonVal::Object) {
                            *capture_response_body = json_stringify_ordered(ev.at("response"));
                        }
                    } catch (...) {
                    }
                }
            }
        }
        if (pos > 0) sse_line_buf.erase(0, pos);
        if (sse_line_buf.size() > kMaxCapturedResponseBytes) sse_line_buf.clear();
    };

    auto append_json_capture = [&](const char* data, size_t len) {
        if (!capture_json || !capture_response_body || capture_overflow) return;
        if (capture_response_body->size() + len > kMaxCapturedResponseBytes) {
            capture_response_body->clear();
            capture_overflow = true;
            capture_json = false;
            return;
        }
        capture_response_body->append(data, len);
    };

    auto feed_decoded_body = [&](const char* data, size_t len) {
        if (len == 0) return;
        if (!capture_chunked) {
            if (capture_sse) scan_sse_chunk(data, len);
            else if (capture_json) append_json_capture(data, len);
            return;
        }
        if (chunk_done || capture_overflow) return;
        chunk_raw_buf.append(data, len);
        size_t off = 0;
        while (off < chunk_raw_buf.size() && !chunk_done && !capture_overflow) {
            if (chunk_need_crlf) {
                if (chunk_raw_buf.size() - off < 2) break;
                off += 2;
                chunk_need_crlf = false;
                continue;
            }
            if (chunk_rem > 0) {
                const size_t avail = std::min(chunk_rem, chunk_raw_buf.size() - off);
                if (capture_sse) scan_sse_chunk(chunk_raw_buf.data() + off, avail);
                else if (capture_json) append_json_capture(chunk_raw_buf.data() + off, avail);
                off += avail;
                chunk_rem -= avail;
                if (chunk_rem == 0) chunk_need_crlf = true;
                continue;
            }
            const size_t crlf = chunk_raw_buf.find("\r\n", off);
            if (crlf == std::string::npos) break;
            std::string sz_s = trim_ascii(std::string_view(chunk_raw_buf.data() + off, crlf - off));
            size_t parsed_sz = 0;
            if (!parse_chunk_size_line(sz_s, parsed_sz)) {
                capture_overflow = true;
                if (capture_response_body) capture_response_body->clear();
                capture_json = false;
                capture_sse = false;
                break;
            }
            chunk_rem = parsed_sz;
            off = crlf + 2;
            if (chunk_rem == 0) {
                chunk_done = true;
                break;
            }
        }
        if (off > 0) chunk_raw_buf.erase(0, off);
        if (chunk_raw_buf.size() > kMaxCapturedResponseBytes) {
            chunk_raw_buf.clear();
            capture_overflow = true;
            if (capture_response_body) capture_response_body->clear();
            capture_json = false;
            capture_sse = false;
        }
    };

    while (!stop_flag.load(std::memory_order_acquire)) {
        pollfd pfds[2]{};
        pfds[0].fd = up_fd;
        pfds[0].events = POLLIN | POLLERR | POLLHUP;
        pfds[1].fd = client_fd;
        pfds[1].events = POLLERR | POLLHUP | POLLRDHUP;
        const int pr = ::poll(pfds, 2, 200);
        if (pr < 0) {
            if (errno == EINTR) continue;
            err_out = "proxy poll error";
            return sent_any;
        }
        if (pfds[1].revents & (POLLERR | POLLHUP | POLLRDHUP)) {
            // Downstream client disconnected: closing `up_fd` signals the worker to stop generating.
            return true;
        }
        if (pr == 0) continue;
        if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR)) {
            const ssize_t n = ::recv(up_fd, buf, sizeof(buf), 0);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            if ((capture_json || capture_sse) && !headers_parsed) {
                header_accum.append(buf, static_cast<size_t>(n));
                const size_t hend = header_accum.find("\r\n\r\n");
                if (hend != std::string::npos) {
                    headers_parsed = true;
                    const std::string hdr_l = lower_ascii(header_accum.substr(0, hend));
                    const size_t eol = header_accum.find("\r\n");
                    const size_t ok_pos = header_accum.find(" 200 ");
                    const bool is_200 = ok_pos != std::string::npos && ok_pos < eol;
                    const bool is_sse = hdr_l.find("text/event-stream") != std::string::npos;
                    capture_chunked = hdr_l.find("transfer-encoding: chunked") != std::string::npos;
                    if (!is_200) {
                        capture_json = false;
                        capture_sse = false;
                    } else {
                        if (is_sse) {
                            capture_json = false;
                            capture_sse = true;
                        }
                        const size_t body_off = hend + 4;
                        if (body_off < header_accum.size()) {
                            feed_decoded_body(header_accum.data() + body_off, header_accum.size() - body_off);
                        }
                    }
                } else if (header_accum.size() > 16384) {
                    capture_json = false;
                    capture_sse = false;
                }
            } else if ((capture_json || capture_sse) && headers_parsed) {
                feed_decoded_body(buf, static_cast<size_t>(n));
            }
            if (!send_all_sock(client_fd, buf, static_cast<size_t>(n))) {
                return true;
            }
            sent_any = true;
        }
    }
    return sent_any || headers_parsed;
}

// ---- Production ProcessWorkerSpawner ------------------------------------------------------------

struct ProcessOpaque {
    pid_t pid = -1;
    int pipe_fd = -1;
    std::thread log_thread;
    std::mutex log_mu;
    std::deque<std::string> logs;
    std::atomic<bool> exited{false};

    ~ProcessOpaque() {
        if (pipe_fd >= 0) {
            ::close(pipe_fd);
            pipe_fd = -1;
        }
        if (log_thread.joinable()) log_thread.join();
    }

    std::string tail_summary() {
        std::lock_guard<std::mutex> lk(log_mu);
        if (logs.empty()) return {};
        std::string err_line;
        for (auto it = logs.rbegin(); it != logs.rend(); ++it) {
            if (it->rfind("Error:", 0) == 0 || it->rfind("error:", 0) == 0 ||
                it->rfind("FATAL", 0) == 0 || it->find("Error: ") != std::string::npos) {
                err_line = *it;
                break;
            }
        }
        std::string out = err_line;
        const size_t start = logs.size() > 3 ? logs.size() - 3 : 0;
        for (size_t i = start; i < logs.size(); ++i) {
            if (!err_line.empty() && logs[i] == err_line) continue;
            if (!out.empty()) out += " | ";
            out += logs[i];
        }
        return out;
    }
};

class ProcessWorkerSpawner final : public WorkerSpawner {
public:
    bool validate_profile(const ProfileSpec& canonical,
                          const RouterServerConfig& cfg,
                          std::string& error) const override {
        (void)cfg;
        std::map<std::string, std::string> values;
        if (!validate_worker_args(canonical.args, error, &values)) {
            error = "profile '" + canonical.id + "': " + error;
            return false;
        }
#if defined(XE_SERVE_REALTIME)
        if (!live::check_assets(canonical, error)) return false;
#endif
        std::error_code ec;
        const std::filesystem::path model_path(canonical.model);
        if (!std::filesystem::exists(model_path, ec) || ec) {
            error = "profile '" + canonical.id + "' model directory not found: " + canonical.model;
            return false;
        }
        if (!std::filesystem::is_directory(model_path, ec) || ec) {
            error = "profile '" + canonical.id + "' model path is not a directory: " + canonical.model;
            return false;
        }
        (void)std::filesystem::directory_iterator(model_path, ec);
        if (ec) {
            error = "profile '" + canonical.id + "' model directory is not readable: " + canonical.model;
            return false;
        }

        const auto& base_meta_dir = values["--base-metadata"];
        if (auto it = values.find("--config"); it != values.end()) {
            std::error_code cec;
            if (!std::filesystem::is_regular_file(it->second, cec) || cec) {
                error = "profile '" + canonical.id + "' --config file not found: " + it->second;
                return false;
            }
        }
        auto has_checkpoint_meta = [](const std::filesystem::path& dir) {
            std::error_code mec;
            return (std::filesystem::is_regular_file(dir / "config.json", mec) && !mec) ||
                   (std::filesystem::is_regular_file(dir / "params.json", mec) && !mec);
        };
        if (!has_checkpoint_meta(model_path) &&
            (base_meta_dir.empty() || !has_checkpoint_meta(std::filesystem::path(base_meta_dir)))) {
            error = "profile '" + canonical.id +
                    "' model directory missing config.json or params.json: " + canonical.model;
            return false;
        }
        return true;
    }

    bool start(const ProfileSpec& canonical,
               const RouterServerConfig& cfg,
               int timeout_ms,
               const std::atomic<bool>& cancel,
               WorkerHandle& out,
               std::string& error) override {
        const int port = allocate_ephemeral_loopback_port();
        if (port <= 0) {
            error = "failed to allocate ephemeral loopback port for worker";
            return false;
        }
        const std::string token = random_hex_token();
        const std::vector<std::string> argv =
            build_worker_argv(cfg.xe_serve_exe, canonical, port, cfg.kernels_dir, token, cfg.cors_origin);

        int pipe_fd = -1;
        // Each worker gets its own internal token. Neither inherited nor
        // profile-supplied router credentials belong in the child.
        const pid_t pid = xe_spawn_captured_env(cfg.xe_serve_exe, argv, canonical.env, pipe_fd, error,
                                               {kApiKeyEnv, kLegacyApiKeyEnv, kRouterControlKeyEnv});
        if (pid <= 0) {
            return false;
        }

        auto state = std::make_shared<ProcessOpaque>();
        state->pid = pid;
        state->pipe_fd = pipe_fd;
        state->log_thread = std::thread([st = state.get(), fd = pipe_fd]() {
            std::string cur;
            char b[2048];
            for (;;) {
                const ssize_t n = ::read(fd, b, sizeof(b));
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) break;
                for (ssize_t i = 0; i < n; ++i) {
                    const char c = b[i];
                    if (c == '\n' || c == '\r') {
                        if (!cur.empty()) {
                            std::lock_guard<std::mutex> lk(st->log_mu);
                            if (cur.size() > kMaxLogLineBytes) cur.resize(kMaxLogLineBytes);
                            st->logs.push_back(std::move(cur));
                            while (st->logs.size() > kWorkerLogLines) st->logs.pop_front();
                            cur.clear();
                        }
                    } else if (cur.size() < kMaxLogLineBytes) {
                        cur.push_back(c);
                    }
                }
            }
        });

        out.port = port;
        out.pid = static_cast<int64_t>(pid);
        out.internal_api_key = token;
        out.opaque = state;

        const int64_t deadline = now_ms() + std::max(500, timeout_ms);
        std::mutex wait_mu;
        std::condition_variable wait_cv;
        while (now_ms() < deadline) {
            if (cancel.load(std::memory_order_acquire)) {
                std::string stop_err;
                stop(out, cfg.stop_grace_ms, stop_err);
                error = "worker startup cancelled";
                return false;
            }
            int st = 0;
            const pid_t wr = ::waitpid(pid, &st, WNOHANG);
            if (wr == pid) {
                state->exited.store(true, std::memory_order_release);
                std::string stop_err;
                stop(out, 200, stop_err);
                const std::string tail = state->tail_summary();
                error = "worker exited before ready" + (tail.empty() ? "" : (": " + tail));
                return false;
            }
            if (probe_worker_health(port)) {
                return true;
            }
            std::unique_lock<std::mutex> lk(wait_mu);
            wait_cv.wait_for(lk, std::chrono::milliseconds(kWaitPollSliceMs));
        }

        std::string stop_err;
        stop(out, cfg.stop_grace_ms, stop_err);
        error = "worker startup timed out after " + std::to_string(timeout_ms / 1000) + "s";
        return false;
    }

    bool stop(WorkerHandle& handle, int grace_ms, std::string& error) override {
        auto state = std::static_pointer_cast<ProcessOpaque>(handle.opaque);
        if (!state || state->pid <= 0) {
            handle = WorkerHandle{};
            return true;
        }
        const pid_t pid = state->pid;
        bool reaped = state->exited.load(std::memory_order_acquire);
        if (!reaped) {
            xe_kill_child_tree(pid, false);
            const int64_t deadline = now_ms() + std::max(100, grace_ms);
            std::mutex wait_mu;
            std::condition_variable wait_cv;
            while (now_ms() < deadline) {
                int st = 0;
                const pid_t wr = ::waitpid(pid, &st, WNOHANG);
                if (wr == pid || (wr < 0 && errno == ECHILD)) {
                    reaped = true;
                    break;
                }
                std::unique_lock<std::mutex> lk(wait_mu);
                wait_cv.wait_for(lk, std::chrono::milliseconds(25));
            }
            if (!reaped) {
                xe_kill_child_tree(pid, true);
                int st = 0;
                const pid_t wr = ::waitpid(pid, &st, 0);
                reaped = (wr == pid || (wr < 0 && errno == ECHILD));
            }
        }
        state->exited.store(true, std::memory_order_release);
        if (state->pipe_fd >= 0) {
            ::close(state->pipe_fd);
            state->pipe_fd = -1;
        }
        if (state->log_thread.joinable()) state->log_thread.join();
        handle = WorkerHandle{};
        if (!reaped) {
            error = "failed to confirm worker process exit (pid=" + std::to_string(pid) + ")";
        }
        return reaped;
    }

    bool is_alive(const WorkerHandle& handle) override {
        auto state = std::static_pointer_cast<ProcessOpaque>(handle.opaque);
        if (!state || state->pid <= 0 || state->exited.load(std::memory_order_acquire)) return false;
        int st = 0;
        const pid_t wr = ::waitpid(state->pid, &st, WNOHANG);
        if (wr == 0) return true;
        state->exited.store(true, std::memory_order_release);
        return false;
    }
};

} // namespace

std::unique_ptr<WorkerSpawner> make_process_worker_spawner() {
    return std::make_unique<ProcessWorkerSpawner>();
}

std::string router_usage() {
    return
        "Usage:\n"
        "  xe-serve router --profiles <file.json> [options]\n"
        "  xe-serve serve --profiles <file.json> [options]\n\n"
        "Options:\n"
        "  --profiles <file.json>       Path to profiles catalog JSON (required)\n"
        "  --host <addr>                Listen address (default: 127.0.0.1)\n"
        "  --port <N>                   Listen port (default: 8000)\n"
        "  --api-key <key>              Inference key (overrides XE_API_KEY, then XE_SERVE_API_KEY)\n"
        "  --allow-control              Enable loopback-only /v1/router/* control routes\n"
        "  --control-api-key <key>      Controller key (overrides XE_ROUTER_CONTROL_API_KEY)\n"
        "  --default-model <id>         Override catalog default_model\n"
        "  --max-queue <N>              Override max queued waiting requests (1..4096)\n"
        "  --load-timeout-s <N>         Override worker load timeout seconds (1..3600)\n"
        "  --idle-timeout-s <N>         Override idle worker unload timeout seconds (0=off)\n"
        "  --response-history-mb <N>    Max router Responses store budget in MiB (default: 128, 0=off)\n"
        "  --cors-origin <origin>       Access-Control-Allow-Origin header value\n"
        "  --kernels <dir>              Kernel pack directory forwarded to workers\n";
}

int parse_router_args(int argc, char** argv, RouterServerConfig& out, std::string& error) {
    error.clear();
    bool api_key_flag = false, control_api_key_flag = false;
    auto parse_int = [&](const std::string& s, int lo, int hi, const char* flag, int& dst) -> bool {
        if (s.empty()) { error = std::string("invalid integer for ") + flag; return false; }
        char* end = nullptr;
        const long v = std::strtol(s.c_str(), &end, 10);
        if (!end || *end != '\0' || v < lo || v > hi) {
            error = std::string(flag) + " must be in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]";
            return false;
        }
        dst = static_cast<int>(v);
        return true;
    };

    for (int i = 0; i < argc; ++i) {
        const std::string raw = argv[i];
        std::string a = raw;
        bool has_inline = false;
        std::string inline_val;
        if (raw.rfind("--", 0) == 0) {
            const size_t eq = raw.find('=');
            if (eq != std::string::npos) {
                a = raw.substr(0, eq);
                inline_val = raw.substr(eq + 1);
                has_inline = true;
            }
        }
        auto need_val = [&](const char* flag, std::string& dst) -> bool {
            if (has_inline) {
                dst = inline_val;
                return true;
            }
            if (i + 1 >= argc) {
                error = std::string("missing value for ") + flag;
                return false;
            }
            dst = argv[++i];
            return true;
        };

        std::string v;
        int mb = 0;
        if (!has_inline && (a == "-h" || a == "--help")) return 1;
        else if (a == "--profiles") { if (!need_val("--profiles", out.profiles_path)) return 2; }
        else if (a == "--host") { if (!need_val("--host", out.host)) return 2; }
        else if (a == "--port") { if (!need_val("--port", v) || !parse_int(v, 0, 65535, "--port", out.port)) return 2; }
        else if (a == "--api-key") {
            if (!need_val("--api-key", out.api_key)) return 2;
            api_key_flag = true;
        } else if (a == "--control-api-key") {
            if (!need_val("--control-api-key", out.control_api_key)) return 2;
            control_api_key_flag = true;
        }
        else if (!has_inline && a == "--allow-control") { out.allow_control = true; }
        else if (a == "--default-model") { if (!need_val("--default-model", out.default_model_override)) return 2; }
        else if (a == "--max-queue") { if (!need_val("--max-queue", v) || !parse_int(v, 1, 4096, "--max-queue", out.max_queue_override)) return 2; }
        else if (a == "--load-timeout-s") { if (!need_val("--load-timeout-s", v) || !parse_int(v, 1, 3600, "--load-timeout-s", out.load_timeout_s_override)) return 2; }
        else if (a == "--idle-timeout-s") { if (!need_val("--idle-timeout-s", v) || !parse_int(v, 0, 86400 * 30, "--idle-timeout-s", out.idle_timeout_s_override)) return 2; }
        else if (a == "--response-history-mb") {
            if (!need_val("--response-history-mb", v) || !parse_int(v, 0, 1048576, "--response-history-mb", mb)) return 2;
            out.max_stored_response_bytes = static_cast<size_t>(mb) * (1024ULL * 1024ULL);
        }
        else if (a == "--cors-origin") { if (!need_val("--cors-origin", out.cors_origin)) return 2; }
        else if (a == "--kernels") { if (!need_val("--kernels", out.kernels_dir)) return 2; }
        else if (!has_inline && a == "--serve") { /* accepted no-op when invoked via `xe-serve serve --profiles` */ }
        else {
            error = "unknown router CLI flag: " + raw;
            return 2;
        }
    }
    try {
        resolve_api_key(out.api_key, api_key_flag, ApiKeyRole::Inference);
        resolve_api_key(out.control_api_key, control_api_key_flag, ApiKeyRole::RouterControl);
    } catch (const std::runtime_error& e) {
        error = e.what();
        return 2;
    }
    if (out.profiles_path.empty()) {
        error = "missing required --profiles <file.json>";
        return 2;
    }
    return 0;
}

// ---- RouterServer -------------------------------------------------------------------------------

namespace {

// RAII ownership guard for per-device transition serialization. Prevents circular waits when
// multiple competing profiles target overlapping GPU indices concurrently (Issue #525).
struct DeviceTransitionGuard {
    std::mutex& mu;
    std::condition_variable& cv;
    std::unordered_map<int, std::string>& owners;
    std::vector<int> devices;
    std::string owner;
    bool active = false;

    DeviceTransitionGuard(std::mutex& m,
                          std::condition_variable& c,
                          std::unordered_map<int, std::string>& o)
        : mu(m), cv(c), owners(o) {}

    void claim_locked(const std::vector<int>& devs, const std::string& id) {
        devices = devs;
        owner = id;
        for (int d : devices) owners[d] = owner;
        active = true;
    }

    void release_locked() {
        if (!active) return;
        for (int d : devices) {
            auto it = owners.find(d);
            if (it != owners.end() && it->second == owner) owners.erase(it);
        }
        active = false;
    }

    void release() {
        if (!active) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            release_locked();
        }
        cv.notify_all();
    }

    ~DeviceTransitionGuard() { release(); }
};

} // namespace

void RouterServer::apply_cli_overrides_locked() {
    if (!cfg_.default_model_override.empty()) catalog_.default_model = cfg_.default_model_override;
    if (cfg_.max_queue_override > 0) catalog_.max_queue = cfg_.max_queue_override;
    if (cfg_.load_timeout_s_override > 0) catalog_.load_timeout_s = cfg_.load_timeout_s_override;
    if (cfg_.idle_timeout_s_override >= 0) catalog_.idle_timeout_s = cfg_.idle_timeout_s_override;
}

bool RouterServer::validate_catalog_profiles(const RouterCatalog& cat, std::string& err_out) const {
    for (const auto& p : cat.profiles) {
        if (p.is_alias()) continue;
        if (!spawner_->validate_profile(p, cfg_, err_out)) {
            return false;
        }
    }
    return true;
}

bool RouterServer::devices_transition_busy_locked(const std::vector<int>& devs,
                                                  const std::string& self_id) const {
    for (int d : devs) {
        auto oit = device_transition_owner_.find(d);
        if (oit != device_transition_owner_.end()) {
            return true;
        }
    }
    for (const auto& [id, slot] : workers_) {
        if (id == self_id) continue;
        if ((slot.phase == WorkerPhase::Starting || slot.phase == WorkerPhase::Draining) &&
            devices_overlap(devs, slot.spec.devices)) {
            return true;
        }
    }
    return false;
}

RouterServer::RouterServer(RouterServerConfig cfg,
                           RouterCatalog initial_catalog,
                           std::unique_ptr<WorkerSpawner> spawner)
    : cfg_(std::move(cfg)),
      spawner_(spawner ? std::move(spawner) : make_process_worker_spawner()),
      responses_(cfg_.max_stored_responses, cfg_.response_ttl_s, cfg_.max_stored_response_bytes),
      created_epoch_s_(std::chrono::duration_cast<std::chrono::seconds>(
                           std::chrono::system_clock::now().time_since_epoch()).count()),
      catalog_(std::move(initial_catalog)) {
    apply_cli_overrides_locked();
    for (const auto& p : catalog_.profiles) {
        if (!p.is_alias()) {
            WorkerSlot slot;
            slot.canonical_id = p.id;
            slot.spec = p;
            slot.catalog_revision = catalog_.revision;
            workers_[p.id] = std::move(slot);
        }
    }
}

RouterServer::~RouterServer() {
    stop();
}

bool RouterServer::start(std::string& error) {
    if (running_.load(std::memory_order_acquire)) return true;
    stop_flag_.store(false, std::memory_order_release);

    {
        RouterCatalog initial_copy;
        {
            std::lock_guard<std::mutex> lk(mu_);
            initial_copy = catalog_;
        }
        if (!validate_catalog_profiles(initial_copy, error)) {
            return false;
        }
    }
#if defined(_WIN32)
    xe_winsock_ensure();
#endif

    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    addrinfo* res = nullptr;
    const std::string port_s = std::to_string(cfg_.port);
    const int gai = ::getaddrinfo(cfg_.host.c_str(), port_s.c_str(), &hints, &res);
    if (gai != 0 || !res) {
        error = std::string("getaddrinfo failed for ") + cfg_.host + ":" + port_s;
        return false;
    }

    int fd = -1;
    for (addrinfo* p = res; p; p = p->ai_next) {
        fd = ::socket(p->ai_family, p->ai_socktype | SOCK_CLOEXEC, p->ai_protocol);
        if (fd < 0) continue;
        int one = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (::bind(fd, p->ai_addr, p->ai_addrlen) == 0 && ::listen(fd, 128) == 0) {
            sockaddr_storage ss{};
            socklen_t slen = sizeof(ss);
            if (::getsockname(fd, reinterpret_cast<sockaddr*>(&ss), &slen) == 0) {
                if (ss.ss_family == AF_INET) {
                    bound_port_.store(ntohs(reinterpret_cast<sockaddr_in*>(&ss)->sin_port),
                                      std::memory_order_release);
                } else if (ss.ss_family == AF_INET6) {
                    bound_port_.store(ntohs(reinterpret_cast<sockaddr_in6*>(&ss)->sin6_port),
                                      std::memory_order_release);
                }
            }
            break;
        }
        xe_close_socket(fd);
        fd = -1;
    }
    ::freeaddrinfo(res);
    if (fd < 0) {
        error = "failed to bind/listen on " + cfg_.host + ":" + port_s;
        return false;
    }

    listen_fd_.store(fd, std::memory_order_release);
    running_.store(true, std::memory_order_release);
    preload_configured_profiles();
    accept_thread_ = std::thread(&RouterServer::accept_loop, this);
    reaper_thread_ = std::thread(&RouterServer::reaper_loop, this);
    return true;
}

void RouterServer::preload_configured_profiles() {
    std::vector<ProfileSpec> to_preload;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& p : catalog_.profiles) {
            if (!p.is_alias() && p.preload) to_preload.push_back(p);
        }
    }
    if (to_preload.size() <= 1) {
        for (const auto& p : to_preload) {
            int status = 200;
            std::string err;
            activate_canonical(p.id, status, err);
        }
        return;
    }
    // Load disjoint-GPU preloads in parallel waves so multi-GPU rigs boot at 1x load time.
    // Keep `claimed_devices` sorted because `devices_overlap()` uses sorted two-pointer merge.
    std::vector<bool> done(to_preload.size(), false);
    for (;;) {
        std::vector<std::string> wave;
        std::vector<int> claimed_devices;
        for (size_t i = 0; i < to_preload.size(); ++i) {
            if (done[i]) continue;
            if (!devices_overlap(claimed_devices, to_preload[i].devices)) {
                done[i] = true;
                wave.push_back(to_preload[i].id);
                claimed_devices.insert(claimed_devices.end(),
                                       to_preload[i].devices.begin(), to_preload[i].devices.end());
                std::sort(claimed_devices.begin(), claimed_devices.end());
                claimed_devices.erase(std::unique(claimed_devices.begin(), claimed_devices.end()),
                                      claimed_devices.end());
            }
        }
        if (wave.empty()) break;
        if (wave.size() == 1) {
            int status = 200;
            std::string err;
            activate_canonical(wave[0], status, err);
        } else {
            std::vector<std::thread> threads;
            threads.reserve(wave.size());
            for (const auto& id : wave) {
                threads.emplace_back([this, id]() {
                    int status = 200;
                    std::string err;
                    activate_canonical(id, status, err);
                });
            }
            for (auto& t : threads) {
                if (t.joinable()) t.join();
            }
        }
    }
}

void RouterServer::wait() {
    if (accept_thread_.joinable()) accept_thread_.join();
}

void RouterServer::request_stop_signal_safe() noexcept {
    stop_flag_.store(true, std::memory_order_release);
    const int fd = listen_fd_.load(std::memory_order_acquire);
    if (fd >= 0) {
        ::shutdown(fd, SHUT_RDWR);
    }
}

void RouterServer::request_stop() {
    request_stop_signal_safe();
    cv_.notify_all();
}

void RouterServer::stop() {
    request_stop();
    if (accept_thread_.joinable()) accept_thread_.join();
    if (reaper_thread_.joinable()) reaper_thread_.join();
    const int fd = listen_fd_.exchange(-1, std::memory_order_acq_rel);
    if (fd >= 0) {
        xe_close_socket(fd);
    }
    {
        std::unique_lock<std::mutex> lk(conn_mu_);
        conn_cv_.wait(lk, [&] { return active_connections_ == 0; });
    }
    stop_all_workers();
    running_.store(false, std::memory_order_release);
}

void RouterServer::accept_loop() {
    while (!stop_flag_.load(std::memory_order_acquire)) {
        const int lfd = listen_fd_.load(std::memory_order_acquire);
        if (lfd < 0) break;
        pollfd p{lfd, POLLIN, 0};
        const int pr = ::poll(&p, 1, 200);
        if (pr <= 0) continue;
        sockaddr_storage ss{};
        socklen_t slen = sizeof(ss);
        const int cfd = ::accept4(lfd, reinterpret_cast<sockaddr*>(&ss), &slen, SOCK_CLOEXEC);
        if (cfd < 0) continue;
        int one = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

        char hostbuf[INET6_ADDRSTRLEN] = {};
        if (ss.ss_family == AF_INET) {
            ::inet_ntop(AF_INET, &reinterpret_cast<sockaddr_in*>(&ss)->sin_addr, hostbuf, sizeof(hostbuf));
        } else if (ss.ss_family == AF_INET6) {
            ::inet_ntop(AF_INET6, &reinterpret_cast<sockaddr_in6*>(&ss)->sin6_addr, hostbuf, sizeof(hostbuf));
        }
        std::string peer(hostbuf);

        {
            std::lock_guard<std::mutex> lk(conn_mu_);
            ++active_connections_;
        }
        std::thread([this, cfd, peer = std::move(peer)]() mutable {
            handle_client(cfd, std::move(peer));
            xe_close_socket(cfd);
            std::lock_guard<std::mutex> lk(conn_mu_);
            --active_connections_;
            conn_cv_.notify_all();
        }).detach();
    }
}

bool RouterServer::should_reap_locked(const WorkerSlot& slot, int64_t now) const {
    if (slot.phase != WorkerPhase::Ready || slot.active_requests != 0) return false;
    if (slot.removed || slot.stale_spec) return true;
    const int idle = slot.spec.idle_timeout_s >= 0 ? slot.spec.idle_timeout_s : catalog_.idle_timeout_s;
    return idle > 0 && slot.last_used_ms > 0 &&
           now - slot.last_used_ms >= static_cast<int64_t>(idle) * 1000;
}

void RouterServer::reaper_loop() {
    std::unique_lock<std::mutex> lk(mu_);
    while (!stop_flag_.load(std::memory_order_acquire)) {
        cv_.wait_for(lk, std::chrono::milliseconds(500),
                     [&] { return stop_flag_.load(std::memory_order_acquire); });
        if (stop_flag_.load(std::memory_order_acquire)) break;

        const int64_t now = now_ms();
        std::vector<std::pair<std::string, uint64_t>> to_unload;
        std::vector<std::string> to_erase;
        for (auto& [id, slot] : workers_) {
            if (slot.removed && slot.active_requests == 0 &&
                (slot.phase == WorkerPhase::Stopped || slot.phase == WorkerPhase::Error)) {
                to_erase.push_back(id);
                continue;
            }
            if (slot.phase != WorkerPhase::Ready) continue;
            if (!spawner_->is_alive(slot.handle)) {
                slot.phase = WorkerPhase::Error;
                slot.last_error = "worker exited unexpectedly";
                last_transition_error_ = slot.last_error;
                if (slot.removed && slot.active_requests == 0) to_erase.push_back(id);
                continue;
            }
            if (should_reap_locked(slot, now))
                to_unload.emplace_back(id, slot.handle.generation);
        }
        for (const auto& id : to_erase) workers_.erase(id);
        lk.unlock();
        for (const auto& [id, generation] : to_unload) {
            int st = 200;
            std::string err;
            unload_canonical(id, st, err, generation, true);
        }
        lk.lock();
    }
}

bool RouterServer::stop_conflicting_workers(const ProfileSpec& target,
                                            int client_fd,
                                            int64_t deadline_ms,
                                            std::string& err_out,
                                            bool& client_cancelled_out) {
    client_cancelled_out = false;
    // Caller holds `DeviceTransitionGuard` for `target.devices`, so no other profile can enter
    // `Starting` on any overlapping GPU. Collect overlapping `Ready` workers in LRU order and
    // drain active streams before stopping each one.
    for (;;) {
        std::string victim_id;
        int64_t oldest_used = INT64_MAX;
        WorkerHandle handle_to_stop;
        bool need_wait = false;

        {
            std::unique_lock<std::mutex> lk(mu_);
            for (auto& [id, slot] : workers_) {
                if (id == target.id) continue;
                if (slot.phase == WorkerPhase::Stopped || slot.phase == WorkerPhase::Error) continue;
                if (!devices_overlap(target.devices, slot.spec.devices)) continue;
                if (slot.phase == WorkerPhase::Starting || slot.phase == WorkerPhase::Draining) {
                    need_wait = true;
                    break;
                }
                if (slot.last_used_ms < oldest_used) {
                    oldest_used = slot.last_used_ms;
                    victim_id = id;
                }
            }
            if (need_wait) {
                cv_.wait_for(lk, std::chrono::milliseconds(kWaitPollSliceMs));
                if (stop_flag_.load(std::memory_order_acquire)) {
                    err_out = "router stopping during device release";
                    return false;
                }
                if (client_fd >= 0 && client_disconnected(client_fd)) {
                    client_cancelled_out = true;
                    err_out = "client disconnected while waiting for device release";
                    return false;
                }
                if (now_ms() >= deadline_ms) {
                    err_out = "timed out waiting for overlapping worker transition to finish";
                    return false;
                }
                continue;
            }
            if (victim_id.empty()) return true;

            auto& victim = workers_.at(victim_id);
            victim.phase = WorkerPhase::Draining;
            while (true) {
                auto vit = workers_.find(victim_id);
                if (vit == workers_.end() || vit->second.active_requests == 0) break;
                if (stop_flag_.load(std::memory_order_acquire)) {
                    err_out = "router stopping while draining conflicting worker";
                    return false;
                }
                if (client_fd >= 0 && client_disconnected(client_fd)) {
                    if (!vit->second.removed && !vit->second.stale_spec &&
                        vit->second.phase == WorkerPhase::Draining) {
                        vit->second.phase = WorkerPhase::Ready;
                    }
                    cv_.notify_all();
                    client_cancelled_out = true;
                    err_out = "client disconnected while draining conflicting worker";
                    return false;
                }
                if (now_ms() >= deadline_ms) {
                    if (!vit->second.removed && !vit->second.stale_spec &&
                        vit->second.phase == WorkerPhase::Draining) {
                        vit->second.phase = WorkerPhase::Ready;
                    }
                    cv_.notify_all();
                    err_out = "timed out waiting for active requests on '" + victim_id + "' to drain";
                    return false;
                }
                cv_.wait_for(lk, std::chrono::milliseconds(kWaitPollSliceMs));
            }
            auto vit = workers_.find(victim_id);
            if (vit == workers_.end()) continue;
            handle_to_stop = std::move(vit->second.handle);
            vit->second.handle = WorkerHandle{};
        }

        std::string stop_err;
        const bool ok = spawner_->stop(handle_to_stop, cfg_.stop_grace_ms, stop_err);
        if (ok) {
            evictions_total_.fetch_add(1, std::memory_order_relaxed);
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = workers_.find(victim_id);
            if (it != workers_.end()) {
                it->second.phase = ok ? WorkerPhase::Stopped : WorkerPhase::Error;
                it->second.last_error = ok ? std::string{} : stop_err;
                it->second.stale_spec = false;
                if (ok && it->second.removed && it->second.active_requests == 0) {
                    workers_.erase(it);
                }
            }
            if (!ok) last_transition_error_ = stop_err;
        }
        cv_.notify_all();
        if (!ok) {
            err_out = "device release unconfirmed for '" + victim_id + "': " + stop_err;
            return false;
        }
    }
}

void RouterServer::stop_all_workers() {
    std::vector<std::pair<std::string, WorkerHandle>> to_stop;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& [id, slot] : workers_) {
            if (slot.handle.port != 0 || slot.handle.pid != 0 || slot.handle.opaque) {
                to_stop.emplace_back(id, std::move(slot.handle));
                slot.handle = WorkerHandle{};
            }
            slot.phase = WorkerPhase::Stopped;
        }
        device_transition_owner_.clear();
    }
    for (auto& [id, handle] : to_stop) {
        (void)id;
        std::string err;
        spawner_->stop(handle, cfg_.stop_grace_ms, err);
    }
}

bool RouterServer::acquire_worker(const std::string& canonical_id,
                                  int client_fd,
                                  bool allow_lazy_load,
                                  int& http_status_out,
                                  std::string& error_code_out,
                                  std::string& error_msg_out,
                                  WorkerHandle& handle_out,
                                  uint64_t& revision_out) {
    bool queued = false;
    struct QueueGuard {
        RouterServer* self;
        bool* flag;
        ~QueueGuard() {
            if (*flag) {
                std::lock_guard<std::mutex> lk(self->mu_);
                --self->waiting_requests_;
                self->cv_.notify_all();
            }
        }
    } qguard{this, &queued};

    const int64_t enter_ms = now_ms();
    int64_t deadline_ms = 0;
    uint64_t waited_epoch = 0;

    for (;;) {
        ProfileSpec spec_copy;
        bool need_validate = false;
        bool should_stop_stale = false;
        WorkerHandle stale_handle;
        DeviceTransitionGuard dev_guard{mu_, cv_, device_transition_owner_};

        {
            std::unique_lock<std::mutex> lk(mu_);
            if (deadline_ms == 0) {
                deadline_ms = enter_ms + static_cast<int64_t>(std::max(1, catalog_.load_timeout_s)) * 1000;
            }
            auto it = workers_.find(canonical_id);
            if (it == workers_.end() || it->second.removed) {
                http_status_out = 404;
                error_code_out = "model_not_found";
                error_msg_out = "unknown model profile '" + canonical_id + "'";
                return false;
            }
            auto& slot = it->second;

            // Detect dead worker before routing.
            if (slot.phase == WorkerPhase::Ready && !spawner_->is_alive(slot.handle)) {
                slot.phase = WorkerPhase::Stopped;
                slot.handle = WorkerHandle{};
                slot.stale_spec = false;
                slot.last_error = "worker crashed; restarting on demand";
            }

            if (slot.phase == WorkerPhase::Ready && !slot.stale_spec) {
                ++slot.active_requests;
                slot.last_used_ms = now_ms();
                handle_out = slot.handle;
                revision_out = slot.catalog_revision;
                return true;
            }

            // Single-flight failure sharing: if we joined an in-flight start attempt that just
            // failed, return the shared failure immediately instead of stampeding retries.
            if (waited_epoch != 0 && slot.attempt_epoch == waited_epoch &&
                slot.phase == WorkerPhase::Error) {
                http_status_out = 503;
                error_code_out = "worker_load_failed";
                error_msg_out = "failed to load profile '" + canonical_id + "': " + slot.last_error;
                return false;
            }

            auto ensure_queued = [&]() -> bool {
                if (queued) return true;
                if (waiting_requests_ >= catalog_.max_queue) {
                    http_status_out = 429;
                    error_code_out = "queue_full";
                    error_msg_out = "router load queue is full (max_queue=" +
                                    std::to_string(catalog_.max_queue) + ")";
                    return false;
                }
                ++waiting_requests_;
                queued = true;
                return true;
            };

            auto wait_one_slice = [&](const char* wait_ctx) -> bool {
                cv_.wait_for(lk, std::chrono::milliseconds(kWaitPollSliceMs));
                if (stop_flag_.load(std::memory_order_acquire)) {
                    http_status_out = 503;
                    error_code_out = "router_stopping";
                    error_msg_out = "router is shutting down";
                    return false;
                }
                if (client_disconnected(client_fd)) {
                    http_status_out = 499;
                    error_code_out = "client_disconnected";
                    error_msg_out = std::string("client disconnected while ") + wait_ctx;
                    return false;
                }
                if (now_ms() >= deadline_ms) {
                    http_status_out = 503;
                    error_code_out = "load_timeout";
                    error_msg_out = std::string("timed out while ") + wait_ctx + " for profile '" +
                                    canonical_id + "'";
                    return false;
                }
                return true;
            };

            if (slot.phase == WorkerPhase::Ready && slot.stale_spec) {
                if (!ensure_queued()) return false;
                if (slot.active_requests > 0 ||
                    devices_transition_busy_locked(slot.spec.devices, canonical_id)) {
                    if (!wait_one_slice("waiting for stale worker reload")) return false;
                    continue;
                }
                dev_guard.claim_locked(slot.spec.devices, canonical_id);
                slot.phase = WorkerPhase::Draining;
                stale_handle = std::move(slot.handle);
                slot.handle = WorkerHandle{};
                should_stop_stale = true;
            } else {
                if (!allow_lazy_load) {
                    http_status_out = 409;
                    error_code_out = "model_not_active";
                    error_msg_out = "profile '" + canonical_id + "' is not loaded (activation=explicit)";
                    return false;
                }
                if (!ensure_queued()) return false;

                if (slot.phase == WorkerPhase::Starting || slot.phase == WorkerPhase::Draining) {
                    if (slot.phase == WorkerPhase::Starting && waited_epoch == 0) {
                        waited_epoch = slot.attempt_epoch;
                    }
                    if (!wait_one_slice("waiting for worker startup")) return false;
                    continue;
                }

                // Serialize transitions across overlapping GPUs BEFORE entering `Starting`
                // so two competing targets on the same GPU can never mutually deadlock.
                if (devices_transition_busy_locked(slot.spec.devices, canonical_id)) {
                    if (!wait_one_slice("waiting for overlapping GPU transition")) return false;
                    continue;
                }

                spec_copy = slot.spec;
                need_validate = true;
            }
        }

        if (should_stop_stale) {
            std::string stop_err;
            const bool ok = spawner_->stop(stale_handle, cfg_.stop_grace_ms, stop_err);
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (auto it = workers_.find(canonical_id); it != workers_.end()) {
                    it->second.phase = ok ? WorkerPhase::Stopped : WorkerPhase::Error;
                    it->second.stale_spec = false;
                    it->second.last_error = ok ? std::string{} : stop_err;
                }
                if (!ok) last_transition_error_ = stop_err;
                dev_guard.release_locked();
            }
            cv_.notify_all();
            if (!ok) {
                http_status_out = 503;
                error_code_out = "device_release_unconfirmed";
                error_msg_out = "failed to stop stale worker for '" + canonical_id + "': " + stop_err;
                return false;
            }
            continue;
        }

        if (need_validate) {
            // Pre-eviction validation: broken model paths or bad flags fail BEFORE evicting any
            // healthy worker on overlapping GPUs.
            std::string val_err;
            if (!spawner_->validate_profile(spec_copy, cfg_, val_err)) {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (auto it = workers_.find(canonical_id); it != workers_.end()) {
                        it->second.last_error = val_err;
                    }
                    last_transition_error_ = val_err;
                }
                http_status_out = 503;
                error_code_out = "profile_invalid";
                error_msg_out = val_err;
                return false;
            }

            // Re-lock and atomically claim device transition ownership + single-flight startup.
            bool claimed = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                auto it = workers_.find(canonical_id);
                if (it == workers_.end() || it->second.removed) {
                    http_status_out = 404;
                    error_code_out = "model_not_found";
                    error_msg_out = "unknown model profile '" + canonical_id + "'";
                    return false;
                }
                auto& slot = it->second;
                if (slot.phase == WorkerPhase::Ready && !slot.stale_spec &&
                    spawner_->is_alive(slot.handle)) {
                    ++slot.active_requests;
                    slot.last_used_ms = now_ms();
                    handle_out = slot.handle;
                    revision_out = slot.catalog_revision;
                    return true;
                }
                if (!profile_worker_plan_equal(slot.spec, spec_copy) ||
                    slot.phase == WorkerPhase::Starting || slot.phase == WorkerPhase::Draining ||
                    (slot.phase == WorkerPhase::Ready && slot.stale_spec) ||
                    devices_transition_busy_locked(slot.spec.devices, canonical_id)) {
                    // State changed while validating; re-loop cleanly.
                    claimed = false;
                } else {
                    dev_guard.claim_locked(slot.spec.devices, canonical_id);
                    slot.phase = WorkerPhase::Starting;
                    ++slot.attempt_epoch;
                    slot.stale_spec = false;
                    slot.last_error.clear();
                    spec_copy = slot.spec;
                    claimed = true;
                }
            }
            if (!claimed) continue;

            std::string evict_err;
            bool client_cancelled = false;
            if (!stop_conflicting_workers(spec_copy, client_fd, deadline_ms, evict_err, client_cancelled)) {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (auto it = workers_.find(canonical_id); it != workers_.end()) {
                        if (client_cancelled) {
                            it->second.phase = WorkerPhase::Stopped;
                        } else {
                            it->second.phase = WorkerPhase::Error;
                            it->second.last_error = evict_err;
                            last_transition_error_ = evict_err;
                        }
                    }
                    dev_guard.release_locked();
                }
                cv_.notify_all();
                if (client_cancelled) {
                    http_status_out = 499;
                    error_code_out = "client_disconnected";
                    error_msg_out = evict_err;
                } else {
                    http_status_out = 503;
                    error_code_out = (evict_err.find("timed out") != std::string::npos)
                                         ? "load_timeout"
                                         : "device_release_unconfirmed";
                    error_msg_out = evict_err;
                }
                return false;
            }

            const int rem_ms = static_cast<int>(std::max<int64_t>(500, deadline_ms - now_ms()));
            worker_starts_total_.fetch_add(1, std::memory_order_relaxed);
            WorkerHandle started;
            std::string start_err;
            const bool ok = spawner_->start(spec_copy, cfg_, rem_ms, stop_flag_, started, start_err);

            bool stop_orphan = false;
            bool retry_stale = false;
            bool removed_while_starting = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                auto it = workers_.find(canonical_id);
                if (!ok) {
                    worker_start_failures_total_.fetch_add(1, std::memory_order_relaxed);
                    if (it != workers_.end()) {
                        it->second.phase = WorkerPhase::Error;
                        it->second.last_error = start_err;
                    }
                    last_transition_error_ = start_err;
                    dev_guard.release_locked();
                } else if (stop_flag_.load(std::memory_order_acquire) ||
                           it == workers_.end() || it->second.removed) {
                    if (it != workers_.end()) {
                        it->second.phase = WorkerPhase::Stopped;
                        if (it->second.removed && it->second.active_requests == 0) {
                            workers_.erase(it);
                        }
                    }
                    stop_orphan = true;
                    removed_while_starting = !stop_flag_.load(std::memory_order_acquire);
                    dev_guard.release_locked();
                } else if (it->second.stale_spec) {
                    it->second.phase = WorkerPhase::Stopped;
                    it->second.stale_spec = false;
                    stop_orphan = true;
                    retry_stale = true;
                    dev_guard.release_locked();
                } else {
                    started.generation = next_generation_++;
                    it->second.handle = std::move(started);
                    it->second.phase = WorkerPhase::Ready;
                    it->second.ready_since_ms = it->second.last_used_ms = now_ms();
                    it->second.last_error.clear();
                    // Acquire immediately under the same lock so a competing profile on the same
                    // GPU cannot evict this worker before the triggering request runs.
                    ++it->second.active_requests;
                    handle_out = it->second.handle;
                    revision_out = it->second.catalog_revision;
                    dev_guard.release_locked();
                    cv_.notify_all();
                    return true;
                }
            }
            if (stop_orphan) {
                std::string orphan_err;
                spawner_->stop(started, cfg_.stop_grace_ms, orphan_err);
            }
            cv_.notify_all();
            if (retry_stale) {
                continue;
            }
            if (stop_orphan) {
                http_status_out = removed_while_starting ? 404 : 503;
                error_code_out = removed_while_starting ? "model_not_found" : "router_stopping";
                error_msg_out = removed_while_starting
                                    ? ("profile '" + canonical_id + "' was removed during startup")
                                    : "router is shutting down";
                return false;
            }
            http_status_out = 503;
            error_code_out = "worker_load_failed";
            error_msg_out = "failed to load profile '" + canonical_id + "': " + start_err;
            return false;
        }
    }
}

void RouterServer::release_worker(const std::string& canonical_id, RequestKind kind) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = workers_.find(canonical_id);
        if (it != workers_.end() && it->second.active_requests > 0) {
            --it->second.active_requests;
#if defined(XE_SERVE_REALTIME)
            if (kind == RequestKind::Realtime) --it->second.realtime_connections;
#endif
            if (kind != RequestKind::Probe) it->second.last_used_ms = now_ms();
        }
    }
    cv_.notify_all();
}

bool RouterServer::activate_canonical(const std::string& canonical_id, int& http_status_out, std::string& err_out) {
    ProfileSpec spec_copy;
    int load_timeout_s = 180;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = workers_.find(canonical_id);
        if (it == workers_.end() || it->second.removed) {
            http_status_out = 404;
            err_out = "unknown profile '" + canonical_id + "'";
            return false;
        }
        if (it->second.phase == WorkerPhase::Ready && !it->second.stale_spec &&
            spawner_->is_alive(it->second.handle)) {
            http_status_out = 200;
            return true; // Idempotent.
        }
        if (it->second.phase == WorkerPhase::Starting || it->second.phase == WorkerPhase::Draining) {
            http_status_out = 409;
            err_out = "profile '" + canonical_id + "' already transitioning";
            return false;
        }
        if (devices_transition_busy_locked(it->second.spec.devices, canonical_id)) {
            http_status_out = 409;
            err_out = "overlapping GPU device(s) have a competing transition";
            return false;
        }
        spec_copy = it->second.spec;
        load_timeout_s = catalog_.load_timeout_s;
    }

    // Validate before claiming or evicting any healthy worker.
    if (!spawner_->validate_profile(spec_copy, cfg_, err_out)) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (auto it = workers_.find(canonical_id); it != workers_.end()) {
                it->second.last_error = err_out;
            }
            last_transition_error_ = err_out;
        }
        http_status_out = 400;
        return false;
    }

    WorkerHandle stale_to_stop;
    bool had_stale = false;
    DeviceTransitionGuard dev_guard{mu_, cv_, device_transition_owner_};
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = workers_.find(canonical_id);
        if (it == workers_.end() || it->second.removed) {
            http_status_out = 404;
            err_out = "unknown profile '" + canonical_id + "'";
            return false;
        }
        if (it->second.phase == WorkerPhase::Ready && !it->second.stale_spec &&
            spawner_->is_alive(it->second.handle)) {
            http_status_out = 200;
            return true;
        }
        if (it->second.phase == WorkerPhase::Starting || it->second.phase == WorkerPhase::Draining) {
            http_status_out = 409;
            err_out = "profile '" + canonical_id + "' already transitioning";
            return false;
        }
        if (devices_transition_busy_locked(it->second.spec.devices, canonical_id)) {
            http_status_out = 409;
            err_out = "overlapping GPU device(s) have a competing transition";
            return false;
        }
        if (!profile_worker_plan_equal(it->second.spec, spec_copy)) {
            http_status_out = 409;
            err_out = "profile '" + canonical_id + "' changed during validation; retry activate";
            return false;
        }
        if (it->second.phase == WorkerPhase::Ready && it->second.stale_spec) {
            if (it->second.active_requests > 0) {
                http_status_out = 409;
                err_out = "profile '" + canonical_id + "' has active requests on stale worker";
                return false;
            }
            stale_to_stop = std::move(it->second.handle);
            it->second.handle = WorkerHandle{};
            had_stale = true;
        }
        dev_guard.claim_locked(it->second.spec.devices, canonical_id);
        it->second.phase = WorkerPhase::Starting;
        ++it->second.attempt_epoch;
        it->second.stale_spec = false;
        it->second.last_error.clear();
        spec_copy = it->second.spec;
        load_timeout_s = catalog_.load_timeout_s;
    }

    const int64_t deadline_ms = now_ms() + static_cast<int64_t>(std::max(1, load_timeout_s)) * 1000;
    if (had_stale) {
        std::string stop_err;
        if (!spawner_->stop(stale_to_stop, cfg_.stop_grace_ms, stop_err)) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (auto it = workers_.find(canonical_id); it != workers_.end()) {
                    it->second.phase = WorkerPhase::Error;
                    it->second.last_error = stop_err;
                }
                last_transition_error_ = stop_err;
                dev_guard.release_locked();
            }
            cv_.notify_all();
            http_status_out = 503;
            err_out = "failed to stop stale worker for '" + canonical_id + "': " + stop_err;
            return false;
        }
    }

    bool client_cancelled = false;
    if (!stop_conflicting_workers(spec_copy, -1, deadline_ms, err_out, client_cancelled)) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (auto it = workers_.find(canonical_id); it != workers_.end()) {
                it->second.phase = WorkerPhase::Error;
                it->second.last_error = err_out;
            }
            last_transition_error_ = err_out;
            dev_guard.release_locked();
        }
        cv_.notify_all();
        http_status_out = 503;
        return false;
    }

    const int rem_ms = static_cast<int>(std::max<int64_t>(500, deadline_ms - now_ms()));
    worker_starts_total_.fetch_add(1, std::memory_order_relaxed);
    WorkerHandle started;
    const bool ok = spawner_->start(spec_copy, cfg_, rem_ms, stop_flag_, started, err_out);
    bool stop_orphan = false;
    bool stale_or_removed = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = workers_.find(canonical_id);
        if (!ok) {
            worker_start_failures_total_.fetch_add(1, std::memory_order_relaxed);
            if (it != workers_.end()) {
                it->second.phase = WorkerPhase::Error;
                it->second.last_error = err_out;
            }
            last_transition_error_ = err_out;
        } else if (stop_flag_.load(std::memory_order_acquire) ||
                   it == workers_.end() || it->second.removed || it->second.stale_spec) {
            if (it != workers_.end()) {
                it->second.phase = WorkerPhase::Stopped;
                it->second.stale_spec = false;
                if (it->second.removed && it->second.active_requests == 0) {
                    workers_.erase(it);
                }
            }
            stop_orphan = true;
            stale_or_removed = !stop_flag_.load(std::memory_order_acquire);
        } else {
            started.generation = next_generation_++;
            it->second.handle = std::move(started);
            it->second.phase = WorkerPhase::Ready;
            it->second.ready_since_ms = it->second.last_used_ms = now_ms();
            it->second.last_error.clear();
        }
        dev_guard.release_locked();
    }
    if (stop_orphan) {
        std::string orphan_err;
        spawner_->stop(started, cfg_.stop_grace_ms, orphan_err);
    }
    cv_.notify_all();
    if (stop_orphan) {
        http_status_out = stale_or_removed ? 409 : 503;
        err_out = stale_or_removed
                      ? ("profile '" + canonical_id + "' was updated or removed during activation")
                      : "router is shutting down";
        return false;
    }
    http_status_out = ok ? 200 : 503;
    return ok;
}

bool RouterServer::unload_canonical(const std::string& canonical_id, int& http_status_out, std::string& err_out,
                                    uint64_t if_generation, bool automatic) {
    WorkerHandle handle_to_stop;
    DeviceTransitionGuard dev_guard{mu_, cv_, device_transition_owner_};
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = workers_.find(canonical_id);
        if (it == workers_.end()) {
            http_status_out = 404;
            err_out = "unknown profile '" + canonical_id + "'";
            return false;
        }
        // The controller, reaper and catalog reload all release the mutex
        // between observing a worker and unloading it. Recheck under the same
        // lock that claims the device, before changing any worker state.
        if (if_generation && it->second.handle.generation != if_generation) {
            http_status_out = 409;
            err_out = "worker generation changed";
            return false;
        }
        if (automatic && !should_reap_locked(it->second, now_ms())) {
            http_status_out = 409;
            err_out = "worker is no longer eligible for automatic unload";
            return false;
        }
        if (it->second.phase == WorkerPhase::Stopped) {
            it->second.stale_spec = false;
            if (it->second.removed && it->second.active_requests == 0) {
                workers_.erase(it);
            }
            http_status_out = 200;
            return true; // Idempotent.
        }
        if (it->second.phase == WorkerPhase::Starting || it->second.phase == WorkerPhase::Draining ||
            devices_transition_busy_locked(it->second.spec.devices, canonical_id)) {
            http_status_out = 409;
            err_out = "profile '" + canonical_id + "' has a competing transition";
            return false;
        }
        if (it->second.active_requests > 0) {
            http_status_out = 409;
            err_out = "profile '" + canonical_id + "' has " +
                      std::to_string(it->second.active_requests) + " active request(s)";
            return false;
        }
        dev_guard.claim_locked(it->second.spec.devices, canonical_id);
        it->second.phase = WorkerPhase::Draining;
        handle_to_stop = std::move(it->second.handle);
        it->second.handle = WorkerHandle{};
    }

    const bool ok = spawner_->stop(handle_to_stop, cfg_.stop_grace_ms, err_out);
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (auto it = workers_.find(canonical_id); it != workers_.end()) {
            it->second.phase = ok ? WorkerPhase::Stopped : WorkerPhase::Error;
            it->second.stale_spec = false;
            it->second.last_error = ok ? std::string{} : err_out;
            if (ok && it->second.removed && it->second.active_requests == 0) {
                workers_.erase(it);
            }
        }
        if (!ok) last_transition_error_ = err_out;
        dev_guard.release_locked();
    }
    cv_.notify_all();
    http_status_out = ok ? 200 : 503;
    return ok;
}

std::string RouterServer::build_health_json() const {
    std::lock_guard<std::mutex> lk(mu_);
    int ready_count = 0;
    std::string profiles_json = "{";
    bool first = true;
    for (const auto& [id, slot] : workers_) {
        if (!first) profiles_json += ",";
        first = false;
        if (slot.phase == WorkerPhase::Ready) ++ready_count;
        profiles_json += json_escape(id) + ":{\"phase\":" + json_escape(worker_phase_name(slot.phase)) +
                         ",\"active_requests\":" + std::to_string(slot.active_requests) +
                         ",\"devices\":[" + devices_csv(slot.spec.devices) + "]}";
    }
    profiles_json += "}";
    return "{\"status\":\"ok\",\"mode\":\"router\",\"version\":" + json_escape(XE_SERVE_VERSION) +
           ",\"catalog_revision\":" + std::to_string(catalog_.revision) +
           ",\"ready_profiles\":" + std::to_string(ready_count) +
           ",\"queue_depth\":" + std::to_string(waiting_requests_) +
           ",\"profiles\":" + profiles_json + "}";
}

std::string RouterServer::build_models_json() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::string data = "[";
    bool first = true;
    for (const auto& p : catalog_.profiles) {
        if (!first) data += ",";
        first = false;
        const auto it = workers_.find(p.canonical_id);
        const char* phase = (it != workers_.end()) ? worker_phase_name(it->second.phase) : "stopped";
        data += "{\"id\":" + json_escape(p.id) +
                ",\"object\":\"model\",\"created\":" + std::to_string(created_epoch_s_) +
                ",\"owned_by\":\"xe-serve\",\"canonical_id\":" +
                json_escape(p.canonical_id) + ",\"phase\":" + json_escape(phase) + "}";
    }
    data += "]";
    return "{\"object\":\"list\",\"data\":" + data + "}";
}

std::string RouterServer::build_single_model_json(const std::string& model_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    const ProfileSpec* p = catalog_.find(model_id);
    if (!p) return {};
    const auto it = workers_.find(p->canonical_id);
    const char* phase = (it != workers_.end()) ? worker_phase_name(it->second.phase) : "stopped";
    return "{\"id\":" + json_escape(p->id) +
           ",\"object\":\"model\",\"created\":" + std::to_string(created_epoch_s_) +
           ",\"owned_by\":\"xe-serve\",\"canonical_id\":" +
           json_escape(p->canonical_id) + ",\"phase\":" + json_escape(phase) + "}";
}

std::string RouterServer::build_capabilities_json(const std::string& model_filter) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!model_filter.empty()) {
        const ProfileSpec* p = catalog_.find(model_filter);
        if (!p) return {};
        const auto it = workers_.find(p->canonical_id);
        const char* phase = (it != workers_.end()) ? worker_phase_name(it->second.phase) : "stopped";
        return "{\"mode\":\"router\",\"model\":" + json_escape(p->id) +
               ",\"canonical_id\":" + json_escape(p->canonical_id) +
               ",\"phase\":" + json_escape(phase) +
               ",\"devices\":[" + devices_csv(p->devices) + "]" +
               ",\"capabilities\":" + json_stringify(p->capabilities) + "}";
    }
    return "{\"mode\":\"router\",\"version\":" + json_escape(XE_SERVE_VERSION) +
           ",\"catalog_revision\":" + std::to_string(catalog_.revision) +
           ",\"activation\":" + json_escape(catalog_.activation == ActivationPolicy::OnDemand ? "on_demand" : "explicit") +
           ",\"default_model\":" + json_escape(catalog_.default_model) +
           ",\"max_queue\":" + std::to_string(catalog_.max_queue) +
           ",\"stored_responses\":" + std::to_string(responses_.size()) +
           ",\"stored_response_bytes\":" + std::to_string(responses_.bytes()) + "}";
}

std::string RouterServer::build_router_status_json() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::string arr = "[";
    bool first = true;
    for (const auto& [id, slot] : workers_) {
        if (!first) arr += ",";
        first = false;
        arr += "{\"id\":" + json_escape(id) +
               ",\"phase\":" + json_escape(worker_phase_name(slot.phase)) +
               ",\"pid\":" + std::to_string(slot.handle.pid) +
               ",\"port\":" + std::to_string(slot.handle.port) +
               ",\"generation\":" + std::to_string(slot.handle.generation) +
               ",\"uptime_s\":" + std::to_string(slot.phase == WorkerPhase::Ready ?
                   (now_ms() - slot.ready_since_ms) / 1000 : 0) +
               ",\"active_requests\":" + std::to_string(slot.active_requests) +
               ",\"devices\":[" + devices_csv(slot.spec.devices) + "]" +
               ",\"last_error\":" + json_escape(slot.last_error) + "}";
    }
    arr += "]";
    return "{\"catalog_revision\":" + std::to_string(catalog_.revision) +
           ",\"queue_depth\":" + std::to_string(waiting_requests_) +
           ",\"max_queue\":" + std::to_string(catalog_.max_queue) +
           ",\"stored_responses\":" + std::to_string(responses_.size()) +
           ",\"stored_response_bytes\":" + std::to_string(responses_.bytes()) +
           ",\"last_transition_error\":" + json_escape(last_transition_error_) +
           ",\"workers\":" + arr + "}";
}

std::string RouterServer::build_metrics_text() const {
    std::lock_guard<std::mutex> lk(mu_);
    int ready_profiles = 0;
    std::string out;
    out.reserve(2048);

    std::vector<std::string> ids;
    ids.reserve(workers_.size());
    for (const auto& [id, slot] : workers_) {
        ids.push_back(id);
        if (slot.phase == WorkerPhase::Ready) ++ready_profiles;
    }
    std::sort(ids.begin(), ids.end());

    out += "# HELP xe_serve_router_requests_total Total routed inference requests received.\n";
    out += "# TYPE xe_serve_router_requests_total counter\n";
    out += "xe_serve_router_requests_total " +
           std::to_string(requests_total_.load(std::memory_order_relaxed)) + "\n";

    out += "# HELP xe_serve_router_worker_starts_total Total worker start attempts.\n";
    out += "# TYPE xe_serve_router_worker_starts_total counter\n";
    out += "xe_serve_router_worker_starts_total " +
           std::to_string(worker_starts_total_.load(std::memory_order_relaxed)) + "\n";

    out += "# HELP xe_serve_router_worker_start_failures_total Total failed worker start attempts.\n";
    out += "# TYPE xe_serve_router_worker_start_failures_total counter\n";
    out += "xe_serve_router_worker_start_failures_total " +
           std::to_string(worker_start_failures_total_.load(std::memory_order_relaxed)) + "\n";

    out += "# HELP xe_serve_router_evictions_total Total conflicting worker evictions.\n";
    out += "# TYPE xe_serve_router_evictions_total counter\n";
    out += "xe_serve_router_evictions_total " +
           std::to_string(evictions_total_.load(std::memory_order_relaxed)) + "\n";

    out += "# HELP xe_serve_router_catalog_revision Current applied catalog revision.\n";
    out += "# TYPE xe_serve_router_catalog_revision gauge\n";
    out += "xe_serve_router_catalog_revision " + std::to_string(catalog_.revision) + "\n";

    out += "# HELP xe_serve_router_queue_depth Requests currently waiting for a worker transition.\n";
    out += "# TYPE xe_serve_router_queue_depth gauge\n";
    out += "xe_serve_router_queue_depth " + std::to_string(waiting_requests_) + "\n";

    out += "# HELP xe_serve_router_ready_profiles Number of canonical profiles currently ready.\n";
    out += "# TYPE xe_serve_router_ready_profiles gauge\n";
    out += "xe_serve_router_ready_profiles " + std::to_string(ready_profiles) + "\n";

    out += "# HELP xe_serve_router_stored_responses Stored /v1/responses continuation entries.\n";
    out += "# TYPE xe_serve_router_stored_responses gauge\n";
    out += "xe_serve_router_stored_responses " + std::to_string(responses_.size()) + "\n";

    out += "# HELP xe_serve_router_stored_response_bytes Estimated bytes used by stored /v1/responses entries.\n";
    out += "# TYPE xe_serve_router_stored_response_bytes gauge\n";
    out += "xe_serve_router_stored_response_bytes " + std::to_string(responses_.bytes()) + "\n";

    out += "# HELP xe_serve_router_worker_active_requests In-flight requests per canonical profile.\n";
    out += "# TYPE xe_serve_router_worker_active_requests gauge\n";
    for (const auto& id : ids) {
        const auto& slot = workers_.at(id);
        out += "xe_serve_router_worker_active_requests{profile=\"" + escape_prom_label(id) + "\"} " +
               std::to_string(slot.active_requests) + "\n";
    }

    out += "# HELP xe_serve_router_worker_phase Current lifecycle phase of each canonical profile (1 = active phase).\n";
    out += "# TYPE xe_serve_router_worker_phase gauge\n";
    for (const auto& id : ids) {
        const auto& slot = workers_.at(id);
        out += "xe_serve_router_worker_phase{profile=\"" + escape_prom_label(id) +
               "\",phase=\"" + worker_phase_name(slot.phase) + "\"} 1\n";
    }
    return out;
}

// Resolve aliases and pin the ready generation in one critical section.
// A probe never starts a worker, evicts another model or resets the idle timer.
void RouterServer::proxy_worker_probe(int client_fd, const std::string& model, const std::string& path) {
    WorkerHandle handle;
    std::string canonical_id;
    bool pinned = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (const auto* profile = catalog_.find_canonical(model)) {
            canonical_id = profile->id;
            auto it = workers_.find(canonical_id);
            if (it != workers_.end() && !it->second.removed && !it->second.stale_spec &&
                it->second.phase == WorkerPhase::Ready && spawner_->is_alive(it->second.handle)) {
                handle = it->second.handle;
                ++it->second.active_requests;
                pinned = true;
            }
        }
    }
    if (!pinned) {
        const bool unknown = canonical_id.empty();
        return send_json_response(client_fd, unknown ? 404 : 409,
            make_api_error_body(false, unknown ? "model_not_found" : "model_not_active",
                                unknown ? "Unknown profile" : "Preload or activate the profile first"),
            cfg_.cors_origin);
    }
    struct Pin {
        RouterServer* self;
        const std::string& id;
        ~Pin() { self->release_worker(id, RequestKind::Probe); }
    } pin{this, canonical_id};
    // Forward only the fixed probe path. The worker has its own credential.
    std::string err;
    if (!proxy_http_request(client_fd, handle.port, handle.internal_api_key, "GET", path,
                            {}, {}, stop_flag_, nullptr, err))
        send_json_response(client_fd, 502, make_api_error_body(false, "upstream_error",
                           "No response from the worker"), cfg_.cors_origin);
}

void RouterServer::handle_client(int client_fd, std::string peer_addr) {
    ParsedHttpRequest req;
    int parse_status = 400;
    std::string parse_err;
    if (!read_http_request(client_fd, stop_flag_, req, parse_status, parse_err)) {
        if (parse_status >= 400) {
            send_json_response(client_fd, parse_status,
                               make_api_error_body(false, "invalid_request", parse_err), cfg_.cors_origin);
        }
        return;
    }

    if (req.method == "OPTIONS") {
        const std::string allow_headers = build_cors_allow_headers(req.headers);
        std::string extra = "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                            "Access-Control-Allow-Headers: " + allow_headers + "\r\n"
                            "Access-Control-Max-Age: 86400\r\n";
        send_json_response(client_fd, 204, {}, cfg_.cors_origin, extra);
        return;
    }

    // Public liveness probes and built-in chat Web UI never trigger a model load.
    if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health")) {
        send_json_response(client_fd, 200, build_health_json(), cfg_.cors_origin);
        return;
    }
    if (req.method == "GET" && (req.path == "/" || req.path == "/ui" || req.path == "/ui/")) {
        send_raw_response(client_fd, 200, "text/html; charset=utf-8", xe2::kServeChatHtml,
                          cfg_.cors_origin, "Cache-Control: no-store\r\n");
        return;
    }

    // Opt-in loopback controller routes (`/v1/router/*`).
    if (req.path.rfind("/v1/router/", 0) == 0) {
        if (!cfg_.allow_control) {
            send_json_response(client_fd, 404,
                               make_api_error_body(false, "not_found", "router controller is disabled"),
                               cfg_.cors_origin);
            return;
        }
        if (!is_loopback_peer(peer_addr)) {
            send_json_response(client_fd, 403,
                               make_api_error_body(false, "forbidden", "router controller requires loopback"),
                               cfg_.cors_origin);
            return;
        }
        const std::string& want_key = !cfg_.control_api_key.empty() ? cfg_.control_api_key : cfg_.api_key;
        if (!want_key.empty()) {
            const std::string got = extract_bearer_or_api_key(req.headers);
            if (!constant_time_equal(got, want_key)) {
                send_json_response(client_fd, 401,
                                   make_api_error_body(false, "unauthorized", "invalid controller API key"),
                                   cfg_.cors_origin);
                return;
            }
        }

        if (req.method == "GET" && req.path == "/v1/router/status") {
            send_json_response(client_fd, 200, build_router_status_json(), cfg_.cors_origin);
            return;
        }
        if (req.method == "POST" && (req.path == "/v1/router/validate" || req.path == "/v1/router/reload")) {
            RouterCatalog next;
            std::string err;
            const std::string body_trim = trim_ascii(req.body);
            bool reload_from_file = body_trim.empty();
            if (!reload_from_file && body_trim.size() >= 2 &&
                body_trim.front() == '{' && body_trim.back() == '}') {
                const std::string inner =
                    trim_ascii(std::string_view(body_trim).substr(1, body_trim.size() - 2));
                if (inner.empty()) reload_from_file = true;
            }
            bool loaded = false;
            if (!reload_from_file) {
                loaded = parse_router_catalog_json(req.body, next, err, 0);
            } else if (cfg_.profiles_path.empty()) {
                err = "no --profiles file configured for empty reload";
                loaded = false;
            } else {
                loaded = load_router_catalog_file(cfg_.profiles_path, next, err, 0);
            }
            if (!loaded || !validate_catalog_profiles(next, err)) {
                send_json_response(client_fd, 400,
                                   make_api_error_body(false, "invalid_catalog", err), cfg_.cors_origin);
                return;
            }
            CatalogDiff diff;
            uint64_t next_rev = 0;
            std::vector<std::pair<std::string, uint64_t>> to_unload_after_lock;
            {
                std::lock_guard<std::mutex> lk(mu_);
                next_rev = catalog_.revision + 1;
                next.revision = next_rev;
                diff = diff_catalogs(catalog_, next);
                if (req.path == "/v1/router/reload") {
                    catalog_ = std::move(next);
                    apply_cli_overrides_locked();

                    std::unordered_map<std::string, const ProfileSpec*> active_canonical;
                    for (const auto& p : catalog_.profiles) {
                        if (!p.is_alias()) active_canonical[p.id] = &p;
                    }

                    // Mark removed profiles and queue idle ones for immediate unload.
                    std::vector<std::string> to_erase;
                    for (auto& [id, slot] : workers_) {
                        if (active_canonical.find(id) == active_canonical.end()) {
                            slot.removed = true;
                            if (slot.active_requests == 0 &&
                                (slot.phase == WorkerPhase::Stopped || slot.phase == WorkerPhase::Error)) {
                                to_erase.push_back(id);
                            } else if (slot.active_requests == 0 && slot.phase == WorkerPhase::Ready) {
                                to_unload_after_lock.emplace_back(id, slot.handle.generation);
                            }
                        }
                    }
                    for (const auto& id : to_erase) workers_.erase(id);

                    // Add new profiles and detect worker-launch spec changes on existing ones.
                    for (const auto& [id, p] : active_canonical) {
                        auto it = workers_.find(id);
                        if (it == workers_.end()) {
                            WorkerSlot slot;
                            slot.canonical_id = id;
                            slot.spec = *p;
                            slot.catalog_revision = catalog_.revision;
                            workers_[id] = std::move(slot);
                        } else {
                            const bool launch_changed = !profile_worker_plan_equal(it->second.spec, *p);
                            it->second.spec = *p;
                            it->second.catalog_revision = catalog_.revision;
                            it->second.removed = false;
                            if (launch_changed &&
                                (it->second.phase == WorkerPhase::Ready ||
                                 it->second.phase == WorkerPhase::Starting)) {
                                it->second.stale_spec = true;
                                if (it->second.phase == WorkerPhase::Ready && it->second.active_requests == 0) {
                                    to_unload_after_lock.emplace_back(id, it->second.handle.generation);
                                }
                            }
                        }
                    }
                }
            }
            if (req.path == "/v1/router/reload") {
                cv_.notify_all();
            }
            for (const auto& [id, generation] : to_unload_after_lock) {
                int ust = 200;
                std::string uerr;
                unload_canonical(id, ust, uerr, generation, true);
            }
            auto vec_json = [](const std::vector<std::string>& v) {
                std::string s = "[";
                for (size_t i = 0; i < v.size(); ++i) {
                    if (i) s += ",";
                    s += json_escape(v[i]);
                }
                return s + "]";
            };
            std::string resp = "{\"ok\":true,\"applied\":" +
                               std::string(req.path == "/v1/router/reload" ? "true" : "false") +
                               ",\"revision\":" + std::to_string(next_rev) +
                               ",\"added\":" + vec_json(diff.added) +
                               ",\"removed\":" + vec_json(diff.removed) +
                               ",\"changed\":" + vec_json(diff.changed) +
                               ",\"unchanged\":" + vec_json(diff.unchanged) + "}";
            send_json_response(client_fd, 200, resp, cfg_.cors_origin);
            return;
        }
        if (req.method == "POST" && (req.path == "/v1/router/activate" || req.path == "/v1/router/unload")) {
            JsonVal body_j;
            try {
                body_j = JsonParser::parse_document(req.body, true);
            } catch (const std::exception& e) {
                send_json_response(client_fd, 400,
                                   make_api_error_body(false, "invalid_json", e.what()), cfg_.cors_origin);
                return;
            }
            if (body_j.type != JsonVal::Object || !body_j.has("model") ||
                body_j.at("model").type != JsonVal::String) {
                send_json_response(client_fd, 400,
                                   make_api_error_body(false, "invalid_request", "missing string 'model'"),
                                   cfg_.cors_origin);
                return;
            }
            // Reject misspelled preconditions before touching worker state.
            for (const auto& field : body_j.obj) {
                if (field.first == "model" ||
                    (req.path == "/v1/router/unload" && field.first == "if_generation")) continue;
                return send_json_response(client_fd, 400,
                    make_api_error_body(false, "invalid_request", "unknown worker control field"),
                    cfg_.cors_origin);
            }
            uint64_t if_generation = 0;
            if (body_j.has("if_generation")) {
                const auto& g = body_j.at("if_generation");
                if (!g.is_int || !g.is_integral_number() || g.as_int() <= 0) {
                    return send_json_response(client_fd, 400,
                        make_api_error_body(false, "invalid_request",
                            "if_generation requires a positive integer on unload"), cfg_.cors_origin);
                }
                if_generation = static_cast<uint64_t>(g.as_int());
            }
            std::string canonical_id;
            {
                std::lock_guard<std::mutex> lk(mu_);
                const ProfileSpec* p = catalog_.find(body_j.at("model").str);
                if (!p) {
                    send_json_response(client_fd, 404,
                                       make_api_error_body(false, "model_not_found", "unknown model profile"),
                                       cfg_.cors_origin);
                    return;
                }
                canonical_id = p->canonical_id;
            }
            int st = 200;
            std::string err;
            const bool ok = (req.path == "/v1/router/activate")
                                ? activate_canonical(canonical_id, st, err)
                                : unload_canonical(canonical_id, st, err, if_generation);
            if (!ok) {
                send_json_response(client_fd, st,
                                   make_api_error_body(false, "transition_failed", err), cfg_.cors_origin);
                return;
            }
            send_json_response(client_fd, 200,
                               "{\"ok\":true,\"model\":" + json_escape(canonical_id) + "}",
                               cfg_.cors_origin);
            return;
        }
        send_json_response(client_fd, 404,
                           make_api_error_body(false, "not_found", "unknown router control path"),
                           cfg_.cors_origin);
        return;
    }

    // Standard inference/metadata API key check.
    const bool anthropic = (req.path == "/v1/messages" || req.path == "/v1/messages/count_tokens");
    const std::string caller_key = extract_bearer_or_api_key(req.headers);
    if (!cfg_.api_key.empty() && !constant_time_equal(caller_key, cfg_.api_key)) {
        send_json_response(client_fd, 401,
                           make_api_error_body(anthropic, "unauthorized", "invalid API key"),
                           cfg_.cors_origin);
        return;
    }
    const std::string access_scope = fnv1a_scope_tag(caller_key);

    // Reserved session branching route remains 501 per Issue #525 (after auth).
    if (req.method == "POST" && req.path.rfind("/v1/sessions/", 0) == 0 &&
        req.path.size() > 9 && req.path.rfind("/branches") == req.path.size() - 9) {
        send_json_response(client_fd, 501,
                           make_api_error_body(false, "not_implemented", "session branching is not implemented"),
                           cfg_.cors_origin);
        return;
    }

    if (req.method == "GET" && req.path.starts_with("/v1/worker/")) {
        const char* target = req.path == "/v1/worker/health" ? "/health" :
                             req.path == "/v1/worker/metrics" ? "/metrics" :
                             req.path == "/v1/worker/models" ? "/v1/models" :
                             req.path == "/v1/worker/capabilities" ? "/v1/capabilities" : nullptr;
        if (!target)
            return send_json_response(client_fd, 404, make_api_error_body(false, "not_found",
                                      "Unknown worker probe"), cfg_.cors_origin);
        const auto model = worker_probe_model(req.query);
        if (model.empty() || has_ctl_or_space(model) || !req.body.empty())
            return send_json_response(client_fd, 400, make_api_error_body(false, "invalid_request",
                                      "Expected a single model query parameter"), cfg_.cors_origin);
        return proxy_worker_probe(client_fd, model, target);
    }
    if (req.method == "GET" && req.path == "/metrics") {
        send_raw_response(client_fd, 200, "text/plain; version=0.0.4; charset=utf-8",
                          build_metrics_text(), cfg_.cors_origin, "Cache-Control: no-store\r\n");
        return;
    }

    if (req.method == "GET" && req.path == "/v1/models") {
        send_json_response(client_fd, 200, build_models_json(), cfg_.cors_origin);
        return;
    }
    if (req.method == "GET" && req.path.rfind("/v1/models/", 0) == 0 && req.path.size() > 11) {
        const std::string model_id = url_decode(std::string_view(req.path).substr(11), false);
        const std::string single = build_single_model_json(model_id);
        if (single.empty()) {
            send_json_response(client_fd, 404,
                               make_api_error_body(false, "model_not_found", "unknown model '" + model_id + "'"),
                               cfg_.cors_origin);
            return;
        }
        send_json_response(client_fd, 200, single, cfg_.cors_origin);
        return;
    }
    if (req.method == "GET" && req.path == "/v1/capabilities") {
        const std::string model_q = query_param(req.query, "model");
        const std::string cap = build_capabilities_json(model_q);
        if (cap.empty()) {
            send_json_response(client_fd, 404,
                               make_api_error_body(false, "model_not_found", "unknown model '" + model_q + "'"),
                               cfg_.cors_origin);
            return;
        }
        send_json_response(client_fd, 200, cap, cfg_.cors_origin);
        return;
    }

#if defined(XE_SERVE_REALTIME)
    if (req.path == "/v1/realtime" || req.path == "/v1/realtime/status") {
        const bool upgrade = req.path == "/v1/realtime";
        auto reject = [&](int status, const char* code, const char* reason) {
            if (stop_flag_.load(std::memory_order_relaxed)) return;
            // Do not block a live worker pin or shutdown to send an HTTP
            // error to a peer that may already have abandoned this upgrade.
            int flags = ::fcntl(client_fd, F_GETFL, 0);
            if (flags < 0 || ::fcntl(client_fd, F_SETFL, flags | O_NONBLOCK) < 0) return;
            send_json_response(client_fd, status, make_api_error_body(false, code, reason),
                               status == 403 ? std::string{} : cfg_.cors_origin);
        };
        if (req.method != "GET") return reject(405, "invalid_request", "Expected GET");
        if (!realtime::allow_origin(req.headers, bound_port(), cfg_.cors_origin))
            return reject(403, "forbidden", "Realtime origin not allowed");
        realtime::Query query;
        if (!realtime::parse_query(req.query, query) ||
            (upgrade && !realtime::valid_upgrade(req.headers)) ||
            (!upgrade && (query.contains("mode") || query.contains("ref_audio_lang") ||
                          req.headers.contains("upgrade"))))
            return reject(400, "invalid_request", "Invalid realtime upgrade or query");

        // Resolve and reserve in a single critical section. Neither a status
        // probe nor an upgrade loads a cold worker, reloads a stale profile
        // or steals a GPU. A live conversation pins the worker like an SSE.
        std::string canonical_id;
        WorkerHandle handle;
        int unavailable = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const auto* p = catalog_.find_canonical(query.contains("model") ? query.at("model")
                                                                             : catalog_.default_model);
            if (!p || !realtime_profile(*p)) {
                unavailable = 404;
            } else {
                canonical_id = p->id;
                auto it = workers_.find(canonical_id);
                if (it == workers_.end() || it->second.removed || it->second.stale_spec ||
                    it->second.phase != WorkerPhase::Ready || !spawner_->is_alive(it->second.handle)) {
                    unavailable = 409;
                } else if (upgrade && it->second.realtime_connections >= 2) {
                    // One live call plus room for a protocol-level busy/1013.
                    unavailable = 503;
                } else {
                    auto& slot = it->second;
                    handle = slot.handle;
                    ++slot.active_requests;
                    if (upgrade) {
                        ++slot.realtime_connections;
                        slot.last_used_ms = now_ms();
                    }
                }
            }
        }
        if (unavailable == 404) return reject(404, "model_not_found", "Unknown realtime profile");
        if (unavailable == 409) return reject(409, "model_not_active", "Preload or activate the profile first");
        if (unavailable) return reject(503, "worker_busy", "Too many realtime connections");
        struct Pin {
            RouterServer* self;
            const std::string& id;
            RequestKind kind;
            ~Pin() { self->release_worker(id, kind); }
        } pin{this, canonical_id, upgrade ? RequestKind::Realtime : RequestKind::Probe};
        if (!upgrade) {
            std::string err;
            if (!proxy_http_request(client_fd, handle.port, handle.internal_api_key, "GET", req.path,
                                    {}, {}, stop_flag_, nullptr, err))
                reject(502, "upstream_error", "No response from the realtime worker");
            return;
        }
        requests_total_.fetch_add(1, std::memory_order_relaxed);
        SocketGuard worker(connect_loopback(handle.port, 1000));
        auto request = live::upgrade_request(handle.port, handle.internal_api_key,
                                             req.headers.at("sec-websocket-key"), query);
        if (worker.fd < 0 || !live::proxy(client_fd, worker.fd, request, stop_flag_))
            reject(502, "upstream_error", "Realtime upgrade failed");
        return;
    }
#endif

    // Inference/tokenizer endpoints routed by `model` (and `previous_response_id` on `/v1/responses`).
    const bool is_inference =
        req.method == "POST" &&
        (req.path == "/v1/chat/completions" || req.path == "/v1/completions" ||
         req.path == "/v1/responses" || req.path == "/v1/embeddings" ||
         req.path == "/v1/messages" || req.path == "/v1/messages/count_tokens" ||
         req.path == "/v1/tokenize" || req.path == "/tokenize" ||
         req.path == "/v1/detokenize" || req.path == "/detokenize" ||
         req.path == "/v1/frame_ingest");

    if (!is_inference) {
        send_json_response(client_fd, 404,
                           make_api_error_body(false, "not_found", "unsupported route: " + req.path),
                           cfg_.cors_origin);
        return;
    }

    requests_total_.fetch_add(1, std::memory_order_relaxed);

    JsonVal req_json;
    try {
        req_json = JsonParser::parse_document(req.body, false, JsonParser::Order::Arguments);
    } catch (const std::exception& e) {
        send_json_response(client_fd, 400,
                           make_api_error_body(anthropic, "invalid_json", e.what()), cfg_.cors_origin);
        return;
    }
    if (req_json.type != JsonVal::Object) {
        send_json_response(client_fd, 400,
                           make_api_error_body(anthropic, "invalid_request", "JSON body must be an object"),
                           cfg_.cors_origin);
        return;
    }

    std::string requested_model;
    if (req_json.has("model")) {
        if (req_json.at("model").type != JsonVal::String || req_json.at("model").str.empty()) {
            send_json_response(client_fd, 400,
                               make_api_error_body(anthropic, "invalid_model", "'model' must be a non-empty string"),
                               cfg_.cors_origin);
            return;
        }
        requested_model = req_json.at("model").str;
    }

    // `/v1/responses` history storage defaults to `store: false` (matching native `xe-serve`).
    bool store_response = false;
    bool allow_model_switch = false;
    bool is_continuation = false;
    StoredResponseEntry prior_entry;
    if (req.path == "/v1/responses") {
        if (req_json.has("store")) {
            const auto& st = req_json.at("store");
            if (st.type == JsonVal::Bool) {
                store_response = st.b;
            } else if (st.type != JsonVal::Null) {
                send_json_response(client_fd, 400,
                                   make_api_error_body(false, "invalid_request", "'store' must be a boolean"),
                                   cfg_.cors_origin);
                return;
            }
        }
        if (req_json.has("allow_model_switch")) {
            const auto& ams = req_json.at("allow_model_switch");
            if (ams.type == JsonVal::Bool) {
                allow_model_switch = ams.b;
            } else if (ams.type != JsonVal::Null) {
                send_json_response(client_fd, 400,
                                   make_api_error_body(false, "invalid_request",
                                                       "'allow_model_switch' must be a boolean"),
                                   cfg_.cors_origin);
                return;
            }
        }
        if (req_json.has("previous_response_id") && req_json.at("previous_response_id").type != JsonVal::Null) {
            const auto& pid = req_json.at("previous_response_id");
            if (pid.type != JsonVal::String || pid.str.empty()) {
                send_json_response(client_fd, 400,
                                   make_api_error_body(false, "invalid_request",
                                                       "'previous_response_id' must be a non-empty string"),
                                   cfg_.cors_origin);
                return;
            }
            if (allow_model_switch && requested_model.empty()) {
                send_json_response(client_fd, 400,
                                   make_api_error_body(false, "invalid_request",
                                                       "'allow_model_switch' requires an explicit 'model'"),
                                   cfg_.cors_origin);
                return;
            }
            // Resolve `previous_response_id` BEFORE choosing any default model (Issue #525 invariant).
            const auto rr = responses_.lookup(pid.str, access_scope);
            if (rr.status != ResolveResponseStatus::Ok) {
                send_json_response(client_fd, 404,
                                   make_api_error_body(false, "previous_response_not_found", rr.error),
                                   cfg_.cors_origin);
                return;
            }
            prior_entry = rr.entry;
            is_continuation = true;
            if (requested_model.empty()) requested_model = prior_entry.profile_id;
        }
    }

    ProfileSpec resolved_profile;
    bool allow_lazy = true;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (requested_model.empty()) requested_model = catalog_.default_model;
        if (requested_model.empty()) {
            send_json_response(client_fd, 400,
                               make_api_error_body(anthropic, "missing_model", "request must specify 'model'"),
                               cfg_.cors_origin);
            return;
        }
        const ProfileSpec* p = catalog_.find(requested_model);
        if (!p) {
            send_json_response(client_fd, 404,
                               make_api_error_body(anthropic, "model_not_found",
                                                   "unknown model '" + requested_model + "'"),
                               cfg_.cors_origin);
            return;
        }
        resolved_profile = *p;
        allow_lazy = (catalog_.activation == ActivationPolicy::OnDemand) && (req.path != "/v1/frame_ingest");
    }

    if (is_continuation && !allow_model_switch) {
        const bool same_canonical = (resolved_profile.canonical_id == prior_entry.canonical_id);
        const bool same_model_path =
            prior_entry.model_path.empty() || (resolved_profile.model == prior_entry.model_path);
        if (!same_canonical || !same_model_path) {
            std::string mismatch_msg =
                "previous_response_id '" + prior_entry.response_id + "' belongs to model '" +
                prior_entry.canonical_id + "', cannot continue with '" + resolved_profile.id + "'";
            if (same_canonical && !same_model_path) {
                mismatch_msg = "previous_response_id '" + prior_entry.response_id +
                               "' belongs to a different backing checkpoint for '" +
                               prior_entry.canonical_id + "'";
            }
            mismatch_msg += " (pass \"allow_model_switch\": true with an explicit \"model\" to switch)";
            send_json_response(client_fd, 409,
                               make_api_error_body(false, "response_model_mismatch", mismatch_msg),
                               cfg_.cors_origin);
            return;
        }
    }

    int acq_status = 503;
    std::string acq_code, acq_msg;
    WorkerHandle handle;
    uint64_t worker_rev = 0;
    if (!acquire_worker(resolved_profile.canonical_id, client_fd, allow_lazy,
                        acq_status, acq_code, acq_msg, handle, worker_rev)) {
        if (acq_status != 499) {
            const std::string extra = (acq_status == 429) ? "Retry-After: 2\r\n" : "";
            send_json_response(client_fd, acq_status,
                               make_api_error_body(anthropic, acq_code, acq_msg),
                               cfg_.cors_origin, extra);
        }
        return;
    }

    struct ReleaseGuard {
        RouterServer* self;
        std::string id;
        ~ReleaseGuard() { self->release_worker(id); }
    } rguard{this, resolved_profile.canonical_id};

    const bool needs_rewrite =
        is_continuation || resolved_profile.is_alias() ||
        req_json.has("allow_model_switch") ||
        (resolved_profile.defaults.type == JsonVal::Object && !resolved_profile.defaults.obj.empty()) ||
        !req_json.has("model") || req_json.at("model").str != resolved_profile.canonical_id;
    std::string rewritten_body;
    if (needs_rewrite) {
        JsonVal body_for_worker = is_continuation
                                      ? RouterResponsesStore::materialize_continuation_body(req_json, prior_entry)
                                      : req_json;
        rewritten_body = apply_profile_request_rewrites(body_for_worker, resolved_profile,
                                                        resolved_profile.canonical_id);
    }
    const std::string& forward_body = needs_rewrite ? rewritten_body : req.body;

    std::string captured_resp;
    std::string* capture_ptr = (req.path == "/v1/responses" && store_response) ? &captured_resp : nullptr;
    std::string proxy_err;

    if (!proxy_http_request(client_fd, handle.port, handle.internal_api_key,
                            req.method, req.target, req.headers, forward_body,
                            stop_flag_, capture_ptr, proxy_err)) {
        send_json_response(client_fd, 502,
                           make_api_error_body(anthropic, "upstream_error", proxy_err),
                           cfg_.cors_origin);
        return;
    }

    // Persist router-owned `/v1/responses` turn history only when `store: true` was requested.
    if (req.path == "/v1/responses" && store_response && !captured_resp.empty()) {
        try {
            const JsonVal resp_j =
                JsonParser::parse_document(captured_resp, false, JsonParser::Order::Arguments);
            if (resp_j.type == JsonVal::Object && resp_j.has("id") &&
                resp_j.at("id").type == JsonVal::String && !resp_j.at("id").str.empty()) {
                StoredResponseEntry next_e;
                next_e.response_id = resp_j.at("id").str;
                next_e.profile_id = resolved_profile.id;
                next_e.canonical_id = resolved_profile.canonical_id;
                next_e.model_path = resolved_profile.model;
                next_e.catalog_revision = worker_rev;
                next_e.access_scope = access_scope;
                next_e.transcript = RouterResponsesStore::build_next_transcript(
                    is_continuation ? prior_entry.transcript : std::vector<JsonVal>{},
                    req_json, resp_j);
                responses_.put(std::move(next_e));
            }
        } catch (...) {
            // Non-JSON responses are safely skipped.
        }
    }
}

} // namespace xe2::router
