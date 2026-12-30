// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "router_server.hpp"

#include "platform_compat.hpp"
#include "platform_process.hpp"
#include "version.hpp"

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
#include <random>
#include <sstream>

namespace xe2::router {
namespace {

constexpr size_t kMaxHeaderBytes = 64 * 1024;
constexpr size_t kMaxBodyBytes = 32 * 1024 * 1024;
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

void send_json_response(int fd, int status, const std::string& body,
                        const std::string& cors_origin,
                        const std::string& extra_headers = {}) noexcept {
    std::string resp = "HTTP/1.1 " + std::to_string(status) + " " + http_reason(status) + "\r\n";
    resp += "Content-Type: application/json\r\n";
    resp += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    resp += "Connection: close\r\n";
    if (!cors_origin.empty()) {
        resp += "Access-Control-Allow-Origin: " + cors_origin + "\r\n";
    }
    resp += extra_headers;
    resp += "\r\n";
    if (send_str_sock(fd, resp) && !body.empty()) {
        send_str_sock(fd, body);
    }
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

std::string url_decode(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (size_t i = 0; i < sv.size(); ++i) {
        if (sv[i] == '+') {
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

bool read_http_request(int fd, ParsedHttpRequest& req, int& err_status, std::string& err_msg) {
    req = ParsedHttpRequest{};
    err_status = 400;
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t header_end = std::string::npos;

    while (header_end == std::string::npos) {
        pollfd p{fd, POLLIN, 0};
        const int pr = ::poll(&p, 1, 30000);
        if (pr <= 0) { err_msg = "request read timeout"; return false; }
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { err_msg = "client closed connection"; return false; }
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
            req.headers[k] = v;
        }
    }

    const auto cl_it = req.headers.find("content-length");
    const auto te_it = req.headers.find("transfer-encoding");
    if (te_it != req.headers.end() && lower_ascii(te_it->second).find("chunked") != std::string::npos) {
        // Decode chunked request body up to kMaxBodyBytes.
        std::string decoded;
        size_t off = 0;
        for (;;) {
            while (rem.find("\r\n", off) == std::string::npos) {
                pollfd p{fd, POLLIN, 0};
                if (::poll(&p, 1, 30000) <= 0) { err_msg = "chunked body timeout"; return false; }
                const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) { err_msg = "truncated chunked body"; return false; }
                rem.append(buf, static_cast<size_t>(n));
                if (rem.size() > kMaxBodyBytes + 65536) { err_status = 413; err_msg = "body too large"; return false; }
            }
            const size_t crlf = rem.find("\r\n", off);
            const std::string sz_str = trim_ascii(std::string_view(rem.data() + off, crlf - off));
            size_t chunk_sz = 0;
            try {
                chunk_sz = std::stoull(sz_str, nullptr, 16);
            } catch (...) {
                err_msg = "invalid chunk size";
                return false;
            }
            off = crlf + 2;
            if (chunk_sz == 0) break;
            if (decoded.size() + chunk_sz > kMaxBodyBytes) {
                err_status = 413;
                err_msg = "request body too large";
                return false;
            }
            while (rem.size() - off < chunk_sz + 2) {
                pollfd p{fd, POLLIN, 0};
                if (::poll(&p, 1, 30000) <= 0) { err_msg = "chunked body timeout"; return false; }
                const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) { err_msg = "truncated chunked body"; return false; }
                rem.append(buf, static_cast<size_t>(n));
            }
            decoded.append(rem.data() + off, chunk_sz);
            off += chunk_sz + 2;
        }
        req.body = std::move(decoded);
    } else if (cl_it != req.headers.end()) {
        size_t need = 0;
        try {
            need = std::stoull(cl_it->second);
        } catch (...) {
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
            pollfd p{fd, POLLIN, 0};
            if (::poll(&p, 1, 30000) <= 0) { err_msg = "request body timeout"; return false; }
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
// to `client_fd` while watching for client disconnect. If `capture_non_stream_body` is non-null
// and the upstream response is `200 OK` JSON (not `text/event-stream`), captures the body text.
bool proxy_http_request(int client_fd,
                        int worker_port,
                        const std::string& internal_api_key,
                        const std::string& method,
                        const std::string& target,
                        const std::string& content_type,
                        const std::string& body,
                        const std::atomic<bool>& stop_flag,
                        std::string* capture_non_stream_body,
                        std::string& err_out) {
    const int up_fd = connect_loopback(worker_port, 5000);
    if (up_fd < 0) {
        err_out = "failed to connect to worker on 127.0.0.1:" + std::to_string(worker_port);
        return false;
    }
    SocketGuard up_guard(up_fd);

    std::string wire = method + " " + target + " HTTP/1.1\r\n";
    wire += "Host: 127.0.0.1:" + std::to_string(worker_port) + "\r\n";
    wire += "Connection: close\r\n";
    if (!content_type.empty()) wire += "Content-Type: " + content_type + "\r\n";
    if (!internal_api_key.empty()) wire += "Authorization: Bearer " + internal_api_key + "\r\n";
    wire += "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n";

    if (!send_str_sock(up_fd, wire) || (!body.empty() && !send_str_sock(up_fd, body))) {
        err_out = "failed to write request to worker";
        return false;
    }

    std::string header_accum;
    bool headers_parsed = false;
    bool capture_active = (capture_non_stream_body != nullptr);
    bool sent_any = false;
    char buf[8192];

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
            if (capture_active && !headers_parsed) {
                header_accum.append(buf, static_cast<size_t>(n));
                const size_t hend = header_accum.find("\r\n\r\n");
                if (hend != std::string::npos) {
                    headers_parsed = true;
                    const std::string hdr_l = lower_ascii(header_accum.substr(0, hend));
                    const bool is_200 = header_accum.find(" 200 ") != std::string::npos &&
                                        header_accum.find(" 200 ") < header_accum.find("\r\n");
                    const bool is_sse = hdr_l.find("text/event-stream") != std::string::npos;
                    const bool is_chunked = hdr_l.find("transfer-encoding: chunked") != std::string::npos;
                    if (!is_200 || is_sse || is_chunked) {
                        capture_active = false;
                    } else {
                        capture_non_stream_body->assign(header_accum.substr(hend + 4));
                    }
                } else if (header_accum.size() > 16384) {
                    capture_active = false;
                }
            } else if (capture_active && headers_parsed && capture_non_stream_body->size() < 4 * 1024 * 1024) {
                capture_non_stream_body->append(buf, static_cast<size_t>(n));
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
            build_worker_argv(cfg.xe_serve_exe, canonical, port, cfg.kernels_dir, token);

        int pipe_fd = -1;
        const pid_t pid = xe_spawn_captured_env(cfg.xe_serve_exe, argv, canonical.env, pipe_fd, error);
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
        "  --api-key <key>              Bearer / x-api-key required for inference routes\n"
        "  --allow-control              Enable loopback-only /v1/router/* control routes\n"
        "  --control-api-key <key>      Separate bearer key for /v1/router/* control routes\n"
        "  --default-model <id>         Override catalog default_model\n"
        "  --max-queue <N>              Override max queued waiting requests (1..4096)\n"
        "  --load-timeout-s <N>         Override worker load timeout seconds (1..3600)\n"
        "  --idle-timeout-s <N>         Override idle worker unload timeout seconds (0=off)\n"
        "  --cors-origin <origin>       Access-Control-Allow-Origin header value\n"
        "  --kernels <dir>              Kernel pack directory forwarded to workers\n";
}

int parse_router_args(int argc, char** argv, RouterServerConfig& out, std::string& error) {
    error.clear();
    auto need_val = [&](int& i, const char* flag, std::string& dst) -> bool {
        if (i + 1 >= argc) {
            error = std::string("missing value for ") + flag;
            return false;
        }
        dst = argv[++i];
        return true;
    };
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
        const std::string a = argv[i];
        std::string v;
        if (a == "-h" || a == "--help") return 1;
        else if (a == "--profiles") { if (!need_val(i, "--profiles", out.profiles_path)) return 2; }
        else if (a == "--host") { if (!need_val(i, "--host", out.host)) return 2; }
        else if (a == "--port") { if (!need_val(i, "--port", v) || !parse_int(v, 0, 65535, "--port", out.port)) return 2; }
        else if (a == "--api-key") { if (!need_val(i, "--api-key", out.api_key)) return 2; }
        else if (a == "--control-api-key") { if (!need_val(i, "--control-api-key", out.control_api_key)) return 2; }
        else if (a == "--allow-control") { out.allow_control = true; }
        else if (a == "--default-model") { if (!need_val(i, "--default-model", out.default_model_override)) return 2; }
        else if (a == "--max-queue") { if (!need_val(i, "--max-queue", v) || !parse_int(v, 1, 4096, "--max-queue", out.max_queue_override)) return 2; }
        else if (a == "--load-timeout-s") { if (!need_val(i, "--load-timeout-s", v) || !parse_int(v, 1, 3600, "--load-timeout-s", out.load_timeout_s_override)) return 2; }
        else if (a == "--idle-timeout-s") { if (!need_val(i, "--idle-timeout-s", v) || !parse_int(v, 0, 86400 * 30, "--idle-timeout-s", out.idle_timeout_s_override)) return 2; }
        else if (a == "--cors-origin") { if (!need_val(i, "--cors-origin", out.cors_origin)) return 2; }
        else if (a == "--kernels") { if (!need_val(i, "--kernels", out.kernels_dir)) return 2; }
        else if (a == "--serve") { /* accepted no-op when invoked via `xe-serve serve --profiles` */ }
        else {
            error = "unknown router CLI flag: " + a;
            return 2;
        }
    }
    if (out.profiles_path.empty()) {
        error = "missing required --profiles <file.json>";
        return 2;
    }
    return 0;
}

// ---- RouterServer -------------------------------------------------------------------------------

RouterServer::RouterServer(RouterServerConfig cfg,
                           RouterCatalog initial_catalog,
                           std::unique_ptr<WorkerSpawner> spawner)
    : cfg_(std::move(cfg)),
      spawner_(spawner ? std::move(spawner) : make_process_worker_spawner()),
      responses_(cfg_.max_stored_responses, cfg_.response_ttl_s),
      catalog_(std::move(initial_catalog)) {
    if (!cfg_.default_model_override.empty()) catalog_.default_model = cfg_.default_model_override;
    if (cfg_.max_queue_override > 0) catalog_.max_queue = cfg_.max_queue_override;
    if (cfg_.load_timeout_s_override > 0) catalog_.load_timeout_s = cfg_.load_timeout_s_override;
    if (cfg_.idle_timeout_s_override >= 0) catalog_.idle_timeout_s = cfg_.idle_timeout_s_override;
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

    listen_fd_ = fd;
    running_.store(true, std::memory_order_release);
    preload_configured_profiles();
    accept_thread_ = std::thread(&RouterServer::accept_loop, this);
    reaper_thread_ = std::thread(&RouterServer::reaper_loop, this);
    return true;
}

void RouterServer::preload_configured_profiles() {
    std::vector<std::string> to_preload;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& p : catalog_.profiles) {
            if (!p.is_alias() && p.preload) to_preload.push_back(p.id);
        }
    }
    for (const auto& id : to_preload) {
        int status = 200;
        std::string err;
        activate_canonical(id, status, err);
    }
}

void RouterServer::wait() {
    if (accept_thread_.joinable()) accept_thread_.join();
}

void RouterServer::request_stop() {
    stop_flag_.store(true, std::memory_order_release);
    cv_.notify_all();
    const int fd = listen_fd_;
    if (fd >= 0) {
        ::shutdown(fd, SHUT_RDWR);
    }
}

void RouterServer::stop() {
    request_stop();
    if (accept_thread_.joinable()) accept_thread_.join();
    if (reaper_thread_.joinable()) reaper_thread_.join();
    if (listen_fd_ >= 0) {
        xe_close_socket(listen_fd_);
        listen_fd_ = -1;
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
        pollfd p{listen_fd_, POLLIN, 0};
        const int pr = ::poll(&p, 1, 200);
        if (pr <= 0) continue;
        sockaddr_storage ss{};
        socklen_t slen = sizeof(ss);
        const int cfd = ::accept4(listen_fd_, reinterpret_cast<sockaddr*>(&ss), &slen, SOCK_CLOEXEC);
        if (cfd < 0) continue;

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

void RouterServer::reaper_loop() {
    std::unique_lock<std::mutex> lk(mu_);
    while (!stop_flag_.load(std::memory_order_acquire)) {
        cv_.wait_for(lk, std::chrono::milliseconds(500),
                     [&] { return stop_flag_.load(std::memory_order_acquire); });
        if (stop_flag_.load(std::memory_order_acquire)) break;

        const int64_t now = now_ms();
        std::vector<std::string> idle_evict;
        for (auto& [id, slot] : workers_) {
            if (slot.phase != WorkerPhase::Ready) continue;
            if (!spawner_->is_alive(slot.handle)) {
                slot.phase = WorkerPhase::Error;
                slot.last_error = "worker exited unexpectedly";
                last_transition_error_ = slot.last_error;
                continue;
            }
            const int eff_idle = slot.spec.idle_timeout_s >= 0 ? slot.spec.idle_timeout_s : catalog_.idle_timeout_s;
            if (eff_idle > 0 && slot.active_requests == 0 && slot.last_used_ms > 0 &&
                (now - slot.last_used_ms) >= static_cast<int64_t>(eff_idle) * 1000) {
                idle_evict.push_back(id);
            }
        }
        lk.unlock();
        for (const auto& id : idle_evict) {
            int st = 200;
            std::string err;
            unload_canonical(id, st, err);
        }
        lk.lock();
    }
}

bool RouterServer::stop_conflicting_workers(const ProfileSpec& target, std::string& err_out) {
    // Collect conflicting workers sorted by LRU (`last_used_ms` ascending) and drain/stop each one.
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
                continue;
            }
            if (victim_id.empty()) return true;

            auto& victim = workers_.at(victim_id);
            victim.phase = WorkerPhase::Draining;
            cv_.wait(lk, [&] {
                return victim.active_requests == 0 || stop_flag_.load(std::memory_order_acquire);
            });
            if (stop_flag_.load(std::memory_order_acquire)) {
                err_out = "router stopping while draining conflicting worker";
                return false;
            }
            handle_to_stop = std::move(victim.handle);
            victim.handle = WorkerHandle{};
        }

        std::string stop_err;
        const bool ok = spawner_->stop(handle_to_stop, cfg_.stop_grace_ms, stop_err);
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = workers_.find(victim_id);
            if (it != workers_.end()) {
                it->second.phase = ok ? WorkerPhase::Stopped : WorkerPhase::Error;
                it->second.last_error = ok ? std::string{} : stop_err;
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

    for (;;) {
        ProfileSpec spec_copy;
        int load_timeout_s = 180;
        bool should_start = false;

        {
            std::unique_lock<std::mutex> lk(mu_);
            auto it = workers_.find(canonical_id);
            if (it == workers_.end()) {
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
                slot.last_error = "worker crashed; restarting on demand";
            }

            if (slot.phase == WorkerPhase::Ready) {
                ++slot.active_requests;
                slot.last_used_ms = now_ms();
                handle_out = slot.handle;
                revision_out = slot.catalog_revision;
                return true;
            }

            if (!allow_lazy_load) {
                http_status_out = 409;
                error_code_out = "model_not_active";
                error_msg_out = "profile '" + canonical_id + "' is not loaded (activation=explicit)";
                return false;
            }

            if (!queued) {
                if (waiting_requests_ >= catalog_.max_queue) {
                    http_status_out = 429;
                    error_code_out = "queue_full";
                    error_msg_out = "router load queue is full (max_queue=" +
                                    std::to_string(catalog_.max_queue) + ")";
                    return false;
                }
                ++waiting_requests_;
                queued = true;
            }

            if (slot.phase == WorkerPhase::Starting || slot.phase == WorkerPhase::Draining) {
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
                    error_msg_out = "client disconnected while waiting for worker";
                    return false;
                }
                continue;
            }

            // Claim single-flight startup ownership.
            slot.phase = WorkerPhase::Starting;
            slot.last_error.clear();
            spec_copy = slot.spec;
            load_timeout_s = catalog_.load_timeout_s;
            should_start = true;
        }

        if (should_start) {
            std::string evict_err;
            if (!stop_conflicting_workers(spec_copy, evict_err)) {
                std::lock_guard<std::mutex> lk(mu_);
                auto it = workers_.find(canonical_id);
                if (it != workers_.end()) {
                    it->second.phase = WorkerPhase::Error;
                    it->second.last_error = evict_err;
                }
                last_transition_error_ = evict_err;
                cv_.notify_all();
                http_status_out = 503;
                error_code_out = "device_release_unconfirmed";
                error_msg_out = evict_err;
                return false;
            }

            WorkerHandle started;
            std::string start_err;
            const bool ok = spawner_->start(spec_copy, cfg_, load_timeout_s * 1000,
                                            stop_flag_, started, start_err);
            {
                std::lock_guard<std::mutex> lk(mu_);
                auto it = workers_.find(canonical_id);
                if (it != workers_.end()) {
                    if (ok) {
                        started.generation = next_generation_++;
                        it->second.handle = std::move(started);
                        it->second.phase = WorkerPhase::Ready;
                        it->second.last_used_ms = now_ms();
                        it->second.last_error.clear();
                    } else {
                        it->second.phase = WorkerPhase::Error;
                        it->second.last_error = start_err;
                        last_transition_error_ = start_err;
                    }
                }
            }
            cv_.notify_all();
            if (!ok) {
                http_status_out = 503;
                error_code_out = "worker_load_failed";
                error_msg_out = "failed to load profile '" + canonical_id + "': " + start_err;
                return false;
            }
        }
    }
}

void RouterServer::release_worker(const std::string& canonical_id) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = workers_.find(canonical_id);
        if (it != workers_.end() && it->second.active_requests > 0) {
            --it->second.active_requests;
            it->second.last_used_ms = now_ms();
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
        if (it == workers_.end()) {
            http_status_out = 404;
            err_out = "unknown profile '" + canonical_id + "'";
            return false;
        }
        if (it->second.phase == WorkerPhase::Ready && spawner_->is_alive(it->second.handle)) {
            http_status_out = 200;
            return true; // Idempotent.
        }
        if (it->second.phase == WorkerPhase::Starting || it->second.phase == WorkerPhase::Draining) {
            http_status_out = 409;
            err_out = "profile '" + canonical_id + "' already transitioning";
            return false;
        }
        it->second.phase = WorkerPhase::Starting;
        spec_copy = it->second.spec;
        load_timeout_s = catalog_.load_timeout_s;
    }

    if (!stop_conflicting_workers(spec_copy, err_out)) {
        std::lock_guard<std::mutex> lk(mu_);
        if (auto it = workers_.find(canonical_id); it != workers_.end()) {
            it->second.phase = WorkerPhase::Error;
            it->second.last_error = err_out;
        }
        last_transition_error_ = err_out;
        cv_.notify_all();
        http_status_out = 503;
        return false;
    }

    WorkerHandle started;
    const bool ok = spawner_->start(spec_copy, cfg_, load_timeout_s * 1000, stop_flag_, started, err_out);
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (auto it = workers_.find(canonical_id); it != workers_.end()) {
            if (ok) {
                started.generation = next_generation_++;
                it->second.handle = std::move(started);
                it->second.phase = WorkerPhase::Ready;
                it->second.last_used_ms = now_ms();
                it->second.last_error.clear();
            } else {
                it->second.phase = WorkerPhase::Error;
                it->second.last_error = err_out;
                last_transition_error_ = err_out;
            }
        }
    }
    cv_.notify_all();
    http_status_out = ok ? 200 : 503;
    return ok;
}

bool RouterServer::unload_canonical(const std::string& canonical_id, int& http_status_out, std::string& err_out) {
    WorkerHandle handle_to_stop;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = workers_.find(canonical_id);
        if (it == workers_.end()) {
            http_status_out = 404;
            err_out = "unknown profile '" + canonical_id + "'";
            return false;
        }
        if (it->second.phase == WorkerPhase::Stopped) {
            http_status_out = 200;
            return true; // Idempotent.
        }
        if (it->second.phase == WorkerPhase::Starting || it->second.phase == WorkerPhase::Draining) {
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
        it->second.phase = WorkerPhase::Draining;
        handle_to_stop = std::move(it->second.handle);
        it->second.handle = WorkerHandle{};
    }

    const bool ok = spawner_->stop(handle_to_stop, cfg_.stop_grace_ms, err_out);
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (auto it = workers_.find(canonical_id); it != workers_.end()) {
            it->second.phase = ok ? WorkerPhase::Stopped : WorkerPhase::Error;
            it->second.last_error = ok ? std::string{} : err_out;
        }
        if (!ok) last_transition_error_ = err_out;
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
                ",\"object\":\"model\",\"owned_by\":\"xe-serve\",\"canonical_id\":" +
                json_escape(p.canonical_id) + ",\"phase\":" + json_escape(phase) + "}";
    }
    data += "]";
    return "{\"object\":\"list\",\"data\":" + data + "}";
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
           ",\"stored_responses\":" + std::to_string(responses_.size()) + "}";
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
               ",\"active_requests\":" + std::to_string(slot.active_requests) +
               ",\"devices\":[" + devices_csv(slot.spec.devices) + "]" +
               ",\"last_error\":" + json_escape(slot.last_error) + "}";
    }
    arr += "]";
    return "{\"catalog_revision\":" + std::to_string(catalog_.revision) +
           ",\"queue_depth\":" + std::to_string(waiting_requests_) +
           ",\"max_queue\":" + std::to_string(catalog_.max_queue) +
           ",\"stored_responses\":" + std::to_string(responses_.size()) +
           ",\"last_transition_error\":" + json_escape(last_transition_error_) +
           ",\"workers\":" + arr + "}";
}

void RouterServer::handle_client(int client_fd, std::string peer_addr) {
    ParsedHttpRequest req;
    int parse_status = 400;
    std::string parse_err;
    if (!read_http_request(client_fd, req, parse_status, parse_err)) {
        if (parse_status >= 400) {
            send_json_response(client_fd, parse_status,
                               make_api_error_body(false, "invalid_request", parse_err), cfg_.cors_origin);
        }
        return;
    }

    if (req.method == "OPTIONS") {
        std::string extra = "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                            "Access-Control-Allow-Headers: Authorization, Content-Type, X-API-Key\r\n";
        send_json_response(client_fd, 204, {}, cfg_.cors_origin, extra);
        return;
    }

    // Liveness probes are unauthenticated and never trigger a model load.
    if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health")) {
        send_json_response(client_fd, 200, build_health_json(), cfg_.cors_origin);
        return;
    }

    // Reserved session branching route remains 501 per Issue #525.
    if (req.method == "POST" && req.path.rfind("/v1/sessions/", 0) == 0 &&
        req.path.size() > 9 && req.path.rfind("/branches") == req.path.size() - 9) {
        send_json_response(client_fd, 501,
                           make_api_error_body(false, "not_implemented", "session branching is not implemented"),
                           cfg_.cors_origin);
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
            uint64_t next_rev = 0;
            {
                std::lock_guard<std::mutex> lk(mu_);
                next_rev = catalog_.revision + 1;
            }
            const bool loaded = !req.body.empty()
                                    ? parse_router_catalog_json(req.body, next, err, next_rev)
                                    : load_router_catalog_file(cfg_.profiles_path, next, err, next_rev);
            if (!loaded) {
                send_json_response(client_fd, 400,
                                   make_api_error_body(false, "invalid_catalog", err), cfg_.cors_origin);
                return;
            }
            CatalogDiff diff;
            {
                std::lock_guard<std::mutex> lk(mu_);
                diff = diff_catalogs(catalog_, next);
                if (req.path == "/v1/router/reload") {
                    catalog_ = std::move(next);
                    for (const auto& p : catalog_.profiles) {
                        if (p.is_alias()) continue;
                        auto it = workers_.find(p.id);
                        if (it == workers_.end()) {
                            WorkerSlot slot;
                            slot.canonical_id = p.id;
                            slot.spec = p;
                            slot.catalog_revision = catalog_.revision;
                            workers_[p.id] = std::move(slot);
                        } else {
                            it->second.spec = p;
                            it->second.catalog_revision = catalog_.revision;
                        }
                    }
                }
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
                body_j = JsonParser::parse(req.body);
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
                                : unload_canonical(canonical_id, st, err);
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
    const std::string caller_key = extract_bearer_or_api_key(req.headers);
    if (!cfg_.api_key.empty() && !constant_time_equal(caller_key, cfg_.api_key)) {
        const bool anthropic = (req.path == "/v1/messages");
        send_json_response(client_fd, 401,
                           make_api_error_body(anthropic, "unauthorized", "invalid API key"),
                           cfg_.cors_origin);
        return;
    }
    const std::string access_scope = fnv1a_scope_tag(caller_key);

    if (req.method == "GET" && req.path == "/v1/models") {
        send_json_response(client_fd, 200, build_models_json(), cfg_.cors_origin);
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

    // Inference endpoints routed by `model` (and `previous_response_id` on `/v1/responses`).
    const bool is_inference =
        req.method == "POST" &&
        (req.path == "/v1/chat/completions" || req.path == "/v1/completions" ||
         req.path == "/v1/responses" || req.path == "/v1/embeddings" ||
         req.path == "/v1/messages" || req.path == "/v1/frame_ingest");

    if (!is_inference) {
        send_json_response(client_fd, 404,
                           make_api_error_body(false, "not_found", "unsupported route: " + req.path),
                           cfg_.cors_origin);
        return;
    }

    const bool anthropic = (req.path == "/v1/messages");
    JsonVal req_json;
    try {
        req_json = JsonParser::parse(req.body);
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

    // Resolve `previous_response_id` BEFORE choosing any default model (Issue #525 invariant).
    bool is_continuation = false;
    StoredResponseEntry prior_entry;
    if (req.path == "/v1/responses" && req_json.has("previous_response_id") &&
        req_json.at("previous_response_id").type == JsonVal::String &&
        !req_json.at("previous_response_id").str.empty()) {
        const auto rr = responses_.resolve(req_json.at("previous_response_id").str,
                                           requested_model, access_scope);
        if (rr.status == ResolveResponseStatus::NotFound) {
            send_json_response(client_fd, 404,
                               make_api_error_body(false, "previous_response_not_found", rr.error),
                               cfg_.cors_origin);
            return;
        }
        if (rr.status == ResolveResponseStatus::ModelMismatch) {
            send_json_response(client_fd, 409,
                               make_api_error_body(false, "response_model_mismatch", rr.error),
                               cfg_.cors_origin);
            return;
        }
        is_continuation = true;
        prior_entry = rr.entry;
        if (requested_model.empty()) requested_model = prior_entry.profile_id;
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

    JsonVal body_for_worker = is_continuation
                                  ? RouterResponsesStore::materialize_continuation_body(req_json, prior_entry)
                                  : req_json;
    const std::string forward_body =
        apply_profile_request_rewrites(body_for_worker, resolved_profile, resolved_profile.canonical_id);

    std::string captured_resp;
    std::string* capture_ptr = (req.path == "/v1/responses") ? &captured_resp : nullptr;
    std::string proxy_err;
    const auto ct_it = req.headers.find("content-type");
    const std::string ct = (ct_it != req.headers.end()) ? ct_it->second : "application/json";

    if (!proxy_http_request(client_fd, handle.port, handle.internal_api_key,
                            req.method, req.target, ct, forward_body,
                            stop_flag_, capture_ptr, proxy_err)) {
        send_json_response(client_fd, 502,
                           make_api_error_body(anthropic, "upstream_error", proxy_err),
                           cfg_.cors_origin);
        return;
    }

    // Persist router-owned `/v1/responses` turn history so continuations survive worker eviction.
    if (req.path == "/v1/responses" && !captured_resp.empty()) {
        try {
            const JsonVal resp_j = JsonParser::parse(captured_resp);
            if (resp_j.type == JsonVal::Object && resp_j.has("id") && resp_j.at("id").type == JsonVal::String) {
                StoredResponseEntry next_e;
                next_e.response_id = resp_j.at("id").str;
                next_e.profile_id = resolved_profile.id;
                next_e.canonical_id = resolved_profile.canonical_id;
                next_e.catalog_revision = worker_rev;
                next_e.access_scope = access_scope;
                next_e.transcript = RouterResponsesStore::build_next_transcript(
                    is_continuation ? prior_entry.transcript : std::vector<JsonVal>{},
                    req_json, resp_j);
                responses_.put(std::move(next_e));
            }
        } catch (...) {
            // Non-JSON or streaming responses are safely skipped.
        }
    }
}

} // namespace xe2::router
