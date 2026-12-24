// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// POSIX socket, scatter/gather send, and HTTP chunked-response helpers shared by
// the P4DX transport bridge. No engine or GPU dependencies.

#include "platform_compat.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <span>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <unistd.h>
#include <vector>

namespace xe2::pd {

inline constexpr size_t kPdMaxHttpHeaderBytes = 16u * 1024u;

namespace detail {

class UniqueFd {
    int fd_ = -1;
public:
    UniqueFd() noexcept = default;
    explicit UniqueFd(int fd) noexcept : fd_(fd) {}
    ~UniqueFd() { reset(); }
    UniqueFd(const UniqueFd&) = delete;
    UniqueFd& operator=(const UniqueFd&) = delete;
    UniqueFd(UniqueFd&& o) noexcept : fd_(o.fd_) { o.fd_ = -1; }
    UniqueFd& operator=(UniqueFd&& o) noexcept { if (this != &o) { reset(); fd_ = o.fd_; o.fd_ = -1; } return *this; }
    int get() const noexcept { return fd_; }
    explicit operator bool() const noexcept { return fd_ >= 0; }
    int release() noexcept { int f = fd_; fd_ = -1; return f; }
    void reset(int next = -1) noexcept { if (fd_ >= 0) xe_close_socket(fd_); fd_ = next; }
};

inline void set_sock_timeouts(int fd, uint32_t io_ms) noexcept {
    const int one = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    const uint32_t eff_ms = (io_ms == 0) ? 1u : io_ms;
    struct timeval tv{(time_t)(eff_ms / 1000u), (suseconds_t)((eff_ms % 1000u) * 1000u)};
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

inline bool send_all(int fd, const uint8_t* data, size_t len, const std::atomic<bool>* cancel = nullptr) noexcept {
    for (size_t off = 0; off < len;) {
        if (cancel && cancel->load(std::memory_order_acquire)) return false;
        const ssize_t n = ::send(fd, data + off, len - off, MSG_NOSIGNAL);
        if (n > 0) off += (size_t)n;
        else if (!(n < 0 && errno == EINTR)) return false;
    }
    return true;
}

inline bool send_str(int fd, const std::string& s, const std::atomic<bool>* cancel = nullptr) noexcept {
    return send_all(fd, reinterpret_cast<const uint8_t*>(s.data()), s.size(), cancel);
}

inline bool sendv_all(int fd, std::vector<struct iovec> iov, const std::atomic<bool>* cancel = nullptr) noexcept {
    size_t idx = 0;
    for (;;) {
        while (idx < iov.size() && iov[idx].iov_len == 0) ++idx;
        if (idx == iov.size()) return true;
        if (cancel && cancel->load(std::memory_order_acquire)) return false;
        const size_t remain = iov.size() - idx;
        struct msghdr msg{};
        msg.msg_iov = iov.data() + idx;
        msg.msg_iovlen = std::min<size_t>(remain, 1024);
        const ssize_t n = ::sendmsg(fd, &msg, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        size_t left = (size_t)n;
        while (left > 0 && idx < iov.size()) {
            if (iov[idx].iov_len == 0) { ++idx; continue; }
            if (left >= iov[idx].iov_len) {
                left -= iov[idx].iov_len;
                iov[idx].iov_len = 0;
                ++idx;
            } else {
                iov[idx].iov_base = static_cast<uint8_t*>(iov[idx].iov_base) + left;
                iov[idx].iov_len -= left;
                left = 0;
            }
        }
    }
}

inline bool send_http_chunkv(int fd, std::vector<struct iovec> iov, const std::atomic<bool>* cancel = nullptr) noexcept {
    size_t total = 0;
    for (const auto& io : iov) {
        if (io.iov_len > SIZE_MAX - total) return false;
        total += io.iov_len;
    }
    if (total == 0) return true;
    char head[32];
    const int hn = std::snprintf(head, sizeof(head), "%zx\r\n", total);
    if (hn <= 0 || (size_t)hn >= sizeof(head)) return false;
    static constexpr char kTail[] = "\r\n";
    std::vector<struct iovec> out;
    out.reserve(iov.size() + 2);
    out.push_back({head, (size_t)hn});
    for (const auto& io : iov) out.push_back(io);
    out.push_back({const_cast<char*>(kTail), 2});
    return sendv_all(fd, std::move(out), cancel);
}

inline bool send_http_chunked_end(int fd, const std::atomic<bool>* cancel = nullptr) noexcept {
    return send_str(fd, "0\r\n\r\n", cancel);
}

class SockReader {
    int fd_ = -1;
    const std::atomic<bool>* cancel_ = nullptr;
    std::vector<uint8_t> buf_{std::vector<uint8_t>(4096)};
    size_t pos_ = 0, len_ = 0;
public:
    explicit SockReader(int fd, const std::atomic<bool>* cancel = nullptr) noexcept : fd_(fd), cancel_(cancel) {}
    bool read_http_head(std::string& head_out, std::string& err) {
        head_out.clear();
        for (;;) {
            const std::string_view sv(reinterpret_cast<const char*>(buf_.data() + pos_), len_ - pos_);
            if (const size_t end = sv.find("\r\n\r\n"); end != std::string_view::npos) {
                head_out.assign(sv.data(), end); pos_ += end + 4u; return true;
            }
            if (len_ - pos_ >= kPdMaxHttpHeaderBytes) { err = "HTTP headers exceed 16 KiB"; return false; }
            if (cancel_ && cancel_->load(std::memory_order_acquire)) { err = "cancelled"; return false; }
            if (pos_ > 0) { if (len_ > pos_) std::memmove(buf_.data(), buf_.data() + pos_, len_ - pos_); len_ -= pos_; pos_ = 0; }
            if (len_ == buf_.size()) buf_.resize(std::min(buf_.size() * 2u, kPdMaxHttpHeaderBytes + 64u));
            const ssize_t r = ::recv(fd_, buf_.data() + len_, buf_.size() - len_, 0);
            if (r > 0) len_ += (size_t)r;
            else if (!(r < 0 && errno == EINTR)) { err = (r == 0) ? "EOF reading HTTP headers" : "HTTP header read failed"; return false; }
        }
    }
    int read_exact(uint8_t* dst, size_t n, bool eof_ok_at_start, std::string& err) {
        for (size_t got = 0; got < n;) {
            if (pos_ < len_) {
                const size_t take = std::min(n - got, len_ - pos_);
                std::memcpy(dst + got, buf_.data() + pos_, take); pos_ += take; got += take; continue;
            }
            if (cancel_ && cancel_->load(std::memory_order_acquire)) { err = "cancelled"; return -1; }
            const bool direct = (n - got) >= buf_.size();
            if (!direct) pos_ = len_ = 0;
            const ssize_t r = ::recv(fd_, direct ? (dst + got) : buf_.data(), direct ? (n - got) : buf_.size(), 0);
            if (r > 0) { if (direct) got += (size_t)r; else len_ = (size_t)r; continue; }
            if (r < 0 && errno == EINTR) continue;
            if (r == 0) { if (got == 0 && eof_ok_at_start) return 0; err = "unexpected EOF"; return -1; }
            err = (errno == EAGAIN || errno == EWOULDBLOCK) ? "socket receive timeout" : "socket receive error";
            return -1;
        }
        return 1;
    }
    bool has_trailing_byte() noexcept {
        if (pos_ < len_) return true;
        struct pollfd pfd{fd_, POLLIN, 0};
        if (::poll(&pfd, 1, 0) <= 0 || !(pfd.revents & POLLIN)) return false;
        uint8_t b = 0;
        return ::recv(fd_, &b, 1, MSG_PEEK | MSG_DONTWAIT) > 0;
    }
};

class ChunkedSockReader {
    SockReader& r_;
    size_t chunk_left_ = 0;
    bool eof_ = false;

    bool read_line(std::string& line, std::string& err) {
        line.clear();
        for (;;) {
            uint8_t c = 0;
            if (r_.read_exact(&c, 1, false, err) != 1) return false;
            if (c == '\r') {
                uint8_t lf = 0;
                if (r_.read_exact(&lf, 1, false, err) != 1) return false;
                if (lf != '\n') { err = "malformed chunked line ending"; return false; }
                return true;
            }
            if (c == '\n' || line.size() >= 1024) { err = "malformed chunked line"; return false; }
            line.push_back((char)c);
        }
    }

    bool read_size(bool& final, std::string& err) {
        final = false;
        std::string line;
        if (!read_line(line, err)) return false;
        const size_t semi = line.find(';');
        if (semi != std::string::npos) line.resize(semi);
        while (!line.empty() && (line.back() == ' ' || line.back() == '\t')) line.pop_back();
        if (line.empty() || line.size() > 16) { err = "invalid chunk size"; return false; }
        size_t value = 0;
        for (char c : line) {
            const uint32_t x = (c >= '0' && c <= '9') ? (uint32_t)(c - '0')
                : (c >= 'a' && c <= 'f') ? (uint32_t)(c - 'a' + 10)
                : (c >= 'A' && c <= 'F') ? (uint32_t)(c - 'A' + 10) : 16u;
            if (x == 16u || value > (SIZE_MAX - x) / 16u) { err = "invalid chunk size"; return false; }
            value = value * 16u + x;
        }
        if (value == 0) {
            for (;;) {
                std::string trailer;
                if (!read_line(trailer, err)) return false;
                if (trailer.empty()) break;
            }
            eof_ = true;
            final = true;
            return true;
        }
        chunk_left_ = value;
        return true;
    }

    bool consume_chunk_crlf(std::string& err) {
        uint8_t crlf[2]{};
        if (r_.read_exact(crlf, 2, false, err) != 1) return false;
        if (crlf[0] != '\r' || crlf[1] != '\n') { err = "missing chunk trailing CRLF"; return false; }
        return true;
    }

public:
    explicit ChunkedSockReader(SockReader& r) noexcept : r_(r) {}

    int read_exact(uint8_t* dst, size_t n, bool eof_ok_at_start, std::string& err) {
        for (size_t got = 0; got < n;) {
            if (eof_) {
                if (got == 0 && eof_ok_at_start) return 0;
                err = "unexpected EOF";
                return -1;
            }
            if (chunk_left_ == 0) {
                bool final = false;
                if (!read_size(final, err)) return -1;
                if (final) continue;
            }
            const size_t take = std::min(n - got, chunk_left_);
            if (r_.read_exact(dst + got, take, false, err) != 1) return -1;
            got += take;
            chunk_left_ -= take;
            if (chunk_left_ == 0 && !consume_chunk_crlf(err)) return -1;
        }
        return 1;
    }
};

inline bool connect_with_timeout(const std::string& host, const std::string& port,
                                 uint32_t connect_ms, uint32_t io_ms, UniqueFd& out_fd, std::string& err) {
    struct addrinfo hints{}; hints.ai_family = AF_UNSPEC; hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* res = nullptr;
    if (::getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0 || !res) {
        err = "failed to resolve prefill peer " + host + ":" + port; return false;
    }
    struct Guard { struct addrinfo* p; ~Guard() { if (p) ::freeaddrinfo(p); } } guard{res};
    for (auto* ai = res; ai != nullptr; ai = ai->ai_next) {
        UniqueFd fd(::socket(ai->ai_family, ai->ai_socktype | SOCK_NONBLOCK | SOCK_CLOEXEC, ai->ai_protocol));
        if (!fd) continue;
        const int rc = ::connect(fd.get(), ai->ai_addr, ai->ai_addrlen);
        if (rc < 0 && errno == EINPROGRESS) {
            struct pollfd pfd{fd.get(), POLLOUT, 0};
            const int pr = ::poll(&pfd, 1, (int)connect_ms);
            if (pr <= 0) { err = (pr == 0) ? "connect timeout" : "connect poll failed"; continue; }
            int so_err = 0; socklen_t sl = sizeof(so_err);
            if (::getsockopt(fd.get(), SOL_SOCKET, SO_ERROR, &so_err, &sl) != 0 || so_err != 0) { err = "connect failed"; continue; }
        } else if (rc < 0) { err = "connect failed"; continue; }
        if (const int fl = ::fcntl(fd.get(), F_GETFL, 0); fl >= 0) (void)::fcntl(fd.get(), F_SETFL, fl & ~O_NONBLOCK);
        set_sock_timeouts(fd.get(), io_ms);
        out_fd = std::move(fd);
        return true;
    }
    if (err.empty()) err = "unable to connect to prefill peer";
    return false;
}

inline bool pooled_connection_reusable(int fd) noexcept {
    struct pollfd pfd{fd, POLLIN, 0};
    const int pr = ::poll(&pfd, 1, 0);
    if (pr < 0 || (pfd.revents & POLLNVAL)) return false;
    if (pfd.revents == 0) return true;
    return (pfd.revents & (POLLIN | POLLHUP | POLLERR)) == 0;
}

} // namespace detail
} // namespace xe2::pd
