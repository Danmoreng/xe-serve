// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Live TCP/HTTP transport bridge for disaggregated Prefill -> Decode ("P4DX v1").
// Pure POSIX sockets, header-only, zero external deps, GPU-free CPU-testable.
// Wire: POST /v1/internal/pd_prefill (PDQ1 LE body + CRC32C, application/x-xe-p4dx-request)
// -> 200 OK (application/x-xe-p4dx; canonical P4DX v1 frames over close-delimited legacy
// streams or reusable HTTP/1.1 chunked keep-alive connections).
// Fail-closed: verifies X-Xe-PD-Key (constant-time), model_hash32, kv_layout, kv_dtype,
// gdn_state_dtype, request_id, slot_epoch, per-frame CRC32C, and PrefillDone canonical
// SHA-256 BEFORE invoking sink.on_commit or returning ok == true.
#include "adaptive_wait.hpp"
#include "proto_common.hpp"
#include "pd_http_io.hpp"
#include "qwen4_pd_scatter.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <mutex>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <set>
#include <span>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace xe2::pd {

inline constexpr uint32_t kPdReqMagic = 0x50445131u; // 'PDQ1'
inline constexpr uint16_t kPdReqVersion = 1;
inline constexpr size_t kPdReqHeaderBytes = 40;
inline constexpr const char* kPdEndpointPath = "/v1/internal/pd_prefill";
inline constexpr const char* kPdMimeRequest = "application/x-xe-p4dx-request";
inline constexpr const char* kPdMimeStream = "application/x-xe-p4dx";

enum class PdRole { None, Prefill, Decode };

struct PdDisaggConfig {
    PdRole role = PdRole::None;
    std::string bind_host = "127.0.0.1";
    uint16_t bind_port = 0;
    std::string prefill_peer;
    uint32_t min_tokens = 512;
    std::string shared_key;
    std::string kv_layout;
    uint32_t connect_timeout_ms = 5000, io_timeout_ms = 30000;
    uint32_t max_frame_bytes = kPdMaxPayloadBytes, max_concurrent_workers = 8, max_request_tokens = 131072;
    int vocab_size = 0; // > 0 enforces strict [0, vocab_size) token bounds before HTTP 200 OK
    bool allow_zero_crc_debug = false;
    bool should_delegate(uint32_t prompt_tokens) const noexcept {
        return role == PdRole::Decode && !prefill_peer.empty() && prompt_tokens >= min_tokens;
    }
};

inline bool is_pd_loopback_host(std::string_view host) noexcept {
    return host == "127.0.0.1" || host == "::1" || host == "[::1]" || host == "localhost";
}

struct PdPrefillRequest {
    uint64_t request_id = 0;
    uint32_t slot_epoch = 0, model_hash32 = 0, kv_dtype = 0, gdn_state_dtype = 0xFFFFFFFFu;
    std::string kv_layout;
    std::vector<int32_t> prompt_ids;
};

struct PdPrefillSink {
    std::function<bool(const PdPrefillStart&, uint64_t, uint32_t)> on_start;
    std::function<bool(const PdKvChunk&, std::span<const uint8_t>)> on_kv_chunk;
    std::function<bool(const PdStateChunk&, std::span<const uint8_t>)> on_state_chunk;
    std::function<void(const PdSnapshot&, uint32_t)> on_commit;
    std::function<void(PdErrorCode, const std::string&)> on_abort;
};

struct PdBridgeResult {
    bool ok = false;
    int http_status = 0;
    PdErrorCode pd_error = PdErrorCode::Ok;
    uint32_t first_token_id = 0xFFFFFFFFu, kv_chunks = 0, state_chunks = 0;
    uint64_t wire_bytes = 0;
    double elapsed_ms = 0.0;
    std::array<uint8_t, 32> snapshot_sha256{};
    std::string error;
    PdSnapshot snapshot;
};

namespace detail {

inline bool has_ctl_chars(const std::string& s) noexcept {
    for (unsigned char c : s) if (c < 0x20u || c == 0x7Fu) return true;
    return false;
}
inline std::string hex_u32(uint32_t v) { char b[16]; std::snprintf(b, sizeof(b), "%08x", v); return b; }

template <typename T>
inline bool parse_int_strict(const std::string& raw, int base, T& out) {
    const std::string s = proto::trim_ascii(raw);
    if (s.empty()) return false;
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), out, base);
    return ec == std::errc{} && ptr == s.data() + s.size();
}

inline bool parse_peer_host_port(const std::string& peer, std::string& host, std::string& port_s) {
    const std::string s = proto::trim_ascii(peer);
    if (s.empty() || has_ctl_chars(s)) return false;
    if (s.front() == '[') {
        const size_t rb = s.find(']');
        if (rb == std::string::npos || rb + 2 >= s.size() || s[rb + 1] != ':') return false;
        host = s.substr(1, rb - 1); port_s = s.substr(rb + 2);
    } else {
        const size_t colon = s.rfind(':');
        if (colon == std::string::npos || colon == 0 || colon + 1 >= s.size() || s.find(':') != colon) return false;
        host = s.substr(0, colon); port_s = s.substr(colon + 1);
    }
    uint32_t p = 0;
    return !host.empty() && parse_int_strict(port_s, 10, p) && p >= 1 && p <= 65535;
}

inline std::vector<uint8_t> encode_pd_request(const PdPrefillRequest& req) {
    if (req.kv_layout.size() > 65535u) throw std::invalid_argument("kv_layout exceeds 65535 bytes");
    std::vector<uint8_t> body;
    body.reserve(req.kv_layout.size() + req.prompt_ids.size() * 4u);
    body.insert(body.end(), req.kv_layout.begin(), req.kv_layout.end());
    for (int32_t tok : req.prompt_ids) pd_put_u32(body, static_cast<uint32_t>(tok));
    std::vector<uint8_t> out;
    out.reserve(kPdReqHeaderBytes + body.size());
    pd_put_u32(out, kPdReqMagic); pd_put_u16(out, kPdReqVersion); pd_put_u16(out, (uint16_t)req.kv_layout.size());
    pd_put_u64(out, req.request_id); pd_put_u32(out, req.slot_epoch); pd_put_u32(out, req.model_hash32);
    pd_put_u32(out, req.kv_dtype); pd_put_u32(out, req.gdn_state_dtype);
    pd_put_u32(out, (uint32_t)req.prompt_ids.size()); pd_put_u32(out, body.empty() ? 0u : xe_crc32c(body));
    out.insert(out.end(), body.begin(), body.end());
    return out;
}

inline bool decode_pd_request(std::span<const uint8_t> raw, uint32_t max_tokens,
                              PdPrefillRequest& out, std::string& err, int vocab_size = 0) {
    if (raw.size() < kPdReqHeaderBytes) { err = "truncated PDQ1 header"; return false; }
    const uint8_t* p = raw.data();
    if (pd_get_u32(p) != kPdReqMagic || pd_get_u16(p + 4) != kPdReqVersion) { err = "bad PDQ1 magic or version"; return false; }
    const uint16_t layout_len = pd_get_u16(p + 6);
    out.request_id = pd_get_u64(p + 8); out.slot_epoch = pd_get_u32(p + 16);
    out.model_hash32 = pd_get_u32(p + 20); out.kv_dtype = pd_get_u32(p + 24); out.gdn_state_dtype = pd_get_u32(p + 28);
    const uint32_t n_toks = pd_get_u32(p + 32), want_crc = pd_get_u32(p + 36);
    if (n_toks > max_tokens) { err = "prompt_ids exceeds max_request_tokens"; return false; }
    const size_t need = (size_t)layout_len + (size_t)n_toks * 4u;
    if (raw.size() - kPdReqHeaderBytes != need) { err = "PDQ1 body length mismatch"; return false; }
    const auto body = raw.subspan(kPdReqHeaderBytes, need);
    if ((body.empty() ? 0u : xe_crc32c(body)) != want_crc) { err = "PDQ1 CRC32C mismatch"; return false; }
    out.kv_layout.assign(reinterpret_cast<const char*>(body.data()), layout_len);
    out.prompt_ids.resize(n_toks);
    for (uint32_t i = 0; i < n_toks; ++i) {
        const int32_t tok = static_cast<int32_t>(pd_get_u32(body.data() + layout_len + (size_t)i * 4u));
        if (tok < 0 || (vocab_size > 0 && tok >= vocab_size)) {
            err = "prompt token ID out of vocabulary range";
            return false;
        }
        out.prompt_ids[i] = tok;
    }
    return true;
}

inline bool parse_http_headers(const std::string& head, std::string& start_line,
                               std::unordered_map<std::string, std::string>& hdrs, std::string& err) {
    hdrs.clear();
    const size_t eol = head.find("\r\n");
    start_line = (eol == std::string::npos) ? head : head.substr(0, eol);
    if (eol == std::string::npos) return !start_line.empty();
    for (size_t pos = eol + 2u; pos < head.size();) {
        const size_t next = head.find("\r\n", pos);
        const std::string line = (next == std::string::npos) ? head.substr(pos) : head.substr(pos, next - pos);
        pos = (next == std::string::npos) ? head.size() : next + 2u;
        const size_t colon = line.find(':');
        if (colon == std::string::npos || colon == 0) { err = "malformed HTTP header"; return false; }
        const std::string key = proto::lower_ascii(proto::trim_ascii(line.substr(0, colon)));
        const std::string val = proto::trim_ascii(line.substr(colon + 1));
        if (key == "content-length" && hdrs.count(key) && hdrs[key] != val) { err = "conflicting Content-Length"; return false; }
        hdrs[key] = val;
    }
    return true;
}

inline std::string mime_essence(const std::string& raw) {
    const size_t semi = raw.find(';');
    return proto::lower_ascii(proto::trim_ascii(semi == std::string::npos ? raw : raw.substr(0, semi)));
}

inline bool http_connection_requests_close(const std::unordered_map<std::string, std::string>& hdrs) {
    const auto it = hdrs.find("connection");
    if (it == hdrs.end()) return false;
    const std::string v = proto::lower_ascii(it->second);
    for (size_t pos = 0; pos <= v.size();) {
        const size_t comma = v.find(',', pos);
        const std::string token = proto::trim_ascii(v.substr(pos, comma == std::string::npos ? comma : comma - pos));
        if (token == "close") return true;
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return false;
}

inline bool send_http_error(int fd, int status, const char* reason, const std::string& msg) noexcept {
    return send_str(fd, "HTTP/1.1 " + std::to_string(status) + " " + reason + "\r\nContent-Type: text/plain\r\nContent-Length: " +
                        std::to_string(msg.size()) + "\r\nConnection: close\r\n\r\n") && (msg.empty() || send_str(fd, msg));
}

} // namespace detail

// Streams P4DX v1 frames directly onto an open worker socket without buffering the whole snapshot.
class PdFrameWriter {
    int fd_ = -1;
    const std::atomic<bool>& stop_flag_;
    bool chunked_ = false;
public:
    PdFrameWriter(int fd, const std::atomic<bool>& stop_flag, bool chunked = false) noexcept
        : fd_(fd), stop_flag_(stop_flag), chunked_(chunked) {}
    bool cancelled() const noexcept { return stop_flag_.load(std::memory_order_acquire); }
    bool send_raw_bytes(std::span<const uint8_t> raw) noexcept {
        if (!chunked_) return detail::send_all(fd_, raw.data(), raw.size(), &stop_flag_);
        std::vector<struct iovec> iov;
        if (!raw.empty()) iov.push_back({const_cast<uint8_t*>(raw.data()), raw.size()});
        return detail::send_http_chunkv(fd_, std::move(iov), &stop_flag_);
    }
    bool send_frame(PdMsgType type, uint64_t request_id, uint32_t slot_epoch,
                    uint32_t flags, std::span<const uint8_t> payload, bool compute_crc = true) {
        std::vector<uint8_t> frame;
        pd_encode_frame(frame, type, request_id, slot_epoch, flags, payload, compute_crc);
        return send_raw_bytes(frame);
    }
    bool send_frame_scatter(PdMsgType type, uint64_t request_id, uint32_t slot_epoch, uint32_t flags,
                            std::span<const uint8_t> payload_prefix, const PdByteSegments& raw,
                            uint64_t raw_offset, uint64_t raw_len, bool compute_crc = true) {
        if (!pd_segments_valid(raw) || payload_prefix.size() > kPdMaxPayloadBytes ||
            raw_len > kPdMaxPayloadBytes - payload_prefix.size()) {
            return false;
        }
        std::vector<std::span<const uint8_t>> parts;
        try {
            pd_segments_append_range(raw, raw_offset, raw_len, parts);
        } catch (...) {
            return false;
        }
        uint32_t crc = 0;
        if (compute_crc) {
            crc = xe_crc32c(payload_prefix.data(), payload_prefix.size(), crc);
            for (const auto& part : parts) crc = xe_crc32c(part.data(), part.size(), crc);
        }
        PdHeader h{};
        h.magic = kPdMagic;
        h.version = kPdVersion;
        h.type = static_cast<uint16_t>(type);
        h.request_id = request_id;
        h.slot_epoch = slot_epoch;
        h.payload_bytes = static_cast<uint32_t>(payload_prefix.size() + raw_len);
        h.crc32c = crc;
        h.flags = flags;
        const auto hraw = pd_header_bytes(h);
        std::vector<struct iovec> iov;
        iov.reserve(parts.size() + 2);
        iov.push_back({const_cast<uint8_t*>(hraw.data()), hraw.size()});
        if (!payload_prefix.empty()) iov.push_back({const_cast<uint8_t*>(payload_prefix.data()), payload_prefix.size()});
        for (const auto& part : parts) iov.push_back({const_cast<uint8_t*>(part.data()), part.size()});
        if (chunked_) return detail::send_http_chunkv(fd_, std::move(iov), &stop_flag_);
        return detail::sendv_all(fd_, std::move(iov), &stop_flag_);
    }

    bool send_snapshot_view(const PdSnapshotView& snap_in, uint64_t request_id, uint32_t slot_epoch,
                            uint32_t max_kv_toks = 1024, uint32_t max_st_bytes = 1024u * 1024u,
                            bool compute_crc = true) {
        if (max_kv_toks == 0 || max_st_bytes == 0) return false;
        PdSnapshotView snap = snap_in;
        uint64_t kv_total = 0, st_total = 0;
        for (const auto& t : snap.kv_tensors) {
            if (!pd_segments_valid(t.data) ||
                t.data.total_bytes != (uint64_t)t.token_count * (uint64_t)t.bytes_per_token) {
                return false;
            }
            kv_total += t.data.total_bytes;
        }
        for (const auto& t : snap.state_tensors) {
            if (!pd_segments_valid(t.data) || t.data.total_bytes > UINT32_MAX) return false;
            st_total += t.data.total_bytes;
        }
        snap.meta.total_kv_bytes = kv_total;
        snap.meta.total_state_bytes = st_total;
        const uint32_t bf = (kv_total > 0 ? kPdFlagKv : 0u) | (st_total > 0 ? kPdFlagGdnState : 0u);
        if (!send_frame(PdMsgType::PrefillStart, request_id, slot_epoch, bf,
                        pd_serialize_prefill_start(snap.meta), compute_crc)) {
            return false;
        }
        uint32_t kv_c = 0, st_c = 0;
        for (const auto& t : snap.kv_tensors) {
            for (uint64_t off64 = 0; off64 < t.token_count; ++kv_c) {
                const uint32_t off = static_cast<uint32_t>(off64);
                const uint32_t cnt = std::min<uint64_t>(max_kv_toks, t.token_count - off64);
                const uint64_t byte_off = (uint64_t)off * t.bytes_per_token;
                const uint64_t byte_len = (uint64_t)cnt * t.bytes_per_token;
                const auto chraw = pd_kv_chunk_header_bytes({t.layer_id, t.kind, off, cnt, t.bytes_per_token, t.fmt});
                if (!send_frame_scatter(PdMsgType::KvChunk, request_id, slot_epoch, kPdFlagKv,
                                        {chraw.data(), chraw.size()}, t.data, byte_off, byte_len, compute_crc)) {
                    return false;
                }
                off64 += cnt;
            }
        }
        for (const auto& t : snap.state_tensors) {
            const uint32_t total = static_cast<uint32_t>(t.data.total_bytes);
            for (uint64_t off64 = 0; off64 < total; ++st_c) {
                const uint32_t off = static_cast<uint32_t>(off64);
                const uint32_t cnt = std::min(max_st_bytes, total - off);
                const auto chraw = pd_state_chunk_header_bytes({t.kind, t.layer_id, off, cnt, total, t.state_dtype});
                if (!send_frame_scatter(PdMsgType::StateChunk, request_id, slot_epoch, kPdFlagGdnState,
                                        {chraw.data(), chraw.size()}, t.data, off, cnt, compute_crc)) {
                    return false;
                }
                off64 += cnt;
            }
        }
        PdPrefillDone done{kv_total, st_total, kv_c, st_c, snap.first_token_id, 0u, {}};
        const auto sha = pd_snapshot_view_digest(snap);
        std::memcpy(done.snapshot_sha256, sha.data(), 32);
        return send_frame(PdMsgType::PrefillDone, request_id, slot_epoch, bf | kPdFlagLastChunk,
                          pd_serialize_prefill_done(done), compute_crc);
    }

    bool send_snapshot(const PdSnapshot& snap_in, uint64_t request_id, uint32_t slot_epoch,
                       uint32_t max_kv_toks = 1024, uint32_t max_st_bytes = 1024u * 1024u, bool compute_crc = true) {
        PdPrefillStart meta = snap_in.meta;
        uint64_t kv_total = 0, st_total = 0;
        for (const auto& t : snap_in.kv_tensors) {
            if (t.data.size() != (uint64_t)t.token_count * (uint64_t)t.bytes_per_token) return false;
            kv_total += t.data.size();
        }
        for (const auto& t : snap_in.state_tensors) st_total += t.data.size();
        meta.total_kv_bytes = kv_total;
        meta.total_state_bytes = st_total;
        const auto view = pd_snapshot_view_from(snap_in, meta);
        return send_snapshot_view(view, request_id, slot_epoch, max_kv_toks, max_st_bytes, compute_crc);
    }

};

class PdPrefillWorkerServer {
public:
    using Handler = std::function<bool(const PdPrefillRequest&, PdFrameWriter&, std::string& err)>;
    PdPrefillWorkerServer(PdDisaggConfig cfg, PdExpectedModel expected, Handler handler)
        : cfg_(std::move(cfg)), expected_(expected), handler_(std::move(handler)) {}
    ~PdPrefillWorkerServer() { stop(); }
    PdPrefillWorkerServer(const PdPrefillWorkerServer&) = delete;
    PdPrefillWorkerServer& operator=(const PdPrefillWorkerServer&) = delete;

    uint16_t bound_port() const noexcept { return bound_port_.load(std::memory_order_acquire); }
    bool running() const noexcept { return running_.load(std::memory_order_acquire); }
    uint64_t accepted_connections() const noexcept { return accepted_connections_.load(std::memory_order_acquire); }
    // Async-signal-safe stop trigger; call stop() outside signal context to join worker threads.
    void request_stop() noexcept {
        stopping_.store(true, std::memory_order_release);
        wake_fd_.signal();
    }

    bool start(std::string& err) {
        if (running_.load(std::memory_order_acquire)) { err = "server already running"; return false; }
        if (!handler_ || detail::has_ctl_chars(cfg_.shared_key) || detail::has_ctl_chars(cfg_.kv_layout) ||
            (cfg_.shared_key.empty() && !is_pd_loopback_host(cfg_.bind_host))) {
            err = cfg_.shared_key.empty() && !is_pd_loopback_host(cfg_.bind_host)
                      ? "non-loopback PD bind requires a non-empty shared key"
                      : "invalid PD server config";
            return false;
        }
        struct addrinfo hints{}; hints.ai_family = AF_UNSPEC; hints.ai_socktype = SOCK_STREAM; hints.ai_flags = AI_PASSIVE;
        struct addrinfo* res = nullptr;
        const std::string port_s = std::to_string(cfg_.bind_port);
        if (::getaddrinfo(cfg_.bind_host.empty() ? nullptr : cfg_.bind_host.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) {
            err = "failed to resolve bind host " + cfg_.bind_host; return false;
        }
        struct Guard { struct addrinfo* p; ~Guard() { if (p) ::freeaddrinfo(p); } } guard{res};
        detail::UniqueFd lfd;
        for (auto* ai = res; ai != nullptr; ai = ai->ai_next) {
            detail::UniqueFd fd(::socket(ai->ai_family, ai->ai_socktype | SOCK_CLOEXEC, ai->ai_protocol));
            if (!fd) continue;
            const int one = 1; (void)::setsockopt(fd.get(), SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
            if (::bind(fd.get(), ai->ai_addr, ai->ai_addrlen) == 0 && ::listen(fd.get(), 64) == 0) { lfd = std::move(fd); break; }
        }
        if (!lfd) { err = "bind/listen failed: " + std::string(std::strerror(errno)); return false; }
        struct sockaddr_storage ss{}; socklen_t sl = sizeof(ss);
        if (::getsockname(lfd.get(), reinterpret_cast<struct sockaddr*>(&ss), &sl) != 0) { err = "getsockname failed"; return false; }
        bound_port_.store(ss.ss_family == AF_INET ? ntohs(reinterpret_cast<struct sockaddr_in*>(&ss)->sin_port)
                                                  : ntohs(reinterpret_cast<struct sockaddr_in6*>(&ss)->sin6_port), std::memory_order_release);
        listen_fd_ = lfd.release();
        stopping_.store(false, std::memory_order_release);
        running_.store(true, std::memory_order_release);
        accept_thread_ = std::thread([this] { accept_loop(); });
        return true;
    }

    void stop() {
        stopping_.store(true, std::memory_order_release);
        wake_fd_.signal();
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (listen_fd_ >= 0) ::shutdown(listen_fd_, SHUT_RDWR);
            for (int cfd : active_fds_) ::shutdown(cfd, SHUT_RDWR);
        }
        if (accept_thread_.joinable()) accept_thread_.join();
        std::vector<std::unique_ptr<WorkerSlot>> workers;
        {
            std::lock_guard<std::mutex> lk(mu_);
            workers.swap(workers_);
            if (listen_fd_ >= 0) { ::close(listen_fd_); listen_fd_ = -1; }
        }
        for (auto& w : workers) if (w && w->th.joinable()) w->th.join();
        wake_fd_.drain();
        running_.store(false, std::memory_order_release);
    }

private:
    struct WorkerSlot {
        std::thread th;
        std::atomic<bool> done{false};
    };

    // Admission-time reap: refuse to scan or admit once stop was requested, so a connection
    // accepted concurrently with shutdown is closed instead of being assigned a worker.
    bool reap_for_admission_locked(std::vector<std::unique_ptr<WorkerSlot>>& out) {
        if (stopping_.load(std::memory_order_acquire)) return false;
        reap_finished_workers_locked(out);
        return true;
    }

    void reap_finished_workers_locked(std::vector<std::unique_ptr<WorkerSlot>>& out) {
        for (auto it = workers_.begin(); it != workers_.end();) {
            if (!*it || (*it)->done.load(std::memory_order_acquire)) {
                out.push_back(std::move(*it));
                it = workers_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void accept_loop() {
        while (!stopping_.load(std::memory_order_acquire)) {
            std::vector<std::unique_ptr<WorkerSlot>> reaped;
            int lfd = -1;
            {
                std::lock_guard<std::mutex> lk(mu_);
                lfd = listen_fd_;
                reap_finished_workers_locked(reaped);
            }
            for (auto& w : reaped) if (w && w->th.joinable()) w->th.join();
            reaped.clear();
            if (lfd < 0) break;
            struct pollfd pfds[2] = {{lfd, POLLIN, 0}, {wake_fd_.fd(), POLLIN, 0}};
            const nfds_t nfds = wake_fd_.valid() ? 2u : 1u;
            const int poll_ms = wake_fd_.valid() ? -1 : 50;
            const int pr = ::poll(pfds, nfds, poll_ms);
            if (wake_fd_.valid() && (pfds[1].revents & POLLIN)) wake_fd_.drain();
            if (pr <= 0 || !(pfds[0].revents & POLLIN)) continue;
            const int cfd = ::accept4(lfd, nullptr, nullptr, SOCK_CLOEXEC);
            if (cfd < 0) { if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue; break; }
            accepted_connections_.fetch_add(1, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!reap_for_admission_locked(reaped)) { ::close(cfd); break; }
                if (active_workers_ >= cfg_.max_concurrent_workers) {
                    detail::set_sock_timeouts(cfd, 1000);
                    (void)detail::send_http_error(cfd, 503, "Service Unavailable", "PD worker saturated");
                    ::close(cfd);
                } else {
                    active_fds_.insert(cfd); ++active_workers_;
                    try {
                        workers_.reserve(workers_.size() + 1);
                        auto slot = std::make_unique<WorkerSlot>();
                        WorkerSlot* raw_slot = slot.get();
                        slot->th = std::thread([this, cfd, raw_slot] {
                            handle_client(cfd);
                            raw_slot->done.store(true, std::memory_order_release);
                            wake_fd_.signal();
                        });
                        workers_.push_back(std::move(slot));
                    } catch (...) {
                        active_fds_.erase(cfd); --active_workers_; ::close(cfd);
                    }
                }
            }
            for (auto& w : reaped) if (w && w->th.joinable()) w->th.join();
        }
    }

    void handle_client(int raw_fd) {
        detail::UniqueFd fd(raw_fd);
        struct Guard {
            PdPrefillWorkerServer* s; int cfd;
            ~Guard() { std::lock_guard<std::mutex> lk(s->mu_); s->active_fds_.erase(cfd); --s->active_workers_; }
        } guard{this, raw_fd};
        auto reply_err = [&](int st, const char* r, const std::string& m) { (void)detail::send_http_error(raw_fd, st, r, m); };
        try {
            detail::set_sock_timeouts(raw_fd, cfg_.io_timeout_ms);
            detail::SockReader reader(raw_fd, &stopping_);
            for (;;) {
                std::string head, start_line, err;
                if (!reader.read_http_head(head, err)) return;
                std::unordered_map<std::string, std::string> hdrs;
                if (!detail::parse_http_headers(head, start_line, hdrs, err)) return reply_err(400, "Bad Request", err);
                const size_t sp1 = start_line.find(' '), sp2 = (sp1 == std::string::npos) ? std::string::npos : start_line.find(' ', sp1 + 1);
                if (sp1 == std::string::npos || sp2 == std::string::npos) return reply_err(400, "Bad Request", "malformed request line");
                const std::string method = start_line.substr(0, sp1), path = start_line.substr(sp1 + 1, sp2 - sp1 - 1);
                const bool http11 = start_line.compare(sp2 + 1, std::string::npos, "HTTP/1.1") == 0;
                if (method == "GET" && path == "/health") {
                    const std::string b = "{\"status\":\"ok\",\"role\":\"prefill\"}";
                    (void)detail::send_str(raw_fd, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                                           std::to_string(b.size()) + "\r\nConnection: close\r\n\r\n" + b);
                    return;
                }
                if (method != "POST" || path != kPdEndpointPath) return reply_err(404, "Not Found", "unknown PD endpoint");
                if (!cfg_.shared_key.empty()) {
                    auto it = hdrs.find("x-xe-pd-key");
                    if (it == hdrs.end() || !proto::constant_time_equal(proto::trim_ascii(it->second), cfg_.shared_key))
                        return reply_err(401, "Unauthorized", "invalid X-Xe-PD-Key");
                }
                if (auto ct = hdrs.find("content-type"); ct == hdrs.end() || detail::mime_essence(ct->second) != kPdMimeRequest)
                    return reply_err(415, "Unsupported Media Type", "expected application/x-xe-p4dx-request");
                uint64_t body_len = 0;
                const uint64_t max_body = kPdReqHeaderBytes + 65535u + (uint64_t)cfg_.max_request_tokens * 4u;
                if (auto cl = hdrs.find("content-length"); cl == hdrs.end() || !detail::parse_int_strict(cl->second, 10, body_len))
                    return reply_err(400, "Bad Request", "missing or invalid Content-Length");
                if (body_len > max_body) return reply_err(413, "Payload Too Large", "PD request body exceeds limit");
                std::vector<uint8_t> body(body_len);
                if (body_len > 0 && reader.read_exact(body.data(), body.size(), false, err) != 1) return reply_err(400, "Bad Request", err);
                PdPrefillRequest req;
                if (!detail::decode_pd_request(body, cfg_.max_request_tokens, req, err, cfg_.vocab_size)) return reply_err(400, "Bad Request", err);
                if (auto mh = hdrs.find("x-xe-pd-model-hash"); mh != hdrs.end()) {
                    uint32_t hh = 0;
                    if (!detail::parse_int_strict(mh->second, 16, hh) || hh != req.model_hash32) return reply_err(409, "Conflict", "model hash header mismatch");
                }
                if (req.model_hash32 != expected_.model_hash32) return reply_err(409, "Conflict", "model_identity_hash mismatch");
                if (req.kv_dtype != expected_.kv_dtype) return reply_err(409, "Conflict", "kv_dtype mismatch");
                if (!cfg_.kv_layout.empty() && req.kv_layout != cfg_.kv_layout) return reply_err(409, "Conflict", "kv_layout mismatch");
                if (auto lh = hdrs.find("x-xe-pd-kv-layout"); lh != hdrs.end()) {
                    const std::string lval = proto::trim_ascii(lh->second);
                    if (lval != req.kv_layout || (!cfg_.kv_layout.empty() && lval != cfg_.kv_layout)) return reply_err(409, "Conflict", "kv_layout header mismatch");
                }
                if (auto gh = hdrs.find("x-xe-pd-gdn-dtype"); gh != hdrs.end()) {
                    uint32_t gv = 0;
                    if (!detail::parse_int_strict(gh->second, 10, gv) || gv != req.gdn_state_dtype) return reply_err(409, "Conflict", "gdn_state_dtype header mismatch");
                }
                if (expected_.expected_gdn_state_dtype != 0xFFFFFFFFu && req.gdn_state_dtype != expected_.expected_gdn_state_dtype)
                    return reply_err(409, "Conflict", "gdn_state_dtype mismatch");
                const bool chunked_stream = hdrs.count("x-xe-pd-chunked") && proto::trim_ascii(hdrs["x-xe-pd-chunked"]) == "1";
                const bool keep_alive = chunked_stream && http11 && !detail::http_connection_requests_close(hdrs) &&
                                        !stopping_.load(std::memory_order_acquire);
                const std::string conn = keep_alive ? "keep-alive" : "close";
                std::string rsp = "HTTP/1.1 200 OK\r\nContent-Type: application/x-xe-p4dx\r\nCache-Control: no-store\r\n";
                if (chunked_stream) rsp += "Transfer-Encoding: chunked\r\n";
                rsp += "Connection: " + conn + "\r\n\r\n";
                if (!detail::send_str(raw_fd, rsp, &stopping_)) return;
                PdFrameWriter writer(raw_fd, stopping_, chunked_stream);
                std::string herr;
                bool handler_ok = handler_(req, writer, herr);
                if (handler_ok && chunked_stream && !detail::send_http_chunked_end(raw_fd, &stopping_)) handler_ok = false;
                if (!handler_ok || !keep_alive) return;
            }
        } catch (...) {}
    }

    PdDisaggConfig cfg_;
    PdExpectedModel expected_;
    Handler handler_;
    std::atomic<bool> stopping_{false}, running_{false};
    std::atomic<uint16_t> bound_port_{0};
    std::atomic<uint64_t> accepted_connections_{0};
    WakeEventFd wake_fd_;
    std::mutex mu_;
    int listen_fd_ = -1;
    uint32_t active_workers_ = 0;
    std::set<int> active_fds_;
    std::vector<std::unique_ptr<WorkerSlot>> workers_;
    std::thread accept_thread_;
};

class PdPrefillClient {
public:
    PdPrefillClient(PdDisaggConfig cfg, PdExpectedModel expected) : cfg_(std::move(cfg)), expected_(expected) {}
    bool should_delegate(uint32_t prompt_tokens) const noexcept { return cfg_.should_delegate(prompt_tokens); }

    PdBridgeResult request_prefill(const PdPrefillRequest& req, const PdPrefillSink& sink = {},
                                   const std::atomic<bool>* cancel = nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        PdBridgeResult res;
        auto fail = [&](PdErrorCode pe, const std::string& msg) {
            res.ok = false; res.pd_error = pe; res.error = msg; res.snapshot = {};
            res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (sink.on_abort) sink.on_abort(pe, msg);
            return res;
        };
        if (detail::has_ctl_chars(cfg_.shared_key) || detail::has_ctl_chars(req.kv_layout))
            return fail(PdErrorCode::InvalidField, "control character in PD header value");
        std::string host, port, err;
        if (!detail::parse_peer_host_port(cfg_.prefill_peer, host, port))
            return fail(PdErrorCode::InvalidField, "invalid prefill_peer (expected host:port)");
        std::vector<uint8_t> body;
        try { body = detail::encode_pd_request(req); }
        catch (const std::exception& e) { return fail(PdErrorCode::InvalidField, e.what()); }

        detail::UniqueFd fd;
        {
            std::lock_guard<std::mutex> pool_lock(pool_mu_);
            if (pool_fd_) {
                if (detail::pooled_connection_reusable(pool_fd_.get())) fd = std::move(pool_fd_);
                else pool_fd_.reset();
            }
        }
        if (!fd && !detail::connect_with_timeout(host, port, cfg_.connect_timeout_ms, cfg_.io_timeout_ms, fd, err))
            return fail(PdErrorCode::TruncatedFrame, err);
        std::string hreq = "POST " + std::string(kPdEndpointPath) + " HTTP/1.1\r\nHost: " + cfg_.prefill_peer +
            "\r\nContent-Type: " + std::string(kPdMimeRequest) + "\r\nAccept: " + std::string(kPdMimeStream) +
            "\r\nContent-Length: " + std::to_string(body.size()) + "\r\nX-Xe-PD-Model-Hash: " + detail::hex_u32(req.model_hash32) +
            "\r\nX-Xe-PD-Chunked: 1\r\nConnection: keep-alive\r\n";
        if (!req.kv_layout.empty()) hreq += "X-Xe-PD-KV-Layout: " + req.kv_layout + "\r\n";
        if (req.gdn_state_dtype != 0xFFFFFFFFu) hreq += "X-Xe-PD-GDN-Dtype: " + std::to_string(req.gdn_state_dtype) + "\r\n";
        if (!cfg_.shared_key.empty()) hreq += "X-Xe-PD-Key: " + cfg_.shared_key + "\r\n";
        hreq += "\r\n";
        if (!detail::send_str(fd.get(), hreq, cancel) || (!body.empty() && !detail::send_all(fd.get(), body.data(), body.size(), cancel)))
            return fail(PdErrorCode::TruncatedFrame, "failed sending PD prefill request");

        detail::SockReader reader(fd.get(), cancel);
        std::string head, sline;
        if (!reader.read_http_head(head, err)) return fail(PdErrorCode::TruncatedFrame, err);
        std::unordered_map<std::string, std::string> hdrs;
        if (!detail::parse_http_headers(head, sline, hdrs, err)) return fail(PdErrorCode::InvalidField, err);
        const size_t sp1 = sline.find(' ');
        if (sline.rfind("HTTP/1.", 0) != 0 || sp1 != 8 || (sline[7] != '0' && sline[7] != '1') || sp1 + 4 > sline.size() ||
            sline[sp1 + 1] < '1' || sline[sp1 + 1] > '5' ||
            sline[sp1 + 2] < '0' || sline[sp1 + 2] > '9' ||
            sline[sp1 + 3] < '0' || sline[sp1 + 3] > '9' ||
            (sp1 + 4 < sline.size() && sline[sp1 + 4] != ' '))
            return fail(PdErrorCode::InvalidField, "malformed HTTP status line");
        res.http_status = (sline[sp1 + 1] - '0') * 100 + (sline[sp1 + 2] - '0') * 10 + (sline[sp1 + 3] - '0');
        if (res.http_status != 200) return fail(PdErrorCode::UnexpectedSequence, "prefill peer HTTP " + std::to_string(res.http_status));
        if (auto ct = hdrs.find("content-type"); ct == hdrs.end() || detail::mime_essence(ct->second) != kPdMimeStream)
            return fail(PdErrorCode::InvalidField, "unexpected Content-Type");
        bool chunked = false;
        if (auto te = hdrs.find("transfer-encoding"); te != hdrs.end()) {
            if (proto::lower_ascii(proto::trim_ascii(te->second)) != "chunked")
                return fail(PdErrorCode::InvalidField, "unsupported Transfer-Encoding");
            chunked = true;
        }
        bool has_cl = false; uint64_t want_cl = 0;
        if (auto cl = hdrs.find("content-length"); cl != hdrs.end()) {
            if (!detail::parse_int_strict(cl->second, 10, want_cl)) return fail(PdErrorCode::InvalidField, "invalid Content-Length");
            has_cl = true;
        }
        if (chunked && has_cl) return fail(PdErrorCode::InvalidField, "chunked response cannot carry Content-Length");
        const uint32_t max_pay = std::min(kPdMaxPayloadBytes, cfg_.max_frame_bytes);
        PdDecodeConsumer consumer(expected_);
        consumer.stream_begin();
        std::vector<uint8_t> payload;
        uint8_t hbuf[sizeof(PdHeader)];
        detail::ChunkedSockReader chunk_reader(reader);
        auto read_stream_exact = [&](uint8_t* dst, size_t n, bool eof_ok, std::string& read_err) {
            return chunked ? chunk_reader.read_exact(dst, n, eof_ok, read_err)
                           : reader.read_exact(dst, n, eof_ok, read_err);
        };
        auto abort_fail = [&](PdErrorCode pe, const std::string& m) { consumer.stream_abort(pe); return fail(pe, m); };
        for (;;) {
            if (has_cl && res.wire_bytes == want_cl) break;
            const int hrc = read_stream_exact(hbuf, sizeof(hbuf), true, err);
            if (hrc == 0) break;
            if (hrc < 0) return abort_fail(PdErrorCode::TruncatedFrame, err);
            const PdHeader hdr = pd_decode_header_raw(hbuf);
            if (hdr.magic != kPdMagic) return abort_fail(PdErrorCode::BadMagic, "bad P4DX magic");
            if (hdr.version != kPdVersion) return abort_fail(PdErrorCode::UnsupportedVersion, "unsupported P4DX version");
            if (!pd_msg_type_valid(hdr.type)) return abort_fail(PdErrorCode::UnknownMsgType, "unknown P4DX type");
            if (hdr.payload_bytes > max_pay) return abort_fail(PdErrorCode::PayloadTooLarge, "P4DX payload too large");
            res.wire_bytes += sizeof(PdHeader) + (uint64_t)hdr.payload_bytes;
            if (has_cl && res.wire_bytes > want_cl) return abort_fail(PdErrorCode::TruncatedFrame, "exceeds Content-Length");
            payload.resize(hdr.payload_bytes);
            if (hdr.payload_bytes > 0 && read_stream_exact(payload.data(), payload.size(), false, err) != 1)
                return abort_fail(PdErrorCode::TruncatedFrame, err);
            const std::span<const uint8_t> pspan(payload.data(), payload.size());
            if (hdr.payload_bytes == 0 ? (hdr.crc32c != 0u)
                : (hdr.crc32c == 0u ? !cfg_.allow_zero_crc_debug : hdr.crc32c != xe_crc32c(pspan)))
                return abort_fail(hdr.crc32c == 0u ? PdErrorCode::CrcMissing : PdErrorCode::CrcMismatch, "frame CRC32C check failed");
            if (const PdErrorCode frc = consumer.stream_push_frame(hdr, pspan); frc != PdErrorCode::Ok)
                return fail(frc, std::string("P4DX rejected: ") + pd_error_name(frc));
            const auto type = static_cast<PdMsgType>(hdr.type);
            if (type == PdMsgType::PrefillStart) {
                if (consumer.request_id() != req.request_id || consumer.slot_epoch() != req.slot_epoch)
                    return abort_fail(PdErrorCode::RequestIdMismatch, "request_id or slot_epoch mismatch");
                if (sink.on_start) {
                    PdPrefillStart st{}; (void)pd_deserialize_prefill_start(pspan, st);
                    if (!sink.on_start(st, hdr.request_id, hdr.slot_epoch)) return abort_fail(PdErrorCode::UnexpectedSequence, "sink rejected PrefillStart");
                }
            } else if (type == PdMsgType::KvChunk) {
                ++res.kv_chunks;
                if (sink.on_kv_chunk) {
                    PdKvChunk ch{}; std::span<const uint8_t> raw; (void)pd_deserialize_kv_chunk(pspan, ch, raw);
                    if (!sink.on_kv_chunk(ch, raw)) return abort_fail(PdErrorCode::UnexpectedSequence, "sink rejected KvChunk");
                }
            } else if (type == PdMsgType::StateChunk) {
                ++res.state_chunks;
                if (sink.on_state_chunk) {
                    PdStateChunk ch{}; std::span<const uint8_t> raw; (void)pd_deserialize_state_chunk(pspan, ch, raw);
                    if (!sink.on_state_chunk(ch, raw)) return abort_fail(PdErrorCode::UnexpectedSequence, "sink rejected StateChunk");
                }
            } else if (type == PdMsgType::PrefillDone) {
                if (has_cl && res.wire_bytes != want_cl)
                    return abort_fail(PdErrorCode::UnexpectedSequence, "trailing bytes after PrefillDone");
                if (chunked) {
                    uint8_t extra = 0;
                    const int xrc = read_stream_exact(&extra, 1, true, err);
                    if (xrc != 0) {
                        return abort_fail(xrc > 0 ? PdErrorCode::UnexpectedSequence : PdErrorCode::TruncatedFrame,
                                          xrc > 0 ? "trailing bytes after PrefillDone" : err);
                    }
                    if (reader.has_trailing_byte())
                        return abort_fail(PdErrorCode::UnexpectedSequence, "trailing bytes after chunked response");
                } else if (!has_cl && reader.has_trailing_byte()) {
                    return abort_fail(PdErrorCode::UnexpectedSequence, "trailing bytes after PrefillDone");
                }
                break;
            }
        }
        if (const PdErrorCode drc = consumer.stream_finish(); drc != PdErrorCode::Ok)
            return fail(drc, std::string("P4DX incomplete: ") + pd_error_name(drc));
        res.ok = true; res.pd_error = PdErrorCode::Ok; res.snapshot = consumer.snapshot();
        res.first_token_id = res.snapshot.first_token_id; res.snapshot_sha256 = consumer.last_digest();
        res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!detail::http_connection_requests_close(hdrs)) {
            std::lock_guard<std::mutex> pool_lock(pool_mu_);
            if (!pool_fd_) pool_fd_ = std::move(fd);
        }
        if (sink.on_commit) sink.on_commit(res.snapshot, res.first_token_id);
        return res;
    }

private:
    PdDisaggConfig cfg_;
    PdExpectedModel expected_;
    std::mutex pool_mu_;
    detail::UniqueFd pool_fd_;
};

} // namespace xe2::pd
