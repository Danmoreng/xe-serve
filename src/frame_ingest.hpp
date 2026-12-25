// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "qwen4_spatial_patch_cache.hpp"
#include "qwen4_vision.hpp"
#include "sha256.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <cerrno>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#endif

namespace xe2 {

// Binary wire header for local Unix-domain socket frame ingestion (little-endian, 32 bytes).
// Payload layout immediately after header:
//   [session_id: session_len bytes UTF-8] [frame_data: payload_bytes bytes]
// Response layout:
//   [uint32_t resp_len_le] [UTF-8 JSON response body]
struct alignas(4) FrameWireHeader {
    char     magic[4];      // "XEF1"
    uint16_t op;            // 1 = INGEST_RAW, 2 = INGEST_ENCODED, 3 = DROP_SESSION
    uint16_t flags;         // bit0 = sparse_delta, bit1 = force_full, bit2 = async
    uint32_t width;
    uint32_t height;
    uint32_t stride_bytes;
    uint32_t pixel_fmt;     // 0 = RGB24, 1 = RGBX32, 2 = BGRX32
    uint32_t session_len;
    uint32_t payload_bytes;
};
static_assert(sizeof(FrameWireHeader) == 32, "FrameWireHeader must be exactly 32 bytes");

namespace frame_wire {
inline constexpr uint16_t kOpIngestRaw     = 1;
inline constexpr uint16_t kOpIngestEncoded = 2;
inline constexpr uint16_t kOpDropSession   = 3;

inline constexpr uint16_t kFlagSparseDelta = 1u << 0;
inline constexpr uint16_t kFlagForceFull   = 1u << 1;
inline constexpr uint16_t kFlagAsync       = 1u << 2;

inline constexpr uint32_t kMaxSessionBytes = 256u;
inline constexpr uint32_t kMaxPayloadBytes = 64u * 1024u * 1024u; // 64 MiB

inline bool parse_frame_uri(std::string_view url, std::string& out_frame_id) {
    constexpr std::string_view kPrefix = "xe-frame://";
    if (url.size() <= kPrefix.size() || url.substr(0, kPrefix.size()) != kPrefix) return false;
    out_frame_id.assign(url.substr(kPrefix.size()));
    return !out_frame_id.empty();
}

inline bool validate_header(const FrameWireHeader& hdr, std::string& err) {
    if (std::memcmp(hdr.magic, "XEF1", 4) != 0) {
        err = "Invalid XEF1 magic";
        return false;
    }
    if (hdr.op != kOpIngestRaw && hdr.op != kOpIngestEncoded && hdr.op != kOpDropSession) {
        err = "Unsupported XEF1 op";
        return false;
    }
    if (hdr.session_len > kMaxSessionBytes) {
        err = "session_id exceeds 256 bytes";
        return false;
    }
    if (hdr.payload_bytes > kMaxPayloadBytes) {
        err = "frame payload exceeds 64 MiB limit";
        return false;
    }
    if (hdr.op == kOpIngestRaw) {
        if (hdr.pixel_fmt > 2u) {
            err = "pixel_fmt must be 0 (RGB24), 1 (RGBX32), or 2 (BGRX32)";
            return false;
        }
        if (hdr.width == 0 || hdr.height == 0 || hdr.width > 16384u || hdr.height > 16384u) {
            err = "raw frame dimensions out of bounds";
            return false;
        }
        const uint64_t ch = (hdr.pixel_fmt == 0u) ? 3u : 4u;
        const uint64_t stride = hdr.stride_bytes ? (uint64_t)hdr.stride_bytes : (uint64_t)hdr.width * ch;
        if (stride < (uint64_t)hdr.width * ch || stride * (uint64_t)hdr.height > (uint64_t)hdr.payload_bytes) {
            err = "raw frame payload smaller than height * stride";
            return false;
        }
    }
    return true;
}

inline bool parse_pixel_format(std::string_view name, RawPixelFormat& out) {
    if (name == "rgb24" || name == "RGB24" || name == "rgb") { out = RawPixelFormat::Rgb24; return true; }
    if (name == "rgbx32" || name == "RGBX32" || name == "rgba" || name == "RGBA") { out = RawPixelFormat::Rgbx32; return true; }
    if (name == "bgrx32" || name == "BGRX32" || name == "bgra" || name == "BGRA") { out = RawPixelFormat::Bgrx32; return true; }
    return false;
}
} // namespace frame_wire

struct IngestedFrame {
    std::string frame_id;
    int grid_h = 0;
    int grid_w = 0;
    int num_tokens = 0;
    int full_tokens = 0;
    bool sparse = false;
    std::vector<int32_t> sparse_tile_ids;
    Qwen4ImageCache::Embeddings embeds_bf16;
    Sha256Digest digest{};
    Qwen4VisionTiming timing{};
    std::string error;
    bool ok = false;
};

struct FrameIngestJobSpec {
    bool is_raw = true;
    std::string session_id;
    int width = 0;
    int height = 0;
    int stride_bytes = 0;
    RawPixelFormat fmt = RawPixelFormat::Rgb24;
    bool sparse_delta = true;
    bool force_full = false;
    std::vector<uint8_t> payload;
};

// Bounded LRU store + single background worker for async frame pre-ingestion (OP_INGEST_FRAME).
// Decouples pixel upload + GPU dirty-tile diff + ViT encoding from /v1/chat/completions so
// clients can pipeline frame ingestion behind OS UI action execution.
class FrameIngestStore {
public:
    using ExecuteFn = std::function<bool(const FrameIngestJobSpec&, SpatialIngestResult&, std::string&)>;
    using DropSessionFn = std::function<void(const std::string&)>;

    explicit FrameIngestStore(ExecuteFn executor, DropSessionFn drop_fn = {},
                              size_t max_frames = 64, size_t max_bytes = 512ULL << 20)
        : executor_(std::move(executor)),
          drop_fn_(std::move(drop_fn)),
          max_frames_(std::max<size_t>(1, max_frames)),
          max_bytes_(std::max<size_t>(16ULL << 20, max_bytes)) {
        worker_ = std::thread([this] { worker_loop(); });
    }

    ~FrameIngestStore() {
        stop();
    }

    FrameIngestStore(const FrameIngestStore&) = delete;
    FrameIngestStore& operator=(const FrameIngestStore&) = delete;

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopped_) return;
            stopped_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    void drop_session(const std::string& session_id) {
        if (drop_fn_) drop_fn_(session_id);
    }

    // Enqueue a frame for ingestion. When async == true, returns frame_id immediately;
    // when async == false, blocks until ingest finishes and populates *out_result (if non-null).
    std::string submit(FrameIngestJobSpec spec, bool async, IngestedFrame* out_result = nullptr) {
        auto slot = std::make_shared<Slot>();
        std::string fid;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const uint64_t seq = ++next_id_;
            fid = "f_" + std::to_string(seq);
            slot->frame.frame_id = fid;
            slot->spec = std::move(spec);
            lru_.push_front(slot);
            index_[fid] = lru_.begin();
            evict_locked();
            queue_.push_back(slot);
        }
        cv_.notify_one();

        if (!async) {
            std::unique_lock<std::mutex> lk(slot->mu);
            slot->cv.wait(lk, [&] { return slot->done; });
            if (out_result) *out_result = slot->frame;
        }
        return fid;
    }

    // Resolve a previously submitted frame_id, waiting if async ingest is still running.
    bool resolve(std::string_view frame_id, IngestedFrame& out, std::string& err) {
        std::shared_ptr<Slot> slot;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = index_.find(std::string(frame_id));
            if (it == index_.end()) {
                err = "Unknown or evicted xe-frame id: " + std::string(frame_id);
                return false;
            }
            lru_.splice(lru_.begin(), lru_, it->second);
            slot = *it->second;
        }
        {
            std::unique_lock<std::mutex> lk(slot->mu);
            slot->cv.wait(lk, [&] { return slot->done; });
            out = slot->frame;
        }
        if (!out.ok) {
            err = out.error.empty() ? "Frame ingest failed" : out.error;
            return false;
        }
        return true;
    }

    size_t cached_frames() const {
        std::lock_guard<std::mutex> lk(mu_);
        return lru_.size();
    }

    static std::string format_ingest_json(const std::string& frame_id, bool async, const IngestedFrame* done) {
        char buf[512];
        if (async || !done) {
            std::snprintf(buf, sizeof(buf),
                          "{\"ok\":true,\"frame_id\":\"%s\",\"uri\":\"xe-frame://%s\",\"async\":true}",
                          frame_id.c_str(), frame_id.c_str());
            return buf;
        }
        if (!done->ok) {
            return std::string("{\"ok\":false,\"frame_id\":\"") + frame_id +
                   "\",\"error\":\"" + done->error + "\"}";
        }
        std::snprintf(buf, sizeof(buf),
                      "{\"ok\":true,\"frame_id\":\"%s\",\"uri\":\"xe-frame://%s\",\"async\":false,"
                      "\"grid_h\":%d,\"grid_w\":%d,\"num_tokens\":%d,\"full_tokens\":%d,\"sparse\":%s,"
                      "\"timing\":{\"decode_ms\":%.2f,\"resize_ms\":%.2f,\"diff_ms\":%.2f,"
                      "\"patchify_ms\":%.2f,\"vit_ms\":%.2f,\"total_ms\":%.2f}}",
                      frame_id.c_str(), frame_id.c_str(),
                      done->grid_h, done->grid_w, done->num_tokens, done->full_tokens,
                      done->sparse ? "true" : "false",
                      done->timing.decode_img_ms, done->timing.resize_ms, done->timing.diff_ms,
                      done->timing.patchify_ms, done->timing.vit_ms, done->timing.total_ms);
        return buf;
    }

private:
    struct Slot {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        size_t bytes = 0;
        FrameIngestJobSpec spec;
        IngestedFrame frame;
    };

    void evict_locked() {
        // Evict oldest completed slots past capacity limits.
        auto it = lru_.end();
        while ((lru_.size() > max_frames_ || total_bytes_ > max_bytes_) && it != lru_.begin()) {
            --it;
            std::shared_ptr<Slot> s = *it;
            bool is_done = false;
            size_t b = 0;
            {
                std::lock_guard<std::mutex> slk(s->mu);
                is_done = s->done;
                b = s->bytes;
            }
            if (!is_done) continue;
            if (total_bytes_ >= b) total_bytes_ -= b;
            else total_bytes_ = 0;
            index_.erase(s->frame.frame_id);
            it = lru_.erase(it);
        }
    }

    void worker_loop() {
        for (;;) {
            std::shared_ptr<Slot> slot;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stopped_ || !queue_.empty(); });
                if (stopped_ && queue_.empty()) break;
                slot = std::move(queue_.front());
                queue_.pop_front();
            }
            SpatialIngestResult res;
            std::string err;
            bool ok = false;
            try {
                ok = executor_(slot->spec, res, err);
            } catch (const std::exception& ex) {
                ok = false;
                err = ex.what();
            } catch (...) {
                ok = false;
                err = "unknown frame ingest exception";
            }
            size_t emb_bytes = 0;
            {
                std::lock_guard<std::mutex> slk(slot->mu);
                slot->spec.payload.clear();
                slot->spec.payload.shrink_to_fit();
                if (ok) {
                    slot->frame.grid_h = res.grid_h;
                    slot->frame.grid_w = res.grid_w;
                    slot->frame.num_tokens = res.num_tokens;
                    slot->frame.full_tokens = res.full_tokens;
                    slot->frame.sparse = res.sparse;
                    slot->frame.sparse_tile_ids = std::move(res.sparse_tile_ids);
                    slot->frame.embeds_bf16 = std::move(res.embeds_bf16);
                    slot->frame.digest = res.digest;
                    slot->frame.timing = res.timing;
                    slot->frame.ok = true;
                    emb_bytes = slot->frame.embeds_bf16 ? slot->frame.embeds_bf16->size() * sizeof(uint16_t) : 0;
                    slot->bytes = emb_bytes;
                } else {
                    slot->frame.ok = false;
                    slot->frame.error = err;
                }
                slot->done = true;
            }
            slot->cv.notify_all();
            {
                std::lock_guard<std::mutex> lk(mu_);
                total_bytes_ += emb_bytes;
                evict_locked();
            }
        }
    }

    ExecuteFn executor_;
    DropSessionFn drop_fn_;
    const size_t max_frames_;
    const size_t max_bytes_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    bool stopped_ = false;
    uint64_t next_id_ = 0;
    size_t total_bytes_ = 0;
    std::list<std::shared_ptr<Slot>> lru_;
    std::unordered_map<std::string, std::list<std::shared_ptr<Slot>>::iterator> index_;
    std::deque<std::shared_ptr<Slot>> queue_;
    std::thread worker_;
};

#ifndef _WIN32
// Persistent binary Unix-domain socket listener for zero-HTTP local desktop frame capture.
class FrameUnixSocketServer {
public:
    FrameUnixSocketServer(std::string path, FrameIngestStore& store)
        : path_(std::move(path)), store_(store) {}

    ~FrameUnixSocketServer() { stop(); }

    FrameUnixSocketServer(const FrameUnixSocketServer&) = delete;
    FrameUnixSocketServer& operator=(const FrameUnixSocketServer&) = delete;

    bool start(std::string& err) {
        if (path_.empty() || path_.size() >= sizeof(sockaddr_un{}.sun_path)) {
            err = "Unix socket path empty or exceeds sun_path limit";
            return false;
        }
        ::unlink(path_.c_str());
        listen_fd_ = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (listen_fd_ < 0) {
            err = std::string("AF_UNIX socket() failed: ") + std::strerror(errno);
            return false;
        }
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::strncpy(addr.sun_path, path_.c_str(), sizeof(addr.sun_path) - 1);
        if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            err = std::string("AF_UNIX bind(") + path_ + ") failed: " + std::strerror(errno);
            ::close(listen_fd_);
            listen_fd_ = -1;
            return false;
        }
        ::chmod(path_.c_str(), 0600);
        if (::listen(listen_fd_, 16) < 0) {
            err = std::string("AF_UNIX listen() failed: ") + std::strerror(errno);
            ::close(listen_fd_);
            listen_fd_ = -1;
            ::unlink(path_.c_str());
            return false;
        }
        stop_flag_.store(false, std::memory_order_release);
        thread_ = std::thread([this] { accept_loop(); });
        return true;
    }

    void stop() {
        stop_flag_.store(true, std::memory_order_release);
        if (listen_fd_ >= 0) {
            ::shutdown(listen_fd_, SHUT_RDWR);
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
        if (thread_.joinable()) thread_.join();
        if (!path_.empty()) ::unlink(path_.c_str());
    }

    const std::string& path() const noexcept { return path_; }

private:
    static bool read_exact(int fd, void* dst, size_t n) {
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t got = 0;
        while (got < n) {
            ssize_t r = ::recv(fd, p + got, n - got, 0);
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            got += static_cast<size_t>(r);
        }
        return true;
    }

    static bool write_exact(int fd, const void* src, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(src);
        size_t sent = 0;
        while (sent < n) {
            ssize_t w = ::send(fd, p + sent, n - sent, MSG_NOSIGNAL);
            if (w < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            sent += static_cast<size_t>(w);
        }
        return true;
    }

    static bool send_json_reply(int fd, const std::string& json) {
        const uint32_t len = static_cast<uint32_t>(json.size());
        return write_exact(fd, &len, sizeof(len)) && write_exact(fd, json.data(), json.size());
    }

    void serve_client(int cfd) {
        while (!stop_flag_.load(std::memory_order_acquire)) {
            FrameWireHeader hdr{};
            if (!read_exact(cfd, &hdr, sizeof(hdr))) break;
            std::string verr;
            if (!frame_wire::validate_header(hdr, verr)) {
                send_json_reply(cfd, std::string("{\"ok\":false,\"error\":\"") + verr + "\"}");
                break;
            }
            std::string session_id(hdr.session_len, '\0');
            if (hdr.session_len > 0 && !read_exact(cfd, session_id.data(), hdr.session_len)) break;
            std::vector<uint8_t> payload(hdr.payload_bytes);
            if (hdr.payload_bytes > 0 && !read_exact(cfd, payload.data(), hdr.payload_bytes)) break;

            if (hdr.op == frame_wire::kOpDropSession) {
                store_.drop_session(session_id);
                if (!send_json_reply(cfd, "{\"ok\":true,\"dropped\":true}")) break;
                continue;
            }
            FrameIngestJobSpec spec;
            spec.is_raw = (hdr.op == frame_wire::kOpIngestRaw);
            spec.session_id = std::move(session_id);
            spec.width = static_cast<int>(hdr.width);
            spec.height = static_cast<int>(hdr.height);
            spec.stride_bytes = static_cast<int>(hdr.stride_bytes);
            spec.fmt = static_cast<RawPixelFormat>(hdr.pixel_fmt);
            spec.sparse_delta = (hdr.flags & frame_wire::kFlagSparseDelta) != 0;
            spec.force_full = (hdr.flags & frame_wire::kFlagForceFull) != 0;
            spec.payload = std::move(payload);

            const bool is_async = (hdr.flags & frame_wire::kFlagAsync) != 0;
            IngestedFrame done;
            const std::string fid = store_.submit(std::move(spec), is_async, is_async ? nullptr : &done);
            const std::string reply = FrameIngestStore::format_ingest_json(fid, is_async, is_async ? nullptr : &done);
            if (!send_json_reply(cfd, reply)) break;
        }
        ::close(cfd);
    }

    void accept_loop() {
        while (!stop_flag_.load(std::memory_order_acquire)) {
            pollfd pfd{};
            pfd.fd = listen_fd_;
            pfd.events = POLLIN;
            const int pr = ::poll(&pfd, 1, 100);
            if (pr <= 0) continue;
            int cfd = ::accept(listen_fd_, nullptr, nullptr);
            if (cfd < 0) {
                if (errno == EINTR) continue;
                break;
            }
            serve_client(cfd);
        }
    }

    std::string path_;
    FrameIngestStore& store_;
    int listen_fd_ = -1;
    std::atomic<bool> stop_flag_{false};
    std::thread thread_;
};
#endif

} // namespace xe2
