// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "json_mini.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>

#include <poll.h>
#include <sys/socket.h>

namespace xe2 {

// Pre-formats invariant SSE JSON envelopes once per streaming request so token emission
// reuses a single buffer instead of re-escaping req_id / model_id on every token.
struct HttpSsePrefix {
    std::string req_id_json;
    std::string model_id_json;
    std::string chat_base;      // data: {"id":...,"object":"chat.completion.chunk","created":...,"model":...
    std::string text_base;      // data: {"id":...,"object":"text_completion","created":...,"model":...
    std::string chat_delta_pre; // chat_base + ,"choices":[{"index":0,"delta":
    std::string text_delta_pre; // text_base + ,"choices":[{"index":0,"text":

    static HttpSsePrefix make(std::string req_id_escaped, int64_t created, std::string model_id_escaped) {
        HttpSsePrefix p;
        p.req_id_json = std::move(req_id_escaped);
        p.model_id_json = std::move(model_id_escaped);
        const std::string created_s = std::to_string(created);

        p.chat_base.reserve(64 + p.req_id_json.size() + created_s.size() + p.model_id_json.size());
        p.chat_base += "data: {\"id\":";
        p.chat_base += p.req_id_json;
        p.chat_base += ",\"object\":\"chat.completion.chunk\",\"created\":";
        p.chat_base += created_s;
        p.chat_base += ",\"model\":";
        p.chat_base += p.model_id_json;

        p.text_base.reserve(56 + p.req_id_json.size() + created_s.size() + p.model_id_json.size());
        p.text_base += "data: {\"id\":";
        p.text_base += p.req_id_json;
        p.text_base += ",\"object\":\"text_completion\",\"created\":";
        p.text_base += created_s;
        p.text_base += ",\"model\":";
        p.text_base += p.model_id_json;

        p.chat_delta_pre.reserve(p.chat_base.size() + 32);
        p.chat_delta_pre += p.chat_base;
        p.chat_delta_pre += ",\"choices\":[{\"index\":0,\"delta\":";

        p.text_delta_pre.reserve(p.text_base.size() + 32);
        p.text_delta_pre += p.text_base;
        p.text_delta_pre += ",\"choices\":[{\"index\":0,\"text\":";
        return p;
    }

    void format_chat_init(std::string& out) const {
        out.clear();
        out.reserve(chat_delta_pre.size() + 64);
        out += chat_delta_pre;
        out += "{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n";
    }

    void format_chat_delta(std::string& out, std::string_view delta_obj, std::string_view logprobs_field) const {
        out.clear();
        out.reserve(chat_delta_pre.size() + delta_obj.size() + logprobs_field.size() + 32);
        out += chat_delta_pre;
        out += delta_obj;
        out += ",\"finish_reason\":null";
        out += logprobs_field;
        out += "}]}\n\n";
    }

    void format_chat_field_delta(std::string& out, std::string_view field_prefix,
                                 std::string_view escaped_value, std::string_view logprobs_field) const {
        out.clear();
        out.reserve(chat_delta_pre.size() + field_prefix.size() + escaped_value.size() + logprobs_field.size() + 36);
        out += chat_delta_pre;
        out += '{';
        out += field_prefix;
        out += escaped_value;
        out += "},\"finish_reason\":null";
        out += logprobs_field;
        out += "}]}\n\n";
    }

    // Zero-temporary-allocation variant: escapes raw_value directly into `out`.
    void format_chat_field_delta_raw(std::string& out, std::string_view field_prefix,
                                     std::string_view raw_value, std::string_view logprobs_field) const {
        out.clear();
        out.reserve(chat_delta_pre.size() + field_prefix.size() + raw_value.size() + logprobs_field.size() + 44);
        out += chat_delta_pre;
        out += '{';
        out += field_prefix;
        json_escape_append(out, raw_value);
        out += "},\"finish_reason\":null";
        out += logprobs_field;
        out += "}]}\n\n";
    }

    void format_text_delta(std::string& out, std::string_view escaped_text, std::string_view logprobs_field) const {
        out.clear();
        out.reserve(text_delta_pre.size() + escaped_text.size() + logprobs_field.size() + 32);
        out += text_delta_pre;
        out += escaped_text;
        out += ",\"finish_reason\":null";
        out += logprobs_field;
        out += "}]}\n\n";
    }

    void format_text_delta_raw(std::string& out, std::string_view raw_text, std::string_view logprobs_field) const {
        out.clear();
        out.reserve(text_delta_pre.size() + raw_text.size() + logprobs_field.size() + 40);
        out += text_delta_pre;
        json_escape_append(out, raw_text);
        out += ",\"finish_reason\":null";
        out += logprobs_field;
        out += "}]}\n\n";
    }

    void format_finish(std::string& out, bool is_chat, std::string_view escaped_finish_reason) const {
        out.clear();
        const std::string& pre = is_chat ? chat_delta_pre : text_delta_pre;
        out.reserve(pre.size() + escaped_finish_reason.size() + 32);
        out += pre;
        out += is_chat ? "{}" : "\"\"";
        out += ",\"finish_reason\":";
        out += escaped_finish_reason;
        out += "}]}\n\n";
    }

    void format_usage_prefix(std::string& out, bool is_chat) const {
        out.clear();
        const std::string& base = is_chat ? chat_base : text_base;
        out.reserve(base.size() + 192);
        out += base;
        out += ",\"choices\":[]";
    }
};

// One timer per active SSE stream, bounded by the HTTP worker pool. It keeps
// running while the request waits for a slot or the backend has no callbacks.
// Uses an atomic activity deadline and a separate wait mutex so active token
// writes never contend with the timer wakeup path and stop() never blocks on I/O.
class HttpSseHeartbeat {
    using Clock = std::chrono::steady_clock;
    const int fd_;
    const std::chrono::milliseconds interval_;
    const int64_t interval_ns_;
    const std::string frame_;
    std::atomic<int64_t> deadline_ns_{0};
    std::atomic<bool> stopped_{false};
    std::mutex send_mu_;
    std::mutex cv_mu_;
    std::condition_variable cv_;
    std::thread timer_;

    static int64_t now_ns() noexcept {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
    }

    static Clock::time_point tp_from_ns(int64_t ns) noexcept {
        return Clock::time_point(std::chrono::duration_cast<Clock::duration>(std::chrono::nanoseconds(ns)));
    }

    void run() {
        while (!stopped_.load(std::memory_order_acquire)) {
            const int64_t target_ns = deadline_ns_.load(std::memory_order_acquire);
            {
                std::unique_lock<std::mutex> lock(cv_mu_);
                if (cv_.wait_until(lock, tp_from_ns(target_ns),
                                   [&] { return stopped_.load(std::memory_order_acquire); })) {
                    return;
                }
            }
            if (stopped_.load(std::memory_order_acquire)) return;
            // Data frames push deadline_ns_ atomically without waking or locking cv_mu_.
            if (now_ns() < deadline_ns_.load(std::memory_order_acquire)) continue;

            // Non-blocking try_lock on send_mu_: if a data frame is actively writing on this fd,
            // the stream is already alive, so skip the keep-alive rather than contending with it.
            std::unique_lock<std::mutex> send_lock(send_mu_, std::try_to_lock);
            if (!send_lock.owns_lock()) {
                deadline_ns_.store(now_ns() + interval_ns_, std::memory_order_release);
                continue;
            }
            if (stopped_.load(std::memory_order_acquire)) return;
            if (now_ns() < deadline_ns_.load(std::memory_order_acquire)) continue;

            const auto size = frame_.size();
            const auto sent = ::send(fd_, frame_.data(), size, MSG_NOSIGNAL | MSG_DONTWAIT);
            if (sent == static_cast<ssize_t>(size)) {
                deadline_ns_.store(now_ns() + interval_ns_, std::memory_order_release);
            } else if (sent > 0) {
                // Drain the remaining bytes of the tiny keep-alive frame with a short poll budget so a
                // momentary socket buffer fill on congested WiFi never tears down a healthy SSE stream.
                size_t off = static_cast<size_t>(sent);
                const auto finish_by = Clock::now() + std::chrono::seconds(2);
                bool ok = true;
                while (off < size && !stopped_.load(std::memory_order_acquire)) {
                    const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(finish_by - Clock::now()).count();
                    if (rem_ms <= 0) { ok = false; break; }
                    pollfd pfd{fd_, POLLOUT, 0};
                    const int pr = ::poll(&pfd, 1, static_cast<int>(std::min<long long>(rem_ms, 200)));
                    if (pr < 0) {
                        if (errno == EINTR) continue;
                        ok = false;
                        break;
                    }
                    if (pr == 0) continue;
                    const auto more = ::send(fd_, frame_.data() + off, size - off, MSG_NOSIGNAL | MSG_DONTWAIT);
                    if (more > 0) {
                        off += static_cast<size_t>(more);
                    } else if (more < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
                        continue;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if (ok && off == size) {
                    deadline_ns_.store(now_ns() + interval_ns_, std::memory_order_release);
                } else {
                    ::shutdown(fd_, SHUT_RDWR);
                    return;
                }
            } else if (sent < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
                // Backpressure on the socket must not stall the timer or the HTTP worker.
                const int64_t retry_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::min(interval_, std::chrono::milliseconds(250))).count();
                deadline_ns_.store(now_ns() + retry_ns, std::memory_order_release);
            } else {
                ::shutdown(fd_, SHUT_RDWR);
                return;
            }
        }
    }

public:
    HttpSseHeartbeat(int fd, std::chrono::milliseconds interval, std::string frame = ": keep-alive\n\n")
        : fd_(fd),
          interval_(interval),
          interval_ns_(std::chrono::duration_cast<std::chrono::nanoseconds>(interval).count()),
          frame_(std::move(frame)),
          deadline_ns_(now_ns() + interval_ns_) {
        if (interval_.count() > 0) timer_ = std::thread([this] { run(); });
    }
    HttpSseHeartbeat(const HttpSseHeartbeat&) = delete;
    HttpSseHeartbeat& operator=(const HttpSseHeartbeat&) = delete;
    ~HttpSseHeartbeat() { stop(); }

    template <class Write>
    bool write(const Write& write_frame) {
        if (!timer_.joinable()) return write_frame();
        // Push the deadline atomically before acquiring send_mu_ so any waking timer
        // sees live stream activity immediately and skips without contending on send_mu_.
        deadline_ns_.store(now_ns() + interval_ns_, std::memory_order_release);
        std::lock_guard<std::mutex> lock(send_mu_);
        // Hold send_mu_ for the frame so keep-alive comments cannot split a data event.
        if (!write_frame()) return false;
        deadline_ns_.store(now_ns() + interval_ns_, std::memory_order_release);
        return true;
    }

    void stop() {
        if (!timer_.joinable()) return;
        {
            std::lock_guard<std::mutex> lock(cv_mu_);
            stopped_.store(true, std::memory_order_release);
        }
        cv_.notify_one();
        timer_.join();
    }
};

} // namespace xe2
