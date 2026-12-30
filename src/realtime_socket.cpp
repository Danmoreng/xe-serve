// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "realtime_socket.hpp"

#if defined(XE_SERVE_REALTIME)
#include "http_connection.hpp"
#include <boost/asio/io_context.hpp>
#include <boost/asio/executor_work_guard.hpp>
#include <boost/asio/post.hpp>
#include <boost/asio/thread_pool.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/websocket.hpp>
#include <chrono>
#include <deque>
#include <list>
#include <optional>
#include <utility>
#include <fcntl.h>
#include <unistd.h>
#include <sys/socket.h>

namespace xe2::realtime {
namespace {
namespace net = boost::asio;
namespace beast = boost::beast;
namespace http = beast::http;
namespace ws = beast::websocket;
using TCP = net::ip::tcp;
using Error = beast::error_code;
using namespace std::chrono_literals;

constexpr size_t max_message = 1024u * 1024;
constexpr size_t max_output = 2u * 1024 * 1024;

// Bound the size of the parsed tree independently of the encoded media.
// Allow all eight flat tool schemas (16 parameters each) and dense 1600-byte
// tool results. The wire byte quota still applies independently.
bool bounded_json(const std::string& raw) {
    unsigned nodes = 0;
    bool quoted = false, escaped = false;
    for (unsigned char c : raw) {
        if (escaped) {
            escaped = false;
            continue;
        }
        if (quoted && c == '\\') {
            escaped = true;
            continue;
        }
        if (c == '"') quoted = !quoted;
        if (!quoted && (c == '[' || c == '{' || c == ',' || c == ':') && ++nodes > 4096) return false;
    }
    return !quoted;
}

// All socket operations, deadlines and queues live on one io_context.
// At most one process() can be executing. The model never touches the socket.
class Connection {
    net::io_context io;
    // session.close stops reads immediately. Keep the event loop alive
    // while the owner drains its FIFO and posts the terminal receipt.
    net::executor_work_guard<net::io_context::executor_type> work{io.get_executor()};
    ws::stream<beast::tcp_stream> socket{io};
    net::steady_timer incoming{io}, outgoing{io};
    std::optional<net::thread_pool> owner;
    const Process& process;
    beast::flat_buffer input{max_message};
    std::deque<JsonVal> commands;
    std::list<Event> messages;
    size_t pending_bytes = 0;
    uint64_t retired = 0, read_generation = 0, write_generation = 0;
    bool init_seen = false, working = false, writing = false, ending = false, stopped = false,
         closing = false;
    bool extensions = false;
    ws::close_reason reason{ws::close_code::normal};

    void stop() {
        if (stopped) return;
        stopped = true;
        Error ec;
        auto& fd = beast::get_lowest_layer(socket).socket();
        fd.shutdown(TCP::socket::shutdown_both, ec);
        fd.close(ec);
        work.reset();
        io.stop();
    }

    void arm_read(bool init) {
        incoming.expires_after(init ? 10s : 35s);
        // A completion already queued by the reactor cannot be cancelled.
        incoming.async_wait([this, init, generation = ++read_generation](Error ec) {
            if (!ec && generation == read_generation)
                fail(init ? "init_timeout" : "input_timeout", "Realtime input timed out", 1008);
        });
    }

    void arm_write() {
        outgoing.expires_after(5s);
        outgoing.async_wait([this, generation = ++write_generation](Error ec) {
            if (!ec && generation == write_generation) stop();
        });
    }

    void write_next() {
        if (stopped || writing || closing) return;
        if (messages.empty()) {
            if (!ending) return;
            closing = true;
            arm_write();
            socket.async_close(reason, [this](Error) { stop(); });
            return;
        }
        writing = true;
        arm_write();
        socket.async_write(net::buffer(messages.front().json), [this](Error ec, size_t) {
            if (ec) {
                stop();
                return;
            }
            ++write_generation;
            outgoing.cancel();
            pending_bytes -= messages.front().bytes();
            messages.pop_front();
            writing = false;
            write_next();
        });
    }

    void emit(Event e) {
        if (stopped || ending) return;
        if (e.epoch && e.epoch <= retired) {
            if (e.on_retire.empty()) return;
            e.retire();
        }
        // Five media units can each produce several FC events plus captions,
        // independent of queued callback receipts. Keep the 2 MiB byte cap.
        if (messages.size() >= 96 || e.bytes() > max_output - pending_bytes) {
            stop();
            return;
        }
        pending_bytes += e.bytes();
        messages.push_back(std::move(e));
        write_next();
    }

    void end(unsigned code, const std::string& why) {
        if (ending || stopped) return;
        ending = true;
        reason = ws::close_reason{static_cast<ws::close_code>(code)};
        reason.reason = why;
        commands.clear();
        ++read_generation;
        incoming.cancel();
        write_next();
    }

    void fail(const std::string& code, const std::string& text, unsigned status) {
        if (stopped || ending) return;
        emit({"{\"type\":\"error\",\"error\":{\"code\":" + json_escape(code) +
              ",\"message\":" + json_escape(text) + "}}"});
        end(status, code);
    }

    void cancel_epoch(uint64_t epoch) {
        if (!extensions || epoch != retired + 1) return;
        retired = epoch;
        // A write already handed to the OS cannot be retracted. Its epoch
        // also travels on the wire, for immediate client-side suppression.
        auto it = messages.begin();
        if (writing) ++it;
        while (it != messages.end()) {
            if (it->epoch && it->epoch <= retired) {
                pending_bytes -= it->bytes();
                if (it->on_retire.empty()) {
                    it = messages.erase(it);
                } else {
                    it->retire();
                    pending_bytes += it->bytes();
                    ++it;
                }
            } else
                ++it;
        }
    }

    void dispatch() {
        if (working || stopped || ending || commands.empty()) return;
        working = true;
        auto cmd = std::move(commands.front());
        commands.pop_front();
        net::post(*owner, [this, cmd = std::move(cmd)] {
            try {
                auto reply = process(cmd);
                bool finish = cmd.at("type").str == "session.close";
                net::post(io, [this, finish, reply = std::move(reply)]() mutable {
                    working = false;
                    if (stopped || ending) return;
                    for (auto& e : reply) emit(std::move(e));
                    if (finish)
                        end(1000, "session_closed");
                    else
                        dispatch();
                });
            } catch (const ProtocolError& e) {
                net::post(io, [this, e] { fail(e.code, e.message, 1008); });
            } catch (...) {
                net::post(io, [this] { fail("model_error", "Realtime processing failed", 1011); });
            }
        });
    }

    void read() {
        if (stopped || ending) return;
        socket.async_read(input, [this](Error ec, size_t) {
            if (ec) {
                stop();
                return;
            }
            if (ending || stopped) return;
            if (!socket.got_text()) {
                fail("invalid_request", "Expected a JSON text message", 1003);
                return;
            }
            auto raw = beast::buffers_to_string(input.data());
            input.consume(input.size());
            JsonVal cmd;
            if (!bounded_json(raw) || !JsonParser::try_parse_strict(raw, cmd, true) || !cmd.has("type") ||
                cmd.at("type").type != JsonVal::String) {
                fail("invalid_request", "Invalid realtime message", 1008);
                return;
            }
            const auto type = cmd.at("type").str;
            const bool finish = type == "session.close";
            if (!init_seen) {
                if (type != "session.init") {
                    fail("invalid_request", "Expected session.init", 1008);
                    return;
                }
                init_seen = true;
                extensions = cmd.has("payload") && cmd.at("payload").has("xe");
            }
            // A full media queue must still admit a cancellation and the
            // completions of all eight outstanding calls. Preserve FIFO order.
            enum class Kind { Media, Control, Result };
            auto category = [](const std::string& t) {
                if (t == "xe.interrupt" || t == "xe.reset") return Kind::Control;
                if (t == "input.tool_result" || t == "input.tool_result.delta" ||
                    t == "input.tool_result.done" || t == "input.tool_result.cancel")
                    return Kind::Result;
                return Kind::Media;
            };
            if (!finish) {
                const auto kind = category(type);
                const bool cancel = kind == Kind::Control;
                size_t used = 0;
                for (const auto& queued : commands)
                    if (kind == category(queued.at("type").str)) ++used;
                const size_t limit = cancel ? 2 : kind == Kind::Result ? 8 : 4;
                if (used >= limit || (cancel && raw.size() > 4096) ||
                    (kind == Kind::Result && raw.size() > 12288)) {
                    fail("input_overflow", "Input queue is full", 1013);
                    return;
                }
                if (cancel && cmd.has("epoch") && cmd.at("epoch").is_int) cancel_epoch(cmd.at("epoch").i64);
                arm_read(false);
            } else {
                ++read_generation;
                incoming.cancel();
            }
            commands.push_back(std::move(cmd));
            dispatch();
            if (!finish) read();
        });
    }

  public:
    explicit Connection(const Process& fn) : process(fn) {}
    ~Connection() {
        // A dropped peer may leave one unit in flight. Its completion posts
        // back to the stopped context, without acquiring another GPU lease.
        io.stop();
        if (owner) owner->join();
    }
    void run(int fd, const HttpRequest& req, bool admitted) {
        int copy = ::fcntl(fd, F_DUPFD_CLOEXEC, 0);
        if (copy < 0) return;
        Error ec;
        auto& stream = beast::get_lowest_layer(socket);
        sockaddr_storage address{};
        socklen_t address_size = sizeof(address);
        if (::getsockname(copy, reinterpret_cast<sockaddr*>(&address), &address_size) != 0 ||
            (address.ss_family != AF_INET && address.ss_family != AF_INET6)) {
            ::close(copy);
            return;
        }
        stream.socket().assign(address.ss_family == AF_INET6 ? TCP::v6() : TCP::v4(), copy, ec);
        if (ec) {
            ::close(copy);
            return;
        }
        auto timeout = ws::stream_base::timeout::suggested(beast::role_type::server);
        timeout.handshake_timeout = 5s;
        timeout.idle_timeout = ws::stream_base::none();
        timeout.keep_alive_pings = false;
        socket.set_option(timeout);
        socket.read_message_max(max_message);
        socket.text(true);
        socket.set_option(ws::stream_base::decorator(
            [](ws::response_type& r) { r.set(http::field::sec_websocket_protocol, "map.realtime"); }));
        http::request<http::empty_body> upgrade{http::verb::get, "/v1/realtime", 11};
        for (auto key : {"host", "upgrade", "connection", "sec-websocket-key", "sec-websocket-version"})
            if (req.headers.contains(key)) upgrade.set(key, req.headers.at(key));
        socket.async_accept(upgrade, [this, admitted](Error err) {
            if (err) {
                stop();
                return;
            }
            emit({"{\"type\":\"session.queue_done\"}"});
            if (!admitted) {
                fail("worker_busy", "Worker is busy; retry later", 1013);
                return;
            }
            owner.emplace(1);
            arm_read(true);
            read();
        });
        io.run();
    }
};
} // namespace

void run_socket(int fd, const HttpRequest& req, bool admitted, const Process& process) noexcept {
    try {
        Connection(process).run(fd, req, admitted);
    } catch (...) {
        // The HTTP owner closes fd. Never append an HTTP error to a stream
        // that may already have switched protocols.
    }
}
} // namespace xe2::realtime
#endif
