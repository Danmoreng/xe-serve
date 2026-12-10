// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free regression for the HTTP/1.x request frame parser (`read_http_request`) and the SSE
// keep-alive timer (`HttpSseHeartbeat`). Both are hand-written and both were untested: the frame
// parser decides every 400/413 reply and owns chunked decoding, the heartbeat owns the stream that a
// long prefill sits behind.
//
// Build & run (Level Zero headers needed, no GPU):
//   g++ -std=c++20 -O2 -Wall -Wextra -ffunction-sections -fdata-sections -Isrc
//       tests/test_http_frame_sse_cpu.cpp -Wl,--gc-sections -lpthread -o /tmp/t_hfs
//   /tmp/t_hfs
#include "../src/http_server.cpp"

#include <sys/socket.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <thread>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

// Feeds `raw` into a socketpair from a writer thread (a 70 KiB frame does not fit a socket buffer),
// then returns read_http_request's status.
int parse(const std::string& raw, HttpRequest& req, std::string& read_ahead, size_t max_body = 16u << 20, bool eof = true) {
    int sv[2];
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) {
        std::perror("socketpair");
        std::exit(2);
    }
    std::thread writer([&] {
        size_t sent = 0;
        while (sent < raw.size()) {
            const ssize_t n = ::write(sv[0], raw.data() + sent, raw.size() - sent);
            if (n <= 0) break;
            sent += (size_t)n;
        }
        if (eof) ::close(sv[0]);
    });
    const int st = read_http_request(sv[1], req, read_ahead, max_body);
    ::close(sv[1]); // unblocks a writer that is still going (the parser already returned)
    writer.join();
    if (!eof) ::close(sv[0]);
    return st;
}

// Reads whatever the heartbeat wrote into a socketpair, for at most `budget_ms`.
std::string drain(int fd, int budget_ms) {
    std::string out;
    char buf[512];
    for (int waited = 0; waited < budget_ms; waited += 10) {
        pollfd pfd{fd, POLLIN, 0};
        if (::poll(&pfd, 1, 10) > 0) {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            out.append(buf, (size_t)n);
        }
    }
    return out;
}

} // namespace

int main() {
    // ---- 1. A well-formed request: method, path, query strip, body, keep-alive default.
    {
        HttpRequest req;
        std::string ahead;
        check(parse("POST /v1/chat/completions?trace=1 HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\nhi", req, ahead) == 0,
              "a well-formed POST parses");
        check(req.method == "POST" && req.path == "/v1/chat/completions", "method kept, query string stripped from path");
        check(req.body == "hi", "content-length body is read in full");
        check(req.keep_alive, "HTTP/1.1 without Connection: close keeps the connection alive");
        check(ahead.empty(), "nothing is left over after an exact content-length body");
    }
    // ---- 2. keep-alive rules.
    {
        HttpRequest req;
        std::string ahead;
        check(parse("GET / HTTP/1.0\r\n\r\n", req, ahead) == 0 && !req.keep_alive, "HTTP/1.0 defaults to close");
        req = HttpRequest{};
        check(parse("GET / HTTP/1.1\r\nConnection: close\r\n\r\n", req, ahead) == 0 && !req.keep_alive,
              "Connection: close is honoured on HTTP/1.1");
        req = HttpRequest{};
        // HTTP/1.0 is close-unless-asked and this parser does not honour `Connection: keep-alive`:
        // keep_alive starts false for 1.0 and is only ever and-ed down. Pinned here so a change is a
        // decision, not a side effect.
        check(parse("GET / HTTP/1.0\r\nConnection: keep-alive\r\n\r\n", req, ahead) == 0 && !req.keep_alive,
              "HTTP/1.0 stays close-delimited even with Connection: keep-alive");
        req = HttpRequest{};
        check(parse("GET / HTTP/1.1\r\nCONNECTION: Close\r\n\r\n", req, ahead) == 0 && !req.keep_alive,
              "header names and values are case-insensitive");
    }
    // ---- 3. Duplicate framing headers: identical repeats pass, conflicting ones are rejected.
    {
        HttpRequest req;
        std::string ahead;
        check(parse("POST / HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\nhi", req, ahead) == 0 && req.body == "hi",
              "two identical Content-Length headers agree");
        req = HttpRequest{};
        check(parse("POST / HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\nhi", req, ahead) == 400,
              "two different Content-Length headers return 400 (request smuggling)");
        req = HttpRequest{};
        check(parse("GET / HTTP/1.1\r\nBad Header: x\r\n\r\n", req, ahead) == 400,
              "a header name with a space returns 400");
    }
    // ---- 3. Request-line and header failures are 400, never a best-effort parse.
    {
        const char* bad[] = {
            "GET /\r\n\r\n",                       // no version
            "GET / HTTP/2.0\r\n\r\n",              // unsupported version
            "GET / HTTP/1.1 extra\r\n\r\n",        // extra token
            "GET / HTTP/1.1\r\nNoColonHere\r\n\r\n", // malformed header line
            "GET / HTTP/1.1\r\nContent-Length: abc\r\n\r\n",
            "GET / HTTP/1.1\r\nContent-Length: -1\r\n\r\n",
            "GET / HTTP/1.1\r\nContent-Length:\r\n\r\n",
            "GET / HTTP/1.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 3\r\n\r\n0\r\n\r\n",
            "GET / HTTP/1.1\r\nTransfer-Encoding: gzip\r\n\r\n",
            "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n",
            "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nabcdXX",
            "",                                     // peer closed before any byte
        };
        for (const char* raw : bad) {
            HttpRequest req;
            std::string ahead;
            const int st = parse(raw, req, ahead);
            check(st == 400, "a malformed frame returns 400");
            if (st != 400) std::fprintf(stderr, "       got %d for %.60s\n", st, raw);
        }
    }
    // ---- 4. Size limits are 413, and they are measured against max_body_bytes, not a hardcoded one.
    {
        HttpRequest req;
        std::string ahead;
        check(parse("POST / HTTP/1.1\r\nContent-Length: 100\r\n\r\n", req, ahead, 64, false) == 413,
              "content-length above the body budget returns 413");
        req = HttpRequest{};
        std::string huge = "GET / HTTP/1.1\r\nX-Pad: ";
        huge.append(70 * 1024, 'a');
        check(parse(huge, req, ahead, 16u << 20, false) == 413, "a header block above 64 KiB returns 413");
        req = HttpRequest{};
        check(parse("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n80\r\n", req, ahead, 64, false) == 413,
              "a chunk above the body budget returns 413");
    }
    // ---- 5. Chunked bodies decode, including extensions and a zero-length last chunk.
    {
        HttpRequest req;
        std::string ahead;
        check(parse("POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"
                    "5;ext=1\r\nhello\r\n6\r\n world\r\n0\r\n\r\n",
                    req, ahead) == 0,
              "a chunked body with an extension parses");
        check(req.body == "hello world", "chunked body decodes to the original bytes");
        req = HttpRequest{};
        check(parse("POST /x HTTP/1.1\r\nTransfer-Encoding: Chunked\r\n\r\nA\r\n0123456789\r\n0\r\n\r\n", req, ahead) == 0 &&
                  req.body == "0123456789",
              "uppercase hex chunk size and a mixed-case header parse");
    }
    // ---- 6. Two pipelined requests in one read: the tail is handed back, untouched.
    {
        int sv[2];
        check(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");
        const std::string first = "GET /a HTTP/1.1\r\n\r\n";
        const std::string second = "GET /b HTTP/1.1\r\n\r\n";
        const std::string both = first + second;
        check(::write(sv[0], both.data(), both.size()) == (ssize_t)both.size(), "write both frames at once");
        HttpRequest req;
        std::string ahead; // One buffer across both calls, as run_http_connection does.
        check(read_http_request(sv[1], req, ahead) == 0 && req.path == "/a", "the first pipelined request parses");
        check(ahead == second, "read_ahead carries exactly the second request");
        HttpRequest req2;
        check(read_http_request(sv[1], req2, ahead) == 0 && req2.path == "/b", "the carried frame parses without more bytes");
        check(ahead.empty(), "nothing is left over after the carried frame");
        ::close(sv[0]);
        ::close(sv[1]);
    }

    // ---- 7. SSE keep-alive: the frame is a comment, and data frames push the deadline back.
    {
        int sv[2];
        check(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");
        {
            xe2::HttpSseHeartbeat hb(sv[0], std::chrono::milliseconds(30));
            const std::string got = drain(sv[1], 120);
            // A 30 ms interval over 120 ms yields several frames; each one must be exactly the comment.
            check(got.rfind(": keep-alive\n\n", 0) == 0, "the heartbeat emits SSE comment frames");
            check(got.size() >= 14 && got.size() % 14 == 0, "the stream is a whole number of untruncated frames");
        }
        ::close(sv[0]);
        ::close(sv[1]);
    }
    {
        // interval 0 disables the timer: no frame at all, and write() still works.
        int sv[2];
        check(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");
        {
            xe2::HttpSseHeartbeat hb(sv[0], std::chrono::milliseconds(0));
            check(hb.write([&] { return ::send(sv[0], "data: 1\n\n", 9, MSG_NOSIGNAL) == 9; }),
                  "write() passes the frame through with the timer off");
            check(drain(sv[1], 100) == "data: 1\n\n", "no keep-alive frame is sent when the interval is 0");
        }
        ::close(sv[0]);
        ::close(sv[1]);
    }
    {
        // A data write resets the deadline: the stream stays coherent (no comment inside a data event).
        int sv[2];
        check(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");
        {
            xe2::HttpSseHeartbeat hb(sv[0], std::chrono::milliseconds(60));
            std::string out;
            for (int i = 0; i < 4; ++i) {
                const std::string frame = "data: " + std::to_string(i) + "\n\n";
                check(hb.write([&] { return ::send(sv[0], frame.data(), frame.size(), MSG_NOSIGNAL) == (ssize_t)frame.size(); }),
                      "write() reports the frame was sent");
                out += drain(sv[1], 20);
            }
            check(out.find("data: 0\n\ndata: 1\n\ndata: 2\n\ndata: 3\n\n") == 0,
                  "data frames arrive in order and unsplit");
        }
        ::close(sv[0]);
        ::close(sv[1]);
    }

    if (g_fail) {
        std::fprintf(stderr, "\n%d CHECK(S) FAILED\n", g_fail);
        return 1;
    }
    std::printf("\nALL HTTP FRAME + SSE CHECKS PASSED!\n");
    return 0;
}
