#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""GPU-free test of the HTTP probe lane (#370): GET /health and GET /metrics answer while every worker is held.

Builds tests/http_mock_server.cpp (the real src/http_server.cpp with a stub backend), occupies all eight workers
with connections that never send a request, and checks what still answers.

    python3 tests/test_http_probe_lane.py
"""
import socket
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_http_auth as h  # noqa: E402  (mock server build and start, raw request, check counter)

WORKERS = 8  # max(8, 4 * max_concurrent) with the mock's one slot; the queue holds as many again
KEY = "sk-test-0123456789abcdef"


def idle(port: int) -> socket.socket:
    """A connection that sends nothing: a worker reads its headers until --header-timeout (60 s)."""
    return socket.create_connection(("127.0.0.1", port), timeout=5)


def probe(port: int, path: str, headers=None, timeout: float = 3.0):
    """Status of GET path, or 0 when nothing came back within the timeout."""
    old = socket.getdefaulttimeout()
    socket.setdefaulttimeout(timeout)
    try:
        return h.request(port, "GET", path, headers)[0]
    except OSError:
        return 0
    finally:
        socket.setdefaulttimeout(old)


def test_probes_while_workers_are_held(binary: Path):
    srv = h.MockServer(binary)
    held = []
    try:
        h.check("idle server: GET /health", probe(srv.port, "/health") == 200)
        held = [idle(srv.port) for _ in range(WORKERS)]
        time.sleep(0.5)  # every worker has picked one up
        t0 = time.time()
        h.check("all workers held: GET /health answers", probe(srv.port, "/health") == 200)
        h.check("all workers held: GET /v1/health answers", probe(srv.port, "/v1/health") == 200)
        h.check("all workers held: GET /metrics answers", probe(srv.port, "/metrics") == 200)
        h.check("all workers held: a query string does not hide the probe", probe(srv.port, "/health?probe=1") == 200)
        h.check("all workers held: probes answer promptly", time.time() - t0 < 4.0, f"{time.time() - t0:.1f} s")

        # A request line that arrives in two pieces is still recognized.
        with socket.create_connection(("127.0.0.1", srv.port), timeout=3) as s:
            s.sendall(b"GET /hea")
            time.sleep(0.2)
            s.sendall(b"lth HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
            head = s.recv(64)
        h.check("all workers held: split request line", head.startswith(b"HTTP/1.1 200"), repr(head[:20]))

        # Anything else waits in the queue as before, and is served once a worker is free.
        with socket.create_connection(("127.0.0.1", srv.port), timeout=1.5) as s:
            s.sendall(b"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
            try:
                early = s.recv(64)
            except OSError:
                early = None
            h.check("all workers held: GET /v1/models waits in the queue", early is None, repr(early))
            held.pop().close()
            s.settimeout(5)
            try:
                late = s.recv(64)
            except OSError:
                late = b""
            h.check("a free worker serves the queued request", late.startswith(b"HTTP/1.1 200"), repr(late[:20]))
        held.append(idle(srv.port))
        time.sleep(1.0)

        # Workers and queue full: other routes get the 429, the probes still answer.
        held += [idle(srv.port) for _ in range(WORKERS)]
        time.sleep(1.0)  # the lane has handed them to the queue (a quarter of a second each, in parallel)
        h.check("queue full: GET /v1/models gets 429", probe(srv.port, "/v1/models") == 429)
        h.check("queue full: GET /health answers", probe(srv.port, "/health") == 200)
        h.check("queue full: GET /metrics answers", probe(srv.port, "/metrics") == 200)
        h.check("queue full: POST /health is not a probe", h.request(srv.port, "POST", "/health")[0] == 429)

        for s in held:
            s.close()
        held = []
        time.sleep(0.5)
        h.check("workers released: GET /v1/models", probe(srv.port, "/v1/models") == 200)
    finally:
        for s in held:
            s.close()
        code, _, _ = srv.stop()
        h.check("server stops cleanly", code == 0, str(code))


def test_probe_lane_keeps_the_key(binary: Path):
    srv = h.MockServer(binary, "--api-key", KEY)
    held = []
    try:
        held = [idle(srv.port) for _ in range(WORKERS)]
        time.sleep(0.5)
        h.check("key set, workers held: GET /health is public", probe(srv.port, "/health") == 200)
        h.check("key set, workers held: GET /metrics without key is refused", probe(srv.port, "/metrics") == 401)
        h.check("key set, workers held: GET /metrics with key",
                probe(srv.port, "/metrics", {"Authorization": f"Bearer {KEY}"}) == 200)
    finally:
        for s in held:
            s.close()
        srv.stop()


def main():
    with tempfile.TemporaryDirectory() as tmp:
        binary = h.build_mock(Path(tmp))
        test_probes_while_workers_are_held(binary)
        test_probe_lane_keeps_the_key(binary)
    if h.FAILED:
        print(f"\n{len(h.FAILED)} check(s) failed: {', '.join(h.FAILED)}")
        sys.exit(1)
    print("\ntest_http_probe_lane: all checks passed")


if __name__ == "__main__":
    main()
