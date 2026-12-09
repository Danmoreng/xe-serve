#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Live stress for the unified KV pool and the Tier-1/Tier-2 prefix cache (needs a running xe-serve).

Start a Qwen4 server with a small pool so requests compete for pages, for example
    xe-serve serve --model <qwen4-dir> --max-concurrent 4 --kv-unified --kv-pool-mb 384 --max-seq 16384 --no-think

    python3 tests/stress_kv_pool_prefix.py stress  --url http://127.0.0.1:8000
    python3 tests/stress_kv_pool_prefix.py golden  --url http://127.0.0.1:8000 --out cache_on.json
    python3 tests/stress_kv_pool_prefix.py compare cache_on.json cache_off.json

stress   many short prompts with shared prefixes, then client cancels mid-prefill, then a prompt that needs
         most of the pool once everything is idle. Fails when the server dies, an error is not a clean
         KV-pool/admission message, or the pool-sized request cannot run after the load (a leaked page).
golden   one request at a time (so decode batches never change arithmetic): greedy outputs, plus a follow-up
         round that a restored prefix serves. Run it against a server with the cache on and one started with
         --no-prefix-cache; `compare` then reports ndiff between restored and recomputed prefixes.
"""
import argparse
import http.client
import json
import random
import socket
import sys
import threading
import time
import urllib.parse

WORDS = ("amber basil cedar delta ember fjord garnet harbor indigo juniper kestrel lantern meadow nectar "
         "orchid pebble quartz raven saffron timber umber violet willow xenon yarrow zephyr anchor bridge "
         "canyon dune engine forest glacier horizon island jungle kernel lagoon mirror north oasis prairie "
         "quiver ridge summit tundra upland valley wharf yonder zenith").split()


def words(seed, n):
    rng = random.Random(seed)
    return " ".join(rng.choice(WORDS) + str(rng.randrange(100)) for _ in range(n))


class Server:
    def __init__(self, url):
        u = urllib.parse.urlparse(url)
        self.host, self.port = u.hostname, u.port or 80

    def conn(self, timeout=600):
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)

    def get(self, path):
        c = self.conn(30)
        try:
            c.request("GET", path)
            r = c.getresponse()
            return r.status, r.read().decode("utf-8", "replace")
        finally:
            c.close()

    def alive(self):
        try:
            return self.get("/health")[0] == 200
        except OSError:
            return False

    def metrics(self):
        out = {}
        for line in self.get("/metrics")[1].splitlines():
            if line and not line.startswith("#"):
                name, _, val = line.rpartition(" ")
                out[name] = float(val)
        return out

    def send(self, messages, max_tokens=8, stream=False, timeout=600):
        """Sends the request and returns the open connection without reading the response."""
        body = json.dumps({"model": "x", "messages": messages, "max_tokens": max_tokens, "temperature": 0,
                           "stream": stream})
        c = self.conn(timeout)
        c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        return c

    def chat(self, messages, max_tokens=8, stream=False, timeout=600):
        c = self.send(messages, max_tokens, stream, timeout)
        return c, c.getresponse()


def ask(srv, messages, max_tokens=8):
    """Returns (http_status, text, prompt_tokens, cache_status, cache_matched, miss_reason, error_text)."""
    try:
        c, r = srv.chat(messages, max_tokens)
        raw = r.read().decode("utf-8", "replace")
        hdr = {k.lower(): v for k, v in r.getheaders()}
        c.close()
    except OSError as e:
        return (0, "", 0, "", 0, "", "transport: %r" % (e,))
    if r.status != 200:
        return (r.status, "", 0, "", 0, "", raw[:300])
    j = json.loads(raw)
    return (200, j["choices"][0]["message"].get("content", ""), j.get("usage", {}).get("prompt_tokens", 0),
            hdr.get("x-xe-cache-status", ""), int(hdr.get("x-xe-cache-matched", "0") or 0),
            hdr.get("x-xe-cache-miss-reason", ""), "")


SYSTEM = "You are a terse assistant. Answer in one short sentence."


def convo(prefix_id, suffix_id, prefix_words, suffix_words=12):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Reference %d: %s\nQuestion %d: %s" %
             (prefix_id, words(1000 + prefix_id, prefix_words), suffix_id, words(5000 + suffix_id, suffix_words))}]


CLEAN_ERRORS = ("KV pool", "kv-pool-mb", "pool", "exceeds", "capacity", "slot")


def stress(args):
    srv = Server(args.url)
    assert srv.alive(), "server not healthy"
    m0 = srv.metrics()
    rec = {"ok": 0, "clean_fail": 0, "bad": [], "hits": 0, "snap": 0, "miss": 0}
    lock = threading.Lock()

    def one(i):
        st = ask(srv, convo(i % args.prefixes, i, args.prefix_words))
        with lock:
            if st[0] == 200:
                rec["ok"] += 1
                rec[{"live": "hits", "snapshot": "snap", "miss": "miss"}.get(st[3], "miss")] += 1
            elif st[0] in (400, 413, 429, 500, 503) and any(k in st[6] for k in CLEAN_ERRORS):
                rec["clean_fail"] += 1
            else:
                rec["bad"].append(st[:1] + st[6:])

    def cancel(i):
        # Hang up while the prompt is still prefilling: the request is sent, the response is never read.
        try:
            c = srv.send(convo(900 + i, i, args.cancel_words), max_tokens=64, stream=True, timeout=30)
            time.sleep(0.05 + 0.1 * (i % 4))
            c.sock.shutdown(socket.SHUT_RDWR)
            c.close()
        except OSError:
            pass

    t0 = time.time()
    work = list(range(args.requests))
    threads = []

    def worker(wid):
        for i in work[wid::args.threads]:
            one(i)
            if i % args.cancel_every == 0:
                cancel(i)

    for w in range(args.threads):
        t = threading.Thread(target=worker, args=(w,))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    stress_s = time.time() - t0

    # Idle: every request has finished or was cancelled. Wait for the scheduler to drain.
    for _ in range(100):
        m = srv.metrics()
        if m.get("xe_serve_num_requests_running", 0) == 0 and m.get("xe_serve_num_requests_waiting", 0) == 0:
            break
        time.sleep(0.2)
    alive = srv.alive()
    m1 = srv.metrics()

    # A prompt that needs most of the pool must run now. A page that stayed mapped but unaccounted would
    # make it fail with a pool-exhaustion error although every slot is idle.
    big = ask(srv, convo(777, 1, args.pool_words), max_tokens=4)
    m2 = srv.metrics()
    out = {
        "requests": args.requests, "seconds": round(stress_s, 1), "server_alive_after_load": alive,
        "ok": rec["ok"], "clean_failures": rec["clean_fail"], "other_failures": rec["bad"][:5],
        "cache_live": rec["hits"], "cache_snapshot": rec["snap"], "cache_miss": rec["miss"],
        "kv_pool_exhausted_during_load": m1.get("xe_serve_kv_pool_exhausted_total", 0) - m0.get("xe_serve_kv_pool_exhausted_total", 0),
        "kv_pool_exhausted_by_idle_big_request": m2.get("xe_serve_kv_pool_exhausted_total", 0) - m1.get("xe_serve_kv_pool_exhausted_total", 0),
        "idle_running": m1.get("xe_serve_num_requests_running"), "idle_waiting": m1.get("xe_serve_num_requests_waiting"),
        "big_request": {"status": big[0], "prompt_tokens": big[2], "error": big[6]},
        "prefix_cache_bytes": m1.get("xe_serve_prefix_cache_bytes"),
    }
    print(json.dumps(out, indent=1))
    fail = (not alive or rec["bad"] or big[0] != 200 or out["kv_pool_exhausted_by_idle_big_request"] != 0
            or out["idle_running"] != 0 or out["idle_waiting"] != 0)
    print("RESULT:", "FAIL" if fail else "PASS")
    return 1 if fail else 0


def golden(args):
    srv = Server(args.url)
    assert srv.alive(), "server not healthy"
    plan = []
    for chat in range(args.chats):
        base = convo(chat, 0, args.prefix_words)
        plan.append(("prime%d" % chat, base))
    # Fillers use every slot with unrelated prompts so a live slot of a chat above is overwritten and the
    # follow-up below can only be served from a Tier-2 snapshot (or recomputed with the cache off).
    for f in range(args.fillers):
        plan.append(("filler%d" % f, convo(500 + f, f, args.prefix_words)))
    for chat in range(args.chats):
        base = convo(chat, 0, args.prefix_words)
        reply = {"role": "assistant", "content": "ok"}
        follow = base + [reply, {"role": "user", "content": "Second question %d: %s" % (chat, words(9000 + chat, 10))}]
        plan.append(("follow%d" % chat, follow))
    rows = []
    for name, msgs in plan:
        st = ask(srv, msgs, max_tokens=args.max_tokens)
        rows.append({"name": name, "status": st[0], "text": st[1], "prompt_tokens": st[2], "cache": st[3],
                     "matched": st[4], "miss_reason": st[5], "error": st[6]})
        print("%-9s status=%d prompt=%d cache=%s matched=%d %s" % (name, st[0], st[2], st[3] or "off", st[4], st[5]))
    json.dump(rows, open(args.out, "w"), indent=1)
    return 0 if all(r["status"] == 200 for r in rows) else 1


def compare(args):
    a, b = json.load(open(args.a)), json.load(open(args.b))
    diff = 0
    restored = 0
    for x, y in zip(a, b):
        same = x["text"] == y["text"] and x["status"] == y["status"]
        restored += x["cache"] in ("live", "snapshot")
        diff += not same
        print("%-9s %-8s matched=%-6d %s" % (x["name"], x["cache"] or "off", x["matched"], "same" if same else "DIFFERENT"))
    print("requests=%d served_from_cache=%d ndiff=%d" % (len(a), restored, diff))
    return 1 if diff or len(a) != len(b) else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stress")
    s.add_argument("--url", default="http://127.0.0.1:8000")
    s.add_argument("--requests", type=int, default=120)
    s.add_argument("--threads", type=int, default=6)
    s.add_argument("--prefixes", type=int, default=3)
    s.add_argument("--prefix-words", type=int, default=250, help="words in the shared prefix of each prompt")
    s.add_argument("--cancel-words", type=int, default=1200, help="words in the prompt that is cancelled")
    s.add_argument("--cancel-every", type=int, default=4)
    s.add_argument("--pool-words", type=int, default=3500, help="words in the pool-sized prompt run once idle")
    s.set_defaults(fn=stress)
    g = sub.add_parser("golden")
    g.add_argument("--url", default="http://127.0.0.1:8000")
    g.add_argument("--chats", type=int, default=3)
    g.add_argument("--fillers", type=int, default=6)
    g.add_argument("--prefix-words", type=int, default=250)
    g.add_argument("--max-tokens", type=int, default=24)
    g.add_argument("--out", required=True)
    g.set_defaults(fn=golden)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.set_defaults(fn=compare)
    args = p.parse_args()
    sys.exit(args.fn(args))


if __name__ == "__main__":
    main()
