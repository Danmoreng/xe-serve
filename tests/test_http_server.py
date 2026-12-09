#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""End-to-end OpenAI HTTP/SSE server & crash-resistance verification for xe-serve."""
import argparse
import json
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def http_get(base: str, path: str):
    with urllib.request.urlopen(base + path, timeout=30) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def http_metrics(base: str):
    with urllib.request.urlopen(base + "/metrics", timeout=30) as r:
        assert r.status == 200 and "version=0.0.4" in r.headers["Content-Type"]
        rows = (line.split() for line in r.read().decode("utf-8").splitlines() if line and not line.startswith("#"))
        return {name: float(value) for name, value in rows}


def assert_http_metrics(before: dict, after: dict, usages: list[dict]):
    delta = {name: value - before[name] for name, value in after.items()}
    prompts = sum(u["prompt_tokens"] for u in usages)
    cached = sum(u["prompt_tokens_details"]["cached_tokens"] for u in usages)
    assert delta["xe_serve_prompt_tokens_total"] == prompts
    assert delta["xe_serve_cached_tokens_total"] == cached
    assert delta["xe_serve_prefill_tokens_total"] == prompts - cached
    assert delta["xe_serve_generation_tokens_total"] == sum(u["completion_tokens"] for u in usages)
    assert delta["xe_serve_live_generation_tokens_total"] == delta["xe_serve_generation_tokens_total"]
    assert delta["xe_serve_decode_tokens_total"] == sum(max(0, u["completion_tokens"] - 1) for u in usages)
    assert delta["xe_serve_prefill_seconds_total"] > 0
    if delta["xe_serve_decode_tokens_total"] > 0:
        assert delta["xe_serve_decode_seconds_total"] > 0
    assert 0 <= delta["xe_serve_spec_accepted_tokens_total"] <= delta["xe_serve_spec_drafted_tokens_total"]
    assert after["xe_serve_num_requests_running"] == after["xe_serve_num_requests_waiting"] == 0


def http_post_json(base: str, path: str, payload: dict):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def http_post_sse(base: str, path: str, payload: dict):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    reasoning, content = [], []
    chunks = 0
    saw_done = False
    usage = None
    with urllib.request.urlopen(req, timeout=120) as r:
        for raw in r:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            d = line[6:]
            if d == "[DONE]":
                saw_done = True
                break
            obj = json.loads(d)
            chunks += 1
            if "usage" in obj:
                usage = obj["usage"]
            if obj.get("choices"):
                delta = obj["choices"][0].get("delta", {})
                if "reasoning_content" in delta:
                    reasoning.append(delta["reasoning_content"])
                if "content" in delta:
                    content.append(delta["content"])
    return chunks, saw_done, "".join(reasoning), "".join(content), usage


def wait_for_metrics(base, predicate, timeout=15):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        metrics = http_metrics(base)
        if predicate(metrics):
            return metrics
        time.sleep(0.025)
    raise AssertionError(f"Expected metric update, last scrape: {metrics}")


def check_live_generation_metrics(base, model):
    live = "xe_serve_live_generation_tokens_total"
    completed = "xe_serve_generation_tokens_total"
    running = "xe_serve_num_requests_running"
    waiting = "xe_serve_num_requests_waiting"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": (
            "Write a detailed engineering handbook for a local photo archive. "
            "Cover backups, indexing, search, importing, storage, and recovery, with worked examples."
        )}],
        "max_tokens": 768,
        "temperature": 0,
        "enable_thinking": False,
    }
    before = http_metrics(base)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(http_post_json, base, "/v1/chat/completions", payload)
        wait_for_metrics(base, lambda m: m[running] == 1 and
                         m[live] > before[live] and m[completed] == before[completed])
        status, response = future.result()
        assert status == 200
    assert_http_metrics(before, http_metrics(base), [response["usage"]])

    # The backend counts terminal EOS even though no chunk is emitted for it.
    before = http_metrics(base)
    status, response = http_post_json(base, "/v1/chat/completions", {
        **payload, "messages": [{"role": "user", "content": "Reply with only the word OK."}],
        "max_tokens": 128,
    })
    assert status == 200 and response["choices"][0]["finish_reason"] == "stop", response
    assert_http_metrics(before, http_metrics(base), [response["usage"]])

    # Close a stream after it has started. Count everything the backend
    # accounted for, including any tokens buffered by the asynchronous scheduler.
    before = http_metrics(base)
    request = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps({**payload, "stream": True}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=30) as stream:
        for raw in stream:
            if not raw.startswith(b"data: {"):
                continue
            choices = json.loads(raw[6:]).get("choices", [])
            if choices and choices[0].get("delta", {}).get("content"):
                break
        else:
            raise AssertionError("Stream did not emit any content")
        during = http_metrics(base)
        assert during[running] == 1 and during[completed] == before[completed], during
    after = wait_for_metrics(base, lambda m: m[completed] > before[completed] and
                             m[running] == 0 and m[waiting] == 0)
    assert after[live] - before[live] == after[completed] - before[completed], (before, after)
    print("[PASS] Live generation counter before completion, terminal EOS, and stream disconnect")


def raw_http_status(port: int, raw_bytes: bytes) -> int:
    with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
        s.sendall(raw_bytes)
        resp = s.recv(4096).decode("utf-8", errors="replace")
        first = resp.splitlines()[0] if resp else ""
        return int(first.split()[1]) if len(first.split()) >= 2 else 0


def main():
    ap = argparse.ArgumentParser(
        description="Verify xe-serve OpenAI HTTP/SSE server end-to-end. Pass extra xe-serve flags after '--' or directly."
    )
    ap.add_argument("--bin", default=str(Path(__file__).resolve().parent.parent / "build" / "xe-serve"))
    ap.add_argument("--model", required=True, help="Path to model directory")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--max-seq", type=int, default=4096)
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]

    base = f"http://127.0.0.1:{args.port}"
    cmd = [
        args.bin, "serve", "--device", str(args.device), "--model", args.model,
        "--host", "127.0.0.1", "--port", str(args.port), "--max-seq", str(args.max_seq),
    ] + extra
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        t0 = time.time()
        ready = False
        while time.time() - t0 < 180:
            if proc.poll() is not None:
                raise RuntimeError(f"Server exited early (rc={proc.returncode}):\n{proc.stdout.read()}")
            try:
                st, h = http_get(base, "/health")
                if st == 200 and h.get("status") == "ok":
                    ready = True
                    print(f"[PASS] /health ({time.time() - t0:.2f}s): {h}")
                    break
            except Exception:
                time.sleep(0.3)
        if not ready:
            raise RuntimeError("Server did not become ready within 180s")

        st, models = http_get(base, "/v1/models")
        assert st == 200 and len(models["data"]) == 1
        mid = models["data"][0]["id"]
        print(f"[PASS] /v1/models: {mid}")

        p1 = {
            "model": mid,
            "messages": [{"role": "user", "content": "What is the capital of France? Reply concisely."}],
            "max_tokens": 96,
            "seed": 42,
            "stream": False,
        }
        metrics_before = http_metrics(base)
        st, r1 = http_post_json(base, "/v1/chat/completions", p1)
        assert st == 200
        m1 = r1["choices"][0]["message"]
        print(f"[PASS] non-stream: content={m1.get('content', '')[:80]!r} usage={r1['usage']}")

        filtered = dict(p1, max_tokens=8, temperature=0.7,
                        presence_penalty=1.5, frequency_penalty=0.25,
                        repetition_penalty=1.15, min_p=0.05)
        st, out = http_post_json(base, "/v1/chat/completions", filtered)
        assert st == 200 and out["usage"]["completion_tokens"] > 0
        for field, value in [("min_p", -0.01), ("min_p", 1.01),
                             ("frequency_penalty", -2.01), ("presence_penalty", "1.5"),
                             ("repetition_penalty", 0), ("repetition_penalty", 10.1)]:
            try:
                http_post_json(base, "/v1/chat/completions", dict(filtered, **{field: value}))
            except urllib.error.HTTPError as error:
                assert error.code == 400
            else:
                raise AssertionError(f"accepted invalid {field}={value!r}")
        print("[PASS] sampling filters honored and invalid values rejected")

        p2 = {
            "model": mid,
            "messages": [{"role": "user", "content": "¿Cuál es la capital de España? Responde en una frase corta."}],
            "max_tokens": 96,
            "seed": 42,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        chunks, done, reas2, cont2, u2 = http_post_sse(base, "/v1/chat/completions", p2)
        assert done and chunks > 0
        assert "\ufffd" not in reas2 and "\ufffd" not in cont2
        print(f"[PASS] SSE stream ({chunks} chunks, UTF-8 clean): content={cont2[:80]!r} usage={u2}")
        assert u2 is not None
        # Every completion served since metrics_before counts: the JSON request, the sampling-filter
        # request above (its rejected variants return 400 before any token is processed) and the stream.
        assert_http_metrics(metrics_before, http_metrics(base), [r1["usage"], out["usage"], u2])
        print("[PASS] Prometheus accounting for JSON and SSE")
        check_live_generation_metrics(base, mid)

        st, r3 = http_post_json(base, "/v1/chat/completions", p1)
        assert st == 200 and r3["choices"][0]["message"] == m1, "State leak between consecutive requests!"
        print("[PASS] back-to-back state reset bit-exact")

        # Stop-string holdback check (should never leak stop string into output)
        p_stop = {
            "model": mid,
            "messages": [{"role": "user", "content": "Count from 1 to 10 separated by commas."}],
            "max_tokens": 96,
            "seed": 42,
            "stop": ["5"],
            "stream": False,
        }
        st, r_stop = http_post_json(base, "/v1/chat/completions", p_stop)
        assert st == 200 and "5" not in r_stop["choices"][0]["message"].get("content", "")
        print("[PASS] stop-string holdback")

        # Security / crash-resistance regressions:
        # 1) Chunked transfer integer wrap-around (chunk 1 + FFFFFFFFFFFFFFFF) -> 413, server stays alive
        chunk_bomb = (
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Transfer-Encoding: chunked\r\n\r\n"
            b"1\r\na\r\n"
            b"FFFFFFFFFFFFFFFF\r\n\r\n"
        )
        rc_chunk = raw_http_status(args.port, chunk_bomb)
        assert rc_chunk == 413, f"Expected 413 on chunk overflow bomb, got {rc_chunk}"

        # 2) Deeply nested JSON (200 KiB of '[') -> 400, server stays alive
        nest_body = b"[" * 204800
        nest_req = (
            f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            f"Content-Length: {len(nest_body)}\r\n\r\n"
        ).encode() + nest_body
        rc_nest = raw_http_status(args.port, nest_req)
        assert rc_nest == 400, f"Expected 400 on JSON nesting bomb, got {rc_nest}"

        # 3) Standard 404 & malformed JSON 400
        for path, body, exp in [("/nonexistent", None, 404), ("/v1/chat/completions", b"{bad json", 400)]:
            try:
                req = urllib.request.Request(
                    base + path, data=body, headers={"Content-Type": "application/json"} if body else {}
                )
                urllib.request.urlopen(req, timeout=10)
                raise AssertionError(f"Expected HTTP {exp}")
            except urllib.error.HTTPError as e:
                assert e.code == exp, f"Expected HTTP {exp}, got {e.code}"

        # Confirm server is still healthy after all adversarial inputs
        st, h_after = http_get(base, "/health")
        assert st == 200 and h_after.get("status") == "ok"
        print("[PASS] crash-resistance (chunked overflow 413, 200 KiB JSON nesting 400, 404, post-check /health ok)")
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            rc = proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise AssertionError("Server did not shut down cleanly on SIGTERM within 10s")
        assert rc == 0, f"Expected clean SIGTERM exit code 0, got {rc}"
        print(f"[PASS] clean SIGTERM shutdown (rc={rc})")


if __name__ == "__main__":
    main()
