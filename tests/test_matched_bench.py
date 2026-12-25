#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""GPU-free unit tests for tools/xe_matched_bench.py."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import xe_matched_bench as mb  # noqa: E402


def test_suite_shapes_and_separation() -> None:
    assert len(mb.MIXED_PROMPTS) == 10
    domains = [p["domain"] for p in mb.MIXED_PROMPTS]
    assert set(domains) == {"Math", "Code", "Tool", "Prose", "Chat"}
    assert all(domains.count(d) == 2 for d in set(domains))
    assert len({p["id"] for p in mb.MIXED_PROMPTS}) == 10

    assert len(mb.GSM8K_PROMPTS) == 20
    assert len({p["id"] for p in mb.GSM8K_PROMPTS}) == 20
    assert all(p.get("answer") for p in mb.GSM8K_PROMPTS)

    assert len(mb.COPY_EDIT_PROMPTS) == 4
    assert all("merge_intervals" in p["prompt"] for p in mb.COPY_EDIT_PROMPTS)
    assert "copy" not in json.dumps(mb.MIXED_PROMPTS)


def test_parse_depths() -> None:
    assert mb.parse_depths("4k,16K,32768,64k,128k,256k") == [4000, 16000, 32768, 64000, 128000, 256000]
    assert mb.parse_depths("4096, 16384, 1M, 4096") == [4096, 16384, 1000000]
    assert mb.parse_depths("") == []
    for bad in ("0", "abc", "12x"):
        try:
            mb.parse_depths(bad)
            raise AssertionError(f"accepted bad depth {bad}")
        except ValueError:
            pass


def test_helpers_kl_ndiff_tv() -> None:
    a = ["a", "b", "c"]
    assert mb.token_ndiff(a, a) == 0
    assert mb.token_ndiff(a, ["a", "x", "c"]) == 1
    assert mb.token_ndiff(a, None) is None

    ta = [{"token": "x", "logprob": -0.1}, {"token": "y", "logprob": -2.3}]
    assert abs(mb.topk_kl(ta, ta)) < 1e-12
    assert abs(mb.js_divergence(ta, ta)) < 1e-12
    tb = [{"token": "x", "logprob": -2.3}, {"token": "y", "logprob": -0.1}]
    assert mb.topk_kl(ta, tb) > 0.1
    assert 0.0 < mb.js_divergence(ta, tb) <= 1.0
    assert mb.topk_kl([], ta) is None
    assert mb.js_divergence([], ta) is None

    assert mb.total_variation({"x": 2}, {"x": 2}) == 0.0
    assert mb.total_variation({"x": 2}, {"y": 2}) == 1.0
    assert mb.total_variation({"x": 1}, {}) is None

    assert mb.median([1.0, 3.0, 2.0]) == 2.0
    assert mb.median([]) is None


def test_stream_chat_parses_sse_and_usage() -> None:
    events = [
        {"choices": [{"delta": {"reasoning_content": "think "}}]},
        {"choices": [{"delta": {"content": "hello"}}]},
        {"choices": [{"delta": {"content": " world"}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 3,
                                  "prompt_tokens_details": {"cached_tokens": 0}},
         "timings": {"prompt_per_second": 1000.0, "predicted_per_second": 80.0}},
    ]
    raw = b"".join(f"data: {json.dumps(e)}\n\n".encode() for e in events) + b"data: [DONE]\n\n"
    resp = io.BytesIO(raw)

    class Conn:
        def request(self, *a, **k):
            pass

        def getresponse(self):
            class R:
                status = 200
                def readline(self):
                    return resp.readline()
            return R()

        def close(self):
            pass

    with patch.object(mb, "_connection", return_value=(Conn(), "/v1")), \
            patch.object(mb.time, "perf_counter", side_effect=[0.0, 0.1, 0.2, 0.3, 0.35]):
        r = mb.stream_chat("http://x/v1", "m", "hi", 8, 1.0, 0.95, 20, 42)
    assert r["ok"]
    assert r["prompt_tokens"] == 20 and r["completion_tokens"] == 3
    assert r["text"] == "think hello world"
    assert r["decode_tps"] == 80.0 and r["prefill_tps"] == 1000.0
    assert r["cached_tokens"] == 0


def test_stream_chat_rejects_sse_error() -> None:
    raw = b'data: {"error":{"message":"boom"}}\n\ndata: [DONE]\n\n'
    resp = io.BytesIO(raw)

    class Conn:
        def request(self, *a, **k):
            pass

        def getresponse(self):
            class R:
                status = 200
                def readline(self):
                    return resp.readline()
            return R()

        def close(self):
            pass

    with patch.object(mb, "_connection", return_value=(Conn(), "/v1")):
        r = mb.stream_chat("http://x/v1", "m", "hi", 8, 1.0, 0.95, 20, 42)
    assert not r["ok"] and "SSE error" in r["error"]


def test_run_suite_headline_excludes_gsm_and_copy() -> None:
    calls = []

    def fake_stream(base, model, prompt, max_tokens, temp, top_p, top_k, seed, api_key,
                    thinking, timeout):
        calls.append(prompt)
        return {"ok": True, "prompt_tokens": 20, "completion_tokens": 10, "cached_tokens": 0,
                "decode_tps": 50.0 + (seed % 3), "prefill_tps": 1000.0, "ttft_ms": 20.0,
                "wall_ms": 250.0, "wall_tps": 40.0, "decode_s": 0.2}

    with patch.object(mb, "stream_chat", side_effect=fake_stream):
        mixed = mb._run_suite("http://x/v1", "m", mb.MIXED_PROMPTS, 32, 1.0, 0.95, 20, 42, 2,
                              "default", "", "n", "mixed", 60)
    assert mixed["status"] == "ok" and mixed["summary"]["ok_runs"] == 20
    assert mixed["summary"]["cached_tokens_max"] == 0
    assert set(mixed["by_domain"]) == {"Math", "Code", "Tool", "Prose", "Chat"}
    assert mixed["headline_decode_tps_median"] is not None
    report = {
        "meta": {"suite_version": mb.SUITE_VERSION, "timestamp_utc": "now", "model": "m",
                 "temp": 1.0, "top_p": 0.95, "top_k": 20, "seed": 42, "repeats": 2, "thinking": "default"},
        "mixed": mixed,
        "gsm8k": {"summary": {"ok_runs": 1, "runs": 1, "decode_tps_median": 999.0}},
        "copy_lookup": {"summary": {"ok_runs": 2, "runs": 2, "decode_tps_median": 777.0},
                        "declared_state": "unknown"},
    }
    md = mb.build_markdown(report)
    headline = md.split("## Headline", 1)[1].split("## Separate Suite", 1)[0]
    assert "999.0" not in headline and "777.0" not in headline
    assert "## Separate Suite" in md and "## Separate Regime" in md
    assert "declared_state" not in md and "`unknown`" in md


def test_fit_context_prompt_and_context_suite() -> None:
    def count(text: str) -> int:
        return 50 + len(text.splitlines()) * 3

    prompt, fitted = mb.fit_context_prompt(count, 400, "nonce1234")
    assert prompt is not None and "PASSKEY: PASS-ce1234" in prompt and fitted <= 400
    assert fitted == count(prompt)
    assert mb.fit_context_prompt(count, 10, "x")[0] is None


def test_spec_proof_pass_and_fail() -> None:
    def make_content(tokens, lp=-0.1):
        return {"content": "".join(tokens), "completion_tokens": len(tokens),
                "logprobs_content": [
                    {"token": t, "logprob": lp,
                     "top_logprobs": [{"token": t, "logprob": lp}, {"token": "alt", "logprob": lp - 1.0}]}
                    for t in tokens
                ]}

    def common(base, model, prompt, max_tokens, temp, top_p, top_k, api_key, seed, thinking,
               logprobs, top_logprobs, timeout):
        out = {"ok": True, **make_content(["A", "B", "C"])}
        if base == "http://t/v1":
            out.update(spec_drafted=3, spec_accepted=2)
        return out

    prompts = [{"id": "p1", "prompt": "hello"}]
    with patch.object(mb, "chat_completion", side_effect=common):
        res = mb.run_spec_proof("http://s/v1", "http://t/v1", "m", "m", "", 1.0, 0.95, 20, "default",
                                prompts, 16, [1, 2], "n", 30)
    assert res["verdict_pass"] is True
    assert res["greedy_parity"]["total_token_ndiff"] == 0
    assert res["seeded_t_gt_0"]["agreement_pct"] == 100.0
    assert res["distribution_check"]["mean_topk_symmetric_kl"] == 0.0
    assert res["distribution_check"]["mean_topk_js_divergence"] == 0.0
    assert res["spec_acceptance"]["accept_rate_pct"] == 66.67
    md = mb.build_markdown({"meta": {"suite_version": "x", "timestamp_utc": "now", "model": "m",
                                    "temp": 1, "top_p": 0.95, "top_k": 20, "seed": 1,
                                    "repeats": 1, "thinking": "default"},
                            "spec_proof": res})
    assert "**PASS**" in md
    assert "| Check | Result | Required | Pass |" in md and "Top-K JS divergence" in md

    def differing(base, model, prompt, max_tokens, temp, top_p, top_k, api_key, seed, thinking,
                  logprobs, top_logprobs, timeout):
        toks = ["A", "B", "C"] if base == "http://s/v1" else ["A", "X", "C"]
        return {"ok": True, **make_content(toks)}

    with patch.object(mb, "chat_completion", side_effect=differing):
        bad = mb.run_spec_proof("http://s/v1", "http://t/v1", "m", "m", "", 1.0, 0.95, 20, "default",
                                prompts, 16, [1, 2], "n", 30)
    assert bad["verdict_pass"] is False
    assert bad["greedy_parity"]["total_token_ndiff"] > 0


def test_end_to_end_stub_http_server() -> None:
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj):
            body = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._json({"data": [{"id": "stub-model"}]})

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/v1/tokenize":
                return self._json({"count": 64 + len(req["messages"][0]["content"].splitlines()) * 2})
            if not req.get("stream"):
                return self._json({"choices": [{"message": {"content": "ok"}}],
                                   "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                                   "timings": {}})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            def ev(obj):
                self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
            ev({"choices": [{"delta": {"content": "answer "}}]})
            ev({"choices": [{"delta": {"content": "text"}, "finish_reason": "stop"}]})
            ev({"choices": [], "usage": {"prompt_tokens": 30, "completion_tokens": 2,
                                         "prompt_tokens_details": {"cached_tokens": 0}},
                "timings": {"prompt_per_second": 900.0, "predicted_per_second": 60.0}})
            self.wfile.write(b"data: [DONE]\n\n")

    srv = HTTPServer(("127.0.0.1", 0), H)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "r.json"
            md = Path(td) / "r.md"
            with patch.object(sys, "argv", ["xe_matched_bench.py", "run", "--url", f"http://127.0.0.1:{port}/v1",
                                            "--suite", "mixed", "--repeats", "1", "--max-tokens", "8",
                                            "--nonce", "testnonce", "--out", str(out), "--md", str(md)]):
                assert mb.main() == 0
            report = json.loads(out.read_text())
            assert report["schema"] == "xe_matched_bench_v1"
            assert report["mixed"]["summary"]["ok_runs"] == 10
            assert "Headline" in md.read_text()
    finally:
        srv.shutdown()
        srv.server_close()


def test_cli_rejects_greedy_speed_headline() -> None:
    with patch.object(sys, "argv", ["xe_matched_bench.py", "run", "--temp", "0"]):
        assert mb.main() == 2
    with patch.object(sys, "argv", ["xe_matched_bench.py", "run", "--auto-512", "--copy-lookup-state", "on"]):
        assert mb.main() == 2


def test_auto_512_protocol() -> None:
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj):
            body = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._json({"data": [{"id": "stub-model"}]})

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert req["temperature"] == 1.0 and req["top_p"] == 0.95
            assert req["max_tokens"] == 512 and req.get("seed") is not None
            assert req.get("chat_template_kwargs", {}).get("enable_thinking") is True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            def ev(obj):
                self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
            ev({"choices": [{"delta": {"content": "answer"}, "finish_reason": "stop"}]})
            ev({"choices": [], "usage": {"prompt_tokens": 30, "completion_tokens": 512,
                                         "prompt_tokens_details": {"cached_tokens": 0}},
                "timings": {"prompt_per_second": 900.0, "predicted_per_second": 60.0}})
            self.wfile.write(b"data: [DONE]\n\n")

    srv = HTTPServer(("127.0.0.1", 0), H)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "auto512.json"
            md = Path(td) / "auto512.md"
            with patch.object(sys, "argv", ["xe_matched_bench.py", "run", "--url", f"http://127.0.0.1:{port}/v1",
                                            "--suite", "mixed", "--auto-512", "--nonce", "auto512",
                                            "--out", str(out), "--md", str(md)]):
                assert mb.main() == 0
            report = json.loads(out.read_text())
            assert report["meta"]["auto_512"] is True
            assert report["meta"]["repeats"] == 3
            assert report["meta"]["temp"] == 1.0 and report["meta"]["top_p"] == 0.95
            assert report["mixed"]["summary"]["ok_runs"] == 30
            checks = report["auto_512_checks"]
            assert checks["verdict_pass"] is True and checks["cached_tokens_zero"] is True
            assert checks["max_tokens_512"] and checks["repeats_3"] and checks["copy_lookup_off"]
            assert "Auto-512 Flagship Protocol Checks" in md.read_text()
    finally:
        srv.shutdown()
        srv.server_close()


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("test_matched_bench: ALL PASSED")
