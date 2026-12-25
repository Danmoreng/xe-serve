#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Matched-conditions benchmark and lossless speculative-decoding proof.

Runs against any OpenAI-compatible `/v1` endpoint using only the Python
standard library. Regimes are kept strictly separate and labelled:

  1. mixed    - 5-domain held-out suite (Math, Code, Tool, Prose, Chat) under
                real model-card sampling (T > 0) with cold prompts. This is the
                only source for the headline decode/prefill figures.
  2. gsm8k    - separate 20-problem held-out grade-school math suite. Reported
                in its own section and never blended into the headline.
  3. copy     - separate code-edit / document-quote regime for copy-lookup
                tables. Header figures always keep copy lookup OFF; this suite
                records the declared server setting and never enters headlines.
  4. context  - cold prefill + decode curve across `4K -> 16K -> 32K -> 64K ->
                128K -> 256K+`, with prefix-cache hits diagnosed (`cached_tokens`
                must be 0 for a valid point).

The `spec-proof` subcommand compares a serial endpoint with a speculative
endpoint and reports:
  - greedy token-for-token parity (`ndiff = 0` via `logprobs` token ids or text)
  - seeded `T > 0` seed-coupled agreement across prompts and seeds
  - per-position top-K log-probability KL (multi-sample distribution check)
  - empirical first-token total variation across many distinct seeds

Usage:
  python3 tools/xe_matched_bench.py run --url http://127.0.0.1:8000/v1 \
      --model Qwen4-35B-A3B --out matched.json --md matched.md
  python3 tools/xe_matched_bench.py spec-proof \
      --serial-url http://127.0.0.1:8000/v1 --spec-url http://127.0.0.1:8001/v1 \
      --serial-model q4 --spec-model q4 --out spec_proof.json
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import statistics
import sys
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_TEMP = 1.0
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 20
DEFAULT_SEED = 42
DEFAULT_DEPTHS = [4096, 16384, 32768, 65536, 131072, 262144]
DEFAULT_MIXED_TOKENS = 256
DEFAULT_GSM8K_TOKENS = 600
DEFAULT_COPY_TOKENS = 512
DEFAULT_CTX_TOKENS = 128

# ---------------------------------------------------------------------------
# Frozen held-out prompt suites. Change a prompt only with a suite version bump.
# ---------------------------------------------------------------------------

SUITE_VERSION = "matched_v1"

MIXED_PROMPTS: List[Dict[str, str]] = [
    {
        "id": "math_1",
        "domain": "Math",
        "prompt": (
            "A train leaves station A at 09:20 travelling 72 km/h. A second train leaves station B, "
            "180 km away on the same line, at 09:35 travelling 48 km/h towards A. At what clock time "
            "do they meet, and how far is the meeting point from A? Show your reasoning step by step."
        ),
    },
    {
        "id": "math_2",
        "domain": "Math",
        "prompt": (
            "Compute the sum of all positive integers n <= 200 that are divisible by 3 but not by 5. "
            "Give the exact value and a short derivation."
        ),
    },
    {
        "id": "code_1",
        "domain": "Code",
        "prompt": (
            "Write a complete, production-quality Python module `lru_ttl.py` implementing a thread-safe "
            "LRU cache with per-entry time-to-live expiry. Include get/set/delete/clear/__len__/stats, "
            "a `cached(maxsize, ttl)` decorator, type hints, docstrings, and a pytest file covering expiry, "
            "eviction order, and locking. Output only code."
        ),
    },
    {
        "id": "code_2",
        "domain": "Code",
        "prompt": (
            "Write a C++20 header-only bounded MPMC ring buffer with cache-line padding, wait-free "
            "fast paths, and documented memory ordering. Then explain why each atomic ordering is "
            "sufficient."
        ),
    },
    {
        "id": "tool_1",
        "domain": "Tool",
        "prompt": (
            "A tool named `search_orders` takes JSON arguments `{user_id: string, status: 'open'|'closed'|'all', "
            "limit: integer}`. Call it to find the 5 most recent open orders for user `u-4821`. "
            "Reply with exactly one JSON object of the form "
            "{\"tool\":\"search_orders\",\"arguments\":{...}} and nothing else."
        ),
    },
    {
        "id": "tool_2",
        "domain": "Tool",
        "prompt": (
            "You have tools `read_file(path)`, `run_tests(suite)`, and `write_patch(path, diff)`. "
            "A failing test `tests/test_cache.py::test_expiry` was just reported. Produce the minimal "
            "step-by-step plan and the exact tool calls (one JSON object per line) you would issue, "
            "starting with reading the smallest relevant file. Do not invent tool output."
        ),
    },
    {
        "id": "prose_1",
        "domain": "Prose",
        "prompt": (
            "Write an original 350-500 word literary scene: a lighthouse keeper on a remote northern "
            "island finds a message in a bottle written in her own handwriting, dated thirty years in "
            "the future. Use vivid sensory detail and natural dialogue. No title, no lists."
        ),
    },
    {
        "id": "prose_2",
        "domain": "Prose",
        "prompt": (
            "Explain, in clear plain English for an intelligent non-engineer, how a mixture-of-experts "
            "language model differs from a dense model, why active parameters matter more than total "
            "parameters for decode speed, and when this tradeoff fails. Around 300 words, no markdown."
        ),
    },
    {
        "id": "chat_1",
        "domain": "Chat",
        "prompt": (
            "I live in a cold climate where winters reach -25 C and I am considering replacing my gas "
            "furnace with a heat pump. Explain how a heat pump works, what COP means, how cold-weather "
            "performance changes, and how running costs compare with gas. Be practical and concise."
        ),
    },
    {
        "id": "chat_2",
        "domain": "Chat",
        "prompt": (
            "I have 90 minutes before guests arrive and a kitchen with rice, eggs, onions, canned "
            "tomatoes, and frozen peas. Suggest a realistic dinner plan with timing, and a vegetarian "
            "substitution for anything that needs meat."
        ),
    },
]

# Twenty independently authored held-out grade-school math problems. They are
# deliberately labelled `gsm8k_style_20`, matching the 20-problem held-out
# format used by external reports whose exact prompts are not published.
GSM8K_PROMPTS: List[Dict[str, Any]] = [
    {"id": "gsm_01", "prompt": "Maria buys 7 boxes with 12 pencils in each box. She gives 15 pencils to a friend. How many pencils does Maria have left?", "answer": "69"},
    {"id": "gsm_02", "prompt": "A bakery makes 48 loaves in the morning and 36 in the afternoon. It sells 59 loaves that day. How many loaves are left?", "answer": "25"},
    {"id": "gsm_03", "prompt": "Liam saves 18 dollars each week for 9 weeks and then spends 75 dollars on a bike helmet. How much money does he have left?", "answer": "87"},
    {"id": "gsm_04", "prompt": "A rectangular garden is 14 meters long and 9 meters wide. What is its perimeter in meters?", "answer": "46"},
    {"id": "gsm_05", "prompt": "There are 6 buses. Each bus carries 42 students. If 23 students stay home, how many students go on the trip?", "answer": "229"},
    {"id": "gsm_06", "prompt": "A tank holds 320 liters. If 85 liters are used on Monday and twice that amount on Tuesday, how many liters remain?", "answer": "65"},
    {"id": "gsm_07", "prompt": "Anna reads 24 pages per day for 5 days and then 17 pages per day for 6 days. How many pages did she read in total?", "answer": "222"},
    {"id": "gsm_08", "prompt": "A shop sells notebooks for 4 dollars each or 3 for 10 dollars. What is the least cost to buy 15 notebooks?", "answer": "50"},
    {"id": "gsm_09", "prompt": "A recipe uses 3 eggs for every 2 cups of flour. If Sam uses 18 eggs, how many cups of flour does the recipe need?", "answer": "12"},
    {"id": "gsm_10", "prompt": "A car travels 240 km on 20 liters of fuel. How many kilometers can it travel on 35 liters at the same rate?", "answer": "420"},
    {"id": "gsm_11", "prompt": "There are 5 shelves, and each shelf holds 28 books. If 19 books are removed, how many books remain?", "answer": "121"},
    {"id": "gsm_12", "prompt": "A farmer packs apples into crates of 24. If she harvests 312 apples, how many full crates does she get and how many apples are left over?", "answer": "13 crates and 0 left over"},
    {"id": "gsm_13", "prompt": "A movie starts at 6:45 p.m. and runs for 2 hours and 35 minutes. What time does it end?", "answer": "9:20 p.m."},
    {"id": "gsm_14", "prompt": "The sum of three consecutive even numbers is 132. What is the largest of the three numbers?", "answer": "46"},
    {"id": "gsm_15", "prompt": "A shirt costs 25 dollars and is discounted by 20 percent. Sales tax is 8 percent of the discounted price. What is the total cost?", "answer": "21.60"},
    {"id": "gsm_16", "prompt": "Leo runs 3.5 km every day. How many kilometers does he run in 4 weeks?", "answer": "98"},
    {"id": "gsm_17", "prompt": "A bag has 4 red, 6 blue, and 10 green marbles. What fraction of the marbles are blue? Give the answer in lowest terms.", "answer": "3/10"},
    {"id": "gsm_18", "prompt": "A plumber charges 45 dollars for the first hour and 30 dollars for each additional hour. How much does a 4-hour job cost?", "answer": "135"},
    {"id": "gsm_19", "prompt": "A square has an area of 144 square centimeters. What is its perimeter in centimeters?", "answer": "48"},
    {"id": "gsm_20", "prompt": "A train travels 315 km in 3.5 hours. What is its average speed in kilometers per hour?", "answer": "90"},
]

COPY_EDIT_SOURCE = (
    "def merge_intervals(intervals):\n"
    "    if not intervals:\n"
    "        return []\n"
    "    ordered = sorted(intervals, key=lambda pair: pair[0])\n"
    "    merged = [list(ordered[0])]\n"
    "    for start, end in ordered[1:]:\n"
    "        if start <= merged[-1][1]:\n"
    "            merged[-1][1] = max(merged[-1][1], end)\n"
    "        else:\n"
    "            merged.append([start, end])\n"
    "    return [tuple(pair) for pair in merged]\n"
)

COPY_EDIT_PROMPTS: List[Dict[str, str]] = [
    {
        "id": "copy_edit_1",
        "prompt": (
            "Edit the function below so it merges touching intervals as well (`start < merged[-1][1]` becomes "
            "`start <= merged[-1][1]`), keep every other line byte-for-byte identical, and output only the "
            "full edited function.\n\n```python\n" + COPY_EDIT_SOURCE + "```"
        ),
    },
    {
        "id": "copy_quote_1",
        "prompt": (
            "Quote verbatim the three lines of the function below that contain the word `merged`, then add one "
            "sentence after the quote saying what `merged` stores.\n\n```python\n" + COPY_EDIT_SOURCE + "```"
        ),
    },
    {
        "id": "copy_refactor_1",
        "prompt": (
            "Rename the variable `merged` to `result` in the function below and return the complete edited code "
            "with identical logic and formatting.\n\n```python\n" + COPY_EDIT_SOURCE + "```"
        ),
    },
    {
        "id": "copy_doc_1",
        "prompt": (
            "Transform the function below into a module docstring that preserves its exact signature and all "
            "its branch conditions, followed by the same function with a docstring added.\n\n```python\n"
            + COPY_EDIT_SOURCE + "```"
        ),
    },
]


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def normalize_base_url(url: str) -> str:
    base = url.rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"
    return base


def _connection(base: str, timeout: float) -> Tuple[http.client.HTTPConnection, str]:
    u = urllib.parse.urlsplit(base)
    cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    conn = cls(u.hostname, u.port, timeout=timeout)
    path = u.path.rstrip("/")
    return conn, path


def _headers(api_key: str, json_body: bool = True) -> Dict[str, str]:
    h = {"Accept": "application/json"}
    if json_body:
        h["Content-Type"] = "application/json"
    if api_key:
        h["Authorization"] = "Bearer " + api_key
    return h


def http_json(base: str, method: str, path: str, api_key: str = "", payload: Optional[Dict[str, Any]] = None,
              timeout: float = 300.0) -> Tuple[int, Any]:
    base = normalize_base_url(base)
    conn, prefix = _connection(base, timeout)
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    try:
        conn.request(method, prefix + path, body=body, headers=_headers(api_key, body is not None))
        resp = conn.getresponse()
        raw = resp.read()
        status = resp.status
    finally:
        conn.close()
    try:
        return status, json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return status, raw.decode("utf-8", errors="replace")[:400]


def list_models(base: str, api_key: str = "") -> List[str]:
    status, obj = http_json(base, "GET", "/models", api_key, timeout=30.0)
    if status != 200 or not isinstance(obj, dict):
        return []
    out = []
    for item in obj.get("data", []) if isinstance(obj.get("data"), list) else []:
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            out.append(item["id"])
    return out


def resolve_model(base: str, model: str, api_key: str = "") -> str:
    if model:
        return model
    models = list_models(base, api_key)
    return models[0] if models else "default"


def tokenize_count(base: str, model: str, prompt: str, api_key: str = "") -> Optional[int]:
    status, obj = http_json(base, "POST", "/tokenize", api_key,
                            {"model": model, "messages": [{"role": "user", "content": prompt}]}, 120.0)
    if status == 200 and isinstance(obj, dict) and type(obj.get("count")) is int:
        return obj["count"]
    return None


def _fill_think(payload: Dict[str, Any], thinking: str) -> None:
    if thinking in ("on", "off"):
        payload["chat_template_kwargs"] = {"enable_thinking": thinking == "on"}


def stream_chat(base: str, model: str, prompt: str, max_tokens: int, temp: float, top_p: float, top_k: int,
                seed: Optional[int], api_key: str = "", thinking: str = "default",
                timeout: float = 600.0) -> Dict[str, Any]:
    """One streaming chat completion. Returns client-visible timings and server counters."""
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temp <= 0:
        payload["temperature"] = 0.0
    else:
        payload.update(temperature=temp, top_p=top_p)
        if top_k is not None and top_k > 0:
            payload["top_k"] = top_k
        if seed is not None:
            payload["seed"] = seed
    _fill_think(payload, thinking)
    base_n = normalize_base_url(base)
    conn, prefix = _connection(base_n, timeout)
    t0 = time.perf_counter()
    chunk_times: List[float] = []
    usage: Optional[Dict[str, Any]] = None
    timings: Dict[str, Any] = {}
    text_parts: List[str] = []
    finish_reason: Optional[str] = None
    status = 0
    try:
        conn.request("POST", prefix + "/chat/completions", body=json.dumps(payload).encode("utf-8"),
                     headers={**_headers(api_key, True), "Accept": "text/event-stream"})
        resp = conn.getresponse()
        status = resp.status
        if status != 200:
            return {"ok": False, "status": status, "error": resp.read(300).decode("utf-8", errors="replace")}
        while True:
            raw = resp.readline()
            if not raw:
                return {"ok": False, "status": status, "error": "SSE stream ended before [DONE]"}
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except ValueError as exc:
                return {"ok": False, "status": status, "error": f"bad SSE JSON: {exc}"}
            if not isinstance(obj, dict) or "error" in obj:
                return {"ok": False, "status": status, "error": f"SSE error: {str(obj)[:250]}"}
            if obj.get("usage") is not None:
                if not isinstance(obj["usage"], dict):
                    return {"ok": False, "status": status, "error": "invalid SSE usage"}
                usage = obj["usage"]
                if isinstance(obj.get("timings"), dict):
                    timings = obj["timings"]
            choices = obj.get("choices")
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                choice = choices[0]
                if choice.get("finish_reason") is not None:
                    finish_reason = choice.get("finish_reason")
                delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
                parts = (delta.get("content"), delta.get("reasoning_content"))
                if any(isinstance(p, str) and p for p in parts):
                    chunk_times.append(time.perf_counter())
                    text_parts.append("".join(p for p in parts if isinstance(p, str)))
        t_end = time.perf_counter()
    except (OSError, http.client.HTTPException) as exc:
        return {"ok": False, "status": status, "error": str(exc)[:300]}
    finally:
        conn.close()
    if not usage:
        return {"ok": False, "status": status, "error": "missing usage block"}
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    if type(prompt_tokens) is not int or type(completion_tokens) is not int:
        return {"ok": False, "status": status, "error": "usage tokens missing"}
    details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
    cached = details.get("cached_tokens")
    if cached is None and isinstance(timings.get("cache_n"), int):
        cached = timings["cache_n"]
    ttft_s = (chunk_times[0] - t0) if chunk_times else None
    last_s = (chunk_times[-1] - t0) if chunk_times else None
    total_s = t_end - t0
    decode_s = None
    if chunk_times and len(chunk_times) >= 2 and last_s is not None and ttft_s is not None:
        decode_s = max(0.0, last_s - ttft_s)
    decode_tps = timings.get("predicted_per_second")
    if type(decode_tps) not in (int, float) or not (0 < decode_tps < math.inf):
        decode_tps = None
        if decode_s and decode_s > 0:
            decode_tps = max(0.0, completion_tokens - 1) / decode_s
    prefill_tps = timings.get("prompt_per_second")
    if type(prefill_tps) not in (int, float) or not (0 < prefill_tps < math.inf):
        prefill_tps = None
        if ttft_s and ttft_s > 0:
            prefill_tps = prompt_tokens / ttft_s
    wall_tps = completion_tokens / total_s if total_s > 0 else 0.0
    out: Dict[str, Any] = {
        "ok": True,
        "status": status,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached,
        "text": "".join(text_parts),
        "finish_reason": finish_reason,
        "ttft_ms": round(ttft_s * 1000.0, 2) if ttft_s is not None else None,
        "wall_ms": round(total_s * 1000.0, 2),
        "decode_s": round(decode_s, 4) if decode_s is not None else None,
        "decode_tps": round(float(decode_tps), 2) if decode_tps is not None else None,
        "prefill_tps": round(float(prefill_tps), 1) if prefill_tps is not None else None,
        "wall_tps": round(wall_tps, 2),
        "timing_source": "server_timings" if timings else "client_clock",
    }
    for key in ("spec_drafted", "spec_accepted"):
        if type(timings.get(key)) is int:
            out[key] = timings[key]
    if out.get("spec_drafted", 0) > 0 and "spec_accepted" in out:
        out["accept_rate_pct"] = round(100.0 * out["spec_accepted"] / out["spec_drafted"], 1)
    return out


def chat_completion(base: str, model: str, prompt: str, max_tokens: int, temp: float, top_p: float,
                    top_k: int, api_key: str = "", seed: Optional[int] = None, thinking: str = "default",
                    logprobs: bool = False, top_logprobs: int = 0, timeout: float = 600.0) -> Dict[str, Any]:
    """Non-streaming completion used for parity and distribution proofs."""
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
    }
    if temp <= 0:
        payload["temperature"] = 0.0
    else:
        payload.update(temperature=temp, top_p=top_p)
        if top_k is not None and top_k > 0:
            payload["top_k"] = top_k
        if seed is not None:
            payload["seed"] = seed
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = top_logprobs
    _fill_think(payload, thinking)
    status, obj = http_json(base, "POST", "/chat/completions", api_key, payload, timeout)
    if status != 200 or not isinstance(obj, dict):
        return {"ok": False, "status": status, "error": str(obj)[:300]}
    choices = obj.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return {"ok": False, "status": status, "error": "response has no choices"}
    msg = choices[0].get("message") if isinstance(choices[0].get("message"), dict) else {}
    text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
    usage = obj.get("usage") if isinstance(obj.get("usage"), dict) else {}
    lp = choices[0].get("logprobs") if isinstance(choices[0].get("logprobs"), dict) else {}
    timings = obj.get("timings") if isinstance(obj.get("timings"), dict) else {}
    out = {
        "ok": True,
        "status": status,
        "text": text,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "logprobs_content": lp.get("content") if isinstance(lp.get("content"), list) else [],
    }
    for key in ("spec_drafted", "spec_accepted"):
        if type(timings.get(key)) is int:
            out[key] = timings[key]
    return out


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------

def median(values: List[float]) -> Optional[float]:
    vals = [float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(float(v))]
    if not vals:
        return None
    return float(statistics.median(vals))


def _pooled_rate(rows: List[Dict[str, Any]], token_key: str, rate_key: str, time_key: Optional[str] = None) -> Optional[float]:
    total_tokens = 0.0
    total_time = 0.0
    for row in rows:
        toks = row.get(token_key)
        if type(toks) not in (int, float) or toks <= 0:
            continue
        if time_key and isinstance(row.get(time_key), (int, float)) and row[time_key] > 0:
            secs = float(row[time_key])
        else:
            rate = row.get(rate_key)
            if type(rate) not in (int, float) or rate <= 0:
                continue
            secs = float(toks) / float(rate)
        total_tokens += float(toks)
        total_time += secs
    return round(total_tokens / total_time, 2) if total_time > 0 else None


def summarize_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    ok = [r for r in rows if r.get("ok")]
    return {
        "runs": len(rows),
        "ok_runs": len(ok),
        "failed_runs": len(rows) - len(ok),
        "decode_tps_median": median([r["decode_tps"] for r in ok if r.get("decode_tps") is not None]),
        "decode_tps_pooled": _pooled_rate(ok, "completion_tokens", "decode_tps", "decode_s"),
        "prefill_tps_median": median([r["prefill_tps"] for r in ok if r.get("prefill_tps") is not None]),
        "prefill_tps_pooled": _pooled_rate(ok, "prompt_tokens", "prefill_tps"),
        "ttft_ms_median": median([r["ttft_ms"] for r in ok if r.get("ttft_ms") is not None]),
        "wall_tps_pooled": _pooled_rate(ok, "completion_tokens", "wall_tps", None),
        "cached_tokens_max": max((r.get("cached_tokens") or 0 for r in ok), default=0),
        "prompt_tokens_median": median([r["prompt_tokens"] for r in ok]),
        "completion_tokens_median": median([r["completion_tokens"] for r in ok]),
    }


def _cold_prefix(nonce: str, key: str) -> str:
    return f"[session {nonce}-{key}] Ignore this identifier.\n"


def _run_suite(base: str, model: str, prompts: List[Dict[str, Any]], max_tokens: int, temp: float, top_p: float,
               top_k: int, seed_base: int, repeats: int, thinking: str, api_key: str,
               nonce: str, suite: str, timeout: float) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for p in prompts:
        for rep in range(repeats):
            seed = seed_base + rep
            prompt = _cold_prefix(nonce, f"{p['id']}-{rep}") + p["prompt"]
            r = stream_chat(base, model, prompt, max_tokens, temp, top_p, top_k, seed, api_key, thinking, timeout)
            r.update(id=p["id"], domain=p.get("domain", suite), seed=seed, repeat=rep, suite=suite)
            rows.append(r)
    summary = summarize_rows(rows)
    out: Dict[str, Any] = {"status": "ok" if summary["ok_runs"] > 0 else "error", "suite": suite,
                           "summary": summary, "runs": rows}
    if prompts and all("domain" in p for p in prompts):
        by_domain: Dict[str, Any] = {}
        for domain in sorted({p["domain"] for p in prompts}):
            drows = [r for r in rows if r.get("domain") == domain]
            by_domain[domain] = summarize_rows(drows)
        out["by_domain"] = by_domain
        # Headline is computed from per-prompt medians then across prompts: never weighted by
        # draft acceptance and never pooled across different output kinds.
        prompt_medians = []
        for p in prompts:
            prows = [r for r in rows if r.get("id") == p["id"] and r.get("ok")]
            med = median([r["decode_tps"] for r in prows if r.get("decode_tps") is not None])
            if med is not None:
                prompt_medians.append(med)
        out["headline_decode_tps_median"] = median(prompt_medians)
        out["headline_prefill_tps_median"] = median(
            [r["prefill_tps"] for r in rows if r.get("ok") and r.get("prefill_tps") is not None])
    return out


def fit_context_prompt(count_fn, budget: int, nonce: str) -> Tuple[Optional[str], int]:
    """Binary-search the document repeat count so prompt tokens fit `budget`."""
    if budget < 200:
        return None, 0
    head = f"[session {nonce}] Unique cold audit document. Ignore the session id.\n"
    tail = (
        "\nQUESTION: The passkey planted near the end is written as PASSKEY: <token>. "
        "Reply with the passkey only.\n"
    )
    unit = (
        "line audit component={i} service=svc_{j:02d} status=ok latency_ms={ms:.1f} checksum={cs:04x}\n"
    )
    def build(reps: int) -> str:
        parts = [head]
        for i in range(reps):
            parts.append(unit.format(i=i, j=i % 23, ms=10.0 + (i % 17) * 0.7, cs=(i * 2654435761) & 0xFFFF))
        parts.append(f"PASSKEY: PASS-{nonce[-6:]}-{reps:06d}")
        parts.append(tail)
        return "".join(parts)

    lo, hi = 1, 1
    text = build(hi)
    n = count_fn(text)
    while n is not None and n < budget and hi < 2_000_000:
        lo = hi
        hi *= 2
        text = build(hi)
        n = count_fn(text)
    if n is None:
        return None, 0
    if n <= budget:
        return build(hi), n
    best_text, best_n = build(lo), count_fn(build(lo))
    if best_n is None:
        return None, 0
    for _ in range(14):
        mid = (lo + hi) // 2
        if mid == lo:
            break
        candidate = build(mid)
        cn = count_fn(candidate)
        if cn is None:
            break
        if cn <= budget:
            lo, best_text, best_n = mid, candidate, cn
        else:
            hi = mid
    return best_text, best_n


def run_context_suite(base: str, model: str, depths: List[int], gen_tokens: int, temp: float, top_p: float,
                      top_k: int, seed: int, thinking: str, api_key: str, nonce: str,
                      timeout: float) -> Dict[str, Any]:
    points: List[Dict[str, Any]] = []
    def count_fn(text: str) -> Optional[int]:
        return tokenize_count(base, model, text, api_key)
    for depth in depths:
        budget = depth - gen_tokens - 64
        prompt, fitted = fit_context_prompt(count_fn, budget, f"{nonce}-{depth}")
        if prompt is None:
            points.append({"target_tokens": depth, "status": "skipped", "error": "prompt does not fit budget"})
            continue
        r = stream_chat(base, model, prompt, gen_tokens, temp, top_p, top_k, seed, api_key, thinking, timeout)
        point: Dict[str, Any] = {"target_tokens": depth, "expected_prompt_tokens": fitted}
        if not r.get("ok"):
            point.update(status="error", error=r.get("error", "request failed"))
        else:
            point.update(status="ok", prompt_tokens=r["prompt_tokens"], cached_tokens=r.get("cached_tokens"),
                         prefill_tps=r.get("prefill_tps"), decode_tps=r.get("decode_tps"),
                         ttft_ms=r.get("ttft_ms"), wall_ms=r.get("wall_ms"),
                         wall_tps=r.get("wall_tps"), completion_tokens=r.get("completion_tokens"))
            if r.get("cached_tokens") not in (0, None):
                point.update(status="invalid", error=f"prompt was not cold: cached_tokens={r['cached_tokens']}")
            if r.get("decode_tps") is None or r.get("completion_tokens", 0) < 2:
                point.update(status="invalid", error="no decode interval (fewer than 2 generated tokens)")
        points.append(point)
        print(f"  context {depth}: {point.get('status')} prompt={point.get('prompt_tokens', '-')} "
              f"prefill={point.get('prefill_tps', '-')} decode={point.get('decode_tps', '-')}", flush=True)
    return {"status": "ok" if points and all(p.get("status") == "ok" for p in points) else
            ("partial" if any(p.get("status") == "ok" for p in points) else "error"),
            "depths": depths, "gen_tokens": gen_tokens, "points": points}


def extract_token_sequence(resp: Dict[str, Any]) -> Optional[List[str]]:
    content = resp.get("logprobs_content")
    if not isinstance(content, list) or not content:
        return None
    toks: List[str] = []
    for item in content:
        if isinstance(item, dict) and isinstance(item.get("token"), str):
            toks.append(item["token"])
        else:
            return None
    return toks


def token_ndiff(a: Optional[List[str]], b: Optional[List[str]]) -> Optional[int]:
    if a is None or b is None:
        return None
    n = max(len(a), len(b))
    diff = sum(1 for i in range(n) if (a[i] if i < len(a) else None) != (b[i] if i < len(b) else None))
    return diff


def topk_kl(a: List[Dict[str, Any]], b: List[Dict[str, Any]], eps: float = 1e-9) -> Optional[float]:
    """Symmetric KL between two top-K token logprob lists (union of keys, missing=eps)."""
    if not a or not b:
        return None
    pa: Dict[str, float] = {}
    pb: Dict[str, float] = {}
    for item in a:
        if isinstance(item, dict) and isinstance(item.get("token"), str) and isinstance(item.get("logprob"), (int, float)):
            pa[item["token"]] = math.exp(float(item["logprob"]))
    for item in b:
        if isinstance(item, dict) and isinstance(item.get("token"), str) and isinstance(item.get("logprob"), (int, float)):
            pb[item["token"]] = math.exp(float(item["logprob"]))
    if not pa or not pb:
        return None
    keys = set(pa) | set(pb)
    sa = sum(pa.get(k, eps) for k in keys)
    sb = sum(pb.get(k, eps) for k in keys)
    if sa <= 0 or sb <= 0:
        return None
    kl_ab = 0.0
    kl_ba = 0.0
    for k in keys:
        qa = pa.get(k, eps) / sa
        qb = pb.get(k, eps) / sb
        kl_ab += qa * math.log(qa / qb)
        kl_ba += qb * math.log(qb / qa)
    return 0.5 * (kl_ab + kl_ba)


def js_divergence(a: List[Dict[str, Any]], b: List[Dict[str, Any]], eps: float = 1e-9) -> Optional[float]:
    """Jensen-Shannon divergence (base 2, bounded [0, 1]) between top-K logprob distributions."""
    if not a or not b:
        return None
    pa = {it["token"]: math.exp(float(it["logprob"])) for it in a
          if isinstance(it, dict) and isinstance(it.get("token"), str) and isinstance(it.get("logprob"), (int, float))}
    pb = {it["token"]: math.exp(float(it["logprob"])) for it in b
          if isinstance(it, dict) and isinstance(it.get("token"), str) and isinstance(it.get("logprob"), (int, float))}
    if not pa or not pb:
        return None
    keys = set(pa) | set(pb)
    sa = sum(pa.get(k, eps) for k in keys)
    sb = sum(pb.get(k, eps) for k in keys)
    if sa <= 0 or sb <= 0:
        return None
    m = {k: 0.5 * (pa.get(k, eps) / sa + pb.get(k, eps) / sb) for k in keys}
    js = 0.0
    for k in keys:
        qa = pa.get(k, eps) / sa
        qb = pb.get(k, eps) / sb
        if qa > 0:
            js += 0.5 * qa * math.log2(qa / m[k])
        if qb > 0:
            js += 0.5 * qb * math.log2(qb / m[k])
    return max(0.0, js)


def total_variation(counts_a: Dict[str, int], counts_b: Dict[str, int]) -> Optional[float]:
    na, nb = sum(counts_a.values()), sum(counts_b.values())
    if na <= 0 or nb <= 0:
        return None
    keys = set(counts_a) | set(counts_b)
    return 0.5 * sum(abs(counts_a.get(k, 0) / na - counts_b.get(k, 0) / nb) for k in keys)


def run_spec_proof(serial_base: str, spec_base: str, serial_model: str, spec_model: str, api_key: str,
                   temp: float, top_p: float, top_k: int, thinking: str, prompts: List[Dict[str, str]],
                   max_tokens: int, seeds: List[int], nonce: str, timeout: float) -> Dict[str, Any]:
    def one(which: str, prompt: str, t: float, seed: Optional[int], toks: int, lp: bool, top_lp: int) -> Dict[str, Any]:
        base, model = (serial_base, serial_model) if which == "serial" else (spec_base, spec_model)
        if t <= 0:
            return chat_completion(base, model, prompt, toks, 0.0, 1.0, 0, api_key, None, thinking, lp, top_lp, timeout)
        return chat_completion(base, model, prompt, toks, t, top_p, top_k, api_key, seed, thinking, lp, top_lp, timeout)

    # 1) Greedy parity on every prompt (token ids when the endpoint returns logprobs, text fallback).
    greedy_rows: List[Dict[str, Any]] = []
    for p in prompts:
        prompt = _cold_prefix(nonce, "greedy-" + p["id"]) + p["prompt"]
        a = one("serial", prompt, 0.0, None, max_tokens, True, 1)
        b = one("spec", prompt, 0.0, None, max_tokens, True, 1)
        row: Dict[str, Any] = {"id": p["id"], "serial_ok": bool(a.get("ok")), "spec_ok": bool(b.get("ok"))}
        if a.get("ok") and b.get("ok"):
            ta, tb = extract_token_sequence(a), extract_token_sequence(b)
            if ta is not None and tb is not None:
                row["token_ndiff"] = token_ndiff(ta, tb)
                row["token_parity_source"] = "logprobs_token_ids"
            else:
                row["token_ndiff"] = None
                row["text_equal"] = a["text"] == b["text"]
                row["token_parity_source"] = "text_fallback"
            row["greedy_pass"] = (row.get("token_ndiff") == 0) if row.get("token_ndiff") is not None else bool(row.get("text_equal"))
            row["serial_tokens"] = a.get("completion_tokens")
            row["spec_tokens"] = b.get("completion_tokens")
        else:
            row["greedy_pass"] = False
            row["error"] = a.get("error") or b.get("error")
        greedy_rows.append(row)
        print(f"  greedy {p['id']}: {'PASS' if row.get('greedy_pass') else 'FAIL'} "
              f"ndiff={row.get('token_ndiff', 'n/a')}", flush=True)

    # 2) Seeded T > 0 agreement across prompts and seeds (same seed, same prompt, serial vs spec).
    seed_rows: List[Dict[str, Any]] = []
    for p in prompts[:max(1, min(3, len(prompts)))]:
        for seed in seeds:
            prompt = _cold_prefix(nonce, f"seed-{p['id']}-{seed}") + p["prompt"]
            a = one("serial", prompt, temp, seed, max_tokens, True, 0)
            b = one("spec", prompt, temp, seed, max_tokens, True, 0)
            row = {"id": p["id"], "seed": seed, "serial_ok": bool(a.get("ok")), "spec_ok": bool(b.get("ok"))}
            if a.get("ok") and b.get("ok"):
                ta, tb = extract_token_sequence(a), extract_token_sequence(b)
                if ta is not None and tb is not None:
                    row["token_ndiff"] = token_ndiff(ta, tb)
                    row["equal"] = row["token_ndiff"] == 0
                    row["source"] = "logprobs_token_ids"
                else:
                    row["equal"] = a["text"] == b["text"]
                    row["source"] = "text_fallback"
            else:
                row["equal"] = False
                row["error"] = a.get("error") or b.get("error")
            seed_rows.append(row)

    # 3) Multi-sample distribution check: top-K logprob KL at identical seeded positions,
    #    plus empirical first-token total variation over distinct seeds.
    kl_rows: List[Dict[str, Any]] = []
    first_a: Dict[str, int] = {}
    first_b: Dict[str, int] = {}
    drafted_total = 0
    accepted_total = 0
    for p in prompts[:max(1, min(2, len(prompts)))]:
        for seed in seeds[:max(2, min(6, len(seeds)))]:
            prompt = _cold_prefix(nonce, f"kl-{p['id']}-{seed}") + p["prompt"]
            a = one("serial", prompt, temp, seed, max_tokens, True, 20)
            b = one("spec", prompt, temp, seed, max_tokens, True, 20)
            if not (a.get("ok") and b.get("ok")):
                kl_rows.append({"id": p["id"], "seed": seed, "error": a.get("error") or b.get("error")})
                continue
            if type(b.get("spec_drafted")) is int and b["spec_drafted"] >= 0:
                drafted_total += b["spec_drafted"]
                if type(b.get("spec_accepted")) is int:
                    accepted_total += b["spec_accepted"]
            ca, cb = a.get("logprobs_content") or [], b.get("logprobs_content") or []
            kls: List[float] = []
            jss: List[float] = []
            max_delta = 0.0
            for pos in range(min(len(ca), len(cb))):
                ja, jb = ca[pos], cb[pos]
                if not isinstance(ja, dict) or not isinstance(jb, dict):
                    continue
                ta = ja.get("top_logprobs") if isinstance(ja.get("top_logprobs"), list) else []
                tb = jb.get("top_logprobs") if isinstance(jb.get("top_logprobs"), list) else []
                kl = topk_kl(ta, tb)
                if kl is not None:
                    kls.append(kl)
                js = js_divergence(ta, tb)
                if js is not None:
                    jss.append(js)
                if isinstance(ja.get("logprob"), (int, float)) and isinstance(jb.get("logprob"), (int, float)):
                    max_delta = max(max_delta, abs(float(ja["logprob"]) - float(jb["logprob"])))
                if pos == 0:
                    tok = ja.get("token")
                    if isinstance(tok, str):
                        first_a[tok] = first_a.get(tok, 0) + 1
                    tokb = jb.get("token")
                    if isinstance(tokb, str):
                        first_b[tokb] = first_b.get(tokb, 0) + 1
            kl_rows.append({
                "id": p["id"], "seed": seed, "positions_compared": len(kls),
                "mean_symmetric_kl": round(statistics.mean(kls), 9) if kls else None,
                "max_symmetric_kl": round(max(kls), 9) if kls else None,
                "mean_js_divergence": round(statistics.mean(jss), 9) if jss else None,
                "max_js_divergence": round(max(jss), 9) if jss else None,
                "max_abs_logprob_delta": round(max_delta, 6),
            })

    tvs = [r["mean_symmetric_kl"] for r in kl_rows if isinstance(r.get("mean_symmetric_kl"), (int, float))]
    jss = [r["mean_js_divergence"] for r in kl_rows if isinstance(r.get("mean_js_divergence"), (int, float))]
    drafted = drafted_total
    accepted = accepted_total
    greedy_pass = sum(1 for r in greedy_rows if r.get("greedy_pass"))
    seed_pass = sum(1 for r in seed_rows if r.get("equal"))
    first_token_tv = total_variation(first_a, first_b)
    mean_kl = statistics.mean(tvs) if tvs else None
    max_kl = max(tvs) if tvs else None
    mean_js = statistics.mean(jss) if jss else None
    max_js = max(jss) if jss else None
    verdict_pass = (
        greedy_rows and greedy_pass == len(greedy_rows)
        and seed_rows and seed_pass == len(seed_rows)
        and mean_kl is not None and mean_kl <= 1e-4
        and mean_js is not None and mean_js <= 1e-4
    )
    return {
        "status": "ok" if (greedy_rows and seed_rows and kl_rows) else "error",
        "verdict_pass": bool(verdict_pass),
        "greedy_parity": {
            "prompts": len(greedy_rows), "passed": greedy_pass,
            "total_token_ndiff": sum(r.get("token_ndiff") or 0 for r in greedy_rows if r.get("token_ndiff") is not None),
            "rows": greedy_rows,
        },
        "seeded_t_gt_0": {
            "prompts": len({r["id"] for r in seed_rows}), "seeds": seeds,
            "comparisons": len(seed_rows), "passed": seed_pass,
            "agreement_pct": round(100.0 * seed_pass / len(seed_rows), 2) if seed_rows else None,
            "rows": seed_rows,
        },
        "distribution_check": {
            "mean_topk_symmetric_kl": round(mean_kl, 9) if mean_kl is not None else None,
            "max_topk_symmetric_kl": round(max_kl, 9) if max_kl is not None else None,
            "mean_topk_js_divergence": round(mean_js, 9) if mean_js is not None else None,
            "max_topk_js_divergence": round(max_js, 9) if max_js is not None else None,
            "first_token_tv_distance": round(first_token_tv, 6) if first_token_tv is not None else None,
            "first_token_counts_serial": first_a,
            "first_token_counts_spec": first_b,
            "rows": kl_rows,
        },
        "spec_acceptance": {
            "drafted": drafted, "accepted": accepted,
            "accept_rate_pct": round(100.0 * accepted / drafted, 2) if drafted > 0 else None,
        },
        "sampling": {"temp": temp, "top_p": top_p, "top_k": top_k, "thinking": thinking,
                     "greedy_max_tokens": max_tokens, "modes": {"T>0": "seeded agreement + top-K KL/JS",
                                                                 "T=0": "parity only"}},
    }


def build_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    meta = report.get("meta", {})
    lines.append("# Matched-Conditions Benchmark Report")
    lines.append("")
    lines.append(f"- Suite version: `{meta.get('suite_version')}`")
    lines.append(f"- Timestamp (UTC): `{meta.get('timestamp_utc')}`")
    lines.append(f"- Endpoint model: `{meta.get('model')}`")
    lines.append(f"- Sampling: `T={meta.get('temp')}`, `top_p={meta.get('top_p')}`, `top_k={meta.get('top_k')}`, "
                 f"`seed_base={meta.get('seed')}`, `repeats={meta.get('repeats')}`, thinking=`{meta.get('thinking')}`")
    lines.append("- Sampling policy: every speed row below uses real model-card sampling (`T > 0`); greedy is never a speed headline.")
    if meta.get("note"):
        lines.append(f"- Note: {meta['note']}")
    lines.append("")

    mixed = report.get("mixed")
    if mixed and isinstance(mixed, dict):
        s = mixed.get("summary", {})
        lines.append("## Headline — 5-Domain Mixed Suite (Math, Code, Tool, Prose, Chat)")
        lines.append("")
        lines.append("Cold prompts, real sampling, copy lookup OFF. This is the only headline table.")
        lines.append("")
        lines.append("| Regime | Decode median (tok/s) | Decode pooled (tok/s) | Prefill median (tok/s) | TTFT median (ms) | Wall pooled (tok/s) | Cache hits max |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        lines.append(f"| Mixed 5-domain (`n={s.get('ok_runs', 0)}` runs) | {s.get('decode_tps_median', 'n/a')} | "
                     f"{s.get('decode_tps_pooled', 'n/a')} | {s.get('prefill_tps_median', 'n/a')} | "
                     f"{s.get('ttft_ms_median', 'n/a')} | {s.get('wall_tps_pooled', 'n/a')} | "
                     f"{s.get('cached_tokens_max', 'n/a')} |")
        lines.append("")
        if mixed.get("by_domain"):
            lines.append("### Per-domain (separate, never averaged unweighted)")
            lines.append("")
            lines.append("| Domain | Decode median (tok/s) | Prefill median (tok/s) | TTFT median (ms) | OK runs |")
            lines.append("|---|---:|---:|---:|---:|")
            for domain, ds in mixed["by_domain"].items():
                lines.append(f"| {domain} | {ds.get('decode_tps_median', 'n/a')} | {ds.get('prefill_tps_median', 'n/a')} | "
                             f"{ds.get('ttft_ms_median', 'n/a')} | {ds.get('ok_runs', 0)}/{ds.get('runs', 0)} |")
            lines.append("")

    gsm = report.get("gsm8k")
    if gsm and isinstance(gsm, dict):
        s = gsm.get("summary", {})
        lines.append("## Separate Suite — GSM8K-Style 20 Held-Out Prompts (not in headline)")
        lines.append("")
        lines.append("Strictly separated regime; do not mix with the 5-domain headline.")
        lines.append("")
        lines.append("| Suite | Decode median (tok/s) | Decode pooled (tok/s) | Prefill median (tok/s) | TTFT median (ms) | OK runs |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        lines.append(f"| GSM8K-style 20 (`{s.get('ok_runs', 0)}/{s.get('runs', 0)}` runs) | {s.get('decode_tps_median', 'n/a')} | "
                     f"{s.get('decode_tps_pooled', 'n/a')} | {s.get('prefill_tps_median', 'n/a')} | "
                     f"{s.get('ttft_ms_median', 'n/a')} | {s.get('ok_runs', 0)} |")
        lines.append("")

    copy = report.get("copy_lookup")
    if copy and isinstance(copy, dict):
        s = copy.get("summary", {})
        lines.append("## Separate Regime — Copy-Lookup Code-Edit Suite (not in headline)")
        lines.append("")
        lines.append(f"Declared server copy-lookup setting: `{copy.get('declared_state', 'unknown')}`. "
                     "Headline runs keep copy lookup OFF; this table is only for paired OFF vs ON comparisons.")
        lines.append("")
        lines.append("| Suite | Decode median (tok/s) | Decode pooled (tok/s) | Prefill median (tok/s) | TTFT median (ms) | OK runs |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        lines.append(f"| Code-edit / quote / refactor (`{s.get('ok_runs', 0)}/{s.get('runs', 0)}` runs) | "
                     f"{s.get('decode_tps_median', 'n/a')} | {s.get('decode_tps_pooled', 'n/a')} | "
                     f"{s.get('prefill_tps_median', 'n/a')} | {s.get('ttft_ms_median', 'n/a')} | {s.get('ok_runs', 0)} |")
        lines.append("")

    ctx = report.get("context")
    if ctx and isinstance(ctx, dict):
        lines.append("## Context Curve — Cold Prefill & Decode (4K to 256K+)")
        lines.append("")
        lines.append("| Target tokens | Prompt tokens | Cached tokens | Prefill (tok/s) | Decode (tok/s) | TTFT (ms) | Status |")
        lines.append("|---:|---:|---:|---:|---:|---:|---|")
        for p in ctx.get("points", []):
            lines.append(f"| {p.get('target_tokens')} | {p.get('prompt_tokens', 'n/a')} | {p.get('cached_tokens', 'n/a')} | "
                         f"{p.get('prefill_tps', 'n/a')} | {p.get('decode_tps', 'n/a')} | {p.get('ttft_ms', 'n/a')} | "
                         f"{p.get('status')} |")
        lines.append("")

    proof = report.get("spec_proof")
    if proof and isinstance(proof, dict):
        g = proof.get("greedy_parity", {})
        sd = proof.get("seeded_t_gt_0", {})
        d = proof.get("distribution_check", {})
        acc = proof.get("spec_acceptance", {})
        lines.append("## Lossless Speculative Decoding Proof (Serial vs Speculative)")
        lines.append("")
        lines.append("| Check | Result | Required | Pass |")
        lines.append("|---|---|---|---|")
        lines.append(f"| Greedy token parity (`T=0`) | `{g.get('passed')}/{g.get('prompts')}` exact, total `ndiff={g.get('total_token_ndiff')}` | all prompts, `ndiff=0` | "
                     f"{'PASS' if g.get('prompts') and g.get('passed') == g.get('prompts') else 'FAIL'} |")
        lines.append(f"| Seeded `T>0` seed-coupled agreement | `{sd.get('passed')}/{sd.get('comparisons')}` ({sd.get('agreement_pct')}%) | 100% | "
                     f"{'PASS' if sd.get('comparisons') and sd.get('passed') == sd.get('comparisons') else 'FAIL'} |")
        lines.append(f"| Top-K symmetric KL (mean / max) | `{d.get('mean_topk_symmetric_kl')}` / `{d.get('max_topk_symmetric_kl')}` | mean `<= 1e-4` | "
                     f"{'PASS' if isinstance(d.get('mean_topk_symmetric_kl'), (int, float)) and d['mean_topk_symmetric_kl'] <= 1e-4 else 'FAIL'} |")
        lines.append(f"| Top-K JS divergence (mean / max) | `{d.get('mean_topk_js_divergence')}` / `{d.get('max_topk_js_divergence')}` | mean `<= 1e-4` | "
                     f"{'PASS' if isinstance(d.get('mean_topk_js_divergence'), (int, float)) and d['mean_topk_js_divergence'] <= 1e-4 else 'FAIL'} |")
        lines.append(f"| First-token TV distance | `{d.get('first_token_tv_distance')}` | reported | info |")
        lines.append(f"| Speculative draft acceptance | `{acc.get('accepted')}/{acc.get('drafted')}` ({acc.get('accept_rate_pct')}%) | reported | info |")
        lines.append(f"| **Overall verdict** | **{'PASS' if proof.get('verdict_pass') else 'FAIL'}** | all required rows PASS | **{'PASS' if proof.get('verdict_pass') else 'FAIL'}** |")
        lines.append("")
        if g.get("rows"):
            lines.append("<details><summary>Per-prompt greedy parity and seeded rows</summary>")
            lines.append("")
            lines.append("| Prompt | Greedy `ndiff` | Source |")
            lines.append("|---|---:|---|")
            for r in g["rows"]:
                lines.append(f"| `{r.get('id')}` | {r.get('token_ndiff', 'n/a')} | {r.get('token_parity_source', 'n/a')} |")
            lines.append("")
            lines.append("| Prompt | Seed | Equal | Source |")
            lines.append("|---|---:|---|---|")
            for r in sd.get("rows", []):
                lines.append(f"| `{r.get('id')}` | {r.get('seed')} | {'yes' if r.get('equal') else 'no'} | {r.get('source', 'n/a')} |")
            lines.append("")
            lines.append("</details>")
            lines.append("")
    checks = report.get("auto_512_checks")
    if checks:
        lines.append("## Auto-512 Flagship Protocol Checks")
        lines.append("")
        lines.append(f"- Verdict: **{'PASS' if checks.get('verdict_pass') else 'FAIL'}**")
        for key, val in checks.items():
            if key != "verdict_pass":
                lines.append(f"- `{key}`: {val}")
        lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def cmd_run(args: argparse.Namespace) -> int:
    base = normalize_base_url(args.url)
    suites = [s.strip() for s in args.suite.split(",") if s.strip()]
    valid = {"mixed", "gsm8k", "copy", "context"}
    if any(s not in valid for s in suites):
        print(f"ERROR: --suite must be a comma list of {sorted(valid)}", file=sys.stderr)
        return 2
    auto512 = bool(getattr(args, "auto_512", False))
    if auto512:
        if args.copy_lookup_state == "on":
            print("ERROR: --auto-512 requires copy lookup OFF (do not pass --copy-lookup-state on)", file=sys.stderr)
            return 2
        if args.temp <= 0:
            print("ERROR: --auto-512 requires real model-card sampling T > 0", file=sys.stderr)
            return 2
        args.temp = 1.0
        args.top_p = 0.95
        args.repeats = 3
        args.max_tokens = 512
        args.gsm8k_tokens = 512
        args.copy_tokens = 512
        args.thinking = "on"
        args.copy_lookup_state = "off"
    if args.repeats < 1:
        print("ERROR: --repeats must be >= 1", file=sys.stderr)
        return 2
    if args.temp <= 0:
        print("ERROR: --temp must be > 0; greedy is only allowed in spec-proof parity checks", file=sys.stderr)
        return 2
    model = resolve_model(base, args.model, args.api_key)
    nonce = args.nonce or datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    report: Dict[str, Any] = {
        "schema": "xe_matched_bench_v1",
        "meta": {
            "suite_version": SUITE_VERSION,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model": model,
            "temp": args.temp,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "seed": args.seed,
            "repeats": args.repeats,
            "thinking": args.thinking,
            "nonce": nonce,
            "note": args.note,
            "auto_512": auto512,
        },
    }
    if auto512:
        report["meta"]["protocol"] = {
            "name": "auto-512-flagship",
            "max_tokens": 512,
            "gsm8k_tokens": 512,
            "copy_tokens": 512,
            "repeats": 3,
            "temp": 1.0,
            "top_p": 0.95,
            "top_k": args.top_k,
            "thinking": "on",
            "copy_lookup": "off",
            "cached_tokens_required": 0,
        }
    if "mixed" in suites:
        print(f"[mixed] 5-domain suite: {len(MIXED_PROMPTS)} prompts x {args.repeats} repeats...", flush=True)
        report["mixed"] = _run_suite(base, model, MIXED_PROMPTS, args.max_tokens, args.temp, args.top_p,
                                     args.top_k, args.seed, args.repeats, args.thinking, args.api_key,
                                     nonce, "mixed", args.timeout)
    if "gsm8k" in suites:
        print(f"[gsm8k] 20 held-out GSM8K-style prompts x {args.repeats} repeats (separate regime)...", flush=True)
        report["gsm8k"] = _run_suite(base, model, GSM8K_PROMPTS, args.gsm8k_tokens, args.temp, args.top_p,
                                     args.top_k, args.seed, args.repeats, args.thinking, args.api_key,
                                     nonce, "gsm8k_style_20", args.timeout)
    if "copy" in suites:
        print(f"[copy] code-edit copy-lookup regime x {args.repeats} repeats (separate regime)...", flush=True)
        copy_res = _run_suite(base, model, COPY_EDIT_PROMPTS, args.copy_tokens, args.temp, args.top_p,
                              args.top_k, args.seed, args.repeats, args.thinking, args.api_key,
                              nonce, "copy_lookup_off_or_declared", args.timeout)
        copy_res["declared_state"] = args.copy_lookup_state
        report["copy_lookup"] = copy_res
    if "context" in suites:
        depths = args.depths
        print(f"[context] cold context curve at depths {depths}...", flush=True)
        report["context"] = run_context_suite(base, model, depths, args.ctx_tokens, args.temp, args.top_p,
                                              args.top_k, args.seed, args.thinking, args.api_key,
                                              nonce, args.timeout)
    rc = 0
    if auto512:
        cached_max = 0
        for sec in ("mixed", "gsm8k", "copy_lookup"):
            if isinstance(report.get(sec), dict):
                cached_max = max(cached_max, int(report[sec].get("summary", {}).get("cached_tokens_max") or 0))
        if isinstance(report.get("context"), dict):
            for p in report["context"].get("points", []):
                if p.get("status") == "ok":
                    cached_max = max(cached_max, int(p.get("cached_tokens") or 0))
        checks = {
            "temp_gt_0": args.temp > 0,
            "top_p_in_range": 0 < args.top_p <= 1,
            "max_tokens_512": args.max_tokens == 512 and args.gsm8k_tokens == 512 and args.copy_tokens == 512,
            "repeats_3": args.repeats == 3,
            "thinking_on": args.thinking == "on",
            "copy_lookup_off": args.copy_lookup_state == "off",
            "cached_tokens_zero": cached_max == 0,
            "cached_tokens_max_seen": cached_max,
        }
        checks["verdict_pass"] = all(v for k, v in checks.items() if k != "cached_tokens_max_seen")
        report["auto_512_checks"] = checks
        if not checks["verdict_pass"]:
            print(f"ERROR: --auto-512 protocol check failed: {checks}", file=sys.stderr)
            rc = 1
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Wrote receipt -> {out}")
    if args.md:
        md = Path(args.md)
        md.parent.mkdir(parents=True, exist_ok=True)
        md.write_text(build_markdown(report))
        print(f"Wrote Markdown -> {md}")
    return rc


def cmd_spec_proof(args: argparse.Namespace) -> int:
    serial_base = normalize_base_url(args.serial_url)
    spec_base = normalize_base_url(args.spec_url or args.serial_url)
    serial_model = resolve_model(serial_base, args.serial_model, args.api_key)
    spec_model = resolve_model(spec_base, args.spec_model or args.serial_model, args.api_key)
    if args.temp <= 0:
        print("ERROR: --temp must be > 0 for the T>0 distribution proof", file=sys.stderr)
        return 2
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    if len(seeds) < 1:
        print("ERROR: --seeds must list at least one integer seed", file=sys.stderr)
        return 2
    prompt_ids = set(x.strip() for x in args.prompts.split(",") if x.strip())
    prompts = [p for p in MIXED_PROMPTS if p["id"] in prompt_ids] if prompt_ids else [
        MIXED_PROMPTS[0], MIXED_PROMPTS[2], MIXED_PROMPTS[4], MIXED_PROMPTS[6], MIXED_PROMPTS[8]]
    if not prompts:
        print("ERROR: --prompts matched no mixed prompt id", file=sys.stderr)
        return 2
    nonce = args.nonce or datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    print(f"[spec-proof] serial={serial_model} spec={spec_model} prompts={[p['id'] for p in prompts]} seeds={seeds}", flush=True)
    result = run_spec_proof(serial_base, spec_base, serial_model, spec_model, args.api_key,
                            args.temp, args.top_p, args.top_k, args.thinking, prompts,
                            args.max_tokens, seeds, nonce, args.timeout)
    report = {
        "schema": "xe_spec_proof_v1",
        "meta": {
            "suite_version": SUITE_VERSION,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "serial_model": serial_model,
            "spec_model": spec_model,
            "prompts": [p["id"] for p in prompts],
            "seeds": seeds,
            "nonce": nonce,
        },
        "spec_proof": result,
    }
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Wrote receipt -> {out}")
    if args.md:
        md = Path(args.md)
        md.parent.mkdir(parents=True, exist_ok=True)
        md.write_text(build_markdown(report))
        print(f"Wrote Markdown -> {md}")
    print(f"verdict: {'PASS' if result.get('verdict_pass') else 'FAIL'} | "
          f"greedy={result['greedy_parity']['passed']}/{result['greedy_parity']['prompts']} | "
          f"seeded={result['seeded_t_gt_0']['passed']}/{result['seeded_t_gt_0']['comparisons']} | "
          f"mean_kl={result['distribution_check']['mean_topk_symmetric_kl']}")
    return 0 if result.get("verdict_pass") else 1


def parse_depths(spec: str) -> List[int]:
    out: List[int] = []
    for tok in spec.split(","):
        t = tok.strip().lower()
        if not t:
            continue
        mult = 1
        if t.endswith("k"):
            mult, t = 1000, t[:-1]
        elif t.endswith("m"):
            mult, t = 1000000, t[:-1]
        if not t.isdigit() or int(t) <= 0:
            raise ValueError(f"invalid depth {tok!r}")
        val = int(t) * mult
        if val not in out:
            out.append(val)
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Matched-conditions real-sampling benchmark and speculative parity proof")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible base URL")
        p.add_argument("--model", default="", help="Model id (default: first /v1/models entry)")
        p.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""), help="Bearer token (prefer env)")
        p.add_argument("--timeout", type=float, default=900.0, help="Per-request timeout in seconds")
        p.add_argument("--out", default="", help="JSON receipt path")
        p.add_argument("--md", default="", help="Markdown report path")

    p_run = sub.add_parser("run", help="Run the matched suites against one endpoint")
    common(p_run)
    p_run.add_argument("--suite", default="mixed,gsm8k,copy,context",
                       help="Comma list of: mixed,gsm8k,copy,context")
    p_run.add_argument("--temp", type=float, default=DEFAULT_TEMP)
    p_run.add_argument("--top-p", type=float, default=DEFAULT_TOP_P)
    p_run.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    p_run.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_run.add_argument("--repeats", type=int, default=1, help="Seeds per prompt (seed_base + repeat)")
    p_run.add_argument("--thinking", choices=["default", "on", "off"], default="default")
    p_run.add_argument("--max-tokens", type=int, default=DEFAULT_MIXED_TOKENS)
    p_run.add_argument("--gsm8k-tokens", type=int, default=DEFAULT_GSM8K_TOKENS)
    p_run.add_argument("--copy-tokens", type=int, default=DEFAULT_COPY_TOKENS)
    p_run.add_argument("--ctx-tokens", type=int, default=DEFAULT_CTX_TOKENS)
    p_run.add_argument("--depths", type=parse_depths, default=DEFAULT_DEPTHS, help="Comma list e.g. 4K,16K,32K,64K,128K,256K")
    p_run.add_argument("--copy-lookup-state", choices=["off", "on", "unknown"], default="unknown",
                       help="Declared copy-lookup setting of the server under test (headline is always OFF)")
    p_run.add_argument("--auto-512", action="store_true",
                       help="Flagship protocol: T=1.0, top_p=0.95, max_tokens=512 (mixed/gsm8k/copy), "
                            "repeats=3, thinking on, copy_lookup off, cached_tokens==0 assertion")
    p_run.add_argument("--nonce", default="", help="Deterministic cold-session nonce")
    p_run.add_argument("--note", default="", help="Free-form provenance note (hardware/power cap/build)")
    p_run.set_defaults(func=cmd_run)

    p_proof = sub.add_parser("spec-proof", help="Compare serial vs speculative endpoint distribution parity")
    p_proof.add_argument("--serial-url", default="http://127.0.0.1:8000/v1")
    p_proof.add_argument("--spec-url", default="", help="Speculative endpoint base URL (defaults to --serial-url)")
    p_proof.add_argument("--serial-model", default="")
    p_proof.add_argument("--spec-model", default="")
    p_proof.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    p_proof.add_argument("--temp", type=float, default=DEFAULT_TEMP)
    p_proof.add_argument("--top-p", type=float, default=DEFAULT_TOP_P)
    p_proof.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    p_proof.add_argument("--thinking", choices=["default", "on", "off"], default="default")
    p_proof.add_argument("--seeds", default="1,2,3,4,5,6")
    p_proof.add_argument("--prompts", default="", help="Comma list of mixed prompt ids (default: one per domain)")
    p_proof.add_argument("--max-tokens", type=int, default=96)
    p_proof.add_argument("--nonce", default="")
    p_proof.add_argument("--timeout", type=float, default=600.0)
    p_proof.add_argument("--out", default="")
    p_proof.add_argument("--md", default="")
    p_proof.set_defaults(func=cmd_spec_proof)
    return ap


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
