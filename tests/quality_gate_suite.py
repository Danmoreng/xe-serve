#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Unified quality gates for xe-serve.

Modes:
  --cpu-selftest                  offline grader/numerics self-tests (no GPU, no server)
  --kl-compare ref.bin cand.bin   compare [S,L,V] FP16/FP32 row-logit binaries
  --serve-url URL                 live OpenAI-compatible HTTP quality battery

The KL binary format is the one written by xe-serve --eval-seq-logits: three little-endian
int32 values S,L,V followed by S*L*V logits. FP16 and FP32 payloads are both accepted and are
upcast once to float32 before the stable full-vocabulary softmax.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Logit comparison
# ---------------------------------------------------------------------------

@dataclass
class LogitTensor:
    shape: tuple[int, int, int]
    dtype: str
    logits: np.ndarray  # [S,L,V], float32


def read_logits_bin(path: str | Path) -> LogitTensor:
    data = Path(path).read_bytes()
    if len(data) < 12:
        raise ValueError(f"{path}: truncated header")
    s, l, v = struct.unpack_from("<iii", data, 0)
    if s <= 0 or l <= 0 or v <= 0:
        raise ValueError(f"{path}: invalid shape ({s},{l},{v})")
    n = s * l * v
    payload = memoryview(data)[12:]
    if len(payload) == n * 2:
        arr = np.frombuffer(payload, dtype="<u2", count=n).view(np.float16).astype(np.float32)
        dtype = "fp16"
    elif len(payload) == n * 4:
        arr = np.frombuffer(payload, dtype="<f4", count=n).astype(np.float32, copy=False)
        dtype = "fp32"
    else:
        raise ValueError(
            f"{path}: payload is {len(payload)} bytes, expected {n * 2} (fp16) or {n * 4} (fp32) for S={s} L={l} V={v}"
        )
    return LogitTensor((s, l, v), dtype, arr.reshape(s, l, v))


def softmax_stats_fp32(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (probabilities, log-probabilities) using a stable float32 full-vocab softmax."""
    z = np.asarray(z, dtype=np.float32)
    m = np.max(z, axis=-1, keepdims=True)
    ez = np.exp(z - m).astype(np.float32, copy=False)
    denom = np.sum(ez, axis=-1, keepdims=True, dtype=np.float32)
    p = ez / denom
    logp = (z - m) - np.log(denom)
    return p.astype(np.float32, copy=False), logp.astype(np.float32, copy=False)


def compare_logits(ref: LogitTensor, cand: LogitTensor) -> dict[str, float | int | str]:
    if ref.shape != cand.shape:
        raise ValueError(f"shape mismatch: ref {ref.shape}, candidate {cand.shape}")
    # NaN compares false against every threshold, so corrupt logits would pass the gate.
    for name, tensor in (("ref", ref), ("candidate", cand)):
        if not np.isfinite(tensor.logits).all():
            raise ValueError(f"{name} logits contain NaN or Inf")
    rp, rlogp = softmax_stats_fp32(ref.logits)
    cp, clogp = softmax_stats_fp32(cand.logits)

    # Full-vocabulary forward KL D_KL(ref || candidate), summed over every vocabulary item.
    kl_rows = np.sum(rp * (rlogp - clogp), axis=-1, dtype=np.float32)
    kl_rows = np.maximum(kl_rows, np.float32(0.0))

    # The binary format carries no target token ids. Use the reference greedy token at each row as
    # the teacher-forced target; this is the reproducible perplexity proxy used across engine/quant pairs.
    target = np.argmax(ref.logits, axis=-1)
    rows = target.shape[0] * target.shape[1]
    flat_target = target.reshape(-1)
    r_nll = -rlogp.reshape(-1, rlogp.shape[-1])[np.arange(rows), flat_target]
    c_nll = -clogp.reshape(-1, clogp.shape[-1])[np.arange(rows), flat_target]
    ref_ppl = float(np.exp(np.mean(r_nll, dtype=np.float32)))
    cand_ppl = float(np.exp(np.mean(c_nll, dtype=np.float32)))

    topk = min(5, ref.logits.shape[-1])
    rtop = np.argpartition(-ref.logits, topk - 1, axis=-1)[..., :topk]
    ctop1 = np.argmax(cand.logits, axis=-1)
    ctop5 = np.argpartition(-cand.logits, topk - 1, axis=-1)[..., :topk]
    top1 = (flat_target == ctop1.reshape(-1)).astype(np.float32)
    ref_in_cand5 = np.any(ctop5.reshape(-1, topk) == flat_target[:, None], axis=1).astype(np.float32)
    overlap = []
    rr = rtop.reshape(-1, topk)
    cc = ctop5.reshape(-1, topk)
    for a, b in zip(rr, cc):
        overlap.append(len(set(int(x) for x in a) & set(int(x) for x in b)) / float(topk))

    return {
        "rows": int(rows),
        "shape": "x".join(str(x) for x in ref.shape),
        "ref_dtype": ref.dtype,
        "cand_dtype": cand.dtype,
        "kl_mean": float(np.mean(kl_rows, dtype=np.float32)),
        "kl_max": float(np.max(kl_rows)),
        "kl_p99": float(np.quantile(kl_rows.astype(np.float32), 0.99)),
        "ref_ppl": ref_ppl,
        "cand_ppl": cand_ppl,
        "dppl": cand_ppl - ref_ppl,
        "top1_match": float(np.mean(top1, dtype=np.float32)),
        "top5_ref_argmax_in_cand": float(np.mean(ref_in_cand5, dtype=np.float32)),
        "top5_overlap": float(np.mean(np.asarray(overlap, dtype=np.float32), dtype=np.float32)),
    }


# ---------------------------------------------------------------------------
# Response graders shared by the self-test and live battery
# ---------------------------------------------------------------------------

def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the first balanced JSON object, accepting markdown fences around it."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object found")
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : i + 1])
    raise ValueError("unterminated JSON object")


def grade_classification_json(text: str) -> tuple[bool, str]:
    try:
        obj = extract_json_object(text)
    except Exception as exc:
        return False, f"json extraction failed: {exc}"
    label = obj.get("label")
    confidence = obj.get("confidence")
    reason = obj.get("reason")
    if label not in {"billing", "technical", "sales", "other"}:
        return False, f"invalid label {label!r}"
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not (0.0 <= confidence <= 1.0):
        return False, f"invalid confidence {confidence!r}"
    if not isinstance(reason, str) or not reason.strip():
        return False, "missing non-empty reason"
    return True, f"label={label} confidence={confidence:.3f}"


def make_niah_context(depth: float, needle: str, filler_units: int = 420) -> tuple[str, int]:
    unit = "The archive records ordinary operational details, careful measurements, and routine maintenance notes. "
    pos = max(0, min(filler_units - 1, int(round(depth * filler_units))))
    parts = [unit for _ in range(filler_units)]
    parts.insert(pos, f"Critical retrieval fact: the brass compass code is {needle}. ")
    return "".join(parts), pos


def grade_niah_response(text: str, needle: str) -> tuple[bool, str]:
    compact = re.sub(r"\s+", " ", text.strip())
    if needle in compact:
        return True, "needle recovered exactly"
    return False, f"needle {needle!r} absent"


def parse_tool_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        return json.loads(raw)
    raise ValueError(f"tool arguments have unexpected type {type(raw).__name__}")


def grade_tool_call(message: dict[str, Any], city: str = "Madrid") -> tuple[bool, str]:
    calls = message.get("tool_calls") or []
    if not calls:
        return False, "no tool_calls in assistant message"
    first = calls[0]
    fn = first.get("function") or {}
    if fn.get("name") != "get_weather":
        return False, f"unexpected tool name {fn.get('name')!r}"
    try:
        args = parse_tool_arguments(fn.get("arguments"))
    except Exception as exc:
        return False, f"tool arguments are not valid JSON: {exc}"
    if args.get("city") != city:
        return False, f"city is {args.get('city')!r}, expected {city!r}"
    return True, "get_weather tool call has valid JSON arguments"


def reasoning_tag_leaks(content: str, family_hint: str = "") -> list[str]:
    """Structural reasoning/control tags that must never appear in visible content.

    Gemma channel tags are always structural. For Qwen-style families a raw think tag in generated
    content is also a splitter leak in the scenarios used here (the battery does not intentionally
    exercise the legacy literal-text-after-tool-call exception).
    """
    hits: list[str] = []
    for tag in ("<|channel>thought", "<channel|>"):
        if tag in content:
            hits.append(tag)
    qwen_like = not family_hint or any(x in family_hint.lower() for x in ("qwen", "deepseek", "gemma", "xe"))
    if qwen_like:
        for tag in ("<think>", "</think>"):
            if tag in content:
                hits.append(tag)
    return hits


def grade_no_reasoning_tag_leak(message: dict[str, Any], family_hint: str = "") -> tuple[bool, str]:
    content = message.get("content") or ""
    if isinstance(content, list):
        content = "".join(str(part.get("text", "")) if isinstance(part, dict) else str(part) for part in content)
    leaks = reasoning_tag_leaks(str(content), family_hint)
    if leaks:
        return False, "leaked tags: " + ", ".join(sorted(set(leaks)))
    return True, "no reasoning/control tags in content"


# ---------------------------------------------------------------------------
# CPU self-test
# ---------------------------------------------------------------------------

class SelfTest:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        if ok:
            self.passed += 1
            print(f"PASS {name}" + (f" — {detail}" if detail else ""))
        else:
            self.failed += 1
            print(f"FAIL {name}" + (f" — {detail}" if detail else ""))


def cpu_selftest() -> int:
    t = SelfTest()

    # KL/Top-k numerics: identical rows are exactly zero KL/dPPL and perfect agreement.
    rng = np.random.default_rng(1234)
    z = rng.normal(size=(2, 5, 137)).astype(np.float32)
    ref = LogitTensor((2, 5, 137), "fp32", z)
    same = compare_logits(ref, LogitTensor((2, 5, 137), "fp32", z.copy()))
    t.check("kl identical distributions", abs(same["kl_mean"]) < 1e-7 and abs(same["kl_max"]) < 1e-7,
            f"mean={same['kl_mean']:.3g} max={same['kl_max']:.3g}")
    t.check("top-k identical distributions", same["top1_match"] == 1.0 and same["top5_overlap"] == 1.0)
    t.check("dppl identical distributions", abs(float(same["dppl"])) < 1e-5, f"dppl={same['dppl']:.6g}")

    # A two-token hand calculation with a shifted candidate distribution.
    ref1 = np.asarray([math.log(0.8), math.log(0.2)], dtype=np.float32)
    cand1 = np.asarray([math.log(0.5), math.log(0.5)], dtype=np.float32)
    one = LogitTensor((1, 1, 2), "fp32", ref1.reshape(1, 1, 2))
    two = LogitTensor((1, 1, 2), "fp32", cand1.reshape(1, 1, 2))
    cmp12 = compare_logits(one, two)
    expected_kl = 0.8 * math.log(0.8 / 0.5) + 0.2 * math.log(0.2 / 0.5)
    t.check("kl hand-computed full-vocab value", abs(float(cmp12["kl_mean"]) - expected_kl) < 2e-6,
            f"got={cmp12['kl_mean']:.8f} want={expected_kl:.8f}")
    expected_dppl = math.exp(-math.log(0.5)) - math.exp(-math.log(0.8))
    t.check("dppl hand-computed teacher token", abs(float(cmp12["dppl"]) - expected_dppl) < 2e-5,
            f"got={cmp12['dppl']:.8f} want={expected_dppl:.8f}")

    bad = LogitTensor((1, 1, 2), "fp32", np.asarray([0.0, math.nan], dtype=np.float32).reshape(1, 1, 2))
    try:
        compare_logits(one, bad)
        t.check("non-finite logits are rejected", False, "NaN candidate was accepted")
    except ValueError:
        t.check("non-finite logits are rejected", True)

    # Binary reader accepts both FP16 and FP32 payload sizes.
    tmp = Path("/tmp/quality_gate_selftest_logits.bin")
    arr = rng.normal(size=(1, 2, 17)).astype(np.float32)
    with tmp.open("wb") as f:
        f.write(struct.pack("<iii", 1, 2, 17))
        f.write(arr.astype(np.float16).tobytes())
    got = read_logits_bin(tmp)
    t.check("fp16 logits binary reader", got.dtype == "fp16" and got.shape == (1, 2, 17) and
            np.allclose(got.logits, arr, atol=2e-3))
    tmp.unlink(missing_ok=True)

    good_json = 'Here is the result:\n```json\n{"label":"billing","confidence":0.91,"reason":"invoice charge"}\n```'
    ok, detail = grade_classification_json(good_json)
    t.check("structured JSON extraction accepts fenced object", ok, detail)
    bad_json = '{"label":"technical","confidence":1.7,"reason":"bad range"}'
    ok, detail = grade_classification_json(bad_json)
    t.check("structured JSON extraction rejects invalid confidence", not ok, detail)

    needle = "NIAH-7421-ZQ"
    context, pos = make_niah_context(0.5, needle, filler_units=80)
    ok, detail = grade_niah_response(f"The code is {needle}.", needle)
    t.check("NIAH grader accepts exact needle", ok and needle in context and pos > 0, detail)
    ok, detail = grade_niah_response("The code is NIAH-7421-ZP.", needle)
    t.check("NIAH grader rejects near miss", not ok, detail)

    msg = {"tool_calls": [{"function": {"name": "get_weather", "arguments": '{"city":"Madrid"}'}}]}
    ok, detail = grade_tool_call(msg)
    t.check("tool-call grader accepts valid JSON arguments", ok, detail)
    ok, detail = grade_tool_call({"tool_calls": [{"function": {"name": "get_weather", "arguments": '{"city":'}}]})
    t.check("tool-call grader rejects malformed JSON arguments", not ok, detail)

    leak_msg = {"content": "answer <|channel>thought\nhidden<channel|>"}
    ok, detail = grade_no_reasoning_tag_leak(leak_msg, "gemma4")
    t.check("tag-leak grader catches Gemma channel tags", not ok, detail)
    clean_msg = {"content": "The answer is ready."}
    ok, detail = grade_no_reasoning_tag_leak(clean_msg, "gemma4")
    t.check("tag-leak grader accepts clean content", ok, detail)
    think_msg = {"content": "answer </think>"}
    ok, detail = grade_no_reasoning_tag_leak(think_msg, "qwen4")
    t.check("tag-leak grader catches Qwen think tags", not ok, detail)

    print(f"CPU selftest: {t.passed} passed, {t.failed} failed")
    return 1 if t.failed else 0


# ---------------------------------------------------------------------------
# Live HTTP battery
# ---------------------------------------------------------------------------

class LiveClient:
    def __init__(self, base_url: str, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + path,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:1000]
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc

    def get_json(self, path: str) -> dict[str, Any]:
        with urllib.request.urlopen(self.base_url + path, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def chat(self, messages: list[dict[str, Any]], *, model: str, max_tokens: int,
             temperature: float = 0.0, **extra: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        payload.update(extra)
        out = self.post_json("/v1/chat/completions", payload)
        choices = out.get("choices") or []
        if not choices:
            raise RuntimeError("response has no choices")
        return choices[0].get("message") or {}


# Answer-graded cases use short budgets, which a reasoning model spends before the answer starts.
NO_THINKING = {"enable_thinking": False}


def live_battery(args: argparse.Namespace) -> int:
    client = LiveClient(args.serve_url, timeout=args.timeout)
    model = args.serve_model
    family_hint = ""
    try:
        models = client.get_json("/v1/models")
        data = models.get("data") or []
        if data and not model:
            model = data[0].get("id") or data[0].get("model") or "xe-serve"
        family_hint = json.dumps(data[:1]).lower() if data else ""
    except Exception:
        if not model:
            model = "xe-serve"
    if not model:
        model = "xe-serve"

    t = SelfTest()
    print(f"Live battery against {args.serve_url} model={model}")

    # Issue #74 style structured extraction: this is sensitive to KV-quant numerical corruption because
    # malformed JSON usually appears before semantic label errors. The server-side schema path is used when
    # available; the grader remains strict even if the implementation only honors it best-effort.
    schema = {
        "type": "object",
        "properties": {
            "label": {"type": "string", "enum": ["billing", "technical", "sales", "other"]},
            "confidence": {"type": "number"},
            "reason": {"type": "string"},
        },
        "required": ["label", "confidence", "reason"],
        "additionalProperties": False,
    }
    try:
        msg = client.chat(
            [{"role": "user", "content": "Classify this support message as strict JSON only: 'I was charged twice for my April invoice and need a refund.'"}],
            model=model,
            max_tokens=160,
            chat_template_kwargs=NO_THINKING,
            response_format={"type": "json_schema", "json_schema": {"name": "support_classification", "schema": schema, "strict": True}},
        )
        ok, detail = grade_classification_json(str(msg.get("content") or ""))
        t.check("live structured JSON classification (Issue #74)", ok, detail)
    except Exception as exc:
        t.check("live structured JSON classification (Issue #74)", False, str(exc))

    # Multi-depth needle-in-a-haystack retrieval. Depths are separate requests so one truncation or
    # positional failure does not hide another.
    for depth in (0.1, 0.5, 0.9):
        needle = f"NIAH-{int(depth * 100):02d}-7QZ42"
        context, _ = make_niah_context(depth, needle, filler_units=args.niah_units)
        prompt = (
            "Read the archive and answer with only the brass compass code.\n\n"
            + context
            + "\nQuestion: what is the brass compass code?"
        )
        try:
            msg = client.chat([{"role": "user", "content": prompt}], model=model, max_tokens=32,
                              chat_template_kwargs=NO_THINKING)
            ok, detail = grade_niah_response(str(msg.get("content") or ""), needle)
            t.check(f"live NIAH depth {depth:.0%}", ok, detail)
        except Exception as exc:
            t.check(f"live NIAH depth {depth:.0%}", False, str(exc))

    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City name"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    }]
    try:
        msg = client.chat(
            [{"role": "user", "content": "Use the weather tool to check Madrid."}],
            model=model,
            max_tokens=256,
            tools=tools,
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
        )
        ok, detail = grade_tool_call(msg)
        t.check("live tool calling", ok, detail)
    except Exception as exc:
        t.check("live tool calling", False, str(exc))

    # Multi-turn reasoning-tag leak check. The first turn encourages a reasoning model to use its private
    # reasoning channel; the second checks that repeated channel markers do not become visible text.
    try:
        first_messages = [{"role": "user", "content": "Solve 17*23. Think privately, then give only the result."}]
        first = client.chat(first_messages, model=model, max_tokens=256)
        ok1, detail1 = grade_no_reasoning_tag_leak(first, family_hint)
        messages = first_messages + [first, {"role": "user", "content": "Now explain in one concise sentence why that result is correct."}]
        second = client.chat(messages, model=model, max_tokens=256)
        ok2, detail2 = grade_no_reasoning_tag_leak(second, family_hint)
        t.check("live multi-turn reasoning-tag leak check", ok1 and ok2, f"turn1: {detail1}; turn2: {detail2}")
    except Exception as exc:
        t.check("live multi-turn reasoning-tag leak check", False, str(exc))

    print(f"Live battery: {t.passed} passed, {t.failed} failed")
    return 1 if t.failed else 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cpu-selftest", action="store_true", help="run offline synthetic grader/numerics self-tests")
    ap.add_argument("--kl-compare", nargs=2, metavar=("REF_BIN", "CAND_BIN"), help="compare two eval-seq-logits binaries")
    ap.add_argument("--max-kl", type=float, default=None, help="maximum allowed mean full-vocab KL")
    ap.add_argument("--max-dppl", type=float, default=None, help="maximum allowed absolute delta perplexity")
    ap.add_argument("--serve-url", default=None, help="base URL of a live OpenAI-compatible xe-serve server")
    ap.add_argument("--serve-model", default=None, help="model id for live requests (default: first /v1/models entry)")
    ap.add_argument("--timeout", type=float, default=120.0, help="live HTTP timeout in seconds")
    ap.add_argument("--niah-units", type=int, default=420, help="filler units per live NIAH probe")
    args = ap.parse_args(argv)

    modes = int(args.cpu_selftest) + int(args.kl_compare is not None) + int(args.serve_url is not None)
    if modes != 1:
        ap.error("choose exactly one mode: --cpu-selftest, --kl-compare, or --serve-url")

    if args.cpu_selftest:
        return cpu_selftest()

    if args.kl_compare:
        try:
            ref = read_logits_bin(args.kl_compare[0])
            cand = read_logits_bin(args.kl_compare[1])
            metrics = compare_logits(ref, cand)
        except Exception as exc:
            print(f"FAIL kl-compare input: {exc}")
            return 1
        for key in ("shape", "rows", "ref_dtype", "cand_dtype", "kl_mean", "kl_max", "kl_p99",
                    "ref_ppl", "cand_ppl", "dppl", "top1_match", "top5_ref_argmax_in_cand", "top5_overlap"):
            val = metrics[key]
            if isinstance(val, float):
                print(f"{key}: {val:.9g}")
            else:
                print(f"{key}: {val}")
        failed = []
        if args.max_kl is not None and float(metrics["kl_mean"]) > args.max_kl:
            failed.append(f"kl_mean {metrics['kl_mean']:.9g} > {args.max_kl:.9g}")
        if args.max_dppl is not None and abs(float(metrics["dppl"])) > args.max_dppl:
            failed.append(f"abs(dppl) {abs(float(metrics['dppl'])):.9g} > {args.max_dppl:.9g}")
        if failed:
            print("FAIL thresholds: " + "; ".join(failed))
            return 1
        print("PASS thresholds")
        return 0

    return live_battery(args)


if __name__ == "__main__":
    raise SystemExit(main())
