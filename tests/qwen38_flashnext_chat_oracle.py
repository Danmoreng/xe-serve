#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Writes the prompts that the Qwen3.8-Flash-Next checkpoint's own chat template renders for the
requests tests/test_qwen3_i8_and_o11y_cpu.cpp sends through the server's request path.

    python3 tests/qwen38_flashnext_chat_oracle.py tests/fixtures/qwen38_flash_chat > tests/fixtures/qwen38_flash_chat/oracle.json

Uses Jinja2 directly so the oracle needs no transformers install. The template's SHA-256 must be the one
src/tokenizer.hpp accepts (kQwen38FlashNextChatTemplateSha256). The prompts are plain ASCII, so the CPU test
compares them as text; token ids need the checkpoint's tokenizer.json and are compared by the same requests
outside CI. Requests are stored as JSON text so the order of tool-call argument keys survives the round trip.
API effort aliases map to the template's three tiers: minimal -> low, high -> xhigh, max -> xhigh.
"""
import hashlib
import json
import sys
from pathlib import Path

import jinja2

SUPPORTED_SHA256 = "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"

PROM = {"type": "function", "function": {"name": "query_prometheus", "description": "Run a PromQL query.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "step": {"type": "number"}},
                       "required": ["query"]}}}
LOKI = {"type": "function", "function": {"name": "query_loki", "description": "Run a LogQL query.",
        "parameters": {"type": "object", "properties": {"limit": {"type": "integer"}, "query": {"type": "string"}},
                       "required": ["query"]}}}


def call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}


ASK = {"role": "user", "content": "Is checkout-api healthy?"}
STR_ARGS = '{"query": "sum(rate(http_requests_total{code=~\\"5..\\"}[5m]))", "step": 1.0, "note": "a\\nb\\tc"}'

CASES = [
    ("user_default", {"messages": [{"role": "user", "content": "Hello"}]}),
    ("system_user", {"messages": [{"role": "system", "content": "You are an SRE assistant."},
                                  {"role": "user", "content": "Hello"}]}),
    ("thinking_off", {"messages": [{"role": "user", "content": "Hello"}],
                      "chat_template_kwargs": {"enable_thinking": False}}),
    *[(f"effort_{e}", {"messages": [{"role": "user", "content": "Hello"}],
                       "chat_template_kwargs": {"reasoning_effort": e}})
      for e in ("low", "minimal", "medium", "high", "max", "xhigh")],
    ("history_reasoning", {"messages": [
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "4", "reasoning_content": "add them"},
        {"role": "user", "content": "And 3+3?"}]}),
    ("history_reasoning_off", {"messages": [
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "4", "reasoning_content": "add them"},
        {"role": "user", "content": "And 3+3?"}], "chat_template_kwargs": {"enable_thinking": False}}),
    ("tools_string_args", {"tools": [PROM], "messages": [
        ASK, {"role": "assistant", "content": "", "tool_calls": [call("c1", "query_prometheus", STR_ARGS)]},
        {"role": "tool", "tool_call_id": "c1", "content": "0.012"}]}),
    ("tools_object_args", {"tools": [PROM], "messages": [
        ASK, {"role": "assistant", "content": "",
              "tool_calls": [call("c1", "query_prometheus", {"query": "up", "labels": {"job": "api"}, "n": 3})]},
        {"role": "tool", "tool_call_id": "c1", "content": "1"}]}),
    ("tools_two_calls_reasoning", {"tools": [PROM, LOKI], "messages": [
        ASK, {"role": "assistant", "content": "Checking both.", "reasoning_content": "metrics and logs",
              "tool_calls": [call("c1", "query_prometheus", '{"query": "up"}'),
                             call("c2", "query_loki", '{"query": "{app=\\"checkout\\"}", "limit": 5}')]},
        {"role": "tool", "tool_call_id": "c1", "content": "1"},
        {"role": "tool", "tool_call_id": "c2", "content": "no errors"}]}),
    ("tools_empty_response", {"tools": [PROM], "messages": [
        ASK, {"role": "assistant", "content": "", "tool_calls": [call("c1", "query_prometheus", '{"query": "up"}')]},
        {"role": "tool", "tool_call_id": "c1", "content": ""}]}),
    ("tools_thinking_off", {"tools": [PROM], "messages": [ASK],
                            "chat_template_kwargs": {"enable_thinking": False}}),
    ("tools_preserve_off", {"tools": [PROM], "messages": [
        ASK, {"role": "assistant", "content": "", "reasoning_content": "check up",
              "tool_calls": [call("c1", "query_prometheus", '{"query": "up"}')]},
        {"role": "tool", "tool_call_id": "c1", "content": "1"},
        {"role": "assistant", "content": "Healthy.", "reasoning_content": "all up"},
        {"role": "user", "content": "Thanks"}], "chat_template_kwargs": {"preserve_thinking": False}}),
    ("tool_first", {"messages": [{"role": "tool", "tool_call_id": "c0", "content": "R1"},
                                 {"role": "user", "content": "go"}]}),
    ("system_tool_first", {"messages": [{"role": "system", "content": "S"},
                                        {"role": "tool", "tool_call_id": "c0", "content": "R1"},
                                        {"role": "user", "content": "go"}]}),
    ("tool_response_like_user", {"messages": [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
        {"role": "user", "content": "<tool_response></tool_response>"},
        {"role": "assistant", "content": "a2", "reasoning_content": "r2"}],
        "chat_template_kwargs": {"preserve_thinking": False}}),
]

EFFORT_MAP = {"minimal": "low", "high": "xhigh", "max": "xhigh"}


def render(tok, messages, tools=None, **kw):
    messages = json.loads(json.dumps(messages))
    kwargs = json.loads(json.dumps(kw))
    if "reasoning_effort" in kwargs:
        kwargs["reasoning_effort"] = EFFORT_MAP.get(kwargs["reasoning_effort"], kwargs["reasoning_effort"])
    if tools is not None:
        return tok.render(messages=messages, tools=json.loads(json.dumps(tools)), add_generation_prompt=True, **kwargs)
    return tok.render(messages=messages, add_generation_prompt=True, **kwargs)


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    model_dir = Path(sys.argv[1])
    template_path = model_dir / "chat_template.jinja"
    sha = hashlib.sha256(template_path.read_bytes()).hexdigest()
    if sha != SUPPORTED_SHA256:
        print(f"chat_template.jinja SHA-256 {sha} is not the supported revision", file=sys.stderr)
        return 1

    env = jinja2.Environment()
    env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
    env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False)
    env.filters["items"] = lambda x: (json.loads(x) if isinstance(x, str) else x).items()
    tok = env.from_string(template_path.read_text())

    out = {"template_sha256": sha, "cases": []}
    for name, body in CASES:
        kw = dict(body.get("chat_template_kwargs") or {})
        text = render(tok, body["messages"], body.get("tools"), **kw)
        if not text.isascii():
            print(f"{name}: prompt is not ASCII; the CPU test compares ASCII text only", file=sys.stderr)
            return 1
        out["cases"].append({"name": name, "request": json.dumps(body), "text": text})
    json.dump(out, sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
