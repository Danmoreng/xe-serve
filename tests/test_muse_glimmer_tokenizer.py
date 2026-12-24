#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Verify native C++ muse_glimmer chat/tool template against muse_chat_template.jinja.

CPU-only mode (default in CI, stdlib only): compiles tests/test_muse_glimmer_cpu.cpp with src/tokenizer.cpp
and compares every rendered prompt and token-id sequence against an independent Python oracle of the
official muse_chat_template.jinja. When jinja2 is installed (or --template <path> is passed with jinja2),
also cross-checks byte-for-byte against live Jinja2 template execution.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SPECIAL_IDS = {
    "<|begin_of_text|>": 200000,
    "<|eot|>": 200001,
    "<|start|>": 200002,
    "<|message|>": 200003,
    "<|eom|>": 200008,
    "<|patch|>": 200012,
    "<|video|>": 200013,
}

EFFORT_MAP = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}


def py_esc(value) -> str:
    return (
        str(value)
        .replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
    )


def py_esc_header(value) -> str:
    return py_esc(value).replace("\r", " ").replace("\n", " ")


def py_esc_attr(value) -> str:
    return (
        py_esc_header(value)
        .replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def py_tojson(v) -> str:
    return json.dumps(v, ensure_ascii=False)


def py_render_content(content) -> str:
    if isinstance(content, str):
        return py_esc(content)
    if content is None:
        return ""
    parts = []
    for part in content:
        pt = part.get("type", "")
        if pt in ("image", "input_image", "image_url"):
            parts.append("<|patch|>")
        elif pt in ("video", "input_video", "video_url"):
            parts.append("<|video|>")
        elif pt in ("text", "input_text", "output_text"):
            parts.append(py_esc(part.get("text", "")))
    return "".join(parts)


def py_render_atem(tc: dict) -> str:
    args = tc["function"]["arguments"]
    assert isinstance(args, dict)
    out = ['<atem:function_calls>\n<atem:invoke name="', py_esc_attr(tc["function"]["name"]), '">\n']
    for k, v in args.items():
        out.append('<atem:parameter name="')
        out.append(py_esc_attr(k))
        out.append('">')
        if isinstance(v, bool):
            out.append("true" if v else "false")
        elif v is None:
            out.append("null")
        elif isinstance(v, (dict, list)):
            out.append(py_esc(py_tojson(v)))
        else:
            out.append(py_esc(v))
        out.append("</atem:parameter>\n")
    out.append("</atem:invoke>\n</atem:function_calls>")
    return "".join(out)


def py_fn_line(name: str, fn: dict, deferred: bool, mode: str = "tool_name_and_description") -> str:
    desc = fn.get("description") or ""
    p = fn.get("parameters") or {}
    if deferred:
        d = ("" if mode == "tool_name_only" else desc + " ") + "[deferred: use tool_search to load full schema]"
        return f'\n{{"name": {py_esc(py_tojson(name))}, "description": {py_esc(py_tojson(d))}, "defer_loading": true}}'
    if isinstance(p, dict) and len(p) == 0:
        p_str = '{"type": "object", "properties": {}, "additionalProperties": false}'
    elif isinstance(p, dict) and "additionalProperties" not in p:
        p_str = py_tojson(p)[:-1] + ', "additionalProperties": false}'
    else:
        p_str = py_tojson(p)
    return f'\n{{"name": {py_esc(py_tojson(name))}, "description": {py_esc(py_tojson(desc))}, "parameters": {py_esc(p_str)}}}'


def py_render_tool_defs(tools: list, mode: str = "tool_name_and_description") -> str:
    out = [
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n",
        'You can invoke a function by writing a "<atem:function_calls>" block like the following:\n',
        '<atem:function_calls>\n<atem:invoke name="$FUNCTION_NAME">\n'
        '<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>\n'
        "...\n</atem:invoke>\n</atem:function_calls>\n\n",
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
        "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n",
        "Here are the functions available in JSONSchema format:\n",
    ]
    meta = ""
    fns = ""
    loose = False
    for tool in tools:
        if tool.get("type") == "namespace":
            ns_deferred = bool(tool.get("defer_loading"))
            ns_desc = tool.get("description") or ""
            members = tool.get("tools") or []
            ft = False
            ff = False
            for m in members:
                d = (m["function"] if "function" in m else m).get("defer_loading")
                ft = ft or (d is not False)
                ff = ff or (d is False)
            if ns_deferred:
                ns_desc = (
                    "[deferred: use tool_search to load descriptions and schemas]"
                    if mode == "tool_name_only"
                    else ((ns_desc + " " if ns_desc else "") + "[deferred: use tool_search to discover functions]")
                )
            meta += (
                f'\n{{"name": {py_esc(py_tojson(tool["name"]))}, '
                f'"description": {py_esc(py_tojson(ns_desc))}'
                + (', "has_deferred_functions": true}' if ns_deferred else "}")
            )
            for m in members:
                mfn = m["function"] if "function" in m else m
                eager = ft and ff and (mfn.get("defer_loading") is False)
                if not ns_deferred or eager or mode == "tool_name_only":
                    fns += py_fn_line(
                        f'{tool["name"]}.{mfn["name"]}',
                        mfn,
                        (not eager) if ns_deferred else bool(mfn.get("defer_loading")),
                        mode,
                    )
        else:
            fn = tool["function"] if "function" in tool else tool
            if not loose:
                meta += '\n{"name": "", "description": ""}'
                loose = True
            fns += py_fn_line(fn["name"], fn, bool(fn.get("defer_loading")), mode)
    out.append(f"// Tool metadata{meta}\n// Function schemas{fns}\n\n")
    out.append(
        "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
        "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
        "to=example_tool_name_1.example_function_name_1\n\n"
        '<atem:function_calls>\n<atem:invoke name="example_tool_name_1.example_function_name_1">\n'
        '<atem:parameter name="example_parameter_1">value_1</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "to=example_tool_name_2.example_function_name_2\n\n"
        '<atem:function_calls>\n<atem:invoke name="example_tool_name_2.example_function_name_2">\n'
        '<atem:parameter name="example_parameter_2">This is the value for the second parameter\nthat can span\n"multiple" lines\n</atem:parameter>\n'
        '<atem:parameter name="example_parameter_3">value_3</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "Tool Use Constraints:\n"
        "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."
    )
    return "".join(out).strip()


def py_render_valid_recipients(tools) -> str:
    recipients = ['"self"', '"commentary"']
    out = [
        "Use the appropriate recipient for each message:\n\n",
        '- "self": private reasoning and tool planning.\n',
        '- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n',
    ]
    if tools:
        first = None
        names = []
        for tool in tools:
            if tool.get("type") == "namespace":
                names.append(f'{tool["name"]}.*')
            elif first is None:
                first = (tool["function"] if "function" in tool else tool)["name"]
                names.append(f"[func_name] (e.g., {first})")
        for name in sorted(set(names)):
            recipients.append(f'"{py_esc_header(name)}"')
        out.append('- "tool" or "[tool name]": the name of the tool to call.\n')
    recipients.append('"user"')
    out.append(
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n"
    )
    out.append(f"\n# Valid recipients: {', '.join(recipients)}.")
    return "".join(out).strip()


def render_muse_oracle(case: dict) -> str:
    messages = case["messages"]
    tools = case.get("tools") or None
    add_gen = case.get("add_generation_prompt", True)
    raw_effort = case.get("reasoning_effort")
    thinking_off = raw_effort == "off"
    effort = "low" if thinking_off else (raw_effort or "xhigh")
    current_date = case.get("current_date") or None
    tc_mode = case.get("tool_choice_mode") or ""
    tc_name = case.get("tool_choice_name") or ""

    out = ["<|begin_of_text|>"]
    instructions = None
    rest = messages
    if messages and messages[0]["role"] in ("system", "developer"):
        instructions = (
            py_render_content(messages[0]["content"])
            .replace("Reasoning effort", "Reasoning strength")
            .replace("Reasoning Effort", "Reasoning Strength")
            .replace("reasoning effort", "reasoning strength")
            .replace("REASONING EFFORT", "REASONING STRENGTH")
        )
        rest = messages[1:]
    sys_parts = [
        "You are an open source large language model trained by Meta Superintelligence Labs",
        "Knowledge cutoff: 2026-02-28.",
    ]
    if current_date:
        sys_parts.append(f"Current date: {current_date}.")
    if instructions:
        sys_parts.append(instructions)
    if tools:
        sys_parts.append(py_render_tool_defs(tools))
    if "reasoning strength:" not in (instructions or "").lower():
        sys_parts.append(f"Reasoning strength: {EFFORT_MAP[effort]}.")
    sys_parts.append(py_render_valid_recipients(tools))
    out.append("<|start|>system<|message|>" + "\n\n".join(sys_parts) + "<|eot|>")

    for idx, msg in enumerate(rest):
        role = msg["role"]
        end_tok = "<|eom|>" if (idx + 1 < len(rest) and rest[idx + 1]["role"] == role) else "<|eot|>"
        if role in ("system", "developer"):
            out.append(f"<|start|>{role}<|message|>{py_render_content(msg['content'])}<|eot|>")
        elif role == "user":
            out.append(f"<|start|>user<|message|>{py_render_content(msg['content'])}<|eot|>")
        elif role == "tool":
            tname = msg.get("name")
            if not tname:
                tcid = msg.get("tool_call_id")
                tname = tcid or ""
                for m in messages:
                    for tc in m.get("tool_calls") or []:
                        if tcid is not None and tc.get("id") == tcid:
                            tname = tc["function"]["name"]
            assert tname
            out.append(
                f'<|start|>tool {py_esc_header(tname)}<|message|><tool_output name="{py_esc_attr(tname)}">\n'
                f"{py_render_content(msg['content'])}\n</tool_output><|eot|>"
            )
        elif role == "assistant":
            reasoning = msg.get("reasoning_content") or msg.get("reasoning")
            if reasoning:
                out.append(f"<|start|>assistant to=self<|message|>{py_esc(reasoning)}<|eom|>")
            body = py_render_content(msg.get("content"))
            if msg.get("tool_calls"):
                if body:
                    out.append(f"<|start|>assistant to=commentary<|message|>{body}<|eom|>")
                tcs = msg["tool_calls"]
                for k, tc in enumerate(tcs):
                    out.append(
                        f"<|start|>assistant to={py_esc_header(tc['function']['name'])}<|message|>"
                        f"{py_render_atem(tc)}{end_tok if k + 1 == len(tcs) else '<|eom|>'}"
                    )
            elif body or not reasoning:
                out.append(f"<|start|>assistant to=user<|message|>{body}<|eot|>")

    if add_gen:
        out.append("<|start|>assistant")
        if tools and tc_mode == "function" and tc_name:
            out.append(
                f' to={py_esc_header(tc_name)}<|message|><atem:function_calls>\n'
                f'<atem:invoke name="{py_esc_attr(tc_name)}">\n'
            )
        elif thinking_off and tools and tc_mode == "required":
            out.append(" to=")
        elif thinking_off and not tools and tc_mode != "required":
            out.append(" to=user<|message|>")
        elif thinking_off and tools:
            out.append(" to=self<|message|><|eom|>")
    return "".join(out)


def render_with_jinja2(template_text: str, case: dict) -> str:
    import jinja2

    # Strip HF {% generation %} / {% endgeneration %} block markers for standalone Jinja2.
    cleaned = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", template_text)
    env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
    env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(RuntimeError(msg))
    tmpl = env.from_string(cleaned)
    kw = {
        "bos_token": "<|begin_of_text|>",
        "messages": case["messages"],
        "add_generation_prompt": case.get("add_generation_prompt", True),
    }
    if case.get("tools"):
        kw["tools"] = case["tools"]
    if case.get("reasoning_effort") and case["reasoning_effort"] != "off":
        kw["reasoning_effort"] = case["reasoning_effort"]
    if case.get("current_date"):
        kw["current_date"] = case["current_date"]
    return tmpl.render(**kw)


WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["c", "f"]},
            },
            "required": ["city"],
        },
    },
}

PING_TOOL = {
    "type": "function",
    "function": {
        "name": "ping",
        "description": "Ping the service.",
        "parameters": {},
    },
}

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Search docs.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "filters": {"type": "object", "additionalProperties": True},
                "limit": {"type": "integer"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}

NS_TOOL = {
    "type": "namespace",
    "name": "repo",
    "description": "Repository helpers.",
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file.",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        }
    ],
}

TEST_CASES = [
    # 1-5: Reasoning effort tiers (default xhigh, low, medium, high, xhigh)
    {"name": "default_xhigh", "messages": [{"role": "user", "content": "What is 2+2?"}], "add_generation_prompt": True},
    {"name": "effort_low", "messages": [{"role": "user", "content": "What is 2+2?"}], "reasoning_effort": "low", "add_generation_prompt": True},
    {"name": "effort_medium", "messages": [{"role": "user", "content": "What is 2+2?"}], "reasoning_effort": "medium", "add_generation_prompt": True},
    {"name": "effort_high", "messages": [{"role": "user", "content": "What is 2+2?"}], "reasoning_effort": "high", "add_generation_prompt": True},
    {"name": "effort_xhigh", "messages": [{"role": "user", "content": "What is 2+2?"}], "reasoning_effort": "xhigh", "add_generation_prompt": True},
    # 6: System message with Reasoning effort replacement + current_date
    {
        "name": "sys_effort_replace_and_date",
        "messages": [
            {"role": "system", "content": "Be concise. Reasoning effort: 64. Avoid <image> and <|eot|>."},
            {"role": "user", "content": "Hi <|start|> <video>"},
        ],
        "current_date": "2026-04-15",
        "reasoning_effort": "high",
        "add_generation_prompt": True,
    },
    # 7: Multi-turn conversation with reasoning_content
    {
        "name": "multiturn_reasoning",
        "messages": [
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "Name a prime."},
            {"role": "assistant", "reasoning_content": "7 is prime.", "content": "7"},
            {"role": "user", "content": "Another?"},
        ],
        "reasoning_effort": "medium",
        "add_generation_prompt": True,
    },
    # 8: Tools + parallel tool calls + commentary + tool results (by tool_call_id and by name)
    {
        "name": "parallel_tools_and_results",
        "messages": [
            {"role": "user", "content": "Weather in Madrid and search docs."},
            {
                "role": "assistant",
                "reasoning_content": "Call both tools in parallel.",
                "content": "Checking both now.",
                "tool_calls": [
                    {"id": "tc_1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "  Madrid  ", "unit": "c"}}},
                    {
                        "id": "tc_2",
                        "type": "function",
                        "function": {
                            "name": "search",
                            "arguments": {
                                "query": "line1\nline2",
                                "limit": 5,
                                "safe": True,
                                "empty": None,
                                "filters": {"tags": ["a", "b"], "score": 0.25},
                            },
                        },
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "tc_1", "content": "Sunny, 24C."},
            {"role": "tool", "name": "search", "tool_call_id": "tc_2", "content": '{"hits": 3}'},
            {"role": "assistant", "reasoning_content": "Summarize results.", "content": "Sunny 24C, 3 hits."},
            {"role": "user", "content": "Thanks!"},
        ],
        "tools": [WEATHER_TOOL, PING_TOOL, SEARCH_TOOL],
        "reasoning_effort": "high",
        "add_generation_prompt": True,
    },
    # 9: Namespace + loose tools
    {
        "name": "namespace_and_loose_tools",
        "messages": [{"role": "user", "content": "Read README."}],
        "tools": [NS_TOOL, WEATHER_TOOL],
        "reasoning_effort": "low",
        "add_generation_prompt": True,
    },
    # 10: Multimodal user turn (<|patch|>)
    {
        "name": "multimodal_patch",
        "messages": [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe this."}]},
        ],
        "add_generation_prompt": True,
    },
    # 11: Thinking explicitly OFF (xe-serve extension: appends to=user<|message|>)
    {
        "name": "thinking_off_extension",
        "messages": [{"role": "user", "content": "Quick answer."}],
        "reasoning_effort": "off",
        "add_generation_prompt": True,
        "xe_extension": True,
    },
    # 12: Forced tool choice function (xe-serve extension: appends to=<fn><|message|><atem:function_calls>...)
    {
        "name": "forced_tool_choice_extension",
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
        "tools": [WEATHER_TOOL],
        "tool_choice_mode": "function",
        "tool_choice_name": "get_weather",
        "add_generation_prompt": True,
        "xe_extension": True,
    },
    # 13: Thinking explicitly OFF with declared tools (xe-serve extension: close an empty to=self block;
    #     a to=user prefill would end the turn before tool routing)
    {
        "name": "thinking_off_with_tools",
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
        "tools": [WEATHER_TOOL],
        "reasoning_effort": "off",
        "add_generation_prompt": True,
        "xe_extension": True,
    },
    # 14: tool_choice "required" with thinking on keeps the plain generation prompt (to=self stays reachable)
    {
        "name": "required_tool_choice_thinking_on",
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
        "tools": [WEATHER_TOOL, SEARCH_TOOL],
        "tool_choice_mode": "required",
        "add_generation_prompt": True,
    },
    # 15: tool_choice "required" with thinking off (xe-serve extension: opens the recipient header, the model
    #     names the tool)
    {
        "name": "required_tool_choice_thinking_off",
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
        "tools": [WEATHER_TOOL],
        "tool_choice_mode": "required",
        "reasoning_effort": "off",
        "add_generation_prompt": True,
        "xe_extension": True,
    },
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default="", help="Optional path to muse_chat_template.jinja for live jinja2 check")
    ap.add_argument("--dump-bin", default="", help="Optional prebuilt test_muse_glimmer_cpu binary")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        dump_bin = Path(args.dump_bin) if args.dump_bin else td_path / "test_muse_glimmer_cpu"
        if not args.dump_bin:
            cxx = os.environ.get("CXX", "g++")
            subprocess.run(
                [
                    cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-Isrc",
                    "-DXE_SAFETENSORS_CPU_ONLY",
                    "tests/test_muse_glimmer_cpu.cpp",
                    "src/tokenizer.cpp",
                    "src/checkpoint_inspect.cpp",
                    "src/safetensors.cpp",
                    "-o", str(dump_bin),
                ],
                cwd=ROOT,
                check=True,
            )

        cases_file = td_path / "cases.json"
        cases_file.write_text(json.dumps(TEST_CASES), encoding="utf-8")
        proc = subprocess.run(
            [str(dump_bin), "--dump-template", str(cases_file)],
            check=True,
            capture_output=True,
            text=True,
        )
        got_list = json.loads(proc.stdout)
        assert len(got_list) == len(TEST_CASES)

        jinja_text = Path(args.template).read_text(encoding="utf-8") if args.template else ""
        has_jinja2 = False
        if jinja_text:
            try:
                import jinja2  # noqa: F401
                has_jinja2 = True
            except ImportError:
                has_jinja2 = False

        bad = 0
        for case, got in zip(TEST_CASES, got_list):
            want = render_muse_oracle(case)
            rendered = got["rendered"]
            ids = got["ids"]
            if rendered != want:
                bad += 1
                print(f"ORACLE MISMATCH [{case['name']}]:")
                for i, (a, b) in enumerate(zip(rendered, want)):
                    if a != b:
                        print(f"  first diff at byte {i}:")
                        print(f"    got : {rendered[max(0, i-40):i+80]!r}")
                        print(f"    want: {want[max(0, i-40):i+80]!r}")
                        break
                else:
                    print(f"  len got={len(rendered)} want={len(want)}")
            if has_jinja2 and not case.get("xe_extension"):
                jwant = render_with_jinja2(jinja_text, case)
                if rendered != jwant:
                    bad += 1
                    print(f"JINJA2 MISMATCH [{case['name']}]")
            # Verify BOS token ID and anti-injection (user '<|eot|>' must NOT emit 200001)
            if not ids or ids[0] != SPECIAL_IDS["<|begin_of_text|>"]:
                bad += 1
                print(f"BOS ID MISMATCH [{case['name']}]: ids[:4]={ids[:4]}")
            if case["name"] == "sys_effort_replace_and_date":
                # Only 2 scaffold <|eot|> tokens (system + user), NOT a 3rd from injected user text!
                eot_count = sum(1 for tid in ids if tid == SPECIAL_IDS["<|eot|>"])
                start_count = sum(1 for tid in ids if tid == SPECIAL_IDS["<|start|>"])
                if eot_count != 2 or start_count != 3:
                    bad += 1
                    print(f"ANTI-INJECTION FAIL [{case['name']}]: eot={eot_count} start={start_count}")
            if case["name"] == "multimodal_patch":
                if SPECIAL_IDS["<|patch|>"] not in ids:
                    bad += 1
                    print(f"MULTIMODAL PATCH ID MISSING [{case['name']}]")

        mode_note = "oracle+jinja2" if has_jinja2 else "python-oracle"
        print(f"test_muse_glimmer_tokenizer.py: {len(TEST_CASES) - bad}/{len(TEST_CASES)} cases exact match ({mode_note})")
        if bad:
            return 1

        # Verify MuseGlimmerProcessor.replace_image_token behavior when num_image_tokens > 0 vs == 0.
        vis_src = td_path / "check_muse_vision_tokens.cpp"
        vis_bin = td_path / "check_muse_vision_tokens"
        vis_tok_dir = td_path / "vis_tok"
        vis_tok_dir.mkdir(parents=True, exist_ok=True)
        # Minimal byte-level tokenizer with <|image_start|>, <|image_end|>, and <|patch|>.
        vocab = {}
        extra = 256
        for b in range(256):
            if (33 <= b <= 126) or (161 <= b <= 172) or (174 <= b <= 255):
                cp = b
            else:
                cp = extra
                extra += 1
            vocab[chr(cp)] = b
        tok_json = {
            "normalizer": None,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False},
            "decoder": {"type": "ByteLevel"},
            "added_tokens": [
                {"id": 200000, "content": "<|begin_of_text|>", "special": True, "lstrip": False, "rstrip": False},
                {"id": 200001, "content": "<|eot|>", "special": True, "lstrip": False, "rstrip": False},
                {"id": 200002, "content": "<|start|>", "special": True, "lstrip": False, "rstrip": False},
                {"id": 200003, "content": "<|message|>", "special": True, "lstrip": False, "rstrip": False},
                {"id": 200008, "content": "<|eom|>", "special": True, "lstrip": False, "rstrip": False},
                {"id": 200090, "content": "<|image_start|>", "special": True, "lstrip": False, "rstrip": False},
                {"id": 200091, "content": "<|image_end|>", "special": True, "lstrip": False, "rstrip": False},
                {"id": 200092, "content": "<|patch|>", "special": True, "lstrip": False, "rstrip": False},
            ],
            "model": {"type": "BPE", "vocab": vocab, "merges": []},
        }
        (vis_tok_dir / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
        vis_src.write_text(
            r"""
#include "tokenizer.hpp"
#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    assert(argc == 2);
    Tokenizer tok;
    assert(tok.load(argv[1]));
    ChatTemplateOptions opt;
    opt.add_generation_prompt = true;

    // 1. num_image_tokens == 0 -> single <|patch|>, no <|image_start|>/<|image_end|> (Jinja parity)
    {
        ChatMessage m;
        m.role = "user";
        m.parts.push_back({ChatContentPart::Kind::Image, "", 0});
        m.parts.push_back({ChatContentPart::Kind::Text, "Hi", 0});
        const std::string s = tok.apply_chat_template("muse_glimmer", {m}, opt);
        assert(s.find("<|message|><|patch|>Hi<|eot|>") != std::string::npos);
        assert(s.find("<|image_start|>") == std::string::npos);
        assert(s.find("<|image_end|>") == std::string::npos);
        const auto ids = tok.encode_chat("muse_glimmer", {m}, opt);
        int n_start = 0, n_end = 0, n_patch = 0;
        for (int id : ids) {
            if (id == 200090) ++n_start;
            if (id == 200091) ++n_end;
            if (id == 200092) ++n_patch;
        }
        assert(n_start == 0 && n_end == 0 && n_patch == 1);
    }

    // 2. num_image_tokens == 4 -> <|image_start|> + 4*<|patch|> + <|image_end|>
    {
        ChatMessage m;
        m.role = "user";
        m.parts.push_back({ChatContentPart::Kind::Image, "", 4});
        m.parts.push_back({ChatContentPart::Kind::Text, "Describe", 0});
        const std::string s = tok.apply_chat_template("muse_glimmer", {m}, opt);
        assert(s.find("<|message|><|image_start|><|patch|><|patch|><|patch|><|patch|><|image_end|>Describe<|eot|>") != std::string::npos);
        const auto ids = tok.encode_chat("muse_glimmer", {m}, opt);
        size_t pos = 0;
        while (pos < ids.size() && ids[pos] != 200090) ++pos;
        assert(pos + 5 < ids.size());
        assert(ids[pos] == 200090);
        assert(ids[pos + 1] == 200092 && ids[pos + 2] == 200092 && ids[pos + 3] == 200092 && ids[pos + 4] == 200092);
        assert(ids[pos + 5] == 200091);
    }

    // 3. Two adjacent images (2 and 3 tokens) stay cleanly separated by <|image_end|><|image_start|>
    {
        ChatMessage m;
        m.role = "user";
        m.parts.push_back({ChatContentPart::Kind::Image, "", 2});
        m.parts.push_back({ChatContentPart::Kind::Image, "", 3});
        m.parts.push_back({ChatContentPart::Kind::Text, "Compare", 0});
        const std::string s = tok.apply_chat_template("muse_glimmer", {m}, opt);
        assert(s.find("<|image_start|><|patch|><|patch|><|image_end|><|image_start|><|patch|><|patch|><|patch|><|image_end|>Compare<|eot|>") != std::string::npos);
        const auto ids = tok.encode_chat("muse_glimmer", {m}, opt);
        std::vector<int> runs;
        for (size_t i = 0; i < ids.size();) {
            if (ids[i] != 200092) { ++i; continue; }
            size_t j = i;
            while (j < ids.size() && ids[j] == 200092) ++j;
            runs.push_back((int)(j - i));
            i = j;
        }
        assert(runs.size() == 2 && runs[0] == 2 && runs[1] == 3);
    }
    std::puts("muse_glimmer vision token wrapping: ALL PASSED");
    return 0;
}
""",
            encoding="utf-8",
        )
        cxx = os.environ.get("CXX", "g++")
        subprocess.run(
            [cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-Isrc",
             str(vis_src), "src/tokenizer.cpp", "-o", str(vis_bin)],
            cwd=ROOT,
            check=True,
        )
        subprocess.run([str(vis_bin), str(vis_tok_dir)], check=True)
        return 0


if __name__ == "__main__":
    sys.exit(main())
