#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Writes the token ids of the NemotronH checkpoint's own chat template (transformers apply_chat_template) for the
cases that tests/test_nemotron_h_chat_cpu.cpp renders with the C++ "nemotron_h" template.

    python3 tests/nemotron_h_chat_oracle.py <nemotron_h_model_dir> > tests/fixtures/nemotron_h_chat/oracle.json

Needs transformers and jinja2. The template's SHA-256 must be the one src/nemotron_h_config.hpp accepts.
"""
import hashlib
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

SUPPORTED_SHA256 = "58933db77d3099b4f78c55a38347a72e1ea05b97d6bd8f38775303dc0194e0a9"

CASES = [
    ("user_think", True, [{"role": "user", "content": "What is the capital of France?"}]),
    ("user_nothink", False, [{"role": "user", "content": "What is the capital of France?"}]),
    ("system_user", True, [{"role": "system", "content": "You are a terse assistant."},
                           {"role": "user", "content": "Name three primes."}]),
    ("unicode", False, [{"role": "user", "content": "¿Qué hora es en 東京? Emoji: 🚀 tabs\tand\nnewlines  "}]),
    ("multi_turn_history", True, [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "<think>\nadd them</think>4"},
        {"role": "user", "content": "And 3+3?"}]),
    ("history_reasoning_field", False, [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!", "reasoning_content": "greet back"},
        {"role": "user", "content": "Bye"}]),
    ("history_plain_assistant", True, [
        {"role": "user", "content": "Ping"},
        {"role": "assistant", "content": "  Pong  "},
        {"role": "user", "content": "Again"}]),
    ("trailing_assistant", False, [
        {"role": "user", "content": "Start"},
        {"role": "assistant", "content": "<think>r</think> kept "}]),
]


def main():
    model_dir = Path(sys.argv[1])
    tmpl = (model_dir / "chat_template.jinja").read_bytes()
    if hashlib.sha256(tmpl).hexdigest() != SUPPORTED_SHA256:
        sys.exit("chat_template.jinja is not the supported template")
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    out = []
    for name, think, msgs in CASES:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=think, tokenize=True,
                                      return_dict=False)
        out.append({"name": name, "enable_thinking": think, "messages": msgs, "ids": list(ids),
                    "text": tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=think,
                                                    tokenize=False)})
    json.dump(out, sys.stdout, ensure_ascii=False, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
