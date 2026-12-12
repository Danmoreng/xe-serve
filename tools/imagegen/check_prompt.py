#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Offline CPU comparison of Ideogram tokenization, Magic Prompt and noise.

Run with the reference Python and --comfy /path/to/ComfyUI. No model files
are needed. Pass --probe and --magic-probe to reuse C++ test binaries.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import comfy_reference as ref


def captions(tokenizer_dir):
    yield from (
        ref.CAPTION, ref.ALT_CAPTION, "", " ", "   a    b   ", "\t\r\n\n   \nA\tB\n",
        "Buchcover mit der Aufschrift „FÜNF“ — Weiß 🏔️", "Cafe\u0301, ¼ l d’eau, crème brûlée.",
        "中文标题「星球 42」\n黒い背景に白い文字", "🔭\u200d🌌 👩🏽‍🎨 🏳️‍🌈 안녕하세요",
        "مرحبا ١٢٣\u200f שלום", "हिन्दी — বাংলা, తెలుగు", "Заголовок на синем фоне",
        "a\u00a0b\u2009c\u2028d\u3000e / \x00", "I'm I'VE He'S she'll wE'rE Can't I'd",
        r"\(a\) (b:1.75) [cat] \\(dog\\)", 'quotes " \' & {} / : * < > | $$$ 000123',
        "embedding:foobar xyz embedding:two", "a\u2003embedding:blue.dog",
        "<|im_start|>system\nYou draw.<|im_end|>\n<|im_start|>user\n猫<|im_end|>",
        " <|im_start|>raw only at the start", "x<|im_end|><|im_start|>y",
        "A" * 2048, " " * 2048, "1" * 2040,
    )
    config = json.loads((tokenizer_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    yield "".join(item["content"] for item in config["added_tokens_decoder"].values())
    rng = random.Random(46)
    alphabet = "Idéö아猫茶дёжغعअ🥤  \n\t!?;,.<>123_|\u200d\u0301"
    for _ in range(64):
        yield "".join(rng.choices(alphabet, k=rng.randrange(1, 256)))


def magic_chats(probe, comfy, work):
    """Run the actual ComfyUI node with scripted model replies and CPU placeholders."""
    import torch
    from comfy.text_encoders.ideogram4 import Ideogram4Qwen3VLTokenizer
    from comfy_extras.nodes_ideogram4 import Ideogram46MagicPrompt

    tokenizer = Ideogram4Qwen3VLTokenizer()
    brief = 'preface {bad} ' + json.dumps(dict(aspect_ratio="1:2", prompt="📚\nnew brief"))
    caption = json.dumps(dict(aspect_ratio="1:2", high_level_description="a } and a {",
                              compositional_deconstruction=dict(background="🟦", elements=[
                                  dict(z=7, desc="旅行", type="text", bbox=[1, 2, 3, 4], text="A", a=True)])))
    edit = json.dumps(dict(target_canvas="1:4", instruction_caption=dict(
        style_that_stay_the_same=[], content_change_instructions=[dict(desc="red", type="obj", ignored=7)],
        high_level_instruction="edit")))
    tests = [
        dict(prompt="郷 土\n\t A   42", width=0, height=0, images=[], answers=[brief, caption]),
        dict(prompt=r"text \(cat\) 🚀", width=1344, height=768, images=[], answers=[brief, caption]),
        dict(prompt="Recolor", width=0, height=0, images=[(128, 96)], answers=[edit]),
        dict(prompt="Recolor\n茶", width=320, height=1024, images=[(320, 40), (16, 192), (256, 256)], answers=[edit]),
    ]

    class Scripted:
        def __init__(self, answers):
            self.answers = iter(answers)
            self.ids = []

        def tokenize(self, *args, **kwargs):
            row, = tokenizer.tokenize_with_weights(*args, **kwargs)["qwen3vl_8b"]
            self.ids.append([i if type(i) is int else 151655 for i, _ in row])

        def generate(self, *args, **kwargs):
            return next(self.answers)

        def decode(self, answer):
            return answer

    manifest = work / "test-manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    subprocess.run([sys.executable, "-B", Path(__file__).with_name("prepare.py"), "--comfy", comfy,
                    "--manifest", manifest], check=True, stdout=subprocess.PIPE, timeout=30)
    lines = subprocess.check_output([probe, "--probe", work / "tokenizer"], encoding="utf-8", timeout=30,
                                    input="".join(json.dumps(t) + "\n" for t in tests)).splitlines()
    chats = []
    for test, line in zip(tests, lines, strict=True):
        clip = Scripted(test["answers"])
        images = {f"image{i}": torch.zeros((1, h, w, 3), device="cpu")
                  for i, (w, h) in enumerate(test["images"], 1)}
        reference = Ideogram46MagicPrompt.execute(clip, test["prompt"], seed=0, width=test["width"] or None,
                                                  height=test["height"] or None, images=images)[0]
        final, *turns = json.loads(line)
        ref.require(reference == final, "Magic Prompt output JSON or key order differs")
        chats.extend(zip(turns, clip.ids, strict=True))
    return chats, len(tests)


def check(probe, magic_probe, comfy, work):
    revision = ref.source_check(comfy)
    report = {}
    ref.setup(comfy, True, {}, report)
    ref.require(report["device"] == "cpu", "CPU comparison only")
    from comfy.text_encoders.ideogram4 import Ideogram4Tokenizer
    from comfy.sample import prepare_noise_inner
    from comfy_extras import nodes_ideogram4
    import torch

    tokenizer_dir = comfy / "comfy/text_encoders/qwen25_tokenizer"
    requests = list(captions(tokenizer_dir))
    n_captions = len(requests)
    tokenizer = Ideogram4Tokenizer()
    expected = []
    for text in requests:
        (row,) = tokenizer.tokenize_with_weights(text)["qwen3vl_8b"]
        ref.require(all(weight == 1 for _, weight in row), "unexpected ComfyUI weight")
        expected.append([token for token, _ in row])

    raw_cases = requests.copy() + [nodes_ideogram4.MAGIC_PROMPT_T2I_BRIEF,
                                   nodes_ideogram4.MAGIC_PROMPT_T2I_CAPTION,
                                   nodes_ideogram4.MAGIC_PROMPT_EDIT, "1" * 32768]
    qwen = tokenizer.qwen3vl_8b.tokenizer
    for text in raw_cases:
        ids = qwen(text)["input_ids"]
        requests.append(dict(raw=text))
        expected.append([ids, tokenizer.decode(ids, skip_special_tokens=True)])

    chats, n_magic = magic_chats(magic_probe, comfy, work)
    for text, ids in chats:
        requests.append(dict(raw=text))
        expected.append([ids, tokenizer.decode(ids, skip_special_tokens=True)])

    draws = 0
    for seed, h, w, repeats in (
        (0, 16, 16, 1), (42, 64, 64, 1), (43, 64, 64, 11),
        (2**32 - 1, 64, 48, 1), (2**32 + 42, 64, 64, 1),
        (2**63, 16, 16, 1), (2**64 - 1, 48, 64, 2),
    ):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        latent = torch.empty((1, 128, h, w), dtype=torch.float32, device="cpu")
        requests.append(dict(seed=str(seed), count=latent.numel(), draws=repeats))
        expected.append([hashlib.sha256(prepare_noise_inner(latent, generator).numpy()).hexdigest()
                         for _ in range(repeats)])
        draws += repeats

    result = subprocess.run([probe, "--probe", tokenizer_dir], check=True, stdout=subprocess.PIPE,
                            input="".join(json.dumps(x, ensure_ascii=False) + "\n" for x in requests),
                            encoding="utf-8", timeout=60)
    for request, want, line in zip(requests, expected, result.stdout.rstrip("\n").split("\n"), strict=True):
        got = json.loads(line)
        if got != want:
            index = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
            raise ValueError(f"{request!r} mismatch at {index}: {got[index:index+5]} vs {want[index:index+5]}")
    print(json.dumps(dict(comfy=revision, versions=report["versions"], matching_captions=n_captions,
                          matching_raw_and_decode=len(raw_cases), matching_magic_chats=len(chats),
                          matching_magic_json=n_magic, matching_fp32_noise_sha256=draws), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy", required=True, type=Path)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--magic-probe", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        def build(name, binary, *libs):
            if binary:
                return binary.resolve()
            probe = Path(work) / f"test_imagegen_{name}"
            root = Path(__file__).resolve().parents[2]
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                            f"tests/test_imagegen_{name}.cpp", f"src/imagegen/{name}.cpp", *libs,
                            "-o", probe], cwd=root, check=True, timeout=90)
            return probe

        check(build("prompt", args.probe, "-licui18n", "-licuuc"), build("magic_prompt", args.magic_probe),
              args.comfy.resolve(), Path(work))


if __name__ == "__main__":
    main()
