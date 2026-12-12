#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Magic Prompt CLI and pinning checks with no Comfy or model dependencies."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

TOOLS = Path(__file__).resolve().parents[1] / "tools/imagegen"
sys.path.insert(0, str(TOOLS))
import magic_prompt as magic


class MagicPrompt(unittest.TestCase):
    base = ["--comfy", "comfy", "--manifest", "manifest.json", "--lora", "adapter.safetensors", "--out", "out"]

    def test_node_inputs(self):
        opts = magic.arguments([*self.base, "--prompt", "title", "--image", "first", "--image", "second"])
        self.assertEqual(opts.image, [Path("first"), Path("second")])
        self.assertEqual((opts.seed, opts.max_length, opts.temperature, opts.top_k, opts.top_p), (0, 2048, .7, 20, .8))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "input.txt"
            path.write_text("Äpfel und Öl", encoding="utf-8")
            opts = magic.arguments([*self.base, "--prompt-file", str(path), "--width", "1024", "--height", "768",
                                    "--temperature", "0", "--seed", str(2**64 - 1), "--max-length", "256",
                                    "--top-k", "32", "--top-p", ".9"])
            self.assertEqual(opts.prompt, "Äpfel und Öl")
            self.assertEqual((opts.width, opts.height, opts.seed), (1024, 768, 2**64 - 1))
            self.assertEqual((opts.temperature, opts.max_length, opts.top_k, opts.top_p), (0., 256, 32, .9))

    def test_cli_rejects(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for bad in [["--seed", "-1"], ["--seed", str(2**64)], ["--temperature", "nan"],
                        ["--top-p", "1.01"], ["--top-k", "1001"], ["--max-length", "0"],
                        ["--height", "512"], ["--width", "123", "--height", "1024"],
                        ["--image", "x"] * 51, ["--prompt-file", "other"]]:
                with self.subTest(bad=bad), self.assertRaises(SystemExit):
                    magic.arguments([*self.base, "--prompt", "x", *bad])
            with self.assertRaises(SystemExit):
                magic.arguments(self.base)
        self.assertTrue(magic.arguments([*self.base, "--preflight"]).preflight)

    def test_content_verification(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.safetensors"
            path.write_bytes(b"abc")
            digest = hashlib.sha256(b"abc").hexdigest()
            self.assertEqual(magic.verified_file(path, 3, digest, "encoder"), dict(sha256=digest, bytes=3))
            with self.assertRaisesRegex(ValueError, "size"):
                magic.verified_file(path, 4, digest, "encoder")
            path.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                magic.verified_file(path, 3, digest, "LoRA")

    def test_manifest(self):
        data = json.loads((TOOLS / "ideogram46-int8.json").read_text())
        with tempfile.TemporaryDirectory() as d, patch.object(magic, "verified_file") as check:
            root = Path(d)
            manifest = root / "manifest.json"
            lora = root / "lora.safetensors"
            item = data["components"]["encoder"][0]
            target = root / item["path"]
            manifest.write_text(json.dumps(data))
            self.assertEqual(magic.components(manifest, lora, {}), target)
            self.assertEqual(check.call_count, 2)
            check.assert_any_call(lora, magic.LORA_BYTES, magic.LORA_HASH, "Magic Prompt LoRA")
            check.assert_any_call(target, item["bytes"], magic.ref.HASHES["int8_convrot"]["encoder"], "encoder")
            item["path"] = "../outside.safetensors"
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "under"):
                magic.components(manifest, lora, {})
            item["sha256"] = "0" * 64
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "pinned"):
                magic.components(manifest, lora, {})

    def test_caption_forwarding(self):
        node, clip = Mock(), object()
        images = {"image1": object(), "image2": object()}
        options = dict(seed=123, width=None, height=None, max_length=512, temperature=0, top_p=.9, top_k=20)
        text = '{"instruction_caption":{"high_level_instruction":"grün"}}'
        node.execute.return_value = (text,)
        self.assertEqual(magic.generate(node, clip, "go", images, options), text)
        node.execute.assert_called_once_with(clip=clip, prompt="go", images=images, **options)
        node.execute.return_value = ('{"high_level_description":"a painting"}',)
        with self.assertRaisesRegex(ValueError, "instruction"):
            magic.generate(node, clip, "go", images, options)
        self.assertEqual(magic.generate(node, clip, "go", {}, options), node.execute.return_value[0])
        node.execute.assert_called_with(clip=clip, prompt="go", images=None, **options)
        for text in ["{}", "[]", "not a caption"]:
            node.execute.return_value = (text,)
            with self.assertRaises(ValueError):
                magic.generate(node, clip, "go", {}, options)


if __name__ == "__main__":
    unittest.main()
