#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Copy the pinned tokenizer, latent normalization and Magic Prompt templates offline."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import struct


PINNED = {
    "ideogram46-format.f32": "8630d5371e6931f94f21b8ca9f5e5b248fa00571354ae04f6408bfc1e32cd2fb",
    "ideogram46-magic.json": "67143fee2a4cf7bbd2936c00887ebe9d6857af0941cf5da1a7f012e8be23c334",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "tokenizer_config.json": "49292bd4a58a43382bf01311bc3ed7a151a7f16fe07d155e900ea1af281555db",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    base = args.manifest.resolve(strict=True).parent
    if any((p / ".git").is_file() or (p / ".git" / "HEAD").exists() for p in (base, *base.parents)):
        parser.error("keep tokenizer and model assets outside Git")
    comfy = args.comfy / "comfy"
    # No import of ComfyUI, torch or third party packages.
    tree = ast.parse((comfy / "latent_formats.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Ideogram46")
    values = {}
    for node in ast.walk(cls):
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) in ("self.scale", "self.shift"):
            values[ast.unparse(node.targets[0])] = ast.literal_eval(node.value.func.value.args[0])
    data = struct.pack("<256f", *values["self.scale"], *values["self.shift"])
    assets = {"ideogram46-format.f32": data}
    # Keep ComfyUI's model-specific system text in local assets. Extract
    # only string literals, never import or execute the source module.
    module = args.comfy / "comfy_extras" / "nodes_ideogram4.py"
    nodes = ast.parse(module.read_text(encoding="utf-8")).body
    constants = {n.targets[0].id: ast.literal_eval(n.value) for n in nodes
                 if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                 and n.targets[0].id.startswith("MAGIC_PROMPT_")}
    prompts = {key: constants["MAGIC_PROMPT_" + name] for key, name in
               (("brief", "T2I_BRIEF"), ("caption", "T2I_CAPTION"), ("edit", "EDIT"))}
    assets["ideogram46-magic.json"] = json.dumps(prompts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    for name in ("vocab.json", "merges.txt", "tokenizer_config.json"):
        assets[name] = (comfy / "text_encoders" / "qwen25_tokenizer" / name).read_bytes()
    if {k: hashlib.sha256(v).hexdigest() for k, v in assets.items()} != PINNED:
        parser.error("unexpected tokenizer, latent normalization or Magic Prompt text, check the pinned ComfyUI revision")
    target = base / "tokenizer"
    target.mkdir(mode=0o700, exist_ok=True)
    for name, blob in assets.items():
        digest = hashlib.sha256(blob).hexdigest()
        print(digest, name)
        path = target / name
        if not path.exists():
            with path.open("xb") as fp:
                fp.write(blob)
        elif path.read_bytes() != blob:
            parser.error(f"existing {path} differs, refusing to overwrite")


if __name__ == "__main__":
    main()
