#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Optional offline ComfyUI XPU Magic Prompt. Pass caption.json to the native --prompt-file.

The LoRA is applied to a dedicated Qwen3-VL instance for caption generation
only. The native image generator continues to condition with its base encoder.
This process runs no server and never loads the diffusion model or VAE.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import comfy_reference as ref
from comfy_reference import require


# Official LFS identity at ref.MODEL_REVISION.
LORA_HASH = "6619532aa6cd3ee869a5efeb7f808b35fbdf48c0e96e52bcba24fdcedf2670c0"
LORA_BYTES = 840052936


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy", required=True, type=Path, help="pinned ComfyUI source directory")
    parser.add_argument("--manifest", required=True, type=Path, help="native Comfy manifest, encoder only")
    parser.add_argument("--lora", required=True, type=Path, help="official 4.6 Magic Prompt BF16 LoRA")
    parser.add_argument("--out", required=True, type=Path, help="new directory outside Git")
    parser.add_argument("--preflight", action="store_true", help="CPU file, node and image checks only")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prompt")
    group.add_argument("--prompt-file", type=Path, help="UTF-8 user prompt")
    parser.add_argument("--image", type=Path, action="append", default=[],
                        help="local reference image, repeat in reference order, edited image first")
    parser.add_argument("--width", type=int, help="optional text-to-image aspect ratio with --height")
    parser.add_argument("--height", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=2048, help="token limit per generation pass")
    parser.add_argument("--temperature", type=float, default=0.7, help="0 selects greedy generation")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.8)
    args = parser.parse_args(argv)
    if args.prompt_file is not None:
        args.prompt = args.prompt_file.read_text(encoding="utf-8")
    if args.prompt is None:
        if not args.preflight:
            parser.error("provide --prompt or --prompt-file")
        args.prompt = ""
    if (args.width is None) != (args.height is None):
        parser.error("--width and --height must be supplied together")
    if args.width is not None and any(not 16 <= v <= 16384 or v % 16 for v in (args.width, args.height)):
        parser.error("width and height must be multiples of 16 in [16,16384]")
    if not (0 <= args.seed < 2**64 and 1 <= args.max_length <= 32768 and
            0 <= args.temperature <= 2 and 0 <= args.top_k <= 1000 and 0 <= args.top_p <= 1):
        parser.error("generation options outside the pinned Ideogram46MagicPrompt ranges")
    if len(args.image) > 50:
        parser.error("the node accepts up to 50 reference images")
    return args


def verified_file(path, size, digest, role):
    require(path.suffix == ".safetensors" and path.is_file() and path.stat().st_size == size,
            f"missing or incorrect {role} safetensors size")
    require(ref.sha256(path) == digest, f"incorrect {role} SHA-256")
    return dict(sha256=digest, bytes=size)


def components(manifest, lora, report):
    data = json.loads(manifest.read_text(encoding="utf-8"))
    precision = data["precision"]
    require(data["version"] == 1 and data["model_type"] == "ideogram-4.6-dev" and
            data["layout"] == "comfy" and precision in ref.HASHES, "expected Ideogram 4.6 Dev Comfy manifest")
    entries = data["components"]["encoder"]
    require(len(entries) == 1 and entries[0]["sha256"] == ref.HASHES[precision]["encoder"],
            "need one official pinned Qwen3-VL encoder")
    entry = entries[0]
    encoder = (manifest.parent / entry["path"]).resolve()
    require(not Path(entry["path"]).is_absolute() and encoder.is_relative_to(manifest.parent.resolve()),
            "encoder must be under the manifest directory")
    report.update(precision=precision, manifest_sha256=ref.sha256(manifest),
                  lora=verified_file(lora, LORA_BYTES, LORA_HASH, "Magic Prompt LoRA"),
                  encoder=verified_file(encoder, entry["bytes"], entry["sha256"], "encoder"))
    return encoder


def references(paths, report):
    import folder_paths
    import nodes
    import torch

    images = {}
    report["references"] = []
    for index, src in enumerate(paths, start=1):
        path = src.resolve()
        require(path.is_file(), f"missing reference {index}")
        folder_paths.set_input_directory(str(path.parent))
        require(Path(folder_paths.get_annotated_filepath(path.name)) == path, "unexpected reference path")
        frame = nodes.LoadImage().load_image(path.name)[0]
        require(frame.ndim == 4 and frame.shape[0] == 1 and frame.shape[3] == 3 and torch.isfinite(frame).all(),
                f"reference {index} must be a single finite RGB image")
        images[f"image{index}"] = frame
        report["references"].append(dict(sha256=ref.sha256(path), height=frame.shape[1], width=frame.shape[2]))
    return images


def load_generator(methods, encoder, lora, report):
    import folder_paths
    import nodes

    folder_paths.folder_names_and_paths["loras"] = ([str(lora.parent)], {".safetensors"})
    require(Path(folder_paths.get_full_path_or_raise("loras", lora.name)).resolve() == lora,
            "unexpected LoRA resolution")
    clip = methods["CLIPLoader"](clip_name=encoder.name, type="ideogram4", device="default")[0]
    patched = nodes.LoraLoader().load_lora(model=None, clip=clip, lora_name=lora.name,
                                           strength_model=0.0, strength_clip=1.0)[1]
    require(patched.patcher.load_device.type == "xpu", "Qwen3-VL did not select XPU")
    keys = patched.patcher.patches
    counts = dict(language=sum(".model.layers." in k for k in keys), vision=sum(".visual." in k for k in keys))
    require(counts == {"language": 252, "vision": 116} and len(keys) == 368,
            f"incomplete Magic Prompt LoRA application: {counts}")
    report.update(lora_patches=counts, strength_clip=1.0)
    return patched


def generate(node, clip, prompt, images, options):
    caption = node.execute(clip=clip, prompt=prompt, images=images or None, **options)[0]
    parsed = json.loads(caption)
    require(isinstance(parsed, dict) and parsed, "Magic Prompt did not produce a caption object")
    if images:
        instruction = parsed.get("instruction_caption")
        require(isinstance(instruction, dict) and instruction, "missing edit instruction caption")
    # Keep the node's exact key order, whitespace and Unicode for tokenization.
    return caption


def main():
    args = arguments()
    comfy = args.comfy.resolve()
    options = {name: getattr(args, name) for name in
               ("seed", "width", "height", "max_length", "temperature", "top_k", "top_p")}
    report = dict(mode="preflight" if args.preflight else "magic_prompt", node="Ideogram46MagicPrompt",
                  comfy_revision=ref.source_check(comfy), model_revision=ref.MODEL_REVISION,
                  script_sha256=ref.sha256(Path(__file__)), settings=options,
                  prompt_sha256=hashlib.sha256(args.prompt.encode()).hexdigest())
    out = ref.new_output(args.out)
    try:
        lora = args.lora.resolve()
        encoder = components(args.manifest.resolve(), lora, report)
        methods = ref.setup(comfy, args.preflight, {"encoder": encoder}, report)
        import torch
        from comfy_extras.nodes_ideogram4 import Ideogram46MagicPrompt

        with torch.inference_mode():
            images = references(args.image, report)
            if not args.preflight:
                clip = load_generator(methods, encoder, lora, report)
                torch.xpu.synchronize()
                start = time.perf_counter()
                caption = generate(Ideogram46MagicPrompt, clip, args.prompt, images, options)
                torch.xpu.synchronize()
                report["node_seconds"] = time.perf_counter() - start
                report["caption_tokens"] = len(clip.tokenize(caption)["qwen3vl_8b"][0])
                path = out / "caption.json"
                path.write_bytes(caption.encode("utf-8"))
                report.update(caption=path.name, caption_sha256=ref.sha256(path))
        report["complete"] = True
    except BaseException as exc:
        report.update(complete=False, error=str(exc))
        raise
    finally:
        ref.write_json(out / "report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"Magic Prompt refused: {error}")
