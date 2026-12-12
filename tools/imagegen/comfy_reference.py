#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Offline, single-image Ideogram 4.6 Dev reference using pinned ComfyUI nodes.

Use the reference Python environment for inputs, capture and bench. Preflight
only uses the standard library and the native plan command. The only graph
executed is the one built here. No server, extensions, downloads or uploads.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import gc
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time
from unittest.mock import patch


REVISION = "35415aed11de69d5aee991790e29648e3dabfacd"
CAPTION = 'A navy book cover with the title "ORBIT 42" in white, one orange circle below'
ALT_CAPTION = CAPTION.replace("orange", "green")
ROWS = 29
COMPONENTS = {
    "encoder": ("text_encoders", "qwen3vl_8b_bf16.safetensors"),
    "dit": ("diffusion_models", "ideogram_4.6_bf16.safetensors"),
    "vae": ("vae", "flux2-vae.safetensors"),
}
# Public LFS identifiers from ideogram-ai/Ideogram-4.6-dev-Comfy.
MODEL_REVISION = "d93b2476272e07ca999f8931ed950b7d8691c2ac"
HASHES = {
    "int8_convrot": {
        "encoder": "8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f",
        "dit": "065b12b2ccd96cf7a79a89d8bb8bd932e7fd756b24ed249c980d1a712042d5af",
    },
    "bf16": {
        "encoder": "68bdc82bc1b66851162ae656225e7e2068166b603db19bd5d5a3b90eb12669a9",
        "dit": "33efa1039530cd9e1545fd8d169e11c2d68dcac6988f447b2f4be53cf7b30d29",
    },
}
VAE_HASH = "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3"
FLAGS = ["--offline", "--disable-all-custom-nodes", "--disable-metadata", "--cache-none",
         "--disable-async-offload", "--disable-pinned-memory", "--disable-dynamic-vram",
         "--bf16-text-enc", "--bf16-unet", "--bf16-vae", "--use-pytorch-cross-attention",
         "--reserve-vram", "2"]
BLOCK_WEIGHTS = (
    "attention.qkv.weight", "attention.o.weight", "attention.norm_q.weight",
    "attention.norm_k.weight", "feed_forward.w1.weight", "feed_forward.w2.weight",
    "feed_forward.w3.weight", "attention_norm1.weight", "attention_norm2.weight",
    "ffn_norm1.weight", "ffn_norm2.weight",
)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def graph(caption=CAPTION, seed=42, files=None):
    names = {role: default for role, (_, default) in COMPONENTS.items()}
    if files:
        names = {role: file.name for role, file in files.items()}

    def node(name, **inputs):
        return {"class_type": name, "inputs": inputs}

    return {
        "1": node("CLIPLoader", clip_name=names["encoder"], type="ideogram4", device="default"),
        "2": node("CLIPTextEncode", clip=["1", 0], text=caption),
        "3": node("UNETLoader", unet_name=names["dit"], weight_dtype="default"),
        "4": node("BasicGuider", model=["3", 0], conditioning=["2", 0]),
        "5": node("EmptyFlux2LatentImage", width=1024, height=1024, batch_size=1),
        "6": node("RandomNoise", noise_seed=seed),
        "7": node("KSamplerSelect", sampler_name="euler"),
        "8": node("Ideogram4Scheduler", steps=12, width=1024, height=1024,
                  mu=1.25, std=2.25, alpha=0.25),
        "9": node("SamplerCustomAdvanced", noise=["6", 0], guider=["4", 0],
                  sampler=["7", 0], sigmas=["8", 0], latent_image=["5", 0]),
        "10": node("VAELoader", vae_name=names["vae"]),
        "11": node("VAEDecode", samples=["9", 0], vae=["10", 0]),
        "12": node("SaveImage", images=["11", 0], filename_prefix="render"),
    }


def cases(repeats):
    yield "cold_models", CAPTION, 42
    caption = CAPTION
    for i in range(repeats):
        yield "new_seed", caption, 43 + i
        caption = ALT_CAPTION if caption == CAPTION else CAPTION
        yield "changed_caption", caption, 43 + i


def source_check(comfy):
    def git(*args):
        return subprocess.check_output(["git", "-C", comfy, *args], text=True).strip()

    rev = git("rev-parse", "HEAD")
    require(rev == REVISION, f"ComfyUI {rev} differs from pinned 4.6 revision {REVISION}")
    require(not git("status", "--porcelain", "--untracked-files=no"), "modified ComfyUI checkout")
    return rev


def manifest_check(path, planner):
    require(path is not None, "missing --manifest for the three authorized components")
    data = json.loads(path.read_text(encoding="utf-8"))
    require(data["request"] == {"width": 1024, "height": 1024, "text_rows": ROWS},
            f"this reference requires 1024 x 1024 and {ROWS} text rows")
    require(data["layout"] == "comfy" and data["precision"] in HASHES and
            data["model_type"] == "ideogram-4.6-dev", "expected Ideogram 4.6 Dev Comfy BF16 or INT8 ConvRot")
    files = {}
    for role in COMPONENTS:
        components = data["components"][role]
        require(len(components) == 1, f"ComfyUI requires one file for {role}")
        expected = VAE_HASH if role == "vae" else HASHES[data["precision"]][role]
        require(components[0]["sha256"] == expected, f"wrong official {role} SHA-256")
        file = (path.parent / components[0]["path"]).resolve()
        require(file.suffix == ".safetensors" and file.is_relative_to(path.parent.resolve()),
                f"expected local {role} safetensors under the manifest directory")
        files[role] = file
    # The native inspector owns all header, tensor, geometry, byte and SHA-256 checks.
    result = subprocess.run([planner, "plan", path], capture_output=True, text=True)
    require(result.returncode == 0 and json.loads(result.stdout).get("fits") is True,
            "native plan refused the manifest or memory budget: " + result.stderr.strip())
    return files, data["precision"], {k: {"sha256": v[0]["sha256"], "bytes": v[0]["bytes"]}
                   for k, v in data["components"].items()}


def new_output(path):
    require(path is not None, "--out must point to a new directory outside Git")
    path = path.resolve()
    parent = next(p for p in path.parents if p.exists())
    inside = subprocess.run(["git", "-C", parent, "rev-parse", "--is-inside-work-tree"],
                            capture_output=True, text=True)
    require(inside.stdout.strip() != "true", "write fixtures outside Git")
    path.mkdir(mode=0o700, parents=True, exist_ok=False)
    return path


def tokens(mapping):
    rows = mapping["qwen3vl_8b"]
    require(len(rows) == 1 and len(rows[0]) == ROWS and
            all(type(pair[0]) is int and pair[1] == 1.0 for pair in rows[0]),
            "unexpected tokenizer, prompt weighting or text length")
    return [pair[0] for pair in rows[0]]


def check_schedule(values):
    require(len(values) == 13 and values[0] < 1 and values[-1] == 0 and
            all(a > b for a, b in zip(values, values[1:])), "unexpected ComfyUI sigma grid")


def summary(results):
    groups = {}
    for item in results:
        groups.setdefault(item["case"], []).append(item["through_png_s"])
    return {name: {"count": len(v), "median_s": statistics.median(v), "min_s": min(v),
                   "max_s": max(v)} for name, v in groups.items()}


def setup(comfy, cpu, files, report):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    if cpu:
        os.environ["ONEAPI_DEVICE_SELECTOR"] = "*:cpu"
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(comfy))
    report["comfy_args"] = FLAGS + (["--cpu"] if cpu else [])
    sys.argv = [sys.argv[0], *report["comfy_args"]]
    import comfy.options
    comfy.options.enable_args_parsing()
    import nodes
    import torch
    import folder_paths
    import comfy.model_management as mm
    from comfy_extras import nodes_custom_sampler as sampler, nodes_ideogram4, nodes_flux
    from comfy.text_encoders.ideogram4 import IDEOGRAM4_TAP_LAYERS

    require(Path(nodes.__file__).resolve() == Path(sys.path[0]) / "nodes.py", "wrong nodes module")
    require(IDEOGRAM4_TAP_LAYERS == [*range(1, 35, 3), 36], "unexpected Qwen3-VL tap order")
    report["versions"] = {p: version(p) for p in ("torch", "transformers", "safetensors", "pillow", "comfy-kitchen")}
    report["versions"]["python"] = sys.version.split()[0]
    report["versions"]["harness_sha256"] = sha256(Path(__file__))
    report["device"] = str(mm.get_torch_device())
    if not cpu:
        require(mm.get_torch_device().type == "xpu" and torch.xpu.device_count() == 1,
                "expose one dedicated B70 XPU")
        gpu = torch.xpu.get_device_properties(0)
        require("B70" in gpu.name, f"unexpected XPU {gpu.name}")
        free, total = torch.xpu.mem_get_info()
        require(free >= total - (3 << 30), "B70 in use, release unrelated work first")
        report.update(gpu=gpu.name, driver=getattr(gpu, "driver_version", None),
                      comfy_int8_compute=mm.supports_int8_compute(mm.get_torch_device()),
                      device_bytes=total, initial_free_bytes=free)
        for role, path in files.items():
            group = COMPONENTS[role][0]
            folder_paths.folder_names_and_paths[group] = ([str(path.parent)], {".safetensors"})
            found = folder_paths.get_full_path_or_raise(group, path.name)
            require(Path(found).resolve() == path, f"unexpected {role} path resolution")
        folder_paths.folder_names_and_paths["embeddings"] = ([], set())
    return {
        "CLIPLoader": nodes.CLIPLoader().load_clip,
        "CLIPTextEncode": nodes.CLIPTextEncode().encode,
        "UNETLoader": nodes.UNETLoader().load_unet,
        "BasicGuider": sampler.BasicGuider.execute,
        "EmptyFlux2LatentImage": nodes_flux.EmptyFlux2LatentImage.execute,
        "RandomNoise": sampler.RandomNoise.execute,
        "KSamplerSelect": sampler.KSamplerSelect.execute,
        "Ideogram4Scheduler": nodes_ideogram4.Ideogram4Scheduler.execute,
        "SamplerCustomAdvanced": sampler.SamplerCustomAdvanced.execute,
        "VAELoader": nodes.VAELoader().load_vae,
        "VAEDecode": nodes.VAEDecode().decode,
        "SaveImage": nodes.SaveImage().save_images,
    }


def freeze_inputs(out, report, methods, files):
    """Run actual CPU nodes only. This is a reproducibility fixture, not an XPU timing."""
    import torch
    from safetensors.torch import save_file
    from comfy.text_encoders.ideogram4 import Ideogram4Tokenizer
    from comfy.latent_formats import Ideogram46
    from comfy.ldm.ideogram4.model import Ideogram4Transformer2DModel, IMAGE_POSITION_OFFSET

    workflow = graph(files=files)
    write_json(out / "graph.json", workflow)
    tokenizer = Ideogram4Tokenizer()
    ids = tokens(tokenizer.tokenize_with_weights(CAPTION))
    ids_green = tokens(tokenizer.tokenize_with_weights(ALT_CAPTION))
    require(ids != ids_green, "identical tokens from distinct captions")

    def run(node_id, graph_data=workflow):
        node = graph_data[node_id]
        return methods[node["class_type"]](**node["inputs"])[0]

    latent = run("5")
    sigmas = run("8")
    check_schedule(sigmas.tolist())
    draws = {}
    for seed, caption in ((42, CAPTION), (43, CAPTION), (44, ALT_CAPTION)):
        case = graph(caption, seed, files)
        if seed != 42:
            write_json(out / f"graph_{seed}.json", case)
        draw = run("6", case).generate_noise(latent)
        require(draw.shape == (1, 128, 64, 64) and draw.dtype == torch.float32 and
                draw.isfinite().all(), "unexpected noise layout or nonfinite values")
        require(all(not torch.equal(draw, other) for other in draws.values()),
                "identical noise from distinct seeds")
        key = "noise" if seed == 42 else f"noise_{seed}"
        draws[key] = draw
        report[f"{key}_sha256"] = hashlib.sha256(draw.numpy().tobytes()).hexdigest()
    grid = Ideogram4Transformer2DModel._grid_position_ids(None, 64, 64, IMAGE_POSITION_OFFSET, "cpu")
    pos = torch.cat((torch.arange(ROWS)[:, None].expand(-1, 3), grid)).int()
    # Comfy's 128 channel-wise statistics use (channel, patch_y, patch_x) order.
    latent_format = Ideogram46()
    scale = latent_format.scale.reshape(128).float()
    shift = latent_format.shift.reshape(128).float()
    require(scale.isfinite().all() and (scale > 0).all() and shift.isfinite().all(),
            "invalid Ideogram 4.6 latent normalization")
    save_file({"token_ids": torch.tensor(ids), "token_ids_green": torch.tensor(ids_green),
               "positions": pos, "scale": scale, "shift": shift, **draws,
               "sigmas": sigmas, "model_time": 1.0 - sigmas, "initial_latent": sigmas[0] * draws["noise"]},
              out / "inputs.safetensors")
    report.update(token_ids=ids, token_ids_green=ids_green, sigmas=sigmas.tolist())


def observe(stack, obj, name, callback):
    """Observe calls without retaining the module past the enclosing phase."""
    original = getattr(obj, name)

    def wrap(*args, **kwargs):
        result = original(*args, **kwargs)
        callback(args, result)
        return result

    stack.enter_context(patch.object(obj, name, wrap))


def capture_hooks(stack, model, noise, block, refs):
    import torch

    dit = model.diffusion_model

    def save(name, value, bucket=refs):
        # Freeze the value before any possible in-place reuse by the sampler.
        if name not in bucket:
            bucket[name] = value.detach().to(device="cpu", copy=True).contiguous()

    def on_block(module, args, output):
        if "block0_output" in block:
            return
        x, mask, rot, _ = args
        require(mask is None or not mask.count_nonzero().item(), "unexpected padding/segment mask")
        require(x.shape == (1, ROWS + 4096, 4608) and output.shape == x.shape and
                x.dtype == output.dtype == torch.bfloat16, "unexpected block geometry or dtype")
        save("block0_input", x[0], block)
        save("block0_output", output[0], block)
        # Comfy's split-half matrix has (cos, sin) in its first column.
        save("rope", rot[0, :, 0, :, :, 0].float(), block)

    def on_backbone(args, out):
        llm, reference, image, t, positions, mask = args[:6]
        require(reference is None, "reference tokens in text-only run")
        if "positions" not in block:
            save("positions", positions.int(), block)
            save("dit_conditioning", llm)
            save("first_packed_image", image)
        step = len([k for k in refs if k.startswith("velocity_")])
        save(f"velocity_{step:02d}", out)
        save(f"time_{step:02d}", t)

    def on_latent(args, out):
        step = len([k for k in refs if k.startswith("latent_")])
        save(f"latent_{step:02d}", out)

    observe(stack, noise, "generate_noise", lambda args, out: save("noise", out))
    observe(stack, model.model_sampling, "calculate_input", on_latent)
    observe(stack, model, "process_latent_out", lambda args, out: save("final_latent", args[0]))
    observe(stack, dit, "_backbone", on_backbone)
    # Freeze all timestep-only modulation outputs for the native 34-block
    # experiment. The block index varies fastest within each model call.
    modulations, final = [], []
    def collect(bucket):
        def hook(module, args, output):
            bucket.append(output.detach().to(device="cpu", copy=True))
        return hook

    def finish():
        if sys.exc_info()[0] is not None:
            return
        require(len(modulations) == 12*34 and len(final) == 12, "incomplete modulation table")
        refs["modulation"] = torch.stack(modulations).reshape(12, 34, 4, 4608)
        refs["final_modulation"] = torch.stack(final).reshape(12, 4608)

    stack.callback(finish)
    for layer in dit.layers:
        stack.callback(layer.adaln_modulation.register_forward_hook(collect(modulations)).remove)
    stack.callback(dit.final_layer.adaln_modulation.register_forward_hook(collect(final)).remove)
    for module, hook in (
        (dit.layers[0], on_block),
        (dit.layers[0].adaln_modulation,
         lambda m, a, y: save("block0_mod", y.reshape(4, 4608), block)),
        (dit.layers[0].attention.o, lambda m, a, y: save("attention", a[0])),
        (dit.layers[-1], lambda m, a, y: save("block33_output", y)),
        (dit.llm_cond_proj, lambda m, a, y: save("projected_text", y)),
    ):
        stack.callback(module.register_forward_hook(hook).remove)


def save_block(out, layer, block, precision):
    import torch
    from comfy.quant_ops import QuantizedTensor
    from safetensors.torch import save_file

    require(set(block) == {"positions", "rope", "block0_mod", "block0_input", "block0_output"},
            "incomplete first-block capture")
    # Use the runtime's inverse rotation and per-output-row scale, never raw I8 codes.
    for name in BLOCK_WEIGHTS:
        param = layer.get_parameter(name)
        if isinstance(param, QuantizedTensor):
            require(precision == "int8_convrot" and getattr(param._params, "convrot", False),
                    f"unexpected quantization in {name}")
            param = param.to(dtype=torch.bfloat16).dequantize()
        block[name] = param.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
    require(all(t.isfinite().all() for t in block.values()), "nonfinite block fixture")
    save_file(block, out / "block0.safetensors", metadata={"format": "xe-ideogram46-block-v1"})


def run_case(out, methods, workflow, cache, precision, label, capture, keep_models=False):
    import torch
    import comfy.model_management as mm
    from comfy.latent_formats import Ideogram46
    from comfy.ldm.modules.attention import optimized_attention_masked
    from safetensors.torch import save_file
    from PIL import Image

    # Execute just this fixed DAG, invoking public node functions in graph order.
    # Always reuse only the immediately previous caption. Model handles can persist.
    values, durations, placements = {}, {}, {}
    block, refs = {}, {}
    sync = torch.xpu.synchronize
    sync()
    torch.xpu.reset_peak_memory_stats()
    start = time.perf_counter()

    def run(node_id):
        node = workflow[node_id]
        args = {k: values[v[0]][v[1]] if isinstance(v, list) else v
                for k, v in node["inputs"].items()}
        name = node["class_type"]
        begin = time.perf_counter()
        values[node_id] = methods[name](**args)
        sync()
        durations[name] = time.perf_counter() - begin
        return values[node_id][0] if node_id != "12" else values[node_id]

    def placement(name, value):
        require(value.device.type == "xpu", f"{name} fell back to {value.device}")
        placements[name] = {"device": str(value.device), "dtype": str(value.dtype)}

    caption = workflow["2"]["inputs"]["text"]
    hit = cache.get("caption") == caption
    if not hit:
        # With all three handles retained, the model manager controls residency.
        # Keep the older staged run available for lower host-memory budgets.
        if not keep_models:
            cache.clear()
            mm.unload_all_models()
            gc.collect()
        if "clip" in cache:
            clip = cache["clip"]
            values["1"] = (clip,)
        else:
            clip = run("1")
            if keep_models:
                cache["clip"] = clip
        text = clip.cond_stage_model.qwen3vl_8b.transformer.model
        captured_ids = []
        with ExitStack() as stack:
            observe(stack, clip, "tokenize", lambda args, out: captured_ids.extend(tokens(out)))
            hook = text.layers[0].self_attn.register_forward_pre_hook(
                lambda m, a, kw: placement("encoder", kw["hidden_states"]), with_kwargs=True)
            stack.callback(hook.remove)
            cond = run("2")
        require(len(captured_ids) == ROWS and cond[0][0].shape == (1, ROWS, 53248)
                and "encoder" in placements, "missing Qwen3-VL conditioning")
        cache.update(caption=caption, token_ids=captured_ids, conditioning=cond)
        if not keep_models:
            mm.unload_model_and_clones(clip.patcher)
            del values["1"], text, clip, hook, stack
            gc.collect()
    else:
        values["2"] = (cache["conditioning"],)
    if capture:
        refs["conditioning"] = values["2"][0][0][0].detach().cpu().contiguous()
        refs["token_ids"] = torch.tensor(cache["token_ids"])
    if "dit" not in cache:
        cache["dit"] = run("3")
    else:
        values["3"] = (cache["dit"],)
    model = cache["dit"].model
    dit = model.diffusion_model
    require(isinstance(model.latent_format, Ideogram46) and len(dit.layers) == 34 and
            dit.ref_latent_proj is not None, "wrong DiT or latent format")
    attention = [layer.attention.comfy_attention for layer in dit.layers]
    selected = [a.method or optimized_attention_masked.__name__ for a in attention]
    require(all(method == "attention_pytorch" for method in selected),
            f"unexpected attention backend: {selected}")
    placements["attention"] = {"selected": selected[0],
                                "int8_requested_blocks": [i for i, a in enumerate(attention) if a.config]}
    run("4")
    run("5")
    noise = run("6")
    run("7")
    sigmas = run("8")
    check_schedule(sigmas.tolist())
    steps = 0

    def step(module, args, output):
        placement("dit", output)
        require(output.dtype == torch.bfloat16, "expected BF16 DiT arithmetic")
        nonlocal steps
        steps += 1

    with ExitStack() as stack:
        stack.callback(dit.layers[0].register_forward_hook(step).remove)
        if capture:
            capture_hooks(stack, model, noise, block, refs)
        sampled = run("9")
    require(steps == 12, "expected exactly 12 denoiser calls")
    if "vae" not in cache:
        cache["vae"] = run("10")
    else:
        values["10"] = (cache["vae"],)
    vae = cache["vae"]
    decoder = vae.first_stage_model.decoder
    decodes = []

    def decoded(module, args, output):
        placement("decoder", output)
        decodes.append(tuple(output.shape))
        if capture:
            refs["preclamp_rgb"] = output.detach().to(device="cpu", copy=True).contiguous()

    with decoder.register_forward_hook(decoded):
        pixels = run("11")
    require(decodes == [(1, 3, 1024, 1024)], "unexpected decoder geometry or tiling fallback")
    methods["SaveImage"].__self__.output_dir = str(out)
    info = run("12")
    elapsed = time.perf_counter() - start
    png = out / info["ui"]["images"][0]["filename"]
    with Image.open(png) as image:
        require(image.size == (1024, 1024) and image.mode == "RGB", "unexpected output PNG")
        require(any(a != b for a, b in image.getextrema()), "constant output")
        rgb_hash = hashlib.sha256(image.tobytes()).hexdigest()
    stats = dict(case=label, caption=caption, seed=noise.seed, conditioning_reused=hit,
                 token_ids=cache["token_ids"], placements=placements, sigmas=sigmas.tolist(),
                 through_png_s=elapsed, node_s=durations, rgb_sha256=rgb_hash,
                 peak_xpu_allocated=torch.xpu.max_memory_allocated(),
                 peak_xpu_reserved=torch.xpu.max_memory_reserved(),
                 process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if capture:
        require("velocity_11" in refs and "latent_11" in refs and "final_latent" in refs,
                "incomplete sampler capture")
        refs.update(sigmas=sigmas.cpu().contiguous(), vae_latent=sampled["samples"].cpu().contiguous(),
                    rgb=pixels.cpu().contiguous())
        require(all(t.isfinite().all() for t in refs.values()), "nonfinite reference tensor")
        stats["noise_sha256"] = hashlib.sha256(refs["noise"].numpy().tobytes()).hexdigest()
        save_file(refs, out / "reference.safetensors")
        save_block(out, dit.layers[0], block, precision)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["preflight", "inputs", "capture", "bench"])
    parser.add_argument("--comfy", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, help="local native plan manifest")
    parser.add_argument("--precision", choices=list(HASHES), help="only for model-free inputs")
    parser.add_argument("--planner", type=Path, default=Path("build/xe-imagegen"))
    parser.add_argument("--out", type=Path, help="new directory outside Git")
    parser.add_argument("--keep-models", action="store_true", help="retain encoder, DiT and VAE handles across captions")
    parser.add_argument("--repeats", type=int, default=1, help="paired warm runs per benchmark")
    args = parser.parse_args()
    require(args.mode == "bench" and args.repeats > 0 or args.repeats == 1, "invalid repeats")
    require(not args.keep_models or args.mode == "bench", "--keep-models requires bench")
    cpu = args.mode == "inputs"
    require(cpu or not args.precision, "--precision only applies to inputs")
    require(not cpu or not args.manifest, "inputs is model-free, omit --manifest")
    comfy = args.comfy.resolve()
    report = dict(mode=args.mode, comfy_revision=source_check(comfy), model_revision=MODEL_REVISION)
    if cpu:
        precision = args.precision or "bf16"
        files = {role: Path(name.replace("bf16", precision)) for role, (_, name) in COMPONENTS.items()}
    else:
        files, precision, report["components"] = manifest_check(args.manifest, args.planner)
        report["manifest_sha256"] = sha256(args.manifest)
    report["precision"] = precision
    if args.mode == "preflight":
        print(json.dumps(report, indent=2))
        return
    root = new_output(args.out)
    try:
        methods = setup(comfy, cpu, files, report)
        if cpu:
            freeze_inputs(root, report, methods, files)
        else:
            import torch
            capture = args.mode == "capture"
            report["keep_models"] = args.keep_models
            results = report["results"] = []
            cache = {}
            with torch.inference_mode():
                for index, (label, caption, seed) in enumerate(cases(0 if capture else args.repeats)):
                    out = root if capture else root / f"{index:02d}-{label}"
                    out.mkdir(exist_ok=True)
                    workflow = graph(caption, seed, files)
                    write_json(out / "graph.json", workflow)
                    results.append(run_case(out, methods, workflow, cache, precision, label, capture, args.keep_models))
                    write_json(root / "report.json", dict(report, complete=False))
            if not capture:
                report["timings"] = summary(results)
        report["sha256"] = {str(f.relative_to(root)): sha256(f) for f in root.rglob("*")
                            if f.is_file() and f.name != "report.json"}
        report["complete"] = True
    except BaseException as exc:
        report.update(complete=False, error=str(exc))
        raise
    finally:
        write_json(root / "report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"ComfyUI reference refused: {error}")
