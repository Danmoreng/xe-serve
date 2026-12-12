#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Run native image-generation workload JSON through pinned ComfyUI nodes.

The same three model handles and the most recent text conditioning are
retained across rows. Timing starts at graph execution and ends after the
synchronized SaveImage call. Verification and hashing are outside that window.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import struct
import time

import comfy_reference as ref
from comfy_reference import require


DEFAULTS = dict(width=1024, height=1024, steps=12, scheduler="ideogram4", sampler="euler",
                mu=1.25, std=2.25, alpha=0.25, denoise=1., cfg=1., negative="",
                reference=[], init=None, snapback=False)
SNAPBACK_DEFAULTS = dict(change_threshold=15., blur=8., feather=60., shade_match=True)
# Older suite reports predate the optional mask and Snapback controls.
EDIT_DEFAULTS = dict(mask=None, noise_mask=None, mask_channel="alpha", **SNAPBACK_DEFAULTS)
CHANNELS = ("alpha", "red", "green", "blue")


def needs_negative(cfg, sampler):
    # Match Request::needs_negative. Supply both inputs to CFGGuider.
    # cfgpp_ud10_ab may omit the negative forward pass at unit guidance.
    return cfg != 1 or sampler.endswith("_cfg_pp") or sampler == "cfgpp_ud10_ab"


def image_paths(job):
    return job["reference"] + [job[key] for key in ("init", "mask", "noise_mask") if job.get(key) is not None]


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def custom_sigmas(job):
    grid = job.get("sigmas")
    require(job["denoise"] == 1 and isinstance(grid, list) and 2 <= len(grid) <= 201,
            f"{job['name']}: custom scheduler needs 1..200 intervals and denoise=1")
    require(all(type(s) in (float, int) and 0 <= s <= 1 for s in grid) and grid[-1] == 0,
            f"{job['name']}: expected sigmas in [0,1] ending at zero")
    # Native parses into FP32. Catch intervals that collapse during conversion.
    grid = [f32(s) for s in grid]
    require(all(a > b for a, b in zip(grid, grid[1:])), f"{job['name']}: sigmas must decrease in FP32")
    return grid


def validate_edit(job):
    name = job["name"]
    require(type(job["snapback"]) is bool and type(job["shade_match"]) is bool,
            f"{name}: snapback and shade_match must be boolean")
    require(job["mask_channel"] in CHANNELS, f"{name}: invalid mask_channel")
    require(job["noise_mask"] is None or job["init"], f"{name}: noise_mask needs init")
    require(not job["snapback"] or job["reference"] or job["init"], f"{name}: missing snapback source")
    require(job["snapback"] or (job["mask"] is None and all(job[k] == v for k, v in SNAPBACK_DEFAULTS.items())),
            f"{name}: mask and Snapback controls require snapback")
    for key, maximum in (("change_threshold", 255), ("blur", 64), ("feather", 512)):
        require(type(job[key]) in (float, int) and 0 <= job[key] <= maximum, f"{name}: invalid {key}")


def load_jobs(path):
    jobs = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(jobs, list) and jobs, "expected a nonempty workload array")
    names = set()
    for i, raw in enumerate(jobs):
        require(isinstance(raw, dict) and {"name", "prompt", "seed"} <= raw.keys(),
                f"row {i} needs name, prompt and seed")
        unknown = raw.keys() - DEFAULTS.keys() - EDIT_DEFAULTS.keys() - {"name", "prompt", "seed", "sigmas"}
        require(not unknown, f"unknown options {sorted(unknown)} in row {i}")
        job = jobs[i] = DEFAULTS | EDIT_DEFAULTS | raw
        name = job["name"]
        require(isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name)
                and name not in names, f"invalid or duplicate workload name in row {i}")
        names.add(name)
        require(all(isinstance(job[k], str) for k in ("prompt", "negative", "sampler", "scheduler")),
                f"{name}: expected text")
        if isinstance(job["seed"], str) and re.fullmatch(r"[0-9]{1,20}", job["seed"]):
            job["seed"] = int(job["seed"])
        require(all(type(job[k]) is int for k in ("seed", "width", "height", "steps"))
                and 0 <= job["seed"] < 2**64 and 1 <= job["steps"] <= 200, f"{name}: seed or steps")
        w, h = job["width"], job["height"]
        require(all(256 <= n <= 8192 and n % 16 == 0 for n in (w, h))
                and max(w, h) <= 6 * min(w, h) and w * h <= 2048**2, f"{name}: image dimensions")
        for key, lo, hi in (("mu", -10, 10), ("std", .1, 5), ("alpha", 0, 2),
                            ("denoise", 0, 1), ("cfg", 0, 100)):
            require(type(job[key]) in (int, float) and lo <= job[key] <= hi, f"{name}: invalid {key}")
        require(job["denoise"] > 0 and job["steps"] / job["denoise"] < 10001, f"{name}: invalid denoise")
        if job["scheduler"] == "custom":
            job["sigmas"] = custom_sigmas(job)
            job["steps"] = len(job["sigmas"]) - 1
        else:
            require("sigmas" not in raw, f"{name}: sigmas require the custom scheduler")
        require(not job["negative"] or needs_negative(job["cfg"], job["sampler"]),
                f"{name}: negative prompt requires CFG++ or cfg != 1")
        require(isinstance(job["reference"], list), f"{name}: reference must be an array")
        require(job["snapback"] or not raw.keys() & SNAPBACK_DEFAULTS.keys(),
                f"{name}: Snapback controls require snapback")
        validate_edit(job)
        for image in image_paths(job):
            require(isinstance(image, str) and image and not Path(image).is_absolute()
                    and (path.parent / image).is_file(), f"{name}: expected an image relative to the jobs file")
    return jobs


def graph(job, files):
    """Build only the supported node graph. Insertion order is execution order."""
    job = EDIT_DEFAULTS | job
    workflow = {}
    masks = {}

    def add(kind, **inputs):
        key = str(len(workflow) + 1)
        workflow[key] = dict(class_type=kind, inputs=inputs)
        return [key, 0]

    def mask(path):
        if path not in masks:
            masks[path] = add("LoadImageMask", image=path, channel=job["mask_channel"])
        return masks[path]

    clip = add("CLIPLoader", clip_name=files["encoder"].name, type="ideogram4", device="default")
    positive = add("CLIPTextEncode", clip=clip, text=job["prompt"])
    negative = None
    if needs_negative(job["cfg"], job["sampler"]):
        negative = add("CLIPTextEncode", clip=clip, text=job["negative"])
    model = add("UNETLoader", unet_name=files["dit"].name, weight_dtype="default")
    vae = None
    images, encoded = {}, {}
    if job["reference"] or job["init"]:
        vae = add("VAELoader", vae_name=files["vae"].name)
        for path in job["reference"] + ([job["init"]] if job["init"] else []):
            if path not in encoded:
                images[path] = add("LoadImage", image=path)
                encoded[path] = add("VAEEncode", vae=vae, pixels=images[path])
        for path in job["reference"]:
            positive = add("ReferenceLatent", conditioning=positive, latent=encoded[path])
            if negative is not None:
                negative = add("ReferenceLatent", conditioning=negative, latent=encoded[path])
    if negative is None:
        guider = add("BasicGuider", model=model, conditioning=positive)
    else:
        guider = add("CFGGuider", model=model, positive=positive, negative=negative, cfg=job["cfg"])
    dims = dict(width=job["width"], height=job["height"])
    latent = encoded[job["init"]] if job["init"] else add("EmptyFlux2LatentImage", **dims, batch_size=1)
    if job["noise_mask"]:
        latent = add("SetLatentNoiseMask", samples=latent, mask=mask(job["noise_mask"]))
    noise = add("RandomNoise", noise_seed=job["seed"])
    sampler = add("KSamplerSelect", sampler_name=job["sampler"])
    steps = job["steps"]
    if job["scheduler"] == "ideogram4":
        total = int(steps / job["denoise"])
        sigmas = add("Ideogram4Scheduler", steps=total, **dims, mu=job["mu"], std=job["std"], alpha=job["alpha"])
        if total != steps:
            sigmas = [add("SplitSigmas", sigmas=sigmas, step=total-steps)[0], 1]
    elif job["scheduler"] == "custom":
        # ManualSigmas reads decimal numerals with a regex, without exponents.
        values = ", ".join(format(Decimal(str(s)), "f") for s in custom_sigmas(job))
        sigmas = add("ManualSigmas", sigmas=values)
    else:
        sigmas = add("BasicScheduler", model=model, scheduler=job["scheduler"], steps=steps, denoise=job["denoise"])
    samples = add("SamplerCustomAdvanced", noise=noise, guider=guider, sampler=sampler,
                  sigmas=sigmas, latent_image=latent)
    if vae is None:
        vae = add("VAELoader", vae_name=files["vae"].name)
    pixels = add("VAEDecode", samples=samples, vae=vae)
    if job["snapback"]:
        reference = images[job["reference"][0] if job["reference"] else job["init"]]
        controls = {key: job[key] for key in SNAPBACK_DEFAULTS}
        if job["mask"]:
            controls["mask"] = mask(job["mask"])
        pixels = add("Ideogram46Snapback", image=pixels, reference=reference, **controls)
    add("SaveImage", images=pixels, filename_prefix="render")
    return workflow


def setup_nodes(comfy, files, jobs, jobs_dir, report):
    methods = ref.setup(comfy, False, files, report)
    import comfy.samplers as samplers
    from comfy_extras import nodes_custom_sampler as custom, nodes_edit_model, nodes_ideogram4
    import folder_paths
    import nodes

    inputs = {}
    for job in jobs:
        require(job["sampler"] in samplers.SAMPLER_NAMES, f"unsupported Comfy sampler {job['sampler']}")
        require(job["scheduler"] in ("ideogram4", "custom") or job["scheduler"] in samplers.SCHEDULER_NAMES,
                f"unsupported Comfy scheduler {job['scheduler']}")
        for image in image_paths(job):
            inputs[image] = (jobs_dir / image).resolve()
    # LoadImage resolves paths inside its configured input directory. Keep
    # paths relative to the job file even when an image is in a sibling folder.
    root = Path(os.path.commonpath([jobs_dir, *(p.parent for p in inputs.values())]))
    folder_paths.set_input_directory(str(root))
    for image, file in inputs.items():
        relative = str(file.relative_to(root))
        require(Path(folder_paths.get_annotated_filepath(relative)) == file, f"wrong LoadImage path for {image}")
    report["input_image_sha256"] = {image: ref.sha256(file) for image, file in inputs.items()}

    def load_image(image):
        return nodes.LoadImage().load_image(image=str(inputs[image].relative_to(root)))

    def load_mask(image, channel):
        result = nodes.LoadImageMask().load_image_mask(image=str(inputs[image].relative_to(root)), channel=channel)
        require(result[0].ndim == 3 and result[0].shape[0] == 1, "expected a single mask image")
        return result

    methods.update(CFGGuider=custom.CFGGuider.execute, BasicScheduler=custom.BasicScheduler.execute,
                   SplitSigmas=custom.SplitSigmas.execute, LoadImage=load_image, VAEEncode=nodes.VAEEncode().encode,
                   ManualSigmas=custom.ManualSigmas.execute, LoadImageMask=load_mask,
                   SetLatentNoiseMask=nodes.SetLatentNoiseMask().set_mask,
                   ReferenceLatent=nodes_edit_model.ReferenceLatent.execute,
                   Ideogram46Snapback=nodes_ideogram4.Ideogram46Snapback.execute)
    return methods


def run_case(out, methods, job, workflow, cache):
    import torch
    from PIL import Image
    from comfy.latent_formats import Ideogram46
    from comfy.ldm.modules.attention import optimized_attention_masked

    values, durations, placements = {}, {}, {}
    sigmas, evaluations, draws = [], [], []
    prompts, cached = [], []
    width, height = job["width"], job["height"]
    methods["SaveImage"].__self__.output_dir = str(out)

    def place(key, tensor):
        require(tensor.device.type == "xpu", f"{key} fell back to {tensor.device}")
        placements[key] = dict(device=str(tensor.device), dtype=str(tensor.dtype))

    def capture_ids(args, output):
        (row,) = output["qwen3vl_8b"]
        require(1 <= len(row) <= 2048 and all(type(i) is int and w == 1 for i, w in row),
                "unexpected prompt length or token weighting")
        prompts.append([i for i, _ in row])

    def step(module, args, output):
        place("dit", output)
        require(output.dtype == torch.bfloat16, "expected BF16 DiT arithmetic")

    def decoding(module, args, output):
        place("decoder", output)
        require(tuple(output.shape) == (1, 3, height, width), "unexpected decoder geometry or tiling fallback")

    torch.xpu.synchronize()
    torch.xpu.reset_peak_memory_stats()
    start = time.perf_counter()
    for key, node in workflow.items():
        kind = node["class_type"]
        args = {k: values[v[0]][v[1]] if isinstance(v, list) else v for k, v in node["inputs"].items()}
        loader = kind in ("CLIPLoader", "UNETLoader", "VAELoader")
        if loader and kind in cache:
            values[key] = cache[kind]
            continue
        if kind == "CLIPTextEncode":
            slot = "negative" if prompts else "positive"
            hit = slot in cache and cache[slot][0] == args["text"]
            cached.append(hit)
            if hit:
                _, ids, values[key] = cache[slot]
                prompts.append(ids)
                continue
        with ExitStack() as stack:
            if kind == "CLIPTextEncode":
                clip = args["clip"]
                attention = clip.cond_stage_model.qwen3vl_8b.transformer.model.layers[0].self_attn
                hook = attention.register_forward_pre_hook(
                    lambda m, a, kw: place("encoder", kw["hidden_states"]), with_kwargs=True)
                stack.callback(hook.remove)
                ref.observe(stack, clip, "tokenize", capture_ids)
            elif kind == "VAEEncode":
                require(args["pixels"].shape[0] == 1, "only single images are supported")
                encoder = args["vae"].first_stage_model.encoder
                stack.callback(encoder.register_forward_hook(lambda m, a, y: place("image_encoder", y)).remove)
            elif kind == "SamplerCustomAdvanced":
                model = cache["UNETLoader"][0].model
                dit = model.diffusion_model
                require(isinstance(model.latent_format, Ideogram46) and len(dit.layers) == 34
                        and dit.ref_latent_proj is not None, "wrong DiT or latent format")
                require(all((layer.attention.comfy_attention.method or optimized_attention_masked.__name__)
                            == "attention_pytorch" for layer in dit.layers), "unexpected attention backend")
                require(args["latent_image"]["samples"].shape == (1, 128, height // 16, width // 16),
                        "latent shape does not match job dimensions")
                sigmas = args["sigmas"].tolist()
                require(len(sigmas) == job["steps"] + 1 and sigmas[-1] == 0
                        and all(math.isfinite(a) and a > b for a, b in zip(sigmas, sigmas[1:])), "bad sigma grid")
                if job["scheduler"] == "custom":
                    require(sigmas == job["sigmas"], "ManualSigmas changed the requested FP32 grid")
                ref.observe(stack, args["noise"], "generate_noise", lambda a, y: draws.append(y.detach().clone()))
                ref.observe(stack, model.model_sampling, "calculate_input",
                            lambda a, y: evaluations.append(a[0].detach().flatten()[0].clone()))
                stack.callback(dit.layers[0].register_forward_hook(step).remove)
            elif kind == "VAEDecode":
                stack.callback(args["vae"].first_stage_model.decoder.register_forward_hook(decoding).remove)
            elif kind == "SaveImage":
                saved_shape = tuple(args["images"].shape)
            begin = time.perf_counter()
            values[key] = methods[kind](**args)
            torch.xpu.synchronize()
            durations[kind] = durations.get(kind, 0.) + (time.perf_counter() - begin)
        if loader:
            cache[kind] = values[key]
        elif kind == "CLIPTextEncode":
            require(len(prompts) == len(cached) and "encoder" in placements
                    and values[key][0][0][0].shape == (1, len(prompts[-1]), 53248), "invalid conditioning")
            cache[slot] = args["text"], prompts[-1], values[key]
        elif kind == "SaveImage":
            elapsed = time.perf_counter() - start
            (info,) = values[key]["ui"]["images"]
    require(evaluations and len(draws) == 1 and "dit" in placements and "decoder" in placements,
            "incomplete sampling or decode")
    draw = draws[0].cpu().contiguous()
    require(draw.dtype == torch.float32 and draw.shape == (1, 128, height // 16, width // 16), "noise shape or dtype")
    png = out / info["filename"]
    with Image.open(png) as image:
        require(saved_shape == (1, image.height, image.width, 3) and image.mode == "RGB", "unexpected PNG format")
        require(any(a != b for a, b in image.getextrema()), "constant output")
        rgb_hash = hashlib.sha256(image.tobytes()).hexdigest()
    return dict(job, png=str(png.relative_to(out.parent)), through_png_s=elapsed, node_s=durations,
                placements=placements, conditioning_reused=cached[0], token_ids=prompts[0],
                negative_token_ids=prompts[1] if len(prompts) > 1 else None, sigmas=sigmas,
                eval_sigmas=torch.stack(evaluations).cpu().tolist(), denoiser_calls=len(evaluations),
                noise_sha256=hashlib.sha256(draw.numpy()).hexdigest(), rgb_sha256=rgb_hash, png_sha256=ref.sha256(png),
                peak_xpu_allocated=torch.xpu.max_memory_allocated(), peak_xpu_reserved=torch.xpu.max_memory_reserved(),
                process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", required=True, type=Path)
    parser.add_argument("--comfy", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--planner", type=Path, default=Path("build/xe-imagegen"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    jobs = load_jobs(args.jobs)
    comfy = args.comfy.resolve()
    report = dict(complete=False, mode="suite", keep_models=True, comfy_revision=ref.source_check(comfy),
                  model_revision=ref.MODEL_REVISION, manifest_sha256=ref.sha256(args.manifest),
                  jobs_sha256=ref.sha256(args.jobs), suite_sha256=ref.sha256(Path(__file__)), results=[])
    files, report["precision"], report["components"] = ref.manifest_check(args.manifest, args.planner)
    root = ref.new_output(args.out)
    try:
        methods = setup_nodes(comfy, files, jobs, args.jobs.resolve().parent, report)
        import torch
        cache = {}
        with torch.inference_mode():
            for i, job in enumerate(jobs):
                out = root / f"{i:02d}-{job['name']}"
                out.mkdir()
                workflow = graph(job, files)
                ref.write_json(out / "graph.json", workflow)
                result = run_case(out, methods, job, workflow, cache)
                ref.write_json(out / "result.json", result)
                report["results"].append(result)
                ref.write_json(root / "report.json", report)
                print(f"{job['name']} {result['through_png_s']:.3f}s {result['png']}", flush=True)
        report["complete"] = True
    except BaseException as exc:
        report["error"] = str(exc)
        raise
    finally:
        ref.write_json(root / "report.json", report)


if __name__ == "__main__":
    main()
