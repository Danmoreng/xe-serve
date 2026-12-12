#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Verify matched runs and write a local image comparison, using the reference Python."""
from __future__ import annotations

import argparse
import base64
import hashlib
import itertools
from html import escape
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
from urllib.parse import quote

import comfy_reference as ref
from comfy_reference import require
import comfy_suite
from gallery import MODE_LABELS, render_mode


SIGMA_TOLERANCE = 2e-6
EDIT_THRESHOLD = 15
EXACT_FIELDS = ("name", "prompt", "seed", "width", "height", "steps", "sampler", "scheduler",
                "token_ids", "noise_sha256", "negative", "reference", "init", "snapback",
                "noise_mask", "mask", "mask_channel", "shade_match")


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def valid_hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def same_grid(a, b):
    return len(a) == len(b) and all(abs(x-y) <= SIGMA_TOLERANCE for x, y in zip(a, b))


def valid_start(grid, calls, name):
    if abs(calls[0]-grid[0]) <= SIGMA_TOLERANCE:
        return True
    # Some flow solvers clip 1 before taking log SNR. Still require the
    # two measured evaluation streams to agree in same_evaluations.
    log_time = {"dpmpp_sde", "dpmpp_2m_sde", "dpmpp_2m_sde_heun", "dpmpp_3m_sde",
                "seeds_2", "seeds_3", "exp_heun_2_x0", "exp_heun_2_x0_sde", "er_sde",
                "sa_solver", "sa_solver_pece"}
    return (grid[0] == 1 and name.removesuffix("_gpu") in log_time
            and abs(calls[0]-.9999) <= SIGMA_TOLERANCE)


def same_evaluations(native, comfy, cfg, sampler=""):
    # Native reports one sigma per solver evaluation. Comfy observes each
    # forward call, so the two branches can be batched or run separately.
    # Heun repeats interior knots naturally, even without CFG. Never deduplicate
    # a grid indiscriminately or missing corrector calls could go unnoticed.
    if len(native) == len(comfy):
        return same_grid(native, comfy)
    return (comfy_suite.needs_negative(cfg, sampler)
            and same_grid([s for s in native for _ in range(2)], comfy))


def denoiser_calls(native, comfy):
    branches = 2 if comfy_suite.needs_negative(native["cfg"], native["sampler"]) else 1
    if native.get("unit_cfg_fallback", False):
        require(native["sampler"] == "cfgpp_ud10_ab" and native["cfg"] == 1,
                "unexpected unit CFG fallback")
        branches = 1
    expected = (branches * len(native["eval_sigmas"]), len(comfy["eval_sigmas"]))
    for row, count in zip((native, comfy), expected):
        actual = row.get("denoiser_calls", count)
        require(type(actual) is int and actual == count, f"{row['name']}: inconsistent denoiser_calls")
    return expected


def match(native, comfy):
    require(native["complete"] is True and comfy["complete"] is True, "incomplete run")
    require(native["mode"] == "generate" and comfy["mode"] == "suite", "expected generate and suite reports")
    require(comfy["comfy_revision"] == ref.REVISION and comfy["model_revision"] == ref.MODEL_REVISION
            and comfy["keep_models"] is True, "unexpected ComfyUI revision or model retention")
    for key in ("manifest_sha256", "jobs_sha256"):
        require(valid_hash(native[key]) and native[key] == comfy[key], f"mismatched {key}")
    require(native["results"] and len(native["results"]) == len(comfy["results"]), "missing workload rows")
    mode = render_mode(native)
    if "input_image_sha256" in native:
        require(native["input_image_sha256"] == comfy.get("input_image_sha256", {}),
                "different input images across backends")
    seen = set()
    for i, (n, c) in enumerate(zip(native["results"], comfy["results"])):
        n, c = comfy_suite.EDIT_DEFAULTS | n, comfy_suite.EDIT_DEFAULTS | c
        name = n["name"]
        require(isinstance(name, str) and name and name not in seen, "empty or duplicate name")
        seen.add(name)
        for key in EXACT_FIELDS:
            require(n[key] == c[key], f"{name}: mismatched {key} or workload order")
        for row in (n, c):
            comfy_suite.validate_edit(row)
        for key in ("change_threshold", "blur", "feather"):
            require(comfy_suite.f32(n[key]) == comfy_suite.f32(c[key]), f"{name}: mismatched {key}")
        if c["mask"] is not None or c["noise_mask"] is not None:
            for path in comfy_suite.image_paths(c):
                require(isinstance(path, str) and path and not Path(path).is_absolute()
                        and valid_hash(native.get("input_image_sha256", {}).get(path)),
                        f"{name}: missing input digest for {path}")
        for key in ("cfg", "denoise", "mu", "std", "alpha"):
            if key in n or key in ("cfg", "denoise"):
                require(number(n[key]) and number(c[key]) and abs(n[key] - c[key]) <= 1e-6, f"{name}: {key}")
        negative = comfy_suite.needs_negative(c["cfg"], c["sampler"])
        for row in (n, c):
            require(type(row["seed"]) is int and 0 <= row["seed"] < 2**64, f"{name}: invalid seed")
            require(type(row["conditioning_reused"]) is bool
                    and (not row["conditioning_reused"] or i > 0),
                    f"{name}: invalid conditioning cache")
            require(number(row["through_png_s"]) and row["through_png_s"] > 0, f"{name}: invalid timing")
            require(valid_hash(row["noise_sha256"]) and valid_hash(row["rgb_sha256"]), f"{name}: invalid digest")
            require(type(row["steps"]) is int and 1 <= row["steps"] <= 200, f"{name}: invalid step count")
            require(all(type(row[k]) is int and 256 <= row[k] <= 8192 and row[k] % 16 == 0
                        for k in ("width", "height")), f"{name}: invalid dimensions")
            grid, calls = row["sigmas"], row["eval_sigmas"]
            require(len(grid) == row["steps"] + 1 and grid[-1] == 0 and all(map(number, grid))
                    and all(a > b for a, b in zip(grid, grid[1:])), f"{name}: invalid sigma grid")
            require(calls and all(number(x) and x > 0 for x in calls)
                    and valid_start(grid, calls, row["sampler"]), f"{name}: invalid evaluations")
            for key in ["token_ids"] + (["negative_token_ids"] if negative else []):
                ids = row.get(key)
                require(isinstance(ids, list) and 1 <= len(ids) <= 2048
                        and all(type(x) is int and 0 <= x < 151936 for x in ids), f"{name}: invalid {key}")
                require(ids == c[key], f"{name}: mismatched {key}")
        require(same_grid(n["sigmas"], c["sigmas"]), f"{name}: mismatched sigma grid")
        if c["scheduler"] == "custom":
            require(comfy_suite.custom_sigmas(n) == comfy_suite.custom_sigmas(c),
                    f"{name}: mismatched custom FP32 sigma grid")
        require(same_evaluations(n["eval_sigmas"], c["eval_sigmas"], c["cfg"], c["sampler"]),
                f"{name}: mismatched denoiser evaluations")
        denoiser_calls(n, c)
    return mode


def png(root, row):
    import numpy as np
    from PIL import Image

    key = Path(row["png"])
    path = (root / key).resolve()
    require(not key.is_absolute() and path.is_relative_to(root), f"{row['name']}: PNG outside run")
    if "png_sha256" in row:
        require(ref.sha256(path) == row["png_sha256"], f"{row['name']}: changed PNG")
    with Image.open(path) as image:
        require(image.format == "PNG" and image.mode == "RGB" and image.n_frames == 1, "expected single RGB PNG")
        w, h = row["width"], row["height"]
        require(image.size == (w, h) or (row["snapback"] and (image.width//32*32, image.height//32*32) == (w, h)),
                f"{row['name']}: unexpected PNG dimensions")
        require(any(a != b for a, b in image.getextrema()), f"{row['name']}: constant output")
        rgb = np.asarray(image)
    require(hashlib.sha256(rgb).hexdigest() == row["rgb_sha256"], f"{row['name']}: changed RGB bytes")
    return path, rgb


def ssim(left, right):
    """Mean over RGB channels, 11x11 Gaussian window, sigma 1.5, valid centers."""
    import numpy as np
    from scipy.ndimage import gaussian_filter

    c1, c2 = (255 * .01)**2, (255 * .03)**2

    def mean(x):
        return gaussian_filter(x, sigma=1.5, radius=5)[5:-5, 5:-5]

    require(min(left.shape[:2]) >= 11, "need 11 pixels per axis for SSIM")
    scores = []
    for channel in range(3):
        a, b = (rgb[:, :, channel].astype(np.float64) for rgb in (left, right))
        ma, mb = mean(a), mean(b)
        var_sum = mean(a*a) - ma*ma + mean(b*b) - mb*mb
        cov = mean(a*b) - ma*mb
        scores.append(float(((2*ma*mb+c1) * (2*cov+c2) / ((ma*ma+mb*mb+c1) * (var_sum+c2))).mean()))
    return min(1., statistics.mean(scores))


def metrics(native, comfy):
    import numpy as np

    require(native.shape == comfy.shape, "PNG sizes differ")
    delta = np.abs(native.astype(np.int16) - comfy)
    rmse = math.sqrt(float(np.square(delta, dtype=np.float64).mean()))
    identical = int(np.count_nonzero(np.all(delta == 0, axis=2)))
    return dict(ssim=ssim(native, comfy) if rmse else 1., mae=float(delta.mean()), max_abs=int(delta.max()),
                rmse=rmse, psnr_db=20 * math.log10(255 / rmse) if rmse else None,
                identical_rgb_pixels=identical, identical_rgb_fraction=identical/(delta.shape[0]*delta.shape[1]))


def edit_stats(source, native, comfy):
    import numpy as np

    if source.shape != native.shape:
        return dict(skipped="Source and output dimensions differ")
    stats = {}
    for key, rgb in (("native", native), ("comfy", comfy)):
        delta = np.abs(rgb.astype(np.int16) - source)
        changed = delta.mean(axis=2) >= EDIT_THRESHOLD
        stats[key] = dict(changed_area=float(changed.mean()), unchanged_rgb=float(np.all(delta == 0, axis=2).mean()))
    # ComfyUI's change map supplies the same region for both error summaries.
    error = np.abs(native.astype(np.int16) - comfy)
    for key, region in (("changed_mae", changed), ("remaining_mae", ~changed)):
        stats[key] = float(error[region].mean()) if region.any() else None
    return stats


def timing(rows):
    a = sum(r["native_s"] for r in rows)
    b = sum(r["comfy_s"] for r in rows)
    return dict(count=len(rows), native_s=a, comfy_s=b, speedup=b/a, reduction_pct=100*(1-a/b),
                median_pair_speedup=statistics.median(r["speedup"] for r in rows),
                native_faster=sum(r["native_s"] < r["comfy_s"] for r in rows))


def embedded_png(rgb):
    """Encode only verified RGB samples. Never carry workflow, EXIF or other file metadata."""
    import numpy as np
    from PIL import Image

    data = BytesIO()
    Image.fromarray(rgb).save(data, format="PNG", compress_level=3)
    with Image.open(data) as decoded:
        require(decoded.mode == "RGB" and np.array_equal(np.asarray(decoded), rgb),
                "embedded PNG does not match the measured pixels")
    return "data:image/png;base64," + base64.b64encode(data.getbuffer()).decode("ascii")


def warm_repeats(roots, runs, pairs, trials):
    """Skip one cold row. Compare every within-engine pair for each interleaved case."""
    require(2 <= trials <= 10 and len(pairs) > 1 and (len(pairs)-1) % trials == 0,
            "expected one cold row and 2..10 complete warm trials")
    stride = (len(pairs)-1)//trials
    fields = (*EXACT_FIELDS[1:], "negative_token_ids", "sigmas", "eval_sigmas", "cfg", "denoise",
              "change_threshold", "blur", "feather", "mu", "std", "alpha", "eta", "s_noise", "encoder_mode")
    result = []
    for i in range(1, stride+1):
        samples = pairs[i::stride]
        group = dict(names=[r["name"] for r in samples],
                     median_ssim=statistics.median(r["ssim"] for r in samples),
                     median_mae=statistics.median(r["mae"] for r in samples))
        for side, root, run in zip(("native", "comfy"), roots, runs):
            rows = run["results"][i::stride]
            for row in rows[1:]:
                for key in fields:
                    require(row.get(key) == rows[0].get(key), f"{row['name']}: {key} changed across trials")
            times = [r["through_png_s"] for r in rows]
            # Reopen the verified PNGs one pair at a time to bound memory.
            comparisons = []
            for a, b in itertools.combinations(rows, 2):
                comparisons.append(dict(left=a["name"], right=b["name"],
                                        **metrics(png(root, a)[1], png(root, b)[1])))
            group[side] = dict(median_s=statistics.median(times), min_s=min(times), max_s=max(times),
                               unique_rgb=len({r["rgb_sha256"] for r in rows}),
                               median_ssim=statistics.median(r["ssim"] for r in comparisons),
                               median_mae=statistics.median(r["mae"] for r in comparisons),
                               comparisons=comparisons)
        group["reduction_pct"] = 100*(1-group["native"]["median_s"]/group["comfy"]["median_s"])
        result.append(group)
    return result


def compare(native, comfy, out, jobs=None, *, embedded=None, repeats=None):
    n, c = [json.loads((root / "report.json").read_text(encoding="utf-8")) for root in (native, comfy)]
    mode = match(n, c)
    if jobs:
        require(ref.sha256(jobs) == c["jobs_sha256"], "jobs file differs from the measured workload")
        inputs = comfy_suite.load_jobs(jobs)
        require(len(inputs) == len(c["results"]), "workload row count changed")
        for original, row in zip(inputs, c["results"]):
            row = comfy_suite.EDIT_DEFAULTS | row
            require(all(row[k] == v for k, v in original.items()), f"{row['name']}: workload fields changed")

    pairs = []
    for i, (nr, cr) in enumerate(zip(n["results"], c["results"])):
        cr = comfy_suite.EDIT_DEFAULTS | cr
        npng, a = png(native, nr)
        cpng, b = png(comfy, cr)
        nt, ct = nr["through_png_s"], cr["through_png_s"]
        native_calls, comfy_calls = denoiser_calls(nr, cr)
        pair = {k: cr[k] for k in ("name", "prompt", "seed", *comfy_suite.DEFAULTS, *comfy_suite.EDIT_DEFAULTS)}
        if cr["scheduler"] == "custom":
            pair["sigmas"] = cr["sigmas"]
        pair.update(native_png=os.path.relpath(npng, out), comfy_png=os.path.relpath(cpng, out),
                    encoder_mode=nr.get("encoder_mode", "unspecified"), render_mode=mode,
                    qkv_int8=nr.get("qkv_int8", False), ffn_int8=nr.get("ffn_int8", False),
                    native_rgb_sha256=nr["rgb_sha256"], comfy_rgb_sha256=cr["rgb_sha256"],
                    native_s=nt, comfy_s=ct, speedup=ct/nt, reduction_pct=100*(1-nt/ct),
                    native_reused=nr["conditioning_reused"], comfy_reused=cr["conditioning_reused"],
                    text_rows=len(cr["token_ids"]),
                    noise_sha256=cr["noise_sha256"], output_size=[a.shape[1], a.shape[0]],
                    solver_evaluations=len(nr["eval_sigmas"]),
                    native_evaluations=native_calls, comfy_evaluations=comfy_calls,
                    **metrics(a, b))
        if embedded is not None:
            embedded[i, "native"] = embedded_png(a)
            embedded[i, "comfy"] = embedded_png(b)
        if jobs and (cr["reference"] or cr["init"]):
            import numpy as np
            from PIL import Image, ImageOps

            key = cr["reference"][0] if cr["reference"] else cr["init"]
            source = (jobs.parent / key).resolve()
            data = source.read_bytes()
            require(hashlib.sha256(data).hexdigest() == c["input_image_sha256"][key],
                    f"{key}: changed reference image")
            for image in set(comfy_suite.image_paths(cr)) - {key}:
                require(ref.sha256(jobs.parent / image) == c["input_image_sha256"][image],
                        f"{image}: changed reference image")
            with Image.open(BytesIO(data)) as image:
                base = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
            pair["edit"] = dict(source=os.path.relpath(source, out), **edit_stats(base, a, b))
            if embedded is not None:
                embedded[i, "source"] = embedded_png(base)
        pairs.append(pair)
    timings = dict(all=timing(pairs), cold=timing(pairs[:1]))
    for key, group in (("warm", pairs[1:]), ("both_reused", [p for p in pairs if p["comfy_reused"] and p["native_reused"]]),
                       ("both_encoded_warm", [p for p in pairs[1:] if not p["comfy_reused"] and not p["native_reused"]]),
                       ("cache_differs", [p for p in pairs if p["comfy_reused"] != p["native_reused"]])):
        if group:
            timings[key] = timing(group)
    extra = {}
    if repeats is not None:
        extra["repeats"] = warm_repeats((native, comfy), (n, c), pairs, repeats)
    return dict(**extra, complete=True, render_mode=mode,
                manifest_sha256=n["manifest_sha256"], jobs_sha256=n["jobs_sha256"],
                comfy_revision=c["comfy_revision"], native_report_sha256=ref.sha256(native/"report.json"),
                comfy_report_sha256=ref.sha256(comfy/"report.json"), sigma_tolerance=SIGMA_TOLERANCE,
                edit_threshold_rgb8=EDIT_THRESHOLD, timings=timings,
                median_ssim=statistics.median(p["ssim"] for p in pairs),
                median_mae=statistics.median(p["mae"] for p in pairs), results=pairs)


def link(path):
    return escape(quote(path))


def card(i, p, embedded=None):
    def src(side):
        if embedded is not None:
            return embedded[i, side]
        return link(p["edit"]["source"] if side == "source" else p[f"{side}_png"])

    def target(side):
        if embedded is None:
            return f'href="{src(side)}"'
        # Share the <img> data URL with the download link instead of writing it twice.
        return f'href="#pair{i}-{side}" data-save="pair-{i+1:02d}-{side}.png" title="Save RGB image"'

    def image(side, label):
        return (f'<div class="{side}"><img id="pair{i}-{side}" src="{src(side)}" alt="{label} · {escape(p["name"])}" '
                f'width="{p["output_size"][0]}" height="{p["output_size"][1]}" loading="lazy">'
                f'<b>{label}</b></div>')

    arrow = "↓" if embedded is not None else "↗"
    edit = ""
    if "edit" in p:
        stats = p["edit"]
        edit = (f'<aside><a {target("source")}><img id="pair{i}-source" src="{src("source")}" '
                f'alt="Source image" loading="lazy"></a><div>')
        if "skipped" in stats:
            edit += escape(stats["skipped"])
        else:
            edit += "<small>Compared with the source<br>Changed area · RGB preserved</small>"
            for side, label in (("native", "Native"), ("comfy", "ComfyUI")):
                v = stats[side]
                edit += f'<div>{label} &nbsp; {v["changed_area"]:.1%} · {v["unchanged_rgb"]:.1%}</div>'
        edit += "</div></aside>"
    negative = f'<p class="negative">Negative prompt<br>{escape(p["negative"])}</p>' if p["negative"] else ""
    details = []
    if p.get("noise_mask"):
        details.append(f'Noise mask · {escape(p["mask_channel"])}')
    if p.get("mask"):
        details.append(f'Snapback mask · {escape(p["mask_channel"])}')
    if p["snapback"]:
        edit_options = comfy_suite.EDIT_DEFAULTS | p
        details.append(f'Threshold {edit_options["change_threshold"]:g} · Blur {edit_options["blur"]:g}'
                       f' · Feather {edit_options["feather"]:g} · Shade match {"on" if edit_options["shade_match"] else "off"}')
    settings = "".join("<br>" + line for line in details)
    psnr = f'{p["psnr_db"]:.2f} dB' if p["psnr_db"] is not None else "∞"
    change = abs(p["reduction_pct"])
    difference = ("Same elapsed time" if change < .05 else
                  f'{change:.1f}% {"less" if p["reduction_pct"] > 0 else "more"} time with native')
    cache = "Cold start" if not i else "Reused conditioning" if p["native_reused"] else "New conditioning"
    if p["comfy_reused"] != p["native_reused"]:
        cache = ("ComfyUI" if p["comfy_reused"] else "Native") + " alone reused conditioning"
    fraction = p["identical_rgb_fraction"]
    percent = ("&lt;0.01%" if 0 < fraction < .0001 else "&gt;99.99%" if .9999 < fraction < 1
               else f"{fraction:.2%}")
    return f"""
    <article id="pair{i}">
      <div class="frame" style="--cut:50%">
        {image("native", "Native")}{image("comfy", "ComfyUI")}
        <input aria-label="Reveal native result for {escape(p['name'])}" type="range" min="0" max="100" value="50">
      </div>
      <section>
        <small>{i+1:02d} / {cache} {"· Snapback" if p["snapback"] else ""}</small>
        <h2>{escape(p["name"])}</h2>
        <p>{escape(p["prompt"])}</p>{negative}
        <p class="spec">{p["width"]} × {p["height"]} &nbsp; · &nbsp; Seed {p["seed"]}<br>
        {escape(p["sampler"])} / {escape(p["scheduler"])} &nbsp; · &nbsp; {p["steps"]} steps<br>
        CFG {p["cfg"]:g} &nbsp; · &nbsp; Denoise {p["denoise"]:g} &nbsp; · &nbsp; {p["text_rows"]} tokens<br>
        Denoiser calls · Native {p["native_evaluations"]} · ComfyUI {p["comfy_evaluations"]}{settings}</p>
        <div class="times">
          <a {target("native")}>Native {arrow}<strong>{p["native_s"]:.2f} s</strong></a>
          <a {target("comfy")}>ComfyUI {arrow}<strong>{p["comfy_s"]:.2f} s</strong></a>
        </div>
        <p class="difference">{difference}</p>
        <dl><dt>SSIM</dt><dd>{p["ssim"]:.4f}</dd><dt>MAE</dt><dd>{p["mae"]:.2f}</dd>
        <dt>PSNR</dt><dd>{psnr}</dd></dl>
        <p class="spec">Identical RGB pixels · Native vs ComfyUI<br>{p["identical_rgb_pixels"]:,} of {math.prod(p["output_size"]):,} ({percent})</p>{edit}
      </section>
    </article>"""


STYLE = """
*{box-sizing:border-box}
:root{color-scheme:dark;--base:#111516;--line:#354144;--pale:#a9b8ba;--mint:#92e7cb;--peach:#ffbf98}
body{margin:auto;padding:0 clamp(16px,4vw,70px) 28px;background:var(--base);color:#f5f4ee;
     font:16px/1.53 system-ui,sans-serif;font-variant-numeric:tabular-nums;max-width:1700px}
header{padding:42px 0 20px}
small,.spec,dt,footer{color:var(--pale);font:13px/1.65 ui-monospace,monospace}
small{text-transform:uppercase;letter-spacing:.07em}
h1,h2{line-height:1.13;letter-spacing:-.043em;font-weight:580;margin:8px 0 16px}
h1{font-size:clamp(35px,5vw,76px)}
h2{font-size:clamp(25px,3vw,40px);overflow-wrap:anywhere}
a{color:inherit;text-underline-offset:4px}
.summary,.times,nav,aside{display:flex;align-items:center;gap:18px}
.summary,.times{flex-wrap:wrap}
.summary{gap:16px 5vw;margin:25px 0 6px}
.summary div{font-size:14px;color:var(--pale)}
strong{display:block;color:white;font-size:clamp(20px,2.1vw,34px);line-height:1.25;font-weight:600;letter-spacing:-.035em}
nav{position:sticky;top:0;z-index:3;background:var(--base);padding:10px 0;border-block:1px solid var(--line)}
nav div{display:flex;gap:5px;overflow:auto;scrollbar-width:thin}
button,nav div a{color:white;white-space:nowrap;cursor:pointer;background:#243034;border:1px solid var(--line);
                  font:inherit;font-size:14px;padding:8px 12px;border-radius:20px;text-decoration:none}
button{color:#10221f;background:var(--mint);font-weight:600;display:none}
.js button{display:block}button:hover,nav div a:hover{filter:brightness(1.2)}
article{display:grid;grid-template-columns:minmax(0,1fr) minmax(265px,26%);gap:clamp(18px,3.8vw,60px);
        padding:36px 0;align-items:center;border-bottom:1px solid var(--line);scroll-margin-top:60px}
.frame{display:grid;position:relative;grid-template-columns:repeat(2,minmax(0,1fr));gap:7px;isolation:isolate}
.frame>div{grid-row:1;position:relative}
.frame img{width:100%;height:auto;display:block}
.frame b{position:absolute;top:12px;padding:5px 12px;border-radius:20px;background:#111516ed;font-size:13px}
.native b,.times a:first-child{color:var(--mint);left:12px}
.comfy b,.times a:last-child{color:var(--peach);right:12px}
input{display:none}
.wipe .frame{grid-template-columns:1fr}
.wipe .frame>div{grid-area:1/1}
.wipe .native{clip-path:inset(0 calc(100% - var(--cut)) 0 0);z-index:1}
.wipe .comfy b{z-index:0}
.wipe input{display:block;position:absolute;inset:0;opacity:0;cursor:ew-resize;width:100%;height:100%;margin:0;z-index:2}
.wipe .frame:focus-within{outline:2px solid var(--mint);outline-offset:4px}
.wipe .frame:before,.wipe .frame:after{position:absolute;z-index:2;pointer-events:none;left:var(--cut)}
.wipe .frame:before{content:"";width:2px;top:0;bottom:0;background:white;box-shadow:0 0 5px #1118}
.wipe .frame:after{content:"◂ ▸";top:50%;transform:translate(-50%,-50%);background:#111516e8;padding:8px;
                    font-size:17px;border-radius:30px;border:2px solid white;color:white}
p{margin:12px 0;white-space:pre-wrap;overflow-wrap:anywhere}
.negative{color:var(--pale)}
.times{border-top:1px solid var(--line);padding-top:18px;margin-top:18px;gap:14%}
.times a{font-size:14px;text-decoration:none}.times a:hover{text-decoration:underline}
.difference{margin:10px 0 18px;font-size:14px}
dl{display:grid;grid-template-columns:repeat(3,1fr);margin:0;border-top:1px solid var(--line);padding-top:12px}
dt{grid-row:1}dd{grid-row:2;margin:0;font-weight:500;white-space:nowrap}
aside{margin-top:20px;font-size:14px}aside img{max-width:76px;max-height:90px;display:block}
aside small{font-size:11px;letter-spacing:0}
footer{padding-top:25px;max-width:100ch}
@media(max-width:900px){article{grid-template-columns:1fr;gap:18px;padding:22px 0}
 .times{gap:22%}header{padding-top:22px}.frame b{font-size:11px;top:6px;padding:4px 8px}nav{gap:8px}}
"""


def page_parts(report, embedded=None):
    rows = report["results"]
    all_rows = report["timings"]["all"]
    mode_label = MODE_LABELS[render_mode(report)]
    tabs = "".join(f'<a href="#pair{i}">{i+1:02d} {escape(p["name"])}</a>' for i, p in enumerate(rows))
    report_link = '<a href="report.json">Open the full report ↗</a>' if embedded is None else ""
    yield f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ideogram 4.6 · Native vs ComfyUI</title><style>{STYLE}</style></head>
<body><header><small>Intel B70 &nbsp; / &nbsp; Ideogram 4.6 Dev &nbsp; / &nbsp; {len(rows)} matched jobs · Native · {mode_label}</small>
<h1>Native vs ComfyUI</h1>
<div class="summary"><div>Native total<strong>{all_rows["native_s"]:.2f} s</strong></div>
<div>ComfyUI total<strong>{all_rows["comfy_s"]:.2f} s</strong></div>
<div>ComfyUI time / native time<strong>{all_rows["speedup"]:.2f}×</strong></div>
<div>Native faster<strong>{all_rows["native_faster"]} of {len(rows)}</strong></div>
<div>Median SSIM<strong>{report["median_ssim"]:.4f}</strong></div></div></header>
<nav aria-label="Comparison controls"><button type="button">Side by side</button><div>{tabs}</div></nav>
<main>"""
    for i, pair in enumerate(rows):
        yield card(i, pair, embedded)
    yield f"""</main>
<footer>All native modes load the same INT8 checkpoint. Quality uses BF16 projections.
Speed uses INT8 for QKV and feed-forward projections.
Times include PNG encoding and the first model load. Raw RGB8 MAE and PSNR use a range of 255.
SSIM averages RGB channels with an 11 × 11 Gaussian window (σ 1.5). These scores measure pixel similarity.
For edits, changed area counts pixels whose mean absolute channel change from the source reaches {EDIT_THRESHOLD}.
Exact matches require all three channels to agree. {report_link}</footer>
<script>
document.body.classList.add("js","wipe");
for(const link of document.querySelectorAll("a[data-save]")) {{
  link.download = link.dataset.save;
  link.href = document.getElementById(link.hash.slice(1)).src;
}}
const view = document.querySelector("button");
view.onclick = () => {{
  view.textContent = document.body.classList.toggle("wipe") ? "Side by side" : "Drag to compare";
}};
for(const input of document.querySelectorAll("input")) {{
  const draw = () => input.parentElement.style.setProperty("--cut",input.value+"%");
  input.addEventListener("input",draw);
  input.addEventListener("dblclick",() => {{input.value=50; draw()}});
  draw();
}}
</script></body></html>"""


def html(report):
    return "".join(page_parts(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "comfy", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--jobs", type=Path, help="original workload JSON for source-image comparisons")
    parser.add_argument("--standalone", action="store_true",
                        help="also save standalone.html with embedded lossless images (include --jobs for edit sources)")
    parser.add_argument("--warm-repeats", type=int,
                        help="report per-case medians and within-engine image drift for N interleaved warm trials")
    args = parser.parse_args()
    out = args.out.resolve()
    require(not out.exists(), "choose a new output directory")
    embedded = {} if args.standalone else None
    report = compare(args.native.resolve(), args.comfy.resolve(), out, args.jobs.resolve() if args.jobs else None,
                     embedded=embedded, repeats=args.warm_repeats)
    page = html(report)
    ref.new_output(out)
    ref.write_json(out / "report.json", report)
    (out / "index.html").write_text(page, encoding="utf-8")
    print(json.dumps(report["timings"], indent=2))
    print(out / "index.html")
    if args.standalone:
        with (out / "standalone.html").open("w", encoding="utf-8") as file:
            file.writelines(page_parts(report, embedded))
        print(out / "standalone.html")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError) as exc:
        sys.exit(f"Comparison refused: {exc}")
