#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Optional CPU differential test against ComfyUI, without loading checkpoints."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy", required=True, type=Path)
    parser.add_argument("--test", required=True, type=Path, help="compiled test_imagegen_sampling")
    args = parser.parse_args()
    comfy = args.comfy.resolve(strict=True)
    revision = subprocess.check_output(["git", "-C", comfy, "rev-parse", "HEAD"], text=True).strip()
    if revision != "35415aed11de69d5aee991790e29648e3dabfacd":
        raise RuntimeError("expected ComfyUI 35415ae")
    lines = subprocess.check_output([args.test.resolve(strict=True), "--dump"], text=True).splitlines()
    os.environ.update(ONEAPI_DEVICE_SELECTOR="*:cpu", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(comfy))
    sys.argv = [sys.argv[0], "--cpu", "--offline", "--disable-all-custom-nodes"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import nodes  # noqa: F401 - initialize model management in CPU mode
    import torch
    import comfy.samplers
    import comfy.k_diffusion.sampling as kd
    from comfy_extras.nodes_ideogram4 import ideogram4_sigmas

    if comfy.model_management.get_torch_device().type != "cpu":
        raise RuntimeError("CPU only")

    class Flow(comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST):
        pass

    flow = Flow(SimpleNamespace(sampling_settings={"multiplier": 1.0, "shift": 1.0}))

    class Model:
        def __init__(self):
            self.inner_model = SimpleNamespace(inner_model=SimpleNamespace(model_sampling=flow),
                                               model_patcher=SimpleNamespace(get_model_object=lambda _: flow))
            self.times, self.states = [], []

        def __call__(self, x, sigma, **kwargs):
            self.times.append(sigma.item())
            self.states.append(x.item())
            velocity = 0.5 + sigma * 0.125 - x * 0.25
            guided = flow.calculate_denoised(sigma, -velocity, x)
            negative = flow.calculate_denoised(sigma, -(.125 - x*.375 + sigma*.25), x)
            for hook in kwargs.get("model_options", {}).get("sampler_post_cfg_function", []):
                guided = hook(dict(denoised=guided, uncond_denoised=negative,
                                   cond_denoised=guided, uncond=[1]))
            return guided

    errors = {}

    def compare(field, label, actual, expected, tolerance=2e-6):
        actual = torch.as_tensor(actual, dtype=torch.float32)
        expected = torch.as_tensor(expected, dtype=torch.float32)
        try:
            torch.testing.assert_close(actual, expected, atol=tolerance, rtol=0)
        except AssertionError as error:
            raise RuntimeError(f"{field} in {label}") from error
        errors[field] = max(errors.get(field, 0), (actual-expected).abs().max().item())

    for line in lines:
        kind, *data = json.loads(line)
        if kind == "grid":
            name, steps, denoise, actual = data
            count = int(steps / denoise)
            grid = (ideogram4_sigmas(count, 1536, 768, -0.75, 1.5, 0.75) if name == "ideogram4"
                    else comfy.samplers.calculate_sigmas(flow, name, count))
            compare("schedule", name, actual, grid[-(steps+1):], 2e-7)
        elif kind == "method":
            name, eta, s_noise, grid, times, states, result = data
            kwargs = {}
            draws = iter([.125, -.3125, .25, -.4375, .625] * 8)
            stochastic = "ancestral" in name or "sde" in name or name.startswith("seeds_")
            if stochastic or name in {"lcm", "ddpm"} or name.startswith("sa_solver"):
                kwargs["noise_sampler"] = lambda s, t: torch.tensor([next(draws)], dtype=torch.float32)
                if name != "ddpm":
                    kwargs["s_noise"] = s_noise
                if stochastic and name != "er_sde":
                    kwargs["eta"] = eta
            model = Model()
            if name.startswith("uni_pc"):
                sample = getattr(comfy.samplers.uni_pc, "sample_" + name.replace("uni_pc", "unipc"))
                kwargs["extra_args"] = {}
            else:
                sample = getattr(kd, "sample_" + ("euler" if name == "ddim" else name))
            if name == "dpm_fast":
                y = sample(model, torch.tensor([.3125]), grid[-2], grid[0], len(grid)-1, disable=True)
            else:
                x = torch.tensor([.3125]).reshape(1, 1, 1, 1)
                y = sample(model, x, torch.tensor(grid, dtype=torch.float32), disable=True, **kwargs).flatten()
            compare("eval_sigmas", name, times, model.times, 2e-7)
            # For DPM++ SDE the difference of two nearly equal variances
            # at sigma=1 amplifies one-ulp differences in torch.sqrt.
            sensitive = name in {"dpmpp_sde", "dpmpp_sde_gpu"} and grid[0] == 1
            compare("model_input", name, states, model.states, 6e-5 if sensitive else 1e-5)
            compare("final_latent", name, [result], y, 1e-5)
        elif kind == "adaptive":
            stiffness, times, actual = data

            class Adaptive(Model):
                def __call__(self, x, sigma, **_):
                    self.times.append(sigma.item())
                    return flow.calculate_denoised(sigma, -(.5 + sigma*.125 - x*stiffness), x)

            model = Adaptive()
            y = kd.sample_dpm_adaptive(model, torch.tensor([.3125]), .125, 1., disable=True)
            compare("adaptive_sigmas", "dpm_adaptive", times, model.times, 2e-5)
            compare("final_latent", "dpm_adaptive", [actual], y)
        elif kind == "brownian":
            entropy, grid, actual = data

            class Identity(Model):
                def __call__(self, x, sigma, **_):
                    return x

            y = kd.sample_dpmpp_2m_sde(Identity(), torch.zeros(1, 128, 1, 2),
                                       torch.tensor(grid, dtype=torch.float32),
                                       extra_args={"seed": entropy}, disable=True)
            compare("brownian", "dpmpp_2m_sde", actual, y.reshape(32, 4, 2).permute(2, 1, 0).flatten())
        elif kind == "noise":
            # Use Comfy's actual CPU MT sequence and pack CHW into model row order.
            normal = kd.default_noise_sampler(torch.empty(1, 128, 1, 2), 42)
            x = normal(1, .75)*.375 + normal(.75, .5)*.5
            y = x.reshape(32, 4, 2).permute(2, 1, 0).flatten()
            compare("noise", "lcm", data[0], y)
        else:
            raise RuntimeError("unknown sampling test case")
    if len(errors) != 7:
        raise RuntimeError("incomplete test run")
    print(json.dumps({"comfy_revision": revision, "cases": len(lines), "max_abs": errors}))


if __name__ == "__main__":
    main()
