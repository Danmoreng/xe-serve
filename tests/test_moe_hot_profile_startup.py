#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""`--moe-hot-profile` must reach every engine that implements it.

main.cpp refuses the flag by model family before it loads a tokenizer or opens a device. That list
is separate from the engine setups further down that hand the path to the model, so a family can
have a working implementation and still be stopped at startup (GLM-5.3, #395).

Each case starts the real binary on a directory that holds nothing but a `config.json` with one
`model_type`. A family that takes the flag must get past the family check and stop at a later
error (the missing tokenizer, or the Qwen4 `--moe-cache-slots` rule); every other family must be
refused with the message that names the supported ones. The flag and `XE_MOE_HOT_PROFILE` are both
covered.

No GPU, no model. Skipped when the binary is not built.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAMILY_CHECK = "--moe-hot-profile is "
FAILED = []

# model_type as written in config.json -> the name main.cpp reports for it.
ACCEPTED = {
    "qwen4_moe": "qwen4_moe",
    "deepseek_v41": "deepseek_v41",
    "deepseek_v41_text": "deepseek_v41",
    "glm5_next": "glm5_next",
    "glm5_next_text": "glm5_next",
    "nemochonk": "nemochonk",
}
REFUSED = {
    "gemma4": "gemma4",
    "llama": "llama",
    "qwen3_5": "qwen3_5",
    "muse_glimmer": "muse_glimmer",
    "nemotron_h": "nemotron_h",
}


def check(what, ok, detail=""):
    print(("[PASS] " if ok else "[FAIL] ") + what + ("" if ok or not detail else " :: " + detail))
    if not ok:
        FAILED.append(what)


def last_error(stderr):
    lines = [ln for ln in stderr.splitlines() if ln.startswith("Error:")]
    return lines[-1] if lines else stderr.strip()[-200:]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", default=str(ROOT / "build" / "xe-serve"), help="xe-serve binary (skipped when missing)")
    args = ap.parse_args()
    binary = Path(args.bin)
    if not binary.is_file():
        print(f"[SKIP] --moe-hot-profile startup checks: {binary} not found")
        return

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        kernels = tmp / "kernels"
        kernels.mkdir()
        profile = str(tmp / "profile.xeh1")

        def run(model_type, via_env):
            model = tmp / model_type
            model.mkdir(exist_ok=True)
            (model / "config.json").write_text(json.dumps({"model_type": model_type}))
            env = {k: v for k, v in os.environ.items() if k not in ("XE_MOE_HOT_PROFILE", "XE_API_KEY")}
            cmd = [str(binary), "serve", "--model", str(model), "--kernels", str(kernels)]
            if via_env:
                env["XE_MOE_HOT_PROFILE"] = profile
            else:
                cmd += ["--moe-hot-profile", profile]
            r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120)
            return r.returncode, last_error(r.stderr)

        for via_env in (False, True):
            how = "XE_MOE_HOT_PROFILE" if via_env else "--moe-hot-profile"
            for model_type in ACCEPTED:
                rc, err = run(model_type, via_env)
                check(f"{how}: {model_type} passes the family check", rc != 0 and FAMILY_CHECK not in err, err)
            for model_type, family in REFUSED.items():
                rc, err = run(model_type, via_env)
                check(f"{how}: {model_type} is refused",
                      rc == 1 and FAMILY_CHECK in err and f"(got model_type={family})" in err, err)

        rc, err = run("gemma4", False)
        check("the refusal names every supported family",
              all(name in err for name in ("Qwen4 MoE", "DeepSeek-V4.1", "GLM-5.3", "NemoChonk")), err)
        rc, err = run("qwen4_moe", False)
        check("Qwen4 MoE still needs --moe-cache-slots", rc == 1 and "needs --moe-cache-slots" in err, err)

    if FAILED:
        print(f"\n{len(FAILED)} CHECK(S) FAILED")
        sys.exit(1)
    print("\nALL --moe-hot-profile STARTUP CHECKS PASSED")


if __name__ == "__main__":
    main()
