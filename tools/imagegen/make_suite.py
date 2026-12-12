#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Create matching native and ComfyUI workloads without accessing a device."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory outside the checkout")
    parser.add_argument("--reference", type=Path, required=True, help="ORBIT 42 PNG from the fixed capture")
    parser.add_argument("--second", type=Path, help="second 1024-square cover to include the advanced workload")
    parser.add_argument("--planner", type=Path, default=Path("build/xe-imagegen"))
    args = parser.parse_args()
    tools = Path(__file__).resolve().parent
    if args.out.resolve().is_relative_to(tools.parents[1]):
        parser.error("keep renders outside the checkout")

    def read(name):
        return json.loads((tools / name).read_text(encoding="utf-8"))

    def native(*options):
        return subprocess.check_output([args.planner, *options], encoding="utf-8")

    title = native("structured", tools / "poster.json")
    samplers = native("options").splitlines()[0].split()[1:]
    # The adaptive solver picks timesteps from the model output. Its actual
    # evaluations can differ between backends, so keep it out of matched grids.
    # Midpoint is a native extension.
    fixed = [dict(name=s, sampler=s, seed=1965, width=384, height=384, steps=8,
                  prompt="A yellow lighthouse above deep blue waves, one small red boat, vintage linocut print.")
             for s in samplers if s not in ("midpoint", "dpm_adaptive")]
    sets = {"all": read("workloads.json") + read("edits.json"),
            "extended": read("variants.json") + [dict(name="box-type", prompt=title, seed=1977)],
            "samplers": fixed}
    # One cold load followed by interleaved repetitions. Keep the edit
    # immediately before its Snapback variant so both can reuse conditioning.
    cases = {job["name"]: job for job in sets["all"] + sets["extended"]}
    sets["warm"] = [cases["orbit"]] + [
        dict(cases[name], name=f"{name}-{trial}") for trial in range(1, 4)
        for name in ("portrait", "box-type", "edit", "edit-snap")]
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.reference, args.out / "orbit.png")
    if args.second:
        shutil.copyfile(args.second, args.out / "second.png")
        sets["advanced"] = read("advanced.json")
    for name, jobs in sets.items():
        path = args.out / (name + ".json")
        # Retain exact job bytes and digests of the original runs.
        if name == "advanced":
            shutil.copyfile(tools / "advanced.json", path)
        else:
            path.write_text(json.dumps(jobs, indent=2, ensure_ascii=False) + ("\n" if name == "all" else ""),
                            encoding="utf-8")
        print(f"{path}  {len(jobs)} cases")


if __name__ == "__main__":
    main()
