#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Optional isolated B70 reference draws for the native Philox sampler."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory outside Git")
    out = parser.parse_args().output.resolve()
    if any((p / ".git").is_file() or (p / ".git" / "HEAD").exists() for p in out.parents):
        raise ValueError("use a new reference directory outside Git")
    import torch
    import torchsde
    if torch.xpu.device_count() != 1 or "B70" not in torch.xpu.get_device_name(0):
        raise RuntimeError("expose one dedicated B70")
    out.mkdir(exist_ok=False)
    report = dict(torch_version=str(torch.__version__), torchsde_version=torchsde.__version__,
                  properties=str(torch.xpu.get_device_properties(0)), draws=[])

    def store(name, tensor, **metadata):
        raw = tensor.detach().cpu().contiguous().numpy().tobytes()
        file = out / (name + ".f32")
        file.write_bytes(raw)
        report["draws"].append(dict(file=file.name, count=tensor.numel(),
                                    sha256=hashlib.sha256(raw).hexdigest(), **metadata))

    for count in (256, 32768, 65536, 110592, 131072, 524288, 1179648, 2097152):
        seed = 42
        g = torch.Generator(device="xpu").manual_seed(seed)
        for index in range(3 if count == 524288 else 1):
            values = torch.randn(count, device="xpu", dtype=torch.float32, generator=g)
            store(f"normal-{count}-{index}", values, seed=seed, offset=g.get_offset())
    for seed in (387750627, 987654321021):
        g = torch.Generator(device="xpu").manual_seed(seed)
        values = torch.randn(524288, device="xpu", dtype=torch.float32, generator=g)
        store(f"normal-seed-{seed}", values, seed=seed, offset=g.get_offset())
    points = torch.tensor([.9998766184, .9910606146, .5197326541, .1801748723],
                          device="xpu", dtype=torch.float32)
    tree = torchsde.BrownianTree(points[-1], torch.zeros(1, 128, 64, 64, device="xpu"),
                                 points[0], entropy=42)
    for index, (s, t) in enumerate(((0, 3), (0, 1), (1, 2), (2, 3))):
        values = -tree(points[t], points[s]) / (points[s] - points[t]).sqrt()
        store(f"brownian-{index}", values, seed=42, start=points[s].item(), end=points[t].item())
    torch.xpu.synchronize()
    report["complete"] = True
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
