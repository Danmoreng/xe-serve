#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Keeps hand-written kernel lists in step with the code. No GPU or ocloc needed.

1. install.sh lists exactly the required and optional modules kernels/build_all.sh builds.
2. src/hardware_doctor.hpp audits exactly install.sh's required modules.
3. In a module whose 0-spill gate checks only a prefix list, every kernel that src/ loads is on the list.
4. G7: Every dual-compiled *_decode128 build passes an explicit -D pruning/GRF flag and has expected_n <= 256-GRF.
5. G7: Zero preprocessed __kernel symbol names collide across distinct kernels/*.cl files.
6. install.sh derives printed kernel counts dynamically from KERNEL_STEMS (no stale hardcoded counts).
"""
import ast
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
build = (ROOT / "kernels/build_all.sh").read_text()
targets = ast.literal_eval(build[build.index("TARGETS = ["):build.index("def ze_info_text")].split("=", 1)[1].strip())
inst_text = (ROOT / "install.sh").read_text()
installed = re.search(r'^KERNEL_STEMS="([^"]*)"', inst_text, re.M).group(1).split()
optional = re.search(r'^OPTIONAL_KERNEL_STEMS="([^"]*)"', inst_text, re.M).group(1).split()

failures = [f"install.sh and build_all.sh differ on module {s}"
            for s in sorted({t[0] for t in targets} ^ set(installed + optional))]

doctor_txt = (ROOT / "src/hardware_doctor.hpp").read_text()
doctor_block = re.search(
    r"required_kernel_stems\(\).*?static const std::vector<std::string> stems = \{(.*?)\n\s*\};",
    doctor_txt, re.S)
doctor_stems = re.findall(r'"([^"]+)"', doctor_block.group(1)) if doctor_block else []
if doctor_stems != installed:
    failures.append("src/hardware_doctor.hpp required_kernel_stems differs from install.sh KERNEL_STEMS")

gated = {t[0]: t[5] for t in targets if not t[4]}
load = re.compile(r'\b(\w+)\s*=\s*[\w.\->]*load_module\(\s*[^,]+,\s*"(\w+)"')
lookup = re.compile(r'(?:try_)?get_kernel\(\s*([^,;]+?)\s*,\s*"(\w+)"')
sources = {p: p.read_text() for p in sorted((ROOT / "src").glob("*.[ch]pp"))}
# A module handle may be declared in one file and used through another (target_.mod_q4_128_).
shared = {}
for text in sources.values():
    for var, stem in load.findall(text):
        shared.setdefault(var, set()).add(stem)
checked = 0
for path, text in sources.items():
    local = {}
    for var, stem in load.findall(text):
        local.setdefault(var, set()).add(stem)
    for expr, kernel in lookup.findall(text):
        var = re.findall(r"\w+", expr)[-1]
        for stem in local.get(var, shared.get(var, set())) & gated.keys():
            checked += 1
            # A name built at run time ("hf_decode_fused_m" + ...) is checked by its literal prefix.
            if not kernel.startswith(gated[stem]):
                failures.append(f"{path.name}: {kernel} is loaded from {stem} but its 0-spill gate skips it")

if checked == 0:
    failures.append("no kernel lookups found: the source patterns no longer match")

# G7a: Every dual-compiled (base, base_decode128) target pair must pass a -D flag on the decode128 build
# and never compile more kernels in 128-GRF than in 256-GRF.
by_cl = {}
for t in targets:
    by_cl.setdefault(t[1], []).append(t)
dual_pairs = 0
for cl_file, tlist in sorted(by_cl.items()):
    if len(tlist) < 2:
        continue
    base = next((t for t in tlist if not t[0].endswith("_decode128")), None)
    dec = next((t for t in tlist if t[0].endswith("_decode128")), None)
    if base and dec:
        dual_pairs += 1
        dec_defs = [tok for tok in dec[2].split() if tok.startswith("-D")]
        if not dec_defs:
            failures.append(f"dual-compiled {dec[0]} ({cl_file}) is missing a -D*_DECODE128_ONLY/-D*GRF128 compile flag")
        if dec[3] > base[3]:
            failures.append(f"dual-compiled {dec[0]} expects {dec[3]} kernels > {base[0]}'s {base[3]}")

# G7b: Zero preprocessed __kernel symbol collisions across distinct kernels/*.cl files.
unique_kernels = 0
if shutil.which("gcc"):
    cl_flags = {}
    for _stem, cl_file, opts, *_ in targets:
        defs = tuple(tok for tok in opts.split() if tok.startswith("-D"))
        cl_flags.setdefault(cl_file, set()).add(defs)
    cl_paths = sorted((ROOT / "kernels").glob("*.cl"))
    jobs = [
        (cl_path, defs)
        for cl_path in cl_paths
        for defs in sorted(cl_flags.get(cl_path.name, {()}))
    ]
    kernel_re = re.compile(r"\b(?:__)?kernel\s+void\s+([A-Za-z_]\w*)\s*\(")

    def _preprocess_one(item):
        cl_path, defs = item
        r = subprocess.run(["gcc", "-E", "-P", "-x", "c", *defs, str(cl_path)], capture_output=True, text=True)
        if r.returncode != 0:
            return cl_path.name, f"gcc -E failed for kernels/{cl_path.name}: {r.stderr[-200:]}", ()
        return cl_path.name, None, tuple(m.group(1) for m in kernel_re.finditer(r.stdout))

    workers = max(1, min(8, os.cpu_count() or 2))
    by_file = {p.name: set() for p in cl_paths}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name, err, syms in pool.map(_preprocess_one, jobs):
            if err:
                failures.append(err)
            else:
                by_file[name].update(syms)
    seen = {}
    for cl_path in cl_paths:
        for kn in sorted(by_file[cl_path.name]):
            if kn in seen and seen[kn] != cl_path.name:
                failures.append(f"duplicate preprocessed __kernel symbol {kn!r} in {seen[kn]} and {cl_path.name}")
            else:
                seen[kn] = cl_path.name
    unique_kernels = len(seen)

# G7c: install.sh must not hardcode stale kernel counts in user-facing progress lines.
for stale_pat, desc in (
    (r"all\s+93\s+Xe2\s+kernel", "stale hardcoded '93 Xe2 kernel' string in install.sh"),
    (r"Found\s+all\s+33\s+compiled\s+kernel", "stale hardcoded '33 compiled kernel' string in install.sh"),
):
    if re.search(stale_pat, inst_text):
        failures.append(desc)

# Run only the optional install block with a mock that writes beside itself like build_all.sh.
with tempfile.TemporaryDirectory() as tmp:
    directory = Path(tmp) / "kernels"
    directory.mkdir()
    (directory / "nemochonk_vision.cl").write_text("fixture")
    (directory / "build_all.sh").write_text("""set -eu
cd "$(dirname "$0")"
[[ "$ONLY_STEMS" = nemochonk_vision && "$XE_KERNEL_BUILD_CACHE" = "$(dirname "$PWD")/build/cache" ]]
echo new > nemochonk_vision.spv
case "$MOCK_BUILD" in
  fail) exit 1 ;;
  partial) exit 0 ;;
  empty) touch nemochonk_vision_bmg_g31.bin ;;
  complete) echo new > nemochonk_vision_bmg_g31.bin ;;
esac
echo new > nemochonk_vision_bmg_g21.bin
""")
    start = inst_text.index("build_optional_pixtral()")
    block = inst_text[start:inst_text.index('echo "==> Building xe-serve (Release)..."', start)]
    harness = 'set -euo pipefail\nocloc() { :; }\nXE_KERNEL_BUILD_CACHE=build/cache\nexport MOCK_BUILD="$1"\n' + block
    triple = [directory / ("nemochonk_vision" + ext) for ext in (".spv", "_bmg_g21.bin", "_bmg_g31.bin")]
    for mode, expected in (("fail", None), ("partial", None), ("empty", "old"), ("fail", "old"), ("complete", "new")):
        if expected == "old":
            for path in triple:
                path.write_text("old\n")
                os.utime(path, (1, 1))
        result = subprocess.run(["bash", "-c", harness, "install.sh", mode], cwd=tmp,
                                capture_output=True, text=True, check=True)
        actual = [path.read_text().strip() if path.exists() else None for path in triple]
        warned = "Optional NemoChonk vision kernel build failed" in result.stderr
        if actual != [expected] * 3 or any(directory.glob(".pixtral.*")) or warned != (mode != "complete"):
            failures.append(f"optional Pixtral build ({mode}) left {actual}, expected {expected}: {result.stderr}")

# Packaging must allow absent optional modules, keep complete ones and reject partial ones.
with tempfile.TemporaryDirectory() as tmp:
    directory = Path(tmp)
    cmd = ["bash", str(ROOT / "tools/package_release_bundle.sh"), "--binary", "/bin/true",
           "--kernels-dir", tmp, "--out-dir", tmp, "--version", "v0.0.0-test"]
    expected = set()
    xe2_fixture = (
        b"fixture nh_mamba_conv_silu_step_slots_bf16 nh_mamba_ssm_step_slots_bf16 "
        b"nh_qkv_rope_store_slots_bf16 attn_gqa_bf16_d128_slots\n"
    )
    for stems in (installed, optional):
        for stem in stems:
            payload = xe2_fixture if stem == "xe2_ops" else b"fixture"
            for ext in (".spv", "_bmg_g21.bin", "_bmg_g31.bin"):
                (directory / (stem + ext)).write_bytes(payload)
                expected.add(stem + ext)
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        with tarfile.open(next(directory.glob("*.tar.gz"))) as bundle:
            actual = {Path(name).name for name in bundle.getnames() if "/kernels/" in name}
            if actual != expected:
                failures.append(f"release bundle has unexpected module contents: {actual ^ expected}")
    partial = directory / "nemochonk_vision_bmg_g31.bin"
    partial.unlink()
    for state in ("missing", "empty"):
        if state == "empty":
            partial.touch()
        result = subprocess.run(cmd, capture_output=True, text=True)
        if not result.returncode or partial.name not in result.stderr:
            failures.append(f"release bundle accepted {state} {partial.name}")

# Exercise the kernel's actual tile origin and ring mapping on CPU. Mask equality
# alone misses a changed grouping of the online softmax reductions.
muse = (ROOT / "kernels/muse_glimmer_ops.cl").read_text()
helpers = muse[muse.index("inline int mgx_tile_slot"):muse.index("inline uint mgx_tile_mask")]
prefill = muse.split("void mgx_bf16_prefill_attn(", 1)[1]
geometry = prefill[prefill.index("const int wg_pos_first"):prefill.index("const uint inv_rows")]
with tempfile.TemporaryDirectory() as tmp:
    probe = Path(tmp) / "muse_tiles"
    source = "#include <algorithm>\nusing std::min;\n" + helpers + """
int main() {
    const int ring_cap = 6144, swa_window = 2048, m_wg = 0, m0 = 0;
    for (int wg_rows : {8, 16}) {
        const int M = wg_rows;
        for (int pos0 = 2040; pos0 <= 8224; ++pos0) {
""" + geometry + """
            (void)pos_first;
            const int first = pos0 < 2048 ? 0 : pos0 - 2047;
            if (k_start != first || n_tiles != (pos0 + wg_rows - first + 15) / 16) return 1;
            for (int tile = 0; tile < n_tiles; ++tile) {
                for (int lane = 0; lane < 16; ++lane) {
                    const int key = first + 16 * tile + lane;
                    const int slot = mgx_tile_slot(tile, lane, k_start, k_end, ring_cap);
                    if (slot != (key < pos0 + wg_rows ? key % ring_cap : -1)) return 2;
                }
            }
        }
    }
}
"""
    subprocess.run(["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-x", "c++", "-", "-o", str(probe)], input=source, text=True, check=True)
    if subprocess.run([str(probe)]).returncode:
        failures.append("Muse SWA changed the first reduction tile or crossed the ring incorrectly")

for f in sorted(set(failures)):
    print(f"[FAIL] {f}")
if not failures:
    print(f"[PASS] {len(installed)} required and {len(optional)} optional modules listed, "
          f"{checked} gated kernel lookups covered, {dual_pairs} dual-GRF pairs pruned, "
          f"{unique_kernels} unique __kernel symbols (0 collisions)")
sys.exit(1 if failures else 0)
