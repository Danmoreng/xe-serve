#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""The pinned kernel pack must be the pack this checkout is.

`install.sh` verifies the downloaded tarball against one SHA-256 and then extracts the 25 modules by
stem name. Three values in that block are hand-edited on every release and no gate reads them:

  KERNELS_SHA256      must be a full lowercase SHA-256, or `[ -z "$KERNELS_SHA256" ]` silently
                      disables the download path instead of failing the build.
  KERNEL_PACK_VERSION must equal XE_SERVE_VERSION, or the release URL 404s and the installer falls
                      back to a local ocloc build with a "[Notice]".
  SRC_SHA             prefixes the stamp kernels/.src_sha256 with a literal version+abi string that
                      no other file agrees with.

It also exercises the shared `--verify-kernel-dir` compatibility gate against simulated kernel
packs (required stems plus the four NUL-terminated xe2_ops symbols in every target) and the
BMG/DG2 SPIR-V selection helper.

No GPU, no network, no ocloc.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
inst = (ROOT / "install.sh").read_text()
version_hpp = (ROOT / "src/version.hpp").read_text()
cmake = (ROOT / "CMakeLists.txt").read_text()

failures = []


def check(ok, what):
    print(("[PASS] " if ok else "[FAIL] ") + what)
    if not ok:
        failures.append(what)


def field(name):
    m = re.search(r'^%s="([^"]*)"' % name, inst, re.M)
    if not m:
        print(f"[FAIL] install.sh has no {name}=")
        failures.append(name)
        return ""
    return m.group(1)


version = field("XE_SERVE_VERSION").lstrip("v")
pack = field("KERNEL_PACK_VERSION").lstrip("v")
sha = field("KERNELS_SHA256")

# 1. The pin has to be a pin. An empty or truncated value turns the download path off.
check(re.fullmatch(r"[0-9a-f]{64}", sha) is not None,
      "KERNELS_SHA256 is one full lowercase SHA-256 (got %r)" % (sha[:16] + "..." if len(sha) > 16 else sha))
check(sha == sha.lower(), "KERNELS_SHA256 is lowercase, so the sha256sum comparison can match")

# 2. Pack version must belong to the same major.minor release line and not exceed XE_SERVE_VERSION:
#    minor/major bumps (e.g. 0.13.x -> 0.14.0) require a matching pack, while binary-only patch
#    releases (e.g. 0.14.1, like 0.8.1 and 0.11.1) may reuse their same-minor kernel pack (0.14.0).
def ver_tuple(s):
    core = s.split("-", 1)[0]
    parts = [int(p) for p in core.split(".")]
    return tuple(parts) if len(parts) == 3 else ()

def pre_num(s):
    if "-" not in s:
        return None
    m = re.search(r"-(rc|alpha|beta)\.(\d+)$", s)
    return (m.group(1), int(m.group(2))) if m else None

v_tup = ver_tuple(version)
p_tup = ver_tuple(pack)
v_pre = pre_num(version)
p_pre = pre_num(pack)
same_or_prior = (
    (pack == version)
    or (("-" not in pack) and p_tup <= v_tup)
    or (p_tup == v_tup and p_pre is not None and v_pre is not None and p_pre[0] == v_pre[0] and p_pre[1] <= v_pre[1])
)
check(bool(v_tup) and bool(p_tup) and p_tup[:2] == v_tup[:2] and same_or_prior,
      "KERNEL_PACK_VERSION (%s) is same major.minor and compatible with XE_SERVE_VERSION (%s)" % (pack, version))

# 3. Same version in the three files audit_static already ties together, re-checked here because the
#    tarball URL embeds it and a mismatch only shows up as a 404 at install time.
m_hpp = re.search(r'#define\s+XE_SERVE_VERSION\s+"v?([^"]+)"', version_hpp)
m_pack_hpp = re.search(r'#define\s+XE_SERVE_KERNEL_PACK_VERSION\s+"v?([^"]+)"', version_hpp)
m_cm = re.search(r"project\s*\(\s*xe_serve\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)", cmake)
check(m_hpp is not None and m_hpp.group(1) == version, "src/version.hpp matches install.sh")
check(m_pack_hpp is not None and m_pack_hpp.group(1) == pack, "src/version.hpp kernel pack matches install.sh")
check(m_cm is not None and m_cm.group(1) == version.split("-", 1)[0], "CMakeLists.txt matches install.sh core version")

# 4. The stamp string carries the kernel pack version, so binary-only patch upgrades reuse local
#    kernels cleanly while a new pack invalidates stale builds.
m_src = re.search(r'^SRC_SHA="v([0-9.]+(?:-[A-Za-z0-9.]+)?)-abi\d+:', inst, re.M)
check(m_src is not None and m_src.group(1) == pack,
      "SRC_SHA version prefix matches KERNEL_PACK_VERSION (got %s, want %s)" % (m_src.group(1) if m_src else "none", pack))

# 5. The tarball name and URL are derived from the pack version, not typed twice.
check('xe-serve-kernels-${pack_ver}.tar.gz' in inst, "tarball name is built from pack_ver")
check("/releases/download/${pack_ver}/" in inst, "release URL is built from pack_ver")
check(inst.count("${KERNEL_PACK_VERSION:-$XE_SERVE_VERSION}") == 1,
      "pack_ver falls back to XE_SERVE_VERSION when KERNEL_PACK_VERSION is unset")

# 6. The shared --verify-kernel-dir compatibility gate accepts a complete simulated pack and
#    fails closed on every per-target symbol loss, an obscured missing stem and an empty file.
INSTALL = ROOT / "install.sh"
SYMBOLS = [
    "nh_mamba_conv_silu_step_slots_bf16",
    "nh_mamba_ssm_step_slots_bf16",
    "nh_qkv_rope_store_slots_bf16",
    "attn_gqa_bf16_d128_slots",
]
XE2_TARGETS = ["xe2_ops.spv", "xe2_ops_bmg_g21.bin", "xe2_ops_bmg_g31.bin"]


def kernel_stems():
    match = re.search(r'^KERNEL_STEMS="([^"]+)"', inst, re.MULTILINE)
    assert match, "KERNEL_STEMS not found in install.sh"
    return match.group(1).split()


def symbol_blob(symbols=SYMBOLS):
    out = bytearray()
    for sym in symbols:
        out += b"\0.text." + sym.encode() + b"\0"
    return bytes(out)


def make_pack(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    for stem in kernel_stems():
        for suffix in (".spv", "_bmg_g21.bin", "_bmg_g31.bin"):
            path = root / f"{stem}{suffix}"
            if stem == "xe2_ops":
                path.write_bytes(symbol_blob())
            else:
                path.write_bytes(b"kernel\0")


def verify(pack_dir: Path):
    return subprocess.run(
        ["bash", str(INSTALL), "--verify-kernel-dir", str(pack_dir)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )


def test_symbol_gate():
    with tempfile.TemporaryDirectory() as td:
        pack = Path(td) / "pack"
        make_pack(pack)
        good = verify(pack)
        check(good.returncode == 0, "--verify-kernel-dir accepts a complete simulated pack")

        full_blob = symbol_blob()
        for target in XE2_TARGETS:
            path = pack / target
            for missing in SYMBOLS:
                kept = [s for s in SYMBOLS if s != missing]
                path.write_bytes(symbol_blob(kept))
                bad = verify(pack)
                check(bad.returncode != 0 and missing in bad.stderr,
                      f"{target} missing {missing} fails closed")
                path.write_bytes(full_blob)
            assert verify(pack).returncode == 0

        xe2_spv = pack / "xe2_ops.spv"
        saved = xe2_spv.read_bytes()
        xe2_spv.unlink()
        decoy = pack / "decoy.spv"
        decoy.write_bytes(symbol_blob())
        missing_required = verify(pack)
        check(missing_required.returncode != 0 and "xe2_ops" in missing_required.stderr,
              "missing required stem obscured by an extra .spv fails closed")
        decoy.unlink()
        xe2_spv.write_bytes(saved)
        assert verify(pack).returncode == 0

        qwen4_spv = pack / "qwen4_ops.spv"
        saved = qwen4_spv.read_bytes()
        qwen4_spv.write_bytes(b"")
        empty_required = verify(pack)
        check(empty_required.returncode != 0 and "qwen4_ops" in empty_required.stderr,
              "zero-byte required file fails closed (-s rather than -f)")
        qwen4_spv.write_bytes(saved)


def test_docker_uses_shared_gate():
    dockerfile = (ROOT / "Dockerfile").read_text()
    dockerignore = (ROOT / ".dockerignore").read_text()
    package = (ROOT / "tools" / "package_release_bundle.sh").read_text()
    check("COPY install.sh ./" in dockerfile, "Dockerfile kernel stage copies install.sh")
    check("bash install.sh --verify-kernel-dir kernels" in dockerfile,
          "Dockerfile invokes the shared kernel-pack gate")
    check("!install.sh" in dockerignore, ".dockerignore allowlists install.sh")
    check('bash "$REPO_ROOT/install.sh" --verify-kernel-dir "$KERNELS_DIR"' in package,
          "package_release_bundle.sh invokes the shared kernel-pack gate")


def test_spv_selection_helper():
    cxx = shutil.which(os.environ.get("CXX", "g++"))
    check(cxx is not None, "g++ is available for the l0_module_path helper regression")
    if not cxx:
        return
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        pack_dir = tmp / "kernels"
        pack_dir.mkdir()
        for name, data in {
            "xe2_ops.spv": b"portable",
            "xe2_ops_bmg_g31.spv": b"stale-bmg",
            "xe2_ops_lnl_m.spv": b"stale-lnl",
            "xe2_ops_ptl.spv": b"stale-ptl",
            "xe2_ops_acm_g10.spv": b"acm",
        }.items():
            (pack_dir / name).write_bytes(data)
        driver = tmp / "driver.cpp"
        driver.write_text(
            '#include "l0_module_path.hpp"\n'
            '#include <iostream>\n'
            'int main(int argc, char** argv) {\n'
            '  if (argc != 4) return 2;\n'
            '  std::cout << xe2::l0_select_spv_path(argv[1], argv[2], argv[3]);\n'
            '}\n'
        )
        exe = tmp / "driver"
        built = subprocess.run(
            [cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "src"),
             str(driver), "-o", str(exe)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        check(built.returncode == 0, "l0_module_path helper driver compiles" if built.returncode == 0
              else "l0_module_path helper driver compiles: " + built.stderr.strip().splitlines()[-1])
        if built.returncode != 0:
            return

        def selected(arch):
            return subprocess.run(
                [str(exe), str(pack_dir), "xe2_ops", arch], check=True, stdout=subprocess.PIPE, text=True
            ).stdout

        generic = str(pack_dir / "xe2_ops.spv")
        check(selected("bmg_g31") == generic, "stale BMG SPIR-V never overrides the portable artifact")
        check(selected("bmg_g21") == generic, "clean BMG selects the portable artifact")
        check(selected("lnl_m") == generic, "stale LNL SPIR-V never overrides the portable artifact")
        check(selected("ptl") == generic, "stale PTL SPIR-V never overrides the portable artifact")
        check(selected("acm_g10") == str(pack_dir / "xe2_ops_acm_g10.spv"),
              "DG2/Xe1 selects its arch-specific SPIR-V")
        (pack_dir / "xe2_ops_acm_g10.spv").unlink()
        check(selected("acm_g10") == generic, "missing DG2 SPIR-V falls back to portable")


def test_igpu_targets_and_messages():
    build_sh = (ROOT / "kernels" / "build_all.sh").read_text()
    check("--igpu-targets" in build_sh and 'IGPU_DEVS = ("lnl_m", "ptl")' in build_sh,
          "build_all.sh supports optional --igpu-targets for lnl_m and ptl")
    check('def probe_ocloc_device(' in build_sh,
          "build_all.sh probes host ocloc support before building optional iGPU targets")
    check("SKIPPED iGPU TARGET(S)" in build_sh,
          "build_all.sh summarizes skipped unsupported iGPU targets")

    # Exercise build_all.sh probe/skip logic with a mock ocloc supporting only lnl_m (not ptl).
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        mock_ocloc = tmp / "mock_ocloc"
        mock_ocloc.write_text(
            "#!/usr/bin/env bash\n"
            'if [ "$1" = "query" ]; then echo "mock-1.0"; exit 0; fi\n'
            'dev=""\n'
            'out_dir=""\n'
            'out_name=""\n'
            'while [ $# -gt 0 ]; do\n'
            '  case "$1" in\n'
            '    -device) dev="$2"; shift 2 ;;\n'
            '    -out_dir) out_dir="$2"; shift 2 ;;\n'
            '    -output) out_name="$2"; shift 2 ;;\n'
            '    *) shift ;;\n'
            '  esac\n'
            'done\n'
            'if [ "$dev" = "ptl" ]; then echo "Error: Invalid device ptl" >&2; exit 1; fi\n'
            'if [ -n "$out_dir" ] && [ -n "$out_name" ]; then\n'
            '  mkdir -p "$out_dir"\n'
            '  : > "$out_dir/$out_name.bin"\n'
            'fi\n'
            'exit 0\n'
        )
        mock_ocloc.chmod(0o755)

        start = build_sh.index('OCLOC_DEV = {"acm_g10":')
        end = build_sh.index("missing = []")
        probe_block = (
            "import os, subprocess, tempfile\n"
            "from pathlib import Path\n"
            f"ocloc_bin = {str(mock_ocloc)!r}\n"
            f"outdir = Path({str(tmp)!r})\n"
            'IGPU_DEVS = ("lnl_m", "ptl")\n'
            'DEVS = [d.strip() for d in os.environ["KERNEL_DEVS"].split(",") if d.strip()]\n'
            + build_sh[start:end]
            + '\nprint("FINAL_DEVS=" + ",".join(DEVS))\nprint("SKIPPED=" + ",".join(skipped_igpu))\n'
        )
        env = dict(os.environ, KERNEL_DEVS="lnl_m,ptl")
        r = subprocess.run([sys.executable, "-c", probe_block], env=env, capture_output=True, text=True)
        check(r.returncode == 0 and "FINAL_DEVS=lnl_m" in r.stdout and "SKIPPED=ptl" in r.stdout,
              "build_all.sh skips unsupported ptl target while keeping supported lnl_m")

        env_none = dict(os.environ, KERNEL_DEVS="ptl")
        r_none = subprocess.run([sys.executable, "-c", probe_block], env=env_none, capture_output=True, text=True)
        check(r_none.returncode != 0 and "portable SPIR-V JIT" in r_none.stderr,
              "build_all.sh fails clearly when no requested iGPU target is supported by ocloc")

    # Exercise report_gpu_detection() in install.sh for LNL, PTL, and discrete BMG.
    fn_start = inst.index("report_gpu_detection()")
    fn_end = inst.index("\nwhile [ $# -gt 0 ]", fn_start)
    fn_body = inst[fn_start:fn_end]
    with tempfile.TemporaryDirectory() as td:
        for label, line, must_have in (
            ("lnl_m", "  [0] Intel(R) Graphics [0x64a0] | pci=0x64a0 | ip=20.4.0 | arch=lnl_m | UMA=16.00 GiB (host MemAvailable=24.00 GiB)",
             ("Lunar Lake", "Portable SPIR-V JIT", "KERNEL_DEVS=lnl_m,ptl")),
            ("ptl", "  [0] Intel(R) Graphics [0xb080] | pci=0xb080 | ip=30.0.0 | arch=ptl | UMA=24.00 GiB (host MemAvailable=32.00 GiB)",
             ("Panther Lake", "--prefill-chunk to 8", "KERNEL_DEVS=lnl_m,ptl")),
            ("bmg_g31", "  [0] Intel Arc Pro B70 | pci=0xe220 | ip=20.2.0 | arch=bmg_g31 | VRAM=30.30 GiB",
             ("discrete Intel Arc Battlemage",)),
        ):
            mock_bin = Path(td) / f"xe_{label}"
            mock_bin.write_text(f"#!/usr/bin/env bash\necho '{line}'\n")
            mock_bin.chmod(0o755)
            r = subprocess.run(["bash", "-c", fn_body + f'\nreport_gpu_detection "{mock_bin}"\n'],
                               capture_output=True, text=True, check=True)
            check(all(tok in r.stdout for tok in must_have),
                  f"install.sh report_gpu_detection() prints helpful output for {label}")


def test_dual_os_release_bundle_contract():
    rel_wf = (ROOT / ".github" / "workflows" / "release-bundle.yml").read_text()
    ci_wf = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    ps_packer = ROOT / "tools" / "package_release_bundle.ps1"
    check(ps_packer.is_file(), "tools/package_release_bundle.ps1 exists")
    ps_text = ps_packer.read_text() if ps_packer.is_file() else ""
    check("prebuilt-linux-x86_64:" in rel_wf, "release-bundle.yml defines prebuilt-linux-x86_64 job")
    check("prebuilt-windows-x86_64:" in rel_wf, "release-bundle.yml defines prebuilt-windows-x86_64 job")
    check("tools/package_release_bundle.sh" in rel_wf, "release-bundle.yml invokes Linux bundle packer")
    check("tools/package_release_bundle.ps1" in rel_wf, "release-bundle.yml invokes Windows bundle packer")
    check("-windows-x86_64.zip" in rel_wf and "-windows-x86_64.zip.sha256" in rel_wf,
          "release-bundle.yml uploads Windows x86_64 zip and .sha256")
    check(re.search(r'LEVEL_ZERO_WIN_SDK_SHA256:\s*"[0-9a-f]{64}"', rel_wf) is not None,
          "release-bundle.yml pins 64-hex LEVEL_ZERO_WIN_SDK_SHA256")
    check("KERNEL_STEMS" in ps_text and "OPTIONAL_KERNEL_STEMS" in ps_text and "SHA256SUMS" in ps_text,
          "package_release_bundle.ps1 verifies install.sh stems and SHA256SUMS")
    check("windows-msvc-build:" in ci_wf and "WINDOWS_MSVC_BUILD" in ci_wf,
          "ci.yml gates windows-msvc-build inside CI Verdict")


test_symbol_gate()
test_docker_uses_shared_gate()
test_spv_selection_helper()
test_igpu_targets_and_messages()
test_dual_os_release_bundle_contract()

print()
if failures:
    print("%d CHECK(S) FAILED" % len(failures))
    sys.exit(1)
print("ALL KERNEL PACK GATE CHECKS PASSED!")
