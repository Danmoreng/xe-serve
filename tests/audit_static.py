#!/usr/bin/env python3
"""Permanent static reliability & ABI gate for xe-serve.

Catches:
1. OpenCL macro self-shadowing UB (type var = (var);) after C preprocessing.
2. OpenCL kernel <-> C++ l0_.launch() argument count mismatches (per-file).
3. C++ -Wall -Wextra -Wuninitialized warnings across src/*.cpp.
4. install.sh bash syntax errors.
5. Private host paths or LAN addresses accidentally leaked into public files.
"""
import glob
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def check_macro_self_shadowing():
    bad = []
    for path in sorted(glob.glob(f"{ROOT}/kernels/*.cl")):
        r = subprocess.run(["gcc", "-E", "-P", "-x", "c", path], capture_output=True, text=True)
        hits = re.findall(
            r"\b(?:const\s+)?(?:int|uint|long|ulong|float|ushort|short|char|uchar|half|bool)\s+([A-Za-z_]\w*)\s*=\s*\(?\s*\1\s*\)?\s*[;,]",
            r.stdout,
        )
        if hits:
            bad.append((os.path.basename(path), hits))
    if bad:
        raise AssertionError(f"OpenCL macro self-shadowing detected: {bad}")
    print("[PASS] OpenCL preprocessed macro self-shadowing check (0 issues across all kernels/*.cl)")


def check_kernel_abi():
    k_sigs = {}
    for path in sorted(glob.glob(f"{ROOT}/kernels/*.cl")):
        bn = os.path.basename(path)
        r = subprocess.run(["gcc", "-E", "-P", "-x", "c", path], capture_output=True, text=True)
        for m in re.finditer(r"\b(?:__)?kernel\s+void\s+([A-Za-z_]\w*)\s*\(([^)]*)\)", r.stdout):
            args = [a.strip() for a in m.group(2).split(",") if a.strip()]
            k_sigs[m.group(1)] = (bn, len(args))
    mismatches = []
    checked = 0
    for path in sorted(glob.glob(f"{ROOT}/src/*.cpp")):
        bn = os.path.basename(path)
        txt = open(path).read()
        k_map = {}
        for m in re.finditer(r"(\w+(?:\[\w+\])?)\s*=\s*l0_\.get_kernel\s*\([^,]+,\s*\"([^\"]+)\"", txt):
            k_map[m.group(1)] = m.group(2)
        txt_nc = re.sub(r"//.*", "", txt)
        txt_nc = re.sub(r"/\*.*?\*/", "", txt_nc, flags=re.S)
        for m in re.finditer(r"l0_\.launch\s*\(", txt_nc):
            pos, depth, cur, args = m.end(), 1, [], []
            while pos < len(txt_nc) and depth > 0:
                ch = txt_nc[pos]
                if ch in "([{":
                    depth += 1
                    cur.append(ch)
                elif ch in ")]}":
                    depth -= 1
                    if depth == 0:
                        args.append("".join(cur).strip())
                        break
                    cur.append(ch)
                elif ch == "," and depth == 1:
                    args.append("".join(cur).strip())
                    cur = []
                else:
                    cur.append(ch)
                pos += 1
            if len(args) >= 7:
                kh = args[0].strip()
                n_kargs = len(args) - 7
                kname = k_map.get(kh)
                if kname and kname in k_sigs:
                    checked += 1
                    kfn, exp_n = k_sigs[kname]
                    if n_kargs != exp_n:
                        ln = txt_nc[: m.start()].count("\n") + 1
                        mismatches.append((bn, ln, kh, kname, kfn, n_kargs, exp_n))
    if mismatches:
        raise AssertionError(f"Kernel ABI arg-count mismatches: {mismatches}")
    print(f"[PASS] OpenCL <-> C++ kernel ABI check ({checked} launches verified across {len(k_sigs)} kernels, 0 mismatches)")


def check_cpp_warnings():
    r = subprocess.run(
        ["bash", "-c", f"cd {ROOT} && g++ -std=c++20 -O2 -Wall -Wextra -Wuninitialized -Wno-unused-parameter -Isrc -isystem third_party -fsyntax-only src/*.cpp 2>&1"],
        capture_output=True,
        text=True,
    )
    bad = [l for l in r.stdout.splitlines() if "warning:" in l or "error:" in l]
    if r.returncode != 0 or bad:
        raise AssertionError("C++ warnings/errors:\n" + "\n".join(bad[:30]))
    print("[PASS] C++ -Wall -Wextra -Wuninitialized check (0 warnings)")


def check_install_sh():
    r = subprocess.run(["bash", "-n", f"{ROOT}/install.sh"], capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(f"install.sh syntax error: {r.stderr}")
    print("[PASS] install.sh bash -n syntax check")


def check_privacy():
    pat = re.compile(r"samsung980|/data/sata|192\.168\.", re.I)
    bad = []
    for sub in ("src/*", "kernels/*.cl", "kernels/*.sh", "tests/*.py", "tools/*.py", "README.md", "install.sh"):
        for p in glob.glob(f"{ROOT}/{sub}"):
            if os.path.basename(p) == "audit_static.py":
                continue
            if os.path.isfile(p) and pat.search(open(p, errors="ignore").read()):
                bad.append(os.path.relpath(p, ROOT))
    if bad:
        raise AssertionError(f"Private paths/IPs leaked in: {bad}")
    print("[PASS] Public hygiene & privacy scan (0 leaks)")



def check_h2d_lifetimes():
    bad = []
    for p in sorted(glob.glob(f"{ROOT}/src/*.cpp")):
        lines = open(p).read().splitlines()
        for i, l in enumerate(lines, 1):
            if "h2d(" in l and ".data()" in l:
                window = lines[i - 1 : min(len(lines), i + 8)]
                has_sync = False
                brace_before_sync = False
                for w in window[1:]:
                    if "sync()" in w:
                        has_sync = True
                        break
                    if w.strip().startswith("}"):
                        brace_before_sync = True
                        break
                if brace_before_sync or not has_sync:
                    bad.append(f"{os.path.basename(p)}:{i}: {l.strip()}")
    if bad:
        raise AssertionError("Unsynced async h2d(.data()) local-vector upload(s):\n  " + "\n  ".join(bad))
    print("[PASS] Async h2d(.data()) lifetime check (0 unsynced local-vector DMA uploads)")


if __name__ == "__main__":
    check_macro_self_shadowing()
    check_kernel_abi()
    check_cpp_warnings()
    check_install_sh()
    check_privacy()
    check_h2d_lifetimes()
    print("ALL STATIC STABILITY GATES PASSED!")
