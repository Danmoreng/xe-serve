#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Permanent static reliability, ABI, modularity & hygiene gates for xe-serve.

Catches:
1. OpenCL macro self-shadowing UB (type var = (var);) after C preprocessing.
2. Full-surface OpenCL kernel <-> C++ .launch() ABI argument-count check across src/*.{cpp,hpp} (G1, >= 90% coverage).
3. Duplicate preprocessed __kernel symbol names across distinct kernels/*.cl files (G7).
4. VER-019 _decode128 spill-coverage gate across kernels/build_all.sh and src/*.cpp.
5. C++ -Wall -Wextra -Wuninitialized warnings across src/*.cpp.
6. install.sh bash syntax errors.
7. Private host paths, LAN addresses, or coding-agent attribution leaked into public files.
8. Async h2d(.data()) host-vector lifetimes across src/*.{cpp,hpp}.
9. Zero-sync decode hot-path gate on recorded step bodies and xe-hot-decode regions (G2).
10. Header modularity & mega-header ratchet budget + qwen4_model.hpp include containment (G6).
11. Docker build context, LICENSE and NOTICE in the runtime image, kernel-file count and version parity.
12. Every tests/test_*.cpp and tests/test_*.py is run by CI (via tests/cpu_suites.py) or excluded with a reason.
13. SPDX license header on every tracked source file (fix: python3 tests/add_spdx_headers.py).
14. xe-core v2 header contract: no vtable outside IDraftPipeline, no model/heavy includes, CPU suite.
15. Doc CLI flag & XE_* environment-variable parity against src/ and tools/.
16. Release claim, kernel-pack SHA parity, VRAM-cap provenance & release bench version-tuple ordering.
17. Concise evergreen README.md, translations, docs/CASCADIA.md & issue-template onboarding hygiene.
18. Intel IGC dot_acc_sat non-uniform uchar4 constant miscompile hazard.
19. Intel IGC intel_sub_group_2d_block_{write,read} vector-pointer cast miscompile hazard (libigc2 2.28.4 / ze_info 1.73).
20. Raw host sleep gate across src/** (sleep_for/sleep_until/usleep/nanosleep outside the audited pidfd fallback).
21. Raw zeMemFree / zeMemAllocDevice gate across src/** (must route through L0Runtime so kernel_dispatch_cache_ is always invalidated).
22. No std::string construction from env_str(), which returns nullptr when the variable is unset.
"""
import argparse
import ast
import concurrent.futures
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import add_spdx_headers  # noqa: E402

_AUDIT_JOBS = None
_GCC_E_CACHE = {}


def _mem_avail_gb():
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            info = fh.read()
        for key in ("MemAvailable:", "MemTotal:"):
            m = re.search(rf"^{key}\s+(\d+)\s+kB$", info, re.M)
            if m:
                return int(m.group(1)) / (1024.0 * 1024.0)
    except OSError:
        pass
    return 0.0


def _default_jobs(mem_gb_per_job=2.0):
    if _AUDIT_JOBS is not None and _AUDIT_JOBS > 0:
        return _AUDIT_JOBS
    cpus = os.cpu_count() or 2
    avail = _mem_avail_gb()
    if avail > 0 and mem_gb_per_job > 0:
        mem_cap = max(1, int(avail // mem_gb_per_job))
        return max(1, min(cpus, mem_cap))
    return max(1, cpus)


def _gcc_e_key(path, defs=()):
    return (os.path.abspath(path), tuple(defs))


def _run_gcc_e(path, defs=()):
    r = subprocess.run(["gcc", "-E", "-P", "-x", "c", *defs, path], capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr


def _warm_gcc_e(pairs, jobs=None):
    todo = []
    seen = set()
    for path, defs in pairs:
        key = _gcc_e_key(path, defs)
        if key not in _GCC_E_CACHE and key not in seen:
            seen.add(key)
            todo.append((key, path, tuple(defs)))
    if not todo:
        return
    workers = max(1, min(len(todo), jobs or _default_jobs(mem_gb_per_job=0.25)))
    if workers == 1:
        for key, path, defs in todo:
            _GCC_E_CACHE[key] = _run_gcc_e(path, defs)
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_run_gcc_e, path, defs): key for key, path, defs in todo}
        for fut in concurrent.futures.as_completed(futs):
            _GCC_E_CACHE[futs[fut]] = fut.result()


def _gcc_e(path, defs=()):
    key = _gcc_e_key(path, defs)
    if key not in _GCC_E_CACHE:
        _GCC_E_CACHE[key] = _run_gcc_e(path, tuple(defs))
    return _GCC_E_CACHE[key]


def _all_cl_preprocess_pairs():
    cl_paths = sorted(glob.glob(f"{ROOT}/kernels/*.cl"))
    cl_flags = {}
    for _stem, cl_file, opts, *_ in _parse_build_all_targets():
        defs = tuple(tok for tok in opts.split() if tok.startswith("-D"))
        cl_flags.setdefault(cl_file, set()).add(defs)
    pairs = []
    for path in cl_paths:
        bn = os.path.basename(path)
        pairs.append((path, ()))
        for defs in sorted(cl_flags.get(bn, {()})):
            pairs.append((path, defs))
    return pairs


def check_macro_self_shadowing():
    cl_paths = sorted(glob.glob(f"{ROOT}/kernels/*.cl"))
    _warm_gcc_e([(p, ()) for p in cl_paths])
    bad = []
    for path in cl_paths:
        _rc, stdout, _stderr = _gcc_e(path, ())
        hits = re.findall(
            r"\b(?:const\s+)?(?:int|uint|long|ulong|float|ushort|short|char|uchar|half|bool)\s+([A-Za-z_]\w*)\s*=\s*\(?\s*\1\s*\)?\s*[;,]",
            stdout,
        )
        if hits:
            bad.append((os.path.basename(path), hits))
    if bad:
        raise AssertionError(f"OpenCL macro self-shadowing detected: {bad}")
    print("[PASS] OpenCL preprocessed macro self-shadowing check (0 issues across all kernels/*.cl)")


_CL_KERNEL_CACHE = None


def _collect_cl_kernels():
    """Preprocess all kernels/*.cl across every TARGETS -D flag set (cached per process)."""
    global _CL_KERNEL_CACHE
    if _CL_KERNEL_CACHE is not None:
        return _CL_KERNEL_CACHE
    k_sigs = {}
    by_file = {}
    cl_flags = {}
    for _stem, cl_file, opts, *_ in _parse_build_all_targets():
        defs = [tok for tok in opts.split() if tok.startswith("-D")]
        cl_flags.setdefault(cl_file, set()).add(tuple(defs))
    cl_paths = sorted(glob.glob(f"{ROOT}/kernels/*.cl"))
    _warm_gcc_e(
        [(path, defs) for path in cl_paths for defs in sorted(cl_flags.get(os.path.basename(path), {()}))]
    )
    for path in cl_paths:
        bn = os.path.basename(path)
        file_kernels = set()
        for defs in sorted(cl_flags.get(bn, {()})):
            rc, stdout, stderr = _gcc_e(path, defs)
            if rc != 0:
                raise AssertionError(f"gcc preprocessing failed for {bn} ({defs}): {stderr[-500:]}")
            for m in re.finditer(r"\b(?:__)?kernel\s+void\s+([A-Za-z_]\w*)\s*\(([^)]*)\)", stdout):
                args = [a.strip() for a in m.group(2).split(",") if a.strip()]
                k_sigs[m.group(1)] = (bn, len(args))
                file_kernels.add(m.group(1))
        by_file[bn] = sorted(file_kernels)
    _CL_KERNEL_CACHE = (k_sigs, by_file)
    return _CL_KERNEL_CACHE


def check_duplicate_cl_kernels():
    """G7: verify zero preprocessed __kernel symbol names collide across distinct kernels/*.cl files."""
    k_sigs, by_file = _collect_cl_kernels()
    seen = {}
    collisions = []
    for bn, knames in sorted(by_file.items()):
        for kn in knames:
            if kn in seen and seen[kn] != bn:
                collisions.append((kn, seen[kn], bn))
            else:
                seen[kn] = bn
    if collisions:
        raise AssertionError(f"Duplicate preprocessed __kernel names across distinct .cl files: {collisions[:30]}")
    print(f"[PASS] G7 OpenCL duplicate __kernel symbol check ({len(k_sigs)} unique kernels across {len(by_file)} .cl files, 0 collisions)")


def _src_family(bn):
    for prefix, fam in (
        ("deepseek_v41", "dsv41"),
        ("dsv41", "dsv41"),
        ("glm5", "glm5"),
        ("nemochonk", "nemochonk"),
        ("qwen4", "qwen4"),
        ("qwen3", "qwen3"),
        ("gemma4", "gemma4"),
        ("nemotron_h", "nemotron_h"),
        ("inkling2", "inkling2"),
        ("llama", "llama"),
        ("exl3", "exl3"),
    ):
        if bn.startswith(prefix):
            return fam
    return bn


def _extract_brace_block(txt, open_pos):
    depth = 0
    for i in range(open_pos, len(txt)):
        ch = txt[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return txt[open_pos : i + 1], i + 1
    return "", open_pos


def _split_top_level(expr, sep=","):
    parts, cur, depth = [], [], 0
    for ch in expr:
        if ch in "([{":
            depth += 1
            cur.append(ch)
        elif ch in ")]}":
            depth -= 1
            cur.append(ch)
        elif ch == sep and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur).strip())
    return parts


def check_kernel_abi():
    """G1: full-surface OpenCL <-> C++ kernel ABI check across src/*.cpp and src/*.hpp."""
    k_sigs, _ = _collect_cl_kernels()

    src_paths = sorted(glob.glob(f"{ROOT}/src/*.cpp") + glob.glob(f"{ROOT}/src/*.hpp"))
    texts = {}
    for path in src_paths:
        texts[os.path.basename(path)] = strip_cpp_comments(open(path).read())

    # Pass 1: gather per-file, family-scoped, and struct-typed kernel handle maps.
    file_kmap = {}
    file_amap = {}
    file_tail_kmap = {}
    file_tail_amap = {}
    file_selectors = {}
    family_member_kmap = {}
    family_arr_kmap = {}
    global_k_member_map = {}
    global_k_arr_map = {}
    struct_field_kmap = {}
    struct_field_amap = {}
    missing_literals = []

    lhs_pat = r"([A-Za-z_][\w.]*(?:\[[^\]]+\])?)"
    rt_pat = r"(?:[A-Za-z_]\w*(?:\.|->))?(?:l0_|rt_|rt|l0)(?:\.|->)"

    for bn, nc in texts.items():
        fam = _src_family(bn)
        kmap, amap = {}, {}
        tail_kmap, tail_amap = {}, {}

        # Verify every literal get_kernel / try_get_kernel name exists in kernels/*.cl.
        for m in re.finditer(r'\b(?:try_)?get_kernel\s*\([^,\n]+,\s*"([A-Za-z0-9_]+)"\s*\)', nc):
            if m.group(1) not in k_sigs:
                ln = nc[: m.start()].count("\n") + 1
                missing_literals.append((bn, ln, m.group(1)))

        # Map local variable types for known kernel structs (e.g. Dsv41MoePrefillKernels kp;).
        var_struct_type = {}
        for m in re.finditer(r"\b([A-Z]\w*Kernels)\s*(?:const\s*)?[&*]?\s*(\w+)\b", nc):
            var_struct_type[m.group(2)] = m.group(1)

        # String literal constants and prefix-concatenated string locals (kept positional so reused `nm` locals never collide).
        str_exact_defs = []
        str_prefix_defs = []
        for m in re.finditer(r'\b(?:const\s+char\s*\*|constexpr\s+const\s+char\s*\*|(?:const\s+)?std::string)\s+(\w+)\s*=\s*"([A-Za-z0-9_]+)"\s*;', nc):
            str_exact_defs.append((m.start(), m.group(1), m.group(2)))
        for m in re.finditer(r'\b(?:const\s+)?std::string\s+(\w+)\s*=\s*(?:std::string\s*\(\s*)?"([A-Za-z0-9_]+)"\s*\)?\s*\+', nc):
            str_prefix_defs.append((m.start(), m.group(1), m.group(2)))

        def nearest_str(defs_list, vn, pos, max_dist=1000000):
            best = None
            for dpos, dname, dval in defs_list:
                if dname == vn and dpos < pos and pos - dpos <= max_dist:
                    best = dval
            return best

        # Local lambda wrappers (1- or 2-arg get_kernel helpers, and 2-arg kernel selectors like kd(k256, k128)).
        wrappers_1arg = set()
        wrappers_2arg = set()
        selectors_2arg = set()
        for m in re.finditer(r"\bauto\s+(\w+)\s*=\s*\[[^\]]*\]\s*\(([^)]*)\)\s*(?:->\s*[^{]+)?\{", nc):
            wname = m.group(1)
            params = [p.strip() for p in m.group(2).split(",") if p.strip()]
            body, _ = _extract_brace_block(nc, m.end() - 1)
            if re.search(r"\b(?:try_)?get_kernel\s*\(", body):
                if len(params) == 1:
                    wrappers_1arg.add(wname)
                elif len(params) == 2:
                    wrappers_2arg.add(wname)
            elif len(params) == 2 and all("ze_kernel_handle_t" in p for p in params):
                selectors_2arg.add(wname)
        file_selectors[bn] = selectors_2arg

        def reg(lhs, knames):
            if not knames:
                return
            lhs = lhs.strip()
            m_arr = re.fullmatch(r"([A-Za-z_][\w.]*)\s*\[[^\]]*\]", lhs)
            if m_arr:
                base = m_arr.group(1)
                amap.setdefault(base, set()).update(knames)
                tail = base.split(".")[-1]
                tail_amap.setdefault(tail, set()).update(knames)
                family_arr_kmap.setdefault((fam, tail), set()).update(knames)
                if tail.startswith("k_") and tail.endswith("_"):
                    global_k_arr_map.setdefault(tail, set()).update(knames)
                if "." in base:
                    obj, fld = base.split(".", 1)
                    st = var_struct_type.get(obj)
                    if st:
                        struct_field_amap.setdefault((st, fld), set()).update(knames)
            else:
                kmap.setdefault(lhs, set()).update(knames)
                tail = lhs.split(".")[-1]
                tail_kmap.setdefault(tail, set()).update(knames)
                family_member_kmap.setdefault((fam, tail), set()).update(knames)
                if tail.startswith("k_") and tail.endswith("_"):
                    global_k_member_map.setdefault(tail, set()).update(knames)
                if "." in lhs:
                    obj, fld = lhs.split(".", 1)
                    st = var_struct_type.get(obj)
                    if st:
                        struct_field_kmap.setdefault((st, fld), set()).update(knames)

        def match_prefix(pref):
            direct = {k for k in k_sigs if k.startswith(pref) and "_" not in k[len(pref):]}
            return direct if direct else {k for k in k_sigs if k.startswith(pref)}

        # Pattern 1: direct or zero_spill-wrapped get_kernel(..., "exact")
        for m in re.finditer(
            lhs_pat + r'\s*=\s*(?:(?:assert_)?zero_spill\s*\(\s*)?' + rt_pat
            + r'(?:try_)?get_kernel\s*\([^,;]+,\s*"([A-Za-z0-9_]+)"\s*\)',
            nc,
        ):
            reg(m.group(1), {m.group(2)})

        # Pattern 2: direct or zero_spill-wrapped get_kernel(..., "prefix" + ...)
        for m in re.finditer(
            lhs_pat + r'\s*=\s*(?:(?:assert_)?zero_spill\s*\(\s*)?' + rt_pat
            + r'(?:try_)?get_kernel\s*\([^,;]+,\s*(?:std::string\s*\(\s*)?"([A-Za-z0-9_]+)"\s*\)?\s*\+',
            nc,
        ):
            reg(m.group(1), match_prefix(m.group(2)))

        # Pattern 3: direct or zero_spill-wrapped get_kernel(..., str_var)
        if str_exact_defs or str_prefix_defs:
            for m in re.finditer(
                lhs_pat + r"\s*=\s*(?:(?:assert_)?zero_spill\s*\(\s*)?" + rt_pat
                + r"(?:try_)?get_kernel\s*\([^,;]+,\s*(?:std::string\s*\(\s*)?([A-Za-z_]\w*)\s*\)?\s*\)",
                nc,
            ):
                vn = m.group(2)
                ex = nearest_str(str_exact_defs, vn, m.start())
                if ex:
                    reg(m.group(1), {ex})
                else:
                    pref = nearest_str(str_prefix_defs, vn, m.start(), max_dist=1200)
                    if pref:
                        reg(m.group(1), match_prefix(pref))

        # Pattern 4: 1-arg lambda wrappers: lhs = kg("name") or lhs = kd128_try(kVar)
        if wrappers_1arg:
            wpat = "|".join(re.escape(w) for w in sorted(wrappers_1arg))
            for m in re.finditer(
                lhs_pat + r'\s*=\s*(?:' + wpat + r')\s*\(\s*(?:"([A-Za-z0-9_]+)"|([A-Za-z_]\w*))\s*\)',
                nc,
            ):
                kn = m.group(2) or (nearest_str(str_exact_defs, m.group(3), m.start()) if m.group(3) else None)
                if kn:
                    reg(m.group(1), {kn})
            for m in re.finditer(
                lhs_pat + r'\s*=\s*(?:' + wpat + r')\s*\(\s*(?:std::string\s*\(\s*)?"([A-Za-z0-9_]+)"\s*\)?\s*\+',
                nc,
            ):
                reg(m.group(1), match_prefix(m.group(2)))

        # Pattern 5: 2-arg lambda wrappers: lhs = zero_spill(mod, "name") or zero_spill(mod, "prefix" + ...)
        if wrappers_2arg:
            wpat = "|".join(re.escape(w) for w in sorted(wrappers_2arg))
            for m in re.finditer(
                lhs_pat + r'\s*=\s*(?:' + wpat + r')\s*\([^,;]+,\s*"([A-Za-z0-9_]+)"\s*\)',
                nc,
            ):
                reg(m.group(1), {m.group(2)})
            for m in re.finditer(
                lhs_pat + r'\s*=\s*(?:' + wpat + r')\s*\([^,;]+,\s*(?:std::string\s*\(\s*)?"([A-Za-z0-9_]+)"\s*\)?\s*\+',
                nc,
            ):
                reg(m.group(1), match_prefix(m.group(2)))

        # Pattern 6: field propagation for known kernel structs (e.g. kp.gemm = k_dp_gemm_grp_; or kp.actq = exk.moe_actq;)
        for obj, st in var_struct_type.items():
            for m in re.finditer(r"\b" + re.escape(obj) + r"\.(\w+)\s*=\s*([^;]+);", nc):
                fld, rhs = m.group(1), m.group(2).strip()
                if rhs in kmap:
                    struct_field_kmap.setdefault((st, fld), set()).update(kmap[rhs])
                elif rhs in amap:
                    struct_field_amap.setdefault((st, fld), set()).update(amap[rhs])
                elif "." in rhs:
                    rtail = rhs.split(".")[-1]
                    if rtail in tail_kmap:
                        struct_field_kmap.setdefault((st, fld), set()).update(tail_kmap[rtail])
                    elif rtail in tail_amap:
                        struct_field_amap.setdefault((st, fld), set()).update(tail_amap[rtail])
                km_lit = re.fullmatch(r'K\("(\w+)"\)', rhs)
                if km_lit:
                    struct_field_kmap.setdefault((st, fld), set()).add(km_lit.group(1))

        file_kmap[bn] = kmap
        file_amap[bn] = amap
        file_tail_kmap[bn] = tail_kmap
        file_tail_amap[bn] = tail_amap

    # Pass 2: resolve every static .launch(...) site across src/*.{cpp,hpp}.
    mismatches = []
    checked = 0
    total_launches = 0

    def _same_arity(cands):
        valid = {kn for kn in cands if kn in k_sigs}
        if valid and len({k_sigs[kn][1] for kn in valid}) == 1:
            return valid
        return set()

    def resolve_expr(bn, expr, local_aliases, var_struct_type):
        expr = expr.strip()
        while expr.startswith("(") and expr.endswith(")"):
            d, ok = 0, True
            for i, ch in enumerate(expr):
                if ch == "(":
                    d += 1
                elif ch == ")":
                    d -= 1
                if d == 0 and i < len(expr) - 1:
                    ok = False
                    break
            if ok:
                expr = expr[1:-1].strip()
            else:
                break

        # Ternary: cond ? a : b (if one side is nullptr/NULL/0, resolve the non-null branch).
        d, qpos, cpos = 0, -1, -1
        for i, ch in enumerate(expr):
            if ch in "([{":
                d += 1
            elif ch in ")]}":
                d -= 1
            elif d == 0:
                if ch == "?" and qpos == -1:
                    qpos = i
                elif ch == ":" and qpos != -1 and cpos == -1:
                    cpos = i
        if qpos != -1 and cpos != -1:
            e1 = expr[qpos + 1 : cpos].strip()
            e2 = expr[cpos + 1 :].strip()
            nulls = {"nullptr", "NULL", "0"}
            if e1 in nulls:
                return resolve_expr(bn, e2, local_aliases, var_struct_type)
            if e2 in nulls:
                return resolve_expr(bn, e1, local_aliases, var_struct_type)
            b1 = resolve_expr(bn, e1, local_aliases, var_struct_type)
            b2 = resolve_expr(bn, e2, local_aliases, var_struct_type)
            return (b1 | b2) if (b1 and b2) else set()

        # K("name") macro
        km = re.fullmatch(r'K\("(\w+)"\)', expr)
        if km:
            return {km.group(1)}

        # Selector lambda call: kd(k256, k128)
        m_call = re.fullmatch(r"([A-Za-z_]\w*)\s*\((.+)\)", expr)
        if m_call and m_call.group(1) in file_selectors.get(bn, set()):
            cargs = _split_top_level(m_call.group(2))
            if len(cargs) == 2:
                b1 = resolve_expr(bn, cargs[0], local_aliases, var_struct_type)
                b2 = resolve_expr(bn, cargs[1], local_aliases, var_struct_type)
                return (b1 | b2) if (b1 and b2) else (b1 or b2)

        # Static struct array-helper call: StructKernels::i8_kernel(k.strip, bits2)
        m_sh = re.fullmatch(r"([A-Z]\w*Kernels)::\w+\s*\(\s*([A-Za-z_][\w.]*)\s*,.*\)", expr)
        if m_sh:
            st = m_sh.group(1)
            fld = m_sh.group(2).split(".")[-1]
            if (st, fld) in struct_field_amap:
                return struct_field_amap[(st, fld)]

        # Member helper call: k.dec_kernel(bits2) -> look up struct's dec / dec_b3
        m_mh = re.fullmatch(r"([A-Za-z_]\w*)\.dec_kernel\s*\(.*\)", expr)
        if m_mh and m_mh.group(1) in var_struct_type:
            st = var_struct_type[m_mh.group(1)]
            cands = set()
            cands.update(struct_field_amap.get((st, "dec"), set()))
            cands.update(struct_field_kmap.get((st, "dec_b2"), set()))
            cands.update(struct_field_kmap.get((st, "dec_b3"), set()))
            if cands:
                return cands

        if expr in local_aliases:
            return local_aliases[expr]

        fam = _src_family(bn)
        kmap = file_kmap[bn]
        amap = file_amap[bn]

        if expr in kmap:
            return kmap[expr]

        # Indexed array: base[idx]
        m_arr = re.fullmatch(r"([A-Za-z_][\w.->]*)\s*\[.+\]", expr)
        if m_arr:
            base = m_arr.group(1).replace("->", ".")
            if base in amap:
                return amap[base]
            if "." in base:
                obj, fld = base.split(".", 1)
                st = var_struct_type.get(obj)
                if st and (st, fld) in struct_field_amap:
                    return struct_field_amap[(st, fld)]
            tail = base.split(".")[-1]
            if tail in file_tail_amap[bn]:
                return file_tail_amap[bn][tail]
            if (fam, tail) in family_arr_kmap:
                res = _same_arity(family_arr_kmap[(fam, tail)])
                if res:
                    return res
            if tail in global_k_arr_map:
                res = _same_arity(global_k_arr_map[tail])
                if res:
                    return res

        # Member access: obj.field / obj->field
        norm = expr.replace("->", ".")
        if norm in kmap:
            return kmap[norm]
        if "." in norm:
            obj, fld = norm.split(".", 1)
            st = var_struct_type.get(obj)
            if st and (st, fld) in struct_field_kmap:
                return struct_field_kmap[(st, fld)]
            tail = norm.split(".")[-1]
            if tail in file_tail_kmap[bn]:
                return file_tail_kmap[bn][tail]
            if (fam, tail) in family_member_kmap:
                res = _same_arity(family_member_kmap[(fam, tail)])
                if res:
                    return res
            if tail in global_k_member_map:
                res = _same_arity(global_k_member_map[tail])
                if res:
                    return res
        else:
            if (fam, expr) in family_member_kmap:
                res = _same_arity(family_member_kmap[(fam, expr)])
                if res:
                    return res
            if expr in global_k_member_map:
                res = _same_arity(global_k_member_map[expr])
                if res:
                    return res
        return set()

    for bn, nc in texts.items():
        var_struct_type = {}
        for m in re.finditer(r"\b([A-Z]\w*Kernels)\s*(?:const\s*)?[&*]?\s*(\w+)\b", nc):
            var_struct_type[m.group(2)] = m.group(1)
        local_decls = list(
            re.finditer(r"\b(?:const\s+)?(?:ze_kernel_handle_t|auto)\s+(\w+)\s*=\s*([^;]+);", nc)
        )
        for m in re.finditer(rt_pat + r"launch\s*\(", nc):
            pos, depth, cur, args = m.end(), 1, [], []
            while pos < len(nc) and depth > 0:
                ch = nc[pos]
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
                total_launches += 1
                kh = args[0].strip()
                n_kargs = len(args) - 7
                local_aliases = {}
                for dm in local_decls:
                    if m.start() - 8000 <= dm.start() < m.start():
                        res = resolve_expr(bn, dm.group(2).strip(), local_aliases, var_struct_type)
                        if res:
                            local_aliases[dm.group(1)] = res
                knames = resolve_expr(bn, kh, local_aliases, var_struct_type)
                valid_knames = {kn for kn in knames if kn in k_sigs}
                if valid_knames:
                    checked += 1
                    exp_counts = {k_sigs[kn][1] for kn in valid_knames}
                    if any(c != n_kargs for c in exp_counts):
                        ln = nc[: m.start()].count("\n") + 1
                        sample_kn = sorted(valid_knames)[0]
                        kfn, exp_n = k_sigs[sample_kn]
                        mismatches.append((bn, ln, kh, sample_kn, kfn, n_kargs, sorted(exp_counts)))

    coverage = (100.0 * checked / total_launches) if total_launches else 0.0
    if missing_literals:
        raise AssertionError(f"Literal get_kernel/try_get_kernel names not found in kernels/*.cl: {missing_literals}")
    if mismatches:
        raise AssertionError(f"Kernel ABI arg-count mismatches: {mismatches}")
    if coverage < 90.0:
        raise AssertionError(
            f"G1 kernel ABI verified launch coverage regressed below 90%: {checked}/{total_launches} ({coverage:.1f}%)"
        )
    print(
        f"[PASS] G1 OpenCL <-> C++ kernel ABI check ({checked}/{total_launches} launches = {coverage:.1f}% verified across {len(k_sigs)} kernels, 0 mismatches, 0 missing literal lookups)"
    )


def strip_cpp_comments(txt):
    txt = re.sub(r"//.*", "", txt)
    return re.sub(r"/\*.*?\*/", "", txt, flags=re.S)


def _parse_build_all_targets():
    txt = open(os.path.join(ROOT, "kernels", "build_all.sh")).read()
    start = txt.index("TARGETS = [") + len("TARGETS = ")
    depth = 0
    end = None
    for i, ch in enumerate(txt[start:], start):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end is None:
        raise AssertionError("Could not parse TARGETS table in kernels/build_all.sh")
    try:
        return ast.literal_eval(txt[start:end])
    except Exception as e:
        raise AssertionError(f"Could not literal-eval TARGETS in kernels/build_all.sh: {e}")


def _preprocessed_kernel_names(cl_path):
    rc, stdout, stderr = _gcc_e(cl_path, ())
    if rc != 0:
        raise AssertionError(f"gcc preprocessing failed for {cl_path}: {stderr[-500:]}")
    return sorted(set(re.findall(r"\b(?:__)?kernel\s+void\s+([A-Za-z_]\w*)\s*\(", stdout)))


def check_decode128_spill_coverage():
    """VER-019: every built kernel must have spill coverage, and every kernel loaded from a
    filtered *_decode128 module in src/*.cpp must match that module's 128-GRF 0-spill prefix tuple."""
    targets = _parse_build_all_targets()
    check_all_files = {cl_file for _stem, cl_file, _opts, _n, check_all, _pref in targets if check_all}
    prefixes_by_stem = {
        stem: tuple(pref or ())
        for stem, _cl, _opts, _n, check_all, pref in targets
        if not check_all
    }
    _warm_gcc_e(
        [(os.path.join(ROOT, "kernels", cl_file), ()) for _s, cl_file, _o, _n, check_all, pref in targets if not check_all and pref]
    )
    preprocessed = {}
    bad = []
    for stem, cl_file, _opts, _expected_n, check_all, prefixes in targets:
        if check_all:
            continue
        if not prefixes:
            bad.append(f"{stem}: check_all=False without a prefix tuple")
            continue
        path = os.path.join(ROOT, "kernels", cl_file)
        if cl_file not in preprocessed:
            preprocessed[cl_file] = _preprocessed_kernel_names(path)
        if not any(any(k.startswith(p) for p in prefixes) for k in preprocessed[cl_file]):
            bad.append(f"{stem}: prefix tuple matches zero kernels in {cl_file}")
        if cl_file not in check_all_files:
            for kname in preprocessed[cl_file]:
                if not any(kname.startswith(p) for p in prefixes):
                    bad.append(f"{stem}:{cl_file}:{kname}: kernel has neither check_all=True nor _decode128 prefix coverage")

    # Parse every get_kernel(mod_var, "kname") whose mod_var was loaded from a *_decode128 stem
    dispatched_checked = 0
    for cpp in sorted(glob.glob(os.path.join(ROOT, "src", "*.cpp"))):
        txt = open(cpp).read()
        mod_to_stem = {}
        for m in re.finditer(r'(\w+)\s*=\s*[^;\n]*load_module\s*\([^;\n]*"([A-Za-z0-9_]+_decode128)"', txt):
            mod_to_stem[m.group(1)] = m.group(2)
        if not mod_to_stem:
            continue
        for m in re.finditer(r'get_kernel\s*\(\s*(\w+)\s*,\s*"([A-Za-z0-9_]+)"', txt):
            mod_var, kname = m.group(1), m.group(2)
            stem = mod_to_stem.get(mod_var)
            if not stem or stem not in prefixes_by_stem:
                continue
            dispatched_checked += 1
            if not any(kname.startswith(p) for p in prefixes_by_stem[stem]):
                bad.append(f"{os.path.basename(cpp)}:{stem}:{kname}: dispatched from _decode128 without prefix-tuple spill coverage")

    if bad:
        raise AssertionError(
            "VER-019 _decode128 spill-coverage hole(s):\n  " + "\n  ".join(bad[:80])
        )
    print(f"[PASS] VER-019 _decode128 spill-coverage gate ({len(prefixes_by_stem)} filtered builds, {dispatched_checked} dispatched _decode128 lookups covered)")


def _check_single_cpp_warnings(cpp_path):
    cxx = os.environ.get("CXX") or "g++"
    r = subprocess.run(
        [cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Wuninitialized",
         "-Wno-unused-parameter", "-Isrc", "-fsyntax-only", cpp_path],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    bad = [l for l in r.stdout.splitlines() if "warning:" in l or "error:" in l]
    return cpp_path, r.returncode, bad


def check_cpp_warnings(jobs=None):
    cpp_files = sorted(glob.glob(f"{ROOT}/src/*.cpp"))
    workers = max(1, min(len(cpp_files), jobs or _default_jobs(mem_gb_per_job=2.0)))
    # Run largest TUs first so long engine files start at t=0 and don't create a straggler tail.
    ordered = sorted(cpp_files, key=lambda p: os.path.getsize(p), reverse=True)
    results = {}
    if workers == 1:
        for p in ordered:
            path, rc, lines = _check_single_cpp_warnings(p)
            results[path] = (rc, lines)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for path, rc, lines in pool.map(_check_single_cpp_warnings, ordered):
                results[path] = (rc, lines)
    bad = []
    failed = False
    for p in cpp_files:
        rc, lines = results[p]
        if rc != 0:
            failed = True
        bad.extend(lines)
    if failed or bad:
        raise AssertionError("C++ warnings/errors:\n" + "\n".join(bad[:30]))
    print(f"[PASS] C++ -Wall -Wextra -Wuninitialized check (0 warnings, {len(cpp_files)} files, jobs={workers})")


def check_install_sh():
    r = subprocess.run(["bash", "-n", f"{ROOT}/install.sh"], capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(f"install.sh syntax error: {r.stderr}")
    print("[PASS] install.sh bash -n syntax check")


def check_privacy():
    private_leak = re.compile(
        r"samsung980|/data/sata"
        r"|(?<![\d.])(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
        r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|100\.\d{1,3}\.\d{1,3}\.\d{1,3})(?![\d.])",
        re.I,
    )
    agent_attribution = re.compile(
        r"\bopus(?:\s|_|-)?5(?:\.\d+)?\b"
        r"|\bsonnet(?:\s|_|-)?5(?:\.\d+)?\b"
        r"|\bswe(?:\s|_|-)?2(?:\.\d+)?\b"
        r"|\bgemini(?:\s|_|-)?4(?:\.\d+)?\b"
        r"|\bdevin\b"
        r"|\bt3(?:\s|_|-)?code\b",
        re.I,
    )
    public_model_name_exception = re.compile(r"\bglm(?:\s|_|-)?5\.3[\s-]*flash\b", re.I)
    internal_host_phrase = re.compile(r"\blab\s+host\b|\btest\s+host\b", re.I)
    checks = (
        ("private path/IP", private_leak),
        ("coding-agent attribution", agent_attribution),
        ("internal host wording", internal_host_phrase),
    )
    binary_exts = {
        ".bin", ".spv", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".safetensors", ".gguf",
        ".woff", ".woff2", ".zip", ".tar", ".gz",
    }

    r = subprocess.run(["git", "-C", ROOT, "ls-files"], capture_output=True, text=True)
    if r.returncode == 0:
        rels = [line for line in r.stdout.splitlines() if line]
    else:
        rels = []
        for dirpath, dirnames, filenames in os.walk(ROOT):
            dirnames[:] = [d for d in dirnames if d not in {".git", "build"}]
            for filename in filenames:
                rels.append(os.path.relpath(os.path.join(dirpath, filename), ROOT))

    bad = []
    scanned = 0
    for rel in sorted(set(rels)):
        if rel == "tests/audit_static.py" or os.path.splitext(rel)[1].lower() in binary_exts:
            continue
        path = os.path.join(ROOT, rel)
        if not os.path.isfile(path):
            continue
        try:
            data = open(path, "rb").read()
        except OSError:
            continue
        if b"\0" in data[:8192]:
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            continue
        scanned += 1
        for lineno, line in enumerate(text.splitlines(), 1):
            for label, rx in checks:
                scan_line = line
                if label == "coding-agent attribution":
                    scan_line = public_model_name_exception.sub("", scan_line)
                if rx.search(scan_line):
                    bad.append(f"{rel}:{lineno}: {label}: {line.strip()[:140]}")
    if bad:
        raise AssertionError("Public hygiene/privacy scan failures:\n  " + "\n  ".join(bad[:40]))
    print(f"[PASS] Public hygiene & privacy scan (0 leaks across {scanned} tracked text files)")


def check_h2d_lifetimes():
    bad = []
    scanned = 0
    for p in sorted(glob.glob(f"{ROOT}/src/*.cpp") + glob.glob(f"{ROOT}/src/*.hpp")):
        scanned += 1
        lines = open(p).read().splitlines()
        for i, l in enumerate(lines, 1):
            if "h2d(" in l and ".data()" in l:
                if "h2d-batch-synced" in l:
                    # Caller-owned snapshot batch upload: require a sync() within the next 60 lines before return.
                    tail = lines[i : min(len(lines), i + 60)]
                    if not any("sync()" in w for w in tail):
                        bad.append(f"{os.path.basename(p)}:{i}: {l.strip()}")
                    continue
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
    print(f"[PASS] Async h2d(.data()) lifetime check (0 unsynced local-vector DMA uploads across {scanned} src/*.{{cpp,hpp}} files)")


def _blank_cpp_comments_and_strings(txt):
    """Replace comment and string/char literal contents with spaces while preserving exact length & newlines."""
    return re.sub(
        r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
        lambda m: "".join("\n" if c == "\n" else " " for c in m.group(0)),
        txt,
    )


def check_qwen38_gpu_test_abi():
    """Regression gate for the GPU-only Qwen3.8/Flash-Next conformance harness."""
    k_sigs, _ = _collect_cl_kernels()
    path = os.path.join(ROOT, "tests", "test_qwen38_kernels_gpu.cpp")
    nc = strip_cpp_comments(open(path).read())
    fn_starts = [m.start() for m in re.finditer(r"^static void \w+\s*\(", nc, re.M)]
    assigns = {}
    for m in re.finditer(r"\b(?:ze_kernel_handle_t|auto)\s+(\w+)\s*=\s*d\.rt\.get_kernel\s*\(([^,\n]+),\s*\"([A-Za-z0-9_]+)\"\s*\)", nc):
        assigns.setdefault(m.group(1), []).append((m.start(), m.group(2), m.group(3)))
    mismatches, shape_bad, checked = [], [], 0
    for m in re.finditer(r"d\.rt\.launch\s*\(", nc):
        pos, depth, cur, args = m.end(), 1, [], []
        while pos < len(nc) and depth:
            ch = nc[pos]
            if ch in "([{":
                depth += 1; cur.append(ch)
            elif ch in ")]}":
                depth -= 1
                if depth == 0: args.append("".join(cur).strip()); break
                cur.append(ch)
            elif ch == "," and depth == 1:
                args.append("".join(cur).strip()); cur = []
            else:
                cur.append(ch)
            pos += 1
        if len(args) < 7 or not re.fullmatch(r"[A-Za-z_]\w*", args[0].strip()):
            continue
        handle = args[0].strip()
        fn_start = max([x for x in fn_starts if x < m.start()], default=0)
        prior = [x for x in assigns.get(handle, []) if fn_start <= x[0] < m.start()]
        if not prior:
            continue
        _, mod_expr, kn = prior[-1]
        if "old" in mod_expr or kn not in k_sigs:
            continue
        checked += 1
        n_kargs, exp = len(args) - 7, k_sigs[kn][1]
        ln = nc[:m.start()].count("\n") + 1
        if n_kargs != exp:
            mismatches.append((ln, handle, kn, n_kargs, exp))
        if kn == "qwen4_moe_x4_down_red_prerot_sh" and f"16 * ({args[-1].strip()} + 1)" not in args[4]:
            shape_bad.append((ln, kn, args[4], args[-1].strip()))
    if mismatches or shape_bad:
        raise AssertionError(f"Qwen3.8 GPU harness ABI/launch-shape drift: arity={mismatches} shape={shape_bad}")
    print(f"[PASS] Qwen3.8 GPU harness ABI & shared-folded launch-shape check ({checked} current-kernel launches, 0 mismatches)")


def check_hot_decode_no_sync():
    """G2: reject unguarded host sync() calls inside recorded decode step bodies and xe-hot-decode regions."""
    sync_pat = re.compile(r"(?:\.|->)(?:sync|sync_bcs)\s*\(|zeCommandQueueSynchronize|zeEventHostSynchronize")
    recorded_step_bodies = (
        ("gemma4_model.cpp", "Gemma4Engine::enqueue_step_body"),
        ("inkling2_model.cpp", "Inkling2Engine::encode_forward"),
        ("lfm3_model.cpp", "Lfm3Engine::enqueue_step_body"),
        ("llama_model.cpp", "LlamaDenseEngine::enqueue_step_body"),
        ("nemochonk_model.cpp", "void run_mtp_forward"),
        ("nemotron_h_model.cpp", "NemotronHEngine::step_body"),
        ("nemotron_h_model.cpp", "NemotronHEngine::step_rows"),
        ("qwen3_hybrid_model.cpp", "Qwen3HybridEngine::enqueue_step_body"),
        ("qwen4_model.cpp", "Qwen4Engine::enqueue_step_body"),
    )
    bad = []
    checked_fns = 0
    for fn, sym in recorded_step_bodies:
        path = os.path.join(ROOT, "src", fn)
        if not os.path.isfile(path):
            continue
        raw = open(path).read()
        nc = _blank_cpp_comments_and_strings(raw)
        m = re.search(r"\b" + re.escape(sym) + r"\s*\(", nc)
        if not m:
            continue
        open_brace = nc.find("{", m.end())
        if open_brace == -1:
            continue
        body_nc, end_brace = _extract_brace_block(nc, open_brace)
        if not body_nc:
            continue
        body = raw[open_brace + 1 : end_brace]
        checked_fns += 1
        base_ln = raw[:open_brace].count("\n") + 1
        body_lines = body.splitlines()
        for off, line in enumerate(body_lines):
            code = re.sub(r"//.*", "", line)
            if not sync_pat.search(code):
                continue
            if "xe-sync-ok:" in line:
                continue
            # Allow profiling-only sync inside an explicit `if (!profile_enabled_) return;` guard.
            prev_ctx = "\n".join(body_lines[max(0, off - 3) : off + 1])
            if "profile_enabled_" in prev_ctx or "XE_SERVE_TS_PROFILE" in prev_ctx:
                continue
            bad.append(f"{fn}:{base_ln + off} ({sym}): unguarded host sync in hot decode body: {line.strip()[:120]}")

    # Also enforce explicit `// xe-hot-decode-begin` ... `// xe-hot-decode-end` blocks across all src/*.{cpp,hpp}.
    annotated_regions = 0
    for p in sorted(glob.glob(f"{ROOT}/src/*.cpp") + glob.glob(f"{ROOT}/src/*.hpp")):
        bn = os.path.basename(p)
        in_hot = False
        for ln, line in enumerate(open(p).read().splitlines(), 1):
            if "xe-hot-decode-begin" in line:
                in_hot = True
                annotated_regions += 1
                continue
            if "xe-hot-decode-end" in line:
                in_hot = False
                continue
            if in_hot and "xe-sync-ok:" not in line:
                code = re.sub(r"//.*", "", line)
                if sync_pat.search(code):
                    bad.append(f"{bn}:{ln}: unguarded host sync in xe-hot-decode region: {line.strip()[:120]}")

    if checked_fns != len(recorded_step_bodies):
        raise AssertionError(
            f"G2 hot-decode sync gate matched only {checked_fns}/{len(recorded_step_bodies)} step bodies (gate is blind)"
        )
    if bad:
        raise AssertionError("G2 zero-sync decode hot-path violation(s):\n  " + "\n  ".join(bad[:30]))
    print(
        f"[PASS] G2 zero-sync decode hot-path gate ({checked_fns} recorded step bodies + {annotated_regions} annotated regions, 0 unguarded syncs)"
    )


def check_hot_path_no_raw_sleep():
    """Ban raw host sleeps in inference/runtime sources; adaptive_wait's non-pidfd process-wait fallback is the one cold-path exception."""
    sleep_pat = re.compile(r"\b(?:(?:std::)?this_thread::)?sleep_(?:for|until)\s*\(|\busleep\s*\(|\bnanosleep\s*\(")
    bad = []
    allowed_fallback = 0
    files = sorted(glob.glob(f"{ROOT}/src/**/*.cpp", recursive=True) + glob.glob(f"{ROOT}/src/**/*.hpp", recursive=True))
    for path in files:
        raw = open(path).read()
        nc = _blank_cpp_comments_and_strings(raw)
        bn = os.path.basename(path)
        for m in sleep_pat.finditer(nc):
            line_no = raw.count("\n", 0, m.start()) + 1
            line = raw.splitlines()[line_no - 1].strip()
            if bn == "adaptive_wait.hpp" and "std::this_thread::sleep_for" in line:
                allowed_fallback += 1
                continue
            bad.append(f"{bn}:{line_no}: raw host sleep in src hot-path surface: {line[:120]}")
    if allowed_fallback != 1:
        bad.append(f"adaptive_wait.hpp: expected exactly one audited pidfd-unavailable sleep_for fallback, found {allowed_fallback}")
    if bad:
        raise AssertionError("Raw host sleep gate violation(s):\n  " + "\n  ".join(bad[:30]))
    print(f"[PASS] Raw host sleep gate ({len(files)} src files recursively, 0 sleep_for/sleep_until/usleep/nanosleep outside the pidfd fallback)")


def check_header_modularity_budget():
    """G6: ratchet header size ceilings (no new src/**/*.hpp > 900 LOC) and contain #include \"qwen4_model.hpp\"."""
    max_new_header_lines = 900
    # Existing >900-line headers grandfathered at baseline + 40 lines slack (can only shrink over time).
    grandfathered_headers = {
        "qwen4_model.hpp": 2387 + 40,
        "qwen4_moe_cpu_cold.hpp": 2138 + 40,
        "qwen4_nvme_prefix_cache.hpp": 2102 + 40,
        "hardware_doctor.hpp": 1743 + 40,
        "qwen4_exl3.hpp": 1575 + 40,
        "agent_launcher.hpp": 1509 + 40,
        "dsv41_engram_coalesce.hpp": 1271 + 40,
        "deepseek_v41_model.hpp": 1199 + 40,
        "dsv41_async_expert_prefetch.hpp": 1158 + 40,
        "qwen4_pd_protocol.hpp": 1149 + 40,
        "qwen4_prefix_cache.hpp": 1484 + 40,
        "qwen4_moe_tiers.hpp": 1116 + 40,
        "launcher_catalog.hpp": 1240 + 40,
        "qwen4_ngram.hpp": 1070 + 40,
        "exl3_cpu_cold_moe.hpp": 1067 + 40,
        "qwen4_moe_residency.hpp": 1056 + 40,
        "xedraft_ar32.hpp": 1025 + 40,
    }
    allowed_qwen4_model_includers = {
        "main.cpp",
        "qwen4_model.cpp",
        "qwen4_dflash2.hpp",
        "qwen4_pp_group.hpp",
    }

    src_root = os.path.join(ROOT, "src")
    bad = []
    headers = sorted(glob.glob(f"{src_root}/**/*.hpp", recursive=True))
    for path in headers:
        rel = os.path.relpath(path, src_root).replace(os.sep, "/")
        n_lines = len(open(path).read().splitlines())
        limit = grandfathered_headers.get(rel, max_new_header_lines)
        if n_lines > limit:
            kind = "grandfathered ceiling" if rel in grandfathered_headers else f"new-header limit ({max_new_header_lines})"
            bad.append(f"src/{rel}: {n_lines} lines exceeds {kind} of {limit} lines")

    q4_inc_pat = re.compile(r'^\s*#\s*include\s*"qwen4_model\.hpp"', re.M)
    cpps = sorted(glob.glob(f"{src_root}/**/*.cpp", recursive=True))
    q4_includers = []
    for path in sorted(cpps + headers):
        rel = os.path.relpath(path, src_root).replace(os.sep, "/")
        code = strip_cpp_comments(open(path).read())
        if q4_inc_pat.search(code):
            q4_includers.append(rel)
            if rel not in allowed_qwen4_model_includers:
                bad.append(f"src/{rel}: forbidden #include \"qwen4_model.hpp\" (outside grandfathered set)")

    if bad:
        raise AssertionError("G6 header modularity budget violation(s):\n  " + "\n  ".join(bad[:30]))
    print(
        f"[PASS] G6 header modularity budget ({len(headers)} headers within limits, "
        f"{len(q4_includers)}/{len(cpps) + len(headers)} .cpp/.hpp files include qwen4_model.hpp)"
    )


def check_docker_and_release_parity():
    df_path = os.path.join(ROOT, "Dockerfile")
    inst_path = os.path.join(ROOT, "install.sh")
    cmake_path = os.path.join(ROOT, "CMakeLists.txt")
    ver_hpp = os.path.join(ROOT, "src", "version.hpp")
    df_txt = open(df_path).read()
    inst_txt = open(inst_path).read()
    cmake_txt = open(cmake_path).read()
    ver_txt = open(ver_hpp).read()

    # 1. Keep version pins aligned across src/version.hpp, CMakeLists.txt, and install.sh.
    #    CMake project(VERSION ...) accepts numeric MAJOR.MINOR.PATCH only, so pre-release suffixes
    #    (e.g. 0.15.0-rc.1) must match verbatim between version.hpp and install.sh and share CMake's core tuple.
    m_hpp = re.search(r'#define\s+XE_SERVE_VERSION\s+"([^"]+)"', ver_txt)
    m_cm = re.search(r"project\s*\(\s*xe_serve\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)", cmake_txt)
    m_in = re.search(r'^XE_SERVE_VERSION="v?([^"]+)"', inst_txt, re.M)
    if not (m_hpp and m_cm and m_in):
        raise AssertionError("Could not parse version strings in src/version.hpp, CMakeLists.txt, or install.sh")
    if not (m_hpp.group(1) == m_in.group(1) and m_hpp.group(1).split("-", 1)[0] == m_cm.group(1)):
        raise AssertionError(
            f"Version mismatch: version.hpp={m_hpp.group(1)}, CMakeLists.txt={m_cm.group(1)}, install.sh={m_in.group(1)}"
        )

    # 1b. The kernel pack the binary reports (--version, /v1/capabilities) is the one install.sh ships.
    for macro, var in (("XE_SERVE_KERNEL_PACK_VERSION", "KERNEL_PACK_VERSION"), ("XE_SERVE_KERNEL_PACK_SHA256", "KERNELS_SHA256")):
        m_macro = re.search(rf'#define\s+{macro}\s+"([^"]+)"', ver_txt)
        m_var = re.search(rf'^{var}="([^"]+)"', inst_txt, re.M)
        if not (m_macro and m_var):
            raise AssertionError(f"Could not parse {macro} in src/version.hpp or {var} in install.sh")
        if m_macro.group(1) != m_var.group(1):
            raise AssertionError(f"Kernel pack mismatch: version.hpp {macro}={m_macro.group(1)}, install.sh {var}={m_var.group(1)}")

    if not re.search(r"^FROM ubuntu:[\d.]+@sha256:[0-9a-f]{64} AS base$", df_txt, re.M):
        raise AssertionError("Pin the Ubuntu base by digest")
    if not re.search(r"^ARG APT_SNAPSHOT=\d{8}T\d{6}Z$", df_txt, re.M):
        raise AssertionError("Pin the Ubuntu archive snapshot in UTC")
    with open(os.path.join(ROOT, ".github", "workflows", "docker.yml")) as workflow:
        workflow_txt = workflow.read()
        if not re.search(r"^\s+BUILD_KERNELS=pack$", workflow_txt, re.M):
            raise AssertionError("Published images must require the verified kernel pack")
        if not re.search(r"^\s+cache-from: type=gha,scope=\S+$", workflow_txt, re.M):
            raise AssertionError("Docker workflow must restore the scoped GitHub Actions BuildKit cache")
        if not re.search(r"^\s+cache-to: type=gha,mode=max,scope=\S+", workflow_txt, re.M):
            raise AssertionError("Docker workflow must export the scoped GitHub Actions BuildKit cache in mode=max")

    # Docker production hardening / incremental-rebuild contract. /build is a cache mount,
    # so the compiled binary must be copied out of it before the RUN ends; otherwise the
    # builder stage would contain no executable at all.
    docker_required = {
        "BuildKit syntax directive": r"^# syntax=docker/dockerfile:",
        "persistent CMake/Ninja build cache": r"--mount=type=cache,id=xe-serve-cmake-build,target=/build",
        "persistent ccache cache": r"--mount=type=cache,id=xe-serve-ccache,target=/ccache",
        "binary copied out of cache-mounted /build": r"install -D -m 0755 /build/xe-serve /out/xe-serve",
        "stripped runtime binary": r"strip --strip-unneeded /out/xe-serve",
        "healthcheck against /health": r"^HEALTHCHECK .*\n?\s*CMD curl .*127\.0\.0\.1:8000/health",
        "non-root runtime user": r"^USER xe$",
        "OCI revision label": r"org\.opencontainers\.image\.revision",
        "parallel IGC artifact stage": r"^FROM scratch AS intel-igc-artifact$",
        "parallel Level Zero artifact stage": r"^FROM scratch AS level-zero-artifact$",
    }
    missing = [name for name, pattern in docker_required.items() if not re.search(pattern, df_txt, re.M)]
    if missing:
        raise AssertionError("Docker pipeline contract violation(s): " + ", ".join(missing))
    if "/out/xe-serve" not in df_txt or "COPY --link --from=builder /out/xe-serve" not in df_txt:
        raise AssertionError("Runtime must copy /out/xe-serve because cache-mounted /build is not committed to the image")

    # 2. Keep Dockerfile kernel binary count gate aligned with 3 * len(KERNEL_STEMS) in install.sh.
    m_stems = re.search(r'^KERNEL_STEMS="([^"]+)"', inst_txt, re.M)
    m_cnt = re.search(r'test\s+"\$\{count\}"\s+-ge\s+(\d+)', df_txt)
    if not (m_stems and m_cnt):
        raise AssertionError("Could not parse KERNEL_STEMS in install.sh or kernel count check in Dockerfile")
    expected_files = 3 * len(m_stems.group(1).split())
    df_min = int(m_cnt.group(1))
    if df_min != expected_files:
        raise AssertionError(
            f"Dockerfile kernel file gate (-ge {df_min}) != 3 * KERNEL_STEMS ({expected_files}) in install.sh"
        )

    # 3. The runtime image must carry LICENSE and NOTICE (Apache-2.0 sections 4(a) and 4(d)).
    stages = df_txt.split("\nFROM ")
    runtime_stage = stages[-1] if len(stages) >= 2 else ""
    for name in ("LICENSE", "NOTICE"):
        if not os.path.isfile(os.path.join(ROOT, name)):
            raise AssertionError(f"{name} is missing from the repository root")
        if not re.search(r"^COPY\s+--from=builder\s+(?:\S+\s+)*/src/" + name + r"(\s|$)", runtime_stage, re.M):
            raise AssertionError(f"Dockerfile final stage does not COPY {name} from the builder")
        if not re.search(r"^COPY\s+(?!--from)[^\n]*\s" + name + r"\s", df_txt, re.M):
            raise AssertionError(f"Dockerfile builder stage does not COPY {name} into /src")

    # 4. Verify CMake configures with only the inputs available in the Docker builder stage.
    builder_stage = re.search(
        r"^FROM[ \t]+[^\n]+[ \t]+AS[ \t]+builder[ \t]*\n(.*?)(?=^FROM[ \t]|\Z)",
        df_txt, re.M | re.S | re.I,
    )
    if not builder_stage:
        raise AssertionError("No builder stage found in Dockerfile")
    builder_inputs = re.findall(r"--mount=type=bind,source=([^,\s]+)", builder_stage.group(1))
    for line in builder_stage.group(1).splitlines():
        s = line.strip()
        if s.startswith("COPY ") and "--from=" not in s:
            parts = [part for part in s.split()[1:] if not part.startswith("--")]
            if len(parts) >= 2:
                builder_inputs.extend(parts[:-1])
    if not builder_inputs:
        raise AssertionError("No source inputs found in Dockerfile builder stage")
    if shutil.which("cmake"):
        with tempfile.TemporaryDirectory(prefix="xe_docker_ctx_") as tmp:
            ctx = os.path.join(tmp, "src")
            bld = os.path.join(tmp, "build")
            os.makedirs(ctx)
            for item in dict.fromkeys(builder_inputs):
                src_p = os.path.join(ROOT, item)
                if not os.path.exists(src_p):
                    raise AssertionError(f"Dockerfile builder source missing from repo: {item}")
                os.symlink(src_p, os.path.join(ctx, os.path.basename(item)))
            r = subprocess.run(
                ["cmake", "-S", ctx, "-B", bld, "-DCMAKE_BUILD_TYPE=Release"],
                capture_output=True,
                text=True,
            )
            if r.returncode != 0:
                raise AssertionError(
                    "CMake configure failed inside minimal Dockerfile builder context (missing file or unguarded test target):\n"
                    + (r.stderr or r.stdout)[-1500:]
                )
    print(
        f"[PASS] Docker context, LICENSE/NOTICE in runtime image, kernel count ({expected_files} files), & version parity ({m_hpp.group(1)}) check"
    )


def check_tests_wired_into_ci():
    """A new tests/test_*.cpp or test_*.py must be added to tests/cpu_suites.py (SUITES, or EXCLUDED with a reason).

    CI runs the suites through `python3 tests/cpu_suites.py --group <g>`, so a suite that is listed there and a group
    that ci.yml calls are the whole chain. Tests that ci.yml names directly (the static gates) also count.
    """
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    import cpu_suites

    ci = open(os.path.join(ROOT, ".github", "workflows", "ci.yml")).read()
    listed = {s.name: s for s in cpu_suites.SUITES}
    excluded = cpu_suites.EXCLUDED
    problems = []
    both = sorted(set(listed) & set(excluded))
    if both:
        problems.append("in both SUITES and EXCLUDED: " + ", ".join(both))
    files = {}
    for path in glob.glob(os.path.join(ROOT, "tests", "test_*")):
        stem, ext = os.path.splitext(os.path.basename(path))
        if ext in (".cpp", ".py"):
            files[stem] = ext
    for stem, ext in sorted(files.items()):
        if stem in listed:
            want = ".cpp" if listed[stem].kind == "cpp" else ".py"
            if ext != want:
                problems.append(f"{stem}{ext}: listed as kind {listed[stem].kind!r}")
        elif stem in excluded:
            if not excluded[stem].strip():
                problems.append(f"{stem}: EXCLUDED needs a reason")
        elif (stem + ext) not in ci:
            problems.append(
                f"tests/{stem}{ext} is not run by CI: add it to SUITES in tests/cpu_suites.py, or to EXCLUDED with the reason"
            )
    for name in sorted(set(listed) | set(excluded)):
        if name not in files:
            problems.append(f"tests/cpu_suites.py lists {name}, but tests/{name}.cpp|py does not exist")
    if "tests/cpu_suites.py" not in ci:
        problems.append(".github/workflows/ci.yml does not call tests/cpu_suites.py")
    for group in sorted({s.kind for s in cpu_suites.SUITES}):
        if f"--group {group}" not in ci:
            problems.append(f"ci.yml never runs `tests/cpu_suites.py --group {group}`")
    if problems:
        raise AssertionError("Test suites not wired into CI:\n  " + "\n  ".join(problems))
    known_failing = sorted(n for n, why in excluded.items() if why.startswith("KNOWN FAILING"))
    for n in known_failing:
        print(f"[WARN] {n} is excluded as KNOWN FAILING (tests/cpu_suites.py)")
    print(f"[PASS] CI wiring: {len(listed)} suites run by CI, {len(excluded)} excluded with a reason, {len(files)} test files")
def check_spdx_headers():
    missing = add_spdx_headers.missing_headers()
    if missing:
        raise AssertionError(
            "Source files without an SPDX-License-Identifier header (run python3 tests/add_spdx_headers.py):\n  "
            + "\n  ".join(missing[:40])
        )
    print(f"[PASS] SPDX license header check ({len(add_spdx_headers.tracked_sources())} tracked source files)")


XE_CORE_COLD_HEADERS = {"manifest_v2.hpp"}  # load-time only: may use std::string
XE_CORE_HOT_BANNED = re.compile(r"#include\s*<(?:string|iostream|mutex|unordered_map|functional)>")
XE_CORE_MODEL_IDENT = re.compile(r"\b(?:Q4\w*|Q3\w*|Qwen\w*|Gemma\w*|Inkling\w*|Llama\w*|Lfm\w*)\b")


def check_xe_core_contract():
    bad = []
    headers = sorted(glob.glob(f"{ROOT}/src/xe_core/*.hpp"))
    if not headers:
        raise AssertionError("src/xe_core/ has no headers (gate is blind)")
    if os.path.isdir(f"{ROOT}/src/core"):
        bad.append("src/core/ exists next to src/xe_core/: one xe-core directory only")
    for path in headers:
        bn = os.path.basename(path)
        raw = open(path).read()
        code = strip_cpp_comments(raw)
        if re.search(r'#include\s*"[^"]*_model\.hpp"', code):
            bad.append(f"xe_core/{bn}: includes a *_model.hpp (xe-core must not depend on an engine)")
        if bn != "draft_pipeline.hpp" and re.search(r"\bvirtual\b", code):
            bad.append(f"xe_core/{bn}: 'virtual' outside draft_pipeline.hpp")
        if bn not in XE_CORE_COLD_HEADERS and XE_CORE_HOT_BANNED.search(code):
            bad.append(f"xe_core/{bn}: hot header includes {XE_CORE_HOT_BANNED.search(code).group(0)}")
        if bn not in XE_CORE_COLD_HEADERS and "std::function" in code:
            bad.append(f"xe_core/{bn}: std::function in a hot header")
        ident = XE_CORE_MODEL_IDENT.search(code)
        if ident:
            bad.append(f"xe_core/{bn}: engine identifier '{ident.group(0)}' in xe-core")
    # Compile (-Werror, no optimisation so every vtable stays visible) and run the CPU suite, then
    # prove the only xe-core type with a vtable is IDraftPipeline.
    with tempfile.TemporaryDirectory(prefix="xe_core_gate_") as tmp:
        exe = os.path.join(tmp, "test_xe_core_cpu")
        r = subprocess.run(
            [os.environ.get("CXX") or "g++", "-std=c++20", "-O0", "-Wall", "-Wextra", "-Werror", f"-I{ROOT}/src",
             f"{ROOT}/tests/test_xe_core_cpu.cpp", "-o", exe],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise AssertionError("tests/test_xe_core_cpu.cpp failed to compile:\n" + (r.stderr or r.stdout)[-1500:])
        run = subprocess.run([exe], capture_output=True, text=True, timeout=120)
        if run.returncode != 0:
            bad.append("tests/test_xe_core_cpu failed:\n" + (run.stdout + run.stderr)[-1500:])
        nm = subprocess.run(["nm", "-C", exe], capture_output=True, text=True)
        vtables = sorted(set(re.findall(r"vtable for (xe2::core::\w+)", nm.stdout)))
        if nm.returncode != 0 or "xe2::core::IDraftPipeline" not in vtables:
            bad.append("nm found no IDraftPipeline vtable: the vtable scan is blind")
        bad += [f"unexpected vtable in xe-core: {v}" for v in vtables if v != "xe2::core::IDraftPipeline"]
    if bad:
        raise AssertionError("xe-core contract violations:\n  " + "\n  ".join(bad))
    summary = run.stdout.strip().splitlines()[-1] if run.stdout.strip() else ""
    print(f"[PASS] xe-core v2 contract ({len(headers)} headers, vtables: IDraftPipeline only; {summary})")


def check_doc_cli_flags_and_env():
    """Gate A+D: every --flag in documented xe-serve commands and XE_* env var in active docs must exist in code."""
    src_blob = ""
    for p in sorted(glob.glob(f"{ROOT}/src/*.cpp") + glob.glob(f"{ROOT}/src/*.hpp")):
        src_blob += open(p, errors="ignore").read() + "\n"
    cli_src = open(f"{ROOT}/src/cli_config.hpp").read() if os.path.exists(f"{ROOT}/src/cli_config.hpp") else ""
    known_flags = set(re.findall(r'==\s*"--([a-z0-9-]+)"', src_blob))
    known_flags |= set(re.findall(r'\{"--([a-z0-9-]+)"', src_blob))
    known_flags |= set(re.findall(r'"([a-z][a-z0-9-]+)"', cli_src))
    known_flags |= {"help", "version", "json", "vram-gb", "ram-gb", "gpus", "arch", "prebuilt"}

    doc_files = [f"{ROOT}/README.md", f"{ROOT}/AGENTS.md"] + sorted(glob.glob(f"{ROOT}/docs/*.md"))
    bad_flags = []
    total_uses = 0
    for f in doc_files:
        rel = os.path.relpath(f, ROOT)
        lines = open(f).read().splitlines()
        i = 0
        while i < len(lines):
            cmd, ln = lines[i], i + 1
            while cmd.rstrip().endswith("\\") and i + 1 < len(lines):
                i += 1
                cmd = cmd.rstrip()[:-1] + " " + lines[i]
            i += 1
            m = re.search(r'(?:^|[\s`(|;&/])xe-serve(?:\s|$)(.*)', cmd)
            if not m:
                continue
            prefix = cmd[:m.start()]
            if re.search(r'--(?:bin|engine)\s+\S*$', prefix) or "xe_release_bench.py" in prefix or "xecores-runner.py" in prefix:
                continue
            tail = re.split(r'\s(?:&&|\|\||;)\s|`', m.group(1))[0]
            for fl in re.findall(r'(?<![\w-])--([a-z0-9][a-z0-9-]*)', tail):
                total_uses += 1
                if fl not in known_flags:
                    bad_flags.append(f"{rel}:{ln}: unknown flag --{fl}")

    # Verify XE_* env vars mentioned in current public docs exist in src/ or tools/
    code_blob = ""
    for p in glob.glob(f"{ROOT}/src/*") + glob.glob(f"{ROOT}/src/*/*") + glob.glob(f"{ROOT}/tools/*.py") + glob.glob(f"{ROOT}/tools/*.sh"):
        if os.path.isfile(p):
            try:
                code_blob += open(p, errors="ignore").read() + "\n"
            except OSError:
                pass
    known_envs = set(re.findall(r'\b(XE_[A-Z0-9_]+)\b', code_blob))
    # Allow explicit documented placeholder/example patterns
    known_envs |= {"XE_SERVE_VERSION", "XE_PREFILL_TRACE"}
    active_docs = [f"{ROOT}/README.md", f"{ROOT}/AGENTS.md"]
    ver_m = re.search(r'XE_SERVE_VERSION\s+"([^"]+)"', open(f"{ROOT}/src/version.hpp").read())
    if ver_m:
        ug = f"{ROOT}/docs/AGENT-UPGRADE-v{ver_m.group(1)}.md"
        if os.path.exists(ug):
            active_docs.append(ug)
    bad_envs = []
    for f in active_docs:
        rel = os.path.relpath(f, ROOT)
        for ln, line in enumerate(open(f).read().splitlines(), 1):
            for ev in re.findall(r'\b(XE_[A-Z0-9_]{3,})\b', line):
                if ev.endswith("_"):
                    continue
                if ev not in known_envs:
                    bad_envs.append(f"{rel}:{ln}: unknown env var {ev}")

    if bad_flags or bad_envs:
        raise AssertionError(
            "Doc CLI/env parity failures:\n  " + "\n  ".join((bad_flags + bad_envs)[:40])
        )
    print(f"[PASS] Doc CLI flag & env var parity ({total_uses} flag uses across {len(doc_files)} docs, 0 unknown flags/envs)")


def check_release_claim_and_sha_hygiene():
    """Gate B+C: SHA parity across active release docs, no greedy headline tok/s, VRAM-cap provenance, bench version compare."""
    ver_src = open(f"{ROOT}/src/version.hpp").read()
    ver = re.search(r'XE_SERVE_VERSION\s+"([^"]+)"', ver_src).group(1)
    ver_core = ver.split("-", 1)[0]
    inst_src = open(f"{ROOT}/install.sh").read()
    sha_m = re.search(r'KERNELS_SHA256="([0-9a-f]{64})"', inst_src)
    assert sha_m, "install.sh missing KERNELS_SHA256"
    pack_sha = sha_m.group(1)

    bad = []
    # 1. Check kernel-pack SHA consistency in README, upgrade guide, and top CHANGELOG section
    changelog = open(f"{ROOT}/CHANGELOG.md").read()
    top_cl = changelog.split("\n## [")[1] if "\n## [" in changelog else changelog
    upgrade_doc = f"docs/AGENT-UPGRADE-v{ver_core}.md"
    sha_targets = [
        ("README.md", open(f"{ROOT}/README.md").read()),
        (upgrade_doc, open(f"{ROOT}/{upgrade_doc}").read() if os.path.exists(f"{ROOT}/{upgrade_doc}") else ""),
        ("docs/HARDWARE-SETUP-GUIDE.md", open(f"{ROOT}/docs/HARDWARE-SETUP-GUIDE.md").read() if os.path.exists(f"{ROOT}/docs/HARDWARE-SETUP-GUIDE.md") else ""),
        ("CHANGELOG.md (top release)", top_cl),
    ]
    for label, text in sha_targets:
        for found_sha in re.findall(r'xe-serve-kernels-v[0-9.]+[^\n]*?([0-9a-f]{64})|SHA-256[^`\n]*`([0-9a-f]{64})`', text):
            val = found_sha[0] or found_sha[1]
            if val and val != pack_sha:
                bad.append(f"{label}: stale kernel-pack SHA {val[:12]}... (expected {pack_sha[:12]}...)")

    # 1b. Verify backticked repo paths in active release docs actually exist on disk
    path_pat = re.compile(r'`((?:src|tools|tests|kernels|docs)/[A-Za-z0-9_./-]+)`')
    for label, text in [
        ("README.md", open(f"{ROOT}/README.md").read()),
        ("AGENTS.md", open(f"{ROOT}/AGENTS.md").read()),
        (upgrade_doc, open(f"{ROOT}/{upgrade_doc}").read() if os.path.exists(f"{ROOT}/{upgrade_doc}") else ""),
        ("CHANGELOG.md (top release)", top_cl),
    ]:
        for ln, line in enumerate(text.splitlines(), 1):
            for pm in path_pat.finditer(line):
                relp = pm.group(1)
                if any(c in relp for c in "*<>"):
                    continue
                fullp = os.path.join(ROOT, relp)
                if relp.endswith("/"):
                    if not os.path.isdir(fullp):
                        bad.append(f"{label}:{ln}: missing repo dir `{relp}`")
                elif not os.path.exists(fullp):
                    bad.append(f"{label}:{ln}: missing repo file `{relp}`")

    # 2. Check no greedy headline tok/s and explicit VRAM-cap sim labeling in active docs
    greedy_guard = re.compile(r'ndiff|parity|exact|NEVER|strictly|archival|retracted|fallback|verify', re.IGNORECASE)
    vram_cap_guard = re.compile(r'sim|simulation|capped[- ]B70|not native|fit-verified|fit-derived', re.IGNORECASE)
    hygiene_targets = [
        ("README.md", open(f"{ROOT}/README.md").read()),
        ("AGENTS.md", open(f"{ROOT}/AGENTS.md").read()),
        ("CHANGELOG.md (top release)", top_cl),
    ]
    if os.path.exists(f"{ROOT}/{upgrade_doc}"):
        hygiene_targets.append((upgrade_doc, open(f"{ROOT}/{upgrade_doc}").read()))
    for label, text in hygiene_targets:
        for ln, line in enumerate(text.splitlines(), 1):
            if "tok/s" in line and re.search(r'\b(greedy|--greedy|temp\s*=\s*0)\b', line, re.IGNORECASE):
                if not greedy_guard.search(line):
                    bad.append(f"{label}:{ln}: greedy tok/s headline without parity/NEVER guard: {line.strip()[:120]}")
            if re.search(r'\b(B570|B580|B50|B60)\b', line) and re.search(r'--vram-cap|\b11\.2\s*Gi?B?\b|\b9\.2\s*GiB\b|\b15\.0\s*GiB\b', line):
                if not vram_cap_guard.search(line):
                    bad.append(f"{label}:{ln}: VRAM-cap run missing explicit sim/capped-B70 provenance label: {line.strip()[:120]}")

    # 3. Verify xe_release_bench.py uses integer tuple version comparison (0.9.0 < 0.14.0)
    bench_py = f"{ROOT}/tools/xe_release_bench.py"
    if os.path.exists(bench_py):
        bench_src = open(bench_py).read()
        if 'version >= "0.' in bench_src:
            bad.append("tools/xe_release_bench.py: string version compare (use version_tuple)")
        import importlib.util
        spec = importlib.util.spec_from_file_location("_xe_release_bench_gate", bench_py)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not hasattr(mod, "version_tuple"):
            bad.append("tools/xe_release_bench.py: missing version_tuple helper")
        else:
            vt = mod.version_tuple
            if not (vt("0.9.0") < vt("0.13.0") < vt("0.14.0") and vt("v0.14.0") == (0, 14, 0)):
                bad.append("tools/xe_release_bench.py: version_tuple ordering failed for 0.9.0 < 0.13.0 < 0.14.0")

    if bad:
        raise AssertionError("Release claim & SHA hygiene failures:\n  " + "\n  ".join(bad[:30]))
    print(f"[PASS] Release claim, SHA parity ({pack_sha[:12]}...), VRAM-cap provenance & bench version gate")


def check_readme_hygiene():
    """Enforce concise, evergreen README.md & clean release onboarding structure (no changelog walls)."""
    readme_path = f"{ROOT}/README.md"
    text = open(readme_path).read()
    lines = text.splitlines()
    bad = []
    if len(lines) > 200:
        bad.append(f"README.md has {len(lines)} lines (max 200). Keep README concise and move details to CHANGELOG.md / docs/.")
    forbidden_headings = re.compile(
        r'^#{1,3}\s+(?:What\'?s\s+New|Release\s+Notes|Changelog|Reference\s+`?v\d+\.\d+)',
        re.IGNORECASE | re.MULTILINE,
    )
    for m in forbidden_headings.finditer(text):
        bad.append(f"README.md contains changelog/release-delta heading: {m.group(0)!r} (put release deltas in CHANGELOG.md)")
    top35 = "\n".join(lines[:35])
    top50 = "\n".join(lines[:50])
    if "docs/CASCADIA.md" not in top35:
        bad.append("README.md must keep the Cascadia multi-PC/Windows/AI-PC signpost within the first 35 lines")
    if not re.search(r'^##\s+Quick\s+Start\b', top50, re.IGNORECASE | re.MULTILINE):
        bad.append("README.md must place '## Quick Start' within the first 50 lines (never bury install/launch below walls of text)")
    for req_token, desc in [
        ("CHANGELOG.md", "CHANGELOG.md link"),
        ("xe-serve quickstart", "`xe-serve quickstart` command"),
        ("xe_release_bench.py report", "optional `xe_release_bench.py report` command"),
        ("native-hardware-benchmark.yml", "native hardware benchmark issue template link"),
        ("model-request.yml", "model support request issue template link"),
    ]:
        if req_token not in text:
            bad.append(f"README.md missing required onboarding element: {desc} ({req_token!r})")

    bench_tmpl = f"{ROOT}/.github/ISSUE_TEMPLATE/native-hardware-benchmark.yml"
    if os.path.exists(bench_tmpl):
        bt = open(bench_tmpl).read()
        m_title = re.search(r'^title:\s*(.+)$', bt, re.MULTILINE)
        if m_title and re.search(r'v\d+\.\d+\.\d+', m_title.group(1)):
            bad.append(f"native-hardware-benchmark.yml title hardcodes a release version ({m_title.group(1).strip()}); keep it version-agnostic (<version>)")

    cascadia_path = f"{ROOT}/docs/CASCADIA.md"
    if os.path.exists(cascadia_path):
        c_lines = open(cascadia_path).read().splitlines()
        if len(c_lines) > 90:
            bad.append(f"docs/CASCADIA.md has {len(c_lines)} lines (max 90). Keep it simple, direct, and free of bloat.")

    for lang_file in ("README.zh-CN.md", "README.ja.md"):
        lp = f"{ROOT}/{lang_file}"
        if not os.path.exists(lp):
            continue
        ltxt = open(lp).read()
        llines = ltxt.splitlines()
        if len(llines) > 200:
            bad.append(f"{lang_file} has {len(llines)} lines (max 200)")
        for m in forbidden_headings.finditer(ltxt):
            bad.append(f"{lang_file} contains changelog/release-delta heading: {m.group(0)!r}")
        for tok in ("README.md", "docs/CASCADIA.md", "./install.sh --install-bin", "xe-serve quickstart", "xe_release_bench.py report", "native-hardware-benchmark.yml", "model-request.yml", "CHANGELOG.md"):
            if tok not in ltxt:
                bad.append(f"{lang_file} drifted from README.md: missing {tok!r}")

    if bad:
        raise AssertionError("README & onboarding hygiene failures:\n  " + "\n  ".join(bad))
    print(f"[PASS] README.md, translations, CASCADIA.md & issue-template onboarding gate (README {len(lines)}/200 lines)")


def check_igc_dot_acc_sat_bug():
    """Block Intel IGC's miscompiled dot_acc_sat(..., (uchar4)(a, b, c, d), ...) pattern with non-uniform constants.

    On Intel Battlemage IGC, dot_acc_sat(val, (uchar4)(1, 1, 0, 0), acc) silently miscompiles byte-lane
    selection. Uniform constants like (uchar4)(1, 1, 1, 1) are safe; mixed constants must never appear
    in kernels/*.cl.
    """
    pat = re.compile(
        r"dot_acc_sat\s*\([^;]*?\(\s*u?char4\s*\)\s*\(\s*([^,)]+)\s*,\s*([^,)]+)\s*,\s*([^,)]+)\s*,\s*([^,)]+)\s*\)",
        re.S,
    )
    bad = []
    for cl_path in sorted(glob.glob(f"{ROOT}/kernels/*.cl")):
        txt = open(cl_path).read()
        for m in pat.finditer(txt):
            comps = [c.strip() for c in m.groups()]
            if len(set(comps)) > 1:
                line_no = txt.count("\n", 0, m.start()) + 1
                bad.append(f"{os.path.relpath(cl_path, ROOT)}:{line_no}: non-uniform uchar4 constant ({', '.join(comps)}) in dot_acc_sat")
    if bad:
        raise AssertionError("IGC dot_acc_sat miscompile hazard detected:\n  " + "\n  ".join(bad))
    print("[PASS] IGC dot_acc_sat non-uniform uchar4 hazard gate")


def check_igc_2d_block_vector_ptr_bug():
    """Block vector-pointer casts on intel_sub_group_2d_block_{write,read}* (IGC 2.28.4 / ze_info 1.73 P0 bug).

    On Intel Battlemage libigc2 2.28.4 (ze_info 1.73), passing `(private ushort*)&vec` (the address of an
    OpenCL vector such as `ushort8` or `short8`) instead of a scalar C array (`ushort arr[8]`) to
    `intel_sub_group_2d_block_write_*` silently miscompiles per-lane register layout and corrupts M >= 32
    prefill outputs (`[tokens] 0 0 0 0` / NaN). Always pass a scalar array (`ushort arr[8]` or `&arr[idx]`).
    """
    call_pat = re.compile(r"\b(intel_sub_group_2d_block_(?:write|read)\w*)\s*\(")
    vec_decl_pat = re.compile(r"\b((?:u?short|u?int|u?char|u?long|float|half)(?:2|3|4|8|16))\s+([^;]+);")
    arr_decl_pat = re.compile(r"\b(?:u?short|u?int|u?char|u?long|float|half)\s+([A-Za-z_]\w*)\s*\[")
    bad = []
    for cl_path in sorted(glob.glob(f"{ROOT}/kernels/*.cl") + glob.glob(f"{ROOT}/kernels/*.h")):
        txt = open(cl_path).read()
        lines = txt.splitlines()
        rel = os.path.relpath(cl_path, ROOT)
        for m in call_pat.finditer(txt):
            fn_name = m.group(1)
            i = m.end() - 1
            depth = 0
            end = i
            while end < len(txt):
                ch = txt[end]
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        end += 1
                        break
                end += 1
            call = txt[m.start():end]
            line_no = txt.count("\n", 0, m.start()) + 1
            # Split top-level arguments
            args = []
            d = 0
            cur = []
            for ch in call[call.find("(") + 1:-1]:
                if ch == "(":
                    d += 1
                elif ch == ")":
                    d -= 1
                if ch == "," and d == 0:
                    args.append("".join(cur).strip())
                    cur = []
                else:
                    cur.append(ch)
            if cur:
                args.append("".join(cur).strip())
            # Value-returning 2d_block_read has 5 args; pointer-taking 2d_block_{write,read} has 6 args.
            if len(args) < 6:
                continue
            tile_arg = re.sub(r"\\\s*\n", " ", args[-1]).strip()
            # 1. Ban any pointer cast `(private ...)*` or `&ident` without `[...]` array subscript
            if re.search(r"\(\s*(?:__)?(?:private\s+)?(?:const\s+)?(?:u?short|u?int|u?char|void)\s*\*\s*\)", tile_arg):
                bad.append(f"{rel}:{line_no}: banned pointer cast `{tile_arg}` in {fn_name} (use scalar array `ushort arr[N]`)")
                continue
            if "&" in tile_arg and "[" not in tile_arg:
                bad.append(f"{rel}:{line_no}: banned address-of scalar/vector `{tile_arg}` in {fn_name} (use scalar array `ushort arr[N]`)")
                continue
            # 2. Verify identifier is not declared as an OpenCL vector in the enclosing window
            ident_m = re.match(r"^[(&\s]*([A-Za-z_]\w*)", tile_arg)
            if ident_m:
                ident = ident_m.group(1)
                ctx = "\n".join(lines[max(0, line_no - 35):line_no])
                # Closest declaration before line_no wins (handles inner array shadowing outer vector)
                last_vec = None
                for dm in vec_decl_pat.finditer(ctx):
                    vtype, decls = dm.group(1), dm.group(2)
                    names = [x.split("=")[0].strip().lstrip("*") for x in decls.split(",")]
                    if ident in names:
                        last_vec = (dm.start(), vtype)
                last_arr = None
                for am in arr_decl_pat.finditer(ctx):
                    if am.group(1) == ident:
                        last_arr = am.start()
                if last_vec is not None and (last_arr is None or last_vec[0] > last_arr):
                    bad.append(f"{rel}:{line_no}: vector `{last_vec[1]} {ident}` passed to {fn_name} (use scalar array)")
    if bad:
        raise AssertionError("IGC 2D block read/write vector-pointer miscompile hazard detected:\n  " + "\n  ".join(bad))
    print("[PASS] IGC intel_sub_group_2d_block_{write,read} scalar-array argument gate")


_SLM_PER_ITEM = re.compile(r"\b(?:sg|lane|lid|tid|sgid|sg_id|get_local_id|get_sub_group_id|get_sub_group_local_id)\b")
_SLM_SG_INDEX = re.compile(r"^(?:\(\s*int\s*\)\s*)?(?:sg|sgid|sg_id|get_sub_group_id\s*\(\s*\))$")


def _slm_exclusive_branches(body, blocks, r_pos, w_pos):
    """True when r_pos and w_pos sit in different branches of one if/else chain that the whole work-group takes alike.

    A condition that names a per-work-item value (`sg`, `lane`, `lid`, ...) can differ inside the work-group, so
    such a chain does not keep the read and the write apart.
    """
    r_chain = [b for b in blocks if b[0] < r_pos < b[1]]
    w_chain = [b for b in blocks if b[0] < w_pos < b[1]]
    k = 0
    while k < len(r_chain) and k < len(w_chain) and r_chain[k] == w_chain[k]:
        k += 1
    if k >= len(r_chain) or k >= len(w_chain):
        return False
    first, last = r_chain[k], w_chain[k]
    head = body[max(body.rfind(c, 0, first[0]) for c in ";{}") + 1:first[0]]
    if not re.match(r"\s*(?:else\s+)?if\s*\(", head) or _SLM_PER_ITEM.search(head):
        return False
    close_of = dict(blocks)
    pos = first[1] + 1
    while True:
        m = re.match(r"\s*else\b([^{};]*)\{", body[pos:])
        if not m or _SLM_PER_ITEM.search(m.group(1)):
            return False
        open_pos = pos + m.end() - 1
        if open_pos == last[0]:
            return True
        if open_pos > last[0] or open_pos not in close_of:
            return False
        pos = close_of[open_pos] + 1


def check_qwen4_slot_tables_sized():
    """Every per-layer pointer table of Q4SlotState must be sized for every slot.

    Qwen4Engine::select_slot() indexes each std::vector<void*> member of Q4SlotState for the slot it switches to.
    A table that init_slot_pool() sized for slot 0 only reads out of bounds on the first request that lands on
    another slot. init_slot_pool() therefore sizes all slots through one list (size_layer_tables); this gate keeps
    that list in step with the struct.
    """
    hdr = open(f"{ROOT}/src/qwen4_model.hpp").read()
    m = re.search(r"struct Q4SlotState \{(.*?)\n\};", hdr, re.S)
    if not m:
        raise AssertionError("src/qwen4_model.hpp: struct Q4SlotState not found")
    tables = set(re.findall(r"^\s*std::vector<void\*>\s+(\w+)\s*;", m.group(1), re.M))
    if not tables:
        raise AssertionError("src/qwen4_model.hpp: no std::vector<void*> member found in Q4SlotState")
    src = open(f"{ROOT}/src/qwen4_model.cpp").read()
    m = re.search(r"const auto size_layer_tables = \[L\]\(Q4SlotState& st\) \{(.*?)\n    \};", src, re.S)
    if not m:
        raise AssertionError("src/qwen4_model.cpp: size_layer_tables not found in Qwen4Engine::init_slot_pool()")
    sized = set(re.findall(r"&st\.(\w+)", m.group(1)))
    calls = len(re.findall(r"\bsize_layer_tables\((?:s0|st)\);", src))
    bad = []
    if tables - sized:
        bad.append("Q4SlotState tables not sized for every slot: " + ", ".join(sorted(tables - sized)))
    if sized - tables:
        bad.append("size_layer_tables names no Q4SlotState table: " + ", ".join(sorted(sized - tables)))
    if calls != 2:
        bad.append(f"size_layer_tables must size slot 0 and the later slots (found {calls} of 2 calls)")
    if bad:
        raise AssertionError("Qwen4 slot table sizing gate failed:\n  " + "\n  ".join(bad))
    print(f"[PASS] Qwen4 slot table sizing gate ({len(tables)} per-layer tables sized for every slot)")


def check_slm_reduction_result_slot():
    """Block shared local memory that one reduction still reads while the next one already writes it.

    A work-group reduction writes partial values to a local array, crosses a barrier and reads them back. Nothing
    orders what comes after that barrier, so a sub-group that resumes early can be a whole pass ahead of one
    that resumes late. Two patterns lose values that way:

    1. Result slot: the total is kept in `arr[0]` and every work-item reads it, then the next pass writes
       `arr[]` again. A late sub-group reads the next partial value instead of the result. On Battlemage this
       made Muse Glimmer prefill differ from run to run for the same prompt. Keep each result in its own slot
       (`local float sg_res[N]`).
    2. Partials: the partial values in `arr[]` are read (by all sub-groups, or by the one that folds them), then
       the next pass writes `arr[sub_group]` again. A late reader gets a mix of both passes. Give the next pass
       its own array, or put a barrier in front of the reuse.

    Textual order per function. A `barrier` or a `return` between the read and the write ends the window, and
    so does an if/else chain that puts them in different branches, unless a condition names a per-work-item
    value. A work-item that updates its own element (`arr[i] = f(arr[i])`) is not a reuse.
    """
    fn_pat = re.compile(r"^(?:__kernel\s+|kernel\s+|static\s+|inline\s+)*void\s+(\w+)\s*\(", re.M)
    bad = []
    for cl_path in sorted(glob.glob(f"{ROOT}/kernels/*.cl") + glob.glob(f"{ROOT}/kernels/*.h")):
        txt = re.sub(r"//[^\n]*", lambda m: " " * len(m.group(0)), open(cl_path).read())
        rel = os.path.relpath(cl_path, ROOT)
        for fm in fn_pat.finditer(txt):
            open_pos = txt.find("{", fm.end())
            semi_pos = txt.find(";", fm.end())
            if open_pos < 0 or (0 <= semi_pos < open_pos):
                continue
            body, _ = _extract_brace_block(txt, open_pos)
            stack, blocks = [], []
            for bi, ch in enumerate(body):
                if ch == "{":
                    stack.append(bi)
                elif ch == "}" and stack:
                    blocks.append((stack.pop(), bi))
            blocks.sort()
            arrays = set(re.findall(r"\blocal\s+\w+\s*\*?\s*(\w+)\s*(?:\[|,|\))", txt[fm.start():open_pos] + body))
            for arr in sorted(arrays):
                events = []
                ev_pat = re.compile(r"\bbarrier\s*\(|\breturn\b|\b" + re.escape(arr) + r"\s*\[([^\]]+)\]\s*(=(?!=))?")
                for m in ev_pat.finditer(body):
                    if m.group(1) is None:
                        events.append(("barrier" if m.group(0).startswith("barrier") else "return", m.start(), ""))
                    else:
                        events.append(("write" if m.group(2) else "read", m.start(), m.group(1).strip()))
                written = shared = False   # shared: a write, then a barrier -> later reads see other work-items' values
                seen = set()
                for i, (kind, pos, idx) in enumerate(events):
                    if kind == "write":
                        written = True
                    elif kind == "barrier":
                        shared = shared or written
                    if kind != "read" or not shared:
                        continue
                    for kind2, pos2, idx2 in events[i + 1:]:
                        if kind2 in ("barrier", "return"):
                            break
                        if kind2 != "write" or idx2 == idx:
                            continue
                        result_slot = idx == "0"
                        if not result_slot and not _SLM_SG_INDEX.match(idx2):
                            continue
                        if _slm_exclusive_branches(body, blocks, pos, pos2):
                            continue
                        l1 = txt.count("\n", 0, open_pos + pos) + 1
                        l2 = txt.count("\n", 0, open_pos + pos2) + 1
                        if (arr, l2) not in seen:
                            seen.add((arr, l2))
                            what = f"reads the result in {arr}[0]" if result_slot else f"reads the partials in {arr}[]"
                            bad.append(f"{rel}:{l1}: {fm.group(1)} {what}; line {l2} writes {arr}[] again with no "
                                       f"barrier in between (give it its own slot or array)")
                        break
    if bad:
        raise AssertionError("SLM reduction memory rewritten before a barrier:\n  " + "\n  ".join(bad))
    print("[PASS] SLM reduction reuse gate (no result slot or partials rewritten before the next barrier)")

def check_no_raw_ze_mem_free():
    """Ban raw zeMemFree / zeMemAllocDevice outside l0_runtime.* so kernel_dispatch_cache_ is never left stale (#389)."""
    raw_ze_pat = re.compile(r"\b(?:zeMemFree|zeMemAllocDevice)\s*\(")
    bad = []
    files = sorted(glob.glob(f"{ROOT}/src/**/*.cpp", recursive=True) + glob.glob(f"{ROOT}/src/**/*.hpp", recursive=True))
    for path in files:
        bn = os.path.basename(path)
        if bn in ("l0_runtime.cpp", "l0_runtime.hpp"):
            continue
        raw = open(path).read()
        nc = _blank_cpp_comments_and_strings(raw)
        for m in raw_ze_pat.finditer(nc):
            line_no = raw.count("\n", 0, m.start()) + 1
            line = raw.splitlines()[line_no - 1].strip()
            bad.append(f"{bn}:{line_no}: raw {m.group(0).rstrip('(').strip()} bypasses L0Runtime tracking & dispatch-cache invalidation: {line[:120]}")
    l0_cpp = _blank_cpp_comments_and_strings(open(f"{ROOT}/src/l0_runtime.cpp").read())
    for fn_name in ("free_device", "free_host", "free_imported_host"):
        m = re.search(rf"\bL0Runtime::{fn_name}\s*\([^)]*\)\s*\{{", l0_cpp)
        if not m:
            bad.append(f"l0_runtime.cpp: L0Runtime::{fn_name} definition not found")
            continue
        body, _ = _extract_brace_block(l0_cpp, m.end() - 1)
        if "kernel_dispatch_cache_.clear()" not in body:
            bad.append(f"l0_runtime.cpp: L0Runtime::{fn_name} must clear kernel_dispatch_cache_ on free")
    if bad:
        raise AssertionError("Raw zeMemFree / dispatch-cache invalidation gate failed:\n  " + "\n  ".join(bad[:30]))
    print(f"[PASS] Raw zeMemFree / dispatch-cache invalidation gate ({len(files)} src files, 0 raw frees outside l0_runtime.*)")


def check_subgroup_reqd_size():
    """Every kernel using subgroup ops must declare intel_reqd_sub_group_size(...) so Xe3 IGC cannot silently pick SIMD32."""
    bad = []
    sg_op_pat = re.compile(r"\b(intel_sub_group_\w+|sub_group_\w+|get_sub_group_\w+)\b")
    kern_pat = re.compile(r"\b(?:__)?kernel\s+void\s+(\w+)\s*\(")
    cl_files = sorted(glob.glob(f"{ROOT}/kernels/*.cl"))
    for path in cl_files:
        raw = open(path).read()
        nc = _blank_cpp_comments_and_strings(raw)
        rel = os.path.relpath(path, ROOT)
        for m in kern_pat.finditer(nc):
            name = m.group(1)
            pre = nc[max(0, m.start() - 300):m.start()]
            if "intel_reqd_sub_group_size" in pre:
                continue
            bstart = nc.find("{", m.end())
            if bstart < 0:
                continue
            body, _ = _extract_brace_block(nc, bstart)
            op = sg_op_pat.search(body)
            if op:
                line_no = raw.count("\n", 0, m.start()) + 1
                bad.append(f"{rel}:{line_no}: {name} uses {op.group(1)} without __attribute__((intel_reqd_sub_group_size(...)))")
    if bad:
        raise AssertionError("Subgroup kernel missing intel_reqd_sub_group_size:\n  " + "\n  ".join(bad[:30]))
    print(f"[PASS] Subgroup intel_reqd_sub_group_size gate ({len(cl_files)} .cl files, 0 unannotated subgroup kernels)")




def check_math_family_consistency(kernels_dir=None):
    """Enforce consistent fast-math & FP_CONTRACT semantics within each // @parity-family: <name>."""
    kdir = kernels_dir or os.path.join(ROOT, "kernels")
    families = {}
    for path in sorted(glob.glob(os.path.join(kdir, "*.cl"))):
        with open(path, encoding="utf-8", errors="ignore") as f:
            text = f.read()
        m = re.search(r"//\s*@parity-family:\s*([A-Za-z0-9_.-]+)", text)
        if not m:
            continue
        fam = m.group(1)
        # Strip line comments before checking math primitives.
        code = re.sub(r"//.*", "", text)
        uses_native_exp = bool(re.search(r"\bnative_exp\s*\(", code))
        uses_std_exp = bool(re.search(r"(?<![A-Za-z0-9_])exp\s*\(", code))
        uses_native_recip = bool(re.search(r"\bnative_recip\s*\(", code))
        uses_std_div = bool(re.search(r"\b1\.0f\s*/\s*[A-Za-z_(]", code))
        fp_contract_off = bool(re.search(r"#\s*pragma\s+OPENCL\s+FP_CONTRACT\s+OFF\b", text))
        families.setdefault(fam, []).append(
            {
                "file": os.path.basename(path),
                "native_exp": uses_native_exp,
                "std_exp": uses_std_exp,
                "native_recip": uses_native_recip,
                "std_div": uses_std_div,
                "fp_contract_off": fp_contract_off,
            }
        )

    errors = []
    for fam, members in sorted(families.items()):
        if len(members) < 2:
            continue
        if any(m["native_exp"] for m in members) and any(m["std_exp"] for m in members):
            errors.append(
                f"parity-family '{fam}' mixes native_exp() and exp(): "
                + ", ".join(f"{m['file']}(native={m['native_exp']},std={m['std_exp']})" for m in members)
            )
        if any(m["native_recip"] for m in members) and any(m["std_div"] for m in members):
            errors.append(
                f"parity-family '{fam}' mixes native_recip() and 1.0f/: "
                + ", ".join(f"{m['file']}(native_recip={m['native_recip']},std_div={m['std_div']})" for m in members)
            )
        contracts = {m["fp_contract_off"] for m in members}
        if len(contracts) > 1:
            errors.append(
                f"parity-family '{fam}' mismatches '#pragma OPENCL FP_CONTRACT OFF': "
                + ", ".join(f"{m['file']}(off={m['fp_contract_off']})" for m in members)
            )
    if errors:
        raise AssertionError("OpenCL parity-family math drift detected:\n  " + "\n  ".join(errors))
    print(f"[PASS] OpenCL parity-family math consistency ({len(families)} tagged families, 0 mismatches)")


def check_no_null_env_str_to_std_string():
    """Gate 22: env_str() returns nullptr when unset; std::string(nullptr) throws in libstdc++."""
    pat = re.compile(
        r"std::string\s*(?:\w+\s*)?=\s*(?:xe2::)?env_str\s*\("
        r"|std::string\s*\(\s*(?:xe2::)?env_str\s*\("
    )
    bad = []
    src_root = os.path.join(ROOT, "src")
    for dirpath, _dirnames, filenames in os.walk(src_root):
        for fn in filenames:
            if not fn.endswith((".cpp", ".hpp", ".h")):
                continue
            path = os.path.join(dirpath, fn)
            rel = os.path.relpath(path, ROOT)
            with open(path, errors="ignore") as f:
                for ln, line in enumerate(f, 1):
                    stripped = line.split("//", 1)[0]
                    if pat.search(stripped):
                        bad.append(f"{rel}:{ln}: {line.strip()}")
    if bad:
        raise AssertionError(
            "std::string constructed from env_str() (nullptr when unset):\n  "
            + "\n  ".join(bad)
            + "\nUse xe2::env_string() so unset/empty maps to \"\"."
        )
    print("[PASS] No std::string construction from env_str() nullptr")


def check_skill_budget(skills_dir=None, max_kb=None):
    """Enforce active skills/**/*.md stays compact and all 3 elemental skills exist."""
    import json

    sdir = skills_dir or os.path.join(ROOT, "skills")
    if max_kb is None:
        goals_path = os.path.join(ROOT, "perf", "goals.json")
        if os.path.exists(goals_path):
            with open(goals_path, encoding="utf-8") as f:
                max_kb = float(json.load(f)["global_invariants"]["skills_markdown_budget_kb"])
        else:
            max_kb = 95.0

    required = [
        os.path.join("design-principles", "SKILL.md"),
        os.path.join("project-goals", "SKILL.md"),
        os.path.join("empirical-research", "SKILL.md"),
    ]
    missing = [r for r in required if not os.path.isfile(os.path.join(sdir, r)) or os.path.getsize(os.path.join(sdir, r)) == 0]
    if missing:
        raise AssertionError(f"Missing or empty elemental skills under {sdir}: {missing}")

    md_files = []
    for dirpath, _dirnames, filenames in os.walk(sdir):
        for fn in filenames:
            if fn.endswith(".md"):
                md_files.append(os.path.join(dirpath, fn))
    total_bytes = sum(os.path.getsize(p) for p in md_files)
    total_kb = total_bytes / 1024.0
    if total_kb > max_kb:
        raise AssertionError(
            f"Active skills/**/*.md budget exceeded: {total_kb:.1f} KB > {max_kb:.1f} KB across {len(md_files)} files. "
            "Move reference material to docs/reference/ or docs/models/."
        )
    print(f"[PASS] Active skills budget ({len(md_files)} files, {total_kb:.1f}/{max_kb:.1f} KB, 3 elemental skills present)")


def check_host_cache_centralized():
    """Fail when cache, temp, or shared-memory creation bypasses the host-cache helper.

    Production C++ lives in src/. Python tools and kernel-build scripts are scanned too.
    tests/ is excluded: CPU fixtures create short-lived files and are not a serve leak path.
    """
    allow = {
        # Helper implementations. All other production call sites must go through these.
        "src/xe_host_cache.hpp": "C++ helper owns shm_open, mkstemp, tmpfs checks, and cache roots",
        "tools/xe_host_cache.py": "Python helper owns tempfile.mkstemp and cache-root selection",
        # Recommendation text prints a default profile path; it does not create the file.
        "src/hardware_recommend.hpp": "printed --moe-hot-profile default path, not a cache write",
        # MAP_SHARED is the mmap flag constant, not a shared-memory object.
        "src/platform_compat.hpp": "Windows mmap flag constant MAP_SHARED",
        # Read-only checkpoint mapping of an existing Engram table.
        "src/hy41_engram.cpp": "MAP_SHARED read of an existing checkpoint file, not a new cache",
        # io_uring rings are kernel mappings of an already-open ring fd.
        "src/dsv41_engram_coalesce.hpp": "MAP_SHARED io_uring ring mmap, not a host cache file",
    }
    banned = re.compile(
        r"\bshm_open\s*\(|\bmemfd_create\s*\(|\bmkstemp\s*\(|\bmkostemp\s*\(|\btmpfile\s*\(|"
        r"tempfile\.mkstemp|/dev/shm|XDG_CACHE_HOME|XDG_RUNTIME_DIR|XDG_DATA_HOME|\bTMPDIR\b|"
        r"[\"']/tmp/|\.cache/"
    )
    roots = [os.path.join(ROOT, name) for name in ("src", "tools", "scripts", "kernels")]
    bad = []
    scanned = 0
    for base in roots:
        if not os.path.isdir(base):
            continue
        for dirpath, _dirnames, filenames in os.walk(base):
            for fn in filenames:
                if os.path.splitext(fn)[1] not in {".cpp", ".hpp", ".h", ".c", ".py", ".sh"}:
                    continue
                path = os.path.join(dirpath, fn)
                rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
                if rel in allow:
                    continue
                text = open(path, encoding="utf-8", errors="replace").read()
                text = re.sub(r"//.*?$|/\*.*?\*/", "", text, flags=re.M | re.S)
                text = re.sub(r"(?m)^\s*#.*$", "", text)
                scanned += 1
                for i, line in enumerate(text.splitlines(), 1):
                    if banned.search(line):
                        bad.append(f"{rel}:{i}: {line.strip()[:160]}")
    if bad:
        raise AssertionError(
            "host cache/temp/shm creation outside src/xe_host_cache.hpp or tools/xe_host_cache.py:\n  "
            + "\n  ".join(bad[:40])
        )
    # The kernel Docker stage copies only kernels/ plus this helper. Without the
    # COPY and the dockerignore allowlist, BUILD_KERNELS=local fails before ocloc.
    build_all = open(os.path.join(ROOT, "kernels", "build_all.sh"), encoding="utf-8", errors="replace").read()
    if "xe_host_cache" in build_all:
        df_txt = open(os.path.join(ROOT, "Dockerfile"), encoding="utf-8", errors="replace").read()
        ignore_txt = open(os.path.join(ROOT, ".dockerignore"), encoding="utf-8", errors="replace").read()
        if "COPY tools/xe_host_cache.py" not in df_txt:
            raise AssertionError("Dockerfile kernels stage must COPY tools/xe_host_cache.py")
        if "!tools/xe_host_cache.py" not in ignore_txt:
            raise AssertionError(".dockerignore must re-include tools/xe_host_cache.py for the kernel build")
    print(f"[PASS] Host cache centralization gate ({scanned} files, {len(allow)} allowlisted)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Permanent static reliability, ABI, modularity & hygiene gates for xe-serve.")
    ap.add_argument("-j", "--jobs", type=int, default=None,
                    help="Max parallel workers for gcc -E and g++ -fsyntax-only (default: RAM-aware CPU count)")
    ap.add_argument("--skip-cpp", action="store_true",
                    help="Skip the C++ -O2 -fsyntax-only warning check (for docs-only or rapid inner-loop runs; never in CI)")
    args = ap.parse_args()
    if args.jobs is not None:
        if args.jobs < 1:
            ap.error("--jobs must be >= 1")
        _AUDIT_JOBS = args.jobs
    _warm_gcc_e(_all_cl_preprocess_pairs())
    check_macro_self_shadowing()
    check_kernel_abi()
    check_qwen38_gpu_test_abi()
    check_duplicate_cl_kernels()
    check_decode128_spill_coverage()
    check_subgroup_reqd_size()
    if args.skip_cpp:
        print("[SKIP] C++ -Wall -Wextra -Wuninitialized check (--skip-cpp)")
    else:
        check_cpp_warnings()
    check_install_sh()
    check_privacy()
    check_h2d_lifetimes()
    check_hot_decode_no_sync()
    check_hot_path_no_raw_sleep()
    check_no_raw_ze_mem_free()
    check_header_modularity_budget()
    check_docker_and_release_parity()
    check_tests_wired_into_ci()
    check_spdx_headers()
    check_xe_core_contract()
    check_doc_cli_flags_and_env()
    check_release_claim_and_sha_hygiene()
    check_readme_hygiene()
    check_igc_dot_acc_sat_bug()
    check_igc_2d_block_vector_ptr_bug()
    check_slm_reduction_result_slot()
    check_qwen4_slot_tables_sized()
    check_math_family_consistency()
    check_no_null_env_str_to_std_string()
    check_skill_budget()
    check_host_cache_centralized()
    print("ALL STATIC STABILITY GATES PASSED!")
