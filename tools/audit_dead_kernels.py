#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Cross-reference auditor for OpenCL __kernel definitions vs all repo references.

Parses every __kernel definition across kernels/*.cl (including macro-generated
kernels via `gcc -E` using the exact -D flags from kernels/build_all.sh) and
cross-references them against ALL literal, format-string, concatenation, and
macro references across src/, tests/, tools/, scripts/, install.sh, and CI.

Also audits dual-compiled *_decode128 twins for kernels that are never loaded
from the 128-GRF module and can be pruned with #ifndef <MOD>_DECODE128_ONLY.

Usage:
    python3 tools/audit_dead_kernels.py [--json out.json] [--file foo.cl] [--verbose]
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KERNELS_DIR = ROOT / "kernels"

SCAN_DIRS = ("src", "tests", "tools", "scripts", ".github")
SCAN_ROOT_FILES = ("install.sh", "CMakeLists.txt")
CODE_SUFFIXES = {
    ".cpp", ".hpp", ".h", ".cc", ".c", ".py", ".sh", ".ps1", ".rs", ".yml", ".yaml", ".cmake", ".txt"
}

# Match `__kernel` or `kernel` followed by optional __attribute__((...)) / reqd_work_group_size / etc. then `void name(`
KERNEL_DEF_RE = re.compile(
    r"\b(?:__)?kernel\b"
    r"(?:\s+__attribute__\s*\(\s*\([^)]*(?:\([^)]*\)[^)]*)*\)\s*\))*"
    r"\s+void\s+([A-Za-z_]\w*)\s*\(",
    re.S,
)

# Line marker emitted by `gcc -E`: `# 123 "kernels/foo.cl" ...`
LINE_MARKER_RE = re.compile(r'^#\s+(\d+)\s+"([^"]+)"')

# C/C++ comment & string scanner (preserves strings while stripping comments)
CPP_TOK_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*.*?\*/',
    re.S,
)

# Python / Shell comment & string scanner (conservative: keeps all strings)
PY_STR_RE = re.compile(
    r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|#[^\n]*'
)

# Generic string literal extractor
STR_LIT_RE = re.compile(r'"((?:\\.|[^"\\])*)"')

# Format specifier pattern for printf / snprintf / Python % / {} formatting
PRINTF_FMT_RE = re.compile(r"%(?:\d+\$)?[-+# 0]*(?:\d+|\*)?(?:\.(?:\d+|\*))?(?:hh|h|ll|l|z|t|j)?[diuoxXfFeEgGaAcspn]")
BRACE_FMT_RE = re.compile(r"\{[^{}]*\}")


def load_build_targets():
    build_text = (KERNELS_DIR / "build_all.sh").read_text(encoding="utf-8")
    start = build_text.index("TARGETS = [")
    end = build_text.index("def ze_info_text")
    targets_src = build_text[start:end].split("=", 1)[1].strip()
    return ast.literal_eval(targets_src)


def preprocess_target(item):
    stem, cl_file, opts, expected_count = item
    defs = [tok for tok in opts.split() if tok.startswith("-D")]
    cl_path = KERNELS_DIR / cl_file
    cmd = ["gcc", "-E", "-x", "c", "-I", str(KERNELS_DIR), *defs, str(cl_path)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return stem, cl_file, expected_count, [], f"gcc -E failed: {r.stderr[-300:]}"

    # Track line numbers and source files via line markers
    lines = r.stdout.splitlines()
    cur_file = str(cl_path)
    cur_line = 1
    # Build mapping from character offset in filtered text -> (file, line)
    filtered_lines = []
    line_origins = []
    for raw in lines:
        m = LINE_MARKER_RE.match(raw)
        if m:
            cur_line = int(m.group(1))
            cur_file = m.group(2)
            continue
        filtered_lines.append(raw)
        line_origins.append((cur_file, cur_line))
        cur_line += 1

    text = "\n".join(filtered_lines)
    # Build line start offsets for fast binary lookup
    line_starts = [0]
    pos = 0
    for ln in filtered_lines:
        pos += len(ln) + 1
        line_starts.append(pos)

    import bisect

    kernels = []
    seen = set()
    for m in KERNEL_DEF_RE.finditer(text):
        kname = m.group(1)
        if kname in seen:
            continue
        seen.add(kname)
        line_idx = bisect.bisect_right(line_starts, m.start()) - 1
        line_idx = max(0, min(line_idx, len(line_origins) - 1))
        src_file, src_line = line_origins[line_idx]
        try:
            rel = str(Path(src_file).resolve().relative_to(ROOT))
        except Exception:
            rel = src_file
        kernels.append((kname, rel, src_line))

    return stem, cl_file, expected_count, kernels, None


def strip_comments_cpp(text: str) -> str:
    def repl(m: re.Match) -> str:
        s = m.group(0)
        if s.startswith(("//", "/*")):
            return "\n" * s.count("\n")
        return s
    return CPP_TOK_RE.sub(repl, text)


def strip_comments_py(text: str) -> str:
    def repl(m: re.Match) -> str:
        s = m.group(0)
        if s.startswith("#"):
            return ""
        return s
    return PY_STR_RE.sub(repl, text)


def collect_repo_files() -> list[Path]:
    files = []
    for d in SCAN_DIRS:
        p = ROOT / d
        if not p.exists():
            continue
        for f in sorted(p.rglob("*")):
            if not f.is_file():
                continue
            if f.name == "audit_dead_kernels.py":
                continue
            if f.suffix in CODE_SUFFIXES or f.name in ("CMakeLists.txt",):
                files.append(f)
    for rf in SCAN_ROOT_FILES:
        p = ROOT / rf
        if p.is_file():
            files.append(p)
    return files


def extract_code_and_literals(files: list[Path]):
    """Read all repo files, separating comment-stripped code from raw text,
    and extracting candidate dynamic kernel-name patterns (prefixes, format strings,
    token-paste macros)."""
    file_raw: dict[str, str] = {}
    file_code: dict[str, str] = {}

    # Exact identifier tokens appearing in code (comment-stripped)
    exact_code_refs: dict[str, list[tuple[str, int]]] = defaultdict(list)
    exact_raw_refs: dict[str, list[tuple[str, int]]] = defaultdict(list)

    # Dynamic pattern candidates: (kind, regex_or_prefix, rel_path, lineno, snippet)
    prefix_literals: list[tuple[str, str, int, str]] = []
    format_patterns: list[tuple[re.Pattern, str, str, int, str]] = []
    token_paste_fragments: list[tuple[str, str, int, str]] = []

    # Common non-kernel prefix noise to ignore when checking dynamic prefix matches
    IGNORE_PREFIXES = {
        "test_", "http_", "https_", "error_", "warn_", "info_", "debug_",
        "json_", "file_", "path_", "model_", "layer_", "layers_", "weight_",
        "weights_", "tensor_", "config_", "cache_", "block_", "token_",
        "prompt_", "batch_", "device_", "kernel_", "module_", "buffer_",
        "memory_", "queue_", "event_", "graph_", "state_", "input_",
        "output_", "alloc_", "build_", "check_", "print_", "write_",
        "read_", "load_", "save_", "init_", "free_", "sync_", "copy_",
        "send_", "recv_", "open_", "close_", "start_", "stop_", "reset_",
        "clear_", "flush_", "drain_", "wait_", "lock_", "unlock_",
        "bmg_", "lnl_", "ptl_", "acm_", "xe_serve_", "XE_", "ZE_", "VK_",
    }

    for f in files:
        rel = str(f.relative_to(ROOT))
        raw = f.read_text(encoding="utf-8", errors="ignore")
        file_raw[rel] = raw
        if f.suffix in (".cpp", ".hpp", ".h", ".cc", ".c", ".rs"):
            code = strip_comments_cpp(raw)
        elif f.suffix in (".py", ".sh", ".yml", ".yaml", ".cmake", ".ps1"):
            code = strip_comments_py(raw)
        else:
            code = raw
        file_code[rel] = code

        code_lines = code.splitlines()
        raw_lines = raw.splitlines()

        # Scan for string literals that participate in dynamic construction or formatting
        for lineno, line in enumerate(code_lines, 1):
            if '"' in line:
                for m in STR_LIT_RE.finditer(line):
                    lit = m.group(1)
                    if not lit or len(lit) < 3:
                        continue
                    # 1. Format strings containing % or {} that look like kernel names
                    if ("%" in lit or "{" in lit) and re.match(r"^[A-Za-z0-9_%{}.$:-]+$", lit):
                        # Must contain at least one letter + underscore
                        if "_" in lit and re.search(r"[a-z]", lit):
                            # Build regex from format string
                            pat_str = lit
                            has_fmt = False
                            if PRINTF_FMT_RE.search(pat_str):
                                has_fmt = True
                                parts = PRINTF_FMT_RE.split(pat_str)
                                pat_regex = "^" + "[A-Za-z0-9_]+".join(re.escape(p) for p in parts) + "$"
                            elif BRACE_FMT_RE.search(pat_str):
                                has_fmt = True
                                parts = BRACE_FMT_RE.split(pat_str)
                                pat_regex = "^" + "[A-Za-z0-9_]+".join(re.escape(p) for p in parts) + "$"
                            if has_fmt:
                                # Reject overly generic patterns like "^[A-Za-z0-9_]+_[A-Za-z0-9_]+$"
                                literal_chars = sum(len(p) for p in parts)
                                if literal_chars >= 4:
                                    try:
                                        format_patterns.append((re.compile(pat_regex), lit, rel, lineno, line.strip()[:140]))
                                    except re.error:
                                        pass
                    # 2. Prefix string literals used in concatenation or ending in _ / _b / _m / _s / _d / _t
                    if re.fullmatch(r"[a-z][a-z0-9_]{2,}", lit):
                        after = line[m.end():].lstrip()
                        before = line[:m.start()].rstrip()
                        is_concat = (
                            after.startswith("+")
                            or after.startswith(") +")
                            or after.startswith(")+")
                            or after.startswith("<<")
                            or before.endswith("+")
                            or before.endswith("<<")
                            or "std::string(" in before[-20:]
                            or "snprintf" in line
                            or "get_kernel" in line
                            or "append(" in line
                        )
                        looks_like_kprefix = (
                            lit.endswith(("_", "_b", "_m", "_s", "_d", "_t", "_g", "_k", "_v", "_r"))
                            and "_" in lit
                            and len(lit) >= 5
                        )
                        if (is_concat or looks_like_kprefix) and lit not in IGNORE_PREFIXES:
                            if is_concat or any(
                                lit.startswith(p)
                                for p in (
                                    "xe2_", "qwen", "q4df_", "ink2_", "hy41_", "nh_", "glm5_",
                                    "dsv41_", "exl3_", "nc_", "mg_", "mgx_", "hf_", "xebit3_",
                                    "lfm3_", "gemma4_", "attn_", "xf_", "xf4_", "mc55_",
                                    "xedraft_", "vis_", "fused_", "topk", "logit_", "lm_head",
                                    "rmsnorm", "silu", "gelu", "rope", "kv_", "moe_",
                                )
                            ):
                                prefix_literals.append((lit, rel, lineno, line.strip()[:140]))

            # 3. C preprocessor token-pasting macros (##)
            if "##" in line and f.suffix in (".cpp", ".hpp", ".h", ".cc"):
                for tok in re.findall(r"([a-z][a-z0-9_]{3,})\s*##", line):
                    token_paste_fragments.append((tok, rel, lineno, line.strip()[:140]))

    return file_raw, file_code, prefix_literals, format_patterns, token_paste_fragments


def analyze_decode128_module_usage(file_code: dict[str, str], targets):
    """Map every *_decode128 module stem to exact & prefix kernel lookups in src/ and tests/."""
    decode128_stems = {t[0] for t in targets if t[0].endswith("_decode128")}
    # Track variable names assigned from load_module(..., "<stem>")
    load_re = re.compile(r'\b([A-Za-z_]\w*)\s*=\s*[\w.\->]*load_module\s*\(\s*[^,]+,\s*"([A-Za-z0-9_]+)"')
    # Also handle member / local variables initialized via load_module in ternary or helper
    global_var_to_stems: dict[str, set[str]] = defaultdict(set)
    for rel, code in file_code.items():
        if not rel.startswith(("src/", "tests/")):
            continue
        for var, stem in load_re.findall(code):
            global_var_to_stems[var].add(stem)

    # For each decode128 stem, collect all exact names and prefix strings looked up on its var(s)
    dec128_exact: dict[str, set[str]] = defaultdict(set)
    dec128_prefixes: dict[str, set[str]] = defaultdict(set)
    dec128_unresolved_vars: dict[str, list[str]] = defaultdict(list)

    # Also detect wrapper lambdas like `auto kg128 = [&](const char* n) { return ... get_kernel(mod_glm128, n); }`
    get_k_re = re.compile(r'(?:try_get_kernel|get_kernel|clone_kernel)\s*\(\s*([^,;]+?)\s*,\s*([^)]+)\)')

    for rel, code in file_code.items():
        if not rel.startswith(("src/", "tests/")):
            continue
        local_var_to_stems: dict[str, set[str]] = defaultdict(set)
        for var, stem in load_re.findall(code):
            local_var_to_stems[var].add(stem)

        # Find 1-arg wrapper lambdas that wrap a decode128 module var
        wrapper_to_stems: dict[str, set[str]] = defaultdict(set)
        for wm in re.finditer(
            r'\bauto\s+([A-Za-z_]\w*)\s*=\s*\[[^\]]*\]\s*\(\s*(?:const\s+char\s*\*|const\s+std::string\s*&?)\s*[A-Za-z_]\w*\s*\)\s*\{([^}]+)\}',
            code,
        ):
            wname, body = wm.group(1), wm.group(2)
            for gk in get_k_re.finditer(body):
                mod_expr = gk.group(1)
                for tok in re.findall(r"\b[A-Za-z_]\w*\b", mod_expr):
                    stems = local_var_to_stems.get(tok) or global_var_to_stems.get(tok)
                    if stems:
                        wrapper_to_stems[wname].update(stems & decode128_stems)

        # Inspect direct get_kernel / try_get_kernel calls
        for gk in get_k_re.finditer(code):
            mod_expr, name_expr = gk.group(1).strip(), gk.group(2).strip()
            stems_hit = set()
            for tok in re.findall(r"\b[A-Za-z_]\w*\b", mod_expr):
                stems = local_var_to_stems.get(tok) or global_var_to_stems.get(tok)
                if stems:
                    stems_hit.update(stems & decode128_stems)
            if not stems_hit:
                continue
            lits = STR_LIT_RE.findall(name_expr)
            if len(lits) == 1 and re.fullmatch(r'\s*(?:std::string\s*\(\s*)?"[A-Za-z0-9_]+"(?:\s*\))?(?:\.c_str\(\))?\s*', name_expr):
                for s in stems_hit:
                    dec128_exact[s].add(lits[0])
            elif lits:
                for s in stems_hit:
                    for lit in lits:
                        if len(lit) >= 4:
                            dec128_prefixes[s].add(lit)
            else:
                # Dynamic variable name (e.g. `nm`, `kname`, `n`)
                for s in stems_hit:
                    dec128_unresolved_vars[s].append(f"{rel}: {gk.group(0)[:100]}")

        # Inspect wrapper calls like `kg128("name")`
        for wname, stems in wrapper_to_stems.items():
            if not stems:
                continue
            for call in re.finditer(r"\b" + re.escape(wname) + r"\s*\(([^)]+)\)", code):
                arg = call.group(1).strip()
                lits = STR_LIT_RE.findall(arg)
                if len(lits) == 1 and re.fullmatch(r'"[A-Za-z0-9_]+"', arg):
                    for s in stems:
                        dec128_exact[s].add(lits[0])
                elif lits:
                    for s in stems:
                        for lit in lits:
                            if len(lit) >= 4:
                                dec128_prefixes[s].add(lit)
                else:
                    for s in stems:
                        dec128_unresolved_vars[s].append(f"{rel}: {wname}({arg[:80]})")

    return dec128_exact, dec128_prefixes, dec128_unresolved_vars


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit dead and redundant OpenCL kernels across xe-serve.")
    ap.add_argument("--json", type=Path, default=None, help="Write detailed JSON report to path")
    ap.add_argument("--file", type=str, default=None, help="Filter report to one .cl filename")
    ap.add_argument("--verbose", action="store_true", help="Print every dead/comment-only/dynamic kernel")
    ap.add_argument("--decode128-audit", action="store_true", help="Print per-twin decode128 pruning opportunities")
    args = ap.parse_args()

    if not shutil.which("gcc"):
        print("ERROR: gcc is required for OpenCL preprocessing", file=sys.stderr)
        return 2

    targets = load_build_targets()
    jobs = [(t[0], t[1], t[2], t[3]) for t in targets]

    workers = max(1, min(16, os.cpu_count() or 4))
    target_kernels: dict[str, list[tuple[str, str, int]]] = {}
    all_kernels: dict[str, dict] = {}
    count_mismatches = []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for stem, cl_file, expected_n, kernels, err in pool.map(preprocess_target, jobs):
            if err:
                print(f"ERROR preprocessing {stem} ({cl_file}): {err}", file=sys.stderr)
                return 2
            target_kernels[stem] = kernels
            if len(kernels) != expected_n:
                count_mismatches.append((stem, cl_file, len(kernels), expected_n))
            for kname, rel_src, line in kernels:
                entry = all_kernels.setdefault(
                    kname,
                    {
                        "name": kname,
                        "cl_file": cl_file,
                        "def_file": rel_src,
                        "def_line": line,
                        "stems": [],
                    },
                )
                if stem not in entry["stems"]:
                    entry["stems"].append(stem)

    if count_mismatches:
        print("WARNING: gcc -E kernel count != build_all.sh expected count on:", file=sys.stderr)
        for stem, cl_file, got, exp in count_mismatches:
            print(f"  {stem} ({cl_file}): got {got}, expected {exp}", file=sys.stderr)

    files = collect_repo_files()
    file_raw, file_code, prefix_literals, format_patterns, token_paste_fragments = extract_code_and_literals(files)

    # Also check internal calls inside kernels/*.cl and kernels/*.h (pre-indexed for O(1) lookup)
    from collections import Counter
    kernel_files = sorted(list(KERNELS_DIR.glob("*.cl")) + list(KERNELS_DIR.glob("*.h")))
    call_ident_re = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
    kernel_call_counts = {
        p.name: Counter(call_ident_re.findall(strip_comments_cpp(p.read_text(encoding="utf-8", errors="ignore"))))
        for p in kernel_files
    }

    # Build fast inverted index of all words in code and raw text across repo files
    word_re = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
    code_word_files: dict[str, set[str]] = defaultdict(set)
    raw_word_files: dict[str, set[str]] = defaultdict(set)
    for rel, code in file_code.items():
        for w in set(word_re.findall(code)):
            code_word_files[w].add(rel)
    for rel, raw in file_raw.items():
        for w in set(word_re.findall(raw)):
            raw_word_files[w].add(rel)

    # Deduplicate prefix literals and token paste fragments
    unique_prefixes: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    for lit, rel, ln, snip in prefix_literals:
        if len(unique_prefixes[lit]) < 5:
            unique_prefixes[lit].append((rel, ln, snip))
    sorted_prefixes = sorted(unique_prefixes.keys(), key=len, reverse=True)

    unique_tpaste: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    for tok, rel, ln, snip in token_paste_fragments:
        if len(unique_tpaste[tok]) < 5:
            unique_tpaste[tok].append((rel, ln, snip))

    # Classify every kernel
    classified: dict[str, dict] = {}
    counts_by_status = defaultdict(int)
    by_cl_file: dict[str, list[dict]] = defaultdict(list)

    for kname, info in sorted(all_kernels.items()):
        code_hits = sorted(code_word_files.get(kname, set()))
        raw_hits = sorted(raw_word_files.get(kname, set()))
        src_hits = [r for r in code_hits if r.startswith("src/")]
        test_hits = [r for r in code_hits if r.startswith("tests/")]
        other_hits = [r for r in code_hits if not r.startswith(("src/", "tests/"))]
        comment_only_hits = [r for r in raw_hits if r not in code_hits]

        dyn_matches = []
        if not src_hits:
            # Check format strings
            for pat, lit, rel, ln, snip in format_patterns:
                if pat.match(kname):
                    dyn_matches.append({"kind": "format", "pattern": lit, "file": rel, "line": ln, "snippet": snip})
            # Check prefix literals
            for pref in sorted_prefixes:
                if kname.startswith(pref) and kname != pref:
                    for rel, ln, snip in unique_prefixes[pref][:2]:
                        dyn_matches.append({"kind": "prefix", "pattern": pref, "file": rel, "line": ln, "snippet": snip})
            # Check token paste
            for tok, sites in unique_tpaste.items():
                if kname.startswith(tok):
                    for rel, ln, snip in sites[:2]:
                        dyn_matches.append({"kind": "token_paste", "pattern": tok, "file": rel, "line": ln, "snippet": snip})

        # Check if called from another kernel/helper inside kernels/*.cl/*.h
        cl_call_hits = []
        for kf_name, counts in kernel_call_counts.items():
            c = counts.get(kname, 0)
            if (kf_name == info["cl_file"] and c > 1) or (kf_name != info["cl_file"] and c > 0):
                cl_call_hits.append(kf_name)

        if src_hits:
            status = "LIVE_SRC_EXACT"
        elif test_hits or other_hits:
            status = "LIVE_TEST_OR_TOOL_EXACT"
        elif dyn_matches:
            status = "DYNAMIC_PATTERN_MATCH"
        elif cl_call_hits:
            status = "INTERNAL_CL_CALL"
        elif comment_only_hits:
            status = "COMMENT_ONLY_REF"
        else:
            status = "PROVEN_DEAD"

        rec = {
            **info,
            "status": status,
            "src_hits": src_hits,
            "test_hits": test_hits,
            "other_hits": other_hits,
            "comment_only_hits": comment_only_hits,
            "dynamic_matches": dyn_matches[:10],
            "cl_call_hits": cl_call_hits,
        }
        classified[kname] = rec
        counts_by_status[status] += 1
        by_cl_file[info["cl_file"]].append(rec)

    # Audit *_decode128 twins
    dec128_exact, dec128_prefixes, dec128_unresolved = analyze_decode128_module_usage(file_code, targets)
    decode128_report = {}
    for stem, cl_file, opts, expected_n, check_all, dec_prefixes in targets:
        if not stem.endswith("_decode128"):
            continue
        klist = [k for k, _, _ in target_kernels[stem]]
        ex = dec128_exact.get(stem, set())
        pr = dec128_prefixes.get(stem, set())
        unres = dec128_unresolved.get(stem, [])
        never_in_dec128 = []
        used_in_dec128 = []
        for k in klist:
            if k in ex or any(k.startswith(p) for p in pr):
                used_in_dec128.append(k)
            else:
                never_in_dec128.append(k)
        decode128_report[stem] = {
            "cl_file": cl_file,
            "total_in_decode128": len(klist),
            "used_exact_or_prefix": len(used_in_dec128),
            "not_matched_in_decode128": len(never_in_dec128),
            "unresolved_dynamic_calls": len(unres),
            "unresolved_samples": unres[:10],
            "unmatched_kernels": never_in_dec128,
            "check_all_zero_spill": check_all,
            "build_all_dec_prefixes": list(dec_prefixes) if dec_prefixes else None,
        }

    # Print summary
    total_unique = len(classified)
    total_compiled_instances = sum(len(v) for v in target_kernels.values())
    print(f"=== OpenCL Kernel Audit ({len(targets)} build targets, {total_compiled_instances} compiled instances, {total_unique} unique __kernel symbols) ===")
    if count_mismatches:
        print(f"WARNING: {len(count_mismatches)} target(s) had gcc -E count != build_all.sh expected count!")
    else:
        print("OK: gcc -E kernel count matches build_all.sh expected count on ALL targets!")
    print()
    for st in ("LIVE_SRC_EXACT", "LIVE_TEST_OR_TOOL_EXACT", "DYNAMIC_PATTERN_MATCH", "INTERNAL_CL_CALL", "COMMENT_ONLY_REF", "PROVEN_DEAD"):
        print(f"  {st:26s}: {counts_by_status[st]:4d}")
    print()

    print(f"{'CL File':30s} {'Uniq':>5s} {'Src':>5s} {'Tst':>5s} {'Dyn':>5s} {'Cmt':>5s} {'DEAD':>5s}")
    print("-" * 68)
    for cl_file in sorted(by_cl_file.keys()):
        if args.file and cl_file != args.file:
            continue
        recs = by_cl_file[cl_file]
        c = defaultdict(int)
        for r in recs:
            c[r["status"]] += 1
        print(
            f"{cl_file:30s} {len(recs):5d} {c['LIVE_SRC_EXACT']:5d} "
            f"{c['LIVE_TEST_OR_TOOL_EXACT']:5d} {c['DYNAMIC_PATTERN_MATCH']:5d} "
            f"{c['COMMENT_ONLY_REF']:5d} {c['PROVEN_DEAD']:5d}"
        )

    if args.verbose:
        print("\n=== PROVEN_DEAD & COMMENT_ONLY_REF & LIVE_TEST_OR_TOOL_EXACT DETAILS ===")
        for cl_file in sorted(by_cl_file.keys()):
            if args.file and cl_file != args.file:
                continue
            interesting = [
                r for r in by_cl_file[cl_file]
                if r["status"] in ("PROVEN_DEAD", "COMMENT_ONLY_REF", "DYNAMIC_PATTERN_MATCH", "LIVE_TEST_OR_TOOL_EXACT")
            ]
            if not interesting:
                continue
            print(f"\n--- {cl_file} ---")
            for r in interesting:
                extra = ""
                if r["status"] == "DYNAMIC_PATTERN_MATCH":
                    pats = sorted({d["pattern"] for d in r["dynamic_matches"]})
                    extra = f" patterns={pats[:4]}"
                elif r["status"] == "COMMENT_ONLY_REF":
                    extra = f" comments={r['comment_only_hits'][:4]}"
                elif r["status"] == "LIVE_TEST_OR_TOOL_EXACT":
                    extra = f" tests/tools={(r['test_hits'] + r['other_hits'])[:4]}"
                print(f"  [{r['status']:23s}] {r['def_file']}:{r['def_line']} {r['name']} (stems={r['stems']}){extra}")

    if args.decode128_audit:
        print("\n=== *_decode128 TWIN PRUNING AUDIT ===")
        print(f"{'Stem':30s} {'Tot':>5s} {'Used':>5s} {'Unm':>5s} {'Unres':>5s}")
        print("-" * 55)
        for stem, info in sorted(decode128_report.items()):
            print(
                f"{stem:30s} {info['total_in_decode128']:5d} {info['used_exact_or_prefix']:5d} "
                f"{info['not_matched_in_decode128']:5d} {info['unresolved_dynamic_calls']:5d}"
            )

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": {
                "total_targets": len(targets),
                "total_compiled_instances": total_compiled_instances,
                "total_unique_kernels": total_unique,
                "count_mismatches": count_mismatches,
                "by_status": dict(counts_by_status),
            },
            "kernels": classified,
            "decode128_twins": decode128_report,
        }
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON audit report to {args.json}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
