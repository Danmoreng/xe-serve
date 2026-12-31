#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""CPU-only OpenCL fleet miner: .ze_info + ISA disassembly + static source audit.

Reads every AOT module built by kernels/build_all.sh (bmg_g21 and bmg_g31),
parses .ze_info (GRF mode, SIMD width, SLM bytes, barriers, reqd work-group
size), reads per-kernel ELF .text sizes, optionally runs `ocloc disasm` for an
ISA instruction mix, and walks every kernels/*.cl / *.h `__kernel` body to flag
lane-divergent branches (§3 Law 1), integer div/mod in K loops, and unguarded
FP64. Emits a JSON dataset plus a Top-25 Occupancy & ALU Bottleneck
Leaderboard.

Usage:
  python3 tools/analyze_ze_info_fleet.py \\
      --build-dir <scratch-build-dir> --out-json <out.json> --out-md <out.md>
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import math
import re
import struct
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT_DEFAULT = Path(__file__).resolve().parent.parent
STRIP_COMMENTS_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
FP64_GUARDS = ("XE2_PORTABLE_SPV", "XE2_PENALTY_USE_FP64")
DOUBLE_RE = re.compile(r"\bdouble\b")

# ---------------------------------------------------------------------------
# build_all.sh TARGETS
# ---------------------------------------------------------------------------

def load_targets(root: Path):
    build = (root / "kernels" / "build_all.sh").read_text()
    raw = build[build.index("TARGETS = ["):build.index("def ze_info_text")]
    targets = ast.literal_eval(raw.split("=", 1)[1].strip())
    out = []
    for stem, cl_file, options, kernel_count, check_all, dec_prefixes in targets:
        out.append({
            "stem": stem,
            "cl_file": cl_file,
            "options": options,
            "kernel_count": kernel_count,
            "check_all": bool(check_all),
            "dec_prefixes": list(dec_prefixes) if dec_prefixes else None,
        })
    return out


# ---------------------------------------------------------------------------
# ELF / .ze_info parsing
# ---------------------------------------------------------------------------

def ze_info_text(payload: bytes) -> str:
    shoff = struct.unpack_from("<Q", payload, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", payload, 0x3A)
    secs = [struct.unpack_from("<IIQQQQIIQQ", payload, shoff + i * shentsize) for i in range(shnum)]
    stro = secs[shstrndx][4]
    for sec in secs:
        name = payload[stro + sec[0]:payload.index(b"\0", stro + sec[0])].decode()
        if name == ".ze_info":
            return payload[sec[4]:sec[4] + sec[5]].decode()
    raise RuntimeError(".ze_info section not found")


def elf_kernel_sections(payload: bytes) -> dict[str, int]:
    shoff = struct.unpack_from("<Q", payload, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", payload, 0x3A)
    secs = [struct.unpack_from("<IIQQQQIIQQ", payload, shoff + i * shentsize) for i in range(shnum)]
    stro = secs[shstrndx][4]
    sizes: dict[str, int] = {}
    for sec in secs:
        name = payload[stro + sec[0]:payload.index(b"\0", stro + sec[0])].decode()
        if name.startswith(".text."):
            sizes[name[len(".text."):]] = sec[5]
    return sizes


def _int_field(block: str, key: str) -> int | None:
    m = re.search(rf"(?m)^\s+{re.escape(key)}:\s+(\d+)\s*$", block)
    return int(m.group(1)) if m else None


def _bool_field(block: str, key: str) -> bool:
    m = re.search(rf"(?m)^\s+{re.escape(key)}:\s+(true|false)\s*$", block)
    return bool(m and m.group(1) == "true")


def _wg_field(block: str, key: str):
    m = re.search(rf"(?m)^\s+{re.escape(key)}:\s*\[\s*(\d+),\s*(\d+),\s*(\d+)\s*\]", block)
    if not m:
        return None
    return [int(m.group(1)), int(m.group(2)), int(m.group(3))]


def parse_ze_info(payload: bytes) -> dict[str, dict]:
    txt = ze_info_text(payload)
    kblock = txt.split("kernels_misc_info:", 1)[0]
    kernels: dict[str, dict] = {}
    for m in re.finditer(r"- name:\s+([A-Za-z0-9_]+)\n(.*?)(?=\n  - name:|\Z)", kblock, re.S):
        name, sec = m.group(1), m.group(2)
        if name == "Intel_Symbol_Table_Void_Program":
            continue
        grf = _int_field(sec, "grf_count")
        if grf is None:
            continue
        rws = _wg_field(sec, "reqd_work_group_size") or _wg_field(sec, "required_work_group_size")
        slm = _int_field(sec, "slm_size") or 0
        barrier_count = _int_field(sec, "barrier_count") or 0
        simd = _int_field(sec, "simd_size") or 0
        reqd_sg = _int_field(sec, "intel_reqd_sub_group_size")
        spill = _int_field(sec, "per_thread_scratch_size")
        if spill is None:
            spill = _int_field(sec, "spill_size") or 0
        kernels[name] = {
            "grf_count": grf,
            "simd_size": simd,
            "slm_size": slm,
            "barrier_count": barrier_count,
            "reqd_work_group_size": rws,
            "reqd_sub_group_size": reqd_sg,
            "has_dpas": _bool_field(sec, "has_dpas"),
            "indirect_stateless_count": _int_field(sec, "indirect_stateless_count") or 0,
            "spill_size": spill,
        }
    return kernels


# ---------------------------------------------------------------------------
# ISA disassembly + instruction mix
# ---------------------------------------------------------------------------

def run_disasm(bin_path: Path, dump_dir: Path, ocloc: str = "ocloc") -> str | None:
    marker = dump_dir / "sections.txt"
    if not marker.exists():
        dump_dir.mkdir(parents=True, exist_ok=True)
        try:
            r = subprocess.run(
                [ocloc, "disasm", "-file", str(bin_path), "-dump", str(dump_dir)],
                capture_output=True, text=True, timeout=300,
            )
            if r.returncode != 0 and not marker.exists():
                return f"ocloc disasm rc={r.returncode}: {(r.stderr or r.stdout)[:200]}"
        except (OSError, subprocess.TimeoutExpired) as e:
            return str(e)
    return None


BRANCH_OPS = {"goto", "jmpi", "brc", "if", "call", "ret", "join", "jmp", "brd"}
MEM_OPS = {"send", "sendc", "ld", "st", "ldst"}
XMX_OPS = {"dpas", "dpasw"}
SYNC_OPS = {"sync", "nop"}
COND_OPS = {"cmp", "sel"}
MATH_OPS = {"mad", "madm", "mul", "macl", "mach", "add", "addc", "sub", "add3", "movi"}
SHIFT_OPS = {"shl", "shr", "asr", "rol", "ror", "bfe", "bfi"}
LOGIC_OPS = {"and", "or", "xor", "not", "pred"}


def classify_opcode(op: str) -> str:
    base = op.split(".")[0].lower()
    if base in MEM_OPS:
        return "mem"
    if base in XMX_OPS:
        return "xmx"
    if base in BRANCH_OPS:
        return "branch"
    if base in SYNC_OPS:
        return "sync_nop"
    if base in COND_OPS:
        return "cmp_sel"
    if base in MATH_OPS:
        return "math"
    if base in SHIFT_OPS:
        return "shift"
    if base in LOGIC_OPS:
        return "logic"
    if base == "mov":
        return "mov"
    return "other"


def parse_asm_file(path: Path) -> dict:
    fam = Counter()
    ops = Counter()
    total = 0
    try:
        text = path.read_text(errors="ignore")
    except OSError:
        return {"instr_count": 0, "families": {}, "top_opcodes": {}}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.endswith(":"):
            continue
        if "//" in s:
            s = s[:s.index("//")].strip()
        while s.startswith("("):
            depth = 0
            end = -1
            for i, ch in enumerate(s):
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        end = i
                        break
            if end < 0:
                break
            s = s[end + 1:].strip()
        if not s:
            continue
        tok = s.split()[0].split("{")[0].strip()
        if not re.match(r"^[A-Za-z]", tok):
            continue
        total += 1
        base = tok.split(".")[0]
        ops[base] += 1
        fam[classify_opcode(tok)] += 1
    return {
        "instr_count": total,
        "families": dict(fam),
        "top_opcodes": dict(ops.most_common(12)),
    }


def collect_isa_mix(bin_path: Path, dump_dir: Path, ocloc: str = "ocloc") -> tuple[dict[str, dict] | None, str | None]:
    err = run_disasm(bin_path, dump_dir, ocloc)
    if err:
        return None, err
    mix = {}
    for p in sorted(dump_dir.glob(".text.*.asm")):
        kname = p.name[len(".text."):-len(".asm")]
        mix[kname] = parse_asm_file(p)
    return mix, None


# ---------------------------------------------------------------------------
# Static source mining
# ---------------------------------------------------------------------------

def strip_comments(text: str) -> str:
    return STRIP_COMMENTS_RE.sub(lambda m: "\n" * m.group(0).count("\n"), text)


def match_pair(text: str, start: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = start
    while i < len(text):
        ch = text[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_source_kernels(kernels_dir: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    files = sorted(list(kernels_dir.glob("*.cl")) + list(kernels_dir.glob("*.h")))
    for path in files:
        raw = path.read_text(errors="ignore")
        clean = strip_comments(raw)
        for m in re.finditer(r"\b(?:__kernel|kernel)\b", clean):
            tail = clean[m.start():m.start() + 700]
            # Attributes may sit between `kernel` and `void`.
            m2 = re.search(r"\bvoid\s+([A-Za-z_]\w*)\s*\(", tail)
            if not m2:
                continue
            # Guard against a mention of `kernel` far before an unrelated void function.
            between = tail[:m2.start()]
            if "#" in between and "\n" in between:
                # Allow only attribute lines between keyword and void.
                for ln in between.splitlines():
                    s = ln.strip()
                    if not s or s.startswith("__attribute__") or s.startswith("(") or s.startswith(")"):
                        continue
                    if "void" not in s:
                        break
                else:
                    pass
            if "=" in between:
                continue
            name = m2.group(1)
            if name in out:
                continue
            sig_start = m.start() + m2.start()
            paren_open = clean.find("(", m.start() + m2.end() - 1)
            paren_close = match_pair(clean, paren_open, "(", ")")
            if paren_close < 0:
                continue
            brace = clean.find("{", paren_close)
            semi = clean.find(";", paren_close)
            if brace < 0 or (semi >= 0 and semi < brace):
                continue
            brace_end = match_pair(clean, brace, "{", "}")
            if brace_end < 0:
                continue
            body = clean[brace + 1:brace_end]
            prefix = clean[max(0, m.start() - 500):sig_start]
            out[name] = {
                "source_file": path.name,
                "source_line": clean[:m.start()].count("\n") + 1,
                "body": body,
                "prefix": prefix,
            }
    return out


LANE_EXPR_RE = re.compile(r"get_sub_group_local_id\s*\(")
DEFAULT_LANE_VARS = {"lane", "sg_lane", "sub_lane", "tlane", "lane_id", "subgroup_lane", "local_lane", "sub_lane_id"}
SIMPLE_IDENTS = {
    "int", "uint", "short", "ushort", "char", "uchar", "long", "ulong", "size_t",
    "const", "unsigned", "signed", "float", "half",
}
STORE_ONLY_RE = re.compile(r"^\s*[A-Za-z_][A-Za-z0-9_\.\->\[\]]*\s*\[[^\]]*\]\s*=\s*[^;]+;\s*$")
SIMPLE_CTRL_RE = re.compile(r"^\s*(?:break|continue|return)\s*;?\s*$")
ATOMIC_STORE_RE = re.compile(r"^\s*atomic_[a-z_]+\s*\([^;]*\)\s*;\s*$")
SIMPLE_EXPR_RE = re.compile(r"^[A-Za-z0-9_\s()+&|^~<>*\-/%.]+$")


def lane_derived_vars(body: str) -> set[str]:
    """Identifiers derived only from subgroup-local lane arithmetic.

    `lid = get_local_id(0)` is workgroup-divergent, not lane-divergent, so it
    is only treated as lane-derived when explicitly assigned from
    get_sub_group_local_id(). Propagation stops at memory loads (`arr[lane]`)
    and mixed expressions with non-lane identifiers.
    """
    v = set(DEFAULT_LANE_VARS)
    for _ in range(3):
        for m in re.finditer(r"\b([A-Za-z_]\w*)\s*=\s*([^;]+);", body):
            name, rhs = m.group(1), m.group(2).strip()
            if name in v:
                continue
            if "[" in rhs or "?" in rhs or ";" in rhs:
                continue
            if LANE_EXPR_RE.search(rhs):
                v.add(name)
                continue
            if not SIMPLE_EXPR_RE.match(rhs):
                continue
            idents = set(re.findall(r"\b[A-Za-z_]\w*\b", rhs))
            if idents and idents <= (v | SIMPLE_IDENTS | {"unsigned", "signed"}):
                # Reject pure constants/type casts that do not actually use a lane var.
                if LANE_EXPR_RE.search(rhs) or any(re.search(rf"\b{re.escape(x)}\b", rhs) for x in v):
                    v.add(name)
    return v


def find_if_statements(body: str):
    for m in re.finditer(r"\bif\s*\(", body):
        op = m.end() - 1
        cp = match_pair(body, op, "(", ")")
        if cp < 0:
            continue
        cond = body[op + 1:cp]
        j = cp + 1
        while j < len(body) and body[j] in " \t\r\n":
            j += 1
        if j < len(body) and body[j] == "{":
            ke = match_pair(body, j, "{", "}")
            stmt = body[j:ke + 1] if ke >= 0 else body[j:j + 200]
        else:
            semi = body.find(";", j)
            stmt = body[j:semi + 1] if semi >= 0 else body[j:j + 200]
        yield m.start(), cond.strip(), stmt


def is_store_only(stmt: str) -> bool:
    s = stmt.strip()
    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1].strip()
    else:
        inner = s
    if not inner:
        return True
    if re.search(r"\b(?:if|for|while|switch)\s*\(", inner):
        return False
    # split simple statements
    parts = [p.strip() for p in re.split(r";", inner) if p.strip()]
    if not parts:
        return True
    for p in parts:
        if SIMPLE_CTRL_RE.match(p + ";"):
            continue
        if ATOMIC_STORE_RE.match(p + ";"):
            continue
        if STORE_ONLY_RE.match(p + ";"):
            continue
        return False
    return True


def iter_loop_bodies(body: str):
    for m in re.finditer(r"\b(for|while)\s*\(", body):
        op = m.end() - 1
        cp = match_pair(body, op, "(", ")")
        if cp < 0:
            continue
        header = body[op + 1:cp]
        j = cp + 1
        while j < len(body) and body[j] in " \t\r\n":
            j += 1
        if j < len(body) and body[j] == "{":
            ke = match_pair(body, j, "{", "}")
            if ke < 0:
                continue
            loop_body = body[j + 1:ke]
            loop_end = ke + 1
        else:
            semi = body.find(";", j)
            loop_body = body[j:semi + 1] if semi >= 0 else body[j:]
            loop_end = semi + 1 if semi >= 0 else len(body)
        yield m.start(), loop_end, header.strip(), loop_body


K_IDENT_RE = re.compile(
    r"\b(?:k|K|kk|ki|k0|kb|kstep|k_idx|k_base|k_off|K_pad|K_in|kdim|k_len|k_iters|k_lane|"
    r"key_start|n_keys|k_cache|v_cache|kv_cache|kc|vc|kptr|vptr|kv_row|kv_off|kv_cap|"
    r"ring_cap|t_ld|t_l|kp|t0|n_tiles)\b"
)


def scan_int_div_mod(text: str) -> tuple[list[tuple[str, str]], int]:
    """Return (integer-looking div/mod snippets, total count).

    Comments/strings are assumed stripped. A `/` touching a float literal or
    float/half identifier in its immediate operand window is treated as FP
    division; `%` is always integer modulo in OpenCL C.
    """
    hits = []
    for m in re.finditer(r"[%/]", text):
        op = m.group(0)
        lo = max(0, m.start() - 28)
        hi = min(len(text), m.end() + 28)
        ctx = " ".join(text[lo:hi].split())
        if op == "/":
            window = text[max(0, m.start() - 24):min(len(text), m.end() + 24)]
            if re.search(r"\.\d|\d\.\d|\bf\b|\bfloat\b|\bhalf\b|/\*|\*/", window):
                continue
        hits.append((op, ctx))
    return hits, len(hits)


def analyze_static_kernel(info: dict) -> dict:
    body = info["body"]
    lane_vars = lane_derived_vars(body)
    lane_re = re.compile(r"\b(?:" + "|".join(re.escape(x) for x in sorted(lane_vars)) + r")\b|get_sub_group_local_id\s*\(")
    loop_ranges = list(iter_loop_bodies(body))
    lane_if_total = 0
    lane_if_compute = 0
    lane_if_in_loop = 0
    lane_if_samples = []
    for pos, cond, stmt in find_if_statements(body):
        if not lane_re.search(cond):
            continue
        lane_if_total += 1
        in_loop = any(ls < pos < le for ls, le, _, _ in loop_ranges)
        store_only = is_store_only(stmt)
        if not store_only:
            lane_if_compute += 1
            if in_loop:
                lane_if_in_loop += 1
            if len(lane_if_samples) < 4:
                line = body[:pos].count("\n") + 1
                snippet = f"if ({cond}) {stmt.strip()[:72]}"
                lane_if_samples.append({"line_in_body": line, "in_loop": in_loop, "snippet": snippet})
    lane_ternary = 0
    for m in re.finditer(r"\?[^:;]+:", body):
        window = body[max(0, m.start() - 80):m.start()]
        if lane_re.search(window):
            lane_ternary += 1
    loop_mod = 0
    loop_div = 0
    kloop_mod = 0
    kloop_div = 0
    div_mod_examples = []
    for pos, _loop_end, header, loop_body in loop_ranges:
        combined = header + " " + loop_body
        hits, _ = scan_int_div_mod(combined)
        if not hits:
            continue
        is_k = bool(K_IDENT_RE.search(combined))
        n_mod = sum(1 for op, _ in hits if op == "%")
        n_div = len(hits) - n_mod
        loop_mod += n_mod
        loop_div += n_div
        if is_k:
            kloop_mod += n_mod
            kloop_div += n_div
        if len(div_mod_examples) < 3:
            line = body[:pos].count("\n") + 1
            div_mod_examples.append({
                "line_in_body": line,
                "is_k_loop": is_k,
                "snippet": f"{header[:50]} -> {hits[0][1][:90]}",
            })
    barriers_src = len(re.findall(r"\bbarrier\s*\(|\bwork_group_barrier\s*\(", body))
    doubles_src = len(DOUBLE_RE.findall(body))
    return {
        "source_file": info["source_file"],
        "source_line": info["source_line"],
        "barriers_source": barriers_src,
        "lane_if_total": lane_if_total,
        "lane_if_compute": lane_if_compute,
        "lane_if_in_loop": lane_if_in_loop,
        "lane_ternary": lane_ternary,
        "lane_if_samples": lane_if_samples,
        "loop_mod_ops": loop_mod,
        "loop_div_ops": loop_div,
        "kloop_mod_ops": kloop_mod,
        "kloop_div_ops": kloop_div,
        "div_mod_examples": div_mod_examples,
        "double_tokens_in_body": doubles_src,
    }


def find_unguarded_cl_doubles(kernels_dir: Path) -> list[str]:
    hits: list[str] = []
    for path in sorted(kernels_dir.glob("*.cl")):
        cleaned = strip_comments(path.read_text(encoding="utf-8", errors="ignore"))
        stack: list[str] = []
        for lineno, line in enumerate(cleaned.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith(("#ifndef ", "#ifdef ", "#if ")):
                stack.append(stripped)
            elif stripped.startswith("#else"):
                if stack:
                    stack[-1] = "ELSE(" + stack[-1] + ")"
            elif stripped.startswith("#endif"):
                if stack:
                    stack.pop()
            if DOUBLE_RE.search(stripped):
                if not any(any(g in frame for g in FP64_GUARDS) for frame in stack):
                    hits.append(f"{path.name}:{lineno}: {stripped[:100]}")
    return hits


# ---------------------------------------------------------------------------
# Occupancy + scoring
# ---------------------------------------------------------------------------

def wg_size_of(rws) -> int | None:
    if not rws:
        return None
    return int(rws[0]) * int(rws[1]) * int(rws[2])


def compute_occupancy(meta: dict) -> dict:
    grf = meta["grf_count"]
    simd = meta["simd_size"] or 16
    wg_size = wg_size_of(meta.get("reqd_work_group_size"))
    threads_per_core = 64 if grf <= 128 else 32
    occ_fraction = threads_per_core / 64.0
    subgroups = math.ceil(wg_size / simd) if wg_size else None
    slots_b70 = None if subgroups is None else (32 * threads_per_core) // subgroups
    slots_b580 = None if subgroups is None else (20 * threads_per_core) // subgroups
    max_wg_ok = True
    if wg_size is not None:
        if grf > 128:
            max_wg_ok = wg_size <= 512
        else:
            max_wg_ok = wg_size <= 1024
    return {
        "threads_per_xe_core": threads_per_core,
        "occupancy_fraction_vs_128grf": occ_fraction,
        "subgroups_per_wg": subgroups,
        "wave_slots_b70": slots_b70,
        "wave_slots_b580": slots_b580,
        "max_wg_ok": max_wg_ok,
        "wg_size": wg_size,
        "wg_trap_0x78000013": bool(not max_wg_ok),
    }


DECODE_NAME_RE = re.compile(
    r"(?:_dec\b|_decode|decode_|_m1\b|_m8\b|_m16\b|gemv|lm_?head|gqa|attn|moe|router|sample|argmax|"
    r"topk|indexer|qsa_|gdn_|step|slot|verify|draft)",
    re.I,
)
PREFILL_NAME_RE = re.compile(r"(?:prefill|xmx|gemm|m32\b|m64\b|m128\b|tile|dpas_m|strip|rows128|wide)", re.I)


def classify_kind(kernel: str, stem: str) -> str:
    if "decode128" in stem or stem in {
        "qwen4_multislot", "xefitq_v4_decode", "qwen4_tree", "xefitq_v4_batch_xmx",
        "qwen4_qsa_crht2b", "dflash_xmx", "xedraft_v2_l2_head", "xefitq_v4_moe_decode128",
    }:
        base = "decode128"
    else:
        base = "aot256" if "256-GRF" in stem else "aot128"
    if PREFILL_NAME_RE.search(kernel) and not re.search(r"decode|_dec|gemv|lm_?head", kernel, re.I):
        return "prefill"
    if DECODE_NAME_RE.search(kernel):
        return "decode"
    return base


def score_record(rec: dict, meta: dict, static: dict | None) -> tuple[float, list[str]]:
    score = 0.0
    reasons: list[str] = []
    grf = meta["grf_count"]
    kind = rec["kind"]
    decodeish = kind in ("decode", "decode128") or "decode128" in rec["stem"]
    if grf > 128:
        if decodeish:
            score += 45
            reasons.append(f"256-GRF half-occupancy on decode kernel ({grf} regs -> 32 thr/Xe-core)")
        else:
            score += 8
            reasons.append(f"256-GRF half threads/Xe-core ({grf} regs)")
    if rec["occupancy"]["wg_trap_0x78000013"]:
        score += 120
        reasons.append(f"LOAD TRAP: 256-GRF WG={rec['occupancy']['wg_size']} > 512 (0x78000013)")
    bc = meta.get("barrier_count") or 0
    if bc:
        score += min(bc, 4) * (6 if decodeish else 3)
        reasons.append(f"{bc} barrier(s)")
    slm = meta.get("slm_size") or 0
    if slm:
        score += min(8.0, slm / 2048.0)
        reasons.append(f"SLM={slm} B")
    if meta.get("spill_size"):
        score += 80
        reasons.append(f"spill={meta['spill_size']} B")
    if static:
        lc = static["lane_if_compute"]
        lt = static["lane_if_total"]
        li = static.get("lane_if_in_loop", 0)
        if lc:
            # Lane-divergent compute inside an inner loop is the expensive case;
            # reduction epilogue gates (`if (lane == 0) store`) are cheap.
            score += min(li, 12) * 14.0 + min(max(0, lc - li), 12) * 2.0
            reasons.append(f"{lc} lane-divergent compute if(s) ({li} in loop) / {lt} lane if(s)")
        elif lt:
            score += min(lt, 8) * 0.5
        if static["kloop_mod_ops"]:
            score += static["kloop_mod_ops"] * 22.0
            reasons.append(f"{static['kloop_mod_ops']} int mod in K loop(s)")
        if static["kloop_div_ops"]:
            score += static["kloop_div_ops"] * 14.0
            reasons.append(f"{static['kloop_div_ops']} int div in K loop(s)")
        if static["loop_mod_ops"] > static["kloop_mod_ops"]:
            score += (static["loop_mod_ops"] - static["kloop_mod_ops"]) * 5.0
        if static["loop_div_ops"] > static["kloop_div_ops"]:
            score += (static["loop_div_ops"] - static["kloop_div_ops"]) * 3.0
        if static["double_tokens_in_body"]:
            score += 60
            reasons.append("double token in kernel body")
    isa = rec.get("isa") or {}
    instr = isa.get("instr_count") or 0
    if instr:
        score += min(18.0, math.log2(instr + 1) * 2.0)
        fam = isa.get("families") or {}
        br = fam.get("branch", 0)
        if instr > 0 and br / instr > 0.03:
            score += min(10.0, (br / instr) * 120.0)
            reasons.append(f"branch-dense ISA ({br}/{instr})")
    if decodeish:
        score *= 1.25
    return round(score, 2), reasons


# ---------------------------------------------------------------------------
# Main aggregation
# ---------------------------------------------------------------------------

def fmt_wg(rws) -> str:
    if not rws:
        return "-"
    return f"{rws[0]}x{rws[1]}x{rws[2]}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=str(ROOT_DEFAULT))
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--ocloc", default="ocloc")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--no-disasm", action="store_true")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", default="")
    ap.add_argument("--baseline-json", default="", help="Optional prior JSON for per-kernel before/after deltas")
    args = ap.parse_args()

    root = Path(args.repo_root).resolve()
    build_dir = Path(args.build_dir).resolve()
    targets = load_targets(root)
    static_kernels = extract_source_kernels(root / "kernels")
    static_cache: dict[str, dict] = {}
    for kname, info in static_kernels.items():
        static_cache[kname] = analyze_static_kernel(info)

    unguarded_doubles = find_unguarded_cl_doubles(root / "kernels")
    double_files = sorted({h.split(":", 1)[0] for h in unguarded_doubles})

    devs = ["bmg_g21", "bmg_g31"]
    jobs = []
    for t in targets:
        for dev in devs:
            bin_path = build_dir / f"{t['stem']}_{dev}.bin"
            jobs.append((t, dev, bin_path))

    records: list[dict] = []
    missing: list[dict] = []
    module_summary: list[dict] = []
    disasm_errors: list[dict] = []

    def process(job):
        t, dev, bin_path = job
        if not bin_path.is_file():
            return ("missing", t, dev, None)
        payload = bin_path.read_bytes()
        ze = parse_ze_info(payload)
        text_sizes = elf_kernel_sections(payload)
        isa_mix = None
        dis_err = None
        if not args.no_disasm:
            dump_dir = build_dir / "disasm" / f"{t['stem']}_{dev}"
            isa_mix, dis_err = collect_isa_mix(bin_path, dump_dir, args.ocloc)
        return ("ok", t, dev, {
            "ze": ze,
            "text_sizes": text_sizes,
            "isa": isa_mix,
            "disasm_error": dis_err,
            "bin_size": len(payload),
        })

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        results = list(ex.map(process, jobs))

    module_map: dict[str, dict] = {}
    for status, t, dev, data in results:
        if status == "missing":
            missing.append({"stem": t["stem"], "target": dev})
            continue
        stem = t["stem"]
        ze = data["ze"]
        isa_mix = data["isa"]
        if data["disasm_error"]:
            disasm_errors.append({"stem": stem, "target": dev, "error": data["disasm_error"]})
        mod = module_map.setdefault(stem, {
            "stem": stem,
            "cl_file": t["cl_file"],
            "options": t["options"],
            "kernel_count": t["kernel_count"],
            "check_all": t["check_all"],
            "is_decode128_build": "decode128" in stem,
            "targets": {},
            "kernels": {},
        })
        tgt = {
            "bin_size": data["bin_size"],
            "kernel_count": len(ze),
            "text_total_bytes": sum(data["text_sizes"].values()),
            "max_grf": max((m["grf_count"] for m in ze.values()), default=0),
            "min_grf": min((m["grf_count"] for m in ze.values()), default=0),
            "grf256_kernels": sum(1 for m in ze.values() if m["grf_count"] > 128),
            "grf128_kernels": sum(1 for m in ze.values() if m["grf_count"] <= 128),
            "spill_kernels": sum(1 for m in ze.values() if m.get("spill_size")),
            "barrier_kernels": sum(1 for m in ze.values() if m.get("barrier_count")),
            "slm_kernels": sum(1 for m in ze.values() if m.get("slm_size")),
            "slm_total_bytes": sum(m.get("slm_size") or 0 for m in ze.values()),
            "trapped_wg_kernels": [],
        }
        mod["targets"][dev] = tgt
        for kname, meta in ze.items():
            static = static_cache.get(kname)
            text_bytes = data["text_sizes"].get(kname)
            isa = isa_mix.get(kname) if isa_mix else None
            occ = compute_occupancy(meta)
            kind = classify_kind(kname, stem)
            rec = {
                "kernel": kname,
                "stem": stem,
                "target": dev,
                "cl_file": t["cl_file"],
                "kind": kind,
                "meta": meta,
                "occupancy": occ,
                "text_bytes": text_bytes,
                "isa": isa,
                "static": static,
            }
            score, reasons = score_record(rec, meta, static)
            rec["score"] = score
            rec["flags"] = reasons
            if occ["wg_trap_0x78000013"]:
                tgt["trapped_wg_kernels"].append(kname)
            records.append(rec)
            mk = mod["kernels"].setdefault(kname, {})
            mk[dev] = {
                "grf_count": meta["grf_count"],
                "simd_size": meta["simd_size"],
                "slm_size": meta["slm_size"],
                "barrier_count": meta["barrier_count"],
                "reqd_work_group_size": meta["reqd_work_group_size"],
                "threads_per_xe_core": occ["threads_per_xe_core"],
                "wave_slots_b70": occ["wave_slots_b70"],
                "wave_slots_b580": occ["wave_slots_b580"],
                "text_bytes": text_bytes,
                "instr_count": (isa or {}).get("instr_count"),
                "score": score,
                "flags": reasons,
            }

    # Aggregate per kernel name across builds/targets for the leaderboard.
    by_kernel: dict[str, list[dict]] = {}
    for r in records:
        by_kernel.setdefault(r["kernel"], []).append(r)

    representative: dict[str, dict] = {}
    for kname, recs in by_kernel.items():
        # Prefer decode128 build (actual decode dispatch), then bmg_g31, then highest score.
        def key(r):
            return (
                0 if "decode128" in r["stem"] else 1,
                0 if r["target"] == "bmg_g31" else 1,
                -r["score"],
            )
        recs_sorted = sorted(recs, key=key)
        rep = dict(recs_sorted[0])
        # Surface issues from any sibling build (e.g. a 256-GRF twin with WG > 512).
        all_flags = list(rep["flags"])
        for r in recs_sorted[1:]:
            for fl in r["flags"]:
                if fl not in all_flags:
                    all_flags.append(fl)
        rep["flags"] = all_flags
        rep["max_score"] = max(r["score"] for r in recs)
        rep["builds"] = [
            {
                "stem": r["stem"],
                "target": r["target"],
                "grf_count": r["meta"]["grf_count"],
                "simd_size": r["meta"]["simd_size"],
                "slm_size": r["meta"]["slm_size"],
                "barrier_count": r["meta"]["barrier_count"],
                "reqd_work_group_size": r["meta"]["reqd_work_group_size"],
                "threads_per_xe_core": r["occupancy"]["threads_per_xe_core"],
                "wave_slots_b70": r["occupancy"]["wave_slots_b70"],
                "wave_slots_b580": r["occupancy"]["wave_slots_b580"],
                "text_bytes": r["text_bytes"],
                "instr_count": (r["isa"] or {}).get("instr_count"),
                "score": r["score"],
                "flags": r["flags"],
            }
            for r in recs_sorted
        ]
        rep["max_score"] = max(r["score"] for r in recs)
        representative[kname] = rep

    leaderboard = sorted(
        representative.values(),
        key=lambda r: (-r["max_score"], -r["score"], r["kernel"]),
    )[:25]

    # Fleet summary.
    total_unique_kernels = len(representative)
    total_records = len(records)
    total_instr = sum((r["isa"] or {}).get("instr_count") or 0 for r in records)
    total_text_bytes = sum(r["text_bytes"] or 0 for r in records)
    decode128_256 = sorted({
        (r["kernel"], r["stem"])
        for r in records
        if "decode128" in r["stem"] and r["meta"]["grf_count"] > 128
    })
    has_decode128_twin = {r["kernel"] for r in records if "decode128" in r["stem"]}
    decode_kernels_256 = sorted({
        (r["kernel"], r["stem"], r["target"])
        for r in records
        if r["kind"] == "decode" and r["meta"]["grf_count"] > 128
        and ("decode128" in r["stem"] or r["kernel"] not in has_decode128_twin)
    })
    nonzero_barrier = sorted({r["kernel"] for r in records if r["meta"]["barrier_count"]})
    trapped = sorted({r["kernel"] for r in records if r["occupancy"]["wg_trap_0x78000013"]})
    lane_compute = sorted(
        (r["kernel"], r["static"]["lane_if_compute"], r["static"]["lane_if_total"])
        for r in representative.values()
        if r["static"] and r["static"]["lane_if_compute"] > 0
    )
    kloop_divmod = sorted(
        (r["kernel"], r["static"]["kloop_mod_ops"], r["static"]["kloop_div_ops"])
        for r in representative.values()
        if r["static"] and (r["static"]["kloop_mod_ops"] or r["static"]["kloop_div_ops"])
    )

    def public_record(r: dict) -> dict:
        return {
            "kernel": r["kernel"],
            "stem": r["stem"],
            "target": r["target"],
            "cl_file": r["cl_file"],
            "kind": r["kind"],
            "meta": r["meta"],
            "occupancy": r["occupancy"],
            "text_bytes": r["text_bytes"],
            "isa": r["isa"],
            "static": r["static"],
            "score": r["score"],
            "max_score": r.get("max_score", r["score"]),
            "flags": r["flags"],
            "builds": r.get("builds"),
        }

    module_summary = sorted(
        [{
            "stem": m["stem"],
            "cl_file": m["cl_file"],
            "options": m["options"],
            "is_decode128_build": m["is_decode128_build"],
            "kernel_count": m["kernel_count"],
            "targets": m["targets"],
        } for m in module_map.values()],
        key=lambda x: x["stem"],
    )

    out = {
        "schema": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "host": "CPU-only ocloc/.ze_info/ISA miner (no GPU touched)",
        "build_dir": str(build_dir),
        "totals": {
            "modules": len(module_summary),
            "built_target_pairs": sum(len(m["targets"]) for m in module_summary),
            "records": total_records,
            "unique_kernels": total_unique_kernels,
            "total_isa_instructions": total_instr,
            "total_text_bytes": total_text_bytes,
            "decode128_builds": sum(1 for m in module_summary if m["is_decode128_build"]),
            "decode128_256grf_kernels": len(decode128_256),
            "decode_kernels_256grf_only": len({k for k, _, _ in decode_kernels_256}),
            "kernels_with_barriers": len(nonzero_barrier),
            "wg_trap_kernels": len(trapped),
            "lane_divergent_compute_kernels": len(lane_compute),
            "kloop_divmod_kernels": len(kloop_divmod),
            "unguarded_double_files": len(double_files),
        },
        "ocloc": {
            key: _ocloc_query(args.ocloc, key) for key in ("IGC_REVISION", "NEO_REVISION", "OCL_DRIVER_VERSION")
        },
        "modules": module_summary,
        "flags": {
            "decode128_builds_at_256grf": [
                {"kernel": k, "stem": s} for k, s in decode128_256
            ],
            "decode_kernels_at_256grf": [
                {"kernel": k, "stem": s, "target": d, "has_decode128_twin": k in has_decode128_twin}
                for k, s, d in decode_kernels_256
            ],
            "wg_trap_kernels": trapped,
            "lane_divergent_compute_ifs": [
                {"kernel": k, "compute_ifs": c, "total_lane_ifs": t,
                 "stem": representative.get(k, {}).get("stem", "")}
                for k, c, t in sorted(lane_compute, key=lambda x: (-x[1], x[0]))
            ],
            "kloop_divmod": [
                {"kernel": k, "kloop_mod": mo, "kloop_div": di,
                 "stem": representative.get(k, {}).get("stem", "")}
                for k, mo, di in sorted(kloop_divmod, key=lambda x: (-(x[1] * 2 + x[2]), x[0]))
            ],
            "unguarded_doubles": unguarded_doubles,
            "missing_bins": missing,
            "disasm_errors": disasm_errors,
        },
        "leaderboard_top25": [public_record(r) for r in leaderboard],
        "kernels": {k: public_record(v) for k, v in sorted(representative.items())},
    }

    deltas = []
    if args.baseline_json:
        base = json.loads(Path(args.baseline_json).read_text())
        base_kernels = base.get("kernels", {})
        for kname, cur in sorted(representative.items()):
            prev = base_kernels.get(kname)
            if not prev:
                continue
            prev_builds = {(b["stem"], b["target"]): b for b in prev.get("builds", [])}
            for b in cur.get("builds", []):
                pb = prev_builds.get((b["stem"], b["target"]))
                if not pb:
                    continue
                if pb.get("text_bytes") == b.get("text_bytes") and pb.get("instr_count") == b.get("instr_count"):
                    continue
                deltas.append({
                    "kernel": kname,
                    "stem": b["stem"],
                    "target": b["target"],
                    "text_bytes_before": pb.get("text_bytes"),
                    "text_bytes_after": b.get("text_bytes"),
                    "instr_before": pb.get("instr_count"),
                    "instr_after": b.get("instr_count"),
                    "grf_before": pb.get("grf_count"),
                    "grf_after": b.get("grf_count"),
                    "spill_before": prev.get("meta", {}).get("spill_size", 0),
                    "spill_after": cur.get("meta", {}).get("spill_size", 0),
                })
        out["deltas_vs_baseline"] = deltas

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2, sort_keys=False) + "\n")

    md = render_markdown(out, leaderboard, decode128_256, trapped, lane_compute, kloop_divmod)
    if deltas:
        md += "\n## Before / After ISA Delta (modified kernels)\n\n"
        md += "| Kernel | Build | Target | Instr before | Instr after | Delta | .text B before | .text B after | GRF |\n|---|---|---|---:|---:|---:|---:|---:|---|\n"
        for d in deltas:
            di = (d["instr_after"] or 0) - (d["instr_before"] or 0)
            md += (
                f"| `{d['kernel']}` | `{d['stem']}` | {d['target']} | {d['instr_before']} | {d['instr_after']} | "
                f"{di:+d} | {d['text_bytes_before']} | {d['text_bytes_after']} | {d['grf_before']}->{d['grf_after']} |\n"
            )
    if args.out_md:
        out_md = Path(args.out_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md)

    print(
        f"[ze-info miner] {len(module_summary)} modules, {total_records} target-kernel records, "
        f"{total_unique_kernels} unique kernels, {out_json}",
        file=sys.stderr,
    )
    return 0


def _ocloc_query(ocloc: str, query: str) -> str:
    import tempfile
    try:
        with tempfile.TemporaryDirectory(prefix="ocloc-q-") as td:
            r = subprocess.run([ocloc, "query", query], capture_output=True, text=True, timeout=15, cwd=td)
            parts = [x.strip() for x in (r.stdout, r.stderr) if x and x.strip()]
            f = Path(td) / query
            if f.is_file():
                t = f.read_bytes().replace(b"\0", b"").decode(errors="ignore").strip()
                if t:
                    parts.append(t)
            return parts[0] if r.returncode == 0 and parts else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def render_markdown(out, leaderboard, decode128_256, trapped, lane_compute, kloop_divmod) -> str:
    lines: list[str] = []
    lines.append("## Fleet Summary\n")
    t = out["totals"]
    lines.append(
        f"- Modules: **{t['modules']}** ({t['decode128_builds']} `*_decode128` twins), "
        f"target pairs built: **{t['built_target_pairs']}** (bmg_g21 + bmg_g31)\n"
        f"- Unique kernels: **{t['unique_kernels']}** ({t['records']} target-kernel records), "
        f"ISA instructions: **{t['total_isa_instructions']}**, `.text` bytes: **{t['total_text_bytes']}**\n"
        f"- Decode128-build kernels accidentally at 256-GRF: **{t['decode128_256grf_kernels']}**\n"
        f"- Decode-classified kernels in 256-GRF-only builds (no decode128 twin): **{t.get('decode_kernels_256grf_only', 0)}**\n"
        f"- 256-GRF `reqd_work_group_size > 512` load traps: **{t['wg_trap_kernels']}**\n"
        f"- Kernels with lane-divergent compute `if`: **{t['lane_divergent_compute_kernels']}**\n"
        f"- Kernels with integer div/mod in loops: **{t['kloop_divmod_kernels']}**\n"
        f"- Unguarded `double` files: **{t['unguarded_double_files']}**\n"
    )
    lines.append("\n## Top-25 Occupancy & ALU Bottleneck Leaderboard\n")
    lines.append(
        "| # | Kernel | Build | GRF g31/g21 | SIMD | WG | SLM B | Barr | Lane if (comp/tot) | K-loop mod/div | Instr g31 | .text KiB | Occ B70 (thr/core, slots/wave) | Occ B580 | Score | Flags |\n"
        "|---:|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|---:|---|\n"
    )
    for i, r in enumerate(leaderboard, 1):
        builds = r.get("builds") or []
        g31 = next((b for b in builds if b["target"] == "bmg_g31"), None)
        g21 = next((b for b in builds if b["target"] == "bmg_g21"), None)
        grf_txt = f"{g31['grf_count'] if g31 else '-'}/{g21['grf_count'] if g21 else '-'}"
        meta = r["meta"]
        occ = r["occupancy"]
        st = r["static"] or {}
        isa = r["isa"] or {}
        instr = isa.get("instr_count")
        kb = (r["text_bytes"] or 0) / 1024.0
        b70 = f"{occ['threads_per_xe_core']}, {occ['wave_slots_b70'] if occ['wave_slots_b70'] is not None else '?'}"
        b580 = f"{occ['threads_per_xe_core']}, {occ['wave_slots_b580'] if occ['wave_slots_b580'] is not None else '?'}"
        lane_txt = f"{st.get('lane_if_compute', 0)}/{st.get('lane_if_total', 0)}"
        km_txt = f"{st.get('kloop_mod_ops', 0)}/{st.get('kloop_div_ops', 0)}"
        flags = "; ".join(r.get("flags", [])[:3])
        lines.append(
            f"| {i} | `{r['kernel']}` | `{r['stem']}` | {grf_txt} | {meta['simd_size']} | "
            f"{fmt_wg(meta['reqd_work_group_size'])} | {meta['slm_size']} | {meta['barrier_count']} | "
            f"{lane_txt} | {km_txt} | {instr if instr is not None else '-'} | {kb:.1f} | {b70} | {b580} | "
            f"{r['max_score']:.1f} | {flags} |\n"
        )
    lines.append("\n## Decode128 builds at 256-GRF (accidental half occupancy)\n")
    if decode128_256:
        for k, s in decode128_256:
            lines.append(f"- `{k}` in `{s}`\n")
    else:
        lines.append("None.\n")
    lines.append("\n## 256-GRF work-group load traps (`zeKernelCreate 0x78000013`)\n")
    lines.append((", ".join(f"`{k}`" for k in trapped) if trapped else "None.") + "\n")
    lines.append("\n\n## Lane-divergent compute `if` kernels (top 30)\n")
    lines.append("| Kernel | Compute if | Total lane if | Build |\n|---|---:|---:|---|\n")
    for k, c, tot in sorted(lane_compute, key=lambda x: (-x[1], x[0]))[:30]:
        r = out["kernels"].get(k, {})
        lines.append(f"| `{k}` | {c} | {tot} | `{r.get('stem', '')}` |\n")
    lines.append("\n## Integer div/mod in loops (top 30)\n")
    lines.append("| Kernel | K-loop mod | K-loop div | Build |\n|---|---:|---:|---|\n")
    for k, mo, di in sorted(kloop_divmod, key=lambda x: (-(x[1] * 2 + x[2]), x[0]))[:30]:
        r = out["kernels"].get(k, {})
        lines.append(f"| `{k}` | {mo} | {di} | `{r.get('stem', '')}` |\n")
    return "".join(lines)


if __name__ == "__main__":
    sys.exit(main())
