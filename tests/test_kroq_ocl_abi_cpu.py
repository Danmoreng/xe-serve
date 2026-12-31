#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Host/Device KroQ ABI cross-checker: OpenCL C kernels vs C++20 headers.

Prevents silent constant, bitmask, struct-layout, flag-position, masking, and
FP16-overflow-guard drift between src/xefitq_v4*.hpp and kernels/xefitq_v4_*.cl.
Includes built-in negative mutation self-tests. Stdlib only, 100% CPU-only.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def bresenham_extra(p: int, j: int) -> int:
    return (((j + 1) * p) >> 4) - ((j * p) >> 4)


def bresenham_mask16(p: int) -> int:
    q = p & 15
    m = 0
    for j in range(16):
        if bresenham_extra(q, j):
            m |= 1 << j
    return m


def end_bit_at_n16(n16: int, t: int) -> int:
    ka = n16 >> 4
    p = n16 & 15
    return (t + 1) * ka + (t >> 4) * p + (((t & 15) + 1) * p >> 4)


def parse_cpp_consts(fmt_src: str) -> dict[str, int | float]:
    out: dict[str, int | float] = {}
    for m in re.finditer(
        r"inline\s+constexpr\s+(?:uint32_t|uint16_t|float)\s+(kXeFitqV4\w+)\s*=\s*([^;]+);",
        fmt_src,
    ):
        name, val = m.group(1), m.group(2).strip()
        if val.startswith("0x"):
            out[name] = int(val.rstrip("uU"), 16)
        elif val.endswith("f"):
            out[name] = float(val[:-1])
        elif val.endswith("u") or val.endswith("U"):
            out[name] = int(val[:-1])
    return out


def parse_cpp_bit_flags(src: str, prefix: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for m in re.finditer(
        rf"inline\s+constexpr\s+uint32_t\s+({prefix}\w+)\s*=\s*\(1u\s*<<\s*(\d+)\)\s*[,;]",
        src,
    ):
        out[m.group(1)] = int(m.group(2))
    # Also parse comma-separated definitions like kXeFitqMoeFlagIsB18 = (1u << 0), kXeFitqMoeFlagShareGuSuh = (1u << 7);
    for m in re.finditer(rf"({prefix}\w+)\s*=\s*\(1u\s*<<\s*(\d+)\)", src):
        out[m.group(1)] = int(m.group(2))
    for m in re.finditer(rf"({prefix}\w+Shift)\s*=\s*(\d+)u", src):
        out[m.group(1)] = int(m.group(2))
    return out


def parse_ocl_macros(src: str) -> dict[str, int | float]:
    out: dict[str, int | float] = {}
    for m in re.finditer(
        r"^#define\s+(\w+)\s+(\(?-?(?:0x[0-9A-Fa-f]+[uU]?|\d+\.\d+(?:e[+-]?\d+)?[fF]?)\)?)",
        src,
        re.M,
    ):
        name, val = m.group(1), m.group(2).strip("()")
        if val.lower().startswith("0x"):
            out[name] = int(val.rstrip("uU"), 16)
        elif val.lower().endswith("f"):
            out[name] = float(val[:-1])
    for m in re.finditer(r"^#define\s+(\w+)\s+\(1u\s*<<\s*(\d+)\)", src, re.M):
        out[m.group(1)] = int(m.group(2))
    for m in re.finditer(r"^#define\s+(\w+_SHIFT)\s+(\d+)u", src, re.M):
        out[m.group(1)] = int(m.group(2))
    return out


def parse_cpp_struct_fields(src: str, struct_name: str) -> list[tuple[str, str]]:
    m = re.search(rf"struct\s+{struct_name}\s*\{{([^}}]+)\}};", src, re.S)
    if not m:
        raise AssertionError(f"C++ struct {struct_name} not found")
    fields: list[tuple[str, str]] = []
    type_map = {"uint32_t": "uint", "float": "float"}
    for line in m.group(1).splitlines():
        line = re.sub(r"//.*", "", line).strip().rstrip(";")
        if not line:
            continue
        toks = line.split("=", 1)
        lhs = toks[0].strip()
        if "," in line:
            # Handle multi-declarator lines: uint32_t a = 0, b = 0;
            first_type = lhs.split()[0]
            cty = type_map[first_type]
            rest = line[len(first_type):]
            for part in rest.split(","):
                fname = part.split("=")[0].strip()
                fields.append((cty, fname))
        else:
            ty, fname = lhs.split()
            fields.append((type_map[ty], fname))
    return fields


def parse_ocl_struct_fields(src: str, struct_name: str) -> list[tuple[str, str]]:
    m = re.search(rf"typedef\s+struct\s+{struct_name}\s*\{{([^}}]+)\}}\s*{struct_name};", src, re.S)
    if not m:
        raise AssertionError(f"OpenCL struct {struct_name} not found")
    fields: list[tuple[str, str]] = []
    for line in m.group(1).splitlines():
        line = re.sub(r"//.*", "", line).strip().rstrip(";")
        if not line:
            continue
        ty, fname = line.split()
        fields.append((ty, fname))
    return fields


def verify_all(
    fmt_src: str,
    zipf_src: str,
    moe_disp_src: str,
    prefill_disp_src: str,
    dec_src: str,
    prefill_src: str,
    batch_src: str,
    moe_src: str,
) -> int:
    checks = 0

    def require(cond: bool, msg: str) -> None:
        nonlocal checks
        checks += 1
        if not cond:
            raise AssertionError(msg)

    # 1. Codebook & transcoding constants across all 4 OpenCL files vs xefitq_v4_format.hpp
    cpp_c = parse_cpp_consts(fmt_src)
    dec_m = parse_ocl_macros(dec_src)
    pre_m = parse_ocl_macros(prefill_src)
    bat_m = parse_ocl_macros(batch_src)
    moe_m = parse_ocl_macros(moe_src)

    const_pairs = [
        # (cpp_key, ocl_dict, ocl_name, file_label)
        ("kXeFitqV4Mul1Mult", dec_m, "EXL3_MUL1_MULT", "decode.cl"),
        ("kXeFitqV4CHBits", dec_m, "EXL3_C_H_BITS", "decode.cl"),
        ("kXeFitqV4DHBits", dec_m, "EXL3_D_H_BITS", "decode.cl"),
        ("kXeFitqV4CubicC0Bits", dec_m, "V4_CUBIC_C0_BITS", "decode.cl"),
        ("kXeFitqV4CubicC1Bits", dec_m, "V4_CUBIC_C1_BITS", "decode.cl"),
        ("kXeFitqV4C0_3600Bits", dec_m, "V4_C0_3600_BITS", "decode.cl"),
        ("kXeFitqV4C1_3600Bits", dec_m, "V4_C1_3600_BITS", "decode.cl"),
        ("kXeFitqV4Bias3600Bits", dec_m, "V4_BIAS_3600_BITS", "decode.cl"),
        ("kXeFitqV4Scale3600", dec_m, "V4_SCALE_3600_F32", "decode.cl"),
        ("kXeFitqV4Fp32MagicBias", dec_m, "V4_FP32_MAGIC_BIAS", "decode.cl"),
        ("kXeFitqV4InvSqrt16", dec_m, "V4_INV_SQRT16", "decode.cl"),
        ("kXeFitqV4InvSqrt128", dec_m, "V4_INV_SQRT128", "decode.cl"),
        ("kXeFitqV4Mul1Mult", pre_m, "EXL3_MUL1_MULT", "prefill.cl"),
        ("kXeFitqV4CHBits", pre_m, "EXL3_C_H_BITS", "prefill.cl"),
        ("kXeFitqV4DHBits", pre_m, "EXL3_D_H_BITS", "prefill.cl"),
        ("kXeFitqV4CubicC0Bits", pre_m, "V4_CUBIC_C0_BITS", "prefill.cl"),
        ("kXeFitqV4CubicC1Bits", pre_m, "V4_CUBIC_C1_BITS", "prefill.cl"),
        ("kXeFitqV4C0_3600Bits", pre_m, "V4_C0_3600_BITS", "prefill.cl"),
        ("kXeFitqV4C1_3600Bits", pre_m, "V4_C1_3600_BITS", "prefill.cl"),
        ("kXeFitqV4Bias3600Bits", pre_m, "V4_BIAS_3600", "prefill.cl"),
        ("kXeFitqV4Scale3600", pre_m, "V4_SW_3600_F32", "prefill.cl"),
        ("kXeFitqV4Fp32MagicBias", pre_m, "FP32_MAGIC_BIAS", "prefill.cl"),
        ("kXeFitqV4InvSqrt16", pre_m, "INV_SQRT16_F32", "prefill.cl"),
        ("kXeFitqV4InvSqrt128", pre_m, "INV_SQRT128_F32", "prefill.cl"),
        ("kXeFitqV4Mul1Mult", bat_m, "XB_EXL3_MUL1_MULT", "batch_xmx.cl"),
        ("kXeFitqV4CHBits", bat_m, "XB_EXL3_C_H_BITS", "batch_xmx.cl"),
        ("kXeFitqV4DHBits", bat_m, "XB_EXL3_D_H_BITS", "batch_xmx.cl"),
        ("kXeFitqV4C0_3600Bits", bat_m, "XB_C0_3600_BITS", "batch_xmx.cl"),
        ("kXeFitqV4C1_3600Bits", bat_m, "XB_C1_3600_BITS", "batch_xmx.cl"),
        ("kXeFitqV4Bias3600Bits", bat_m, "XB_BIAS_3600", "batch_xmx.cl"),
        ("kXeFitqV4InvSqrt128", bat_m, "XB_INV_SQRT128_F32", "batch_xmx.cl"),
        ("kXeFitqV4Mul1Mult", moe_m, "XM_MUL1_MULT", "moe.cl"),
        ("kXeFitqV4CHBits", moe_m, "XM_C_H_BITS", "moe.cl"),
        ("kXeFitqV4DHBits", moe_m, "XM_D_H_BITS", "moe.cl"),
        ("kXeFitqV4CubicC0Bits", moe_m, "XM_CUBIC_C0_H_BITS", "moe.cl"),
        ("kXeFitqV4CubicC1Bits", moe_m, "XM_CUBIC_C1_H_BITS", "moe.cl"),
        ("kXeFitqV4C0_3600Bits", moe_m, "XM_C0_3600_BITS", "moe.cl"),
        ("kXeFitqV4C1_3600Bits", moe_m, "XM_C1_3600_BITS", "moe.cl"),
        ("kXeFitqV4Bias3600Bits", moe_m, "XM_BIAS_3600", "moe.cl"),
        ("kXeFitqV4Scale3600", moe_m, "XM_SW_3600_F32", "moe.cl"),
        ("kXeFitqV4Fp32MagicBias", moe_m, "XM_FP32_MAGIC_BIAS", "moe.cl"),
        ("kXeFitqV4InvSqrt16", moe_m, "XM_INV_SQRT16", "moe.cl"),
        ("kXeFitqV4InvSqrt128", moe_m, "XM_INV_SQRT128", "moe.cl"),
    ]
    for cpp_k, md, ocl_k, fname in const_pairs:
        require(cpp_k in cpp_c, f"missing C++ constant {cpp_k}")
        require(ocl_k in md, f"missing OpenCL macro {ocl_k} in {fname}")
        require(
            md[ocl_k] == cpp_c[cpp_k],
            f"constant drift: {fname}:{ocl_k}={md[ocl_k]!r} != {cpp_k}={cpp_c[cpp_k]!r}",
        )

    # 2. V4_ZIPF_FLAG_* vs xefitq_v4_zipf_lmhead.hpp build_xefitq_zipf_kernel_flags
    cpp_zflags = parse_cpp_bit_flags(zipf_src, "kKrz1V41Flag")
    zipf_pairs = [
        ("V4_ZIPF_FLAG_ROW_TIER_NIBBLE4", "kKrz1V41FlagNibbleRowTier"),
        ("V4_ZIPF_FLAG_HAS_ROW_OFFSET", "kKrz1V41FlagHasRowOffset"),
        ("V4_ZIPF_FLAG_BIT1_SUH", "kKrz1V41FlagBit1Suh"),
        ("V4_ZIPF_FLAG_REAL_TRELLIS", "kKrz1V41FlagRealTrellis"),
    ]
    for ocl_k, cpp_k in zipf_pairs:
        require(ocl_k in dec_m, f"missing {ocl_k} in decode.cl")
        require(cpp_k in cpp_zflags, f"missing {cpp_k} in zipf header")
        require(dec_m[ocl_k] == cpp_zflags[cpp_k], f"Zipf flag drift: {ocl_k}={dec_m[ocl_k]} != {cpp_k}={cpp_zflags[cpp_k]}")
    require(dec_m.get("V4_ZIPF_FLAG_USE_H16") == 6, "V4_ZIPF_FLAG_USE_H16 must be bit 6")

    # 3. XF_MOE_FLAG_* vs xefitq_v4_moe_dispatch.hpp
    cpp_mflags = parse_cpp_bit_flags(moe_disp_src, "kXeFitqMoeFlag")
    moe_flag_pairs = [
        ("XF_MOE_FLAG_IS_B18", "kXeFitqMoeFlagIsB18"),
        ("XF_MOE_FLAG_H_IN_SHIFT", "kXeFitqMoeFlagHInShift"),
        ("XF_MOE_FLAG_H_OUT_SHIFT", "kXeFitqMoeFlagHOutShift"),
        ("XF_MOE_FLAG_USE_SUH_SHIFT", "kXeFitqMoeFlagUseSuhShift"),
        ("XF_MOE_FLAG_SHARE_GU_SUH", "kXeFitqMoeFlagShareGuSuh"),
        ("XF_MOE_FLAG_W_2D_LAYOUT", "kXeFitqMoeFlagW2dLayout"),
    ]
    for ocl_k, cpp_k in moe_flag_pairs:
        require(ocl_k in moe_m, f"missing {ocl_k} in moe.cl")
        require(cpp_k in cpp_mflags, f"missing {cpp_k} in moe_dispatch.hpp")
        require(moe_m[ocl_k] == cpp_mflags[cpp_k], f"MoE flag drift: {ocl_k}={moe_m[ocl_k]} != {cpp_k}={cpp_mflags[cpp_k]}")

    # 4. XeFitqV4MoeExpertDevMeta exact 64-byte struct field-by-field ABI parity
    cpp_fields = parse_cpp_struct_fields(moe_disp_src, "XeFitqV4MoeExpertDevMeta")
    ocl_fields = parse_ocl_struct_fields(moe_src, "XeFitqV4MoeExpertDevMeta")
    require(len(cpp_fields) == 16, f"expected 16 fields (64B) in C++ XeFitqV4MoeExpertDevMeta, got {len(cpp_fields)}")
    require(cpp_fields == ocl_fields, f"XeFitqV4MoeExpertDevMeta ABI drift:\n  cpp={cpp_fields}\n  ocl={ocl_fields}")

    # 5. All XF_DEFINE_STRIP_EVEN_CONST(name, n16, ka, m16) in prefill.cl (catches 0xA92A vs 0xA4A4!)
    strip_hits = re.findall(
        r"^XF_DEFINE_STRIP_EVEN_CONST\(\s*(\w+)\s*,\s*(\d+)u\s*,\s*(\d+)u\s*,\s*(0x[0-9A-Fa-f]+)u\s*\)",
        prefill_src,
        re.M,
    )
    require(len(strip_hits) >= 19, f"expected >=19 XF_DEFINE_STRIP_EVEN_CONST entries, got {len(strip_hits)}")
    for kname, n16_s, ka_s, m16_s in strip_hits:
        n16, ka, m16 = int(n16_s), int(ka_s), int(m16_s, 16)
        require(ka == (n16 >> 4), f"{kname}: ka={ka} != {n16 >> 4}")
        exp_m16 = bresenham_mask16(n16 & 15)
        require(m16 == exp_m16, f"{kname}: n16={n16} m16=0x{m16:04X} != expected 0x{exp_m16:04X}")
        require(m16 != 0xA92A, f"{kname}: forbidden typo 0xA92A detected")

    # 6. All 33 V4_DEFINE_M1_N16_* E0..E15 tables in decode.cl
    m1_hits = re.findall(
        r"^V4_DEFINE_M1_N16_[A-Z0-9_]+\s*\(\s*(\w+)\s*,\s*(\d+)\s*,([^)]+)\)",
        dec_src,
        re.M,
    )
    require(len(m1_hits) == 33, f"expected 33 V4_DEFINE_M1_N16_* entries, got {len(m1_hits)}")
    for kname, n16_s, rest in m1_hits:
        n16 = int(n16_s)
        vals = [int(x.strip()) for x in rest.split(",") if x.strip()]
        exp = [end_bit_at_n16(n16, j) for j in range(16)]
        require(vals == exp, f"{kname} (n16={n16}): E0..E15={vals} != expected {exp}")

    # 7. Mask16 case guards in prefill_dispatch.hpp
    for n16_s, m16_s in re.findall(r"case\s+(\d+)u:\s*return\s*\(m16\s*==\s*(0x[0-9A-Fa-f]+)u\)", prefill_disp_src):
        n16, m16 = int(n16_s), int(m16_s, 16)
        exp_m16 = bresenham_mask16(n16 & 15)
        require(m16 == exp_m16, f"prefill_dispatch.hpp drift: n16={n16} m16=0x{m16:04X} != 0x{exp_m16:04X}")

    # 8. State-bit masking & ActQ overflow/finiteness guards across OpenCL kernels
    require(re.search(r"v4_bsum_b16_6400\s*\(\s*const\s+ushort\s+s\s*\)", dec_src) is not None, "b16 must mask to ushort")
    require("s18 & 0x3FFFFu" in dec_src, "decode.cl b18 must mask & 0x3FFFFu")
    require("s18 & 0x3FFFFu" in prefill_src, "prefill.cl b18 must mask & 0x3FFFFu")
    require("s18 & 0x3FFFFu" in moe_src, "moe.cl b18 must mask & 0x3FFFFu")
    require("isfinite(rmax) && (rmax > 1e-12f)" in prefill_src, "prefill.cl ActQ must guard isfinite(rmax) && (rmax > 1e-12f)")
    if "V4_BIAS_6600" in prefill_src:
        require("rmax <= 65504.0f" in prefill_src, "prefill.cl FP16 magic-bias must guard rmax <= 65504.0f")
        require("rmax <= 500.0f" in prefill_src, "prefill.cl 0x3600 path must guard rmax <= 500.0f")
    require("0xA92A" not in prefill_src and "0xA92A" not in dec_src and "0xA92A" not in moe_src, "forbidden 0xA92A typo in kernels")

    return checks


def run_negative_self_tests(args: tuple[str, ...]) -> int:
    """Verify the cross-checker catches injected mutations (no false passes)."""
    fmt_src, zipf_src, moe_disp_src, prefill_disp_src, dec_src, prefill_src, batch_src, moe_src = args
    mutations = [
        ("0xA4A4u -> 0xA92Au typo", 5, prefill_src.replace("0xA4A4u", "0xA92Au", 1)),
        ("decode.cl E0 off-by-1", 4, dec_src.replace("k6,     96,  6, 12,", "k6,     96,  7, 12,", 1)),
        ("batch_xmx MUL1_MULT typo", 6, batch_src.replace("0x83DCD12Du", "0x83DCD12Eu", 1)),
        ("moe.cl struct field rename", 7, moe_src.replace("uint  down_mask16;", "uint  down_mask_bad;", 1)),
        ("prefill.cl drop 0x3FFFFu mask", 5, prefill_src.replace("s18 & 0x3FFFFu", "s18")),
        ("prefill.cl drop isfinite(rmax) guard", 5, prefill_src.replace("isfinite(rmax) && (rmax > 1e-12f)", "rmax > 1e-12f")),
    ]
    for label, idx, mutated in mutations:
        mut_args = list(args)
        mut_args[idx] = mutated
        caught = False
        try:
            verify_all(*mut_args)
        except AssertionError:
            caught = True
        if not caught:
            raise AssertionError(f"negative self-test FAILED to catch mutation: {label}")
    return len(mutations)


def main() -> int:
    files = (
        ROOT / "src/xefitq_v4_format.hpp",
        ROOT / "src/xefitq_v4_zipf_lmhead.hpp",
        ROOT / "src/xefitq_v4_moe_dispatch.hpp",
        ROOT / "src/xefitq_v4_prefill_dispatch.hpp",
        ROOT / "kernels/xefitq_v4_decode.cl",
        ROOT / "kernels/xefitq_v4_prefill.cl",
        ROOT / "kernels/xefitq_v4_batch_xmx.cl",
        ROOT / "kernels/xefitq_v4_moe.cl",
    )
    contents = tuple(p.read_text(encoding="utf-8") for p in files)
    checks = verify_all(*contents)
    muts = run_negative_self_tests(contents)
    print(f"PASS test_kroq_ocl_abi_cpu ({checks} checks, {muts} negative self-tests caught)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
