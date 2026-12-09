#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""CPU-only, offline checks for tools/quantize_qwen38_flashnext.py (no GPU, no network, no model files).

  python3 tests/test_quantize_qwen38_flashnext_cpu.py

Covers what a stranger can verify before spending GPU hours:
  1. 3-bit (xebit3_g16_v1) and 4-bit (hf_int4_g16/1) pack -> unpack round trips on Hadamard-rotated
     Gaussian weights, with the tool's independent numpy unpack matching the torch unpack value for value.
  2. The pack layout of 4-bit rows against an independent word-by-word packer.
  3. The quantization_config contract for all three tiers (xebit3 3/3, xebit4.3 3/4, xebit4 4/4).
  4. The LM4 header layout against tools/convert_ngram_lm4.py, and the seed-101 sign hash.
  5. Command line: help text, stage flags, fail-closed messages, no fixed private paths in the tool.

What this does not prove: the XPU solver, the shard stream, or any quality number. Those need the GPU run.
"""
import importlib.util
import re
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
TOOL = REPO / "tools" / "quantize_qwen38_flashnext.py"
sys.path.insert(0, str(REPO / "tools"))
spec = importlib.util.spec_from_file_location("quantize_qwen38_flashnext", TOOL)
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)
import quantize_qwen4_xebit as ref  # noqa: E402  (pack/unpack/RTN reference shipped in this repo)

failures = 0


def check(name, ok, detail=""):
    global failures
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{(' ' + detail) if detail and not ok else ''}")
    failures += 0 if ok else 1


def had128():
    h = torch.ones((1, 1), dtype=torch.float32)
    for _ in range(7):
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    return h * 128 ** -.5


def independent_pack_int4(q_plus8, u_minus1):
    b, n, k = q_plus8.shape
    qn = q_plus8.numpy().astype(np.uint32).reshape(b, n, k // 8, 8)
    byte = [(qn[..., i] & 0xF) | ((qn[..., i + 4] & 0xF) << 4) for i in range(4)]
    words = (byte[0] | (byte[1] << 8) | (byte[2] << 16) | (byte[3] << 24)).astype(np.uint32)
    q_pack = torch.from_numpy(np.ascontiguousarray(words.transpose(0, 2, 1)).view(np.int32))
    un = u_minus1.numpy().astype(np.uint16).reshape(b, n, k // 64, 4)
    uw = (un[..., 0] & 0xF) | ((un[..., 1] & 0xF) << 4) | ((un[..., 2] & 0xF) << 8) | ((un[..., 3] & 0xF) << 12)
    return q_pack, torch.from_numpy(np.ascontiguousarray(uw.transpose(0, 2, 1)))


def test_pack_roundtrips():
    h = had128()
    gen = torch.Generator(device="cpu").manual_seed(20261206)
    snr = {}
    for b, n, k in ((2, 128, 2560), (2, 128, 640)):
        x = torch.randn((b, n, k), generator=gen, dtype=torch.float32) * 0.02
        s = tool.signs_cpu(k).to(torch.float32)
        w_rot = ((x * s).reshape(-1, 128) @ h).reshape(b * n, k).contiguous()
        for bits in (3, 4):
            d, q, u, rec_rot = ref.rtn_g16_solve(w_rot, bits)
            qb, ub, db = q.view(b, n, k), u.view(b, n, k // 16), d.view(b, n)
            qp, up = getattr(ref, f"pack_xebit{bits}_batch")(qb, ub)
            ok = (qp.shape == (b, tool.q_pack_rows(k, bits), n) and qp.dtype == torch.int32
                  and up.shape == (b, k // 64, n) and up.dtype == torch.uint16)
            check(f"bits={bits} K={k}: packed shapes and dtypes match q_pack_rows", ok, f"{qp.shape} {up.shape}")
            if bits == 4:
                qi, ui = independent_pack_int4(qb, ub)
                check(f"bits=4 K={k}: q_pack and u_pack equal the independent packer",
                      torch.equal(qp, qi) and torch.equal(up, ui))
            unpacked = getattr(ref, f"unpack_xebit{bits}_batch")(qp, up)
            offset = 1 << (bits - 1)
            expect = ((qb.int() - offset).view(b, n, -1, 16) * (ub.int().view(b, n, -1, 1) + 1)).view(b, n, k)
            check(f"bits={bits} K={k}: unpack returns the integer weights", torch.equal(unpacked.int(), expect))
            rec_chk = unpacked.float() * db[:, :, None]
            drift = float((rec_chk.view(b * n, k) - rec_rot).abs().max())
            check(f"bits={bits} K={k}: float round trip drift <= 1e-6", drift <= 1e-6, f"{drift}")
            worst = 0.0
            for e, r in ((0, 0), (b - 1, n - 1), (1, n // 2)):
                row = tool.unpack_row_numpy(qp[e, :, r].numpy().view("<u4"),
                                            up[e, :, r].view(torch.int16).numpy().view("<u2"),
                                            float(db[e, r]), k, bits)
                worst = max(worst, float(np.abs(row - rec_chk[e, r].numpy()).max()))
            check(f"bits={bits} K={k}: independent numpy unpack matches (max diff {worst:.1e})", worst <= 1e-6)
            rec = (rec_chk.reshape(-1, 128) @ h).reshape(b, n, k) * s
            snr[(bits, k)] = 10 * float(torch.log10(x.square().sum() / (x - rec).square().sum()))
    check("4-bit beats 3-bit by at least 4 dB on both shapes",
          all(snr[(4, k)] - snr[(3, k)] >= 4.0 for k in (2560, 640)),
          ", ".join(f"K={k}: {snr[(3, k)]:.1f}/{snr[(4, k)]:.1f} dB" for k in (2560, 640)))
    check("3-bit SNR is above 10 dB (sanity, Gaussian weights)", all(snr[(3, k)] > 10 for k in (2560, 640)))


def test_config_contract():
    expect = {"xebit3": (3, 3), "xebit4.3": (3, 4), "xebit4": (4, 4)}
    check("TIERS lists exactly the three tiers", set(tool.TIERS) == set(expect))
    sign = tool.hadamard_sign_sha256()
    check("seed-101 sign hash for K=512 is the pinned value (asserted inside, and 7 sizes present)",
          set(sign) == {str(k) for k in tool.SIGN_KS})
    for name, (gu, dn) in expect.items():
        t = tool.TIERS[name]
        qc = tool.build_quantization_config(t, signhash=sign)
        ok = (qc["quant_method"] == "hf_int4_g16" and qc["group_size"] == 16 and qc["had_block"] == 128
              and qc["had_seed"] == 101 and qc["moe_bits"] == {"gate_up": gu, "down": dn}
              and qc["dense_bits"] == {"gdn": 4, "qsa": 4, "shared": 4, "hc": 16} and qc["tier"] == t["name"])
        check(f"{name}: quantization_config carries {gu}/{dn}-bit MoE and 4-bit dense", ok)
        fmt = {3: "xebit3_g16_v1", 4: "hf_int4_g16/1"}
        check(f"{name}: tensor formats follow the bit widths",
              t["gate_up_format"] == fmt[gu] and t["down_format"] == fmt[dn])
        check(f"{name}: expert pack shapes", tool.q_pack_rows(2560, gu) == (3 * 80 if gu == 3 else 320)
              and tool.q_pack_rows(640, dn) == (3 * 20 if dn == 3 else 80))
    for bad in ((2560 + 1, 4), (2560 + 8, 3)):
        try:
            tool.q_pack_rows(*bad)
            check(f"q_pack_rows{bad} fails closed", False)
        except AssertionError:
            check(f"q_pack_rows{bad} fails closed", True)


def test_lm4_header_layout():
    fit = {"rows": 2500012 * 128, "multipliers": [3, 5, 7], "vocab_sizes": list(range(100, 116)),
           "offsets": [0] * 16, "centroids": [float(i) - 7.5 for i in range(16)]}
    header = tool.lm4_header(fit, 248044)
    conv = runpy.run_path(str(REPO / "tools" / "convert_ngram_lm4.py"))
    off = conv["RESERVED_OFFSET"][2]
    got = np.frombuffer(header, dtype="<f4", count=16, offset=off)
    check("LM4 v2 header puts the 16 centroids where the converter expects them", off == 584
          and np.array_equal(got, np.asarray(fit["centroids"], np.float32)))
    check("LM4 header is 4096 bytes and starts with the XE4NGR1 magic", len(header) == 4096 and bytes(header[:8]) == b"XE4NGR1\0")


def test_command_line():
    run = lambda *a: subprocess.run([sys.executable, str(TOOL), *a], capture_output=True, text=True)
    r = run("--help")
    check("--help lists the stage flags and the XPU options",
          r.returncode == 0 and all(f in r.stdout for f in ("--inventory", "--calibrate-lm4", "--build-search-lib",
                                                            "--device", "--work-dir", "--reuse-ple")))
    r = run("--tier", "xebit3", "--dry-run")
    check("--work-dir is required", r.returncode != 0 and "--work-dir" in r.stderr)
    with tempfile.TemporaryDirectory() as d:
        r = run("--work-dir", d, "--tier", "xebit3", "--dry-run")
        check("dry-run without an inventory says what to run first",
              r.returncode != 0 and "--inventory" in (r.stdout + r.stderr))
    text = TOOL.read_text()
    # Pieces are joined so this file does not trip the repository leak scan with the very words it looks for.
    private = re.compile("|".join(["/da" + "ta/", "/ho" + "me/", "/mn" + "t/", "sam" + "sung", r"\b192\.168\.",
                                   r"\b10\.\d+\.\d+\.\d+\b", "/tmp/gp" + "u"]), re.I)
    check("the tool names no fixed host path or LAN address", not private.search(text),
          str(private.findall(text)[:3]))


if __name__ == "__main__":
    test_pack_roundtrips()
    test_config_contract()
    test_lm4_header_layout()
    test_command_line()
    print(f"\n{'ALL PASSED' if not failures else str(failures) + ' FAILED'}")
    sys.exit(1 if failures else 0)
