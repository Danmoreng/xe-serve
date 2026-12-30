#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""G5: Universal 10-engine feature parity matrix CI gate.

Inspects every model engine registered in CMakeLists.txt against the universal
AGENTS.md engine-wide contracts so no new or updated engine can silently omit
TS-MBU instrumentation, 128-GRF decode modules, EXL3/MXFP4 weight support,
prefix caching, speculative clamping/drivers, GPU top-K sampling, or fail-closed
tool-calling registration.

Every missing capability must carry an explicit documented entry in WAIVERS, and
any stale waiver whose capability is now implemented fails the gate so the
matrix stays monotonically tight.

No GPU, no checkpoint, no network.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# All 10 production model engines and their primary source / session bindings.
ENGINES = {
    "muse_glimmer": {
        "tus": ("src/muse_glimmer_model.cpp",),
        "files": (
            "src/muse_glimmer_model.cpp",
            "src/muse_glimmer_model.hpp",
            "src/muse_glimmer_config.hpp",
            "src/muse_glimmer_vision.cpp",
        ),
        "sessions": ("run_muse_glimmer_session",),
        "tok_family": "muse_glimmer",
    },
    "qwen4": {
        "tus": ("src/qwen4_model.cpp",),
        "files": (
            "src/qwen4_model.cpp",
            "src/qwen4_model.hpp",
            "src/qwen4_dflash2.cpp",
            "src/qwen4_prefix_cache.hpp",
        ),
        "sessions": ("run_qwen4_session", "run_qwen4_dflash2_session"),
        "tok_family": "qwen4",
    },
    "deepseek_v41": {
        "tus": ("src/deepseek_v41_model.cpp",),
        "files": (
            "src/deepseek_v41_model.cpp",
            "src/deepseek_v41_model.hpp",
            "src/dsv41_exl3_group.hpp",
            "src/dsv41_moe_prefill.hpp",
        ),
        "sessions": ("run_dsv41_session",),
        "tok_family": "deepseek_v41",
    },
    "glm5_next": {
        "tus": ("src/glm5_next_engine.cpp", "src/glm5_next_model.cpp"),
        "files": (
            "src/glm5_next_engine.cpp",
            "src/glm5_next_model.cpp",
            "src/glm5_next_model.hpp",
        ),
        "sessions": ("run_glm5_session",),
        "tok_family": "glm5_next",
    },
    "nemochonk": {
        "tus": ("src/nemochonk_model.cpp",),
        "files": (
            "src/nemochonk_model.cpp",
            "src/nemochonk_model.hpp",
            "src/nemochonk_config.hpp",
        ),
        "sessions": ("run_nemochonk_session",),
        "tok_family": "nemochonk",
    },
    "qwen3_hybrid": {
        "tus": ("src/qwen3_hybrid_model.cpp",),
        "files": (
            "src/qwen3_hybrid_model.cpp",
            "src/qwen3_hybrid_model.hpp",
            "src/qwen3_dflash2.cpp",
        ),
        "sessions": ("run_qwen3_hybrid_session", "run_qwen3_dflash2_session"),
        "tok_family": "qwen3_5",
    },
    "gemma4": {
        "tus": ("src/gemma4_model.cpp",),
        "files": (
            "src/gemma4_model.cpp",
            "src/gemma4_model.hpp",
            "src/gemma4_dflash.cpp",
            "src/gemma4_mtp.cpp",
        ),
        "sessions": ("run_gemma4_session", "run_gemma4_spec_session"),
        "tok_family": "gemma4",
    },
    "nemotron_h": {
        "tus": ("src/nemotron_h_model.cpp",),
        "files": (
            "src/nemotron_h_model.cpp",
            "src/nemotron_h_model.hpp",
            "src/nemotron_h_verify.cpp",
            "src/nemotron_h_dflash.cpp",
            "src/nemotron_h_prefix_cache.hpp",
        ),
        "sessions": ("run_nemotron_h_dflash_session", "run_llama_session"),
        "tok_family": "nemotron_h",
    },
    "lfm3": {
        "tus": ("src/lfm3_model.cpp",),
        "files": (
            "src/lfm3_model.cpp",
            "src/lfm3_model.hpp",
            "src/lfm3_config.hpp",
            "src/lfm3_dflash2.cpp",
            "src/lfm3_dflash2.hpp",
        ),
        "sessions": ("run_lfm3_session",),
        "tok_family": "lfm3",
    },
    "hy41": {
        "tus": ("src/hy41_model.cpp",),
        "files": (
            "src/hy41_model.cpp",
            "src/hy41_model.hpp",
            "src/hy41_config.hpp",
            "src/hy41_engram.cpp",
            "src/hy41_engram.hpp",
            "src/hy41_dfly.cpp",
            "src/hy41_dfly.hpp",
            "src/hy41_dense_int8.hpp",
            "src/hy41_moe_async.hpp",
            "src/hy41_tp.hpp",
            "src/hy41_exl3.hpp",
            "src/hy41_exl3_runtime.hpp",
            "src/hy41_gpu_route.hpp",
            "src/hy41_cpu_cold_moe.hpp",
        ),
        "sessions": ("run_hy41_session",),
        "tok_family": "hy_v4_flash",
    },
    "llama": {
        "tus": ("src/llama_model.cpp",),
        "files": (
            "src/llama_model.cpp",
            "src/llama_model.hpp",
        ),
        "sessions": ("run_llama_session",),
        "tok_family": "llama",
    },
    "inkling2": {
        "tus": ("src/inkling2_model.cpp",),
        "files": (
            "src/inkling2_model.cpp",
            "src/inkling2_model.hpp",
            "src/inkling2_prefix_cache.hpp",
            "src/inkling2_dspark.cpp",
        ),
        "sessions": ("run_inkling2_session", "run_inkling2_dspark_session"),
        "tok_family": "inkling2",
    },
    "minicpmo55": {
        "tus": ("src/minicpmo55_model.cpp",),
        "files": (
            "src/minicpmo55_model.cpp",
            "src/minicpmo55_model.hpp",
            "src/minicpmo55_config.hpp",
            "src/minicpmo55_manifest.hpp",
            "src/minicpmo55_canvas.hpp",
            "src/minicpmo55_duplex.hpp",
            "src/minicpmo55_fc.hpp",
            "src/minicpmo55_vision.cpp",
            "src/minicpmo55_audio.cpp",
            "src/minicpmo55_talker.cpp",
            "src/minicpmo55_voice.cpp",
            "src/minicpmo55_voice.hpp",
            "src/minicpmo55_voice_dsp.hpp",
            "src/minicpmo55_session.cpp",
            "src/minicpmo55_session.hpp",
            "src/minicpmo55_spoken.hpp",
            "src/minicpmo55_realtime.cpp",
            "src/minicpmo55_realtime.hpp",
            "src/cohere_asr.cpp",
            "src/cohere_asr.hpp",
            "src/cohere_asr_config.hpp",
            "src/cohere_asr_features.hpp",
            "src/microphone_captions.hpp",
            "src/silero_vad.cpp",
            "src/silero_vad.hpp",
        ),
        "sessions": ("run_minicpmo55_session",),
        "tok_family": "minicpmo",
    },
}

CONTRACTS = (
    "ts_mbu",
    "decode128_module",
    "exl3_loader_or_native_mxfp4",
    "prefix_cache",
    "spec_clamp_or_driver",
    "gpu_topk",
    "tool_calling",
)

# Explicit, documented waivers for capabilities not yet implemented on specific engines.
# Stale waivers (where the capability now passes) fail the gate so this map only shrinks.
WAIVERS = {
    ("inkling2", "tool_calling"): (
        "Tokenizer::supports_tool_calling() explicitly refuses inkling2/inkling2_loop "
        "fail-closed (no official tool-calling chat template)."
    ),
    ("hy41", "prefix_cache"): (
        "Hy4.1-flash bring-up phase 1; LineagePrefixCache wiring scheduled for phase 2."
    ),
    ("minicpmo55", "exl3_loader_or_native_mxfp4"): (
        "Upstream openbmb/MiniCPM-o-5_5 W4 checkpoints use compressed-tensors pack-quantized "
        "INT4 g128 (weight_packed/weight_scale/weight_shape) rather than EXL3/MXFP4."
    ),
    ("minicpmo55", "spec_clamp_or_driver"): (
        "MiniCPM-o 5.5 ships zero MTP/drafter tensors in its published safetensors shards."
    ),
}


def strip_comments(src: str) -> str:
    src = re.sub(r"//.*", "", src)
    return re.sub(r"/\*.*?\*/", "", src, flags=re.S)


def extract_function(src: str, fn_name: str) -> str:
    m = re.search(rf"\b{re.escape(fn_name)}\s*\(", src)
    if not m:
        return ""
    p = src.find("(", m.start())
    depth = 0
    end_p = p
    for i in range(p, len(src)):
        if src[i] == "(":
            depth += 1
        elif src[i] == ")":
            depth -= 1
            if depth == 0:
                end_p = i
                break
    b0 = src.find("{", end_p)
    if b0 == -1:
        return ""
    depth = 0
    for i in range(b0, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[m.start() : i + 1]
    return ""


def discover_cmake_engine_tus(cmake_text: str) -> set[str]:
    tus = set()
    for m in re.finditer(r"src/[A-Za-z0-9_]+(?:_model|_engine)\.cpp", cmake_text):
        tus.add(m.group(0))
    return tus


def main() -> int:
    cmake_text = (ROOT / "CMakeLists.txt").read_text()
    main_cpp = strip_comments((ROOT / "src/main.cpp").read_text())
    tok_cpp = strip_comments((ROOT / "src/tokenizer.cpp").read_text())

    # 1. Auto-discover every *_model.cpp / *_engine.cpp in CMakeLists.txt so a new engine cannot bypass G5.
    discovered = discover_cmake_engine_tus(cmake_text)
    registered_tus = {tu for cfg in ENGINES.values() for tu in cfg["tus"]}
    failures = []

    unregistered = sorted(discovered - registered_tus)
    if unregistered:
        failures.append(
            "Unregistered engine TU(s) in CMakeLists.txt (add to tests/test_engine_parity_matrix.py): "
            + ", ".join(unregistered)
        )
    missing_tus = sorted(registered_tus - discovered)
    if missing_tus:
        failures.append("Registered engine TU(s) no longer in CMakeLists.txt: " + ", ".join(missing_tus))

    # Extract Tokenizer::supports_tool_calling() body once.
    m_tc = re.search(r"bool\s+Tokenizer::supports_tool_calling\s*\([^)]*\)\s*const\s*\{(.*?)\n\}", tok_cpp, re.S)
    if not m_tc:
        failures.append("Could not locate Tokenizer::supports_tool_calling() in src/tokenizer.cpp")
        tc_body = ""
    else:
        tc_body = m_tc.group(1)

    # Validate WAIVERS keys refer to valid engines and contracts.
    for (eng, contract), reason in WAIVERS.items():
        if eng not in ENGINES:
            failures.append(f"WAIVERS references unknown engine {eng!r}")
        if contract not in CONTRACTS:
            failures.append(f"WAIVERS references unknown contract {contract!r}")
        if not reason.strip():
            failures.append(f"WAIVERS[({eng!r}, {contract!r})] must include a non-empty reason")

    matrix_rows = []
    for eng, cfg in ENGINES.items():
        blobs = []
        for rel in cfg["files"]:
            p = ROOT / rel
            if not p.is_file():
                failures.append(f"{eng}: declared source file missing: {rel}")
                continue
            blobs.append(strip_comments(p.read_text()))
        eng_blob = "\n".join(blobs)

        sess_blobs = []
        for sname in cfg["sessions"]:
            body = extract_function(main_cpp, sname)
            if not body:
                failures.append(f"{eng}: session function {sname}() not found in src/main.cpp")
            sess_blobs.append(body)
        sess_blob = "\n".join(sess_blobs)

        tfam = cfg["tok_family"]
        # Explicitly refused in supports_tool_calling() -> False; explicitly listed or llama chat-template fallback -> True.
        refused_tc = bool(
            re.search(rf'if\s*\([^;]*model_family\s*==\s*"{re.escape(tfam)}"[^;]*\)\s*return\s+false\s*;', tc_body)
        )
        enabled_tc = (not refused_tc) and (
            bool(re.search(rf'model_family\s*==\s*"{re.escape(tfam)}"', tc_body))
            or (tfam == "llama" and 'token_to_id("<|im_start|>") >= 0' in tc_body)
        )

        results = {
            "ts_mbu": bool(re.search(r"\b(?:ts_project|ts_mbu_active|ts_projection_name|ts_record)\b", eng_blob)),
            "decode128_module": bool(re.search(r'"[A-Za-z0-9_]+_decode128"', eng_blob)),
            "exl3_loader_or_native_mxfp4": bool(
                re.search(r"\b(?:exl3|EXL3|Exl3|mxfp4|MXFP4|xefitq|XeFitq|XEFITQ)\w*", eng_blob)
            ),
            "prefix_cache": bool(
                re.search(
                    r"\b(?:Q4PrefixCache|DsLineageCache|Glm5LineageCache|NcLineageCache|NemotronHCache|LineagePrefixCache|"
                    r"SimpleLivePrefixState|prefix_cache|t2_cache_|Gemma4PrefixCache|capture_kv_snapshot|capture_slot_prefix)\b",
                    eng_blob + "\n" + sess_blob,
                )
            ),
            "spec_clamp_or_driver": bool(
                re.search(
                    r"\b(?:clamp_spec_accepted\w*|SpecAdaptiveBackoff|mtp_step\w*|Glm5MtpSeq|SoloSpec|dspark|dflash|DFlash\w*)\b",
                    eng_blob + "\n" + sess_blob,
                )
            ),
            "gpu_topk": bool(
                re.search(
                    r"(?:topk64|topk_s1|topk_stage1|k_topk|sample_nucleus_from_topk|sample_topk_with_probs|gpu_topk)",
                    eng_blob + "\n" + sess_blob,
                    re.I,
                )
            ),
            "tool_calling": enabled_tc,
        }

        row_cells = []
        for contract in CONTRACTS:
            passed = results[contract]
            waiver = WAIVERS.get((eng, contract))
            if passed and waiver:
                failures.append(
                    f"STALE WAIVER: ({eng}, {contract}) now PASSES in code — remove obsolete waiver from tests/test_engine_parity_matrix.py"
                )
            elif not passed and not waiver:
                failures.append(
                    f"PARITY REGRESSION: engine '{eng}' failed universal contract '{contract}' without an explicit WAIVERS entry"
                )
            elif not passed and waiver:
                # For waived tool_calling, verify the fail-closed refusal exists in Tokenizer::supports_tool_calling().
                if contract == "tool_calling" and not refused_tc:
                    failures.append(
                        f"FAIL-CLOSED GAP: engine '{eng}' waives tool_calling but Tokenizer::supports_tool_calling() does not explicitly return false for '{tfam}'"
                    )
            row_cells.append("PASS" if passed else "WAIV")
        matrix_rows.append((eng, row_cells))

    # Print compact parity matrix table
    header = f"{'engine':14s} " + " ".join(f"{c[:9]:>9s}" for c in CONTRACTS)
    print(header)
    print("-" * len(header))
    for eng, cells in matrix_rows:
        print(f"{eng:14s} " + " ".join(f"{cell:>9s}" for cell in cells))
    print()

    if failures:
        for f in failures:
            print(f"[FAIL] {f}")
        return 1

    print(
        f"[PASS] G5 10-engine universal feature parity matrix "
        f"({len(ENGINES)} engines x {len(CONTRACTS)} contracts, {len(WAIVERS)} explicit waiver(s), 0 regressions)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
