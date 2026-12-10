#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Unified quality gates for xe-serve.

Modes:
  --self-test/--cpu-selftest      offline grader/numerics self-tests (no GPU, no server)
  --kl-compare ref.bin cand.bin   compare [S,L,V] FP16/FP32 row-logit binaries
  --serve-url URL                 live OpenAI-compatible HTTP quality battery

The KL binary format is the one written by xe-serve --eval-seq-logits: three little-endian
int32 values S,L,V followed by S*L*V logits. FP16 and FP32 payloads are memory-mapped and
upcast in bounded row chunks before the stable full-vocabulary float32 softmax.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Logit comparison
# ---------------------------------------------------------------------------

@dataclass
class LogitTensor:
    shape: tuple[int, int, int]
    dtype: str
    logits: np.ndarray  # [S,L,V], fp16/fp32 memmap or float32 synthetic array


def read_logits_bin(path: str | Path) -> LogitTensor:
    """Memory-map a logits binary without upcasting the whole file in RAM.

    Real 16x512 Qwen4 rows are multiple GiB each. Keeping FP16 payloads mapped and upcasting only
    small row chunks is what makes the paired three-file gate practical on a workstation.
    """
    path = Path(path)
    size = path.stat().st_size
    if size < 12:
        raise ValueError(f"{path}: truncated header")
    with path.open("rb") as f:
        hdr = f.read(12)
    s, l, v = struct.unpack("<iii", hdr)
    if s <= 0 or l <= 0 or v <= 0:
        raise ValueError(f"{path}: invalid shape ({s},{l},{v})")
    n = s * l * v
    payload = size - 12
    if payload == n * 2:
        arr = np.memmap(path, dtype="<f2", mode="r", offset=12, shape=(s, l, v))
        dtype = "fp16"
    elif payload == n * 4:
        arr = np.memmap(path, dtype="<f4", mode="r", offset=12, shape=(s, l, v))
        dtype = "fp32"
    else:
        raise ValueError(
            f"{path}: payload is {payload} bytes, expected {n * 2} (fp16) or {n * 4} (fp32) for S={s} L={l} V={v}"
        )
    return LogitTensor((s, l, v), dtype, arr)


def write_logits_bin(path: str | Path, logits: np.ndarray, fp16: bool = True) -> None:
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError("logits must have shape [S,L,V]")
    with Path(path).open("wb") as f:
        f.write(struct.pack("<iii", *arr.shape))
        f.write((arr.astype(np.float16) if fp16 else arr).tobytes())


def softmax_stats_fp32(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (probabilities, log-probabilities) using a stable float32 full-vocab softmax."""
    z = np.asarray(z, dtype=np.float32)
    m = np.max(z, axis=-1, keepdims=True)
    ez = np.exp(z - m).astype(np.float32, copy=False)
    denom = np.sum(ez, axis=-1, keepdims=True, dtype=np.float32)
    p = ez / denom
    logp = (z - m) - np.log(denom)
    return p.astype(np.float32, copy=False), logp.astype(np.float32, copy=False)


def scored_mask(shape: tuple[int, int, int], exclude_pos0: bool = True) -> np.ndarray:
    """Boolean [S,L] mask of rows scored by the causal-KL gate."""
    mask = np.ones(shape[:2], dtype=bool)
    if exclude_pos0:
        mask[:, 0] = False
    return mask


def validate_pair(ref: LogitTensor, cand: LogitTensor) -> None:
    if ref.shape != cand.shape:
        raise ValueError(f"shape mismatch: ref {ref.shape}, candidate {cand.shape}")
    # NaN compares false against every threshold, so corrupt logits would pass the gate. The
    # numerical passes below check every loaded chunk; this sampled probe only fails fast for
    # obviously corrupt files before the expensive softmax work starts.
    for name, tensor in (("ref", ref), ("candidate", cand)):
        flat = tensor.logits.reshape(-1)
        step = max(1, flat.size // 4096)
        probe = flat[::step]
        if not np.isfinite(probe).all():
            raise ValueError(f"{name} logits contain NaN or Inf")


def row_block_iter(tensor: LogitTensor, rows_per_chunk: int = 0):
    """Yield (flat_row0, [rows,V]) blocks. Chunks cap FP32 softmax temporaries at roughly 8 MiB each."""
    s, l, v = tensor.shape
    total = s * l
    if rows_per_chunk <= 0:
        rows_per_chunk = max(1, 2_000_000 // v)
    flat = tensor.logits.reshape(total, v)
    for row0 in range(0, total, rows_per_chunk):
        row1 = min(total, row0 + rows_per_chunk)
        yield row0, flat[row0:row1]


def kl_rows_full_vocab(ref: LogitTensor, cand: LogitTensor) -> np.ndarray:
    """Full-vocabulary forward KL D_KL(ref || candidate) for every [S,L] row."""
    validate_pair(ref, cand)
    out = np.empty(ref.shape[:2], dtype=np.float32)
    flat_out = out.reshape(-1)
    for row0, rb in row_block_iter(ref):
        cb = cand.logits.reshape(-1, ref.shape[2])[row0:row0 + rb.shape[0]]
        rp, rlogp = softmax_stats_fp32(rb)
        _cp, clogp = softmax_stats_fp32(cb)
        if not (np.isfinite(rlogp).all() and np.isfinite(clogp).all()):
            raise ValueError("logits contain NaN or Inf")
        kl = np.sum(rp * (rlogp - clogp), axis=-1, dtype=np.float32)
        flat_out[row0:row0 + rb.shape[0]] = np.maximum(kl, np.float32(0.0))
    return out


def compare_logits_and_rows(ref: LogitTensor, cand: LogitTensor, exclude_pos0: bool = True) -> tuple[dict[str, float | int | str | bool], np.ndarray]:
    validate_pair(ref, cand)
    s_len, seq_len, vocab = ref.shape
    kl_rows = np.empty((s_len, seq_len), dtype=np.float32)
    kl_flat = kl_rows.reshape(-1)
    total_rows = s_len * seq_len
    mask_flat = np.ones(total_rows, dtype=bool)
    if exclude_pos0:
        mask_flat[np.arange(total_rows) % seq_len == 0] = False

    kl_sum = 0.0
    kl_max = 0.0
    r_nll_sum = 0.0
    c_nll_sum = 0.0
    top1_sum = 0.0
    in5_sum = 0.0
    overlap_sum = 0.0
    scored_count = 0
    topk = min(5, vocab)

    for row0, rb in row_block_iter(ref):
        nr = int(rb.shape[0])
        cb = cand.logits.reshape(-1, vocab)[row0:row0 + nr]
        rp, rlogp = softmax_stats_fp32(rb)
        _cp, clogp = softmax_stats_fp32(cb)
        if not (np.isfinite(rlogp).all() and np.isfinite(clogp).all() and np.isfinite(rb).all() and np.isfinite(cb).all()):
            raise ValueError("logits contain NaN or Inf")
        kl = np.maximum(np.sum(rp * (rlogp - clogp), axis=-1, dtype=np.float32), np.float32(0.0))
        kl_flat[row0:row0 + nr] = kl
        scored = mask_flat[row0:row0 + nr]
        if not np.any(scored):
            continue
        idx = np.nonzero(scored)[0]
        nsc = int(idx.size)
        kl_sel = kl[idx]
        kl_sum += float(np.sum(kl_sel, dtype=np.float64))
        kl_max = max(kl_max, float(np.max(kl_sel)))

        target = np.argmax(rb, axis=-1)[idx]
        rowsel = rlogp[idx]
        csel = clogp[idx]
        r_nll_sum += float(-np.sum(rowsel[np.arange(nsc), target], dtype=np.float64))
        c_nll_sum += float(-np.sum(csel[np.arange(nsc), target], dtype=np.float64))

        rtop = np.argpartition(-rb, topk - 1, axis=-1)[:, :topk][idx]
        ctop1 = np.argmax(cb, axis=-1)[idx]
        ctop5 = np.argpartition(-cb, topk - 1, axis=-1)[:, :topk][idx]
        top1_sum += float(np.sum(target == ctop1, dtype=np.float64))
        in5_sum += float(np.sum(np.any(ctop5 == target[:, None], axis=1), dtype=np.float64))
        overlap = (rtop[:, :, None] == ctop5[:, None, :]).any(axis=2).sum(axis=1).astype(np.float64) / float(topk)
        overlap_sum += float(np.sum(overlap))
        scored_count += nsc

    if scored_count == 0:
        raise ValueError("no scored rows after position exclusion")
    kl_scored = kl_flat[mask_flat]
    ref_ppl = float(np.exp(r_nll_sum / scored_count))
    cand_ppl = float(np.exp(c_nll_sum / scored_count))
    metrics: dict[str, float | int | str | bool] = {
        "rows": int(scored_count),
        "excluded_rows": int(total_rows - scored_count),
        "exclude_pos0": bool(exclude_pos0),
        "shape": "x".join(str(x) for x in ref.shape),
        "ref_dtype": ref.dtype,
        "cand_dtype": cand.dtype,
        "kl_mean": kl_sum / scored_count,
        "kl_max": kl_max,
        "kl_p99": float(np.quantile(kl_scored.astype(np.float32), 0.99)),
        "ref_ppl": ref_ppl,
        "cand_ppl": cand_ppl,
        "dppl": cand_ppl - ref_ppl,
        "top1_match": top1_sum / scored_count,
        "top5_ref_argmax_in_cand": in5_sum / scored_count,
        "top5_overlap": overlap_sum / scored_count,
    }
    return metrics, kl_rows


def compare_logits(ref: LogitTensor, cand: LogitTensor, exclude_pos0: bool = True) -> dict[str, float | int | str | bool]:
    return compare_logits_and_rows(ref, cand, exclude_pos0)[0]


def write_kl_rows(path: str | Path, kl_rows: np.ndarray, mask: np.ndarray) -> None:
    """Write one JSON record per row so regressions can be localized by sequence and position."""
    with Path(path).open("w", encoding="utf-8") as f:
        for s in range(kl_rows.shape[0]):
            for pos in range(kl_rows.shape[1]):
                rec = {"seq": s, "pos": pos, "kl": float(kl_rows[s, pos]), "scored": bool(mask[s, pos])}
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")


def paired_block_bootstrap(kl_inc: np.ndarray, kl_cand: np.ndarray, exclude_pos0: bool = True,
                           block: int = 32, draws: int = 10000, seed: int = 20261209) -> dict[str, float | int]:
    """Paired block bootstrap of mean(candidate KL - incumbent KL).

    Rows are aligned pair-by-pair against the same gold reference. Contiguous blocks of ``block``
    positions within each sequence are resampled with replacement; all scored rows inside a sampled
    block contribute, so the bootstrap preserves local correlation along the sequence.
    """
    if kl_inc.shape != kl_cand.shape:
        raise ValueError(f"paired KL shape mismatch: {kl_inc.shape} vs {kl_cand.shape}")
    if block <= 0 or draws <= 0:
        raise ValueError("bootstrap block and draw counts must be positive")
    shape = (kl_inc.shape[0], kl_inc.shape[1], 1)
    mask = scored_mask(shape, exclude_pos0)
    delta = kl_cand.astype(np.float32) - kl_inc.astype(np.float32)
    blocks: list[np.ndarray] = []
    for s in range(delta.shape[0]):
        for start in range(0, delta.shape[1], block):
            stop = min(delta.shape[1], start + block)
            vals = delta[s, start:stop][mask[s, start:stop]]
            if vals.size:
                blocks.append(vals.astype(np.float32, copy=False))
    if not blocks:
        raise ValueError("paired bootstrap has no scored rows")
    sums = np.asarray([float(np.sum(b, dtype=np.float32)) for b in blocks], dtype=np.float64)
    counts = np.asarray([b.size for b in blocks], dtype=np.float64)
    total = float(np.sum(sums))
    total_n = float(np.sum(counts))
    observed = total / total_n
    rng = np.random.default_rng(seed)
    boot = np.empty(draws, dtype=np.float64)
    nblocks = len(blocks)
    for i in range(draws):
        pick = rng.integers(0, nblocks, size=nblocks)
        boot[i] = np.sum(sums[pick]) / np.sum(counts[pick])
    return {
        "delta_mean": float(observed),
        "ci95_lo": float(np.quantile(boot, 0.025)),
        "ci95_hi": float(np.quantile(boot, 0.975)),
        "boot_sd": float(np.std(boot)),
        "draws": int(draws),
        "block": int(block),
        "blocks": int(nblocks),
        "seed": int(seed),
    }


def paired_candidate_metrics(gold: LogitTensor, incumbent: LogitTensor, candidate: LogitTensor,
                             exclude_pos0: bool = True, block: int = 32, draws: int = 10000,
                             seed: int = 20261209) -> dict[str, Any]:
    if gold.shape != incumbent.shape or gold.shape != candidate.shape:
        raise ValueError(f"shape mismatch: gold {gold.shape}, incumbent {incumbent.shape}, candidate {candidate.shape}")
    inc_metrics, inc_rows = compare_logits_and_rows(gold, incumbent, exclude_pos0)
    cand_metrics, cand_rows = compare_logits_and_rows(gold, candidate, exclude_pos0)
    boot = paired_block_bootstrap(inc_rows, cand_rows, exclude_pos0, block, draws, seed)
    delta_p99 = float(cand_metrics["kl_p99"]) - float(inc_metrics["kl_p99"])
    if float(inc_metrics["kl_p99"]) > 0.0:
        ratio_p99 = float(cand_metrics["kl_p99"]) / float(inc_metrics["kl_p99"])
    else:
        ratio_p99 = 1.0 if float(cand_metrics["kl_p99"]) == 0.0 else math.inf
    return {
        "incumbent": inc_metrics,
        "candidate": cand_metrics,
        "bootstrap": boot,
        "delta_kl_p99": delta_p99,
        "kl_p99_ratio": ratio_p99,
    }


def paired_gate_failures(metrics: dict[str, Any], max_delta_ci95_upper: float,
                         max_delta_kl_p99: float | None = None,
                         max_kl_p99_ratio: float | None = None,
                         max_kl: float | None = None,
                         max_dppl: float | None = None) -> list[str]:
    """Return all gate violations for the candidate arm; empty means the arm passes."""
    boot = metrics["bootstrap"]
    cand = metrics["candidate"]
    failed: list[str] = []
    if float(boot["ci95_hi"]) > max_delta_ci95_upper:
        failed.append(f"paired mean-KL CI95 upper {boot['ci95_hi']:.9g} > {max_delta_ci95_upper:.9g}")
    if max_delta_kl_p99 is not None and float(metrics["delta_kl_p99"]) > max_delta_kl_p99:
        failed.append(f"delta kl_p99 {metrics['delta_kl_p99']:.9g} > {max_delta_kl_p99:.9g}")
    if max_kl_p99_ratio is not None and float(metrics["kl_p99_ratio"]) > max_kl_p99_ratio:
        failed.append(f"kl_p99 ratio {metrics['kl_p99_ratio']:.9g} > {max_kl_p99_ratio:.9g}")
    if max_kl is not None and float(cand["kl_mean"]) > max_kl:
        failed.append(f"candidate kl_mean {cand['kl_mean']:.9g} > {max_kl:.9g}")
    if max_dppl is not None and abs(float(cand["dppl"])) > max_dppl:
        failed.append(f"abs(candidate dppl) {abs(float(cand['dppl'])):.9g} > {max_dppl:.9g}")
    return failed


# ---------------------------------------------------------------------------
# Response graders shared by the self-test and live battery
# ---------------------------------------------------------------------------

def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the first balanced JSON object, accepting markdown fences around it."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object found")
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : i + 1])
    raise ValueError("unterminated JSON object")


def grade_classification_json(text: str) -> tuple[bool, str]:
    try:
        obj = extract_json_object(text)
    except Exception as exc:
        return False, f"json extraction failed: {exc}"
    label = obj.get("label")
    confidence = obj.get("confidence")
    reason = obj.get("reason")
    if label not in {"billing", "technical", "sales", "other"}:
        return False, f"invalid label {label!r}"
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not (0.0 <= confidence <= 1.0):
        return False, f"invalid confidence {confidence!r}"
    if not isinstance(reason, str) or not reason.strip():
        return False, "missing non-empty reason"
    return True, f"label={label} confidence={confidence:.3f}"


def make_niah_context(depth: float, needle: str, filler_units: int = 420) -> tuple[str, int]:
    unit = "The archive records ordinary operational details, careful measurements, and routine maintenance notes. "
    pos = max(0, min(filler_units - 1, int(round(depth * filler_units))))
    parts = [unit for _ in range(filler_units)]
    parts.insert(pos, f"Critical retrieval fact: the brass compass code is {needle}. ")
    return "".join(parts), pos


def grade_niah_response(text: str, needle: str) -> tuple[bool, str]:
    compact = re.sub(r"\s+", " ", text.strip())
    if needle in compact:
        return True, "needle recovered exactly"
    return False, f"needle {needle!r} absent"


def parse_tool_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        return json.loads(raw)
    raise ValueError(f"tool arguments have unexpected type {type(raw).__name__}")


def grade_tool_call(message: dict[str, Any], city: str = "Madrid") -> tuple[bool, str]:
    calls = message.get("tool_calls") or []
    if not calls:
        return False, "no tool_calls in assistant message"
    first = calls[0]
    fn = first.get("function") or {}
    if fn.get("name") != "get_weather":
        return False, f"unexpected tool name {fn.get('name')!r}"
    try:
        args = parse_tool_arguments(fn.get("arguments"))
    except Exception as exc:
        return False, f"tool arguments are not valid JSON: {exc}"
    if args.get("city") != city:
        return False, f"city is {args.get('city')!r}, expected {city!r}"
    return True, "get_weather tool call has valid JSON arguments"


def reasoning_tag_leaks(content: str, family_hint: str = "") -> list[str]:
    """Structural reasoning/control tags that must never appear in visible content.

    Gemma channel tags are always structural. For Qwen-style families a raw think tag in generated
    content is also a splitter leak in the scenarios used here (the battery does not intentionally
    exercise the legacy literal-text-after-tool-call exception).
    """
    hits: list[str] = []
    for tag in ("<|channel>thought", "<channel|>"):
        if tag in content:
            hits.append(tag)
    qwen_like = not family_hint or any(x in family_hint.lower() for x in ("qwen", "deepseek", "gemma", "xe"))
    if qwen_like:
        for tag in ("<think>", "</think>"):
            if tag in content:
                hits.append(tag)
    return hits


def grade_no_reasoning_tag_leak(message: dict[str, Any], family_hint: str = "") -> tuple[bool, str]:
    content = message.get("content") or ""
    if isinstance(content, list):
        content = "".join(str(part.get("text", "")) if isinstance(part, dict) else str(part) for part in content)
    leaks = reasoning_tag_leaks(str(content), family_hint)
    if leaks:
        return False, "leaked tags: " + ", ".join(sorted(set(leaks)))
    return True, "no reasoning/control tags in content"


# ---------------------------------------------------------------------------
# CPU self-test
# ---------------------------------------------------------------------------

class SelfTest:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        if ok:
            self.passed += 1
            print(f"PASS {name}" + (f" — {detail}" if detail else ""))
        else:
            self.failed += 1
            print(f"FAIL {name}" + (f" — {detail}" if detail else ""))


def cpu_selftest() -> int:
    t = SelfTest()

    # KL/Top-k numerics: identical rows are exactly zero KL/dPPL and perfect agreement.
    rng = np.random.default_rng(1234)
    z = rng.normal(size=(2, 5, 137)).astype(np.float32)
    ref = LogitTensor((2, 5, 137), "fp32", z)
    same = compare_logits(ref, LogitTensor((2, 5, 137), "fp32", z.copy()))
    t.check("kl identical distributions", abs(same["kl_mean"]) < 1e-7 and abs(same["kl_max"]) < 1e-7,
            f"mean={same['kl_mean']:.3g} max={same['kl_max']:.3g}")
    t.check("top-k identical distributions", same["top1_match"] == 1.0 and same["top5_overlap"] == 1.0)
    t.check("dppl identical distributions", abs(float(same["dppl"])) < 1e-5, f"dppl={same['dppl']:.6g}")

    # A two-token hand calculation with a shifted candidate distribution.
    ref1 = np.asarray([math.log(0.8), math.log(0.2)], dtype=np.float32)
    cand1 = np.asarray([math.log(0.5), math.log(0.5)], dtype=np.float32)
    one = LogitTensor((1, 1, 2), "fp32", ref1.reshape(1, 1, 2))
    two = LogitTensor((1, 1, 2), "fp32", cand1.reshape(1, 1, 2))
    cmp12 = compare_logits(one, two, exclude_pos0=False)
    expected_kl = 0.8 * math.log(0.8 / 0.5) + 0.2 * math.log(0.2 / 0.5)
    t.check("kl hand-computed full-vocab value", abs(float(cmp12["kl_mean"]) - expected_kl) < 2e-6,
            f"got={cmp12['kl_mean']:.8f} want={expected_kl:.8f}")
    expected_dppl = math.exp(-math.log(0.5)) - math.exp(-math.log(0.8))
    t.check("dppl hand-computed teacher token", abs(float(cmp12["dppl"]) - expected_dppl) < 2e-5,
            f"got={cmp12['dppl']:.8f} want={expected_dppl:.8f}")

    bad = LogitTensor((1, 1, 2), "fp32", np.asarray([0.0, math.nan], dtype=np.float32).reshape(1, 1, 2))
    try:
        compare_logits(one, bad, exclude_pos0=False)
        t.check("non-finite logits are rejected", False, "NaN candidate was accepted")
    except ValueError:
        t.check("non-finite logits are rejected", True)

    # Binary reader accepts both FP16 and FP32 payload sizes.
    tmp = Path("/tmp/quality_gate_selftest_logits.bin")
    arr = rng.normal(size=(1, 2, 17)).astype(np.float32)
    with tmp.open("wb") as f:
        f.write(struct.pack("<iii", 1, 2, 17))
        f.write(arr.astype(np.float16).tobytes())
    got = read_logits_bin(tmp)
    t.check("fp16 logits binary reader", got.dtype == "fp16" and got.shape == (1, 2, 17) and
            np.allclose(got.logits, arr, atol=2e-3))
    tmp.unlink(missing_ok=True)

    good_json = 'Here is the result:\n```json\n{"label":"billing","confidence":0.91,"reason":"invoice charge"}\n```'
    ok, detail = grade_classification_json(good_json)
    t.check("structured JSON extraction accepts fenced object", ok, detail)
    bad_json = '{"label":"technical","confidence":1.7,"reason":"bad range"}'
    ok, detail = grade_classification_json(bad_json)
    t.check("structured JSON extraction rejects invalid confidence", not ok, detail)

    needle = "NIAH-7421-ZQ"
    context, pos = make_niah_context(0.5, needle, filler_units=80)
    ok, detail = grade_niah_response(f"The code is {needle}.", needle)
    t.check("NIAH grader accepts exact needle", ok and needle in context and pos > 0, detail)
    ok, detail = grade_niah_response("The code is NIAH-7421-ZP.", needle)
    t.check("NIAH grader rejects near miss", not ok, detail)

    msg = {"tool_calls": [{"function": {"name": "get_weather", "arguments": '{"city":"Madrid"}'}}]}
    ok, detail = grade_tool_call(msg)
    t.check("tool-call grader accepts valid JSON arguments", ok, detail)
    ok, detail = grade_tool_call({"tool_calls": [{"function": {"name": "get_weather", "arguments": '{"city":'}}]})
    t.check("tool-call grader rejects malformed JSON arguments", not ok, detail)

    leak_msg = {"content": "answer <|channel>thought\nhidden<channel|>"}
    ok, detail = grade_no_reasoning_tag_leak(leak_msg, "gemma4")
    t.check("tag-leak grader catches Gemma channel tags", not ok, detail)
    clean_msg = {"content": "The answer is ready."}
    ok, detail = grade_no_reasoning_tag_leak(clean_msg, "gemma4")
    t.check("tag-leak grader accepts clean content", ok, detail)
    think_msg = {"content": "answer </think>"}
    ok, detail = grade_no_reasoning_tag_leak(think_msg, "qwen4")
    t.check("tag-leak grader catches Qwen think tags", not ok, detail)

    # pos0 exclusion: a corruption confined to position zero is invisible by default and visible with --include-pos0.
    z0 = rng.normal(size=(1, 4, 31)).astype(np.float32)
    zbad = z0.copy()
    zbad[0, 0, 0] += 8.0
    lz0 = LogitTensor((1, 4, 31), "fp32", z0)
    lzbad = LogitTensor((1, 4, 31), "fp32", zbad)
    ex = compare_logits(lz0, lzbad, exclude_pos0=True)
    inc0 = compare_logits(lz0, lzbad, exclude_pos0=False)
    t.check("pos0 exclusion in causal KL", float(ex["kl_mean"]) < 1e-7 and float(inc0["kl_mean"]) > 0.1,
            f"exclude={ex['kl_mean']:.3g} include={inc0['kl_mean']:.3g}")
    t.check("kl_p99 is reported", "kl_p99" in ex and float(ex["kl_p99"]) >= float(ex["kl_mean"]))

    # Per-row JSONL export preserves positions and the scored/excluded marker.
    rows_path = Path("/tmp/quality_gate_selftest_rows.jsonl")
    krows = kl_rows_full_vocab(lz0, lzbad)
    write_kl_rows(rows_path, krows, scored_mask(lz0.shape, True))
    lines = rows_path.read_text(encoding="utf-8").splitlines()
    row0 = json.loads(lines[0])
    t.check("per-row KL export", len(lines) == 4 and row0["pos"] == 0 and row0["scored"] is False and row0["kl"] > 0.1,
            f"lines={len(lines)} row0={row0}")
    rows_path.unlink(missing_ok=True)

    # Paired fixed-seed block bootstrap: sign, CI, and reproducibility on a constant positive regression.
    kl_inc = np.zeros((2, 65), dtype=np.float32)
    kl_cand = np.full((2, 65), 0.01, dtype=np.float32)
    boot1 = paired_block_bootstrap(kl_inc, kl_cand, True, 32, 1000, 77)
    boot2 = paired_block_bootstrap(kl_inc, kl_cand, True, 32, 1000, 77)
    boot_rev = paired_block_bootstrap(kl_cand, kl_inc, True, 32, 1000, 77)
    t.check("paired block bootstrap positive delta CI", boot1["delta_mean"] > 0 and boot1["ci95_lo"] > 0 and boot1["ci95_hi"] > 0,
            f"mean={boot1['delta_mean']:.6g} ci=[{boot1['ci95_lo']:.6g},{boot1['ci95_hi']:.6g}]")
    t.check("paired block bootstrap fixed seed reproducibility", boot1 == boot2)
    t.check("paired block bootstrap is directionally signed", boot_rev["delta_mean"] < 0 and boot_rev["ci95_hi"] < 0)

    # End-to-end paired gate plus NC2. The known-bad arm must be rejected; using a clean arm as the
    # known-bad input must make the control itself fail closed.
    tmpdir = Path("/tmp/quality_gate_nc2_selftest")
    tmpdir.mkdir(exist_ok=True)
    gold = rng.normal(size=(1, 12, 23)).astype(np.float32)
    inc_arr = gold.copy()
    cand_arr = gold.copy()
    bad_arr = gold.copy()
    bad_arr[:, :, :] += rng.normal(scale=1.5, size=bad_arr.shape).astype(np.float32)
    paths = []
    for name, arr in (("gold", gold), ("inc", inc_arr), ("cand", cand_arr), ("bad", bad_arr)):
        path = tmpdir / f"{name}.bin"
        write_logits_bin(path, arr, fp16=False)
        paths.append(path)
    rc_nc2 = main(["--kl-compare-paired", str(paths[0]), str(paths[1]), str(paths[2]),
                   "--nc2-known-bad", str(paths[3]), "--bootstrap-draws", "200"])
    t.check("paired CLI negative control rejects known-bad arm", rc_nc2 == 0, f"rc={rc_nc2}")
    rc_broken = main(["--kl-compare-paired", str(paths[0]), str(paths[1]), str(paths[2]),
                      "--nc2-known-bad", str(paths[1]), "--bootstrap-draws", "200"])
    t.check("NC2 fails closed when known-bad arm passes", rc_broken != 0, f"rc={rc_broken}")
    for path in paths:
        path.unlink(missing_ok=True)
    try:
        tmpdir.rmdir()
    except OSError:
        pass

    print(f"CPU selftest: {t.passed} passed, {t.failed} failed")
    return 1 if t.failed else 0


# ---------------------------------------------------------------------------
# Live HTTP battery
# ---------------------------------------------------------------------------

class LiveClient:
    def __init__(self, base_url: str, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + path,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:1000]
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc

    def get_json(self, path: str) -> dict[str, Any]:
        with urllib.request.urlopen(self.base_url + path, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def chat(self, messages: list[dict[str, Any]], *, model: str, max_tokens: int,
             temperature: float = 0.0, **extra: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        payload.update(extra)
        out = self.post_json("/v1/chat/completions", payload)
        choices = out.get("choices") or []
        if not choices:
            raise RuntimeError("response has no choices")
        return choices[0].get("message") or {}


# Answer-graded cases use short budgets, which a reasoning model spends before the answer starts.
NO_THINKING = {"enable_thinking": False}


def live_battery(args: argparse.Namespace) -> int:
    client = LiveClient(args.serve_url, timeout=args.timeout)
    model = args.serve_model
    family_hint = ""
    try:
        models = client.get_json("/v1/models")
        data = models.get("data") or []
        if data and not model:
            model = data[0].get("id") or data[0].get("model") or "xe-serve"
        family_hint = json.dumps(data[:1]).lower() if data else ""
    except Exception:
        if not model:
            model = "xe-serve"
    if not model:
        model = "xe-serve"

    t = SelfTest()
    print(f"Live battery against {args.serve_url} model={model}")

    # Issue #74 style structured extraction: this is sensitive to KV-quant numerical corruption because
    # malformed JSON usually appears before semantic label errors. The server-side schema path is used when
    # available; the grader remains strict even if the implementation only honors it best-effort.
    schema = {
        "type": "object",
        "properties": {
            "label": {"type": "string", "enum": ["billing", "technical", "sales", "other"]},
            "confidence": {"type": "number"},
            "reason": {"type": "string"},
        },
        "required": ["label", "confidence", "reason"],
        "additionalProperties": False,
    }
    try:
        msg = client.chat(
            [{"role": "user", "content": "Classify this support message as strict JSON only: 'I was charged twice for my April invoice and need a refund.'"}],
            model=model,
            max_tokens=160,
            chat_template_kwargs=NO_THINKING,
            response_format={"type": "json_schema", "json_schema": {"name": "support_classification", "schema": schema, "strict": True}},
        )
        ok, detail = grade_classification_json(str(msg.get("content") or ""))
        t.check("live structured JSON classification (Issue #74)", ok, detail)
    except Exception as exc:
        t.check("live structured JSON classification (Issue #74)", False, str(exc))

    # Multi-depth needle-in-a-haystack retrieval. Depths are separate requests so one truncation or
    # positional failure does not hide another.
    for depth in (0.1, 0.5, 0.9):
        needle = f"NIAH-{int(depth * 100):02d}-7QZ42"
        context, _ = make_niah_context(depth, needle, filler_units=args.niah_units)
        prompt = (
            "Read the archive and answer with only the brass compass code.\n\n"
            + context
            + "\nQuestion: what is the brass compass code?"
        )
        try:
            msg = client.chat([{"role": "user", "content": prompt}], model=model, max_tokens=32,
                              chat_template_kwargs=NO_THINKING)
            ok, detail = grade_niah_response(str(msg.get("content") or ""), needle)
            t.check(f"live NIAH depth {depth:.0%}", ok, detail)
        except Exception as exc:
            t.check(f"live NIAH depth {depth:.0%}", False, str(exc))

    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City name"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    }]
    try:
        msg = client.chat(
            [{"role": "user", "content": "Use the weather tool to check Madrid."}],
            model=model,
            max_tokens=256,
            tools=tools,
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
        )
        ok, detail = grade_tool_call(msg)
        t.check("live tool calling", ok, detail)
    except Exception as exc:
        t.check("live tool calling", False, str(exc))

    # Multi-turn reasoning-tag leak check. The first turn encourages a reasoning model to use its private
    # reasoning channel; the second checks that repeated channel markers do not become visible text.
    try:
        first_messages = [{"role": "user", "content": "Solve 17*23. Think privately, then give only the result."}]
        first = client.chat(first_messages, model=model, max_tokens=256)
        ok1, detail1 = grade_no_reasoning_tag_leak(first, family_hint)
        messages = first_messages + [first, {"role": "user", "content": "Now explain in one concise sentence why that result is correct."}]
        second = client.chat(messages, model=model, max_tokens=256)
        ok2, detail2 = grade_no_reasoning_tag_leak(second, family_hint)
        t.check("live multi-turn reasoning-tag leak check", ok1 and ok2, f"turn1: {detail1}; turn2: {detail2}")
    except Exception as exc:
        t.check("live multi-turn reasoning-tag leak check", False, str(exc))

    print(f"Live battery: {t.passed} passed, {t.failed} failed")
    return 1 if t.failed else 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def print_compare_metrics(metrics: dict[str, Any]) -> None:
    for key in ("shape", "rows", "excluded_rows", "exclude_pos0", "ref_dtype", "cand_dtype", "kl_mean", "kl_max", "kl_p99",
                "ref_ppl", "cand_ppl", "dppl", "top1_match", "top5_ref_argmax_in_cand", "top5_overlap"):
        val = metrics[key]
        if isinstance(val, float):
            print(f"{key}: {val:.9g}")
        else:
            print(f"{key}: {val}")


def print_paired_metrics(label: str, metrics: dict[str, Any]) -> None:
    cand = metrics["candidate"]
    inc = metrics["incumbent"]
    boot = metrics["bootstrap"]
    print(f"{label} incumbent kl_mean={inc['kl_mean']:.9g} kl_p99={inc['kl_p99']:.9g}")
    print(f"{label} candidate kl_mean={cand['kl_mean']:.9g} kl_p99={cand['kl_p99']:.9g}")
    print(f"{label} paired delta_mean={boot['delta_mean']:.9g} ci95=[{boot['ci95_lo']:.9g},{boot['ci95_hi']:.9g}] "
          f"blocks={boot['blocks']} block={boot['block']} draws={boot['draws']} seed={boot['seed']}")
    print(f"{label} delta_kl_p99={metrics['delta_kl_p99']:.9g} kl_p99_ratio={metrics['kl_p99_ratio']:.9g}")


def run_paired_compare(args: argparse.Namespace) -> int:
    try:
        gold = read_logits_bin(args.kl_compare_paired[0])
        incumbent = read_logits_bin(args.kl_compare_paired[1])
        candidate = read_logits_bin(args.kl_compare_paired[2])
        metrics = paired_candidate_metrics(gold, incumbent, candidate, args.exclude_pos0,
                                           args.bootstrap_block, args.bootstrap_draws, args.bootstrap_seed)
    except Exception as exc:
        print(f"FAIL kl-compare-paired input: {exc}")
        return 1

    print_compare_metrics(metrics["candidate"])
    print_paired_metrics("candidate", metrics)
    failures = paired_gate_failures(metrics, args.max_delta_ci95_upper, args.max_delta_kl_p99,
                                    args.max_kl_p99_ratio, args.max_kl, args.max_dppl)
    rc = 0
    if failures:
        print("FAIL candidate gate: " + "; ".join(failures))
        rc = 1
    else:
        print("PASS candidate gate")

    if args.nc2_known_bad:
        try:
            bad = read_logits_bin(args.nc2_known_bad)
            bad_metrics = paired_candidate_metrics(gold, incumbent, bad, args.exclude_pos0,
                                                   args.bootstrap_block, args.bootstrap_draws, args.bootstrap_seed)
        except Exception as exc:
            print(f"FAIL NC2 input: {exc}")
            return 1
        print_paired_metrics("nc2", bad_metrics)
        bad_failures = paired_gate_failures(bad_metrics, args.max_delta_ci95_upper, args.max_delta_kl_p99,
                                            args.max_kl_p99_ratio, args.max_kl, args.max_dppl)
        if bad_failures:
            print("PASS NC2: known-bad arm rejected: " + "; ".join(bad_failures))
        else:
            print("FAIL NC2: known-bad arm passed the paired gate; the gate/control is broken")
            rc = 1
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cpu-selftest", action="store_true", help="run offline synthetic grader/numerics self-tests")
    ap.add_argument("--self-test", dest="self_test", action="store_true", help="alias for --cpu-selftest")
    ap.add_argument("--kl-compare", nargs=2, metavar=("REF_BIN", "CAND_BIN"), help="compare two eval-seq-logits binaries")
    ap.add_argument("--kl-compare-paired", nargs=3, metavar=("GOLD_BIN", "INCUMBENT_BIN", "CANDIDATE_BIN"),
                    help="paired block-bootstrap comparison of two candidates against one gold reference")
    ap.add_argument("--exclude-pos0", dest="exclude_pos0", action="store_true", default=True,
                    help="exclude position zero from causal-KL scoring (default)")
    ap.add_argument("--include-pos0", dest="exclude_pos0", action="store_false",
                    help="include position zero in causal-KL scoring")
    ap.add_argument("--kl-rows-out", default=None, help="write per-row candidate KL JSONL for --kl-compare")
    ap.add_argument("--bootstrap-block", type=int, default=32, help="paired bootstrap contiguous token block size")
    ap.add_argument("--bootstrap-draws", type=int, default=10000, help="paired bootstrap draws")
    ap.add_argument("--bootstrap-seed", type=int, default=20261209, help="paired bootstrap fixed seed")
    ap.add_argument("--max-delta-ci95-upper", type=float, default=0.0,
                    help="maximum allowed upper CI95 bound for paired candidate-minus-incumbent mean KL")
    ap.add_argument("--max-delta-kl-p99", type=float, default=None,
                    help="maximum allowed candidate-minus-incumbent kl_p99 delta")
    ap.add_argument("--max-kl-p99-ratio", type=float, default=None,
                    help="maximum allowed candidate/incumbent kl_p99 ratio (for example 1.10 for +10 percent)")
    ap.add_argument("--nc2-known-bad", default=None, metavar="BAD_BIN",
                    help="negative control: this known-bad arm must fail the paired gate")
    ap.add_argument("--max-kl", type=float, default=None, help="maximum allowed mean full-vocab KL")
    ap.add_argument("--max-dppl", type=float, default=None, help="maximum allowed absolute delta perplexity")
    ap.add_argument("--serve-url", default=None, help="base URL of a live OpenAI-compatible xe-serve server")
    ap.add_argument("--serve-model", default=None, help="model id for live requests (default: first /v1/models entry)")
    ap.add_argument("--timeout", type=float, default=120.0, help="live HTTP timeout in seconds")
    ap.add_argument("--niah-units", type=int, default=420, help="filler units per live NIAH probe")
    args = ap.parse_args(argv)

    selftest = bool(args.cpu_selftest or args.self_test)
    modes = int(selftest) + int(args.kl_compare is not None) + int(args.kl_compare_paired is not None) + int(args.serve_url is not None)
    if modes != 1:
        ap.error("choose exactly one mode: --cpu-selftest/--self-test, --kl-compare, --kl-compare-paired, or --serve-url")
    if args.bootstrap_block <= 0 or args.bootstrap_draws <= 0:
        ap.error("--bootstrap-block and --bootstrap-draws must be positive")
    if args.nc2_known_bad and not args.kl_compare_paired:
        ap.error("--nc2-known-bad requires --kl-compare-paired")

    if selftest:
        return cpu_selftest()

    if args.kl_compare:
        try:
            ref = read_logits_bin(args.kl_compare[0])
            cand = read_logits_bin(args.kl_compare[1])
            metrics, kl_rows = compare_logits_and_rows(ref, cand, args.exclude_pos0)
            if args.kl_rows_out:
                write_kl_rows(args.kl_rows_out, kl_rows, scored_mask(ref.shape, args.exclude_pos0))
        except Exception as exc:
            print(f"FAIL kl-compare input: {exc}")
            return 1
        print_compare_metrics(metrics)
        failed = []
        if args.max_kl is not None and float(metrics["kl_mean"]) > args.max_kl:
            failed.append(f"kl_mean {metrics['kl_mean']:.9g} > {args.max_kl:.9g}")
        if args.max_dppl is not None and abs(float(metrics["dppl"])) > args.max_dppl:
            failed.append(f"abs(dppl) {abs(float(metrics['dppl'])):.9g} > {args.max_dppl:.9g}")
        if failed:
            print("FAIL thresholds: " + "; ".join(failed))
            return 1
        print("PASS thresholds")
        return 0

    if args.kl_compare_paired:
        return run_paired_compare(args)

    return live_battery(args)


if __name__ == "__main__":
    raise SystemExit(main())
