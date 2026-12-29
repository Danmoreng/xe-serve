#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Hardened Universal Byte-Exact Parity Harness across all 11 xe-serve model families.

Catches long-horizon tie-break drift, speculative tree/split-KV tile-order bugs,
M>1 vs M=1 batched reduction mismatches, and L0 graph-replay regressions that
short 1-4 prompt / 64-token greedy checks miss.

Features:
  - Universal presets for all 11 model families (`muse`, `qwen4`, `nemochonk`,
    `lfm3`, `gemma4`, `qwen38`, `dsv41`, `glm53`, `nemotronh`, `llama`, `hy41`),
    with each family's real model-card T > 0 sampling preset, serial rollback
    env/flags, thinking capability, and `--tp 1|2` support.
  - 20-case adversarial prompt bank (9 greedy + 11 real T > 0 coupled-sampling
    across >= 4 distinct seeds: 42, 43, 137, 2026; max_tokens 96..256),
    including long-horizon coding/planning tie-break prompts and tile-boundary
    stress prompts padded across non-16-aligned pos0 % 16 offsets (1, 7, 15, 0).
  - Strict 5-field anti-vacuous-pass comparison:
      1. reasoning_content (compared independently, never concatenated)
      2. content           (compared independently, with first char idx + 40-char snippet)
      3. completion_tokens (must match and be > 0)
      4. finish_reason     (must match)
      5. cached_tokens     (must be == 0 on cold parity cases)
  - 4 selectable parity axes via `--axes`:
      spec_vs_serial | graph_vs_eager | batch_vs_solo | base_vs_candidate
  - Both thinking OFF and thinking ON (`--thinking both|on|off`, default `both`).
  - `--quick` (8 cases) vs `--full` (20 cases, default), emitting JSON +
    Markdown receipt reports ready to paste into PR bodies.

Zero external dependencies beyond the Python 3 standard library.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import http.client
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BINARY = str(ROOT / "build" / "xe-serve")
DEFAULT_KERNELS = str(ROOT / "kernels")

HARNESS_VERSION = "hardened_parity_v1"
VALID_AXES: Tuple[str, ...] = (
    "spec_vs_serial",
    "graph_vs_eager",
    "batch_vs_solo",
    "base_vs_candidate",
)
SAMPLE_SEEDS: Tuple[int, ...] = (42, 43, 137, 2026)
DEFAULT_LONG_CONTEXT_DEPTHS: Tuple[int, ...] = (8192, 32768, 65536, 131072)
LONG_CONTEXT_MIN_PROMPT_RATIO: float = 0.65

# ---------------------------------------------------------------------------
# All 11 model-family presets (real model-card T > 0 sampling + rollbacks)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SamplingPreset:
    temperature: float
    top_p: float
    top_k: int
    min_p: float = 0.0


@dataclass(frozen=True)
class FamilyPreset:
    name: str
    display_name: str
    sampling: SamplingPreset
    supports_thinking: bool
    supports_tp2: bool
    supports_batch: bool
    default_drafter_kind: str
    default_spec_flags: Tuple[str, ...]
    serial_rollback_flags: Tuple[str, ...]
    serial_rollback_env: Mapping[str, str]
    keep_drafter_in_serial: bool
    no_graph_flags: Tuple[str, ...]
    no_graph_env: Mapping[str, str]
    graph_unset_env: Tuple[str, ...] = ("XE_NO_GRAPH", "XE_MUSE_NO_GRAPH", "XE_DFLASH_NO_GRAPH")


FAMILY_PRESETS: Dict[str, FamilyPreset] = {
    "muse": FamilyPreset(
        name="muse",
        display_name="Meta Muse Glimmer 1.5",
        sampling=SamplingPreset(temperature=1.0, top_p=0.95, top_k=64, min_p=0.0),
        supports_thinking=True,
        supports_tp2=True,
        supports_batch=True,
        default_drafter_kind="dflash",
        default_spec_flags=("--dflash-k", "15"),
        serial_rollback_flags=(),
        serial_rollback_env={"XE_MUSE_DFLASH_SERIAL": "1"},
        keep_drafter_in_serial=True,
        no_graph_flags=("--no-graph",),
        no_graph_env={"XE_MUSE_NO_GRAPH": "1", "XE_NO_GRAPH": "1"},
    ),
    "qwen4": FamilyPreset(
        name="qwen4",
        display_name="Qwen4 (35B-A3B / Dense)",
        sampling=SamplingPreset(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0),
        supports_thinking=True,
        supports_tp2=True,
        supports_batch=True,
        default_drafter_kind="mtp",
        default_spec_flags=("--mtp-k", "3"),
        serial_rollback_flags=("--mtp-k", "0", "--no-mtp"),
        serial_rollback_env={"XE_NO_MTP": "1"},
        keep_drafter_in_serial=False,
        no_graph_flags=("--no-graph",),
        no_graph_env={"XE_NO_GRAPH": "1", "XE_DFLASH_NO_GRAPH": "1"},
    ),
    "nemochonk": FamilyPreset(
        name="nemochonk",
        display_name="Mistral 5 / NemoChonk (Nano 95B / Flash 422B)",
        sampling=SamplingPreset(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005),
        supports_thinking=True,
        supports_tp2=True,
        supports_batch=True,
        default_drafter_kind="mtp",
        default_spec_flags=("--mtp-k", "3"),
        serial_rollback_flags=("--mtp-k", "0", "--no-mtp"),
        serial_rollback_env={"XE_NO_MTP": "1"},
        keep_drafter_in_serial=False,
        no_graph_flags=("--no-graph",),
        no_graph_env={"XE_NO_GRAPH": "1", "XE_DFLASH_NO_GRAPH": "1"},
    ),
    "lfm3": FamilyPreset(
        name="lfm3",
        display_name="LiquidAI LFM3",
        sampling=SamplingPreset(temperature=0.1, top_p=0.95, top_k=50, min_p=0.0),
        supports_thinking=False,
        supports_tp2=False,
        supports_batch=False,
        default_drafter_kind="dflash",
        default_spec_flags=("--dflash-k", "15"),
        serial_rollback_flags=(),
        serial_rollback_env={},
        keep_drafter_in_serial=False,
        no_graph_flags=("--no-graph",),
        no_graph_env={"XE_NO_GRAPH": "1", "XE_DFLASH_NO_GRAPH": "1"},
    ),
    "gemma4": FamilyPreset(
        name="gemma4",
        display_name="Gemma-4 (E2B / E4B / 12B / 26B-A4B / 31B)",
        sampling=SamplingPreset(temperature=1.0, top_p=0.95, top_k=64, min_p=0.0),
        supports_thinking=True,
        supports_tp2=False,
        supports_batch=True,
        default_drafter_kind="dflash",
        default_spec_flags=("--dflash-k", "4"),
        serial_rollback_flags=("--mtp-k", "0"),
        serial_rollback_env={},
        keep_drafter_in_serial=False,
        no_graph_flags=("--no-graph",),
        no_graph_env={"XE_NO_GRAPH": "1", "XE_DFLASH_NO_GRAPH": "1"},
    ),
    "qwen38": FamilyPreset(
        name="qwen38",
        display_name="Qwen3.5 / Qwen3.8 Hybrid (27B / 180B)",
        sampling=SamplingPreset(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0),
        supports_thinking=True,
        supports_tp2=True,
        supports_batch=True,
        default_drafter_kind="mtp",
        default_spec_flags=("--mtp-k", "3"),
        serial_rollback_flags=("--mtp-k", "0", "--no-mtp"),
        serial_rollback_env={"XE_NO_MTP": "1"},
        keep_drafter_in_serial=False,
        no_graph_flags=("--no-graph",),
        no_graph_env={"XE_NO_GRAPH": "1", "XE_DFLASH_NO_GRAPH": "1"},
    ),
    "dsv41": FamilyPreset(
        name="dsv41",
        display_name="DeepSeek-V4.1-Flash (748B / 763B)",
        sampling=SamplingPreset(temperature=1.0, top_p=0.95, top_k=0, min_p=0.0),
        supports_thinking=True,
        supports_tp2=False,
        supports_batch=True,
        default_drafter_kind="dspark",
        default_spec_flags=("--dspark", "5"),
        serial_rollback_flags=("--dspark", "0"),
        serial_rollback_env={},
        keep_drafter_in_serial=False,
        no_graph_flags=("--no-graph",),
        no_graph_env={"XE_NO_GRAPH": "1"},
    ),
    "glm53": FamilyPreset(
        name="glm53",
        display_name="Z.AI GLM-5.3-Flash (318B)",
        sampling=SamplingPreset(temperature=1.0, top_p=0.95, top_k=0, min_p=0.0),
        supports_thinking=True,
        supports_tp2=False,
        supports_batch=False,
        default_drafter_kind="mtp",
        default_spec_flags=("--mtp-k", "2"),
        serial_rollback_flags=("--mtp-k", "0", "--no-mtp"),
        serial_rollback_env={"XE_NO_MTP": "1", "XE_GLM5_SOLOSPEC": "0"},
        keep_drafter_in_serial=False,
        no_graph_flags=("--no-graph",),
        no_graph_env={"XE_NO_GRAPH": "1"},
    ),
    "nemotronh": FamilyPreset(
        name="nemotronh",
        display_name="NemotronH / Cascade-3 (30B-A3B)",
        sampling=SamplingPreset(temperature=1.0, top_p=0.95, top_k=0, min_p=0.0),
        supports_thinking=True,
        supports_tp2=False,
        supports_batch=True,
        default_drafter_kind="dflash",
        default_spec_flags=("--dflash-k", "7"),
        serial_rollback_flags=(),
        serial_rollback_env={},
        keep_drafter_in_serial=False,
        no_graph_flags=("--no-graph",),
        no_graph_env={"XE_NO_GRAPH": "1", "XE_DFLASH_NO_GRAPH": "1"},
    ),
    "llama": FamilyPreset(
        name="llama",
        display_name="Llama 3.x / Dense",
        sampling=SamplingPreset(temperature=0.6, top_p=0.9, top_k=0, min_p=0.0),
        supports_thinking=False,
        supports_tp2=True,
        supports_batch=True,
        default_drafter_kind="suffix",
        default_spec_flags=("--suffix-draft", "7"),
        serial_rollback_flags=(),
        serial_rollback_env={},
        keep_drafter_in_serial=False,
        no_graph_flags=("--no-graph",),
        no_graph_env={"XE_NO_GRAPH": "1"},
    ),
    "hy41": FamilyPreset(
        name="hy41",
        display_name="HY-4.1 / Inkling-2 (DFly / DSpark)",
        sampling=SamplingPreset(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0),
        supports_thinking=True,
        supports_tp2=True,
        supports_batch=True,
        default_drafter_kind="dfly",
        default_spec_flags=(),
        serial_rollback_flags=(),
        serial_rollback_env={"XE_HY41_NO_DFLY": "1"},
        keep_drafter_in_serial=True,
        no_graph_flags=("--no-graph",),
        no_graph_env={"XE_NO_GRAPH": "1"},
    ),
}

EXPECTED_FAMILIES: Tuple[str, ...] = (
    "muse",
    "qwen4",
    "nemochonk",
    "lfm3",
    "gemma4",
    "qwen38",
    "dsv41",
    "glm53",
    "nemotronh",
    "llama",
    "hy41",
)

# ---------------------------------------------------------------------------
# 20-case adversarial prompt bank (9 greedy + 11 real T > 0 sampled)
# ---------------------------------------------------------------------------


def make_tile_boundary_padding(target_mod16: int, repeat_blocks: int = 3) -> str:
    """Build deterministic prefix padding to shift prompt_tokens across pos0 % 16 boundaries.

    Different tokenizers tokenize short ASCII words into ~1 token each, so combining
    a fixed block header with `target_mod16` single-word markers reliably distributes
    prompts across non-16-aligned KV tile offsets (1, 7, 15, 0) to force speculative
    tree and split-KV partition crossings during decode and verification.
    """
    mod = target_mod16 % 16
    markers = (
        "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
        "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
    )
    base_chunks = [
        f"tile_ctx_{i:02d}: verify partition boundary invariance across split kv blocks."
        for i in range(repeat_blocks)
    ]
    tail = " ".join(markers[:mod]) if mod > 0 else "aligned"
    return f"[BOUNDARY_OFFSET_MOD16={mod}] " + " ".join(base_chunks) + f" [{tail}]\n\n"


@dataclass(frozen=True)
class ParityCase:
    case_id: str
    mode: str  # "greedy" | "sampled"
    seed: int
    max_tokens: int
    category: str
    prompt: str
    tile_offset_target: Optional[int] = None
    target_context_tokens: Optional[int] = None


ADVERSARIAL_PROMPT_BANK: Tuple[ParityCase, ...] = (
    # --- 9 Greedy (T=0) long-horizon & tile-boundary tie-break cases ---
    ParityCase(
        case_id="g01_cpp20_mpmc_ring",
        mode="greedy",
        seed=42,
        max_tokens=192,
        category="danmoreng_long_horizon",
        prompt=(
            "Design a clean, production-grade C++20 bounded MPMC ring buffer with "
            "wait-free enqueue/dequeue fast paths, cache-line padding to avoid false "
            "sharing, and clear memory ordering rationale. Show the header and explain "
            "each atomic ordering choice concisely."
        ),
    ),
    ParityCase(
        case_id="g02_rust_lru_cache",
        mode="greedy",
        seed=42,
        max_tokens=192,
        category="danmoreng_long_horizon",
        prompt=(
            "Implement an O(1) LRU cache in safe Rust with `get`, `put`, and `remove` "
            "backed by an index arena (`Vec<Node>`) and a `HashMap`. Include three "
            "concise unit tests covering eviction order and update-in-place."
        ),
    ),
    ParityCase(
        case_id="g03_python_csv_stream",
        mode="greedy",
        seed=42,
        max_tokens=160,
        category="danmoreng_long_horizon",
        prompt=(
            "Write a Python generator function that streams a CSV file line-by-line "
            "and yields rows as dictionaries with strict RFC 4180 handling of quoted "
            "commas, escaped double quotes, and embedded newlines. Include type hints "
            "and list four edge cases."
        ),
    ),
    ParityCase(
        case_id="g04_ts_expr_parser",
        mode="greedy",
        seed=42,
        max_tokens=224,
        category="danmoreng_long_horizon",
        prompt=(
            "Write a TypeScript recursive-descent expression parser supporting +, -, *, /, "
            "unary negation, parentheses, boolean comparisons, and structured AST nodes "
            "with source spans. Show the tokenizer, parser class, and an evaluation helper."
        ),
    ),
    ParityCase(
        case_id="g05_btree_worked",
        mode="greedy",
        seed=42,
        max_tokens=160,
        category="danmoreng_long_horizon",
        prompt=(
            "Explain how a B-tree differs from a binary search tree, then walk through "
            "inserting the keys 5, 8, 12, 3, 1, 9, 15 in order into an order-3 B-tree, "
            "showing each node split explicitly."
        ),
    ),
    ParityCase(
        case_id="g06_sql_query_planner",
        mode="greedy",
        seed=42,
        max_tokens=192,
        category="danmoreng_long_horizon",
        prompt=(
            "Explain how a cost-based SQL query planner chooses between nested-loop join, "
            "hash join, and sort-merge join for a 3-table join (orders, lineitems, customers). "
            "Include cardinality estimation formulas and show the chosen physical plan."
        ),
    ),
    ParityCase(
        case_id="g07_bash_backup",
        mode="greedy",
        seed=42,
        max_tokens=160,
        category="danmoreng_long_horizon",
        prompt=(
            "Write a robust bash backup script that archives a target directory to a "
            "UTC-timestamped tar.gz, verifies the archive checksum, retains only the "
            "last 7 backups, and prints a one-line summary. Explain each safeguard."
        ),
    ),
    ParityCase(
        case_id="g08_tile_off1_primes",
        mode="greedy",
        seed=42,
        max_tokens=160,
        category="tile_boundary_stress",
        tile_offset_target=1,
        prompt=(
            make_tile_boundary_padding(1, repeat_blocks=3)
            + "List the first 60 prime numbers in a clean 6-column table, then write "
            "a Python deterministic Miller-Rabin or trial-division primality check "
            "and state its time complexity in two sentences."
        ),
    ),
    ParityCase(
        case_id="g09_tile_off7_gc",
        mode="greedy",
        seed=42,
        max_tokens=160,
        category="tile_boundary_stress",
        tile_offset_target=7,
        prompt=(
            make_tile_boundary_padding(7, repeat_blocks=3)
            + "Compare reference counting and tracing garbage collection across pause "
            "latency, throughput, cycle handling, and memory overhead. Give two concrete "
            "advantages and disadvantages of each and name one runtime per strategy."
        ),
    ),
    # --- 11 Real Model-Card T > 0 Coupled-Sampling Cases (4 distinct seeds) ---
    ParityCase(
        case_id="s01_ts_parser_seed42",
        mode="sampled",
        seed=42,
        max_tokens=256,
        category="danmoreng_long_horizon",
        prompt=(
            "Implement a strict TypeScript Pratt parser for a typed configuration "
            "language supporting numbers, strings, arrays, object literals, ternary "
            "expressions, and member access. Emit typed AST nodes and diagnostic errors "
            "with line and column offsets."
        ),
    ),
    ParityCase(
        case_id="s02_cpp20_mpmc_seed43",
        mode="sampled",
        seed=43,
        max_tokens=224,
        category="danmoreng_long_horizon",
        prompt=(
            "Write a C++20 bounded MPMC ring buffer using Vyukov per-slot sequence "
            "counters, aligned to `std::hardware_destructive_interference_size`. "
            "Explain why `memory_order_acquire` and `memory_order_release` suffice "
            "without `memory_order_seq_cst`."
        ),
    ),
    ParityCase(
        case_id="s03_rust_lru_seed137",
        mode="sampled",
        seed=137,
        max_tokens=192,
        category="danmoreng_long_horizon",
        prompt=(
            "Write a generic Rust `LruCache<K, V>` with `capacity`, `get`, `put`, and "
            "`peek` in O(1) using an intrusive doubly-linked list stored inside a `Vec`. "
            "Avoid `unsafe` and add a short test proving LRU eviction."
        ),
    ),
    ParityCase(
        case_id="s04_py_csv_seed2026",
        mode="sampled",
        seed=2026,
        max_tokens=192,
        category="danmoreng_long_horizon",
        prompt=(
            "Build a streaming Python CSV parser class that reads chunks from a binary "
            "file object, handles UTF-8 BOM, quoted multiline cells, and custom delimiters, "
            "and yields typed dict records without loading the file into memory."
        ),
    ),
    ParityCase(
        case_id="s05_sql_planner_seed42",
        mode="sampled",
        seed=42,
        max_tokens=192,
        category="danmoreng_long_horizon",
        prompt=(
            "Describe how a relational SQL optimizer rewrites correlated EXISTS "
            "subqueries into hash semi-joins, pushes predicates below joins, and "
            "detects skew when building the hash table. Include a worked SQL example."
        ),
    ),
    ParityCase(
        case_id="s06_btree_split_seed43",
        mode="sampled",
        seed=43,
        max_tokens=160,
        category="danmoreng_long_horizon",
        prompt=(
            "Compare B-trees and B+trees for on-disk range scans and point lookups. "
            "Trace inserting keys 10, 20, 5, 6, 12, 30, 7, 17 into an order-4 B+tree "
            "and show the leaf sibling links after each split."
        ),
    ),
    ParityCase(
        case_id="s07_bash_backup_seed137",
        mode="sampled",
        seed=137,
        max_tokens=160,
        category="danmoreng_long_horizon",
        prompt=(
            "Write a POSIX-friendly bash script using `set -euo pipefail` and `flock` "
            "to create timestamped tar.gz backups, write a SHA-256 manifest, prune all "
            "but the newest 7 archives safely, and support a `--dry-run` mode."
        ),
    ),
    ParityCase(
        case_id="s08_primes_sieve_seed2026",
        mode="sampled",
        seed=2026,
        max_tokens=128,
        category="danmoreng_long_horizon",
        prompt=(
            "List the first 50 prime numbers and implement a segmented Sieve of "
            "Eratosthenes in Python that finds all primes up to N in O(sqrt(N)) "
            "working memory. Explain the cache-locality advantage concisely."
        ),
    ),
    ParityCase(
        case_id="s09_tile_off0_gc_seed42",
        mode="sampled",
        seed=42,
        max_tokens=160,
        category="tile_boundary_stress",
        tile_offset_target=0,
        prompt=(
            make_tile_boundary_padding(0, repeat_blocks=4)
            + "Explain generational write barriers, remembered sets, and tri-color "
            "incremental marking vs deferred reference counting with cycle collection. "
            "Summarize trade-offs in a compact comparison table."
        ),
    ),
    ParityCase(
        case_id="s10_tile_off15_ring_seed43",
        mode="sampled",
        seed=43,
        max_tokens=224,
        category="tile_boundary_stress",
        tile_offset_target=15,
        prompt=(
            make_tile_boundary_padding(15, repeat_blocks=4)
            + "Design a lock-free SPSC-to-MPMC queue upgrade in C++20: show the state "
            "transitions of a single slot across wrap-around epochs and explain how "
            "to prevent ABA hazards and false sharing under high contention."
        ),
    ),
    ParityCase(
        case_id="s11_tile_off7_ts_seed137",
        mode="sampled",
        seed=137,
        max_tokens=256,
        category="tile_boundary_stress",
        tile_offset_target=7,
        prompt=(
            make_tile_boundary_padding(7, repeat_blocks=4)
            + "Write a TypeScript parser and evaluator for SQL WHERE clauses supporting "
            "AND, OR, NOT, IN (...), BETWEEN, and parameterized placeholders ($1, $2). "
            "Include AST interfaces, operator precedence rules, and two test cases."
        ),
    ),
)

QUICK_CASE_IDS: Tuple[str, ...] = (
    "g01_cpp20_mpmc_ring",
    "g04_ts_expr_parser",
    "g08_tile_off1_primes",
    "g09_tile_off7_gc",
    "s01_ts_parser_seed42",
    "s04_py_csv_seed2026",
    "s09_tile_off0_gc_seed42",
    "s10_tile_off15_ring_seed43",
)


def parse_context_depths(depths_arg: str) -> List[int]:
    """Parse comma-separated long-context token depths (each >= 1024)."""
    raw = [d.strip() for d in depths_arg.split(",") if d.strip()]
    if not raw:
        raise ValueError("--context-depths must not be empty")
    depths: List[int] = []
    for item in raw:
        val = int(item)
        if val < 1024:
            raise ValueError(f"context depth must be >= 1024 tokens (got {val})")
        if val not in depths:
            depths.append(val)
    return sorted(depths)


def make_long_context_prompt(
    target_tokens: int,
    case_tag: str,
    tile_mod16: int,
    tail_question: str,
) -> str:
    """Build deterministic, non-repetitive filler near `target_tokens` with an embedded needle.

    Each record carries a unique index and derived key/value payload so prefix caching and
    suffix drafting cannot shortcut long-context attention or sparse-indexer paths.
    The filler uses ~4 chars/token (conservative word-rich prose/records) and places a
    unique passkey token at 50% depth so retrieval drift diverges immediately.
    """
    needle_key = f"PK_{case_tag}_{target_tokens}"
    needle_val = f"{((target_tokens * 2654435761) ^ (tile_mod16 * 40503)) & 0xFFFFFFFF:08x}"
    header = make_tile_boundary_padding(tile_mod16, repeat_blocks=2)
    tail = (
        f"\n\n[END_OF_ARCHIVE target_tokens={target_tokens} tag={case_tag}]\n"
        f"1. Report the exact value recorded for `{needle_key}`.\n"
        f"2. {tail_question}\n"
    )
    # Approximate token budget using ~3.8 chars per token for alphanumeric records.
    target_chars = int(target_tokens * 3.8)
    budget = max(512, target_chars - len(header) - len(tail))
    blocks: List[str] = []
    total_chars = 0
    idx = 0
    needle_inserted = False
    while total_chars < budget:
        if not needle_inserted and total_chars >= budget // 2:
            line = f"RECORD {idx:06d} | audit_key={needle_key} | audit_value={needle_val} | status=verified\n"
            needle_inserted = True
        else:
            h = ((idx + 1) * 2654435761 + target_tokens + tile_mod16 * 97) & 0xFFFFFFFF
            svc = ("kv_pool", "router", "indexer", "scheduler", "sampler", "vision", "dma", "graph")[idx % 8]
            op = ("flush", "route", "score", "admit", "merge", "split", "probe", "drain")[(idx // 3) % 8]
            line = (
                f"REC {idx:06d} svc={svc} op={op} seq={h % 99991:05d} "
                f"lat_us={(h >> 8) % 4099:04d} tag=x{(h >> 16):04x} "
                f"note=entry_{idx}_at_depth_{target_tokens}\n"
            )
        blocks.append(line)
        total_chars += len(line)
        idx += 1
    if not needle_inserted:
        blocks.append(f"RECORD {idx:06d} | audit_key={needle_key} | audit_value={needle_val} | status=verified\n")
    return header + "".join(blocks) + tail


def build_long_context_cases(
    depths: Sequence[int] = DEFAULT_LONG_CONTEXT_DEPTHS,
    max_tokens_override: Optional[int] = None,
) -> List[ParityCase]:
    """Generate 1 greedy + 1 real T>0 sampled parity case per context depth."""
    offsets = (1, 7, 15, 0)
    tail_questions = (
        "Summarize the two most frequent operations and write a brief tie-breaking pseudocode rule.",
        "Explain how a split-KV attention kernel keeps reduction order invariant across non-aligned block tails.",
        "Compare prefix-cache key validation against sparse-indexer depth gating in three concise bullets.",
        "State three invariants required to preserve bit-exact output between M=1 decode and M>1 verify.",
    )
    out_tok = 192 if max_tokens_override is None else max_tokens_override
    if out_tok < 16:
        raise ValueError(f"--max-tokens must be >= 16 (got {out_tok})")
    cases: List[ParityCase] = []
    for i, d in enumerate(depths):
        if d < 1024:
            raise ValueError(f"context depth must be >= 1024 tokens (got {d})")
        label = f"{d // 1024}k" if d % 1024 == 0 else f"{d}"
        mod_g = offsets[i % len(offsets)]
        mod_s = offsets[(i + 1) % len(offsets)]
        seed_s = SAMPLE_SEEDS[i % len(SAMPLE_SEEDS)]
        q_g = tail_questions[i % len(tail_questions)]
        q_s = tail_questions[(i + 1) % len(tail_questions)]
        cases.append(
            ParityCase(
                case_id=f"lc_{label}_greedy_off{mod_g}",
                mode="greedy",
                seed=42,
                max_tokens=out_tok,
                category="long_context_depth_ladder",
                prompt=make_long_context_prompt(d, f"g_{label}", mod_g, q_g),
                tile_offset_target=mod_g,
                target_context_tokens=d,
            )
        )
        cases.append(
            ParityCase(
                case_id=f"lc_{label}_sampled_s{seed_s}_off{mod_s}",
                mode="sampled",
                seed=seed_s,
                max_tokens=out_tok,
                category="long_context_depth_ladder",
                prompt=make_long_context_prompt(d, f"s_{label}", mod_s, q_s),
                tile_offset_target=mod_s,
                target_context_tokens=d,
            )
        )
    return cases


def select_cases(
    quick: bool = False,
    max_tokens_override: Optional[int] = None,
    long_context: bool = False,
    context_depths: Optional[Sequence[int]] = None,
) -> List[ParityCase]:
    if long_context:
        return build_long_context_cases(
            depths=tuple(context_depths) if context_depths is not None else DEFAULT_LONG_CONTEXT_DEPTHS,
            max_tokens_override=max_tokens_override,
        )
    if quick:
        by_id = {c.case_id: c for c in ADVERSARIAL_PROMPT_BANK}
        cases = [by_id[cid] for cid in QUICK_CASE_IDS]
    else:
        cases = list(ADVERSARIAL_PROMPT_BANK)
    if max_tokens_override is not None:
        if max_tokens_override < 16:
            raise ValueError(f"--max-tokens must be >= 16 (got {max_tokens_override})")
        cases = [dataclasses.replace(c, max_tokens=max_tokens_override) for c in cases]
    return cases


def resolve_thinking_modes(preset: FamilyPreset, thinking_arg: str) -> List[bool]:
    mode = thinking_arg.strip().lower()
    if mode not in ("both", "on", "off"):
        raise ValueError(f"invalid --thinking value {thinking_arg!r}; expected both, on, or off")
    if not preset.supports_thinking:
        if mode == "on":
            raise ValueError(
                f"family '{preset.name}' ({preset.display_name}) does not support thinking mode"
            )
        return [False]
    if mode == "both":
        return [False, True]
    return [mode == "on"]


# ---------------------------------------------------------------------------
# Strict 5-field anti-vacuous-pass comparison
# ---------------------------------------------------------------------------


@dataclass
class CompletionRecord:
    reasoning_content: str
    content: str
    completion_tokens: int
    finish_reason: str
    cached_tokens: int
    prompt_tokens: int = 0
    elapsed_ms: float = 0.0
    http_status: int = 200
    error: Optional[str] = None


@dataclass
class ComparisonResult:
    case_id: str
    axis: str
    mode: str
    seed: int
    thinking: bool
    max_tokens: int
    tile_offset_target: Optional[int]
    passed: bool
    failure_reasons: List[str]
    reasoning_diff: Optional[Dict[str, Any]]
    content_diff: Optional[Dict[str, Any]]
    ref: CompletionRecord
    cand: CompletionRecord
    target_context_tokens: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "axis": self.axis,
            "mode": self.mode,
            "seed": self.seed,
            "thinking": self.thinking,
            "max_tokens": self.max_tokens,
            "tile_offset_target": self.tile_offset_target,
            "target_context_tokens": self.target_context_tokens,
            "passed": self.passed,
            "failure_reasons": list(self.failure_reasons),
            "reasoning_diff": self.reasoning_diff,
            "content_diff": self.content_diff,
            "prompt_tokens_ref": self.ref.prompt_tokens,
            "prompt_tokens_cand": self.cand.prompt_tokens,
            "prompt_tokens_mod16": (self.ref.prompt_tokens % 16) if self.ref.prompt_tokens > 0 else None,
            "ref": dataclasses.asdict(self.ref),
            "cand": dataclasses.asdict(self.cand),
        }


def first_diff_snippet(ref_text: str, cand_text: str, radius: int = 20) -> Optional[Dict[str, Any]]:
    """Return exact 0-based first diverging char index and 40-char surrounding snippets."""
    if ref_text == cand_text:
        return None
    n = min(len(ref_text), len(cand_text))
    idx = n
    for i in range(n):
        if ref_text[i] != cand_text[i]:
            idx = i
            break
    lo = max(0, idx - radius)
    hi = idx + radius
    return {
        "index": idx,
        "ref_len": len(ref_text),
        "cand_len": len(cand_text),
        "ref_snippet": ref_text[lo:hi],
        "cand_snippet": cand_text[lo:hi],
    }


def parse_chat_completion(
    http_status: int,
    body: Any,
    headers: Optional[Mapping[str, str]] = None,
    elapsed_ms: float = 0.0,
) -> CompletionRecord:
    """Extract the 5 strict parity fields from an OpenAI `/v1/chat/completions` response.

    Never concatenates `reasoning_content` and `content`.
    """
    hdrs = {k.lower(): v for k, v in (headers or {}).items()}
    if http_status != 200 or not isinstance(body, dict):
        err = f"HTTP {http_status}"
        if isinstance(body, dict) and "error" in body:
            err += f": {body['error']}"
        elif isinstance(body, str) and body:
            err += f": {body[:200]}"
        return CompletionRecord(
            reasoning_content="",
            content="",
            completion_tokens=0,
            finish_reason="",
            cached_tokens=0,
            prompt_tokens=0,
            elapsed_ms=elapsed_ms,
            http_status=http_status,
            error=err,
        )

    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return CompletionRecord(
            reasoning_content="",
            content="",
            completion_tokens=0,
            finish_reason="",
            cached_tokens=0,
            prompt_tokens=0,
            elapsed_ms=elapsed_ms,
            http_status=http_status,
            error="missing choices[0] in response",
        )

    c0 = choices[0]
    msg = c0.get("message") if isinstance(c0.get("message"), dict) else {}
    raw_reasoning = msg.get("reasoning_content")
    raw_content = msg.get("content")
    reasoning_content = raw_reasoning if isinstance(raw_reasoning, str) else ""
    content = raw_content if isinstance(raw_content, str) else ""
    finish_reason = c0.get("finish_reason") if isinstance(c0.get("finish_reason"), str) else ""

    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    completion_tokens = int(usage.get("completion_tokens") or 0)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)

    cached_vals: List[int] = [0]
    ptd = usage.get("prompt_tokens_details")
    if isinstance(ptd, dict) and ptd.get("cached_tokens") is not None:
        cached_vals.append(int(ptd["cached_tokens"]))
    if usage.get("cached_tokens") is not None:
        cached_vals.append(int(usage["cached_tokens"]))
    if "x-xe-cache-matched" in hdrs:
        try:
            cached_vals.append(int(hdrs["x-xe-cache-matched"]))
        except ValueError:
            pass
    cached_tokens = max(cached_vals)

    return CompletionRecord(
        reasoning_content=reasoning_content,
        content=content,
        completion_tokens=completion_tokens,
        finish_reason=finish_reason,
        cached_tokens=cached_tokens,
        prompt_tokens=prompt_tokens,
        elapsed_ms=elapsed_ms,
        http_status=http_status,
        error=None,
    )


def compare_completions(
    case: ParityCase,
    axis: str,
    thinking: bool,
    ref: CompletionRecord,
    cand: CompletionRecord,
    *,
    expect_cold: bool = True,
) -> ComparisonResult:
    """Strict 5-field anti-vacuous-pass comparison between reference and candidate."""
    reasons: List[str] = []

    if ref.http_status != 200 or ref.error:
        reasons.append(f"ref_error({ref.error or f'HTTP {ref.http_status}'})")
    if cand.http_status != 200 or cand.error:
        reasons.append(f"cand_error({cand.error or f'HTTP {cand.http_status}'})")

    # Anti-vacuous-pass: empty outputs or zero tokens ALWAYS fail.
    if ref.completion_tokens <= 0:
        reasons.append(f"ref_vacuous_completion_tokens({ref.completion_tokens})")
    if cand.completion_tokens <= 0:
        reasons.append(f"cand_vacuous_completion_tokens({cand.completion_tokens})")
    if ref.reasoning_content == "" and ref.content == "":
        reasons.append("ref_vacuous_empty_output")
    if cand.reasoning_content == "" and cand.content == "":
        reasons.append("cand_vacuous_empty_output")

    # Anti-vacuous long-context depth verification.
    if case.target_context_tokens is not None:
        min_prompt = int(case.target_context_tokens * LONG_CONTEXT_MIN_PROMPT_RATIO)
        if ref.prompt_tokens < min_prompt or cand.prompt_tokens < min_prompt:
            reasons.append(
                f"vacuous_shallow_context(target={case.target_context_tokens},min={min_prompt},"
                f"ref={ref.prompt_tokens},cand={cand.prompt_tokens})"
            )
        if ref.prompt_tokens != cand.prompt_tokens:
            reasons.append(
                f"prompt_tokens_mismatch(ref={ref.prompt_tokens},cand={cand.prompt_tokens})"
            )

    # Cold-cache verification.
    if expect_cold:
        if ref.cached_tokens != 0:
            reasons.append(f"ref_cold_cache_leak(cached_tokens={ref.cached_tokens})")
        if cand.cached_tokens != 0:
            reasons.append(f"cand_cold_cache_leak(cached_tokens={cand.cached_tokens})")

    # Separate field diffs (never concatenate reasoning_content + content).
    reasoning_diff = first_diff_snippet(ref.reasoning_content, cand.reasoning_content)
    if reasoning_diff is not None:
        reasons.append(f"reasoning_content_diff@char_{reasoning_diff['index']}")

    content_diff = first_diff_snippet(ref.content, cand.content)
    if content_diff is not None:
        reasons.append(f"content_diff@char_{content_diff['index']}")

    if ref.completion_tokens != cand.completion_tokens:
        reasons.append(
            f"completion_tokens_mismatch(ref={ref.completion_tokens},cand={cand.completion_tokens})"
        )

    if ref.finish_reason != cand.finish_reason:
        reasons.append(
            f"finish_reason_mismatch(ref={ref.finish_reason!r},cand={cand.finish_reason!r})"
        )

    return ComparisonResult(
        case_id=case.case_id,
        axis=axis,
        mode=case.mode,
        seed=case.seed,
        thinking=thinking,
        max_tokens=case.max_tokens,
        tile_offset_target=case.tile_offset_target,
        passed=len(reasons) == 0,
        failure_reasons=reasons,
        reasoning_diff=reasoning_diff,
        content_diff=content_diff,
        ref=ref,
        cand=cand,
        target_context_tokens=case.target_context_tokens,
    )


# ---------------------------------------------------------------------------
# Request payload construction
# ---------------------------------------------------------------------------


def build_chat_payload(
    case: ParityCase,
    preset: FamilyPreset,
    thinking: bool,
    model_name: str = "xe-serve",
    sampling_override: Optional[SamplingPreset] = None,
) -> Dict[str, Any]:
    sp = sampling_override or preset.sampling
    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": [{"role": "user", "content": case.prompt}],
        "max_tokens": case.max_tokens,
        "seed": case.seed,
        "stream": False,
    }
    if case.mode == "greedy":
        payload["temperature"] = 0.0
        payload["top_p"] = 1.0
        payload["top_k"] = 0
    else:
        payload["temperature"] = sp.temperature
        payload["top_p"] = sp.top_p
        payload["top_k"] = sp.top_k
        if sp.min_p > 0.0:
            payload["min_p"] = sp.min_p

    if preset.supports_thinking:
        payload["enable_thinking"] = bool(thinking)
        payload["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}
        if not thinking:
            payload["reasoning_effort"] = "off"
    return payload


# ---------------------------------------------------------------------------
# Server command & environment builder for all 4 parity axes
# ---------------------------------------------------------------------------


@dataclass
class ServerSpec:
    arm_label: str
    cmd: List[str]
    env_set: Dict[str, str] = field(default_factory=dict)
    env_unset: Tuple[str, ...] = ()
    concurrency: int = 1
    port: int = 0


@dataclass
class HarnessConfig:
    family: str
    model: str
    binary: str = DEFAULT_BINARY
    kernels: str = DEFAULT_KERNELS
    base_binary: str = ""
    base_kernels: str = ""
    tp: int = 1
    device: int = 0
    devices: str = ""
    max_seq: int = 8192
    kv_quant: str = ""
    kv_dtype: str = ""
    prefill_chunk: int = 0
    no_vision: bool = True
    dflash: str = ""
    dflash_k: Optional[int] = None
    dflash2: str = ""
    mtp_k: Optional[int] = None
    mtp_model: str = ""
    mtp_weights: str = ""
    dspark: Optional[int] = None
    suffix_draft: Optional[int] = None
    batch_size: int = 4
    batch_with_spec: bool = False
    extra_args: Tuple[str, ...] = ()
    ref_extra_args: Tuple[str, ...] = ()
    cand_extra_args: Tuple[str, ...] = ()
    extra_env: Mapping[str, str] = field(default_factory=dict)
    ref_env: Mapping[str, str] = field(default_factory=dict)
    cand_env: Mapping[str, str] = field(default_factory=dict)


def _spec_flags_for_cfg(preset: FamilyPreset, cfg: HarnessConfig, *, require_spec: bool = False) -> List[str]:
    flags: List[str] = []
    explicit = False
    if cfg.dflash:
        flags += ["--dflash", cfg.dflash]
        explicit = True
    if cfg.dflash_k is not None:
        if not cfg.dflash and preset.name != "muse":
            raise ValueError("--dflash-k requires --dflash <drafter_dir>")
        if not cfg.dflash and preset.name == "muse":
            flags.append("--dflash")
        flags += ["--dflash-k", str(cfg.dflash_k)]
        explicit = True
    if cfg.dflash2:
        flags += ["--dflash2", cfg.dflash2]
        explicit = True
    if cfg.mtp_model:
        flags += ["--mtp-model", cfg.mtp_model]
        explicit = True
    if cfg.mtp_weights:
        flags += ["--mtp-weights", cfg.mtp_weights]
        explicit = True
    if cfg.mtp_k is not None:
        flags += ["--mtp-k", str(cfg.mtp_k)]
        explicit = True
    if cfg.dspark is not None:
        flags += ["--dspark", str(cfg.dspark)]
        explicit = True
    if cfg.suffix_draft is not None:
        flags += ["--suffix-draft", str(cfg.suffix_draft)]
        explicit = True

    if not explicit:
        if preset.default_drafter_kind == "dflash":
            # xe-serve rejects bare --dflash-k without --dflash; Muse supports sibling --dflash auto-detect.
            if require_spec and preset.name == "muse":
                flags += ["--dflash", *preset.default_spec_flags]
        elif require_spec:
            flags.extend(preset.default_spec_flags)
    elif cfg.dflash and cfg.dflash_k is None and "--dflash-k" in preset.default_spec_flags:
        idx = preset.default_spec_flags.index("--dflash-k")
        if idx + 1 < len(preset.default_spec_flags):
            flags += ["--dflash-k", preset.default_spec_flags[idx + 1]]
    return flags


def _base_serve_cmd(
    binary: str,
    kernels: str,
    cfg: HarnessConfig,
    port: int,
    max_concurrent: int,
) -> List[str]:
    cmd: List[str] = [
        binary,
        "serve",
        "--model",
        cfg.model,
        "--kernels",
        kernels,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--max-seq",
        str(cfg.max_seq),
        "--max-concurrent",
        str(max_concurrent),
        "--no-prefix-cache",
        "--no-update-check",
    ]
    if cfg.tp == 2:
        cmd += ["--tp", "2"]
        if cfg.devices:
            cmd += ["--devices", cfg.devices]
    elif cfg.tp == 1:
        if cfg.devices:
            cmd += ["--devices", cfg.devices]
        else:
            cmd += ["--device", str(cfg.device)]
    else:
        raise ValueError(f"--tp must be 1 or 2 (got {cfg.tp})")

    if cfg.kv_quant:
        cmd += ["--kv-quant", cfg.kv_quant]
    if cfg.kv_dtype:
        cmd += ["--kv-dtype", cfg.kv_dtype]
    if cfg.prefill_chunk > 0:
        cmd += ["--prefill-chunk", str(cfg.prefill_chunk)]
    if cfg.no_vision:
        cmd.append("--no-vision")
    return cmd


def build_axis_server_specs(
    axis: str,
    cfg: HarnessConfig,
    ref_port: int,
    cand_port: int,
) -> Tuple[ServerSpec, ServerSpec]:
    """Construct deterministic (ref_spec, cand_spec) server launch specs for any parity axis."""
    if axis not in VALID_AXES:
        raise ValueError(f"unknown axis {axis!r}; valid axes: {', '.join(VALID_AXES)}")
    if cfg.family not in FAMILY_PRESETS:
        raise ValueError(f"unknown family {cfg.family!r}; valid: {', '.join(EXPECTED_FAMILIES)}")
    preset = FAMILY_PRESETS[cfg.family]

    spec_flags = _spec_flags_for_cfg(preset, cfg, require_spec=(axis == "spec_vs_serial" or (axis == "batch_vs_solo" and cfg.batch_with_spec)))
    rollback_keys = tuple(sorted(set(preset.serial_rollback_env.keys()) | {"XE_MUSE_DFLASH_SERIAL", "XE_HY41_NO_DFLY", "XE_NO_MTP"}))

    common_env = dict(cfg.extra_env)

    if axis == "spec_vs_serial":
        ref_cmd = _base_serve_cmd(cfg.binary, cfg.kernels, cfg, ref_port, max_concurrent=1)
        if preset.keep_drafter_in_serial:
            ref_cmd += spec_flags
        ref_cmd += list(preset.serial_rollback_flags)
        ref_cmd += list(cfg.extra_args) + list(cfg.ref_extra_args)
        ref_env = {**common_env, **preset.serial_rollback_env, **cfg.ref_env}

        cand_cmd = _base_serve_cmd(cfg.binary, cfg.kernels, cfg, cand_port, max_concurrent=1)
        cand_cmd += spec_flags
        cand_cmd += list(cfg.extra_args) + list(cfg.cand_extra_args)
        cand_env = {**common_env, **cfg.cand_env}
        return (
            ServerSpec("serial_ref", ref_cmd, env_set=ref_env, concurrency=1, port=ref_port),
            ServerSpec("spec_cand", cand_cmd, env_set=cand_env, env_unset=rollback_keys, concurrency=1, port=cand_port),
        )

    if axis == "graph_vs_eager":
        ref_cmd = _base_serve_cmd(cfg.binary, cfg.kernels, cfg, ref_port, max_concurrent=1)
        ref_cmd += spec_flags + list(preset.no_graph_flags)
        ref_cmd += list(cfg.extra_args) + list(cfg.ref_extra_args)
        ref_env = {**common_env, **preset.no_graph_env, **cfg.ref_env}

        cand_cmd = _base_serve_cmd(cfg.binary, cfg.kernels, cfg, cand_port, max_concurrent=1)
        cand_cmd += spec_flags
        cand_cmd += list(cfg.extra_args) + list(cfg.cand_extra_args)
        cand_env = {**common_env, **cfg.cand_env}
        return (
            ServerSpec("eager_ref", ref_cmd, env_set=ref_env, concurrency=1, port=ref_port),
            ServerSpec(
                "graph_cand",
                cand_cmd,
                env_set=cand_env,
                env_unset=preset.graph_unset_env,
                concurrency=1,
                port=cand_port,
            ),
        )

    if axis == "batch_vs_solo":
        if cfg.batch_size < 2:
            raise ValueError(f"--batch-size must be >= 2 for batch_vs_solo (got {cfg.batch_size})")
        ref_cmd = _base_serve_cmd(cfg.binary, cfg.kernels, cfg, ref_port, max_concurrent=1)
        cand_cmd = _base_serve_cmd(cfg.binary, cfg.kernels, cfg, cand_port, max_concurrent=cfg.batch_size)
        ref_env = dict(common_env)
        cand_env = dict(common_env)
        if cfg.batch_with_spec:
            ref_cmd += spec_flags
            cand_cmd += spec_flags
        else:
            if preset.keep_drafter_in_serial:
                ref_cmd += spec_flags
                cand_cmd += spec_flags
            ref_cmd += list(preset.serial_rollback_flags)
            cand_cmd += list(preset.serial_rollback_flags)
            ref_env.update(preset.serial_rollback_env)
            cand_env.update(preset.serial_rollback_env)
        ref_cmd += list(cfg.extra_args) + list(cfg.ref_extra_args)
        cand_cmd += list(cfg.extra_args) + list(cfg.cand_extra_args)
        ref_env.update(cfg.ref_env)
        cand_env.update(cfg.cand_env)
        return (
            ServerSpec("solo_m1_ref", ref_cmd, env_set=ref_env, concurrency=1, port=ref_port),
            ServerSpec(
                f"batch_c{cfg.batch_size}_cand",
                cand_cmd,
                env_set=cand_env,
                concurrency=cfg.batch_size,
                port=cand_port,
            ),
        )

    # axis == "base_vs_candidate"
    if not cfg.base_binary and not cfg.base_kernels:
        raise ValueError("base_vs_candidate axis requires --base-binary and/or --base-kernels")
    base_bin = cfg.base_binary or cfg.binary
    base_kdir = cfg.base_kernels or cfg.kernels

    ref_cmd = _base_serve_cmd(base_bin, base_kdir, cfg, ref_port, max_concurrent=1)
    cand_cmd = _base_serve_cmd(cfg.binary, cfg.kernels, cfg, cand_port, max_concurrent=1)
    if preset.keep_drafter_in_serial:
        ref_cmd += spec_flags
        cand_cmd += spec_flags
    ref_cmd += list(preset.serial_rollback_flags) + list(cfg.extra_args) + list(cfg.ref_extra_args)
    cand_cmd += list(preset.serial_rollback_flags) + list(cfg.extra_args) + list(cfg.cand_extra_args)
    ref_env = {**common_env, **preset.serial_rollback_env, **cfg.ref_env}
    cand_env = {**common_env, **preset.serial_rollback_env, **cfg.cand_env}
    return (
        ServerSpec("base_serial_ref", ref_cmd, env_set=ref_env, concurrency=1, port=ref_port),
        ServerSpec("cand_serial", cand_cmd, env_set=cand_env, concurrency=1, port=cand_port),
    )


# ---------------------------------------------------------------------------
# HTTP client & managed server lifecycle
# ---------------------------------------------------------------------------


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def post_chat_completion(
    base_url: str,
    payload: Dict[str, Any],
    timeout_s: float = 300.0,
) -> CompletionRecord:
    parsed = urllib.parse.urlparse(base_url.rstrip("/"))
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    path = f"{prefix}/v1/chat/completions" if not prefix.endswith("/v1") else f"{prefix}/chat/completions"
    raw = json.dumps(payload).encode("utf-8")

    t0 = time.monotonic()
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout_s)
    try:
        conn.request("POST", path, body=raw, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        body_bytes = resp.read()
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        headers = {k.lower(): v for k, v in resp.getheaders()}
        try:
            body_obj: Any = json.loads(body_bytes.decode("utf-8", errors="replace"))
        except json.JSONDecodeError:
            body_obj = body_bytes.decode("utf-8", errors="replace")
        return parse_chat_completion(resp.status, body_obj, headers=headers, elapsed_ms=elapsed_ms)
    except Exception as exc:
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        return CompletionRecord(
            reasoning_content="",
            content="",
            completion_tokens=0,
            finish_reason="",
            cached_tokens=0,
            prompt_tokens=0,
            elapsed_ms=elapsed_ms,
            http_status=0,
            error=f"transport_error: {exc}",
        )
    finally:
        conn.close()


def wait_server_health(port: int, proc: subprocess.Popen[bytes], timeout_s: float = 240.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(f"xe-serve exited early with rc={rc} while waiting for /health")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
        try:
            conn.request("GET", "/health")
            resp = conn.getresponse()
            resp.read()
            if resp.status == 200:
                return
        except OSError:
            pass
        finally:
            conn.close()
        time.sleep(0.5)
    raise TimeoutError(f"xe-serve on port {port} did not become healthy within {timeout_s:.0f}s")


def stop_server_process(proc: subprocess.Popen[bytes], timeout_s: float = 15.0) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)


def execute_arm_requests(
    base_url: str,
    work_items: Sequence[Tuple[ParityCase, bool]],
    preset: FamilyPreset,
    concurrency: int,
    timeout_s: float = 300.0,
    sampling_override: Optional[SamplingPreset] = None,
) -> Dict[Tuple[str, bool], CompletionRecord]:
    results: Dict[Tuple[str, bool], CompletionRecord] = {}
    if concurrency <= 1:
        for case, thinking in work_items:
            payload = build_chat_payload(case, preset, thinking, sampling_override=sampling_override)
            results[(case.case_id, thinking)] = post_chat_completion(base_url, payload, timeout_s=timeout_s)
        return results

    # Dispatch in concurrent waves of size `concurrency` so multi-slot M > 1 batching is exercised.
    for start in range(0, len(work_items), concurrency):
        wave = work_items[start : start + concurrency]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(wave)) as pool:
            futs = {}
            for case, thinking in wave:
                payload = build_chat_payload(case, preset, thinking, sampling_override=sampling_override)
                futs[pool.submit(post_chat_completion, base_url, payload, timeout_s)] = (case.case_id, thinking)
            for fut, key in futs.items():
                results[key] = fut.result()
    return results


def run_managed_arm(
    spec: ServerSpec,
    work_items: Sequence[Tuple[ParityCase, bool]],
    preset: FamilyPreset,
    log_path: Path,
    startup_timeout_s: float = 240.0,
    request_timeout_s: float = 300.0,
    sampling_override: Optional[SamplingPreset] = None,
) -> Dict[Tuple[str, bool], CompletionRecord]:
    env = os.environ.copy()
    for key in spec.env_unset:
        env.pop(key, None)
    env.update(spec.env_set)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "wb") as log_f:
        header = f"# cmd: {' '.join(shlex.quote(x) for x in spec.cmd)}\n".encode("utf-8")
        log_f.write(header)
        log_f.flush()
        proc = subprocess.Popen(spec.cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        try:
            wait_server_health(spec.port, proc, timeout_s=startup_timeout_s)
            base_url = f"http://127.0.0.1:{spec.port}"
            return execute_arm_requests(
                base_url,
                work_items,
                preset,
                concurrency=spec.concurrency,
                timeout_s=request_timeout_s,
                sampling_override=sampling_override,
            )
        finally:
            stop_server_process(proc)


# ---------------------------------------------------------------------------
# Summary & JSON / Markdown receipt generation
# ---------------------------------------------------------------------------


def _count_pass(items: Sequence[ComparisonResult]) -> Dict[str, int]:
    total = len(items)
    passed = sum(1 for r in items if r.passed)
    return {"passed": passed, "failed": total - passed, "total": total}


def summarize_results(results: Sequence[ComparisonResult]) -> Dict[str, Any]:
    by_axis: Dict[str, Dict[str, int]] = {}
    for axis in sorted({r.axis for r in results}):
        by_axis[axis] = _count_pass([r for r in results if r.axis == axis])

    by_depth: Dict[str, Dict[str, int]] = {}
    for depth in sorted({r.target_context_tokens for r in results if r.target_context_tokens is not None}):
        by_depth[str(depth)] = _count_pass([r for r in results if r.target_context_tokens == depth])

    out: Dict[str, Any] = {
        "all_passed": len(results) > 0 and all(r.passed for r in results),
        "total": _count_pass(results),
        "greedy": _count_pass([r for r in results if r.mode == "greedy"]),
        "sampled": _count_pass([r for r in results if r.mode == "sampled"]),
        "thinking_off": _count_pass([r for r in results if not r.thinking]),
        "thinking_on": _count_pass([r for r in results if r.thinking]),
        "per_axis": by_axis,
    }
    if by_depth:
        out["per_depth"] = by_depth
    return out


def _esc_md(text: str) -> str:
    return text.replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "\\r").replace("|", "\\|").replace("`", "'")


def render_markdown_receipt(
    meta: Mapping[str, Any],
    summary: Mapping[str, Any],
    results: Sequence[ComparisonResult],
) -> str:
    verdict = "PASS" if summary["all_passed"] else "FAIL"
    tot = summary["total"]
    g = summary["greedy"]
    s = summary["sampled"]
    t_off = summary["thinking_off"]
    t_on = summary["thinking_on"]

    lines: List[str] = [
        f"## Hardened Byte-Exact Parity Receipt — `{meta['family']}` ({verdict}: {tot['passed']}/{tot['total']})",
        "",
        f"- **Harness:** `{HARNESS_VERSION}` (`{meta['suite_mode']}` suite, {meta['case_count']} cases/thinking-mode)",
        f"- **Family:** `{meta['family']}` ({meta['display_name']}) | **TP:** `{meta['tp']}` | **Axes:** `{', '.join(meta['axes'])}`",
        f"- **Model-card T > 0 preset:** `T={meta['sampling']['temperature']}, top_p={meta['sampling']['top_p']}, top_k={meta['sampling']['top_k']}, min_p={meta['sampling']['min_p']}`",
        f"- **Thinking modes:** `{', '.join('ON' if t else 'OFF' for t in meta['thinking_modes'])}` | **Timestamp (UTC):** `{meta['timestamp_utc']}`",
        "",
        "| Slice | Passed | Failed | Total | Status |",
        "|---|---:|---:|---:|---|",
        f"| **Overall** | {tot['passed']} | {tot['failed']} | {tot['total']} | **{'PASS' if tot['failed'] == 0 and tot['total'] > 0 else 'FAIL'}** |",
        f"| Greedy (`T=0`) | {g['passed']} | {g['failed']} | {g['total']} | {'PASS' if g['failed'] == 0 else 'FAIL'} |",
        f"| Sampled (`T>0`) | {s['passed']} | {s['failed']} | {s['total']} | {'PASS' if s['failed'] == 0 else 'FAIL'} |",
        f"| Thinking OFF | {t_off['passed']} | {t_off['failed']} | {t_off['total']} | {'PASS' if t_off['failed'] == 0 else 'FAIL'} |",
        f"| Thinking ON | {t_on['passed']} | {t_on['failed']} | {t_on['total']} | {'PASS' if t_on['failed'] == 0 else 'FAIL'} |",
    ]
    for axis, counts in summary["per_axis"].items():
        st = "PASS" if counts["failed"] == 0 and counts["total"] > 0 else "FAIL"
        lines.append(
            f"| Axis `{axis}` | {counts['passed']} | {counts['failed']} | {counts['total']} | {st} |"
        )
    for depth, counts in summary.get("per_depth", {}).items():
        st = "PASS" if counts["failed"] == 0 and counts["total"] > 0 else "FAIL"
        lines.append(
            f"| Depth `{depth}` tok | {counts['passed']} | {counts['failed']} | {counts['total']} | {st} |"
        )

    failures = [r for r in results if not r.passed]
    if failures:
        lines += [
            "",
            "### Failing Cases (Strict 5-Field Diagnostics)",
            "",
            "| Axis | Case | Mode / Seed | Think | Tokens (ref/cand) | Finish (ref/cand) | Cached (ref/cand) | Reasons & First-Char Diff |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in failures:
            diff_parts: List[str] = list(r.failure_reasons)
            if r.reasoning_diff:
                d = r.reasoning_diff
                diff_parts.append(
                    f"reasoning@{d['index']}: ref=`{_esc_md(d['ref_snippet'])}` vs cand=`{_esc_md(d['cand_snippet'])}`"
                )
            if r.content_diff:
                d = r.content_diff
                diff_parts.append(
                    f"content@{d['index']}: ref=`{_esc_md(d['ref_snippet'])}` vs cand=`{_esc_md(d['cand_snippet'])}`"
                )
            lines.append(
                f"| `{r.axis}` | `{r.case_id}` | `{r.mode}` / `{r.seed}` | `{'ON' if r.thinking else 'OFF'}` "
                f"| `{r.ref.completion_tokens}/{r.cand.completion_tokens}` "
                f"| `{r.ref.finish_reason}/{r.cand.finish_reason}` "
                f"| `{r.ref.cached_tokens}/{r.cand.cached_tokens}` "
                f"| {'; '.join(diff_parts)} |"
            )
    else:
        lines += [
            "",
            "All 5 parity fields (`reasoning_content`, `content`, `completion_tokens`, `finish_reason`, "
            "cold `cached_tokens == 0`) matched bit-for-bit with zero vacuous empty responses.",
        ]
    return "\n".join(lines) + "\n"


def write_receipts(
    out_dir: Path,
    meta: Mapping[str, Any],
    summary: Mapping[str, Any],
    results: Sequence[ComparisonResult],
) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "parity_receipt.json"
    md_path = out_dir / "parity_receipt.md"
    payload = {
        "harness_version": HARNESS_VERSION,
        "meta": dict(meta),
        "summary": dict(summary),
        "results": [r.to_dict() for r in results],
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_receipt(meta, summary, results), encoding="utf-8")
    return json_path, md_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_kv_pairs(items: Sequence[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"expected KEY=VAL env pair, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v
    return out


def parse_axes(axes_arg: str) -> List[str]:
    raw = [a.strip() for a in axes_arg.split(",") if a.strip()]
    if not raw:
        raise ValueError("--axes must not be empty")
    if raw == ["all"]:
        return list(VALID_AXES)
    out: List[str] = []
    for a in raw:
        if a not in VALID_AXES:
            raise ValueError(f"unknown axis {a!r}; choose from {', '.join(VALID_AXES)} or 'all'")
        if a not in out:
            out.append(a)
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Hardened Universal Byte-Exact Parity Harness for all 11 xe-serve model families.",
    )
    ap.add_argument("--family", required=True, choices=EXPECTED_FAMILIES, help="Model family preset")
    ap.add_argument("--model", default="", help="Model checkpoint directory (required unless --ref-url/--cand-url)")
    ap.add_argument("--binary", default=DEFAULT_BINARY, help="Candidate xe-serve binary path")
    ap.add_argument("--kernels", default=DEFAULT_KERNELS, help="Candidate kernel pack directory")
    ap.add_argument("--base-binary", default="", help="Reference binary for base_vs_candidate axis")
    ap.add_argument("--base-kernels", default="", help="Reference kernel pack for base_vs_candidate axis")
    ap.add_argument(
        "--axes",
        default="spec_vs_serial",
        help="Comma-separated parity axes (spec_vs_serial,graph_vs_eager,batch_vs_solo,base_vs_candidate or all)",
    )
    ap.add_argument("--thinking", choices=("both", "on", "off"), default="both", help="Thinking modes to verify")
    suite_grp = ap.add_mutually_exclusive_group()
    suite_grp.add_argument("--full", action="store_true", help="Run full 20-case adversarial prompt bank (default)")
    suite_grp.add_argument("--quick", action="store_true", help="Run 8-case quick smoke subset")
    suite_grp.add_argument(
        "--long-context",
        action="store_true",
        help="Run long-context depth-ladder ndiff suite (greedy + real T>0 sampled per depth, anti-vacuous depth gate)",
    )
    ap.add_argument(
        "--context-depths",
        default=",".join(str(d) for d in DEFAULT_LONG_CONTEXT_DEPTHS),
        help="Comma-separated target prompt token depths for --long-context (default: 8192,32768,65536,131072)",
    )
    ap.add_argument("--max-tokens", type=int, default=None, help="Optional global max_tokens override (default: per-case 96..256)")
    ap.add_argument("--tp", type=int, choices=(1, 2), default=1, help="Tensor parallel degree (1 or 2)")
    ap.add_argument("--device", type=int, default=0, help="Single-GPU device index when --tp 1")
    ap.add_argument("--devices", default="", help="Explicit device list passed to --devices (e.g. 0,1 or all)")
    ap.add_argument("--max-seq", type=int, default=8192, help="Server --max-seq")
    ap.add_argument("--kv-quant", default="", help="Optional --kv-quant value")
    ap.add_argument("--kv-dtype", default="", help="Optional --kv-dtype value")
    ap.add_argument("--prefill-chunk", type=int, default=0, help="Optional --prefill-chunk value")
    ap.add_argument("--keep-vision", action="store_true", help="Do not pass --no-vision")
    ap.add_argument("--dflash", default="", help="Optional --dflash directory")
    ap.add_argument("--dflash-k", type=int, default=None, help="Optional --dflash-k value")
    ap.add_argument("--dflash2", default="", help="Optional --dflash2 directory (NemoChonk)")
    ap.add_argument("--mtp-k", type=int, default=None, help="Optional --mtp-k value")
    ap.add_argument("--mtp-model", default="", help="Optional --mtp-model directory")
    ap.add_argument("--mtp-weights", default="", help="Optional --mtp-weights file/dir")
    ap.add_argument("--dspark", type=int, default=None, help="Optional --dspark depth")
    ap.add_argument("--suffix-draft", type=int, default=None, help="Optional --suffix-draft depth")
    ap.add_argument("--batch-size", type=int, default=4, help="Concurrent batch size C for batch_vs_solo (default 4)")
    ap.add_argument("--batch-with-spec", action="store_true", help="Keep spec drafter enabled during batch_vs_solo")
    ap.add_argument("--ref-url", default="", help="Use an already-running reference server URL instead of spawning")
    ap.add_argument("--cand-url", default="", help="Use an already-running candidate server URL instead of spawning")
    ap.add_argument("--extra-arg", action="append", default=[], help="Extra flag appended to both servers (repeatable)")
    ap.add_argument("--ref-extra-arg", action="append", default=[], help="Extra flag appended only to reference server")
    ap.add_argument("--cand-extra-arg", action="append", default=[], help="Extra flag appended only to candidate server")
    ap.add_argument("--env", action="append", default=[], help="KEY=VAL env var for both servers (repeatable)")
    ap.add_argument("--ref-env", action="append", default=[], help="KEY=VAL env var for reference server")
    ap.add_argument("--cand-env", action="append", default=[], help="KEY=VAL env var for candidate server")
    ap.add_argument("--temp", type=float, default=None, help="Override family model-card temperature for sampled cases")
    ap.add_argument("--top-p", type=float, default=None, help="Override family model-card top_p for sampled cases")
    ap.add_argument("--top-k", type=int, default=None, help="Override family model-card top_k for sampled cases")
    ap.add_argument("--min-p", type=float, default=None, help="Override family model-card min_p for sampled cases")
    ap.add_argument("--startup-timeout", type=float, default=240.0, help="Server /health startup timeout in seconds")
    ap.add_argument("--request-timeout", type=float, default=300.0, help="Per-request HTTP timeout in seconds")
    ap.add_argument("--out", default="", help="Output directory for parity_receipt.json, parity_receipt.md, and server logs")
    ap.add_argument("--dry-run", action="store_true", help="Print planned commands/cases and exit without launching servers")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    preset = FAMILY_PRESETS[args.family]
    axes = parse_axes(args.axes)
    thinking_modes = resolve_thinking_modes(preset, args.thinking)
    context_depths: Optional[List[int]] = None
    effective_max_seq = args.max_seq
    if args.long_context:
        context_depths = parse_context_depths(args.context_depths)
        min_needed_seq = max(context_depths) + (args.max_tokens or 192) + 512
        if effective_max_seq < min_needed_seq:
            effective_max_seq = max(effective_max_seq, max(context_depths) + 1024)
        suite_mode = "long_context"
    elif args.quick:
        suite_mode = "quick"
    else:
        suite_mode = "full"
    cases = select_cases(
        quick=args.quick,
        max_tokens_override=args.max_tokens,
        long_context=args.long_context,
        context_depths=context_depths,
    )
    work_items: List[Tuple[ParityCase, bool]] = [(c, th) for th in thinking_modes for c in cases]

    sampling = SamplingPreset(
        temperature=preset.sampling.temperature if args.temp is None else args.temp,
        top_p=preset.sampling.top_p if args.top_p is None else args.top_p,
        top_k=preset.sampling.top_k if args.top_k is None else args.top_k,
        min_p=preset.sampling.min_p if args.min_p is None else args.min_p,
    )

    external_mode = bool(args.ref_url or args.cand_url)
    if external_mode and not (args.ref_url and args.cand_url):
        ap.error("--ref-url and --cand-url must both be supplied together")
    if external_mode and len(axes) != 1:
        ap.error("--ref-url/--cand-url external mode supports exactly one --axes label")
    if not external_mode and not args.model:
        ap.error("--model is required unless both --ref-url and --cand-url are supplied")

    cfg = HarnessConfig(
        family=args.family,
        model=args.model,
        binary=args.binary,
        kernels=args.kernels,
        base_binary=args.base_binary,
        base_kernels=args.base_kernels,
        tp=args.tp,
        device=args.device,
        devices=args.devices,
        max_seq=effective_max_seq,
        kv_quant=args.kv_quant,
        kv_dtype=args.kv_dtype,
        prefill_chunk=args.prefill_chunk,
        no_vision=not args.keep_vision,
        dflash=args.dflash,
        dflash_k=args.dflash_k,
        dflash2=args.dflash2,
        mtp_k=args.mtp_k,
        mtp_model=args.mtp_model,
        mtp_weights=args.mtp_weights,
        dspark=args.dspark,
        suffix_draft=args.suffix_draft,
        batch_size=args.batch_size,
        batch_with_spec=args.batch_with_spec,
        extra_args=tuple(args.extra_arg),
        ref_extra_args=tuple(args.ref_extra_arg),
        cand_extra_args=tuple(args.cand_extra_arg),
        extra_env=parse_kv_pairs(args.env),
        ref_env=parse_kv_pairs(args.ref_env),
        cand_env=parse_kv_pairs(args.cand_env),
    )

    if args.dry_run:
        plan: Dict[str, Any] = {
            "family": preset.name,
            "suite_mode": suite_mode,
            "cases": len(cases),
            "max_seq": effective_max_seq,
            "thinking_modes": thinking_modes,
            "sampling": dataclasses.asdict(sampling),
            "axes": {},
        }
        if context_depths is not None:
            plan["context_depths"] = context_depths
        for axis in axes:
            if external_mode:
                plan["axes"][axis] = {"ref_url": args.ref_url, "cand_url": args.cand_url}
            else:
                r_spec, c_spec = build_axis_server_specs(axis, cfg, ref_port=18080, cand_port=18081)
                plan["axes"][axis] = {
                    "ref": dataclasses.asdict(r_spec),
                    "cand": dataclasses.asdict(c_spec),
                }
        print(json.dumps(plan, indent=2))
        return 0

    out_dir = Path(args.out) if args.out else Path(f"/tmp/xe_parity_{preset.name}_{int(time.time())}")
    all_results: List[ComparisonResult] = []

    for axis in axes:
        print(
            f"[parity] axis={axis} family={preset.name} cases={len(cases)} "
            f"thinking={thinking_modes} (total_checks={len(work_items)})",
            flush=True,
        )
        if external_mode:
            ref_map = execute_arm_requests(
                args.ref_url, work_items, preset, concurrency=1,
                timeout_s=args.request_timeout, sampling_override=sampling,
            )
            cand_c = args.batch_size if axis == "batch_vs_solo" else 1
            cand_map = execute_arm_requests(
                args.cand_url, work_items, preset, concurrency=cand_c,
                timeout_s=args.request_timeout, sampling_override=sampling,
            )
        else:
            port = pick_free_port()
            ref_spec, cand_spec = build_axis_server_specs(axis, cfg, ref_port=port, cand_port=port)
            # Run reference and candidate sequentially so large models never compete for VRAM.
            ref_map = run_managed_arm(
                ref_spec,
                work_items,
                preset,
                log_path=out_dir / "logs" / f"{axis}_{ref_spec.arm_label}.log",
                startup_timeout_s=args.startup_timeout,
                request_timeout_s=args.request_timeout,
                sampling_override=sampling,
            )
            cand_map = run_managed_arm(
                cand_spec,
                work_items,
                preset,
                log_path=out_dir / "logs" / f"{axis}_{cand_spec.arm_label}.log",
                startup_timeout_s=args.startup_timeout,
                request_timeout_s=args.request_timeout,
                sampling_override=sampling,
            )

        for case, thinking in work_items:
            key = (case.case_id, thinking)
            res = compare_completions(case, axis, thinking, ref_map[key], cand_map[key], expect_cold=True)
            all_results.append(res)
            tag = "PASS" if res.passed else "FAIL"
            extra = "" if res.passed else " -> " + "; ".join(res.failure_reasons)
            print(
                f"  [{tag}] {axis} {case.case_id} ({case.mode}, seed={case.seed}, "
                f"think={'ON' if thinking else 'OFF'}, tok={res.ref.completion_tokens}/{res.cand.completion_tokens}){extra}",
                flush=True,
            )

    summary = summarize_results(all_results)
    meta = {
        "family": preset.name,
        "display_name": preset.display_name,
        "suite_mode": suite_mode,
        "case_count": len(cases),
        "max_seq": effective_max_seq,
        "axes": axes,
        "tp": args.tp,
        "thinking_modes": thinking_modes,
        "sampling": dataclasses.asdict(sampling),
        "model": args.model or f"{args.ref_url} vs {args.cand_url}",
        "binary": args.binary,
        "kernels": args.kernels,
        "timestamp_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
    }
    if context_depths is not None:
        meta["context_depths"] = context_depths
    json_path, md_path = write_receipts(out_dir, meta, summary, all_results)
    print(f"\n[parity] receipt written: {json_path} & {md_path}", flush=True)
    print(render_markdown_receipt(meta, summary, all_results), flush=True)
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
