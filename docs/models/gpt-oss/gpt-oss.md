# OpenAI GPT-OSS (`20B` & `120B`) focused playbook

> **Jump:** §1 Architecture invariants · §2 MXFP4 & Xe2 targets · §3 Harmony tools & fit planner

## 1. Architecture invariants

- **Native MXFP4 (`E2M1` + `UE8M0` block-32 scales):** parse scale dtype, block size, and exponent semantics fail-closed (never treat as INT4/GPTQ); validate subnormal/zero/sign parity against a CPU reference first.
- **Learned attention sinks & YaRN:** sinks are model weights participating in every Split-KV reduction; YaRN frequency interpolation/factors are part of long-context arithmetic.
- **MoE geometry:** `32`/`128` routed experts (`top-4`, no shared expert, clamped SwiGLU); `20B` and `120B` require separate fit budgets (`large-moe-shared.md` applies to `120B` offload).

## 2. Xe2 optimization targets & Harmony tool calling (`40/40` target)

- **Xe2 Floor:** `256-GRF` hardware 2D-block-read XMX prefill (validating YaRN + sink rows at chunk boundaries), `128-GRF` `0-spill` `_decode128` twins, Split-KV sink-exact attention, single-sync in-graph top-K replay, and compact `lm_head`.
- **Whole Harmony tools:** preserve nested Harmony control tokens, parameter key order, reasoning channel split, tool-choice prefill, and `#203` zero partial-tag leakage across Chat, Messages, and Responses before `supports_tool_calling() == true`.

## 3. Hardware fit planning (publish speeds only after native / labeled `VRAM-cap sim on B70` runs)

- **`20B`:** `16 GB` Pro B50 (tight KV, no vision) → `24–32 GB` B60/B65/B70 (comfortable single-card resident) → `2×` GPUs (high concurrency/context).
- **`120B`:** `1× 32 GB` + `64+ GB` RAM (3-tier exclusive slab) or **`2×–4× 32 GB`** (`--pp auto --devices all` / `--ep 2`).
- **Multi-GPU / batching audit (Thread 5):** GPT-OSS has no dedicated engine in the current 11-engine parity matrix (`test_engine_parity_matrix.py`); if ported, inherit the shared contracts: `src/tp_collective.hpp` N-rank layout/TP4 guards (never duplicate recv/flag/AG sizing), single-sync GPU top-K + mass replay, `--pp auto`/`--ep 2` only (`--ep 2` is exactly 2 ranks), and fail-closed rejections for `--tp > 2` features until N-rank collectives exist. Do not advertise `--tp 4`/`--ep 4` for any family without the shared layout tests and 4-rank constructor teardown passing.
