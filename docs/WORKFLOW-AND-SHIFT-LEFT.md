# Engineering Workflow & Shift-Left Architecture

`xe-serve` pairs a minimal set of durable judgment skills with strict mechanical Shift-Left gates so regressions are caught on CPU in seconds before touching a GPU or landing on `main`.

## 1. Three Elemental Skills + Lean Operational Skills

Active skills live in `skills/` under a hard static size cap (`<= 95 KB` enforced by `tests/audit_static.py:check_skill_budget`). Deep reference material and per-model playbooks live in `docs/reference/` and `docs/models/` and are loaded on demand only.

| Layer | Files | Role |
| --- | --- | --- |
| **Elemental judgment (3)** | `skills/design-principles/SKILL.md`, `skills/project-goals/SKILL.md`, `skills/empirical-research/SKILL.md` | Invariant engineering rules, numeric subsystem goals, and falsifiable experiment discipline. |
| **Core operational (7)** | `xe-serve-architecture`, `xe-serve-contracts`, `xe-serve-kernel-pr`, `xe-serve-adding-a-model`, `xe-serve-quant-finder`, `xe-serve-rig-advisor`, `xe-serve-xe2-xmx-playbooks` | Architecture map, verification ladder, kernel PR flow, model onboarding, quant/rig selection, Xe2 XMX micro-arch. |
| **On-demand references** | `docs/reference/*.md`, `docs/reference/intel-xpu-inference-optimisation/`, `docs/models/*.md` | Deep subsystem references and model playbooks — not auto-loaded into every prompt. |

## 2. Mechanical Shift-Left Stack

Every recurring failure class becomes a fast CPU/static check rather than another paragraph in a skill:

1. **Static stability, ABI, math-family parity & skill budget (`tests/audit_static.py`):**
   - `check_math_family_consistency()` — verifies every `.cl` file tagged `// @parity-family: <name>` uses consistent `native_exp`, `native_recip`, and `FP_CONTRACT OFF` math semantics across the family (catches silent drift between decode/prefill/verify kernels).
   - `check_skill_budget()` — enforces `skills/**/*.md <= 95 KB` so prose bloat cannot creep back.
   - Privacy, SPDX headers, CI test wiring, 0-sync hot decode, IGC compiler bug guards, and 7 structural ratchets (`tests/test_ratchet.py`).
2. **Kernel 0-spill & manifest gates (`tests/test_kernel_spill_gate.py`, `tests/test_kernel_manifest.py`):**
   - Compiles OpenCL kernels with `ocloc` and fails immediately on any GRF spill (`> 0` bytes).
3. **SKU VRAM, verify-row & replay-key CPU unit suite (`tests/test_sku_vram_and_dispatch_cpu.cpp`):**
   - Pins `exl3_dp_default_max_strip_bytes` and `vram_reserve_kv_pool_bytes` across `B580 (12 GB)`, `B50 (16 GB)`, and `B70 (32 GB)`.
   - Pins `qwen4_verify_rows.hpp` exact slice coverage across `M = 1..32`.
   - Pins bounded replay-key cardinality (`<= 64` unique keys over 1,000 rotating steps).
4. **Live numeric goals & Perf Demon (`perf/goals.json`, `scripts/perf/scorecard.py`, `scripts/perf/perf_demon.py`):**
   - `perf/goals.json` is the single source of truth for floors, targets, roofline ceilings, TP2 scaling targets, and per-SKU VRAM caps.
   - `scorecard.py --check <receipt.json> --fail-on-red` grades every benchmark receipt (`GREEN` / `AMBER` / `RED`).
   - `perf_demon.py --history <r1.json r2.json r3.json>` flags stagnation (`>= 3` flat runs `< 1%` gain below target) and ranks the highest-leverage subsystems.
5. **Fault-injection & blinded skill evals (`tests/test_shift_left_gates.py`, `tests/eval_skills_ab.py`):**
   - `tests/test_shift_left_gates.py` plants synthetic math-drift, skill-bloat, VRAM-overrun, and TP2-stagnation faults and verifies every gate catches them.
   - `tests/eval_skills_ab.py` tests the 3 elemental skills against 8 historical regression scenarios (offline `--self-test` or live A/B against an OpenAI-compatible `--endpoint`).

## 3. Execution & Integration Discipline

- Use `./scripts/xe-exec --cpu-only -- <cmd>` for static/CPU checks so GPU binaries can never launch accidentally.
- Use `./scripts/xe-exec --gpu-lock <idx> --timeout <sec> -- <cmd>` when benchmarking on shared multi-GPU hardware to prevent GPU contention.
- **Serialized small-batch integration (`<= 2` active branches):** merge or drop branches in batches of at most 2, running `./scripts/check-pr.sh` plus `--long-context` parity after each merge instead of stacking 5+ divergent branches into a single mega-merge.
