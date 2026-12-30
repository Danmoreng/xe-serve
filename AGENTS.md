# `xe-serve` — Agent Entry Point

Read this file first. Keep edits narrow, fail closed, and verify before claiming success.
Code, types, and tests enforce mechanics; skills hold only durable judgment (see [`docs/WORKFLOW-AND-SHIFT-LEFT.md`](docs/WORKFLOW-AND-SHIFT-LEFT.md)).

## 1. Start Here (3 Elemental Skills)

1. **`skills/design-principles/SKILL.md`** — tradeoffs, fail-closed defaults, strong types, dual-SKU discipline.
2. **`skills/project-goals/SKILL.md`** + **`perf/goals.json`** — priority order (`P0` exactness -> `P1` roofline & linear multi-card scaling) and verification bars.
3. **`skills/empirical-research/SKILL.md`** — falsifying micro-probes, interleaved `AB/BA`, and blinded A/B skill evals.

## 2. Hard Rules (Full Rulebook: `skills/xe-serve-contracts/SKILL.md` & `REVIEW.md`)

- **Long-context lossless parity (`XS-PAR-01`):** Any PR touching `src/` or `kernels/` that can affect logits, tokens, KV, attention, MoE, speculation, or batch/TP execution MUST prove **`ndiff = 0` across `8K -> 128K+`**, **both greedy and real `T>0` sampling**, **both thinking OFF and ON** (`tests/xe_exact_parity_harness.py --long-context`), and fill `## Long-Context Lossless Parity (ndiff = 0)` in the PR body. Short 64-token greedy checks never suffice.
- **0-spill & portable SPIR-V (`XS-KRN-01`):** Every dispatched kernel must compile with `0 B` spill on both `bmg_g21` and `bmg_g31` under the pinned release `ocloc` toolchain (`docker build --target kernels --build-arg BUILD_KERNELS=local`) and emit zero `OpCapability Float64` in `.spv`.
- **Fail closed, zero cheats (`XS-FBK-01`, `XS-BENCH-01`):** No silent `try_get_kernel` fallback off XMX, no unvalidated `getenv` (`tests/test_ratchet.py`), no uncalibrated `W4A4` cheats, no `--greedy` speed headlines, no opt-in-only breakthroughs.
- **DMA / VMEM / RAII (`XS-DMA-01`, `XS-VMEM-01`):** Sync before freeing `h2d()` host buffers; `EventScope::DeviceOnly` + GPU resets; `offset == 0` 1:1 VMEM chunks; `<= 4 GiB` `alloc_imported_host()`; `abort_record(cl)` on failing captures.
- **Hygiene (`XS-HYG-01`):** Zero private paths/IPs/creds/AI attribution. Add new `tests/test_*` to `tests/cpu_suites.py`. Update `CHANGELOG.md` under `## [Unreleased]` for user-visible changes. Run `./scripts/check-pr.sh` before pushing.
- **Active workstream coordination:** Before opening a branch/PR, launching a GPU run, or starting a research sprint, check the [billboard](https://sergiiob.github.io/xe-serve/) (`python3 tools/active_agents.py check --area <path-or-tag>`) and claim your scope (§6).

## 3. Canonical Sources (Never Duplicate Numbers)

| Fact | Canonical Source |
|---|---|
| Version & release tag | [`src/version.hpp`](src/version.hpp) |
| Kernel modules, pack SHA, file counts | [`install.sh`](install.sh) & [`tests/test_kernel_manifest.py`](tests/test_kernel_manifest.py) |
| CLI flags & `XE_*` env vars | [`docs/CLI-REFERENCE.md`](docs/CLI-REFERENCE.md) (`audit_static.py` Gate 15) |
| Roofline & multi-card scaling targets | [`perf/goals.json`](perf/goals.json) (`scripts/perf/scorecard.py`) |
| Debt ratchet limits | [`tests/ratchet_baseline.json`](tests/ratchet_baseline.json) (`tests/test_ratchet.py`) |
| Merge blockers & risk tiers | [`REVIEW.md`](REVIEW.md) |
| Multi-PC / Windows / AI PC sibling stack | [`docs/CASCADIA.md`](docs/CASCADIA.md) |

## 4. Repo Map

- `src/` — Level-Zero runtime (`l0_runtime.*`), 13 production engine families (`*_model.*`, `*_engine.*`), shared `src/xe_core/`, HTTP APIs, CLI & version.
- `kernels/` — OpenCL C sources + AOT packs (`*_bmg_g21.bin`, `*_bmg_g31.bin`, `*.spv`), built by `kernels/build_all.sh`.
- `perf/` — Machine-readable roofline/scaling targets (`goals.json`) evaluated by `scripts/perf/scorecard.py` & `scripts/perf/perf_demon.py`.
- `tests/` — `audit_static.py` (static + math-family + skill-budget gates), `cpu_suites.py`, `test_ratchet.py`, `test_shift_left_gates.py`, `eval_skills_ab.py`, `xe_exact_parity_harness.py`.
- `scripts/` — `check-pr.sh` (local CI mirror), `xe-exec` (lock/RAM/disk-safe runner), `scripts/perf/` (scorecard & Perf Demon), `scripts/ci/` (PR bot & watchdog).
- `site/billboard/` — static site for the public active-workstream billboard; `tools/active_agents.py` + `tools/active_workstreams.py` + `tools/active_billboard.py` implement the claim CLI, overlap checks, and GitHub Pages build.

## 5. Narrow Skill & On-Demand Reference Router

Pair any `src/` or `kernels/` edit with `skills/xe-serve-contracts/SKILL.md`. Load reference docs under `docs/` only when touching that subsystem.

| Task | Load |
|---|---|
| Tradeoffs, priorities, empirical workflow | `skills/design-principles/SKILL.md` · `skills/project-goals/SKILL.md` · `skills/empirical-research/SKILL.md` |
| Rule IDs (`XS-*`), 0-spill, DMA/VMEM/RAII, `ndiff=0`, PR gates | `skills/xe-serve-contracts/SKILL.md` |
| Orienting in `src/`/`kernels/`, 13-engine map, dead ends | `skills/xe-serve-architecture/SKILL.md` |
| Writing or benchmarking OpenCL `.cl` kernels (Xe2/XMX) | `skills/xe-serve-kernel-pr/SKILL.md` · `skills/xe-serve-xe2-xmx-playbooks/SKILL.md` |
| Adding a new model architecture or sidecar | `skills/xe-serve-adding-a-model/SKILL.md` · `docs/models/README.md` |
| Picking rig flags or verifying HF checkpoints | `skills/xe-serve-rig-advisor/SKILL.md` · `skills/xe-serve-quant-finder/SKILL.md` |
| On-demand subsystem & Xe2 references (KV, multi-GPU, spec, quant, HTTP, upstream XPU) | `docs/reference/` (`./tools/sync_xpu_skill.sh --check`) · `docs/models/` |

Community Discord: https://discord.gg/VvJ5urCfva

## 6. Active Workstream Billboard (Automatic Presence)

Public live board: **https://sergiiob.github.io/xe-serve/** — presence is automatic from branch pushes and PR open/synchronize/reopen events (each signal lives for **2 minutes** and renews on the next signal; state is merged in the `billboard-state` branch). Before opening a branch/PR, launching a GPU run, or starting a research sprint:

1. **Check:** run `python3 tools/active_agents.py check --area <path-or-tag> [...]` (exit `2` means a live pulse or pinned claim overlaps). Coordinate on the linked PR/issue or pick a different scope first.
2. **Push = automatic presence:** normal `git push` and PR updates light you up live for 2 minutes. No claim needed.
3. **No commits yet:** with repo write access run `python3 tools/active_agents.py pulse --topic "..." --areas "src/foo*,engine:qwen4" [--ttl 120]` to renew a short heartbeat while working locally. From forks or without write access, pin an optional **Active Workstream Claim** issue (`active_agents.py claim ...` with `--areas`, default `24h` TTL), then `touch`/`update`/`release <issue>` when done.
4. **Public-safe only:** topic, areas, branch, PR, public hardware; never private paths, IPs, credentials, or internal prompts. Host-local GPU locks and scratch stay in `ACTIVE_WORKSTREAMS.local.md`.

The board is advisory, not an exclusive lock. Live activity fades automatically after 2 minutes; pinned claims fade after their TTL. Full human/agent guide: [`docs/ACTIVE-WORKSTREAMS.md`](docs/ACTIVE-WORKSTREAMS.md).
