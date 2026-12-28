# AGENTS.md — `xe-serve`

Standalone C++20 Level-Zero inference engine with **0-spill** Xe2 (Battlemage) OpenCL AOT kernels for discrete Intel Arc GPUs (**B570 / B580 / Pro B50 / Pro B60 / Pro B65 / Pro B65 Super / Pro B70**) on Linux. Zero oneAPI, zero SYCL, zero Python runtime, zero PyTorch.

**Current release:** `v0.19.0` (`src/version.hpp`) · **Upgrade guide:** [`docs/AGENT-UPGRADE-v0.19.0.md`](docs/AGENT-UPGRADE-v0.19.0.md) · **AOT pack (`install.sh`):** `38` required / `54` total modules (`114` required / `162` total files), SHA-256 `b2ced98dc736582aec7a0e07528d64bea842a2da56b3eec087e724fb8ff6af39`.

## 1. Proof Commands (Run Before Pushing)

```bash
./scripts/check-pr.sh --fast                                # static, manifest, ratchet & parity-matrix gates (~3 s)
./scripts/check-pr.sh                                       # full GPU-free CI equivalent (C++ -Werror + Python suites)
./kernels/build_all.sh                                      # when any kernels/*.cl or pack definition changed (0-spill gate)
python3 tests/xe_exact_parity_harness.py --family <fam> \   # mandatory long-context ndiff = 0 proof on GPU (XS-PAR-01)
  --model <dir> --long-context --context-depths 8192,32768,65536,131072 \
  --axes spec_vs_serial,graph_vs_eager,batch_vs_solo --thinking both
```

Build locally: `./install.sh --install-bin` (or `cmake --build build -j` for incremental C++ rebuilds).

## 2. Hard Rules (Summary — Full Rulebook in `skills/xe-serve-contracts/SKILL.md` & `REVIEW.md`)

1. **Long-context lossless parity (`XS-PAR-01`):** Every inference-affecting change (`src/`, `kernels/`) must prove `ndiff = 0` at long contexts (`8K -> 128K+`, greedy + real `T>0` sampled, thinking OFF & ON) via `tests/xe_exact_parity_harness.py --long-context` and paste the receipt under `## Long-Context Lossless Parity (ndiff = 0)` in the PR (or `N/A: <reason>`).
2. **Dual-SKU 0-spill kernels (`XS-KRN-01`):** Every dispatched OpenCL kernel must compile with `0 B` spill on both `bmg_g21` and `bmg_g31` under the pinned release `ocloc`, with zero `Float64` in `.spv`, and pass load-time `spillMemSize == 0`.
3. **No silent fallbacks or debt growth (`XS-FBK-01`, `XS-ENV-01`):** Fail closed on unknown formats/configs. Never add silent `try_get_kernel` scalar fallbacks or fail-open `getenv` parsing; `tests/test_ratchet.py` enforces a strictly shrinking baseline (`tests/ratchet_baseline.json`).
4. **DMA, VMEM & RAII safety (`XS-DMA-01`):** Never free/reuse host buffers before `l0_.sync()` after `l0_.h2d()`. Keep `1:1 offset == 0` VMEM chunks, `<= 2 GiB` `alloc_host` slabs, `abort_record(cl)` on failed captures, and `noexcept(false)` on throwing destructors.
5. **Quality-first, honest benchmarks (`XS-BENCH-01`):** NEVER publish `--greedy` (`temp=0`) `tok/s` as a headline speed, degrade precision (e.g. uncalibrated `W4A4`) for speed, hide wins behind opt-in flags, or label `--vram-cap` runs as native cards (`VRAM-cap sim on B70` only). Full standard: [`docs/RELEASE-CONDITIONS.md`](docs/RELEASE-CONDITIONS.md).
6. **Public hygiene & PR rules (`XS-HYG-01`):** Zero private host paths, LAN IPs, credentials, or AI attribution. Register every new test in `tests/cpu_suites.py`. Update `CHANGELOG.md` for user-visible changes. Keep `README.md <= 200` lines and `docs/CASCADIA.md <= 90` lines (enforced by `tests/audit_static.py`). Review contract & risk tiers: [`REVIEW.md`](REVIEW.md).

## 3. Canonical Sources (One Home Per Fact)

| Topic | Canonical File |
|---|---|
| Release version & pack SHA | `src/version.hpp`, `install.sh` (`KERNEL_STEMS`, `OPTIONAL_KERNEL_STEMS`) |
| Card picker & hardware setup | [`docs/HARDWARE-SETUP-GUIDE.md`](docs/HARDWARE-SETUP-GUIDE.md) |
| Quant tiers (EXL3 / XeBit) & fit | [`docs/QUANTIZATION-TIERS.md`](docs/QUANTIZATION-TIERS.md), [`docs/EXL3-CONVERSION-GUIDE.md`](docs/EXL3-CONVERSION-GUIDE.md) |
| CLI flags & `XE_*` env vars | [`docs/CLI-REFERENCE.md`](docs/CLI-REFERENCE.md) |
| Release numbers & community receipts | [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md), [`docs/RELEASE-CONDITIONS.md`](docs/RELEASE-CONDITIONS.md) |
| Review tiers, blockers & revert policy | [`REVIEW.md`](REVIEW.md), [`CONTRIBUTING.md`](CONTRIBUTING.md) |
| Multi-PC / Windows / AI PC sibling stack | [`docs/CASCADIA.md`](docs/CASCADIA.md) |

## 4. Repo Map

- `src/` — Level-Zero runtime (`l0_runtime.*`), 12 production engine families (`*_model.*`, `*_engine.*`), shared `src/xe_core/`, HTTP APIs (`http_server.*`, `anthropic_api.hpp`, `responses_api.hpp`), CLI & version (`version.hpp`).
- `kernels/` — OpenCL C sources + AOT packs (`*_bmg_g21.bin`, `*_bmg_g31.bin`, `*.spv`), built by `kernels/build_all.sh`.
- `tests/` — `audit_static.py` (19 gates), `cpu_suites.py` (CI suite registry), `test_ratchet.py`, `xe_exact_parity_harness.py` (20-case + `--long-context` ladder), `test_engine_parity_matrix.py`.
- `tools/` — `xe_check_hf_quant.py`, `xe_release_bench.py`, `xe_census.py`, quantizers.
- `scripts/` — `check-pr.sh` (local CI mirror) and `scripts/ci/` (PR bot & watchdog).

## 5. Skill Router (Load the Narrowest Skill First)

Always pair domain work with `skills/xe-serve-contracts/SKILL.md` when touching `src/`, `kernels/`, ABI, parity, or releases.

| Task | Load Skill |
|---|---|
| Rules, rule IDs, 0-spill, DMA/VMEM/RAII, long-context `ndiff`, PR/release gates | `skills/xe-serve-contracts/SKILL.md` |
| Orienting in `src/`/`kernels/`, engine map, closed dead ends | `skills/xe-serve-architecture/SKILL.md` |
| Writing or benchmarking OpenCL `.cl` kernels | `skills/xe-serve-kernel-pr/SKILL.md` + `skills/xe-serve-xe2-xmx-playbooks/SKILL.md` |
| Adding a new model architecture, variant, or sidecar | `skills/xe-serve-adding-a-model/SKILL.md` + `skills/xe-serve-model-playbooks/SKILL.md` |
| Speculative decoding (MTP, DFlash-2, Glimpse, DSpark, suffix) | `skills/xe-serve-speculative-decoding/SKILL.md` |
| Paged KV pools, KV quant (`k8v4`/Manifold/Q4), prefix cache | `skills/xe-serve-kv-and-prefix-cache/SKILL.md` |
| EXL3/XeBit/FP8/MXFP4 loaders, 3-tier MoE offload, PLE | `skills/xe-serve-quantization-and-moe-offload/SKILL.md` |
| `--devices`, `--tp 2`, `--pp auto`, `--ep 2`, graph replay | `skills/xe-serve-multi-gpu-and-graphs/SKILL.md` |
| HTTP APIs, tools, reasoning, grammar, schedulers, PD | `skills/xe-serve-serving-and-protocols/SKILL.md` |
| Picking a model/flags for a rig or checking an HF quant | `skills/xe-serve-rig-advisor/SKILL.md` / `skills/xe-serve-quant-finder/SKILL.md` |
| Release charts, social cards, demo videos | `skills/xe-serve-release-visuals/SKILL.md` |
| Catching up on a stale thread/branch/PR | `skills/xe-serve-catch-up/SKILL.md` |
| Upstream Intel XPU/Xe2 reference (`./tools/sync_xpu_skill.sh --check`) | `skills/intel-xpu-inference-optimisation/SKILL.md` |

Community Discord: https://discord.gg/VvJ5urCfva
