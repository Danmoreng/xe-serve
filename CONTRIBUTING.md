# Contributing to `xe-serve`

Thanks for helping build native Intel Arc Battlemage inference! Because `main` iterates rapidly across 12 model engines and 25 static CI gates, this guide shows how to land PRs cleanly on your first push without rebase churn.

## 1. Run the 1-Command Pre-Flight Locally (No GPU Required)

Every PR must pass the exact same CPU + static gates that GitHub Actions runs:
```bash
./scripts/check-pr.sh
```
This runs (all GPU-free, takes ~1–2 minutes with `ninja`/`ccache`):
1. `tests/audit_static.py` (all static gates: ABI parity, 0-spill coverage, SPDX headers, `<= 900`-line header budget, DMA lifetimes, hot-decode sync ban, CLI/env doc parity, IGC 2.28 `2d_block_write` safety, privacy hygiene) and `tests/test_ratchet.py` (monotonic slowdown/debt ratchet).
2. `tests/test_kernel_manifest.py`, `tests/test_engine_parity_matrix.py`, `tests/test_install_pack_pin.py`, `tests/test_kernel_spill_gate.py`.
3. Every C++20 CPU unit suite (`-O2 -Wall -Wextra -Werror`) and Python CPU suite in `tests/cpu_suites.py`.

### Refreshing Docker dependencies

The Dockerfile pins the Ubuntu image and archive together. On security updates and
before releases, run `docker buildx imagetools inspect ubuntu:26.04`, copy the
top-level digest into `FROM`, and advance `APT_SNAPSHOT` to a published UTC
[Ubuntu snapshot](https://snapshot.ubuntu.com/) newer than the image. Pins freeze
security fixes too. Refresh the dated [CA bundle](https://curl.se/docs/caextract.html)
and its SHA-256 together if Ubuntu still needs HTTPS bootstrapping. Rebuild both
paths before merging:

```bash
docker buildx build --load --build-arg BUILD_KERNELS=local -t xe-local .
docker buildx build --load --build-arg BUILD_KERNELS=pack \
  --build-arg KERNEL_PACK_VERSION="$(sed -n 's/^KERNEL_PACK_VERSION="\(.*\)"/\1/p' install.sh)" \
  --build-arg KERNELS_SHA256="$(sed -n 's/^KERNELS_SHA256="\(.*\)"/\1/p' install.sh)" -t xe-pack .
```

Compare `/opt/xe-serve/provenance/` in the images (snapshot, package versions by
stage and kernel source), then smoke-test both on Battlemage. Plain builds compile
locally; supplying release metadata selects a verified pack. Publishing requires
the pack even if GitHub is unavailable. Retry after restoring access, not by
substituting locally compiled kernels.

## 2. Low-Churn Areas (Best Places to Contribute Without Merge Conflicts)

If you want a PR that merges cleanly without colliding with fast kernel/engine work:
- **CLI & developer tooling:** `tools/` (`xe_census.py`, `xe_check_hf_quant.py`, `xe_release_bench.py`, quantizers), `src/xecores_bench.{hpp,cpp}`, `src/updater.hpp`, `src/auto_profile.hpp`.
- **HTTP protocols & clients:** `src/anthropic_api.hpp`, `src/responses_api.hpp`, `src/proto_common.hpp`, `src/agent_launcher.hpp`, `src/launcher_server.cpp`.
- **Tokenizers & tool-call parsers:** `src/tokenizer.cpp`, `tests/test_*_tokenizer*.py`.
- **CPU unit tests & fuzz/edge-case coverage:** add `tests/test_<feature>_cpu.cpp` (or `.py`) and register it in `tests/cpu_suites.py` (Gate 12 enforces CI wiring).
- **Hardware receipts & docs:** `docs/HARDWARE-SETUP-GUIDE.md`, `docs/BENCHMARKS.md`, community card reports (`B570`, `B580`, `Pro B50`, `Pro B60`, `Pro B65`).

## 3. Read the Right Skill First (Save Rework & Avoid Known Dead Ends)

Before touching kernels, engines, or speculative decoding, load the matching repo skill so you inherit Battlemage Xe2/XMX laws, closed dead ends, and lossless parity contracts instead of re-deriving them:

| Area | Skill |
|---|---|
| Design principles, roofline goals (`perf/goals.json`), empirical research | [`skills/design-principles/SKILL.md`](skills/design-principles/SKILL.md) · [`skills/project-goals/SKILL.md`](skills/project-goals/SKILL.md) · [`skills/empirical-research/SKILL.md`](skills/empirical-research/SKILL.md) |
| Rules, rule IDs (`XS-*`), ratchets, DMA/VMEM/RAII, long-context `ndiff = 0` | [`skills/xe-serve-contracts/SKILL.md`](skills/xe-serve-contracts/SKILL.md) |
| Repo map, 12 engines, closed dead ends | [`skills/xe-serve-architecture/SKILL.md`](skills/xe-serve-architecture/SKILL.md) |
| OpenCL `.cl` kernels, GRF/0-spill gates, AB/BA timing | [`skills/xe-serve-kernel-pr/SKILL.md`](skills/xe-serve-kernel-pr/SKILL.md) |
| Xe2/XMX roofline playbooks, DPAS/SLM FlashDecoding, verified dead ends | [`skills/xe-serve-xe2-xmx-playbooks/SKILL.md`](skills/xe-serve-xe2-xmx-playbooks/SKILL.md) |
| Upstream Intel XPU/Xe2 optimization & kernel-doctor reference | [`docs/reference/intel-xpu-inference-optimisation/SKILL.md`](docs/reference/intel-xpu-inference-optimisation/SKILL.md) |
| Speculative decoding (MTP, DFlash-2, Glimpse, DSpark, suffix) | [`docs/reference/speculative-decoding.md`](docs/reference/speculative-decoding.md) |
| Adding a new model architecture or sidecar (Day-0 X-Ray gate) | [`skills/xe-serve-adding-a-model/SKILL.md`](skills/xe-serve-adding-a-model/SKILL.md) |

Full router (KV/prefix cache, MoE offload, multi-GPU, serving, quant finder, rig advisor): [`AGENTS.md`](AGENTS.md) · Review tiers & blockers: [`REVIEW.md`](REVIEW.md).

## 4. Core PR Rules

- **SPDX header required** on every new source/script/test file:
  ```cpp
  // SPDX-License-Identifier: Apache-2.0
  // Copyright 2026 xe-serve contributors
  ```
- **Keep new headers `<= 900` lines** (put heavy implementations in `.cpp` files; Gate 10 enforces this).
- **Document every new CLI flag or `XE_*` env var** in [`docs/CLI-REFERENCE.md`](docs/CLI-REFERENCE.md) (Gate 15 enforces this).
- **Register every new test** in `tests/cpu_suites.py` (Gate 12 enforces this).
- **Kernel PRs (`kernels/*.cl`):** must pass `./kernels/build_all.sh` with **`0 B` register spills** on BOTH `bmg_g21` and `bmg_g31` under the pinned release `ocloc`, never pass `(private T*)&vector` to `intel_sub_group_2d_block_write*` (use `ushort arr[8]`; Gate 19 enforces this), and prove **long-context, long-horizon lossless parity (`ndiff = 0`, rule `XS-PAR-01`)** — **never** from a few short 64-token greedy prompts alone. Run the depth ladder and paste the receipt under `## Long-Context Lossless Parity (ndiff = 0)`:
  ```bash
  python3 tests/xe_exact_parity_harness.py --family <fam> --model <dir> \
    --long-context --context-depths 8192,32768,65536,131072 \
    --axes spec_vs_serial,graph_vs_eager,batch_vs_solo --thinking both
  ```
  (Checks greedy **and** real model-card `T > 0` coupled sampling across `pos0 % 16` boundaries, thinking OFF & ON, with anti-vacuous depth enforcement; `src/` changes that affect logits, KV cache, routing, speculation, or batch/TP execution follow the same rule, or state `N/A: <reason>`. For uncoupled Leviathan/Chen linear rejection sampling where a PR alters proposal `q` or adaptive-`K` draw counts, `T > 0` trajectory `ndiff = 0` vs serial is waived when greedy `8K -> 128K+` passes `100%`, the exact `min(1, p/q)` / `(p - q)_+` & rollback invariants are preserved, and the full `T > 0` long-context receipts + mismatches are published — see [`REVIEW.md`](REVIEW.md) §2.)
- **Benchmarks:** always measure with **real model-card sampling** across the context curve (`4K → 64K+`), never greedy `temp=0` headline speed numbers.
- **Check active work & claim:** pushes and PR updates auto-show on the [active workstream billboard](https://sergiiob.github.io/xe-serve/) for 2 minutes; before starting large or parallel work run `python3 tools/active_agents.py check --area <path-or-tag>`. For long local work without commits use `active_agents.py pulse` (write access) or pin an optional **Active Workstream Claim** issue.
- **Privacy hygiene:** no personal host paths (`/home/<user>/...`), LAN IPs, tokens, or credentials in code, tests, or commit messages (Gate 7 enforces this).

## 5. What CI Checks, and How to Read It

Every pull request gets the same workflow, **Static & CPU Regression Gates**, and one summary check:

| Check | What it proves | Runs when |
|---|---|---|
| `CI Verdict` | The one check to look at: fails if any gate below failed, or if the change classifier itself failed | always |
| static gates (`static-and-cpu`) | `tests/audit_static.py`, kernel manifest, pack pin, engine parity matrix | always, also for docs |
| C++20 CPU suites, Python suites, ASan/UBSan, TSan, torch quantizer suites | Behaviour and memory/thread safety without a GPU | any non-docs change |
| `Kernel 0-spill gate` | The full AOT pack compiles with `0 B` register spill and the exact kernel count on `bmg_g21` and `bmg_g31` (`docker build --target kernels`, the same build the release image runs) | `kernels/`, `Dockerfile`, `install.sh` or the CI file changed |

A bot maintains labels you can filter the pull request list by:

| Label | Meaning |
|---|---|
| `ci: approval needed` | GitHub holds the workflow run of a first-time contributor until a maintainer approves it. Nothing is wrong with the PR. |
| `ci: running` / `ci: passing` / `ci: failing` | State of the gates on the latest commit |
| `needs rebase` | The PR conflicts with `main`; CI cannot start until it is rebased |
| `kernels` / `docs-only` / `size/*` / `first-time contributor` | What the PR touches and how large it is |

The bot also posts one sticky comment with the same status and a short checklist (title format, changelog entry, tests, kernel pack impact). It only reads pull request metadata; it never runs your code with extra permissions. Documentation-only PRs skip the compile and sanitizer jobs.

CI cannot prove speed or GPU output quality. **Long-context lossless parity (`ndiff = 0`, `8K -> 128K+`, greedy + real `T>0` sampled, thinking OFF & ON)** and real-sampling speed curves on real hardware stay mandatory parts of review (see [`REVIEW.md`](REVIEW.md) and `skills/xe-serve-contracts/SKILL.md`).
