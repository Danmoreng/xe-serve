---
name: design-principles
description: Durable engineering judgment principles for xe-serve — tradeoffs, defaults, fail-closed invariants, dual-SKU discipline, and when to turn rules into code instead of prose. Load first before architectural or kernel design decisions.
---

# xe-serve Design Principles

Code, types, and tests enforce mechanics (`tests/audit_static.py`, `tests/test_ratchet.py`, `tests/cpu_suites.py`, `Kernel 0-spill gate`). This skill holds durable judgment only.

## 1. Non-Negotiable Principles

1. **Exactness before speed (`ndiff = 0`):** Lossless inference is the contract, not an afterthought. Never ship a speed win that drifts on long-context greedy or real `T>0` coupled sampling (`8K -> 128K+`, thinking OFF & ON, `C=1` vs `C=2`, spec vs serial, graph vs eager).
2. **Highest quality out of the box (zero cheats, zero opt-in breakthroughs):** Never degrade activation precision (e.g., uncalibrated `W4A4`) for throughput headlines. Never hide a breakthrough behind `XE_*` flags; ship lossless wins ON by default and reserve `XE_*` flags for rollback/diagnostics.
3. **Fail closed everywhere:** Never infer quant format or model geometry from filenames or tensor shapes. Reject unknown config keys, `.ze_info` schema drift, non-zero kernel register spills, and invalid schemas with explicit errors.
4. **Strong types over raw pointers & magic flags:** When two buffers or modes must stay paired (e.g., `d_suh_f16` vs `d_suh_bf16`, `EventScope::DeviceOnly` vs host-visible, SKU VRAM limits), encode the pairing in a C++20 struct/enum so the compiler rejects mismatches at merge time.
5. **Dual-SKU first-class (`bmg_g21` + `bmg_g31`):** Never optimize a 32 GiB workstation card at the silent expense of 12–16 GiB cards (B580 / B50). Fixed staging/strip buffers and kernel defaults must respect per-SKU VRAM caps and compile with `0 B` spill on both `bmg_g21` and `bmg_g31`.
6. **Shift Left every recurring bug class:** Same review correction twice -> add a static check, C++ type, unit test, or debt ratchet (`tests/test_ratchet.py`), never another paragraph of prose.
7. **Serialize core merges, split build and review:** Keep integration batches small (`<= 2` branches; core files like `qwen4_model.cpp` / `l0_runtime.cpp` solo). Never self-approve a high-risk change; verify with an independent reviewer or live reproduction.
8. **Public-clean by default:** Zero private host paths, LAN IPs, credentials, PCI BDFs, or coding-agent attribution in commits, code, docs, or PR bodies.

## 2. Where the Mechanics Live

- Rule IDs & merge gates: `skills/xe-serve-contracts/SKILL.md` and `REVIEW.md`
- Roofline & scaling targets: `skills/project-goals/SKILL.md` and `perf/goals.json`
- Measurement & falsifying probes: `skills/empirical-research/SKILL.md`
