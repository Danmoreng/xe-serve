---
name: xe-serve-catch-up
description: Trigger when the user says 'catch up', 'catch me up', or 'modernize' on a stale xe-serve thread, branch, worktree, or pull request — checks live main/PR drift, audits 6 xe-serve conceptual-conflict surfaces, cleans up strictly by handle, and replies in a 15-second 4-block ELI5.
---

# xe-serve catch-up & PR modernization

> **Jump:** §1 Check live world state · §2A DROP (credit & GPU-safe) · §2B CONTINUE (6-point conceptual audit + rebase + 15s ELI5)

Re-enter a stale thread, branch, or pull request against **live `origin/main` and GitHub** with minimal cognitive load — never summarize "since the last chat message" without checking what changed on `main` around the work.

## 1. Check if the work is still needed

Run `git fetch --all --prune` and check live GitHub PR/issue state + `origin/main`:
1. Was this branch's PR already merged, closed, or superseded by another landed PR?
2. Does the bug or bottleneck still exist on `origin/main`, or did a shared primitive (`kernels/xe2_common.h`, `xe2_ops.cl`, `qwen4_exl3*.cl`, `src/xe_core/`) solve or obsolete it?
3. Is a collaborator or community PR already further along on the same fix?

Choose **DROP** only when obsolescence is clear. Choose **CONTINUE** when the work still matters or is borderline.

## 2A. DROP — preserve contributor credit & clean up strictly by handle

1. **Contributor credit first (HARD RULE):** never close an external contributor's PR unmerged while keeping cherry-picked code (`xe-serve-contracts §6` purple-merge rule). Close only *our own* superseded PRs/issues with a one-line reason (if deferring to an active teammate PR, leave the shared issue open and link our closed PR on theirs).
2. **Handle-only cleanup (shared-GPU safe):** stop task-started `xe-serve` servers, benchmarks, watchers, or background jobs **strictly by recorded task ID or PID after verifying `/proc/<pid>/cmdline`** — **NEVER** kill by port, binary name, or pattern (`pkill xe-serve`, `killall`, `fuser`), and **NEVER** remove or steal shared GPU lockfiles (`/tmp/xe-gpu*.lock`). Remove only disposable worktrees owned by this task; leave dirty user edits untouched; cancel active PR watches and standing schedules before settling/archiving.

## 2B. CONTINUE — 6-point `xe-serve` conceptual audit, rebase & 15-second ELI5

1. **Audit conceptual conflicts BEFORE rebasing** (*a clean `git rebase` does NOT prove an `xe-serve` diff still fits*):
   - **Kernel manifest & `_decode128` twins:** check `KERNEL_STEMS` / `OPTIONAL_KERNEL_STEMS` (`38` req + `16` opt = `54` modules, `114`/`162` files; canonical: `install.sh`) across `install.sh`, `src/hardware_doctor.hpp`, `Dockerfile`, and `kernels/build_all.sh` expected counts + `-D*_DECODE128_ONLY` prefix filters.
   - **Cross-PR semantic interactions (not caught by clean `git merge`):** check newly landed fused paths (e.g., `exl3_silu_down_b8_launch`) against intermediate-buffer hooks (LoRA `#431`), newly shrunk scratch buffers against every fallback launch (`#453`), TP2 P2P vs non-P2P `host_slab` stride parity (`#439`), per-rank TP2 snapshot isolation (`#441`), single-walk selector / paired `note_submit`+`note_finish` (`#441`), and orphan-pool `cur_bytes()` capture before `steal_from()` (`#356`).
   - **12-engine enum & feature parity (`G5`):** verify shared enums (`Exl3PrefillDtype`, `Q4KvFormat`, sampler filters) cover or fail-close across all **12** engines (`python3 tests/test_engine_parity_matrix.py`).
   - **Static & CI gates (`G1–G8`):** new `tests/test_*.{cpp,py}` wired in `tests/cpu_suites.py` (Gate 12) and tested under `--sanitizer asan`; `0` unguarded `sync()` in all `9` recorded decode bodies (`G2`); `0` warm-step heap allocs (`G3`); new headers `<= 900` LOC + `qwen4_model.hpp` containment (`G6`); `README.md <= 200` LOC.
   - **AOT `0 B` spill & portable SPIR-V (`G4`):** rebuild affected stems (`./kernels/build_all.sh`) if `.cl`/`.h` or compiler flags drifted (`0 B` spill on `bmg_g21`+`bmg_g31`, `0` `Float64` `.spv`).
   - **Exactness & QAT contract:** `ndiff = 0` greedy parity (`clamp_spec_accepted_tokens()` pre-commit); never drop activation precision below QAT contracts (`W4A4` banned on `W4A8`/BF16 models).
   - **Public hygiene:** zero private paths, LAN/VPN IPs, concrete PCI BDFs, or agent/tool attribution.
2. **Modernize or flag rewrite:** if the goal still holds but the design clashes with newer `main` primitives, **stop before pushing** and name the smallest rewrite. Otherwise rebase onto `origin/main` (in a disposable worktree if the active tree is dirty), check `git range-diff`, run **`xe-serve-contracts §8`**, and update with `--force-with-lease` against the pre-rebase head SHA.
3. **15-second ELI5 output (no commit logs, no diff play-by-play):**
   - **What this is:** one sentence on the problem/bottleneck and why it still matters on `main`.
   - **Where it's at:** PR/issue/branch link, conceptual-fit & rebase status, and static/CPU/silicon gate results.
   - **What's left:** 1–3 bullets on actual remaining blockers.
   - **Next step:** one concrete action or single decision, recommendation first.
