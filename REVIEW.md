# REVIEW.md — `xe-serve` Code Review Contract

Rules that can be checked are checked automatically (`tests/audit_static.py`, `tests/test_ratchet.py`, `tests/cpu_suites.py`, `Kernel 0-spill gate`). Human and AI reviewers spend their attention on what machines cannot prove: correctness under real hardware, lossless inference at long contexts, silent fallbacks, and risk.

## 1. Risk Tiers

Risk is a property of the change, never the author.

| Tier | Touches | Required Proof Before Merge |
|---|---|---|
| **low** | Docs, comments, typo fixes, read-only scripts, isolated tests | `CI Verdict` green + description filled in |
| **medium** | Scoped `src/` helpers, HTTP/protocol, CLI/tools, tokenizer | `CI Verdict` green + unit test in `tests/cpu_suites.py` + `CHANGELOG.md` + `## How to revert` |
| **high** | `kernels/*.cl`, quant/KV formats, speculative verify, batch/TP/PP/EP, DMA/VMEM, `Dockerfile`, `install.sh`, `.github/workflows/` | All `medium` checks **plus** dual-SKU `0 B` spill under pinned release `ocloc`, **long-context `ndiff = 0` receipt** (`8K -> 128K+`), and real-sampling `T > 0` measurement if claiming speed |

## 2. Merge Blockers (`blocking`)

1. **Missing long-context `ndiff = 0` receipt (`XS-PAR-01`):** Any PR touching `src/` or `kernels/` that can affect logits, tokens, KV cache, attention, MoE routing, speculation, or batch/TP execution **must** include a `## Long-Context Lossless Parity (ndiff = 0)` receipt from `tests/xe_exact_parity_harness.py --long-context` (covering `8K -> 128K+`, greedy + real `T>0` sampled, thinking OFF & ON) or an explicit `N/A: <reason>`. Short 64-token greedy checks never clear this blocker. **Linear rejection-sampling clause:** For uncoupled Leviathan/Chen rejection sampling (`min(1, p/q)`) where a change alters proposal `q` or adaptive-`K` draw counts (unlike position-keyed Coupled Gumbel-Max), trajectory `ndiff = 0` vs serial at `T > 0` is waived provided: (a) greedy `ndiff = 0` passes `100%` across `8K -> 128K+` (thinking OFF & ON) on all axes, (b) exact rejection/residual law (`min(1, p/q)`, `(p - q)_+`) and KV/state rollback invariants are verified unchanged, and (c) the full `8K -> 128K+` `T > 0` run receipts (every mismatch published, zero hangs/corruption, plus real `T > 0` acceptance rate & AB/BA `tok/s` vs `main`) are included.
2. **Kernel register spill or unverified pack (`XS-KRN-01`):** Any kernel change must compile with `0 B` spill on both `bmg_g21` and `bmg_g31` under the pinned release toolchain (`docker build --target kernels --build-arg BUILD_KERNELS=local`).
3. **Silent fallback off XMX or fail-open config (`XS-FBK-01`, `XS-ENV-01`):** New `try_get_kernel(...)` sites that fall back to scalar/non-XMX paths silently, or raw `getenv(...)` sites that fail open on invalid values, are blocked (also ratcheted by `tests/test_ratchet.py`).
4. **Quality-degraded or opt-in speed claims (`XS-BENCH-01`):** No `--greedy` (`temp=0`) speed headlines, no uncalibrated `W4A4` / lower-precision activation cheats, no `--vram-cap` runs passed off as native silicon, and no opt-in-only flags marketed as default breakthroughs.
5. **DMA / VMEM / RAII safety (`XS-DMA-01`):** Freeing/reusing host buffers before `l0_.sync()` after `l0_.h2d()`, sub-offset (`offset > 0`) `zeVirtualMemMap` slices, `> 4 GiB` `alloc_imported_host()`, missing `abort_record(cl)` on failing captures, or throwing destructors without `noexcept(false)`.
6. **Ratchet regression:** `tests/test_ratchet.py` fails if debt counts rise above `tests/ratchet_baseline.json`. The baseline may only shrink.
7. **Hygiene & provenance (`XS-HYG-01`):** No private host paths, LAN IPs, credentials, or AI attribution in commits, code, or PR bodies. Never cherry-pick and close a community PR unmerged (preserve `refs/pull/<N>/head` ancestry).

## 3. Severity Policy & Convergence

- Label findings **`blocking`** (violates §2 or breaks behaviour), **`important`** (missing test, canonical-source violation, unclear revert), or **`nit`** (style only — never blocks).
- **One to two rounds maximum** (three hard cap). Split build and review (no self-review on `high` tier). From round two, review only the new diff. Report the **class** of bug once so every instance is fixed in one pass. Never re-report a resolved finding.
- An agent approval is not a human approval and covers one commit SHA only.
- **Same correction twice -> add a check, not a sentence.**

## 4. Human-Only Decisions

- Merging to `main` on `high` tier PRs, changing release pack SHA / `Dockerfile` pins, changing wire formats (`XEP3 v1`, `P4DX v1`), deleting public CLI flags, and approving first-time contributor CI runs when no `CI_APPROVER_TOKEN` is configured.

## 5. Ignored Paths (Low Reviewer Signal)

- `CHANGELOG.md` formatting nits, generated `.bin`/`.spv` blobs (verified by SHA-256 and `Kernel 0-spill gate`), and vendored `docs/reference/intel-xpu-inference-optimisation/` (verified by `./tools/sync_xpu_skill.sh --check`).

## 6. Recurring-Issues Log (Seeded from Repo Audit)

- Unprotected `main` + self-merges with red `static-and-cpu` (5 merged PRs) -> add branch protection requiring `CI Verdict`.
- No kernel compile gate in CI -> trunk drifted to a `256 B` spill under release `ocloc 26.44` (`qwen3_gdn`, fixed by PR #542) -> added `Kernel 0-spill gate`.
- First-time contributor CI silently stalled (`14` open PRs, oldest 10 days) -> added `ci-watchdog.yml` + `ci: approval needed` label.
- Batched/TP/verify paths drifting from serial (~40/195 changelog fixes) -> added `--long-context` ladder in `tests/xe_exact_parity_harness.py` + `XS-PAR-01` gate.
- `547` `try_get_kernel(`, `502` `getenv(`, `57` `barrier(`, `14` `ZE_EVENT_POOL_FLAG_HOST_VISIBLE`, `4` `zeEventHostReset(`, and `7` `zeCommandQueueSynchronize(` sites in `src/` (+ `0` unguarded `double` in `kernels/*.cl`) -> locked via comment-stripped `tests/test_ratchet.py`.
- Rebase churn (`59%` of external PRs), missing `CHANGELOG.md` (`27%` of `src/` PRs), missing tests (`17%`) -> flagged by `pr-triage.yml` sticky comment.
- Bloated/contradictory agent docs (`AGENTS.md` ~8.3K tok/turn, stale pack/engine counts) -> slimmed `AGENTS.md` + rule-ID `skills/xe-serve-contracts/SKILL.md`.
