---
name: xe-serve-speculative-decoding
description: Use when working on speculative drafters or verify loops — covering 1207/Gemma MTP, Muse/Qwen/Gemma/Nemotron DFlash-2, Glimpse v1, qwen4_tree, Layer-45/Depth-3 MTP, DSpark, SoloSpec, SuffixDrafter, #189 clamp, SpecAdaptiveBackoff, and TP2 swarm.
---

# xe-serve speculative decoding

> **Jump:** §1 Drafter map · §2 Six non-negotiable exactness laws (incl. `qwen4_tree`) · §3 Replay, compact heads & `--tp 2` swarm

Speculation is strictly proposal-only: greedy verification must match serial greedy token-for-token (**`ndiff = 0`**), and sampled verification must use the exact rejection samplers in `src/sampler.hpp`.

## 1. Unified drafter map

| Drafter | Primary files | Family & memory/depth contract |
|---|---|---|
| **`1207` / `26B-A4B` MTP** | `src/qwen4_model.*`, `src/gemma4_mtp.*` | `--mtp-weights` / `--mtp-model` (`--mtp-k 0..7`). `10–16 GB` Arc winner (`11` MoE slots / `~0.5 GiB` on Qwen4); `Gemma-4 26B-A4B` Assistant (`#110`) shares target KV. |
| **DFlash-2, Swarm & `qwen4_tree`** | `src/qwen4_dflash2.*`, `src/muse_glimmer_model.*`, `src/qwen3_dflash2.*`, `src/gemma4_dflash.*`, `src/nemotron_h_dflash.*`, `src/qwen4_swarm_scheduler.hpp`, `kernels/qwen4_tree_kernels.cl` | Block drafting (`B=2..16`; Muse Glimmer `K=1..15` w/ `K=11` `1×` & `K=15` `--tp 2`, raw `umult=1.0/ucap=0.0` target logits & `swa_ring_cap = 2048 + prefill_chunk_cap`; Gemma-4 `<= 8`; NemotronH `serve --dflash` `> ~25%` accept, serial only, and it keeps the SSM `LineagePrefixCache`: a `has_spec` lineage restores target and drafter together via `rewind_to()`). `C=16` swarm slices `<= 32` rows into `<= 16`-row passes; optional `qwen4_tree` (`#146`) verifies 1-fork trees `< pos 2051`. |
| **Glimpse v1** | `src/qwen4_dflash2.*`, `src/qwen4_swarm_scheduler.hpp` | W4A16/AR32/causal-open Qwen4 block drafter (`B=16`, `K<=15`, `compact-int8-inplace` head, fused multi-slot propose). |
| **Layer-45 MTP + SoloSpec** | `src/glm5_spec.hpp`, `src/glm5_mtp_seq.hpp`, `src/qwen4_solospec.hpp` | GLM-5.3 (`--mtp-k 2`, `XE_GLM5_MTP_CONF=0.0`, default-ON `M=1..16` `M`-invariant MLA XMX `#199` + GPU top-64) & Qwen4/180B zero-alloc `--solospec` / `--solospec-k 1..15` (`#160`). |
| **Depth-3 MoE MTP** | `src/nemochonk_model.*` | Mistral 5 / NemoChonk built-in `--mtp-k 2..3` (default-ON small-M grouping; `XE_NC_MTP_CONF=0.50` lossless on 3-tier; **Adaptive MTP occupancy gating `#392`** keeps drafts active without starving shared slots and enforces accepted-draft-EOS `ndiff = 0`). |
| **DSpark** | `src/inkling2_dspark.*`, `src/deepseek_v41_model.*` | Inkling-2 (`--dspark 1..7`, `C=1` `#126`) & DeepSeek-V4.1 (`--dspark 5` optimal on offload; strict `S=1..16` `M`-invariance `#174`; never `10` on `64 GB` RAM). |
| **Suffix / Adaptive-K / Turbo** | `src/drafter.hpp`, `src/qwen4_adaptive_k.hpp`, `src/structured_speculative.hpp` | Bounded O(1) open-addressed `SuffixDrafter` (`0` VRAM, `0` allocs); `XE_ADAPTIVE_K_U=1` expert-union stopping; `XE_STRUCTURED_SPEC=1` grammar jump-forward (`M <= 8`). |

## 2. Six non-negotiable exactness invariants

1. **Greedy `ndiff = 0` parity:** verified on the exact model, quant, KV format, context depth, concurrency, and TP/PP mode (`XE_G4DF_BATCH_VERIFY=1` and `XE_MOE_CPU_COLD=1|fast` sit outside).
2. **`M`-invariant verify rows (`kMaxSingleVerifyM = 16`):** row `r` runs identical arithmetic alone or batched (`exact_m1` via `q4_verify_exact_m1` / `q4_spec_draft_cap` in `src/qwen4_verify_rows.hpp`; direct register-unpack `mg_q4_xmx_m16_i8_*` on Muse Glimmer; grouped XeBit3 verify `#145`). Test `C = 2..32` vs `C = 1`.
3. **One RNG draw per position & certified top-64 nucleus (`#399`):** `Sampler::verify_draft_token` (point-mass) / `verify_draft_token_dist` (Leviathan/Chen residual); proposals never leak future state. For `top_k = 0, top_p < 1` nucleus models (e.g. NemoChonk `262,144` vocab), wire **`Sampler::sample_nucleus_with_probs`** + **`Sampler::verify_draft_nucleus`** (`gpu_nucleus` in `src/main.cpp`): bit-exact against full-row with automatic 0-RNG-draw fallback when top-64 mass does not certify the nucleus (`+32.0%` `--tp 2 --mtp-k 2` `103.09 → 136.09 tok/s`, `+33.3%` `--mtp-k 3` `84.71 → 112.94 tok/s`, identical sampled hashes).
4. **Pre-commit clamp (`#189`) & sampled EOS-before-`++acc`:** call `clamp_spec_accepted_tokens()` (`src/spec_adaptive_backoff.hpp`) **BEFORE** `commit_verify`, recurrent-state commit, rollback, drafter tap ingestion, or prefix-cache append (`n_commit = 1 + d`); check `eos.count(drafts[d])` **before** `++acc` in sampled loops (no duplicate EOS under `--ignore-eos`); invalidate live prefix state on stop-string/callback halts.
5. **History-only `SpecAdaptiveBackoff`:** cool `K -> 0` on `4 -> 8 -> 16 -> 32` probe intervals from pre-round committed history (`XE_SPEC_NO_BACKOFF=1`; calibrate `collapse_rate=0.04, recover_rate=0.065` when `dflash_k >= 4` on dense `B=16` assistants), still feeding target taps on cooled steps when required (Inkling-2 DSpark).
6. **Tree-verify physical-KV, sparse-boundary & sidecar-race laws (`qwen4_tree`, `#146`):**
   - **Physical vs logical KV extent:** `positions` holds logical depths (`positions[M-1] = pos0 + 2` on a 2-tok fork), while KV kernels write physical slots `pos0 .. pos0 + M - 1`. Always size `ensure_slot_kv_capacity`, `max_seq`, and `depth_bucket` from physical **`pos0 + M - 1`** (using `positions[M-1]` faults into unmapped VMEM across `2 MiB` boundaries!).
   - **Dense-only regime (`pos0 + M - 1 < first_sparse_pos = 2051`):** gate both scheduler (`use_tree_step`) and engine below `2051` so sparse QSA never falls through and reads spine KV (`positions[m]`) for fork nodes.
   - **Zero concurrent WG sidecar races:** index only spine rows (`M - 2`) into `idx_raw_k_ring`/`idx_k_pool` during verify, stash fork `iqk` in `d_tree_fork_iqk_`, and repair accepted fork rows exclusively in `promote_tree_fork()`.
7. **Batched selector, adaptive-K & small-VRAM `M`-invariance laws (`#441`, `#455`, `#457`):**
   - **Single selector walk:** run `dflash_finish_selector()` **once** per step (never once inside `dflash_propose_shard()` and again in `propose_batch()`, which advances the RNG twice).
   - **Paired cost hooks, span bounds & row cap:** always pair `verify_cost.note_submit()` with `note_finish()` (otherwise `drafting_slots()` never resets and disables per-slot `choose()` after step 1); pass `std::span<const float>` for per-slot confidences (a slot's `conf` vector shrinks to the prior step's `k < K` and over-reads under raw `const float*`); enforce `sum(k_s + 1) <= 64` in joint-admission policies.
   - **Small-VRAM `M`-invariance & startup gating:** verify `ndiff = 0` when small-VRAM budgets alter `exl3_dec_sk_max_part_bytes` K-splits at `M=16` (`#455`), and fail closed at startup on incompatible KV/prefix flags (`XE_KV_ZEROCOPY_PREFIX=1` + `--dflash`, `#457`).
8. **Muse Glimmer DFlash-2 tree verify & lossless coupled Gumbel-Max (`src/muse_tree_spec.hpp`):**
   - **Lossless `T > 0` coupling (`XE_MUSE_COUPLED_GUMBEL=1`):** stateless SplitMix64 `Gumbel(0, 1)` keyed by `(seed_key, abs_pos, tok_id)` preserves the exact target marginal `Pr[argmax(log p + G) = v] == p(v)` at `T > 0` (`top_k <= 64` via `forward_topk_tree`) while making `M = 1` serial (`XE_MUSE_DFLASH_SERIAL=1`) and branching tree verification bit-exact (`ndiff = 0`).
   - **Never pair un-coupled linear drafts with coupled Gumbel-Max equality checks:** independent draft sampling drops acceptance to collision probability `sum q(v) p(v)` instead of maximal coupling; keep `XE_MUSE_TREE_WIDTH=0` on standard Leviathan/Chen rejection sampling (`verify_draft_token_dist_topk`) and enable coupled Gumbel-Max with coupled tree drafting (`XE_MUSE_TREE_NOISE=1`).
   - **Quant-aware tree width cliff:** default `XE_MUSE_TREE_WIDTH=15` (`M = 16`) on EXL3 `mul1` (above `M = 16`, EXL3 falls off fused decode kernels onto prefill kernels), `23` (`M = 24`) on Q4 / NVFP4 / BF16.
   - **1-launch compaction & indexed tap gather:** commit `clamp_spec_accepted_tokens()` BEFORE `compact_kv_tree()` + `rollback_kv()` + `dflash_ingest_tree_path()`; skip both compaction and indexed gather whenever `needs_compact(n_commit)` is false.

## 3. Replay, compact heads & `--tp 2` swarm

- Decouple drafter replay (`Qwen4DFlash2::use_graph_`, `MuseGlimmerModel::df_propose_graphs`) from target `use_graph_replay_` / `fwd_graphs`; use `16`-row block-aligned compact heads (`dflash_vocab_map.i32` / `compact-int8-inplace`, never `2 GB` BF16). On Muse, keep `pos0` and tree `depths`/`anc_mask` in device `MuseStepMeta` (`264 B`) so one recorded graph per `(M, all_logits)` serves all context positions and both linear and branching trees.
- **`--tp 2` DFlash-2 / Glimpse swarm (`v0.17.0`):** default ON (`2..16` slots, shared weights, `q4_dflash_commit_count()`, `XE_NO_TP2_SWARM=1` rollback); optional `XE_DFLASH_TP=1` shards drafter weights (`B=16` fails closed on 8-row AR). Always disclose `(K, M, C)` alongside real-sampling `tok/s`.

**CPU tests:** `test_spec_adaptive_backoff_cpu`, `test_spec_commit_clamp_cpu`, `test_qwen4_verify_rows_cpu`, `test_qwen4_solospec_cpu`, `test_muse_glimmer_cpu`, `test_muse_tree_spec_cpu`, `test_glm5_spec_cpu`, `test_dspine_b16_cpu`, `test_qwen4_swarm_scheduler_cpu`, `test_xedraft_contract_cpu`, `test_qwen4_dflash2_tp_cpu`, `test_dflash_vocab_map_cpu`, `test_structured_speculative_cpu`, plus **`xe-serve-contracts §8`**.
