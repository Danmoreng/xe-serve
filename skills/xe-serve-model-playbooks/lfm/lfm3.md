# LiquidAI LFM3 (`1.7B`+) focused playbook

> **Jump:** §1 Architecture invariants · §2 Verified `1× B70` receipts · §3 Optimization & quantization rules

## 1. Architecture invariants

- **Layer cadence (`conv / conv / full / conv / sliding`):** read exact schedule from `config.json` fail-closed; test sliding-window boundaries (`W-1`, `W`, `W+1`) and short conv-ring speculative rollback explicitly.
- **Sandwich RMSNorm & per-head sigmoid gate:** fuse sandwich `RMSNorm + residual + RMSNorm` and attention epilogue gate only with exact scale/epsilon/reduction order; attention gate is **per head** (never per channel group).

## 2. Verified `1× Arc Pro B70` `v0.19.0` live receipts (`#385`, `T=0.1, K=50, rep=1.1`, `n=3` medians)

- **Native BF16 `LFM3-1.7B` + lossless `LFM3-1.7B-DFlash2`:** `4K` prefill (`4,114` tok) **`20,429.9 tok/s`** · plain decode **`134.87 tok/s`** (`3.50 GiB` VRAM) → `DFlash-2 K=15` **`182.16 tok/s`** (**`1.35×`**, `tau=1.65`, `17.3%` acc, **`4.14 GiB` VRAM**, `+0.64 GiB` drafter) · greedy speculative parity **`ndiff = 0`** (`128/128`, `drafted=450`, `accepted=81`, `tau=2.76`).
- **Launch:** `xe-serve serve --model <lfm3-1.7b-dir> --dflash <lfm3-1.7b-dflash2-dir> --dflash-k 15 --max-seq 32768` (engine parity waiver: `lfm3` EXL3 is not yet shipped).

## 3. Xe2 optimization & quantization priorities

1. **Launch-bound small-model regime:** recorded graph replay (including window boundary + depth bucket + single-sync in-graph top-K), `KernelDispatchCache`, fused sandwich norms, and `--int8-lm-head` dominate (`XE_L0_SPIN_SYNC=1` is noise when memory-bound).
2. **Graph/eager top-K & TS-MBU contract (Thread 5 fix):** `enqueue_step_body` records `lm_head` in `[TS-MBU]` for BF16 and `--int8-lm-head` weights. Graph replay (`use_graph_replay_ && !l0_.ts_enabled_ && M <= max_decode_batch_ && compute_lm_head`) caches top-K rows and makes `read_topk_logits` validate `rows <= graph_topk64_rows_` before reuse; eager `forward_batch` now stages top-K (when `want_topk`) in the same sync as `out_next_tok`, sets `graph_topk64_valid_/rows_`, and `read_top64_and_mass_batch` runs top-K + mass on one in-order list with one `sync()`. Clear both cache fields in `reset_state()` and at the start of every `forward_batch()`; never reuse a cache for more rows than the last forward produced. For penalized card sampling (`penalties_only_lower`, `top_k <= 64`) opt-in `XE_LFM3_PEN_TOPK=1` requests the in-graph top-64 row and uses `Sampler::sample_penalized_topk`/`verify_penalized_topk` (one full row on certification failure); Slot #7B measured it neutral/slightly slower (`152.0` vs `154.1` tok/s) so the default stays full-row and `Lfm3Engine::read_logits_row` supports the opt-in fallback. For nucleus sampling (`top_p`, `top_k=0`) one recorded verify graph per row count also runs the mass kernels and pins their D2H, so `read_top64_and_mass_batch` costs zero extra launches/syncs (`XE_LFM3_NO_MASS_GRAPH=1` rollback). `M <= 16` target/drafter linears default to `qwen4_bf16_gemm_xmx_fast` (`148.05 -> 152.1 tok/s`, +2.7%, identical output hash; `XE_LFM3_M16_FAST=0` rollback). `XE_SERVE_TS_PROFILE=1 XE_SERVE_TS_MBU_GBPS=608` now dumps LFM3 eager-path `[TS-MBU]` (108 rows; `lm_head` 97.39% MBU; 254 launches, gaps <= 0.28 ms per verify step).
3. **Multi-GPU scope:** LFM3 is BF16 single-GPU `C=1` DFlash only (`--dflash` rejects `--tp`/`--pp`/`--loop`/`--moecache`/`suffix`/`MTP`); do not assume TP/PP. Drafter `propose()` uses `execute_recorded` (sync per propose round) and eager fallback syncs; keep `target_.imm_dirty_` check before replay.
4. **Quantization:** BF16 exact reference → EXL3 **`mul1`** (`0 B` spill; `mcg` is rejected fail-closed) + W8A16 `lm_head` gated on KL vs BF16.
5. **Whole tool calling:** verify single/parallel calls, key order, reasoning split, `#203` truncation safety, and tool-choice prefill across Chat, Messages, and Responses.
6. **Tests:** `test_lfm3_cpu`, `test_ts_mbu_cpu`, `test_engine_parity_matrix.py`; keep the LFM3 EXL3 waiver in the parity matrix (BF16-only checkpoint family).
