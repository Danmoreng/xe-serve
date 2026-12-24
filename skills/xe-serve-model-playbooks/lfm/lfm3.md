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
2. **Quantization:** BF16 exact reference → EXL3 **`mul1`** (`0 B` spill; `mcg` is rejected fail-closed) + W8A16 `lm_head` gated on KL vs BF16.
3. **Whole tool calling:** verify single/parallel calls, key order, reasoning split, `#203` truncation safety, and tool-choice prefill across Chat, Messages, and Responses.
