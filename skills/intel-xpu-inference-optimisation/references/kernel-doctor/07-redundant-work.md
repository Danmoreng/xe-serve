# 07 Redundant work (re-reads, repeated transforms, sliced batches)

**You see:** `loaded_bytes / unique_bytes > 1.1`, a shared transform run inside every GEMM tile, a kernel reading input twice, silent dtype casts, or a batch split into extra weight passes.

**Why:** the fastest byte is the one never read. Tuning ALU inside a kernel that reads weights 2x-8x or recomputes a transform 352x attacks the wrong layer.

**Prove it:**
1. Compute `amplification = (WGs * bytes_loaded_per_WG) / unique_bytes` per input buffer. Above 1 means re-reads.
2. Check dispatch logs for sliced batches (`M = 3` as `2 + 1`, `M = 9..16` as two `M = 8` calls) and silent FP32 casts.
3. Check whether every subgroup in a WG prefetches or loads identical rows.

**Attack (IF / THEN):**
- IF batch `M` is sliced across weight passes -> write one single-pass kernel for exact `M` without padding or splitting.
- IF all subgroups in a WG load/prefetch identical K/V or activation rows -> share via SLM (if reuse > barrier cost) or assign 1 SG per row-slice to prefetch into L1.
- IF norm, quant, or FWHT reads input twice (max/sum pass, then write pass) -> register-cache blocks across the reduction (single pass up to `K <= 10240`).
- IF a shared transform (FWHT) runs inside every 32-col GEMM WG -> hoist it once before the GEMM (~352x redundancy removed).
- IF `lm_head` or norm casts weights to FP32 per step -> remove cast; use native BF16/INT8 with FP32 accumulators.
- IF an optional output pointer is null -> skip its reduction, barriers, and writes (`xe-serve` v0.11.0 P2P fused HC AR).

**Do not:**
- Do not dispatch a 1-token decode kernel for multi-thousand-token prefill (Strata peer GPU ran 1-token SG32 decode for 4K prefill: ~128x reads + 656 syncs). Revisit: never.
- Do not leave hidden fallbacks unmonitored (e.g., `M > 8` falling back to slower kernels).

**Measured evidence:**
- Single-pass `M = 9..16` MoE + HC verify (`xe-serve` v0.11.0, Qwen4-35B-A3B-XeBit4.9, 2x B70, `ndiff = 0/255`): fresh C++ 335.7 -> 379.8 tok/s (+13.1%), refactor 502.1 -> 535.3 tok/s.
- Removing 8x K/V re-reads in `q4df_block_attn_xmx_bf16` (`xe-serve` v0.10.0, 1x B70): +9.1% CLI 8K, +15.3% C=2 short, +28.8% C=2 6.4K.
- Deduplicating Xi8 prefetches in `qwen4_moe_w4a8_tile128` (`xe-serve` v0.10.0, offline ISA): L1 traffic 136 -> 52 KiB/WG/k-block.
- Removing FP32 `lm_head` cast (`DNR-042` / vLLM PR #69186, Inkling 2 Mini, 1x B70): +38.7% to +42.1% decode, -30% J/tok, +1.22 GiB KV.
- Fixing Strata peer-GPU 1-token prefill fallback (2x B70): 20,607 -> 22.7 ms (907x).
- Single-pass `qwen4_actq8_rows` / `fused_fwht128_actq` (`xe-serve` v0.10.0): cut ~2% prefill double-read overhead.
