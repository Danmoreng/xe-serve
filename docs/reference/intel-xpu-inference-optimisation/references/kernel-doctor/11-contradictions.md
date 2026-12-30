# 11 Resolving contradictory Xe2 advice

Release-ordered notes look contradictory because the winner depends on regime, replay mode, and kernel class. Use the condition below.

## 1. Kernel fusion (win vs 0% vs regression)
- **IF** fusion removes multi-GB DRAM intermediates (prefill MoE, ActQ) OR eager launches without adding spills/barriers -> **fuse** (`xe-serve` v0.10.0 B70 MoE fusion -10.24 GB, +212.9 tok/s 8K prefill; vLLM Inkling CUTLASS MoE 93 -> 25 ms).
- **IF** replay is ON AND buffers are tiny -> **do not fuse** unless GRF and barriers stay flat AND live A/B wins (vLLM graph replay 0%; `xe-serve` v0.11.0 2x B70 decode `XE_HC_ROT_FUSE` -6.1 tok/s, `XE_MOE_GU_HAD_FUSE` -3.0, `XE_SILU_ROW_FUSE` -3.2, `sk4_m8` regressed).

## 2. 256-GRF vs 128-GRF (2x-3x win vs decode loss)
- **IF** tall DPAS tile spilling at 128 GRF, OR small grid (`<= 32` small WGs, fits 1 wave at 32 thr/core) -> **256 GRF** (CUTLASS without 256 GRF is 2x-3x slower; ESIMD `PagedXmx<M>` +12%/+19%/+33% decode; `q4df_block_attn_xmx_bf16` 0 spill on IGC 2.41+).
- **IF** memory-bound decode GEMV/glue with many WGs -> **128 GRF** (ship dual 128/256-GRF builds; never one global flag).

## 3. Prefetching (helps prefill vs 2x slower decode)
- **IF** 256-GRF tiled prefill GEMM using register ping-pong + deduplicated L1 prefetch (1 SG/slice) -> **part of winning prefill designs** (not isolated alone; W prefetch alone moved W8A8 only 69.95 -> 69.32 ms when L2-to-L1 traffic dominated).
- **IF** 128-GRF decode GEMV -> **do not prefetch** (39 -> 86 ms M=16 manual prefetch spill; `qwen4_i8_row_decode_pf` regressed live 1x/2x B70 in `xe-serve` v0.11.0).

## 4. Split-KV (-10%..-12% loss vs +3.7%..+4.5% win)
- **IF** static `constexpr` splits + sequential combine -> **loses live** (Triton vLLM XPU -10% to -12% at 64K-128K despite 1.4x-3.3x microbench; NOT `DNR-030`).
- **IF** runtime split grid + parallel combine + split count in graph key -> **wins deep context** (ESIMD +3.7% to +4.5% at 64K-128K; 128 splits won).

## 5. SLM staging (5x slower vs 3x faster)
- **IF** reuse `<= 1`, bank-conflicted LUT, or register pressure -> **skip SLM** (`DNR-018` ~5x slower; zero-SLM BF16 GEMM beat SLM 1.74x, `xe-serve` v0.10.0).
- **IF** high multi-consumer reuse (8 queries sharing K/V, or DPAS-order data block reads) with `<= 1` barrier/tile -> **double-buffered SLM** (`q4df_block_attn_xmx_bf16` +9%..+29%; QSA v3 3.2x).

## 6. DPAS vs SIMT (4.76x SIMT vs 2.7x DPAS)
- **IF** `M = 1` pads 1 query into 16 rows (81% waste) -> SIMT beats padded Triton (4.76x), OR pack `R = G * M` into 8-row DPAS (ESIMD `PagedXmx` beats both across `M = 1..8`).
- **IF** `M >= 2` (compute-bound) OR shift-bound M=1 unpack (`dpas.8x1`) -> **DPAS wins** (40.7 vs 109.8 ms M=8; XeBit3 299.5 -> 513.2 GB/s).
