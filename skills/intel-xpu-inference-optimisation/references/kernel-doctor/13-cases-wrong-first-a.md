# 13 Worked diagnoses: first guess wrong (Part A)

Two real cases where the first plausible diagnosis failed a controlled test, and math revealed the true bound.

## Case 1: W8A8 prefill GEMM stuck at ~1/3 XMX peak (`xe-serve` v0.10.0, 1x B70)

- **Numbers in:** `qwen4_i8_row_w8a8_prefill` (Qwen4-35B-A3B, `64M x 128N` WG tile, `32M x 32N` SG tile) ran near ~1/3 of INT8 DPAS peak. ISA showed `sync.allwr` waiting on 8 W loads right before DPAS.
- **Wrong first diagnosis:** "W L2 latency is exposed; add software prefetch for W."
- **Test disproving it:** Adding W software prefetch alone moved time from **69.95 ms to 69.32 ms** (< 1%).
- **True cause (byte arithmetic):** A `64 x 128` WG tile pulls `(64 + 128) / (64 * 128) = 0.0234 B/MAC` from L2. At INT8 DPAS compute rate, that demands ~3.5 TB/s of L2-to-L1 traffic, saturating the L2-to-L1 pipe. Prefetch cannot increase L2-to-L1 bandwidth.
- **Fix:**
  1. Widen WG tile to `128M x 256N` (`Local=256`), then `256M x 256N` (`Local=512`, `64M x 32N`/SG, 4x L1 weight sharing), halving L2-to-L1 bytes/MAC to `0.0117` and L1 bytes/DPAS from 256 to 192.
  2. Add W register ping-pong (1 k32-step ahead) + deduplicated L1 prefetch (1 SG/row-half, 1 SG/col-pair) + `panel_n=8` L2 swizzle.
  3. Load `Xi8` tiles inside the consuming step via value-returning 2D block reads (avoiding IGC loop-carried operand copies).
- **Result:** `qwen4_i8_row_w8a8_prefill` dropped **110.3 -> 101.3 ms** (-8.2%); 8K prefill rose **11,607 -> 11,750 tok/s** (+143.2 tok/s); 32K +122.1 tok/s; 0 spill on `bmg_g21`/`bmg_g31`; `KL = 0`, `ndiff = 0/64`.

## Case 2: FP8 KV prefill 5.4x slower than BF16, then 64K OOM (vLLM XPU, 1x B70)

- **Numbers in:** Inkling 2 Mini at 64K context: FP8 KV Triton prefill took **256.6 ms** vs **46.8 ms** for BF16 (5.4x slower).
- **Wrong first diagnosis:** "FP8-to-BF16 conversion inside the Triton kernel is slow; replace it with branchless `uint8 -> bf16` bit-shifts inside the Triton tensor descriptor."
- **Test disproving it:** Time got **worse**: **256.6 -> 477.7 ms** (10x slower than BF16).
- **True cause (two layers):**
  1. 1-byte `uint8`/`fp8` 2D tensor descriptors break Xe2's 16-bit DPAS block layout.
  2. First fix (materializing active pages into dynamic `torch.empty((n_active, ...))` BF16 scratch) hit a second surprise: `UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY` at 64K despite **2.5 GiB free VRAM** — caused by PyTorch XPU caching allocator fragmenting across dynamic shapes.
- **Fix:** Allocate ONE fixed module-level `256 MiB` BF16 scratch buffer, slice `buf[:n_active]`, and run 64K Chunked-LSE merge.
- **Result:** 64K prefill dropped to **47.8 ms**, 128K to **46.4 ms** (**11x faster**), retaining 91-97% of BF16 prefill up to 512K with zero OOM to 496K.
