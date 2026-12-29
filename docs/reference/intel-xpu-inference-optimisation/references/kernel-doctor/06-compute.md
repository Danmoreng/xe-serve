# 06 Compute, XMX (DPAS), and unpacking

**You see:** a large GEMM or multi-row attention far above `xmx_us` (`flops / 80e6` on B70, scaled by `cores / 32` on `bmg_g21`), or scalar/SIMT math inside a matrix loop.

**Why:** Xe2 XMX (`DPAS`) peaks at ~157 TFLOPS BF16 (~75-85 practical on B70) and 367 TOPS INT8 `s8 x s8`. Vector FMA is much slower. Xe2 has NO FP8 or FP4 DPAS: those are storage formats unpacked in registers. Tile padding, slow unpack, L2-to-L1 traffic, or exposed epilogue loads starve XMX.

**Prove it:**
1. Feed pre-unpacked BF16/INT8 weights into the same kernel. Much faster -> unpack-bound.
2. No change -> check L2-to-L1 B/MAC (`(tile_M + tile_N) / (tile_M * tile_N)`), operand copies (`04-registers.md`), re-reads (`07-redundant-work.md`), or epilogue loads.

**Attack (IF / THEN):**
- IF large GEMM or `M >= 2` attention uses SIMT -> move to XMX DPAS.
- IF `M = 1` quantized GEMV stalls on shift chains -> use 128-GRF `dpas.8x1` + SWAR unpack.
- IF `M = 1` GQA pads 1 query into 16 rows (81% waste) -> pack `R = G * M` rows into 8-row DPAS (ESIMD `PagedXmx<M>`), OR SIMT at `M = 1` and DPAS at `M >= 2`.
- IF W4/W3 unpack stalls ALU -> 3-op branch-free integer SWAR unpack (0 carry, 0 SLM).
- IF prefill GEMM stalls near ~1/3 peak -> widen WG tile (`128x256` or `256x256`, `Local=512`), share weights across 4 M-SGs in L1, deduplicate prefetches (1 SG/slice), and hoist epilogue scale/bias loads out of store branches (`qwen4_moe_w4a8_dpas_tile256_bf16`, `xe-serve` v0.11.0).
- IF BF16 XMX is full -> INT8 `s8 x s8` DPAS (only exposed 2x shipping compute path; INT4/INT2 DPAS is ESIMD-only and needs 4-bit activations). Declare quality gate first.

**Do not:**
- Do not decode with shuffles + scalar math (`DNR-029`: EXL3 probe 28.7x-62x slower than TensorFold INT4). Revisit with DPAS >= 0.95x INT4 GB/s.
- Do not use W4A16 Digit-DPAS for dense prefill when W4A8 passes quality (`DNR-052`: 1,384 vs 2,393 tok/s 8K, vLLM plugin v0.5.0, B70). Revisit if 0.15% PPL gap dominates.
- Do not ship serial sub-3-bit trellis (`DEC-001`: FITQ V=2 hit 64-step ALU wall, 77.1 vs 106.6 TF @ M=512, worse Code KL). Revisit with parallel `<= 7 ops/wt` >= 100 TF.
- Do not add `XMX_I8` on a bandwidth-bound path (`DNR-043`: Strata `HY4S_XMX_I8=1` gave 0 gain).

**Measured evidence:**
- `xe-serve` v0.6.0 B70 (`DEC-006`): `dpas.8x1` XeBit3 GEMV 299.5 -> 513.2 GB/s (+71.4%, 0 spill).
- vLLM XPU B70 Inkling: CUTLASS MoE ~93 -> ~25 ms (57.2 -> 80.4 tok/s); ESIMD `PagedXmx<M>` 1,025 vs 1,407 us SIMT at 256K (+12%/+19%/+33% at 64K/128K/245K).
- `llama.cpp` SYCL B70 (`DNR-019`): `q8_0`/`q4_0` DPAS flash-attn 22.3/23.9 vs `q5_0`/`q4_1` 10.5 tok/s @ 64K.
