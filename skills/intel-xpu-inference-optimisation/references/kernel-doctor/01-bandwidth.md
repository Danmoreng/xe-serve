# 01 Memory bandwidth

**You see:** measured time <= 1.25x `bytes / (sust_GB_s * 1e3)` (525 GB/s on B70; scale by SKU in `00-start.md`), and `memory_us >= xmx_us`.

Distinguish two metrics first:
- **Modeled unique BW** (`unique_bytes / time`) can exceed pin BW (608 GB/s B70) when L2 caches the buffer.
- **Physical DRAM BW** is bounded by GDDR6. Tuned `M=1` streams in `xe-serve` report 560-574 GB/s (above 525 GB/s copy bench).

**Why:** every uncached byte crosses GDDR6. Faster ALU cannot beat a full memory bus. Misaligned 16B loads split into extra transactions. Narrow GEMM tiles pull too many L2-to-L1 bytes per MAC.

**Prove it:**
1. Time a variant with identical loads and minimal ALU. Similar time confirms memory is the bound.
2. If modeled BW exceeds pin BW, flush L2 or cycle buffers to separate L2-hit speed from cold DRAM.

**Attack (IF / THEN):**
- IF an intermediate is written then immediately read -> fuse producer and consumer (check `03-launch.md` and `11-contradictions.md` so fusion adds no spills or barriers).
- IF workgroups re-read the same buffer -> remove re-reads (`07-redundant-work.md`).
- IF loads are scalar or unaligned -> align row strides to 16 B; load `uint4`, `ushort8`, or value-returning 2D block reads.
- IF a large GEMM is L2-to-L1 bound -> widen WG tile (`64x128` -> `128x256` or `256x256`), swizzle L2 (`PANEL_N=8`), and keep slices inside L2 (`<= 12 MiB` on 24 MiB L2; `XE_WY_SUB=512`).
- IF storage exceeds quality needs -> use INT8, INT4, or ManifoldKV under a declared quality lane (`08-wrong-output.md`).

**Do not:**
- Do not repack AoS to SoA without proving load-width bound. Single observation (scope: IQ3_XXS, B70): aligned 16B SoA at 256 GRF lost to 128-GRF AoS. Revisit when a load-width probe wins.
- Do not use bank-conflicted SLM LUTs for dequant (up to 4x slower than register bit-unpack). Revisit only for conflict-free or register-shuffle tables.
- Do not use stride-3 register regions (Xe2 ISA note: strides are powers of 2; stride 3 lowers to scalar moves).
- Do not micro-tune a stream already at >= 90% of practical DRAM BW; cut bytes moved instead.

**Measured evidence:**
- Misaligned 16B loads: 2.3x-4.7x slowdown (Strata, B70).
- Fused W4A8 MoE prefill (`gate_up+SiLU+FWHT128+ActQ`) removed 10.24 GB/8K chunk: +212.9 tok/s 8K prefill to 11,588 tok/s (`xe-serve` v0.10.0, Qwen4-35B-A3B, 1x B70, `ndiff = 0`).
- `qwen4_i8_row_w8a8_prefill` 256x256 + `panel_n=8`: 110.3 -> 101.3 ms, +143.2 tok/s 8K prefill (`xe-serve` v0.10.0, 1x B70, `ndiff = 0`).
- L2-cached modeled BW: `qwen4_moe_gather_bf16` hit 743.3 eff. GB/s (122% of pin) on 9.4 MB (`xe-serve` v0.11.0 standalone harness, 1x B70).
