# 04 Registers, spills, and compiler upgrades

**You see:** `spill_size > 0` in `.ze_info` on `bmg_g31` OR `bmg_g21`, or a 2x-5x slowdown after widening a tile, adding prefetch, or upgrading IGC/`ocloc`.

**Why:** each thread gets 128 GRF (64 thr/Xe-core) or 256 GRF (32 thr/Xe-core). Overflow spills to scratch memory inside the inner loop. Compiler upgrades unroll differently and create new spills. Carrying 2D-loaded tiles across loop iterations into DPAS forces IGC staging copies (`8 movs + sync` per DPAS pair).

**Prove it:**
1. Run offline CPU `ocloc` for BOTH `bmg_g31` AND `bmg_g21` with production flags. Read `spill_size`, `grf_count`, `simd_size` from `.ze_info`.
2. Inspect ISA for `spill`/`fill` and `mov`+`sync` blocks before `dpas`.

**Attack (IF / THEN):**
- IF `spill_size > 0` -> cut live accumulators or shrink the tile first.
- IF IGC over-unrolls -> add `__attribute__((opencl_unroll_hint(1)))` on inner tile loops.
- IF ISA copies DPAS operands -> load tiles inside the consuming iteration via value-returning `__builtin_IB_subgroup_block_read_flat_*` instead of private-array `intel_sub_group_2d_block_read_*` (`xe-serve` v0.10/v0.11).
- IF a tall prefill DPAS tile or small grid (`<= 32` small WGs) still spills at 128 GRF -> put it in a 256-GRF module (`-cl-intel-256-GRF-per-thread` / `-ze-opt-large-register-file`). Ship dual 128/256-GRF builds; never force 256 GRF globally on decode.
- IF a dead unreachable kernel spills after an IGC upgrade -> delete it (`DEC-005`/`DEC-012`: dead v1 `qwen4_qsa_xmx_prefill` spilled 13,504 B on IGC 2.42.6).
- IF SYCL `joint_matrix` spills -> drop `get_wi_data` or move to ESIMD.

**Do not:**
- Do not add manual prefetch or pipelining to 128-GRF decode GEMVs: manual prefetch spilled (39 -> 86 ms M=16), and `qwen4_i8_row_decode_pf` regressed live 1x/2x B70 decode via GRF pressure (`xe-serve` v0.11.0). Revisit only in 256-GRF prefill GEMMs or with proven free GRF headroom.
- Do not widen `moe_intermediate_size=512` MoE prefill tiles to `lpt64n32` (`DNR-056`, `xe-serve` v0.3.1). Revisit for width `>= 1024` or newer IGC winning live A/B at 0 spill.
- Do not accept a spill on `bmg_g21` because `bmg_g31` is clean (or vice versa).

**Measured evidence:**
- CUTLASS XMX without `-ze-opt-large-register-file`: 2x-3x slower (vLLM XPU, B70).
- SYCL `get_wi_data` spilled `joint_matrix`: 23.7 -> 70.6 ms, 3x slower (`icpx` 2026.1, B70).
- `q4df_block_attn_xmx_bf16`: 0 B on IGC 2.28 -> 768 B (`bmg_g21`) / 640 B (`bmg_g31`) at 128 GRF on IGC 2.41/2.43; moved to 256-GRF module at 0 spill (`xe-serve` v0.11.0).
- `qwen4_moe_w4a8_dpas_tile256_bf16`: `sub_group_broadcast` epilogue spilled 2,432 B; replaced by 8 uniform `vload8` at 0 spill (`xe-serve` v0.11.0).
- `DNR-018` (TensorFold v1.2.4, B70): wide 256-lane SLM staging dropped 32K decode 46.6 -> 9.0 tok/s (suspected register pressure).
