# 05 Barriers, local memory (SLM), and collectives

**You see:** `barrier()` in hot loops, `__local` arrays for small reductions or unshared staging, high SLM load counts, or cross-GPU/cross-engine sync stalls.

**Why:** a barrier stops the whole WG for its slowest subgroup. Xe2 has 128 KiB banked SLM/Xe-core; same-bank hits serialize. SLM staging wins only when multi-consumer reuse beats write + barrier + read cost. On PCIe x8/x8, B70 has no peer atomics; cross-engine L0 event chains can hang on some drivers.

**Prove it:**
1. Time a timing-only variant with `barrier()` removed (wrong output). The delta prices sync cost.
2. Compute `consumers_per_staged_byte`. If `<= 1`, SLM is overhead.
3. Count SLM load/store messages per subgroup in ISA.

**Attack (IF / THEN):**
- IF reduction fits 1 subgroup (`<= 16` or `<= 32` lanes) -> use `sub_group_reduce_add/max` and `sub_group_shuffle`; 0 SLM, 0 barriers (e.g., 1 SG/head, `Local=16`).
- IF SLM has no cross-subgroup reuse (or L1 2D block reads cover it) -> delete SLM and barriers.
- IF SLM gives high reuse (e.g., 8 queries sharing K/V) -> double-buffer with 1 barrier/tile, pad 2D SLM arrays against bank conflicts, and store in **DPAS operand order** (1 block read vs 8 gathers).
- IF TP all-reduce stalls -> never use PCIe peer atomics or stock oneCCL on B70 (-45%..-71%); use peer-store or Write-Combined Host-USM posted writes with `memory_scope_all_svm_devices` fences and 128B-isolated flags.
- IF CCS->BCS events hang (`libze-intel-gpu1` 26.31) -> host-confirm CCS staging before queueing BCS copies (`xe-serve` v0.11.0).

**Do not:**
- Do not build persistent megakernels needing a global cross-core barrier (closed: no safe global barrier; clashes with 256-GRF tiles).
- Do not add SLM staging when reuse is low or GRF spikes (`DNR-018` ~5x slower; `qwen4_hc_up_w8a16_dec_fast_sk4_m8` regressed 1x/2x B70 decode via SLM barrier). Revisit only when reuse exceeds barrier + occupancy cost at 0 spill.
- Do not use peer memcpy + cross-queue events for TP2 (`DNR-032`: 38.7-44.2 us / 5,120 vals + segfault, TensorFold).

**Measured evidence:**
- Zero-SLM 2D-block-read `qwen4_bf16_gemm_xmx_fast`: M=4096 25.15 -> 14.44 ms, 1.74x (`xe-serve` v0.10.0, 1x B70, `ndiff = 0`).
- Double-buffered 32 KiB SLM in `q4df_block_attn_xmx_bf16` (8x reuse): +9.1% CLI 8K, +15.3% C=2 short, +28.8% C=2 6.4K (`xe-serve` v0.10.0, 1x B70).
- QSA XMX prefill v3 (26.2 KiB SLM, 2x occupancy): 173 -> 53.4 ms 8K, 255 -> 81.1 ms 32K (`xe-serve` v0.10.0, 1x B70).
- DPAS-order SLM in `qwen4_gdn_wy_recur_c64`: 144 -> 48 SLM loads, 24 -> 10 stores/SG/chunk (`xe-serve` v0.11.0, offline ISA + 262K CPU checks; GPU pending).
- Host-USM posted TP AR: 3.90 us/layer M=1 (`xe-serve` v0.11.0, 2x B70); peer-store TP2: ~19.9 us/160 KiB (TensorFold PR #3586, 2x B70).
