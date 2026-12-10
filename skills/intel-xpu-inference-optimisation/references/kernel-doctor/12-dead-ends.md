# 12 Closed dead ends (do not repeat without trigger)

Check before coding. Format: **ID — arm:** measured loss (engine, model/kernel, hw, ver); cause; *revisit when*.

- **DNR-018 — Wide 256-lane SLM K/V staging:** 46.6->9.0 tok/s at 32K, 115.9->77.5 at 68 (TensorFold v1.2.4, 27B, 1x B70); suspected GRF spills; *revisit:* ISA proves 0 spill or DPAS replaces loop.
- **DNR-019 — `q5_0`/`q4_1` KV at depth:** 10.5 vs 22.3/23.9 (`q8_0`/`q4_0`) @ 64K (`llama.cpp` SYCL #31125, 27B, B70); misses DPAS flash-attn; *revisit:* SYCL flash-attn adds them.
- **DNR-020 — NEO direct submit OFF:** -6% 1x, -17%..-23% TP2 (TensorFold, B70, CR 26.05); every submit = ioctl (23->544); *revisit:* driver changes submit path.
- **DNR-029 — Non-DPAS shuffle EXL3 probe:** 28.7x-62x slower than TensorFold INT4 (B70); 4 shuffles + scalar, no XMX; *revisit:* DPAS EXL3 >= 0.95x INT4 GB/s.
- **DNR-030 — Microbench `XPU_GU_WIDE64` (NOT split-KV):** -1.07%..-1.94% across 8 live cells, other GEMMs -0.6%..-6.1% (TensorFold, B70); missed live critical path; *revisit:* live A/B wins.
- **DNR-031 — `SYCL_CACHE_PERSISTENT=1`:** 5/5 segfaults (DPC++ 2026.1, B70); persistent cache bug; *revisit:* newer DPC++ fixes it.
- **DNR-032 — TP2 peer memcpy + events:** 38.7-44.2 us / 5,120 vals + segfault (TensorFold, 2x B70); cross-queue event cost; *revisit:* driver fixes cross-device events.
- **DNR-034 — Drafting on launch-bound engine:** DSpark -31% (unpatched `llama.cpp` SYCL, Inkling, B70); extra work below byte floor; *revisit:* baseline nears byte floor.
- **DNR-043/044 — `HY4S_XMX_I8=1` & INT8 CPU-experts:** 0% gain, 18.59/17.86 tok/s (Strata, 2x B70); BW-bound; *revisit:* path becomes compute-bound.
- **DNR-046 — BF16 SWA ring for M=8 speed:** 1.95 vs 1.94 ms (vLLM XPU, Inkling, B70); M=8 SWA launch-bound; *revisit:* SWA becomes BW-bound.
- **DNR-047 — One-shot oneDNN SDPA > 64K:** 0.70x at 128K, 0.46x at 245K vs Triton (vLLM XPU, Inkling, B70); superlinear per-key cost; *revisit:* library fixes scaling; chunk `<= 8K`.
- **DNR-052 — Dense W4A16 Digit-DPAS prefill:** 1,384 vs 2,393 tok/s at 8K W4A8 (vLLM plugin v0.5.0, 27B, B70); 2 DPAS products vs 1; *revisit:* 0.15% PPL gap dominates.
- **DNR-056 — `lpt64n32` MoE tile on `I=512`:** failed to beat `tile64` spill-free (`xe-serve` v0.3.1, Qwen4, B70); GRF pressure; *revisit:* `I >= 1024` or cleaner IGC.
- **DEC-001 — Serial 2.5b FITQ V=2 trellis:** 77.1 vs 106.6 TF @ M=512, Code KL 0.313 vs 0.177 (`xe-serve` v0.6.0, 40L, B70); 64-step serial ALU wall; *revisit:* parallel `<= 7 ops/wt` >= 100 TF.
- **v0.11 decode regressions (`i8_dec_pf`, `HC_ROT`, `MOE_GU_HAD`, `SILU_ROW`, `sk4_m8`):** -3.0..-6.1 tok/s M=1, +0.24..+0.84 ms M=8 (`xe-serve` v0.11.0, 1x/2x B70); extra GRF or SLM barrier under replay; *revisit:* `<=` same GRF and 0 added barriers.
- **Persistent megakernels:** closed on Xe2 (no safe global barrier; clashes with 256-GRF tiles); *revisit:* hardware adds global WG sync.
- **L2 Design F — Direct Host-USM PCIe GPU reads for cold MoE experts:** -31% vs BCS copy + VRAM (`xe-serve` v0.14.0 audit, Qwen4 MoE, B70); PCIe read latency stalls Xe2 warps (whereas CPU AVX2/VNNI evaluation on write-back pinned RAM `L1` cuts PCIe H2D 46-57% and wins -4%..-10% ms/step under tight 10-12 GB VRAM + MTP); *revisit:* unified high-BW coherent memory (no PCIe stall).
- **Scattered in-place 32K `lm_head` reads on Xe2 DPAS layout:** up to 6.8x read amplification (`xe-serve` v0.14.0 drafter audit, Qwen4 INT8 DPAS `lm_head`, Xe2); Xe2 DPAS interleaves 16 vocab rows per 32 KB block, so scattered token IDs pull full 16-row blocks; *revisit:* only with 16-row block-aligned `vocab_map` (`<= 1.25x` read amplification).
- **Coupling drafter graph replay to target `use_graph_replay_`:** wastes ~83 eager launches (`0.3-0.5 ms/propose`) on every MoE-cache card (10-16 GB), `--pp`, and `XE_ADAPTIVE_K_U=1` (`xe-serve` v0.14.0, Qwen4 DFlash-2, Xe2); drafter never reads target MoE router outputs; *revisit:* never (keep drafter graph replay independent).
- **128-GRF forced compile on wide pointer-table XMX attention (`qwen4_ms_attn_gqa_xmx_d256_s1`):** 7,296 B register spill (`xe-serve` v0.14.0, Qwen4 multi-slot, `bmg_g21`/`bmg_g31`); wide XMX accumulators exceed 128 GRF; *revisit:* keep in 256-GRF module (0 B spill, requires `ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE`).
