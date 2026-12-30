# 14 Worked diagnoses: first guess wrong (Part B)

Two more real cases where a plausible optimization lost on hardware and forced a root-cause re-diagnosis.

## Case 3: Decode launch-diet fusion regressed live B70 speed (`xe-serve` v0.11.0, 2x B70)

- **Numbers in:** Qwen4-35B-A3B `M=1` decode issued **776-854 launches** (burning 0.75-0.83 ms, ~0.97 us/launch in intra-CL gaps); `M=8` verify issued **1,085 launches** (1.05 ms gaps).
- **Wrong first diagnosis:** "Fuse FWHT-128 into HC, MoE `gate_up`, and SiLU `row_decode`, and fuse split-K4 reduce into HC-up (`sk4_m8`) to eliminate 130+ launches per step."
- **Live A/B disproving it (2x B70, recorded command lists ON, 0 spill, bit-exact):**
  - `XE_HC_ROT_FUSE=1`: **-6.1 tok/s** M=1 serial, **+0.84 ms** M=8 verify.
  - `XE_MOE_GU_HAD_FUSE=1`: **-3.0 tok/s** M=1, **+0.24 ms** M=8 verify.
  - `XE_SILU_ROW_FUSE=1`: **-3.2 tok/s** M=1.
  - `sk4_m8` fused HC (1x & 2x B70): regressed decode and verify.
  - Even 4-WG fused Host-USM AR+HC split by batch size: **lost -1.8 tok/s** at M=1, **won -0.11 ms** at M=2..8.
- **True cause:** Under recorded command-list replay, each saved launch recovers only ~1 us, while extra live registers (GRF pressure) or an added SLM barrier (`sk4_m8`) reduce Xe2 wave occupancy across memory-bound decode kernels and cost more than the saved gaps.
- **Fix:** Revert regressing fusions to opt-in flags; ship 4-WG Host-USM fused AR+HC ONLY for `M = 2..8`. Keep launch-count reductions that do NOT raise GRF or add barriers.

## Case 4: Slow NVMe offload blamed on safetensors layout (`xe-serve` v0.6.0, 1x B70)

- **Numbers in:** Qwen4-35B-A3B-XeBit4.3 on 1x B70 with 4 GiB host RAM + Gen3 NVMe: cold expert reads took **2.4 ms/read**; 2K decode sat at **39.6 tok/s**.
- **Wrong first diagnosis:** "Safetensors file layout hurts NVMe streaming; pack a custom `.xec` container and read directly into `zeMemAllocHost` pinned buffers."
- **Test disproving it:** Reading into untouched `zeMemAllocHost` buffers got **slower**: **20.33 -> 24.91 ms**.
- **Probe:** Profiled `/proc/self/io` and per-phase timestamps across **48,945 `O_DIRECT` batches** (246.76 GB read).
- **True cause:** **74% of latency** (17.97 of 24.22 ms) came from Linux `VM_IO | VM_PFNMAP` first-touch page faults on `zeMemAllocHost` plus bounce copies — NOT safetensors layout.
- **Fix:** Keep standard safetensors files; read via `O_DIRECT` into aligned ordinary user pages pre-faulted and imported into Level Zero with `zexDriverImportExternalPointer` (`DEC-002`).
- **Result:** Cold read dropped **2.4 -> 0.734 ms** (**3.27x faster**, 2.77 GB/s = 94% of Samsung 980 Gen3 peak); 2K decode jumped **39.6 -> 93.1 tok/s** (**2.35x**, 98.7% hit, `ndiff = 0`).
