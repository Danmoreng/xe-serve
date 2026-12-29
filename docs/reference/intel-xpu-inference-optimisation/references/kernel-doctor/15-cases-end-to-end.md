# 15 Worked diagnoses: end-to-end wins

Two real diagnoses following `00-start.md` from numbers in to verified result.

## Case 5: Speculative verify hitting a 2x weight-read cliff (`xe-serve` v0.11.0, 2x B70)

- **Numbers in:** Qwen4-35B-A3B-XeBit4.9 `C=1` DFlash-2 (`K = 15`, `M = 16`, W4 drafter + 32K vocab map) ran **335.7 tok/s** on fresh C++ code and **502.1 tok/s** on refactor (serial 159.3 tok/s).
- **Diagnosis (`07-redundant-work.md`):** `launch_moe` and `launch_hc` sliced `M = 9..16` into two `M <= 8` loops. Weight amplification = **2.0x** (reading all MoE + HC weights twice per verify step).
- **Constraints (`04-registers.md`, `08-wrong-output.md`):**
  1. Stay in the **128-GRF** decode module with **0 B spill** on `bmg_g21` and `bmg_g31` so `M = 1..8` never regresses.
  2. Keep reduction order **M-invariant** (`ndiff = 0` vs `M = 1`).
- **Change:** Added 9 single-pass 128-GRF `M = 9..16` grouped BF16 XMX MoE, fused router+group, and W8A16 Split-K4 HC kernels; verified via `test_m16_single_pass_cpu.cpp` before GPU runs.
- **Result:** Fresh C++ rose **335.7 -> 379.8 tok/s (+13.1%, `m16 = 15.30 ms`)**; refactor rose **502.1 -> 535.3 tok/s** (3.35x serial, peak 16-tok step ~973 tok/s); 0/0 spill; `ndiff = 0/255`.

## Case 6: Deleting SLM vs reordering SLM (`xe-serve` v0.10 / v0.11)

Two adjacent prefill kernels show when `05-sync.md` deletes SLM vs keeps and reorders it.

- **6A — Delete SLM (`qwen4_bf16_gemm_xmx_fast`, `M = 4096`, 1x B70, v0.10.0):**
  - *Numbers in:* 64x64 SLM-staged tile with two barriers took **25.15 ms**.
  - *Reasoning:* 8 subgroups reading BF16 operands via 2D block loads hit L1 directly; SLM staging paid two barriers with little extra reuse.
  - *Change:* Zero-SLM `32r16x2c` 2D-block-read DPAS kernel (4x16 M x 2x32 N across 8 SGs).
  - *Result:* **25.15 -> 14.44 ms (1.74x)**; 0 spill on `bmg_g21`/`bmg_g31`; `ndiff = 0` at 8K and 32K.

- **6B — Keep SLM, fix layout (`qwen4_gdn_wy_recur_c64`, v0.11.0, offline ISA + CPU check):**
  - *Numbers in:* `S_bf16_t[64][33]` in SLM required 8 SLM gathers per DPAS B operand = **128 of 144 SLM load messages** per SG/chunk.
  - *Reasoning:* SLM holds live recurrent data across chunk steps (high reuse), so removing it is impossible — gather fragmentation is the waste.
  - *Change:* Store `S` in DPAS operand order (`[k_pair % 8][v % 16]`) so each operand is 1 SLM block read; prefetch next chunk's first tiles.
  - *Result:* **144 -> 48 SLM loads**, **24 -> 10 stores** per SG/chunk; 0 spill; bit-identical across 262,339 CPU checks (GPU timing pending).
