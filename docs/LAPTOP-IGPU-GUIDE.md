# Laptop iGPU Guide (Lunar Lake & Panther Lake)

This guide covers running `xe-serve` on Linux laptops with Intel Xe2/Xe3 integrated GPUs: Lunar Lake (`Arc 130V`/`140V`, `lnl_m`, 8 Xe2 cores) and Panther Lake (`Arc B390`, `ptl`, 12 Xe3 cores). Both share system LPDDR5X memory (`~120–136 GB/s` nominal, unified memory architecture / UMA) with the CPU and OS.

PRs `#411` and `#415` added `lnl_m` and `ptl` PCI classification, UMA memory capping, portable SPIR-V 256-GRF flag translation, and `xe-serve doctor` checks on `main`. Native AOT kernel packs (`.bin`) exist only for discrete Battlemage (`bmg_g21` and `bmg_g31`); laptop iGPUs compile the portable `.spv` modules through Level Zero JIT at startup.

## 1. Supported Hardware

| Platform | GPU Name | PCI ID Range | Arch Tag | Xe Cores | Nominal Memory BW | Typical RAM | Status in `xe-serve` |
|---|---|---|---|---:|---:|---|---|
| Lunar Lake | Arc 130V / 140V | `0x64A0..0x64BF` | `lnl_m` | 8 (Xe2-LPG) | `136 GB/s` LPDDR5X UMA | 16 / 32 GB | Detected + SPIR-V JIT / optional `lnl_m` AOT; Qwen4 measured on Linux |
| Panther Lake | Arc B390 | `0xB080..0xB0BF` | `ptl` | 12 (Xe3-LPG) | `136 GB/s` LPDDR5X UMA | 32 / 64 GB | Detected + SPIR-V JIT; Qwen4 measured on Linux |

`src/l0_runtime.cpp` caps `total_vram_bytes_` on integrated devices to `MemAvailable - 2 GiB` (`kUmaOsHeadroom`) so model allocations do not starve the kernel and desktop. On Linux 7.1+ every `MemAvailable` figure in `xe-serve` includes `GPUReclaim`, the freed GPU memory that the driver keeps for reuse and the kernel can take back. Earlier non-Xe2 integrated GPUs (for example Alder Lake / Raptor Lake Iris Xe) remain rejected.

## 2. `xe-serve` vs Cascadia

| Setup | Recommended Runtime | Why |
|---|---|---|
| Single Linux laptop (Lunar Lake or Panther Lake) | `xe-serve` | Direct C++20 + Level Zero runtime, native Hugging Face EXL3 (`mul1`), zero Python/oneAPI install, Anthropic/OpenAI/Responses APIs |
| Windows laptop (any Intel Core Ultra) | [Cascadia](https://github.com/labscommunity/cascadia) | Native Windows support and OpenVINO GenAI runtime (`ov-runtime`) |
| 2+ Intel laptops on a LAN | [Cascadia](https://github.com/labscommunity/cascadia) / [Cascadia Enterprise](https://cascadia.to) | Pipeline splitting across machines with continuous batching and LAN fleet management (see [`CASCADIA.md`](CASCADIA.md)) |
| Workloads needing NPU offload | [Cascadia](https://github.com/labscommunity/cascadia) | `xe-serve` targets the GPU only |

`xe-serve` and Cascadia share `tokenizer.json`, `chat_template.jinja`, and the INT8 PLE table (`ngram_int8_row128.bin`). Model weights, `ngram_lm4_row128.bin`, and KV/prefix caches are separate.

## 3. Verified Numbers and Boundaries

No greedy (`temp=0`) speeds appear below. Compare numbers strictly within their stated runtime, OS, quant, and sampling conditions.

| Hardware & Runtime | Model & Quant | Context / Memory | Decode Speed | Prefill Speed | Provenance & Boundaries |
|---|---|---|---|---|---|
| 1x Lunar Lake (`Arc 140V`, Linux, 32 GB UMA), `xe-serve` | `Qwen4-35B-A3B` EXL3 `3.65` + `1207` MTP-K2 | `131K` resident (`16.47 GiB` VRAM, `int8` KV, `nvme` LM4 PLE, `1024 MiB` host prefix cache, `--vision-residency ram`, `6.58 GiB` free @ 126.9K) | `44.3–47.0 tok/s` (`chunk=1024`, 4K–16K); `47.6 tok/s` @ 65K; `50.2 tok/s` @ 126.9K | `1,637 tok/s` @ 4K · `1,553` @ 16K (`chunk=1024`, `nvme` PLE; `1,729` w/ `mmap`) · `1,544` @ 65K · `1,427` @ 126.9K (`chunk=2048`) | Real sampling (`T=1.0, P=0.95, K=20`, `reasoning_effort="off"`, real high-entropy docs+code corpus), native `lnl_m` AOT (`11.25 s` boot; `12.83 s` w/ EXL3 `mul1` vision in RAM, `1.22 s` image encode); Tier-2 host-LRU warm 16K TTFT `1.11 s` (`14,336` cached); internal `eDP-1` display active |
| 1x Panther Lake (`Arc B390`, Linux), `xe-serve` | `Qwen4-35B-A3B` EXL3 `3.17` | `7.54–9.5 GiB` UMA (`--moe-cache-slots auto --moe-host-gb 1`), `LM4` NVMe PLE, `int8` KV | `20.22 tok/s` serial (`18.85–20.43`); `34.69 tok/s` (`25.94–35.00`) `1207` MTP-K2 | `657.9 tok/s` median (`652.0–777.9`, `775` tok, `chunk=1024`; `727.6 tok/s` @ `910` tok vs `112.3` @ `chunk=8`) | Real sampling (`T=1.0, P=0.95, K=20`, `n=3` median), SPIR-V JIT on Linux after `qwen4_gdn_conv_silu_prefill_bf16` SIMD16 fix; host had idle `ovms` holding `~20 GiB` RAM (so MoE streamed via NVMe rather than full residency); clean-host resident curve pending |
| 1x Panther Lake (`Arc B390`, Linux), `xe-serve` | `Gemma-4 12B-it` EXL3 (`4.00 bpw`) | `6.31 GiB` VRAM (100% resident), `int8-shared` KV, `max_seq=4096` | `9.87 tok/s` median (`9.75–9.88`) | `589.7 tok/s` median (`568.7–690.3`, `683` tok, `chunk=512`) | Real sampling (`T=1.0, P=0.95, K=64`, `n=3` median), SPIR-V JIT, `0 B` spill after `gemma4_attn_prefill_xmx_su_bf16_d512` fix |
| 1x Panther Lake (`Arc B390`), OpenVINO `2027.0` | `Qwen4-35B-A3B` INT4 | Single-laptop reference | `30.3–32.7 tok/s` | `1,134–2,012 tok/s` | External OpenVINO `2027.0` reference (different runtime and quant format than EXL3 `3.17`) |
| 2x 64 GB Panther Lake (`Arc B390`, Windows), Cascadia + OpenVINO GenAI `2027.0` dev preview | `OpenVINO/Qwen4-35B-A3B-int4-ov` | `~24.5 GB`/PC, `6 GB` KV/PC (`~512K` FP16 / `~960K` `u8`) | `37.5 tok/s` (`C=1`) to `310.1 tok/s` (`C=16`, `8+8`) | `3.15x` faster TTFT with prefix cache (`2.89 s -> 0.92 s` @ 808 tok) | Tracked in [`labscommunity/cascadia#209`](https://github.com/labscommunity/cascadia/pull/209) and [`docs/CASCADIA.md`](CASCADIA.md) |

Not yet natively benchmarked on Lunar Lake (`lnl_m`) or Panther Lake (`ptl`) in `xe-serve`:
- **Clean-host resident Panther Lake (`Arc B390`) Qwen4 curve:** the B390 receipt above ran with an idle service holding ~20 GiB RAM.
- **Gemma-4 (`E2B`/`E4B`/`26B-A4B`), Muse Glimmer 1.5 (`30B`), Inkling-2:** no native iGPU benchmark receipt yet. As a bandwidth sanity check only (not a measured speed), dense `Muse Glimmer 1.5 30B` INT4 (`~14.1 GiB` LLM) has a hard LPDDR5X read ceiling near `136 / 14.1 ≈ 9.6 tok/s` serial before efficiency losses, so DFlash-2 is required for usable interactive speed on 32/64 GB laptops.

## 4. Linux Setup

1. Install a kernel with the `xe` DRM driver, Intel Level Zero runtime, and build tools (Ubuntu/Debian):
   ```bash
   sudo apt update && sudo apt install -y libze1 libze-dev libze-intel-gpu1 cmake g++
   sudo usermod -aG render,video "$USER" && newgrp render
   ```
2. Build `xe-serve` from source (the prebuilt Linux binary targets newer GLIBC on some distros; building from source stays portable):
   ```bash
   git clone https://github.com/SergiioB/xe-serve.git && cd xe-serve
   ./install.sh --install-bin
   ```
3. Verify the iGPU is detected with the `xe` driver and zero FAIL checks:
   ```bash
   xe-serve --list-devices
   xe-serve doctor
   ```
   `xe-serve --list-devices` should print `arch=lnl_m` or `arch=ptl` with `UMA=... GiB (host MemAvailable=... GiB)`. `xe-serve doctor` skips discrete PCIe/ReBAR checks for integrated GPUs (`src/hardware_doctor.hpp`).
4. `xe-serve quickstart`, `xe-serve doctor`, and bare `xe-serve serve --model <dir>` now include dedicated `lnl_m_16g`, `lnl_m_32g`, `ptl_32g`, and `ptl_64g` profiles (`src/quickstart_advisor.hpp`, `src/hardware_policy.hpp`). If you have `ocloc` installed locally on Lunar Lake, building native `lnl_m` AOT kernels (`KERNEL_DEVS=lnl_m bash kernels/build_all.sh`) cuts startup to ~11–13 s versus >120 s cold SPIR-V JIT on the full EXL3 module.

## 5. Recommended Models and Launch Flags

On LPDDR5X UMA, weights, KV cache, PLE tables, and OS pages compete for the same physical RAM and the same `~120–136 GB/s` bus. Always set explicit `--kv-quant` (or `--kv-dtype` on Gemma-4), `--max-seq`, and `--prefix-cache-mb` instead of relying on discrete-GPU defaults.

### 16 GB Lunar Lake (`Arc 130V`/`140V`)

`Qwen4-35B-A3B` EXL3 `3.17` (`13.40 GiB` weights) plus a `9.54 GiB` `LM4` PLE table leaves too little RAM for full residency on 16 GB UMA. Prefer compact dense models on 16 GB laptops:

- **Gemma-4 `12B` (`XeBit4`, `~8.0 GiB`):** fits resident with shared KV.
  ```bash
  xe-serve serve --model ~/models/gemma-4-12B-it-XeBit4 \
    --kv-dtype int8-shared --max-seq 32768 --prefill-chunk 512 --port 8000
  ```
- **Gemma-4 `E2B` / `E4B` or LFM3 `1.7B`:** lowest RAM footprint for 16 GB laptops running a desktop compositor and browser alongside inference.
- **Muse Glimmer 1.5 `30B` (`~14.1 GiB` LLM INT4):** does not fit on 16 GB UMA.

### 32 GB Lunar Lake / Panther Lake (`Arc 140V` / `Arc B390`)

- **`Qwen4-35B-A3B` EXL3 `3.65` (`131K` resident + vision + host prefix cache, verified on Lunar Lake `Arc 140V` 32 GB UMA at `44–50 tok/s` decode and `1,427–1,637 tok/s` prefill):**
  ```bash
  PLE=~/models/Qwen4-35B-A3B-PLE
  xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-3.65 \
    --ngram-table "$PLE/ngram_lm4_row128.bin" --ngram-residency nvme \
    --mtp-weights "$PLE/qwen4_mtp_1207_xebit4.safetensors" --mtp-k 2 \
    --kv-quant int8 --max-seq 131072 --prefill-chunk 1024 \
    --prefix-cache-mb 1024 --vision-residency ram --port 8000
  ```
  Use `--ngram-residency nvme` with `ngram_lm4_row128.bin` (`9.54 GiB`) so the PLE table stays in a bounded 256 MiB cache instead of competing for UMA RAM, and pass `--prefill-chunk 1024` (`0.42 GiB` scratch vs `2.40 GiB` at `M=8192`) so host `MemAvailable` stays above 8 GiB for Tier-2 prefix caching. For tighter RAM budgets or `3.17bpw_h4_ng8`, swap `--model` to `Qwen4-35B-A3B-exl3-3.17` and add `--no-vision`.
- **`Gemma-4 12B` EXL3 or `XeBit4` + DFlash:**
  ```bash
  xe-serve serve --model ~/models/gemma-4-12B-it-XeBit4 \
    --dflash ~/models/gemma4-12B-it-DFlash --dflash-k 4 \
    --kv-dtype int8-shared --max-seq 65536 --prefill-chunk 512 --port 8000
  ```
  Use `--kv-dtype int8-shared` (not `--kv-quant`) because Gemma-4 rejects `--kv-quant` in `src/main.cpp`.

### 64 GB Panther Lake (`Arc B390`)

- **`Qwen4-35B-A3B` EXL3 `3.17` or `3.65` + `INT8` PLE + `1207` MTP-K2:**
  ```bash
  PLE=~/models/Qwen4-35B-A3B-PLE
  xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-3.65 \
    --ngram-table "$PLE/ngram_int8_row128.bin" \
    --mtp-weights "$PLE/qwen4_mtp_1207_xebit4.safetensors" --mtp-k 2 \
    --kv-quant int8 --max-seq 131072 --prefix-cache-mb 1024 --no-vision --port 8000
  ```
- **`Muse Glimmer 1.5 30B` INT4 + DFlash-2 (untested natively on iGPU; expect DFlash-2 to carry speed):**
  ```bash
  xe-serve serve --model ~/models/Muse-Glimmer-1.5-30B-INT4 \
    --dflash ~/models/Muse-Glimmer-1.5-30B-INT4-assistant --dflash-k 7 \
    --kv-quant int4 --max-seq 131072 --prefix-cache-mb 1024 --no-vision --port 8000
  ```
  Lower `XE_MG_PREFILL_CHUNK=1024` if you want smaller prefill scratch and a shorter SWA ring allocation.
- **`Inkling-2-Mini` (BF16 KV only, untested natively on iGPU):**
  Keep `--max-seq` modest (for example `16384` or `32768`) and `--max-concurrent 1` because `Inkling2Engine` allocates static BF16 KV slabs across all non-local visits per slot.

## 6. Source Audit: Bottlenecks Across Models and Shared Runtime

Audit baseline: `origin/main` after PRs `#411` and `#415` (`d4a99e8e`).

### Shared Runtime & Kernel Launch Grids

1. **Panther Lake `prefill_chunk = 8` cliff (FIXED):**
   Previously `src/main.cpp` capped `ptl` to `chunk = 8` because `M > 8` corrupted Qwen4 prefill under Xe3-LPG IGC. Root cause: `qwen4_gdn_conv_silu_prefill_bf16` in `kernels/qwen4_ops.cl` used `intel_sub_group_block_read_us8`/`write_us8` without `__attribute__((intel_reqd_sub_group_size(16)))`, so Xe3 IGC compiled it as SIMD32 and broke subgroup-uniform `cbase` addressing. Adding `intel_reqd_sub_group_size(16)` (enforced statically by `tests/audit_static.py`) lifted the `chunk = 8` cap and unlocked `6.48x` faster Qwen4 prefill (`112.3 -> 727.6 tok/s` @ `910` tok, exact greedy parity). Similarly, `gemma4_attn_prefill_xmx_su_bf16_d512` in `kernels/xe2_ops.cl` spilled `64 B` (1 GRF) under Xe3-LPG IGC; computing the tile mask on-the-fly freed 3 GRFs and restored `0 B` spill across `ptl`, `bmg_g21`, and `bmg_g31`.
2. **Split-K over-splitting on 8–12 Xe cores (`src/exl3_dense_dec_sk.hpp:34-41`):**
   `exl3_dec_sk_load` sets `target_wgs = 2 * numSlices * numSubslicesPerSlice` (`16` on `lnl_m`, `24` on `ptl`, vs `40` on B580/B60 and `64` on B70). Previously, `exl3_dec_sk_split` always picked `sk = 8` when splitting triggered. On `ptl`, `N = 2048, K = 4096` (`n_wg = 16, n_blk = 32`) launched `128` workgroups (`5.33` waves) plus an extra reduce kernel and 8x FP32 partial traffic over 136 GB/s LPDDR5X. **Fixed in this PR** for `target_wgs <= 24` (picks the smallest power-of-two `sk` in `{2, 4, 8}` satisfying `n_wg * sk >= target_wgs`, leaving all discrete Battlemage `target_wgs >= 32` unchanged and preserving M-invariance).
3. **EXL3 L2-strip fallback cap (`src/exl3_dense_prefill_plan.hpp:37-46`):**
   When `zeDeviceGetCacheProperties` reports `l2_cache_bytes == 0`, unknown PCI IDs fell through to the `12 MiB` B70 strip cap. **Fixed in this PR** with a conservative `4 MiB` fallback for `0x64A0..0x64BF` (`lnl_m`) and `0xB080..0xB0BF` (`ptl`).
4. **Hoisted-Asum partition count ignores core count (`src/exl3_dense_dec_sk.hpp:56-64`):**
   `exl3_rot_asum_n_part(K)` returns `min(K / 128, 48)` on every GPU (4–6 tiny 1-subgroup workgroups per Xe core on `lnl_m`/`ptl`). Left unchanged here because `qwen4_model.cpp:16173` checks exact equality and changing it needs native GPU A/B timing.
5. **Dual UMA accounting (`src/l0_runtime.cpp:291-305`, `src/host_pin_budget.hpp:52-124`):**
   `L0Runtime` caps device memory to `MemAvailable - 2 GiB`, while `HostPinBudget` initializes independently from `mem_available_bytes()` minus `4 GiB`. On UMA laptops both pools draw from the same LPDDR5X RAM. Dynamic `current_available` checks still reject oversized host pins, but startup sizing does not yet subtract reserved device memory from host budget (or vice versa).
6. **Dedicated advisor profiles (DONE):** `src/quickstart_advisor.hpp` and `src/hardware_policy.hpp` now include `lnl_m_16g`, `lnl_m_32g`, `ptl_32g`, and `ptl_64g` profiles (with Gemma-4 `--kv-dtype int8-shared` on `lnl_m_16g` and full `M > 8` prefill on `ptl`).

### Per-Model Defaults Matrix

| Model Family | Kernel Launch Grids | Speculative Decoding Defaults | Continuous Batching Defaults | KV Quant Defaults |
|---|---|---|---|---|
| **Qwen4** (`src/qwen4_model.*`, `src/main.cpp:13780-13918`) | Both `lnl_m` and `ptl` run full `M > 8` XMX prefill (lifting the temporary `chunk = 8` guard on `ptl`). `use_exl3_moe_nk1_`/`nk2_` stay ON and M-invariant. | `--mtp-k 0`, `--dflash-k 7`. `1207` MTP-K2 is the measured laptop win (`20.22 -> 34.69 tok/s` median on B390, ~0.5 GiB vs ~1.2 GiB for DFlash-2). | `max_concurrent = 1`. When `> 1`, reserves `76 MiB`/extra slot + unified KV pool (`2 GiB` floor). | Defaults to `bf16`. Auto-switch to `int8` at `main.cpp:13808` triggers only when `moe_cache.enabled && max_seq >= 32768`, **not** on resident UMA laptops. Pass `--kv-quant int8` explicitly. |
| **Gemma-4** (`src/gemma4_model.*`, `src/gemma4_xmx_policy.hpp`, `src/main.cpp:14436-14463`) | EXL3 dense hardcodes `kExl3DenseDefaultChunk = 1536` with **no** VRAM headroom clamp (`gemma4_model.cpp:1010-1018`). `gemma4_use_sk8_wgn1` always splits `8x` for `N <= 6144 && K >= 512`. | `--mtp-k 0`, `--dflash-k 7` (capped `1..7`). DFlash cannot combine with `--max-concurrent > 1`. | `max_concurrent = 1`. Multi-slot multiplies full-attention KV linearly (no unified pool). 25 sliding layers stay BF16. | Defaults to `bf16`. `--kv-quant` is rejected; pass `--kv-dtype int8-shared` (~4x smaller than separate BF16 K+V on K=V layers). |
| **Inkling-2** (`src/inkling2_model.*`, `src/main.cpp:13707-13777`) | `max_m_ = 2048` (`chunk = min(2048, max_m_)`). Reuses `exl3_dp_` L2-strip dense prefill and grouped `M > 16` / `pre32` (`2..16`) MoE kernels. | `--dspark 0` (capped `1..7`), `--suffix-draft` capped `13`. | `max_concurrent = 1` (up to `32` slots). Static KV slabs multiply linearly per slot across all non-local visits. | **BF16 only** (`--kv-quant` and non-`bf16` `--kv-dtype` rejected). Keep `--max-seq` modest on 16–32 GB UMA. |
| **Muse Glimmer 1.5** (`src/muse_glimmer_model.*`, `src/main.cpp:11883-11906`, `13061-13180`) | `use_q4_xmx_splitk()` checks `slots > 1 && gpu_xe_cores >= 24`, so 8–12 Xe-core iGPUs keep Split-K OFF. `prefill_chunk_cap` picks `4096` whenever `total_vram_bytes_ >= 20 GiB`, enlarging SWA rings and scratch (override with `XE_MG_PREFILL_CHUNK=1024`). | `--dflash` defaults to `K=15` (`C=1`) or `K=7` (batch). Dense 30B is heavily read-bound on 136 GB/s LPDDR5X, so DFlash-2 matters more than on Battlemage. | `max_concurrent = 1` (`batch_slots` 1..32). Contiguous KV slabs unless `XE_MUSE_KV_ZEROCOPY=1` (BF16 only, no `--dflash`). | Defaults to `bf16`. Pass `--kv-quant int4` to compress the 13 global NoPE layers (`~3.25 -> ~1.0 GiB` @ `256K`); 39 SWA-2048 layers stay ~40 MiB. |

## 7. Next Engineering Steps (Requiring Native iGPU Validation)

1. Collect clean-host resident Panther Lake (`ptl`) real-sampling curves for Qwen4-35B-A3B, plus native iGPU curves for Inkling-2-Mini and Muse Glimmer 1.5 (`30B` + DFlash-2) (Lunar Lake `Arc 140V` Qwen4 4K–128K + `chunk = 512 / 1024 / 2048` sweep measured above; `chunk = 1024` is the best `nvme`-PLE balance).
2. Wire the `lnl_m` auto prefill chunk cap (`1024`) into `src/main.cpp` so 32 GB UMA laptops do not auto-upgrade to `M = 8192` (`2.40 GiB` scratch).
3. Default `kv_quant = int8` on resident Qwen4 UMA laptops (`l0.is_integrated_`) unless overridden with `--kv-quant bf16`.
4. Add VRAM headroom clamping to Gemma-4 EXL3 dense (`src/gemma4_model.cpp:1010-1018`) and test core-count-aware `gemma4_use_sk8_wgn1` and `exl3_rot_asum_n_part` splits on an 8–12 core iGPU.
5. Coordinate `L0Runtime` UMA caps with `HostPinBudget` (dedicated `lnl_m`/`ptl` advisor profiles are now wired in).
