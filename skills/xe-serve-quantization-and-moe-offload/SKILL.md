---
name: xe-serve-quantization-and-moe-offload
description: Work on EXL3 (mul1), INT4 QAT W4A8, XeBit, FP8 1x32, or MXFP4 weight loaders, 3-tier VRAM->RAM->io_uring NVMe MoE slabs, HostPinBudget, --moe-cpu-cold, LoRA/loop adapters, or PLE n-gram tables.
---

# xe-serve quantization and MoE offload

> **Jump:** §1 10-family format matrix · §2 EXL3 (`mul1`), QAT `W4A8` & XeBit/LoRA contracts · §3 3-tier MoE offload & `HostPinBudget` · §4 PLE ladder & dead ends

Unified metric (`tools/xe_census.py`): `effective_bpw = 8 * decoder_weight_bytes / decoder_params` (PLE/Engram and MTP/shadow heads reported separately). Never infer format from filename or tensor shape.

## 1. Format matrix across all 10 families

| Family | Shipped weight formats | Key prefill / runtime contract |
|---|---|---|
| **Meta Muse Glimmer 1.5** (`30B`) | **Native `INT4` QAT `W4A8` (`gs=256`)** + **EXL3 (`mul1`)** + **BF16** + 50L Vision | `0-ULP` 3-regime `W4A8` (`dp4a`/`m16` XMX/`L2-Strip`); `--exl3-prefill-dtype auto` = exact FP16; never `W4A4`. |
| **Qwen4** (`35B-A3B`, `qwen4_exp` `180B`) | **EXL3 (`mul1`)** default (`3.17 / 3.65 / 4.17+`) + XeBit (`4.3 / 4.9 / 6.1 / 8.6`) | `4.17` (`24–32 GB`/`2×`), `3.65`/`3.17` (`10–16 GB`); `180B` `--tp 2` or `1× B70` + `64 GB` RAM. |
| **Mistral 5 / NemoChonk** (`95B`, `422B`) | **Shortcut Latent MXFP4** (`E2M1+E8M0`, `0.53125 B/wt`) + **EXL3 (`mul1`)** + **FP8 `1×32 UE8M0`** dense/GDP/DSA | Strict `params.json` (`src/nemochonk_config.hpp`); signed-shift MXFP4 SWAR unpack (`#397`); GPU-resident EXL3 planning (`#399`) when local experts fit VRAM (`XE_NC_X3_TIER=1` rollback). |
| **DeepSeek-V4.1-Flash** (`748B 1017`, `763B 1214`) | **EXL3 (`mul1` `2.25–2.9 bpw`)** + native **FP8 / MXFP4** + external FP8 Engram | Match `1214`↔`1214` and `1017`↔`1017` Engram shards fail-closed; MXFP4 pair-unpack (`#200`). |
| **GLM-5.3-Flash** (`318B`) | **EXL3 (`mul1` `2.5 bpw`)** + `3.0 bpw` Layer-45 MTP + native FP8 | Exclusive 3-tier slab + Compact Arena; `2× 32 GB` + `>= 64 GB` RAM. |
| **Qwen3.5/3.8 Hybrid** (`27B`) & **Llama** (`8B`+) | **EXL3 (`mul1`)** + XeBit (`XeBit3.6m`, `XeBit4`) | `--exl3-prefill-dtype auto` = INT8 L2-Strip (`<= 5 bpw`); `int4` strictly opt-in. |
| **Gemma-4** (`E2B/E4B/12B/26B/31B`) | **EXL3 (`mul1`)** + `XeBit4` (`quantize_gemma4_12b_xebit4.py --gptq`) | `--exl3-prefill-dtype auto` = **exact FP16** on `12B` (48L residual + softcap amplifies INT8). |
| **NemotronH** (`30B-A3B`) & **Inkling-2** | NemotronH: **EXL3 (`mul1`)** + `xebit4_mixed` · Inkling-2: **NVFP4/MXFP8** + **EXL3 (`mul1`)** | Fixed FP32 `add_rmsnorm_bf16` sum order on NemotronH; native XMX (`#126`, `max_m=2048`) on Inkling-2. |

## 2. EXL3 (`mul1`), XeBit, W8A16 & runtime adapters

- **EXL3 (`mul1` only, `1`-cycle `dp4a`, `0 B` SLM LUT, `~0.45 bpw` ahead of scalar XeBit):** (1) reject `mcg`/`3inst`, routed bitrates outside `{2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0}`, or mixed `q/k/v` naming the tensor; (2) keep dense spine `>= 6.0 bpw` (`XE_EXL3_DENSE_I8=1` default unpacks to `int8_had128`; `=0` keeps trellis for `1`-GPU ↔ `--tp 2` long-run token identity); (3) calibrate Qwen4 at `-cc 4096` (exercises sparse QSA `>= 2051`); (4) auto-disable incompatible embedded sidecars cleanly; (5) when all local EXL3 experts fit VRAM (e.g., NemoChonk `2× B70`), use **GPU-resident EXL3 slabs + GPU-side planning** (`#399`, `nc_exl3_plan_small`/`nc_exl3_pair_slots`/`nc_exl3_expert_rot_f16`, `2,048`-row non-TP prefill chunk) instead of the host RAM-LRU path (`+72.2%` `--tp 2` `4K` prefill, `+52.5%` `--pp auto`, `XE_NC_X3_TIER=1` rollback).
- **MXFP4 / FP8 signed-shift SWAR unpack (`#397`, `kernels/xe2_common.h`):** 3-op arithmetic right shift (`E2M1 = (t >> 3) & 0x8E00`, `E4M3 = (t >> 1) & 0xBF80`) speeds up 1-code-at-a-time unpackers (`1.13–1.17×` NemoChonk MXFP4 kernels, `+3.4%` E2E `--tp 2` serial `102.40 → 105.88 tok/s` & `+2.8%` `12.4K` prefill; `1.06–1.13×` Muse NVFP4; `1.01–1.11×` Inkling-2 MXFP8, byte-identical). Leave 2-codes/dword unpackers (`DeepSeek-V4.1` MXFP4, `Inkling-2` NVFP4) untouched (measured `0` to `-4%`).
- **XeBit / W8A16 / LoRA (`#190`/`#160`/`#431`):** `<module>.i8_weight` + `.i8_scale` (`int8_g128` / `int8_had128` verified against `sign_sha256_by_k`); Gemma-4 GPTQ `manifest_schema: 2` fail-closed. Never merge FP32 adapters by requantizing weights: Qwen4 `--lora` supports `13` modules (incl. `mlp.moe_out` across all `17` MoE leaf exits via `~LoraMoeOutGuard() noexcept(false)`, plus `linear_attn.in_proj_{a,b}`) and Muse Glimmer `--lora` (`#431`) supports all `8` dense projections + `lm_head` (guard every fused `silu_down` path like `exl3_silu_down_b8_launch` with `!has_down_lora` so `d_mlp_act` is written before `MlpDownProj` LoRA), rank `1..128`, `tools/collapse_qwen4_moe_lora.py` for uniform 3D expert adapters, and bit-exact `--lora-scale 0` (`ndiff = 0`).

## 3. 3-tier MoE offload (`VRAM -> pinned RAM -> O_DIRECT / io_uring NVMe`)

- **Union VRAM+RAM residency + background backfill (`#400`, `#429`, `src/qwen4_moe_union.hpp`, `XE_MOE_UNION=1` default ON; `O_DIRECT` retries `EINVAL`/`EFAULT` via buffered pread, and `MoeBackfill::reap` must commit/release holds on completed items before throwing on I/O error):** on single-GPU Qwen4 / `Qwen3.8-Flash-Next 180B` 3-tier offload (`global` policy), VRAM loads the hottest experts (`--moe-hot-profile` first, then round-robin) while Tier-2 pinned RAM loads the **exclusive complement** (zero VRAM duplicates). Promotions and evictions recycle duplicate RAM slots via background `pread` threads (`4` startup threads, `1` during generation, yielding immediately to foreground demand). Verified `ndiff = 0`: native `1× B70` `180B` (`--moe-host-gb 16`) **`2.18×`** plain decode (`32.36 → 70.53 tok/s`), **`2.21×`** MTP-K3 (`39.35 → 87.06 tok/s`), **`5.45×–11.90×`** prefill (`t3/tok 23.56 → 0.15`); `VRAM-cap sim on B70` (`35B`, `11.2 GiB`): **`1.16×–1.48×`** decode and **`2.20×–6.85×`** prefill. Automatically off with `--moe-kv-lend 1`, `--moe-cpu-cold`, or `per-layer`/`rrip`; rollback `XE_MOE_UNION=0`.
- **Exclusive 3-tier slabs (`DeepSeek`, `GLM`, `NemoChonk Flash`):** fixed-stride VRAM slab + `<= 2 GiB` `alloc_host(..., 4096)` pinned host chunks (never `> 4 GiB` `alloc_imported_host()`, `DEVICE_LOST`) + `128-QD` raw-syscall `io_uring` `O_DIRECT` NVMe. Call `ensure_cold_ring()` before `cold_uring_active()`, GPU-repack cold EXL3 misses (`dsv41_exl3_repack_expert`), run 1-sweep strip-layered `16K–32K` prefill with Prefill Slab Loans + `2×8` zero-D2H tail streaming + `PRE_COLD` + `--moe-hot-profile`, and keep cached-MoE route overlap ON (`XE_MOE_ROUTE_OVERLAP=0` rollback).
- **`HostPinBudget` (`src/host_pin_budget.hpp`) & `--moe-cpu-cold`:** enforce `--moe-host-gb <= min(missing_gb, floor(ram_gb - max(12, ram_gb * 0.22)))` (`<= 4` on `16 GB`, `<= 14–16` on `32 GB`, never `> 44` on `64 GB`) across process-wide `HostPinBudget`. `--moe-cpu-cold auto|on|off` stays **strictly opt-in** (turns ON under `auto` only when measured CPU rate `>= 1.25×` PCIe BCS and format supports it; outside `ndiff = 0` on approximate arms).

## 4. Exact PLE ladder (`0` VRAM) & dead ends

- **PLE tables (`src/qwen4_ngram.hpp`, warns on `RLIMIT_MEMLOCK` failure `#146`):** `ngram_lm4_row128.bin` `9.54 GiB` (`16–32 GB` RAM) · `ngram_int8_row128.bin` `19.37 GiB` (`32–48+ GB` RAM) · `ngram_bf16.bin` `38.15 GiB` lossless (`64+ GB` RAM or `--ngram-residency nvme`). Skip duplicate `ngram_embedding.safetensors` when external `--ngram-table` is set.
- **Dead ends:** inclusive host MoE cache (`55%` vs `96%` coverage); direct Host-USM GPU reads (`-31%`); scalar `XeBit-v2` (`0/11` vs EXL3); 4b/5b spine; per-expert popularity bits; shared expert low-rank basis (`cos = 0`); count-pruned PLE (`+46.4%` Code KL); SLM LUT codecs; `2K` Qwen4 calibration; `EXL3 4.17` with `--moe-host-gb 14` on Pro B50 (use `16`).

**CPU tests:** `test_moe_residency_cpu`, `test_moe_tiers_cpu`, `test_exl3_dense_prefill_cpu`, `test_qwen4_lora_cpu`, `test_collapse_qwen4_moe_lora.py`, `test_qwen4_ngram_geometry`, `test_ngram_nvme_cpu`, `test_xe_census.py`, `test_mxfp4_census.py`, `test_gemma4_gptq_cpu.py`, plus **`xe-serve-contracts §8`**.
