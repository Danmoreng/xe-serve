---
name: xe-serve-xefitq-quantizer
description: End-to-end KroQ (Kronecker-Fisher Quantization, canonical KRQ1/KRZ1 with legacy XEV4/XEZ4 compat) quantization, 2-sided Kronecker-Fisher + H_128/svh polish, Lever F sign refinement, pre/post forward-KL healing, Zipf-MCKP tied lm_head packing, FP16 in_scales disk-reconstruction invariant, 4 KiB NVMe MoE allocation, multi-GPU LPT pipeline, safetensors export, and private Hugging Face publishing.
---

# KroQ (`KRQ1` / `KRZ1`) quantizer playbook

> **Jump:** §1 Official brand & safety/honesty rules · §2 6-stage quantization pipeline · §3 `in_scales` disk-reconstruction invariant & multi-model catalog · §4 Multi-host workflow · §5 Canonical CLI flags · §6 Verification status · §7 Private HF publishing

**Official public brand:** **`KroQ`** (*Kronecker-Fisher Quantization*, Apache-2.0 clean-room, cross-vendor Intel Xe2 + NVIDIA CUDA + C11; backed by `334` formal Lean 4 theorems, `0 sorry`, `0` custom axioms).
- **Canonical wire magics:** **`KRQ1`** (`0x3151524B` LE, `wire_ver=1`) for linear matrices and **`KRZ1`** (`0x315A524B` LE) for Zipf-MCKP tied `embed_tokens`/`lm_head`.
- **Mandatory backward compatibility:** `xe-serve` seamlessly accepts BOTH canonical `KRQ1`/`KRZ1` (`kroq_version`, `.kroq_v1.*`/`.kroq.*`, `.stream`/`.packed`, `XE_KROQ_*`) AND legacy `XEV4` (`0x58455634`) / `XEZ4` (`0x58455A34`) (`wire_ver=4.0/4.1`, `.xefitq_v4p1.*`/`.xefitq_v4.*`, `.payload`/`.trellis`, `XE_XEFITQ_*`). Forbidden broken endianness magic `0x34564558` (`"4VEX"`) is always rejected fail-closed.
- User guide & tier selector: `docs/KROQ-GUIDE.md`.

## 1. Safety, quality & honesty rules
- **CPU-only export & publishing:** force `KFC_USE_GPU=0 EXL3_USE_GPU=0 FITQ2_USE_GPU=0 CUDA_VISIBLE_DEVICES="" ZE_AFFINITY_MASK="" ONEAPI_DEVICE_SELECTOR=opencl:cpu`. Never print, log, commit, or embed HF tokens or secrets.
- **Iso-total-model-bytes accounting:** count **every** byte when comparing checkpoints — `KRQ1`/`KRZ1` (or legacy `XEV4`/`XEZ4`) headers, `row_tier`, `row_tier_block_prefix`, `row_scale`, optional `row_offset`, `suh`/`svh`/`s_row`/`g_scale`, tensor alignment pad, and safetensors JSON header bytes (`0` hidden bytes).
- **Speculative drafter `candidate_selector`:** keep at **`int8_g128`** (`99.02%` top-16 recall; never `int4_g128`, `82.71%`).
- **High-count MoE coding:** never use cross-expert shared mean/low-rank delta coding (`GLM-5.3` `cos <= 0.0029`); use router-frequency-weighted DP-MCKP instead.
- **Public-clean & honest labels:** separate offline/C11/CPU-OpenCL/`ocloc` checks from live GPU silicon runs; cite verified numbers only; never claim Intel Xe2 `ndiff = 0` or E2E speedups before live silicon verification; never mix `T=0` greedy with `T>0` sampled speeds.

## 2. 6-stage quantization pipeline
1. **Calibration Hessians & domain mix:** collect `6`-domain balanced activations (`-cc 4096` on hybrid/sparse models so sparse QSA `>= 2051` is exercised). Packed upper-triangular (`triu`) Hessian caching cuts disk footprint `~49.9%` vs dense matrices; single-pass accumulation gives `2.27×` faster multi-method calibration (`max_H_rel_err ≈ 4.17e-7`).
2. **2-sided Kronecker-Fisher + `H_128_out` + `svh` polish:** primary quality lever (`+4.40..+5.22 dB` OOD SQNR across `2–4 bpw`). Apply `1/8 bpw` Bresenham MCKP allocation (`--frac-grid-step 0.125`, `G=4` aligned, `37` rungs `1.500..6.000 bpw`; period-8 `mask16(p)` matches `wire_ver=4.0` bit-for-bit at `p ∈ {0, 8}`).
3. **Quantize (`XeTrellis-v4` `cubic_warp β=0.02`, `B=16` default, `B=18` optional `K>=3.0`):** enable `--zeroslm-3600` (`0 B` SLM LUT, `+2.325 dB` strip SQNR), `--a8-bias-fp32` (`0x4B400000`, never `0x4B000000`), and `--lever-f auto` (sign refinement when `bpw >= 3.5`).
4. **Zipf-MCKP tied `embed_tokens` / `lm_head` (`--zipf-lmhead-bpw 4.0|4.5|5.0`):** pack as `KRZ1` (`0x315A524B` canonical, `block_size=64`; legacy `XEZ4` `0x58455A34` compat: `row_tier`, `row_tier_block_prefix` for `O(1)` gather, `row_scale`, optional `row_offset`, bit-1 `suh`, `tier_<t>.stream`/`.payload`). Reinvest net saved bytes into higher linear `1/8 bpw` rungs (`--iso-total-bytes-anchor <bpw>`).
5. **Pre/post forward-KL healing (`--heal-lr-scale 1e-3`, `+0 B` folded):** heal folded `svh`/scales/norms with `--keep-ckpt` atomic `tmp -> os.replace` writes. Evaluate 6-domain KL, Fidelity/QuantMark, flips (`p90`/`m025`/`m200`), Top-1/Top-5, and ΔPPL on sealed held-out text.
6. **CPU-only `KRQ1`/`KRZ1` export & disk-reconstruction verification:**
   - Emit `<= 4.5 GB` safetensors shards, `model.safetensors.index.json`, `kroq_quant_config.json` (or legacy `xefitq_quant_config.json` with exact `total_model_bytes` breakdown + `frac_ds_sched`), byte-exact BF16/FP32 passthrough tensors, and an honest `README.md` model card populated strictly from the measured JSONL row.
   - Stream in-flight SHA-256 while writing shards (`2.68×` faster full-verify export), then run fail-closed **0-bit & full-`W_q` disk-reconstruction verification** directly from safetensors on disk before uploading.
   - On MoE checkpoints (`GLM-5.3`, etc.), verify `raw_payload % 4096 == 0` with separate RAM metadata arena (`O_DIRECT` / `io_uring` `128-QD` ready; e.g. `25,165,824` params/expert gives `48 × 4096 × n` = `0 B` pad waste across all `37` rungs).

## 3. `in_scales` disk-reconstruction invariant & multi-model catalog
- **FP16 `in_scales` invariant (`FLAG_SUH_IS_FP16`, bit 10 = `1 << 10`):** whenever non-unit `in_scales` are folded into `suh`, export `suh` as **exact FP16 `(su_full / g_scale).fp16()`** and set `FLAG_SUH_IS_FP16` in header `flags` (never silently binarize `suh` to `±1` signs when `in_scales != 1`). Before any upload, re-read the written safetensors from disk and verify full reconstructed `W_q` matches the in-memory quantized tensor to `0-ULP` / exact FP16!
- **Multi-model family catalog (all 12 `xe-serve` engines wired):**
  - *Small / fast dense:* `LFM3-1.7B` (`4.0` / `3.0` / `iso-Zipf 5.0` saves `~343 MiB`), `Llama-3.1/3.3`, `Qwen2/3`, `Inkling-2`.
  - *Mid / flagship dense & hybrid:* `Meta Muse Glimmer 1.5 30B` (`iso-Zipf 5.0` saves `~1.72 GiB` on `12–16 GB` cards), `Gemma-4 E2B/E4B/12B/26B/31B` (`12B` auto-uses **exact FP16 prefill**, never `s8×s8`), `Qwen3.5/3.8 27B`.
  - *MoE (`4 KiB`-aligned `O_DIRECT`/`io_uring` slabs):* `Qwen4-35B-A3B` / `180B`, `NemotronH / Cascade-3 30B-A3B`, `Mistral 5 / NemoChonk 95B/422B`, `GLM-5.3-Flash 318B` (`0 B` pad across all 37 rungs), `DeepSeek-V4.1-Flash 748B/763B`, `Tencent Hy4.1-flash`.

## 4. Multi-host quantization & offload workflow
- **Dual-GPU workstation (LPT-balanced parallel quant pipeline):** coordinate independent projections or layer chunks across 2 GPUs with longest-processing-time (LPT) scheduling (`~99.4%` param balance on 8-proj dense blocks), exclusive per-device GPU lock files, and atomic per-item resume checkpoints so interrupted runs never waste completed work. Keep total disk usage above a `>= 40 GiB` NVMe safety floor and pipeline HF uploads asynchronously off the GPU critical path (zero GPU idle wait).
- **Secondary GPU host / Colab offload (optional):**
  - *Cross-vendor CUDA silicon bench worker:* standalone Apache-2.0 `kroq` repo C11 reference + portable CUDA kernels (`SM75` `dp4a`, `SM80+`/`SM89` `mma.sync.m16n8k32.s8.s8`, `0x3600` + `prmt.b32`) for L4/T4/A100 microbench & parity checks.
  - *Calibration / `sealed6` offload worker:* runs independent small-model `sealed6` sweeps off the primary dual-GPU host and returns verified JSONL + SHA-256 manifests.
  - Never hardcode hostnames, IPs, local paths, or credentials inside scripts, notebooks, or skill docs; pass endpoints and repo IDs via CLI args or runtime env.

## 5. Canonical CLI flags (`run_sealed6_v4p1.py` / `export_xefitq_v4p1_safetensors.py`)
- `--bpws 2.0,3.0,4.0 --frac-grid-step 0.125 --frac-min-bpw 1.5 --frac-max-bpw 6.0`
- `--lever-f auto --lever-f-min-bpw 3.5`
- `--zipf-lmhead-bpw 5.0 --iso-total-bytes-anchor 3.0 [--zipf-asymmetric-offset]`
- `--zeroslm-3600 --a8-bias-fp32 --heal-lr-scale 1e-3`
- `--moe-router-mckp --moe-n-experts 288 --moe-router-profile realistic_zipf_0.8`
- `--export-v4p1-dir <dir>` (triggers fail-closed CPU export + full-`W_q` disk-reconstruction invariant check)
- Always run `--dry-run-plan` first on new models to verify `total_model_bytes`, peak host RAM, and `4 KiB` MoE slab alignment before acquiring a GPU lock.

## 6. Verification status (keep labels explicit)

| Surface | Status | Evidence |
|---|---|---|
| `LFM3-1.7B` `sealed6` `4.0 bpw` (`eff=4.01262`, pre-heal) | **Verified (live `sealed6`)** | **`23.22 mnat`** `A16` (`23.88m` `A8`, QuantMark `97.705%`, Top-1 `93.47%`, ΔPPL `+1.28%`, **6/6 won** vs `EXL3-KFC` `26.75m` `-13.2%` & `FITQ 2.0` `37.60m` `-38.2%`) |
| `LFM3-1.7B` `sealed6` `3.0 bpw` (`eff=3.01277`, post-heal `+0 B`) | **Verified (live `sealed6`)** | **`85.57 mnat`** `A16` (`86.09m` `A8`, QuantMark `91.799%`, Top-1 `87.79%`, ΔPPL `+4.33%`, **6/6 won** vs `EXL3-KFC` `99.80m` `-14.26%` & `FITQ 2.0` `122.60m` `-30.20%`) |
| `LFM3-1.7B` `sealed6` `2.0 bpw` | **Queued (KroQ v1.0)** | Legacy coarse `0.5`-grid `v3.3b` (`2.01299 bpw`) scored `396.33m` vs `EXL3-KFC` `391.30m` (`+1.29%`, won `code` & `mult`); KroQ v1.0 (`1/8 bpw` + Lever-F `-20.96%` ablation + Zipf-MCKP) live run queued |
| NVIDIA L4 (`SM89`, CUDA 13.0) `KroQ` kernels | **Verified (live silicon)** | **`225.9 GB/s`** M=1 decode at `K=4.0` (`75.3%` pin BW; `210.3 GB/s` / `4.12×` at `K=3.0`), **`61.92 TOPS`** `IMMA.16832.S8.S8` prefill (`GLM-5.3 M=4096`), `0` mismatches, `0 B` spill (`sm_89` & `sm_75`) |
| C11/C99 ref, Lean 4 proofs, `test_xefitq_v4_cpu` (`KRQ1`/`KRZ1` + `XEV4`/`XEZ4`) | **Verified (offline CPU)** | `334` Lean 4 theorems (`0 sorry`), ASan+UBSan `-Werror` `ALL PASS`, `0-ULP` disk reconstruction |
| Intel Xe2 `xefitq_v4_{decode,prefill}` dual-SKU (`bmg_g21`/`bmg_g31`) | **Verified (`ocloc`)** | `0 B` spill, `0` Float64 `.spv`, `a0=0` fused decode, `51`-insn `16× dpas.8x8` K-loop; all 12 engines wired |
| Live `xe-serve` E2E `bmg_g31`/`bmg_g21` AB/BA & 20-case `ndiff=0` | **Pending silicon** | Run `xe-serve-contracts §8` on B70/B580 silicon |

## 7. Private HF publishing checklist
1. Exported directory passes fail-closed full-`W_q` disk-reconstruction (FP16 `in_scales`/`FLAG_SUH_IS_FP16` invariant checked) + SHA-256 manifest check (`0` secret hits).
2. `README.md` states exact `KroQ` (`KRQ1`/`KRZ1`, `xe-serve` compat with legacy `XEV4`/`XEZ4`) runtime requirement, hardware/sampling provenance, offline-vs-silicon labeling, and **never** mixes `T=0` greedy with `T>0` speed numbers.
3. Upload to a **private** repo via authenticated HF helper (token read from env/credential store at upload time only, never echoed or stored in repo files), then run `python3 tools/xe_check_hf_quant.py <repo>` zero-shard check.

