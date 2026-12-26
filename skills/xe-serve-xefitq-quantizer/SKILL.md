---
name: xe-serve-xefitq-quantizer
description: End-to-end XeFITQ v4.0/v4.1 quantization, 2-sided Kronecker-Fisher + H_128/svh polish, Lever F sign refinement, pre/post forward-KL healing, Zipf-MCKP tied lm_head packing, 4 KiB NVMe MoE allocation, multi-host (dual-GPU + secondary/Colab) workflow, wire_ver=4.1 safetensors export, and private Hugging Face publishing.
---

# XeFITQ v4.0/v4.1 quantizer playbook

> **Jump:** §1 Safety, quality & honesty rules · §2 6-stage pipeline · §3 Multi-host workflow · §4 Canonical CLI flags · §5 Verification status · §6 Private HF publishing

## 1. Safety, quality & honesty rules
- **CPU-only export & publishing:** force `KFC_USE_GPU=0 EXL3_USE_GPU=0 FITQ2_USE_GPU=0 CUDA_VISIBLE_DEVICES="" ZE_AFFINITY_MASK="" ONEAPI_DEVICE_SELECTOR=opencl:cpu`. Never print, log, commit, or embed HF tokens or secrets.
- **Iso-total-model-bytes accounting:** count **every** byte when comparing checkpoints — `XEV4`/`XEZ4` headers, `row_tier`, `row_tier_block_prefix`, `row_scale`, optional `row_offset`, `suh`/`svh`/`s_row`/`g_scale`, tensor alignment pad, and safetensors JSON header bytes (`0` hidden bytes).
- **Speculative drafter `candidate_selector`:** keep at **`int8_g128`** (`99.02%` top-16 recall; never `int4_g128`, `82.71%`).
- **High-count MoE coding:** never use cross-expert shared mean/low-rank delta coding (`GLM-5.3` `cos <= 0.0029`); use router-frequency-weighted DP-MCKP instead.
- **Public-clean & honest labels:** separate offline/C99/CPU-OpenCL/`ocloc` checks from live GPU silicon runs; never claim `ndiff = 0` or E2E speedups before silicon verification, and never mix `T=0` greedy with `T>0` sampled speeds.

## 2. Standard 6-stage pipeline
1. **Calibration Hessians & domain mix:** collect `6`-domain balanced activations (`-cc 4096` on hybrid/sparse models so sparse QSA `>= 2051` is exercised). Packed upper-triangular (`triu`) Hessian caching cuts disk footprint `~49.9%` vs dense matrices; single-pass accumulation gives `2.27×` faster multi-method calibration (`max_H_rel_err ≈ 4.17e-7`).
2. **2-sided Kronecker-Fisher + `H_128_out` + `svh` polish:** primary quality lever (`+4.40..+5.22 dB` OOD SQNR across `2–4 bpw`). Apply `1/8 bpw` Bresenham MCKP allocation (`--frac-grid-step 0.125`, `G=4` aligned, `37` rungs `1.500..6.000 bpw`; period-8 `mask16(p)` matches `wire_ver=4.0` bit-for-bit at `p ∈ {0, 8}`).
3. **Quantize (`XeTrellis-v4` `cubic_warp β=0.02`, `B=16` default, `B=18` optional `K>=3.0`):** enable `--zeroslm-3600` (`0 B` SLM LUT, `+2.325 dB` strip SQNR), `--a8-bias-fp32` (`0x4B400000`, never `0x4B000000`), and `--lever-f auto` (sign refinement when `bpw >= 3.5`).
4. **Zipf-MCKP tied `embed_tokens` / `lm_head` (`--zipf-lmhead-bpw 4.0|4.5|5.0`):** pack as `XEZ4` (`0x58455A34`: `row_tier`, `row_tier_block_prefix` for `O(1)` gather, `row_scale`, optional `row_offset`, bit-1 `suh`, `tier_<t>.payload`). Reinvest net saved bytes into higher linear `1/8 bpw` rungs (`--iso-total-bytes-anchor <bpw>`).
5. **Pre/post forward-KL healing (`--heal-lr-scale 1e-3`):** heal folded `svh`/scales/norms with `--keep-ckpt` atomic `tmp -> os.replace` writes. Evaluate 6-domain KL, Fidelity/QuantMark, flips (`p90`/`m025`/`m200`), Top-1/Top-5, and ΔPPL on sealed held-out text.
6. **CPU-only `wire_ver=4.1` export & round-trip verification:**
   - Emit `<= 4.5 GB` safetensors shards, `model.safetensors.index.json`, `xefitq_quant_config.json` (with exact `total_model_bytes` breakdown + `frac_ds_sched`), byte-exact BF16/FP32 passthrough tensors, and an honest `README.md` model card populated strictly from the measured JSONL row.
   - Stream in-flight SHA-256 while writing shards to avoid extra reread passes, then run fail-closed **0-bit & 0-ULP round-trip verification** directly from safetensors on disk before uploading.
   - On MoE checkpoints (`GLM-5.3`, etc.), verify `raw_payload % 4096 == 0` with separate RAM metadata arena (`O_DIRECT` / `io_uring` `128-QD` ready; e.g. `25,165,824` params/expert gives `48 × 4096 × n` = `0 B` pad waste across all `37` rungs).

## 3. Multi-host quantization & offload workflow
- **Dual-GPU workstation (LPT-balanced parallel quant):** coordinate independent projections or layer chunks across 2 GPUs with longest-processing-time (LPT) scheduling (`~99.4%` param balance on 8-proj dense blocks), exclusive per-device GPU lock files, and atomic per-item resume checkpoints so interrupted runs never waste completed work. Keep total disk usage above a `>= 40 GiB` NVMe safety floor and pipeline HF uploads asynchronously off the GPU critical path (zero GPU idle wait).
- **Secondary GPU host / Colab offload (optional):**
  - *Cross-arch CUDA silicon bench worker:* standalone SHA-256-pinned C99 reference (`xefitq_v4_ref.h`) + portable CUDA kernel (`xefitq_v4_cuda.cu`: `SM75` `dp4a` fallback, `SM80+` `mma.sync.m16n8k32`, `0x3600` + `prmt.b32`) for L4/T4/A100 microbench & parity checks.
  - *Calibration / `sealed6` offload worker:* runs independent small-model `sealed6` sweeps off the primary dual-GPU host and returns verified JSONL + SHA-256 manifests.
  - Never hardcode hostnames, IPs, local paths, or credentials inside scripts, notebooks, or skill docs; pass endpoints and repo IDs via CLI args or runtime env.

## 4. Canonical CLI flags (`run_sealed6_v4p1.py` / `export_xefitq_v4p1_safetensors.py`)
- `--bpws 2.0,3.0,4.0 --frac-grid-step 0.125 --frac-min-bpw 1.5 --frac-max-bpw 6.0`
- `--lever-f auto --lever-f-min-bpw 3.5`
- `--zipf-lmhead-bpw 5.0 --iso-total-bytes-anchor 3.0 [--zipf-asymmetric-offset]`
- `--zeroslm-3600 --a8-bias-fp32 --heal-lr-scale 1e-3`
- `--moe-router-mckp --moe-n-experts 288 --moe-router-profile realistic_zipf_0.8`
- `--export-v4p1-dir <dir>` (triggers fail-closed CPU export + round-trip check)
- Always run `--dry-run-plan` first on new models to verify `total_model_bytes`, peak host RAM, and `4 KiB` MoE slab alignment before acquiring a GPU lock.

## 5. Verification status (keep labels explicit)

| Surface | Status | Evidence |
|---|---|---|
| C99 ref, IEEE-754 FP16, `0x3600` 1,021 `bsum`s, `B=16/18` & `1/8 bpw` pack/unpack | **Verified (offline CPU)** | `gcc -std=c99 -Wall -Wextra -Werror -Wpedantic`, `0-bit` exact |
| `xefitq_v4_decode` / `xefitq_v4_prefill` dual-SKU (`bmg_g21`/`bmg_g31`) compile | **Verified (`ocloc`)** | `0 B` spill, `a0=0` fused decode, `51`-insn `16× dpas.8x8` K-loop |
| `0x3600` strip SQNR & `0x4B400000` insn delta | **Verified (offline/`ocloc`)** | `+2.325 dB` (`40.716` vs `38.391 dB`), `a8_row_quant 313→199`, `kv_pack_k8v4 357→241` |
| Turbo `triu` calib, dual-GPU LPT resume, in-flight SHA export | **Verified (CPU/synthetic)** | `2.27×` calib, `99.39%` LPT balance, `2.68×` full-verify export (`0-ULP`) |
| Live `xe-serve` E2E `bmg_g31`/`bmg_g21` AB/BA & 20-case `ndiff=0` | **Pending silicon** | Run `xe-serve-contracts §8` after engine integration merges |

## 6. Private HF publishing checklist
1. Exported directory passes `export_xefitq_v4p1_safetensors.py` fail-closed round-trip + SHA-256 manifest check (`0` secret hits).
2. `README.md` states exact `wire_ver=4.1` runtime requirement, hardware/sampling provenance, offline-vs-silicon labeling, and **never** mixes `T=0` greedy with `T>0` speed numbers.
3. Upload to a **private** repo via authenticated HF helper (token read from env/credential store at upload time only, never echoed or stored in repo files), then run `python3 tools/xe_check_hf_quant.py <repo>` zero-shard check.
