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
- **Mandatory Turbo Trellis Default (NEVER brute-force `mode=3` in production!):**
  - **Production flagship default:** **`beam_circ_k1024` (`mode=5`, `KROQ_TRELLIS_MODE=auto` / `KROQ_RUN_TRELLIS_MODE=5`)** — **`6×–11×` faster** AND **`+0.08..+0.14 dB` HIGHER SQNR** than `exact W=16` (`mode=3`), producing the exact same `0-ULP` `KRQ1` wire (`+0 B`).
  - **Ultra-fast / Intel B70 OpenCL default:** **`beam_circ_k512` (`mode=6`)** — **`10×–20×` faster** (`-0.00..-0.07 dB`; verified on real B70 OpenCL silicon with `0` spills / `0-ULP`: `16,951 t/s @ 2.0b`, `10,812 t/s @ 3.0b`, `4,702 t/s @ 4.0b` → `LFM3` in `3.1–4.9 min` on `2× B70`, `Muse-30B` / `Qwen4-35B` in `~20–50 min/tier`).
  - **Banned in production sweeps:** `mode=3` (`exact W=16` brute-force Viterbi, burns `5.5+ h/tier` on L4 with *lower* SQNR than `mode=5`). Reserve `mode=-1` (`fp32_exact`) strictly for the 2-second startup parity self-test, then immediately re-lock `KROQ_RUN_TRELLIS_MODE=5` (`beam_circ_k1024`)!
- **Mandatory Healed-Only Publishing & WHOLE-Sequence Parity:** NEVER upload unhealed or data-free uniform checkpoints to Hugging Face. Every published repo MUST complete **6-domain Fisher-MCKP + OAS/LDLQ + Dual Forward-KL Healing (`+0 B` folded into FP16 `svh`)** and **WHOLE-sequence verification (`max_tokens >= 512..1024` to EOS, `ndiff = 0` — NEVER `ndiff=0/64` short stubs!)** plus **Token-Efficiency (thinking-bloat ratio vs BF16/EXL3)**.
- **Iso-total-model-bytes & KaiBrix-comparable accounting:** report BOTH **`Text Weights (GB, excl. embed)`** (keeps `lm_head`, excludes input `embed_tokens`/vision/MTP/n-gram — directly comparable to KaiBrix / GGUF / EXL3 / NVFP4 plots) AND exact **`total_model_bytes`** (every header, scale, alignment pad, and safetensors JSON header byte; `0` hidden bytes) plus live `xe-serve` VRAM.
- **Speculative drafter `candidate_selector`:** keep at **`int8_g128`** (`99.02%` top-16 recall; never `int4_g128`, `82.71%`).
- **High-count MoE coding:** never use cross-expert shared mean/low-rank delta coding (`GLM-5.3` `cos <= 0.0029`); use router-frequency-weighted DP-MCKP instead (respecting `xe-serve`'s per-layer MoE slab `bpw_n16` invariant on `Qwen4`).
- **Public-clean & honest labels:** separate offline/C11/CPU-OpenCL/`ocloc` checks from live GPU silicon runs; cite verified numbers only; never claim Intel Xe2 `ndiff = 0` or E2E speedups before live silicon verification; never mix `T=0` greedy with `T>0` sampled speeds.

## 2. 6-stage quantization pipeline
1. **Calibration Hessians & domain mix (cached on disk):** collect `6`-domain balanced activations (`-cc 4096` on hybrid/sparse models so sparse QSA `>= 2051` is exercised). Packed upper-triangular (`triu`) Hessian caching cuts disk footprint `~49.9%` vs dense matrices; cache both `teacher_cache/` (`eval` + `fkl_heal`) and `hessians_triu` on disk so restarts skip Stage 1 completely (`max_H_rel_err ≈ 4.17e-7`).
2. **2-sided Kronecker-Fisher + `H_128_out` + `svh` polish + large-`K` CPU FP64 guard:** primary quality lever (`+4.40..+5.22 dB` OOD SQNR across `2–4 bpw`). Apply `1/8 bpw` Bresenham MCKP allocation (`--frac-grid-step 0.125`, `G=4` aligned, `37` rungs `1.500..6.000 bpw`; period-8 `mask16(p)` matches `wire_ver=4.0` bit-for-bit at `p ∈ {0, 8}`). Always multiply unit-mean per-projection `Dy` by cross-role `Dy_dom_mean` before MCKP so `46×` role Fisher gaps are preserved. Set `KROQ_CPU_FP64_LDL_MIN_K=12288` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` so wide matrices (`Muse-30B` `mlp.down_proj` `K=19,968`, `Qwen4` fused GDN `qkvz`) compute FP64 OAS/Cholesky/LDL on host CPU (`0 B` GPU VRAM, `3.7e-9` parity, keeps L4 peak VRAM flat at `~9.4 GiB / 22 GiB`).
3. **Quantize (`XeTrellis-v4` `cubic_warp β=0.02`, Turbo `beam_circ_k1024` `mode=5` default / `beam_circ_k512` `mode=6` fast, `B=16` default, `B=18` optional `K>=3.0`):** enable `--zeroslm-3600` (`0 B` SLM LUT, `+2.325 dB` strip SQNR), `--a8-bias-fp32` (`0x4B400000`, never `0x4B000000`), and `--lever-f auto` (sign refinement when `bpw >= 3.5`). Run startup self-test with `mode=-1` only, then lock `KROQ_RUN_TRELLIS_MODE=5` (`beam_circ_k1024`) — NEVER `mode=3`!
4. **Zipf-MCKP tied `embed_tokens` / `lm_head` (`--zipf-lmhead-bpw 4.0|4.5|5.0`):** pack as `KRZ1` (`0x315A524B` canonical, `block_size=64`; legacy `XEZ4` `0x58455A34` compat: `row_tier`, `row_tier_block_prefix` for `O(1)` gather, `row_scale`, optional `row_offset`, bit-1 `suh`, `tier_<t>.stream`/`.payload`). Reinvest net saved bytes into higher linear `1/8 bpw` rungs (`--iso-total-bytes-anchor <bpw>`).
5. **Mandatory Dual Forward-KL healing (`--heal-lr-scale 1e-3`, `+0 B` folded):** run micro-batched per-layer post-heal (`mb=2`) PLUS end-to-end streaming reverse-mode Forward-KL healing folded into FP16 `svh` (`+0 B`, monotonic rollback guard) with atomic `tmp -> os.replace` writes. Record pre-heal vs post-heal KL/PPL in `kroq_quant_config.json`, then evaluate 6-domain `sealed6` KL, Fidelity/QuantMark, flips (`p90`/`m025`/`m200`), Top-1/Top-5, ΔPPL, WHOLE parity, and token-efficiency ratio.
6. **CPU-only `KRQ1`/`KRZ1` export & disk-reconstruction verification:**
   - Emit `<= 4.5 GB` safetensors shards, `model.safetensors.index.json`, `kroq_quant_config.json` (with exact `total_model_bytes`, `text_weights_no_embed_gb`, `healed: true`, `trellis_mode`, and `frac_ds_sched`), byte-exact BF16/FP32 passthrough tensors, and a complete `README.md` model card populated strictly from verified receipts.
   - Stream in-flight SHA-256 while writing shards (`2.68×` faster full-verify export), then run fail-closed **0-bit & full-`W_q` disk-reconstruction verification** (`r36_cpp_xeserve_verify linear <dump_dir>`) directly from safetensors on disk before uploading.
   - On MoE checkpoints (`GLM-5.3`, `Qwen4`, etc.), verify `raw_payload % 4096 == 0` with separate RAM metadata arena (`O_DIRECT` / `io_uring` `128-QD` ready; e.g. `25,165,824` params/expert gives `48 × 4096 × n` = `0 B` pad waste across all `37` rungs).

## 3. `in_scales`, `16×16`/`H_128` ABI invariants & multi-model catalog
- **FP16 `in_scales` invariant (`FLAG_SUH_IS_FP16`, bit 10 = `1 << 10`):** whenever non-unit `in_scales` are folded into `suh`, export `suh` as **exact FP16 `(su_full / g_scale).fp16()`** and set `FLAG_SUH_IS_FP16` in header `flags` (never silently binarize `suh` to `±1` signs when `in_scales != 1`). Before any upload, re-read the written safetensors from disk and verify full reconstructed `W_q` matches the in-memory quantized tensor to `0-ULP` / exact FP16!
- **Canonical `KRQ1` `16×16` + `_tensor_core_perm` + `H_in = H_128` ABI invariant:** exported `KRQ1` linear streams use the EXL3-compatible `[tiles_k, tiles_n, n16]` `16×16` tensor-core tile layout (`tiles_k = k_pad / 16`, `tiles_n = n_pad / 16`, inverse permutation `perm_i`) with **`H_in = H_128`** (`HAD_K = 128`, applied after `suh`) and **`H_out = H_128`** when `FLAG_USE_H128_OUT` is set: `y = g_scale * s_row * svh * H_out(Qt_scaled^T @ H_in(suh * x))`. Never rely on synthetic-only unit tests, first-token checks, or short 64-token probes: cross-verify every real exported checkpoint end-to-end against `xe-serve` across **WHOLE-sequence (`512–1024` tok to EOS) deterministic parity (`graph_run1 == graph_run2 == eager`, `ndiff = 0`)**, **Token-Efficiency / thinking-bloat ratio**, **6-domain `sealed6` KL/PPL**, **`4K/16K/32K` `[TS-MBU]` X-Ray**, and **`8K/32K` Needle-in-a-Haystack**!
- **Multi-model family catalog (all 12 `xe-serve` engines wired):**
  - *Small / fast dense:* `LFM3-1.7B` (`4.0` / `3.0` / `2.5` / `2.0` / `2.0-zipf` `0.831 GiB`), `Llama-3.1/3.3`, `Qwen2/3`, `Inkling-2`.
  - *Mid / flagship dense & hybrid:* `Meta Muse Glimmer 1.5 30B` (`4.0` / `3.0`, Fisher-MCKP + Dual FKL heal; `iso-Zipf 5.0` saves `~1.72 GiB` on `12–16 GB` cards), `Gemma-4 E2B/E4B/12B/26B/31B` (`12B` auto-uses **exact FP16 prefill**, never `s8×s8`), `Qwen3.5/3.8 27B`.
  - *MoE (`4 KiB`-aligned `O_DIRECT`/`io_uring` slabs):* `Qwen4-35B-A3B` (`4.0 / 3.5 / 3.0` targeting `17.5 / 15.4 / 13.3 GB` no-embed) / `180B`, `NemotronH / Cascade-3 30B-A3B`, `Mistral 5 / NemoChonk 95B/422B`, `GLM-5.3-Flash 318B` (`0 B` pad across all 37 rungs), `DeepSeek-V4.1-Flash 748B/763B`, `Tencent Hy4.1-flash`.

## 4. Multi-host quantization, RAM safety & offload workflow
- **Host RAM safety discipline (60–64 GB hosts):** never overlap two heavy quantization/healing processes simultaneously (`~36–48 GiB` peak RSS during backward-Fisher + forward-KL healing causes swap thrashing and session disconnects). Run **one** heavy local quant job serially with a pre-pass `free -m` guard (`>= 16 GiB` available RAM), cap parallel C++ builds to `-j2`..`-j4` while quantizing, and reserve the second GPU strictly for lightweight `< 2 GiB` RSS `xe-serve` verification/benchmarks. Keep `>= 40 GiB` NVMe free and clean intermediate chunk directories immediately after verified export.
- **Dual-GPU workstation (when RAM >= 128 GB):** coordinate independent projections or layer chunks across 2 GPUs with LPT scheduling (`~99.4%` param balance, `beam_circ_k512` `16,951 / 10,812 / 4,702 t/s` on B70), exclusive per-device GPU lock files, and atomic per-item resume checkpoints; pipeline HF uploads asynchronously off the GPU critical path.
- **Secondary GPU host / Colab offload (recommended for 30B+ when local NVMe < 80 GiB free):**
  - *Colab L4/A100/G4 turbo worker:* always set `KROQ_RUN_TRELLIS_MODE=5` (`beam_circ_k1024`), `KROQ_CPU_FP64_LDL_MIN_K=12288`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `ref_W_q=None, ref_recon=None, hash_ref_recons=True`, and disk-cache `teacher_cache/` + `hessians_triu`. Download BF16 directly on Colab (zero local Wi-Fi load) and stream only tiny `< 20 MB` Fisher seeds (`<= 2 MiB/s`).
  - *Cross-vendor CUDA silicon bench worker:* standalone Apache-2.0 `kroq` repo C11 reference + portable CUDA kernels (`SM75` `dp4a`, `SM80+`/`SM89` `mma.sync.m16n8k32.s8.s8`, `0x3600` + `prmt.b32`) for L4/T4/A100 microbench & parity checks.
  - Never hardcode hostnames, IPs, local paths, or credentials inside scripts, notebooks, or skill docs; pass endpoints and repo IDs via CLI args or runtime env.

## 5. Canonical CLI flags & Turbo env vars (`run_sealed6_v4p1.py` / `*_colab_quantize_healed.py`)
- **Mandatory Turbo env vars:** `KROQ_TRELLIS_MODE=auto` (resolves to `5` = `beam_circ_k1024`), `KROQ_RUN_TRELLIS_MODE=5` (or `6` for `beam_circ_k512`), `KROQ_CPU_FP64_LDL_MIN_K=12288`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (use `KROQ_CUDA_TRELLIS_MODE_OVERRIDE=-1` ONLY during startup self-test!).
- `--bpws 4.0,3.5,3.0 --frac-grid-step 0.125 --frac-min-bpw 1.5 --frac-max-bpw 6.0`
- `--lever-f auto --lever-f-min-bpw 3.5`
- `--zipf-lmhead-bpw 5.0 --iso-total-bytes-anchor 3.0 [--zipf-asymmetric-offset]`
- `--zeroslm-3600 --a8-bias-fp32 --heal-lr-scale 1e-3 --fkl-steps 3`
- `--moe-router-mckp --moe-n-experts 256 --moe-router-profile realistic_zipf_0.8`
- `--export-v4p1-dir <dir>` (triggers fail-closed CPU export + full-`W_q` disk-reconstruction invariant check + `r36_cpp_xeserve_verify linear`)
- Always run `--dry-run-plan` / `--dry-run-mckp` first on new models to verify `text_weights_no_embed_gb`, `total_model_bytes`, peak host RAM, and `4 KiB` MoE slab alignment before acquiring a GPU lock.

## 6. Verification status (keep labels explicit)

| Surface | Status | Evidence |
|---|---|---|
| `LFM3-1.7B` `sealed6` `4.0 / 3.0 / 2.5 / 2.0 / 2.0-zipf` (post-heal `+0 B`) | **Verified (live `sealed6` + `1× B70` WHOLE)** | **30/30 domains won** vs `EXL3-KFC` (`-18%` to `-25%` KL); `2.0-zipf` (`0.831 GiB`) `20.68 mnat`; `1× B70` **`26,090 tok/s`** `pp2048` (`191 TOPS` `s8×s8`), **`ndiff=0 / 51,200`** tokens (`100/100` WHOLE prompts across 5/5 tiers) |
| `Qwen4-35B-A3B` `1× / 2× B70` (`KRQ1` `4.0` & `3.0`) | **Verified (live `1×/2× B70` silicon)** | Even unhealed uniform `4.0bpw` ties Hessian `EXL3-4.17` on 6-domain PPL (`2.5267` vs `2.5202`, `+0.0026` nats); healed `4.0/3.5/3.0` recipe (`17.5/15.4/13.3 GB` no-embed) ready on `mode=5` |
| `Muse-Glimmer-1.5-30B` `sealed6` (`EXL3-4.0` baseline + `KroQ-v1` `4.0/3.0`) | **`EXL3-4.0` verified / `KroQ-v1` converting (`mode=5`)** | `EXL3-4.0` `sealed6` `8.1329 mnat` (`3.7755` PPL vs `3.7580` BF16), `1× B70` `3,320 tok/s` `4K` / `35.3` `M=1`; `KroQ` `batch_xmx` `M=16` hits **`445.8 GB/s` (`75.6% MBU`)** on Muse shapes |
| Intel B70 OpenCL `beam_circ_k512` quantizer (`mode=6`) | **Verified (live B70 silicon)** | **`16,951 t/s` (`2.0b`, `11.2×`) · `10,812 t/s` (`3.0b`, `6.7×`) · `4,702 t/s` (`4.0b`, `2.8×`)**, `0` spills, `0-ULP` |
| NVIDIA L4 (`SM89`, CUDA 13.0) `KroQ` kernels | **Verified (live silicon)** | **`225.9 GB/s`** M=1 decode at `K=4.0` (`75.3%` pin BW; `210.3 GB/s` / `4.12×` at `K=3.0`), **`61.92 TOPS`** `IMMA.16832.S8.S8` prefill (`GLM-5.3 M=4096`), `0` mismatches, `0 B` spill (`sm_89` & `sm_75`) |
| C11/C99 ref, Lean 4 proofs, `test_xefitq_v4_cpu` (`KRQ1`/`KRZ1` + `XEV4`/`XEZ4`) | **Verified (offline CPU)** | `334` Lean 4 theorems (`0 sorry`), ASan+UBSan `-Werror` `ALL PASS`, `0-ULP` disk reconstruction |

## 7. Private HF publishing checklist
1. **Healed-only gate:** verify `kroq_quant_config.json` records `healed: true`, `heal_bytes_added: 0`, Fisher-MCKP allocation, and `0-ULP` disk-reconstruction + `SHA256SUMS` pass (`0` secret/path hits).
2. **Publication-grade `README.md` card (mandatory sections on ALL repos):**
   - **All-Quants Pareto table:** `Text Weights (GB, excl. embed)` + total `GiB` + `xe-serve` VRAM + `sealed6` KL/ΔPPL + **Token Efficiency ratio** + `1×/2× B70` prefill/decode/concurrency vs `BF16`, `EXL3`, `GGUF/INT4`, `NVFP4`, `XeBit`, `FITQ2`.
   - **Hardware Fit & Quant Picker:** clear table for **Arc B580 (12 GB)**, **Arc Pro B60 (24 GB)**, **1× Arc Pro B70 (32 GB)**, and **2× Arc Pro B70 (64 GB `--tp 2`/`--ep 2`/`--pp 2`)** explaining which quant wins on each rig.
   - **`xe-serve` prominence & exact commands** + **WHOLE-sequence verification receipts** (`max_tokens >= 512..1024`, to EOS — **zero** `ndiff=0/64` short stubs, **zero** internal run IDs, **zero** local paths or IPs, never mix `T=0` with `T>0` speeds).
3. **Crash-safe single-stream private upload:** upload to a **private** repo via single-stream throttled HTTP/1.1 (`HF_HUB_ENABLE_HF_TRANSFER=0`, `HF_HUB_DISABLE_XET=1`, `num_threads=1`, `http2=False`, `<= 7.5 MiB/s` cap on USB Wi-Fi hosts like `mt7921u` with active `journalctl -k` `rx urb mismatch` = `0` watchdog; strict `ignore_patterns` excluding `manifest.json`, `r45_verify.json`, `SHA256SUMS.txt`, `*.log`, `*.tmp`, `.bak*`), then run `python3 tools/xe_check_hf_quant.py <repo>` zero-shard check.


