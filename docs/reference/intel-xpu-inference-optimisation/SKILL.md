---
name: intel-xpu-inference-optimisation
description: Use for cross-engine Intel Arc Battlemage Xe2 (bmg_g21/bmg_g31) LLM performance hill-climbing across xe-serve, vLLM XPU, llama.cpp SYCL, TensorFold, exl3xpu, and Strata — covering roofline math, kernel doctor, quantization/KV studies, and AB/BA methodology.
---

# Intel XPU Inference Optimisation (Arc Battlemage Xe2 `bmg_g21` & `bmg_g31`)

> **Jump:** §1 Reference router · §2 Step 0 Preflight & DNR · §3 Step 1 Xe2 roofline math · §4 Step 2 Discipline · §5 Step 3 Lever ROI order · §6 Step 4 Publication gate

Systematic, roofline-first LLM serving optimization across `xe-serve` (`v0.17.0` 35-required/38-total zero-spill AOT floor), `vLLM XPU`, `TensorFold XPU`, `exl3xpu`, `llama.cpp SYCL`, and `Strata`. Isolate every slowdown or error with a 5-second probe, check closed arms (`DNR-001..DNR-068`) before coding, revert losing A/Bs without ego, and ship small opt-in verified wins.

```text
preflight & DNR check -> roofline ceiling -> baseline -> pick highest (gap x likelihood) lever
       ^                                                                          |
       +--- update ledger + PLAN.md <--- accept/reject (controls + quality) <-----+
```

## 1. Reference router (open ONLY the file needed for your current step)

| Task / symptom | Reference / script |
|---|---|
| First-principles Xe2 mental model, 4 regimes & Inkling case study | `references/field-manual-and-case-study.md` |
| Compact `< 1K`-token Xe2 hardware + kernel card for subagents | `references/xe2-agent-compact-skill.md` |
| Diagnosing a slow, spilling, or wrong Xe2 GPU kernel | `references/kernel-doctor/00-start.md` (`01`..`12-dead-ends.md`) + `scripts/diagnose_kernel.py` |
| Starting a new model or open optimization session | `references/workflow-and-intake.md` |
| Xe2 datapaths (`183.5 TF` BF16 / `367 TOPS` INT8 / `734 TOPS` INT4), SKU BW & offload ceilings | `references/ceilings.md` + `scripts/b70_ceiling.py` (`examples/*.json`) |
| Dual-GRF `128`/`256` zebins, DPAS/ESIMD/OpenCL patterns, VMEM `offset==0` law & AB/BA kernel timing | `references/kernels-xe2.md` |
| Quantization hierarchy (`EXL3 mul1`, `HF-INT4-G16` GPTQ, `TFQ3`, `MXFP4`/`FP8`) & drafter economics | `references/quantization.md` |
| Compressed KV (`k8v4`, Manifold, Hadamard 3b/4b, FP8 512K Chunked-LSE) & SWA capacity | `references/kv-and-context.md` |
| 6-engine matrix, dual-B70 P2P TP2, heterogeneous `1..N` `--pp auto`, `--ep 2` & split fleets | `references/engines-and-topology.md` |
| Top 15 XPU levers ordered by measured ROI + hardware-portable MoE levers | `references/levers.md` |
| Closed arms (`DNR-001..DNR-068`), Level-Zero/NEO/IGC/SYCL/Triton/vLLM/VMEM traps | `references/gotchas.md` |
| 3-class correctness lanes, interleaved AB/BA, realistic sampling & 24-point forensic audit | `references/methodology.md` |
| Artifact sanitization, `benchmarks.v1.json`, 12-gate CI & 2× visuals / Round-3 delta data | `references/publishing.md` · `references/xe2-round3-delta-data.md` |

## 2. Step 0: Preflight & Closed-Arm Gate (Zero GPU Waste)

1. Check `references/gotchas.md` and `references/kernel-doctor/12-dead-ends.md` first — never re-run a closed arm unless its **Revisit when** condition holds.
2. Run `python3 skills/intel-xpu-inference-optimisation/scripts/b70_preflight.py`: verify non-display card PCI ID, free VRAM (`vram_mm`), unchanged power cap, idle temp (`<= 55 C` non-display / `<= 68 C` display `DNR-024`), zero competing GPU processes, `MemAvailable >= 20 GiB`, and `>= 512 MiB` `/` disk reserve.
3. Inspect raw `config.json`/`params.json` and safetensors/GGUF tensor headers (`DNR-014`); declare card count, context target, realistic model-card sampling, and correctness lane upfront.

## 3. Step 1: Price the Intel Xe2 Roofline First (`scripts/b70_ceiling.py`)

- **Measured Battlemage constants (`references/ceilings.md`):**
  - Pin GDDR6 BW: **B70/B65 `608 GB/s`** (`~590 GB/s` L0 read roof; `564 GB/s = 95.6%` achieved on `EXL3 mul1`; `~525 GB/s` conservative copy), **B60/B580 `456 GB/s`**, **B570 `380 GB/s`**, **Pro B50 `224 GB/s`**.
  - B70 XMX DPAS (`~2.80 GHz`): **`183.5 TFLOPS` BF16/FP16 (`K=16`)** (`~75–85 TF` large-GEMM sustained @ 230W), **`367.0 TOPS` INT8 (`K=32`)**, and opt-in **`734.0 TOPS` `INT4×INT4` (`K=64`)** on `H128` group-64 rotated activations (`W4A4` drafters or large-`(K,N)` dense `StripInt4` above $M \gtrsim 453$ GDDR6 / $M \gtrsim 64$ L2). **No native FP4/FP8 DPAS on Xe2** (byte-storage + register/L2-strip unpack).
- **Ceilings:** Decode `active_bytes_per_tok / sustained_BW` (speculative divides target bytes by mean accepted `a` + `k` draft steps); Prefill `(2 * active_params + attn_flops) / practical_TFLOPS`; Offload `read_GB_s / cold_GB_per_tok`. Require `>= 10%` removable E2E wall-time share before any `> 1 h` job or custom kernel.

## 4. Step 2: Non-Negotiable Discipline (`references/methodology.md`)

1. **Freeze correctness lane before running:** **Class 1** bit-identical (`ndiff = 0` / `sha256`); **Class 2** reordered FP32 (`FP64/FP32` oracle + `0` answer-span flips); **Class 3** lossy quant (predeclared KL + task gate).
2. **One variable per arm** on the engine of record; check VRAM tiers (`>= 2 GiB` preferred C1) and arithmetic canaries (`"14" not "30"` `DNR-009`).
3. **Real model-card sampling across full context (`0 -> max`)** using server `usage` token counts (never SSE chunks `DNR-015` or `--greedy` speed headlines); verify `prefix_cache_hits == 0` on cold prefill and never profile 2-card B70 with `unitrace --device-timing` (`DNR-028`).
4. **Clean operations & anti-reward-hacking:** drain + `SIGTERM` (never force-kill mid-prefill), gate custom kernels opt-in, and freeze prompt `sha256`s, output lengths (`>= 128`), and sampling before tuning.

## 5. Step 3: Proven Intel XPU Lever Order (`references/levers.md`)

1. **Preserve native checkpoint quantization** (`EXL3 mul1`, `NVFP4/MXFP8`, `MXFP4/FP8`) before requantizing (`DNR-009`, `DNR-041`).
2. **Eliminate hidden FP32 weight casts, redundant `IN_ORDER` barriers & host syncs** (in-graph top-64 replay `2 -> 1` syncs/tok, batched prefix-restore `sync()`).
3. **Enable decode graph replay** (`xe-serve` recorded L0 lists + `KernelDispatchCache`, vLLM `-cc.cudagraph_mode=FULL_DECODE_ONLY`, `GGML_SYCL_ENABLE_GRAPH=1`).
4. **Tune SWA `--max-num-batched-tokens` (`mbt=512..1024`) & compressed KV (`k8v4` / `int8` / FP8)** for `2×–3×` max context.
5. **Speculative decoding (`MTP`, `DFlash-2`/`Glimpse`, `DSpark`, `SoloSpec`)** with greedy `ndiff = 0` verification and adaptive `K` / backoff.
6. **Topology:** two independent servers for multi-user throughput; peer-store `--tp 2` (matched GPUs) or VRAM×BW×endpoint `--pp auto` (`8–16 KiB/tok` hop) for single-model capacity/latency.
7. **Custom AOT `bmg_g21`+`bmg_g31` dual-GRF (`128` decode / `256` prefill) `0-spill` OpenCL / CUTLASS Xe2 kernels** once config levers plateau.

## 6. Step 4: Qualification & Publication Gate (`references/publishing.md`)

Pass deterministic math/JSON/code/multi-turn + multi-depth needle retrieval, non-empty final-answer check under reasoning budgets, clean `dmesg`/VRAM baseline, and full privacy/gate checks (`check-repo.py` / `audit_static.py`).
