---
name: xe-serve-xefitq-quantizer
description: End-to-end KroQ (Kronecker-Fisher Quantization, canonical KRQ1/KRZ1 with legacy XEV4/XEZ4 compat) quantization, 2-sided Kronecker-Fisher + H_128/svh polish, Lever F sign refinement, pre/post forward-KL healing, Zipf-MCKP tied lm_head packing, FP16 in_scales disk-reconstruction invariant, 4 KiB NVMe MoE allocation, multi-GPU LPT pipeline, safetensors export, and private Hugging Face publishing.
---

# KroQ Quantizer (`KRQ1` / `KRZ1`) — Compact Router

> **Full reference:** read [`docs/reference/kroq-quantizer.md`](../../docs/reference/kroq-quantizer.md) and [`docs/KROQ-GUIDE.md`](../../docs/KROQ-GUIDE.md) before running a quantization, export, or HF upload.

## Non-Negotiable Invariants
- **Exact ABI & wire contract:** canonical magic `KRQ1` / `KRZ1` (legacy `XEV4` / `XEZ4` compat), `16x16_perm_a` tile layout, `suh_before_h128_in`, `fp16_inscale` (`d_suh_f16` preserved without quantization), `zeroslm_3600=true`, `a8_bias_fp32=true`, `frac_bresenham=true`.
- **FP16 `in_scales` disk-reconstruction invariant:** quantize and evaluate using the exact FP16-rounded `in_scales` serialized on disk; never evaluate against unrounded FP32 scales.
- **No W4A4 shortcuts & no KLD-only sign-off:** require full-sequence cross-engine parity against the CPU/C++ reconstructed `W_q` reference on a real exported checkpoint, plus downstream benchmarks (`MMLU`, `ARC-Challenge`, `GSM8K`, `HumanEval`) with paired McNemar `p` and Wilson 95% CI.
- **Memory & host discipline:** stream weights (`--resident-model stream`) and keep Hessian/heal caches on disk (`--heal-cache-in-ram disk --hessian-cache-in-ram disk`) whenever host RAM < `1.5×` model + cache footprint; acquire GPU/RAM `flock` locks before launching local XPU quant jobs.
- **Honest verification labels & private HF publishing:** keep checkpoint verification status explicit (SHA-256 sums, native `xe-serve` prefill/decode receipt, and exact quant mode), and never commit tokens or local paths to git.
