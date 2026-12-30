---
name: xe-serve-xefitq-quantizer
description: End-to-end KroQ (Kronecker-Fisher Quantization, canonical KRQ1/KRZ1 with legacy XEV4/XEZ4 compat) quantization, 2-sided Kronecker-Fisher + H_128/svh polish, Lever F sign refinement, pre/post forward-KL healing, Zipf-MCKP tied lm_head packing, FP16 in_scales disk-reconstruction invariant, 4 KiB NVMe MoE allocation, multi-GPU LPT pipeline, safetensors export, and private Hugging Face publishing.
---

# KroQ Quantizer (`KRQ1` / `KRZ1`) — Compact Router

> **Full reference:** read [`docs/reference/kroq-quantizer.md`](../../docs/reference/kroq-quantizer.md) and [`docs/KROQ-GUIDE.md`](../../docs/KROQ-GUIDE.md) before running a quantization, export, or HF upload.

## Non-Negotiable Invariants
- **Exact ABI & wire contract:** canonical magic `KRQ1` / `KRZ1` (legacy `XEV4` / `XEZ4` compat), `16x16_perm_a` (`TC16`) tile layout, `suh_before_h128_in`, `fp16_inscale` (`FLAG_SUH_IS_FP16` bit-10, `d_suh_f16` preserved without quantization), `zeroslm_3600=true`, `a8_bias_fp32=true`, `frac_bresenham=true`.
- **Normative transform order:** `diag(svh) · H_out · W_q · H_in · diag(suh)` — NEVER `H_out · diag(svh) · W_q` (`-19.97 dB` collapse!).
- **Tail-biting closure:** Trellis encoder MUST enforce `state[255] == init_state` on the final pass (else `6.45×–146×` head MSE spike).
- **FP16 `in_scales` & fail-closed verifier:** Clamp `in_scales` to FP16-safe `[2^-14, 65504]`, round `suh` to FP16 *before* quantization, reject non-finite weights/scales and constant Fisher vectors, verify companion tensors + `KRZ1` payload offsets/totals + `FLAG_SUH_IS_FP16` bit-10 + canonical `TC16` layout.
- **MCKP R-D slope:** Use empirical per-rung `ΔSQNR(n16)` — never constant `5.8 dB/bpw` (drops to `4.45 dB/bpw` at `5–6 bpw`).
- **No W4A4 shortcuts & no KLD-only sign-off:** require full-sequence cross-engine parity against the CPU/C++ reconstructed `W_q` reference on a real exported checkpoint, plus downstream benchmarks (`MMLU`, `ARC-Challenge`, `GSM8K`, `HumanEval`) with paired McNemar `p` and Wilson 95% CI.
- **Memory & host discipline:** stream weights (`--resident-model stream`) and keep Hessian/heal caches on disk (`--heal-cache-in-ram disk --hessian-cache-in-ram disk`) whenever host RAM < `1.5×` model + cache footprint; acquire GPU/RAM `flock` locks before local XPU quant jobs.
- **Honest verification labels & private HF publishing:** state SHA-256 sums, native `xe-serve` prefill/decode receipt, and exact quant mode; never commit tokens or local paths to git.
