# ADR-006: Qwen3.5 / Qwen3.8 Hybrid GDN + Full-Attention Engine (XeBit4)

- **Status:** Accepted (with R1(a) + N1 applied)
- **Date:** 2026-12-03
- **Target Models:** `Qwen3.8-27B-XeBit4` (`Qwen3_5ForConditionalGeneration`, `model_type: "qwen3_5"` / `"qwen3_5_text"`), and any dense `Qwen3.5` / `Qwen3.6` / `Qwen3.8` hybrid GDN+FullAttn `XeBit4` checkpoint (e.g., `Qwen3.5-9B-XeBit4`).
- **Target Hardware:** Intel Arc Pro B50 / B60 (`bmg_g21`), Arc Pro B65 / B70 (`bmg_g31`), plus portable SPIR-V JIT fallback.

---

## 1. Architecture & Exact On-Disk Contract (DNR-014)

Verified directly from `config.json` and all 2,687 safetensors headers of `Qwen3.8-27B-HF-INT4-G16-BC` (`64` layers, `H=5120`, `I=17408`, `V=248320`, `tie_word_embeddings=false`, `rms_norm_eps=1e-6`, `quant_method ∈ {"hf_int4_g16", "xebit", "xebit4"}`, `Had128NoPerm`, optional `bias_corr`):

- **Layer schedule (`layer_types`, `64` layers):** 48 `linear_attention` (GDN) + 16 `full_attention` (`l % 4 == 3`, i.e., layers 3, 7, ..., 63).
- **Prefix detection:** `model.language_model.` if `model.language_model.embed_tokens.weight` exists, else `model.`. Vision tensors (`model.visual.*`) and optional `mtp.*` tensors (`0.79 GiB` BF16) are ignored in Phase 1 (target engine).
- **Norm weight conventions (verified on-disk & in vLLM `qwen3_next.py` / `layernorm.py`):**
  - `input_layernorm.weight [H]`, `post_attention_layernorm.weight [H]`, `self_attn.q_norm.weight [256]`, `self_attn.k_norm.weight [256]`, and final `norm.weight [H]`: **`Qwen3NextRMSNorm` = `GemmaRMSNorm`**, i.e., `y = rmsnorm(x, eps) * (1.0f + w)` (including `model.norm`, whose mean is ~0.94 so effective scale is ~1.94, matching vLLM).
  - `linear_attn.norm.weight [128]`: **`RMSNormGated(norm_before_gate=True)`**, i.e., `y = rmsnorm(o, eps) * w * silu(z)` (standard `w`, **NOT** `1 + w`, per-head `D_v = 128`).
- **Fail-closed loader assertions (DNR-014):**
  - Assert `quant_method ∈ {"hf_int4_g16", "xebit", "xebit4"}`, `layout == "xe2_dpas_native_v1"`, `group_size == 16`, `hadamard_block == 128`, `rotation == "Had128NoPerm"`.
  - Verify `sign_sha256_by_k` when present; when absent (as in `Qwen3.8-27B-HF-INT4-G16-BC`), generate signs deterministically from `had_seed` (`101`) using the exact `torch.Generator(cpu).manual_seed(had_seed * 100003 + K)` formula.
  - Assert `embed_tokens.weight` and `lm_head.weight` are `BF16 [V, H]`.
  - Assert every quantized linear has `q_pack: I32 [K/8, N]`, `u_pack: I16 [K/64, N]`, `d_row: F32 [N]`, optional `bias_corr: F32 [N]`, matching exact `(K, N)` from `config.json`.
  - Assert every GDN layer has `A_log` (`BF16`/`F32 [Hv]`, upcast to FP32 at load), `dt_bias` (`BF16`/`F32 [Hv]`, upcast to FP32), `conv1d.weight: BF16 [C_qkv, 1, 4]` (`C_qkv = 2*Hk*Dk + Hv*Dv = 10240`), `norm.weight: BF16 [Dv]`.

---

## 2. Sublayer Exact Math

### 2.1 GDN (`linear_attention`, 48 layers)
Geometry for Qwen3.8-27B: `Hk = 16`, `Dk = 128`, `Hv = 48`, `Dv = 128`, `C_qkv = 2048 + 2048 + 6144 = 10240`, `conv_kernel = 4`, `gqa_gdn = Hv / Hk = 3`.

1. **Input Projections (`XeBit4`, aligned to `N % 256 == 0` for XMX DPAS):**
   - Fuse `in_proj_qkv [5120 -> 10240]` + `in_proj_z [5120 -> 6144]` into **one** 256-aligned `XeBit4` linear **`in_proj_qkvz [5120 -> 16384]`** (`16384 = 64 × 256`).
   - Fuse `in_proj_a [5120 -> 48]` + `in_proj_b [5120 -> 48]` into **`in_proj_ab [5120 -> 96]`** (`96 = 3 × 32`, handled natively by both `hf_decode_fused` and `hf_dpas` tail bounds).
2. **Causal Depthwise `conv1d` + `SiLU` (`kernel_size = 4`, no bias) — Safe for Arbitrary `M`:**
   Maintain a 16-slot BF16 ring buffer `conv_ring [16, C_qkv]` per GDN layer (`320 KiB` per layer, `15.0 MiB` total).
   - Kernel parallelizes strictly over channels `c ∈ [0..C_qkv-1]`; each work-item loops sequentially over `m = 0..M-1` in registers:
     - Initialize register shift window `(p3, p2, p1)` by reading ONLY pre-batch history `(pos0 - 3, pos0 - 2, pos0 - 1)` from `conv_ring[slot & 15, c]` (zero if index `< 0`).
     - For `m = 0..M-1`: read `cur = raw_qkv[m, c]`, compute `u = w0*p3 + w1*p2 + w2*p1 + w3*cur` (`#pragma OPENCL FP_CONTRACT OFF`), write `qkv_conv[m, c] = bf16(u / (1 + exp(-u)))`, shift `(p3, p2, p1) = (p2, p1, cur)`.
     - Ring writeback (rollback-safe!):
       - When `commit_ring == 1` (serial decode `M=1` or chunked prefill `M<=128`): write ONLY the last `min(M, 3)` positions (`m >= max(0, M - 3)`) into `conv_ring[(pos0 + m) & 15, c]` (or all `M` when `M <= 3`). Zero slot overwrite hazard for ANY `M`!
       - When `commit_ring == 0` (speculative verify): **never mutate `conv_ring` during verify**; verify saves `raw_qkv` (pre-conv) and `ab` to scratch (`~0.95 MiB/tok`), and the commit step recomputes conv+SiLU for `0..n_commit-1`, replays `S`, and writes ONLY the last `min(n_commit, 3)` accepted raw rows to `conv_ring[(pos0 + m) & 15, c]`!
       - *(Note: any future speculative block size with `M > 13` e.g. DFlash-2 `B=16` requires a 32-slot ring or scratch-only verify + commit, which this `commit_ring == 0` design already supports for arbitrary `M`!)*
3. **Gated DeltaNet Recurrence (FP32 State `S [Hv, Dv, Dk]` = `48 × 128 × 128 × 4 B = 3.0 MiB` / layer, `144 MiB` total) & Exact Rollback:**
   Per head `hv ∈ [0..Hv-1]`, `hk = hv / (Hv / Hk)`:
   - For each token `t = 0..M-1`:
     - `x_a = float(a[t, hv]) + dt_bias[hv]`
     - `sp = (x_a <= 20.0f) ? log(1.0f + exp(x_a)) : x_a`
     - `decay = exp(-exp(A_log[hv]) * sp)`
     - `beta = 1.0f / (1.0f + exp(-float(b[t, hv])))`
     - `q_norm = q_raw[t, hk, :] * rsqrt(sum(q_raw^2) + 1e-6f) * rsqrt((float)Dk)`
     - `k_norm = k_raw[t, hk, :] * rsqrt(sum(k_raw^2) + 1e-6f)`
     - Per value row `v ∈ [0..Dv-1]` (state vector `s = S[hv, v, 0..Dk-1]`):
       1. `s *= decay`
       2. `kv_mem = dot(s, k_norm)`
       3. `delta = (v_raw[t, hv, v] - kv_mem) * beta`
       4. `s += delta * k_norm`
       5. `o[t, hv, v] = dot(s, q_norm)`
   - **Xe2 Kernel Mapping (`qwen3_gdn_step_f32`, 0-spill):**
     - Grid `(Hv, Dv / 8, 1)` = `(48, 16, 1)` = `768` WGs; local size `128` (`8` subgroups × `16` lanes).
     - Each subgroup owns 1 row `v` (`float8 s_row` = 8 FP32 elements per lane = 128 dims, 0 SLM, 0 spill).
     - `s_row` is loaded from `S_committed` ONCE, updated across `t = 0..M-1` in registers, and:
       - If `commit_state == 1` (serial decode `M=1` and chunked prefill `M<=128`): written back to `S_committed` ONCE!
       - If `commit_state == 0` (speculative verify `M > 1`): `S_committed` is **NOT modified**; the verify pass saves pre-conv `raw_qkv [M, C_qkv]` and `ab [M, 2*Hv]` per GDN layer into scratch (`~0.95 MiB/tok`, `~7.6 MiB` at `M=8`).
     - **Speculative Commit Step (`commit_gdn_state(n_commit)`):** once sampling selects `n_commit = n_acc + 1` accepted tokens, recomputes conv+SiLU from `conv_ring` + saved `raw_qkv[0..n_commit-1]`, replays ONLY `t = 0..n_commit-1` onto `S_committed`, and writes ONLY the last `min(n_commit, 3)` accepted raw rows into `conv_ring` (`288 MiB` = `302 MB` read+write ≈ `~0.58 ms` across all 48 layers, zero extra `144 MiB` snapshot VRAM!).
4. **Gated RMSNorm (`qwen3_gdn_norm_gate_bf16`):**
   - Per `(m, hv)`: `rms = rsqrt(mean(o^2) + eps)`, `y[v] = bf16(o[v] * rms * norm_w[v] * silu(z[v]))`.
5. **`out_proj` (`XeBit4` `[6144 -> 5120]`)** + residual add.

### 2.2 Full Attention (`full_attention`, 16 layers)
Geometry for Qwen3.8-27B: `Hq = 24`, `Hkv = 4`, `D = 256`, `gqa = 6`, `attn_output_gate = true`, `partial_rotary_factor = 0.25` (`rotary_dim = 64`), `rope_theta = 10000000`.

1. **Fused QKV+Gate Projection (`XeBit4`):**
   - Fuse `q_proj [5120 -> 12288]` (interleaved `[24, 2, 256]` = `q_head, gate_head`) + `k_proj [5120 -> 1024]` + `v_proj [5120 -> 1024]` into `[5120 -> 14336]` (`14336 = 56 × 256`).
2. **Fused Split + `(1+w)` QK-RMSNorm + Partial NeoX RoPE (`rotary_dim=64`) + KV Store (`qwen3_qkv_gate_norm_rope_store_bf16`):**
   - Extracts `q [M, 24, 256]` and `gate [M, 24, 256]` from per-head interleaved `[h, 0..255]` and `[h, 256..511]`.
   - Applies `GemmaRMSNorm` (`1 + q_norm`, `1 + k_norm`, `eps=1e-6`).
   - Applies NeoX half-rotation RoPE on dims `[0..31]` & `[32..63]` (`inv_freq[i] = 10000000^(-2i/64)` computed in FP32 matching vLLM `rotary_embedding/base.py`, text-only `pos_t == pos_h == pos_w` so `mrope_interleaved` equals standard NeoX order), passes `[64..255]` unchanged.
   - Writes `k_cache [pos, 4, 256]` and `v_cache [pos, 4, 256]` (BF16).
3. **Attention (`attn_gqa_bf16_d256` / `attn_prefill_gqa_bf16_d256` — existing 0-spill kernels):**
   - Reuses existing `xe2_ops` `d256` kernels with `scale = 1/sqrt(256) = 0.0625f`, `gqa = 6` (`lx = 96` threads).
4. **Output Gate (`qwen3_attn_gate_mul_bf16`):** `attn_out[i] = bf16(attn_out[i] * sigmoid(gate[i]))` -> `o_proj [6144 -> 5120]` + residual add.

---

## 3. Corrected VRAM Budget & Speed Roofline (Qwen3.8-27B-XeBit4)

| Component | Size (GiB) | Notes |
|---|---:|---|
| Resident text weights (`XeBit4` linears + BF16 embed/lm_head) | **`16.82 GiB`** (`18.06 GB`) | Excludes `visual.*` & `mtp.*` (`0.79 GiB`) |
| 48× GDN FP32 State `S` (`144 MiB`) + 16-slot `conv_ring` (`15 MiB`) | **`0.16 GiB`** | Constant O(1) w.r.t. sequence length |
| 16× FullAttn BF16 KV (`max_seq=32768`, `64 KiB/tok`) | **`2.00 GiB`** | Fits 32K easily even on 24 GB B60/B65! |
| Scratch + Logits (+ 8 MiB verify scratch) | **`0.35 GiB`** | |
| **Total @ 32K context** | **`19.33 GiB`** | **Fits comfortably on 1× Arc Pro B60/B65 (24 GB) & B70 (32 GB)!** |

- **Decode bandwidth roofline on 1× B70 (`525 GB/s`):**
  - Bytes streamed per serial decode token: `12.97 GB` (quantized linears) + `2.54 GB` (`lm_head`) = **`15.52 GB`** (embedding is a single-row lookup) + `0.302 GB` (`288 MiB`) GDN state R/W = **`15.82 GB` -> `~30.1 ms` (`~33 tok/s` ceiling at 0K)**.
  - At **32K context**: `+2.15 GB` FullAttn KV read -> **`~34.2 ms` (`~29 tok/s` ceiling at 32K)**!
  - At `M=128` prefill: GDN kernel does `~33.8 GFLOP` across 48 layers -> compute-bound **`>= ~1.5 ms`** per 128-token chunk (still tiny vs XMX linear prefill!).
  - Speculative decoding speedups (`SuffixDrafter` / future `MTP` / `DFlash-2`) will be measured empirically — no rate assumed in advance.

---

## 4. Verification Plan
1. Compile `kernels/qwen3_gdn.cl` inside `kernels/build_all.sh` with exact kernel count & **0 register spills** on both `bmg_g21` and `bmg_g31` + `.spv`.
2. **Cross-Engine Parity vs `vllm-hf-int4-g16-xpu` (`vllm/vllm-openai-xpu:v0.31.0`):** top-1, top-20 logprob diff, KL, and greedy token match on `capital`, `code`, `math`, `spanish`.
3. **AOT vs `--force-spirv` JIT:** `max_abs_logit == 0.00000000`, `tokens_exact == True`.
4. **Model-Card Sampling (`temp=1.0, top_p=0.95, top_k=20`, `seed=42`):** `code`, `math`, `reasoning`, `spanish`, `8K`, `32K`, `--suffix-draft 4` (verifying `S_committed` + `conv_ring` rollback exactness!), boundaries (`len=1, 4, 5, 127, 128, 129`), and OOM guard.

### Optional shared-KV Verify

On Qwen3 Hybrid models with 24 query heads, 4 KV heads and head dimension 256,
DFlash-2 target Verify can share BF16 key/value loads between two adjacent query
rows. Each row keeps its own causal bounds and split and uses the existing
Stage-2 reduction. The option applies to contiguous Verify batches of 2–8 rows
with BF16 KV on a single GPU.
The default uses the release kernel pack and the original dispatch.

With the normal release pack installed, build the additional module and set the
option on the Xe-Serve process:

```bash
ONLY_STEMS=qwen3_verify_shared_kv bash kernels/build_all.sh
XE_Q3_VERIFY_SHARED_KV=1 ./build/xe-serve serve \
  --model ./models/target --kernels kernels \
  --dflash2 ./models/drafter --dflash2-lmhead ./models/drafter/lm_head.safetensors \
  --draft-k 7 --kv-quant bf16
```

This builds both Battlemage AOT variants and the portable SPIR-V module. Run
the model-independent BF16 and causal-mask checks on an available Xe2 device:

```bash
c++ -std=c++20 -O2 -Wall -Wextra tests/test_qwen3_shared_kv_gpu.cpp \
  src/l0_runtime.cpp -lze_loader -pthread -o build/test_qwen3_shared_kv_gpu
build/test_qwen3_shared_kv_gpu kernels
build/test_qwen3_shared_kv_gpu kernels --force-spirv
```

Set `XE_SERVE_TS_PROFILE=1` for the optional isolated attention timings.
