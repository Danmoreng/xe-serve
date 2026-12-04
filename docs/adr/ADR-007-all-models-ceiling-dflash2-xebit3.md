# ADR-007: All-Model Roofline Ceiling Push, Native DFlash-2, and Native XeBit3 / XeBit3.6m (`xe-serve v0.2.0`)

**Status:** Implemented (v0.2.0)  
**Target Hardware:** Intel Arc Pro B70 / B65 (`bmg_g31`, 32 GB, ~525–574 GB/s sustained GDDR6), Intel Arc Pro B60 / B50 (`bmg_g21`, 24 GB / 16 GB), portable SPIR-V fallback.

---

## 1. Measured Diagnosis (100% DRAM-Cold Microbenchmarks on `card0`, Incompressible Random Weights)

Profiling `xe-serve v0.1.0` on `1× Arc Pro B70` (`card0`, 230 W) revealed why `Qwen3.8-27B` speculative verify (`M=8`) ran at **`77.6 ms/step`** instead of the **`~32–36 ms`** GDDR6 roofline, and exposed identical unused speedups in `Nanbeige4.3-33B` and `Gemma-4-26B-A4B`:

| Kernel / Stage (`Qwen3.8-27B-XeBit4`) | `v0.1.0` Path | `M=1` Cold | `M=8` Cold | Proposed XMX Path (`M=8`) | Saved @ `M=8` |
|---|---|---:|---:|---:|---:|
| 64L Dense Linears (`12.06 GB`) | `hf_decode_fused_m1/m8` (SIMT) | `22.45 ms` (`558–574 GB/s`) | **`49.05 ms`** (`212–297 GB/s`) | `hf_dpas_m8_sk4` (`W4A8`): `30.24 ms` / `16-bit DPAS` (`W4A16`): `33.68 ms` (+ `sk8_wgn1` for `N<=6144`: `-4.5 ms`) | **`-18.8 to -23.3 ms`** |
| `lm_head` (`248320 × 5120`, `2.54 GB`) | `lm_head_bf16_gemv_softcap` (SIMT) | `4.71 ms` | **`11.55 ms`** | `ink2_bf16_xmx_f32` (XMX BF16 DPAS) + argmax: **`4.42 ms`** (`4.32 ms` @ `M=1`) | **`-7.13 ms`** |
| `in_proj_ab` (`48 × [96, 5120]`) | 48 separate 3-WG launches | `0.52 ms` + 48 barriers | `0.52 ms` + 48 barriers | Concatenate into `in_proj_qkvz` at load time (`N=16384+96=16480`, multiple of 32) | **`~0.8–1.2 ms`** |
| `GDN step` (`48L`, `S_state` FP32) | `qwen3_gdn_step_f32` | `0.40 ms` | `1.77 ms` (+ commit) | Keep exact FP32 recurrence (only 1.77 ms) | — |
| Level Zero Graph Replay | `M=1` only | recorded | **unrecorded** | Record `graph_verify_m8_` (+ `m5_` for Suf-4) | **`~4–6 ms`** |
| **Total `M=8` Verify Step** | `v0.1.0` | `33.6 ms` (`29.8 tok/s`) | **`77.6 ms`** | **`~34–38 ms` (`XeBit4`), `~27–30 ms` (`XeBit3`)** | **`-40+ ms (2.2×)`** |

**Roofline Impact Across All 4 Models:**
1. **`Qwen3.8-27B`:** `32.7 tok/s` (`v0.1.0` Suf-4) -> **`~110–155 tok/s` (pre-implementation projection; live measured: `145.2 tok/s` Code, `109.6 tok/s` Math) lossless** with `XeBit4 + DFlash-2 (K=7)`, and **`~135–185 tok/s (pre-implementation projection; live measured: 145.2–152.2 tok/s Code, 107.1–109.6 tok/s Math)` lossless** with `XeBit3 + DFlash-2 (K=7)`!
2. **`Nanbeige4.3-33B` (`llama_model.cpp`):** Same SIMT `hf_decode_fused_m2..m8` (`nb_mlp_gu` `0.279 -> 0.160 ms`, `nb_mlp_dn` `0.181 -> 0.111 ms`) + SIMT `lm_head` + unrecorded `M=5/8` verify -> XMX verify + XMX `lm_head` + verify Graph Replay lifts both serial (`M=1` XMX `lm_head`) and speculative (`Suf-4/Suf-7`).
3. **`Gemma-4-26B-A4B` (`gemma4_model.cpp`):** Switch `lm_head` (`262,144 × 2,816`) to XMX BF16 DPAS (`-4 ms` @ `M=5`, `-0.4 ms` @ `M=1`) + record `M=5` verify graph + profile `M=1` MoE gap (`10.35 ms` vs `6.67 ms` ceiling).
4. **`Inkling-2-Mini` (`inkling2_model.cpp`):** Already uses XMX `lm_head` + `M<=16` Graph Replay; sweep `DSpark K=5, 6, 7` under model-card sampling (`T=1.0, p=1.0`; `100.5 tok/s` was greedy-only — live measured `T=1.0, p=1.0`: `52.2` serial / `68.5` DSpark K=5).

---

## 2. Key Design Decisions & Questions for Opus 5.5

### D1. `M=8` Verify Precision: `16-bit Digit-Split W4A16 DPAS` vs `W4A8 DPAS`
- On `card0` (DRAM-cold):
  - `W4A8` (`fused_fwht128_actq` + `hf_dpas_m8_sk4`): `30.24 ms` (`~26 ms` with `sk8_wgn1` on `N<=6144`).
  - `W4A16` 16-bit balanced digit split (`fused_fwht128_actq16` + `hf_dpas_m16_sk4(dump=1)` + `hf_digit_combine_bf16`): `33.68 ms` (`~29.5 ms` with `sk8_wgn1`).
- **Trade-off:** `W4A16` digit-split costs only **`~3.4 ms` (+10%)** over `W4A8`, while preserving **16-bit activation precision (`[-32639, +32639]`)** so `M=8` verify matches `M=1` `hf_decode_fused_m1` (`W4A16`) to near-exactness (`drafted == serial` lossless invariant!).
- **Proposal:** Default to **`16-bit W4A16 DPAS`** for `M=2..8` verify so lossless speculative parity (`drafted == serial` greedy exactness AND identical sampling distribution) holds cleanly across all models, and expose an explicit opt-in `--verify-w4a8` (or benchmark both on `Qwen3.8` greedy parity first to measure exact `M=8` vs `M=1` match rate!).
- **Question for Opus:** Should `hf_dpas_m8_sk8_wgn1` and `hf_dpas_m16_sk8_wgn1` (`WG_N=1, K_SPLIT=8`, 128 threads/WG, `slm_acc[8][1][SG_M][16]`) be added to `hf_int4_kernels.cl` for `N <= 6144`? Verify SLM size (`8*1*16*16*4 = 8 KiB` for `m16`, `4 KiB` for `m8`) and register pressure (0-spill gate on `bmg_g21` + `bmg_g31`).

### D2. Fusing `in_proj_qkvz` + `in_proj_ab` in `Qwen3HybridEngine`
- In `Qwen3.8-27B` GDN layers (`48` layers):
  - `in_proj_qkvz`: `K=5120, N=16384`, `had_block=128`
  - `in_proj_ab`: `K=5120, N=96`, `had_block=128` (only 3 workgroups!)
- Both share the identical input `d_norm_` (`[M, 5120]`), same `had_block=128`, same `had_seed=101`, and `N_qkvz=16384`, `N_ab=96` are both multiples of 32.
- **Safety gate (DNR-014 + `XeBit3.6m` mixed-bit!):** Only fuse when `in_proj_qkvz` and `in_proj_ab` have the **exact same bit-width (`bits`), `had_block`, `had_seed`, and `bias_corr` presence**! Otherwise fall back to separate launches cleanly!
- Output row stride becomes `16480`: `qkvz = [0..16383]`, `ab = [16384..16479]`. `qwen3_gdn_conv_silu_bf16` and `qwen3_gdn_norm_gate_bf16` already take `in_stride` (we pass `16480` and add an `ab_stride` / `ab_offset` param to `qwen3_gdn_step_f32` — or slice `[M, 96]` into `ab_save` during verify!).

### D3. XMX BF16 `lm_head` (`M=1..8`) + Fused Argmax
- `ink2_bf16_xmx_f32` (`inkling2_ops.cl`) hits **`4.32 ms` @ `M=1`** and **`4.42 ms` @ `M=8`** for `V=248,320, H=5,120` (vs `4.71 ms` / `11.55 ms` SIMT).
- Supports `softcap` (`0.0f` for Qwen3.8/Nanbeige, `30.0f` for Gemma-4!).
- Followed by a tiny 2-stage argmax kernel (`lm_head_argmax_stage1` + `argmax_reduce_stage2`, ~`0.05 ms` at `M=1..8`), OR fuse per-WG max reduction directly into a new `lm_head_bf16_xmx_f32_argmax` in `xe2_ops.cl` so we avoid writing-then-re-reading `8 × 248K × 4 = 8 MB` when `logits_out == nullptr`! (When sampling or dumping logits, it writes `logits_out` too!)
- **Verify `V % 32` / tail handling** (`Qwen3.8`: `V=248320`, `248320 % 128 == 0`; `Gemma-4`: `262144 % 128 == 0`; `Nanbeige`: `166912 = 1304 * 128`, `166912 % 128 == 0`! Keep `n0 + r < V` bounds checks for safety!).
- **Verify `intel_sub_group_2d_block_read_16b_32r16x2c` requirements:** `K * 2` pitch multiple of 64 bytes (`H % 32 == 0` — holds for `5120`, `2816`, `7168`, `2304`), `W` pointer 64-byte aligned (`l0_.alloc_device(..., 64)`), `K % 32 == 0`.

### D4. Native `DFlash-2` Drafter (`src/qwen3_dflash2.{hpp,cpp}` + `kernels/qwen3_dflash2.cl`)
Exact match to vLLM `DFlash2Qwen3ForCausalLM` + `DFlash2Speculator`:
1. **Target Tap Capture (`Qwen3HybridEngine`):**
   - `dflash_config.target_layer_ids = [5, 19, 33, 47, 61]` (1-based `layer_idx + 1` per `qwen3_next.py:723` / `qwen3_5.py`!).
   - After 0-based target layer `l ∈ {4, 18, 32, 46, 60}`, the post-layer hidden state is `h_post = d_hidden_ + d_mlp_out_`.
   - Because `qwen3_add_rmsnorm_1pw_bf16` at layer `l+1` writes `hr[i] = bf16(hr[i] + dr[i])` IN-PLACE into `d_hidden_`, copy `d_hidden_` RIGHT AFTER `qwen3_add_rmsnorm_1pw_bf16` of layer `l+1` (`l+1 ∈ {5, 19, 33, 47, 61}`) into `d_aux_taps_[m, tap_idx * H .. (tap_idx+1) * H - 1]`!
   - Handle general `1 <= id <= num_layers` (if `id == num_layers`, capture after final `add_rmsnorm` before `lm_head`).
   - Layout: `d_aux_taps_` has shape `[M, 5 * 5120]` (`BF16`), matching `torch.cat(aux_hidden_states, dim=-1)`.
2. **Context KV Ingest (`ingest_context(d_aux_taps, pos0, n_ctx)`):**
   - Called after prefill (only need the last `min(prompt_len, sliding_window)` tokens! Exact for `sliding_window=2048` and avoids wasted work at 32K prefill!).
   - Called after each verify step (`n_ctx = n_accepted ∈ [1..8]`, positions `[verify_pos0 .. verify_pos0 + n_accepted - 1]`).
   - Math:
     - `fc_out = d_aux_taps @ fc.weight^T` (`BF16 [n_ctx, 25600] -> [n_ctx, 5120]`, using XMX BF16 DPAS `ink2_bf16_xmx_bf16`!).
     - `normed_ctx = rmsnorm_plain(fc_out, hidden_norm.weight, eps=1e-6)` (plain `w`, NOT `1+w`!).
     - For each draft layer `l = 0..4`:
       - `k, v = kv_proj_l(normed_ctx)` (fused `k_proj[1024] + v_proj[1024] = [2048, 5120]` `XeBit4`).
       - `k = rope_neox_128(rmsnorm_plain(k, k_norm_l, eps=1e-6), pos)` (full 128-dim NeoX RoPE, `theta=1e7`).
       - Store `k, v` into sliding KV ring at slot `pos % ring_cap` (`ring_cap = 2048`).
3. **Draft Block Forward (`propose(anchor_tok, anchor_pos, out_draft_7, draft_probs_opt)`):**
   - Query tokens (`B = 8`): `[anchor_tok, mask_token_id × 7]` (`248070`) at positions `[anchor_pos, anchor_pos+1, ..., anchor_pos+7]`.
   - Embed using shared target `embed_tokens` (`scale = 1.0`).
   - Per layer `l = 0..4`:
     - `x = input_layernorm(h)` (plain `w`, eps `1e-6`; fused with prior residual for `l > 0`).
     - `coeff = attention_conv.kernel_projection(x)` (`XeBit4 [8, 5120 -> 1280]`, reshaped `[8, 2, 2, 320]` = `[pos, pre_or_post, tap_0_or_1, group]`).
     - `x_c = dflash2_grouped_conv(x, coeff[:, 0], attn_base_kernel[0], block=8, group=16, taps=2)`:
       - `out[p, c] = (base[0, c] + d[p, 0, c/16]) * x[p, c] + (p >= 1 ? (base[1, c] + d[p, 1, c/16]) * x[p-1, c] : 0)` (FP32 accum -> BF16).
     - `qkv = qkv_proj_l(x_c)` (fused `q[4096]+k[1024]+v[1024] = [6144, 5120]` `XeBit4`).
     - `q = rope_neox_128(q_norm(q), anchor_pos + p)`, `k_b = rope_neox_128(k_norm(k), anchor_pos + p)`.
     - **Non-causal sliding-window attention** (`Hq=32, Hkv=8, D=128`, `scale = 1/sqrt(128)`):
       - Query `p ∈ 0..7` attends to all valid context KV tokens in the sliding window `[max(0, anchor_pos + p - (window - 1)) .. anchor_pos - 1]` PLUS all 8 block KV tokens `k_b[0..7], v_b[0..7]` (non-causal within block!).
       - Block `k_b, v_b` are scratch-only and NEVER written to context KV!
     - `o = o_proj_l(attn_out)` -> `o = dflash2_grouped_conv(o, coeff[:, 1], attn_base_kernel[1], ...)` -> residual add.
     - `post_attention_layernorm` -> `mlp_conv.prepare` -> `gate_up_proj` + `SiLU * up` -> `down_proj` -> `mlp_conv.finish` -> residual add.
   - Final `norm(h[1..7])` (`7` mask positions).
4. **Candidate Selection (`CandidateSelector` + Sequential Walk):**
   - `unary_logits [7, 248320]` via `lm_head`:
     - **Option A (exact):** Shared target BF16 `lm_head` via XMX `ink2_bf16_xmx_f32` (`~4.4 ms` for `M=7`, zero extra VRAM!).
     - **Option B (fast, lossless to target!):** Optional draft-only **INT8 per-row quantized `lm_head`** derived from target `lm_head` at load time (`+1.27 GiB` VRAM, `~2.2 ms` — saves `2.2 ms` per draft step while target verify stays 100% BF16!). Start with Option A for exactness, then test Option B as an isolated arm!
   - Top-16 per row (`[7, 16]` `cand_ids`, `[7, 16]` `unary_logits`) via single-pass GPU top-16 kernel (`~0.15 ms`).
   - `hidden_proj = h_mask @ hidden_projection^T` (`[7, 5120] -> [7, 256]`, `0.02 ms`).
   - Sequential walk (`step = 0..6`):
     - `prev_tok = (step == 0) ? anchor_tok : draft[step - 1]`.
     - For `c = 0..15`: `score[c] = unary_logits[step, c] + dot_f32(pred_cb[prev_tok] * hidden_proj[step], succ_cb[cand_ids[step, c]])`.
     - Greedy: `idx = argmax_c score[c]`; Stochastic (`temp > 0`): sample from `softmax(score / temp)` over the 16 candidates and return the realized 16-candidate draft distribution `q_step`.
   - **Speculative Verification & Exact Lossless Rejection Sampling:**
     - **Greedy (`temp == 0`):** accept longest prefix where `draft[i] == target_argmax[i]`; emit `target_argmax[n_accept]` as bonus token (`1..8` tokens committed).
     - **Stochastic (`temp > 0`, e.g. `T=1.0, top_p=0.95, top_k=20`):**
       - Compute filtered target distribution `p_i` (applying `temperature`, `top_k`, `top_p`, `rep_penalty` identically to serial!).
       - Realized draft distribution `q_i` has support on the 16 candidates (`q_i(t) = softmax(score_i / T)[c]` for `t = cand[i, c]`, `0` elsewhere).
       - Accept `d_i` with probability `min(1, p_i(d_i) / q_i(d_i))`; on first rejection sample bonus token from `norm(max(0, p_i - q_i))`; if all 7 accepted sample bonus token from `p_7`!
       - **Question for Opus:** Verify this exact rejection sampling contract + confirm whether `dflash2` `score[c]` uses raw `temperature` or whether `top_k/top_p` should also be applied to `q_i` (both are lossless to `p_i`, which gives higher acceptance?).
   - **GDN State Rollback (`R1(a)` from ADR-006):** Already implemented & verified (`commit_gdn_state(pos0, n_commit)` replays `raw_qkv_save` + `ab_save` for `n_commit = n_accept + 1`).

### D5. Native `XeBit3` (`3.255 bpw`) & `XeBit3.6m` (`3.595 bpw`) Kernels (`kernels/xebit3_kernels.cl`)
Exact bit layout verified against `vllm-hf-int4-g16-xpu v0.7.0` (`format.py`):
- `q_pack: I32 [3*(K/32), N]` (3 `uint32` words `[w_lo0, w_lo1, w_hi]` per 32 K-elements):
  - `i ∈ 0..15`: `q = (((w_lo0 >> (2*i)) & 3u) | (((w_hi >> i) & 1u) << 2)) - 4` (`∈ [-4, +3]`)
  - `i ∈ 16..31`: `q = (((w_lo1 >> (2*(i-16))) & 3u) | (((w_hi >> i) & 1u) << 2)) - 4` (`∈ [-4, +3]`)
- `u_pack: I16 [K/64, N]` — **100% identical to `XeBit4`** (`4` 4-bit nibbles per `uint16`, `u = nib + 1 ∈ [1, 16]`).
- `d_row: F32 [N]`, **no `bias_corr`** (`bias_corr == nullptr` -> `0.0f`).
- `w_int8 = q * u ∈ [-64, +48]` -> fits `char` (`int8`) with `|w| <= 64`, `|x| <= 127` -> INT32 safe up to `K <= 264,209`!
- Kernels in `kernels/xebit3_kernels.cl` (0-spill AOT `bmg_g21`, `bmg_g31`, `.spv`):
  - `xebit3_decode_fused_m1..m8` (`W3A16` Had128) + `had64` variants
  - `xebit3_dpas_m8_sk4`, `xebit3_dpas_m8_sk8_wgn1`, `xebit3_dpas_m16_sk4`, `xebit3_dpas_m16_sk8_wgn1`, `xebit3_dpas_m32_sk4`, `xebit3_dpas_m64_n16_wg16`, `xebit3_dpas_m128_n16_wg8`, `xebit3_dpas_m128_n16` (`W3A8` + `dump=1` for 16-bit digit-split `W3A16`!).
- **Loader (`DNR-014` Fail-Closed):**
  - Read `quantization_config.format_version` and `layout`:
    - `hf_int4_g16/1` or `/2` + `xe2_dpas_native_v1` -> all modules `bits=4`
    - `xebit3_g16/1` + `xebit3_g16_v1` -> all modules `bits=3`
    - `xebit_mixed/1` + `xebit_mixed_v1` -> per-module `bits` read from `quantized_modules[mod].bits` AND cross-checked against `q_pack.shape[0]` (`K/8` for 4-bit, `3*(K/32)` for 3-bit); fail closed on any mismatch or fused mixed-bit tensor!

### D6. User-Facing Guards, Warnings & Easy Install (`v0.2.0`)
- Pre-load VRAM budget check with clear tier recommendations (`XeBit4` -> `XeBit3.6m` -> `XeBit3` for 16 GB / 24 GB / 32 GB cards).
- Startup diagnostics: `/dev/dri/renderD*` group check, AOT vs SPIR-V JIT notice, DNR-014 format error explaining supported formats (`XeBit4`, `XeBit3.6m`, `XeBit3`, native `NVFP4/MXFP8` Inkling-2) vs unsupported formats (`GGUF`, `AWQ`, `EXL2`, raw `BF16` — pointing to `vLLM`/`llama.cpp`).
- `--dflash2` compatibility validation (`vocab_size`, `hidden_size`, `num_target_layers`, `target_layer_ids`, `block_size=8`, `conv_kernel_size=2`).
- 2–3 command `install.sh` / quickstart verified end-to-end.

---

## 3. Opus 5.5 Review Amendments (Locked Before Implementation)

All 5 blockers from Opus 5.5 review (`AGREE_WITH_CHANGES`) are incorporated and locked:

1. **B1 — DFlash-2 Tap Layer Indexing (Fixed):** `target_layer_ids = [5, 19, 33, 47, 61]` are **0-based** post-layer residual IDs (vLLM adds `+1` before checking `layer_idx + 1 in aux`). In `Qwen3HybridEngine`, capture via fused `qwen3_add_rmsnorm_1pw_tap_bf16` at the start of layers **`6, 20, 34, 48, 62`** (generalized for any `0 <= id < num_layers`, with `id == num_layers - 1` captured after final `add_rmsnorm`). Zero extra kernel launches.
2. **B2 — `in_proj_qkvz + in_proj_ab` Stride & Rollback (Fixed):** Add explicit `z_stride` to `qwen3_gdn_norm_gate_bf16`, explicit `(ab_ptr, ab_stride)` to `qwen3_gdn_step_f32` (forward passes `(d_qkvz_ + c_qkv + hv_d, fused_stride)`, commit passes `(ab_save, 2*Hv)`), and copy the `2*Hv` `ab` columns into `ab_save` inside `qwen3_gdn_conv_silu_bf16` when `save_raw != 0 && ab_fused != 0`. Fallback to separate launches (never fail-closed) if `qkvz` and `ab` have mismatched bit-widths in `xebit_mixed/1`.
3. **B3 — Verify Precision & `128-GRF` `dump=2` Measurement (Fixed & Verified on `card0`):**
   - Live DRAM-cold measurement on `card0` confirmed Opus 5.5's #6 & #8 prediction: loading `hf_dpas_m16_sk4` from `mod_dec_` (**128-GRF**) with **`dump_i32 == 2`** (fused digit-combine inside kernel!) cuts 64L `Qwen3.8-27B` `M=8` dense linears from **`49.05 ms` -> `27.63 ms` (`-21.42 ms`, `W4A16`!)** vs `26.12 ms` (`W4A8_128g`).
   - Exact greedy parity (`ndiff=0`) is checked against same-kernel-family serial (`W4A16` DPAS M=1) AND SIMT-vs-DPAS drift is reported separately. INT32 digit-split guard tightened to `K * 16384LL <= INT32_MAX` (`K <= 131071`).
4. **B4 — Row-Invariant Attention Split Count (Fixed):** Derive each row `m`'s `row_splits` from `positions[m]` inside `attn_gqa_bf16_d128/d256` and `attn_decode_stage2` so verify rows near split-bucket boundaries (`128, 2048, 8192, 32768, 65536`) match serial identically. Verify graphs are recorded per `(M, split_bucket)`.
5. **B5 — Draft-Only `C-INT4` 32K `lm_head` & Honest Projections (Fixed):** Use the existing bit-verified `c_int4_lmhead` (`89 MB`, `-4.2 ms/step`) as isolated Option B (`--dflash2-c-lmhead`) instead of an INT8 full-vocab head. All projected rates are labeled inferred until measured live under model-card sampling (`T=1.0, top_p=0.95, top_k=20`) with exact Leviathan/Chen rejection sampling (`q = softmax(raw_scores / T)` over 16 realized candidates).
