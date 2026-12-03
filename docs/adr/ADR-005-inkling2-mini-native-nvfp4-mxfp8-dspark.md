# ADR-005: Native Xe2 Engine for Inkling-2-Mini (Unmodified NVFP4/MXFP8 + Looped AttnRes + Built-in DSpark)

- **Status:** Accepted — Agreed with Opus 5.5
- **Date:** 2026-12-03
- **Hardware:** 1× Intel Arc Pro B70 (`bmg_g31`, 32 Xe2 cores, 31.9 GiB VRAM, 525 GB/s effective GDDR6, 230 W)
- **Model:** `thinkingmachines/Inkling-2-Mini` unmodified native checkpoint (`model-00001-of-00001.safetensors` + built-in `mtp.safetensors` DSpark)
- **Precision Disclosure:** **W = NVFP4 (L0–L19 MoE) / MXFP8 (L20–L23 MoE) / BF16 (dense, embeddings, unembed), A = BF16, KV = BF16 (Phase I-0/I-2) or FP8-E4M3 (separate Phase I-1b generation).**
  > **Numeric Disclosure (`hf_quant_config.json`):** The upstream checkpoint's `hf_quant_config.json` declares per-token activation quantization — NVFP4 (`fouroversix_mae`) on L0–L19 and MXFP8 on L20–L23 — which the official NVIDIA serving path implements (`vllm/models/inkling2/nvidia/ops/nvfp4.py`). Both the XPU reference (`vllm-inkling2-xpu`) and `xe2-serve` compute MoE matmuls with **BF16 activations (`A16`)**. **A16 differs from the NVIDIA release's A4/A8 numerics** and must be disclosed on every published result row.
- **Supersedes / Relates to:** `ADR-001` (Drafting & Target-Sample Matching), `ADR-002` (Prefill XMX), `ADR-003` (KV Compression), `ADR-004` (Engine Abstraction & Multi-Model Runtime), `DNR-014`, `DNR-017`, `DNR-041`, `DNR-042`, `DNR-046`.

---

## 1. Decision Summary

`xe2-serve` will serve `Inkling-2-Mini` natively on Intel Level-Zero (`bmg_g31`) directly from the unmodified HuggingFace checkpoint (`model-00001-of-00001.safetensors` + `mtp.safetensors`), with **zero offline weight requantization (`DNR-041`)** and **zero Python / PyTorch / vLLM runtime**.

1. **Exact Target Architecture (48 Visits, Looped Block AttnRes, No Target RoPE):** Implement all 24 physical layers across 48 visits (`prelude 0..5`, `core 6..17 × 3 passes`, `coda 18..23`; 40 SWA visits `W=1024`, 8 full/global visits), including dynamic K/V short-conv on global visits, 3-input cross-pass blended attention on looped local visits, and exact NVFP4/MXFP8 bit-rebias codecs.
2. **Single M-Invariant Verify Path (`ADR-001` R2 / `DNR-017`):** All 7 speculative verify buckets `M ∈ {1, 2, 4, 6, 8, 12, 16}` run on one M-invariant fused NVFP4/MXFP8 MoE kernel path. Grouped DPAS/XMX MoE kernels are restricted strictly to prefill (`M > 16`).
3. **Built-in `DSpark` (`mtp.safetensors`) as Tier-1 Drafter inside `ADR-001`:** Reuse `DSpark`'s 3-layer `DFlare` + `MarkovRNNHead` (`block_size=8`, `markov_rank=256`, taps `[5, 23, 41, 48]`) with a 32K frequency-reduced draft head folded in FP64 from BF16 target rows, depth-batched Markov tree expansion, and `ADR-001` Target-Sample Matching (`drafted == serial` bit-identical at `T=0` and fixed-seed `T>0`).
4. **SWA Ring as Capacity Arm (`DNR-046`):** Fixed `ring_cap = 1216` circular rings on the 40 local visits (`190 MiB` total) bound VRAM independent of context depth; this is a capacity arm, not a decode speed step-change.

---

## 2. Complete Target Mathematical Specification

Every equation below is verified against `vllm-inkling2-xpu` (`model.py`, `loop.py`, `attention.py`, `sconv.py`, `moe.py`, `ops/{_codec,attn_res,loop,sconv,attention,attention_triton,moe_router,moe_decode,norm}.py`) and the live `model-00001-of-00001.safetensors` header.

### 2.1 Looped Visit Schedule, AttnRes Stack & Message Controllers
- **Geometry:** `D = 2304`, `L = 24`, `Hq = 24`, `Hkv = 8` (`G = 3`), `head_dim = 128`, `d_rel = 16`, `rel_extent = 1024`, `W_swa = 1024`, `W_conv = 4`, `E = 128`, `top_k = 8`, `I = 1152`, `gate_rank = 64`, `vocab_size = 201024`, `unpadded_vocab_size = 200058`, `eps = 1e-6`.
- **Embeddings & Unembed (untied):** `x_0 = rms_norm(embed_tokens[tok], embed_norm.weight, 1e-6)` (BF16). Final output uses `unembed.weight[:200058]` in FP32 (`DNR-042`), softcapped as `30.0 * tanh(logit / 30.0)`.
- **48 Visits:**
  - Prelude: `(l, pass) = (0..5, 0)` (6 visits; L0–L4 local, L5 global).
  - Core: `(l, pass) = (6..17, p)` for `p ∈ {0, 1, 2}` (36 visits; L11 & L17 global in all 3 passes -> 6 global + 30 local).
  - Coda: `(l, pass) = (18..23, 0)` (6 visits; L18–L22 local, L23 global).
  - Total: **40 local SWA visits + 8 global visits**. Each visit owns its own KV cache and 4-stream conv state.
- **AttnRes Stack (`n_layers_per_attn_res_block = 6`, `normalize_values = true`):**
  - Holds up to **4 completed blocks + 1 running partial block** (`5` BF16 slots total). Blocks start at `l ∈ {0, 6, 12, 18}` (`first = (l % 6 == 0)`).
  - All AttnRes pseudo-queries (`attn_queries[0..22]`, `mlp_queries[0..23]`, `output_query`) are FP32 and pre-scaled by `D^-0.5` at load time.
  - Given sources `x_0..x_{N-1}` (the `N_stack` completed blocks plus `last (+ addend)` in FP32): `rstd_n = rsqrt(mean(x_n^2) + 1e-6)`, `logit_n = (q · x_n) * rstd_n`, `p_n = softmax(logit)_n`, `mix = sum_n (p_n * rstd_n) * x_n` (FP32). When `apply_norm` is true, apply RMSNorm (`norm_w`, `eps = 1e-6`) and round to BF16; otherwise return FP32.
- **Cross-Pass Message Bank & Controllers (`pass_idx ∈ {1, 2}`):**
  - On entry to `(l=6, pass=0)`, save `prelude_blocks = 1` and `prelude_partial = stack[1]`.
  - On entry to `(l=6, pass=1)` and `(l=6, pass=2)`, capture the 2-block bank `bank = stack[2:4]` (`[stack[2], stack[3]]`), reset `num_blocks = 1`, restore `stack[1] = prelude_partial`, and set `inputs = prelude_dests` (FP32 AttnRes mix of `stack[:1]` and `prelude_partial` with `attn_queries[5]`, `norm=None`).
  - **Message query reorder at load:** Checkpoint `middle_cycle_cross_pass_queries [24, 2304]` holds `(attn, mlp)` pairs and `middle_cycle_cross_pass_kv_queries [24, 2304]` holds `(k, v)` pairs. At load time, stack per core layer `c ∈ 0..11` in exact stream order `(attn, k, v, mlp) = (q[2c], kv[2c], kv[2c+1], q[2c+1])` and scale by `D^-0.5`.
  - For each core layer `l ∈ 6..17` in `pass ∈ {1, 2}`: compute 4 FP32 messages `messages[0..3]` via `attn_res(bank[:1], bank[1], message_queries[l-6], norm=None, normalize=true)`.
  - **3-Input Attention Visits (8 Global + 20 Looped Local):** All 8 global visits (`l ∈ {5, 11, 17, 23}`) ALWAYS take 3 separate inputs `(x_q, x_k, x_v)`, looped or not. On disk these are three separate BF16 `[D]` tensors (`q_input_norm.weight`, `k_input_norm.weight`, `v_input_norm.weight`) stacked at load time into a `[3, D]` norm; loaders must assert the three on-disk tensors, not a `[3, D]` key (`DNR-014`). In addition, **all 20 looped local visits take 3 separately blended inputs (not 1):** For attention, broadcast local `dests` `(1, T, D)` -> `(3, T, D)` and `attn_norm.weight` `(1, D)` -> `(3, D)`, then blend streams `0..2` (`attn`, `k`, `v`) via `pair = [rms(dest), rms(msg)]` (BF16) -> `h = bf16(pair @ down^T)` (`rank=64`) -> `[gain, forget] = fp32(h @ [W_gain; W_forget]^T)` -> `x = (1 - tanh(forget)) * dest + tanh(gain) * msg` (FP32, unfused) -> `bf16(rms_norm(x, norm_w))`. Therefore, **all 20 looped local visits (passes 1 & 2) project `q_side` from `x_q`, `k` from `x_k`, and `v` from `x_v` separately**; a fused 1-input QKV projection is valid only on the 20 non-looped local visits (prelude, core pass 0, coda).
  - For MLP, `mlp_in_fp32` (AttnRes with `norm=None`) blends with `messages[3]` via stream 3 controller + `mlp_norm.weight` -> BF16.

### 2.2 Short Convolutions (`W = 4`), Placement & Conv State Budget
- **Static Short Conv (`attn_sconv`, `mlp_sconv`, and local `k_sconv`/`v_sconv`):**
  - Weights `w [C, 4]` (oldest tap first `k=0..3`):
    `y = bf16((sum_{k=0..3} w[c, k] * x[pos - 3 + k] + x[pos]) * 5^-0.5)` (taps at `pos - lag < 0` are zero).
- **Dynamic K/V Short Conv (8 global visits: L5, L11×3, L17×3, L23):**
  - Weights `static_w [4, 1024]` + per-token per-head delta `dyn = bf16(x_{k/v} @ weight_proj^T)` (`weight_proj [32, 2304]`, reshaped `[T, 8, 4]`), newest tap first `l=0..3`:
    `y = bf16((sum_{l=0..3} (static_w[l, c] + dyn[t, head(c), l]) * x[pos - l] + x[pos]) * (2*4 + 1)^-0.5)` (scale = **`1/3`**).
- **Exact Placement:**
  1. `k_sconv` and `v_sconv` run immediately after `wk_dv`/`wv_dv` projection and **before** KV cache write. After rounding `y` to BF16:
     - **K:** per-head L2 clip `k_out = bf16(y * min(22.627417 / (||y||_2 + 1e-6), 1.0))` -> write K cache.
     - **V:** per-head gamma-free RMSNorm `v_out = bf16(y * rsqrt(mean(y^2) + 1e-6))` -> write V cache.
  2. `attn_sconv` runs immediately after `wo_ud` (`[M, 2304]`).
  3. `mlp_sconv` runs immediately after MoE combine (`[M, 2304]`), fused with residual update in FP32 order:
     - `first == true` (`l % 6 == 0`): `stack[num_blocks + 1] = bf16(fp32(attn_out) + fp32(y))`
     - `first == false`: `stack[num_blocks] = bf16((fp32(partial) + fp32(attn_out)) + fp32(y))`.
- **Conv State Size & Speculative Tree Scratch:**
  - Each visit stores BF16 conv *inputs* for 4 streams (`K: 1024`, `V: 1024`, `attn: 2304`, `mlp: 2304` -> **6,656 channels**).
  - Minimum 3-tap committed state: `6656 × 3 × 2 B = 39.0 KiB / visit` = **`1.83 MiB`** across 48 visits `[arithmetic]`.
  - Implementation choice: 16-slot circular ring (`slot = pos & 15`, `9.75 MiB (10.2 MB)` across 48 visits) for linear decode/verify (`M <= 12` never overwrites `pos-3..pos-1`). For arbitrary branching trees (`M <= 16` in Phase I-2), each tree node allocates scratch only for its own input (`6656 × 2 B = 13.0 KiB / node / visit`, `9.75 MiB` total for 16 nodes × 48 visits); each node's 3 prior taps come from walking `parent[]` up to 3 hops then reading the committed ring.

### 2.3 Relative-Bias Attention (No Target RoPE)
- **NO RoPE in target:** Positional information comes solely from relative-bias logits (`extent = 1024`), SWA window (`1024`), short-conv lag (`4`), and global log-scaling `tau`.
- **Q & R Clipping + Log-Scaling `tau`:**
  - `q_s = q ⊙ q_scale[24, 128]`; `q_c = q_s * min(22.627416997969522 / (||q_s||_2 + 1e-6), 1.0)`.
  - `r_s = r ⊙ r_scale[24, 16]`; `r_c = r_s * min(8.0 / (||r_s||_2 + 1e-6), 1.0)`.
  - On **global visits** (`l ∈ {5, 11, 17, 23}`): round `q_c` and `r_c` to BF16, then multiply by `tau(pos) = 1.0 + 0.1 * ln(max((pos + 1) / 8192.0, 1.0))` (FP32) and round to BF16.
- **Score, Masking & Relative Bias:**
  - `rel_bias[h, dist] = bf16(r_c[h] · rel_logits_proj[:, dist])` for `0 <= dist < 1024` (`rel_logits_proj [16, 1024]`).
  - `score(q_pos, k_pos) = (q_c · k) * 128^-0.5 + bias` where `bias = rel_bias[h, dist]` if `dist < 1024` else `0.0`. **Bias is NOT multiplied by `128^-0.5`.**
  - Causal visibility: `dist = q_pos - k_pos >= 0`. Local visits mask `dist >= 1024` to `-inf`; global visits keep all `k_pos <= q_pos` visible with `bias = 0` for `dist >= 1024`.
- **Gate & Attention Sink:**
  - Let `o = softmax(score) · V` and `lse = ln(sum exp(score))` (natural log).
  - `out = bf16((o ⊙ sigmoid(gate)) ⊙ sigmoid(lse - sink))`, where `gate` is elementwise `[T, 3072]` (`gate_attn`) and `sink` is per-head `[T, 24]` (`attn_sink_proj`), then `wo_ud` (`[2304, 3072]`).

### 2.4 MoE Routing, NVFP4 / MXFP8 Layouts & Rounding Points
- **Router:** `logits = fp32(x @ W_gate^T)` (`[T, 128]`); `scores = sigmoid(logits) + bias`; select top-8 descending with lower-ID tie-break; `weights = softmax(logsigmoid(logits[ids])) * 8.0`.
- **NVFP4 (L0–L19, `w13 [128, 2304, 1152]` `U8`, `w2 [128, 2304, 576]` `U8`, scales `F8_E4M3 [128, 2304, K/16]`):**
  - **On-disk nibble layout:** Adjacent nibbles — low nibble (`b & 0xF`) is even `k`, high nibble (`b >> 4`) is odd `k`. (`vllm-inkling2-xpu` repacks in-place to split-half; `xe2-serve` reads adjacent nibbles directly in `uint2` = 8 B = 16 weights = 1 scale group per SIMD lane, zero load repack!)
  - **Bit-rebias codec (zero LUTs):** `f16_e2m1(c) = float(as_half(((c&7)<<9)|((c&8)<<12)))` (scaled by `2^-14`), `f16_e4m3(s) = float(as_half(((s&0x7F)<<7)|((s&0x80)<<8)))` (scaled by `2^-8`), `outer[e] = (amax[e] / denom[0]) * 2^22` (precomputed on host at load time).
  - **Interleaved `w13` rows:** Row `2j` is `gate[j]`, row `2j+1` is `up[j]` (`j ∈ 0..1151`), NOT `[gate; up]`.
- **MXFP8 (L20–L23, `w13 [128, 2304, 2304]` `F8_E4M3`, `w2 [128, 2304, 1152]` `F8_E4M3`, scales `U8 [128, 2304, K/32]`):**
  - `mxfp8_scale(s) = as_float((s + 8) << 23)`.
- **Fail-Closed Load Validation (`DNR-014`):**
  - Assert exact per-tensor dtypes and shapes (`MXFP8` scales are `[128, 2304, K/32]` per-row despite config label `[32, 32]`; assert tensor shape, never config label).
  - Scan all scale tensors at load time and **reject MXFP8 E8M0 byte `0xFF`** (prevents `(0xFF + 8) << 23` sign-bit overflow) and **reject E4M3 NaN codes** (`(c & 0x7F) == 0x7F`).
- **Exact BF16 Rounding Points:**
  1. `gate_val = bf16(w13_gate_dot * outer)`, `up_val = bf16(w13_up_dot * outer)`.
  2. `act = bf16((4*tanh(gate_val/4)*sigmoid(gate_val)) * (25*tanh(up_val/25)))`.
  3. `expert_out = bf16(w2_dot * outer)` before FP32 weighted sum `out = bf16(sum_{k=0..7} expert_out_k * weights_k)`.

---

## 3. Kernel Architecture, Parity Gates & `ADR-001` Integration

### 3.1 Single M-Invariant Verify Path vs Prefill Path
- **Decode & Speculative Verify (`M ∈ {1, 2, 4, 6, 8, 12, 16}`):** Every bucket runs the **exact same** M-invariant kernels (`ink2_nvfp4_moe_w13_swiglu`, `ink2_nvfp4_moe_w2_combine`, `ink2_mxfp8_moe_*`, `ink2_bf16_gemv_*`) compiled with `-cl-fp32-correctly-rounded-divide-sqrt` and `0-spill` `ocloc` gate. There is NO kernel switch at `M=4` (unlike `vllm-inkling2-xpu`'s `packed_experts`), preserving exact `ADR-001` R2 (`DNR-017`) verify invariance.
- **Prefill (`M > 16`, Phase I-1):** Chunked `M=128` XMX/DPAS path (separate from verify).
- **Parity & Quality Gates (replaces impossible "bit-for-bit vs Triton"):**
  - `vllm-inkling2-xpu` uses Triton `enable_fp_fusion=False`, `tl.div_rn`, libdevice `tanh`, and custom `rsqrt`, whose rounding differs from OpenCL `bmg_g31` by 1 ULP. Therefore:
    1. **Cross-engine parity vs `vllm-inkling2-xpu` (`BENCHMARK-FORMAT.md` §11):** Per-layer `rel_l2`, final-logit `mean/max KL` and top-1 agreement, and per-item greedy match diff on a fixed prompt set.
    2. **Intra-engine lossless drafting gate (`ADR-001`):** **`drafted == serial` 100% bit-identical** inside `xe2-serve` at both `T=0` and fixed-seed `T>0` (position-keyed Gumbel Target-Sample Matching).
    3. **FP8 KV (Phase I-1b):** Separate result generation with its own quality gate vs BF16 KV (since `vllm-inkling2-xpu` rejects non-BF16 KV).

### 3.2 Built-in `DSpark` (`mtp.safetensors`) Integration with `ADR-001`
- **Tensor Budget (verified from `mtp.safetensors`, `635.8 MB`):**
  - 3-layer `DFlare` transformer (`2` SWA `W=1024` layers `0, 2` + `1` **full-attention** layer `1`, NeoX RoPE `theta=1e6`, `H=2304, I=9216`): `~524 MB` BF16.
  - **`MarkovRNNHead` (~112 MB total, NOT 2 MB):** `markov_w1 [201024, 256]` = **`102.9 MB`** (must remain full-vocab because the anchor token can be any committed token!), `rnn_proj` = `7.9 MB`, `hidden_out` = `1.2 MB`.
- **32K Frequency-Reduced Folded Draft Head (`0.22 ms/round` vs `1.37 ms/round` full-vocab):**
  - Full-vocab folding (`[201024, 256]` = `102.9 MB`) read 7 sequential steps per round would cost `720 MB` (`1.37 ms`) `[arithmetic]`.
  - Because `fold_weight[v] = lm_head[v] · hidden_out.W` and `fold_bias[v] = lm_head[v] · hidden_out.bias` (both computed in FP64 at load time, matching `dspark.py:293-305`) are row-independent, folding commutes cleanly with selecting the top-32K frequency rows `id_map[32768]`:
    1. Gather `lm_head_bf16[id_map]` (**BF16 target rows**, NOT quantized rows) and fold in FP64 -> `fold_weight_32k [32768, 256]` = **`16.8 MB`** (`16.0 MiB`) plus `fold_bias_32k [32768]` = **`64 KiB`** (stored in BF16; `7 × 16.8 MB = 117.6 MB` -> **`0.22 ms/round`** `[arithmetic]`).
    2. Reduced `lm_head_32k [32768, 2304]` in `HF-INT4-G16` (`40 MiB`) or BF16 (`144 MiB`) produces `base_logits[32768]`; at each Markov step, compute `bias = fold_weight_32k @ latent + fold_bias_32k` (where `latent` is the gated output of `markov_gate`, not raw `rnn_state`) and apply `30.0 * tanh(bf16(base + bias) / 30.0)`.
- **Path-Dependent Markov State & Tree Expansion:**
  - `rnn_state` starts at zero each round and advances sequentially on `(rnn_state, prev_tok)` per node. For a tree draft, batch Markov updates per tree depth level (`d = 0..D-1`) and include `t_markov` explicitly in `t_draft`.
- **DSpark Layer-1 Full-Attention Draft KV:**
  - Because `mtp_config.local_layer_ids = [0, 2]`, DSpark Layer 1 is **full attention** (`Hkv=8, D=128, BF16`), storing **`4 KiB / token`** (`1.0 GiB @ 262K`, `2.0 GiB @ 512K`) and reading `~0.5 GiB` (`~1.0 ms/round`) at `128K` context `[arithmetic]`. This is included in both the VRAM ledger (§4.3) and `t_draft`.
- **`ADR-001` Exact Alignment:**
  - **7 Buckets:** `{1, 2, 4, 6, 8, 12, 16}` (exact match to `ADR-001` R5).
  - **Tree Positions:** Target has no RoPE; relative-bias distance, global `tau`, SWA window, and `sconv` parent-walk all use `pos_i = base_pos + depth[i]`. DSpark draft layers use NeoX RoPE at `pos_i`.
  - **Target Taps (`[5, 23, 41, 48]`):** Visits `5` (`L5 pass 0`), `23` (`L11 pass 1`), and `41` (`L17 pass 2`) capture the **running partial block `stack[num_blocks]` at visit entry**; index `48` is the final-norm output. Gather taps by accepted tree node index; `f_rnn` receives the features of the last accepted token.
- **DSpark Body INT4 Quantization (Deferred Low-Priority Arm):** `DNR-041` covers only the target model. Quantizing the 3-layer `DFlare` body saves only `~0.67 ms/round` (~2% of a ~31 ms round) `[arithmetic]` and is deferred as a low-priority optional arm after native BF16 `DSpark` ships.

---

## 4. Exact Bandwidth Arithmetic, Performance Model & VRAM Ledger

### 4.1 Exact Undrafted `M = 1` Bandwidth Floor (`5.489 GB / tok`)
Verified directly from the `model-00001-of-00001.safetensors` header (`525 GB/s` effective B70 GDDR6):
- **Dense Attention + Norms + Convs:** `54.4 MB / visit × 48 visits = 2.611 GB` `[arithmetic]`
- **Loop Controllers (24 visits in passes 1 & 2):** `4.72 MB / visit × 24 visits = 0.113 GB` `[arithmetic]`
- **MoE Active Experts (`top_k = 8`):** `44 NVFP4 visits × 35.83 MB + 4 MXFP8 visits × 65.69 MB = 1.839 GB` `[arithmetic]`
- **Unembed (`lm_head` `[200058, 2304]` BF16):** `0.922 GB` (+ router `0.004 GB`) `[arithmetic]`
- **Total `M = 1` Active Bytes (0K KV):** **`5.489 GB / tok`** -> **`10.46 ms`** -> **`95.6 tok/s` hard BW ceiling** `[arithmetic]`.
  - With BF16 KV (`32 KiB/tok` global + `40 × 1024 × 4 KiB = 160 MiB` SWA): `8K` = `5.92 GB` (`88.7 tok/s`), `32K` = `6.72 GB` (`78.1 tok/s`) `[arithmetic]`.

### 4.2 Speculative Verify Ceiling & Mandatory `E_unique(M)` Gate
Under uniform random expert routing, `M = 8` verify hits `E_unique(8) = 128·(1 − (120/128)^8) = 51.6` experts/visit -> reads `15.52 GB` (`29.56 ms` at 100% BW) + `~1.3 ms` draft (`1.0 ms` DFlare body + `0.22 ms` 32K fold + `0.08 ms` reduced head) = `30.86 ms/round` -> at `a = 3.30` tokens/round yields `106.9 tok/s` @ 0K context (at 128K context, add `~1.0 ms` DSpark L1 KV read + target KV reads) `[arithmetic]`.
However, real token streams exhibit strong expert locality (`E_unique(M)` significantly below uniform routing across consecutive tokens in a draft block/tree!), which shrinks the MoE read directly.

- **Pre-Phase I-2 Measurement Gate:** Before committing Phase I-2 speed targets, measure actual `E_unique(M)` for `M ∈ {1, 2, 4, 6, 8, 12, 16}` on Inkling-2-Mini text/code traffic and derive exact `xe2-serve` ceilings from:
  `t_round(M) = (B_dense + B_moe(E_unique(M)) + B_kv) / 525 GB/s + t_draft(M)`.
- **Realistic Phase Targets (grounded in `5.489 GB/tok` & measured `E_unique(M)`):**
  - **Phase I-0 (Undrafted `M=1` BF16 KV):** **`75–85 tok/s` @ 0K**, **`68–78 tok/s` @ 8K**, **`60–70 tok/s` @ 32K** (78–89% of `95.6 / 88.7 / 78.1` BW ceiling; vs `vllm-inkling2-xpu` `56.4 / 52.0 tok/s`).
  - **Phase I-2 (DSpark + CaDDTree, `M` chosen dynamically by measured `E_unique(M)`):** Beat `vllm-inkling2-xpu` DSpark (`80.4` sampled / `95.1` greedy) with exact target to be locked once `E_unique(M)` and `a(M)` are measured on `card1`!

### 4.3 Exact VRAM Ledger (1× B70, 31.90 GiB Usable)
| Component | Exact Size | Notes |
|---|---:|---|
| Target text weights (`model.llm.*`, skipping `model.visual.*` `0.593 GiB`) | **17.59 GiB** | Unmodified NVFP4 + MXFP8 + BF16 `[measured from header]` |
| Target 40 SWA KV rings (`ring_cap = 1216`, BF16) | **0.19 GiB** (`190 MiB`) | Fixed capacity for any context depth (`DNR-046`) |
| Target conv state (16-slot rings + 16-node tree scratch) + DSpark SWA L0/L2 KV | **0.03 GiB** | `9.75 MiB` committed + `9.75 MiB` tree scratch + `~8 MiB` DSpark SWA L0/L2 KV |
| Built-in `DSpark` (`mtp.safetensors` incl. `markov_w1`) | **0.59 GiB** | Full `mtp.safetensors` (`635.8 MB`) |
| 32K reduced draft head (`40 MiB`) + folded Markov head (`16 MiB`) | **0.06 GiB** | Folded in FP64 from BF16 target rows |
| Activation / split-KV / Chunked-LSE scratch | **0.30 GiB** | Includes `0.25 GiB` prefill scratch |
| **Fixed subtotal (before global KV & driver overhead `R`)** | **18.76 GiB** | |
| **Free for Target Global KV + DSpark L1 Draft KV** | **`13.14 − R GiB`** | `R` = L0 driver/runtime overhead (measured at init) |

- **Context Capacity Check (`32 KiB/tok` target global BF16 KV + `4 KiB/tok` DSpark L1 BF16 KV = `36 KiB/tok`):**
  - **32K BF16 + DSpark:** `1.125 GiB` -> **fits easily** (`~12.0 − R GiB` headroom).
  - **262K BF16 + DSpark:** `8.00 + 1.00 = 9.00 GiB` -> **fits if `R <= 4.14 GiB`** `[arithmetic]`.
  - **512K BF16 target KV:** `16.00 GiB` -> **does NOT fit** on 1× 32 GiB B70.
  - **512K FP8 target KV (`16 KiB/tok`) + BF16 DSpark L1 KV (`4 KiB/tok`):** `8.00 + 2.00 = 10.00 GiB` -> **fits if `R <= 3.14 GiB`** (separate Phase I-1b generation with its own quality gate) `[arithmetic]`.

---

## 5. Phased Implementation Plan

1. **Phase I-0 (Undrafted `M=1` + Exact `M<=8` Verify + Parity Gate):** Native `inkling2_ops.cl` (`21` kernels, `0-spill` gate, `-cl-fp32-correctly-rounded-divide-sqrt`), `Inkling2Engine` with Level-Zero Graph Replay, parity diff vs `vllm-inkling2-xpu`, `0K / 8K / 32K` benchmark on `card1` (`230 W`), plus live measurement of `E_unique(M)` and `R`.
2. **Phase I-1 (Prefill `M=128` XMX/DPAS & Optional Phase I-1b FP8 Global KV):** Grouped DPAS MoE + Stage-2 prefill attention for `M > 16`; optional FP8 global KV as separate generation with independent quality gate.
3. **Phase I-2 (Built-in `DSpark` + 32K Folded Markov Head + `ADR-001` 7-Bucket `CaDDTree`):** Target-Sample Matching (`drafted == serial` bit-exact at `T=0` and fixed-seed `T>0`), depth-batched Markov tree expansion, `13 KiB/node` sconv tree scratch, and live speed/quality qualification vs `vllm-inkling2-xpu` DSpark.
