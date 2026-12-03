# ADR-002: High-Throughput `M=128` XMX Prefill Pipeline

- **Status:** Accepted — Agreed with Opus 5.5
- **Date:** 2026-12-03
- **Scope:** `xe2-serve` prompt prefill (`M_chunk = 128`) on Intel Xe2 (`bmg_g31`).

---

## 1. Context & Measured Incumbents

Phase-0 `xe2-serve` processes prompts in `M=8` chunks using decode-oriented kernels (`hf_decode_fused_m8`, `hf_moe_pair`, decode split-KV attention). On Gemma-4-26B-A4B (1x B70, 230 W):
- Phase-0 `xe2-serve` `M=8`: `8K` TTFT = **`23.58 s` (`347 tok/s`) `[measured]`**, `32K` TTFT = **`119.0 s` (`275 tok/s`) `[measured]`**.
- In-house incumbent (`vLLM XPU v0.31.0` + `vllm-hf-int4-g16-xpu@v0.5.0`, `results/gemma4-26b-a4b/hf-int4-g16-v050-20261202/SUMMARY.md` G3): Gemma-4 `8K` TTFT = **`4.33 s` `[measured]`**, `32K` TTFT = **`44.90 s` (`718 tok/s`) `[measured]`**. (Note: `2,393 tok/s` in `DNR-052` is Qwen3.8-27B dense, not Gemma-4.)
- At 32K, Gemma-4 attention requires `~1.0e14` FLOPs (`~8.8e13` full + `~1.4e13` sliding `[inferred]`): `~11 s` on Xe2 vector-ALU FMA vs `~2 s` on BF16 XMX DPAS.

---

## 2. Decision

Wire `v0.5.0`'s XMX prefill kernels into `xe2-serve` at fixed `M_chunk = 128`, fixing all five blocking correctness & alignment invariants:

### 2.1 Sliding-Window Ring Capacity (No Future-Token Overwrite!)
- `ring_cap` MUST satisfy `ring_cap >= sliding_window + M_chunk + spec_slack`.
- For Gemma-4 (`W = 1024`, `M_chunk = 128`, `spec_slack = 64`), **`ring_cap = 1216` slots** (`+25 MiB` vs Phase-0's 1088-slot ring, `+37.5 MiB` vs a 1024-slot ring, across 25 sliding layers `[arithmetic]`).
- **Verification test:** Mandatory boundary parity test crossing `pos = 1024` inside an `M = 128` chunk against `--prefill-m8` serial reference.

### 2.2 Dense Projections (`QKV`, `O`, `MLP gate+up`, `MLP down`) — Uniform `W4A8` Family Including Tails
- Per `DNR-052`, `W4A8` runs `1.6x-1.7x` faster than Digit-DPAS `W4A16` on dense projections (`367 TOPS` INT8 XMX).
- **Exact `v0.5.0` kernel selector (`_l0_native.cpp:522-545`):**
  - `M <= 8` -> `hf_dpas_m8_sk4` (`sg_m=8, wg_n=2, lx=128`)
  - `M <= 16` -> `hf_dpas_m16_sk4` (`sg_m=16, wg_n=2, lx=128`)
  - `M <= 32` -> `hf_dpas_m32_sk4` (`sg_m=32, wg_n=2, lx=128`)
  - `M <= 64` -> `hf_dpas_m64_n16_wg16` (`sg_m=64, wg_n=16, lx=256`)
  - `N <= 5120 && M <= 1024` -> `hf_dpas_m128_n16_wg8` (`sg_m=128, wg_n=8, lx=128`; covers Gemma `o_proj=2816`, `mlp_gate_up=4224`, `mlp_down=2816`)
  - otherwise -> `hf_dpas_m128_n16` (`sg_m=128, wg_n=16, lx=256`)
  - 12 args: `(xi8, q_pack, u_pack, sx, d_row, bias_corr, out, ci32_dummy, M, N, K, dump=0)`. `ci32_dummy` is a real 64-B aligned dummy device allocation. No M padding required (2D block loads clamp at height `M`). All bases 64-B aligned (`N % 8 == 0`, `K % 64 == 0`).
- **Prefill tails MUST stay in the `W4A8` family (`m8_sk4`..`m128_n16`):** Never fall back to `hf_decode_fused_m1..8` on prefill tails (`prompt_len mod 128 <= 8`), because mixing W4A8 int32 accumulation with W4A16 decode arithmetic makes cached KV depend on `prompt_len mod 128`! (Bit-invariance across `M in {1, 8, 16, 32, 64, 128}` verified by unit test.)
- **Exactness reference mode:** Keep `--prefill-m8` (Phase-0 `hf_decode_fused` + `hf_moe_pair`) as the bit-exact W4A16 reference, NOT `--prefill-w4a16` (Digit-DPAS quantizes activations to int16 and differs from `hf_decode_fused`, per `DNR-052`).

### 2.3 MoE Experts (`exp_gate_up`, `exp_down`) — Mirror `v0.5.0` Exactly & Separate Prefill vs. Verify
- **Prefill (`M > 8`, W4A16 Digit-DPAS):**
  1. Build ONE bucket descriptor per layer (`hf_moe_bucket_zero` -> `count` -> `scan` -> `scatter`), reused for both `exp_gate_up` and `exp_down`. Grid is fixed at `(max_tiles, ceil(N/128))`, `lx=128`, where `max_tiles = min(P, P/16 + min(E+1, P))` (`193` at `P=1024`); tiles past `NTiles[0]` early-exit on device (no indirect dispatch, Graph-Replay safe).
  2. For `exp_gate_up` (`in_div = top_k = 8`): mirror `_l0_native.cpp:1154-1180` — run `fused_fwht128_actq16` ONCE on `M` rows, then `hf_moe_i8_scatter` (7 args), then `hf_moe_dpas_tile_bf16` (avoids 8x redundant FWHT!).
  3. `gelu_tanh_mul_bf16` (runs directly on `d_exp_gu_` since `hf_moe_dpas_tile_bf16` scatters outputs back to pair order via `Perm`).
  4. For `exp_down` (`in_div = 1`, `Had64`): `hf_moe_actq16_scatter_had64` -> `hf_moe_dpas_tile_bf16` -> `moe_weighted_reduce_bf16`.
- **Speculative Verify (`M = 2..16`, STRICTLY BIT-IDENTICAL TO `M=1`):**
  - **Do NOT use `hf_moe_dpas_tile_bf16` for speculative verify!** Mixing Digit-DPAS (int16 activation quant) at `M >= 4` with `hf_moe_pair` (fp32 rotation) at `M = 1` already caused a verified greedy divergence at pos 24 on `capital`!
  - Instead, verify `M = 2..16` MUST use either `hf_moe_pair` OR `v0.5.0`'s bit-identical fp32-rotated bucketed kernel **`hf_moe_tile_had{128|64}_bf16`** (`hf_int4_kernels.cl:941-946`), verified bit-identical to `hf_moe_pair` across `M in {1..16}`!
- **Fail-closed `bias_corr` check:** Read per-projection `bias_corr` metadata from `quantization_config.json` and load `.bias_corr` tensors if present (throw if metadata declares `bias_corr: true` and tensor is missing or unloaded).

### 2.4 Prefill Causal Attention (Avoiding `DNR-018`!)
- Reads BOTH `k_cache` and `v_cache` in BF16 mode (or shared `u` per ADR-003), with causal mask `t <= q_pos` (`q_pos = base_pos + q_idx`) and SWA lower bound `t >= q_pos + 1 - sliding_window`.
- **Stage 1 (implemented in Phase-1A, vector-ALU baseline):** `attn_prefill_gqa_bf16_d{256,512}` (`8` subgroups = `8` query rows per WG, `16 KB` SLM `uint4` K/V tiles, `0 spills` verified by `ocloc`).
- **Stage 2 (DPAS upgrade for deep 32K-128K TTFT):** Per `DNR-018` physics, never keep `BQ=16 x D=512` fp32 accumulators in one subgroup (1,024 GRFs > 256 GRF limit!). Instead use **BF16 XMX DPAS**, splitting `D` across `NSG = D/64` subgroups with SLM score reduction (matching `hf_tq_decode_k8v4`, `.cl:1455-1461`) and packing `(q_tokens x G heads)` into the DPAS `M` dimension (`G=8` full, `G=2` sliding).
- **Mandatory kernel gate:** `ocloc` `Spills found: []` **PLUS** ISA/occupancy dump (fulfilling `DNR-018`'s revisit condition).

### 2.5 Static Scratch & `lm_head` Isolation
- Pre-allocate one static `M_chunk = 128` scratch arena (`d_xi8`, `d_sx`, `d_ci32_dummy`, `d_moe_counts/perm/tiles/ntiles`, `d_moe_xi8_in/sx_in`, `d_moe_xi8/sx`, `d_exp_gu/act/down`) with 64-B alignment per sub-buffer. Keep `d_mid_o_` / `d_mid_ml_` and `d_wg_max_*` sized strictly for `max_decode_batch_` (never 128, saving >130 MiB!).
- On the final prefill chunk, run `lm_head` ONLY on the last token (`M_lm = 1`, offset `(M-1)*H`).

---

## 3. Acceptance Gates

1. `8K` TTFT on Gemma-4-26B-A4B 1x B70: `23.58 s -> <= 4.3 s` (matching or beating vLLM v0.5.0 `4.33 s`).
2. `32K` TTFT: Stage 1 (vector-ALU tiled) `119.0 s -> <= 35 s`; Stage 2 (DPAS tiled) `<= 18 s` (beating vLLM v0.5.0 `44.90 s` by `>= 2.5x`).
3. Parity (`BENCHMARK-FORMAT.md` §11 + bit-exact isolation):
   - Compare `M=128` prefill (W4A8 dense + Digit-DPAS MoE) against `--prefill-m8` (`hf_decode_fused` + `hf_moe_pair`) using `BENCHMARK-FORMAT.md` §11: matched & unmatched positions, logit drift (mean/max KL, top-1 match), and per-item diff.
   - Bit-exact checks strictly where arithmetic is identical: (a) W4A8 tail invariance across `M in {1, 8, 16, 32, 64, 128}` (int32 accumulation), and (b) the crossing-1024 ring test comparing `M=128` with `ring_cap=1216` against `M=128` with linear non-ring KV (same kernels -> must be 100% bit-identical).
   - `ocloc` `Spills found: []` + ISA/occupancy dump PASS.
