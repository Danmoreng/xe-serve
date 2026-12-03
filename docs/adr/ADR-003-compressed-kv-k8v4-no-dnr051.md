# ADR-003: Topology-Matched KV Compression (Shared-`u` for `k_eq_v` & `FP8-E4M3 K + 4-bit Rotated V` for GQA)

- **Status:** Accepted — Agreed with Opus 5.5
- **Date:** 2026-12-03
- **Scope:** Full-attention KV storage & decode/prefill attention in `xe2-serve` (`Gemma-4-26B-A4B`, `Qwen3.8-27B`, `Nanbeige4.3-33B`).

---

## 1. Context, Corrected Gemma-4 `k_eq_v` Math & `DNR-051`

### 1.1 Exact Gemma-4 `k_eq_v` Semantics (Corrected!)
In Gemma-4 full-attention layers (`5, 11, 17, 23, 29`, `Hkv = 2`, `D = 512`, `G = 8` query heads per KV head):
- `V = u = raw_k * inv_rms` (pure RMSNorm, NO learned weight, NO RoPE).
- `K = rope_t(u (x) k_norm_w)` (multiplied by `k_norm_w`, with proportional RoPE applied to only **64 of 256 pairs = 128 of 512 dims**).
- **Therefore `K != V`!** Phase-0 stores BOTH `k_cache` and `v_cache` as separate BF16 buffers (`2 * 5 * 2 * 512 * 2 B = 20 KiB/tok` -> **`5.0 GiB` at `262,144` tokens**, and **`~2.7 GB` KV read at 128K decode** `[arithmetic]`).

### 1.2 The Shared-`u` Breakthrough (Lossless 2x & INT8 3.97x!)
Because both `V` and `K` are deterministic functions of the single vector `u = raw_k * inv_rms`:
- Store **`u` ONCE** per `(layer, pos, hk)` (`V == u` directly!).
- Inside the attention kernel, derive `K = rope_t(u (x) k_norm_w)` on-the-fly in registers (multiplying by `k_norm_w` and rotating only 128 of 512 dims via a small precomputed host cos/sin table).
- Because `G = 8` query heads share each KV head `hk`, `K` is derived once per `(key, hk)` and reused across all 8 query heads — negligible ALU cost on bandwidth-bound decode `[inferred]`!

| Full-Layer KV Mode (Gemma-4: 5 layers x 2 Hkv x 512) | Bytes / tok `[arithmetic]` | VRAM at 262,144 tok `[arithmetic]` | Compression vs Phase-0 | Quantization Loss |
|---|---:|---:|---:|---|
| **`bf16` (Phase-0 default: separate K + V)** | `20.0 KiB` | `5.00 GiB` | `1.00x` | None (bit-exact baseline) |
| **`bf16-shared` (Single-tensor `u` BF16, K derived)** | `10.0 KiB` | **`2.50 GiB`** | **`2.00x`** | **No sub-BF16 quantization** (BF16 rounding-only) |
| **`k8v4` (`v0.5.0`: FP8-E4M3 K + 4-bit rotated V + fp16 scale/zero)** | `~7.54 KiB` (`512+256+4 B`) | **`~1.88 GiB`** | **`~2.65x`** | `v0.5.0` campaign PASS (`<= +0.2%` PPL); speed `1.69x` @ 32K, `2.06x` @ 128K `[measured]` |
| **`int8-shared` (Single-tensor `u` INT8 + fp16/fp32 scale, K derived)** | `~5.02 KiB` | **`1.26 GiB`** | **`3.97x`** | New format — full `BENCHMARK-FORMAT` §11 gates required |

### 1.3 Why `DNR-051` Bypass Is Legitimate
`DNR-051` is scoped strictly to `vLLM XPU v0.31.0`, which forced boundary layers (including full-attention layer 29) to stay BF16 and mis-sized unified KV pages across SWA + full layers. `xe2-serve` owns per-layer KV allocation directly:
- **25 sliding layers (`W=1024`, `ring_cap=1216`):** ALWAYS lossless **BF16 circular ring** (`~237 MiB` total regardless of `max_seq`).
- **All full-attention layers (`5/5` on Gemma-4; `16/16` on Qwen3.8-27B; all layers on Nanbeige4.3-33B):** compressed uniformly with zero boundary waste! (We reuse `DNR-051`'s speed evidence — `1.69x` at 32K, `2.06x` at 128K — NOT its vLLM capacity numbers.)

---

## 2. Decision

Support four explicit, opt-in `--kv-dtype` modes (default: `bf16`, bit-identical to Phase-0):

1. **`bf16` (Default Baseline):** Separate BF16 K and V buffers; bit-exact reference.
2. **`bf16-shared` (Gemma-4 `k_eq_v` Lossless 2x Mode — Ship First!):**
   - Stores single-tensor BF16 `u` on all 5 full layers (`2.50 GiB` saved at 262K -> total Gemma-4 262K VRAM drops from `18.79 GiB` to **`~16.3 GiB`** with **no sub-BF16 quantization** (BF16 rounding-only) and **2.0x less full-layer KV bandwidth**!).
   - Requires only a clean `attn_gqa_bf16_shared_u_d512` kernel (0-spill `bmg_g31`, precomputed double-precision host cos/sin table).
3. **`int8-shared` (Gemma-4 `k_eq_v` 3.97x Deep-Context Mode — Ship Second!):**
   - Stores single-tensor symmetric INT8 `u` + per-head-token FP16/FP32 scale (`1.26 GiB` at 262K -> total 262K VRAM **`~15.0 GiB`**, 128K full-layer KV read drops `2.70 GB -> 0.68 GB`!).
   - Treated as a **new KV format**: subject to all `BENCHMARK-FORMAT.md` §11 release gates before recommendation!
4. **`k8v4` (`FP8-E4M3 K + 4-bit Rotated V`, Primary Mode for Non-`k_eq_v` Models `Qwen3.8-27B` & `Nanbeige4.3-33B`):**
   - Uses `v0.5.0`'s proven paged combined-slot kernels (`hf_tq_decode_k8v4_d{128,256,512}` [22 args], `hf_tq_decode_stage2` [12 args], `hf_tq_dequant_k8v4_bf16`, `hf_tq_lse_merge_bf16`) via an identity block table (expressing contiguous or ring buffers cleanly).
   - **Important implementation requirement:** `v0.5.0`'s kernel does NOT perform the V rotation `Pi` (`attn_xe2.py:636-640`). `xe2-serve` MUST implement a byte-compatible store kernel + FWHT-`D` rotation of V at store time + inverse FWHT-`D` un-rotation after stage 2, pinning the exact `Pi` construction (normalization, ordering, signs) from vLLM 0.31 TurboQuant source before enabling.
   - Note: `hf_tq_decode_k8v4_*` supports 1 query per sequence row (works for linear chain verify via `B=M` rows + per-row `seq_lens`; tree verify uses a masked tree-attention kernel over scratch + committed KV).

---

## 3. Qualification & Release Gates (`BENCHMARK-FORMAT.md` §11)

Every compressed KV mode (`bf16-shared`, `int8-shared`, `k8v4`) MUST pass before promotion:
1. **3-way precision disclosure (`W / A / KV`)** in every table.
2. **Served PPL gate strictly on positions that READ compressed KV back** (never short 512-token rows that bypass the cache!):
   - Point target `<= +0.2%` vs `bf16`; hard campaign gate upper CI bound `<= +1.0%` on held-out WikiText-2 / natural prose at 4K-128K.
   - Plus **logit-drift statistics** (mean/max KL, top-1 match) and **per-item quality diff** (fixed IDs, broken IDs, verbatim failures) per `BENCHMARK-FORMAT.md` §11 (`int8-shared` is a new format and must pass ALL §11 gates!).
3. **Multi-depth NIAH exact recall (`32K`, `128K`, `256K`):** 100% pass rate.
4. **`bf16-shared` exactness check:** Verify final-logit `max_abs_diff` vs `bf16` baseline is strictly rounding-level (`<= 1e-2` logits / `<= 1e-3` attention output, top-1 `>= 99.9%`).
