# Mistral 5 / NemoChonk (`Nano 95B-A7B` & `Flash 422B-A24B`) focused playbook

> **Jump:** §1 Architecture & `1M` KV math · §2 Roofline & 7 mandatory peak-silicon optimizations · §3 Fail-closed `params.json` differences · §4 Multi-GPU receipts & dead ends

Pair with `large-moe-shared.md` for `> VRAM` Flash `422B` 3-tier work (`src/nemochonk_model.*`, `src/nemochonk_config.hpp`, `kernels/nemochonk_ops.cl`).

## 1. Architecture & `1M` native FP8 DSA KV math

Consolidated `params.json` + **Tekken v15** (`vocab = 262,144`, untied `FP32` logits, `[THINK]`/`[/THINK]` reasoning, native Mistral v15 tools across Chat/Messages/Responses):

| Dimension | Nano `95B-A7B` (`~58 GiB`) | Flash `422B-A24B` (`~241 GiB`) |
|---|---:|---:|
| `dim` / dense `hidden_dim` / sublayers (blocks) | `3,072` / `12,288` / `72` (`40`: `32` GDP + `8` DSA, `4` Dense + `28` MoE) | `5,632` / `22,528` / `92` (`52`: `40` GDP + `12` DSA, `4` Dense + `36` MoE) |
| **GDP (`H=3` Householder)** | `24` heads, `dk=128, dv=64, conv=4`, `mamba2` gate, `softplus` | `40` heads, `dk=128, dv=64, conv=4`, `decay.lower_bound = -20.0` |
| **DSA Sparse MQA (`n_kv=1, d=256, NoPE`)** | `16` Q, `4` FP8 indexer heads (`d=128`), `topk=2048`, `528+132 = 660 B/tok` | `32` Q, `8` FP8 indexer heads (`d=128`), `topk=2048`, `660 B/tok` |
| **Shortcut Latent MXFP4 MoE** (`512E top-10` + `1` shared) | `latent=768, hidden=4096` (`3.19 MiB`/E = `44.6 GiB`), `bias="score"` | `latent=1536, hidden=7168` (`11.16 MiB`/E = `200.9 GiB`), `bias="logit"` |
| **Wide Residual (`R=3`) & Depth-3 MoE MTP** | `shortcut_moe = true` (`1.6 GiB`), BF16 MTP KV (`1,024 B/tok`) | `shortcut_moe = false` (`5.6 GiB`), BF16 MTP KV (`1,024 B/tok`) |
| **Full `1,048,576` (`1M`) KV + indexer VRAM** | **`5.16 GiB`** (`+ 1.08 GiB` MTP) | **`7.73 GiB`** (`+ 1.08 GiB` MTP) |

## 2. Seven mandatory peak-silicon optimizations (`>= 70%` roofline gate)

1. **FP8 `1×32 UE8M0` on ALL dense/GDP projections:** never add arbitrary `dim >= 4096` guards (saved `4.3 GiB/GPU` VRAM and halved `1.82 -> 0.91 GiB/GPU/tok` GDP decode reads on Nano; `[TS-MBU]` verified `98.3%` `lm_head`, `87.5%` `dense_w1/w2`, `86.4%` `gdp_wqkvgdb`).
2. **Chunkwise WY XMX DPAS GDP prefill** (`~6–10 ms/1K` vs `77.8 ms/1K` scalar `for t`) + zero-copy 5-slot GDP decode ring.
3. **Hardware 2D block reads** (`intel_sub_group_2d_block_read_16b_32r16x2c` / `64M×128N`) in dense XMX prefill (vs `90.9 ms/1K` scalar `uint4`).
4. **100% GPU-side zero-sync MoE grouping + `step >= 4096`** (`>= 80` tok/expert on `512E`, zero `d2h + sync` stalls).
5. **Default-ON small-M grouped MTP-K3 verify** (`nc_moe_group_small_m`) + fused `nc_tp2_ar_latent_rmsnorm` / `nc_wide_write_read_rmsnorm_bf16` + sorted GPU Top-64 overflow rows (`run_topk64_overflow_rows`, `512 B` D2H/row).
6. **1-sweep `16K–64K` Wide Prefill on `> VRAM` Flash `422B`** (Prefill Slab Loans + `io_uring` `128-QD` `PRE_COLD` + `--moe-hot-profile` + lossless `XE_NC_MTP_CONF=0.50`).
7. **Single-sync `LineagePrefixCache` capture & restore** (no redundant pre-D2H `sync()`; only genuine `BCS -> CCS` and P2P barriers remain).
8. **Long-context (`4K -> 256K -> 1M`) DSA prefill, 4K–36K throughput & 1× EXL3 offload fast paths (`0 B` spill `bmg_g21`/`bmg_g31`, `nemochonk_ops` 116 + `nemochonk_ops_decode128` 78 + `nemochonk_exl3_ops` 7):**
   - **Branchless FP16 XMX FP8 indexer (`nc_dsa_idx_score_fp8_xmx_bm`) + exact 2-stage block-max radix top-K (`nc_dsa_topk_blockmax`):** replaces `BF16` DPAS (`nc_e4m3_to_f32` LUT) with branchless `nc_e4m3_u32x2_to_h8` (`1.0h` / `256.0h` FP16 rescale, `#pragma unroll 1` on outer `k` loops to hold `0 B` spill) inside `32Q×128K` L2-ordered XMX DPAS + transposed bank-conflict-free `Q_slm` + fused 8-key causal `block_max`. Paired with 8-bank SLM histogram `nc_dsa_topk_blockmax` (`surv[4096]` ascending compaction + exact fallback), gated on `seq_len > 8 * topk` (`> 16,384`, `XE_NC_NO_BLOCKMAX_TOPK=1` rollback).
   - **Dynamic `128 MiB` resident indexer score batching + gated TP2 indexer sharding (`seq_len > 8 * topk`):** doubles resident indexer batch height to `128` rows @ `256K` (`!tier.active`), and gates `50/50` TP2 indexer sharding (`tp2_exchange_bytes`, P2P BCS + Host-USM relay under `XE_TP_NO_P2P=1`, `XE_NC_NO_TP_IDX_SHARD=1` rollback) strictly on `seq_len > 8 * topk` so `4K` avoids cross-rank exchange overhead.
   - **Crossover law for FP8 MQA prefill (`<= 80K` vs `> 80K`):** below the `s_w_bf16` scratch cap (`seq_len * 512 <= s_w_bf16_elems`, `~80K` tokens), amortizing one BF16 KV dequant (`k_dsa_kv_dequant_bf16` + `k_dsa_attn_bf16_xmx`) beats inline FP8 unpack by `~730 ms` at `36K`; strictly above `~80K`, `nc_dsa_mqa_attn_fp8_xmx_prefill_v2` (8-SG direct-FP8 `528 B/row`, `32` keys/iter, double-buffered `pos_slm[2][32]` + branchless `nc_fp8_u32x2_to_bf16x8`, zero `K_slm`) eliminates the `80K` cliff (`XE_NC_NO_FP8_ATTN_V2=1` rollback).
   - **`4K–36K` prefill ceiling lifts:** default `step=6144` chunking on resident single-slot prefill (`XE_NC_NO_CHUNK6144=1` rollback; `emb_prefill_pinned` / `ts_prefill` sized to `6144`) lifts MoE pairs/expert from `~80 -> ~120` on `512E` while 512-row WY L2 slicing (`XE_NC_NO_WY_L2_SLICE=1` rollback) keeps GDP WY scratch inside the `18 MiB` L2 cache.
   - **Decode & `1×` 3-tier EXL3 offload lifts:** replay-safe `128-GRF` decode block-max top-K (`nc_dsa_idx_score_dec_bm_fp8_bf16` + `nc_dsa_topk_blockmax_dec`, `XE_NC_NO_DECODE_BM_TOPK=1` rollback), hoisted `half8 -> float8` in `M=2..4` decode GEMVs, event-chained `finish_decode_waves` (`XE_NC_SYNC_BCS_DECODE=1` rollback), fixed 3-tier `drain_bank(0)` overlap, `tier_pair_limit = 32768`, `minp_gather_margin = 6.0` (`XE_NC_MINP_MARGIN`), MTP draft skip-full-logits (`XE_NC_EXACT_MTP_DRAFT=1` rollback), `smg_gy = 32`, double-buffered device `s_x3_ids`, fused `nc_exl3_expert_rot_f16_asum` + `exl3_mul1_moe_pre_raw_t256_b*` (`XE_NC_NO_X3_RAW_PRE=1` rollback; FP32 affine post-DPAS matching Qwen4), and 2D-batched `run_topk64_overflow_rows`. Note: default `--tp 2` prefill uses lossy `INT8` P2P all-reduce (`nc_tp_i8_collectives`), so use `XE_NC_TP_I8_AR=0` (or `--tp-collective-dtype bf16` / `XE_TP_NO_P2P=1`) when cross-checking strict rank-symmetric greedy parity.
9. **Wave-2 `367 TOPS` `s8×s8` (`g128`) FP8 dense prefill & `M<=16` single-barrier EXL3 DFlash-2 verify (`0 B` spill `bmg_g21`/`bmg_g31`):**
   - **`367 TOPS` Dense FP8 -> INT8 (`g128`) XMX prefill:** `nc_act_bf16_to_i8_g128` + `nc_fp8_dequant_i8_g128_t` + `nc_i8_xmx_gemm_nt_g128` (`64M×128N×64K`) replace BF16 XMX for FP8 dense linears (`M >= 128`) and half-pipelined `--tp 2` `moe.up_proj` (`hoist_up_i8`, dequantized once across Half 0 + Half 1) with zero extra VRAM (carved out of `s_w_bf16`; `XE_NC_NO_I8_DENSE_PRE=1` rollback). Opt-in `nc_exl3_expert_rot_i8_g128` (`XE_NC_X3_I8_PRE=1`, default `0`) stays off by default (`+0.5%` vs lossless `raw_t256`).
   - **`M<=16` Single-Barrier Resident EXL3 DFlash-2 Verify:** upgrades `nc_exl3_plan_small` to `Local=128` (`M<=8, P<=128`), adds `nc_exl3_plan_m16` (`Local=256`, `M<=16, P<=256`), and sizes `x3_dec_pairs = 160` (`x3_wave_ints() = 5 * x3_dec_pairs`) so `M = 5..16` runs single-barrier combined mixer + Shortcut-MoE with `648` launches/step at `M=5` (identical to `M=1`, zero 4-row chunking; `XE_NC_NO_SINGLE_BARRIER_MOE=1` rollback; `ndiff = 0` greedy + sampled).
   - **IGC 26.44 0-spill MXFP4 INT8 MoE fix (PR #464):** `NC_I8_KS2_ROW` loads one row's activation/scale at a time in `nc_mxfp4_moe_{w1,w2}_grouped_i8*` (`0 B` spill on `ocloc` 26.44; live-verified `3/3` passkeys under `XE_NC_MOE_I8_XMX=1`, remains opt-in at `6,081.8` vs `7,237.8 tok/s` default).

## 3. Fail-closed Nano vs Flash `params.json` differences (`src/nemochonk_config.hpp`)

- **Router bias space:** Nano = `"score"` (`router_bias_on_logits = false`); Flash = `"logit"` (`true`).
- **`shortcut_moe_pos1`:** MoE weights live at `layers.<mixer_sublayer>.*` while Dense FFN (`-`) lives at `layers.<ffn_sublayer>.*`.
- **MTP:** Nano `mtp.shortcut_moe = true` vs Flash `false`; MTP DSA KV is always **BF16** (`mtp.dsa.fp8_kv_cache = false`), unlike main FP8 DSA KV.

### 3.1. Nano EXL3 with per-expert bitrates

The [3.27 bpw KFC checkpoint](https://huggingface.co/spiritbuun/NemoChonk-Nano-95B-A7B-EXL3-KFC-3.27bpw) uses Mistral sublayer names, a BF16 embedding, an EXL3 output head, and independent rates for the two projections of each routed expert. Keep the text shards, `params.json`, tokenizer, MTP and vision files in the original directory. Rebuild both `qwen4_exl3` and `qwen4_exl3_decode128` or install the matching kernel pack.

```bash
./build/xe-serve serve --model "$MODEL_DIR" --kernels "$KERNEL_DIR" \
    --device 0 --host 127.0.0.1 --port 8080 \
    --max-seq 32768 --max-concurrent 1 --moe-host-gb 24 \
    --mtp-k 2 --vision --vision-residency ram
```

- The loader checks the `.mul1` markers, derives each bitrate from the tensor geometry, and repacks the original trellis words and F16 scales. A single mixed layer can use 1.5, 2, 2.5, 3, 3.5 and 4 bpw with 768 × 4096 experts. Uniform layers keep their fixed-rate kernels. Both mixed projections share one expert slot, each with its own offset and rate.
- In this consolidated format, `nemochonk_gdp_reordered=false` describes the plain tensors. The quantized K/V projections are already update-major. Decoding rearranges their output rows into head-major order after the inverse transform. Convolution and beta stay in their original order. Dense layers expand to BF16 by default. Leave `XE_NC_FP8_DENSE` and `XE_NC_HEAD_I8` unset to avoid an extra conversion. To trade dense precision for VRAM, set `XE_NC_FP8_DENSE=1`. This rounds the expanded dense projections to FP8 in memory. The routed EXL3 codes and scales stay unchanged.
- The model must fit in VRAM plus pinned RAM. Budget for staging and 4 GiB of host headroom. The memory check runs before pinning the expert pool. A smaller KV pool leaves more VRAM for experts. Variable-width records cannot spill into fixed-size disk slots. These kernels require raw FP16 prefill and the small Nano decoder. Overrides that disable either path or force INT8 expert prefill are rejected.
- The serve log reports the number of variable-rate layers, memory split and disk usage. The standalone CPU checker can reverse every packed expert word and compare all scale bytes, including the MTP layer. It does not need a GPU.

```bash
c++ -std=c++20 -O3 -pthread -DXE_SAFETENSORS_CPU_ONLY -Isrc -Ithird_party \
    tests/check_nemochonk_exl3_weights.cpp src/safetensors.cpp -o build/check-nc-exl3
./build/check-nc-exl3 "$MODEL_DIR" --verify-pack
```

## 4. Verified `2× B70` receipts (`T=1.0, P=1.0, min_p=0.005`), scaling (`1× → 8×+`) & dead ends

- **Nano `95B` MXFP4 (`2× B70 --tp 2`, resident `25.5 GiB/GPU`, `--mtp-k 3`, `T=1.0, P=1.0, min_p=0.005`, cold `cached_tokens == 0`):**
  - **Full `2.7K -> 256K` Wave-2 prefill & decode curve (`XE_NC_NO_I8_DENSE_PRE=1` BF16 vs `INT8 g128` default ON, 100% passkeys exact; `graph_vs_eager` `16/16` & `spec_vs_serial` greedy `8/8` `ndiff = 0`):**
    - **`2.7K` (`2,664` tok):** `6,768.9 ->` **`7,237.8 tok/s`** (**`+6.9%`**)
    - **`4.4K` (`4,377` tok):** **`7,613.3 tok/s`** median (`7,689.5` peak; **`+8.7%`** over Wave-1 `7,005.1`, **`+30.4%`** over pre-Wave-1 `5,837`)
    - **`23.5K` (`23,454` tok):** `6,977.5 ->` **`7,324.6 tok/s`** (**`+5.0%`**)
    - **`38.5K` (`38,496` tok):** **`7,087.6 tok/s`** median (`7,095.4` peak, `184.8` peak decode; up from Wave-1 `6,828.8`)
    - **`85K` (`84,770` tok):** `6,455.5 ->` **`6,717.5 tok/s`** (**`+4.1%`**)
    - **`138K` (`138,192` tok):** **`6,384.2 tok/s`** (up from Wave-1 `6,137.6`, **`+72.3%`** over pre-Wave-1 `3,705`)
    - **`164K` (`163,854` tok):** `5,974.7 ->` **`6,226.8 tok/s`** (**`+4.2%`**)
    - **`256K` (`254,090` tok):** `5,560.4 ->` **`5,749.2 tok/s`** (**`+3.4%` / `+188.8 tok/s`**, **`+209 tok/s`** over Wave-1 `5,540.1`, **`2.27×`** over pre-Wave-1 `2,529`)
  - **Short-context & batch receipts:** coding decode **`163.3–172.2 tok/s`** (`110K` NIAH `3/3`, `ndiff = 0`); **`v0.19.0` `--max-concurrent 16` (`#368`)** reaches **`244.75 tok/s`** (`2.70×` vs `C=1`, `16/16` exact); **signed-shift MXFP4 SWAR unpack (`#397`)** lifts `M=1` expert kernels `1.13–1.17×` and E2E `--tp 2` serial **`102.40 → 105.88 tok/s` (`+3.4%`)**, `12.4K` prefill **`6,439 → 6,618 tok/s` (`+2.8%`)**, byte-identical.
- **Nano `95B` EXL3 `3.12 bpw` (`2× B70` & `1× B70`, `T=1.0, min_p=0.005`, `#399`/`#393`/`#245` + Wave-2):** GPU-resident EXL3 slabs + GPU-side planning (`nc_exl3_plan_small` `Local=128` / `nc_exl3_plan_m16` `Local=256` / `nc_exl3_pair_slots` / `nc_exl3_expert_rot_f16` / `nc_exl3_expert_rot_f16_asum`, `XE_NC_X3_TIER=1` rollback), certified GPU top-64 nucleus sampling on speculative rounds, and default `2,048`-row non-TP resident prefill chunk (`--ep 2` remains fail-closed on EXL3):
  - **`R157` (`e0b92cfd`) EXL3 concurrency & load lift:** **`C=8 +39.1%` (`40.76 → 56.70 tok/s`)**, **`C=16 +16.6%` (`55.13 → 64.29 tok/s`)**, load **`18.2 s → 16.8 s`**.
  - **`--tp 2 --dflash2` (`dflash2_k=7`, Wave-2 single-barrier `M<=16` + `INT8 g128` dense vs rollback):** coding decode **`173.13 / 161.41 / 150.95 -> 177.75 / 165.86 / 155.58 tok/s` (`+2.7%` to `+3.1%`, bit-for-bit identical)**, `4K` decode **`113.84 -> 123.31 tok/s` (`+8.3%`)**, `4K` prefill **`6,745.6 -> 6,871.9 tok/s` (`+1.9%`; opt-in `XE_NC_X3_I8_PRE=1` `6,908.5`)**; hardened parity `graph_vs_eager` **`40/40 PASS` (`ndiff = 0`)**, `base_vs_candidate` **`16/16 PASS` (`ndiff = 0`)**, `spec_vs_serial` greedy **`18/18 PASS` (`ndiff = 0`)**.
  - **`--tp 2` plain / MTP:** plain `4K` prefill **`3,878.97 → 6,681.21 tok/s` (`+72.2%`)**, decode `108.45 tok/s` (`102.88` @ `4K`); **`--mtp-k 2`:** **`136.09 tok/s`** (`+32.0%` vs `103.09`; `127.39` @ `4K`, **`+52.4%`**) · **`--mtp-k 3`:** `112.94 tok/s` (`+33.3%` vs `84.73`; `120.20` @ `4K`, `+69.4%`).
  - **`--pp auto` (`2,048` chunk):** plain `4K` prefill **`5,048.02 tok/s`** (`+52.5%` vs baseline, `+6.5%` AB/BA vs `1024`; `16K` `6,294.23 tok/s`, `+11.2%` vs `1024`), **`--pp auto --mtp-k 2` `118.67 tok/s`** (`+35.6%` over plain `87.49`).
  - **`1× B70` 3-tier LRU (`--moe-host-gb 24 --max-seq 8192`, `T=1.0, min_p=0.005`, cold `cached_tokens == 0`):** Wave-2 lifts `4K` prefill **`2,843.1 -> 2,902.0 tok/s` (`2,960.4` peak, `--mtp-k 2`)** and **`3,098.5 tok/s` (`3,203.6` peak, `--dflash2`)** (up from Wave-1 `2,741.19` and baseline `2,369.20`) and coding decode **`124.35 tok/s` median (`127.82` peak, `--mtp-k 2`; up from Wave-1 `123.35` and baseline `105.82`)** with exact passkey retrieval (`27.65 GiB` VRAM + `9.50 GiB` RAM); Pixtral EXL3 Vision `4/4` exact on both `--tp 2` & `--pp auto`. Note: `exl3_mul1_moe_pre_raw_t256_b*` applies affine scale/bias in FP32 post-DPAS (same as Qwen4) rather than pre-rounding `(raw - b) * c` to FP16 (`k_x3_pre`), so greedy text can differ by a 1-ULP tie-break (`XE_NC_NO_X3_RAW_PRE=1` restores `k_x3_pre`).
- **Adaptive MTP=2 & EOS hardening (`#392`):** occupancy-gated adaptive MTP keeps speculative drafts active without starving shared slots and enforces the universal accepted-draft-EOS contract (`ndiff = 0`).
- **Flash `422B` (`2× B70 --tp 2 --moe-host-gb 42 --mtp-k 3`):** prefill `312.9` (`4K`) → **`943.2`** (`32K`) → **`1,010.5 tok/s`** (`64K`); decode **`7.60`** GPU-only default / **`11.34 tok/s`** opt-in `XE_MOE_CPU_COLD=1` (`+49.2%`), `16K` warm prefix TTFT **`26.8×`** (`79.4 -> 2.96 s`); scales `1× → 8×` via `--pp auto --devices all` (`event_host_reset()` before P2P signal; `8× B70` = 100% VRAM resident).
- **Dead ends:** `4×4` interleaved `64×128` MoE XMX (`202` vs `171 ms` `8×2`), `INT8 W8A8` MoE XMX (`XE_NC_MOE_I8_XMX=1`, `6,081.8` vs `7,237.8 tok/s` default), `32.9 KiB` double-buffered SLM, `2` WGs/head GDP WY, `K_slm` DSA round-trip, `--moe-host-gb > 44` on `64 GB` RAM, SMT spin oversubscription, and `reasoning_effort="off"` on WebGL2/shader demos.
- **Tests:** `test_nemochonk_cpu`, `test_nemochonk_tokenizer_cpu`, `test_nemochonk_tokenizer.py`, `test_nemochonk_exl3_plan_gpu`, plus **`xe-serve-contracts §8`**.

## 5. Pixtral vision (`src/nemochonk_vision.*`, optional `kernels/nemochonk_vision.cl`)

- **Encoder:** `30` layers, `D=2048`, `16x128` heads, SwiGLU `6144`, patch `14`, 2D RoPE (`theta=1e4`; interleaved complex pairs: first `32` angles `row*f[0::2]`, last `32` `col*f[1::2]`), RMSNorm `eps=1e-5`, no biases. Projector: `pre_mm_projector_norm` -> `2x2` unfold merge (`c*4 + dy*2 + dx`) -> `merging_layer [D, 4D]` -> adapter `w_in` -> GELU-tanh -> `w_out`, giving `text_dim`-wide rows.
- **Preprocessing must match `mistral-common` exactly:** downscale by `max(w,h)/1540` with Python `round` (half-to-even), grid `cols = (w-1)//28 + 1`, OpenCV `INTER_CUBIC` float resize (`A = -0.75`, half-pixel, replicate border), RGBA over white, CLIP mean/std. Layout `([IMG] x cols + [IMG_BREAK]) x rows`, with the final token `[IMG_END]`.
- **Embedding injection:** `NemoChonkPipeline::set_embed_overrides` replaces `[IMG]` rows at every prefill embed site (bb==0 single-shot, replay `stage_embed_tokens_pinned`, wide 3-tier strips at `start_pos + t0`). MTP and decode sites stay token-only. The prefix-cache key swaps `[IMG]` ids for negative image-content-hash ids, while MTP keeps real ids.
- **BF16 sensitivity:** the 30-layer ViT turns a few tokens per image into outliers under BF16 activations (cosine `< 0.5` against FP32) in both this encoder and a torch-style BF16 forward. Gate on the median cosine, not the minimum.
- **`v0.19.0` XMX Vision, Pixtral EXL3, 4-slot Multimodal & MXFP4 SWAR (`1× B70`, `ndiff = 0`):** `256-GRF` Pixtral XMX FlashAttention (`ncv_attn_d128_xmx_bf16`, `#265`) cuts image encoding **`0.95 s → 0.49 s` (`1.93×` VRAM)** and **`1.14 s → 0.69 s` (`1.64×` RAM)** with automatic scalar fallback on older packs; native **Pixtral EXL3 `mul1`** loads directly from HF EXL3 checkpoints (`#359`, expanded to BF16 at load, same `ram`/`vram` residency); **Multi-slot multimodal** (`--max-concurrent 2..4 --vision`, `#360`) shares the encoder and image cache across up to 4 concurrent slots on one GPU and up to 16 on `--tp 2` (EP and multi-stage PP are unsupported in this mode); branch-free `2×E2M1→INT8` MXFP4 SWAR lifts `16K` prefill **`2,696 → 2,928 tok/s` (`+8.6%`)**.

- **DFlash-2 (`#402`, `1× B70` Nano EXL3 & opt-in `2× B70 --tp 2` MXFP4):** pass `--dflash2 <dir>` (zero env vars required; lossless fast paths ON by default). On `1× B70` Nano EXL3 (`T=1.0, top_p=0.95, top_k=0`), `DFlash-2` hits **`101.08` vs `84.66 tok/s` (`+19.4%`)** over MTP-K2 (`ndiff = 0`). On `2× B70 --tp 2` MXFP4, `DFlash-2` (`--draft-k 7`) is unlocked end-to-end with **`ndiff = 0`** and `4/4` passkeys (`4K` `137.9`, `36K` `110.3`, `128K` `84.4`, `256K` `75.2 tok/s`), but its layer-4 full attention scales $O(L)$ with context whereas native `MTP-K3` stays $O(2048)$ DSA sparse (`144.8` / `160.4` / `136.1` / `124.7 tok/s`), so native `MTP-K3` remains the default on `2× B70 --tp 2`.
