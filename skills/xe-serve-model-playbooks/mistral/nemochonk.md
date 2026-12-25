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
8. **Long-context (`4K -> 256K -> 1M`) DSA prefill & EXL3 offload fast paths (`0 B` spill `bmg_g21`/`bmg_g31`):**
   - `nc_dsa_idx_score_fp8_xmx_bm` (`32Q×128K` L2-ordered XMX DPAS FP8 indexer + transposed bank-conflict-free `Q_slm` + fused 8-key causal `block_max`) paired with mathematically exact 2-stage `nc_dsa_topk_blockmax` (`8`-bank SLM histograms `hist[8][256]`, ascending `surv[4096]` compaction with exact fallback), gated on `seq_len > 8 * topk` (`> 16,384`, where Stage-1 pruning activates; `XE_NC_NO_BLOCKMAX_TOPK=1` rollback).
   - **Crossover law for FP8 MQA prefill (`<= 80K` vs `> 80K`):** below the `s_w_bf16` scratch cap (`seq_len * 512 <= s_w_bf16_elems`, `~80K` tokens), amortizing one BF16 KV dequant (`k_dsa_kv_dequant_bf16` + `k_dsa_attn_bf16_xmx`) beats inline FP8 unpack by `~730 ms` at `36K` (`6,240` vs `5,506 tok/s`); strictly above the `~80K` cap, `nc_dsa_mqa_attn_fp8_xmx_prefill_v2` (8-SG direct-FP8 `528 B/row`, `32` keys/iter, zero `K_slm`) replaces the legacy 4-SG `K_slm` fallback and eliminates the `80K` cliff (`XE_NC_NO_FP8_ATTN_V2=1` rollback).
   - `50/50` TP2 sharding of the replicated DSA indexer + top-K across ranks via `tp2_exchange_bytes` (P2P BCS + Host-USM relay under `XE_TP_NO_P2P=1`; `XE_NC_NO_TP_IDX_SHARD=1` rollback) + `64 MiB` resident (`!tier.active`) indexer score buffer (`64` rows @ `256K`). Note: default `--tp 2` prefill uses lossy `INT8` P2P all-reduce (`nc_tp_i8_collectives`), so use `XE_NC_TP_I8_AR=0` (or `XE_TP_NO_P2P=1`) when cross-checking strict rank-symmetric greedy parity.
   - Double-buffered device `s_x3_ids` on async dual-stripe EXL3 offload prefill, fused `k_x3_expert_rot` on EXL3 offload `x3_run_wave`/`x3_run_tiles`, and 2D-batched `run_topk64_overflow_rows` for real-sampling verify batches.

## 3. Fail-closed Nano vs Flash `params.json` differences (`src/nemochonk_config.hpp`)

- **Router bias space:** Nano = `"score"` (`router_bias_on_logits = false`); Flash = `"logit"` (`true`).
- **`shortcut_moe_pos1`:** MoE weights live at `layers.<mixer_sublayer>.*` while Dense FFN (`-`) lives at `layers.<ffn_sublayer>.*`.
- **MTP:** Nano `mtp.shortcut_moe = true` vs Flash `false`; MTP DSA KV is always **BF16** (`mtp.dsa.fp8_kv_cache = false`), unlike main FP8 DSA KV.

## 4. Verified `2× B70` receipts (`T=1.0, P=1.0, min_p=0.005`), scaling (`1× → 8×+`) & dead ends

- **Nano `95B` MXFP4 (`2× B70 --tp 2`, resident `25.5 GiB/GPU`, `--mtp-k 3`, `T=1.0, P=1.0, min_p=0.005`, cold `cache_n=0`):**
  - **Long-context DSA prefill AB/BA (matched same-binary rollback vs new default):** `4K` (`4,119` tok) `5,837` vs `5,653 tok/s` (`137.4 -> 148.8 tok/s` decode), `36K` (`36,454` tok) `5,897 -> 6,241 tok/s` (**`+5.8%`**, `133.9 -> 143.4 tok/s` decode), **`128K` (`136,689` tok) `3,704 -> 5,135 tok/s` (`+38.6%`, `-10.29 s`, `122.6 -> 132.4 tok/s` decode)**, **`256K` (`261,974` tok) `2,529 -> 4,376 tok/s` (`1.73×` / `+73.0%`, `-43.71 s`, `122.8 -> 129.2 tok/s` decode)**; `128K` and `256K` passkey retrieval exact, `36K` CLI `--greedy --mtp-k 0` `ndiff = 0/32` on both P2P and `XE_TP_NO_P2P=1`.
  - **Short-context & batch receipts:** coding decode **`163.3–172.2 tok/s`** (`110K` NIAH `3/3`, `ndiff = 0`); **`v0.19.0` `--max-concurrent 16` (`#368`)** reaches **`244.75 tok/s`** (`2.70×` vs `C=1`, `16/16` exact); **signed-shift MXFP4 SWAR unpack (`#397`)** lifts `M=1` expert kernels `1.13–1.17×` and E2E `--tp 2` serial **`102.40 → 105.88 tok/s` (`+3.4%`)**, `12.4K` prefill **`6,439 → 6,618 tok/s` (`+2.8%`)**, byte-identical.
- **Nano `95B` EXL3 `3.12 bpw` (`2× B70` & `1× B70`, `v0.19.0`, `T=1.0, P=0.95, K=0`, `#399`/`#393`/`#245`):** GPU-resident EXL3 slabs + GPU-side planning (`nc_exl3_plan_small`/`nc_exl3_pair_slots`/`nc_exl3_expert_rot_f16`, `XE_NC_X3_TIER=1` rollback), certified GPU top-64 nucleus sampling on speculative rounds, and default `2,048`-row non-TP resident prefill chunk (`--ep 2` remains fail-closed on EXL3):
  - **`--tp 2` plain:** `4K` prefill **`3,878.97 → 6,681.21 tok/s` (`+72.2%`)**, decode `108.45 tok/s` (`102.88` @ `4K`).
  - **`--tp 2 --mtp-k 2`:** **`136.09 tok/s`** (`+32.0%` vs `103.09`; `127.39` @ `4K`, **`+52.4%`**) · **`--mtp-k 3`:** `112.94 tok/s` (`+33.3%` vs `84.73`; `120.20` @ `4K`, `+69.4%`).
  - **`--pp auto` (`2,048` chunk):** plain `4K` prefill **`5,048.02 tok/s`** (`+52.5%` vs baseline, `+6.5%` AB/BA vs `1024`; `16K` `6,294.23 tok/s`, `+11.2%` vs `1024`), **`--pp auto --mtp-k 2` `118.67 tok/s`** (`+35.6%` over plain `87.49`).
  - **`1× B70` 3-tier LRU (`--moe-host-gb 24 --mtp-k 2`):** `108.37 tok/s` (`100.25` @ `4K`, `2,369.20` prefill, `27.65 GiB` VRAM + `9.50 GiB` RAM); Pixtral EXL3 Vision `4/4` exact on both `--tp 2` & `--pp auto`; all greedy checks `ndiff = 0`.
- **Adaptive MTP=2 & EOS hardening (`#392`):** occupancy-gated adaptive MTP keeps speculative drafts active without starving shared slots and enforces the universal accepted-draft-EOS contract (`ndiff = 0`).
- **Flash `422B` (`2× B70 --tp 2 --moe-host-gb 42 --mtp-k 3`):** prefill `312.9` (`4K`) → **`943.2`** (`32K`) → **`1,010.5 tok/s`** (`64K`); decode **`7.60`** GPU-only default / **`11.34 tok/s`** opt-in `XE_MOE_CPU_COLD=1` (`+49.2%`), `16K` warm prefix TTFT **`26.8×`** (`79.4 -> 2.96 s`); scales `1× → 8×` via `--pp auto --devices all` (`event_host_reset()` before P2P signal; `8× B70` = 100% VRAM resident).
- **Dead ends:** `4×4` interleaved `64×128` MoE XMX (`202` vs `171 ms` `8×2`), `INT8 W8A8` MoE XMX, `32.9 KiB` double-buffered SLM, `2` WGs/head GDP WY, `K_slm` DSA round-trip, `--moe-host-gb > 44` on `64 GB` RAM, SMT spin oversubscription, and `reasoning_effort="off"` on WebGL2/shader demos.
- **Tests:** `test_nemochonk_cpu`, `test_nemochonk_tokenizer_cpu`, `test_nemochonk_tokenizer.py`, plus **`xe-serve-contracts §8`**.

## 5. Pixtral vision (`src/nemochonk_vision.*`, optional `kernels/nemochonk_vision.cl`)

- **Encoder:** `30` layers, `D=2048`, `16x128` heads, SwiGLU `6144`, patch `14`, 2D RoPE (`theta=1e4`; interleaved complex pairs: first `32` angles `row*f[0::2]`, last `32` `col*f[1::2]`), RMSNorm `eps=1e-5`, no biases. Projector: `pre_mm_projector_norm` -> `2x2` unfold merge (`c*4 + dy*2 + dx`) -> `merging_layer [D, 4D]` -> adapter `w_in` -> GELU-tanh -> `w_out`, giving `text_dim`-wide rows.
- **Preprocessing must match `mistral-common` exactly:** downscale by `max(w,h)/1540` with Python `round` (half-to-even), grid `cols = (w-1)//28 + 1`, OpenCV `INTER_CUBIC` float resize (`A = -0.75`, half-pixel, replicate border), RGBA over white, CLIP mean/std. Layout `([IMG] x cols + [IMG_BREAK]) x rows`, with the final token `[IMG_END]`.
- **Embedding injection:** `NemoChonkPipeline::set_embed_overrides` replaces `[IMG]` rows at every prefill embed site (bb==0 single-shot, replay `stage_embed_tokens_pinned`, wide 3-tier strips at `start_pos + t0`). MTP and decode sites stay token-only. The prefix-cache key swaps `[IMG]` ids for negative image-content-hash ids, while MTP keeps real ids.
- **BF16 sensitivity:** the 30-layer ViT turns a few tokens per image into outliers under BF16 activations (cosine `< 0.5` against FP32) in both this encoder and a torch-style BF16 forward. Gate on the median cosine, not the minimum.
- **`v0.19.0` XMX Vision, Pixtral EXL3, 4-slot Multimodal & MXFP4 SWAR (`1× B70`, `ndiff = 0`):** `256-GRF` Pixtral XMX FlashAttention (`ncv_attn_d128_xmx_bf16`, `#265`) cuts image encoding **`0.95 s → 0.49 s` (`1.93×` VRAM)** and **`1.14 s → 0.69 s` (`1.64×` RAM)** with automatic scalar fallback on older packs; native **Pixtral EXL3 `mul1`** loads directly from HF EXL3 checkpoints (`#359`, expanded to BF16 at load, same `ram`/`vram` residency); **4-slot single-GPU multimodal** (`--max-concurrent 2..4 --vision`, `#360`) shares the encoder and image cache across up to 4 concurrent slots (TP/EP/PP unsupported in this mode); branch-free `2×E2M1→INT8` MXFP4 SWAR lifts `16K` prefill **`2,696 → 2,928 tok/s` (`+8.6%`)**.

- **DFlash-2 (`#402`, `1× B70` Nano EXL3):** pass `--dflash2 <dir>` (zero env vars required; lossless fast paths ON by default, `101.08` vs `84.66 tok/s` **`+19.4%`** over MTP-K2 at `T=1.0, top_p=0.95, top_k=0`, `ndiff = 0`).
