---
name: xe-serve-quant-finder
description: Use before downloading Hugging Face checkpoints — zero-shard compatibility inspection (xe_check_hf_quant.py), EXL3 mul1 vs mcg rejection, NemoChonk params.json validation, MTP/PLE/Engram sidecar matching, and GPU/RAM fit.
---

# xe-serve quant finder

> **Jump:** §1 Zero-shard inspector & 7 compatibility gates · §2 NemoChonk `params.json` · §3 Quality Pareto & `doctor` fit · §4 Public checkpoints & red flags

## 1. Inspect metadata before downloading shards

```bash
python3 tools/xe_check_hf_quant.py <hf_repo_or_local_dir> [--vram-gb 32 --gpus 2 --ram-gb 64 --disk-gb 500 --json]
```

Reads only `config.json`/`params.json`, `quantization_config.json`, and safetensors index headers:
1. **Family:** `model_type` (or NemoChonk `params.json`) must match one of the 12 engines (incl. `muse_glimmer` / `muse_glimmer_text`); never trust repo titles.
2. **EXL3 codebook:** `quant_method: exl3` + **`codebook: mul1`** only (`mcg` and `3inst` fail closed).
3. **Tensors & bitrates:** matching `.trellis`, `.suh`, `.svh`, `.mul1` groups; routed experts in `{2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0}` bpw.
4. **MTP / DSpark:** require **both** `mtp.*` tensors and `mtp_bits` (omit `--dspark` / `--mtp-k` when `mtp.*` is absent).
5. **Qwen4 PLE:** bundled `ngram_embedding.safetensors` must declare `format=exl3_ngram_trellis, codebook=mul1`; otherwise pair external exact `LM4` / `INT8` / `BF16` PLE (never count-pruned).
6. **DeepSeek Engram:** match `1214`↔`1214` and `1017`↔`1017` external FP8 shards (`model-00047/00048-of-00048.safetensors`, `~189 GiB`); never mix releases.
7. **`KroQ` (`KRQ1`/`KRZ1` canonical; legacy `XEV4`/`XEZ4` compat):** require `quant_method` in `{kroq, kroq_v1, xefitq_v4p1, xefitq_v4}` (or `kroq_version`), valid `uint32[12]` `KRQ1` (`0x3151524B` LE, `wire_ver=1` or `41`) or legacy `XEV4` (`0x58455634`) headers (`n16 ∈ [24, 96]`, `state_bits ∈ {16, 18}`, `hdr[9]` bits `[23:16]` bijection with `0xFF` sentinel for `n16 ∈ [88, 96]`, `codebook_id ∈ {0,1,2,3}` with `3` only at `<= 2.25 bpw`; explicitly reject broken magic `0x34564558` `"4VEX"`), `FLAG_SUH_IS_FP16` (`1 << 10`) set whenever non-unit `in_scales` are folded into FP16 `suh`, `warped_lut_s8` absent when `FLAG_ZEROSLM_3600` is set, and `KRZ1` (`0x315A524B`) / legacy `XEZ4` (`0x58455A34`) `row_tier_block_prefix` present when using Zipf-MCKP tied `embed_tokens`/`lm_head`. Count **all** bytes (metadata + Zipf tables + alignment + safetensors header) when comparing `effective_bpw`. See `docs/KROQ-GUIDE.md`.

## 2. Mistral 5 / NemoChonk `params.json` rules (`Nano 95B` & `Flash 422B`)

Consolidated `params.json` + Tekken v15 (`src/nemochonk_config.hpp`): `dim % 128 == 0`, `tied_embeddings: false`, `nope: "nope"`, `ffn_type: "squared_relu"`, `num_residuals: 3`, `wide_embedding: false`, DSA `n_kv_heads: 1, head_dim: 256` (`dsa.head_dim: 128, rope_head_dim: 0, match_nope: true`), GDP `dk: 128, dv: 64, conv: 4, H: 3, output_gate: "mamba2", decay.activation: "softplus"`. Shortcut Latent **MXFP4** (`0.53125 B/wt`) experts + **FP8 `1×32 UE8M0`** dense/GDP/DSA (`Nano 95B` `~58 GiB`, `1M` KV `5.16 GiB`; `Flash 422B` `~241 GiB`, `1M` KV `7.73 GiB`).

## 3. Quality Pareto & `xe-serve doctor` fit

Prefer held-out KL/Top-1 vs BF16, `-cc 4096` calibration on hybrid/sparse models (Qwen4 sparse QSA starts at `pos 2051`), `>= 2.5 bpw` outer MoE layers, `tools/xe_census.py` `effective_bpw` after download, and real model-card sampling (`T > 0`, thinking state recorded; greedy `T=0` only for `ndiff = 0`). For a quant candidate, run the separated regimes in `python3 tools/xe_matched_bench.py run --url http://127.0.0.1:8000/v1 --suite mixed,gsm8k,copy,context --auto-512` (5-domain mixed headline, 20-problem GSM8K-style and copy-lookup code-edit kept separate, cold `4K→256K+` context curve with `cached_tokens == 0` enforced; flagship `--auto-512` enforces `T=1.0/top_p=0.95/512 tok/3 repeats/thinking on/copy off/cached-0`) and prove speculative paths preserve the target distribution with `tools/xe_matched_bench.py spec-proof` (greedy token `ndiff = 0`, seeded `T > 0` agreement, top-K logprob KL + JS divergence, acceptance, first-token TV, crisp PASS/FAIL table). These matched real-sampling runs are the evidence; `xe-serve serve --model <dir>` auto-profiles the checkpoint (`--no-auto` disables) and serves the built-in `/ui` chat page. Map host fit via `xe-serve doctor --model <dir> --json`:

| Hardware | RAM | Best first checks (NVMe required for offload; SATA = resident only) |
|---|---:|---|
| B570 `10 GB` / B580 `12 GB` | `16–32 GB` | Gemma-4 `12B` EXL3; Qwen4 `EXL3-v3-12GB` or `3.17`/`3.65` (`--moe-host-gb 14` on `32 GB`) |
| Pro B50 `16 GB` / B60 `24 GB` | `32–64 GB` | B50: Qwen4 `v3-16GB`, `3.65` (`host 14`), `4.17` (`host 16`) · B60: Qwen4 `4.17` resident, Qwen3.8 `27B` |
| `1×` / `2×` Pro B65/B70 `32 GB` | `64–128 GB` | `1×`: Qwen4 `4.17`, `180B`, DeepSeek `2.5` · `2×`: NemoChonk `95B --tp 2`, GLM-5.3 `2.5`, DeepSeek `2.5/2.9`, `180B --tp 2` |
| `2× B70 + 1× B580` / `4×–8× B70` | `64–256 GB` | `76 GB`: unified `--pp auto --devices 0,1,2` or split fleet · `4×–8×`: NemoChonk Flash `422B --pp auto` |

## 4. High-value public checkpoints & red flags

- **DeepSeek-V4.1 `1214`:** `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000` (`2.5 bpw`, `171.4 + 189 GiB` Engram + `3 bpw` DSpark) · `...-EXL3-v3-2.9bpw` (`199 + 189 GiB`) · `joaosump/...-EXL3-2.25bpw` (`150 + 189 GiB`, **no `mtp.*`**).
- **Qwen4-35B-A3B EXL3 v3 (`Mia-AiLab/...-EXL3-v3-*`):** `12GB`/`16GB`/`3.0bpw`/`3.5bpw`/`24GB` (bundle vision, MTP, `exl3_ngram_trellis`).
- **Mistral 5 / NemoChonk:** `NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL` (`58 GiB`) · `...Flash.422BA24B.MXFP4-MiSTRAL` (`241 GiB`).
- **Red flags:** missing `quantization_config.json`, `codebook: mcg|3inst`, `mtp_bits` without `mtp.*`, unverified `1214`/`1017` Engram match, missing NemoChonk `params.json`, disk quotes omitting PLE/Engram, `0x4B000000` custom bias shaders, `codebook_id=3` above `2.25 bpw`, broken `0x34564558` (`"4VEX"`) magic, `KRQ1`/`XEV4` checkpoints omitting `svh`/`suh`/`g_scale` or binarizing `suh` when `in_scales != 1` (requiring `FLAG_SUH_IS_FP16`), `total_model_bytes` quotes hiding Zipf index/scale/header bytes, greedy `T=0` speed marketing, mixed-regime headline numbers (GSM8K-only / copy-lookup / chat blended into one rate), undisclosed `top_k`/thinking/output length/concurrency or `T=0` vs `T>0` conflation, and speculative `ndiff = 0` claims with no `T > 0` seeded/KL distribution proof.
