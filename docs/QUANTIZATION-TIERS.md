# Quantization Tiers: KroQ, EXL3, MXFP4, XeBit & the Intel Arc Picker

`xe-serve` natively executes **`KroQ`** (*Kronecker-Fisher Quantization*, Apache-2.0, canonical **`KRQ1`/`KRZ1`** + legacy **`XEV4`/`XEZ4`** compat) as its flagship format across all **12 model engines**, alongside zero-conversion public **EXL3 (`mul1`)**, **MXFP4**, **INT4 QAT (`W4A8`)**, **FP8**, and **XeBit**.

- **Picking a KroQ tier or converting BF16 → KroQ:** see **[`KROQ-GUIDE.md`](KROQ-GUIDE.md)** (2-sided Kronecker-Fisher, `1/8 bpw` Bresenham, `Lever F`, `Zipf-MCKP`, `+0 B` Forward-KL healing, `0x3600` zero-SLM, `4 KiB` MoE slabs, verified `LFM3-1.7B` 6/6 wins at `4.0` & `3.0 bpw`, and cross-vendor `Intel Xe2` + `NVIDIA CUDA` receipts).
- **Picking an open public EXL3 (`mul1`) checkpoint:** see [`EXL3-CONVERSION-GUIDE.md`](EXL3-CONVERSION-GUIDE.md). All 4 XeBit tiers stay supported with zero regressions; all Qwen4 tiers share one PLE table repo ([`SergiioB/Qwen4-35B-A3B-PLE`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-PLE)). Per-card recipes: [`HARDWARE-SETUP-GUIDE.md`](HARDWARE-SETUP-GUIDE.md). Speeds: [`BENCHMARKS.md`](BENCHMARKS.md).

| Format | Best When... | Native Engines | Key Strengths |
|---|---|---|---|
| **KroQ** (`KRQ1`/`KRZ1`, `XEV4`/`XEZ4` compat) | **Flagship quality-per-byte (`2.5–4.0 bpw`)** or custom conversions | All **12** engines | 2-sided Kronecker-Fisher, `1/8 bpw` Bresenham (`37` rungs), `Zipf-MCKP` tied vocab, `0x3600` zero-SLM, `0 B`-pad `4 KiB` MoE slabs, `-13.2%..-14.26%` KL vs `EXL3-mul1 (KF-calib)` (`LFM3-1.7B` `4.0`/`3.0`) |
| **EXL3 (`mul1`)** | **Zero-conversion public Hugging Face checkpoints** | 11 engines | Largest existing HF catalog (`Qwen4`, `Muse-30B`, `NemoChonk`, `DeepSeek-V4.1`, `GLM-5.3`, `Gemma-4`); `92–94%` B70 kernel MBU |
| **MXFP4 / INT4 QAT / FP8** | **Official vendor-published quant checkpoints** | `NemoChonk`, `Muse`, `DeepSeek`, `GLM`, `Inkling-2` | Load upstream Mistral / Meta / DeepSeek / Zhipu weights unmodified |
| **XeBit (`4.3–8.6`)** | **Legacy Qwen4 / Qwen3.8 / NemotronH / Gemma-4 packs** | `Qwen4`, `Qwen3.8`, `Gemma-4`, `NemotronH`, `Llama` | Supported with zero regressions; `EXL3` and `KroQ` beat XeBit on quality-per-GiB |

Peak GDDR6 bandwidth: **B70 / B65 `608 GB/s` · B60 / B580 `456` · B570 `380` · Pro B50 `224`**.

<p align="center">
  <img src="assets/v015-27-quant-pareto.png" alt="27-checkpoint quantization Pareto comparison across EXL3, EXLR8, Unsloth GGUF, XeBit, FITQ, and ISTA on Qwen4-35B-A3B (log KL divergence in nats vs GPU decoder GiB)" width="100%">
</p>

## 1. Which format on which card (Qwen4-35B-A3B)

| GPU | Pick | Context | Evidence |
|---|---|---|---|
| **B570** (10 GB) | **EXL3 3.65** (quality) / **EXL3 3.17** (speed) or XeBit4.3 | `32K` | `VRAM-cap sim on B70` (`9.2 GiB`): `3.17` `94.18` / `123.66` MTP-K2; `3.65` `88.12` / `101.89`; Gemma-4 12B (`6.95 GiB` EXL3) fits resident |
| **B580** (12 GB) | **EXL3 3.65** (`-40%` coding KL vs XeBit4.3), **EXL3 3.17**, or XeBit4.3 | `128K` INT8 KV | Native `#43` / `#49` XeBit4.3 (`98–123` MTP). `VRAM-cap sim on B70` (`11.2 GiB`): `EXL3 3.17` `94.32` / `122.13` MTP-K2 (beats XeBit4.3 `91.92` / `119.66`); `EXL3 3.65` `89.51` / `110.57` (`4,861` slots) |
| **Pro B50** (16 GB) | **EXL3 4.17** (`--moe-host-gb 16`), **EXL3 3.65** (`14`), or XeBit4.3 (`14`) | `512K` INT8 live | Native `#74`: `103.7 tok/s`. `VRAM-cap sim on B70` (`15.0 GiB`): `4.17` `92.97` / `123.49` (`host 16`); `3.65` `89.63` / `115.65` (`host 14`); `3.17` `95.03` / `125.24` (`host 14`) |
| **Pro B60** (24 GB) | **EXL3 4.17** (default) or **EXL3 3.65** (max KV) / XeBit4.9 | `112–256K` | Native `#133` XeBit4.9 `105.1`. `VRAM-cap sim on B70` (`22.8 GiB`): `4.17` `18.32 GiB` (`+0.51 GiB` KV); `3.65` `15.33 GiB` (`5.35 GiB` KV, `125.1` / `181.5` MTP-K2) |
| **B65 / B70** (32 GB) | **EXL3 4.17** or XeBit4.9 / 6.1 | `1,048,576` (`k8v4`) | Native B70 `v0.15.0`; native B65 `#106` (`1,048,320` live) |
| **2× B60** (`--tp 2`) | EXL3 4.17 or XeBit6.1 Ultra | `256K` live | Native `#132` (`217.0 tok/s` DFlash-7 at `256K`) |
| **2× B65 / B70** (`--tp 2`) | EXL3 4.17 `--tp 2`, XeBit6.1 / 8.6 | `1M + Vision` | Native `2× B70`: `13,909` prefill (`4K`), `148.97` decode; `#77` `275.7` DFlash-7 |

## 2. EXL3 ladder (Qwen4-35B-A3B, `turboderp/Qwen4-35B-A3B-exl3`)

| Checkpoint | GPU GiB | Net KL prose / code / math / agentic / multilingual | Status |
|---|---:|---|---|
| EXL3 `4.17` (`4.17bpw_h5_ng8`) | `17.19` | `0.03225 / 0.04732` (same-harness WT2/Code ΔKL) | Run on `1× B70`, `2× B70`, `VRAM-cap sim on B70` (`24–32 GB` default) |
| EXL3 `3.65` (`3.65bpw_h5_ng8`) | `15.33` | `0.05688 / 0.07236` (`-40%` Code ΔKL vs XeBit4.3) | `VRAM-cap sim on B70`: B570 `88.1`/`101.9`, B580 `89.5`/`110.6`, B50 `89.6`/`115.7`, B60 `125.1`/`181.5` MTP-K2 |
| EXL3 `3.17` (`3.17bpw_h4_ng8`) | `13.40` | `0.09203 / 0.15793` | `VRAM-cap sim on B70`: B570 `94.2`/`123.7`, B580 `94.3`/`122.1` (beats XeBit4.3), B50 `95.0`/`125.2`, B60 `125.3`/`196.5` MTP-K2 |
| EXL3 `2.65` (`2.65bpw_h4_ng8`) | `11.18` | `0.16408 / 0.25320` | Measured KL; no speed run |

Larger rungs (`5.13`, `6.08`) have kernels but no `xe-serve` run yet. Quality on `1× B70` against BF16 logits: WikiText-2 KL `0.0599`, Code KL `0.1127` (prefill), `0.0584` / `0.0953` (sequential); convert new Qwen4 checkpoints with `4,096`-token calibration (guide rule 3).

### Mia-AiLab EXL3 v3 all-in-one Qwen4 series (packaging option)

These repos trade a larger download for convenience: bundled Vision + MTP + `9.84 GiB` `ngram_embedding.safetensors` (`exl3_ngram_trellis`). The GiB column is the decoder-weight fit target, not total repo disk size. Inspect first with `python3 tools/xe_check_hf_quant.py <repo> --vram-gb <N> --ram-gb <N>`.

| Repo suffix | Decoder target | Intended card fit |
|---|---:|---|
| `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-12GB` | `10.15 GiB` | 100%-resident design point for B580 `12 GB` |
| `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-16GB` | `12.03 GiB` | 100%-resident design point for Pro B50 `16 GB` |
| `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-3.0bpw` | `13.90 GiB` | quality/size middle rung |
| `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-3.5bpw` | `15.78 GiB` | higher-quality `16–24 GB` option |
| `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB` | `17.65 GiB` | 100%-resident design point for Pro B60/B70-class `24–32 GB` |

## 3. PLE table ladder (3 tiers, `0` extra VRAM)

| Table | Size | Needs | Use when |
|---|---:|---|---|
| `ngram_lm4_row128.bin` | `9.54 GiB` | 16–32 GB RAM | 16 GB RAM PCs, small downloads |
| `ngram_int8_row128.bin` | `19.37 GiB` | 32–48 GB RAM | Default |
| `ngram_bf16.bin` | `38.15 GiB` | 64+ GB RAM pinned (~0 speed cost) or `--ngram-residency nvme` | Lossless reference: `python3 tools/export_qwen4_ngrams.py --bf16-dir <dir> --out-dir <dir> --formats bf16` |

Never serve a lossy count-pruned table: on a public checkpoint it cost `46.4%` Code KL (`0.19152 → 0.35759`) with identical GPU weights.

## 4. XeBit 4-tier lineup (supported; `v0.5.0` eval, `n = 2,048` tokens per domain vs BF16)

| Tier | Eff. bpw | Weight VRAM (`12K` alloc) | WT2 KL ↓ | WT2 Top-1 / 5 / 10 | Code KL ↓ | Code Top-1 / 5 / 10 |
|---|---:|---:|---:|---|---:|---|
| **XeBit4.3** Compact | `4.293` | `16.24 GiB` (`16.98`) | `0.11106` | `85.99 / 98.93 / 99.56%` | `0.18396` | `90.82 / 98.73 / 99.37%` |
| **XeBit4.9** Standard | `4.906` | `18.74 GiB` (`19.48`) | `0.06581` | `89.16 / 99.66 / 99.95%` | `0.11622` | `92.58 / 99.46 / 99.76%` |
| **XeBit6.1** Ultra | `6.113` | `23.66 GiB` (`24.40`) | `0.05206` | `90.53 / 99.71 / 99.90%` | `0.10755` | `92.38 / 99.56 / 99.76%` |
| **XeBit8.6** Max (TP=2) | `8.555` | `32.22 GiB` (`17.84/GPU`) | `0.03194` | `91.55 / 99.80 / 99.95%` | `0.06848` | `94.09 / 99.51 / 99.85%` |

Audit any checkpoint: `python3 tools/xe_census.py <dir|gguf> --int8-runtime-head`. Do not rank these KL values against other harnesses or token slices. Runtime weights are `1.3–2.7 GiB` below disk size because `embed_tokens` stays in host RAM and `lm_head` + Hyper-Connections compress to INT8 at load.

## 5. Why EXL3, and what we closed

On `27` Qwen4 checkpoints from 6 families (batch 1, token-by-token vs BF16, prose + code) all `11` points on the quality-per-GiB frontier between `10.2` and `25.05 GiB` are trellis formats; no XeBit checkpoint is on it. At about 4 bits on real expert weights EXL3 reaches `23.67–23.70 dB` at `4.07–4.09 bpw`; XeBit reaches `22.17–22.22 dB` at `4.27–4.31 bpw` (about `0.45 bpw` in EXL3's favor, derived). EXL3 sits `0.41 dB` below Shannon, so a new codec could cut KL by about `9%` at best.

| Closed idea | Measured | Verdict |
|---|---|---|
| Per-expert bits from routing popularity | `0 / 72` cells pass the `+0.25` bit gate (median `+0.0244`) | Closed |
| Data-free 4-bit spine | `+0.0348` prose / `+0.0717` code raw KL | Closed |
| 5-bit spine (calibrated) | `-13.8%` decode, `-24.7%` prefill at `4K` vs 8-bit (`1× B70`, `n=3`) | Keep spine `>= 6 bpw` |
| Shared low-rank basis across experts | Cosine `0.0000` on `up`/`down` | Closed |
| Lossy pruned PLE tables | `+46.4%` Code KL (above) | PLE stays exact |
| Own trellis codebook | `<= +0.15 dB` at 4 bit | Deferred |
| Spine dither | Layer-0 GDN drift `+16%`, `-1.6 dB` | Closed |
| `XE_MOE_CPU_COLD` for EXL3 | `96.6%` hit rate but `70.03–72.15` vs `86.31 tok/s` (`VRAM-cap sim on B70`) | Stays off; outside `ndiff = 0` |

## 6. DeepSeek-V4.1-Flash EXL3 ladder (`1214`)

All sizes below exclude the matching external FP8 Engram shards (`~189 GiB`) unless the row says "total disk". Never mix `1214` and `1017` Engram shards. Inspect before downloading: `python3 tools/xe_check_hf_quant.py <repo> --vram-gb 32 --gpus <N> --ram-gb <N>`.

| Checkpoint | Model size / total disk | DSpark | Best hardware fit |
|---|---:|---|---|
| `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000` (`2.5 bpw`, `mul1`) | `171.4 GiB` / `~365 GiB` | **Included: `3 bpw` `mtp.*`** | **Best all-around sweet spot:** `1×/2×/4×` Pro B70-class `32 GB` cards + `64–128 GB` RAM + NVMe |
| `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` | `199 GiB` / `~390 GiB` | Included | Maximum quality for `128 GB` RAM or `2×–4×` `32 GB` cards |
| `joaosump/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw` | `150 GiB` / `~340 GiB` | **No `mtp.*`** | Smallest `1214`; launch without `--dspark` |

Copy-paste sweet-spot download:

```bash
hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000 --local-dir ~/models/dsv41-1214-2.5
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --include "model-00047-of-00048.safetensors" "model-00048-of-00048.safetensors" "config.json" "inference/*" \
  --local-dir ~/models/dsv41-1214-engram
```

Example `2× 32 GB` + `64 GB` RAM launch (use `--moe-host-gb 36` on a desktop or up to the formula `RAM - 24 GiB` headless):

```bash
xe-serve serve --model ~/models/dsv41-1214-2.5 --engram-dir ~/models/dsv41-1214-engram \
  --pp auto --devices all --moe-host-gb 36 --max-seq 131072 --dspark 5 \
  --moe-hot-profile ~/.cache/xe-serve/dsv41.xeh1 --compact-threshold 0.85
```

## 7. KV and state compression (`1× B70`)

| Knob | Ratio | Notes |
|---|---:|---|
| `--kv-quant bf16` (default) | `1.0×` | Exact reference |
| `--kv-quant int8` | `~2.0×` | Default for `64K–256K` and 10–16 GB cards |
| `--kv-quant k8v4` | `~2.6×` | `1M` on one 32 GB card (`--max-concurrent 1 --no-vision`); XMX prefill `10,261` (`8K`) / `9,917` (`32K`) / `9,366` (`64K`) tok/s |
| `--kv-quant int4`, `manifold_2b..5b` | `~3.1×–7.5×` | Extreme compression |
| `XE_GDN_SSTATE=bf16` | `2.0×` state | `60 → 30 MiB/slot`; `+5.1%` decode at `65K` |

## 8. Add-ons

- **Vision:** `qwen4_vision.safetensors` (`851.8 MiB`) ships in every XeBit repo. `--vision` costs `+1.0 GiB`; `--vision-residency ram` keeps it in host RAM (`+72 ms/image`). Upstream EXL3 repos embed `F16` vision, which `xe-serve` auto-disables; pass a BF16 sidecar for images.
- **DFlash-2:** `xe-serve addon install dflash` (Apache-2.0, not bundled), up to `--max-concurrent 16`.
- **Looped adapter** (`--loop`, experimental, MIT): `+0.2 GiB`; `T=3` runs `60.19` serial / `123.90 tok/s` DFlash-K7 (`v0.5.0`, `1× B70`).
- **No Battlemage GPU, Windows, or several PCs:** see [`CASCADIA.md`](CASCADIA.md). `ngram_int8_row128.bin` works in both engines; `LM4` is `xe-serve` only.
