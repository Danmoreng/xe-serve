# xe-serve Benchmarks

Native Level-Zero C++20 engine for Intel Arc Xe2. Every `tok/s` here uses **real model-card sampling** on real workloads; `--greedy` is used only for `ndiff = 0` parity. Each row names its hardware, build and sample count. Measure your own before/after with `xe-serve bench` or `python3 tools/xe_release_bench.py`.

For a matched-conditions suite with separate regimes, use `python3 tools/xe_matched_bench.py run --url http://127.0.0.1:8000/v1 --out matched.json --md matched.md`: the headline comes only from the cold 5-domain mixed suite (Math, Code, Tool, Prose, Chat), while the 20-problem GSM8K-style suite and the copy-lookup code-edit suite are reported in their own labelled sections, plus a cold `4K -> 16K -> 32K -> 64K -> 128K -> 256K+` prefill/decode curve. Add `--auto-512` for the flagship protocol (`T=1.0, top_p=0.95, max_tokens=512, repeats=3, thinking on, copy lookup off`) with an explicit `cached_tokens == 0` pass/fail receipt check. `python3 tools/xe_matched_bench.py spec-proof --serial-url ... --spec-url ...` checks greedy `ndiff = 0`, seeded `T > 0` agreement, top-K log-probability KL + Jensen-Shannon divergence, speculative acceptance, and first-token total variation between serial and speculative endpoints, with a per-check PASS/FAIL table.

> **Quality-first benchmark policy (when comparing against other engines):**
> - **No artificial headlines:** We never publish greedy (`temp=0`), thinking-off, or maximum-acceptance copy-lookup numbers as headline throughput. Every figure reflects normal model-card sampling settings you actually get in real use across `4K–256K` context curves.
> - **Lossless speculative decoding (`ndiff = 0`):** Turning on speculative decoding (`DFlash-2`, `Glimpse`, `MTP`, `DSpark`, `SoloSpec`) does **not** change responses compared to drafts-off.
> - **EXL3 (`mul1`) quantization quality over plain INT4/GPTQ:** Standard group-wise post-training INT4/GPTQ is simpler to run fast, but sacrifices BF16 fidelity. `xe-serve` runs public Hugging Face **EXL3 (`mul1`)** (Hadamard rotation + trellis quantization) natively across 9 model families for much lower KL divergence at the same `~4 bpw` footprint, alongside official vendor QAT INT4 / FP8 / MXFP4 formats.
> - **Quality beats raw `tok/s`:** We measure KL divergence vs FP16/BF16, `100%` NIAH recall up to `256K`, and full unlimited-token (`200K`) output evals on [`xecores.com`](https://xecores.com). Speed levers that compromise output quality (such as lossy `W4A4` on logit-softcapped models) or regress in live AB/BA testing are intentionally left out of defaults.

<p align="center">
  <img src="assets/v017-release-overview.png" alt="xe-serve v0.17.0 release overview: 4K to 256K real-sampling scaling across Qwen4, Mistral 5 NemoChonk 95B, and Meta Muse Glimmer 1.5 30B plus all 10 model families" width="100%">
</p>
<p align="center">
  <img src="assets/v017-systems-breakthroughs.png" alt="xe-serve v0.17.0 systems architecture and multi-GPU / KV / XMX breakthroughs" width="100%">
</p>

## Automated Community & Agent Submissions (`xecores.com/results`)

Instead of opening free-form GitHub issues, contributors and coding agents can submit structured, schema-validated real-sampling benchmarks and quantization-viability checks directly to **[https://xecores.com/results](https://xecores.com/results)** using the built-in pure-C++20 **`xe-serve bench`** subcommand (zero Python runtime; auto-discovers model, engine version, topology, and Intel Arc GPU from `/health` + Level-Zero), or via the cross-engine standard-library runner (`https://xecores.com/xecores-runner.py`, zero `pip` packages, for `vLLM` / `SGLang` / `llama.cpp` or older prebuilt binaries):

### 1. Run & submit a benchmark (humans & coding agents)

> **Agent rule:** Never benchmark or upload unprompted. Always confirm with the user before starting a timed run or passing `--submit`. Omit `--submit` for a 100% offline run that writes `xecores-results.json` + its SHA-256 locally.

```bash
# 1. Start xe-serve locally with your card's recommended flags (move desktop monitors to the iGPU when possible)
xe-serve serve --model ~/models/Qwen4-35B-A3B-EXL3-3.65bpw \
  --ngram-table ~/models/ngram_lm4_row128.bin --moe-cache-slots auto --moe-host-gb 14 \
  --mtp-weights ~/models/qwen4_mtp_1207_xebit4.safetensors --mtp-k 2 \
  --kv-quant int8 --max-seq 131072 --no-vision --port 8000

# 2. Run built-in C++20 closed-loop streaming profiles + deterministic NIAH/coherence check
#    (auto-detects model, version, topology & Intel Arc GPU; --submit sends to moderation queue)
xe-serve bench \
  --endpoint http://127.0.0.1:8000/v1 \
  --effective-bpw 3.65 \
  --kv-quant int8 \
  --drafter mtp-k2 \
  --concurrency c1,c4 \
  --prompt-tokens 4096,32768 \
  --output-tokens 128 \
  --credit "@your_handle" \
  --credit-url "https://github.com/your_handle" \
  --output xecores-results.json \
  --submit
```

*(Cross-engine or prebuilt `v0.17.0` binary fallback: `curl -fsSLO https://xecores.com/xecores-runner.py && python3 xecores-runner.py --engine xe-serve --endpoint http://127.0.0.1:8000/v1 --model Qwen4-35B-A3B-EXL3-3.65bpw --quantization exl3-mul1 --dtype bf16 --concurrency c1,c4 --check-viability --submit`.)*

### 2. What the automated pipeline enforces

- **Real sampling enforced (`temperature > 0`):** For `--engine xe-serve`, the runner targets `/v1/chat/completions`, defaults to `temperature=1.0`, and both runner and server reject `temperature <= 0` fail-closed (no greedy `temp=0` speed inflation).
- **Quantization viability (`--check-viability` & `quant_viability`):** Runs a deterministic passkey Needle-in-a-Haystack retrieval check (`niah_pass`) and non-loop coherence check (`coherence_pass`), recording `effective_bpw` (`1..16`, compute via `python3 tools/xe_census.py <dir> --int8-runtime-head`), `topology` (`1x | tp2 | tp4 | pp_auto | ep2`), `kv_quant` (`bf16 | int8 | int4 | k8v4 | manifold_2b | manifold_s4d2b | manifold_3b..5b`), `drafter`, `accept_rate_pct`, `kl_vs_bf16`, and `--vram-cap-sim` (separating `--vram-cap` simulations from native card silicon).
- **Privacy & anti-spam handshake:** Local `--endpoint` URLs, `--api-key`, filesystem paths, hostnames, and raw client IPs are **never** included in the JSON payload. `--submit` fetches a single-use 15-minute challenge (`GET https://xecores.com/api/v1/challenge`, rate-limited per HMAC-hashed IP) and posts the payload (`<= 256 KiB`) to `POST https://xecores.com/api/v1/results`, validated against [`result.schema.json`](https://xecores.com/api/v1/result.schema.json).
- **Moderation & trust tiers:** Accepted runs return `HTTP 202` (`status: "pending"`, deduplicated by `run_id` and canonical `result_hash`) and appear on `https://xecores.com/results` once approved under three trust badges: **`Automated community`** (passed runner & schema validation) → **`Cross-confirmed`** (matched by an independent run) → **`XeCores reproduced`** (verified by a maintainer rerun).

### 3. Querying public results programmatically (for agents & scripts)

```bash
# Filter approved community & lab runs by engine, GPU substring, model substring, or concurrency (1,2,4,8,16,32)
curl -fsSL "https://xecores.com/api/v1/results?engine=xe-serve&limit=50"
curl -fsSL "https://xecores.com/api/v1/results?engine=xe-serve&gpu=B580&concurrency=1"
```

## 1. `v0.15.0` method

- **Native B70:** `1×` / `2× Arc Pro B70` (`bmg_g31`, `30.30 GiB` usable, `608 GB/s`), one GPU locked per run, `n=3` median over seeds `42, 43, 44` (`256K` and single-shot rows are `n=1`).
- **Sampling:** `T=1.0, P=0.95, K=20` (Qwen4, Gemma-4, Qwen3.8, Llama, Inkling-2); `K=0` on NemotronH.
- **`VRAM-cap sim on B70`:** `--vram-cap` simulations, never native B580 / B50 / B60 receipts.
- **Qwen4 EXL3** = `turboderp/Qwen4-35B-A3B-exl3` rev `4.17bpw_h5_ng8`. Kernel pack SHA-256 `3a5bae0fa52f925b40afb34d8e6af26b38f257ddabcde42064ac0357b42819ee` (`93` required files).

## 2. `1× B70`, Qwen4-35B-A3B, `--kv-quant int8`, prefill / decode `tok/s`

| Depth | EXL3 4.17 prefill | EXL3 decode | XeBit4.9 prefill | XeBit4.9 decode | `v0.14.0` XeBit4.9 prefill (cross-build) |
|---:|---:|---:|---:|---:|---:|
| 128 | `2,445.7` | `125.29` | n/a | n/a | n/a |
| 4K | **`11,570.3`** (`354.0 ms`) | `120.22` | **`12,101.2`** | `120.49` | `11,665` |
| 32K | **`10,879.2`** (`3,012.0 ms`) | `120.07` | **`11,088.0`** | `120.87` | n/a |
| 128K | **`9,919.6`** (`13,187.6 ms`) | `118.41` | not run | not run | n/a |
| 256K (`n=1`) | **`8,872.5`** (`29,516.9 ms`) | `115.50` | **`9,017.3`** | `117.18` | `7,353` |

XeBit4.9 has **zero regression** against `v0.14.0`: `4K` `+3.7%`, `256K` `+22.6%` (cross-build comparison). EXL3 and XeBit4.9 come from the same `a37d565` build.

| Mode, `1× B70` (short code prompt) | EXL3 4.17 | XeBit4.9 |
|---|---:|---:|
| Serial | `125.14` | `125.41` |
| `1207` MTP `K=2` | `219.39` | `233.17` |
| DFlash-2 `K=7` | `298.19` | `272.69` (peak `299.30`) |
| HTTP `C=16` plain, `XE_GDN_SSTATE=bf16` | `562.87` (`35.18`/slot) | `568.21` (`35.51`/slot) |
| HTTP `C=32` plain, `XE_GDN_SSTATE=bf16` | `582.53` (`18.20`/slot) | **`604.34`** (`18.89`/slot) |

`v0.14.0` XeBit4.9 `C=16` / `C=32`: `515.2` / `536.1` (`+10.3%` / `+12.7%` now). `1M` single-card fit (`--kv-quant k8v4 --max-seq 1048576 --no-vision --max-concurrent 1`): EXL3 `18.32 GiB` + `10.97 GiB` KV pool, `4K` prefill `11,214.3`, decode `116.36`.

**Quality (EXL3 4.17 vs BF16 logits).** Prefill: WikiText-2 KL `0.059919` (limit `0.0652`), Code KL `0.112708` (limit `0.1156`), top-1 `90.53%` / `92.53%`. Sequential: `0.058441` / `0.095273`.

**Parity (`ndiff = 0`):** MTP and DFlash `96/96` on both formats; `tests/release_smoke_matrix.py` `14/14` on EXL3 4.17.

## 3. `2× B70` (`--tp 2 --tp-collective-dtype int8`), Qwen4 EXL3 4.17

| Depth / mode | Prefill `tok/s` | Decode `tok/s` | Build |
|---|---:|---:|---|
| P2P `4K` | `13,908.7` (peak `14,582.9`) | `147.22` | `a37d565`, `n=3` |
| P2P `16K` | `15,410.0` (peak `15,934.5`) | n/a | `a37d565` |
| P2P `32K` | `15,502.4` (peak `15,653.2`) | `148.11` | `a37d565` |
| Host-USM (`XE_TP_NO_P2P=1`) `32K` | `14,926.4` | `151.12` | `a37d565` |
| P2P `128K` / `256K` | `14,223` / `12,219` | `142.5` / `136.0` | `1f3d32b` |

Serial `148.97` (peak `155.46`); `1207` MTP `K=2` `241.31` (peak `268.29`, `1.62×`); `ndiff = 0` on MTP (`96/96`) and P2P vs Host-USM (`64/64`). XeBit4.9 on `2× B70` (`v0.14.0`): P2P `13,145–13,899` prefill, Host-USM `13,066`.

## 4. All six model families on EXL3 (`1× B70`, `a37d565`)

| Family (checkpoint) | Prefill / decode `tok/s` | VRAM | Speculation, concurrency | Parity |
|---|---|---|---|---|
| **Qwen4-35B-A3B** (`4.17bpw_h5_ng8`) | `4K` `11,570` / `120.2`; `256K` `8,873` / `115.5` | `18.32` (`1M`) / `19.34 GiB` | see section 2 | MTP and DFlash `ndiff = 0` |
| **Gemma-4 12B** (`4.00 bpw`, `T=1.0 P=0.95 K=20`) | `4K` `2,422.7` / `56.82`; `32K` `1,984.4` / `47.43` (XeBit4 `4K`, `n=1`: `1,720.3` / `50.76`) | `6.95 GiB` (`M=512`) / `7.78` (`M=2048`) at `32K` vs XeBit4 `8.21` | DFlash `K=4` `88.53` (peak `101.68`) on code, `60.32` plain | DFlash `ndiff = 0` (`128/128`); Tier-2 prefix cache `5.39×`, `exact = True` |
| **Qwen3.8-27B** hybrid | `4K` `2,560.9` / `28.99`; `32K` `1,846.1` / `23.73`; `128K` (`n=1`) `889.3` / `17.79`; `256K` (`n=1`) `532.5` / `12.64` | `15.93` (`4K`) → `23.56 GiB` (`256K`) | Single stream | INT8 L2-Strip vs FP16 `ndiff = 0` (`96/96`); live prefix cache `8.06×` |
| **NemotronH 30B-A3B** (`K=0`) | `4K` `7,972.4` / `119.83` (XeBit4 `n=1`: `7,567.2` / `113.55`); `32K` `6,434.9` / `90.68` | `17.55` (`8K`) / `17.71 GiB` (`32K`) vs XeBit4 `18.46` | Chat `131.41` → DFlash-7 `160.77` | DFlash-7 `ndiff = 0` (`256/256`); `657/657` GPU verify checks |
| **Llama-3.1 8B** (`4.00 bpw mul1 hb6`, INT8 KV) | `4K` `4,734.0` / `94.66`; `16K` `2,040.8` / `67.67`; `32K` `1,141.3` / `50.08` | `5.64` (`4K`) → `9.51 GiB` (`C=16`) | Engine `C=16`: `791.19` (ctx `128`), `381.81` (ctx `4096`) | `ndiff = 0` (`128/128`); `C=16` vs `C=1` `ndiff = 0` |
| **Inkling-2** (synthetic `24L/128E` checkpoint) | CLI `4K` `302.2` / `60.80` | `11.71 GiB` weights | Engine `C=4` `166.57`, `C=8` `211.85` | CPU FP32 oracle: `5/5` top-1, `cos >= 0.999785`. Engine speed on that shape, not a trained model |

HTTP `serve` with `--max-concurrent > 1` is Qwen4-only by design; Gemma-4, Qwen3.8 and NemotronH serve one request at a time. NemotronH EXL3 ran from the CLI only. The NemotronH 5-prompt logit gate has a ±`0.03` FP32 summation-order sensitivity in `add_rmsnorm_bf16` that is identical on EXL3 and XeBit4.

**L2-Strip dense prefill** (dequant once into L2, one XMX GEMM; `bmg_g31` silicon only):

| Model | `4K` before → after | Other depths | Quality |
|---|---|---|---|
| Qwen3.8-27B (INT8) | `1,281.0 → 2,525.0` (`1.97×`) | `32K` `1,065.5 → 1,827.6`; `256K` `355 → 410.7` | KL `8.8e-4` / `1.3e-3` (limit `2.0e-3`) |
| Llama-3.1 8B (INT8 `auto`) | `3,196.0 → 4,576.0` (`1.43×`) | `16K` `1,707 → 1,994`; `32K` `1,035 → 1,133` | KL `1.06e-3` / `1.41e-3`; `ndiff = 0` |
| Gemma-4 12B (exact FP16 `auto`) | `2,037.7 → 2,327.4` (`+14.2%`) | `32K` `1,708.6 → 1,977.2` (`+15.7%`) | `3.7×` closer to `M=1` decode; opt-in INT8 `3,187.9` at `M=1024` |

Gemma-4 stays on exact FP16 because its 48 layers with BF16 residual and logit softcap amplify INT8 prefill noise past the KL gate.

## 4b. Mistral 5 / NemoChonk (`Nano 95B-A7B MXFP4` & `Flash 422B-A24B MXFP4`, `v0.16.1`)

All NemoChonk runs use real model-card sampling (`T=1.0, P=1.0, min_p=0.005, seed=42`) on native `1×` / `2× Arc Pro B70` (`64 GB` RAM, Gen4 NVMe); `--greedy` is used strictly for `ndiff = 0` serial vs MTP-K3 parity.

### Nano 95B-A7B MXFP4 (`58 GiB`) — `2× B70 --tp 2` (100% VRAM resident) vs `1× B70` (3-tier)

| Depth | `2× B70 --tp 2` Prefill (`tok/s`) | `2× B70 --tp 2` Decode / Step | `1× B70` (`--moe-host-gb 42`) Prefill (`tok/s`) | `1× B70` Decode (`tok/s`) |
|---:|---:|---|---:|---|
| `4K` | **`6,791.3`** (`603 ms`) | **`163.27–172.19 tok/s`** (MTP-K3 coding, `16.2 ms/round`) | `1,070.7` (`3.83 s`, cold) | `23.35` (cold) / `49.86` (warm opt-in CPU-Cold) |
| `8K` | **`6,544.8`** | `~16 ms/round` | — | — |
| `16K` | **`6,448.8`** | warm prefix cache `52.8×` TTFT | `2,629.2` (`6.23 s`) | `38.74` |
| `32K` | **`6,117.2`** | — | `2,772.1` (`11.82 s`) | `63.43` |
| `64K` | **`5,497.3`** | warm prefix cache `239.4×` TTFT | **`2,822.8`** (`23.22 s`) | **`66.01`** |
| `128K` | **`3,730.4`** | `110K` NiH `3/3` (`100%` exact) | — | — |
| `256K` | **`1,911.8`** | flat `15.3 ms/step` | — | — |

- **`[TS-MBU]` silicon utilization (`2× B70` Nano):** `lm_head` **`597.80 GB/s` (`98.32% MBU`)**, `dense_w1/w2` **`531.69 / 528.69 GB/s` (`87.45% / 86.96% MBU`)**, `gdp_wqkvgdb` **`525.50 GB/s` (`86.43% MBU`)**.
- **`--pp auto` (`2× B70` P2P pipeline):** `6,107.3 tok/s` (`4K` prefill, `first_tok` bit-exact). Scales cleanly across `4×` / `8×` GPUs.
- **Parity & controls:** `ndiff = 0` greedy serial vs `--mtp-k 3`, `XE_TP_NO_P2P=1` host-relay parity, and live `--thinking-token-budget 48` verified (`[THINK]` → forced `[/THINK]`, `95.37 tok/s`).

### Flash 422B-A24B MXFP4 (`241 GiB`) — `2× B70` (`64 GB` RAM + Gen4 NVMe, 3-tier)

| Depth / Mode | Prefill (`tok/s`) | Decode (`tok/s`) | Notes |
|---|---:|---:|---|
| `4K` (`--tp 2 --moe-host-gb 42`) | `312.9` (`13.09 s`) | `2.99` (cold 16-tok) | `first_tok = 1266` exact |
| `16K` (`--tp 2 --moe-host-gb 42`) | `642.2` (`25.51 s`) | `2.90` (cold 16-tok) | warm prefix cache `26.8×` (`79.4 → 2.96 s`) |
| `32K` (`--tp 2 --moe-host-gb 42`) | **`943.2`** (`34.74 s`) | — | zero swap, `first_tok = 1266` exact |
| `64K` (`--tp 2 --moe-host-gb 42`) | **`1,010.5`** (`64.85 s`) | — | zero swap, `bcs_ms = 30.3 ms`, `64K` NiH `1/1` exact |
| Warm coding (`--tp 2 --mtp-k 3`, GPU-only default) | — | **`7.60`** | default hardware policy (CPU-Cold OFF) |
| Warm coding (`--tp 2 --mtp-k 3`, opt-in `XE_MOE_CPU_COLD=1`) | — | **`11.34`** | `+49.2%`, `bcs_ms = 0.0 ms`, `77.2%` MTP accept |
| Warm coding (`--pp auto --mtp-k 3`, GPU / opt-in CPU-Cold) | — | `6.20` / `7.57` | general `N`-GPU P2P path (`4×`/`8×` GPUs scale linearly) |

## 4c. Meta Muse Glimmer 1.5 (`30B` Dense `INT4` QAT `W4A8` + Native 50L Vision + `DFlash-2`, `v0.17.0`)

All Muse Glimmer 1.5 throughput figures use **real model-card sampling (`T=1.0, P=0.95, K=64, seed=42`)**, exact QAT `W4A8` (zero lossy `W4A4`), native 50L Vision loaded (`1.57 GiB` VRAM), and `--kv-quant int4` on native `1×` / `2× Arc Pro B70`; `--greedy` is used strictly for `ndiff = 0` parity (`1×` `63/63`, `2× --tp 2` `63/63`, Vision `25/25`).

| Depth | `1× B70` Prefill (`tok/s`) | `1× B70` Serial | `1× B70` `DFlash-2 K=11` | `2× B70 --tp 2` Prefill (`tok/s`) | `2× B70 --tp 2` Serial | `2× B70 --tp 2` `DFlash-2 K=15` |
|---:|---:|---:|---:|---:|---:|---:|
| Short coding | `855.5` | `35.58` | **`70.13–137.49`** | `1,560.8` | `58.43` | **`87.10`** (`1×/2×` `ndiff=0` `63/63`) |
| `4K` | **`2,810.8`** (`1.46 s`) | `33.92` | **`58.53`** (`3.10 t/s`) | **`3,771.6`** (`1.09 s`) | `55.16` | **`108.84`** (`4.06 t/s`) |
| `16K` | **`2,502.4`** (`6.55 s`) | `32.72` | **`66.63`** (`4.10 t/s`) | **`3,501.1`** (`4.68 s`) | `50.90` | **`95.51`** (`4.10 t/s`) |
| `32K` | **`2,193.9`** (`14.94 s`) | `31.10` | **`114.31`** (`8.47 t/s`) | **`3,223.6`** (`10.16 s`) | `46.76` | **`186.53`** (`9.77 t/s`) |
| `64K` | **`1,760.8`** (`37.22 s`) | `28.36` | **`94.83`** (`9.07 t/s`) | **`2,769.1`** (`23.67 s`) | `42.16` | **`71.66`** (`4.34 t/s`) |
| `128K` | **`1,202.2`** | `24.21` | **`59.60`** (`8.47 t/s`) | **`2,122.3`** | `35.27` | **`112.81`** (`9.77 t/s`) |
| `256K` | **`724.9`** | — | **`36.25`** (`8.47 t/s`) | **`1,381.8`** (`189.7 s`) | — | **`77.54`** (`10.58 t/s`) |
| `1M` fit (`4K` prompt) | **`2,787.9`** | — | **`69.28`** (`19.15 GiB` total, `--no-vision`) | **`3,781.9`** (`BF16 KV`) | — | **`124.45`** (`15.10 GiB`/GPU) |

- **`--pp 2` (`2× Arc Pro B70`, wave pipeline, zero AllReduce):** `4K` `3,581.9` · `16K` **`3,834.2 tok/s`** (`4.27 s`) · `64K` **`2,922.8 tok/s`** (`22.42 s`).
- **`[TS-MBU]` silicon utilization (`1× B70`, `608 GB/s` peak):** `lm_head` **`572.47 GB/s` (`94.16% MBU`)**, fused `[mlp_gate|mlp_up]` **`554–560 GB/s` (`91.2–92.2% MBU`)**, `mlp_down` **`535–550 GB/s` (`88.1–90.5% MBU`)**; 52-layer `M=12` verify **`35.37 ms` GPU active** (`0.121 ms` gaps across `637` launches = `99.66%` busy).
- **Native 50L Vision, HTTP Prefix Cache, NIAH & EXL3:** 50L ViT (`1.57 GiB` VRAM, 0-spill `mg_vis_*` kernels) verified verbatim on non-square shapes + OCR (`"XE-SERVE 2026"`) and bar charts (`"ARC VRAM (GB)"`, `"B50:16"`, `"B60:24"`, `"B70:32"`), `25/25` `ndiff = 0` serial vs `DFlash-2`. Multi-turn HTTP `LineagePrefixCache` verified `3,226 / 3,243` (`99.48%`) cached (`2.05 s -> 0.62 s`, `3.30×` faster TTFT) alongside OpenAI Chat/Tools, Anthropic `/v1/messages`, and OpenAI `/v1/responses`. Needle-in-a-Haystack exact recall (`4/4` = `100%`): `8K` (`int4` KV, `3.28 s`), `64K` (`55,534` toks, both `int4` KV `30.93 s` & `bf16` KV `27.63 s`, `COBALT-NEBULA-84729` verbatim), and `256K` (`237,380` toks, `2× B70 --tp 2`, `int4` KV `161.73 s`, `QUARTZ-HORIZON-51904` verbatim). EXL3 `mul1` (`SharkQuant/Muse-Glimmer-1.5-30B-EXL3-5.0bpw` + `assistant-EXL3-5.0bpw`) format-verified with padded `lm_head` (`202112 -> 202048`) + softcap + 128-aligned `--tp 2` (live EXL3 GPU receipt coming next).

## 5. Card caps, Qwen4 (`VRAM-cap sim on B70`, `n=3`, `--kv-quant int8`)

| Cap (card) | Format | VRAM alloc | Serial | `4K` prefill | MTP `K=2` | `ndiff` |
|---|---|---:|---:|---:|---:|---|
| `9.2 GiB` (B570), `--moe-host-gb 14` | EXL3 `3.65` / `3.17` | `7.48` / `7.48 GiB` | `88.12` / **`94.18`** | n/a | `101.89` / **`123.66`** | `0` |
| `11.2 GiB` (B580), `--moe-host-gb 14` | EXL3 `4.17` / `3.65` / `3.17` / XeBit4.3 | `8.71 GiB` | `80.50` / `89.51` / **`94.32`** / `91.92` | `1,452` (`4.17`) / `2,950` (`XB`) | `95.94` / `110.57` / **`122.13`** / `119.66` | `0` |
| `15.0 GiB` (Pro B50), `--moe-host-gb 14` | EXL3 `4.17` (spills) / `3.65` / `3.17` | `12.51 GiB` | `43.40` / `89.63` / **`95.03`** | `598.5` (`4.17`) | `51.20` / `115.65` / **`125.24`** | `0` |
| `15.0 GiB` (Pro B50), `--moe-host-gb 16` | EXL3 `4.17` | `12.51 GiB` | **`92.97`** | n/a | **`123.49`** | `0` |
| `15.0 GiB` (Pro B50), `--moe-host-gb 14` | XeBit4.3 | `12.51 GiB` | `98.34` | `2,310.6` | `143.68` | `0` |
| `15.0 GiB`, 16 GB RAM PC, `--moe-host-gb 4` | EXL3 `4.17` / XeBit4.3 | `13.50 GiB` | `44.13` / `46.51` | n/a | n/a | `0` vs resident |
| `22.8 GiB` (Pro B60), 100% resident | EXL3 `4.17` / `3.65` / `3.17` | `18.32` / `15.33` / `13.40 GiB` (`3.48` / `5.35` / `7.29` KV) | `124.53` / `125.10` / **`125.31`** | `11,543.1` (`4.17`) | `175.21` / `181.47` / **`196.51`** | `0` |
| `22.8 GiB` (Pro B60), 100% resident | XeBit4.9 | `18.83 GiB` (`2.97` KV) | `125.66` | `11,409.2` | `198.66` | `0` |

EXL3 `4.17` routed experts are `15.15 GiB` (needing `--moe-host-gb 16` on Pro B50 to avoid `XEPK v1` NVMe spillover), while **`EXL3 3.65`** (`13.27 GiB` experts, `-40%` net coding error vs XeBit4.3) and **`EXL3 3.17`** (`11.40 GiB` experts, beating XeBit4.3 on the capped B580 plain & MTP-K2; a native B580 ties serial and is `6.5%` slower MTP-K2, `#148`) fit inside `--moe-host-gb 14` with `4,861` / `5,714` global GPU cache slots at `11.2 GiB`. On the B60 cap `EXL3 4.17` saves `0.51 GiB` (`+17.2%` KV) and `EXL3 3.65` unlocks `5.35 GiB` KV (`+54%`). B60 prefill at `32K` / `128K`: EXL3 `4.17` `10,463.6` / `9,566.6`, XeBit4.9 `10,438.6` / `9,494.5`. `--prefill-layer-slice 2` `p99` TBT: EXL3 `81.35 → 14.12 ms` (`5.76×`), XeBit4.9 `77.11 → 14.32 ms` (`5.38×`).

## 6. Community native receipts

| Card | Issue, author, version | Result |
|---|---|---|
| **1× B70** | `#191` `@ljedrz` (`ASRock`, `230W` / `275W` / `190W` envelopes) | **EXL3 `4.17`** (`4K → 32K → 128K → 256K` INT8 KV): `230W` prefill **`12,195 → 10,353 → 9,144 → 8,138`** · **`131.0`** serial / **`174.3`** MTP-K2 / **`190.6`** Glimpse v1 (`125.7 → 119.8` serial and `184.4 → 182.5` MTP-K2 across `4K → 256K`, `C=8` **`393–410 tok/s`**) |
| **1× B70** | `#201` (anonymous) | **EXL3 `5.13`**: **`10,982`** INT8 / **`9,104`** `k8v4` `19K` prefill · **`127.95`** serial / **`154.18`** MTP-K2 · `C=8` **`332.40 tok/s`** |
| **1× B70** | `#147`, `v0.14.1` | XeBit4.9: `135.16` serial · `188.93` MTP-K2 · `10,755.6` `9.5K` prefill (INT8 KV) · `10,161.1` (`k8v4`) |
| **1× B70** | `#143` `@dtarkent2-sys`, `v0.14.1` | XeBit4.9: `131.80` serial · `179.44` MTP-K2 · `9,574.6` `9.5K` prefill (INT8 KV) · `9,638.8` (`k8v4`) |
| **1× B70** | `#93` `@dtarkent2-sys`; `#77` `@jds1-ai`, `v0.14.0` | `502K` needles, ZFS `recordsize=4K` `165×` less PLE I/O; `1M` `k8v4` `3/3` needles |
| **2× B70** | `#155` `@sneakyjoe-agent`, `v0.15.0-rc.3` | EXL3 `5.13`: `1×` `124.37` / `123.91` (`11,283–11,353` 4K prefill) → `--tp 2` **`159.28`** (`+28%`), **`16,648`** 4K prefill (`+47%`); dual-card live `356K` serve (INT4 KV, Vision, DFlash-7): `327.8` cold / `305.6` warm (`165.4` warm single card) |
| **2× B70** | `#77` `@jds1-ai`, `v0.14.0` | DFlash-7 `275.7` median · `266.7` `C=4` |
| **2× B70** | `#153`, `v0.14.1`, third-party `xenithium-bench` quick suite, thinking off, **sampling not stated** | Cards on separate PCIe root complexes (host-staged `--tp 2`). XeBit4.9 `--max-concurrent 16`: `187` `C=1` · `448` `C=8` total. XeBit8.6 + DFlash-2 `K=7` (one slot): `369` `C=1`, `252` at `32K` depth. Field figures; not comparable with `xe_release_bench.py` rows |
| **4× B70** | `#186` (anonymous) | **`--pp auto`, `109 GB` host RAM, `DeepSeek-V4.1-Flash 1214 EXL3 2.9bpw` + FP8 Engram (`--moe-host-gb 72`, real model-card sampling):** `22.9K` cold prefill **`642.9 tok/s`** (`495.6–642.9`) · warm decode **`37.8–51.4 tok/s`** (`20.6 tok/s` @ `22.9K`) |
| **1× B65** | `#202` (anonymous, `32 GB` + `256 GB` DDR4 dual-socket) | **`Qwen4-35B-A3B XeBit6.1` + lossless BF16 PLE + `1207` MTP-K2** (5h40m `331K`-token production agent session, up to `219,648` input context in `262K` pool): **`160.87 tok/s`** cumulative MTP-K2 decode (`157.36 / 157.13 tok/s` at `131K` `C=1/C=4`; `172.95 / 172.76 tok/s` at `260K`, **`95.58%`** prefix-cache hit rate) |
| **1× B65** | `#106` `@timnevits`, `v0.14.0` | `1,048,320` live `k8v4`: `2,960` prefill, `78.2` decode, `27.70 GiB`; DFlash-7 `228.3` |
| **1× B60** | `#181` `@oasiszeng` (headless) | **EXL3 `4.17`** (`131K` INT8 / `k8v4` KV): **`6,491.3`** INT8 / **`5,996.1`** `k8v4` `19K` prefill · **`97.87`** serial / **`142.55`** MTP-K2 (`93.05` @ `19K`, `C=8` **`287.04 tok/s`**) · `--prefill-layer-slice 2` `p99` TBT **`137.5 → 16.8 ms`** |
| **1× B60** | `#157`, `v0.15.0-rc.3` | **First native B60 EXL3** `3.65` (100% resident): `92.61` serial · `126.35` MTP-K2 · `6,494.8` `9.5K` prefill (INT8 KV) · `6,087.9` (`k8v4`) |
| **1× B60** | `#133` `@maxious`, `v0.14.1` | XeBit4.9: `105.1` serial · `141.5` MTP-K2 · `144.2` DFlash-7 · `348.3` `C=8`; `slice=2` `p99` TBT `130.9 → 15.9 ms` |
| **2× B60** | `#132` `@maxious`, `v0.14.1` | XeBit6.1: `137.3` serial · `209.1` MTP-K2 · `217.0` DFlash-7 at `256K` · `359.2` `C=8` |
| **1× Pro B50** | `#175` `@arryndoestech` (PCIe Gen3 x8, `--moe-host-gb 16`) | **EXL3 `4.17`**: **`1,780.8`** prefill · **`47.61`** serial / **`61.70`** MTP-K2 (`45.26` @ `19K`, `C=4` **`85.80 tok/s`**) |
| **1× Pro B50** | `#187` (community native B50, headless, `62 GB` RAM) | **EXL3 `3.65`** + `LM4` PLE (`384K–512K` INT8 KV): **`101.0`** DFlash-K7 / **`81.2`** MTP-K2 warm decode · live agentic **`72.5`** MTP-K2 / **`62.3 tok/s` @ `512K`** |
| **1× Pro B50** | `#74` `@VisorDTE`, `v0.14.0`; `PR #58` | XeBit3 + DFlash-2 + `slice=2` `103.7` (`95.5%` cache hit); MTP-K2 + Vision `77.9` |
| **1× B580** | `#148` `@vogeligor-oss`, `v0.15.0-rc.1/rc.2` | XeBit4.3: `85.23` serial · `114.17` MTP-K2 · `3,509.2` `9.5K` prefill; EXL3 `3.17`: `85.72` · `107.08` · `2,714.3`. `XE_HC_G32=0` lifts MTP-K2 to `119.19` / `114.75` |
| **1× B580** | `#151` `@Pipshag`, `v0.15.0-rc.2` | **EXL3 `3.65`** (display attached, PCIe 4.0 x8): **`83.00`** serial (`79.4` @ `9.5K` INT8 KV, `2,198.5` prefill); daily serve (`--kv-quant int4 --max-seq 196608 --vision --vision-residency ram --moe-host-gb 14` + `1207` MTP `K=2/3`): **`108–120`** code/think · **`94–114`** at `66K` prompt (`~2,100` prefill) |
| **1× B580** | `#43`, `#49` `@vogeligor-oss` | XeBit4.3 MTP `98–123` (`v0.8.1`); Gemma-4 12B `73.2` DFlash `K=4` (`v0.8.0`) |
| **1× Pro B70** | `#458` `@vikcious`, `v0.19.0` (`436.5 GiB` RAM, GPU 1 headless, `2.5 GT/s PCIe x1`) | **Cascade-3 `30B-A3B` XeBit4** (`262K`, `T=1.0 P=0.95 K=20`): serial **`132.64`** (`2,081.5` prefill); `4K → 262K` plain `17,677.9 → 4,190.1` / **`122.74 → 29.74`** |
| **1× Pro B70** | `#545` `@FeliciaFiction`, `v0.19.0` *(unofficial Windows port `v0.19_Windows`, `quick` `repeats=1`)* | **Qwen4-35B-A3B EXL3 `4.17`** (`32K`, `T=1.0 P=0.95 K=20`): serial **`134.70`** (`1,133.4` prefill), MTP-K2 **`196.22`** (`57.1%` accept); `9.5K` `int8` KV `11,488.7` / `129.16`, `k8v4` `10,982.6` / `127.81` |
| **2× Pro B70** | `#450` `@vikcious`, `v0.19.0` (`--tp 2`, GPU 0 display, `2.5 GT/s PCIe x1`) | **Qwen4-35B-A3B EXL3 `4.17` + DFlash-2** (`262K`, `T=1.0 P=0.95 K=20`): serial `173.09`, DFlash-2 **`213.41`** (`25.6%` accept); `19K` `int8` KV `16,465.9` / `159.86`, `k8v4` `16,302.6` / `158.69`; `C=8` plain **`494.61`** (`p95 33.14 ms`); `4K → 262K` plain `17,328.6 → 13,061.5` / `165.32 → 152.55` |
| **2× Pro B70** | `#456` `@vikcious`, `v0.19.0` *(same rig as `#450`)* | **Muse Glimmer 1.5 `30B` INT4 + DFlash-2** (`262K`, `T=1.0 P=0.95 K=20`): serial `60.06`, DFlash-2 **`159.38`** (`4.32` tok/step, `23.2%` accept); `4K → 262K` plain `4,939.8 → 2,218.0` / `58.38 → 42.74` |
| **2× Pro B70** | `#446`, `#449` `@vikcious`, `v0.19.0` *(same rig as `#450`)* | **NemoChonk Nano `95B-A7B` MXFP4** (`262K`, `T=1.0 P=0.95 K=0`): `#446` `mtp_k3` HTTP **`142.06`** (`161.9` warm, `7,163.1` prefill), `4K → 262K` `mtp_k3` `7,706.0 → 2,340.3` / **`170.16 → 150.58`**; `#449` `mtp_k2` HTTP **`143.87`** (`168.53` warm), `4K → 262K` **`165.85 → 141.00`** |
| **2× Pro B70** | `#447`, `#448` `@vikcious`, `v0.19.0` *(same rig as `#450`)* | **NemoChonk Nano `95B-A7B` EXL3** (`262K`, `T=1.0 P=0.95 K=0`): `#447` `3.12 bpw` `mtp_k3` HTTP **`150.63`** (`180.48` warm), `4K → 262K` **`192.68 → 159.70`**; `#448` `4.12 bpw` `mtp_k3` HTTP **`136.20`** (`148.49` warm), `4K → 262K` **`192.20 → 140.26`** |
| **1× Pro B60** | `#541` *(anonymous — attribution unchecked)*, `v0.19.0` (`VM passthrough`, `62.8 GiB` RAM, headless) | **Cascade-3 `30B-A3B` XeBit4** (BF16 KV, `T=1.0 P=0.95 K=0`): unmodified `0.19.0` serial **`94.34`**, `4K → 131K` `10,296.0 → 4,280.0` / **`88.39 → 28.84`** (`250K` `2,751` / `17.6`). *(Note: report also includes unmerged PRs `#538`/`#539` DFlash2 reaching `152.9 → 55.1` across `4K → 250K`; not on `main`)* |
| **1× Pro B50** | `#355` `@VisorDTE`, `v0.17.1` vs `v0.14.0` (`62 GiB` RAM, headless, unpinned `mmap-fast` PLE) | **Qwen4-35B-A3B EXL3 `3.65` + `1207` MTP-K2** (`384K` `int8` KV, `T=1.0 P=0.95 K=20`): 10× ~19K **`82.9 s`** (`1,225` / **`76.6`**, `80.7%` accept vs `0.14.0` XeBit4.3 DFlash `90.5 s`); `8K → 380K` ladder prefill `839 → 1,160`, decode `48.6 → 69.6 → 64.0` |
| **1× Pro B50** | `#424` `@VisorDTE`, `v0.19.0` *(same rig as `#355`)* | **Muse Glimmer 1.5 `30B` EXL3 `3.0` (`XE_EMBED_HOST=1`) + DFlash-2 `K=11`** (`int4` KV, `--no-vision`, `T=1.0 P=0.95 K=64`): short **`50.0`** (`45.5%` accept vs INT4 no-drafter `14.2`); `7K → 60K` `922 → 648` / `25.6 → 25.2`; 10× ~18K `830` / `29.6` (`32.1%` accept) |
| **1× Pro B50** | `#564` `@VisorDTE`, `v0.20.0` *(headless, `62 GiB` RAM, unpinned `mmap-fast` PLE, **greedy `T=0`**, `--no-vision`)* | **Qwen4-35B-A3B EXL3 `3.65` + `1207` MTP-K2** (10× ~19–20K private prompts; not headline-comparable with `T>0` rows): `3×24K` `int8` KV (`8,135` expert slots) **`72.9 s`** (`83.3` decode, `70.7%` accept; `3`-slot cold concurrent **`23.3 s`**, `868–976` prefill / `71–108` decode vs `26.1 s` on `v0.19.0`); `512K` `int4` (`6,226` slots) `85.1 s` (`80.0`, alters outputs/lowers label accuracy); `512K` `int8` (`4,303` slots) `97.4 s` (`73.3`, byte-identical to `3×24K` `int8`) |
| **1× Pro B50** | `#580` `@VisorDTE`, `v0.20.0` *(headless, `62 GiB` RAM, RAM PLE, `--no-vision`, `T=1.0 P=0.95 K=20`)* | **Qwen4-35B-A3B EXL3 `3.65`** (1-slot `int8` KV, OpenCode 3-step 2/2 OK): `256K` MTP-K2 (`6,594` slots) `11.0 s` wall, `65K/196K` `1,733/1,658` prefill / **`59.1/80.0`** decode; `384K` (`5,433` slots) MTP-K2 `12.1 s`, `1,426/1,372` / `53.0/74.9` (vs DFlash-2 `K=7` `43.0/70.6`, DBlaze-V4 `K=7` `42.0/76.1`); `512K` (`4,303` slots) MTP-K2 `14.3 s`, `1,196/1,159` / `43.0/63.9` *(DFlash-2/DBlaze fail 8K+ at `512K`: `0x70000003 in d2d`)* |
| **1× B580** | `#408` *(anonymous — attribution unchecked)*, `v0.19.0` (`30.25 GiB` RAM, Docker) | **Qwen4-35B-A3B EXL3 `3.65` + MTP-K2** (`64K` `int8` KV, `--no-vision`, `T=1.0`, `coherence`/`niah` PASS): `15.9K` decode **`121.57`** (TPOT `8.23 ms`), `31.8K` **`123.50`** (TPOT `8.10 ms`; TTFT `673` / `434 ms` may reflect warm cache) |
| **1× B580** | `#423` `@xlwang1188`, `v0.19.0` (`30.01 GiB` RAM, Docker) | **Qwen4-35B-A3B EXL3 `5.13` + MTP-K3** (`256K` `int8` KV, `--kv-resident 24576` streaming KV, NVMe PLE, CPU vision, `T=1.0`, `coherence`/`niah` PASS): `15.9K → 63.7K → 254.9K` derived prefill `5,010 → 5,043 → 4,175`, decode **`86.7 → 80.4 → 75.2`** |
| **1× Arc 140V** | `#528` `@wronglebowsk`, `main` (`lnl_m` AOT, `30.35 GiB` UMA, `eDP-1` display + NPU svc) | **Qwen4-35B-A3B EXL3 `3.65` + `1207` MTP-K2** (`131K` `int8` KV, `LM4` NVMe PLE, `--prefill-chunk 2048`, `T=1.0 P=0.95 K=20`): `4K → 16K → 65K → 128K` cold `1,667.8 → 1,348.9 → 1,543.8 → 1,426.8` / **`37.76 → 37.09 → 47.61 → 50.15`** (`--no-vision chunk=1024`: `4K` `46.97`, `16K` `44.26`) |

> **Dual-socket tip (`#202`):** Setting `sysctl kernel.numa_balancing=0` avoids Linux AutoNUMA page-migration stalls on dual-socket servers hosting large host-RAM PLE or MoE tiers.

## 7. Reference: earlier releases (kept for provenance)

- **`v0.14.0`, `1× B70`, XeBit4.9, real sampling:** serial `132.1`, MTP-K2 `174.9`, DFlash-2 `183.5`; `C=16` / `C=32` `515.2` / `536.1`; DFlash-2 `C=16` swarm `329.7`; `1M` `k8v4` XMX prefill `10,261` (`8K`) / `9,917` (`32K`) / `9,366` (`64K`); `p99` TBT `118.5 → 12.8 ms` (`slice=2`).
- **`v0.5.0` quiet-host `n=3`** (`1×` / `2× B70`, `12K` alloc): serial / DFlash-K7 `0K` decode `tok/s` and parity `96/96`:

| Tier | Weight VRAM | `2K` prefill | Serial `0K` | DFlash-K7 `0K` |
|---|---:|---:|---:|---:|
| XeBit4.3 (`1×`) | `16.24 GiB` | `7,392.0` | `115.59` | `224.67` |
| XeBit4.9 (`1×`) | `18.74 GiB` | `7,728.6` | `116.93` | `199.23` |
| XeBit6.1 (`1×`) | `23.66 GiB` | `7,504.7` | `114.12` | `197.83` |
| XeBit4.9 (`2× TP=2`) | `10.44 GiB/GPU` | `8,642.6` | `140.64` | `221.87` |
| XeBit8.6 (`2× TP=2`) | `17.84 GiB/GPU` | `7,943.1` | `134.40` | `218.20` |

- **`v0.2.0`, `1× B70`:** Qwen3.8-27B `30.5–31.1` serial → `145–152` Code with DFlash-2; Gemma-4-26B-A4B `98.1` serial → `118.9` with Suffix-4; Inkling-2-Mini `52.2 → 68.5` with DSpark `K=5`.
- **`v0.4.2` prefix cache:** `32K` TTFT `5,685 → 41 ms` (`137×`), `1× B70` live and Tier-2, bit-exact.
- **Low-RAM hosts:** `--ngram-residency nvme` ran `4.15 GiB` peak RSS at `98.7%` of full-RAM speed (`171.9 tok/s`, `ndiff = 0`, `v0.3.0`).

## 8. What `xe-serve` runs

| Family (`model_type`) | Formats |
|---|---|
| Meta Muse Glimmer 1.5 (`30B`, `muse_glimmer`) | Native `INT4` QAT `W4A8` (`gs=256`) + EXL3 `mul1` + BF16, 50L GPU Vision, `DFlash-2 K=1..15`, `1M` Q4 KV, `--tp 2`, `--pp auto` |
| Mistral 5 / NemoChonk (`Nano 95B-A7B`, `Flash 422B-A24B`) | Native MXFP4 + FP8 dense, Depth-3 MoE MTP, `--tp 2`, `--pp auto` (`1..8+` GPUs), `--ep 2` |
| DeepSeek-V4.1-Flash (`748B`/`763B`), GLM-5.3-Flash (`318B`) | EXL3 `mul1` + native FP8/MXFP4, DSpark / Layer-45 MTP, `--pp auto`, `--ep 2` |
| Qwen4-35B-A3B (`qwen4_moe`) | EXL3 `mul1`, XeBit3 / 4.3 / 4.9 / 6.1 / 8.6, `--tp`, `--max-concurrent`, MoE cache |
| Qwen3.5 / 3.8 hybrid, Gemma-4 (12B, 26B-A4B), NemotronH / Cascade-3 (native XML tools), Llama / Qwen dense, Inkling-2 | EXL3 `mul1` and/or XeBit4 / native formats per family |

Not supported (fail closed): GGUF (use `llama.cpp`), FP8 / AWQ / EXL2 / GPTQ-G128 and non-`mul1` EXL3 (use `vLLM XPU`). Kernel binaries are distributed via GitHub Releases (`KERNEL_PACK_VERSION` and `KERNELS_SHA256` in `install.sh`) or built with `bash kernels/build_all.sh`.

Apache 2.0, see [LICENSE](../LICENSE).
