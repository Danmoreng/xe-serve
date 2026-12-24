# EXL3 for xe-serve: Convert, Check, Run

`xe-serve` `v0.15.0` loads **EXL3** (`mul1` codebook) from [exllamav3](https://github.com/turboderp-org/exllamav3) (MIT) with no conversion step. Skip to section 4 if a ready checkpoint exists. XeBit checkpoints keep working.

| Family | Ready checkpoint we ran | Notes |
|---|---|---|
| Qwen4-35B-A3B | `turboderp/Qwen4-35B-A3B-exl3` rev `4.17bpw_h5_ng8` | Needs the shared PLE table. 1 GPU, `--tp 2`, or 3-tier expert cache |
| Gemma-4 12B | `turboderp/gemma-4-12B-it-exl3` rev `4.00bpw_mul1` | `lm_head` EXL3 (`6.0 bpw`) or tied |
| Qwen3.8-27B (dense) | `turboderp/Qwen3.8-27B-exl3` (`4.00 bpw`) | Only `4.0 bpw` was run |
| NemotronH 30B-A3B | `YeahItsHunter/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-exl3-4bpw` | Experts `4.0 bpw`, spine + head `6.0 bpw` |
| Llama-3.1 8B | community `mul1` `4.00 bpw` (`hb6`) | turboderp's `Llama-3.1-8B-Instruct-exl3` `4.0bpw` branch is legacy `3inst`; `xe-serve` rejects it |
| Inkling-2 | none public | Tested on a synthetic full-size checkpoint only |
| Muse Glimmer 1.5 30B | `aktor-lab/Muse-Glimmer-1.5-30B-EXL3-4.0bpw` (BF16 vision) or `SharkQuant/Muse-Glimmer-1.5-30B-EXL3-5.0bpw` + `SharkQuant/Muse-Glimmer-1.5-30B-assistant-EXL3-5.0bpw` | Verified live on `1×` & `2× B70 --tp 2` (`mul1`, `head_bits=6`); `aktor-lab` keeps unquantized BF16 50L Vision (`3.58 GiB`), while checkpoints with EXL3 `mul1` vision (`Honkware`, `SharkQuant`) unpack it to BF16 in host RAM (`3.57 GiB`, `0.06 GiB` VRAM; `--vision-residency vram` keeps it in VRAM, `--no-vision` skips it). Note: use a `1.5` DFlash-2 assistant with `dflash_config` (`SharkQuant/...-1.5-...-assistant-EXL3-5.0bpw`) |
| Nemotron-Labs-Cascade-3-30B-A3B | Convert from `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (`mul1`, `-b 4.0 -hb 6`) | Shares `NemotronH` EXL3 `mul1` engine + native Cascade-3 XML tool calling across OpenAI Chat, Anthropic `/v1/messages`, and OpenAI `/v1/responses` |

## 1. What you need

| Item | Requirement |
|---|---|
| Convert GPU | NVIDIA (CUDA `sm_75`+) or AMD (ROCm). exllamav3 does not run on Intel Arc: convert elsewhere, copy the folder to the Arc PC |
| Disk | BF16 source + a work dir the size of the output + the output |
| Time | ~0.9–1.3 h per Qwen4-35B-A3B encode on one A100 (projected from encoder throughput) |
| Arc PC | `xe-serve` `v0.15.0`, kernel pack SHA-256 `3a5bae0fa52f925b40afb34d8e6af26b38f257ddabcde42064ac0357b42819ee` (`93` required files) |

## 2. Install exllamav3 (`v1.7.4`)

```bash
pip install <wheel-matching-your-python-torch-cuda>   # https://github.com/turboderp-org/exllamav3/releases
git clone https://github.com/turboderp-org/exllamav3.git && cd exllamav3 && python convert.py -h
```

## 3. Convert (Qwen4-35B-A3B)

```bash
BF16=~/models/Qwen4-35B-A3B; BPW=4.0; OUT=~/models/Qwen4-35B-A3B-exl3-$BPW; WORK=~/work/exl3-$BPW
python convert.py -i "$BF16" -o "$OUT" -w "$WORK" -b $BPW -hb 5 -ngb 8 -cr 125 -cc 4096   # 125 x 4096 = default 250 x 2048 tokens
python convert.py -w "$WORK" -r                                                          # resume after an interruption
```

| Flag | Use | Why |
|---|---|---|
| `-hb` | `5` (or `6`) | `xe-serve` has Qwen4 `lm_head` kernels for 4, 5, 6, 8 bpw only |
| `-ngb` | `8` | Keeps calibration close to the PLE table `xe-serve` serves |
| `-cr` / `-cc` | `125` / `4096` | Rule 3 below |
| `-cb`, `-eb` | leave default (`mul1`, `16`) | Other codebooks stop at load. `embed_tokens` sits in host RAM, so quantizing it saves no VRAM |
| `-rcp` | recipe YAML | Per-tensor bitrates instead of `-b` (pin the spine at 8 bpw: `"*.linear_attn.*": 8`, `"*.self_attn.*": 8`, `"*.mlp.shared_expert.*": 8`). Not run end to end on Qwen4: check the load line first |

Other families use the same flags (default `-cr`/`-cc`, `-hb 6`, keep `mul1`):
`python convert.py -i <bf16> -o <out> -w <work> -b 4.0 -hb 6`. We ran `xe-serve` on the ready checkpoints above, not on outputs of these exact commands.

### The 4 `xe-serve` rules

1. **`mul1` only.** `xe-serve inspect` and the loader reject `mcg`, `3inst` and legacy v0.0.0 files, non-`mul1` codebooks and bitrates without a kernel (experts: `2.0 / 2.5 / 3.0 / 3.5 / 4.0 / 5.0 / 6.0` bpw, one bitrate per layer and projection). `q/k/v` must be all EXL3 or none.
2. **Spine at `>= 6.0 bpw`.** The spine is everything outside the routed experts (GDN, attention `q/k/v/o`, shared expert). At `>= 6 bpw` it unpacks at load to fast INT8 `int8_had128` with `0.00 GiB` extra VRAM (`XE_EXL3_DENSE_I8=0` turns it off). A `5.0 bpw` spine measured `-13.8%` decode and `-24.7%` prefill at `4K` (real sampling, `1× B70`, `n=3`).
3. **Calibrate Qwen4 at `4K` tokens** (`-cc 4096`). Qwen4 sparse attention starts at token `2,052` (`first_sparse_pos = 2051`), so `2K` rows never exercise it. Use a mix (prose, code, math, tool-call JSON, multilingual) with zero overlap with your eval text; `-cd mix.safetensors` takes an `input_ids` tensor of shape `(rows, cols)`. The size of the gain on EXL3 alone is not isolated: a community run changed corpus and length together and saw Qwen4 KL fall `0.0471 -> 0.0312`. Gemma-4, Llama and Qwen3.8 can use `2K`–`4K`.
4. **Keep the PLE table exact (Qwen4).** `xe-serve` ignores the checkpoint's `ngram_embedding.safetensors` and reads `--ngram-table`. Never serve a lossy count-pruned table: swapping one for the exact table cut Code KL `46.4%` on a public checkpoint.

### Routed weight budget

For Qwen4-35B-A3B only, run `python3 tools/xe_exl3_allocate.py candidates.csv --budget-bytes 16263413760`.
The example budget fits the routed weights at uniform 4 bpw. The tool does not read a model or run conversion.

1. Use the CSV header `layer,projection,bits2,loss`. Supply one or more candidates for each layer `0..39` and each projection `gate`, `up`, `down`. Example row: `0,gate,7,243`. Each candidate covers **all 256 experts**. `bits2` is twice the bitrate: `4,5,6,7,8,10,12`.
2. Measure a nonnegative integer loss on the same held-out tokens for each candidate, for example summed squared output error in fixed-point units. Hold all other projections fixed. Include both sides of position 2051 and report errors by domain.
3. Compare the selected plan against uniform rates on fresh text. Check joint KL and latency: unequal gate/up rates can lose the fused launch. The dynamic program minimizes the **sum of supplied losses**, not joint KL. Ties favor fewer bytes.

One projection costs `256 * (65536 * bits2 + 5120)` bytes: each matrix has `2048 * 512` weights and two FP16 vectors. A half-bit step costs 16 MiB resident and 512 KiB per token at top-8. The budget excludes the spine, head, KV, scratch, slot padding and file metadata. Do not substitute the checkpoint's average bpw for a runtime layout.

### Projection bandwidth

Prefix a single-card CLI command with `XE_SERVE_TS_PROFILE=1 XE_SERVE_TS_MBU_GBPS=608`. Inspect `[TS-MBU]` lines under the single-row decode step. Use `590` for a separate sustained-read reference, `456` for B60/B580 peak or `224` for B50 peak. Disable profiling for throughput runs: timestamps change graph replay.

The reporter sums GPU launch durations within a projection, including local input transforms, split reductions and any fused activation. It counts each weight once, including `suh/svh` or INT8 scales and locally read signs. It excludes activations, scratch, producer-side rotations, host gaps, transfers and final routed reduction. `GB/s = weight_B / (1000 * us)`. `MBU = 100 * GB/s / reference`. Cache hits can yield more than 100%. A `<85%` marker identifies a range to investigate, not proof of a memory stall.

Single-row coverage includes dense projections and output heads in Qwen3 hybrid, Gemma-4, Llama, NemotronH, Inkling-2, DeepSeek-V4.1 and GLM-5.3. Qwen4 reports EXL3 and INT8 tier linears, the standard BF16 QSA index projection, router including top-k, group-32 INT8 HC down/up, GPU EXL3 routed projections and full EXL3 head. For routed EXL3, a row may cover a complete expert wave rather than one matrix; compare matching paths only. GPU wave rows exclude CPU expert work. Packed payloads include group offsets, scales and bias corrections where present; shared sign tables are excluded outside Qwen4.

Other kernels retain their aggregate timestamp rows. Multiple-row expert reuse needs actual unique route counts. Missing timestamps invalidate a range. An exhausted event pool suppresses all bandwidth rows for that step.

These are **analytical one-read times in microseconds**, not measurements. Shapes use the default Qwen4 geometry, a pre-rotated INT8 spine, 4 bpw routed experts and a 5 bpw head.

| Projection | Weight bytes | B70 608 | B70 590 | B60/B580 456 | B50 224 |
|---|---:|---:|---:|---:|---:|
| GDN qkvz | 25,214,976 | 41.472 | 42.737 | 55.296 | 112.567 |
| QSA qkvg | 18,911,232 | 31.104 | 32.053 | 41.472 | 84.425 |
| QSA index qk | 2,621,440 | 4.312 | 4.443 | 5.749 | 11.703 |
| GDN or QSA out | 8,396,800 | 13.811 | 14.232 | 18.414 | 37.486 |
| Shared gate/up | 2,101,248 | 3.456 | 3.561 | 4.608 | 9.381 |
| Shared down | 1,056,768 | 1.738 | 1.791 | 2.317 | 4.718 |
| Routed gate/up | 8,470,528 | 13.932 | 14.357 | 18.576 | 37.815 |
| Routed down | 4,235,264 | 6.966 | 7.178 | 9.288 | 18.907 |
| Head | 318,350,336 | 523.603 | 539.577 | 698.137 | 1421.207 |

For one routed matrix, EXL3 uses `KN/2 + 2(K+N) = 529408` bytes. Symmetric W4A16 with one FP16 scale per 64 weights uses `KN/2 + KN/32 = 557056` bytes. EXL3 wins on time only if its effective bandwidth exceeds `529408/557056 = 95.04%` of the flat format's bandwidth. This comparison does not establish equal quality or a measured speedup.

Account for state separately from weights:

- A committed GDN step reads and writes `32 * 128 * 128` state elements per layer (4 MiB total FP32 traffic, 2 MiB BF16).
- QSA at zero-based position `p` reads `p+1` KV rows before 2051, then `2048 + ((p+1) % 4)`. Both KV heads together cost 2048 bytes per token in BF16 or 1040 bytes in INT8 with FP32 scales. Sparse scoring also scans `floor((p+1)/4)` compressed 256-byte keys, before selection scratch.
- GLM-5.3 no-RoPE MLA uses one shared 512-element BF16 latent row for K and V. Count 1024 bytes per distinct selected token, not twice that per head. The query-back and value projections each read their own half of the expanded projection weights.

### PLE table ladder (3 tiers, 0 extra VRAM, same engine path)

| Table | Size | Host RAM / disk | Get it |
|---|---:|---|---|
| `ngram_lm4_row128.bin` (`LM4`) | `9.54 GiB` | 16–32 GB RAM | `hf download SergiioB/Qwen4-35B-A3B-PLE --include ngram_lm4_row128.bin` |
| `ngram_int8_row128.bin` (`INT8`, default) | `19.37 GiB` | 32–48 GB RAM | `hf download SergiioB/Qwen4-35B-A3B-PLE --include ngram_int8_row128.bin` |
| `ngram_bf16.bin` (`BF16`, lossless) | `38.15 GiB` | 64+ GB RAM pinned (~0 speed cost), or `--ngram-residency nvme` (`O_DIRECT`, `256 MiB` cache) on 16–32 GB RAM | `python3 tools/export_qwen4_ngrams.py --bf16-dir <Qwen4 BF16 dir> --out-dir <dir> --formats bf16` |

## 4. Check before you serve

```bash
python3 tools/xe_census.py "$OUT" --int8-runtime-head      # effective bpw, label EXL3-<bpw>, context-fit table
xe-serve inspect "$OUT" --verify-sha256                    # tensor groups (.trellis/.suh/.svh); fails closed on legacy files
xe-serve serve --model "$OUT" --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin --port 8000
# [Qwen4] Loaded 40L EXL3 (mul1, dense=8.0b(i8_had128), moe=4.0/4.0b, ...) | VRAM weights=17.19 GiB
```

`dense=…(i8_had128)` = INT8 fast spine; `(exl3)` = slower native path. The census counts the host embedding, so its bpw is higher than the repo name. Contributors: `python3 tests/release_smoke_matrix.py --model "$OUT"` (`ndiff = 0` parity) and `docs/QUANTIZING-MODELS.md` for KL.

**Qwen4 vision & embedded MTP.** Upstream EXL3 Qwen4 checkpoints embed `F16` + EXL3 `mul1` `model.visual.*` tensors and an EXL3-quantized `mtp3.safetensors`. `xe-serve` loads and converts embedded `F16`/EXL3 `mul1` vision weights to BF16 natively on startup (supporting both `--vision-residency vram` and `--vision-residency ram`, zero extra flags; pass `--no-vision` on 10–12 GB cards or for 1M context). Incompatible EXL3 `mtp3.safetensors` auto-disables cleanly; pass `--mtp-weights <qwen4_mtp_1207_xebit4.safetensors> --mtp-k 2` for MTP, or `--no-mtp` to silence.

## 5. Run it (all cards & 6 families)

```bash
# Download Qwen4 EXL3 without the duplicate 19.37 GiB ngram_embedding.safetensors (pick ONE revision):
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 4.17bpw_h5_ng8 --exclude ngram_embedding.safetensors --local-dir ~/models/Qwen4-35B-A3B-exl3-4.17
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 3.65bpw_h5_ng8 --exclude ngram_embedding.safetensors --local-dir ~/models/Qwen4-35B-A3B-exl3-3.65
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 3.17bpw_h4_ng8 --exclude ngram_embedding.safetensors --local-dir ~/models/Qwen4-35B-A3B-exl3-3.17
hf download SergiioB/Qwen4-35B-A3B-PLE --include ngram_int8_row128.bin ngram_lm4_row128.bin qwen4_mtp_1207_xebit4.safetensors --local-dir ~/models/Qwen4-35B-A3B-PLE
PLE=~/models/Qwen4-35B-A3B-PLE

# Qwen4, B570 / B580 (10-12 GB, 32 GB RAM): EXL3 3.65 (quality) or 3.17 (speed) — use --moe-host-gb 4 + ngram_lm4_row128.bin on 16 GB RAM
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-3.65 --ngram-table $PLE/ngram_lm4_row128.bin \
  --moe-cache-slots auto --moe-host-gb 14 --moe-hot-profile ~/.cache/xe-serve/qwen4-exl3.xeh1 \
  --mtp-weights $PLE/qwen4_mtp_1207_xebit4.safetensors --mtp-k 2 --kv-quant int8 --max-seq 131072 --no-vision --port 8000
# Qwen4, Pro B50 (16 GB, 32+ GB RAM): EXL3 4.17 needs --moe-host-gb 16 (15.15 GiB experts); 3.65 / 3.17 fit --moe-host-gb 14
# Qwen4, Pro B60 / B65 / B70 (24-32 GB), 100% resident (1M on 32 GB: --kv-quant k8v4 --max-seq 1048576 --no-vision --max-concurrent 1)
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table $PLE/ngram_int8_row128.bin \
  --mtp-weights $PLE/qwen4_mtp_1207_xebit4.safetensors --mtp-k 2 --kv-quant int8 --max-seq 262144 --prefill-layer-slice 2 --port 8000
# Qwen4, 2 GPUs: add --tp 2 --tp-collective-dtype int8 (no --moe-cache-slots with --tp 2)
# Large Qwen4 EXL3 checkpoints can instead use VRAM-resident --pp 2 / --pp auto
# (for capacity or heterogeneous cards; --tp 2 remains the lower-latency homogeneous default)
# Gemma-4 12B (DFlash: add --dflash ~/models/gemma4-12B-it-DFlash --dflash-k 4)
xe-serve serve --model ~/models/gemma-4-12B-it-exl3 --kv-dtype bf16 --max-seq 32768 --port 8000
# Qwen3.8-27B
xe-serve serve --model ~/models/Qwen3.8-27B-exl3 --kv-quant int8 --max-seq 262144 --port 8000
# Llama-3.1 8B (many users, INT8 KV)
xe-serve serve --model ~/models/Llama-3.1-8B-Instruct-exl3 --kv-quant int8 --max-seq 33024 --max-concurrent 16 --port 8000
# NemotronH 30B-A3B (tested from the CLI; HTTP serving with EXL3 not tested)
xe-serve --model ~/models/Nemotron-3.5-Lightning-30B-A3B-exl3 --max-seq 8192 --chat "Your question" --max-tokens 256 --temp 1.0 --top-p 0.95 --top-k 0
# Inkling-2: xe-serve serve --model <dir>   (no public EXL3 checkpoint yet)
```

## 6. `--exl3-prefill-dtype auto|fp16|int8|int4` (env `XE_EXL3_PREFILL_DTYPE`)

| Engine | `auto` (default) | `fp16` | `int8` | `int4` *(strictly opt-in)* |
|---|---|---|---|---|
| Qwen4 | INT8 zero-bias kernels for routed experts at `<= 5 bpw`; exact FP16 above | Exact FP16 | INT8 W8xA8 at `<= 5 bpw` | `734 TOPS` `INT4×INT4` (`K=64`) L2-Strip on dense spine (`<= 5 bpw`, `M >= 256`; keep `auto` on MoE where routed experts dominate) |
| Qwen3.8 / Llama-3.1 | INT8 **L2-Strip** (dequant once into L2, one XMX GEMM) for `<= 5 bpw`, from `256` rows | Exact FP16 strips from `1,536` rows | Same as `auto` | Opt-in `734 TOPS` `INT4×INT4` L2-Strip (`0.5 B/wt`, `2×` L2 strip width; gate on KL + AB/BA wall time) |
| Gemma-4 12B | Exact FP16 L2-Strip (`--prefill-chunk 2048`): the 48-layer residual + logit softcap amplifies INT8 prefill noise past the KL gate | Same | Opt-in INT8 (`1.38–1.56×` faster, DFlash `K=4` `ndiff = 0`) | Opt-in `INT4×INT4` L2-Strip (experimental; check KL first) |
| NemotronH | Spine INT8 at load, experts on FP16 prefill kernels | Not tested | Not tested | Not wired |

`XE_EXL3_DENSE_STRIP=0` restores per-tile kernels (same-binary A/B). L2-Strip ran on silicon only on `bmg_g31` (B70); `bmg_g21` cards pass the `0 B` spill gate but are untested.

## 7. Which EXL3 size, which card (Qwen4-35B-A3B)

| Card | Pick | GPU weights | Evidence (`VRAM-cap sim on B70` unless noted Native) |
|---|---|---:|---|
| B570 (10 GB) | **EXL3 3.65** (quality) or **EXL3 3.17** (speed) | `15.33` / `13.40 GiB` + cache | `9.2 GiB` cap (`host 14`, `ndiff=0`): `3.17` **`94.18` / `123.66`** MTP-K2 · `3.65` **`88.12` / `101.89`** |
| B580 (12 GB) | **EXL3 3.65** (`-40%` coding KL vs XeBit4.3) or **EXL3 3.17** | `15.33` / `13.40 GiB` + cache | `11.2 GiB` cap (`host 14`, `ndiff=0`): `3.17` **`94.32` / `122.13`** (beats XeBit4.3 `91.92`/`119.66`) · `3.65` **`89.51` / `110.57`** (`4,861` slots) |
| Pro B50 (16 GB) | **EXL3 4.17** (`--moe-host-gb 16`), **EXL3 3.65/3.17** (`14`), or `XeBit4.3` | `17.19` / `15.33` / `13.40 GiB` | `15.0 GiB` cap: `4.17` (`host 16`) **`92.97` / `123.49`** · `3.17` (`host 14`) **`95.03` / `125.24`** · `3.65` **`89.63` / `115.65`** |
| Pro B60 (24 GB) | **EXL3 4.17** (default) or **EXL3 3.65** (max KV), 100% resident | `17.21` / `15.33 GiB` | `22.8 GiB` cap: `4.17` **`124.53` / `175.21`** (`+0.51 GiB` KV vs XeBit4.9) · `3.65` **`125.10` / `181.47`** (`5.35 GiB` KV) |
| B65 / B70 (32 GB) | **EXL3 4.17** | `17.19 GiB` | Native B70: `11,570` → `8,873 tok/s` prefill (`4K` → `256K`), `125.1` → `115.5` decode, `298.2` DFlash-7 |
| 2× B60 / B65 / B70 | **EXL3 4.17 `--tp 2`** | `8.89 GiB` per GPU | Native `2× B70`: `13,909–15,502` P2P prefill, `148.97` decode, `241.31` MTP-K2 |

Net KL over the BF16 floor (5-domain suite, lower is better): EXL3 4.17 (`17.20 GiB`) prose `0.04778` / code `0.03764`; 3.17 (`13.22`) `0.10100` / `0.10792`; 2.65 (`11.18`) `0.16527` / `0.17519`.

## 8. Publishing a checkpoint

Name it `<org>/<Model>-exl3` with one revision per size. Keep `quantization_config.json` as `convert.py` wrote it. In the model card list the exllamav3 version, the full `convert.py` command, `xe_census.py` output, the `xe-serve` version, and every speed with its sampler and hardware. Label capped runs `VRAM-cap sim on B70`. Use `--greedy` only for `ndiff = 0` checks, never for a speed.
