# Meta Muse Glimmer 1.5 (`30B` Dense) focused playbook

Scope: Native bring-up, memory sizing, speculative drafting (`DFlash-2`), and multi-GPU scaling for **Muse Glimmer 1.5 30B** (`model_type: "muse_glimmer"` / `"muse_glimmer_text"`) across Intel Arc Battlemage GPUs (`1× Pro B50/B60/B65/B70`, `2× B580/B50/B60/B70 --tp 2`, `4×/8× --pp auto`).

Always start on a new rig with:

```bash
xe-serve doctor --model <model-dir>
```

---

## 1. Architecture & checkpoint formats

Muse Glimmer 1.5 is a **52-layer dense hybrid-attention model** (`13` global NoPE layers + `39` SWA-2048 layers). Because it is dense, there is **no MoE offload** and **CPU-cold stays OFF**.

| Checkpoint | Format | Footprint | Notes |
|---|---|---:|---|
| `meta-models/Muse-Glimmer-1.5-30B-INT4` | `INT4` QAT (`fractional_q4`, `gs=256`, exact `W4A8`) | `13.38 GiB` LLM + `1.57 GiB` 50L Vision | Compact official QAT (`100%` resident from `1× Pro B50 (16 GB)` upward; native 50L Vision + `1M` Q4 KV on `1× B70`) |
| `aktor-lab/Muse-Glimmer-1.5-30B-EXL3-4.0bpw` | `EXL3` (`mul1`, `4.0 bpw` + `6 bpw` head) + BF16 Vision | `15.18 GiB` LLM + `3.58 GiB` 50L Vision | **Live-verified EXL3 + Vision** (`1×` & `2× B70 --tp 2`, `ndiff = 0` with EXL3 `DFlash-2` assistant) |
| `SharkQuant/Muse-Glimmer-1.5-30B-EXL3-5.0bpw` | `EXL3` (`mul1`, `5.0 bpw` + `6 bpw` padded `lm_head`) | `20.89 GiB` LLM (+ `1.55 GiB` EXL3 assistant) | Higher-bpw EXL3 (EXL3 `mul1` vision runs from host RAM, `3.57 GiB`; `--no-vision` skips it; exact FP16 L2-Strip prefill default, 128-aligned `--tp 2`) |
| `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | `NVFP4` | `~16 GiB` | 100% resident on `1× 24–32 GB` or `2×+` GPUs |
| `meta-models/Muse-Glimmer-1.5-30B` | `BF16` | `~56 GiB` LLM | Fits `2× 32 GB` (`--tp 2`) or `4×/8×` (`--pp auto`) |
| `SharkQuant/Muse-Glimmer-1.5-30B-assistant-EXL3-5.0bpw` / `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` | `DFlash-2` drafter (`EXL3` `mul1` or `fractional_q4`) | `1.55 GiB` EXL3 / `1.44 GiB` INT4 | Paired via `--dflash <assistant-dir> --dflash-k 11` (`1×`) or `--dflash-k 15` (`--tp 2`, `ndiff = 0`). Must be a `1.5` assistant with `dflash_config` |

---

## 2. Compact `1M` KV cache math

Only **13 global NoPE layers** grow with sequence length (`2` KV heads × `128` head_dim); the remaining **39 SWA-2048 layers** stay bounded at a fixed **`~40 MiB`**:

| Context (`--max-seq`) | Global KV (`BF16`) | Global KV (`--kv-quant int4`) | Fixed SWA-2048 (`39` layers) |
|---|---:|---:|---:|
| `64K` (`65,536`) | `~0.81 GiB` | `~0.25 GiB` | `~40 MiB` |
| `256K` (`262,144`) | `~3.25 GiB` | `~1.0 GiB` | `~40 MiB` |
| `1M` (`1,048,576`) | `~13.0 GiB` | `~3.9 GiB` | `~40 MiB` |

This compact global KV footprint enables **`1M` context on a single `32 GB` card** (`1× Pro B65/B70` with `INT4` + `--kv-quant int4`) and **`1M` BF16 KV on `2× Pro B60/B70`**.

---

## 3. Sampling, reasoning & serving contract

- **Model-card real sampling:** `T=1.0, P=0.95, K=64` (never publish `--greedy` `tok/s` headlines; reserve `--greedy` strictly for `ndiff = 0` parity checks).
- **Reasoning effort & tools (`#358`):** Per-request `reasoning_effort` supports **`off`**, **`low`**, **`medium`**, **`high`**, and **`xhigh`**. With `reasoning_effort="off"` and tools enabled, the prompt closes an empty `to=self` block (`#358`) so the model emits `0` reasoning tokens while still invoking tools normally. Cap runaway chains with `--thinking-token-budget <N>` and `--thinking-budget-message <text|default|none>`.
- **Image-aware prefix cache (`#384`):** Keep `--prefix-cache` ON (lineage-safe, `ndiff = 0`). Requests carrying images now key each image's `<|patch|>` span by SHA-256 of the image bytes, so multi-turn screenshot loops reuse prior KV instead of re-prefilling (`10K` turn 2 `9.7 s → 0.3 s` on `1× Pro B60`).
- **Opt-in `XE_EMBED_HOST=1` (`#371`):** Keeps a BF16 `embed_tokens` table (EXL3 / BF16 checkpoints) in pinned host RAM, freeing **`2.50 GiB` VRAM** (`ndiff = 0`; unlocks EXL3 `3.0 bpw` + DFlash-2 at `128K` on `1× Pro B50`). Packed INT4 QAT tables stay in VRAM.

---

## 4. Hardware-mapped recipes (`1× / 2× / 4× / 8×` GPUs)

CPU-cold is always **OFF** (dense model, no routed experts).

```bash
# 0. Audit rig & print tailored command first
xe-serve doctor --model ~/models/Muse-Glimmer-1.5-30B-INT4

# 1x Arc Pro B50 (16 GB) — 100% resident (~14.1 GiB INT4 LLM + ~0.25 GiB Q4 KV @ 64K)
xe-serve serve --model ~/models/Muse-Glimmer-1.5-30B-INT4 \
  --kv-quant int4 --max-seq 65536 --no-vision --prefix-cache --port 8000

# 1x Arc Pro B60 (24 GB) — 100% resident + DFlash-2 K=15
xe-serve serve --model ~/models/Muse-Glimmer-1.5-30B-INT4 \
  --dflash ~/models/Muse-Glimmer-1.5-30B-INT4-assistant --dflash-k 15 \
  --kv-quant int4 --max-seq 262144 --prefix-cache --port 8000

# 1x Arc Pro B65 / B65 Super / B70 (32 GB) — 100% resident + DFlash-2 K=15
# (For 1M single-card context, raise --max-seq 1048576 — ~3.9 GiB Q4 KV)
xe-serve serve --model ~/models/Muse-Glimmer-1.5-30B-INT4 \
  --dflash ~/models/Muse-Glimmer-1.5-30B-INT4-assistant --dflash-k 15 \
  --kv-quant int4 --max-seq 262144 --prefix-cache --port 8000

# 2x Arc B580 (24 GB) / 2x Pro B50 (32 GB) / 2x Pro B60 (48 GB) / 2x Pro B70 (64 GB) — TP=2 + DFlash-2 + 1M
# (Add --kv-quant int4 on 2x B580 / 2x Pro B50 so 1M KV stays ~3.9 GiB)
xe-serve serve --model ~/models/Muse-Glimmer-1.5-30B-INT4 \
  --tp 2 --dflash ~/models/Muse-Glimmer-1.5-30B-INT4-assistant --dflash-k 15 \
  --max-seq 1048576 --prefix-cache --port 8000

# 4x / 8x GPUs — multi-GPU PP + 1M ctx
xe-serve serve --model ~/models/Muse-Glimmer-1.5-30B-INT4 \
  --pp auto --devices all --max-seq 1048576 --prefix-cache --port 8000
```

---

## 5. Verified Live Receipts (`1×` & `2× Arc Pro B70`, `v0.17.0-rc.1`)

All speed figures below use **real model-card sampling (`T=1.0, P=0.95, K=64, seed=42`)**, exact QAT `W4A8` (zero lossy `W4A4`), native 50L Vision loaded (`1.57 GiB`), and `--kv-quant int4` on `meta-models/Muse-Glimmer-1.5-30B-INT4` + `INT4-assistant`:

| Depth | `1× B70` Prefill | `1× B70` Serial | `1× B70` `DFlash-2 K=11` | `2× B70 --tp 2` Prefill | `2× B70 --tp 2` Serial | `2× B70 --tp 2` `DFlash-2 K=15` |
|---:|---:|---:|---:|---:|---:|---:|
| Short coding | `855.5` | `35.58` | **`70.13–137.49`** (`3.23–6.30 t/s`) | `1,560.8` | `58.43` | **`87.10`** (`63/63` `ndiff = 0`) |
| `4K` | **`2,810.8`** (`1.46 s`) | `33.92` | **`58.53`** (`3.10 t/s`) | **`3,771.6`** (`1.09 s`) | `55.16` | **`108.84`** (`4.06 t/s`) |
| `16K` | **`2,502.4`** (`6.55 s`) | `32.72` | **`66.63`** (`4.10 t/s`) | **`3,501.1`** (`4.68 s`) | `50.90` | **`95.51`** (`4.10 t/s`) |
| `32K` | **`2,193.9`** (`14.94 s`) | `31.10` | **`114.31`** (`8.47 t/s`) | **`3,223.6`** (`10.16 s`) | `46.76` | **`186.53`** (`9.77 t/s`) |
| `64K` | **`1,760.8`** (`37.22 s`) | `28.36` | **`94.83`** (`9.07 t/s`) | **`2,769.1`** (`23.67 s`) | `42.16` | **`71.66`** (`4.34 t/s`) |
| `128K` | **`1,202.2`** | `24.21` | **`59.60`** (`8.47 t/s`) | **`2,122.3`** | `35.27` | **`112.81`** (`9.77 t/s`) |
| `256K` | **`724.9`** | — | **`36.25`** (`8.47 t/s`) | **`1,381.8`** (`189.7 s`) | — | **`77.54`** (`10.58 t/s`) |
| `1M` fit (`4K` prompt) | **`2,787.9`** | — | **`69.28`** (`19.15 GiB` total, `--no-vision`) | **`3,781.9`** (`BF16 KV`) | — | **`124.45`** (`15.10 GiB`/GPU) |

- **`--pp 2` (`2× Arc Pro B70`, zero AllReduce prefill waves):** `4K` `3,581.9` · `16K` **`3,834.2 tok/s`** (`4.27 s`) · `64K` **`2,922.8 tok/s`** (`22.42 s`).
- **`[TS-MBU]` (`1× B70`, `608 GB/s` peak):** `lm_head` **`572.47 GB/s` (`94.16% MBU`)**, fused `mlp_gu` **`554–560 GB/s` (`91.2–92.2% MBU`)**, `mlp_down` **`535–550 GB/s` (`88.1–90.5% MBU`)**; full 52-layer `M=12` verify = **`35.37 ms` GPU active** (`0.121 ms` gaps across `637` launches = **`99.66%` busy**).
- **`v0.19.0` EXL3, batching & zero-copy updates (`1× B70`, `n=3` real sampling `T=1.0, P=0.95, K=64`):**
  - **EXL3 `4.0bpw` + `DFlash-2 K=11` (`5.0bpw` assistant):** `C=1` plain **`35.11` → `66.36 tok/s` (`1.89×`, `tau=3.05`, `18.8%` acc; greedy `ndiff = 0`, `128/128`, `drafted=412`)**.
  - **Continuous batching (`C=8 / C=16`):** **`221.70 tok/s` (`C=8`, `6.31×`)** / **`344.65 tok/s` (`C=16`, `9.82×`)**.
  - **Opt-in `XE_MUSE_KV_ZEROCOPY=1` (`#383`, `C=8`, `max_seq=8192`, `3,941`-tok shared prefix, BF16 KV, no `--dflash`):** `2.03 GiB` KV → **`1.22 GiB` static + `0.09 GiB` paged pool** (`-35.5%` KV VRAM, `2.50×` dedup), TTFT `20.89 → 12.02 s` (`-42.5%`, `1.74×`), agg `35.43 → 50.95 tok/s` (`1.44×`); greedy `8/8` serial exact (`7/8` concurrent `C=8`, `1` BF16 paged-vs-contiguous tie-break).
  - **Opt-in `XE_MUSE_DFLASH_L2_HEAD=1` (`20.7 MiB` L2 shortlist head) & `--dump-eats64`:** enable L2 head only when paired with a corpus-frequency vocabulary map (`>= 92%` hit); keep OFF on cold prose.
  - **Shared kernel upgrades (`#394`, `#397`):** Muse NVFP4 inherits the 3-op signed-shift `E2M1` SWAR unpack in `xe2_common.h` (`1.06–1.13×` kernel-level, byte-identical, `0 B` spill); Muse EXL3 `mul1` inherits the branchless `b8`/`b10` decode unpack improvements (`ndiff = 0`).
- **Parity & 0-spill verification:**
  1. `0 B` register spill on BOTH `bmg_g21` and `bmg_g31` across every dispatched kernel (`muse_glimmer_ops` 256-GRF + `muse_glimmer_ops_decode128` 128-GRF, enforced at build time and load time via `spillMemSize == 0`).
  2. Bit-exact greedy speculative parity (`ndiff = 0`): `1×` serial vs `DFlash-2 K=11` **`63/63`**, `2× --tp 2` serial vs `DFlash-2 K=15` **`63/63`**, native 50L Vision serial vs `DFlash-2 K=11` **`25/25`** + verbatim OCR on non-square shapes & bar charts; Needle-in-a-Haystack **`4/4` (`100%`)** exact recall (`8K` `int4`, `64K` `int4` & `bf16`, `256K` `2× --tp 2` `int4`).
  3. **Hard precision rule:** `W4A4` activation quantization on `W4A8`/BF16 QAT checkpoints is permanently banned (caused false refusal on a benign coding prompt) and completely absent from the codebase.
