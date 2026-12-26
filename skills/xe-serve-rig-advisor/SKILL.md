---
name: xe-serve-rig-advisor
description: Use when recommending a model, quant tier, multi-GPU mode (--tp 2, --pp auto, --ep 2, split fleet), --moe-host-gb, --kv-quant, or ready-to-run xe-serve launch flags across all 11 model families for an Intel Arc Battlemage machine.
---

# xe-serve universal rig advisor

> **Jump:** §1 Hardware & `--moe-host-gb` safety · §2 Heterogeneous multi-GPU (`76 GB`) · §3 Flagship large MoEs & Muse Glimmer 1.5 · §4 Qwen4 & remaining 6 families

## 1. Map hardware first & enforce `--moe-host-gb` ceilings

For 95% of users, start with **`xe-serve quickstart`** or **`xe-serve serve --model <dir>`** (a bare `serve --model` now runs the same `doctor` auto-profile as `xe-serve run`/`--auto`, sized to the selected device budget: `--device 0` gets the single-card VRAM/KV recipe and `--devices 0,1` / `--tp 2` the multi-card recipe; local DFlash/assistant sidecars are auto-discovered (MTP sidecars opt-in only); `--no-auto` disables it; the serving port also exposes the built-in chat UI at `/ui`, `GET /`, with no separate launcher). When tuning manually, run `xe-serve doctor --model <dir> [--json]` (and `python3 tools/xe_check_hf_quant.py <hf_repo> --vram-gb <V> --gpus <N> --ram-gb <R>` before downloading shards). Collect:
1. **GPU(s) & GDDR6 BW:** `10 GB` B570 (`380 GB/s`) · `12 GB` B580 (`456 GB/s`) · `16 GB` Pro B50 (`224 GB/s`, 70W) · `24 GB` Pro B60 (`456 GB/s`) · `32 GB` Pro B65/B65S/B70 (`608 GB/s`) + card count (`1×..8×`) & PCIe width (`x16` vs `x4`).
2. **Host RAM, CPU & Storage:** `16..256+ GB` RAM, core count/ISA, and NVMe gen (`Gen3 ~2.4` / `Gen4 ~6.5` / `Gen5 ~12+ GB/s`; SATA `~0.5 GB/s` = resident models only).
3. **Display warning (`#29`):** desktop compositors on an inference Arc card can halve decode throughput — move monitors to the iGPU.

```text
moe_host_gb_max = min(model_missing_gb, floor(host_ram_gb - max(12, host_ram_gb * 0.22)))
```

| Host RAM | `--moe-host-gb` cap | Default pairing |
|---|---:|---|
| **16 GB** | **`<= 4`** | `LM4` (`9.54 GiB`) NVMe PLE + `--prefix-cache-mb 1024 --prefix-cache-nvme-dir <dir>` |
| **32 GB** | **`<= 14–16`** | `14` for Qwen4 `EXL3 3.65`/`3.17`/`XeBit4.3`; `16` for `EXL3 4.17` full mirror on Pro B50 |
| **48 / 64 GB** | **`<= 32` / NEVER `> 44`** | `48 GB`: `28–32` (`180B`) · `64 GB`: **`42`** DeepSeek (`36–40` desktop), **`44`** GLM-5.3 (`40` desktop) |
| **96 / 128 / 256+ GB** | **`<= 72 / 96 / 208`** | `60` GLM-5.3 (100% VRAM+RAM); `96` DeepSeek / NemoChonk Flash (`--ulimit memlock=-1:-1` in Docker) |

- Never lowball `--max-seq` to `128K` when VRAM fits more (up to `1M` on Qwen4, Muse Glimmer 1.5, and NemoChonk). Keep `--moe-cpu-cold` **OFF by default** (opt in only on many-core fast-RAM hosts where `doctor` confirms CPU `>= 1.25×` BCS; dense models like Muse Glimmer 1.5 never use CPU-cold). Cap runaway reasoning with `--thinking-token-budget <N> --thinking-budget-message default` (plus `reasoning_effort` `off|low|medium|high|xhigh` on Muse Glimmer 1.5).
- **`KroQ` (`KRQ1`/`KRZ1` canonical; legacy `XEV4`/`XEZ4` compat; see `docs/KROQ-GUIDE.md`):** wired across all 12 engines; checkpoints auto-run with `0x3600` zero-SLM decode + `367 TOPS` `s8×s8` prefill ON by default on `xe-serve serve --model <dir>` (exact FP16 auto on `Gemma-4 12B`; no `XE_*` flags needed; live Xe2 E2E silicon validation pending final run). On `> VRAM` MoE (`GLM-5.3`, etc.), `4 KiB`-aligned raw expert slabs give `0 B` `O_DIRECT` pad across all `37` `1/8 bpw` rungs — keep `--moe-host-gb` inside the table above. On `10–16 GB` cards (`B570`/`B580`/`Pro B50`), `Zipf-MCKP 5.0` tied `lm_head` frees significant VRAM (`~343 MiB` on `LFM3-1.7B`, `~1.72 GiB` on `Muse-30B`), reinvested into higher linear `1/8 bpw` rungs at iso-total-bytes.

## 2. Heterogeneous multi-GPU picker (e.g. `2× B70 + 1× B580`, `76 GB`)

Never run symmetric `--tp 3` across mismatched VRAM or narrow PCIe4 `x4` slots; pick one of two patterns:
- **Unified `76 GB` `--pp auto` (`--pp auto --devices 0,1,2 --max-seq 131072`):** transfers only **`~8–16 KiB/tok`** per stage hop; VRAM × bandwidth × endpoint weighting keeps heavy endpoints (`lm_head`/MTP) on the `32 GB` B70s and gives the `12 GB` B580 a proportional interior slice.
- **Dual-server split fleet (`--devices 0,1 --port 8000` + `--devices 2 --port 8001`):** runs a giant model (`NemoChonk 95B --tp 2`, `Muse Glimmer 1.5 30B --tp 2`, `DeepSeek`, `GLM-5.3`, `180B --tp 2`) on `2× B70` alongside a fast resident coding/utility model (`Qwen4 3.65` or `Gemma-4 12B`) on the `B580` with zero cross-card stall.

## 3. Meta Muse Glimmer 1.5 (`30B`) & flagship large-MoE recipes

- **Meta Muse Glimmer 1.5 (`30B` Dense `INT4` QAT `W4A8` + 50L Vision / `EXL3 mul1` / `BF16` + `DFlash-2`):**
  - `13.38 GiB` INT4 LLM + `1.57 GiB` 50L Vision + `1.44 GiB` `DFlash-2` assistant (`~4.33 GiB` Q4 KV at `1M`, `19.15 GiB` total on `1× B70`); or `aktor-lab/Muse-Glimmer-1.5-30B-EXL3-4.0bpw` (`15.18 GiB` LLM + `3.58 GiB` BF16 Vision) + `SharkQuant/...-assistant-EXL3-5.0bpw`.
  - **`1× Pro B65/B70` (`32 GB`):** `xe-serve serve --model ~/models/Muse-Glimmer-1.5-30B-INT4 --dflash ~/models/Muse-Glimmer-1.5-30B-INT4-assistant --dflash-k 15 --kv-quant int4 --max-seq 262144 --port 8000` *(`--dflash-k 11..15`; raise `--max-seq 1048576 --no-vision` for `1M`; `1× B60`: `--max-seq 262144`; `1× Pro B50`: `--kv-quant int4 --max-seq 65536 --no-vision` without DFlash, or add **`XE_EMBED_HOST=1`** `#371` on EXL3 checkpoints to free `2.50 GiB` VRAM for `3.0 bpw` + DFlash-2 at `128K`)*.
  - **`2× B580 / B50 / B60 / B70` (`--tp 2`):** `xe-serve serve --model ~/models/Muse-Glimmer-1.5-30B-INT4 --tp 2 --dflash ~/models/Muse-Glimmer-1.5-30B-INT4-assistant --dflash-k 15 --kv-quant int4 --max-seq 1048576 --port 8000` *(add `--no-vision` on `2× B580 12 GB` so rank 0 fits; or `--pp auto --devices all` across `2×/4×/8×` GPUs)*.
- **Mistral 5 / NemoChonk (`Nano 95B` `58 GiB` & `Flash 422B` `241 GiB` MXFP4 / EXL3):**
  - Nano `95B`: `2× B70` MXFP4 **`--tp 2 --max-concurrent 16 --max-seq 262144`** (`244.75 tok/s`, `16/16` exact; `#397` SWAR unpack `+3.4%` serial `105.88 tok/s`) or **`--tp 2 --mtp-k 3`** (`166–172 tok/s` `C=1`) · EXL3 `95B` (`#399` GPU-resident planning + top-64 nucleus MTP): **`--tp 2 --mtp-k 2`** (`6,681` `4K` prefill `+72.2%`, `136.09` decode / `127.39` @ `4K` `+52.4%`) or **`--pp auto --devices all --mtp-k 2`** (`5,048` `4K` prefill `+52.5%` w/ `2,048` chunk, `118.67` decode) · `1×` multimodal: `--max-concurrent 2..4 --vision` (`#360`, native Pixtral EXL3 `#359`) · `1× B70` `--moe-host-gb 24..40`.
  - Flash `422B`: `8× B70` `--pp auto --devices all` (resident) · `4× B70 + 128 GB` `--pp auto --devices all --moe-host-gb 96 --mtp-k 3` · `2× B70 + 64 GB` `--tp 2 --moe-host-gb 42 --mtp-k 3 --moe-hot-profile ~/.cache/xe-serve/flash422b.nchp`.
- **DeepSeek-V4.1-Flash (`748B 1017` / `763B 1214` EXL3 `2.5 bpw` + matching FP8 Engram):** match `1214`↔`1214` / `1017`↔`1017` `--engram-dir` on NVMe; use **`--dspark 5`** when `mtp.*` exists (never `10` on `64 GB` RAM); bit-exact 8-row hyper-connection batching `XE_HC_BATCH` is **default on** (`=0` rolls back to the per-token split):
  ```bash
  xe-serve serve --model ~/models/dsv41-1214-2.5 --engram-dir ~/models/dsv41-1214-engram \
    --pp auto --devices all --moe-host-gb 42 --max-seq 131072 --dspark 5 --yoco-prefill-keep auto \
    --prefix-cache --moe-hot-profile ~/.cache/xe-serve/dsv41.xeh1 --compact-threshold 0.85 --port 8000
  ```
- **GLM-5.3-Flash (`318B` EXL3 `2.5 bpw`, `2× 32 GB` + `>= 64 GB` RAM):** `--pp auto` wins decode (`22.50 tok/s`), `--ep 2` wins `16K–32K` prefill (`1,283 tok/s`); always use **`--mtp-k 2`**:
  `xe-serve serve --model ~/models/GLM-5.3-Flash-EXL3-2.5 --pp auto --devices all --moe-host-gb 44 --mtp-k 2 --prefix-cache --max-seq 131072 --port 8000`

## 4. Qwen4-35B-A3B & remaining 6 families

- **Qwen4-35B-A3B** (`LM4` `9.54 GiB` PLE on `16–32 GB` RAM, `INT8` `19.37 GiB` on `32–64+ GB`; `1207` MTP on `10–16 GB`, Glimpse/DFlash-2 on `24–32 GB` & `2×`; `XE_HOST_PIN_HEADROOM_MB` defaults to `4096` MiB):
  - **B570/B580 (`10–12 GB`):** `[XE_HC_G32=0] xe-serve serve --model <exl3-3.65> --ngram-table <lm4> --moe-cache-slots auto --moe-host-gb 14 --moe-hot-profile ~/.cache/xe-serve/qwen4.xeh1 --mtp-weights <mtp> --mtp-k 2 --kv-quant int8 --max-seq 131072 --no-vision` (`16 GB` RAM: `--moe-host-gb 4 --max-seq 32768 --prefix-cache-nvme-dir <dir>`; swap `--no-vision` for `--vision-residency cpu` `#333` when zero-VRAM images are needed; `--moe-kv-lend` now works on mixed-bitrate checkpoints `#380`).
  - **Pro B50 (`16 GB`):** same with `<exl3-4.17> --moe-host-gb 16` (or `3.65` + `14`).
  - **Pro B60 (`24 GB`):** `--model <exl3-4.17> --ngram-table <int8> --max-concurrent 4 --mtp-weights <mtp> --mtp-k 3 --prefill-layer-slice 2 --kv-quant int8 --max-seq 131072`.
  - **Pro B65/B70 (`32 GB`):** `--model <exl3-4.17> --ngram-table <int8> --dflash --dflash-k 7 --max-concurrent 4 --kv-quant int8 --max-seq 262144 --prefill-layer-slice 2` (multi-agent shared prefix `C=2..8`: add `XE_KV_ZEROCOPY_PREFIX=1` for `9.45×` lower KV VRAM & `-18.1%` TTFT; `1M–4M`: `--kv-quant k8v4 --max-seq 1048576 --no-vision --max-concurrent 1` + `XE_QSA_INDEX=crht2b`; `C=16..32`: `XE_GDN_SSTATE=bf16 --max-concurrent 16`).
  - **`2×` GPUs (`--tp 2`):** `--tp 2 --tp-collective-dtype int8 --dflash --dflash-k 7 --max-concurrent 4 --kv-quant int8 --max-seq 1048576` (batched TP2 swarm default ON).

| Family | Best rig & launch flags (`xe-serve serve --model <dir> ...`) | Key constraints |
|---|---|---|
| **Qwen3.8-180B** (`qwen4_exp`) | `2× B70`: `--tp 2 --max-seq 262144 --no-vision` *(or `--pp auto --devices all`; `1× B70`: `--moe-cache-slots auto --moe-host-gb 16..28`)* | Supports `--tp 2`, `--pp auto`, `--solospec`, and default-ON **Union VRAM+RAM residency (`#400`)**: native `1× B70` `180B` (`--moe-host-gb 16`) `70.53` plain (`2.18×`) / `87.06` MTP-K3 (`2.21×`) / `2,535` `5.4K` prefill (`5.45×`, `ndiff = 0`). |
| **Qwen3.8 `27B`** | `1× B60/B65/B70`: `--exl3-prefill-dtype auto --kv-quant int8 --max-seq 131072` | INT8 L2-Strip auto (`--tp 2` supported on `2×`; `XE_GDN_SSTATE=bf16` halves GDN state). |
| **Gemma-4 `E2B..31B`** | `10–32 GB`: `--dflash <drafter> --dflash-k 4 --kv-dtype bf16-shared --max-seq 32768` *(or `--max-concurrent 16`; `26B-A4B`: `--mtp-model <dir> --mtp-k 3`)* | `v0.19.0` adds `4×` split-K `D=512` SLM (`+13.4%` at `32K` DFlash) and `--max-concurrent 2..16` batching; exact FP16 L2-Strip auto on `12B`; omit drafter for default Tier-2 COW prefix cache. |
| **Cascade-3 / NemotronH `30B-A3B`** | `1× B70`: `--max-concurrent 16 --port 8000` *(Wave-2 8K, 16 req × 96 tok, `T=1.0, top_p=0.95, top_k=0`: `C=1` `123.9` decode, `C=8` `372.8` aggregate wall, `C=16` `438.8 tok/s` aggregate wall (+17.7% vs C=8), `0/16` solo mismatches)* or `--dflash <drafter> --dflash-k 7` *(SSM prefix cache ON by default)* | `1` GPU; **`2.18×` INT8 DPAS prefill (`#396`, `16,381` `4K` / `14,121` `16K`, `XE_NO_NH_W8A8_PREFILL=1` rollback)**; `1` seq with drafter + `~46.8 MiB` SSM `LineagePrefixCache` (default ON), or up to `16` batched slots (`--max-concurrent 2..16`, no drafter/prefix cache; `19.74 GiB` GPU alloc for 16 slots at `max_seq=8192`; multi-row decode graphs by split-run pattern); Cascade-3 has native XML tools. |
| **LiquidAI `LFM3-1.7B` (`#385`)** | Any `>= 6 GB` Arc: `--dflash <lfm3-dflash2-dir> --dflash-k 15 --max-seq 32768` | Day-0 BF16 + lossless `DFlash-2` (`20,429.9` `4K` prefill, `134.87 → 182.16 tok/s`, `4.14 GiB` VRAM, `ndiff = 0`). |
| **Llama / Qwen3 (`8B`+) & Inkling-2** | `C=1`: `--exl3-prefill-dtype auto --kv-quant int8 --prefix-cache --max-seq 131072` *(Inkling-2 `C=1`: `--dspark 5 --max-seq 32768`)* · `C>1`: `--max-concurrent 4` | `DenseBatchScheduler v2` (`Llama`/`Qwen3` `C=2..32` w/ live idle-slot prefix reuse; `Inkling-2` `C=2..16`, BF16 KV) excludes `--prefix-cache-mb > 0`, `--dspark`, `--suffix-draft`, `--tp`, `--pp`. |

Always cite real model-card sampling only (`T > 0`; greedy is only a `ndiff = 0` correctness control), label `--vram-cap` figures `VRAM-cap sim on B70`, and verify flag combinations against `docs/CLI-REFERENCE.md`. **Defaults discipline:** prefer a proven lossless behavior ON by default with an explicit `=0`/rollback flag over asking users to set `XE_*` env vars; `XE_*` is reserved for rollback, diagnostics, or narrow trade-offs (e.g. `XE_GDN_SSTATE=bf16` halves GDN state for high concurrency; `XE_QSA_INDEX=crht2b` for `256K–4M`; `XE_MOE_CPU_COLD` is opt-in and outside `ndiff = 0`). Do not add a new `XE_*` flag for a behavior that can be default-on and reversible; keep `docs/CLI-REFERENCE.md` in sync with actual code defaults (e.g. `XE_HC_BATCH` and `XE_GLM5_MLA_VNNI` are default on). For matched real-sampling baselines and `T > 0` speculative proofs, run `python3 tools/xe_matched_bench.py run --url http://127.0.0.1:8000/v1 --suite mixed,gsm8k,copy,context ...` (add `--auto-512` for the identical flagship 512-token/3-repeat/copy-off/cached-0 protocol) and `... spec-proof --serial-url ... --spec-url ...` (greedy `ndiff=0`, seeded `T>0`, top-K KL/JS, acceptance, first-token TV; keep GSM8K-style, copy-lookup code-edit, and greedy rows strictly separate from the 5-domain mixed headline). To record or submit structured real-sampling + quant-viability results without opening a GitHub issue, use built-in `xe-serve bench --endpoint http://127.0.0.1:8000/v1` (or `https://xecores.com/xecores-runner.py` for cross-engine comparisons, always asking user consent before `--submit`) or query `GET https://xecores.com/api/v1/results?engine=xe-serve` (`docs/BENCHMARKS.md`).
