# Agent Upgrade Guide — `xe-serve v0.19.0`

> **Mandatory 0-spill `v0.19.0` kernel pack:** **`47` modules** (`38` required + `9` optional), **`141` files** (`47` `bmg_g21` + `47` `bmg_g31` + `47` `.spv`), **`1,281` unique kernels**, **`0 B` spill** on both `bmg_g21` and `bmg_g31`, and **`0 / 47` Float64 `.spv`**.
> Pinned release kernel pack `xe-serve-kernels-v0.19.0.tar.gz`, SHA-256 `b2ced98dc736582aec7a0e07528d64bea842a2da56b3eec087e724fb8ff6af39`. Run `xe-serve update` (or `git pull --ff-only && ./install.sh --install-bin`, or `bash kernels/build_all.sh` locally with `ocloc`) once `v0.19.0` is tagged.

---

## Start Here (95% of Users Need 1 Command)

Most users do **not** need to memorize flags or `XE_*` environment variables. Every lossless `v0.19.0` speed, stability, and prefix-cache upgrade is **ON by default**, and the built-in hardware detector wires optimal GPU topology, KV quantization, context length, and host offload automatically:

```bash
xe-serve quickstart                 # detect Arc GPUs + RAM, print exact download & serve commands
xe-serve run --model ~/models/<dir> # zero-flag serve (--auto via xe-serve doctor; CLI flags override)
```

---

## What This Means for Your Hardware

| Your Rig | What you actually get in `v0.19.0` | Copy-Paste Starting Point |
|---|---|---|
| **`1× B570 / B580` (`10–12 GB`)** | **Union VRAM+RAM 3-tier MoE residency (`#400`)** (`VRAM-cap sim on B70` `11.2 GiB`: `1.16×–1.48×` decode / `2.20×–6.85×` prefill, `ndiff = 0`), zero-VRAM Qwen4 CPU Vision (`--vision-residency cpu`, `#333`), `--moe-kv-lend` on mixed-bitrate checkpoints (`#380`), Layer-Major prefill + post-Slab-Loan re-warm (`#387`/`#386`/`#332`), Day-0 **`LiquidAI LFM3-1.7B + DFlash-2`** (`4.14 GiB` VRAM), **Gemma-4 `12B` `32K` `+13.4%`** (`4×` split-K `D=512` SLM), `XEH1` warm MoE profile (`--moe-hot-profile`), host wait-killer fixes (`#363`/`#369`/`#374`), clean `SIGINT`/`SIGTERM` teardown (`#266`), and `11/11` engine guards. | `xe-serve run --model ~/models/Qwen4-35B-A3B-exl3-3.65` *(add `--vision-residency cpu` for zero-VRAM images, or `--no-vision` for max KV)* |
| **`1× Pro B50` (`16 GB`)** | Everything above plus **`Muse Glimmer 1.5 30B` INT4 (`64K` resident)** and **`EXL3` + `XE_EMBED_HOST=1`** (`-2.50 GiB` VRAM, `#371`, fits EXL3 `3.0 bpw` + DFlash-2 at `128K`), Qwen4 `EXL3 4.17` (`--moe-host-gb 16` + `.xeh1`), and **`4.2×` faster Docker builds** with non-root `xe` user (`#335`). | `xe-serve run --model ~/models/Qwen4-35B-A3B-exl3-4.17` *(or `XE_EMBED_HOST=1 xe-serve serve --model <muse-exl3> --dflash <assistant> --kv-quant int4 --max-seq 131072`)* |
| **`1× Pro B60` (`24 GB`)** | `100%` resident Qwen4 + **`XE_KV_ZEROCOPY_PREFIX=1`** (`9.45×` lower KV VRAM for `C=2..8` shared-prefix swarms) + HTTP 500 prefix-upload fix (`#365`), **Muse Glimmer 1.5** continuous batching (`C=8..16`) + image-aware prefix cache (`#384`) + `XE_EMBED_HOST=1` (`-2.50 GiB` VRAM, `#371`) + `XE_MUSE_KV_ZEROCOPY=1`, and **Gemma-4 `12B`** `32K` `+13.4%`. | `xe-serve run --model ~/models/Qwen4-35B-A3B-exl3-4.17 --max-concurrent 4` *(or Muse with `--dflash <assistant> --kv-quant int4 --max-seq 262144`)* |
| **`1× Pro B65 / B70` (`32 GB`)** | **Cascade-3 `2.18×` INT8 DPAS prefill (`16,381 tok/s` `4K`, `#396`)** + `C=8` `2.89×` (`361.07 tok/s`), **Qwen3.8-180B Union 3-tier offload (`#400`)** `2.18×` plain (`70.53`) / `2.21×` MTP-K3 (`87.06`) / `5.45×–11.90×` prefill, **Qwen4 EXL3 `#394`** `+2.90%` serial (`133.74 tok/s`) + `XE_KV_ZEROCOPY_PREFIX=1` (`-89.4%` KV VRAM) + **`C-RHT-2b` `4M` index** (`7.53×` smaller) + Vision scratch fix (`#391`/`#389`), **Muse Glimmer 1.5** `DFlash-2 K=11` `1.89×` (`66.36`) + `C=16` `9.82×` (`344.65`) + image prefix cache (`#384`) + `XE_MUSE_KV_ZEROCOPY=1`, **NemoChonk** native Pixtral EXL3 (`#359`) + 4-slot multimodal (`#360`) + Adaptive MTP=2 (`#392`), **LFM3-1.7B + DFlash-2** (`20,430` prefill, `182.16 tok/s`), and Intel Compute Runtime `26.44` (`+0.95 GiB` usable VRAM). | `xe-serve run --model ~/models/Qwen4-35B-A3B-exl3-4.17` *(or `--dflash --dflash-k 7 --max-concurrent 4 --kv-quant int8 --max-seq 262144 --prefill-layer-slice 2`)* |
| **`2× Pro B50 / B60 / B70` (`32–64 GB`)** | Everything above plus **NemoChonk Nano `95B` EXL3 `--tp 2` / `--pp auto` (`#399`)** (`+72.2%` `4K` prefill `6,681 tok/s`, `+52.4%` `4K` MTP-K2 `127.39` / `136.09` short; `--pp auto` `5,048` `4K` prefill / `118.67` MTP-K2), **NemoChonk MXFP4 `--tp 2`** `C=16` **`244.75 tok/s`** (`2.70×`, `#368`) + **SWAR unpack `#397`** (`+3.4%` serial `105.88`), Pixtral XMX Vision (`1.93×` VRAM / `1.64×` RAM, `#265`), **`TP=2` fused EXL3 shared expert**, **GLM-5.3** grouped FP8 MoE XMX (`#379`) + `PP2`/`EP2`, and **DeepSeek-V4.1** blocked BF16 XMX (`#382`) + `PP2`/`EP2`. | `xe-serve serve --model ~/models/NemoChonk-Nano-95B --tp 2 --max-concurrent 16 --max-seq 262144` *(EXL3 `95B`: `--tp 2 --mtp-k 2` or `--pp auto --devices all --mtp-k 2`)* |
| **`DG2 / Intel Arc A-series` (`#204`)** | Experimental **`acm_g10`** target plumbing, build support, and SG16 DPAS shims for Alchemist bring-up (Battlemage `bmg_g21`/`bmg_g31` remains the primary supported target). | Build with `ocloc` for experimental bring-up; Battlemage remains primary. |
| **`16–32 GB RAM` Rigs** | Configurable **`XE_HOST_PIN_HEADROOM_MB`** (`#376`, default `4096` MiB `MemAvailable` floor so pinned DMA never freezes Linux), `LM4` (`9.54 GiB`) PLE + `--moe-host-gb 4` (`16 GB`) / `14–16` (`32 GB`), Layer-Major prefill when host prefix budget is `0` (`#387`), and Tier-3 NVMe prefix spillover (`--prefix-cache-nvme-dir`). | `xe-serve run --model ~/models/Qwen4-35B-A3B-exl3-3.65 --moe-host-gb 4` *(16 GB RAM; `14` on 32 GB)* |

---

## 1. Verified Post-Fix End-to-End Highlights (`v0.19.0`, Real Model-Card Sampling)

Every speed, VRAM, and TTFT figure below is an `n=3` median on native **`1×` or `2× Intel Arc Pro B70`** (`32 GB`, `608 GB/s`) under each model's published real sampling (`T > 0`). Greedy runs are used **strictly** for bit-exact parity (`ndiff = 0`, verified with `drafted > 0` on every speculative arm) — never as headline `tok/s`.

| Model / Workload | Baseline | Post-Fix `v0.19.0` | User-Facing Impact |
|---|---:|---:|---|
| **Muse Glimmer 1.5 `30B` EXL3** (`1× B70`, `C=1` plain vs `DFlash-2 K=11`) | `35.11 tok/s` | **`66.36 tok/s`** | **`1.89×` decode** (`ndiff = 0` greedy, `128/128`, `drafted = 412`) |
| **Muse Glimmer 1.5 `30B` EXL3** (`1× B70`, `C=8` & `C=16` batching) | `35.11 tok/s` (`C=1`) | **`221.70`** (`C=8`) · **`344.65`** (`C=16`) | **`6.31×` (`C=8`) · `9.82×` (`C=16`)** aggregate throughput |
| **Muse Glimmer 1.5 `30B` EXL3** (`XE_MUSE_KV_ZEROCOPY=1`, `C=8`, `3.9K` shared prefix) | `2.03 GiB` KV · `20.89 s` TTFT | **`1.31 GiB` KV** (`1.22` + `0.09` paged) · **`12.02 s` TTFT** | **`-35.5%` KV VRAM · `-42.5%` TTFT (`1.74×`) · `1.44×` agg** (`35.43 → 50.95 tok/s`; `8/8` serial exact) |
| **Qwen4-35B-A3B EXL3 `4.17`** (`1× B70`, `#394` branchless unpack & single-wave `qkv+z`) | `129.98` serial · `186.21` MTP-K2 | **`133.74` serial · `189.47` MTP-K2** | **`+2.90%` `C=1` serial · `+1.75%` MTP-K2** (`ndiff = 0`, byte-identical) |
| **Qwen3.8-180B & Qwen4 3-tier Union Residency** (`#400`, `XE_MOE_UNION=1`, `--moe-host-gb 16`) | Native `1× B70` `180B`: `32.36` / `39.35` MTP-K3 · `465.1` `5.4K` prefill | **`70.53` plain · `87.06` MTP-K3 · `2,534.6` `5.4K` prefill** | **`2.18×–2.21×` decode · `5.45×–11.90×` prefill** (`t3/tok 23.56 → 0.15`, `ndiff = 0`; `VRAM-cap sim on B70` `35B` `11.2 GiB`: `1.16×–1.48×` dec / `2.20×–6.85×` pref) |
| **Qwen4-35B-A3B EXL3 `4.17`** (`XE_KV_ZEROCOPY_PREFIX=1`, `C=8`, `~4K` shared prefix, `int8` KV) | `1.89 GiB` KV · `0.49 s` TTFT | **`0.20 GiB` peak live KV** · **`0.40 s` TTFT** | **`9.45×` lower KV VRAM (`-89.4%`) · `-18.1%` TTFT** (`346.6 → 354.7 tok/s`; `8/8` serial & `8/8` `C=8` exact) |
| **NemotronH / Cascade-3 `30B` XeBit4** (`1× B70`, `#396` INT8 DPAS prefill + `#373` + `C=8`) | `7,512` `4K` / `6,816` `16K` prefill · `125.11` (`C=1`) | **`16,381` `4K` · `14,121` `16K` prefill · `361.07` (`C=8`)** | **`2.18×` `4K` / `2.07×` `16K` prefill** (KL `0.0085` vs `0.0079` BF16-rounding ctrl, `XE_NO_NH_W8A8_PREFILL=1` rollback) + **`2.89×` `C=8`** (`8/8` exact) |
| **LiquidAI `LFM3-1.7B` + `DFlash-2`** (`1× B70`, `#385`, Day-0 11th family) | `134.87 tok/s` (`3.50 GiB`) | **`182.16 tok/s`** (`4.14 GiB`) · **`20,429.9 tok/s`** `4K` prefill | **`1.35×` decode** (`+0.64 GiB` drafter; `ndiff = 0` greedy, `128/128`, `drafted = 450`) |
| **NemoChonk Nano `95B` EXL3 `3.12 bpw`** (`2× B70`, `#399` GPU-resident planning + top-64 nucleus + `2048` PP chunk) | `--tp 2`: `3,879` `4K` prefill · `83.6` `4K` MTP-K2 · `--pp auto`: `3,310` `4K` prefill | **`6,681` `4K` prefill · `127.39` `4K` / `136.09` short MTP-K2 · `5,048` PP `4K` / `118.67` PP MTP-K2** | **`+72.2%` `--tp 2` prefill · `+52.4%` `4K` MTP-K2 · `+52.5%` `--pp auto` prefill** (`ndiff = 0`, Pixtral Vision `4/4`) |
| **NemoChonk Nano `95B` MXFP4** (`2× B70 --tp 2`, `#368` + `#397` SWAR unpack) | `90.70` (`C=1`) · `102.40` SWAR base | **`244.75` (`C=16`) · `105.88` (`C=1` SWAR)** · `6,618` `12.4K` prefill | **`2.70×` `C=16`** (`16/16` exact) + **`+3.4%` MXFP4 SWAR** (`+2.8%` `12.4K` prefill, byte-identical); Pixtral XMX Vision **`1.93×`** VRAM (`#265`) |
| **Gemma-4 `12B` XeBit4** (`1× B70`, `#283`) | `56.21 tok/s` (`32K` DF) | **`63.76 tok/s`** (`32K` DF) | **`+13.4%` at `32K` DFlash** (`4×` split-K `D=512` SLM, `+0.00 GiB` VRAM) |
| **Qwen4 `C-RHT-2b` QSA `4M` context index** | `2.50 GiB` @ `4M` (`160 MiB` @ `256K`) | **`340 MiB`** @ `4M` (`21 MiB` @ `256K`) | **`7.53×` smaller context index** (`20/20` NIAH @ `131K`) |
| **Build, Docker & Host Wait Killers** (`#347`, `#335`, `#363`/`#369`/`#374`) | `15.45 s` `ocloc` · `101.1 s` Docker deps · `sleep_for` polls | **`0.32 s` `ocloc`** (`48.75×`) · **`24.1 s` Docker deps** (`4.2×`, non-root `xe`) · CV `Notifier` + adaptive Dekker | Fast local rebuilds, non-root container security, zero hot-path `sleep_for` stalls, `11/11` engine parity matrix |

### Additional `v0.19.0` Engine, Vision, Serving & Stability Wins (All Default ON Unless Noted)
- **NemoChonk multi-GPU, Vision & MTP:** EXL3 `--pp auto` (`#393`) and `--tp 2` Phase 1 (`#245`), native Pixtral EXL3 `mul1` vision loading (`#359`), 4-slot single-GPU multimodal serving (`--max-concurrent 2..4 --vision`, `#360`), and Adaptive MTP=2 occupancy gate + accepted-draft-EOS hardening (`#392`).
- **Qwen4 offload, Vision & stability:** zero-VRAM CPU Vision encoder (`--vision-residency cpu`, AVX-512BF16 + scalar fallback, `#333`), `--moe-kv-lend` on mixed-bitrate checkpoints (`#380`), Layer-Major prefill when host prefix cache is `0` + post-Slab-Loan hot-slot re-warm & layer-39 MTP fix (`#387`/`#386`/`#332`), HTTP 500 prefix-upload buffer-boundary fix (`#365`), and Vision scratch / DSpark dispatch-cache invalidation fix (`#391`/`#389`).
- **Muse Glimmer 1.5:** opt-in `XE_EMBED_HOST=1` keeps BF16 `embed_tokens` in pinned host RAM (`-2.50 GiB` VRAM, `#371`), image-aware lineage prefix cache (`#384`, `10K` screenshot turn 2 `9.7 s → 0.3 s` on `1× B60`), and `reasoning_effort="off"` with tools closes an empty `to=self` block (`#358`).
- **DeepSeek-V4.1 & GLM-5.3:** GLM-5.3 grouped native FP8 MoE prefill on XMX (`#379`, bit-identical, `XE_GLM5_FP8_GROUPED=0` rollback) and DeepSeek-V4.1 blocked-tiling BF16 XMX linear (`#382`, bit-identical `ndiff = 0`, `88–95%` MBU on tall-N shapes).
- **Serving APIs & universal contracts:** Anthropic `/v1/messages` streams Qwen XML tool calls while they decode (`#253`), OpenAI Chat `usage.completion_tokens_details.reasoning_tokens` + Prometheus `/metrics` MoE cache hit/miss/slot counters (`#357`/`#388`), and Universal Speculative Accepted-Draft-EOS hardening + EXL3 multi-GPU parity guards (`#390`).

---

## 2. 3-Tier Flag Guide (Anti-Flag-Sprawl)

### Tier 1 — Zero-Config Auto (95% of Users)
Run **`xe-serve quickstart`** or **`xe-serve run --model <dir>`** (`serve --auto`). All lossless `v0.19.0` improvements — prefix caching (incl. Muse image cache `#384`), GLM-5 grouped FP8 XMX (`#379`), DeepSeek blocked BF16 XMX (`#382`), Pixtral XMX Vision (`#265`), Gemma-4 `4×` split-K SLM (`#283`), NemoChonk Adaptive MTP (`#392`), Anthropic streaming XML tools (`#253`), and `reasoning_tokens` + `/metrics` MoE counters (`#357`/`#388`) — are **ON automatically**.

### Tier 2 — Top 5 Power Flags (When Tuning Manually)

| Flag | Default | Turn ON when... | Keep OFF / Default when... |
|---|---|---|---|
| **`--max-concurrent <2..16>`** | `1` | Serving multiple users or agents (`2.89×` NemotronH `C=8`, `9.82×` Muse `C=16`, `2.70×` NemoChonk `C=16`, 4-slot NemoChonk multimodal `#360`). | Single-user local chat (keeps minimum VRAM). |
| **`--kv-quant <v>` + `--max-seq <N>`** | `bf16`, `32768` | Pushing `128K–1M` context (`int8` / `k8v4` on Qwen4, `int4` on Muse, `bf16-shared` on Gemma-4). | Short `<= 32K` sessions with plenty of spare VRAM. |
| **`--dflash` / `--mtp-k` / `--dspark`** | off / auto | Boosting single-user or low-concurrency decode (`1.35×–1.89×`, `ndiff = 0`). | High concurrency (`C >= 8`) where batching already saturates compute. |
| **`--moe-host-gb <GiB>` + `--moe-hot-profile <file.xeh1>` + `--moe-kv-lend`** | `auto` / opt-in | Offloading MoE models on `10–16 GB` cards or `> VRAM` giants (`4` on 16 GB RAM, `14–16` on 32 GB, `<= 42/44` on 64 GB); `--moe-kv-lend` now works on mixed-bitrate Qwen4 (`#380`). | `100%`-resident `24–32 GB` single-GPU runs (zero misses already). |
| **`--vision-residency <auto\|vram\|ram\|cpu>` / `--no-vision`** | `auto` | Tight `10–12 GB` cards: `--vision-residency cpu` (`#333`, `0.0 MiB` VRAM Qwen4 ViT) when images are needed, or `--no-vision` for max KV. | `24–32 GB` cards where GPU ViT fits comfortably. |

### Tier 3 — Opt-in Specialized & Rollback `XE_*` (Ignore for Normal Use)

| Env Var | Default | Use ONLY when... | Safe Rollback |
|---|---|---|---|
| **`XE_KV_ZEROCOPY_PREFIX=1`** *(Qwen4)* | `0` | Serving `C=2..8` agents sharing a long prefix on single-rank INT8 KV without `--dflash` (`9.45×` lower KV VRAM, `-18.1%` TTFT, `8/8` exact; fails closed with `--dflash`). | `XE_KV_ZEROCOPY_PREFIX=0` |
| **`XE_MUSE_KV_ZEROCOPY=1`** *(Muse)* | `0` | Serving `C=2..8` shared-prefix Muse sessions on `1×` GPU with BF16 KV and no `--dflash` (`-35.5%` KV VRAM, `-42.5%` TTFT). | `XE_MUSE_KV_ZEROCOPY=0` |
| **`XE_EMBED_HOST=1`** *(Muse, `#371`)* | `0` *(Muse)* / `1` *(DS/GLM)* | Freeing **`2.50 GiB` VRAM** on Muse EXL3/BF16 checkpoints (especially `16–24 GB` Pro B50/B60) using `2.50 GiB` pinned host RAM (`ndiff = 0`). | `XE_EMBED_HOST=0` |
| **`XE_QSA_INDEX=crht2b`** *(Qwen4)* | `bf16` | Pushing **`256K–4M` ultra-long context** on one `32 GB` card (`7.53×` smaller QSA index, `20/20` NIAH @ `131K`). | `XE_QSA_INDEX=bf16` |
| **`XE_GDN_SSTATE=bf16`** *(Qwen4 / Qwen3)* | `fp32` | Serving `C=8..32` on `24–32 GB` cards (halves GDN state `2×`; keep `fp32` on native B580 single-stream `#151`). | `XE_GDN_SSTATE=fp32` |
| **`XE_HOST_PIN_HEADROOM_MB=<MiB>`** (`#376`) | `4096` | Tuning the `HostPinBudget` `MemAvailable` safety floor on tight `16–32 GB` RAM hosts (lowering below `4096` warns). | Unset (`4096`) |
| **`XE_HC_G32=0`** *(native B580 Qwen4 MTP)* | `1` | Recovering `~5%` MTP-K2 decode on native Arc B580 (`#148`, `ndiff = 0`). | `XE_HC_G32=1` |
| **`XE_MOE_UNION=0`** *(Qwen4 / 180B 3-tier)* | `1` (ON) | Rollback for Union VRAM+RAM exclusive-complement residency + background backfill (`#400`). | Unset (`1`) |
| **`XE_NO_NH_W8A8_PREFILL=1`** *(Cascade-3)* | `0` (ON) | Byte-identical BF16 prefill rollback for NemotronH / Cascade-3 INT8 DPAS prefill (`#396`; `XE_NO_NH_MOE_W4A8=1` disables MoE W4A8 only). | Unset (`0`) |
| **`XE_NC_X3_TIER=1`** *(NemoChonk EXL3)* | `0` (resident) | Force 3-tier RAM-LRU path instead of GPU-resident EXL3 slabs/planning (`#399`). | Unset (`0`) |

---

## 3. Exact Recommended Flags Per Model (`v0.19.0`)

| Model | Recommended Launch Flags | Key `v0.19.0` Rule |
|---|---|---|
| **Qwen4-35B-A3B** (`10–16 GB` B570/B580/B50) | `[XE_HC_G32=0] --moe-cache-slots auto --moe-host-gb 4\|14\|16 --moe-hot-profile ~/.cache/xe-serve/qwen4.xeh1 --mtp-weights <mtp> --mtp-k 2 --kv-quant int8 --no-vision` | Cap `--moe-host-gb 4` on `16 GB` RAM (`14` on `32 GB`, `16` for `4.17` on B50); use `--vision-residency cpu` (`#333`) for zero-VRAM images and `--moe-kv-lend` on mixed-bitrate checkpoints (`#380`). |
| **Qwen4-35B-A3B** (`24–32 GB` B60/B65/B70) | `--dflash --dflash-k 7 --max-concurrent 4 --kv-quant int8 --max-seq 262144 --prefill-layer-slice 2` | For `C=2..8` shared-prefix swarms without `--dflash`, add `XE_KV_ZEROCOPY_PREFIX=1` (`-89.4%` KV VRAM; fails closed with `--dflash`); add `XE_QSA_INDEX=crht2b` + `--kv-quant k8v4 --max-seq 1048576` for `1M–4M`. |
| **Muse Glimmer 1.5 `30B`** | Single/speculative: `--dflash <drafter> --dflash-k 11 --kv-quant int4 --max-seq 262144` · Multi-user: `--max-concurrent 8..16` | Add `XE_EMBED_HOST=1` (`#371`) on `16–24 GB` EXL3 cards (`-2.50 GiB` VRAM); image prefix cache (`#384`) & `to=self` off-with-tools (`#358`) are automatic; add `XE_MUSE_KV_ZEROCOPY=1` (BF16 KV, no `--dflash`) for `C=2..8` shared-prefix swarms. |
| **NemotronH / Cascade-3 `30B-A3B`** | Multi-user: `--max-concurrent 8` · Single-user fast: `--dflash <drafter> --dflash-k 7` | `--max-concurrent 8` delivers `361.07 tok/s` (`2.89×`, `8/8` exact); `--dflash` keeps SSM prefix cache ON automatically. |
| **LiquidAI `LFM3-1.7B` (`#385`)** | `--dflash <lfm3-1.7b-dflash2-dir> --dflash-k 15 --max-seq 32768` | Day-0 BF16 + lossless `DFlash-2` (`182.16 tok/s`, `4.14 GiB` VRAM, `ndiff = 0`). |
| **Gemma-4 `12B`** | Speculative: `--dflash <drafter> --dflash-k 4 --kv-dtype bf16-shared --max-seq 32768` · Multi-user: `--max-concurrent 8..16` | `4×` split-K `D=512` SLM (`+13.4%` at `32K`) is automatic; omit `--dflash` for default Tier-2 COW prefix cache or `--max-concurrent 2..16` batching. |
| **NemoChonk `95B` / `422B`** | `95B` MXFP4 (`2× B70`): `--tp 2 --max-concurrent 16 --max-seq 262144` *(or `--mtp-k 3` for `C=1`)* · `95B` EXL3: `--pp auto --devices all` (`#393`) or `--tp 2` (`#245`) · `422B` (`2× B70 + 64 GB`): `--tp 2 --moe-host-gb 42 --mtp-k 3 --moe-hot-profile <file>` | `C=16` MXFP4 reaches `244.75 tok/s` (`2.70×`, `16/16` exact); Pixtral XMX Vision (`1.93×` VRAM / `1.64×` RAM, `#265`), Pixtral EXL3 (`#359`), 4-slot single-GPU multimodal (`#360`), and Adaptive MTP=2 (`#392`) are built in. |
| **DeepSeek-V4.1 `748B/763B`** | `--pp auto --devices all --moe-host-gb 42 --max-seq 131072 --dspark 5 --yoco-prefill-keep auto --moe-hot-profile <file>` | Never exceed `--moe-host-gb 42` on `64 GB` RAM (`36–40` desktop); blocked BF16 XMX (`#382`) is automatic. |
| **GLM-5.3 `318B`** | `--pp auto --devices all --moe-host-gb 44 --mtp-k 2 --prefix-cache --max-seq 131072` | `--pp auto` wins decode (`22.5 tok/s`); `--ep 2` wins `16K–32K` prefill (`1,283 tok/s`); grouped FP8 MoE XMX (`#379`) is automatic. |

Full copy-paste recipes by GPU × RAM: [`HARDWARE-SETUP-GUIDE.md`](HARDWARE-SETUP-GUIDE.md#0-quick-copy-paste-i-have-x-gpu--y-ram--run-this).

---

## 4. Hardware Scope & Honesty Notes
- All `1× B70` and `2× B70` figures above were measured on native **Intel Arc Pro B70** (`32 GB`, `608 GB/s`) under real model-card sampling (`n=3` medians). Native `B570`/`B580`/`Pro B50`/`Pro B60` receipts for new `v0.19.0` paths are welcome via `xe-serve bench`.
- **Greedy parity scope:** every `ndiff = 0` speculative claim above is measured under greedy controls with `drafted > 0` verified on every speculative arm (`Muse DFlash-2`: `128/128`, `drafted=412`; `Qwen4 MTP-K2`: `128/128`, `drafted=107`; `LFM3 DFlash-2`: `128/128`, `drafted=450`).
- **Zero-copy parity semantics (`#383`):** Qwen4 `XE_KV_ZEROCOPY_PREFIX=1` is `8/8` exact on both `C=1` serial and `C=8` concurrent (`ZC=1` vs `ZC=0`); comparing `C=8` (`M=8` GEMM) against `C=1` (`M=1` GEMV) produces `5/8` identically on both `ZC=0` and `ZC=1` due to expected BF16 rounding. Muse `XE_MUSE_KV_ZEROCOPY=1` is `8/8` exact on `C=1` serial (`ZC=1` vs `ZC=0`) and `8/8` on `ZC=0` `C=8` vs `C=1`, and `7/8` on concurrent `C=8` (`ZC=1` vs `ZC=0`, `1` prompt diverged on a BF16 near-tie between paged and contiguous global attention).
- **Engine parity matrix:** `tests/test_engine_parity_matrix.py` passes `11 engines × 7 contracts` with `0` regressions and `2` explicit waivers (`lfm3` EXL3, `inkling2` tool-calling).
---

## Troubleshooting: Stopping Reasoning Loops & Overthinking

Local reasoning models (Qwen4, Muse, Cascade-3, DeepSeek, GLM-5) can occasionally get stuck repeating phrases or second-guessing inside `<think>` blocks. We intentionally do **not** force-close thinking by default because aggressive automatic closing reduces math and coding accuracy. Use these built-in controls instead:

1. **Always use real model-card sampling** (for example `T=1.0, top_p=0.95, top_k=20` on Qwen4) — never run interactive chat with `--greedy` (`T=0`), which strongly amplifies loops.
2. **Hard-stop degenerate repetition loops:** pass **`--repetition-guard`** (or `"repetition_guard": true` per request) to abort any 2..8-token block repeated 8 times in a row with `finish_reason: "repetition"` and immediately free the GPU slot (leave off for intentionally repetitive JSON/tables).
3. **Cap runaway thinking gracefully:** add **`--thinking-token-budget 2048 --thinking-budget-message default`** (or `--reasoning-effort low|off` / `--no-think` when you want direct answers).
4. **Mild repetition damping:** if a specific quant loops on long prose, add a gentle `--presence-penalty 0.2..0.5` (avoid large penalties that degrade code).
