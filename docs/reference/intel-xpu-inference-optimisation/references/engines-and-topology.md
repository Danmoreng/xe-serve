# Intel Arc Pro B60/B70: 6-Engine Matrix, Power Sweet Spots & Dual-Card Topology

Choose the right engine, power envelope, and card placement BEFORE tuning flags or writing kernels.

---

## 1. Six-Engine Capability & Status Matrix on B70

| Engine | Best Fit on B70 | Supported Quant / KV | Strengths | Hard Limits / Caveats |
|---|---|---|---|---|
| **vLLM XPU** | Native `NVFP4/MXFP8` plugins (`Inkling 2 Mini`), `GPTQ-INT4` / `AutoRound` MoE (`Nemotron`, `Bolt-74B`), continuous batching (`Cn`) | Native NVFP4/MXFP8 (plugin), GPTQ/AutoRound W4A16, FP8, `moe_wna16`; BF16/FP8 KV | OpenAI API + `/metrics` counters, `FULL_DECODE_ONLY` graphs, DSpark/DFlash/MTP, SWA `mbt` tuning, custom CUTLASS Xe2 plugins | Keep `--no-enable-prefix-caching` on W4A16/spec stacks; `v0.31.0` AutoRound crashes with AVX-512 SIGILL on Zen 3 (`DNR-027`); needs `VLLM_RPC_BASE_PATH` under `/tmp` |
| **TensorFold XPU** | Lossless single- & dual-card dense 27B (`Qwen3.8-27B`), fast `--prompt-cache-gib` warm turns | MLX affine 4-bit `g64`, GPTQ `g128`; BF16 & INT8 KV | Streams **532–549 GB/s** (`87–90%` pin!), lossless DFlash2 (`drafted == serial`), peer-store **`--tp 2` (`1.25x–1.5x`, PR `#3586`)**, `0.3–1.1 s` warm 131K turns | Source build (Zig + `ocloc`); refuses NVFP4/FP8; fork prefix-attn kernel alters upstream tokens |
| **exl3xpu** | Dense 27B at **131K–262K** on ONE card (`245K` real prompt), high `C16` aggregate (`426 tok/s`) | EXL3 trellis (4bpw, mixed-K SC5); `fp8` KV only | `287K` KV pool on 1 card, `s8 x s8` int8 prefill + oneDNN SDPA, `5.4x` prefix-cache win | **Dense only (`DNR-011`)**; requires isolated dockerd; MTP3 alters 27% of greedy outputs (`DNR-017`); greedy repeats ~78% (`n=5` needed); EXL3 kernel probes operator-stopped |
| **llama.cpp SYCL** | GGUF workhorse (`Ripple-65B`, `Muse-Glimmer-30B`, `Ornith-122B`, vision `mmproj`, wide arch coverage) | All GGUF types; `q8_0/q8_0` (`#31125` fast FA), `q8_0/q4_1`, `f16` KV | `GGML_SYCL_F16=ON` (`3.3x` prefill), `GGML_SYCL_ENABLE_GRAPH=1`, local `GGML_SYCL_TP_P2P=2` peer-store allreduce, `llama-bench` synthetic baseline | Always set `SYCL_CACHE_PERSISTENT=0` on DPC++ 2026.1 (`DNR-031`) and `GGML_SYCL_ENABLE_OPT=1` (`DNR-037`); additive attention bias disables `-fa on` (`DNR-036`); `q4_0` K destroys quality |
| **Strata / XeStrata SYCL** | Large MoE (`Qwen3.8-Flash-Next 125B-A6B`) with 16-byte aligned native packs + expert cache | Aligned `IQ3_XXS` / `IQ3_S` packs + MTP; `int8` KV | **2.3x–4.7x** from 16B alignment (`48.03 tok/s` decode / `989 tok/s` 8K prefill on 1x B70 for 125B-A6B!) | Strict per-model geometry & tensor-type support (`DNR-012`); check tensor census first (`DNR-014`) |
| **OpenVINO GenAI** | Clean `INT4-GDN8` dense alternative (`<= 128K`) | NNCF INT4/INT8; INT8/INT4 KV | Clean exact-answer battery, grafted MTP5 reached `79 tok/s` @ 512 | `CL_OUT_OF_RESOURCES` at `>= 196K` (`#4483`); draft off `>= 98K`; not primary serving stack |

*(Note: `Cascadia` PP2 retains ~100% of 1-card speed across 2 cards with no speedup (`DNR-006`); `SGLang XPU` remains blocked/unverified on discrete B70 until an upstream XPU build passes B70 gates.)*

---

## 2. Power Sweet Spots: MoE and Dense Scale in OPPOSITE Directions (`POWER-SWEET-SPOTS.md`)

Never blindly max out the power cap — and **never change power caps secretly during a benchmark** (record as-found `power1_cap` and restore it at cleanup!).

| Workload Class | 150 W | 180 W | 230 W (Stock) | Operational Recommendation |
|---|---:|---:|---:|---|
| **MoE (e.g. 35B-A3B vLLM MTP)** | **125.7 tok/s** (~58 C) | ~125 tok/s | 115.4 tok/s (**-8.2% slower!**) | **150 W sweet spot:** MoE self-limits ~140 W; higher cap adds heat noise without speed. |
| **Dense 27B (llama.cpp Q4_K_M / EXL3 4bpw)** | 18–22 tok/s / `49.2` EXL3 (71 C) | **~21–24 tok/s** (`0.155 t/s/W`) | **23–26 tok/s / `63.25` EXL3 (+18–30%)** (79 C) | **180 W sustained** efficiency sweet spot; **230 W** for burst / peak benchmarks (watch 79 C throttling!). |

- **Sensors:** Read `power1_cap` (microwatts), `energy1_input` (microjoules), and **`temp2_input`** (package temp in millidegrees — `temp1_input` does not exist on B70!). Always resolve `hwmon` via PCI BDF, never a remembered `hwmonN` number.

---

## 3. Dual-B70 Topology Rules (`ADR-0008`, `ADR-0014`, `DNR-004/005/006/021/032`)

On PCIe 4.0 x8/x8 dual-B70 hosts:
- **Measured P2P bandwidth:** `11.1–11.9 GB/s` checksum-clean direct peer copies; **NO hardware peer atomics**.
- **Default for > 1 user (always wins aggregate):** Run **two independent single-card servers** pinned with `ZE_ENABLE_PCI_ID_DEVICE_ORDER=1` + `ZE_AFFINITY_MASK=0` / `1` (2x aggregate throughput, zero collective overhead, independent fault domains).
- **Single-stream speed beyond 1-card ceiling:**
  - **WORKS (`1.25x–1.5x`):** Peer-store collectives **without remote atomics** — `xe-serve --tp 2` (with full-layer BCS/CCS overlap and opt-in `v0.14.0` `--tp-collective-dtype int8` per-128-block INT8 + FP32 scale SP RS/AG collectives gated strictly to `M > 32` prefill: `1.94x` fewer wire bytes, **`+9.36%`** P2P `12,021 -> 13,145 tok/s` and **`+14.28%`** Host-USM `11,433 -> 13,066 tok/s`, exact BF16 forced for `M <= 32` decode/verify), `TensorFold --tp 2` (upstream PR `#3586`: `165.5 / 143.0 / 117.5 / 76.8 tok/s` on Qwen3.8-27B, `drafted == serial`, `~19.9 us` per 160 KiB exchange) and patched `llama.cpp` `GGML_SYCL_TP_P2P=2` (`32.18` vs `28.28` tg128; NEVER mode 1 `GGML_SYCL_TP_P2P=1` which leaks 224K cross-queue events and segfaults, `DNR-032`).
  - **CLOSED / DO NOT USE FOR SINGLE-STREAM SPEED:** Stock vLLM TP2 / oneCCL (`-45%..-71%`, `DNR-004`), `llama.cpp` RPC split (`54%` of 1 card, `DNR-005`), `Cascadia` PP2 (`0%` gain, `DNR-006`), direct Host-USM GPU reads for cold MoE experts (`L2 Design F`, `-31%` vs BCS copy + VRAM), and host-staged second-card MoE caches (`33.4 vs 48.0 tok/s`).
  - **Dual-card capacity split (`-sm tensor` / `--layer-split`):** Appropriate when a model does not fit on 1 card (`Ripple-65B`, `Bolt-74B` AutoRound TP2, `Ornith-122B`, `Qwen3.8-27B` 250K bf16 KV). Mount `/dev/dri/by-path` for only the selected cards inside Docker so oneCCL never opens unselected cards (`DNR-027`).

---

## 4. Large-MoE Tiering & Dual-B70 Wavefront Rules

For `100B–1T+` MoE weights that exceed `2× 32 GB` VRAM (e.g. `DeepSeek-V4.1-Flash 748B/763B`, `318B` hybrid KDA+MLA MoE):

- **Exclusive 3-tier slab, not an inclusive cache:** fixed-stride VRAM slab + zero-copy pinned host RAM (`256`-slot `<= 2 GiB` `alloc_host(..., 4096)` chunks; never a single `> 4 GiB` `alloc_imported_host()` slab — `DEVICE_LOST (0x70000001)` on `xe`) + `O_DIRECT` NVMe. BCS victim demotion through `d_demote_stage`, GPU-side EXL3 repack on cold misses, 5-launch batched slab-indexed EXL3 MoE decode, hit-first Wave 0 / miss-second Wave 1 split.
- **Decode receipts (2x B70, real sampling `T = 1.0, P = 0.95`):**
  - `318B` `97 GiB` `2.5bpw`: `0.88` (naive `384`-slot alloc/free) -> `1.20` (fixed VRAM slab) -> `4.45` (exclusive VRAM+RAM, `h2d_sync 51.8 s`) -> **`9.09 -> 11.99 tok/s`** (`13.6×`, `h2d_sync 13.2 s`, `97.1%` resident in `49.05 GiB` VRAM + `37.35 GiB` pinned RAM).
  - `763B` `2.5bpw` + Split-KV sparse attention (`dsv41_sparse_attn_split` + `_s2`, `4.4–4.7×` at `M = 1`, `2.8–3.1×` at `M = 6`, `0 B` spills): `+11.4%` warm decode, `+22.1%` at `23.7K` decode, `+11.8%` at `47.3K` decode.
- **`1M` context fit (`318B` hybrid):** `11.97 KiB/tok` MLA latent + compressed indexer KV across `11` sparse layers -> full `1M` fits in `11.97 GiB` BF16 on `2× B70`.
- **Pure Expert Parallelism (`--ep 2`, `e % 2 == rank`, P2P FP32 AllReduce + host barrier before spin):** verified bit-exact (`ndiff = 0`, 0 spills `57/57` & `56/57`) on `2× B70` (`763B` `2.5bpw` + Gen3 NVMe): `40K` prefill cold **`768 -> 1,260.61 tok/s` (`+64.1%`)**, warm **`1,314.54 tok/s`** (`30.07 s`), short prefill `+36–50%`. Decode rule: on slow shared Gen3 NVMe with tight host RAM (`48 GiB`), replicating a 40-layer spine trims `-643` VRAM slots (`+291` NVMe misses vs `--pp 2`); on fast Gen4/Gen5 NVMe, `128+ GiB` RAM, or 0-NVMe RAM-resident MoEs, `--ep 2` eliminates the 50% PP bubble and doubles RAM streaming (`12.6 -> 25.2 GB/s`).
- **Coalesced `io_uring` 128-QD + 512 B `O_DIRECT` sidecar table I/O & `G=32` Split-D mHC (`2× B70`):** `39,524`-token sidecar lookup **`6,260 -> 123 ms` (`50.8×`)**; cold prefill D2H **`4,620 -> 0.00 ms`** while populating free host slots once; `G=32` Split-D mHC **`10.64 -> 5.09 ms` (`2.09×`)** at `S = 6` (`ndiff = 0`); bounded L0 spin-sync + cached group-size + GPU argmax/conf-dot cut warm speculative draft **`20–30 -> 5.76 ms`** and raised warm `763B` decode to **`16.33 tok/s`**.


---

## 5. Multi-GPU Topology Selection: Homogeneous `--tp` vs Heterogeneous `1..N` `--pp auto` vs Split Fleet (`xe-serve v0.17.0`)

1. **Never blindly pick device `(0, 1)` on mixed-GPU hosts:** When an auxiliary display or consumer card (e.g. `12 GB` Arc B580) enumerates at index `0` ahead of two `32 GB` Arc Pro B70 cards at indices `1, 2`, `--devices auto` ranks GPUs by `(usable_vram, bandwidth_gbps, p2p_clique, !has_display)` so `--tp 2` automatically binds `(1, 2)`.
2. **Heterogeneous `3+` GPU rigs (`2× 32 GB B70 + 1× 12 GB B580 @ PCIe4 x4 = 76 GB VRAM`):**
   - **Unified Large-Model Pooling (`--pp auto --devices all`):** Weight stage boundaries by usable VRAM and GDDR6 bandwidth while pinning `front_extra` / `back_extra` (`lm_head` + `MTP`/`DSpark`) onto the `32 GB / 608 GB/s` stages. Because `--pp` transfers only **one hidden vector (`8–16 KiB/tok` = `< 3 µs` over PCIe 4.0 `x4`)** per stage hop and overlaps prefill transfers via `N`-stage wave pipelining, pooling `32 + 32 + 12 = 76 GB` runs `53–62 GiB` checkpoints (`180B` XeBit3, `95B` MXFP4) 100% VRAM-resident with zero NVMe misses!
   - **Dual-Model Split Fleet (`--devices 0,1` + `--devices 2`):** Pin the `2× B70` pair (`--tp 2 --devices <b70_0,b70_1> --port 8000`) to a heavy flagship model while running a dedicated `115+ tok/s` `35B-A3B` coding/tool agent on the `12 GB` B580 (`--devices <b580> --port 8001`) with zero cross-card interference.
3. **Direct GPU-Direct P2P Decode Handoff (`M >= 1`):** Never gate `--pp` P2P handoff on `M > 31` (`d2h + sync + h2d` host bounce costs full queue drains every token); push `M >= 1` decode/verify rows directly over P2P `d2d` + L0 event wait (`ccs_barrier_signal` / `ccs_wait`).
