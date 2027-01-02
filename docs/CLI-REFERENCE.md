# xe-serve CLI & Environment Reference (`v0.19.0`)

> **Flag Tiers — Start Here:**
> - **Tier 1 (Zero-Config Auto — 95% of users):** Run `xe-serve quickstart` or `xe-serve run --model <dir>`. It auto-detects GPUs + RAM via `xe-serve doctor` and enables all lossless defaults automatically.
> - **Tier 2 (Top 5 Power Flags):** `--max-concurrent`, `--kv-quant` / `--max-seq`, `--dflash` / `--mtp-k` / `--dspark`, `--moe-host-gb` / `--moe-hot-profile`, and `--vision-residency ram|cpu` / `--no-vision`.
> - **Tier 3 (Advanced / Rollback `XE_*`):** Ignore for normal use — reserved for narrow opt-ins, A/B diagnostics, or safe rollbacks.

Defaults are compiled into the binary. When a model has a narrower limit than the parser, the narrower limit wins and unsupported combinations fail closed. CLI flags beat environment variables.

## Commands

| Command | Purpose |
|---|---|
| `xe-serve --help` / `--version` / `--list-devices` | Usage, version, visible Level-Zero GPUs |
| `xe-serve quickstart` | Detect GPU + RAM, print exact download and launch commands |
| `xe-serve doctor` | Diagnose Arc Battlemage Linux setup pitfalls and print the recommended launch command (`--json --kernels <dir> --models-dir <dir> --model <dir> --moe-cpu-cold auto\|on\|off --no-color`) |
| `xe-serve update` | Check GitHub Releases and upgrade cleanly in place (`--check --prebuilt --pre --json`; weights stay 100% compatible) |
| `xe-serve serve --model <dir>` | Zero-flag launch: a bare invocation auto-maps local GPUs/RAM via `doctor` and applies the recommended topology, KV, context, and MTP defaults (explicit CLI flags always override; `--no-auto` disables this; `--device`/`--devices` are accepted as topology selectors). Serves a built-in chat page at `GET /ui` (also `/`) on the same port. |
| `xe-serve run --model <dir>` | Explicit zero-flag alias for `xe-serve serve --auto --model <dir>` |
| `xe-serve launcher` / `ui` | Embedded zero-dep Web UI & process manager (`--host 127.0.0.1 --port 8080 --serve-port 8000 --models-dir ~/models --api-key <key> --open`) |
| `xe-serve router` / `serve --profiles <file.json>` | Design-C multi-process model router (`--profiles <file.json> --host 127.0.0.1 --port 8000 --api-key <key> --allow-control --control-api-key <key> --default-model <id> --max-queue <N> --load-timeout-s <N> --idle-timeout-s <N> --cors-origin <origin> --kernels <dir>`; see `docs/ROUTER.md`) |
| `xe-serve inspect <dir> [--verify-sha256] [--json]` | Audit a checkpoint (counts EXL3 `.trellis` groups; fails closed on legacy or non-`mul1` files) |
| `xe-serve bench [options]` | Native C++20 real-sampling benchmark, hardware-coverage checker & quant-viability client for `xecores.com/results` (`--endpoint --concurrency --prompt-tokens --output-tokens --kv-quant --drafter --effective-bpw --check-coverage --hf-auth --hf-token --submit`) |
| `xe-serve [serve] --model <dir>` | One generation, or the HTTP server (`serve` = `--serve`) |
| `xe-serve repl --model <dir>` | Interactive terminal chat |
| `xe-serve agent <harness>` / `launch <harness>` | Start or reuse a server and configure a coding harness (`--model --host --port --max-seq --tp --devices --device --max-concurrent --api-key --idle-exit --keep --sync --dry-run --list`, harness args after `--`) |
| `xe-serve env <harness\|openai>` | Print environment variables for a harness or OpenAI client |
| `xe-serve stop [--port 8000] [--all]` | Stop servers started by `xe-serve agent` |
| `xe-serve addon list\|path\|install\|remove <loop\|dflash>` | Optional add-ons (`--model <dir>`; loop takes `--depth 2\|3`) |

`--config <file.json>` loads one JSON object before the command line. Keys map to long option names (`snake_case` becomes kebab-case); unknown keys, wrong types and duplicates fail closed; explicit flags win. Typed options live in `src/cli_config.hpp`.

For `serve`, `router` and `serve --profiles`, inference uses `--api-key`,
then `XE_API_KEY`, then `XE_SERVE_API_KEY`. For the router controller,
`--control-api-key` overrides `XE_ROUTER_CONTROL_API_KEY`, which defaults
to the resolved inference key when unset. Management still requires
`--allow-control` and a loopback client. See [Router credentials](ROUTER.md#router-credentials).

## Hardware and setup diagnostics

`xe-serve doctor` is a zero-dependency host audit for the Linux pitfalls that most often break or slow Arc Battlemage serving. It checks the `xe`/`i915` DRM binding, `/dev/dri/renderD*` permissions and render/video groups, displays connected to the inference GPU (issue `#29`), PCIe link speed/width, Resizable BAR aperture, power-cap and thermal telemetry, Level-Zero device visibility, host RAM/swap, `vm.max_map_count`, `RLIMIT_MEMLOCK`, model-disk tier/free space/`O_DIRECT`, CPU ISA, physical cores and L3, host memory read bandwidth, NVMe link generation and drive fullness, and the required 105-file kernel pack (`114` total incl. optional `qwen3_verify_shared_kv`, `xe2_ops_decode128`, and `qwen4_tree`). It ends with the `--moe-cpu-cold` decision and the exact `xe-serve serve` command for your GPU x RAM x CPU. Every warning or failure carries a one-line remediation or verification command.

| Option | Default | Notes |
|---|---|---|
| `--json` | off | Emit strict machine-readable `xe-serve.doctor.v1` JSON |
| `--kernels <dir>` | auto | Kernel-pack directory to audit |
| `--models-dir <dir>` | off | Also classify model storage (`NVMe`/SATA/HDD), free space, and non-destructive `O_DIRECT` capability |
| `--model <dir>` | off | Read `model_type`, quant format and checkpoint size so the policy and command fit that model (default assumed: Qwen4-35B-A3B EXL3). Without `--models-dir`, this directory also decides the storage tier, NVMe link and fullness |
| `--moe-cpu-cold <auto\|on\|off>` | `auto` | Which CPU-cold decision to report; invalid values exit `1`. `on` on an unsupported format is a `FAIL` |
| `--no-color` | off | Disable ANSI badges; `NO_COLOR` is respected too |

Exit code is `1` when any check is `FAIL`, otherwise `0` (`PASS`-only or warnings). Human output uses TTY-aware color badges.

Link and size detection follows real Linux layouts: Battlemage cards sit behind an internal PCIe switch whose endpoint reads `2.5 GT/s x1`, so the doctor reports the upstream slot link instead; when the `xe` driver has no `mem_info_vram_total`, VRAM comes from the PCI ID (then the BAR2 aperture); the NVMe link is read from the controller's PCI function.

`--json` adds four objects next to the `checks` array (schema stays `xe-serve.doctor.v1`): `hardware` (`cpu`, `memory`, `gpu`, `storage`), `model`, `cpu_cold` (`requested`, `enabled`, `policy`, `reason`, `format_support`, `cpu_gbps`, `pcie_bcs_gbps`, `rejected[]`) and `recommendation` (`profile`, `model`, `quant`, `command`, `notes[]`). An agent reads `recommendation.command` and runs it.

### `--moe-cpu-cold` decision rule

`serve --moe-cpu-cold <auto|on|off>` (or `XE_MOE_CPU_COLD=auto|on|off`, or the `--config` key `moe_cpu_cold`) decides whether cold RAM-resident experts run on the CPU or move over PCIe. The rule uses no CPU model name:

| Mode | Behavior |
|---|---|
| `off` | PCIe BCS moves every cold expert |
| `auto` | CPU only when `cpu_GB_s >= 1.25 x pcie_bcs_GB_s`, the format supports it and cold experts fit the RAM budget; otherwise PCIe BCS, with the reason printed |
| `on` | CPU-cold forced; exits with an error for dense models, unsupported formats (FP8, MXFP4, EXL3 `bits2` outside the engine set), engines without the path, or no cold experts (Qwen4 needs `--moe-cache-slots`) |

Estimate: `0.6 GB/s` of packed expert bytes per physical core (AVX2 path; the shipped kernels are AVX2 and scalar, so AVX-512 hosts run the AVX2 path), capped at `0.8x` the measured host read bandwidth; PCIe BCS is `min(0.8 x link, 15 GB/s)`. An 8-core AVX2 host measures about `5 GB/s` against `15 GB/s`, so `auto` keeps PCIe there; a many-core host at `20–60 GB/s` turns CPU-cold on. Without the flag, `XE_MOE_CPU_COLD=0|1|fast` behaves as before (default off).

## Model, devices, topology

| Option | Default | Notes |
|---|---|---|
| `--model <dir>` | required | Architecture detected fail-closed |
| `--minicpm-realtime` | off | Enable the experimental MiniCPM-o 5.5 `map.realtime` WebSocket conversation endpoint and load audio input. Requires a Linux build with `-DXE_SERVE_REALTIME=ON` and Boost.Beast headers. See [live API](models/minicpmo/minicpmo55.md#7-live-websocket-api-experimental). |
| `--minicpm-voice <file>` | none | Also load Talker and a prepared native Token2wav English voice for 24 kHz output. Requires `--minicpm-realtime`. |
| `--minicpm-asr <dir>` and `--minicpm-vad <file>` | none | Optional [microphone captions](models/minicpmo/minicpmo55.md#8-optional-microphone-captions) with Cohere Transcribe 2 Nano BF16 and a prepared Silero v6 pack. Provide both with `--minicpm-realtime`. |
| `--base-metadata <dir>` | auto | Optional base MiniCPM-o 5.5 metadata directory (`config.json`, `tokenizer.json`, `chat_template.jinja`, `generation_config.json`, `assets/token2wav_causal_vocoder`) overlaid onto quantized W4 checkpoints whose own `config.json` ships legacy `4.6` metadata (auto-discovered from sibling `MiniCPM-o-5_5-base-meta` / `MiniCPM-o-5_5` / `base_metadata` when omitted) |
| `--auto` / `--no-auto` | bare `serve --model <dir>`: on | Map GPUs, VRAM, host RAM, and checkpoint via `xe-serve doctor` and auto-apply recommended `--tp`/`--pp`, `--kv-quant`, `--max-seq`, `--moe-host-gb`, and `--mtp-k` flags (explicit CLI flags always win; a bare `xe-serve serve --model <dir>` enables this automatically, and `--no-auto` turns it off). The hardware policy is sized to the selected device budget (`--device 0` = one card, `--devices 0,1` / `--tp 2` = two cards), and local DFlash/assistant sidecars are auto-discovered when present (MTP sidecars are noted, not auto-injected) |
| `--kernels <dir>` | auto | Override kernel-pack directory |
| `--device <id>` / `--devices <csv\|all\|auto>` | `0` | Physical Level-Zero ordinals: `auto` picks the highest-VRAM P2P homogeneous clique for `--tp`; `all` alone means `--pp auto` |
| `--tp <N>` | `1` | Tensor parallel (`2`): Qwen4 MoE & `Qwen3.8-Flash-Next 180B` (`qwen4_exp`, incl. EXL3), Meta Muse Glimmer 1.5 (`30B`, GPU-Direct P2P with `XE_TP_NO_P2P=1` fallback), Mistral 5 / NemoChonk (`Nano 95B` & `Flash 422B`, incl. EXL3, with `--max-concurrent` up to 16), and Qwen3.5/3.8 hybrid. `--tp 4` on Qwen4 runs the generic N-rank peer-store / ascending-rank-sum core (decode, verify, prefill, chunked prefill, multi-slot serve); `--dflash`, `--loop`, `--solospec`, `--suffix-draft`, `--tp-ratio`, `--tp-collective-dtype int8` and `XE_TP_OVERLAP` remain TP2-only and fail closed on `--tp 4` |
| `--tp-collective-dtype <bf16\|int8>` | `bf16` | `--tp 2` INT8 prefill collectives (`M > 32`; decode stays exact). Env `XE_TP_PREFILL_INT8=1`. NemoChonk keeps INT8 prompt collectives when both are absent; `bf16` makes its P2P prompt collectives exact, with the same bits as `XE_TP_NO_P2P=1` (`XE_NC_TP_I8_AR=0\|1` overrides both) |
| `--tp-ratio <A:B\|auto>` | `1:1` | Qwen4 `--tp 2` split planner (128-aligned) |
| `--pp <N\|auto>`, `--pp-split <a,b,..>` | `1` | Pipeline parallel `1..8+` GPUs (VRAM + GDDR6 bandwidth + endpoint-weighted heterogeneous `--pp auto`; incl. Qwen4/native EXL3, Muse Glimmer 1.5 `N`-stage wave PP, NemoChonk `N`-stage P2P wave prefill, DeepSeek-V4.1, GLM-5.3); excludes `--tp > 1`, `--loop` (and `--dflash` except on Muse Glimmer 1.5) |
| `--ep <1\|2>` | `1` | DeepSeek-V4.1-Flash and GLM-5.3-Flash pure Expert Parallelism, also supported on Mistral 5 / NemoChonk and Qwen4 MoE (`qwen4_moe` / `qwen4_exp`, including Flash-Next 180B) (`e % 2 == rank` routed expert ownership; `XE_DSV41_EP`, or `XE_GLM5_EP` for GLM-5.3, when absent). Excludes `--pp > 1`, `--pp-split`, `--tp > 1`, `--device` and unsupported model types; Qwen4 also excludes `--moe-cache-slots`, `--loop`, `--lora`, `--dflash`, `--solospec`, external `--mtp-weights`, and `--max-concurrent > 1` |
| `--max-seq <N>` | `32768` | Up to `1,048,576` on Qwen4 when memory fits |
| `--prefill-chunk <N>` | `0` auto | `0..8192` (DeepSeek-V4.1: `0..49152`, auto runs prompts up to 48K in one call; GLM-5.3-Flash: `0..32768`, auto takes the widest chunk that fits VRAM, stepping down `16384 -> 8192 -> 4096 -> 2048 -> 1024 -> 512`); `> 128` supported on Qwen4, Qwen3.5/3.8, NemotronH, Llama/Qwen3, Inkling-2 (`<= 2048`), Gemma-4 (`<= 4096`), DeepSeek-V4.1, GLM-5.3, and NemoChonk |
| `--prefill-precision <auto\|bf16\|int8>` | `auto` | Global prefill (`M > 16`) precision policy. Env `XE_PREFILL_PRECISION`. `auto` = engine native default. `bf16` = exact BF16/FP16 everywhere. `int8` = `367 TOPS` `s8×s8` INT8 prefill (L2-strip on BF16 models with zero permanent weight VRAM, direct `s8×s8` on native INT8, W8A8 on EXL3). Lossy `int4`/W4A4 activation quantization was removed and fails closed. Harmonized fail-closed with `--exl3-prefill-dtype` |
| `--exl3-prefill-dtype <auto\|fp16\|int8>` | `auto` | EXL3 (`mul1`) prefill (`M > 16`) precision. Env `XE_EXL3_PREFILL_DTYPE`. Qwen3.8 / Llama: `auto` = INT8 L2-Strip (`<= 5 bpw`). Gemma-4: `auto` = exact FP16, `int8` opt-in. Qwen4: `auto` = INT8 experts at `<= 5 bpw`. Lossy `int4`/W4A4 was removed and fails closed |
| `--vision [path]` / `--no-vision` | auto | Bare `--vision` finds a sidecar or embedded weights (PNG/JPEG + optional runtime `dlopen("libwebp.so.7")` WebP). EXL3 Qwen4 with embedded non-BF16 vision auto-disables with a notice; explicit `--vision` / `--image` still fails closed |
| `--vision-residency <auto\|vram\|ram\|cpu>` | `auto` | `ram` keeps the `851.8 MiB` ViT in host RAM with double-buffered `BCS1` block prefetch (`XE_VISION_RESIDENCY`); `cpu` runs Qwen4 ViT entirely on CPU (AVX-512 BF16, then AVX2+FMA, then scalar; `XE_VISION_CPU_SCALAR=1` forces scalar) with `0.0 MiB` VRAM weight and `0.0 MiB` transient reserve. Mistral 5 / NemoChonk (Pixtral in consolidated or HF EXL3 mul1 checkpoints, requires the optional `nemochonk_vision` kernel module) defaults to `ram`: `3.05 GiB` pinned host + `0.16 GiB` VRAM layer arena; `vram` = `3.11 GiB` resident. Muse Glimmer 1.5: `auto` = `ram` for EXL3 `mul1` vision (`3.57 GiB` pinned host, `0.06 GiB` VRAM) and `vram` for BF16 / INT4; `ram` also accepts BF16; `cpu` is not supported |
| `--vision-device <gpu\|cpu>` | `gpu` | Alias for selecting CPU ViT execution (`--vision-device cpu` sets `--vision-residency cpu`; `XE_VISION_DEVICE`) |
| `--vision-gpu <idx>` | same GPU | Dedicated GPU ordinal for Qwen4 ViT & async frame pre-ingestion (asymmetric 2-GPU vision offload) |
| `--frame-socket <path>` | off | Optional local `AF_UNIX` binary (`XEF1`) frame pre-ingestion socket for raw RGB24/RGBX32/BGRX32 CUA frames (`xe-frame://<id>`) |
| `--vision-sidecar` | off | Runs image decode/resize/RGB+BF16-patch extraction in a respawning out-of-process worker (pipes + POSIX shared memory, bounded timeout, fail-closed errors) for Qwen4/Muse/Nemo vision paths |
| `--image <path>` | repeatable | Image for CLI `--chat` |
| `--lora <dir>`, `--lora-scale <f>` | off, `1.0` | Qwen4 MoE FP32 PEFT LoRA, single GPU (`13` modules incl. `mlp.moe_out` & `linear_attn.in_proj_{a,b}`, rank `1..128`, bit-exact `--lora-scale 0`) |
| `--loop [dir]`, `--loop-depth <1\|2\|3>` | off | Experimental Looped-Qwen4 add-on |
| `--force-spirv` | off | Portable SPIR-V JIT instead of AOT pack |

**NemoChonk Nano Pixtral.** Bare `--vision` uses the text checkpoint's encoder. Use
`--vision <directory>` to select a compatible consolidated BF16 or HF EXL3 mul1
tower separately. Both formats support RAM and VRAM residency. Explicit vision
requests fail on missing or incompatible weights. Automatic discovery can
fall back to text when the embedded tower is unsupported.

With `--vision-residency ram`, Nano keeps all seven projections per layer
packed if the entire tower uses 6-bit EXL3 mul1. The GPU reconstructs one
BF16 matrix at a time, then runs the same BF16 GEMM as the expanded path.
The stem, norms, merger and output adapter stay BF16. The text model's
bitrate is independent. A copy engine can stage the next layer during
computation. Set `XE_NC_VISION_SYNC=1` to use one staging buffer instead.

With `--vision-residency vram`, the default is to expand weights once at
load time. Set `XE_NC_VISION_EXL3=1` to keep eligible layers packed in VRAM
to save space at the cost of unpacking on each uncached image. Set
`XE_NC_VISION_EXL3=0` to use expanded BF16 in either residency mode.
Consolidated BF16 and mixed-bit towers always use the expanded path.

Packed execution needs the updated `nemochonk_vision` module and
`exl3_dense_prefill_l2`. Rebuild both with
`ONLY_STEMS=nemochonk_vision,exl3_dense_prefill_l2 bash kernels/build_all.sh`
or set `XE_NC_VISION_EXL3=0` with an earlier Pixtral pack.

For NemoChonk slots on **one GPU or `--tp 2`**, pass `--max-concurrent 2..4`
(one GPU) or `2..16` (`--tp 2`) with `--vision` or an explicit
`--vision-residency ram|vram`. Multi-slot serving stays text-only by default.
Each request binds its own image rows during prefill. The encoder is shared and
uses the existing image cache. Image encoding holds the engine lock, so several
uncached images in one prefill segment can delay other requests' decode steps.
Vision supports at most four slots on one GPU and sixteen on `--tp 2`. With
`--tp 2` the encoder and its VRAM reserve stay on the first GPU. EP and
multi-stage PP are unsupported in this mode.

## Memory and cache

| Option | Default | Notes |
|---|---|---|
| `--max-concurrent <1..32>` | `1` | NemoChonk (`1..16`, `serve` mode; one GPU or `--tp 2`: EXL3 with its expert tier, or with resident experts under `XE_NC_X3_SLOT_RESIDENT=1` when all of them fit in VRAM, the non-EXL3 checkpoint with every routed expert resident; steps above 4 rows run their linear layers and experts in exact 4-row chunks; greedy requests and `1 <= top_k <= 64` sampling without `logprobs`, penalties or a thinking budget share a step. `XE_NC_SHARED_MIN_P=1` also enables eligible `top_k=0` requests with positive Min-P. Other requests run one at a time; MTP drafts join a shared step only with one or two writers, so prefer `--mtp-k 0` with many slots; the scratch for the largest prefill chunk is allocated at load and a load that does not fit names what to lower), Qwen4 MoE (`1..32`, `<= 8` with expert caching), plus `serve`-mode `Llama`/`Qwen3` dense (`1..32`, with live idle-slot prefix reuse and `--log-requests`) and `Inkling-2` (`1..32`, `--log-requests`, live idle-slot prefix reuse + Tier-2 host snapshots with `--prefix-cache-mb`) via `DenseBatchScheduler v2` (`> 1` dense batching excludes `--dspark`, `--suffix-draft`, `--tp`, and `--pp`; `--prefix-cache-mb > 0` is Qwen4 / Inkling-2 only), and `NemotronH` (`1..16`, `serve` mode: one Mamba-2 state and K/V set per slot, every row of a batched step bit-exact with serial decode, recorded multi-row decode steps for repeated row-run patterns, `--log-requests` supported; excludes `--dflash`, the prefix cache, `--tp`, and `--pp`) |
| `--kv-unified` / `--no-kv-unified`, `--kv-pool-mb <N>` | auto, `0` | Qwen4 hardware-MMU paged KV pool and its cap |
| `--kv-resident <tokens>` | `0` (off) | Qwen4 INT8 paged KV: pin attention-sink block 0 and the most recent `<tokens>` in VRAM while demoting aged cold blocks to pinned Host RAM (`XE_KV_HOST_RESIDENT_TOKENS`). Keeps compact `idx_k_pool` in VRAM and stages one QSA layer at a time into temporary VRAM via Slab Loan during layer-major prefill |
| `--kv-dtype <bf16\|bf16-shared\|int8-shared>` | `bf16` | Gemma-4 KV layout only |
| `--kv-quant <v>` | `bf16` | Qwen4: `bf16`, `int8`, `int4`, `manifold_2b..5b`, `manifold_s4d2b`, `k8v4` (alias `asym`; `--max-concurrent 1 --no-vision`). Muse Glimmer 1.5: `bf16`, `int4` (global Q4 KV; enables `1M` single-card context on 32 GB GPUs). Hybrid and dense: `bf16`, `int8` |
| `--moe-cache-slots <N\|auto\|off>` | `off` | Routed-expert cache: Qwen4 `5..512` (per-layer `64..512`), Gemma-4 `16..128` (a partial Gemma-4 cache requires `--max-concurrent 1`; multi-slot decode needs all experts resident); excludes `--tp > 1` |
| `--moe-cache-policy <global\|per-layer\|rrip>` | `global` | Qwen4 only |
| `--moe-host-gb <GiB\|auto\|off>` | `auto` | Pinned host expert tier (`off` disables persistent host tier on DeepSeek-V4.1-Flash, GLM-5.3-Flash, and Mistral 5 / NemoChonk). EXL3 `4.17` Qwen4 needs `16` for a full mirror |
| NemoChonk EXL3 pack cache | on, disk only | Repacked expert records persist across runs under `~/.cache/xe-serve/exl3-packed/<checkpoint>/` (or `<model>/.xe-serve-exl3-packed/<checkpoint>/` when `~/.cache` is tmpfs). tmpfs/ramfs/`/dev/shm` are refused so the files cannot remain as host `shared` memory after exit. Cap `XE_NC_EXL3_PACK_CACHE_GB` (default `64`, `0` disables persistence). Override directory: `XE_NC_EXL3_PACK_CACHE_DIR` (fail-closed on tmpfs). NVMe expert overflow requires a disk cache. |
| `--moe-cpu-cold <auto\|on\|off>` | not set (`XE_MOE_CPU_COLD`, else off) | Run cold RAM-resident experts on the CPU instead of PCIe: see the decision rule under `xe-serve doctor`. Fails closed on unsupported formats |
| `--moe-hot-profile <file>` | auto-created | Persists your hottest experts across runs |
| `--expert-vram-slots <N>`, `--engram-dir <dir>`, `--engram-format <auto\|fp8\|lm4>`, `--moe-cache-bias <0..1>` | auto, none, `auto`, `0.0` | `--expert-vram-slots`: per-stage routed-expert VRAM slots on DeepSeek-V4.1-Flash, GLM-5.3-Flash, and Mistral 5 / NemoChonk. `--engram-*` & `--moe-cache-bias`: DeepSeek-V4.1-Flash extra Engram directories (`ngram_embedding.safetensors` auto-discovered), Engram table format, and opt-in near-tie cache-conditional routing (`0.0` = off / exact `ndiff = 0`) |
| `--yoco-prefill-keep <N\|auto>`, `--yoco-prefill-mode <exact\|compact>` | `0`, `exact` | DeepSeek-V4.1-Flash only (DeepInfer "decoder SWA bounded replay"). Layers `20..39` come after the last kv-source layer and read only their own 128-token sliding window plus caches written at or before layer `20`, so a prompt needs them only near its end. With `N >= 128` they run only the prompt tail; layer `20` still projects every token into its compressed KV. `exact`: layer `20 + d` runs the last `N + (19 - d) * 127` tokens (`2553` down to `140` at `N = 140`), so every cache row and the logits are the ones a full prefill computes. `compact` (DeepInfer `compact`, `KEEP_TOKENS=140`): every one of those layers runs the last `N` tokens, layers `21..39` read window keys made from clipped windows, and the output differs from a full prefill. `0`: every layer runs every prompt token. `auto`: the smallest valid value, the sliding window (`128`). Any other value below the sliding window fails closed. The default stays `0`: `exact` matches a full prefill only up to the rounding a different `--prefill-chunk` already causes (a layer that runs fewer rows can pick another kernel family for a row), so it is opt-in. Env `XE_DSV41_YOCO_KEEP`, `XE_DSV41_YOCO_MODE` |
| `--ngram-table <file>` | in `--model` | Qwen4 PLE table (`LM4` `9.54 GiB`, `INT8` `19.37 GiB`, `BF16` `38.15 GiB`) |
| `--ngram-residency <auto\|ram\|nvme\|mmap>`, `--ngram-cache-mb <N>` | `auto`, `256` | `auto` = RAM if table + `4 GiB` margin fits `MemAvailable`, else NVMe (`O_DIRECT`); row cache applies `16..16384` only |
| `--prefix-cache` / `--no-prefix-cache` | on | Bit-exact prefix caching ON by default across DeepSeek-V4.1-Flash & GLM-5.3-Flash (lineage live-slot + pre-think & system-prefix checkpoints), Qwen4 (live-slot + Tier-2 host LRU), Qwen3.5/3.8, Gemma-4 (live-slot + COW Tier-2; DFlash snapshots are captured only after draft-plane ingest completes), Llama/Qwen3 dense, Inkling-2 dense batching (live-slot + Tier-2 host KV/ring snapshots, `--prefix-cache-mb`), and NemotronH serial `serve` (lineage SSM checkpoints, `512 MiB` budget, with or without `--dflash`; refused together with `--max-concurrent > 1`) |
| `--prefix-cache-mb <0..262144>` | auto | Qwen4/Gemma-4 auto = up to `4096 MiB` (`<= 25%` `MemAvailable`, `0` below `8 GiB` free); DeepSeek-V4.1 / GLM-5.3 auto = `512 MiB` lineage checkpoints (`0` = live-slot only) |
| `--prefix-cache-nvme-dir <dir>` | off | Tier-3 NVMe prefix spillover. Each server needs its own directory. Qwen4 uses locked `xe-serve-xep3-v1/` (`XEP3 v1`); Gemma-4, Llama/Qwen3 dense, and Inkling-2 use locked `xe-serve-xeb1-v1/` (`XEB1 v1`). Both are `O_DIRECT` with buffered fallback and CRC32C. Completed RAM snapshots are checkpointed to NVMe after a short idle window and stay hot in RAM. Lineage/SSM families fail closed. Cannot combine with `--no-prefix-cache`. A tmpfs/ramfs directory warns and disables the NVMe cache; serve continues. Env: `XE_PREFIX_CACHE_NVME_DIR`. |
| `--prefix-cache-nvme-gb <1..4096>` | default `32` | Shared GiB limit for all managed snapshots in the directory, across model revisions and KV layouts. Env: `XE_PREFIX_CACHE_NVME_GB`. |
| `--kv-cache-idle-persist-ms <0..600000>` | default `3000` | Idle delay before RAM-resident prefix snapshots are written to Tier-3 NVMe (Qwen4 XEP3, or XEB1 for Gemma-4 / Llama / Inkling-2). Longest prefixes persist first. `0` disables idle checkpointing. Active requests pause remaining writes. Env: `XE_KV_NVME_IDLE_PERSIST_MS`. |
| `--no-kv-cache-idle-persist` | off | Disable idle Tier-3 NVMe checkpointing. Eviction spillover is unchanged. |
| `--prefix-cache-system-map <0..256>` | `0` (off) | Qwen4 MoE only: pin up to `N` distinct system-prompt base snapshots in Tier-2 RAM; pinned bases resist LRU eviction and spill immediately to Tier-3 when attached. Env `XE_PREFIX_CACHE_SYSTEM_MAP`; invalid/out-of-range values fail closed |
| `--vram-cap <GiB>`, `--vram-reserve-mb <128..16384>` | off, `1024` | Simulate a smaller card (label results `VRAM-cap sim on B70`); driver headroom for sizing |

**NVMe cache upgrades.** Files from older versions directly under the selected directory stay untouched and no longer load. On restart, reuse requires matching KV layout, state dtype and model identity. The identity includes input paths, Linux device and inode numbers, sizes, nanosecond change and modification times, and inference settings such as the LoRA scale and Hyper-Connection precision (`XE_HC_W8A8`, `XE_LEGACY_W8A8_HC`, `XE_BF16_HC`). This avoids rereading the entire checkpoint. Use a fresh cache directory after restoring filesystems or changing inputs on storage that cannot reliably distinguish file revisions.

**Disk usage.** The server checks the shared limit on startup and before each spill. It orders snapshots by modification time on restart and updates recency on reuse during serving. Snapshots from other models or KV layouts count toward disk usage and can be evicted or cleared, even when the current model has zero indexed entries. Only files with valid XEP3 or XEB1 headers and matching names in the managed subdirectory join this pool. Quota eviction never drops a strictly longer snapshot to admit a shorter one. A change to the identity format causes a cold start.

## Speculative decoding

| Option | Default | Notes |
|---|---|---|
| `--dflash [dir]`, `--dflash-k <1..15>` | off, `7` | Block drafting (`ndiff = 0`); Gemma-4 dense `1..7`, Muse Glimmer 1.5 `1..15` (`Muse-Glimmer-1.5-30B-INT4-assistant` or EXL3 `mul1` assistant, `K=11` recommended on `1×`, `K=15` on `--tp 2`), LFM3-1.7B DFlash-2 `1..15` (single-GPU C1 BF16 only, default `15`, explicit drafter dir), needs the drafter dir. Muse's assistant is a DFlash-2 model, but Muse enables it with `--dflash`, not `--dflash2`. Startup logs print `dflash=on\|off` and `dflash_k`. Excludes `--mtp-k > 0` |
| `--swarm-row-alloc <uniform|dp>` | `uniform` | Experimental Qwen4 batched-DFlash row allocator. `uniform` is the legacy uniform/deficit-round-robin planner; `dp` opts into the exact finite-DP allocator using per-job acceptance telemetry and `x_priority` weights. `XE_SWARM_ROW_ALLOC_DP=1` is the environment default when the flag is absent |
| `--dflash-vocab-map <ids.i32\|auto>` | auto | Compact draft vocabulary |
| `--dflash2 <dir>`, `--dflash2-lmhead <file>`, `--draft-k <1..15>` | off, `7` | Qwen3.5/3.8 hybrid DFlash-2 or NemoChonk Nano EXL3 with the TensorFold Nano DFlash2 sidecar. Not used by Muse Glimmer, Qwen4, Gemma-4, NemotronH, or LFM3; those families enable DFlash / DFlash-2 with `--dflash`. Nano requires one slot and supports one GPU or TP2. It reuses the target LM head and excludes external heads, vocab maps and positive MTP depth. On one GPU the prefix cache restores prompt checkpoints with the draft sliding KV rings and scales. TP2 keeps prefix reuse disabled. K limits the verified prefix of a fixed 16-row block. |
| `--suffix-draft <N>` | `0` | Exact n-gram suffix drafting (Inkling `<= 13`, Qwen `<= 15`, others `<= 7`) |
| `--dspark <0..15>` | auto (`dspark_block_size`, `5` on DeepSeek-V4.1, `0` else) | Built-in DSpark speculative drafter: DeepSeek-V4.1-Flash (`0..15`, `mtp.0..2` + Markov/Confidence head, lossless `ndiff = 0`; above `dspark_block_size` the DSpark blocks chain, see `XE_DSPARK_CHAIN`, up to the 16 exact verify rows) and Inkling-2-Mini (`1..7`) |
| `--mtp-k <0..7>` | `0` | Native MTP depth. Excludes DFlash and `--pp > 1` |
| `--mtp-weights <file\|dir>`, `--mtp-model <dir>`, `--no-mtp` | checkpoint, off | Sidecar MTP (Qwen4, Qwen3.5/3.8); Gemma-4 E4B assistant; `--no-mtp` drops MTP and saves its memory. Sidecars cannot combine with `--no-mtp` or `--dflash` |
| `--solospec`, `--solospec-k <0..15>` | auto (`glm5_next`) / off (`Qwen4`), `7` | Supported on GLM-5.3-Flash (`glm5_next`), Qwen4 (`qwen4`, `qwen4_moe`), and Qwen3.8-Flash-Next `180B` (`qwen4_exp`). Zero-extra-weight SoloSpec multi-order `{1,2,3,4,6,8}` suffix/echo + Jacobi-carry self-speculation (`#160`; excludes `--mtp-k > 0`, `--dflash`, `--pp > 1`, and `--max-concurrent > 1` on Qwen4; greedy `ndiff = 0` and sampled RNG-exact parity) |
| `--mtp-weights <dir>`, `--mtp-k <0..4>` on `glm5_next` | sidecar or bundled layer 45, `2` | GLM-5.3-Flash layer-45 (NextN) draft block. `--mtp-weights` takes the directory `tools/extract_glm5_mtp_sidecar.py` writes; a checkpoint that keeps layer 45 (`num_nextn_predict_layers = 1`) needs no sidecar. With a block, `--mtp-k` defaults to `2`; `--mtp-k 0` or `--no-mtp` turns drafting off; `--mtp-k > 0` without a block fails closed. Works with `--pp` (the block lives on the last stage) and stacks with SoloSpec. Requests with structured output, a thinking budget or logprobs decode serially |

**GLM-5.3-Flash sidecar and summary lines.** Official `zai-org/GLM-5.3-Flash` keeps layer 45 (the draft block); community repacks usually strip it. `python3 tools/extract_glm5_mtp_sidecar.py --repo zai-org/GLM-5.3-Flash --out <dir> [--local-dir <dir>] [--dry-run] [--layer 45]` extracts just those tensors (FP8 e4m3 `[128,128]` + BF16) into a sidecar for `--mtp-weights <dir>`; `--dry-run` lists what it would fetch and validates the schema without writing. The `[decode]` block of a CLI run adds `[solospec] rounds=.. drafted=.. accepted=.. accept_rate=..%` and, when a block is loaded, `[mtp] k=.. rounds=.. drafted=.. accepted=.. accept_rate=..%` (plus the engine's draft-block counters). Speedups depend on the workload and are not published until measured on `2x B70` with real model-card sampling.

**NemoChonk Nano DFlash2.** Only full prefill chunks are reused, preserving the uncached computation. A shorter prefix gives no hit. A partial final chunk is recomputed on the next turn. With one GPU, the draft adds up to 33 MiB (INT8 KV) or 64 MiB (BF16 KV) per checkpoint within the existing prefix budget. The global layer stays on the GPU. A serial tool turn can resume a prompt checkpoint. Its generated suffix is never treated as complete draft state. Use a matching kernel pack built with `kernels/build_all.sh`. The Nano sidecar requires the four-tap convolution in `qwen3_dflash2`. Fused state updates use the rebuilt `nemochonk_ops_decode128`, the optional fused head projection uses `qwen4_exl3_decode128`, and the tiled INT4 layout uses `muse_glimmer_ops_decode128`. The latter falls back to the original layout when the tiled kernel is unavailable.

The BF16 [TensorFold sidecar](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) can be used directly. To move the row-wise INT8 conversion out of server startup, run the following command with Python 3.11+ and NumPy. Supply a new destination directory. The packer checks the original and packed files against the supported checkpoint revision. Add `--fc` to quantize the shared context projection as well. The selector stays in BF16.

```bash
python3 tools/pack_nemochonk_dflash2.py "$DRAFT" "$DRAFT_INT8"
python3 tools/pack_nemochonk_dflash2.py "$DRAFT" "$DRAFT_INT4" --int4
```

The INT4 option packs 45 projections into unsigned nibbles with an FP16 scale and a fractional offset per 256 weights (4.125 bits per weight including those parameters). The Muse W4A8 kernels unpack in registers. The context projection and selector remain BF16. The `--int4` and `--fc` options are mutually exclusive. Quantization can change draft acceptance and the sampled stream.

**Single-GPU K7 example on Arc Pro B70.** Set `NANO_EXL3` to the Nano EXL3 checkpoint and `DRAFT_INT4` to the packed sidecar directory. All verified lossless fast paths (sampled chain, INT8 draft KV, tiled W4A8 + split-K, fused GDP/EXL3/top-K, paired FP8 GEMV, tight certified gather, replay with immediate-append auto-detection, and `min_conf=0.20`) are enabled by default and can be rolled back individually via `=0`.

```bash
xe-serve serve --model "$NANO_EXL3" --dflash2 "$DRAFT_INT4" \
  --max-seq 32768 --max-concurrent 1 --no-vision --no-prefix-cache
```

For a separate tree experiment with the INT8 sidecar:

```bash
XE_NC_DFLASH_TREE=1 \
  xe-serve serve --model "$NANO_EXL3" --dflash2 "$DRAFT_INT8" --draft-k 15 \
  --max-seq 32768 --max-concurrent 1 --no-vision
```

## Prompt and sampling

| Option | Default | Notes |
|---|---|---|
| `--chat [text]`, `--system <t>`, `--prompt <t>`, `--prompt-ids <csv>`, `--prompt-file <p>` | none | CLI inputs |
| `--max-tokens <N>` | `128` | CLI cap |
| `--think` / `--no-think`, `--reasoning-effort <tier>` | on, `high` | Tiers `off`, `low`, `medium`, `high`, `xhigh` (aliases accepted; DeepSeek-V4.1 also accepts numeric `1..100` in HTTP) |
| `--thinking-token-budget <N>` | `-1` (unlimited) | Cap reasoning tokens at `N` before forcing close (`0` disables thinking, `-1` disables the cap). Enforced on CLI, REPL, `xe-serve agent`, and HTTP (`thinking_token_budget`, `reasoning_budget`, `reasoning.budget_tokens`, `reasoning.max_tokens`, Anthropic `thinking.budget_tokens`) |
| `--thinking-budget-message <text\|default\|none>` | off (`""`) | Optional wrap-up cue injected right before the closing tag (`</think>`, `<channel\|>`, `<\|content_text\|>`) when a positive thinking budget is hit. Pass `default` for the built-in cue (`\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n`), any custom text, or `none`/`""` for immediate single-token force close |
| `--greedy`, `--temp <T>` | model default | Use `--greedy` only for `ndiff = 0` parity, never for a published speed |
| `--top-p <P>`, `--top-k <K>`, `--min-p <P>`, `--seed <S>` | model, `42` | Sampled Qwen4 DFlash needs `--top-k 1..64` without penalties; Muse Glimmer 1.5 DFlash-2 also drafts with penalties |
| `--presence-penalty`, `--frequency-penalty`, `--repetition-penalty` | `0`, `0`, `1` | `[-2,2]`, `[-2,2]`, `(0,10]` |
| `--penalty-last-n <N>` | `64` | Use the last `N` generated tokens for presence and frequency penalties (default `64`, matching `llama.cpp`, preventing long-output penalty drift `#115`). `0` uses the full generated response. |
| `--repetition-guard` / `--no-repetition-guard` | off | Stop a 2..8-token block repeated 8 times in a row with `finish_reason: "repetition"` and free the slot (`#167`). Opt in with `--repetition-guard` or `"repetition_guard": true`. Leave off for repetitive code, JSON or tables. |
| `--repetition-guard-window <N>` | `64` | Tokens remembered for the repetition guard (`>= 16`). |
| `--hesitation-dampen-at <N>` | `0` (off) | Qwen4 HTTP serve (`--max-concurrent > 1`, no `--dflash`, no `--repl`): apply soft negative logit bias to configured single-token hesitation IDs after `N` hits inside `<think>` (`0..10000`). Also accepted per request as `hesitation_dampen_at`. |
| `--hesitation-close-at <N>` | `0` (off) | Qwen4 HTTP serve (`--max-concurrent > 1`, no `--dflash`, no `--repl`): close `<think>` via `ThinkingBudget::trigger_spiral()` after `N` hesitation hits (`>= --hesitation-dampen-at` when both are set). Also accepted per request as `hesitation_close_at`. |
| `--hesitation-dampen-bias <F>` | `-4.0` | Additive logit bias applied by `--hesitation-dampen-at` (finite, `[-50, 0]`, strictly `< 0` when dampening is active). Also accepted per request as `hesitation_dampen_bias`. |
| `--hesitation-phrases <preset\|csv>` | `default` | Hesitation preset (`default`, `extended`, `all`, `multilingual`, `none`/`off`) or up to 16 comma-separated entries. Legacy entries (one ASCII word, e.g. `"Hmm,Wait,Maybe"`) match case-sensitively. An entry of 1..4 words that is anchored (trailing `.` `;` `:` `!` `?`; in CSV form `,` separates entries), multi-word, or accented matches case-insensitively with Latin-1 accents folded (`Déjame` = `Dejame`), and an anchored entry counts only when immediately followed by sentence punctuation or a line break (`"Espera."` never matches `espera a que`). `multilingual` = the three `default` English triggers (unchanged, case-sensitive) + Spanish `Espera,` `Un momento,` `Déjame revisar` `Déjame verificar` `En realidad,` `Veamos de nuevo` `A ver,`. Also accepted per request as `hesitation_phrases`. |
| `--spiral-monitor` | off | Enable `SpiralMonitor` entity-repeat early closing inside `<think>` on Qwen4 HTTP serve (`--max-concurrent > 1`, no `--dflash`, no `--repl`). Also accepted per request as `spiral_monitor`. |
| `--hesitation-word-match` / `--no-hesitation-word-match` | on | Causal streaming word-boundary matcher (handles multi-token words such as two-token `"Hmm"`) vs exact single-token ID counting. Also accepted per request as `hesitation_word_match`. |
| `--max-generation-seconds <S>` | `0` | Wall-clock cap from admission to the last token; `0` = unlimited. Generations past the cap end with `finish_reason: "timeout"` (`#167`). |
| `--tool-loop-guard <0\|3..16>` | `0` (off) | Behavioral cross-turn and same-turn tool-call loop guard (`#167`, env `XE_TOOL_LOOP_GUARD`): refuses incoming chat histories with `>= N` consecutive identical canonical tool-call turns (`HTTP 400`) and stops repeated same-turn tool calls with `finish_reason: "tool_loop"`. |
| `--print-tokens`, `--stop-on-eos` | off | Raw IDs; EOS stop (on in chat) |

OpenAI-compatible Chat Completions, Completions, and Responses accept
`"penalty_last_n": 64` as a request override. Omit it or use `null` to
inherit the server setting. An explicit `0` selects the full response.
The window starts with the current generation and applies to presence
and frequency. Repetition uses the prompt and generated history.
The Messages API uses the server setting and returns HTTP 400 for a
non-null request override.

The Qwen4 batch scheduler (`--max-concurrent > 1`) enforces these limits.
Chat Completions, Completions, Responses, and Messages accept
`"repetition_guard": true` (boolean), `"repetition_guard_window": <N>`
(integer `>= 16`), and `"max_generation_seconds": <S>` (nonnegative finite
number) as request overrides. Omit them or use `null` to inherit the
server setting.

### Thinking budget & reasoning effort

Control reasoning depth from the CLI, `xe-serve agent`, or per HTTP request:

```bash
# Server default: hard-cap thinking at 2048 tokens (forces </think> immediately)
xe-serve serve --model <dir> --thinking-token-budget 2048

# Cap at 2048 tokens + inject the built-in wrap-up cue (or custom text) right before </think>
xe-serve serve --model <dir> --thinking-token-budget 2048 --thinking-budget-message default
xe-serve serve --model <dir> --thinking-token-budget 1024 --thinking-budget-message "\n\nTime is up — give the final answer now.\n"

# Lower effort or disable thinking completely
xe-serve serve --model <dir> --reasoning-effort low
xe-serve serve --model <dir> --no-think

# Forward the same flags through xe-serve agent
xe-serve agent claude --model <dir> --thinking-token-budget 2048 --thinking-budget-message default
```

Per-request HTTP overrides (OpenAI Chat, Completions, Responses, and Anthropic Messages):

- Budget: `"thinking_token_budget": 1024` (aliases: `"reasoning_budget"`, `"reasoning": {"budget_tokens": 1024}`, `"reasoning": {"max_tokens": 1024}`, `"chat_template_kwargs": {"thinking_token_budget": 1024}`, Anthropic `"thinking": {"type": "enabled", "budget_tokens": 1024}`). Send `0` to disable thinking or `-1` for unlimited.
- Wrap-up cue: `"thinking_budget_message": "default"` or custom text (aliases: `"reasoning": {"budget_message": "..."}`, `"chat_template_kwargs": {"thinking_budget_message": "..."}`). Send `""` or `"none"` to disable injection and force-close immediately.
- Effort: `"reasoning_effort": "off"|"low"|"medium"|"high"|"xhigh"` (DeepSeek-V4.1 also accepts integer `1..100`).

## Serving

| Option | Default | Notes |
|---|---|---|
| `--host <addr>`, `--port <N>` | `127.0.0.1`, `8000` | HTTP bind |
| `--served-model-name <id>` | dir name | Model ID in APIs |
| `--api-key <key>` | unset | Bearer or `x-api-key` auth |
| `--default-max-tokens <N>` | unset | Output cap when a request omits one |
| `--compact-threshold <0..1>` | `0.85` | Fraction of effective context (`min(max_seq, kv_pool_capacity)`) at which `X-Xe-Compact-Recommended: true` and preflight `compact_recommended` fire (`0` disables; env `XE_COMPACT_THRESHOLD`) |
| `--idle-exit <dur>` | `0` | `900`, `30s`, `15m`, `1h30m`; `0`/`off`/`never` disable |
| `--cors-origin <origin>` | unset | CORS only for this origin |
| `--decode-steps-per-prefill <1..64>` | `1` | Needs `--max-concurrent >= 2` when `> 1` |
| `--log-requests` | default off | Print one `[req]` line on stderr for every request that leaves the batch scheduler (see [Queue and request observability](#queue-and-request-observability)). Requires serve mode with `--max-concurrent >= 2`; otherwise startup fails instead of ignoring it. |
| `--prefill-layer-slice <0..40>` | `0` | Single-GPU Qwen4: yield every `N` layers; excludes `--tp > 1`, `--pp > 1`, `--loop`. Env `XE_PREFILL_LAYER_SLICE` |
| `--max-body-mb <N>`, `--sse-keep-alive-interval <s>` | `64`, `15` | HTTP body cap; SSE heartbeat during queue waits & long prefills (`0` off) |
| `--header-timeout <s>`, `--keep-alive-timeout <s>`, `--request-timeout <s>` | `60`, `60`, `300` | HTTP read budgets (headers, idle keep-alive reuse, full body upload); streams are unbounded |
| `--pd-role <none\|prefill\|decode>`, `--pd-bind <host:port>`, `--pd-prefill-peer <host:port>`, `--pd-min-tokens <N>`, `--pd-key-env <ENV>` | `none`, `host:port+1`, unset, `512`, `XE_PD_KEY` | Single-GPU Qwen4 (`--max-concurrent 1`) live disaggregated Prefill -> Decode (`P4DX v1`) transport bridge: `prefill` serves `POST /v1/internal/pd_prefill` streaming CRC32C + SHA-256 verified KV/GDN/PLE frames; `decode` delegates text prompts `>= --pd-min-tokens` to `--pd-prefill-peer` authenticated via `X-Xe-PD-Key` (`$XE_PD_KEY`) |
| `--update-check` / `--no-update-check` | on | Cached release notice |

### Stop sequences and token probabilities

On `/v1/completions` and `/v1/chat/completions`, requests with both `stop` and `logprobs` receive a token report once the stop filter releases the whole token. When a stop begins within a token, the response includes its visible prefix and omits that token's report. The same rule applies to streaming and buffered responses.

### Local model residency

A trusted local controller can release the GPU for another process while keeping the HTTP listener,
tokenizer and stored Responses alive. This is opt-in for single-device Qwen4 (`qwen4` or `qwen4_moe`)
with `serve --host 127.0.0.1 --max-concurrent 2` or higher concurrency. Set
`XE_SERVE_RESIDENCY_KEY` to a random secret (32–256 printable non-space ASCII bytes) before starting
the server. An invalid key or unsupported serving configuration fails startup. Leave it unset to
omit these routes. The model loads at startup as usual.

Send `X-XE-Residency-Key` on all three endpoints, in addition to the usual API credentials if configured.
Keep the key out of URLs and logs. Do not proxy these endpoints to untrusted clients. Requests with
an Origin header, query parameters or model overrides are rejected. Send no body (POST also accepts
the literal `{}`). Enabled routes are listed in `GET /v1/capabilities` while loaded.

| Request | Successful result |
| --- | --- |
| `GET /v1/residency` | Returns `model` and `state` (`loaded`, `unloading`, `sleeping`, `loading`, `failed`) |
| `POST /v1/unload` | Returns `sleeping` after the scheduler exits and the device runtime confirms teardown |
| `POST /v1/load` | Returns `loaded` after reopening the original checkpoint with the startup settings |

Both POSTs are synchronous and idempotent. Allow time for device synchronization and loading.
A competing transition or an unload during an active request returns HTTP 409. Retry after the
request finishes. If the client times out, check the state before retrying. Inference and health
return HTTP 503 while unavailable and never trigger a reload. Text tokenization, detokenization
and `/metrics` remain available. Process counters and stored Responses keep their normal lifetime
and expiry limits. In-memory model caches and GPU allocations are rebuilt. Driver caching can
delay a change in reported VRAM usage.

A failed load returns HTTP 503. Retry only from `sleeping`. If teardown cannot be confirmed the
server enters `failed` and requires a process restart. The controller must keep the original
checkpoint and kernel files unchanged while the server is running.

### Queue and request observability

With `--max-concurrent >= 2`, `/metrics` also exports these series (observation only; admission never reads them). `xe_serve_num_requests_waiting` counts a request from the moment the HTTP handler has parsed and validated it until the scheduler has given it a slot **and** finished its setup (among other work: draining deferred work, restoring a prefix snapshot into the slot, cache-miss diagnosis, drafter and vision preparation); `xe_serve_num_requests_running` starts there. The series below split that span.

| Series | Type | Meaning |
|---|---|---|
| `xe_serve_scheduler_pending` | gauge | Requests in the scheduler queue, not yet given a slot. |
| `xe_serve_scheduler_starting` | gauge | Requests that have a slot but whose setup is not finished; `waiting` still counts them and `running` does not yet. Work done after a request has left `pending` but before the slot is given (among other things the image probe, live-slot matching and its KV re-check, and the prefix-cache lookup, including a Tier-3 disk read) is in neither gauge: only `waiting` counts the request during that time. |
| `xe_serve_scheduler_start_seconds_total` | counter | Time between being given a slot and the end of setup (among other work: draining deferred work, restoring a snapshot into the slot, cache-miss diagnosis, drafter and vision preparation), summed over requests. Work done before the slot is given, such as the prefix-cache lookup including a Tier-3 disk read, is not in this counter; it is part of `xe_serve_scheduler_queue_seconds`. |
| `xe_serve_scheduler_free_slots` | gauge | Serving slots not occupied by a request. |
| `xe_serve_scheduler_parked` | gauge | Requests that were decoding and now wait with their state in host memory, because the unified KV pool cannot hold the growth of every running request. They keep their slot, produce no tokens meanwhile (a stream gets its keep-alive comments), and resume when the other requests are done. The server log has a `[KV-POOL] parked ...` and a `[KV-POOL] resumed ...` line for each. |
| `xe_serve_scheduler_parked_total` | counter | Times a decoding request was parked under unified KV-pool pressure. |
| `xe_serve_scheduler_admission_blocked_iterations_total{reason}` | counter | Scheduler loop iterations that ended admission with requests still queued: `no_slot` (every slot busy) or `kv_pool_admit` (a slot was free but the unified KV pool could not yet promise the request's prompt + `max_tokens`). It counts loop iterations, so its rate depends on how long each iteration takes; it is not a count of requests or of seconds. |
| `xe_serve_scheduler_queue_seconds{reason}` | histogram | Time from entering the scheduler queue to being given a slot (it includes, among other work done before the slot is given, the image probe, live-slot matching, the KV admission check and the prefix-cache lookup such as a Tier-3 disk read, and it ends before the setup counted by `start_seconds_total`; a non-finite duration is recorded as 0), by the last reason the request was held back. `not_blocked` means no admission stop happened while it was queued: the wait is scheduler-loop latency plus that pre-slot work. |

`pending` is refreshed when a request is queued, each time a request leaves the queue (to take a slot, or because the scheduler refuses it) during an admission pass, and at the end of every pass; a request cancelled while queued is only removed from `pending` at the end of the pass. `free_slots` is refreshed at the start of every scheduler loop iteration, when a request takes a slot, and at the end of every pass. Both are stored values, not recomputed at scrape time. `starting` is an exact counter.

`--log-requests` (needs serve mode with `--max-concurrent >= 2`; also accepted as `log_requests` in a `--config` file) prints one space-separated `key=value` line for every request that leaves the batch scheduler, including requests cancelled while queued, for example `[req] id=j12 prompt_tokens=900 cached_tokens=512 recomputed_tokens=388 tier=snapshot miss_reason=- max_tokens=262000 max_tokens_default=1 queue_ms=1234.6 wait_reason=kv_pool_admit outcome=ok finish=stop`. `tier` is `live`, `snapshot` or `miss` from the prefix-cache lookup, `off` when the prefix cache is disabled, or `none` when no lookup result was applied to a slot (the request was cancelled or refused while queued, the vision probe failed before a slot was given, or its setup failed before or while the result was applied; the lookup itself may have run); `max_tokens_default=1` means the client sent no cap and the server default applied; `wait_reason` is the last reason the request was held back; `outcome` is `ok`, `cancelled`, `error` or `rejected` (refused by the scheduler's KV admission; a prompt that can never fit the pool is refused before it is queued and logs no line); `finish` is `stop`, `length` or `none`. `id` is a scheduler sequence number, and the line carries no prompt text.

**Stateful Responses.** `POST /v1/responses` with `"store": true` keeps history in memory; send the last ID as `previous_response_id`. Defaults are `store: false`. Errors: `404 previous_response_not_found`, `413 request_too_large`, `503 response_history_busy`.

Limits (flag / env `XE_SERVE_RESPONSE_HISTORY_*`, range, default): `--response-history-mb` `0..1048576`, `512`; `--response-history-max-responses` `0..16384`, `128`; `--response-history-max-expanded-mb` `0..1048576`, `128`; `--response-history-in-flight-mb` `0..1048576`, `1024`; `--response-history-ttl` `0..31536000` s, `3600`; `--response-token-cache-mb` (env `XE_SERVE_RESPONSE_TOKEN_CACHE_MB`) `0..1048576`, `0`; `--vision-image-cache-mb` (env `XE_SERVE_VISION_IMAGE_CACHE_MB`) `0..1048576`, `512`.

With `--response-token-cache-mb` enabled, a stored response may retain the rendered input, including instructions and tool definitions, for the lifetime of the ID. Each continuation still renders its own template. It reuses token IDs only for identical leading spans and never inherits earlier request settings. A read-only continuation can reuse a previous encoding but does not store a new one. The separate budget includes encodings pinned by active requests. Under pressure, the server drops least recently used encodings without dropping response IDs. Monitor `xe_serve_response_token_cache_bytes` and `xe_serve_response_token_cache_reused_tokens_total` at `/metrics`. These counters are independent of GPU prefix-cache hits. Joined-span templates (DeepSeek-V4.1) bypass this cache because token boundaries can cross spans.

## Precision and validation

| Option | Notes |
|---|---|
| `--int8-lm-head` / `--bf16-lmh` / `--bf16-hc` / `--bf16-head` | INT8 or exact BF16 `lm_head` and Hyper-Connections (`--bf16-head` = both) |
| `--eval-seq-logits <in.bin> <out.bin>`, `--eval-prefill-logits <in> <out>`, `--dump-logits <file>`, `--verify-vision <png> <ref>` | FP16 row-logits evaluators for KL against a reference; debug comparison |

## Environment variables — Advanced / Rollback / Diagnostics (Ignore for Normal Use)

> **Most users should skip this entire table.** Lossless wins are ON by default or auto-wired by `xe-serve run --model <dir>`. Use `XE_*` variables only for narrow opt-in memory/swarm overrides, A/B measurement, or safe rollback when filing a bug report.

| Variable | Meaning |
|---|---|
| `XE_PREFILL_PRECISION` | Same as `--prefill-precision` (`auto\|bf16\|int8`) |
| `XE_EXL3_PREFILL_DTYPE` | Same as `--exl3-prefill-dtype` (`auto\|fp16\|int8`) |
| `XE_VMEM_CHUNK_MB`, `XE_VMEM_MULTI_SLICE_SLAB` | Hardware-MMU KV pool physical chunk size override in MiB (`0` auto = `2 MiB`, auto-widening to `4/8 MiB` when `/proc/sys/vm/max_map_count < 131072` on multi-GiB pools); `XE_VMEM_MULTI_SLICE_SLAB=1` opts into sub-offset physical slab slicing (default `0` keeps 1:1 `offset == 0` physical handles for Intel NEO `zeVirtualMemUnmap` safety) |
| `XE_KV_ADMIT_STRICT` | Qwen4 unified KV admission: `0` (default) reserves rolling `2,048`-token windows with per-step decoder parking/restore; `1` restores strict full-`max_tokens` horizon reservation (fails closed outside `0/1`) |
| `XE_KV_HOST_RESIDENT_TOKENS` | Enables Qwen4 Host-RAM streaming INT8 KV (`--kv-resident <tokens>`, range `0..1048576`) |
| `XE_NO_VRAM_RADIX_CACHE` | `1` disables elastic VMEM-backed GDDR6 Tier-1 Qwen4 radix block caching (`Q4VramRadixCache`; default `0` borrows idle whole `offset == 0` VMEM chunks and reclaims them automatically on KV growth) |
| `XE_NO_GPU_LOGIT_FILTER` | `1` forces CPU full-logit readback instead of in-place GPU sparse penalty + `logit_bias` + `32 KiB` JSON grammar bitmask filtering (`xe2_logit_sparse_penalties_f32` / `xe2_logit_bitmask_f32`) |
| `XE_DISABLE_CERTIFIED_LM_HEAD` | `1` disables the optional provably lossless two-stage certified BF16 `lm_head` (`kernels/xe_certified_lm_head.cl`, default ON only with `--bf16-head` / `XE_BF16_LMH=1` when the module is built and VRAM headroom fits) and falls back to the full BF16 head. Certified mode is greedy / bounded `top_k <= 64` only; grammar, penalties, `logit_bias`, logprobs, `min_p`, `top_p < 1`, unbounded temperature sampling and Gumbel skip it before Stage 1. |
| `XE_ZERO_WAIT_SAMPLER`, `XE_DISABLE_ZERO_WAIT_SAMPLER` | Unfiltered `T > 0` (`top_k=0`, `top_p=1`, `min_p=0`, no penalties/grammar/logprobs) zero-wait GPU Coupled Gumbel-Max sampler: default **ON** (`XE_ZERO_WAIT_SAMPLER=1`), reducing logit readback from full FP32 vocab (`V * 4 B`) to a single `64 B` device packet (`XeSamplerOutDev`) per row across first-token, serial decode, and speculative verify/bonus (bit-identical `ndiff = 0` between serial and speculative verification, including Qwen4 `--tp 2` / `--pp` / `--ep`). Set `XE_ZERO_WAIT_SAMPLER=0` or `XE_DISABLE_ZERO_WAIT_SAMPLER=1` to roll back the entire session to the legacy host `Sampler` draw |
| `XE_L0_IMM_APPEND`, `XE_L0_HOST_VISIBLE_EVENTS` | Level-Zero submission / event diagnostics: `XE_L0_IMM_APPEND=1` (opt-in, default `0`) routes recorded graph replay through `zeCommandListImmediateAppendCommandListsExp` onto the in-order immediate list when supported by the driver (`0` replay-entry host syncs and `0` implicit queue drains); `XE_L0_HOST_VISIBLE_EVENTS=1` (default `0`) forces `ZE_EVENT_POOL_FLAG_HOST_VISIBLE` on internal device-only copy hand-off event pools for debugging |
| `XE_NO_FAST_QSA_I8` | `1` falls back from cooperative GQA + 16-token double-buffered `qwen4_qsa_sparse_attn_stage1_i8_fast` to `qwen4_qsa_sparse_attn_stage1_i8` (`0 ULP` identical) |
| `XE_DISABLE_3PLANE_INT8_ATTN` | Default `1`. `0` opts Qwen4 INT8 KV speculative verify (`M>=2`) into the 3-plane fixed-point `s8×s8` XMX path (`qwen4_qsa_xq_i8_{q_digits,max,attn,finalize}`). That path rounds differently from the per-row FP32 INT8 kernels used by serial, multi-slot and zero-copy decode, so greedy speculative output can then differ from serial. Non-INT8 shared-KV verify formats stay unaffected |
| `XE_DISABLE_SHARED_KV_VERIFY` | `1` restores all four Qwen4 sparse attention call sites (`launch_qsa`, k8v4 sparse, MTP, multi-slot) across every KV format (opt-in `int8` XQ-I8, and `bf16` incl. `gqa=12`, `int4`, `manifold_*`, `k8v4` shared-KV verify which activate at `M>=2` while keeping `M=1` serial decode on the proven per-row kernels) to baseline (`XE_NO_QSA_SPARSE_XMX=1` also disables it) |
| `XE_GLM5_MLA_XMX_MIN_M`, `XE_DSV41_XMX_SMALL` | GLM-5.3 `XE_GLM5_MLA_XMX_MIN_M` overrides the minimum row count for absorbed-MLA XMX (default `17` keeps serial `M=1`, MTP verify `M=2..16` and SoloSpec on identical non-XMX arithmetic for greedy `ndiff = 0` `#199`; set `1` to opt into the `+9.6%` sliced/DPAS XMX path across `M=1..16`); DeepSeek-V4.1 `XE_DSV41_XMX_SMALL=1` opts into `S <= 16` XMX linear/indexer kernels (default `0` keeps `S=1..16` 100% `M`-invariant for DSpark greedy parity `#174`) |
| `XE_SWARM_ROW_ALLOC_DP` | `1` selects the experimental exact finite-DP Qwen4 batched-DFlash row allocator when `--swarm-row-alloc` is absent; unset/`0` keeps the legacy `uniform` planner. Invalid boolean spellings fail closed. Set `XE_SWARM_TRACE=1` with DP mode for one scheduler diagnostic per planned round, including participant count, distinct priority weights, row allocation, and the cumulative active-DP counter |
| `XE_TOOL_LOOP_GUARD`, `XE_PD_KEY` | Environment defaults for `--tool-loop-guard` (`0\|3..16`) and `--pd-key-env` shared `P4DX v1` authentication secret |
| `XE_VISION_LEGACY_ATTN`, `XE_VISION_BCS_PREFETCH`, `XE_VISION_NO_GEMM2D`, `XE_VISION_CPU_PATCHIFY`, `XE_VISION_CPU_SCALAR`, `XE_VISION_PROFILE` | Qwen4 ViT controls: `XE_VISION_LEGACY_ATTN=1` falls back to legacy per-head attention; `XE_VISION_BCS_PREFETCH=0` disables `BCS1` block prefetch under `--vision-residency ram`; `XE_VISION_NO_GEMM2D=1` falls back from `vis_gemm_bf16_bias_2d` to `vis_gemm_bf16_bias`; `XE_VISION_CPU_PATCHIFY=1` disables GPU patchify; `XE_VISION_CPU_SCALAR=1` forces the scalar CPU ViT path under `--vision-residency cpu`; `XE_VISION_PROFILE=1` logs per-stage ViT timings |
| `XE_I8_DEC_M4`, `XE_MOE_ROUTER_M4` | Opt-in Qwen4 four-row INT8 decode (`XE_I8_DEC_M4=1`, incompatible with `XE_I8_DEC_KS`) and four-row MoE router (`XE_MOE_ROUTER_M4=1`) |
| `XE_GLM5_NO_NUCLEUS_TOPK64` | `1` disables the GPU top-64 + softmax-mass nucleus fast path for GLM-5.3 sampled MTP draft proposals and verify rows (`top_k=0`, `top_p < 1`); default `0` uses the certified GPU top-64 path and falls back to a full-vocab row when the nucleus exceeds the 64-entry list |
| `XE_GLM5_SOLOSPEC` | GLM-5.3-Flash SoloSpec mode: `auto` (default; unset or empty) = conservative-adaptive, with or without MTP: a chain is verified only when its first draft comes from a context match of order `>= 3`, an echo entry the target confirmed at least once, or the carry once its measured hit rate is `>= 0.5`, and a drafter with 2 consecutive zero-accept rounds sits out 8 serial rounds (doubling to 64 on each further failure); `1` = the same drafter without the first-draft gate (adaptive cost model + zero-accept back-off only); `0` = off (MTP-only if a block is loaded). Anything else fails closed. `--solospec` forces `1` |
| `XE_GLM5_SOLOSPEC_K` | GLM-5.3-Flash: most SoloSpec drafts per round, integer `1..15`, default `7`; `--solospec-k` wins |
| `XE_GLM5_SOLOSPEC_ADAPTIVE_K` | GLM-5.3-Flash: `1` (default) lets the cost model pick the verify row count per round; `0` always verifies the whole chain |
| `XE_GLM5_MTP_CTX`, `XE_GLM5_MTP_CONTEXT` | GLM-5.3-Flash layer-45 draft block: prompt positions it follows, `1..1024`, default `512` (a long prompt would otherwise cost one MoE layer per prompt chunk); `XE_GLM5_MTP_CTX` wins when both are set |
| `XE_GLM5_MTP_NORM` | GLM-5.3-Flash layer-45 MTP norm chain: `0` legacy (pre-`final_norm` target hidden, raw block output fed back), `1` target `final_norm(hc_mean(x_hc))` only, `2` recurrent `shared_head.norm(block output)` only, `3` both (default); anything else fails closed |
| `XE_GLM5_MTP_CONF` | GLM-5.3-Flash layer-45 MTP confidence gate (`0..1`, default `0.0` = off; never set `0.35` at `T=1.0`, which degrades real-sampling acceptance); fails closed outside `[0, 1]` |
| `XE_GLM5_INCLUSIVE_HOST` | GLM-5.3-Flash host RAM expert tier: `1` (default) inclusive — promoted experts keep their host copy and VRAM victims with a host copy evict without D2H; `0` rolls back to exclusive promotion (D2H on every eviction) |
| `XE_GLM5_COLD_PIPE`, `XE_GLM5_COLD_STREAM` | GLM-5.3-Flash cold staging: `XE_GLM5_COLD_PIPE=1` (default) uses double-buffered pinned host staging (`0` legacy single-stage rollback); `XE_GLM5_COLD_STREAM=1` (default) streams grouped-prefill cold misses through the tail streaming bank (`0` off) |
| `XE_GLM5_CPU_COLD` | GLM-5.3-Flash portable self-tuning AVX2 CPU-in-RAM EXL3 offload (`0..8`, default `0` = off): max RAM-resident experts per layer run on CPU in parallel with GPU/PCIe |
| `XE_GLM5_MTP_VRAM_MB` | GLM-5.3-Flash draft block: VRAM cache for its 288 routed experts in MiB, default `1536` |
| `XE_GLM5_MTP_HOST_GB` | GLM-5.3-Flash draft block: pinned host RAM for the experts that miss the VRAM cache, in GiB; default auto = room for all `288` experts (about `7 GiB`) |
| `XE_GLM5_KDA_CHUNK` | GLM-5.3-Flash prefill: `1` (default) runs the chunkwise WY KDA recurrence on row strips of `>= 64` when `linear_lower_bound >= -8` (`glm5_kda_chunk_prep` + `glm5_kda_chunk_recur`, 64-row tiles on the matrix engines); `0` keeps the token-serial recurrence. Needs a kernel pack that carries both kernels. Both agree to rounding only, so with `1` a wide prompt's logits are not bit-identical across `--prefill-chunk` sizes; anything but `0`/`1` fails closed |
| `XE_GLM5_HC_XMX` | GLM-5.3-Flash prefill: `1` (default) mixes the hyper-connections of row blocks of `>= 32` on the matrix engines (`glm5_hc_fn_split` + `glm5_hc_mix_xmx` + `glm5_hc_sinkhorn`), smaller blocks keep the per-token mix; `0` keeps the per-token mix everywhere. Same output to rounding; with `1` logits are likewise not bit-identical across `--prefill-chunk` sizes. Needs a kernel pack that carries the three kernels; anything but `0`/`1` fails closed |
| `XE_GLM5_FP8_GROUPED`, `XE_GLM5_FP8_XMX`, `XE_GLM5_FP8_XMX_MIN_M` | GLM-5.3-Flash native FP8 prefill: `XE_GLM5_FP8_GROUPED=1` (default, when the kernels are present) gathers routed token rows on the GPU and runs expert tiles in grouped multi-expert FP8 `[128,128]` XMX launches instead of per-expert gather/projection loops; `0` restores the per-expert path. Tiles below `XE_GLM5_FP8_XMX_MIN_M` (default `17`) keep the scalar projection exactly as the per-expert path does; `XE_GLM5_FP8_XMX=0` disables FP8 XMX dispatch. Same output bit for bit; values outside the fail-closed `0/1` or `1..4096` contracts are rejected |
| `XE_NO_NH_W8A8_PREFILL` | NemotronH / Cascade-3 prompt rows (`M > 16`): `1` restores the BF16-activation DPAS prefill path, bit for bit, for the dense and the routed expert projections; unset/`0` quantizes the rotated activations to INT8 with one scale per 128-block and runs native W8A8 INT8 DPAS. Prompt logits differ slightly between the two; decode and speculative verify arithmetic are the same |
| `XE_NO_NH_MOE_W4A8` | NemotronH / Cascade-3 XeBit4 routed experts, prompt rows only: `1` keeps the BF16-activation expert tiles while the dense projections stay on INT8; unset/`0` runs W4A8 INT8 DPAS over 128-pair expert tiles |
| `XE_NH_SSM_CHECKPOINTS` | NemotronH single-slot speculative verify: `1` makes the rows128 verify scan store the exact SSM state after every row, so commit copies the accepted row's checkpoint; default `0` keeps the scan read-only and rescans the accepted prefix in place on commit. Without the rows128 kernel the legacy copy-and-rescan path is used. On the 23-layer Cascade-3 target this reserves 368 MiB for eight FP32 checkpoints; leave it off for minimum memory use |
| `XE_NO_NH_XMX_ATTN` | NemotronH / Cascade-3 decode and speculative verify: `1` restores the per-row attention kernels (`attn_gqa_bf16_d128`, `attn_gqa_bf16_d128_slots`). Default: the XMX kernel `q4df_cache_attn_xmx_rows_bf16`, which reads the K/V cache of a sequence once for up to 8 rows; the gain grows with the context. Serial, speculative and multi-slot decoding stay token-identical either way; the two modes differ in FP32 rounding |
| `XE_NH_DFLASH2_CONF` | NemotronH / Cascade-3 with a DFlash2 drafter (`--dflash`): verify the drafts before the first one whose selector probability is below this value, in `[0, 1)`; default `0.5`, `0` verifies all of them. The first draft is always verified. Changes speed only, never the reply |
| `XE_EXL3_DENSE_I8` | `1` (default): unpack `>= 6 bpw` EXL3 spine to INT8 at load. `0`: keep native (makes `--tp 2` match 1 GPU token for token) |
| `XE_EXL3_DENSE_STRIP` | `0` restores per-tile dense EXL3 prefill kernels (same-binary A/B) |
| `XE_NO_EXL3_ROW_I8` | `1` disables pure-`int32` per-row INT8 L2-strip EXL3 prefill (`exl3_dp_gemm_i8_row`) and restores `g128` (`exl3_dp_gemm_i8`) |
| `XE_EXL3_DP_STRIP_MB` | `1..40` overrides the dense L2-strip byte budget in MiB (`12` reproduces the legacy launch geometry exactly; unset keeps the 40 MiB workstation-card default) |
| `XE_EXL3_NO_SK` | `1` (exact string): every engine runs EXL3 dense decode (`M <= 16`) with the single-pass kernel. Default: narrow projections split their K blocks over up to 8 work-groups (Split-K), chosen from the shape and the Xe core count only, never from `M`. Serial and speculative decoding stay token-identical either way; the two modes differ in FP32 summation order |
| `XE_EXL3_NO_PAIR_KS2` | `1` (exact string) keeps the four-slice paired 5 bpw decode kernel (`exl3_pair_dec_b10`) where the default is the two-slice, single-wave `exl3_pair_dec_b10_ks2`. Output bytes are the same either way |
| `XE_EXL3_MOE_PRE_TILE` | Qwen4 EXL3 MoE prefill tile: `auto`, `32`, `128` |
| `XE_DSV41_GROUPED_MOE` | DeepSeek-V4.1 EXL3 routed experts at `<= 16` rows (decode, DSpark verify and drafter): `1` (default) runs all experts of a layer in 5 launches, `0` restores the per-expert path (same output bit for bit) |
| `XE_DSV41_NO_PREP_REUSE` | `1` (exact string): DeepSeek-V4.1 rotates the EXL3 input again for every projection. Default: a projection that reads the same input as the previous one, with byte-identical `suh` signs (compressor `wkv`/`wgate`, attention/indexer `wq_b`, shared-expert `w1`/`w3`), reuses the rotated input. Same output bit for bit |
| `XE_DSV41_GROUPED_PREFILL` | DeepSeek-V4.1 EXL3 routed experts at `> 16` rows (prefill chunks): `1` (default) runs blocks of up to 4096 (token, expert) pairs with a few launches per kernel family instead of about 9 launches per expert and row tile; `0` restores the per-expert path (same output bit for bit). Needs `XE_DSV41_GROUPED_MOE=1` and INT8 prefill (`XE_EXL3_PREFILL_DTYPE=fp16` keeps the per-expert path) |
| `XE_DSV41_FP8_XMX`, `XE_DSV41_FP8_XMX_MIN_M` | DeepSeek-V4.1 block-scaled FP8 linears: `XE_DSV41_FP8_XMX=1` (default) enables the multi-row XMX kernel when present; `XE_DSV41_FP8_XMX_MIN_M` is the first row count allowed onto it (default `4`, so `M=4..16` decode/verify tiles use XMX; set `17` to restore the previous scalar small-`M` dispatch). Values outside the fail-closed `0/1` or `1..4096` contracts are rejected |
| `XE_DSV41_TOPK32`, `XE_DSV41_TOPK32_MIN_TC` | DeepSeek-V4.1 sparse-indexer top-k for calls of `<= 16` rows: `XE_DSV41_TOPK32=1` (default) uses the 32-work-group radix select once the visible context reaches `XE_DSV41_TOPK32_MIN_TC` (default `24576`); `0` restores the single-work-group kernel, and raising the threshold keeps it off below that context. The selected indices and ordering contract are identical |
| `XE_DSV41_SA_SPLIT` | DeepSeek-V4.1 sparse attention of calls of `<= 16` rows (decode, DSpark verify and drafter): `1` (default) gives every 128-index segment of a row its own work-groups and merges the segment partials in a second kernel (`320` sub-groups on a 1-row, 640-index scan instead of `64`); `0` runs the single-pass kernel for every row count. Serial and speculative decoding stay token-identical either way. A call of one segment gives the same output bit for bit; with more segments the two modes round the probabilities against different maxima and merge in a different FP32 order. Prefill (`> 16` rows) is not affected |
| `XE_DSV41_HC_SPLIT` | DeepSeek-V4.1 mHC mixes of calls of `<= 3` rows (decode, verify): `1` (default, when the kernels are present) splits the `D` columns of the 25 dot products across `16` work-groups and merges their FP32 partials in a second kernel (`256` sub-groups per token instead of `16`); `0` runs the single-work-group `dsv41_hc_mix_sinkhorn` for every row count. `pre`, `post` and `comb` are bit-identical either way. Calls of `>= 4` rows use `dsv41_hc_mix_sinkhorn_x4` |
| `XE_DFLASH_EXL3_COLS` | Single-GPU Qwen4 DFlash-2 with the target EXL3 head and the top-16 selector. `0` (default) projects the full vocabulary. A positive multiple of `1024` below the vocabulary size projects only the first IDs **for proposals** at the full physical stride. Verification is unchanged. Measure acceptance on the intended language and prompts. |
| `XE_DFLASH_PROPOSAL_TEMP_SCALE` | Qwen4 DFlash-2 selector temperature multiplier for GPU top-k sampling. Default `1`, range `0.25` to `2`. Leaves target sampling, confidence, greedy proposals and suffix matches unchanged. Changes sampled paths at fixed seed. Non-default values require a DFlash-2 checkpoint. |
| `XE_DFLASH_RATE_K` | Optional Qwen4 DFlash-2 stopping rule. Requires adaptive K and the top-16 selector. Prices extra rows using recent tokens per ms and the ranks of already included proposals. Applies to single-slot sampled GPU top-k verification without chaining, structured output or a thinking budget. Default off. Changes the sampling schedule and may change fixed-seed responses. |
| `XE_EXL3_MTP_COLS` | Qwen4 single-GPU EXL3 MTP opt-in draft vocabulary prefix (`0` off, or multiple of `128` up to `vocab/2`, e.g. `65536`; target verification keeps full vocabulary; with an LM-head `--lora` the draft prefix uses the base head and verification the full adapter; fails closed with shadow head, TP, or PP) |
| `XE_MTP_BATCH_K` | Opt-in cap (`1..7`) on per-request MTP draft depth during multi-slot Qwen4 HTTP verification (`slots > 1`; never exceeds `--mtp-k`, leaves single-request depth unchanged) |
| `XE_NO_TP_RS_FUSE`, `XE_TP_NO_P2P`, `XE_PP_NO_P2P`, `XE_NO_PP_REPLAY` | Turn off fused INT8 reduce-scatter; force host-memory TP / PP traffic (GLM-5.3-Flash `--pp 2` prefill included: the pinned host relay instead of the device-to-device stage hand-off); `XE_NO_PP_REPLAY=1` keeps Qwen4 pipeline stages on immediate command lists instead of resident decode graph replay |
| `XE_ENABLE_P2P_MAILBOX` | Qwen4 `--tp` small-payload decode AllReduce (`M = 1..16`, `0\|1`, default `0`): `1` opts into the experimental 64B-coalesced `xe_p2p_mailbox` split-phase push + ascending-rank poll-reduce path (`xe_p2p_push_bf16_64b` + `xe_p2p_poll_reduce_bf16_n`; default `0` keeps the production `qwen4_ops` TP allreduce kernels active, bit-identical `ndiff = 0`) |
| `XE_DSV41_LINK_SYNC` | DeepSeek-V4.1 `--pp`: `1` makes each stage wait on the host for its peer-to-peer hand-off copies instead of letting the next GPU wait for them on the device (same output bit for bit) |
| `XE_DSV41_YOCO_KEEP`, `XE_DSV41_YOCO_MODE` | DeepSeek-V4.1 values for `--yoco-prefill-keep` (a whole number or `auto`) and `--yoco-prefill-mode` when the flag is absent |
| `XE_DSV41_EP` | DeepSeek-V4.1 / GLM-5.3 value for `--ep` (`1` or `2`; any other value fails closed) when the flag is absent. `--ep 2` is pure Expert Parallelism on two GPUs; incompatible with `--pp > 1`, `--pp-split` and `--tp > 1` |
| `XE_GLM5_EP` | GLM-5.3-Flash value for `--ep` (`1` or `2`; any other value fails closed) when neither `--ep` nor `XE_DSV41_EP` is set. `--ep 2` splits the `288` routed experts `144`/rank (`e % 2 == rank`), halves the per-rank host-tier budget and runs rank 0's `lm_head` + layer-45 MTP only |
| `XE_DSV41_ASYNC_PREFETCH` | DeepSeek-V4.1 EXL3 with offloaded experts: `0` (default) keeps cold reads strictly router-exact in `ensure_resident()`; `1` (opt-in) prefetches the next layer's unresident experts during prefill (`>= 64` rows) into a `1.5 GiB` pinned host arena (only beneficial when the NVMe has spare bandwidth beyond routed experts; turns itself off when the driver cannot import host memory) |
| `XE_DSV41_ENGRAM_COALESCE`, `XE_DSV41_ENGRAM_STATS` | DeepSeek-V4.1 Engram row misses of `>= 32` rows: `XE_DSV41_ENGRAM_COALESCE=1` (default) merges them into sorted extents, `0` reads row by row. `XE_DSV41_ENGRAM_STATS=1` prints one line per Engram layer and forward call: backend (`io_uring` or `pread`), rows, reads, useful and submitted MiB, elapsed ms |
| `XE_DSPARK_CONF` | DeepSeek-V4.1 DSpark draft gate, per draft: stop drafting at the first draft after the first whose confidence-head probability is below this. Default `0.15` when routed experts are offloaded (tuned for `T=1.0` Leviathan rejection sampling), `0` (off) when all are resident. Every drafted token is still verified, so greedy output stays `ndiff = 0` |
| `XE_DSPARK_CONF_CUM` | DeepSeek-V4.1 DSpark draft gate, cumulative: stop before the draft where the product of the probabilities so far falls below this (`0..1`). Default `0.35` when routed experts are offloaded (a rejected draft still pulls its experts through RAM / NVMe; on `2x B70` with `1214` cutoffs `0.25..0.40` cut checkpoint reads by `28..32%` and raised decode `11.4 -> 14.1..15.7 tok/s`), `0` (off) when all are resident; `0` is the rollback. Counts the first draft, so a step may draft nothing and run one plain decode step (or a recycled chain, `XE_DSV41_SOLOSPEC_EXT`) |
| `XE_DSPARK_CONF_TEMP` | Temperature of the DSpark confidence head: one value, or a comma list per draft position where the last value repeats (default `1`) |
| `XE_DSPARK_CHAIN` | DeepSeek-V4.1 chained DSpark blocks (`0\|1`, default `1`; only acts when `--dspark` exceeds `dspark_block_size`). When every token of a block passed the gate and the running product of the confidence-head probabilities is still `>= XE_DSPARK_CHAIN_CUM`, another block is drafted from the last draft token, at most `15` drafts in all. Each MTP layer's window ring holds the earlier blocks' draft KV while the next block runs and is restored afterwards. Needs the confidence head. Every drafted token is still verified: greedy stays `ndiff = 0`. `0` is the rollback |
| `XE_DSPARK_CHAIN_CUM` | Running acceptance product a chained DSpark block needs (`0..1`, default `0.45`) |
| `XE_DSPARK_PIN_VRAM` | DeepSeek-V4.1 (`0\|1`, default `0`): `1` gives the DSpark MTP experts their own expert pool and sizes it fully resident (all `3 x 128` on `1214`) before the backbone pools share the rest, when the VRAM budget holds it plus one slot per other pool; otherwise the normal proportional packing runs (a stderr line says so). The `[tiers]` line prints `dspark_pinned=1` when it applied. For A/B runs |
| `XE_DSV41_SUFFIX_HYBRID` | DeepSeek-V4.1 DSpark sessions (`0\|1`, default `1`): the suffix index over the prompt and the committed stream drafts a long exact match (`>= 4` tokens matched, more drafts than one DSpark block) without a draft pass, and extends a DSpark proposal whose every token passed the gate with the exact continuation of `[pending token, drafts]` (`>= 3` tokens matched, `q = 1`) |
| `XE_DSV41_SOLOSPEC_EXT` | DeepSeek-V4.1 DSpark sessions (`0\|1`, default `1`): SoloSpec echo memory per request (`6 MiB` host RAM; context n-grams of orders `1, 2, 3, 4, 6, 8` -> the target's token, learned from the prompt and from every verify row, accepted or rejected, plus the Jacobi carry). It backs up the suffix index for the long match (order `>= 4`) and the tail extension (order `>= 3`), and when the gate stops DSpark before `2` drafts it recycles a `>= 3`-token chain (the carry may lead it). Every drafted token is verified; sampled runs verify these drafts against `q = 1` (exact Leviathan rejection) |
| `XE_DSV41_DEC_STRIPE_KB` | DeepSeek-V4.1 decode / verify / draft checkpoint (cold) expert reads: `auto` (default) splits each read chunk into about one O_DIRECT read per I/O thread (`256 KiB` steps, `512 KiB..2 MiB`; one `10.6 MiB` expert at `12` threads reads as `11 x 1 MiB`), `0` keeps the fixed `2 MiB` stripe, `N` (multiple of `4`, `64..65536`) a fixed `N KiB`. Byte-identical expert data. Decode also sizes the staging lanes for `min(12, wave experts)` on first use so a wave with one more cold expert does not regrow them |
| `XE_DSV41_LOAN_REHYDRATE` | DeepSeek-V4.1 (`0\|1`, default `1`): when a prefill's expert loan ends, the hottest RAM-tier experts (decayed hit count `>= 1`) are copied back into the free persistent VRAM slots over the copy engine (no checkpoint read); the next kernel waits for the last copy. The `[tiers]` line reports `loan_rehydrated=N`. `0` leaves the slots empty for decode to refill |
| `XE_DSV41_COLD_URING` | DeepSeek-V4.1 cold NVMe reads: `1` (default on Linux, automatic `pread` fallback when unsupported) batches cold expert reads via `io_uring`; `0` keeps the `pread` worker pool. Fails closed on anything other than `0`/`1` |
| `XE_DSV41_PRE_COLD` | DeepSeek-V4.1 bit-exact 3-way decode/verify split (`VRAM -> RAM -> Cold NVMe`) with non-blocking `io_uring` pre-submission and arrival-order per-expert BCS/repack pipelining (`0\|1`, default `1`, fail-closed) |
| `XE_DSV41_PREFILL_STREAM` | DeepSeek-V4.1 prefill cold tail-streaming: `1` (default) streams cold prefill misses through probation slots without evicting hot decode experts (zero-Belady); `0` disables |
| `XE_DSV41_CPU_COLD` | DeepSeek-V4.1 portable self-tuning AVX2 CPU-in-RAM EXL3 offload (`0..8`, default `0` = off): max RAM-resident experts per layer run on CPU in parallel with GPU/PCIe |
| `XE_DSV41_HOST_S0_SHARE` | DeepSeek-V4.1 partial 2-stage `--pp 2` host RAM split (`0.1..0.9`, default `0.54`): fraction of `--moe-host-gb` assigned to Stage 0 (higher routing entropy) to reduce total NVMe cold reads at zero extra RAM |
| `XE_EMBED_HOST` | DeepSeek-V4.1 & GLM-5.3 BF16 `embed_tokens` / `embed.weight` mmap host-gather (`1` default on MoE offload, `0` forces VRAM): reclaims `~1.21–1.26 GiB` VRAM (`+159` GLM / `+118` DeepSeek Stage-0 expert slots) with zero extra host RAM and bit-exact `ndiff = 0` output. Muse Glimmer 1.5: opt-in (default `0`); `1` keeps a BF16 `embed_tokens` table (EXL3 / BF16 checkpoints) in pinned host RAM, which frees `2.50 GiB` VRAM and uses the same amount of host RAM; packed INT4 tables stay in VRAM |
| `XE_QWEN4_PREFILL_STREAM` | Qwen4 / Qwen3.8-Flash-Next `180B` zero-Belady prefill tail-streaming (`1` default, `0` legacy LRU): streams prefill misses through probation slots without evicting hot decode experts |
| `XE_DSV41_TS_CALL` | DeepSeek-V4.1 profiling: `1` with `XE_SERVE_TS_PROFILE=1` prints GPU busy time, idle gaps and host prologue for each stage call |
| `XE_SERVE_TS_MBU_GBPS` | With `XE_SERVE_TS_PROFILE=1`, set a positive reference bandwidth in decimal GB/s (`0` default, off). Prints [single-row projection weight bandwidth](EXL3-CONVERSION-GUIDE.md#projection-bandwidth), not hardware traffic counters. |
| `XE_MG_XMX_VERIFY_ATTN` | Muse Glimmer 1.5 decode and DFlash-2 verify attention (`M = 1..16`): `1` (default) uses the XMX split-KV kernels `mg_gqa_splitkv_xmx_d128` (BF16 KV) and `mg_gqa_splitkv_q4_xmx_{,r16_}d128` (INT4 global KV), `0` falls back to the scalar `mg_gqa_splitkv_s1_bf16_m4_d128` kernels |
| `XE_MUSE_VIS_XMX_ATTN` | Muse Glimmer 1.5 vision attention: `1` (default) uses the XMX kernel `mg_vis_attn_xmx_d96_bf16`, `0` falls back to the scalar `mg_vis_attn_bf16` |
| `XE_MUSE_SPEC_POLICY` | Muse Glimmer 1.5 single-slot DFlash-2 drafting: `1` (default) copies up to 15 drafts from the context when the output repeats it, and verifies only the DFlash-2 drafts that pay for their rows. `0` always drafts and verifies `--dflash-k` tokens. |
| `XE_MG_XMX_DRAFT_ATTN` | Muse Glimmer 1.5 DFlash-2 drafter attention over the draft block (`B <= 16`): `1` (default) uses the XMX kernel `mg_dflash_bidir_attn_xmx_d128`, `0` falls back to the scalar `mg_dflash_bidir_attn_slm_s1_d128` |
| `XE_MG_Q4_T16` | Muse Glimmer 1.5 INT4 (`fractional_q4`) projections of the target and the DFlash-2 drafter with one request slot: by default the weights are rebuilt at load into 16-row tiles that keep the scales next to each weight group (no extra VRAM after load) and read by the `mg_q4_t16s_*` kernels, bit-identical to the row-major kernels. `0` keeps the row-major layout. Multi-slot serving stays row-major by default; `1` selects the tiles there too, and a greedy request then gets the same text alone and next to others (use adaptive drafts: more than 16 joint rows read the weights twice). `XE_MG_XMX_SPLITK=1`, `XE_MG_XMX_BF16=1`, `XE_MG_BF16_ACT=1` and kernel packs without these kernels stay row-major |
| `XE_MG_NO_PARKING` | Muse Glimmer 1.5 `serve` with one request slot on one GPU keeps the KV rows of a displaced conversation: rows the next request overwrites are copied to host RAM first and copied back when the conversation returns (BF16 KV `13` KiB per overwritten token, inside `--prefix-cache-mb`, least recently used first). `1` disables this; any other request then ends the cached conversation |
| `XE_MG_TS_DRAFT` | With `XE_SERVE_TS_PROFILE=1`, `1` also prints the per-kernel `[TS-PROFILE ...]` table of the Muse Glimmer 1.5 DFlash-2 drafter (`draft_propose`, `draft_ingest`) |
| `XE_SERVE_TS_GAPS` | `1` with `XE_SERVE_TS_PROFILE=1`: after the per-kernel table, print inter-kernel GPU gaps under `50 ms` as `prev -> next` pairs. Default off |
| `XE_MOE_HOST_META` | DeepSeek-V4.1 MoE: default on. Router token/expert metadata stays in host USM and the matching H2D copies are skipped; `0` restores the device copies |
| `XE_HC_BATCH` | DeepSeek-V4.1 hyper-connections: default on. Runs bit-exact `dsv41_hc_mix_split_p1_b8` in `8`-row chunks at `G = 32` for `Sq = 1..16`; `0` rolls back to the per-token split |
| `XE_BF16_SM8` | DeepSeek-V4.1 BF16 linear: experimental opt-in (`1`) for BF16 output, `M = 1..16`, `N <= 512`, `K` divisible by `4` when `dsv41_bf16_linear_sm8` is present. Default off because its reduction order is not bit-identical to the stock kernel; FP32 output always stays on the stock path |
| `XE_HC_G32` | Qwen4 INT8 group-32 Hyper-Connections (`1` default; set `0` on native Arc B580 to recover `~5%` MTP-K2 decode speed while keeping `ndiff = 0`) |
| `XE_GDN_SSTATE` | `fp32` (default) or `bf16`: GDN recurrent state stored as BF16 with the recurrence still FP32 (opt-in: state rounded to BF16 at every store; any other value fails closed). Qwen4 `60 → 30 MiB/slot`; Qwen3.5/3.8 hybrids too (`Qwen3.8-27B`: `144 → 72 MiB` resident, `-151 MB` state traffic/tok, `0-ULP` fused core). Use for high concurrency (`C=8..32`) on `24–32 GB` cards; keep `fp32` on native B580 single-stream |
| `XE_KV_ZEROCOPY_PREFIX` | Qwen4 multi-slot serving (`0\|1`, default `0`): `1` enables zero-copy shared-prefix `kv_block_table` deduplication across concurrent slots (`9.45×` lower KV VRAM / `-89.4%` and `-18.1%` TTFT at `C=8` `~4K` shared prefix on `1× B70`, `8/8` serial and `8/8` concurrent exact). Requires single-rank INT8 KV Qwen4 without `--dflash` (and without `--mtp-k > 0` when `--max-concurrent > 1`); `0` rolls back cleanly |
| `XE_MUSE_KV_ZEROCOPY` | Muse Glimmer 1.5 multi-slot serving (`0\|1`, default `0`): `1` enables zero-copy shared-prefix paged global KV deduplication across concurrent slots (`-35.5%` KV VRAM, `-42.5%` TTFT, `1.44×` aggregate throughput at `C=8` `3.9K` shared prefix on `1× B70`, `8/8` serial exact). Requires single-GPU full-model BF16 KV `D=128` without `--dflash`; `0` rolls back cleanly. Tuning overrides: `XE_MUSE_KV_ZEROCOPY_CACHE_BLOCKS` (`16..4096`, default `256`) and `XE_MUSE_KV_ZEROCOPY_SWA_SNAPS` (`1..64`, default `8`) |
| `XE_QSA_INDEX` | Qwen4 sparse-attention indexer format: `bf16` (default) or `crht2b` (`34 B/group`, `7.53×` smaller index: `2.50 GiB → 340 MiB` at `4M`, `20/20` NIAH @ `131K`). Use for `256K–4M` single-card contexts; `bf16` is the rollback |
| `XE_DFLASH_L2_HEAD`, `XE_MUSE_DFLASH_L2_HEAD` | Opt-in L2-resident `INT4 g128` shortlist draft head (`0\|1`, default `0`) for Qwen4 (`17 MiB`) and Muse Glimmer 1.5 (`20.7 MiB`). Enable only when paired with a corpus-frequency vocabulary map (`>= 92%` hit); `0` rolls back cleanly |
| `XE_GLM5_MLA_VNNI` | GLM-5.3-Flash absorbed-MLA (`0\|1`, default `1`): packs `kv_b` into VNNI layout at load (`+0 B` VRAM, `1.59–1.80×` cold-HBM kernel win at `M=12..16`, `ndiff = 0`; E2E remains NVMe-bound on `1× B70` offload); `0` keeps the prior layout |
| `XE_DUMP_EATS64` | Opt-in Engine-as-Teacher (`--dump-eats64`) trace path for capturing quantized target hidden states + top-64 logits to fine-tune speculative drafters (`tools/train_glimpse_eats64.py`, `tools/train_muse_dflash_eats64.py`); default off |
| `XE_SERVE_RESIDENCY_KEY` | Enable [local model residency](#local-model-residency) for batched single-device Qwen4 serving |
| `XE_API_KEY`, `XE_SERVE_API_KEY`; `XE_NO_UPDATE_CHECK`, `XE_SERVE_NO_UPDATE_CHECK`; `XE_COMPACT_THRESHOLD` | Auth key when `--api-key` is absent (`XE_API_KEY` wins); opt out of update checks (`DO_NOT_TRACK`, `CI` too); soft compaction threshold (`--compact-threshold`) |
| `XE_VRAM_RESERVE_MB`, `XE_VRAM_CAP_GIB`, `XE_MOE_CACHE_SLOTS`, `XE_MOE_CACHE_POLICY`, `XE_MOE_HOST_GB`, `XE_NGRAM_RESIDENCY`, `XE_NGRAM_CACHE_MB` | Alternatives to the matching flags (prefer the flags) |
| `XE_HOST_PIN_HEADROOM_MB` | Opt-in `HostPinBudget` `MemAvailable` headroom floor in MiB (`0..65536`, default `4096` = `4 GiB`; invalid/negative values warn and fall back to `4096`). Lowering below `4096` prints a startup warning because `zeMemAllocHost` pinned DMA memory cannot be swapped by Linux and low headroom risks host OOM or freeze |
| `XE_MOE_UNION` | Qwen4 routed-expert offload, on by default with `--moe-cache-slots`: VRAM and pinned RAM hold different experts instead of two copies of the same ones. VRAM slots and the `--moe-host-gb` tier are filled at startup, and background reads refill RAM slots that VRAM makes redundant. `0` restores the cold, inclusive tiers. Single-GPU only; off with `--moe-kv-lend 1`, `--moe-cpu-cold`, and the `per-layer` / `rrip` policies |
| `XE_MOE_IO_MODE` | Qwen4 3-tier expert reads: unset keeps Direct aligned-slot reads when the filesystem `O_DIRECT` heap probe succeeds. If `zeMemAllocHost` refuses `O_DIRECT` with `EFAULT`, runtime falls back to a buffered read into the aligned slot. Bounce runs only with `XE_MOE_IO_MODE=bounce`, `XE_MOE_BOUNCE_STAGE=1`, or an unaligned destination. `direct` forces the Direct slot path, `bounce` forces anonymous staging, `buffered` forces page-cache preads |
| `XE_MOE_HOST_LRU` | Qwen4 Tier-2 exclusive victims: default off uses full-scan LFU. `1` restores LRU exclusive eviction |
| `XE_XEP3_PREFETCH` | Qwen4 `XEP3` NVMe restore: default on prefetches the next 16 MiB chunk on a helper thread. `0` reads each chunk serially |
| `XE_MOE_CPU_COLD` | `0` off, `1` safe, `fast`: hybrid CPU+GPU cold experts (outside `ndiff = 0`; **never enabled by default**, opt-in via `--moe-cpu-cold on` or `XE_MOE_CPU_COLD=1` after `xe-serve doctor`). `auto`, `on`, `off` are resolved by the hardware policy before the engine starts |
| `XE_NC_MTP_CONF` | Mistral 5 / NemoChonk base confidence threshold for sampled top-k MTP (`0.0..1.0`, default `0.50` with 3-tier offload, `0.0` on fully resident models). The peak proposal probability gates the current draft. The sampled token's probability can stop subsequent drafts. Set to `0` to disable both gates. |
| `XE_NC_MTP_SHARED_CONF` | NemoChonk shared decode steps with `--max-concurrent >= 2` and `--mtp-k > 0`. The minimum peak proposal probability for a sampled draft defaults to `0.5`. A value above `1` disables shared drafts, including greedy ones. |
| `XE_NC_SHARED_MIN_P=1` | Experimental NemoChonk shared steps (one GPU or `--tp 2`) with Min-P and unlimited top-k. Read back complete target rows when the compact head cannot certify the cutoff. Skip uncertified drafts. |
| `XE_NC_TOOL_GRAMMAR=0` | Disable the default NemoChonk / Mistral 5 tool grammar. The parser guard stays active. When enabled, the grammar constrains native tool calls to a declared name, `[ARGS]` and one JSON object. Uses the structured-output schema subset where supported, otherwise only JSON object syntax for that function. Omitting `additionalProperties` allows extra fields. Set it to `false` on each object that should reject them. Closed records with up to four fields allow arbitrary field order. Other records use the existing sorted grammar. String patterns, formats, length, numeric and array bounds are left to the caller. Validate the original schema and values before execution. MTP remains active for eligible requests. Target verification filters candidates after each accepted draft and recertifies the cutoff. Uncertain rows use full logits. After a tool marker the request leaves shared steps. A follow-up can reuse a prompt checkpoint. Tool requests bypass DFlash. Token limits and aborts can still interrupt calls. |
| `XE_NC_STEP_STATS=1` | Log NemoChonk shared step, draft and full target row counts per completed request. |
| `XE_NC_HEAD_I8=1` | NemoChonk EXL3 (one GPU or `--tp 2`): convert the output head to INT8 at load instead of running it as stored (EXL3) |
| `XE_NC_DFLASH_BF16` | Set to `1` to keep the Nano DFlash2 layer projections in BF16. By default the server packs these weights for W8A8 on load. Requires a BF16 source when enabled. |
| `XE_NC_DFLASH_TREE` | Set to `1` for experimental best-first tree verification. Up to 8 alternatives for the first token and 4 per deeper node, subject to a total budget of `--draft-k` nodes (use `15` for a 16-row batch). The target samples once at each visited node. Unvisited rows are discarded. |
| `XE_NC_DFLASH_MIN_CONF` | Minimum cumulative probability on the selector's top-32 candidates, in `[0,1]`. Defaults to `0.20` for a chain and `0.01` for a tree. Uses the sampling temperature, or 1 for greedy. The first suggestion is retained by default. |
| `XE_NC_DFLASH_SKIP_ROOT` | Set to `1` to take one serial step when even the best first tree candidate misses the confidence threshold. |
| `XE_NC_DFLASH_SHORT_BACKOFF` | Default on (`0` disables). Retries the sampled Nano chain after 2 to 4 serial tokens following five consecutive rounds with no accepted proposals (`0` restores 4 to 32 tokens). Greedy, trees, built-in MTP and other models keep their existing policy. |
| `XE_NC_DFLASH_SAMPLE` | Default on (`0` disables). Sampled chain with the selector's conditional proposal distribution and exact target rejection sampling. The confidence check runs before each subsequent draw. Greedy and tree decoding are unaffected. |
| `XE_NC_DFLASH_Q4_SPLIT` | Default `2` (`0` disables, `1` forces 4 splits). `1` uses four K partitions for narrow W4A8 projections with up to 16 rows; `2` selects four or eight partitions by shape and kernel availability. |
| `XE_NC_DFLASH_Q4_T16` | Default on (`0` disables). Repacks INT4 projections on load in tiles of 16 output rows with automatic fallback to row-major INT4 if the T16 kernel is unavailable. |
| `XE_NC_DFLASH_KV_I8` | Default on (`0` disables). INT8 draft KV storage; target KV precision is unchanged. Falls back to BF16 if the INT8 kernels are missing. |
| `XE_NC_DFLASH_FC_GEMV` | Default on (`0` disables). BF16 GEMV on small context and selector input projections when both kernels are available. |
| `XE_NC_DFLASH_MAX_SPLITS` | Maximum attention partitions for the draft, 1–128 (default `32`). Lower values reduce temporary VRAM. |
| `XE_NC_DFLASH_PAIR8` | Default on (`0` disables). Paired-column FP8 GEMV in eligible 5–8-row Nano verification steps when `nemochonk_ops_decode128` provides the kernel. |
| `XE_NC_DFLASH_WIDE` | Default on (`0` disables). Groups EXL3 expert accesses across a verification batch of up to 8 or 16 rows. |
| `XE_NC_DFLASH_FUSED` | Default on (`0` disables). Processes GDP convolution and recurrence in two GPU launches per layer when rebuilt Nano kernels are present. |
| `XE_NC_DFLASH_REPLAY` | Default on (`0` disables). Records the fixed prediction block in up to eight Level Zero command lists per sidecar. Timestamp profiling, `XE_NO_GRAPH` and `XE_DFLASH_NO_GRAPH` disable replay. |
| `XE_LFM3_M16_FAST` | Default on (`0` restores the 128-column x 64-thread PLE BF16 XMX kernel). LFM3 target and DFlash-2 drafter `M <= 16` linears use the 64-column x 128-thread `qwen4_bf16_gemm_xmx_fast` tile (2x active work-groups/threads, same k-ascending DPAS order, M-invariant across `M = 1..16`) |
| `XE_LFM3_PEN_TOPK` | Opt-in (`1`): for penalized `top_k <= 64` sampling, read the GPU top-64 row and use `Sampler::sample_penalized_topk` / `verify_penalized_topk` (fallback to one full row when the list cannot certify). Default off: Slot #7B measured `152.0` tok/s ON vs `154.1` tok/s full-row OFF on `LFM3-1.7B + DFlash2` (`T=0.1, top_p=0.95, top_k=50, repetition_penalty=1.1`) because penalized candidate certification frequently fell back |
| `XE_LFM3_NO_MASS_GRAPH` | `1` keeps the top-K graph plus a separate mass kernel pass and sync for LFM3 GPU nucleus sampling. Default: one recorded list per verify row count holds forward + top-K + softmax-mass + pinned D2H, so `read_top64_and_mass_batch` returns without another launch or host sync |
| `XE_SPEC_BACKOFF_LEGACY` | `1` restores the fixed 12%/25% acceptance adaptive backoff for LFM3-1.7B DFlash-2 and NemotronH/Cascade-3 DFlash. Default uses the measured break-even policy (`0.35` accepted drafts/round for `K >= 4`), preventing low-but-profitable drafters (>~10% per-draft acceptance) from staying cooled down |
| `XE_NO_RAM_PREFAULT` | `1` keeps the historical `mmap-fast` demand-paged Qwen4 PLE table when `mlock` is refused by `RLIMIT_MEMLOCK` (old default). Default: if `MemAvailable` fits the table + 4 GiB (auto/ram residency) and `mlock` is unavailable, prefault the mapping into page cache (`residency=ram-prefault`, avoids the ~35–40 tok/s demand-fault penalty). `XE_FORCE_RAM_PREFAULT=1` still forces prefault where memory fit was not auto-confirmed |
| `XE_NC_DFLASH_APPEND` | Default on (`0` disables). Uses immediate command-list append when the loader exports `zeCommandListImmediateAppendCommandListsWithParameters`, falling back automatically to regular replay otherwise (setting `=1` explicitly fails closed if unavailable). |
| `XE_NC_DFLASH_FUSED_HEAD` | Default on (`0` disables). Shared exact top-K kernels with selective repair and direct pinned output for the draft selector's 32 candidates. |
| `XE_NC_DFLASH_HEAD_CHECK` | Diagnostic for the fast head. Repeat the original selection and compare all 32 token IDs and score bits per row. Exclude from timing runs. |
| `XE_NC_DFLASH_FUSED_PROJ` | Default on (`0` disables). Bit-exact 4 bpw EXL3 output projection for 1–8 rows combining input rotation and split sums (used for both draft and target verify when `qwen4_exl3_decode128` provides the kernel). |
| `XE_NC_DFLASH_PROJ_CHECK` | Diagnostic for the fused projection. Compare every output bit with the original matrix product. Exclude from timing runs. |
| `XE_NC_DFLASH_FAST_VERIFY` | Default on (`0` disables). Mask-free causal chains with fused GDP; forks use device-resident masks and reuse dense DSA indices below the sparse cutoff. |
| `XE_NC_DFLASH_TIGHT_GATHER` | Default on (`0` disables). Certified 5.5-logit window for multi-row DFlash target verification when Min-P and temperature allow (automatic fallback to 8 logits on overflow). |
| `XE_NCV_SCALAR_ATTN=1` | NemoChonk Pixtral vision diagnostic rollback: use the legacy scalar `head_dim=128` attention kernel instead of the default single-launch Xe2 XMX FlashAttention for AB/BA measurement or rollback |
| `XE_NC_MOE_I8_XMX` | NemoChonk MXFP4 prefill opt-in: `1` selects the exact `2*E2M1` signed-int8 XMX MoE path (per-32 activation quantization; `0` keeps BF16 XMX) |
| `XE_NC_GRAPH_REPLAY` | NemoChonk single-slot resident decode/verify and MTP step Level-Zero command-list replay (default `1`; `0` disables replay) |
| `XE_NC_NO_M16_KERNELS` | NemoChonk diagnostic rollback: `1` disables the `M=5..16` single-pass weight-sharing GEMV and MoE grouper kernels (keeps 4-row chunks) |
| `XE_NC_WIDE_MAX` | Upper bound on NemoChonk wide-prefill rows per expert sweep (default 32768, range 2048–65536). EXL3 stores the expert outputs in router order using existing scratch space. The resulting limit is rounded down to whole 2048-row strips, typically 16384 rows for Nano 95B. Longer prompts use multiple sweeps. Set `XE_NC_NO_WIDE_PREFILL=1` for ordinary prefill. |
| `XE_NC_NO_ASYNC_STRIPE` | NemoChonk 3-tier diagnostic rollback: `1` disables event-chained async BCS/CCS stripe ping-pong (keeps per-stripe host sync) |
| `XE_NC_WIDE_PREFILL` | NemoChonk 3-tier: `1` runs the 1-sweep wide prefill (prompts over 2,048 tokens) where it is off by default: EXL3 on one GPU with every routed expert loaded in VRAM. Outside EXL3 the sweep adds experts with float atomics, so its bits vary from run to run; EXL3 on one GPU reduces in router order. EXL3 on `--tp 2` has no sweep and always uses the exact chunked prefill. With several slots, the scratch frozen at load holds at least one 2,048-row strip whenever the sweep is enabled. `XE_NC_NO_WIDE_PREFILL=1` never runs it |
| `XE_NC_TP_RELAY_UNFUSED` | NemoChonk `--tp 2` with `XE_TP_NO_P2P=1`: `1` runs the host relay through the separate reduce kernels again. By default the relay runs the fused P2P kernels in two phases around the host copy, so decode steps (`<= 32` rows) give the same bits with and without P2P |
| `XE_NC_NO_TOPK_WIDEN` | NemoChonk shared steps: `1` reads the full logits row whenever fewer than `top_k` tokens are within 8 of the best one, instead of gathering a wider window on the GPU first |
| `XE_NC_KV_POOL_TOKENS` | NemoChonk with `--max-concurrent >= 2`: size in tokens of the KV memory the slots share (default: `--max-seq` plus 32K for every further slot); pages are mapped as they fill |
| `XE_NC_SHARED_PREFIX` | NemoChonk with `--max-concurrent >= 2` and the prefix cache on (default `1`): a request whose prompt begins like a checkpoint of another slot copies that slot's KV rows on the GPU instead of computing them, and waits while another request is computing the same system prefix; `0` keeps every slot to its own prefixes |
| `XE_NC_SLOTS_PER_ROW` | NemoChonk with `--max-concurrent >= 2`, diagnostic: `1` runs GDP/DSA of a shared step slot by slot with the serial kernels instead of the `*_slots` kernels (also lets several slots load with a kernel pack that lacks them) |
| `XE_NC_NO_PAIR_GDP` | Set to `1` to run the GDP convolution and recurrence separately for each slot during two-slot speculative verification. The paired kernels keep independent rollback states. |
| `XE_NC_NO_PAIR_DSA` | Set to `1` to run DSA separately per slot when verifying drafts. Steps without drafts can still batch slots. |
| `XE_NC_NO_IDX_REUSE` | Set to `1` to disable reuse of FP8 index keys across adjacent queries. This also disables the associated parallel radix and shared draft paths. |
| `XE_NC_NO_DECODE_RADIX` | Set to `1` to disable the 32-group DSA top-k selection for up to four decode rows above 4,096 positions on `bmg_g31`. This also disables grouped query scoring and shared draft DSA above eight times the indexer's top-k. |
| `XE_NC_NO_FP8_FULL` | Set to `1` to disable the specialized full-tile FP8 projections for one to four decode rows. |
| `XE_NC_NO_X3_SMALL` | Set to `1` to use the general EXL3 expert kernels for small decode batches on `bmg_g31`. The specialized kernels handle three-bit expert projections with dimensions 768 and 4,096. |
| `XE_NC_TP_NO_SLOT_MTP` | NemoChonk `--tp 2` with `--max-concurrent >= 2`: `1` turns off the batched MTP draft of shared steps |
| `XE_NC_FREQ_DECAY` | NemoChonk tiered experts halve their VRAM admission scores every `65536` weighted decode/verify uses per pool by default. Each unique expert in a layer counts once per wave (three for non-EXL3 MTP). Decimal `0` disables aging. Range `0..4294967295`. Saved hot-profile counts do not decay. Very small intervals repeatedly scan the entire pool. At `1`, new scores stay at zero and cannot trigger promotion. |
| `XE_NC_PROFILE_STEPS` | Initial weight of a loaded NemoChonk EXL3 hot profile in equivalent decode steps (default `2000`). With `0`, cap each initial score at 12. |
| `XE_NC_EXL3_PACK_CACHE_DIR` | NemoChonk EXL3 pack-cache root. Must be a disk directory; tmpfs/ramfs/`/dev/shm` fail closed. Default: `~/.cache/xe-serve/exl3-packed`, or a directory beside the checkpoint when that path is RAM-backed |
| `XE_NC_EXL3_PACK_CACHE_GB` | NemoChonk EXL3 pack-cache cap in GiB (`0..4096`, default `64`). `0` disables persistence. Oldest records are removed at load when the root exceeds the cap |
| `XE_NC_STEP_PROF=1` | NemoChonk: one stderr line per decode step with wall time, experts read from RAM and transfer wait |
| `XE_NC_NO_BLOCKMAX_TOPK`, `XE_NC_NO_DECODE_BM_TOPK` | NemoChonk diagnostic rollback: `1` disables the exact 2-stage block-max radix top-K on long-context prefill (`seq_len > 8 * topk`) or replay-safe `128-GRF` decode (`nc_dsa_topk_blockmax{,_dec}`) |
| `XE_NC_NO_FP8_ATTN_V2`, `XE_NC_NO_TP_IDX_SHARD` | NemoChonk diagnostic rollback: `1` disables the `> 80K` direct-FP8 8-SG MQA prefill kernel (`nc_dsa_mqa_attn_fp8_xmx_prefill_v2`) or `50/50` `--tp 2` indexer sharding above `seq_len > 8 * topk` |
| `XE_NC_NO_CHUNK6144`, `XE_NC_NO_WY_L2_SLICE` | NemoChonk diagnostic rollback: `1` caps resident prefill chunks at `4096` instead of `6144` or disables `512`-row L2 slicing in GDP WY prefill |
| `XE_NC_NO_X3_RAW_PRE`, `XE_NC_SYNC_BCS_DECODE` | NemoChonk EXL3 / 3-tier diagnostic rollback: `1` reverts EXL3 MoE prefill from `exl3_mul1_moe_pre_raw_t256_b*` (`nc_exl3_expert_rot_f16_asum`) to `k_x3_pre`, or restores per-wave host `sync()` instead of event-chained `finish_decode_waves` |
| `XE_NC_EXACT_MTP_DRAFT`, `XE_NC_MINP_MARGIN` | NemoChonk speculative diagnostics: `XE_NC_EXACT_MTP_DRAFT=1` reads full MTP draft logits instead of skipping full-vocab D2H; `XE_NC_MINP_MARGIN` overrides the compact Min-P gather margin (default `6.0`) |
| `XE_NC_NO_I8_DENSE_PRE`, `XE_NC_X3_I8_PRE` | NemoChonk `367 TOPS` `s8×s8` (`g128`) XMX prefill controls: `XE_NC_NO_I8_DENSE_PRE=1` reverts FP8 dense & hoisted `moe.up_proj` prefill (`M >= 128`) back to BF16 XMX; `XE_NC_X3_I8_PRE=1` opts resident EXL3 MoE `w1` prefill into `nc_exl3_expert_rot_i8_g128` (default `0` keeps lossless `raw_t256`) |
| `XE_DFLASH_BATCH_PROPOSE`, `XE_MTP_BATCH_DRAFT` | Batched multi-slot drafting (default on) |
| `XE_NO_TP2_SWARM`, `XE_EXPERIMENTAL_TP2_SWARM` | Resident Qwen4 `--dflash` with `--tp 2` and `--max-concurrent 2..16` is enabled by default (`XE_NO_TP2_SWARM=1` or `XE_EXPERIMENTAL_TP2_SWARM=0` disables it; not with expert caching or `--loop`). Draft rows share the decode batch with the busy slots |
| `XE_GLM5_PP_HOST_BOUNCE` | `1`: force pinned-host relay for GLM-5.3 `--pp 2` small-row activation handoffs instead of direct P2P copy (diagnostic rollback) |
| `XE_DFLASH_COMMIT_TO_STOP` | `1` (default): a batched Qwen4 DFlash round commits state only up to the token that ends the request, so the live slot is reusable next turn. `0` commits the whole accepted span |
| `XE_ENABLE_ADAPTIVE_SWARM_M32` | `0` (default): preserves baseline EXL3 `exl3_exact16` (`M <= 16` / `C <= 8`) and uniform/deficit row planning. Set `1` to opt into confidence-weighted unequal-row allocation (`conf_rows`) for `C >= 2` and `min(engine_max_decode_batch, 32)` verify row budgets (`32` on 32 GiB B70, `16` on 12–16 GiB B580) |
| `XE_DISABLE_DENSE_BATCH_INFLIGHT` | `0` (default): keeps active multi-slot decode requests in the dense batch under transient HTTP callback jitter instead of dropping them at `in_flight >= 2`. Set `1` to restore the legacy `in_flight < 2` decode gate |
| `XE_ENABLE_ADAPTIVE_INTERLEAVE` | `0` (default): keeps the static decode-round interleave counter. Set `1` to opt into step-time-budgeted adaptive prefill chunk sizing and bounded debt deferral (`T* = overhead + max(8 ms, decode_step_ms)`) |
| `XE_PERF_MTP_CACHE_ONLY` | Qwen4, `0` (default) or `1`. For large text prompt chunks with resident experts on one GPU, populate MTP KV and index state and skip unused attention and expert outputs. Drafting still runs the full layer. |
| `XE_PERF_PLE_HINT` | Qwen4, `0` (default) or `1`. On one GPU, let the multi-slot scheduler overlap next-chunk n-gram reads with unsliced prefill for a sole active text request with resident experts. Reuse requires matching token IDs and up to two preceding tokens. Can be used with or without MTP. |
| `XE_MTP_ADAPTIVE_K` | Targets tail latency between streamed chunks on single-GPU Qwen4 serving with `--mtp-k 3` and multiple slots. Set `1` to cap K at 2 only when exactly two decoding requests both draft and both original verification spans stay within dense attention. If either reaches the model's first sparse position, the usual limits apply to both. Throughput depends on the workload. Defaults to off. Accepts `0/1`, `true/false`, `yes/no` or `on/off`. |
| `XE_MTP_DEPTH_GATE` | Qwen4 single-slot MTP: `1` picks the draft depth token by token, with `--mtp-k` as the limit (use `7`). Drafting stops when the drafts made so far are together less than about 31 % likely to be accepted, judged by the probability the drafter gave each one and by how such drafts did earlier in the request. Structured output keeps the fixed depth. Default off |
| `XE_ADAPTIVE_K_U`, `XE_DF_KV_INT8`, `XE_DFLASH_DEFER_CTX`, `XE_STRUCTURED_SPEC`, `XE_NO_STRUCTURED_SPEC` | Opt-in Adaptive-K; INT8 drafter KV ring; deferred-context drafting; exact jump-forward over grammar-forced runs |
| `XE_GEMMA4_PREFIX_CACHE`, `XE_G4DF_BATCH_VERIFY` | Gemma-4 Tier-2 cache; batched verify (`1` only; outside `ndiff = 0`) |
| `XE_KROQ_NO_FUSE`, `XE_KROQ_NO_VERIFY_XMX`, `XE_KROQ_PREFILL_FP16`, `XE_KROQ_LORA_NO_DOUBLE` *(legacy aliases: `XE_XEFITQ_NO_FUSE`, `XE_XEFITQ_NO_VERIFY_XMX`, `XE_XEFITQ_PREFILL_FP16`, `XE_XEFITQ_LORA_NO_DOUBLE`)* | KroQ (`KRQ1`/`KRZ1` & legacy `XEV4`/`XEZ4`) diagnostic rollbacks (all off by default): `1` disables fused decode projections (`gate/up`, `Q/K/V`), disables `M=2..16` INT8 XMX verify, forces exact FP16 prefill fallback, or disables rotated LoRA output double-fusion |
| `XE_SERVE_MODEL`, `XE_SERVE_ADDONS`, `XE_VISION_MAX_PIXELS` | Agent fallback model; add-on root; vision pixel cap (`65536..16777216`) |

Other `XE_*` variables are A/B, rollback or diagnostics controls and can change with kernel work; use them only when a bug report asks.
