# xe-serve CLI & Environment Reference

This reference covers the user-facing `xe-serve` command line. Values and defaults are compiled into the native binary; when a model imposes a narrower limit than the parser, the narrower limit wins and unsupported combinations fail closed.

## Commands

| Command | Purpose |
|---|---|
| `xe-serve --help` / `-h` | Print the built-in usage text. |
| `xe-serve --version` / `-V` | Print the version. |
| `xe-serve --list-devices` | List visible Level-Zero GPUs. |
| `xe-serve inspect <model_dir> [--verify-sha256] [--json]` | Audit a checkpoint; optionally verify bundled SHA-256 metadata or emit JSON. |
| `xe-serve repl --model <dir>` | Interactive terminal chat (`--repl` is the flag form). |
| `xe-serve [serve] --model <dir>` | Run one generation or start the HTTP server. `serve` and `--serve` are equivalent. |
| `xe-serve agent <harness>` / `xe-serve launch <harness>` | Start or reuse a server and configure a coding harness. Useful options include `--model`, `--host`, `--port`, `--max-seq`, `--tp`, `--devices`, `--device`, `--max-concurrent`, `--api-key`, `--idle-exit`, `--keep`, `--sync`, `--dry-run`, `--list`, and harness arguments after `--`. |
| `xe-serve env <harness\|openai>` | Print environment variables for a harness or an OpenAI-compatible client. |
| `xe-serve stop [--port 8000] [--all]` | Stop a server managed by `xe-serve agent`; `--all` stops every managed server. |
| `xe-serve addon list\|path\|install\|remove <loop\|dflash>` | Manage optional add-ons. Install/remove accept `--model <dir>` and loop accepts `--depth 2\|3`. |

## Configuration input

`--config <file.json>` reads one JSON object before the explicit command line. Keys map to long option names (`snake_case` is normalized to kebab-case); unknown keys, wrong JSON types, and duplicate logical options fail closed. Explicit command-line options win over the same option group in the file. The config mechanism covers the typed options implemented by `src/cli_config.hpp`; it is not a second complete CLI language.

## Model, devices, and topology

| Option | Values / default | Notes |
|---|---|---|
| `--model <dir>` | required for inference | Checkpoint directory; architecture is detected fail-closed. |
| `--kernels <dir>` | auto-discovered | Override the kernel-pack directory. |
| `--device <id>` | default `0` | Single visible GPU index. |
| `--devices <csv\|all>` | default depends on topology | GPU list for `--tp`/`--pp`. `all` alone means `--pp auto`. |
| `--tp <N>` | default `1` | Tensor parallelism. Supported on Qwen4 MoE and Qwen3.5/3.8 hybrid; Qwen3 hybrid currently supports exactly `2`. The device count must match. |
| `--tp-collective-dtype <bf16\|int8>` | default `bf16` | Qwen4 MoE `--tp 2` opt-in INT8 + FP32-scale collectives for prefill (`M > 32` rows, `~1.94×` fewer wire bytes; `M <= 32` decode/verify stays exact BF16). Env: `XE_TP_PREFILL_INT8=1`. |
| `--tp-ratio <A:B\|auto>` | default `1:1` | Qwen4 MoE `--tp 2` split-dimension share planner (128-aligned); homogeneous `1:1` remains default. |
| `--pp <N\|auto>` | default `1` | Qwen4 MoE pipeline parallelism, `1..8`; mutually exclusive with `--tp > 1`, `--loop`, `--dflash`, and `--mtp-k > 0`. `auto` chooses a resident or cache-assisted topology from real VRAM. |
| `--pp-split <a[,b..]>` | balanced by resident bytes | First layer of stages `1..N-1`; requires explicit `--pp N` with `N >= 2`. |
| `--max-seq <tokens>` | default `32768` | Maximum context allocated for the run; must be positive. Qwen4 checkpoints can support up to `1,048,576` when memory fits (including `1×` 32 GB GPU with `--kv-quant k8v4`). |
| `--prefill-chunk <N>` | `0` = auto | Parser accepts `0..8192`; values above `128` are limited to Qwen4 MoE and Qwen3.5/3.8 hybrid, with model-specific implementation caps. |
| `--force-spirv` | off | Force the portable SPIR-V JIT path instead of an architecture-specific AOT pack. |
| `--vision [file_or_dir]` / `--no-vision` | auto-discover | Enable or disable the Qwen4 vision tower. Bare `--vision` auto-discovers a sidecar or embedded vision weights inside `--model`; the two switches are mutually exclusive. |
| `--vision-residency <vram\|ram>` | default `vram` | Keep Qwen4 `851.8 MiB` ViT weights in VRAM (`vram`) or in host RAM streamed through a `58.5 MiB` VRAM arena per image (`ram`). Env: `XE_VISION_RESIDENCY`. |
| `--image <path>` | repeatable | Add an image to CLI `--chat` input. |
| `--lora <adapter_dir>` | off | Runtime FP32 PEFT LoRA for Qwen4 MoE; single GPU only. |
| `--lora-scale <float>` | default `1.0` | Finite multiplier for `lora_alpha / r`; malformed or non-finite values fail closed. |
| `--loop [dir]` / `--loop-adapter [dir]` | off | Experimental Looped-Qwen4 add-on; Qwen4 MoE only. Bare form uses installed/discovered add-ons. |
| `--loop-depth <1\|2\|3>` | add-on default, normally `3` | `1` is the base-model control arm; `2`/`3` run the loop adapter. |

## Memory and cache options

| Option | Values / default | Notes |
|---|---|---|
| `--max-concurrent <1..32>` | default `1` | Concurrent serving slots. Values above `1` are Qwen4 MoE only; values above `8` cannot combine with MoE expert caching. |
| `--kv-unified` / `--no-kv-unified` | automatic | Qwen4 hardware-MMU paged KV pool. Default is on for one GPU except with `--loop`; under `--tp` it is on when `--max-concurrent > 1`, and under `--pp` it additionally requires the MoE cache to be off. |
| `--kv-pool-mb <N>` | `0` = auto | Cap unified KV pool memory in MiB. A positive value implies `--kv-unified` unless that was explicitly set. Negative input is clamped to `0` by the parser. |
| `--kv-dtype <bf16\|bf16-shared\|int8-shared>` | default `bf16` | Gemma-4 KV layout selector. Non-`bf16` values are rejected by the Qwen, Llama, and Inkling engines. |
| `--kv-quant <value>` | default `bf16` | Full-attention KV quantization. Qwen4 MoE accepts `bf16`, `int8`, `int4`, `manifold_2b`, `manifold_3b`, `manifold_4b`, `manifold_5b`, and `k8v4` (alias `asym`: K=INT8 / V=Manifold4b for `1M` single-card context; `--tp 1 --pp 1 --max-concurrent 1 --no-vision`); Qwen3.5/3.8 hybrid and Llama/Qwen dense (`d128`) accept `bf16` and `int8`. Other families reject non-`bf16`. On Qwen4 MoE, `--moe-cache-slots` auto-enables `int8` at `--max-seq >= 32768` unless `--kv-quant` was explicit. |
| `--moe-cache-slots <N\|auto\|off>` | default `off` | Routed-expert cache. Generic parser accepts `auto`, `off`/`0`, or an integer `5..512`; Qwen4 then requires `5..512` for global/RRIP and `64..512` for per-layer policy, while Gemma-4 uses `16..128`. It cannot combine with `--tp > 1`; pipeline stages run independent per-stage caches. |
| `--moe-cache-policy <global\|per-layer\|rrip>` | default `global` | Qwen4 replacement policy. `global`/`rrip` are rejected for Gemma-4. |
| `--moe-host-gb <GiB\|auto>` | default `auto` | Qwen4 MoE host expert tier; requires `--moe-cache-slots`. Values must be `auto` or a positive finite GiB number. |
| `--ngram-table <file>` | auto-discover in `--model` | Qwen4 PLE table. Missing table geometry or format fails closed. |
| `--ngram-residency <auto\|ram\|nvme\|mmap>` | default `auto` | `auto` uses RAM when the table plus a `4 GiB` margin and MoE reserve fit in `MemAvailable`, otherwise NVMe; invalid values fail closed. |
| `--ngram-cache-mb <N>` | default `256` | NVMe row-cache budget. The environment-backed parser applies values only in `16..16384`; other values are ignored rather than rejected. |
| `--prefix-cache` / `--no-prefix-cache` | default enabled | Enable or disable Tier-2 prefix caching (also enables Gemma-4 Tier-2 COW host cache by default when no drafter is active). |
| `--prefix-cache-mb <0..262144>` | auto | Explicit host-memory cap in MiB. When at least `8 GiB` is available, auto means up to `4096 MiB`, capped at `25%` of `MemAvailable`; explicit values are also capped to `25%` of `MemAvailable`. Below `8 GiB` available, the Tier-2 host cache budget is `0`. |
| `--prefix-cache-nvme-dir <dir>` | off | Qwen4 MoE opt-in Tier-3 NVMe prefix-cache spillover directory (`XEP3 v1`, `O_DIRECT` with buffered fallback, dual CRC32C, fail-closed model/layout/dtype check; cannot combine with `--no-prefix-cache`). Env: `XE_PREFIX_CACHE_NVME_DIR`. |
| `--prefix-cache-nvme-gb <1..4096>` | default `32` | Max disk quota in GiB for Tier-3 NVMe prefix cache. Env: `XE_PREFIX_CACHE_NVME_GB`. |
| `--vram-cap <GiB>` | uncapped | Simulate a smaller hard VRAM capacity for fit testing. Must be positive on the CLI. |
| `--vram-reserve-mb <128..16384>` | default `1024` | Driver/runtime VRAM headroom used by allocation and auto-sizing; strict integer parsing. |

## Speculative decoding

| Option | Values / default | Notes |
|---|---|---|
| `--dflash [dir]` / `--dflash-model [dir]` | off | DFlash block drafting. Qwen4 bare form can resolve an installed/sibling add-on; Qwen3.5/3.8 hybrid and dense Gemma-4 require the drafter directory. Mutually exclusive with `--mtp-k > 0`. |
| `--dflash-k <1..15>` | default `7` | Qwen4 CLI range. Dense Gemma-4 is limited to `1..7`; the drafter's `block_size - 1` can impose a lower cap. Setting it requires `--dflash`. |
| `--dflash-vocab-map <ids.i32\|auto>` | sidecar auto | Compact draft-vocabulary map for Qwen4/Qwen3 DFlash paths. Requires a DFlash drafter. |
| `--dflash2 <drafter_dir>` | off | Qwen3.5/3.8 hybrid DFlash-2 directory. Mutually exclusive with `--dflash` and `--suffix-draft`. |
| `--dflash2-lmhead <file>` | optional | Compact C-INT4 draft-head safetensors for `--dflash2`. |
| `--draft-k <1..15>` | default `7` | Draft depth for `--dflash2`; implementation and drafter geometry can cap it lower. |
| `--suffix-draft <N>` | default `0` | Exact n-gram suffix drafting. General maximum is family-dependent: Inkling `<=13`, Qwen `<=15` (Qwen4 MoE requires `--dflash`), other supported dense families `<=7`. Mutually exclusive with DSpark and some family-specific drafters. |
| `--dspark <1..7>` | default `0` | Inkling-2-Mini built-in DSpark drafting; rejected on other models. |
| `--mtp-k <0..7>` | default `0` | Native MTP draft depth. Qwen4/Qwen3 use checkpoint or `--mtp-weights` support; Gemma-4 E4B requires `--mtp-model`. Mutually exclusive with DFlash and incompatible with `--pp > 1`. |
| `--mtp-model <dir>` | none | Gemma-4 E4B Assistant MTP checkpoint directory. |
| `--mtp-weights <file_or_dir>` | checkpoint default | Sidecar MTP weights for Qwen4 MoE or Qwen3.5/3.8 hybrid; cannot combine with `--no-mtp`, DFlash, or `--pp > 1`. |
| `--no-mtp` | off | Disable checkpoint MTP support and save its memory. |

## Prompt, reasoning, and sampling

| Option | Values / default | Notes |
|---|---|---|
| `--chat [text]` | interactive when bare | Chat-template input; text form runs one CLI completion. `--system <text>` adds a system message. |
| `--prompt <text>` | none | Raw text prompt. |
| `--prompt-ids <csv>` | built-in smoke prompt | Comma-separated token IDs. |
| `--prompt-file <path>` | none | File containing comma-separated token IDs. |
| `--max-tokens <N>` | default `128` | CLI generation cap; must be positive. |
| `--stop-on-eos` | off for raw prompts | Stop when an end-of-sequence token is generated. Chat mode enables this automatically. |
| `--print-tokens` | off | Print numeric token IDs instead of decoded text in CLI output. |
| `--think` / `--no-think` | default thinking on | Enable/disable reasoning markup where the model supports it. |
| `--reasoning-effort <tier>` / `--thinking <tier>` | default `high` | Canonical tiers are `off`, `low`, `high`, and `xhigh`. Accepted aliases are `none`/`false`/`0`/`disabled` for off, `minimal` for low, `medium` for high, and `max`/`ultra` for xhigh; parsing is case-insensitive and ignores whitespace. |
| `--thinking-token-budget <N>` | default `-1` unlimited | Force end-of-thinking after `N` reasoning tokens; `0` disables thinking. Values below `-1` fail, and so does a positive `N` on a checkpoint whose vocabulary has no single-token reasoning tags (Llama-3). A request's own budget overrides it; one the server cannot apply is an HTTP 400. |
| `--greedy` / `--no-greedy` | model default | Force greedy decoding or allow the model/specified sampler. |
| `--temp <T>` | model `generation_config.json` default | Temperature; must be `>= 0`, where `0` is greedy. |
| `--top-p <P>` | model default | Nucleus probability in `(0, 1]`. |
| `--top-k <K>` | model default | Top-k cutoff; `0` disables. Sampled Qwen4 DFlash verification requires `1..64` when penalty filters are absent. |
| `--seed <S>` | default `42` | Sampling seed. |
| `--min-p <P>` | default `0` | Minimum-probability filter, `[0, 1]`. |
| `--presence-penalty <P>` | default `0` | `[-2, 2]`. |
| `--frequency-penalty <P>` | default `0` | `[-2, 2]`. |
| `--repetition-penalty <P>` | default `1` | `(0, 10]`. |

## Serving

| Option | Values / default | Notes |
|---|---|---|
| `--host <addr>` | default `127.0.0.1` | HTTP bind address. |
| `--port <1..65535>` | default `8000` | HTTP port. |
| `--served-model-name <id>` | model directory basename | Model ID returned by the APIs. |
| `--api-key <key>` | unset | Require Bearer or `x-api-key` authentication; only valid in server mode. Empty keys and keys containing whitespace/control characters fail closed. |
| `--idle-exit <duration>` | default `0` (never) | Exit after idle time. Accepts seconds or suffixed segments such as `900`, `30s`, `15m`, `1h30m`; `0`, `off`, `never`, and `none` disable. |
| `--cors-origin <origin>` | unset | Emit CORS headers only for the configured origin. |
| `--decode-steps-per-prefill <1..64>` | default `1` | Decode steps interleaved per prefill chunk under concurrency; requires `--max-concurrent >= 2` when greater than `1`. |
| `--prefill-layer-slice <0..40>` | default `0` (off) | Single-GPU Qwen4 MoE: slice each prefill chunk at `N`-layer boundaries (`1..40`) so active decode slots interleave between slices; incompatible with `--tp > 1`, `--pp > 1`, and `--loop`. Env: `XE_PREFILL_LAYER_SLICE`. |
| `--max-body-mb <N>` | default `64` | Maximum HTTP JSON body in MiB. Requires an integer of at least `1`. |
| `--sse-keep-alive-interval <seconds>` | default `30` | Idle SSE heartbeat; `0` disables. |
| `--update-check` / `--no-update-check` | default enabled | Non-blocking, cached release notification in server mode. |

### Stateful Responses

On `POST /v1/responses`, send `"store": true` to opt into in-memory retention, then use the final response's ID as `previous_response_id` with the next turn's new input. The local default is `store: false`. See the [README](../README.md#stateful-responses) for the request flow, privacy and retention details.

Set these options with command-line flags or environment variables. CLI flags take precedence. Values must be whole decimal integers in the listed ranges. An explicitly empty environment value fails startup.

| Option | Environment variable | Range and default | What it controls |
|---|---|---|---|
| `--response-history-mb <N>` | `XE_SERVE_RESPONSE_HISTORY_MB` | `0..1048576` MiB, default `512` | Accounted memory for retained history across the server. |
| `--response-history-max-responses <N>` | `XE_SERVE_RESPONSE_HISTORY_MAX_RESPONSES` | `0..16384`, default `128` | Retained response IDs across the server. |
| `--response-history-max-expanded-mb <N>` | `XE_SERVE_RESPONSE_HISTORY_MAX_EXPANDED_MB` | `0..1048576` MiB, default `128` | Combined retained and new input per stateful request. |
| `--response-history-in-flight-mb <N>` | `XE_SERVE_RESPONSE_HISTORY_IN_FLIGHT_MB` | `0..1048576` MiB, default `1024` | Shared workspace budget for concurrent stateful requests. |
| `--response-history-ttl <N>` | `XE_SERVE_RESPONSE_HISTORY_TTL` | `0..31536000` seconds, default `3600` | Lifetime of an ID from the time it is stored. `0` disables expiration by age. |
| `--vision-image-cache-mb <N>` | `XE_SERVE_VISION_IMAGE_CACHE_MB` | `0..1048576` MiB, default `512` | Separate Qwen4 vision embedding cache. `0` disables embedding reuse while vision remains available. |

Set any of the four history capacity options to `0` to disable response retention. Capacity pressure evicts the least recently used IDs. The server reports effective limits at startup and aggregate cache and workspace counters at `/metrics`.

The workspace reservation is four times the estimated memory used by the expanded input and current request options. It covers preparation, queueing, and generation. These budgets account for one part of host RAM. The HTTP transport limit (`--max-body-mb`), model context limit, and other cache budgets still apply.

An unavailable ID returns HTTP 404 with `previous_response_not_found`. A request that exceeds a size limit returns HTTP 413 with `request_too_large`. Temporary contention on the shared workspace budget returns HTTP 503 with `response_history_busy`.

## Precision and validation switches

| Option | Notes |
|---|---|
| `--int8-lm-head` / `--no-int8-lm-head` | Select the INT8 lm-head path when supported; `--no-int8-lm-head` is an alias of `--bf16-lmh`. |
| `--bf16-lmh` / `--no-bf16-lmh` | Force or clear the BF16 lm-head override. |
| `--bf16-hc` / `--no-bf16-hc` | Force or clear BF16 Hyper-Connection compute. |
| `--bf16-head` | Equivalent to enabling both BF16 lm-head and BF16 Hyper-Connections. |
| `--eval-seq-logits <input.bin> <output.bin>` | Run the `[S, L] -> [S, L, V]` FP16 row-logits evaluator used for cross-checkpoint numerical comparison. The output path is the second positional value, not a separate flag. |
| `--dump-logits <file>` | Write final CLI logits for debugging/comparison. |
| `--verify-vision <png> <ref.safetensors>` | Run the vision-encoder reference-vector check and exit. |

Developer-only toggles such as `--bench-depth`, `--verify-w4a8`, `--dpas-m1`, and `--no-graph` are intentionally not part of this user reference.

## User-facing environment variables

CLI flags take precedence where both forms exist. Boolean parsing is not uniform across the runtime, so use the exact values shown below.

The [Stateful Responses](#stateful-responses) table lists the history and vision embedding cache variables.

| Variable | Meaning and parse behavior |
|---|---|
| `XE_API_KEY`, `XE_SERVE_API_KEY` | Server auth key when `--api-key` is absent; `XE_API_KEY` wins if both are set. In server mode an explicitly set empty key fails startup, and whitespace/control characters are rejected. |
| `XE_NO_UPDATE_CHECK`, `XE_SERVE_NO_UPDATE_CHECK` | Opt out of update checks. Unset, empty, `0`, and case-exact `false`/`FALSE`/`False` mean false; anything else means true. `DO_NOT_TRACK` and `CI` use the same parser. |
| `XE_VRAM_RESERVE_MB` | Alternative to `--vram-reserve-mb`; strict digits-only integer in `128..16384`. A set-but-empty, non-digit, or out-of-range value fails startup. |
| `XE_MOE_CACHE_SLOTS` | Alternative to `--moe-cache-slots`: `auto`, `off`/`0`, or integer `5..512` before family/policy narrowing. Empty behaves as unset; invalid non-empty values fail. |
| `XE_MOE_CACHE_POLICY` | `global`, `per-layer`, or `rrip`. Empty behaves as unset; invalid non-empty values fail. |
| `XE_MOE_HOST_GB` | `auto` or a positive finite GiB number. Empty behaves as unset; invalid non-empty values fail. |
| `XE_MOE_CPU_COLD` | Opt-in hybrid CPU+GPU cold-expert MoE offload for low-VRAM (`10–12 GB`) Qwen4 rigs (`0` = default off, `1` = safe, `fast` = aggressive; supports `XeBit4` and `XeBit3` `3b/4b`, `3b/3b`). Outside strict `ndiff = 0` due to AVX2/AVX-512-VNNI vs GPU XMX rounding order; invalid values fail closed. |
| `XE_ADAPTIVE_K_U` | Opt-in routed-expert-locality Adaptive-K scheduler for Qwen4 DFlash-2 (`0` = default off, `1` = on; strict fail-closed). Uses device-side 16-byte unique-expert popcount so target Level-Zero graph replay stays enabled. |
| `XE_NGRAM_RESIDENCY` | `auto`, `ram`, `nvme`, or `mmap`; empty means `auto`, other invalid values fail. Normally set through `--ngram-residency`. |
| `XE_NGRAM_CACHE_MB` | NVMe row-cache MiB. Parsed leniently: only integer results in `16..16384` override the default `256`; empty, malformed, or out-of-range values are silently ignored. Normally set through `--ngram-cache-mb`. |
| `XE_VRAM_CAP_GIB` | Backing variable for `--vram-cap`. Parsed with `atof`; values `<= 0`, including malformed text, are silently ignored. Prefer the CLI flag, which validates positive input. |
| `XE_VISION_MAX_PIXELS` | Override the vision image pixel cap, default `4194304`. Uses `atoi`; only values in `65536..16777216` apply, and malformed/out-of-range values are silently ignored. |
| `XE_SERVE_MODEL` | Fallback model directory for `xe-serve agent` when `--model` is absent; empty is ignored. It is not a substitute for `--model` in the main inference command. |
| `XE_SERVE_ADDONS` | Override the add-on installation root; empty is ignored. |
| `XE_I8_DEC_M4` | Experimental Qwen4 per-row W8A16 decode for exactly four input rows, including a full single-request MTP K=3 verify. Unset or `0` keeps the standard kernels. Set `1` with a rebuilt kernel pack. Other values fail when the INT8 tier loads. Incompatible with pipelined INT8 decode. |
| `XE_GDN_SSTATE` | Opt-in Qwen4 GDN recurrent state storage dtype: `fp32` (default) or `bf16` (halves state VRAM from `60` to `30 MiB/slot` while keeping FP32 recurrence accumulators). Any other non-empty value fails closed. |
| `XE_PREFILL_LAYER_SLICE` | Alternative to `--prefill-layer-slice` (`0` = off, `1..40`); strict integer parsing. |
| `XE_PREFIX_CACHE_NVME_DIR`, `XE_PREFIX_CACHE_NVME_GB` | Alternatives to `--prefix-cache-nvme-dir` and `--prefix-cache-nvme-gb` (`1..4096`, default `32`). |
| `XE_TP_PREFILL_INT8` | Alternative to `--tp-collective-dtype int8` on Qwen4 `--tp 2` (`M > 32` prefill collectives only). |
| `XE_GEMMA4_PREFIX_CACHE`, `XE_GEMMA4_PREFIX_CACHE_MB` | Controls Gemma-4 Tier-2 COW host prefix cache (default ON when no drafter is active; `0` disables; explicit `1` with a drafter fails closed). |
| `XE_DF_KV_INT8` | Opt-in INT8 drafter context KV ring (`0/1`, `true/false`, `yes/no`, `on/off`) on supported DFlash / DSpine `B=16` drafters. |
| `XE_STRUCTURED_SPEC` | Opt-in Agentic Turbo exact jump-forward over grammar-forced structured-output runs (`0` / `1`, strict fail-closed on invalid values). |
| `XE_NO_STRUCTURED_SPEC` | Force serial structured-output decoding even when `XE_STRUCTURED_SPEC` is on; same boolean parsing. |
| `XE_G4DF_BATCH_VERIFY` | Gemma-4 dense batched DFlash verify opt-in. Only the exact string `1` enables it; it is faster but outside the bit-exact parity guarantee. |
| `XE_DFLASH_DEFER_CTX` | DFlash deferred-context optimization, default on. On Qwen4 the parser is strict: unset means default, only `0`/`1` are valid, and empty or any other value fails startup. On the Qwen3 hybrid DFlash path empty means default, `0`/`false`/`no` disable it, and other non-empty values enable it. |
| `XE_TP_NO_P2P`, `XE_PP_NO_P2P` | Force tensor-/pipeline-parallel traffic off direct P2P copies. Unset, empty, and `0` are off; any other value is on. |

All other `XE_*` variables in `src/` are implementation, A/B, rollback, or diagnostics controls. Their meanings and defaults can change with kernel work; use them only when a bug report or release note explicitly asks for them.

### Checking the optional four-row INT8 kernels

The four-row kernels use DPAS.8x4 and convert signed INT8 weights exactly to BF16. For split-K, one subgroup per row reads the eight partial sums from shared local memory and adds them in the original order.

The v0.14.0 pack supports the default path. For `XE_I8_DEC_M4=1`, rebuild both INT8 modules in a private copy of the complete kernel directory containing the matching source files and `build_all.sh`. Missing kernels fail at load time. Use the rebuilt directory for both sides of the comparison. Leave `XE_I8_DEC_PF` and `XE_I8_DEC_KS` unset.

```bash
ONLY_STEMS=qwen4_i8_tiers,qwen4_i8_tiers_decode128 bash "$PACK/build_all.sh"
g++ -std=c++20 -O2 -Isrc tests/test_i8_m4_gpu.cpp src/l0_runtime.cpp -lze_loader -pthread -o test_m4
./test_m4 "$PACK" 0
```

The test checks each output against the existing four-row launch and four one-row launches. It covers both reduction paths, irregular workgroup counts, different K dimensions and special BF16 inputs. For a live comparison restart the same binary with `--kernels "$PACK"` and switch `XE_I8_DEC_M4` between `0` and `1`. The weight layout, split-K policy and other row counts stay unchanged.
