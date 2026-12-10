# Agent & Operator Upgrade Guide — `xe-serve v0.13.0`

> **Kernel Pack Upgrade (`v0.12.0` -> `v0.13.0`):** `v0.13.0` needs a new 0-spill Xe2 kernel pack (`KERNEL_PACK_VERSION="v0.13.0"`). It adds the split QSA top-512 kernels (`qwen4_qsa_topk512_hist`, `qwen4_qsa_topk512_collect`), changes the `qwen4_qsa_topk512_select` arguments and adds the `lm_head` LoRA kernel (`qwen4_ops`: `124 -> 127` kernels), grows `xe2_ops` from `41` to `48` kernels for Gemma-4 E4B (PR `#76`) and rewrites the ManifoldKV prefill kernels (PR `#80`). Pack: `xe-serve-kernels-v0.13.0.tar.gz`, SHA-256 `bac8ed05589c986cc3af49465ce07518d579d123d595ac60506c1f350af26e2b`, 75 files across 25 modules, `0 B` spills on `bmg_g21` and `bmg_g31`. A `v0.12.0` pack fails closed with a rebuild message. `./install.sh --install-bin` fetches the pack and checks it against the SHA-256 pinned in `install.sh`.

---

## 1. Upgrade Commands

### Native Linux (Recommended)
```bash
cd /path/to/xe-serve
git pull --ff-only
./install.sh --install-bin          # fetches the SHA-256-verified v0.13.0 kernel pack & installs the binary
xe-serve --version                  # xe-serve 0.13.0
```

### Docker (Official GHCR Image)
```bash
docker pull ghcr.io/sergiiob/xe-serve:v0.13.0   # or :latest
docker run --rm --device /dev/dri --group-add "$(stat -c %g /dev/dri/renderD128)" \
  --ulimit memlock=-1:-1 -p 8000:8000 -v ~/models:/models:ro \
  ghcr.io/sergiiob/xe-serve:v0.13.0 \
  serve --model /models/Qwen4-35B-A3B-XeBit4.9 \
  --tp 2 --dflash --dflash-k 7 --max-concurrent 2 --kv-quant int8 --max-seq 262144 --host 0.0.0.0 --port 8000
```

Release page: <https://github.com/SergiioB/xe-serve/releases/tag/v0.13.0>

---

## 2. Read This First: Behaviour Changes

1. **Batched greedy output now matches serial greedy.** Every decode or verify step wider than 8 rows runs on the exact-row kernels. This costs aggregate speed at high concurrency (Section 4).
2. **Speculative depth is capped when many slots draft at once.** A speculative round never exceeds 16 rows. DFlash-2: `3 slots -> K <= 4`, `4 slots -> K <= 3`. Native MTP: `C = 5 -> K <= 2`, `C = 8 -> K <= 1`, at most 8 MTP slots.
3. **`--suffix-draft` with `--max-concurrent > 1` on Qwen4 is now a startup error.** It was silently ignored. Suffix drafting stays available at `--max-concurrent 1`.
4. **`XE_*` variables and numeric flags are parsed strictly.** A set variable must be a complete, in-range value. Booleans accept `0/1`, `true/false`, `yes/no`, `on/off`. Before, any string except `0` meant "on", so `XE_NO_MTP=false` turned the feature on. `--vram-cap nan`, `--kv-pool-mb -500`, `--max-body-mb 0`, `--prefix-cache-mb 4096x` and `--devices 0x,1y` now stop startup with the bad value instead of being coerced or clamped.
5. **The HTTP server refuses requests it used to bend.** See Section 3C. Clients that send numbers as strings, `n > 1`, or very large `stop` lists will now get HTTP `400`.

---

## 3. What Changed in `v0.13.0`

### A. Fixed: output correctness

- **EOS is reachable on the BF16 LM head and the full-vocab draft head.** The greedy argmax launched 128 workgroups of 1,024 logits, so token ids at or above 131,072 could never win. Both Qwen4 EOS ids (`<|im_end|>` 248,046 and `<|endoftext|>` 248,044) sit above that line. The launch now covers the whole vocabulary (`ceil(V / 1024)` groups). The default INT8 head, the `M <= 8` BF16 head, Gemma-4, Llama and Qwen3 hybrid were not affected.
- **Prompts of 9–16 tokens give the same tokens whatever the server flags.** The prefill-or-decode kernel choice for a prompt chunk followed the decode batch size, which grows with `--max-concurrent` and the draft depth. Short prompts therefore produced different greedy output on a `--max-concurrent 4 --mtp-k 3` server than on a serial one, even with one request at a time. Prompt chunks now use the serial threshold.
- **Batched DFlash-2 matches serial greedy** (reported in issue `#83` by `@Greg-GB`, also issue `#55`). Two slots at `K = 4..7` verify 9–16 rows, and those rows ran non-exact kernels. They now run the exact path.
- **Batched native MTP matches serial greedy.** `--max-concurrent 3 --mtp-k 3` (12 rows) gave a different output on each of 3 concurrent requests (`ndiff = 6/6`). After the fix, `C = 3, K = 3` matches serial on 12 of 12 streams (`1× B70`, `XeBit4.9`).
- **Plain batched decode above 8 concurrent requests matches serial greedy.** `ndiff = 0` at `C = 9/12/16/17/24/32` (`1× B70`, `XeBit4.9`, `--kv-quant int8 --no-mtp`, 400 tokens). The `v0.10.0` `C=32` `688.3 tok/s` figure was measured on the non-exact path and is retracted.
- **QSA score stride past one million tokens.** The deepest depth bucket was capped at 262,144 rows, so with `--max-seq` above 1,048,576 the graph stride was narrower than the index. The deepest bucket now spans the whole index. Output up to `--max-seq 1048576` is unchanged.
- **Thinking-off structured output cannot emit `</think>`.** When the chat template has already closed an empty reasoning block, structured-output sampling now vetoes the `</think>` control token.

### B. Fixed: KV pool, prefix cache and memory safety

- **KV pool admission is counted in 2 MiB chunks.** The pool maps memory per range in whole chunks, and a Qwen4 slot owns 33 ranges (55 with KV scales), each rounded up. Capacity used to be pool bytes divided by bytes per token, so `--kv-pool-mb 96` reported 5,777 tokens while one request could hold 4,096. Capacity, the HTTP check and the scheduler now share one chunk table. A job that fits only after others finish waits in the queue instead of failing later.
- **A prompt larger than the KV pool returns HTTP `400 context_length_exceeded`** before any header is sent, on all four protocols, streaming or not. It used to be a `500` or an error inside a `200` stream.
- **Growing a slot's KV is all-or-nothing.** A driver refusal part-way through used to leave pages mapped that the book-keeping did not describe. The runtime now maps every range or none and rolls back.
- **Prefix snapshot capture and restore drain queued copies when an exception unwinds**, so host buffers are not freed while the copy engine may still read them. Covered by a fault-injected CPU test; not reproduced on hardware.
- **The Cache-Miss Inspector names a dropped snapshot** (`capture_refused` or `evicted_by_budget`) instead of reporting `token_mismatch` (issue `#55`, symptom 2, `@timnevits`).

### C. Hardening: stricter HTTP boundary

| Request | `v0.12.0` | `v0.13.0` |
|---|---|---|
| `"stream":"true"`, `"max_tokens":"64"`, `"temperature":"0.2"`, `"enable_thinking":"false"` (wrong JSON type) | silently replaced by a default | `400` (`null` still means unset) |
| `n`, `best_of` other than `1`; `echo` other than `false`; `suffix` other than `null` | ignored | `400` |
| `stop` not a string or a list of strings | dropped | `400`; at most 16 strings of at most 1,024 bytes |
| `temperature` outside `0..2` (`0..1` on `/v1/messages`), `top_p` outside `0..1` | clamped | `400` |
| Data after the JSON body on `/v1/messages`, `/v1/responses` | accepted | `400` |
| Unauthenticated request with `--api-key` | body read first (up to `--max-body-mb`) | `401` right after the headers |
| Idle or slow connection | held a worker for 300 s | `408` after `--header-timeout` (default `15s`) |
| Engine failure inside a stream | error chunk, then `data: [DONE]` | error chunk, no `[DONE]`; logged and counted in `xe_serve_requests_failed_total` |
| CORS preflight from the OpenAI / Anthropic JS SDKs | blocked | allowed (`x-stainless-*` and the SDK headers); origin rule unchanged |

New flags: `--header-timeout` (default `15s`), `--keep-alive-timeout` (default `15s`), `--request-timeout` (default `300s`). Each takes `10`, `30s` or `1m` and must be greater than 0.

Every request check that can fail (grammar compile, tool schema, `max_tokens`, prompt length, KV pool fit) now answers a real `4xx` before a stream's `200` header.

### D. Added

- **Stateful Responses.** Builds with this feature retain opted-in turns in memory and accept delta requests with `previous_response_id`. The client opts in with `store: true`. See the [README](../README.md#stateful-responses) for the API behavior and the [CLI reference](CLI-REFERENCE.md#stateful-responses) for retention, workspace, and vision-cache limits.
- **`--vision-residency vram|ram`** (issue `#81`, `@pamidur`). `ram` keeps the 851.8 MiB of Qwen4 ViT weights in host RAM and streams one group at a time through a 58.5 MiB VRAM arena while an image encodes. `vram` stays the default. Measured on `1× B70` (`XeBit4.9`, `--max-seq 32768`, one 416×288 image, 2 runs): same output tokens (`ndiff = 0`), 795 MiB more free VRAM, about +72 ms per image that reaches the encoder.
- **Runtime PEFT LoRA on `lm_head`** (issue `#82`, `@vogeligor-oss`). `--lora` now accepts `lm_head.lora_{A,B}`. The delta runs in FP32 logits space after the unchanged head. Without an `lm_head` adapter, the launched kernels are the same as before.
- **llama-swap-compatible `timings` fields** (PR `#75`, `@celendis`): `cache_n`, `draft_n`, `draft_n_accepted`, `draft_rounds`. `prompt_n` now counts processed tokens (`prompt_tokens - cached_tokens`), so `prompt_n + cache_n == prompt_tokens`.
- **MoE expert-cache tools:** opt-in `XE_MOE_ROUTE_OVERLAP=1` (queues the shared expert before the router readback in cached-MoE decode), a `[moe-route]` summary line, `XE_MOE_ROUTE_DUMP=<path>` plus `tools/moe_route_sim.py` for offline cache-policy replay, and `tools/bench_moe_policy.py`. The `global` LRU default is unchanged.
- **NemotronH checkpoint formats (no engine loads them yet):** `gptq_sym4_g64` with a lossless repack tool, the official `nvfp4_modelopt` checkpoint contract with a CPU reference dequantization, and `xebit4_mixed` with `tools/quantize_nemotron_h_xebit4.py`. These are file formats and tools only. There is no NemotronH inference, speed or quality claim in this release.
- **Gemma-4 host profile windows** under `XE_SERVE_HOST_PROFILE=1`.
- **`NOTICE`, `CITATION.cff` and SPDX headers** on every tracked source file. The Docker image now carries `LICENSE` and `NOTICE` in `/opt/xe-serve/`.
- **Qwen3 Hybrid DFlash-2 shared-KV Verify, experimental** (PR `#67`, `@Danmoreng`): opt-in with `XE_Q3_VERIFY_SHARED_KV=1` and the optional `qwen3_verify_shared_kv` kernel module, which is not in the default pack.

### E. Performance

- **QSA top-512 selection split across workgroups.** Output is bit-identical to `v0.12.0`. One `B70`, `XeBit4.9`, greedy: decode top-k per QSA layer at 128K `~45 -> 20.7 µs` (decode step GPU time `8.25 -> 7.90 ms`), top-k over a 128K prefill `803 -> 700 ms`, kernel microbenchmark at 1M tokens `278.8 -> 24.9 µs`. At 8K and 32K the per-layer cost rises by about 1 µs.
- **Greedy decode skips the GPU top-64 pass** unless the sampler reads it. `1× B70`, `XeBit4.9`, serial greedy, 6 A/B pairs: `7.576 -> 7.493 ms/token` (median), token ids identical.
- **Gemma-4 E4B prefill and decode** (PR `#76`, `@jonasrodrigues93`): XMX prefill and decode attention, XMX PLE and LM head, a 1024-token default prefill chunk and a W4A8 path when the E4B MTP drafter is loaded. E4B only; `XE_G4_PREFILL_SIMT=1` and `XE_G4_DECODE_SIMT=1` restore the scalar paths.
- **ManifoldKV prefill** (`manifold_2b`..`manifold_5b`, PR `#80`, `@riceharvest`): rewritten prefill kernels with the FWHT-256 pass fused into the epilogue. The contributor reports `int4`/`int8` prefill parity and about `1.9x` on `5b`; this release did not re-measure it.

### F. Community

| Who | What shipped in `v0.13.0` |
|---|---|
| `@celendis` | PR `#75`: llama-swap-compatible `timings` fields and `draft_rounds` |
| `@Greg-GB` | Issue `#83`: greedy divergence under `--max-concurrent 2` (addressed by the exact 9–16-row verify; the GPU parity check runs its shape) |
| `@timnevits` | Issue `#55`: B65 concurrency run that exposed the batched DFlash-2 divergence and the cache-miss report gap |
| `@pamidur` | Issue `#81`: keep vision weights in RAM (`--vision-residency ram`) |
| `@vogeligor-oss` | Issue `#82`: `lm_head` as a LoRA target |
| `@jonasrodrigues93` | PR `#76`: Gemma-4 E4B prefill and decode speedups |
| `@Danmoreng` | PR `#67`: Qwen3 Hybrid shared-KV Verify (experimental, opt-in) |
| `@harpsychord` | PR `#79`: B70 190 W speculative-decode field report (`docs/BENCH-B70-190W-SPECULATIVE.md`; custom build, not a release receipt) |
| `@riceharvest` | PR `#80`: ManifoldKV prefill kernels |

---

## 4. Cost of Exact Batched Decode

Aggregate decode on `1× B70`, `XeBit4.9`, 256 tokens per request, distinct prompts, A/B/A/B, median of 6 runs (14 at `C=32`), `v0.12.0` path -> `v0.13.0` exact-row path:

| Concurrent requests | Before | After | Change |
|---|---:|---:|---:|
| `C=8` | 504.3 | 509.4 | path unchanged |
| `C=9` | 432.8 | 450.5 | +4.1% |
| `C=16` | 611.8 | 579.6 | -5.3% |
| `C=32` | 645.4 | 563.3 | -12.7% (old build ranged 505..799) |

The `v0.12.0` numbers in this table were not `ndiff = 0`.

---

## 5. Quick Card Picker in `v0.13.0`

The default models, context windows and recommended flags are unchanged. Every flag set in the picker still runs as written: `--max-concurrent 4 --mtp-k 3` and `--dflash --dflash-k 7 --max-concurrent 2` stay at 16 verify rows, inside the new cap.

| Card | What changed | Receipt |
|---|---|---|
| `1× B65 / B70` | Added exact-row aggregate decode: `563.3 tok/s` at `C=32`, `579.6` at `C=16` (`ndiff = 0`) | `v0.13.0`, native `1× B70`, `XeBit4.9`, 256 tok/request, median of 14 / 6 |
| `1× B70` | `C=32` `688.3 tok/s` stays struck through as retracted | `v0.10.0`, non-exact kernels |
| `1× B70` | `C=2` DFlash-2 `438.4 tok/s` marked as measured on the pre-`v0.13.0` 16-row verify kernels | `v0.10.0`, not re-measured |
| `1× B65` | `C=4` MTP `273.5 tok/s`, eight-row verify limit | `v0.9.0`, issue `#55`. See the hardware guide for the subsequent native `v0.13.0` run. |
| All other rows | No change; each figure keeps its original version and receipt | B570, B580, B50, B60 and 2-card figures were not re-measured on `v0.13.0` |

Full table: [`AGENTS.md`](../AGENTS.md), [`README.md`](../README.md), [`HARDWARE-SETUP-GUIDE.md`](HARDWARE-SETUP-GUIDE.md).

---

## 6. Compatibility Notes

- Rebuild or re-fetch the kernel pack. A `v0.12.0` pack is refused.
- Scripts that set `XE_*` variables to values other than the accepted spellings will stop at startup. Fix the value rather than unsetting the check.
- Older speculative measurements that used 9–16 verify rows ran on the pre-`v0.13.0` kernels. Stock v0.9.0 native MTP had an eight-row cap, including the B65 `C=4` result with `K=3` configured. The hardware guide lists the version for each measurement.
- Greedy speculative decoding and batched decode are expected to match serial greedy exactly (`ndiff = 0`).

## 7. Not Tested in This Release

After release, the native B65 follow-up measured `C=4` MTP throughput and checked HTTP output parity. See the [hardware guide](HARDWARE-SETUP-GUIDE.md) for the results.

- No native B570, B580, B50, B60 or B65 run of `v0.13.0`. Card figures in the Quick Card Picker keep the version and receipt they were measured on.
- The cost of the exact 9–16-row verify on DFlash-2 `C=2` and MTP `C=4` throughput was not measured.
- NemotronH: no inference engine, no speed and no quality claim.
- Gemma-4 E4B (PR `#76`) and ManifoldKV prefill (PR `#80`) speed and greedy parity were not re-measured for this release; the figures are the contributors'.
- Qwen3 Hybrid shared-KV Verify (PR `#67`): end-to-end parity comes from the contributor; this release checked the kernel bit-exact and the CPU suites only.

---

## 8. Verification Checklist

```bash
./tools/sync_xpu_skill.sh --check
python3 tests/audit_static.py
python3 tests/cpu_suites.py --group cpp,py
python3 tests/test_kernel_manifest.py
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
xe-serve --version   # xe-serve 0.13.0
```

Older upgrade hops remain available in [`docs/AGENT-UPGRADE-v0.12.0.md`](AGENT-UPGRADE-v0.12.0.md), [`docs/AGENT-UPGRADE-v0.11.1.md`](AGENT-UPGRADE-v0.11.1.md) and [`docs/AGENT-UPGRADE-v0.11.0.md`](AGENT-UPGRADE-v0.11.0.md). Operators moving from `v0.11.x` should read `v0.12.0` first, then this guide.
