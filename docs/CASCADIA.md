# Cascadia and `xe-serve`: when to split a model across machines

[Cascadia](https://github.com/labscommunity/cascadia) is an open-source (Apache-2.0) Rust engine that splits one model into pipeline stages and runs each stage on a different machine or device. This page covers when to use it alongside `xe-serve`, when not to, what the two engines can share, and the planned Cascadia-side `--engine xe-serve` adapter.

**Short answer.** Cascadia gives you reach (machines `xe-serve` cannot run on) and capacity (models no single host can hold). It does not make one conversation faster on Battlemage cards you already have.

*Facts on this page were read from Cascadia `main` at `ec03cf5` (workspace version `0.2.7`, latest release tag `v0.2.6`) and from PR [#203](https://github.com/labscommunity/cascadia/pull/203) at head `3ac1267`, checked on 2026-12-06.*

---

## 1. Pick your route

```mermaid
flowchart TD
    A["Start: what hardware do you have?"] --> B{"Linux host with an Intel Arc Battlemage GPU?"}
    B -- "No: CPU only, Windows, or AI PC iGPU and NPU" --> CAS["OSS Cascadia"]
    B -- "Yes" --> C{"Does the model fit on one GPU?"}
    C -- "Yes" --> X1["xe-serve on one GPU"]
    C -- "No" --> D{"Two matching Arc GPUs in this host?"}
    D -- "Yes" --> X2["xe-serve --tp 2"]
    D -- "No" --> E{"10 to 16 GB card and at least 32 GB host RAM?"}
    E -- "Yes" --> X3["xe-serve --moe-cache-slots auto (experimental)"]
    E -- "No" --> F{"Several PCs on one trusted LAN?"}
    F -- "Yes" --> CAS
    F -- "No" --> G["Use a smaller tier or a smaller model"]
```

| Your hardware | Use | Why |
|---|---|---|
| The model fits on 1 Arc Battlemage GPU | `xe-serve` on that GPU | Fastest path. See the tier table in [`QUANTIZATION-TIERS.md`](QUANTIZATION-TIERS.md). |
| 2 matching Arc GPUs in 1 Linux host | `xe-serve --tp 2` | Measured faster than one card for a single stream (see §2). |
| 1 Arc GPU with 10–16 GB (B570, B580, B50) and at least 32 GB host RAM | `xe-serve --moe-cache-slots auto` | Keeps the most-used MoE experts in VRAM and the rest in host RAM. **Experimental and not in a release yet.** No speed or quality numbers are published for it. With less host RAM, add `--moe-host-gb <GiB>`: experts that do not fit are read from the checkpoint on a miss. |
| No Battlemage GPU, Windows, or several PCs on a LAN | OSS Cascadia | `xe-serve` needs Linux and a Battlemage GPU. Cascadia runs on CPU, iGPU and NPU, ships Windows bundles, and pipelines across machines. |

---

## 2. When not to use Cascadia

1. **Two matching Battlemage cards in one host: use `xe-serve --tp 2`.** In the README table, `XeBit4.9` decodes at `140.64 tok/s` on `2× B70 TP=2` against `116.93 tok/s` on `1× B70` (serial, `0K` context, quiet-host `n=3` median, `xe-serve v0.5.0`).
2. **Several users on two cards: run one `xe-serve` per card.** Start each with its own `--device <id>` and `--port`. Independent servers are the default for more than one user.
3. **Do not expect a pipeline split to speed up one conversation.** A Cascadia `0.2.4` pipeline across two cards kept about 100% of one card's rate. Each token passes through the stages one after another, so the second card adds memory, not speed.
4. **Do not use a llama.cpp RPC split for two local cards.** It kept only 54% of one card's rate.

These closed experiments are recorded in the cookbook ledger as [`DNR-006`, `DNR-005` and `DNR-004`](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/blob/master/docs/DO-NOT-REPEAT.md). `DNR-004` also records that tensor parallelism is not an automatic speedup: the `xe-serve --tp 2` result above is a measurement, not a rule.

---

## 3. Where Cascadia helps `xe-serve` users

- **PCs without a Battlemage card.** Cascadia's OpenVINO engines run on CPU, Intel AI PC iGPUs and NPUs (Lunar Lake, Arrow Lake, Panther Lake). Its `sparse-moe` engine runs large MoE models on CPU.
- **Windows.** Cascadia publishes Windows x86_64 bundles. `xe-serve` is Linux only today.
- **A model no single host can hold.** Split it into stages and run one stage per PC on your LAN.
- **The same client setup.** Both engines serve the OpenAI-compatible `/v1/chat/completions` endpoint with SSE streaming, so a client pointed at `xe-serve` can point at Cascadia.

**Qwen4-35B-A3B on Cascadia.** Support is PR [#203](https://github.com/labscommunity/cascadia/pull/203), which adds it to the CPU `sparse-moe` engine. On 2026-12-06 the PR was **open and not merged**. This page quotes no Cascadia speed for Qwen4: none has been reproduced here.

---

## 4. How OSS Cascadia works

| Item | OSS Cascadia |
|---|---|
| License and language | Apache-2.0, Rust, one static binary per node |
| Link between stages | Plain TCP with length-prefixed tensor frames. Two stages on one host can use a Unix socket instead (`--listen unix:<path>`). |
| Discovery | mDNS on `_cascadia._tcp.local.`. `cascadia discover` lists peers and the `host:port` to use. It does not place them. |
| Placement | Manual. Each worker gets `--rank`, `--total`, and `--listen` or `--next host:port`. |
| Engines | OpenVINO (`ov-genai`, `ov-runtime`, `ov-dist-spec`, `gemma4`, `qwen35`), CPU `sparse-moe`, external llama.cpp `sycl-llama`, and `mock` for tests |
| API | OpenAI-compatible `/v1/chat/completions` with SSE, plus `/metrics` and a dashboard on the `--api` port |

> **Security: LAN only.** Cascadia has no TLS, no API authentication, no authentication between stages, and no mDNS authentication. Bind it only to loopback or a trusted LAN. For anything wider, put a reverse proxy with TLS and authentication in front of the `--api` port. (`xe-serve` has `--api-key`; Cascadia does not.)

Two-machine example, adapted from the Cascadia README. Start the last stage first:

```bash
# Machine B: last stage, listens for activations
cascadia worker --rank 1 --total 2 --engine ov-runtime --device GPU \
  --model ~/cascadia/model-2stage --listen :9100

# Machine A: first stage, serves the OpenAI API
cascadia worker --rank 0 --total 2 --engine ov-runtime --device GPU \
  --model ~/cascadia/model-2stage --next <machine-b>:9100 --api :8000
```

Use `--device CPU` on a PC without a usable GPU. Run `cascadia doctor` first on AI PCs: it detects an iGPU that OpenVINO cannot see.

---

## 5. What the two engines share

| Artifact | Shared? | Detail |
|---|---|---|
| `tokenizer.json` | Yes | Byte-identical for Qwen4-35B-A3B. |
| `chat_template.jinja` | Yes | Byte-identical for Qwen4-35B-A3B. |
| PLE n-gram table (`XE4NGR1` container) | Partly | Same container. `xe-serve` reads formats 0–3. Cascadia (PR #203) reads formats 0–2 and rejects format 3 (`LM4`, `ngram_lm4_row128.bin`, `9.54 GiB`) with `unsupported XE4NGR1 format code 3`. **Use `ngram_int8_row128.bin` (format 1, `19.37 GiB`) for both engines.** |
| Model weights | No | `xe-serve` reads XeBit safetensors with fused, packed experts. Cascadia's `sparse-moe` reads one `int4_bin` file per expert. Download or export each engine's weights separately. |
| KV cache and prefix cache | No | Each engine keeps its own. The `xe-serve` hybrid prefix cache does not carry over to Cascadia. |

Do not make a PLE table below 4 bits to save disk for both engines. That arm was closed on quality ([`DNR-055`](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/blob/master/docs/DO-NOT-REPEAT.md)): `LM4` is the floor.

---

## 6. Roadmap: `--engine xe-serve` inside Cascadia

**Status: planned. Not in Cascadia yet.** No change to `xe-serve` is needed.

The plan is a single-stage Cascadia engine modeled on `sycl-llama`. `sycl-llama` starts a `llama-server` child on a loopback port and proxies its OpenAI SSE stream. The new engine would start `xe-serve serve` the same way. `xe-serve` keeps the whole model on its own GPU or GPUs; Cascadia adds its API front end, dashboard, metrics and discovery.

Three Cascadia-side fixes come first. Each was read from `crates/cascadia-engine-llamacpp/src/lib.rs` on `main` at `ec03cf5`:

| # | Cascadia today | Effect with `xe-serve` | Fix in Cascadia |
|---|---|---|---|
| 1 | Prompt-only requests to the child's `/v1/completions` send `n_predict`. | `xe-serve` reads `max_tokens` or `max_completion_tokens` and ignores `n_predict`, so the length limit is lost. | Send OpenAI `max_tokens`. |
| 2 | The automatic load deadline is 60 s plus 8 s per GiB of the model **file**. | An `xe-serve` model is a directory. A directory's own size rounds to 0 GiB, so the deadline stays at 60 s whatever the model size. A cold load from a slow disk can miss it. | Sum the file sizes inside the model directory. |
| 3 | The stream stall limit is 300 s, and the SSE reader skips every line that does not start with `data: `. | `xe-serve` sends `: keep-alive` comment lines while it works (`--sse-keep-alive-interval`, default 30 s). They do not reset the stall clock, so a prefill of hundreds of thousands of tokens can be cut off. | Count SSE comment lines as activity. |

---

## 7. Claim boundary

- This page makes no speed claim for Cascadia, alone or with `xe-serve`.
- `xe-serve` numbers in §2 come from the `v0.5.0` table in the [README](../README.md) and [`BENCHMARKS.md`](BENCHMARKS.md).
- `--moe-cache-slots` is experimental. It has no published speed or quality numbers.
- `--moe-host-gb` below the routed-expert size reads missing experts from the checkpoint. Output was bit-exact against the full pinned mirror on the two tested Qwen4 checkpoints; it is slower than the mirror and bounded by the disk. No speed numbers are published.

**Not tested:**

- Cascadia and `xe-serve` running together (the adapter does not exist yet).
- Qwen4-35B-A3B speed on Cascadia's CPU `sparse-moe` engine.
- Cascadia reading the shared `ngram_int8_row128.bin` end to end. Only its header was checked against the PR #203 reader rules.
- `xe-serve` on Windows or WSL2.
