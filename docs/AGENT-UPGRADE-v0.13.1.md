# Agent & Operator Upgrade Guide — `xe-serve v0.13.1`

`v0.13.1` adds the first NemotronH inference path and makes thinking budgets strict across every engine. It does not change the Qwen4 card-picker recommendations, quantization tiers, or speculative-decoding contracts from `v0.13.0`.

---

## 1. Upgrade Commands

### Native Linux

```bash
cd /path/to/xe-serve
git pull --ff-only && ./install.sh --install-bin
```

### Docker

```bash
docker pull ghcr.io/sergiiob/xe-serve:v0.13.1
```

---

## 2. Read This First

1. **NemotronH inference is `xebit4_mixed` only.** A checkpoint of `NVIDIA-Nemotron-3.5-Lightning-30B-A3B` converted to `xebit4_mixed` loads. The BF16 release, GPTQ checkpoints, the `gptq_sym4_g64` repack and the unmodified `nvfp4_modelopt` release fail closed because they have no GPU path. Convert from BF16 with `python3 tools/quantize_nemotron_h_xebit4.py quantize SRC OUT` (format contract: [`docs/QUANTIZING-MODELS.md`](QUANTIZING-MODELS.md) section 1.7).
2. **NemotronH is one GPU, one sequence.** `serve` accepts the four HTTP protocols but runs one generation at a time. Every request restarts the sequence at position 0; there is no cross-request Mamba state or prefix reuse.
3. **Thinking budgets are never silently dropped.** If a positive budget cannot be enforced, the request is refused with HTTP 400 before any response header. An impossible startup default also stops the CLI/REPL instead of being ignored.

---

## 3. What Changed in `v0.13.1`

### A. NemotronH Lightning 30B-A3B XeBit4 loads

- `model_type: nemotron_h` now selects `src/nemotron_h_model.*` for an exact `xebit4_mixed` checkpoint declaration. The engine runs the Mamba-2, attention and MoE layers on one Arc GPU.
- The checkpoint parser is fail-closed: unknown config fields, a mismatched layer schedule, a different quantization recipe, missing or unexpected tensors, wrong dtypes and wrong shapes are rejected.
- `--chat` renders the checkpoint's own chat template through the C++ implementation. The template is accepted only by SHA-256 from `chat_template.jinja` or `tokenizer_config.json`; a missing or different template is refused. Thinking is on by default, `--no-think` emits an empty closed think block, and earlier assistant turns keep only the text after their last `</think>`.
- `serve` exposes OpenAI chat/completions, Anthropic Messages and Responses. `<think>...</think>` output is split into `reasoning_content` (Messages: `thinking` blocks), and the thinking-budget fields close the block after the requested number of tokens.
- A prompt too long for `--max-seq` is refused with HTTP 400 `context_length_exceeded` before any header. Because the engine restarts at position 0 for every request, `--max-seq` is the whole admission limit.

### B. NemotronH speed receipts carried in the changelog

Every figure below is copied from the `v0.13.1` changelog and was measured on `1x B70`, one sequence at a time, on the `xebit4_mixed` conversion of `NVIDIA-Nemotron-3.5-Lightning-30B-A3B`.

| Workload | Figure | Receipt |
|---|---|---|
| Card-sampling decode, empty context | `59.7 -> 102.9 tok/s` | `v0.13.1`, `1x B70`, median of 5 alternating runs |
| Card-sampling decode, 4K context | `60.9 -> 106.5 tok/s` | `v0.13.1`, `1x B70`, median of 5 alternating runs |
| Card-sampling decode, 16K context | `55.2 -> 95.5 tok/s` | `v0.13.1`, `1x B70`, median of 5 alternating runs |
| Prompt prefill, 4K | `139.4 -> 2,831 tok/s` | `v0.13.1`, `1x B70`, median of 5 runs, token-by-token -> batched |
| Prompt prefill, 16K | `129.5 -> 1,692 tok/s` | `v0.13.1`, `1x B70`, median of 5 runs, token-by-token -> batched |
| HTTP, 1,122-token prompt | TTFT `369 ms` (CLI prefill `360 ms`), decode `114.9 tok/s` (CLI `115.0`) | `v0.13.1`, `1x B70`, 230 W, 2,800 MHz, model-card sampling `temperature 1.0`, `top_p 0.95`, thinking on, 256 tokens, streamed, median of 5 |
| HTTP, 8,794-token prompt | TTFT `3,932 ms` (CLI prefill `3,907 ms`), decode `109.1 tok/s` (CLI `109.4`) | `v0.13.1`, `1x B70`, 230 W, 2,800 MHz, model-card sampling `temperature 1.0`, `top_p 0.95`, thinking on, 256 tokens, streamed, median of 5 |

The decode improvement comes from reading the GPU top-64 plus the whole-row softmax mass for model-card sampling (`temperature 1.0`, `top_p 0.95`, no `top_k`) instead of copying and sorting all 131,072 logits on every token. If the top-p set is wider than 64 tokens, the engine falls back to the full row. The changelog records fallback at `8-14%` of steps on two prompts, `3,840` identical sampled tokens for the same seeds and unchanged greedy output.

The prefill improvement comes from batching prompt tokens through each layer in chunks of up to 1,024 rows. `--prefill-chunk 1` keeps the token-by-token path.

### C. `serve` on one GPU

NemotronH `serve` is the same single-GPU engine, not a batched server. The HTTP gate serializes generation. The changelog receipt checked on `1x B70` that:

- greedy HTTP output equals `--chat` output on 5 prompts;
- streamed and plain bodies are equal;
- same seeds gave the same text through HTTP and the CLI (10 of 10);
- 50 sequential mixed requests with two mid-stream disconnects and one mid-prefill disconnect leave the server idle, keep the same answer to a probe prompt and keep the same GPU allocation.

### D. Thinking budgets are applied or refused on every engine

The direct OpenAI-shaped spellings are `thinking_token_budget`, `reasoning_budget`, `reasoning.budget_tokens`, `reasoning.max_tokens` and the `chat_template_kwargs` forms of the first two. Protocol translation maps Messages `thinking.budget_tokens` and Responses `reasoning.budget_tokens` / `reasoning.max_tokens` onto the same rule.

- On Llama/Qwen3-dense, Gemma-4, Qwen3.5 hybrid, Inkling-2 and NemotronH, a positive budget closes reasoning after `N` reasoning tokens with that family's close token (`</think>`, `<channel|>` or `<|content_text|>`).
- Qwen4 serve semantics are unchanged.
- `-1`, `0` and an absent field behave as before, with one fail-closed exception below.
- The starting state is read once from the final prompt token ids, not guessed from request flags. A raw completion or CLI prompt that already opened `<think>` starts the budget inside that block. An empty closed block counts as thinking-off only when nothing but whitespace and the request's tool-choice prefill follows it; an earlier turn's empty block no longer hides a later reasoning block. A prompt that stops inside the Gemma-4 open tag (`<|channel>` without the `thought\n` header) is ambiguous, so any explicit budget — `0` included — is HTTP 400.
- `gemma4_text` checkpoints now use the Gemma-4 family path everywhere instead of falling back to the generic chat template and `<think>` handling.
- If the serve path or vocabulary cannot enforce a positive budget, the response is HTTP 400 before any header, including with `stream: true`. Example: a Llama-3 vocabulary without single-token reasoning tags.
- A positive `--thinking-token-budget` that cannot be applied stops startup. The REPL now honors `--thinking-token-budget` on every supported engine; before `v0.13.1` it ignored the flag, including on Qwen4. A positive budget with `--prompt-ids` and no tokenizer now fails instead of being dropped.
- Speed limit copied from the changelog: a budgeted request on Gemma-4 (DFlash, MTP), Qwen3.5 (DFlash-2, MTP) and Inkling-2 (DSpark) decodes serially. Suffix drafting on these engines waits until the reasoning block has closed; on Gemma-4, where a new block can open, it stays off for the whole request.

---

## 4. NemotronH Fail-Closed Matrix

This table was checked against the `v0.13.1` integration-branch code, not copied from the release note alone.

| Feature or request | Behavior on NemotronH |
|---|---|
| `--max-concurrent > 1` | startup error: one GPU, one sequence only |
| `--tp` or `--pp` other than `1` | startup error |
| explicit `--prefix-cache` or positive `--prefix-cache-mb` | startup error: no Mamba state snapshots (`--prefix-cache-mb 0` is only the zero/no-op spelling) |
| `--dflash`, `--mtp-k > 0`, `--loop`, `--ngram-table` | startup error: speculative decoding is not supported |
| `--dflash2` or `--dspark` | startup error from the family/feature validation |
| `--suffix-draft` | startup error: the Mamba state cannot rewind a rejected draft |
| `--lora` / `XE_LORA` | startup error |
| `--moe-cache-slots auto` or a positive slot count | startup error: every expert is resident (`off`/`0` is only the zero/no-op spelling) |
| non-BF16 KV (`--kv-dtype` other than `bf16`, or `--kv-quant`) | startup error |
| CLI `--image` | startup error: text-only model |
| non-empty OpenAI `tools` array, or Anthropic/Responses tool entries that translation keeps as OpenAI function tools | HTTP 400 before generation: tool calling is unavailable for `nemotron_h` |
| Anthropic server tools without `input_schema`, and Responses tool types other than `function`/`custom` | **not fail-closed as tools:** protocol translation skips them with a warning before family validation; if nothing else is kept, no tool-calling refusal occurs |
| `tool` messages or assistant `tool_calls` | HTTP 400 before generation |
| `tool_choice` | a required/function tool choice without a non-empty translated tools array is HTTP 400; inert `auto`/`none` without tools is accepted because it requests no tool use. Responses object types other than `function`/`custom` are treated as `auto` with a warning. |
| OpenAI `image_url` content parts | HTTP 400 because this server is text-only |
| Anthropic `image` blocks and Responses `input_image` | **not fail-closed in `v0.13.1`:** protocol translation replaces them with the text placeholder `[image omitted: model is text-only]`. Do not rely on image inputs being rejected on those two protocols. |

---

## 5. Known Limits

- **Gemma-4 live prefix reuse can change greedy repeats.** Copied from the `v0.13.1` changelog: on Gemma-4 a repeated prompt that hits the live prefix cache (`X-Xe-Cache-Status: live`) can give different greedy output than the first, cold run. Measured on `v0.13.0` without a budget (`1x B70`, 12B XeBit4 + DFlash, 700 tokens): cold run about 616 reasoning tokens, both live repeats about 533. With `--no-prefix-cache`, three budget-32 runs were identical. Use `--no-prefix-cache` when greedy runs must repeat.
- NemotronH has no prefix cache, no speculative decoding, no multi-slot batching, no tensor/pipeline parallelism, no LoRA path and no vision path in this release.
- NemotronH `mtp.*` tensors are not part of the `xebit4_mixed` inference format.
- This guide makes no NemotronH quality claim and no speed claim on B570, B580, B50, B60 or B65; the only speed receipts above are the cited `1x B70` changelog measurements.

---

## 6. Verification Pointers

Relevant CPU coverage in this checkout:

- `tests/test_nemotron_h_config_cpu.cpp` — published Lightning geometry and fail-closed config parsing.
- `tests/test_nemotron_h_layout_cpu.cpp` — exact tensor inventory, dtype, shape and quantization declarations.
- `tests/test_nemotron_h_ref_cpu.cpp` — CPU reference math.
- `tests/test_nemotron_h_chat_cpu.cpp` — chat-template token ids against the oracle fixture (needs a NemotronH model directory).
- `tests/test_thinking_budget_families_cpu.cpp`, `tests/test_thinking_budget_cpu.cpp` and `tests/test_http_boundary_cpu.cpp` — budget application/refusal and protocol boundary behavior.

GPU-specific NemotronH tests are `tests/test_nemotron_h_moe_gpu.cpp` and `tests/test_nemotron_h_ops_gpu.cpp`; they are not part of the CPU-only suite.

Older upgrade hops remain available in [`docs/AGENT-UPGRADE-v0.13.0.md`](AGENT-UPGRADE-v0.13.0.md), [`docs/AGENT-UPGRADE-v0.12.0.md`](AGENT-UPGRADE-v0.12.0.md) and [`docs/AGENT-UPGRADE-v0.11.1.md`](AGENT-UPGRADE-v0.11.1.md).
