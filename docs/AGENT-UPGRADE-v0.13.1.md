# Agent & Operator Upgrade Guide — `xe-serve v0.13.1`

`v0.13.1` adds the first NemotronH inference path and opt-in CLI DFlash drafting for it, makes thinking budgets strict across every engine, and speeds up NemotronH/Qwen4 top-p sampling and NemotronH prefill. It does not change the Qwen4 card-picker recommendations, quantization tiers, or speculative-decoding contracts from `v0.13.0`.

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
2. **NemotronH is one GPU, one sequence.** `serve` accepts the four HTTP protocols but runs one generation at a time. Every request restarts the sequence at position 0; there is no cross-request Mamba state or prefix reuse. DFlash drafting is CLI-only: `serve` always decodes serially, and `serve` with `--dflash` is refused.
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

The figures below are `v0.13.1` release receipts measured on `1x B70`, one sequence at a time, on the `xebit4_mixed` conversion of `NVIDIA-Nemotron-3.5-Lightning-30B-A3B`. The hard-text DFlash row keeps the unrounded run values `105.77` and `120.40`; the changelog rounds them to `105.8` and `120.4`.

| Workload | Figure | Receipt |
|---|---|---|
| Card-sampling decode, empty context | `59.5 -> 116.1 tok/s` | `v0.13.1`, `1x B70`, median of 5 alternating runs against the CPU sampler; includes the sort-free fallback (the top-64 path alone measured `102.4` in the same runs) |
| Card-sampling decode, 4K context | `60.7 -> 110.2 tok/s` | `v0.13.1`, `1x B70`, median of 5 alternating runs against the CPU sampler; includes the sort-free fallback (the top-64 path alone measured `106.5` in the same runs) |
| Card-sampling decode, 16K context | `55.2 -> 95.5 tok/s` | `v0.13.1`, `1x B70`; measured before the sort-free fallback change and not re-measured |
| First batched prompt prefill, 4K | `139.4 -> 2,831 tok/s` | `v0.13.1`, `1x B70`, median of 5 runs, token-by-token -> batched |
| First batched prompt prefill, 16K | `129.5 -> 1,692 tok/s` | `v0.13.1`, `1x B70`, median of 5 runs, token-by-token -> batched |
| 4,096-row prompt chunks, 4K | `6,187 -> 7,184 tok/s` | `v0.13.1`, `1x B70`, `XE_SERVE_TS_PROFILE=1`, single run; comparison recorded for the move from 1,024-row to 4,096-row chunks |
| 4,096-row prompt chunks, 16K | `5,641 -> 6,510 tok/s` | `v0.13.1`, `1x B70`, `XE_SERVE_TS_PROFILE=1`, single run; comparison recorded for the move from 1,024-row to 4,096-row chunks |
| Greedy DFlash decode, `p2048/g128` chat prompt | serial `120.67` -> K3 `150.49`, K5 `168.37`, K7 `202.87 tok/s` | `v0.13.1`, `1x B70`, 230 W, median of 5 alternating runs; acceptance `54.9%`, `4.70` tokens per round |
| Card-sampling DFlash decode, `p2048/g128` chat prompt | serial `115.94` -> K7 `182.99 tok/s` | `v0.13.1`, `1x B70`, 230 W, median of 5 alternating runs, `temperature 1.0`, `top_p 0.95` |
| Hard-text DFlash decode, `p2048/g128` mixed technical text | serial `120.40` -> K7 `105.77 tok/s` | `v0.13.1`, `1x B70`, 230 W; acceptance `20.3%`, so this workload is slower with DFlash |
| HTTP, 1,122-token prompt | TTFT `369 ms` (CLI prefill `360 ms`), decode `114.9 tok/s` (CLI `115.0`) | `v0.13.1`, `1x B70`, 230 W, 2,800 MHz, model-card sampling `temperature 1.0`, `top_p 0.95`, thinking on, 256 tokens, streamed, median of 5 |
| HTTP, 8,794-token prompt | TTFT `3,932 ms` (CLI prefill `3,907 ms`), decode `109.1 tok/s` (CLI `109.4`) | `v0.13.1`, `1x B70`, 230 W, 2,800 MHz, model-card sampling `temperature 1.0`, `top_p 0.95`, thinking on, 256 tokens, streamed, median of 5 |

The decode improvement comes from reading the GPU top-64 plus the whole-row softmax mass for model-card sampling (`temperature 1.0`, `top_p 0.95`, no `top_k`) instead of copying and sorting all 131,072 logits on every token. The GPU path is used only when the draw is proven identical: the nucleus cut must be unchanged within the stated float-mass rounding bound, and an equal-weight token past the 64 boundary must not be able to enter the nucleus. A row with a NaN takes the full row. When the proof fails, the full-row fallback radix-sorts the weights for the running sum and cut, then comparison-sorts only the entries the nucleus keeps. The changelog records fallback at `11.6%` of steps empty and `5.3%` at 4K, `2,560` identical sampled tokens for the same seeds and unchanged greedy output.

The first batched-prefill implementation runs prompt tokens through each layer in chunks of up to 1,024 rows. Later `v0.13.1` entries move prompt attention to XMX, restage the SSM scan, widen the expert tiles, walk convolution tokens per channel and raise chunks to up to 4,096 rows. `--prefill-chunk 1` keeps the token-by-token path. The `v0.13.1` changelog's component receipts on `1x B70` are: attention GPU time `337 -> 15 ms` at 4K and `5,232 -> 240 ms` at 16K; SSM scan `114 -> 8.8 ms` per 1,024-token chunk; expert time `82 -> 68 ms` per 1,024-token chunk; convolution `6.4 -> 3.2 ms` per 1,024-token chunk.

Re-measured on the final merged `v0.13.1` binary (`1x B70`, same kernels as the release pack): greedy serial `119.70 tok/s` vs K7 `109.43 tok/s` on the hard-text prompt (acceptance `21.2%`, median of 5, output identical); K7 `180.30 tok/s` at 150 W on the chat prompt (acceptance `54.9%`, median of 5); a 4,488-token multi-chunk prompt `114.01 -> 158.68 tok/s` K7 (output identical); model-card sampling `117.01 tok/s` (median of 3); peak VRAM with the drafter `21.66 GiB`.

### C. Top-p sampling improvements beyond NemotronH

- CPU `top_p` sampling with `top_k 0` no longer sorts the whole vocabulary. The sampler radix-sorts only the 32-bit weights for the running sum and cut, then sorts only the entries the nucleus keeps. The changelog says the kept tokens, their order and every sum are bit-identical to the old sampler, with CPU-test comparisons against the old full sort.
- Qwen4 single-GPU serial decode with `top_k 0`, no penalties, no logprobs, no min-p and no structured output now uses the same GPU top-64 plus softmax-mass rule, falling back to the full row when the draw cannot be proven identical. `top_k 1..64` keeps its existing GPU top-k path; `top_k > 64`, `--tp`, MTP, DFlash-2 and `--max-concurrent > 1` keep the CPU sampler.
- Qwen4 receipt copied from the changelog: `v0.13.1`, `1x B70`, `Qwen4-35B-A3B XeBit4.9`, `temperature 1.0`, `top_p 0.95`, `top_k 0`, 256 tokens, median of 5 alternating runs: `41.7 -> 129.0 tok/s` on a 17-token prompt, `44.4 -> 123.0` at 1K and `50.1 -> 126.1` at 4K. The same seeds produced `3,840` sampled tokens identical to the CPU sampler, and greedy output was unchanged (`ndiff = 0`).

### D. `serve` on one GPU

NemotronH `serve` is the same single-GPU engine, not a batched server. The HTTP gate serializes generation. The changelog receipt checked on `1x B70` that:

- greedy HTTP output equals `--chat` output on 5 prompts;
- streamed and plain bodies are equal;
- same seeds gave the same text through HTTP and the CLI (10 of 10);
- 50 sequential mixed requests with two mid-stream disconnects and one mid-prefill disconnect leave the server idle, keep the same answer to a probe prompt and keep the same GPU allocation.

### E. NemotronH DFlash is CLI-only and exact in the measured runs

- Use it only on the CLI: `--dflash <drafter dir> --dflash-k 1..7`. The drafter proposes tokens, and the NemotronH target verifies every row. The changelog receipt says greedy output matched serial greedy in 45 of 45 runs, and card sampling (`temperature 1.0`, `top_p 0.95`) matched serial output for the same seeds in 120 of 120 runs.
- `--dflash` with `serve` is a startup error. The HTTP path is serial and must not silently ignore the drafter.
- `--prefix-cache`, a positive `--prefix-cache-mb`, `--max-concurrent > 1`, a missing or wrong-depth drafter, `--eval-seq-logits`, `--dflash-vocab-map` and `--dflash2` fail closed.
- Logprobs, `--dump-logits`, structured output and a thinking-budget request decode serially without loading the drafter. This keeps the request correct instead of applying DFlash to a path it cannot represent.
- Speed depends on acceptance. In the changelog measurement one K7 round costs `23.2 ms` (`5.9 ms` draft, `17.1 ms` verify, `0.2 ms` commit). That cost puts break-even at `25.7%` acceptance, so treat about `25%` as the practical cutoff.

### F. Thinking budgets are applied or refused on every engine

The direct OpenAI-shaped spellings are `thinking_token_budget`, `reasoning_budget`, `reasoning.budget_tokens`, `reasoning.max_tokens` and the `chat_template_kwargs` forms of the first two. Protocol translation maps Messages `thinking.budget_tokens` and Responses `reasoning.budget_tokens` / `reasoning.max_tokens` onto the same rule.

- On Llama/Qwen3-dense, Gemma-4, Qwen3.5 hybrid, Inkling-2 and NemotronH, a positive budget closes reasoning after `N` reasoning tokens with that family's close token (`</think>`, `<channel|>` or `<|content_text|>`).
- Qwen4 serve semantics are unchanged.
- `-1`, `0` and an absent field behave as before, with one fail-closed exception below.
- The starting state is read once from the final prompt token ids, not guessed from request flags. A raw completion or CLI prompt that already opened `<think>` starts the budget inside that block. An empty closed block counts as thinking-off only when nothing but whitespace and the request's tool-choice prefill follows it; an earlier turn's empty block no longer hides a later reasoning block. A prompt that stops inside the Gemma-4 open tag (`<|channel>` without the `thought\n` header) is ambiguous, so any explicit budget — `0` included — is HTTP 400.
- `gemma4_text` checkpoints now use the Gemma-4 family path everywhere instead of falling back to the generic chat template and `<think>` handling.
- If the serve path or vocabulary cannot enforce a positive budget, the response is HTTP 400 before any header, including with `stream: true`. Example: a Llama-3 vocabulary without single-token reasoning tags.
- A positive `--thinking-token-budget` that cannot be applied stops startup. The REPL now honors `--thinking-token-budget` on every supported engine; before `v0.13.1` it ignored the flag, including on Qwen4. A positive budget with `--prompt-ids` and no tokenizer now fails instead of being dropped.
- Speed limit copied from the changelog: a budgeted request on Gemma-4 (DFlash, MTP), Qwen3.5 (DFlash-2, MTP) and Inkling-2 (DSpark) and NemotronH (DFlash) decodes serially. Suffix drafting on these engines waits until the reasoning block has closed; on Gemma-4, where a new block can open, it stays off for the whole request.

---

## 4. NemotronH Fail-Closed Matrix

This table was checked against the `v0.13.1` integration-branch code, not copied from the release note alone.

| Feature or request | Behavior on NemotronH |
|---|---|
| `--max-concurrent > 1` | startup error: one GPU, one sequence only |
| `--tp` or `--pp` other than `1` | startup error |
| explicit `--prefix-cache` or positive `--prefix-cache-mb` | startup error: no Mamba state snapshots (`--prefix-cache-mb 0` is only the zero/no-op spelling) |
| CLI `--dflash` with a valid drafter | accepted, opt-in, one sequence; `--dflash-k` must be `1..7` |
| `--dflash` in `serve` | startup error: `serve` does not support DFlash and would otherwise ignore it |
| `--dflash` without an explicit drafter directory, a wrong-depth drafter, `--dflash-k` outside `1..7`, or `--dflash-vocab-map` | startup error |
| logprobs, `--dump-logits`, structured output, or a thinking-budget request with CLI `--dflash` | serial decode without loading the drafter |
| `--mtp-k > 0`, `--loop`, `--ngram-table` | startup error: those speculative paths are not supported |
| `--dflash2` or `--dspark` | startup error from the family/feature validation |
| `--suffix-draft` | startup error: the Mamba state cannot rewind a rejected draft |
| `--eval-seq-logits` | startup error: the engine has no sequence-logits path |
| `--lora` / `XE_LORA` | startup error |
| `--moe-cache-slots auto` or a positive slot count | startup error: every expert is resident (`off`/`0` is only the zero/no-op spelling) |
| non-BF16 KV (`--kv-dtype` other than `bf16`, or `--kv-quant`) | startup error |
| CLI `--image` | startup error: text-only model |
| non-empty OpenAI `tools` array, or Anthropic/Responses tool entries that translation keeps as OpenAI function tools | HTTP 400 before generation: tool calling is unavailable for `nemotron_h` |
| `tool` messages or assistant `tool_calls` | HTTP 400 before generation |
| `tool_choice` | a required/function tool choice without a non-empty translated tools array is HTTP 400; inert `auto`/`none` without tools is accepted because it requests no tool use. |
| OpenAI `image_url` content parts | HTTP 400 because this server is text-only |

---

## 5. Known Limits

- **Gemma-4 live prefix reuse can change greedy repeats.** Copied from the `v0.13.1` changelog: on Gemma-4 a repeated prompt that hits the live prefix cache (`X-Xe-Cache-Status: live`) can give different greedy output than the first, cold run. Measured on `v0.13.0` without a budget (`1x B70`, 12B XeBit4 + DFlash, 700 tokens): cold run about 616 reasoning tokens, both live repeats about 533. With `--no-prefix-cache`, three budget-32 runs were identical. Use `--no-prefix-cache` when greedy runs must repeat.
- **NemotronH DFlash can be slower on hard text.** Measured on `v0.13.1`, `1x B70`, 230 W, `p2048/g128` mixed technical text at K7: acceptance `20.3%`, decode `105.77 tok/s` with DFlash against `120.40 tok/s` serial. The round-cost measurement puts break-even at `25.7%` acceptance; treat about `25%` as the practical cutoff and use serial decode below it.
- **Do not use the 150 W engine-timed `182.38 tok/s` DFlash measurement as a cookbook comparison.** The cookbook's `186.61 tok/s` is client-side. The measurement spans differ, so this guide makes no "faster than the cookbook" claim.
- NemotronH has no prefix cache, no serve-time speculative decoding, no MTP/loop/n-gram/suffix drafting, no multi-slot batching, no tensor/pipeline parallelism, no LoRA path and no vision path in this release.
- Anthropic/Responses translation still replaces or drops some unsupported content (images on text-only servers, documents, some unknown blocks, several tool/reasoning fields). Use `/v1/chat/completions` when exactness of the request matters.
- NemotronH `mtp.*` tensors are not part of the `xebit4_mixed` inference format.
- This guide makes no NemotronH quality claim and no speed claim on B570, B580, B50, B60 or B65; the only speed receipts above are the cited `1x B70` changelog measurements.

---

## 6. Verification Pointers

Relevant CPU coverage in this checkout:

- `tests/test_nemotron_h_config_cpu.cpp` — published Lightning geometry and fail-closed config parsing.
- `tests/test_nemotron_h_layout_cpu.cpp` — exact tensor inventory, dtype, shape and quantization declarations.
- `tests/test_nemotron_h_ref_cpu.cpp` — CPU reference math.
- `tests/test_nemotron_h_chat_cpu.cpp` — chat-template token ids against the oracle fixture (needs a NemotronH model directory).
- `tests/test_nemotron_h_cli_cpu.cpp` — CLI validation, the `serve` DFlash refusal, serial bypasses, prompt chunks and round depth.
- `tests/test_nemotron_h_dflash_cpu.cpp` — drafter config validation and the checkpoint-scoped plain-RoPE override.
- `tests/test_nemotron_h_logit_gate_cpu.py` — the 5-prompt logit-gate manifest and threshold rules.
- `tests/test_sampler_nucleus_topk_cpu.cpp` — GPU top-64/top-p equivalence, tie and mass-rounding refusal cases.
- `tests/test_thinking_budget_families_cpu.cpp`, `tests/test_thinking_budget_cpu.cpp` and `tests/test_http_boundary_cpu.cpp` — budget application/refusal and protocol boundary behavior.

GPU-specific NemotronH checks are `tests/test_nemotron_h_moe_gpu.cpp`, `tests/test_nemotron_h_ops_gpu.cpp`, `tests/test_nemotron_h_verify_gpu.cpp` and `tests/test_nemotron_h_logit_gate.py`; they are not part of the CPU-only suite.

Older upgrade hops remain available in [`docs/AGENT-UPGRADE-v0.13.0.md`](AGENT-UPGRADE-v0.13.0.md), [`docs/AGENT-UPGRADE-v0.12.0.md`](AGENT-UPGRADE-v0.12.0.md) and [`docs/AGENT-UPGRADE-v0.11.1.md`](AGENT-UPGRADE-v0.11.1.md).
