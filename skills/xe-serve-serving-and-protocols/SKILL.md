---
name: xe-serve-serving-and-protocols
description: Use when touching HTTP serving, OpenAI Chat/Responses, Anthropic Messages, tool calling (#203/#119), reasoning splitters/thinking budgets, structured JSON grammar, Qwen4/Dense batch schedulers, GpuRequestGate, or /metrics.
---

# xe-serve serving and protocols

> **Jump:** §1 Surface map · §2 Anti-`408`, SSE, `SIGTERM` & schedulers · §3 Reasoning & thinking budgets · §4 Whole tool calling (`#203`/`#119`) · §5 Zero-alloc hot path & telemetry

All HTTP endpoints converge into **`prepare_openai_request` → `run_generation`** (`src/http_server.cpp`) — never fork tokenization, sampling, reasoning, tool parsing, structured output, or prefix caching per protocol.

## 1. Surface & file map

| Surface | Primary files | Key contracts |
|---|---|---|
| OpenAI Chat / Completions / discovery | `src/http_server.{hpp,cpp}` | `/v1/chat/completions`, `/v1/completions` (`#121` stop-seq logprob withholding), `/tokenize`, `/detokenize`, `/v1/models` (`#182` `meta.n_ctx`/modalities), `/v1/capabilities` (`v1`), opt-in residency unload/reload (`#194`), `/health`, `/metrics`. |
| Built-in Web UI (`/ui`, `/`) | `src/web_ui_asset.hpp`, `src/http_server.cpp` | Self-contained offline chat page served on the **same port** as the API (`GET /ui` and `GET /`), no external requests/CDNs/scripts. Streams `/v1/chat/completions` over SSE, shows reasoning/content separately, exposes T/top-p/max-tokens/thinking, token/tok-s/first-token status, and prompts for `--api-key` on 401 in-tab. The HTML page is public (`is_public_route`); every API route keeps auth. Startup banner prints `[http] Web UI: http://<host>:<port>/ui`. Tested in `tests/test_http_boundary_cpu.cpp`. |
| Anthropic & Responses APIs | `src/anthropic_api.hpp`, `src/responses_api.hpp`, `src/response_history.hpp` | `/v1/messages` (`toolu_` IDs, FNV-1a thinking sigs, `cache_control`), `/v1/responses` (`store: true` / `previous_response_id`, optional `--response-token-cache-mb` `#134`). |
| Tools, reasoning & budgets | `src/proto_common.hpp`, `src/gemma_tool_format.hpp`, `src/tool_loop_guard.hpp`, `src/tokenizer.*`, `src/thinking_budget.hpp` | `ToolCallStreamParser`, `--tool-loop-guard <0\|3..16>` (`#167`), `ReasoningSplitter`, `PromptReasoning`, `--thinking-token-budget` + `--thinking-budget-message default\|<text>\|none`. |
| Schedulers, gate & PD bridge | `src/main.cpp`, `src/dense_batch_scheduler.hpp`, `src/http_worker_pool.hpp`, `src/pd_http_bridge.hpp`, `src/qwen4_pd_adapter.hpp` | `Qwen4BatchScheduler` (`--prefill-layer-slice N`, `--repetition-guard` & `--max-generation-seconds` `#167`), `DenseBatchScheduler v2` (`Llama`/`Qwen3` `C=2..32` w/ live prefix, `Inkling-2` `C=2..16`, `NemotronH` `C=2..16` slot-indexed Mamba-2, `--log-requests`), strict FIFO `GpuRequestGate`, live `P4DX v1` (`--pd-role prefill\|decode`). |
| Structured output, GPU filter & telemetry | `src/structured_output.*`, `src/gpu_sampler_filter.hpp`, `src/http_metrics.hpp`, `src/http_observability.hpp`, `src/queue_wait_stats.hpp` | Zero-D2H `32 KiB` GPU grammar bitmask + sparse penalties + OpenAI `logit_bias` (`[-100,100]`), `XE_STRUCTURED_SPEC=1`, `X-Xe-*` headers, `--log-requests`. |

## 2. Anti-`408` timeouts, `15s` SSE, clean `SIGTERM` (`#140`) & schedulers

- **Timeouts & heartbeats:** `--header-timeout 60`, `--keep-alive-timeout 60`, `SO_RCVTIMEO`/`SO_SNDTIMEO = 60s`, `64 KiB` read buffer, TCP `SO_KEEPALIVE` (`30/10/3`), `--sse-keep-alive-interval 15s` (non-blocking drain), and mid-prefill layer-boundary disconnect cancellation on DeepSeek/GLM.
- **HTTP 400 vs SSE errors:** validate all inputs in `prepare_openai_request` (`--api-key` 401 before body read; `JsonParser::parse_document`; prompt/pool bounds) and return HTTP **400** before SSE headers. Post-header failures emit one protocol error event (no `[DONE]`) and bump `xe_serve_requests_failed_total`.
- **Gate, `SIGTERM` (`#140`) & dense batching:** `http_worker_pool.hpp` shares a lock-free signal flag across load + serving, shuts down strict-FIFO `GpuRequestGate` (cancelling disconnected waiters via `peer_disconnected(fd)` with zero `200 ms` polling) before stopping workers, and exits code `0`. `DenseBatchScheduler v2` supports `Llama`/`Qwen3` (`C=2..32`, live idle-slot prefix reuse), `Inkling-2` (`C=2..16`), and `NemotronH` (`C=2..16`, one Mamba-2 state per slot, bit-exact with serial decode, GPU top-64 nucleus rows), mid-stream disconnect cancellation, and `--log-requests`, while refusing `--prefix-cache-mb > 0`, `--dspark`, `--suffix-draft`, `--tp`, and `--pp` fail-closed.

## 3. Reasoning tags & thinking budgets (all 10 families)

- **Never interchange family tags:** `<|thinking|>`/`<|/thinking|>` (Muse Glimmer 1.5, 5-tier `reasoning_effort` `off|low|medium|high|xhigh`); `<think>`/`</think>` (Qwen4, Qwen3.5/3.8, DeepSeek, GLM-5.3, NemotronH/Cascade-3, Llama — once closed, later opens are literal); `[THINK]`/`[/THINK]` (NemoChonk Tekken v15); `<|channel>thought\n`/`<channel|>` (Gemma-4, reopens); `<|content_thinking|>`/`<|content_text|>` (Inkling-2).
- **`PromptReasoning` & multi-effort:** derived from final prompt token IDs (`Closed` vetoes close tag; `Unknown` refuses budgets with `400`). Multi-effort maps `off/low/high/xhigh` (and `[0..100]` on `deepseek_v41`); `--thinking-token-budget` + `--thinking-budget-message` is enforced or refused (`400`), never ignored.

## 4. Whole tool calling (`#203`, `#119`)

Prove token-for-token `chat_template.jinja` render parity + streaming/non-streaming parse across **Chat, Messages, and Responses** before `supports_tool_calling() == true` (`Muse Glimmer ATEM`, `ChatML/Qwen`, `Cascade-3 XML`, `Tekken v15`, `DeepSeek DSML` via `encode_spans_joined`, `Gemma`). Keep truncated `<tool_call>` blocks hit by `max_tokens` out of visible `content` (`#203`), distinguish control token IDs from literal `<tool_call>` strings inside JSON values (`#119`), preserve parameter key order (`JsonVal::key_order` for Tier-1 prefix hits), and reject `response_format` + `tools`/`stop` (`400`).

## 5. Zero-alloc hot path (`G3`), observability & matched serving benchmarks

Warm decode/sampler/grammar steps perform **0 heap allocations** (`tests/test_hot_path_zero_alloc_cpu.cpp`): share lazy `dfa_` + `CachedMask` (`Sparse <= 4096` / `FreeString` / `Dense <= 64`) on `JsonGrammar` (keep GPU `read_top64_and_mass` while `is_thinking()`); test wide JSON schemas (`#422` state cap) AND open objects (`additionalProperties: true`/omitted) with repeated keys so the closing `}` transition stays reachable (`#421`); use pre-resolved `MergeEntry` + `BpeWorkspace` in `Tokenizer`; use GPU top-64 + `min_p` or deferred-heap partial top-K (`top_k <= 256`, `36.7×` over `std::sort`); preserve distinct `X-Xe-Cache-*` / `X-Xe-Context-*` headers and bounded-cardinality `/metrics`.

- **Zero-flag serving:** a bare `xe-serve serve --model <dir>` (optionally `--host/--port/--served-model-name/--api-key`, plus `--device`/`--devices` topology selectors) applies the `doctor` hardware auto-profile via `is_bare_serve_command()` in `src/auto_profile.hpp`; explicit tuning flags always win and `--no-auto` restores literal defaults. Non-bare invocations are unchanged. Device-count awareness sizes VRAM/KV/context policy to the selected cards (`--device 0` = 1-GPU recipe, `--devices 0,1` / `--tp 2` = 2-GPU recipe); local DFlash/assistant sidecars are auto-discovered when present (MTP sidecars are noted, not auto-injected).
- **Matched serving benchmark discipline:** verify serving changes with `python3 tools/xe_matched_bench.py run --url http://127.0.0.1:8000/v1 --suite mixed,gsm8k,copy,context --out matched.json --md matched.md`. The headline is ONLY the cold 5-domain mixed suite (`T > 0`, median + pooled, per-domain); the 20-problem GSM8K-style suite and copy-lookup code-edit suite stay in separate labelled sections and never enter the headline; context points with `cached_tokens != 0` are marked invalid. Use `--auto-512` for the flagship identical protocol (`T=1.0, top_p=0.95, max_tokens=512, repeats=3, thinking on, copy lookup off`) with explicit `cached_tokens == 0` pass/fail checks. Use `tools/xe_matched_bench.py spec-proof --serial-url ... --spec-url ...` for greedy token `ndiff = 0`, seeded `T > 0` agreement, top-K logprob KL + JS divergence, speculative acceptance, and first-token total variation with a crisp PASS/FAIL table. Never report greedy (`T=0`) speeds as headlines; never add an `XE_*` env var when a default-on behavior plus a rollback flag suffices.

**CPU tests:** `test_hot_path_zero_alloc_cpu`, `test_http_boundary_cpu`, `test_http_observability`, `test_http_pool`, `test_protocols_and_agent`, `test_reasoning_splitter_cpu`, `test_thinking_budget_cpu`, `test_thinking_budget_families_cpu`, `test_tool_calling.py`, `test_tool_call_arg_order_cpu`, `test_dsv41_tokenizer.py`, `test_nemochonk_tokenizer.py`, `test_structured_output`, plus **`xe-serve-contracts §8`**.
