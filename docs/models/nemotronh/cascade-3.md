# NemotronH / Cascade-3 (`30B-A3B`) focused playbook

> **Jump:** §1 Architecture & sampling contract · §2 Multi-user batching (`C=1..8`) & DFlash SSM cache (`v0.19.0`) · §3 Recipes & verified B70 receipts

## 1. Architecture & sampling contract (`src/nemotron_h_model.*`, `src/nemotron_h_dflash.*`, `src/nemotron_h_prefix_cache.hpp`)

- **52-layer hybrid Mamba-2 / GQA / MoE:** `23` Mamba-2 SSM layers + `6` GQA attention layers (`head_dim = 128`) + `23` MoE layers (`128E top-6`, `H = 2688`), supporting `xebit4_mixed` and native EXL3 (`mul1`).
- **Model-card real sampling:** **`T=1.0, top_p=0.95, top_k=0`** (nucleus sampling without `top_k`). `DenseBatchScheduler` uses opt-in GPU top-64 + softmax-mass readback (`has_top64_`) so `top_k = 0` avoids per-step full `131,072`-logit D2H readback during batched serving.
- **Native XML tool calling (Cascade-3):** full streaming and non-streaming support across OpenAI Chat, Anthropic Messages, and OpenAI Responses.

## 2. Multi-user batching (`C=1..16`) & DFlash SSM prefix cache (`v0.19.0`)

- **Continuous batching (`--max-concurrent 2..16`):** per-slot conv/SSM/KV arrays and 4 `0 B`-spill slot-indexed kernels (`nh_mamba_conv_silu_step_slots_bf16`, `nh_mamba_ssm_step_slots_bf16`, `nh_qkv_rope_store_slots_bf16`, `attn_gqa_bf16_d128_slots`). `8 slots add `+1.84 GiB` total VRAM (`+1.50 GiB` KV, `+0.37 GiB` Mamba state at `max_seq=33,000`; 16 slots double that) with `0.00%` `C=1` regression. Multi-row head steps replay recorded command lists keyed by the attention split-run pattern; `--no-graph` uses eager dispatch.
- **DFlash + `LineagePrefixCache` together (default ON) & verify graph replay (`v0.19.0`):** `drafter_ctx_pos` + `rewind_to(pos)` + `restore_for_dflash(...)` allow `--dflash` to reuse the `~46.8 MiB` SSM prefix cache across multi-turn conversations and shared system prompts (`--no-prefix-cache` rolls back cleanly). Exact `nh_mamba_ssm_rows128_bf16` verify scan + Level-Zero verify graph replay run by default (opt-in `XE_NH_SSM_CHECKPOINTS=1` trades `+368 MiB` for direct checkpoint commit).
- **INT8 DPAS prompt prefill (`v0.19.0`, `#396`):** dense projections use `qwen4_i8_row_w8a8_g128_prefill` (per-128 activation scales), routed experts use 128-pair W4A8 INT8 DPAS tiles (per-row scales, `~174 TOPS`), and gated RMSNorm fuses rotation + quantization (`18.6 → 6.6 ms` per 4K chunk). Verified against the real BF16-rounding noise floor across `1,928` teacher-forced positions (`mean KL 0.0085` vs `0.0079` BF16-rounding control, `NLL -0.0007`, DFlash-7 greedy `ndiff = 0`); byte-identical rollback `XE_NO_NH_W8A8_PREFILL=1` (`XE_NO_NH_MOE_W4A8=1` disables routed MoE W4A8 only).
- **Exactness (`ndiff = 0`):** verified bit-exact over HTTP across `C=8` concurrent vs `C=1` serial (`8/8` exact) and DFlash-7 vs serial (`6/6` prompts). Wave-2 `C=16` (`--max-concurrent 16 --no-prefix-cache --max-seq 8192`, `T=1.0, top_p=0.95, top_k=0, seed=42`, 16 concurrent requests vs solo) measured `0/16` mismatches; 16-slot load at 8K uses `17.55 GiB` weights + `0.75 GiB` K/V + `0.73 GiB` Mamba state + `0.90 GiB` scratch = `19.74 GiB` GPU alloc.
- **Wave-2 16-slot throughput (`1× B70`, 96 tok/request):** `C=1` `123.9 tok/s` decode; `C=8` `372.8 tok/s` aggregate wall (`51.3` per request); `C=16` `438.8 tok/s` aggregate wall (`31.5` per request), **+17.7% aggregate over C=8**. Multi-row step graph vs `--no-graph` at `C=16` was within noise (`3.56 vs 3.58 s` wall for one 16-request wave); graph is default, `--no-graph` rolls back.

## 3. Recipes & verified `1× Arc Pro B70` `v0.19.0` receipts (`T=1.0, top_p=0.95, top_k=0`, `n=3` medians)

```bash
# Multi-user serving (up to 8 concurrent users / agents — 2.89x throughput, 8/8 exact)
xe-serve serve --model ~/models/Nemotron-Labs-Cascade-3-30B-A3B-XeBit4 --max-concurrent 16 --port 8000

# Single-user low-latency with DFlash K=7 + default-ON SSM prefix cache
xe-serve serve --model ~/models/Nemotron-Labs-Cascade-3-30B-A3B-XeBit4 \
  --dflash ~/models/nemotron-h-dflash --dflash-k 7 --port 8000
```

| Scenario (`1× B70`, `n=3` medians) | Baseline (`main`) | Post-Fix `v0.19.0` | Delta / Parity |
|---|---:|---:|---|
| **`4K` prefill (INT8 DPAS `#396`)** | `7,512 tok/s` (`545.2 ms`) | **`16,381 tok/s`** (`250.1 ms`) | **`2.18×`** (KL `0.0085` vs `0.0079` ctrl; `XE_NO_NH_W8A8_PREFILL=1` rollback) |
| **`16K` prefill (INT8 DPAS `#396` + zero-SLM GQA `#373`)** | `6,816 tok/s` (`2,403.9 ms`) | **`14,121 tok/s`** (`1,160.2 ms`) | **`2.07×`** (`64K`: `5,357 → 9,081 tok/s`, **`1.70×`**) |
| **`C=8` aggregate throughput & median TTFT** | `125.11 tok/s` (`C=1`) · `0.0335 s` TTFT | **`361.07 tok/s`** · **`0.1770 s` med TTFT** | **`2.89×`** · **`8/8` exact** (`C=8` vs `C=1`) |

*Hardware scope: `1× Arc Pro B70` (`32 GB`). Native `B580`/`B50`/`B60` receipts not yet measured.*

- **Replay, instrumentation & multi-GPU audit (Thread 5):** `[TS-MBU]` covers serial (`step_body`) and batch (`chunk_body`/`step_rows`) linears, routed EXL3 MoE and `lm_head`. Cascade-3 DFlash uses `speculative_dflash_backoff(k_max)` (`break_even_backoff_config(k,0.35)` for `k>=4`, rollback `XE_SPEC_BACKOFF_LEGACY=1`) so 10–20% per-draft acceptance drafters stay active rather than cooling to `K=0`. Recorded decode graphs are keyed by attention split bucket (`graphs_[bucket][head]` serial; `slot_graphs_[bucket]` multi-slot) with `h_graph_tok_`/`h_graph_pos_` input staging and `imm_dirty_` sync bypass; `read_top64_and_mass_rows` runs one batched top-K plus per-row mass and one `sync()`. NemotronH has **no `--tp`/`--pp` support** (single-GPU only; `--max-concurrent 1..16`, multi-row head steps replay `slot_multi_graphs_` keyed by n and split-run pattern, DFlash verify stays 8 rows, `--dflash` serve without prefix cache caveats); adding TP/PP requires sharding Mamba state/KV arrays per rank and sharing `src/tp_collective.hpp`, not reusing Qwen4 TP2 assumptions.
