# Agent & Operator Upgrade Guide — `xe-serve v0.11.1`

> **Patch Release (`v0.11.0` -> `v0.11.1`):** code-only. `v0.11.1` uses the `v0.11.0` kernel pack unchanged (`75` files / `25` modules); no kernel-pack migration is required when upgrading from `v0.11.0`.

---

## 1. Upgrade Commands

### Native Linux
```bash
cd /path/to/xe-serve
git pull --ff-only
./install.sh --install-bin
xe-serve --version                  # xe-serve 0.11.1
```

### Docker (Official GHCR Image)
```bash
docker pull ghcr.io/sergiiob/xe-serve:v0.11.1
```

---

## 2. What Changed in `v0.11.1`

### A. Cross-engine logits evaluation and quality gate
- `--eval-seq-logits` now supports Qwen3 hybrid and Gemma 4 in addition to Qwen4 single-GPU and tensor-parallel runs. The output remains the same FP16 row-logits format.
- `tests/quality_gate_suite.py` combines a zero-GPU CPU self-test, exact FP32 KL / delta-PPL / Top-1 / Top-5 comparison of two logits binaries, and a live HTTP battery for structured JSON extraction, multi-depth NIAH retrieval, tool calling, and reasoning-tag leaks.

### B. Unified KV-pool failure handling (Issues `#71`-`#74`)
VMEM bookkeeping is serialized; TP/PP prefix restore reserves capacity before rank threads start; oversized prompts are rejected at admission; allocation pressure fails only the request that needs pages; other requests continue. Startup logs pooled-token capacity, `/health` reports total VRAM plus `vram_kv_pool_gib`, and failures increment `xe_serve_kv_pool_exhausted_total`.

### C. Gemma 4 repeated reasoning channels (PR `#69`)
Every `<|channel>thought ... <channel|>` block is structural. Repeated blocks route to `reasoning_content`, empty repetitions are suppressed, split control tokens remain buffered, and orphaned close markers do not leak into `content`.

### D. Structured speculative decoding (`XE_STRUCTURED_SPEC=1`, opt-in)
`response_format` (`json_object` / `json_schema`) can use exact grammar-constrained speculative verification for `--dflash`, `--mtp-k`, and `--suffix-draft` on Qwen4, Qwen3.5/3.8 hybrid, and Gemma 4. CPU parity covers `2,304` runs / `141,776` tokens with `ndiff = 0`; it remains opt-in because live GPU A/B measurement was not part of the release receipt.

---

## 3. Release Verification Receipt (`2× Arc Pro B70`)

- `tests/release_smoke_matrix.py --tp2`: all functional checks passed, `ndiff = 0` against the `v0.11.0` binary.
- Greedy output identical to `v0.11.0` on 8 prompts in each of MTP, DFlash-2, and TP=2.
- Serial short-prompt prefill medians on one B70: `1000.7 tok/s` (`v0.11.0`, `n=8`) vs `999.9 tok/s` (`v0.11.1`, `n=10`); both versions had slow outliers near `700 tok/s`.
- Forced KV-pool exhaustion: one request returned the pool error, the other completed, and the server stayed up.
- Not tested in the release receipt: reproduction of the original `#71` crash, B50/B60/B65 native silicon, and live structured speculative decoding.

---

## 4. Upgrade Chain

For operators moving from `v0.10.0` to `v0.12.0`, read the hops in order: [`v0.11.0`](AGENT-UPGRADE-v0.11.0.md) -> `v0.11.1` -> [`v0.12.0`](AGENT-UPGRADE-v0.12.0.md). `v0.11.1` is a patch hop; `v0.12.0` replaces the kernel pack.
