# How `xe-serve` Measures Speed and Quality Before a Release

Raw `tok/s` numbers are easy to bend without technically lying. Drop temperature from `1.0` to `0.7` (or `0.0`), turn thinking off, test on a 100-token prompt that repeats code already in context, shrink `--max-seq` to `32K` so wider scratch tiles fit, and the same GPU looks 40–100% faster overnight.

This page lists the exact speed, quality, and hardware checks a build has to pass before we publish release numbers.

## 1. Speed: never one number

Every regime stresses a different part of the card, so we measure and publish them separately:

- **Plain decode (`M=1`, drafter off) and bandwidth utilization (MBU).** This is the honest floor of the engine: no drafter luck, no prompt-copy tricks, no sampling variance. We measure active weights + KV bytes moved per token against the card's sustained GDDR6 ceiling (`~590 GB/s` on B70, `456` on B60/B580, `380` on B570, `224` on Pro B50) at real context depths, not only at `0K`.
- **Full-context prefill and decode curves.** Prefill and decode are swept across the usable window (`4K -> 32K -> 128K -> 256K+`, and `1M` where supported) on unique, uncached prompts (`prefix_cache_hits == 0`). Both engine-side prefill `tok/s` and served HTTP TTFT are checked, with `--max-seq` and `--prefill-chunk` stated next to the figure.
- **Speculative decoding under real model-card sampling.** Greedy (`temp=0`) is banned from speed headlines. Every published MTP, DFlash, Glimpse, or DSpark figure uses the model's real sampling settings (for example `T=1.0, P=0.95, K=20` on Qwen4, `n >= 3` seeds median). Because copying code or JSON accepts far more draft tokens than open prose or reasoning, we separate workloads and state thinking mode, drafter weights, mean accepted tokens per step, and whether prompt lookup is on.
- **Concurrency and tail latency under load.** Multi-user runs report aggregate `tok/s`, per-request median `tok/s`, TTFT, and inter-token latency (`p50`/`p99` TBT) — including decode `p99` TBT while another request is running a long prefill. Token counts come from server/tokenizer `usage`, never from SSE chunk counts.
- **Warm multi-turn prefix cache.** Cold Turn 1 TTFT vs warm Turn 2 TTFT (`cached_tokens / prompt_tokens`), including turns where a coding agent strips prior `<think>` blocks and multi-session RAM/NVMe spillover.
- **Memory footprint and offload honesty.** Actual GPU VRAM, pinned host RAM, free KV budget, and `VRAM / RAM / NVMe` MoE hit rates on non-repetitive text. `--vram-cap` runs on a larger card are always labeled `VRAM-cap sim on B70`, never passed off as native smaller-card silicon.

## 2. Quality and correctness: checked before speed counts

A faster kernel that drifts or breaks edge cases does not ship. Before any number goes into a release:

- **Hardened bit-exact parity (`ndiff = 0`, rule `XS-PAR-01`).** Never claim `ndiff = 0` from 1–4 short 64-token greedy prompts alone. Any kernel with `M==1` vs `M>1` or split-KV/tree-mask branches must prove raw FP32/BF16 bit invariance across `M=1,2,4,8,16`, cancellation impulses, and dual-sentinel (`0xdead`/`0xbabe`) OOB guards. End-to-end parity is gated via `tests/xe_exact_parity_harness.py` (20-case bank: `9` greedy + `11` real model-card `T>0` coupled-sampling across `>= 4` seeds, `96–256` tokens, **plus** the mandatory `--long-context --context-depths 8192,32768,65536,131072` depth ladder with anti-vacuous depth enforcement; both thinking OFF and ON, strictly matching `reasoning_content`, `content`, `completion_tokens > 0`, `finish_reason`, and cold `cached_tokens == 0` across `spec_vs_serial`, `graph_vs_eager`, `batch_vs_solo`, and `base_vs_candidate`), alongside prefix-cache restore, layer-sliced prefill, and multi-GPU (`--tp`, `--pp`, `--ep`, P2P + `XE_TP_NO_P2P=1`) checks. Any opt-in approximate path stays off by default and is labeled explicitly.
- **Multi-domain logit fidelity vs BF16 & hard discard of out-of-distribution activation quant (e.g. uncalibrated `W4A4`).** Any weight quant, KV quant, or prefill precision change is measured against the exact BF16/QAT reference across prose, coding, and reasoning prompts (mean KL, `kl_p99`, top-1/5/10 agreement, `pos0` excluded) using `tests/quality_gate_suite.py` plus live prompt-coherence checks, with a known-bad negative control to prove the check catches regressions. Never quantize activations below a checkpoint's declared QAT/training contract (for example `INT4` activations on an `INT4w/INT8a` or `BF16` model) to chase prefill TOPS: if an experimental lower-precision activation path degrades coherence, causes token drift, or triggers false refusals, **discard the path completely** — do not ship it as default, do not keep it as a footgun flag, and never publish its `tok/s`.
- **Long-context retrieval and loop checks.** Needle/passkey checks across depth (`5%`, `50%`, `95%` up to the claimed context limit) verify KV compression and sparse indexers still retrieve accurately, and long generations are checked for silent repetition loops or token-salad drift.
- **Tool calling and chat templates.** Supported families are checked token-for-token against their official `chat_template.jinja`, and streaming/non-streaming tool calls are tested across OpenAI Chat, Anthropic Messages (`/v1/messages`), and OpenAI Responses (`/v1/responses`).
- **Build-time and load-time safety gates.** Every dispatched OpenCL kernel must compile with `0 B` register spill on both `bmg_g21` and `bmg_g31` (`./kernels/build_all.sh`) and pass the runtime `zeKernelGetProperties().spillMemSize == 0` check, plus all static ABI/DMA/hygiene checks (`python3 tests/audit_static.py`) and CPU test suites (`python3 tests/cpu_suites.py`).

## 3. Run hygiene and disclosure

Every release table is built from same-binary A/B runs on a quiet GPU with an untimed warmup pass, locked device affinity, and thermal check (desktop compositors on the inference card are noted when present).

If a published number is missing any of these, treat it as incomplete:

1. Exact hardware and GPU count (native vs `VRAM-cap sim`)
2. Build / version and kernel pack SHA-256
3. Exact model checkpoint, quantization format / effective `bpw`, and KV dtype
4. Context depth (`--max-seq` and prompt length) and concurrency (`C`)
5. Sampling parameters (`temp`, `top_p`, `top_k`, seeds, sample count `n`), thinking state, and drafter / lookup flags

Anyone can run the same real-sampling suite on their own card and compare releases directly:

```bash
python3 tools/xe_release_bench.py run --model <dir> --profile standard --out before.json
# upgrade binary
python3 tools/xe_release_bench.py run --model <dir> --profile standard --out after.json
python3 tools/xe_release_bench.py compare before.json after.json
```

## 4. Release artifacts: always ship Linux and Windows

Every GitHub Release **must** attach prebuilt binaries for **both** supported desktop OSes alongside their `.sha256` checksums (automated by `.github/workflows/release-bundle.yml` and gated on every code PR by `windows-msvc-build` in `.github/workflows/ci.yml`):

1. **Linux x86_64:** `xe-serve-vX.Y.Z-linux-x86_64.tar.gz` + `.sha256` (packaged by `tools/package_release_bundle.sh`).
2. **Windows x86_64:** `xe-serve-vX.Y.Z-windows-x86_64.zip` + `.sha256` (packaged by `tools/package_release_bundle.ps1`, containing `bin/xe-serve.exe`, the verified kernel pack in `kernels/`, `LICENSE`, `NOTICE`, and `SHA256SUMS`).
3. **Kernel pack:** `xe-serve-kernels-vX.Y.Z.tar.gz` when kernels change, or the pinned compatible `KERNEL_PACK_VERSION` pack reused across patch releases (`tests/test_install_pack_pin.py`).
