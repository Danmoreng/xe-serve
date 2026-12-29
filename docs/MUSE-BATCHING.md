# Muse Glimmer continuous batching

For a single GPU, the server can admit **two to 32 independent requests** across
native INT4 (`fractional_q4`), EXL3 (`mul1`), NVFP4, and BF16 checkpoints.
One worker owns the GPU. It shares target-model projections across decode rows,
batches DFlash proposals, projects accepted hidden-state rows together, and uses
fused multi-slot QK-norm/RoPE/KV-store and Split-KV FlashDecoding kernels
(`mg_qk_norm_*_batch*`, `mg_gqa_splitkv_s1_batch_*`) so attention and KV writes
execute in a single launch per layer regardless of slot count. Each request
keeps its own sampling state, position, global KV (INT4 or BF16), sliding
window, DFlash history, and output queue.

## Try it locally

Use an INT4 (`fractional_q4`) or EXL3 (`mul1`) target and matching DFlash-2
assistant. Set MODEL and DRAFT to their local directories. Start with a context
limit and slot count that fit the GPU.

```bash
./build/xe-serve serve --model "$MODEL" --kernels kernels \
  --served-model-name Muse-Glimmer-1.5-30B --host 127.0.0.1 --port 18189 \
  --max-seq 32768 --kv-quant int4 --no-vision --prefix-cache \
  --max-concurrent 16 --dflash "$DRAFT"
```

- The default of one slot keeps the existing server path. For multiple slots
  use one device, `--max-concurrent 2..32`, `--kv-quant int4|bf16`,
  automatic prefill chunk size, and no TP or PP.
- With the per-slot prefix cache, the scheduler prefers the free slot with
  the longest reusable text prefix. Without a hit it replaces a cached
  conversation below 1,024 tokens first, then the one that was idle longest.
  It estimates prefill work from the
  uncached suffix until the worker validates the cache hit. Use
  `--no-prefix-cache` to disable reuse.
- The context limit is **per slot**. KV memory grows with the configured slot
  count even if fewer clients arrive. Model weights are shared. For `5..16`
  slots the default SWA prefill chunk cap tightens to `2048` (`1024` for
  `17..32` slots) to keep SWA ring VRAM bounded.
- Omit both DFlash options for target-only batching. With an assistant and
  no explicit K, adaptive K scales with active decoders: `7, 3, 4, 3, 2, 1`
  for `1..6` active decoders (each joint proposal fits 16 rows including
  anchors), and automatically steps down to target-only (`K=0`) above `6`
  active decoders while `commit_batch` keeps each slot's DFlash context ring
  synchronized so DFlash resumes when concurrency drops. `XE_MUSE_C1_K` and
  `XE_MUSE_C2_K` set the limit for one and two active decoders (default 7, at
  most 15). An explicit
  `--dflash-k` supports `1..15` with `(K + 1) * max_concurrent <= 64`. The
  existing speculative backoff can temporarily disable drafts after repeated
  rejections.
- Use greedy decoding or sampling with top_k from 1 through 64.
  Presence, frequency and repetition penalties work with drafts, unless they
  can raise a logit (negative values, or `repetition_penalty` below 1).
  For those, structured output, logprobs, logit bias, or thinking
  budgets, use the single-slot server. Enabling
  `repetition_guard` or `max_generation_seconds` also requires one slot.
  The multi-slot server rejects these options at startup or with HTTP 400
  before a stream starts. Explicit false and zero remain valid.
- One prompt chunk can run between decode steps. A prompt that fits in one
  chunk may bypass a runnable long prompt once. A longer prompt with at most
  a quarter of the work left alternates chunks with it. The last chunk of a long
  prompt keeps its original priority. Long
  prefills can still increase inter-token latency. During active decode,
  a 4,096-row prefill chunk yields after 2,048 rows if at least 1,536 rows
  remain in that chunk. Subsequent chunks keep their original boundaries.
- When two multi-chunk requests compete for decode and prefill, the worker
  normally reserves as much decode time between chunks as the last chunk
  took, at least 100 ms and at most 1 s. If pending input
  reaches 128 rows per remaining output token of the closest-to-finished
  decoder, the worker favors finishing one prompt and allows 400 ms between
  chunks or up to 4 s after a prompt completes. These B70 heuristics trade
  time to first token for fewer pauses in active streams. Short answers may
  finish sequentially. The worker keeps decoding during these windows and
  immediately resumes prefill when no eligible decoder is writable.
  With at least 32768 input rows pending and the same pressure threshold,
  a new short decoder can also receive up to four seconds before the next
  large chunk. A 100 or 400 ms gap can be upgraded once. Further arrivals
  cannot extend a four-second window. A single image
  with at most 512 image tokens can use short-prompt priority if its whole
  prompt fits in one chunk. Larger image encodes wait for a normal turn.
  During a window, further single-chunk arrivals may run without extending
  it. After a bypass, the waiting long prompt gets the next eligible turn.
- A GPU error terminates
  the scheduler and fails outstanding jobs. Restart the server after a GPU fault.

## Mixed image and text requests

Remove `--no-vision` for checkpoints with embedded Muse vision weights. The
server loads one vision encoder for all slots. Allow room for the encoder and
temporary image buffers in addition to the KV pool. If the buffers for one image
do not fit, only that request fails; the other slots keep running. Check `/v1/capabilities`
for vision availability. Text-only checkpoints and `--no-vision` reject images.

The HTTP thread validates image geometry and ordered patch runs. Up to four
image requests can be preparing, waiting or prefilling at once (HTTP 503 when
full). For up to 8192 image tokens in total, the HTTP thread prepares all
images before opening a stream. Longer histories retain compressed bytes and
SHA-256 digests. The scheduler skips images covered by a verified prefix,
prepares only images needed by the next prefill chunk, and releases their
embeddings after the last overlapping chunk. A late image decode error can
therefore occur after streaming starts and fails only that request. The
processor's per-image limit, context window and HTTP size limits still apply.
Image preprocessing serializes full-resolution resize scratch. The GPU worker
runs at most one image per turn, then resumes ready decoders. One large image
can still pause other streams for seconds. At 262144 tokens per slot on
a 180 W B70 (4.0 bpw target and 5.0 bpw assistant), a 4096-token image
alongside three text clients reached about 27.5 GiB process VRAM and a
12.8 s gap between text events. Leave additional headroom for GPU scratch. Only the owning slot receives
image embeddings during prefill. Joint DFlash decode uses the resulting
per-slot history and requires no image inputs.

`--vision-image-cache-mb` limits the shared host embedding cache (default
512 MiB, zero disables it). Keys are SHA-256 digests of the original bytes
within one encoder. Active requests may retain embeddings after eviction until
the consuming prefill work finishes. The limit excludes active inputs and GPU scratch.
See `xe_serve_vision_image_cache_*` in `/metrics`. Hits and misses count
initial lookups. A queued miss can reuse another slot's completed encoding.

On Arc Pro B70, the encoder fuses the 1536-to-8960 FC1 projection with bias and
GELU for native BF16 weights in VRAM and at least 128 patch rows. It retains
both BF16 rounding steps. Older kernel packs use the separate operations.
Set `XE_MUSE_VIS_FUSED_FC1=0` to compare against that path. Disable the image
cache with `--vision-image-cache-mb 0` for repeated encoder measurements.

With a vision-enabled server and at least 8192 context tokens, run
`python3 tools/muse_batch_check.py /tmp/muse-images --vision --repeats 0`
to compare serial and concurrent greedy responses and check malformed PNG
handling before streaming.

## Check correctness and throughput

```bash
python3 tools/muse_batch_check.py /tmp/muse-batch --parity --repeats 5
```

The client uses a loopback server and stores timings, counts and hashes.
Use a fresh output directory for each variant. The parity probes use greedy
decoding to cover window boundaries, short outputs, slot reuse and an SSE
disconnect. For an independent reference, run the same coding probes against
an unmodified server with one slot and the same sampling settings, omitting
`--parity`. Use `--adaptive` for adaptive K, which can change the sampled
sequence as other requests arrive. Compare greedy hashes separately.

The timed waves use the first one to four distinct coding prompts, 384 output
tokens each, temperature 1, top-p 0.95, top-k 64, fixed per-request seeds and
reasoning off. Throughput divides total returned tokens by wall time from
first submission to last completion, including queueing and prefill. Per-client
decode rate is a separate metric. These probes do not assess coding quality.
