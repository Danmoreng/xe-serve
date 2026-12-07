# Two-stage pipeline parallelism for giant MoE on 2 x B70 (design)

Design for `--pp 2` in xe-serve, aimed at `Qwen3.8-Flash-Next` (180B total, 120.8B routed) on two Arc Pro B70 cards with 60 GiB of host RAM. The `--pp N` engine (P1, P2) is implemented and was run live on Qwen4-35B-A3B XeBit4.3 (section 9) and on Qwen3.8-Flash-Next-XeBit3 (sections 11-13). The Flash-Next numbers in sections 3-5 remain models, written before a Flash-Next checkpoint was loadable on the test host. The checkpoint has since shipped (`SergiioB/Qwen3.8-Flash-Next-XeBit3`) and ran end to end in `v0.7.0` (sections 11 and 13); `v0.7.1` added native vision. Every number is labeled **measured**, **[I]** (inferred from arithmetic on stated inputs) or **assumed**. The arithmetic is reproducible from the script in the last section.

## 1. Status

| Goal | Ready | Missing |
|---|---|---|
| Kernels for the Flash-Next geometry | Yes. E=512, top_k=10, I=640, H=2560 kernels are complete, 0 B spill on `bmg_g21` and `bmg_g31` (`docs/QWEN38-FLASH-NEXT-PORT-CHECKLIST.md`, section D), and run end to end under the published checkpoint since `v0.7.0` (sections 11 and 13) | None known for this geometry |
| `--pp N` engine | Yes (P1, P2). Layer-range stages, balanced auto split or `--pp-split`, P2P hop with pinned-host fallback, resident weights or the 3-tier MoE cache. `--pp 2` against `--pp 1` gives identical tokens and logits on Qwen4-35B-A3B XeBit4.3 (section 9) | P3 two windows; layer-major prefill, MTP, DFlash and `--loop` are rejected under `--pp` |
| Hop transport | Yes. P2P copy measured: 9.5 us mean for 16 KiB (M=1, H=2048), 650 us for 8 MiB (M=512, 12.9 GB/s); the 20 KiB hop at H=2560 measures about 10 us at M=1 (section 11) | The H=2560 hop at M > 1 not measured; it moves the same way (inferred) |
| XeBit3 fully resident on 2 x 30.3 GiB | Yes, **measured** (sections 11 and 13): 25.4 and 26.0 GiB allocated per card at `--max-seq 8192`, 4.3 GiB free on the fuller card; 28.45 and 28.98 GiB at the full `256K` (`262,144`) BF16 KV, 26.97 and 27.51 GiB with `--kv-quant int8` | MTP not run (rejected under `--pp`) |
| XeBit4.3 | No. 20.9 percent of the experts must live in host RAM **[I]** | Residency work (Track B v2) and a measured miss rate |
| Drafter for Flash-Next | MTP head only | No DFlash drafter exists for this model |
| Blog or paper claim | The numbers exist: PP2 plain decode **measured** at 72.4 tok/s (`--max-seq 8192`, section 11) and at 70.89 tok/s (`0K`) through 44.00 tok/s (`256K`) in section 13 (`v0.7.0`) | Accuracy against the BF16 model; MTP; a run from a second host (none reported so far) |
| Upstream PR | No | Engine work is xe-serve-only; the kernel changes are the PR candidates |

## 2. What PP=2 is, in one picture

```
token t -> [GPU 0: layers 0..23] --20 KiB hop--> [GPU 1: layers 24..47] -> logits
              24 x (HC, attn/GDN, MoE)                 24 x (HC, attn/GDN, MoE)
```

The state that crosses the card boundary is the hyper-connection residual: 4 streams x H x 2 bytes = 4 x 2560 x 2 = **20,480 B (20 KiB) per token**. A verify step of M tokens moves M x 20 KiB (M=8: 160 KiB). At 14.32 GB/s (measured) that is 1.4 us for M=1 and 11.4 us for M=8 on the wire. The fixed hop latency (10-25 us, **[I]**) dominates. One hop per step.

Tensor parallelism (TP=2) splits every layer across both cards and needs one all-reduce per layer: **48 per token**. Each all-reduce moves M x H x 2 B (5 KiB at M=1) but needs a round trip, so its cost is two latencies: 48 x 2 x (10-25 us) = 1.0-2.4 ms per step **[I]**.

## 3. VRAM and RAM budget

Inputs. Routed parameters: 48 layers x 512 experts x 3 x 2560 x 640 = **120,795,955,200**; 4,915,200 weights per expert. VRAM per card: **30.30 GiB** (Level Zero, measured). Non-expert VRAM per card is taken from the XeStrata IQ3_S run (`docs/qwen38-flash-next/QWEN38-FLASH-NEXT-XESTRATA.md`: dashboard usage 27.7 / 31.7 GiB, expert cache 22.14 / 24.51 GiB): **5.56 GiB on GPU 0 and 7.19 GiB on GPU 1**, which includes dense weights, int8 KV at 262,144 tokens, MTP and scratch. xe-serve's own footprint is **assumed** equal until measured (section 11 measured 2.88 GiB of non-expert weights, twice this figure). Bits per weight: XeBit3 = 3 bits + a 16-bit scale per 64 K-elements = **3.25**; XeBit4.3 uses its label, **4.3**. PLE table: 25.6 GiB in host RAM. Host RAM: 60.7 GiB (engine memory guard in the XeStrata run).

| | XeBit3 (3.25 b/w) | XeBit4.3 |
|---|---|---|
| Bytes per expert | 1.904 MiB | 2.520 MiB |
| All routed experts | 45.70 GiB | 60.47 GiB |
| GPU 0 resident slots (of 12,288) | 12,288 (100.0 percent), 1.89 GiB free | 10,054 (81.8 percent), 0 free |
| GPU 1 resident slots (of 12,288) | 12,288 (100.0 percent), **0.26 GiB free** | 9,392 (76.4 percent), 0 free |
| Offloaded to host RAM | 0 | 5,130 slots = 12.62 GiB (20.9 percent) |
| Host RAM in use (PLE + offload) | 25.6 GiB | 38.2 GiB of 60.7 GiB |
| Cold expert reads per token, uniform routing | 0 | 100.2 (of 480) = 265 MB |
| Time for those reads at 14.32 GB/s | 0 | 18.5 ms, caps decode at about 54 tok/s **[I]** |

Reading the table. XeBit3 fits with no offload and almost no slack on GPU 1. A longer context or a larger MTP head does not fit without moving layers (a 25/23 split moves one layer's 0.95 GiB). XeBit4.3 needs offload, and uniform routing is the pessimistic bound: real routing reuses hot experts, so the miss rate is lower. The measured miss rate is the number that decides XeBit4.3, and nobody has it yet.

The XeStrata run kept every expert of IQ3_XXS resident (24,576 of 24,576 slots) and 24,488 of IQ3_S. That is the same shape as XeBit3 here.

## 4. PP=2 against TP=2 against XeStrata

Step-time model, **[I]**: `T(M) = (dense 1.43 GiB + 48 x (U(M) + 1) x expert bytes) / BW_eff`, with `U(M)` the unique routed experts per layer at M tokens under uniform routing (U(1)=10, U(5)=48.1, U(8)=74.7), `+1` for the shared expert, and `BW_eff` the sustained read bandwidth. 300 GB/s is the best measured kernel rate (decode pre-rotation kernels); 500 GB/s is an upper guess (82 percent of the 608 GB/s card peak). Weights are resident.

| b/w | BW_eff GB/s | M | One card, ms | PP2 sequential, ms | PP2 two windows, ms | TP2, ms |
|---|---|---|---|---|---|---|
| 3.25 | 300 | 1 | 8.63 | 8.66 | n/a | 6.73 |
| 3.25 | 300 | 5 | 20.80 | 20.83 | 17.70 | 12.89 |
| 3.25 | 500 | 1 | 5.18 | 5.21 | n/a | 5.01 |
| 3.25 | 500 | 5 | 12.48 | 12.51 | 10.64 | 8.73 |
| 4.3 | 300 | 1 | 9.77 | 9.79 | n/a | 7.30 |
| 4.3 | 500 | 5 | 15.52 | 15.55 | 12.57 | 10.25 |

How to read it.

1. **PP2 does not add bandwidth for one stream.** The stages run one after the other, so M=1 costs the same as one card plus the hop. PP2 wins against one card because the weights fit, not because two cards work at once.
2. **Two windows help only when step cost grows with M.** Splitting M tokens into two windows lets stage 0 start window 2 while stage 1 finishes window 1 (XeStrata's `--pipeline-windows 2`). With E=512 the expert bytes grow almost linearly with M (U(5)/U(1) = 4.8), so the window split cuts a step by 15 percent at M=5. It adds nothing at M=1.
3. **TP2 has the better single-stream step time on paper** (6.73 against 8.66 ms at M=1, 300 GB/s). It is the harder port: the fused all-reduce kernels are written for H=2048, the guard rejects `hidden_size != 2048` with `--tp > 1`, and every expert tensor must be sharded, which touches the grouped and XMX kernels.
4. **PP2 needs no kernel change.** Each card runs complete layers with kernels that already pass at H=2560. The new code is host orchestration.
5. **XeStrata is PP2 with two windows and MTP4**: layers 0-23 and 24-47, 86.7 tok/s measured (11.53 ms per token). It is the existence proof for the shape, not a bound for it.

## 5. The 115-150 tok/s projection

The claim: PP=2 plus DFlash or MTP reaches 115-150 tok/s, +33 percent to +73 percent over 86.7. Checked against the model above.

| Question | Answer | Label |
|---|---|---|
| What is 115 tok/s in the model? | 8.70 ms per token. That is the **plain M=1 roofline** of XeBit3 at 300 GB/s (8.66 ms): every kernel at the best measured bandwidth, no gaps, no speculation | **[I]** |
| What does 150 tok/s need? | 6.67 ms per token: about 390 GB/s sustained across every kernel at M=1, or speculation | **[I]** |
| How far is XeStrata from the plain roofline? | 11.53 ms measured against 5.2-8.7 ms roofline, even with MTP4 | **[I]** |
| Does speculation help here? | Only above break-even. At M=5 a step costs 2.4 x an M=1 step on one card (20.8 against 8.63 ms, 300 GB/s) and 2.05 x with two windows (17.7 ms), so MTP4 must accept more than 2.0 tokens per step just to match plain decode. At 3.0 tokens per step it reaches 169 tok/s on paper | **[I]** |
| Is a drafter available? | MTP4 only. The DFlash drafter in this repo is trained for Qwen4-35B-A3B | Fact |
| Verdict | 115 is the roofline of plain decode, not a speedup. It needs 300 GB/s on the whole model, and the best measured kernel reaches that on one kernel family. 150 needs speculation at about 3 accepted tokens per step and a working window overlap. Treat both as ceilings to test. Neither is a prediction | |

Honest read. The gap between 86.7 measured and 115 roofline is mostly engine overhead and kernel efficiency, which PP2 does not change. The largest single-stream gain from PP2 is that it makes XeBit3 and a bigger quant resident without PCIe streaming.

## 6. Implementation plan

Each step ends in a check. Nothing starts on GPU 0 unless the step says so.

| # | Step | Check |
|---|---|---|
| P1 (done) | Layer-range engine. Add `--pp 2` and a layer split (default 24/24). One `Qwen4Engine` per card owns layers `[a, b)`, its own KV and its own expert cache. Stage 1 owns the final HC norm, lm_head and the MTP head | `top_k=8`, E=256 model, `--pp 2` against `--pp 1`: tokens and logits SHA-256 identical (the same bit-exact contract as the TP=2 tests) |
| P2 (done) | Hop. Write the 20 KiB x M HC state from stage 0 into a peer-written buffer on stage 1 (`alloc_device_peer`), signal with an epoch flag as the TP all-reduce does. Measure latency with a ping-pong test on two idle cards | Ping-pong latency for 20 KiB and 160 KiB, 10000 round trips, p50 and p99. Replaces every **[I]** latency in this document |
| P3 | Two windows. Split a verify batch of M tokens into two windows and overlap stage 0 of window 2 with stage 1 of window 1 | Same tokens as P1; step time at M=5 and M=8 against the table in section 4 |
| P4 (done) | Plain-decode benchmark, XeBit3, resident, M=1 | **Measured** in sections 11 and 13: 72.4 tok/s at `--max-seq 8192` and 70.89 tok/s at `--max-seq 4096`, both above the kill line. Kill criterion kept for reference: below 60 tok/s means the engine overhead, not the architecture, is the problem. Stop and profile before P5. Decode at longer contexts is in section 13 (44.00 tok/s at `256K`) |
| P5 | MTP4 on top of P3, then residency for XeBit4.3 | Measured miss rate per layer; accepted tokens per step; compare with the break-even in section 5 |

Order reason: P1 and P2 are independent of the checkpoint (the E=256 control model runs them). P4 is the first step that produces a number worth publishing.

## 7. Not tested

- Hop latency at H=2560 for M > 1 (M=1 is about 10 us, section 11), all-reduce latency, the 300 and 500 GB/s bandwidths on the full model.
- Non-expert VRAM of xe-serve on Flash-Next (taken from XeStrata), KV size at other contexts.
- XeBit3 bits per weight on a real checkpoint (3.25 is arithmetic from the tensor layout).
- Routing skew: every miss and unique-expert figure assumes uniform routing.
- Historical note (superseded by Sections 11-13): end-to-end Flash-Next XeBit3 runs on 2 x B70 (up to 256K max context), 1 x B70, and low-VRAM caps are now measured in Sections 11-13.
- `--pp` combined with `--moe-cache-slots` at `top_k=10`, `I=640` (single-card `1 x B70` and `--vram-cap` 3-tier cache runs are measured in Sections 11 and 13; multi-card `--pp 2 --moe-cache-slots` on Flash-Next has not been run because 2 x B70 fits 100% resident).
- Two-GPU runs on any other model type or `--kv-dtype` other than bf16 (rejected under `--pp`).

## 8. Reproduce the numbers

The tables come from this arithmetic. Inputs are the constants at the top.

```python
GiB = 2**30
L, E, TOPK, H, I = 48, 512, 10, 2560, 640
W = 3 * H * I                                   # weights per expert
VRAM = 30.30 * GiB
OTHER = ((27.7 - 22.14) * GiB, (31.7 - 24.51) * GiB)   # XeStrata IQ3_S, per card
for b in (3.25, 4.3):
    e = W * b / 8
    res = [min(int((VRAM - o) // e), L // 2 * E) for o in OTHER]
    off = 2 * (L // 2 * E) - sum(res)
    print(b, e / 2**20, sum(res), off, off * e / GiB, L * TOPK * off / (L * E) * e / 14.32e9 * 1e3)
p = 1 - TOPK / E
U = lambda m: E * (1 - p**m)
T = lambda m, b, bw: (1.43 * GiB + L * (U(m) + 1) * W * b / 8) / bw
tp = lambda m, b, bw: T(m, b, bw) / 2 + 48 * (2 * 25e-6 + H * 2 * m / 14.32e9)
pp_win = lambda m, b, bw: 1.5 * T(m // 2, b, bw) + 2 * 25e-6
```

## 9. Measured: `--pp 2` on Qwen4-35B-A3B XeBit4.3

Setup, **measured**. Two Arc Pro B70 on the test host (PCIe Gen4 x8), `Qwen4-35B-A3B-XeBit4.3`, `--max-seq 8192`, prompt 3000 tokens, 48 greedy tokens, same binary for every cell. Auto split 21/19 layers (`pp_balanced_bounds`, lm_head weight added to the back stage). `--pp 1` is the control in every pair.

Hop latency (startup bench, `XE_PP_HOP_STATS=1` adds a sync per hop):

| Hop | Payload | Mean | Min | Rate |
|---|---|---|---|---|
| P2P, M=1 | 16 KiB | 9.5 us | 8.7 us | n/a (latency-bound) |
| P2P, M=512 | 8 MiB | 650 us | 647 us | 12.9 GB/s |
| Pinned-host fallback (`XE_PP_NO_P2P=1`), M=1 | 16 KiB | 21 us | n/a | n/a |
| Pinned-host fallback, M=512 | 8 MiB | 1341 us | n/a | 6.3 GB/s |

At M=1 the hop costs about 10 us per token against a step of about 8.5 ms (0.1 percent). A 20 KiB Flash-Next hop is the same order **[I]**.

Parity, tokens and logits (full-vocabulary logit dump compared byte for byte), all `ndiff == 0`:

| Pair | Result |
|---|---|
| `--pp 1` graph against `--pp 1` immediate | identical |
| `--pp 1` against `--pp 2` (auto 21/19) | identical |
| `--pp 2 --pp-split 10` | identical |
| `--pp 2` host-bounce hop | identical |
| `--kv-quant int8`, pp1 against pp2 | identical |
| Chat (120 tokens), short prompt (64 tokens) | identical |
| Sampled (temp 0.8, top-p 0.9, top-k 40, seed 3), with and without repetition and presence penalties | identical |
| MoE cache 64 slots: pp1, pp2 full host mirror, pp2 `--moe-host-gb 4` (tier-3 O_DIRECT reads) | identical to the resident pp1 reference |
| HTTP `/v1/chat/completions`, prefix cache on: sequential, repeat, 4132-token shared prefix, 2 concurrent (`--max-concurrent 2` and `1`) | identical content, usage and `cached_tokens` |

Decode speed, **measured**, n=6 interleaved (pp1, pp2, pp1, ...), warm, 40-token prompt, 127 decode steps: pp1 116.1-117.4 tok/s, pp2 116.8-118.0 tok/s. PP gives capacity, not speed: the stages run one after the other, so the step time is the one-card time plus the hop. An earlier sweep showed three pp2 runs at 36-53 tok/s while a 4-core Python job ran on the host. Six interleaved reruns did not reproduce it, with a Python job still using 120-300 percent CPU in five of them (load average about 4.4, against about 9 during the slow runs). Cause **unexplained**; load is a guess, not a finding. The slow runs are not in the range above.

Not covered by this evidence: P3 (two windows), prefill speed gains (3000-token prefill 4936-6033 tok/s on pp2 against 2694-6822 on pp1, spread dominated by a cold n-gram page cache), and any Flash-Next shape.

## 10. Measured: MoE cache on XeBit3 (3-bit gate_up, 3-bit down)

`--moe-cache-slots` used to refuse any checkpoint whose routed `down_proj` is not 4-bit, which excluded `Qwen3.8-Flash-Next-XeBit3`. The guard is now the pair set (3,3), (3,4), (4,4). Nothing else in the cache path is bit-specific: slabs, host mirror, the tier-3 reader and `moe_cache_upload_slot` move `nbytes / E` bytes per tensor, taken from the safetensors headers. The Flash-Next tensors have the shapes the loader already derives `bits = 3` from: `q_pack` I32 `[512, 3K/32, N]`, `u_pack` U16 `[512, K/64, N]`, `d_row` F32 `[512, N]` (checked against the headers of the partial checkpoint on the test host).

Test checkpoint, **not a quality model**. No Qwen4-35B-A3B XeBit3 exists on the test host (only XeBit4.3 and XeBit4.9). The test checkpoint is Qwen4-35B-A3B-XeBit4.3 with every routed `down_proj` replaced by a 3-bit-shaped tensor: `q_pack` and `u_pack` bytes copied from the same layer's real 3-bit `gate_up_proj`, the real `d_row` kept. It exercises the 3-bit down kernels and the cache; its outputs are not meaningful text (greedy decode collapses to one token).

Setup, **measured**: GPU 0 (`ZE_AFFINITY_MASK=0`), `--max-seq 8192`, 200-token prompt for the sampled runs and 3000 tokens for the greedy runs, same binary. Reference = no cache flag (stock resident path). Logit files are the full-vocabulary last-step dump.

| Run | Logits SHA-256 (first 16) | Tokens |
|---|---|---|
| Sampled (temp 1.0, top-k 0, seed 7, 150 tokens), resident | 25a52610a617e073 | reference |
| `--moe-cache-slots 64`, full pinned mirror | 25a52610a617e073 | identical |
| `--moe-cache-slots 64 --moe-host-gb 4` (tier 3, O_DIRECT) | 25a52610a617e073 | identical |
| `--moe-cache-slots 16` | 25a52610a617e073 | identical |
| `--pp 2` resident | 25a52610a617e073 | identical |
| `--pp 2 --moe-cache-slots 64` | 25a52610a617e073 | identical |
| `--pp 2 --moe-cache-slots 64 --moe-host-gb 4` | 25a52610a617e073 | identical |
| Greedy, 3000-token prompt, 48 tokens: resident, cache 64, cache 64 + 4 GB host, cache 32 | 6731fd81b00e1b36 for all four | identical |
| Greedy, 64-token prompt, 64 tokens: resident, cache 64, cache 64 + 4 GB host | 713df6c8b2142429 for all three | identical |
| HTTP, `--max-concurrent 2`, 8 requests incl. 2 concurrent (batched decode), prefix cache: resident, cache 64, cache 64 + 4 GB host | n/a | content and usage identical in every request |

The sampled run draws from the whole vocabulary at temperature 1.0, so a wrong expert, slot or byte would change tokens within a few steps. The HTTP texts are near-empty (model collapse), so that row is weaker evidence than the sampled one. Cache hit rate in the 64-slot runs was 97-99 percent at decode; tier 3 served 133 and 203 decode reads and 4442 and 2478 prefill reads in the two 4 GB-host runs.

Not covered by this synthetic section (superseded for real XeBit3 by Sections 11 and 13): the `(4,3)` pair remains rejected.

## 11. Measured: Qwen3.8-Flash-Next-XeBit3 on 2 x B70 and 1 x B70 (live)

Setup, **measured**: two Arc Pro B70 (30.30 GiB each, PCIe Gen4 x8), `Qwen3.8-Flash-Next-XeBit3` (config: 48 layers, H = 2560, E = 512, top_k = 10, I = 640, Hq 24 / Hkv 2, `ple_embed_dim` 2560, `hc_lowrank` 320), `--max-seq 8192 --greedy --no-vision --no-mtp`, bf16 KV. Prompt `code64` = the first 64 token ids of the lab code sample (a `difflib` docstring); `p512`, `p2k` and `p3000` = the first 512, 2048 and 3000 ids of the lab 4096-token sample. n = 3 per speed cell, medians. Raw logs, logit dumps and the receipt (`qwen38_flashnext_xebit3_live_receipt.json`) are on the lab host; the desktop rebooted mid-task (a host-RAM job outside this work) and wiped `/tmp`, so every file behind the numbers below was regenerated in a second run with the same commands.

**Footprint (2 x B70, `--pp 2`, auto split 24 / 24 layers).**

| | Stage 0 (GPU 0) | Stage 1 (GPU 1) |
|---|---|---|
| Layers | 0-23 | 24-47 |
| VRAM weights | 24.20 GiB | 24.73 GiB |
| Total allocated (weights + KV@8192 + M = 2048 arena) | 25.42 GiB | 25.96 GiB |
| Free of 30.30 GiB | 4.88 GiB | 4.34 GiB |
| Load time | 47.1 s | 46.6 s (the stages load in parallel) |

`ngram_lm4_row160.bin` (23.84 GiB, 320,001,536 rows) loaded with `residency=mmap-fast`. Non-expert weights are 2.88 GiB (the 1 x B70 cache run, where the experts are not resident), twice the 1.43 GiB assumed from XeStrata in section 3.

**Speed (2 x B70, `--pp 2`).**

| Cell | Median | Runs |
|---|---|---|
| Decode `code64`, 127 steps after the first token | **72.4 tok/s** (13.8 ms per token) | 72.44, 57.11, 73.06 |
| Prefill `code64` (64 tokens) = TTFT | 112.4 ms (569 tok/s) | 112.4, 112.8, 112.4 ms |
| Prefill `p512` | 1436 tok/s, TTFT 357 ms | 1428, 1441, 1436 |
| Prefill `p2k` | 1869 tok/s, TTFT 1096 ms | 1869, 561, 1873 |
| Decode after `p2k` context (sparse attention active) | 63.9 tok/s | 63.45, 63.87, 64.21 |
| Prefill 4712 tokens (needle prompt, n = 1) | 2406 tok/s | |
| P2P hop, M = 1 (20 KiB) | about 10 us | startup bench |

Two cells have an outlier (decode 57.11, `p2k` 561 tok/s). Another job was running on the host (load average 3.6-4.3; a GPU test process from another project was seen on the host); cause **unexplained**, load is a guess. A first run before the reboot, whose raw files were lost, gave 72.43, 72.51, 72.52 tok/s decode and 1832, 1838, 1866 tok/s `p2k` prefill, so the medians above are not outlier-driven.

Why 72.4 and not the 115 tok/s of section 5, **[I]**: the section 5 model used 1.43 GiB of dense bytes. With the measured 2.88 GiB of non-expert weights plus 48 x 10 routed experts x 1.904 MiB = 0.89 GiB, one token reads about 3.77 GiB (4.05 GB). At the 300 GB/s of section 4 that is 13.5 ms; measured is 13.8 ms, an effective 293 GB/s. The decode rate is set by the dense bytes, not by the hop (10 us) or by PP overhead.

**Coherence (`--greedy`, 128 tokens, chat template, full-vocabulary last-step logits dumped; SHA-256 in the receipt).** All outputs are on-topic and correct: a palindrome function with test cases (`b32ce08c0666eeb5`), the two-trains catch-up set-up with the 45-minute head start (`b652fccabb222064`), and "Canberra ... a compromise between Sydney and Melbourne" (`d13e3d6cb08e4a3d`). The model opens with a reasoning block (`--no-think` did not suppress it for this template, **unexplained**). A 4712-token prompt with one fact in the middle (sparse attention and the GQA 12 sparse kernels are in play) returned "The vault access code is **7391-ALPHA**, and it was set by **Marta** (on Tuesday)". HTTP `/v1/chat/completions` under `--pp 2 --max-concurrent 1`: "The capital of Australia is Canberra, not Sydney. It was chosen as a compromise in 1908 ...", usage `prompt_tokens 29, completion_tokens 127`; a streaming request returned a final usage chunk (`prompt_tokens 22, completion_tokens 120`). The streamed request ran at 26.7 tok/s in the filed run (73.2 tok/s in the lost earlier run; cause **unexplained**). The prefix cache hit 4109 of 4110 prompt tokens on a repeated long prompt and none on a repeated 29-token prompt (**[I]**: snapshot granularity).

**1 x B70, 3-tier cache (`--device 0 --moe-cache-slots auto --moe-host-gb 40`).** 283 of 512 slots per layer resident (13,611 of 24,576 slots, 25.51 GiB of VRAM), 40.12 GiB pinned host, tier 3 by buffered I/O (per-expert bytes are 1.95 MiB, not a multiple of 4 KiB). With the pinned host memory taken, the n-gram table is read by O_DIRECT from the NVMe (`residency=nvme`).

| Cell | Result |
|---|---|
| Decode `code64` | **15.9 tok/s** median (15.64, 15.91, 17.41); the lost earlier run gave 17.37, 17.76, 17.67 |
| VRAM hit rate at decode | 93.3 percent (56,875 of 60,960), 32.2 misses per token over all 48 layers |
| Tier-2 hits at decode | 0: tier 2 starts empty and a 127-token run never re-reads an evicted expert; every miss was a tier-3 read |
| Prefill `code64` (64 tokens, 0 percent hit, all experts read from the checkpoint) | 7.4-7.9 s |
| Prefill `p2k` (n = 1) | 89.6 tok/s (22.9 s), 36.7 percent hit |
| Prefill 4712 tokens (n = 1) | 180 tok/s (26.1 s), 68.3 percent hit; decode 94.6 percent hit, 25.9 misses per token |

**Parity of the two routes (the hard check).** Full-vocabulary last-step logits, `--pp 2` resident against 1 x B70 3-tier, ndiff = 0 of 248,320 and identical SHA-256 on four prompts: `code64` 128 tokens (`67029ebc47397e6c`, 128 of 128 tokens equal), `p2k` (`e7cf52292d60349d`), the palindrome chat (`b32ce08c0666eeb5`) and the 4712-token needle prompt (`d06f52c415b03113`). The 1 x B70 needle answer is the same text. Logit SHAs were identical across the two sessions (before and after the reboot).

**Regression check on the shared kernels.** Qwen4-35B-A3B XeBit4.3, one GPU, 3000-token prompt, 48 greedy tokens (crosses the 2051-token dense-to-sparse switch, so XMX dense, XMX sparse and sparse decode all run at GQA 8): the build before the QSA change (binary and kernels from `060c8f3`) and this build give identical logits (SHA-256 `809814903bb14f85...`, ndiff 0 of 248,320) and identical tokens.

Not covered in Section 11 (contexts up to 262,144 tokens are now measured in Section 13): accuracy against the BF16 model, MTP, and `--max-concurrent > 1` (rejected for `qwen4_exp` by the CLI). Vision required `--no-vision` here; native `out_hidden_size=2560` vision shipped in `v0.7.1` (`64.3 tok/s` decode, `1,384–1,848 tok/s` prefill on 2 x B70, see `CHANGELOG.md`).

## 12. `--pp auto` and `--devices all`: zero-config topology

Code: `src/qwen4_pp_split.hpp` (`pp_capacity_bounds`, `pp_auto_plan`), wired in `src/main.cpp`. Explicit `--pp N`, `--devices csv` and `--pp-split` behave as before (byte-balanced split, no planner).

**What it decides.** `--devices all` is every visible Level Zero GPU (`0..n-1`); `--devices all` alone means `--pp auto`. `--pp auto` reads the total VRAM of each GPU (`L0Runtime::probe_devices()`, with `XE_VRAM_CAP_GIB` applied) and takes 3 GiB per card off for the driver reserve, the prefill arena and KV. Then, in order:

| Step | Condition | Result |
|---|---|---|
| 1 | The whole model fits the biggest candidate card | `pp 1` on that card, no streaming |
| 2 | The fewest cards that hold it resident (k = 2, 3, ...; the k biggest, in device order) | `pp k`, split in proportion to usable VRAM |
| 3 | Nothing fits | every candidate card runs a stage; `--moe-cache-slots auto` and `--moe-host-gb auto` turn on; `--moe-cache-slots off` fails closed and prints both numbers |

An explicit `--moe-cache-slots N|auto` keeps your setting and skips step 2 (every candidate card gets a stage, so there are more slots). The split minimises the fullest stage as a fraction of its own card, so a 30.3 GiB and a 22.5 GiB card get about 57 : 43 of a 52 GiB model (28 and 20 layers, 98.2 and 98.9 percent full). The lm_head (INT8, half the BF16 bytes) counts on the last stage. Embeddings and the n-gram PLE table live in host RAM, so stage 0 adds no VRAM for them. One `[xe-serve] topology (--pp auto)` line prints the cards, `pp`, layer ranges, stage bytes against usable bytes, and the expert mode.

**Boundary, inferred.** The 3 GiB reserve is a fixed number: allocated minus census weights was 0.93 GiB per stage at `--max-seq 8192`, chunk 2048 (Flash-Next XeBit3, measured), plus the 1 GiB driver margin, plus slack for KV at the 32768 default. A very large `--max-seq` can still overflow a stage that the planner called resident; the engine then stops with its own VRAM budget error. Cards under 3 GiB are ignored.

**Checks (measured).** `tests/test_qwen4_pp_split_cpu.cpp`: 1156 checks. Capacity splits for `[30.3, 22.5]`, `[22.5]*3`, `[30.3]*4`, `[30.3]*8` and `[30.3, 22.5, 22.5]`; an exhaustive optimality search over 300 random capacity sets; planner cases for 1x B70 resident, 1x B70 with the 52 GiB model (offload), 2x B70 resident, 2x B70 with a 65.5 GiB model (offload), 4x B60 resident, 8x B70 (picks 2 cards), B70 + B60 split and offload, pool-order independence, and the fail-closed cases.

**Live (Qwen3.8-Flash-Next-XeBit3, 2 x B70, `--pp auto --devices all --max-seq 8192`).** Topology line: `2 GPUs [0:30.3 GiB bmg_g31, 1:30.3 GiB bmg_g31] -> pp=2 | gpu0 layers [0,24) 24.5/27.3 GiB + gpu1 layers [24,48) 25.0/27.3 GiB | experts: resident in VRAM`. `code64`, 128 greedy tokens: decode 71.21 tok/s (n = 1), last-step logits SHA-256 `67029ebc47397e6c`, byte-identical (`cmp`) to the explicit `--pp 2 --devices 0,1` run. One visible card (`ZE_AFFINITY_MASK=0`): `1 GPU [0:30.3 GiB bmg_g31] -> pp=1 | gpu0 layers [0,48) 3.5/27.3 GiB | experts: streamed from host RAM (--moe-cache-slots auto, --moe-host-gb auto)`, stopped after the load line. With `--moe-cache-slots off`: `Fail-closed: the model needs 49.50 GiB resident but the selected GPUs offer 27.29 GiB usable`. Not tested: a heterogeneous B70 + B60 rig (no B60 on this host; covered by the CPU tests only), 4 or 8 cards.

## 13. Measured (`v0.7.0`): Full Context (`0K -> 256K MAX`) and Universal Low-VRAM Receipts

Setup, **measured** (`release/v0.7.0-flashnext`, two Arc Pro B70 32 GB, `30.30 GiB` usable VRAM each, `Qwen3.8-Flash-Next-XeBit3`, `--no-vision --greedy`, 64 generated tokens per cell). Note that Flash-Next PLE streams from NVMe via `O_DIRECT` (`residency=nvme, o_direct=yes`), while MoE Tier-3 routed-expert reads fall back to 8-thread buffered I/O because Flash-Next XeBit3 per-expert byte sizes are not 4 KiB multiples.

### 2 x Arc Pro B70 (`--pp 2` / `--pp auto --devices all`, 100% resident, `[0,24) / [24,48)`)

| Context (`max_seq`) | KV Quant | Prompt Tokens | Prefill (tok/s) | Decode (tok/s) | VRAM GPU 0 / GPU 1 | Parity |
|---|---|---:|---:|---:|---|---|
| `0K` warm (`4096`) | `bf16` | 64 | `460.4` | **`70.89`** | `25.37 / 25.91 GiB` | `--pp auto` `ndiff = 0 / 64` vs `--pp 2` |
| `2K` (`4096`) | `bf16` | 2,048 | `1,476.1` | **`61.96`** | `25.37 / 25.91 GiB` | reference |
| `8K` (`8448`) | `bf16` | 8,192 | `1,823.6` | **`60.80`** | `25.42 / 25.96 GiB` | reference |
| `32K` (`33024`) | `bf16` | 32,768 | **`2,286.4`** | **`60.11`** | `25.72 / 26.25 GiB` | reference |
| `64K` (`65792`) | `bf16` | 65,536 | `2,146.3` | **`57.42`** | `26.11 / 26.64 GiB` | reference |
| `128K` (`131328`) | `bf16` | 131,072 | `1,850.9` | **`53.87`** | `26.89 / 27.43 GiB` | reference |
| **`256K MAX` (`262144`)** | `bf16` | 262,080 | `1,831.6` | **`44.00`** | `28.45 / 28.98 GiB` | full native `max_position_embeddings` (`62%` of 0K) |
| **`256K MAX` (`262144`)** | `int8` | 262,080 | `1,752.6` | **`42.97`** | `26.97 / 27.51 GiB` | **`ndiff = 0 / 64`** vs `256K` BF16 (`-2.95 GiB` KV) |

### 1 x Arc Pro B70 (`--moe-cache-slots auto --moe-host-gb 28 --no-vision`, 3-tier)

| Context (`max_seq`) | KV Quant | Prompt Tokens | GPU Slots (`K / S`) | Decode VRAM Hit | Prefill (tok/s) | Decode (tok/s) | Parity vs `2 x B70` |
|---|---|---:|---|---:|---:|---:|---|
| `0K` (`4096`) | `bf16` | 64 | `K=272` (`13,089`) | `93.3%` | `7.9` | `14.40` | `ndiff = 0 / 64` |
| `2K` (`4096`) | `bf16` | 2,048 | `K=272` (`13,089`) | `98.1%` | `86.6` | **`30.15`** | `ndiff = 0 / 64` |
| `8K` (`8448`) | `bf16` | 8,192 | `K=271` (`13,030`) | `89.3%` | `147.8` | `15.85` | `ndiff = 0 / 64` |
| **`256K` alloc (`262144`)** | `bf16` | 8,192 | `K=199` (`9,552`) | `86.9%` | `125.5` | `14.57` | **`ndiff = 0 / 64`** |
| **`256K` alloc (`262144`)** | `int8` | 32,768 | `K=234` (`11,259`) | `88.1%` | `124.8` | `8.79` | `+1,707` GPU slots vs BF16 256K |

### Universal Low-VRAM Fit & Parity (`--vram-cap` + `--moe-host-gb 4`, `16 GB RAM` PC budget, `max_seq=4096`)

These runs verify VRAM allocation, GPU cache slot counts, cache hit rates, and bit-exact greedy parity (`ndiff = 0 / 64` vs `2 x B70` resident) on a VRAM-capped B70 (`Needs native test` on physical `bmg_g21` cards; capped-B70 tok/s are not reported as native B570/B580/B50 speeds).

| VRAM Budget (`--vram-cap`) | Target Card Class | Allocated VRAM | GPU Slots (`K / S`) | Decode VRAM Hit (`0K / 2K`) | Parity vs `2 x B70` | Native Speed Status |
|---|---|---:|---|---:|---|---|
| `15.0 GiB` + `4 GiB` host | Arc Pro B50 (`16 GB`) | `13.94 GiB` | `K=102` (`4,927`) | `86.0% / 85.7%` | **`ndiff = 0 / 64`** | Needs native test |
| `11.2 GiB` + `4 GiB` host | Arc B580 (`12 GB`) | `10.14 GiB` | `K=60` (`2,899`) | `71.3% / 73.2%` | **`ndiff = 0 / 64`** | Needs native test |
| `9.2 GiB` + `4 GiB` host | Arc B570 (`10 GB`) | `8.14 GiB` | `K=41` (`1,982`) | `63.0% / 66.9%` | **`ndiff = 0 / 64`** | Needs native test |
