# Two-stage pipeline parallelism for giant MoE on 2 x B70 (design)

Design for `--pp 2` in xe-serve, aimed at `Qwen3.8-Flash-Next` (180B total, 120.8B routed) on two Arc Pro B70 cards with 60 GiB of host RAM. The `--pp N` engine (P1, P2) is implemented and was run live on Qwen4-35B-A3B XeBit4.3 (section 9). The Flash-Next numbers in sections 3-5 remain models: no Flash-Next checkpoint was loadable on the test host. Every number is labeled **measured**, **[I]** (inferred from arithmetic on stated inputs) or **assumed**. The arithmetic is reproducible from the script in the last section.

## 1. Status

| Goal | Ready | Missing |
|---|---|---|
| Kernels for the Flash-Next geometry | Yes. E=512, top_k=10, I=640, H=2560 kernels are complete, 0 B spill on `bmg_g21` and `bmg_g31` (`docs/QWEN38-FLASH-NEXT-PORT-CHECKLIST.md`, section D) | Whole-model run needs a checkpoint and the PLE guard (`ple_embed_dim != 2048`) |
| `--pp N` engine | Yes (P1, P2). Layer-range stages, balanced auto split or `--pp-split`, P2P hop with pinned-host fallback, resident weights or the 3-tier MoE cache. `--pp 2` against `--pp 1` gives identical tokens and logits on Qwen4-35B-A3B XeBit4.3 (section 9) | P3 two windows; layer-major prefill, MTP, DFlash and `--loop` are rejected under `--pp` |
| Hop transport | Yes. P2P copy measured: 9.5 us mean for 16 KiB (M=1, H=2048), 650 us for 8 MiB (M=512, 12.9 GB/s) | Hop at H=2560 (20 KiB) not measured; it moves the same way (inferred) |
| XeBit3 fully resident on 2 x 30.3 GiB | Yes on paper, **[I]**: 0.26 GiB free on GPU 1 | Needs a measured non-expert footprint from xe-serve, not XeStrata's |
| XeBit4.3 | No. 20.9 percent of the experts must live in host RAM **[I]** | Residency work (Track B v2) and a measured miss rate |
| Drafter for Flash-Next | MTP head only | No DFlash drafter exists for this model |
| Blog or paper claim | No | A measured PP2 plain-decode number (P4) |
| Upstream PR | No | Engine work is xe-serve-only; the kernel changes are the PR candidates |

## 2. What PP=2 is, in one picture

```
token t -> [GPU 0: layers 0..23] --20 KiB hop--> [GPU 1: layers 24..47] -> logits
              24 x (HC, attn/GDN, MoE)                 24 x (HC, attn/GDN, MoE)
```

The state that crosses the card boundary is the hyper-connection residual: 4 streams x H x 2 bytes = 4 x 2560 x 2 = **20,480 B (20 KiB) per token**. A verify step of M tokens moves M x 20 KiB (M=8: 160 KiB). At 14.32 GB/s (measured) that is 1.4 us for M=1 and 11.4 us for M=8 on the wire. The fixed hop latency (10-25 us, **[I]**) dominates. One hop per step.

Tensor parallelism (TP=2) splits every layer across both cards and needs one all-reduce per layer: **48 per token**. Each all-reduce moves M x H x 2 B (5 KiB at M=1) but needs a round trip, so its cost is two latencies: 48 x 2 x (10-25 us) = 1.0-2.4 ms per step **[I]**.

## 3. VRAM and RAM budget

Inputs. Routed parameters: 48 layers x 512 experts x 3 x 2560 x 640 = **120,795,955,200**; 4,915,200 weights per expert. VRAM per card: **30.30 GiB** (Level Zero, measured). Non-expert VRAM per card is taken from the XeStrata IQ3_S run (`docs/qwen38-flash-next/QWEN38-FLASH-NEXT-XESTRATA.md`: dashboard usage 27.7 / 31.7 GiB, expert cache 22.14 / 24.51 GiB): **5.56 GiB on GPU 0 and 7.19 GiB on GPU 1**, which includes dense weights, int8 KV at 262,144 tokens, MTP and scratch. xe-serve's own footprint is **assumed** equal until measured. Bits per weight: XeBit3 = 3 bits + a 16-bit scale per 64 K-elements = **3.25**; XeBit4.3 uses its label, **4.3**. PLE table: 25.6 GiB in host RAM. Host RAM: 60.7 GiB (engine memory guard in the XeStrata run).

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
| P4 | Plain-decode benchmark, XeBit3, resident, M=1 | Kill criterion: below 60 tok/s means the engine overhead, not the architecture, is the problem. Stop and profile before P5 |
| P5 | MTP4 on top of P3, then residency for XeBit4.3 | Measured miss rate per layer; accepted tokens per step; compare with the break-even in section 5 |

Order reason: P1 and P2 are independent of the checkpoint (the E=256 control model runs them). P4 is the first step that produces a number worth publishing.

## 7. Not tested

- Hop latency at H=2560, all-reduce latency, the 300 and 500 GB/s bandwidths on the full model.
- Non-expert VRAM of xe-serve on Flash-Next (taken from XeStrata), KV size at other contexts.
- XeBit3 bits per weight on a real checkpoint (3.25 is arithmetic from the tensor layout).
- Routing skew: every miss and unique-expert figure assumes uniform routing.
- Any end-to-end run of Flash-Next in xe-serve: the XeBit3 checkpoint was still being written on the test host.
- `--pp` with the 3-tier cache at `top_k=10`, `I=640` (guards lifted from the source audit, no silicon run).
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

Not covered: a real XeBit3 checkpoint, `top_k = 10` / `I = 640` with the cache (the kernels are tested against the resident path on silicon, the cache with those shapes is not), and the (4,3) pair (rejected).

