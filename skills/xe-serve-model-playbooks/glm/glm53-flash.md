# Z.AI GLM-5.3-Flash (`318B` `Glm5Next`) focused playbook

> **Jump:** §1 Architecture invariants · §2 Rig sizing & launch recipes · §3 Shipped Xe2 levers & `2× B70` receipts · §4 Dead ends & verification

Read `large-moe-shared.md` first for the 7 shared `> VRAM` MoE pillars.

## 1. Architecture invariants (`src/glm5_next_engine.*`, `kernels/glm5_next_ops.cl`)

- **Hybrid `45`-layer cadence:** `34` **KDA linear-attention** layers + `11` **NoPE absorbed-MLA / DSA sparse-attention** layers (`4`-pool indexer compression; `11.97 KiB/tok` total latent+indexer KV = **`11.97 GiB` BF16 for full `1M` context**). Read schedule from config fail-closed.
- **`mHC×4` + `288E top-8` MoE:** 4-stream Sinkhorn-20 hyper-connections (`glm5_hc_fn_split` + `glm5_hc_mix_xmx` + `glm5_hc_sinkhorn`), `288` routed experts (`top-8` + `1` shared, clamped SwiGLU `limit = 10.0`), EXL3 `mul1` (`2.5 bpw`, `~97 GiB`) and FP8 block-scale loaders.
- **Layer-45 NextN MTP + SoloSpec (`src/glm5_spec.hpp`, `src/glm5_mtp_seq.hpp`):** `XE_GLM5_MTP_NORM=3` (`final_norm(hc_mean(x_hc))` + recurrent `shared_head.norm`), `XE_GLM5_MTP_CTX=512`, `tools/extract_glm5_mtp_sidecar.py` (`3.0 bpw` EXL3 `2.54 GiB`, 100% VRAM-resident), stacked with `XE_GLM5_SOLOSPEC=auto|1|0`.

## 2. Rig sizing & launch recipes

Requires **`2× 32 GB` GPUs** (or heterogeneous `3+` GPUs via `--pp auto --devices all`) + **`>= 64 GB` host RAM**. Never exceed `--moe-host-gb 44` on `64 GB` RAM (`40` with desktop; `60` on `96–128+ GB` RAM makes `100%` of experts VRAM+RAM resident). Always use **`--mtp-k 2`** (`+16.3%` over `K=3` on offload) and keep `XE_GLM5_MTP_CONF=0.0` at `T=1.0`:

```bash
# Decode-optimal (--pp auto, direct P2P M>=1 stage handoff)
xe-serve serve --model ~/models/GLM-5.3-Flash-EXL3-2.5 --pp auto --devices all \
  --moe-host-gb 44 --mtp-k 2 --prefix-cache --max-seq 131072 --port 8000

# Wide-prefill optimal (--ep 2 pure Expert Parallelism, 144 disjoint experts/GPU)
xe-serve serve --model ~/models/GLM-5.3-Flash-EXL3-2.5 --ep 2 \
  --moe-host-gb 44 --mtp-k 2 --prefix-cache --max-seq 131072 --port 8000
```

## 3. Shipped Xe2 levers & verified `2× Arc Pro B70` receipts (`T=1.0, P=0.95`, `ndiff = 0`)

- **Compact Arena (`-1.70 GiB` prefill scratch), 1-sweep `32K` chunkwise WY XMX KDA (`glm5_kda_chunk_prep`/`recur`, `CLK_LOCAL_MEM_FENCE`), transactional exclusive swap (`XE_GLM5_SWAP_V2=1`), zero-Belady `XE_GLM5_COLD_STREAM=1`, `io_uring` cold-expert reads + `--moe-hot-profile` (`XEH1`) warmup, `XE_EMBED_HOST=1` (`+159` Stage-0 slots), and direct P2P `M >= 1` `--pp` decode/verify hand-off (`v0.17.0`, `XE_GLM5_PP_HOST_BOUNCE=1` fallback).**
- **`128-GRF` decode (`glm5_next_ops_decode128`), `v0.19.0` grouped native FP8 MoE prefill on XMX (`#379`, default ON via `XE_GLM5_FP8_GROUPED=1`, bit-identical `ndiff = 0`, `0` rolls back), `glm5_fp8w128_xmx_bf16` (`20.90 TF`, `8.0–28.5×` vs scalar, gated `M >= 17`), opt-in `XE_GLM5_MLA_VNNI=1` (`v0.19.0`, `+0 B` VRAM, `1.59–1.80×` cold-HBM MLA kernel win at `M=12..16`, `ndiff = 0`; E2E stays NVMe-bound on `1× B70` offload), and 8-SG `M <= 8` MLA XMX (`3.56×` `qback` / `5.26×` `vproj`; default `mla_xmx_min_m_ = kMaxVerify + 1` for `#199` Serial/MTP/SoloSpec parity, opt-in `XE_GLM5_MLA_XMX_MIN_M=1` `+9.6%`).**
- **Live `2× B70` (`64 GB` RAM, Gen4 NVMe):** `--pp 2` **`22.50 tok/s`** warm code decode (`17.90 tok/s` @ `32K`, **`1,231–1,253.5 tok/s`** `16K–32K` prefill); `--ep 2` **`20.27 tok/s`** warm decode (**`1,310.4 tok/s`** `32K` prefill); default-ON `LineagePrefixCache` (`~85 MiB`/checkpoint, `79 → 1` batched restore `sync()`) `18,957`-tok Turn 2 **`0.94 s` TTFT (`17.5×` faster)**.
- **Sampled top-p GPU top-64+mass path (Wave-2):** `mtp_sample_row_topk` and `forward_verify_dist_topk64` now route `top_k=0, top_p<1, min_p>=0` (with no penalties/logprobs/structured) through `Sampler::sample_nucleus_with_probs` and `Sampler::verify_draft_nucleus` from the existing GPU top-64 + softmax-mass readback, instead of reading full vocab rows per draft/verify row; each row still certifies the nucleus from the top-64 list and falls back to the full row without an RNG draw when the nucleus overflows 64 tokens. Greedy/top-k/min-p paths are unchanged; rollback `XE_GLM5_NO_NUCLEUS_TOPK64=1` restores the prior full-row path. Wave-2 4-run seeded 95-token parity (`T=1.0, top_p=0.95, top_k=0, seed=42`) produced identical generated-text hash `45d9889e1fa06575` across base and new binaries.
- **Whole GLM tool calling & thinking (`#198`):** `"Reasoning Effort: Low"` when thinking is off; full Chat, Messages, and Responses streaming/non-streaming tool parity.

## 4. Dead ends & verification

- **Multi-GPU & graph audit (Thread 5):** GLM-5.3 supports `--pp N|auto` and pure `--ep 2`; `--tp > 1` is rejected fail-closed (`glm5_next supports --pp N|auto, batch 1, no --tp ...`), so never pass `--tp 4`. `[TS-MBU]` covers layer linears, `router.bf16`, routed EXL3 MoE and `lm_head` (`project()` with `ts_layer_ = -1` after the layer loop in `finish_logits`). `sparse_mlp` makes router ids/weights host-visible via D2H and a `router_async` `rt.sync()` per layer — required by the exclusive expert slab contract; treat any proposal to double-buffer it as a slab-contract change and verify `ndiff = 0` across EP/PP modes. PP `M>=1` P2P hand-off is the fast path (`XE_GLM5_PP_HOST_BOUNCE=1` rollback).
- **Dead ends:** inclusive host cache when `VRAM + RAM < experts` (`XE_GLM5_INCLUSIVE_HOST=auto` gates on full fit); `XE_GLM5_DECODE_PROMOTE=0` (`17.27 -> 11.41 tok/s`); `--mtp-k >= 3` + `solospec=auto (k=7)` on `50%`-resident `64 GB` RAM (`31,864` swaps — stick to `--mtp-k 2`); single `> 4 GiB` `alloc_imported_host()` (`DEVICE_LOST`); `1`-SG scalar FP8 (`~11 GB/s`).
- Verify changes with `test_glm5_spec_cpu`, `test_lineage_prefix_cache_cpu`, `test_fp8_xmx_gpu`, and **`xe-serve-contracts §8`**.
