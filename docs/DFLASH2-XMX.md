# Qwen4 DFlash-2 block projection experiments

At K=7 the default proposer writes 1,949,696 bytes of FP32 logits, then reads them for top-16.
The fused compact head writes 487,424 bytes of sorted partial lists instead. It cannot return just
the argmax: the selector scores predecessor/successor pairs even for greedy decoding.
With W4 body and head the proposer issues 71 kernel launches instead of 78. These are dispatch
counts, not measured speedups. Latency, acceptance and greedy parity on a B70 remain untested.

## Run an A/B

Use the same binary and complete production kernel pack in every arm. Add the three `dflash_xmx`
artifacts from this checkout to that pack. The released v0.10.0 pack alone supports the control,
not the experiments. A missing module or unsupported head combination stops startup.

```sh
ONLY_STEMS=dflash_xmx ./kernels/build_all.sh
cmake --build build -j
```

| Set on the existing DFlash launch command | What changes |
|---|---|
| All four switches unset or `0` | Existing INT8 projections, BF16 small GEMVs and compact INT8 head. No `dflash_xmx` module loaded. |
| `XE_DFLASH_FUSED_HEAD=1` | INT8 head reuses activation quantization and the original scale order. Fuses projection and first top-16 pass. |
| `XE_DFLASH_W4=1` | Load BF16 `fc`, Q/K/V, O, gate/up and down into signed W4. Applies to decode and prefill ingest. Fuses gate/up projection with BF16 SwiGLU. Head stays INT8. |
| `XE_DFLASH_HEAD_W4=1` | Requantize compact target INT8 rows into W4, including TP far rows and LRU updates. Implies fused top-16 and uses BF16 activations. Independent of body W4. |
| `XE_DFLASH_SMALL_XMX=1` | BF16 XMX replaces two conv-coefficient SIMD GEMVs per layer and the selector projection. FP32 reduction order changes; test separately. |
| `XE_DFLASH_TP=1` | Needs `--tp 2`. Splits the drafter (body, KV rings, draft head) across both GPUs and scores the candidate selector on the host. Composes with the W4 switches. Not yet run on a GPU. |

W4 uses 128-element groups, symmetric codes `-7..7`, low nibble first, and one FP32 scale per group.
Each 16-channel weight tile is contiguous; a K/V view starts after the Q tiles without copying.
`q4df_w4_m16` reuses a B operand across two 8-row A operands in **ingest** for `M > 8`.
Propose uses `1 + K <= 8` rows. Two slots submit two independent graphs, not one M=16 projection.
The fused head requires the compact head, `selector_top_k <= 16` and `XE_DFLASH_TOPK64=0`.

## Weight and dispatch audit

Counts use `RadixArk/Qwen4-35B-A3B-Dflash2` revision `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`
(81 BF16 tensors): H=2048, I=6144, five layers, five taps, Hq/Hkv=16/2, selector rank=256.
Compact V=69,632 (65,536 fixed plus 4,096 ring). INT8 bytes = `N*(K+4)`;
W4 bytes = `N*(K/2 + 4*K/128)`. Values include scales; neither hot weight sizes nor sums
of buffer sizes measure DRAM traffic.

| Weights | INT8 bytes | W4 bytes |
|---|---:|---:|
| QKV, O, gate/up, down (five layers) | 236,308,480 | 125,337,600 |
| Tap FC (ingest only) | 20,979,712 | 11,141,120 |
| Compact head | 142,884,864 | 75,759,616 |
| All three sets | 400,173,056 | 212,238,336 |
| Propose body and compact head only | 379,193,344 | 201,097,216 |

The ten conv projections and selector projection add 22,020,096 unchanged BF16 bytes to propose.
Small ingest touches FC and only the K/V rows of each QKV: 26,232,832 bytes before, 13,926,400
with W4. W4 also removes 94,371,840 bytes of resident BF16 fallback QKV/FC copies. The two full
BF16 selector codebooks, norm/conv weights, target weights and TP far INT8 source rows are **not**
quantized. The latter remain available for compact row replacements. Each additional slot owns
its compact head and K/V; it shares the immutable body weights.

**Propose**, one slot, K=7, fast projections, XMX attention, no ring miss.
Counts exclude DMA copies, barriers, target verify, and host sampling. Rows show execution order:

| Stage | Default dispatch | Experimental dispatch / other routes |
|---|---|---|
| Initial normalization (once) | `dflash2_rmsnorm_plain_bf16`: scalar per-lane loads, one workgroup per row | Unchanged |
| Conv coefficients (twice/layer) | `qwen4_bf16_gemv_s8_m8`, N=512, K=2048. SIMD FMA, not XMX | `q4df_small_bf16_m8` with `SMALL_XMX`; 32 output tiles, eight K splits/tile |
| Pre-conv, QKV | `q4df_gconv_pre_actq8` fuses conv and activation quantization; `q4df_i8_dpas_m8_ks8` is already XMX | `dflash2_grouped_conv_bf16`, `q4df_w4_m8` |
| RoPE and attention | `q4df_qkv_norm_rope_bf16` fuses scalar-per-lane Q/K norm, RoPE and V copy; `q4df_block_attn_xmx_bf16` uses BF16 DPAS for QK and PV | Unchanged; `NO_XMX_ATTN` selects `q4df_block_attn_split_bf16` |
| Merge, O projection | `q4df_attn_merge_actq8` fuses merge/quantization, `q4df_i8_dpas_m8_ks8` | `q4df_attn_merge_bf16`, `q4df_w4_m8`. Default Hq>16 uses separate merge and actq8. |
| Residual and norm (twice/layer) | `q4df_gconv_post_add_rmsnorm_bf16` fuses post-conv, residual update and next RMSNorm, with subgroup block reads/writes | Unchanged |
| MLP | Second conv-coefficient and pre-conv, `q4df_i8_dpas_m8_nosplit` for gate/up, `q4df_silu_mul_actq8`, `q4df_i8_dpas_m8_ks8` for down | BF16 pre-conv, `q4df_w4_swiglu_m8`, `q4df_w4_m8`. No `[8,12288]` gate/up buffer. |
| Compact head | `qwen4_lm_head_actq8`, `qwen4_lm_head_i8_vnni_dpas`, `q4df_topk16_s1`, `q4df_topk16_s2`, `dflash2_remap_ids` | Fused INT8 keeps actq8, replaces projection and S1 with `q4df_head_i8_top16`. W4 uses `q4df_head_w4_top16` without actq8. Both keep S2 and remap; ties use compact index before remap. |
| Selector | `qwen4_bf16_gemv_s8_m7` at N=256, `q4df_score_all_edges_f32`: vector loads, subgroup reductions, scalar result write | `SMALL_XMX` swaps only the GEMV; D2H candidate IDs/edges and host sampling unchanged |

Default = `1 + 5*14 + 7 = 78`. W4 body alone = 73, fused INT8 head alone = 77, W4 head
alone = 76, both W4 = 71. A compact ring miss adds a single gather kernel and synchronization:
`q4df_head_gather_rows` (INT8) or `q4df_head_gather_w4` (W4). These counts apply to eager and replay.

**Fallbacks.** `FAST_PROJ=0` uses separate `dflash2_grouped_conv_bf16`, `dflash2_add_rmsnorm_plain_bf16`,
`q4df_attn_merge_bf16`, `silu_mul_bf16`, `qwen4_actq8_rows`, and `qwen4_i8_vnni_dpas_m8` instead
of fused activation producers and specialized projections. `XE_DFLASH_BF16=1` omits activation
quantization and uses `launch_bf16_linear`'s small-N SIMD or `qwen4_bf16_gemv_m` path. `TOPK64` or
a selector wider than 16 selects `qwen4_topk64_s1/s2`. Target INT8 uses the same original head kernels
without remap. Target BF16 uses `lm_head_bf16_gemv_softcap`. Shadow XeBit4 uses the target's existing
`launch_linear` path (FWHT plus the configured XeBit4 DPAS or decode kernel), then `dflash2_bf16_to_f32`.
No `qwen4_i8_tiers.cl` kernel runs in the default compact path.

**Ingest.** For `1..8` committed rows the default uses `q4df_taps_gather_actq8_dev`, one split-K8
INT8 FC, `q4df_rmsnorm_actq8`, then five pairs of split-K16 INT8 K/V and `q4df_ctx_kv_norm_rope_store_dev_bf16`.
The final kernel combines K-norm, RoPE and ring K/V writes. W4 uses vectorized `q4df_taps_gather_dev_bf16`,
W4 FC, plain BF16 RMSNorm, and W4 K/V with the same store. Both issue 13 kernels. `INGEST_BF16` uses
the BF16 version of these projections. For more than eight rows the eager path uses `q4df_taps_gather_bf16`
and `dflash2_ctx_kv_norm_rope_store_bf16`; the default FC/KV use `qwen4_bf16_gemm_xmx_fast/v2`
or split small-N GEMV for eligible short chunks, and W4 uses `q4df_w4_m16`.

## Validation

`ocloc` 26.05 and 26.44 both report SIMD16, 128 GRF and zero spill bytes for **all seven** new
kernels on `bmg_g21` and `bmg_g31`. Shared local memory per workgroup: 0 bytes for gather;
8,192 for M16 and SwiGLU; 4,096 for M8, small BF16 and both head kernels. This is compiler
metadata, not measured occupancy. On 26.05, the 20 original kernel text sections match the base
in each of the four original module/architecture combinations. With 26.44 the original
`q4df_block_attn_xmx_bf16` spills 640 bytes in the decode module; keep the production pack and
build just `dflash_xmx` for the A/B. G31 disassembly contains `dpas.8x8` in all six new compute
kernels; the seventh kernel gathers and quantizes rows without a matrix multiply.

```sh
g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_dflash_w4_cpu.cpp -o build/test_dflash_w4_cpu
build/test_dflash_w4_cpu
python3 tests/audit_static.py
```

The CPU subgroup model reports zero mismatches for exact dyadic BF16 dots, INT8 VNNI dots/top-16
(ties and partial tiles), and W4 near/far/ring row replacement. The W4 check exercises the production
packer, independent scalar quantization and projection, multiple N/K tiles, split K, zero groups
and M=1,5,7,8,9,16,17,31,64. With seeded normal activations, 64 synthetic channels at K=2048
give 18.72 dB output SQNR and 132/158 matching top channels. The first 256 channels of the actual
layer-0 Q projection give 17.88 dB and 128/158. Those are channel maxima, **not** next-token
agreement, draft acceptance or a B70 execution test.

To reproduce the real-weight check without downloading the full checkpoint:

```sh
url=https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8/model.safetensors
curl -fL --range 386454608-387503183 --max-filesize 1048576 "$url?qrows256=1" -o build/dflash2-qrows.bf16
echo '4cda98fc33edbd116ef50d31fcbc039fc7414d501c7d3acff5bd5237dc10e131  build/dflash2-qrows.bf16' | sha256sum -c -
build/test_dflash_w4_cpu build/dflash2-qrows.bf16
```

Before enabling any switch by default, compare serial and drafted greedy token IDs on the B70.
Run the same compact vocabulary, prompt IDs and K in alternating control/candidate/control arms.
Measure accepted draft tokens, propose time, ingest time and end-to-end decode rate separately.
Include ring replacements, long-context prefill and two active slots. Profile eager execution
separately from timed graph replay. A smaller weight buffer alone does not establish a speedup.
