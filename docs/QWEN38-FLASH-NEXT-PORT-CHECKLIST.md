# Qwen3.8-Flash-Next Kernel Port Checklist

Audit target: `qwen4_exp_text` with `H=2560`, `4*H=10240`, `I_moe=640`, `E=512`, `top_k=10`, `gdn_hv=48`, 64 layers, and the 25.6 GiB LM4 PLE table. The host-side loader and scratch sizing are dimension-parameterized, but serving remains fail-closed until every item in section B is ported and recompiled with zero spills on both `bmg_g21` and `bmg_g31`.

Line numbers below were checked directly against the files in this branch. They are source-line references for the port, not stable API contracts.

## A. Ready as-is for Flash-Next geometry

These kernels already take the dimensions that change at Flash-Next scale as runtime arguments. They still rely on the dimensions that do **not** change (`64-row` GDN chunks, `head_dim=256` QSA, `128-wide` GDN heads, power-of-two Hadamard blocks), which the host guard checks separately.

- `kernels/qwen3_gdn.cl:154` `qwen3_gdn_conv_silu_bf16` takes `C`, `in_stride`, `ab_offset`, and `ab_dim` at runtime (`:162-166`). It is ready for the larger QKV channel count when the convolution kernel remains 4.
- `kernels/qwen3_gdn.cl:213` `qwen3_gdn_step_f32` takes `Hk`, `Hv`, and `ab_stride` at runtime (`:220-223`). The hardcoded `128` is the per-head key/value width, unchanged by the target geometry.
- `kernels/qwen3_gdn.cl:304` `qwen3_gdn_norm_gate_bf16` takes `C_qkv`, `z_stride`, and `Hv` (`:309-311`). It is ready for `Hv=48` at the same 128-wide head layout.
- `kernels/qwen4_ops.cl:2065` `qwen4_gdn_prep_qkab_f32` takes `Hk`, `Hv`, and `ab_stride` (`:2074-2076`) and derives the QKV stride at `:2081-2082`.
- `kernels/qwen4_ops.cl:2135` `qwen4_gdn_step_pipelined_f32` takes `Hk` and `Hv` (`:2143-2145`).
- `kernels/qwen4_ops.cl:5040` `qwen4_gdn_wy_prep_c64` takes `Hk`, `Hv`, and `n_chunks` (`:5052-5055`); `64x128` is the fixed WY block/head geometry.
- `kernels/qwen4_ops.cl:5500` `qwen4_gdn_wy_recur_c64` takes `Hv` and `n_chunks` (`:5509-5511`). The launch grid scales with `Hv`, so `gdn_hv=48` is covered without source edits.
- `kernels/qwen4_ops.cl:835` `qwen4_qsa_sparse_attn_stage1` takes `Hq`, `Hkv`, and `num_splits` (`:843-845`); `256` is the fixed attention head dimension.
- `kernels/qwen4_ops.cl:2357` `qwen4_qsa_xmx_prefill` takes `Hq` and `Hkv` (`:2366-2368`). Its union arrays are dimensioned for the current 512 selected groups and are covered by the indexer item in section B if `indexer_budget / indexer_compress_ratio` changes.
- `kernels/qwen4_ops.cl:220` `qwen4_bf16_linear` takes runtime `N,K` (`:224-225`). The important Flash-Next dense widths are multiples of the kernel's 128-column tiling assumptions: `2560 % 128 == 0`, `640 % 128 == 0`, `10240 % 128 == 0`, and `6144 % 128 == 0`.
- `kernels/qwen4_ops.cl:2250` `qwen4_bf16_gemm_xmx_fast` and `kernels/qwen4_ops.cl:2844` `qwen4_i8_gemm_xmx_fast` take runtime `M,N,K`; use them only within the host `K <= 8192` envelope until section B's host memory item is fixed.
- `kernels/qwen4_moe_kernels.cl:138` `qwen4_moe_bucket_scan32`, `:236` `qwen4_moe_w4a8_dpas_tile_bf16`, `:339` `qwen4_moe_w3a8_dpas_tile_bf16`, `:1073` / `:1181` tile64 variants, and `:2796` tile128 variant already take expert count, row count, `N`, and `K` through their ABIs. They remain subject to the bucket producer and activation-quantization fixes below.
- `kernels/qwen4_moe_kernels.cl:869` `qwen4_fwht128_bf16` operates on fixed 128-wide Hadamard blocks and is width-count agnostic.

## B. Must specialize or fix before enabling `qwen4_exp_text`

### B1. Router and top-k ABI (`E=512`, `top_k=10`)

1. `kernels/qwen4_ops.cl:971` `qwen4_router_topk8_bf16`
   - Hardcoded assumptions: weight shape `[256,H]` at `:973`; output `[M,8]` at `:975-976`; `local float logits[256]` at `:984`; one thread per expert with local size 256 at `:968-970`; top loop `k < 8` at `:1038`; sentinel `256` at `:1040` and `:1047`; output stride 8 at `:1066-1067`.
   - Required change: add `E` and `TOPK` ABI arguments, size/loop expert storage dynamically or use a two-pass 512-expert kernel, preserve exact tie ordering, and write `[M,TOPK]`. A 512-lane single workgroup is not a drop-in replacement on Xe2 because the present algorithm depends on 16 subgroups of 16 lanes.
   - Spill risk: high if `rv[16]` becomes `rv[32]` per lane. Prefer a two-pass 16x32 layout or distributed histogram/top-k rather than doubling the register array on `bmg_g21`/`bmg_g31`.

2. `kernels/qwen4_ops.cl:1344` `qwen4_router_topk8_from_logits`
   - Hardcoded assumptions: `[M,257]` at `:1345`; row stride `257` at `:1357`; shared gate column `256` at `:1360`; sixteen experts per lane (`v[16]`, loops at `:1364-1383`); `best_i[8]`/`best_v[8]` at `:1385-1386`; top loop `k < 8` at `:1388`; `lane < 8` and output stride 8 at `:1407-1413`.
   - Required change: make row stride `E+1`, shared-gate column `E`, expert-per-lane count `E/16`, and `TOPK` explicit. Preserve the BF16-rounded renorm exactly.
   - Spill risk: `v[32]` plus `best_i[10]`/`best_v[10]` is very likely to spill if kept in one subgroup. Use a two-phase local-memory reduction or a bitonic top-k network sized for 512.

3. `kernels/qwen4_ops.cl:6713` `qwen4_router_topk8_group_m8`
   - Hardcoded assumptions: `[M,257]` and output `[M,8]` at `:6714-6716`; group output `[3*64]` at `:6718`; `s_e[64]`/`s_lead[64]` at `:6722-6723`; row stride 257 and shared column 256 at `:6729-6731`; sixteen experts per lane at `:6734-6752`; top loop `k < 8` at `:6757`; `P=M*8` at `:6789`; all grouping loops assume at most 64 routed pairs at `:6790-6825`.
   - Required change: split routing from grouping or enlarge the launch shape. Flash-Next decode batch 8 has `8*10=80` routed pairs, so `s_e[64]` overflows even after `E` is fixed. Size the pair arrays for `8*TOPK`, make the group output stride explicit, and carry `E/TOPK` through the ABI.
   - Spill risk: severe if the existing fused router is simply widened. A separate 512-router plus compact grouping kernel is the safer zero-spill route.

### B2. MoE reduce, fused down-reduce, and grouped decode

4. `kernels/qwen4_ops.cl:1074` `qwen4_moe_reduce_add_shared_bf16`
   - Hardcoded assumption: routed input/output and weights are `[M,8]` at `:1075-1076`; reduction loop `k < 8` at `:1086`; flattened pair index `m*8+k` at `:1087-1088`.
   - Required change: pass `TOPK`, use `m*TOPK+k`, and keep the ordered FP32 accumulation sequence bit-exact for Qwen4-35B-A3B when `TOPK=8`.

5. `kernels/qwen4_moe_kernels.cl:982` `qwen4_moe_x4_down_red_prerot`
   - Hardcoded assumptions: eight subgroups are eight experts (`:976-979`); `slm_exp[8][16]` at `:995`; `p=m*8+sg` at `:1001`; `Ids`/`Weights` are `[M,8]` at `:988-989`.
   - Required change: launch/encode `TOPK` expert slots explicitly. For `top_k=10`, 128 threads are no longer one subgroup per expert; use either 160 threads with 10 active subgroups or a two-stage 8+2 reduction that preserves the specified accumulation order.
   - Spill risk: moderate. Adding two more expert subgroups increases SLM little, but naively unrolling two extra partial reductions in registers can spill on both Battlemage variants.

6. `kernels/qwen4_moe_kernels.cl:1406` `qwen4_moe_x3_down_red_prerot`
   - Same top-8 assumptions: `slm_exp[8][16]` at `:1419`, `p=m*8+sg` at `:1425`, and `[M,8]` ABI comments at `:1412-1413`.
   - Required change: same `TOPK` treatment as the XeBit4 variant, with the XeBit3 nibble ordering kept bit-identical for the 35B control.

7. `kernels/qwen4_moe_kernels.cl:1897` `qwen4_moe_x4_down_red_prerot_sh`, `:2231` `qwen4_moe_x4_down_red_prerot_grp`, and `:2370` `qwen4_moe_x4_down_red_prerot_grp_routed`
   - Hardcoded assumptions: these are built around the eight-routed-expert decode shape and the grouped launch contract emitted by `qwen4_moe_group_m8`; the group payload is documented as `[3*64]` at `kernels/qwen4_ops.cl:6718` and `kernels/qwen4_moe_kernels.cl:2126`.
   - Required change: parameterize routed-pair count and group capacity. Flash-Next needs at least 80 pairs for M=8 and `E=512` expert IDs in grouping metadata.
   - Spill risk: high in fused shared-expert variants. Measure both `bmg_g21` and `bmg_g31`; do not assume the extra two routes fit in the existing 128-GRF budget.

8. `kernels/qwen4_moe_kernels.cl:2043` `qwen4_moe_group_m8`
   - Hardcoded assumptions: group metadata capacity 64 and the matching `s_e[64]` layout in the producer (`kernels/qwen4_ops.cl:6722`).
   - Required change: use a runtime pair capacity/stride and support `P=M*TOPK`; increase metadata storage or generate compact variable-length work items.
   - Spill risk: low for grouping itself, but the surrounding scan can become SLM-bound if written naively for 512 experts.

9. `kernels/qwen4_moe_kernels.cl:2631` `qwen4_moe_x4_down_bf16_xmx_grp`
   - Hardcoded assumptions: consumes the same 64-pair grouped contract; XMX tile mapping assumes the current `top_k=8` decode batch packing.
   - Required change: update grouped-pair indexing and tile masks for `top_k=10`; retain a same-output control for `top_k=8`.

10. `kernels/qwen4_i8_tiers.cl:540` `qwen4_i8_moe_decode`
    - Hardcoded assumptions: the decode kernel uses the 8-expert register/SLM arrangement (`slm_exp[8][16]` appears in the corresponding implementation region beginning at `:540`) and `[M,8]` routing ABI.
    - Required change: `TOPK` runtime/compile-time parameter plus a verified accumulation-order design for ten experts.
    - Spill risk: high. This kernel already uses a dense 128-GRF schedule; adding two expert lanes without restructuring is expected to spill.

### B3. Prefill bucketing and activation quantization

11. `kernels/qwen4_moe_kernels.cl:2972` `qwen4_moe_bucket_slm`
    - Hardcoded assumptions: comment requires `B=E+1 <= 512` at `:2968`; `local int hist[512]` at the kernel body; `B=E+1` then bins expert `E` as the invalid bucket.
    - Exact failure at Flash-Next: `E=512` gives `B=513`, so the final invalid-bin entry is outside `hist[512]`; even valid expert 511 plus the invalid bucket cannot both be represented.
    - Required change: use `hist[513]` (or a two-pass 256-bin scan) and adjust the scan loop, which currently scans in 256-bin chunks. Preserve the deterministic tile order.
    - Spill risk: low compute risk, but SLM use increases slightly; verify zero spills because the kernel is launch-critical for prefill.

12. `kernels/qwen4_moe_kernels.cl:575` `qwen4_moe_silu_actq8_had128`
    - Hardcoded assumptions: `local float slm_max[4]` and comments say it is single-pass only for `I in {128,256,512}`; `n_sg = I >> 7`; each subgroup handles exactly one 128-element block.
    - Exact failure at Flash-Next: `I_moe=640` means five 128-wide blocks/subgroups, but only four subgroup maxima fit and the launch shape implied by the comment is wrong for 640.
    - Required change: support five (preferably runtime `I/128`) subgroups, size `slm_max` dynamically or to a bounded maximum, and launch `I/16` threads consistently. `640 % 128 == 0`, so no tail-block kernel is needed.
    - Spill risk: low; the per-lane `v[8]` block remains unchanged.

### B4. Hyper-Connection kernels (`H=2560`, `4H=10240`)

13. `kernels/qwen4_ops.cl:1420` `qwen4_hc_comb_norm_inj_bf16`
    - Hardcoded assumptions: `if (H == 2048)` fast path at `:1448`; injection row stride uses `2048` at `:1517` and total HC stride `8192` in the macro use at `:1519`.
    - Required change: derive the vector width and injection strides from runtime `H`/`4H`; add a `10240` stride path or make the uint4 loop dynamic. If `hc_lowrank` changes, the low-rank inject width also becomes runtime-sized.
    - Spill risk: moderate. A generic loop is safe for width but may cost registers in the fused norm/inject body.

14. `kernels/qwen4_ops.cl:3184` `qwen4_hc_comb_norm_actq8_inj_bf16` and `:3351` `qwen4_hc_comb_norm_actq8_inj_ar_bf16`
    - Hardcoded assumptions: comments/vector schedule are built around `H=2048` (`one uint4 per thread`, `:3219-3221` in the first implementation); grid `(4,M)` at `:3181` assumes `hc_count=4`.
    - Required change: parameterize stream count and stream width. Flash-Next still uses `hc_count=4` in the host guard target but each stream is 2560 wide, so the vector count per thread changes.
    - Spill risk: high if the whole row is held in registers; use a looped uint4 schedule rather than widening the current fully unrolled row.

15. `kernels/qwen4_ops.cl` HC up/down families (`qwen4_hc_up_gate_mix_bf16` at `:197`, `qwen4_hc_up_mix_fused_bf16` at `:1722`, `qwen4_hc_down_silu_inj_bf16` at `:1609`, and the INT8/VNNI variants at `:2615`, `:2734`, `:3590`, `:3701`, `:4122`, `:4209`, `:4289`, `:4369`, `:4484`, `:4578`)
    - Hardcoded assumptions: these implementations use the current `4H=8192`, `hc_lowrank=256` tiling and output/injection strides. The exact line-local constants must be re-audited when the first HC kernel is opened; the entry points above are the complete dispatch family used by `src/qwen4_model.cpp`.
    - Required change: carry `H`, `hc_count*H`, and `hc_lowrank` as runtime values or generate a second specialization. Verify partial-reduction buffer sizing (`d_hc_dn_part_`) for `K=10240` before enabling the fast path.
    - Spill risk: high for fused BF16 and VNNI variants; benchmark both 128-GRF and 256-GRF builds.

16. `kernels/qwen4_i8_tiers.cl:1010` `qwen4_hc_down_w8a16_dec_sk`, `:1115` `qwen4_hc_up_w8a16_dec_f`, `:1224` `qwen4_hc_down_w8a16_pre`, and `:1373` `qwen4_hc_up_w8a16_pre`
    - Hardcoded assumptions: current `K <= 8192`/low-rank tiling. Comments in this file already describe `H/32` and per-2048 stream tile counts (for example `:940` and `:1044`).
    - Required change: extend the K loop and partial reduction geometry for `K=10240`, then re-tile to avoid crossing the host `lin.K <= 8192` guard only after the memory envelope is enlarged.
    - Spill risk: high. The decode variants are tightly scheduled; a naive `10240` unroll is expected to spill on `bmg_g21` and `bmg_g31`.

### B5. PLE / N-gram table path (25.6 GiB LM4)

17. `src/qwen4_ngram.hpp:556-564` and `:600`
    - Hardcoded assumptions: gather output is documented and strided as `[M,2048]`; row decoding assumes sixteen 128-wide heads (`16*128=2048`).
    - Required change: derive row width from `ple_embed_dim` and head count from `ple_embed_dim/128` or explicit LM4 metadata. Validate the new 25.6 GiB table row count, row stride, endian format, and hash fanout before upload/use.
    - Spill risk: host-side only, but a wrong stride corrupts every PLE row silently; keep the fail-closed guard until inspected.

18. `kernels/qwen4_ops.cl:313` `qwen4_ple_gate_norm_bf16`
    - Audit result: the arithmetic loops already use runtime `H` (`:322`, `:343`, `:366`, `:386`, `:402`); the only fixed dimension is the four-stream launch grid `(4,M)` documented at `:311`. It is width-ready for `H=2560` when Flash-Next keeps `hc_count=4` and the PLE value row width equal to `H`.
    - Required change: none for `hc_count=4, ple_dim=H`. If the LM4 table keeps a different `ple_embed_dim`, split the ABI into independent `ple_dim` and `hc_dim` strides instead of reusing `H`; do not infer that case from table size.

19. `kernels/qwen4_ops.cl:409` `qwen4_ple_dilated_conv_add_bf16`
    - Audit result: channel count `C` is already a runtime argument (`:417`) and all ring/data indexing uses that runtime stride (`:425-456`); `C=10240` needs no stride edit. The fixed contract is convolution width 4, dilation 3, and the 32-position ring documented at `:408`.
    - Required change: none if Flash-Next keeps `ple_conv_kernel_size=4` and dilation 3. Otherwise parameterize tap count, dilation, and ring capacity while preserving causal ordering exactly across prefill chunk boundaries.
    - Spill risk: low compute risk, but commit-vs-prefill ring behavior must be validated independently because a phase error is silent.

### B6. Host/L0 memory envelope

20. `src/qwen4_model.cpp:2206` and `src/qwen4_model.cpp:2300` (line numbers in this branch)
    - `launch_linear` currently routes XMX only when `lin.K <= 8192` and the INT8 tier fails closed for `lin.K > 8192`.
    - Flash-Next HC projections have `K=10240`, so they cannot use the current fast INT8/XMX paths even after the kernels are widened.
    - Required change: enlarge device partial buffers (`d_hc_dn_part_` and any per-tile partials), audit atomic ordering, then raise or parameterize the guard only after zero-spill kernels exist. Keep the fail-closed error until that memory envelope is proven.

21. Whole-model memory envelope (`E=512`, 64 layers, 25.6 GiB PLE)
    - The routed-expert weight footprint doubles per layer and the layer count grows from 40 to 64. A single 32 GB card cannot use the current all-resident weight policy.
    - Required change: design this together with the Track B v2 three-tier residency plan: hot device slots, pinned host expert mirror, and demand/NVMe or 3-tier fallback. The existing MoE-cache sizing logic is the correct control plane, but `K` must remain below `E` and the copy engine must be overlapped with dense work.

## C. Enablement order

1. Port the bucket overflow first (`B3.11`) even for experimentation; it is a memory-safety bug at `E=512`.
2. Port routing/top-k (`B1`) and activation quantization (`B3.12`), because every MoE path depends on them.
3. Port MoE decode/reduction (`B2`) with a `top_k=8` bit-exact control, then prefill grouped paths.
4. Port HC (`B4`) and the host K envelope (`B6.20`) as one measured arm.
5. Port PLE (`B5`) only after the LM4 table layout is independently inspected.
6. Remove one item at a time from the host fail-closed guard in `src/qwen4_model.cpp`; do not replace the itemized guard with a geometry bypass.
