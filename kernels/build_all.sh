#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

# Build ALL xe-serve OpenCL kernels for:
#   - bmg_g21 (Intel Arc Pro B50 / B60 / Arc B580 / B570)
#   - bmg_g31 (Intel Arc Pro B65 / B70)
#   - lnl_m (Intel Lunar Lake Xe2-LPG iGPU — Arc 130V / 140V, optional)
#   - ptl (Intel Panther Lake Xe3-LPG iGPU — Arc B390, optional)
#   - acm_g10 (Intel Arc A770 / A750 / A580 / A770M — DG2/Xe1, DG2 fork)
#   - Portable SPIR-V (.spv) fallback for any other Intel Xe GPU
# Enforces hard 0-spill + exact kernel count gate via .ze_info on the Xe2 targets.
# With KERNEL_DEVS=...,acm_g10 the DG2 target is built too; GATE_FREE_DEVS and
# ALLOW_MISSING_KERNELS relax the gates for bring-up (see docs/DG2.md).
# With --igpu-targets (or KERNEL_DEVS=lnl_m,ptl), native iGPU AOT binaries are
# built when supported by the host ocloc toolchain (default release pack stays
# bmg_g21 + bmg_g31 + portable SPIR-V).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build

python3 - "$@" << "INNER_PY"
import os, re, struct, subprocess, shutil, hashlib, json, sys, tempfile, fcntl
from pathlib import Path

root = Path(".")
outdir = root / "build"

# (stem, cl_file, options, expected_kernel_count, check_all_zero_spill, dispatched_prefixes)
TARGETS = [
    # 58 = 48 + the NemotronH kernels nh_mamba_conv_silu_step_bf16, nh_mamba_ssm_step_bf16,
    # nh_gated_rmsnorm_bf16, nh_relu2_bf16, nh_router_sigmoid_topk, nh_mamba_conv_silu_chunk_bf16,
    # nh_mamba_conv_state_chunk_bf16 and nh_mamba_ssm_chunk_bf16 (8 = 5 step + 3 prompt-chunk kernels)
    # + logit_mass_f32_stage1/2 (top-p sampling from the GPU top-64); 59 adds the NemotronH XMX prompt attention
    # attn_prefill_gqa_xmx_d128.
    # 64 = 59 (v0.13.1 NemotronH + logit_mass + attn_prefill_gqa_xmx_d128) + 5 (v0.14.0 attn_gqa_xmx_d256,
    # qwen4_ms_attn_gqa_xmx_d256_s1, and 3 Llama INT8 KV kernels).
    # 67 = 64 + 3 (Gemma-4 shared-U D512 BF16/INT8 XMX prefill + Llama D256 XMX prefill).
    # 75 = 67 + 8 (Wave 3B 128-GRF cooperative SLM FlashDecoding attn_gqa_slm_* x7 + qwen3_gdn_decode_core_m1).
    # 77 = 74 + 3 (Gemma-4 26B-A4B prefill kernels: gemma4_router_rows8_bf16, gemma4_qkv_norm_rope_store_tab_bf16, gemma4_rope_table_f32, #110).
    # 79 = 77 + 2 (GPU sampler filters: xe2_logit_sparse_penalties_f32, xe2_logit_bitmask_f32).
    # 81 = 79 + 2 (gemma4_ple_inputs_int8 + qwen3_gdn_decode_core_m1_bf16s).
    # 85 = 81 + 4 NemotronH multi-slot decode kernels (nh_mamba_conv_silu_step_slots_bf16,
    # nh_mamba_ssm_step_slots_bf16, nh_qkv_rope_store_slots_bf16, attn_gqa_bf16_d128_slots).
    # 86 = 85 + nh_mamba_ssm_rows128_bf16 (direct register scan with optional speculative checkpoints).
    # 87 = 86 + gelu_tanh_mul_split_bf16 (eliminates 2x d2d_2d copies on Gemma-4 EXL3 MoE).
    # 94 = 87 + 7 Llama M9 multi-slot / m32 kernels.
    # 102 = 97 + 5 zero-wait in-graph sampling kernels (xe2_sample_mass_rows_s1/s2,
    # xe2_sample_gumbel_argmax_s1/s2, xe2_sample_top64_draw).
    ("xe2_ops", "xe2_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     102, True, None),
    ("xe2_ops_decode128", "xe2_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DXE2_OPS_DECODE128_ONLY",
     19, False, ("attn_gqa_slm_", "qwen3_gdn_decode_core_m1", "xe2_logit_", "xe2_sample_")),
    # 57 = 61 - 4 dead kernels (ink2_bf16_gemv_f32, ink2_ctrl_down_bf16, ink2_ctrl_up_f32, ink2_sconv_attn_res_m1).
    ("inkling2_ops", "inkling2_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     57, True, None),
    ("inkling2_ops_decode128", "inkling2_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DINKLING2_DECODE128_ONLY",
     21, False, (
         "ink2_embed_norm", "ink2_rms_norm", "ink2_pair_rms_norm", "ink2_blend_rms_norm", "ink2_msg_pair_rms",
         "ink2_attn_res", "ink2_attn_prologue_all", "ink2_rel_attn_s",
         "ink2_rel_attn_local_1pass", "ink2_rel_attn_combine_gate_sink", "ink2_sconv_", "ink2_moe_reduce_sconv",
         "ink2_router_topk",
         "ink2_nvfp4_moe_w13_swiglu", "ink2_nvfp4_moe_w2_expert",
         "ink2_mxfp8_moe_w13_swiglu", "ink2_mxfp8_moe_w2_combine", "ink2_argmax",
         "ink2_exl3_swiglu_softcap_had128_f16", "ink2_logit_softcap_f32",
     )),
    ("qwen3_gdn", "qwen3_gdn.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     18, True, None),
    # 9 original DFlash kernels plus Nano convolution and two tree masks.
    ("qwen3_dflash2", "qwen3_dflash2.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     12, True, None),
    ("lfm3_ops", "lfm3_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     12, True, None),
    ("hy41_ops", "hy41_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     48, True, None),
    ("hy41_ops_decode128", "hy41_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DHY41_DECODE128_ONLY",
     43, True, None),
    ("hy41_xmx_ops", "hy41_xmx_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     22, True, None),
    ("hy41_xmx_ops_decode128", "hy41_xmx_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DHY41_XMX_DECODE128_ONLY",
     12, True, None),
    ("hy41_dfly_ops", "hy41_dfly_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt",
     20, True, None),
    ("hy41_gpu_route", "hy41_gpu_route.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt",
     6, True, None),
    ("hy41_exl3_ops", "hy41_exl3_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt",
     7, True, None),
    ("qwen3_verify_shared_kv", "qwen3_verify_shared_kv.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     1, True, None),
    # 8 = 6 + qwen4_loop_lr_down_xmx, qwen4_loop_lr_up_xmx (XMX tiled prefill).
    ("qwen4_loop", "qwen4_loop.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     8, True, None),
    # 18 vision/M-RoPE kernels (incl. 2D-block vis_gemm_bf16_bias_2d, vis_sdpa_xmx_bf16/q128, GPU patchify/diff/sparse ViT).
    ("qwen4_vision", "qwen4_vision.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     18, True, None),
    # 39 = 35 + masked/row-pos multi-slot propose kernels (gconv_masked, post_inj_masked, qkv_norm_rope_pos)
    #      + q4df_cache_attn_xmx_rows_bf16 (NemotronH target decode / verify).
    ("qwen4_dflash2", "qwen4_dflash2.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     39, True, None),
    ("qwen4_dflash2_decode128", "qwen4_dflash2.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DQWEN4_DFLASH2_DECODE128_ONLY",
     24, False, (
         "q4df_taps_gather_dev_bf16", "q4df_ctx_kv_norm_rope_store_dev_bf16",
         "q4df_ctx_kv_norm_rope_store_dev_i8",
         "q4df_taps_gather_rows_bf16", "q4df_ctx_kv_norm_rope_store_rows_bf16",
         "q4df_ctx_kv_norm_rope_store_rows_i8",
         "q4df_gconv_masked_bf16", "q4df_gconv_post_add_rmsnorm_inj_masked_bf16",
         "q4df_qkv_norm_rope_pos_bf16",
         "q4df_taps_gather_actq8_dev", "q4df_rmsnorm_actq8",
         "q4df_gconv_pre_actq8", "q4df_silu_mul_actq8",
         "q4df_attn_merge_actq8", "q4df_gconv_post_add_rmsnorm_bf16",
         "q4df_gconv_post_add_rmsnorm_inj_bf16",
         "q4df_i8_dpas_m8_", "q4df_i8_dpas_m16_", "q4df_i8_lm_head_inplace_",
     )),
    # Loaded only for the drafter XMX/W4 switches (12 = 9 + 3 opt-in XeDraft-v2 head kernels);
    # install.sh still requires it in every pack.
    ("dflash_xmx", "dflash_xmx.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt",
     12, False, ("q4df_", "xedraft_v2_head_")),
    ("inkling2_dspark", "inkling2_dspark.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     14, True, None),
    ("xebit3_kernels", "xebit3_kernels.cl",
     "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread",
     12, True, None),
    ("xebit3_kernels_decode128", "xebit3_kernels.cl",
     "-cl-std=CL3.0 -cl-mad-enable -DXEBIT3_DECODE128_ONLY",
     8, False, (
         "xebit3_decode_fused", "xebit3_dpas_m8", "xebit3_dpas_m16", "xebit3_dpas_m32",
     )),
    # 39 = 40 - 1 dead kernel (hf_dpas_m64_n16); decode128 prunes 8 prefill-only MoE/m64 kernels.
    ("hf_int4_kernels", "hf_int4_kernels.cl",
     "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread",
     39, True, None),
    ("hf_int4_kernels_decode128", "hf_int4_kernels.cl",
     "-cl-std=CL3.0 -cl-mad-enable -DHF_INT4_DECODE128_ONLY",
     28, False, (
         "hf_decode_fused", "hf_moe_pair", "fused_fwht",
         "hf_dpas_m8", "hf_dpas_m16", "hf_dpas_m32",
     )),
    # 144 = 142 (v0.16.1 pruned) + 1 (qwen4_hc_comb_norm_actq8_pre_bf16, #102) + 1 (qwen4_router_gemv_topk8_group_m4, #156).
    # 145 = 144 + 1 (qwen4_qsa_sparse_attn_stage1_i8_fast cooperative GQA + 16-tok double-buffered decode).
    # 147 = 145 + 2 (qwen4_qsa_sparse_attn_stage1_g12 & qwen4_qsa_sparse_attn_stage1_i8_fast_g12).
    # 152 = 147 + 5 (qwen4_ep_* pure Expert Parallelism helpers).
    # 153 = 152 + 1 (qwen4_router_topk_e512_k10_sg16 zero-barrier SG16 E=512 top-10 router).
    # 166 = 157 + 9 (Wave 10B: qwen4_hc_comb_norm_i8only_pre_bf16, qwen4_hc_down_w8g32_a8_pre_m16_n256, qwen4_hc_up_w8g32_a8_i8hn_pre_m64, qwen4_gdn_conv_silu_prefill_qkab, qwen4_gdn_wy_prep_c64_kbf16, qwen4_gdn_wy_recur_c64{_bf16s}_v2_4v, qwen4_qsa_xmx_prefill_{dense,sparse}_2d_bf16).
    # 167 = 166 + 1 (Wave 11A: qwen4_hc_comb_norm_down_w8g32_a8_pre_m16_n256 fused HC Part1+Part2).
    ("qwen4_ops", "qwen4_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     171, True, None),
    # Provably lossless 2-stage certified lm_head (INT6-g128 bounds + compaction + BF16 rescore):
    # SIMD16 decode M=1, pure 256-GRF, 0-spill gated on bmg_g21 & bmg_g31, zero FP64.
    ("xe_certified_lm_head", "xe_certified_lm_head.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     3, True, None),
    ("qwen4_ops_decode128", "qwen4_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DQWEN4_OPS_DECODE128_ONLY",
     124, False, (
         "qwen4_hc_comb_norm_", "qwen4_hc_down_silu_", "qwen4_hc_up_mix_", "qwen4_hc_lr_actq8", "qwen4_hc_down_i8_vnni_dec", "qwen4_hc_up_i8_vnni_dec", "qwen4_lm_head_actq8", "qwen4_lm_head_i8_vnni_dpas",
         "qwen4_bf16_gemv",
         "qwen4_gdn_norm_", "qwen4_attn_gate_mul_", "qwen4_gdn_prep_", "qwen4_gdn_step_pipelined", "qwen4_gdn_conv_silu_prefill", "qwen4_gdn_conv_commit_ring_bf16",
         "qwen4_qsa_indexer_qk",
         "qwen4_qsa_topk512", "qwen4_qsa_sparse_attn_stage1", "qwen4_router_",
         "qwen4_qkv_gate_norm_rope_store_i8", "qwen4_qkv_gate_norm_mrope_store_i8",
         "qwen4_attn_gqa_i8_d256", "qwen4_qsa_sparse_attn_stage1_i8",
         "qwen4_moe_reduce", "qwen4_lm_head_i8_", "qwen4_tp_", "qwen4_ep_",
         "qwen4_topk64_", "qwen4_actq8_rows", "qwen4_i8_vnni_dpas_m8",
         "qwen4_x4_bf16_dpas_", "qwen4_gdn_step_m8", "qwen4_gdn_conv_silu_m8", "qwen4_gdn_decode_core_m1",
         "qwen4_gdn_core_m4", "qwen4_gdn_core_m8", "qwen4_ue_",
     )),
    # Packed INT4 QSA KV cache (--kv-quant int4): XMX prefill + split-K verify from 256-GRF, store/decode from 128-GRF.
    ("qwen4_kv_int4", "qwen4_kv_int4.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     6, True, None),
    ("qwen4_kv_int4_decode128", "qwen4_kv_int4.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DQWEN4_KV_INT4_DECODE128_ONLY",
     4, False, (
         "qwen4_qkv_gate_norm_rope_store_i4", "qwen4_qkv_gate_norm_mrope_store_i4",
         "qwen4_attn_gqa_i4_d256", "qwen4_qsa_sparse_attn_stage1_i4",
     )),
    # ManifoldKV QSA KV cache (--kv-quant manifold_{2b,s4d2b,3b,4b,4b_s4d2b,5b}): XMX prefill + split-K verify from 256-GRF, store/decode/multislot/coherence from 128-GRF.
    # 67 = 57 + 9 (m4_s4d2 asymmetric 4b-K/S4D-2b++-V family) + 1 (qwen4_mf_value_coherence_p16_s4d2).
    ("qwen4_kv_manifold", "qwen4_kv_manifold.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     67, True, None),
    ("qwen4_kv_manifold_decode128", "qwen4_kv_manifold.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DQWEN4_KV_MANIFOLD_DECODE128_ONLY",
     50, False, (
         "qwen4_qkv_gate_norm_rope_store_m", "qwen4_qkv_gate_norm_mrope_store_m",
         "qwen4_attn_gqa_m", "qwen4_attn_gqa_stage2_mf", "qwen4_qsa_sparse_attn_stage1_m",
         "qwen4_ms_qkv_gate_rope_store_m", "qwen4_ms_attn_gqa_m", "qwen4_ms_qsa_sparse_s1_m",
         "qwen4_mf_value_coherence_p16_s4d2",
         "qwen4_qkv_gate_rope_ki8_vmf4", "qwen4_attn_gqa_ki8_vmf4_d256", "qwen4_qsa_sparse_s1_ki8_vmf4",
     )),
    # 88 = 86 (v0.16.1 pruned) + 2 (grouped M=2..8 XeBit3 MoE verify kernels, #145).
    ("qwen4_moe_kernels", "qwen4_moe_kernels.cl",
     "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread",
     89, True, None),
    ("qwen4_moe_kernels_decode128", "qwen4_moe_kernels.cl",
     "-cl-std=CL3.0 -cl-mad-enable -DQWEN4_MOE_DECODE128_ONLY",
     72, False, (
         "qwen4_moe_x4_", "qwen4_moe_x3_", "qwen4_moe_xebit3_", "qwen4_fwht128_", "qwen4_x4_dec_prerot_",
         "qwen4_moe_group_", "qwen4_moe_bucket_slm", "qwen4_moe_gather_bf16", "qwen4_silu_mul_vec_bf16",
         "qwen4_moe_gather_i8", "qwen4_moe_silu_actq8_had128", "qwen4_moe_bucket_scan_par",
         "qwen4_moe_actq8_scatter_had128", "qwen4_moe_reduce_add_shared_inv_w_bf16", "nh_moe_",
     )),
    # GLM-5.3-Flash KDA/indexer/MLA helpers: one source, two GRF budgets.
    # 24 = 19 (removed 3 dead MLA expand/pad/compact kernels, added kda_prep, kda_step_prepped, kda_step_nobar and
    # qback/vproj XMX) + 5 prefill-only kernels from glm5_next_ops_prefill.h (kda_chunk_prep, kda_chunk_recur,
    # hc_fn_split, hc_mix_xmx, hc_sinkhorn). IGC inlines the float math builtins here, so no
    # Intel_Symbol_Table_Void_Program.
    # 28 = 26 + 2 (glm5_topk64_mass_s1, glm5_topk64_mass_s2 certified GPU top-64 + mass reduction).
    # 30 = 28 + 2 (glm5_mla_qback_vnni_bf16, glm5_mla_vproj_vnni_bf16 VNNI-packed MLA + single-pass M=9..16).
    # 33 = 32 + 1 (glm5_fp8w128_xmx_bf16_512 Local=512 256Mx128N prefill XMX FP8).
    ("glm5_next_ops", "glm5_next_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     33, True, None),
    # Same source without the prefill-only kernels (GLM5_DECODE128_ONLY): the decode and verify kernels at 128 GRF.
    ("glm5_next_ops_decode128", "glm5_next_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DGLM5_DECODE128_ONLY",
     25, False, ("glm5_",)),
    # DeepSeek-V4.1-Flash: one source, two GRF budgets; every kernel must be spill-free in both builds.
    # 64 = 65 - 1 dead kernel (dsv41_argmax); decode128 prunes 5 prefill-only kernels under DSV41_GRF128.
    ("deepseek_v41_ops", "deepseek_v41_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     64, True, None),
    # One 8-head group per subgroup on the narrower register file.
    ("deepseek_v41_ops_decode128", "deepseek_v41_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DDSV41_GRF128",
     58, False, ("dsv41_",)),
    # W8A16 INT8 tiers (XeBit4.9 / 5.5 / 6.2 / 8.3): one source, two GRF budgets. The prefill GEMMs are
    # dispatched from the 256-GRF build, the M-invariant decode kernels from the 128-GRF build.
    # 60 = 57 + 3 (W8g32 x A8 HC prefill: down m32_n256, down m32_n320, up m64).
    ("qwen4_i8_tiers", "qwen4_i8_tiers.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread -ze-opt-large-register-file",
     60, True, None),
    ("qwen4_i8_tiers_decode128", "qwen4_i8_tiers.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DQWEN4_I8_TIERS_DECODE128_ONLY",
     39, False, (
         "qwen4_i8_g128_decode", "qwen4_i8_row_decode", "qwen4_i8_row_decode_nosplit", "qwen4_i8_row_decode_pf",
         "qwen4_i8_moe_decode", "qwen4_i8_silu_mul_had128", "qwen4_i8_silu_had128_row_decode", "qwen4_i8_lm_head_row_w8a16",
         "qwen4_silu_mul_fwht128_actq",
         "qwen4_hc_down_w8a16_dec_sk", "qwen4_hc_up_w8a16_dec_f", "qwen4_hc_down_sk8_reduce",
         "qwen4_hc_down_w8a16_dec_sk4", "qwen4_hc_down_sk4_reduce",
         "qwen4_hc_up_w8a16_dec_fast", "qwen4_hc_up_w8a16_dec_fast_sk4_m1", "qwen4_hc_up_w8a16_dec_fast_sk4_m8",
         "qwen4_hc_down_w8a16_pre_s16", "qwen4_hc_down_w8a16_pre_n64", "qwen4_hc_up_w8a16_pre_v2", "qwen4_hc_up_w8a16_pre_v3",
         "qwen4_hc_down_w8g32_dec_sk", "qwen4_hc_up_w8g32_dec_fast_sk",
         "qwen4_hc_down_w8g32_pre_s16", "qwen4_hc_down_w8g32_pre_n64", "qwen4_hc_up_w8g32_pre_v3",
     )),
    # Batched multi-slot pointer-table decode (kernels/qwen4_multislot.cl): one launch per step for all
    # concurrent slots. Pure 128-GRF decode kernels, so every kernel is on the all-kernel 0-spill gate.
    ("qwen4_multislot", "qwen4_multislot.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt",
     21, True, None),
    # EXL3 MUL1 (qwen4_exl3.cl), 149 executable entries excluding the optional symbol table stub.
    # Dense: 10 decode + 12 Split-K (10 partial, 2 reduce) + 16 prefill, plus 4 LM-head projections.
    # MoE: 17 decode + 70 prefill + 7 pre32, including DeepSeek expert-slab kernels.
    # The remaining 13 handle input transforms, activations and weighted reduction.
    # 191 = 179 + 12 (t384 and t384_silu_row x b4..b10 for I_moe=384 TP=2 rank-0 AR straggler).
    # 193 = 191 + 2 (exl3_mul1_moe_dec_slab_b6_ha256, exl3_mul1_moe_dec_slab_b7_ha256).
    # 194 = 193 + 1 (exl3_mul1_moe_dec_slab_b6_ha256_fast).
    # 197 = 194 + 3 (exl3_mul1_moe_dec_slab_{b4,b5,b7}_ha256_fast).
    # (exl3_quad_* are #ifdef EXL3_DECODE128_ONLY and live exclusively in qwen4_exl3_decode128.)
    # 204 = 198 + 6 (exl3_mul1_lmhead_dec_b{5,6,7} + exl3_mul1_lmhead_dec32_b{5,6,7};
    # Honkware 2.12bpw ships head_bits=3 -> bits2=6, below the old b8 minimum).
    # 208 = 204 + 4 (exl3_mul1_{dense_dec,dense_dec_sk,moe_dec_slab,dense_pre_f16}_b2 for 1.0 bpw EXL3).
    ("qwen4_exl3", "qwen4_exl3.cl",
     "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread",
     208, True, None),
    # 83 = 82 (main #324) + 1 (exl3_moe_input_had128_pos_f16).
    # 84 = 83 + 1 (exl3_pair_dec_b10_ks2 single-wave qkv + z decode).
    # 86 = 84 + 2 (b8 LM-head rotation and projection with four hoisted sums).
    # 90 = 88 + 2 (exl3_pair_dec_b10_m16 + exl3_mul1_dense_dec_sk_b10_ha).
    # 92 = 90 + 2 (exl3_pair_dec_b12_m16 + exl3_mul1_dense_dec_sk_b12_ha).
    # 94 = 92 + 2 (exl3_mul1_moe_dec_slab_b6_ha256, exl3_mul1_moe_dec_slab_b7_ha256).
    # 95 = 94 + 1 (exl3_mul1_moe_dec_slab_b6_ha256_fast).
    # 98 = 95 + 3 (exl3_mul1_moe_dec_slab_{b4,b5,b7}_ha256_fast).
    # 102 = 98 + 4 (exl3_quad_rot_asum_mwg + exl3_quad_dec_b{6,8,10}).
    # 103 = 102 + 1 (exl3_input_had128_silu_mul_actq_row_reg 1-pass reg-only SwiGLU+H128+INT8 row prep).
    # 106 = 103 + 3 (exl3_input_had128_{actq_row_reg,gdn_norm_sig_actq_row,silu_gu_actq_row_reg}).
    # 110 = 106 + 4 (NemoChonk EXL3 three-bit expert decode).
    # 113 = 110 + 3 (exl3_mul1_lmhead_dec_b{5,6,7}; dec32 twins live in the main stem only).
    # 116 = 113 + 3 (exl3_mul1_{dense_dec,dense_dec_sk,moe_dec_slab}_b2 for 1.0 bpw EXL3).
    # 115 = 116 - 1 (exl3_moe_input_had128_gu_tok_i8_k2560 guarded out of decode128).
    ("qwen4_exl3_decode128", "qwen4_exl3.cl",
     "-cl-std=CL3.0 -cl-mad-enable -DEXL3_DECODE128_ONLY",
     115, False, (
         "exl3_pair_", "exl3_quad_", "exl3_sh_", "exl3_silu_mul_",
         "exl3_input_had128_", "exl3_moe_input_had128_", "exl3_moe_silu_mul_had128_", "exl3_moe_weighted_reduce",
         "exl3_mul1_dense_dec_", "exl3_mul1_lmhead_dec_", "exl3_mul1_moe_dec_", "exl3_mul1_moe_pre32_f16_",
     )),
    # L2-strip dequant-once dense EXL3 prefill (kernels/exl3_dense_prefill_l2.cl): decode a 128-multiple column strip of the
    # trellis weights into an L2-resident VNNI scratch once, then run a pure XMX GEMM with a fused H128/svh/bias epilogue.
    # 28 = 6 INT8 strip dequant (b4..b10) + 9 exact FP16 strip dequant (b4..b16) + 6 INT8 slab strip dequant (b4..b10)
    #    + INT8 g128 GEMM + INT8 g128 grouped GEMM + FP16 GEMM
    #    + INT8 row actq + fused SwiGLU INT8 row actq + register-cached fused-layout SwiGLU INT8 row actq
    #    + INT8 row pure-int32 GEMM
    # 30 = 28 + 2 exact-int32 Split-K (exl3_dp_gemm_i8_row_sk_p0, _p1)
    ("exl3_dense_prefill_l2", "exl3_dense_prefill_l2.cl",
     "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread",
     30, True, None),
    # Mistral 5 / NemoChonk (Nano 95B-A7B & Flash 422B-A24B): Wide Residual, GDP H=3, Shortcut Latent MXFP4 MoE,
    # FP8 1x32 UE8M0 & BF16 XMX linear, DSA MQA (528B FP8 KV + BF16 MTP KV + FP8 indexer + radix top-k).
    ("nemochonk_ops", "nemochonk_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     120, True, None),
    ("nemochonk_ops_decode128", "nemochonk_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DNC_DECODE128_ONLY",
     91, False, ("nc_",)),  # 82 + paired GDP, grouped scoring, 4 full-tile FP8 GEMVs
    # NemoChonk EXL3 experts: 7 = 8 - 1 dead kernel (nc_exl3_accum_lat_f32).
    ("nemochonk_exl3_ops", "nemochonk_exl3_ops.cl",
     "-cl-std=CL3.0",
     7, True, None),
    # Muse Glimmer 1.5 (30B) + DFlash-2 Assistant + Native ViT-G/14 Vision Encoder: fractional_q4 (gs=256), NVFP4 (gs=16),
    # BF16, int4_affine/int8_symmetric (gs=32) vision, centered sandwich RMSNorm, QAT fractional_q4 (gs=32) global KV,
    # cooperative 128-GRF SLM FlashDecoding, DFlash-2 grouped conv + bidirectional attn, and 256-GRF Xe2 XMX DPAS prefill.
    ("muse_glimmer_ops", "muse_glimmer_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     143, True, None),  # 142 + INT4 m16 verify on tiles with inline scales
    ("muse_glimmer_ops_decode128", "muse_glimmer_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DMG_DECODE128_ONLY",
     113, False, ("mg_",)),
    # 8 = Mistral 5 / NemoChonk Pixtral vision tower helpers (RMSNorm, 2D RoPE, scalar + XMX D128 attention,
    # SwiGLU, add, 2x2 patch merge, GELU-tanh); GEMMs reuse nemochonk_ops' nc_bf16_xmx_gemm_nt. 256-GRF, 0-spill gated.
    ("nemochonk_vision", "nemochonk_vision.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     9, True, None),
    # Optional DFlash-2 1-fork tree verification kernels (kernels/qwen4_tree_kernels.cl): pure 128-GRF, 0-spill gated.
    ("qwen4_tree", "qwen4_tree_kernels.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt",
     5, True, None),
    # Optional C-RHT-2b 34 B/group QSA indexer kernels (XE_QSA_INDEX=crht2b, 7.53x vs BF16 idx_pool): pure 128-GRF, 0-spill gated.
    ("qwen4_qsa_crht2b", "qwen4_qsa_crht2b.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt",
     3, True, None),
    # Optional zero-copy shared-prefix paged KV kernels (XE_KV_ZEROCOPY_PREFIX=1): INT8 KV, 0-spill gated.
    ("qwen4_paged_kv", "qwen4_paged_kv.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     9, True, None),
    # Optional zero-copy shared-prefix paged BF16 global KV kernels for Muse Glimmer (XE_MUSE_KV_ZEROCOPY=1): 0-spill gated.
    ("muse_paged_kv", "muse_paged_kv.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     4, True, None),
    # Optional XeDraft-v2 L2-resident 16K INT4 g128 shortlist draft head (kernels/xedraft_v2_l2_head.cl): pure 128-GRF, 0-spill gated.
    # 3 = 5 - 2 dead kernels (xedraft_v2_ring_gather_w4, xedraft_v2_other_logit_f32; plus dead helper xd2_bf16_to_f32).
    ("xedraft_v2_l2_head", "xedraft_v2_l2_head.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt",
     3, True, None),
    # Optional XeFITQ v4.1 decode, speculative verify, Zipf-MCKP embed gather & rotated LoRA merge
    # (kernels/xefitq_v4_decode.cl): pure 128-GRF, 0-spill gated on bmg_g21 & bmg_g31.
    # 82 = 73 + 9 (Phase B3 Crown: solo/pair/triple SIMD32 M=1 for k3p5, k5, and gen_even [12..96]).
    # 91 = 82 + 9 (Crown v2.1 Zipf lm_head: M=1 k4p5/k5/gen_even + batched M=2..16 XMX k4/k3p5/k4p5/k5/k6/gen_even).
    # 92 = 91 + 1 (Crown v2.3: xefitq_v4_quad_dec_m1_s32_gen_even).
    # 106 = 92 + 14 (H2: 1 solo k6 + 5 flattened-1D L=1024 pair/triple + 2 fused shared-expert M=1 + 6 pre-rot Zipf M=1/M=16).
    ("xefitq_v4_decode", "xefitq_v4_decode.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt",
     106, True, None),
    # Optional XeFITQ v4.1 XMX DPAS prefill (s8xs8 row + g128 + kslice + exact FP16 VNNI & fallback + 1/8 bpw Bresenham strips)
    # (kernels/xefitq_v4_prefill.cl): auto-large-GRF (eu=8 ActQ/Strip, eu=4 XMX GEMM), 0-spill gated on bmg_g21 & bmg_g31.
    # 55 = 57 - 2 dead kernels (xefitq_v4_prefill_had16_actq_s8_sat, xefitq_v4_prefill_had16_actq_s8_f16bias).
    # 63 = 55 + 8 (Exact-FP16: rot_f16_multi{2,3} + strip_f16_vnni_{k5,k5p5,k6,generic} + gemm_f16_vnni_{32x32,128x128}).
    # 70 = 63 + 7 (H2: multi-WG rot_f16_multi{2,3}_mwg_h2 + Muse multi4 / attn_sigmoid_gate / silu_mul rot_f16_mwg_h2 + 0-ULP had128_actq_s8_multi{2,4}).
    ("xefitq_v4_prefill", "xefitq_v4_prefill.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-enable-auto-large-GRF-mode",
     70, True, None),
    # Optional KroQ / XeFITQ v4.1 single-pass direct-register INT8 & Exact-FP16 XMX batch/spec-verify (M=2..32, H_128_out)
    # (kernels/xefitq_v4_batch_xmx.cl): pure 128-GRF, 0-spill gated on bmg_g21 & bmg_g31.
    # 36 = 23 (INT8 0x3600) + 13 (Exact-FP16 Horner cubic02 m16/m32 + f16 splitk_epilogue).
    # 40 = 36 + 4 (H2: 2-barrier mixed-even Exact-FP16 dense/pair/triple/quad m16).
    ("xefitq_v4_batch_xmx", "xefitq_v4_batch_xmx.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt",
     40, True, None),
    # Optional KroQ / XeFITQ v4.1 GPU-driven grouped MoE kernels (256-GRF M=128 + M=64 g128 + W10B M192 g128 + bucketed XMX)
    # (kernels/xefitq_v4_moe.cl): 256-GRF, 0-spill gated on bmg_g21 & bmg_g31.
    # 75 = 66 + 5 (grp_xmx_m32_g128_{k4,k3,k3p5,k5,generic}) + 4 (pre_m64_g128_{t512,t256}{,_silu}_generic).
    # 83 = 75 + 4 (Exact-FP16 bucket_rot_f16, bucket_rot_f16_gu, bucket_silu_rot_f16, grp_xmx_f16_m32_generic) + 4 (pre_m128_g128_{t512,t256}{,_silu}_generic).
    # 87 = 83 + 4 (H2: pre-rot M=1 MoE rot_gu/gateup_silu/down + specialized grp_xmx_f16_m32_h2).
    ("xefitq_v4_moe", "xefitq_v4_moe.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     87, True, None),
    # Optional 128-GRF companion for decode / small-batch / bucket-actq (row + g128 + tile_g128) / fused-actq kernels in kernels/xefitq_v4_moe.cl (2x thread occupancy).
    # 37 = 32 + 5 (Phase B3 Crown: grp_xmx_m32_g128_{k4,k3,k3p5,k5,generic}).
    # 41 = 37 + 4 (Exact-FP16 bucket_rot_f16, bucket_rot_f16_gu, bucket_silu_rot_f16, grp_xmx_f16_m32_generic).
    # 45 = 41 + 4 (H2: pre-rot M=1 MoE rot_gu/gateup_silu/down + specialized grp_xmx_f16_m32_h2).
    ("xefitq_v4_moe_decode128", "xefitq_v4_moe.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DXF_MOE_DECODE128_ONLY",
     45, True, None),
    # Optional MiniCPM-o 5.5 kernels (device-indexed INT4 g128 & BF16 MoE, 32M x 64N XMX worklist prefill,
    # multimodal scatter, MiniCPM-V 4.7 ViT, Whisper audio, and 20L Llama Talker): 0-spill gated on bmg_g21 & bmg_g31.
    # 47 = 49 - 2 dead kernels (mcpo_gelu_tanh_bf16, mcpo_gelu_exact_bf16); decode128 prunes 5 prefill-only kernels (14 -> 7).
    ("minicpmo55_ops", "minicpmo55_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     47, True, None),
    ("minicpmo55_ops_decode128", "minicpmo55_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DMINICPMO55_DECODE128_ONLY",
     7, True, None),
    # Optional in-graph 64B-coalesced posted-P2P / Host-USM mailbox & experimental INT32 ring collectives
    # (kernels/xe_p2p_mailbox.cl): pure 128-GRF, 0-spill gated on bmg_g21 & bmg_g31, 0 FP64.
    ("xe_p2p_mailbox", "xe_p2p_mailbox.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt",
     5, True, None),
]

def ze_info_text(payload: bytes) -> str:
    shoff = struct.unpack_from("<Q", payload, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", payload, 0x3A)
    secs = [struct.unpack_from("<IIQQQQIIQQ", payload, shoff + i * shentsize) for i in range(shnum)]
    stro = secs[shstrndx][4]
    for sec in secs:
        name = payload[stro + sec[0]:payload.index(b"\0", stro + sec[0])].decode()
        if name == ".ze_info":
            return payload[sec[4]:sec[4] + sec[5]].decode()
    raise SystemExit(".ze_info section not found")

def parse_stats(ze_yaml: str) -> dict[str, tuple[int, int]]:
    kblock = ze_yaml.split("kernels_misc_info:", 1)[0]
    if "per_thread_scratch_size" in kblock and "spill_size:" not in kblock:
        raise SystemExit("HARD 0-SPILL GATE FAILED: .ze_info schema drift (per_thread_scratch_size without spill_size)")
    stats = {}
    for m in re.finditer(r"- name:\s+([A-Za-z0-9_]+)\n(.*?)(?=\n  - name:|\Z)", kblock, re.S):
        kname, sec = m.group(1), m.group(2)
        if kname == "Intel_Symbol_Table_Void_Program":
            continue
        if "spill_size:" not in sec and "execution_environment:" not in sec and "simd_size:" not in sec:
            raise SystemExit(f"HARD 0-SPILL GATE FAILED: .ze_info schema missing spill_size and execution metadata on {kname}")
        grf = re.search(r"grf_count:\s+(\d+)", sec)
        spill = re.search(r"spill_size:\s+(\d+)", sec)
        if grf:
            stats[kname] = (int(grf.group(1)), int(spill.group(1)) if spill else 0)
    return stats

import concurrent.futures

ocloc_bin = os.environ.get("OCLOC", "ocloc")
only = {x.strip() for x in os.environ.get("ONLY_STEMS", "").split(",") if x.strip()}
DEVS = [d.strip() for d in os.environ.get("KERNEL_DEVS", "bmg_g21,bmg_g31").split(",") if d.strip()]
GATE_FREE = {d.strip() for d in os.environ.get("KERNEL_GATE_FREE_DEVS", "").split(",") if d.strip()}
ALLOW_MISSING = os.environ.get("ALLOW_MISSING_KERNELS", "") not in ("", "0")
IGPU_DEVS = ("lnl_m", "ptl")
FORCE = "--force" in sys.argv[1:]
IGPU_TARGETS = "--igpu-targets" in sys.argv[1:]
unknown_args = [a for a in sys.argv[1:] if a not in ("--force", "--igpu-targets")]
if unknown_args:
    raise SystemExit(f"Unknown build_all.sh argument(s): {unknown_args} (supported: --force, --igpu-targets)")
if IGPU_TARGETS:
    for ig in IGPU_DEVS:
        if ig not in DEVS:
            DEVS.append(ig)
if not DEVS:
    raise SystemExit("KERNEL_DEVS is empty")
# ocloc device string per target: the A770 family (PCI 0x5690-0x569x) is
# DG2 G12, not the desktop G10; using the wrong stepping makes
# zeModuleCreate reject the binary at load time.
OCLOC_DEV = {"acm_g10": os.environ.get("XE_DG2_OCLOC_DEVICE", "0x5690")}

def probe_ocloc_device(dev: str) -> tuple[bool, str]:
    ocloc_dev = OCLOC_DEV.get(dev, dev)
    with tempfile.TemporaryDirectory(prefix=f"ocloc-probe-{dev}-", dir=outdir) as td:
        probe_cl = Path(td) / "probe.cl"
        probe_cl.write_text("__kernel void xe_probe(void) {}\n")
        try:
            r = subprocess.run(
                [ocloc_bin, "compile", "-file", str(probe_cl), "-device", ocloc_dev,
                 "-64", "--format", "zebin", "-output", "probe", "-output_no_suffix",
                 "-out_dir", td],
                capture_output=True, text=True, timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            return False, str(e)
        if r.returncode == 0:
            return True, ""
        lines = [ln.strip() for ln in (r.stderr or r.stdout or "").splitlines() if ln.strip()]
        errs = [ln for ln in lines if "error" in ln.lower() or "invalid" in ln.lower() or "unknown" in ln.lower()]
        return False, (errs[0] if errs else (lines[0] if lines else f"rc={r.returncode}"))[:160]

skipped_igpu = []
if any(d in IGPU_DEVS for d in DEVS):
    supported_devs = []
    for dev in DEVS:
        if dev in IGPU_DEVS:
            ok, reason = probe_ocloc_device(dev)
            if not ok:
                skipped_igpu.append(dev)
                print(f"  [SKIP] iGPU target '{dev}' unsupported by host ocloc ({reason}); '{dev}' will use portable SPIR-V JIT")
                continue
        supported_devs.append(dev)
    DEVS = supported_devs
    if not DEVS:
        raise SystemExit(
            f"No requested KERNEL_DEVS are supported by host ocloc (skipped: {', '.join(skipped_igpu)}); "
            "LNL/PTL GPUs can still run via portable SPIR-V JIT."
        )
missing = []
unknown = only - {t[0] for t in TARGETS}
if unknown:
    raise SystemExit(f"Unknown ONLY_STEMS: {sorted(unknown)}")
selected = [t for t in TARGETS if not only or t[0] in only]

def mem_available_gb():
    try:
        info = Path("/proc/meminfo").read_text()
        for prefix in ("MemAvailable:", "MemTotal:"):
            for line in info.splitlines():
                if line.startswith(prefix):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return 0.0

def default_jobs():
    cpus = os.cpu_count() or 4
    mem_gb = mem_available_gb()
    mem_cap = int(mem_gb // 2) if mem_gb else cpus
    return max(1, min(cpus, 32, max(1, mem_cap)))

def default_cache_root():
    import sys
    sys.path.insert(0, str(Path("..").resolve() / "tools"))
    from xe_host_cache import path_is_ram_backed, pick_disk_dir, user_cache_root
    env_dir = os.environ.get("XE_KERNEL_BUILD_CACHE", "").strip()
    if env_dir:
        if path_is_ram_backed(env_dir):
            raise SystemExit("XE_KERNEL_BUILD_CACHE must be a disk directory, not tmpfs/ramfs")
        return Path(env_dir)
    root = user_cache_root()
    cands = []
    if root is not None:
        cands.append(root / "kernel-build-cache")
    cands.append(outdir / "cache")
    picked = pick_disk_dir(cands)
    if picked is None:
        raise SystemExit("no disk directory available for the kernel build cache")
    return picked

max_jobs = int(os.environ.get("BUILD_ALL_JOBS", str(default_jobs())))
cache_root = default_cache_root()
cache_root.mkdir(parents=True, exist_ok=True)
(cache_root / "locks").mkdir(parents=True, exist_ok=True)
(cache_root / "tmp").mkdir(parents=True, exist_ok=True)

INCLUDE_RE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.M)

def source_fingerprint(cl_file):
    h = hashlib.sha256()
    deps = []
    seen = set()

    def add(path):
        path = Path(path)
        key = str(path)
        if key in seen:
            return
        seen.add(key)
        if not path.is_file():
            raise SystemExit(f"OpenCL include not found while hashing {cl_file}: {path}")
        data = path.read_bytes()
        deps.append(key)
        h.update(key.encode())
        h.update(b"\0")
        h.update(str(len(data)).encode())
        h.update(b"\0")
        h.update(data)
        for inc in INCLUDE_RE.findall(data.decode(errors="ignore")):
            dep = path.parent / inc
            if not dep.is_file():
                dep = root / inc
            add(dep)

    add(root / cl_file)
    return h.hexdigest(), sorted(deps)

SOURCE_FP = {cl_file: source_fingerprint(cl_file) for _stem, cl_file, *_rest in selected}

def ocloc_version_tag():
    values = []
    errors = []
    with tempfile.TemporaryDirectory(prefix="ocloc-query-", dir=outdir) as td:
        for query in ("OCL_DRIVER_VERSION", "NEO_REVISION", "IGC_REVISION"):
            try:
                r = subprocess.run(
                    [ocloc_bin, "query", query], cwd=td, capture_output=True, text=True, timeout=20
                )
                text = "\n".join(x.strip() for x in (r.stdout, r.stderr) if x and x.strip())
                generated = Path(td) / query
                if generated.is_file():
                    file_text = generated.read_text(errors="ignore").strip()
                    if file_text and file_text not in text:
                        text = (text + "\n" + file_text).strip()
                if r.returncode == 0 and text:
                    values.append(f"{query}={text}")
                else:
                    errors.append(f"{query}: rc={r.returncode}")
            except (OSError, subprocess.TimeoutExpired) as e:
                errors.append(f"{query}: {e}")
    if values:
        return ";".join(values + [f"unavailable({','.join(errors)})"] if errors else values)
    try:
        exe = Path(shutil.which(ocloc_bin) or ocloc_bin).resolve()
        digest = hashlib.sha256(exe.read_bytes()).hexdigest()
        return f"ocloc-binary-sha256={digest}"
    except OSError as e:
        raise SystemExit(f"ocloc is required but could not be inspected: {e}")

OCLOC_VERSION = ocloc_version_tag()

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def spv_declares_fp64(path):
    data = Path(path).read_bytes()
    if len(data) < 20 or len(data) % 4:
        raise RuntimeError(f"invalid SPIR-V artifact {path}: truncated or misaligned")
    words = struct.unpack("<%dI" % (len(data) // 4), data)
    if words[0] != 0x07230203:
        raise RuntimeError(f"invalid SPIR-V artifact {path}: bad magic")
    idx = 5
    while idx < len(words):
        word = words[idx]
        wc = word >> 16
        op = word & 0xFFFF
        if wc == 0 or idx + wc > len(words):
            raise RuntimeError(f"invalid SPIR-V artifact {path}: malformed instruction stream")
        if op == 17 and wc >= 2 and words[idx + 1] == 10:
            return True
        idx += wc
    return False

def validate_spv(path, label, zero_fp64=True):
    if not Path(path).is_file():
        raise RuntimeError(f"SPIR-V not emitted for {label}: {path}")
    has_fp64 = spv_declares_fp64(path)
    if zero_fp64 and has_fp64:
        raise RuntimeError(f"HARD ZERO-FP64 SPIR-V GATE FAILED for {label}: OpCapability Float64 present")

def validate_aot(job, bin_path):
    stem = job["stem"]
    dev = job["target"]
    kernel_count = job["kernel_count"]
    check_all = job["check_all"]
    dec_prefixes = job["dec_prefixes"]
    stats = parse_stats(ze_info_text(Path(bin_path).read_bytes()))
    # Some ocloc versions add a symbol table stub to qwen4_exl3.
    # Count executable kernels only, but keep the full spill check below.
    expected_n = kernel_count
    if stem == "qwen4_exl3" and "Intel_Symbol_Table_Void_Program" in stats:
        expected_n += 1
    relaxed = ALLOW_MISSING and dev in GATE_FREE
    if len(stats) != expected_n:
        if relaxed:
            print(f"  [WARN] {stem:26s} | {dev} | kernel count {len(stats)} != {expected_n} (gate relaxed)")
        else:
            raise RuntimeError(f"KERNEL COUNT GATE FAILED on {stem} ({dev}): got {len(stats)}, expected {expected_n}")
    if check_all:
        checked = len(stats)
        spills = {k: sp for k, (_, sp) in stats.items() if sp != 0}
    else:
        checked_keys = [k for k in stats if k.startswith(dec_prefixes)]
        if len(checked_keys) == 0:
            raise RuntimeError(f"DISPATCHED KERNEL FILTER EMPTY on {stem} ({dev})")
        checked = len(checked_keys)
        spills = {k: sp for k, (g, sp) in stats.items()
                  if k.startswith(dec_prefixes) and (g != 128 or sp != 0)}
    if spills:
        if relaxed:
            worst = max(spills.values())
            print(f"  [SPILL] {stem:26s} | {dev} | {len(spills)}/{checked} kernels spill, worst {worst} B (gate relaxed)")
        else:
            raise RuntimeError(f"HARD 0-SPILL GATE FAILED on {stem} ({dev}): {spills}")
    return checked, len(stats)

def artifact_meta(outputs):
    return {
        name: {
            "file": str(Path(path).name),
            "sha256": sha256_file(path),
            "size": Path(path).stat().st_size,
        }
        for name, path in outputs.items()
        if Path(path).is_file()
    }

def cache_entry_valid(job, entry):
    meta_path = entry / "meta.json"
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if meta.get("schema") != 1 or meta.get("key") != job["key"]:
        return None
    outputs = {}
    for name, rec in meta.get("outputs", {}).items():
        path = entry / rec.get("file", "")
        if not path.is_file() or path.stat().st_size != rec.get("size") or sha256_file(path) != rec.get("sha256"):
            return None
        outputs[name] = path
    if job["kind"] == "aot":
        if "bin" not in outputs or "spv" not in outputs:
            return None
        try:
            checked, total_k = validate_aot(job, outputs["bin"])
            validate_spv(outputs["spv"], f"{job['stem']} ({job['target']})", zero_fp64=False)
        except (RuntimeError, SystemExit, struct.error, UnicodeDecodeError, KeyError):
            return None
        if meta.get("checked") != checked or meta.get("total_kernels") != total_k:
            return None
    else:
        if "spv" not in outputs:
            return None
        try:
            validate_spv(outputs["spv"], f"{job['stem']} portable SPIR-V")
        except (RuntimeError, struct.error):
            return None
    return {"job": job, "outputs": outputs, "checked": meta.get("checked"), "total_kernels": meta.get("total_kernels"), "cache": "hit"}

def job_key(job):
    src_sha, deps = SOURCE_FP[job["cl_file"]]
    payload = {
        "schema": 1,
        "stem": job["stem"],
        "kind": job["kind"],
        "target": job["target"],
        "device": job["device"],
        "cl_file": job["cl_file"],
        "source_sha256": src_sha,
        "source_deps": deps,
        "options": job["options"],
        "ocloc_version": OCLOC_VERSION,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()

def build_job(job):
    key = job_key(job)
    job["key"] = key
    entry = cache_root / key
    lock_path = cache_root / "locks" / f"{key}.lock"
    with open(lock_path, "w") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        if not FORCE:
            hit = cache_entry_valid(job, entry)
            if hit is not None:
                return hit

        tmp = cache_root / "tmp" / key
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        try:
            if job["kind"] == "aot":
                cmd = [
                    ocloc_bin, "compile", "-file", job["cl_file"], "-device", job["device"], "-64",
                    "--format", "zebin", "-output", job["out_name"], "-output_no_suffix",
                    "-out_dir", str(tmp), "-options", job["options"],
                ]
            else:
                cmd = [
                    ocloc_bin, "compile", "-spv_only", "-file", job["cl_file"], "-device", job["device"], "-64",
                    "-output", job["out_name"], "-output_no_suffix",
                    "-out_dir", str(tmp), "-options", job["options"],
                ]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                if ALLOW_MISSING and job["kind"] == "aot":
                    lines = (r.stderr or r.stdout or "").splitlines()
                    errs = [ln for ln in lines if "error" in ln.lower()] or lines
                    first = " ".join(errs[:1])[:170]
                    missing.append((job["stem"], job["target"], first))
                    print(f"  [SKIP] {job['stem']:26s} | {job['target']} | {first}")
                    return None
                raise RuntimeError(f"ocloc FAILED for {job['stem']} ({job['kind']}:{job['target']}):\n{r.stdout}\n{r.stderr}")

            if job["kind"] == "aot":
                outputs = {"bin": tmp / f"{job['out_name']}.bin", "spv": tmp / f"{job['out_name']}.spv"}
                if not outputs["bin"].is_file():
                    raise RuntimeError(f"AOT binary not emitted for {job['stem']} ({job['target']}): {outputs['bin']}")
                validate_spv(outputs["spv"], f"{job['stem']} ({job['target']})", zero_fp64=False)
                checked, total_k = validate_aot(job, outputs["bin"])
            else:
                outputs = {"spv": tmp / f"{job['out_name']}.spv"}
                validate_spv(outputs["spv"], f"{job['stem']} portable SPIR-V")
                checked, total_k = 0, 0

            meta = {
                "schema": 1,
                "key": key,
                "stem": job["stem"],
                "kind": job["kind"],
                "target": job["target"],
                "checked": checked,
                "total_kernels": total_k,
                "outputs": artifact_meta(outputs),
            }
            (tmp / "meta.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")
            if entry.exists():
                shutil.rmtree(entry)
            os.replace(tmp, entry)
            return {
                "job": job,
                "outputs": {name: entry / rec["file"] for name, rec in meta["outputs"].items()},
                "checked": checked,
                "total_kernels": total_k,
                "cache": "miss",
            }
        except BaseException:
            if tmp.exists():
                shutil.rmtree(tmp)
            raise
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

jobs = []
for stem, cl_file, opts, kernel_count, check_all, dec_prefixes in selected:
    for dev in DEVS:
        effective_opts = opts + (" -DXE_TARGET_DG2" if dev == "acm_g10" else "")
        jobs.append({
            "stem": stem,
            "cl_file": cl_file,
            "kernel_count": kernel_count,
            "check_all": check_all,
            "dec_prefixes": dec_prefixes,
            "kind": "aot",
            "target": dev,
            "device": OCLOC_DEV.get(dev, dev),
            "out_name": f"{stem}_{dev}",
            "options": effective_opts,
        })
    if "XE2_PORTABLE_SPV" in (root / cl_file).read_text():
        jobs.append({
            "stem": stem,
            "cl_file": cl_file,
            "kernel_count": kernel_count,
            "check_all": check_all,
            "dec_prefixes": dec_prefixes,
            "kind": "spv",
            "target": "spv",
            "device": "bmg_g21",
            "out_name": stem,
            "options": opts + " -DXE2_PORTABLE_SPV=1",
        })

results = {}
with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_jobs)) as ex:
    futs = [ex.submit(build_job, job) for job in jobs]
    for fut in concurrent.futures.as_completed(futs):
        res = fut.result()
        if res is None:
            continue
        job = res["job"]
        results[(job["stem"], job["kind"], job["target"])] = res

cache_hits = sum(1 for r in results.values() if r["cache"] == "hit")
cache_misses = sum(1 for r in results.values() if r["cache"] == "miss")

for stem, cl_file, opts, *_ in selected:
    aot_results = []
    for dev in DEVS:
        res = results.get((stem, "aot", dev))
        if res is not None:
            aot_results.append((dev, res))
    if not aot_results:
        continue
    spv_saved = False
    spv_cache = "hit"
    if "XE2_PORTABLE_SPV" in (root / cl_file).read_text():
        spv_res = results.get((stem, "spv", "spv"))
        if spv_res is None:
            raise RuntimeError(f"portable SPIR-V job missing for {stem}")
        shutil.copy2(spv_res["outputs"]["spv"], root / f"{stem}.spv")
        spv_saved = True
        spv_cache = spv_res["cache"]
    for dev, res in aot_results:
        shutil.copy2(res["outputs"]["bin"], root / f"{stem}_{dev}.bin")
        # Only the separate DG2/Xe1 fork consumes arch-specific SPIR-V. Battlemage
        # uses the validated portable fallback, so stale bmg_* SPIR-V is never published.
        if dev == "acm_g10":
            validate_spv(res["outputs"]["spv"], f"{stem} ({dev})")
            shutil.copy2(res["outputs"]["spv"], root / f"{stem}_{dev}.spv")
        if not spv_saved:
            shutil.copy2(res["outputs"]["spv"], root / f"{stem}.spv")
            spv_saved = True
            spv_cache = res["cache"]
        bin_kb = res["outputs"]["bin"].stat().st_size // 1024
        print(
            f"  [PASS] {stem:26s} | {dev} | {res['checked']:2d}/{res['total_kernels']:2d} checked kernels | "
            f"0 spills | {bin_kb:4d} KiB | cache {res['cache']}"
        )
    if not spv_saved:
        raise RuntimeError(f"SPIR-V not emitted for {stem}")
    validate_spv(root / f"{stem}.spv", f"{stem}.spv")
    spv_kb = (root / (stem + ".spv")).stat().st_size // 1024
    print(f"  [SPV ] {stem}.spv ({spv_kb} KiB, zero FP64, cache {spv_cache})")

print(
    f"\n{len(selected)} KERNEL MODULE(S) BUILT IN PARALLEL ({max_jobs} jobs) FOR {', '.join(DEVS)} + SPIR-V "
    f"({cache_hits} cache hits, {cache_misses} compiled)"
)
if FORCE:
    print("CACHE: --force used; every selected module/target pair was recompiled and re-gated (note: cache key already hashes source, includes, flags, and ocloc version)")
if skipped_igpu:
    print(f"SKIPPED iGPU TARGET(S): {', '.join(skipped_igpu)} (unsupported by host ocloc; portable SPIR-V JIT available)")
if missing:
    print(f"UNPORTED: {len(missing)} module/target pairs failed to compile (see [SKIP] above)")
INNER_PY
