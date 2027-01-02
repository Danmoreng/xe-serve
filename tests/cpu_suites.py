#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Single list of the GPU-free test suites, and the runner CI calls.

    python3 tests/cpu_suites.py [--group cpp,py] [--jobs 4] [--only NAME,NAME] [--list]
                                [--shard-count N --shard-index I]

Every tests/test_*.cpp and tests/test_*.py must be in SUITES, in EXCLUDED (with the reason), or be named in
.github/workflows/ci.yml directly. tests/audit_static.py gate 8 enforces that, so a new suite cannot be added
and then forgotten. The runner prints the excluded suites on every run so a known failure stays visible.

Groups: cpp (C++ build + run), py (stdlib only), py-torch (needs torch, numpy, safetensors; own CI job).
Set CXX to the compiler executable for the C++ suites, HTTP mock and static audit (default: g++).
`--group all` runs every group. `--shard-count N --shard-index I` selects one deterministic round-robin
shard of the chosen suites so CI can run the same suite list across N parallel runners.
"""
import argparse
import concurrent.futures as cf
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

BASE_OPT = ["-O2", "-Wall", "-Wextra", "-Werror"]
GC = ["-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections"]
PTHREAD = ["-lpthread"]
CPU_ONLY = ["-DXE_SAFETENSORS_CPU_ONLY"]
TOK = ["src/tokenizer.cpp"]
STRUCT = ["src/structured_output.cpp"]
VIS = ["src/qwen4_vision.cpp", "src/vision_sidecar.cpp"]
HTTP_SRC = TOK + VIS + STRUCT  # what tests that include src/http_server.cpp link


@dataclass(frozen=True)
class Suite:
    name: str                       # tests/<name>.cpp or tests/<name>.py
    kind: str = "cpp"               # cpp | py | py-torch
    srcs: tuple = ()                # extra sources (cpp)
    flags: tuple = ()               # extra compiler flags (cpp) or script args (py)
    opt: tuple = tuple(BASE_OPT)    # optimisation and warning flags (cpp)
    env_runs: tuple = ({},)         # one run per env dict (cpp)


def cpp(name, srcs=(), flags=(), opt=BASE_OPT, env_runs=({},)):
    return Suite(name, "cpp", tuple(srcs), tuple(flags), tuple(opt), tuple(env_runs))


def py(name, kind="py", args=()):
    return Suite(name, kind, flags=tuple(args))


SUITES = [
    # Header-only or self-contained: g++ tests/<name>.cpp
    cpp("test_3plane_int8_attn_cpu"),
    cpp("test_addons"),
    cpp("test_auto_profile_cpu", opt=["-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"]),
    cpp("test_bandwidth_drafting_cpu"),
    cpp("test_batched_spec_draft_cpu", opt=["-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"]),
    cpp("test_dense_verify_exact_cpu", flags=["-ffp-contract=off"]),
    cpp("test_dflash_ext_cpu"),
    cpp("test_dflash_suffix_cascade_cpu", opt=["-O3", "-Wall", "-Wextra", "-Werror"]),
    cpp("test_dspine_b16_cpu"),
    cpp("test_slot_step_batch_cpu", flags=PTHREAD),
    cpp("test_muse_swa_dma_cpu"),
    cpp("test_muse_tree_spec_cpu"),
    cpp("test_xe_ram_ngram_cpu", flags=PTHREAD),
    cpp("test_muse_int4_defaults_cpu"),
    cpp("test_dflash_vocab_map_cpu"),
    cpp("test_dflash_w4_cpu"),
    cpp("test_eos_ids_cpu"),
    cpp("test_engine_slot_dispatch_cpu", flags=PTHREAD),
    cpp("test_exl3_dense_prefill_cpu"),
    cpp("test_exl3_dec_sk_cpu"),
    cpp("test_ts_mbu_cpu"),
    cpp("test_updater_cpu", opt=["-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"]),
    cpp("test_gdn_bf16_sstate_cpu"),
    cpp("test_gdn_wy_recur_slm_cpu"),
    cpp("test_gemma4_exl3_cpu", flags=PTHREAD),
    cpp("test_gemma4_moe_cache_cpu", flags=PTHREAD),
    cpp("test_gemma4_ple_residency_cpu", flags=PTHREAD),
    cpp("test_glm53_cpu", srcs=["src/glm5_next_model.cpp"]),
    cpp("test_glm5_ep2_cpu", srcs=["src/glm5_next_model.cpp"], flags=["-ffp-contract=off"]),
    cpp("test_glm5_cold_read_pool_cpu", flags=PTHREAD),
    cpp("test_glm5_kda_chunk_cpu", srcs=["src/glm5_next_model.cpp"], flags=["-ffp-contract=off"]),
    cpp("test_glm5_warroom_cpu", flags=["-ffp-contract=off"]),
    cpp("test_host_pipeline_cpu", flags=PTHREAD),
    cpp("test_hardware_doctor_cpu", opt=["-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"]),
    cpp("test_hardware_policy_cpu", opt=["-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"], flags=PTHREAD),
    cpp("test_i8_decode_pf_cpu", flags=["-ffp-contract=off", "-pthread"]),
    cpp("test_i8_tiers_and_prefix", flags=PTHREAD),
    cpp("test_interleave_policy_cpu"),
    cpp("test_lfm3_cpu"),
    cpp("test_hy41_cpu", srcs=["src/hy41_engram.cpp", "src/hy41_dfly.cpp"], flags=["-DXE_HY41_ENGRAM_HASH_ONLY", "-DXE_HY41_DFLY_VERIFY_ONLY"]),
    cpp("test_hy41_async_cpu", srcs=["src/hy41_engram.cpp", "src/safetensors.cpp"], flags=CPU_ONLY + PTHREAD),
    cpp("test_hy41_cpu_cold_cpu", flags=PTHREAD),
    cpp("test_hy41_template_cpu", srcs=TOK),
    cpp("test_hy41_tp_cpu", flags=PTHREAD),
    cpp("test_hy41_tp_overlap_cpu", flags=PTHREAD),
    cpp("test_hy41_exl3_cpu"),
    cpp("test_kv_pool_admission_cpu"),
    cpp("test_manifold_kv_cpu"),
    cpp("test_minicpmo55_cpu", srcs=TOK),
    cpp("test_minicpmo55_live_tools_cpu"),
    cpp("test_microphone_captions_cpu"),
    cpp("test_realtime_wire_cpu", flags=PTHREAD),
    cpp("test_realtime_socket_cpu", flags=PTHREAD),
    cpp("test_minicpmo55_session_cpu"),
    cpp("test_minicpmo55_voice_cpu"),
    cpp("test_moe_cpu_cold_cpu", flags=PTHREAD),
    cpp("test_moe_kv_lend_hot_profile_cpu", flags=PTHREAD),
    cpp("test_moe_residency_cpu"),
    cpp("test_moe_tiers_cpu", flags=["-pthread"]),
    cpp("test_qwen4_moe_iouring_cpu", flags=PTHREAD),
    cpp("test_moe_link_policy_cpu"),
    cpp("test_ngram_nvme_cpu", flags=PTHREAD),
    cpp("test_nvme_prefix_cache_cpu", flags=PTHREAD),
    cpp("test_nvme_idle_persist_cpu", flags=PTHREAD),
    cpp("test_nvme_host_blob_cpu", flags=PTHREAD),
    cpp("test_muse_nvme_prefix_cpu", flags=PTHREAD),
    cpp("test_ple_simd_cpu", opt=["-O3", "-Wall", "-Wextra", "-Werror"], flags=PTHREAD,
        env_runs=[{}, {"XE_PLE_SCALAR": "1"}]),
    cpp("test_prefill_abort_gate_cpu"),
    cpp("test_prompt_progress_cpu", opt=["-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"], flags=PTHREAD),
    cpp("test_protocols_and_agent"),
    cpp("test_anthropic_cache_control_cpu"),
    cpp("test_certified_lm_head_cpu"),
    cpp("test_q4_asymmetric_kv_cpu"),
    cpp("test_qwen3_exl3_cpu", flags=PTHREAD),
    cpp("test_queue_wait_stats", flags=PTHREAD),
    cpp("test_qwen3_gdn_snapshot_cpu"),
    cpp("test_qwen3_hybrid_layout_cpu"),
    cpp("test_qwen3_speculative_cpu"),
    cpp("test_qwen3_verify_cpu"),
    cpp("test_qwen38_flashnext_v014_cpu", flags=PTHREAD),
    cpp("test_qwen4_dense_mlp_cpu"),
    cpp("test_qwen4_dflash2_tp_cpu"),
    cpp("test_qwen4_ep_and_pp_mtp_cpu"),
    cpp("test_qwen4_exl3_cpu", flags=PTHREAD),
    cpp("test_qwen4_exl3_pp_census_cpu"),
    cpp("test_qwen4_exl3_ple_iouring_cpu", srcs=["src/safetensors.cpp"],
        opt=["-O3", "-Wall", "-Wextra", "-Werror"], flags=CPU_ONLY + ["-ffp-contract=off", "-pthread"]),
    cpp("test_qwen38_180b_exl3_loader_cpu", srcs=["src/safetensors.cpp"], flags=CPU_ONLY),
    cpp("test_qwen4_exl3_bcs_coalesce_cpu"),
    cpp("test_qwen4_exl3_layer_major_cpu", flags=PTHREAD),
    cpp("test_qwen4_idx_rows_cpu"),
    cpp("test_qwen4_kv_block_table_cpu", flags=PTHREAD),
    cpp("test_paged_kv_table_asan_cpu",
        opt=["-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-Wall", "-Wextra", "-Werror"]),
    cpp("test_qwen4_layer_slice_cpu"),
    cpp("test_qwen4_live_slot_mtp_cpu"),
    cpp("test_qwen4_moe_stream_cpu"),
    cpp("test_qwen4_moe_union_cpu", flags=PTHREAD),
    cpp("test_qwen4_offload_replay_and_cpucold_cpu", flags=PTHREAD),
    cpp("test_qwen4_multislot_exactness_cpu", flags=["-ffp-contract=off"]),
    cpp("test_qwen4_ngram_geometry", flags=PTHREAD),
    cpp("test_pd_interval_set_cpu"),
    cpp("test_qwen4_pd_protocol_cpu"),
    cpp("test_qwen4_pp_split_cpu"),
    cpp("test_qwen4_prefix_upload_runs_cpu"),
    cpp("test_qwen4_pp_pipe_cpu", flags=PTHREAD),
    cpp("test_qwen4_pp_replay_cpu"),
    cpp("test_device_topology_multigpu_cpu"),
    cpp("test_qwen4_prefill_opt_cpu", flags=["-ffp-contract=off"]),
    cpp("test_qwen4_qsa_chunk_shape_cpu"),
    cpp("test_qwen4_qsa_score_stride_cpu"),
    cpp("test_qwen4_qsa_top512_cpu"),
    cpp("test_qwen4_spec_commit_cpu"),
    cpp("test_qwen4_swarm_scheduler_cpu"),
    cpp("test_swarm_row_allocator", opt=["-O3", "-Wall", "-Wextra", "-Werror"]),
    cpp("test_qwen4_tp_int8_ratio_cpu"),
    cpp("test_ngpu_mailbox_and_uneven_tp_cpu", flags=["-ffp-contract=off"]),
    cpp("test_qwen4_verify_rows_cpu"),
    cpp("test_sampler_partial_sort_cpu"),
    cpp("test_sampler_nucleus_topk_cpu"),
    cpp("test_sampler_unit"),
    cpp("test_sampler_penalized_topk_cpu"),
    cpp("test_zero_wait_sampler_cpu", opt=["-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"]),
    cpp("test_sampled_suffix_verify_cpu"),
    cpp("test_sampling_topk_need_cpu"),
    cpp("test_repetition_guard_cpu", opt=["-O3", "-Wall", "-Wextra", "-Werror"]),
    cpp("test_repetition_guard_asan_cpu",
        opt=["-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-Wall", "-Wextra", "-Werror"]),
    cpp("test_spiral_monitor_cpu", opt=["-O3", "-Wall", "-Wextra", "-Werror"]),
    cpp("test_spiral_monitor_asan_cpu",
        opt=["-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-Wall", "-Wextra", "-Werror"]),
    cpp("test_hesitation_dampener_cpu",
        opt=["-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-Wall", "-Wextra", "-Werror"]),
    cpp("test_spec_sampling_dist_cpu"),
    cpp("test_sam_tree_and_cost_model_cpu", opt=["-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"]),
    cpp("test_solospec_cpu", opt=["-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"]),
    cpp("test_solospec_asan_cpu",
        opt=["-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-Wall", "-Wextra", "-Werror"]),
    cpp("test_glm5_spec_cpu", opt=["-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"]),
    cpp("test_glm5_spec_asan_cpu",
        opt=["-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-Wall", "-Wextra", "-Werror"]),
    cpp("test_muse_spec_policy_cpu"),
    cpp("test_spec_adaptive_backoff_cpu", opt=["-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"]),
    cpp("test_spec_commit_clamp_cpu"),
    cpp("test_spec_eos_contract_cpu", opt=["-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"]),
    cpp("test_thinking_budget_cpu"),
    cpp("test_track3_xe2_kernels_cpu", flags=["-ffp-contract=off"]),
    cpp("test_vram_reserve_cpu"),
    cpp("test_wave3_cpu"),
    cpp("test_xedraft_ar32_cpu"),
    cpp("test_xedraft_contract_cpu"),
    cpp("test_xedraft_loader_cpu"),
    cpp("test_xefitq_v4_cpu", srcs=["src/safetensors.cpp"],
        opt=["-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"],
        flags=CPU_ONLY + PTHREAD + ["-ffp-contract=off"]),
    cpp("test_kroq_m6_cpu",
        opt=["-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"],
        flags=CPU_ONLY + ["-ffp-contract=off"]),
    cpp("test_xefitq_v4_multigpu_cpu", srcs=["src/safetensors.cpp"],
        opt=["-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"],
        flags=CPU_ONLY + PTHREAD + ["-ffp-contract=off"]),
    cpp("test_kroq_formal_abi_cpu", srcs=["src/safetensors.cpp"],
        opt=["-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"],
        flags=CPU_ONLY + PTHREAD + ["-ffp-contract=off"]),
    py("test_kroq_ocl_abi_cpu"),
    py("test_kroq_v4_abi_check"),
    cpp("test_propose_finish_pool_cpu", opt=["-O1", "-g", "-fsanitize=thread"], flags=PTHREAD),
    # Needs the tokenizer and structured-output sources.
    cpp("test_agentic_turbo_cpu", srcs=TOK + STRUCT),
    cpp("test_agentic_turbo_loop_cpu", srcs=TOK + STRUCT),
    cpp("test_gemma4_dense_cpu", srcs=TOK),
    cpp("test_reasoning_splitter_cpu", srcs=TOK),
    cpp("test_unicode_number_cpu"),
    cpp("test_structured_output", srcs=TOK + STRUCT),
    cpp("test_structured_hardening_cpu", srcs=TOK + STRUCT),
    cpp("test_vision_sidecar_cpu", srcs=["src/qwen4_vision.cpp", "src/vision_sidecar.cpp"], flags=GC + PTHREAD),
    cpp("test_structured_output_cpu", srcs=TOK + STRUCT, flags=PTHREAD),
    cpp("test_mistral_tool_constraint_cpu", srcs=TOK + STRUCT),
    cpp("test_structured_speculative_cpu", srcs=TOK + STRUCT),
    cpp("test_hot_path_zero_alloc_cpu", srcs=TOK + STRUCT, flags=PTHREAD),
    cpp("test_serving_moonshot_cpu", srcs=TOK + STRUCT, flags=PTHREAD),
    cpp("test_serving_moonshot_asan_cpu", srcs=TOK + STRUCT, flags=PTHREAD,
        opt=["-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-Wall", "-Wextra", "-Werror"]),
    cpp("test_live_repo_bitmask", srcs=TOK + STRUCT, flags=PTHREAD),
    cpp("test_live_repo_structured", srcs=TOK + STRUCT, flags=PTHREAD),
    # Include src/http_server.cpp or link the HTTP stack.
    cpp("test_cli_serving", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_http_boundary_cpu", srcs=["src/http_server.cpp"] + HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_http_observability", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_http_pool", srcs=["src/http_server.cpp"] + HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_http_server_defaults_cpu", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_http_timings", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_logit_bias_cpu", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_thinking_budget_families_cpu", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_tool_call_abandoned_cpu", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_tool_call_arg_order_cpu", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_mtp_depth_gate_cpu"),
    cpp("test_tool_call_reasoning_cpu", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_anthropic_tool_stream_cpu", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_dsv41_tools_cpu", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_glm53_tools_cpu", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_lfm_tools_cpu", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_tool_vision_cpu", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_zero_flag_autotune_and_tools_cpu", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_inspect_and_templates", srcs=["src/checkpoint_inspect.cpp", "src/safetensors.cpp"] + HTTP_SRC,
        flags=CPU_ONLY + GC + PTHREAD),
    cpp("test_qwen3_i8_and_o11y_cpu", srcs=["src/checkpoint_inspect.cpp", "src/safetensors.cpp"] + HTTP_SRC,
        flags=CPU_ONLY + GC + PTHREAD),
    # Level Zero is fault-injected inside these tests; they link l0_runtime.cpp but never open a device.
    cpp("test_kv_pool_concurrency_cpu", srcs=["src/l0_runtime.cpp"], opt=["-O1", "-g", "-fsanitize=thread"],
        flags=GC + PTHREAD),
    cpp("test_dense_batch_scheduler_cpu", srcs=TOK + STRUCT, flags=CPU_ONLY + GC + PTHREAD),
    cpp("test_c16_swarm_batching_cpu", srcs=TOK + STRUCT,
        opt=["-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"], flags=CPU_ONLY + GC + PTHREAD),
    cpp("test_runtime_controls_cpu", flags=PTHREAD),
    cpp("test_qwen4_lora_cpu", srcs=["src/safetensors.cpp"], flags=CPU_ONLY),
    cpp("test_muse_lora_cpu", srcs=["src/safetensors.cpp"], flags=CPU_ONLY),
    cpp("test_qwen4_vision_cpu", srcs=TOK + ["src/safetensors.cpp", "src/qwen4_vision.cpp", "src/vision_sidecar.cpp", "src/l0_runtime.cpp"],
        flags=GC + PTHREAD),
    cpp("test_qwen4_vision_cpu_avx2", srcs=["src/qwen4_vision.cpp", "src/vision_sidecar.cpp", "src/safetensors.cpp", "src/l0_runtime.cpp"],
        flags=GC + PTHREAD),
    cpp("test_tp_collective_cpu"),
    cpp("test_qwen4_cua_vision_cpu", srcs=TOK + STRUCT + ["src/safetensors.cpp", "src/qwen4_vision.cpp", "src/vision_sidecar.cpp", "src/l0_runtime.cpp"],
        flags=GC + PTHREAD),
    cpp("test_qwen4_tp_ctor", srcs=["src/qwen4_model.cpp", "src/qwen4_vision.cpp", "src/vision_sidecar.cpp", "src/l0_runtime.cpp",
                                   "src/safetensors.cpp"],
        opt=["-O1", "-Wall", "-Wextra", "-Werror"], flags=GC + ["-lze_loader", "-pthread"]),
    cpp("test_qwen4_vision_residency_cpu"),
    cpp("test_agent_vision_residency_cpu", srcs=VIS, flags=GC + PTHREAD),
    cpp("test_thinking_close_mask_cpu", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_moe_route_order_cpu"),
    cpp("test_moe_route_dump_cpu"),
    cpp("test_cli_validation_cpu", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_http_frame_sse_cpu", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_ngram_header_bounds_cpu"),
    cpp("test_safetensors_header_cpu", srcs=["src/safetensors.cpp"], flags=CPU_ONLY),
    cpp("test_vision_config_cpu", srcs=VIS + TOK + ["src/safetensors.cpp", "src/l0_runtime.cpp"], flags=GC + PTHREAD),
    cpp("test_webp_dynload_cpu", flags=PTHREAD),
    cpp("test_env_num_cpu"),
    cpp("test_nemotron_h_config_cpu"),
    cpp("test_nemotron_h_layout_cpu", srcs=["src/safetensors.cpp"], flags=CPU_ONLY + PTHREAD),
    cpp("test_nemotron_h_exl3_cpu", flags=CPU_ONLY + PTHREAD),
    cpp("test_nemotron_h_verify_batch_cpu", flags=PTHREAD),
    cpp("test_nemotron_h_ref_cpu"),
    cpp("test_kernel_spill_gate_cpu"),
    cpp("test_llama_inkling2_exl3_cpu", flags=PTHREAD),
    cpp("test_llama_decode_splits_cpu", flags=PTHREAD),
    cpp("test_llama_m9_cpu"),
    cpp("test_gemma4_prefix_cache_cpu"),
    cpp("test_lineage_prefix_cache_cpu", flags=PTHREAD),
    cpp("test_lineage_parking_cpu", flags=PTHREAD),
    cpp("test_v021_p0_fixes_cpu"),
    cpp("test_muse_q4_strip_cpu"),
    cpp("test_xe_core_cpu"),
    cpp("test_xe_core_phase1_cpu", opt=["-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"]),
    cpp("test_xe_core_concepts_cpu"),
    cpp("test_xecores_bench_cpu", srcs=["src/xecores_bench.cpp"], flags=PTHREAD),
    cpp("test_media_residency_cpu", flags=PTHREAD),
    cpp("test_quickstart_and_mem_summary_cpu"),
    cpp("test_host_mem_available_cpu", flags=PTHREAD),
    cpp("test_launcher_catalog_cpu"),
    cpp("test_launcher_server_cpu", srcs=["src/launcher_server.cpp"], flags=PTHREAD),
    cpp("test_router_cpu", srcs=["src/router_server.cpp"], flags=PTHREAD),
    cpp("test_router_realtime_cpu", srcs=["src/router_server.cpp"],
        flags=PTHREAD + (["-DXE_SERVE_REALTIME=1"] if sys.platform == "linux" else [])),
    cpp("test_nemotron_h_dflash_cpu"),
    cpp("test_nemotron_h_cli_cpu"),
    cpp("test_nemotron_h_prefix_cache_cpu"),
    py("test_nemotron_h_cascade3_tokenizer"),
    cpp("test_nemochonk_cpu", flags=["-ffp-contract=off"]),
    cpp("test_nemochonk_expert_frequency_cpu"),
    cpp("test_nemochonk_exl3_multigpu_cpu", srcs=["src/safetensors.cpp"], flags=CPU_ONLY + PTHREAD),
    cpp("test_nemochonk_exl3_pack_cache_cpu"),
    cpp("test_xe_host_cache_cpu"),
    cpp("test_nemochonk_slot_rows_cpu"),
    cpp("test_nemochonk_adaptive_mtp_eos_cpu", flags=["-pthread"]),
    cpp("test_nc_dflash_layout_cpu", flags=CPU_ONLY),
    cpp("test_nc_dflash_prefix_cpu", flags=CPU_ONLY),
    cpp("test_nc_dflash_cpu", srcs=["src/safetensors.cpp"], flags=CPU_ONLY),
    cpp("test_nemochonk_tokenizer_cpu", srcs=TOK),
    cpp("test_nemochonk_vision_cpu", srcs=TOK + ["src/nemochonk_vision.cpp", "src/qwen4_vision.cpp", "src/vision_sidecar.cpp", "src/safetensors.cpp"],
        flags=CPU_ONLY + GC + PTHREAD),
    py("test_nemochonk_tokenizer"),
    cpp("test_muse_glimmer_cpu", srcs=["src/checkpoint_inspect.cpp", "src/safetensors.cpp"] + TOK,
        flags=CPU_ONLY + ["-ffp-contract=off"]),
    cpp("test_muse_batch_cpu", flags=PTHREAD),
    cpp("test_muse_adaptive_k_cpu"),
    cpp("test_muse_glimmer_vision_cpu", srcs=["src/muse_glimmer_vision.cpp", "src/qwen4_vision.cpp", "src/vision_sidecar.cpp", "src/safetensors.cpp"],
        flags=CPU_ONLY + GC + PTHREAD),
    py("test_muse_glimmer_tokenizer"),
    cpp("test_dsv41_pp_plan",
        srcs=["src/deepseek_v41_model.cpp", "src/deepseek_v41_engram.cpp", "src/l0_runtime.cpp", "src/safetensors.cpp"],
        flags=GC + ["-lze_loader", "-pthread"]),
    cpp("test_dsv41_pp_split_cpu",
        srcs=["src/deepseek_v41_model.cpp", "src/deepseek_v41_engram.cpp", "src/l0_runtime.cpp", "src/safetensors.cpp"],
        flags=GC + ["-lze_loader", "-pthread"]),
    cpp("test_dsv41_exl3_cpu",
        srcs=["src/deepseek_v41_model.cpp", "src/deepseek_v41_engram.cpp", "src/l0_runtime.cpp", "src/safetensors.cpp"],
        flags=GC + ["-lze_loader", "-pthread"]),
    cpp("test_dsv41_yoco_prefill_cpu",
        srcs=["src/deepseek_v41_model.cpp", "src/deepseek_v41_engram.cpp", "src/l0_runtime.cpp", "src/safetensors.cpp"],
        flags=GC + ["-lze_loader", "-pthread"]),
    cpp("test_dsv41_dspark_gate_cpu",
        srcs=["src/deepseek_v41_model.cpp", "src/deepseek_v41_engram.cpp", "src/l0_runtime.cpp", "src/safetensors.cpp"],
        flags=GC + ["-lze_loader", "-pthread"]),
    cpp("test_dsv41_dspark_chain_cpu",
        srcs=["src/deepseek_v41_model.cpp", "src/deepseek_v41_engram.cpp", "src/l0_runtime.cpp", "src/safetensors.cpp"],
        flags=GC + ["-lze_loader", "-pthread"]),
    cpp("test_warroom_memory_cpu",
        srcs=["src/deepseek_v41_model.cpp", "src/deepseek_v41_engram.cpp", "src/l0_runtime.cpp", "src/safetensors.cpp"],
        flags=GC + ["-lze_loader", "-pthread"]),
    cpp("test_dsv41_spec_hybrid_cpu"),
    cpp("test_dsv41_residency_ext_cpu", flags=PTHREAD),
    cpp("test_dsv41_cache_cpu"),
    cpp("test_dsv41_slot_pool_cpu", flags=PTHREAD),
    cpp("test_dsv41_decode_residency_cpu"),
    cpp("test_exl3_cpu_cold_moe_cpu", flags=["-pthread"]),
    cpp("test_dsv41_ep2_cpu", flags=PTHREAD),
    cpp("test_dsv41_decode_wait_cpu", flags=["-ffp-contract=off"]),
    cpp("test_wait_elimination_cpu", flags=PTHREAD),
    cpp("test_dsv41_moe_prefill_plan_cpu"),
    cpp("test_dsv41_woa_group_cpu"),
    cpp("test_dsv41_io_coalesce_prefetch_cpu",
        opt=["-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"], flags=PTHREAD),
    cpp("test_dsv41_sa_split_cpu", flags=["-ffp-contract=off"]),
    cpp("test_dsv41_hc_split_cpu", flags=["-ffp-contract=off"]),
    cpp("test_dsv41_engram_prefetch_cpu", srcs=["src/deepseek_v41_engram.cpp", "src/safetensors.cpp"],
        flags=CPU_ONLY + PTHREAD),
    cpp("test_engram_bridge_cpu", srcs=["src/deepseek_v41_engram.cpp", "src/safetensors.cpp"],
        opt=["-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"], flags=CPU_ONLY + PTHREAD),
    cpp("test_cpu_cache_info_cpu"),
    cpp("test_l0_arg_cache_cpu"),
    cpp("test_l0_dispatch_cache_invalidation_cpu"),
    cpp("test_l0_zero_wait_cpu", srcs=["src/l0_runtime.cpp"], flags=GC + PTHREAD),
    cpp("test_l0_spirv_flags_cpu"),
    cpp("test_pd_http_bridge_cpu", flags=PTHREAD),
    cpp("test_dsv41_m_invariance_cpu"),
    cpp("test_dsv41_multislot_cpu",
        srcs=["src/deepseek_v41_model.cpp", "src/deepseek_v41_engram.cpp", "src/l0_runtime.cpp", "src/safetensors.cpp"],
        flags=GC + ["-lze_loader", "-pthread"]),
    cpp("test_glm5_topk_mla_cpu"),
    cpp("test_qwen4_solospec_cpu"),
    cpp("test_gpu_sampler_filter_cpu", srcs=TOK + STRUCT, flags=PTHREAD),
    cpp("test_qwen4_vram_radix_cache_cpu", srcs=["src/l0_runtime.cpp"], flags=GC + PTHREAD + ["-lze_loader"]),
    cpp("test_dense_batch_v2_cpu", srcs=TOK + STRUCT, flags=CPU_ONLY + GC + PTHREAD),
    cpp("test_wait_elimination_all_engines_cpu", flags=PTHREAD),
    cpp("test_tool_loop_guard_cpu", opt=["-O3", "-Wall", "-Wextra", "-Werror"]),
    cpp("test_sku_vram_and_dispatch_cpu"),
    cpp("test_version_commit_cpu", flags=['-DXE_SERVE_BUILD_COMMIT="abc123def456"']),
    # Python, standard library only.
    py("test_qwen4_flops_bytes"),  # skills/ FLOPs and weight-bytes calculator
    py("test_ci_pr_status"),  # scripts/ci PR status bot: label and sticky-comment decision table
    py("test_xe_exec_and_check_pr"),  # xe-exec lock path, multi-GPU locks, disk preflight, check-pr jobs
    py("test_ratchet"),  # monotonic debt ratchet for src/ (try_get_kernel / getenv)
    py("test_http_auth"),  # builds tests/http_mock_server.cpp itself; startup checks skip without build/xe-serve
    py("test_http_probe_lane"),  # builds tests/http_mock_server.cpp itself
    py("test_secret_argv_mask"),  # compiles a driver that proves --api-key/--hf-token are masked in /proc cmdline
    py("test_moe_hot_profile_startup"),  # family check of --moe-hot-profile on the real binary; skips without build/xe-serve
    py("test_xe_census"),
    py("test_xe_exl3_allocate"),
    py("test_xe_moe_profile_xeh1"),
    py("test_xe_release_bench"),
    py("test_active_billboard"),  # active-workstream billboard parser, overlap checks and static build
    py("test_matched_bench"),
    py("test_install_pack_pin"),
    py("test_xe_check_hf_quant"),  # offline HF quant compatibility and hardware-fit fixtures
    py("test_build_muse_vocab_map"),  # Muse XeDraft-v2 static+ring vocab-map builder
    py("test_collapse_qwen4_moe_lora"),
    py("test_minicpmo55_assets_cpu"),
    py("test_engine_parity_matrix"),  # G5: universal 9-engine feature parity matrix gate
    py("test_shift_left_gates"),  # fault-injection tests for Shift-Left gates & Perf Demon
    py("test_audit_static_parallel"),  # shared gcc -E cache & deterministic parallel C++ warning gate
    py("test_cpu_suites_runner"),  # RAM-aware default jobs, shared .o key folding, --changed mapping
    # Python, needs torch (CPU wheel), numpy and safetensors.
    py("test_extract_glm5_mtp_sidecar", "py-torch"),  # numpy only; runs in the job that installs numpy
    py("test_repack_gptq_sym4_g64", "py-torch"),  # numpy only; runs in the job that installs numpy
    py("test_mxfp4_census", "py-torch"),  # numpy only; runs in the job that installs numpy
    py("test_xe_exl3_pqtsr", "py-torch"),  # numpy only; runs in the job that installs numpy
    py("test_gemma4_gptq_cpu", "py-torch"),
    py("test_quantize_nemotron_h_xebit4", "py-torch"),
    py("test_quantize_gemma4_12b_cpu", "py-torch"),
    py("test_quantize_qwen38_flashnext_cpu", "py-torch"),
    py("test_quantize_qwen4_xebit_cpu", "py-torch"),  # startup log line, expert chunk flags, chunk-size invariance
    py("test_xedraft_trainer_cpu", "py-torch"),  # tools/xedraft drafter, trainer and exporter
    py("test_quantize_o11y_flash_cpu", "py-torch"),
]

# Suites that are in tests/ but are not run here, each with the reason. A reason that starts with KNOWN FAILING
# means the suite is broken today and the gap is open; the runner prints those lines on every run.
EXCLUDED = {
    "test_xefitq_v4_batch_xmx_gpu": "needs an Intel GPU and compiled kernel modules (KroQ Sprint K2 batch XMX parity and ABBA microbench)",
    "test_xefitq_v4_moe_gpu": "needs an Intel GPU and compiled kernel modules (KroQ Sprint K4-A grouped MoE parity and ABBA microbench)",
    "test_muse_rope_gpu": "needs an Intel GPU and compiled kernel modules (Muse RoPE consistency across decode paths)",
    "test_muse_batch_attn_gpu": "needs an Intel GPU and compiled kernel modules (Muse multi-slot XMX attention vs single-span Q4 and BF16)",
    "test_muse_q4_attn_gpu": "needs an Intel GPU and compiled kernel modules (Muse Q4 global KV attention, CPU reference, M-invariance)",
    "test_muse_vision_fc1_gpu": "needs an Intel GPU and compiled kernel modules (Muse BF16 vision FC1 fusion parity)",
    "test_muse_vision_attn_gpu": "needs an Intel GPU and compiled kernel modules (Muse vision attention and weight GEMM)",
    "test_muse_prefix_gpu": "needs an Intel GPU, matching kernels and a Muse checkpoint for cold and seeded token traces",
    "test_muse_kv_tiles_gpu": "needs an Intel GPU and compiled kernel modules (Muse BF16 KV attention, linear vs ring cache, byte parity)",
    "test_muse_q4_t16_gpu": "needs an Intel GPU and compiled kernel modules (Muse INT4 projection kernels: tiles, prefill strips and row-major, byte parity)",
    "test_qwen4_hc_grouped_gpu": "needs an Intel GPU and compiled kernel modules",
    "test_i8_m4_gpu": "needs a GPU and the four-row Qwen4 INT8 kernels",
    "test_qwen4_router_m4_gpu": "needs a GPU (four-row fused MoE router)",
    "test_nc_dflash_pair8_gpu": "needs an Intel GPU and the paired FP8 decode module to compare against serial GEMV",
    "test_nemochonk_exl3_plan_gpu": "needs a GPU (GPU-planned EXL3 expert groups and rotation vs the host plan and the separate kernels)",
    "test_nemochonk_vision_gpu": "needs a GPU, a Mistral 5 checkpoint and reference embeddings (Pixtral encoder)",
    "test_qwen3_shared_kv_gpu": "needs a GPU (shared-KV Verify kernel vs CPU reference)",
    "test_gemma4_e4b_xmx_parity": "needs a Gemma-4 E4B model directory and a GPU",
    "test_qwen4_plain_batch_parity": "needs a Qwen4 model directory and a GPU",
    "test_qwen4_mtp_handoff": "needs Qwen4 MTP weights and a GPU",
    "test_qwen4_lora_lmhead_gpu": "needs a GPU (lm_head LoRA kernels vs FP64 reference)",
    "test_qwen4_vision_residency_gpu": "needs a GPU (vision weight residency A/B)",
    "test_qwen38_kernels_gpu": "needs a GPU (Level Zero device, compares kernels with CPU references)",
    "test_exl3_dense_prefill_gpu": "needs a GPU and the kernel pack (L2-strip EXL3 prefill kernels vs the per-tile EXL3 prefill kernels)",
    "test_exl3_b8_h8_gpu": "needs a GPU and baseline/candidate kernel packs (EXL3 b8 Hadamard epilogue byte parity)",
    "test_exl3_quad_dec_gpu": "needs an Intel GPU and two EXL3 kernel packs (quad b8/b10 parity)",
    "test_exl3_dec_sk_gpu": "needs a GPU and the kernel pack (Split-K EXL3 dense decode: M invariance, parity with the single-pass kernels, timing)",
    "test_exl3_pair_sk_rot_gpu": "needs a GPU and the kernel pack (paired EXL3 Split-K FP32 partials, serial vs verify)",
    "test_gqa_flash_decode_gpu": "needs a GPU and the kernel pack (128-GRF cooperative SLM FlashDecoding & Qwen3 GDN M1 parity and cold-L2 microbenchmark)",
    "test_fp8_xmx_gpu": "needs a GPU and the kernel pack (multi-row FP8 block-scale XMX GEMM parity and cold-L2 B70 microbenchmark for GLM-5.3 and DeepSeek-V4.1)",
    "test_qwen3_tp_gpu": "needs a GPU pair and a Qwen3 model directory",
    "test_non_p2p_tp_host": "needs a GPU (Host-USM TP collectives)",
    "test_qwen4_qsa_top512": "needs a GPU (QSA top-512 radix selector)",
    "test_nemotron_h_chat_cpu": "needs a NemotronH model directory (its tokenizer.json and chat_template.jinja)",
    "test_nemotron_h_logit_gate": "needs a GPU, a NemotronH xebit4_mixed checkpoint and the CPU reference logits",
    "test_nemotron_h_moe_gpu": "needs a GPU and the kernel pack (NemotronH XeBit4 relu^2 expert chain vs CPU reference)",
    "test_nemotron_h_ops_gpu": "needs a GPU and the kernel pack (NemotronH Mamba-2 / router / norm kernels vs CPU reference)",
    "test_nemotron_h_verify_gpu": "needs a GPU, the kernel pack and a NemotronH model directory (verify + Mamba state commit vs serial decode)",
    "test_nemotron_h_xmx_attn_gpu": "needs a GPU and the kernel pack (NemotronH XMX attention: rows alone vs in a block, byte parity)",
    "test_nemotron_h_slots_ops_gpu": "needs a GPU and the kernel pack (NemotronH multi-slot kernels vs their single-sequence kernels, bit for bit)",
    "test_nemotron_h_slots_gpu": "needs a GPU, the kernel pack and a NemotronH model directory (multi-slot prefill + batched decode vs serial decode)",
    "test_argmax_stage1_gpu": "needs a GPU (argmax launch geometry on Level Zero)",
    "test_qwen4_prompt_chunk_parity": "needs a Qwen4 model directory and a GPU",
    "test_gemma4_prompt_chunk_parity": "needs a Gemma-4 model directory and a GPU",
    "test_qwen4_exl3_mtp_prefix_gpu": "needs an Intel GPU and compiled kernel modules",
    "test_qwen4_dflash_pair_parity": "needs a Qwen4 model, a DFlash-2 drafter and a GPU",
    "test_tp2_overlap_fault_recovery": "needs two GPUs, a model and a binary built with -DXE_SERVE_FAULT_INJECT=ON",
    "test_qwen4_multi_slot_graph_cache": "needs a GPU, kernels and a Qwen4 model directory",
    "test_loop_g1": "needs a GPU, kernels and the loop adapter bundle",
    "test_loop_loader": "needs the loop adapter directory as argv[1]",
    "test_prefill_track2_cpu": "manual x86-64 Linux OpenCL emulator, needs clang in PATH, -rdynamic and "
                               "-ffp-contract=off (see tests/test_prefill_track2_cpu.cpp)",
    "test_http_server": "needs a model directory and the xe-serve binary",
    "test_loop_concurrency": "needs a model, an n-gram table and a GPU",
    "test_loop_g2": "needs a model, the loop bundle and a GPU",
    "test_parity": "needs a model directory and a GPU",
    "test_prefix_cache_parity": "needs a Qwen4 model directory and a GPU",
    "test_mtp_live_prefix": "needs a Qwen4 server with MTP and the prefix cache enabled",
    "test_tier2_split_parity": "needs a Qwen4 model directory and a GPU",
    "test_qwen4_dflash_batch": "needs a model, a drafter and a GPU",
    "test_tp_full_prefill": "needs a model, a prompt file and two GPUs",
    "test_tool_calling": "needs a live server URL (the server needs a model and a GPU)",
    "test_qwen3_verify_kernels_ocl": "needs pyopencl and an Intel OpenCL runtime; prints SKIP and exits 0 without one",
    "test_nemochonk_rowinv_ocl_cpu": "needs the Intel OpenCL CPU runtime (libintelocl) and -lOpenCL, 5-9 min; XE_OCL_TEST_REQUIRE=1 fails instead of SKIP",
    "test_nemochonk_slots_ocl_cpu": "needs the Intel OpenCL CPU runtime (libintelocl, SVM buffers) and -lOpenCL, about 10 min; XE_OCL_TEST_REQUIRE=1 fails instead of SKIP",
    "test_nemochonk_exl3_rowinv_ocl_cpu": "needs the Intel OpenCL CPU runtime (libintelocl, SVM buffers) and -lOpenCL, about 20 min; emulates the Xe DPAS / 2D block builtins on the CPU (XE_OCL_TEST_DEVICE=gpu runs them natively); XE_OCL_TEST_REQUIRE=1 fails instead of SKIP",
    "test_qwen4_qsa_g12_ocl": "needs pyopencl and an Intel Xe2 GPU (DPAS, 2D block reads); prints SKIP and exits 0 without one",
    "test_deepseek_v41_gpu": "needs a GPU and DeepSeek-V4.1 fixture (full forward GPU parity vs FP32 reference)",
    "test_dsv41_exl3_gpu": "needs a GPU (end-to-end synthetic DeepSeek-V4.1 EXL3 mul1 GPU parity + 3-tier + --pp 2 + YOCO prefill truncation)",
    "test_dsv41_gemm_gpu": "needs a GPU (bitwise parity of the blocked Engram BF16 XMX linear)",
    "test_dsv41_router_mt_gpu": "needs a GPU (DeepSeek-V4.1 multi-token router parity and microbenchmark)",
    "test_dsv41_dspark_gpu": "needs a GPU (real-shape DeepSeek-V4.1 DSpark drafter sub-op parity, cross-pack digests and microbenchmark)",
    "test_dsv41_xmx_small_gpu": "needs a GPU (bitwise M-invariance of the BF16 linear kernels across M=1..16 and the XMX small-batch microbenchmark)",
    "test_dsv41_attn_kernels_gpu": "needs a GPU (DeepSeek-V4.1 indexer score, candidate blocks, top-k and sparse attention exactness + microbenchmark)",
    "test_dsv41_grouped_moe_gpu": "needs a GPU (real-shape DeepSeek-V4.1 grouped vs per-expert EXL3 MoE exactness + microbenchmark)",
    "test_dsv41_repack_gpu": "needs a GPU (real-shape DeepSeek-V4.1 cold-expert GPU repack byte parity vs exl3_pack_supertile + microbenchmark)",
    "test_dsv41_grouped_prefill_moe_gpu": "needs a GPU (real-shape DeepSeek-V4.1 grouped prefill vs per-expert EXL3 MoE exactness + microbenchmark)",
    "test_dsv41_tokenizer": "needs a DeepSeek-V4.1 tokenizer.json and Python transformers (run standalone against 1214/1017 tokenizer)",
    "test_glm53_gpu": "needs a GPU and synthetic GLM-5.3 fixtures (hybrid KDA/DSA, EXL3/FP8, 3-tier and --pp 2 parity)",
    "test_glm53_prefill_gpu": "needs a GPU and a synthetic GLM-5.3 fixture (chunkwise KDA, XMX mHC, strip-tiled wide chunks and the P2P stage hand-off against their fallbacks)",
    "test_glm53_tokenizer": "needs a GLM-5.3 tokenizer.json and Python transformers (run standalone against the zai-org tokenizer)",
    "test_lfm_tokenizer": "needs an LFM3 tokenizer.json/chat_template.jinja and Python transformers (run standalone against the official checkpoint)",
}

GROUPS = ("cpp", "py", "py-torch")


def suite_files():
    """Every tests/test_*.cpp and tests/test_*.py stem."""
    return sorted({p.stem for p in (ROOT / "tests").glob("test_*") if p.suffix in (".cpp", ".py")})


def run(cmd, timeout, env=None):
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr), time.time() - t0
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"") + (e.stderr or b"")
        out = out.decode(errors="replace") if isinstance(out, bytes) else out
        return 124, out + f"\nTIMEOUT after {timeout}s", time.time() - t0


_CPU_ONLY_SENSITIVE_SRCS = frozenset({"src/safetensors.cpp"})


def _mem_avail_gb():
    try:
        info = Path("/proc/meminfo").read_text(encoding="utf-8")
        for prefix in ("MemAvailable:", "MemTotal:"):
            for line in info.splitlines():
                if line.startswith(prefix):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return 0.0


def _default_jobs(mem_gb_per_job=2.0):
    cpus = os.cpu_count() or 2
    avail = _mem_avail_gb()
    if avail > 0 and mem_gb_per_job > 0:
        return max(1, min(cpus, max(1, int(avail // mem_gb_per_job))))
    return max(1, cpus)


_FAST_LINKER_CACHE = None


def _fast_linker_flag():
    global _FAST_LINKER_CACHE
    if _FAST_LINKER_CACHE is not None:
        return _FAST_LINKER_CACHE
    _FAST_LINKER_CACHE = []
    if sys.platform != "win32":
        cxx = _cxx_cmd()
        # Only probe direct g++/clang++ invocations (skip wrapper ambiguity).
        comp = cxx[-1]
        for exe, flag in (("mold", "-fuse-ld=mold"), ("ld.lld", "-fuse-ld=lld"), ("lld", "-fuse-ld=lld")):
            if shutil.which(exe):
                try:
                    p = subprocess.run(
                        [comp, flag, "-x", "c++", "-", "-o", os.devnull],
                        input="int main(){return 0;}\n", text=True,
                        capture_output=True, timeout=15,
                    )
                    if p.returncode == 0:
                        _FAST_LINKER_CACHE = [flag]
                        break
                except (OSError, subprocess.TimeoutExpired):
                    pass
    return _FAST_LINKER_CACHE


def _changed_suite_names(base_ref, suites):
    """Map files changed since base_ref to impacted suite names (conservative: misses never skip)."""
    cmd = ["git", "diff", "--name-only", base_ref]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"git diff --name-only {base_ref} failed: {p.stderr.strip()}")
    changed = [line.strip() for line in p.stdout.splitlines() if line.strip()]
    if not changed:
        return set()
    changed_set = set(changed)
    changed_src_cpps = {f for f in changed if f.startswith("src/") and f.endswith(".cpp")}
    changed_hdrs = {Path(f).name for f in changed if f.startswith("src/") and f.endswith(".hpp")}
    names = set()
    for s in suites:
        ext = ".cpp" if s.kind == "cpp" else ".py"
        rel = f"tests/{s.name}{ext}"
        if rel in changed_set:
            names.add(s.name)
            continue
        if any(src in changed_src_cpps for src in s.srcs):
            names.add(s.name)
            continue
        if changed_hdrs:
            test_path = ROOT / rel
            if test_path.is_file():
                try:
                    txt = test_path.read_text(errors="ignore")
                except OSError:
                    continue
                if any(hdr in txt for hdr in changed_hdrs):
                    names.add(s.name)
    return names


def _cxx_cmd():
    cxx = os.environ.get("CXX") or "g++"
    if os.environ.get("XE_NO_CCACHE") == "1" or " " in cxx:
        return cxx.split()
    for launcher in ("ccache", "sccache"):
        path = shutil.which(launcher)
        if path:
            return [path, cxx]
    return [cxx]


def _effective_opt(s, sanitizer):
    if sanitizer == "none":
        return tuple(s.opt)
    kept = [
        f for f in s.opt
        if not f.startswith("-O")
        and not f.startswith("-fsanitize=")
        and not f.startswith("-fno-sanitize-recover")
        and f != "-g"
    ]
    if sanitizer == "asan":
        return tuple(["-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                      "-fno-omit-frame-pointer"] + kept)
    if sanitizer == "tsan":
        kept = [f for f in kept if f != "-Werror"]
        return tuple(["-O1", "-g", "-fsanitize=thread", "-fno-omit-frame-pointer"] + kept)
    raise ValueError(f"unknown sanitizer mode: {sanitizer}")


def _shared_obj_key(src, opt, flags):
    """Canonical compile key for a shared src/*.cpp object.

    Normalizes link-only flags and warning-only flags (-Wuninitialized), always enables
    -ffunction-sections/-fdata-sections and -pthread (ABI-compatible with all consumers), and
    scopes -DXE_SAFETENSORS_CPU_ONLY strictly to src/safetensors.cpp so tokenizer.cpp /
    structured_output.cpp / qwen4_vision.cpp / deepseek_v41_engram.cpp / l0_runtime.cpp
    compile once instead of 2-4x.
    """
    norm = []
    for f in flags:
        if f.startswith("-l") or f.startswith("-Wl,"):
            continue
        if f in ("-ffunction-sections", "-fdata-sections", "-pthread"):
            continue
        if f == "-DXE_SAFETENSORS_CPU_ONLY" and src not in _CPU_ONLY_SENSITIVE_SRCS:
            continue
        norm.append(f)
    has_wall = "-Wall" in opt
    norm_opt = tuple(f for f in opt if not (f == "-Wuninitialized" and has_wall))
    cf = tuple(sorted(set(norm)) + ["-ffunction-sections", "-fdata-sections", "-pthread"])
    return (src, norm_opt, cf)


def _precompile_shared_objects(chosen, build_dir, jobs, compile_timeout, sanitizer="none"):
    """Compile any s.srcs .cpp used by >=2 chosen suites once into a shared .o cache."""
    counts = {}
    for s in chosen:
        if s.kind != "cpp":
            continue
        opt = _effective_opt(s, sanitizer)
        for src in s.srcs:
            key = _shared_obj_key(src, opt, s.flags)
            counts[key] = counts.get(key, 0) + 1
    shared_keys = sorted((k for k, n in counts.items() if n >= 2), key=lambda k: (-counts[k], k[0]))
    if not shared_keys:
        return {}
    obj_dir = Path(build_dir) / "_shared_objs"
    obj_dir.mkdir(parents=True, exist_ok=True)
    cxx = _cxx_cmd()

    def build_one(idx_key):
        idx, (src, opt, cf_flags) = idx_key
        obj = str(obj_dir / f"s{idx}_{Path(src).stem}.o")
        cmd = [*cxx, "-std=c++20", "-pipe", *opt, "-Isrc", "-c", src, *cf_flags, "-o", obj]
        rc, out, _ = run(cmd, compile_timeout)
        return (src, opt, cf_flags), (obj if rc == 0 else None), out

    t0 = time.time()
    obj_map = {}
    with cf.ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        for key, obj, _out in pool.map(build_one, enumerate(shared_keys)):
            if obj is not None:
                obj_map[key] = obj
    saved = sum(counts[k] - 1 for k in obj_map)
    if obj_map:
        print(
            f"cpu_suites: precompiled {len(obj_map)} shared .o object(s) in {time.time() - t0:.1f}s "
            f"(eliminating {saved} duplicate src/*.cpp compiles)",
            flush=True,
        )
    return obj_map


def run_suite(s, build_dir, compile_timeout, run_timeout, shared_objs=None, sanitizer="none"):
    """Returns (ok, seconds, log). A compile failure and a failed run both count as failures."""
    log, t0 = [], time.time()
    if s.kind == "cpp":
        exe = str(Path(build_dir) / s.name)
        opt = _effective_opt(s, sanitizer)
        inputs = []
        for src in s.srcs:
            key = _shared_obj_key(src, opt, s.flags)
            inputs.append(shared_objs[key] if shared_objs and key in shared_objs else src)
        cxx = _cxx_cmd()
        linker = _fast_linker_flag()
        cmd = [*cxx, "-std=c++20", "-pipe", *opt, *linker, "-Isrc", f"tests/{s.name}.cpp", *inputs, *s.flags, "-o", exe]
        rc, out, _ = run(cmd, compile_timeout)
        if rc != 0:
            return False, time.time() - t0, "COMPILE FAILED: " + " ".join(cmd) + "\n" + out[-3000:]
        san_env = {}
        if sanitizer == "asan":
            san_env["ASAN_OPTIONS"] = os.environ.get("ASAN_OPTIONS", "halt_on_error=1:detect_leaks=1")
            san_env["UBSAN_OPTIONS"] = os.environ.get("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        elif sanitizer == "tsan":
            san_env["TSAN_OPTIONS"] = os.environ.get("TSAN_OPTIONS", "halt_on_error=1")
        for extra in s.env_runs:
            rc, out, _ = run([exe], run_timeout, {**os.environ, **san_env, **extra})
            tag = f" [{' '.join(f'{k}={v}' for k, v in extra.items())}]" if extra else ""
            if rc != 0:
                return False, time.time() - t0, f"RUN FAILED rc={rc}{tag}\n" + out[-3000:]
            log.append(out)
    else:
        rc, out, _ = run([sys.executable, f"tests/{s.name}.py", *s.flags], run_timeout)
        if rc != 0:
            return False, time.time() - t0, f"RUN FAILED rc={rc}\n" + out[-3000:]
    return True, time.time() - t0, "\n".join(log)


def shard_suites(suites, shard_index, shard_count):
    """Deterministic round-robin split of suites by name across shard_count disjoint shards.

    Names are sorted first so every runner agrees on the partition without a shared state file.
    Round-robin over the sorted list keeps the measured compile+run cost of the 4 CI shards
    within ~13% of each other (max/mean).
    """
    if shard_count < 1:
        raise ValueError("shard_count must be >= 1")
    if not (0 <= shard_index < shard_count):
        raise ValueError("shard_index must be in [0, shard_count)")
    return sorted(suites, key=lambda s: s.name)[shard_index::shard_count]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", default="cpp,py", help="comma list of cpp, py, py-torch, or all (default cpp,py)")
    ap.add_argument("--only", default="", help="comma list of suite names")
    ap.add_argument("--changed", nargs="?", const="origin/main", default="",
                    help="run only suites impacted by files changed vs REF (default origin/main)")
    ap.add_argument("-j", "--jobs", type=int, default=_default_jobs(),
                    help="parallel jobs (default: min(nproc, MemAvailable/2GiB))")
    ap.add_argument("--compile-timeout", type=int, default=300)
    ap.add_argument("--run-timeout", type=int, default=120)
    ap.add_argument("--sanitizer", choices=("none", "asan", "tsan"), default="none",
                    help="override C++ suites to run under ASan+UBSan or TSan")
    ap.add_argument("--shard-count", type=int, default=1, help="number of disjoint shards (default 1)")
    ap.add_argument("--shard-index", type=int, default=0, help="0-based shard to run (requires --shard-count)")
    ap.add_argument("--list", action="store_true", help="print suites and exclusions, run nothing")
    args = ap.parse_args()
    if args.shard_count < 1:
        ap.error("--shard-count must be >= 1")
    if not (0 <= args.shard_index < args.shard_count):
        ap.error("--shard-index must be in [0, --shard-count)")

    groups = set(GROUPS if args.group == "all" else args.group.split(","))
    if not groups <= set(GROUPS):
        ap.error(f"unknown group in {args.group!r}; use {', '.join(GROUPS)} or all")
    only = {x for x in args.only.split(",") if x}
    unknown = only - {s.name for s in SUITES}
    if unknown:
        ap.error("unknown suite: " + ", ".join(sorted(unknown)))
    changed_names = None
    if args.changed:
        try:
            changed_names = _changed_suite_names(args.changed, SUITES)
        except RuntimeError as exc:
            ap.error(str(exc))
    chosen_all = [
        s for s in SUITES
        if s.kind in groups
        and (not only or s.name in only)
        and (changed_names is None or s.name in changed_names)
    ]
    chosen = (shard_suites(chosen_all, args.shard_index, args.shard_count)
              if args.shard_count > 1 else chosen_all)
    if args.changed and not chosen_all and not args.list:
        print(f"cpu_suites: 0 suites impacted vs {args.changed}", flush=True)
        return 0

    san_tag = f", sanitizer={args.sanitizer}" if args.sanitizer != "none" else ""
    shard_tag = (f", shard={args.shard_index + 1}/{args.shard_count} of {len(chosen_all)}"
                 if args.shard_count > 1 else "")
    print(f"cpu_suites: {len(chosen)} suites, groups={','.join(sorted(groups))}, jobs={args.jobs}"
          f"{shard_tag}{san_tag}", flush=True)
    for name, why in EXCLUDED.items():
        if why.startswith("KNOWN FAILING"):
            print(f"[WARN] {name} is excluded and failing: {why}", flush=True)
    if args.list:
        for s in SUITES:
            print(f"  {s.kind:9s} {s.name}")
        for n, why in EXCLUDED.items():
            print(f"  excluded  {n}: {why}")
        return 0

    build_dir = tempfile.mkdtemp(prefix="xe_cpu_suites_")
    failed, t0 = [], time.time()
    try:
        shared_objs = _precompile_shared_objects(
            chosen, build_dir, args.jobs, args.compile_timeout, sanitizer=args.sanitizer
        )
        with cf.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            futs = {
                pool.submit(
                    run_suite, s, build_dir, args.compile_timeout, args.run_timeout, shared_objs, args.sanitizer
                ): s
                for s in chosen
            }
            for fut in cf.as_completed(futs):
                s = futs[fut]
                ok, dt, log = fut.result()
                print(f"[{'PASS' if ok else 'FAIL'}] {s.name:40s} {dt:6.1f}s", flush=True)
                if not ok:
                    failed.append(s.name)
                    print(log, flush=True)
    finally:
        shutil.rmtree(build_dir, ignore_errors=True)
    print(f"cpu_suites: {len(chosen) - len(failed)}/{len(chosen)} passed in {time.time() - t0:.0f}s", flush=True)
    if failed:
        print("FAILED: " + ", ".join(sorted(failed)), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
