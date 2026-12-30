#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Static wiring checks for the v0.21 launch P0 fixes (#575, #536, #199, #535)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
main = (ROOT / "src/main.cpp").read_text()
http_server = (ROOT / "src/http_server.hpp").read_text()
qwen4 = (ROOT / "src/qwen4_model.cpp").read_text()
lineage = (ROOT / "src/lineage_prefix_cache.hpp").read_text()
muse_batch = (ROOT / "src/muse_batch.hpp").read_text()
glm5 = (ROOT / "src/glm5_next_model.hpp").read_text()
nemotron = (ROOT / "src/nemotron_h_model.hpp").read_text()

failures = []


def need(cond, msg):
    if not cond:
        failures.append(msg)


# #575: CLI filter copy uses the explicit bitmask; NemoChonk HTTP serve propagates budget message.
need("copy_sampling_filters(cli_sampling, sp, cli_sampling_explicit)" in main,
     "#575: copy_sampling_filters must receive the explicit CLI mask")
need("cli_sampling_explicit |= option->explicit_bit;" in main,
     "#575: sampling filters must mark their explicit bit when parsed")
need("hc.default_thinking_budget_message = d.thinking_budget_message;" in http_server and
     "d.thinking_budget_message = thinking_budget_message;" in main and
     main.count("make_http_cfg_for(") >= 6,
     "#575: unified HTTP config builder must propagate default_thinking_budget_message across all serve blocks")

# #536: abort/error guards invalidate live state only, never committed host checkpoints.
need("void invalidate_live()" in lineage, "#536: LineagePrefixCache::invalidate_live missing")
need("invalidate_live" in lineage and "void invalidate_live() {" in lineage,
     "#536: invalidate_live definition missing")
blocks = re.findall(r"struct CacheFailClosed\s*\{.*?\n    \} cache_guard[^;]*;", main, re.S)
need(len(blocks) >= 4, "#536: expected 4+ CacheFailClosed guards in main.cpp")
for i, block in enumerate(blocks):
    need("invalidate_live()" in block and "invalidate_all" not in block,
         f"#536: CacheFailClosed #{i} must call invalidate_live only")
need(re.search(r"struct Qwen3LineageCacheGuard\s*\{.*?invalidate_live\(\)", main, re.S) is not None,
     "#536: Qwen3LineageCacheGuard must call invalidate_live")
need(main.count("invalidate_live()") >= 5,
     "#536: Muse/GLM5/DeepSeek/Qwen3 fail-closed guards must call invalidate_live")
need("slot_pc[(size_t)i].invalidate_live();" in muse_batch,
     "#536: Muse batch cancel must preserve committed slot checkpoints")
# #536 H3: both Nemotron-H abort guards preserve checkpoints via invalidate_live (full wipe only mid-verify).
nh_guards = re.findall(r"struct NhRollback\s*\{.*?\n    \} nh_rollback;", main, re.S)
need(len(nh_guards) >= 2, "#536 H3: expected 2 Nemotron-H NhRollback guards in main.cpp")
for i, block in enumerate(nh_guards):
    need("invalidate_live()" in block and "invalidate_all()" in block and "verify_pending()" in block,
         f"#536 H3: NhRollback #{i} must use invalidate_live until verify_pending()")
need("bool verify_pending() const { return verify_m_ != 0; }" in nemotron,
     "#536 H3: NemotronHEngine::verify_pending accessor missing")

# #199: default GLM5 MLA XMX threshold restored to kMaxVerify + 1.
need("inline constexpr int kGlm5MlaXmxDefaultMinM = 17;" in glm5,
     "#199: GLM5 MLA XMX default min_m must be 17")

# #535: runtime uses accurate SP-MoE budget, deferred-MoE pool subtraction, and chunk planner.
need("q4_tp_sp_moe_fits(budget)" in qwen4, "#535: q4_tp_sp_moe_eligible must use q4_tp_sp_moe_fits budget")
need("q4_deferred_exl3_moe_rank_bytes(" in qwen4, "#535: deferred EXL3 MoE bytes helper missing")
need("q4_tp_pick_prefill_chunk(" in qwen4, "#535: prefill chunk planner not wired into Qwen4Engine ctor")
need("q4_kv_pool_target_bytes(" in qwen4, "#535: KV pool target does not subtract deferred MoE weights")
need("q4_tp_group_min_vram(rank_vrams)" in qwen4,
     "#535 B1: TP group must plan against min VRAM across ranks")
need("q4_tp_rank_arena_matches(ranks_[0]->max_batch_, ranks_[0]->max_decode_batch_" in qwen4,
     "#535 B1: TP group must fail-closed on rank arena mismatch")
need("force_sp, plan_vram, fixed_batch)" in qwen4,
     "#535 B2: TP group must pass decided sp_moe/max_batch into every rank")
moe_span = qwen4.split("q4_tp_sp_moe_eligible(l0_")[1].split("init_xefitq")[0] if "q4_tp_sp_moe_eligible(l0_" in qwen4 else ""
need("*mtp_src," in moe_span and "plan_total_vram_bytes_" in moe_span,
     "#535 H1/B1: SP-MoE eligibility must receive resolved MTP source and group plan VRAM")
mtp_pos = qwen4.find("cfg_.has_mtp = true;")
sp_moe_pos = qwen4.find("q4_tp_sp_moe_eligible(l0_")
need(mtp_pos >= 0 and sp_moe_pos >= 0 and mtp_pos < sp_moe_pos,
     "#535 H1: MTP must be resolved before q4_tp_sp_moe_eligible")
need("q4_unified_kv_pool_floor_bytes(one_slot_kv, (uint64_t)kv_pool_bytes_)" in qwen4,
     "#535 H2: unified-KV chunk planner must reserve the KV pool floor")
need("target_pool == 0" in qwen4 and "target_pool = 256ULL << 20" not in qwen4,
     "#535 H2: target_pool == 0 must fail closed instead of grabbing 256 MiB")
need("q4_tp_pick_prefill_chunk(" in qwen4 and "[&](int m) { shape.max_batch = m; return q4_prefill_scratch_bytes(shape); }, kv_floor)" in qwen4,
     "#535 H2: prefill chunk planner must receive kv_floor")
need("min_rank_batch" in main and "tp_engine.ranks_[0]->max_batch_ < chunk" not in main,
     "#535 B1: Qwen4 group serving must clamp chunk to min_rank_batch across all ranks")

if failures:
    for f in failures:
        print("FAIL", f)
    raise SystemExit(1)
print("test_v021_p0_static: PASS")
