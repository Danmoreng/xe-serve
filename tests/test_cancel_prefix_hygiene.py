#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Cancelled-prompt prefix-cache hygiene: abort drains Qwen4 snapshots and lineage caches fail closed."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
main = (ROOT / "src/main.cpp").read_text()
cpp = (ROOT / "src/qwen4_model.cpp").read_text()
hpp = (ROOT / "src/qwen4_model.hpp").read_text()
pp = (ROOT / "src/qwen4_pp_group.hpp").read_text()
ep = (ROOT / "src/qwen4_ep_group.hpp").read_text()

failures = []


def need(cond, msg):
    if not cond:
        failures.append(msg)


need("void Qwen4Engine::cancel_async_prefix_entry() noexcept" in cpp, "engine cancel_async_prefix_entry missing")
need("void Qwen4TPGroup::cancel_async_prefix_entry() noexcept" in cpp, "TP cancel_async_prefix_entry missing")
need("void Qwen4PPGroup::cancel_async_prefix_entry() noexcept" in cpp, "PP cancel_async_prefix_entry missing")
need("void Qwen4EPGroup::cancel_async_prefix_entry() noexcept" in cpp, "EP cancel_async_prefix_entry missing")
need("void cancel_async_prefix_entry() noexcept;" in hpp, "engine/TP header missing cancel_async_prefix_entry")
need("void cancel_async_prefix_entry() noexcept;" in pp, "PP header missing cancel_async_prefix_entry")
need("void cancel_async_prefix_entry() noexcept;" in ep, "EP header missing cancel_async_prefix_entry")

need("static void q4_abort_prefill_cleanup" in main, "Qwen4 abort cleanup helper missing")
need(main.count("q4_abort_prefill_cleanup(engine, live_state)") >= 4, "Qwen4 serial/DFlash abort paths must drain snapshots")
need("q4_abort_prefill_cleanup(engine, nullptr)" in main, "Qwen4 session start must drain a prior cancelled capture")
need("flush_async_prefix_entry();" in cpp[cpp.index("Qwen4Engine::begin_prefix_upload"): cpp.index("Qwen4Engine::begin_prefix_upload") + 400],
     "begin_prefix_upload must drain an in-flight snapshot before overwriting KV")

# Lineage families fail closed: an aborted request cannot commit a live or checkpoint entry.
need(main.count("CacheFailClosed") >= 4, "NemoChonk/Muse/GLM/DeepSeek CacheFailClosed guards missing")
need("Qwen3LineageCacheGuard" in main, "Qwen3 lineage abort guard missing")
need(main.count("NhRollback") >= 2, "NemotronH abort rollback missing")
need("if (live) live->clear();" in main, "Gemma/Qwen3/dense abort paths must clear live prefix state")

# Batch cancel while prefilling invalidates the slot live state and flushes the snapshot.
need("if (j->prefilling) {" in main and "slot_live_[(size_t)j->slot_id].invalidate();" in main,
     "batch cancel while prefilling must invalidate slot live state")
need("engine_.flush_async_prefix_entry();" in main, "batch finish_job must flush async prefix snapshots")

if failures:
    for f in failures:
        print("FAIL", f)
    raise SystemExit(1)
print("test_cancel_prefix_hygiene: PASS")
