#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Regression guard for the async prefix snapshot's cross-engine handoff (#66).

The L0 26.31 driver can miss a cross-engine immediate-command-list event signal/wait and leave the
host spinning in zeEventHostSynchronize. The snapshot protocol must therefore use a host-confirmed
CCS drain before queueing the independent BCS readback, and must wait on the BCS queue rather than
on a snapshot event.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cpp = (ROOT / "src/qwen4_model.cpp").read_text()
hpp = (ROOT / "src/qwen4_model.hpp").read_text()

begin = cpp.index("bool Qwen4Engine::begin_async_rank_snapshot")
finish = cpp.index("Q4RankSnapshot Qwen4Engine::finish_async_rank_snapshot")
cancel = cpp.index("void Qwen4Engine::cancel_async_rank_snapshot")
flush = cpp.index("void Qwen4Engine::flush_async_prefix_entry")
begin_body = cpp[begin:finish]
finish_body = cpp[finish:cancel]
cancel_body = cpp[cancel:flush]

failures = []
for name, text in (("begin", begin_body), ("finish", finish_body), ("cancel", cancel_body)):
    if "snap_bcs_ev" in text or "snap_ccs_ev" in text or "snap_ev_pool" in text:
        failures.append(f"{name}: snapshot event handles reintroduced")
if "bcs_wait" in begin_body:
    failures.append("begin: BCS waits on a cross-engine event")
if "l0_.sync();\n    imm_dirty_ = false;\n\n    // Phase 2 (BCS)" not in begin_body:
    failures.append("begin: CCS staging is not host-confirmed before BCS readback")
if "l0_.sync_bcs();" not in finish_body:
    failures.append("finish: BCS completion is not queue-synchronized")
if "l0_.sync_bcs();" not in cancel_body:
    failures.append("cancel: BCS completion is not queue-synchronized")
if "snap_ev_pool" in hpp or "snap_bcs_ev" in hpp or "snap_ccs_ev" in hpp:
    failures.append("header: snapshot event state reintroduced")

if failures:
    for f in failures:
        print("FAIL", f)
    raise SystemExit(1)
print("test_async_prefix_snapshot_protocol: PASS")
