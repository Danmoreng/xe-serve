#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Offline replay of an XE_MOE_ROUTE_DUMP file against expert-cache policies.

The dump (src/qwen4_moe_route_dump.hpp) holds the router's expert ids per decode step and layer. The router does not
look at the cache, so one dump replays under every --moe-cache-slots / --moe-cache-policy value.

Pool model: K = slots per layer (--moe-cache-slots), pool = layers * K slots. Policies:
  lru        global pool, least-recently-used (engine `--moe-cache-policy global`)
  rrip       global pool, RRIP-FP, M = 5 (engine `rrip`)
  lru-layer  K slots per layer, LRU (engine `per-layer`)
  opt        global pool, Belady furthest-next-use, this step's experts pinned (offline bound, not realizable)
  opt-layer  K slots per layer, Belady
  lru-alloc  per-layer LRU with a non-uniform split of the same pool (exact DP over per-layer LRU miss curves);
             "oracle" splits on the measured range, "cv" splits on the first half and is scored on the second
Every policy sees the same per-step sets: the distinct experts of a step, in first-appearance order; hits are
pinned before misses pick victims, as in MoeResidency::route_decode. The cache starts empty, so the first
--warm tokens are not scored. A "compulsory" miss is the first touch of a (layer, expert) in the whole trace.

  python3 tools/moe_route_sim.py DUMP... [--slots 32,64,93,128,160] [--warm 100] [--window 128] [--json OUT]
  python3 tools/moe_route_sim.py --selftest
"""
import argparse
import heapq
import json
import statistics
import struct
import sys
from collections import OrderedDict

import numpy as np

RRIP_M = 5            # XE2_RRIP_M in src/qwen4_moe_residency.hpp
MIN_LAYER_SLOTS = 8   # a decode step needs top_k distinct experts resident at once
INF = 1 << 30


# ---------------------------------------------------------------- reading
def read_dump(path):
    """Return dict: layers, experts, top_k, steps (list of (layer, call, [keys])), ntokens, call_tokens."""
    raw = open(path, "rb").read()
    if len(raw) < 24 or raw[:8] != b"XEMRD001":
        raise ValueError(f"{path}: not an XEMRD001 route dump")
    layers, experts, top_k, _ = struct.unpack_from("<4I", raw, 8)
    off, call, last_tok0, steps, call_rows = 24, -1, None, [], []
    while off < len(raw):
        if off + 8 > len(raw):
            raise ValueError(f"{path}: truncated record header at byte {off}")
        tok0, layer, rows, _pad = struct.unpack_from("<IBBH", raw, off)
        off += 8
        n = rows * top_k
        if off + 2 * n > len(raw):
            raise ValueError(f"{path}: truncated record at byte {off}")
        ids = struct.unpack_from(f"<{n}h", raw, off)
        off += 2 * n
        if layer >= layers or min(ids) < 0 or max(ids) >= experts:
            raise ValueError(f"{path}: record out of range at byte {off}")
        if layer == 0:
            call += 1
            call_rows.append(rows)
        elif call < 0:
            raise ValueError(f"{path}: first record is not layer 0")
        uniq = list(dict.fromkeys(ids))
        steps.append((layer, call, [layer * experts + e for e in uniq]))
    ncalls = len(call_rows)
    if len(steps) != ncalls * layers:
        raise ValueError(f"{path}: {len(steps)} records, expected {ncalls} calls x {layers} layers (truncated run?)")
    return dict(layers=layers, experts=experts, top_k=top_k, steps=steps, call_rows=call_rows)


# ---------------------------------------------------------------- policies
# Each returns a list: misses per step (same order as `steps`).
def sim_lru(steps, cap, per_layer=False):
    """LRU with `cap` slots: one global pool, or `cap` slots for each layer when per_layer."""
    pools = {}
    out = []
    for layer, _call, keys in steps:
        pool_id = layer if per_layer else 0
        od = pools.setdefault(pool_id, OrderedDict())
        hits = [k for k in keys if k in od]
        for k in hits:
            del od[k]
        hs = set(hits)
        nres = len(od) + len(hs)
        miss = 0
        for k in keys:
            if k not in hs:
                if nres >= cap:
                    od.popitem(last=False)
                else:
                    nres += 1
                miss += 1
            od[k] = True
        out.append(miss)
    return out


def sim_rrip(steps, cap):
    """RRIP-FP over the global pool, bit-for-bit the ring-of-lists scheme of MoeResidency (levels 0..M, insert at M-1)."""
    R = RRIP_M + 1
    ring = [OrderedDict() for _ in range(R)]
    where = {}        # key -> ring index
    base = 0
    out = []
    ring_of = lambda lv: (lv + base) % R

    def link(k, lv):
        r = ring_of(lv)
        where[k] = r
        ring[r][k] = True

    def unlink(k):
        del ring[where.pop(k)][k]

    for _layer, _call, keys in steps:
        hits = [k for k in keys if k in where]
        pins = set(hits)
        for k in hits:
            lv = (where[k] - base) % R
            if lv > 0:
                unlink(k)
                link(k, lv - 1)
        miss = 0
        for k in keys:
            if k in pins:
                continue
            if len(where) >= cap:
                victim = None
                for _round in range(2):
                    for c in ring[ring_of(RRIP_M)]:
                        if c not in pins:
                            victim = c
                            break
                    if victim is not None:
                        break
                    mx = -1
                    for lv in range(RRIP_M - 1, -1, -1):
                        if any(c not in pins for c in ring[ring_of(lv)]):
                            mx = lv
                            break
                    if mx < 0:
                        break
                    base = (base - (RRIP_M - mx)) % R
                if victim is None:
                    raise RuntimeError("rrip: no evictable slot")
                unlink(victim)
            link(k, RRIP_M - 1)
            pins.add(k)
            miss += 1
        out.append(miss)
    return out


def next_uses(seq_keys):
    """For a list of per-step key lists, the next step index at which each key recurs (INF: never)."""
    nxt = [None] * len(seq_keys)
    seen = {}
    for i in range(len(seq_keys) - 1, -1, -1):
        nxt[i] = [seen.get(k, INF) for k in seq_keys[i]]
        for k in seq_keys[i]:
            seen[k] = i
    return nxt


def sim_opt(seq_keys, cap):
    """Belady over a sequence of per-step key lists: evict the resident key used furthest in the future (never this step's)."""
    nxt = next_uses(seq_keys)
    res = {}      # key -> its current next-use step
    heap = []     # (-next_use, key), lazy
    out = []
    for i, keys in enumerate(seq_keys):
        step = set(keys)
        miss = 0
        for k, nu in zip(keys, nxt[i]):
            if k in res:
                res[k] = nu
                heapq.heappush(heap, (-nu, k))
        for k, nu in zip(keys, nxt[i]):
            if k in res:
                continue
            if len(res) >= cap:
                stash = []
                while True:
                    negnu, c = heapq.heappop(heap)
                    if res.get(c) != -negnu:
                        continue            # stale entry
                    if c in step:
                        stash.append((negnu, c))
                        continue
                    del res[c]
                    break
                for e in stash:
                    heapq.heappush(heap, e)
            res[k] = nu
            heapq.heappush(heap, (-nu, k))
            miss += 1
        out.append(miss)
    return out


def sim_opt_layer(steps, layers, cap):
    per = [[] for _ in range(layers)]
    idx = [[] for _ in range(layers)]
    for i, (layer, _c, keys) in enumerate(steps):
        per[layer].append(keys)
        idx[layer].append(i)
    out = [0] * len(steps)
    for layer in range(layers):
        for i, m in zip(idx[layer], sim_opt(per[layer], cap)):
            out[i] = m
    return out


# ------------------------------------------------- per-layer LRU miss curves and slot allocation
def lru_depths(steps, layers, experts):
    """Per access (step order, then key order): LRU stack depth within its layer (1 = most recent), INF when never seen.
    Returns (step_of_access, layer_of_access, depth) numpy arrays. LRU is a stack algorithm: miss at capacity c iff depth > c."""
    last = np.full((layers, experts), -1, dtype=np.int64)
    clock = [0] * layers
    st, ly, dp = [], [], []
    for i, (layer, _c, keys) in enumerate(steps):
        row = last[layer]
        es = [k % experts for k in keys]
        for e in es:                      # depth against the cache as it stood at the start of the step
            t = row[e]
            st.append(i)
            ly.append(layer)
            dp.append(INF if t < 0 else 1 + int((row > t).sum()))
        for e in es:                      # then the whole step moves to the top, first-appearance order
            clock[layer] += 1
            row[e] = clock[layer]
    return np.array(st), np.array(ly), np.array(dp)


def miss_curves(layers, experts, layer_of, depth, mask):
    """curve[l][c] = LRU misses of layer l at capacity c (c = 0..experts), over the accesses selected by `mask`."""
    curve = np.zeros((layers, experts + 1), dtype=np.int64)
    d = np.minimum(depth, experts + 1)
    for l in range(layers):
        h = np.bincount(d[mask & (layer_of == l)], minlength=experts + 2)   # h[x] = accesses with depth x (experts+1: cold)
        # misses at c = accesses with depth > c
        curve[l] = h[::-1].cumsum()[::-1][1:experts + 2]
    return curve


def allocate(curve, budget, cmin=MIN_LAYER_SLOTS):
    """Exact min-sum split of `budget` slots over layers (cmin..experts each) for the given miss curves."""
    layers, ncap = curve.shape
    cmax = ncap - 1
    big = np.int64(1) << 60
    dp = np.full(budget + 1, big, dtype=np.int64)
    dp[0] = 0
    choice = np.zeros((layers, budget + 1), dtype=np.int16)
    for l in range(layers):
        new = np.full(budget + 1, big, dtype=np.int64)
        arg = np.zeros(budget + 1, dtype=np.int16)
        for c in range(cmin, min(cmax, budget) + 1):
            cand = dp[:budget + 1 - c] + curve[l, c]
            tgt = new[c:]
            better = cand < tgt
            tgt[better] = cand[better]
            arg[c:][better] = c
        dp, choice[l] = new, arg
    if dp[budget] >= big:
        raise ValueError("allocation infeasible for this budget")
    caps, b = [0] * layers, budget
    for l in range(layers - 1, -1, -1):
        caps[l] = int(choice[l, b])
        b -= caps[l]
    return caps


# ---------------------------------------------------------------- scoring
def window_stats(per_tok, warm, window):
    x = per_tok[warm:]
    n = len(x) // window
    if n == 0:
        return dict(mean=float(x.mean()), median=float(np.median(x)), min=float(x.min()), max=float(x.max()), n_windows=0)
    w = x[:n * window].reshape(n, window).mean(axis=1)
    return dict(mean=float(x.mean()), median=float(np.median(w)), min=float(w.min()), max=float(w.max()), n_windows=int(n))


def analyse(trace, slots, warm, window):
    layers, experts, steps, call_rows = trace["layers"], trace["experts"], trace["steps"], trace["call_rows"]
    ntok = sum(call_rows)
    if ntok <= warm + window:
        raise ValueError(f"trace has {ntok} tokens; need more than warm+window = {warm + window}")
    tok_of_call, t = [], 0
    for r in call_rows:
        tok_of_call.append(t)
        t += r
    step_tok = np.array([tok_of_call[c] for (_l, c, _k) in steps])
    # first-ever touch of each key (compulsory) per step
    seen, first = set(), np.zeros(len(steps), dtype=np.int64)
    for i, (_l, _c, keys) in enumerate(steps):
        for k in keys:
            if k not in seen:
                seen.add(k)
                first[i] += 1
    comp_tok = np.bincount(step_tok, weights=first, minlength=ntok)
    post = step_tok >= warm

    def per_token(step_miss):
        return np.bincount(step_tok, weights=np.array(step_miss, dtype=float), minlength=ntok)

    st, ly, dp = lru_depths(steps, layers, experts)
    acc_tok = step_tok[st]
    mid = warm + (ntok - warm) // 2
    out = {"tokens": ntok, "warm": warm, "window": window, "layers": layers, "experts": experts,
           "distinct_keys_touched": len(seen), "compulsory_post_warm_per_token": float(comp_tok[warm:].mean()), "slots": {}}
    for K in slots:
        S = layers * K
        r = {}
        r["lru"] = per_token(sim_lru(steps, S))
        r["rrip"] = per_token(sim_rrip(steps, S))
        r["lru-layer"] = per_token(sim_lru(steps, K, per_layer=True))
        r["opt"] = per_token(sim_opt([k for (_l, _c, k) in steps], S))
        r["opt-layer"] = per_token(sim_opt_layer(steps, layers, K))
        # per-layer LRU, exact curves; uniform split must reproduce lru-layer
        full = acc_tok >= warm
        cur = miss_curves(layers, experts, ly, dp, full)
        uni = int(cur[:, K].sum())
        sim_uni = float(r["lru-layer"][warm:].sum())
        if uni != int(sim_uni):
            raise AssertionError(f"K={K}: stack-distance LRU {uni} != simulated per-layer LRU {int(sim_uni)}")
        caps = allocate(cur, S)
        oracle = int(sum(cur[l, caps[l]] for l in range(layers)))
        train = (acc_tok >= warm) & (acc_tok < mid)
        test = acc_tok >= mid
        caps_cv = allocate(miss_curves(layers, experts, ly, dp, train), S)
        cur_test = miss_curves(layers, experts, ly, dp, test)
        cv = int(sum(cur_test[l, caps_cv[l]] for l in range(layers)))
        ntok_post, ntok_test = ntok - warm, ntok - mid
        rows = {}
        for name, pt in r.items():
            rows[name] = window_stats(pt, warm, window)
            rows[name]["second_half_mean"] = float(pt[mid:].mean())
        rows["lru-alloc-oracle"] = dict(mean=oracle / ntok_post, caps_min=min(caps), caps_max=max(caps), caps=caps)
        rows["lru-alloc-cv"] = dict(second_half_mean=cv / ntok_test, caps_min=min(caps_cv), caps_max=max(caps_cv))
        rows["lru-layer-uniform-check"] = dict(second_half_mean=float(cur_test[:, K].sum()) / ntok_test)
        # compulsory share of OPT misses (first touch of a key anywhere in the trace) in the scored range
        opt_post = float(r["opt"][warm:].sum())
        rows["opt_compulsory_share"] = float(comp_tok[warm:].sum()) / opt_post if opt_post else None
        rows["opt_layer_compulsory_share"] = float(comp_tok[warm:].sum()) / float(r["opt-layer"][warm:].sum()) if r["opt-layer"][warm:].sum() else None
        lru, opt = rows["lru"]["mean"], rows["opt"]["mean"]
        rows["gap_lru_to_opt_pct"] = 100.0 * (lru - opt) / lru if lru else None
        rows["best_realizable_vs_lru_pct"] = 100.0 * (lru - min(rows["rrip"]["mean"], lru)) / lru if lru else None
        out["slots"][str(K)] = rows
    return out


# ---------------------------------------------------------------- selftest
def selftest():
    L, E = 2, 16
    # hand trace: layer 0 loops over 4 experts with cap 3 (LRU thrashes, OPT does not)
    seq = []
    for t in range(40):
        for l in range(L):
            ids = [t % 4] if l == 0 else [4, 5]
            seq.append((l, t, [l * E + e for e in ids]))
    # LRU per layer with 3 slots on layer 0 loop of 4: every access misses after warm-up
    lru = sim_lru(seq, 3, per_layer=True)
    assert sum(lru[0::2][4:]) == 36, lru[:12]   # a 4-cycle through 3 slots misses every time
    opt = sim_opt_layer(seq, L, 3)
    assert sum(opt[0::2]) < sum(lru[0::2]), (sum(opt[0::2]), sum(lru[0::2]))
    # global LRU with ample space: only compulsory misses (4 + 2 keys)
    assert sum(sim_lru(seq, 100)) == 6
    assert sum(sim_rrip(seq, 100)) == 6
    assert sum(sim_opt([k for (_l, _c, k) in seq], 100)) == 6
    # OPT never loses to LRU/RRIP on a pseudo-random trace
    rng = np.random.default_rng(1)
    seq = []
    for t in range(300):
        for l in range(L):
            seq.append((l, t, [l * E + int(e) for e in dict.fromkeys(rng.integers(0, E, 4).tolist())]))
    o = sum(sim_opt([k for (_l, _c, k) in seq], 12))
    assert o <= sum(sim_lru(seq, 12)) and o <= sum(sim_rrip(seq, 12))
    # allocation: layer 0 needs 6 slots, layer 1 needs 2; budget 8 is feasible and beats nothing worse than uniform
    curve = np.array([[10, 9, 8, 7, 6, 5, 0, 0, 0], [3, 0, 0, 0, 0, 0, 0, 0, 0]])
    assert allocate(curve, 8, cmin=1) == [6, 2] or allocate(curve, 8, cmin=1) == [7, 1]
    print("moe_route_sim selftest: ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dumps", nargs="*")
    ap.add_argument("--slots", default="32,64,93,128,160", help="K = slots per layer, comma separated")
    ap.add_argument("--warm", type=int, default=100)
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--json", help="write full results here")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    if not a.dumps:
        ap.error("give at least one dump file")
    slots = [int(x) for x in a.slots.split(",")]
    res = {}
    for p in a.dumps:
        res[p] = analyse(read_dump(p), slots, a.warm, a.window)
        r = res[p]
        print(f"\n{p}: {r['tokens']} tokens, warm {r['warm']}, windows of {r['window']} tokens")
        print(f"{'K':>4} {'LRU':>7} {'RRIP':>7} {'LRU/lay':>8} {'alloc-or':>8} {'OPT':>7} {'OPT/lay':>8} {'gapLRU>OPT':>11} {'OPTcomp%':>9}")
        for K, row in r["slots"].items():
            print(f"{K:>4} {row['lru']['median']:7.2f} {row['rrip']['median']:7.2f} {row['lru-layer']['median']:8.2f} "
                  f"{row['lru-alloc-oracle']['mean']:8.2f} {row['opt']['median']:7.2f} {row['opt-layer']['median']:8.2f} "
                  f"{row['gap_lru_to_opt_pct']:10.1f}% {100 * (row['opt_compulsory_share'] or 0):8.1f}%")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
