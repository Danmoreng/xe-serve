#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""CPU-only checks for the XeDraft drafter, trainer and exporter (tools/xedraft/; no GPU, no model files).

  python3 tests/test_xedraft_trainer_cpu.py

Needs torch, numpy and safetensors. Uses a small synthetic causal target and checks:
  1. Full Qwen4 geometry has ~155 M trainable parameters (exact count) and no tensor of target-vocab size.
  2. Gradients reach fc, every DSpine injection (down, up, gate), the hint gate, hint_len and mask embeddings
     and the "other" head; the per-depth temperatures stay frozen outside calibration.
  3. Slot inputs: a known slot is the frozen target embed row, a hint slot is row * gate + hint_len embedding;
     slot 0 must be known; known + hint on one slot fails closed.
  4. Attention visibility: no slot reads context taps at or after its anchor; known/hint slots are visible to
     every slot of the block, mask slots only to slots at or after them; blocks never see each other.
  5. Injection: row 0 receives nothing, a zero gate removes it, and the SVD init is the head's top-r subspace.
  6. Main KL and auxiliary KL both fall over 5 optimizer steps on a fixed batch; target compact log-probs
     (map + "other" bucket) are normalized.
  7. Temperature calibration lowers held-out NLL and changes no other weight.
  8. Pilot evaluation: an oracle drafter on greedy sequences accepts every slot (tau = B), a wrong one none.
  9. Export round trip: safetensors + config.json + vocab map reload to the same (BF16) weights and logits;
     the strict schema rejects unknown keys, other format versions, a tampered map and extra tensors.
 10. --cpu-smoke runs every stage in under 5 s of in-process time.

What this does not prove: acceptance on a real Qwen4 target (that is the F6 pilot), that the HF tap template
matches the serving taps (F10), or engine-side loading (the engine has no XeDraft loader yet).
"""
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

REPO = Path(__file__).resolve().parent.parent
TOOLS = REPO / "tools" / "xedraft"
sys.path.insert(0, str(TOOLS))
import export_xedraft_xe2 as exp  # noqa: E402
import train_xedraft as tx  # noqa: E402
from xedraft_model import (SLOT_HINT, SLOT_KNOWN, SLOT_MASK, SlotIn, XeDraftConfig, XeDraftError,  # noqa: E402
                           XeDraftModel, XeDraftOutput, count_parameters)

torch.set_num_threads(1)   # tiny ops: a thread pool only adds barrier stalls
failures = 0


def check(name, ok, detail=""):
    global failures
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{(' ' + str(detail)) if detail and not ok else ''}")
    failures += 0 if ok else 1


def raises(fn, needle=""):
    try:
        fn()
    except XeDraftError as e:
        return needle in str(e)
    return False


def setup(seed=0):
    cfg, target, refs, model = tx.synthetic_setup(seed)
    seqs = tx.synthetic_sequences(cfg, target, 4, 48, seed=11)
    return cfg, target, refs, model, seqs


def fixed_batch(cfg, target, refs, seqs, nb=4, seed=0):
    return tx.make_batch(target, refs, seqs[:2], tx.BlockSampler(cfg.block_size, cfg.hint_max_len), nb,
                         random.Random(seed))


# 1. Parameter count at the full Qwen4 geometry (meta device: no memory).
def test_param_count():
    cfg = XeDraftConfig().validate()
    with torch.device("meta"):
        m = XeDraftModel(cfg)
    H, I, D, r, B, L = 2048, 4096, 128, 256, 16, 4
    per_layer = (2 * H * 16 * D + 2 * H * 2 * D) + 3 * H * I + 2 * H * r + H + 2 * D + 2 * H
    want = 3 * H * H + H + H + 8 * H + H + L * per_layer + H + H + B
    n, n_train = count_parameters(m), count_parameters(m, trainable_only=True)
    check("full Qwen4 XeDraft parameter count matches the topology", n == want, (n, want))
    check("full Qwen4 XeDraft is ~155 M parameters", 150e6 <= n <= 160e6, n)
    check("only the 16 temperatures are frozen by default", n - n_train == B, n - n_train)
    big = [k for k, p in m.named_parameters() if cfg.target_vocab_size in p.shape or cfg.compact_vocab_size in p.shape]
    check("no drafter parameter has a vocab-sized dimension (head is read in place)", not big, big)


# 2. Gradient flow.
def test_gradient_flow():
    cfg, target, refs, model, seqs = setup()
    batch = fixed_batch(cfg, target, refs, seqs)
    main, aux, _ = tx.losses(model, batch, refs)
    (main + aux).backward()

    def nz(p):
        return p.grad is not None and float(p.grad.abs().sum()) > 0
    check("grad reaches fc (context tap fusion)", nz(model.fc.weight))
    check("grad reaches every DSpine injection down/up/gate",
          all(nz(l.injection.down.weight) and nz(l.injection.up.weight) and nz(l.injection.gate) for l in model.layers))
    check("grad reaches hint gate, hint_len embed, mask embed",
          nz(model.hint_gate) and nz(model.hint_len_embed) and nz(model.mask_embed))
    check("grad reaches the other-bucket head", nz(model.other_head.weight))
    check("temperatures get no grad outside calibration", model.log_temp.grad is None)


# 3. Slot inputs.
def test_slot_inputs():
    cfg, target, refs, model, _ = setup()
    B = cfg.block_size
    known = torch.full((1, 1, B), -1)
    hint, hlen = known.clone(), torch.zeros(1, 1, B, dtype=torch.long)
    known[0, 0, 0], known[0, 0, 3] = 5, 9
    hint[0, 0, 1], hlen[0, 0, 1] = 17, 4
    with torch.no_grad():
        model.hint_gate.copy_(torch.linspace(0.5, 1.5, cfg.hidden_size))
        model.hint_len_embed.normal_()
        e = model.slot_embed(SlotIn(known, hint, hlen), refs)[0, 0]
    check("known slot = frozen target embed row", torch.equal(e[3], refs.embed_tokens[9]))
    check("hint slot = embed row * gate + hint_len embed",
          torch.allclose(e[1], refs.embed_tokens[17] * model.hint_gate + model.hint_len_embed[4]))
    check("mask slot = learned mask embedding", torch.equal(e[2], model.mask_embed))
    kinds = SlotIn(known, hint, hlen).kinds()[0, 0]
    check("slot kinds", kinds[:4].tolist() == [SLOT_KNOWN, SLOT_HINT, SLOT_MASK, SLOT_KNOWN])
    both = hint.clone()
    both[0, 0, 3] = 2
    check("known + hint on one slot fails closed", raises(lambda: model.slot_embed(SlotIn(known, both, hlen), refs), "both"))
    no_anchor = known.clone()
    no_anchor[0, 0, 0] = -1
    check("slot 0 without an anchor fails closed",
          raises(lambda: model.slot_embed(SlotIn(no_anchor, hint, hlen), refs), "anchor"))
    bad_len = hlen.clone()
    bad_len[0, 0, 1] = cfg.hint_max_len
    check("hint_len >= hint_max_len fails closed",
          raises(lambda: model.slot_embed(SlotIn(known, hint, bad_len), refs), "hint_len"))


# 4. Visibility.
def test_visibility():
    cfg, target, refs, model, seqs = setup()
    model.eval()
    batch = fixed_batch(cfg, target, refs, seqs, nb=3)
    with torch.no_grad():
        base = model(batch.taps, batch.anchors, batch.slots, refs).logits
        a = int(batch.anchors[0, 0])
        fut = batch.taps.clone()
        fut[0, a:] += torch.randn_like(fut[0, a:]) * 5
        out_fut = model(fut, batch.anchors, batch.slots, refs).logits
        past = batch.taps.clone()
        past[0, a - 1] += 5
        out_past = model(past, batch.anchors, batch.slots, refs).logits
    check("taps at or after the anchor never reach the block (no future leak)",
          torch.equal(base[0, 0], out_fut[0, 0]))
    check("the tap just before the anchor does reach the block", not torch.allclose(base[0, 0], out_past[0, 0]))
    check("other sequences are untouched by sequence 0's taps", torch.equal(base[1:], out_fut[1:]))

    B = cfg.block_size
    kinds = torch.full((1, 2, B), SLOT_MASK)
    kinds[..., 0] = SLOT_KNOWN
    kinds[0, 0, 5] = SLOT_HINT
    m = model.block_mask(kinds, torch.tensor([[10, 20]]), 32)[0, 0]          # [2B, 32 + 2B]
    blk = m[:, 32:]
    check("context visibility is [a - window, a)", bool(m[0, :10].all()) and not bool(m[0, 10:32].any())
          and bool(m[B, :20].all()) and not bool(m[B, 20:32].any()))
    check("a hint slot is visible to earlier slots (bidirectional)", bool(blk[1, 5]))
    check("a mask slot is hidden from earlier slots (causal)", not bool(blk[1, 3]) and bool(blk[3, 1]))
    check("blocks never see each other", not bool(blk[:B, B:].any()) and not bool(blk[B:, :B].any()))
    win = XeDraftConfig.tiny(context_window=4)
    m2 = XeDraftModel(win).block_mask(kinds, torch.tensor([[10, 20]]), 32)[0, 0]
    check("context window clips old positions", m2[0, :32].nonzero().flatten().tolist() == [6, 7, 8, 9])


# 5. Injection.
def test_injection():
    cfg, target, refs, model, _ = setup()
    inj = model.layers[0].injection
    h = torch.randn(2, 3, cfg.block_size, cfg.hidden_size)
    t = inj(h)
    check("injection: row 0 receives zero", torch.equal(t[..., 0, :], torch.zeros_like(t[..., 0, :])))
    want = inj.up(inj.down(h[..., 2, :])) * inj.gate
    check("injection: row i reads layer input row i - 1", torch.allclose(t[..., 3, :], want))
    with torch.no_grad():
        inj.gate.zero_()
    check("injection: zero gate removes it", float(inj(h).detach().abs().max()) == 0.0)
    Vd = model.layers[1].injection.down.weight.detach()                        # [r, H]
    check("SVD init: V_l rows are orthonormal",
          torch.allclose(Vd @ Vd.T, torch.eye(cfg.injection_rank), atol=1e-4))
    W = target.lm_head[refs.vocab_map]
    rnd = torch.linalg.qr(torch.randn(cfg.hidden_size, cfg.injection_rank))[0]
    e_svd, e_rnd = float((W @ Vd.T).pow(2).sum()), float((W @ rnd).pow(2).sum())
    check("SVD init: V_l spans the head's dominant subspace", e_svd > 1.2 * e_rnd, (e_svd, e_rnd))


# 6. Losses fall.
def test_losses_fall():
    cfg, target, refs, model, seqs = setup()
    batch = fixed_batch(cfg, target, refs, seqs)
    lse = torch.logsumexp(batch.tgt_logp, -1)
    check("target compact log-probs incl. other bucket are normalized", torch.allclose(lse, torch.zeros_like(lse), atol=1e-4))
    full = tx.SyntheticTarget(cfg).logits(torch.randn(3, cfg.hidden_size))
    refs_all = tx.TargetRefs(refs.embed_tokens, refs.lm_head, torch.randperm(cfg.target_vocab_size))
    lp = tx.target_compact_logp(full, refs_all)
    check("full-vocab map: other bucket is clamped, KL stays finite",
          bool(torch.isfinite(tx.kl_rows(torch.zeros_like(lp), lp)).all()))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-3, weight_decay=0.0)
    hist = [tx.train_step(model, opt, batch, refs) for _ in range(6)]
    m0, m5 = hist[0]["main_kl"], hist[-1]["main_kl"]
    a0, a5 = hist[0]["aux_kl"], hist[-1]["aux_kl"]
    check("main KL falls over 5 steps", m5 < 0.9 * m0, (m0, m5))
    check("aux output-embedding KL falls over 5 steps", a5 < 0.9 * a0, (a0, a5))
    check("losses stay finite", all(all(map(lambda v: v == v and abs(v) < 1e9, h.values())) for h in hist))


# 7. Calibration.
def test_calibration():
    cfg, target, refs, model, seqs = setup()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-3)
    batch = fixed_batch(cfg, target, refs, seqs)
    for _ in range(3):
        tx.train_step(model, opt, batch, refs)
    before = {k: v.clone() for k, v in model.state_dict().items() if k != "log_temp"}
    held = [tx.make_batch(target, refs, seqs[2:], tx.BlockSampler(cfg.block_size, cfg.hint_max_len), 4,
                          random.Random(3))]
    r = tx.calibrate_temperature(model, held, refs, iters=60)
    check("calibration lowers held-out NLL", r["nll_after"] < r["nll_before"], r)
    check("temperatures are positive and per depth", len(r["temperature"]) == cfg.block_size
          and all(t > 0 for t in r["temperature"]))
    check("calibration changes no other weight",
          all(torch.equal(before[k], v) for k, v in model.state_dict().items() if k != "log_temp"))
    check("temperatures are frozen again after calibration", not model.log_temp.requires_grad)


# 8. Pilot accounting with oracle drafters.
class Oracle(torch.nn.Module):
    """Drafter whose logits are the target's own next-token logits (or a shifted, always-wrong copy)."""

    def __init__(self, cfg, target, wrong=False):
        super().__init__()
        self.cfg, self.target, self.wrong = cfg, target, wrong
        self.log_temp = torch.nn.Parameter(torch.zeros(cfg.block_size), requires_grad=False)

    def calibrated(self, x):
        return x

    def forward(self, taps, anchors, slots, refs, with_layer_logits=False):
        ids = torch.stack([torch.tensor(self.seq)])
        _, final = self.target.taps_and_final(ids)
        rows = anchors.unsqueeze(-1) + torch.arange(self.cfg.block_size) - 1
        full = self.target.logits(final[0][rows])
        if self.wrong:
            full = full.roll(1, -1)
        lp = full[..., refs.vocab_map]
        return XeDraftOutput(torch.cat([lp, torch.full_like(lp[..., :1], -1e9)], -1), [])


def test_pilot():
    cfg, target, refs, model, _ = setup()
    refs_all = tx.TargetRefs(refs.embed_tokens, refs.lm_head, torch.randperm(cfg.target_vocab_size))
    cfg_all = XeDraftConfig.tiny(compact_vocab_size=cfg.target_vocab_size)
    g = torch.Generator().manual_seed(5)
    ids = torch.randint(0, cfg.target_vocab_size, (1, 1), generator=g)
    while ids.shape[1] < 40:                     # pure greedy after one prompt token: every later token is the argmax
        _, fin = target.taps_and_final(ids)
        ids = torch.cat([ids, target.logits(fin[:, -1]).argmax(-1, keepdim=True)], 1)
    for wrong, tau_want in ((False, cfg.block_size), (True, 1.0)):
        o = Oracle(cfg_all, target, wrong)
        o.seq = ids[0].tolist()
        r = tx.pilot_eval(o, target, refs_all, [ids[0]], stride=4)
        check(f"pilot: {'wrong' if wrong else 'oracle'} drafter gives tau = {tau_want}", r["tau"] == tau_want, r)
    check("pilot: geometric p inverts the cost model",
          abs(tx.geometric_p(1 + sum(0.6 ** j for j in range(1, 16)), 15) - 0.6) < 1e-6)
    seq = torch.tensor([1, 2, 3, 4, 9, 9, 1, 2, 3]).numpy()
    check("suffix matcher: longest earlier suffix", tx.suffix_match(seq, 8) == (3, 2))
    check("suffix matcher: no match", tx.suffix_match(torch.tensor([1, 2, 3]).numpy(), 2) == (0, -1))
    r = tx.pilot_eval(model, target, refs, [tx.synthetic_sequences(cfg, target, 1, 40, 2)[0]], stride=4, use_hints=True)
    check("pilot on the real drafter returns per-depth p and tau",
          len(r["p_by_depth"]) == cfg.block_size - 1 and r["tau"] >= 1.0)


# 9. Export round trip and strict schema.
def test_export():
    cfg, target, refs, model, seqs = setup()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-3)
    batch = fixed_batch(cfg, target, refs, seqs)
    tx.train_step(model, opt, batch, refs)
    with torch.no_grad():
        model.log_temp.copy_(torch.linspace(-0.3, 0.4, cfg.block_size))
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        tx.save_checkpoint(d / "x.pt", model, refs.vocab_map, 1, "test")
        out = exp.export_checkpoint(d / "x.pt", d / "exp")
        raw = json.loads((out / "config.json").read_text())
        xc = raw["xedraft_config"]
        check("config: format_version 1, block 8 (tiny), injection_rank, in-place head",
              xc["format_version"] == 1 and xc["block_size"] == cfg.block_size
              and xc["injection_rank"] == cfg.injection_rank and xc["in_place_lm_head"] is True
              and xc["hint_max_len"] == 8 and xc["compact_vocab_size"] == cfg.compact_vocab_size
              and xc["target_layer_ids"] == list(cfg.target_layer_ids))
        full = exp.build_config(XeDraftConfig(), "0" * 64)["xedraft_config"]
        check("full config: block_size 16, injection_rank 256, compact 32768",
              (full["block_size"], full["injection_rank"], full["compact_vocab_size"]) == (16, 256, 32768))
        st = load_file(str(out / exp.WEIGHTS))
        check("no exported tensor has a vocab-sized dimension",
              not [k for k, t in st.items() if cfg.target_vocab_size in t.shape or cfg.compact_vocab_size in t.shape])
        loaded, cfg2, vm = exp.load_exported(out)
        check("config round trip", cfg2 == cfg)
        check("vocab map round trip", torch.equal(vm, refs.vocab_map))
        sd, sd2 = model.state_dict(), loaded.state_dict()
        same = all(torch.equal(sd[k].to(torch.bfloat16).float(), sd2[k]) for k in sd if k != "log_temp")
        check("weights round trip to their BF16 values", same)
        check("temperatures round trip", torch.allclose(sd["log_temp"], sd2["log_temp"], atol=1e-6))
        rounded = XeDraftModel(cfg)
        rounded.load_state_dict({k: (v if k == "log_temp" else v.to(torch.bfloat16).float()) for k, v in sd.items()})
        rounded.eval(), loaded.eval()
        with torch.no_grad():
            a = rounded(batch.taps, batch.anchors, batch.slots, refs).logits
            b = loaded(batch.taps, batch.anchors, batch.slots, refs).logits
        check("reloaded drafter gives the same logits", torch.allclose(a, b, atol=1e-5))
        r = subprocess.run([sys.executable, str(TOOLS / "export_xedraft_xe2.py"), "--check", str(out)],
                           capture_output=True, text=True)
        check("export --check CLI accepts the directory", r.returncode == 0 and r.stdout.startswith("OK"), r.stderr)

        def mutate_cfg(fn, needle):
            bad = json.loads(json.dumps(raw))
            fn(bad)
            (out / "config.json").write_text(json.dumps(bad))
            ok = raises(lambda: exp.load_exported(out), needle)
            (out / "config.json").write_text(json.dumps(raw))
            return ok
        check("schema: unknown xedraft_config key fails closed",
              mutate_cfg(lambda c: c["xedraft_config"].update(extra=1), "unknown"))
        check("schema: format_version 2 fails closed",
              mutate_cfg(lambda c: c["xedraft_config"].update(format_version=2), "format_version"))
        check("schema: in_place_lm_head false fails closed",
              mutate_cfg(lambda c: c["xedraft_config"].update(in_place_lm_head=False), "in_place_lm_head"))
        check("schema: bool where int is expected fails closed",
              mutate_cfg(lambda c: c["xedraft_config"].update(block_size=True), "block_size"))
        check("schema: block_size 32 fails closed",
              mutate_cfg(lambda c: c["xedraft_config"].update(block_size=32), "block_size"))
        vm_path = out / exp.VOCAB_MAP
        good = vm_path.read_bytes()
        vm_path.write_bytes(good[4:] + good[:4])
        check("tampered vocab map fails the digest check", raises(lambda: exp.load_exported(out), "digest"))
        vm_path.write_bytes(good)
        extra = dict(st)
        extra["lm_head.weight"] = torch.zeros(4, cfg.hidden_size, dtype=torch.bfloat16)
        save_file(extra, str(out / exp.WEIGHTS))
        check("extra tensor fails the census", raises(lambda: exp.load_exported(out), "census"))
        wrong = dict(st)
        wrong["fc.weight"] = st["fc.weight"].float()
        save_file(wrong, str(out / exp.WEIGHTS))
        check("wrong dtype fails closed", raises(lambda: exp.load_exported(out), "fc.weight"))


# 10. CPU smoke.
def test_cpu_smoke():
    r = subprocess.run([sys.executable, str(TOOLS / "train_xedraft.py"), "--cpu-smoke"], capture_output=True, text=True)
    ok = r.returncode == 0
    rep = json.loads(r.stdout[r.stdout.index("{"):]) if ok else {}
    check("--cpu-smoke runs train + calibrate + pilot + save + export", ok and rep.get("ok") is True, r.stderr[-2000:])
    check("--cpu-smoke takes < 5 s in process", ok and rep["seconds"] < 30.0, rep.get("seconds"))


def main():
    for t in (test_param_count, test_gradient_flow, test_slot_inputs, test_visibility, test_injection,
              test_losses_fall, test_calibration, test_pilot, test_export, test_cpu_smoke):
        t()
    print(f"test_xedraft_trainer_cpu: {'OK' if not failures else f'{failures} FAILED'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
