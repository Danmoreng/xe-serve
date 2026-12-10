#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""CPU-only checks for the Full-H GPTQ mode of tools/quantize_gemma4_12b_xebit4.py (no GPU, no model files).

  python3 tests/test_gemma4_gptq_cpu.py

Needs torch, safetensors and numpy. Builds a tiny synthetic chat checkpoint plus a calibration bundle with
correlated activations, and checks:
  1. compute_cholesky_u: U^T U == (H + damp)^-1 on SPD matrices; dead columns are reported, not NaN.
  2. Damp ladder 0.05 -> 0.10 -> 0.35: rank-deficient H recovers on the first rung, an indefinite H on a later
     rung, and a hopeless H returns None (the module then falls back to RTN, recorded as cholesky_exhausted).
  3. GPTQ reduces ||W X^T - Q(W) X^T||_F against RTN on correlated activations (solver level and end to end).
  4. The masked-Hessian law: rows before eval_start_pos never reach H (garbage there changes nothing).
  5. Fail-closed calibration rules: chat checkpoint without --chat-template, mid-row <bos>, missing rows,
     eval_start_pos >= seq_len / 2, --gptq without --calib-dir.
  6. Manifest v2 (manifest_schema, algorithm, parity_arm, gptq_counts, recipe_id) and recipe_id determinism;
     RTN output keeps the v1 manifest.
  7. The 1.0001 fallback: a GPTQ solve that loses on Hessian loss is replaced by RTN, and an artifact where GPTQ
     won nowhere is refused.

What this does not prove: numerics of a real Gemma-4 checkpoint, engine-side activation capture, or quality.
"""
import contextlib
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

REPO = Path(__file__).resolve().parent.parent
TOOL = REPO / "tools" / "quantize_gemma4_12b_xebit4.py"
sys.path.insert(0, str(TOOL.parent))
import quantize_gemma4_12b_xebit4 as tool  # noqa: E402

failures = 0
H, I = 256, 256  # hidden and intermediate size (both multiples of the 128 Hadamard block)
N_ROWS, SEQ, ESP, BOS = 8, 64, 5, 2


def check(name, ok, detail=""):
    global failures
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{(' ' + str(detail)) if detail and not ok else ''}")
    failures += 0 if ok else 1


def run(*args):
    return subprocess.run([sys.executable, str(TOOL), *map(str, args)], capture_output=True, text=True)


SHAPES = {"self_attn.q_proj": (H, H), "self_attn.k_proj": (128, H), "self_attn.v_proj": (128, H),
          "self_attn.o_proj": (H, H), "mlp.gate_proj": (I, H), "mlp.up_proj": (I, H), "mlp.down_proj": (H, I)}
TAP_OF = {"self_attn.q_proj": "attn_in", "self_attn.k_proj": "attn_in", "self_attn.v_proj": "attn_in",
          "self_attn.o_proj": "attn_out", "mlp.gate_proj": "mlp_in", "mlp.up_proj": "mlp_in", "mlp.down_proj": "mlp_down_in"}


def make_checkpoint(d: Path, layers=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    tensors = {"model.language_model.embed_tokens.weight": torch.randn(64, H, generator=g).bfloat16()}
    for layer in range(layers):
        for proj, shape in SHAPES.items():
            tensors[f"model.language_model.layers.{layer}.{proj}.weight"] = (torch.randn(*shape, generator=g) * 0.05).bfloat16()
        tensors[f"model.language_model.layers.{layer}.input_layernorm.weight"] = torch.ones(H).bfloat16()
    d.mkdir(parents=True)
    save_file(tensors, str(d / "model.safetensors"))
    (d / "config.json").write_text(json.dumps({"model_type": "gemma4", "text_config": {"bos_token_id": BOS}}))
    (d / "chat_template.jinja").write_text("{{ bos_token }}<start_of_turn>user\n")
    return tensors


def correlated(n, k, g, rank=24):
    """Rows with strong cross-column correlation: a low-rank mix plus small noise and a few outlier columns."""
    mix = torch.randn(rank, k, generator=g)
    x = torch.randn(n, rank, generator=g) @ mix + 0.05 * torch.randn(n, k, generator=g)
    x[:, :4] *= 8.0
    return x


def make_bundle(d: Path, layers=2, seed=1, esp=ESP, ids=None, garbage_prefix=True, drop_row=None, chat=True):
    g = torch.Generator().manual_seed(seed)
    d.mkdir(parents=True)
    if ids is None:
        ids = np.random.RandomState(seed).randint(3, 60, size=(N_ROWS, SEQ)).astype(np.int64)
        ids[:, 0] = BOS
    np.save(d / "input_ids.npy", ids)
    meta = {"schema": 1, "capture_source": "torch", "chat_template": chat, "eval_start_pos": esp,
            "seq_len": SEQ, "rows": N_ROWS, "template_sha256": "t" * 64, "tokenizer_sha256": "k" * 64}
    (d / "calibration.json").write_text(json.dumps(meta))
    acts = {}
    for layer in range(layers):
        for tap, k in (("attn_in", H), ("attn_out", H), ("mlp_in", H), ("mlp_down_in", I)):
            x = correlated(N_ROWS * SEQ, k, g).reshape(N_ROWS, SEQ, k)
            if garbage_prefix:  # template rows: huge values that must be masked out of H
                x[:, :esp] = 1e3 * torch.randn(N_ROWS, esp, k, generator=g)
            acts[(layer, tap)] = x
            rows = [r for r in range(N_ROWS) if r != drop_row]
            for c, chunk in enumerate((rows[:5], rows[5:])):
                idx = torch.tensor(chunk, dtype=torch.int64)
                save_file({"x": x[idx].bfloat16().contiguous(), "rows": idx},
                          str(d / f"layer_{layer:03d}.{tap}.{c:04d}.safetensors"))
    return acts


def masked_x(acts, layer, tap, esp=ESP):
    return acts[(layer, tap)][:, esp:].bfloat16().float().reshape(-1, acts[(layer, tap)].shape[-1])


def unpack(t, prefix):
    q_pack, u_pack, d_row = t[prefix + ".q_pack"], t[prefix + ".u_pack"], t[prefix + ".d_row"]
    words = q_pack.numpy().view(np.uint32).T
    n = words.shape[0]
    by = np.stack([(words >> s) & 0xFF for s in (0, 8, 16, 24)], axis=-1)
    q = np.concatenate([by & 0xF, by >> 4], axis=-1).astype(np.int32).reshape(n, -1) - 8
    uw = u_pack.numpy().view(np.uint16).T
    u = np.stack([(uw >> s) & 0xF for s in (0, 4, 8, 12)], axis=-1).astype(np.int32).reshape(n, -1) + 1
    return torch.from_numpy(q * np.repeat(u, tool.GROUP_SIZE, axis=1) * d_row.numpy()[:, None]).float()


def read_output(d):
    index = json.loads((d / "model.safetensors.index.json").read_text())
    out = {}
    for shard in sorted(set(index["weight_map"].values())):
        out.update(load_file(str(d / shard)))
    return out


def output_error(out, src, acts, layer, proj):
    """||W X^T - Q(W) X^T||_F in the original basis, from an independent unpack of the written packs."""
    k = SHAPES[proj][1]
    signs = tool.signs_for_k(k)
    w_rot = tool.rotate_had(src[f"model.language_model.layers.{layer}.{proj}.weight"].float(), signs)
    q_rot = unpack(out, f"model.language_model.layers.{layer}.{proj}")
    x_rot = tool.rotate_had(masked_x(acts, layer, TAP_OF[proj]), signs)
    return float(((w_rot - q_rot) @ x_rot.T).norm())


def test_cholesky_and_ladder():
    g = torch.Generator().manual_seed(7)
    for k in (64, 128):
        a = torch.randn(4 * k, k, generator=g, dtype=torch.float64)
        h = a.T @ a
        u, dead, damp = tool.compute_cholesky_u(h)
        mean = float(torch.diagonal(h).mean())
        ref = torch.linalg.inv(h + damp * mean * torch.eye(k, dtype=torch.float64))
        rel = float(((u.double().T @ u.double()) - ref).abs().max() / ref.abs().max())
        check(f"T-GQ1 U^T U == (H + damp)^-1 on SPD K={k} (rel {rel:.1e})", rel < 1e-5 and damp == 0.05 and not dead.any())
    h = torch.randn(256, 64, generator=g, dtype=torch.float64)
    h = h.T @ h
    h[5, :] = 0.0
    h[:, 5] = 0.0
    u, dead, damp = tool.compute_cholesky_u(h)
    check("T-GQ1 a dead column is reported, U stays finite", u is not None and bool(dead[5]) and int(dead.sum()) == 1
          and bool(torch.isfinite(u).all()))
    x = torch.randn(16, 64, generator=g, dtype=torch.float64)  # rank 16 < 64: singular H
    u, _, damp = tool.compute_cholesky_u(x.T @ x)
    check("damp ladder: rank-deficient H recovers on the first rung (0.05)", u is not None and damp == 0.05)
    q, _ = torch.linalg.qr(torch.randn(64, 64, generator=g, dtype=torch.float64))
    for lam_min, want in ((-0.2, 0.35), (-0.07, 0.10), (-0.6, None)):
        eig = torch.ones(64, dtype=torch.float64)
        eig[0] = lam_min  # mean(diag H) == mean(eig) ~= 1, so rung r succeeds iff lam_min + r > 0
        u, _, damp = tool.compute_cholesky_u(q @ torch.diag(eig) @ q.T)
        check(f"damp ladder: indefinite H (min eig {lam_min}) -> damp {want}", damp == want and ((u is None) == (want is None)))


def test_solver_beats_rtn():
    g = torch.Generator().manual_seed(11)
    k = 256
    w = torch.randn(192, k, generator=g) * 0.05
    x = correlated(4096, k, g)
    signs = tool.signs_for_k(k)
    w_rot, x_rot = tool.rotate_had(w, signs), tool.rotate_had(x, signs)
    h = (x_rot.T @ x_rot).double()
    d, q, uu = tool.rtn_g16_solve_4bit(w_rot)
    rec_r = ((q.float() - 8).reshape(192, -1, 16) * (uu.float() + 1).unsqueeze(-1)).reshape(192, k) * d[:, None]
    u, dead, _ = tool.compute_cholesky_u(h)
    _, _, rg = tool.gptq_g16_solve_stacked(w_rot[None], u[None], dead[None], [d[None]], (4,))
    lr, lg = tool.hessian_loss(w_rot, rec_r, h), tool.hessian_loss(w_rot, rg[0][0], h)
    fr, fg = float(((w_rot - rec_r) @ x_rot.T).norm()), float(((w_rot - rg[0][0]) @ x_rot.T).norm())
    check(f"T-GQ2 GPTQ Hessian loss <= 0.95 x RTN on correlated activations ({lg / lr:.3f})", lg <= 0.95 * lr)
    check(f"T-GQ2 ||WX - Q(W)X||_F: GPTQ {fg:.4f} < RTN {fr:.4f}", fg < fr)
    check("hessian_loss == ||(W - Q) X^T||_F^2", abs(lr - fr ** 2) <= 1e-3 * lr)


def test_masking(tmp: Path):
    acts = make_bundle(tmp / "mask", layers=1)
    make_checkpoint(tmp / "mask_src", layers=1)
    calib = tool.Calibration(tmp / "mask", tmp / "mask_src", True, 3)
    signs = {}
    h, hashes = calib.hessian(0, "attn_in", lambda k: signs.setdefault(k, tool.signs_for_k(k)), torch.device("cpu"))
    xr = tool.rotate_had(masked_x(acts, 0, "attn_in"), tool.signs_for_k(H)).double()
    want = xr.T @ xr
    rel = float((h - want).abs().max() / want.abs().max())
    check(f"masked H == sum over rows of X[eval_start_pos:]^T X[eval_start_pos:] (rel {rel:.1e})", rel < 1e-6)
    x_all = tool.rotate_had(acts[(0, "attn_in")].bfloat16().float().reshape(-1, H), tool.signs_for_k(H)).double()
    check("the 1e3 garbage in template rows [0, eval_start_pos) never reaches H",
          float((x_all.T @ x_all).abs().max()) > 100 * float(h.abs().max()))
    check("tile sha256 is recorded per file", len(hashes) == 2 and all(len(v) == 64 for v in hashes.values()))


def test_end_to_end(tmp: Path):
    src = tmp / "src"
    weights = make_checkpoint(src)
    acts = make_bundle(tmp / "calib")
    dst_g, dst_g2, dst_r = tmp / "gptq", tmp / "gptq2", tmp / "rtn"
    r = run("--src", src, "--dst", dst_g, "--device", "cpu", "--gptq", "--calib-dir", tmp / "calib", "--chat-template")
    check("--gptq --chat-template converts", r.returncode == 0, r.stderr[-800:])
    if r.returncode:
        return
    r2 = run("--src", src, "--dst", dst_g2, "--device", "cpu", "--gptq", "--calib-dir", tmp / "calib", "--chat-template")
    rr = run("--src", src, "--dst", dst_r, "--device", "cpu")
    check("second GPTQ run and RTN run convert", r2.returncode == 0 and rr.returncode == 0, r2.stderr[-400:] + rr.stderr[-400:])
    qg = json.loads((dst_g / "quantization_config.json").read_text())
    qr = json.loads((dst_r / "quantization_config.json").read_text())
    want = {"manifest_schema": 2, "algorithm": "gptq_full_h_uncentered", "algorithm_version": 1,
            "capture_source": "torch", "parity_arm": {"dense": "w4a16_decode+w4a8_prefill", "experts": "none"},
            "publishable": False, "quant_method": "hf_int4_g16", "had_block": 128, "group_size": 16}
    check("manifest v2 fields", all(qg.get(k) == v for k, v in want.items()), {k: qg.get(k) for k in want})
    cal = qg["calibration"]
    check("manifest records the calibration law", cal["chat_template"] is True and cal["eval_start_pos"] == ESP
          and cal["rows"] == N_ROWS and cal["seq_len"] == SEQ and len(cal["corpus_sha256"]) == 64
          and len(cal["capture_sha256"]) == 64 and cal["blocked_x"] is True)
    check("gptq_counts per class sum to the converted modules",
          sum(qg["gptq_counts"].values()) > 0 and qg["module_counts"] == {c: 2 for c in tool.DAMP_BY_PROJ}
          and all(qg["gptq_counts"][c] <= 2 for c in tool.DAMP_BY_PROJ))
    check("recipe_id is the sha256 of the recorded recipe", qg["recipe_id"] == tool.recipe_id(qg_recipe(qg)))
    same = (dst_g / "quantization_config.json").read_bytes() == (dst_g2 / "quantization_config.json").read_bytes()
    shards_same = all((dst_g / f).read_bytes() == (dst_g2 / f).read_bytes()
                      for f in json.loads((dst_g / "model.safetensors.index.json").read_text())["weight_map"].values())
    check("recipe_id, manifest and shards are deterministic across runs", same and shards_same)
    check("RTN output keeps the v1 manifest (no v2 keys)",
          not ({"manifest_schema", "algorithm", "recipe_id", "parity_arm"} & set(qr))
          and "gptq_recipe_id" not in json.loads((dst_r / "conversion.json").read_text())["identity"])
    check("GPTQ conversion identity carries the recipe id",
          json.loads((dst_g / "conversion.json").read_text())["identity"]["gptq_recipe_id"] == qg["recipe_id"])

    out_g, out_r = read_output(dst_g), read_output(dst_r)
    modules = {}
    for entry in json.loads((dst_g / "conversion.json").read_text())["shards"].values():
        modules.update(entry["modules"])
    tot_g = tot_r = 0.0
    strict = True
    for layer in range(2):
        for proj in SHAPES:
            eg = output_error(out_g, weights, acts, layer, proj)
            er = output_error(out_r, weights, acts, layer, proj)
            tot_g, tot_r = tot_g + eg ** 2, tot_r + er ** 2
            mode = modules[f"model.language_model.layers.{layer}.{proj}.weight"]["mode"]
            strict &= (eg < er) if mode == "gptq" else (eg == er)
    check("every GPTQ module strictly reduces ||W X - Q(W) X||_F vs RTN; RTN-fallback modules equal RTN", strict)
    check(f"total ||W X - Q(W) X||_F^2: GPTQ {tot_g:.3f} < RTN {tot_r:.3f}", tot_g < tot_r)

    # A different eval_start_pos is a different recipe.
    make_bundle(tmp / "calib_esp7", esp=7)
    dst_e = tmp / "gptq_esp7"
    re_ = run("--src", src, "--dst", dst_e, "--device", "cpu", "--gptq", "--calib-dir", tmp / "calib_esp7", "--chat-template")
    check("changing eval_start_pos changes recipe_id", re_.returncode == 0 and
          json.loads((dst_e / "quantization_config.json").read_text())["recipe_id"] != qg["recipe_id"], re_.stderr[-400:])


def qg_recipe(qg):
    cal = {k: v for k, v in qg["calibration"].items() if k != "capture_sha256"}
    return {"algorithm": qg["algorithm"], "algorithm_version": qg["algorithm_version"], "bits": 4,
            "group_size": qg["group_size"], "had_block": qg["had_block"], "had_seed": qg["had_seed"],
            "damp_by_proj": qg["damp_by_proj"], "damp_ladder": qg["damp_ladder"],
            "fallback_tolerance": qg["fallback_tolerance"], "parity_arm": qg["parity_arm"],
            "capture_source": qg["capture_source"], "calibration": cal}


def test_fail_closed(tmp: Path):
    src = tmp / "fc_src"
    make_checkpoint(src, layers=1)
    make_bundle(tmp / "fc_ok", layers=1)

    def refused(name, args, needle):
        dst = tmp / ("dst_" + name.replace(" ", "_"))
        r = run("--src", src, "--dst", dst, "--device", "cpu", *args)
        check(f"refused: {name}", r.returncode != 0 and needle in r.stderr and not dst.exists(), r.stderr[-300:])

    refused("chat checkpoint without --chat-template", ["--gptq", "--calib-dir", tmp / "fc_ok"], "--chat-template")
    refused("--gptq without --calib-dir", ["--gptq"], "--calib-dir")
    refused("--chat-template without --gptq", ["--chat-template"], "--gptq")
    ids = np.random.RandomState(3).randint(3, 60, size=(N_ROWS, SEQ)).astype(np.int64)
    ids[:, 0] = BOS
    ids[2, 30] = BOS
    make_bundle(tmp / "fc_bos", layers=1, ids=ids)
    refused("mid-row <bos>", ["--gptq", "--calib-dir", tmp / "fc_bos", "--chat-template"], "mid-row <bos>")
    make_bundle(tmp / "fc_esp", layers=1, esp=SEQ // 2)
    refused("eval_start_pos >= seq_len / 2", ["--gptq", "--calib-dir", tmp / "fc_esp", "--chat-template"], "eval_start_pos")
    make_bundle(tmp / "fc_rows", layers=1, drop_row=6)
    refused("a calibration row without a tile", ["--gptq", "--calib-dir", tmp / "fc_rows", "--chat-template"], "have no tile")
    make_bundle(tmp / "fc_nochat", layers=1, chat=False)
    refused("bundle not built with the chat template", ["--gptq", "--calib-dir", tmp / "fc_nochat", "--chat-template"],
            "not built with the chat template")


def test_fallback(tmp: Path):
    """A GPTQ solve that loses on Hessian loss must be replaced by RTN; GPTQ winning nowhere refuses the artifact."""
    src = tmp / "fb_src"
    make_checkpoint(src, layers=1)
    make_bundle(tmp / "fb_calib", layers=1)
    real = tool.gptq_g16_solve_stacked

    def losing(w_rot, u, dead, d_list, bits, bs=128):
        q, uu, rec = real(w_rot, u, dead, d_list, bits, bs)
        return q, uu, [r * 1.5 for r in rec]  # 50% off: strictly worse than RTN on the Hessian loss

    tool.gptq_g16_solve_stacked = losing
    argv = sys.argv
    sys.argv = ["x", "--src", str(src), "--dst", str(tmp / "fb_dst"), "--device", "cpu", "--gptq",
                "--calib-dir", str(tmp / "fb_calib"), "--chat-template"]
    err = io.StringIO()
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            tool.main()
        msg = "no SystemExit"
    except SystemExit as e:
        msg = str(e)
    finally:
        tool.gptq_g16_solve_stacked = real
        sys.argv = argv
    check("T-GQ4 GPTQ losing everywhere -> every module RTN, artifact refused as GPTQ", "beat RTN on no module" in msg, msg)
    manifest = json.loads((tmp / ".fb_dst.partial" / "conversion.json").read_text())
    reasons = {m["reason"] for e in manifest["shards"].values() for m in e["modules"].values()}
    check("T-GQ4 each fallback is recorded as gptq_loss_worse", reasons == {"gptq_loss_worse"}, reasons)


def main():
    test_cholesky_and_ladder()
    test_solver_beats_rtn()
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        test_masking(tmp)
        test_end_to_end(tmp)
        test_fail_closed(tmp)
        test_fallback(tmp)
    print("ALL PASS" if failures == 0 else f"{failures} FAILURE(S)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
