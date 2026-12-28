<!--
  Tick the boxes that apply ([x]) and delete the lines that do not. A bot labels the PR with its CI
  state and posts one sticky status comment. First-time contributors' CI runs wait for maintainer
  approval (`ci: approval needed`) — nothing is wrong with your PR while that label is on.
-->

## Summary

<!-- What does this PR change, and why? Link the issue if there is one. -->

## Type of Change
- [ ] Bug fix / runtime improvement
- [ ] Kernel / performance optimization
- [ ] Native hardware benchmark report (B570 / B580 / Pro B50 / Pro B60 / Pro B65 / multi-GPU)
- [ ] Documentation / CI / tooling

## Risk
- **Door:** `two-way` (`git revert`) | `one-way` (wire format, schema, storage, released pack, flag default, deleted symbol)
- **Tier:** `low` (docs/tests) | `medium` (scoped `src/`/`tools/`) | `high` (kernels, quantization, KV/cache, multi-GPU, serving/security, CI)

## Testing
<!-- Paste the exact command and output. Name any skipped check with the reason. -->

```bash
./scripts/check-pr.sh
```

## Long-Context Lossless Parity (`ndiff = 0`)
<!--
  MANDATORY for every PR touching src/ or kernels/ (inference-affecting changes).
  Short 64-token greedy prompts miss split-KV, sparse-indexer, tile-boundary, and long-horizon drift.
  Run the depth ladder and paste the receipt summary below (or explain `N/A:` if this change cannot affect inference logits/tokens).
-->

```bash
python3 tests/xe_exact_parity_harness.py --family <fam> --model <dir> \
  --long-context --context-depths 8192,32768,65536,131072 \
  --axes spec_vs_serial,graph_vs_eager,batch_vs_solo --thinking both
```

- **Depths verified:** (e.g. `8K / 32K / 64K / 128K`, `ndiff = 0`, greedy + real `T>0` sampled, thinking OFF & ON)
- **Receipt / result:** (paste `parity_receipt.md` summary table, or `N/A: <reason>`)

## Hardware & Measurement Shape (if reporting benchmarks or perf changes)
- **GPU(s):** (e.g. `1x Intel Arc Pro B70 32 GB`, PCIe link width/gen; label `--vram-cap` as `VRAM-cap sim on B70`)
- **Model, Quant & KV:** (e.g. `Qwen4-35B-A3B-EXL3-4.17`, `--kv-quant int8`)
- **Context Curve & Sampling:** (`4K -> 256K+`, real model-card sampling `T>0`, `n>=3` median; `--greedy` is for `ndiff = 0` only)

## How to revert
<!-- One command or flag rollback, e.g. `git revert <sha>` (plus any `XE_*` rollback env if applicable). -->

## Verification Checklist
- [ ] `./scripts/check-pr.sh` passes locally (or `./scripts/check-pr.sh --fast` for docs-only PRs)
- [ ] New or changed tests are added and registered in `tests/cpu_suites.py`
- [ ] `CHANGELOG.md` has a line under `## [Unreleased]` (not needed for docs-only PRs)
- [ ] Long-context `ndiff = 0` receipt pasted above (or `N/A:` justified for non-inference changes)
- [ ] Modified OpenCL kernels compile with `0 B` register spill on both `bmg_g21` and `bmg_g31` under the pinned release `ocloc`
- [ ] No private host paths, credentials, AI attribution, or fabricated/greedy headline speeds
