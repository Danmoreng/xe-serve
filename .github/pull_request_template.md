## Summary

<!-- What does this PR change, or what native hardware benchmark results does it add? -->

## Type of Change
- [ ] Bug fix / runtime improvement
- [ ] Kernel / performance optimization
- [ ] Native hardware benchmark report (B570 / B580 / Pro B50 / Pro B60 / Pro B65 / multi-GPU)
- [ ] Documentation / setup guide

## Hardware & Measurement Shape (if reporting benchmarks or perf changes)
- **GPU(s):** (e.g. `1x Intel Arc B580 12 GB`, PCIe link width/gen)
- **Host RAM & Storage:** (e.g. `16 GB RAM + PCIe 4.0 NVMe`)
- **Model & Quant:** (e.g. `Qwen4-35B-A3B-XeBit4.3`, `Gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ`)
- **Context Depths Tested:** (include multiple depths, e.g. `0K / 2K / 8K / 32K`, prefix cache off)
- **Exact Command:**

```bash
# paste exact command here
```

## Verification Checklist
- [ ] `python3 tests/audit_static.py` passes
- [ ] Output parity checked (`ndiff = 0` vs reference/resident where applicable)
- [ ] Any modified OpenCL kernels compile with `0 B` register spill on both `bmg_g21` and `bmg_g31`
- [ ] No private host paths, credentials, or fabricated/extrapolated native speeds included
