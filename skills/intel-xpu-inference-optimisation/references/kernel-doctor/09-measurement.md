# 09 Measurement (noise, profilers, and hidden invalidators)

**You see:** timing swings > 5% between identical runs, isolated microbench wins vanishing end to end, or profiler numbers disagreeing with production wall-clock.

**Why:** consecutive identical runs of one kernel on an idle Arc Pro B70 differed by **43%** (`123.0, 113.7, 85.9 us`; v2 runner 18%; tree vs controlled rebench differed by 2.8x on identical code). Boost clocks, thermals, background load, caches, and profiler overhead are larger than most kernel gains.

## Mandatory timing protocol

1. **Correctness first (`08-wrong-output.md`).** A broken kernel is often fast.
2. **Interleave 6 balanced blocks:** `AB, BA, AB, BA, AB, BA` on identical inputs, fixed power cap, quiet GPU.
3. **Run a fixed canary kernel in every block.** Reject the session if canary drift exceeds 5%.
4. **Isolate the GPU:** stop serving, training, and display compositors on the measured card (running a display server on the inference B70 cut `xe-serve` v0.7.1 decode from 107.8 to 75.5 tok/s).
5. **Pin by PCI BDF and verify physically:** `ZE_AFFINITY_MASK` behaves inconsistently between PyTorch XPU and OpenCL harnesses (`mask=1` with `--device 1` threw out-of-range; `mask=1` with `--device 0` hit contended GPU 0 in a lab test).
6. **Record full shape:** engine, version, SKU, harness version, L2 flush policy, exact tensor shape, replay mode, and metric type (`DRAM counter` vs `modeled unique bytes / us`).
7. **Finish end to end:** isolated wins vanish live (`DNR-030`: `XPU_GU_WIDE64` lost -1.07% to -1.94% across all 8 TensorFold live cells; other GEMM picks lost up to -6.1%).

## Four silent measurement invalidators

- **GPU timestamp profilers disable replay:** `XE_SERVE_TS_PROFILE=1` turns off graph replay and deferral (`xe-serve` v0.11.0 on 2x B70: production decode 6.29 ms vs 6.65 ms profiled GPU span alone). Use `XE_SERVE_HOST_PROFILE=1` to see host/record stalls with replay ON.
- **Shared compile cache hides A/B arms (`DNR-050`):** vLLM XPU 0.31 `torch.compile` omitted plugin env from its cache key, so arm B replayed arm A to 5 decimals. Always use a separate `VLLM_CACHE_ROOT` per arm.
- **Cross-boot forward variation (`DNR-053`, `DNR-054`):** on vLLM XPU 0.31 hybrid Qwen3.8-27B, two identical BF16-KV boots differed (`0.11%` PPL spread at uncached positions). Never attribute `< 0.2%` served PPL deltas from one boot per arm to a KV format.
- **Raw counters mislead search:** summarize metrics into ONE named bottleneck sentence before editing (published KernelPro ablation: interpreted probes 4.00x vs raw counters 1.77x).
