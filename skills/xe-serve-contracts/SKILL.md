---
name: xe-serve-contracts
description: Non-negotiable xe-serve engineering contracts for kernel, runtime, speculative-decoding, privacy, and release changes. Use before writing or reviewing any xe-serve patch, especially OpenCL kernels, quantization loaders, tensor-parallel collectives, command-list replay, or release notes.
---

# xe-serve contracts

`xe-serve` is a native C++20 / Level-Zero inference binary. Python tools exist for conversion and verification, but the serving path has no Python or PyTorch runtime dependency. The design center is **fail closed, measure first, and preserve exact output**.

## Philosophy

1. **Fail closed.** Reject unknown checkpoint formats, unsupported geometry, mismatched tensor counts, missing kernels, unsupported flags, and inconsistent loop depths with explicit errors. Never infer a quantization format from a filename or tensor shape.
2. **Own the ABI.** OpenCL signatures, C++ launch argument counts, kernel-module contents, and kernel-count tuples are one contract. Change them together.
3. **Exactness before speed.** A faster kernel that changes reduction order or one output bit is not a valid speculative-decoding optimization.
4. **Public by default.** Commits and docs carry no private hostnames, local mount paths, LAN addresses, credentials, or tool/agent attribution.

## Hard contracts

### 1. Zero-spill kernel gate

Every dispatched OpenCL kernel must compile with **0 bytes of spill on both `bmg_g21` and `bmg_g31`**:

```bash
./kernels/build_all.sh
```

The script builds the 256-GRF module and the `_decode128` 128-GRF module where applicable. When adding or renaming a kernel:

- update the module's expected kernel count in `kernels/build_all.sh`;
- add its prefix to the `_decode128` dispatched-prefix tuple when decode can dispatch it;
- keep `install.sh` `KERNEL_STEMS` aligned (covered by `tests/test_kernel_manifest.py`);
- never hide a spill by removing a kernel from the dispatched filter.

### 2. DMA lifetime safety

`L0Runtime::h2d()` can be asynchronous. Never return, free, resize, or overwrite a host vector or staging buffer after `h2d()` until the owning queue has synchronized (`l0_.sync()`, or the explicit copy-queue/event contract used by that path). Static gate 6 catches the common local-vector pattern; it is not a substitute for reasoning about events and deferred command lists.

### 3. Bit-exact differential verification

For kernel changes, prove equality against the exact pre-change kernel or a fixed reference implementation:

- multiple seeds and input distributions;
- NaN, Inf, signed zero, subnormal, and large-magnitude cases when the kernel can observe them;
- aligned and non-aligned edge shapes, tails, odd work-group counts, `M` boundaries, and context-depth boundaries;
- exact output bytes or token IDs, not only loose floating-point tolerances, unless the change is explicitly declared approximate;
- unchanged kernel signature, attributes, subgroup size, and reduction order unless the PR intentionally changes the ABI and updates every caller.

**Declared-lossy formats (ManifoldKV, INT4/INT8 KV, W4).** Bit equality against the old kernel is the wrong gate here: a new kernel can match the old one and both can be wrong, or a correct kernel can differ from an old buggy one. Use two gates instead:

1. **Accuracy of the format:** KL divergence and `rel_l2` against the BF16 path on several prompts, with a budget declared before the run.
2. **Correctness of the kernel for that format:** `ndiff = 0` against a CPU/FP32 reference of the same format (same codebooks, packing and rotation; `tests/test_manifold_kv_cpu.cpp` holds the ManifoldKV reference pieces). Compare the unpacked rows exactly; compare attention output within a tolerance declared in the PR, and keep the reduction order fixed.

0 spills proves neither gate (see `skills/intel-xpu-inference-optimisation/references/kernel-doctor/08-wrong-output.md`, "Mixed-width casts of one pointer").

Do not smuggle fast-math behavior into a correctness-preserving kernel: no new fast-math pragma, relaxed division/sqrt, unsafe reassociation, or precision switch outside an explicitly declared approximate arm. Existing per-module flags in `kernels/build_all.sh` are part of the ABI; changing them is a kernel change.

### 4. Speculative greedy parity

Greedy speculative decoding must emit the same token IDs as serial greedy decoding (`ndiff = 0`) for:

- `--mtp-k` / native MTP;
- `--dflash` / DFlash-2, including chained and adaptive-K operation;
- `--dspark`;
- `--suffix-draft` prompt lookup.

The verification batch size must not change a row's arithmetic: no `M`-dependent split-K order, batch-wide activation scale, or precision switch inside the verify range. `XE_G4DF_BATCH_VERIFY=1` for Gemma-4 dense is an explicit opt-in outside this guarantee and must never become the default parity path.

### 5. Static audit gates

Run before every commit:

```bash
python3 tests/audit_static.py
python3 tests/test_kernel_manifest.py
```

`tests/audit_static.py` currently enforces eight gates:

1. OpenCL macro self-shadowing after preprocessing;
2. OpenCL kernel ↔ C++ launch ABI argument counts;
3. C++ `-Wall -Wextra -Wuninitialized` syntax/warning cleanliness;
4. `install.sh` Bash syntax;
5. public hygiene/privacy scan;
6. async `h2d(.data())` host-vector lifetimes;
7. Docker build context, kernel-file count, and version parity;
8. every `tests/test_*.cpp` / `test_*.py` is listed in `tests/cpu_suites.py` (run by CI) or excluded there with a reason;
9. SPDX license header on every tracked source file under `src/`, `kernels/`, `tests/` and `tools/` (`python3 tests/add_spdx_headers.py` adds missing ones).

### 6. Release hygiene

- Update `CHANGELOG.md` for every user-visible change.
- Put hardware, model, quantization, context, concurrency, sample count, and units next to every performance number.
- Keep benchmark claims tied to a reproducible command or test file.
- Read the full diff for private paths, network addresses, credentials, and attribution; the automated scan is only a floor.

## Minimum verification ladder

Use the smallest rung that proves the change, then climb:

```bash
python3 tests/audit_static.py
python3 tests/test_kernel_manifest.py
python3 tests/cpu_suites.py --group cpp,py   # all GPU-free suites, or --only NAME
./kernels/build_all.sh    # when kernel source, flags, counts, or dispatch changed
python3 tests/release_smoke_matrix.py --model <model-dir> [--dflash <drafter-dir>] [--tp2]
```

A kernel, command-list, or collective change needs live greedy parity (`ndiff = 0`) on one GPU and, when TP behavior is touched, both direct-P2P and `XE_TP_NO_P2P=1` host-relay modes.
