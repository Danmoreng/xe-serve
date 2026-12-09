# Round-3 Telemetry-Driven Delta-Optimization Data Spec

Purpose: train a small on-device specialist to transform a slower Xe2 OpenCL kernel into a structurally faster, correctness-preserving kernel. Use only `T01..T16`-style **training** tasks. Never use, mine, describe, or tune against held-out `E0*` evaluation tasks.

## 1. Record unit

One record is one verified transformation pair:

- **input:** `(slower_kernel_source, telemetry, compact_skill_context)`
- **output:** `winner_kernel_source`
- **target quality:** the winner is silicon-verified, `0 B` spill on both `bmg_g21` and `bmg_g31`, and `ndiff == 0` against the task reference.
- **target speed rule:** the winner is structurally faster under the controlled AB/BA protocol, not merely lucky in one invocation. Only silicon-verified winners become targets.

## 2. JSON schema (one line of JSONL)

```json
{
  "schema_version": 1,
  "task_id": "T07",
  "task_split": "train",
  "input": {
    "slower_kernel_source": "kernel void slow_example(...) { ... }",
    "telemetry": {
      "median_us": 123.4,
      "bytes_moved": 12345678,
      "achieved_gb_s": 100.0,
      "pct_of_b70_525gb_s": 19.0,
      "workgroups": 128,
      "occupancy": {
        "workitems_per_workgroup": 256,
        "estimated_resident_workgroups_per_xe_core": 2
      },
      "ocloc": {
        "bmg_g21": {"grf_count": 128, "spill_bytes": 0, "simd": 16},
        "bmg_g31": {"grf_count": 128, "spill_bytes": 0, "simd": 16}
      }
    }
  },
  "output": {
    "winner_kernel_source": "kernel void fast_example(...) { ... }",
    "structural_delta": [
      "fused_norm_actq",
      "uint4_coalesced_loads",
      "subgroup_reduction"
    ],
    "verification": {
      "ndiff": 0,
      "seeds": [0, 1, 2],
      "spill_bytes": {"bmg_g21": 0, "bmg_g31": 0},
      "abba_order": "AB,BA,AB,BA,AB,BA",
      "canary_drift_pct": 1.2,
      "winner_median_us": 87.5,
      "speedup": 1.411
    }
  }
}
```

Required fields are strict. Unknown optional fields go under `metadata`. Redact host paths, PCI topology not needed for the transformation, credentials, model-file paths, and evaluator-only text.

## 3. Conditioning format (`<= 4096` tokens)

Prompt layout:

```text
[COMPACT-SKILL]
<contents of xe2-agent-compact-skill.md, truncated only if total prompt would exceed budget>
[/COMPACT-SKILL]

[TASK]
kernel_name, shapes, dtype/layout contract, correctness contract
[/TASK]

[SLOW-KERNEL]
<slower_kernel_source>
[/SLOW-KERNEL]

[TELEMETRY]
<canonical compact JSON telemetry object>
[/TELEMETRY]

[REQUEST]
Produce a structurally faster OpenCL C kernel. Preserve exact output. It must compile with 0 B spill on bmg_g21 and bmg_g31. Explain only the structural transformations after the code.
[/REQUEST]
```

Budget rule: compact skill + task + kernel + telemetry must fit in `<= 4096` model tokens. If truncation is required, truncate repetitive kernel body sections with explicit `/* ... elided unchanged rows ... */` markers; never truncate shape, stride, precision, reduction-order, or boundary contracts.

## 4. Data construction rules

1. Generate candidate transformations only on `T01..T16` training tasks.
2. Measure baseline and candidate with the same input buffers, seeds, shapes, device, clocks/power state, and command environment.
3. Use the balanced six-block sequence `AB,BA,AB,BA,AB,BA`; include a canary reference kernel in every block and reject the measurement session if canary drift exceeds `5%`.
4. Compile both targets before benchmarking: `bmg_g21` and `bmg_g31`. Record `grf_count`, `spill_bytes`, SIMD width, kernel count where applicable, workgroup count, local size, and estimated occupancy.
5. Correctness gate: token/scalar/output equality exactly as the task defines it; for kernels feeding speculative inference require `ndiff == 0` on at least 3 seeds.
6. Winner gate: faster by median under AB/BA, `0 B` spill on both targets, no correctness regression, and no benchmark-only special casing.
7. Store losers separately as negative candidates, never as output targets. Labels may include `rejected_reason`, but do not train the model to imitate them.
8. Held-out discipline: no `E0*` task IDs, sources, shapes, seeds, telemetry, prose, or derived statistics in training records. A transformation that was selected because of held-out feedback is contaminated and must be excluded.

## 5. Minimal validation query

Before writing a dataset row, answer:

- Is `task_id` in the training set and free of `E0` contamination?
- Is telemetry sufficient to infer the bottleneck class?
- Is the output genuinely structural (layout/fusion/tiling/occupancy/reduction change), not just a constant tuned to the test?
- Are both target architectures `0 B` spill?
- Is `ndiff == 0` preserved?
- Is the win reproducible under AB/BA with canary drift `<= 5%`?

If any answer is no, the record is not training data.
