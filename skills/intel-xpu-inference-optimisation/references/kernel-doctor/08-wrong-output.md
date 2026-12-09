# 08 Wrong output (fix before any timing)

A fast wrong kernel wastes the run (`DNR-039`: 2.4x prefill with KL 0.00112 diverged greedy on 4/5 prompts).

## Declare the correctness lane first

- **Class 1 (Bit-exact):** `ndiff = 0` vs the unmodified GPU kernel on identical inputs across multiple seeds and shapes. Verify (`M = 2..16`) must match serial greedy (`M = 1`) token-for-token.
- **Class 2 (Declared precision change):** e.g., W4/INT8/ManifoldKV. Report ULP error plus multi-prompt KL vs BF16 reference (`<= 1e-4` for lossless-equivalent, or declared budget). Never treat tolerance as a default.

## Fast bug lookup

| You see | Likely cause | Fix |
|---|---|---|
| Large output untouched | `gws` set to group count | `gws = num_groups * lws` |
| Every WG writes first rows | Indexed by `get_sub_group_id()` alone | Use `get_group_id` / `get_global_id` |
| Garbage on tail or `M > 8` | Missing tail guard, or `float8` overflow past row 8 | Bounds-check tail; slice `<= 8` rows (`xe-serve` v0.11.0) |
| Compile: `ambiguous vload` | Cast scalar ptr to `uintN*` | `vloadN(offset, scalar_ptr)`; prove 16B alignment for `uint4*` |
| Compile: `half`/`max`/`bf16_to_f32` | OpenCL BF16 has no `half` type | Use `float` `fmax` and `as_float((uint)h << 16)` |
| Tiny diffs after fusion (KL 0.023-0.040) | Skipped BF16 rounding or changed `exp` | Keep exact unfused rounding and `exp` (`xe-serve` v0.3.1) |
| Output depends on batch `M` | M-dependent split-K, batch scale, or precision switch | Fix reduction order independent of `M` |
| Token IDs dropped / endless loop | Hard-coded `nwg` in top-k (`DNR-057`, dropped `>= 98,304`) | Scale `nwg` from `vocab_size`; assert coverage fail-closed |
| Wrong long-context replay | CL reused across score strides (`xe-serve` v0.11.0) or non-64 GDN split (`DEC-007`) | Put stride/row-count in CL key; align GDN splits to 64 rows |

## Fail-closed oracle rules

1. **Never OR `max_ulp <= k` with `max_abs <= atol`:** an `xe-serve` audit proved this accepted 1%-10% uniform errors on 5 real kernels where `atol` swamped small values.
2. **Never default missing `ndiff` to `0`:** report true differing-element counts.
3. **Never hash `content` alone on thinking models:** empty `content` hashes identically across broken runs; hash `reasoning_content + content` + token count and fail on empty output.
4. **Run negative controls + sweeps:** 1.01x scaled, half-zeroed, and untouched-last-row outputs MUST fail. Test `>= 3` seeds, 4 distributions (`x1, x3, x0.01, x-1`), and edge shapes.
