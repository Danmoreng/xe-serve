# Speculative decode throughput on 1× Arc Pro B70 at a 190 W power cap

Measured MTP `K=0..7` and DFlash-2 `K=1..7` on a single Battlemage card held to 190 W of its
230 W stock. Both sweeps use the same model, the same prompt, the same decode length, and the
same device.

> Evidence tag: every new sweep, prefill, and decode measurement in this report is
> `[measured power-capped B70 @ 190 W]`. These are not stock-power results, and the engine was
> not a released binary. Published comparison figures keep their own version tags.

## Summary

With the built-in MTP head, throughput peaks at `K=3` and then falls off sharply. DFlash-2 holds
flat from `K=3` through `K=7`, and the two cross at `K=4`. The refreshed `1207` head moves the MTP
peak to `K=4` and lifts it above everything else measured here.

Best overall is the `1207` MTP head at `K=4`, **180.49 tok/s**, which is +38.2% over the serial
control measured here. With the built-in head the best is `K=3` at 173.37 tok/s. The 190 W cap is
17.4% below the 230 W stock cap; no stock-power control was run, so this is a test condition, not
a measured power-cap effect.

## Hardware & flags

| | |
|---|---|
| GPU | 1× Intel Arc Pro B70 (`bmg_g31`, 30.30 GiB visible) |
| CPU | AMD Ryzen 7 3700X, 8 cores / 16 threads |
| RAM | 60 GiB total, 44 GiB available at measurement time |
| Storage | Samsung SSD 970 EVO Plus 1 TB, NVMe |
| Host | Ubuntu 26.04.1 LTS, kernel `7.0.0-44-generic` |
| Power cap | **190 W** of 230 W stock; cap method/command not recorded |
| Model | `SergiioB/Qwen4-35B-A3B-XeBit4.9` (`18.74 GiB` weights, `19.88 GiB` allocated); checkpoint revision not recorded |
| Kernel pack | `v0.11.0` 0-spill AOT (`v0.11.0-abi4` source stamp) |
| Engine | `xe-serve` `v0.11.0` plus `feat/guidance-injection` changes from closed PR #86, which never shipped; exact commit not recorded |
| Flags | `--no-think --no-update-check --max-tokens 512`; MTP rows add `--mtp-k K`, `1207` rows add `--mtp-weights`, and DFlash-2 rows add `--dflash --dflash-k K` |
| Drafters | MTP from the model weights, and the `1207` override from `SergiioB/Qwen4-35B-A3B-PLE/qwen4_mtp_1207_xebit4.safetensors`; DFlash-2 from `RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` via `addon install` |
| Sampling | Not stated explicitly for throughput; the report separately names checkpoint sampling (`temp=1.00, top_p=0.95, top_k=20, seed=42`) and a `--greedy` parity check |
| Runs | n=3 for built-in MTP `K=0..7`; n=3 for `1207` MTP `K=2..4` and n=1 at `K=1,5..7`; n=2 for DFlash-2 |

The exact launch lines and prompt text were not recorded, so the report does not establish
`--max-seq`, `--prefill-chunk`, vision, MoE-cache, prefix-cache, or sampler settings for the
throughput rows. `XE_DFLASH_ADAPTIVE_K` was not recorded either. It defaults to on in this
engine, so unless it was explicitly set to `0`, the DFlash-2 rows are maximum-`K` adaptive rows
rather than fixed-depth cost rows.

## MTP sweep (`tok/s`, median of n=3)

| K | median | spread% | vs serial | accept rate | avg tok/step |
|---|---:|---:|---:|---:|---:|
| 0 (serial) | 130.60 | 1.14% | — | — | — |
| 1 | 166.63 | 1.40% | +27.6% | 68.3% | 1.68 |
| 2 | 170.95 | 1.83% | +30.9% | 46.0% | 1.91 |
| **3** | **173.37** | **1.93%** | **+32.7%** | 38.3% | 2.14 |
| 4 | 153.00 | 2.58% | +17.2% | 25.5% | 2.01 |
| 5 | 139.70 | 2.72% | +7.0% | 20.6% | 2.01 |
| 6 | 130.46 | 1.79% | −0.1% | 17.1% | 2.01 |
| 7 | 122.89 | 3.70% | −5.9% | 14.6% | 2.01 |

In this sweep, accepted tokens reach 257 at `K=3` and stay there for `K=4..7`. Everything past
`K=3` is drafting cost with no return here: `drafted` rises from 710 to 1,757 while `accepted` is
fixed. `avg_tok_per_step` also flattens at 2.01, so the extra drafts do not convert into accepted
output on this prompt.

## DFlash-2 sweep (`tok/s`, median of n=2)

| K | median | spread% | accept rate | avg tok/step |
|---|---:|---:|---:|---:|
| 1 | 146.55 | 3.32% | 64.8% | 1.65 |
| 2 | 164.28 | 3.45% | 49.7% | 1.99 |
| 3 | 166.59 | 1.54% | 38.6% | 2.10 |
| 4 | 167.94 | 4.03% | 34.1% | 2.20 |
| 5 | 169.41 | 11.24% | 32.7% | 2.21 |
| 6 | 164.72 | 2.08% | 30.9% | 2.18 |
| 7 | 169.05 | 1.08% | 33.0% | 2.24 |

## The `1207` MTP head

The refreshed `1207` head shipped as a standalone override in `v0.8.1`. It was downloaded and
measured with the same prompt, device, and decode length (`440.9 MiB`, SHA-256
`99c4643aded8363e8eaaf9c011ad9464730ca402bc4c99ece86346ee2e1a9229`).

| K | `1207` head | built-in head | `1207` vs built-in | `1207` n |
|---|---:|---:|---:|---:|
| 1 | 158.44 | 166.63 | −4.9% | 1 |
| 2 | 174.23 | 170.95 | +1.9% | 3 |
| 3 | 173.98 | 173.37 | +0.4% | 3 |
| **4** | **180.49** | 153.00 | **+18.0%** | 3 |
| 5 | 161.44 | 139.70 | +15.6% | 1 |
| 6 | 143.00 | 130.46 | +9.6% | 1 |
| 7 | 132.24 | 122.89 | +7.6% | 1 |

The override moves the peak from `K=3` to `K=4` and lifts it above every other configuration
measured here. At `K=4` it accepts 300 tokens at 35.8%, against 257 at 38.3% for the built-in head
at `K=3`. That is consistent with converting more drafts into output, but the draft/verify timing
split was not recorded.

The built-in head collapses past `K=3`; the `1207` head declines more gradually. At `K=4` the
`1207` head is 18.0% higher than the built-in head.

## Head to head

Positive delta means DFlash-2 is faster than built-in MTP at the same `K`
(`DFlash-2 / MTP - 1`).

| K | DFlash-2 | built-in MTP | DFlash-2 vs MTP |
|---|---:|---:|---:|
| 1 | 146.55 | 166.63 | −12.1% |
| 2 | 164.28 | 170.95 | −3.9% |
| 3 | 166.59 | 173.37 | −3.9% |
| 4 | 167.94 | 153.00 | **+9.8%** |
| 5 | 169.41 | 139.70 | **+21.3%** |
| 6 | 164.72 | 130.46 | **+26.3%** |
| 7 | 169.05 | 122.89 | **+37.6%** |

They cross at `K=4`. MTP degrades past its peak; DFlash-2 stays within 164–170 tok/s across
`K=3..7` in this prompt and sampler shape.

## Prefill & context shapes (n=3, median)

| Shape | Prompt / completion | Prefill | Decode |
|---|---|---:|---:|
| `0K` | 55 / 512 | 1,683.0 tok/s (1.02%) | 130.65 tok/s (0.27%) |
| `2K` | 1,991 / 16 | 11,595.2 tok/s (1.10%) | — |
| `8K` | 8,037 / 128 | 11,452.2 tok/s (0.07%) | 125.49 tok/s (0.14%) |

For context only, the published `v0.5.0` `XeBit4.9` row in
[`BENCHMARKS.md`](BENCHMARKS.md) (`1× B70`, 230 W, `--max-seq 12288`, `--prefill-chunk 2048`,
`--no-vision`, `--no-prefix-cache`, n=3) reports `116.93 tok/s` serial `0K` decode and
`6,419.8 tok/s` `8K` prefill on close but not identical prompt shapes. Published `v0.10.0`
measurements in [`HARDWARE-SETUP-GUIDE.md`](HARDWARE-SETUP-GUIDE.md) report `125.1 tok/s` serial
and `11,850.5 tok/s` `8K` prefill on `1× B70` with no power cap reported. These comparisons cross
engine versions, prompt shapes, power caps, and measurement conditions; they are not controlled
deltas.

## Greedy parity

Under `--greedy` on one 64-token completion, `K=0`, `K=1`, `K=2`, and `K=3` produced
byte-identical output (same `md5` over the reply text). The report does not state whether this
check covered built-in MTP, `1207` MTP, DFlash-2, or some combination of them. It is a single-shape
receipt, not the standard multi-prompt `ndiff = 0` speculative-parity gate.

At the model card's sampling (`temp=1.00, top_p=0.95, top_k=20, seed=42`) the four `K` values
produce different text. That is expected under stochastic sampling and is not a parity failure.

## Not established

- **The power cap's effect and method.** No run was taken at 230 W on this hardware, so the 190 W
  figure is a condition of these measurements, not a measured delta. The command or sysfs values
  used to set and verify the cap were not recorded.
- **The exact engine build.** The branch is identified as `feat/guidance-injection`, but its exact
  commit is not recorded, and closed PR #86 never shipped in any release. Treat the results as a
  custom-build field report, not released `v0.11.0` or `v0.13.0` performance.
- **The DFlash-2 adaptive-K state.** `XE_DFLASH_ADAPTIVE_K` was not recorded. The rows compare the
  `--dflash-k` setting under whatever adaptive-K state was active; they do not by themselves prove
  fixed-depth drafting cost.
- **The checkpoint revision and built-in MTP provenance.** Fresh published Qwen4 tiers already
  bundle the refreshed `1207` head. Without the checkpoint revision or manifest hash, the exact
  difference between "built-in" and override MTP is not reproducible.
- **The exact prompt and launch lines.** The report states that the prompt and decode length were
  held constant, but does not provide the prompt text, prompt file hash, `--max-seq`,
  `--prefill-chunk`, vision, MoE-cache, or prefix-cache settings.
- **The DFlash-2 `K=5` spread.** 11.24% on n=2, with two runs at 178.93 and 159.89 tok/s. That is
  the widest spread in the set and the sample is too small to treat it as real. n=3 or more would
  be needed before ranking `K=5`.
- **Cross-version comparisons.** Published figures come from different engine versions, prompt
  shapes, and hardware conditions. They are reported for context, not as controlled deltas.
- **Concurrent batching.** All runs are single-stream. The `v0.10.0` `C=32` figure of 688.3 tok/s
  came from non-exact `M > 8` kernels and is retracted; it was not measured here.
- **The `1207` head at `K=5..7`.** Single runs only. The peak is established at `K=4` with n=3, but
  the decline past it is measured once per value.
- **The card model.** The device reports as `bmg_g31` with 30.30 GiB visible, consistent with a
  32 GB B70. The specific board was not recorded.
