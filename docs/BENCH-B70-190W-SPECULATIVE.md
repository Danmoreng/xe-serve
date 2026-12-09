# Speculative decode throughput on 1× Arc Pro B70 at a 190 W power cap

Measured MTP `K=0..7` and DFlash-2 `K=1..7` on a single Battlemage card held to 190 W of its
230 W stock. Both sweeps use the same model, the same prompt, the same decode length, and the
same device.

## Summary

MTP peaks at `K=3` and then falls off sharply. DFlash-2 holds flat from `K=3` through `K=7`. The
two cross at `K=4`.

Best overall is MTP `K=3` at **173.37 tok/s**, which is +32.7% over serial and +22% over the
`v0.5.0` published serial figure of 141.7 tok/s, on 17% less power.

## Hardware & flags

| | |
|---|---|
| GPU | 1× Intel Arc Pro B70 (`bmg_g31`, 30.30 GiB visible) |
| CPU | AMD Ryzen 7 3700X, 8 cores / 16 threads |
| RAM | 60 GiB total, 44 GiB available at measurement time |
| Storage | Samsung SSD 970 EVO Plus 1 TB, NVMe |
| Host | Ubuntu 26.04.1 LTS, kernel `7.0.0-44-generic` |
| Power cap | **190 W** of 230 W stock |
| Model | `Qwen4-35B-A3B-XeBit4.9` (`18.74 GiB` weights, `19.88 GiB` allocated) |
| Kernel pack | `v0.11.0-abi4` 0-spill AOT |
| Engine | `xe-serve` `v0.11.0` (`feat/guidance-injection` build) |
| Flags | `--no-think --no-update-check --max-tokens 512` |
| Drafters | MTP from the model weights; DFlash-2 from `RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b2` via `addon install` |
| Runs | n=3 for MTP, n=2 for DFlash-2 |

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

Accepted tokens reach 257 at `K=3` and stay there for `K=4..7`. Everything past `K=3` is drafting
cost with no return: `drafted` rises from 710 to 1,757 while `accepted` is fixed. `avg_tok_per_step`
also flattens at 2.01, so the extra drafts do not convert into accepted output.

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

## Head to head

| K | DFlash-2 | MTP | delta |
|---|---:|---:|---:|
| 1 | 146.55 | 166.63 | −12.1% |
| 2 | 164.28 | 170.95 | −3.9% |
| 3 | 166.59 | 173.37 | −3.9% |
| 4 | 167.94 | 153.00 | **+9.8%** |
| 5 | 169.41 | 139.70 | **+21.3%** |
| 6 | 164.72 | 130.46 | **+26.3%** |
| 7 | 169.05 | 122.89 | **+37.6%** |

They cross at `K=4`. MTP degrades past its peak; DFlash-2 stays within 164–170 tok/s across
`K=3..7`.

## Prefill & context shapes (n=3, median)

| Shape | Prompt / completion | Prefill | Decode |
|---|---|---:|---:|
| `0K` | 55 / 512 | 1,683.0 tok/s (1.02%) | 130.65 tok/s (0.27%) |
| `2K` | 1,991 / 16 | 11,595.2 tok/s (1.10%) | — |
| `8K` | 8,037 / 128 | 11,452.2 tok/s (0.07%) | 125.49 tok/s (0.14%) |

Prefill is well above the `v0.5.0` published figure of 6,419.8 tok/s for `XeBit4.9` on 1× B70.
That comparison crosses versions, so it is not a like-for-like measure of the same build. `v0.11.0`
reports 13,109.5 tok/s for an 8,820-token prefill at `2× B70` with P2P overlap, so 11,452 tok/s on
a single card is consistent with the kernel pack rather than anomalous.

## Greedy parity

Verified under `--greedy` on a 64-token completion: `K=0`, `K=1`, `K=2`, and `K=3` produce
byte-identical output (same `md5` over the reply text).

At the model card's sampling (`temp=1.00, top_p=0.95, top_k=20, seed=42`) the four `K` values
produce different text. That is expected under stochastic sampling and is not a parity failure.

## Not established

- **The power cap's effect.** No run was taken at 230 W on this hardware, so the 190 W figure is
  a condition of these measurements, not a measured delta. The 92%-of-published figure for decode
  at 190 W compares across versions and is not a power-effect measurement.
- **The DFlash-2 `K=5` spread.** 11.24% on n=2, with two runs at 178.93 and 159.89 tok/s. That is
  the widest spread in the set and the sample is too small to treat it as real. n=3 or more would
  be needed before ranking `K=5`.
- **The `v0.5.0` comparison.** The published serial figure comes from a different engine version
  on possibly different hardware conditions. It is reported for context, not as a controlled delta.
- **Concurrent batching.** All runs are single-stream. The published `C=32` figure of 688.3 tok/s
  is a different shape and was not measured here.
- **The `1207` MTP head.** The MTP runs used the head inside the `XeBit4.9` weights. The refreshed
  `1207` head shipped as a standalone override in `v0.8.1` and was not on the test machine. A single
  `K=3` run with the override loaded produced a median of 173.56 tok/s against 173.37 for the
  built-in head, so the two are within noise of each other on this shape. Other `K` values with the
  override were not measured.
- **The card model.** The device reports as `bmg_g31` with 30.30 GiB visible, consistent with a
  32 GB B70. The specific board was not recorded.