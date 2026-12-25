# Xe2 optimization playbook

Read this before you port a model to `xe-serve` or speed one up on Intel Arc Battlemage. It lists the patterns that already work in this repo, where each one lives, and the mistakes each one prevents.

Two labels matter. A section states what the code in this repo does. An **Open** line names work that is not in the tree or not measured. Numbers are from `1× Arc Pro B70` or `2× B70` with `Qwen4-35B-A3B-XeBit4.9` unless the line says otherwise.

## Bring up a new model in this order

1. Get every dispatched kernel through the 0-spill gate.
2. Get greedy `ndiff = 0` between serial decode (`M = 1`) and batched verify (`M = 2..8`).
3. Record command lists for decode, verify, and commit.
4. Profile with `XE_SERVE_TS_PROFILE=1`.
5. Add tensor parallelism, offload, and drafting.

Speed work before step 2 is wasted. A faster kernel that changes one bit breaks every speculative path.

## Give decode 128 registers and prefill 256

A GRF (general register file) is the register space of one hardware thread. In 256-GRF mode each thread gets twice the registers, and each Xe-core runs half as many threads (32 instead of 64).

- Build decode and verify kernels at 128 GRF. Their tiles are small and they need the threads.
- Build large prefill GEMMs (matrix multiplies) at 256 GRF. Their register tiles are large.
- Keep both at 0 bytes of spill on `bmg_g21` and `bmg_g31`.

`kernels/build_all.sh` compiles one source twice: `<name>` with `-cl-intel-256-GRF-per-thread`, and `<name>_decode128` without it. Check two things when you add a kernel:

1. Add its name prefix to the `_decode128` entry if decode dispatches it. The gate checks only listed prefixes there, so an unlisted kernel can spill silently.
2. Update the expected kernel count. The gate fails on a mismatch.

### Keep operands in registers

- Prefetch weights one k-step ahead into a second register buffer, then swap buffers. Do not copy between loop iterations.
- Use the 2D block reads that return a value: `__builtin_IB_subgroup_block_read_flat_u16_m32k16v2` for INT8 activations and `..._u32_m8k16v1` for weights. The private-array `intel_sub_group_2d_block_read_*` forms copy into a staging register before every DPAS (the XMX matrix instruction).
- Load a tile inside the iteration that consumes it. A tile carried across iterations into DPAS gets copied.
- Read whole 64-byte lines. Two 32-byte-wide tiles touch half of the same lines twice.

### Double-buffer shared local memory

Split the subgroups of a work-group: some stage the next tile into SLM (shared local memory) while the others compute on the current one, with one barrier per tile. `q4df_block_attn_xmx_bf16` in `kernels/qwen4_dflash2.cl` does this in 32 KiB (8 KiB keys, 8 KiB values, 16 KiB exchange). It also serves all 8 query rows from one read of the 2,048-token window.

## Keep decode and verify M-invariant

A kernel is M-invariant when a row gets the same bits whether it runs alone or in a batch of 8. Greedy output then cannot depend on how many drafts a step verifies. That property is what keeps DFlash-2, MTP, and Adaptive-K exact.

These break it:

- a split-K or reduction order that changes with `M`,
- a threshold that switches activation precision (`W8A16` to `W8A8`) inside `M = 1..8`,
- an activation scale computed over the whole batch.

A fused `M = 1` kernel next to a split `M = 2..8` pair is fine only when both add in the same order.

Check it with token IDs, not text:

```bash
python3 tests/release_smoke_matrix.py --model <dir> --dflash <dir> --tp2
```

`XE_G4DF_BATCH_VERIFY=1` (Gemma-4 dense) is an opt-in outside this guarantee.

## Chunk the GDN recurrence and keep it in L2

GDN (the gated recurrent layer) runs in 64-token chunks: `qwen4_gdn_wy_prep_c64` builds the chunk factors and `qwen4_gdn_wy_recur_c64` applies them to the state.

The prep kernel writes about 36 KiB of factors per token. Over a 4,096-token chunk that is about 144 MB per layer through DRAM. `launch_gdn_wy` therefore runs prep and recurrence on token sub-ranges that fit in L2. `launch_gdn_wy_l2_pipe` adds the conv and norm kernels to each sub-range.

- `XE_WY_SUB` sets the sub-range. The default is 512 in the pipelined path and 256 in the plain one. A 128..1024 sweep peaked at 512.
- The split is bit-exact because the FP32 state carries across sub-ranges.
- Do not split an uncommitted pass. It must leave the state untouched.

## Do not require peer-to-peer for tensor parallelism

Startup picks direct P2P when `L0Runtime::can_access_peer` allows it, and a host relay when it does not. `XE_TP_NO_P2P=1` forces the relay.

The relay uses write-combined host memory that both GPUs read and write (`L0Runtime::alloc_host_wc`), flag words on separate cache lines, and release and acquire fences at `memory_scope_all_svm_devices`. It uses no PCIe atomics.

Measured on `2× B70` with each card on its own CPU root port and no PCIe switch (`Qwen4-35B-A3B-XeBit4.9`, `8,820` tokens and pure `8,192`/`16,384`-token chunks, `max_abs_logit = 0.0`, `ndiff = 0/32` across all 6 modes in `tests/test_tp_full_prefill.py`):

| Path | `8,820`-tok Prefill | `16,384`-tok Pure Chunk | Serial Decode | DFlash-2 `C=1` (W4 + 32K map + `M=16` single-pass) |
|---|---:|---:|---:|---:|
| Direct P2P (EU baseline, `XE_TP_OVERLAP=0`) | `9,659 tok/s` (`913.1 ms`) | — | `152.3 tok/s` | `365.1–379.8 tok/s` fresh code · **`534.0–535.3 tok/s`** refactor |
| Direct P2P (Full-layer BCS/CCS overlap, default) | **`13,109.5 tok/s`** (`672.8 ms`, `+35.7%`) | **`14,790.3 tok/s`** (`1,107.8 ms`) | `150.4–159.3 tok/s` | Same (`ndiff = 0/255`) |
| Host relay (`XE_TP_NO_P2P=1`, Full-layer overlap) | **`12,572.7 tok/s`** (`701.5 ms`, `+30.2%`) | `12,914 tok/s` (`8,192` tok, `634.3 ms`) | `158.3 tok/s` | Same (`ndiff = 0/32`) |

Record the command lists of all ranks before you submit any of them. A rank that starts early spins at its first collective while another rank is still recording.

Full-layer 2-microbatch BCS/CCS overlap (`src/qwen4_tp_pipeline.hpp`) is enabled by default for eligible `--tp 2` chunks (`M = 4096..8192` step `1024`, W8A16 row-INT8 HC, dedicated copy engine; opt-out `XE_TP_OVERLAP=0`). Similarly, `Qwen3HybridEngine` (`Qwen3.8-27B --tp 2`) enables sequence-parallel BCS-overlapped AG+RS by default (`XE_Q3_TP_SP=0` opt-out), eliminating the `144.1 ms` `qwen4_tp_rs_scatter_rows_bf16` CCS stall and lifting `8,820`-tok prefill from `2,699.2` to **`3,196.8 tok/s`** (`+18.4%`), while pre-warmed native `--mtp-k 3` reaches **`104.48 tok/s`** (`ndiff = 0/127`).

## Offload MoE experts through three tiers

Experts live in VRAM slots, then pinned host slots (full-scan LFU, LRU rollback `XE_MOE_HOST_LRU=1`), then the checkpoint files. The host code is `src/qwen4_moe_tiers.hpp`, which has CPU tests.

1. Read a 4 KiB-aligned superset, then slide the expert to the 4 KiB-aligned region start, so `O_DIRECT` works at any file offset and any per-expert byte size.
2. Pin the host slots that the current decode step reads. A queued copy must never lose its source.
3. Warm the host tier from prefill. `resolve_prefill` reads admitted misses straight into free slots, up to a fair share per layer. `XE_NO_TIER2_PREFILL_WARM` turns it off.
4. Upload on the copy engine (`h2d_bcs`) with events, so compute runs during the upload.
5. Touch every page of the pinned buffers at load, not on the first miss.

Check the `[moe-cache] tiers:` startup line when you quantize a new MoE. Unpacked slots keep every tensor at a 4 KiB-aligned region start after the aligned `O_DIRECT` read, so a per-expert size that is not a multiple of 4096 no longer forces buffered reads. Aligned destinations stay on Direct slot reads. If `zeMemAllocHost` refuses `O_DIRECT` with `EFAULT`, runtime falls back to a buffered read into the aligned slot instead of bouncing through an extra memcpy. Bounce staging runs only with `XE_MOE_IO_MODE=bounce`, `XE_MOE_BOUNCE_STAGE=1`, or a genuinely unaligned tensor region. Bounce copies land unpacked experts at the aligned region start. Exclusive Tier-2 victims use full-scan LFU. Rollback: `XE_MOE_IO_MODE=bounce`, `XE_MOE_HOST_LRU=1`.

## Replay recorded command lists

A recorded list costs the host one submit per step instead of about a thousand launches. These rules keep replay correct:

1. Put per-step values in device buffers or host staging buffers. A scalar argument is frozen at record time.
2. Open a list with `l0_.barrier()` when it can be submitted while an earlier list still runs. The in-order flag does not do this for you. A deferred commit and the next verify share `d_positions_` and scratch buffers.
3. Give deferred work its own host staging (`h_commit_pos_stage_`) and wait for its submission before you rewrite it (`commit_stage_seq_`).
4. Never free or return a host vector after `l0_.h2d()` until `l0_.sync()`.
5. Warm the graphs at startup (`warmup_graphs`) so the first request does not pay for recording.

## Let Adaptive-K measure the machine

Adaptive-K picks how many of the drafted tokens the target verifies (`src/qwen4_adaptive_k.hpp`, on by default, `XE_DFLASH_ADAPTIVE_K=0` turns it off). It maximizes expected tokens per millisecond:

```
E_tok(k) = 1 + sum_{j<k} prod_{d<=j} p_hat[d]
score(k) = E_tok(k) / (fixed_ms + ver_ms(k + 1))
```

In words: the tokens a step is expected to emit, divided by the time the step takes. `p_hat[d]` is the chance that draft `d` is accepted.

The rule that matters is the slope of `ver_ms`. On `2× B70` one more verify row costs about 0.27 ms. A stale table that charged 1.43 ms per row made the policy cut verification from 7 drafts to 3.

- Learn `ver_ms` from the running server. Priors only start it.
- Share one cost model per drafter (`Qwen4VerifyCost`). Keep acceptance history per request (`Qwen4AdaptiveK`).
- Drop samples from steps that recorded a command list.
- Filter outliers (median of 3, then an average) and keep the curve non-decreasing in `M`.
- Probe other values of `k` now and then. A policy that settles on one `k` never learns the others.

Sampled output stays unbiased only if the choice to verify depth `d` uses nothing drawn at or after depth `d`. `tests/test_wave3_cpu.cpp` checks that.

The CLI prints `[dflash-adaptive-k]` with one `m<M>=<ms>(<samples>)` entry per verify size. Zero samples means the value is still the prior or an interpolation.

**Open:** with two or more concurrent drafting slots, each slot still scores with the single-request cost curve.

## Profile, then explain the number

`XE_SERVE_TS_PROFILE=1` prints GPU time per kernel for target forwards, drafter propose, drafter ingest, and commit. Under tensor parallelism the Qwen4 engine profiles rank 0; the Qwen3 hybrid engine prints one table per rank.

`XE_SERVE_HOST_PROFILE=1` prints where the engine thread spends host time (`gather`, `record`, `submit`, `sync`, `topk_merge`, `accept`, `commit`, `idle`, `other`). Phases do not overlap, so they add up to `wall`. It leaves graph replay and deferral on. `record` above zero in a steady decode window means a step is not hitting a recorded list.

Know what the profiler changes before you quote it (this list is about the GPU timestamp profiler):

- It turns graph replay off, so `host_wall` and gaps include launch overhead that production does not pay. On `2× B70`, production serial decode took 6.29 ms per token. The profiled GPU span alone was 6.65 ms.
- It turns deferral off, so commit and ingest show up alone. The production `draft` timer includes deferred commit, ingest, and propose.
- Under tensor parallelism every profiled step records a list, so Adaptive-K takes no timing samples.

Before you set a latency target, count the bytes. One DFlash-2 propose reads about 400 MB of weights. At the 560..574 GB/s that [BENCHMARKS.md](BENCHMARKS.md) reports for `M = 1`, that is about 0.70 ms of memory traffic alone. A faster kernel cannot remove it. A smaller draft vocabulary (`XE_DFLASH_COMPACT_V`) can, at some cost in acceptance (not measured).

## Pass the gate before you commit

```bash
python3 tests/audit_static.py
g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_wave3_cpu.cpp -o /tmp/t_wave3 && /tmp/t_wave3
./kernels/build_all.sh
python3 tests/release_smoke_matrix.py --model <dir> --dflash <dir> --tp2
```

A change to kernels, command lists, or collectives needs `ndiff = 0` on all three: one GPU, two GPUs with P2P, and two GPUs with `XE_TP_NO_P2P=1`.

For every public file:

- No private host paths, LAN addresses, or credentials.
- No tool or agent attribution.
- A `CHANGELOG.md` entry for each user-visible change.
- Units, concurrency, sample count, and hardware next to every speed number.

The static audit catches only a few path and address patterns. Read your diff.
