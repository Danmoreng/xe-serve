# Gemma-4 (`E2B`, `E4B`, `12B`, `26B-A4B`, `31B`) focused playbook

> **Jump:** §1 Architecture & EXL3 FP16 law · §2 Drafters (`DFlash` & `26B-A4B` MTP) & COW cache · §3 Card recipes & receipts

## 1. Architecture & EXL3 prefill precision (`src/gemma4_model.*`, `src/gemma4_config.hpp`)

- Read exact sliding/full attention cadence, head widths (`gemma4_config.hpp` dynamically guards projected head widths across `E2B`/`E4B`/`12B`/`26B-A4B`/`31B`), and shared-KV ownership (`--kv-dtype bf16-shared` / `int8-shared`) fail-closed from config.
- **Dense `12B` EXL3 prefill rule:** `--exl3-prefill-dtype auto` keeps Gemma-4 `12B` on **exact FP16 L2-Strip** (`default chunk 1536..2048`) because its `48`-layer BF16 residual + logit softcap amplifies INT8 noise past the `2.0e-3` KL gate (`int8` is opt-in; lossy `int4`/W4A4 was permanently removed).
- **Single-sync sampled top-K replay (`v0.17.0`) & `4×` split-K `D=512` `128-GRF` SLM FlashDecoding (`v0.19.0`, `attn_gqa_slm_*_d512`):** lifts `12B` `32K bf16-shared + DFlash K=4` **`56.21 → 63.76 tok/s` (`+13.43%`, `+0.00 GiB` VRAM, `ndiff = 0`)** and adds `XE_G4_PLE_DTYPE=int8` residency helper for `E2B`/`E4B`.

## 2. Drafters (`DFlash` & `26B-A4B` Assistant MTP) & Tier-2 COW prefix cache

- **Dense `12B` (`12–32 GB`):** DFlash `--dflash <dir> --dflash-k 4` (`ndiff = 0` greedy parity incl. `> 2048` ring wrap; `XE_G4DF_BATCH_VERIFY=1` is opt-in approximate).
- **Sparse `26B-A4B` (`#110`, `src/gemma4_mtp.*`):** native BF16 `26B-A4B` Assistant MTP (`--mtp-model <gemma-4-26B-A4B-it-assistant> --mtp-k 1..7`, 4L `H=1024`, tied `262,144` XMX head, shared target KV, XMX LM head + `1024`-row prefill default, `ndiff = 0`).
- **`gemma4_t2_v1` Tier-2 COW prefix cache (`src/gemma4_prefix_cache.hpp`), `--max-concurrent 2..16` & `PrefillAbortGate` (`v0.19.0`):** Tier-2 COW cache is **default ON when no drafter is loaded** (`4.96×` faster `4.8K` restore, `exact = True`). Passing explicit `--prefix-cache` together with `--dflash` / `--mtp-model` fails closed — omit `--prefix-cache` when running a drafter. Multi-slot serving (`--max-concurrent 2..16`) requires resident experts; `PrefillAbortGate` (`#266`) aborts long prefills cleanly in `~0.2–0.3 s` on disconnect or `SIGTERM`.
- **Whole Gemma tool calling:** `src/gemma_tool_format.hpp` across Chat, Messages, and Responses.

## 3. Verified recipes & real-sampling receipts

- **Replay, instrumentation & multi-GPU audit (Thread 5):** `[TS-MBU]` covers every dense linear (`ts_project` in the projection helper), routed experts and `lm_head.exl3`; single-sync in-graph top-K (`topk_s1/s2` + `mass_s1/s2`) is shared with Llama/Inkling-2/LFM3. `SpecAdaptiveBackoff` for dense DFlash keeps the fixed 12%/25% policy: Slot #13 AB/BA showed the break-even `k>=4` policy regressed Gemma-4 dense `-3.3%` (`52.99` vs `54.79 tok/s`, `4.9%` per-draft acceptance, `2.52 ms` draft + batch-verify overhead exceeding the tiny accepted gain), so Gemma-4 was reverted to legacy (`XE_SPEC_BACKOFF_LEGACY=1` remains the shared rollback for the tested LFM3/Cascade-3 paths only). Dense batching (`DenseBatchScheduler v2`, `--max-concurrent 2..16`) records slot-exact multi-slot decode graphs for any active slot subset (not only canonical `0..n-1` slot ids; bounded 256-entry cache, `--no-graph` fallback) so prefix-cache slot reuse does not force eager dispatch (Wave-2 non-canonical slots `{1,2}` after prefix reuse: seeded outputs exact vs base, decode 52.8 vs 52.7 tok/s, neutral); it rejects `--tp`/`--pp`/`--dflash`/`--mtp-k` on Gemma-4 and `--prefix-cache` together with a drafter; `--dflash` is dense-only and `--dflash-k` is `1..7`. `Gemma4Engine` has no `--tp` path — use `--pp auto` only where supported, or single GPU. Graph replay is bypassed under `ts_enabled_`/`ts_decode_` (`XE_G4_TS_DECODE=1`); GPU top-K + mass readback uses one `sync()` and `m1_topk_ready_`/`m1_mass_ready_` cache.

| Hardware | Launch command (`xe-serve serve --model <dir> ...`) | Verified receipt |
|---|---|---|
| `1× B570/B580` (`10–12 GB`) | `--kv-dtype bf16-shared --max-seq 32768 [--dflash <dir> --dflash-k 4]` | Native B580 (`#49`): `12B` `40.8 → 73.2 tok/s` DFlash `K=4` (`6.95 GiB` EXL3 fits `10 GB` B570; B570/B50 speeds unmeasured). |
| `1× B60/B65/B70` (`24–32 GB`) | `--dflash <dir> --dflash-k 4 --kv-dtype bf16-shared --max-seq 32768` *(or `26B-A4B`: `--mtp-model <assistant> --mtp-k 3`)* | Native B70: `12B` XeBit4 (`8.82 GiB` @ `32K`) `52.2` (`4K`) → `48.4` (`32K`) / `64.0–77.3` DFlash-K4; EXL3 `2,423` prefill / `56.8` decode / `88.5 tok/s` DFlash-K4. |
