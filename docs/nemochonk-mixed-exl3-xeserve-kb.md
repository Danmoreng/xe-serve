# Running mixed-bitrate EXL3 NemoChonk packs (Honkware Uncensored 3.12bpw) on xe-serve

> Historical notes on the original Honkware experiments. Current builds preserve the checkpoint bitrates. See the [current Nano EXL3 loader](models/mistral/nemochonk.md#31-nano-exl3-with-per-expert-bitrates) for per-expert rates, memory limits and verification.

Knowledge base for getting `Honkware/NemoChonk-Nano-95B-A7B-Uncensored-exl3-3.12bpw` (and any
cross-layer mixed-bitrate EXL3 NemoChonk pack) loaded and served by xe-serve on Intel Arc
Battlemage (receipt hardware: 1x Arc Pro B65, `bmg_g31`, 31.25 GiB VRAM, 31 GB system RAM,
Fedora, xe-serve v0.19.0 @ `aad02af`, kernel pack v0.19.0).

Target repo: `SergiioB/xe-serve`. Files touched in the final PR: `src/nemochonk_exl3.hpp`,
`src/exl3_repack.hpp`, `src/nemochonk_model.cpp`, `src/qwen4_exl3.hpp`, `kernels/qwen4_exl3.cl`,
`kernels/build_all.sh`, `tests/test_nemochonk_exl3_multigpu_cpu.cpp`, `CHANGELOG.md`, and this KB.
The initial plan needed no kernel changes; the final PR adds the `exl3_mul1_lmhead_dec_b{5,6,7}`
and `dec32` twins so `head_bits=3` packs (e.g. Honkware 2.12) can decode their head.

---

## 1. The pack

### Honkware 3.12bpw — current target (best uncensored option)

`Honkware/NemoChonk-Nano-95B-A7B-Uncensored-exl3-3.12bpw` — uncensored (abliterated) NemoChonk
Nano 95B-A7B, EXL3 `mul1` codebook, quantized by Honkware, base = `OpenUncensored/...`
(truly uncensored, not Preview):

| Property | Value |
|---|---|
| Weight index | 39.76 GiB, 7 shards, 121,679 tensors |
| Top-level bits | 3.12 (weighted average), `head_bits=4`, `vision_bits=6`, `mtp_bits=6` |
| Trunk expert bitrates | **layers 3–5: 3.5 bpw (`bits2=7`)**, all other MoE layers: 3.0 bpw (`bits2=6`) — uniform *within* each layer, mixed *across* layers |
| MTP experts | `mtp.layers.0.ffn.experts.*` trellis `(48,256,96)` → **`bits2=12`** (6 bpw), in `mtp.safetensors` |
| Embedding | plain BF16 `model.language_model.embed_tokens.weight` `[262144, 3072]` — **no** `embed_tokens.trellis`/`.signs` |
| Sidecars | MTP yes, vision yes, PLE/ngram no |
| Disk | 39.8 GiB |

**Load:** needs mixed-bitrate patch (§3) + embed fallback (§2). Target = trunk max b7 → b6→b7 re-encode
of all non-{3,4,5,36,37} trunk layers (~26 of 28), plus MTP b12→b7. Est. 30–60 min high-CPU re-encode.

### Honkware 2.12bpw — tried, rejected (slower re-encode)

`Honkware/NemoChonk-Nano-95B-A7B-Uncensored-exl3-2.12bpw` — **NOT uniform** despite sampling only
b5 layers in an earlier check. Full-layer audit shows: layers 3–5 & 36–37 at **b5**, all other trunk
layers at **b4**. MTP at b8. Downloaded to `<models-dir>/NemoChonk-Nano-95B-Uncensored-exl3-2.12/`
(28 GiB) but abandoned because:

- Target = b5 → b4→b5 re-encode across ~26 of 28 trunk layers (larger quality jump than 3.12's b6→b7)
- ~95+ min re-encode at full parallel CPU, still incomplete when killed
- No quality/speed advantage over 3.12; disk 28 GiB can be reclaimed if desired.

### Other packs in the family (for context)

| Pack | Expert rates | xe-serve status |
|---|---|---|
| Honkware 3.12 (this one) | b6 trunk / b7 layers 3–5 / b12 MTP | needs mixed-bitrate patch (§3) + embed fallback (§2) |
| Honkware 2.12 | b4 trunk / b5 layers 3–5,36-37 / b8 MTP | same patch, target b5; slower re-encode than 3.12 |
| Honkware 2.60 | b5 trunk / b6 layers 3–5,36-37 / b8 MTP | same patch, target b6 |
| Honkware 3.60 | b7 trunk / b8 layers 3–5,36-37 / b8 MTP | same patch, target b8 |
| Honkware 4.12 | b8 trunk / b10 layers 3,37 / b8 MTP | same patch, target b10 |
| WynnD QAD 2.12 | uniform b6 (2.0 bpw), MTP b4 | **works unpatched** (uniform), 26.4 GiB; base = stock censored Preview |
| abliter8-ai GSQ-RCO 2.18/3.16 | per-expert mixed {4,5,6} | needs per-expert geometry; Preview base (censored) |
| turboderp Preview-exl3 | — | repo has README only, no weights |
| samurai-hps / abliter8 `.basalt` | — | Basalt engine format, NVIDIA Blackwell (sm_120/121) only |
| IndrasMirror XQ-EXL3-Uncensored | — | `.xolotl` container, no safetensors / no `quantization_config.json` |

### HF search result: no drop-in uncensored uniform pack exists

Exhaustive search of HuggingFace for `NemoChonk EXL3 uncensored` (6 query variants, 50 results each)
returned exactly 8 EXL3 uncensored repos — all Honkware (mixed-bitrate, needs re-encode). The only
non-Honkware EXL3 uncensored hit (`IndrasMirror XQ-EXL3-Uncensored`) ships no `quantization_config.json`
and no safetensors (`.xolotl` container), so it fails the quant-finder codebook gate. Every uncensored
EXL3 `mul1` pack on HF is mixed-bitrate; the host-side trellis re-encode (§3) is **unavoidable**.
The 3.12 pack is the best of them: smallest re-encode jump (b6→b7) and already on disk.

## 2. Failure #1 — missing `embed_tokens.trellis` (already fixed upstream-able)

`nc_exl3_attach_dense` (`src/nemochonk_exl3.hpp`) hard-requires the EXL3-quantized embedding
(`model.language_model.embed_tokens.trellis` I16 `[vocab, words]` + `.signs` F16 `[dim]`).
Honkware stores the embedding as a plain BF16 matrix instead:

```
Error: Missing tensor in safetensors: model.language_model.embed_tokens.trellis
```

Fix — fall back to the plain tensor when the trellis pair is absent (`SafetensorsStore::has`
exists, `src/safetensors.hpp:113`):

```cpp
// src/nemochonk_exl3.hpp, nc_exl3_attach_dense, embedding block
if (st.has("model.language_model.embed_tokens.trellis")) {
    // ... existing trellis path unchanged ...
} else {
    // Packs that store the embedding as raw BF16/F16 (Honkware Uncensored, GSQ-RCO) instead of trellis.
    nc_exl3_add_plain(st, "tok_embeddings.weight", "model.language_model.embed_tokens.weight",
                      {c.vocab_size, c.dim});
}
```

## 3. Failure #2 — `experts with mixed bitrates` (fail-closed)

> **Superseded:** the final implementation keeps every layer at its native bitrate with per-bit-pair
> kernel sets and compact tier pools (§7g/§8); the uniform-target re-encode below is retained as the
> earlier approach and why it was abandoned.

```
Error: NemoChonk EXL3: experts with mixed bitrates ('model.language_model.layers.3.ffn.experts.0.')
```

`nc_exl3_expert_layout` (`src/nemochonk_exl3.hpp:224`) seeds one `NcExl3ExpertLayout` from the
first expert of the first MoE prefix (MTP is listed first, tag 9999) and fail-closes on any
difference. Honkware trips it at trunk layer 3 (b7 vs MTP b12, and later b6 layers).

### Why the layout must be uniform

- One expert record `[w1 | w1s | w2 | w2s]` is shared by **all** experts of the model
  (`NcExl3ExpertLayout` comment, `nemochonk_exl3.hpp:213`); the tier pool allocates one slab
  with one slot stride (`nemochonk_model.cpp` ~8280: `d.tier.w1_slab = rt.alloc_device(slots * w1_b)`).
- The non-slab routed-MoE decode kernels specialize on bitrate at compile time
  (`EXL3_DEFINE_MOE_DEC(exl3_mul1_moe_dec_b6, 12, ...)` etc., `kernels/qwen4_exl3.cl:5262+`)
  and index slots as `W_e = W_base + e * total_rows * N` with
  `total_rows = (K>>7) * ROWS_PER_BLK`, `ROWS_PER_BLK = 2*bits2` — the inter-slot stride is
  therefore a function of the kernel's compile-time bits. Mixed strides in one slab would
  desynchronize slot pointers.
- Scales (`w1s`/`w2s`, `(L+I)*2` bytes) are bitrate-independent; only the packed `w1`/`w2`
  sizes and the kernel bitrate vary.

### Chosen solution: uniform target geometry + host-side trellis re-encode

Re-encode every expert whose `bits2` differs from a single target into the target's raw-trellis
geometry at load time, then everything downstream (pack, slots, kernels) is the stock uniform path.

**Target bits** = max `bits2` over *trunk* MoE prefixes (skip `mtp.` prefixes): b7 for Honkware
3.12 (layers 3–5 are 3.5 bpw). MTP (b12) is **down-repacked** to the trunk geometry so the draft
head shares the slot size. b7-uniform beats b12-uniform on this hardware:

- slot ≈ 2.64 MiB (b7) vs 4.52 MiB (b12) → with ~24 GiB VRAM for experts + 15 GiB host tier,
  ~14,700 of 14,848 experts resident (≈99%) vs ~59% at b12;
- 41% less weight traffic per expert decode (14 vs 24 rows per 128-row block).

Cost: the MTP draft head runs at 3.5 bpw instead of 6 — expect lower draft acceptance than the
stock MTP receipt, still far above no-MTP.

### Trellis format facts needed for the re-encode

- Raw HF trellis per projection: `[K/16, N/16, 8*bits2]` I16. Honkware w1 (L→I = 768→4096):
  b6 tiles `(48,256,48)`, b7 `(48,256,56)`, MTP `(48,256,96)`.
- A 16×16 tile is `4*bits2` u32 words (`words[w] = tile[2w] | tile[2w+1]<<16`,
  `exl3_decode_tile16_fast`, `qwen4_exl3.hpp:851`), i.e. a circular bitstream of
  `nbits = 128*bits2` bits.
- Bit positions per weight: `exl3_bit_end_positions(bits2)` (`qwen4_exl3.hpp:800`) —
  even `bits2`: uniform `k = bits2/2` bits/weight, `ends[j] = (j+1)*k`;
  odd `bits2`: `ka = bits2/2` plus one fractional bit where `kExl3FracMask (0xAAAA)` is set.
  Field width of weight j: `k_j = ends[j] - (j ? ends[j-1] : 0)`.
- Each weight is decoded from a 16-bit window starting at `start_j = ends[j] - 16` (wrapped
  mod `nbits`): `exl3_make_bit_windows` (`qwen4_exl3.hpp:827`). Window stream-bit mapping:
  window bit `15-t` ↔ stream bit `start_j + t`; stream bit `p` lives at
  `words[p>>5]` bit `31-(p&31)` (MSB-first within each u32).
- mul1 codebook (`qwen4_exl3.hpp:222`):
  `lut[state] = f16((1024 + bsum(state * kExl3Mul1Const)) * kExl3CMul1F32 + kExl3DMul1F32)`,
  `bsum` = sum of the four bytes of the 32-bit product, 65,536 entries, shared by all bitrates.
  It is a *hash-like* function of the whole 16-bit window — neighbour bits leak in — so there is
  no "same code at a different offset" shortcut: re-encode must search for the dst window whose
  LUT value is nearest the source-decoded float.

### Re-encode algorithm (per projection, per 16×16 tile)

1. Decode source tile: `exl3_decode_tile16_fast(src_tile, 4*src_bits2, win_src, lut, tile_out, 16)`;
   stream-order value `dec[j] = tile_out[exl3_tensor_core_perm()[j]]`.
2. Zero the dst bitstream (`4*dst_bits2` u32 words).
3. Sweep `j = 0..255` (repeat until no candidate changes, ≤ 8 sweeps; windows wrap, so weights
   0/1 depend on the tail of 254/255 — sweeps converge):
   - `start = ends[j] - 16` (wrap `+= nbits`); extract the current high `16-k_j` window bits
     into `win` (mask off the low `k_j` field bits).
   - Candidate codes `c ∈ [0, 2^{k_j})`: value `lut[(win | c)]`. Pick `c` minimizing
     `|value - dec[j]|`. (Fast path: precompute per-field-width `k` a table of sorted
     `(value, code)` rows — one row per high-bit pattern, `2^{16-k}` rows × `2^k` entries,
     built once; then a 6-step binary search per weight.)
   - Write the full 16 window bits back at `start..start+15`.
4. Emit dst tile u16s: `dst[2w] = words[w] & 0xFFFF`, `dst[2w+1] = words[w] >> 16`.
5. Hand the re-encoded raw trellis (`[K/16, N/16, 8*dst_bits2]`) to the existing
   `exl3_pack_supertile_into(..., dst_bits2, ...)`; slot offsets stay at the uniform (target) sizes.

Error per weight ≤ half the dst-codebook level spacing — orders of magnitude below the source
quantization step, so b6/b7 experts survive the b7 target essentially intact; MTP b12→b7 is a
real (intended) downgrade of the draft head only.

### Code changes

**`src/qwen4_exl3.hpp`** — add after `exl3_decode_tile16_fast` (~line 875):

```cpp
// Nearest-candidate rows for EXL3 re-encode: for field width k, row `high` holds the
// 2^k LUT values of windows (high << k) | c, sorted by value with their codes.
struct Exl3NearestRows {
    int k = 0, width = 0;
    std::vector<float> vals;     // [2^(16-k) rows][width]
    std::vector<uint16_t> codes; // same layout
    uint16_t nearest(int high, float x) const {
        const float* v = &vals[(size_t)high * width];
        int lo = 0, hi = width - 1;
        while (lo < hi) { const int mid = (lo + hi) >> 1; if (v[mid] < x) lo = mid + 1; else hi = mid; }
        int best = lo; float bd = std::fabs(v[lo] - x);
        if (lo > 0 && std::fabs(v[lo - 1] - x) < bd) --best;
        return codes[(size_t)high * width + best];
    }
};
inline const Exl3NearestRows& exl3_nearest_rows(int k) { /* static cache per k in 1..8, mutex-guarded build */ }

// Re-encode one raw EXL3 trellis [K/16, N/16, 8*src_bits2] u16 into [K/16, N/16, 8*dst_bits2].
inline void exl3_repack_trellis_bits2(const uint16_t* src, int K, int N, int src_bits2, int dst_bits2,
                                      std::vector<uint16_t>& dst);
```

(The sweep/insert logic is exactly §3 steps 1–5; `k_j` from `exl3_bit_end_positions(dst_bits2)`,
windows via the same start/wrap convention as `exl3_make_bit_windows`.)

**`src/nemochonk_exl3.hpp`**:

```cpp
// nc_exl3_expert_layout: replace the seed+fail-closed loop with a trunk-max target.
NcExl3ExpertLayout y;
for (const std::string& p : hf_moe_prefixes) {
    const bool is_mtp = p.rfind("mtp.", 0) == 0;
    for (int e = 0; e < c.num_experts; ++e) {
        const std::string b = nc_exl3_expert_base(p, e);
        const int b1 = nc_exl3_linear(st, b + "w1", L, I).bits2;
        const int b2 = nc_exl3_linear(st, b + "w2", I, L).bits2;
        if (is_mtp) continue;                      // draft head follows the trunk geometry
        if (b1 > y.bits1) y.bits1 = b1;
        if (b2 > y.bits2) y.bits2 = b2;
    }
}
// (sizes below unchanged; they now describe the target geometry)

// nc_exl3_pack_expert: re-encode sub-target experts before packing.
inline void nc_exl3_pack_expert(const SafetensorsStore& st, const NemoChonkConfig& c, const std::string& base,
                                uint8_t* w1, uint8_t* w1s, uint8_t* w2, uint8_t* w2s,
                                int target_bits1 = 0, int target_bits2 = 0) {
    const NcExl3Linear a = nc_exl3_linear(st, base + "w1", L, I), d = nc_exl3_linear(st, base + "w2", I, L);
    const int t1 = target_bits1 > 0 ? target_bits1 : a.bits2;
    const int t2 = target_bits2 > 0 ? target_bits2 : d.bits2;
    std::vector<uint16_t> r1, r2;
    const uint16_t *p1 = a.trellis, *p2 = d.trellis;
    if (a.bits2 != t1) { exl3_repack_trellis_bits2(a.trellis, a.K, a.N, a.bits2, t1, r1); p1 = r1.data(); }
    if (d.bits2 != t2) { exl3_repack_trellis_bits2(d.trellis, d.K, d.N, d.bits2, t2, r2); p2 = r2.data(); }
    exl3_pack_supertile_into(p1, a.K, a.N, t1, reinterpret_cast<uint32_t*>(w1), 1);
    exl3_pack_supertile_into(p2, d.K, d.N, t2, reinterpret_cast<uint32_t*>(w2), 1);
    // scale memcpys unchanged
}
```

**`src/nemochonk_model.cpp`** — pass the layout bits at both pack sites
(resident path ~7503, tier path ~7596):

```cpp
nc_exl3_pack_expert(st, cfg, base, r, r + y.w1, r + y.w1 + y.w1s, r + y.w1 + y.w1s + y.w2,
                    y.bits1, y.bits2);
```

Both sites already run experts on a thread pool; the re-encode stays serial per expert
(tiles are independent if nested parallelism is ever wanted).

### Kernel availability (verified in `kernels/qwen4_exl3.cl`, pack v0.19.0)

- decode: `exl3_mul1_moe_dec_b{4,5,6,7,8,10,12}` ✓ (b7 at :5265)
- prefill f16: `exl3_mul1_moe_pre_f16_b{4..12}` ✓ (b7 at :6608); `pre_i8`/`pre_raw` stop at b10
  and are `try_get_kernel` (nullable) — b7 target keeps the f16 path, no regression.
- `exl3_moe_valid_bits2(7)` ✓.

## 4. Launch recipe (B65, 31 GB RAM)

```bash
# one-time: pinned-host tier needs unlimited memlock
printf '%s soft memlock unlimited\n%s hard memlock unlimited\n' "$USER" "$USER" \
  | sudo tee /etc/security/limits.d/99-memlock.conf
# re-login, then:
ulimit -l unlimited

# kill the llama.cpp fallback server first (it holds ~21 GB RAM):
pkill -f 'llama-serve[r]'

<xe-serve-build>/xe-serve serve \
  --model <models-dir>/NemoChonk-Nano-95B-Uncensored-exl3-3.12 \
  --moe-host-gb 15 --mtp-k 3 \
  --moe-hot-profile ~/.cache/xe-serve/nano95b.nchp \
  --max-seq 131072 --port 8000
```

- `--moe-host-gb 15` leaves ~10 GB for the OS/KV with llama-server dead; the B70 receipt used 42
  on 123 GiB RAM — scale down, expect NVMe (Gen3 x4, ~2.4 GB/s) to serve the coldest experts.
- `doctor` warnings to clear: `RLIMIT_MEMLOCK` (above), `vm.max_map_count` (already fine).
- Load time with re-encode: minutes (14,848 experts × w1+w2 nearest-window search, multithreaded
  across experts by the existing pack pools).

## 5. Expected / measured performance

Reference receipts (xe-serve `docs/HARDWARE-SETUP-GUIDE.md`, single B70, same EXL3 tier family):
~80 t/s serial, 99–117 t/s MTP-K2, 2,079–2,968 t/s prefill. B65 is the smaller sibling
(31.25 GiB VRAM vs 32+); with ~99% expert residency expected within ~20–30% of B70 numbers.

llama.cpp comparison on the same box (Qwen4-35B-A3B GGUF, tuned): 1,396 t/s pp / 36.7 t/s tg.
NemoChonk 95B-A7B should beat tg decisively (7B active, 2.6 MiB/expert slots) while prefill
stays in the same 1–3k t/s class.

| Config | pp t/s | tg t/s | MTP accept | Notes |
|---|---|---|---|---|
| B65, b7-uniform, MTP-K3, host 13 GiB | 61.3 | 61.7 | 54.4% | 3×64-token greedy requests; 957 NVMe-overflow experts |
| B65, b7-uniform, no MTP | | | — | serial baseline |

## 6. Gotchas checklist

- [ ] **Stream wrap-around:** weights with `ends[j] < 16` (4 per tile: j=0..3 for odd bits2) have windows
      that wrap past the tile-stream end — wrap `p >= nbits → p -= nbits`, and use alternating
      forward/reverse sweeps so they see their final tail neighbours (forward-only order oscillates).
- [ ] **Nearest-row indexing:** rows are indexed by `ctx >> k` (ctx carries the high bits already
      shifted up by k), not `ctx` — indexing by raw ctx overruns the 65536-entry table.
- [ ] **In-place perm sort:** when sorting (value, code) rows via an index permutation, gather through a
      temp buffer; overwriting the source arrays while the index still references them corrupts rows.
- [ ] **Row-limited error is intrinsic:** with k=3 fields (b6/b7 targets) a row holds only 8 hash-like
      candidates — b6→b7 re-encode averages ~0.20 absolute error (values span ~±2.5). Prefer uniform
      trunk packs (e.g. 2.12: trunk b5, only MTP re-encoded) when load time matters.
- [ ] `embed_tokens.trellis` fallback (§2) — Honkware/GSQ-RCO packs ship a plain BF16 embedding.
- [ ] Layout target = trunk max, MTP excluded (§3) — otherwise b12 geometry doubles every slot.
- [ ] Re-encode sweeps: wrap-around means weights 0/1 lag one sweep; iterate to stability.
- [ ] `exl3_nearest_rows` table keyed by field width `k` (b7 target needs k=3 and k=4 rows).
- [ ] Stream bit order is MSB-first within u32 words — mismatched order yields hash-garbage
      weights that still "load" fine (no crash, nonsense output). Verify with a short generation
      before benchmarking.
- [ ] `pkill -f 'llama-serve[r]'` bracket trick avoids self-match when the pattern appears in
      the killer's own command line.
- [ ] memlock: pre-relogin sessions have `ulimit -l` = 8 MiB → pinned host tier fails; the
      limits.d file above needs a fresh login (or run under sudo, root has unlimited).

---

## 7. Session log (Dec 26 2026)

### 3.12bpw relaunch — in progress

- Kill Firefox (~6 GiB RSS) to free RAM before launch; `free` must show ≥ ~13 GiB free
  (check needs `available ≥ x3_host_b + 4 GiB` = 15.78 + 4 ≈ 19.8 GiB; `mem_available_bytes()`
  tracks `MemAvailable` which includes reclaimable cache).
- Launcher reverted: `MODEL=.../exl3-3.12`, `--moe-host-gb 15` (was `--moe-host-gb 4` for the
  abandoned 2.12 run).
- `kernels/qwen4_exl3.cl`: added `exl3_mul1_lmhead_dec_b{5,6,7}` + `dec32` twins; bumped
  `build_all.sh` counts 197→203 (main stem) and 102→105 (decode128 stem); both pass
  0-spill + exact-count gates on bmg_g31 (203/203, 105/105). After the 2026-12-29 rebase onto
  `main` (v0.20.0), the merged counts are **204/204** (main stem) and **109/109** (decode128 stem),
  0 B spill on both `bmg_g21` and `bmg_g31` (see §8).
- `pkill -f "build/xe-serve[r]"` bracket trick — the non-bracket pattern self-matches and kills
  the caller's own shell (exit 143).
- Launcher without a TTY `exec`s `konsole --hold -e bash "$SCRIPT"`; output also tees to
  `serve.log`.
- Process PID 47808 started at 14:00, passed the 3-tier hardware map line, in b6→b7 re-encode
  phase (~970% CPU across ~10 threads). Expected 30–60 min before `:8000` binds.
- Next steps after load: smoke-test chat completion on :8000, verify MTP acceptance, bench vs
  llama.cpp Qwen4 baseline (1396 pp / 36.7 tg), fill receipt table (§5), restore llama-server.


### 7b. Re-encode slowness — root cause, two fix attempts, and the errors found

**Symptom.** The 3.12bpw launch (PID 47808) sat in the b6→b7 re-encode for 5+ hours at
~980% CPU with no output. `sudo cat /proc/47808/io` showed 45 GB read (the model shards),
no disk thrash; RSS stable ~2.7 GB (VmHWM 6.2 GB); no `EXL3 experts loaded` line. The
"load is just slow" theory (30–60 min) was wrong.

**Root cause — mutex serialization (found with gdb).**
```
sudo gdb -p 47808 -batch -ex 'thread apply all bt' > /tmp/xe-serve-stacks.txt
```
Backtrace showed 10+ pack threads blocked in `__lll_lock_wait → pthread_mutex_lock →
exl3_nearest_rows(int)`; only one thread was actually inside
`exl3_repack_trellis_bits2`. In `src/qwen4_exl3.hpp`, `exl3_nearest_rows(k)` took a
`static std::mutex` around the *whole* lookup/build, so every `exl3_nearest_code()` call
on every thread serialized on one mutex. Throughput was effectively 1 core:
~12 experts/min (0.2/s) → 14848 experts would take ~20 h single-threaded (5 h observed).

**Fix attempt #1 (broken — do not repeat).** Wrote `exl3_prewarm_nearest_rows()` and
`exl3_nearest_rows()` as two inline functions, each with its **own** `static` cache,
mutex and `prewarmed` flag. Compiled fine. On relaunch the gdb sample still showed all
threads inside `exl3_nearest_rows` — prewarm had filled a *private* copy and set a
*private* flag; the hot function's statics were untouched.
**Lesson:** function-local `static`s are shared across TUs for one inline function (ODR),
but NOT between two different functions. Shared state must live in a common struct
singleton (or file-scope statics).

**Fix #2 (working).** `Exl3NearestRowsState { array<Exl3NearestRows,9> cache; mutex mu;
atomic<bool> prewarmed; }` returned by `exl3_nearest_rows_state()` (one function-local
static). `exl3_prewarm_nearest_rows({3,4})` builds k=3 (b7 fields) and k=4 under the
mutex, then release-stores `prewarmed`. Fast path in `exl3_nearest_rows`: acquire-load
`prewarmed && t.k == k` → return with **no lock**; otherwise mutex-guarded build.
Prewarm is called at both pack sites in `src/nemochonk_model.cpp`
(`x3_load_experts_resident`, `x3_load_experts`) before threads spawn.

**Measured result.** Serialized ~0.2 experts/s → prewarmed parallel ~2.8–5 experts/s
(~25×), 14848-expert ETA ≈ 1.4–1.5 h (was 5 h+ and still going).

**Progress / timing instrumentation (the "no visibility" error).**
- Tier path (`x3_load_experts`): prints every 256 experts
  `EXL3 pack progress: N/14848 experts (R experts/s, ETA s)`.
- Resident path (`x3_load_experts_resident`): per-layer line
  `EXL3 layer <name> packed: N experts, X s (est remaining)` + final
  `EXL3 experts loaded ... total (s/expert)`.
- **Must `fflush(stdout)` after every line.** The launcher pipes stdout through `tee -a
  serve.log`; glibc makes a pipe block-buffered (4 KiB), so the first progress lines sat
  invisible until the buffer filled. First attempt showed a 0-byte `serve.log` while the
  process burned 900% CPU. Flushing fixed it; live progress is now visible in
  `serve.log`.

**Disk cache for repacked weights (conversion runs once).**
- Location: `~/.cache/xe-serve/exl3-packed/{key}_{bits1}_{bits2}.bin`
  (key = `ExpertTierPool::make_key(layer_tag, e)`; e.g. `42945377992818_7_7.bin`),
  ~2.64 MiB per expert.
- Both pack paths: `exl3_pack_cache_load()` → on miss `nc_exl3_pack_expert()` then
  `exl3_pack_cache_save()`. Restarts reuse everything already packed (120 experts
  survived the crash/restart and were reused; effectively master weights cached on disk).
- Caveats: key has no model hash — clear the dir if you change checkpoints; write is
  not atomic (tmp+rename would be the production hardening).

**Other errors / confusions in this stretch.**
- **Name mix-up:** status messages said "Honkway 3.12bpw"; the model is **NemoChonk**
  (`NemoChonk-Nano-95B-Uncensored`), quantized by **Honkware**. Path is
  `<models-dir>/NemoChonk-Nano-95B-Uncensored-exl3-3.12` (verified `quantization_config.json:
  bits 3.12, quant_method exl3, codebook mul1`). No wrong file was ever loaded.
- **Vanished process:** the PID 80252 relaunch vanished silently (empty log, no core,
  no OOM in dmesg). dmesg showed a system reboot at 09:01; the launcher runs inside
  `konsole --hold -e bash …`, so closing the konsole window kills the whole tree. If
  the load must survive, launch detached without konsole (or use `tmux`).
- Machine had 22 GiB available at relaunch (`free -g`), passing the RAM-tier gate
  (`available ≥ 15.78 + 4 ≈ 19.8 GiB`).

**Current run (verified with fix #2):** xe-serve PID 99468, 3.12bpw, `--moe-host-gb 15
--mtp-k 3`, 14848 local experts incl. MTP layer, progress visible:
`256/14848 (5 experts/s, 2668 s)` then ~2.8 experts/s sustained; cache grew 324→408
in 30 s at 796% CPU, RSS ~5 GB.

## 7c. Kernel improvement plan (separate doc)

Detailed, measurement-first plan for tuning xe-serve kernels for this model (b7 MoE decode DO_PF /
K-slice geometry / n_tok=1 fast path, lm_head b8 + EXL3-derived Q4_0 shadow draft head, prefill
`pre_raw_t256` vs `pre_i8` vs `pre_f16`, tier/slab policy, native b12 MTP slot option, validation
gates, risks) lives in `docs/nemochonk-xeserve-kernel-improvement-plan.md` (not committed; local plan only). Plan only — no
kernel changes applied as of 2026-12-26.

Correction recorded during plan write-up: `lm_head_mtp_i4` (Q4_0 g32 shadow, ~226 MiB) is only built
in `upload_i8_row_linear_sharded` for non-EXL3 heads with `tp > 1`; on this single-GPU EXL3-head
model it is null, so every MTP draft step also runs the full `exl3_mul1_lmhead_dec_b8` (402 MB).

## 7d. First full pack completion (14848/14848) → startup failures and diagnosis (2026-12-26 night)

Packing finally finished in **4575.1 s** (all 14848 cache files present, 39 GiB in
`~/.cache/xe-serve/exl3-packed/`, `_7_7.bin` uniform b7). Server printed:
`[nemochonk] EXL3 experts loaded: 8882 in VRAM, 5966 in RAM, no usage profile, 4575.1 s`
and `pp=1 | gpu0[Intel Arc Pro B65] blocks=0..40 3-tier-lru dense=fp8 weights=26.93GiB
kv=0.92GiB mtp=on | mtp_k=3` — **then exited with an error** (no server on :8000).
Note `serve.log` is piped through `tee`, so stdout is block-buffered: the real error is
printed to stderr (unbuffered) but the progress lines are flushed only at process exit;
ordering in the log is misleading. Always wrap debugging runs with `stdbuf -oL -eL` or
look at the last `Error:` line, not the last stdout line.

### Failure A — vision tower host-tier pinned allocation refused
Error lines (stderr, actual order after `pp=1 ...` stdout line):
```
[L0] warning: pinned host allocation of 3120.23 MiB refused by the 4096 MiB (4.00 GiB)-headroom budget (used=16416.38 MiB, initial-available=25230.50 MiB, current-available=3775.75 MiB; override with XE_HOST_PIN_HEADROOM_MB=<MiB>)
Error: pinned host allocation of 3271802880 bytes refused: host memory budget requires 4096 MiB (4.00 GiB) of MemAvailable headroom (override with XE_HOST_PIN_HEADROOM_MB=<MiB>)
```
Root cause: the checkpoint contains a vision tower (`vision_config`: 30 layers, hidden 2048,
intermediate 6144, patch 14 → `lay_elems * 2 * 30` = **3,271,802,880 bytes = 3120.23 MiB**).
Vision is enabled by default; with default residency (RAM, `resident_weights == false`) it
allocates `d.layers_host = rt.alloc_host(d.host_bytes, 4096)` in `urt/nemochonk_vision.cpp`
after the 15.25 GiB MoE RAM tier is already pinned (~16.4 GiB pinned total), leaving only
~3.7 GiB MemAvailable — below the 4 GiB headroom budget, so `alloc_host_impl` throws and
`main` exits. (Not needed for text chat.)
Fix applied to `launch-nemo-xeserve.sh`: add **`--no-vision`** to `SERVE_ARGS`.
`--vision-residency cpu` is rejected for NemoChonk; device residency would need 3.12 GiB
extra VRAM we do not have (weights already 26.93 GiB of 31.25 GiB).

### Failure B — fail-closed RAM tier check ignores `--moe-host-gb` (EXL3 path)
After `--no-vision`, startup still aborted before loading any expert:
```
Error: NemoChonk EXL3: the RAM tier needs 15617 MiB of pinned memory plus 4 GiB headroom (fail-closed)
[nemochonk] EXL3 experts (gpu0 blocks=0..40 ep=0/1): 14848 of 2.64 MiB; VRAM 9180 slots (23.70 GiB), RAM 15.25 GiB pinned (available 19.0 GiB)
```
Tried `--moe-host-gb 13` in the launcher: **same error, same 15.25 GiB pinned line**.
Root cause in `src/nemochonk_model.cpp` (~lines 8338–8400):
- `main.cpp` sets `po.host_budget_bytes = (uint64_t)(moe_cache.host_gb * 1 GiB)` from
  `--moe-host-gb`, which feeds `opt.expert_host_bytes` (lines 9605/9676).
- But the EXL3 branch sizes the tier with `nc_exl3_plan_tiers(...)` and uses
  `x3_host_b = x3_plan.host_bytes` (= `host_slots * host_slot_bytes`, here 15617 MiB =
  5966 slots × 2.644 MiB) for the fail-closed check:
  `if (opt.host_tier_disabled || avail_kb * 1024ULL < x3_host_b + (4ULL << 30)) throw ...`.
- `d.tier.host_slots = x3 ? x3_plan.host_slots : (eff_host_b / hslot_b)` — the
  `--moe-host-gb` budget (`eff_host_b`) is **only used in the non-x3 branch**. So for EXL3
  NemoChonk, `--moe-host-gb` has no effect on sizing or on the check.
- The check compares *current* MemAvailable (`avail_kb` from `mem_available_bytes()`) and
  needs ≥ 15617 MiB + 4096 MiB = **19,713 MiB (19.25 GiB) free** at startup. On this 31 GiB
  box with normal desktop apps (firefox ~1.5 GiB, java /app.war ~2.3 GiB, opencode, etc.)
  `free -h` reports ~21 GiB available, but during the check (shortly after tokenizer + cuda
  module load / page cache churn) it read **18.8–19.0 GiB** — misses the threshold by
  ~0.25–0.45 GiB and fails closed. After exit `free` shows ~21 GiB available.

### Not fixed yet / options (next steps)
1. **Code fix (clean, recommended)**: make the EXL3 path honor `opt.expert_host_bytes`
   (`--moe-host-gb`): cap `host_slots = min(x3_plan.host_slots, (expert_host_bytes - stage_res)/hslot_b)`
   (and `host_bytes` accordingly) and use that capped value in the `x3_host_b` print + fail
   check. Then `--moe-host-gb 13` (or 12) pins ~13 GiB and needs ~17 GiB available — passes
   with current desktop memory, at the cost of ~500–1000 more experts in the NVMe tier.
   Requires rebuilding `xe-serve` (C++ only; kernels unchanged).
2. **Quick no-code workaround**: free ≥0.5–1 GiB RAM before launch (close firefox/java or
   anything non-essential) so MemAvailable stays >19.25 GiB at the check; keep
   `--moe-host-gb 15`/`--no-vision`. Fragile (depends on desktop load at launch instant).
3. `XE_HOST_PIN_HEADROOM_MB=<MiB>` only changes the pin-budget headroom (Failure A), not the
   hard-coded `4ULL << 30` in the EXL3 fail-closed check (Failure B), so it cannot fix B.

### Current state after these attempts
- No `xe-serve` running; `:8000` not bound; llama.cpp fallback `:8080` was killed by the
  launcher and is also not running (restore with `launch-llama-server.sh`).
- `launch-nemo-xeserve.sh` currently has `--moe-host-gb 13 --mtp-k 3 --no-vision`
  (the `13` is currently ineffective due to Failure B until the code fix is applied).
- Pack cache is complete and warm: reload from disk cache skips trellis re-encode (load only
  reads 39 GiB of cache files and packs into host/VRAM); no packing delay expected on retry.
- Two stale `konsole --hold` windows (PIDs 99413, 122680, 128763 trees) from the failed
  attempts may still be open on the desktop; harmless.

## 7e. Fixes applied (2026-12-26 late): host-budget clamp, NVMe overflow tier, cache repair, launcher

### 1. EXL3 honors `--moe-host-gb` (pinned RAM cap)
- `src/nemochonk_exl3.hpp` `nc_exl3_plan_tiers(...)`: new trailing arg `host_budget_bytes = 0`.
  When `!host_tier_disabled && host_budget_bytes > 0 && ram_experts > 0`, it reserves the
  double-buffered prefill stage (`2 * stripe_cap * host_slot_bytes`) and caps
  `host_slots = (host_budget - stage) / host_slot_bytes` (never above the old
  `ram_experts + kNcExl3SpareHostSlots`). `host_bytes = host_slots * host_slot_bytes`.
- `src/nemochonk_model.cpp` init passes `opt.expert_host_bytes` into the planner and prints
  `... RAM X GiB pinned (N experts), NVMe M (available A GiB)`. `--moe-host-gb 13` on this
  model (9180 VRAM slots in the current config) → **4871 host slots = 12.74 GiB** pinned slot
  bytes + 257 MiB stage ≈ 13 GiB, check needs 13 + 4 = 17 GiB available (observed 18.8 ✓),
  leaving **957 experts on NVMe** (~5.8% of 14848). Default 16 GiB budget does not clamp this config.
- Launcher `launch-nemo-xeserve.sh` now uses `--moe-host-gb 13 --mtp-k 3 --no-vision`,
  and wraps `xe-serve` (both branches) with `stdbuf -oL -eL` so progress/errors through
  `tee -a serve.log` are line-buffered (no more misleading ordering).

### 2. NVMe overflow tier enabled for EXL3
- `ExpertTierPool::disk_overflow` flag (set in `x3_load_experts` when `n_cold > 0`):
  - `require_resident()` and `alloc_host_slot_unprotected()` no longer fail-closed when the
    overflow tier is active; host slots fall back to LRU host eviction and VRAM victims without
    a RAM slot are simply dropped (their data is re-readable from the cache file).
  - `x3_load_experts`: `nv = min(total, main_slots)`, `nh = min(nh_needed, host_slots - keep_free)`
    with `keep_free = min(kNcExl3SpareHostSlots, host_slots)`, `n_cold = nh_needed - nh`.
    Cold experts are ensured to exist in the repack cache (parallel pack if missing).
  - For `n_cold > 0`, a cache-file fd pair (`O_RDONLY` + `O_DIRECT`, 2×14848 = 29,696 fds;
    `ulimit -n` is 524288) is appended to `tier.shard_fds/shard_direct_fds`, and every expert's
    `moe.disk[e]` is filled with the padded piece offsets (`piece_off[0..3]`, all 4 KiB aligned
    so `loc_heads` and O_DIRECT are zero-head). Existing generic NVMe paths handle the rest:
    `begin_decode_waves`/`finish_decode_waves` for decode, and the stripe paths
    (`forward_stage` / `forward_stage_wide_3tier`) for prefill with `x3_run_tiles`.
  - Load line now prints `%d in VRAM, %d in RAM, %d on NVMe, ...`.
- New CPU test checks in `tests/test_nemochonk_exl3_multigpu_cpu.cpp` (host-budget clamp after
  stage reserve, roomy budget unchanged); PASS.

### 3. Pack-cache format bug found and repaired (important)
- Earlier cache patch saved/loaded only `y.total()` = 2,771,968 B from the **padded** host-slot
  buffer (`piece_off[3]+piece_cap[3]` = 2,809,856 B). The saved files held the padded prefix:
  valid w1, w1s and first 1,367,040 B of w2, but were **missing the last 9,216 B of packed w2
  and the whole w2s piece (suh 8192 + svh 1536 = 9728 B)**. So the 4575 s run loaded fine in
  memory, but any restart from cache would have had garbage w2 tail/w2s (never hit because the
  RAM-tier check aborted first). Caught during the fix.
- Canonical cache layout is now the **full padded host-slot record** (2,809,856 B):
  - `exl3_pack_cache_geom(w1,w1s,w2,w2s)` (piece offsets/caps/slot_bytes),
  - `exl3_pack_cache_load` rejects files whose size != `slot_bytes` (forces re-pack),
  - `exl3_cache_slot_to_record` converts to the resident path's tight record,
  - `x3_load_experts` loads/saves the whole padded slot; on miss it zeroes + packs into the slot
    then saves.
- Repaired all **14,848** existing files in place (append-only, 85 s) using
  `/tmp/repair_exl3_pack_cache.cpp`: partial re-encode of only the last 128-row K block
  of w2 (tk 248..255 = 3.1% of w2 tiles) to compute rows 11..13 of supertile block 31 (the
  missing 9,216 B), zero pads (8192 + 10752 B), raw `w2.suh`/`w2.svh`. `--selftest` compared the
  computed tail against a fresh full `nc_exl3_pack_expert` padded pack on 24 experts spanning
  MTP b12, native b7 and b6 sources: all **OK**. Cache is now 39.8 GiB (≈160 KB/seed more per file).

### 4. Build + launch results
- Rebuilt only `xe-serve` via `ninja -C build xe-serve` (kernels untouched; no .cl rebuild).
- Server PID **138644** started 21:22:46 from `konsole --hold … launch-nemo-xeserve.sh`:
  ```
  [nemochonk] EXL3 experts (gpu0 blocks=0..40 …): 14848 of 2.64 MiB; VRAM 9180 slots (23.70 GiB), RAM 12.74 GiB pinned (4807 experts), NVMe 957 (available 18.8 GiB)
  [nemochonk] EXL3 experts loaded: 9084 in VRAM, 4807 in RAM, 957 on NVMe, no usage profile, 28.6 s
  [nemochonk] pp=1 | gpu0[Intel(R) Arc(TM) Pro B65 Graphics] blocks=0..40 3-tier-lru dense=fp8 weights=27.46GiB kv=0.92GiB mtp=on | mtp_k=3
  [NcVision] Disabled (--no-vision)
  [http] Listening on http://127.0.0.1:8000 …
  ```
  So a warm restart from the repaired cache takes **28.6 s** (pack progress ~600–790 experts/s
  while reading cache), instead of minutes.
- Two `konsole --hold` windows were open: stale PID **122680** (20:59 failed load; killed) and
  active PID 138583 hosting 138644. Only the active one remains. (Any launcher relaunch kills
  the old server but a failed run's `--hold` window may linger; close/kill stale konsole PIDs.)
- Smoke test results against the live server (all coherent, no errors in log):
  - First request (28-token prompt, greedy, 24 tok): 1st-call warmup made `prompt_ms` 21,936 ms
    (one-time lazy init); decode 25.3 tok/s, MTP accept 94.1% (16/17). Hit `max_tokens` while
    still in `reasoning_content` (reasoning model default).
  - Subsequent 29-token prompts: `prompt_ms` 483 / 448 ms (60–65 tok/s pp), decode 44–74 tok/s,
    MTP accept 91.7% (22/24).
  - 25-token prompt `"What is 2+2?"`, `max_tokens=160, temp=0`: finish `stop`, content
    `2 + 2 = 4.` (107 tokens incl. reasoning), decode 45.2 tok/s, MTP accept 62.2% (69/111).
  - So the repaired cache + NVMe overflow tier (957 cold experts) serves real generations
    end-to-end. First-request warmup (~22 s) is expected; warm ~55–65 tok/s pp on tiny prompts.
    Next: baseline benches per kernel-improvement plan §1, long-context tests, and (optional)
    disabling default reasoning via request options for concise chat.
- Two `konsole --hold` windows were open: stale PID **122680** (20:59 failed load; killed) and
  active PID 138583 hosting 138644. Only the active one remains.

## 7f. Launcher fd-limit failure (2026-12-26 later)

Symptom on a fresh launch from the desktop Konsole:
```
[nemochonk] EXL3 pack progress: 14848/14848 experts (1025 experts/s, 0 s est remaining)
Error: NemoChonk EXL3: cannot open NVMe expert cache $HOME/.cache/xe-serve/exl3-packed/42945377993203_7_7.bin
```
- The file exists (all 14848 cache files present, 2,809,856 B repaired layout). Decode the key:
  `42945377993203 = (9999 << 32) | 499` → MTP layer, expert 499.
- Root cause: **file-descriptor limit**. The 3-tier NVMe overflow path registers 2 fds per expert
  (`O_RDONLY` + `O_DIRECT`) for all local experts: 2 × 14848 = **29,696 fds** (+ model/device fds).
  The desktop/login shell had soft `ulimit -n = 1024` (hard 524288), so `open()` failed after ~499
  experts' pairs (998 + ~25 baseline fds = 1024). Earlier launches from the coding shell inherited
  soft 524288, masking it.
- Fix in `launch-nemo-xeserve.sh`: raise soft limit before starting:
  `ulimit -n 65536 2>/dev/null || ulimit -n "$(ulimit -Hn)" 2>/dev/null || true`
  (and the same inside the sudo fallback `INNER` command).
- Relaunched: active server PID **156182** (konsole --hold wrapper tree), loaded
  `9084 VRAM / 4807 RAM / 957 NVMe` in **22.8 s**, listening on `:8000`.
- Stale `konsole --hold` from the failed attempt (PID 147835) was killed before relaunching.
- If a future model has more local experts, ensure soft `ulimit -n` ≥ 2 × local experts + ~100
  (or reduce fd usage by opening only O_DIRECT handles when overflow experts exist).

## 7g. Native mixed-bitrate kernels/pools — no lossy expert recoding (2026-12-26)

**Goal:** run Honkware 3.12 at its original per-layer bitrates (23 trunk layers b6, 5 trunk layers
b7, 1 MTP layer b12) instead of re-encoding every expert to uniform b7. The checkpoint is uniform
within each layer and mixed only across layers, so the existing `qwen4_exl3` kernels already have
every needed bitrate (`exl3_mul1_moe_dec_b6/b7/b12`, `pre_f16_b6/b7/b12`, etc.); what was missing
was host-side layout/tier/kernel selection per layer.

### Changes in xe-serve (native mixed-bitrate branch)
- `src/nemochonk_exl3.hpp`
  - `nc_exl3_expert_layout_for_layer()` detects the native `(bits1,bits2)` of one MoE layer
    (fail-closed if experts *within* a layer differ).
  - `nc_exl3_layout_for_bits()` builds compact per-bitrate record sizes:
    b6 = 2.27 MiB, b7 = 2.64 MiB, b12 = 4.52 MiB per expert (native mixed total **34.96 GiB**,
    vs 38.33 GiB uniform b7).
  - `nc_exl3_plan_tiers_mixed()` sizes one compact `ExpertTierPool` per bitrate group under the
    shared VRAM and pinned-RAM (`--moe-host-gb`) budgets. VRAM main slots are split proportional
    to each group's total expert bytes; the host tier gets the remaining experts + spare slots up
    to the budget. `nc_exl3_plan_tiers()` remains for uniform models/tests.
- `src/nemochonk_model.cpp`
  - `MoeLayerWeights` carries its own `x3_lay`; `Impl` keeps `x3_layouts`, `x3_layer_key`,
    `x3_kernels` (per bit-pair decode/prefill handles) and `x3_tiers` (per bit-pair pools).
  - `x3_load_kernels()` loads a kernel set for each distinct native bit-pair; `x3_run_wave`,
    `x3_run_resident_small/grouped` and `x3_run_tiles` dispatch the layer's own kernels, pool and
    compact slot stride.
  - `run_moe`, pre-mixer pre-wstate setup, wide prefill, hit profiling and stats route tier
    operations through `tier_for_moe(moe)` / aggregate helpers instead of one global `tier`.
  - `x3_load_experts`/`x3_load_experts_resident` load and cache each layer at its native bits
    (`{key}_{bits1}_{bits2}.bin`); no trellis re-encode is performed for native matches.
  - Pool setup: each native group gets its own VRAM slabs, host chunks, prefill stages, cache fd
    pair per expert only when that group spills to NVMe. `--moe-host-gb 14` covers the native
    mixed model with **0 NVMe overflow experts** in the planner test (host budget 13 spills a
    small tail; exact numbers from live boot go below).
  - Fail-closed RAM check now samples `MemAvailable` *before* pinning host chunks (checking after
    pinning understated headroom by the pinned amount).
- `tests/test_nemochonk_exl3_multigpu_cpu.cpp`: added native layout-size + mixed-tier planner
  regression (`test_mixed_native_layouts_and_tiers`); CPU test PASS.

### Notes / gotchas
- The old uniform-b7 cache files remain for b7-native layers and for rollback; new native b6/b12
  cache files (`_6_6.bin`, `_12_12.bin`) are packed once on first native boot (packing only, no
  trellis nearest-code re-encode), then reused on subsequent boots.
- Launch with `--moe-host-gb 14` (not 13) to fit all native mixed experts in VRAM+pinned RAM:
  VRAM ~23.7 GiB + host slots/stage ~13.8 GiB = ~37.5 GiB total capacity for 34.96 GiB weights.
- Kernel plan items (b7 `DO_PF=0`, w1 K-slice geometry, M=1 fast path, lm_head shadow) remain
  separate follow-ups in `nemochonk-xeserve-kernel-improvement-plan.md`; this change is the
  bitrate/layout prerequisite so they can be A/B tested without lossy recoding.

### Native mixed live boot + smoke result (2026-12-26)
- First native boot (b6/b12 cache cold) took 52.7 s; warm restart with native `_6_6`/`_12_12`
  caches took **12.2 s** expert load (dense-weight init still ~25–35 s before that).
- Boot line with `--moe-host-gb 14`:
  ```
  EXL3 native b6/6: 23 layers, 2.27 MiB/expert, VRAM 7783 slots (17.24 GiB), RAM 9.35 GiB (4153 slots, 4089 experts), NVMe 0
  EXL3 native b7/7:  5 layers, 2.64 MiB/expert, VRAM 1767 slots (4.56 GiB), RAM 2.49 GiB (953 slots, 889 experts), NVMe 0
  EXL3 native b12/12: 1 layer, 4.52 MiB/expert, VRAM 430 slots (1.90 GiB), RAM 1.08 GiB (242 slots, 178 experts), NVMe 0
  EXL3 experts loaded: 9692 in VRAM, 5156 in RAM, 0 on NVMe, placed by usage profile, 12.2 s
  ```
  Total expert VRAM 23.70 GiB + host slot bytes 12.92 GiB (+ prefill stage) = all **14,848
  experts resident in VRAM + pinned RAM; 0 on NVMe**. `MemAvailable` before pin was 24.0 GiB.
- Smoke request (`"What is 2+2?"`, greedy, 64 cap): content `"4"`, finish `stop`, 29 tokens,
  prompt 73.9 tok/s, decode 90.4 tok/s, MTP accept 51.5% (17/33) — coherent native b6/b7/b12 output.
- Quick 3×64-token greedy bench (same prompts as uniform b7 row): decode **94.7 / 113.0 / 107.0
  tok/s**, prompt **61.3 / 64.4 / 62.9 tok/s**, MTP acceptance **55.7% / 74.1% / 68.3%**.
  Versus uniform b7 (61.3 pp / 61.7 tg avg): decode ~**1.7×** faster and prompt similar, because
  23 of 29 MoE layers now read the native b6 (2.27 MiB) instead of lossy b7 (2.64 MiB) records.
- Launcher `launch-nemo-xeserve.sh` updated to `--moe-host-gb 14`.

### Open follow-ups
- PR **https://github.com/SergiioB/xe-serve/pull/521** (fork `EmissaryMD/xe-serve`, branch `nemochonk-native-mixed-exl3`) was rebased onto upstream `main` (`21c12650`, v0.20.0) on 2026-12-29, resolving conflicts in `kernels/build_all.sh`, `src/nemochonk_exl3.hpp`, and `src/nemochonk_model.cpp`. Native mixed-bitrate tiers are preserved alongside upstream's XeFITQ v4.1/KroQ path, `x3_launch_expert_rot` WG dispatch, and double-buffered planar expert staging. Contract receipts are in §8.
- Kernel plan items remain: b7 `DO_PF=0` A/B, b7 w1 K-slice/NK1, M=1 `n_tok==1` fast path,
  EXL3-derived Q4_0 shadow draft head, prefill `pre_i8` A/B, native b12 MTP vs mixed MTP bitrate.

---

## 8. Contract receipts after rebase onto v0.20.0 (2026-12-29)

Rebased from `aad02af2` onto upstream `main` (`21c12650`, v0.20.0), then refreshed onto
`93b516f8` (post v0.20.1; only `CHANGELOG.md` conflicted, none of the EXL3/NemoChonk files changed).
The original rebase resolved conflicts in `kernels/build_all.sh`, `src/nemochonk_exl3.hpp`, and
`src/nemochonk_model.cpp`. Native mixed-bitrate tiers now coexist with upstream's XeFITQ v4.1/KroQ
path, `x3_launch_expert_rot` WG dispatch, and double-buffered planar expert staging. The trellis
re-encode helpers moved to `src/exl3_repack.hpp` to keep `src/qwen4_exl3.hpp` inside the
header-modularity budget (1582 lines vs 1615 ceiling).

### 8.1 Kernel 0-spill / exact-count parity (`ocloc 26.44.40734.11`)

`ONLY_STEMS=qwen4_exl3,qwen4_exl3_decode128 KERNEL_DEVS=bmg_g21,bmg_g31 kernels/build_all.sh --force`:

| Module | Device | Kernels | Spills | Notes |
|---|---|---:|---:|---|
| `qwen4_exl3` | `bmg_g21` | **204/204** | **0 B** | 198 + 6 new `lmhead_dec`/`dec32` b5/b6/b7 |
| `qwen4_exl3` | `bmg_g31` | **204/204** | **0 B** | same 6 new kernels |
| `qwen4_exl3_decode128` | `bmg_g21` | **109/109** | **0 B** | 106 + 3 new `lmhead_dec` b5/b6/b7 |
| `qwen4_exl3_decode128` | `bmg_g31` | **109/109** | **0 B** | same 3 new kernels |
| `qwen4_exl3.spv` / `qwen4_exl3_decode128.spv` | portable SPIR-V | — | — | zero FP64 |

NemoChonk model modules rebuilt with the same gate: `nemochonk_ops` 120/120 (0 B),
`nemochonk_ops_decode128` 82/82 (0 B), `nemochonk_exl3_ops` 8/8 (0 B), `xe2_ops` 102/102 (0 B)
on both devices.

### 8.2 Host / CPU contract tests

- `tests/test_nemochonk_exl3_multigpu_cpu.cpp` — **PASS** (native layout sizes + mixed-tier planner).
- `tests/test_xefitq_v4_cpu.cpp` — **ALL PASS** (upstream XeFITQ v4.1/NemoChonk path preserved).
- `./scripts/check-pr.sh --fast` — **ALL FAST PR GATES PASSED** (static, parity, ratchet, pack pin).
- `cmake --build build --target xe-serve` — clean link.

### 8.3 Live boot on 1× Arc Pro B65 (`bmg_g31`, 31.25 GiB VRAM, 31 GiB RAM)

`--moe-host-gb 14 --mtp-k 3 --no-vision --moe-hot-profile ... --max-seq 131072`:

```
EXL3 native b6/6: 7687 in VRAM (7783 slots), 4089 in RAM (4153 slots), 0 on NVMe, 2.27 MiB/expert
EXL3 native b7/7: 1671 in VRAM (1767 slots), 889 in RAM (953 slots), 0 on NVMe, 2.64 MiB/expert
EXL3 native b12/12: 334 in VRAM (430 slots), 178 in RAM (242 slots), 0 on NVMe, 4.52 MiB/expert
EXL3 experts loaded: 9692 in VRAM, 5156 in RAM, 0 on NVMe, placed by usage profile, 21.5 s
```

Warm native boot after the rebase: 21.5 s expert load, 0 NVMe overflow; coherent T=1.0 sampling
verified below.

### 8.4 Non-greedy (`T > 0`) real-sampling tok/s (1× Arc Pro B65)

Model-card sampling for `nemochonk` (`T=1.0, top_p=1.0, top_k=0, min_p=0.005`), `--mtp-k 3`,
`--max-seq 131072`, 128 output tokens per request, 3 prompts × seeds 42/43/137 (`n = 9`).
Server `timings` (sampled output differed across seeds, confirming real sampling):

| Prompt (prompt tokens) | Seed | Prompt tok/s | Decode tok/s | MTP accept |
|---|---:|---:|---:|---:|
| explain-kv-cache (36) | 42 | 265.9 | 90.3 | 70.8% |
| explain-kv-cache (36) | 43 | 268.8 | 92.0 | 71.4% |
| explain-kv-cache (36) | 137 | 268.9 | 91.3 | 78.1% |
| code-merge (31) | 42 | 98.9 | 101.5 | 76.3% |
| code-merge (31) | 43 | 99.3 | 108.4 | 89.7% |
| code-merge (31) | 137 | 95.4 | 113.3 | 88.9% |
| math-reason (45) | 42 | 304.1 | 96.4 | 70.0% |
| math-reason (45) | 43 | 306.1 | 106.4 | 83.0% |
| math-reason (45) | 137 | 307.2 | 103.7 | 80.0% |

**Median (`n = 9`): decode 101.5 tok/s (range 90.3–113.3), prompt 268.8 tok/s
(range 95.4–307.2), MTP acceptance 78.1%.** These are real `T > 0` sampled decodes, not greedy
headline speeds.

### 8.5 Long-context lossless parity (`ndiff = 0`)

Command (1× Arc Pro B65, BF16 KV, `--moe-host-gb 14 --mtp-k 3 --no-vision`):

```bash
python3 tests/xe_exact_parity_harness.py --family nemochonk \
  --model <models-dir>/NemoChonk-Nano-95B-Uncensored-exl3-3.12 \
  --long-context --context-depths 8192,32768,65536,131072 \
  --max-seq 200000 --axes spec_vs_serial --thinking both \
  --extra-arg=--moe-host-gb --extra-arg=14
```

`--max-seq 200000` is required because NemoChonk's tokenizer expands the generated
`131072`-token target prompt to 188,268 actual tokens (the harness default
`max_seq = depth + 1024 = 132096` returns HTTP 400 `context_length_exceeded`).

**Greedy `ndiff = 0` at every depth (8K / 32K / 64K / 128K), thinking OFF & ON: 8/8 PASS**
(`161/161`, `142/142`, `179/179`, `160/160` tokens and identical
`reasoning_content`/`content`/`finish_reason`, `cached_tokens=0`).

`T > 0` `spec_vs_serial` is 0/8 by design for this engine: NemoChonk MTP uses uncoupled
Leviathan/Chen rejection sampling (`verify_draft_token_dist`), so the sampled trajectory
does not have to equal serial decoding even though the target distribution is preserved.
This PR changes no sampler, MTP proposal or adaptive-`K` code (see §8.6); greedy
spec-vs-serial parity is exact and all 8 sampled mismatches are published below.
Acceptance and real `T > 0` tok/s are in §8.4. A paired baseline `main` run for this
mixed-bitrate checkpoint is impossible (upstream `main` rejects mixed bitrates per layer);
no hangs, HTTP errors or vacuous completions occurred (all 16 responses had tokens > 0).

```text
## Hardened Byte-Exact Parity Receipt — `nemochonk` (FAIL: 8/16)

- **Harness:** `hardened_parity_v1` (`long_context` suite, 8 cases/thinking-mode)
- **Family:** `nemochonk` (Mistral 5 / NemoChonk (Nano 95B / Flash 422B)) | **TP:** `1` | **Axes:** `spec_vs_serial`
- **Model-card T > 0 preset:** `T=1.0, top_p=1.0, top_k=0, min_p=0.005`
- **Thinking modes:** `OFF, ON` | **Timestamp (UTC):** `2026-12-29T19:31:14Z`

| Slice | Passed | Failed | Total | Status |
|---|---:|---:|---:|---|
| **Overall** | 8 | 8 | 16 | **FAIL** |
| Greedy (`T=0`) | 8 | 0 | 8 | PASS |
| Sampled (`T>0`) | 0 | 8 | 8 | FAIL |
| Thinking OFF | 4 | 4 | 8 | FAIL |
| Thinking ON | 4 | 4 | 8 | FAIL |
| Axis `spec_vs_serial` | 8 | 8 | 16 | FAIL |
| Depth `8192` tok | 2 | 2 | 4 | FAIL |
| Depth `32768` tok | 2 | 2 | 4 | FAIL |
| Depth `65536` tok | 2 | 2 | 4 | FAIL |
| Depth `131072` tok | 2 | 2 | 4 | FAIL |

### Failing Cases (Strict 5-Field Diagnostics)

| Axis | Case | Mode / Seed | Think | Tokens (ref/cand) | Finish (ref/cand) | Cached (ref/cand) | Reasons & First-Char Diff |
|---|---|---|---|---|---|---|---|
| `spec_vs_serial` | `lc_8k_sampled_s42_off7` | `sampled` / `42` | `OFF` | `192/192` | `length/length` | `0/0` | content_diff@char_1; content@1: ref=`I'll analyze the inpu` vs cand=`I need to respond to ` |
| `spec_vs_serial` | `lc_32k_sampled_s43_off15` | `sampled` / `43` | `OFF` | `160/150` | `stop/stop` | `0/0` | content_diff@char_52; completion_tokens_mismatch(ref=160,cand=150); content@52: ref=`'PK_s_32k_32768' is 'bcd1c539'.\n\n2. Comp` vs cand=`'PK_s_32k_32768' is **'bcd1c539'**, with` |
| `spec_vs_serial` | `lc_64k_sampled_s137_off0` | `sampled` / `137` | `OFF` | `192/120` | `length/stop` | `0/0` | content_diff@char_4; completion_tokens_mismatch(ref=192,cand=120); finish_reason_mismatch(ref='length',cand='stop'); content@4: ref=`1. 'PK_s_64k_65536' reco` vs cand=`1. '79b100000'\n2. Three ` |
| `spec_vs_serial` | `lc_128k_sampled_s2026_off1` | `sampled` / `2026` | `OFF` | `192/96` | `length/stop` | `0/0` | content_diff@char_54; completion_tokens_mismatch(ref=192,cand=96); finish_reason_mismatch(ref='length',cand='stop'); content@54: ref=`K_s_128k_131072' is **'f3629e37'** (veri` vs cand=`K_s_128k_131072' is 'f3629e37'.\n\n2. The ` |
| `spec_vs_serial` | `lc_8k_sampled_s42_off7` | `sampled` / `42` | `ON` | `192/192` | `length/length` | `0/0` | reasoning_content_diff@char_36; reasoning@36: ref=`o user. Should parse. User provides long` vs cand=`o user. Should parse huge archive. Shoul` |
| `spec_vs_serial` | `lc_32k_sampled_s43_off15` | `sampled` / `43` | `ON` | `192/192` | `length/length` | `0/0` | reasoning_content_diff@char_22; reasoning@22: ref=`need respond to user. Should parse quest` vs cand=`need respond to user based on huge log. ` |
| `spec_vs_serial` | `lc_64k_sampled_s137_off0` | `sampled` / `137` | `ON` | `192/192` | `length/length` | `0/0` | reasoning_content_diff@char_7; reasoning@7: ref=`I need respond to user base` vs cand=`I need analyze user huge da` |
| `spec_vs_serial` | `lc_128k_sampled_s2026_off1` | `sampled` / `2026` | `ON` | `192/192` | `length/length` | `0/0` | reasoning_content_diff@char_7; reasoning@7: ref=`I need analyze user prompt.` vs cand=`I need respond to user. Sho` |
```

### 8.6 How to revert

`git revert <merge-sha>` (or per-file: restore `src/nemochonk_exl3.hpp`, `src/exl3_repack.hpp`,
`src/nemochonk_model.cpp`, `src/qwen4_exl3.hpp`, `kernels/qwen4_exl3.cl`, `kernels/build_all.sh`,
`tests/test_nemochonk_exl3_multigpu_cpu.cpp`; rebuild `xe-serve` and regenerate the kernel pack).
No on-disk format change for existing uniform EXL3 packs: the native `{key}_{bits1}_{bits2}.bin`
pack cache is additive and the old uniform cache remains readable for rollback.
