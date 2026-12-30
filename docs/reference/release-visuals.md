---
name: xe-serve-release-visuals
description: Use when creating or reviewing xe-serve release charts, social launch cards, before/after impact cards, README graphics, ffmpeg demo videos, or social/release announcements — covering the v2 Production Brand Trio (3200x2000 Riso Ink / Ember Screen / Thermal Receipt), the 3200x1800 dark glassmorphic release cards, 4-quadrant inspection, and 7 hard truth/E2E-impact gates.
---

# xe-serve release visuals & consumer storytelling

> **Jump:** §1 Visual system split (v2 Brand Trio vs Dark Glassmorphic Release Cards) · §2 v2 Brand Trio tokens & anatomy · §3 Rendering pipeline & Dark Glassmorphic tokens · §4 Seven mandatory truth & E2E-impact gates · §5 Release asset kit & plain-text social copy rules

Every asset must be understood by an Intel Arc owner in **5 seconds** (one takeaway, plain-English headline, **real end-to-end inference outcomes**, honest Win-vs-Lose trade-offs) while upholding `xe-serve-contracts §6`.

## 1. Visual system split (STANDING DEFAULT — ALWAYS FOLLOW)

| Surface | Required Style | Canvas & Palette |
|---|---|---|
| **X / Social posts, before/after impact cards, research receipts, KL Pareto charts, comparisons & showoffs** | **v2 Production Brand Trio** (**01 Riso Ink** light flagship, **02 Ember Screen** dark silicon, **12 Thermal Receipt** silicon proof) | `1600×1000` @ `2×` DPI (`3200×2000`), `Inter Tight` + `Plus Jakarta Sans` + `JetBrains Mono`, chamfered 4-tile `Xe2` diamond monogram, zero `#HEX` swatch chips, `github.com/SergiioB/xe-serve` signature footer. |
| **Official GitHub Releases (`v0.XX.0` Launch Cards & Systems Cards)** | **Canonical 5-layer dark glassmorphic release card style** (`v0.15+` standard) | `1600×900` @ `2×` DPI (`3200×1800`), `#0B0E13` base + cobalt `#4F7DFF` / mint `#2DD4BF` / copper `#E0954A` glass cards (`§3` below). |

## 2. v2 Production Brand Trio tokens & anatomy (`1600×1000` @ `2×` = `3200×2000`)

Use the **v2 Brand Trio** for all social launch graphics, before/after impact cards, Pareto charts, and silicon receipts:

| Variant | Role | Exact Palette Tokens |
|---|---|---|
| **01 Riso Ink** *(default social flagship)* | Light archival print aesthetic; highest readability on X/Discord light & dark feeds | Canvas `#F5F0E6` / `#F6F1E7` · Surface `#ECE5D6` · Border `#D4C9B4` · Ink `#18181B` · Muted `#57534E` · Primary accent `#D94826` (or `#3A5BFF` cobalt / `#FF4F7B` coral / `#FFB800` marigold for multi-series curves) · Secondary `#1D4ED8` · Before bar `#BDB3A1` |
| **02 Ember Screen** *(dark silicon flagship)* | High-contrast dark GPU card for hardware/throughput showcases | Canvas `#0B0D11` (or `#110705` warm obsidian) · Surface `#131720` · Border `#242B38` · Ink `#F4F6FA` (or `#FFEAD0`) · Muted `#94A3B8` · Primary accent `#F97316` / `#FF5A1F` vermilion · Secondary `#38BDF8` · Before bar `#334155` |
| **12 Thermal Receipt** *(verification / proof slip)* | Compact silicon audit receipt with itemized measurements | Canvas `#F8F7F4` micro-serrated receipt · Ink `#141824` · Stamp `#FF4500` · Monospace Braun ledger (`JetBrains Mono`) |

**Canonical 4-tile chamfered `Xe2` diamond monogram (vector SVG):**
```html
<svg width="44" height="44" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg">
  <polygon points="14,1.5 26.5,14 14,26.5 1.5,14" stroke="INK" stroke-width="2" fill="none"/>
  <rect x="8.2" y="8.2" width="4.8" height="4.8" fill="INK"/>
  <rect x="15.0" y="8.2" width="4.8" height="4.8" fill="ACCENT"/>
  <rect x="8.2" y="15.0" width="4.8" height="4.8" fill="ACCENT"/>
  <rect x="15.0" y="15.0" width="4.8" height="4.8" fill="INK"/>
</svg>
```

**Before/After Impact Card Anatomy (`1600×1000` @2×):**
1. **Header:** `Xe2` diamond monogram + eyebrow (`XE-SERVE · REAL END-TO-END INFERENCE IMPACT`) + plain-English `h1` (`What Actually Changes in Real Inference (1x Arc Pro B70)`); right-aligned provenance stack (`Real Sampling Only (T=1.0, P=0.95)`, `No greedy speed inflation · Exact parity (ndiff=0)`, `0 B spill on bmg_g21 & bmg_g31`).
2. **Stacked E2E Comparison Rows (up to 6 rows):** `[PR badge + user category]` · `[Plain-English title + model]` · `[BEFORE vs AFTER real user metrics + proportional bars + 1-line caveat/note]` · `[Headline user outcome badge + sub-badge]`.
3. **Footer:** Left hardware & methodology disclosure; right `github.com/SergiioB/xe-serve`.

## 3. Rendering pipeline & Dark Glassmorphic tokens (`v0.15+` Release Cards)

**Never fall back to flat-navy `1440×860` boxes or `matplotlib` walls.**

- **Static Cards (`3200×2000` for v2 Brand Trio; `3200×1800` for Release Launch Cards):**
  Author self-contained HTML/SVG templates in an untracked scratch folder and load every number directly from verified receipts (`docs/BENCHMARKS.md`, `CHANGELOG.md`, `tools/xe_release_bench.py` JSON), never hand-invented. Render via Node `puppeteer-core` (`chrome-headless-shell`, `deviceScaleFactor: 2`, awaiting `waitUntil: 'networkidle0'` / `document.fonts.ready`) or headless Chromium:
  ```bash
  chromium --headless=new --disable-gpu --no-sandbox --hide-scrollbars --no-first-run --disable-extensions \
    --font-render-hinting=none --force-device-scale-factor=2 --window-size=1600,1000 \
    --virtual-time-budget=2000 --screenshot=out/<name>.png file:///abs/path/to/card.html
  ```
- **Mandatory 4-quadrant full-res inspection slices** (audit every pixel at native 2× resolution before sharing/committing):
  ```python
  from PIL import Image
  im = Image.open("out/<name>.png"); W, H = im.size  # (3200, 2000) or (3200, 1800)
  im.resize((W//2, H//2), Image.LANCZOS).save("out/<name>_small.png")
  for tag, box in [("tl",(0,0,W//2,H//2)),("tr",(W//2,0,W,H//2)),("bl",(0,H//2,W//2,H)),("br",(W//2,H//2,W,H))]:
      im.crop(box).save(f"out/<name>_q_{tag}.png")
  ```
- **Motion explainers (`ffmpeg` `.mp4` + 2-pass palette `.gif`):**
  ```bash
  ffmpeg -y -framerate 30 -i frames/f_%04d.png -c:v libx264 -pix_fmt yuv420p -crf 18 -movflags +faststart demo.mp4
  ffmpeg -y -framerate 20 -i frames/f_%04d.png -vf "scale=900:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1]paletteuse" demo.gif
  ```

**Canonical 5-layer atmosphere & glassmorphic tokens (`1600×900` @2× GitHub Release Cards):**

| Role | Token / Value | Usage |
|---|---|---|
| Base canvas & 5-layer atmosphere | `#0B0E13` + 4 radial glows (`cobalt .30`, `teal .20`, `amber .13`, `cobalt .10`) + masked `22px` dot grid + `feTurbulence` grain overlay | Depth without clutter — never flat solid `#090D14` boxes |
| Glass card surface | `rgba(17,21,30,.70)`, `1px solid rgba(255,255,255,.075)`, `border-radius: 14px`, `backdrop-filter: blur(8px)`, specular top highlight `inset 0 1px 0 rgba(255,255,255,.10)` | Main panels; `44px` horizontal / `34px` top page padding |
| Typography | `Adwaita Sans / Inter` (`font-feature-settings: "tnum" 1,"cv11" 1`) + `JetBrains Mono` (`font-variant-ligatures: none`) | Zero ligature mangling on `<tool_call>`, `<|think|>`, `--tp 2` |
| Ink hierarchy | `--ink #EEF2F7`, `--ink2 #A7B3C6`, `--ink3 #6B788D`, gradient headline `.l2` (`#C9D6EE → #9FB4D8 → #E7C9A6`) | High contrast; pills MUST set `white-space: nowrap` |
| Semantic accents | Cobalt `#4F7DFF` (prefill / multi-GPU) · Mint `#2DD4BF` (decode / 1M ctx / XMX) · Copper `#E0954A` (tier-1 / secondary series / community) · Emerald `#34D399` (`NATIVE SILICON` / `REAL SAMPLING`) · Amber `#F59E0B` (`VRAM-CAP SIM`) · Coral `#F43F5E` (stalls / rejected NC2) | Direct endpoint labels on smooth Fritsch-Carlson monotone cubic curves — no detached legends |

## 4. Seven mandatory truth & visual inspection gates (HARD RULES)

1. **User-facing end-to-end outcomes ONLY (HARD GATE — NO CRYPTIC KERNEL `ms` HEADLINES):** Lead every row, bar, and badge with what an end user actually feels in real inference: **end-to-end `tok/s`**, **`GiB` VRAM saved / concurrent agents unlocked**, or **wall-clock wait time in seconds** (TTFT, image encoding). NEVER headline an internal sub-stage microbenchmark (e.g., `draft lm_head 2.246 ms -> 0.111 ms = 20.2x`) when end-to-end `tok/s` only moved `+9.1%` — show `+9.1% tok/s` as the headline and put sub-stage details in the footnote or PR body only.
2. **Zero `--greedy`, opt-in, or quality-degraded (`W4A4`) speed headlines (HARD GATE):** `--greedy` (`temp=0`) is strictly for `ndiff = 0`. Every `tok/s` chart/post/card must come from the **default out-of-the-box, highest-quality** path (zero opt-in flags, zero lossy `W4A4` activation cheats) with real model-card sampling and the exact sampling tuple printed on the graphic.
3. **Full-context scaling curves:** Plot prefill + **both speculative and serial** decode across `4K → 16K → 32K → 64K → 128K → 256K / 512K+` (never `0K`/`8K` cherry-picks).
4. **True max-context accuracy (HARD GATE):** Never mislabel a single benchmark point (e.g., `32K` peak speed) as a model's max context window when `256K` or `1M` fits in VRAM. Always state true max verified context alongside the benchmark depth.
5. **Honest hardware provenance:** Visually and textually separate `NATIVE SILICON` from `VRAM-CAP SIM ON B70`; credit community native receipts by version and `#issue`/`PR`.
6. **Default-ON Highest-Quality Only (no opt-in hype):** Never imply unshipped serving support, never headline opt-in or quality-degraded modes as breakthroughs, and never publish before closing and verifying every real-silicon measurement.
7. **100% 4-quadrant visual inspection before commit/post:** Inspect the rendered `.png` (and 4 full-res quadrants for dense release cards, plus `start/mid/peak/end` frames of any `.mp4`/`.gif`) to guarantee zero header/pill wrapping, zero label-on-curve overlap, zero clipping, zero missing glyphs, and zero privacy leaks under `audit_static.py`.

## 5. Standard release asset kit & plain-text social copy rules

1. **v2 Social Brand Trio (`3200×2000` @2×):** `01 Riso Ink` (light flagship), `02 Ember Screen` (dark silicon), `12 Thermal Receipt` (verification proof) — used for X/Discord posts, before/after impact cards, and Pareto comparisons.
2. **GitHub Release Launch Card (`docs/assets/v0XX-launch-card.png`, `3200×1800` @2×)** + **Systems & Architecture Card (`docs/assets/v0XX-systems-card.png`, `3200×1800` @2×)** — 5-layer dark glassmorphic style.
3. **Animated Latency Explainer** (`1280×720` `30 fps` `.mp4` / `20 fps` `.gif`).

- **Social copy rule (HARD RULE):** X/Twitter and Discord posts MUST be **100% plain text with ZERO Markdown** (no `**bold**`, `` `backticks` ``, `#`, or decimal walls — let the attached **v2 Brand Trio `3200×2000`** or **Release `3200×1800`** cards carry the numbers). Keep raw HTML/frames/drafts untracked outside git; commit only verified `docs/assets/*` and pass `audit_static.py` + `sync_xpu_skill.sh --check`.
