# Agent & Operator Upgrade Guide — `xe-serve v0.12.0`

> **Kernel Pack Upgrade (`v0.11.x` -> `v0.12.0`):** `v0.12.0` ships a new 0-spill Xe2 kernel pack (`KERNEL_PACK_VERSION="v0.12.0"`, SHA-256 `cc6b754fd0593f717d9f6a5c669c072f23c49a419c909cc741d17eabefbc12b4`, **75 files across 25 modules** — `.spv`, `_bmg_g21.bin`, and `_bmg_g31.bin`, all with **`0 B` register spills** on both Battlemage targets). `./install.sh --install-bin` automatically fetches or rebuilds the pack after checking its SHA-256.

---

## 1. Upgrade Commands

### Native Linux (Recommended)
```bash
cd /path/to/xe-serve
git pull --ff-only
./install.sh --install-bin          # fetches verified v0.12.0 kernel pack (75 files / 25 modules) & installs binary
xe-serve --version                  # xe-serve 0.12.0
```

### Docker (Official GHCR Image)
```bash
docker pull ghcr.io/sergiiob/xe-serve:v0.12.0   # or :latest
docker run --rm --device /dev/dri --group-add "$(stat -c %g /dev/dri/renderD128)" \
  --ulimit memlock=-1:-1 -p 8000:8000 -v ~/models:/models:ro \
  ghcr.io/sergiiob/xe-serve:v0.12.0 \
  serve --model /models/Qwen4-35B-A3B-XeBit4.9 \
  --tp 2 --dflash --dflash-k 7 --max-concurrent 2 --kv-quant int8 --max-seq 262144 --host 0.0.0.0 --port 8000
```

---

## 2. What Changed in `v0.12.0`

### A. Runtime FP32 PEFT LoRA for all 10 dense Qwen4 projections
`xe-serve` now accepts standard PEFT adapter directories directly at runtime:

```bash
xe-serve serve --model /models/Qwen4-35B-A3B-XeBit4.9 \
  --lora /models/my-qwen4-lora --lora-scale 1.0 \
  --max-seq 131072 --kv-quant int8
```

Supported dense projections:
- Full-attention: `self_attn.{q_proj,k_proj,v_proj,o_proj}`
- GDN linear attention: `linear_attn.{in_proj_qkv,in_proj_z,out_proj}`
- Dense MLP: `mlp.shared_expert.{gate_proj,up_proj,down_proj}`

Math is exact FP32 `y += scale * B @ (A @ x)`; base quantized weights remain unchanged. `lora_alpha / r` is multiplied by `--lora-scale` (default `1.0`). Loading is fail-closed: unsupported tensor prefixes, routed experts, embeddings, `lm_head`, invalid rank, incomplete `A`/`B` pairs, layer-type mismatches, shape mismatches, and non-finite scales are rejected. Both list-form and regex-string PEFT `target_modules` are supported, including layer-specific regexes.

Two 0-spill OpenCL kernels implement the A projection and fused B add. CPU coverage validates all ten projections, PEFT prefix variants, rejection paths, random nonzero-`B` FP32 reference math, and bit-identical output for zero `B`.

### B. Split-KV attention stage-2 reduce optimization (`3.51×` kernel)
`attn_gqa_bf16_stage2` now unrolls complete 16-split blocks while preserving split order and bit-identical output. The focused kernel measurement improved `18.645 -> 5.312 µs` (`3.51×`, `ndiff = 0`), but the public release evidence does not record the measurement hardware, so treat it as a kernel microbenchmark rather than a card-specific receipt. The referenced `+1.54%` end-to-end decode improvement likewise lacks a public hardware-shaped receipt and is not reproduced here as a card claim. The rebuilt AOT pack remains at `0 B` spills on `bmg_g21` and `bmg_g31`.

### C. 10-skill contributor pack and hash-locked Intel XPU skill sync
The repository now includes a 10-skill contributor pack under `skills/` covering contracts, architecture, kernel PRs, speculative decoding, KV/prefix cache, quantization/MoE offload, serving protocols, multi-GPU/graph replay, model bring-up, and the vendored public Intel XPU inference optimization skill.

`tools/sync_xpu_skill.sh` refreshes the vendored Intel XPU skill from upstream and verifies every payload hash plus public-hygiene rules. This release vendors clean upstream commit `35f747113aada2ca1e7c14ca83fef5ba7b168741`.

### D. Documentation hygiene and expanded public-safety gate
Internal scratch design documents were removed, stale documentation references were neutralized, and `tests/audit_static.py` now scans tracked text more broadly for private host details, internal wording, and coding-agent attribution before release.

---

## 3. Compatibility Notes

- `--lora` is currently supported for single-GPU Qwen4 MoE model types only; `--tp`/`--pp` greater than 1 are rejected.
- Active LoRA disables only the output-projection/shared-expert fusion paths that would hide required unrotated BF16 inputs; base-model behavior without `--lora` is unchanged.
- `--lora-scale 0.0` is the adapter-off control and should produce bit-identical output to the base model.
- Greedy speculative decoding remains expected to match serial greedy exactly (`ndiff = 0`).

---

## 4. Verification Checklist

```bash
./tools/sync_xpu_skill.sh --check
python3 tests/audit_static.py
python3 tests/test_kernel_manifest.py
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
cmake --build build -j --target test_qwen4_lora_cpu
./build/test_qwen4_lora_cpu
```

Older upgrade hops remain available in [`docs/AGENT-UPGRADE-v0.11.1.md`](AGENT-UPGRADE-v0.11.1.md), [`docs/AGENT-UPGRADE-v0.11.0.md`](AGENT-UPGRADE-v0.11.0.md), and [`docs/AGENT-UPGRADE-v0.10.0.md`](AGENT-UPGRADE-v0.10.0.md). Operators moving directly from `v0.10.0` should read the chain in order: `v0.10.0` -> `v0.11.0` -> `v0.11.1` -> `v0.12.0`.
