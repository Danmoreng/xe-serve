<!-- Standard Release Notes Template — keep the 3-line TL;DR at the very top so users can scan in 5 seconds -->

## Should You Upgrade? (3-Line TL;DR)
- **Re-download model weights?** **No** — 100% compatible with all existing EXL3, XeBit, MXFP4, FP8, and Muse INT4 checkpoints.
- **Breaking flag/API changes?** **None** (or list exact 1-line diff here).
- **Recommended for:** Everyone / Only `<model-family>` users / Multi-GPU users.

## One-Command Upgrade
```bash
xe-serve update            # source checkout or prebuilt (or: ./install.sh --update)
xe-serve update --prebuilt # zero-compile Linux x86_64 bundle (no cmake/g++ needed)
docker pull ghcr.io/sergiiob/xe-serve:stable
```
New zero-flag serving (auto-maps GPUs, RAM, KV, and MTP):
```bash
xe-serve run --model /path/to/model --port 8000
```
Full guide: [`docs/UPGRADING.md`](docs/UPGRADING.md)

---

## Highlights
- ...

## Benchmarks (Real Model-Card Sampling, Full Context Curve)
- ...

## Verification & Pack SHA-256
- Kernel pack: `xe-serve-kernels-vX.Y.Z.tar.gz` (`SHA-256: <hex>`) — `0 B` spill on `bmg_g21` & `bmg_g31`.
- Prebuilt Linux x86_64 bundle: `xe-serve-vX.Y.Z-linux-x86_64.tar.gz` (`SHA-256` in `.sha256` asset).
- Prebuilt Windows x86_64 bundle: `xe-serve-vX.Y.Z-windows-x86_64.zip` (`SHA-256` in `.sha256` asset).
