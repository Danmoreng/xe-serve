# Cascadia and `xe-serve`

**[Cascadia](https://github.com/labscommunity/cascadia)** (Apache-2.0) is the go-to runtime for **distributed multi-PC inference on Intel hardware**, **Windows**, and **Intel AI PCs** (Panther Lake, Lunar Lake, Arrow Lake — CPU, iGPU, NPU).

**[Cascadia Enterprise](https://cascadia.to)** is the commercial offering for organizations pooling existing Intel laptops, desktops, and workstations into a private on-premise cluster — adding centralized fleet management, load balancing and failover, authentication/access control, observability, and pinned runtime releases while keeping all data on the LAN.

## Which one should I use?

- **Use `xe-serve`** on a **Linux host with 1–2 discrete Intel Arc Battlemage GPUs (`B570` → `Pro B70`)** when you want maximum bare-metal speed, 1M single-card context (`k8v4`), or 16 GB RAM desktop offload.
- **Use Cascadia** when you need **multiple PCs working together on a LAN**, **Windows**, **Intel AI PCs (iGPU/NPU)**, or **managed enterprise fleet serving**.

Both expose an OpenAI-compatible `/v1/chat/completions` API with SSE streaming.

> **Local multi-GPU note:** If you have two matching Battlemage GPUs in **one** Linux machine, use `xe-serve --tp 2` for a faster single stream (pipeline splitting adds memory capacity, not single-user speed).

## Basic Metrics — `2× 64 GB` Panther Lake AI PCs (`Qwen4-35B-A3B`)

Measured on `2× 64 GB` Intel Panther Lake AI PCs (`Arc B390` iGPU, Windows) running `OpenVINO/Qwen4-35B-A3B-int4-ov` with Cascadia continuous batching on **OpenVINO GenAI `2027.0` developer preview** (tracked in [`labscommunity/cascadia#209`](https://github.com/labscommunity/cascadia/pull/209)):

- **Memory:** `~24.5 GB` RAM per 64 GB PC; with `6 GB` KV per PC (`12 GB` shared), capacity is `~512K` concurrent tokens in FP16 KV (`~960K` in OpenVINO GPU default `u8` KV).
- **Prefix cache (808-tok prompt):** `3.15×` faster TTFT (`2.89 s -> 0.92 s`).

| Concurrent streams (`PC 1 + PC 2`) | Decode aggregate | Wall-clock (incl. TTFT) | Avg TTFT |
|---:|---:|---:|---:|
| `1` (`1 + 0`) | `37.5 tok/s` | — | — |
| `2` (`1 + 1`) | `75.7 tok/s` (`2.02×`) | — | — |
| `4` (`2 + 2`) | `113.9 tok/s` | — | — |
| `8` (`4 + 4`) | `203.1 tok/s` | `167.4 tok/s` | `1.00 s` |
| `16` (`8 + 8`) | **`310.1 tok/s`** | `228.0 tok/s` | `1.83 s` |

## Quick 2-PC OSS Cascadia Setup

Run `cascadia doctor` first on Intel AI PCs to make sure OpenVINO sees the iGPU. Start the last stage first:

```bash
# Machine B (last stage)
cascadia worker --rank 1 --total 2 --engine ov-runtime --device GPU \
  --model ~/cascadia/model-2stage --listen :9100

# Machine A (first stage + OpenAI API)
cascadia worker --rank 0 --total 2 --engine ov-runtime --device GPU \
  --model ~/cascadia/model-2stage --next <machine-b>:9100 --api :8000
```

*(OSS Cascadia has no built-in TLS or auth — bind it to loopback or a trusted LAN, put a reverse proxy in front of `--api`, or use [Cascadia Enterprise](https://cascadia.to) for built-in fleet auth.)*

## Shared Files with `xe-serve`

- **Shared:** `tokenizer.json` and `chat_template.jinja`.
- **Partly shared:** PLE n-gram table (`ngram_int8_row128.bin` works on both; `ngram_lm4_row128.bin` is `xe-serve` only).
- **Separate:** Model weights and KV / prefix caches.
