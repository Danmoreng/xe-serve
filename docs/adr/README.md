# xe2-serve Architecture Decision Records (ADRs)

All major architectural choices in `xe2-serve` are documented here with hardware roofline math (Intel Xe2 Battlemage `bmg_g31`), quantization contracts (`HF-INT4-G16`), closed-arm guardrails (`DNR-001..DNR-053`), and explicit peer-review sign-off with **Claude Opus 5.5**.

| ADR | Title | Status | Opus 5.5 Sign-Off |
|---|---|---|---|
| [ADR-001](ADR-001-drafting-architecture.md) | Co-Designed Speculative Drafting (`Tier-0 Suffix + Measured Neural Peers + DFlash/DFlash2 + 7-Bucket CaDDTree + Target-Sample Matching`) | **Accepted** | **Agreed with Opus 5.5** |
| [ADR-002](ADR-002-prefill-m128-xmx.md) | High-Throughput `M=128` XMX Prefill (`W4A8` Dense + Bucketed `W4A16` Digit-DPAS MoE + DPAS Causal Attention) | **Accepted** | **Agreed with Opus 5.5** |
| [ADR-003](ADR-003-compressed-kv-k8v4-no-dnr051.md) | Topology-Matched KV Compression (`bf16-shared` 2x Lossless & `int8-shared` 3.97x for `k_eq_v`, `FP8-E4M3 K + 4-bit Rotated V` for GQA) | **Accepted** | **Agreed with Opus 5.5** |
| [ADR-004](ADR-004-engine-abstraction-multimodel-http-tp2.md) | Modular Multi-Model Engine (`LayerKind`, `SequenceState` w/ GDN Rollback, Sampler/HTTP/SSE, Linux L0 Peer-Store TP2) | **Accepted** | **Agreed with Opus 5.5** |
| [ADR-005](ADR-005-inkling2-mini-native-nvfp4-mxfp8-dspark.md) | Native `Inkling-2-Mini` Engine (`NVFP4`/`MXFP8` + Looped `AttnRes` + `Rel-Bias` + `DSpark`) | Proposed (Under Review) | Pending Opus 5.5 |
