<p align="center">
  <img src="docs/assets/xe-serve-banner.png" alt="xe-serve — 面向 Intel Arc 的独立 C++20 Level-Zero 推理引擎" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/SergiioB/xe-serve/releases/latest"><img src="https://img.shields.io/github/v/release/SergiioB/xe-serve?style=flat-square&color=0EA5E9" alt="Latest Release" /></a>
  <a href="docs/AGENT-UPGRADE-v0.19.0.md"><img src="https://img.shields.io/badge/upgrade-v0.19.0%20Guide-6366F1?style=flat-square" alt="v0.19.0 Upgrade Guide" /></a>
  <a href="docs/HARDWARE-SETUP-GUIDE.md"><img src="https://img.shields.io/badge/setup-Hardware%20Guide-10B981?style=flat-square" alt="Hardware Setup Guide" /></a>
  <a href="docs/BENCHMARKS.md"><img src="https://img.shields.io/badge/benchmarks-Verified%20Receipts-2563EB?style=flat-square" alt="Verified Benchmarks" /></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/changelog-Keep%20a%20Changelog-1E3A5F?style=flat-square" alt="Changelog" /></a>
  <a href="https://huggingface.co/collections/SergiioB/xe-serve-qwen4-35b-a3b-intel-arc-battlemage-6b13db5dbb20ee56eb44363f"><img src="https://img.shields.io/badge/Hugging%20Face-Models-F59E0B?style=flat-square" alt="Hugging Face Models" /></a>
  <a href="https://discord.gg/VvJ5urCfva"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Discord Community" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-334155?style=flat-square" alt="License" /></a>
</p>

<p align="center"><a href="README.md">English</a> · <b>简体中文</b> · <a href="README.ja.md">日本語</a> · <a href="https://discord.gg/VvJ5urCfva">加入 Discord 社区</a></p>

`xe-serve` 是一款直接构建在 Intel Level-Zero 之上的独立 C++20 大模型推理引擎，内置预编译、硬性 **0-spill** 门禁的 Xe2 内核，面向 Linux 上的全系 Intel Arc Battlemage 独立显卡（`B570`、`B580`、`Pro B50`、`Pro B60`、`Pro B65`、`Pro B65 Super`、`Pro B70`）。

- **零 oneAPI / SYCL / Python / PyTorch 依赖：** 仅需 `g++` + `libze1` 与经 SHA-256 校验的 AOT 内核包（`bmg_g21`、`bmg_g31`、SPIR-V），也支持预编译压缩包或 Docker 部署。
- **直接加载标准 Hugging Face 权重：** 跨 9 大模型家族原生运行公开 EXL3 (`mul1`) 权重，零离线转换，同时原生支持 INT4 QAT、FP8、MXFP4、BF16 与 XeBit 档位。下载前可用 [`skills/xe-serve-quant-finder/SKILL.md`](skills/xe-serve-quant-finder/SKILL.md)（`tools/xe_check_hf_quant.py`）校验兼容性。
- **覆盖全系 `10–32 GB` 显存与 `16 GB` 内存主机：** 支持 `VRAM -> RAM -> O_DIRECT NVMe` 三级 MoE 流式卸载、`9.54 GiB` `LM4` PLE 表、单卡 `1M` 上下文（`k8v4` / `int4`）以及多卡扩展（`--tp 2`、`--pp auto`、`--ep 2`）。
- **质量优先的服务化体验：** 原生提供 OpenAI Chat、Anthropic Messages (`/v1/messages`) 与 OpenAI Responses (`/v1/responses`) 协议，支持无损投机解码（`ndiff = 0`）与真实模型卡采样基准（`T > 0`）。

## `xe-serve` 的核心差异

| 维度 | 常见本地 / GPU 推理栈 | `xe-serve` |
|---|---|---|
| **权重与量化** | 依赖私有离线重烘、引擎绑定格式或百 GB 级转换流程 | **直接加载标准 Hugging Face 公开权重** — 原生零转换 **EXL3 (`mul1`)**、MXFP4、FP8、INT4 QAT 与 BF16 |
| **工具链与内核** | 数 GB 的 oneAPI / SYCL / PyTorch 运行时、JIT 卡顿或未验证寄存器溢出 | **纯 C++20 + Level-Zero**，内置 SHA-256 校验的 **`0 B`-spill AOT 内核包**（`bmg_g21`、`bmg_g31`、零 FP64 SPIR-V） |
| **投机解码** | 近似草稿或仅限 greedy 的加速，输出可能偏离原模型 | **比特级无损草稿（`ndiff = 0`，校验 `drafts > 0`）**，覆盖 MTP、DFlash-2、Glimpse 与 SoloSpec |
| **基准与质量门禁** | 用 `T=0` 确定性跑分刷榜、短提示挑数或缺乏量化质量验证 | **仅用真实模型卡采样（`T > 0`，`n=3` 中位数）**覆盖 `4K -> 256K+`（绝不用 greedy 刷榜），配套多领域 **KL vs BF16**、**NIAH 召回**与 200+ CI/Sanitizer 套件 |
| **硬件与上下文** | 局限于单层显存（默认 32 GB 显卡或 `128K` 上限） | **全覆盖 `10–32 GB` Arc 与 `16 GB` RAM** — 三级 `VRAM -> RAM -> NVMe` MoE、零拷贝分页 KV、单卡 `1M` 上下文及 `--tp 2` / `--pp auto` |

> **何时改用 Cascadia：** 如果你运行 Windows、多机局域网集群或 Intel AI PC（Panther Lake / Lunar Lake / Arrow Lake 核显与 NPU），请使用 **[Cascadia](https://github.com/labscommunity/cascadia)**（Apache-2.0）或 **[Cascadia Enterprise](https://cascadia.to)**。详见 [`docs/CASCADIA.md`](docs/CASCADIA.md)。

---

## 快速开始

### 1. 安装（Linux 原生或 Docker）
```bash
# Ubuntu/Debian 前置依赖（Level-Zero 运行时 + C++20 编译器）
sudo apt update && sudo apt install -y libze1 libze-dev libze-intel-gpu1 cmake g++

# 拉取仓库并使用 SHA-256 校验的 Xe2 内核包编译安装
git clone https://github.com/SergiioB/xe-serve.git && cd xe-serve
./install.sh --install-bin

# 常用命令
xe-serve quickstart                 # 自动检测 Arc 显卡与内存并打印下载与启动命令
xe-serve launcher --open            # 启动本地 Web UI（http://127.0.0.1:8080）
xe-serve run --model ~/models/...   # 自动匹配配置启动（显式参数优先）
xe-serve update                     # 从源码升级（加 --prebuilt 免编译安装）
```
官方 Docker 镜像发布于 `ghcr.io/sergiiob/xe-serve:stable`（预发布版为 `:edge`），升级细节见 [`docs/UPGRADING.md`](docs/UPGRADING.md)。

### 2. 下载并运行 `Qwen4-35B-A3B`
```bash
pip3 install --user huggingface_hub  # Ubuntu 24.04+ 请追加 --break-system-packages

# 任选一个 EXL3 量化版本（零转换；--exclude 跳过重复的 19.37 GiB ngram 分片）
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 4.17bpw_h5_ng8 --exclude ngram_embedding.safetensors --local-dir ~/models/Qwen4-35B-A3B-exl3-4.17  # 17.19 GiB
hf download SergiioB/Qwen4-35B-A3B-PLE --include "ngram_int8_row128.bin" --include "qwen4_mtp_1207_xebit4.safetensors" --local-dir ~/models/Qwen4-35B-A3B-PLE

# 启动服务（1x Pro B60/B65/B70 推荐）
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 \
  --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --mtp-weights ~/models/Qwen4-35B-A3B-PLE/qwen4_mtp_1207_xebit4.safetensors --mtp-k 2 \
  --kv-quant int8 --max-seq 262144 --host 127.0.0.1 --port 8000
```
`10–16 GB` 显卡（B570 / B580 / Pro B50）与 `16 GB` 内存主机请查阅 [`docs/HARDWARE-SETUP-GUIDE.md`](docs/HARDWARE-SETUP-GUIDE.md) 的一键复制配置。

---

## 支持的模型（11 大模型家族）

**Qwen4-35B-A3B**（文本、视觉、`--loop`、`--lora`、EXL3 & XeBit）、**Meta Muse Glimmer 1.5**（`30B` INT4 QAT / EXL3、50L 视觉、`DFlash-2`、`1M` Q4 KV）、**Mistral 5 / NemoChonk**（`Nano 95B` & `Flash 422B` MXFP4 / EXL3、Depth-3 MTP、Pixtral 视觉）、**DeepSeek-V4.1-Flash**（`748B`/`763B` EXL3 / FP8 / MXFP4、DSpark）、**GLM-5.3-Flash**（`318B` EXL3、Layer-45 MTP）、**Gemma-4**（`E2B`–`31B`）、**Qwen3.8 / 3.5**（`27B` & `180B`）、**NemotronH / Cascade-3**（`30B-A3B`、原生 XML 工具调用）、**LiquidAI LFM3**（`1.7B` BF16 + `DFlash-2`）、**Llama-3.1 / 3.3** 与 **Inkling-2**。

- 需要新增模型支持？请提交 [模型支持请求](https://github.com/SergiioB/xe-serve/issues/new?template=model-request.yml)。

---

## 文档与 Agent 导航

| 目标 | 查看文档 |
|---|---|
| 了解仓库结构、构建规范与工程不变量 | [`AGENTS.md`](AGENTS.md) · [`docs/INDEX.md`](docs/INDEX.md) |
| 根据显卡与内存选模型、量化和启动参数 | [`skills/xe-serve-rig-advisor/SKILL.md`](skills/xe-serve-rig-advisor/SKILL.md) |
| 按显卡查阅开箱配置（B570 到 2x B70 / 16 GB RAM） | [`docs/HARDWARE-SETUP-GUIDE.md`](docs/HARDWARE-SETUP-GUIDE.md) |
| 查阅全部 CLI 参数、环境变量与 HTTP 接口 | [`docs/CLI-REFERENCE.md`](docs/CLI-REFERENCE.md) |
| 查看完整实测曲线、社区结果与质量门禁 | [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) · [`docs/RELEASE-CONDITIONS.md`](docs/RELEASE-CONDITIONS.md) |
| 升级指南与版本变更记录 | [`docs/AGENT-UPGRADE-v0.19.0.md`](docs/AGENT-UPGRADE-v0.19.0.md) · [`CHANGELOG.md`](CHANGELOG.md) |

---

## 社区与许可

- **实测提交（可选）：** 运行 `xe-serve bench --endpoint http://127.0.0.1:8000/v1`（加 `--submit` 可提交至 [xecores.com/results](https://xecores.com/results)），或用 `python3 tools/xe_release_bench.py report --model <dir> --profile quick --out hardware_report.md` 生成报告并附在 [原生硬件基准报告](https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml)。
- **社区：** [Discord](https://discord.gg/VvJ5urCfva) · [贡献指南](CONTRIBUTING.md) · [Ko-fi](https://ko-fi.com/sergiiobs) · [b70-launcher GUI](https://github.com/SergiioB/b70-launcher)
- **开源协议：** [Apache-2.0](LICENSE)（请保留 [`NOTICE`](NOTICE) 并参考 [`CITATION.cff`](CITATION.cff)）。
