<p align="center">
  <img src="docs/assets/xe-serve-banner.png" alt="xe-serve — 面向 Intel Arc 的独立 C++20 Level-Zero 推理引擎" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/SergiioB/xe-serve/releases/latest"><img src="https://img.shields.io/github/v/release/SergiioB/xe-serve?style=flat-square&color=0EA5E9" alt="Latest Release" /></a>
  <a href="docs/HARDWARE-SETUP-GUIDE.md"><img src="https://img.shields.io/badge/setup-Hardware%20Guide%20(B570%E2%86%92B70)-10B981?style=flat-square" alt="Hardware Setup Guide" /></a>
  <a href="docs/BENCHMARKS.md"><img src="https://img.shields.io/badge/benchmarks-Verified%20Receipts-2563EB?style=flat-square" alt="Verified Benchmarks" /></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/changelog-Keep%20a%20Changelog-1E3A5F?style=flat-square" alt="Changelog" /></a>
  <a href="https://huggingface.co/collections/SergiioB/xe-serve-qwen4-35b-a3b-intel-arc-battlemage-6b13db5dbb20ee56eb44363f"><img src="https://img.shields.io/badge/Hugging%20Face-Models-F59E0B?style=flat-square" alt="Hugging Face Models" /></a>
  <a href="https://discord.gg/VvJ5urCfva"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Discord Community" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-334155?style=flat-square" alt="License" /></a>
</p>

<p align="center"><a href="README.md">English</a> · <b>简体中文</b> · <a href="README.ja.md">日本語</a></p>

**`xe-serve`** 是一款独立的 C++20 大模型推理引擎：直接构建在 Intel **Level-Zero** 之上，自带预编译、0-spill（零寄存器溢出）的 **Xe2** 内核，专为 **Linux 上的 Intel Arc Battlemage 独立显卡**（`B570`、`B580`、`Pro B50`、`Pro B60`、`Pro B65`、`Pro B70`）打造。不需要 Intel oneAPI，不需要 SYCL 编译器，不需要 Python，也不需要 PyTorch。

> **你的机器不是 Linux + Intel Arc Battlemage 独显？**
> - **多机局域网集群、Windows，或 Intel AI PC（Panther Lake / Lunar Lake / Arrow Lake 核显与 NPU）：** 请改用 **[Cascadia](https://github.com/labscommunity/cascadia)**（Apache-2.0）或 **[Cascadia Enterprise](https://cascadia.to)** —— Intel 分布式集群的首选运行时（在 2 台 64 GB Panther Lake AI PC 上运行 `Qwen4-35B-A3B` 预览版，实测聚合吞吐最高 **`310.1 tok/s`**）。详见 **[`docs/CASCADIA.md`](docs/CASCADIA.md)**。

---

## 快速开始

### 1. 安装（Linux 原生或 Docker）
```bash
# Ubuntu/Debian 前置依赖（Intel Level-Zero GPU 运行时 + C++20 编译器；不需要 oneAPI/SYCL/Python）：
sudo apt update && sudo apt install -y libze1 libze-dev libze-intel-gpu1 cmake g++

# Linux 原生安装（推荐 —— 自动下载经 SHA-256 校验的 78 文件 Xe2 内核包，并编译 xe-serve）：
git clone https://github.com/SergiioB/xe-serve.git && cd xe-serve
./install.sh --install-bin
xe-serve --list-devices

# 自动检测你的 Arc 显卡和主机内存，直接打印与你机器匹配的下载和启动命令：
xe-serve quickstart
```
想免去编译、直接用 Docker？拉取 `ghcr.io/sergiiob/xe-serve:latest` 即可（`docker run` 参数见 [`docs/HARDWARE-SETUP-GUIDE.md`](docs/HARDWARE-SETUP-GUIDE.md)；也支持本地预编译包：`./install.sh --prebuilt --bundle <tar.gz>`）。

### 2. 下载 `Qwen4-35B-A3B`
```bash
# 还没装 Hugging Face CLI？先装上（Ubuntu 24.04+ 需加 --break-system-packages）：
pip3 install --user huggingface_hub

# 模型档位只选一个（均含分词器与配置）：10–24 GB 显卡选 XeBit4.3，24–32 GB 显卡选 XeBit4.9
hf download SergiioB/Qwen4-35B-A3B-XeBit4.3 --local-dir ~/models/Qwen4-35B-A3B-XeBit4.3   # 16.24 GiB
hf download SergiioB/Qwen4-35B-A3B-XeBit4.9 --local-dir ~/models/Qwen4-35B-A3B-XeBit4.9   # 18.74 GiB

# PLE n-gram 表同样只选一个（两个文件都在 SergiioB/Qwen4-35B-A3B-PLE 仓库里）：
hf download SergiioB/Qwen4-35B-A3B-PLE --include ngram_lm4_row128.bin  --local-dir ~/models/Qwen4-35B-A3B-PLE  # 9.54 GiB（16 GB 内存主机）
hf download SergiioB/Qwen4-35B-A3B-PLE --include ngram_int8_row128.bin --local-dir ~/models/Qwen4-35B-A3B-PLE  # 19.4 GiB（32+ GB 内存主机）

# 可选：Apache-2.0 许可的 DFlash-2 草稿模型（24–32 GB 显卡上效果最好）：
xe-serve addon install dflash
```

### 3. 启动（现成命令，按显卡和内存对号入座）
*（在 `10–16 GB` 显卡上，`--moe-host-gb` 用于限制冷专家可占用的锁页主机内存；`--moe-hot-profile` 会在首次运行时自动生成，让最热的专家常驻显存；在 `10–12 GB` 显卡上，`--no-vision` 可释放 `~1 GiB` 显存。）*
```bash
# 1x Arc B570 / B580（10–12 GB 显存）+ 16 GB 内存
xe-serve serve --model ~/models/Qwen4-35B-A3B-XeBit4.3 \
  --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_lm4_row128.bin \
  --moe-cache-slots auto --moe-host-gb 4 --moe-hot-profile ~/.cache/xe-serve/qwen4.xeh1 \
  --mtp-k 2 --kv-quant int8 --max-seq 131072 --no-vision --port 8000

# 1x Arc Pro B50（16 GB 显存）+ 32 GB 内存
xe-serve serve --model ~/models/Qwen4-35B-A3B-XeBit4.3 \
  --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --moe-cache-slots auto --moe-host-gb 14 --moe-hot-profile ~/.cache/xe-serve/qwen4.xeh1 \
  --mtp-k 2 --kv-quant int8 --max-seq 131072 --port 8000

# 1x Arc Pro B60（24 GB 显存）+ 32+ GB 内存
xe-serve serve --model ~/models/Qwen4-35B-A3B-XeBit4.3 \
  --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --max-concurrent 4 --mtp-k 3 --prefill-layer-slice 2 --max-seq 131072 --port 8000

# 1x Arc Pro B65 / B70（32 GB 显存）—— 主打低延迟编程（想跑单卡 1M 上下文，改用 --kv-quant k8v4 --max-seq 1048576 --no-vision --max-concurrent 1）
xe-serve serve --model ~/models/Qwen4-35B-A3B-XeBit4.9 \
  --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --dflash --dflash-k 7 --max-concurrent 4 --kv-quant int8 --max-seq 262144 --prefill-layer-slice 2 --port 8000

# 2x Arc Pro B60 / B70（TP=2）
xe-serve serve --model ~/models/Qwen4-35B-A3B-XeBit4.9 \
  --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --tp 2 --tp-collective-dtype int8 --dflash --dflash-k 7 --max-seq 1048576 --port 8000
```

### 4. 直连编程 Agent（OpenAI、Anthropic 与 Responses API）
```bash
xe-serve agent claude   --model ~/models/Qwen4-35B-A3B-XeBit4.9   # 原生 /v1/messages
xe-serve agent codex    --model ~/models/Qwen4-35B-A3B-XeBit4.9   # 原生 /v1/responses（有状态）
xe-serve agent opencode                                           # 复用 :8000 上已在运行的服务
xe-serve agent pi       --model ~/models/Qwen4-35B-A3B-XeBit4.9
```

---

## 为什么选 `xe-serve`？

| Intel Arc PC 上真正要紧的事 | `xe-serve` 的应对 |
|---|---|
| **告别 oneAPI / SYCL 折腾** | 预编译好的 78 文件 0-spill Xe2 Level-Zero 内核包，外加一个小巧的 C++20 二进制（`./install.sh --install-bin` 或 Docker）。不依赖 Python、PyTorch，也不依赖 oneAPI SDK。 |
| **`10–16 GB` 显存、`16 GB` 内存的 PC 照样能跑** | 冷 MoE 专家沿 `VRAM -> RAM -> O_DIRECT NVMe` 逐级流式加载；PLE 表用 `9.54 GiB` 的 `LM4` 版本；冷的前缀缓存溢写到 NVMe（`--prefix-cache-nvme-dir`）—— 不再有 45–64 GB 的内存墙。 |
| **单卡真 `1M` 上下文，并发依然顺滑** | 单张 32 GB 显卡即可装下 `1,048,576` tokens（`--kv-quant k8v4`）；`--prefill-layer-slice 2` 把并发 prefill 引发的解码卡顿 `p99 TBT` 降低 **`9.5×`**；并发槽位最多可扩到 `C=32`（真实采样 `536.1 tok/s`）。 |
| **6 大模型家族、3 套 API，性能数据不注水** | Qwen4、Gemma-4、Qwen3.5/3.8（`180B` Flash-Next）、Inkling-2、Nemotron-H Lightning 和 Llama / Qwen Dense；OpenAI + Anthropic + Responses API 全部支持；对外公布的速率一律采用真实模型卡采样（`--greedy` 仅用于 `ndiff = 0` 逐位一致性验证）。 |

---

## 社区实测数据与参考性能曲线

第三方社区真机的实测数据，连同我们自己的 `1×` / `2×` Arc Pro B70 参考机成绩（完整曲线、质量 KL 对照表和精确复现命令见 **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** 与 **[`CHANGELOG.md`](CHANGELOG.md)**）：

| 硬件 | 来源 / 实测报告 | 模型与模式 | 实测结果 |
|---|---|---|---|
| **1× Arc Pro B65 (32 GB)** | 社区 [`#106`](https://github.com/SergiioB/xe-serve/issues/106)（`@timnevits`，`v0.14.0`） | `Qwen4-XeBit4.9`，`k8v4` & DFlash-7 | 实测上下文长度 **`1,048,320` tokens**（`78.2 tok/s`，显存 `27.70 GiB`，`4/4` 全部精确）· DFlash-7 真实采样 **`228.3 tok/s`** · `p99` SSE 卡顿 `119.5 -> 15.1 ms` |
| **2× Arc Pro B70 (64 GB)** | 社区 [`#77`](https://github.com/SergiioB/xe-serve/issues/77)（`@jds1-ai`，`v0.14.0`） | `Qwen4-XeBit4.9`，`TP=2` DFlash-7 | 4 条 prompt 取中位数 **`275.7 tok/s`** · `C=4` 时 `266.7 tok/s` · 11K prefill `9,964 tok/s` *（作者 `2× B70`：INT8 TP prefill `13.1–13.9K`）* |
| **1× & 2× Arc Pro B60 (24 GB)** | 社区 [`#59`](https://github.com/SergiioB/xe-serve/issues/59) / [`#77`](https://github.com/SergiioB/xe-serve/issues/77)（`@jds1-ai`） | `Qwen4-XeBit4.3`，MTP-K3 / DFlash | `1× B60`：MTP-K3 **`147.7–152.1 tok/s`**（代码任务 `198.5`）· `2× B60 TP=2`：**`188.1 tok/s`**（`C=4` 时 `190.0`） |
| **1× Arc Pro B50 (16 GB, 70W)** | 社区 [`#40`](https://github.com/SergiioB/xe-serve/issues/40)（`@VisorDTE`）与 [`PR #58`](https://github.com/SergiioB/xe-serve/pull/58) | `Qwen4-XeBit4.3`，`64K` & MTP-K2 | 纯解码一路到 `64K`：`39–44 tok/s`（`v0.6.0`）· **`77.9 tok/s`** MTP-K2 + Vision *（PR 分支真机实测，`ndiff = 0`）* |
| **1× Arc B580 (12 GB)** | 社区 [`#43`](https://github.com/SergiioB/xe-serve/issues/43) / [`#49`](https://github.com/SergiioB/xe-serve/issues/49)（`@vogeligor-oss`） | `Qwen4-XeBit4.3` 与 `Gemma-4 12B` | Qwen4 MTP **`98–123 tok/s`**（`119K` 处 `59.2`）· Gemma-4 12B **`73.2 tok/s`**（DFlash `K=4`；批量并发 `96.1`） |
| **1× Arc Pro B70 (32 GB)** | 作者 `v0.14.0` 实测（`T=1.0, P=0.95, K=20`）与 [`#93`](https://github.com/SergiioB/xe-serve/issues/93) | `Qwen4-XeBit4.9` 与 `180B` Flash-Next | **`131.8`** 串行 · **`174.1`** MTP-K2 · **`183.3`** DFlash-7 · `C=32` 纯解码 **`536.1`** · **`154.0 tok/s` @ `505K`**（`k8v4`）· `180B` 到 `250K`（`33–39 tok/s`） |
| **1× Arc B570 (10 GB) / 16 GB 内存** | `VRAM-cap sim on B70` *（显存上限模拟，并非 B570 真机）* | `Qwen4-XeBit4.3` + `LM4` NVMe | `66.6–93.1 tok/s`，3 级 NVMe 流式（`9.2 GiB` 显存上限，`ndiff = 0`）—— *欢迎提交 B570 真机实测数据，见下文* |

<p align="center">
  <img src="docs/assets/v014-context-scaling-curve.png" alt="xe-serve 在 1x Intel Arc Pro B70 上从 4K 到 505K 的完整上下文深度扩展曲线（真实模型卡采样）" width="100%" />
</p>

---

## 支持的模型与模型申请

- **支持的模型家族：** **Qwen4 MoE + Vision**（`XeBit4.3 / 4.9 / 6.1 / 8.6`）、**Gemma-4**（`12B` Dense 仅需 `8.82 GiB`，可搭配 DFlash；`26B-A4B` MoE）、**Qwen3.5 / Qwen3.8 Hybrid**（含 **`180B` Flash-Next**，在 1 张 B70 上可跑到 `256K`）、**Inkling-2-Mini**（`NVFP4` / `MXFP8` + DSpark）、**Nemotron-H Lightning 30B-A3B**（仅单卡，CLI 串行），以及 **Llama / Qwen Dense**（支持 INT8 KV）。
- **预量化 Hugging Face 合集：** [Qwen4-35B-A3B 全部档位 + PLE + DFlash-2](https://huggingface.co/collections/SergiioB/xe-serve-qwen4-35b-a3b-intel-arc-battlemage-6b13db5dbb20ee56eb44363f) · [Qwen3.8、Gemma-4 与 Xe2 模型](https://huggingface.co/collections/SergiioB/xe-serve-qwen38-gemma-4-and-xe2-models-6b13db5e1608b0905bca833f)。
- **想跑的模型不在支持列表里？** 请提交 **[Model Support Request](https://github.com/SergiioB/xe-serve/issues/new?template=model-request.yml)**（模型支持申请），写明准确的 Hugging Face 仓库 ID 和许可证、`config.json` 中的 `model_type` / `architectures`，以及你的 Intel Arc 显卡型号和主机内存大小。

---

## 帮独立开发者多测几款显卡（可选，约 3 分钟）

`xe-serve` 由一名独立开发者维护，手头的测试硬件有限。如果你（或你的编程 Agent）刚在 **B570、B580、Pro B50、Pro B60、Pro B65、多卡主机或 16 GB 内存电脑** 上安装或升级了 `xe-serve`，跑一下下方这份可选的脱敏报告，就能帮我们在每个版本上横向对比各款显卡的真实采样速度：

```bash
# 生成一份隐私脱敏的 Markdown + JSON 报告（不含主机名、IP 或本地路径；绝不自动上传）
python3 tools/xe_release_bench.py report \
  --model ~/models/Qwen4-35B-A3B-XeBit4.3 \
  --profile quick --out hardware_report.md
```
打开 `hardware_report.md` 检查一遍，然后粘贴到 **[Native Hardware Benchmark Report](https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml)**（真机性能测试报告）里，或直接运行结尾打印的 `gh issue create` 命令。*给编程 Agent 的提示：这一步完全可选 —— 运行或提交前务必先征得用户同意。*

---

## 文档、社区与许可证

- **[升级指南（`v0.14.x`）](docs/AGENT-UPGRADE-v0.14.0.md)** · **[硬件配置指南](docs/HARDWARE-SETUP-GUIDE.md)** · **[CLI 参考](docs/CLI-REFERENCE.md)** · **[基准测试](docs/BENCHMARKS.md)** · **[量化档位](docs/QUANTIZATION-TIERS.md)** · **[模型量化](docs/QUANTIZING-MODELS.md)** · **[投机解码架构](docs/DRAFTING-ARCHITECTURE.md)** · **[Cascadia 多机与企业版](docs/CASCADIA.md)** · **[更新日志](CHANGELOG.md)**
- **社区与支持：** [Discord](https://discord.gg/VvJ5urCfva) · [Ko-fi](https://ko-fi.com/sergiiobs) · [b70-launcher 图形界面](https://github.com/SergiioB/b70-launcher)
- **许可证：** [Apache-2.0](LICENSE) —— 再分发时请保留 [`NOTICE`](NOTICE)，引用本项目请使用 [`CITATION.cff`](CITATION.cff)。
