<p align="center">
  <img src="docs/assets/xe-serve-banner.png" alt="xe-serve — Intel Arc 向けスタンドアロン C++20 Level-Zero 推論エンジン" width="100%" />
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

<p align="center"><a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <b>日本語</b> · <a href="https://discord.gg/VvJ5urCfva">Discord コミュニティに参加</a></p>

`xe-serve` は、Intel Level-Zero 上に直接実装されたスタンドアロン C++20 LLM 推論エンジンです。事前ビルドかつハードゲート検証済みの **0-spill Xe2** カーネルを同梱し、Linux 上の全 Intel Arc Battlemage 単体 GPU（`B570`、`B580`、`Pro B50`、`Pro B60`、`Pro B65`、`Pro B65 Super`、`Pro B70`）に対応します。

- **oneAPI / SYCL / Python / PyTorch 不要：** `g++` + `libze1` と SHA-256 検証済み AOT カーネルパック（`bmg_g21`、`bmg_g31`、SPIR-V）のみでビルド可能。プリビルドアーカイブや Docker でも導入できます。
- **標準 Hugging Face 重みをそのまま実行：** 9 モデルファミリーで公開 EXL3 (`mul1`) を変換ゼロで直接実行し、INT4 QAT・FP8・MXFP4・BF16・XeBit にもネイティブ対応。ダウンロード前の互換確認には [`skills/xe-serve-quant-finder/SKILL.md`](skills/xe-serve-quant-finder/SKILL.md)（`tools/xe_check_hf_quant.py`）を使用できます。
- **`10–32 GB` 全カード & `16 GB` RAM PC をカバー：** 3 階層 `VRAM -> RAM -> O_DIRECT NVMe` MoE ストリーミング、`9.54 GiB` `LM4` PLE テーブル、単一カード `1M` コンテキスト（`k8v4` / `int4`）、マルチ GPU（`--tp 2`、`--pp auto`、`--ep 2`）に対応。
- **品質重視のサービング：** OpenAI Chat・Anthropic Messages (`/v1/messages`)・OpenAI Responses (`/v1/responses`) をネイティブ提供し、ロスレス投機デコード（`ndiff = 0`）と実サンプリング計測（`T > 0`）を徹底します。

## `xe-serve` が他と違う理由

| 観点 | 一般的なローカル / GPU 推論スタック | `xe-serve` |
|---|---|---|
| **重みと量子化** | 独自ベイク、エンジン専用リパック、100 GB 超の事前変換パイプライン | **標準の公開 Hugging Face チェックポイント** — 変換ゼロの **EXL3 (`mul1`)**、MXFP4、FP8、INT4 QAT、BF16 にネイティブ対応 |
| **ツールチェーンとカーネル** | 数 GB の oneAPI / SYCL / PyTorch ランタイム、JIT 停止、未検証のレジスタスピル | **純粋な C++20 + Level-Zero** + SHA-256 検証済み **`0 B`-spill AOT パック**（`bmg_g21`、`bmg_g31`、ゼロ FP64 SPIR-V） |
| **投機デコード** | 近似ドラフトや greedy 限定高速化により元モデルから出力がドリフト | **ビット完全一致のロスレスドラフト（`ndiff = 0`、`drafts > 0` 検証済み）** — MTP、DFlash-2、Glimpse、SoloSpec 対応 |
| **ベンチマークと品質保証** | `T=0` 決定論的スコアの見出し、短プロンプト偏重、量子化劣化の未検証 | **実モデルカードサンプリング（`T > 0`、`n=3` 中央値）**で `4K -> 256K+` を計測（greedy 見出し不使用）。多領域 **KL vs BF16**・**NIAH 再現率**・200+ の CI/Sanitizer スイートで保証 |
| **ハードウェアとコンテキスト** | 単層 VRAM 前提（32 GB 前提や `128K` 上限） | **`10–32 GB` Arc + `16 GB` RAM を完全カバー** — 3 階層 `VRAM -> RAM -> NVMe` MoE、ゼロコピーページ KV、単一カード `1M`、`--tp 2` / `--pp auto` |

> **Cascadia を使うべきケース：** Windows、複数 PC の LAN クラスタ、または Intel AI PC（Panther Lake / Lunar Lake / Arrow Lake iGPU・NPU）では **[Cascadia](https://github.com/labscommunity/cascadia)**（Apache-2.0）または **[Cascadia Enterprise](https://cascadia.to)** を使用してください。詳細は [`docs/CASCADIA.md`](docs/CASCADIA.md)。

---

## クイックスタート

### 1. インストール（Linux ネイティブ / Docker）
```bash
# Ubuntu/Debian の前提パッケージ（Level-Zero GPU ランタイム + C++20 コンパイラ）
sudo apt update && sudo apt install -y libze1 libze-dev libze-intel-gpu1 cmake g++

# ソースからビルド（SHA-256 検証済み Xe2 カーネルパック同梱）
git clone https://github.com/SergiioB/xe-serve.git && cd xe-serve
./install.sh --install-bin

# 日常コマンド
xe-serve quickstart                 # Arc GPU と RAM を自動検出し、推奨コマンドを表示
xe-serve launcher --open            # ローカル Web UI（http://127.0.0.1:8080）
xe-serve run --model ~/models/...   # 自動プロファイル起動（明示フラグ優先）
xe-serve update                     # ソース更新（--prebuilt でビルド不要インストール）
```
Docker イメージは `ghcr.io/sergiiob/xe-serve:stable`（プレリリースは `:edge`）で公開しています。詳細は [`docs/UPGRADING.md`](docs/UPGRADING.md)。

### 2. `Qwen4-35B-A3B` のダウンロードと実行
```bash
pip3 install --user huggingface_hub  # Ubuntu 24.04+ では --break-system-packages を追加

# EXL3 量子化版を 1 つ取得（変換不要；--exclude で重複する 19.37 GiB ngram を除外）
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 4.17bpw_h5_ng8 --exclude ngram_embedding.safetensors --local-dir ~/models/Qwen4-35B-A3B-exl3-4.17  # 17.19 GiB
hf download SergiioB/Qwen4-35B-A3B-PLE --include "ngram_int8_row128.bin" --include "qwen4_mtp_1207_xebit4.safetensors" --local-dir ~/models/Qwen4-35B-A3B-PLE

# サーバー起動（1x Pro B60 / B65 / B70 推奨）
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 \
  --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --mtp-weights ~/models/Qwen4-35B-A3B-PLE/qwen4_mtp_1207_xebit4.safetensors --mtp-k 2 \
  --kv-quant int8 --max-seq 262144 --host 127.0.0.1 --port 8000
```
`10–16 GB` GPU（B570 / B580 / Pro B50）や `16 GB` RAM PC 向けの設定は [`docs/HARDWARE-SETUP-GUIDE.md`](docs/HARDWARE-SETUP-GUIDE.md) を参照してください。

---

## 対応モデル（11 モデルファミリー）

**Qwen4-35B-A3B**（テキスト・視覚・`--loop`・`--lora`・EXL3 & XeBit）、**Meta Muse Glimmer 1.5**（`30B` INT4 QAT / EXL3・50L 視覚・`DFlash-2`・`1M` Q4 KV）、**Mistral 5 / NemoChonk**（`Nano 95B` & `Flash 422B` MXFP4 / EXL3・Depth-3 MTP・Pixtral 視覚）、**DeepSeek-V4.1-Flash**（`748B`/`763B` EXL3 / FP8 / MXFP4・DSpark）、**GLM-5.3-Flash**（`318B` EXL3・Layer-45 MTP）、**Gemma-4**（`E2B`–`31B`）、**Qwen3.8 / 3.5**（`27B` & `180B`）、**NemotronH / Cascade-3**（`30B-A3B`・XML ツール呼び出し）、**LiquidAI LFM3**（`1.7B` BF16 + `DFlash-2`）、**Llama-3.1 / 3.3**、**Inkling-2**。

- 対応してほしいモデルがある場合は [モデル対応リクエスト](https://github.com/SergiioB/xe-serve/issues/new?template=model-request.yml) からご要望ください。

---

## ドキュメント & エージェント案内

| 目的 | 参照先 |
|---|---|
| リポジトリ構成・ビルド規約・設計不変条件 | [`AGENTS.md`](AGENTS.md) · [`docs/INDEX.md`](docs/INDEX.md) |
| GPU × RAM に最適なモデルと起動フラグの選定 | [`skills/xe-serve-rig-advisor/SKILL.md`](skills/xe-serve-rig-advisor/SKILL.md) |
| カード別セットアップガイド（B570 〜 2x B70 / 16 GB RAM） | [`docs/HARDWARE-SETUP-GUIDE.md`](docs/HARDWARE-SETUP-GUIDE.md) |
| 全 CLI フラグ・環境変数・HTTP エンドポイント | [`docs/CLI-REFERENCE.md`](docs/CLI-REFERENCE.md) |
| 詳細ベンチマーク・コンテキスト曲線・品質ゲート | [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) · [`docs/RELEASE-CONDITIONS.md`](docs/RELEASE-CONDITIONS.md) |
| アップグレードガイドと変更履歴 | [`docs/AGENT-UPGRADE-v0.19.0.md`](docs/AGENT-UPGRADE-v0.19.0.md) · [`CHANGELOG.md`](CHANGELOG.md) |

---

## コミュニティとライセンス

- **実測レポート提出（任意）：** `xe-serve bench --endpoint http://127.0.0.1:8000/v1`（`--submit` で [xecores.com/results](https://xecores.com/results) に送信可能）、または `python3 tools/xe_release_bench.py report --model <dir> --profile quick --out hardware_report.md` で生成し [ネイティブハードウェア計測レポート](https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml) へ添付できます。
- **コミュニティ：** [Discord](https://discord.gg/VvJ5urCfva) · [貢献ガイド](CONTRIBUTING.md) · [Ko-fi](https://ko-fi.com/sergiiobs) · [b70-launcher GUI](https://github.com/SergiioB/b70-launcher)
- **ライセンス：** [Apache-2.0](LICENSE)（[`NOTICE`](NOTICE) を保持し、[`CITATION.cff`](CITATION.cff) で引用してください）。
