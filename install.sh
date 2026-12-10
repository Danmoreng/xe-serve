#!/usr/bin/env bash
set -euo pipefail

# xe-serve installer — native C++20 binary (no Python runtime or PyTorch required; optional GHCR Docker image available).
# Checks toolchain + Intel Level Zero + GPU permissions, prepares Xe2 kernels
# (reusing complete local kernels, building with ocloc+python3, or downloading
# a compatible SHA-256-verified release pack), builds Release binary, and checks GPUs.

# Release version and compatible prebuilt kernel pack (78 files across 26 required modules, 0 B spill on bmg_g21 and bmg_g31 + SPIR-V).
XE_SERVE_VERSION="v0.14.0"
KERNEL_PACK_VERSION="v0.14.0"
KERNELS_SHA256="70b8eace24ac5dc30058c26e9760c2d133448f8d7e6e29aa62af1023575b313c"
INSTALL_BIN=0

for arg in "$@"; do
  case "$arg" in
    --install-bin) INSTALL_BIN=1 ;;
    -h|--help)
      echo "Usage: ./install.sh [--install-bin]"
      echo "  Builds build/xe-serve, ensures Xe2 AOT + SPIR-V kernels are present, and verifies Intel GPU detection."
      echo "  --install-bin  Also symlink ~/.local/bin/xe-serve (so 'xe-serve' is in PATH)."
      exit 0
      ;;
    *) echo "Unknown option: $arg" >&2; exit 1 ;;
  esac
done

echo "==> Checking build dependencies (cmake, g++, Level Zero headers/loader)..."
missing=()
command -v cmake >/dev/null 2>&1 || missing+=(cmake)
command -v g++   >/dev/null 2>&1 || missing+=(g++)

LDCONFIG="$(command -v ldconfig 2>/dev/null || ([ -x /sbin/ldconfig ] && echo /sbin/ldconfig) || ([ -x /usr/sbin/ldconfig ] && echo /usr/sbin/ldconfig) || true)"
has_ze_lib=0
if [ -n "$LDCONFIG" ] && "$LDCONFIG" -p 2>/dev/null | grep -q "libze_loader\.so"; then
  has_ze_lib=1
elif compgen -G "/usr/lib/*/libze_loader.so*" >/dev/null 2>&1 || compgen -G "/usr/lib64/libze_loader.so*" >/dev/null 2>&1 || compgen -G "/usr/lib/libze_loader.so*" >/dev/null 2>&1; then
  has_ze_lib=1
fi
if [ "$has_ze_lib" -eq 0 ]; then
  missing+=(libze1/level-zero)
fi
if [ ! -f /usr/include/level_zero/ze_api.h ] && [ ! -f /usr/local/include/level_zero/ze_api.h ]; then
  missing+=(libze-dev/level-zero-devel)
fi

if [ ${#missing[@]} -gt 0 ]; then
  echo "Missing dependencies: ${missing[*]}" >&2
  echo "" >&2
  echo "Install them with:" >&2
  echo "  Ubuntu/Debian: sudo apt-get update && sudo apt-get install -y build-essential cmake libze1 libze-dev intel-opencl-icd libze-intel-gpu1" >&2
  echo "  Fedora:        sudo dnf install -y gcc-c++ cmake oneapi-level-zero oneapi-level-zero-devel intel-compute-runtime" >&2
  echo "  Arch:          sudo pacman -S base-devel cmake level-zero-loader level-zero-headers intel-compute-runtime" >&2
  exit 1
fi

if [ -e /dev/dri/renderD128 ] && [ ! -r /dev/dri/renderD128 ]; then
  echo "[WARNING] /dev/dri/renderD128 is not readable by $(whoami)." >&2
  echo "          Run: sudo usermod -aG render,video $USER && newgrp render" >&2
fi

echo "==> Checking Xe2 kernel binaries (AOT bmg_g21 + bmg_g31 + portable SPIR-V)..."
# Every module kernels/build_all.sh builds (tests/test_kernel_manifest.py keeps the two lists equal).
KERNEL_STEMS="xe2_ops inkling2_ops inkling2_ops_decode128 qwen3_gdn qwen3_dflash2 qwen4_dflash2 qwen4_dflash2_decode128 dflash_xmx inkling2_dspark xebit3_kernels xebit3_kernels_decode128 hf_int4_kernels hf_int4_kernels_decode128 qwen4_ops qwen4_ops_decode128 qwen4_kv_int4 qwen4_kv_int4_decode128 qwen4_kv_manifold qwen4_kv_manifold_decode128 qwen4_loop qwen4_vision qwen4_moe_kernels qwen4_moe_kernels_decode128 qwen4_i8_tiers qwen4_i8_tiers_decode128 qwen4_multislot"
OPTIONAL_KERNEL_STEMS="qwen3_verify_shared_kv"

# Prints the first required module that lacks a binary in the given directory (default: kernels).
missing_kernel() {
  local dir="${1:-kernels}"
  local stem
  for stem in $KERNEL_STEMS; do
    if [ ! -f "${dir}/${stem}.spv" ] || [ ! -f "${dir}/${stem}_bmg_g21.bin" ] || [ ! -f "${dir}/${stem}_bmg_g31.bin" ]; then
      echo "$stem"
      return 0
    fi
  done
}
need_kernels=0
if [ -n "$(missing_kernel)" ]; then
  need_kernels=1
fi
required_sources=()
for source in kernels/*.cl; do
  stem="${source##*/}"
  [[ " $OPTIONAL_KERNEL_STEMS " == *" ${stem%.cl} "* ]] || required_sources+=("$source")
done
SRC_SHA="v0.14.0-abi1:$(cat "${required_sources[@]}" kernels/build_all.sh | sha256sum | awk '{print $1}')"
if [ "$need_kernels" -eq 0 ]; then
  stamp_src="$(cat kernels/.src_sha256 2>/dev/null || true)"
  if [ "$stamp_src" != "$SRC_SHA" ]; then
    need_kernels=1
  fi
fi

download_kernels() {
  if [ -z "$KERNELS_SHA256" ]; then
    echo "Error: No compatible prebuilt kernel pack is pinned for this checkout." >&2
    echo "Install intel-ocloc (and python3) and rebuild kernels locally via:" >&2
    echo "  bash kernels/build_all.sh" >&2
    exit 1
  fi
  local pack_ver="${KERNEL_PACK_VERSION:-$XE_SERVE_VERSION}"
  local tarball="xe-serve-kernels-${pack_ver}.tar.gz"
  local url="https://github.com/SergiioB/xe-serve/releases/download/${pack_ver}/${tarball}"
  if ! command -v curl >/dev/null 2>&1; then
    echo "Error: curl not found and local ocloc build unavailable. Download ${url} into kernels/." >&2
    exit 1
  fi
  local tmp_tar tmp_dir
  tmp_tar="$(mktemp)"
  tmp_dir="$(mktemp -d)"
  trap 'rm -rf "$tmp_tar" "$tmp_dir"' RETURN
  echo "==> Downloading SHA-256-verified kernel pack (${tarball})..."
  if ! curl -fL "$url" -o "$tmp_tar"; then
    echo "Error: failed to download ${url}." >&2
    echo "Rebuild kernels locally via: bash kernels/build_all.sh" >&2
    echo "This requires intel-ocloc (and python3)." >&2
    exit 1
  fi
  local got_sha
  got_sha="$(sha256sum "$tmp_tar" | awk '{print $1}')"
  if [ "$got_sha" != "$KERNELS_SHA256" ]; then
    echo "Error: SHA-256 mismatch for ${tarball} (got ${got_sha}, expected ${KERNELS_SHA256})" >&2
    exit 1
  fi
  tar -xzf "$tmp_tar" -C "$tmp_dir"
  local lacking
  lacking="$(missing_kernel "$tmp_dir")"
  if [ -n "$lacking" ]; then
    echo "Error: kernel pack ${pack_ver} has no binaries for module '${lacking}', which this checkout needs." >&2
    echo "Rebuild kernels locally via: bash kernels/build_all.sh (requires intel-ocloc and python3)." >&2
    exit 1
  fi
  local stem
  for stem in $KERNEL_STEMS; do
    cp -f "${tmp_dir}/${stem}.spv" "${tmp_dir}/${stem}_bmg_g21.bin" "${tmp_dir}/${stem}_bmg_g31.bin" kernels/
  done
  echo "$SRC_SHA" > kernels/.src_sha256
  rm -rf "$tmp_tar" "$tmp_dir"
  trap - RETURN
}

if [ "$need_kernels" -eq 1 ]; then
  if command -v ocloc >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1; then
    echo "==> Building all 26 Xe2 kernel modules locally with ocloc (0-spill verified)..."
    if ONLY_STEMS="${KERNEL_STEMS// /,}" bash kernels/build_all.sh; then
      echo "$SRC_SHA" > kernels/.src_sha256
    else
      if [ -n "$KERNELS_SHA256" ]; then
        echo "[Notice] Local ocloc build failed (e.g. older ocloc without bmg_g31, or IGC 0-spill gate failure on some toolchains such as IGC 2.42.6); falling back to prebuilt kernel pack..." >&2
      fi
      download_kernels
    fi
  else
    download_kernels
  fi
else
  echo "    Found all 25 compiled kernel modules (bmg_g21 + bmg_g31 + SPIR-V) in kernels/."
fi

echo "==> Building xe-serve (Release)..."
cmake -B build -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build -j"$(nproc)"

echo ""
echo "==> Verifying binary and Intel GPU detection..."
./build/xe-serve --version
if ! ./build/xe-serve --list-devices; then
  echo "[Notice] GPU detection skipped (no accessible Intel GPU on this build host)." >&2
fi

if [ "$INSTALL_BIN" -eq 1 ]; then
  mkdir -p "$HOME/.local/bin"
  ln -sf "$(pwd)/build/xe-serve" "$HOME/.local/bin/xe-serve"
  echo ""
  echo "==> Symlinked $HOME/.local/bin/xe-serve -> $(pwd)/build/xe-serve"
fi

echo ""
echo "Ready! Start an OpenAI-compatible server with:"
echo "  ./build/xe-serve serve --model /path/to/your-xebit-model --port 8000"
