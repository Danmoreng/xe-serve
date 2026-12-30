#!/usr/bin/env bash
set -euo pipefail

# xe-serve installer — native C++20 binary (no Python runtime or PyTorch required; optional GHCR Docker image available).
# Checks toolchain + Intel Level Zero + GPU permissions, prepares Xe2 kernels
# (reusing complete local kernels, building with ocloc+python3, or downloading
# a compatible SHA-256-verified release pack), builds Release binary, and checks GPUs.

# Release version and compatible prebuilt kernel pack (114 required / 177 pack files across 38 required + 21 optional modules; tree also builds optional xe_certified_lm_head and xe_p2p_mailbox, 0 B spill on bmg_g21 and bmg_g31 + SPIR-V).
XE_SERVE_VERSION="v0.20.1"
KERNEL_PACK_VERSION="v0.20.0"
KERNELS_SHA256="540c9ff88a05590ef2cb5538a01248bca97d2278a07caa190256472df3fee684"
PREBUILT_BUNDLE_SHA256=""
INSTALL_BIN=0
PREBUILT=0
UPDATE_MODE=0
UPDATE_CHECK_ONLY=0
UPDATE_INCLUDE_PRE=0
PREBUILT_BUNDLE=""
PREBUILT_SHA256_ARG=""
PREBUILT_PREFIX="${HOME}/.local/share/xe-serve"
PREBUILT_BIN_DIR="${HOME}/.local/bin"

# Every module kernels/build_all.sh builds (tests/test_kernel_manifest.py keeps the two lists equal).
KERNEL_STEMS="xe2_ops inkling2_ops inkling2_ops_decode128 qwen3_gdn qwen3_dflash2 qwen4_dflash2 qwen4_dflash2_decode128 dflash_xmx inkling2_dspark xebit3_kernels xebit3_kernels_decode128 hf_int4_kernels hf_int4_kernels_decode128 qwen4_ops qwen4_ops_decode128 qwen4_kv_int4 qwen4_kv_int4_decode128 qwen4_kv_manifold qwen4_kv_manifold_decode128 qwen4_loop qwen4_vision qwen4_moe_kernels qwen4_moe_kernels_decode128 qwen4_i8_tiers qwen4_i8_tiers_decode128 qwen4_multislot qwen4_exl3 qwen4_exl3_decode128 exl3_dense_prefill_l2 glm5_next_ops glm5_next_ops_decode128 deepseek_v41_ops deepseek_v41_ops_decode128 nemochonk_ops nemochonk_ops_decode128 nemochonk_exl3_ops muse_glimmer_ops muse_glimmer_ops_decode128"
OPTIONAL_KERNEL_STEMS="qwen3_verify_shared_kv xe2_ops_decode128 qwen4_tree nemochonk_vision qwen4_qsa_crht2b qwen4_paged_kv muse_paged_kv xedraft_v2_l2_head lfm3_ops hy41_ops hy41_ops_decode128 hy41_xmx_ops hy41_xmx_ops_decode128 hy41_dfly_ops hy41_gpu_route hy41_exl3_ops xefitq_v4_decode xefitq_v4_prefill xefitq_v4_batch_xmx xefitq_v4_moe xefitq_v4_moe_decode128 xe_certified_lm_head minicpmo55_ops minicpmo55_ops_decode128 xe_p2p_mailbox"
KERNEL_STEM_COUNT="$(set -- $KERNEL_STEMS; echo $#)"
KERNEL_BIN_COUNT=$((KERNEL_STEM_COUNT * 3))

# Prints the first required module that lacks a binary in the given directory (default: kernels).
missing_kernel() {
  local dir="${1:-kernels}"
  local stem file symbol
  for stem in $KERNEL_STEMS; do
    if [ ! -s "${dir}/${stem}.spv" ] || [ ! -s "${dir}/${stem}_bmg_g21.bin" ] || [ ! -s "${dir}/${stem}_bmg_g31.bin" ]; then
      echo "$stem"
      return 0
    fi
  done
  for file in "$dir"/xe2_ops{.spv,_bmg_g21.bin,_bmg_g31.bin}; do
    for symbol in nh_mamba_conv_silu_step_slots_bf16 nh_mamba_ssm_step_slots_bf16 nh_qkv_rope_store_slots_bf16 attn_gqa_bf16_d128_slots; do
      if ! LC_ALL=C grep -aFqw -- "$symbol" "$file"; then
        echo "${file##*/}: missing $symbol"
        return 0
      fi
    done
  done
}

if [[ ${1:-} == --verify-kernel-dir && $# == 2 ]]; then
  lacking="$(missing_kernel "$2")"
  if [[ -n $lacking ]]; then
    echo "Incompatible kernel pack: $lacking" >&2
    exit 1
  fi
  exit 0
fi

has_level_zero_loader() {
  local ldcfg
  ldcfg="$(command -v ldconfig 2>/dev/null || ([ -x /sbin/ldconfig ] && echo /sbin/ldconfig) || ([ -x /usr/sbin/ldconfig ] && echo /usr/sbin/ldconfig) || true)"
  if [ -n "$ldcfg" ] && "$ldcfg" -p 2>/dev/null | grep -q "libze_loader\.so"; then
    return 0
  elif compgen -G "/usr/lib/*/libze_loader.so*" >/dev/null 2>&1 || compgen -G "/usr/lib64/libze_loader.so*" >/dev/null 2>&1 || compgen -G "/usr/lib/libze_loader.so*" >/dev/null 2>&1; then
    return 0
  fi
  return 1
}

report_gpu_detection() {
  local xe_bin="$1"
  local dev_out=""
  if ! dev_out="$("$xe_bin" --list-devices 2>/dev/null)"; then
    echo "[Notice] GPU detection skipped (no accessible Intel GPU or libze_loader on this host)." >&2
    return 0
  fi
  printf '%s\n' "$dev_out"
  if printf '%s\n' "$dev_out" | grep -qE 'arch=(lnl_m|ptl)\b'; then
    echo "[Info] Detected Intel Lunar Lake (lnl_m) / Panther Lake (ptl) integrated GPU (UMA)."
    echo "       Portable SPIR-V JIT works out of the box (no discrete Battlemage card required)."
    if printf '%s\n' "$dev_out" | grep -qE 'arch=ptl\b'; then
      echo "       Panther Lake (ptl) automatically defaults --prefill-chunk to 8 for exact output."
    fi
    echo "       Optional native AOT build: KERNEL_DEVS=lnl_m,ptl bash kernels/build_all.sh (requires ocloc with lnl_m/ptl support)."
  elif printf '%s\n' "$dev_out" | grep -qE 'arch=bmg_g(21|31)\b'; then
    echo "[Info] Detected discrete Intel Arc Battlemage GPU (native AOT kernels ready)."
  fi
}

while [ $# -gt 0 ]; do
  case "$1" in
    --install-bin) INSTALL_BIN=1; shift ;;
    --prebuilt) PREBUILT=1; INSTALL_BIN=1; shift ;;
    --update) UPDATE_MODE=1; INSTALL_BIN=1; shift ;;
    --check) UPDATE_CHECK_ONLY=1; shift ;;
    --pre) UPDATE_INCLUDE_PRE=1; shift ;;
    --bundle)
      [ $# -ge 2 ] || { echo "Error: missing value for --bundle" >&2; exit 1; }
      PREBUILT=1; INSTALL_BIN=1; PREBUILT_BUNDLE="$2"; shift 2 ;;
    --bundle-sha256)
      [ $# -ge 2 ] || { echo "Error: missing value for --bundle-sha256" >&2; exit 1; }
      PREBUILT_SHA256_ARG="$2"; shift 2 ;;
    --prefix)
      [ $# -ge 2 ] || { echo "Error: missing value for --prefix" >&2; exit 1; }
      PREBUILT_PREFIX="$2"; shift 2 ;;
    --bin-dir)
      [ $# -ge 2 ] || { echo "Error: missing value for --bin-dir" >&2; exit 1; }
      PREBUILT_BIN_DIR="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: ./install.sh [--install-bin] | [--update [--check] [--prebuilt] [--pre]] | [--prebuilt [--bundle <tar.gz>] [--bundle-sha256 <hex>] [--prefix <dir>] [--bin-dir <dir>]]"
      echo "  Default: builds build/xe-serve from source, ensures Xe2/Xe3 AOT + portable SPIR-V kernels are present, and verifies Intel GPU detection."
      echo "  --install-bin       Also symlink ~/.local/bin/xe-serve (so 'xe-serve' is in PATH)."
      echo "  --update            Check for the latest release and upgrade cleanly (weights stay 100% compatible)."
      echo "  --check             With --update: report available version without modifying files."
      echo "  --pre               With --update: include pre-releases (-rc.N) in addition to stable releases."
      echo "  --prebuilt          Install SHA-256-verified prebuilt xe-serve binary + ${KERNEL_BIN_COUNT} Xe2 kernels (no cmake/g++ required)."
      echo "  --bundle <tar.gz>   Use a local prebuilt bundle archive created by tools/package_release_bundle.sh (implies --prebuilt)."
      echo "  --bundle-sha256 HEX Expected SHA-256 hex digest for the prebuilt tarball."
      echo "  --prefix <dir>      Install directory for --prebuilt (default: ~/.local/share/xe-serve)."
      echo "  --bin-dir <dir>     Symlink directory for --prebuilt (default: ~/.local/bin)."
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

install_prebuilt() {
  echo "==> Checking runtime dependencies (Intel Level Zero loader; no cmake/g++ needed)..."
  if ! has_level_zero_loader; then
    echo "Warning: libze_loader.so was not found in standard library paths." >&2
    echo "Install Intel Level Zero runtime packages before running GPU inference:" >&2
    echo "  Ubuntu/Debian: sudo apt-get update && sudo apt-get install -y libze1 intel-opencl-icd libze-intel-gpu1" >&2
    echo "  Fedora:        sudo dnf install -y oneapi-level-zero intel-compute-runtime" >&2
    echo "  Arch:          sudo pacman -S level-zero-loader intel-compute-runtime" >&2
  fi
  if [ -e /dev/dri/renderD128 ] && [ ! -r /dev/dri/renderD128 ]; then
    echo "[WARNING] /dev/dri/renderD128 is not readable by $(whoami)." >&2
    echo "          Run: sudo usermod -aG render,video $USER && newgrp render" >&2
  fi

  local expected_sha="${PREBUILT_SHA256_ARG:-$PREBUILT_BUNDLE_SHA256}"
  local tmp_tar="" tmp_dir="" tar_path=""
  tmp_dir="$(mktemp -d)"
  trap 'rm -rf "$tmp_dir" ${tmp_tar:+"$tmp_tar"}' RETURN

  if [ -n "$PREBUILT_BUNDLE" ]; then
    if [ ! -f "$PREBUILT_BUNDLE" ]; then
      echo "Error: prebuilt bundle not found: ${PREBUILT_BUNDLE}" >&2
      exit 1
    fi
    tar_path="$PREBUILT_BUNDLE"
    if [ -z "$expected_sha" ] && [ -f "${PREBUILT_BUNDLE}.sha256" ]; then
      expected_sha="$(awk '{print $1}' "${PREBUILT_BUNDLE}.sha256" | head -n 1)"
    fi
  else
    if [ -z "$expected_sha" ]; then
      echo "Error: No SHA-256 is pinned for the prebuilt ${XE_SERVE_VERSION} release tarball in this checkout." >&2
      echo "Pass --bundle-sha256 <sha256> from the GitHub Release page, --bundle <local.tar.gz>, or build from source via ./install.sh --install-bin." >&2
      exit 1
    fi
    local tarball="xe-serve-${XE_SERVE_VERSION}-linux-x86_64.tar.gz"
    local url="https://github.com/SergiioB/xe-serve/releases/download/${XE_SERVE_VERSION}/${tarball}"
    if ! command -v curl >/dev/null 2>&1; then
      echo "Error: curl is required to download ${url}." >&2
      exit 1
    fi
    tmp_tar="$(mktemp)"
    echo "==> Downloading prebuilt bundle (${tarball})..."
    if ! curl -fL "$url" -o "$tmp_tar"; then
      echo "Error: failed to download ${url}." >&2
      echo "You can build from source instead via: ./install.sh --install-bin" >&2
      exit 1
    fi
    tar_path="$tmp_tar"
  fi

  if [ -n "$expected_sha" ]; then
    local got_sha
    got_sha="$(sha256sum "$tar_path" | awk '{print $1}')"
    if [ "$got_sha" != "$expected_sha" ]; then
      echo "Error: SHA-256 mismatch for ${tar_path} (got ${got_sha}, expected ${expected_sha})" >&2
      exit 1
    fi
    echo "==> Verified bundle tarball SHA-256 (${got_sha:0:12}...)."
  fi

  if tar -tzvf "$tar_path" | grep -q '^l'; then
    echo "Error: prebuilt archive contains symlinks; refusing to extract." >&2
    exit 1
  fi

  tar -xzf "$tar_path" -C "$tmp_dir"
  local bundle_root=""
  for cand in "$tmp_dir"/xe-serve-*-linux-x86_64; do
    if [ -d "$cand" ]; then
      bundle_root="$cand"
      break
    fi
  done
  if [ -z "$bundle_root" ] || [ ! -f "${bundle_root}/SHA256SUMS" ]; then
    echo "Error: invalid prebuilt bundle layout (missing top-level xe-serve-*-linux-x86_64/SHA256SUMS)." >&2
    exit 1
  fi

  echo "==> Verifying internal SHA256SUMS manifest and all ${KERNEL_BIN_COUNT} Xe2 kernel binaries..."
  (cd "$bundle_root" && sha256sum -c SHA256SUMS >/dev/null)
  for req_file in bin/xe-serve LICENSE NOTICE; do
    if [ ! -f "${bundle_root}/${req_file}" ]; then
      echo "Error: prebuilt bundle is missing required file: ${req_file}" >&2
      exit 1
    fi
  done
  local lacking
  lacking="$(missing_kernel "${bundle_root}/kernels")"
  if [ -n "$lacking" ]; then
    echo "Error: prebuilt bundle is missing compiled binaries for kernel module '${lacking}'." >&2
    exit 1
  fi

  mkdir -p "${PREBUILT_PREFIX}/bin" "${PREBUILT_PREFIX}/kernels" "$PREBUILT_BIN_DIR"
  install -m 0755 "${bundle_root}/bin/xe-serve" "${PREBUILT_PREFIX}/bin/xe-serve"
  local stem
  for stem in $KERNEL_STEMS; do
    install -m 0644 "${bundle_root}/kernels/${stem}.spv" "${PREBUILT_PREFIX}/kernels/${stem}.spv"
    install -m 0644 "${bundle_root}/kernels/${stem}_bmg_g21.bin" "${PREBUILT_PREFIX}/kernels/${stem}_bmg_g21.bin"
    install -m 0644 "${bundle_root}/kernels/${stem}_bmg_g31.bin" "${PREBUILT_PREFIX}/kernels/${stem}_bmg_g31.bin"
  done
  for stem in $OPTIONAL_KERNEL_STEMS; do
    if [ -f "${bundle_root}/kernels/${stem}.spv" ] && [ -f "${bundle_root}/kernels/${stem}_bmg_g21.bin" ] && [ -f "${bundle_root}/kernels/${stem}_bmg_g31.bin" ]; then
      install -m 0644 "${bundle_root}/kernels/${stem}.spv" "${PREBUILT_PREFIX}/kernels/${stem}.spv"
      install -m 0644 "${bundle_root}/kernels/${stem}_bmg_g21.bin" "${PREBUILT_PREFIX}/kernels/${stem}_bmg_g21.bin"
      install -m 0644 "${bundle_root}/kernels/${stem}_bmg_g31.bin" "${PREBUILT_PREFIX}/kernels/${stem}_bmg_g31.bin"
    fi
  done
  install -m 0644 "${bundle_root}/LICENSE" "${PREBUILT_PREFIX}/LICENSE"
  install -m 0644 "${bundle_root}/NOTICE" "${PREBUILT_PREFIX}/NOTICE"
  install -m 0644 "${bundle_root}/SHA256SUMS" "${PREBUILT_PREFIX}/SHA256SUMS"

  ln -sf "${PREBUILT_PREFIX}/bin/xe-serve" "${PREBUILT_BIN_DIR}/xe-serve"
  echo ""
  echo "==> Installed prebuilt xe-serve into ${PREBUILT_PREFIX}"
  echo "==> Symlinked ${PREBUILT_BIN_DIR}/xe-serve -> ${PREBUILT_PREFIX}/bin/xe-serve"

  echo ""
  echo "==> Verifying installed binary..."
  if "${PREBUILT_BIN_DIR}/xe-serve" --version 2>/dev/null; then
    report_gpu_detection "${PREBUILT_BIN_DIR}/xe-serve"
  else
    echo "[Notice] Could not execute xe-serve --version (check that libze_loader.so is installed)." >&2
  fi

  echo ""
  echo "Ready! Run hardware auto-detection and get your 3-step recipe:"
  echo "  xe-serve quickstart"
  rm -rf "$tmp_dir" ${tmp_tar:+"$tmp_tar"}
  trap - RETURN
  exit 0
}

run_update() {
  if ! command -v curl >/dev/null 2>&1; then
    echo "Error: curl is required for --update." >&2
    exit 1
  fi
  local api_url="https://api.github.com/repos/SergiioB/xe-serve/releases/latest"
  if [ "$UPDATE_INCLUDE_PRE" -eq 1 ]; then
    api_url="https://api.github.com/repos/SergiioB/xe-serve/releases?per_page=1"
  fi
  local json
  if ! json="$(curl -fsSL --max-time 15 -H "Accept: application/vnd.github+json" "$api_url")"; then
    echo "Error: failed to query GitHub Releases (${api_url})." >&2
    exit 1
  fi
  local target_tag
  target_tag="$(printf '%s' "$json" | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
  if [ -z "$target_tag" ]; then
    echo "Error: could not parse latest release tag from GitHub Releases response." >&2
    exit 1
  fi

  local installed_ver="$XE_SERVE_VERSION"
  local xe_bin=""
  if [ -x "${PREBUILT_BIN_DIR}/xe-serve" ]; then
    xe_bin="${PREBUILT_BIN_DIR}/xe-serve"
  elif command -v xe-serve >/dev/null 2>&1; then
    xe_bin="$(command -v xe-serve)"
  elif [ -x "./build/xe-serve" ]; then
    xe_bin="./build/xe-serve"
  fi
  if [ -n "$xe_bin" ]; then
    local raw_v
    raw_v="$("$xe_bin" --version 2>/dev/null | awk '{print $2}' | head -n 1 || true)"
    if [ -n "$raw_v" ]; then
      installed_ver="v${raw_v#v}"
    fi
  fi

  echo "==> xe-serve update check"
  echo "    Installed:          ${installed_ver}"
  echo "    Latest release:     ${target_tag}"
  echo "    Weights compatible: Yes (no model re-downloads needed)"
  echo "    Release notes:      https://github.com/SergiioB/xe-serve/releases/tag/${target_tag}"

  if [ "$installed_ver" = "$target_tag" ]; then
    echo "==> Already up to date (${installed_ver})."
    exit 0
  fi
  if [ "$UPDATE_CHECK_ONLY" -eq 1 ]; then
    echo ""
    echo "Run './install.sh --update' (or 'xe-serve update') to upgrade."
    exit 0
  fi

  local in_git=0
  if [ -d .git ] && command -v git >/dev/null 2>&1; then
    in_git=1
  fi
  local have_toolchain=0
  if command -v cmake >/dev/null 2>&1 && command -v g++ >/dev/null 2>&1; then
    have_toolchain=1
  fi

  if [ "$PREBUILT" -eq 1 ] || [ "$in_git" -eq 0 ] || [ "$have_toolchain" -eq 0 ]; then
    local sha_url="https://github.com/SergiioB/xe-serve/releases/download/${target_tag}/xe-serve-${target_tag}-linux-x86_64.tar.gz.sha256"
    echo "==> Fetching prebuilt release checksum (${target_tag})..."
    local sha_line
    if ! sha_line="$(curl -fsSL --max-time 15 "$sha_url" 2>/dev/null)"; then
      echo "Error: no prebuilt bundle checksum found for ${target_tag} (${sha_url})." >&2
      echo "Upgrade from a git checkout instead: git pull && ./install.sh --install-bin" >&2
      exit 1
    fi
    local sha_hex
    sha_hex="$(printf '%s\n' "$sha_line" | awk '{print $1}' | head -n 1)"
    if ! printf '%s' "$sha_hex" | grep -Eq '^[0-9a-f]{64}$'; then
      echo "Error: invalid SHA-256 digest in ${sha_url}." >&2
      exit 1
    fi
    XE_SERVE_VERSION="$target_tag"
    PREBUILT_SHA256_ARG="$sha_hex"
    install_prebuilt
  fi

  if [ -n "$(git status --porcelain)" ]; then
    echo "Error: working tree has uncommitted changes; commit or stash them before running --update." >&2
    exit 1
  fi
  echo "==> Fetching ${target_tag} from origin..."
  git fetch --tags origin
  if git rev-parse -q --verify "refs/tags/${target_tag}" >/dev/null 2>&1; then
    local cur_branch
    cur_branch="$(git symbolic-ref --short -q HEAD || true)"
    if [ "$cur_branch" = "main" ] && git merge-base --is-ancestor HEAD "refs/tags/${target_tag}" 2>/dev/null; then
      git merge --ff-only "refs/tags/${target_tag}"
    else
      git checkout --detach "refs/tags/${target_tag}"
    fi
  else
    git pull --ff-only origin main
  fi
  echo "==> Rebuilding and installing xe-serve ${target_tag}..."
  exec bash ./install.sh --install-bin
}

if [ "$UPDATE_MODE" -eq 1 ]; then
  run_update
fi

if [ "$PREBUILT" -eq 1 ]; then
  install_prebuilt
fi

echo "==> Checking build dependencies (cmake, g++, Level Zero headers/loader)..."
missing=()
command -v cmake >/dev/null 2>&1 || missing+=(cmake)
command -v g++   >/dev/null 2>&1 || missing+=(g++)

if ! has_level_zero_loader; then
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

echo "==> Checking Xe2/Xe3 kernel binaries (AOT bmg_g21 + bmg_g31 + portable SPIR-V for LNL/PTL iGPUs)..."
need_kernels=0
if [ -n "$(missing_kernel)" ]; then
  need_kernels=1
fi
# Every kernel source and shared OpenCL header (including xe2_common.h and glm5_next_ops_prefill.h).
required_sources=()
for source in kernels/*.cl kernels/*.h; do
  stem="${source##*/}"
  base="${stem%.cl}"
  alt="${base%_kernels}"
  if [[ " $OPTIONAL_KERNEL_STEMS " != *" ${base} "* ]] && [[ " $OPTIONAL_KERNEL_STEMS " != *" ${alt} "* ]]; then
    required_sources+=("$source")
  fi
done
SRC_SHA="v0.20.0-abi1:$(cat "${required_sources[@]}" kernels/build_all.sh | sha256sum | awk '{print $1}')"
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
  for stem in $OPTIONAL_KERNEL_STEMS; do
    if [ -f "${tmp_dir}/${stem}.spv" ] && [ -f "${tmp_dir}/${stem}_bmg_g21.bin" ] && [ -f "${tmp_dir}/${stem}_bmg_g31.bin" ]; then
      cp -f "${tmp_dir}/${stem}.spv" "${tmp_dir}/${stem}_bmg_g21.bin" "${tmp_dir}/${stem}_bmg_g31.bin" kernels/
    fi
  done
  echo "$SRC_SHA" > kernels/.src_sha256
  rm -rf "$tmp_tar" "$tmp_dir"
  trap - RETURN
}

if [ "$need_kernels" -eq 1 ]; then
  if command -v ocloc >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1; then
    echo "==> Building all ${KERNEL_STEM_COUNT} required Xe2 kernel modules locally with ocloc (0-spill verified)..."
    if ONLY_STEMS="${KERNEL_STEMS// /,}" bash kernels/build_all.sh; then
      lacking="$(missing_kernel kernels)"
      if [ -n "$lacking" ]; then
        echo "Error: locally built kernel pack is incompatible: ${lacking}" >&2
        exit 1
      fi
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
  echo "    Found all ${KERNEL_STEM_COUNT} compiled kernel modules (bmg_g21 + bmg_g31 + SPIR-V) in kernels/."
fi

# Older verified packs may omit Pixtral. build_all.sh writes beside itself,
# so isolate its output while keeping the normal compiler cache.
build_optional_pixtral() (
  cd kernels || exit 1
  triple=(nemochonk_vision{.spv,_bmg_g21.bin,_bmg_g31.bin})
  stage=""
  for file in "${triple[@]}"; do
    if [[ ! -f "$file" || ! -s "$file" || nemochonk_vision.cl -nt "$file" ]]; then
      stage="$(mktemp -d .pixtral.XXXXXXXX)" || exit 1
      break
    fi
  done
  [[ -n "$stage" ]] || exit 0
  trap 'rm -rf -- "$stage"' EXIT
  cp build_all.sh nemochonk_vision.cl "$stage/" || exit 1
  cache="${XE_KERNEL_BUILD_CACHE:-build/cache}"
  [[ "$cache" = /* ]] || cache="$PWD/$cache"
  XE_KERNEL_BUILD_CACHE="$cache" ONLY_STEMS=nemochonk_vision bash "$stage/build_all.sh" || exit 1

  # A restricted target list can also succeed with an incomplete triple.
  outputs=()
  for file in "${triple[@]}"; do
    [[ -f "$stage/$file" && -s "$stage/$file" && ! -L "$stage/$file" && ! -d "$file" ]] || exit 1
    outputs+=("$stage/$file")
  done
  mv -f "${outputs[@]}" ./
)
if command -v ocloc >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1 && ! build_optional_pixtral; then
  echo "[Notice] Optional NemoChonk vision kernel build failed." >&2
fi

echo "==> Building xe-serve (Release)..."
if command -v ccache >/dev/null 2>&1; then
  export CCACHE_SLOPPINESS="${CCACHE_SLOPPINESS:-pch_defines,time_macros}"
  echo "    Using ccache compiler cache (set XE_SERVE_USE_CCACHE=OFF to disable)."
elif command -v sccache >/dev/null 2>&1; then
  echo "    Using sccache compiler cache (set XE_SERVE_USE_CCACHE=OFF to disable)."
fi
cmake_gen_args=()
for xe_cmake_opt in XE_USE_PCH XE_SERVE_USE_PCH XE_SERVE_USE_CCACHE XE_SERVE_USE_FAST_LINKER XE_SERVE_LTO; do
  if [ -n "${!xe_cmake_opt+x}" ]; then
    cmake_gen_args+=("-D${xe_cmake_opt}=${!xe_cmake_opt}")
  fi
done
if command -v ninja >/dev/null 2>&1; then
  if [ -f build/CMakeCache.txt ] && ! grep -q '^CMAKE_GENERATOR:INTERNAL=Ninja$' build/CMakeCache.txt 2>/dev/null; then
    rm -rf build
  fi
  cmake_gen_args+=(-G Ninja)
fi
cmake -B build "${cmake_gen_args[@]}" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build --parallel "$(nproc)"

echo ""
echo "==> Verifying binary and Intel GPU detection..."
./build/xe-serve --version
report_gpu_detection ./build/xe-serve

if [ "$INSTALL_BIN" -eq 1 ]; then
  mkdir -p "$HOME/.local/bin"
  ln -sf "$(pwd)/build/xe-serve" "$HOME/.local/bin/xe-serve"
  echo ""
  echo "==> Symlinked $HOME/.local/bin/xe-serve -> $(pwd)/build/xe-serve"
fi

echo ""
echo "Ready! Start an OpenAI-compatible server with:"
echo "  ./build/xe-serve serve --model /path/to/your-xebit-model --port 8000"
