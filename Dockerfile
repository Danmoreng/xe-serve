# syntax=docker/dockerfile:1.7
# Official xe-serve container for Intel Arc Battlemage (Xe2 / BMG G21 & G31) GPUs.
# Multi-stage build: compiles native C++20 binary + prepares Xe2 AOT & SPIR-V kernels,
# then ships a minimal Level Zero runtime image (no Python, no PyTorch, no compiler).

FROM ubuntu:26.04@sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd AS base

ARG DEBIAN_FRONTEND=noninteractive
ARG APT_SNAPSHOT=20261219T000000Z

# Minimal Ubuntu lacks CA roots. Bootstrap HTTPS without consulting live APT
# indexes, and use only the dated archive (including the security pocket).
ADD --checksum=sha256:e356a5219f234da64b8589947e3a6f1ed9fc0906358c8d354d804bf3c0ff2f12 \
    https://curl.se/ca/cacert-2026-12-03.pem /etc/ssl/certs/ca-certificates.crt
RUN chmod 644 /etc/ssl/certs/ca-certificates.crt \
    && echo 'Acquire::https::CaInfo "/etc/ssl/certs/ca-certificates.crt";' > /etc/apt/apt.conf.d/50ca \
    && sed -i "s|^URIs: .*|URIs: https://snapshot.ubuntu.com/ubuntu/${APT_SNAPSHOT}/|" /etc/apt/sources.list.d/ubuntu.sources

# Keep downloaded packages in the BuildKit cache instead of clearing them on install.
RUN rm -f /etc/apt/apt.conf.d/docker-clean \
    && echo 'Binary::apt::APT::Keep-Downloaded-Packages "true";' > /etc/apt/apt.conf.d/keep-cache

# Download the four pinned Intel runtime packages in independent dependency-graph
# leaves. BuildKit fetches them concurrently with the base image and the C++/kernel
# stages; the runtime stage bind-mounts the verified artifacts without committing
# the .deb files (or their whiteouts) to the final image.
FROM scratch AS intel-igc-artifact
ARG INTEL_IGC_VERSION="2.43.9"
ARG INTEL_IGC_BUILD="23453"
ADD --checksum=sha256:552916f771d8ec69a04e88f7c5a760f29c9cb2302dbf721ebde2144eae94817f \
    "https://github.com/intel/intel-graphics-compiler/releases/download/v${INTEL_IGC_VERSION}/intel-igc-core-2_${INTEL_IGC_VERSION}%2B${INTEL_IGC_BUILD}_amd64.deb" \
    /pkg.deb

FROM scratch AS intel-gmmlib-artifact
ARG INTEL_CR_VERSION="26.44.40734.8"
ARG INTEL_CR_GMMLIB_VERSION="22.10.2"
ADD --checksum=sha256:053fceadb84a1d2f9a30a0d1bc9b16424b3f1a90cc49900fcd80aadcf25c8a4d \
    "https://github.com/intel/compute-runtime/releases/download/${INTEL_CR_VERSION}/libigdgmm12_${INTEL_CR_GMMLIB_VERSION}_amd64.deb" \
    /pkg.deb

FROM scratch AS intel-neo-artifact
ARG INTEL_CR_VERSION="26.44.40734.8"
ADD --checksum=sha256:9e0a335ffeee6d38974b275d074ef2a95c48ddddbd507af810418857278e8142 \
    "https://github.com/intel/compute-runtime/releases/download/${INTEL_CR_VERSION}/libze-intel-gpu1_${INTEL_CR_VERSION}-0_amd64.deb" \
    /pkg.deb

FROM scratch AS level-zero-artifact
ARG LEVEL_ZERO_VERSION="1.37.0"
ADD --checksum=sha256:e32b60a15a1947dd1aa1bc30fbe2c8892ebe8ef7143effbd27d7b2f6cfe46420 \
    "https://github.com/oneapi-src/level-zero/releases/download/v${LEVEL_ZERO_VERSION}/libze1_${LEVEL_ZERO_VERSION}%2Bu24.04_amd64.deb" \
    /pkg.deb

FROM base AS builder
RUN --mount=type=cache,id=xe-serve-builder-apt,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,id=xe-serve-builder-lists,target=/var/lib/apt/lists,sharing=locked \
    apt-get --error-on=any -o Acquire::Retries=3 update \
    && apt-get install -y --no-install-recommends \
        ccache \
        cmake \
        g++ \
        libboost-dev \
        libze-dev \
        mold \
        ninja-build \
    && dpkg-query -W > /builder-packages.tsv

ENV CCACHE_DIR=/ccache \
    CCACHE_MAXSIZE=4G \
    CCACHE_SLOPPINESS=pch_defines,time_macros,include_file_mtime,include_file_ctime

WORKDIR /src
COPY CMakeLists.txt ./
COPY src ./src/
COPY third_party ./third_party/
RUN --mount=type=cache,id=xe-serve-ccache,target=/ccache \
    --mount=type=cache,id=xe-serve-cmake-build,target=/build,sharing=locked \
    cmake -S . -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release -DXE_SERVE_REALTIME=ON \
    && cmake --build /build --target xe-serve --parallel "$(nproc)" \
    && ccache -s \
    && install -D -m 0755 /build/xe-serve /out/xe-serve \
    && strip --strip-unneeded /out/xe-serve
COPY --link LICENSE NOTICE ./

FROM base AS kernels
ARG XE_SERVE_VERSION=""
ARG KERNEL_PACK_VERSION=""
ARG KERNELS_SHA256=""
ARG BUILD_KERNELS="auto"
# Comma-separated ocloc targets. Add acm_g10 (DG2/Xe1, the A770 family) for the fork.
ARG KERNEL_DEVS="bmg_g21,bmg_g31"
ARG KERNEL_GATE_FREE_DEVS=""
ARG ALLOW_MISSING_KERNELS=""

RUN --mount=type=cache,id=xe-serve-kernel-apt,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,id=xe-serve-kernel-lists,target=/var/lib/apt/lists,sharing=locked \
    set -eux; \
    pack_ver="${KERNEL_PACK_VERSION:-${XE_SERVE_VERSION}}"; \
    mode="$BUILD_KERNELS"; \
    if [ "$mode" = auto ]; then \
        if [ -n "$pack_ver$KERNELS_SHA256" ]; then mode=pack; else mode=local; fi; \
    fi; \
    case "$mode" in pack|local|1) ;; *) echo "Use BUILD_KERNELS=auto, pack or local" >&2; exit 1 ;; esac; \
    [ "$mode" = 1 ] && mode=local; \
    printf '%s\n' "$mode" > /kernel-build-mode; \
    pkgs="ca-certificates curl"; \
    if [ "$mode" = local ]; then \
        pkgs="$pkgs intel-ocloc libigc2 libigdfcl2 python3"; \
    fi; \
    apt-get --error-on=any -o Acquire::Retries=3 update \
    && apt-get install -y --no-install-recommends $pkgs \
    && dpkg-query -W > /kernel-packages.tsv

WORKDIR /src
COPY install.sh ./
COPY kernels/*.cl kernels/*.h kernels/build_all.sh ./kernels/
# build_all.sh imports tools/xe_host_cache.py so the kernel cache stays off tmpfs.
COPY tools/xe_host_cache.py ./tools/

RUN set -eux; \
    pack_ver="${KERNEL_PACK_VERSION:-${XE_SERVE_VERSION}}"; \
    mode="$(cat /kernel-build-mode)"; \
    case "$mode" in \
        pack) \
            : "${pack_ver:?missing kernel pack version}" "${KERNELS_SHA256:?missing kernel pack SHA-256}"; \
            curl -fsSL --retry 3 "https://github.com/SergiioB/xe-serve/releases/download/${pack_ver}/xe-serve-kernels-${pack_ver}.tar.gz" -o /tmp/kernels.tar.gz; \
            echo "${KERNELS_SHA256}  /tmp/kernels.tar.gz" | sha256sum -c -; \
            tar -xzf /tmp/kernels.tar.gz -C kernels; \
            rm -f /tmp/kernels.tar.gz; \
            printf '%s %s\n' "$pack_ver" "$KERNELS_SHA256" > /kernel-source.txt ;; \
        local) \
            KERNEL_DEVS="${KERNEL_DEVS}" KERNEL_GATE_FREE_DEVS="${KERNEL_GATE_FREE_DEVS}" \
            ALLOW_MISSING_KERNELS="${ALLOW_MISSING_KERNELS}" bash kernels/build_all.sh; \
            echo local > /kernel-source.txt ;; \
        *) echo "Use BUILD_KERNELS=auto, pack or local" >&2; exit 1 ;; \
    esac; \
    bash install.sh --verify-kernel-dir kernels; \
    count="$(ls -1 kernels/*.bin kernels/*.spv 2>/dev/null | wc -l)"; \
    test "${count}" -ge 114

FROM base AS runtime-deps
# Ubuntu 26.04 apt ships compute-runtime 26.05.37020.3, which only exposes 30.3 GiB
# on 32 GB Arc Pro B70 cards. Pin compute-runtime 26.44.40734.8 + Level Zero v1.37.0
# (and matching IGC core + gmmlib) to recover +0.95 GiB (31.25 GiB usable).
ARG INTEL_CR_VERSION="26.44.40734.8"
ARG INTEL_CR_GMMLIB_VERSION="22.10.2"
ARG INTEL_IGC_VERSION="2.43.9"
ARG INTEL_IGC_BUILD="23453"
ARG LEVEL_ZERO_VERSION="1.37.0"
RUN --mount=type=cache,id=xe-serve-runtime-apt,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,id=xe-serve-runtime-lists,target=/var/lib/apt/lists,sharing=locked \
    apt-get --error-on=any -o Acquire::Retries=3 update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libwebp7 \
        libzstd1 \
        zlib1g

RUN --mount=type=bind,from=intel-igc-artifact,source=/,target=/mnt/intel-igc \
    --mount=type=bind,from=intel-gmmlib-artifact,source=/,target=/mnt/intel-gmmlib \
    --mount=type=bind,from=intel-neo-artifact,source=/,target=/mnt/intel-neo \
    --mount=type=bind,from=level-zero-artifact,source=/,target=/mnt/level-zero \
    printf '%s\n' \
        "552916f771d8ec69a04e88f7c5a760f29c9cb2302dbf721ebde2144eae94817f  /mnt/intel-igc/pkg.deb" \
        "053fceadb84a1d2f9a30a0d1bc9b16424b3f1a90cc49900fcd80aadcf25c8a4d  /mnt/intel-gmmlib/pkg.deb" \
        "9e0a335ffeee6d38974b275d074ef2a95c48ddddbd507af810418857278e8142  /mnt/intel-neo/pkg.deb" \
        "e32b60a15a1947dd1aa1bc30fbe2c8892ebe8ef7143effbd27d7b2f6cfe46420  /mnt/level-zero/pkg.deb" \
        | sha256sum -c - \
    && dpkg -i \
        /mnt/intel-igc/pkg.deb \
        /mnt/intel-gmmlib/pkg.deb \
        /mnt/intel-neo/pkg.deb \
        /mnt/level-zero/pkg.deb \
    && dpkg --audit \
    && ldconfig

FROM runtime-deps AS runtime
WORKDIR /opt/xe-serve
COPY --from=builder /builder-packages.tsv provenance/
COPY --from=kernels /kernel-packages.tsv /kernel-source.txt provenance/
RUN dpkg-query -W > provenance/runtime-packages.tsv \
    && echo "$APT_SNAPSHOT" > provenance/ubuntu-snapshot.txt
COPY --link --from=builder /out/xe-serve /opt/xe-serve/build/xe-serve
COPY --link --from=kernels /src/kernels/*.bin /src/kernels/*.spv /opt/xe-serve/kernels/
COPY --from=builder /src/LICENSE /src/NOTICE /opt/xe-serve/
RUN ln -sf /opt/xe-serve/build/xe-serve /usr/local/bin/xe-serve \
    && if ! getent group render >/dev/null; then groupadd --system render; fi \
    && groupadd --system xe \
    && useradd --system --gid xe --groups video,render --home-dir /home/xe --create-home --shell /usr/sbin/nologin xe \
    && mkdir -p /home/xe/models /home/xe/.cache/xe-serve \
    && chown -R xe:xe /home/xe

ARG XE_SERVE_VERSION="dev"
ARG SOURCE_REVISION="unknown"

LABEL org.opencontainers.image.title="xe-serve" \
      org.opencontainers.image.description="Native C++20 + Intel oneAPI Level Zero inference server for Intel Arc Xe2 GPUs" \
      org.opencontainers.image.url="https://github.com/SergiioB/xe-serve" \
      org.opencontainers.image.source="https://github.com/SergiioB/xe-serve" \
      org.opencontainers.image.documentation="https://github.com/SergiioB/xe-serve/tree/main/docs" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="${XE_SERVE_VERSION}" \
      org.opencontainers.image.revision="${SOURCE_REVISION}"

ENV HOME=/home/xe
USER xe
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD curl -fsS --max-time 4 http://127.0.0.1:8000/health || exit 1
ENTRYPOINT ["/usr/local/bin/xe-serve"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
