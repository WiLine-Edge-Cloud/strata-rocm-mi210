# syntax=docker/dockerfile:1
#
# Strata inference engine for AMD Instinct MI210 (gfx90a) on ROCm 10, built from official source.
#
#   docker build -t strata-rocm-mi210:v0.2.33-rocm10.2.0 -f docker/Dockerfile docker/
#
# What is inside
#   strata             the Qwen3.8-Flash-Next engine, built through Strata's wave64 (gfx906) HIP
#                      compatibility layer with the MI210's architecture named instead
#   strata-device      device lister used by the server at start
#   strata-vision      picture reader on the CPU
#   strata-vision-hip  picture reader on the GPU (hipBLAS)
#   strata-inkling     the Inkling-2-Mini engine, CPU backend only (EXPERIMENTAL, see README).
#                      Upstream's Inkling GPU backends are NVIDIA CUDA and wave32 RDNA HIP; neither
#                      runs on a wave64 Instinct card yet. Skip it with --build-arg INKLING=off.
#   the Python server  OpenAI- and Anthropic-compatible API, from Strata's terminal/ folder
#
# Commands in the image
#   strata-entrypoint        starts the server (the default)
#   strata-prepare-mtp       builds Qwen's MTP draft layer, once
#   strata-lock-embeddings   keeps Qwen's embedding table in RAM (the entrypoint starts it)
#
# Nothing comes from third-party forks or prebuilt binaries: the source is the official
# repository at a pinned release and the build fails if the tag no longer points at the
# expected commit.
#
# Upgrading: change STRATA_TAG and STRATA_COMMIT, build under a new tag, test on ONE GPU first.

# ---------------------------------------------------------------------------
# Pins.
# ---------------------------------------------------------------------------
ARG ROCM_VERSION=10.2.0
ARG ROCM_IMAGE=docker.io/rocm/dev-ubuntu-24.04:${ROCM_VERSION}-full
ARG STRATA_REPO=https://github.com/Niko1221/Strata.git
ARG STRATA_TAG=v0.2.33
ARG STRATA_COMMIT=4f07a6b1821ddb9f367ed113d68341d7761b1ceb
# gfx90a is the MI200 series (MI210, MI250, MI250X).
ARG GPU_ARCH=gfx90a
ARG BUILD_JOBS=8
# cpu: build strata-inkling with its CPU backend.  off: leave it out.
ARG INKLING=cpu


# ---------------------------------------------------------------------------
# Toolchain and source.
# ---------------------------------------------------------------------------
FROM ${ROCM_IMAGE} AS source

ARG STRATA_REPO
ARG STRATA_TAG
ARG STRATA_COMMIT

RUN apt-get update \
    && apt-get install -y --no-install-recommends cmake ninja-build git python3 build-essential ca-certificates libomp-dev \
    && rm -rf /var/lib/apt/lists/*

# A tag can be moved upstream; the commit check makes the build fail if it was.
RUN git clone --depth 1 --branch "${STRATA_TAG}" "${STRATA_REPO}" /opt/strata \
    && actual="$(git -C /opt/strata rev-parse HEAD)" \
    && if [ "${actual}" != "${STRATA_COMMIT}" ]; then \
         echo "ERROR: tag ${STRATA_TAG} is commit ${actual}, expected ${STRATA_COMMIT}" >&2; exit 1; \
       fi

# Upstream's wave64 (gfx906) build path does not compile at this release; Strata's maintainers say of
# it that it "is checked to compile and nothing more". The fixes, all small and reviewable:
#   hip_compat_extra.h   six CUDA runtime names missing from the compat header, each mapped to the HIP
#                        name of the same meaning (guarded: a no-op once upstream adds them)
#   patches/0001         a hipBLASLt call that is guarded on __HIPCC__ alone, while the function it
#                        calls only exists when hipBLASLt is linked (it is not on this path)
#   patches/0002         "deferred GDN" (opt-in, off by default) is CUDA-only: refuse it on gfx906 as
#                        upstream does on the other non-CUDA backends, and stub its two host wrappers
# plus, in the build below, a forced include of the compat header so that every HIP source sees the
# CUDA names before its own headers use them.
COPY hip_compat_extra.h /tmp/hip_compat_extra.h
COPY patches/ /tmp/patches/
RUN H=/opt/strata/engine/include/strata/platform/hip_compat/strata_hip.h \
    && cat /tmp/hip_compat_extra.h >> "$H" \
    && for p in /tmp/patches/*.patch; do echo "applying $(basename "$p")"; git -C /opt/strata apply "$p"; done \
    && git -C /opt/strata diff --stat


# ---------------------------------------------------------------------------
# Qwen3.8-Flash-Next engine and the picture readers.
# ---------------------------------------------------------------------------
FROM source AS build-qwen

ARG GPU_ARCH
ARG BUILD_JOBS

# STRATA_HIP_GFX906 selects the build for 64-lane ("wave64") AMD cards, which the MI210 is: every
# CUDA source is compiled as HIP through the compat headers. Inkling is configured separately
# below: its subproject enables the CUDA language, which a ROCm-only image does not have.
# Only the engine and its device lister are built; the default target adds many test programs.
RUN cmake -S /opt/strata/engine -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES="${GPU_ARCH}" \
        -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_INKLING2=OFF \
        "-DCMAKE_HIP_FLAGS=-include /opt/strata/engine/include/strata/platform/hip_compat/strata_hip.h" \
        -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
    && ninja -C /build -j "${BUILD_JOBS}" strata strata-device

# The picture readers turn an image into the rows the model reads. Two builds of one program:
# GPU (hipBLAS, strata-vision-hip) and CPU, which the server falls back to by itself.
RUN cmake -S /opt/strata/terminal/tools/vision -B /build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DSTRATA_VISION_CUDA=OFF -DSTRATA_PORTABLE=ON \
    && ninja -C /build-vision -j "${BUILD_JOBS}" strata-vision \
    && cmake -S /opt/strata/terminal/tools/vision -B /build-vision-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DSTRATA_VISION_HIP=ON -DSTRATA_VISION_HIP_ARCHS="${GPU_ARCH}" -DSTRATA_PORTABLE=ON \
        -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
    && ninja -C /build-vision-hip -j "${BUILD_JOBS}" strata-vision


# ---------------------------------------------------------------------------
# Inkling-2-Mini engine (EXPERIMENTAL). Selected with --build-arg INKLING=cpu|off.
# ---------------------------------------------------------------------------
FROM source AS inkling-cpu

ARG BUILD_JOBS

# No GPU backend: strata-inkling runs its CPU backend. This proves the image, model files and
# API path end to end; GPU speed on the MI210 needs a wave64 port of the Inkling kernels.
RUN cmake -S /opt/strata/engine -B /build-inkling -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=OFF -DSTRATA_HIP_GFX906=OFF \
        -DSTRATA_BUILD_INKLING=ON -DSTRATA_BUILD_INKLING2=ON \
    && ninja -C /build-inkling -j "${BUILD_JOBS}" strata-inkling \
    && mkdir -p /out \
    && cp "$(find /build-inkling -type f -name strata-inkling -perm -u+x | head -1)" /out/

FROM source AS inkling-off
RUN mkdir -p /out

FROM inkling-${INKLING} AS inkling


# ---------------------------------------------------------------------------
# The image that runs: ROCm runtime, the engines, the Python server.
# ---------------------------------------------------------------------------
FROM ${ROCM_IMAGE} AS server

ARG ROCM_VERSION
ARG STRATA_TAG
ARG STRATA_COMMIT
ARG GPU_ARCH

LABEL org.opencontainers.image.title="Strata for AMD Instinct MI210 (ROCm ${ROCM_VERSION})" \
      org.opencontainers.image.description="Unofficial build of Strata ${STRATA_TAG} for ${GPU_ARCH}: Qwen3.8-Flash-Next with MTP, Inkling-2-Mini (experimental)" \
      org.opencontainers.image.version="${STRATA_TAG}-rocm${ROCM_VERSION}" \
      org.opencontainers.image.licenses="MIT"

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv curl ca-certificates util-linux libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build-qwen /opt/strata/terminal /opt/strata/terminal
COPY --from=build-qwen /opt/strata/LICENSE /opt/strata/LICENSE
COPY --from=build-qwen /build/strata /build/strata-device /opt/strata/bin/
COPY --from=build-qwen /build-vision/bin/strata-vision /build-vision-hip/bin/strata-vision-hip /opt/strata/bin/
COPY --from=inkling /out/ /opt/strata/bin/

# The Python packages the server and the MTP tools need, at the versions Strata pins.
RUN python3 -m venv /opt/strata-venv \
    && /opt/strata-venv/bin/pip install --no-cache-dir -r /opt/strata/terminal/requirements.txt

COPY entrypoint.sh /usr/local/bin/strata-entrypoint
COPY prepare-mtp.sh /usr/local/bin/strata-prepare-mtp
COPY lock-embeddings.py /usr/local/bin/strata-lock-embeddings
RUN chmod 0755 /usr/local/bin/strata-entrypoint /usr/local/bin/strata-prepare-mtp /usr/local/bin/strata-lock-embeddings \
    && printf '%s\n' "strata ${STRATA_TAG} (${STRATA_COMMIT}) rocm ${ROCM_VERSION} ${GPU_ARCH}" > /opt/strata/BUILD-INFO

ENV PATH=/opt/strata-venv/bin:/opt/strata/bin:/opt/rocm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    LD_LIBRARY_PATH=/opt/rocm/lib

WORKDIR /opt/strata/terminal
EXPOSE 8080

# The server listens only after the model is loaded (about 90 seconds for Qwen on one MI210).
HEALTHCHECK --interval=30s --timeout=5s --start-period=15m CMD [ "curl", "-fs", "http://localhost:8080/health" ]

ENTRYPOINT [ "/usr/local/bin/strata-entrypoint" ]
