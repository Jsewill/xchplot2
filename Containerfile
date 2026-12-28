# syntax=docker/dockerfile:1
#
# Containerfile for xchplot2 — podman-first (works with docker too).
# Supports NVIDIA (default), AMD ROCm, Intel and CPU builds.
#
# ── NVIDIA (default; CUB sort) ───────────────────────────────────────────────
#   podman build -t xchplot2:cuda .
#   podman run --rm --device nvidia.com/gpu=all -v $PWD/plots:/out \
#       xchplot2:cuda plot -k 28 -n 10 -f <farmer-pk> -c <pool-contract> -o /out
#   (Requires nvidia-container-toolkit + CDI on the host.)
#
#   The default base image is CUDA 13.x, which only supports sm_75+ (Turing
#   and newer). Pascal (sm_61) and Volta (sm_70) builds need a 12.x base —
#   pass it explicitly:
#     podman build -t xchplot2:cuda \
#         --build-arg BASE_DEVEL=docker.io/nvidia/cuda:12.9.1-devel-ubuntu24.04 \
#         --build-arg BASE_RUNTIME=docker.io/nvidia/cuda:12.9.1-devel-ubuntu24.04 \
#         --build-arg CUDA_ARCH=61 \
#         .
#   scripts/build-container.sh handles this automatically by probing
#   nvidia-smi and pinning the 12.x base when CUDA_ARCH < 75.
#
# ── AMD ROCm (hand-rolled SYCL radix; XCHPLOT2_BUILD_CUDA=OFF) ───────────────
#   podman build -t xchplot2:rocm \
#       --build-arg BASE_DEVEL=docker.io/rocm/dev-ubuntu-24.04:6.2-complete \
#       --build-arg BASE_RUNTIME=docker.io/rocm/dev-ubuntu-24.04:6.2-complete \
#       --build-arg ACPP_TARGETS=hip:gfx1100 \
#       --build-arg XCHPLOT2_BUILD_CUDA=OFF \
#       --build-arg INSTALL_CUDA_HEADERS=0 \
#       .
#   podman run --rm --device /dev/kfd --device /dev/dri --group-add video \
#       -v $PWD/plots:/out xchplot2:rocm plot -k 28 -n 10 ... -o /out
#   (Adjust ACPP_TARGETS for your card: rocminfo | grep gfx.)
#
# ── Intel Level Zero (experimental) ──────────────────────────────────────────
#   podman build -t xchplot2:intel \
#       --build-arg BASE_DEVEL=docker.io/ubuntu:24.04 \
#       --build-arg BASE_RUNTIME=docker.io/ubuntu:26.04 \
#       --build-arg ACPP_TARGETS=generic \
#       --build-arg WITH_LEVEL_ZERO_BACKEND=ON \
#       --build-arg XCHPLOT2_BUILD_CUDA=OFF \
#       --build-arg INSTALL_CUDA_HEADERS=0 \
#       .
#
# ── CPU-only (native C++ plotting; OpenMP backend for kernel tests) ─────────────────────
#   podman build -t xchplot2:cpu \
#       --build-arg BASE_DEVEL=docker.io/ubuntu:24.04 \
#       --build-arg BASE_RUNTIME=docker.io/ubuntu:24.04 \
#       --build-arg ACPP_TARGETS=omp \
#       --build-arg XCHPLOT2_BUILD_CUDA=OFF \
#       --build-arg INSTALL_CUDA_HEADERS=0 \
#       .
#   podman run --rm -v $PWD/plots:/out xchplot2:cpu plot --devices cpu -k 28 -n 1 ...
#   No GPU needed at build or runtime.
#
# First build pulls + builds AdaptiveCpp from source — expect 10-30 min.
# Subsequent rebuilds reuse the cached AdaptiveCpp layer.

# BASE_RUNTIME defaults to the devel image because AdaptiveCpp's SSCP
# (LLVM "generic" target) JIT-assembles PTX at runtime via ptxas, which
# only ships in the CUDA *devel* image. The slim runtime image lacks it
# and produces "Code object construction failed". Override with a slim
# image only if you've switched ACPP_TARGETS to AOT (e.g. cuda:sm_89).
ARG BASE_DEVEL=docker.io/nvidia/cuda:13.0.0-devel-ubuntu24.04
ARG BASE_RUNTIME=docker.io/nvidia/cuda:13.0.0-devel-ubuntu24.04
ARG ACPP_REF=v25.10.0
ARG ACPP_TARGETS=
ARG XCHPLOT2_BUILD_CUDA=ON
ARG INSTALL_CUDA_HEADERS=0
ARG WITH_LEVEL_ZERO_BACKEND=OFF
ARG CUDA_ARCH=89
# LLVM/clang root used to build AdaptiveCpp. Pinned to Ubuntu's llvm-18
# for every compose service (cuda / rocm / intel / cpu) — none of them
# override these args. The HIP-backend version match-up happens at
# *runtime*, not build-time: ROCm 6.2's bundled clang at /opt/rocm/llvm
# ships LLVM 18.0git, so its device bitcode (ocml.bc, ockl.bc) is
# ABI-compatible with the libacpp-rt that AdaptiveCpp linked against
# Ubuntu's llvm-18. ROCm 7.x dropped LLVMConfig.cmake from its rocm-llvm
# package, which is why compose.yaml's rocm service pins BASE to 6.2.
# LLVM_CMAKE_DIR points at the dir containing LLVMConfig.cmake.
ARG LLVM_ROOT=/usr/lib/llvm-18
ARG LLVM_CMAKE_DIR=/usr/lib/llvm-18/cmake

# ─── builder ────────────────────────────────────────────────────────────────
FROM ${BASE_DEVEL} AS builder

ARG ACPP_REF
ARG ACPP_TARGETS
ARG XCHPLOT2_BUILD_CUDA
ARG INSTALL_CUDA_HEADERS
ARG WITH_LEVEL_ZERO_BACKEND
ARG CUDA_ARCH
ARG LLVM_ROOT
ARG LLVM_CMAKE_DIR

ARG DEBIAN_FRONTEND=noninteractive

# Common toolchain. AdaptiveCpp 25.10 wants LLVM ≥ 16 + clang + libclang;
# Ubuntu 24.04 ships llvm-18. Boost.Context, libnuma, libomp are AdaptiveCpp
# runtime deps. CPU, Intel and AMD builds use CudaHalfShim.hpp without a
# CUDA Toolkit. Custom builds can request CUDA headers explicitly.
#
# libclang-rt-18-dev ships compiler-rt's builtins archive
# (libclang_rt.builtins-x86_64.a) into the llvm-18 resource dir. AdaptiveCpp's
# HIP backend links it; without it `librt-backend-hip.so` fails to build with a
# "missing and no known rule to make it" ninja error. Only the ROCm image
# exercises the HIP backend, so only that build needs it — but it is cheap and
# harmless on the others, so it rides in the common llvm-18 list.
RUN apt-get update && apt-get install -y --no-install-recommends \
        cmake git ninja-build build-essential python3 pkg-config \
        curl ca-certificates \
        libboost-context-dev libnuma-dev libssl-dev \
 && if [ "${LLVM_ROOT}" = "/usr/lib/llvm-18" ]; then \
        apt-get install -y --no-install-recommends \
            llvm-18 llvm-18-dev clang-18 libclang-18-dev libclang-cpp18-dev \
            lld-18 libomp-18-dev libclang-rt-18-dev; \
    fi \
 && if [ "${WITH_LEVEL_ZERO_BACKEND}" = "ON" ]; then \
        apt-get install -y --no-install-recommends libze-dev ocl-icd-opencl-dev; \
    fi \
 && if [ "${INSTALL_CUDA_HEADERS}" = "1" ]; then \
        apt-get install -y --no-install-recommends nvidia-cuda-toolkit-headers \
            || apt-get install -y --no-install-recommends nvidia-cuda-toolkit; \
    fi \
 && rm -rf /var/lib/apt/lists/*

# AdaptiveCpp's HIP backend invokes a clang driver that expects
# clang-offload-bundler in its own bin dir (clang looks for helper tools
# next to itself). On ROCm 6.2-complete images /opt/rocm/llvm/bin is
# missing that one binary even though clang-18 itself is there. Ubuntu's
# llvm-18 ships the bundler; both LLVMs are 18-series so the format is
# compatible.
#
# Because we don't know up-front which clang++ AdaptiveCpp will pick
# (ROCm's /opt/rocm/llvm/bin/clang++, Ubuntu's /usr/lib/llvm-18/bin/
# clang++, or the /usr/bin shim), symlink the bundler into every clang
# bin dir we can find. Cheap, belt-and-braces, no per-base-image logic.
RUN set -eux; \
    echo "=== clang-offload-bundler discovery ==="; \
    find / -xdev -name 'clang-offload-bundler*' -executable -type f 2>/dev/null | head -20 || true; \
    BUNDLER=""; \
    for c in /usr/lib/llvm-18/bin/clang-offload-bundler \
             /opt/rocm/llvm/bin/clang-offload-bundler \
             /usr/bin/clang-offload-bundler-18 \
             /usr/bin/clang-offload-bundler; do \
        if [ -x "$c" ]; then BUNDLER="$c"; break; fi; \
    done; \
    if [ -z "$BUNDLER" ]; then \
        BUNDLER=$(find / -xdev -name clang-offload-bundler -executable -type f 2>/dev/null | head -1 || true); \
    fi; \
    echo "=== bundler resolved to: ${BUNDLER:-<none>} ==="; \
    if [ -n "$BUNDLER" ]; then \
        for d in /opt/rocm/llvm/bin /opt/rocm/bin /usr/lib/llvm-18/bin /usr/bin; do \
            [ -d "$d" ] || continue; \
            [ -e "$d/clang-offload-bundler" ] && continue; \
            ln -sf "$BUNDLER" "$d/clang-offload-bundler"; \
            echo "linked -> $d/clang-offload-bundler"; \
        done; \
    fi

# Rust toolchain for keygen-rs.
# Finish the download before running it; a pipe hides curl failures.
RUN curl --proto '=https' --tlsv1.2 -sSfL \
        --retry 5 --retry-delay 10 --retry-all-errors \
        https://sh.rustup.rs -o /tmp/rustup-init.sh \
 && sh /tmp/rustup-init.sh -y --default-toolchain stable --profile minimal \
 && rm /tmp/rustup-init.sh
ENV PATH=/root/.cargo/bin:${PATH}

# AdaptiveCpp from source, pinned. Installs to /opt/adaptivecpp.
COPY ci/release/adaptivecpp-level-zero-events.patch ci/release/adaptivecpp-level-zero-event-lifetime.patch /tmp/
ARG CMAKE_BUILD_PARALLEL_LEVEL=2
RUN git clone --depth 1 --branch ${ACPP_REF} \
        https://github.com/AdaptiveCpp/AdaptiveCpp.git /tmp/acpp-src \
 && (git -C /tmp/acpp-src apply --reverse --check /tmp/adaptivecpp-level-zero-events.patch 2>/dev/null \
     || git -C /tmp/acpp-src apply /tmp/adaptivecpp-level-zero-events.patch) \
 && (git -C /tmp/acpp-src apply --reverse --check /tmp/adaptivecpp-level-zero-event-lifetime.patch 2>/dev/null \
     || git -C /tmp/acpp-src apply /tmp/adaptivecpp-level-zero-event-lifetime.patch) \
 && cmake -S /tmp/acpp-src -B /tmp/acpp-build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/opt/adaptivecpp \
        -DCMAKE_C_COMPILER=${LLVM_ROOT}/bin/clang \
        -DCMAKE_CXX_COMPILER=${LLVM_ROOT}/bin/clang++ \
        -DLLVM_DIR=${LLVM_CMAKE_DIR} \
        -DACPP_LLD_PATH=${LLVM_ROOT}/bin/ld.lld \
        -DWITH_LEVEL_ZERO_BACKEND=${WITH_LEVEL_ZERO_BACKEND} \
 && cmake --build /tmp/acpp-build \
 && cmake --install /tmp/acpp-build \
 && if [ "${WITH_LEVEL_ZERO_BACKEND}" = "ON" ]; then \
        cmake --build /tmp/acpp-build --target InstallLLVMSpirvTranslator \
        && /opt/adaptivecpp/lib/hipSYCL/ext/llvm-spirv/bin/llvm-spirv --version; \
    fi \
 && echo "=== AdaptiveCpp LLVM linkage ===" \
 && (ldd /opt/adaptivecpp/lib/libacpp-rt.so | grep -iE "llvm|libomp" || true) \
 && (ldd /opt/adaptivecpp/lib/libacpp-common.so | grep -iE "llvm|libomp" || true) \
 && rm -rf /tmp/acpp-src /tmp/acpp-build

ENV CMAKE_PREFIX_PATH=/opt/adaptivecpp:${CMAKE_PREFIX_PATH}
ENV PATH=/opt/adaptivecpp/bin:${PATH}

WORKDIR /xchplot2
COPY . .

# These targets share one CMake build, including the nested Rust keygen build.
RUN cmake -S . -B build-tests -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH}" \
        "-DACPP_TARGETS=${ACPP_TARGETS}" \
        "-DWITH_LEVEL_ZERO_BACKEND=${WITH_LEVEL_ZERO_BACKEND}" \
        "-DXCHPLOT2_BUILD_CUDA=${XCHPLOT2_BUILD_CUDA}" \
 && CARGO_BUILD_JOBS=${CMAKE_BUILD_PARALLEL_LEVEL} cmake --build build-tests \
        --target xchplot2 sycl_sort_parity sycl_bucket_offsets_parity sycl_g_x_parity plot_file_parity \
 && install -m 0755 build-tests/tools/xchplot2/xchplot2 /usr/local/bin/ \
 && install -m 0755 build-tests/tools/parity/sycl_sort_parity            /usr/local/bin/ \
 && install -m 0755 build-tests/tools/parity/sycl_bucket_offsets_parity  /usr/local/bin/ \
 && install -m 0755 build-tests/tools/parity/sycl_g_x_parity             /usr/local/bin/ \
 && install -m 0755 build-tests/tools/parity/plot_file_parity            /usr/local/bin/ \
 && rm -rf build-tests target

# ─── runtime ────────────────────────────────────────────────────────────────
FROM ${BASE_RUNTIME}

ARG WITH_LEVEL_ZERO_BACKEND

ARG DEBIAN_FRONTEND=noninteractive

# AdaptiveCpp's runtime backend loaders dlopen libLLVM (for SSCP runtime
# specialization), libnuma (OMP backend), libomp, Boost.Context and the
# OpenCL loader when that plugin is present.
# SSCP also shells out to LLVM's `opt` and `llc` binaries at runtime to
# generate PTX from the SSCP bitcode — install the full llvm-18 package
# (binaries + lib), not just libllvm18.
RUN apt-get update && apt-get install -y --no-install-recommends \
        llvm-18 lld-18 libnuma1 libomp5-18 libboost-context1.83.0 libssl3t64 ocl-icd-libopencl1 \
    && if [ "${WITH_LEVEL_ZERO_BACKEND}" = "ON" ]; then \
        apt-get install -y --no-install-recommends libze1 libze-intel-gpu1 intel-opencl-icd; \
    fi \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/bin/xchplot2                    /usr/local/bin/xchplot2
COPY --from=builder /usr/local/bin/sycl_sort_parity            /usr/local/bin/sycl_sort_parity
COPY --from=builder /usr/local/bin/sycl_bucket_offsets_parity  /usr/local/bin/sycl_bucket_offsets_parity
COPY --from=builder /usr/local/bin/sycl_g_x_parity             /usr/local/bin/sycl_g_x_parity
COPY --from=builder /usr/local/bin/plot_file_parity            /usr/local/bin/plot_file_parity
COPY --from=builder /opt/adaptivecpp                           /opt/adaptivecpp

ENV LD_LIBRARY_PATH=/opt/adaptivecpp/lib:${LD_LIBRARY_PATH}
ENV PATH=/opt/adaptivecpp/bin:${PATH}
# As in the release image, keep Level Zero enumeration in the loader when
# the Intel driver is installed but no render device is passed through.
ENV ZE_ENABLE_LOADER_INTERCEPT=1

ENTRYPOINT ["/usr/local/bin/xchplot2"]
CMD ["--help"]
