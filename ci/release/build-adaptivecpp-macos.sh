#!/usr/bin/env bash
# Build the pinned experimental Apple Metal toolchain for native qualification.
set -euo pipefail
install_dir=${1:?Usage: build-adaptivecpp-macos.sh ABSOLUTE_INSTALL_DIRECTORY}
case "$install_dir" in /*) ;; *) echo "Use an absolute installation path." >&2; exit 2 ;; esac
build_dir=$(mktemp -d)
trap 'rm -rf "$build_dir"' EXIT
revision=b03d4fff3acab736c444cbdda4b3f7b845ffaa34
git -C "$build_dir" init --quiet
git -C "$build_dir" fetch --quiet --depth=1 https://github.com/AdaptiveCpp/AdaptiveCpp.git "$revision"
git -C "$build_dir" checkout --quiet --detach FETCH_HEAD
git -C "$build_dir" submodule update --init --recursive --depth=1
llvm_prefix=$(brew --prefix llvm@20)
lld_prefix=$(brew --prefix lld@20)
omp_prefix=$(brew --prefix libomp)
cmake -S "$build_dir" -B "$build_dir/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=/usr/bin/clang -DCMAKE_CXX_COMPILER=/usr/bin/clang++ \
    -DCLANG_EXECUTABLE_PATH="$llvm_prefix/bin/clang++" \
    -DLLVM_DIR="$llvm_prefix/lib/cmake/llvm" \
    -DCMAKE_OSX_SYSROOT="$(xcrun --show-sdk-path)" \
    -DCMAKE_INSTALL_PREFIX="$install_dir" \
    -DWITH_OPENCL_BACKEND=OFF -DWITH_METAL_BACKEND=ON \
    -DACPP_COMPILER_FEATURE_PROFILE=full \
    -DACPP_LLD_PATH="$lld_prefix/bin/ld64.lld" \
    -DSEQUENTIAL_LINK_LINE="$omp_prefix/lib/libomp.dylib" \
    "-DOMP_LINK_LINE=-fopenmp $omp_prefix/lib/libomp.dylib -L$omp_prefix/lib/" \
    "-DOMP_CXX_FLAGS=-fopenmp -D_ENABLE_EXTENDED_ALIGNED_STORAGE -I$omp_prefix/include"
cmake --build "$build_dir/build" --target install --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-3}"

licenses="$install_dir/share/licenses"
mkdir -p "$licenses"
cp "$build_dir/LICENSE" "$licenses/adaptivecpp.txt"
cp "$build_dir/include/hipSYCL/common/msgpack/LICENSE" "$licenses/msgpack.txt"
cp "$build_dir/include/hipSYCL/sycl/libkernel/detail/fp16/LICENSE" "$licenses/fp16.txt"
sed -n '1,/^\/\/ SOFTWARE\.$/p' "$build_dir/include/hipSYCL/common/unordered_dense.hpp" > "$licenses/unordered-dense.txt"
sed -n '/This software is available as a choice of the following licenses/,$p' \
    "$build_dir/src/runtime/support/minicoro.h" > "$licenses/minicoro.txt"
metal_headers=$(sed -n 's/^METAL_INCLUDE_DIR:PATH=//p' "$build_dir/build/CMakeCache.txt")
if [[ -f "$metal_headers/LICENSE.txt" ]]; then
    cp "$metal_headers/LICENSE.txt" "$licenses/metal-cpp.txt"
fi
