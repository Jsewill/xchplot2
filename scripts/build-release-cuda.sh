#!/usr/bin/env bash
# Build the Linux CUDA archive inside ci/release/cuda/Containerfile.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
arch=$(uname -m)
architectures='50-real;52-real;60-real;61-real;70-real;75-real;80-real;86-real;89-real;90-real;100-real;120'
if [[ $arch == aarch64 ]]; then
    architectures=$(nvcc --list-gpu-arch | awk '
        /^compute_[0-9]+$/ {
            sub(/^compute_/, "");
            targets = targets $0 "-real;";
            if ($0 + 0 > highest) highest = $0 + 0;
        }
        END { if (!highest) exit 1; print targets highest "-virtual" }
    ')
fi
build_dir="${1:-build/release-cuda}"
mkdir -p "$build_dir/licenses"
build_dir="$(cd "$build_dir" && pwd)"

cp /usr/share/doc/libssl-dev/copyright "$build_dir/licenses/libssl-dev.txt"
cp /usr/share/doc/cuda-cudart-12-9/copyright "$build_dir/licenses/cuda.txt"
curl --proto '=https' --tlsv1.2 -sSfL --retry 5 \
    https://raw.githubusercontent.com/NVIDIA/cccl/v2.8.2/LICENSE \
    -o "$build_dir/licenses/cuda-cccl.txt"
rust_docs="$(rustc --print sysroot)/share/doc/rust"
mkdir -p "$build_dir/licenses/rust-standard-library"
cp "$rust_docs/COPYRIGHT-library.html" "$build_dir/licenses/rust-standard-library/"
cp -r "$rust_docs/licenses" "$build_dir/licenses/rust-standard-library/"
cargo about generate --locked --fail --features "phone market" \
    --manifest-path keygen-rs/Cargo.toml --target "$arch-unknown-linux-gnu" \
    --output-file "$build_dir/licenses/rust.txt" ci/release/licenses.hbs
cmake -S . -DXCHPLOT2_BACKEND=cuda -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="$architectures" \
    -DCMAKE_CUDA_RUNTIME_LIBRARY=Static \
    -DXCHPLOT2_PACKAGE=ON -DXCHPLOT2_LICENSE_DIR="$build_dir/licenses"
cmake --build "$build_dir" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
ctest --test-dir "$build_dir" --output-on-failure --no-tests=error \
    -LE '^cuda-required$'
cpack --config "$build_dir/CPackConfig.cmake" -B "$build_dir/dist"
