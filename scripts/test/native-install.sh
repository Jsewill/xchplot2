#!/usr/bin/env bash
# The same clean-system install check runs in Linux containers and WSL2.
set -euo pipefail
cd "$(dirname "$0")/../.."

gpu=${1:?usage: native-install.sh nvidia|amd|intel [--smoke|--full-cmake] [--no-acpp]}
shift
case "$gpu" in
    nvidia) backend=cuda; export XCHPLOT2_BUILD_CUDA=ON ;;
    amd)    backend=hip; export XCHPLOT2_BUILD_CUDA=OFF ;;
    intel)  backend=ze; export XCHPLOT2_BUILD_CUDA=OFF ;;
    *) echo "Unknown GPU vendor: $gpu" >&2; exit 1 ;;
esac

cargo_binary=build-native-install/cargo/bin/xchplot2
cmake_binary=build-native-install/cmake/tools/xchplot2/xchplot2
full_binary=$cargo_binary
case ${1:-} in
    --smoke) full_binary=; shift ;;
    --full-cmake) full_binary=$cmake_binary; shift ;;
esac
if [[ "${1:-}" == --no-acpp ]]; then
    export ACPP_PREFIX="$HOME/.local"
fi
acpp_prefix=${ACPP_PREFIX:-/opt/adaptivecpp}
bash scripts/install-deps.sh --gpu "$gpu" --acpp-prefix "$acpp_prefix" "$@"
export PATH="$HOME/.cargo/bin:$acpp_prefix/bin:$PATH"
# Hosted runners have no GPU to detect. SSCP compilation is portable;
# vendor kernel execution remains covered by the GPU hardware workflow.
export ACPP_TARGETS=generic CUDA_ARCHITECTURES=75
export CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-2}

cargo install --path . --locked --root "$PWD/build-native-install/cargo" \
    --target-dir "$PWD/build-native-install/cargo-target"
# cargo install --git can discard its temporary target directory. Runtime
# libraries must remain available after that cleanup.
rm -rf build-native-install/cargo-target
# Runtime checks are CPU-only. Vendor backend files and tools are checked
# below; probing their drivers on a hosted runner is not a hardware test.
export ACPP_VISIBILITY_MASK=omp
"$cargo_binary" --help
if [[ "$gpu" == nvidia && "$full_binary" == "$cargo_binary" ]]; then
    # Installing or removing native CUDA must leave the SYCL command intact.
    prefix="$PWD/build-native-install/cargo"
    sycl_hash=$(sha256sum "$cargo_binary")
    cargo install --path backends/cuda --locked --root "$prefix" \
        --target-dir "$PWD/build-native-install/cargo-target"
    rm -rf build-native-install/cargo-target
    "$prefix/bin/xchplot2-cuda" --version
    for command in create firewall plotting join leave discover approve broker members service status; do
        "$prefix/bin/xchplot2-cuda" compute "$command" --help | grep -E "^Usage: .*xchplot2-cuda'? compute $command "
    done
    sha256sum --check <<< "$sycl_hash"
    cargo uninstall --root "$prefix" xchplot2-cuda
    test ! -e "$prefix/bin/xchplot2-cuda"
    sha256sum --check <<< "$sycl_hash"
    "$cargo_binary" --version
fi

test -f "$acpp_prefix/lib/hipSYCL/librt-backend-$backend.so"
if [[ "$gpu" == intel ]]; then
    "$acpp_prefix/lib/hipSYCL/ext/llvm-spirv/bin/llvm-spirv" --version
fi

cmake -S . -B build-native-install/cmake -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
    -DXCHPLOT2_BUILD_CUDA="$XCHPLOT2_BUILD_CUDA" \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHITECTURES" \
    -DACPP_TARGETS="$ACPP_TARGETS"
cmake --build build-native-install/cmake --parallel "$CARGO_BUILD_JOBS" \
    --target xchplot2 plot_file_parity sycl_twophase_budget_test solver_filter_parity
"$cmake_binary" --help
failed=()
ctest --test-dir build-native-install/cmake \
    --output-on-failure --no-tests=error \
    -R '^(plot_file_parity|sycl_twophase_budget_test|solver_filter_parity)$' || failed+=("CMake parity tests")

for binary in "$cargo_binary" "$cmake_binary"; do
    echo "Testing plot recovery and proofs with $binary"
    python3 scripts/test/recovery.py "$binary" || failed+=("recovery.py with $binary")
    if [[ $binary == "$full_binary" ]]; then
        echo "Testing grouped plotting, direct and automatic compute with $binary"
        python3 scripts/test/group-cli.py "$binary" --automatic-compute --compute || failed+=("group-cli.py with $binary")
        echo "Testing compute management with $binary"
        python3 scripts/test/compute-cli.py "$binary" || failed+=("compute-cli.py with $binary")
    fi
done
if (( ${#failed[@]} )); then
    printf 'Failed %s\n' "${failed[@]}" >&2
    exit 1
fi
