#!/usr/bin/env bash
# Build the native CUDA image for the installed GPUs.
#   scripts/build-container.sh [--engine docker|podman] [--cuda-arch '61;86']
#       [--base-devel IMAGE] [--base-runtime IMAGE] [--jobs N] [--no-cache]

set -euo pipefail
engine=podman
cuda_arch=
base_devel=
base_runtime=
args=()
while (( $# )); do
    case "$1" in
        --engine|--cuda-arch|--base-devel|--base-runtime|--jobs)
            if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
                echo "$1 needs a value" >&2; exit 2
            fi
            case "$1" in
                --engine) engine=$2 ;;
                --cuda-arch) cuda_arch=$2 ;;
                --base-devel) base_devel=$2 ;;
                --base-runtime) base_runtime=$2 ;;
                --jobs)
                    if ! [[ "$2" =~ ^[1-9][0-9]*$ ]]; then echo "--jobs needs a positive count" >&2; exit 2; fi
                    args+=(--build-arg "BUILD_JOBS=$2");;
            esac
            shift 2 ;;
        --no-cache) args+=(--no-cache); shift ;;
        --help|-h) sed -n '2,/^$/p' "$0" | sed 's/^# \?//'; exit 0 ;;
        *) echo "Unknown build option: $1" >&2; exit 2 ;;
    esac
done
if [[ $engine != podman && $engine != docker ]]; then echo "--engine requires docker or podman" >&2; exit 2; fi
if [[ -z "$cuda_arch" ]] && command -v nvidia-smi >/dev/null; then
    caps=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader,nounits 2>/dev/null || true)
    cuda_arch=$(tr -d '.\r' <<< "$caps" | awk '/^[0-9]+$/ && $1 >= 50' | sort -un | paste -sd';')
    if [[ -n "$caps" && -z "$cuda_arch" ]]; then echo "CUDA requires Maxwell (SM 50) or newer" >&2; exit 1; fi
fi
cuda_arch=${cuda_arch:-89}
if ! [[ "$cuda_arch" =~ ^[1-9][0-9]*(\;[1-9][0-9]*)*$ ]]; then
    echo "--cuda-arch requires numeric architectures separated by semicolons" >&2; exit 2
fi
min_arch=$(tr ';' '\n' <<< "$cuda_arch" | sort -n | head -1)
if (( min_arch < 50 )); then echo "CUDA requires Maxwell (SM 50) or newer" >&2; exit 2; fi
if (( min_arch < 75 )); then
    base_devel=${base_devel:-docker.io/nvidia/cuda:12.9.1-devel-ubuntu24.04}
    base_runtime=${base_runtime:-$base_devel}
fi
args+=(--build-arg "CUDA_ARCH=$cuda_arch")
if [[ -n "$base_devel" ]]; then args+=(--build-arg "BASE_DEVEL=$base_devel"); fi
if [[ -n "$base_runtime" ]]; then args+=(--build-arg "BASE_RUNTIME=$base_runtime"); fi
exec "$engine" compose build "${args[@]}" cuda
