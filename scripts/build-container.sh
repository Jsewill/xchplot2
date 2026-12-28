#!/usr/bin/env bash
#
# build-container.sh — auto-detect GPU vendor on the host and run the
# matching `podman compose build <service>` with explicit build arguments.
#
# Container builds can't probe the GPU themselves (no device access),
# so this script does it from the host before invoking compose.
#
# Usage:
#   ./scripts/build-container.sh                 # auto-detect
#   ./scripts/build-container.sh --gpu nvidia    # force NVIDIA
#   ./scripts/build-container.sh --backend cuda  # native NVIDIA build without AdaptiveCpp
#   ./scripts/build-container.sh --gpu amd       # force AMD
#   ./scripts/build-container.sh --gpu intel     # force Intel
#   ./scripts/build-container.sh --gpu cpu       # CPU-only (AdaptiveCpp OpenMP)
#   ./scripts/build-container.sh --gpu amd --amd-target gfx1031
#   ./scripts/build-container.sh --gpu nvidia --cuda-arch '61;86'
#   ./scripts/build-container.sh --base-devel IMAGE --base-runtime IMAGE
#   ./scripts/build-container.sh --jobs 2        # parallel compilation jobs
#   ./scripts/build-container.sh --no-cache      # force clean rebuild
#   ./scripts/build-container.sh --engine docker # use docker compose instead

set -euo pipefail

ENGINE=podman
backend=sycl
GPU=""
cuda_arch=""
amd_target=""
base_devel=""
base_runtime=""
declare -a EXTRA_BUILD_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu|--backend|--engine|--cuda-arch|--amd-target|--base-devel|--base-runtime|--jobs)
            if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
                echo "$1 needs a value" >&2; exit 2
            fi
            case "$1" in
                --gpu) GPU="$2" ;;
                --backend) backend="$2" ;;
                --engine) ENGINE="$2" ;;
                --cuda-arch) cuda_arch="$2" ;;
                --amd-target) amd_target="$2" ;;
                --base-devel) base_devel="$2" ;;
                --base-runtime) base_runtime="$2" ;;
                --jobs)
                    [[ "$2" =~ ^[1-9][0-9]*$ ]] || { echo "--jobs requires a positive integer" >&2; exit 2; }
                    EXTRA_BUILD_ARGS+=(--build-arg "CMAKE_BUILD_PARALLEL_LEVEL=$2") ;;
            esac
            shift 2 ;;
        # Force a clean rebuild (ignore podman/docker layer cache). Useful
        # after a host upgrade (new nvcc / new AdaptiveCpp release / etc.)
        # where the cached layers reference stale toolchain versions.
        --no-cache) EXTRA_BUILD_ARGS+=("--no-cache"); shift 1 ;;
        -h|--help) sed -n '2,/^$/p' "$0" | sed 's/^# \?//'; exit 0 ;;
        *) echo "unknown arg: $1" >&2; exit 1 ;;
    esac
done

case "$backend" in
    sycl) ;;
    cuda)
        if [[ -n "$GPU" && "$GPU" != nvidia ]]; then
            echo "--backend cuda requires --gpu nvidia or no --gpu option." >&2
            exit 2
        fi
        GPU=nvidia ;;
    *) echo "--backend requires sycl or cuda." >&2; exit 2 ;;
esac

# ── Detect vendor ───────────────────────────────────────────────────────────
# Capture output first so `set -o pipefail` doesn't bite us — rocminfo and
# some nvidia-smi configurations exit non-zero even when they print useful
# information, and the pipefail bash setting then makes the entire pipeline
# return non-zero regardless of grep's match status.
detected_caps=""
detected_cuda_arch=""
if [[ -z "$cuda_arch" && ( -z "$GPU" || "$GPU" == nvidia ) ]] && command -v nvidia-smi >/dev/null; then
    caps=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader,nounits 2>/dev/null || true)
    detected_caps=$(sed -nE 's/^[[:space:]]*([0-9]+)\.([0-9])[[:space:]]*$/\1\2/p' <<< "$caps")
    detected_cuda_arch=$(awk '$1 >= 50' <<< "$detected_caps" | sort -un | paste -sd';')
    if [[ -n "$detected_caps" && -z "$detected_cuda_arch" ]]; then
        echo "[build-container] No detected NVIDIA card meets the sm_50 minimum." >&2
        if [[ "$GPU" == nvidia ]]; then
            echo "[build-container] For a cross-build, pass --cuda-arch with the destination architecture." >&2
            exit 2
        fi
    fi
fi
if [[ -z "$GPU" ]]; then
    nvidia_out=""
    rocm_out=""
    if command -v nvidia-smi >/dev/null; then
        nvidia_out=$(nvidia-smi -L 2>/dev/null || true)
    fi
    if command -v rocminfo >/dev/null; then
        rocm_out=$(rocminfo 2>/dev/null || true)
    fi

    if [[ -n "$detected_cuda_arch" || ( "$nvidia_out" == *GPU* && -z "$detected_caps" ) ]]; then
        GPU=nvidia
    elif [[ "$rocm_out" == *gfx* ]]; then
        GPU=amd
    elif grep -qsx '0x8086' /sys/class/drm/card[0-9]*/device/vendor ||
         { command -v lspci >/dev/null && lspci -nn | grep -Ei 'VGA compatible controller|3D controller|Display controller' | grep -Ei 'Intel|8086:' >/dev/null; }; then
        GPU=intel
    else
        echo "[build-container] No supported GPU detected via nvidia-smi, rocminfo, sysfs or lspci." >&2
        echo "[build-container]" >&2
        echo "[build-container] Either:" >&2
        echo "[build-container]   1. Run scripts/install-container-deps.sh, which installs the" >&2
        echo "[build-container]      discovery tool (nvidia-smi / rocminfo) along with the" >&2
        echo "[build-container]      container engine + GPU runtime." >&2
        echo "[build-container]   2. Install the discovery tool manually:" >&2
        echo "[build-container]        Arch:    sudo pacman -S nvidia-utils    (NVIDIA)" >&2
        echo "[build-container]                 sudo pacman -S rocminfo        (AMD)" >&2
        echo "[build-container]        Ubuntu:  sudo apt install nvidia-utils-XXX  (NVIDIA)" >&2
        echo "[build-container]                 sudo apt install rocminfo          (AMD)" >&2
        echo "[build-container]   3. Force a service explicitly:" >&2
        echo "[build-container]        $0 --gpu nvidia | amd | intel" >&2
        echo "[build-container]   4. Or build a CPU-only image (no GPU needed):" >&2
        echo "[build-container]        $0 --gpu cpu" >&2
        exit 1
    fi
fi

if [[ -n "$cuda_arch" && "$GPU" != nvidia || -n "$amd_target" && "$GPU" != amd ]]; then
    echo "Select the matching GPU vendor for --cuda-arch or --amd-target." >&2; exit 2
fi
case "$GPU" in
    nvidia)
        SERVICE=cuda
        if [[ "$backend" == cuda ]]; then SERVICE=native-cuda; fi
        cuda_arch=${cuda_arch:-$detected_cuda_arch}
        if [[ -z "$cuda_arch" ]]; then
            cuda_arch=89
            if [[ "$backend" == cuda && "$(uname -m)" =~ ^(aarch64|arm64)$ ]]; then
                cuda_arch=87
            fi
        fi
        if ! [[ "$cuda_arch" =~ ^[1-9][0-9]*(\;[1-9][0-9]*)*$ ]]; then
            echo "--cuda-arch requires a semicolon-separated list such as 61;86" >&2; exit 2
        fi
        min_arch=$(tr ';' '\n' <<< "$cuda_arch" | sort -n | head -1)
        if (( min_arch < 50 )); then
            echo "--cuda-arch requires sm_50 or newer." >&2; exit 2
        fi
        if (( min_arch < 75 )); then
            base_devel=${base_devel:-docker.io/nvidia/cuda:12.9.1-devel-ubuntu24.04}
            base_runtime=${base_runtime:-$base_devel}
        fi
        EXTRA_BUILD_ARGS+=(--build-arg "CUDA_ARCH=$cuda_arch")
        ;;
    amd)
        SERVICE=rocm
        if [[ -z "$amd_target" ]]; then
            if [[ -z "${rocm_out:-}" ]] && command -v rocminfo >/dev/null; then
                rocm_out=$(rocminfo 2>/dev/null || true)
            fi
            mapfile -t targets < <(sed -nE 's/^[[:space:]]*Name:[[:space:]]*(gfx[[:xdigit:]]+)[[:space:]]*$/\1/p' <<< "${rocm_out:-}" | sort -u)
            amd_target=generic
            if (( ${#targets[@]} == 1 )) && [[ ! ${targets[0]} =~ ^gfx101[012]$ ]]; then
                amd_target=${targets[0]}
            fi
        fi
        if [[ "$amd_target" == generic ]]; then
            target=generic
        elif [[ "$amd_target" =~ ^gfx[[:xdigit:]]+$ ]]; then
            target="hip:$amd_target"
        else
            echo "--amd-target requires generic or a gfx architecture such as gfx1031" >&2; exit 2
        fi
        EXTRA_BUILD_ARGS+=(--build-arg "ACPP_TARGETS=$target")
        ;;
    intel)
        SERVICE=intel
        echo "[build-container] vendor=intel service=$SERVICE (Level Zero, experimental)"
        ;;
    cpu)
        # CPU-only build: native C++ plotter and OpenMP kernel qualification.
        # Useful for headless CI, dev machines without a GPU, or as a
        # secondary worker on a `--devices` list alongside GPUs.
        # Relative throughput depends on the host CPU and GPU.
        SERVICE=cpu
        echo "[build-container] vendor=cpu service=$SERVICE (native CPU plotter)"
        ;;
    *)
        echo "unknown --gpu value: $GPU (expected nvidia|amd|intel|cpu)" >&2
        exit 1
        ;;
esac

# ── Invoke compose ──────────────────────────────────────────────────────────
case "$ENGINE" in
    podman) COMPOSE=(podman compose) ;;
    docker) COMPOSE=(docker compose) ;;
    *) echo "unknown --engine: $ENGINE (expected podman|docker)" >&2; exit 1 ;;
esac

if [[ -n "$base_devel" ]]; then EXTRA_BUILD_ARGS+=(--build-arg "BASE_DEVEL=$base_devel"); fi
if [[ -n "$base_runtime" ]]; then EXTRA_BUILD_ARGS+=(--build-arg "BASE_RUNTIME=$base_runtime"); fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
set -x
exec "${COMPOSE[@]}" build "${EXTRA_BUILD_ARGS[@]}" "$SERVICE"
