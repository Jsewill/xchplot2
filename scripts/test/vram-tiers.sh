#!/usr/bin/env bash
# GPU regression: exact peak+buffer admission and a below-floor rejection.
# Defaults are k=28 CUDA/CUB floors; pass tier:peak-MiB pairs for other backends.
set -euo pipefail
if (( $# < 2 )); then
    echo "usage: $0 XCHPLOT2 DEVICE [--margin-mib N] [--logs DIR] [--max-host-ram SIZE] [tier:peak-MiB ...]" >&2
    exit 2
fi
binary=$(realpath "$1")
device=$2
shift 2
buffer=128
log_dir=""
ram_flags=()
while [[ ${1:-} == --* ]]; do
    [[ -n ${2:-} && $2 != --* ]] || { echo "$1 needs a value" >&2; exit 2; }
    case "$1" in
        --margin-mib) buffer="$2" ;;
        --logs) log_dir="$2" ;;
        --max-host-ram) ram_flags=(--max-host-ram "$2") ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
    shift 2
done
if (( $# == 0 )); then set -- tiny:1100 pinned:1150 minimal:3900 compact:5200 plain:7290; fi
[[ $buffer =~ ^(0|[1-9][0-9]{0,6})$ ]] || { echo 'invalid buffer MiB' >&2; exit 2; }
test_dir=$(mktemp -d)
trap 'rm -rf "$test_dir"' EXIT
log_dir=${log_dir:-$test_dir}
mkdir -p "$log_dir"
for spec in "$@"; do
    tier=${spec%%:*}
    peak=${spec#*:}
    [[ $tier =~ ^(plain|compact|minimal|tiny|pinned)$ && $peak =~ ^[1-9][0-9]{0,6}$ ]] || {
        echo "invalid tier:peak-MiB: $spec" >&2; exit 2;
    }
    cap=$((peak + buffer))
    run_log="$log_dir/$tier-boundary.log"
    reject_log="$log_dir/$tier-rejection.log"
    echo "Checking $tier at ${cap} MiB free (peak $peak + buffer $buffer)"
    if ! "$binary" bench --max-vram "${cap}M" --vram-margin "${buffer}M" --check-vram on "${ram_flags[@]}" \
        --devices "$device" --tier "$tier" -k 28 -n 3 --warmup 0 \
        --verbose --out "$test_dir" --config /dev/null > "$run_log" 2>&1; then
        cat "$run_log" >&2
        exit 1
    fi
    awk '/streaming tier:|peak device VRAM|PHYSICAL high|vram:/{print}' "$run_log"
    # Require an independent driver measurement, including on native CUDA where
    # the streaming allocator's own assertion does not cover runtime overhead.
    if ! awk -v cap="$cap" '$2 == "vram:" && $3 == "peak" {
        seen++; if ($4 <= 0 || $4 > cap) bad=1
    } END {exit (!seen || bad)}' "$run_log"; then
        cat "$run_log" >&2
        echo "FAIL: missing driver VRAM peak or peak exceeds ${cap} MiB" >&2
        exit 1
    fi
    if "$binary" bench --max-vram "$((cap - 1))M" --vram-margin "${buffer}M" --check-vram on "${ram_flags[@]}" \
        --devices "$device" --tier "$tier" -k 28 -n 1 --warmup 0 \
        --out "$test_dir" --config /dev/null > "$reject_log" 2>&1; then
        echo "FAIL: $tier accepted less than peak+buffer" >&2
        exit 1
    fi
    if ! grep -q 'including the VRAM buffer' "$reject_log"; then
        cat "$reject_log" >&2
        echo 'FAIL: rejection was unrelated to the VRAM floor' >&2
        exit 1
    fi
done
echo 'All requested GPU tier boundaries passed.'
