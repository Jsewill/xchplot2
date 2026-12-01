#!/usr/bin/env bash
set -euo pipefail
if (( $# < 2 )); then
    echo "usage: $0 XCHPLOT2 DEVICE [tier:peak-MiB ...]" >&2
    exit 2
fi
binary=$1
device=$2
shift 2
exec python3 "$(dirname "$0")/vram-tiers.py" "$binary" "$device" "$@"
