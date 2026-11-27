#!/usr/bin/env bash
#
# run.sh — verify install-container-deps.sh's --dry-run output matches
# checked-in fixtures across (distro × engine × gpu) combinations.
#
# Each distro's full (engine × gpu) matrix runs inside a single
# arch/ubuntu/fedora container, so the cost is three image pulls + three
# container startups regardless of how many tuples the matrix expands to.
#
# Usage:
#   scripts/test/install-container-deps/run.sh            # diff mode (CI default)
#   scripts/test/install-container-deps/run.sh --update   # regenerate fixtures
#
# Use --engine podman|docker to override detection and --distro arch|ubuntu|fedora
# to run one fixture.

set -euo pipefail

# Derive ROOT from this script's own path so the harness works no
# matter what CWD it runs from. The previous `git rev-parse` form
# resolved against the *outer* CWD, so running this script from
# another repo's directory wrote fixtures into the wrong tree.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
FIXTURE_DIR="$ROOT/scripts/test/install-container-deps"

UPDATE=0
RUNTIME=""
FILTER=""
while (( $# )); do
    case "$1" in
        --update) UPDATE=1; shift ;;
        --engine) [[ ${2:-} == podman || ${2:-} == docker ]] || { echo "--engine requires podman or docker" >&2; exit 2; }
                  RUNTIME=$2; shift 2 ;;
        --distro) [[ ${2:-} =~ ^(arch|ubuntu|fedora)$ ]] || { echo "--distro requires arch, ubuntu or fedora" >&2; exit 2; }
                  FILTER=$2; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done
if [[ -n "$RUNTIME" ]]; then
    command -v "$RUNTIME" >/dev/null || { echo "run.sh: $RUNTIME is missing from PATH" >&2; exit 1; }
elif command -v podman >/dev/null; then
    RUNTIME=podman
elif command -v docker >/dev/null; then
    RUNTIME=docker
else
    echo "run.sh: neither podman nor docker on PATH" >&2
    exit 1
fi

declare -A IMAGES=(
    [arch]=docker.io/archlinux:latest
    [ubuntu]=docker.io/ubuntu:24.04
    [fedora]=docker.io/fedora:40
)

failed=0
for distro in arch ubuntu fedora; do
    [[ -z "$FILTER" || "$FILTER" == "$distro" ]] || continue

    img="${IMAGES[$distro]}"
    fixture="$FIXTURE_DIR/$distro.txt"
    tmp=$(mktemp)
    # shellcheck disable=SC2064  # intentional early expansion
    trap "rm -f '$tmp'" EXIT

    # All (engine × gpu) combos for this distro run in one container.
    # Each combo gets a `=== engine=X gpu=Y ===` header so the fixture
    # diffs cleanly when one tuple drifts.
    # shellcheck disable=SC2016  # $engine/$gpu intentionally evaluated inside the container shell
    "$RUNTIME" run --rm -v "$ROOT/scripts:/s:ro" "$img" bash -c '
        for engine in podman docker; do
            for gpu in nvidia amd intel cpu; do
                printf "=== engine=%s gpu=%s ===\n" "$engine" "$gpu"
                /s/install-container-deps.sh --dry-run \
                    --engine "$engine" --gpu "$gpu" 2>&1 \
                    || printf "[exit=%d]\n" $?
                printf "\n"
            done
        done
    ' > "$tmp"

    if (( UPDATE )); then
        cp "$tmp" "$fixture"
        echo "updated: $fixture"
    elif ! diff -u "$fixture" "$tmp"; then
        echo "::error::fixture mismatch for distro=$distro"
        failed=1
    else
        echo "ok: $distro"
    fi
done

exit $failed
