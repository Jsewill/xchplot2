#!/usr/bin/env bash
#
# test-multi-gpu.sh — smoke test for the --devices flag.
#
# Two passes:
#
#   1. Argument-parsing checks. Runs xchplot2 against an empty manifest
#      (run_batch returns before touching the GPU, so these work on any
#      host including CI with no GPU visible).
#
#   2. Live multi-device plot, runtime-gated. Skipped automatically when
#      < 2 GPUs are enumerable — so single-GPU dev boxes just see the
#      parse checks run green, and a 2+ GPU rig exercises the fan-out.
#
# Usage:
#   scripts/test-multi-gpu.sh [path/to/xchplot2] [--gpu-count N]
#
# If the path is omitted, falls back to `xchplot2` on PATH (so
# `cargo install --path .` followed by this script works out of the
# box).

set -u
XCHPLOT2=""
GPU_COUNT=""
while (( $# )); do
    case "$1" in
        --gpu-count) [[ ${2:-} =~ ^[0-9]+$ ]] || { echo "--gpu-count needs a nonnegative integer" >&2; exit 2; }
                     GPU_COUNT=$2; shift 2 ;;
        -*) echo "Unknown argument: $1" >&2; exit 2 ;;
        *) [[ -z "$XCHPLOT2" ]] || { echo "Supply one executable" >&2; exit 2; }
           XCHPLOT2=$1; shift ;;
    esac
done
XCHPLOT2=${XCHPLOT2:-$(command -v xchplot2 || true)}
if [[ -z "$XCHPLOT2" || ! -x "$XCHPLOT2" ]]; then
    echo "ERROR: xchplot2 not found. Pass path as \$1 or put it on \$PATH." >&2
    exit 1
fi

PASS=0; FAIL=0; SKIP=0
pass() { printf '  \e[32mPASS\e[0m: %s\n' "$1"; PASS=$((PASS+1)); }
fail() { printf '  \e[31mFAIL\e[0m: %s\n' "$1"; FAIL=$((FAIL+1)); }
skip() { printf '  \e[33mSKIP\e[0m: %s\n' "$1"; SKIP=$((SKIP+1)); }

EMPTY_TSV=$(mktemp -t xchplot2-empty-XXXXXX.tsv)
TMP_OUT=$(mktemp -d -t xchplot2-multigpu-out-XXXXXX)
trap 'rm -rf "$EMPTY_TSV" "$TMP_OUT"' EXIT

check_accept() {
    local desc="$1"; shift
    if "$XCHPLOT2" batch "$EMPTY_TSV" "$@" >/dev/null 2>&1; then
        pass "accepts $desc"
    else
        fail "accepts $desc (exit $?)"
    fi
}
check_reject() {
    local desc="$1"; shift
    if ! "$XCHPLOT2" batch "$EMPTY_TSV" "$@" >/dev/null 2>&1; then
        pass "rejects $desc"
    else
        fail "rejects $desc (should have exited nonzero)"
    fi
}

echo "==> --devices argument parsing ($XCHPLOT2)"
check_accept "'all'"              --devices all
check_accept "single id '0'"      --devices 0
check_accept "explicit list"      --devices 0,1,2
check_reject "garbage spec"       --devices badspec
check_reject "negative id"        --devices -1
check_reject "empty value"        --devices ""

# --- Live multi-GPU plot (runtime-gated) ---
echo "==> multi-device plot"

if [[ -z "$GPU_COUNT" ]]; then
    inventory=$("$XCHPLOT2" devices) || exit 1
    GPU_COUNT=$(awk '/^  \[[0-9]+\]/ {count++} END {print count+0}' <<< "$inventory")
fi

if (( 10#$GPU_COUNT < 2 )); then
    skip "need >=2 GPUs (got $GPU_COUNT); pass --gpu-count N to override"
else
    # Use k=22 and two plots to exercise both workers.
    #
    # We build a MANIFEST with group_id_hex + memo_hex (`batch` derives
    # member IDs from the group before running the GPU pipeline) rather
    # than invoking `plot` with synthetic BLS keys — pos2_keygen rejects
    # anything that isn't a real G1 public key with rc=-1 before the
    # pipeline ever sees it.
    LIVE_TSV="$TMP_OUT/live.tsv"
    printf '22\t2\t0\t0\tgplot-v2\tabababababababababababababababababababababababababababababababab\t00\t%s\tm1.gplot\n22\t2\t0\t0\tgplot-v2\tcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd\t00\t%s\tm2.gplot\n' \
        "$TMP_OUT" "$TMP_OUT" > "$LIVE_TSV"

    if "$XCHPLOT2" batch "$LIVE_TSV" --devices 0,1 >"$TMP_OUT/log" 2>&1
    then
        # Two output files expected, each starting with the 'PoS2' magic.
        local_ok=1
        shopt -s nullglob
        plots=("$TMP_OUT"/m?.gplot)
        if [[ "${#plots[@]}" -ne 2 ]]; then
            fail "expected 2 plots, got ${#plots[@]}"
            local_ok=0
        else
            for p in "${plots[@]}"; do
                magic=$(head -c 4 "$p" | tr -d '\0')
                if [[ "$magic" != "PoS2" ]]; then
                    fail "bad magic in $(basename "$p"): '$magic'"
                    local_ok=0
                fi
            done
        fi
        if (( local_ok )); then
            pass "wrote 2 k=22 plots across devices 0,1"
        fi
    else
        fail "batch --devices 0,1 failed (see $TMP_OUT/log)"
        sed 's/^/    /' "$TMP_OUT/log"
    fi

    echo "==> cross-device byte-stability"
    # 4-entry manifest exercises round-robin (2 plots per worker on a
    # 2-GPU rig). Plot output must be byte-identical regardless of
    # which worker ran it; if --devices 0 and --devices 0,1 produce
    # different SHAs for the same plot_id, the multi-device path has
    # introduced non-determinism we shouldn't ship.
    SD_DIR="$TMP_OUT/sd"
    MD_DIR="$TMP_OUT/md"
    mkdir -p "$SD_DIR" "$MD_DIR"
    SD_TSV="$TMP_OUT/parity_sd.tsv"
    MD_TSV="$TMP_OUT/parity_md.tsv"
    {
        a64=$(printf '%64s' '' | tr ' ' a)
        b64=$(printf '%64s' '' | tr ' ' b)
        c64=$(printf '%64s' '' | tr ' ' c)
        d64=$(printf '%64s' '' | tr ' ' d)
        printf '22\t2\t0\t0\tgplot-v2\t%s\t00\t%s\tp0.gplot\n' "$a64" "$SD_DIR"
        printf '22\t2\t0\t0\tgplot-v2\t%s\t00\t%s\tp1.gplot\n' "$b64" "$SD_DIR"
        printf '22\t2\t0\t0\tgplot-v2\t%s\t00\t%s\tp2.gplot\n' "$c64" "$SD_DIR"
        printf '22\t2\t0\t0\tgplot-v2\t%s\t00\t%s\tp3.gplot\n' "$d64" "$SD_DIR"
    } > "$SD_TSV"
    sed "s|$SD_DIR|$MD_DIR|g" "$SD_TSV" > "$MD_TSV"

    if "$XCHPLOT2" batch "$SD_TSV" --devices 0     >"$TMP_OUT/sd.log" 2>&1 \
    && "$XCHPLOT2" batch "$MD_TSV" --devices 0,1 >"$TMP_OUT/md.log" 2>&1
    then
        parity_ok=1
        for f in "$SD_DIR"/p?.gplot; do
            name=$(basename "$f")
            sd_sha=$(sha256sum "$f"          | awk '{print $1}')
            md_sha=$(sha256sum "$MD_DIR/$name" | awk '{print $1}')
            if [[ "$sd_sha" != "$md_sha" ]]; then
                fail "byte mismatch on $name (sd=${sd_sha:0:12} md=${md_sha:0:12})"
                parity_ok=0
            fi
        done
        if (( parity_ok )); then
            pass "single-device and multi-device produced byte-identical plots"
        fi
    else
        fail "cross-device parity batches failed (logs in $TMP_OUT/sd.log, md.log)"
    fi
fi

echo
printf '==> %d passed, %d failed, %d skipped\n' "$PASS" "$FAIL" "$SKIP"
exit $(( FAIL > 0 ? 1 : 0 ))
