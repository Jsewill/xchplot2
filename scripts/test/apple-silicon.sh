#!/usr/bin/env bash
# Run from the extracted Apple Silicon qualification kit, on either Mac.
set -euo pipefail
umask 077
kit=$(cd "$(dirname "$0")" && pwd)
case ${1:-} in
    '') sizes=(18 28) ;;
    --smoke) sizes=(18) ;;
    *) echo "Usage: bash run-test.sh [--smoke]" >&2; exit 2 ;;
esac
if [[ $(uname -s) != Darwin || $(uname -m) != arm64 ]]; then
    echo "Use a native Terminal on an Apple Silicon Mac." >&2
    exit 2
fi
report=$(mktemp "$kit/results-XXXXXXXX")
work=$(mktemp -d "${TMPDIR:-/tmp}/xchplot2-apple-XXXXXXXX")
trap 'rm -rf "$work"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
exec > >(tee "$report") 2>&1
cd "$work"
echo "xchplot2 Apple Silicon hardware check"
echo "Report to send back: $report"
if [[ ${1:-} == --smoke ]]; then
    echo "Quick check (k18 only). Run bash run-test.sh without --smoke to include k28."
else
    echo "Full check (k18 and k28). Plots use temporary space and are removed after each check."
fi
memory=$(sysctl -n hw.memsize | awk '{printf "%.1f GiB", $1 / 1073741824}')
version=$(sw_vers -productVersion)
echo "macOS $version, $(sysctl -n machdep.cpu.brand_string), $memory unified memory"
status=0
metal_hardware_ok=1
if ! "$kit/bin/check-metal"; then
    metal_hardware_ok=0
    status=1
fi
group=$(printf 'ab%.0s' {1..32})
memo=$(printf '00%.0s' {1..112})
check_hash() {
    local digest
    case $1 in
        18) digest=5451f4350f9020b2e09dc4120c2b612e042162c94a50a216038c1817a89c3caa ;;
        28) digest=b9f895c47bd29855f47ec5d6668dfa035f5eefbb138fbe06cc089c86a42a1336 ;;
    esac
    echo "$digest  $2" | shasum -a 256 -c -
}
measure() {
    local result=0
    /usr/bin/time -lp -o resources.txt "$@" || result=$?
    awk '/^real / {print "Elapsed: " $2 " s"} /maximum resident set size/ {printf "Peak process RSS: %.0f MiB\n", $1 / 1048576}' resources.txt
    return "$result"
}
metal_cli="$kit/metal/bin/xchplot2"
metal_ready=0
if [[ ! -e $metal_cli ]]; then
    echo "SKIP  GPU plotting. This kit tests the CPU plotter and Metal hardware only."
    echo "For GPU plotting, use xchplot2-apple-silicon.zip on macOS 26 or later."
elif [[ ${version%%.*} -lt 26 ]]; then
    echo "SKIP  GPU plotting. This kit's experimental Metal plotter requires macOS 26 or later."
    echo "The Metal hardware check can run on macOS $version. It does not generate a plot."
elif (( ! metal_hardware_ok )); then
    echo "Skipping GPU plotting after the Metal hardware check failed. The CPU checks will still run."
elif [[ ! -x $metal_cli ]]; then
    echo "FAIL  The Metal plotter is not executable. Extract the original ZIP again using Archive Utility."
    status=1
else
    if ACPP_VISIBILITY_MASK=metal "$metal_cli" devices -v --config /dev/null > devices.txt && grep -Eq '\[0\].*backend=metal' devices.txt; then
        metal_ready=1
    else
        echo "FAIL  xchplot2 could not select a Metal GPU."
        status=1
    fi
    cat devices.txt
fi
for k in "${sizes[@]}"; do
    if [[ $k == 28 ]]; then
        free_kib=$(df -Pk . | awk 'NR == 2 {print $4}')
        if [[ $free_kib =~ ^[0-9]+$ && $free_kib -lt 1048576 ]]; then
            echo "The k28 file needs 1 GiB of free temporary space. Free space or set TMPDIR to a directory with room, then rerun."
            status=1
            continue
        fi
    fi
    echo "CPU plot and full-proof check, k$k strength 2"
    file="cpu-k$k.gplot"
    if measure "$kit/bin/xchplot2_cpu_qualification" "$k" "$file" && check_hash "$k" "$file"; then
        echo "PASS  k$k CPU plot matched the reference"
    else
        echo "FAIL  k$k CPU plot or proof check"
        status=1
    fi
    rm -f "$file"
    if (( metal_ready )); then
        echo "Metal plot and full-proof check, k$k strength 2"
        file="metal-k$k.gplot"
        printf '%s 2 0 0 gplot-v2 %s %s . %s\n' "$k" "$group" "$memo" "$file" > job.tsv
        if ACPP_VISIBILITY_MASK=metal measure "$metal_cli" batch job.tsv --devices gpu0 --cpu-workers off --config /dev/null &&
           check_hash "$k" "$file" &&
           "$metal_cli" verify "$file" --full --trials 100 --devices cpu --config /dev/null; then
            echo "PASS  k$k Metal plot matched the reference and passed full verification"
        else
            echo "FAIL  k$k Metal plot or proof check"
            status=1
            if [[ $k == 18 && ${#sizes[@]} -gt 1 ]]; then
                echo "Skipping the k28 Metal plot after the k18 failure. The k28 CPU check will still run."
                metal_ready=0
            fi
        fi
        rm -f "$file"
    fi
done
echo "Report to send back: $report"
exit "$status"
