#!/usr/bin/env bash
# Run inside the release image, without a mounted farm or network.
set -euo pipefail

test "$(id -u)" != 0
test -s /opt/xchplot2/licenses/NOTICE
test -s /opt/xchplot2/licenses/LICENSE
test -s /opt/xchplot2/README.txt
xchplot2 devices -v
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"

# Use the same synthetic member as scripts/test/release.py. Exercise the
# installed runtime and writer, including the SYCL pipeline without a GPU.
group=$(printf 'ab%.0s' {1..32})
memo=$(printf '00%.0s' {1..112})
xchplot2 test 18 "$group" 2 0 0 -m "$memo" -o . -N reference.gplot
echo "18 2 0 0 gplot-v2 $group $memo . cpu.gplot" > cpu.tsv
xchplot2 batch cpu.tsv --devices cpu --cpu-workers 1 --compute off
cmp reference.gplot cpu.gplot
xchplot2 verify cpu.gplot --devices cpu --full --trials 100

case "${1:?expected sycl or cuda}" in
    sycl)
        echo "18 2 0 0 gplot-v2 $group $memo . sycl.gplot" > sycl.tsv
        ACPP_VISIBILITY_MASK=omp xchplot2 batch sycl.tsv --devices cpu --cpu-workers 1 \
            --compute off --sycl-cpu-test on
        cmp reference.gplot sycl.gplot ;;
    cuda) test ! -e /opt/xchplot2/lib/libacpp-rt.so ;;
    *) exit 2 ;;
esac
