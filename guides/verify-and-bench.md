# Verify plots and measure performance

Use `verify` on an existing file or `bench` to measure generation and publication on a chosen device. Both work without your farming keys.

| Question | Command |
|---|---|
| Can the plot produce valid proofs for sampled challenges? | `xchplot2 verify FILE --full --trials 100` |
| Which hardware searched for proof candidates? | Add `--verbose` to full verification. Use `--devices gpu0` to require a listed GPU. |
| How long do ten measured plots take on one GPU? | `xchplot2 bench --devices gpu0 -n 10 --warmup 1 -o /mnt/plots` |
| How quickly can this CPU plot? | `xchplot2 bench --devices cpu --cpu-workers 1 -n 10 --warmup 1 -o /mnt/plots` |

A `.gplot` can open successfully and still contain an invalid proof. A successful `--full` run validates the proofs it sampled. Compare the bytes with a matching reference or known checksum if you need to verify the entire file.

## Verify a plot

```bash
xchplot2 verify /path/to/NAME.gplot --full --trials 100
```

`verify` checks file structure, then samples quality chains for N random
challenges (default 100). `--full` also reconstructs and cryptographically
validates a full proof for every returned chain. An invalid plot structure
or invalid full proof returns status 2. In either mode, a sample with no
quality chains is inconclusive and returns status 4. Increase `--trials`
and retry. For byte parity, compare the plot with a matching CPU reference.
Ctrl-C stops sampling at a challenge or proof boundary and reports the
number of completed trials. An interrupted verification exits with status 4.

Quality-chain sampling runs on the CPU. With `--full`, eligible GPUs share
the search for proof candidates by default. The CPU finishes reconstructing
each proof and validates it against the challenge. If GPU search is
unavailable, the default uses the CPU for that step as well.

Use `-d` or `--devices` to select the hardware for the candidate search.
`--devices cpu` runs the entire check on the CPU. `--devices gpu` requires
eligible GPUs. To select particular GPUs, use the indices or PCI addresses
from `xchplot2 devices -v`, for example `-d gpu0,gpu2` or
`-d pci:0000:01:00.0`. A GPU-only selection reports an error if GPU search
is unavailable. `all` and mixed selections such as `gpu0,cpu` allow CPU
fallback. Add `--verbose` to see which devices actually searched for
proof candidates.

## Benchmark a device

`bench` measures how fast your hardware plots by writing synthetic
unfarmable `.gplot` files (random group IDs, no keys). The default report shows
seconds per plot, TiB/hour and a write-time estimate. `-v` adds TiB/s, TiB/day,
TiB/month (30-day basis) and detailed measurements. Use k28 to measure farming
throughput; smaller sizes report test-size results:

```bash
# Quick smoke (k=18 finishes in seconds on most GPUs)
xchplot2 bench -k 18 -n 3 -o /tmp

# Measure one GPU at k=28 after two warmup plots
xchplot2 bench -k 28 -n 10 --warmup 2 --devices 0 -o /scratch

# Also benchmark on a RAM filesystem when one has enough free space
xchplot2 bench -k 28 -o /scratch --compute-only
```

| Option | Meaning |
|---|---|
| `-k K`, `-s S` | Plot size and strength; defaults 28 and 2 |
| `-n N`, `--num N` | Measured plot count used to size the queue; default 10 |
| `--warmup W` | Initial completions excluded per worker; default 1 |
| `-o DIR`, `--out DIR` | Directory for real output writes; default current directory |
| `-d`/`--devices SPEC`, `--cpu`, `--cpu-workers N` | Select the [devices and CPU workers](hardware.md#identify-your-device) to measure |
| `--tier T` | Force a [streaming tier](hardware.md#memory-requirements), even when the pool fits |
| `-M`/`--max-host-ram SIZE`, `-t`/`--temp-dir DIR`, `--no-auto-spill` | Use the normal [host memory and spill policy](hardware.md#use-host-ram-and-disk-spill) |
| `--keep` | Retain synthetic output files on disk for inspection |
| `--json` | Also emit a JSON report to stdout for saving or comparing runs |
| `--compute-only` | Add a second pass using RAM-backed output when available |
| `--target-size TiB` | Estimate time to fill this capacity instead of the output directory's free space |
| `-v`, `-q` | More worker detail, or quieter informational output |

On Windows, the benchmark holds a read handle when the filesystem is outside
NTFS and ReFS, its type is unavailable, or it reports only legacy file IDs.
Other programs can read or rename these plots during the run and edit retained
plots afterward.

The queue contains `(warmup + num) × workers` plots. Faster workers can
complete more of that queue; `-n` does not guarantee equal per-worker counts.
Each worker's warmup is excluded separately. `-v` adds the steady-state
window and detailed per-worker measurements to the report. Increase `-n` if a short run
cannot measure a slower worker.

Every pass includes FSE compression and file writes. The second
`--compute-only` pass checks `XDG_RUNTIME_DIR` and `/dev/shm` on Linux, or the
Windows temporary directory. It uses a verified RAM filesystem with enough space.
Otherwise it reports a `compute+cache` pass in the output directory.
The disk-overhead estimate requires a disk first pass, a RAM second pass,
and measurements from the same workers using the same pipelines.

Bench records each plot’s size and completion time, then releases that temporary
file. The output volume needs room for the simultaneous writers. `--keep` lists
and retains all completed plots in the output directory. If interrupted before a pass
finishes, bench reports the number of plots published in that pass and exits
with status 4 after cleanup. Bench also cleans up its temporary RAM directory
and any output that became visible before its publication could be confirmed.
If cleanup fails, it reports the affected path and exits with status 2. Results and
time-to-fill estimates are printed to stderr. See [BENCHMARKS.md](../BENCHMARKS.md)
for the project's recorded measurements and comparison methodology.

Use `xchplot2 bench -k 28 -o /scratch --json > bench.json` to save the
measurements. The report includes the build version, plot parameters, queue
size and warmup, output directory, requested tier and host RAM policy, plus
per-pass throughput, measurement windows, worker labels, actual recorded
pipelines, and per-worker counts and interval spread. An empty pipeline means
that the worker did not record one; the requested tier is not an assertion
about the pipeline actually used. `workers_unmeasured` retains the human
report's lower-bound warning. The second pass is labeled `tmpfs` on Linux,
`ramdisk` on Windows, or `compute+cache` when it used the output directory.
Human output and progress go to stderr. The output directory follows the
[JSON path encoding](fill.md#read-paths-in-json-output). Compare runs under
similar device load because concurrent GPU use can change the measured rate.

## Single test plot

Generate a small test fixture using this synthetic group ID. Use `xchplot2 test --help` for the optional strength, member index and collection.

```bash
xchplot2 test 18 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
```

This accepts a 64-character hex group ID and derives its member ID. It uses
the reference CPU plotter by default. `-G` / `--gpu-all` selects the full GPU
pipeline. Add `-P` / `--profile` to a GPU run to print phase timings. Use
`-m` / `--memo HEX`, `-o` / `--out DIR`,
`-N` / `--out-name NAME` for output parameters. `--raw` writes a temporary
raw member and allows indices 0..65535; group output requires index 0.
Use `-v`/`--verbose` for diagnostics; the positional verbose argument remains
supported, with an explicit flag taking precedence.
Ctrl-C stops the CPU reference at a construction boundary. A GPU stage already
in flight can finish. Interruption before publication returns exit status 4
and preserves any existing output.
The [CPU-reference fixture](../CONTRIBUTING.md#building-and-running-tests)
shows a matching group-ID test and GPU batch. Arbitrary IDs and memos do not
produce farmable plots.

## Parity checks

```bash
xchplot2 parity-check --dir build/tools/parity
```

Runs the available `*_parity` and `*_test` executables, prints each result
and failure output, and returns nonzero if a test fails. `-v` includes timings
and output from successful tests; `-q` retains the final counts and failures. The default
directory is `./build/tools/parity`. Build the tests first; see
[CONTRIBUTING.md](../CONTRIBUTING.md#building-and-running-tests) for CMake,
CTest, hardware requirements, and CPU-reference byte comparisons.

[Command reference](../REFERENCE.md)
