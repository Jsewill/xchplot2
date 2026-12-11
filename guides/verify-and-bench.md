# Measure plotting performance

<a name="verify-plots-and-measure-performance"></a>

Choose the device and output storage you want to measure. A benchmark uses synthetic plots and needs no farming keys.

| Measurement | Example |
|---|---|
| Ten measured plots on one GPU | `xchplot2 bench --devices gpu0 -n 10 --warmup 1 -o /mnt/plots` |
| Ten measured plots on one CPU worker | `xchplot2 bench --devices cpu --cpu-workers 1 -n 10 --warmup 1 -o /mnt/plots` |

## Verify a plot

For a file you already have, use `xchplot2 verify FILE --full`. [Check a finished plot](check-a-plot.md) · [Verification options and exit codes](../REFERENCE.md#verification)

## Benchmark a device

`bench` measures how fast your hardware plots by writing synthetic
unfarmable `.gplot` files (random group IDs, no keys), then reports
steady-state throughput in TiB/s, TiB/hour, TiB/day, and TiB/month
(30-day basis):

```bash
# Quick smoke (k=18 finishes in seconds on most GPUs)
xchplot2 bench -k 18 -n 3 -o /tmp

# Measure one GPU at k=28 after two warmup plots
xchplot2 bench -k 28 -n 10 --warmup 2 --devices 0 -o /scratch

# Also run a tmpfs pass to isolate compute from disk I/O
xchplot2 bench -k 28 -o /scratch --compute-only
```

| Option | Meaning |
|---|---|
| `-k K`, `-s S` | Plot size and strength; defaults 28 and 2 |
| `-n N`, `--num N` | Measured plot count used to size the queue; default 10 |
| `--warmup W` | Initial completions excluded per worker; default 1 |
| `-o DIR`, `--out DIR` | Directory for real output writes; default current directory |
| `--devices SPEC`, `--cpu`, `--cpu-workers N` | Select the [devices and CPU workers](hardware.md#identify-your-device) to measure |
| `--tier T` | Force a [streaming tier](hardware.md#memory-requirements), even when the pool fits |
| `--max-host-ram SIZE`, `--temp-dir DIR`, `--no-auto-spill` | Use the normal [host memory and spill policy](hardware.md#use-host-ram-and-disk-spill) |
| `--keep` | Retain synthetic output files on disk for inspection |
| `--compute-only` | Add a second pass using RAM-backed output when available |
| `--target-size TiB` | Estimate time to fill this capacity instead of the output directory's free space |
| `-v`, `-q` | More worker detail, or quieter informational output |

On Windows, the benchmark holds a read handle when the filesystem is outside
NTFS and ReFS, its type is unavailable, or it reports only legacy file IDs.
Other programs can read or rename these plots during the run and edit retained
plots afterward.

The queue contains `(warmup + num) × workers` plots. Faster workers can
complete more of that queue; `-n` does not guarantee equal per-worker counts.
Each worker's warmup is excluded separately, and the report shows the
steady-state window and per-worker rates. Increase `-n` if a short run
cannot measure a slower worker.

When comparing two builds or settings, use the same output filesystem,
GPU tier and warmup. Run each twice, reversing the order on the second
pair. Record any other GPU work during the measured plots. A desktop,
renderer or farmer can share the GPU while the plotter is running.

Every pass includes FSE compression and real file writes. The second
`--compute-only` pass uses tmpfs if there is enough room; otherwise it warns
and reports a `compute+cache` pass in the output directory. Inspect that label
before interpreting the difference as disk overhead.

Bench records each completed plot’s size and time, then releases its temporary
file. Allow space for the simultaneous writers. `--keep` retains disk output.
Temporary tmpfs output is removed to release the RAM. Results and
time-to-fill estimates are printed to stderr. See [BENCHMARKS.md](../BENCHMARKS.md)
for the project's recorded measurements and comparison methodology.

## Single test plot

Generate a small test fixture using this synthetic group ID. Use `xchplot2 test --help` for the optional strength, member index and collection.

```bash
xchplot2 test 18 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
```

This accepts a 64-character hex group ID and derives its member ID. It uses CPU phases by default;
`-G` / `--gpu-all` selects all available GPU phases, while `--gpu-t1`,
`--gpu-t2`, and `--gpu-t3` select individual phases. `-P` / `--profile`
prints phase timings. Use `-m` / `--memo HEX`, `-o` / `--out DIR`,
`-N` / `--out-name NAME` for output parameters. `--raw` writes a temporary
raw member and allows indices 0..65535; group output requires index 0.
The [CPU-reference fixture](../CONTRIBUTING.md#building-and-running-tests)
shows a matching group-ID test and GPU batch. Arbitrary IDs and memos do not
produce farmable plots.

## Parity checks

```bash
xchplot2 parity-check --dir build/tools/parity
```

Runs the available `*_parity` and `*_test` executables, prints each result
and failure output, and returns nonzero if a test fails. The default
directory is `./build/tools/parity`. Build the tests first; see
[CONTRIBUTING.md](../CONTRIBUTING.md#building-and-running-tests) for CMake,
CTest, hardware requirements, and CPU-reference byte comparisons.

[Command reference](../REFERENCE.md)
