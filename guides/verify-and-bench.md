# Measure plotting performance

<a name="verify-plots-and-measure-performance"></a>

To check the installation with a small CPU plot, [try the practice run](first-plot.md).
To measure farming-size plots, use k28 with the device and storage you intend
to use. `bench` writes synthetic files, needs no plotting keys and removes
the files by default.

Run `xchplot2 devices -v` first. Replace the device selector and the output
directory in **one** example below.

| Measurement | Example |
|---|---|
| One GPU | `xchplot2 bench --devices gpu0 -n 10 --warmup 1 -o /mnt/plots` |
| One CPU worker per selected NUMA node | `xchplot2 bench --devices cpu --cpu-workers 1 -n 10 --warmup 1 -o /mnt/plots` |

With one worker, this measures ten plots after one warmup. With several,
the workers share a queue. Use `-v` to see the count each one completed.
To include assembly and publication, [time a group of ten](#time-a-group-of-ten).
During a real fill, compare [seconds per newly published member](dashboard.md#read-the-operations-view).

## Time a group of ten

This Linux example measures **one finished k28 group at strength 2**.
It uses the [RTX 5090 comparison](measurements/gpus.md#hashing-members-after-the-transfer)
input. You need no keys and the test file cannot be farmed.

Check free space with `df -h /dev/shm`. The file alone takes 9.22 GiB,
in addition to plotting memory and working space. On a smaller machine,
replace `/dev/shm` with a directory on the drive you want to measure.
For CPU plotting, replace `gpu0` with `cpu`.

```bash
(
  set -e
  dir=$(mktemp -d /dev/shm/xchplot2.XXXXXXXX)
  echo "Benchmark directory $dir"
  id=0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
  printf '28 2 0 0 gplot-v2-grouped %s "" "%s" trial.gplot 10\n' "$id" "$dir" > "$dir/job.tsv"
  time xchplot2 batch "$dir/job.tsv" --devices gpu0 --no-progress
  printf '842f1abc52271cc60aebb47e79f48feb753a067b96f34920eb0a4cd325a755b4  %s\n' "$dir/trial.gplot" | sha256sum -c -
  xchplot2 verify "$dir/trial.gplot" --full --trials 12
  rm -- "$dir/trial.gplot" "$dir/job.tsv"
  rmdir -- "$dir"
)
```

Divide the `real` time in seconds by ten to get **seconds per member**.
It includes startup, generation, assembly and publication. The checksum,
proof checks and cleanup run afterward. If a command fails, inspect the
printed directory before removing it. Add `--phase-timing on` to the
`batch` command to see where the time went.

### Compare two builds

From a source checkout with Python 3.11 or later, substitute the two executable
paths below. Use a trusted build as the baseline.

```bash
python3 scripts/test/compare-groups.py ./baseline/xchplot2 ./candidate/xchplot2 /dev/shm --devices gpu0
```

The script runs each build three times, alternating which starts first. It
reports the median seconds per published member, including startup. After
timing, the baseline CPU verifier samples every member of each distinct input.
Every run must match the baseline bytes. The script removes its files between
runs.

Use `--groups 8` to queue eight different ten-member files in one process.
Use `--members 80` for a single 80-member file. Either needs about 74 GiB for
finished files alone. Allow room for scratch and working memory, especially
on a RAM drive. Use `--max-vram 6000M` to give both builds the same VRAM
limit. For a fixed ten-member RAM batch, add
`--construction incremental --batch-members 10`.

## Verify a plot

For a file you already have, use `xchplot2 verify FILE --full`. [Check a finished plot](check-a-plot.md) · [Verification options and exit codes](../REFERENCE.md#verification)

## Benchmark a device

Read `steady-state` for seconds per plot after warmup. A lower time means
more plots per hour. `end-to-end` converts that rate to TiB/hour using
the mean size of all plots published in the pass.
On a busy machine, repeat with the same device load and destination before
comparing settings.

For a comparison you can share, use the same k, strength, warmup and
storage type on each machine. Check the output directory name in the
report for private information before sharing it.

```bash
xchplot2 bench -k 28 -s 2 -d gpu0 -n 10 --warmup 1 -o /mnt/plots -v --json > bench.json
```

For each pass, `bench` adds the measured workers' rates in plots per
second and reports the result in seconds per plot as `s_per_plot`.
`wall_seconds` includes warmup and the time to finish the queue.
Use `fill` to measure group assembly and publication together.

| Option | Meaning |
|---|---|
| `-k K`, `-s S` | Plot size and strength; defaults 28 and 2 |
| `-n N`, `--num N` | Measured plots per worker used to size the shared queue, default 10 |
| `--warmup W` | Initial completions excluded per worker; default 1 |
| `-o DIR`, `--out DIR` | Directory for real output writes; default current directory |
| `-d`/`--devices SPEC`, `--cpu`, `--cpu-workers N` | Select the [devices and CPU workers](hardware.md#identify-your-device) to measure |
| `--tier T` | Force a [streaming tier](hardware.md#memory-requirements), even when the pool fits |
| `--max-vram SIZE` | Limit the GPU plotting workspace. By default the plotter considers the available VRAM. Leave room for the driver and display. |
| `-M`/`--max-host-ram SIZE` | Limit plotting RAM. With `-d cpu`, `min` selects [one worker at its lowest allowance](hardware.md#cpu-worker-count-and-numa) |
| `-t`/`--temp-dir DIR`, `--no-auto-spill` | Control [disk spill for GPU plotting](hardware.md#use-host-ram-and-disk-spill) |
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
Each worker's warmup is excluded separately. The measurement ends when the
first worker finishes its last plot. Use `-v` to see each worker's counts
and the overlap between measurement windows.

If you see `rate from 1 of 2 workers`, only one worker contributed to
that pass's rate. The estimated write time uses the first pass's rate.
Check `workers_unmeasured` in each JSON pass. If any worker was excluded,
increase `-n` and repeat before comparing machines.

### Find the slowest stage

Run `xchplot2 bench -n 10 -v -o /mnt/plots` to see where each worker spends
time. The **writer** total includes sorting the exported fragments,
compressing them and publishing the file. Publication includes buffered
writes and waiting for the filesystem to make the file durable.

A CPU worker or a GPU using [Tiny replay](hardware.md#use-host-ram-and-disk-spill)
finishes writing each plot before starting the next. Look for `sequential`
in the report. With 2 seconds of generation and 3 seconds of writing,
that takes about 5 seconds per plot.

A GPU with a separate writer can start generating the next plot while
the previous one finishes. Full overlap in the same example gives about
3 seconds per plot. If the writer takes longer and the GPU waits for an
output slot, try a faster destination before adding another GPU.

**Writer waiting for transfer** measures how long the writer had to wait
for the GPU's output after taking a job. A zero can mean the transfer
finished before the writer was ready or that generation included the copy.
Both wait times are separate from the estimate because other work can
overlap them.

The estimate uses the measured stage speeds. Actual intervals can differ
because of other workloads, queued transfers and the measurement window.
`--json` includes `stage_seconds_per_plot` for workers with complete
measurements. It excludes warmup and queue drain just like the reported
rate.

With [multi-GPU sharding or a split pipeline](hardware.md#single-plot-multi-gpu-strategies),
the GPUs count as one worker. Use `-v` or `--json` to see the team. In JSON,
`device` lists the GPUs together, for example `gpu0,gpu1`, and `strategy`
is `shard-plot` or `pipeline-plot`. The team reports its overall rate only.
Its `pipeline` field stays empty, so `--compute-only` reports both rates
without estimating disk overhead.

When every worker reports its timings, the last two lines of the stage
report show how much faster the machine could plot if one stage ran at
twice its current speed. Compare each number with the estimated baseline
on the preceding line. For example, if doubling publication speed leaves
the estimate unchanged, a faster output drive alone is unlikely to help.
The calculation adds the workers' rates, assumes full overlap only for
workers with a separate writer and holds all other stage times constant. Look for
`modeled_seconds_per_plot` in the JSON output. Use the measured rate
for planning.

### Compare two runs

To check CPU scaling, compare `-d cpu --cpu-workers 1` with
`-d cpu --cpu-workers auto`. The count applies to [each selected NUMA
node](hardware.md#cpu-worker-count-and-numa). Compare the combined
rate and check how many workers actually ran. Measure the GPU separately
with `-d gpu0` before trying both together.

When comparing two builds or settings, use the same output filesystem,
GPU tier and warmup. Run each twice, reversing the order on the second
pair. Record any other GPU work during the measured plots. A desktop,
renderer or farmer can share the GPU while the plotter is running.

Every pass includes FSE compression and file writes. The second
`--compute-only` pass checks `XDG_RUNTIME_DIR` and `/dev/shm` on Linux, or the
Windows temporary directory. It uses a verified RAM filesystem with enough space.
Otherwise it reports a `compute+cache` pass in the output directory.
The disk-overhead estimate compares steady-state seconds per plot on disk
and in RAM. Both passes must use the same workers and pipelines, with a
measurement for every worker.

Bench records each plot’s size and completion time, then removes the file.
`--keep` lists and retains all completed plots in the output directory.

**Writing to a RAM disk?** Allow about 1 GiB per active writer at k28.
With `--keep`, allow that much for **every** plot, including warmups.
The planner accounts for this space separately from `--max-host-ram`
when it detects a RAM disk. If fewer workers start than you expected,
check `-v` or use `-o` with a disk directory.

If interrupted before a pass
finishes, bench reports the number of plots published in that pass and exits
with status 4 after cleanup. Bench also cleans up its temporary RAM directory
and any output that became visible before its publication could be confirmed.
If cleanup fails, it reports the affected path and exits with status 2. Results and
time-to-fill estimates are printed to stderr. See [BENCHMARKS.md](../BENCHMARKS.md)
for the project's recorded measurements and comparison methodology.

Compare runs with the same `plot_format`, k and strength. The JSON report
also includes the version, GPU build (`cuda` or `sycl`), plot
parameters, queue size, warmup, output directory, requested tier, VRAM
limit and host RAM policy. Each pass reports throughput, measurement
windows, worker labels, counts and interval spread.

`requested_tier` records the command-wide tier. `devices_requested`
records your `--devices` selection, including any per-device overrides
such as `gpu0:tiny`. It's empty if you left the selection to xchplot2.

Check each worker's `pipeline` to see what actually ran. An empty field
means the worker did not record a pipeline. For [Tiny replay](development/gpu-memory.md#tiny-replay),
`tiny-replay-packed` builds the tables once. Each output range needs
two passes with `tiny-replay-halves` or four with `tiny-replay-quarters`.
For example, the suffix `-ranges2` means four passes for one plot
with `tiny-replay-halves` and eight with `tiny-replay-quarters`.

In 0.18.0 and later, `-indexed` means rows share
common bits to fit more of the table in memory. The separate
`-prefix` label means a smaller search index saved VRAM. With
`-tiles`, the GPU sends one piece of the sorted output at a time
so the writer can use a smaller RAM buffer.

`tiny-replay-window` rebuilds smaller parts of the tables. For example,
`8x1` means eight output bands per pass and space for one right input.
The worker can temporarily cache more while the output fills up.
`-gpu-bins7` means seven bins of that cache stay on the GPU to save
host RAM. With `-gpu-t1`, a whole band of the first table also stays
on the GPU. The left input moves to RAM with `-host-left`. With
`-staged`, three bit planes move there too.

Use `-v` to see the pass count. Compare seconds per plot at the same
settings. Two wide passes can finish sooner than a single pass that
processes the input in many small pieces.

The second pass is labeled `tmpfs` on Linux,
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
