# GPU plotting measurements

These experiments measure current-format generation and publication. Each section identifies the device, tier, number of members and conditions for its comparison.

[Benchmark overview and method](../../BENCHMARKS.md) · [Run a benchmark](../verify-and-bench.md#benchmark-a-device)

## December 31 two queued groups on an RTX 3070

One process published two ten-member files in **69.35 s**, down from
72.59 s with [the earlier group writer](https://github.com/Jsewill/xchplot2/pull/74).
That gives **4.7% more throughput**. The plotter can reserve the second
file while it generates the remaining members. It can also publish a
finished file without waiting for another member from the GPU.

| Native CUDA, 20 members | Three runs (s) | Median (s/member) |
|---|---|---:|
| Earlier writer | 72.508, 72.586, 72.633 | 3.63 |
| Development | 69.225, 69.352, 69.415 | 3.47 |

This [two-build comparison](../verify-and-bench.md#compare-two-builds)
used a Linux RAM drive, 12 threads on a Ryzen 7 5800X, k28 strength 2,
6,000 MiB of plotting VRAM and a 23,200 MiB host limit. Each run started
a new process with no warmup. The two outputs used different inputs.
Both matched their respective baselines on every run. Verification and
cleanup ran after timing.

To repeat the comparison, add `--groups 2 --workers 12 --max-vram 6000M
--max-host-ram 23200M --construction incremental --batch-members 10`.
The RAM drive needs 18.44 GiB for the files alone.

## December 31 RTX 3070 with scratch and output on one SSD

When the first batch fit in the Linux file cache, the plotter could pack
it without waiting for a second read from the SSD. For a much larger
group the time barely changed.

| Members | Early release | Cache reuse | With reuse (s/member) |
|---|---:|---:|---:|
| 10 | 84.54 s | 63.18 s | 6.32 |
| 80 | 682.05 s | 677.57 s | 8.47 |

These tests used native CUDA, k28 strength 2, 12 threads on a Ryzen 7
5800X, a 6,000 MiB VRAM limit and a shared SATA SSD. Times include
startup through publication with no warmup. The table shows the median
for each setting. Each pair of files matched byte for byte.

- **Ten members.** Two runs per build in reverse order on the second
  pass, with two batches of five, external construction and an 18,400 MiB
  host limit. Scratch reads took 15.37–16.09 s before and 0.60 s after.
  Peak process memory was 5.93 GiB in both cases, excluding file cache.
- **Eighty members.** One run per build with automatic construction and
  a 36,864 MiB host limit. Both read 45.2 GiB of scratch data. The 0.7%
  difference is too small to draw a conclusion from a single pair.
  Full-proof checks sampled all 80 members after timing.

The [cache policy](../construction.md#overlap-scratch-reads-and-output-writes)
lets Linux reclaim these pages when another application needs memory.

## December 31 RTX 5090 on a Threadripper PRO 9985WX

[MattHintz tested two CUDA lookup table layouts](https://github.com/Jsewill/xchplot2/pull/75)
on an earlier experimental build. With four groups running together,
the replicated table increased throughput by **18.0%**. With one group,
most of the time saved in generation went into waiting for output.

| Groups of ten | Original | Replicated | Replicated (s/member) |
|---|---:|---:|---:|
| One | 11.55 s | 11.39 s | 1.14 |
| Four concurrent | 39.95 s | 33.86 s | 0.85 |

These are elapsed times for a fixed k28 strength-2 input, from the
first launch through publication on a Linux RAM drive and process exit.
The four-group figures are means of three runs per layout. The single
group ran once per layout. No warmup was reported.
Both builds used the same experimental queue.
The current queue differs, so the gain on the current build is unknown.

## December 30 single plots

| GPU and backend | VRAM limit | 0.19.0 (s/plot) | Development (s/plot) | Throughput gain |
|---|---:|---:|---:|---:|
| RTX 3070, native CUDA | 6,000 MiB | 3.514 | 3.240 | 8.5% |
| RX 6700 XT, SYCL | 8,400 MiB | 3.908 | 3.738 | 4.5% |

Each figure is the median of three ten-plot averages from
[`bench`](../verify-and-bench.md#benchmark-a-device), interleaving builds
on the same hosts as the group tests below. Each run used one GPU,
k28 strength 2, one warmup, an 8,900 MiB host limit and a Linux RAM
drive. Both builds used the Pool tier with disk spill disabled.

## December 30 RAM-drive groups

### Time to publish ten members

On the RTX 3070, the development build saved **7.56 s per group** over
0.19.0. On the RX 6700 XT it saved **5.02 s**. The times include
starting the process, generating ten k28 strength-2 members, assembling
them and publishing one 9.22 GiB file.

| GPU and backend | VRAM limit | 0.19.0 | Development | Seconds per member | Throughput gain |
|---|---:|---:|---:|---:|---:|
| RTX 3070, native CUDA | 6,000 MiB | 44.57 s | 37.01 s | 3.70 | 20.4% |
| RX 6700 XT, SYCL | 8,450 MiB | 46.08 s | 41.05 s | 4.11 | 12.2% |

Use the [ten-member test](../verify-and-bench.md#time-a-group-of-ten)
to compare builds on your machine. Each row shows the median of three
runs per build, interleaved on one host with six cores, 12 threads and
a Linux RAM drive. The RTX 3070 ran on a Ryzen 7 5800X with automatic
host RAM sizing. The Radeon ran on a Ryzen 9 5950X with a 23,200 MiB
host RAM limit. Each Radeon build had a separate two-member warmup
to populate the GPU compiler cache.

Peak process RAM stayed within 21 MiB of the release on each machine.
Allow about 13.2 GiB for the process **plus** the RAM drive and system
headroom. All files matched the reference SHA-256. Full-proof sampling
passed on the first file from each build on each machine. The checks ran
outside the timed interval.

### What helped at 6,000 MiB of VRAM?

[MattHintz's experiments in #73](https://github.com/Jsewill/xchplot2/pull/73)
suggested two ways to spend less time waiting. We tested them separately
and together on an RTX 3070. Reserving output space while the GPU was
working saved the most time. It cut the wait between sizing the group
and starting the payload from **2.51 s to 0.42 s**.

| When to reserve the file | Usual GPU transfer | Reuse an idle GPU column |
|---|---:|---:|
| After sizing | 44.28 s | 43.90 s |
| During generation | 42.17 s | 41.73 s |

These earlier prototypes isolate two changes in the development build.
Each cell is the median wall time for three fresh processes writing the
same ten-member k28 strength-2 group to Linux tmpfs. The prototype runs
used native CUDA, 12 threads on a Ryzen 7 5800X, a 23,200 MiB host RAM
limit, compact members, one incremental batch, automatic generation
overlap and I/O overlap enabled. Disk spill was disabled.
All four peaked at **13.04 GiB of process RAM**. The RAM drive held the
9.22 GiB file separately. Reserving it earlier ties up that memory sooner.

The plotter checks RAM and free space before reserving a fresh private
file. On the low-VRAM CUDA path, it can start the next member while
the previous one transfers to the host. It waits before reusing the
column being read. Neither change needs a command-line switch.

**Is 6,000 MiB a recommended limit?** Leave `--max-vram` unset unless you
need to reserve memory for other work. On a shared RTX 4090 we repeated
the comparison with four members and a 12,700 MiB host RAM limit. With both
changes enabled, median group time fell from 7.99 to 7.01 s at 6,000 MiB
and from 7.34 to 6.71 s at 8,000 MiB. At 10,300 MiB there was room for
a dedicated output buffer. We saw no gain there (6.05 vs 6.20 s).
These short runs varied with other activity on the machine.

### How much changed after #73?

With the same RTX 3070 and 6,000 MiB cap, we compared the code just
after [#73](https://github.com/Jsewill/xchplot2/pull/73) with all the
changes above. Each result is the median time to publish one group in
three separate runs.

| Ten k28 strength-2 members | After #73 | Development | Throughput gain |
|---|---:|---:|---:|
| `plot --group-members 10` with phase timing | 44.11 s | 36.78 s | 19.9% |
| `batch` with the prototype settings, timing off | 44.20 s | 36.75 s | 20.3% |

With `plot`, the time from starting the append to processing the payload
fell from 2.96 to 1.11 seconds. That interval includes sizing and the
remaining recovery hash. Host RAM sizing was automatic for `plot` and
capped at 23,200 MiB for `batch`. Process memory peaked at 13.04 GiB.
Each command used its own fixed plot identity. All six files for each
command matched.

## December 30 RTX 5090 on an EPYC 7542

On a host with a fast GPU and slower cores, a grouped job spent most
of its time outside the GPU. The RTX 5090 made a single plot in under
a second, but took 3.4 s per member in a group of ten. Hashing each
member after its transfer, instead of during it, cut the group from
**34.99 s to 28.52 s**.

| GPU | Single plots (s/plot) | Group of ten (s) | Per member (s) |
|---|---:|---:|---:|
| RTX 5090 | 0.896 and 0.981 | 34.41 | 3.44 |
| RTX 3070 Ti | 3.222 and 3.259 | 45.79 | 4.58 |
| Both GPUs | 0.749 | — | — |
| Both GPUs and the CPU | 0.961 | 37.88 | 3.79 |

These runs used the 0.19.0 native CUDA release on Linux with an
EPYC 7542 (32 cores, 64 threads), 220 GiB of RAM and output to a RAM
drive. Single plots are `bench -n 10` averages after one warmup, at
k28 and strength 2. Group times run from process start through
publication of one ten-member file with `plot --group-members 10`,
averaged over three jobs on the RTX 5090 and two on the others. Every
setting was left on automatic. With the CPU added, the RTX 5090
averaged 1.38 s/plot in `bench`, slower than on its own.

### Hashing members after the transfer

The recovery digest is one SHA-256 over every member in order. With a
packed transfer it ran in the callback that holds the GPU's output
slot. On this host the digest takes about 1.6 s per member, and the
next member could not leave the GPU until it finished.

| RTX 5090, group of ten | Before | After |
|---|---:|---:|
| Process start to exit | 34.99 s | 28.52 s |
| Last member transferred at | 24.65 s | 10.12 s |
| GPU wait for the output slot | 1.49 s/member | none |
| Digest complete at | 24.65 s | 18.04 s |

Each time averages jobs built from the same commit with and without
the change, run in alternating order with `batch --devices gpu0
--phase-timing on` on the same synthetic input: four jobs before
(34.67 to 35.26 s) and three after (28.47 to 28.56 s). All outputs
were 9,899,041,114 bytes with SHA-256 `842f1abc…a755b4`, matching
the raw-member CPU run in [MattHintz’s group writer change](https://github.com/Jsewill/xchplot2/pull/71).
[DaOneLuna contributed the hash change and measurements](https://github.com/Jsewill/xchplot2/pull/72).
[Run the same ten-member input](../verify-and-bench.md#time-a-group-of-ten).
The phase rows come from one job of each build.

The digest is now the longest stage after generation. It finishes
about 8 s after the last member on this host, so a faster digest or
a faster core shortens the job further. The RTX 3070 Ti generates a
member in 3.4 s and never waited for the digest. It uses a raw
transfer, which hashes its input as it arrives, and its time did not
change (45.66 and 46.12 s before, 45.67 and 45.84 s after).

On a RAM drive, reserving the 10 GiB output took another 4.1 s in
`fallocate` before the first write. Reservation time varies by filesystem.

## December 26 Tiny with limited RAM and VRAM

When both limits are tight, [Tiny replay](../development/gpu-memory.md#tiny-replay)
can reuse space in unfinished output to keep more inputs available.
On a shared RTX 4090, SYCL went from 32 passes to two. Native CUDA
needed two passes in both builds but rebuilt fewer inputs.

| Backend | Host RAM limit | Before | With reuse | Time saved |
|---|---:|---:|---:|---:|
| Native CUDA | 1,024 MiB | 114.97 s | 99.74 s | 13% |
| SYCL | 1,152 MiB | 151.00 s | 104.33 s | 31% |

Each cell averages two separate Linux `batch` runs at k28, strength 2,
from process start through writing one plot to RAM and exiting. Both
development builds used the same CPU affinity, `--tier tiny --max-vram
1536MiB --vram-margin 256MiB --no-auto-spill`, and the same input.
The output matched the [reference digest](../../CONTRIBUTING.md#compare-kernel-and-format-changes)
in every run.
Other workloads were active. The new SYCL runs took 100.42 and 108.24 s,
so allow for run-to-run variation.

Leave room for the runtime and the output. Sampled peak GPU memory for
the plotting process rose from 1,448 to 1,510 MiB on native CUDA and
fell from 1,628 to 1,508 MiB on SYCL. The RAM drive used another 0.93 GiB
outside the plotting budget.

## December 22 grouped plotting with limited VRAM

If you have little free VRAM, leaving more system RAM available can
save several GPU passes. In development builds after 0.17.0, `fill`
and compute workers can reuse the RAM a GPU table releases before the
group builder needs the result. That let the same jobs switch from
four passes to one.

| RTX 4090, 512 MiB plotting VRAM | Host limit | Before reuse | With reuse |
|---|---:|---:|---:|
| Native CUDA, local `fill` | 6.25 GiB | 22.28 s | 10.92 s |
| Native CUDA, compute worker | 8.5 GiB | 25.12 s | 12.42 s |
| SYCL, compute worker | 8.5 GiB | 25.69 s | 12.98 s |

Each cell times one k28 strength-2 member from process start through
group publication and exit. The shared GPU used automatic tier
selection, four CPU threads and a RAM drive. The worker sent a packed
member over loopback, so a remote worker would also depend on the
network. The faster layout used about 1 GiB more resident RAM within
the same limit. Sampled GPU process memory reached 628 MiB on CUDA
and 716 MiB on SYCL, including runtime overhead.

On an RTX 3070 that was also farming, a two-member `fill` with 10 GiB
of host RAM and the same VRAM limit took **21.47 s/member** to publish
on native CUDA. Each published file matched a CPU reference byte for
byte and passed full proof checks. These short runs show where a change
of layout helps. For sustained throughput on your drives, compare
[time to publish a plot group](#time-to-publish-a-plot-group).

### Two-member groups on the RTX 4090

With a 6.5 GiB host limit, both builds could generate each member in
one pass. These are the times `fill` reported through publication of
one k28 strength-2 group, including assembly.

| Build | Plotting VRAM limit | Time to publish | Seconds per member | Peak process RAM |
|---|---:|---:|---:|---:|
| Native CUDA | 544 MiB | 17.69 s | 8.84 | 4,324 MiB |
| SYCL on NVIDIA | 416 MiB | 19.44 s | 9.72 | 4,402 MiB |

Both jobs used Tiny, four CPU threads and a RAM drive. Sampled GPU
memory reached 668 MiB including the runtime. Both files matched the
CPU reference and passed full proof checks. A larger group or a slower
destination can change the rate.

## December 22 plotting with limited VRAM

### When two passes are faster than one

At a 4 GiB host limit and a 640 MiB plotting VRAM limit, the first
layout split each right band into eight pieces. Each piece required
another scan of the left input. The new planner chose two passes with
whole bands, cutting time per plot by **76%** at these limits.

| Native CUDA layout | Seconds per plot | Peak process RAM | Sampled process VRAM |
|---|---:|---:|---:|
| One pass, eight pieces | 43.73 | 4,027 MiB | 774 MiB |
| Two passes, whole bands | 10.35 | 3,683 MiB | 716 MiB |

Each development build after 0.17.0 wrote one warmup and ten measured
k28 strength-2 plots to RAM on the same shared RTX 4090 under Linux.
The GPU runtime also uses VRAM. These times include writing each file.
For a farm, [measure through group publication](#time-to-publish-a-plot-group).

```bash
xchplot2 bench -d gpu0 -k 28 -s 2 -n 10 --warmup 1 --tier tiny --max-host-ram 4GiB --max-vram 640MiB --no-auto-spill -o . -v
```

An RTX 3070 that was also farming took **79.82 seconds** with the
earlier one-pass layout and **18.11 seconds** with the two-pass
layout and updated writer. Peak process RAM fell from 4,023 to
3,652 MiB. These were single `batch` plots without warmup at the same
limits, with four logical CPUs available. Both files matched the CPU
reference and passed full proof checks over 32 trials.

### When a smaller index avoids splitting a band

At a 4 GiB RAM limit, the planner could keep a whole input band on the
GPU by [indexing key prefixes](../development/gpu-memory.md#one-pass-with-extra-host-ram).
This avoided a second scan of the left input. Both layouts took two
passes per plot.

| RTX 4090 build | Plotting VRAM limit | Split bands | Whole bands with prefix index |
|---|---:|---:|---:|
| Native CUDA | 544 MiB | 11.71 s/plot | 10.20 s/plot |
| SYCL on NVIDIA | 416 MiB | 12.17 s/plot | 11.35 s/plot |

Each cell averages ten k28 strength-2 plots written to RAM after one
warmup. Compare within a row. The builds reserve different VRAM buffers.
In both cases the whole-band sort used more of the available budget.
Sampled process VRAM rose from 628 to 668 MiB including runtime overhead.
Separate plots from each updated build matched the CPU reference and
passed full proof checks.

### With less than 4 GiB of host RAM

If the plotter reports dozens of passes, try raising one limit at a
time. On the 4090, another 128 MiB of plotting VRAM more than halved
the time. At 384 MiB, another 512 MiB of **host RAM** helped even more.

| GPU | RAM limit | Plotting VRAM limit | Passes | Seconds for one plot | Peak process RAM |
|---|---:|---:|---:|---:|---:|
| RTX 4090 | 2.5 GiB | 384 MiB | 64 | 447.33 | 2,490 MiB |
| RTX 4090 | 2.5 GiB | 512 MiB | 24 | 175.27 | 2,456 MiB |
| RTX 4090 | 2.75 GiB | 384 MiB | 12 | 90.84 | 2,737 MiB |
| RTX 4090 | 3 GiB | 384 MiB | 8 | 62.13 | 2,838 MiB |
| RTX 3070 | 3 GiB | 384 MiB | 8 | 142.18 | 2,835 MiB |

These native CUDA development builds wrote one k28 strength-2 plot
to RAM without warmup or group assembly. All five files matched the
CPU reference and passed full proof checks. The 3070 was also farming.
On the 4090 the 384 and 512 MiB plotting limits corresponded to 512
and 646 MiB of sampled process VRAM, including the runtime.

At 2.75 GiB of RAM the earlier build split the output into four equal
ranges and took 121.06 seconds. Allowing a shorter final range saved
four passes and about 30 seconds at the same limits.

### With 1.5 GiB each of RAM and plotting VRAM

The two builds took similar times on the same RTX 4090 even though
the pass counts differed. CUDA cached some input rows on the GPU and
rebuilt individual sections inside one pass. SYCL used six output
ranges with four passes each.

| Build | Passes | Seconds for one plot | Peak process RAM | Sampled process VRAM |
|---|---:|---:|---:|---:|
| Native CUDA | 1 | 79.02 | 1,367 MiB | 1,488 MiB |
| SYCL on NVIDIA | 24 | 82.12 | 1,497 MiB | 1,786 MiB |

Each build wrote one k28 strength-2 plot to RAM without warmup. Both
files matched the CPU reference and passed full proof checks. In a
separate native CUDA comparison, splitting the input cache between RAM
and VRAM took 89.66 seconds, caching whole buffers took 123.93 seconds
and rebuilding the tables by range took 152.06 seconds.

### With 8 GiB of host RAM

A shared RTX 4090 averaged **13.60 s/plot** over ten k28 strength-2
plots after one warmup. The native CUDA development build used an
8 GiB host limit and a 384 MiB plotting VRAM limit. Peak process RAM
was 4,327 MiB and sampled process VRAM reached 512 MiB. Output went
to RAM on Linux. To repeat the test, use a writable output directory.

```bash
xchplot2 bench -d gpu0 -k 28 -s 2 -n 10 --warmup 1 --tier tiny --max-host-ram 8GiB --max-vram 384MiB --no-auto-spill -o .
```

In the single-plot tests below, the planner used spare VRAM to process
[larger pieces of each table](../development/gpu-memory.md#one-pass-with-extra-host-ram).

| GPU and build | Plotting VRAM limit | Before | With larger pieces |
|---|---:|---:|---:|
| RTX 4090, CUDA | 384 MiB | 22.85 s | 11.62 s |
| RTX 4090, CUDA | 320 MiB | 47.12 s | 25.13 s |
| RTX 3070, CUDA | 384 MiB | 47.45 s | 29.33 s |
| RTX 3070, CUDA | 320 MiB | 92.58 s | 49.18 s |
| RTX 4090, SYCL | 256 MiB | 54.89 s | 17.42 s |

Each cell times one k28 strength-2 `batch` plot through publication
to RAM on Linux. Both GPUs were shared. The tests used an 8 GiB host
limit and `--tier tiny --no-auto-spill`. The experimental builds also
merged sorted pieces in parallel. All files matched a CPU reference and
passed full proof checks. These short tests exclude group assembly.

**Leave room for the GPU runtime.** With a 284 MiB plotting limit on the
4090, a native CUDA test took 104.52 seconds and sampled process VRAM
reached 420 MiB. At 292 MiB, the time fell to 56.23 seconds and sampled
usage reached 426 MiB. Both used about 4.3 GiB of process RAM.

The SYCL build used a smaller default buffer on the same GPU. At a
164 MiB limit, it took 76.85 seconds and still reached 426 MiB of
sampled process VRAM. The plotting limit includes the plotter's buffer.
It cannot cap memory the driver and runtime allocate separately.

## Plotting with less than 1 GiB of host RAM

If the GPU has room for most of the tables, the writer can accept the
sorted output in pieces as small as one tile. This reduces the readback
buffer from 130 MiB to 16 MiB. All three GPUs and builds below finished
in **one pass** without disk scratch.

| GPU and build | RAM limit | Plotting VRAM limit | Seconds per plot | Peak process RAM | Sampled process VRAM |
|---|---:|---:|---:|---:|---:|
| RTX 4090, native CUDA | 256 MiB | 4,352 MiB | 2.96 | 214 MiB | 4,302 MiB |
| RTX 4090, SYCL | 352 MiB | 5,120 MiB | 3.52 | 327 MiB | 4,756 MiB |
| RX 6700 XT, SYCL | 416 MiB | 5,120 MiB | 7.48 | 338 MiB | 4,509 MiB |

These are Linux development builds after 0.17.0. Each time averages
ten k28 strength-2 plots after one warmup. It includes writing to a RAM
drive and excludes group assembly. The process figures include the GPU
runtime. Leave separate space for the OS and about 0.94 GiB per file on
the RAM drive. A 256 MiB plotting limit does not mean a computer with
256 MiB of RAM could run this benchmark.

To repeat the native CUDA run, set the same 416 MiB safety margin.
The two SYCL runs used the default margin.

```bash
xchplot2 bench -d gpu0 -k 28 -s 2 -n 10 --warmup 1 --tier tiny --max-host-ram 256MiB --max-vram 4352MiB --vram-margin 416MiB --no-auto-spill -o . -v
```

## December 22 plotting with 1 GiB of RAM

### Fit the same member in two passes

With 1 GiB of host RAM and 3 GiB of plotting VRAM, the RTX 4090 and
RX 6700 XT went from four passes to two. The same change helped the
RTX 4090 with 2 GiB on each side. The worker stores the common bits of
several rows [once per prefix](../development/gpu-memory.md#tiny-replay).
On Radeon it also releases completed GPU work between passes.

| GPU and build | RAM / plotting VRAM | Before (s/plot) | With indexed rows (s/plot) | Peak process RAM | Sampled process VRAM |
|---|---:|---:|---:|---:|---:|
| RTX 4090, native CUDA | 1 / 3 GiB | 8.41 | 4.90 | 919 MiB | 3,046 MiB |
| RTX 4090, SYCL | 1 / 3 GiB | 8.34 | 5.77 | 989 MiB | 3,090 MiB |
| RX 6700 XT, SYCL | 1 / 3 GiB | 23.17 | 12.56 | 931 MiB | 2,932 MiB |
| RTX 4090, native CUDA | 2 / 2 GiB | 8.40 | 5.98 | 1,942 MiB | 2,022 MiB |
| RTX 4090, SYCL | 2 / 2 GiB | 9.03 | 6.77 | 1,974 MiB | 2,068 MiB |

Each comparison used two Linux development builds after 0.17.0 on
the same machine. Each time is the average of ten k28 strength-2 plots
after one warmup. The memory readings are from the newer build and
include the GPU runtime. The RAM drive also held one output file at a
time. These times include writing each file and exclude group assembly.
Other applications were running, so expect some variation.

```bash
xchplot2 bench -d gpu0 -k 28 -s 2 -n 10 --warmup 1 --tier tiny --max-host-ram 1GiB --max-vram 3GiB --no-auto-spill -o . -v
```

### Earlier measurements without indexed rows

If you have 1 GiB of RAM for plotting, a little more VRAM can help.
On a shared RTX 4090, raising the plotting limit from 3 GiB to 3.25 GiB
halved the pass count. Both builds took about half as long per plot.

| Build | Plotting VRAM limit | Passes | Seconds per plot | Peak process RAM | Sampled process VRAM |
|---|---:|---:|---:|---:|---:|
| Native CUDA | 3 GiB | 4 | 9.53 | 959 MiB | 3,182 MiB |
| Native CUDA | 3.25 GiB | 2 | 4.64 | 941 MiB | 3,456 MiB |
| SYCL on NVIDIA | 3 GiB | 4 | 11.61 | 1,009 MiB | 3,246 MiB |
| SYCL on NVIDIA | 3.25 GiB | 2 | 5.98 | 993 MiB | 3,520 MiB |

Each run on Linux wrote ten measured k28 strength-2 plots
to RAM after one warmup. The times include writing each file and exclude
group assembly. The RAM drive needs room for the file in addition to
the host limit. The GPU readings include driver and runtime memory.

At 3 GiB, an earlier development build averaged 15.34 s/plot with
eight passes on CUDA and 15.79 s/plot with two passes on SYCL. The
updated planner picked four passes on both. It saved work by matching
half a plot at a time and sorting each input band in one piece.

At 3.25 GiB, earlier ten-plot runs already used two passes and averaged
5.73 s/plot on CUDA and 6.93 s/plot on SYCL. Other work on the host
varied between runs. To compare the limits on your GPU, run this
command again with `--max-vram 3072MiB`.

```bash
xchplot2 bench -d gpu0 -k 28 -s 2 -n 10 --warmup 1 --tier tiny --max-host-ram 1GiB --max-vram 3328MiB --no-auto-spill -o . -v
```

### Why two passes can take very different amounts of time

At the same 1 GiB RAM and 3.25 GiB VRAM limits, both runs reported
two passes. The earlier build had to regenerate parts of the tables
many times within each pass. The new writer
[merges the last run as it arrives](../development/gpu-memory.md#two-or-four-passes-with-less-host-ram).
That frees enough RAM for the planner to keep more rows on the GPU
and match half the plot in each pass.

| Native CUDA layout | Seconds for one plot | Peak process RAM | Sampled GPU memory |
|---|---:|---:|---:|
| Rebuild tables by range (`tiny-replay-window`) | 125.46 | 876 MiB | 1,934 MiB |
| Merge two runs (`tiny-replay-halves`) | 5.28 | 908 MiB | 3,462 MiB |

These are separate single-plot `batch` runs without warmup on the same
shared GPU. Each file matched the CPU reference byte for byte and
passed `verify --full --trials 100`.

### With less plotting VRAM

At **1 GiB each for RAM and plotting VRAM**, a newer native CUDA build
completed one k28 strength-2 plot in **240.62 s** on the RTX 4090.
It took two passes instead of three. The process peaked at 990 MiB of
RAM and 1,000 MiB of sampled VRAM. With 832 MiB of RAM, 1.5 GiB of
plotting VRAM and a 416 MiB VRAM margin, another plot took **132.20 s**.
Both were single runs without warmup or disk scratch. The times include
writing to a RAM drive. Each file matched the CPU reference and passed
`verify --full --trials 100`.

The earlier runs below used the same 1 GiB host budget throughout.
Raising the VRAM allowance from 1 GiB to 1.5 GiB cut the time for one
plot from **7m 08s to 2m 54s** on that build.

| Plotting VRAM limit | Passes | Seconds per plot | Peak process RAM | Sampled process VRAM |
|---:|---:|---:|---:|---:|
| 768 MiB | 8 | 1,445.59 | 974 MiB | 766 MiB |
| 1 GiB | 3 | 428.15 | 989 MiB | 1,008 MiB |
| 1.25 GiB | 3 | 273.33 | 989 MiB | 1,236 MiB |
| 1.5 GiB | 2 | 174.23 | 874 MiB | 1,480 MiB |
| 2 GiB | 16 | 69.74 | 966 MiB | 2,186 MiB |
| 2.25 GiB | 12 | 31.02 | 962 MiB | 2,428 MiB |
| 2.5 GiB | 8 | 15.47 | 952 MiB | 2,586 MiB |

These Linux development runs used native CUDA on a shared RTX 4090.
Each row times one k28 strength-2 `batch` plot through publication,
without warmup or group assembly. The 768 MiB row used an experimental
build. The other rows used integrated builds. Each file matched
the same CPU reference byte for byte and passed `verify --full --trials 100`.
The RAM drive needed an additional 0.934 GiB for the final file.
The runs used no scratch files or swap. Other builds ran concurrently.
The 1 GiB VRAM run had phase tracing off. In a paired test with the
same limits, reusing rows between adjacent sections reduced the time
from 454.06 to 428.15 seconds. Both processes peaked at 1,008 MiB of
sampled GPU memory. The change in free memory across the entire GPU
also includes other applications.

**Fewer passes can take longer.** At the 2 GiB plotting limit, an
earlier layout used two passes but rebuilt individual inputs many times.
It took 107.20 seconds and used 1,934 MiB of sampled GPU memory. The
16-pass layout used 252 MiB more GPU memory and took 66.66 seconds in
the paired test and 69.74 seconds in the integrated build.
With the limits reversed, 2 GiB of RAM and 1 GiB of plotting
VRAM, caching inputs was faster at 87.15 seconds versus 155.31.

A separate strength-3 plot took **23.66 seconds** at 2.5 GiB of
plotting VRAM. It matched its CPU reference and passed the same full
proof check.

With 1 GiB of RAM and 1.5 GiB of plotting VRAM, the SYCL build took
**191.26 seconds** for the same plot. Peak process RAM was 990 MiB and
sampled process VRAM reached 1,480 MiB. The file matched the CPU
reference and passed the same full proof check.

Compared with the [previous day's tests](#trading-ram-for-vram),
[compressing unfinished ranges](../development/gpu-memory.md#how-smaller-windows-reduce-both-memory-budgets)
halved the number of passes at 768 MiB. The time fell from 46m 53s
to 24m 06s. At 1 GiB of VRAM, compression and row reuse together
reduced the time from 8m 29s to 7m 08s.

## December 21 Tiny replay

Use [Tiny replay](../development/gpu-memory.md#tiny-replay) when the
ordinary GPU layouts won't fit and you want to avoid disk scratch.
For speed, leave extra RAM available to the plotter. The biggest jump
comes when it can keep the packed tables and build them just once.

### With 4 GiB of RAM and 1 GiB of VRAM

On a shared RTX 4090, both Linux development builds chose the packed
layout automatically. Each run measured ten k28 strength-2 plots after
one warmup. Times include writing individual files to a RAM drive.
Group assembly takes additional time.

| Build | Average seconds per plot | Fastest–slowest interval | Peak process RAM | Sampled process VRAM |
|---|---:|---:|---:|---:|
| Native CUDA | 6.78 | 5.64–7.96 s | 4,034 MiB | 980 MiB |
| SYCL | 7.68 | 5.76–8.57 s | 4,081 MiB | 1,046 MiB |

The worker finished writing each plot before starting the next.
Generation averaged 6.26 seconds on CUDA and 7.16 seconds on SYCL.
The writer averaged 0.49 seconds on both builds. These runs
used no swap or disk scratch. The VRAM samples include the runtime,
which can push total usage above the plotting allowance.

To repeat the test, run this in a directory with room for a temporary
plot. Check `pipeline` in the JSON report for `tiny-replay-packed`.

```bash
xchplot2 bench -d gpu0 -k 28 -s 2 -n 10 --warmup 1 --max-host-ram 4GiB --max-vram 1GiB --no-auto-spill -o . -v --json
```

### Trading RAM for VRAM

These Linux development runs after 0.17.0 used one shared RTX 4090
with native CUDA. Each row times a single k28 strength-2 `batch` plot
through file publication, without warmup or group assembly. Each file
matched the same CPU reference byte for byte and passed
`verify --full --trials 100`.

| Host limit | VRAM limit | Seconds per plot | Peak process RAM | Sampled process VRAM |
|---:|---:|---:|---:|---:|
| 1 GiB | 768 MiB | 2,813.44 | 926 MiB | 758 MiB |
| 1 GiB | 1 GiB | 508.95 | 897 MiB | 992 MiB |
| 1 GiB | 4 GiB | 5.41 | 942 MiB | 4,072 MiB |
| 2 GiB | 1 GiB | 81.76 | 1,835 MiB | 1,090 MiB |
| 2 GiB | 2 GiB | 9.97 | 1,887 MiB | 2,026 MiB |
| 3 GiB | 1 GiB | 15.07 | 2,932 MiB | 980 MiB |
| 4 GiB | 512 MiB | 17.75 | 3,195 MiB | 628 MiB |
| 4 GiB | 768 MiB | 8.32 | 4,034 MiB | 892 MiB |
| 4 GiB | 1 GiB | 6.12 | 4,029 MiB | 980 MiB |
| 4.5 GiB | 512 MiB | 9.73 | 4,291 MiB | 628 MiB |
| 8 GiB | 320 MiB | 43.64 | 4,356 MiB | 446 MiB |
| 8 GiB | 384 MiB | 22.02 | 4,329 MiB | 492 MiB |
| 8 GiB | 512 MiB | 8.46 | 4,293 MiB | 628 MiB |

The limits are the arguments to [`--max-host-ram` and `--max-vram`](../hardware.md#use-host-ram-and-disk-spill).
These runs used `--no-auto-spill` and no swap. With the limits shown,
automatic tier selection chose Tiny for the 1 GiB / 4 GiB, 4 GiB / 1 GiB
and 4.5 GiB / 512 MiB rows. The other runs requested `--tier tiny`.
The RAM drive needed another 0.934 GiB for the finished file.
Process RAM is the resident high-water mark rounded up.
The `nvidia-smi` samples include CUDA
context memory, which can exceed the plotter's safety margin. For
example, the 320 MiB setting used 446 MiB in the process. A physical
card also needs room for the display and other applications.

**When RAM is scarce**, try leaving the VRAM limit off. With only
1 GiB of RAM for plotting, raising the VRAM allowance from 1 GiB
to 4 GiB let the GPU build the tables once. The 1 GiB and 2 GiB RAM
tests with a 1 GiB VRAM limit overlapped local builds.

**When VRAM is scarce**, check whether extra RAM can save repeated
work. At a 512 MiB VRAM limit, 4 GiB of RAM required four passes.
With `--max-host-ram 4608M`, automatic selection switched to a single
pass and cut the time from 17.75 to 9.73 seconds. The 8 GiB run used
the same layout and almost the same amount of RAM.

At 1 GiB of RAM and 768 MiB of VRAM the plot took almost 47 minutes.
The GPU monitor saw free memory change by 868 MiB across all processes.

### SYCL with a small VRAM allowance

With the same 384 MiB limit and 8 GiB of RAM, SYCL finished in
14.54 seconds and native CUDA in 22.02. SYCL used 144 MiB more
process VRAM. If you're choosing between builds, check both the time
and the memory your card actually has available.

| Host limit | VRAM limit | Seconds per plot | Peak process RAM | Sampled process VRAM |
|---:|---:|---:|---:|---:|
| 4 GiB | 1 GiB | 8.59 | 4,080 MiB | 1,046 MiB |
| 8 GiB | 288 MiB | 24.69 | 4,400 MiB | 548 MiB |
| 8 GiB | 384 MiB | 14.54 | 4,396 MiB | 636 MiB |

These single plots matched the same strength-2 CPU file and passed full
proof verification. All of these tests used a 24 GiB card. They don't
establish a minimum card size.

### Higher strengths on native CUDA

These single-plot checks used the same method. Each file matched
the CPU reference for its strength and passed full proof verification.

| Strength | Host limit | VRAM limit | Seconds per plot |
|---:|---:|---:|---:|
| 3 | 4 GiB | 1 GiB | 7.79 |
| 3 | 8 GiB | 384 MiB | 27.74 |
| 3 | 8 GiB | 512 MiB | 10.73 |
| 6 | 8 GiB | 512 MiB | 39.33 |

### With 1 GiB each for RAM and VRAM

In this earlier comparison, halving both budgets made the same plot
take **44 times as long** on native CUDA. Almost all that time went
into rebuilding and matching rows.

Each row is a separate Linux development run on an RTX 4090. `batch`
timed one k28 strength-2 member through publication, with no warmup,
disk scratch or swap. All three files matched the CPU reference byte
for byte and passed full-proof verification over 100 challenges each.

| Build | Budget per memory type | Seconds per plot | Peak process RAM | Sampled peak VRAM |
|---|---:|---:|---:|---:|
| Native CUDA | 1 GiB | 599.44 | 895 MiB | 992 MiB |
| SYCL | 1 GiB | 672.05 | 1,007 MiB | 992 MiB |
| Native CUDA | 2 GiB | 13.49 | 1,887 MiB | 2,026 MiB |

A separate **strength-3** run with 1 GiB each took **799.54 seconds**
on native CUDA at 895 MiB RAM and 992 MiB VRAM. It also matched its
CPU reference and passed the same proof check.

RAM is the process’s resident high-water mark rounded up to whole MiB.
VRAM is the highest per-process sample from `nvidia-smi`. The SYCL
strength-2 and CUDA strength-3 runs also reported larger changes in
free memory across the shared GPU. The finished file occupied another
0.934 GiB on the RAM drive. These measurements establish a plotting
budget on this machine. A physical 1 GiB card still needs space for
its driver and display.

In a separate native CUDA `bench` run at strength 2, the first pass
took **504.55 s/plot** with 1 GiB each. The additional `--compute-only`
pass brought the total to 1,007.94 seconds for two plots in one process.
Peak memory across both passes was 898 MiB RAM and 992 MiB VRAM.
Both passes wrote to RAM. Use the fixed-input `batch` runs above to
compare files.

[Try one plot](../hardware.md#use-host-ram-and-disk-spill) ·
[Repeat the file comparison](../development/ci.md#reproduce-a-1-gib-gpu-plot)

### With 2 GiB each for RAM and VRAM

These Linux development builds selected Tiny replay automatically.
Each run timed ten k28 strength-2 plots, including compression and
publication. One GPU worker wrote a separate file per plot. The runs
used no disk scratch or swap.

| GPU | Build | Seconds per plot | Peak process RAM | Sampled peak VRAM |
|---|---|---:|---:|---:|
| RTX 4090 | Native CUDA | 11.50 | 1,928 MiB | 2,026 MiB |
| RTX 4090 | SYCL | 13.20 | 2,005 MiB | 2,026 MiB |
| RTX 3070 | Native CUDA | 25.84 | 1,927 MiB | 1,794 MiB |
| RTX 3070 | SYCL | 30.70 | 1,987 MiB | 1,794 MiB |
| RX 6700 XT | SYCL | 22.97 | 1,968 MiB | 1,937 MiB |
| Arc B580 | SYCL | 30.96 | 1,717 MiB | 1,994 MiB |

To repeat a run, choose a writable output directory. The benchmarks
used RAM-backed storage, which needed another 0.934 GiB of system RAM
outside the plotting process. `bench` removes each file before the next plot.

```bash
xchplot2 bench -d gpu0 -k 28 -s 2 -n 10 --warmup 0 --max-host-ram 2GiB --max-vram 2GiB --no-auto-spill --phase-timing on -o . -v
```

RAM is peak resident memory. VRAM is the peak sampled for the plotting
process using `nvidia-smi` on NVIDIA and Linux DRM counters on AMD and
Intel. Other applications can affect timings and the device-wide readings
used by `--check-vram on`. A physical 2 GiB card may have less usable
memory than these tests allowed. [Try one plot](../hardware.md#use-host-ram-and-disk-spill).

**If host RAM is scarce, leave the GPU some room.** In two separate
single-plot checks on the RX 6700 XT, a 1,792 MiB VRAM limit took
2,078 MiB of process RAM. Raising the VRAM limit to 3,072 MiB let
the planner keep more rows on the GPU and reduced peak process RAM
to 1,464 MiB. Both runs used the same 2 GiB host workspace budget.

### What extra host RAM buys on an RTX 4090

In this comparison, reducing the host budget from 6 GiB to 2 GiB
cut peak process RAM by about **70%**. Repeating part of the GPU
work took about **four times as long** as ordinary Tiny.

| Build on Linux | Layout | Host budget | Seconds per plot | Peak process RAM | Sampled peak VRAM |
|---|---|---:|---:|---:|---:|
| Native CUDA | Tiny | 6 GiB | 3.05 | 6,562 MiB | 2,184 MiB |
| Native CUDA | Tiny replay | 2 GiB | 11.58 | 1,925 MiB | 2,026 MiB |
| SYCL | Tiny | 6 GiB | 3.20 | 6,601 MiB | 2,216 MiB |
| SYCL | Tiny replay | 2 GiB | 13.36 | 2,002 MiB | 2,026 MiB |

Each row covers ten k28 strength-2 plots on a shared RTX 4090 with
one GPU worker, a 2 GiB VRAM budget, one output slot and no warmup.
The 6 GiB runs requested `--tier tiny`. These earlier runs used the
same timing and memory measurements as the four-card comparison.

The budgets guide workspace allocation. Process memory includes
runtime overhead, which took ordinary Tiny over both budgets in
this comparison.

## December 20 Arc and Radeon

Use **Auto** when plotting speed matters most. It selected Pool on
both cards. On the Arc B580, Minimal at 4,140 MiB finished faster than
Compact at 5,700 MiB. Tiny completed ten plots even with a 1,800 MiB
VRAM limit.

| Tier | VRAM limit | Arc B580, s/plot | RX 6700 XT, s/plot |
|---|---:|---:|---:|
| Auto (Pool) | Automatic | 4.388 | 3.779 |
| Plain | Automatic | 4.617 | 4.081 |
| Compact | 5,700 MiB | 7.464 | 4.195 |
| Minimal | 4,140 MiB | 6.905 | 4.348 |
| Tiny | 1,800 MiB | 8.757 | 4.675 |
| Pinned | Automatic | 8.592 | 4.552 |

Each row shows one ten-plot mean after one warmup on a Linux SYCL
development build after 0.17.0. Tests used k28, strength 2, an 8 GiB
host RAM limit and one output slot. CPU plotting and disk spill were
off. Times include CPU compression and publication to RAM. VRAM limits
are plotting budgets. The driver and desktop need additional space.

The Arc completed Tiny and Pinned with the [fixed transfer window](../development/gpu-memory.md#minimal-tiny-and-pinned)
introduced after [the 0.17.0 test](#december-17-intel-arc-b580).
With automatic VRAM budgeting, Tiny averaged 8.586 s/plot on the Arc.
The Radeon results cover the RX 6700 XT. The [RX 6800 XT reset](https://github.com/Jsewill/xchplot2/issues/57)
remains under investigation.

In a separate Arc comparison, preparing the next transfer while the
GPU processed the current one saved about **1%**. Minimal at 4,140 MiB
went from 7.00 to 6.91 s/plot. With automatic VRAM budgets, Tiny went
from 8.69 to 8.58 and Pinned from 8.69 to 8.60 s/plot. Each build ran
ten measured plots per tier. Both already included the Arc reset fix.

### Two members in one group

These times include group assembly and publication to RAM. Each cell
shows **seconds per member**, averaged over two groups of two k28
strength-2 members. Double the time for one complete group.

| GPU and host CPU | GPU Auto | GPU Minimal | CPU only |
|---|---:|---:|---:|
| Arc B580 and Ryzen 5 7500X3D | 5.65 | 8.77 | 18.24 |
| RX 6700 XT and Ryzen 9 5950X | 5.09 | 5.92 | 20.01 |

Each machine ran the three configurations in both orders after an
initial group per configuration. Each batch used four CPU threads,
compact member storage, an 8 GiB host RAM limit and automatic VRAM
budgeting. Each initial group passed CPU proof verification. Every
repeat matched the same reference file byte for byte. For these small
groups, startup takes a larger share of the time than in a long fill.

## December 17 k28 plotting with less memory

**For a shared GPU**, leave `--tier auto` on and set
[`--max-vram`](../hardware.md#memory-requirements) if you need to reserve
memory for other applications. Under the tight limits below, Compact,
Minimal and Tiny took **17–39% less time per member**. With
enough VRAM for Pool, the RTX 4090 took about one second per member
on both builds.

The first three tables show **seconds per published member before → after**.
The earlier build already included the [December 16 packed matcher](#december-16-packed-k28-matching).
Each pair ran twice in opposite order on Linux at k28, strength 2.
Each `bench` average covers ten measured plots, five after one warmup in
each run. One GPU generated the members with CPU plotting off and one
output slot. Times include compression and writing a separate file for
each member to RAM, with disk spill disabled.
[How to compare two runs](../verify-and-bench.md#compare-two-runs)

### Tight VRAM and host RAM limits

| GPU | Backend | Compact | Minimal | Tiny |
|---|---|---:|---:|---:|
| RTX 4090 | Native CUDA | 1.89 → 1.41 | 2.56 → 1.82 | 3.36 → 2.44 |
| RTX 4090 | SYCL | 1.95 → 1.45 | 2.81 → 1.84 | 3.31 → 2.48 |
| RTX 3070 | Native CUDA | 4.80 → 3.81 | 5.61 → 4.21 | 6.47 → 4.91 |
| RTX 3070 | SYCL | 5.07 → 3.91 | 7.03 → 4.27 | 7.26 → 4.99 |
| RX 6700 XT | SYCL | 5.05 → 4.20 | 6.14 → 4.45 | 6.73 → 5.30 |

Host RAM limits were 4 GiB for Compact, 6 GiB for Minimal and 8 GiB for
Tiny. The respective VRAM limits were 4,690, 3,175 and 1,100 MiB on SYCL
and 4,850, 3,300 and 1,200 MiB on native CUDA. They include each backend's
default VRAM buffer.

On the RTX 3070 with native CUDA, Compact spent 1.01 seconds per
member waiting for the writer to release its buffer. The GPU can now
start the next member while the writer finishes. The measured wait
fell below 1 ms. This matters most when only one output buffer fits.

### More room for staging

| GPU | Backend | Compact at 5,700 MiB | Minimal at 4,140 MiB | Tiny at 1,800 MiB |
|---|---|---:|---:|---:|
| RTX 4090 | Native CUDA | 2.09 → 1.37 | 2.81 → 1.56 | 3.50 → 2.02 |
| RTX 4090 | SYCL | 2.11 → 1.42 | 2.64 → 1.61 | 3.58 → 2.02 |
| RTX 3070 | Native CUDA | 4.59 → 3.81 | 5.48 → 3.88 | 6.77 → 4.32 |
| RTX 3070 | SYCL | 4.67 → 3.90 | 5.37 → 4.04 | 6.82 → 4.38 |
| RX 6700 XT | SYCL | 5.06 → 4.20 | 5.70 → 4.32 | 8.15 → 4.66 |

These runs left host RAM on automatic. Each column forces a specific
tier to measure its change at the same VRAM limit. At 5,700 MiB an
automatic job can also choose Pool.

### Automatic tier selection

Every run below selected Pool. The first comparison limited VRAM to
5,480 MiB on SYCL and 5,600 MiB on native CUDA. The second let xchplot2
use available VRAM. Host RAM was automatic in both.

| GPU | Backend | VRAM limited | No VRAM limit |
|---|---|---:|---:|
| RTX 4090 | Native CUDA | 1.11 → 1.11 | 1.023 → 1.026 |
| RTX 4090 | SYCL | 1.18 → 1.17 | 0.994 → 0.996 |
| RTX 3070 | Native CUDA | 3.50 → 3.50 | 3.396 → 3.401 |
| RTX 3070 | SYCL | 3.81 → 3.63 | 3.463 → 3.465 |
| RX 6700 XT | SYCL | 4.27 → 4.23 | 3.761 → 3.764 |

### Time to publish a plot group

These `batch` runs include generating every member, assembling one
`.gplot` file and publishing it to RAM. Compare the two builds within
a row. The machines ran different group sizes. Each time averages two
complete jobs, with the order reversed on the second pair.

| GPU | Backend | Members | Host limit | Seconds per group | Seconds per member |
|---|---|---:|---:|---:|---:|
| RTX 4090 | Native CUDA | 2 | 10 GiB | 9.45 → 5.04 | 4.72 → 2.52 |
| RX 6700 XT | SYCL | 4 | 12 GiB | 29.46 → 24.48 | 7.37 → 6.12 |
| RTX 3070 | SYCL | 10 | 17 GiB | 68.55 → 50.47 | 6.86 → 5.05 |

All three used Minimal, a 4,140 MiB VRAM limit and compact member
storage. The first two jobs allowed up to two members per batch.
The ten-member job left batching on automatic.

- The RTX 4090 fit two members in RAM together, up from one. The RTX
  3070 fit all ten, up from nine. Both avoided a second assembly pass.
- The Radeon processed two members at a time on both builds. Its peak
  process memory fell from 7.67 to 6.10 GiB.

The files matched byte for byte within each row and passed CPU proof
checks. Disk and network destinations also depend on their write speeds.

### Minimum tested VRAM budgets

These separate runs used the updated build, one excluded warmup and
five measured plots. Times are seconds per published member.

| GPU | Backend | Tiny | Minimal | Pinned |
|---|---|---:|---:|---:|
| RTX 4090 | Native CUDA | 2.96 | 2.19 | — |
| RTX 4090 | SYCL | 3.01 | 2.20 | 3.01 |
| RTX 3070 | Native CUDA | 5.25 | 4.56 | — |
| RTX 3070 | SYCL | 5.33 | 4.61 | 5.34 |
| RX 6700 XT | SYCL | 5.59 | 4.87 | 5.59 |

The VRAM limits were 588 MiB for Tiny and Pinned and 2,668 MiB for
Minimal on SYCL. Native CUDA used 716 MiB for Tiny and 2,796 MiB for
Minimal. The host limits were 8 GiB for Tiny and Pinned and 5 GiB for
Minimal.

### Trading VRAM for host RAM

When RAM is scarce, Tiny and Pinned can move metadata to the GPU.
These columns use **different** VRAM limits. Each averages
five measured Tiny plots after one warmup.

| GPU | Backend | 4,576 MiB host limit | 3,601 MiB host limit |
|---|---|---:|---:|
| RTX 4090 | Native CUDA | 2.69 | 2.23 |
| RTX 4090 | SYCL | 2.75 | 2.28 |
| RTX 3070 | Native CUDA | 5.06 | 4.61 |
| RTX 3070 | SYCL | 5.20 | 4.76 |
| RX 6700 XT | SYCL | 5.42 | 5.01 |

For the smaller host budget we gave the GPU another 975 MiB. The VRAM
limit went from 2,148 to 3,123 MiB on SYCL and from 2,276 to 3,251 MiB
on native CUDA. A separate group worker test needed a host reservation
of 3,573 MiB when it moved 31 metadata pages to the GPU. With the
standard Tiny layout it needed 6,628 MiB. Both layouts let the group
assembler read the output table directly.

These are software limits tested on larger cards. Allow extra space for
the driver, runtime and display. The host budget guides admission. Total
process memory can be higher. We excluded the Arc B580 from these
capped comparisons because the baseline encountered GPU resets. See the
[GPU memory guide](../development/gpu-memory.md) for the layout choices.

## December 17 Intel Arc B580

Use `--tier auto` when the card is free. It chose Pool and averaged
**4.414 seconds per plot** across two runs (4.416 and 4.412). Among the
lower-memory tiers that completed, Minimal was faster than Compact and
used slightly less VRAM.

| Tier | Seconds per plot | Sampled VRAM increase (MiB) | Output slots | Measured plots |
|---|---:|---:|---:|---:|
| Auto (Pool) | 4.414 | 8,422 | 3 | 20 |
| Plain | 4.640 | 8,450 | 3 | 10 |
| Compact | 7.478 | 4,518 | 2 | 10 |
| Minimal | 6.104 | 4,424 | 1 | 10 |

The 0.17.0 Linux SYCL release used one 12 GiB Arc B580 with Level Zero,
k28, strength 2 and no VRAM limit. Each run excluded one warmup and timed
ten single-member files through compression and publication to RAM.
CPU plotting and disk spill were off. We set one output slot for Minimal
and Tiny and let the plotter choose for the other tiers. The VRAM column
shows the largest sampled drop in driver-reported free memory.

Tiny completed its warmup. During matching on the first measured plot,
the Linux `xe` driver reported a job timeout and reset the compute
engine. The sweep stopped before Pinned.
Neither tier has a timing from this run. See
[Intel Arc troubleshooting](../troubleshooting.md#troubleshoot-a-gpu).

**Tiny follow-up on a development build.** After 0.17.0, the packed
matcher began using a [fixed transfer window](../development/gpu-memory.md#minimal-tiny-and-pinned)
on discrete Level Zero GPUs. Two consecutive k28 strength 2 plots
matched the CPU references byte for byte. The batch took 26.37 seconds
including startup and publication to RAM. The second member spent 8.77
seconds in the GPU producer. The driver reported a peak increase of
2,351 MiB of VRAM. This was a correctness check with an 8 GiB host RAM
limit. It is separate from the ten-plot benchmarks above.

## December 16 packed k28 matching

A smaller working set let automatic selection use Pool where the previous
build used Compact. At the same VRAM limit, time per published member
fell by **13–24%** in the ten-plot comparisons.

| GPU | Backend | VRAM limit | Compact before (s/member) | Pool after (s/member) |
|---|---|---:|---:|---:|
| RTX 3070 | Native CUDA | 5,580 MiB | 4.59 | 3.50 |
| RTX 3070 | SYCL | 5,480 MiB | 4.65 | 3.80 |
| RX 6700 XT | SYCL | 5,480 MiB | 7.27 | 6.30 |
| Arc B580 | SYCL | 5,480 MiB | 6.52 | 5.00 |

Each Linux comparison used `bench` at k28 strength 2 with one GPU,
CPU plotting off, one output slot, RAM-backed output and no disk spill.
The baseline already included the [earlier Minimal changes](#december-16-limited-vram).
Each build ran twice in opposite order. Each run excluded one warmup
and measured five single-member plots. Times include compression and
publication. Multi-member groups also need assembly time.

### Tighter memory limits

These shorter comparisons measured three members per run, six per build,
using the same method. Each cell shows seconds per member before → after.
The limits differ between backends because native CUDA reserves a larger
default VRAM buffer.

| GPU | Backend | Limit | Minimal → Compact | Limit | Tiny → Minimal |
|---|---|---:|---:|---:|---:|
| RTX 3070 | Native CUDA | 4,850 MiB | 5.45 → 3.84 | 3,300 MiB | 6.74 → 4.58 |
| RTX 3070 | SYCL | 4,690 MiB | 5.35 → 4.10 | 3,175 MiB | 6.80 → 6.03 |
| RX 6700 XT | SYCL | 4,690 MiB | 8.43 → 6.84 | 3,175 MiB | 11.43 → 9.27 |
| Arc B580 | SYCL | 4,690 MiB | 7.64 → 7.38 | 3,175 MiB | Insufficient RAM → 7.37 |

On the Arc host at 3,175 MiB, the earlier Tiny path needed 10,852 MiB
of host RAM and could not start. Both new Minimal runs finished.
These are software limits on 8 and 12 GiB cards. They show what happens
when memory constrains the tier choice. Smaller cards can have different
bandwidth and compute performance. See the [uncapped results](../../BENCHMARKS.md)
when the regular Pool already fits.

### Memory during a single-member batch

Each number below is a sampled drop in driver-reported free VRAM in MiB
for a fixed k28 strength-2 member. The host limits for Compact, Minimal
and Tiny were 4, 6 and 8 GiB respectively. Each used one shared writer
slot. The Radeon also completed those cases, but its runtime lacked a
verified dedicated-memory counter.

| GPU | Backend | Pool | Compact | Minimal | Tiny |
|---|---|---:|---:|---:|---:|
| RTX 3070 | Native CUDA | 5,276 | 4,530 | 3,006 | 930 |
| RTX 3070 | SYCL | 5,278 | 4,532 | 3,008 | 932 |
| Arc B580 | SYCL | 5,285 | 4,538 | 3,034 | 954 |

The driver includes allocation overhead. Use the
[required free VRAM](../hardware.md#memory-requirements) with its safety
buffer when setting a limit. The operating system did not report all
driver-managed host allocations as locked or resident memory, so process
RSS alone cannot establish a safe host limit.

## December 16 limited VRAM

These Linux runs compare automatic tier selection before and after
reducing the working set of Minimal. Each GPU had more than 4 GiB.
A 3,706 MiB plotting limit simulates the memory left on a 4 GiB card
after a 390 MiB driver allocation. Physical 4 GiB cards can have
different clocks, memory bandwidth and driver overhead.

| GPU | Build | Measured plots per build | Before (s/plot) | After (s/plot) |
|---|---|---:|---:|---:|
| RTX 4090 | SYCL | 4 | 4.14 | 2.86 |
| RTX 3070 | Native CUDA | 10 | 6.77 | 5.48 |
| RX 6700 XT | SYCL | 4 | 11.39 | 8.31 |
| Arc B580 | SYCL | 3 | Insufficient host RAM | 7.83 |

Each run used `bench` at k28 strength 2, one warm-up, one output slot,
RAM-backed output and no spill. The RTX 3070 ran two sets of five
in opposite order. The earlier build selected Tiny. The updated build
selected Minimal. On the Arc, the earlier build required 10,852 MiB
of host RAM for Tiny. The new Minimal layout needed 8,772 MiB and fit.
These are single-member plots. Large groups also need assembly time.

The largest gains came from selecting a faster tier. At a higher limit
where both builds already used Minimal, the RTX 3070 went from 5.61 to
5.47 s/plot over five plots each at 3,900 MiB. At 4,100 MiB the RTX 4090
running SYCL went from 2.99 to 3.07 s/plot in one four-plot comparison
and from 2.89 to 2.88 in another. The Radeon went from 8.35 to 8.30 in
the second comparison. The same-tier runs show no consistent SYCL
speedup. The main benefit there is lower memory use.

All four GPUs matched the CPU reference files at strengths 2 and 3.
The Radeon and RTX 3070 also produced the same two-member group.
The published test files passed full proof checks.

[How GPU memory is reused](../development/gpu-memory.md) ·
[Free memory by tier](../hardware.md#memory-requirements)

## December 15 grouped plotting

For a grouped job, divide the time through the last publication by the
number of new members. This includes assembly and writing. A group of
five members produces one file.

These Linux development builds ran the same k28 strength-2 `batch` jobs
before and after the changes to GPU transfers, recovery hashing and group
assembly. Each row covers ten members per build. Lower is faster.

| GPU | Build | Groups × members | Before (s/member) | After (s/member) |
|---|---|---:|---:|---:|
| RTX 4090 | SYCL | 5 × 2 | 2.71 | 1.80 |
| RTX 4090 | Native CUDA | 5 × 2 | 2.81 | 1.82 |
| RTX 3070 | SYCL | 2 × 5 | 14.08 | 8.28 |
| RX 6700 XT | SYCL | 2 × 5 | 5.04 | 4.62 |
| Arc B580 | SYCL | 2 × 5 | 6.40 | 6.04 |

Each run used one local GPU with `--tier auto`, compact member storage,
phase timing and a RAM filesystem. Kernels were warm. CPU plotting,
remote workers and disk spill were off. The files matched byte for byte
within each comparison. The Arc repeated the same five-member job in
two processes to fit the RAM filesystem. The other GPUs wrote all ten
members in one process.

Both NVIDIA GPUs shared resources with a running farm. The RTX 4090
used 6 GiB of host RAM and 12 workers as limits. The RTX 3070 used
26 GiB and 12 workers with a 384 MiB VRAM margin. The Radeon used
14 GiB and 16 workers, and the Arc used 6 GiB and 10 workers. The Arc
was idle before the comparison. Background load and group sizes differed.
Compare builds within a row.

On the RTX 4090, SYCL generation took 12.04 seconds before and 12.03
seconds after. Time through publication fell from 27.08 to 17.97 seconds.
The GPU could start the next group while the writer assembled the
previous one. This is why a generation-only benchmark can miss the gain.

### Multi-group fill

With three groups of three members, `fill` improved from 14.55 to
8.50 s/member on the RTX 3070 and from 5.55 to 4.79 s/member on the
Radeon. These were separate fills with fresh identities and the same
RAM destination limit. Including the final capacity check, total
command time fell from 147 to 86 seconds and from 56 to 48 seconds,
respectively. A physical drive can add substantial write and flush time.

## December 13 RTX 4090 tier comparison

Automatic selection chose Pool. The table shows one SYCL GPU worker
on an RTX 4090 with 24 GiB of VRAM and a Core Ultra 7 270K Plus. Each
Linux run wrote ten k28 strength-2 single-member plots to RAM after one
excluded warmup. The host RAM limit was 14 GiB. CPU plotting and disk
spill were off. The desktop shared the GPU during these runs.

| Tier | Mean (s/plot) | Shortest–longest interval (s) |
|---|---:|---:|
| Pool (auto) | 1.000 | 0.972–1.041 |
| Plain | 1.206 | 1.181–1.224 |
| Compact | 1.452 | 1.410–1.468 |
| Minimal | 2.699 | 2.630–2.936 |
| Tiny | 3.671 | 3.599–3.705 |
| Pinned | 3.659 | 3.610–3.682 |

A later ten-plot Tiny run averaged **3.643 s/plot** (3.511–3.675 s). The driver
reported a peak increase of 1,148 MiB against a 1,292 MiB allowance. One
repeat with other GPU clients starting exceeded the strict memory check.
That check measures the change across the whole GPU. For a reproducible
comparison, keep other GPU workloads steady throughout the run.

In earlier ten-plot runs on this machine, Tiny averaged **3.903 s/plot**
and Pinned **3.880**. The updated pipeline overlaps transfers in opposite
directions and can give the host sort more threads within the worker's CPU
allowance. These times measure steady output. A farm fill also
has to assemble each group and publish it on the destination drive.

## December 13 SYCL tier comparison

**Auto chose the fastest tier on all three GPUs.** If you need to leave
VRAM free for another application, use `--max-vram` and let the plotter
select the tier. Lower tiers can use more host RAM.

The table shows **seconds per completed plot, earlier build → updated
build**. Each Linux run published ten k28 strength-2 single-member plots
to tmpfs after one excluded warmup. CPU plotting was off. Each worker
could use up to 24 GiB of host RAM, subject to available memory.

| Tier | RTX 3070, 8 GiB | RX 6700 XT, 12 GiB | Arc B580, 12 GiB |
|---|---:|---:|---:|
| Pool (auto) | 3.559 → 3.482 | 7.044 → 3.769 | 4.527 → 4.419 |
| Plain | 4.012 → 3.946 | 7.374 → 4.117 | 4.701 → 4.628 |
| Compact | 4.764 → 4.200 | 8.189 → 4.452 | 6.086 → 5.351 |
| Minimal | 8.760 → 5.537 | 12.111 → 5.756 | 8.481 → 7.439 |
| Tiny | 14.449 → 7.067 | 13.370 → 8.201 | 11.442 → 10.100 |
| Pinned | 13.602 → 7.059 | 13.527 → 8.192 | 11.453 → 10.077 |

- **RTX 3070**. The largest reduction was on Tiny, which took
  about half as long. Compact used 6,328 MiB of VRAM at peak and Minimal
  used 3,982 MiB, measured by the drop in driver-reported free memory.
- **RX 6700 XT**. Processing hashes in pairs and writing adjacent sorted
  rows together helped every tier. The earlier Pool run shown here was
  a repeat. The first run averaged 8.387 s/plot.
- **Arc B580**. The [earlier runs](#arc-b580-after-the-matching-and-merge-changes)
  used NVMe scratch on the three smallest tiers. These tiers now fit in
  RAM on the same machine with one output slot and a modeled 10.60 GiB
  host memory peak. Tiny and Pinned shared the output buffer with the
  first table after matching finished.

The updated Arc Minimal result is a repeat with a populated kernel cache.
The first ten averaged **10.173 s/plot** and ranged from 7.377 to 26.731 s.
The runtime reported new kernel compilation. The repeat ranged from 7.378
to 7.545 s. For short jobs, allow time for compilation even after warmup.

Two later Arc Tiny runs that compiled new kernels averaged 11.658 and
10.940 s/plot. Rerunning the latter build with the kernels cached took
10.074 s/plot (10.023–10.167 s).

### Compact group publication

With [generation overlap](../construction.md), the GPU can start the
next member while a CPU worker hashes the previous one for recovery.
These times include assembling and publishing the group to RAM.

| GPU | Members | Sequential (s/group) | Overlapped (s/group) | Overlapped (s/member) |
|---|---:|---:|---:|---:|
| RX 6700 XT | 4 | 27.14 | 23.96 | 5.99 |
| Arc B580 | 2 | 15.51 | 14.39 | 7.20 |

Each pair used the same k28 strength-2 group with `batch`, the Compact
tier, compact member storage and phase timing enabled. The table shows
one repeat per setting with cached kernels. On the first pass, which
included compilation, the Radeon went from 27.26 to 26.83 seconds and
the Arc from 15.49 to 16.21 seconds. The output files matched in each
pair.

### What limits throughput on Pool?

The hash calculation alone would take about **2.5–2.7 seconds** per
k28 strength-2 plot at the best sustained rates measured below. Matching
also needs to find candidates, sort them and transfer the results. A
faster destination cannot remove these costs.

| GPU | Hashes/s (billions) | Hashing alone (s) | Sequential VRAM traffic (GB/s) | GPU to host (GB/s) |
|---|---:|---:|---:|---:|
| RTX 3070 | 2.71 | 2.47 | 407 | 24.6 |
| RX 6700 XT | 2.52 | 2.67 | 328 | 28.6 |
| Arc B580 | 2.51 | 2.68 | 396 | 11.3 |

Hashing, memory traffic and transfers were timed separately. For hashing, the
fastest tested kernel on each GPU processed 2²⁵ inputs per run. The
median of six runs after two warmups, multiplied by 200, estimates the
time for [about 25 × 2²⁸ hashes](#arc-b580-after-the-matching-and-merge-changes).
Actual candidate counts vary. These rates describe the tested kernels
and hardware, so they do not establish a theoretical speed limit.

## Arc B580 after the matching and merge changes

In the earlier December 13 runs on the 12 GiB Arc B580, `--tier auto` chose Pool
and averaged **4.527 s/plot**, about **795 plots per hour**. On the same
host, the preceding build averaged 4.701 s/plot. Batching more independent
hashes and keeping partial matches for the next batch increased throughput
by **3.8%**.

**Minimal** averaged **8.481 s/plot** and used less than 4 GiB of VRAM.
This build sorted the initial table and match indices on the GPU and kept the
sorted X-bits there. Scratch traffic fell from 4 to 2 GiB per plot.
Compared with the earlier 11.628-second repeat, each plot took **27% less
time**.

### December 14 fragment sort

On the Arc B580, sorting the 56-bit fragments of a k28 plot takes eight
passes with seven bits per pass. The six-bit path takes ten. The wider
path reuses the idle output buffer for temporary counts. It needs 1,024
work-items and 116 KiB of local memory per group, with no increase in the
plotter’s VRAM reservation.

Sorting **2²⁸ synthetic fragments** on the B580 took **16.4% less time**
with both changes. Reading the result from either buffer skips a final
2 GiB copy. Two fewer passes saved another 26.8 ms.

| Sort | Result buffer | Median time |
|---|---|---:|
| Six bits per pass | Fixed | 228.548 ms |
| Six bits per pass | Either | 217.802 ms |
| Seven bits per pass | Either | **191.029 ms** |

Each of nine rounds ran all three configurations on the same input
in rotating order after one excluded warmup. The seven-bit sort won
every round. Each output value was checked against its expected rank
and payload on the CPU. Timings cover the sort on data already on the
GPU. They exclude transfers, the rest of plot generation and publication.

Some workers already reserve a separate buffer so they can start the next
member while sending the last one. The final pass can write directly to
that buffer. In a separate B580 test with **2²⁷ synthetic fragments**,
this took **95.563 ms** versus **101.004 ms** for sorting and then
copying the result to the requested buffer. Accepting either sort buffer
took 95.600 ms. All three used seven bits per pass. Direct output beat
the copy in all nine rounds using the same timing and validation method.

### December 13, 2026

Each row covers ten k28 strength-2 plots written to RAM after one
excluded warmup on the same Linux host. CPU plotting was off. Peak VRAM
is the largest observed drop in free device memory.

| Tier | Seconds per plot | Interval range (s) | Peak VRAM (MiB) | Scratch reads + writes (GiB/plot) |
|---|---:|---:|---:|---:|
| Pool (auto) | 4.527 | 4.494–4.545 | 8,417 | 0 |
| Plain | 4.701 | 4.691–4.713 | 8,450 | 0 |
| Compact | 6.086 | 6.072–6.092 | 6,354 | 0 |
| Minimal | 8.481 | 8.447–8.648 | 3,965 | 2 |
| Tiny | 11.442 | 11.417–11.479 | 1,360 | 5 |
| Pinned | 11.453 | 11.395–11.481 | 1,410 | 5 |

Pool, Plain and Compact chose their own output buffering. Minimal, Tiny
and Pinned used one output slot and local NVMe scratch. Tiny and Pinned
reused idle metadata buffers and spilled only X-bits. That cut temporary
writes from 6 to 2 GiB per plot and reads from 9 to 3 GiB. The amount
depends on [available host RAM](../hardware.md#memory-requirements).

### Wider sort on December 12

Pool averaged **4.716 s/plot** with the six-bit sort. A repeat of the
four-bit build on the same host averaged 4.961 s/plot. That's **5.2% more
plots per hour** with the wider sort.

Each average covers **ten k28 strength-2 plots** published to RAM after
one excluded warmup. All runs used the same Linux host on December 12,
2026 with CPU plotting off. Lower times are faster.

| Tier | Four-bit sort (s/plot) | Six-bit sort (s/plot) | Six-bit intervals (s) | Peak VRAM (MiB) | Scratch reads + writes (GiB/plot) |
|---|---:|---:|---:|---:|---:|
| Pool (auto) | 4.961 | **4.716** | 4.702–4.728 | 8,417 | 0 |
| Plain | 5.117 | **4.867** | 4.841–4.898 | 8,450 | 0 |
| Compact | 6.476 | **6.265** | 6.246–6.283 | 6,369 | 0 |
| Minimal | 11.856 | 12.025 | 11.656–14.627 | 3,967 | 4 |
| Tiny | 12.330 | 12.159 | 12.058–12.256 | 1,361 | 15 |
| Pinned | 12.713 | 13.746 | 12.120–20.455 | 1,409 | 15 |

The first three tiers used automatic output buffering. Minimal, Tiny
and Pinned used one output slot and local NVMe scratch. The last two
columns describe the six-bit runs. Peak VRAM is the largest observed
drop in free device memory.

**Minimal and Pinned varied between runs.** In a second ten-plot run,
Minimal averaged **11.628 s/plot** (11.614–11.651) and Pinned averaged
**12.460 s/plot** (12.034–15.400). Both repeats used the same scratch
traffic per plot as the first runs. The variation was larger than the
differences between sort versions, so these results don't establish a
consistent speedup for those tiers.

The wider sort processes 4,096 rows at a time on discrete Level Zero
GPUs with room for 512 work-items and 34 KiB of local memory per group.
Devices below either limit keep the four-bit sort. Both layouts use
the same amount of GPU memory for the k28 sort buffers.

In isolation, sorting 2²⁸ key and value pairs took 103 ms, down from
144 ms. Sorting the same number of 56-bit fragments took 229 ms, down
from 316 ms. These are the best of five trials after warmup, with the
inputs already on the GPU.

### Earlier Arc measurements

These ten-plot runs used the same setup with the four-bit sort. The range
and peak memory columns describe the paired hashing run.

| Tier | [Earlier](#december-12-sycl-tier-comparison) | Matching and merge | Column sort | Paired hashing and buffer reuse | Interval range (s) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Pool (auto) | 9.655 | 9.155 | 7.929 | **4.971** | 4.955–4.990 | 8,417 |
| Plain | 11.756 | 9.314 | 8.050 | **5.117** | 5.109–5.123 | 8,449 |
| Compact | 14.788 | 11.310 | 10.167 | **6.476** | 6.469–6.487 | 6,369 |
| Minimal | 25.990 | 15.482 | 14.739 | **11.856** | 11.824–11.881 | 3,964 |
| Tiny | 24.458 | 18.471 | 18.118 | **12.330** | 12.194–12.836 | 1,360 |
| Pinned | 24.740 | 18.533 | 17.268 | **12.713** | 12.304–15.943 | 1,410 |

The table shows the second Pool run. The first averaged 4.970 s/plot.

The paired hashing build processes two independent AES inputs together on
discrete Level Zero GPUs. It can reuse a writer buffer as soon as the
previous file is finished. With the same VRAM budget, Tiny and Pinned
also reuse the T3 buffer for earlier tables. On this host, scratch traffic
fell from 24 to 15 GiB per plot, including both reads and writes.
Forcing `--max-host-ram min` in a separate Tiny check moved an extra
table to scratch. It used 5.08 GiB of space and transferred 25 GiB
across repeated writes and reads.

Pool, Plain and Compact can use [spare VRAM](../hardware.md#memory-requirements)
to sort related data together. If the exact lookup table won't fit,
the GPU uses a smaller index. At a 5,330 MiB cap, Compact averaged
**9.398 s/plot** over three plots after warmup, with a 5,267 MiB peak.
At that cap, the strength-2 and strength-3 plots each matched the CPU
reference byte for byte. With enough VRAM for the larger index and sort
buffer, Compact averaged **6.476 s/plot** at strength 2.

**Minimal depends on host RAM.** The first run had 11,884 MiB
available to the plotter and used a 2.03 GiB temporary file for the final
merge. Subsequent runs reused existing buffers for that merge.
The paired hashing run wrote about 2 GiB of other
temporary data per plot. [An earlier run with the merge in RAM](#arc-b580-at-k28-strength-2)
averaged 19.062 s/plot.

### What limits Pool throughput?

The three matching stages took **3.46 of 4.52 seconds** per plot in a
separate three-plot run with phase timing enabled. Sorting the results of
those stages took 0.56 seconds, down from 0.77 with the four-bit sort.
Generating and sorting the initial table took 0.26 seconds. The final
transfer to host RAM took 0.25 seconds. A faster PCIe link alone would
change little here.

The following estimate applies to the k28 strength-2 Pool implementation
in that 4.527 s/plot run. It assumes successive phases on one GPU, full lanes
and no stalls. The [B580 specifications](https://www.intel.com/content/www/us/en/products/sku/241598/intel-arc-b580-graphics/specifications.html)
give 160 vector engines, 456 GB/s of memory bandwidth and PCIe 4.0 ×8.
The GPU reached 2.85 GHz during the tests.

| Work per member | Optimistic time | How it was estimated |
|---|---:|---|
| AES rounds | 2.62 s | About 6.71 billion hashes × 2,844 lane instructions at 7.30 trillion per second |
| Radix sorts | 0.40 s | About 181 GB of key and value traffic at 456 GB/s |
| Transfer of sorted fragments | 0.14 s | 2 GiB at 15.75 GB/s before PCIe packet overhead |

Using unrounded times gives a **3.15 s/plot target**, or about 1,143 plots
per hour. The measured 4.527 s/plot works out to 795 plots per hour, about
**69.6% of that modeled rate**. Actual pair counts vary. The estimate
omits bucket indexing, partial groups, synchronization and file writing.
Different kernels or overlapping phases would change the target.

Separate tests on this card measured 6.61 trillion 32-bit XOR and add
operations per second, 396 GB/s of sequential device memory traffic
and 11.35 GB/s from GPU to host. Using those rates gives **3.53 s/plot**
as a second estimate. The actual kernels mix different instructions
and include scattered memory accesses, so this is still optimistic.

To reproduce the arithmetic, start with 2²⁸ inputs. Each of three
matching tables probes four targets per input and averages one candidate
per target. Including the initial hash gives about 25 × 2²⁸ hashes.
The compiled match loops used 711 logic and rotate instructions for four
rounds on two inputs. The initial hash loop used 4,266 for twelve inputs.
Each hash takes 32 rounds. The model assumes each
vector engine executes one instruction on sixteen 32-bit values per cycle
using a [512-bit register](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/intel-xe-gpu-architecture.html).

The six-bit sort takes five passes on each of three 28-bit
columns and ten on the 56-bit fragments, down from seven and fourteen.
Counting histogram reads, scatter reads and writes, and the final fragment
copy gives `5 × (20 + 28 + 36) + 10 × 24 + 16 = 676` bytes per input.
Caching and nonsequential access affect the actual memory traffic.

For the [December 14 fragment sort](#december-14-fragment-sort), the
same calculation gives `5 × (20 + 28 + 36) + 8 × 24 = 612` bytes per
input when the next step can read either buffer or the last pass can
write to a separate output slot. At 456 GB/s that puts the lower bound
for sorting 2²⁸ inputs at 0.36 s. With just two buffers and a required
output location, an extra copy can still add 16 bytes per input.

## December 12 SYCL tier comparison

Each value is **mean seconds per completed plot**. Lower is faster.
On December 12, 2026, four Linux hosts ran the same xchplot2 0.15.1
development build. Each test used one GPU with CPU plotting off and
published ten k28 strength-2 single-member files to tmpfs after one
excluded warmup. The times include compression and publication.

| Tier | RTX 4090 | RTX 3070 | RX 6700 XT | Arc B580 |
|---|---:|---:|---:|---:|
| Pool (auto) | 1.307 | 3.568 | 7.439 | 9.655 |
| Plain | 1.389 | 4.139 | 7.416 | 11.756 |
| Compact | 2.365 | 4.813 | 8.328 | 14.788 |
| Minimal | 5.622 | 8.871 | 12.424 | 25.990 |
| Tiny | 10.199 | 14.818 | 14.411 | 24.458 |
| Pinned | 10.301 | 15.127 | 14.382 | 24.740 |

Automatic selection chose Pool on all four GPUs. On the RX 6700 XT,
Plain averaged 0.3% less time per plot than Pool. Their intervals
overlapped at 7.224–8.121 s for Plain and 7.107–8.312 s for Pool.

The host RAM ceiling was 24 GiB, subject to available memory. Tiny and
Pinned used one output slot, as did Minimal on the Arc. Other runs used
automatic output buffering.

- Desktop applications also used the RTX 4090. Tiny and Pinned
  used RAM-backed temporary files. AdaptiveCpp reported compiling a kernel
  during the measured Pinned run. Its intervals ranged from 8.849 to 13.135 s.
- The RTX 3070 and RX 6700 XT kept all temporary data in RAM.
- On the Arc B580, Compact used RAM-backed temporary files. Minimal,
  Tiny and Pinned used NVMe scratch. Minimal had a host RAM budget of
  11,884 MiB and mapped a 2.03 GiB fragment table to NVMe. In an
  [earlier Minimal test](#arc-b580-at-k28-strength-2) with 11,904 MiB,
  the table fit in RAM and the run averaged 19.062 s/plot.

[CPU-only results on the same hosts](processors.md#four-machine-cpu-comparison-with-ram-output)

## RTX 4090 matching at k28

On December 11, 2026, an RTX 4090 on Linux (driver 620.85.02) wrote
single-member k28 plots to tmpfs. Each entry is the **average seconds per
completed plot** over ten plots after one warmup, including compression and
publication. Lower is faster. CPU plotting was off, host RAM was capped at
24 GiB and automatic spill was disabled. The desktop remained in use.

Automatic tier selection chose Pool. The strength-2 runs used the updated
build, then the original, then the updated build again.

| SYCL Pool | Before | After |
|---|---:|---:|
| Strength 2 | 1.447 | 1.141, 1.140 |
| Strength 3 | 2.485 | 1.857 |

At k28 the CUDA backend can use spare sort space to look up a range of
matching rows directly. When space is tight, it narrows the search by
key prefix. The first member also compares the one-pass and two-pass
matchers on real work. On this GPU both later tables chose the one-pass
matcher. That freed **780 MiB** of GPU scratch for the remaining members.
If the trial buffers do not fit, plotting continues with one pass.

To compare on your own GPU, keep the output filesystem, tier and other
GPU activity the same across runs. Replace `gpu0` and the path as needed.

```bash
xchplot2 bench -k 28 -s 2 -n 10 --warmup 1 --devices gpu0 --cpu-workers off \
  --tier auto --max-host-ram 24G --no-auto-spill -o /dev/shm
```

## Direct matching by tier

At k28, the SYCL build can use a table of offsets to find matching rows
directly on NVIDIA, AMD and discrete Intel GPUs. Pool first tries to reuse its sorting
workspace. When that is too small, Pool and the streaming tiers can use
about 64 MiB of spare VRAM. If that space is unavailable, the original
lookup paths still work. You can leave tier selection on `auto`.

On discrete Intel GPUs with Level Zero, Tiny and Pinned can also use
another 195 MiB at k28 strength 2 to collect fragments on the GPU and
transfer them in batches. If only the offset table fits, the plotter
still uses it. Neither optimization raises the minimum VRAM requirement.

These Linux runs on December 11, 2026 compare **seconds per completed
plot before → after** extending direct matching to streaming and smaller
Pool workspaces. Each run wrote one warmup followed by the indicated
number of single-member k28 strength-2 plots to RAM. The earlier build
already supported direct matching in Pool on both NVIDIA GPUs.

| Tier | RTX 4090, 10 plots | RTX 3070, 3 plots | RX 6700 XT, 3 plots |
|---|---:|---:|---:|
| Pool (auto) | 1.346 → 1.352 | 3.557 → 3.559 | 9.419 → 7.837 |
| Plain | 2.392 → 1.410 | 8.276 → 4.127 | 10.017 → 8.062 |
| Compact | 3.331 → 2.441 | 9.829 → 4.752 | 10.922 → 8.684 |
| Minimal | 7.368 → 6.404 | 14.771 → 9.672 | 15.054 → 12.962 |
| Tiny | 9.897 → 9.313 | 19.289 → 15.384 | 16.044 → 14.450 |
| Pinned | 9.575 → 8.608 | 19.182 → 15.042 | 16.082 → 14.324 |

Pool on NVIDIA was effectively unchanged. The RTX 4090 Tiny intervals
overlapped (9.10–11.24 s before and 8.38–11.65 s after). The three-plot
checks are short samples. Compare within a row on the same GPU, since
other work on these machines varied.

The runs used the benchmark command above with the indicated tier and
plot count. Minimal, Tiny and Pinned used `--drain-slots 1`. Phase timing
was on for the Radeon and the RTX 3070 Pool and Compact pairs. It was
off for the other pairs. CPU plotting and automatic spill were off.

## Four-GPU comparison after the streaming changes

Each entry is **seconds per completed plot** on Linux on December 11, 2026.
Each run published one warmup and ten measured k28, strength-2 single-member
files to tmpfs using one GPU. The time includes compression and publication.
Automatic selection chose Pool on all four GPUs. Pinned is available in the
SYCL build.

| GPU and engine | Pool (auto) | Plain | Compact | Minimal | Tiny | Pinned |
|---|---:|---:|---:|---:|---:|---:|
| RTX 4090 (SYCL) | 1.667 | 2.273 | 3.237 | 6.449 | 9.999 | 9.669 |
| RTX 3070 (SYCL) | 6.185 | 8.318 | 9.864 | 13.889 | 18.904 | 18.891 |
| RX 6700 XT (SYCL) | 8.966 | 9.739 | 10.475 | 14.544 | 16.143 | 16.189 |
| Arc B580 (SYCL) | 11.711 | 13.004 | 15.548 | 26.458 | 27.005 | 26.449 |
| RTX 4090 (native CUDA) | 2.084 | 2.612 | 3.833 | 8.810 | 12.614 | — |
| RTX 3070 (native CUDA) | 7.687 | 8.260 | 9.940 | 19.506 | 27.677 | — |

The host RAM ceiling was 24 GiB, subject to available memory. CPU plotting
was off. Tiny and Pinned used one output slot. The other tiers chose their
own depth. The RTX 4090 native Pool, Plain and Compact entries use a repeat
after compilation on the workstation finished. The two NVIDIA hosts and the
Radeon host kept scratch in RAM. The Arc B580 used local NVMe scratch for
Minimal, Tiny and Pinned. The RTX 3070 host ran a Chia node with farming
stopped. The RTX 4090 runs finished before its farm recompute service
started. A farm fill also has to assemble and publish its plot groups.
[CPU-only controls on the same hosts](processors.md#four-machine-cpu-comparison-with-ram-output)

The Arc row predates the updated Intel sort and Pool match index.
[Matched Arc B580 timings](#arc-b580-at-k28-strength-2)

With one output slot for both versions, the RTX 4090 averaged
**9.927 → 6.850 s/plot** on Minimal and
**21.086 → 9.196 s/plot** on Tiny. Both pairs used the same
driver, RAM destination and 24 GiB limit. Minimal ran the previous version
first. Tiny ran the updated version first. Minimal now reads contiguous
slices of sorted runs into GPU workgroup memory before merging them.
On supported GPUs, Tiny and Pinned group rows by destination bucket before
writing them back to host RAM.

A separate trace repeated the same fixed member three times with one output
slot and measured the last two intervals. GPU time spent partitioning Tiny’s
rows fell from **12.36–12.40 to 1.24 s/member**. Minimal’s stable merge fell
from **3.29 to 0.47 s/member**. These are individual operations within the
completed-plot timings above. [Earlier GPU traces](#where-sycl-and-native-cuda-spend-time)

To repeat the ten-plot comparison, run the same command with each build
on an idle GPU. Change `tiny` to `minimal` for the merge comparison. The
single output slot keeps the amount of work in flight equal across builds.

```bash
xchplot2 bench -k 28 -s 2 -n 10 --warmup 1 --devices gpu0 --cpu-workers off \
  --tier tiny --drain-slots 1 --max-host-ram 24G --no-auto-spill -o /dev/shm
```

## Arc B580 at k28 strength 2

With automatic tier selection, the 12 GiB Arc B580 averaged **9.671 seconds
per completed plot**, down from **11.688**. Each run used one GPU to publish
ten single-member files to tmpfs after one warmup on Linux. The times
include compression and publication, with CPU plotting disabled. Pool,
Plain and Compact also kept scratch in tmpfs. Minimal, Tiny and Pinned
used local NVMe scratch on this 16 GiB host.

| Tier | Before, s/plot | Updated, s/plot |
|---|---:|---:|
| Pool (automatic) | 11.687, 11.689 | 9.670, 9.672 |
| Plain | 13.000 | 11.775 |
| Compact | 15.469 | 15.218 |
| Minimal | 31.915 | 19.062 |
| Tiny | 27.005 | 25.083 |
| Pinned | 26.449 | 25.307 |

The Pool comparisons reversed the build order. Plain and Compact each
had one comparison. Both builds selected three output slots for Plain
and one for Compact. The original build ran first on Plain and second on
Compact. These three tiers used a 24 GiB host RAM ceiling, subject to
available memory.

**Minimal** compares the previous and updated output-buffer policies with
the same updated Intel sort and exactly 11,904 MiB of host RAM per run.
The previous policy chose two output buffers and mapped a 2.03 GiB
fragment table to disk. The updated policy chose one buffer and kept the
table in RAM. Both recorded 4 GiB written and 4 GiB read through the
scratch engine per member. Those counters exclude mapped-page writeback.
The previous policy ran first. Its ten completion intervals ranged from
24.31 to 56.42 seconds. With the update they ranged from 19.01 to 19.10.

**Tiny and Pinned** each used one output buffer. Their earlier measurements
come from the four-GPU comparison above. More host RAM was available for
the repeat, so both tiers kept an additional table in RAM. Measured scratch
traffic fell from 29 to 24 GiB per member. The timing differences include
both the Intel changes and the change in scratch traffic.

On this GPU, the radix sort now ranks rows within consecutive bands. At
k28 strength 2, Pool also uses more of its existing sort workspace to
narrow the search for matching rows. Peak measured GPU memory was
8,093 MiB in both fixed-plot runs.

With one output slot and phase timing enabled, the last two generations
of the same plot averaged 11.60 seconds before the changes and 9.58 after.
The sort change alone removed about 1.23 seconds and the deeper index
alone removed 0.79 seconds. Matching still took 6.88 seconds per member.
Copying the final fragments to the host took 0.25 seconds. The fixed files
matched the independently generated CPU plot and passed full CPU proof
verification.

## December 11 RTX 4090 tier benchmarks

Two passes on a shared Linux workstation with an RTX 4090 and driver
620.85.02 covered every tier at k28 strength 2. Each run timed ten completed
single-member plots after one excluded warmup, including compression and
publication to tmpfs. All runs in the table kept plot data and scratch in
RAM. GPU runs disabled CPU plotting and had a 24 GiB host RAM ceiling,
subject to available memory. The repeat began when desktop GPU activity fell.

To reproduce the Pool run on a Linux machine with enough free RAM, use a
writable tmpfs destination. Verbose output shows which tier and output
buffers the GPU used.

```bash
xchplot2 bench -k 28 -s 2 -n 10 --warmup 1 --devices gpu0 --cpu-workers off \
  --tier auto --max-host-ram 24G --no-auto-spill --verbose -o /dev/shm
```

| Tier | SYCL first pass, s/plot | SYCL repeat, s/plot | Native CUDA first pass, s/plot | Native CUDA repeat, s/plot |
|---|---:|---:|---:|---:|
| Pool (automatic) | 1.764, 1.734 | 1.454, 1.571, 1.645 | 2.127, 2.122 | 1.975, 1.974 |
| Plain | 2.377 | 2.231 | 2.753 | 2.496 |
| Compact | 3.467 | 3.198 | 3.994 | 3.666 |
| Minimal | 9.126 | 9.591 | 8.607 | 8.106 |
| Tiny | 19.165 | 20.072 | 12.813 | 12.074 |
| Pinned | 19.894 | 20.008 | — | — |

The Pool entries give individual ten-plot averages in run order. The GPU
monitor recorded desktop activity during the latter two SYCL repeats.
First-pass SYCL entries for Minimal, Tiny and Pinned use their warmed
RAM-only runs. The last file from every run passed full CPU proof
verification. [How sharing the GPU affects Pool](#why-the-same-rtx-4090-can-take-17-or-23-seconds)

| Tier | SYCL host / GPU memory, GiB | Native host / GPU memory, GiB | Output slots, SYCL / native |
|---|---:|---:|---:|
| Pool | 3.92 / 8.32 | 3.82 / 9.59 | 1 / 1 |
| Plain | 7.56 / 8.24 | 7.61 / 7.57 | 3 / 3 |
| Compact | 14.03 / 6.22 | 12.05 / 5.50 | 3 / 3 |
| Minimal | 12.04 / 5.32 | 14.05 / 3.97 | 1 / 3 |
| Tiny | 16.13 / 1.42 | 11.05 / 1.44 | 1 / 1 |
| Pinned | 16.11 / 1.42 | — | 1 / — |

Host memory is peak process RSS. GPU memory is the highest process
framebuffer usage sampled during the ten measured plots. Memory figures
come from the first pass and its opening Pool run. A virtual machine
averaged about 1.8 CPU cores during native Compact on that pass.
[CPU-only results on the same workstation](processors.md#december-11-workstation-rerun)

SYCL Minimal initially averaged **10.032 s/plot** and compiled two new
kernel variants during the measured plots. Its warmed runs used the same
single output slot. The **9.126 s/plot** run had no competing GPU work
sampled, and the **9.591 s/plot** run overlapped desktop rendering. Neither
timed window compiled a new variant.

With a 14.30 GiB host grant, SYCL Tiny averaged **22.499 s/plot** and
peaked at **12.07 GiB** of process RAM. Each member wrote **6 GiB** and
read **8 GiB** of NVMe scratch. After more host RAM became available, it
averaged **19.165 s/plot** with the populated cache and zero scratch
traffic. Both Tiny runs explicitly used one slot. Pinned also used one
slot and is available on the SYCL branch only. Its first RAM-only run
averaged **19.378 s/plot** with a new kernel variant during measurement.
The warmed run in the same pass averaged **19.894 s/plot** with no cache
changes during the timed plots.

In a separate Minimal test with a 6 GiB device limit, switching T2 and T3
from two-phase to fused matching reduced publication time from **9.584 to
9.521 s/plot**. Each of four runs produced the same fixed member three
times and measured the last two intervals. The run order was two-phase,
fused, fused, two-phase. Both routes kept the same scratch allocation.
Sorting T2 took about **2.9 s/member** in all four runs. These timings
used phase tracing and describe this RTX 4090.

### Where SYCL and native CUDA spend time

Both builds chose Pool automatically on this RTX 4090. It was the fastest
tier in each ten-plot benchmark. A separate GPU trace explains why the
faster build changed with the tier before the SYCL partition and merge updates.
Each run generated the same k28, strength-2 member three times in RAM and
timed the last two publication
intervals. Pool and Tiny each ran twice per build, reversing the order.
The final file from every run matched the CPU reference SHA-256.

- In **Pool**, SYCL selected two-phase matching for T2 and T3. The three
  matching stages together took **1.26–1.29 s/member** on SYCL and
  **1.69 s/member** on native CUDA. Completed plots averaged **1.63–1.66 s**
  and **1.97 s**, respectively.
- In **Plain** and **Compact**, the native build spent more time between
  GPU operations. In Compact, **0.86 s/member** of generation had neither
  a kernel nor a transfer active, compared with **0.10 s** on SYCL. The
  follow-up trace recorded CUDA runtime calls. On native Compact,
  **0.54 of 0.85 s/member** outside recorded kernels and copies elapsed
  inside device synchronization, and **0.19 s** inside pinned host
  allocation and release. On Plain, device synchronization accounted
  for **0.38 of 0.44 s/member** outside recorded GPU operations.
  Trying to release idle allocator pages first left the same eight
  device-wide waits on Plain and ten on Compact, with no repeatable
  speedup on the RTX 4090 or RTX 3070.
  [CUDA synchronization results on both GPUs](https://github.com/Jsewill/xchplot2/blob/cuda-only/guides/measurements/gpus.md#deferring-cuda-synchronization)
- In **Minimal**, SYCL spent **3.29 s/member** in a GPU kernel merging
  sorted rows. Native CUDA merges sorted tiles on the CPU. With one
  output slot for both builds, publication averaged **9.56 s/plot** on
  SYCL and **8.35 s/plot** on native CUDA.
- In **Tiny**, both builds spent about **1.7 s/member** matching rows.
  Arranging those rows into buckets took **12.36–12.40 s/member** on
  SYCL and **1.09 s/member** on native CUDA. The earlier SYCL kernel reserved
  one position per row and scattered writes across host RAM. Native CUDA
  collected each block’s rows by bucket and wrote them to adjacent addresses.
  Completed plots averaged **19.92–19.98 s** and **11.93–12.04 s**, respectively.

## Ten-plot GPU tier benchmarks at k28 strength 2

Times are **seconds per completed single-member plot**. In the December 10,
2026 tier sweep, each host ran the same Linux SYCL source revision of
0.15.1 with one GPU, CPU plot workers disabled and a 24 GiB host RAM
ceiling, subject to available memory. Each run measured ten publications
to local RAM after one excluded warmup. The NVIDIA and Radeon runs started
concurrently. The Arc ran separately once its rendering workload finished.

| GPU memory tier | RTX 4090 | RX 6700 XT | RTX 3070 | Arc B580 |
|---|---:|---:|---:|---:|
| Pool | **1.816** (four-run mean), 2.23 (tier sweep) | 9.81 | 6.30 | 11.69 |
| Plain | 2.84 | 9.64 | 8.32 | 13.05 |
| Compact | 3.85 | 10.50 | 9.90 | 14.98 |
| Minimal | 12.92 | 18.51 | 18.01 | 30.77 |
| Tiny | 20.44 | 22.93 | 27.69 | 28.72 |
| Pinned | 20.56 | 22.96 | 26.62 | 26.48 |

The four RTX 4090 Pool repeats ran on the same driver using a rebuild of
the same source revision. Their ten-plot averages ranged from **1.707 to
1.880 s/plot**. The sweep logged GPU kernel compilation. The repeats had
a warmed kernel cache and used the default device selection and host RAM
limit. Two more runs restored the sweep's explicit GPU selection and
24 GiB host RAM limit and averaged **1.821** and **1.812 s/plot**.
All used three output slots and kept plot data in RAM. Over the last eight
plots of each run, the GPU producer averaged **2.15 s** in the sweep
and **1.77 s** in the four repeats. A later comparison with the updated
0.15.1 build averaged **1.734 s/plot**.
[RTX 4090 Pool comparison](#comparing-rtx-4090-pool-runs-across-builds)

Pool keeps the plotting tables in GPU memory. An output slot buffers a
member in host RAM while the writer publishes it.

The RX 6700 XT and RTX 3070 kept temporary data in GPU or host RAM on
all six tiers. On the RTX 4090, Pool, Plain and Compact also stayed in RAM.
Minimal used local NVMe scratch and three output slots. Tiny and Pinned
used one output slot to limit SSD writes. Tiny fit in RAM and Pinned used
a 2.03 GiB NVMe buffer.
Across the three RTX 4090 reruns with local scratch available, the
Lexar NM790 reported 150.86 GiB of writes across the whole drive.

With spill disabled, RTX 4090 Minimal fit two output slots in RAM and ran
at **9.36 s/plot**. When the same workstation used scratch in another
machine's RAM over 10 GbE, Minimal, Tiny and Pinned took **21.94, 56.38
and 53.38 s/plot**, respectively, with two output slots each. Both scratch
placement and buffering changed between runs.

The Arc B580 had about 11 GiB of host RAM available to the plotter.
Pool and Plain kept their temporary data in memory with three output slots.
Compact used two slots. Minimal, Tiny and Pinned used one each. Those four
tiers used the local WD PC SN810 NVMe for scratch. The plotter reported about
2 GiB of scratch writes per Compact plot, 4 GiB per Minimal plot and
12 GiB per Tiny or Pinned plot.

### Comparing RTX 4090 Pool runs across builds

On December 3, 2026, the 0.15.0 candidate averaged **1.633 s/plot** at
k28 strength 2. That was ten completed single-member plots after one
warmup, using the Pool tier and RAM output. The driver was 615.78.08,
with 18,823 MiB of VRAM free before launch.

On December 10, the archived executable and a current 0.15.1 build ran
on the same RTX 4090 with driver 620.85.02. The first four runs used the
order old, new, new, old. The next four reversed it. Both builds used a
warmed kernel cache, three output slots and RAM output, with no scratch
traffic.

| Build | Ten-plot runs | Mean seconds per completed plot | Range of ten-plot averages |
|---|---:|---:|---:|
| Archived 0.15.0 candidate | 4 | 1.805 | 1.714–1.843 s |
| 0.15.1 development build | 4 | 1.816 | 1.707–1.880 s |

In the December 10 comparison, the current build averaged **0.6% longer**
than the archived build. Across dates, the GPU producer averaged 1.68 s
in the December 3 run (1.633 s/plot) and 2.25 s in the December 10 tier
sweep (2.23 s/plot). Both kept plot data in RAM. The driver version and
available VRAM changed between December 3 and December 10, so their
individual effects remain unknown.

The December 3 executable already included the shared matching work and
radix-sort storage reuse. A separate GPU trace of ten measured plots per
build confirmed that both used cooperative matching for T1 and two-phase
matching for T2 and T3 on every plot. Mean matching times for T1, T2 and
T3 were **487, 430 and 450 ms** on the archived build and **488, 429 and
451 ms** on the current build.
[GPU matching and memory reuse](#gpu-matching-with-limited-vram)

A second December 10 comparison tested the updated 0.15.1 build against
the same archived executable on driver 620.85.02. Each run completed one
warmup and ten measured k28 strength-2 plots with three output slots, RAM
output and CPU plot workers off. GPU activity before each run was 5–7%.
In archived, updated, updated, archived order, the runs averaged **1.737,
1.726, 1.743 and 1.732 s/plot**. Both builds averaged **1.734 s/plot**.

In the updated build, GPU generation averaged **1.69–1.71 s** over the
last eight plots of each run. It took **2.20–2.22 s** over the same part
of the earlier 2.23–2.25 s/plot runs, which also kept all plot data in
RAM. Those earlier runs did not record other processes' GPU use. A separate
trace of the updated build measured **1.27 s/plot** in table matching
across ten plots, with 468 ms in T1, 398 ms in T2 and 406 ms in T3.

### Why the same RTX 4090 can take 1.7 or 2.3 seconds

On December 11, the same executable plotted the same eleven k28 strength-2
members to RAM in each run. The ten intervals after the first publication
included generation, compression and publication. A second CUDA process
remained on the GPU throughout. Varying how often it submitted work gave
these results in both run orders.

| Work requested by the second process | Seconds per completed plot |
|---|---:|
| Idle | 1.67–1.69 |
| 12 ms of work every 60 ms | 1.91–1.93 |
| 24 ms of work every 60 ms | 2.14–2.31 |

Plotting kernels took longer under load. The median GPU core clock stayed
at 2,625 MHz and transferring a member's fragments to host RAM took about
82 ms in every run. In the two heaviest runs, the existing selector chose
two-phase matching for T2 and T3 at **2.143 s/plot** and fused matching for
both at **2.309 s/plot**. The selector now compares several parts of the
first member's tables. In two repeats both selected two-phase matching
despite an initial T3 timing that favored fused. The broader comparison
added about 60 ms to the first publication. When both builds chose
two-phase matching, the ten-plot averages were **2.14–2.15 s/plot**. The
earlier 2.23-second tier sweep lacked per-process GPU samples, so its exact
cause is unknown.

Two C++ compilations on the host overlapped a separate fixed-input test.
The plotter averaged **1.646 and 1.650 s/plot**, close to **1.646 s/plot**
immediately before those builds. A later public `bench` run using the
default Pool path averaged **1.454 s/plot**. Its ten intervals ranged from
**1.436 to 1.477 s**, and the GPU monitor sampled no other process using
the GPU's compute units. The next run averaged **1.571 s/plot** as desktop
graphics became active again. Both used one output slot and compiled no
new kernels during the timed plots.

Output-buffer reuse made a separate difference on a lightly loaded GPU.
Each new k28 pinned output buffer took **0.32–0.35 s** to register on
first use. In two ten-plot runs with automatic buffering, reusing the first
available buffer reduced elapsed time from **1.67–1.69 to 1.63–1.65 s/plot**
and pinned memory from three 2.03 GiB buffers to one. With
`--drain-slots 1`, letting the GPU start the next member while the writer
finished the previous one reduced **2.11–2.12 to 1.66–1.69 s/plot**.

## RTX 4090 with a 14 GiB host RAM limit

At k28 strength 2 on the Minimal tier, the previous SYCL build averaged
**17.66 s/plot** and the revised build averaged **14.23 s/plot**. Both workers
received exactly 14 GiB. Each published one warmup and ten measured
single-member plots to Linux tmpfs, with a local Lexar NM790 NVMe for scratch.
CPU plot workers were off. The timing includes compression and publication.

| Scratch and output behavior | Previous | Revised |
|---|---:|---:|
| Output slots | 3 | 2 |
| Scratch-engine writes per member | 4 GiB | 4 GiB |
| Scratch-engine reads per member | 4 GiB | 4 GiB |
| Additional file-backed fragment buffer | 2.03 GiB | None |

Two output slots kept the writer and GPU working concurrently while allowing
the final fragment buffer to stay in RAM. The scratch-engine counters exclude
writeback of mapped pages. A separate 15 GiB cap trial averaged 15.01 and
10.08 s/plot, respectively. Available RAM gave the workers different grants
in that trial, so the 14 GiB comparison is the closer match.

A smaller k22 batch illustrates what happens when scratch is slow. With a
1,520 MiB RAM grant and HDD scratch over 10 GbE SSHFS, the worker started
with two slots and two scratch tables. In a 36-member batch it switched to
one slot and one scratch table after nine publications. A 16-member batch
kept its two slots through the last publication. All 52 files matched the
independent CPU reference. Resuming each batch recognized every completed
file and wrote zero new files.

With more memory available, the same workstation showed smaller differences.
At k28 strength 2, two Pool comparisons in reversed build order averaged
2.30 and 2.30 s/plot before, and 2.23 and 2.25 s/plot after. Both builds
used three output slots. At strength 3 on Compact, the builds averaged
5.81 and 5.82 s/plot in a single comparison. Each result measured ten
publications to local RAM after one warmup, with a 24 GiB host RAM ceiling
and CPU plot workers disabled. These pairs were taken on a shared system.

## Matching time by GPU at k28 strength 2

The Linux SYCL plotter can reserve matching rows in batches on NVIDIA GPUs.
At strength 2 this reduced contention on the RTX cards tested. On the RX 6700 XT,
the existing per-lane reservation was faster in the same test. The plotter
chooses the reservation method automatically.

| GPU and timed work | Original, ms | Skip empty workgroups, ms | Also batch reservations, ms |
|---|---:|---:|---:|
| RTX 4090, one T2 bucket | 26.16 | 26.41 | 24.87 |
| RTX 4090, one T3 bucket | 27.36 | 26.52 | 26.11 |
| RX 6700 XT, one T2 bucket | 115.52 | 115.33 | 116.67 |
| RX 6700 XT, one T3 bucket | 115.71 | 115.46 | 116.80 |
| RTX 3070, all 16 T3 buckets from one CPU-generated plot | — | 2,775.00 | 2,768.09 |

The RTX 4090 and Radeon bucket measurements on December 10, 2026 used synthetic full-density input
and timed the matching call through queue completion. The RTX 4090 medians
used 12 warm samples per variant and the Radeon medians used six. The RTX
3070 comparison used six full-table samples per variant and reproduced every
one of the 268,505,756 reference fragments. Input preparation, output
verification, compression and publication were outside these timers.
On the Arc B580, a T3-only experiment timed the same bucket at 160.17 ms
with the normal reservation and 152.81 ms with batched reservations across
12 warm samples per version. Blender resumed before the complete-plot
comparison. The Intel backend keeps its existing reservation method.
Its normal k22 and k28 Pool files matched the independent CPU references
and passed full proof checks.

For end-to-end figures, use the [ten-plot tier benchmarks](#ten-plot-gpu-tier-benchmarks-at-k28-strength-2).

## Adaptive matching at k28

On December 10, 2026, an Intel Arc B580 used the in-memory pool to publish
one member at strength 2 in **16.97 seconds** and one at strength 6 in
**106.94 seconds**. The plotter selected fused matching for both T2 and T3
at each strength. Both files matched independently generated CPU plots.

These were single runs with phase timing enabled, a 4 GiB host RAM limit,
generation overlap off and a RAM-backed destination. The strength-2 run
included kernel compilation. The B580 used the original short calibration.
For a sustained rate, measure several plots
after warmup. For a group fill, use the seconds per new durable member
in the final summary.

On a shared RTX 4090 at strength 6, sampling across four sections of each
table reduced combined T2 and T3 matching time after warmup in both run
orders. Each run published the same fixed plot twice to RAM with one output
slot, a 9,500 MiB GPU limit and a 7 GiB host limit. The first plot calibrated
the pool. Each file matched the independent CPU reference.

| Run order | T2 + T3 after warmup, s | Interval between publications, s | Both plots including calibration, s |
|---|---:|---:|---:|
| Earlier build first | 17.59 → 17.04 | 29.24 → 25.34 | 56.12 → 54.01 |
| Updated build first | 18.47 → 17.12 | 25.58 → 26.17 | 51.82 → 51.59 |

The unchanged T1 stage varied across runs. Both two-plot batches finished
sooner with the broader calibration. The interval between publications
improved in one order and increased in the other.

## Ten-plot RTX 4090 tier comparison at k28 strength 2

On December 10, 2026, a Linux RTX 4090 ran one warmup and ten measured
single-member plots per build and tier. Each run used the GPU alone for
plotting, wrote to RAM and had a 24 GiB host RAM limit with disk spill off.
The desktop and farm stayed active. The table gives seconds per completed
plot after warmup.

| Tier | SYCL before | SYCL after | Native CUDA before | Native CUDA after |
|---|---:|---:|---:|---:|
| Pool | 2.22, 1.96 | 2.38, 2.50 | 3.02 | 2.28 |
| Plain | 3.01 | 2.98 | 3.29 | 3.34 |
| Compact | 4.10 | 3.92 | 4.52 | 4.37 |
| Minimal | 12.88 | 10.44 | 10.44 | 9.05 |
| Tiny | — | — | 29.67 | 12.94 |
| Pinned | — | — | n/a | n/a |

SYCL Pool used three output slots. The updated build took longer in both
ten-plot runs, including the second run with the build order reversed. A
separate GPU trace recorded the same two-phase matcher on T2 and T3 for
all ten measured plots in each build. During that trace, T1 also ran faster
on the updated build, and publication took **2.63 → 2.11 s/plot**. On this
shared GPU the results did not isolate a strength-2 matching penalty.

The SYCL Minimal pair used one output slot and native CUDA Tiny used two.
With automatic sizing, native CUDA Tiny used two slots before and three
after and took 28.62 → 12.52 s/plot. Both SYCL Tiny and Pinned required more
available host RAM than the workstation had during the sweep, even with one
slot. Native CUDA has no separate Pinned tier.

### One SYCL plot with SSD scratch

With a 14 GiB host grant and one output slot, a separate SYCL comparison
spilled T1 metadata and T3 to an SSD over SSHFS and published one fixed
plot to RAM. Tiny took **45.83 → 39.94 s** and Pinned took **44.75 → 39.74 s**.
Each run wrote 6 GiB and read 8 GiB of scratch, matched the CPU reference
and passed full proof verification. These figures include startup.

### Groups published to RAM

For two-member SYCL groups with the same 24 GiB host limit, Compact took
**8.53 → 7.68 s per durable member** and Minimal took **16.85 → 15.11 s**.
Each build published one group to RAM with four CPU threads, incremental
construction and generation overlap off. Each file matched the independent
CPU reference and passed full proof verification.

On a farming RTX 3070, native CUDA Tiny published a ten-member group in
**53.23 → 41.95 s per durable member**. Both builds used four CPU threads,
a RAM destination and generation overlap off. Their files were byte-identical.

## Publishing 128 Compact members to an SSD at k28 strength 3

On December 10, 2026, a Linux RTX 4090 using the SYCL Compact tier
published 128 new members as one 117.796 GiB group. The run took
**3,951.90 seconds through publication, or 30.87 seconds per durable member**.
External construction used four CPU threads, a 12 GiB host RAM limit and
136.746 GiB of peak scratch on the same SSD as the destination. The plotter
accessed the SSD over a 10 GbE SSHFS connection.

CPU verification validated 597 full proofs. For the final member, 16,412
decoded fragments from 256 evenly spaced chunks matched an independently
generated CPU reference.

## Streaming tiers at k28 strength 3

The times below include writing the completed plot to a RAM-backed destination.
Each comparison used the same compiler, plot inputs and memory limits for both
builds. Phase timing was enabled. The published files matched byte for byte.

| GPU and tier | Work measured | Earlier seconds per member | Updated seconds per member |
|---|---|---:|---:|
| RTX 4090, automatic (persistent pool) | Median of three individual plots | 4.268 | 3.633 |
| RTX 4090, Plain | Median of three individual plots | 5.967 | 4.008 |
| RTX 4090, Compact | Median of the same three plots | 7.475 | 6.495 |
| RX 6700 XT, Compact | Two individual plots | 20.8345, 19.4468 | 20.4173, 19.2021 |
| RX 6700 XT, Minimal | The same two plots | 31.1071, 28.8993 | 30.2403, 28.2431 |
| RTX 3070, Tiny | Two one-member groups | 53.04, 49.72 | 46.57, 45.60 |
| RTX 3070, Pinned | The same two groups | 48.75, 49.64 | 45.15, 49.01 |

The RTX 3070 was also farming. Plotting had a 2 GiB VRAM limit and four CPU
threads. The second collection reversed the order of the builds. A larger
group or a slower destination changes how much time goes into final assembly.
Use the **seconds per new durable member** from your own grouped job to include
that cost.

On the RX 6700 XT, a one-member Compact group previously refused a 16 GiB
host RAM limit because its estimate included three output slots. With one
slot charged it published in 21.39 seconds at that limit. Peak memory for the
processes and RAM-backed files together was 10.04 GiB.

## Host RAM in Tiny and Pinned

The SYCL Tiny and Pinned tiers append third-table matches directly to host
RAM when the table uses a registered host allocation the GPU can write. At
k28 this removes a 780 MiB temporary buffer during matching. The planner
keeps its existing host RAM allowance because other stages can determine
the peak for the job.

On an RTX 4090 at k26 strength 3, two paired runs of the same Pinned member
took 8.65 → 7.11 and 7.52 → 6.59 seconds through publication to RAM.
The second pair reversed the order of the builds. Tiny's complete-member time
improved in one pair and increased in the other. Both tiers used less RAM
during matching, and peak process RAM over a complete run was essentially
unchanged. Each pair produced identical plot bytes.

For a ten-member group at the same test size and strength, the RTX 4090
had a 2 GiB VRAM limit, an 8 GiB host RAM limit and four CPU threads.
These averages include packing and publishing the group to RAM. Each build
ran twice, in opposite order, and every group matched the CPU reference.

| Tier | Earlier seconds per completed member | Direct output, seconds per completed member |
|---|---:|---:|
| Tiny | 7.21 | 6.88 |
| Pinned | 7.37 | 7.22 |

Tiny finished sooner in both pairs. Pinned finished sooner in one pair.

## GPU matching with limited VRAM

On December 1, 2026, a Linux Radeon RX 6700 XT built the same k28 plot
groups before and after the matching and buffer changes. With a 10 GiB
VRAM limit, the earlier build selected the Plain streaming tier. Experiments
in akamaya’s fork inspired us to reuse GPU memory between stages and share
matching work across threads. Our GPU pool reuses the radix sort's inactive
key storage, saving 1,040 MiB at k28 and letting the updated build use the
in-memory pool. Our matching kernels distribute candidate pairs among the
threads in a workgroup.
[akamaya’s GPU matching and memory experiments](https://github.com/akamaya/xchplot2/blob/b1160084a7767c9484acf3c05f1f427bb539f8c9/README.md#measured-progress)

| Strength | Members per group | Earlier seconds per completed member | Updated seconds per completed member |
|---:|---:|---:|---:|
| 2 | 2 | 12.87 | 11.07 |
| 6 | 1 | 107.22 | 100.57 |

Both builds used incremental construction, compact members, four CPU
workers, a 15 GiB host RAM budget and a RAM-backed destination. Times
include process startup and publication of the complete file. The strength-2
figures are medians of three warm runs with phase timing disabled.
The strength-6 figures are one profiled run per build. Both builds produced
identical files at each strength and passed full proof verification.
The strength-2 file also matched the independent CPU plot byte for byte.
For physical drive results, see [grouped plots on HDDs](farm-storage.md#grouped-plots-on-hdds).

## Reusing GPU memory across stages

A second change reuses buffers after each table's last reader finishes. On
the Linux Arc B580 and Radeon RX 6700 XT, the k28 in-memory pool admission
threshold fell from 9,521 to 7,441 MiB, rounded up and including the default
128 MiB margin. On the Arc, peak process-resident GPU memory for the same
strength-2 member fell by 2,080 MiB when both builds could use the pool.
Actual usage depends on how much optional matching scratch the budget allows.

At a 9 GiB limit on the Arc, automatic selection moved from Plain streaming
to the in-memory pool. Reusing the buffers reduced the median from 15.110
to 13.736 seconds per completed k28 strength-2 member across three warmed
runs per build, before the workgroup change below.

At an 8.5 GiB limit on the Radeon, the same change let two-member groups
use the pool. The earlier build took 12.215 and 12.237 seconds per member.
The updated build took 10.840 and 10.859 seconds per member. The order
was reversed for the second pair. Both builds published the same complete
group as the CPU and passed full proof verification. The profiled runs used
8,283 and 8,307 MiB of device memory respectively.

On the Arc, workgroup threads can also share candidate pairs during matching.
The timings below compare that change on the reduced-memory pool. Each time
is the median of three warmed runs that published one complete k28 strength-2
member to a RAM-backed destination. The runs used the same input, checked
the resulting bytes against the CPU plot, and had phase tracing disabled.

| GPU budget | Optional match scratch used | Previous matching, seconds per member | Workgroup matching, seconds per member |
|---:|---:|---:|---:|
| 7,552 MiB | 0 MiB | 14.585 | 13.206 |
| 10,560 MiB | 780 MiB | 13.770 | 13.375 |

## Native Windows grouped plotting

On November 22–23, 2026, a Radeon RX 6700 XT (12 GiB) and a Ryzen 9 5950X
with 32 GiB of RAM built k=28, strength=2 plot groups.
The native Windows 11 build used the HIP backend and AMD driver
32.0.21045.5002. Construction used RAM, with final output on an NTFS NVMe
SSD and destination scratch disabled.

| Generator | CPU worker budget | Construction | Seconds per durable member |
|---|---:|---|---:|
| RX 6700 XT | Automatic | Automatic | 15.40 |
| RX 6700 XT | 4 | Automatic | 13.86 |
| RX 6700 XT | 4 | Incremental | 13.89 |
| Ryzen 9 5950X | 4 | Incremental | 78.22 |

Each row above is a two-member run of `xchplot2 batch` with compact member
storage, before the Windows write and GPU handoff changes.
Times include generation, assembly and durable publication of the complete group.
The first Radeon run with a fresh runtime cache took 15.83 seconds per member
with four workers and incremental construction. The table uses the warmed GPU
cache. Every group matched all 1,991,815,377 bytes of the independent CPU
reference and passed a separate full-proof check.

Repeating automatic construction with phase timing enabled took 14.27, 13.84,
14.21 and 14.42 seconds per member at two, four, eight and sixteen workers,
respectively. The default worker budget took 15.45. GPU generation stayed near
11.1 seconds per member. The append for the pair took 4.53 seconds with four
workers and 7.79 seconds with the default budget.

With four workers and automatic construction, profiling measured about
11.1 seconds of GPU generation and host compaction per member, then
4.74 seconds to append the pair. Raw member storage shortened generation
but increased the pair's append time to 7.02 seconds and finished at
14.24 seconds per member. Forcing generation overlap on this 12 GiB card
retained the tiled output path and took 13.88 seconds per member.

## Coalesced writes and overlapping compaction

The updated Windows writer combines codec output from multiple workers in
the space already reserved for the output window. On this 12 GiB Radeon,
automatic generation overlap also lets the CPU compact one member while
the GPU generates the next. Each run published one group using automatic
construction with phase timing disabled. The warm runs reused each binary's
working directory and reversed the order of the binaries between pairs.

| GPU kernel cache | Members per group | CPU workers | Before, seconds per published member | After, seconds per published member |
|---|---:|---|---:|---:|
| Fresh | 2 | Automatic | 16.55, 17.15 | 15.00 |
| Fresh | 4 | Automatic | 15.58, 15.63 | 13.77 |
| Warm | 2 | Automatic | 15.00, 15.62 | 13.63, 13.65 |
| Warm | 4 | Automatic | 15.03, 15.10 | 13.17, 13.25 |
| Warm | 2 | 4 | 14.05, 14.74 | 13.69, 14.52 |

In each warm four-member run with automatic workers, Windows recorded
51,160 writes from the plotting process before the change and 3,396 after.
With two members and four fixed workers, the timing ranges overlapped.

In the profiled four-member runs the append took 12.38 seconds before and
7.83 seconds after. With four workers on the updated build, switching
generation overlap from off to automatic reduced
publication time from 14.61 to 13.64 seconds per member. Allocating the
pinned host buffer took 0.31 seconds and releasing it took 0.13 seconds for
the whole group.

All two-member and four-member outputs matched the independent CPU files
and passed full-proof verification. The four-member file was 3,971,617,699
bytes. The bundled Windows AdaptiveCpp runtime keeps compiled kernels in a
`.acpp` directory under the working directory. Reusing that directory across
plotting commands lets later runs reuse those kernels.

As a temporary compute worker for a Linux storage host, the same Radeon
processed one k=28 member in 15.22 and 15.36 seconds in two trials. Both
sent 1,157,902,871 bytes through an SSH forward and produced the same
verified file. Sending took 9.21 seconds in the first trial and 97.78
seconds in the second. Windows reported a negotiated Ethernet speed of
100 Mb/s after the second trial. Payload throughput during that send was
94.74 Mb/s.

On November 23, 2026, with Windows reporting a 1 Gb/s Ethernet link, the same singleton took
37.14 seconds through durable publication on the Linux owner. The worker
reported 22.88 seconds of processing and 9.16 seconds sending the result.
The owner received 1,157,902,871 bytes in 9.93 seconds, or 0.93 Gb/s of
plot data. The 1,002,771,036-byte file matched the CPU reference and
passed 79 full proofs. The preceding trial
at 100 Mb/s took 117.98 seconds through publication, including 97.67 seconds
of worker send time. These were single-member runs with a fresh Windows
worker and a waiting owner.

On the same Radeon, a separate process allocated 192 MiB of GPU memory
while a worker advertised a k=18 GPU profile. The test set the worker's
memory reserve close to the available headroom so this small allocation
would cross its admission threshold. The broker withdrew GPU availability
and held the owner's request in its queue. After the allocation was
released, the same worker instance became eligible and delivered the
member. The published file matched the reference and passed 84 full-proof
checks. Plot construction used RAM throughout.

## Writing a single-member plot

The CPU and GPU plotters use the same writer for ordinary single-member
`.gplot` files. Measurements by akamaya of time spent writing and syncing
plots prompted us to profile this writer. We changed its existing compressor
to pack the low bits of fragment deltas a word at a time and divide the
upper bits by a constant. The table gives our k28, strength-2 timings from
sorted fragments to a durable file.
[akamaya’s CUDA writer measurements](https://github.com/akamaya/xchplot2/blob/594331585f75bf8d9b7212a43f097d9ad178eea2/docs/NATIVE_CUDA_PLOT_EXPERIMENT_RESULTS_2026-11-23.md)

| Linux build | Compression before → after | Complete writer before → after |
|---|---:|---:|
| Clang | 585.2 → 534.9 ms | 836.9 → 792.0 ms |
| GCC | 586.7 → 524.5 ms | 862.9 → 785.4 ms |

Each figure is the median of four runs on the same four cores of an Intel
Core Ultra 7 270K Plus, alternating builds. All runs consumed the same
already-generated fragments and published the same 1,002,771,036-byte file.
When generation and writing overlap, the slower stage determines how much
of the writer time saved reaches the completed-member interval.
