# CPU plotting measurements

Compare CPU-only runs at the same k, strength, output device and worker count. The logical CPU count is the starting allowance. Automatic tuning can use fewer lanes during a run.

[Benchmark overview and method](../../BENCHMARKS.md) · [Run a benchmark](../verify-and-bench.md#benchmark-a-device)

## Native CPU plotting

### December 30 CPU-only groups

These runs used **six physical cores and 12 threads** on each machine.
No GPU or remote worker contributed. Compare builds within a row. The
machines had room for different group sizes, and neither used every core.

| CPU | Members per group | 0.19.0 | Development | Seconds per member, before → after | Throughput gain |
|---|---:|---:|---:|---:|---:|
| Ryzen 7 5800X | 10 | 151.28 s | 140.48 s | 15.13 → 14.05 | 7.7% |
| Ryzen 9 5950X | 6 | 88.76 s | 86.06 s | 14.79 → 14.34 | 3.1% |

Each result is the median of three runs per build, alternating which
build went first. Each run started a new process without a warmup and
published one k28 strength-2 group to a Linux RAM drive. The 5800X used the native CUDA
package with a 23,200 MiB host limit. The 5950X used the SYCL package
with a 16,900 MiB limit. Both ran the native CPU plotter.

Peak process RAM stayed near 14.08 and 9.77 GiB respectively. The files
occupied another 9.22 and 5.54 GiB. Every file matched its counterpart
byte for byte, with full proofs sampled on the first pair per machine.
Checks ran outside the timer. To repeat the [group test](../verify-and-bench.md#time-a-group-of-ten),
use `--devices cpu`. The example checksum applies to ten members.

### December 30 EPYC 7542

On a 32-core EPYC 7542, automatic scheduling ran four CPU workers and
averaged **7.98 s/plot** combined. Each worker finished a plot every
30.2 to 32.6 s. A CPU-only group of ten took **124.66 s** to publish,
or 12.47 s per member.

| Job | Workers | Result | Peak resident RAM |
|---|---:|---:|---:|
| `bench -d cpu -n 4` | 4 (automatic) | 7.98 s/plot | 18.2 GiB |
| `plot --group-members 10 -d cpu` | automatic | 124.66 s/group | 14.2 GiB |

Both used the 0.19.0 native CUDA release on Linux at k28 and strength
2, with 64 threads, 220 GiB of RAM and output to a RAM drive. The
benchmark measured 13 plots after one warmup per worker. The group is
one job, timed from process start through publication. Peak resident
memory excludes the RAM drive.

`bench -d cpu --cpu-workers max` did not complete on this host in 0.19.0. It
admitted 64 workers at 214.4 GiB of the 215.4 GiB available while the
output also went to RAM, and 54 plots failed to allocate. On 0.19.0,
write to a disk or reduce `--max-host-ram` to leave room for output.
Newer builds [include RAM-disk output in worker selection](../verify-and-bench.md#compare-two-runs).

### CPU plotting with a 3 to 4 GiB allowance

The Ryzen 9 5950X needed three passes at 3 GiB. At 3,456 MiB it
finished each member in two passes. At **3.75 GiB** one pass was enough.
This was the fastest setting on this CPU in this test. Leave RAM
management on automatic unless you need to reserve memory for other work.

| `--max-host-ram` | CPU threads | Passes | Seconds per plot | Peak resident RAM |
|---|---:|---:|---:|---:|
| `3GiB` | 16 | 3 | 22.93 | 2,870 MiB |
| `3456MiB` | 16 | 2 | 16.43 | 3,344 MiB |
| `3584MiB` | 24 | 2 | 16.07 | 3,417 MiB |
| `3840MiB` | 16 | 1 | 10.62 | 3,837 MiB |
| `4GiB` | 16 or 24 | 1 | 11.00 | 3,932 MiB |

These December 21 runs used `bench` on Linux with the native CUDA
executable and **only the CPU selected**. Each process generated one
warmup plot, then ten measured k28 strength-2 plots. Times include
writing each single-member file to RAM. They exclude disk latency,
network transfers and group assembly. Peak resident memory includes the
runtime and allocator and excludes the RAM filesystem. No run used swap.
At 4 GiB the plotter tried 16 physical cores for two plots and used 24
threads for the other eight.

To repeat the test, choose an existing directory with enough space for
the output. Change `3GiB` to any of the limits above. The benchmark
removes its synthetic files when it finishes.

```bash
xchplot2 bench -d cpu --cpu-workers 1 -k 28 -s 2 -n 10 --warmup 1 --max-host-ram 3GiB --phase-timing on -o /mnt/plots
```

#### Comparing the CPU generator at 3 GiB

With the same standalone reference writer as the earlier four-thread
test below, the 16-thread implementation cut the average from **61.94 to
28.19 seconds** per member. That includes 24.33 seconds for generation
and sorting and 3.86 seconds for writing. The reference writer takes
longer than the parallel writer used by `bench`.

Each reference member ran in a fresh process under a 3 GiB address-space
limit. Peak resident RAM was 2,790 MiB. The output needed about 956 MiB
on a RAM filesystem. All ten files matched their reference digests, and
the first member passed full proof checks. See [CPU memory allowances](../development/cpu-memory.md#how-much-memory-to-allow).

### December 26 CPU memory reuse

Reusing memory across passes reduced the number of pages Linux had to
map during generation. Peak RAM stayed close to the earlier build.

| Worker limit | Passes | Minor page faults before → after | Seconds per member before → after |
|---|---:|---:|---:|
| 3 GiB | 3 | 2.04 million → 1.05 million | 31.07 → 29.90 |
| 3,456 MiB | 2 | 1.65 million → 1.01 million | 20.74 → 20.61 |

Each value averages four runs per build on a shared Core Ultra 7 270K
Plus with eight threads. Each fresh `batch` process wrote one k28
strength-2 member to RAM. Every file matched the pinned digest. Minor
faults require no disk read. The timing advantage reversed in one of
the two comparisons at each limit, so allow for other workloads when
estimating how long a job will take.

### December 26 automatic CPU worker count

With 6,912 MiB for two k28 strength-2 members, one worker had enough
RAM to generate each member in one pass. Forcing two workers split
the same RAM and required two passes per member.

| `--cpu-workers` | Workers × threads | Seconds per member |
|---|---:|---:|
| `auto` | 1 × 8 | 8.09 |
| `2` | 2 × 4 | 14.89 |

Both settings used the same build on a shared Core Ultra 7 270K Plus.
Each average covers two `batch` runs on Linux with only the CPU selected.
Times include startup and writing both files to RAM. All files matched
the previous build's output. The previous build also chose one worker
for this batch. Leave the [worker count](../hardware.md#cpu-worker-count-and-numa)
on `auto` unless you've measured a faster choice for your workload.

### December 20 CPU plotting under 3 GiB

For a CPU compute worker that cannot fit dense tables, replay trades
extra work for **37% lower peak resident memory** than the direct layout
in this test. Leave RAM management on automatic when speed matters.

| Ryzen 9 5950X, four threads | Direct | Replay |
|---|---:|---:|
| Process address-space limit | 5 GiB | 3 GiB |
| Mean generation and sorting | 21.54 s | 58.08 s |
| Mean write | 3.89 s | 3.87 s |
| Mean time through writing | 25.43 s | 61.94 s |
| Fastest to slowest | 25.37–25.50 s | 61.81–62.11 s |
| Peak resident RAM | 4,421 MiB | 2,773 MiB |

These are ten different k28 strength-2 members per layout, each in a
fresh Linux process. The standalone CPU test used a RAM filesystem and
alternated which layout ran first. All ten pairs had matching file
digests. Neither layout used swap or disk scratch. The output file was
outside the process limit. These times exclude proof verification,
network transfer and multi-member assembly. The regular `bench` command
uses a different writer. See the [fixed reference test and memory allowances](../development/cpu-memory.md#can-one-k28-member-fit-in-3-gib).

On a Core Ultra 7 270K Plus, the broker, worker and client shared a
**3.25 GiB Linux memory limit** with swap disabled. The broker assigned
two members one at a time. The worker delivered both over the local pool
connection in 168.44 seconds. The process peaked at 2,799 MiB of resident
RAM. The packed bytes matched the ordinary generator. This test ended at
delivery, before group assembly.

On a **1 GbE link**, the Ryzen sent the same two packed members over
SSH in 73.30 seconds with direct tables and 170.56 seconds with replay,
including generation. The first GiB took about 9.2 seconds to transfer
in either run. Both streams matched the reference digest. This single
pair of runs used four threads and no plot files. It measures worker
generation, packing and transfer, excluding the pool protocol, assembly
and publication.

### December 20 CPU worker delivery

A CPU worker now sends each packed member before generating the next
one. On a Ryzen 9 5950X, this cut the wait for the first member by
**52%** and reduced peak worker RAM by **about 2 GiB** for a two-member
request.

| Two k28 members, strength 2 | Before | With compact delivery |
|---|---:|---:|
| First member ready to send | 38.51 s | 18.42 s |
| Both payloads delivered | 40.74 s | 38.07 s |
| Peak resident memory | 6,472 MiB | 4,433 MiB |

This Linux comparison used four CPU threads and an 8 GiB worker
allowance. Each version ran twice, in opposite orders, with no warmup.
Times are means. Memory is the highest process peak in either run.
An in-process receiver hashed the boundaries and packed words. All
four runs delivered identical data. These times exclude network transfer,
group assembly and publication.

**What happens when the receiver is slow?** In a separate test on a
Core Ultra 7 270K Plus, a second process read the same two members
through a local pipe capped at 100 MiB/s. The worker released memory
as the receiver read the data. Its resident memory fell from 1,118 MiB
to 110 MiB during the first GiB of delivery. The full payload matched
the earlier runs. See [how CPU workers use RAM](../development/cpu-memory.md).

### December 16 CPU memory comparison

Use this comparison to decide how much RAM to leave for a CPU worker.
At k28 strength 2, a **4 GiB** allowance selects dense tables. The
earlier build could use eight threads at this limit. The updated
build can use up to 24. At **5 GiB**, both used direct tables on all
four machines. See [how the tables fit](../development/cpu-memory.md).

Each Linux machine ran the native CUDA executable with **only the CPU
selected**. Each run published ten individual plots to RAM after one
excluded warmup. Timing includes writing the files and excludes disk
latency and multi-member assembly. The thread count is the maximum
available to the process. The plotter also tried using one thread per
physical core where applicable.

Each average covers two ten-plot runs per build. The second comparison
reversed the order. Peak RAM is the highest resident memory of the
whole process across the two runs. It excludes the files on the RAM
drive. No swap use was observed in these processes.

#### 4 GiB per worker

| CPU | Logical CPUs | Earlier (s/plot) | Updated (s/plot) | Earlier peak (GiB) | Updated peak (GiB) |
|---|---:|---:|---:|---:|---:|
| Core Ultra 7 270K Plus | 24 | 10.442 | 6.962 | 4.09 | 3.80 |
| Ryzen 9 5950X | 32 | 14.924 | 11.405 | 4.22 | 3.84 |
| Ryzen 5 7500X3D | 12 | 13.616 | 12.772 | 3.93 | 3.72 |
| Ryzen 7 5800X | 16 | 14.365 | 14.106 | 3.98 | 3.75 |

The largest reductions in time were on the two CPUs that could use
24 threads. On the Core Ultra, the updated runs averaged 7.85 and
6.07 s/plot, compared with 11.39 and 9.50 previously. These machines
were shared with other work. The 1.8% change on the 5800X is small
enough that a different workload could reverse it.

#### 5 GiB per worker

| CPU | Logical CPUs | Earlier (s/plot) | Updated (s/plot) | Earlier peak (GiB) | Updated peak (GiB) |
|---|---:|---:|---:|---:|---:|
| Core Ultra 7 270K Plus | 24 | 6.543 | 6.816 | 4.63 | 4.49 |
| Ryzen 9 5950X | 32 | 11.806 | 11.251 | 4.68 | 4.55 |
| Ryzen 5 7500X3D | 12 | 11.564 | 11.658 | 4.61 | 4.47 |
| Ryzen 7 5800X | 16 | 13.150 | 12.781 | 4.63 | 4.51 |

Direct tables used less peak memory on all four CPUs. The 5950X and
5800X finished faster. The 7500X3D took 0.8% longer. On the Core Ultra
the first run took 7.12 s/plot against 6.53 previously. The repeat
took 6.51 against 6.56. Allow for that variation when comparing small
differences between the two RAM limits.

#### Repeating the comparison

Choose an existing output directory. Run this command, then repeat
with `5GiB` in the same directory. Check `tables=dense` or
`tables=direct` and `lanes` in the timing output.

```bash
xchplot2 bench -d cpu --cpu-workers 1 -k 28 -s 2 -n 10 --warmup 1 --max-host-ram 4GiB --phase-timing on -o /mnt/plots
```

### December 13 CPU comparison

Use `--cpu-workers 1` to measure one worker. To see how much a machine
can produce with spare RAM, repeat with `--cpu-workers auto`. Multiple
workers can finish more plots per hour even if each plot takes longer.

```bash
xchplot2 bench --devices cpu --cpu-workers 1 -k 28 -s 2 -n 10 --warmup 1 -o /mnt/plots
```

The December 13, 2026 comparison used the SYCL build's native C++ CPU
generator on Linux. Each run below used one worker, ten measured plots
after one warmup, RAM output and no GPU plotting. The updated generator
batches more hashes on CPUs with VAES and counts several sorting digits
in one pass.

| CPU | Logical CPUs available | Earlier (s/plot) | Updated (s/plot) | Updated range (s) |
|---|---:|---:|---:|---:|
| Core Ultra 7 270K Plus | 24 | 6.758 | 6.000 and 5.904 | 5.883–6.090 |
| Ryzen 5 7500X3D | 12 | 13.178 | 10.481 | 9.744–13.478 |
| Ryzen 9 5950X | 32 | 12.216 | 12.040 | 11.306–14.593 |
| Ryzen 7 5800X | 16 | 15.045 | 12.979 | 12.518–14.289 |

On the Core Ultra, the earlier build ran between two runs of the
updated build under the same 14 GiB RAM limit. Its slowest plot took
10.872 s. The updated build used larger working sets for the CPU cache
and avoided requesting large memory pages when too few were free.

An earlier ten-plot run on the Ryzen 9 5950X with one worker averaged
**11.811 s/plot** (11.124–14.460 s). The later comparison above used
the same 24 GiB host RAM limit.

**Automatic worker selection** helped most on the Ryzen systems with
room for two workers. Both started 22 plots, including one warmup per
worker. The timing window with both workers active covered 19 completions.
The rates below measure combined output.

| CPU | Host RAM limit | Workers | Seconds per plot |
|---|---:|---:|---:|
| Ryzen 9 5950X | 24 GiB | 2 | 9.685 |
| Ryzen 7 5800X | 42 GiB | 2 | 10.970 |

On the 5800X, running four workers took **11.727 s/plot**. Even when RAM
allows more workers, they can compete for the same CPU cache and memory
bandwidth.

### k28 matching and automatic CPU placement

Two Linux machines took about 10% less time per completed plot with the
updated CPU generator. It keeps each thread's writes close together in
memory and looks up the first matching row directly. The CPU tuner compares
each new setting with the fastest one it has confirmed.

| CPU | Before (s/plot) | After (s/plot) | Time saved | Peak process RAM, before → after |
|---|---:|---:|---:|---:|
| Ryzen 7 5800X | 16.116 | 14.487 | 10.1% | 7.86 → 7.99 GiB |
| Ryzen 9 5950X | 13.211 | 11.909 | 9.9% | 7.89 → 8.08 GiB |

On December 11, 2026, a CPU-only test called the production generator and
file writer directly. Both versions used the same plot IDs and gave one
worker access to all logical CPUs. Each average covers ten k28 strength-2 plots
after one warmup, including tuning, compression and publication of
single-member files to Linux tmpfs. Both hosts used the `madvise` policy
for transparent huge pages.

The 5800X finished the run using all 16 logical CPUs. The 5950X finished
using 16 of 32, one thread per physical core. See
[CPU worker count and NUMA](../hardware.md#cpu-worker-count-and-numa)
to check which settings your machine uses.

### Four-machine CPU comparison with RAM output

#### December 12, 2026

Each Linux host ran the same xchplot2 0.15.1 development build for SYCL.
The native C++ plotter used one CPU worker with automatic tuning. Each
average covers ten k28 strength-2 publication intervals after one excluded
warmup, including compression and writing single-member files to tmpfs.
CPU and GPU tests ran separately on each host.

| CPU | Logical CPUs available | Mean (s/plot) | Fastest interval (s) | Slowest interval (s) |
|---|---:|---:|---:|---:|
| Core Ultra 7 270K Plus | 24 | 7.148 | 6.703 | 10.407 |
| Ryzen 7 5800X | 16 | 14.234 | 13.515 | 16.068 |
| Ryzen 9 5950X | 32 | 12.332 | 11.613 | 15.147 |
| Ryzen 5 7500X3D | 12 | 13.535 | 12.852 | 16.227 |

#### December 11, 2026

The SYCL distribution’s native C++ CPU plotter ran
one worker on each Linux host with automatic CPU tuning. Each result averages
ten publication intervals after one excluded warmup. The time includes
compression and publication of k28, strength-2 single-member files to tmpfs.
Only CPU devices were selected. The Ryzen 7 5800X host was running a Chia node
with farming stopped.

| CPU | Logical CPUs available | Seconds per plot | Fastest–slowest interval | Peak process RAM |
|---|---:|---:|---:|---:|
| Core Ultra 7 270K Plus | 24 | 7.372 | 7.21–7.81 s | 7.88 GiB |
| Ryzen 7 5800X | 16 | 17.723 | 17.03–20.23 s | 7.87 GiB |
| Ryzen 9 5950X | 32 | 14.016 | 13.72–15.73 s | 7.89 GiB |
| Ryzen 5 7500X3D | 12 | 17.724 | 16.63–21.89 s | 7.86 GiB |

Peak RAM is the plotting process’s maximum resident set size.
[CPU placement and memory use](#cpu-placement-and-fragment-export-on-the-ryzen-9-5950x)

### December 11 workstation rerun

The Intel Core Ultra 7 270K Plus used one native C++ CPU worker with
access to all 24 logical CPUs. Each pass timed ten completed single-member
k28 strength-2 plots after one warmup, including compression and publication
to Linux tmpfs. GPU devices were hidden from the plotting process.

| Run | Seconds per completed plot | Fastest–slowest interval | Peak process RAM |
|---|---:|---:|---:|
| First pass | 7.631 | 7.327–7.852 s | 7.88 GiB |
| Repeat | 6.931 | 6.879–6.979 s | 7.89 GiB |

The final measured file from each run passed full proof verification on the CPU.

### Batched CPU lookups on six cores

The CPU plotter now checks eight targets together before writing
matching queries. It also calculates the starting row of a block once
and reuses it for later writes. Together these changes cut time per
completed plot by 5.9% compared with batched queries alone. Both
distributions use the same CPU code.

| CPU lookup method | Seconds per completed plot | Fastest–slowest interval | Peak process RAM |
|---|---:|---:|---:|
| One query at a time | 23.376 s | 23.209–23.518 s | 7.83 GiB |
| Batched queries | 22.429 s | 22.325–22.575 s | 7.83 GiB |
| Batched queries, batched target checks and cached row offsets | 21.103 s | 21.011–21.567 s | 7.80 GiB |

On December 11, 2026, a Ryzen 7 5800X ran the native CUDA distribution
with the GPU hidden. One low-priority CPU worker used six physical
cores. Each average covers ten k28 strength-2 plots after one warmup,
including compression and publication to Linux tmpfs. The full-machine
runs above used different CPU allowances.

A shorter comparison on the same day used the SYCL distribution’s CPU
worker on 12 efficiency cores of the Core Ultra 7 270K Plus. With the
same plot settings and RAM output, the average fell from **11.27 to
10.50 seconds per plot**. Each version completed one warmup and three
measured plots. Other applications were running on this workstation.

### Ten-plot CPU benchmark

On a shared Intel Core Ultra 7 270K Plus, the main CLI ran
`xchplot2 bench -k 28 -s 2 -n 10 --warmup 1 --devices cpu` on the local
filesystem. Each version used one worker with all 24 CPU lanes. Each run
published one warmup file, then measured ten more single-member plot files.

| CPU generator | Seconds per completed plot | Fastest–slowest interval | Peak process RAM |
|---|---:|---:|---:|
| Before | 13.21 | 11.57–15.42 s | 7.97 GiB |
| With per-lane block reservations and a target bitmap | 8.20 | 8.08–8.36 s | 7.69 GiB |

Reserving consecutive table blocks lets each lane write to nearby pages.
An exact bitmap lets the matcher skip storing queries whose target is absent
from the right-hand table. The shared CPU generator also serves grouped plots
and compute workers. These timings include compression and publication of
ordinary plot files. A `fill` job also has to assemble and publish its groups.

Four Linux systems ran the same k28, strength-2 workload with
`--devices cpu --cpu-workers 1`. Each published one warmup and ten measured
plots. The CPU worker used all logical CPUs available to the process.
The Ryzen 7 5800X was also running the farm.

| CPU | Logical CPUs | Output filesystem | Seconds per completed plot | Fastest–slowest interval | Peak process RAM |
|---|---:|---|---:|---:|---:|
| Core Ultra 7 270K Plus | 24 | Local disk | 7.97 | 7.88–8.11 s | 7.70 GiB |
| Ryzen 5 7500X3D | 12 | Local disk | 16.40 | 16.35–16.48 s | 7.65 GiB |
| Ryzen 7 5800X | 16 | tmpfs | 17.69 | 17.51–17.88 s | 7.67 GiB |
| Ryzen 9 5950X | 32 | tmpfs | 22.42 | 22.32–22.61 s | 8.85 GiB |

The Ryzen 9 5950X has 16 physical cores. With the same binary and RAM
destination, allowing one thread on each physical core brought the ten-plot
average down to **15.58 s/plot** (15.48–15.72 s). This Linux host had
transparent huge pages set to `always`. Disabling them for the benchmark
process alone brought the same 16-core run to **14.43 s/plot**
(14.36–14.53 s). A shorter two-plot check with all 32 threads and small
pages averaged 16.29 s/plot. The system recorded zero swap I/O during
these comparisons.

On the Core Ultra workstation, cpos v0.3.0 with `-d cpu -t 24 -g 1`
averaged 16.94 s/plot (16.19–18.19 s) and reached 7.31 GiB resident.
Both plotters used local Btrfs and wrote eleven k28, strength-2 files.
The interval from the first completed file to the eleventh gives ten
measured plots. xchplot2's 7.97 s/plot was about 2.1 times the throughput.

On the same workstation and Btrfs destination, the RTX 4090 averaged
2.09 s/plot with xchplot2 (main) and 7.21 s/plot with cpos v0.3.0
(`-d cuda -g 1`). Each run wrote one warmup and ten measured single-member
files. The GPU had 16.3 GiB free before the comparison. Full proof checks
passed on a sample from each run.

### CPU placement and fragment export on the Ryzen 9 5950X

The Linux SYCL build ran one CPU worker at k28, strength 2, with output and
scratch on tmpfs. Linux transparent huge pages were set to `madvise` for this
comparison. Each run published one warmup file and ten measured files.
The elapsed time spans those ten publications, and peak RAM covers the
whole process, including warmup.

| Process CPU mask | Plotter | Seconds per completed plot | Elapsed for ten plots | Peak process RAM |
|---|---|---:|---:|---:|
| All 32 logical CPUs | Previous | 16.55 | 165.54 s | 8.94 GiB |
| All 32 logical CPUs | Updated | 14.01 | 140.07 s | 7.89 GiB |
| One CPU per physical core (16) | Previous | 14.84 | 148.40 s | 7.74 GiB |
| One CPU per physical core (16) | Updated | 13.80 | 137.96 s | 7.90 GiB |

With all CPUs available, the updated generator tried each mask twice and
then used the 16 physical cores for every remaining plot. The fixed-mask
runs kept placement the same for both versions. The updated writer gathered,
sorted and compressed the final fragments in bounded ranges. All four runs
used the system page policy and recorded zero swap I/O. Fixed-input k28
and k22 strength-2 plots and a k18 strength-8 plot matched the independent
reference files and passed full-proof verification.

In a repeat with all 32 CPUs available, the previous build averaged
**16.68 s/plot** and the final build **14.07 s/plot**. Each wrote one
warmup and ten measured files to RAM. Peak process memory fell from
8.97 to 7.87 GiB. The final build selected the 16 physical cores after
the comparison. Both placements produced the same fixed k28 reference
file, which passed full-proof verification.

On a Ryzen 7 5800X, exporting the sorted fragments of one fixed k28 member
in ranges took 0.79 s with 16 logical CPUs, compared with 1.53 s for
collecting the whole member. With eight physical cores, the same step took
0.93 and 1.71–1.72 s respectively. Each setting ran twice, in reversed
order. Compact packing took 2.16–2.21 s in all eight runs and produced
identical output. These timings cover two steps before publication.

### Batched CPU matching

Both versions plotted the same k=28, strength-2 members on four pinned
E-cores of a shared Core Ultra 7 270K Plus. Timings include compression,
writing and publication, from process launch through successful exit.

| Completed job | Original native generator | Batched CPU matching | Peak RAM with batched matching |
|---|---:|---:|---:|
| One member | 36.93 s/member | 28.52 s/member | 7.85 GiB |
| Two members in one group | 40.41 s/member | 33.60 s/member | 8.96 GiB |

The single-member times are medians of three runs per version. Individual
runs took 36.91–37.75 seconds before and 28.29–29.81 seconds after. Each
two-member group used automatic construction, a 12 GiB limit and one
destination. Whole-group times were 80.83 and 67.19 seconds. Both groups
matched the independent pos2-chip file byte for byte.

In a separate k=28 run, generation took 27.21 seconds before the writer.
Building and probing the match indexes, evaluating candidate pairs and
writing their output rows accounted for 19.62 seconds. Exporting and
sorting the final fragments took 1.49 seconds.

In a separate fixed-input test on all 24 lanes of this processor, the
existing right-row match index generated and sorted all k28 strength-2
fragments in 7.77–9.72 s. The timer stopped before compression or file I/O.
Two contiguous-index variants took 9.10–9.70 s and 9.69–10.18 s. Each
ran twice with the build order reversed. All six outputs matched.
Neither variant showed a repeatable gain, so the CPU plotter retains
its existing index.

On a shared Ryzen 9 5950X running Windows, two k=28 runs per version took
61.25–62.05 seconds before and 47.85–47.93 seconds after. These times
include the SSH invocation. Both versions used four threads at below-normal
priority, published the same file and used zero scratch bytes.

### Initial native CPU measurements

On November 24, 2026, four pinned E-cores on a shared Core Ultra 7 270K Plus
published a k=28, strength-2 member through the ordinary batch writer.
Timing starts at process launch and ends at successful exit. The two builds
contain the same C++ member generator. Each row is one run.

| Build | Peak process RAM | Seconds per published member |
|---|---:|---:|
| SYCL/AdaptiveCpp | 7.85 GiB | 38.47 |
| CUDA-only | 7.84 GiB | 36.83 |

The native and reference generators produced the same SHA-256 across all
268,498,840 sorted fragments, including duplicates. Both 1,002,771,036-byte
files matched the independent reference byte for byte and passed full-proof
checks. A two-member k=28 group using automatic
construction, four threads and a 12 GiB RAM budget took 80.95 seconds through
process exit, or 40.48 seconds per member. Its file matched the independent
two-member reference and passed 145 full-proof checks.

The k=22 file also matched on Linux and Windows.
The Windows grouped CPU path published the same k=28 file using four threads
and RAM-only construction in 51.20 seconds on a different shared host.

On a Ryzen 7 5800X with an RTX 3070, the harvester had 17,886 plots loaded.
Twelve k=24, strength-2 members went to one separate test HDD with four
host cores available to each batch. Elapsed time includes publication.

| Devices | Whole job | Seconds per member | Members completed by CPU / GPU |
|---|---:|---:|---:|
| CPU | 38.51 s | 3.21 | 12 / 0 |
| GPU | 11.05, 11.12 s | 0.92–0.93 | 0 / 12 |
| CPU and GPU | 9.35, 9.31 s | 0.78 | 2 / 10 |

Every job published the same twelve files. With the previous cold-start
estimate the CPU stood down for all twelve members. On a shared RTX 4090
workstation, the updated scheduler left a two-member k=24 job to the GPU.
It finished in 0.63 seconds and both files matched.

On the shared Core Ultra 7 270K Plus workstation, a 24-plot k26,
strength-2 queue finished in 12.69 and 10.19 seconds with the RTX 4090
alone. With the CPU also eligible, it finished in 8.85 and 11.00 seconds.
Each mixed run assigned 23 plots to the GPU and one to the CPU. The runs
alternated GPU, mixed, mixed, GPU. A sampled file from each run passed full
proof verification.

## CPU plotting memory experiment

On Linux, each variant published the same k=28, strength-2 member using
four pinned E-cores on a shared Core Ultra 7 270K Plus. The three C++
variants used the same writer and publication path in a test harness.
Each row is one run through process exit.

| CPU generation path | Peak process RAM | Seconds per published member |
|---|---:|---:|
| Upstream final fragment vector copy (former standalone path) | 12.13 GiB | 43.43 |
| Move the fragment vector (former grouped and pooled path) | 10.13 GiB | 42.93 |
| Move the vector and release unused table pages before export (prototype) | 8.13 GiB | 42.94 |
| cpos v0.3.0, normal CPU plot and group writer | 7.28 GiB | 58.18 |

The cpos generator reused seven arrays of 32-bit words across plotting
stages. Its separate 16 GiB scratch reservation is virtual address space.
The RAM column measures peak resident memory for each process.

All three C++ files matched byte for byte. The cpos file differed only
in its memo. All four passed full-proof checks. At k=22, nine interleaved
runs per variant measured two independent timing improvements. Skipping
eager zeroing of the table arena reduced median time from 0.602 to
0.574 s/member. Reserving matched-output space in batches took
0.572 s/member. Their combined effect and their k=28 timings are unmeasured.

## Farm planning on one CPU core

Once an automatic k28 layout meets the farming limits, the planner can
skip alternatives that would store fewer members. It checks independent
drives in file order. When only one file in a set can qualify for a lookup,
the largest one sets the cost bound. The planner still checks each recorded
group size and counts every member.

| Modeled farm | Plan before | Plan after | 100 updates before | 100 updates after |
|---|---:|---:|---:|---:|
| 16 HDDs | 8.41 ms | 0.29 ms | 62.83 ms | 0.42 ms |
| 64 drives, one SSD in four | 664 ms | 51.19 ms | 229 ms | 1.52 ms |
| 64 HDDs with replot limits | 649 ms | 2.92 ms | 273 ms | 2.08 ms |
| 256 HDDs | 1,906 ms | 7.01 ms | 1,041 ms | 7.01 ms |

These are median CPU timings from three runs per version on one efficiency
core of a Core Ultra 7 270K Plus on December 11, 2026. The synthetic k28,
strength-2 farms used 18 TB drives, or approximately 10–18 TB for the mixed
farm. The model allowed 32 harvester cores, 32 lookup workers and 16 GiB of
reader RAM. Each update changed the last group on one drive and reassessed
the farm. Both versions chose the same layouts and reported the same
farming costs.

The table excludes drive discovery and filesystem checks. A separate
end-to-end `plan` test used 64 empty directories on one local filesystem
with a shared 1 TiB budget, CPU plotting selected and monitoring and
network compute off. Median time over five runs per version fell from
93 ms to 43 ms, including startup and JSON output. Only the planning
memory estimate changed. Neither test generated plots.
