# CPU plotting measurements

Compare CPU-only generation on the same k, strength, output device and worker count. The ten-plot comparison includes the plotting mode, warmup, measured intervals and peak process RAM.

[Benchmark overview and method](../../BENCHMARKS.md) · [Run a benchmark](../verify-and-bench.md#benchmark-a-device)

## Native CPU plotting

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

On December 11, 2026, the SYCL distribution’s native C++ CPU plotter ran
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

Peak RAM is the plotting process’s maximum resident set size. The logical
CPU count is the starting allowance. Automatic tuning can use fewer lanes
during a run. [CPU placement and memory use](#cpu-placement-and-fragment-export-on-the-ryzen-9-5950x)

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

On a shared Core Ultra 7 270K Plus, the CUDA-only CPU batch command
published the same k=28, strength-2 member in 37.03 seconds with the
original native generator and 28.21 seconds with batched matching. Each
build ran once on the same four pinned E-cores. Timing includes process
startup, encoding, writing and publication. Both runs used 7.84 GiB of
peak process RAM and matched the independent pos2-chip file byte for byte.

In a separate fixed-input test on all 24 lanes of a Core Ultra 7 270K Plus, the
existing right-row match index generated and sorted all k28 strength-2
fragments in 7.77–9.72 s. The timer stopped before compression or file I/O.
Two contiguous-index variants took 9.10–9.70 s and 9.69–10.18 s. Each
ran twice with the build order reversed. All six outputs matched.
Neither variant showed a repeatable gain, so the CPU plotter retains
its existing index.

### Initial native CPU measurements

On November 24, 2026, the CUDA-only batch command published a k=28,
strength-2 member in 36.83 seconds at 7.84 GiB peak process RAM, using four
pinned E-cores on a shared Core Ultra 7 270K Plus. The 1,002,771,036-byte
file matched the independent pos2-chip reference and passed full-proof checks.

On a Ryzen 7 5800X and RTX 3070 while farming 17,886 plots, twelve k=24
members took 38.51 seconds CPU-only, 11.05 and 11.12 seconds GPU-only,
and 9.35 and 9.31 seconds together. The mixed runs used four host cores
and one test HDD. The CPU published two members and the GPU published ten,
averaging 0.78 seconds per member across the whole job.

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
