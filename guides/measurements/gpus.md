# GPU plotting measurements

These experiments measure current-format generation and publication. Each section identifies the device, tier, number of members and conditions for its comparison.

[Benchmark overview and method](../../BENCHMARKS.md) · [Run a benchmark](../verify-and-bench.md#benchmark-a-device)

## December 13 RTX 4090 tier comparison

Automatic selection chose Pool. The table shows one native CUDA GPU worker
on an RTX 4090 with 24 GiB of VRAM and a Core Ultra 7 270K Plus. Each
Linux run wrote ten k28 strength-2 single-member plots to RAM after one
excluded warmup. The host RAM limit was 14 GiB. CPU plotting and disk
spill were off. The desktop shared the GPU during these runs.

| Tier | Mean (s/plot) | Shortest–longest interval (s) |
|---|---:|---:|
| Pool (auto) | 0.956 | 0.936–0.979 |
| Plain | 1.165 | 1.146–1.183 |
| Compact | 1.414 | 1.403–1.430 |
| Minimal | 2.994 | 2.907–3.486 |
| Tiny | 3.600 | 3.501–3.663 |

An earlier native CUDA run averaged **0.951 s/plot** on Pool
(0.939–0.962 s) and another averaged **1.164 s/plot** on Plain
(1.156–1.174 s). Both used the same ten-plot workload as the table.

Tiny previously averaged **4.052 s/plot** in a ten-plot run on the
same machine. The updated CUDA pipeline sorts larger partitions and
overlaps transfers in opposite directions. These times measure steady output. A farm fill also
has to assemble each group and publish it on the destination drive.

## December 13 RTX 3070 comparison

**Leave tier selection on auto for the fastest result.** If another
application needs the GPU, set `--max-vram` to limit how much xchplot2
can use. Tiny averaged 7.117 s/plot at just over 1 GiB of peak VRAM.

| Tier | Earlier (s/plot) | Updated (s/plot) | Updated range (s) | Peak VRAM before → after (MiB) |
|---|---:|---:|---:|---:|
| Pool (auto) | 4.425 | 3.405 | 3.371–3.455 | 7,356 → 7,356 |
| Plain | 4.994 | 3.870 | 3.813–3.916 | 7,436 → 7,360 |
| Compact | 6.638 | 4.136 | 4.071–4.183 | 5,268 → 6,328 |
| Minimal | 15.640 | 5.696 | 5.648–5.735 | 3,670 → 3,662 |
| Tiny | 23.220 | 7.117 | 6.885–7.199 | 1,148 → 1,134 |

Each run on December 13, 2026 used the native CUDA build on Linux with
one 8 GiB RTX 3070. The table shows ten k28 strength-2 single-member
plots published to RAM after one excluded warmup. CPU plotting was off
and the worker had a 24 GiB host RAM limit. Peak VRAM is the largest
observed drop in driver-reported free memory.

Compact used spare VRAM to speed up matching. The extra memory is
optional. With less headroom, the plotter can still run Compact without
that extra workspace.

### Publishing a group on the RTX 3070

With [generation overlap](../construction.md), a CPU worker hashes a
completed member for recovery while the GPU generates the next member.
The table includes assembly and publication to RAM.

| Tier | Members | Sequential (s/group) | Overlapped (s/group) | Overlapped (s/member) |
|---|---:|---:|---:|---:|
| Compact | 4 | 30.13 | 26.79 | 6.70 |
| Compact | 6 | 43.83 | 38.48 | 6.41 |
| Tiny | 4 | 44.17 | 41.79 | 10.45 |

Each row compares a single pair of `batch` runs on the same k28
strength-2 group with compact member storage and phase timing enabled.
The output files matched in each pair.

## RTX 4090 matching at k28

On December 11, 2026, an RTX 4090 on Linux (driver 620.85.02) wrote
single-member k28 plots to tmpfs. Each entry is the **average seconds per
completed plot** over ten plots after one warmup, including compression and
publication. Lower is faster. CPU plotting was off, host RAM was capped at
24 GiB and automatic spill was disabled. The desktop remained in use.

| Native CUDA tier | Strength | Before | After |
|---|---:|---:|---:|
| Pool (auto) | 2 | 1.733 | 1.055, 1.058 |
| Pool (auto) | 3 | 2.400 | 1.801 |
| Plain | 2 | 2.360 | 1.812 |
| Compact | 2 | 3.519 | 3.147 |
| Minimal | 2 | 8.733 | 7.825 |
| Tiny | 2 | 11.982 | 11.786 |

The strength-2 Pool runs used the updated build, then the original, then
the updated build again. Plain and Compact used three output slots. Minimal
automatically selected two slots before and three after, so the Minimal
difference includes the effect of buffering. Tiny used one slot in both
runs, with the original build tested first. The Tiny intervals overlapped
(11.89–12.24 s before and 11.61–12.10 s after). An earlier run using
automatic buffering had one slot before and three after, and averaged
12.835 and 13.005 s/plot respectively. Expect a smaller, less consistent
change on Tiny than on Pool.

For each stage, the matcher uses a direct lookup if it fits inside the
existing GPU memory budget. Stages with less space search a smaller index
of key prefixes. Compact and Minimal now collect results in smaller batches
at k28 to leave room for more direct lookups.

To compare on your own GPU, keep the output filesystem, tier and other
GPU activity the same across runs. Replace `gpu0` and the path as needed.

```bash
xchplot2 bench -k 28 -s 2 -n 10 --warmup 1 --devices gpu0 --cpu-workers off \
  --tier auto --max-host-ram 24G --no-auto-spill -o /dev/shm
```

For the matched Tiny comparison, replace `--tier auto` with
`--tier tiny --drain-slots 1`.

## Direct matching with spare VRAM

The native CUDA build can use spare VRAM to finish a direct lookup
table when a stage would otherwise need a smaller index. The tier
minimum and safety margin stay the same. If you set a tight VRAM limit,
xchplot2 can still use direct lookup in the stages that fit.

On December 11, 2026, the Linux RTX 4090 wrote one warmup and ten
measured k28 strength-2 plots per run to RAM. These averages include
compression and publication. The first build limited matching to the
tier's base memory. The second could use spare VRAM. The host limit was
24 GiB, with CPU plotting and automatic spill off. Plain and Compact
used three output slots and Tiny used one.

| Tier | Before (s/plot) | After (s/plot) |
|---|---:|---:|
| Plain | 1.935 | 1.796 |
| Compact | 3.255 | 3.033 |
| Tiny, first pair | 13.534 | 13.964 |
| Tiny, reverse order | 13.974 | 13.253 |

The two Tiny comparisons point in opposite directions. The desktop
remained in use, and the first comparison overlapped CPU builds. Treat
Tiny's change as inconclusive on this machine.

In separate memory checks, Plain used about 54 MiB of extra VRAM,
Compact used 32 MiB and Tiny used 29 MiB. Minimal already fit its index.
Plain and Compact also produced the reference file at their original
limits with no extra memory.

## Two-GPU native CUDA comparison

On December 11, 2026, each Linux GPU published one warmup and ten measured
k28, strength-2 single-member plots to tmpfs with CPU plotting off. Each
entry is **seconds per completed plot**, including compression and
publication. The RTX 3070 host ran a Chia node with farming stopped. The
RTX 4090 runs finished before its farm recompute service started.

| GPU | Pool (auto) | Plain | Compact | Minimal | Tiny |
|---|---:|---:|---:|---:|---:|
| RTX 4090 | 2.084 | 2.612 | 3.833 | 8.810 | 12.614 |
| RTX 3070 | 7.687 | 8.260 | 9.940 | 19.506 | 27.677 |

Both GPUs selected Pool automatically. Each had a 24 GiB host RAM ceiling,
subject to availability. All scratch stayed in RAM. Tiny used one output
slot. The other tiers chose their own depth. The RTX 4090 Pool, Plain and
Compact entries use a repeat after compilation on the workstation finished. [Matched SYCL results on these GPUs](https://github.com/Jsewill/xchplot2/blob/main/guides/measurements/gpus.md#four-gpu-comparison-after-the-streaming-changes)

### CUDA memory pool experiments on the RTX 4090

Keeping freed CUDA memory pool pages up to the admitted VRAM budget gave
no measured improvement at k28, strength 2. Both builds published one
warmup and ten measured plots to RAM with physical VRAM checks enabled.

| Tier | Current allocator, s/plot | Retain freed pages, s/plot |
|---|---:|---:|
| Plain | 2.604 | 2.634 |
| Compact | 3.815 | 3.820 |

### Deferring CUDA synchronization

A second experiment tried releasing idle pages before waiting for the GPU
to finish using memory. Each entry averages two ten-plot runs, with the
build order reversed on the second pass. Both machines had farming stopped.

| GPU | Tier | Current allocator, s/plot | Defer the wait, s/plot |
|---|---|---:|---:|
| RTX 4090 | Plain | 2.498 | 2.502 |
| RTX 4090 | Compact | 3.684 | 3.758 |
| RTX 3070 | Plain | 8.254 | 8.256 |
| RTX 3070 | Compact | 9.943 | 9.943 |

On the RTX 4090, both builds still issued eight device-wide waits per
Plain member and ten per Compact member. Time inside those waits outside
recorded GPU work averaged 0.38 and 0.53 seconds per member respectively.
The additional trim calls yielded no repeatable speedup. Both builds
produced the CPU reference plot at the documented VRAM limits on both
GPUs and declined a limit one MiB lower.

To repeat the allocator comparison on a Linux machine with enough RAM,
start each build at `8894beb` on the `cuda-only` branch. Build one copy
unchanged. Apply one patch at a time with `git apply` to build each
prototype. Run the same command on each build, then repeat with
`--tier compact`. [Retain freed pages](../../contrib/experiments/cuda-pool-retain-pages.patch) · [Defer pool synchronization](../../contrib/experiments/cuda-pool-defer-trim.patch)

```bash
xchplot2 bench -k 28 -s 2 -n 10 --warmup 1 --devices gpu0 --cpu-workers off \
  --tier plain --max-host-ram 24G --no-auto-spill --check-vram on -o /dev/shm
```

## December 11 RTX 4090 tier benchmarks

Two passes on a shared Linux workstation with an RTX 4090 and driver
620.85.02 covered all five native CUDA tiers at k28 strength 2. Each run timed ten completed
single-member plots after one excluded warmup, including compression and
publication to tmpfs. CPU plot workers were off. All five tiers kept scratch
in RAM. The host RAM ceiling was 24 GiB, subject to available memory.

To reproduce the Pool run on a Linux machine with enough free RAM, use a
writable tmpfs destination. Verbose output shows which tier and output
buffers the GPU used.

```bash
xchplot2 bench -k 28 -s 2 -n 10 --warmup 1 --devices gpu0 --cpu-workers off \
  --tier auto --max-host-ram 24G --no-auto-spill --verbose -o /dev/shm
```

| Tier | First pass, s/plot | Repeat, s/plot | Peak process RAM, GiB | Sampled GPU memory, GiB | Output slots |
|---|---:|---:|---:|---:|---:|
| Pool (automatic) | 2.127, 2.122 | 1.975, 1.974 | 3.82 | 9.59 | 1 |
| Plain | 2.753 | 2.496 | 7.61 | 7.57 | 3 |
| Compact | 3.994 | 3.666 | 12.05 | 5.50 | 3 |
| Minimal | 8.607 | 8.106 | 14.05 | 3.97 | 3 |
| Tiny | 12.813 | 12.074 | 11.05 | 1.44 | 1 |

Pool ran at the start and end of each pass. Memory figures come from the
first pass and its opening Pool run. GPU memory is the highest process
framebuffer usage sampled during the ten measured plots. Tiny explicitly
requested one output slot. Desktop graphics shared the GPU at times, and a
virtual machine averaged about 1.8 CPU cores during the first Compact run.
The last file of every run passed full CPU proof verification.
[CPU-only results on the same workstation](processors.md#december-11-workstation-rerun)

### Where SYCL and native CUDA spend time

Pool was the fastest tier in both builds on this RTX 4090. A separate
GPU trace used the same k28, strength-2 member and RAM destination.
Each run timed two publication intervals after one warmup. Pool and Tiny
each ran twice per build in opposite orders. The final files matched the
CPU reference SHA-256.

In Pool, the three matching stages took **1.69 s/member** on native CUDA
and **1.26–1.29 s/member** on SYCL. In Tiny, both spent about **1.7 s**
matching. Native CUDA groups each block’s rows by bucket and writes them
to adjacent addresses in host RAM. That operation took **1.09 s/member**
on native CUDA and **12.36–12.40 s/member** with the earlier SYCL implementation’s
per-row writes. Tiny published a plot every **11.93–12.04 s** on native
CUDA and **19.92–19.98 s** on SYCL.
[Comparison across all five shared tiers](https://github.com/Jsewill/xchplot2/blob/main/guides/measurements/gpus.md#where-sycl-and-native-cuda-spend-time)

## Ten-plot RTX 4090 tier comparison at k28 strength 2

On December 10, 2026, a Linux RTX 4090 plotted one warmup and ten measured
single-member files per native CUDA build and tier. The runs wrote to RAM
with a 24 GiB host limit, CPU plotting and disk spill off, and the farm and
desktop active. The table gives seconds per completed plot after warmup.

| Tier | Earlier seconds per plot | Updated seconds per plot |
|---|---:|---:|
| Pool | 3.02 | 2.28 |
| Plain | 3.29 | 3.34 |
| Compact | 4.52 | 4.37 |
| Minimal | 10.44 | 9.05 |
| Tiny | 29.67 | 12.94 |

The matched Tiny runs used two output slots. With automatic sizing, Tiny
used two slots before and three after and took 28.62 → 12.52 s/plot. Plain,
Compact and Minimal used three slots in both builds.

## RTX 4090 output buffer and gather comparison

A separate test measured the native CUDA plotter on a shared RTX 4090 at k28 strength 2. Each build wrote ten measured single-member files to RAM after one warmup. CPU plotting and disk spill were disabled. Tiny used one output slot in both builds, and its second comparison reversed the build order.

| Tier and output buffers | Previous, seconds per plot | Revised, seconds per plot |
|---|---:|---:|
| Pool, three slots | 2.67 | 2.67 |
| Tiny, one slot | 15.08, 14.89 | 14.07, 14.05 |

A build with only the fused T2 gather averaged 2.66 s/plot on Pool. Combining the metadata and Xbits reads removes a kernel launch. In this comparison the full Pool build had the same publication rate rounded to two decimal places.

## Streaming tiers at k28 strength 3

These measurements used a Linux RTX 4090 with a software VRAM limit, the
default buffer and a RAM-backed destination. For each tier, reducing the
limit by one more MiB caused the plotter to decline the job before generating
the member. The published member matched the independent CPU plot. The
sampled column is the change in free device memory reported by the driver.

| Tier | Smallest tested limit that completed, MiB | Sampled device use, MiB |
|---|---:|---:|
| Plain | 7,547 | 7,332 |
| Compact | 5,457 | 5,262 |
| Minimal | 3,897 | 3,696 |
| Tiny | 1,321 | 1,108 |

Display use, farming and other GPU workloads affect the free memory available
to the plotter. A two-member Compact group on the same RTX 4090 previously
refused a 12 GiB host RAM limit. Charging for the single output slot the
group uses let it publish both members in 15.28 seconds at that limit. The
1,991,581,752-byte group matched the independently generated CPU file.

On this workstation, Chia farming shared the 4090 during timing. Four paired
runs of the same Compact input took a median of 6.69 seconds per completed
member before the changes and 6.89 seconds afterward. The new sort took
about 25 ms on the same first table, down from 47 ms. The complete Compact
plot showed no consistent timing advantage in these paired runs.

Minimal and Tiny can also use two CPU threads for the final merge of sorted
fragments. Each pair below changed only that merge. Both builds plotted the
same member with phase timing off, and the second pair reversed their order.
Times include publication to a RAM-backed destination.

| Tier | First pair, seconds per member, before → after | Second pair, seconds per member, before → after |
|---|---:|---:|
| Minimal | 17.84 → 16.63 | 18.39 → 17.64 |
| Tiny | 32.91 → 30.16 | 30.97 → 29.13 |

Tiny now writes third-table matches directly into its pinned host buffer.
At k28 strength 3 this removes a 97.5 MiB temporary allocation and a host
copy of each match. Changing only that step took the same member from
29.63 to 28.80 seconds in one pair and from 33.66 to 27.85 seconds in
the reverse-order pair. Both published the CPU reference bytes. With phase
timing on and the exact Tiny VRAM limit, one pair finished in similar time
and the other took longer as earlier sort stages slowed on the shared GPU.
Peak process RAM and measured GPU memory were essentially unchanged.

## Tiled sorting on native CUDA

Minimal merges sorted pieces of the first table directly into the rows it
uploads to the GPU. In the next two tables, it merges each key and its
position directly into the columns the next stage reads. Tiny uses the
first-table merge and keeps those rows in host RAM.

On an RTX 4090, each run used strength 3, phase timing off and a RAM-backed
destination. The second pair reversed the order of the builds. The k28
Minimal pairs compare the build before all three changes with the finished
implementation. The Tiny pairs measure its first-table change. Each file
matched the independent CPU reference.

| Tier and job | First pair, seconds per completed member, before → after | Second pair, seconds per completed member, before → after |
|---|---:|---:|
| Minimal, one k28 member | 17.04 → 12.31 | 16.83 → 11.81 |
| Tiny, one k28 member | 29.27 → 29.64 | 31.02 → 30.79 |
| Tiny, two-member k26 group (test size) | 8.46 → 7.27 | 7.91 → 7.22 |

In a separate k28 Minimal trace, uploading the same 2 GiB first table took
85 ms in one contiguous transfer. The earlier build took 2.23 seconds for
two strided transfers. On Tiny, both two-member groups finished sooner,
while the single-member k28 timings were within 0.4 seconds in both orders.

## Ten-member groups on the RTX 3070

On December 10, 2026, a Linux RTX 3070 built one ten-member k28,
strength-2 group per build while the farm was running. With the Tiny
streaming tier, the earlier build took 53.23 seconds per newly published
member and the updated build took 41.95 seconds. Both times include all
ten members through durable publication of the `.gplot` file.

Both runs used four CPU threads, a 24 GiB host RAM limit, incremental
construction with compact members, and a RAM-backed destination. They
ran with generation overlap and phase timing off and produced byte-identical
files.

## Native CUDA matching

On December 1, 2026, a shared Linux RTX 4090 built fixed-identity k26
groups before and after the GPU buffer and matching changes. Every run
used incremental construction, compact members, four CPU workers, a 6 GiB
host RAM budget and the same local destination. Times include process
startup and publication of the complete file.

| Strength | Members per group | Paired runs | Earlier seconds per member, median (range) | Updated seconds per member, median (range) |
|---:|---:|---:|---:|---:|
| 2 | 2 | 4 | 1.32 (1.22–1.64) | 1.30 (1.17–1.40) |
| 6 | 1 | 3 | 9.55 (9.34–11.79) | 7.79 (6.94–8.08) |

The two builds ran in interleaved order with phase timing disabled. Other
applications shared the GPU, and the strength-2 timing ranges overlapped.
Each build produced the same bytes for each group and passed full proof
verification. k26 is a test size.

Experiments in akamaya’s fork inspired us to reuse GPU memory between stages
and share matching work across threads. Our native CUDA kernels distribute
candidate pairs within a thread block. At farming size k28, our GPU pool
reuses the inactive radix-sort key column, saving 1,040 MiB. The SYCL backend
also reuses this storage.
[akamaya’s GPU matching and memory experiments](https://github.com/akamaya/xchplot2/blob/b1160084a7767c9484acf3c05f1f427bb539f8c9/README.md#measured-progress) · [Linux Radeon k28 measurements](https://github.com/Jsewill/xchplot2/blob/v0.15.0/BENCHMARKS.md#gpu-matching-with-limited-vram)

A further change reuses table buffers after their final GPU reader. On the
RTX 4090 it reduced the modeled native k28 persistent pool by another
3,096 MiB before the configured VRAM margin. At k26, the measured peak
process VRAM fell by 772 MiB for both the two-member strength-2 group and
the one-member strength-6 group. The shared card had 6,347 MiB available
at k28. Both builds automatically selected Minimal, produced the independent
CPU reference bytes and passed full proof verification at both strengths.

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
