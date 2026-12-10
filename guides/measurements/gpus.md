# GPU plotting measurements

These experiments measure current-format generation and publication. Each section identifies the device, tier, number of members and conditions for its comparison.

[Benchmark overview and method](../../BENCHMARKS.md) · [Run a benchmark](../verify-and-bench.md#benchmark-a-device)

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
