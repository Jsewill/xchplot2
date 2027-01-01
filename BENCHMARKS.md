# Benchmark results

<a name="benchmarks"></a>

These timings show seconds per completed k28 plot at strength 2 on Linux.
Output goes to a RAM drive unless a test specifies another destination.

Lower is faster. For a farm `fill`, compare **seconds per newly published
member**. That includes group assembly, transfers and the wait for the
destination drive. See [timings through group publication](guides/measurements/gpus.md#time-to-publish-a-plot-group)
and [multi-group fills](guides/measurements/gpus.md#december-15-grouped-plotting).

**Sharing an SSD between scratch and output?** On one RTX 3070 system,
cache reuse helped a group of ten much more than a group of 80.
[Compare the two group sizes on a SATA SSD](guides/measurements/gpus.md#december-31-rtx-3070-with-scratch-and-output-on-one-ssd).

**Publishing a group of ten?** Compared with 0.19.0, the development
build cut time per member from **4.46 to 3.70 s** on an RTX 3070 and
from **4.61 to 4.11 s** on an RX 6700 XT.
[Compare RAM-drive results and memory use](guides/measurements/gpus.md#december-30-ram-drive-groups).
With [only six cores of a Ryzen 7 5800X](guides/measurements/processors.md#december-30-cpu-only-groups),
the same group took **14.05 s per member**, down from 15.13 s.

**Plotting while farming?** With a 512 MiB plotting VRAM limit, an
RTX 3070 that was also farming published a two-member group at
**21.47 s/member**. The GPU runtime needs additional memory.
[See the grouped tests and memory limits](guides/measurements/gpus.md#december-22-grouped-plotting-with-limited-vram).

**Short on both RAM and VRAM?** With a 1,536 MiB plotting VRAM limit
and about 1 GiB of host RAM, a change to Tiny reduced time per plot by
13% on native CUDA and 31% on SYCL in
[two single-plot comparisons on an RTX 4090](guides/measurements/gpus.md#december-26-tiny-with-limited-ram-and-vram).

## Single-GPU plotting

### December 31, 2026

With [two ten-member groups queued on an RTX 3070](guides/measurements/gpus.md#december-31-two-queued-groups-on-an-rtx-3070),
median time per published member fell from **3.63 to 3.47 s**.

On an RTX 5090, a CUDA change helped four simultaneous groups more than
one group alone. [See MattHintz’s measurements on an earlier experimental build](guides/measurements/gpus.md#december-31-rtx-5090-on-a-threadripper-pro-9985wx).

### December 30, 2026

For ten separate files, the development build averaged **3.24 s/plot**
on an RTX 3070 and **3.74 s/plot** on an RX 6700 XT.
[Compare the same machines on 0.19.0](guides/measurements/gpus.md#december-30-single-plots).

On an EPYC 7542, an **RTX 5090** averaged **0.90 to 0.98 s/plot** and
an RTX 3070 Ti 3.22 to 3.26 s/plot with the 0.19.0 native CUDA
release. Each figure is a ten-plot run after one warmup. A group of
ten took 34.41 s on the RTX 5090. Hashing members after their
transfer cut a matching development build from 34.99 to **28.52 s**.
[See the group timings and where the time went](guides/measurements/gpus.md#december-30-rtx-5090-on-an-epyc-7542).
The CPU alone averaged 7.98 s/plot with four workers.
[See the CPU runs](guides/measurements/processors.md#december-30-epyc-7542).

### December 22, 2026

**Short on system RAM?** With most tables on the GPU, an RTX 4090
averaged **2.96 s/plot** with a 256 MiB host allowance on native CUDA.
An RX 6700 XT averaged **7.48 s/plot** with 416 MiB on SYCL.
[See the VRAM needed and the measured peaks](guides/measurements/gpus.md#plotting-with-less-than-1-gib-of-host-ram).

**4 GiB of RAM and 640 MiB of plotting VRAM.** At these limits, the
new planner cut the RTX 4090 average from **43.73 to 10.35 s/plot**
over ten plots. With a smaller index the same GPU averaged **10.20 s/plot**
at 544 MiB. [Compare the layouts and memory use](guides/measurements/gpus.md#when-two-passes-are-faster-than-one).

**Sharing a GPU?** At a 384 MiB plotting VRAM limit and 8 GiB of host
RAM, a shared RTX 4090 averaged **13.60 seconds per plot** over ten
plots after one warmup. An RTX 3070 took **29.33 seconds** for a
single plot. Both used native CUDA development builds. The GPU runtime
needs additional memory. Compare the results with
[8 GiB of RAM](guides/measurements/gpus.md#with-8-gib-of-host-ram)
or [2.5 to 3 GiB of RAM](guides/measurements/gpus.md#with-less-than-4-gib-of-host-ram).

**Only 1 GiB of RAM available for plotting?** With 3 GiB of plotting
VRAM, a more compact table layout cut the RTX 4090 average from
**8.41 to 4.90 s/plot** on native CUDA. On the RX 6700 XT, the SYCL
average fell from **23.17 to 12.56 s/plot**. Each average covers ten
plots after one warmup. Leave room for the driver and the finished file.
[Compare the low-memory runs](guides/measurements/gpus.md#december-22-plotting-with-1-gib-of-ram).

### December 21, 2026

With **4 GiB of host RAM and 1 GiB of VRAM** for plotting, a shared
RTX 4090 averaged **6.78 s/plot on native CUDA** and **7.68 s/plot
on SYCL**. Both development builds selected the single-pass layout
automatically. Each wrote ten measured plots after one warmup.
[Compare times and actual memory use](guides/measurements/gpus.md#with-4-gib-of-ram-and-1-gib-of-vram).

With **2 GiB of host RAM and 2 GiB of VRAM** budgeted for plotting,
Tiny replay averaged **11.50 s/plot on native CUDA** and **13.20 s/plot
on SYCL** on a shared RTX 4090. Each Linux development build wrote ten
plots without disk scratch. [Compare all four GPUs and the cost of replay](guides/measurements/gpus.md#december-21-tiny-replay).

With **1 GiB of host RAM and 4 GiB of VRAM**, native CUDA completed a
single plot in **5.41 seconds** on the RTX 4090.
[Compare measured RAM, VRAM and time per plot](guides/measurements/gpus.md#trading-ram-for-vram).

### December 20, 2026

On Linux SYCL development builds after 0.17.0, Auto averaged
**4.388 s/plot on the Intel Arc B580** and **3.779 s/plot on the
Radeon RX 6700 XT**. With a 1,800 MiB VRAM limit, Tiny averaged
8.757 and 4.675 s/plot respectively. Both cards completed Pool and
all five streaming tiers.

Each run measured ten plots after one warmup, with an 8 GiB host
RAM limit and one output slot. See [all tiers and two-member groups](guides/measurements/gpus.md#december-20-arc-and-radeon).

### December 17, 2026

Start with the default, `--tier auto`. With no VRAM limit, it selected
Pool on every GPU tested. The other columns show how fast each GPU
plotted when we forced a lower-memory tier and limited VRAM with `--max-vram`.

| GPU | Build | Auto | Compact at 5,700 MiB | Minimal at 4,140 MiB | Tiny at 1,800 MiB |
|---|---|---:|---:|---:|---:|
| RTX 4090 | Native CUDA | 1.026 | 1.372 | 1.559 | 2.020 |
| RTX 4090 | SYCL | 0.996 | 1.423 | 1.606 | 2.025 |
| RTX 3070 | Native CUDA | 3.401 | 3.809 | 3.880 | 4.322 |
| RTX 3070 | SYCL | 3.465 | 3.902 | 4.043 | 4.384 |
| RX 6700 XT | SYCL | 3.764 | 4.199 | 4.325 | 4.664 |

Each number averages two runs of five plots after one warmup per run.
One GPU wrote one file per plot with one output slot, CPU plotting off
and host RAM on automatic. See [before and after timings](guides/measurements/gpus.md#december-17-k28-plotting-with-less-memory)
for tighter limits, Pinned and the trade between host RAM and VRAM.

On the **Intel Arc B580**, the 0.17.0 Linux SYCL release averaged
**4.414 s/plot** on Auto across two ten-plot runs. The faster run
averaged **4.412 s/plot**. We tested the Arc separately without a VRAM
limit. See [Arc B580 tier timings and the Tiny fix](guides/measurements/gpus.md#december-17-intel-arc-b580).

### December 13, 2026

This earlier comparison measured ten plots after one warmup in each
run, with no VRAM limit. Automatic selection chose Pool on every GPU.
Pinned is available only in the SYCL build.

| GPU | Build | Auto (Pool) | Plain | Compact | Minimal | Tiny | Pinned |
|---|---|---:|---:|---:|---:|---:|---:|
| RTX 4090 | Native CUDA | 0.956 | 1.165 | 1.414 | 2.994 | 3.600 | — |
| RTX 4090 | SYCL | 1.000 | 1.206 | 1.452 | 2.699 | 3.643 | 3.659 |
| RTX 3070 | Native CUDA | 3.405 | 3.870 | 4.136 | 5.696 | 7.117 | — |
| RTX 3070 | SYCL | 3.482 | 3.946 | 4.200 | 5.537 | 7.067 | 7.059 |
| RX 6700 XT | SYCL | 3.769 | 4.117 | 4.452 | 5.756 | 8.201 | 8.192 |
| Arc B580 | SYCL | 4.419 | 4.628 | 5.351 | 7.439 | 10.074 | 10.077 |

The **RTX 4090** averaged **0.956 s/plot** with native CUDA in the
December 13 sweep. Its fastest earlier ten-plot run averaged **0.951 s/plot**.
On that date, SYCL was faster on Minimal on both NVIDIA cards. In the
December 17 test with a 4,140 MiB limit, native CUDA was faster on both.
Use the same build and memory limits when comparing devices.

### Fastest runs and later comparisons

These are complete ten-plot averages from the same day. They show how
much individual runs can vary across development builds. The fastest
single interval in a run is never used as the average.

| GPU | Build | Tier | Best observed (s/plot) | Later on December 13 (s/plot) |
|---|---|---|---:|---:|
| RTX 4090 | Native CUDA | Pool | 0.951 | 0.956 |
| RTX 4090 | Native CUDA | Plain | 1.164 | 1.165 |
| RTX 3070 | SYCL | Compact | 4.195 | 4.200 |
| RX 6700 XT | SYCL | Pool | 3.758 | 3.769 |
| RX 6700 XT | SYCL | Plain | 4.099 | 4.117 |
| Arc B580 | SYCL | Compact | 5.349 | 5.351 |

[SYCL on the RTX 4090](guides/measurements/gpus.md#december-13-rtx-4090-tier-comparison) · [SYCL on NVIDIA, AMD and Intel](guides/measurements/gpus.md#december-13-sycl-tier-comparison) · [Native CUDA on the RTX 4090](https://github.com/Jsewill/xchplot2/blob/cuda-only/guides/measurements/gpus.md#december-13-rtx-4090-tier-comparison) · [Native CUDA on the RTX 3070](https://github.com/Jsewill/xchplot2/blob/cuda-only/guides/measurements/gpus.md#december-13-rtx-3070-comparison)

## Ten-plot CPU benchmark

In the [December 21 Ryzen 9 5950X comparison](guides/measurements/processors.md#cpu-plotting-with-a-3-to-4-gib-allowance),
one CPU worker averaged **22.93 s/plot at 3 GiB**, **16.43 s/plot at
3,456 MiB** and **10.62 s/plot at 3.75 GiB**. At 4 GiB it averaged
11.00 s/plot. Each setting used ten k28 strength-2 plots after one warmup.
See [CPU memory allowances](guides/development/cpu-memory.md#how-much-memory-to-allow)
to try these settings with `bench`.

In the [December 16 comparison of four CPUs](guides/measurements/processors.md#december-16-cpu-memory-comparison),
the Core Ultra 7 270K Plus averaged **6.96 s/plot** and the Ryzen 9 5950X
averaged **11.41 s/plot** at 4 GiB. Each figure averages two ten-plot runs
with RAM output.

The SYCL build’s native C++ CPU plotter ran with GPU plotting off. The one-worker
column uses the December 13 comparison. The two-worker column shows the
**combined output rate** when automatic scheduling chose two workers.
With `-n 10` per worker, the common timing window covered 19 completions.
A dash means there was no comparable two-worker measurement.

| CPU | One worker (s/plot) | Two workers (s/plot) |
|---|---:|---:|
| Core Ultra 7 270K Plus | 5.904 | — |
| Ryzen 5 7500X3D | 10.481 | — |
| Ryzen 9 5950X | 12.040 | 9.685 |
| Ryzen 7 5800X | 12.979 | 10.970 |

The Ryzen 9 5950X also averaged **11.811 s/plot** in an earlier
single-worker run. [CPU timing ranges, worker counts and RAM limits](guides/measurements/processors.md#december-13-cpu-comparison)

## Measure your system

Choose a device from `xchplot2 devices -v` and an output directory on the storage you intend to use. This example measures ten k28, strength-2 plots after one warmup on a single GPU. Benchmark plots use synthetic identities.

```bash
xchplot2 bench --devices gpu0 -k 28 -s 2 -n 10 --warmup 1 -o /mnt/plots
```

For **one file with ten members**, [run the grouped comparison](guides/verify-and-bench.md#time-a-group-of-ten).
It includes startup, assembly and publication and checks the finished file.

Record whether the farm was running, the output filesystem, available memory and the chosen tier. For an actual `fill`, use the Operations view or the final summary. Record the members newly published, elapsed time and any members inherited on resume. [Benchmark controls and output](guides/verify-and-bench.md#benchmark-a-device)

## Earlier CPU comparisons

On December 12, 2026, each Linux host ran one native C++ CPU worker in
the SYCL build. It published ten k28 strength-2 plots to RAM after one
warmup with GPU plotting off. [Interval ranges and earlier CPU measurements](guides/measurements/processors.md#four-machine-cpu-comparison-with-ram-output)

| CPU | Logical CPUs available | Seconds per plot |
|---|---:|---:|
| Core Ultra 7 270K Plus | 24 | 7.148 |
| Ryzen 7 5800X | 16 | 14.234 |
| Ryzen 9 5950X | 32 | 12.332 |
| Ryzen 5 7500X3D | 12 | 13.535 |

On December 11 the Core Ultra averaged **7.631** and **6.931 s/plot** in two CPU-only ten-plot runs to RAM. [Workstation CPU repeats](guides/measurements/processors.md#december-11-workstation-rerun)

On six cores of a Ryzen 7 5800X, the CPU plotter averaged **22.429 s/plot** with batched lookups, down from **23.376 s/plot**. [Six-core CPU comparison](guides/measurements/processors.md#batched-cpu-lookups-on-six-cores)

In a separate build comparison on the Ryzen 9 5950X, automatic CPU plotting averaged **14.07 s/plot**, down from **16.68 s/plot** on the previous build. Both used all 32 logical CPUs as their starting allowance and wrote to RAM. The updated generator can select one thread per physical core as it measures completed work. [CPU placement and memory use](guides/measurements/processors.md#cpu-placement-and-fragment-export-on-the-ryzen-9-5950x)

## Earlier comparisons

In the [December 12 comparison of all six SYCL tiers](guides/measurements/gpus.md#december-12-sycl-tier-comparison),
automatic selection chose Pool on every GPU. At k28 strength 2, the
RTX 4090 averaged **1.307 s/plot**, the RTX 3070 **3.568**, the RX 6700 XT
**7.439** and the Arc B580 **9.655**. Each average covers ten plots
published to RAM after one warmup.

On the RTX 4090, SYCL Pool averaged **1.140–1.141 s/plot** at k28
strength 2 with the new matcher, down from **1.447 s/plot**. At strength
3 it averaged **1.857 s/plot**, down from **2.485**. These are ten-plot
runs to RAM after one warmup. [Matched RTX 4090 runs](guides/measurements/gpus.md#rtx-4090-matching-at-k28)

On 8 GiB GPUs, compare the streaming tiers as well. In a three-plot
check on an RTX 3070, Plain took **4.13 s/plot** and Compact took
**4.75 s/plot** with direct matching. Automatic selection fit Pool at
**3.56 s/plot**. [Direct matching by tier](guides/measurements/gpus.md#direct-matching-by-tier)

An earlier ten-plot comparison covers every supported tier on the RTX 4090, RTX 3070, RX 6700 XT and Arc B580, including matched RTX 4090 measurements before and after the streaming changes. [GPU tier timings](guides/measurements/gpus.md#four-gpu-comparison-after-the-streaming-changes)

With automatic tier selection, the Intel Arc B580 improved from **11.69 to 9.67 s/plot** at k28 strength 2 in both run orders. With NVMe scratch and an 11,904 MiB host RAM grant, the updated buffer policy brought Minimal from **31.92 to 19.06 s/plot**. Each run measured ten completed plots written to RAM. [Arc B580 measurements across all six tiers](guides/measurements/gpus.md#arc-b580-at-k28-strength-2)

In an earlier comparison writing to local Btrfs, the Core Ultra workstation’s RTX 4090 averaged **2.09 s per completed plot** with xchplot2 and 7.21 s with cpos v0.3.0. Both wrote one warmup and ten measured k28, strength-2 files, with 16.3 GiB of VRAM free before the comparison. [Matched GPU comparison](guides/measurements/processors.md#ten-plot-cpu-benchmark)

On December 11 the RTX 4090 averaged **1.454 s/plot** on the SYCL Pool tier with no other GPU work sampled. Its next ten-plot run averaged **1.571 s/plot** as desktop rendering resumed. The earlier sweep on that workstation measured **1.734–1.764 s/plot**. Each run used one warmup, k28 strength 2 and RAM output. [All workstation tiers and memory use](guides/measurements/gpus.md#december-11-rtx-4090-tier-benchmarks)

In the earlier four-GPU sweep, Pool averaged **2.23 s/plot** on the RTX 4090, **6.30** on the RTX 3070, **9.81** on the RX 6700 XT and **11.69** on the Arc B580. [Four-GPU comparison](guides/measurements/gpus.md#ten-plot-gpu-tier-benchmarks-at-k28-strength-2)

The archived build that originally reached **1.633 s/plot** and a later development build both averaged **1.734 s/plot** in a matched comparison. A controlled test with identical plots reproduced rates from **1.67 to 2.31 s/plot** by varying load on the GPU. [Matched builds](guides/measurements/gpus.md#comparing-rtx-4090-pool-runs-across-builds) · [Effect of sharing the RTX 4090](guides/measurements/gpus.md#why-the-same-rtx-4090-can-take-17-or-23-seconds)

## Find a measurement

| Question | Results |
|---|---|
| How much do CPU topology, matching and memory use affect a completed plot? | [CPU measurements](guides/measurements/processors.md) |
| How do VRAM limits, matching and publication affect GPU runs? | [GPU measurements](guides/measurements/gpus.md) |
| What changes with rotating scratch, RAM assembly, SATA SSD, NVMe or group size? | [Farm storage and harvester lookups](guides/measurements/farm-storage.md) |
| When does another GPU or network link shorten a fill? | [Compute pools and delivery](guides/measurements/workers.md) |
| How did the older raw-format GPU tiers compare? | [Historical benchmarks and methodology](guides/measurements/legacy-gpus.md) |

### CPU plotting measurements

- [Time and memory to deliver two members from a CPU worker](guides/measurements/processors.md#december-20-cpu-worker-delivery)
- <a name="native-cpu-plotting"></a>[Native CPU plotting](guides/measurements/processors.md#native-cpu-plotting)
- [Batched CPU lookups on six cores](guides/measurements/processors.md#batched-cpu-lookups-on-six-cores)
- [Farm planning on one CPU core](guides/measurements/processors.md#farm-planning-on-one-cpu-core)
- <a name="batched-cpu-matching"></a>[Batched CPU matching](guides/measurements/processors.md#batched-cpu-matching)
- <a name="initial-native-cpu-measurements"></a>[Initial native CPU measurements](guides/measurements/processors.md#initial-native-cpu-measurements)
- <a name="cpu-plotting-memory-experiment"></a>[CPU plotting memory experiment](guides/measurements/processors.md#cpu-plotting-memory-experiment)

### GPU plotting measurements

- [Plotting with less memory](guides/measurements/gpus.md#december-17-k28-plotting-with-less-memory)
- [Ten-plot GPU tier benchmarks at k28 strength 2](guides/measurements/gpus.md#ten-plot-gpu-tier-benchmarks-at-k28-strength-2)
- [Choosing GPU output buffers with 14 GiB of host RAM](guides/measurements/gpus.md#rtx-4090-with-a-14-gib-host-ram-limit)
- [Matching time by GPU at k28 strength 2](guides/measurements/gpus.md#matching-time-by-gpu-at-k28-strength-2)
- [Adaptive matching at k28](guides/measurements/gpus.md#adaptive-matching-at-k28)
- [Ten-plot RTX 4090 tier comparison at k28 strength 2](guides/measurements/gpus.md#ten-plot-rtx-4090-tier-comparison-at-k28-strength-2)
- [Publishing 128 Compact members to an SSD at k28 strength 3](guides/measurements/gpus.md#publishing-128-compact-members-to-an-ssd-at-k28-strength-3)
- <a name="gpu-matching-with-limited-vram"></a>[GPU matching with limited VRAM](guides/measurements/gpus.md#gpu-matching-with-limited-vram)
- <a name="reusing-gpu-memory-across-stages"></a>[Reusing GPU memory across stages](guides/measurements/gpus.md#reusing-gpu-memory-across-stages)
- <a name="native-windows-grouped-plotting"></a>[Native Windows grouped plotting](guides/measurements/gpus.md#native-windows-grouped-plotting)
- <a name="coalesced-writes-and-overlapping-compaction"></a>[Coalesced writes and overlapping compaction](guides/measurements/gpus.md#coalesced-writes-and-overlapping-compaction)
- <a name="writing-a-single-member-plot"></a>[Writing a single-member plot](guides/measurements/gpus.md#writing-a-single-member-plot)

### Farm storage measurements

#### Planning a fill

- <a name="grouped-plots-on-hdds"></a>[Grouped plots on HDDs](guides/measurements/farm-storage.md#grouped-plots-on-hdds)
- <a name="automatic-fills-on-an-active-farm"></a>[Automatic fills on an active farm](guides/measurements/farm-storage.md#automatic-fills-on-an-active-farm)
- <a name="fill-startup-at-1024-directories"></a>[Fill startup at 1,024 directories](guides/measurements/farm-storage.md#fill-startup-at-1024-directories)

#### HDD scratch, assembly and publication

- [Publishing the same group over 10 GbE](guides/measurements/farm-storage.md#publishing-the-same-group-over-10-gbe)
- [CPU fills on local HDD and SSD](guides/measurements/farm-storage.md#cpu-fills-on-local-hdd-and-ssd)
- <a name="external-scratch-bandwidth"></a>[External scratch bandwidth](guides/measurements/farm-storage.md#external-scratch-bandwidth)
- <a name="final-packing-on-four-scratch-hdds"></a>[Final packing on four scratch HDDs](guides/measurements/farm-storage.md#final-packing-on-four-scratch-hdds)
- <a name="packing-onto-independent-output-hdds"></a>[Packing onto independent output HDDs](guides/measurements/farm-storage.md#packing-onto-independent-output-hdds)
- <a name="time-to-publish-a-group-assembled-in-ram"></a>[Time to publish a group assembled in RAM](guides/measurements/farm-storage.md#time-to-publish-a-group-assembled-in-ram)
- <a name="streaming-a-fresh-group-to-hdd"></a>[Streaming a fresh group to HDD](guides/measurements/farm-storage.md#streaming-a-fresh-group-to-hdd)
- <a name="rotating-output-and-scratch-roles-during-fill"></a>[Rotating output and scratch roles during `fill`](guides/measurements/farm-storage.md#rotating-output-and-scratch-roles-during-fill)
- <a name="scratch-reservations-and-parallel-checkpoint-writes"></a>[Scratch reservations and parallel checkpoint writes](guides/measurements/farm-storage.md#scratch-reservations-and-parallel-checkpoint-writes)
- <a name="packing-fixed-size-groups-from-hdd-scratch"></a>[Packing fixed-size groups from HDD scratch](guides/measurements/farm-storage.md#packing-fixed-size-groups-from-hdd-scratch)
- <a name="dedicated-destinations-with-4-gib-of-construction-ram"></a>[Dedicated destinations with 4 GiB of construction RAM](guides/measurements/farm-storage.md#dedicated-destinations-with-4-gib-of-construction-ram)
- <a name="two-hdds-sharing-one-worker"></a>[Two HDDs sharing one worker](guides/measurements/farm-storage.md#two-hdds-sharing-one-worker)

#### SATA SSD and NVMe destinations

- <a name="publishing-successive-groups-to-one-sata-ssd"></a>[Publishing successive groups to one SATA SSD](guides/measurements/farm-storage.md#publishing-successive-groups-to-one-sata-ssd)
- <a name="publishing-one-member-to-the-plotting-machines-nvme"></a>[Publishing one member to the plotting machine's NVMe](guides/measurements/farm-storage.md#publishing-one-member-to-the-plotting-machines-nvme)

#### Group size and farming lookups

- <a name="group-size-build-time-and-reader-latency"></a>[Group size, build time and reader latency](guides/measurements/farm-storage.md#group-size-build-time-and-reader-latency)
- <a name="matched-72-member-builds"></a>[Matched 72-member builds](guides/measurements/farm-storage.md#matched-72-member-builds)
- <a name="growing-a-published-group"></a>[Growing a published group](guides/measurements/farm-storage.md#growing-a-published-group)
- <a name="a-385-member-group"></a>[A 385-member group](guides/measurements/farm-storage.md#a-385-member-group)
- <a name="quality-lookups-on-one-hdd"></a>[Quality lookups on one HDD](guides/measurements/farm-storage.md#quality-lookups-on-one-hdd)

### Compute pool and delivery measurements

#### Delegation and time to completion

- <a name="delegating-by-measured-completion-time"></a>[Delegating by measured completion time](guides/measurements/workers.md#delegating-by-measured-completion-time)
- <a name="choosing-gpu-contribution-batches-with-more-worker-ram"></a>[Choosing GPU contribution batches with more worker RAM](guides/measurements/workers.md#choosing-gpu-contribution-batches-with-more-worker-ram)
- <a name="time-to-complete-a-job"></a>[Time to complete a job](guides/measurements/workers.md#time-to-complete-a-job)
- <a name="whole-job-cost-of-changing-the-compute-pool"></a>[Whole-job cost of changing the compute pool](guides/measurements/workers.md#whole-job-cost-of-changing-the-compute-pool)
- <a name="reassigning-a-slow-member-during-ram-assembly"></a>[Reassigning a slow member during RAM assembly](guides/measurements/workers.md#reassigning-a-slow-member-during-ram-assembly)
- <a name="adding-a-worker-to-a-running-fill"></a>[Adding a worker to a running fill](guides/measurements/workers.md#adding-a-worker-to-a-running-fill)

#### Network links and encoding

- <a name="encoding-k28-contributions"></a>[Encoding k28 contributions](guides/measurements/workers.md#encoding-k28-contributions)
- <a name="scheduling-gpu-workers-on-different-network-links"></a>[Scheduling GPU workers on different network links](guides/measurements/workers.md#scheduling-gpu-workers-on-different-network-links)
- <a name="choosing-a-delivery-route-on-the-live-farm"></a>[Choosing a delivery route on the live farm](guides/measurements/workers.md#choosing-a-delivery-route-on-the-live-farm)
- <a name="smallest-gpu-delivery-on-the-1-gbe-route"></a>[Smallest GPU delivery on the 1 GbE route](guides/measurements/workers.md#smallest-gpu-delivery-on-the-1-gbe-route)
- <a name="an-intel-arc-worker-over-wi-fi"></a>[An Intel Arc worker over Wi-Fi](guides/measurements/workers.md#an-intel-arc-worker-over-wi-fi)
- <a name="a-windows-radeon-over-1-gb-ethernet"></a>[A Windows Radeon over 1 Gb Ethernet](guides/measurements/workers.md#a-windows-radeon-over-1-gb-ethernet)
- <a name="adding-a-1-gbs-radeon-worker-to-a-10-gbs-rtx-worker"></a>[Adding a 1 Gb/s Radeon worker to a 10 Gb/s RTX worker](guides/measurements/workers.md#adding-a-1-gbs-radeon-worker-to-a-10-gbs-rtx-worker)
- <a name="shared-compute-over-a-dedicated-ethernet-link"></a>[Shared compute over a dedicated Ethernet link](guides/measurements/workers.md#shared-compute-over-a-dedicated-ethernet-link)

#### Farming load and available memory

- <a name="plot-construction-alongside-live-v1-farming"></a>[Plot construction alongside live v1 farming](guides/measurements/workers.md#plot-construction-alongside-live-v1-farming)
- <a name="packed-worker-results-during-live-farming"></a>[Packed worker results during live farming](guides/measurements/workers.md#packed-worker-results-during-live-farming)
- <a name="compressed-scratch-with-a-4-gib-owner"></a>[Compressed scratch with a 4 GiB owner](guides/measurements/workers.md#compressed-scratch-with-a-4-gib-owner)
- <a name="pooled-construction-with-a-memory-limited-gpu-worker"></a>[Pooled construction with a memory-limited GPU worker](guides/measurements/workers.md#pooled-construction-with-a-memory-limited-gpu-worker)
- <a name="overlapping-gpu-generation-and-encoding-with-the-full-farm-online"></a>[Overlapping GPU generation and encoding with the full farm online](guides/measurements/workers.md#overlapping-gpu-generation-and-encoding-with-the-full-farm-online)
- <a name="keeping-the-faster-gpu-available-under-host-memory-pressure"></a>[Keeping the faster GPU available under host memory pressure](guides/measurements/workers.md#keeping-the-faster-gpu-available-under-host-memory-pressure)
- <a name="mixed-workers-on-shared-machines"></a>[Mixed workers on shared machines](guides/measurements/workers.md#mixed-workers-on-shared-machines)

#### Combining workers with storage

- <a name="more-output-hdds-with-one-gpu-worker"></a>[More output HDDs with one GPU worker](guides/measurements/workers.md#more-output-hdds-with-one-gpu-worker)
- <a name="worker-assembly-and-destination-writer-count"></a>[Worker assembly and destination writer count](guides/measurements/workers.md#worker-assembly-and-destination-writer-count)
- <a name="reading-pooled-contributions-ahead-of-scratch-writes"></a>[Reading pooled contributions ahead of scratch writes](guides/measurements/workers.md#reading-pooled-contributions-ahead-of-scratch-writes)
- <a name="sizing-ordered-gpu-contributions-on-scratch-hdds"></a>[Sizing ordered GPU contributions on scratch HDDs](guides/measurements/workers.md#sizing-ordered-gpu-contributions-on-scratch-hdds)
- <a name="concurrent-gpu-generation-and-independent-hdd-publication"></a>[Concurrent GPU generation and independent HDD publication](guides/measurements/workers.md#concurrent-gpu-generation-and-independent-hdd-publication)
- <a name="sizing-out-of-order-gpu-contributions-on-hdds"></a>[Sizing out-of-order GPU contributions on HDDs](guides/measurements/workers.md#sizing-out-of-order-gpu-contributions-on-hdds)
- <a name="overlapping-gpu-deliveries-with-hdd-packing"></a>[Overlapping GPU deliveries with HDD packing](guides/measurements/workers.md#overlapping-gpu-deliveries-with-hdd-packing)
- <a name="choosing-how-the-last-group-reaches-its-hdd"></a>[Choosing how the last group reaches its HDD](guides/measurements/workers.md#choosing-how-the-last-group-reaches-its-hdd)
- <a name="scheduling-gpu-deliveries-and-hdd-packing"></a>[Scheduling GPU deliveries and HDD packing](guides/measurements/workers.md#scheduling-gpu-deliveries-and-hdd-packing)
- <a name="pooled-gpus-with-hdd-destinations"></a>[Pooled GPUs with HDD destinations](guides/measurements/workers.md#pooled-gpus-with-hdd-destinations)
- <a name="automatic-ram-and-forced-scratch-with-one-rtx-4090-and-16-hdds"></a>[Automatic RAM and forced scratch with one RTX 4090 and 16 HDDs](guides/measurements/workers.md#automatic-ram-and-forced-scratch-with-one-rtx-4090-and-16-hdds)

### Historical GPU benchmarks

- <a name="gpu-results"></a>[GPU results](guides/measurements/legacy-gpus.md#gpu-results)
- <a name="hardware-and-builds"></a>[Hardware and builds](guides/measurements/legacy-gpus.md#hardware-and-builds)
- <a name="interpreting-the-results"></a>[Interpreting the results](guides/measurements/legacy-gpus.md#interpreting-the-results)
- <a name="windows-rx-6700-xt-report"></a>[Windows RX 6700 XT report](guides/measurements/legacy-gpus.md#windows-rx-6700-xt-report)
