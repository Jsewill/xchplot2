# Benchmark results

<a name="benchmarks"></a>

**December 13, 2026 · k28 · strength 2 · Linux · RAM output**

These are steady-state **seconds per completed plot**. Lower is faster.
Each single-worker run measured ten plots after one warmup. For a farm
`fill`, compare **seconds per newly published member** instead. That
includes transfer, group assembly and the wait for the destination drive.

## Single-GPU plotting

The table uses the latest runs from the December 13 development builds, including
warm-cache repeats. Automatic selection chose Pool on every GPU.
Leave `--tier auto` on and set `--max-vram` if another application needs
GPU memory. Pinned is available only in the SYCL build.

| GPU | Build | Auto (Pool) | Plain | Compact | Minimal | Tiny | Pinned |
|---|---|---:|---:|---:|---:|---:|---:|
| RTX 4090 | Native CUDA | 0.956 | 1.165 | 1.414 | 2.994 | 3.600 | — |
| RTX 4090 | SYCL | 1.000 | 1.206 | 1.452 | 2.699 | 3.643 | 3.659 |
| RTX 3070 | Native CUDA | 3.405 | 3.870 | 4.136 | 5.696 | 7.117 | — |
| RTX 3070 | SYCL | 3.482 | 3.946 | 4.200 | 5.537 | 7.067 | 7.059 |
| RX 6700 XT | SYCL | 3.769 | 4.117 | 4.452 | 5.756 | 8.201 | 8.192 |
| Arc B580 | SYCL | 4.419 | 4.628 | 5.351 | 7.439 | 10.074 | 10.077 |

The **RTX 4090** averaged **0.956 s/plot** with native CUDA in the
final sweep. Its fastest earlier ten-plot run averaged **0.951 s/plot**.
SYCL was faster on Minimal on both NVIDIA cards. The faster build
depends on the available memory and tier.

### Fastest runs and later comparisons

These are complete ten-plot averages from the same day. They show how
much individual runs can vary across development builds. The fastest
single interval in a run is never used as the average.

| GPU | Build | Tier | Best observed (s/plot) | Latest comparison (s/plot) |
|---|---|---|---:|---:|
| RTX 4090 | Native CUDA | Pool | 0.951 | 0.956 |
| RTX 4090 | Native CUDA | Plain | 1.164 | 1.165 |
| RTX 3070 | SYCL | Compact | 4.195 | 4.200 |
| RX 6700 XT | SYCL | Pool | 3.758 | 3.769 |
| RX 6700 XT | SYCL | Plain | 4.099 | 4.117 |
| Arc B580 | SYCL | Compact | 5.349 | 5.351 |

[SYCL on the RTX 4090](https://github.com/Jsewill/xchplot2/blob/main/guides/measurements/gpus.md#december-13-rtx-4090-tier-comparison) · [SYCL on NVIDIA, AMD and Intel](https://github.com/Jsewill/xchplot2/blob/main/guides/measurements/gpus.md#december-13-sycl-tier-comparison) · [Native CUDA on the RTX 4090](guides/measurements/gpus.md#december-13-rtx-4090-tier-comparison) · [Native CUDA on the RTX 3070](guides/measurements/gpus.md#december-13-rtx-3070-comparison)

## Ten-plot CPU benchmark

The SYCL build’s native C++ CPU plotter ran with GPU plotting off. The one-worker
column uses the latest comparison. The two-worker column shows the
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

On the RTX 4090, native CUDA Pool averaged **1.055–1.058 s/plot** at
k28 strength 2 with the new matcher, down from **1.733 s/plot**. At
strength 3 it averaged **1.801 s/plot**, down from **2.400**. These are
ten-plot runs to RAM after one warmup. [Matched RTX 4090 runs](guides/measurements/gpus.md#rtx-4090-matching-at-k28)

With spare VRAM available for matching, the RTX 4090 averaged
**1.796 s/plot on Plain** and **3.033 on Compact** in a separate
k28 strength-2 comparison. [Direct matching with spare VRAM](guides/measurements/gpus.md#direct-matching-with-spare-vram)

An earlier ten-plot native CUDA comparison covers all five tiers on the RTX 4090 and RTX 3070. [Native CUDA tier timings](guides/measurements/gpus.md#two-gpu-native-cuda-comparison)

On December 11 the RTX 4090 averaged **2.127 and 2.122 s/plot** on native CUDA Pool in the first pass and **1.975 and 1.974 s/plot** in the repeat. Each average covers ten k28 strength-2 plots after one warmup, including compression and RAM publication. [All five RTX 4090 tiers and memory use](guides/measurements/gpus.md#december-11-rtx-4090-tier-benchmarks) · [RTX 3070 grouped plotting while farming](guides/measurements/gpus.md#ten-member-groups-on-the-rtx-3070)

## Find a measurement

| Question | Results |
|---|---|
| How much do CPU topology, matching and memory use affect a completed plot? | [CPU measurements](guides/measurements/processors.md) |
| How do VRAM limits, matching and publication affect GPU runs? | [GPU measurements](guides/measurements/gpus.md) |
| How did the older raw-format GPU tiers compare? | [Historical benchmarks and methodology](guides/measurements/legacy-gpus.md) |

### CPU plotting measurements

- <a name="native-cpu-plotting"></a>[Native CPU plotting](guides/measurements/processors.md#native-cpu-plotting)
- [Batched CPU lookups on six cores](guides/measurements/processors.md#batched-cpu-lookups-on-six-cores)
- [Farm planning on one CPU core](guides/measurements/processors.md#farm-planning-on-one-cpu-core)
- <a name="batched-cpu-matching"></a>[Batched CPU matching](guides/measurements/processors.md#batched-cpu-matching)
- <a name="initial-native-cpu-measurements"></a>[Initial native CPU measurements](guides/measurements/processors.md#initial-native-cpu-measurements)

### GPU plotting measurements

- [Ten-plot RTX 4090 tier comparison at k28 strength 2](guides/measurements/gpus.md#ten-plot-rtx-4090-tier-comparison-at-k28-strength-2)
- [Ten-member groups on the RTX 3070](guides/measurements/gpus.md#ten-member-groups-on-the-rtx-3070)
- <a name="native-cuda-matching"></a>[Native CUDA matching](guides/measurements/gpus.md#native-cuda-matching)
- <a name="writing-a-single-member-plot"></a>[Writing a single-member plot](guides/measurements/gpus.md#writing-a-single-member-plot)

### Historical GPU benchmarks

- <a name="gpu-results"></a>[GPU results](guides/measurements/legacy-gpus.md#gpu-results)
- <a name="hardware-and-builds"></a>[Hardware and builds](guides/measurements/legacy-gpus.md#hardware-and-builds)
- <a name="interpreting-the-results"></a>[Interpreting the results](guides/measurements/legacy-gpus.md#interpreting-the-results)
