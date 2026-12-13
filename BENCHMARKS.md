# Benchmark results

<a name="benchmarks"></a>

Use **seconds per newly published member** to compare group fills. It counts generation, transfer, assembly and durable publication through the last file. A single-member `bench` run measures a different workload. Its steady-state figure reports completion intervals after warmup.

## Measure your system

Choose a device from `xchplot2 devices -v` and an output directory on the storage you intend to use. This example measures ten k28, strength-2 plots after one warmup on a single GPU. Benchmark plots use synthetic identities.

```bash
xchplot2 bench --devices gpu0 -k 28 -s 2 -n 10 --warmup 1 -o /mnt/plots
```

Record whether the farm was running, the output filesystem, available memory and the chosen tier. For an actual `fill`, use the Operations view or the final summary. Record the members newly published, elapsed time and any members inherited on resume. [Benchmark controls and output](guides/verify-and-bench.md#benchmark-a-device)

## Ten-plot CPU benchmark

On December 13, 2026, the Core Ultra 7 270K Plus delivered one plot
every **5.90–6.00 seconds** with one CPU worker. Automatic scheduling
chose two workers on the Ryzen 9 5950X and Ryzen 7 5800X, averaging
**9.685** and **10.970 s/plot** respectively. These k28 strength-2 runs
wrote to RAM with GPU plotting off.
[Before and after, worker counts and timing ranges](guides/measurements/processors.md#december-13-cpu-comparison)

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

## Single-GPU plotting

The RTX 4090 averaged **0.956 s/plot** on Pool at k28 strength 2 in a
ten-plot run to RAM. [Compare all five tiers on the RTX 4090](guides/measurements/gpus.md#december-13-rtx-4090-tier-comparison)

On December 13, 2026, the 8 GiB RTX 3070 averaged **3.405 s/plot on
Pool** and **7.117 s/plot on Tiny**. These native CUDA runs measured ten
k28 strength-2 plots to RAM after one warmup.
[Compare all five tiers and memory use](guides/measurements/gpus.md#december-13-rtx-3070-comparison)
· [SYCL results on three GPUs](https://github.com/Jsewill/xchplot2/blob/main/guides/measurements/gpus.md#december-13-sycl-tier-comparison)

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
