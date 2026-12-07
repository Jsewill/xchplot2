# CPU plotting measurements

Compare CPU-only generation on the same k, strength, output device and worker count. The ten-plot comparison includes the plotting mode, warmup, measured intervals and peak process RAM.

[Benchmark overview and method](../../BENCHMARKS.md) · [Run a benchmark](../verify-and-bench.md#benchmark-a-device)

## Native CPU plotting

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

### Batched CPU matching

On a shared Core Ultra 7 270K Plus, the CUDA-only CPU batch command
published the same k=28, strength-2 member in 37.03 seconds with the
original native generator and 28.21 seconds with batched matching. Each
build ran once on the same four pinned E-cores. Timing includes process
startup, encoding, writing and publication. Both runs used 7.84 GiB of
peak process RAM and matched the independent pos2-chip file byte for byte.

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
