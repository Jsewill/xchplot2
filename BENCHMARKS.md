# Benchmarks

Single-GPU results measured September 9, 2026, at **k=28, strength=2**.
Each run measured ten plots after two warmups, including FSE compression,
file writes, and fsync. Times are completion intervals, reported as mean ±
standard deviation (σ). Output size was approximately 0.921 GiB/plot.
These measurements use the pre-1.0 cipher and raw format, not current `.gplot`
output. Use [`xchplot2 bench`](REFERENCE.md#benchmarking) to measure your system.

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
verification. k26 is a test size. At farming size k28, reusing the inactive
radix-sort key column saves 1,040 MiB in the GPU pool. See the
[Linux Radeon k28 measurements](https://github.com/Jsewill/xchplot2/blob/v0.15.0/BENCHMARKS.md#gpu-matching-with-limited-vram)
for the SYCL backend.

A further change reuses table buffers after their final GPU reader. On the
RTX 4090 it reduced the modeled native k28 persistent pool by another
3,096 MiB before the configured VRAM margin. At k26, the measured peak
process VRAM fell by 772 MiB for both the two-member strength-2 group and
the one-member strength-6 group. The shared card had 6,347 MiB available
at k28. Both builds automatically selected Minimal, produced the independent
CPU reference bytes and passed full proof verification at both strengths.

## Native CPU plotting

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

## GPU results

| GPU / build | Tier | Time, s/plot (mean ± σ) | Driver VRAM, MiB | Host RSS, GiB |
|---|---|---:|---:|---:|
| RTX 4090 / SYCL-CUB | Auto | 2.50 ± 0.10 | 11,268 | 7.30 |
| RTX 4090 / SYCL-CUB | Plain (run 1) | 3.91 ± 0.30 | 8,088 | 7.30 |
| RTX 4090 / SYCL-CUB | Plain (run 2) | 2.66 ± 0.10 | 8,057 | 7.31 |
| RTX 4090 / SYCL-CUB | Compact | 3.84 ± 0.04 | 6,012 | 14.38 |
| RTX 4090 / SYCL-CUB | Minimal | 16.40 ± 0.18 | 5,090 | 17.46 |
| RTX 4090 / SYCL-CUB | Tiny | 27.74 ± 0.55 | 1,275 | 19.53 |
| RTX 4090 / SYCL-CUB | Pinned | 27.42 ± 0.35 | 1,309 | 19.49 |
| RX 6700 XT / SYCL-HIP | Auto | 9.63 ± 0.76 | 11,232 | 7.30 |
| RX 6700 XT / SYCL-HIP | Plain | 9.76 ± 0.32 | 8,088 | 7.30 |
| RX 6700 XT / SYCL-HIP | Compact | 10.51 ± 0.63 | 5,998 | 14.41 |
| RX 6700 XT / SYCL-HIP | Minimal | 22.19 ± 0.70 | 5,076 | 17.49 |
| RX 6700 XT / SYCL-HIP | Tiny | 29.77 ± 0.34 | 1,082 | 19.58 |
| RX 6700 XT / SYCL-HIP | Pinned | 29.73 ± 0.37 | 1,082 | 19.58 |
| Arc B580 / SYCL-Level Zero | Auto | 13.75 ± 0.48 | 11,233 | 1.17 |
| Arc B580 / SYCL-Level Zero | Plain | 14.17 ± 0.57 | 8,139 | 1.14 |
| RTX 4090 / native CUDA | Auto | 2.20 ± 0.03 | 13,582 | 7.19 |
| RTX 4090 / native CUDA | Plain | 2.89 ± 0.05 | 7,372 | 7.21 |
| RTX 4090 / native CUDA | Compact | 4.59 ± 0.05 | 5,302 | 11.31 |
| RTX 4090 / native CUDA | Minimal | 19.53 ± 0.23 | 3,926 | 13.30 |
| RTX 4090 / native CUDA | Tiny | 32.65 ± 0.29 | 1,116 | 14.36 |

RTX 4090 / SYCL-CUB Plain varied between runs; both results are shown.
Unlisted configurations were not benchmarked. Native CUDA has no Pinned tier.

## Hardware and builds

All builds use Release optimizations and pos2-chip `b0da7aa`.
SYCL builds use AdaptiveCpp 25.10.0; native CUDA uses nvcc.

| Configuration | NVIDIA | AMD | Intel |
|---|---|---|---|
| GPU | RTX 4090, 24 GiB, PCIe 4 x16 | RX 6700 XT, 12 GiB | Arc B580, 12 GiB |
| CPU / RAM | Ryzen 9 5950X, 32 threads, 125 GiB | Ryzen 7 5800X, 16 threads, 31 GiB | Ryzen 5 7500X3D, 12 threads, 14.7 GiB |
| OS | Ubuntu 24.04.4 container | Native Fedora 44 | Native Fedora 44 |
| Driver / runtime | NVIDIA 610.57.04, CUDA 13.3.73 | ROCm 7.1.1 | compute-runtime 26.22.38646.6 |
| Compiler | LLVM 20.1.2; nvcc 13.3.73 | LLVM 20.1.8 | LLVM 20.1.8 |
| SYCL build | `ACPP_TARGETS=generic`, CUB on, CUDA arch 89 | `ACPP_TARGETS=hip:gfx1031`, CUB off | `ACPP_TARGETS=generic`, CUB off |
| Storage | Btrfs, Lexar NM790 NVMe | Btrfs, Kingston SV300 SATA SSD | Btrfs, WD SN810 NVMe |
| Source revision | `main` `b00ff1b`; `cuda-only` `3545835` | `main` `b00ff1b` | `main` `e523ac1` (Auto), `d9c4f80` (Plain) |
| VRAM margin | 512 MiB | 128 MiB | 128 MiB |

Intel commands use the environment prefix
`ACPP_VISIBILITY_MASK=ze NEOReadDebugKeys=1 EnableDirectSubmission=0`.

## Interpreting the results

- Driver VRAM is the peak increase in driver-reported use during a run and
  can include desktop activity. These figures are not minimum VRAM requirements.
- Host RSS is the process peak (`ru_maxrss`). Intel driver-owned host memory
  is not fully included, so Intel's RSS must not be used as a RAM requirement.
- Forced SYCL tiers used optional match scratch: 780 MiB for Plain/Compact,
  1,170 MiB for Minimal. Native CUDA Auto used D2H/Xs overlap (+2,080 MiB VRAM).
  These differences prevent a direct comparison of runtime overhead.
- Results use one GPU with no concurrent builds or plotting jobs. Tighter
  VRAM budgets, disk spilling, and shared CPU or storage resources can change
  throughput. See [memory requirements](REFERENCE.md#memory-requirements).
