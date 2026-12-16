# How CPU plotting uses less RAM

A k28 strength-2 CPU worker can generate, sort and write a member with
a **4 GiB worker allowance**. Leave RAM management on automatic for
the best speed. When RAM gets tight, xchplot2 packs the second match
table more densely so it can keep up to eight threads working.

Both the SYCL and native CUDA binaries use the same CPU generator.
This applies to local plots, grouped jobs and compute workers.

## How much memory to allow

These are per-worker allowances in MiB, rounded up. The faster layout
stores the match values directly. The dense layout spends more CPU
time packing and reading them.

| Threads | Faster layout | Dense layout |
|---:|---:|---:|
| 1 | 4,603 | 4,054 |
| 4 | 4,729 | 4,071 |
| 8 | 4,778 | 4,093 |
| 16 | 4,862 | Up to 8 threads |
| 24 | 4,907 | Up to 8 threads |

The allowance covers generation, sorting and worker overhead. The OS,
other programs, transfers, group assembly and RAM-backed output also
need space. The plotter's RAM budget controls how much work it admits.
Actual process memory also depends on the runtime and allocator.

To test the smaller layout, use an existing output directory and run
one synthetic CPU plot. The benchmark removes the output afterward.

```bash
xchplot2 bench -d cpu --cpu-workers 1 --max-host-ram 4GiB -k 28 -s 2 -n 1 --warmup 0 -o /mnt/plots
```

Use `--phase-timing on` to see `tables=dense` or `tables=direct`. For a
longer comparison, use `-n 10 --warmup 1`. Repeat without the RAM limit
to see what the machine can do when more memory is available.
See [CPU workers and memory](../hardware.md#cpu-worker-count-and-numa).

## Where the memory went

The generator matches rows in three stages. Holding both input and
output tables in full used to set the peak. Three changes reduce the
amount that must be live at once.

- **Keep only the bits needed later.** A bucket identifies the high bits
  of a match value. The first and second match tables now use 9 and 13
  bytes per row instead of 12 and 16. The final fragments use 6 bytes
  instead of 8. The initial table keeps its aligned 8-byte rows because
  it disappears before the peak and is faster to read that way.
- **Reuse memory as soon as the last reader finishes.** The four input
  sections form a cycle. Walking it backwards lets the plotter use a
  section on the left before retiring its right-hand rows. Threads
  finish each phase together. A region can then return its blocks to
  the shared pool, even while other parts of that table are still live.
- **Fit temporary work into the remaining space.** Busy sections can
  borrow unused blocks from the pool. The plotter shortens query windows
  when space is tight and can probe an index again. During sorting,
  unusually large buckets can use an in-place sort. The file writer
  consumes sorted windows aligned with complete file chunks.

The dense layout goes one step further at k28. It groups rows by
the upper 12 bits of each 16-bit match slot. Rows in the same group
share a count. Each row stores just the remaining four bits alongside
its metadata and retained X bits. That reduces the second table from
13 to 11 bytes per row, plus the counts. One side of a match can read
metadata directly. The other side reconstructs the slot from the counts
and the four saved bits, including when several rows share one slot.

A smaller window sometimes costs another pass. The useful comparison is
time to a published member at a given memory limit. More workers can
also compete for memory bandwidth. Check the measured rate before
assuming that an extra worker will help.

## What the comparison measured

The December 15–16, 2026 measurements used a Core Ultra 7 270K Plus on Linux
with RAM-backed output. The tests generated synthetic k28 strength-2
members on the CPU. They exclude network transfer, multi-member
assembly and disk latency.

### Ordinary plotting

The ten-plot comparison used one CPU worker in the SYCL executable.
Each run had the same 16 logical CPUs available, GPU plotting disabled
and one warmup plot excluded. The times include publication.

| CPU tables | RAM limit | Threads used | Seconds per plot | Peak process RAM |
|---|---:|---:|---:|---:|
| Before cache and hashing changes | 5 GiB | 16 | 6.44 | 4.70 GiB |
| Direct | 5 GiB | 16 | 5.95 | 4.65 GiB |
| Dense | 4 GiB | 8 | 8.75 | 4.03 GiB |

The cache and hashing changes reduced time per plot by 7.7% on this
workstation. The dense layout lets a smaller worker complete the same
job. The 4 GiB run includes the effect of the smaller thread count.
The full CLI process used about 27 MiB beyond the worker allowance
at its peak. No swap use was observed in any of the three runs.

### Group assembly at the same thread count

One two-member group ran twice with eight CPU threads, the same seed
and collection 7. Both runs used incremental assembly in the SYCL
executable. The limits here cover the job, including its 432 MiB
workspace. Each time includes writing the completed group.

| CPU tables | Job limit | Seconds per published member | Peak process RAM |
|---|---:|---:|---:|
| Direct | 5,360 MiB | 8.98 | 4.55 GiB |
| Dense | 4,540 MiB | 10.13 | 3.86 GiB |

The files had identical SHA-256 digests and both passed full proof
verification. This is one comparison on a RAM filesystem. Larger
groups and storage devices can change the assembly cost.

### Earlier memory comparison

Each executable ran `bench` with only the CPU selected, one worker,
two measured plots and no warmup. The previous build had a 9 GiB
worker limit and the new build had 5 GiB. Each pair used the same
CPU affinity. Compare across each row.

| End-to-end CPU benchmark | Original | First shared pool |
|---|---:|---:|
| Native CUDA build, 4 CPU threads, seconds per plot | 14.70 | 14.28 |
| Peak resident memory, 4 CPU threads | 7.68 GiB | 4.56 GiB |
| SYCL build, 16 CPU threads, seconds per plot | 6.11 | 6.60 |
| Peak resident memory, 16 CPU threads | 7.94 GiB | 4.64 GiB |

Peak memory fell by about 41% in both comparisons. The wider team
took 8% longer with smaller tables. Two plots on a shared workstation
are too few to predict the difference on another machine. In a separate 16-thread strength-3 test,
generating and sorting one fixed member took 8.50 seconds before and
9.10 seconds with the smaller tables. That test excluded writing.
The count and digest of the sorted fragments matched.

### Reference file

The [standalone CPU test](../../contrib/pos2-reference/README.md#qualify-standalone-cpu-generation)
uses a fixed group ID, collection zero and member zero. It builds the
reference writer's chunk lists and verifies full proofs after writing.
The ordinary plotter has a different writer. Compare timings within
each test.

Each column averages two fresh four-thread runs without warmup.

| Standalone CPU test | Original | First prototype | First shared pool |
|---|---:|---:|---:|
| Peak resident memory | 7.54 GiB | 4.58 GiB | 4.46 GiB |
| Generate, sort and write one member | 18.50 s | 22.68 s | 16.99 s |
| Separate proof check | 28.90 s | 28.28 s | 28.15 s |

The prototype and first shared pool ran under a 5 GiB process address-space
limit. The RAM filesystem holding the 1,002,771,036-byte output was
outside that limit. Every file matched the same reference SHA-256
and passed 50 full-proof checks. The shared pool test also builds the
reference writer's chunk lists from sorted windows, so the time
improvement includes a change to the test writer.

The first prototype reserved a fixed allowance per section. An uneven
distribution could exhaust one section while others still had spare
capacity. The shared pool removes that restriction.

In a separate four-thread test, the dense layout ran under a **4 GiB
process address-space limit** on Linux with `MALLOC_ARENA_MAX=2`.
It peaked at 3.92 GiB of resident memory and took 18.47 seconds to
generate, sort and write the file. The SHA-256 matched the same
reference. All 50 full-proof checks passed in another 28.50 seconds.
The output file still occupied separate space on the RAM filesystem.

With the default Linux allocator, the same test ran out of address
space under a 4 GiB process limit. It passed at 4,480 MiB, with
3.93 GiB of peak resident memory and about 4.13 GiB of virtual
address space. If you set a hard process limit, leave headroom above
the worker allowance. The ten-plot CLI runs used the default allocator.

## What remains to measure

A lower Linux memory requirement makes a full member worth testing on
smaller machines. It does not establish the usable memory, thermal
limits or sustained transfer rate of an Android or iOS device. See
[the proposed Pixel 7 Pro trial](mobile.md#the-first-device-trial).
