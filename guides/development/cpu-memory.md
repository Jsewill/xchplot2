# How CPU plotting uses less RAM

A k28 strength-2 CPU worker can generate, sort and write a member with
a **4 GiB worker allowance** and up to **24 threads**. Leave RAM
management on automatic unless you need to reserve space for other
work. When less RAM is available, the plotter can pack the second
match table more densely and reduce the thread count.

Both the SYCL and native CUDA binaries use the same CPU generator.
This applies to local plots, grouped jobs and compute workers.
For GPU workers, see [reducing memory use in GPU plotting](gpu-memory.md).

## How much memory to allow

These are per-worker allowances in MiB, rounded up. The direct layout
stores the match values alongside each row. The dense layout groups
rows that share part of a match value. Packing takes CPU time, but
smaller rows can let more threads work at the same time.

| Threads | Direct (MiB) | Dense (MiB) |
|---:|---:|---:|
| 1 | 4,475 | 3,864 |
| 4 | 4,601 | 3,890 |
| 8 | 4,649 | 3,924 |
| 16 | 4,734 | 3,994 |
| 24 | 4,779 | 4,063 |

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
  section on the left before retiring its right-hand rows. The first
  section read on the right will be needed again on the left, but its
  match slots can go. The dense layout keeps seven bytes per row for
  that last pass, saving about 128 MiB at k28.
- **Fit temporary work into the remaining space.** Queries use the
  same packed rows as the tables. The dense layout can process a batch
  in quarters and reuse the space for new matches as each quarter
  finishes. If a batch would be too small, threads can share an index
  and probe it directly. During sorting the dense layout releases each
  quarter of the source data as soon as its last window is sorted.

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

These tests generated synthetic k28 strength-2 members on Linux with
RAM-backed output. They exclude network transfer and disk latency.

### Ordinary plotting

See the [four-CPU comparison](../measurements/processors.md#december-16-cpu-memory-comparison)
for ten-plot averages and peak memory at 4 GiB and 5 GiB. Each plot
was a separate file. A grouped job also needs room for assembly.

In a separate comparison on the Core Ultra 7 270K Plus, the SYCL
executable had 16 logical CPUs available and a 4 GiB worker allowance.
After one warmup, the earlier build averaged 9.57 s/plot over ten
plots and the updated build averaged 6.70. Peak process RAM fell
from 4.02 to 3.77 GiB. Both runs used the CPU alone.

### Time through group publication

The same Core Ultra had all 24 logical CPUs available for two-member
groups. Both SYCL builds had a **4,540 MiB job limit**, including a
432 MiB assembly workspace. Each build published the same group twice,
in opposite test orders. These times include generation, assembly and
publication. Verification ran separately.

| CPU generator | Threads used | Seconds per published member | Peak process RAM |
|---|---:|---:|---:|
| Earlier dense | 8 | 10.14 | 3.86 GiB |
| Updated dense | 24 | 7.20 | 3.74 GiB |

All four groups matched byte for byte and passed full proof checks.
The gain came with more threads. At a fixed eight threads, the updated
layout saved memory with a small time cost in the comparison below.

### Earlier cache and hashing changes

This ten-plot comparison used one CPU worker in the SYCL executable
on a Core Ultra 7 270K Plus. The dense layout was then
limited to eight threads. Each run had the same 16 logical CPUs
available, GPU plotting disabled and one warmup plot excluded.
The times include publication.

| CPU tables | RAM limit | Threads used | Seconds per plot | Peak process RAM |
|---|---:|---:|---:|---:|
| Before cache and hashing changes | 5 GiB | 16 | 6.44 | 4.70 GiB |
| Direct | 5 GiB | 16 | 5.95 | 4.65 GiB |
| Dense | 4 GiB | 8 | 8.75 | 4.03 GiB |

The cache and hashing changes reduced time per plot by 7.7% on this
workstation. The earlier dense run includes the effect of using fewer
threads. Its full process used about 27 MiB beyond the worker allowance
at its peak.

### Group assembly at the same thread count

With eight CPU threads, the Core Ultra used less memory with dense
tables but took longer to publish. Each run used the same two members,
collection 7 and incremental assembly in the SYCL executable. The job
limit includes the 432 MiB assembly workspace.

| CPU tables | Job limit | Seconds per published member | Peak process RAM |
|---|---:|---:|---:|
| Earlier direct | 5,360 MiB | 8.98 | 4.55 GiB |
| Earlier dense | 4,540 MiB | 10.13 | 3.86 GiB |
| Updated dense | 4,540 MiB | 10.59 | 3.66 GiB |
| Updated dense | 4,380 MiB | 10.40 | 3.66 GiB |

All four files had identical SHA-256 digests and passed full proof
verification. These are single runs on a RAM filesystem. Larger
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

The updated dense layout completed the same four-thread test under
a **3,904 MiB process address-space limit** with the default Linux
allocator. Peak resident memory was 3.55 GiB. Generating, sorting and
writing took 18.88 seconds. The SHA-256 matched the reference and all
50 full-proof checks passed in another 28.41 seconds.

At a **3,876 MiB** process limit, the generator automatically dropped
to one thread. It used 3.53 GiB of resident memory and took 59.09
seconds to generate, sort and write. The file still matched the same
digest and passed all 50 full-proof checks. The extra 28 MiB in the
first test let the same machine use all four threads.

The earlier dense layout needed an allocator setting to finish under
a 4 GiB process limit on this machine. The updated generator allocates
the match indexes together and releases sorted input in sections.
The file still needs separate space on the RAM filesystem. Allow
headroom for the full application if you set a hard process limit.

## Experiments below 4 GiB

### Can one k28 member fit in 3 GiB?

**Yes, in a standalone experiment.** The CLI still needs the
[ordinary worker allowance](#how-much-memory-to-allow). The prototype
trades speed for space. On a Core Ultra 7 270K Plus, generating, sorting
and writing the [strength-2 reference file](#reference-file) took
**478.69 seconds** at 3 GiB, compared with 18.88 seconds in the earlier
3,904 MiB test.

| Four CPU threads, 3 GiB process limit | Generate and sort | Write | Verify | Peak resident RAM |
|---|---:|---:|---:|---:|
| Core Ultra 7 270K Plus | 476.49 s | 2.20 s | 29.96 s | 2.71 GiB |
| Ryzen 9 5950X | 602.73 s | 3.76 s | 44.27 s | 2.71 GiB |

Each row shows one run on December 20 with two allocator arenas, 2 MiB
thread stacks and a Linux address-space limit. The output needed another
956 MiB on a RAM filesystem outside that limit. Both runs used no swap
or disk scratch. Each file matched the reference SHA-256 and passed
all 50 full-proof checks.

The prototype rebuilt only the rows needed for each part of the
final match. It kept the initial X values in four bytes each, rebuilt
their match slots on demand and stored completed sections as sorted
differences. Large differences used extra words. The final merge
preserved duplicate fragments. Reusing the initial table across
adjacent sections whenever they fit reduced the number of passes over
the X values from 408 to 270. In one run per version on the Core Ultra,
generation and sorting fell from 550.73 to 476.49 seconds.

A smaller k20 test scaled the row budget down to 8 MiB, equivalent
to 2 GiB of row space at k28. It ran out of space in the last section.
A full k28 run under 2 GiB remains unproven.

### What remains to measure

The current [memory model](../../src/host/CpuPlotMemory.hpp) puts matching
at **3,890 MiB** and sorting at **3,832 MiB** for this worker, rounded up
with worker overhead. These phases run in sequence. Both must fit.
Dropping to one thread saves only 26 MiB on the overall allowance.
These are allocation estimates. Measure the whole process separately,
including any network buffers and assembly running in it.

1. **Measure delivery over a busy network.** The [CPU pool worker](../../src/host/ComputeWorker.cpp)
   now packs [sorted windows](../../src/host/CpuTables.hpp) and sends
   the chunk index before the packed words. A slow receiver holds at
   most one outgoing member. The worker releases sent pages and waits
   for delivery before generating the next member. Joint encoding still
   needs all the requested members, which the worker keeps in compact
   form. The [initial tests](../measurements/processors.md#december-20-cpu-worker-delivery)
   used an in-process receiver and a rate-limited local pipe. Measure
   how much time the worker spends waiting on an actual network.
2. **Reuse more of each pass.** At the nominal 2²⁸ rows, the second
   table alone takes 2,816 MiB at 11 bytes per row, before counts and
   temporary space. Measure how many sections can share an initial
   table. Compare the time saved with the extra space needed for
   partially filled buckets and the final merge.
3. **Compare recomputation with sequential scratch.** On machines with
   suitable scratch, test writing only the sections that exceed the RAM
   budget. One nominal quarter of the second table is 704 MiB before
   indexing. Account for reads, writes and the user's scratch limits.
   Keep the [Pixel trial](mobile.md#the-first-device-trial) free of
   internal flash scratch.

Compare ten members after warmup at each limit. Check output bytes
against the current generator and verify full proofs. Measure peak
resident memory, swap, scratch traffic and seconds per published member
for single files, groups and pool deliveries. Repeat on physical phones
to check application memory limits, sustained speed and thermal throttling.
