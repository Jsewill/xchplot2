# How CPU plotting uses less RAM

At k28 and strength 2, one four-thread CPU worker now needs a **4.62 GiB
memory allowance**, down from 8.28 GiB. That frees about 3.66 GiB for
other work. Both the SYCL and native CUDA builds use the same CPU code.
Local plotting, the planner and compute workers use the new sizes
automatically.

## How much memory to allow

| Threads for one CPU worker | Previous allowance | Current allowance |
|---:|---:|---:|
| 1 | 8.08 GiB | 4.49 GiB |
| 4 | 8.28 GiB | 4.62 GiB |
| 8 | 8.31 GiB | 4.67 GiB |
| 16 | 8.36 GiB | 4.75 GiB |
| 24 | 8.40 GiB | 4.79 GiB |

These rounded figures cover generation, sorting and worker overhead.
A compute worker also needs space for transfers and any members held
for the same request. A controller may need additional memory to assemble
a group. Leave room for the OS, the harvester and any RAM-backed output.

To try one synthetic plot with one CPU worker, choose an existing output
directory and run the following command. The benchmark removes its output
after publication.

```bash
xchplot2 bench -d cpu --cpu-workers 1 --max-host-ram 5GiB -k 28 -s 2 -n 1 --warmup 0 -o /mnt/plots
```

The limit applies to the modeled batch allocation. The thread count
depends on available CPUs and RAM. For a longer comparison, use
`-n 10 --warmup 1` and compare the time per completed plot. See
[CPU workers and memory](../hardware.md#cpu-worker-count-and-numa).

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

A smaller window sometimes costs another pass. The useful comparison is
time to a published member at a given memory limit. More workers can
also compete for memory bandwidth. Check the measured rate before
assuming that an extra worker will help.

## What the comparison measured

The December 15, 2026 measurements used a Core Ultra 7 270K Plus on Linux
with RAM-backed output. The tests generated synthetic k28 strength-2
members on the CPU. They exclude network transfer, multi-member
assembly and disk latency.

### Ordinary plotting

Each executable ran `bench` with only the CPU selected, one worker,
two measured plots and no warmup. The previous build had a 9 GiB
worker limit and the new build had 5 GiB. Each pair used the same
CPU affinity. Compare across each row.

| End-to-end CPU benchmark | Previous | Current |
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

| Standalone CPU test | Previous | First prototype | Current |
|---|---:|---:|---:|
| Peak resident memory | 7.54 GiB | 4.58 GiB | 4.46 GiB |
| Generate, sort and write one member | 18.50 s | 22.68 s | 16.99 s |
| Separate proof check | 28.90 s | 28.28 s | 28.15 s |

The prototype and current test ran under a 5 GiB process address-space
limit. The RAM filesystem holding the 1,002,771,036-byte output was
outside that limit. Every file matched the same reference SHA-256
and passed 50 full-proof checks. The current test also builds the
reference writer's chunk lists from sorted windows, so the time
improvement includes a change to the test writer.

The first prototype reserved a fixed allowance per section. An uneven
distribution could exhaust one section while others still had spare
capacity. The shared pool removes that restriction.

## What remains to measure

A lower Linux memory requirement makes a full member worth testing on
smaller machines. It does not establish the usable memory, thermal
limits or sustained transfer rate of an Android or iOS device. See
[the proposed Pixel 7 Pro trial](mobile.md#the-first-device-trial).
