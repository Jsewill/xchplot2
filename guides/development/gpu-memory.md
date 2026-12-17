# Reducing memory use in GPU plotting

The aim is to keep a fast k28 member on a 6 GiB card and make 4 GiB
cards competitive. A computer with little host RAM should also be able
to plot. Moving a full table from VRAM into host RAM can make the second
problem worse.

## What works today

Both the SYCL and native CUDA plotters can now keep a k28 member
inside a smaller VRAM allowance. A worker chooses the layout when it
reserves memory. Two offers can have the same tier and different
requirements. On a budget change the worker checks both the tier and
its allocation size before reusing a producer.

The following layouts apply to one discrete GPU using CUDA, HIP or
Level Zero. They preserve the member format. The regular layout remains
available when it fits, including cases where it can spill tables to disk.
Split pipelines, integrated devices, OpenCL and the experimental Metal
backend do not use these kernels.

### Pool, Plain and Compact

A k28 column of 32-bit values occupies 1,040 MiB including row headroom.
The reduced Pool and Plain layouts use five columns in place of seven.
Each section has two readers. After its last use, its space can hold the
next table. The order 0 → 2 → 1 → 3 → 0 keeps section zero intact until the
wraparound match.

The high four bits of a key determine its bin. Store the next eight in
the unused byte above the 56-bit metadata and the final 16 in a separate
column. Keep the X-bits in aligned 32-bit words. This lets the GPU
reconstruct exact keys, including duplicate keys with distinct values.

Compact stages one section at a time. On CUDA and HIP it reads the
mapped keys to count and distribute rows, then sorts each bucket in a
retired tile on the GPU. If a bucket would overflow the tile, the input
is still intact. The sorter can borrow half the metadata allocation for
a full key column and restore the metadata before the next stage.

### Minimal, Tiny and Pinned

Split a table into 16 bands. Each of 32 producers writes a run in each
band. The left side of a match can be read directly. The right side needs
only its own band sorted. The last stage sorts fragments within each band
and joins the bands in key order, eliminating a separate merge. Minimal
keeps one table in VRAM. Tiny and Pinned keep both working tables in RAM.

The worker selects a window in units of 65 MiB. It keeps that allocation
for the member, even if another process releases memory. In T1 the GPU
loads just the X values for the unsorted side. In T2 and T3 each extra
column can save another read over PCIe.

| Columns | What fits |
|---:|---|
| 6 | T2 reads half a left band at a time and T3 reads a quarter. The sort workspace holds the right X-bits between the T3 sort and index build. |
| 7 | T2 reads a full band and T3 reads half. T2 stores output in the retired permutation indices. |
| 8 | T3 reads a full band. T2 can keep the last left slice when the right band changes. |
| 10 | T1 keeps the full left section. T2 can keep one left half and T3 one band across right-side sorts. |
| 13 | T2 and T3 keep a left half while processing its right bands. |
| 19 | Both left halves stay in VRAM. Neither input needs a second load. |

The T2 keys replace T1 keys after their last read. Half of the X-bits fit
in retired metadata. The remaining X-bits and short keys can each use
520 MiB of spare VRAM to reduce host traffic. When host RAM is tight,
the producer can move the X-bits between retired sections instead.
This saves 520 MiB of host RAM at the cost of two transfers. The VRAM
reservation stays the same.

A batch, grouped job or compute worker checks how much RAM remains after
reserving the caller's buffers. A worker uses the same layout when it
advertises and accepts work. A replot review and the corresponding
migration both use the smaller workspace. A worker recovering from a GPU
failure also probes with that layout.

A bounded reserve holds rows that exceed one run's capacity. Other runs
in the same bin can take those rows. If the bin or reserve is exhausted,
generation fails before publishing an incomplete member. This is still a
limit for extremely uneven inputs.

The [sizing code](../../src/host/ResidentSizing.hpp) accounts for the
index, sorting workspace, reserve and scatter counters. Both backends
use the same [whole-table](../../src/host/ResidentMatch.hpp) and
[banded](../../src/host/BandedMatch.hpp) layouts. For streaming batches
with a tight RAM budget, the writer can borrow retired metadata. While
the CPU compresses that member, the GPU can start generating the next one.
It waits before reusing the shared table. Compression releases the slot
after its final read. The job counts a member as durable only after the
writer finishes publishing it.

With separate pinned output slots, Tiny and Pinned can hand the sorted
table to the writer and take an empty slot for the next member. A group
producer can lend a finished host table to one reader at a time. It
cannot reuse the table until the reader releases it. Both paths keep
the sorted fragments in place. A pageable writer uses a bounded transfer
window instead.

Tiny and Pinned can download a finished band while the GPU sorts the
next one. The writer waits for the last transfer. If generation fails,
the plotter waits for pending transfers before releasing their buffers.

When a worker streams a member in tiles, the packed Compact, Minimal,
Tiny and Pinned layouts reuse the first metadata table as the transfer
window. An isolated worker writes directly into a shared result buffer.
Its RAM grant includes that buffer once, the worker's own peak and the
small header used to hand over the result.

See the [measurements with VRAM caps](../measurements/gpus.md#december-16-packed-k28-matching)
and [memory requirements](../hardware.md#memory-requirements).

### Regular layouts

At k28, Minimal splits the matching and sorting work into smaller
pieces. In SYCL, the second match runs in at least 16 passes. The last
match processes four ranges of keys per pair of sections, loading the
pair once. The largest set of temporary outputs takes 325 MiB.

SYCL also borrows the last table's two halves for X-bits and keys.
The normal sort reads both columns before that table is produced.
If the sort has to merge separate runs, the GPU holds the X-bits
while those runs use both halves. Reusing the columns saves 2,080 MiB
of host memory in grouped Minimal jobs and supported Linux k28 batches.
Compact can reuse its merged key buffer for the second match, saving
up to 1,040 MiB of host staging.

Native CUDA processes the metadata in eight tiles. After gathering the
metadata, each thread replaces its own row index with the corresponding
X-bits. With the indexed sort, the next match can use that column on
the GPU. A split pipeline still transfers the column to its next device.
Near the admission limit, CUDA can write the second table's keys straight
to pinned host memory and split the last match into smaller ranges.
This leaves room for the exact target index in both matches.

See [the measurements](../measurements/gpus.md#december-16-limited-vram)
and [current memory requirements](../hardware.md#memory-requirements).

## Original targets for k28 at strength 2

These are design targets for the GPU working set in GiB, before driver
and safety margins. They are **not measured requirements**. Use the
[current hardware guide](../hardware.md#memory-requirements) to size a job.

| Tier | Target | Main opportunity |
|---|---:|---|
| Pool | 5–6 | Keep all matching on the device with fewer live columns |
| Plain | 5–6 | Retire sorted input regions during the next match |
| Compact | 3.5–4.5 | Keep more of the sorted table on the device |
| Minimal | 2.5–3 | Bound both the gather and final sort workspace |
| Tiny | 0.75–1 | Reduce the size and number of transfers |
| Pinned (SYCL) | Measure with Tiny | Reduce page-locked host memory and transfer costs |

## What to try

The original proposal below also guides future experiments. Compare
the packed and wider paths where both fit. The packed kernels currently
use fixed band widths. It remains worth testing intermediate widths
and asynchronous transfers, especially on slower PCIe links. A physical
low-memory card and a supported Apple GPU still need separate measurements.

1. **Store only the bits the next operation needs.** A sorted bucket
   supplies part of a match key. Test shorter keys in aligned columns.
   The [CPU layout](cpu-memory.md) stores a second-table row in 11
   bytes plus counts. Saving five bytes across the full k28 allocation
   would save about 1.27 GiB in that table alone. A GPU may run faster
   with wider, aligned loads. Include indexes and temporary buffers in
   the comparison.
2. **Retire input regions after their final reader.** Follow both sides
   of every section pair. Keep the wraparound section alive, and wait
   for pending copies and kernels before overwriting a region.
3. **Reduce transfers.** Keep host staging and PCIe payloads packed.
   Check whether a saved transfer also lowers peak host memory or
   reduces scratch writes.
4. **Combine partitioning, matching and sorting.** Use known bucket
   boundaries to skip redundant work. Try to write sorted output
   ranges directly. Preserve duplicate matches and handle uneven
   buckets without dropping rows.
5. **Adapt to available memory.** Size temporary work from the remaining
   grant. Keep the existing fast path when memory permits and retain a
   bounded fallback when the new layout would overflow.
6. **Compare both backends.** Test native CUDA and SYCL on NVIDIA,
   SYCL on AMD and Intel, and Metal on supported Apple hardware when
   available. Keep the same plot format across all paths.

## How to judge a change

Compare the same inputs at the same VRAM and host RAM limits. Measure
peak VRAM, resident and pinned host memory, bytes transferred, scratch
writes and time per published member. Check each phase, since reducing
one table can leave the sort as the new peak. Repeat in reverse order
with warm kernels and record competing loads.

Check [byte parity and full proofs](../../CONTRIBUTING.md#check-proofs-and-publication)
for fixed member identities, including higher strengths and narrow
budgets. Recheck group assembly and interrupted work before changing
automatic selection. See the [GPU measurements](../measurements/gpus.md)
for earlier results.
