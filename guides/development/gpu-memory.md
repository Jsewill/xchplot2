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

For T3, each section reads four runs. The host writes their addresses and
starting offsets once per section, reusing the retired T2 counters.
GPU threads share that descriptor. The sort workspace and the exact
match index end before it on both backends.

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
keeps one table in VRAM. Tiny and Pinned keep the output table in host
RAM and can split the other table between RAM and VRAM.

After each table, the host sums the lengths of its 512 runs. It sends the
513 resulting offsets to the GPU once. Every loader uses the same offsets
to skip unused rows, even when it reads only part of a band.

On discrete Level Zero GPUs, the [transfer code](../../src/host/BandTransfer.hpp)
keeps the matching kernels in device memory. A run of 532,480 rows fits
in 7.11 MiB of VRAM, including metadata, X values and short keys. Columns
already on the GPU stay in place. For each upload, the CPU packs the
needed host columns into one fixed transfer window, widest first for
alignment. While the GPU reads its copy of the previous run, the CPU
can prepare the next one. Each transfer finishes before the host window
is reused, and each kernel finishes before the next upload overwrites
the device buffer. This avoids writing to scattered addresses across
several GiB of host memory, which triggered compute engine resets on an
Arc B580. A pageable batch writer lends its window during matching.
Other paths reserve an additional 7.11 MiB of host RAM.

Minimal writes the last half of the fragments directly into retired
sections of the second table. If X-bits still occupy a section, only the
last quarter goes directly to the GPU. Each bin stays within its own band.
The final sort packs rows from the front without overwriting a later bin.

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
| 13 | Minimal keeps both left halves in T2. Tiny and Pinned save the right input’s X values for the next T1 section. All three keep one left half in T3. |
| 19 | Both left halves stay in VRAM. Neither input needs a second load. |

With 13 columns, Minimal borrows both output pages of a T2 band to sort
its right input once. The permutation frees both pages before the first
scatter. T2 reuses the match index for the scatter keys and X values
until the next match rebuilds the index. When the right input and its
index are intact, CUDA and HIP can reuse the index for the next left
slice. All slices share one bounded output page. The host checks its row
count before scattering the results.

The T2 keys replace T1 keys after their last read. Half of the X-bits fit
in retired metadata. The remaining X-bits and short keys can each use
520 MiB of spare VRAM to reduce host traffic. When host RAM is tight,
the producer can move the X-bits between retired sections instead.
This saves 520 MiB of host RAM at the cost of two transfers. The VRAM
reservation stays the same.

A batch, group producer or compute worker subtracts the caller's buffers
from its RAM allowance. Spare VRAM below the next sorting window can
hold short keys in 32.5 MiB bands, up to 520 MiB. If host RAM still
runs short after reusing the X-bits, the plotter tests smaller windows.
It keeps the widest one that covers the shortfall.

Tiny and Pinned can then move the beginning of the first metadata table
to VRAM in 65 MiB pages. Every run stays within one allocation, including
the X-bits in the last 16 pages. At least one page stays in RAM so the
group writer can borrow its 64 MiB transfer window. The second table
stays contiguous for the writer. With unequal tables the producer waits
for the writer before partitioning the next member's input into that
second table.

Workers advertise the VRAM needed for the selected layout and check
the grant again when accepting work. Replot review, migration and GPU
recovery use the same calculation.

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

With a separate pinned output slot, Minimal can copy each sorted band
to the writer while the GPU sorts the next band. Tiny and Pinned can
hand the sorted table to the writer and take an empty slot for the
next member. A group producer can lend a finished host table to one
reader at a time. It waits for the reader to release the table before
reusing it. A pageable writer uses a bounded transfer window.

The writer waits for the last transfer. If generation fails, the
plotter waits for pending transfers before releasing their buffers.

When a worker streams a member in tiles, the packed Compact, Minimal,
Tiny and Pinned layouts reuse the first metadata table as the transfer
window. An isolated worker writes directly into a shared result buffer.
Its RAM grant includes that buffer once, the worker's own peak and the
small header used to hand over the result.

See the [measurements with VRAM caps](../measurements/gpus.md#december-17-k28-plotting-with-less-memory)
and [memory requirements](../hardware.md#memory-requirements).

### Tiny replay

The k28 plotter can trade additional GPU work for a lower combined
RAM and VRAM requirement. It first checks whether an ordinary
in-memory layout fits. In a batch, replay needs one output slot. An
explicit choice of a different tier, multiple drain slots or the `min`
spill policy preserves the requested behavior.
[Try both memory limits](../hardware.md#use-host-ram-and-disk-spill).

By default, the planner compares one, two and four passes. Each pass
rebuilds T1 and T2. Narrow slices can make the GPU scan the same
input many times, so two wide passes can beat a single narrow one.
The planner estimates relative read traffic from the number of scans
and the original row widths. It considers the space saved by packing
rows when deciding which layouts fit.

In development builds after 0.17.0, the planner can also store a
12-bit prefix once for all the rows that share it. The GPU counts
rows by prefix, computes their starting positions and places the
rows together. The resulting end positions let it recover the prefix
when reading the rows. It checks counts even for bins that the
current pass will discard.

This [indexed layout](../../src/host/ReplayColumns.hpp) stores 44 bits
per T1 pair in a multi-pass layout. A T2 row keeps 56 bits of metadata
plus 40 bits for its key and X values. A section used only on the left
needs just 16 bits in that second column. Each column also needs its
own directory. Sixteen runs can share storage because their final
read releases them together.

With tighter limits, the worker can also rebuild the tables for each
output range. To allow this, use `--tier tiny` for grouped jobs or a numeric
`--max-host-ram` with `--no-auto-spill` for `batch` and `bench`.

Grouped jobs budget the producer and the destination separately.
If the consumer waits for its first tile before allocating the result,
the producer can use that RAM during matching. The planner still leaves
enough room for the merge and the result to coexist. A raw member
needs space for a full output table.

#### One pass with extra host RAM

For one pass, the worker keeps the entire second table in packed rows
split between the GPU and RAM.
It stores each band of X values on one side of that boundary. A band
stays live until the last slice that needs it has finished. As each
input retires, its storage becomes available for the next table.

The planner first tries to sort a whole right band with a full search
index. Both sort buffers must stay intact until the sort finishes.
The worker then reuses the unused end of the workspace for the index.
If the full index still won't fit, a smaller prefix index lets the
worker check the full keys within each prefix. Both options use the
same number of scans.

If the whole band still won't fit, the worker sorts it in two, four,
eight or sixteen pieces. Each piece uses a prefix index and sees every
corresponding left input. A repeated key can cross a slice boundary
without losing any matches. Splitting a band saves VRAM at the cost of
reading the same left rows more often.

After reserving space for the tables and readback, the planner gives
three additional columns priority over optional cached rows. When
they fit, T2 and T3 can process twice as many right rows together and
read the left rows half as often.
The final merge uses the CPU threads available to the worker and two
ranges of RAM freed by the input tables. The writer can then compress
each sorted band.

#### Two or four passes with less host RAM

Each pass needs only the T2 sections it will match. Two passes use
three sections at a time. The middle section serves first as the left
input, then as the right input, so the worker can release it after
that second use. Four passes need only two sections at a time.

In both cases one section is used only on the left. The GPU can
discard its match keys and pack two 28-bit X values into each 56-bit
slot. The initial 32-bit X bands stay on the GPU when they fit.
With less VRAM, entire bands can move to system RAM and the worker
can sort the right input in smaller pieces.

Discrete Intel GPUs and Radeon devices that need bounded transfers use
one registered host window. The CPU copies rows between this window and
the host table. To reduce those copies, the planner moves as many whole
runs as will fit into spare VRAM. It leaves the configured VRAM margin
free and allows extra headroom for optional cached rows. Each pass
uses the same split.

On HIP, each plot has its own ordered queue in the worker's device
context. Large replays also drain and replace the queue at pass
boundaries so submission records don't accumulate. Copies between
GPU columns can stay in order without a host wait. Transfers through
the host window still finish before its next use. The worker checks
for asynchronous errors before handing the result to the writer.

The GPU produces sorted rows in 16 bands. The host saves the earlier
runs as differences in the [CPU replay format](cpu-memory.md). As the
last run arrives, the CPU merges it directly with those saved rows,
one tile at a time. Each tile contains complete chunks and needs at
most 16 MiB for the merged rows. The writer can begin encoding without
storing another complete run.

When a single pass sorts a whole band on the device, the writer can
use **one tile instead of a whole band** for readback. The GPU finds
the 16 tile boundaries in the sorted rows. Each transfer delivers
one complete tile to the encoder, reusing the same host buffer. The
writer checks the order, key range and total row count. The planner
tries this before splitting a sort or repeating the match. It charges
the actual table and readback allocations plus a runtime allowance,
so a job can fit in less than 1 GiB of host RAM.

If the tables fit but the saved rows would exceed the RAM limit, the
worker can divide the 16 bands into ranges. It makes two or four passes
per range. For example, when six bands fit, the worker takes six, six
and four bands. With four passes per range that takes 12 passes per
member. Limiting each range to four bands would take 16.

The planner reserves RAM for the widest range. The worker checks totals
across all bands on each pass but copies only the fragments in the current
range. The writer checks band order, the length of the final range and the
total row count before publication. The destination stays allocated across
ranges, so the next pass must fit alongside it.

The planner also counts the scans needed to reconstruct individual inputs
in smaller windows. This lets it compare the two approaches without
assuming a particular GPU speed.
[`ReplayLayout.hpp`](../../src/host/ReplayLayout.hpp) defines which
tables must fit in memory at the same time.

#### How smaller windows reduce both memory budgets

With 1 GiB of RAM and 1 GiB of VRAM, even the X values alone would fill
the device. The GPU keeps just four bits per X to identify its band.
It reconstructs the X values and their keys when reading that band.
This index occupies 128 MiB.

The worker builds the 16 output bands in order. At those limits, native
CUDA can handle eight bands at once in two passes. The SYCL runtime
reserves more host space, so a smaller window can be a better fit.

Extra RAM lets the worker accumulate all 16 bands or cache up to four
right inputs. Each input consists of eight slices of four bins each.
The worker can put some bins on the GPU and leave the rest in RAM.
Wider windows can save a pass. Caching more inputs reduces how often
each pass rebuilds the left side. The planner checks widths from one
to 16, including the shorter final range. It estimates the work of
rebuilding inputs and probing the index. If two layouts tie, it
prefers the one expected to transfer fewer bytes.

The cache can borrow space from unused bands and the ends of
unfinished bands. The writer keeps enough room for the next
contribution, including a partially filled word. A few extra bins
can then complete a whole input. For example, `-extra16` in the
pipeline name means 16 bins stay allocated between steps.

The planner can also move one of the four right bands of T1 to the
GPU, even when some T2 bins stay in RAM. It checks that the band
fits beyond the output rows with the VRAM margin intact. This frees
host space and avoids copying the band for each probe. Look for
`-gpu-t1` in the pipeline name.

The worker visits neighboring sources in reverse order. The last part
of one left input is then the first part of the next right input. It
can reuse those rows without rebuilding them or keeping a larger cache.

With less VRAM, the planner can move the left input to RAM while
keeping all four bit planes on the GPU. If necessary it moves three
planes to RAM as well. The worker then copies only the planes needed
by each probe and can produce as little as one output band per pass.

The GPU splits the right input by the section that produced it and probes each
part with every corresponding left input. This preserves matches even
when equal keys fall in different slices or the GPU returns rows in a
different order between passes.

The host merges one sorted contribution at a time. It reuses the
retired first table for the merge while keeping the second table
available for the next probe. Each row in a band has 52 variable bits.
The [saved band](../../src/host/ReplayBand.hpp) stores the low 28 bits
directly and encodes the upper 24 in a bitmap using Elias–Fano coding.
This bounds the memory used by unfinished ranges even for repeated rows
or large gaps.
Once a range is complete, the writer compresses whole chunks straight
into the pending output file and builds the group index incrementally.
A failed pass or an incomplete range prevents publication. Only the
final plot needs space on the destination.

Rebuilding rows for each range costs much more GPU time. The planner
tries ordinary in-memory layouts and the larger replay layout first.
For batch jobs, the smaller windows require an explicit host limit
and `--no-auto-spill`.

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
