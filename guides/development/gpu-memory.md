# Reducing memory use in GPU plotting

The aim is to keep a fast k28 member on a 6 GiB card and make 4 GiB
cards competitive. A computer with little host RAM should also be able
to plot. Moving a full table from VRAM into host RAM can make the second
problem worse.

## What works today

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

## Targets for k28 at strength 2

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
