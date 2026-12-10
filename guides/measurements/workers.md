# Compute pool and delivery measurements

These comparisons measure how many members reached durable storage with different worker, network and RAM arrangements. The last worker to register need not be the fastest route for the last group.

[Find a measurement by topic](../../BENCHMARKS.md#compute-pool-and-delivery-measurements) · [Run a benchmark](../verify-and-bench.md#benchmark-a-device)

## More output HDDs with one GPU worker

On November 19, 2026, `fill` at `2e41083` ran on up to 16 independent
output HDDs with one RTX 4090 worker slot, 10 GbE, eight plotting CPU
workers and a 32 GiB plotting RAM budget. Each drive received one fresh
three-member k=28 group with automatic construction and checkpointing.
Each table entry is the mean of two runs without an untimed plotting warmup.
Seconds per member include launch through publication of the last group.

| Output HDDs | Members published per run | Mean seconds per published member |
| ---: | ---: | ---: |
| 1 | 3 | 6.68 |
| 2 | 6 | 5.53 |
| 3 | 9 | 5.33 |
| 4 | 12 | 5.48 |
| 8 | 24 | 5.61 |
| 16 | 48 | 16.36 |

Through eight HDDs the groups used zero scratch. At 16, automatic
construction selected external storage on the output HDDs. The worker
sent one contribution per task, compared with three members per task on
eight drives. To produce 47.73 GB of plots, the 16 disks recorded 108.3 GB
of writes and 49.56 GB of reads per run. The highest one-second samples
were 588 MB/s of aggregate disk writes and 1.92 Gb/s of inbound traffic.
The same 16 drives sustained 3,328 MB/s in the independent sequential
write test.

A fixed-work comparison placed eight groups on each of two HDDs. Across
two runs, those drives published 48 members at 6.15 s/member with zero
scratch. The default 16-drive layout took 2.66 times as long for the
same number of members.

With all 16 HDDs and `--destination-temp off`, one additional run took
6.61 s/member, 59.6% less time than the 16-drive default. Incremental
construction grew partial groups one member at a time. The drives recorded
47.8 GB of reads and 96.5 GB of writes. All 16 files matched the SHA-256
digests of the full-proof-verified outputs from the default run.

## Worker assembly and destination writer count

Four empty HDDs on the storage host each received a three-member k=28 group.
The owner had 32 GiB of plotting RAM and eight plotting threads. One RTX 4090
worker with eight CPU threads sent the same seeded plots over dedicated
10 GbE. All six runs used three-member batches and wrote the same four files.
Each row is a single run. Timing starts at process launch and ends after the
owner reports durable publication. The timestamps were sampled every 50 ms.
Worker phase timing was enabled for the fixed-format comparisons.

| Active destination writers | Worker output | First group (s) | Full fill (s/member across 12 members) |
| ---: | --- | ---: | ---: |
| 1 | Whole encoded group | 19.2 | 6.57 |
| 2 | Whole encoded group | 38.2 | 6.35 |
| 3 | Whole encoded group | 57.4 | 7.24 |
| 1 | Packed members | 27.7 | 9.54 |
| 2 | Packed members | 29.5 | 7.40 |
| 3 | Packed members | 47.0 | 6.34 |

Three writers helped when the owner assembled packed members. For whole-group
worker assembly, two writers gave the shortest fill and one writer published
the first group earliest. All outputs matched previously full-proof-verified
files by SHA-256, and a fresh full-proof check ran for each configuration.

After the first publication, a separate reference reader opened one of the
new groups and looked up a fresh challenge every 9.375 seconds. Across these
six fills, the 37 open-plus-lookup times had a median of 66.37 ms and a
maximum of 119.9 ms. All finished within the farming model's eight-second
deadline. The reader shared the host page cache with the writer. The live
harvester had zero plots during these tests.

On eight empty HDDs with a 4 GiB owner budget, both scratch formats used
the same two-writer limit, single-member batches, seed and 24 members.
The packed receiver wrote fragment tiles directly to temporary HDD space.
Disk traffic below sums the physical block counters on the eight drives
through process exit, including the concurrent reference reader. Transferred
bytes come from the owner's compute protocol counters. GB are decimal.

| Scratch input | Seconds per published member | GB received/member | GB read from HDDs/member | GB written to HDDs/member |
| --- | ---: | ---: | ---: | ---: |
| Worker-encoded contributions | 10.17 | 1.058 | 1.034 | 2.249 |
| Packed fragments | 10.67 | 1.158 | 2.191 | 3.411 |

The packed format increased transfer size and added a scratch write and
read before compression. Compressed contributions finished the fill 12
seconds earlier. All eight files matched across formats. The 10 GbE
interface averaged 0.871 Gb/s receiving encoded contributions and
0.908 Gb/s receiving packed fragments. Their highest five-second rates
were 1.77 and 1.94 Gb/s, respectively. At one new member every 2.2 s,
these payload sizes would supply an average of 3.85 or 4.21 Gb/s from
one GPU, before network overhead.

With one group per drive and both choices set to `auto`, the planner used
two active destinations and three scratch HDDs per group, with six scratch
HDDs in use at peak. All 24 members arrived as compressed contributions.
The first group was durable in 62.33 s and the last in 244.88 s, or
10.20 s/member.

On the same compressed-scratch workload, using eight codec lanes on the
worker reduced encoding wall time from 2.431 to 1.154 s/member. Member
generation kept its eight-thread grant in both runs and averaged 2.183
and 2.233 s/member, respectively. The time to
publish all 24 members changed from 10.23 to 10.17 s/member. Each setting
ran once. The faster codec freed worker time, with little change in the
time to finish this HDD workload.

With 16 empty HDDs, a 32 GiB owner budget and one three-member group per
drive, automatic construction published its first group in 32.29 s and
its last in 254.46 s, or 5.30 s/member. For a common endpoint across
versions, process exit after the final sync took 257.78 s (5.37 s/member)
with the previous build and 255.11 s (5.31 s/member) with the updated
build. Both runs used the same 48 members with GPU phase timing disabled.
The difference was 1.03% in one run per build.

The updated planner admitted up to four destinations, received 45 packed
members and one complete three-member group, and used zero HDD scratch.
Thirteen generation batches overlapped a destination write. Inbound
Ethernet averaged 1.81 Gb/s and peaked at 3.73 Gb/s over five seconds.
Aggregate disk writes averaged 189 MB/s and peaked at 549 MB/s over
one second. The independent 16-drive sequential test reached 3,328 MB/s.

A four-HDD fill with two groups per drive exercised writer selection across
successive groups. With the same 32 GiB budget, automatic construction
received 21 packed members and one complete three-member group. The first
group was durable at 45.6 s and the last at 154.97 s, or 6.46 s/member.
Across the three automatic fills on four, eight and 16 drives, all 56
reference-reader lookups completed within the eight-second deadline. The
longest open and lookup took 129.51 ms.

## Plot construction alongside live v1 farming

Gigahorse 2.7.4.giga37 harvested 1,164 k32 C29 plots on six HDDs while
`xchplot2 fill` wrote seeded three-member k=28 groups to the empty HDDs.
Both sets of drives used the same SAS3008 HBA. One RTX 4090 supplied the
members over 10 GbE. GPU phase timing was off for the RAM runs and on
for the scratch runs, matching the empty-farm comparisons. Plotting time
starts at launch and ends when the final group is durable. Harvester times
cover challenges with at least one eligible plot whose lookup started
and finished within the measurement window. The idle window immediately
preceded the 16-HDD RAM fill and matched its duration through process exit.

| Plotting workload | Published members | Seconds/member | Eligible challenges | Median lookup (s) | 95th percentile (s) | Longest lookup (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Idle | — | — | 27 | 0.490 | 3.51 | 3.76 |
| 16 HDDs, 32 GiB RAM | 48 | 5.26 | 26 | 0.504 | 3.24 | 3.67 |
| Same RAM fill, 4 MiB socket receive buffer | 48 | 5.61 | 28 | 0.503 | 3.18 | 3.35 |
| 8 HDDs, 4 GiB RAM, one-member scratch batches | 24 | 9.89 | 25 | 0.532 | 0.914 | 3.24 |
| Same scratch fill, default batch size | 24 | 9.81 | 23 | 0.560 | 3.29 | 3.44 |

All 102 eligible challenges during plotting finished within the farming
model's eight-second deadline. Gigahorse logged six quality-fetch errors
during startup and zero in the timed windows. Each plotting row represents
one complete fill. The 95th percentile uses the nearest rank. Every
published group matched its full-proof-checked reference by SHA-256.
After plotting, Gigahorse's standalone reader verified 13 full proofs
from eight challenges against one of the mounted C29 plots.

The 16-HDD RAM fill took 5.30 s/member in the earlier empty-farm run.
During live farming it averaged 1.83 Gb/s inbound and 190 MB/s of writes
across the plotting HDDs. All six farm HDDs recorded physical reads.
A separate build requested a 4 MiB socket receive buffer for incoming
generation results. It published the first group in 29.89 s and the last
in 269.35 s. With the system default those times were 47.69 s and 252.52 s.
The GPU worker was identical. Automatic scheduling used 15 packed tasks
and one whole-group task with the default buffer, and 28 packed tasks
with the larger buffer. Across sampled transfers of at least 1 GB, Linux
TCP counters attributed 99.2% of sender busy time to the peer's receive-window
limit with the default and 98.2% with the larger buffer.

Both 4 GiB fills used two destinations and three scratch disks per group.
With default batching, one construction batch held two members. The
worker still delivered all 24 compressed contributions individually.
The first group was durable in 52.40 s with default batching and 59.82 s
with the one-member cap. Both runs included ten timed-out remote codec
calibration attempts. Generation completed on the GPU worker in both.

## Packed worker results during live farming

The storage host received the same seeded three-member k=28 groups over
10 GbE while Gigahorse farmed the six C29 HDDs. The updated receiver can
validate one packed tile on the owner's CPU pool while reading the next
frame. The control used the preceding receiver. Both used one RTX 4090
worker slot on the plotting workstation. Gigahorse's recompute server ran
on the storage host's RTX 3070. Times end at durable publication of the
last group.

| Plotting workload | Members | Control (s/member) | Updated (s/member) | Control fill (s) | Updated fill (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 HDDs, 32 GiB, automatic writers and output | 48 | 5.35 | 4.92 | 256.56 | 236.37 |
| 4 HDDs, one writer, three scratch HDDs, one packed member per batch | 12 | 18.36 | 18.16 | 220.33 | 217.89 |
| 8 HDDs, 4 GiB, automatic writers and compressed scratch | 24 | 9.80 | 9.80 | 235.20 | 235.30 |

The 16-HDD runs assembled 45 packed members in RAM and received one
complete three-member group. The control used 24 generation tasks and the
updated build used 16. Owner processing of received data fell from 63.6 to
31.3 s across all tasks. Average Ethernet receive throughput rose from
1.80 to 1.95 Gb/s and the highest five-second rate rose from 3.71 to
4.73 Gb/s. Writes across the plotting drives averaged 187.1 and 202.9 MB/s
respectively. Before frame reuse was limited to packed output, the same
fill took 235.83 s (4.91 s/member). In that run Linux attributed 99.3%
of sender busy time on the sampled bulk transfers to the receiver-window
limit.

The four-HDD comparison held the task shape fixed. Each build sent the
same 12 packed members in 12 tasks. Owner processing fell from 13.1 to
5.6 s, while the whole fill shortened by 2.44 s.

The 4 GiB runs used two writers and six scratch drives. All 24 members
arrived as compressed contributions, which use a separate receive path.
The table compares runs with identical broker monitoring. Two earlier
development builds took 10.63 and 10.68 s/member. Each had a gap of about
36 s between two consecutive GPU member starts. The monitored control
and final builds both kept that interval below 14 s. Both took
9.80 s/member on the compressed-scratch path. All published groups
matched their full-proof-checked references by SHA-256.

Gigahorse completed all 175 eligible challenges observed across these
seven fills within the eight-second farming deadline. The longest took
3.57 s. During the final 16-HDD fill, one-second GPU samples averaged 5.5%
utilization on the farming RTX 3070 and 43.2% on the plotting RTX 4090.
Both GPUs reached 100% in individual samples. This measurement covers
1,164 v1 plots on six farm drives, with separate GPUs for the two workloads.

## Compressed scratch with a 4 GiB owner

The storage host built three-member k=28 groups on the empty HDDs while
Gigahorse harvested 1,164 C29 plots on six separate HDDs sharing the HBA.
One RTX 4090 worker delivered compressed contributions over 10 GbE. The
owner had 4 GiB of plotting RAM, eight CPU workers and automatic scratch,
batch and destination selection.

The planner used two destinations at a time, with three scratch drives per
destination on eight HDDs and seven per destination on sixteen. Each row
compares one control fill and one updated fill under similar GPU load.
Timing starts at launch and ends when the last group is durable.

| Plotting HDDs | Members | Control (s/member) | Updated (s/member) | Reduction in elapsed time |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 24 | 10.77 | 8.77 | 18.6% |
| 16 | 48 | 10.52 | 8.18 | 22.3% |

At the same 24-member endpoint, the updated sixteen-drive fill took
8.36 s/member. Generation on eight drives averaged 3.26 s/member in
the control and 3.29 s/member in the updated build. An earlier control
under lighter GPU load generated a member in 2.14 s and published one
in 9.84 s on average.

On sixteen HDDs, the worker spent 30.2 s encoding contributions, down from
58.1 s. The storage host spent 72.6 s processing incoming contributions,
down from 189.0 s. The worker's generation phase averaged 3.22 s/member
in the updated build and 3.24 s/member in the control while other GPU
workloads were active. Optional remote encoding probes timed out on the
single-slot worker in both builds and final packing ran on the storage
host. The updated fill averaged 126 MB/s of physical reads and 275 MB/s
of physical writes across the plotting HDDs and 1.08 Gb/s received on
the NIC. Its best five-second intervals reached 341 MB/s read, 525 MB/s
written and 1.77 Gb/s received.

Every published group matched its full-proof-checked reference by SHA-256.
During the two updated fills, Gigahorse completed 64 challenges with
eligible plots. The longest lookup took 0.87 s. All six farm HDDs served
reads during both fills.

In the eight-HDD control, each published member accounted for 1.03 GB of
physical reads, 2.24 GB of physical writes and 0.994 GB of final plot.
Sustaining one member every 2.2 s at that traffic mix would require
470 MB/s of reads and 1,018 MB/s of writes, including 452 MB/s of final
output, plus 3.85 Gb/s of worker application payload. With two independent
destinations that is 226 MB/s of final writes per HDD. At the 241 MB/s
measured on one output HDD above, final writes alone take 4.13 s/member on
one drive, or 2.06 s/member if two can each sustain that rate. The independent
15-HDD test below sustained 2,127 MB/s read and 1,860 MB/s written
simultaneously. Those rates used eight read-only and seven write-only
spindles. The complete plotting workload also generates, validates and
checkpoints each group.

## Reading pooled contributions ahead of scratch writes

The storage host had a 4 GiB plotting budget and eight CPU workers. One
RTX 4090 worker sent compressed contributions over 10 GbE. Both builds
used the same worker binary, seed and three-member k=28 groups. The
automatic planner used two destinations at a time. Time runs from launch
through the last durable publication.

| Plotting HDDs | Members | Previous owner (s/member) | Read-ahead owner (s/member) | Less time |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 24 | 8.35 | 7.23 | 13.3% |
| 16 | 48 | 7.86 | 6.71 | 14.6% |

With the updated binary on both hosts, repeat fills took 7.25 s/member
on eight HDDs and 6.73 s/member on sixteen. Both sixteen-drive read-ahead
runs reached 24 published members at 7.17 s/member.

GPU generation in the sixteen-drive comparison averaged 3.10 s/member in
the control and 3.09 s/member with read-ahead. Worker processing and
sending together fell from 6.15 to 5.04 s/member. The owner
spent 1.35 s/member reading frames after first output. Overlapping those
reads with validation and scratch writes cut the time waiting for frames
from 1.32 to 0.104 s/member.

The updated sixteen-drive fill averaged 154 MB/s of physical reads and
333 MB/s of writes across the plotting HDDs. The NIC averaged 1.32 Gb/s
inbound and peaked at 1.88 Gb/s over five seconds. Every published group
matched its full-proof-checked reference by SHA-256. During the read-ahead
fills in the table, the harvester farmed 1,164 plots on six additional
HDDs. It completed 54 challenges with eligible plots. The longest took
0.821 s.

With 32 GiB of owner RAM, four HDDs and the same worker, four complete
groups streamed directly to their destinations with zero scratch. The
twelve members took 88.12 s with the existing writer and 88.76 s with
experimental read-ahead. Automatic read-ahead applies to staged contributions.

## Pooled construction with a memory-limited GPU worker

The storage host and RTX 4090 worker each had a 4 GiB plotting RAM budget.
The worker had one slot, eight CPU threads and a 15 GiB GPU allowance.
Three-member k=28 groups used the same seed and 10 GbE link as the
read-ahead measurements above.

The previous worker requested 4.14 GiB of task RAM for the first member.
With 2.70 GiB available after service reservations, the broker kept that
request queued. Reusing the pinned GPU output lowered the initial task
reservation to 2.11 GiB. Subsequent singleton tasks requested 80.0 MiB
while the worker retained its pinned buffers.

Both planners used the updated worker. The updated planner allowed a second
destination to queue a compressed batch while the first flushed scratch.
Each planner ran once per drive count, in reverse order on sixteen drives.
Times run from launch through the last durable publication. Two HDDs served
as destinations at a time.

| Plotting HDDs | Peak scratch HDDs | Members | Previous planner (s/member) | Updated planner (s/member) |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 6 | 24 | 7.18 | 6.93 |
| 16 | 14 | 48 | 6.65 | 6.67 |

Queueing cut the eight-drive time by 3.37%. The sixteen-drive pair showed
no end-to-end gain. At the same 24-member endpoint the updated sixteen-drive
fill averaged 7.14 s/member. Across all 48 members, GPU generation took
3.19 s/member. Worker processing and sending together took 5.03 s/member,
leaving 1.64 s/member outside the active worker. The plotting HDDs averaged
155 MB/s read and 335 MB/s written. The 10 GbE interface received 1.33 Gb/s.

Every output matched its full-proof-checked reference by SHA-256. During
the two updated fills, the harvester farmed 1,164 plots on six separate HDDs.
It completed 51 challenges with eligible plots. The longest took 0.6231 s.

## Overlapping GPU generation and encoding with the full farm online

The harvester had 17,886 v1 plots loaded. Each fill wrote the same sixteen
three-member k=28 groups on separate empty HDDs. The storage host and the
single-slot RTX 4090 worker each had a 4 GiB plotting RAM budget. The
automatic planner used two destinations and up to fourteen scratch HDDs.
Times start at launch and end at durable publication.

| 48 published members per fill | Previous (s/member) | Updated (s/member) | Previous first group (s) | Updated first group (s) |
| --- | ---: | ---: | ---: | ---: |
| First comparison | 7.10 | 6.32 | 42.90 | 33.22 |
| Repeat | 6.93 | 6.28 | 44.05 | 33.87 |

The updated fills took 10.2% less time per member across the two comparisons.
Each used 16 GPU leases and 16 construction batches. The controls used 48
leases and 47 batches. The GPU generated the next member while the CPU
encoded the previous member from the pinned buffer. Scheduling a destination's
members together let its HDD start packing earlier. Every group matched its
reference by SHA-256. A fresh full-proof check of all 16 distinct groups
validated 777 proofs.

On the repeat the storage host averaged 164 MB/s of plotting-disk reads,
336 MB/s of writes and 1.41 Gb/s inbound on 10 GbE. Its highest five-second
receive rate was 3.80 Gb/s. The single worker spent 3.42 s/member servicing
leases. The remaining 2.85 s/member includes admission, storage work between
leases and the final publication. Gigahorse proof recomputation was active
on both the plotting RTX 4090 and the storage host's RTX 3070.

The harvester completed 64 challenges with eligible plots during the two
updated fills. The longest took 5.16 s. A separate 351 s farming-only
interval had 37 eligible challenges, with a maximum of 5.60 s. Across the
two previous-build fills, one of 74 eligible challenges exceeded eight
seconds, taking 9.05 s.

With a three-writer cap, the 4 GiB owner still admitted two active
destinations and published at 6.30 s/member. An eight-HDD fill with GPU
phase timing enabled published 24 members at 6.82 s/member. Its GPU
pipeline averaged 2.83 s/member, including 2.29 s in T1, T2 and T3 matching.

At an assumed 2.2 s/member, these same files would require 452 MB/s of
final writes and 3.85 Gb/s of compressed worker payload. At the measured
241 MB/s single-HDD sequential write rate, final writes alone take
4.13 s/member on one destination or an ideal 2.06 s/member across two.
Scratch I/O, encoding and publication also have to fit within that interval.

With four plotting HDDs, 32 GiB on the storage host and a 16 GiB worker,
automatic construction used zero scratch in both builds. The previous build
published twelve members at 6.13 s/member and the updated build at
5.69 s/member. The first group arrived at 33.53 s and 46.21 s respectively.

On local NVMe, each build also ran two four-member fills with GPU phase
timing and an 8 GiB plotting RAM budget. The wider GPU match index reduced
combined T2 and T3 matching from 1.97 to 1.40 s/member. Launch-to-exit
times averaged 5.33 and 5.27 s/member respectively, with overlapping run
times. All outputs matched the full-proof-checked reference files.

## Sizing ordered GPU contributions on scratch HDDs

The storage host and its single-slot RTX 4090 worker each had a 4 GiB
plotting RAM budget. The harvester had 17,886 plots loaded on separate
HDDs. Each GPU lease delivered three members in plot order. The storage
host kept each member's summary as its last compressed chunk arrived.

| Plotting HDDs | Published k=28 members | Previous (s/member) | Updated (s/member) | Time saved | First group, previous → updated (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 24 | 6.72 | 6.49 | 3.4% | 35.31 → 36.06 |
| 16 | 48 | 6.30 | 5.70 | 9.6% | 37.23 → 35.78 |

In the first 16-HDD comparison, sizing reads fell from 33.04 GB to zero
and cumulative planning time fell from 96.97 s to 3.27 s. The plotting
disks reported 49.6 GB of physical reads in both fills. The storage host
saved the time it had spent reading and inspecting validated chunks again.
Final packing still read the contributions and wrote the finished plots.
The optimized files matched the controls by SHA-256 in both comparisons.
Fresh verification of all sixteen groups in the wider fill validated 727
full proofs.

A repeat published at 6.65 s/member. During startup the broker reported a
host-memory wait after the GPU worker retained its output buffer. The first
group took 67 s. Sizing still recorded zero scratch reads.

With the worker reporting available RAM and per-job requirements in the
same revision, the next 16-HDD fill published at 6.00 s/member. The
first group arrived in 36.23 s. Midway through that fill the worker
deferred generation when the host's available RAM fell below its standing
allocation. An eight-HDD fill using the revised worker with the previous
broker published at 6.34 s/member.

The final 16-HDD repeat published at 5.73 s/member. Its first group
arrived in 35.28 s. The worker served all 48 members in 16 leases and
spent 3.48 s/member processing and sending them. The 10 GbE link averaged
1.54 Gb/s inbound and peaked at 3.79 Gb/s over five-second intervals.
Final packing remained the longest storage-host phase.

Across these three fills, the harvester reported 77 completed challenges
with eligible plots. The longest took 6.62 s. It also logged one C3
decoding error while fetching qualities from an existing v1 plot.

## Encoding k28 contributions

On a Ryzen 9 5950X, one CPU thread re-encoded 8,192 chunks from a
full-proof-checked k28 member 120 times per run. Preserving just the
partially written byte when appending each delta field reduced median
elapsed time from 0.651 s to 0.529 s (18.8%) across four runs per build.
Both builds reproduced the source bytes for every chunk.

On a Core Ultra 7 270K Plus, a separate single-thread test joined 256
synthetic k28 chunks with three members each. Copying the leading
contribution's validated low bits directly reduced median join time by
1.2% for three separately encoded members and 8.7% when all three had
been encoded together. Each build ran ten times, with 768 passes per run,
and reproduced the bytes from encoding the original fragments together.

## Scheduling GPU workers on different network links

Each `fill` published 48 k=28 members in 16 three-member groups on
separate plotting HDDs. The storage host and each GPU worker had a
4 GiB plotting RAM budget. The RTX 4090 used 10 GbE. The RX 6700 XT
used 1 GbE with temporary SSH forwarding. The harvester had 17,886 v1
plots loaded on separate drives. Automatic construction used up to 14
scratch HDDs and admitted two active destinations. Times include
generation, transfer, scratch assembly and durable publication. The
updated executable ran first with the 4090 alone and then with both GPUs.
The repeat reversed that order.

| GPU workers | Previous (s/member) | Updated (s/member) | Repeat (s/member) | Updated mean (s/member) |
| --- | ---: | ---: | ---: | ---: |
| RTX 4090 | 6.01 | 5.89 | 5.62 | 5.76 |
| RTX 4090 and RX 6700 XT | 7.55 | 5.97 | 6.22 | 6.09 |

The updated two-worker fills took 19.3% less time per member on average
than the previous two-worker run.
The 4090 alone was faster in both comparisons.
With both GPUs, the previous scheduler issued 48 single-member leases.
In each updated two-GPU fill, the scheduler delivered 46 members in
16 pipelined leases and the other two in single-member leases. The
Radeon produced three members in the first fill and five in the repeat.
All 16 groups matched the controls byte for byte, and a fresh check of
every group in the first two-GPU fill validated 742 full proofs.

In the first two-GPU fill, the storage host's highest five-second receive rates
were 0.98 Gb/s on 1 GbE and 3.75 Gb/s on 10 GbE. The plotting HDDs averaged
173 MB/s of reads and 353 MB/s of writes, with a five-second peak of
973 MB/s combined. Final packing remained the longest measured storage phase.
Across the two updated two-GPU fills the harvester completed 63 challenges
with eligible plots. The longest took 6.07 s.

## Delegating by measured completion time

Each fill started with no worker timing history and published the same 48
k=28 members on 16 HDDs. The storage host and each worker had a 4 GiB
plotting RAM budget. The RTX 4090 used 10 GbE and the RX 6700 XT used
1 GbE over SSH. The harvester had 17,886 v1 plots loaded on separate
HDDs. Times run from the start of the fill through durable publication of
the last group.

| Scheduler and workers | First fill (s/member) | Second fill (s/member) | Mean (s/member) |
| --- | ---: | ---: | ---: |
| Previous, both GPUs | 6.14 | 7.26 | 6.70 |
| Measured completion time, both GPUs | 5.87 | 4.96 | 5.41 |
| RTX 4090 alone | 4.69 | — | — |

The two-GPU mean fell by 19.2%. The previous scheduler sent five members
to the Radeon in one fill and eleven in the other. The updated scheduler
sent two to the Radeon and 46 to the 4090 in each fill. Generation and
delivery overlapped across workers for 16.53 s and 16.57 s, respectively.
The first updated fill logged broker decisions. The second used the
production build throughout. The 4090 alone finished fastest in this series.

In the production fill, the storage host's highest five-second receive
rates were 0.98 Gb/s on 1 GbE and 4.14 Gb/s on 10 GbE. Final packing was
the longest measured storage phase in both fills. Both fills reproduced
all 16 full-proof-checked groups byte for byte. Fresh checks of one group
from each fill verified 280 proofs from 100 challenges and 47 proofs from
16 challenges, respectively. Across the two fills the harvester completed
55 challenges with eligible plots. The longest took 6.23 s.

## Concurrent GPU generation and independent HDD publication

Each fill published the same 48 k=28 members on 16 HDDs while the harvester
farmed 17,886 v1 plots on separate drives. The RTX 4090 used 10 GbE and
the RX 6700 XT used 1 GbE over SSH. Construction, batch size, worker
output and writer count were automatic. Seconds per member divide the time
from launch to durable publication of the last group by 48. Each comparison
used the same build for both GPU configurations. The 32 GiB repeat and the
4 GiB runs included the updated scratch reservation for the next writer.

| Plotting RAM (owner / each worker) | RTX 4090 (s/member) | RTX 4090 and RX 6700 XT (s/member) |
| --- | ---: | ---: |
| 32 / 10 GiB, both GPUs first | 4.83 | 4.09 |
| 32 / 10 GiB, 4090 first | 4.73 | 4.38 |
| 4 / 4 GiB, both GPUs first | 4.46 | 5.04 |

With `fill -M 32G` on the storage host and `compute join --offer-ram 10G`
on each worker, neither GPU configuration needed HDD scratch. Adding the
Radeon reduced mean time per member by 11.4%, from 4.78 s to 4.23 s.
In both fills the 4090 delivered 40 members and the Radeon delivered
eight. Generation and delivery overlapped across workers for 156 s and
155 s. The 4090 alone published the first group sooner in both comparisons
(30.30 s and 29.10 s, versus 39.14 s and 39.74 s with both GPUs).

With 4 GiB on the owner and each worker, automatic construction admitted
two destinations and used up to 14 scratch HDDs. The Radeon delivered six
members. Two HDDs packed simultaneously for 24.6 s, and the last
group began receiving members while the preceding group was still packing.

Every output matched its full-proof-checked reference by SHA-256. A fresh
full-proof check sampled one group from each fill. Across these six fills,
the harvester completed 141 challenges with eligible plots. The longest
took 6.97 s.

## Choosing a delivery route on the live farm

Each fill started with a fresh broker and published the same 48 k=28 members
as 16 three-member groups on separate HDDs. The RTX 4090 used 10 GbE and
the RX 6700 XT used 1 GbE over SSH. The harvester had 17,886 v1 plots
loaded on separate disks. Times cover launch through durable publication of
the last group. All 16 SHA-256 hashes matched full-proof-checked references.
A fresh full-proof check sampled one group per fill. One earlier control
was repeated after its log missed two publication events.

| Owner / worker RAM cap | RTX 4090 alone (s/member) | Both GPUs (s/member) | Both GPUs, repeat (s/member) |
| --- | ---: | ---: | ---: |
| 4 / 4 GiB, HDD scratch | 4.49 | 4.61 | — |
| 32 / 10 GiB, no HDD scratch | 4.83 | 3.88 | 3.85 |

These comparisons ran with the workstation tests stopped and automatic
construction, batching, output and writer count. With 32 GiB the two GPUs
worked concurrently. The Radeon delivered seven members in the first run
and six in the repeat. The two fills averaged 3.87 s/member, 19.8% less
time than the 4090-only control. In the first two-GPU fill, the 4090 spent
180.4 of 186.4 seconds generating or delivering members, and the 10 GbE
interface averaged 2.11 Gb/s received. The 4090 alone published the first
group in 28.35 s. The two-GPU runs took 41.20 s and 40.14 s to publish
their first groups.

Before the controller used measured packed delivery times to size
multi-worker batches, an otherwise comparable run took 4.79 s/member
on the 4090 and 4.57 s/member with both GPUs. In the dual-GPU run,
45 members arrived in singleton leases. A control that forced encoded output
and two HDD writers took 9.37 s/member, with six entire groups streamed
from the Radeon.

The 4 GiB comparison exercised the scratch contribution path before the
resident packed-batch change. Two destinations could receive or pack at
once, with up to 14 scratch HDDs. The 4090 delivered 46 members and the
Radeon delivered two. The 16 HDDs averaged 224 MB/s read and 457 MB/s
written, and the 10 GbE interface averaged 1.84 Gb/s received from launch
through process exit.

In a separate cold-start comparison on scratch, limiting the first request
per ready destination to a singleton reduced the two-GPU time from 5.10
to 4.60 s/member. In a later fill the broker sent two batches of two
members to the Radeon shortly before the 4090 became available. Using the next
larger measured independent batch to bound the wait reduced the two-GPU
time from 5.37 to 5.11 s/member on the repeat.

Available worker RAM also changed the result. During a 32 / 10 GiB
4090-only control with other CPU tests running, three singleton requests
waited for host memory. The fill took 6.44 s/member.

Across the five timed fills in the table, the harvester logged 114 completed
challenges with eligible plots. The longest lookup took 7.25 s.

## Choosing GPU contribution batches with more worker RAM

The storage host's plotting budget stayed at 4 GiB while each GPU worker received
10 GiB. Each fill started with a fresh broker and published the same
48 members on the 16 HDDs. More worker memory made joint encoding possible.
The previous owner then stopped requesting independently pipelined batches.

| Two-GPU delivery policy | Seconds per member | Members in independent batches | Members from RTX 4090 / RX 6700 XT |
| --- | ---: | ---: | ---: |
| Previous automatic choice | 6.53 | 0 | 40 / 8 |
| Prefer independent delivery whenever available | 4.54 | 43 | 46 / 2 |
| Choose by measured delivery time | 5.38 | 28 | 41 / 7 |
| Measured delivery time, fresh-broker repeat | 5.39 | 27 | 42 / 6 |

Choosing between the two delivery modes reduced mean time per member by
17.5% against the previous two-GPU run. The diagnostic policy that
preferred independent delivery throughout was faster on these links.
The 10 GbE interface averaged 1.40 Gb/s received in the first measured
run and 1.87 Gb/s with the diagnostic policy. In that first measured run
the plotting drives averaged 191 MB/s read and 378 MB/s written.

The 4090 alone took 5.62 s/member at the same 10 GiB worker cap. Its
leases alternated between two and four members across the two active
destinations. Adding the Radeon reduced mean time per member by 4.2%.
At 4 GiB the solo control received three members per lease. Returning
both workers to 4 GiB with measured selection gave 4.77 s/member.

All 16 files matched the full-proof-checked references in each fill, and
a fresh full-proof check sampled one group per fill. Across the two
automatic two-GPU runs at 10 GiB, the harvester logged 56 challenges with
eligible plots. One lookup in the first run took 8.08 s, above the
eight-second farming target. The longest lookup in the repeat took 4.62 s.

## Keeping the faster GPU available under host memory pressure

Two fills used the same 48 k=28 members, 16 plotting HDDs, 4 GiB owner
budget and 10 GiB worker budgets. A 5 GiB Linux memory limit applied to
the RTX 4090 plotting process in both fills. The RX 6700 XT and the
harvester ran with their usual limits. Each fill started with a fresh
broker and used automatic batch selection. The owner and 4090 worker
changed builds between fills. The Radeon used the same build for both.

The previous build published the last group in 662.9 s (13.81 s/member).
After its first member, the 4090 kept its pinned host output and advertised
only one byte of task RAM. The Radeon delivered the remaining 47 members
over its 1 GbE link. Releasing the idle output when the next member would
otherwise be ineligible, together with the revised batch selection, reduced
publication time to 253.4 s (5.28 s/member), a 61.8% reduction under this limit.
The 4090 delivered 42 members and the Radeon six. The first group was
durable at 39.9 s, compared with 63.2 s in the control. The updated run
averaged 1.47 Gb/s received on the 10 GbE link, with 195 MB/s read and
386 MB/s written across the 16 plotting disks from launch through exit.

With the additional process limit removed, the same build on both GPUs
published in 5.45 s/member (43 members from the 4090 and five from the
Radeon). The 4090 alone took 4.47 s/member. In the two-GPU run, jointly
encoding and delivering three members on the Radeon took 55.7 s. The
owner also opened a third destination near the end. Its scratch and final
output shared one HDD, and it packed in 25.7 s with two codec workers.
In the 5 GiB run the same group used seven separate scratch HDDs and
four codec workers, and packed in 11.3 s. The 10 GbE interface averaged
1.45 Gb/s received in the ordinary two-GPU run.

Holding the two-GPU fill to two writers and encoded contributions gave
every destination seven scratch HDDs. Individual packs took 11.3–14.0 s.
The Radeon delivered seven members, including five in two jointly encoded
batches that occupied it for 92.8 s. The full fill took 261.5 s
(5.45 s/member), within 0.2 s of the automatic two-GPU run.

All 16 groups in each fill matched full-proof-checked references by
SHA-256. A fresh 100-challenge check on one group from the updated 5 GiB
run validated 287 full proofs. The harvester had 17,886 plots loaded
throughout. Its longest eligible lookup during the two automatic
two-GPU runs on the updated build was 7.43 s.

## Smallest GPU delivery on the 1 GbE route

The smallest GPU generation request is one plot ID. Across six individual
k=28 requests in two scratch fills, David received and validated each
RX 6700 XT member in 18.47–20.10 s (mean 19.17 s). The Radeon worker
averaged 9.79 s outside its sends and 9.27 s sending the encoded output
over 1 GbE. These intervals include worker encoding and socket
backpressure. The owner still had to pack and publish the group on HDD.
Five further singletons averaged 1.058 GB of framed output each. At the
nominal 1 Gb/s line rate those bytes alone take 8.46 s. One request spent
44.45 s waiting for assignment and 18.57 s in service, taking 63.02 s
from the owner's request to validated delivery.

An isolated run on Jen timed three k=28 plot IDs with the same worker and
eight codec threads. Generation took 10.37 s for the first member and
9.02 s and 9.03 s for the next two. Encoding took 0.473–0.500 s per member.
With a local sink, the two warm requests averaged 9.77 s including setup
and output handling.

The Radeon delivered three independently encoded members in one request
in 37.25 s, or 12.42 s/member. The RTX 4090 alone averaged 3.03 s/member
during its 16 three-member deliveries over 10 GbE. Its full 48-member
fill on 16 HDDs took 199.35 s, including scratch I/O and publication.

With the updated scheduler and worker memory accounting, David published
the same 48 members as 16 three-member groups. The owner had a 4 GiB
plotting budget and each worker had 10 GiB. Each row is one fill.

| GPU workers | HDD writer setting | Members from RTX 4090 / RX 6700 XT | Last group published | Seconds per member |
| --- | --- | ---: | ---: | ---: |
| RTX 4090 | Automatic | 48 / 0 | 206.55 s | 4.30 |
| RTX 4090 and RX 6700 XT | Automatic | 45 / 3 | 226.51 s | 4.72 |
| RTX 4090 and RX 6700 XT | Up to three, encoded contributions | 47 / 1 | 213.90 s | 4.46 |

All three fills used two active destinations and up to 14 scratch HDDs.
In the automatic two-GPU fill, the Radeon delivered three singletons and
the two workers overlapped for 46.7 s. Two destinations packed
simultaneously for 29.9 s while neither GPU was delivering. The 4090
served 20 requests in the two-GPU fill and 17 when it ran alone.

Raising only the owner budget to 32 GiB let automatic construction publish
without HDD scratch. The 4090 alone used three active destinations and
finished in 216.36 s (4.51 s/member). Both GPUs used five destinations
and finished in 180.09 s (3.75 s/member), a 16.8% reduction in elapsed
time. The 4090 delivered 44 members and the Radeon four, with 76.0 s of
concurrent delivery. The first group reached disk at 28.8 s with the 4090
alone and 40.5 s with both GPUs.

Every group in these five fills matched its full-proof-checked reference
by SHA-256. A fresh proof check also sampled one group in each fill. The
harvester reported 17,886 plots throughout. Its longest eligible lookup
during these fills took 5.34 s.

## Sizing out-of-order GPU contributions on HDDs

David published the same 48 k=28 members in 16 three-member groups with
a 4 GiB owner budget and 10 GiB per GPU worker. Automatic construction used
two active destinations and up to 14 scratch HDDs. Elapsed time ends when
the last group reaches disk.

| Build and workers | RTX 4090 / RX 6700 XT members | Last publication | Seconds per member | Scratch read for sizing |
| --- | ---: | ---: | ---: | ---: |
| Previous, RTX 4090 | 48 / 0 | 206.97 s | 4.31 | 0 |
| Updated, RTX 4090 | 48 / 0 | 203.71 s | 4.24 | 0 |
| Previous, both GPUs | 47 / 1 | 204.35 s | 4.26 | 0.96 GB |
| Updated, both GPUs | 47 / 1 | 213.39 s | 4.45 | 0 |

In the mixed fills, the 4090 took 153.39 s to deliver 19 requests on the
previous build and 161.47 s for 21 requests on the updated build. Packing
CPU time across the 16 groups fell from 218.30 to 214.26 s. Each row is one
fill. An intermediate build with batched packing still reread 7.15 GB to
size groups when the Radeon delivered five members. That fill took 240.78 s
(5.02 s/member).

All 16 groups in each fill matched their full-proof-checked references by
SHA-256, with a fresh full-proof sample from one group per fill. The live
harvester reported 17,886 plots. Its longest eligible lookup took 7.48 s
during the updated single-GPU fill and 5.34 s during the updated mixed fill.

To isolate construction from GPU and network timing, two scratch HDDs
received the same three synthetic k=28 member streams in reverse membership
order. A third HDD received the finished group. Each member repeated a
fixed encoded chunk with 64 fragments. Each build ran twice, reversing
the build order for the second pair. All four output hashes matched.
The previous build reread 2.06 GB to size each group. The updated build
read zero bytes for sizing. Mean time from sealing the input to the packing
checkpoint fell from 7.16 s to 82.9 ms. Mean time from reserving scratch
through publication fell from 27.79 to 20.69 s per group, or from 9.26 to
6.90 s/member.

At k=28, a group has 4,194,304 chunk lengths. On the plotting workstation,
computing the size of a three-member index took 4.44 ms, down from 9.34 ms
to encode it and measure the result. Both paths returned 3,971,787 bytes
for the same synthetic lengths. These are medians over 13 trials with
alternating execution order. Exact sizing in merged construction also
avoids a 32 MiB temporary length table at k=28.

## Overlapping GPU deliveries with HDD packing

David filled 16 empty HDDs with the same 48 k=28 members, three per group,
using a 4 GiB owner budget and 10 GiB per GPU worker. The RTX 4090 sent
results over 10 GbE and the RX 6700 XT used its 1 GbE route over SSH.
Each fill started with a fresh broker. Times include publication of the
last group on disk. Construction, scratch selection and writer count were
automatic.

| Build and workers | RTX / Radeon members | Peak active destinations | First group | Last group | Seconds per member |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous, RTX 4090 | 48 / 0 | 2 | 21.76 s | 204.27 s | 4.26 |
| Previous, both GPUs | 47 / 1 | 2 | 33.61 s | 213.41 s | 4.45 |
| Intermediate, RTX 4090 | 48 / 0 | 2 | 21.47 s | 197.80 s | 4.12 |
| Intermediate, both GPUs | 46 / 2 | 4 | 28.09 s | 172.19 s | 3.59 |
| Updated, RTX 4090 | 48 / 0 | 5 | 22.26 s | 152.53 s | 3.18 |
| Updated, both GPUs | 41 / 7 | 6 | 33.03 s | 151.04 s | 3.15 |
| Updated, both GPUs, repeat | 43 / 5 | 5 | 23.02 s | 160.16 s | 3.34 |
| Updated, RTX 4090, repeat | 48 / 0 | 5 | 22.26 s | 169.83 s | 3.54 |

A separate 4090-only control with four HDD writers and encoded output
took 174.37 s (3.63 s/member). Much of the initial improvement came from
concurrent HDD construction. In the previous mixed fill both GPUs had no
generation or delivery in progress for 28.3 s while two HDD groups packed.
That interval fell to 7.56 s in the intermediate mixed fill.

On the Radeon, two singleton requests each returned 1.06 GB and took
18.8 and 20.3 s from assignment through delivery. A request for three
independently encoded members took 37.8 s, or 12.6 s/member on that worker.
One development run placed a three-member request on the Radeon about
half a second before the 4090 finished its current batch. The 4090 finished
all its work at 169.91 s, the Radeon delivered at 197.03 s and the last
group reached disk at 209.18 s.

The updated controller admits more scratch receivers while final HDD writes
are in flight. The broker uses the estimated time remaining on independent
destinations to decide when a slower worker can finish a whole batch.
Adding the Radeon reduced elapsed time by 0.97% in the first pair and
5.69% when the order was reversed. Across both pairs the averages were
3.36 s/member with the 4090 alone and 3.24 s/member with both GPUs.
A background reference build overlapped the opening 13 seconds of the
first two-GPU run. The reverse-order pair ran after that build finished.
All 16 group hashes matched the full-proof-checked references. A fresh
100-challenge sample validated 299 full proofs in the first one-GPU fill
and 292 in the first two-GPU fill.

## An Intel Arc worker over Wi-Fi

An Arc B580 worker generated the same k=28 member for a local SSD and
for David. Its 2.4 GHz Wi-Fi link reported a transmit rate of 143.3 Mb/s.
The worker had one GPU slot, an 8 GiB host RAM cap and a 10 GiB GPU RAM
cap. Both owners published the same 1,002,434,213-byte file and matched
its SHA-256. Verification ran after publication.

| Storage owner | Worker processing | Worker sending | Launch to clean exit | Full proofs in 100 challenges |
| --- | ---: | ---: | ---: | ---: |
| Arc host, local SSD | 17.98 s | 1.27 s | 19.36 s | 110 |
| David, direct Wi-Fi delivery | 16.29 s | 78.65 s | 95.48 s | 117 |

The Wi-Fi transfer carried 1.058 GB of contribution data, averaging
107.56 Mb/s over the worker's send interval. Even at the reported
143.3 Mb/s radio rate, those bytes alone would take 59.04 s. During its
busiest 12-second sample the wireless interface transmitted 116.05 Mb/s.

Two independent storage owners on David submitted a four-member k=28 group
and then a single member while the RTX 4090 was busy. Outputs went to tmpfs
to isolate scheduling and transfer time. With both routes measured, the
previous broker sent the singleton to the idle Arc. It took 97.14 s from
submission to publication. The updated broker waited for the RTX to deliver
the first owner's group. The singleton took 27.38 s in the first trial and
26.93 s after deployment on David. Each output matched its CPU reference
and passed full-proof verification.

With an empty timing history, the deployed broker sampled the Arc and took
96.73 s to finish all five members (19.35 s/member). After calibration, it
finished all five in 27.45 s (5.49 s/member). The four-member group reached
publication in 19.14 s and 19.02 s, respectively.

A separate test on that broker filled 16 physical HDDs with one three-member
k=28 group per drive. Each run used 32 GiB of owner RAM, incremental
construction, zero scratch drives and the same 48 members. Times include
durable publication of the last group. The harvester had 17,886 plots loaded.

| Storage owner | Accepting GPUs | Time for 48 members | Seconds per durable member |
| --- | --- | ---: | ---: |
| Previous | RTX 4090 | 170.23 s | 3.55 |
| Previous | RTX 4090 and Arc B580 | 181.13, 180.61 s | 3.77, 3.76 |
| Batch during the Arc's first transfer | RTX 4090 | 169.77 s | 3.54 |
| Batch during the Arc's first transfer | RTX 4090 and Arc B580 | 175.26, 175.66 s | 3.65, 3.66 |
| Count confirmed worker time and compare the last batches | RTX 4090 and Arc B580 | 170.05, 170.34 s | 3.54, 3.55 |
| Same final owner | RTX 4090 | 171.33 s | 3.57 |

In each two-GPU fill in the table, the Arc delivered one member over Wi-Fi
and the RTX delivered 47 over 10 Gb Ethernet. The final owner kept the RTX
on three-member requests through the end of both fills. The Arc finished
its member at 110.45 and 111.20 s. Both runs had zero retries, matched all
16 reference hashes and passed a fresh full-proof sample. The owner's
10 Gb interface received 334 MB/s on average, with five-second peaks of
561 and 572 MB/s. The 16 HDDs together wrote 281 MB/s on average and
peaked at 616 and 631 MB/s over five seconds.

The two-GPU fills finished 0.99 to 1.28 seconds ahead of the RTX-only fill
on the final executable. Earlier RTX-only controls ranged from 169.77 to
170.23 seconds. Across the paired two-GPU runs, the owner changes cut the
mean time per durable member by 0.22 seconds (5.9%).

Two intermediate fills experienced an Intel compute-engine reset and its
aftermath. Both recovered, published the same reference files and took
219.36 and 189.20 s with two retries apiece. The Arc benchmark worker was
restarted while idle before the final two-GPU measurements.

David also filled the same 16 HDDs through a persistent broker with the Arc
and the two wired GPUs enrolled. With a 4 GiB owner budget, the original
controller ran all 48 members as singleton requests when the Arc was
available. The RTX 4090 produced 44 members, the Radeon two and the Arc two.
Only two destinations were active at once. Last publication took 349.13 s
(7.27 s/member). With the Arc drained, five destinations were active and
the two wired GPUs finished in 190.08 s (3.96 s/member). The Radeon
received a late two-member joint encoding job after its first two deliveries
had both been independently encoded batches.

The updated owner queried the batch width available to a compatible GPU
when several destinations had work. With all three workers enrolled, the
broker reported a common independent width of zero and an eligible width
of four. The following fills used the same executable on all four hosts.
Each started with a fresh broker timing history. Member counts are in RTX
4090 / RX 6700 XT / Arc B580 order. Times stop at the last durable HDD
publication.

| Owner RAM | Workers | Members by GPU | Peak active destinations | First group | Last group | Seconds per member |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4 GiB | RTX only | 48 / 0 / 0 | 5 | 21.61 s | 158.29 s | 3.30 |
| 4 GiB | RTX and Radeon | 41 / 7 / 0 | 6 | 31.71 s | 148.71 s | 3.10 |
| 4 GiB | RTX, Radeon and Arc | 40 / 7 / 1 | 7 | 25.32 s | 160.17 s | 3.34 |
| 4 GiB | RTX, Radeon and Arc, repeat | 40 / 7 / 1 | 6 | 24.06 s | 156.54 s | 3.26 |
| 4 GiB | RTX and Radeon, repeat | 41 / 7 / 0 | 4 | 23.92 s | 147.81 s | 3.08 |
| 32 GiB | RTX only | 48 / 0 / 0 | 3 | 28.75 s | 209.00 s | 4.35 |
| 32 GiB | RTX and Radeon | 44 / 4 / 0 | 5 | 38.29 s | 164.39 s | 3.42 |

With 32 GiB, both fills assembled their groups in RAM. Adding the Radeon
reduced time to the last group by 44.61 s (21.34%). On the 4 GiB wired
fill the owner used HDD scratch. Its 10 GbE interface averaged 2.45 Gb/s
of received data and peaked at 5.05 Gb/s over five consecutive sample
intervals of about a second each.

The order of the two- and three-worker scratch fills was reversed for
the repeat. The wired pair averaged 3.09 s/member and all three averaged
3.30 s/member. In both automatic three-worker fills the wired GPUs returned
42 members in independent batches while the Arc delivered one member at
about 103 s. Fourteen of the 16 groups wrote contributions to a single
scratch spindle in each of those fills. Four groups did so in the first
wired fill.

Limiting the three-worker fill to four simultaneous writers with
`--compute-writers 4` increased the time to 228.63 s (4.76 s/member).
The owner received 12 packed members and 36 contributions, including 27
members produced in independent batches.

In all eight fills, the SHA-256 on each of the 16 destination drives
matched the reference group for that drive, and fresh proof checks passed.
David's harvester reported 17,886 farm plots throughout the 147 eligible
challenge samples recorded during these fills. The longest recorded lookup
took 7.24 s.

## A Windows Radeon over 1 Gb Ethernet

David published 48 k=28, strength=2 members as 16 three-member groups on
separate 18 TB HDDs. The owner used 32 GiB for construction. The RTX 4090
used 10 Gb Ethernet. The Windows RX 6700 XT used its 1 Gb Ethernet link
through authenticated SSH forwards and kept plot data in RAM. The existing
mainnet harvester reported 17,886 plots on its separate farming HDDs.

| Owner and workers | RTX / Radeon members | Last durable group | Seconds per member | Harvester p95 |
|---|---:|---:|---:|---:|
| Previous owner, RTX only | 48 / 0 | 173.49 s | 3.61 | 18.62 s |
| Earlier payload writeback, RTX only | 48 / 0 | 170.14 s | 3.54 | 13.03 s |
| Previous owner, RTX and Radeon | 43 / 5 | 170.15 s | 3.54 | 14.79 s |
| Revised batching and writeback, RTX and Radeon | 45 / 3 | 158.09 s | 3.29 | 15.08 s |

Each row is one November 23, 2026 run. The Linux worker service was
already running, and each Radeon run enrolled a fresh Windows worker
from `69a33e4`. The candidate owners were built from `8cdcd21` with
the indicated changes. Each run produced the same 47,731,349,036 bytes. Every file matched
its independently proof-checked reference, and each run also checked fresh
full proofs. The revised owner received its first two-member RTX result
at 28.56 s. The previous owner received its first
multi-member RTX result at 34.82 s.

In a farming-only window before the plotting series, the
harvester recorded 17 lookups with a median of 9.23 s and p95 of 19.86 s.
Farming was already exceeding the eight-second target during that window.

In the RTX control the last group spent 3.56 s hashing its three members
and 15.97 s writing its payload, including 11.83 s inside sync calls. The
final file commit took 0.13 s. Renaming the file and syncing its directory
took 0.013 s. With earlier writeback as the only change, the last group's
payload took 15.60 s. Time inside its sync calls fell to 0.22 s, while
time in writes rose from 0.36 to 12.10 s. The full 48-member run gained
3.36 s. These timings use the owner's monotonic clock.

## Time to complete a job

These matched runs used 32 GiB of owner RAM and three k=28
members per file. Time runs from launching `fill` to successful process
exit. Each pair wrote identical files. Reference hashing and full-proof
checks ran afterward.

| Job and change | Members | Previous job | Updated job | Previous s/member | Updated s/member |
|---|---:|---:|---:|---:|---:|
| One file, three GPUs available, measured route selection | 3 | 67.10 s | 19.04 s | 22.37 | 6.35 |
| Four files on one HDD, RTX only, packed transfers with next-file generation in RAM | 12 | 111.78 s | 86.33 s | 9.32 | 7.19 |
| Three files per HDD on two drives, RTX only, scheduling from measured checkpoint time | 18 | 87.25 s | 80.36 s | 4.85 | 4.46 |
| Four files per HDD on eight drives, RTX only, updated batching and writeback | 96 | 406.59 s | 387.77 s | 4.24 | 4.04 |

For the one-file job the previous scheduler sent all three members to
the Windows Radeon. After the broker had measured the RTX route,
the revised scheduler sent the entire three-member request to the RTX.
Both jobs published the same 2,983,316,893-byte file and passed fresh
full-proof checks. An earlier RTX-only control finished the same file
in 19.20 s.

In the single-HDD comparison, all nine members of the three subsequent
files arrived while the preceding file was being written. The eight-drive
jobs each published 95,459,665,643 bytes.

A separate four-file job measured the cost of hashing the next file's
packed members on that HDD. The RTX worker delivered the same 12 members
in each run. The owner used spare CPU time to hash members already in RAM
while the preceding file was being written. With the original and updated
owners run in opposite orders across two pairs, the original took 86.04
and 86.41 seconds (7.17 and 7.20 s/member). Overlapping the hashing took
79.42 and 75.64 seconds (6.62 and 6.30 s/member). All four runs published
the same 11,932,394,244 bytes and passed fresh full-proof checks.

## Whole-job cost of changing the compute pool

A separate control used ordinary pool enrollment, 32 GiB of owner RAM,
eight owner CPU threads and three k=28 members per file. The RTX 4090
used 10 GbE, the Windows RX 6700 XT used 1 GbE, and the Arc B580 used
Wi-Fi. The harvester had 17,886 plots loaded on separate drives. Times
include process startup and exit. Each configuration produced the same
files as its matched control and passed full-proof verification.

| Work requested | RTX only | RTX and Radeon | RTX, Radeon and Arc |
|---|---:|---:|---:|
| One file on each of 16 HDDs, 48 members | 172.27 s (3.59 s/member) | 165.24–166.77 s (3.44–3.47 s/member) | 172.23–175.72 s (3.59–3.66 s/member) |
| Four files on each of eight HDDs, 96 members | 377.73 s (3.93 s/member) | — | 387.56 s (4.04 s/member) |

Each 48-member run with the wired pair credited five members to the Radeon.
Across the two three-worker runs the Radeon delivered six and seven members,
the Arc delivered zero, and the owner recorded 30 and 39 failed assignments.
The RTX returned every member individually in those runs. With the wired
pair it also returned batches of two or three. The Radeon transferred packed
payloads at 0.92–0.93 Gb/s while delivering them.

In a separate 48-member run a Radeon joining during plotting delivered
five members. The job finished in 194.12 s. When it disconnected during
an active transfer, the RTX finished all 48 in 276.66 s. The next RTX
assignment spent 115.20 s waiting for its grant and 3.51 s executing and
transferring the result. The files matched in both cases.

On one HDD, a 12-member control with all three GPUs available waited for
a packed member from the Arc and finished in 186.87 s (15.57 s/member).
The revised scheduler compared the cost of trying a new route with the
remaining work on that HDD. After measuring a whole-group delivery from
the RTX, it assigned all four groups to that worker. The job finished in
75.99 s (6.33 s/member). A repeat after the short-term route timings
expired took 76.14 s (6.35 s/member). All three runs produced the same
11,932,394,244 bytes. For the Arc's packed member, the owner measured
15.46 s for execution and 95.73 s for transfer over Wi-Fi. A separate
Windows Radeon test transferred a comparable 1.16 GB member over its
wired link in 9.94 s.

In a later 16-HDD comparison the broker could keep a measured RTX batch
intact while a different destination tried the Radeon. The wired pair
finished 48 members in 158.95 s (3.31 s/member). With the Arc also
enrolled, the same job took 158.51 s (3.30 s/member). Both jobs credited
43 members to the RTX and five to the Radeon, wrote the same 16 files
and passed fresh full-proof checks. The Arc reported a lost device
during the second job and delivered zero members.
In the wired run the Radeon averaged 0.92 Gb/s over its accepted
transfers. The RTX averaged 4.02 Gb/s on its 10 GbE link. The 16
destination disks together averaged 302 MB/s of writes and reached
573 MB/s over a five-second interval.

The machines remained in ordinary use. These fills used the generic
harvester profile while David's mainnet harvester continued farming.
Of 18 eligible lookups during the wired run, 16 exceeded the eight-second
target and p95 was 20.53 s. All 20 during the three-worker run exceeded
the target and p95 was 38.96 s. An earlier farming-only window had p95
19.86 s across 17 eligible lookups.

In a second block, with a fresh Windows worker registration, the
three-worker job ran first and finished in 160.67 s (3.35 s/member).
The wired pair took 162.24 s (3.38 s/member). Both jobs matched the
reference files and passed fresh proof checks. The Arc again delivered
zero members. David's farming GPU showed 99% median utilization across
ten samples in each job. Before this block, 27 of 34 eligible farm
lookups exceeded eight seconds and p95 was 15.22 s. During the two
jobs p95 was 16.75 s and 26.59 s, respectively. The plotter's share of
the delay in these separate windows is unknown.

On eight HDDs, the earlier scheduler finished a 96-member job in
397.28 s (4.14 s/member). With the changes to batch placement and retries,
the job took 347.11 s (3.62 s/member). Both runs delivered 83 members
from the RTX and 13 from the Radeon. Larger packed batches reduced the
number of successful generation tasks from 80 to 41. The earlier run
retried seven tasks and the later one retried zero. All 32 files matched
byte for byte and both runs passed fresh proof checks. Measured at the last
durable file, the two runs took 396.91 and 346.87 s (4.13 and
3.61 s/member).

In a 48-member comparison, the Windows worker disconnected during its
first active transfer, before any file had been published. The earlier
run finished in 262.84 s (5.48 s/member). Allowing the broker to reassign
the remaining work as soon as the owner reported the loss shortened the
job to 175.45 s (3.66 s/member). The disconnect occurred 6.45 s and
14.86 s after launch, respectively. Both runs retried once, and the RTX
delivered all 48 members. All 16 final files matched.

## Choosing how the last group reaches its HDD

A 16-drive experiment changed the RTX 4090's output format for the final
three members of a 48-member job. In the first pair, the preceding 45
members followed the same assignments in the same order. The same three
other HDDs were still writing when the owner requested the final group.

| Delivery of the last group | Worker lease | Grant to last durable file | Whole job | Seconds per member |
|---|---:|---:|---:|---:|
| Packed members, assembled by the owner | 8.48 s | 29.32–29.38 s | 170.11 s | 3.54 |
| Encoded group, streamed into the destination | 17.96 s | 18.22–18.27 s | 159.19 s | 3.32 |

Streaming took longer on the worker. It let the owner write the file while
receiving it, shortening the time to publication. The other drives finished
about 16.6 seconds after the grant in both runs. In reverse order, streaming
took 162.03 seconds and packed delivery took 169.45 seconds. Two other HDDs
were writing at the streamed grant and three at the packed grant in that
pair. All four runs produced 16 identical files and freshly verified full
proofs from the final file. The first pair measures the effect of changing
the final delivery on this configuration. The owner had observed only
packed deliveries when it made that choice. During that pair, David's
farming GPU showed median utilization of 98.5% and 99%, respectively,
from samples taken every 15 seconds. The harvester took over eight
seconds for 16 of 18 eligible lookups in the packed run and 15 of 16
in the streamed run.

A separate RTX-only test gave each of 16 HDDs two three-member files.
The previous scheduler finished in 342.83 s (3.57 s/member). With the
final-batch ordering enabled it took 344.73 s (3.59 s/member). When three
destinations remained, two already had every member they needed. Only one
could take the final grant, and both jobs used 32 three-member packed
transfers. All 32 files matched and passed fresh full-proof checks.
Across the two runs the 16 disks averaged 279–280 MB/s of writes and the
10 GbE receive link peaked at 4.44–4.48 Gb/s over five seconds.

On one HDD, one remote RTX 4090 produced a single three-member group with
32 GiB of owner RAM. In alternating runs, packed delivery took 27.68 and
27.51 s through publication. Streaming the encoded group took 19.12 and
18.72 s. The worker instance, granted resources and output file matched
in all four runs. The owner retained its per-drive timings across a
broker restart after the first packed run. Automatic mode then selected
streaming and published in 18.88 s (6.29 s/member). The previous policy
also chose streaming, finishing in 19.12 s before the comparison and
18.80 s afterward. All seven jobs produced the same file and passed
fresh full-proof checks.

## Mixed workers on shared machines

With delivery times recorded separately for each batch size, four automatic
k=28 runs each wrote the same 48 members to 16 HDDs using 32 GiB of owner
RAM. They shared a broker and followed one RTX-only calibration run. Times
below end when the last file was durable.

| Workers in run order | Members from RTX / Radeon / Arc | Last file | Seconds per member |
|---|---:|---:|---:|
| RTX and Radeon | 43 / 5 / 0 | 167.30 s | 3.49 |
| RTX, Radeon and Arc | 43 / 5 / 0 | 164.88 s | 3.43 |
| RTX and Radeon, repeated | 42 / 6 / 0 | 183.56 s | 3.82 |
| RTX alone | 48 / 0 / 0 | 172.75 s | 3.60 |

In both wired runs the last file received one Radeon member followed by two
separate RTX members. Each RTX delivery took about 3.7 s once assigned. In
the first run those requests also waited 11.90 and 8.82 s for a grant. In
the repeat they waited about 4 ms each. After the final delivery the owner
took another 19.81–21.57 s to publish the last file across the four runs.
Every output matched the reference. Fresh full-proof checks covered all
16 files in each of the last two runs and five files in each of the first
two, including every file to which the Radeon contributed.

David farmed 17,886 plots throughout. At 15-second sampling intervals,
median utilization of its farming GPU was 98.5–99%. During the two wired
runs the RTX host averaged 9.9% and 15.3% CPU use. No sample showed Luanti
on the Windows host. The fastest and slowest wired runs fell on opposite
sides of the RTX-only time. In the four minutes immediately after the
comparison the plotting broker was idle. David's farming GPU still
showed 99% median utilization and 24 of 26 eligible lookups exceeded
eight seconds, with p95 at 15.84 s. During the four plotting runs the
harvester's p95 ranged from 13.36 to 24.79 s.

In a separate two-worker comparison the updated owner ran first. It
published the 48 members in 157.69 s (3.29 s/member), followed by
162.79 s (3.39 s/member) with the previous owner. Both used the same
worker instances, 16 drives and initial owner-cache contents. The broker
retained its growing delivery history between runs. The updated owner
accepted 46 RTX members and two Radeon members. The previous owner
accepted 43 and five. Both GPUs held active work simultaneously.

At 34.23 s the updated owner declined a three-member Radeon grant for
a batch it had priced on the RTX. It checked the two remaining members
and selected single-member transfers. That file finished at 75.55 s.
In both runs the RTX delivered the last file's three members in one batch.
The 5.10 s whole-job difference cannot be attributed to regrouping that one file.
All 16 files matched. Both runs checked fresh full proofs on the first
and last files and every file containing a Radeon member. The updated
run averaged 303 MB/s of HDD writes and peaked at 590 MB/s over five
seconds. The 10 GbE link reached 4.46 Gb/s over five seconds, and Ramen
delivered payload at 0.92 Gb/s during transfer on its 1 Gb/s link.

## Adding a 1 Gb/s Radeon worker to a 10 Gb/s RTX worker

The same plotting executable built 48 k=28 members on 16 HDDs, first
with the RTX 4090 alone and then with the RX 6700 XT available. Both
jobs used automatic construction, batching and output format, 32 GiB
of owner RAM and eight owner threads. They started from identical copies
of the owner's timing cache. Before the first job the broker measured two
three-member RTX deliveries. It retained those and the solo job's 16 RTX
deliveries when the Radeon joined with no prior delivery on that broker.

| Available GPUs | Members from RTX / Radeon | Last durable file | Seconds per durable member | Job exit |
|---|---:|---:|---:|---:|
| RTX 4090 | 48 / 0 | 178.09 s | 3.71 | 178.65 s |
| RTX 4090 and RX 6700 XT | 44 / 4 | 157.02 s | 3.27 | 157.55 s |

The Radeon delivered four single members while the RTX supplied 11 triples,
four pairs and three singles. Both workers ran concurrently and each job
retried zero tasks. With the Radeon, the last file was durable 21.06 s
earlier, a reduction of 0.44 s/member (11.8%) in this comparison.
In both runs the RTX delivered the final three members for the same HDD.
They arrived at 157.32 s in the solo run and 135.97 s in the paired run.
That HDD's file became durable about 21 s after delivery in each run.
Ramen delivered 0.925 Gb/s of payload while transferring. David's 10 GbE
receive link peaked at 4.43 Gb/s over five seconds. The 16 output disks
averaged 305 MB/s of writes and peaked at 599 MB/s over five seconds.

Both jobs produced the same 16 files, totaling 47,730,868,909 bytes.
Fresh full-proof checks covered the first and last files in each run and
every file containing a Radeon member. David farmed 17,886 plots throughout.
Its farming GPU had median utilization of 98% in the solo run and 99%
in the paired run. Eligible harvester lookups had a p95 of 11.33 s
across 20 samples in the solo run and 17.92 s across 18 in the paired
run. The short samples and the variation seen with farming alone limit
how much of the difference can be attributed to plotting.

## Scheduling GPU deliveries and HDD packing

On November 22, 2026, David filled the same 16 rotational HDDs with
48 k=28 members, three per group. Each fill had eight owner CPU threads,
automatic construction and a fresh broker timing history. Worker services
were warm. The RTX 4090 used 10 GbE, the RX 6700 XT used its wired relay
and the Arc B580 used Wi-Fi. Times run through the last durable
publication on any drive. Hashing and proof verification ran afterward.

With 4 GiB of owner RAM, commit `fea81ca` took 154.95 s with the wired
pair and 167.92 s with all three. Adding the Arc put 12 of the 16 groups
on a single scratch spindle and gave 12 groups one thread for final
packing. With the wired pair only one group used a single scratch
spindle, and all 16 groups packed with two threads.

At `c287b4e` the owner reserved scratch bandwidth by the batch sizes
each route could deliver. Six groups used a single scratch spindle in
the three-worker fill. Ten still got one packing thread. The wired pair
took 165.37 s and all three took 175.08 s. The Arc delivered one member
at 110.10 s, including 93.50 s of transfer.

At `7eb35b`, packers could use owner CPU threads while remote receivers
waited for data. The wired pair took 146.55 and 150.38 s. The three-GPU
fills took 172.43 and 198.19 s. In the slower fill, the penultimate
group held the only remaining destination HDD as scratch. The owner
recorded 10.81 s waiting for a storage lease after the other writers
finished. The planner now checks for a spare spindle with enough space
and bandwidth to free that destination. On a single scratch HDD it also
starts writing back completed contribution segments during reception.

All four hosts used `eb6a445` for the following comparisons. The scratch
repeat reversed the order of the two- and three-GPU fills.

| Owner RAM and construction | Wired pair, s/member | Wired pair and Arc, s/member |
| --- | ---: | ---: |
| 4 GiB, HDD scratch | 3.07 | 3.38 |
| 4 GiB, HDD scratch, repeat | 3.24 | 3.69 |
| 32 GiB, RAM assembly | 3.61 | 5.62 |

The first matched 4 GiB runs show how a slow delivery can
affect other groups. Both runs granted the same three scratch spindles
to one group. With the wired pair it published at 38.17 s. With the
Arc delivering one of its members it published at 112.61 s. The wired
fill could reuse two of those spindles at 38.37 s. Two groups used a
single scratch disk in the wired fill and seven did with all three GPUs.
At 22.01 s in the three-GPU run, the existing grants left only one
scratch spindle free for a three-member RTX batch. The Arc group's
three scratch spindles remained reserved at that point.
The 4090 spent 2.24 s/member between its first frame and completed
delivery with the wired pair and 2.63 s/member with all three. These
intervals include backpressure from the receiver. Five RTX batches sent
identical bytes for the same destinations in both runs and went from
multiple scratch disks to one. They averaged an extra 1.26 s/member in
delivery. The owner receive callbacks took an extra 1.25 s/member.
On the repeat, five matching batches averaged an extra 1.48 s/member
in delivery and 1.42 s/member in those callbacks. Other work on the
drives also changed between fills.

Across the four scratch fills, the highest five-second rates were
4.75 Gb/s received on David's 10 GbE interface and 1,103 MB/s written
across the 16 HDDs. The independent sequential write test on those
drives reached 3,328 MB/s. Plotting mixed reads and writes and could
keep individual scratch spindles busy while other drives were idle.

With 32 GiB, the owner assembled the groups in RAM. In a wired control,
owner build `9ca8b56` accepted 45 packed members and asked the Radeon
to assemble and stream the last three. The RTX delivered its final members
at 144.22 s, the Radeon finished at 198.46 s and the group was
durable at 198.81 s (4.14 s/member). At `eb6a445` the owner used the
measured packed route for all 48 members and published in 173.12 s
(3.61 s/member), a 12.9% reduction in this comparison.

With the Arc enrolled, its second packed member was assigned at about
114.30 s. The owner reported delivery of the first at 114.75 s. The
second arrived at 245.79 s and the last group published at 269.68 s.
The two transfers used the same worker, route and batch size.

At `2b10c10` the broker used the elapsed time on a just-finished GPU
lease while its first owner receipt was pending. In the three-GPU RAM
rerun the Arc received one member, delivered it at 184.72 s and spent
169.63 s transferring it. All 48 members reached disk in 206.60 s,
a 23.4% reduction from the run with the repeated Arc assignment.

| Construction at `2b10c10` | Wired pair, last group | Wired pair, s/member | All three, last group | All three, s/member |
| --- | ---: | ---: | ---: | ---: |
| 4 GiB, HDD scratch | 156.57 s | 3.26 | 172.64 s | 3.60 |
| 32 GiB, RAM assembly | 176.14 s | 3.67 | 206.60 s | 4.30 |

The wired pair finished sooner in both configurations. The 4 GiB
measurements at `fea81ca` were 3.23 and 3.50 s/member respectively.
Run-to-run variation on scratch exceeded the difference between builds.
In each of the four final fills, all 16 group hashes matched their
full-proof-verified references and a fresh 16-challenge proof check passed
on the first group. David's harvester reported 17,886 plots across all
75 eligible challenge samples during those fills. Its longest recorded
lookup took 5.63 s.

## Pooled GPUs with HDD destinations

A farming host with sixteen HDDs published 48 k28, strength-2 members,
three per group file. It used eight CPU threads to construct the groups.
The RTX 4090 returned members over 10 GbE, the RX 6700 XT over 1 GbE
and the Arc B580 over Wi-Fi. All generation ran on the pool workers.
With a 4 GiB plotting RAM limit the host used HDD scratch. A 32 GiB
limit let it assemble groups in RAM. Both configurations published to HDD.

Each value is time to the last durable file divided by 48. Lower is faster.
Each fill began with an empty broker history and a fresh plotting cache.
All sixteen file hashes matched the reference. Hashing and proof checks
followed the timing.

| GPUs available | HDD scratch (s/member) | RAM assembly (s/member) |
|---|---:|---:|
| RTX 4090 | 4.27 | 3.85 |
| RTX 4090 + RX 6700 XT | 4.01 | 3.42 |
| RTX 4090 + RX 6700 XT + Arc B580 | 3.63 | 3.71 |

In the three-GPU HDD-scratch run, the RTX delivered 43 members and the
Radeon delivered five. The Arc contributed none. With RAM assembly, the
RTX delivered 41 members, the Radeon six and the Arc one.

The machines also ran other workloads. In the one-, two- and three-GPU
runs with HDD scratch, the RTX worker offered 4.5, 3.9 and 7.1 GiB of host
RAM at startup. With RAM assembly it offered 7.1, 6.5 and 6.9 GiB, respectively.
That headroom limits how many members the worker can hold while sending
results. Each figure in the table comes from one fill on these shared machines.

The Arc took 13.1 s to generate its first member and 142.9 s to transfer
it over Wi-Fi. That member was the last one needed by its group. The
group reached disk about 12 s after the last group supplied by the RTX.
The wired pair finished this RAM-assembly workload fastest.

Before the broker could estimate a packed batch from smaller deliveries,
the wired pair took 5.05 s/member with RAM assembly. Near the end of that
fill, the RTX had already delivered both one- and two-member batches on
the same route. The broker had no timing for three members at its current
CPU grant and sent the remaining group to the Radeon. On the rerun, the
RTX had eight CPU threads and a direct three-member timing. It delivered
that final group in 10.12 s, compared with 59.39 s on the Radeon in the
earlier run. The changed resource offers also affect the whole-job comparison.
The HDD scratch runs used independent or jointly encoded contributions,
which use separate timings.

During scheduler development, the same three GPUs ran the RAM-assembly
case with the RTX worker limited to 4.75 GiB of host RAM. With this
fixed limit, the earlier scheduler took 6.54 s/member. The version that
accounts for live worker capacity and transfer time took 4.37 s/member.

## Reassigning a slow member during RAM assembly

On December 4–5, 2026, David repeated the 48-member fill on the same
sixteen HDDs while farming. The workers sent packed members. David used
eight CPU threads, 32 GiB of plotting RAM and no disk scratch to assemble
three members per file. Each run started with a fresh broker and plotting
cache. The RTX had enough host RAM for three members at a time. Each cell
gives seconds per member, followed by elapsed time until the last group
reached disk.

| Scheduler | RTX + Radeon | RTX + Radeon + Arc |
|---|---:|---:|
| Check transfer at its start | 3.368 (161.67 s) | 3.628 (174.15 s) |
| Check transfer throughout reception | 3.516 (168.76 s) | 3.582 (171.95 s) |
| Also consider a batch on a busy worker | 3.388 (162.62 s) | 3.601 (172.86 s) |
| Price the whole next member and allow a wider batch trial | 4.479 (215.00 s) | 4.295 (206.14 s) |

In the first three-GPU run, the Arc took 14.08 s to start sending one
member and 141.13 s to transfer it. Its group was last to publish. With
checks throughout reception, the host saw the transfer estimate rise to
158 s remaining and reassigned the member to the RTX. That group reached
disk 124.2 s earlier. Other groups were still running, so the last group
reached disk 2.202 s earlier. All sixteen files matched the reference hashes.

With transfer checks alone, the RTX generated the final group in one batch
with the wired pair and as three separate requests with the Arc enrolled.
The last input arrived 5.603 s later in the three-GPU run. The same HDD
reached durable publication 2.412 s sooner after that receipt.

Allowing a busy worker to keep a batch together gave the three-GPU run
ten RTX pairs. The RTX produced the final group in two requests with
the Arc enrolled and in one request with the wired pair. Of the 10.24 s
difference in time to publication, 10.17 s elapsed before the final
input reached David. Each figure comes from one fill on shared machines.

In the fourth pair, the RTX delivered 39 members in both runs. The
Radeon delivered nine with the wired pair and eight when the Arc supplied
one. The Arc took about 139 s to return its member while other groups
advanced. Later, the host moved an unfinished Radeon member to the RTX.
The three-GPU fill finished 8.859 s earlier. Neither run issued a wider
trial batch. The RTX received different CPU allocations during the two
fills, and the absolute times also varied between pairs.

With the Radeon excluded, the same build took 4.529 s/member on the RTX
alone and 3.906 s/member with the RTX and Arc. In the latter run the Arc
returned one member in about 131 s. The RTX delivered the other 47.
Both runs produced the same sixteen files.

For a repeat with the same CPU ceiling, the wired pair ran first and the
trio second. Every RTX assignment received six CPU threads. The pair took
176.87 s (3.685 s/member), with 42 members from the RTX and six from the
Radeon. Adding the Arc brought that down to 168.12 s (3.503 s/member),
a 4.95% reduction in elapsed time. The Arc supplied one member while
the RTX supplied 41. In both runs the RTX delivered the final group
as one batch. Its inputs reached David 8.66 s earlier in the trio,
accounting for almost the entire 8.75 s gain. All sixteen hashes matched
in both runs, and a sampled group from each passed full-proof verification.
Coverage for reusing a transfer time after a resource change and trying an
unmeasured batch size comes from the scheduling regression tests.

## Adding a worker to a running fill

On November 22, 2026, David published the same 48 k=28 members on 16
Btrfs HDDs, three per group, with eight owner threads and an 8 GiB
output limit per HDD. The RTX 4090 used 10 GbE and the Arc B580 used
Wi-Fi. Each fill started a new owner. The observer checked for each
published file after the owner's
completion message, sleeping 50 ms between scans. On the previous
build, successful process exit followed the last observation within
0.602 s. All completed fills matched the 16 full-proof-verified group
hashes and passed a fresh 16-challenge proof check on one output.

| Owner and broker | RAM, construction | Worker admission | RTX / Arc members | First group | Last group | s/member |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Previous | 4 GiB, scratch | Both, warm broker | 47 / 1 | 28.29 s | 218.64 s | 4.55 |
| Previous, repeat | 4 GiB, scratch | Both, warm broker | 48 / 0 | 25.23 s | 166.11 s | 3.46 |
| Previous | 4 GiB, scratch | Both, fresh broker | 47 / 1 | 30.25 s | 199.00 s | 4.15 |
| Candidate | 4 GiB, scratch | Both, fresh broker | 47 / 1 | 24.97 s | 180.58 s | 3.76 |
| Candidate | 4 GiB, scratch | Both, warm broker | 47 / 1 | 38.92 s | 171.59 s | 3.57 |
| Candidate | 4 GiB, scratch | RTX only | 48 / 0 | 22.27 s | 176.26 s | 3.67 |
| Candidate | 4 GiB, scratch | Arc joined during fill | 46 / 2 | 20.70 s | 281.83 s | 5.87 |
| Candidate | 32 GiB, automatic RAM | Both | 47 / 1 | 42.35 s | 205.46 s | 4.28 |
| Candidate | 32 GiB, forced RAM | Both | 47 / 1 | 38.34 s | 208.93 s | 4.35 |
| Candidate | 32 GiB, forced scratch | Both | 47 / 1 | 40.47 s | 189.17 s | 3.94 |
| Corrected broker | 4 GiB, scratch | RTX only | 48 / 0 | 22.41 s | 168.38 s | 3.51 |

The 52.53 s difference between the previous warm runs set the practical
comparison threshold for the 4 GiB two-worker case before the candidate
ran. The fresh-broker difference of 18.42 s fell inside it. Builds and
CPU tests ran on the RTX workstation. Its worker could use logical CPUs
0–23, including CPU 20 used by a pinned test. CPU use during individual
GPU deliveries was unmeasured.

In the live join, the broker listed the new Arc instance 5.567 s after
owner launch. Its first member took 115.8 s from request to validated
receipt. The broker assigned it another singleton at 158.26 s, just
before an RTX pair finished at 158.46 s. That Arc request took 128.9 s
including its broker wait. The last two group publications were 103.6 s
apart. The corrected broker uses the observed time for a larger joint
batch on the same route to estimate when the busy RTX can take the
singleton. A regression fixture reproduces this assignment. The corrected
live-join run assigned one member to the Arc and published six groups
before the trial was interrupted. Its final throughput and farming
outcome remain unverified.

At 32 GiB the automatic and forced RAM fills received 48 packed
members. Forced scratch received 48 encoded contributions and finished
16.29 s before automatic. Each target published once. At admission the
automatic owner had no comparable scratch read, merge or encoded-delivery
measurement for those targets. The three runs followed the table order.
The RTX-only comparison below repeats the two modes in reverse order.
The mixed-worker runs have one observation per mode. On the corrected
RTX-only control, 19,022 forecast evaluations used 4.146 s of wall time.
The last admission had a partial forecast. Historical replay of the four
earlier 48-member traces also lacked sufficient pre-grant evidence for
a complete through-publication forecast.

During the fresh-broker candidate fill, the highest five-second rates
were 4.627 Gb/s received on David's 10 GbE interface, 689.9 MB/s read and
913.8 MB/s written across the 16 benchmark volumes. Both SAS paths of
every tested disk and all 88 mounted farming JBODs used one SAS9300-8e
with a SAS3008 controller. It negotiated PCIe 3.0 ×4 and eight 12 Gb/s
SAS phys. The 10 GbE X540 negotiated PCIe 2.0 ×4 and shared an upstream
PCIe 4.0 ×4 bridge with the HBA. The disk counters cover the benchmark
volumes, and the NIC counters include other traffic. Controller payload
and link utilization were unavailable.

An external sampler read the live farm logs during ordinary plotting.
The farming-only control recorded 14 eligible completions, with a
maximum of 3.36384 s. Across the completed plotting runs the harvester
reported 17,886 plots and 233 eligible completions. Each of the 229
recorded full-node signage arrivals fell within one second of the inferred
start of its matched lookup. Three lookups finished after their fill's
last publication. One took 8.82234 s during the adverse join, exceeding the
8 s operating target. The farm log recorded zero timeouts, V1 proofs or
V2 qualities in these windows.

A separate local NVMe comparison pinned one CPU and published three
three-member k=22 groups per invocation. Run averages were 1.990, 2.049
and 2.017 s/member on the previous owner and 2.032, 2.031 and 2.056
s/member on the candidate. All group hashes matched and each reference
passed a 100-challenge full-proof check.
On the same local fixture in a pseudo-terminal, the final build with the
dashboard (2.040 s/member), phase tracing (2.067) and both (2.039) fell
within the two plain runs (2.164 and 2.037), with matching hashes.

## Automatic RAM and forced scratch with one RTX 4090 and 16 HDDs

These controls used the owner and broker at `f2d5863`. The previous
owner in the live-join comparison was `2b10c10`, and the candidate and
corrected rows there used intermediate builds. Each control started a fresh
owner, cache and private broker for the same 48 members on David's 16
HDDs at 32 GiB. The same RTX 4090 was the sole registered worker. The
owner reported its first and last durable publication directly. Its
verbose diagnostics used a 112 × 32 pseudo-terminal, with JSON on a
separate stream. David's running farmer reported 17,886 k=32 plots,
1.7296 PiB of effective plot size and 0.77955 PiB of loaded files.

| Run in order | First durable (s) | Last durable (s) | s/member | Forecast evaluations / wall seconds | Eligible farm lookups / maximum (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Automatic, plain | 31.49 | 243.26 | 5.068 | 87,172 / 15.77 | 26 / 5.214 |
| Forced scratch, plain | 21.95 | 176.42 | 3.675 | 16,109 / 3.922 | 18 / 4.629 |
| Automatic, dashboard | 29.95 | 234.53 | 4.886 | 83,600 / 15.09 | 25 / 4.927 |
| Automatic, phase tracing | 29.19 | 230.88 | 4.810 | 82,744 / 15.31 | 24 / 6.700 |
| Automatic, both | 29.28 | 226.33 | 4.715 | 80,576 / 14.67 | 24 / 6.698 |
| Forced scratch, plain | 21.14 | 171.07 | 3.564 | 16,038 / 3.864 | 18 / 5.654 |
| Automatic, plain | 28.44 | 231.49 | 4.823 | 82,475 / 15.06 | 26 / 5.173 |

Automatic used RAM for all groups. Each traced admission lacked a complete
finish estimate for either construction mode. Each automatic fill received
48 packed members, and each forced fill received 48 encoded contributions.
Forced scratch finished 66.84 s earlier in the first pair and 60.42 s
earlier in the reverse pair. The dashboard-only time fell between the two
plain times. Tracing alone and with the dashboard finished sooner than both
plain controls. The RTX worker could use all 24 logical CPUs, and its
host's average CPU utilization ranged from 5.73% to 15.2% across the seven
fills. Each display configuration had one observation.

All seven fills matched the 16 full-proof-checked reference hashes and
passed a fresh 16-challenge proof check on one group. The external sampler
matched all 158 recorded full-node signage arrivals to a lookup start
within one second and counted 161 eligible completions. One lookup
completed after its fill's last durable publication. The farm recorded
zero lookups over 8 s and zero timeout lines. An 80 s farming-only window
before the controls had eight eligible lookups with a maximum of 3.917 s.

Two further automatic runs at `a90f048` published the same 48 members in
225.60 and 231.73 s (4.700 and 4.828 s/member). Forecasting took 2.001
and 2.039 s across 86,632 and 89,452 evaluations. Both returned 48 packed
members and peaked at three active destination engines and one in-flight
GPU generation request, as in the earlier plain controls.
At the same revision, forcing incremental RAM construction and encoded
output returned 15 whole groups from the RTX and three packed members for
the remaining group. The owner recorded zero local fallbacks, retries or
failed tasks. The first group became durable at 19.72 s and the last at
324.76 s (6.766 s/member). Up to nine requests were in flight to the
single GPU slot.

At `3c5ff1f`, the automatic RAM fills had two generation requests in
flight to the RTX and peaked at five and four active destination engines.
Their first groups were durable at 29.03 and 29.54 s. All 48 packed members
were durable at 180.16 and 185.35 s (3.753 and 3.861 s/member). Forecasting
took 1.440 and 1.487 s. Mean time per member fell 20.1% from `a90f048`.
The automatic runs still averaged 5.18% longer than the forced-scratch
controls. Both new runs matched all 16 reference hashes and passed
a fresh 16-challenge full-proof check. The farm logged 39 eligible
completions, with a maximum of 6.174 s. All 38 recorded signage arrivals
matched and their lookups completed before the last publication.

A separate ordinary fill selected the live Gigahorse 2.7.4.giga37 reader
with `--harvester local`. For its 30 configured lookup workers, the
per-job model required 1,040 MiB for 16 HDDs, 520 MiB for eight and
260 MiB for four. With the diagnostic from `41dd81e`, a fresh 16-HDD
fill reported the reader requirement and budget in JSON and exited 2
with all target directories empty. The four-HDD fill fit the existing
512 MiB budget and published 12 members in 70.96 s. All four hashes
matched and all four groups passed fresh full-proof checks. The final Farm
screen showed 17,886 loaded plots and three completions in 30 s, all with
eligible plots. Median response was 2,733.2 ms and p95 and maximum
were 3,942.3 ms. The external sampler recorded seven eligible completions
over the full run, matched all six recorded signage arrivals and counted
zero lookups over 8 s.

## Shared compute over a dedicated Ethernet link

A GPU workstation and a storage host had separate 1 and 10 GbE links. With
MTU 1500, four concurrent encrypted SSH streams carried 9.04 Gb/s of payload
to the storage host and 9.08 Gb/s back. Each direction transferred 4 GiB.

On the 1 GbE route, a fixed-seed `fill` generated a three-member k=28
group on the remote GPU and published it on one HDD using four scratch
HDDs. Both builds produced the same 2,983,126,302-byte file. Elapsed time
includes generation, network transfer, assembly and publication.

| Enrolled compute transport | Elapsed | Seconds per member | Highest five-second NIC receive rate |
| --- | ---: | ---: | ---: |
| Previous | 83.4 s | 27.8 | 0.51 Gb/s |
| Updated | 57.0 s | 19.0 | 0.94 Gb/s |

With twelve scratch HDDs and three output HDDs, the updated build published
three three-member groups in 139.8 s, or 15.5 s per member. Its fastest
five-second interval reached 0.97 Gb/s on the 1 GbE link. All three
groups passed full-proof verification. The storage host received 9.98 GB.
At the same bytes per member, a producer finishing one member every 2.2 s
would require 4.03 Gb/s inbound and 452 MB/s of final plot writes, plus
scratch I/O.

On the same drives, a 5 GiB cap per output filesystem fit five members in
two groups. Allowing up to nine members per destination took 305.0 s and
generated 21 members to find and fill the available space. Repeating the
fixed-seed job with `--max-groups 2 --max-total-members 5` took 239.1 s
and generated 15 members. All six published files matched byte for byte.
The known member limit saved 7.28 GB of traffic received by the storage host.

The dedicated 10 GbE comparison kept the broker on the management network.
Plot data went directly from one RTX 4090 worker slot to the storage host.
Both builds used the same seed, three output HDDs, twelve scratch HDDs,
24 GiB of owner RAM and a 5 GiB limit per output. Timings start at `fill`
launch and end at publication and clean exit. File hashing, proof verification
and the subsequent resume check ran outside that interval.

| Capacity-limited fill, 15 published members | Previous planner | Updated planner |
| --- | ---: | ---: |
| Initial comparison | 221.1 s | 172.1 s |
| Repeat with the final scratch reservation policy | 187.2 s | 167.3 s |
| Seconds per published member on the repeat | 12.48 | 11.15 |
| Complete members received | 21 | 15 |
| Storage-host NIC receive bytes on the repeat | 24.53 GB | 19.42 GB |

The updated planner stopped six transfers after the validated chunks proved
the candidate could not fit. The repeat took 10.6% less wall time and
received 20.8% fewer bytes. Worker generation still started for each probe.
On the repeat, the highest five-second NIC receive rate was 1.77 Gb/s.
Across the fifteen drives, the highest five-second read and write rates
were 322 MB/s and 476 MB/s, respectively. For the 15 completed contributions,
the worker reported 6.76 s per member processing generation and encoding,
excluding sends.

With the five-member limit supplied in advance, the same 15 members took
130.9 s with the previous planner and 132.5 s with the final planner. Each
received 17.25 GB. Reserving larger compressed-input runs for every rollover
had taken 142.9 s in this control. With one three-member group per drive,
the nine-member job took 106.7 s with the previous planner and 101.1 s
with the final planner. Both received 9.98 GB. All six distinct output files
matched the baseline SHA-256 hashes and passed full-proof verification.
Resuming the capacity-limited fill generated zero additional members.

The previous transport verified the signed membership registry repeatedly
while receiving a frame. The update checks both authenticated identities
against one verified registry and reuses that result while the trusted
certificate and signed policy match. Two 512 MiB loopback transfers on
the GPU workstation, with enrolled peers and 1 MiB frames, delivered
1.1 Gb/s with the previous build and 18.9–22.1 Gb/s with the update.
On the storage host, the updated transport delivered 7.4–7.7 Gb/s on one
enrolled loopback connection and 13.9–14.7 Gb/s across two connections.

Independent direct-I/O tests used unnamed temporary files on the mounted
filesystems. The mixed workload ran for ten seconds. The all-read and
all-write workloads ran for twelve seconds. Rates include the last write flush.

| Load on the storage host | HDD reads (MB/s) | HDD writes (MB/s) | 10 GbE traffic during disk I/O |
| --- | ---: | ---: | --- |
| Eight readers and seven writers | 2,127 | 1,860 | Idle |
| Eight readers and seven writers with inbound SSH | 2,125 | 1,856 | 9.79 Gb/s received |
| Sixteen readers | 3,240 | — | Idle |
| Sixteen readers with inbound SSH | 3,240 | — | 9.80 Gb/s received |
| Sixteen writers | — | 3,328 | Idle |
| Sixteen writers with outbound SSH | — | 3,329 | 9.84 Gb/s sent |

Both SAS paths of every disk led to the same SAS3008 HBA. Its PCIe 3.0 x4
link carries up to 3.94 GB/s in each direction before transaction overhead.
The sixteen-drive runs reached 82.3% of that rate on reads and 84.5% on
writes. The X540 NIC negotiated PCIe 2.0 x4. Their common upstream
bridge negotiated PCIe 4.0 x4. NIC counters include protocol overhead.

An eight-second sweep on the same filesystems measured where adding disks
stopped increasing sustained bandwidth in one direction.

| Active HDDs | 8 | 12 | 14 | 16 |
| --- | ---: | ---: | ---: | ---: |
| Read MB/s | 2,255 | 3,215 | 3,236 | 3,237 |
| Write MB/s | 2,249 | 3,221 | 3,311 | 3,309 |
