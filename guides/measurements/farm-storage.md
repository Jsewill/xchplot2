# Farm storage measurements

Use these results to distinguish scratch bandwidth, durable publication and harvester lookup latency. Compare runs within the same workload and output device.

[Find a measurement by topic](../../BENCHMARKS.md#farm-storage-measurements) · [Run a benchmark](../verify-and-bench.md#benchmark-a-device)

## Publishing the same group over 10 GbE

On December 10, 2026, a workstation RTX 4090 ran a k28, strength-2 `fill`
to empty directories on a storage host. Each test published one two-member
group. The remote directories used SSHFS over 10 Gb Ethernet. Both disks
used Btrfs. The RAM row used local Linux tmpfs. The timed interval ran from
job start to the last new publication and included assembly and sync.
Each file matched the same SHA-256 digest and passed a full proof check.

| Destination from the 4090 | Previous, seconds per new durable member | Revised, seconds per new durable member |
|---|---:|---:|
| Local RAM | 2.95 | 3.00 |
| Storage host’s HDD over SSHFS | 14.94 | 15.93 |
| Storage host’s SSD over SSHFS | 15.37 | 14.71 |

There was one job per cell and no separate warmup. In both builds the remote
publication took substantially longer than the local RAM publication.
The similar HDD and SSD times include the SSHFS path. A direct local-disk
fill can behave differently. The test disabled compute pooling and automatic
harvester monitoring. It did not measure farming lookup latency.

## CPU fills on local HDD and SSD

The Ryzen 7 5800X storage host also ran `fill --devices cpu` locally. Each
job generated four k28, strength-2 members and published two groups of two
members to a single Btrfs destination. The measured interval ran from
job start through the second publication. Each disk received the same two
files in each run. The files matched their full-proof-verified digests.

| Destination | Previous, seconds per new durable member | Final, seconds per new durable member |
|---|---:|---:|
| HDD, one run per build | 24.83 | 23.91 |
| SSD, two runs per build | 21.68, 22.19 | 21.63, 21.88 |

The SSD ranges overlap. An earlier version averaged 22.49 and 22.54 s/member
on that SSD. It tried eight physical cores on two consecutive members, even
though using all 16 logical CPUs had generated a member faster. The final
build used 16, 8, 16 and 16 logical CPUs across each four-member job.
Another processor favored physical cores in a longer run. [Ten-plot Ryzen
9 5950X comparison](processors.md#cpu-placement-and-fragment-export-on-the-ryzen-9-5950x)

## Grouped plots on HDDs

On November 17, 2026, a Linux storage host with a Ryzen 7 5800X used one
RTX 4090 worker over 1 Gb Ethernet to build k=28, strength=2 groups on
18 TB Toshiba MG09SCA18TA HDDs with Btrfs. Plotting used `--workers 8` on
the storage host. The SYCL Release build included the grouped-compute changes
based on `e0173cbad19a` and pos2-chip `ff89d3e`.

With a 4 GiB plotting RAM budget, a three-member group on one HDD took
153 s with the original external construction path. The updated receiver
and codec policy took 99 s in each of two runs with the same inputs.
These are whole-job times sampled once per second, with no separate warmup.

Across four matching HDDs, the plotter wrote one six-member group per drive
under an 8 GiB RAM budget. With destination scratch enabled, the original
plotter took 16.78 minutes and the updated plotter took 8.87 minutes. Both
reported 53.42 GB of construction writes. With destination scratch disabled,
the updated plotter took 11.59 minutes and reported 86.04 GB of writes. Each
configuration had one uninterrupted timed run with the same plot identities.

## Automatic fills on an active farm

On November 24, 2026, a Linux storage host ran k=28, strength=2 fills on
empty HDDs while its Chia harvester had 17,886 plots loaded. Two enrolled
GPU workers supplied compute. Each group contained three members. The owner
had a 32 GiB plotting RAM cap and chose incremental RAM construction in all
three automatic runs. These measurements preceded the change that lets an
independent writer try a complete encoded group when the pool has spare capacity.

| Destination layout | New members | First group durable, s | Last group durable, s | Seconds per new durable member | Eligible lookup p95, s (count) |
|---|---:|---:|---:|---:|---:|
| One group on one HDD | 3 | 23.50 | 23.50 | 7.83 | 10.24 (2) |
| Three successive groups on one HDD | 9 | 23.16 | 60.05 | 6.67 | 14.90 (6) |
| One group on each of four HDDs | 12 | 42.60 | 131.74 | 10.98 | 24.28 (13) |

Times run from the start of the command through publication. On one HDD,
workers encoded complete groups for direct publication. In the four-HDD run,
four destinations received packed members for assembly on the owner. Across
the 12 members, the workers recorded 109.61 seconds waiting to send frames.
Waits on different workers can overlap.

For the same four destinations and plot identities, forcing incremental
construction took 128.44 seconds with automatic worker output. With
`--compute-output encoded`, the workers returned four complete groups.
The first published at 21.96 seconds and the last at 73.36 seconds,
or **6.11 seconds per durable member**. The encoded run transferred 12.15 GB
and spent 0.93 cumulative seconds waiting to send frames. Every published
file matched its automatic counterpart and passed full-proof verification.
Each transfer policy had one timed run on this layout.

Forced external construction took 29.37 seconds per member on the single
group and 20.48 across four HDDs. The three-group external run on one HDD
ended early. One attempt received a zero-entry GPU result. A later attempt
published its first group before the broker rejected a delivery whose lease
had been fenced.

A separate two-minute farming-only window recorded a p95 of 17.75 seconds
across 12 eligible lookups. The machines were shared and the lookup counts
varied by run. A comparison of sustained lookup latency would require longer
matched farming windows.

## Fill startup at 1,024 directories

A managed fill on one local filesystem requested two single-member groups
in each of 1,024 empty directories. The command took 132 seconds to issue its
first grant, including durable job setup in each directory. The controller
spent 0.47 ms on the forecast for that grant. It accounted for all 2,048
members, including 1,024 in later groups, and reported unknown timings for
all 1,024 destinations. The test stopped after the first grant.

## External scratch bandwidth

A 4 GiB stream through the external run writer and reader measured the
following rates on the storage host. The scratch write includes physical
reservation, payload writes and durable flushes. Reads checked ordering after
clean-cache eviction. The direct-I/O columns use separate sequential tests
with 2 MiB requests and five seconds of work per HDD. Rates are decimal MB/s.

| Scratch HDDs | External write | External read | Direct write | Direct read |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 819 | 918 | 1,064–1,071 | 1,072–1,073 |
| 16 | 2,281 | 2,492 | 3,322–3,329 | 3,234–3,237 |

The scratch runs used a 4 GiB RAM grant, a 16 MiB I/O window and 32 MiB
extents. A longer 16 GiB stream with those settings sustained 807 MB/s
writing and 957 MB/s reading on four HDDs, and 2,395 MB/s writing and
2,797 MB/s reading on 16. For the 4 GiB stream the previous external writer
and reader delivered 259 and 269 MB/s with the run distributed across four
disks. Supplying those same directories to the previous plotter for a fresh
job selected one scratch disk.

A 24-member k=26, strength=2 plot used four scratch HDDs, a separate output
HDD, eight CPU workers and 4 GiB of RAM. With the same identity and two-member
batches, the previous plotter finished in 379.1 s and the updated plotter
finished in 345.6 and 347.6 s. Encoding fell from 25.9 to 11.1–11.5 s,
merging from 13.9 to 5.3–6.1 s, and final packing from 43.3 to 33.8–34.9 s.
CPU generation took 291.3 s before and 289.3–290.0 s after the change.
All three 5,530,724,485-byte files had the same SHA-256.

With two simultaneous eight-member k=24 groups, each destination used a
different pair of the four scratch HDDs. The previous planner assigned one
scratch HDD per destination. Both runs took about 48 s under the shared
eight-worker CPU budget. Each group matched its counterpart byte for byte.

In a separate 12-member k=24 plot, an independent sequential reader sustained
279 MB/s on one of the four scratch HDDs. That disk received 7.2% of the
physical scratch-drive writes, compared with 32.0% for the same plot with the
reader stopped. The two runs took 41.5 and 40.1 s respectively and produced
identical files.

## Final packing on four scratch HDDs

Both builds used bandwidth-aware scratch placement. The previous planner
merged four runs before packing the eight that remained. The updated planner
packed all 11 directly. This avoided 1.89 GB each of scratch reads and writes
for a 24-member k=26 group, and 4.13 GB each for a 12-member k=28 group. Both
used strength 2, eight CPU workers, four scratch HDDs and a separate output
HDD. The modeled peak RAM and the SHA-256 of each finished plot matched across
builds.

The k=26 job generated its members on the CPU in two-member batches under a
4 GiB RAM limit. The k=28 job used one-member batches and an 8 GiB limit.
The same twelve raw inputs were generated once on an RTX 4090 in 26.30 s
and loaded from the storage host for each run. The k=28 construction time
excludes the measured time to load and decode those inputs. Each build ran
the k=26 job once. The k=28 ranges cover three runs of the previous build
and two of the updated build.

| Per-group measurement | Previous | Updated |
| --- | ---: | ---: |
| k=26, 24 members, entire CPU job | 347.1 s | 333.1 s |
| k=26, final packing | 34.1 s | 26.6 s |
| k=28, 12 members, construction | 126.1–127.5 s | 97.6–99.1 s |
| k=28, final packing | 71.4–72.2 s | 55.6–57.1 s |

At 2.2 s of production per member, 12 members add 26.4 s when generation
and construction run in sequence. On this layout that projects to 281–283
finished k=28 members per hour with the previous build and 344–348 with the
updated build. Final packing produced 208–214 MB/s of finished plot data.
Two isolated sequential writes on the output HDD measured 251 and 253 MB/s.
Keeping up with one member every 2.2 s at this plot size requires 450 MB/s of
aggregate output bandwidth.

A separate k=28 comparison used three dedicated scratch HDDs and shared the
output HDD as a fourth scratch disk, with a 3 GiB scratch allowance per disk.
Both runs packed all 11 inputs directly. Packing took 77.8 s with the previous
read-ahead schedule and 72.2 s when the packer retried deferred reads each
window, with one run per setting.

## Packing onto independent output HDDs

Three k=28, strength-2 groups each had 11 members staged on four dedicated
scratch HDDs and a separate output HDD. The same public `batch --resume`
command finished the three groups under a shared 24 GiB RAM budget. Timing
starts at resume and ends after publication. Member generation, staging and
subsequent hash verification fall outside this interval.

| Shared codec workers | Previous time | Updated time | Previous finished MB/s | Updated finished MB/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 160.1 s | 97.8 s | 204 | 334 |
| 8 | 56.0 s | 47.5 s | 583 | 687 |

With one codec worker, the previous planner wrote one destination at a time.
The updated planner wrote all three concurrently. With eight workers both
planners used all three writers. The update aligned the buffered output writes
and averaged 716 MB/s of physical scratch reads and 687 MB/s of physical
output writes. This finished one member every 1.44 s. A producer supplying
one of these members every 2.2 s needs 450 MB/s of finished output. The three
SHA-256 digests matched at both worker counts. Each configuration had one
timed run.

Two direct-I/O trials on the same disks paced scratch reads to the plotter's
measured read/write ratio. Each output wrote 2 GiB sequentially. Counting
finished bytes through the last device completion gave 743–744 MB/s across
three outputs. The eight-worker pack reached 92.4% of that rate.

With one output HDD, four scratch HDDs and eight workers, a separate
12-member k=28 group packed at 216 MB/s before the change and 241 MB/s
afterward. Both builds produced the same 11,876,141,735-byte file. A
direct-write prototype with an additional 16 MiB buffer per writer packed
this file in 48.4–48.8 s. The buffered implementation took 49.4 s using
the two output windows already covered by the RAM grant.

Using the same 15 HDDs, seven outputs shared eight scratch drives. One
output had two dedicated scratch drives and the other six had one each.
With 16 workers, a 16 MiB I/O window and 24 GiB of RAM, the previous build
published seven six-member k=28 groups in 49.0 s (849 MB/s). The updated
build took 34.3 and 35.7 s (1,167–1,214 MB/s), or 0.82–0.85 s per member.
All seven files matched across builds and passed full-proof checks.

The two final direct-I/O trials yielded 1,572 MB/s at the same per-disk
traffic mix. Packing reached 74–77% of that sequential rate. Block-device
counters averaged 1,210–1,255 MB/s of scratch reads and 1,163–1,206 MB/s
of output writes across the two plotting runs. The HBA negotiated PCIe 3.0
x4, which carries up to 3.94 GB/s in each direction before transaction
overhead.

Before enabling read-ahead on individual scratch HDDs, the updated planner
and aligned writer reached 1,006 MB/s with a 16 MiB window and 906 MB/s
with a 64 MiB window on those seven groups. A separate six-member group
using one scratch HDD and one output HDD packed at 180 MB/s with synchronous
refills and 188 MB/s with the ordered read-ahead queue.

For a fresh, CPU-bound comparison, one worker generated and packed three
eight-member k=24 groups. The previous build took 216.5 s and the final
build took 216.2 s. All three files matched across builds. The planner keeps
its ordinary concurrency during unmeasured CPU generation and can open
independent HDDs for final packing.

## Time to publish a group assembled in RAM

A single RTX 4090 worker sent three k=28 members over 10 GbE to a storage
host with eight plotting CPU workers and a 32 GiB RAM grant. With
`--construction auto`, `fill` kept all three members in RAM and wrote the
group directly to one HDD. Each build ran twice with the same owner and seed.

| Mean time per group | Previous | Updated |
| --- | ---: | ---: |
| Generate and receive three members | 16.0 s | 15.9 s |
| Plan the first batch | 4.60 s | 1.00 s |
| Encode and durably write the group | 14.4 s | 14.4 s |
| Launch to publication | 35.5 s | 31.9 s |

Planning now acquires a CPU slot per output window and can reuse the member
hash calculated during delivery. Mean time to publication fell 10.1%.
The final write phase delivered 208 MB/s against a 241 MB/s sequential
direct-write measurement on the same HDD. All four files had the same
SHA-256 and contained 2,983,531,299 bytes.

With two output HDDs sharing the same GPU and RAM grant, each drive received
one three-member group. The mean time until both groups were published fell
from 51.4 s to 46.0 s across two runs per build. Each drive's file matched
across builds, and every run used zero scratch bytes.

## Streaming a fresh group to HDD

On November 19, 2026, the same RTX 4090 and 10 GbE connection ran the
three-member k=28 workload with one worker slot, comparing the streaming
build with `48f679f`. For one destination the worker encoded the complete
group in file order. The owner validated incoming chunks and started writing
them while the rest of the group was still in transit.

| Workload | Previous per member | Streaming per member | Previous elapsed | Streaming elapsed | Less time |
| --- | ---: | ---: | ---: | ---: | ---: |
| One HDD, 3 members | 10.64 s | 6.68 s | 31.93 s | 20.05 s | 37.2% |
| Two HDDs, 6 members | 7.67 s | 5.53 s | 46.01 s | 33.16 s | 27.9% |

Per-member time divides wall time from launch to the last publication by the
total members published across all drives. Times are means of two runs per
configuration with no untimed plotting warmup. The files matched the previous build's
SHA-256 on each destination and all runs used zero scratch. Full proof checks
passed for the single-drive output and both paired outputs.

The default checkpoint setting and explicit `--checkpoint-bytes auto`
published in 20.10 s and 20.01 s. Both selected a 4 GiB target after the
first measured interval and finished the 2,983,531,299-byte file with three
checkpoints. Fixed-target comparisons on the same drive averaged 21.61 s
at 256 MiB, 20.11 s at 1 GiB, 20.26 s at 2 GiB, and 19.88 s at 4 GiB
(two runs each). Four additional automatic runs on the same streaming path
ranged from 19.87 s to 20.31 s.

During the receive, validate, and write phase, the owner delivered 235.2 MB/s
of final plot data. An independent 2 GiB sequential direct write with
`fdatasync` measured 240.9 MB/s on that drive. One-second block and network
counters showed substantial disk writes by eight seconds from launch while
data was still arriving. Assuming 2.2 s to produce each member, producing
all three and then writing the file at the measured sequential rate would
take 18.98 s before scheduling and publication overhead.

With two drives the worker sent three packed members to the first destination
in one lease. That drive encoded and wrote its group locally while the worker
produced the second group in file order. Both HDDs wrote concurrently. Their
combined peak over a one-second sample was 528 MB/s in the first run and
508 MB/s in the second. Peak receive traffic on the 10 GbE interface was
3.92 Gb/s and 3.93 Gb/s, respectively.

## Rotating output and scratch roles during `fill`

On the same 16 HDDs, a planner based on `2e41083` used the single advertised
GPU worker slot when choosing the initial set of output groups. The workload,
32 GiB plotting RAM budget, and farming limits matched the preceding test.
Each filesystem had a 1 GiB free-space reserve. Elapsed time starts at
launch and ends at publication. Each build published one three-member
k=28 group on each drive. Live harvester lookup latency was unmeasured.

| Planner | Runs | Seconds to first group | Seconds per published member | Disk reads per run | Disk writes per run |
| --- | ---: | ---: | ---: | ---: | ---: |
| `2e41083` | 2 | 98.9 | 16.36 | 49.56 GB | 108.3 GB |
| Worker-aware HDD admission | 2 | 38.0 | 5.23 | 0 GB | 48.10 GB |
| Final build with bounded codec reservations | 1 | 47.8 | 5.26 | 0 GB | 48.10 GB |

Times and byte counts are means where two runs are shown. The revised
planner wrote the groups directly to their destinations. All 16 files
matched the corresponding SHA-256 digests from the full-proof checks
in each run. Disk counters cover plotting through process exit. Hashing
and verification took place afterward.

In the final run the highest one-second samples were 536 MB/s combined
disk writes and 3.89 Gb/s inbound Ethernet. The independent array
write test reached 3,328 MB/s. Thirteen generation batches started
while a destination writer was active.

The 48 members occupied 47.73 GB. At a production time of 2.2 s/member,
the destinations would have to sustain about 452 MB/s of final writes.
The single-HDD direct-write reference was 241 MB/s. At that speed at
least two independent destination writers are needed to keep up, even
with all scratch reads and encoding overlapped. At the measured 208 MB/s
for encoding and durably writing on one HDD, two such writers would deliver
416 MB/s if each sustained that rate.

At 4 GiB, the same worker filled eight HDDs with 24 members using disk
scratch. The choice of destinations affected the first publication and
the total fill time differently.

| Eight-HDD layout | Runs | Seconds to first group | Seconds per published member |
| --- | ---: | ---: | ---: |
| `2e41083`, three scratch HDDs for seven groups and seven for one | 1 | 43.9 | 13.33 |
| One destination with seven scratch HDDs per group | 1 | 41.1 | 13.45 |
| Two destinations with three scratch HDDs each | 2 | 51.8 | 9.78 |

The two-destination runs took 9.81 and 9.76 s/member. Each started ten
generation batches during a destination write and published a group on
each of the eight HDDs. The other two layouts started every generation
batch while the writers were idle. Both final runs matched all eight
full-proof-checked reference files. During testing an abandoned encoding
request kept the only GPU slot reserved while a generation task waited.
The final broker expires unclaimed encoding requests at the window's deadline.

With four HDDs, a 4 GiB run put two groups on each destination for the
same 24 members. Each group used one scratch HDD. All four drives
published their first group before any published a second. The final
build took 14.34 s/member, compared with 9.78 s/member on eight drives.
All eight groups on the four drives passed full-proof verification.
A four-drive trial with single-member batches earlier in development
took 13.94 s/member. Each four-drive configuration ran once.

In the two eight-HDD runs, the single worker spent 6.85 s/member generating
and encoding compressed contributions, excluding time sending them. In
the final 32 GiB run it spent 1.43 s/member on that counter and transferred
three members per task. Worker time and storage time overlap.

## Scratch reservations and parallel checkpoint writes

A follow-up compared commit `596dd0a` with the updated plotter on the same
4 GiB storage host and single RTX 4090 worker. The updated plotter bounds
temporary contributions using the plot format and flushes checkpoint
summaries across independent scratch HDDs. The automatic planner selected
two destinations at a time for the three-member k=28 groups.

| Plotting HDDs | Members | Control (s/member) | Updated (s/member) | Control scratch (GiB/destination) | Updated scratch (GiB/destination) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 24 | 8.74 | 8.31 | 7.08 | 3.45 |
| 16 | 48 | 8.18 | 7.93 | 6.85 | 3.45 |

Time runs from launch through the last durable publication. Scratch is the
mean reported peak reservation per destination. Those peaks can occur at
different times. At the same 24-member endpoint, the updated sixteen-drive
fill averaged 8.19 s/member. The eight-drive run recorded 2,161 file syncs,
down from 4,681. A separate trial using larger GPU requests took 224 s
for 24 members, versus 210 s for the control.

Both sixteen-drive controls measured 8.18 s/member. In the paired runs,
the worker averaged 3.25 s/member generating fragments in the control and
3.23 s/member in the updated build.
Processing and sending together occupied its single slot for 6.25 s/member.
The plotting HDDs averaged 130 MB/s read and 283 MB/s written. The storage
NIC received 1.12 Gb/s, with a best five-second interval of 1.77 Gb/s.
Every updated group matched its full-proof-checked reference by SHA-256.
Across the two updated fills the harvester completed 61 challenges with
eligible plots on the six C29 farm drives. The longest lookup took 0.93 s.

## Packing fixed-size groups from HDD scratch

Each fill published 48 k=28 members as 16 three-member groups. The storage
host and each worker had a 4 GiB plotting RAM cap. The RTX 4090 used 10 GbE
and the RX 6700 XT used 1 GbE over SSH. The harvester had 17,886 v1 plots
loaded on separate drives. Automatic construction admitted two destinations
and used up to 14 scratch HDDs.

With other workstation work paused, the time from launch to durable
publication of the last group gave the following results.

| GPU workers | Previous (s/member) | Updated (s/member) |
| --- | ---: | ---: |
| RTX 4090 | 4.49 | 4.43 |
| RTX 4090 and RX 6700 XT | 4.66 | 4.66 |

The two-GPU fills finished in 223.9 and 223.7 s respectively. Earlier
4090-only fills took 4.40 s/member with the previous build and 4.45
with the update. The solo timings overlap across the two comparisons.

The previous build wrote 3.22 GB of staging summaries per fill. Committing
the sealed runs directly in the packing checkpoint eliminated those writes.
Packing still read 49.6 GB per fill. On the updated two-GPU run with the
workstation available, the plotting disks averaged 221 MB/s read and
437 MB/s written. The 10 GbE interface averaged 1.82 Gb/s received.
These counters cover launch through process exit. Final packing on two
destinations overlapped for 17.8 s during that fill.

In a separate run with workstation memory pressure, available host RAM
on the 4090 worker dropped to 588 MiB. The Radeon delivered 18 of the
48 members, and durable publication took 7.43 s/member. With the
workstation available, the Radeon delivered two members.
All 16 groups matched full-proof-checked references by SHA-256 in every
fill. Across the four fills in the table the harvester completed 92
challenges with eligible plots. The longest lookup took 6.32 s.

A separate two-GPU trial admitted four destinations early under the same
4 GiB limits. It received 39 members as packed fragments and nine as
compressed scratch contributions. Publication took 10.35 s/member,
compared with 4.83 s/member in its two-destination control.

## Dedicated destinations with 4 GiB of construction RAM

One RTX 4090 supplied 48 members to the same 16 HDDs on November 23, 2026.
Each run had eight owner threads and produced 16 three-member files. The regular farming
planner chose the collections. With dedicated destinations the other
HDDs were available exclusively for scratch. With all destinations
eligible the planner could temporarily use idle destinations for scratch.
Job times include successful process exit.

| Destination HDDs | Scratch HDDs used at peak | Previous job | Revised job | Previous s/member | Revised s/member |
|---:|---:|---:|---:|---:|---:|
| 1 | 15 | 392.31 s | 291.36 s | 8.17 | 6.07 |
| 2 | 14 | 272.61 s | 266.51 s | 5.68 | 5.55 |
| 16 | 14 | 162.09 s | 148.62 s | 3.38 | 3.10 |

On the single destination, 13 succeeding groups received their 39 members
while the preceding file packed. The first publication took 23.08 s,
compared with 23.29 s before the change. The last publication moved from
392.15 s to 291.24 s. The output HDD delivered 163.9 MB/s of final plot
bytes over that full interval. Aggregate writes across scratch and output
rose from 258 to 348 MB/s. Linux block counters put the destination's
busy time at 75.6%, up from 54.9%. All 16 final files matched the previous run.
With two destinations, three groups received nine members in total while
their predecessors packed. The two runs finished writing identical files in 272.53 s
and 266.39 s. Each of the 16 destinations received a single group, making
that row a control for the other scheduling changes and run-to-run variation.

Each layout was compared against its own reference because automatic
collection assignment can change the output when files move between drives.

For a byte-identical comparison across layouts, the storage controls fixed
collection 0 and used the previous owner. The harvester model allowed 16
eligible families, eight cores, eight lookup workers and 1 GiB of reader
memory. Plot construction still had 4 GiB. One destination took 393.60 s,
two took 271.21 s and 16 took 148.89 s. All three layouts produced the
same 47,731,349,036 bytes. The one- and two-drive modeled response bounds were 5.70 s and
3.55 s against the same 8 s deadline. The default four-core reader with
these 16 families on one HDD would have required 10.44 s.

## Publishing successive groups to one SATA SSD

David published 24 k=28, strength 2 members to one Btrfs SATA SSD while
farming. Each file contained three members. The plotting host had eight
CPU threads and a 32 GiB RAM budget for assembly, with destination scratch
available. The RTX 4090 connected over 10 GbE, the Radeon RX 6700 XT over
1 GbE and the Arc B580 over Wi-Fi. Each run started with a fresh broker and
plotting cache. Elapsed time ends when the eighth file is durable.

| Scheduler | Workers available | Elapsed | Seconds per member |
|---|---|---:|---:|
| Previous | RTX + Radeon | 205.83 s | 8.58 |
| Overlap successive groups | RTX + Radeon | 162.68 s | 6.78 |
| Whole groups, RTX-only control | RTX | 132.36 s | 5.52 |

In the second run, the owner received members for six successor groups while
writing the preceding file. The RTX supplied all 24 members in each run.
In the RTX-only control it encoded each complete group and streamed it directly
to the writer. All three fills used RAM for assembly and zero bytes of scratch.
The timings include generation, transfer, assembly and publication.

A six-member control used the same input and produced two byte-identical
files in each mode. With the RTX and Radeon available, requiring individual
members took 48.81 s. Requiring whole-group streams took 33.12 s. The RTX
delivered all six members in both runs and received eight CPU threads per
grant. Its available host RAM differed. With the owner's RAM limited to
2 GiB and external construction selected, the same files took 87.23 s
and scratch peaked at 6.90 GiB.

On a 36-member run with the two wired GPUs, a slow SSD sync kept the scheduler
from using the second link. The RTX produced all 36 members in 264.04 s
(7.33 s/member). After the controller allowed an independent transfer to
use the time available before a later file, the Radeon supplied three
members and the fill took 234.31 s (6.51 s/member). The remaining files
then gave the Radeon less time than its measured delivery for another
group. All twelve files matched the earlier runs.

David then ran the same build and the same 36 members with one, two and
three GPUs available. The broker and timing cache started empty each time.
Each file contained three members, and all assembly used RAM.

| Available GPUs | Members in published files | First file | Last file | Seconds per member |
|---|---|---:|---:|---:|
| RTX | 36 RTX | 13.84 s | 203.93 s | 5.66 |
| RTX + Radeon | 33 RTX, 3 Radeon | 27.74 s | 238.13 s | 6.61 |
| RTX + Radeon + Arc | 33 RTX, 3 Radeon | 30.35 s | 184.37 s | 5.12 |

The wired pair opened by requesting individual members. Its first file took
13.90 s longer than the RTX-only run. Preparing the tenth file on the Radeon
saved 8.09 s on that file. The ten other RTX files took 28.39 s longer in
total, including 21.70 s before the worker announced the encoded file sizes.
The RTX received the same eight CPU threads, host RAM and GPU memory for
these matched requests. In the three-GPU run, the Radeon again delivered
the tenth file. The owner withdrew the Arc trial in time to publish the
last file from the RTX. The Arc contributed no published members. The ten
other RTX files spent 17.27 s less waiting for SSD sync than in the solo
run. All twelve files matched across configurations and passed full-proof
sampling. Each configuration ran once on the live farm.

A fresh repeat of the same 36-member fill measured how the controller
handled a second wired GPU and a third GPU that lost its device during a
request. The group width was fixed at three for comparison.

| Available GPUs | Members in published files | First file | Last file | Seconds per member |
|---|---|---:|---:|---:|
| RTX | 36 RTX | 16.72 s | 218.25 s | 6.06 |
| RTX + Radeon | 33 RTX, 3 Radeon | 27.48 s | 213.01 s | 5.92 |
| RTX + Radeon + Arc | 36 RTX | 32.95 s | 201.35 s | 5.59 |

The Radeon supplied the tenth file in the wired run. In the three-GPU run,
the controller reassigned the failed Arc request and completed all twelve
files. Only the RTX supplied members for publication in that run. Variation
in RTX service and SSD sync time matters when comparing these single runs.
All twelve file hashes matched across runs. Two files per run were sampled
for full-proof verification.

A shorter run gave David's CPU two plotting threads and 12 GiB within the
same 32 GiB owner budget, with both wired GPUs available. The previous
build published six members in 171.46 s (28.58 s/member). The revised
build finished in 92.97 s (15.50 s/member). In the earlier run David
generated the last member on its CPU. In the repeat the RTX handled it,
bringing the split to five RTX members and one CPU member. Both timings
include the first file and end at the second file's durable publication.

## Publishing one member to the plotting machine's NVMe

A cold `fill` wrote one k28, strength 2 member to a Btrfs NVMe destination
using 7 GiB of owner RAM and zero scratch. With the local RTX 4090 alone,
the file was durable in 7.94 s. With a remote RX 6700 XT also available over
a 1 GbE link, the same file took 20.45 s. In both runs the local RTX supplied
the published member. Both files were byte-identical and passed 27 full proofs.

In the second run, the Radeon first generated the member and announced its
encoded sizes. The owner declined that transfer before receiving plot data,
then generated the same member locally. A single cold publication measures
startup and placement as well as plotting. It provides no steady-state rate.

A follow-up used a RAM destination, a 2 GiB output quota and 7 GiB of
owner RAM. With the older Radeon worker, the owner calculated that the
file needed 3.07 GiB and declined the stream. The final size was
1,002,483,749 bytes. Forcing encoded delivery fell back to individual
members and took 33.07 s. With the corrected size estimate,
the worker streamed the file on its first attempt in 21.21 s. Its peak
file reservation was 1.08 GiB. With automatic placement and the same two
GPUs available, the local RTX supplied the member in 6.56 s. The two
routes produced identical files and passed full-proof verification.

## Group size, build time and reader latency

Each size had one fresh build with the same group identity, HDD and 8 GiB
plotting RAM budget. Destination scratch was enabled. All three file sizes
rounded to 988.2 MB per member in decimal units.

| Members | Full build, min | Build, s/member | First quality lookup, ms | Repeat lookup, ms |
|---:|---:|---:|---:|---:|
| 71 | 47.91 | 40.49 | 98.27 | 42.25 |
| 72 | 48.45 | 40.37 | 99.18 | 42.76 |
| 73 | 49.17 | 40.41 | 98.53 | 43.31 |

Reader times are means over three passes of the same 32 deterministic
challenges per file. Each size had a separate calibration before the timed
passes. File order rotated on each pass. The first lookup includes opening
a new reader. The repeat uses the same reader and challenge. Before each pass
the test requested file-cache eviction. Linux controlled which pages stayed
cached. The per-pass mean first-lookup times overlapped across group sizes.
The 71-member file had the fastest mean repeat lookup.

Growing an already published group on one HDD took 13.66 minutes from 71 to
72 members and 13.98 minutes from 72 to 73. Each run used an 8 GiB plotting
RAM budget and included rewriting the group. Preparing independent copies
for the comparison took place outside those timings.

For a layout of 10,000 members on each of four HDDs, a target of 73 used
137 files per drive. A target of 71 used 141. The calibrated stateless
reader profile gave 73 the lowest modeled recurring work of the three,
1.67% below 71. The model used four harvester cores, four lookup workers,
the default storage service estimates and an eight-second response deadline.
The planner used in that benchmark extrapolated beyond the sampled sizes.
It selected groups of up to 1,667 members on four drives and up to 385 on
all 16 test drives at the same per-drive workload.
The corresponding modeled response bounds were 7.08 s and 7.78 s. The
November 17 builds and reader measurements covered 71 through 73 members.
See [farming layout and reader calibration](../farm-layout.md#size-groups-for-your-harvester).

## Matched 72-member builds

On November 18, the same storage host built the same 72-member group twice
on one HDD. Each build used one remote RTX 4090 over 1 Gb Ethernet, eight
owner threads and an 8 GiB owner RAM budget. Both used destination scratch.

| Build | Elapsed, min | Sizing, s | Logical reads, GB | Logical writes, GB |
|---|---:|---:|---:|---:|
| `faf608e` | 48.75 | 471.48 | 194.1 | 193.3 |
| Contribution summary reuse and measured compute batches | 40.19 | 33.00 | 113.9 | 182.4 |

The updated build finished 17.6% sooner in this comparison. The owner reused
chunk summaries it had validated during receipt and received up to three
members per compute task. The baseline received one member per task. Both
builds completed 12 construction batches. Read and write totals are bytes
counted by the plotter, in decimal GB. Over the same intervals, Linux
block-device counters recorded 133.4 GB and 113.9 GB of reads on the test
volume, respectively. Both outputs were 71,156,950,278 bytes and had the
same SHA-256 digest.

## Two HDDs sharing one worker

Two independently seeded 72-member groups each had a dedicated HDD. Their
serial control builds took 39.38 and 38.66 minutes. Building both together
took 64.84 minutes, a 16.9% reduction from the 78.04-minute serial total.
Both schedules shared the same single-slot RTX 4090 and 1 Gb link. The
parallel job shared the same eight owner threads and 8 GiB across both drives.
The two HDD writers worked concurrently for 12.16 minutes. Each serial output
had the same SHA-256 digest as its parallel counterpart.

Across all 144 members in the parallel job, the worker spent 16.2 minutes
generating and encoding and 28.6 minutes sending. After the first output
frame of each task, the owner spent 30.7 minutes waiting for frames. It spent
7.7 minutes processing received frames, including validation and scratch
writes. The two endpoints' times overlap. The serial jobs received up to
three members in a compute task and the parallel job received up to two.

## Growing a published group

Two private copies of the same 72-member plot were grown on the same HDD.
The first copy was grown to 73, then to 74. For the second copy,
`grow --max-members 74` admitted both new members in one batch. Copying the
starting files took place outside the timings.

| Growth to 74 members | Rewrites | Elapsed, min | Logical reads, GB | Logical writes, GB |
|---|---:|---:|---:|---:|
| Two successive additions | 2 | 26.55 | 286.6 | 145.9 |
| Both additions together | 1 | 12.86 | 142.3 | 73.3 |

A fresh 74-member build took 40.28 minutes. All three 74-member outputs were
73,132,555,982 bytes and had the same SHA-256 digest.

## A 385-member group

With the same group identity and resource limits, the updated plotter built a
385-member file on another matching HDD. The file was 380,396,188,656 bytes
and took 238.14 minutes to publish. Construction took 37.11 seconds per
member, compared with 33.49 for the updated 72-member build. Final packing
took 3,444 seconds. The owner completed all final encoding locally.

On the same host, Chia's reference plot manager discovered both native
xchplot2 `.gplot` files during an offline refresh with test keys. It read
the correct member counts and reconstructed the group IDs from the memos.
Chia's solver and verifier validated a full proof from member index 71 in
the smaller file and index 382 in the larger file. This check used
`chia_rs` 0.53.0 and [chia-blockchain at `a156155`](https://github.com/Chia-Network/chia-blockchain/tree/a15615586432d30f9c50dd743d56931596287646).

The installed Gigahorse 2.7.4.giga37 `chia.bin plots check` scanned a
private plot list. It skipped the native xchplot2 `.gplot` filenames. With
the same file contents under `.plot2`, the checker reported “Not a plotfile”.
Under `.plot`, it reported “invalid plot header magic”. Both sizes reached
the same result before any proof lookup.

## Quality lookups on one HDD

The pos2-chip `ff89d3e` grouped reader replayed 256 distinct challenges on
the 72- and 385-member files on the same HDD. Both files used the same group
identity. Challenges came from public signage points captured at the site,
using the plot group ID and Chia's challenge derivation. Every challenge
triggered a quality lookup.
The fresh-reader measurement includes opening the file. The retained reader
was opened and warmed once before the timed lookups.

In the loaded runs, three other readers queried a separate 72-member file
on the same HDD using independently seeded challenges. The workload shared
four logical CPUs and a 4 GiB address-space limit. Each pass began with a
file-specific cache-eviction request. Linux controlled caching during the
pass.

| Reader | Competing readers | 72 members, p50 / p95 / p99 (ms) | 385 members, p50 / p95 / p99 (ms) |
|---|---:|---:|---:|
| Fresh | 0 | 94 / 105 / 110 | 278 / 296 / 304 |
| Fresh | 3 | 109 / 136 / 144 | 307 / 348 / 368 |
| Retained | 0 | 64 / 75 / 79 | 249 / 269 / 277 |
| Retained | 3 | 76 / 105 / 118 | 275 / 310 / 328 |

Percentiles use nearest rank. Under concurrent reads, the slowest observed
fresh lookup was 182 ms at 72 members and 418 ms at 385.

Chia's reference harvester reader at `a156155` also replayed all 256
challenges with its Python prover object retained. With the HDD to itself,
its p99 was 112 ms at 72 members and 302 ms at 385. With three competing
reference readers, p99 was 142 ms and 350 ms, respectively. These processes
shared four logical CPUs and each had a 1 GiB address-space limit. Both
implementations returned the same total qualities in every run at each size.

A separate planner calibration sampled 128 challenges at each size. For
10,000 members on each of 16 HDDs, automatic sizing selected 385 members
per full group. The model used a stateless reader, four harvester cores,
four lookup workers, the default HDD service estimates and an eight-second
response deadline.

| Members per full group | Files per HDD | Modeled work per signage point, s | Modeled response bound, s |
|---:|---:|---:|---:|
| 72 | 139 | 6.01 | 2.77 |
| 385 | 26 | 3.16 | 7.78 |

The 385-member layout reduced modeled recurring work by 47.5% and left
0.22 seconds of modeled response margin. The lookup table measures one
file at a time under the stated HDD load.
