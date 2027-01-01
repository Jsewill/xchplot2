# Choose RAM and scratch for assembly

Leave `--construction auto` in effect to use the RAM and storage available to the plotting host. Use the Resources view to see the selected method and scratch directories.

| Observation | Where to look |
|---|---|
| No temporary drive was specified | Open **Resources** in the dashboard to see whether the group fits in RAM and which disks can serve as scratch. |
| Too little RAM for in-memory assembly | Supply `--temp-dir DIR` on a filesystem with room. Repeat it for independent scratch disks. |
| A plotter reports a GPU tier failure | Check whether the job stopped and which files it published. [GPU memory and interrupted jobs](troubleshooting.md#gpu-memory-and-completed-files) |

[Assembly choices](#compare-assembly-methods) · [Scratch drives](#offer-scratch-drives) · [Checkpoints](#recover-from-a-checkpoint)

## Select a construction method

`-M`/`--max-host-ram SIZE` bounds modeled construction, producer, transport and
codec buffers across the job. When omitted, planning and plotting use the
available host RAM. On Linux, xchplot2 respects cgroup limits and the remaining
room under both the process's virtual address space (`ulimit -v`) and data
segment (`ulimit -d`) limits. Clean, inactive file cache that can be reclaimed
inside those limits counts toward available RAM. Dirty pages and pages
awaiting writeback stay charged. On
Windows the budget includes available commit and the memory limits of the
process and its immediate job object. xchplot2 carries those limits into
the workers it launches. If another application starts xchplot2 inside
nested jobs, set an explicit cap for any lower outer limit that Windows
hides from the process. Small groups allocate only the buffers they need.
Set an explicit cap to leave more memory for other applications. The operating
system, libraries and file cache are outside that buffer model.

`-j`/`--workers N` sets the shared plotting CPU budget for grouped construction.
Native CPU generation, GPU host merges and chunk compression draw from the same budget. Zero or
omission uses the available logical CPU count. Separate plotting processes each
have their own construction budget.

### Compare assembly methods

Automatic construction chooses among incremental rewriting, staging,
merging and external contributions according to available RAM and scratch.
`--construction auto` is the default. When RAM and scratch both fit, the
owner compares feasible grants at the same RAM cap using available evidence
through publication. The forecast accounts for occupied scratch disks,
pending receipts, codec workers and the final writer. It includes later groups
on each destination, when its current writer can release scratch, and which
destinations share physical disks. Shared storage bandwidth comes from
concurrent observations across the drives involved. Missing observations
can still give a lower bound. When both modes fit and the current schedule
has gaps, automatic selection can use repeated comparable whole fills with
the same worker allocation. Plot activity shows the reason for an
admission and the resources it holds. Use `--construction incremental`,
`staged`, `merged` or `external` to select a specific method.
A fresh `--construction external` job needs disk-backed scratch. Use
`--temp-dir PATH` or allow destination scratch. Both `plan` and
`fill --plan-only` check whether the first member on each destination
can get scratch under the current space and write limits. This check
reserves no disk space. If the preview runs out of scratch, check
`--temp-capacity-bytes` or add another scratch disk. To let xchplot2 choose between RAM
and available scratch, keep `--construction auto`. Set `--max-host-ram`
to limit plotting memory.

On filesystems without native preallocation, incremental growth and external
construction reserve new space with sequential writes. These writes use storage
bandwidth and respond to cancellation between blocks. On a network mount the
storage server controls how much space is available for later writes.
If a forced merge cannot reserve its workspace, use
`--construction incremental`.
`--batch-members N` bounds construction batches independently of the
final file membership. `--member-storage compact|raw` selects retained
fragments; compact is the default.

For a local CPU job with one writer and identified storage, automatic mode
can reuse recent observations from completed groups in the user's private
cache. It checks the boot, build, physical devices, CPU allocation, memory
cap and workload before using a previous observation. The cache expires
after 24 hours. Direct measurements from the current run take precedence.
On Windows the owner checks the device GUID of every disk behind the
volume. Replacing a disk starts a new comparison. A process running in a
Windows job object uses measurements from its current run.
Protected migration uses current resource observations. Shared plotting
also measures delivery from its workers. See [Shared compute](compute.md#start-the-pool-and-join-a-worker).

When automatic construction admits a fresh group in one incremental batch,
the members stay in RAM and the plotter writes the final file directly to the
destination. With pooled compute, the plotting host can hash completed compact
members in order while other members arrive. The hash cache uses the same RAM
grant as the batch.

### Offer scratch drives

Repeat `-t`/`--temp-dir DIR` to offer scratch on additional filesystems, or use
`--temp-dirs /scratch-a /scratch-b`. End a multi-directory list with another
option or `--`; destinations after `--` are positional arguments.
If a saved scratch drive goes offline, automatic construction can start fresh
groups in-file. It keeps the saved scratch policy for when the drive returns.

**If a scratch drive returns under a new path**, point a saved `fill` job at
the original directory. Include every scratch directory used by the unfinished
group. For example, if the disk now mounts at `/mnt/new`, run

```sh
xchplot2 fill /mnt/farm --resume --temp-dir /mnt/new/scratch
```

Use `--update` in place of `--resume` to save that selection for future groups.
Keep the private files in place. Recovery checks the identities of the original
directories and files. A copy or an empty replacement disk cannot resume that
checkpoint. You can select other scratch disks for fresh groups.

By default, new jobs can use disk-backed destinations for temporary files.
A RAM-backed directory can receive plots. To use external construction there,
supply a separate disk-backed directory with `--temp-dir`.
With `--temp-dir` or `--temp-dirs`, only the supplied directories are offered
by default. `--destination-temp off|on|ssd|hdd` controls whether destinations
can also provide scratch. `off` excludes them, `on` permits eligible
destinations, and the media filters require known, uniformly matching drives.
Explicit scratch directories remain available
regardless of that policy. `--temp-capacity-bytes SIZE` caps scratch per
filesystem. An ordinary saved plan or job restores its destination media
policy, explicit scratch directory identities and cap when those options are
omitted. Supplying `--temp-dir` or `--destination-temp` selects the scratch
roots for that run. An omitted cap keeps the saved limit. To change the saved
selection, use `fill --update` with the coordinator stopped, or review the
change with `plan --save-plan`. Older jobs that recorded only a possible
scratch obligation require an explicit selection for fresh scratch. Existing
construction checkpoints reopen the scratch directories that hold their data,
including directories selected for just the interrupted run. New work uses
the saved scratch policy unless you supply a new selection.
To finish an interrupted `fill` without offering scratch to new groups,
use `--destination-temp off` and omit `--temp-dir`. The scratch cap still
applies to the interrupted group. Keep its drive connected until it finishes.

When you request external construction for a new job, `plan` and `fill` check
that the scratch directories exist and that any destination used for scratch
matches the selected media policy.

### Overlap scratch reads and output writes

With I/O overlap enabled, external construction can use several independent
HDDs for one plot. The planner leaves drives available for other simultaneous
destinations and divides scratch work by the bandwidth each disk can supply.
It starts unmeasured drives with an equal share and updates placement as bulk
transfers finish. On Linux it compares the plotter's submitted reads and writes
with block-device counters to estimate bandwidth used by other processes.
It also measures simultaneous transfers to account for shared storage paths.

The plotter reads ahead and flushes extents on separate spindles concurrently.
During final packing it retries reads deferred by a busy disk before the
current reader buffer runs out. The RAM grant bounds the read cache and the
number of outstanding transfers. A single scratch HDD can also read ahead
while an independent HDD writes the plot. Packing enables this when the
cache can hold the queue and at least 2 MiB per retained run. On striped
HDD scratch, the planner can retain additional runs when the cache provides
16 MiB per reader after reserving space for disk queues. This can eliminate
an intermediate scratch read and rewrite.
Partitions and alternate paths to one drive share its bandwidth. Resuming a
plot uses the scratch locations and capacities saved in its checkpoint.

If scratch and output share one SSD, xchplot2 can write a completed window
while it reads and packs the next. Both operations share the drive's
bandwidth. This requires a known, non-zoned drive and no active I/O limit.
When the read cache can hold the queue and at least 2 MiB per run, the
plotter also reads ahead on that drive. A shared HDD keeps reads and writes
in order to avoid extra seeks. Use `--io-overlap off` to disable overlap.

The packer writes adjacent chunks together and adds their lengths to the
group index in batches. On Linux, an independent output HDD can start
writing complete pages while the plotter prepares the next chunks. Each
packing checkpoint synchronizes the output and index before releasing
consumed scratch. With `--cache-release on`, xchplot2 also asks Linux to
drop completed output pages from the cache after the checkpoint is durable.

When scratch and output share one SSD, xchplot2 can leave the start of the
first scratch batch in the Linux cache for packing. Linux can reclaim those
pages at any time. To request immediate release after each scratch write
is durable, pass `--cache-release on` explicitly. Use `--cache-release off`
to skip early cache release during construction.

### Budget worker results in flight

Before receiving compressed contributions from a compute worker, the
plotting host uses the fragment count, the range of the deltas and the fixed
compression table to bound the scratch it reserves. The same bound applies
to the contribution produced from packed input.
The host validates chunks as they arrive. With I/O overlap and spare CPU
workers it can check a window of independent chunks in parallel within
the codec RAM budget. A capacity probe checks chunks in order so it can
stop receiving as soon as the next member cannot fit.
When the current summary is in RAM, a chunk can extend it as soon as the
same chunk from each preceding member has arrived. Concurrent workers
can therefore contribute to the summary while both are still sending.
Conservative sizing skips the summarized prefix of each stream and reads
the remaining packets from scratch. When a fresh group can go straight to
packing, the plotter can also bound the finished file from the validated
symbol counts and largest packets in each stream. This lets members arrive
out of order without a sizing reread when the bound fits. A retried stream
can require rebuilding the summary. Tight capacity triggers exact sizing
against the saved runs.
During exact sizing, merged construction keeps a running total of index bits,
saving one 64-bit length per chunk.
With compute sharing disabled (`--compute off`), external construction can
stream local GPU output to scratch when a complete member cannot fit in RAM.
The producer and codec workspaces must still fit, and scratch must hold both
incoming data and contributions.
When a sealed scratch batch reaches a fixed group size and its runs fit the
packer's reader budget, the host commits them directly in the packing
checkpoint. This saves one summary write and one checkpoint per such group.
Recovery resumes packing from those runs. If the checkpoint was interrupted
before it committed, recovery starts from the previously committed members.
When the final member count is fixed and the last batch fits in RAM, external
construction packs it directly with the saved contributions, avoiding its
temporary write and read. An interruption
during packing regenerates that batch and checks it against the checkpoint
before continuing. Recovery must have enough RAM for the saved batch. These
checkpoints require a build that supports resident final batches; completed
plots retain the ordinary v2 format.

Writers sharing a physical drive serialize their I/O. Independent drives can
progress together within the shared RAM and CPU limits. With I/O overlap
enabled, scratch HDDs can flush their portions of a checkpoint summary in
parallel. The plotter waits for all portions before committing the checkpoint.
External jobs on independent output HDDs can also share a codec worker.
Before timing data are available, automatic construction tries to keep a
complete fresh HDD group in RAM when the batch limit permits. It sizes the
initial set of destinations using available generator slots and allows
another group to receive members while an independent HDD is writing.
If the complete group needs scratch, it recalculates the receiver count
for encoded input before dividing the scratch HDDs among writers. One GPU
can supply several destinations through independent member requests.
Once an external group has sealed its scratch runs and released its staging
memory, the pooled planner charges its remaining packing workspace. It can
admit another receiver if that workspace and the new job fit together.
With measured generation and storage costs it chooses the concurrency with
the shortest projected completion time.

### Rotate scratch and destination roles

The farm plan assigns final output to each destination. During `fill`, a
queued output on its own HDD filesystem can lend its available space to
active groups under the temporary-space policy. External construction
stripes runs across eligible scratch HDDs using the available
bandwidth. Among equally fast disks it prefers a free HDD with room for the
grant, so a queued destination can start writing sooner.
If a slow pool transfer is holding a destination as scratch and an idle GPU
has no independent destination ready, it can start the next group on other
scratch disks. The owner reserves space for both groups and serializes writes
to the shared spindle.
When writers are running together, it keeps a queued destination
free if the remaining scratch drives have enough space for the grant and
bandwidth to feed the writer. If the only next destination would become
part of the scratch stripe, the planner can substitute an unreserved HDD
with sufficient capacity and bandwidth, including one that has finished
its own group. When one group replaces another, the planner
includes the drives already in use when dividing scratch bandwidth. This
leaves bandwidth for the following writer when enough space is available.
If the packer's RAM requirements reduce how many groups can run
together, the planner can give their freed scratch bandwidth to the groups
that fit. With shared compute, groups can receive compressed contributions
directly to scratch while other groups pack. The planner budgets the live
receivers and packers together and checks that one ordinary member can be
regenerated after the receivers drain. An ordinary retry can also wait for
a running final HDD pack to publish and release its workspace. Incoming
chunks can use idle threads from the shared codec pool within the
destination's validation memory budget.

When several groups are planned for the same output HDD, the next group
can receive sealed GPU contributions while the current group packs. The
planner uses measured transfer and packing times and reserves independent
scratch bandwidth and RAM for both groups. The next group starts writing
the destination after its predecessor publishes. Limited space, a busy
scratch path or an unmeasured route can keep the two groups sequential.
With RAM construction, an idle pool worker can instead send the next
group's packed members while the output HDD writes its current file. The
owner first offers work to ready destinations, then checks the next file's
grant, available RAM, measured delivery time and remaining write time.
It updates the write estimate after the first durable checkpoint, which
accounts for drives that acknowledge buffered writes quickly and take
longer to flush them. With spare CPU and RAM, the owner can also hash
the next file's members during that write. If another task needs the CPU,
the writer can resume hashing at the first unfinished member after verifying
the identities of the completed prefix.
If that worker leaves or its grant expires, the current file can still
publish. The owner requests the missing work through normal admission
afterward, preserving the next file's identity.

After the scratch is released, the same disk can take its turn
writing a final plot. The planner rechecks free space above `--leave-free`
at that handoff. Saved scratch grants and the farming limits still apply.

`--io-overlap on|off`,
`--generation-overlap auto|on|off`, and `--cache-release on|off` control overlap
and clean-cache release. `--window-bytes SIZE` sets the I/O window size.

For a compact group built in RAM, automatic GPU overlap can compact one member
on the CPU while the pooled GPU generates the next. When a second GPU output
buffer would exceed the device budget, the plotter can use a pinned host
buffer for local batches of two or more members. At k=28 this needs 2,016 MiB
of additional host memory over tiled transfers. The plotter checks the batch
budget and live headroom before allocating it. Tight memory, an unavailable
pinned allocation or protected farming resources keep the tiled path when
the device output buffer is unavailable.

Intermediate scratch batches already have their own checkpoints. The plotter
can skip hashing those members and still record a recovery digest for the
last batch it packs directly from RAM. For large transfers of packed GPU
data, spare CPU workers can copy different parts of a tile in parallel
within the existing `--workers` budget.

With tiled transfers, xchplot2 can hash a completed member for recovery
while the GPU generates the next one. At the end of a k28 batch, automatic
overlap can use spare CPU workers to hash and compact incoming data together.
This can transfer more bytes from the GPU but avoids unpacking a whole
member again. The workers count toward `--workers`.

When a full group fits in RAM, the GPU can start the next group while the
writer finishes the current one. For a capacity fill, the next group must
already have a space allocation. If there is too little memory for both,
the next group waits. Use `--generation-overlap off` to run these steps
in sequence.

### Recover from a checkpoint

`--checkpoint-bytes auto` is the default. Ordinary construction measures
the time per durable byte and the time spent flushing each interval. During
the first group it can try a target up to 4 GiB when that target predicts
a shorter time to finish within available filesystem headroom. It returns
to the previous interval if completed trials show a slowdown.
Later fresh groups can reuse results from the same drive and construction
settings in that run. `--checkpoint-bytes SIZE` fixes the interval.
Longer intervals can require more work to be repeated after interruption.

Construction checkpoints are private. New records require a compatible format,
algorithm and native representation; legacy records require their original build. Retain the
in-progress `.partial` file, plan and any owned scratch/checkpoint directory together;
do not move or edit them during recovery. The completed output name appears only
after finalization. Press Ctrl-C and wait for the command to exit, then repeat the
owning command with `--resume` (`grow` resumes implicitly). Completed output
paths appear on stdout after publication or a successful resume audit.

External construction checks the file identities of its partial plot, checkpoint
and scratch files. On Linux, the running writer pins FUSE lookup identities
when the kernel provides inotify. SSHFS may otherwise assign a new inode when
its lookup cache expires. Mounting SSHFS with `-o noforget` keeps its lookup
IDs for the lifetime of that mount, including between an interruption and a
resume. A remount can change file and device IDs. If the checkpoint reports
an identity mismatch, preserve these files. Resume requires a filesystem view
that still reports their original identities. Run the resume command from the original
working directory if the manifest uses relative output paths. For a `plot` or
`batch` job, you can regenerate
the affected group by copying its row to a new private manifest. Set its output
directory to the absolute path of a new empty directory, keep the other fields,
and run `xchplot2 batch NEW.tsv` with your plotting options.

A running `fill` can reload its job when a drive returns or its policy
changes. It reports an unchanged group once per invocation. If the drive
returns at a different mount path, it reports the group's new path.
`--json` replaces human output with the plan or construction metrics;
`--quiet` suppresses informational stderr and `--verbose` adds construction
details and final metrics. `--progress` reports assembled members separately
from published files, and shows active generation, assembly, merging, packing
and finalization phases with elapsed time and read/write totals. Output-file
counts do not imply separate physical drives. `--no-progress` disables these
updates; the terminal defaults match `plot`.

For fills with several destinations, `controller_wait_seconds.destination_lanes`
reports time spent at the simultaneous destination limit. Engine RAM,
producer RAM and storage leases have separate counters. Several destinations
can wait on different resources during the same interval. The JSON fields
`controller_wait_seconds.consumer` and `storage_queue_wait_seconds` both
measure time the controller spends waiting for outstanding work, including
GPU deliveries, owner processing and disk writes.

[Command reference](../REFERENCE.md)
