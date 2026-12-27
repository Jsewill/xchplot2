# Choose group sizes and collections

Choose how many members to put in each file and how to number files across your drives. Both choices affect how much work the harvester must finish when a group passes the farming filter.

| Setting | Default for a new `plan` or `fill` | When to change it |
|---|---|---|
| `--group-members` | `auto` sizes files using the destination and the harvester | Supply a maximum when your harvester or drive needs a specific group size. |
| `--collection` | New k28 jobs count up from 0 on each drive | Choose a different starting number. |
| `--farming-objective` | `auto` on new k28 jobs | [Choose a policy](#choose-a-farming-policy) for longer HDD idle periods, faster lookups or less reader work. |
| `--max-groups` | Capacity and farming limits determine the file count | Set a maximum number of files **per directory**. |

[Select destinations](fill.md#select-destinations) · [How plot groups and collections fit together](plot-groups.md) · [Check a file’s collection](plot.md#plot-indices-and-collections)

[Collection numbering](#start-a-collection-sequence-on-each-drive) · [Harvester profile](#use-a-profile-from-your-harvester) · [Measure lookups](#measure-lookups-on-the-harvester)

## Size groups for your harvester

For a new k28 farm, start with `xchplot2 plan /mnt/farm --verbose` to see
how many groups fit and how long the harvester could take to read them.
This preview is optional. `fill` and `fill --replot` do the planning for you.

For a new k28 fill, the planner first tries to keep each drive to **one
group lookup per signage point**. Files on that drive share a group ID
and use different collection indices. [Why both matter](plot-groups.md#what-the-harvester-looks-up)

Without measurements, HDDs and unknown drives target 72 members per file
and prefer 71–73. The planner can choose larger groups to fit the available
indices. SSDs and NVMe drives use their own read models. A short final
group or a tight replot opening can call for fewer members.

If the layout still needs more files, the planner can try additional group
IDs. It checks the resulting peak against the harvester’s memory, timing
and throughput limits. To require at most one lookup, add
`--farming-max-eligible-groups 1`. A strict limit can leave space unused
or make a fixed group size infeasible. Saved jobs and supplied profiles
keep their limits.

**If the plan leaves space unused**, run `xchplot2 plan /mnt/farm --compare`
before starting a new fill. A larger layout can fit the disks but take too
long to read. If the planner found such a layout, it shows the limit it
missed. Even at `--max-groups`, a wider group can sometimes fit more
members in the same file. If different harvester settings pass the same
lookup test, the comparison shows which flags to try.

Check what the harvester can spare while farming. Preview its actual limits
with `--farming-cores`, `--farming-lookup-workers` and `--farming-memory-bytes`
or [import a profile](#use-a-profile-from-your-harvester). The example
tests lookups only. It does not change your settings or reserve space.

If the lookup limit leaves space unused on a large HDD, compare
`xchplot2 plan DIR -s 2 --verbose` and `xchplot2 plan DIR -s 3 --verbose`
before starting a new job. Check the member count and response estimate
for the whole harvester. A higher strength can allow more distinct
collections when the filter is narrow, at the cost of
[more plotting work](plot-groups.md#reduce-hdd-activity). The planner
keeps your chosen strength.

For a quick estimate, `xchplot2 plan /mnt/farm --compare` shows what one
more strength level could do for quiet HDD windows with the same files.
It assumes one additional filter bit up to the planner’s 13-bit cap.
Changing strength leaves explicit filter widths unchanged. A calibrated
profile needs reader samples at the new strength.

To tune the size for your harvester, measure plots at two or more different
group sizes. HDDs and unidentified drives then use the sampled range.
Solid-state drives compare widths against the modeled
farming limits and objective, including widths outside the sample. The preview
shows when it extrapolates. Even a sample at a single size can inform lookup
costs. A saved job keeps its recorded layout when you resume it.
Use the same or a newer xchplot2 build to run a newly saved plan.

The plotting machine's RAM, GPU speed and temporary disks determine how to construct that layout.
The planner models the harvester using the destination's physical-resource topology and the CPU
and cache capacities in the declared farming profile. The default preview
reports the profile's source, CPU and memory allowances and initial file counts.
`--verbose` adds response estimates, assumptions, detected configuration,
identity families, resource sharing and workload estimates.
For measured construction and lookup costs at 71, 72 and 73 members, see
[grouped plots on HDDs](measurements/farm-storage.md#grouped-plots-on-hdds).

File sizes are estimates. A small difference in compressed size can decide
whether one more whole member fits. Filling
checks actual storage use before admitting more work. Temporary construction
and recovery space is a separate allowance, so it can limit filling even when
the final files would fit.

### Choose a farming policy

Start with `auto`. If you choose another policy, use it on the preview and
the new fill, or run the saved plan. Resuming a job keeps its reviewed
settings, even with `--harvester local`. These options never change the
power settings on a drive.

For an ordinary fill already in progress, [review a policy change](manage-a-fill.md#change-a-saved-plan)
against a destination directory. Existing plots keep their assignments.
For a replot, `--replot-objective` controls the order of replacement.
`--farming-objective` controls how the new plots will be read once farmed.

| If you want to… | Use | What changes |
|---|---|---|
| Balance group size and lookup load | `auto` | Favors fewer simultaneous lookups and tries to keep half the HDD lookup budget free. Longer idle periods break ties. |
| Give HDDs longer opportunities to sleep | `idle` | Allows larger groups up to the full lookup budget. Check the wake time first. |
| Finish the busiest lookup quickly | `latency` | Favors a shorter response bound. More files can mean more frequent reads. |
| Reduce CPU and disk work | `energy` | Favors less active reader time per signage point. |

For example, compare a drive that enters standby after 15 minutes and
needs 1.5 seconds to finish waking with one you keep spinning.

```sh
xchplot2 plan /mnt/farm --farming-objective idle --farming-standby-seconds 900 --farming-wake-ms 1500 --verbose
xchplot2 plan /mnt/farm --farming-objective latency --farming-standby-seconds 0 --verbose
```

Set `--farming-wake-ms` to the delay **remaining when the lookup starts**.
If your harvester doesn't wake drives in advance, include the whole spin-up
time. The default assumes the drive is ready. If spin-up alone exceeds
the deadline, changing the collection number won't help. Keep the drive
awake or verify that the harvester wakes it early enough. Use a zero
timer and zero delay to skip standby planning on a busy disk.

Read **Farming policy** for the estimated share of quiet windows now and
at the forecast filter. The standby percentage accounts for the idle timer.
Check the projected starts per day and the response bound before choosing a
layout. Other readers, drive firmware and the harvester can change both
sleep time and wake frequency. [How the estimates work](plot-groups.md#reduce-hdd-activity)

For example, these are **model estimates** for a single 20 TB HDD at
strength 2 with an eight-bit filter at both horizons, a cold reader and
no wake delay. The same disk on a busy harvester can need smaller groups.

| Policy | Files | Largest group | Quiet windows | Lookup bound |
|---|---:|---:|---:|---:|
| `auto` | 256 | 80 members | 0% | 0.72 s |
| `idle` | 16 | 1,265 members | 93.75% | 5.47 s |
| `latency` | 253 | 80 members | 0% | 0.72 s |
| `energy` | 11 | 1,840 members | 93.75% | 7.77 s |

All four layouts need at most one group lookup on this drive at a signage
point. Only some give the drive entire windows with no lookups. Setting
`--group-members 72` here would take 282 files and two group IDs. Both
could pass together, with a combined lookup bound of 0.89 s. At 128
members per file the same model gives 159 files and 37.5% quiet windows.

### Start a collection sequence on each drive

Since 0.15.1, in a new `plan` or `fill`, `--collection N` starts at N on each drive.
In 0.15.0, supplying that option fixed every file at N. A saved job keeps its
recorded assignments when resumed.

To request collections `m001` through `m050` on **each physical HDD**, use one
destination directory per drive. If the drives are mounted under `/mnt/farm`,
you can preview their layout before plotting.

```bash
xchplot2 plan --discover-drives /mnt/farm --collection 1 --max-groups 50 --json
```

Check the destinations and their projected file counts. This preview reports
`consecutive` for `collection_order` and 1 for `collection_start`. Each
drive advances once per file. Space and farming limits can stop it before
50 files. If your plots go in subdirectories inside the mounts, supply their
exact paths. [Select mounts or explicit directories](fill.md#select-mounts-or-explicit-directories)

To see the first collection numbers for each folder in a new plan, omit
`--json`. In the TUI, open **Resources** and press **Enter** on a folder.

Destinations with the same `resource` share one sequence. With two directories
on one HDD, the first files in one are `m001` and `m003`, and in the other
they are `m002` and `m004`. `--max-groups 50` allows up to 50 files **in
each directory**. Each independent HDD gets its own group-ID family and can
use `m001` through `m050`.

To begin at `m007`, use `--collection 7`. Numbering wraps from `m255` to
`m000`. New k28 jobs count up from `m000` by default. Saved jobs keep their
original order. Smaller test sizes retain the original automatic ordering.
For strength 3 and up to 128 members per file, add `-s 3 --group-members 128`.
Use your chosen settings for both the preview and the fill.

Start the fill with your public plotting keys. [Find your farmer key and pool address](../README.md#quick-start)

```bash
xchplot2 fill --discover-drives /mnt/farm --collection 1 --max-groups 50 \
  -f FARMER_KEY -c POOL_ADDRESS
```

All members of a file share its collection. Standalone `plot` uses one chosen
collection for every file in the command. [Check a published file’s collection](plot.md#plot-indices-and-collections)

### Use a profile from your harvester

<a name="use-the-intended-harvesters-profile"></a>

When plotting on the intended harvester, use `--harvester local`. If a
different machine will farm the plots, export the profile on that harvester.

```bash
xchplot2 plan --harvester local --save-profile harvester.json
```

Copy `harvester.json` to the plotting machine. On that machine, preview
the layout using the exported limits and your actual destination.

```bash
xchplot2 plan /disk-a/plots --harvester harvester.json --save-plan farm.plan
```

After checking the plan, [start the fill with your plotting keys](fill.md#save-a-plan-and-run-it-later).

`--save-profile` refuses to overwrite an existing file and needs no destination.
It also works alongside an ordinary destination preview, including explicit
farming overrides in the reusable export. A saved plan already contains its harvester profile; execution
does not need the profile file again. A file literally named `local` can be
selected as `--harvester ./local`.

For repeated use, set the harvester in the existing
[configuration file](configuration.md#choose-a-configuration-file), so normal plan and
fill commands need no selection flag:

```toml
[plan]
harvester = "/path/to/harvester.json"

[fill]
harvester = "/path/to/harvester.json"
```

Use `harvester = "local"` on the intended harvester. Command-line
`--harvester` overrides the saved selection. Without a selection, the planner
uses its declared defaults and reports them as assumptions.

Detection observes the CPUs and RAM available to this process, reads
the local Chia configuration, and attempts read-only authenticated harvester
RPCs through the installed `chia` executable. It starts no Chia services.
You can override the Chia data directory with `--chia-root DIR` and the
installed CLI with `--chia-executable FILE`. With both omitted, the root
follows `CHIA_ROOT`, then `~/.chia/mainnet`, and xchplot2 looks for the CLI
on `PATH` and in the usual installation locations. RPC detection is limited to a
configured loopback endpoint; missing tools, unsupported configuration or an
offline service are reported as unavailable, not as an empty farm.

The public [Chia development implementation](https://github.com/Chia-Network/chia-blockchain/tree/f94da8ed38485c7c1cb5f9a3d252d26f68ad6efb/chia/harvester)
uses the configured harvester lookup thread pool for v2 partial proofs.
Detection can use that observed concurrency. It does not establish finalized
PoS2 CPU, memory or cache defaults. Available hardware is not measured spare
capacity: CPU/memory budgets and service costs remain declared assumptions.
Explicit `--farming-*` options override imported or detected inputs for a new
job; for example, lower `--farming-cores` and `--farming-memory-bytes` to leave
resources for other services. Saved jobs keep the resolved profile and its
provenance on resume.

The JSON report's `farming_profile` can be imported either on its own or inside
the full report. It carries harvester inputs, hostname, observation time and
loaded-plot counts. Destination assignments and plot keys stay with the job.
Each loaded PoS2 group contributes one file to
`inventory_v2_files` and its reported group size to `inventory_v2_members`.
Loaded PoS1 files appear in `inventory_v1_files`. Snapshots do not establish
refresh completion or the cost of unmanaged plots. The assessment covers this
job only, even when other plots were detected. Reserve an allowance for outside
work and qualify the intended reader before relying on the estimate.

### Measure lookups on the harvester

To tune group sizes, run calibration on the intended reader machine with two
ordinary plots that have different member counts. Both must have the same k and
strength. Save the reader measurements with the profile.

```bash
xchplot2 plan --calibrate /plots/smaller.gplot /plots/larger.gplot --calibration-samples 16 \
  --save-profile reader-profile.json --json
xchplot2 plan /new/plots --harvester reader-profile.json --save-plan farm.plan
```

Calibration reads the supplied files without changing them. It reports fresh
and retained-reader quality lookups, foreground reader CPU time, and separate
read-only storage observations. Each file reports p50, p95, p99 and maximum
wall time for opening a reader and looking up its first challenge, and for a
different challenge on the retained reader. Percentiles use nearest rank across
the requested samples. The repeated-challenge timing remains available under
`retained_lookup`. The report also gives the smallest and largest sampled
membership. The operating system controls which file pages stay in cache between
reader lookups.
Calibration does not solve full proofs or measure spare harvester capacity.

To measure storage, supply existing plots on the filesystems you intend to
farm. With at least eight samples and a sufficiently large file, calibration
also tries read-only, unbuffered 4 KiB and 1 MiB reads with one, two and four
concurrent readers. A higher concurrency must improve both read sizes in both
passes. The profile applies its safety margin to access time and bandwidth.
The planner uses these measurements when the host, filesystem and underlying
storage match. Other destinations and filesystems without direct reads keep
their storage model. Linux can reuse measurements after a reboot when it can
identify the filesystem and its backing devices persistently. Otherwise,
recalibrate after a reboot to use measured costs in new plans. A saved plan
retains the rates used to create it.

The per-member CPU estimate uses the higher measured CPU time from the repeated
and distinct challenges on the retained reader. Calibration can raise the
existing CPU estimates using the sampled maxima and margin. The resulting
estimates are editable and apply to the sampled conditions.
The saved profile records the sampled k, strength, reader, method and margin,
with its own calibration hostname/time. An imported baseline's configuration,
inventory and hardware snapshot keep their original hostname/time. Planning
rejects a calibrated profile for a different k, strength or reader; test-size
profiles require matching explicit test-size options rather than default k28.

Supply at most 64 plots with the same k and strength. Samples default to 16 per
plot and are capped at 1024. `--calibration-timeout-ms` defaults to 30000 and
`--calibration-memory-bytes` to `512M`, per reader worker. The worker cap is
admitted alongside the parent's buffers under `--max-host-ram`; its platform
limit covers address space on Linux or committed process memory on Windows,
and does not promise an equal RSS or filesystem-cache limit. Use `--json` or
`--save-profile FILE`; saving refuses an existing file. Harvester imports and
explicit farming inputs can supply the baseline. Calibration samples only the
supplied plots.

### Farming limits and default estimates

Defaults are deliberately independent of the plotting host:

| Farming input | Default | Override |
| --- | --- | --- |
| Members per file on a new k28 farm | Automatic, subject to harvester and storage limits | `--group-members auto\|N` |
| Farming policy | `auto` for new k28 jobs. An imported profile can supply its own policy. | `--farming-objective auto\|idle\|latency\|energy` |
| Assumed HDD standby timer | 900 seconds | `--farming-standby-seconds N` (0 disables) |
| Remaining HDD wake time | 0 ms | `--farming-wake-ms N` |
| Eligible groups per physical storage resource | New k28 jobs try one first. Set a number for a hard limit. | `--farming-max-eligible-groups N` |
| Relative CPU and I/O work weights | 1 and 1 | `--farming-cpu-work-weight N`, `--farming-io-work-weight N` |
| Concurrent CPU work | 4 cores | `--farming-cores N` |
| Synchronous lookups | 4 workers | `--farming-lookup-workers N` |
| Reader working memory | 512 MiB | `--farming-memory-bytes N` |
| Harvester index | `stateless`, no cache | `--farming-reader stateless\|cached\|sparse`, `--farming-index-cache-bytes N` |
| Per-member CPU time | 4 ms for decoding, chaining and reader work | `--farming-chain-us-per-member N` |
| Index/open CPU allowance | 50 ns per expanded entry | `--farming-index-ns-per-entry N` |
| Hard modeled quality-response deadline | 8 seconds | `--farming-deadline-ms N` |
| Filter horizon | New k28 jobs use a recent synced Chia node when available. Otherwise the model uses base bits 9 and 8, adjusted for strength and capped at 13. | `--farming-filter-bits N` and `--farming-future-filter-bits N` set effective bits directly. |

The response deadline is an operational latency limit, not a consensus deadline.
The live forecast covers the current filter and its next scheduled reduction.
The plan keeps that snapshot on resume. An offline estimate can understate
the load on testnet11. Check the filter widths with `plan DIR --verbose`.
If you know the widths for your network and strength, pass both overrides.
The default cadence is 75/8 seconds. The default CPU
coefficients are assumed service envelopes, not measurements of the user's
harvester. Deadline admission is conditional on those envelopes covering the
reader and storage's actual service costs.

### Match the estimate to your harvester

Leave `--farming-reader` at `stateless` if you're unsure. This setting changes
the plan's estimates. It doesn't configure your harvester or change plot files.

| Reader | What the planner assumes |
| --- | --- |
| `stateless` | The harvester reads and decodes the index on every lookup. |
| `cached` | It retains the full index (32 MiB per k28 file). Set `--farming-index-cache-bytes` to its cache budget. |
| `sparse` | It retains checkpoints (16,400 bytes per k28 file) and reads up to four small sections of the index per challenge. |

Use `sparse` only if your harvester implements a reader like
[Chia's proposed sparse index](https://github.com/Chia-Network/pos2-chip/pull/132).
It trades extra reads for lower memory use. On a hard drive, seek time can
still limit performance. With `sparse`, a zero or omitted cache budget reserves
room for all checkpoints within the reader memory limit. The Farm view and
plan summary show the total for the planned files. If the planner reserves
extra files for growth, the lookup estimate includes their checkpoints too.
In `plan --json`, compare `reader_checkpoint_bytes` for the planned files
with `reader_assessed_checkpoint_bytes` for the lookup estimate.

If the cache can't hold every file's index or checkpoints, the estimate
includes a full index read per lookup. The memory estimate always covers
concurrent index loading at startup. The planner allows up to eight compressed
bytes per entry for these reads and uses expected sizes separately for capacity.
Reader calibration samples the bundled reference reader. It can't confirm
which cache your external harvester uses.

### Model HDDs, SSDs and NVMe

The initial HDD model uses a 10 ms access cost, 250 MB/s transfers and one
active read. The NVMe model assumes 1 ms, 1,000 MB/s and up to four active
reads when every underlying drive is identified as NVMe. Other detected SSDs
start at 0.2 ms, 500 MB/s and up to four active reads. Unknown devices
use 20 ms, 125 MB/s and one active read, with shared resources serialized
conservatively. These are model inputs, not storage benchmarks. Shared transfer
bandwidth, synchronous lookup workers and harvester CPU capacity constrain the
modeled job. Per-file member processing remains serial.

Where the host exposes the topology, the planner recognizes stripes, mirrors
and parity arrays, and accounts for shared PCIe, SAS, USB and network links.
Separate mounts can compete for the same link. A compute worker sending data
over the same network interface as a NAS also consumes that interface's
bandwidth in the corresponding direction. `xchplot2 plan --json`
shows the detected paths and any reported link ceilings. A mixed array can
use reader measurements taken on that volume. If part of a storage stack is
hidden, the planner keeps a conservative estimate for the unresolved part.

Larger files reduce repeated index work and disk accesses, but processing more
members serially makes each lookup longer. Smaller files shorten individual
lookups while increasing the repeated work. The planner compares balanced
layouts and layouts with a fixed group size and a final remainder within the
declared storage, CPU, worker and memory limits. On a fresh automatic plan,
`group_sizing.layout_search` in the JSON report tells you whether it checked
or ruled out every combination of its candidate layouts. A bounded search
can leave a better combination unexplored. For very large selections the
planner samples file counts and group sizes around the drive's capacity and
the reader's sizing range. It still assesses the full proposed farm. When available,
`additional_members_upper_bound` adds up the extra members each destination
could hold on its own. Those choices might exceed a shared harvester limit.
Zero means another candidate layout cannot increase the predicted member count.

For a new fill, `group_sizing.estimated_unused_bytes` totals the estimated
space left on destinations with room for another single-member file or
a wider group within the requested file and member counts. It excludes
reserved space. Actual file sizes vary. When present,
`larger_layout` describes one rejected example. Its optional
`reader_example` appears only with `plan --compare`.
An efficient average workload alone does not establish a response deadline.

### Estimate eligible groups per challenge

Collections change eligibility correlations, so choose them together with file
size. The [filter implementation](https://github.com/Chia-Network/chia-blockchain/blob/main/chia/types/blockchain_format/proof_of_space.py)
compares a hash of the group ID and filter challenge with the signage-point
index XOR the collection number, masked by the effective filter. Within one
group ID, distinct masked collection numbers exclude simultaneous eligibility.
Rotating collection numbers while generating unrelated group IDs does not provide
that guarantee. When the effective filter shrinks, some collection numbers alias.
Window scheduling also correlates neighboring signage points; a planner must
evaluate consecutive challenges, including carried-over work.

During a fill, a local Chia reader can also identify upcoming PoS2 lookups.
The planner can favor scratch drives that will finish a write before their
next expected lookup. The Farm view shows the forecast alongside measured
lookup times. [Monitor the farm while plotting](dashboard.md#monitor-the-farm-while-plotting)

Within one group-ID family, balancing member counts across collection slots
minimizes the largest eligible group when each slot holds one file and the drive
has no other eligible work. In `plan --json`, each destination’s
`collection_slots` gives the number of usable collections per family. Once
those slots are used, the planner assigns a new group ID. [How files share a group ID](plot-groups.md#why-two-drives-can-both-start-at-m001)

Measure or explicitly model the actual reader. The pinned k28 C++ reader
expands a chunk index to 32 MiB per resident group reader. The pinned C API
constructs a reader for each quality request, so it instead pays index loading
and decoding on each lookup. The on-disk index is compressed and data dependent;
32 MiB describes the expanded index, not a fixed read size. It also reads the
selected chunks for all members and chains them before returning the group's
qualities. Index-cache policy,
decoding/chaining work and total farm concurrency therefore matter alongside
disk access. Do not infer farming CPU or cache capacity from the plotting host.

The cached profile assumes persistent readers loaded before farming. It removes
index-loading costs only when the entire expanded index set fits the declared
cache; otherwise it uses cold costs. The working-memory budget includes that
cache and concurrent reader scratch. Repeated lookups on one persistent reader
are serialized. These memory estimates constrain the profile; they are not a
strict RSS bound on the farmer's variable proof and fragment allocations.

Deadline admission considers every identity family that could be eligible
together, including families on different drives. It bounds CPU, lookup-worker
and physical I/O contention for that burst. The bound must fit both the response
deadline and the signage-point interval, so admitted work finishes before the
next arrival. The model assumes work-conserving queues with FIFO admission to
CPU and read resources. Same-family collection exclusion is retained under both
modeled filter settings. A finite sample with no late responses cannot replace
this admission check.

### Read the planner’s objective and result

All four policies respect the same response, memory and eligibility limits.
When comparing layouts that fill a drive, the planner discounts small differences
in estimated capacity due to the number of file indexes. The actual member
counts and file sizes are still shown. For a replot the available space for
the first replacement and the publication workspace also matter.

`idle` compares the share of time an HDD could spend in standby at
both filter widths. Fewer expected starts break ties. `auto` uses these
estimates after comparing peak lookups, timing headroom and group sizing. On solid-state storage
there is no spin-up benefit. The planner can still reduce active reader work.

`energy` minimizes weighted CPU-active seconds plus I/O-active seconds per signage point.
The positive `--farming-cpu-work-weight` and `--farming-io-work-weight` values
express their relative costs. The defaults compare active time with equal
weights. This estimate excludes idle power, spin-up power and memory power.
Use a power meter to compare actual energy use. `latency` minimizes the
response bound, with work as a tie-break.

`plan --json` reports `objective`, `standby_seconds` and `wake_ms`.
Each entry in `hdd_idle_estimates` identifies a physical `resource` and
gives `current` and `forecast` values. A padded interleave counts gaps
between folders as occupied. The list is empty when the planner lacks
a suitable HDD schedule or standby estimates are disabled.

In the JSON report, `response_bound_seconds`, `reader_memory_bytes` and
`dynamic_work_seconds_per_sp` describe the recorded layout forecast. When
the planner reassesses current allocations and storage, `extent_assessment`
shows the corresponding admission bounds. Check both when a drive changes.
`feasible` and `infeasibility_reason` cover the combined result.
`max_eligible_groups` is the configured per-resource limit and
`certified_max_eligible_groups` is the assessed maximum. A destination's
`families` counts the identity families its files occupy. An infeasible profile
produces a report and an error exit, without publishing a new plan or starting
plot production. Adding destinations must pass a joint assessment of the new
and existing assignments using the saved identities and profile.

The search compares layouts across drives and refines individual directories
within the sizing, work and memory limits. A mixed farm can have more
combinations than the planner can compare. Its prediction depends on how
closely the measured reader and assumed storage costs match the live farm. Exact
file-format and construction admission still apply when plotting.
[Chia's farming estimates](https://docs.chia.net/chia-blockchain/consensus/proof-of-space-2.0/new-proof-farming-requirements/)
provide context for the tradeoff; qualify the intended storage and reader before
relying on a latency bound.

[Command reference](../REFERENCE.md)
