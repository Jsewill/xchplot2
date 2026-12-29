# Fill drives

> [!WARNING]
> Use separate test drives for testnet11. These plots will not be valid on Chia mainnet.
> Keep your mainnet plots and avoid resuming a replot that targets them.

Use `fill` to put new plots on one directory, a tree of mounted drives, or a list of destinations. An ordinary fill keeps existing plots and stops at the job’s available capacity and farming limits.

If you have configured replotting or previously started a replot on these
drives, add `--no-replot` to keep existing plots. This also stops `fill`
from resuming an unfinished migration. To check the selected drives first,
add `--plan-only` to the same command.

With an explicit destination and your two public plotting values, you can
plot on a machine without Chia installed or `CHIA_ROOT` set. Run as the
account that will own the job. It needs to be able to enter the parent
directories and read and write the destination. [Check directory access](troubleshooting.md#permission-denied).

| What you want to fill | What to pass to `fill` or the optional `plan` |
|---|---|
| Eligible drives mounted beneath a parent | `/mnt/farm` on a new job. With no mounts beneath it, [check the folder itself](#select-destinations). |
| Mounted drives only, at any depth | `--discover-drives /mnt/farm` |
| The parent directory itself | `--directory-only /mnt/farm` |
| A long list of destinations | `--paths-from drives.txt`, one literal path per line. Use `--paths0-from` for NUL-separated paths. |
| The harvester’s configured plot directories | `--discover-farm` |
| Eligible old plots on a full drive | [Replot a full PoS1 farm](replot.md) |

[Preview capacity](#preview-capacity-and-completion-time) · [Save a plan](#save-a-plan-and-run-it-later) · [Set limits](#keys-limits-and-resume) · [Pace a fill](#pace-a-fill) · [Add drives](#add-drives-to-an-existing-fill) · [Back up a job](#locate-and-back-up-job-records)

## Start with one member

To try a real farming job on one drive, choose an empty directory on a mounted
drive with room for a k28 member and its working files. Replace the path and
[the two public plotting values](../README.md#quick-start).

**Using the 0.17.0 archive?** It can include [configured destinations](configuration.md#choose-a-different-destination)
even with `--directory-only`. The member limit applies to each destination.
Run the command with `--plan-only` first and check that only your test
directory appears before you start plotting.

```bash
xchplot2 fill --directory-only /mnt/farm/disk1/plots --no-resume --no-replot \
  --max-total-members 1 --compute off -f FARMER_KEY -c POOL_ADDRESS
```

This uses local compute and stops after one member. `--no-resume` stops if
the directory already belongs to a job. `--max-groups 1` would allow a whole
file with many members.

Check the saved job.

```bash
xchplot2 status /mnt/farm/disk1/plots --inspect
```

Look for `1 member present` and `1 published file`. The message
`Member limit reached` means the job finished as requested. To check the
proofs, [verify the finished file](check-a-plot.md).

The limit stays with this job. To preview space for **one more** member,
run `xchplot2 plan /mnt/farm/disk1/plots --max-total-members 2`. The new
limit includes the member you already made. [Apply a revised limit](manage-a-fill.md#change-a-saved-plan)

## Select destinations

On a new job, `/mnt/farm` selects eligible mounts anywhere beneath it, such
as `/mnt/farm/rack/disk-a`. The parent stays out of the job. If there are
data mounts but none is eligible, xchplot2 reports the problem.

**With no child mounts, check where the folder lives.** On a separate data
volume, the folder itself becomes the destination. If it shares space with
the operating system, the preview flags it. For a new or added destination
you have two choices.

- **Expected other drives?** Mount them, then use `--discover-drives /mnt/farm`
  in place of the path to require mounted volumes.
- **Want this folder?** Use `--directory-only` to confirm the folder itself.
  This applies to every positional path. Use `--discover-drives` for any
  parents in the same command. To reserve space for other work, add
  `--leave-free 100GiB` or choose another amount.

**Using 0.19.0?** That release can fill an empty mountpoint on the system
filesystem without this extra confirmation. Check the preview before
starting. A saved job keeps its original drive identities.

To check the selected drives before starting, preview the fill without keys.

```bash
xchplot2 fill /mnt/farm --no-replot --plan-only
```

To fill the selected drives, run the following on the machine with the
drives. A fresh ordinary fill can advertise a pool that reachable workers
can join. [Choose who can join](compute.md#set-enrollment-policy) first
on a shared network, or add `--compute off` to keep the job local.

```bash
xchplot2 fill /mnt/farm --no-replot -f FARMER_KEY -c POOL_ADDRESS
```

[Add a remote worker](../README.md#fill-drives-with-one-remote-worker) · [Watch progress](dashboard.md)

Joining your own workers is free. You can also [hire a worker for a limited
number of members](paid-compute.md#hire-a-worker-for-a-running-fill).
This experimental option requires a separate order and test coins.

When several destinations are supplied for an ordinary new job, `plan` and
`fill` can start on drives with room above `--leave-free`. They name each
skipped full drive. Supply that path alongside a saved member when space
becomes available to preview adding it. Existing members keep their recorded
identity and grants. A saved job or preview keeps its reviewed destination
list when another drive appears under the same parent. Any member directory
selects the whole saved job.

### Return to a parent previously used for a fill

When a plain `fill PARENT` admits mounted drives, xchplot2 records the parent
and its job in your account's private state. The parent can be read-only.
Use the recorded parent with `status`, `status --tui`, `pause`, `drain`,
`resume`, or `retire`. These commands also recognize it as the current
directory. A saved member or its recorded parent can anchor an explicit
`--resume`, `--update`, or `--extend`. For a parent that was never recorded,
supply a member directory or its manifest. Status can inspect a read-only original drive.
Restore write access before changing policy or resuming a fill.
If every original drive is offline or has been replaced, reconnect a member
and repeat the command. You can include another parent or member of the same
job to locate the remaining reservations. To choose replacement drives,
review them with `xchplot2 plan --discover-drives PARENT`, then use
`xchplot2 fill --discover-drives PARENT` with your intended plotting settings.
To plot at the parent itself, preview it with `xchplot2 plan --directory-only PARENT`.
When the account cannot save the first selection, supply the individual mount
directories with `--directory-only`. An interrupted first fill can resume from
a member's saved policy. If no member policy was published, reconnect the
complete original set and retry with the same settings, or review a new set
with `--discover-drives`. Previews leave the saved selection untouched.

A feasible farming layout can still project zero plot members at the available
capacity. The preview identifies that case. Actual compressed sizes determine
how many members a capacity fill can publish.

### Select mounts or explicit directories

Discovery reads the operating system's mount list. To write into ordinary
subdirectories such as `/mnt/farm/rack/disk-a/plots`, pass those exact paths
to the command or use a path list. Entries supplied with `--paths-from` or
`--paths0-from` always name exact directories. You can also set `discover-drives` or
`paths-from` in the `[fill]` section of your configuration file. An explicit
destination [replaces the configured selection](configuration.md#choose-a-different-destination)
in 0.18.0 and later. The 0.17.0 archive can include both.
Bash can expand globs, braces and arrays before running xchplot2.

```bash
xchplot2 plan -- /disk-{a,b}/plots
xchplot2 fill --plan-only -- /disk-a/plots /disk-b/plots
# Quoted arrays preserve spaces in destination names:
destinations=(/disk-a/plots "/disk-b/plot files")
xchplot2 plan -- "${destinations[@]}"
```

The Windows executable accepts literal paths, including extended-length paths
beginning with `\\?\`. To select directories by wildcard in PowerShell, expand
the pattern with `Get-ChildItem -Directory` and pass the resulting `FullName` values.

### Preview capacity and completion time

`plan DIR...` and `fill --plan-only DIR...` both preview a layout without
plotting keys. They read different [configuration sections](configuration.md#choose-a-configuration-file).
To include the destinations, limits and replot settings from `[fill]`,
add `--plan-only` to your intended `fill` command. `plan` uses `[plan]`.

The destination directories must exist. Previewing without `--save-plan`
creates no files or locks and starts no compute services.
The default report summarizes the destinations, planned files and members,
storage allowance and intended harvester. `-v` adds model assumptions and
resource details; `--json` emits the machine-readable report. An infeasible
layout reports its reason and exits unsuccessfully. `--help` shows the common workflow;
`--help-all` includes recovery, tuning and shared-compute options.

For a visual preview, run `xchplot2 plan /mnt/farm --tui`. **Operations**
summarizes the space budget, group count and expected members. Check the
destinations in **Farm** and any skipped paths in **Resources**.
`--max-total-members` applies to each destination. A limit of 3 across
two destinations permits up to 6 members.

When local selection finds only CPUs, a preview checks whether available
host memory can hold one producer and one destination workspace. This
also applies to automatic device selection. When a compute pool can
supply workers, `local-insufficient` keeps that option open.
If a preview reports insufficient RAM, check which limit it names.
`--max-host-ram` covers the whole job, including the writer.
`--offer-ram` limits local generation within that budget. Raising the
job limit alone won't lift a smaller offer. Check how much RAM is free
before raising either limit.

With `--construction external`, the estimate includes the buffers for
reading and writing temporary files. Keep the group size, scratch drives
and `--window-bytes` the same when following a RAM recommendation.
Run `plan` again if you change them.

When a local CPU needs extra passes, `plan` shows how much RAM would let
it generate a member in one pass. The estimate includes the workspace
for assembling the group. A 3,456 MiB allowance can give a standalone
CPU worker two passes but leave room for only the three-pass layout
in `fill`. The smaller layout produces the same plot. Run `plan -v` or
open **Resources** in the preview to see the budget even when one pass fits.

For local-only work, an insufficient budget returns an unsuccessful status
even when the farming layout fits. A fresh `fill` checks that budget before
saving its job plan. JSON reports the layout in
`farming_feasible` and the RAM check in `construction_ram`. A value of
`minimum-fits` leaves live headroom, scratch, and final admission to `fill`.
For GPU or remote execution and recovery of started groups, the RAM check
reports `unassessed`.

When assessed, `construction_minimum_bytes`, `construction_budget_bytes`
and `construction_budget_source` show what the check compared. For a
local CPU that fits, `cpu_generation_passes` estimates the highest pass
count across destinations with one member in progress at a time.
When extra passes are expected, `cpu_single_pass_bytes` recommends a job
budget rounded up to a whole MiB. It includes generation, assembly,
the controller's initial queues and any memory for the automatic
compute broker (`cpu_broker_bytes`). If the broker doesn't fit, `fill`
can still start locally. You can give the recommended value in bytes to
`--max-host-ram`. If `cpu_single_pass_offer_bytes` is present, one pass
also needs at least that much `--offer-ram`. Concurrent writers, scratch,
changes in free RAM or a pool worker can change the result.

If a new job requires a particular local GPU, the preview checks whether
it is visible. Run `xchplot2 devices -v` to check the device number or PCI
address. If the GPU is unavailable, choose another device or try
`--devices cpu`. A fresh local fill stops before saving a job in this case.

In JSON, `gpu_inventory` reports `visible`, `unavailable`, `deferred` or
`not-required`. A visible card still needs enough free VRAM when work
starts. A worker can supply its own GPU, and an interrupted job may have
only publication left. In those cases the check can wait until generation.

The construction forecast estimates time through the last durable publication.
It shows the expected remaining members, sealed commitments and any upper
member limit. Open fills can finish with a different member count as encoded
sizes and available capacity become known. When enough completed files of the
same group size are available, the forecast also shows how many members would
fit at their observed sizes. An unavailable destination or a pause can leave
the completion time open.

The preview reads recent completed fills for the selected host, storage
layout, plot shape and execution settings. One comparable run supplies a point
estimate. Repeats supply an observed range in seconds per newly durable
member. For a different job length with the same drive and group layout, the
projection retains the time to the first file and scales the remaining
publications. Missing measurements are shown as unmeasured. The current pool
and its grants are checked during execution. A restarted worker can reuse
past estimates when its identity, hardware, network address and offered
capacity still match. A change during the job invalidates that comparison.
Use `-v` to compare observed
construction policies or look at `completion_forecast` in JSON.

When you plot locally with `--compute off`, the planner can still show
a time range after recent timings expire. It needs at least two local
fills in the last 30 days that match the hardware, layout, member count
and resource limits. On Linux, the estimate can survive a reboot if
the planner can identify the same hardware and system limits. Look for
`local-hardware-history` in JSON. Current load can change the timing,
so the scheduler uses fresh measurements to assign work.

The estimated completion date assumes you start now. It uses the plotting
machine's local time. For the range, check `seconds_low` and `seconds_high`.
If timing is unknown, a drive is missing, or you set a pace, the preview
leaves `estimated_completion_local` empty. When `completion_forecast.paced`
is true, the time estimates cover plotting and exclude the extra waits.
For pooled incremental construction, the preview also compares whole fills
that received only packed members with those that received only complete
encoded groups on the same layout. If automatic worker output has no matching
fill of its own, those two measurements supply an observed time range.

During a fill, Operations updates the same forecast from durable publications
and from a measured schedule covering the remaining work. Its limiting resource
can identify generation and delivery, owner encoding, a physical disk, shared
storage bandwidth or previously committed work. A range based on earlier fills
describes observed variation at the displayed member count. If a predicted
publication takes longer, Operations keeps the remaining members visible and
waits for a fresh timing observation.

To check a prediction, open **Plot activity**. Once the scheduler can price
all remaining members, it keeps the first such forecast for that plan and worker
roster. A completed fill compares its predicted duration with the time from that
decision to the last new durable group. A fixed batch of named groups uses the
same comparison when the full remaining batch is priced. The report shows how
many members were left when the forecast was made. In `fill --json`,
`schedule_comparison` contains both durations and their difference in seconds.
When earlier fills supplied an initial estimate, `plan_comparison` compares
that estimate separately, even if some stage timings are unknown. A positive
difference means the job took longer than predicted. A partial schedule, a
changed target or an interruption can leave the comparison unavailable.
When you set a pace or wait for a daily scratch allowance, those waits
fall outside the hardware estimate. Both comparisons are then omitted.

### Compare hardware

```bash
xchplot2 plan /mnt/farm --compare
```

Use this preview before buying more hardware. It doubles the capacity of
one stage at a time and holds the others steady. If faster generation and
delivery would save little time, check assembly and storage before adding
another GPU.

**Add one comparable worker** estimates how much sooner the job might
finish if a new worker delivered at a rate between the slowest and
fastest sources in a matching fill. **Lose one worker** shows how much
longer it could take. A source can be a local device or a remote worker.
If only one source delivered work, there is no measured rate for the
job without it.

These estimates need at least four new published members in a fill with
the same workers throughout. They assume the remaining workers keep
their rates and share the same link and storage capacity. The range
shows what those observed rates imply for this job. It cannot predict
the speed of a particular GPU that you haven't used yet.

**Upgrade worker links to 10 GbE** appears when a matching fill received
work over a known slower link. It uses the amount of data transferred and
the receive speed on the plotting host. The two ends of the range assume
that transfer time either overlaps generation or adds to it. Faster links,
storage traffic and other work stay unchanged. The estimate assumes that
the workers, switch and cables can sustain the upgrade.

Read the **time saved** range across comparable fills. The percentage
uses each fill's total time, including startup and final writes. If the
range starts at zero, another stage limited at least one fill. The
**modeled minimum** includes only measured stages. Use the completion
forecast to plan when the job will finish. Compare hardware while
there are still members to plot. If there are no matching measurements,
complete a fill on this setup without a rate limit and preview the next one.
If space is the issue, [check the harvester limits](farm-layout.md#size-groups-for-your-harvester).

**Observed on this layout** lists real, completed fills from the past 30
days. Compare RAM and CPU allowances, active destinations and delivery
routes. A lower time per member means the whole job was faster. Background
load and available workers can change between runs, so a faster result
alone cannot tell you how much time an upgrade would save.

For example, after a fill with 32 GiB of RAM, preview a 16 GiB limit on the
same layout with `xchplot2 plan /mnt/farm --max-host-ram 16GiB --compare`.
The earlier result can appear even if the new limit has no estimate yet.

**RAM limit** and **CPU threads** compare allowances you have tried on
this layout. For example, to see whether you can spare more CPU time
for farming, compare runs with `--workers 4` and `--workers 8`. Keep
the RAM allowance the same. A comparison needs at least two completed
fills at each setting with matching controller, workers and active drives.
The estimate includes the time to publish the last file. If the ranges
overlap, the results don't show a clear advantage. Different loads can
affect the timings. The planner doesn't extrapolate to an untested limit.

**Add separate scratch** compares a fill without an extra drive to one
that wrote scratch to a separate HDD, SSD or NVMe drive. Run `plan --compare`
without `--temp-dir` to see this estimate. It takes two fills with each
setup, the same RAM limit and the same workers. The extra drive must be
identifiable and share no disks with the destinations. Leave
`--destination-temp` at its default on both runs, or set it to the same
value on both. Offering a drive that the job never used doesn't count.

In JSON, `observed_configurations` holds the measurements.
`observed_ram_changes`, `observed_thread_changes` and `observed_scratch_changes`
compare tested configurations. `hardware_comparison` holds the modeled changes.
A negative time saving means a slower fill.

### Save a plan and run it later

Save the layout without private plot keys. Choose a new filename.

```bash
xchplot2 plan /disk-a/plots /disk-b/plots --save-plan farm.plan
```

Check the selected drives, limits and member counts. The **Next** command
uses the same executable and carries over your settings, including an
explicit `--config`, `--compute off`, `--backend auto`, `--max-host-ram`,
`--max-vram` and `--vram-margin`. Copy that command to keep the settings
you reviewed. The plan file alone does not set the GPU limits on another
machine.

The plan stores the reviewed harvester profile. With `--harvester local`,
**Next** repeats any Chia paths you supplied so `fill` can
[monitor the same installation](dashboard.md#monitor-the-farm-while-plotting).
If you imported a profile or turned off local monitoring, **Next** uses
`--harvester off`. The saved reader limits still apply even if you move
the original profile file.

To inspect the saved plan later, use `xchplot2 plan farm.plan`.
When you are ready to start, supply [your public plotting values](../README.md#quick-start).

```bash
xchplot2 fill farm.plan -f FARMER_KEY -c POOL_ADDRESS
```

When using [`--alternative` or `--upgrade-job`](manage-a-fill.md#change-a-saved-plan),
add `--save-plan FILE` to the preview. Review the result, then apply it
with the printed `fill --from-plan` command.

`--save-plan` also works with `fill --plan-only`. It creates only the requested
plan and refuses to overwrite an existing file. The plan contains the
resolved harvester inputs, initial assignments, destination identities, quotas
and fill policy. Both commands also accept `-F FILE` or `--from-plan FILE`.
Execution preserves those assignments and checks the current storage,
available space and joint farming workload before creating the private job.
For a new job or a revised allocation, the reviewed capacity must still be
available. Extra space does not enlarge the quota. Reopening an unchanged
review of an existing job keeps its saved allowances. Just as on a direct
resume, `fill` checks free space before writing each group.
Execution options such as plotting RAM, workers and scratch
may change. Different layout inputs, destination identities or source policy
require a new review. For new ordinary jobs, construction progress alone does
not invalidate a preview: execution checks the current committed work and
reassesses the remaining proposal under the reviewed limits. New previews and
job recovery require matching plan schema, farming model, key derivation and
numeric representation. New construction checkpoints have their own format,
algorithm and representation checks. Legacy plans and checkpoints retain their
original-build requirement.

### List candidate volumes

With no directories, `plan` lists candidate mounted data volumes with available
space and detected media type. These suggestions omit system, RAM-backed and
read-only mounts. A new `fill` needs a destination selection. On Linux,
`--discover-drives DIR` includes writable block-backed mounts regardless
of format and can also select mounted network shares that report capacity.
On Windows it enumerates fixed and removable volumes mounted within the
requested directory. Use `--directory-only` to choose an exact writable
directory when its mounted children would otherwise be selected.
The planner sizes each group to its destination’s file-size limit, including
when you supply a higher `--group-members` limit. On FAT32 an individual file
can hold up to 4 GiB minus one byte. Other destinations keep their own limits.
Positional paths, path lists, mounted drive discovery and harvester discovery
can select as many destinations as the job's memory and recovery storage can
hold. Aliases of the same mounted directory count once. Directories on one
filesystem share its available capacity. For a large farm, use
`--paths-from FILE` or `--paths-from -` to avoid the shell's argument-length
limit. The preview reports the memory and recovery storage needed.

### Account for shared storage and quotas

On a local mergerfs or Unraid share, an individual plot file must fit on one
eligible backing drive. The planner checks the space available to a new file
under the share's placement policy. During replotting, it checks the relevant
backing drive before retiring a source for space. If the share hides placement,
automatic group sizing starts with a single member. If early deletion cannot
be verified, free enough room to write the replacement first, or select a
directory on an individual drive. Keep each job on its chosen view of the
storage throughout the replot. Discovery skips pooled views that overlap
selected backing directories. On Unraid, give the share's directory, for
example `/mnt/user/plots`, when you want Unraid to choose the drive.
On mergerfs, `fill` verifies the underlying file across renames. Replacement
plots and retirement operations stay on the share even when the job records
live in your account. If the share cannot provide a unique file identity,
use the individual drive for a new replot plan.

ZFS datasets, Btrfs subvolumes and recognized thin volumes can share a
physical allocation pool. On Linux with the ZFS tools installed, the planner
shares a parent dataset's quota across its selected children. A `refquota` limits files in that
dataset itself. Reserved space stays available to the datasets that own it.
On Btrfs, two directories in the same subvolume share its allowance.
Sibling subvolumes can have different allowances under a shared parent
quota. If your account can read parent limits but the kernel hides which
subvolumes they cover, the planner shares the smallest visible parent
allowance across the selected subvolumes. When the provider
exposes pool space, the planner also budgets that space across the selected
volumes. If it can identify a shared pool but cannot read its free space, it
uses the largest visible volume allowance as a conservative estimate. Check
the storage provider if that estimate is lower than expected.

An old plot's allocated size and the space its deletion would free can differ.
On Btrfs and XFS, replotting credits only the data extents the filesystem
identifies as exclusive to that plot. If snapshots, clones or a remote
filesystem hide the allocation, allow room for the replacement or choose a
different destination. The full old plot still counts toward your
`--replot-delete-ahead` limit.
Use `--discover-farm` to include plot directories from the harvester
configuration in an ordinary fill. A fresh
[replot scan](replot.md#start-a-replot) includes configured directories
by default.

### Read many paths from a file or stdin

Use `--paths-from FILE` for one literal path per line, including paths with
spaces. Blank lines are ignored; paths resolve from the current working
directory. Use `--paths0-from FILE` for NUL-delimited paths. Either accepts `-`
to read standard input. Lists do not expand shell expressions or comments.
An empty explicit list is an error. Use `--` before positional directory
names beginning with `-` or `@`.

```bash
xchplot2 plan --paths-from destinations.txt
printf '%s\0' /disk-*/plots | xchplot2 plan --paths0-from -
```

### Read fill results in JSON

`plan --json` prints a single report. For an ordinary directory fill,
read `fill --json` one line at a time. The plan has a `farming_plan`
field. When plotting finishes, the summary includes `members`,
`scratch_peak_bytes` and `construction_choice_reason`. The peak counts
the most space writers held at the same time during this run. It includes
files held by resumed groups while they wait for a writer slot. Earlier
peaks and unused temporary space grants are excluded.
Reusing the same space for later groups can produce many more bytes of
writes. Check the exit code too. A plan alone doesn't mean any plots
were written.

Use `peak_modeled_bytes` to compare plotting reservations with
`--max-host-ram`. Use `peak_rss_bytes` to see the highest resident memory
of the controller process, including libraries and runtime overhead.
It excludes separate worker processes. Zero means the system couldn't
report the peak.

### Read paths in JSON output

JSON reports and saved profiles represent UTF-8 paths as strings. On POSIX,
a path containing invalid UTF-8 is represented as `{"bytes_hex":"..."}`.
The hex covers the entire native path. For example, the UTF-8 name `ÿ`
is a string. A name consisting of the single byte `0xff` is `{"bytes_hex":"ff"}`.

## Keys, limits and resume

To **start a new fill**, supply the farmer public key (`-f`) and either
the [v2 Plot NFT's pool contract address](plot.md#choose-the-right-plot-nft)
(`-c`) or its puzzle hash (`--pool-ph`). This also applies to self-pooling. A preview needs no
plotting keys. When you resume an existing job, it restores its keys. The
plotter generates the seed automatically. Use `-S "$SEED"` for reproducible
identities.

```bash
xchplot2 fill -f FARMER_KEY -c POOL_ADDRESS -- /disk-{a,b}/plots
```

After an interruption, use either directory to continue the entire job
without repeating keys or other paths.

```bash
xchplot2 fill /disk-b/plots
```

`fill` always plans a farming layout, including with an explicit
`--group-members N`. Omit that option or use `auto` for
[automatic group sizing](farm-layout.md#size-groups-for-your-harvester). Files start at index zero; the planner assigns
shared-ID families and collections across physical storage resources.
`--max-groups N` limits files per directory, and `--max-total-members N`
limits membership per directory. Without those limits, the initial layout uses
available capacity. `--capacity-bytes SIZE` caps aggregate output capacity
per filesystem. Some filesystems allocate more space than a finished file's
length. `fill` counts the space actually used. If that exhausts the budget,
it keeps the published group and reports that the destination reached capacity.
You can resume the job with that group in place.
`--leave-free SIZE` leaves space free (default 64 MiB).
`--headroom-bytes` remains an alias.
Sizes accept bytes or suffixes such as `512M` and `14G`.

## Pace a fill

By default, `fill` runs as fast as available resources allow. Use `--pace`
to set one schedule across all drives and workers in the job. A saved plan
doesn't store the pace. Set it when you start or resume `fill`.

For example, to start a new fill at about 2 TiB per day, run

```bash
xchplot2 fill /mnt/farm -f FARMER_KEY -c POOL_ADDRESS --pace 2T/day
```

For a [replot](replot.md#start-a-replot), add `--pace transition` to follow
the remaining PoS1 phase-out on the connected Chia network. If the full
node cannot provide a current target, the rate limit lifts. All replot
safety checks still apply.

**Expect bursts of work.** The first group starts right away. With
72 members per group and `--pace 144/day`, the next group can start
12 hours after the first started. Time spent plotting counts. During a
wait, the dashboard shows **Pacing** and an estimated time to the next group.

To change the pace, stop with Ctrl-C and wait for a clean exit. Resume
from any destination. For example, to spread the remaining work over
the next two weeks, run

```bash
xchplot2 fill /mnt/farm/disk1/plots --pace 2w
```

Each restart with `--pace 2w` starts a new two-week period. Use
[a UTC deadline](../REFERENCE.md#fill-pace) to keep the same finish date
across restarts. Supply it each time or set `pace` in the `[fill]`
configuration section. Use `--pace unlimited` to override a configured limit.

## Locate and back up job records

New jobs keep a private, checksummed `grow-farm.plan` for every member
directory. Each copy contains the seed, farmer and pool identity, destination
list, limits and farming profile. On a destination that supports owner-only
files and atomic rename without replacement, its usual path is
`.xchplot2/grow-farm.plan`. Other destinations store a small `.xchplot2` locator next to the
plots. Its matching protected records live under the current account’s
`xchplot2/farms` state directory. Keep both the locator and the private
account records when backing up a farm. On Linux, the account state directory
can be selected with `XDG_STATE_HOME` and must support private files and
atomic rename without replacement. A destination without exclusive rename
uses a regular-file hard link to publish its locator. External construction
also needs to move a checkpoint directory without overwriting an existing
one. Automatic mode checks for that support before choosing external
construction. If support disappears mid-job, keep the checkpoint and
restore the original mount with that capability before resuming.

Resume with the member directory or
the saved plan path printed by `fill` using the account that owns it. New jobs store shared
storage settings and the resolved farming configuration once within each copy; the
capacity allowance includes recovery files and space for their replacements.
Keep these files with the outputs; the seed derives private plot keys
and must not be shared. It is not a wallet seed. A temporary
`.xchplot2/grow-farm.plan.next` may remain after interruption; keep it for recovery
too. New farming plans record the plot format and the build that created them.
To continue a job, use a build that supports its plot format, metadata layout,
plan schema, farming model, key derivation and numeric representation.
New in-progress checkpoints
also require compatible construction format, algorithm and native representation;
the creating build remains provenance. Legacy checkpoints and plans still require
their original build. A compatible plan does not make an incompatible checkpoint
resumable. `status --inspect` reports the checkpoint compatibility identities.
Existing jobs with top-level `grow-farm.plan` or `grow-replot.plan` records
retain their complete original layout, including interrupted `.next` copies.
Keep those records where they are. Conflicting top-level and private records,
including mixed layouts across destinations, are refused before changes.
Read-only planning and status do not create `.xchplot2` directories.
Save inventories, profiles, portable plans, reviews and successors outside
`.xchplot2` and use filenames distinct from the legacy recovery records.
New plot and farm destinations must also stay outside `.xchplot2`.

`plan --metadata-only PLAN` reads a saved plan without asking for plot
keys. For a private fill plan, use `plan --metadata-only --manifest FILE`.
For a replot, pass the original review as `PLAN`. This mode
reports saved assignments and compatibility without probing destinations,
starting services or inspecting construction checkpoints. It can inspect a
supported legacy plan from another build without making that plan executable.
The report does not establish current availability or farming readiness.

**If the plot formats differ**, keep the saved job and its files together.
Compare the saved format with **Plot format** in
[`xchplot2 doctor`](troubleshooting.md#check-this-machine).
Use a matching build to continue. Changing the plan's metadata cannot
convert existing plots. New plans use schema 14, so keep a build that can
read that schema if you switch between machines or roll back an upgrade.

Plan and metadata reports label layout counts as forecasts or fixed assignments.
Saved target counts (`admitted_files` and `admitted_members` in JSON) can grow
beyond an original forecast. Status reports completed observations separately.
If you lower a limit while a retired drive is offline, the saved layout
can still show the old reservations. Check **Construction** for the
remaining work. It accounts for groups already started and applies the new
limit to future groups. An offline drive still required by the job can
prevent a reliable completion estimate.
Metadata-only inspection reads the supplied record; refresh a preview with
`plan` to include validated local progress before inspecting that preview.

## Share a harvester budget across jobs

To assess several managed jobs under one harvester budget, save an updated
plan for each job, then assess the plans together. These plans contain no
private plot keys:

```bash
xchplot2 plan --manifest /disk-a/plots/.xchplot2/grow-farm.plan --save-plan job-a.plan
xchplot2 plan --manifest /disk-b/plots/.xchplot2/grow-farm.plan --save-plan job-b.plan
xchplot2 plan --assess-jobs job-a.plan job-b.plan --json
```

Refreshing requires all of that job's destinations and a recovered revision.
Joint assessment counts every saved file and member grant, including expansion
that a disconnected writer can still use. Older summaries contribute their
saved extents and forecasts according to their plan format. Current jobs retain
the service costs of each plot cohort. Jobs saved with the older cost model
retain their own worst-case service costs across their cohorts.
The assessment shares the declared CPU, lookup-worker, cache and reader-memory
budgets, keeps independent jobs' identity families independent, and combines
known storage sharing conservatively. Duplicate jobs and destination aliases
are rejected. Harvester service inputs, plot parameters and collection constraints
must match; saved group-size choices and layout objectives may differ.

The estimate counts load. It cannot verify that every plot ID is unique.
Reusing a seed with the same owner, keys and layout can produce identical
plots even in separate directories. Omit `--seed` for independent jobs so
each gets fresh randomness. Keep the original seed for recovery.

This mode reads the supplied summaries and checks their explicit destination
paths for topology. It does not open private source manifests, plots or
checkpoints, and does not create an execution plan. Its result covers saved
forecasts, not a measurement of current load. Refresh summaries after filling
or expanding a job before drawing current-load conclusions. Unresolved offline
topology is shared conservatively; outside plots and services remain unmodeled.

Resume searches every supplied directory and loads the full job. Directory
order and omitted arguments do not change its scope. `fill -r` from a member
directory, or `fill -r --manifest /disk-b/plots/.xchplot2/grow-farm.plan`, also works.
Different jobs, conflicting revisions, corrupt copies or mismatching explicit
keys are rejected before output changes. Resume audits existing outputs,
preserves completed files, and recovers partial construction. Plotting RAM,
workers and compute selection can change. `fill -r` explicitly keeps the saved
future policy. Repeating `fill DIR` also checks newly available capacity when
the job is idle. If the extra work would exceed the harvester's limits,
`fill` rechecks the saved layout and continues the work that still fits.
If a coordinator is already running, it shows that job's status.
Explicit future-policy options request a [revision](manage-a-fill.md#change-a-saved-plan).
An explicit `--update` reports a plan that cannot fit and leaves the saved job intact.
Use `--no-resume` when an existing job should be an error.

## How a capacity fill expands

The initial member count is a size forecast. As compression leaves room, new
jobs can extend the final unsealed file or admit another file within the
reviewed limits. Each addition must fit the combined job's farming workload,
exact construction space, file-size limit, headroom and scratch allowance.
Compatible changes on different destinations can share a saved revision.
Replacement copies can be staged concurrently on independent drives; every
destination must have a durable copy before the revision is published and
construction relying on it proceeds.
When an extent fits a destination's existing grant, its local progress
journal can commit while another destination receives or packs a group.
The controller waits if the journal shares a physical drive with that
work's output or scratch, or if it cannot identify the drives.
Completed files stay unchanged, and resume retains admitted additions and the
recorded stop reason. Construction methods and configured I/O windows can
stop filling before the output budget is exhausted, so some unused capacity
can remain. Existing jobs retain their saved fill policy.
`metadata-capacity` means another extent would exceed the job's reserved
recovery metadata. That limit can also leave space unused. `fill -r` retains
the stop; repeating `fill DIR` reassesses future capacity and metadata needs.

## Add drives to an existing fill

Preview a new directory on drive C together with an existing directory
on drive B. All original drives must be available for expansion.

```bash
xchplot2 plan /disk-b/plots /disk-c/plots --save-plan expansion.plan
```

The preview includes all saved destinations. Completed and started files keep
their plot identities and membership reservations; the new layout must fit the combined farm's CPU,
memory, storage and response limits. An expansion can be infeasible even when
the new disk has room. The assessment covers plots belonging to this job;
unmanaged plots consume disk space but their farming workload is not modeled.

After checking the preview, apply it with `xchplot2 fill expansion.plan`.
To request an expansion directly, use
`xchplot2 fill --extend /disk-b/plots /disk-c/plots`. The job saves the
revision across its destinations before new plotting starts. If interrupted,
run `xchplot2 fill -r` from an existing destination.

Use `--discover-drives DIR` (also called `--mounts-under`) to require
discovery at or below a directory. You can repeat it or combine it with
explicit destinations or `--extend`.
Use `-v` to see why a mount was skipped. A selection with no eligible
destinations is an error.

| Goal | Command |
|---|---|
| Preview mounted drives for a new job | `xchplot2 plan --discover-drives /mnt/farm --save-plan farm.plan` |
| Add mounted drives directly to an existing job | `xchplot2 fill /existing/plots --discover-drives /mnt/new-drives` |

## Group construction on your filesystem

To cap external scratch writes across the entire run, add
`--scratch-write-limit 2TiB`. Set it to `0` to avoid external scratch when
starting new groups. Automatic construction can use a method that works
in the destination file. If you choose `--construction external`, both
`plan` and `fill` check that the first scratch allocation fits before
saving a new job or adding a drive. This check covers startup. Later writes can still reach
the limit. Keep the checkpoint and increase the limit in the resume
command if the drive allows it. A plain size resets on restart. With a limit,
xchplot2 skips advance writes for the next group. Active destinations
can still write in parallel and share the same allowance.

With automatic construction, the planner checks both the space needed
at once and the expected writes from merging temporary files. When the
writes would exceed the remaining allowance, it prefers a method that
can finish without external scratch. The limit still applies to each
write if the actual batch sizes or file sizes change.

For a long fill, use a rolling allowance.

```bash
xchplot2 fill /mnt/farm --scratch-write-limit 2TiB/day -f FARMER_KEY -c POOL_ADDRESS
```

The writers share 2 TiB over the preceding 24 hours. An earlier write
frees its allowance after 24 hours, rounded up to the next minute.
Automatic construction checks the remaining allowance before starting a
group. If a new group needs more scratch credit, `fill` can wait for enough
earlier writes to leave the window. The dashboard shows a countdown.
Ctrl-C stops safely. The same account on this controller remembers the
daily limit and usage for this job, including during a replot.

```bash
xchplot2 plan /mnt/farm     # Check remaining credit without spending it
xchplot2 fill /mnt/farm     # Resume with the saved daily limit
```

To change the daily limit, pass the new value to `fill`. A plain size
or `unlimited` overrides it for one run. A preview with a different
limit leaves the saved value alone. If you change accounts or move
the job, supply the limit again. The usage history stays on the old
controller, so account for any writes in the last 24 hours.

If the limit interrupts a write, `fill` keeps the checkpoint and waits
for a full allowance before retrying. If another full allowance runs out
without advancing the checkpoint, it stops to avoid repeating the same writes.
A single operation larger than the daily limit stops immediately. In
either case, increase the limit if the drive allows it or use incremental
construction for new groups. A preview reports shortfalls immediately.

**Set a default for every job.** Put these settings in your
[default config file](configuration.md#choose-a-configuration-file).
If you have a `[plan]` or `[fill]` section, add the line there.

```toml
[plan]
scratch-write-limit = "2TiB/day"

[fill]
scratch-write-limit = "2TiB/day"
```

Command-line options take precedence over the config file. Both take
precedence over the saved limit. After a crash the record can include
up to 256 MiB of unused credit or one larger pending write. This counts
against the limit until it ages out.

The daily allowance covers this job's external scratch. Other jobs,
writes made under a one-run override and destination writes are separate.

If the usage record is unreadable, check that you are using the original
account and restore the record from a backup if possible. To see whether
you can continue without external scratch, run
`xchplot2 plan /mnt/farm --scratch-write-limit 0`. If the plan fits,
use the same option with `fill`. Keep existing checkpoints. An unfinished
group that already uses external scratch may still need its original
temporary files and write allowance.

Open **Resources** to see writes on each scratch filesystem. Directories
on the same filesystem share a counter. After two new publications, the
dashboard can estimate remaining writes if a member forecast is available.
The estimate assumes the same mix of construction methods. Use `--verbose`
for final totals in text mode.

The counter includes scratch headers, data and any reservation that must
write out an extent. It excludes destination writes, filesystem metadata
and GPU offload files. It can't cap physical drive wear.

Group construction needs
ordinary, uncompressed, unencrypted files, consistent file identifiers,
shared locking, and durable publication. FAT32 limits each output file to
4 GiB minus one byte. On ReFS, each 64-bit word of the native file identifier
must fit 32 bits for grouped checkpoints. For a larger identifier, choose
another directory or volume for construction. On Windows, supply either a
mapped drive or a UNC path such as `\\nas\plots`. A grouped destination needs
native file identity, byte-range locks and write-through renames. When the
share uses a different account from your Windows login, automatic private
manifests and farm records live under `%LOCALAPPDATA%\xchplot2`. Keep that
directory when backing up the job.
See the [Windows installation guide](../INSTALL.md#windows).
Windows retains compact retirement records beside completed external jobs
for recovery. Keep them with the output until recovery is no longer needed.
Unknown disk topology is scheduled conservatively. Windows NVMe destinations
sharing a known subsystem share a writer group; distinct known subsystems can
run independently. Unsupported or unknown NVMe identities retain conservative
whole-job serialization.

Ordinary grouped plotting, filling and growth accept the same `--devices`
selectors as batch plotting, including `cpu`, `cpu0`, `gpu`, `gpu0`, PCI
addresses and `all`. Combine selectors with commas, as in `gpu0:tiny,cpu0`.
Repeated selectors are deduplicated.
Multiple selected devices and explicit CPU NUMA selectors share one local
`--workers` and `--max-host-ram` budget. With shared compute enabled,
enrolled workers can join or leave during the fill. A queued packed or
encoded member can use a free selected device while workers are busy. The
local devices serve this job privately. Use `--compute off` to run them
without contacting the pool.

With one CPU node and no active pool, xchplot2 can plot directly using the
job's RAM budget. For example, `--devices cpu0 --compute off` keeps CPU
generation on node 0 without reserving RAM for a separate worker.
Direct generation still respects `--offer-cpus` and `--offer-ram`.

When xchplot2 runs local workers, they share three quarters of the RAM
remaining after any automatic broker reservation by default. Lower saved offer limits
and explicit CPU, RAM, VRAM and slot caps also apply. Receiving, construction
and optional remote encoding use the remaining budget. Local generation
accounts for active tasks, retained buffers and GPU recovery. An enrolled
automatic fill keeps the machine's offer limits and worker reservation when
it falls back to local generation or has no selected plotting pool. If you
run `compute join` on that machine, the fill finishes its active local tasks
and releases the devices to the worker. An embedded worker started with
`--compute-listen` also finishes accepted tasks before handing off. When
the standalone worker serves a selected pool, it can take work from the fill.
After `compute leave`, the fill can resume its local offer.
Repeat an explicit device selection when resuming a saved job.

Single local CPU/GPU selection and `--backend auto` retain automatic shared
compute when enrolled; automatic local GPU selection can fall back to CPU.
Migration uses the backend and authenticated worker reservations in its
review. CPU generation can use the selected NUMA nodes within the same
reviewed CPU grant. A GPU list must include the reviewed physical GPU.
The local executor uses that card and its selected tier. Additional
reviewed workers can supply remote compute.
`--cpu-workers`, sharding, pipeline strategies, `--continue-on-error`,
and `--max-host-ram min` belong to the single-member batch engine. Use
`--compute off` to keep that engine for ordinary plotting after enrolling a
machine in shared compute.

Create three independent files, each containing four members:

```bash
xchplot2 plot -n 3 --group-members 4 \
    -f FARMER_KEY -c POOL_ADDRESS -o /plots
```

`-n` always counts files; `--group-members` counts members within each file.
The normal private job manifest and `plot --resume` / `batch --resume`
interfaces retain the prepared identities. New unseeded jobs get fresh keys.

[Command reference](../REFERENCE.md)
