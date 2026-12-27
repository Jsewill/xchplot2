# Replot a full PoS1 farm

> [!WARNING]
> **Use a separate testnet11 farm.** Chia Network expects format changes
> before testnet12. These plots will not be valid on mainnet. Replotting can
> permanently delete PoS1 plots. Keep mainnet drives out of the test harvester's
> configuration, even if you pass a destination on the command line.

Replace eligible PoS1 plots with k28 group files while the test farm is
running. Start on the harvester that sees the plot files and has access
to its Chia services.

[Resume](#resume-a-replot) · [Pause](#monitor-or-pause-a-migration) · [Check replacements](#validate-replacement-files) · [Restore a backup](#restore-a-replacement-from-backup) · [Update a review](#revise-or-revalidate-a-stopped-migration) · [Other readers](harvester-setup.md)

## Start a replot

Before starting, confirm the selected network and plot directories in Chia.
Check that your full node is synced, PoS2 is active on your
network, the farmer and compatible harvester are connected, and the solver
is running. Use the account that can read the Chia configuration and access
the drives.

**Check the replacement contract before starting.** For `-c`, use the
[v2 Plot NFT's pool contract address](plot.md#choose-the-right-plot-nft).
The PoS1 to PoS2 transition includes old OG plots and plots tied to a v1
Plot NFT. Their replacements all need a v2 Plot NFT, even for self-pooling.
A keyless preview cannot check your choice. A saved job keeps its original
contract.

**The default can delete old plots before replacements are ready.** Decide
which old files the job may replace and how much free space you have.

| Goal | Option for a new job |
|---|---|
| Keep each old plot until its replacement is ready | `--replot-delete-ahead off`. You need room to start. Old plots can still be deleted later. |
| Spread the job over the PoS1 phase-out | [Use `--pace transition`](fill.md#pace-a-fill). The same deletion and confirmation rules apply. |
| [Replot a full drive](#free-space-for-the-first-replacement) | Leave `--replot-delete-ahead` at `auto`, or [cap early deletion](#set-a-limit-on-early-deletion). |
| Replace plots from just one configured directory | `--replot-source-root /disk-a/plots`. A positional path adds to the inventory. |
| Replace at most one old file | `--replot-max-source-files 1`. Use [output limits](#limit-a-replot-by-directory-or-file-count) separately. |

**Adding workers on a trusted LAN?** Start the replot, then run
`xchplot2 compute join` on each extra machine. A fresh automatic job can
start its own pool when it has enough memory to keep generating locally
if every worker leaves. `plan --replot` shows when to expect a pool.
Check **If a worker leaves** in the preview or the **Workers** tab.
For a fixed pool, the preview counts the machines approved to generate
members for your selected backend. Two GPUs on one machine count once.
Keep a remote broker online even if local generation is allowed. The
preview shows what the review permits. Free resources can change.
Use `--compute off` to stay local. New pools accept workers by default.
[Choose who can join](compute.md#set-enrollment-policy) before using a shared network.

The automatic pool accepts workers with independent CPU, memory and GPU
budgets on machines outside the job's farming and storage reservations.
The controller checks a full-proof sample from **every** replacement
group. This check adds time and cannot recover a file deleted early.
Choosing structural or sampled verification, selecting devices explicitly,
or supplying a saved inventory skips automatic pool creation.

If you need a fixed set of workers or a saved review, [set up the pool](compute.md#start-the-pool-and-join-a-worker)
**before** reviewing the migration. Existing jobs keep their saved policy.

### Preview or start the job

Optionally preview the whole configured farm without plotting keys. Check
the selected drives, old files, replacement groups and early-deletion limit.

```bash
xchplot2 plan --replot
```

To start with the defaults, replace [the public plotting values](../README.md#quick-start)
and run the command below. **If you restricted the preview, repeat those
options here** or [run the saved review](#set-a-limit-on-early-deletion).
`fill` makes a new assessment when you give it no saved review.

```bash
xchplot2 fill --replot -f FARMER_KEY -c POOL_ADDRESS
```

### Start with a spare drive

Include the spare among the configured plot directories. To keep old
plots in place until their replacements are ready, preview the job with
`continuity` and use the same option when you start it.

```bash
xchplot2 plan --replot --replot-objective continuity
xchplot2 fill --replot --replot-objective continuity -f FARMER_KEY -c POOL_ADDRESS
```

Check **First replacement** for the destination and why it was chosen.
The number of files to delete before replacement should be zero with
this policy. A new review can start on the spare and match replacements there to
old files on another drive. Once those replacements pass the readiness
checks, `fill` retires the assigned files and can use the released space
for later groups. Leave the old files where they are. If no drive can
start the sequence, the preview explains the space requirement.

For a new job, the planner starts with drives that have room. Among
full drives, it prefers those that can free enough space within your
early-deletion limit. For example, if a 100 GiB limit fits a whole
old plot on drive B but none on drive A, the planner can start on B.
Once the farm recognizes the replacement, an old plot on A can retire.
The full plan must still pass space and farming checks before plotting.

Use `--replot-objective` to choose among drives with similar constraints.
It applies throughout a new review. Resuming keeps the saved order.

| Objective | How the planner chooses |
|---|---|
| `balanced` (default) | Keep ready drives in input order. For full drives, prefer a smaller shortfall. |
| `continuity` | Require a replacement before deletion. Start with the most room left after the first reservation. |
| `fastest` | Prefer higher write speeds based on [recent writes](scheduling.md) or the drive type, limited by the connection speed when known. |
| `efficient` | Prefer drives with old plots to replace locally, then the most room left. |

**Space awaiting replacement** shows the largest gap in the planned
sequence, one group at a time. For example, if two groups each need an
old 100 GiB plot removed first, the gap is 100 GiB when the first group
is confirmed before the second starts. Parallel work can increase that
gap up to the [early-deletion limit](#set-a-limit-on-early-deletion).
The figures count old plot space still in place or covered by a confirmed
replacement. They don't predict earnings or the size of new files.

Check **Construction requirements** in the Resources view for the RAM to
start one member and the largest external scratch reservation for one
group. A larger batch can use more RAM. A scratch reservation measures
space needed at once. Use [a write limit](fill.md#group-construction-on-your-filesystem)
to cap the data written across all passes.

When a [rolling scratch limit](fill.md#group-construction-on-your-filesystem)
delays a replacement, `status` shows **Daily scratch limit**. Leave the
controller running to retry automatically. The wait grants no extra
permission to delete old plots.

Add `-v` to see how many selected old files would remain and how many new
members would be ready after each drive in the planned sequence. For
each filesystem, the preview also shows the first step that needs it
and how many groups use it for old files or replacements. Check the
additional groups that would stall if that filesystem went offline.
For example, a replacement on the spare can free space on drive B for
the next group. Without the spare, that group may no longer fit on B.
The preview reports where space would first run short and by how much.
Live repairs, parallel work and missing drives can change the order. These
counts don't estimate farming rewards. The completion date appears when
the planner has a comparable completed migration, including the time spent
waiting for the harvester. Local, automatic and fixed-pool runs have
separate histories. The estimate for an automatic pool reflects the workers
that participated last time. It can change if different workers join.

### Chia settings and defaults

| For a new local Chia replot | What happens if you leave it out |
|---|---|
| `--chia-executable FILE` | xchplot2 looks for the Chia CLI on `PATH`, then in the usual install locations. Set this to choose a particular installation. |
| `--chia-root DIR` | Uses `CHIA_ROOT` if set, otherwise `.chia/mainnet` under your home directory. Set this if you keep Chia data elsewhere. |
| Plot directories | Uses the directories in the harvester configuration. Extra paths add to the inventory. Use `--replot-source-root DIR` to choose which directories can supply old plots for replacement. |
| `-f` and either `-c` or `--pool-ph` | A preview needs no keys. Supply the farmer key and v2 Plot NFT address or puzzle hash for a new job. A saved job restores its keys on resume. |
| `--tui` | Starts with ordinary terminal output by default. Press Enter on an empty line during an interactive fill to open the dashboard. |

When you replot, xchplot2 reads the activation height and eligible strengths
from the full node for your selected network.

xchplot2 searches the absolute directories on `PATH` first. On Linux it then
checks `/usr/bin/chia`, `/usr/local/bin/chia` and `~/.local/bin/chia`.
On Windows it checks the CLI in Chia’s
per-user and system-wide installations. If you installed Chia in a virtual
environment, activating it puts its CLI on `PATH`. [Chia installation locations](https://docs.chia.net/reference-client/install-and-setup/installation/#cli)

A local harvester profile with configured readers supplies its own paths.
For a Gigahorse or DrChia farm, select the matching `--farm-adapter` and
provide its executable or use a profile with that reader configured.

### Free space for the first replacement

On a drive with too little room for the first replacement, the default can
retire selected old plots to start. A new automatic review spreads the old
plots across replacement groups according to their planned sizes. It can
assign additional old plots to a group if storage or farming resources require
them. With early deletion off or capped, automatic group sizing can start
with a smaller replacement on a tight drive. Once that group is ready, its
assigned old plots can retire and make room for larger groups. The preview
lists the first group size, the largest group size and the total planned
members per drive.

Even a full drive needs some free blocks for the recovery records that
identify the job and its old files. If the
preview reports a shortage, free the indicated amount on the named filesystem.
Before starting a new job on a completely full drive, you can move an old plot
intact to another configured drive with space, allow the harvester to refresh,
and repeat the preview. Once a job is saved, keep its selected files in place.

### Resume a replot

Check the job on a drive that is still available. Use `--resume` to prevent
a new job from starting if the drive no longer holds the saved one.

```bash
xchplot2 status /disk-a/plots
xchplot2 fill --resume /disk-a/plots
```

The private `.xchplot2/grow-replot.review` keeps the selection, keys, profile,
reader and compute settings. All drives must be available when the job first
starts. Later, a missing drive waits while independent work can continue.
You can also pass the saved review to `fill --from-plan FILE`.

If the automatic pool is unavailable, use
`xchplot2 fill --resume /disk-a/plots --compute off` to finish locally. The saved
plot identities and verification policy still apply. A job with a fixed
resource profile keeps its reviewed worker requirements.

While migration is incomplete, `--no-resume` and `--no-replot` stop the
command without starting another job on that drive. If a new source limit,
exclusion, confirmation setting or proof policy conflicts with the review,
the command stops and identifies the conflict. Check the saved settings or
[revalidate the review](#revise-or-revalidate-a-stopped-migration) before continuing.

After migration completes, `fill DIR` uses ordinary farming recovery without
requiring migration service checks again. A [replacement restored from
backup](#restore-a-replacement-from-backup) needs confirmation through the
saved migration review.
Construction and compute overrides follow the same rules as saved reviews
described below.

### Resource and health checks

New jobs without a declared `farm_resources` profile use automatic conservative
limits. The plotter caps construction at half the local CPU/RAM ceiling, leaves
additional farming headroom, and reduces allocations when live memory is tight.
`--workers` and `-M` can lower those limits. The default local producer uses
the CPU. An explicit GPU selection retains physical-device checks and leaves
VRAM headroom. Workers joining an automatic replot pool can use CPUs or GPUs.

If a replot pauses, check the reason in the terminal or the dashboard.
Work resumes automatically after CPU load, free RAM and farming checks
stabilize. Use `--verbose` for the resource identifier and measured limits.

The health check looks for a synced full node, a connected farmer and
harvester, and a running solver. Missing or stale observations pause work
at a recoverable boundary. When the reader's existing log supplies fresh
lookup times, slow responses throttle I/O and pause construction. You can
keep the current logging settings. These controls do not establish
a worst-case proof deadline, GPU preemption or future-filter guarantee. RPC
health remains available when lookup timing is not exposed.

`plan DIR --replot --save-profile FILE` optionally saves this automatic setup
and prints continuation commands. It does not require service-cost or queue
declarations. Saved local profiles and private job bindings retain explicit
compute choices, including membership directory, broker, local participation
and offer limits. Explicit command-line choices override saved preferences.
Portable reviews contain the resource policy, not local credentials or
executable authority. Automatic resource profiles use schema 2; older binaries
reject them. Existing schema 1 profiles retain their reviewed-envelope behavior.

### Choose which drives can supply old plots

A fresh replot scan includes directories from the selected reader configurations
and adds explicit destinations, path-list files and `--discover-drives` results.
Inventory, replotting and saved plans support farms with thousands of
directories when the inventory, resource profile and recovery records fit
their budgets. On one host the automatic resource profile uses one entry for
CPU, one for memory and one per distinct storage filesystem. Directories on
the same filesystem share its entry.
Inventory scans traverse subdirectories on the root's filesystem. Supply mounted child
filesystems as separate roots. Each mounted child is scanned under its own
root regardless of the order supplied. An unlisted child mount stops the scan.
`--discover-farm` enables configuration discovery for ordinary `plan`/`fill` or
`plan --inventory`. With `--no-discover-farm`, supply every directory that
contains plots loaded by the selected readers. To keep farming some of those
directories while replacing plots in others, use `--replot-source-root DIR`.
Use `--farm-config /path/to/config.yaml /other/reader/root` to include several
Chia-family configurations. A root names its `config/config.yaml`. The selected
profile's adapter roots and `--chia-root` are included; otherwise discovery uses
`CHIA_ROOT` or the normal local Chia root when present. This reads configurations;
it does not configure services or enroll other machines.

Ordinary `plan` and `fill` use the available directories in those configurations.
They report configured paths skipped because they are unavailable or excluded.
Reconnect the original drive and repeat discovery to include it. A directory named
explicitly must be present for a new job. If one is missing, the diagnostic gives
a read-only `plan --directory-only` command for the available directories. A saved
job keeps its existing reservations when a member is offline. Inventory and replot
need every configured root to account for its farming workload, including roots
excluded from writing and retirement.

A new job skips read-only plot directories and lists the reason in its preview.
During a replot their old plots stay in the farming inventory and on disk. If
every selected drive is read-only, restore write access to a drive you want to
convert and repeat the preview. A saved migration keeps its reviewed selection.

Paths are normalized and deduplicated. `--exclude-destination /keep-a /keep-b`
accepts several exclusions at once, including descendants and filesystem
aliases. On Linux, this includes bind mounts of the excluded directory or a
subdirectory and mounted filesystems below the exclusion. Excluded locations
receive no output, scratch or source deletion.
For pooled storage, xchplot2 checks the underlying branches too. If it
cannot establish which branches a share uses, select the permitted drive
directories directly when using exclusions.
Their inventoried plots still count toward the active farm's resource demand.
On resume or when applying a saved plan, `plan` and `fill` check exclusions
again. If a destination, required scratch location or migration source is now
protected, they stop before writing to that job. For an unapplied plan,
make a new preview with the drives you want to use.
Like `--temp-dirs`, these lists end at another option or `--`; prefix names
starting with `-` with `./`.

Execution needs a compatible Chia harvester, farmer,
started PoS2 solver and synced, activated full node. Linux and native Windows use
native file claims and bounded worker processes. A platform without the required
telemetry or process controls refuses admission. See the
[compatibility guide](../contrib/pos2-reference/README.md) for PoS2 reader support.

The target farmer must report a **v2 Plot NFT** for the replacements.
An OG pool key (`-p`), a v1 NFT or a missing version stops the replot before
it can retire a source. Check the [wallet entry](plot.md#choose-the-right-plot-nft)
and run `xchplot2 doctor --live -c POOL_ADDRESS` on the farmer. If the
version is missing, update the farmer.

On a new job, `fill --replot` checks the contract before saving it. If that
check fails, correct the address or farmer setup and retry. An existing job
cannot switch contracts. Keep its files and recovery records together.

For an external pool, the farmer must report the configured public
route, supported pooling protocol, initialized authentication parameters and
current difficulty. Manually reviewed resource envelopes must cover that
protocol and a conservative minimum difficulty; automatic policies monitor the
live services. These RPC observations do not prove pool registration, a
current authentication token or acceptance of
a future proof. By default the first replacement in each destination establishes
its exact public-key route after publication; migration does not wait for a
random winning proof or pool partial.

### Inventory existing plots

Inventory must cover every loaded plot root of each configured source and target
reader, including existing destination data. To inspect or save it separately,
use `plan --inventory`. The optional installed-reader arguments add authenticated
observations from the existing services:

```bash
xchplot2 plan --inventory /disk-a/plots /disk-b/plots \
  --chia-root /home/farmer/.chia/test-farm --chia-executable /opt/chia/bin/chia \
  --save-plan inventory.plan --json
```

This reads native file identities, allocated and logical sizes, supported
public headers and storage sharing. It exports no plot memos, private keys or
seeds and starts no farming services. Without `--save-plan`, it only reports
the inventory summary; use `--json` for the complete report. With `--save-plan`,
the saved inventory includes resource observations and missing settings.
When selected directories overlap, the deepest selected directory owns its
subtree in either input order. Hard links and other aliases of the same file
remain protected from retirement.
Source files are unchanged in either case. Saving refuses an existing file.
Pass `--replot-inventory inventory.plan` to reuse the saved inventory with
`plan` or `fill --replot`; the older `--replot inventory.plan` spelling also works.
Paths, public identifiers and
hostnames remain in the report, so review those before sharing it.

File names and extensions do not establish a format or deletion eligibility.
Supported PoS1 headers can become retirement candidates after rechecking the
same native files and parsed public header, including ordinary files currently
unloaded from the reader. A present loaded record must agree with those fields.
Proprietary PoS1 containers can also become candidates when
an explicitly selected installed reader reports consistent public plot metadata
for that exact native object. Filename and size alone are insufficient: native
identity, timestamps and the observed header bytes are pinned, and the reader's
plot public key and pool route must bind its reported plot ID. This identifies
the reviewed object without reconstructing old proofs or claiming its contents
are valid. Unknown files without that metadata, links, aliases and unreadable
or changed objects stay protected. Existing PoS2 files remain part of the
workload and are not PoS1 retirement candidates.

For Gigahorse, DrChia, separate reader hosts or manually declared capacity, use the [harvester resource guide](harvester-setup.md).

### Set a limit on early deletion

Use `--replot-delete-ahead off` to keep each old plot until its replacement is
ready. With `auto` (the default), the planner can delete old plots first if
the replacement needs their space or farming resources. A size sets an
explicit job-wide limit. This example caps early deletion at 200 GiB.

```bash
xchplot2 plan /disk-a/plots /disk-b/plots --replot-inventory inventory.plan \
  --harvester mixed-farm.json --compute off --devices cpu \
  --chia-root /home/farmer/.chia/test-farm --chia-executable /opt/chia/bin/chia \
  --replot-delete-ahead 200G --destination-temp on \
  --save-plan migration.plan --json
```

Check that the selected old files and the 200 GiB allowance match what
you intend to replace. To start that reviewed migration, run this separately.

```bash
xchplot2 fill migration.plan --compute off --devices cpu \
  --harvester mixed-farm.json \
  --chia-root /home/farmer/.chia/test-farm --chia-executable /opt/chia/bin/chia \
  -f FARMER_KEY -c POOL_ADDRESS
```

The review fixes the selected source files, replacement batches, destination
identities and resource assumptions. Inspect the old formats, k sizes, file
counts and allocated bytes alongside the new k size and member counts.
Physical bytes do not imply equivalent farming capacity, rewards or fees;
unavailable value estimates remain unknown. A smaller compressed file need
not use fewer farming resources.

### Limit a replot by directory or file count

By default the review selects every eligible old PoS1 file in the inventory.
Use repeatable `--replot-source-root ROOT` to select only exact inventoried
roots, or `--replot-exclude-root ROOT` to protect exact inventoried roots.
A root cannot be both selected and excluded. The complete inventory remains
in the review: excluded and unselected files still consume their declared
farming resources. Output limits such as `--max-groups` bound replacement
outputs; they do not bound old-file retirement.

For a bounded initial run, add `--replot-max-source-files N` or
`--replot-max-source-bytes SIZE`. These limits apply to ranked whole old
files, using their observed allocated bytes; a file that exceeds the remaining
byte allowance is skipped. The review reports selected and protected file
counts and allocated bytes. For example, pair `--replot-max-source-files 1`
with `--max-groups 1 --max-total-members 1` to bound both old-file retirement
and replacement work per destination, inspect the result, and save that review
for execution. A saved review's exact source list remains authoritative.

Replacement outputs retain the destination order in the review. Source mapping
first checks the reviewed construction and selected verification resource stages,
placing needed early resource or scratch-space release in the current batch
even when the source's own filesystem has a later destination. It then favors the same filesystem,
spreads allocated bytes across replacement outputs, and keeps reader workload
cohorts together when the active batch can hold them. Bootstrap sources are
mapped to the output that needs their space.
Every prefix must still pass the resource, scratch-space and early-deletion
checks. The fixed mapping governs retirement even when an independent later
output is constructed ahead of a delayed acknowledgement or missing drive.
Selection tries bounded alternatives when the ranked choice cannot fit the
early-deletion limit. A search-bound refusal does not establish that no feasible subset
exists. It permits no additional retirement; existing pending commitments and
used early-deletion allowance remain in the private journal.

`--replot-delete-ahead auto|off|SIZE` applies to a fresh replot. The preview
reports the allocated-byte limit and the saved plan carries it into execution.
In `auto`, the limit covers the old plots assigned to the three largest
replacement batches. The planner uses available resources first and selects
only whole old files when it needs to free more. With `off`, the planner
reports a batch as infeasible if it requires early deletion.

A size limits the allocated bytes of old plots committed to deletion across
all drives while their replacements are pending. This includes committed
deletions still in progress. The allowance survives a restart and becomes
available again as each mapped replacement is recorded ready. Deleting an old
plot is irreversible. The limit measures space on disk. Changes in farming
income require a separate estimate. Temporary space selected with `--temp-dir`
or `--temp-dirs` is construction scratch.

The 0.15.0 spelling `--reclaim-before-bytes SIZE` still works in scripts and
configuration files. A size of `0` means `off` with either spelling. An
existing job keeps its saved limit. If it exceeds the ceiling for the
command you run, the command stops before work resumes. Set the ceiling in
`[fill]` to cover both `fill` and `resume`, including `resume --policy-only`.
A setting in `[plan]` applies only to `plan`. You can also supply the ceiling
when repeating `--replot` on a destination.

**The 0.17.0 archive skips the configured ceiling on `resume`.** Check the
saved limit before unpausing, even with `--policy-only`. If it's too high,
keep the job paused. You can still pause or inspect a job with a lower
ceiling in place.
Use `xchplot2 status DIR` or `xchplot2 plan --metadata-only PLAN` to
inspect the saved policy.

External construction with an early-deletion allowance also requires a joint output and
scratch admission. The review and execution check the actual temporary roots,
filesystem sharing, full output/checkpoint reservations and outstanding deletion
commitments before claiming any source. An inadequate `--temp-capacity-bytes` or
unavailable scratch root refuses the deletion; credit cannot stand in for a
complete scratch grant.

When none of the selected filesystems supplies a durable directory identity,
use the `fill` command printed when saving a migration plan to carry its
scratch selection into execution. The private job remembers a destination-only
scratch policy. Repeat any separate `--temp-dir` paths when resuming.

Each batch must fit conservative output, construction, recovery and headroom
allowances. Execution checks actual available space again. A rename or
quarantine frees no capacity; open handles, snapshots or filesystem behavior
can delay its release after deletion. Extra free space does not enlarge the
reviewed replacement schedule.

### Validate replacement files

Every replacement must match its expected identity, memo and parameters and
pass bounded header, payload bounds and canonical chunk index checks before
publication. New reviews also save a SHA-256 fingerprint of the entire
encoded replacement. Optional full-proof verification samples the replacement
plots. The harvester and farmer must acknowledge a replacement under the
saved confirmation policy before it can authorize ordinary source retirement.

A newly saved review uses format v7. Before construction, the plan shows
the destination, assignment ordinal and member count. The JSON `path` is
`null` until there is a publication name. Completed files use the CNI group
name. You can rename a completed replacement within its reviewed destination.
`status` and `fill` find the group by its embedded identity. Keep the
harvester's plot directories up to date if you move it to a subdirectory.
If the replacement moves while a source is being retired, fill preserves
the source or its private claim. Leave the claim in place, let the harvester
load the replacement at its current path, then resume the same fill.

### Restore a replacement from backup

Put one intact copy in its reviewed destination. The filename and modification
time can differ. Make sure the harvester can load the file at its current path.

If the migration is still in progress, resume the same `fill`. Once it
finishes, `fill DIR` and `fill DIR --replot` use ordinary recovery. To
confirm a restored copy, run the saved migration review explicitly.

- For a direct job, follow the `fill --from-plan` command shown by
  `xchplot2 status DIR`. This usually selects `DIR/.xchplot2/grow-replot.review`.
- For an exported review, check `xchplot2 status --from-plan migration.plan`
  and run `xchplot2 fill --from-plan migration.plan`.
- If you activated a successor, use the file matching the active policy
  digest shown by status.

After the controller saves the last replacement receipt, you can finish
the handoff or confirm a restored file without the original plotting GPU
or compute pool. Keep the controller state, drives and Chia services
available. If a reader is temporarily unavailable, leave `fill` running
and it will retry.

Fill checks the entire file against the saved SHA-256 and waits for both the
harvester and the connected farmer to confirm the file at its current path.
It then saves the restored file's identity. You can interrupt this check and
resume it with the same command. If two copies match, the diagnostic names
both. Keep one in the selected destinations and move the other to your backup
location. If the bytes differ, the diagnostic identifies the file to replace.
If the destination drive is offline, reconnect it.

Older saved reviews remain readable. They retain their planned output names
and the original file's identity and timestamps. Reconnect the original drive
with the file untouched to resume that review. On some filesystems even a
rename changes the recorded timestamp. A historical review has no whole-file
fingerprint to authenticate a changed file or a backup. A filesystem
checkpoint can recover the old job if it preserves the recorded file
identity and timestamps. Otherwise keep the file, remaining sources and
job records, and review the remaining sources for a different destination.
If the installed reader cannot register a historical `.plot2`, keep it intact
and verify a `.gplot` copy in a separate reader directory.

### Sample full proofs before retirement

Set `--replot-verification sampled` during review to add bounded full-proof
checks for selected groups. It defaults to the first group only. Use
`--replot-proof-first-groups N` to check the first N groups and
`--replot-proof-every-groups N` to check every Nth group; a periodic value of zero
disables that part of the schedule. Group numbers are one-based across the
entire reviewed output order, including all destinations. A group is selected
if it belongs to the prefix or its number is divisible by the periodic value.
The schedule is saved and remains the same across interruptions. A sampled
policy must select a nonzero prefix or period. `--replot-verification strict`
requires full-proof samples for every new group. It still samples proofs;
it does not check every payload byte.

Each selected group must yield a valid complete proof within its challenge,
solver, CPU, memory and time budgets. A failed or exhausted sample stops the
replacement; it does not undo early deletion. Sampling does not inspect every
chain or prove every byte correct. Isolated check workers request lower CPU
and I/O scheduling priority when supported. These preferences do not replace
resource admission or impose service guarantees. Proof solving remains local.

### Confirm the harvester can farm replacements

The default `--replot-confirmation directory` checks the first published
replacement in each destination against the configured harvester and connected
farmer's completed plot synchronization. The exact path, plot identity, public-key
route, size, modification time and group membership must match. Later files in
that directory retain structural and selected proof checks, with fresh farming
service checks before retirement, without requiring a separate plot-list
acknowledgement for each file. Directory confirmation does not prove that every
later file has already reached the farmer.

Construction finishes and releases its scratch before waiting for the first
directory acknowledgement. Up to three outputs, including the active output,
can be under construction or awaiting confirmation. Independent later outputs
can proceed within that bound, with their complete output and scratch costs
reserved and all outstanding early-deletion debt charged together. Queued
outputs retain their identity, verification and publication state across a
restart. A confirmed output releases its pending slot after its mapped source
retirements and completion record are durable, so a healthy destination can
continue while another drive is absent. Sources still follow their mapped
replacement's retirement rules.

Temporary RPC failures, disconnects, synchronization and solver startup delays
retain the owned executor and its sealed outputs. They retry with bounded
backoff until services recover or the user cancels. Directory confirmation also
reconciles later published outputs periodically; a failed reconciliation stops
further retirement while bounded construction can continue. Identity,
configuration and policy mismatches require correction or revalidation and are
not retried as transient outages.

Select `--replot-confirmation file` for exact acknowledgement of every
replacement. This mode retries transient readiness failures and audits the complete
acknowledged prefix after construction or a synchronization-generation change.
Older saved reviews retain their original file policy.

Without an early-deletion allowance, the selected checks precede retirement of
mapped old files. With an allowance, they complete the batch after its authorized
early retirement. The target network must remain synced, active for PoS2 and
compatible with the replacement parameters. Before retiring a source, the
controller checks the replacement's strength against the active limit at the
full node's last transaction height. If the node cannot report its filter
schedule, the controller preserves the source. A group can register with a
harvester before its strength becomes eligible for challenges. Ordinary
plotting and offline plans can use strengths that become eligible later.

Matched peer observations bind the selected harvester, farmer, full node and
solver, using explicit reciprocal TLS identities for remote links. Other
receivers must fit their reviewed service reservations. Protected retirement
actions recheck service connections,
completed plot synchronization, pool route/difficulty and native file identities.
Completed synchronization can remain valid while services are idle. Imported
JSON cannot assert readiness. Missing capabilities or changed populations block
retirement.
Pause messages report bounded resource causes and declared margins; source-unload
waits identify the reviewed workload and reader route. These transient diagnostics
do not change journal authority or make `--status` a live service-health check.
An authorized pre-deletion still requires the live target network and the
saved confirmation policy's checks.
General service and configured public pool-route prerequisites apply before private
pre-deletion; exact new plot/key acknowledgement follows publication under the
selected confirmation policy. Missing or changed reviewed farmer/solver versions block execution
while network-only forecasts remain available.

### Keep the farm within its resource budget

Resource admission includes the old farm, completed replacements, construction,
verification and separate full-proof demand, under current and future filter
conditions. Retiring a plot does not release a foreign decoder's resident
memory or queued work. Telemetry restricts native admissions and interrupts
construction or verification work if protected headroom is lost. Construction
stops at recoverable boundaries and resumes through checkpoint recovery; already-running
native I/O must return before cancellation can be observed, and already-admitted
backend work may finish at its existing completion or timeout boundary. A paused
verification attempt restarts against the sealed replacement within its remaining
verification work allowance. Waiting and retry cooldown do not consume that
allowance. Telemetry does not stop or
reconfigure the farmer, harvester, remote solver or their services.
Migration chooses RAM and CPU allocations from current availability on fresh
execution, resume and safe construction boundaries, within the reviewed
envelope. An explicit `--max-host-ram`, `--workers` or offered compute limit remains a
cap. If a fresh reading shows a RAM shortage, the pause message gives
the shortfall, the available RAM and how much the step needed free at
that point. You can free memory or leave `fill` running. It resumes
automatically once readings stay within the limits. Retained checkpoints
keep their memory and storage requirements until recovery can proceed.
The reviewed envelope must also allow fresh observations after a restart while
conservatively retaining the original arrivals until their removal is confirmed.
The first complete target farming and full-proof cohort is reserved even when
no replacement exists, covering the services that must already be running.
An infeasible review requested with `--save-plan --json` still reports its
structured reasons and leaves the requested save path unwritten.

### Back up the migration and its recovery records

Keep the original `migration.plan` when one was exported, the private
`grow-replot.review` for direct jobs, any active reviewed successor, every private
`.xchplot2/grow-replot.plan` copy and any `.next` file, receipts and owned
temporary files.
New migrations also keep controller authority under
`$XDG_STATE_HOME/xchplot2/migrations/` (normally
`~/.local/state/xchplot2/migrations/`), or `%LOCALAPPDATA%\xchplot2\migrations\`
on Windows. Preserve this directory with the destination metadata. Once
established, it is required for recovery on the same host and user; destination
copies alone cannot replace a missing controller record. Returning drives are
reconciled against it, and conflicting or newer destination records require
inspection before recovery.
The private journal contains the seed and assignments from preparation onward.
New jobs keep local reader bindings, `receipt-N` and `completion-N` records,
and `stage-N.building` files with their construction sidecars under
`.xchplot2/replot-JOB/` in each relevant destination. Existing jobs retain their original top-level journals,
`.xchplot2-replot-JOB/` artifacts and `.xchplot2-stage-JOB-N.building` paths.
Source claims remain under `.xchplot2-retire-JOB/` in the source root.
Farm inventories and migration reviews exclude these private directories.
Capture a fresh inventory if an older catalog included private records or
unpublished stages. Only roots containing plot or opaque workloads enter
source supervision. Empty replacement drives and scratch paths have their
own resource mappings.
Before claiming a source, the journal binds its parent and the private claim
directory to their native filesystem and object identities. When persistent
directory handles are unavailable, `fill --replot` creates private
`.xchplot2-retire-*` markers in the source parent, the claim directory and
its removal workspace. Keep these markers with their original directories
when reconnecting storage or resuming a migration. The filesystem must
support private directories, hard links, atomic moves and directory sync.
If it cannot prepare the markers, the source remains at its original name.
Use `fill` without `--replot` on a destination with free space to build new
plots while retaining the originals. To retire a claimed source, the
migration moves it into a private workspace and atomically replaces it with
a marker bound to that source and job. It records a separate receipt after
the pinned source reports zero remaining hard links. Resume can finish from
the sealed source or the confirmed last-link receipt.
If interruption leaves only a replacement marker or an older journal's
replacement observation, retirement credit stays pending. Preserve the
journal and markers. If a backup hard link survived, move the original inode
back to the claim path in the error and resume. The active source also lists
its `claim_path` in `xchplot2 status PLAN --json`. A copy has a different
native identity. Without the original inode or confirmed last-link evidence,
the pending retirement requires inspection.
If either directory moved, restore the original directory to its recorded path.
An older pending retirement can acquire this binding while the exact reviewed
source is still at its original name. If the source has already been claimed or
removed without a saved binding, preserve the job and any claim for inspection.
If an older job lost both source names before recording its removal, preserve
the journal and locate the original claimed file before resuming.
Ordinary construction recovery files remain beside their output file, and
directory locks retain their existing paths.
Resume a direct job with `xchplot2 fill DIR`, or an exported review with
`xchplot2 fill --from-plan migration.plan`, using the active successor
in place of that filename after revalidation. Private state restores the keys.
Accepted local reader paths, adapter kind and profile selection are also saved
privately on the first destination when its metadata allowance has room.
On the same host and account, the job reuses those paths even if `PATH` or
`CHIA_ROOT` has changed. Both resume forms accept
explicit `--harvester`, `--farm-adapter`, `--farm-adapter-timeout-ms`,
`--chia-root` and `--chia-executable` overrides. If you start an exported
review on a machine without saved reader settings, select its original reader
with `--chia-executable FILE` or `--harvester FILE`. Set `--chia-root DIR`
if its data directory differs from the default. Supply any compute connection
options you used for the review. Work that needs a missing source, destination or retained scratch root
waits until it returns with the same native identity. Other independent batches
can proceed within the pending-output limit. If an unavailable drive holds a
retained checkpoint whose scratch grants cannot be read, potentially shared
scratch stays reserved and new construction may wait for that drive.
A source mismatch stops retirement while
preserving the claimed file for inspection. On Windows, a reader that holds a
source without delete sharing must unload it before the native claim can open.
Keep the reader's RPC service running. Recovery of a batch with durable
retirement progress can retain its previously validated metadata for those exact
now-unloaded native objects. A later opaque batch without previously validated
reader metadata must be loaded and freshly acknowledged before its own retirement
begins. Ordinary supported public headers can identify unloaded files directly.

### Monitor or pause a migration

Open `xchplot2 status --from-plan migration.plan --tui` to see how many
replacement groups have finished across all drives. Open **Farm** to find a
drive that needs attention. If the plotter is waiting for confirmation,
check that the harvester has loaded the new file and synchronized with
the farmer. Leave the files in place while the plotter retries.

For scripts, use `xchplot2 status --from-plan migration.plan --json`.
Compare `completed_farmable_replacements` with `replacement_groups`.
A drive can finish ahead of another, so the sequential receipt count
(`completed_replacements`) can be lower. Use `--verbose` for individual file
paths, including replacements completed while another drive was offline.
`awaiting_farming_confirmation` and `unconfirmed_outputs` count published
groups awaiting confirmation. `confirmed_pending_retirement` counts confirmed
groups still finishing retirement or recording completion.

If the last save was interrupted, `durable_phase` can be `complete` while
`replica_publication_pending` is still true. Follow `next_safe_action` to
finish saving progress on each drive. Wait for `migration-complete` before
switching to the ordinary farm plan.

Status separates the durable phase, completed receipts, retirement
states and used early-deletion allowance from current filesystem observations.
It shows exact active claim and replacement paths, pending replica publication
and the next safe action. It reports the selected verification policy and each
group's actual full-proof evidence separately; structural completion never
appears as a validated proof. It also distinguishes an active policy from a pending
successor, a stale reviewed boundary or a different active policy, showing both
the reviewed and current journal digests. By default, it does not contact
farming or compute services. Add `--live` for current service-readiness queries;
these queries do not establish why a previous process stopped.
Missing replicas are reported as incomplete observations. No journal found is
not proof that the job never ran; preserve remaining artifacts before recovery.

To follow an active migration, use `xchplot2 status --watch --from-plan migration.plan`.
If the coordinator updates its journal throughout an inspection, a one-time
status query exits with code 2. Its JSON reports `snapshot-changing` and
`inspection_complete: false`. The watch stays open and reports progress as
soon as it can read one consistent revision. If the drive holding the selected
review goes offline during a watch, reconnect that drive to resume the display.

If a drive disconnects while `fill` is running, leave the controller running
and reconnect the original drive at the same path. Other destinations can keep
working when they have everything they need. A returning drive keeps its pause
or drain setting. The final handoff waits for all reviewed drives and finishes
any pending journal updates. If the controller reports a conflict, preserve
both copies and check `status` before you retry.

Choose the command that matches how you started the replot.

| Task | Started with `fill DIR --replot` | Started from a saved review |
|---|---|---|
| Check progress | `xchplot2 status DIR` | `xchplot2 status -F migration.plan` |
| Stop at a safe checkpoint | `xchplot2 pause DIR` | `xchplot2 pause -F migration.plan` |
| Finish work already accepted | `xchplot2 drain DIR` | `xchplot2 drain -F migration.plan` |
| Continue plotting | `xchplot2 resume DIR` | `xchplot2 resume -F migration.plan` |

`-F` is short for `--from-plan`. Add `--destination DIR` to `pause`, `drain`
or `resume` to control one drive. Before taking a drive offline, pause it
and check `status` to confirm it has stopped. A replot keeps the drives listed
in its review, so you cannot detach one with `retire` during the replot.

Pause stops construction and retirement at safe boundaries. Drain lets
admitted work finish, including queued replacements and replacements owed
after early deletion. These can resume without waiting for the next
`--pace` interval. Controls persist across restarts. Status shows
the live coordinator, its wait reason, pending outputs, completed outputs per
destination and controller authority separately from the global receipt prefix.
Use `--policy-only` to change a saved control without starting a stopped coordinator.
For example, to clear both a drive pause and a farm pause, clear the drive
pause first with `resume --from-plan migration.plan --destination DIR --policy-only`.
Then run `resume --from-plan migration.plan`.

If a replot stops while draining, use `fill --from-plan migration.plan` to
finish the replacements it already owes, including those queued on another
drive. Use `resume` only when you want to admit new work again.

If drives saved different commands while disconnected, reconnect them and
check `status`. The stricter command stays in effect until you choose again.
The suggested `pause` resolves the conflict without starting work. At least
one original destination must be connected to save a new command.

After switching reviews, use the active review for `drain` and `resume`.
Even a drain can release paused work. You can still use the original review
to pause the job.

### Revise or revalidate a stopped migration

To review changed installed readers or resource declarations, stop the
coordinator, keep the original source and replacement objects, and save an
updated local profile separately. Generate a new review with that profile.

```bash
xchplot2 plan --revalidate --from-plan migration.plan \
  --harvester updated-farm.json --save-plan migration-successor.plan --json
```

Check the revised resource and verification settings. To continue the
migration with this review, run the following.

```bash
xchplot2 fill --from-plan migration-successor.plan --harvester updated-farm.json
```

Activation preserves any pause or drain. Once the new review is active, use
`xchplot2 resume --from-plan migration-successor.plan` to continue a paused job.
Check `status --from-plan migration-successor.plan` if you are unsure which file
is active. Choosing an earlier or still pending review leaves the pause in place.

Verification policy changes also require a saved successor: add
`--replot-verification structural|sampled|strict` and any sampled schedule to
the revalidation command. Execution and status cannot override a saved policy.
Older reviews without an explicit policy retain their original strict proof
requirement until a successor explicitly changes it. Completed groups and
already recorded full-proof results keep their actual evidence across policy
changes; selecting strict later does not relabel earlier structural completion
as a solved proof.

Revalidation audits every original inventory entry, exact claims, completed
receipts and sealed replacements, then refreshes reader observations and current
farming acknowledgements. Review covers current and remaining phases; decoder
residency or queues remain charged until fresh observations confirm unload.
The successor preserves the original keys, fixed output identities and layout,
selected native sources, completed receipts and early-deletion limit and used allowance.
Claimed or retired files retain their original identification; separate current
reader observations do not identify them again. Active opaque files must still
be loaded and freshly identified by the current reader.

A successor is bound to the exact stopped journal revision and any retained
unfinished construction checkpoint. If either advances before activation, save
a new review, even when the journal itself has not changed. Valid unfinished
checkpoints can be reviewed with a compatible engine build, compatible memory and
I/O grants, and their complete target and scratch reservations. Review leaves
the checkpoint and its scratch files intact. Empty bootstrap files, orphan tails
without a valid checkpoint and saved external work without its exact stage
target must first recover through the active review to a supported checkpoint
or verified boundary.

After activation, ordinary checkpoint progress can continue through that
successor; the original review cannot remove its policy. Further revalidation
uses the currently active successor. Preserve the original review because
completed receipts remain bound to its identity. Handoff and completed jobs need
status or ordinary recovery rather than revalidation. If activation is
interrupted before local defaults are saved, a profile with multiple reader
routes may need to be supplied explicitly once more.

New reviews can record a removal-compatible fingerprint for conventional Chia
configuration. Once the private journal has durable retirement intent, removing
that reviewed source directory from the reader's configuration is permitted.
Keep all replacement directories configured and preserve every other setting,
executable and service binding. Removing an ancestor of a replacement directory
is refused.
This also applies when the source and target share that configuration; fresh
target acknowledgements remain required. Directory additions are refused.
Native configuration rewrites may reorder keys or remove comments without
changing the other settings. Older reviews and unsupported configuration syntax
retain the exact-configuration requirement; keep or restore the reviewed
configuration to resume those jobs.

New inventories and reviews can record persistent native object evidence on
Linux Btrfs, ext4/XFS when native filesystem UUID and object-handle interfaces
are available, and local Windows NTFS. Linux tmpfs evidence covers only the same
live filesystem instance and cannot survive a reboot. This permits device
renumbering after a remount when the same source, destination and scratch objects
remain at their reviewed paths.
Recovery checks the recorded filesystem and object generations, immutable file
metadata and current physical storage sharing before using the reviewed resource
bounds. It does not grant additional capacity. Keep all recorded paths and owned
scratch files intact; explicitly selected temporary directories must belong to
the review. Older records and filesystems without this evidence still require
their original native device identifiers. A successor reviewed with unfinished
construction retains its exact checkpoint snapshot; after a remount, save a
fresh revalidation before its first activation.

### Finish a migration

After all replacements and retirements pass the final audit, the job publishes
ordinary `.xchplot2/grow-farm.plan` copies for new jobs, or top-level copies for
legacy jobs. Completed replacement files retain their
identities and fixed member counts; ordinary recovery never grows them.
An unfinished migration must finish through its active reviewed plan before
ordinary fill or extension can operate on its destinations.
Reassess any remaining legacy workload before extending a completed ordinary job.

[Command reference](../REFERENCE.md)
