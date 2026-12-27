# Manage a saved fill

For a saved `fill`, use any available destination directory to inspect the
**whole job**. Keep its `.xchplot2` records and the private state of the
account that started it. Replace `/mnt/farm/disk1` with your directory.

```bash
xchplot2 status /mnt/farm/disk1 --inspect
```

Read the diagnosis and suggested next action. If a drive or file is
missing, [check recovery options](troubleshooting.md#drives-files-and-space)
before changing the job.

| What happened | Next step |
|---|---|
| The terminal closed or the machine restarted | `xchplot2 fill /mnt/farm/disk1` continues the saved job with its keys. |
| You paused or drained work | [Resume the same scope](#pause-drain-or-resume-work), either the job or a destination. |
| The fill is still running | `xchplot2 status /mnt/farm/disk1 --tui` opens its dashboard. |
| Fill is waiting for host RAM | [Free memory and let it retry](troubleshooting.md#space-ram-or-workers-are-unavailable). |
| You want another machine to help | [Join the pool or check who owns the job](#use-another-machine). |
| You used `plot` or `batch` | [Use the saved manifest](plot.md#resume-from-a-manifest). |

[Change a limit](#change-a-saved-plan) · [Start a separate job](#start-a-separate-job-or-replace-an-unused-preview) · [Pause or drain](#pause-drain-or-resume-work) · [Missing drive](#recover-when-a-drive-is-missing) · [Relocation](#relocate-a-returning-drive)

## Change a saved plan

`fill DIR` with explicit options revises an ordinary job's future capacity,
free-space target, file and member limits, group size, strength, or harvester
assumptions. Extra destination paths add storage. `--update` and `--extend`
remain explicit alternatives. An expanded filesystem can be used without
adding another directory. `fill -r` retains the saved policy.

For an unused ordinary preview, choose a new filename with `--save-plan`.
You can discard the old exported preview after reviewing its replacement.
Once plotting has started, plan against a **destination directory** to include
completed and started work in the revision. Applying the new preview revises
the job. Replacing an exported file on its own has no effect on a running fill.

For example, to preview an 8 TiB capacity limit for a saved fill, use a new
plan filename.

```bash
xchplot2 plan /disk/plots --capacity-bytes 8T --save-plan resize.plan
```

Review the selected drives, existing reservations and space for new work.
To apply this change and continue plotting, run `xchplot2 fill resize.plan`.

Alternatively, revise future work directly. For example, this command
changes the group size, strength and eligible-group budget together.
Use this budget only if the harvester can handle it.

```bash
xchplot2 fill /disk/plots --group-members 8 --strength 3 \
  --farming-max-eligible-groups 2
```

Check the resulting job with `xchplot2 status /disk/plots`.

### Keep completed work when revising limits

Completed plots and started groups retain their identities and reservations.
If a group was using temporary space when the job stopped, keep its scratch
drive connected. When adding drives, include the original `--temp-dir` if
you specify new scratch paths. Keep `--temp-capacity-bytes` large enough
to finish the saved work. You can lower it once those groups finish.

A combined filename starts with `gplot-` and the plot group ID. For
example, the ending `-s02-m007-x00024-2026-12-02-19-30.gplot` means
strength 2, collection 7 and 24 members, published at 19:30 UTC on
December 2, 2026. If you supply a filename, xchplot2 uses it as given.

To check a saved fill after moving or renaming a completed group within its
destination, run `xchplot2 status DIR --inspect`. The writer matches the
embedded group ID, collection, parameters and memo to its saved assignment.
If two files match, the diagnostic names both. Keep the intended original
in the destination and preserve the other copy elsewhere before resuming.
Keep a `.gplot` suffix for readers that discover plots by extension.

When you add a drive or raise a limit, xchplot2 checks the new assignments
against files on every participating drive. If a directory is unreadable,
restore access and retry. If a group already exists, check which job it
belongs to. Renaming it won't change its identity.

If a destination fills while testing room for another group, an empty
`.gplot.partial` can remain. Status and resume exclude that file from the
pending and published group counts. Withdrawing its reservation releases
the empty private file.
Parameter changes start with later groups; resizing replaces only the unstarted
forecast. File and member targets may be lowered below existing work; that
stops future allocation while started files keep their original reservations.
A new byte cap must cover existing work and recovery records. Missing groups
also need room for the replacement and its checkpoint. If the last complete
disk usage is unknown, xchplot2 keeps the original allowance for that drive.
To lower it, restore the files or run `fill DIR --repair-only` first.
Updates do not delete or move plots.
Different parameter cohorts are assessed together under the current harvester
budget using their own service costs and shared physical resources. Additional identity
families may require a higher declared eligible-group limit; changing that
limit still requires the joint memory and response checks to pass. A calibration
for one plot shape cannot silently be reused for another shape. Infeasible plans
report required resources and, where the bounded search finds them, assessed
alternative settings with any remaining constraint failures. Suggestions do
not change the declared harvester automatically.

Select settings by name to produce previews without private plot keys.

```bash
xchplot2 plan /disk/plots --alternative memory,eligible-groups --save-plan resources.plan
xchplot2 plan /disk/plots --alternative capacity --save-plan capacity.plan
```

After reviewing your choice, use `xchplot2 fill --from-plan resources.plan`
or substitute `capacity.plan` to apply the other preview.

Resource names are `memory`, `eligible-groups`, `deadline`, `cpu-cores`, and
`lookup-workers`. Selecting a resource alternative explicitly changes the
displayed harvester declarations; provide those resources when farming the plan.
A lookup-worker alternative can also require a higher core budget, and its
additional reader-memory demand is reassessed.
Comma-separated selections are reassessed in order. The report shows the
original and selected file/member counts, resource budgets, required reader
memory and response bound. A selection that remains infeasible cannot be saved.
`capacity` keeps every declared harvester setting and lowers only the future
member cap, preserving completed plots and started reservations. It samples
across the allowed interval and refines above the best feasible cap, because
cache and file-layout changes can make feasibility nonmonotonic. The bounded
search reports the best cap it assessed and whether a larger feasible cap may
remain. The selected result receives a fresh complete assessment before saving.
Selected previews use the usual source-policy, native-directory and progress
checks when applied with `fill`.

### Submit or cancel a live change

During an active fill, requests and their results are saved on available
destinations belonging to the job. There is no required first destination.
The running fill reassesses a request at a safe checkpoint once all required
destinations are available. It applies the revision and continues only if the
checks pass. Repeating a request has the same effect as submitting it once;
editing a waiting request preserves compatible earlier changes.
Requests made on disconnected members are reconciled when the drives return.
Conflicting edits receive a field-specific refusal. `status` reports waiting,
applied, superseded, cancelled or refused requests and their reasons. A queued
request is not a promise of feasibility; refusal leaves the active fill on its
saved policy. To review additional space for an older job's recovery records,
press Ctrl-C in the running fill terminal and wait for the command to exit.
Preview the upgrade and check the extra space required on each drive.

```bash
xchplot2 plan /disk/plots --upgrade-job --save-plan upgrade.plan
```

To apply the reviewed upgrade, run `xchplot2 fill --from-plan upgrade.plan`.

The review takes nonblocking locks on every required destination, retains the saved
harvester and outer limits, and audits completed plots and started reservations.
It saves a preview; applying that preview publishes the upgraded allowance under
the normal writer fences. A busy coordinator must stop before this review can
finish. Metadata-only inspection remains available while it is running.
If an active checkpoint needs its original build, the recovery report gives
that build, target and quoted continuation/drain commands. Choose a trusted
original binary yourself, record drain intent if it supports that mode, then
use its shown `fill --resume` command to finish started files and repeat the
review. An original-build-only plan still needs that build's
supported upgrade/export path. Saved sealed/unsealed counts include unstarted
forecast and do not establish live checkpoint completion. These commands do
not run another binary automatically or discard unfinished construction.

Use `xchplot2 fill --cancel-update DIR` to cancel waiting changes on the
available drives. It leaves pauses, drains and applied changes in place.
If another process is applying a change, check `xchplot2 status DIR` before
retrying. Check again when disconnected drives return.

### Start a separate job or replace an unused preview

There is no whole-job cleanup command. A destination's `.xchplot2` can be a
private directory or a locator for records in the owner's account. These
records contain the seed, assignments and recovery information. Keep them
when retiring a job. For a separate job, use a new empty directory and your
plotting keys. An active PoS1 migration also needs its retirement receipts,
source claims and controller record. Use its
[revalidation procedure](replot.md#revise-or-revalidate-a-stopped-migration) to change the reviewed
resources or verification policy.

### Pause, drain or resume work

Use a directory in the job to identify it. Without `--destination` the
command affects the whole job. With `--destination` it affects only the
selected drive. A job-wide resume leaves a drive-specific pause in place.
Run `xchplot2 plan /disk-a/plots` to see which drives can take work.
If both the job and a drive are paused, the preview shows both commands
needed to resume that drive.

| Goal | Command |
|---|---|
| Pause the job at its next safe checkpoint | `xchplot2 pause /disk-a/plots` |
| Continue the paused job | `xchplot2 resume /disk-a/plots` |
| Finish started files on drive B, then stop there | `xchplot2 drain /disk-a/plots --destination /disk-b/plots` |
| Let drive B take new work again | `xchplot2 resume /disk-a/plots --destination /disk-b/plots` |

`resume` reports an active job or starts an idle one with the normal
execution defaults. To supply backend, workspace or temporary-directory
options for an idle job, use `resume --policy-only` to clear the pause
and then run `fill --resume` with those options. An active job picks up
the change at a safe checkpoint. You can record policy even if a saved
scratch disk is offline.

For a paused replot, run `xchplot2 status /disk-a/plots` and follow the
resume command for the affected job or drive. If you stopped a draining
replot while it owed a replacement, run `fill` on the saved job to finish
that work and keep the drain in place.

Available drives apply changes at the next safe checkpoint. Missing drives
show pending changes. If drives saved conflicting commands, reconnect them
and run `status`. The stricter command stays in effect. Follow the suggested
`pause` to keep the affected drive or job paused, then check `status` again.
You can repeat these commands without filling the policy request queue.

### Retire a missing or worn drive

**Retirement is permanent for this job.** To stop temporarily, use
[drain or pause](#pause-drain-or-resume-work). To detach drive B while
keeping its plots and recovery records, first check the job through a
healthy drive A with `xchplot2 status /disk-a/plots --inspect`. Confirm
the exact destination path for drive B before running this command.

```bash
xchplot2 retire /disk-a/plots --destination /disk-b/plots
```

On an idle job, `retire` can restart plotting to finish a partial file
before detaching the drive. Those plots work on testnet11 and will not be
valid on mainnet. Add `--policy-only` to record the request without
starting an idle job.

A missing destination can be detached, but its outstanding storage and
farming grants remain reserved until it returns and acknowledges
retirement under its native writer lock. Remaining members can spend
their existing grants. They cannot enlarge or reshape shared allocations
while that obligation is unfenced.
Status distinguishes requested retirement, detachment, acknowledgement and
reclamation. After reclamation, the retired metadata remains a fixed historical
record. `resume` never rejoins a detached destination. A fully retired job cannot
accept new members; plan a separate job for future allocation.

If the only drive online is retired, reconnect a current drive and run
`fill DIR` on that drive. `status DIR` on the retired drive can help you
identify the missing destination. Its saved history may be out of date.

Older v8 jobs can detach a missing member only when the retirement records fit
their existing metadata grant. This preserves every original allocation and
does not create new independent work or ownership-record allowances. If the
grant is too small, the command reports that retirement was not applied; restore
the original destinations for `--upgrade-job`, or retain the old job and review
a separate recovery job. Upgrade before losing a drive when possible.

### Inspect saved work

`xchplot2 status DIR` shows saved progress and the next action. On large
farms it groups running and completed drives so you can spot problems.
The command does not take writer locks or open plots for writing.

| To check | Run |
|---|---|
| Which groups are on disk and how many members are missing | `xchplot2 status DIR --inspect` |
| Each drive’s saved counts, writer and last update in local time | `xchplot2 status DIR --verbose` |
| Which workers are available now | `xchplot2 status DIR --live` |
| Progress during a long repair | `xchplot2 status DIR --inspect --watch` |

You can combine these options. During a replot, add `--verbose` for
individual replacement records. Use `--json` for scripts. With `--watch`
you get one JSON object per update.

To replace only missing groups from an ordinary saved fill, stop the
writer and run these commands on the original destination.

```sh
xchplot2 plan DIR --repair-only
xchplot2 fill DIR --repair-only
```

The optional preview lists missing members. The repair uses the original
group identities and membership, then stops even if the drive has room.
To spread the repairs over a day, add `--pace 1d`. An interrupted repair
can finish immediately, even if `status --inspect` shows the group as
pending and counts no missing files. If the unfinished group was **new**
work, `--repair-only` stops. Use `xchplot2 fill DIR --resume` when you’re
ready to finish that group and continue the saved fill. It may finish the
new group early to keep room for the missing groups.

If a drive stays paused, the command can restore other groups and exit
with code 4. Run `xchplot2 status DIR --inspect` to see what remains.
If a drive is offline, check the suggested command for each connected
drive. When the job keeps temporary space separate, you can use
`xchplot2 fill DIR --repair-only --allow-missing` to repair available
drives and exit with code 4. If drives may share temporary space,
reconnect them before starting repairs.
A normal `xchplot2 fill DIR` also resumes filling the remaining space.
For a replot, [restore the verified replacements](troubleshooting.md#a-plot-is-missing-or-damaged-on-a-connected-drive).

To wait for backups, run `xchplot2 pause DIR --destination DIR
--policy-only`. Other active drives keep their existing grants. Once the
destination writer has stopped, restore the original files. Run
`xchplot2 resume DIR --destination DIR --policy-only` to clear the pause
without starting new work. A rebuilt group keeps its original identity and
uses its new publication time in the filename. Status shows the actual path
of each located group.
An empty or truncated working file without a checkpoint stays in place when
you retire a destination. If it occupies the exact path needed to rebuild a
group, the diagnostic identifies the file to move aside before resuming.

### Rebuild a damaged group

Stop the writer. Use `xchplot2 verify FILE --full` to check proofs.
If you have a good backup, restore it. Otherwise, for a group from an
ordinary saved fill, name the damaged file explicitly.

```sh
xchplot2 plan DIR --repair-damaged FILE
xchplot2 fill DIR --repair-damaged FILE
```

The optional preview shows the backup path. **Fill moves the selected
file out of harvesting** and keeps it in the `.xchplot2` directory on
that same drive. Allow space for both files and the replacement's recovery
records. If the file-size limit is too low, raise it for the account
running `fill` or restore a backup. The command also restores missing
groups, then stops. If interrupted, check the original path and the backup
path.

- **Original still in place.** Check that it's the same file. Repeat the
  `--repair-damaged` command.
- **Original in the backup directory.** Run `xchplot2 fill DIR --repair-only`.
  Check the rebuilt plot before deciding what to do with the preserved file.

The header, memo and member count must match the saved assignment.
If the file can't be identified, the drive lacks a private backup
directory or there's too little space, preserve the original outside
the destination and use `--repair-only`. Keep the saved job and
unfinished construction files in place.

If [a whole drive is offline](#recover-when-a-drive-is-missing), reconnect it
before deciding which files to rebuild. For a replot, follow the
[migration recovery steps](replot.md#restore-a-replacement-from-backup).

### Inspect a saved plan

`status PLAN` checks that destination metadata belongs to the reviewed job.
For a fresh preview created and executed by older releases, use
`status --manifest FILE` if the preview cannot identify its running job.
`plan --status DIR` and `fill --status DIR` remain supported. Reports include
completed files and members, pending construction, remaining allowance,
unavailable destinations and a next action. Available filesystem space is
separate because directories can share it. Deep inspection needs enough
`--max-host-ram` for saved farm metadata, group indexes and checkpoint maps.
It can report a stopped construction with less RAM than a fill needs to resume
it. Each output inspection has a 30-second deadline. If a concurrent write
interrupts inspection, retry after the write finishes. Saved writer state is
not a live health check. Current local owner checks combine the held immutable ownership
record, exact process generation and a bound heartbeat. Remote or ambiguous
ownership remains unknown; a PID or recent timestamp alone does not establish
liveness. A stopped owner and a stale record left by a killed owner are reported
separately. These checks do not establish full payload integrity.

### Use another machine

For extra compute, leave `fill` on the machine with the drives. Run
[`xchplot2 compute join`](compute.md#start-the-pool-and-join-a-worker)
on the other machine. It needs no copy of the job, keys or plots.

For an **unfinished replot**, keep using the original controller and
account. Its [private migration records](replot.md#back-up-the-migration-and-its-recovery-records)
control which old plots can retire. A copy of a destination cannot grant
another machine permission to delete them.

To move an **ordinary fill** after a controller failure, first make sure
the original controller has stopped or can no longer write to any job
drive. A quiet dashboard or an old heartbeat alone cannot confirm this.

1. Preserve every destination, any scratch drives and the owning account's
   [private state](fill.md#locate-and-back-up-job-records). Keep a backup
   until you have verified the move.
2. Mount the drives on the new machine. Run `xchplot2 doctor DIR` as the
   account that will own the job. Check that it found your saved job.
3. Run `xchplot2 status DIR --inspect` and read **Controller recovery**.
   If a writer lock is held, check the original machine. Keep the lock
   files intact. Resolve any missing mounts or incompatible checkpoints.
   Follow [the relocation steps](#relocate-a-returning-drive) for a copy.
4. Run `xchplot2 fill --resume DIR` with all required members attached.
   Leave `--allow-missing` off. This checks the required drives and takes
   their writer locks before plotting. Plain `fill DIR` can continue an
   ordinary job on just the drives it can see.

### Check live services

Add `--live` to include read-only shared-compute and migration-service
diagnostics in the same report:

```bash
xchplot2 status /disk/plots --live --timeout-ms 5000
xchplot2 status migration.plan --live --harvester local-migration.json --json
```

`--timeout-ms` is the total time allowed for live queries in milliseconds
(`100..3600000`, default `5000`). For a complete farm service check, use
`--timeout-ms 180000` if the quick inspection runs out of time.
Reports distinguish saved intent, current observations, unavailable checks and
remaining unknowns, with the affected work and next action. Compute inspection
checks enrollment expiry and counts compatible accepting workers registered
with the job's selected brokers. On a running local fill, the coordinator
supplies its current enrollment, broker selection and requested generation
backend. A GPU-only fill counts workers offering GPU generation. JSON reports
the observation scope as `active-job`, `status-override` or `machine-settings`.
When the coordinator's selection is unavailable, the report identifies the
settings used for the observation. Resuming a fill can select different compute.
Inspection also reports workers that answered a
direct query after LAN discovery. A worker can answer before registering
with a dedicated or per-job broker. A worker registered at several brokers
counts once for each task kind that a compatible route accepts. Inspection
does not start services, acquire leases or import membership policies. Use a
direct `--compute-broker HOST:PORT` if discovery is unavailable. The live
query deadline includes hostname resolution. Exact task admission remains an
execution check. `--compute off` disables shared-compute inspection.

Migration service probes use an explicitly selected local `--harvester` profile,
explicit reader flags, or the executing job's private local bindings. Public
plans do not authorize executables. Before a private execution journal exists,
key-specific farming prerequisites remain unknown. A successful probe does not
grant permission to retire plots or replace the execution-time resource and
reader checks. Ordinary status remains offline unless `--live` is requested.

### Recover when a drive is missing

For new ordinary jobs, `fill DIR` continues work on available drives while a peer
is missing. Saved per-drive grants can cover growth beyond the initial forecast,
including another file, without republishing the whole job. These grants are
finite while a peer is missing. When all required writers are available and
retirement obligations are fenced, filling reassesses remaining capacity under
the saved limits.
Completion is recorded locally, and the coordinator waits for required peers to
return. Returning drives are checked before progress is merged and work resumes.
`fill -r --allow-missing DIR` performs available work and exits with status 4
while peers remain unavailable, even if the interruption occurred before the
first group was published. New shared reservations and policy changes
still require all remaining members and respect retained retirement obligations.
Legacy jobs retain their stricter recovery limits.
A mountpoint containing a different native directory is treated as unavailable.
If a drive is connected but a folder cannot be read, restore access to
the path shown. A plain `fill DIR` can wait for it when another member
of the job is available. If no member is readable at startup, restore
access to at least one and run the same command again. An explicit
`fill DIR --resume` checks all required drives unless you add `--allow-missing`.
Jobs that may have outstanding shared scratch grants require every original
writer to be available or durably retired before admitting fresh construction.
Available recorded transactions can finish within their saved grants. Enabling
temporary scratch on a job that did not reserve it requires `fill --update` with
the coordinator stopped and all required destinations available.

### Relocate a returning drive

If a drive appears at another path, supply the new path or discover it with
`--discover-drives`. Matching persistent directory identity lets the job use
that path without rewriting its saved policy. A running `fill` watches the
saved mount points and any requested discovery roots. Drives can return
one at a time, even if their mount points have changed places.
If two drives exchange mount points, check `status DIR --inspect` before
pausing or draining one. Use its current path with `--destination`.
If a path names both an offline member and a drive that moved there,
give the drives distinct mount points first. A new saved preview uses
the paths shown by `plan`.

A copied directory has a different identity and needs explicit relocation.
Drain a destination before copying it so its started files can finish.
Check `xchplot2 status DIR` for pending changes. Let them finish or use
`xchplot2 fill DIR --cancel-update` before copying.
On Windows, preserve file ownership and permissions when copying the job
directory with `robocopy OLD NEW /E /COPY:DATSO`.
Unfinished construction still requires its original files and scratch
directories; copying them changes their checked identities.
For an intentional copy or move to a new directory, keep the output and saved
job together, take the old path offline, then use `fill -r --relocate OLD NEW`.
Use the member path recorded in the saved plan for `OLD`. An automatically
discovered mount can retain an earlier member path. The new directory, another
existing member or `--manifest FILE` can locate the job. Keep the owning
account's protected records available when moving a farm with a public locator.
All members must be available after applying the relocation. Replacement
outputs are audited before the new location is saved.

If a queued update is holding up an interrupted move, reconnect all the
drives at their intended destinations. Check the update with `status DIR`.
To drop it, run `fill DIR --cancel-update` and then `fill DIR --resume`.
You can request the change again once the move finishes. Keep the saved
plans in place throughout recovery.

[Command reference](../REFERENCE.md)
