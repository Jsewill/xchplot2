# xchplot2 reference (`main`)

[README](README.md) · [Installation](INSTALL.md) · [Benchmarks](BENCHMARKS.md)

[Plotting and recovery](#plotting-and-recovery) · [Configuration](#configuration-and-argument-files) ·
[Groups and drive filling](#grouped-plotting-and-drive-filling) · [Shared compute](#shared-compute) ·
[Devices](#devices-and-cpu-workers) ·
[Benchmarking](#benchmarking) · [Memory](#memory-requirements) ·
[Disk-offload](#host-ram-and-disk-offload) · [Other commands](#lower-level-subcommands) ·
[Plotting controls](#plotting-controls)

## Plotting and recovery

To plot a single k28 file at the default strength of 2, supply your farmer
public key and one pool identity. This example uses a Plot NFT contract
address. Omit `-o` to write in the current directory, or add `-n 10` to make
ten files.

```bash
xchplot2 plot -f "$FARMER_PK" -c "$POOL_ADDRESS" -o /mnt/plots
```

| Option | Meaning |
|---|---|
| `-k`, `--k K` | 28 for farming (default); even sizes 18..26 for testing |
| `-n`, `--num N` | Number of independent output files; default 1 |
| `--group-members N` | Members per file, 1..65535; default 1 |
| `--compute auto\|off` | Use saved compute pool membership when present; default `auto` |
| `-s`, `--strength S` | Proof strength from 2 through `min(17, k - 3)` (default 2) |
| `-f`, `--farmer-pk HEX` | Required for a new plot. Farmer public key, 96 hex characters. |
| `-p`, `--pool-pk HEX` | Choose one pool identity. This form takes a 96-character hex public key. |
| `--pool-ph HEX` | Alternative pool identity for a 64-character hex puzzle hash. |
| `-c`, `--pool-contract-address ADDRESS` | Alternative pool identity for a contract address starting with `xch1` or `txch1`. |
| `-o`, `--out DIR` | Output directory; default current directory |
| `-d`, `--devices SPEC` | Select [GPUs and CPU workers](#devices-and-cpu-workers) |
| `-M`, `--max-host-ram SIZE` | Host-memory budget, such as `8G` or `512M` |
| `-t`, `--temp-dir DIR` | Temporary storage for spill or grouped construction |
| `-j`, `--workers N` | Shared plotting CPU budget for grouped construction |
| `-r`, `--resume` | Recover the saved job and skip validated completed files |
| `-i`, `--plot-index N` | Member index; must be 0 for single-member groups |
| `-g`, `--collection N` | Collection number (default 0). |
| `-S`, `--seed HEX` | Optional 64 hex characters for reproducible identities |
| `-v`, `--verbose` | Print additional worker and plotting details |

Supply the farmer key and one of the pool key, puzzle hash, or contract
address forms. See [plot indices and collections](#plot-indices-and-collections)
for the grouping distinction. Full help: `xchplot2 --help`.
Only k28 is valid for farming. Smaller sizes exercise construction, recovery
and proof validation in tests; their output is not farmable.

On a host that is short of RAM for the tier its GPU lands on, add
`--temp-dir <path>` to choose where the automatic disk-offload writes
(`--max-host-ram` to bound it explicitly, `--no-auto-spill` to turn it
off) — see [Host RAM and disk-offload](#host-ram-and-disk-offload).

Before plotting starts, `plot` saves the prepared identities and private keys
in an owner-only `xchplot2-job-*.tsv` manifest. It normally lives in the
output directory. If that filesystem cannot protect the manifest, xchplot2
prints its path under `$XDG_STATE_HOME/xchplot2/plot-jobs` on Linux
(default `~/.local/state/xchplot2/plot-jobs`) or
`%LOCALAPPDATA%\xchplot2\plot-jobs` on Windows. Each job keeps its own
manifest. Use `--manifest FILE` to choose a location that supports private
files.
If plotting is interrupted while preparing identities, rerun the original
command. Once the complete manifest has been saved, use `--resume`.

Repeat the same `plot` command with `-r`/`--resume` (or `--skip-existing`) to
recover its saved job, including when no `--seed` was supplied. In a shared
output directory, automatic resume checks the current user's saved manifests
in that directory and in account storage.
If several saved jobs match, select one with `--manifest FILE`. The original keys,
plot parameters, count, and output directory must match. The saved job selects
its plotting engine even if the machine's compute enrollment has changed.
Devices and memory settings can change. Resuming an unseeded job requires
its original manifest, whether selected automatically or with `--manifest`.
A fixed `--seed` can reconstruct missing manifests when used with the
original storage owner and plotting options. New grouped manifests identify
whether their seed was local or owner-scoped. An older grouped manifest in a
shared directory can leave its owner ambiguous. In that case, select the
original manifest path with `--manifest FILE`.
An ordinary run without `--resume` starts a new job.

Paths that pass through a directory link or junction followed by `..` use
the operating system's path rules. If an older build saved a job in a
different directory, use the destination recorded in its manifest to resume it.

Alternatively, resume directly from the saved manifest without repeating
the key or plot arguments:

```bash
xchplot2 batch /path/to/job.tsv --resume
```

Resume skips files after checking their header identity, memo, chunk index,
file bounds and publication. If syncing a destination directory fails after
a plot appears, fix the storage error and repeat the job with `--resume`.
On Windows, local NTFS uses write-through renames. On ReFS or a network
volume, resume needs write access to an ordinary plot to confirm a replacement
was flushed.
If a previous build reported a GPU error while writing
a file, use `xchplot2 verify FILE --full` to check a sample of its proofs.
If a saved job stops, `plot` and `batch` print a command to resume from its
original manifest, even in quiet mode. For grouped jobs, they show how many
requested files they confirmed complete in each collection. The resume
command keeps the selected devices, memory limits and construction options.
If you moved a finished group to a different drive, check that drive before
resuming. Resume looks for completed files in the recorded destination.
When an ordinary job loses its GPU, the suggested command selects
`--devices cpu` and keeps the host RAM limit. With
`--continue-on-error`, workers continue past per-plot failures. A worker
that loses its GPU stops claiming plots. Other selected workers can finish
the remaining queue. Manifest paths may
be double-quoted to include spaces, quotes, or backslashes; line breaks in
paths are unsupported.

Commands show concise results by default. `-v`/`--verbose` adds diagnostics,
assumptions and worker details; `-q`/`--quiet` suppresses informational messages.
Quiet mode retains command results, output paths, warnings and errors. JSON
reports retain their fields regardless of verbosity. Use `COMMAND --help`
for common options and `COMMAND --help-all` for the extended plotting options.
`xchplot2 --version` (or `-V`) prints the version and source revision without
loading configuration or initializing plotting devices.

An aggregate progress line updates after each plot completes:

```
[batch] progress: plot 3/10 done (30.0%, 2.41 s/plot avg, 0.000373 TiB/s, fully plotted in ~17s)
```

On a terminal it rewrites itself in place and is on by default; when
stderr is redirected it prints one line per plot and defaults to off.
`--progress` / `--no-progress` force it either way. The ETA is
plots-based (average s/plot × remaining), formatted as
hours/minutes/seconds when the estimate exceeds one hour.

`--tui` opens a terminal dashboard for `plot`, `batch`, `grow` and `fill`.
For a directory fill, run `xchplot2 status DIR --tui` in another terminal
to attach to an active local owner, even if the fill started with
`--no-progress`. The attached header shows when the plotting process last
updated the view. When that process is remote or offline, status shows saved
drive observations. A finished fill shows which target or limit it reached.
Add `--live` to request bounded service and compute
checks from status. `plan DIR --tui` lets you inspect the proposed layout.

The **Instrument panel** opens by default and arranges readings across the
terminal. **Farm explorer** provides a directory of views alongside the
selected view when space permits. Both layouts support the plotting and worker
dashboards and the interactive pool picker.

Press `t` to open Appearance. Use Up and Down to choose Layout or Theme, then
Left and Right to preview a choice. Enter applies it to the current session.
Press `s` to save it as your user default, or Escape to discard unsaved changes.
The same choices are available as `--tui-layout instrument|explorer` and
`--tui-theme auto|mint|amber|light|terminal|mono`. The automatic theme uses
mint for Instrument panel and amber for Farm explorer. Choose `light` for a
light background, `terminal` to keep your terminal's colors, or `mono` for
monochrome.

```bash
xchplot2 status /mnt/plots --tui --tui-layout explorer --tui-theme light
xchplot2 compute join --tui --tui-theme terminal
```

You can set `tui-layout` and `tui-theme` in `[defaults]` or a command section
such as `[fill]` or `[compute.join]` in your TOML config. Command-line values
override the config, which overrides the preference saved with `s`. Add `--tui`
to open the dashboard immediately. During an interactive foreground `fill`,
`grow`, `plot`, `batch` or `compute join`, you can also start with ordinary
output and press Enter on an empty line to open it. `--no-tui` keeps ordinary
output for the entire command.

Operations opens first. It shows elapsed seconds per newly published member,
members on disk, groups published, and recent deliveries. Its progress bar
says **complete** for a fixed target or **of member limit** for a capacity fill
with a known ceiling. A fill with no known total shows the observed counts.
Press Enter on a fill to see its forecast, observations, and full output path.
On a worker, Operations shows current work, the resources offered, and recent
activity. Press `2` there for the complete activity list. On a plotting host,
the header names the current plotting stage, the number of stages running
together, or the resource the plotter is waiting for. Press `1` for
Operations, `2` for Resources, `3` for Workers, `4` for
Plot activity or `5` for Farm. Tab cycles through these views. Resources
shows hardware readings and configured limits. Workers shows eligibility
and deliveries. Plot activity groups current stages under **In progress**,
explains blocked work under **Waiting** and lists assignments and publications
under **Recent activity**. Select an entry to see its reported timings,
destination or published path. Use the arrow keys to browse. Wide terminals
show the selected entry's details alongside the list. Press Enter at any
width to open a snapshot of the selected row. It stays still while the job
updates. Use Up/Down or Page Up/Page Down for long details. Esc or Enter
returns you to the same item when it is still present.

In Farm, press `d` for **Destinations**. Select a drive to see its observed,
missing and planned groups and members. The ledger labels counts from disk
inspection or saved progress. Press `o` for **Farm observations**. With a
harvester log connected, each source has its own 30-second window. **95%
within** shows the time by which 95% of its recorded lookups finished.
**Late** counts completions over their deadline. A dash means the reading
is unavailable. A quiet log with no completions and a log with no recent
data have distinct statuses. Enter shows the full source and storage scope,
sample counts, timing and any gaps in log coverage. The plotting terminal can
show 256 log sources. If an attached view runs out of room in its snapshot,
it reports how many sources are outside the lookup table. Other sections show
plotting I/O, reader readiness or calibration, and plan settings when available.
A saved job shows its recorded status and settings. On a worker, Activity
shows session totals and its event history.
Press `/` to filter the current view by name or detail, then Enter
to apply the filter. An empty filter shows all rows. Press `a` for the
commands to add a worker during a fill, `b` to find plotting pools and
`?` for keyboard help. In a foreground fill or worker, `q` hides the dashboard.
Press Enter on an empty line in the same terminal to reopen it on the same view.
On Linux, the on-demand and detach messages show the exact `kill -USR1 PID`
command you can run from another terminal to open the original dashboard. For
a separate observer, run the printed `status --tui` command. Ctrl-C in the
plotting terminal requests a cooperative stop. In an attached view either `q` or Ctrl-C
closes the observer. Esc backs out of details, help, or a menu and keeps
the dashboard open at the top level.
When stdout shares the dashboard terminal, the dashboard shows the latest
published path. Redirect stdout to a file or pipe to collect each path as soon
as it is published. JSON goes to stdout, and a shared terminal uses plain
output for JSON. Redirected stderr and terminals
with `TERM=dumb` use ordinary output. Use `--no-tui` to select it explicitly.
Set `NO_COLOR` to a nonempty value for a monochrome dashboard.

For grouped jobs, Operations shows seconds per newly published member from
command start through the latest durable publication. The rate includes waits
leading up to that publication. Members already visible at a final output
name when the job opens are inherited. Work recovered from a private
construction file counts when its output becomes visible. The recent rate
and remaining-time estimates use observed publication intervals. For an open
fill, Operations shows the remaining destination allowance. The final construction
JSON includes `new_durable_members`, `inherited_members`,
`first_new_publication_seconds`, `last_new_publication_seconds`
and `seconds_per_new_durable_member`. Those publication times are null until
new work reaches publication. Each construction summary also reports
`elapsed_seconds` from command start to that report and
`elapsed_seconds_per_new_durable_member`, which is null for an inherited-only
run. The final text summary reports the rate through the last new publication.
The construction reason and the RAM and scratch forecasts describe the last
construction choice.

Resources shows owner CPU and resident memory. On Linux it also samples
physical disks and interfaces and reads GPU activity where the driver
exposes it. Disk details include the controller's measured bulk service and
estimated available bandwidth when sampled. Identified PCI storage controllers
show the combined traffic through the selected disks and their negotiated
PCIe link. Disk and network rates include other traffic on the same devices.
[Linux block I/O counters](https://docs.kernel.org/admin-guide/iostats.html)

Workers shows registrations, free and eligible slots, admission waits and
deliveries validated by the owner. Select a delivery to see its size, worker
time, send time and owner receive time. These intervals can overlap. Farm
shows the selected harvester's recent completed lookup times when its log
is available, including eligible and zero-eligible challenges. A quiet
window leaves lookup latency unknown.

With `--harvester local`, an ordinary fill can use fresh completions from
the selected local reader to reduce new HDD work when lookups approach the
configured deadline. This operates with the dashboard open or closed.
The Farm view shows when normal disk concurrency is available and when the
controller is limiting I/O.

When another host farms a disk shared with the fill owner, forward that
reader's Chia log to a regular file readable on the owner. Bind it to the
affected fill destination with `--harvester-log DIR FILE`. Repeat the option
for each destination and reader. Each file must contain one reader's
messages with timestamps in the owner's local time. The Farm view shows a
separate 30-second lookup window for each file. A slow reader can defer
new work on its bound destinations and pace external-construction HDD I/O
on those filesystems and their known physical aliases.
Independent readers can continue work on separate drives. Known SSD
transfers keep their ordinary concurrency.

Combine these bindings with `--harvester local` when the owner also farms.
The local reader covers fill storage that shares a filesystem or physical
drive with an accessible plot directory in its Chia configuration. An
explicit binding can also name its configured log. The owner skips records
already present at startup or rotation. A quiet or missing log leaves lookup
pressure unknown. `--harvester PROFILE` supplies planning inputs.
Use the same bindings for `plan`, `fill --plan-only` and execution, including
when resuming a job. The fill command printed after saving a plan includes
the forwarded log bindings. A preview checks the destination declarations
without opening the logs. If a bound HDD goes offline, other available
destinations can continue.

Quiet mode suppresses automatic progress and plotting summaries. Explicit
`--progress` still enables progress; `--no-progress` does not disable verbose
details. `plot` writes each absolute output path to stdout after that
file is published or validated by resume, in completion order. Failed or
unstarted plots are never listed, and completed paths remain available if
a later plot fails. Exit status is 0 for completion, 1 for argument errors,
2 for an exception, 3 for per-plot failures, or 4 for unfinished work.
`-q` and `-v` are mutually exclusive.

The single-member batch engine writes to an exclusively created temporary file
in the output directory, flushes its original file descriptor, and atomically
renames it on completion. Concurrent writers use separate temporary
files. A writer can report a conflict if another process is publishing or
growing the same path. Resume checks the header identity, memo, chunk index,
and file bounds. For a saved `plot` job it also derives each group ID from
the private memo. If a memo has changed, restore the original job manifest
before resuming. A damaged payload or index can be regenerated when the
single-member header and memo still identify the requested plot. Resume can
use a verified, uniquely assigned group at its new location even when another
file occupies the previous path. When the requested group needs to be
written and another file occupies its path, xchplot2 preserves that file
and reports the conflict. Move it aside or choose an unused output name.
On Windows, if another program has a possible match open for writing,
let it finish and repeat the same resume command.
If `grow` has extended a completed group, `plot --resume` and `batch --resume`
preserve its members and can still reconstruct missing files in the same job.
Grouped construction normally appends `.partial` to a `.gplot` or `.plot2`
filename. For other output names, or when a working name exceeds the
filesystem's component limit, xchplot2 keeps the checkpoint under
`.xchplot2-work-<owner>/<requested filename>/` on the same destination.
Directory jobs also use this workspace when extending a published group,
so a filename chosen by the operator survives interrupted growth.
`<owner>` is the account's numeric user ID on Linux or security
identifier on Windows. In a shared destination, other accounts can look up
reserved filenames. Working plot data uses the destination's permissions on
FAT and exFAT. Job records that require private access stay in the account's
private state directory when the destination cannot protect them.
On a Windows share with a separate login, back up `%LOCALAPPDATA%\xchplot2`
as well as the working files. It records which filename index belongs to
your plotting account, so a restarted job can reopen its checkpoints.
Linux directories with case folding enabled also use this layout so alternate
spellings find the same checkpoint during construction. Older jobs resume in
`.xchplot2-work/`.
If that directory belongs to another account and a new plot could use the
same checkpoint, have its owner check the saved job before continuing.
An older sibling checkpoint whose name exceeds the limit under an alternate
spelling can require the original name from the manifest. A finished group
renamed to `archive.partial` or `archive.gplot.partial` may have the same
bytes as an older checkpoint awaiting publication. If the only matching
group has a checkpoint or reserved working name, the diagnostic shows its
path. If you renamed the finished file, move it to an unused `.gplot` name
in that destination and retry. For interrupted construction, resume the writer
with its original output name. Once complete, xchplot2 publishes the requested
name without copying the data or replacing an occupied file. On Linux filesystems without exclusive rename,
group publication uses a hard link and a user extended attribute to recover
the move after interruption. Use an owner-controlled or sticky output
directory on such mounts. Linux NFS clients need server-managed file locks
(`local_lock=none`). On Windows and on Linux NFS exports, keep the empty
`.xchplot2.directory.lock` in the plotting directory and allow every plotting
account to open it. A Windows writer on the storage machine coordinates with
writers using the same directory over SMB. If a reader keeps a previous
name open during growth, close that reader and resume the original command.
If the mount lacks the required locking or publication features, run the
writer on the storage server or choose another destination.
`grow` also removes the final name while extending a file.
Resume interrupted growth with `grow` on the original final path. Use the
saved `fill` job to change its reserved outputs. Independent plot filenames
can share an ordinary fill destination. A migration reserves its destination
for the saved job.
A first `Ctrl-C` asks active work to stop safely; a second aborts immediately.
GPU batch workers finish their current plot. A CPU worker can stop during
member generation and regenerate that member on resume. Grouped construction
can stop at a recovery checkpoint before the file is complete.

### Batch manifests

`batch` consumes the manifest saved by `plot`, or one prepared with existing
plot identities. Device, tier, memory, progress, and recovery options work
as they do for `plot`:

```bash
xchplot2 batch /path/to/job.tsv --devices gpu --resume
```

Ordinary single-member and raw manifests have nine whitespace-separated fields in this order:

```text
k strength plot_index collection format group_id_hex memo_hex out_dir out_name
```

`format` is `gplot-v2` for a single-member group (index 0), or `raw-v2`
for a temporary member consumed by the group assembler. `group_id_hex` is
64 hex characters; the member ID is derived from it, the index, and collection number.
`memo_hex` encodes up to 255 bytes (`""` represents an empty memo).
`plot --group-members N` and automatic shared plotting save `gplot-v2-grouped`
rows with a tenth field, the member count. This explicit format prevents older
binaries from silently treating a grouped job as single-member output. Grouped
rows start at index zero; `batch` selects grouped construction for that format.
Use a separate manifest for grouped rows when also plotting ordinary
single-member or raw rows. A manifest can use different supported k-sizes
and strengths.

On a fresh `batch`, each row writes its requested filename. With
`--resume`, a unique farmable group can be located under another name
on the same destination, including in a subdirectory. The reader checks the
group ID, collection, k, strength, memo and file structure and verifies the
group contains at least the requested number of members.
This applies to both generated and handwritten manifests. If several rows
request the same group identity, their distinct filenames select the intended
copies. Raw assembly members resume at their requested paths, where the
writer also checks the member index.

The Chia PoS 2.0 network uses k=28.
Legacy manifests with a testnet boolean and per-plot ID are rejected.
Memo and path fields accept double quotes, with backslash escapes
for quotes and backslashes. `out_name` must be a filename, not a path;
relative `out_dir` paths resolve from the working directory. Blank lines
and `#` comments are ignored. Invalid rows are rejected before plotting.
Choose distinct paths for the manifest, plot files, and their working files.
Alternate spellings of one filename, including a DOS 8.3 alias on a volume
that assigns short names, conflict before any row starts plotting. When a
short name could be assigned to another row, choose a different filename.
Comparing ambiguous new names can briefly create a directory in their
destination or its nearest existing parent.
Each output reserves its `.partial` checkpoint. Grouped outputs also reserve
their `.external` checkpoint directory and `.external.retired-*` siblings.
Leave `.xchplot2-work` and `.xchplot2-work-<owner>` for xchplot2 when
choosing plot and manifest paths. Linux also uses temporary index directories
named `.xchplot2-index-` followed by six ASCII letters or digits.
Prefer the automatically saved manifest for recovery; see
[Security](SECURITY.md) before sharing manifests containing private keys.

An earlier GPU batch implementation could write fragments using a previous
row's k-size or strength while recording the requested values in the header.
If you used a mixed grouped GPU manifest with that version, run
`xchplot2 verify FILE --full` on every completed output and check for a
positive full-proof count. Affected files can pass the ordinary quality
check. Resume can also accept their headers or publish an already assembled
checkpoint. To recover a failed, interrupted, or uncertain row, copy it
into a manifest and change only its output directory to a fresh, empty
directory outside the harvester's plot directories. Run `xchplot2 batch`
on the new manifest and verify the result with `--full` before replacing
the old file.

## Grouped plotting and drive filling

These commands are included in normal Linux Cargo, CMake and container builds,
and in experimental native Windows CMake builds. Group construction needs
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
See the [Windows installation guide](INSTALL.md#windows).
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

By default, the selected devices share three quarters of the RAM remaining
after any automatic broker/session reservation. Lower saved offer limits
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
    -f "$FARMER_PK" -c "$POOL_ADDRESS" -o /plots
```

`-n` always counts files; `--group-members` counts members within each file.
The normal private job manifest and `plot --resume` / `batch --resume`
interfaces retain the prepared identities. New unseeded jobs get fresh keys.

### Choosing destinations

For a fresh ordinary job, pass the parent of your mounted drives. If
`/mnt/farm/rack/disk-a` is a mount directory, the following commands
select it along with the other eligible child mounts below `/mnt/farm`.
The preview names the selected directories. If the parent contains data
mounts but none is eligible, the command reports the problem. Use
`--directory-only` to choose the parent itself. A directory with no
mounted drives below it is a single destination.

```bash
xchplot2 plan /mnt/farm
xchplot2 fill /mnt/farm -f "$FARMER_PK" -c "$POOL_ADDRESS"
```

When several destinations are supplied for an ordinary new job, `plan` and
`fill` can start on drives with room above `--leave-free`. They name each
skipped full drive. Supply that path alongside a saved member when space
becomes available to preview adding it. Existing members keep their recorded
identity and grants. A saved job or preview keeps its reviewed destination
list when another drive appears under the same parent. Any member directory
selects the whole saved job.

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

Discovery reads the operating system's mount list. To write into ordinary
subdirectories such as `/mnt/farm/rack/disk-a/plots`, pass those exact paths
to the command or use a path list. Entries supplied with `--paths-from` or
`--paths0-from` always name exact directories. You can also set `discover-drives` or
`paths-from` in the `[fill]` section of your
[configuration file](#configuration-and-argument-files).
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

`plan DIR...` and `fill --plan-only DIR...` perform the same read-only preview.
They need existing destination directories but no keys. Previewing without
`--save-plan` creates no files or locks and starts no compute services.
The default report summarizes the destinations, planned files and members,
storage allowance and intended harvester. `-v` adds model assumptions and
resource details; `--json` emits the machine-readable report. An infeasible
layout reports its reason and exits unsuccessfully. `--help` shows the common workflow;
`--help-all` includes recovery, tuning and shared-compute options.

When local selection finds only CPUs, a preview checks whether available
host memory can hold one producer and one destination workspace. This
also applies to automatic device selection. When a compute pool can
supply workers, `local-insufficient` keeps that option open.
An explicit `--max-host-ram` can lower the local budget.
For local-only work, an insufficient budget returns an unsuccessful status
even when the farming layout fits. A fresh `fill` checks that budget before
saving its job plan. JSON reports the layout in
`farming_feasible` and the RAM check in `construction_ram`. A value of
`minimum-fits` leaves live headroom, scratch, and final admission to `fill`.
GPU and remote execution, and recovery of started groups, report `unassessed`.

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
and its grants are checked during execution. Use `-v` to compare observed
construction policies or look at `completion_forecast` in JSON.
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

To execute a reviewed layout, save a plan without private plot keys:

```bash
xchplot2 plan /disk-a/plots /disk-b/plots --save-plan farm.plan
xchplot2 fill farm.plan -f "$FARMER_PK" -c "$POOL_ADDRESS"
```

`--save-plan` also works with `fill --plan-only`. It creates only the requested
plan and refuses to overwrite an existing file. The plan contains the
resolved harvester inputs, initial assignments, destination identities, quotas
and fill policy, with no plot keys. `plan farm.plan` inspects it without
plotting; `-F FILE` or `--from-plan FILE` is an explicit alternative for either command.
Execution preserves those assignments and checks the current storage,
available space and joint farming workload before creating the private job.
The reviewed capacity must still be available; additional free space does not
enlarge its quota. Execution options such as plotting RAM, workers and scratch
may change. Different layout inputs, destination identities or source policy
require a new review. For new ordinary jobs, construction progress alone does
not invalidate a preview: execution checks the current committed work and
reassesses the remaining proposal under the reviewed limits. New previews and
job recovery require matching plan schema, farming model, key derivation and
numeric representation. New construction checkpoints have their own format,
algorithm and representation checks. Legacy plans and checkpoints retain their
original-build requirement.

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
[replot scan](#replacing-an-existing-farm) includes configured directories
by default.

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

JSON reports and saved profiles represent UTF-8 paths as strings. On POSIX,
a path containing invalid UTF-8 is represented as `{"bytes_hex":"..."}`.
The hex covers the entire native path. For example, the UTF-8 name `ÿ`
is a string. A name consisting of the single byte `0xff` is `{"bytes_hex":"ff"}`.

To **start a new fill**, supply the farmer public key (`-f`) and exactly one
pool identity. Choose a pool contract address (`-c`), a pool public key
(`-p`), or a pool contract puzzle hash (`--pool-ph`). A preview needs no
plotting keys. When you resume an existing job, it restores its keys. The
plotter generates the seed automatically. Use `-S "$SEED"` for reproducible
identities.

```bash
xchplot2 fill -f "$FARMER_PK" -c "$POOL_ADDRESS" -- /disk-{a,b}/plots
# Continue the entire job through either member, without repeating keys or paths:
xchplot2 fill /disk-b/plots
```

`fill` always plans a farming layout, including with an explicit
`--group-members N`. Omit that option or use `auto` for
[automatic group sizing](#farming-layout). Files start at index zero; the planner assigns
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
uses a regular-file hard link to publish its locator. Resume with the member directory or
the saved plan path printed by `fill` using the account that owns it. New jobs store shared
storage settings and the resolved farming configuration once within each copy; the
capacity allowance includes recovery files and space for their replacements.
Keep these files with the outputs; the seed derives private plot keys
and must not be shared. It is not a wallet seed. A temporary
`.xchplot2/grow-farm.plan.next` may remain after interruption; keep it for recovery
too. New farming plans record their creating build as provenance and can resume
completed ordinary groups with a build supporting their metadata layout,
plan schema, farming model,
key-derivation identity and numeric representation. New in-progress checkpoints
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

`plan --metadata-only PLAN` reads a saved plan without private plot keys, and
`plan --metadata-only --manifest FILE` reads one private job copy. This mode
reports saved assignments and compatibility without probing destinations,
starting services or inspecting construction checkpoints. It can inspect a
supported legacy plan from another build without making that plan executable.
The report does not establish current availability or farming readiness.
Plan and metadata reports label layout counts as forecasts or fixed assignments.
Saved target counts (`admitted_files` and `admitted_members` in JSON) can grow
beyond an original forecast. Status reports completed observations separately.
Metadata-only inspection reads the supplied record; refresh a preview with
`plan` to include validated local progress before inspecting that preview.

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
the job is idle; if a coordinator is already running, it shows that job's status.
Explicit future-policy options request a [revision](#revising-a-running-fill).
Use `--no-resume` when an existing job should be an error.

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

To add another destination, preview it together with any existing member,
then explicitly extend the job:

```bash
xchplot2 plan /disk-b/plots /disk-c/plots --save-plan expansion.plan
xchplot2 fill expansion.plan
```

The preview includes all saved destinations. Completed and started files keep
their plot identities and membership reservations; the new layout must fit the combined farm's CPU,
memory, storage and response limits. An expansion can be infeasible even when
the new disk has room. The assessment covers plots belonging to this job;
unmanaged plots consume disk space but their farming workload is not modeled.
`fill --extend /disk-b/plots /disk-c/plots` requests an expansion directly.
All original destinations must be available for expansion. A new revision is
saved across the members before new plotting starts; interrupted publication
is completed with ordinary `fill -r`.

Use `--discover-drives DIR` (also called `--mounts-under`) to require
discovery at or below a directory. You can repeat it or combine it with
explicit destinations or `--extend`.
Use `-v` to see why a mount was skipped. A selection with no eligible
destinations is an error.

```bash
xchplot2 plan --discover-drives /mnt/farm --save-plan farm.plan
xchplot2 fill /existing/plots --discover-drives /mnt/new-drives
```

### Revising a running fill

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

```bash
xchplot2 plan /disk/plots --capacity-bytes 8T --save-plan resize.plan
xchplot2 fill resize.plan
xchplot2 fill /disk/plots --group-members 8 --strength 3 \
  --farming-max-eligible-groups 2
xchplot2 status /disk/plots
```

Completed plots and started groups retain their identities and reservations.
A combined file uses the cpos plotter's naming convention. For example, in
`gplot-<group-id>-s02-m007-x00024-2026-12-02-19-30.gplot`, the ID belongs
to the plot group, `s02` is strength 2, `m007` is collection 7 and `x00024`
means the file contains 24 members. The timestamp is in UTC. If you supply
a filename, xchplot2 uses it as given.

To check a saved fill after moving or renaming a completed group within its
destination, run `xchplot2 status DIR --inspect`. The writer matches the
embedded group ID, collection, parameters and memo to its saved assignment.
If two files match, the diagnostic names both. Keep the intended original
in the destination and preserve the other copy elsewhere before resuming.
Keep a `.gplot` suffix for readers that discover plots by extension.

If a destination fills while testing room for another group, an empty
`.gplot.partial` can remain. Status and resume exclude that file from the
pending and published group counts. Withdrawing its reservation releases
the empty private file.
Parameter changes start with later groups; resizing replaces only the unstarted
forecast. File and member targets may be lowered below existing work; that
stops future allocation while started files keep their original reservations.
A hard byte cap must still cover committed work and recovery metadata; a
refusal reports the required allowance. Updates do not delete or move plots.
Different parameter cohorts are assessed together under the current harvester
budget using their own service costs and shared physical resources. Additional identity
families may require a higher declared eligible-group limit; changing that
limit still requires the joint memory and response checks to pass. A calibration
for one plot shape cannot silently be reused for another shape. Infeasible plans
report required resources and, where the bounded search finds them, assessed
alternative settings with any remaining constraint failures. Suggestions do
not change the declared harvester automatically.

Select those settings by name to produce a plan without private plot keys:

```bash
xchplot2 plan /disk/plots --alternative memory,eligible-groups --save-plan resources.plan
xchplot2 plan /disk/plots --alternative capacity --save-plan capacity.plan
xchplot2 fill --from-plan resources.plan
```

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
Then use:

```bash
xchplot2 plan /disk/plots --upgrade-job --save-plan upgrade.plan
xchplot2 fill --from-plan upgrade.plan
```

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

`fill --cancel-update DIR` cancels waiting policy requests. Local plotting
controls remain in force until an explicit control changes them. A refused request can be
replaced by another `fill`; committed revisions cannot be cancelled.
Use `plan` to review proposed changes without submitting them.

There is no whole-job cleanup command. A destination's `.xchplot2` can be a
private directory or a locator for records in the owner's account. These
records contain the seed, assignments and recovery information. Keep them
when retiring a job. For a separate job, use a new empty directory and your
plotting keys. An active PoS1 migration also needs its retirement receipts,
source claims and controller record. Use its
[revalidation procedure](#replacing-an-existing-farm) to change the reviewed
resources or verification policy.

Control either the whole job or a destination with these commands:

```bash
xchplot2 pause /disk-a/plots
xchplot2 drain /disk-a/plots --destination /disk-b/plots
xchplot2 retire /disk-a/plots --destination /disk-b/plots
xchplot2 resume /disk-a/plots
```

`pause` stops at the next safe checkpoint. `drain` finishes started files without
starting another. `resume` allows paused or drained work to continue and starts
an idle job, or reports the running fill. It uses the normal execution defaults; use
`fill --resume` to supply backend, workspace or temporary-directory options.
Add `--policy-only` to record intent without starting an idle job, even if
a saved scratch disk is offline. A destination pause or drain remains in
force until that destination is resumed.
Available drives honor controls at the next safe checkpoint even while other
destinations are missing; unavailable destinations show pending intent. Controls use
a compact causal snapshot, so repeated actions do not fill the policy request
queue. Concurrent conflicting actions remain restricted until the drives are
reconnected and an explicit action resolves the affected scope.

`retire` removes a destination from required membership while preserving its
plots and recovery records. Available started files finish before detachment.
A missing destination can be detached, but its outstanding storage and farming
grants remain reserved until it returns and acknowledges retirement under its
native writer lock. Remaining members can spend their existing grants; they
cannot enlarge or reshape shared allocations while that obligation is unfenced.
Status distinguishes requested retirement, detachment, acknowledgement and
reclamation. After reclamation, the retired metadata remains a fixed historical
record. `resume` never rejoins a detached destination. A fully retired job cannot
accept new members; plan a separate job for future allocation.

Older v8 jobs can detach a missing member only when the retirement records fit
their existing metadata grant. This preserves every original allocation and
does not create new independent work or ownership-record allowances. If the
grant is too small, the command reports that retirement was not applied; restore
the original destinations for `--upgrade-job`, or retain the old job and review
a separate recovery job. Upgrade before losing a drive when possible.

`status DIR` reports saved progress without opening plots for writing or
acquiring construction locks. New jobs use each drive's durable progress record,
including its observation time and last writer state. `--watch` repeats the
report. Use `xchplot2 status DIR --inspect` to check which files are
present now. It also reports the number of missing sealed files and their
member count. On the original destination, a normal `xchplot2 fill DIR`
can rebuild missing ordinary groups with their saved identities and
membership. To wait for backups, run `xchplot2 pause DIR --destination DIR
--policy-only`. Other active drives keep their existing grants. Once the
destination writer has stopped, restore the original files, then run
`xchplot2 resume DIR --destination DIR`. A rebuilt group keeps its original identity and uses its new publication
time in the filename. Status shows the actual path of each located group.
An empty or truncated working file without a checkpoint stays in place when
you retire a destination. If it occupies the exact path needed to rebuild a
group, the diagnostic identifies the file to move aside before resuming.

Inspection checks publication identity, membership and construction records.
Use `xchplot2 verify FILE --full` to check proofs. If a published file is
damaged or belongs to another job, stop the writer and preserve that file
outside the destination before running `fill DIR` to rebuild it. Keep the
saved job and unfinished construction files in place. If a whole drive is
offline, restore the original drive. An available member can continue the
job under its saved grants. Reviewed replot migrations follow their own
journal and recovery controls.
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
Jobs that may have outstanding shared scratch grants require every original
writer to be available or durably retired before admitting fresh construction.
Available recorded transactions can finish within their saved grants. Enabling
temporary scratch on a job that did not reserve it requires `fill --update` with
the coordinator stopped and all required destinations available.

If a drive appears at another path, supply the new path or discover it with
`--discover-drives`. Matching persistent directory identity lets the job use
that path without rewriting its saved policy. A running `fill` also rescans its
requested discovery roots for missing members and reconnects matching identities.
A copied directory has a different identity and needs explicit relocation.
Drain a destination before copying it so its started files can finish.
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

### Growing an existing group

```bash
xchplot2 grow /plots/example.gplot --max-members 8
```

`grow` requires an existing ordinary v2 group file and recovers interrupted
construction before extending it. It reads the file's identity and parameters;
keys are unnecessary. `--max-members N` is the desired total membership, with
a maximum of 65535. Capacity and construction limits can stop growth earlier.
If several additions are ready, request their final membership in one command.
For example, growing a 72-member file to 74 lets the plotter publish both
additions in one rewrite when they fit the RAM and capacity budgets.
Incremental growth reads existing chunks during sizing and encoding. Separate
requests for 73 and 74 each require a rewrite. `--batch-members` can also
limit how many additions fit in one rewrite.
Use `plot` to create a new named job, or `fill` to manage a directory layout.
On Linux, use `cp --reflink=never` when making a copy to grow. Growth refuses
extents reported as shared. A filesystem that cannot report sharing needs
enough free space to copy the existing file and keep its recovery workspace.

After growth, run `xchplot2 verify /plots/example.gplot --full` to check
proofs in the updated file. Saved fills and `batch --resume` can locate a
renamed group by its contents. A fresh `batch` uses the filename in each row.

### Construction and recovery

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
A fresh `--construction external` job needs `--temp-dir PATH` or permission
to use destination scratch. Both `plan` and `fill --plan-only` check that choice.
Incremental growth and external construction can reserve space with ordinary file
writes when a filesystem lacks native preallocation. The additional writes can
increase plotting time. If a forced merge cannot reserve its workspace, use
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
also measures delivery from its workers. See [Shared compute](#shared-compute).

When automatic construction admits a fresh group in one incremental batch,
the members stay in RAM and the plotter writes the final file directly to the
destination. With pooled compute, the plotting host can hash completed compact
members in order while other members arrive. The hash cache uses the same RAM
grant as the batch.

Repeat `-t`/`--temp-dir DIR` to offer scratch on additional filesystems, or use
`--temp-dirs /scratch-a /scratch-b`. End a multi-directory list with another
option or `--`; destinations after `--` are positional arguments.
If a saved scratch drive goes offline, automatic construction can start fresh
groups in-file. It keeps the saved scratch policy for when the drive returns.
An external checkpoint must reopen the original scratch data. A missing drive,
or another drive mounted at the same path, cannot supply that data.
To insist on fresh external construction, restore the original drive or
select other disk scratch for new work with `--temp-dir`.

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
When you request external construction for a new job, `plan` and `fill` check
that the scratch directories exist and that any destination used for scratch
matches the selected media policy.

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

The external packer copies adjacent encoded chunks together and appends their
lengths to the group index in batches. On Linux, an independent output HDD
can start writing completed ranges while the plotter prepares the next chunks.
The packer aligns these writes to page boundaries so appending the next chunk
can proceed while the disk is busy.
The packing checkpoint synchronizes the output and index before releasing
consumed scratch.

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

### Farming layout

For a new k28 farm, `plan` and `fill` aim for **72 members per file** on an
uncalibrated HDD or an unidentified drive. They can use 71 or 73 to fit the
drive. On a detected SSD, including NVMe, automatic sizing compares group
sizes using the storage and harvester estimates. A short final group, a tight
replot opening, or a storage or farming limit can call for fewer members.
The preview tells you when the file count or eligible-group limit leaves space
unused. To choose a different maximum yourself, use `--group-members N`.

To tune the size for your harvester, measure plots at two or more different
group sizes. HDDs and unidentified drives use the sampled range in place of
the 71–73 preference. Solid-state drives compare widths against the modeled
farming limits and objective, including widths outside the sample. The preview
shows when it extrapolates. Even a sample at a single size can inform lookup
costs. A saved job keeps its recorded layout when you resume it.
Use the same or a newer xchplot2 build to run a newly saved plan.

On a new job, `fill` rotates collections among files on each physical drive.
By default the planner spreads collection numbers across the farming filter.
To write up to 50 files per HDD, starting at `m001` on each, use one
destination directory per drive:

```bash
xchplot2 fill /mnt/hdd1 /mnt/hdd2 -f FARMER_KEY -p POOL_KEY \
  --collection 1 --max-groups 50
```

The files on each drive use `m001`, `m002`, and so on, up to `m050` if space
and farming limits allow. All members inside one file share its collection.
Several directories on the same physical drive share a sequence. Distinct drives
can reuse numbers because they have separate group-ID families. After `m255`
numbering wraps to `m000`. Saved jobs retain their recorded assignments,
including jobs created with a fixed collection by 0.15.0. For a standalone
`plot`, `--collection N` still selects the collection for every requested file.

The plotting machine's RAM, GPU speed and temporary disks determine how to construct that layout.
The planner models the harvester using the destination's physical-resource topology and the CPU
and cache capacities in the declared farming profile. The default preview
reports the profile's source, CPU and memory allowances and initial file counts.
`--verbose` adds response estimates, assumptions, detected configuration,
identity families, resource sharing and workload estimates.
For measured construction and lookup costs at 71, 72 and 73 members, see
[grouped plots on HDDs](BENCHMARKS.md#grouped-plots-on-hdds).

File sizes are estimates: compressed output can be slightly larger or smaller,
and a small difference can decide whether one more whole member fits. Filling
checks actual storage use before admitting more work. Temporary construction
and recovery space is a separate allowance, so it can limit filling even when
the final files would fit.

Use `--harvester local` when plotting on the intended harvester, or
`--harvester FILE` to use a profile from another machine. To transfer a profile,
export it on the intended harvester and copy it to the plotter:

```bash
# On the intended harvester; no destination or plotting keys are needed:
xchplot2 plan --harvester local --save-profile harvester.json
# Copy harvester.json to the plotter, then review its destinations:
xchplot2 plan /disk-a/plots --harvester harvester.json --save-plan farm.plan
xchplot2 fill farm.plan -f "$FARMER_PK" -c "$POOL_ADDRESS"
```

`--save-profile` refuses to overwrite an existing file and needs no destination.
It also works alongside an ordinary destination preview, including explicit
farming overrides in the reusable export. A saved plan already contains its harvester profile; execution
does not need the profile file again. A file literally named `local` can be
selected as `--harvester ./local`.

For repeated use, set the harvester in the existing
[configuration file](#configuration-and-argument-files), so normal plan and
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

Defaults are deliberately independent of the plotting host:

| Farming input | Default | Override |
| --- | --- | --- |
| Members per file on a new k28 farm | HDDs and unidentified drives target 72 or use the reader's measured size range. SSDs and NVMe drives use their respective storage models. | `--group-members auto\|N` |
| Objective | Minimize recurring dynamic work within the hard response deadline; latency breaks ties | `--farming-objective energy\|latency` |
| Eligible groups per physical storage resource | At most 1 per filter check | `--farming-max-eligible-groups N` |
| Relative CPU and I/O work weights | 1 and 1 | `--farming-cpu-work-weight N`, `--farming-io-work-weight N` |
| Concurrent CPU work | 4 cores | `--farming-cores N` |
| Synchronous lookups | 4 workers | `--farming-lookup-workers N` |
| Reader working memory | 512 MiB | `--farming-memory-bytes N` |
| Index cache | Stateless reader, no cache | `--farming-reader stateless\|cached`, `--farming-index-cache-bytes N` |
| Per-member CPU time | 4 ms for decoding, chaining and reader work | `--farming-chain-us-per-member N` |
| Index/open CPU allowance | 50 ns per expanded entry | `--farming-index-ns-per-entry N` |
| Hard modeled quality-response deadline | 8 seconds | `--farming-deadline-ms N` |
| Filter horizon | Base bits 9 and 8, adjusted for strength and capped at 13 | `--farming-filter-bits N`, `--farming-future-filter-bits N` set effective bits directly |

The response deadline is an operational latency limit, not a consensus deadline.
The future profile models one scheduled filter reduction without assigning a
calendar activation date. The default cadence is 75/8 seconds. The default CPU
coefficients are assumed service envelopes, not measurements of the user's
harvester. Deadline admission is conditional on those envelopes covering the
reader and storage's actual service costs.

Cold-reader admission reserves up to eight compressed bytes per index entry,
the valid format's maximum codeword size. Capacity forecasting uses an expected
index size separately. This avoids treating the average compressed index as a
worst-case read bound.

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
`additional_members_upper_bound` gives the most extra members those candidates
could fit. Zero means another layout could improve lookup performance but
cannot increase the predicted member count. Both outcomes depend on the
accuracy of the harvester and storage inputs.
An efficient average workload alone does not establish a response deadline.

Collections change eligibility correlations, so choose them together with file
size. The [filter implementation](https://github.com/Chia-Network/chia-blockchain/blob/main/chia/types/blockchain_format/proof_of_space.py)
compares a hash of the group ID and filter challenge with the signage-point
index XOR the collection number, masked by the effective filter. Within one
group ID, distinct masked collection numbers exclude simultaneous eligibility.
Rotating collection numbers while generating unrelated group IDs does not provide
that guarantee. When the effective filter shrinks, some collection numbers alias.
Window scheduling also correlates neighboring signage points; a planner must
evaluate consecutive challenges, including carried-over work.

Within one shared-ID family, balance member counts across its usable collection
slots. With one file per slot and no other eligible work on the drive, this
minimizes the largest activation. Ordinary files start at member index zero:
reusing both the group ID and collection number in another such file duplicates member
identities. Exhausted collection slots require a new identity family. Assign families
per physical storage resource, keeping that assignment stable on resume.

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

`--farming-objective energy`, the default, minimizes an expected dynamic-work
proxy: weighted CPU-active seconds plus I/O-active seconds per signage point.
The positive `--farming-cpu-work-weight` and `--farming-io-work-weight` values
express their relative costs. The defaults compare active time with equal
weights. This proxy does not measure joules or account for idle power, spin-down
policies or memory power. `--farming-objective latency` instead minimizes the
response bound, with work as a tie-break. Both modes must satisfy the same hard
deadline and eligibility limits.

The JSON report includes `response_bound_seconds`, `feasible` and
`infeasibility_reason`, along with `dynamic_work_seconds_per_sp` and its CPU/I/O
components. `max_eligible_groups` is the configured per-resource limit;
`certified_max_eligible_groups` is the assessed maximum. An infeasible profile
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

### Replacing an existing farm

Ordinary `fill` uses available space and keeps existing plots. On the
harvester, add `--replot` to replace eligible old plots in the configured
plot directories. xchplot2 checks which files can be replaced and saves a
resumable job before retiring them.

```bash
xchplot2 fill --replot -f "$FARMER_PK" -c "$POOL_ADDRESS"
```

`fill` plans the replacement itself. For an optional preview, use `plan` or
`fill --plan-only`. You can see the selected drives and files before starting.

```bash
xchplot2 plan --replot
```

| For a new local Chia replot | What happens if you leave it out |
|---|---|
| `--chia-executable FILE` | xchplot2 looks for the Chia CLI on `PATH`, then in the usual install locations. Set this to choose a particular installation. |
| `--chia-root DIR` | Uses `CHIA_ROOT` if set, otherwise `.chia/mainnet` under your home directory. Set this if you keep Chia data elsewhere. |
| Plot directories | Uses the directories in the harvester configuration. Extra paths add to the inventory. Use `--replot-source-root DIR` to choose which directories can supply old plots for replacement. |
| `-f` and one pool identity | A preview needs neither. Supply both when starting a new job. An existing job restores its keys on resume. |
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

Resume an interrupted job with `xchplot2 fill /disk-a/plots`. Its private
`.xchplot2/grow-replot.review` retains the selection, keys, profile and local
reader and compute selections. All roots must be present when durable coordination is first
established. Later, a missing drive waits while independent work can continue;
resume through an available destination or the saved review.
After migration completes, `fill DIR` uses ordinary farming recovery without
requiring migration service checks again.
Construction and compute overrides follow the same rules as saved reviews
described below.

New jobs without a declared `farm_resources` profile use automatic conservative
limits. The plotter caps construction at half the local CPU/RAM ceiling, leaves
additional farming headroom, and reduces allocations when live memory is tight.
`--workers` and `-M` can lower those limits. The default producer is CPU; an
explicit GPU selection retains physical-device checks and leaves VRAM headroom.
Enrolled workers are discovered through the existing shared-compute setup.

During execution, an independently capped health probe checks the synced full
node, connected farmer/harvester and started solver. Unavailable or stale health
observations pause work at a recoverable boundary. Local CPU/RAM pressure also
pauses work. When the selected reader's existing log supplies fresh lookup
times, slow responses throttle I/O and pause construction; no logging change is
required. Healthy observations allow recovery. These controls do not establish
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
Their inventoried plots still count toward the active farm's resource demand.
If automatic resume discovers an ordinary job with an excluded destination
or a saved scratch grant on an excluded path, `plan` and `fill` stop before
writing to that job.
Like `--temp-dirs`, these lists end at another option or `--`; prefix names
starting with `-` with `./`.

Execution needs a compatible Chia harvester, farmer,
started PoS2 solver and synced, activated full node. Linux and native Windows use
native file claims and bounded worker processes. A platform without the required
telemetry or process controls refuses admission. See the
[compatibility guide](contrib/pos2-reference/README.md) for PoS2 reader support.

Replacement routes include solo pool contracts, external pooling and OG pool
public keys. For an external pool, the farmer must report the configured public
route, supported pooling protocol, initialized authentication parameters and
current difficulty. Manually reviewed resource envelopes must cover that
protocol and a conservative minimum difficulty; automatic policies monitor the
live services. These RPC observations do not prove pool registration, a
current authentication token, possession of an OG signing key or acceptance of
a future proof. By default the first replacement in each destination establishes
its exact public-key route after publication; migration does not wait for a
random winning proof or pool partial.
The selected membership and contract hash must already be appropriate for the
pool. The [current Pool2 protocol](https://github.com/Chia-Network/pool2-reference#how-it-works)
uses a RewardPuzzle route tied to the launcher ID and versioned authentication;
an older contract address is not evidence of that membership. Migration does
not create or upgrade a Plot NFT or change the wallet's pool membership.

Inventory must cover every loaded plot root of each configured source and target
reader, including existing destination data. To inspect or save it separately,
use `plan --inventory`. The optional installed-reader arguments add authenticated
observations from the existing services:

```bash
xchplot2 plan --inventory /disk-a/plots /disk-b/plots \
  --chia-root /home/farmer/.chia/mainnet --chia-executable /opt/chia/bin/chia \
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

`--farm-adapter chia|gigahorse|drchia` selects the installed reader interface.
The default is Chia. If you set `--chia-executable`, use the CLI belonging
to that reader. Each source phase captures
and fences a coherent bounded reader registry for the selected batch. After
construction and verification, migration refreshes source metadata before
retirement and checks each reviewed source and target reader's loaded scope
before each claim and unlink. Unexpected arrivals stop retirement. Reader,
configuration or reported version changes invalidate the review, apart from
the reviewed source-directory removal described below. DrChia builds
without a version RPC record explicitly labelled CLI version provenance instead;
that is not an independently reported running-service version. Unloaded ordinary
files record the selected reader's route context separately from their public
header identity; this does not claim that the reader loaded or decoded them.
Native source claims retain the exact reviewed object across interruption and recovery.
Registry calls, catalog traversal and native object reads have explicit time,
memory and output limits. Retirement requires no vendor proof checker or GPU
reconstruction of the old plot.

`--farm-adapter-timeout-ms N` sets the operation timeout for native readers and
farming services during inventory and migration. By default, a whole snapshot
has three minutes and each individual RPC has up to 30 seconds. A single
snapshot may start the installed Chia CLI many times to check the farmer,
harvester, full node and solver. An explicit value (`1..3600000` milliseconds)
gives every RPC the time remaining in that shared budget. The background
farming-health check uses the same limits.
File catalog checks have a separate allowance based on the number of entries.
If a farming service times out during a protected `fill`, the job retains its
work and retries. Check that the service responds. If it is healthy and the
snapshot needs longer, increase the limit. Supply it again when revalidating
or resuming a saved review. The farming response deadline, process resource
limits and checks before retirement still apply.

For different source and replacement readers, add a `farm_adapters` object
beside `farm_resources` in the local `--harvester` profile:

```json
{
  "schema": 1,
  "target_route": "new-chia",
  "routes": [
    {"id": "old-gigahorse", "kind": "gigahorse",
     "root": "/home/farmer/.chia/gigahorse", "executable": "/opt/gigahorse/chia",
     "source_roots": ["/disk-a/plots"]},
    {"id": "new-chia", "kind": "chia",
     "root": "/home/farmer/.chia/mainnet", "executable": "/opt/chia/bin/chia",
     "source_roots": []}
  ]
}
```

Each source root must match one explicit route. Pass this local profile during
inventory, review and execution; saved public plans do not authorize executable
paths. The resource declarations must also match the saved review on resume.
An unexpected loaded plot stops progress until the catalog and workload are
reviewed again. During execution, only the catalog and replacements already
published by the private journal may appear in those readers' loaded registries.
For existing PoS2 plots, each reader-reported member count and collection must
match the on-disk header. Older readers can omit these fields for existing
plots. To confirm a new multi-member replacement, the farmer must report its
exact member count. If Chia retained old metadata after a group grew, refresh
its cached prover before repeating inventory or resuming migration.
Explicitly classified metadata artifacts remain protected; a reader reporting
one as a loaded plot contradicts its zero-workload classification and is refused.

For authenticated remote services, a route can also declare `host` and
`services`, keyed by `harvester`, `farmer`, `full_node` and `solver`. Each service
entry supplies an absolute local `root` containing its existing private-CA CLI
configuration, `rpc_host` matching that configuration's `self_hostname`, and
`host` naming its physical resource host. Harvester, full-node and solver entries
also supply `node_id`, the service TLS identity seen by the farmer, and
`farmer_node_id`, the reciprocal farmer identity seen by that service. The
farmer's public and private connection identities can differ. These local
bindings select the authenticated contexts; a saved public plan imports none of
the executable paths or authentication authority.

Replacement and source paths must identify the same accessible native files for
the controller and selected harvester, such as an explicitly shared filesystem
with matching paths. RPC supplies public loaded metadata, not remote native
inode attestation. A matching pathname on an unrelated remote filesystem does
not establish the controller's exact replacement. Configure the actual shared
file namespace and physical storage/resource mappings before review.

The following declaration workflow is for manually reviewed resource envelopes.
It is optional for new migrations using automatic limits. A supplied schema 1
resource profile keeps this mode. Explicit `--resource-setting` declarations
also select it when starting without an automatic profile; incomplete
declarations are not silently promoted to guarantees.

The inventory contains an editable `farm_resources` template and a separate
`resource_preparation` checklist. Preparation generates local source filesystem
and drive aliases, CPU/RAM resources for selected physical service hosts, and
only the workload edges established by those bindings. Supported public format
parameters and selected reader/version provenance are filled when observed.
It does not select destination or scratch paths or invent capacities and costs.
The checklist groups missing declarations by purpose and gives their field
paths and required inputs. Every fact identifies its source and scope as
observed, declared or unknown. Migration setup uses the process's CPU affinity,
CPU bandwidth limits and available memory to establish local hardware ceilings.
Configured lookup threads and live free-memory snapshots do not establish
another service's workload bounds.
Saved quality-reader calibration includes the smallest and largest sampled
group membership when known. The Farm view shows when a requested group
size lies outside that range. Older profiles without a known sample range
show unknown coverage. Worst-case queues and the full-proof solver reserve
require separate inputs.
Profiles with a measured membership range use schema 3. Profiles that also
carry filesystem-specific storage measurements use schema 4. Use a build
that supports the profile schema to read it or its saved plans.

For a local setup, start with the controller, selected Chia services and source
files on the same physical host. Inventory all source and existing destination
data with the command above. The generated CPU/RAM nodes share that host; source
storage nodes share any observed drive aliases. An unrecognized data file gets
only its known storage edge until its decoder/service topology is declared.
For example, the generated local memory node has this shape; retain its actual
host and ID from the inventory:

```json
{
  "id": "memory:<observed-host>",
  "host": "<observed-host>",
  "kind": "host_memory",
  "capacity": 0,
  "capacity_known": false,
  "conditional_shared": false,
  "telemetry_required": false,
  "aliases": []
}
```

The zero capacity and false flags are deliberately unknown placeholders.
Use `--save-profile` during inventory or migration setup to retain reusable
declarations and explicitly selected local reader bindings:

```bash
xchplot2 plan --inventory /disk-a/plots /disk-b/plots \
  --chia-root /home/farmer/.chia/mainnet --chia-executable /opt/chia/bin/chia \
  --save-plan inventory.plan --save-profile farm-setup.json
xchplot2 plan /disk-a/plots --replot inventory.plan --harvester farm-setup.json \
  --save-profile migration-setup.json
```

Setup gathers selected destination/scratch resources and execution settings,
retains completed declarations, and prints remaining `--resource-setting`
templates plus the next command. Replace their uppercase placeholders with
reviewed values. For example, using the actual resource ID from the report:

```bash
xchplot2 plan /disk-a/plots --replot inventory.plan \
  --harvester migration-setup.json \
  --resource-setting 'resources[memory:HOST_ID].capacity=8589934592,capacity_known=true' \
  --save-profile migration-setup-next.json
```

Memory fields use bytes, service capacities use parallel lanes, and service,
queue, period and deadline bounds use microseconds. Selectors address stable
resource/workload IDs; settings cannot create physical resources, alter catalog
counts or select reader executables. JSON exposes `resource_settings`,
`settings_limited`, `continue_setup_command` and `next_command`. Setup exports
can remain incomplete and are not executable migration reviews. Once complete,
use the profile with `fill --replot`, or preview and optionally save a review
with `plan --replot --save-plan`. `fill --replot` also accepts the same
`--resource-setting` declarations. An ordinary
harvester profile can also seed automatic setup; adding explicit resource
declarations selects the reviewed workflow above. Keep profiles containing
`farm_adapters` or `compute_settings` private and local to the
machine where their executable and configuration paths are authorized.

You can also edit the existing `farm_resources` object in a copy of the inventory
using the checklist: declare offered CPU/RAM/storage capacity, existing service and
whole-queue bounds, output/scratch mappings, whole-file construction bounds,
supervision for structural checks and replacement farming/full-proof cohorts.
Add proof verification bounds when selecting sampled or strict migration checks.
If a decoder or solver uses a GPU or another host, add its physical resources
and complete service/network demands. A local topology does not exempt those workloads.
Keep the original observations for comparison and save the completed copy as
`farm-resources.json`. Reuse the declarations during another inventory without
reentering the resource graph:

```bash
xchplot2 plan --inventory /disk-a/plots /disk-b/plots \
  --chia-root /home/farmer/.chia/mainnet --chia-executable /opt/chia/bin/chia \
  --harvester farm-resources.json --save-plan refreshed-inventory.plan --json
```

This copies the saved declarations unchanged, checks inventory counts and
reports physical binding differences beside the new observations. It does not
requalify the declared bounds. Review still checks the concrete migration and
every resource phase. A completed resource-only file or inventory within the
profile input size and parsing limits can also be supplied through
`--harvester FILE`. For a large catalog, copy its completed `farm_resources`
object into a standalone resource file, retaining any needed `farming_profile`
and `farm_adapters` objects beside it. Use the existing
[harvester profile workflow](#farming-layout) when supplying reader model inputs
or quality calibration for the intended PoS2 reader. Keep each inventory entry's
`workload_id` consistent with the profile's counts. Opaque data also needs a
workload reservation unless explicitly classified as `non-plot` with a reason.
That classification never makes the file a retirement candidate.

| Profile part | Required scope |
| --- | --- |
| `resources` | Physical host, CPU, host memory, GPU compute and memory, storage, controllers, network and solvers actually shared by the work. Aliases identify one resource, not extra capacity. Memory capacities are bytes; other capacities are concurrent service lanes. |
| `workloads` | Format, decoder/version, backend, pool difficulty, current and future quality/full-proof bursts, response deadline, provenance and complete resource costs for each existing cohort. |
| `uses` | Resident and transient memory, full carried-in queue bounds, and either explicit reserved lanes or bounded service times. Service times are microseconds; memory use is bytes. |
| `native` | Bounds for construction, structural supervision and selected proof checks, physical output/scratch/source mappings, controller and RPC supervision, and increasing member cohorts with separate new-farming and full-proof reserves. |
| `gate` | Maximum telemetry age and the recovery interval/sample count required before admitting work again. |

`native.service_hosts` maps service roles to their physical resource hosts;
omitted roles use `native.host`. These labels must match the local adapter
bindings. For external pooling, set `native.min_pool_difficulty` to the lowest
difficulty covered by the full-solver envelope and `native.pool_protocol_version`
to the configured protocol. A live difficulty below that floor, or a different
protocol, stops further retirement. Higher difficulty remains within the
reviewed arrival bound. Solo and OG routes leave both values zero.

Additional loaded farmer-side harvesters require reviewed aggregate workloads with
`external_service_node_id`, `external_service_host`, `plot_count` bounding loaded
files, and `external_service_members` bounding their full member population.
Their costs cover the receiver host and the shared farmer/solver resources.
These unscanned service reservations remain charged throughout migration and
cannot be retired as inventoried files. Unknown receivers or populations beyond
the reviewed bounds stop progress.

Unknown costs or capacities block admission. Declared reservations must cover
the entire workload; changing a flag to `bounded` does not measure that bound.
Partial-proof calibration does not supply a full-proof solver reserve. GPU
names and ordinals cannot identify an adapter. `devices --verbose` reports the
PCI identity when CUDA, HIP, Level Zero, or OpenCL exposes it. A shared GPU needs a
complete conditional service envelope; it has no guaranteed preemption or
isolation from another application's queues. Imported remote resource profiles
can support forecasts but do not grant control over remote services.

Native envelopes must explicitly cover future filters and the controller's
memory in each phase (`covers_future_filter` and
`phase_totals_include_controller`). Construction, verification and RPC
supervision run sequentially. Mandatory structural checks use the
`native.supervision` CPU, RAM and storage envelope and an isolated worker
restricted to one CPU, with memory and time limits. Selected full-proof checks
also require `native.verification` and `max_verification_us` bounds;
`verification_cpu_threads` defaults to one for new reviews.
Structural-only reviews do not need those proof-phase declarations. The
replacement farming cohort's `proof_reserve` remains required for the running
farm's full-proof service, independently of the migration check policy.
Each phase's CPU envelope includes its concurrent controller or monitor and
capped worker, within the inherited CPU set.
GPU session envelopes cover the full inherited CPU set in every phase:
retained GPU runtime threads are not constrained by the host worker limit.
They also require an explicit `standing_gpu_bytes` resident-memory bound in
every phase for retained contexts, runtime caches and tables. Supply a complete
declared or measured bound; it is additional to the allocation grant, and the
VRAM safety margin does not substitute for it. GPU preflight can perform bounded
active device probes.
Construction and verification service costs cover the entire file up to
`max_group_members`, including all internal batches and windows.
`max_batch_members` limits an individual construction batch; a measured cost
for one batch is insufficient for a larger file. An operation timeout does not
measure or enforce its per-resource service cost.
Declared bounds must cover every permitted execution setting, including smaller
worker, batch and memory limits; measurements at one setting do not establish
that envelope.
For resources marked `conditional_shared`, admission adds all declared work and
queued blocking time and checks response deadlines. This permits conditional
sharing of a CPU or disk lane; it does not establish a measured service bound.

Shared compute also needs a reviewed migration envelope. `native.compute_workers`
maps each worker's authenticated `tls_identity` to its physical `host` and,
where used, `gpu_identity`. Declare the configured `cpu_threads`, `slots`,
`host_bytes`, `gpu_bytes`, standing host/GPU memory and permitted `allowed_kinds`
(`generate-cpu`, `generate-gpu` or `encode`). Each worker's `reservation` covers
its entire service, including work from other owners; idle status supplies no
extra capacity. The host-memory partition already includes the worker baseline.
`native.compute_owner_identity`, `compute_broker_identity` and
`compute_broker_host` bind the owner and broker; `compute_services` reserves the
persistent session/codec and broker resources. Migration setup authenticates
discovered workers, including workers advertised before a broker starts, and
imports their physical host, configured CPU/RAM partition and known GPU identity.
Existing declarations are preserved. Shared physical resources are counted once.
Unknown network costs, GPU residency and foreign farming service bounds remain
explicit setup requirements; observed idle capacity cannot supply those bounds.
Missing mappings or grants beyond the reviewed envelope block admission.
On resume, automatic remote encoding uses the available RAM within the saved
local service budget. A pool with generation-only workers can still supply
members. An explicit `--compute-codec-ram` must fit the reviewed budget.
Protected migration gives the owner/client/codec and the worker independent
CPU gates. Its reviewed envelope reserves both workloads in full, so a local
offer may exceed `--workers` when physical capacity and complete phase bounds
permit it. Ordinary plotting retains its shared owner/worker gate.
Local GPU worker reservations also cover the complete inherited CPU affinity
for GPU runtime threads, as well as offered task CPUs and GPU allocation/residency.

`fill --replot` permits the whole-file reclamation needed for the active
replacement's output, scratch and farming resource budget. It selects a bounded
set of sources and reserves the complete output on its destination before using
the remaining space for scratch. With `--destination-temp on`, scratch can use
the other selected destinations too; no dedicated temporary drive is required.
Independent drives are preferred for scratch. The disk scheduler adjusts its
active drive count, transfer sizes and pacing from completed I/O and, on Linux,
kernel block service. Physical aliases share one gate. When the installed local
reader's configured log supplies recent farming completions, slow responses
reduce construction pressure and healthy samples allow gradual recovery.
Missing, disabled, remote or unsupported logs retain conservative tuning.
Capacity reservations still cover complete outputs and checkpoints. These
observations do not establish a farming latency guarantee on an unqualified HDD
array; an allocation or synchronization call already running must return before
the scheduler can yield that drive.

Use `--replot-delete-ahead off` to keep each old plot until its replacement is
ready. With `auto` (the default), the planner can delete old plots first if
the replacement needs their space or farming resources. A size sets an
explicit job-wide limit. This example caps early deletion at 200 GiB.

```bash
xchplot2 plan /disk-a/plots /disk-b/plots --replot-inventory inventory.plan \
  --harvester mixed-farm.json --compute off --devices cpu \
  --chia-root /home/farmer/.chia/mainnet --chia-executable /opt/chia/bin/chia \
  --replot-delete-ahead 200G --destination-temp on \
  --save-plan migration.plan --json
xchplot2 fill migration.plan --compute off --devices cpu \
  --harvester mixed-farm.json \
  --chia-root /home/farmer/.chia/mainnet --chia-executable /opt/chia/bin/chia \
  -f "$FARMER_PK" -c "$POOL_ADDRESS"
```

The review fixes the selected source files, replacement batches, destination
identities and resource assumptions. Inspect the old formats, k sizes, file
counts and allocated bytes alongside the new k size and member counts.
Physical bytes do not imply equivalent farming capacity, rewards or fees;
unavailable value estimates remain unknown. A smaller compressed file need
not use fewer farming resources.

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
existing job keeps its saved limit. If that limit exceeds the ceiling in
your `[plan]` or `[fill]` config, or the one you supply when repeating
`--replot` on a destination, the command stops before work resumes.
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

If you restore a replacement from backup, put one intact copy in its reviewed
destination and resume the same `fill`. The filename and modification time
can differ. Fill checks the entire file against the saved SHA-256 and waits
for both the harvester and the connected farmer to confirm the file at its
current path. It then saves the restored file's identity and continues. You
can interrupt this check and resume. `xchplot2 status --from-plan migration.plan`
shows whether a restore is awaiting confirmation. If two copies match, the
diagnostic names both. Keep one in the selected destinations and move the
other to your backup location. If the bytes differ, the diagnostic identifies
the file to replace. If the destination drive is offline, reconnect it.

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
cap. Resource pressure waits for recovery or cancellation; it has no fixed
overall retry deadline. Retained checkpoints keep their full memory and storage
requirements until recovery can safely proceed.
The reviewed envelope must also allow fresh observations after a restart while
conservatively retaining the original arrivals until their removal is confirmed.
The first complete target farming and full-proof cohort is reserved even when
no replacement exists, covering the services that must already be running.
An infeasible review requested with `--save-plan --json` still reports its
structured reasons and leaves the requested save path unwritten.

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

Use `xchplot2 plan --status --from-plan migration.plan --json` for read-only
progress. Status separates the durable phase, completed receipts, retirement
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

`xchplot2 pause DIR`, `drain DIR` and `resume DIR` also control migrations; a saved
review can select the job instead. `--destination DIR` targets one destination.
Pause fences new construction and retirement at safe boundaries, while drain
allows admitted work to finish. Controls persist across restarts. Status shows
the live coordinator, its wait reason, pending outputs, completed outputs per
destination and controller authority separately from the global receipt prefix.
Use `--policy-only` to save intent for a stopped coordinator; this does not start it.

To review changed installed readers or resource declarations, stop the
coordinator, keep the original source and replacement objects, and save an
updated local profile separately:

```bash
xchplot2 plan --revalidate --from-plan migration.plan \
  --harvester updated-farm.json --save-plan migration-successor.plan --json
xchplot2 fill --from-plan migration-successor.plan --harvester updated-farm.json
```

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

After all replacements and retirements pass the final audit, the job publishes
ordinary `.xchplot2/grow-farm.plan` copies for new jobs, or top-level copies for
legacy jobs. Completed replacement files retain their
identities and fixed member counts; ordinary recovery never grows them.
An unfinished migration must finish through its active reviewed plan before
ordinary fill or extension can operate on its destinations.
Reassess any remaining legacy workload before extending a completed ordinary job.

## Shared compute

A compute pool is a set of trusted machines that share generation and encoding
capacity. It is independent of the Chia pool destination used for plot keys.
A plotting host owns its files, checkpoints and publication. A broker assigns
leases; workers return computed fragments directly to the plotting host.
Workers never receive destination paths, farmer/pool keys, seeds or private
plot memos. Enroll only machines you trust to compute correctly.

With the default `--compute auto`, start an ordinary `fill` on the plotting
host. For example, this fills the eligible drives mounted under `/mnt/farm`.

```bash
xchplot2 fill --discover-drives /mnt/farm -f "$FARMER_PK" -c "$POOL_ADDRESS"
```

On a machine with no saved compute membership, a fill with work ready
creates a pool in the user's private compute directory and starts a broker
for the job when its host RAM budget permits. The broker advertises the
pool on the local link. A worker can join after plotting has started.
On the worker, run

```bash
xchplot2 compute join
```

A first-time worker selects the sole eligible pool and lends in the
foreground. The default `open` enrollment policy admits any machine that
can reach the enrollment listener when both ends allow it. On a fresh
plotting host, run `compute create --no-start --broker-policy approve`
before the first fill to require approval from the first join.
For other choices, see [enrolling workers](#enrolling-workers)
and [networks and dedicated brokers](#networks-and-dedicated-brokers).

The embedded broker stops when construction exits. The private host
identity persists so returning workers can recognize the pool. For these
automatically created pools, an ordinary fill keeps the same plot identities
as local-only execution with the same seed and keys. Explicitly enrolled
hosts and explicit `--compute-owner-id` settings use the storage owner's
namespace. Existing jobs retain their saved owner and seed. A pool created by
an ordinary fill supplies workers to ordinary fills by default. To use it for
`plot`, `batch`, or `grow`, run `xchplot2 compute plotting add-pool ID` on the
plotting host. A previously local migration review keeps its local execution.
Shared migrations use the broker and worker reservations in their review and
check explicit compute choices against them. Withdrawing all plotting pools
leaves the host's selection empty.
Use `--compute off` on a job to use local devices exclusively, or
`--compute-local off` to generate members on pool workers. If another
machine already hosts the pool, `compute plotting add-pool ID` selects it
for plotting on this host.

The pool session needs a host RAM budget above 160 MiB, plus room for
construction. An ordinary fill that can run locally may fall back to local
work if the pool does not fit. If the default account location cannot store
the new credentials, use `--compute-directory DIR` to choose a writable
private location. Read-only plans, completed jobs with no work ready and
`--compute off` runs do not create a pool.

### Generation and delivery

The scheduler aims to minimize the time until the last file is ready for
farming. A worker is useful if it can deliver a member in time to bring
that publication forward. Its generation speed, the transfer to the plotting
host and the work already waiting for the destination all affect that choice.

When an individual member is queued and the plotting host can generate it locally,
the owner compares recent delivery times for the available local grant and the
pooled route. The remote estimate includes work ahead of the member. The owner
can leave its local CPU or GPU free if the pooled worker should finish sooner.
If that route disappears or misses the allowed wait, the owner checks the local
grant again. A new local device can still take work so its speed can be measured.

On a timed generation connection the worker reports its time sending results
and the remaining time spent generating and encoding. After first output,
the owner measures time reading frames, time waiting for the next frame,
and time consuming frames, including scratch writes. Reads that overlap
consumption count toward the planner's estimate of shared link usage.
Send and receive waits include backpressure and can overlap. After three
completed samples for a matching plot size, strength and result type, the
owner can compare generation batch sizes and choose how many destinations
receive concurrently. It uses the fewest receivers that can sustain the
forecast rate under the shared link limit. A brokered worker on the plotting
host contributes its measured generation and delivery time with zero network
cost. CPU and GPU work on the same worker share its advertised slots.
For fresh HDD scratch, the first timed delivery can help size the next
scratch grant. The owner compares how many whole members additional
receivers could deliver across the ready destinations. It reserves scratch
bandwidth for the slots that can serve that batch size while ordinary
receivers can still sample other workers. When detailed timings are
unavailable, the owner uses whole-task timings. The full execution forecast
also needs measured packing and storage costs for the destination.

When all generation is remote, a fresh group packing from HDD scratch can
use CPU threads while another group waits for its GPU delivery. The owner
shares the available threads among runnable disk writers and keeps the
packing workspace within the RAM already reserved for that group. Receive
validation uses the same CPU budget.

For the final group in automatic mode, the owner uses comparable
single-writer publication timings when available. If it has a measured
packed route and no such comparison, it switches to a whole-group stream
only when it has a faster delivery estimate for that group size.
When one drive has a bounded number of members left and the owner has timed
only one output format through publication, it compares the remaining job
time with the cost of trying the other format. A split group must wait for
its slowest member. For a short series with at least two complete groups
left, the owner can give a first whole-group stream up to the time it took
to publish a group from individual members. If the stream runs over, the
owner resumes ordinary generation. For a first whole-group trial, the
broker favors a ready worker that has already delivered members to this
plotting host when it has a comparable measurement. Other unmeasured
transfers use the task timeout. A changed worker roster or a different
physical drive requires a new comparison.

For a final group built in RAM, the owner can also reuse measurements from
jobs completed in the previous 24 hours. It compares packed delivery and
whole-group streaming from the final request until the last file is durable.
The comparison needs two completed observations of each format with the
same worker instance, network path, resource grant and output drives. It
can include up to four other drives already writing their final groups
when their progress matches the observed range. The owner changes format
only when the faster choice clears the observed variation and the margin
for its sample count. If the quoted lane becomes busy, the grant or path
changes, or the disk governor reports new farming pressure before the
request starts, the owner returns to the ordinary choice. An explicit
`--compute-output` preference takes precedence over these timings. With
`--phase-timing on`, `terminal_publication` shows the ordinary
choice, the measured ranges and the selected format.

#### How a fill uses additional GPUs

In `fill --tui`, **Operations** shows seconds per new member published to
disk. **Workers** shows which pools delivered members and how long delivery
took. A GPU can finish computing a member quickly and still take a long
time to send it. The scheduler can leave that GPU idle when waiting for a
busy worker would put the last file on disk sooner.

**When a worker joins.** With several GPUs and destinations ready, a new
pool can start with individual members to measure its workers. A GPU that
joins during a fill can take one member while established workers keep their batches.
HDD scratch can use two disks for an initial transfer when there is spare
bandwidth, or one spare disk to try a new arrival. The rest of that group
can go to another worker. A short job can finish on a known fast worker
before there is a useful opportunity to try the newcomer.
If the new worker's transfer is too slow, a measured GPU can try a larger
batch while other destinations keep plotting. The host checks its current
offer and uses completed smaller batches to estimate whether the trial
fits in the available time. A fill can have one such trial in flight.

**While plotting.** The plotting host measures generation and transfer for
each worker, batch size and output format. It checks which CPU or GPU can
accept the batch with its current RAM. It can divide a group among workers
when their combined deliveries will finish sooner. A busy GPU can also keep
a batch together if its measured completion time, including work ahead of
it, beats sending individual members to other workers. The broker checks
the current offers again when it grants the work. The plotting host counts
members still waiting for a worker separately from those already assigned
or received.
Other destinations can cover a slow transfer only if they have the RAM,
scratch space and disk bandwidth to keep working. Simultaneous transfers
over separate interfaces also need space to receive each one.

**If conditions change.** A worker can pause, disconnect or offer less RAM.
The host can split or reassign unfinished work under its original deadline.
Validated members keep their positions in the group. The host can move a
member when the start of a transfer shows that an established worker can
finish sooner. For a packed member arriving over a new link, two full frames
can give it enough information to move the work. It uses the faster sample
and checks that the other worker is still eligible. The first assignment
on a new link can add time to a short job while the worker produces that
first data. When assembling individual members in RAM, the host keeps checking
as data arrives or a link stalls. If another worker can regenerate and
deliver the member sooner after accounting for queued work, the host
discards the partial copy and retries. For a transfer already in progress,
it estimates how long the remaining bytes will take. A new member must
send its entire output. If the worker gets the same resources, the broker
also includes the time it took to produce the first output. The link
estimate still applies if the CPU allocation changes. A successful
delivery on that path clears the estimate from the declined transfer.
After a packed member arrives, its measured transfer time can help the
broker keep a batch together even if the other GPU's resource grant has
changed. The broker uses the recent observation from the same path when
it lacks a full delivery time for the new grant.
If a busy GPU runs slightly past its estimate, a new member can wait briefly
for it when that still gives the earliest delivery. The wait is bounded by
recent timings for the same batch size and resource grant, broker response
time, and the original task deadline. Other ready work can use an eligible
worker while that GPU finishes.
When a faster worker has delivered individual members but has yet to
deliver a batch of that size, the broker can estimate an independent
batch from those individual timings.
A worker can also receive a request to encode several members together.
If a different worker has a better measured route, the host can split the
request before sending the plot IDs. Each member keeps its original ID
and deadline, even when the workers can take only one member at a time.
A waiting batch keeps its place while an idle worker handles another job
it can finish sooner.

**What the broker remembers.** A running broker keeps the last eight
deliveries at each batch size. To predict when a busy worker will be
free, it uses receipts younger than the longer of the lease and worker
registration timeouts (two minutes by default). A larger batch measured
on the same route can also bound the time for a smaller request. Near
the end of a job, the broker can estimate a packed batch from smaller
deliveries on that route. For example, timings for a pair and a single
member can help it decide whether to wait for a busy GPU to handle three.
Each timing must match the resources the worker would receive for that size.
Two matching deliveries in the past 24 hours can also guide the choice
between available workers on a finite job. Reusing full delivery times
requires the same plotting host, worker instance, data path and resource
grant. Restarting the broker clears its delivery history.

For a specific scheduling decision, use `--phase-timing on` on the
plotting host. The `packed_route_decline` and `packed_route_reprice`
events identify the group, first member and batch width. A
`packed_width_trial` event identifies the GPU that received a trial batch
and the number of members sent. On the broker,
`compute broker --phase-timing on` shows which worker got each request and
when busy workers are expected to be free. When the plotting host has no
other work to overlap with a request, the log lists the workers considered.
It includes their resource offers, any delivery-time estimates, and the
reason a worker could not take the request.

If a worker cannot deliver a group that it was preparing ahead of time,
`future_fresh_receive_failure` or `future_packed_receive_failure` records the
worker, the reason, and whether the receive deadline had passed. For an
encoded group, the event also reports how much data the owner validated.

Observed member sizes help the plotting host serve destinations with room before probing
nearly full ones. A repeatedly deferred destination still gets a turn.
When one measured producer has final packed batches ready for independent
output disks, the controller compares dispatch orders using the predicted
finish of the last file. It accounts for the turn a destination earns as
it waits. For up to six eligible batches it checks every order consistent
with those turns, including the effect of shared packing CPU and the time
each disk needs to publish. For seven to 64 ready batches with independent
writers and sufficient packing CPU, it compares the feasible first grants.
It can keep a longer sequence when that sequence reaches the shortest time
possible at the observed generation and write rates. Each grant rechecks
the remaining members, workers, receiver memory and output drives. A
change in those resources or new farming pressure releases the saved order.
With `--phase-timing on`, `terminal_grant` records the ordinary,
proposed and issued writer and member range when the controller grants work.

When a fresh fixed-size group fits one worker lease, it can arrive as
encoded chunks in file order. The destination validates the chunks and can
read the next network frame during validation or writing when an extra
frame fits in RAM. It starts disk writeback during transfer and publishes
after the complete stream and index are durable. A brokered worker in the
owner's process can deliver the manifest and chunks directly to the same
writer. A saved prefix can resume
with another compatible producer. When other drives still need members, the
worker can send consecutive packed members under one lease and overlap GPU
generation with delivery.

Near the output limit, external construction receives uncertain compressed
members individually. The planner can reserve extra scratch for these
transfers. When the remaining member limit and a completed group of the
same k and strength indicate the job should fit, it keeps the normal scratch
reservation and can use packed batches. The owner stops a compressed transfer
once locally validated chunks prove the candidate would exceed the final
file allowance. If the bound is inconclusive, exact sizing can still admit
the member. Previously accepted members remain eligible for publication.

In construction JSON, `pool_partial_capacity_probes` counts compressed
transfers stopped early for capacity. `pool_timed_generation_tasks` counts
measured tasks.
The destination scheduler reports its most recent generation estimate in
`pool_generation_seconds_per_member`. `pool_receiving_destinations` is the
number of receivers it sized for the available worker capacity at that
decision. Both fields start at zero. `pool_peak_active_generation` counts
the most generation requests the owner had outstanding at once, including
requests waiting for a worker. The `phases` object gives the logical bytes
read and written in each construction phase.

### Enrolling workers

Use `compute create --name storage-a` to choose the name workers see during
discovery. Open **Workers** in the plotting dashboard to see registrations
and validated deliveries. A foreground worker also reports work it accepts
and results it sends. When a fill's broker goes offline, the worker waits
for another connection. LAN discovery can find the next fill in the same
pool. A worker using a fixed broker route retries that address.

On the worker, `compute join --tui` lets you select a pool, then opens
Operations for the foreground lending session. A direct `--broker HOST:PORT`
or an invitation already identifies the pool and opens Operations after
enrollment. The dashboard shows registration,
members and codec chunks in flight, results sent and payload bytes. Press
`2` for Activity, `q` to keep lending with ordinary output, or Ctrl-C to stop
after accepted work drains. With `--background`, the terminal only handles
pool selection. To open the dashboard for a running foreground or background
worker, run `xchplot2 compute status --tui` on that machine. `q` or Ctrl-C
closes this read-only view while lending continues. `--quiet` suppresses
worker progress.

| What you want to do | Command |
|---|---|
| See nearby pools and saved memberships | `xchplot2 compute discover` (add `--json` for scripts) |
| Pick a pool interactively and lend to it | `xchplot2 compute join --tui` |
| Watch a worker that is already lending | `xchplot2 compute status --tui` |
| Watch the broker for a saved pool | `xchplot2 compute status --broker auto --tui` (add `--pool ID` to choose the enrollment) |
| Lend for this terminal session | `xchplot2 compute join --pool ID` |
| Keep lending in the background and at login | `xchplot2 compute join --pool ID --background` |
| Finish accepted work and stop lending | `xchplot2 compute leave` |
| Use a pool's workers in plotting jobs | `xchplot2 compute plotting add-pool ID` |
| Stop assigning new plotting work to a pool | `xchplot2 compute plotting remove-pool ID` |

On first use, a worker with one eligible pool selects it automatically.
When several are available, it prompts in a terminal and asks scripts to
supply a pool ID. Use the full ID or a unique prefix of at least four
hexadecimal characters. `compute discover --tui` prints the selected pool ID.
`compute plotting add-pool --tui` applies that choice to plotting jobs.

A worker can lend to one pool at a time. It shares its resource limits across
that pool's brokers. Switching pools lets accepted work finish first.
If this machine has only hosted an ordinary fill, its first `compute join`
discovers pools to lend to. Use `compute join --pool ID` to choose its own
pool explicitly, even while its broker is offline.
If `compute join --background` replaces a live worker and the new service
fails to start, the command restores the previous settings and tries to
resume the previous worker.
`compute leave` disables automatic reconnection and retains the enrollment for
a later join. In `compute discover`, **worker default** marks the pool a
subsequent `compute join` selects. Use `compute status` to see the saved
worker mode and live registrations.
From any main view in a running `fill --tui`, press `b` for
**Find pools**. Choose a saved or advertised pool with the arrow keys.
**Plotting** shows which pools are selected. Press `s` to use a pool or
stop sending it new work. Enter opens its details and worker command.
Automatic fills pick up the selection while running, and future jobs use the
saved choice. Fills with compute off, a fixed broker, or a reviewed plan that
fixes the compute resources show their restriction in the picker. To add a
broker by address, press `i` for the command or run
`xchplot2 compute plotting add-pool --broker HOST:PORT` on the plotting
machine. If the fill uses `--compute-directory DIR`, pass
`--directory DIR` to the compute command. During other plotting jobs, `s` can select
a pool marked **ordinary fills only** for all plotting jobs. In the JSON
output of `compute discover` and `compute status`, `plotting_scope` is
`ordinary-fill`, `all`, or `none`. New enrollments follow the policies of both ends.

Both ends default to `open`. Any machine that can reach an enrollment-enabled
broker can join automatically when both ends allow it. Choose the broker's
minimum with `compute create --broker-policy MODE` or change it live with
`compute configure --broker-policy MODE`. The plotting dashboard on the
broker has the same setting under `a` (Add worker), then `p` (Change).
On the joining machine use `--join-policy MODE` with `compute join` or
`compute plotting add-pool`. The stricter setting applies.

| Minimum, from least to most restrictive | What happens on the first join |
|---|---|
| `open` | The broker enrolls the machine automatically. |
| `approve` | Review the named machine on the broker. Press `a` in its plotting dashboard or run `compute approve REQUEST` with the listed request ID. |
| `code` | Enter the code displayed on the joining machine in the broker's dashboard or run `compute approve CODE`. |
| `invite` | Transfer a private invitation and supply it when joining. |

`compute approve` lists pending requests. Decline one with `compute deny REQUEST`.
Requests expire after five minutes. Restarting with the same requirements
resumes a pending request, including any stricter requirement it already
negotiated. The worker saves its own key and signed membership
and reconnects automatically. Changing enrollment policy affects new admissions.
Use `compute revoke` to remove an existing member.

Profiles from versions without explicit enrollment settings inherit `open`
when used with this version. Set `--broker-policy code` to retain the previous
approval workflow. A peer running the older pairing protocol still requires its code.
Existing enrollments retain their prior plotting access. Scripts that used
`compute join` only to add a source of workers should use
`compute plotting add-pool` for that step.

Pairing uses the broker's existing TCP port. An enrolled broker enables pairing
by default when advertising. Use `compute broker --pairing off` to require a
private invitation, or `compute broker --discovery off --pairing on` for direct
pairing on a routed network. In the usual setup the machine that creates the
pool runs its broker and signs new memberships. An additional broker running
on another enrolled machine can relay requests. For unattended enrollment
through a relay, keep the signing broker online with discovery or configure
the relay's direct address on the signing machine with `compute configure
--broker HOST:PORT`. An active shared plotting job there can also sign requests.
For manual approval on the signing machine, use `compute approve --broker HOST:PORT`.

On the plotting host, open the dashboard's Workers view or run
`xchplot2 compute status -v`. Registration confirms contact with the
broker. Eligibility also depends on the request's k, strength, device
requirements and the worker's available resources. A first validated
delivery confirms that the plotting host received usable work. The owner
reconsiders unassigned work as the roster changes and measures each new
worker instance on its own. A short remaining queue, a busy receiver or
an occupied shared link can leave an eligible worker idle. A broker from
an earlier build can still supply aggregate capacity during an upgrade.

A participating owner can reuse recent timings for the same worker instance,
physical receiving interface, resource request and output width. A fresh
delivery on that route must confirm the cached interval. Plot activity shows
the sample count and age when the estimate uses earlier deliveries.

Private invitation files also support unattended enrollment. On the creator,
run `xchplot2 compute invite worker-b.invite --name worker-b`. Transfer that
file privately to the worker and run `xchplot2 compute join worker-b.invite`.
Add `--background` to persist the worker. Issue a separate file for each
machine and delete transferred copies after enrollment.

Use `compute create` to start a persistent broker that workers can reach
between jobs. Use `compute create --no-start` on a new host to choose
settings before the first shared job. With the default `auto` broker route,
a shared job starts an embedded broker on an available port and advertises
it when LAN discovery is enabled. A configured broker address directs the
job to that broker. You can also run a broker explicitly with `compute broker`.

A plotting machine can use several independent pools at once. Run these
commands on the plotting machine.

```bash
xchplot2 compute discover
xchplot2 compute plotting add-pool POOL_ID
xchplot2 compute status
```

A running pooled `plot`, `fill` or `grow` picks up the new source.
A local `fill` can attach its first selected pool at a recoverable construction
boundary. The pool session needs a host RAM budget above 160 MiB, and the
current group's assembly workspace must also fit. An automatic fill that can
run locally can start or continue that way when the pool cannot supply usable
work within those limits. After a worker outage, it continues checking for
workers that can handle the remaining groups. A fill started with an enrolled
pool keeps its original plot identity through a fallback. After all plotting
sources are withdrawn, the full job budget is available for local generation
and construction.
On a routed network, supply
`compute plotting add-pool --broker HOST:PORT`.
Both this command and `compute join --broker HOST:PORT` try saved enrollments
at a new address before requesting membership. A moved broker can keep
pairing disabled. The command authenticates the new address before saving it.
An unchanged saved address can be reused while the broker is offline.
Use `compute plotting add-pool --invitation FILE` or `compute join FILE` to
import a private invitation offline. If you also supply a new `--broker`
address and authentication fails, the enrollment is saved.
Retry with `--pool ID --broker HOST:PORT` when the broker is reachable.
To withdraw a source, use
`compute plotting remove-pool POOL_ID`. Each accepted lease finishes with its
original worker. The credentials and plotter identity are retained. An explicit
`--compute-broker HOST:PORT` on a plotting job pins that job to one broker
in the primary enrollment.

The plotting machine assigns unstarted work using the workers and free
slots each broker reports, the owner's outstanding requests and measured
delivery times. A worker registered with two brokers in the same pool
contributes its available slots once. A member already in progress keeps
its lease and returns to the same plotting machine for assembly.
Jobs using a reviewed resource profile also check each proposed worker
against the hardware reservations recorded in that profile.

By default, the plotter measures available memory and budgets for local
generation, assembly and receiving remote work. Leave the resource flags
unset for automatic operation. To cap the whole job, use `--max-host-ram`.
For finer control, `fill --max-host-ram 48G --offer-ram 12G` permits up
to 12 GiB of that 48 GiB for local member generation. Remote workers
supply their own RAM.

On a worker, `compute join --offer-ram 8G` caps that launch. A background join
remembers its launch options across service restarts. A later join can change
the offer within the machine-wide ceilings set by `compute configure`.

Use `compute join --lend-when idle` to admit new work after five seconds
with CPU activity at or below 10%. A worker lending a GPU also measures that
adapter against the same threshold. A missing activity reading for an offered
resource keeps admission paused. Accepted tasks finish.
The default `available` policy uses current resource headroom. A machine set
to `idle` with `compute configure` keeps that restriction on subsequent joins.
`compute status --verbose` shows the selected launch policy with the saved
machine ceiling applied. A worker applies those settings when it starts.
Its live status reports whether it is currently admitting work.
You can also set `--offer-cpus`, `--offer-vram`, `--offer-slots` and
`--offer-backend` per launch or as machine-wide ceilings.

```bash
xchplot2 compute configure --offer-cpus 4 --offer-ram 8G --offer-vram 4G
xchplot2 compute status
```

Replace the former worker options `--host-bytes` and `--gpu-bytes` with
`--offer-ram` and `--offer-vram`. Plotting commands that used
`--compute-offer-*` now use `--offer-*`.

`compute configure --broker HOST:PORT` changes the saved worker pool's route.
Use `--pool ID` with `--broker` to edit another enrollment. Resource limits
apply machine-wide. Live job status identifies the pool for the saved worker
intent alongside the observed worker counts.

On a worker that also farms, run `xchplot2 compute join --harvester local`.
`--chia-root DIR` selects its local Chia configuration. The worker holds new
tasks while its recent lookup p95 reaches half the farming deadline. The
default deadline is eight seconds and `--farming-deadline-ms N` sets another.
If the configuration or log appears after startup, monitoring begins at the
current end of the log. Changes to the selected root's configuration can move
monitoring to a new local log during the same run.
Fast zero-eligible challenges are excluded from this pressure estimate.
Accepted tasks finish. Each broker sees that worker as paused, and the
worker's foreground output shows the lookup pressure. Live status reports the
reason when the worker can confirm it. When the tail recovers
or observations expire, the worker returns to its configured admission state.

On Windows and Linux, a compute worker that detects a lost GPU withdraws its
GPU capacity while continuing CPU and codec work. Its next GPU offer requires
a small generation in a fresh process to match the CPU reference. Recovery
needs enough host RAM for the additional runtime and output, and a uniquely
identifiable device. If a driver reports only the backend during concurrent
generation, active GPUs on that backend verify independently. The worker
retries with backoff while it accepts work.
`compute status` and the worker view of `status --live --tui` show the
driver error during recovery. After recovery, GPU members run in isolated
processes until the worker restarts. If only smaller plots fit when the GPU
recovers, a fresh process periodically checks whether larger ones can run.

A standalone worker adapts to its available CPUs and host RAM, with one
task slot and automatic CPU/GPU selection. Saved or explicit limits remain
caps. On Linux, the worker adjusts new offers when its cgroup CPU quota or
RAM limit changes. CPU offers also account for other processes sharing a
quota on the worker or its parent cgroup. For example,
with `--offer-cpus 2`, raising a one-CPU quota to four CPUs lets an idle
worker offer two. The worker rechecks available VRAM between assignments
and while idle.
When another application takes or releases GPU memory, the same worker can
change tiers, withdraw plot sizes or offer them again. Each tier includes the
backend's safety allowance and its own host RAM requirement. The broker uses
observed delivery times to estimate how quickly a busy worker can finish.
On Windows, a HIP worker also checks its OS-assigned memory budget and the
dedicated memory in use on its selected GPU. Set `--offer-vram` to a known
safe limit when Windows cannot identify the physical GPU or report these
counters. The Workers view shows **Waiting for GPU memory** when a selected
local GPU could resume after other applications release memory.

A GPU worker can encode the last member of a batch directly from its
pinned output buffer. Its host RAM reservation includes separate raw copies
only for earlier members and accounts for retained GPU buffers across tasks.
The worker releases its host output buffer if keeping it would prevent
admission of another member at the same k. It checks after delivery and
when a later capacity update detects memory pressure while the GPU is idle.
Its device tables stay available for the next job.
For a standalone worker, a reusable output buffer that the GPU runtime
guarantees is page-locked counts toward the worker's existing resident
memory. This also covers buffers the operating system reports as shared.
When the worker keeps a buffer for reuse, it reports the remaining RAM and
the revised per-job memory requirement together. Each broker can use the
new figures to admit its next queued job as the previous lease finishes.
A pooled job budgets for local generation, construction, coordination and optional remote encoding within its host limit.
A worker registers with up to 128 brokers by default. Save another limit with
`compute configure --max-brokers N`, or override it with
`compute join --max-brokers N` (1..4096) for the current lending session.
A background worker reuses that override when its service restarts.
Each registration reserves transport RAM. With discovery enabled, workers can
register with fewer brokers than their saved ceiling to leave room for generation. An explicit
`compute join --max-brokers N` requests that transport capacity at startup
and reports an error if the offered RAM cannot hold it.
Status reports deferred brokers when the limit is
reached. Idle registrations rotate to admit waiting brokers; granted or active
work keeps its registration until its reservation is released.
For large registries or slow links, raise each dedicated broker's `--worker-ms`
above the full refresh cycle; the default registration expiry is 30 seconds.
Refreshes use bounded concurrency, so an oversized limit can otherwise cause
idle registrations to expire between visits.
Explicit service flags override saved defaults. Admission and retries adapt
to available workers and measured task/transfer cost; discovery alone does
not guarantee that a worker has enough capacity for a particular task.

`compute status` authenticates live brokers and workers and summarizes their
availability and work. Add `-v` to see saved defaults, certificate expiry,
identities, owners, jobs, queue wait reasons, offered resources, broker
reservations and actual worker usage. A worker shared by
several brokers enforces its total limit locally; a broker's reservation view
is not a pool-wide capacity measurement.
The foreground worker reports its authenticated broker registrations. Run
`compute status` on the plotting host to check its connection back to the
worker. During plotting, `--progress` reports members generated, bytes
received, members assembled and files published by the current process.
Received bytes include retry traffic and local executor transfers.

```bash
xchplot2 compute status --json
xchplot2 compute status --broker 192.168.1.10:18444 --tui
xchplot2 compute status --worker 192.168.1.12:18445 --tui
xchplot2 compute pause
xchplot2 compute drain
xchplot2 compute resume
```

For a standalone broker, use `compute status --broker auto --tui`. It looks
up brokers for the selected enrollment using its saved route and LAN
discovery. You can also specify the exact address with `--broker HOST:PORT`.
**Overview** shows registered workers, reservations, queued and running tasks,
and validated deliveries since the broker started. Its seconds per member use
generation deliveries over the last minute observed by the dashboard. Codec
chunks have their own count, and payload bytes cover both kinds of work. Older
brokers show **Unreported** for delivery measurements they do not supply.
**Workers** shows each worker's availability. **Tasks** shows each assignment
or reason for waiting. With a saved enrollment, press `a` for instructions to
add a worker. Repeat `--broker HOST:PORT` to watch several brokers in one
enrollment and press `[` or `]` to switch. Use `compute status -v` for a
one-time text report or `--json` for scripts. These include validated delivery
counts and capacity when the broker reports them.

During `fill --tui`, **Workers** compares the pools supplying this job. Counts
cover generation members this plotting process has accepted. Each pool's pace
uses the same elapsed interval, up to 60 seconds, including time spent waiting.
Each delivery counts toward the pool that assigned it, including when the
plotting host has several routes to a worker. **Operations** measures members
published on disk.
Select a pool and press `a` for worker setup or press `b` to manage
pools for plotting. On a lending machine, `compute join --tui` lets you
choose a pool. Press `i` in the picker for the full ID and broker address.

With no role selected, `compute status --tui` follows this machine's enrolled
worker first. A broker-only host can show its authenticated local broker. Use
`--worker HOST:PORT` to watch a particular worker in the selected pool. Results
and bytes sent include work delivered before you opened the dashboard. The
Activity list starts when you open the view. If the same worker restarts, the
dashboard records the restart and shows totals for the new process. Older
workers can show `Unreported` for delivery totals. If you started a worker
using explicit TLS files, its detach message includes the `--worker`, `--ca`,
`--cert` and `--key` arguments needed to reopen it.

`pause` stops new tasks while accepted tasks finish. `drain` also
changes to `drained` after accepted work finishes; `resume` allows new tasks.
Only the worker's own enrolled identity can control it. Enrolled workers save
pause/drain/resume intent privately before acknowledging it. If the reply
times out, use `compute status --worker HOST:PORT` to see whether the change
took effect. Intent survives
service restarts, automatic-executor replacement and certificate renewal; a
restarted draining worker is drained until explicitly resumed. Controls on
unmanaged workers using explicit TLS files last only for that process. Status
reports this distinction. Use `--worker HOST:PORT` to query or control a worker
when discovery is unavailable. Explicit endpoints select the services to
query. By default, status checks selected plotting pools and the saved
broker addresses for the worker's selected pool. Worker controls use that
pool's routes. Both can discover additional addresses when LAN discovery is on.
Use `compute status --pool ID` to query an inactive enrollment explicitly.
`--limit` bounds each broker section (default 128, maximum 4096);
`--timeout-ms` bounds network queries, including hostname resolution
(default 5000). A timed-out operating system lookup can finish in the
background. Each process allows up to four such lookups at once. JSON
includes errors and truncation indicators. Live pages can change while being read.

Discovery advertisements are untrusted hints. Status and work connections
require mutual TLS in the enrolled pool. Builds can collaborate when their
wire protocol and explicit task, generation, codec and representation contracts
agree. Source-build identity is diagnostic provenance. Generation and codec
eligibility are checked separately; incompatible work is not scheduled.
Compatible releases can be rolled through workers without rebuilding every
machine together. A wire-protocol change requires upgrading brokers, workers
and plotting hosts together. This version uses compute protocol 8. Drain
workers and wait for `drained` before replacing services. Preserve the saved
enrollment directory, restart services, then run `compute resume` on the
drained workers to accept new tasks.

### Background workers and brokers

Use `compute join --background` to start lending now and at future logins,
and `compute leave` to finish accepted work and disable the worker. Use
`compute create` to start a persistent broker. The service commands give
direct access to their user-service definitions and controls.

```bash
xchplot2 compute service print
xchplot2 compute service install
xchplot2 compute service status
xchplot2 compute service restart
xchplot2 compute service remove
```

The default role is `worker`; add `--role broker` for a dedicated broker.
`print` displays the definition without installing or starting it. `install`
starts the service and arranges subsequent startup. `start`, `stop`, `restart`
and `remove` act only on the service generated for this identity. Use
`compute drain` on workers and wait for `drained` before stopping if accepted
tasks should finish first. This also applies to workers still running an
older executable during an upgrade. Restart after changing saved defaults or replacing
the executable. After restarting a drained worker, run `compute resume` to
accept new tasks; restarting alone does not clear its saved drain setting.

`compute create`, `compute join --background`, and service installation,
start and restart wait for the broker listener or the local worker executor
to be ready. A worker can start while its broker is offline. If the first
start fails, the enrollment and settings are saved. For an occupied port,
free the port and retry the command shown, or use `compute create
--broker-port PORT` or `compute join --background --listen HOST:PORT`
with an available port. Include the same `--directory` for a custom setup.
`compute create` authenticates the local broker on the requested port and
saves an address on a listening IP family. A retry applies staged listener
and discovery settings to the running service.

Background brokers use the port and interfaces saved by `compute create`
or `compute configure`. To update an older broker service definition that
reads the user's default TOML at startup, run `compute service install --role
broker` followed by `compute service restart --role broker`.

An Intel GPU worker can remain registered after a compute-engine reset.
If Level Zero reports `DEVICE_LOST` and subsequent jobs on that worker
fail, restart the worker when idle to create a fresh GPU context. Confirm
the next completed job reports a member from that worker.

Linux uses a systemd user service; logout behavior follows the system's user
manager policy. Windows uses Task Scheduler at user login, without elevation,
and requires that user to remain logged in. The native Windows service path
is experimental. A restart waits for the previous compute process to exit.
Use `compute service status` to check the task and `compute status` to confirm
that the worker has rejoined the pool.

### Networks and dedicated brokers

Run `xchplot2 compute discover` on a worker or plotting host to see nearby
pools and saved memberships before enrolling. It shows each advertised
machine name, pool ID and address. Use `--interface NAME` to select a network, `-v` for full pool IDs or
`--json` for scripts. Seeing an announcement does not enroll the machine.

LAN discovery uses mDNS/DNS-SD on active multicast interfaces. It excludes
loopback and point-to-point VPNs unless selected explicitly. Sharing listeners
accept the selected networks plus loopback. Interface changes are refreshed
automatically. IPv4 and IPv6 are supported; write IPv6 endpoints as
`[address]:port`, with a scope on link-local addresses such as
`[fe80::1234%enp3s0]:18444`. On Windows, select an adapter by its name or
interface index; `lo` selects loopback on either platform. Choose interfaces
explicitly when needed:

```bash
xchplot2 compute configure --interface enp3s0 --interface wg0
xchplot2 compute configure --interface auto
```

Discovery stays on the local link. If a worker cannot see the pool, use
`xchplot2 compute join --broker HOST:PORT`. For a pool started by `fill`,
select the pool in **Workers** and press Enter to see its current broker port.
Use the plotting machine’s LAN address. On a point-to-point VPN or an interface
without multicast support, also select the worker interface so it can receive
plotting requests, for example `xchplot2 compute join --broker HOST:PORT --interface wg0`.

To use a dedicated broker with a fixed address, run it on an enrolled
machine and configure the participating machines.

```bash
# Dedicated machine; default TCP port 18444:
xchplot2 compute broker
# On participating machines:
xchplot2 compute configure --broker 192.168.1.10:18444
# Return a plotting host to an embedded broker per job:
xchplot2 compute configure --broker auto
```

`compute join --broker HOST:PORT` can repeat direct addresses and also
browse discovered brokers. When IPv4 and IPv6 both reach the same broker,
the worker counts it once and keeps its working plot-data address. A newly
discovered broker can use the remaining capacity. With `--discovery off`,
a standalone worker needs a direct broker. Broker and worker `--listen` / `--advertise`
options override saved listener settings. Save predictable ports with
`compute configure --broker-port 18444 --worker-port 18445`, then restart
the affected services. On a machine with no saved compute enrollment, a
foreground join chooses an available port and a background join defaults to
TCP 18445. A machine with an existing enrollment keeps its configured worker
port, including `0` for an available port. Use `--worker-port 18445` when a
firewall rule requires the same port across logins. Ordinary local generation needs no
worker listener. Changing a local dedicated broker port updates its matching saved
loopback route. Update explicit routes on remote machines to use the new port.
Older compute profiles default to TCP 18444 for the broker and an available
port for the worker. Set `--worker-port 0` to select an available worker port.
Embedded per-job brokers choose available ports. Use a persistent broker
when a firewall rule requires a fixed port.
The current build reads older compute profiles automatically. Newly saved
profiles include listener ports and require a build that supports them.
Pools created by a first fill record the local seed namespace and whether
this machine has chosen a pool for lending. New first-fill profiles use
format 10. Use this build or a newer compatible build to reopen them.

On a host with separate management and plotting links, the broker handles
leases. The plotting host connects to the worker's advertised address for
plot data. For example, with `10.10.10.2` on the plotting host and
`10.10.10.1` on the GPU worker, these commands use the dedicated link.

```bash
# Plotting host
xchplot2 compute broker --listen 10.10.10.2:18444 --discovery off
# GPU worker
xchplot2 compute join --broker 10.10.10.2:18444 --listen 10.10.10.1:18445 \
  --advertise 10.10.10.1:18445 --discovery off --offer-backend gpu
```

Use `--compute-broker 10.10.10.2:18444` on the plotting job. An existing
broker can also stay on its management address. In that case use its address
for both broker options and keep the worker listener and advertisement on
the dedicated link. The plotting host must be able to reach the advertised
worker port.

To see why a worker received a plotting task, start `compute broker` with
`--phase-timing on`. The log shows the output format, selected worker,
estimated delivery time and reason for each generation grant. This covers
groups assembled in RAM and groups built from HDD scratch.

A worker using explicit `--ca`, `--cert` and `--key` files runs in the
foreground. Enroll the machine with `compute join` to use `--background`.
With explicit TLS credentials, a broker or worker accepts connections on its
bound address. Use `--interface NAME` to restrict a wildcard listener to
selected interfaces plus loopback. LAN discovery and pairing require saved
enrollment.
When `--listen` specifies a hostname, the listener binds the available
local addresses for that name on the same port. Discovery advertises the
bound routes on the selected interfaces.
For a wildcard worker listener, registration uses a bound address on the
interface leading to the broker, including when the two listeners use different
address families. If that interface has only link-local IPv6, a plotting host
on the same link selects its own interface and checks the worker's certificate.
Use `--advertise HOST:PORT` for a separate plotting link. On a link-local-only
LAN with older builds, supply an advertised address scoped for the plotting host.

Firewalls must permit the chosen TCP listeners and UDP 5353 when discovery is
enabled. On each machine, `compute firewall` prints commands for its saved
listeners, inbound role (`broker`, `worker`, or `both`) and the peer addresses
or LAN subnet you permit. A worker's saved `compute join --listen HOST:PORT`
takes precedence over `--worker-port` across restarts. To switch back to the
configured default, run `compute leave` and then `compute join`. Add
`--background` to the join command to run the worker in the background. A specific
bind address limits the worker TCP rules to that address and its address
family. Regenerate the rules if a listener hostname changes address.

```bash
# Broker host with its LAN interface in the FedoraServer zone
xchplot2 compute firewall --firewall firewalld --zone FedoraServer --role broker --from 192.168.1.0/24
# Worker host using UFW on enp3s0
xchplot2 compute firewall --firewall ufw --interface enp3s0 --role worker --from 192.168.1.0/24
```

On Windows, `compute firewall --firewall windows --role worker --from 192.168.1.0/24`
prints source-scoped PowerShell rules. Add `--interface "Ethernet 2"` to limit
them to a named adapter. When the saved configuration uses an interface index
or `lo`, the command prints the corresponding Windows adapter alias. Review
the commands and run them in an elevated shell.
The firewalld commands add both
runtime and permanent rules. The UFW commands use the selected or saved
interfaces. Use `--discovery off` for direct routes without mDNS, and repeat
`--from` for additional IPv4 or IPv6 peers. Use `firewall-cmd --get-active-zones`
to find the zone assigned to the LAN interface. Select the VPN interface when
allowing connections over a VPN. For rule management, see the
[firewalld rich-rule reference](https://firewalld.org/documentation/man-pages/firewalld.richlanguage.html)
and [UFW manual](https://manpages.ubuntu.com/manpages/jammy/man8/ufw.8.html).

The saved setup is in `$XDG_CONFIG_HOME/xchplot2/compute`, falling back to
`$HOME/.config/xchplot2/compute`; Windows instead defaults to
`%LOCALAPPDATA%\xchplot2\compute` when `XDG_CONFIG_HOME` is unset.
If neither account path is absolute, planning and plotting use local resources by default.
`compute ... --directory DIR` or plotting's
`--compute-directory DIR` selects another setup. Pool credentials and
exported invitations require a location that enforces owner-only access.
You can keep the default setup when your plot destination is a shared volume.
Preserve the setup for recovery:
the stable node identity scopes fixed seeds, so the same supplied seed on two
enrolled plotting machines creates different plot identities. New scoped
plot manifests record their storage owner so `plot --resume` can check a
supplied seed after changing compute setups. To recover an older scoped
manifest after losing its setup, use `batch FILE --resume` or omit `--seed`
and select the original file with `plot --resume --manifest FILE`.

### Overrides and interruption

`--compute off` disables automatic sharing for a plotting command.
`--compute-local off` delegates member generation to pool workers. The
plotting machine still receives the results and assembles the files.
Use `--devices cpu` or `--devices gpu` to select a backend for remote workers.
`--devices all` allows either backend. A plotting machine with only CPUs can
use GPU workers in any of its selected pools.
Local device selections such as `--device 0`, `--devices gpu0`, and
`--devices cpu0,gpu0` require local compute.
`--compute-broker HOST:PORT` overrides the saved broker for one job.
Advanced direct connections can still supply `--compute-owner-id`,
`--compute-ca`, `--compute-cert` and `--compute-key`; the broker and worker
help list their corresponding TLS flags. No enrollment files are needed for
that explicit interface. It does not keep a signed membership registry or
propagate policy updates; use saved enrollment for managed revocation and
renewal. An enrolled peer still applies its own policy to direct connections.

`--compute-owner-id ID` overrides an enrolled machine's storage-owner
namespace and uses that same ID on every selected broker for
`--owner-share ID:WEIGHT`. Use a distinct explicit ID for each concurrent
job. Finishing the job releases its owner slot. If a named owner disconnects,
a full broker can reuse its slot after its work and lease interval have ended.
By default, automatic jobs get temporary broker owners. New grouped
`plot` and `fill` jobs retain the enrolled machine's key namespace even
when it has removed its last plotting pool. Resuming a saved job preserves
its original plot identities.

`--compute-inflight N` bounds outstanding work, `--compute-codec-ram auto|SIZE`
controls the optional encoding partition (`0` disables it), and
`--compute-timeout-ms N` / `--compute-socket-timeout-ms N` bound task and socket
waits. The defaults are one hour per task and 30 seconds per socket operation.
The socket timeout accepts 1 to 3600000 milliseconds on the owner, worker
(`compute join --tls-timeout-ms`) and broker (`compute broker --timeout-ms`).
The worker's `--task-timeout-ms` also bounds execution and transfer.
If a worker task times out and the fill stops, check the workers with
`xchplot2 compute status`, then rerun the same fill command. It resumes
the saved job and keeps its published groups.
If a task expires during admission, a short control deadline lets the worker
receive the broker's acknowledgement and release the slot. The original
deadline still bounds execution.
When a worker pauses or its queue fills before it starts a task, it can
confirm the refusal directly with the broker. The broker can assign a retry
to that worker once it has capacity, even if the owner's upload was interrupted.
If the connection breaks during execution, the owner can retry on another
eligible worker as soon as it reports the lost transfer. The broker keeps
the original worker's resources reserved until it finishes or its lease
expires. Only the current attempt can deliver the result.
When the plotting host moves a task, a worker that confirms the withdrawal
with its broker clears the task from its active count. With
`--phase-timing on`, its log shows `pool-task-withdrawal`. Older workers
may report a closed connection for the same handoff.
If a worker reports zero T1 matches before sending any plot data, the owner
can retry the same member or batch once on another available executor. If
that retry has no available executor, the error names the failing worker
and instance. The original task deadline still applies.

`--compute-frame-bytes SIZE` bounds each task data frame. The owner accepts
4096 bytes to 16 MiB. The worker's `--max-frame-bytes` accepts 4096 to
67108864 bytes, up to its `--max-task-bytes` setting. The owner and
worker negotiate the smaller frame size and task timeout before sending work.
With an older peer, match the frame sizes. Older workers also require the
owner's task timeout to fit their configured limit. Local offer overrides
are `--offer-cpus`, `--offer-ram`, `--offer-vram`,
`--offer-slots`, and `--offer-backend`. `compute join --help`
lists standalone task, thread, window and transport limits.

For pooled construction, `--compute-output auto|packed|encoded` selects the
preferred form of worker output. Packed members can stream directly into
temporary HDD space as bounded tiles. Encoded output carries compressed
contributions, or a complete fresh group when the worker and destination can
admit it. With `--compute-local off --compute-output encoded`, a fresh group
can wait for a worker to join. If the worker can take only one member at a
time, the owner can assemble the group from those members. Near the
destination's space limit the owner can probe with a single
compressed member. Recovery follows the saved construction transaction.

When the last file is a new one-member group, automatic mode can give the work
to an idle GPU on the plotting machine immediately. A measured faster worker
can still deliver that member. The worker estimates the space for an encoded
group before transmission. Upgrading the sending worker gives tighter space
estimates on nearly full destinations. If the owner declines the proposal,
`--phase-timing on` reports the limiting resource and the required and
available bytes under `fresh_manifest_declined`.

With I/O and generation overlap enabled, an owner with multiple CPU workers
can validate a packed tile while receiving the next frame. This uses the
configured CPU pool and reuses the existing network buffer. When staging
encoded contributions on scratch storage, the owner budgets one additional
frame per concurrent receiver. It can read that frame while validating and
writing the previous chunks. A single-CPU owner consumes each frame inline.
With a compatible GPU and at least two worker CPU threads, the owner can
send several ready members in one lease. With multiple eligible slots, it
shares them among ready destinations with the same k and strength.
A single destination can spread its ready members across GPUs. With one slot,
the owner can also combine requests from different destinations.
Once a new worker starts returning its first packed member, the owner can
count the time since it sent the request. If that already exceeds a measured
worker's expected time to finish a batch, the measured worker can resume
batching. As the last destinations finish, the owner can also keep a batch
together when every eligible route has been measured and that worker can
finish the batch before any other could deliver one member. It checks the
granted worker and endpoint before sending the member IDs. New arrivals can
still receive single-member probes.
When several destinations have enough RAM to receive independently, the
owner can reserve a measured batch on a fast worker while another destination
tries a new worker. The other destinations can submit work as soon as the
broker grants the batch. If the worker leaves or the receive budget shrinks,
the owner can send the original members individually.
The broker reports a common batch width and the number of slots that can
stream each independent batch size within the workers' CPU and memory budgets.
The GPU generates and sorts the next member while the worker encodes the
preceding member. Both members use the same pinned output
buffer in turn. Each receiver gets its own ordered compressed chunks.
This works when the worker has RAM for only one raw member. Encoding can
reduce its CPU thread count between windows as other work needs the host.
The owner budgets each scratch receiver, and disk pressure limits queued destinations.

With multiple rotating destinations, automatic selection starts with the
available worker and storage bandwidth. When a writer has more groups to
produce, it samples independent writer counts and both output forms through
durable publication. It tests intermediate writer counts around the fastest
measured width. As drives finish or become available, it can reuse the
fastest measured combination that still fits. When
the worker slots for whole-group streams are occupied, another destination
can receive packed members and assemble them on the storage host.

When assembling groups in RAM on an SSD or a filesystem of unknown disk
type, the owner can split the first group among available workers. If more
groups remain, it can try receiving a whole group from one worker and compare
how long each approach takes to publish on that drive. Directories on the
same drive can receive work concurrently, but overlapping writes share the
drive's bandwidth. While one group writes, the owner can receive members
for the next group in spare RAM. It first checks the remaining work, worker
capacity and space for both files. To estimate when it will need those
members, it times completed windows of packing and writing and accounts for
the final checkpoint. If the plotting host also offers compute, it can use
an idle remote worker for the part expected to fit in that window. Normal
generation takes over when the next file is ready.

The controller also times real scratch writes and completed publications,
including the wait to flush them. If a drive slows after its write cache
fills, these timings change where subsequent work is assigned. Farming reads
have their own measurements. An otherwise idle slow drive remains eligible
when it can help, and these measurements add no benchmark writes.

With one destination and remote generation, an additional GPU can also
generate the first member of a later file in spare RAM. The owner uses
files already admitted by the farm plan and keeps room for the current
file and its successor. It considers the GPU's delivery time and whether
its network traffic can fit alongside the current workers. When that file
comes due, the owner uses the validated member if it has arrived. Otherwise
it starts ordinary generation immediately. This also lets a fill continue
when a worker leaves while producing a later member.

When one GPU streams complete groups to the writer, another GPU can prepare
a later group in spare RAM. With separate network interfaces, the second
worker can prepare later files while the writer finishes a slow disk flush.
When several workers can prepare a group, the owner favors the one measured
to deliver it first. It keeps a faster worker and its network link available
if they will be needed sooner for the next file.
On a shared interface the owner needs timings from both workers before
trying an overlap. It watches the current transfer and stops
the trial if the writer falls behind. It compares the time saved publishing
the buffered group with the time the trial cost the current file. Once the
owner has verified a group in RAM, its worker can start another group or
disconnect. The owner keeps enough memory for the next file even if it
has to request the members again. Files become ready for farming in their
planned order.

When several HDDs can write independently, the owner can compare how long
workers take to deliver packed members and complete encoded groups. It can
also use timings from comparable completed fills. When the timings favor
complete groups, independent writers can receive them concurrently. Without
those timings, it can try one encoded group while a second worker and writer
handle packed members. If several workers are available, a new worker
first delivers a member so the owner can estimate whether a whole group
will arrive within the task timeout. Comparable fills can establish a
preference for whole groups when the worker instances and endpoints still
match. Current delivery times take precedence, especially a measured
delivery of the same group size. If the selected worker cannot start the
trial immediately or its whole-group stream times out, the owner can finish
that destination from individual members. Published groups stay available
for farming.
When disk I/O is slowing farming, the planner limits new pooled work on
the affected HDDs and suspends writer trials there.
`--compute-writers N` requests up to N active pooled HDD destinations for
a repeatable comparison. The default is `auto`. The plotting JSON includes
the peak active destinations, packed members streamed to scratch, fresh
groups received from workers, and counts of independent contribution leases
and members. Set `--phase-timing on` on the worker to
see member generation and chunk encoding wall times. For independent
contributions, `pinned output wait` measures how long the preceding consumer
holds the buffer before the device-to-host copy. Packed GPU generation
can overlap its output callback, so its generation time includes backpressure
from the receiver.
The Workers tab shows each worker's failed assignments and the latest
reason alongside its validated deliveries. With phase timing enabled,
the owner identifies failed assignments
by worker instance, sequence and attempt. The worker logs the reason for
a failure after it accepts the lease. These fields let you match failures
to retries across the two machines.

An optional remote encoding probe uses recent broker timings and available
CPU and task slots to decide whether it can finish within the local encoding
time. Probes back off after repeated failures while local encoding
continues. The owner passes the remaining time for a codec window to the
broker. If that time runs out before a worker starts, the broker releases
the reservation so generation can use the slot.
When a window spans several network requests, the owner compares
local encoding with each worker's total time per byte across its share of that
window. Plotting JSON distinguishes calibration attempts, declined or failed
codec windows and unavailable windows, and retains the latest bounded failure
message in `pool_codec_last_failure`. These counters are separate from completed
generation tasks.

Workers may arrive or leave while jobs run. Lost or expired work is retried
without publishing incomplete results. Available local compute permits
fallback during broker outages. A storage-only job waits within its task
deadline. If a broker's task table is full, the owner can use another selected
broker with an eligible worker. A pinned request waits for its broker to
admit it. Expired requests preserve recovery state. Broker
restarts fence old leases; plot commits remain on their storage owners.
Stopping a job also stops any broker and executor it owns. Other local jobs
can take over the executor and retry unfinished work.

### Membership renewal and revocation

Enrollment files and invitations use owner-only permissions. The pool creator
holds the signing authority. Inspect its registry and revoke a stable node ID:

```bash
xchplot2 compute members
xchplot2 compute revoke NODE_ID
xchplot2 compute policy-export pool.policy
```

Revocation applies to that node, including replacement certificates. Signed
policy updates propagate over authenticated connections and are checked on
existing connections before further operations. Disconnected members cannot
learn a new revocation until they reconnect or import the policy with
`compute policy-import pool.policy`. Distribute it to every remaining member
when excluding a machine. The registry holds up to 1024 stable nodes. Members
created by an older build may be absent from the registry until renewal;
the authority can still revoke their node IDs explicitly.

To rotate a machine's certificate while preserving its node ID and seeded
plot namespace, run these commands on the indicated machines:

```bash
# Machine being renewed:
xchplot2 compute renew-request machine.request
# Pool creator, after receiving that request:
xchplot2 compute renew-sign machine.request machine.replacement
# Original machine, after receiving the replacement:
xchplot2 compute renew-import machine.replacement
```

The authority saves the replacement before it supersedes the current
certificate. Restart the renewed machine's services to use the new credentials.
Repeat the same command and file paths if interrupted. Renewal retains the
pending key and signed response for recovery. Certificates last at most one year and
cannot outlive the pool authority. An expired leaf can be renewed while the
saved private key and authority remain valid. The authority lasts ten years;
its expiry or loss of its signing key requires a new pool and re-enrollment.
Lost machine credentials also require re-enrollment unless a private backup
is available. Keep plot manifests for recovery of existing output identities.

## Configuration and argument files

`--config FILE` loads a configuration file. Without it, xchplot2 looks for
`$XDG_CONFIG_HOME/xchplot2/config.toml`, falling back to
`$HOME/.config/xchplot2/config.toml` (on Windows, `%APPDATA%\xchplot2\config.toml`).
If that file is absent, commands use their built-in defaults. An existing
configuration must be readable and valid. A file named with `--config`
must also exist. Configuration errors stop the command before work starts.
The supported syntax is a small TOML
subset with named sections, scalar `key = value` entries, double-quoted
strings, and `#` or `;` comments. Specify each key once per section.
Double-quote values that contain spaces or literal delimiters. Paths and
addresses such as `/mnt/plots` and `[::1]:18444` work unquoted.
Inside quotes, use `\\` for a backslash and `\"` for a double quote.
Arrays, nested tables, and multiline strings are unsupported.

Use long option names without `--`. Keys before the first section apply
to every command. Entries in `[defaults]` override those keys. A command
section such as `[plot]`, `[fill]`, or `[bench]` overrides the defaults.
Use `[compute]` for shared compute options, `[compute.join]` or
`[compute.broker]` for a specific compute command, and
`[compute.plotting.add-pool]` or `[compute.plotting.remove-pool]` for a
plotting action. Explicit command-line options take precedence. xchplot2 checks
section names, option names, and option values throughout the file before
starting a job. It checks paths, available resources, and options that depend
on one another when it runs the selected command.

Farm inspection and control commands apply the defaults their mode accepts.
For example, `plan --metadata-only` and `plan --assess-jobs` read the saved
harvester profile even when `[plan]` sets `harvester` for new plans.

Supply `--harvester-log DIR FILE` and `--relocate OLD NEW` on the command line
or in an argument file. Each requires two paths, and each configuration entry
holds one scalar value.

```toml
[plot]
out = "/mnt/plots"
num = 10

[bench]
k = 28
num = 10
warmup = 2
devices = "gpu"
keep = false
```

Save this as `plotter.toml`, then supply the remaining arguments normally:

```bash
xchplot2 plot --config plotter.toml -f <farmer-pk> -c <pool-contract-address>
xchplot2 bench --config plotter.toml -o /scratch --num 3
```

### Argument files

`@FILE` inserts whitespace-separated arguments from a file. For example,
save these lines in `bench.args`:

```text
# Reusable benchmark options
--k 28
--num 10
--warmup 2
--devices gpu
```

```bash
xchplot2 bench @bench.args -o /scratch --num 3
```

Numeric arguments must consume the whole value: `28junk` is rejected rather
than interpreted as `28`. Decimal integers retain optional signs and leading
whitespace; size arguments retain their documented units and fractional forms.

Later flags override earlier values. `@~/bench.args` expands the leading
`~/` in the argument-file path. If the file cannot be opened or read, the
command exits before starting work. Inside the file, `#` starts a comment;
shell quoting, variable expansion, and nested argument files are unsupported.
Use the configuration file or directly quoted CLI arguments for paths with
spaces. For `plan` and `fill` destination lists, use
[`--paths-from` or `--paths0-from`](#grouped-plotting-and-drive-filling).
Pass `--config` directly on the command line, not inside an argument file.

## Plot indices and collections

Every ordinary v2 group starts at member index zero. `plot -n N` writes N
independent `.gplot` groups with fresh keys. `--group-members M` chooses
how many members each file contains.
`--seed` and saved-job resume preserve those identities. The collection number (u8)
selects a challenge-isolation boundary. Every member of a group shares its
group ID and memo; its ID is SHA-256 of `group_id || u16_be(index) || collection`.
For `plot`, `--collection N` (`-g N`) chooses one number from 0 through 255
for every file in that command. It defaults to 0. For a new `plan` or `fill`,
the same option sets the first collection on each drive. Each subsequent
file advances the number, wrapping from 255 to 0. Omit the option to let
the planner spread collections across the farming filter. [Farming layout](#farming-layout)
In planner JSON, each destination's `collection_slots` counts the collections
available per identity family. For PoS2 plots, the `collection` field in
inventory JSON (schema 3 and later) gives the number read from the plot header.

The official version 2 format from
[pos2-chip PR #118](https://github.com/Chia-Network/pos2-chip/pull/118)
stores a group size and assumes member indices start at zero. Installed
`plot`, `fill` and `grow` commands write this ordinary format. The separate
[experimental grouped-job runner](contrib/pos2-reference/README.md#experimental-grouped-jobs)
retains shared-ID files with nonzero starting indices. Those files require
the explicitly marked 0x82 reader extension, which unmodified upstream
readers cannot read.

PoS2 1.0 changes the Feistel cipher as well as the file format. Old raw plots,
earlier experimental groups, and saved jobs require replotting; renaming or
rewriting their headers is insufficient. `--testnet` / `-T` are rejected:
PoS2 no longer has a separate testnet Xs hash. Both pool modes now use the
V2 taproot derivation in
[chia-blockchain PR #21500](https://github.com/Chia-Network/chia-blockchain/pull/21500).
[Farmer plot-group integration](https://github.com/Chia-Network/chia-blockchain/pull/21566)
merged on 2026-10-28. Development integration and format/proof interoperability
do not establish support in a released farmer or network activation.

## Devices and CPU workers

`xchplot2 devices` lists each visible GPU by model and shows its `--devices`
selector. GPU numbers follow the plotting runtime's visible device order and
can differ from a system monitor. To match identical cards on NVIDIA systems,
compare the PCI addresses in `xchplot2 devices -v` with
`nvidia-smi --query-gpu=index,name,pci.bus_id --format=csv`.

PCI selection also works with the worker’s `--device` option, for example
`xchplot2 compute join --device pci:0000:01:00.0`. If several runtime devices
share an address and there is no unique backend choice, use the index beside
the intended device.

An ordinary single-member `plot` without shared compute uses one GPU by default.
Grouped plotting and `fill` can select eligible CPU and GPU resources
automatically. CPU plotting uses xchplot2's native C++ member generator.
A CPU worker generates and sorts the member in RAM, then hands the fragments to
the plot writer. The RAM estimate accounts for k, strength and the number of CPU
threads. Supported plot sizes are even k values from 18 through 28. Strength ranges
from 2 through the smaller of 17 and k − 3. When all match targets for a key fit in one bucket, threads share a read-only
index and can skip the temporary query table.
The SYCL and CUDA-only builds use the same generator. When CPU and GPU workers
share a batch, the scheduler starts with estimates for the selected k and
strength. It uses observed completion times to decide whether another member
on a slower worker will shorten the job.

Combine selectors with commas:

| Selector | Workers |
|---|---|
| `0` or `gpu0` | One GPU by its current xchplot2 index |
| `pci:0000:01:00.0` | The GPU at that PCI address on this machine. Copy its address from `xchplot2 devices -v`. |
| `gpu` | Every GPU eligible for automatic plotting |
| `cpu` | Every CPU NUMA node available to the process |
| `cpu1` | One CPU NUMA node |
| `all` or `gpu,cpu` | Every eligible GPU and available CPU NUMA node |

```bash
xchplot2 plot ... --devices gpu
xchplot2 plot ... --devices 0,2,cpu
xchplot2 plot ... --devices pci:0000:01:00.0:tiny,cpu
xchplot2 plot ... --cpu
xchplot2 plot ... --devices cpu --cpu-workers 2
```

Ordinarily, `plot` and `batch` distribute independent plots through a shared queue,
with one worker per GPU. Repeated selectors are deduplicated. Each GPU
chooses a tier from its own free VRAM; host memory scales with the workers
and their tiers. Storage, CPU compression, and PCIe bandwidth are shared.

### CPU worker count and NUMA

`--cpu-workers auto|max|N|off` sets the count **per selected NUMA node**.
Selecting a nonzero count also opts in to CPU plotting. `auto` starts from
four workers per node when CPU-only, or one per node beside a GPU, then
reduces the count to fit available RAM and CPUs. `max` allows one worker
per available logical CPU on each selected node, subject to RAM. An explicit
`N` requests up to that many workers per node. Available host RAM and the
Linux CPU quota limit their combined count.
`0` or `off` disables CPU workers even with `--devices all`.

Each CPU worker needs its own working set. Before each new plot, it checks
available RAM again and waits for a peer to free memory if necessary. It
retires after five minutes if memory stays unavailable.
Use `--reserve-ram SIZE` to keep RAM available for other work.

CPU workers run at nice +10 by default and are pinned to their selected NUMA
node on Linux. Device enumeration and worker placement honor the inherited
affinity mask, including `taskset` and cpuset limits. Automatic thread budgets
and worker offers also honor the tightest Linux cgroup CPU quota. They use
whole CPU lanes, rounded down, with one lane for a positive quota below one CPU.
The native generator sizes its thread team from the available CPUs and
its input size. Each worker reserves its own table memory before generation.
The writer uses the existing shared compression pool.

```text
[cpu1#0] pinned to NUMA node 1 (cpus 32-63)
```

For a running plotter, inspect all thread masks with:

```bash
grep -h Cpus_allowed_list /proc/$(pgrep -n xchplot2)/task/*/status | sort | uniq -c
```

Use
[`bench`](#benchmarking) on your machine before increasing worker counts.

### Batch completion and worker rates

With `-v`, multi-worker jobs report each worker's rate and suggested batch
sizes that reduce idle time at the end. A slower CPU or GPU takes another
plot when it can help finish the job. It stands down when faster workers can
finish all the queued plots sooner. This estimate accounts for whole plots
and work each device already has in flight.

Shared stderr lines may interleave between workers. The stdout paths identify
successfully completed outputs; see [plotting and recovery](#plotting-and-recovery).

### Per-GPU streaming tier

Append `:tier` to a GPU selector to override its tier:

```bash
xchplot2 plot ... --devices gpu,2:tiny
xchplot2 plot ... --devices all,2:tiny
xchplot2 plot ... --devices gpu:tiny,2:plain
xchplot2 plot ... --devices gpu:tiny,2:auto
```

Precedence, highest first:

1. A specific GPU's `<id>:<tier>` token.
2. `gpu:<tier>` or `all:<tier>`.
3. A non-auto global `--tier`.
4. Automatic selection from free VRAM.

The specific `:auto` override restores automatic selection for that GPU.
Global `--tier auto` restores automatic selection.
CPU tier suffixes, unknown tiers, and conflicting tiers for the same GPU ID
are rejected. See [memory requirements](#memory-requirements) for this branch's
tiers. `scripts/test-multi-gpu.sh` checks parsing and, when enough GPUs are
visible, runs a multi-GPU smoke test.

### Single-plot multi-GPU strategies

`--shard-plot` makes the selected GPUs cooperate on each plot. Peer transport
is the default; `--host-bounce` uses explicit host-pinned staging when the
peer staging does not fit:

```bash
xchplot2 plot ... --devices 0,1 --shard-plot
xchplot2 plot ... --devices 0,1 --shard-plot --host-bounce
```

Sharding is experimental and GPU-only. Its replicated tables and distributed
sort scratch have no per-shard peak model. Use the work queue for
`--max-host-ram`, a nonzero `--max-vram`, an explicit `--vram-margin`, or
`--check-vram on`. Sharding runs without a modeled VRAM reserve or peak check.

`--strategy auto|work-queue|pipeline|shard` explicitly selects the strategy.
Auto runs independent workers. A multi-device work queue reports and skips
GPUs that cannot dispatch kernels or fit the selected tier and margin in
measured free memory. With automatic tiers each GPU must fit at least Tiny.
The remaining GPUs and selected CPU workers can continue.
The pipeline requires two or three GPUs and assigns different stages to
them. `--pipeline-plot` opts in directly, and
`--pipeline-stage-tiers tiny:minimal` sets one tier per stage (two or three
colon-separated `tiny` or `minimal` values). Each stage needs its full tier
peak, backend sort scratch and VRAM margin. Use `--strategy work-queue` for
`--max-host-ram` or `--check-vram on`.
`--pipeline-depth N` controls the preallocated boundary-buffer count
(default 2); increasing it uses more pinned host RAM. These strategy and
stage controls apply to `plot` and `batch`. Remove `--prefer-peer-copy`
from older commands. Sharded plots use peer transport by default. A
two-GPU pipeline uses pinned host memory by default and accepts
`--pipeline-peer-copy on` for a device-memory handoff. The receiving GPU's
`--max-vram` limit includes every handoff buffer at the selected depth.
The stage uses the remaining VRAM for its tier and final sort. If the usual
device order cannot fit the selected stage tiers and handoff buffers, the
pipeline checks other placements on the selected GPUs.

## Benchmarking

`bench` measures how fast your hardware plots by writing synthetic
unfarmable `.gplot` files (random group IDs, no keys). The default report shows
seconds per plot, TiB/hour and a write-time estimate. `-v` adds TiB/s, TiB/day,
TiB/month (30-day basis) and detailed measurements. Use k28 to measure farming
throughput; smaller sizes report test-size results:

```bash
# Quick smoke (k=18 finishes in seconds on most GPUs)
xchplot2 bench -k 18 -n 3 -o /tmp

# Measure one GPU at k=28 after two warmup plots
xchplot2 bench -k 28 -n 10 --warmup 2 --devices 0 -o /scratch

# Also benchmark on a RAM filesystem when one has enough free space
xchplot2 bench -k 28 -o /scratch --compute-only
```

| Option | Meaning |
|---|---|
| `-k K`, `-s S` | Plot size and strength; defaults 28 and 2 |
| `-n N`, `--num N` | Measured plot count used to size the queue; default 10 |
| `--warmup W` | Initial completions excluded per worker; default 1 |
| `-o DIR`, `--out DIR` | Directory for real output writes; default current directory |
| `-d`/`--devices SPEC`, `--cpu`, `--cpu-workers N` | Select the [devices and CPU workers](#devices-and-cpu-workers) to measure |
| `--tier T` | Force a [streaming tier](#memory-requirements), even when the pool fits |
| `-M`/`--max-host-ram SIZE`, `-t`/`--temp-dir DIR`, `--no-auto-spill` | Use the normal [host memory and spill policy](#host-ram-and-disk-offload) |
| `--keep` | Retain synthetic output files on disk for inspection |
| `--json` | Also emit a JSON report to stdout for saving or comparing runs |
| `--compute-only` | Add a second pass using RAM-backed output when available |
| `--target-size TiB` | Estimate time to fill this capacity instead of the output directory's free space |
| `-v`, `-q` | More worker detail, or quieter informational output |

On Windows, the benchmark holds a read handle when the filesystem is outside
NTFS and ReFS, its type is unavailable, or it reports only legacy file IDs.
Other programs can read or rename these plots during the run and edit retained
plots afterward.

The queue contains `(warmup + num) × workers` plots. Faster workers can
complete more of that queue; `-n` does not guarantee equal per-worker counts.
Each worker's warmup is excluded separately. `-v` adds the steady-state
window and detailed per-worker measurements to the report. Increase `-n` if a short run
cannot measure a slower worker.

Every pass includes FSE compression and file writes. The second
`--compute-only` pass checks `XDG_RUNTIME_DIR` and `/dev/shm` on Linux, or the
Windows temporary directory. It uses a verified RAM filesystem with enough space.
Otherwise it reports a `compute+cache` pass in the output directory.
The disk-overhead estimate requires a disk first pass, a RAM second pass,
and measurements from the same workers using the same pipelines.

Bench records each plot’s size and completion time, then releases that temporary
file. The output volume needs room for the simultaneous writers. `--keep` lists
and retains all completed plots in the output directory. If interrupted before a pass
finishes, bench reports the number of plots published in that pass and exits
with status 4 after cleanup. Bench also cleans up its temporary RAM directory
and any output that became visible before its publication could be confirmed.
If cleanup fails, it reports the affected path and exits with status 2. Results and
time-to-fill estimates are printed to stderr. See [BENCHMARKS.md](BENCHMARKS.md)
for the project's recorded measurements and comparison methodology.

Use `xchplot2 bench -k 28 -o /scratch --json > bench.json` to save the
measurements. The report includes the build version, plot parameters, queue
size and warmup, output directory, requested tier and host RAM policy, plus
per-pass throughput, measurement windows, worker labels, actual recorded
pipelines, and per-worker counts and interval spread. An empty pipeline means
that the worker did not record one; the requested tier is not an assertion
about the pipeline actually used. `workers_unmeasured` retains the human
report's lower-bound warning. The second pass is labeled `tmpfs` on Linux,
`ramdisk` on Windows, or `compute+cache` when it used the output directory.
Human output and progress go to stderr. The output directory follows the
[JSON path encoding](#grouped-plotting-and-drive-filling). Compare runs under
similar device load because concurrent GPU use can change the measured rate.

## Memory requirements

At k=28, auto selection tries the persistent pool, then Plain, Compact,
Minimal, and Tiny. Pinned is a separate manual tier, not a smaller automatic fallback.
The owning driver supplies free VRAM after context creation. A missing
reading or insufficient `peak + buffer` causes refusal before allocation.

During grouped plotting, if free VRAM drops before a member starts, automatic
tier selection can retry that member at a smaller tier. Its working data must
still fit in host RAM. The progress log and dashboard show the tier change.
An explicit tier stays selected. A `[plot] FAILED` message means that invocation
stopped. In a shell loop over collections, append `|| break` to the plot command
to stop at the first failure.

The pool reuses table storage across stages. Its minimum depends on the
GPU backend, sort workspace and plot strength. At k28 strength 2, the
tested Linux Arc B580 and RX 6700 XT could use it at 7,441 MiB including
the default margin. Additional free memory can go to matching or overlapping
work. [GPU measurements](BENCHMARKS.md#reusing-gpu-memory-across-stages)

OpenCL plotting requires a live free-memory counter from the selected
adapter. Supported sources are the AMD OpenCL free-memory extension, Intel
Sysman for a matching PCI function, and on Windows the DXCore budget and
usage counters for a matching adapter LUID. Automatic selection skips
unmeasured devices and ambiguous OpenCL matches. `xchplot2 devices -v` also
reports missing OpenCL kernel requirements (SPIR-V, Intel USM or fine-grained
system SVM, and 64-bit atomics). Shared-memory counters support admission only.

On Windows with the HIP backend, direct single-GPU plotting and its memory
watchdog use the driver's reading for the plotting process. When sharing the
Radeon with another application, `--max-vram SIZE` can bound a direct
plot's memory use. A compute worker with an automatic GPU limit also reads
Windows' adapter-wide usage and process budget as it updates its offer.

Integrated Intel GPUs share host memory. Admission uses the driver's free
host-memory reading, bounded by physical host RAM and the runtime's allocation
cap. CPU allocations and cache activity affect those counters.
See the [integrated Intel limitation](#troubleshooting) before production use.

`--check-vram on` requires a verified dedicated GPU memory counter. Shared
or unverified GPU memory supports admission and throughput benchmarking.
The SYCL CPU test worker uses host RAM for admission and skips peak sampling.

The table gives the modeled device allocations for k28 at the default strength
of 2. Higher strengths use more memory for the T2 and T3 match indexes. The
tier selector accounts for the requested strength in [VramBudget.hpp](src/host/VramBudget.hpp).
For measured driver usage and host RSS, see [BENCHMARKS.md](BENCHMARKS.md#gpu-results).

| Tier | Base peak, MiB | Base + default 128 MiB buffer |
|---|---:|---:|
| Plain | 7,290 | 7,418 |
| Compact | 5,200 | 5,328 |
| Minimal | 3,900 | 4,028 |
| Tiny | 1,100 | 1,228 |
| Pinned (manual) | 1,150 | 1,278 |

The selected backend's sort scratch can raise these base peaks. On roomy
GPUs, Plain/Compact can receive up to 780 MiB of optional two-phase match
scratch and Minimal up to 1,170 MiB. The grant uses memory left after the
base peak, backend adjustment, and buffer; it shrinks on a tighter card.
A roomy card's measured use is therefore not a required tier floor.

With `--verbose`, the `vram:` line shows the sampled decrease in free GPU
memory and the modeled allowance. An over-budget sample produces a warning
in ordinary plotting and throughput benchmarks. A benchmark still reports
its completed plots. Use `--check-vram on` on an idle GPU to make a
model overrun fail the run. Other applications can change adapter-wide
free memory while a plot is running.
`--vram-margin SIZE` changes the buffer; desktop activity may need more
than the default. Models scale with k.

Lower VRAM tiers generally need more host RAM. Set `--max-host-ram` to leave
room for the OS and other workers; see [host RAM and disk-offload](#host-ram-and-disk-offload).
Host admission uses a separate model of pinned and anonymous memory, plus a
reserve. Eligible storage can be moved to disk when that model does not fit.

Memory quantities in this guide use MiB/GiB. Environment names ending in
`_MB` take MiB counts; existing diagnostic output may label them `MB`.
For boundary tests and the limits of software caps, see
[CONTRIBUTING.md](CONTRIBUTING.md#gpu-ci).

## Host RAM and disk-offload

Lower VRAM tiers keep more intermediate data in host RAM. A tier can fit
the GPU and still exceed the host's available memory.

xchplot2 checks each tier's estimated host peak before allocation. If the tier
would exceed available host RAM, the plotter automatically tries to reduce its
working set. If the remaining working set still does not fit, it refuses the plot.

```bash
# Use the default automatic host RAM budget when RAM is tight.
xchplot2 plot -k 28 -n 10 -f <farmer-pk> -c <pool-address>

# Put the spill somewhere specific (a fast NVMe, not the array).
xchplot2 plot ... --temp-dir /mnt/nvme/xchplot2-spill

# Cap the batch's modeled host memory across its workers.
xchplot2 plot ... --max-host-ram 8G
xchplot2 plot ... --max-host-ram min

# Keep automatic plotting in RAM.
xchplot2 plot ... --no-auto-spill
```

A numeric `--max-host-ram` applies to the whole work queue. Native CPU workers
share that budget with GPU workers. The persistent GPU pool can use fewer
drain buffers, and streaming GPU tiers can also spill tables. A CPU-only
job with `--max-host-ram min` runs one member at a time. Linux admission
uses the memory available inside the process’s cgroup.
The diagnostic `--sycl-cpu-test on` runs a device implementation on host
memory and requires an uncapped test run. Use the native CPU backend for a
RAM-limited CPU job.

A single pending plot first tries a smaller output ring when host RAM is tight.
With `--no-auto-spill`, any batch can reduce the ring from three slots to two
or one to fit in RAM. An explicit `--drain-slots N` keeps that depth. For
longer batches, automatic disk offload can preserve overlap between plotting
and writing. If the temp directory is unavailable, the worker uses the largest
ring that fits in RAM. GPU workers sharing one temp directory divide its available
space, giving priority to plots that need disk to fit their RAM grant.

A numeric `--max-host-ram` still allows disk spill and caps the reduced ring
when spill storage is unavailable. `--max-host-ram min` requests all eligible
tables on disk. Use `--auto-spill` to re-enable
the fallback after an earlier flag or configuration setting. Replace an exported
`XCHPLOT2_MAX_HOST_RAM` or `XCHPLOT2_NO_AUTO_SPILL` with `--max-host-ram SIZE`
or `--no-auto-spill`, or set `max-host-ram` or `auto-spill` in the command’s TOML section.

The plotter makes these adjustments in order until the budget fits.

1. Spill the cold cap-sized tables largest first. Two shared 32 MiB staging
   windows let disk I/O overlap compute. The `tiny` and `pinned` tiers can route
   `h_t1_meta`, `h_t3`, `h_t2_meta` and `h_t2_xbits`. The `compact` and
   `minimal` tiers can route `h_t3`, `h_frags` and `h_t2_xbits`.
2. Reduce the D2H drain slot count from three toward one. Fewer slots use less
   pinned host RAM and reduce producer/consumer overlap across plots.

Notes:

- **Only spilled tables need a temp directory.** Before spilling, xchplot2
  checks that the directory is writable and disk-backed. Spilling to a
  RAM-backed directory such as a `/tmp` mounted on tmpfs consumes host memory.
  Set `--allow-ram-temp on` to allow it.
- **Budget ~7.1 GiB of free space** for tiny at k=28, ~5.1 GiB for
  compact or minimal — the latter two route `h_frags` as well, a full
  2.03 GiB table even though it makes no engine I/O. This is checked
  against the temp dir before the batch starts, and it is per *worker*:
  each GPU in a multi-GPU run spills into its own files, so size the dir
  for the number of cards you are plotting with.
- **Repeated sort passes increase temporary I/O.** Inspect the
  `[spill] this plot:` line for your configuration and size the drive's
  endurance from its write volume.
- **`--max-host-ram` bounds the unswappable class** — pinned plus
  anonymous, the class that gets a process OOM-killed. One table
  (`h_frags`, on compact/minimal) is spilled as a file-backed mapping
  instead: those bytes leave the dangerous class but stay resident
  until the kernel needs them back, so they still show in RSS. Where
  the two differ, the log reports both.
- Linux unlinks temporary files at creation. Windows uses delete-on-close.
  Streamed writes can grow the file on filesystems without preallocation.
  Mapped scratch needs a filesystem that can back the writable range.

## Lower-level subcommands

### Single test plot

```bash
xchplot2 test <k> <group-id-hex> [strength] [plot-index] [collection] [verbose]
```

This accepts a 64-character hex group ID and derives its member ID. It uses
the reference CPU plotter by default. `-G` / `--gpu-all` selects the full GPU
pipeline. Add `-P` / `--profile` to a GPU run to print phase timings. Use
`-m` / `--memo HEX`, `-o` / `--out DIR`,
`-N` / `--out-name NAME` for output parameters. `--raw` writes a temporary
raw member and allows indices 0..65535; group output requires index 0.
Use `-v`/`--verbose` for diagnostics; the positional verbose argument remains
supported, with an explicit flag taking precedence.
Ctrl-C stops the CPU reference at a construction boundary. A GPU stage already
in flight can finish. Interruption before publication returns exit status 4
and preserves any existing output.
The [CPU-reference fixture](CONTRIBUTING.md#building-and-running-tests)
shows a matching group-ID test and GPU batch. Arbitrary IDs and memos do not
produce farmable plots.

### Verification

```bash
xchplot2 verify /path/to/NAME.gplot --full --trials 100
```

`verify` checks file structure, then samples quality chains for N random
challenges (default 100). `--full` also reconstructs and cryptographically
validates a full proof for every returned chain. An invalid plot structure
or invalid full proof returns status 2. In either mode, a sample with no
quality chains is inconclusive and returns status 4. Increase `--trials`
and retry. For byte parity, compare the plot with a matching CPU reference.
Ctrl-C stops sampling at a challenge or proof boundary and reports the
number of completed trials. An interrupted verification exits with status 4.

Quality-chain sampling runs on the CPU. With `--full`, eligible GPUs share
the search for proof candidates by default. The CPU finishes reconstructing
each proof and validates it against the challenge. If GPU search is
unavailable, the default uses the CPU for that step as well.

Use `-d` or `--devices` to select the hardware for the candidate search.
`--devices cpu` runs the entire check on the CPU. `--devices gpu` requires
eligible GPUs. To select particular GPUs, use the indices or PCI addresses
from `xchplot2 devices -v`, for example `-d gpu0,gpu2` or
`-d pci:0000:01:00.0`. A GPU-only selection reports an error if GPU search
is unavailable. `all` and mixed selections such as `gpu0,cpu` allow CPU
fallback. Add `--verbose` to see which devices actually searched for
proof candidates.

### Parity checks

```bash
xchplot2 parity-check --dir build/tools/parity
```

Runs the available `*_parity` and `*_test` executables, prints each result
and failure output, and returns nonzero if a test fails. `-v` includes timings
and output from successful tests; `-q` retains the final counts and failures. The default
directory is `./build/tools/parity`. Build the tests first; see
[CONTRIBUTING.md](CONTRIBUTING.md#building-and-running-tests) for CMake,
CTest, hardware requirements, and CPU-reference byte comparisons.

### Shell completions

`xchplot2 completions bash|zsh|fish` writes a completion script to stdout.
For Bash, load it in the current shell or add this line to `~/.bashrc`:

```bash
source <(xchplot2 completions bash)
```

For zsh, save the output as `_xchplot2` in a completion directory:

```zsh
mkdir -p ~/.zsh/completions
xchplot2 completions zsh > ~/.zsh/completions/_xchplot2
```

Add `fpath=(~/.zsh/completions $fpath)` to `~/.zshrc` before its `compinit`
call. If completion is not initialized there, follow it with
`autoload -Uz compinit` and `compinit`.

For fish, install the generated script in its completion directory:

```fish
mkdir -p ~/.config/fish/completions
xchplot2 completions fish > ~/.config/fish/completions/xchplot2.fish
```

Regenerate saved scripts after upgrading. Completion suggestions cover
common commands and options; use this reference for the complete command guide.

## Troubleshooting

- **Listing visible GPUs**: `xchplot2 devices` prints id, name, backend,
  VRAM, compute-unit count, and which sort path each device will use
  (CUB on cuda-backend devices when this build links CUB; SortSycl
  otherwise). Use the printed `[N]` index with `--devices N` for
  `plot` / `batch`.

- **A GPU tier exceeds the worker's host RAM budget.** The error shows
  the tier's requirement and the budget left after reservations. Raise
  `--max-host-ram` if it limits the worker, or free host RAM if the
  machine is short. Tiers that fit smaller GPUs can need more host RAM.
  If spilling can cover the shortfall, select a writable disk-backed
  directory with `--temp-dir`. The error also reports when the tier
  still needs more RAM with every eligible table spilled. [Host RAM and
  disk-offload](#host-ram-and-disk-offload)

- **Integrated Intel Level Zero plotting** can produce invalid plots.
  Automatic plotting and compute offers skip this backend on integrated Intel
  GPUs. Select `--devices cpu` for production on these systems. The numerical
  GPU index remains available for diagnostics.

- **Intel Arc B580 on Linux**. On Fedora 44 with Intel compute-runtime
  26.35, use the default driver settings. Tiny and Pinned partition
  host-backed and spilled T1 and T2 tables in host RAM to avoid an
  intermittent `xe` compute-engine timeout. The GPU still matches
  entries and sorts each bucket. A device-memory handoff with
  `--pipeline-peer-copy on` uses the GPU to partition T2.
  Use a disk-backed `--temp-dir` when spilling. If the device reports
  another reset, resume the batch with `--resume --devices cpu` to
  generate the missing plots on the CPU.

  With AdaptiveCpp 25.10 and Intel compute-runtime 26.22 on Fedora 44,
  a plot can hang during sorting. For that driver and symptom, disable
  direct submission for the plotting process:

  ```bash
  ACPP_VISIBILITY_MASK=ze NEOReadDebugKeys=1 EnableDirectSubmission=0 \
      xchplot2 bench -k 28 --devices 0 -o /scratch
  ```

  After a device loss, check the kernel journal and verify a completed k28
  plot with `xchplot2 verify FILE --full` before using that configuration for
  production.

- **Radeon RX 6700 XT on Linux**. Ordinary k=28 plotting uses a 64 MiB
  pinned transfer window and pageable writer slots on `gfx1031`. The
  installation guide describes the driver workaround for an `amdgpu`
  `SDMA0` page fault. [RX 6700 XT on Linux](INSTALL.md#radeon-rx-6700-xt-on-linux)

- **Radeon RX 6700 XT on Windows**. At k=28 the Minimal, Pinned and Tiny
  tiers use a 64 MiB pinned transfer window and keep the writer slots in
  pageable RAM. If HIP reports a host allocation failure (`hipHostMalloc`)
  while Windows still shows free RAM, retry with `--drain-slots 1` to
  reduce the writer's memory use.

- **Hybrid hosts (NVIDIA + AMD/Intel on the same box)**: a single
  binary handles all visible GPUs. `xchplot2 plot --devices gpu`
  spawns a worker per GPU (use `--devices all` to also add a CPU
  worker); each worker picks the right sort backend at queue
  construction (CUB on NVIDIA, hand-rolled SYCL radix on AMD/Intel)
  via the runtime dispatcher in `SortDispatch.cpp`. No rebuild
  required to add a second-vendor card.

- **`[AdaptiveCpp Warning] [backend_loader] Could not load library:
  /opt/adaptivecpp/lib/hipSYCL/librt-backend-cuda.so (libcudart.so.11.0:
  cannot open shared object file)`**: cosmetic only — AdaptiveCpp
  built with CUDA backend support but no CUDA runtime to load. Happens
  when AdaptiveCpp was installed out-of-band rather than via
  `scripts/install-deps.sh --gpu amd` (which sets
  `-DCMAKE_DISABLE_FIND_PACKAGE_CUDA=TRUE`). To suppress without a
  rebuild: `export ACPP_VISIBILITY_MASK='hip;omp'` so AdaptiveCpp skips
  the CUDA backend probe entirely.

- **`T1 match produced 0 entries`** on RDNA1 (`gfx1010` / `gfx1011` /
  `gfx1012`, including the Radeon Pro W5700 / RX 5700 XT). The
  community `gfx1013` AOT-spoof default was observed to silently
  compile no-op kernel stubs on at least one W5700 + ROCm 6 +
  AdaptiveCpp 25.10 host. Cargo, CMake and the container helper select
  `generic` (SSCP JIT) for RDNA1.
  Follow [AMD target selection](INSTALL.md#amd-target-selection) for the
  build path and explicit overrides. The startup self-
  test in `SyclBackend::queue()` catches the no-op-kernel case at
  queue construction with a clear exception, so this surfaces
  immediately rather than as empty pipeline output minutes in.

- **`CUB ... invalid argument`** mid-pipeline, or
  **`sycl_backend::queue: device id 0 out of range (found 0 usable
  GPU device(s))`** with `--devices N` while the default selector
  finds a GPU: pre-`762fde2` symptoms of CUB-only sort being
  dispatched against an AMD/Intel device (or being filtered out of
  the device list). The runtime sort dispatcher fixes both — `git
  pull && cargo install --path . --force` to upgrade.

- **Deep-pipeline diagnostics**: set `--gpu-trace on` for verbose
  per-stage dumps (Xs gen / sort intermediates, T1 match input/output
  samples, AES T-table sanity). Useful when the symptom isn't on the
  list above and you want to localize where the data goes wrong.

## Plotting controls

Supply these flags directly or save their long names in the matching command
section of `config.toml`. Sizes accept bytes or binary suffixes such as `512M`
and `4G`. When migrating an old MiB value, include the `M` suffix. For example,
replace `POS2GPU_MAX_VRAM_MB=4096` with `--max-vram 4096M`.

| Option | Effect | Former environment setting |
|---|---|---|
| `--max-vram SIZE` | Limit local GPU memory admission. Zero uses measured headroom. | `POS2GPU_MAX_VRAM_MB` |
| `--vram-margin SIZE` | Reserve headroom above the modeled GPU peak. Default 128 MiB. | `POS2GPU_VRAM_MARGIN_MB` |
| `--phase-timing on\|off` | Print stage times. Each completed ordinary plot reports compression, buffered writing, stdio flush, file sync, close and publication including directory durability. Group jobs report controller, I/O and durable publication times. Timing can affect overlap. | `POS2GPU_PHASE_TIMING` |
| `--gpu-trace on\|off` | Trace GPU allocations and kernel diagnostics on the machine running the command. | `POS2GPU_STREAMING_STATS`, `POS2GPU_POOL_DEBUG` and kernel debug settings |
| `--check-vram on\|off` | Warn by default when sampled dedicated GPU memory use exceeds the modeled budget. Set to `on` to make the check fatal. | `POS2GPU_ASSERT_VRAM` |
| `--reserve-ram SIZE` | Keep host memory available during single-member CPU and streaming GPU admission. Streaming reserves at least 512 MiB. | `XCHPLOT2_CPU_RESERVE_MB`, `XCHPLOT2_HOST_RESERVE_MB` |
| `--drain-slots N` | Use one to three pinned output slots in single-member streaming. The RAM budget accounts for this ring before selecting tables to spill. Zero lets the budget choose. | `XCHPLOT2_DRAIN_SLOTS` |
| `--spill-io-threads N` | Use one to 32 threads per single-member spill job. Default two. | `XCHPLOT2_SPILL_IO_THREADS` |
| `--allow-ram-temp on\|off` | Permit single-member spill to RAM-backed storage. It consumes host RAM outside the spill budget. | `XCHPLOT2_ALLOW_RAM_TEMP_DIR` |
| `--adaptive-cpu on\|off` | Adjust automatic batch CPU concurrency alongside GPUs using measured rates. | `XCHPLOT2_CPU_ADAPTIVE` |
| `--pipeline-peer-copy on\|off` | Use device memory for the two-GPU pipeline handoff. | `POS2GPU_PIPELINE_PEER_COPY` |
| `--host-guard on\|off` | Add guard regions to pinned host allocations for debugging. | `XCHPLOT2_HOST_GUARD` |
| `--sycl-cpu-test on\|off` | Run SYCL kernels on a CPU for backend qualification. Ordinary CPU plotting uses the native C++ generator. | `XCHPLOT2_SYCL_CPU_BENCH` |

Grouped plotting and `compute join` accept the local GPU cap, VRAM margin,
phase timing and GPU trace. Single-member `plot`, `batch` and `bench` also
accept the worker, spill and pipeline controls above. Check the command's
`--help-all` for its options.

Use `--tier` for `XCHPLOT2_STREAMING_TIER`, `--temp-dir` for
`XCHPLOT2_TEMP_DIR`, and `--cpu-workers` for a specific CPU worker count.
Replace `--max-ram` with `--max-host-ram` (or `-M`). The system temporary
directory is the fallback for single-member spill. CPU affinity, the memory
admission check and the slower-worker tail guard now follow the scheduler.

### Environment variables

Standard environment settings still locate user directories, the Chia
configuration and installed toolchains. Driver settings such as
`ACPP_VISIBILITY_MASK` belong to the backend. Cargo builds accept build-time
selectors because `cargo install` does not forward CMake options. Direct CMake
and container builds accept explicit build arguments. See [installation](INSTALL.md).
