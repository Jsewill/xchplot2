# Monitor a live job

In the [desktop app](app.md#follow-a-job), choose **Open job** and
pick a saved destination. For the terminal dashboard, use the keys below.

Press **Enter** on an empty line during an interactive fill to open the
dashboard. Press **q** to return to normal output and **Enter** to reopen it.
In a second terminal, use `xchplot2 status DIR --tui` with a directory in the job.

Press **t** to preview a different layout or theme. Use **?** for the keys
available on the current screen. You can also [watch in a browser](#watch-in-a-browser).

## Check whether plotting is progressing

On the plotting machine, start with **1 Operations**. A durable member
belongs to a finished file on disk. When one file holds many members,
the published count can stay still while the workers generate them.

**Per new member** is the average time from startup through the last
publication, excluding members inherited from a previous run. After a
second publication, **Recent** shows the pace between publications and
how many members it covers. Both measure seconds per member. Lower is
faster. A percentage labeled **of member limit** compares progress with
a ceiling. The drive can fill before it reaches that number.

| Question | Where to look |
|---|---|
| Is a file still being built? | **4 Plot activity** shows work in progress, waits and recent activity. |
| Is the machine short of RAM or VRAM? | **2 Resources** shows readings and configured limits. |
| Is the second machine helping? | **3 Workers** shows who is registered, who delivered members and how much longer the job might take without a worker. |
| Is a drive or the harvester holding things up? | **5 Farm** shows destinations. Press **o** for **Farm observations**. |
| Do I need to intervene? | **6 Actions** lists current problems and waits. Press **Enter** to see the next step. |

If **Operations** shows a wait, read the next step first. A message that
says the job will retry means you can leave it running. Press **6** to
review all current waits and drive problems, then **Enter** for the full
message. Press **Esc** to go back. If **Actions** says **Partial snapshot**,
follow its guidance to check any drives, workers or logs outside this view.

While a group is in progress, **Generate** counts members produced,
**Transfer** counts data received in this session, **Assembly** includes
resumed members and **Publish** counts groups on disk. **Local only**
means this job needs no transfer from a worker. A job with a pool can
still show zero bytes received while local plotting advances.

In **Workers**, the rate and share cover up to the last minute with the
current workers. The measurement starts over when a worker joins or
leaves, including when this computer switches to lending. Late deliveries
still count toward the job total. **Est. time saved** estimates how much longer the
scheduled work would take without that worker if the others kept their
rates. It needs a measured schedule, at least four accepted members and
another producer. **No modeled gain** can mean the drives already limit
throughput.

If [you hired a worker](paid-compute.md#hire-a-worker-for-a-running-fill),
look for **Hired** and the order ID in **Workers**. Its delivery time
includes transfer and proof checks. The volunteer pool can be empty
while a hired worker is active. Check `xchplot2 market status ID --chain`
on the buyer's computer for payment progress.

On Linux, **Resources** shows power for each GPU and CPU package with a
readable sensor. Each reading covers the whole device, including farming
and other apps. CPU readings use the change in energy between samples.
If the kernel restricts access to a counter, plotting continues without it.
Look for a thermal or power limit beside the clock speed. NVML numbers
are NVIDIA driver indices. Run `xchplot2 devices -v` for plotter selectors.
On AMD and Intel, a critical or emergency temperature alarm names the
reporting sensor, such as `temp2`, and shows its temperature if available.
A temperature alone doesn't establish throttling.
Energy per member uses newly published work. Energy per TiB requires an
exact byte count. A gap or a reset in the counter restarts the measurement.
The estimate for the remaining work assumes the same workload. It covers
only the device on that row. It excludes remote workers and other hardware.

**Scratch use** shows the temporary data written during this run. Read
**Scratch writes** for the share on each filesystem. Two directories on
the same filesystem share a counter. After two new files, a fill with a
known remaining workload can estimate further writes at the same rate.
The estimate can change when drives join or the construction method
changes. These are logical writes by xchplot2. The SSD's own write count
also includes other applications. See [scratch limits](fill.md#group-construction-on-your-filesystem).

During a replot, a published group may still be waiting for the harvester.
**Completed** counts replacements that have finished the old-plot retirement
step. **Awaiting farm** counts published groups waiting for confirmation.
**Delete ahead** shows how much of the job-wide allowance is in use.
[Check a replot or pause it](replot.md#monitor-or-pause-a-migration)

With many drives, start at the top of **Farm**. Drives that need attention
come first. When there's room, the map shows one symbol per listed drive in
the same order. Look for `!` and open **6 Actions** for the next step. In
the browser, select a numbered symbol to jump to that drive. If a drive
has already been [detached](manage-a-fill.md#retire-a-missing-or-worn-drive),
use a backup to restore any missing plots you still need.

In a wide terminal, **Groups vs plan** compares the number of files with
the planned count for each drive. **Basis** shows whether counts came from
a disk inspection or a saved job. **Plan** means only the target is known.
A dash means the comparison is unavailable. Even at 100%, a replot can
still be waiting for confirmation.
If the dashboard cannot list every drive, use
`xchplot2 status DIR --inspect` for a fresh check of the saved job.

Select a row and press **Enter** for details. **Esc** takes you back.
On a worker, **1 Operations** and **2 Activity** describe that machine's
work. **Ready for work** means the worker is connected and accepting
tasks. It can be idle between assignments. If new work is on hold, the
worker explains whether it will retry or needs you to resume it.
Check publication on the machine with the drives.

## Open and navigate the dashboard

`--tui` opens a terminal dashboard for `plot`, `batch`, `grow` and `fill`.
For a directory fill, run `xchplot2 status DIR --tui` in another terminal
to attach to an active local owner, even if the fill started with
`--no-progress`. The attached header shows when the plotting process last
updated the view. When that process is remote or offline, status shows saved
drive observations. A finished fill shows which target or limit it reached.
Add `--live` to request bounded service and compute
checks from status.

To review a layout before starting, run `xchplot2 plan DIR --tui`.
**Job review** shows the selected row's explanation alongside the list
or below it when space allows. Use the arrow keys to choose a row and
**Enter** for the full text. If the plan is blocked, **6 Actions**
shows what needs to change before you can start. For a paused or
draining fill, it shows how to [resume the job or a specific drive](manage-a-fill.md#pause-drain-or-resume-work).

### Choose a layout and theme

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

| Example | Command |
|---|---|
| Inspect a job in Farm explorer on a light background | `xchplot2 status /mnt/plots --tui --tui-layout explorer --tui-theme light` |
| Start lending with the terminal's own colors | `xchplot2 compute join --tui --tui-theme terminal` |

You can set `tui-layout` and `tui-theme` in `[defaults]` or a command section
such as `[fill]` or `[compute.join]` in your TOML config. Command-line values
override the config, which overrides the preference saved with `s`. Add `--tui`
to open the dashboard immediately. During an interactive foreground `fill`,
`grow`, `plot`, `batch` or `compute join`, you can also start with ordinary
output and press Enter on an empty line to open it. `--no-tui` keeps ordinary
output for the entire command.

### Read the Operations view

Operations opens first. It shows time per newly published member, members
on disk, groups published and recent pace. Its progress bar
says **complete** for a fixed target or **of member limit** for a capacity fill
with a known ceiling. A fill with no known total shows the observed counts.
During a replot, **on disk** tracks published members. Check **Completed**
to see how many replacements have also finished retirement.
Press **Enter** on a fill to see its forecast, observations and full output path.

The header names the current plotting stage, the number of stages running
together, or the resource the plotter is waiting for. Press **Tab** to cycle
through [the six views](#check-whether-plotting-is-progressing).

**4 Plot activity** groups current stages under **In progress**,
explains blocked work under **Waiting** and lists assignments and publications
under **Recent activity**. Select an entry to see its reported timings,
destination or published path. Use the arrow keys to browse. Wide terminals
show the selected entry's details alongside the list. Press Enter at any
width to open a snapshot of the selected row. It stays still while the job
updates. Use Up/Down or Page Up/Page Down for long details. Esc or Enter
returns you to the same item when it is still present.

### Inspect destinations and lookup observations

In Farm, press `d` for **Destinations**. Select a drive to see its observed,
missing and planned groups and members. The map follows your selection.
If the plotting screen says there are more drives, run
`xchplot2 status DIR --tui` on a job directory for the full list. The
observer uses saved progress when the live update covers only part of
the farm. Add `--inspect` to check the files on disk.

Press `o` for **Farm observations**. Under **Plan and limits**, open
**Farming policy** to see the peak group lookups per storage resource at
one signage point, the modeled response time and estimated HDD quiet time.
The percentages and starts per day are [planning estimates](farm-layout.md#choose-a-farming-policy).
The harvester log supplies the actual lookup times.

With a harvester log connected, each source has its own 30-second window. **95%
within** shows the time by which 95% of its recorded lookups finished.
**Late** counts completions over their deadline. A dash means the reading
is unavailable. A quiet log with no completions and a log with no recent
data have distinct statuses. A gap in the log can hide completions, so
an empty partial window also shows a dash. **Filter passed** shows that
the harvester logged a positive plot-filter count. **Filter forecast**
shows a positive PoS2 prediction. Press Enter to see the observed count
or the predicted plot count, signage point and estimated arrival time,
when available. The detail view also shows the source, storage scope,
completed lookup times and any gaps in log coverage.

The plotting terminal can show 256 log sources. The lookup table puts
overdue lookups, slow readers and partial logs first. An attached view
reserves room for those sources and reports how many others fall outside
the table. Other sections show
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

### Compare published and inherited members

For grouped jobs, Operations shows seconds per newly published member from
command start through the latest durable publication. The rate includes waits
leading up to that publication. Members already visible at a final output
name when the job opens are inherited. Work recovered from a private
construction file counts when its output becomes visible. The recent rate
includes waits between publications. The estimate of plotting time left
excludes time spent waiting for a pacing interval, host RAM, a scratch
write allowance or a disconnected drive. For an open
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

### Find a resource bottleneck

In **Operations**, press **Enter** for run details. Look for **Limiting
resource** and a suggested next step. **Schedule** compares the planned rate with the
fastest rate the measured stages would allow if they overlapped perfectly.
For example, a schedule of 2 s/member with a minimum of 1.5 s/member
reaches 75% of that modeled rate.

In **Resources**, each **Model** bar shows how much of the scheduled
time that stage needs. The longest bar sets the minimum. Select it and
press **Enter** for seconds per member. Stages can overlap, so their
percentages can add up to more than 100%. These rows need a complete
schedule for the remaining work and disappear while pacing.

In **Resources**, use the arrow keys to select a device. Its chart follows
the selection when there is room. Press **Enter** to hold a reading still
or see a larger graph. A blank interval means a missing reading. A line
along the bottom means a measured zero or very low activity.

| Graph label | What the top of the chart represents |
|---|---|
| **Budget** | CPU threads available to plotting. The controller and receiver also use CPU time. |
| **Scale** | A known reference, such as total RAM, 100% GPU activity or the negotiated network speed. |
| **Peak** | The highest reading in the window. A full graph can still mean spare capacity. |

Resources shows owner CPU and resident memory. On Linux it also samples
physical disks and interfaces and reads GPU activity where the driver
exposes it. Disk details include the controller's measured bulk service and
estimated available bandwidth when sampled. Identified PCI storage controllers
show the combined traffic through the selected disks and their negotiated
PCIe link. Disk and network rates include other traffic on the same devices.
[Linux block I/O counters](https://docs.kernel.org/admin-guide/iostats.html)

### Check worker eligibility

Workers shows registrations, free and eligible slots, admission waits and
deliveries validated by the owner. Select a delivery to see its size, worker
time, send time and owner receive time. These intervals can overlap. Farm
shows the selected harvester's recent completed lookup times when its log
is available, including eligible and zero-eligible challenges. A quiet
window leaves lookup latency unknown.

### Monitor the farm while plotting

An ordinary `fill` automatically watches the local Chia log when a selected
destination is also one of the harvester's plot directories. On Linux it can
also recognize different directories on the same mounted filesystem or a known
shared disk. Automatic monitoring skips catalog files on unrelated mounts.
If a drive disconnects, `fill` keeps watching the harvester log. It resumes
forecasts on drives it can still identify when it receives a fresh filter window.
Use `--harvester local` to select the reader explicitly and use its profile for planning.
Add `--chia-root DIR` for another Chia installation, or use
`--harvester off` to turn off optional local lookup monitoring for this run.
A replot still checks the farming services and verifies each replacement.
Monitoring works with the dashboard open or closed. If plotting needs the
RAM reserved for a forecast, `fill` returns it to the job. It can continue
using the harvester log on a smaller memory budget.

**Farm observations** shows the earliest signage point with a predicted
PoS2 lookup on a known local drive. The count is a minimum. Other groups
may qualify, and the harvester determines proof quality during the lookup.
If signage points arrive irregularly, the countdown disappears.

With fresh data from the local full node, farmer and harvester, `fill` can
look ahead for about 12 to 22 minutes at Chia’s target pace. The exact
range depends on where you are in the current sub-slot. Only cached file
information is used for distant lookups. If the node lacks
the necessary history or a filter change is near, the forecast can shorten
to the current window or disappear. Each new window needs a fresh observation.
[How Chia selects the filter challenge](https://github.com/Chia-Network/chia-blockchain/blob/main/chia/consensus/get_block_challenge.py)

When choosing HDD scratch space, `fill` allows time for lookups expected
during the write. A prediction several minutes away never pauses plotting.
Only an imminent lookup can briefly pause bulk I/O on the affected drives,
including SSDs. If the timing is uncertain, plotting waits for the actual
signage point before giving those drives priority.

During a protected replot, drive forecasts use file identities already cached
by the local Linux system. If those identities are unavailable, fresh
harvester log entries can still give lookups priority.

PoS1 plots use the actual signage point. For mixed farms, missing RPC data
or a harvester on another machine, fresh harvester log entries still report
lookup activity. Chia's DEBUG filter count can give the disks a head start.
Completed lookup times show whether the reader is approaching its deadline.

When another host farms a disk shared with the fill owner, forward that
reader's Chia log to a regular file readable on the owner. Bind it to the
affected fill destination with `--harvester-log DIR FILE`. Repeat the option
for each destination and reader. Each file must contain one reader's
messages with timestamps in the owner's local time. The Farm view shows a
separate 30-second lookup window for each file. A slow reader can defer
new work on its bound destinations and pace external-construction HDD I/O
on those filesystems and their known physical aliases.
Independent readers can continue work on separate drives. If a drive returns
at another mount point during a fill, monitoring follows the drive. The
Farm view shows its current path. When starting a new command, use the
current path in `--harvester-log`.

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

### Control terminal output

Quiet mode suppresses automatic progress and plotting summaries. Explicit
`--progress` still enables progress; `--no-progress` does not disable verbose
details. `plot` writes each absolute output path to stdout after that
file is published or validated by resume, in completion order. Failed or
unstarted plots are never listed, and completed paths remain available if
a later plot fails. Exit status is 0 for completion, 1 for argument errors,
2 for an exception, 3 for per-plot failures, or 4 for unfinished work.
`-q` and `-v` are mutually exclusive.

## Check a fill from a phone

For a graphical view, [connect the xchplot2 app](app.md#connect-a-phone-or-tablet)
or use a trusted browser invitation. A compute worker cannot monitor or
control a farm through worker pairing alone.

If you already use SSH to reach the plotting machine, open an SSH session
from your Android phone or iPhone. Sign in as the account running the job.
Run this on the **plotting machine**, replacing the path with any connected
directory in the job.

```bash
xchplot2 status /mnt/farm/disk1
```

Check the saved member count, published files and suggested next action.
For a live view, turn the phone sideways and run
`xchplot2 status /mnt/farm/disk1 --tui`. Press **q** to close the observer.
The original fill keeps running. If the terminal is too narrow, repeat the
first command for a fresh report.

To pause or resume, follow [the saved job controls](manage-a-fill.md#pause-drain-or-resume-work).
Check the scope before resuming. An idle job can start with default settings.

The phone needs no xchplot2 installation or compute pool membership.
If you already have a private file share, you can also
[view a read-only page](#watch-in-a-browser) from a browser that can open
files on the share. The page contains drive paths and worker names.

## Watch in a browser

```bash
xchplot2 status /mnt/farm/disk1 --web
```

Open the printed file path in a browser **on the same machine**. Leave
the command running. The read-only page refreshes every five seconds.
It uses the same status information as the terminal dashboard, including
saved progress when no live owner is available. No network port opens.
Add `--inspect` to check the drives or `--live` to query the services.
These checks repeat when the page is updated, even with the browser closed.
Press Ctrl-C in the terminal to stop them.
Use the section links to jump to a drive, a worker or the lookup table.
On a live fill, check **Compute** for worker availability and **Operations**
for the latest output path. In **Drives**, **Basis** distinguishes a
disk inspection from saved counts or a plan. Compare the group and member
counts with the planned totals shown underneath.
Graphs show the latest owner readings. A gap means a reading is missing.

To watch from another device, use a private share you can open on both
machines. First check that the share is mounted, then run this on the plotter.

```bash
xchplot2 status /mnt/farm/disk1 --web-dir /mnt/private-share
```

On the other device, open the printed subfolder on the share and view
`index.html` in a browser. Use an account with access to the plotter's
private files. The page includes drive paths and worker names.

Press **Ctrl-C** in the monitoring terminal to remove the temporary page.
Plotting continues. If you connect over SSH, `status DIR --tui` lets you
watch in the same terminal.

## Read progress without a dashboard

Commands show concise results by default. `-v`/`--verbose` adds diagnostics,
assumptions and worker details; `-q`/`--quiet` suppresses informational messages.
Quiet mode retains command results, output paths, warnings and errors. JSON
reports retain their fields regardless of verbosity. Use `COMMAND --help`
for common options and `COMMAND --help-all` for the extended plotting options.
`xchplot2 --version` (or `-V`) prints the version and source revision without
loading configuration or initializing plotting devices.

For `plot` and `batch` jobs without grouped construction, use `--progress`
to see updates when stderr is redirected. On an interactive terminal,
progress is on by default. Use `--no-progress` to turn it off.

On resume, existing plots count toward the total. The average and output
rate count only new plots. While work remains and no worker has a rate
for it, the line shows `batch ETA pending`. After the first new plot,
a resumed batch can look like this.

```text
[batch:cpu] progress: plot 2/24 done (8.3%, 1 skipped, 0.07 s/plot avg, 8.39e-06 TiB/s, batch ETA ~1s)
```

The batch ETA uses each worker's observed rate and the plots already
assigned to it. A `~` marks an estimate. The ETA stays pending while a
worker is on its first plot and can still take more from the queue. Once
that worker can only finish its current work, `>=` shows the time needed
by the workers with measured rates. If all plots are already present,
the summary reports the time spent checking them.

[Manage a saved fill](manage-a-fill.md) · [Join a compute pool](compute.md)
