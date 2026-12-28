# Join and manage a compute pool

The **plotting machine** owns the keys and writes the files. A **worker**
lends CPU or GPU time and sends results back. The **broker** connects the
two. An ordinary `fill` can run its own broker on the plotting machine.

| What you want to do | Where to start |
|---|---|
| Speed up a fill with a second machine | [Join a running fill](#start-the-pool-and-join-a-worker) |
| Lend from another network | [Use a private VPN](compute-network.md#connect-over-a-private-vpn) |
| Hire another worker using test coins | [Set a spending limit for a running fill](paid-compute.md#hire-a-worker-for-a-running-fill) (experimental) |
| Try an Android phone on the LAN | [Pair a phone and verify a test file](../contrib/android/README.md) (experimental) |
| Lend one browser CPU thread from a phone | [Connect to fill](phone.md#help-a-running-fill) (experimental, Linux or Windows) |
| Try a phone without joining a pool | [Connect a phone and make a practice plot](phone.md) |
| Use another pool's workers for your plots | [Add a pool on the plotting machine](#add-pools-to-a-plotting-machine) |
| Lend only when idle or reserve RAM | [Limit the worker](#limit-the-resources-a-worker-lends) |
| Check what a pool is contributing | [Read pool performance](#read-pool-performance) |
| Leave a worker running between sessions | [Run at login](#run-at-login) |
| Stop sharing compute | [Pause or stop lending](#pause-or-stop-lending) |

## Start the pool and join a worker

Install xchplot2 on both machines. These steps assume a shared LAN.
For a [private VPN](compute-network.md#connect-over-a-private-vpn), select
the VPN interface before starting the fill. **By default, reachable
machines can join.** On a shared network, [require approval](#set-enrollment-policy)
before you start.

1. **On the machine with the drives**, start the [ordinary fill in the quick start](../README.md#fill-drives-with-one-remote-worker). A fresh setup with enough RAM starts a broker. You can join while local plotting is in progress.
2. **On the worker**, run `xchplot2 compute join`. Select the intended pool if prompted. Leave the command running. The worker needs no plotting keys.
3. **On the plotting machine**, press **Enter** on an empty line, then **3** for **Workers**. If the dashboard is already open, press **3**.

The worker reuses its saved pool on later runs. To switch, stop the
foreground worker with **Ctrl-C** and run `xchplot2 compute join --tui`.
If you know the pool ID, use `xchplot2 compute join --pool ID`.

Check the job on the plotting machine.

| What you see | What it means |
|---|---|
| Registered | The broker knows the worker. It may still be waiting for suitable work. |
| Delivered members | The plotting machine has received results from the worker. |
| Published members in **1 Operations** | The job has finished writing a file containing those members. |

If the worker sees no pool, run `xchplot2 compute join --broker HOST:PORT`
using the broker's LAN address and TCP port. If the broker requires a
[private invitation](#set-enrollment-policy), include the invitation file on
the first join. If the worker registers but delivers
nothing, check [whether work is available](scheduling.md#read-gpu-scheduling-decisions)
and [whether the plotting machine can reach the worker](compute-network.md).

Press **Ctrl-C** on a foreground worker to stop lending. For background
lending, run `xchplot2 compute leave` on the worker. Accepted work finishes
and the worker keeps its credentials for next time.

### Reuse a pool after a fill

The embedded broker stops when construction exits. The private host
identity persists so returning workers can recognize the pool. For these
automatically created pools, a fill keeps the same plot identities
as local-only execution with the same seed and keys. Explicitly enrolled
hosts use the storage owner's namespace. An explicit `--compute-owner-id`
also scopes the seed when running locally, including with `--compute off`.
Existing jobs retain their saved owner and seed. Omit the owner option to
resume a job saved with local seed scope. A pool created by a fill can also
serve a [fresh automatic replot](replot.md#start-a-replot). To use it for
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

## Select pools and set enrollment policies

When creating a pool, use `compute create --name storage-a` to choose the
name workers see during discovery. The default is the machine name, including
for pools created by a fill. To reuse the pool, omit `--name` or supply the
saved name shown by `compute status`. A different name on the command line
or in `[compute.create]` stops setup before any settings or services change.
Use a separate `--directory DIR` to create a new pool.

Open **Workers** in the plotting dashboard to see registrations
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
| See nearby volunteer pools and saved memberships | `xchplot2 compute discover` (add `--json` for scripts) |
| Find [paid pools such as Switchboard](paid-compute.md#try-switchboard) using test coins | `xchplot2 market find --public` |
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
a pool marked **fills only** for all plotting jobs. In the JSON
output of `compute discover` and `compute status`, `plotting_scope` is
`ordinary-fill` (fills and eligible automatic replots), `all`, or `none`.
New enrollments follow the policies of both ends.

### Set enrollment policy

New brokers and workers default to `open`. If you want to approve workers
for an ordinary fill, run this once on the plotting machine **before the
first fill**. The next fill will start the broker.

```bash
xchplot2 compute create --no-start --broker-policy approve
```

For an existing pool, run `xchplot2 compute configure --broker-policy approve`
on the broker, or press **a** (Add worker) then **p** (Change) in its
plotting dashboard. When a worker requests access, run
`xchplot2 compute approve` to list requests. Confirm the machine's identity,
then run `xchplot2 compute approve REQUEST` with the listed request ID.

For other policies, set `--broker-policy MODE` on `compute create` or
`compute configure`. A joining machine can set `--join-policy MODE` on
`compute join` or `compute plotting add-pool`. The stricter setting applies.

| Minimum, from least to most restrictive | What happens on the first join |
|---|---|
| `open` | The broker enrolls the machine automatically. |
| `approve` | Review the named machine on the broker. Press `a` in its plotting dashboard or run `compute approve REQUEST` with the listed request ID. |
| `code` | Enter the code displayed on the joining machine in the broker's dashboard or run `compute approve CODE`. |
| `invite` | Transfer a private invitation and supply it when joining. |

To decline a request, use `compute deny REQUEST`.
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

Use a private invitation for invitation-only pools, brokers with pairing
disabled or unattended enrollment. On the machine that created the pool,
run `xchplot2 compute invite worker-b.invite --name worker-b`. Include the
same `--directory DIR` if you chose a custom setup. Transfer the file privately
to the worker, then run `xchplot2 compute join worker-b.invite` there.

If discovery is off on either machine, include the broker's reachable address
and TCP port, for example
`xchplot2 compute join worker-b.invite --broker 192.168.1.10:18444`.
An enrolled worker can replace the file with `--pool ID`. Add `--background`
to persist the worker. Issue a separate file for each machine and delete
transferred copies after enrollment.

Use `compute create` to start a persistent broker that workers can reach
between jobs. Use `compute create --no-start` on a new host to choose
settings before the first shared job. With the default `auto` broker route,
a shared job starts an embedded broker on an available port and advertises
it when LAN discovery is enabled. A configured broker address directs the
job to that broker. You can also run a broker explicitly with `compute broker`.

### Add pools to a plotting machine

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
original worker. If the change requires restarting the built-in broker or
redistributing RAM, `fill` finishes active groups first. A worker-only job
still needs a selected pool to generate its remaining members.
The credentials and plotter identity are retained. An explicit
`--compute-broker HOST:PORT` on a plotting job pins that job to one broker
in the primary enrollment.

The plotting machine assigns unstarted work using the workers and free
slots each broker reports, the owner's outstanding requests and measured
delivery times. A worker registered with two brokers in the same pool
contributes its available slots once. A member already in progress keeps
its lease and returns to the same plotting machine for assembly.
Jobs using a reviewed resource profile also check each proposed worker
against the hardware reservations recorded in that profile.

### Limit the resources a worker lends

By default, the plotter measures available memory and budgets for local
generation, assembly and receiving remote work. Leave the resource flags
unset for automatic operation. To cap the whole job, use `--max-host-ram`.
For finer control, `fill --max-host-ram 48G --offer-ram 12G` permits up
to 12 GiB of that 48 GiB for local member generation. Remote workers
supply their own RAM.

On a worker, `compute join --offer-ram 8G` caps that launch. A background join
remembers its launch options across service restarts. A later join can change
the offer within the machine-wide ceilings set by `compute configure`.

**Why does a 3 GiB CPU benchmark work when a 3 GiB pool offer doesn't?**
At k28 strength 2, the CPU needs at least
[3,052 MiB for generation](development/cpu-memory.md#can-one-k28-member-fit-in-3-gib).
The pool offer also covers the worker service and transfers. For example,
one CPU slot connected to one broker on Linux needs about **3,168 MiB**
with the default transfer settings. Keeping extra members for group
encoding takes more RAM. Leave `--offer-ram` unset to use available memory.

With more RAM, generation can finish in one pass with 3,720 MiB on up to
12 threads or 3,808 MiB on up to 16 threads. The worker automatically
switches to two or three passes when RAM is tight.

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

### Protect a farming worker

On a worker that also farms, run `xchplot2 compute join --harvester local`.
`--chia-root DIR` selects its local Chia configuration. The worker holds new
tasks while its recent lookup p95 reaches half the farming deadline. The
default deadline is eight seconds and `--farming-deadline-ms N` sets another.
If Chia logs a positive filter count before lookup completes, the worker also
briefly holds new admissions. The initial hold is at most one 250 ms log poll.
Recent eligible lookup times guide subsequent holds.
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

On Linux, if the selected GPU reports thermal throttling or a critical or
emergency temperature alarm, the worker stops offering it new tasks. CPU work and
encoding can continue. The GPU can rejoin five seconds after the last
alarm. A power cap alone doesn't pause it. If this happens repeatedly,
check cooling and other workloads on that GPU.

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
Each registration reserves transport RAM. Automatic discovery can use fewer
connections to keep room for a k28 strength-2 member and avoid extra CPU
passes. A smaller worker can still accept jobs that fit. An explicit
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

### Read pool performance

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

| What to inspect | Command with example addresses |
|---|---|
| Pool and worker status for scripts | `xchplot2 compute status --json` |
| Broker dashboard | `xchplot2 compute status --broker 192.168.1.10:18444 --tui` |
| Worker dashboard | `xchplot2 compute status --worker 192.168.1.12:18445 --tui` |

**Did a worker finish anything?** Check **Sent since worker start**.
Add `-v` for CPU and GPU counts and work still in flight. A worker counts
results as it sends them. The broker counts validated deliveries, and
`fill` counts durable members once it publishes the file. Each process
starts its own counters at zero. A worker can serve several jobs or pools.

In `--json`, `workers[].progress` includes sent members, chunks, payload
bytes, unfinished work and failures. A worker that doesn't report progress
returns `null`. If `worker_routes_partial` or `broker_routes_partial` is
true, the report covers only part of the known routes. Check a missing
service directly with `--worker HOST:PORT` or `--broker HOST:PORT`.

For a standalone broker, use `compute status --broker auto --tui`. It looks
up brokers for the selected enrollment using its saved route and LAN
discovery. You can also specify the exact address with `--broker HOST:PORT`.
**Overview** shows registered workers, reservations, queued and running tasks,
and validated deliveries since the broker started. **Generation pace** uses
up to 60 seconds of deliveries observed by this dashboard. For example,
**0 members in 5 s** means no new members arrived during those five seconds.
The broker's totals still include work completed before you opened the view. Codec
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

### Pause or stop lending

Run the chosen command on the worker. Accepted tasks can finish.

| Goal | Command |
|---|---|
| Stop accepting new tasks | `xchplot2 compute pause` |
| Stop accepting tasks and report `drained` when work finishes | `xchplot2 compute drain` |
| Accept tasks again after pause or drain | `xchplot2 compute resume` |
| Stop lending and disable automatic reconnection | `xchplot2 compute leave` |

Only the worker's own enrolled identity can control it. Enrolled workers save
pause/drain/resume intent privately before acknowledging it. If the reply
times out, use `compute status --worker HOST:PORT` to see whether the change
took effect. Intent survives
service restarts, automatic-executor replacement and certificate renewal; a
restarted draining worker is drained until explicitly resumed. Controls on
unmanaged workers using explicit TLS files last only for that process. Status
reports this distinction. Status and controls check the enrolled worker's
saved local address even when the broker is offline and LAN discovery is
off. Use `--worker HOST:PORT` to select a worker directly. Explicit endpoints
select the services to query. By default, status checks selected plotting pools and the saved
broker addresses for the worker's selected pool. Worker controls use that
pool's routes. Both can discover additional addresses when LAN discovery is on.
Use `compute status --pool ID` to query an inactive enrollment explicitly.
`--limit` sets the number of rows per broker section, including in the TUI
(default 128, maximum 4096). Task pages show active work first. If a list
is partial, let it refresh or rerun with a higher limit. For example,
`xchplot2 compute status --broker auto --tui --limit 512` shows up to 512
workers and 512 tasks per broker. Queue totals always cover the whole broker.
`--timeout-ms` bounds network queries, including hostname resolution
(default 5000). A timed-out operating system lookup can finish in the
background. Each process allows up to four such lookups at once. JSON
includes errors and truncation indicators. Live pages can change while being read.

If a worker connects but stays idle, run `xchplot2 compute status --json`
on the plotting computer. The output includes the local `plot_format`.
For each worker, `generation_compatible` tells you whether the two builds
can generate members together. A worker with only `codec_compatible` can
still help encode chunks if it offers that task. Both checks are separate
from available RAM, supported devices and free slots.

Discovery advertisements are untrusted hints. Status and work connections
require mutual TLS in the enrolled pool. The broker checks each task against
the worker's advertised capabilities and the plotting computer's requirements.
Compatible releases can be rolled through workers without rebuilding every
machine together. A wire-protocol change requires upgrading brokers, workers
and plotting hosts together. This version uses compute protocol 8. Drain
workers and wait for `drained` before replacing services. Preserve the saved
enrollment directory, restart services, then run `compute resume` on the
drained workers to accept new tasks.

## Run at login

Use `compute join --background` to start lending now and at future logins,
and `compute leave` to finish accepted work and disable the worker. Use
`compute create` to start a persistent broker. The service commands give
direct access to their user-service definitions and controls.

Use `xchplot2 compute service ACTION`. The default role is `worker`.
Add `--role broker` for a dedicated broker.

| Action | Effect |
|---|---|
| `print` | Show the definition without starting or installing anything. |
| `status` | Check the service. |
| `install` | Install and start the service and enable future startup. |
| `start`, `stop`, `restart` | Control the service created for this identity. |
| `remove` | Remove the service created for this identity. |

Use `compute drain` on workers and wait for `drained` before stopping if accepted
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

## Renew or revoke a membership

Enrollment files and invitations use owner-only permissions. The pool creator
holds the signing authority. On that machine, run `xchplot2 compute members`
and confirm the stable node ID of the machine that should lose access.
To revoke that node, run `xchplot2 compute revoke NODE_ID`. To distribute
the new policy offline, export it with `xchplot2 compute policy-export pool.policy`.

Revocation applies to that node, including replacement certificates. Signed
policy updates propagate over authenticated connections and are checked on
existing connections before further operations. Disconnected members cannot
learn a new revocation until they reconnect or import the policy with
`compute policy-import pool.policy`. Distribute it to every remaining member
when excluding a machine. The registry holds up to 1024 stable nodes. Members
created by an older build may be absent from the registry until renewal;
the authority can still revoke their node IDs explicitly.

To rotate a machine's certificate while preserving its node ID and seeded
plot namespace, transfer the request and replacement between these steps.

| Step | Machine | Command |
|---|---|---|
| 1 | Machine being renewed | `xchplot2 compute renew-request machine.request` |
| 2 | Pool creator, after receiving the request | `xchplot2 compute renew-sign machine.request machine.replacement` |
| 3 | Original machine, after receiving the replacement | `xchplot2 compute renew-import machine.replacement` |

The authority saves the replacement before it supersedes the current
certificate. Restart the renewed machine's services to use the new credentials.
Repeat the same command and file paths if interrupted. Renewal retains the
pending key and signed response for recovery. Certificates last at most one year and
cannot outlive the pool authority. An expired leaf can be renewed while the
saved private key and authority remain valid. The authority lasts ten years;
its expiry or loss of its signing key requires a new pool and re-enrollment.
Lost machine credentials also require re-enrollment unless a private backup
is available. Keep plot manifests for recovery of existing output identities.

[Command reference](../REFERENCE.md)
