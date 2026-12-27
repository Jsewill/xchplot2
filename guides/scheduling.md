# Understand work assignment

Follow a member from its producing machine to durable storage. A worker helps when its result can arrive and be written in time to finish the job sooner.

Start with **Operations** for seconds per newly published member. Use **Workers** for deliveries from each pool, **Resources** for device and storage pressure, and **Plot activity** for the current wait. For the keys and views, see [Monitor a live job](dashboard.md).

## What each machine contributes

The plotting machine owns the destination files, private plot identities and checkpoints. A compute broker assigns work from that job. Workers generate or encode data and send their results directly to the plotting machine for assembly and publication. They can contribute without access to the farm drives, plotting keys or private plot memos.

The Chia pool associated with a plot and the xchplot2 compute pool serve different purposes. Your plotting keys establish the farming identity. Your compute pool selects machines that can help produce the file. [Join a running fill](compute.md#start-the-pool-and-join-a-worker)

## Decide whether another worker would help

During a fill, select a worker in **Workers**. Its share counts accepted
members since the last change in available workers. Once several members
arrive from more than one producer, the scheduler can estimate the extra
time the remaining assignments would need without that worker.

A large share can come with little time saved. For example, if the drives
already have a queue of completed members, a second GPU might only lengthen
that queue. Check **Plot activity** for a wait on storage. If generating
and transferring members takes longest, check network traffic on the plotting
machine in **Resources** before adding compute.

For a new job, [`plan DIR --compare`](fill.md#compare-hardware) can use
earlier runs to estimate the effect of doubling one stage’s capacity.
The planner models each completed fill separately, keeping startup and
finishing time with that run. It then reports the range across runs.
This preserves changes in the slowest stage. A fill that limited the rate
of new work does not train the hardware estimate. If a measured stage
would take longer than the whole run, the planner withholds the savings
estimate.

## Trace the time to publication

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

### Allow for scratch or network contention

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

## Read GPU scheduling decisions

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
accept the batch with its current RAM. When a worker offers both backends,
the broker counts CPU tasks that fit alongside GPU work within the worker's
thread, slot and memory limits. The host can divide a group among workers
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
grant. A change in the detected receive speed invalidates that route's
saved timing. Restarting the broker clears its delivery history.

For the early completion estimate, a worker that restarts can confirm its
recent timings with a new delivery. The worker identity, host, device,
endpoint, measured link speed, job settings and resource grant must still
match. Both compute and transfer time must fall within the range of at
least two previous deliveries from the past 24 hours. The scheduler
still needs fresh measurements to assign work on the new connection.

Workers sending to local disks still share the plotting machine's network
adapters. When their routes and link speeds are known, the scheduler limits
the combined delivery forecast to each adapter's receive speed. Reads from
a NAS on the same adapter also count toward that limit. On a full-duplex
link, writes to the NAS can overlap incoming traffic. If the link speed
is unavailable, the scheduler can still use measured delivery times.

### Diagnose an unexpected assignment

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

## Tune worker and transfer limits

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
job. Opening a new session with the same ID and certificate replaces the
previous session. The broker immediately releases assignments that workers
have yet to start. Running tasks keep their resources until they finish or
their leases expire. Finishing the job releases its owner slot. If a named
owner disconnects, a full broker can reuse its slot after its work and
lease interval have ended.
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

### Limit result buffers and frames

`--compute-frame-bytes SIZE` bounds each task data frame. The owner accepts
4096 bytes to 16 MiB. The worker's `--max-frame-bytes` accepts 4096 to
67108864 bytes, up to its `--max-task-bytes` setting. The owner and
worker negotiate the smaller frame size and task timeout before sending work.
With an older peer, match the frame sizes. Older workers also require the
owner's task timeout to fit their configured limit. Local offer overrides
are `--offer-cpus`, `--offer-ram`, `--offer-vram`,
`--offer-slots`, and `--offer-backend`. `compute join --help`
lists standalone task, thread, window and transport limits.

### Choose the result format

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

### Schedule shared HDDs and worker routes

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

When the controller can identify the drive and its connection, it remembers
the last eight sustained writes to that destination for up to 24 hours.
Each must cover at least 1 MiB and one second of writing and flushing a new
group. After two samples, a new job can use the slower end of that range
until it measures its own writes. Losing the cache only affects estimates.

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

### Publish simultaneously on independent drives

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

### Recover unfinished work when a worker leaves

Workers may arrive or leave while jobs run. Lost or expired work is retried
without publishing incomplete results. Available local compute permits
fallback during broker outages. A storage-only job waits within its task
deadline. If a broker's task table is full, the owner can use another selected
broker with an eligible worker. A pinned request waits for its broker to
admit it. Expired requests preserve recovery state. Broker
restarts fence old leases; plot commits remain on their storage owners.
Stopping a job also stops any broker and executor it owns. Other local jobs
can take over the executor and retry unfinished work.

[Command reference](../REFERENCE.md)
