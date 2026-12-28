# Select devices and fit a job in memory

Identify the CPU or GPU that should plot, inspect its free memory, and set limits when the machine also has other work to do.

```bash
xchplot2 devices -v
```

Match the model and PCI address before using `--devices gpu0` or `gpu1`. The ordinal belongs to xchplot2 and can differ from the number in a desktop GPU monitor. Use a listed `pci:DOMAIN:BUS:DEVICE.FUNCTION` selector to keep choosing the same adapter. [Hardware and installation requirements](../INSTALL.md#binary-archives)

[CPU workers](#cpu-worker-count-and-numa) · [GPU tiers](#per-gpu-streaming-tier) · [Required free memory](#memory-requirements) · [Disk spill](#use-host-ram-and-disk-spill)

## Identify your device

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
The SYCL and native CUDA builds use the same generator. When CPU and GPU workers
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

For example, use `--devices gpu0,gpu2,cpu` to select two listed GPUs and CPU workers together. To give each selected CPU node two plot workers, use `--devices cpu --cpu-workers 2`.

Ordinarily, `plot` and `batch` distribute independent plots through a shared queue,
with one worker per GPU. Repeated selectors are deduplicated. Each GPU
chooses a tier from its own free VRAM; host memory scales with the workers
and their tiers. Storage, CPU compression, and PCIe bandwidth are shared.

## CPU worker count and NUMA

`--cpu-workers auto|max|N|off` sets the count **per selected NUMA node**.
Selecting a nonzero count also opts in to CPU plotting. By default, `auto`
uses up to four workers per node for CPU-only jobs and one per node
alongside a GPU. With `auto`, the plotter estimates when the **last**
member will finish. A [short job](measurements/processors.md#december-26-automatic-cpu-worker-count)
may finish sooner with one worker.
For longer jobs, workers can share RAM unevenly to avoid extra passes.

`max` allows one worker per available logical CPU on each selected node.
An explicit `N` requests up to that many workers per node. Available
host RAM and the Linux CPU quota limit the combined count.
`0` or `off` disables CPU workers even with `--devices all`.

Each CPU worker generates one plot at a time. Workers on the same node
divide its available CPUs and reserve RAM for their own tables. For example,
two workers on a four-core allocation can use two cores each. If RAM is
tight, the plotter can use fewer threads per plot. Use `--reserve-ram SIZE`
to leave RAM for other applications.

For k28 at strength 2, **a 4 GiB worker allowance supports up to
24 CPU threads**. With more RAM the plotter can skip a packing step.
That takes about 4.50 GiB for four threads or 4.63 GiB for 16.
The plotter chooses the layout automatically. Leave the RAM limit
unset unless you need to protect other work.

**Short on RAM?** A CPU can generate a k28 strength-2 member with **3 GiB**
by rebuilding parts of the plot. Giving it 3,456 MiB saves one of the
three passes. At 3,720 MiB it can finish in one pass with up to 12
threads. At 3,808 MiB it can use up to 16 threads in one pass.
Groups that keep raw members need the larger tables. Allow extra RAM for
group assembly and [compute pool transfers](compute.md#limit-the-resources-a-worker-lends).

To try it without plotting keys, replace `/mnt/plots` with an existing
directory. The benchmark writes one synthetic member there and removes
it afterward.

```bash
xchplot2 bench -d cpu --cpu-workers 1 -k 28 -s 2 --max-host-ram 3GiB --warmup 0 -n 1 -o /mnt/plots
```

For CPU-only `bench` or `batch`, `--max-host-ram min` gives one worker
the smallest supported allowance. At k28 strength 2 that's **3,052 MiB**
for one member, shared across the worker's threads. Actual usage can be
lower. A [3 GiB CPU run](measurements/processors.md#cpu-plotting-with-a-3-to-4-gib-allowance)
peaked at 2,870 MiB. With tables in VRAM, an
[RTX 4090 run](measurements/gpus.md#plotting-with-less-than-1-gib-of-host-ram)
peaked at 214 MiB of host RAM with a 4,352 MiB plotting VRAM limit.
Add `--phase-timing on` to see the thread count and, for replay,
the number of passes.

Leave extra room for the OS and files on a RAM drive. A machine
with 4 GiB of installed RAM will have less than 4 GiB available.
If a service or container also limits the process, leave room above
the worker allowance for the runtime and memory allocator.
On Linux, available RAM accounts for the service and its parent groups.
If the system would start reclaiming memory before the hard limit,
`xchplot2 doctor` reports the effect of `memory.high`.
See [CPU memory requirements and measurements](development/cpu-memory.md)
for the thread limits at each setting.

Before each new plot, a batch worker checks available RAM again. If even
one thread cannot fit, it waits for memory to return. After five minutes
without enough RAM and no other CPU plot in progress, the worker retires.
A CPU-only job reports the problem. GPU workers can continue. If every
selected GPU fails to start and you also selected CPUs, the batch rechecks
the RAM available to the CPUs and continues with the unclaimed rows.
Once active CPU plots finish, the next plots can use the released RAM
for a faster layout within your limit.

CPU-only batches keep the priority they started with. On Linux, CPU workers
running alongside GPUs increase their nice value by 10, up to the system
limit of 19, to give GPU work priority. Workers use their assigned CPUs on
the selected NUMA node.

On Linux, `xchplot2 doctor` shows how many CPUs are visible after `taskset`
and cpuset restrictions. If a service or container shares a lower CPU quota,
it also shows the quota and the automatic thread limit. A quota of 2.5 CPUs
allows two plotting threads. A quota below one CPU still allows one thread,
which Linux can throttle. Worker offers follow the same limits.
Batch workers recheck that shared quota before starting each plot.
If it drops, active plots can finish and new work shares the remaining threads.
The native generator sizes its thread team from the available CPUs and
its input size. Each worker reserves its own table memory before generation.
The writer uses the existing shared compression pool.

CPU workers tune themselves during batch plots, grouped plots and compute
pool jobs. On Linux, the first member uses the assigned CPUs. For later
members with the same k, strength and CPU allowance, xchplot2 can also
try one thread per physical core. This can speed up plotting even when CPU
usage falls. An explicit `compute join --generation-threads` setting
preserves the granted thread count.

On Linux, xchplot2 checks the transparent huge page policy. With
`madvise`, it tries large pages for k28 only when it finds enough
contiguous memory for the first table. Otherwise it uses the system
default. With `always`, it starts with the default and can try small
pages. These trials leave system settings unchanged.

The CPU plotter keeps a new setting after two faster samples. It returns
to the best confirmed setting after a slower trial and can retry that
trial later in a long job. Once it chooses a setting, it compares the
median generation time for each eight members with the first eight.
If one median is more than 25% higher than the other, it tries the
alternatives again. A single slow member won't trigger another trial.

Use `--phase-timing on` to see the thread count, CPU affinity, page
policy and table layout for each member. Look for `tables=dense` when
RAM is tight and `tables=direct` for the faster layout. With
`tables=replay`, `passes` tells you how many times the worker builds
the first table for one member (1, 2 or 3). `table_pages=prefer-large`
means Linux accepted the request. The kernel decides which pages to supply.

```text
[cpu1#0] pinned to NUMA node 1 (cpus 32-63)
```

For a running plotter, inspect all thread masks with:

```bash
grep -h Cpus_allowed_list /proc/$(pgrep -n xchplot2)/task/*/status | sort | uniq -c
```

Use
[`bench`](verify-and-bench.md#benchmark-a-device) on your machine before increasing worker counts.

## Batch completion and worker rates

With `-v`, multi-worker jobs report each worker's rate and suggested batch
sizes that reduce idle time at the end. A slower CPU or GPU takes another
plot when it can help finish the job. It stands down when faster workers can
finish all the queued plots sooner. This estimate accounts for whole plots
and work each device already has in flight.

Shared stderr lines may interleave between workers. The stdout paths identify
successfully completed outputs; see [plotting and recovery](plot.md#create-and-resume-a-plot).

## Per-GPU streaming tier

Append `:tier` to a GPU selector to override its tier:

| Device selection | Effect |
|---|---|
| `--devices gpu,2:tiny` | Use all eligible GPUs and require Tiny on GPU 2. |
| `--devices all,2:tiny` | Include CPU workers as well. |
| `--devices gpu:tiny,2:plain` | Require Tiny on the other GPUs and Plain on GPU 2. |
| `--devices gpu:tiny,2:auto` | Let GPU 2 choose its tier automatically. |

A per-device setting such as `2:plain` takes precedence over `gpu:tiny` or
`all:tiny`. These selections take precedence over the global `--tier`.
Without an override, xchplot2 chooses a tier from the available VRAM.

The specific `:auto` override restores automatic selection for that GPU.
Global `--tier auto` restores automatic selection.
CPU tier suffixes, unknown tiers, and conflicting tiers for the same GPU ID
are rejected. See [memory requirements](#memory-requirements) for this branch's
tiers. `scripts/test-multi-gpu.sh` checks parsing and, when enough GPUs are
visible, runs a multi-GPU smoke test.

## Single-plot multi-GPU strategies

`--shard-plot` makes the selected GPUs cooperate on each plot. Peer transport
is the default. `--host-bounce` uses explicit host-pinned staging when the
peer staging does not fit.

Use the [v2 Plot NFT's pool contract address](plot.md#choose-the-right-plot-nft)
for `POOL_ADDRESS`.

```bash
xchplot2 plot -f FARMER_KEY -c POOL_ADDRESS -o /mnt/plots --devices gpu0,gpu1 --shard-plot
```

Use the two selectors listed on your machine. Add `--host-bounce` to use host staging. Replace the keys and destination as in the [quickstart](../README.md#quick-start).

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

## Memory requirements

At k=28, automatic selection tries the persistent pool, then Plain, Compact,
Minimal, and Tiny. On SYCL you can also request Pinned explicitly. It uses the same
partitioning and matching code as Tiny. Both need the same amount of VRAM
in the packed layout below.
The owning driver supplies free VRAM after context creation. A missing
reading or insufficient `peak + buffer` causes refusal before allocation.

Plain and Compact sort a whole table on the GPU when their memory allowance
permits. Minimal, Tiny and Pinned sort the final table in pieces. When
possible, xchplot2 splits the rows into nonoverlapping ranges so it can
write them in order. Otherwise it merges the sorted pieces in RAM or on
scratch storage. All tiers
produce the same plot for the same inputs. To compare tiers on your machine,
use the same strength, group size and destination and compare seconds per
published member. [Benchmark a device](verify-and-bench.md#benchmark-a-device)

During grouped plotting, if free VRAM drops before a member starts, automatic
tier selection can retry that member at a smaller tier. Its working data must
still fit in host RAM. The progress log and dashboard show the tier change.
An explicit tier stays selected. A `[plot] FAILED` message means that invocation
stopped. In a shell loop over collections, append `|| break` to the plot command
to stop at the first failure.

The pool reuses table storage across stages. Its minimum depends on the
GPU backend, sort workspace and plot strength. When the usual seven
columns do not fit, a k28 pool can use five. With more room, the wider
layout can overlap work and use extra matching buffers.
[Timings with a VRAM limit](measurements/gpus.md#december-17-k28-plotting-with-less-memory)

At k28, Pool, Plain and Compact on discrete Intel (Level Zero) and AMD
(HIP) GPUs can keep an extra 1,040 MiB column in VRAM to sort related
data together. Compact can also do this on NVIDIA with CUB. With less
room the same tier can sort row numbers and fetch the data afterward.
Leave `--tier auto` in place and use `--max-vram` to leave room for
other applications.
[Arc B580 timings and memory use](measurements/gpus.md#arc-b580-after-the-matching-and-merge-changes)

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
See the [integrated Intel limitation](troubleshooting.md#troubleshoot-a-gpu) before production use.

`--check-vram on` requires a verified dedicated GPU memory counter. Shared
or unverified GPU memory supports admission and throughput benchmarking.
The SYCL CPU test worker uses host RAM for admission and skips peak sampling.

Use **free VRAM after context creation**. These k28 strength 2 figures
include the default buffer (128 MiB on SYCL, 256 MiB on native CUDA).
They round up to a whole MiB. They are limits for one worker, not
recommended card sizes. Other applications, higher strengths and different
sort implementations can raise the requirement.

| Tier | SYCL, AMD | SYCL, Intel | SYCL, NVIDIA | Native CUDA |
|---|---:|---:|---:|---:|
| Pool | 5,393 MiB | 5,393 MiB | 5,397 MiB | 5,525 MiB |
| Plain | 5,393 MiB | 5,393 MiB | 5,397 MiB | 5,525 MiB |
| Compact | 4,646 MiB | 4,646 MiB | 4,650 MiB | 4,778 MiB |
| Minimal | 2,668 MiB | 2,675 MiB | 2,668 MiB | 2,796 MiB |
| Tiny | 588 MiB | 595 MiB | 588 MiB | 716 MiB |
| Pinned (manual) | 588 MiB | 595 MiB | 588 MiB | — |

The table models the packed layout on one discrete GPU with HIP, Level Zero
or CUDA. The Intel figures include a fixed transfer window for Minimal,
Tiny and Pinned. The plotter reserves that space automatically.
A physical card also needs room for the driver, display and GPU context.
OpenCL, integrated GPUs and a pipeline split across devices
use the regular layout. On SYCL its k28 Tiny floor is 1,228 MiB with the
default buffer. See the [SYCL](../src/host/VramBudget.hpp) and
[native CUDA](../backends/cuda/src/host/VramBudget.hpp) allocation models
and the [packed workspace calculation](../src/host/ResidentSizing.hpp).

On a 4 GiB GPU, leave the tier on automatic. If the driver and other
applications leave enough free memory, k28 can use Minimal. Tiny can work
with less VRAM if you have enough host RAM. A larger GPU can use more
memory for speed. A tighter VRAM cap can increase
[host RAM use](#use-host-ram-and-disk-spill).

In the wider k28 Pool layout, xchplot2 times two ways to match rows in tables
2 and 3 while producing the first member. Each table keeps its faster method
for that GPU and strength. When scratch is tight, the matcher can process
the rows directly. Use `--phase-timing on` to see each table's preference.

With `--verbose`, the `vram:` line compares two numbers.

- **Peak** is the largest drop in free GPU memory the driver reported
  during plotting. A game or a farmer using the same GPU can affect it.
- **Estimate** is the space xchplot2 planned for this job, including
  matching workspace and a safety margin. `--max-vram` limits this budget.
  The driver and other applications need space of their own.

If the peak exceeds the estimate, normal plotting warns and keeps the
completed plots. To check the estimate, run again on an idle GPU with
`--check-vram on`. This makes an overrun fail the check. Use
`--vram-margin SIZE` to reserve more room for other GPU activity.

Lower VRAM tiers generally need more host RAM. Set `--max-host-ram` to leave
room for the OS and other workers; see [host RAM and disk-offload](#use-host-ram-and-disk-spill).
Host admission uses a separate model of pinned and anonymous memory, plus a
reserve. Eligible storage can be moved to disk when that model does not fit.

Memory quantities in this guide use MiB/GiB. Environment names ending in
`_MB` take MiB counts; existing diagnostic output may label them `MB`.
For boundary tests and the limits of software caps, see
[CONTRIBUTING.md](development/ci.md#gpu-ci).

## Use host RAM and disk spill

**When both RAM and VRAM are tight.** On a discrete NVIDIA, AMD or
Intel GPU, try one k28 plot with a 2 GiB budget for each. These limits
cover the plotting workspace. Leave extra memory for the OS, driver and
runtime. Run this in a writable directory with 2 GiB free for the output.

```bash
xchplot2 bench -d gpu0 -k 28 -s 2 -n 1 --warmup 0 --max-host-ram 2GiB --max-vram 2GiB -o . -v
```

Look for `k28 Tiny replay` and `no spill` in the output. The GPU repeats
some work to avoid writing temporary tables to disk. The benchmark
removes its plot when it finishes. If you have RAM to spare, leave
the limits off for speed. [Compare memory use and plot times](measurements/gpus.md#december-21-tiny-replay).

[Tiny replay](development/gpu-memory.md#tiny-replay) works with native
CUDA and with the CUDA, HIP and Level Zero backends in the SYCL build.
Leave the tier on automatic or choose `--tier tiny`. A numeric RAM
limit still allows spill on other layouts.

**Short on system RAM but have several GiB of free VRAM?** The plotter
can send the writer one small piece of a k28 plot
at a time. Try a single plot with 512 MiB for the worker. Leave the
VRAM limit off to let the plotter use the space available on the GPU.

```bash
xchplot2 bench -d gpu0 -k 28 -s 2 -n 1 --warmup 0 --max-host-ram 512MiB --no-auto-spill -o . -v
```

If the plotter chooses `Tiny packed`, look for `1 pass` and
`no spill`. More system RAM can help if the job needs many passes.
The [smallest tested RAM budgets](measurements/gpus.md#plotting-with-less-than-1-gib-of-host-ram)
depend on the build and the GPU. Neither limit covers the whole system.
A RAM drive also needs about 0.94 GiB per output file.

**Filling a drive or building a group?** Grouped `plot` and `fill`
can also use replay. Leave room in
system RAM for the group builder as well as the GPU tables. For example,
an 8 GiB host budget and a 512 MiB plotting VRAM limit worked for a
two-member k28 group on NVIDIA. The producer line shows **Tiny packed**
or **Tiny replay** and the number of passes. Each pass contributes to
the same member. Group assembly can still need scratch space even when
GPU generation uses none.

Leave the tier on automatic for normal jobs. If a grouped job cannot
fit a GPU worker, `--tier tiny` also lets that worker rebuild the
tables for smaller parts of each member. This can take minutes per
member. Try one group before committing to a full drive.

**Short on VRAM but have more system RAM?** Give the plotting worker
as much RAM as you can spare. With a 1 GiB VRAM allowance, try a
4 GiB RAM limit first. A single pass can be much faster than
rebuilding the same tables for each output range.

```bash
xchplot2 bench -d gpu0 -k 28 -s 2 -n 1 --warmup 0 --max-host-ram 4GiB --max-vram 1GiB --no-auto-spill -o . -v
```

The planner estimates how much
data each layout needs to read. Two passes can be faster than one
if the GPU can read larger pieces of each table. Compare seconds
per plot before adjusting the limits. The reported VRAM
budget covers plotting allocations and a safety margin. The driver,
desktop and other applications can require more memory.

If the plotter reports many passes per member, it is rebuilding
tables to stay within your limits. Even 64 passes produce just one
member. This can take several minutes. Before you start a long job,
try the same benchmark with more host RAM or VRAM if you have it.

**If you only have 1 GiB of each for plotting**, try the experimental
k28 path below. It can take several minutes
per member. Use a writable directory with room for the finished plot.
On a RAM drive, the output needs about 0.94 GiB of additional system RAM.

```bash
xchplot2 bench -d gpu0 -k 28 -s 2 -n 1 --warmup 0 --max-host-ram 1GiB --max-vram 1GiB --no-auto-spill -o . -v
```

For `batch` and `bench`, keep `--no-auto-spill` with the numeric host
limit to allow the slowest in-memory layouts. Check for
`k28 Tiny replay` and `no spill` before starting a longer job. The plotter
reports progress as it compresses each range. All ranges contribute to
one plot. If you can spare more VRAM, remove `--max-vram 1GiB` first.
That can [cut repeated work](measurements/gpus.md#december-22-plotting-with-1-gib-of-ram)
even when the host RAM limit stays at 1 GiB.

**Standard k28 layouts without replay.** At the lowest VRAM settings
in the [tier table](#memory-requirements), a single
strength-2 worker with one output slot completed k28 plots with a **4 GiB
host RAM limit on Minimal** and **6 GiB on Tiny**. Leave extra RAM for
your OS, other applications and group assembly.

| Tier | Working tables in host RAM |
|---|---:|
| Compact | 2,080 MiB |
| Minimal | 2,080–3,120 MiB |
| Tiny or Pinned | 2,145–5,200 MiB |

The lower end of each range needs more free VRAM. Allow extra host RAM
for compression, output and other buffers. The group assembler can read
a finished table directly, saving a separate 2,080 MiB output buffer.

The plotter uses spare VRAM for keys in 32.5 MiB steps. If host RAM
is tight, it can reuse space in the working tables and sort fewer rows
at a time. Tiny and Pinned can also move up to 31 pages of metadata to
VRAM, 65 MiB each. These choices are automatic. Smaller sorting windows
can slow plotting, so leave the limits on automatic unless you need to
reserve memory for other work.

If a job stops at your host RAM limit, the message shows the shortfall
and suggests a new `--max-host-ram` value. Check that the machine has
enough free memory before raising the limit.
[How the layouts work](development/gpu-memory.md)

**Regular layouts.** The spill options below apply when the wider
tables fit in VRAM.

**Native CUDA.** Plain and Tiny can spill output buffers. Tiny needs its
GPU-visible host tables in RAM. Compact can also spill cold metadata and
T2 X-bits. Minimal can place those tables in file-backed mappings. If Tiny
fits in VRAM but runs out of host memory, try Minimal when the card has
enough free VRAM, or reduce the number of workers.

**SYCL.** Tiny and Pinned can also spill tables. The SYCL examples below
use this extra flexibility.

Lower VRAM tiers keep more intermediate data in host RAM. A tier can fit
the GPU and still exceed the host's available memory.

xchplot2 checks each tier's estimated host peak before allocation. If the tier
would exceed available host RAM, the plotter automatically tries to reduce its
working set. If the remaining working set still does not fit, it refuses the plot.

| What you want | Option to add to the plotting command |
|---|---|
| Let automatic mode use available storage | Omit scratch and memory overrides. |
| Choose a spill directory | `--temp-dir /mnt/nvme/xchplot2-spill` |
| Cap modeled host memory | `--max-host-ram 8G` |
| Spill all tables the selected tier supports | `--max-host-ram min` |
| Keep automatic plotting in RAM | `--no-auto-spill` |

A numeric `--max-host-ram` sets the memory budget for the whole work
queue. CPU and GPU workers share it. Leave some headroom. The driver,
runtime and file buffers can make process memory exceed the estimate.

The persistent GPU pool can use fewer
drain buffers, and streaming GPU tiers can also spill tables.
With `--max-host-ram min`, the work queue uses one plotting worker. If a
GPU's tier cannot use the selected scratch directory, the queue can use the
next eligible GPU. Linux admission uses the memory available inside the
process’s cgroup.
The diagnostic `--sycl-cpu-test on` runs a device implementation on host
memory and requires an uncapped test run. Use the native CPU backend for a
RAM-limited CPU job.

An output slot holds the generated rows until the writer finishes reading
them. The GPU can then reuse that memory while the writer publishes the
file. The plot counts as complete only after publication.

At transfer time, an automatic batch reuses a free slot.
If the writer is still busy, the batch can use another slot within its RAM
budget. If that allocation fails for lack of RAM, the member waits for an
existing slot and finishes. Verbose output reports the slots used. A k28
pool that compares matching algorithms also reports its preferences for
tables T2 and T3.

Two slots let generation continue while the writer reads the previous
member. A third can absorb variation in write time. Under memory pressure, xchplot2
compares the scratch traffic needed at each depth. It can start with one
slot to keep an active table in RAM when a second slot would push its pages
to disk. A long batch can adjust the depth using measured generation,
publication and scratch times.

Use `--drain-slots N` to fix the depth. To keep the batch in RAM, omit
`--max-host-ram` and pass `--no-auto-spill`. An explicit host RAM limit
allows eligible tables to use scratch outside Tiny replay. If scratch
is unavailable, the plotter uses a ring that fits in RAM when one is
available.
GPU workers sharing one temp directory divide its available
space, giving priority to plots that need disk to fit their RAM grant.
If the preferred split would exclude a GPU, another worker can spill a
smaller table to free host RAM for it.

A numeric `--max-host-ram` and automatic spill use the tables that fit
the worker's scratch space. On a filesystem that supports positional I/O
but cannot back a writable mapping, Minimal can still stream T3 and T2
X-bits and keep the final fragment merge in host RAM. `--max-host-ram min`
requires scratch that can hold all the tier's eligible tables, including
a writable mapping when Minimal needs a separate merge file.
On Linux with a discrete GPU using CUDA, HIP or Level Zero, SYCL k28
Minimal batches reuse the space reserved for the last table to hold keys
and X-bits, then reuse the metadata buffer for the final sort. This saves
another 2,080 MiB of host RAM per worker. That layout keeps the shared
tables in RAM and needs no scratch file or writable mapping.

Use `--auto-spill` to re-enable
the fallback after an earlier flag or configuration setting. Replace an exported
`XCHPLOT2_MAX_HOST_RAM` or `XCHPLOT2_NO_AUTO_SPILL` with `--max-host-ram SIZE`
or `--no-auto-spill`, or set `max-host-ram` or `auto-spill` in the command’s TOML section.

Compact can spill T2 X-bits and the first pass of T3. Without the shared
layout, Minimal can spill T2 X-bits and all of T3, and use a file for the
final fragment merge. Tiny and
Pinned can spill T1 and T2 metadata, T2 X-bits and T3 output. Two shared 32 MiB
windows let disk I/O overlap compute.

On the same Linux backends, k28 Tiny and Pinned batches keep T3 in RAM.
When both metadata tables fit, xchplot2 reuses their space for T3 and
the final sort. If a second output slot would force tables to disk,
the worker can reuse one of those buffers for a single output slot,
saving another 2.03 GiB. With less RAM the worker can spill the X-bits
or both metadata tables. Spilling just one metadata table would save no RAM.

Notes:

- **Only spilled tables need a temp directory.** Before spilling, xchplot2
  checks that the directory is writable and disk-backed. Spilling to a
  RAM-backed directory such as a `/tmp` mounted on tmpfs consumes host memory.
  Set `--allow-ram-temp on` to allow it.
- **Allow scratch space for each GPU worker.** For a full spill at k28,
  allow 2.1 GiB for Compact, 5.1 GiB for Minimal, or 7.2 GiB for Tiny or Pinned.
  For the Linux batches described above, 5.1 GiB covers Tiny and Pinned.
  The batch checks the available space before plotting.
- **Repeated sort passes increase temporary I/O.** Inspect the
  `[spill] this plot:` line for your configuration and size the drive's
  endurance from its write volume.
- **`--max-host-ram` bounds the unswappable class** — pinned plus
  anonymous, the class that gets a process OOM-killed. One table
  (`h_frags`, on Minimal) is spilled as a file-backed mapping
  instead: those bytes leave the dangerous class but stay resident
  until the kernel needs them back, so they still show in RSS. Where
  the two differ, the log reports both.
- Linux unlinks temporary files at creation. Windows uses delete-on-close.
  Streamed writes can grow the file on filesystems without preallocation.
  Mapped scratch needs a filesystem that can back the writable range.

[Command reference](../REFERENCE.md)
