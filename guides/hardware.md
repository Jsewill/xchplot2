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
The SYCL and CUDA-only builds use the same generator. When CPU and GPU workers
share a batch, the scheduler starts with estimates for the selected k and
strength. It uses observed completion times to decide whether another member
on a slower worker will shorten the job.

Combine selectors with commas:

| Selector | Workers |
|---|---|
| `0` or `gpu0` | One GPU by its current xchplot2 index |
| `pci:0000:01:00.0` | The GPU at that PCI address on this machine. Copy its address from `xchplot2 devices -v`. |
| `gpu` | Every eligible GPU |
| `cpu` | Every CPU NUMA node available to the process |
| `cpu1` | One CPU NUMA node |
| `all` or `gpu,cpu` | Every eligible GPU and available CPU NUMA node |

For example, use `--devices gpu0,gpu2,cpu` to select two listed GPUs and CPU workers together. To give each selected CPU node two plot workers, use `--devices cpu --cpu-workers 2`.

`plot` and `batch` distribute independent plots through a shared queue,
with one worker per GPU. Repeated selectors are deduplicated. Each GPU
chooses a tier from its own free VRAM; host memory scales with the workers
and their tiers. Storage, CPU compression, and PCIe bandwidth are shared.

## CPU worker count and NUMA

`--cpu-workers auto|max|N|off` sets the count **per selected NUMA node**.
Selecting a nonzero count also opts in to CPU plotting. By default, `auto`
uses up to four workers per node for CPU-only jobs and one per node
alongside a GPU. When RAM is tight, `auto` prefers fewer workers if that
lets it use more CPU threads. `max` allows one worker
per available logical CPU on each selected node, subject to RAM. An explicit
`N` requests up to that many workers per node. Available host RAM and the
Linux CPU quota limit their combined count.
`0` or `off` disables CPU workers even with `--devices all`.

Each CPU worker generates one plot at a time. Workers on the same node
divide its available CPUs and reserve RAM for their own tables. For example,
two workers on a four-core allocation can use two cores each. If RAM is
tight, the plotter can use fewer threads per plot. Use `--reserve-ram SIZE`
to leave RAM for other applications.

Before each new plot, a batch worker checks available RAM again. If even
one thread cannot fit, it waits for memory to return. After five minutes
without enough RAM and no other CPU plot in progress, the worker retires.
A CPU-only job reports the problem. GPU workers can continue.

CPU-only batches keep the priority they started with. On Linux, CPU workers
running alongside GPUs increase their nice value by 10, up to the system
limit of 19, to give GPU work priority. Workers use their assigned CPUs on
the selected NUMA node.
Device enumeration and worker placement honor the inherited
affinity mask, including `taskset` and cpuset limits. Automatic thread budgets
and worker offers also honor the tightest Linux cgroup CPU quota. They use
whole CPU lanes, rounded down, with one lane for a positive quota below one CPU.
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
trial later in a long job. Use `--phase-timing on` to see the thread count,
CPU affinity and page policy for each member. `table_pages=prefer-large`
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

## Single-plot multi-GPU

`plot` and `batch` default to a work queue that builds independent members
on the selected GPUs. `--strategy work-queue` selects it explicitly. Use
`--strategy shard` or `--shard-plot` to have multiple CUDA GPUs cooperate
on each member. Shards exchange data over CUDA peer links when available
and use bounded pinned host transfers between GPUs without a peer link.
`--host-bounce` selects host staging for every exchange.

Use the [Plot NFT's pool contract address](plot.md#choose-the-right-plot-nft)
for `POOL_ADDRESS`.

```bash
xchplot2 plot -f FARMER_KEY -c POOL_ADDRESS -o /mnt/plots --devices gpu0,gpu1 --shard-plot
```

Use the two selectors listed on your machine. Add `--host-bounce` to use host staging. Replace the keys and destination as in the [quickstart](../README.md#quick-start).

Sharding is experimental and GPU-only. Its replicated tables and sort scratch
have no per-shard peak model. For `--max-host-ram`, a nonzero `--max-vram`, an
explicit `--vram-margin`, or `--check-vram on`, use the work queue.

`--strategy pipeline` or `--pipeline-plot` assigns stages to two or three
GPUs. A two-GPU pipeline passes the sorted T2 output to the final stage.
A three-GPU pipeline also splits after the T1 sort. Use `--pipeline-depth N`
(default 2) to set the number of preallocated boundary buffers. Use
`--pipeline-stage-tiers tiny:minimal` for two stages or supply three
colon-separated Tiny or Minimal tiers for three stages. The planner checks
the tier peak and VRAM margin for each selected card. The two-GPU pipeline
can place handoff buffers in the receiving GPU's memory with
`--pipeline-peer-copy on`. That memory counts against its VRAM cap. The
default handoff uses pinned host memory. A work queue supports host RAM
budgets and measured VRAM peak checks across independent workers.

## Memory requirements

At k=28, auto selection tries the persistent pool, then Plain, Compact,
Minimal, and Tiny. Native CUDA has no separate Pinned tier.
The owning driver supplies free VRAM after context creation. A missing
reading or insufficient `peak + buffer` causes refusal before allocation.

Plain and Compact sort a whole table on the GPU when their memory allowance
permits. At k28, Minimal and Tiny reuse resident metadata space to split
the final table into nonoverlapping ranges. The GPU sorts each range
separately. If the ranges would overflow or the workspace is unavailable,
the host merges the sorted pieces. All tiers produce the same plot for
the same inputs. To compare tiers, keep the strength, group size and
destination fixed and compare seconds per published member. [Benchmark a device](verify-and-bench.md#benchmark-a-device)

During grouped plotting, if free VRAM drops before a member starts, automatic
tier selection can retry that member at a smaller tier. Its working data must
still fit in host RAM. The progress log and dashboard show the tier change.
An explicit tier stays selected. A `[plot] FAILED` message means that invocation
stopped. In a shell loop over collections, append `|| break` to the plot command
to stop at the first failure.

The persistent pool reuses table storage across stages. Its minimum depends
on plot strength and the sort workspace requested by the CUDA runtime.
Extra memory can fund overlapping work when it fits. [Native CUDA
measurements](measurements/gpus.md#native-cuda-matching)

The streaming base peaks below come from [VramBudget.hpp](../src/host/VramBudget.hpp).
They are allocation models, not the desktop driver deltas or host RSS in
[BENCHMARKS.md](measurements/legacy-gpus.md#gpu-results).

| Tier | Base peak, MiB | Base + default 256 MiB buffer |
|---|---:|---:|
| Plain | 7,290 | 7,546 |
| Compact | 5,201 | 5,457 |
| Minimal | 3,641 | 3,897 |
| Tiny | 1,064 | 1,320 |

These k28 strength-2 values round up to whole MiB. Compact and Minimal
include the match index and counter as well as the table storage. When
about 1,104 MiB more is available, Compact can keep another column and a
full index on the GPU and finish the last table in one pass. Leave
`--tier auto` in place to let xchplot2 use the available space.

The native allocator bounds live bytes and physical CUDA pool reservations.
Its internal 128 MiB reserve is part of the configured 256 MiB buffer,
counted once. The persistent pool can use an additional 2,080 MiB for
D2H/Xs overlap when it fits; this overlap is optional.

The `vram:` diagnostic shows the selected allowance. Ordinary plotting and
throughput benchmarks warn when sampled GPU memory use exceeds that allowance.
A benchmark still reports its completed plots. Use `--check-vram on` on an
idle GPU to make a model overrun fail the run. Other applications can change
adapter-wide free memory while a plot is running.
Use `--vram-margin SIZE` to change the buffer. A shared desktop may need
more headroom. Models scale with k.

Lower VRAM tiers generally need more host RAM. Use the current per-tier
[host RSS measurements](measurements/legacy-gpus.md#gpu-results) for
planning, with room for the OS and other workers. Host admission uses a
separate model of pinned and anonymous memory, plus a reserve. Eligible
storage can be moved to disk when that model does not fit.

Memory quantities in this guide use MiB/GiB. Option values such as `512M`
and `4G` use binary units. Some diagnostic output labels MiB as `MB`.
For boundary tests and the limits of software caps, see
[CONTRIBUTING.md](development/ci.md#gpu-ci).

## Use host RAM and disk spill

Lower VRAM tiers keep more intermediate data in host RAM. A tier can fit
the GPU and still exceed the host's available memory.

xchplot2 models each tier's host peak and checks it before allocating
anything. When the tier does not fit, it **tries to spill eligible cold tables to a
usable temporary directory** by default. If the remaining working set still does not fit, it refuses.
Automatic spill is used only when admission would otherwise fail.

| What you want | Option to add to the plotting command |
|---|---|
| Let automatic mode use available storage | Omit scratch and memory overrides. |
| Choose a spill directory | `--temp-dir /mnt/nvme/xchplot2-spill` |
| Cap modeled host memory | `--max-host-ram 8G` |
| Spill all tables the selected tier supports | `--max-host-ram min` |
| Keep automatic plotting in RAM | `--no-auto-spill` |

A numeric `--max-host-ram` applies to the whole work queue. CPU workers share
that budget with GPU workers. The persistent GPU pool can retain fewer drain
slots, and streaming GPU tiers can route eligible tables to disk.
With `--max-host-ram min`, the work queue uses one plotting worker. If a
GPU's tier cannot use the selected scratch directory, the queue can use the
next eligible GPU. On Linux, admission uses the headroom available inside
the process's cgroup.

An output slot holds a member in host RAM until its file is published. On
the Pool tier, the GPU can generate the next member while the writer still
holds that slot. At transfer time, an automatic batch reuses a free slot.
If the writer is still busy, the batch can use another slot within its RAM
budget. If that allocation fails for lack of RAM, the member waits for an
existing slot and finishes. Verbose output shows how many slots the batch
used.

On streaming tiers, two slots let generation overlap with publication. A
third can absorb variation in write time. Under memory pressure, xchplot2
compares the scratch traffic needed at each depth. It can start with one
slot to keep an active table in RAM when a second slot would push its pages
to disk. A long batch can adjust the depth using measured generation,
publication and scratch times.

Use `--drain-slots N` to fix the depth. To keep the batch in RAM, omit
`--max-host-ram` and pass `--no-auto-spill`. An explicit host RAM limit
allows eligible tables to use scratch. If scratch is unavailable, the
plotter uses a ring that fits in RAM when one is available.
GPU workers sharing one temp directory divide its available
space, giving priority to plots that need disk to fit their RAM grant.
If the preferred split would exclude a GPU, another worker can spill a
smaller table to free host RAM for it.

A numeric `--max-host-ram` and automatic spill use the tables that fit
the worker's scratch space. Compact can stream T2 X-bits even when its
larger metadata files would exceed that space. Minimal needs writable
mappings to spill either table. `--max-host-ram min` requires scratch
that can hold all the tier's eligible tables. `--auto-spill`
re-enables the fallback after an earlier flag or configuration setting. Replace an exported `XCHPLOT2_MAX_HOST_RAM`
or `XCHPLOT2_NO_AUTO_SPILL` with `--max-host-ram SIZE` (also `-M SIZE`) or `--no-auto-spill`.
For persistent settings, use `max-host-ram` or `auto-spill` in the `plot`,
`batch`, or `bench` TOML section.

Compact can stream T1 and T2 metadata, the first pass of T3, and the 4-byte
T2 X-bits column. Minimal can use file-backed mappings for metadata and X-bits.

**Tier support is not uniform**, because what a tier does to a table
decides whether the table can leave RAM at all:

| Tier | Available reduction |
|---|---|
| Plain | Drain slots only |
| Compact | Cold metadata and T2 X-bits through the spill engine and a variable number of drain slots |
| Minimal | Metadata and T2 X-bits as file-backed mappings; then drain slots |
| Tiny | Drain slots only; GPU-visible host tables cannot be mapped to disk |

Minimal uses file-backed mappings for metadata and T2 X-bits. These bytes
can be evicted under pressure but remain in RSS while resident; the log
reports them as reclaimable. Tiny's GPU-visible host tables must stay in
RAM, so its reduction is limited to drain slots.

Notes:

- **The temp dir must be real disk.** `/tmp` is tmpfs on most systemd
  distributions, i.e. RAM — spilling there consumes the memory the budget
  exists to bound, and it defeats the mapping route just as thoroughly
  (a `MAP_SHARED` mapping over a tmpfs file is anonymous memory with
  extra steps). xchplot2 refuses a RAM-backed temp dir: an explicit
  `--max-host-ram` throws, and the automatic rescue stands down and says
  so in the out-of-RAM message rather than trading one confusing error
  for another. A disk-backed `/tmp` needs no override.
  `--allow-ram-temp on` permits single-member spill to RAM-backed storage
  with a warning. The path must exist and be writable before plotting starts.
- **Allow scratch space for each GPU worker.** For a full spill at k28,
  allow 6.1 GiB for Compact or 3.1 GiB for Minimal. The batch checks the
  available space before plotting.
- **Repeated metadata passes increase temporary I/O.** Inspect the
  `[spill] this plot:` line for your configuration and size the drive's
  endurance from its write volume.
- **`--max-host-ram` bounds the unswappable class** — pinned plus
  anonymous, the class that gets a process OOM-killed. On `minimal` both
  tables go as file-backed mappings instead: those bytes leave the
  dangerous class but stay resident until the kernel needs them back, so
  they still show in RSS. Where the two differ, the log reports both.
- Linux unlinks temporary files at creation. Windows uses delete-on-close.
  Streamed writes can grow the file on filesystems without preallocation.
  Mapped scratch needs a filesystem that can back the writable range.

[Command reference](../REFERENCE.md)
