# xchplot2

CPU and CUDA plotter for Chia v2 proofs of space (CHIP-48). Produces
PoS2 1.0 `.gplot` files, byte-identical to the pinned
[pos2-chip](https://github.com/Chia-Network/pos2-chip) CPU reference.

This is the **`cuda-only` branch**, using native CUDA for NVIDIA GPUs.
The [`main` branch](https://github.com/Jsewill/xchplot2) uses
SYCL/AdaptiveCpp for NVIDIA, AMD, and Intel.

This build pins [pos2-chip 1.0.1](https://github.com/Chia-Network/pos2-chip/releases/tag/1.0.1).
Plots and job manifests from 1.0.0 remain compatible. Experimental PoS2
plots made before 1.0 require replotting with a new job manifest.
Farmer plot-group integration has merged upstream; release and activation
support must still be confirmed in the
[compatibility notes](contrib/pos2-reference/README.md).
Only k28 plots are intended for farming; smaller supported sizes are for testing.

Linux and experimental native Windows builds include
[grouped plotting, drive filling and growth](REFERENCE.md#grouped-plotting-and-drive-filling).
These commands are included in native CUDA source builds and CUDA packages
starting with version 0.15.0.

[Quick start](#quick-start) · [Hardware](#hardware-compatibility) ·
[Build](#build) · [Commands](#use) · [Performance](#performance) ·
[Documentation](#documentation)

## Quick start

Install xchplot2 on each machine from a [binary archive](INSTALL.md#binary-archives),
use a [container](INSTALL.md#container), or [build from source](#build).
A new fill needs your farmer public key (`-f`) and one pool identity. In the
examples, replace `FARMER_KEY` with the hex key from `chia keys show` and
`POOL_ADDRESS` with the Plot NFT contract address from `chia plotnft show`
on your wallet machine. If you plot with an OG pool public key, use `-p`
in place of `-c`. [Finding your plotting keys](https://docs.chia.net/reference-client/plotting/plotting-how-to/)

### Replot a full PoS1 farm

Run this on the harvester to replace eligible PoS1 plots with k28 PoS2 plots.
By default it uses the plot directories in your Chia configuration. On a
full drive, it can delete old plots to make room for the first replacement.

```bash
xchplot2 fill --replot -f FARMER_KEY -c POOL_ADDRESS
```

xchplot2 looks for `chia` on your `PATH`, then in the usual installation
locations. It uses `CHIA_ROOT` for the data directory if set, otherwise
`.chia/mainnet` in your home directory. Use `--chia-executable FILE` to
select another Chia installation or `--chia-root DIR` to select another
data directory. You can set either one independently.

To replace old plots from just one configured directory, add
`--replot-source-root /mnt/plots`. Repeat it to include more directories.
xchplot2 still accounts for the plots your harvester is farming elsewhere.

`fill` plans automatically. For an **optional preview**, run the following
without plotting keys. It shows which drives are selected and how much space
may be freed. Add `--verbose` to list individual files.

```bash
xchplot2 plan --replot
```

The preview reads your harvester and full node. To start replotting, you need
a synced node on a network where PoS2 is active, a connected farmer and
compatible harvester, and a running PoS2 solver.

The preview shows the deletion limit for `--replot-delete-ahead auto`.
If a drive has no space for recovery records, the preview names
the drive and tells you how many bytes to free before starting. To keep each
old plot until its replacement is ready, add `--replot-delete-ahead off` to
`fill` and to any preview. The planner can start with a smaller group that
fits the available space and use larger groups as old plots retire. To resume,
run `xchplot2 fill DIR` with any available plot directory in the job.
[Replotting, shared compute and recovery](REFERENCE.md#replacing-an-existing-farm)

To include a remote worker in a replot, run `xchplot2 compute create` on the
plotting machine and `xchplot2 compute join` on the worker before the replot
or its preview. The replot uses workers that fit its farming limits.

### Fill drives with one remote worker

Use this example to fill **free space** while keeping existing plots.
The machine with the drives plots locally and writes the files. A second
machine on the same LAN can generate additional members and send them back.

**1. On the machine with the drives**, replace `/mnt/farm` with the
directory containing your mounted plot drives. The optional `--tui` opens
the dashboard immediately. You can also open it later by pressing Enter on
an empty line during an interactive fill.

```bash
xchplot2 fill /mnt/farm -f FARMER_KEY -c POOL_ADDRESS --tui
```

**2. On the worker**, run this command while the fill is running. It needs
no plotting keys or drive paths.

```bash
xchplot2 compute join
```

On a fresh installation, `fill` starts and advertises a compute pool when it
has enough RAM. A new worker joins the only eligible pool it finds, or asks
you to choose if there are several. Leave the worker command running. Press
Ctrl-C on the worker when you want to stop lending.

**See it working.** On the plotting machine, press `3` for **Workers**.
Look for the worker’s name and its first delivered member. If the worker
cannot find the pool, select the pool in **Workers** and press Enter.
On the worker, run `xchplot2 compute join --broker HOST:PORT` using the
plotting machine’s LAN address and the port shown under **Broker**.
[Network and firewall setup](REFERENCE.md#networks-and-dedicated-brokers)

### Preview the drives or resume later

For an optional preview of the selected drives, run `xchplot2 plan /mnt/farm`.
A new fill uses eligible mounted drives beneath the supplied
directory. If there are no mounts beneath it, the directory itself is the
destination. Use `--directory-only` to target the parent itself, or pass
specific directories to write into a subdirectory on each drive.
For a large farm, `xchplot2 plan --paths-from drives.txt` reads one directory
per line. You can use the same list with `fill`. The planner accounts for
shared capacity when several directories use the same storage.

`fill` chooses the group size for each destination. On HDDs and unidentified
drives, a new k28 job targets 72 members per file until it has reader
measurements at different sizes. SSDs and NVMe drives use their respective
storage and harvester estimates. A smaller group can use the space left on a
drive or start a replot on a nearly full one. Collections rotate automatically
on each drive. To number up to 50 files `m001` through `m050` on each HDD,
add `--collection 1 --max-groups 50` and use one destination directory per
drive. [Group sizes and collections](REFERENCE.md#farming-layout)

To continue a saved job, run
`xchplot2 fill` with any member destination, for example
`xchplot2 fill /mnt/farm/disk1`. It restores the saved keys and can rebuild
a completed group that was deleted. [Fill recovery](#continue-a-stopped-or-interrupted-fill)

By default, any machine that can reach the broker can enroll automatically.
To require approval, run `xchplot2 compute create --no-start --broker-policy approve`
on the plotting machine before its first fill. The automatic broker stops when
the job ends. Workers keep their enrollment for the next fill. Add `--compute off`
to a fill to keep it local. [Shared compute and background workers](#shared-compute)

## Hardware compatibility

| Resource | Requirement or tested scope |
|---|---|
| NVIDIA | Maxwell or newer. Pre-Turing GPUs require a CUDA 12.x build. RTX 4090 is in the current hardware benchmark set. |
| VRAM | Tiny needs 1,320 MiB free after context creation at k=28, including native CUDA's default 256 MiB buffer. |
| Host RAM | Depends on tier and worker count. Lower VRAM tiers generally use more host RAM; see [memory requirements](REFERENCE.md#memory-requirements). |
| CPU plotting | `fill` can use CPU workers automatically. For ordinary `plot`, select `--devices cpu`, `--devices all` or `--cpu`. |
| OS | Linux is tested. WSL2 uses the Linux build; native Windows remains experimental. macOS is unsupported. |

The [benchmark report](BENCHMARKS.md) records tested hardware and toolchains.
Build checks and GPU hardware checks are described separately in
[CONTRIBUTING.md](CONTRIBUTING.md). Physical low-capacity cards are outside
the latest benchmark set; a software VRAM cap does not certify another card.

## Build

Install the [build dependencies](INSTALL.md#requirements), then build the CLI
and list the devices it sees.

```bash
cargo install --git https://github.com/Jsewill/xchplot2 --locked --branch cuda-only
xchplot2 devices
```

The [installation guide](INSTALL.md) covers Cargo, CMake, architecture
selection, containers and Windows/WSL2. CMake also builds the parity and host tests.

## Use

See [configuration and argument files](REFERENCE.md#configuration-and-argument-files)
for reusable options. `xchplot2 --help` prints command syntax.

### Storage planning and filling

| Command | Purpose and guide |
|---|---|
| [xchplot2 plan](REFERENCE.md#grouped-plotting-and-drive-filling) | Preview a farming layout; optionally save it for execution |
| [xchplot2 fill](REFERENCE.md#grouped-plotting-and-drive-filling) | Populate destination drives and resume interrupted work |

With no paths, `xchplot2 plan` lists candidate volumes. Use
`--paths-from FILE` for a list of directories, or `--discover-farm` for
the plot directories in your harvester configuration. If you plot on a
different machine, use the [intended harvester's profile](REFERENCE.md#farming-layout).

Press **Enter on an empty line** during a foreground `fill` to open the
dashboard, or start with `--tui` to open it immediately. It shows seconds per
newly published member, members on disk, and which workers are delivering
results. Press `4` for Plot activity to
follow a group through publication or see why it is waiting. Press `5` for
Farm to check a drive for missing groups, then `o` for Farm observations.
With a harvester log connected, you can see which lookups went over their
deadline while plotting. Press Enter for row details and Esc to go back.
Press `q` to return to ordinary output while plotting continues. Press **Enter**
in that terminal to bring the dashboard back. On Linux, you can also run the
printed `kill -USR1 PID` command from another terminal to open it in the original
terminal. To watch from a second terminal,
run `xchplot2 status /mnt/plots --tui` there. When the fill reaches
its limit, Operations shows what finished and why.
Press `t` to switch between Instrument panel and Farm explorer or change the
colors. Enter applies your choice to the current terminal, and `s` saves it
for future dashboards. To open Farm explorer with a light background, run
`xchplot2 status /mnt/plots --tui --tui-layout explorer --tui-theme light`.
Use `pause`, `drain`, `resume` and `retire` to control
the job or individual destinations. You can also
[revise an existing fill](REFERENCE.md#revising-a-running-fill) as capacity changes.

To reserve more free space on an ordinary fill, preview the change against
one of its destinations and apply it with `fill`.

```bash
xchplot2 plan /mnt/plots --leave-free 100G --save-plan revised.plan
xchplot2 fill revised.plan
```

The new free-space reserve applies to future work. Completed plots and groups
already under construction keep their assignments. Keep the job's `.xchplot2`
records for resume. To start an independent job on the same drive, choose a new
empty directory.

For a full PoS1 destination, start with the [replot quick start](#replot-a-full-pos1-farm).
You can limit retirement to selected drives or a number of old files, cap early
deletion in bytes, and verify full proofs on replacement groups. [Migration options](REFERENCE.md#replacing-an-existing-farm)

### Continue a stopped or interrupted fill

Run `xchplot2 status DIR --inspect` from any available member directory to see what the job can still use and what needs attention. Add `--tui` for the dashboard. The Farm ledger shows files on each destination. A plain `xchplot2 fill DIR` continues a saved job.

| What happened | What you can do |
|---|---|
| A Chia configuration names an offline drive | `plan --farm-config CONFIG` reports the skipped path and previews the available drives. Reconnect the original drive and repeat discovery to include it. |
| A drive went offline | Run `xchplot2 fill HEALTHY_DIR` on a remaining member. It uses its existing reservations and waits for the original drive when needed. Use `xchplot2 fill --resume --allow-missing HEALTHY_DIR` to finish available work and exit with status 4 while a drive is missing. |
| A drive is permanently lost | `xchplot2 retire HEALTHY_DIR --destination LOST_DIR` detaches it from the job. Its outstanding reservations stay bound to the original drive until it returns. For new work beyond the healthy drives’ remaining reservations, start a separate `fill` in an empty directory. |
| A completed group is missing from an online drive | Run `xchplot2 fill DIR` to rebuild it. To restore your own copy, use `xchplot2 pause DIR --destination DIR --policy-only`, restore the original file, then run `xchplot2 resume DIR --destination DIR`. Other active drives can keep plotting. |
| You restored a replacement from backup during a replot | Put one intact copy on its reviewed destination and repeat the same `fill` command. For new reviews, it checks the saved SHA-256 and waits for the harvester and farmer to recognize the copy before retiring another source. |
| A saved group is damaged | `xchplot2 status DIR --inspect` names the affected file. Stop the writer and preserve it outside the plot directory. Restore a good copy or run `xchplot2 fill DIR` to rebuild the missing group. |
| Another file occupies the exact publication path | `fill` preserves both files and reports the occupied path. Move the existing file to a safe location, then repeat `fill` to publish the completed group. Other plots can share the destination. |
| Space or RAM is tight | `xchplot2 plan DIR` shows what fits. Check the free space on the named drive, the `--leave-free` reserve and any `--capacity-bytes` limit. For a local CPU memory limit the preview reports the minimum required. |
| A scratch drive disappeared | Automatic construction can use the destination for fresh work. Reconnect the original scratch drive if a checkpoint still needs its data. |
| A worker is unavailable | Open Workers in the TUI or run `xchplot2 status DIR --live`. An automatic fill can use local resources when they fit. On a worker, run `xchplot2 compute join` to offer compute again. |

For unattended retries on removable drives, use `xchplot2 fill --resume` with an existing member directory or the saved manifest. If every copy of the saved job is offline, reconnect a member or restore its job records. You can start a separate job in another empty directory with your farmer public key and pool address. [Drive recovery and controls](REFERENCE.md#revising-a-running-fill)

### Shared compute

| Command | Purpose and guide |
|---|---|
| [xchplot2 compute](REFERENCE.md#shared-compute) | Set up sharing, offer capacity, or run a dedicated broker |

On the worker, `xchplot2 compute discover` lists nearby pools.
Use `xchplot2 compute join --pool ID` to choose one explicitly or
`xchplot2 compute join --tui` to choose a pool and watch the work this
machine accepts and sends. A foreground `compute join` also opens its
dashboard when you press **Enter on an empty line**. Press `q` to hide it while
lending continues. To watch from a second terminal on
that machine, run `xchplot2 compute status --tui`. Add `--background` to `compute join`
to keep lending at future logins, or `--lend-when idle` to wait for low CPU
and GPU activity. `xchplot2 compute leave` finishes accepted work and stops lending.

On the plotting host, press `3` in `fill --tui` for **Workers**. Each pool
shows how many members it delivered to this fill and its recent seconds per
member. **Operations** shows how quickly completed members reach disk.
Select a pool and press `a` for the command to run on a lending machine.
Press `m` to switch between a foreground worker and one that starts at login.
Run `xchplot2 compute create` on the plotting host if you want a persistent
broker that remains available between jobs. To watch a broker in your saved
pool, run `xchplot2 compute status --broker auto --tui`. Its **Overview** shows
the delivery pace, registered workers, reserved slots and queue. **Workers**
and **Tasks** show who can accept work and why a task is waiting. Press `a`
for worker setup. You can also supply a broker address in place of `auto`.
Change the broker's enrollment policy with `xchplot2 compute configure
--broker-policy approve` or press `a`, then `p`, in a foreground fill that
controls that broker.
The worker can set its own minimum with `--join-policy`. The stricter setting
applies. See [enrolling workers](REFERENCE.md#enrolling-workers).

A single `fill` can use the local machine and workers from several pools at
once. In the running fill, press **`b` Find pools** to see saved pools and
those advertising on the LAN. Highlight a pool and press **`s`** to use it.
The same key stops assigning new work to a selected pool. The plotting machine
remembers your choices. A local fill can attach its first pool at a recoverable
boundary when its memory budget permits. From another terminal on the plotting
machine, use `xchplot2 compute plotting add-pool --broker HOST:PORT` for a
broker you know by address, or `xchplot2 compute plotting remove-pool ID` to
stop using a pool.

For one group, one drive or a whole farm, the scheduler aims to finish the
last requested file as soon as possible. It uses observed generation,
transfer, encoding and storage times to assign work, and adjusts those
assignments as workers join, leave or change how much work they can take.
GPU workers update the plot sizes they can produce as other applications
take or release video memory. A worker on a slow link can shorten
a large fill even when a small job would finish before its first member
arrived. Operations and the final summary show elapsed seconds per newly
published member. A resumed job counts inherited members separately.

For a temporary worker, `xchplot2 compute join worker.invite` runs
in the foreground. For broker discovery, direct addresses and firewall ports,
see the [network guide](REFERENCE.md#networks-and-dedicated-brokers).

### Plotting jobs

| Command | Purpose and guide |
|---|---|
| [xchplot2 plot](REFERENCE.md#plotting-and-recovery) | Create plots from farmer and pool keys |
| [xchplot2 batch](REFERENCE.md#batch-manifests) | Run or resume a saved plot manifest |
| [xchplot2 grow](REFERENCE.md#growing-an-existing-group) | Extend or recover an existing group file |

To make ten individual k28 files in a directory, run

```bash
xchplot2 plot -k 28 -n 10 -f FARMER_KEY -c POOL_ADDRESS -o /mnt/plots
```

Ordinary `plot` without shared compute uses one GPU by default.
On a multi-GPU machine, run `xchplot2 devices` and use the selector beside the
model you want, such as `--devices gpu0`. System monitors can number GPUs differently.
To keep using the same card across restarts, copy its PCI address from
`xchplot2 devices -v`, for example `--devices pci:0000:01:00.0`.
Use `--devices gpu` for all eligible GPUs or `--devices all` to include CPU workers.
Add `--group-members N` to put several members in each file. Combined files
use the CNI group name, which includes the collection and member count.
You can omit `-t`. Automatic construction can keep the members in RAM and write
the finished group directly to the output drive. It can also use an eligible
output drive for scratch. The startup summary and the TUI’s Resources view
show the producer, the admitted batch size, the assembly method and any
scratch directories. [Construction and scratch options](REFERENCE.md#construction-and-recovery)
Keep the generated `xchplot2-job-*.tsv` manifest private. It contains plot
keys and lets you [resume an interrupted job](REFERENCE.md#plotting-and-recovery).

### Checks and performance

| Command | Purpose and guide |
|---|---|
| [xchplot2 devices](REFERENCE.md#devices-and-cpu-workers) | List GPUs and CPU NUMA nodes |
| [xchplot2 bench](REFERENCE.md#benchmarking) | Measure throughput and estimate time to fill storage |
| [xchplot2 verify](REFERENCE.md#verification) | Check an existing plot, including full proofs with `--full` |

Use a completed output path printed by `plot` to sample challenges and
validate full proofs. The [validation guide](CONTRIBUTING.md#building-and-running-tests)
also covers byte-for-byte CPU-reference comparisons.

```bash
xchplot2 verify /mnt/plots/NAME.gplot --full --trials 100
```

Full verification uses eligible GPUs to search for proof candidates and the
CPU to validate each proof. Use `--devices cpu` to run the whole check on the CPU.

### Testing

| Command | Purpose and guide |
|---|---|
| [xchplot2 test](REFERENCE.md#single-test-plot) | Build a test plot from a group ID and memo |
| [xchplot2 parity-check](REFERENCE.md#parity-checks) | Run the built parity and host tests |

### Shell setup

| Command | Purpose and guide |
|---|---|
| [xchplot2 completions](REFERENCE.md#shell-completions) | Generate Bash, zsh, or fish completions |

## Performance

These figures use the pre-1.0 cipher and raw plot format.

Measured September 9, 2026, at k=28, strength=2 on an RTX 4090 with a
Ryzen 9 5950X. Times are mean completion intervals and standard deviations
over ten measured plots after two warmups, including FSE compression,
real writes, and durability barriers. Each non-auto tier was forced.

| Tier (`cuda-only`) | Seconds/plot, mean ± σ | Driver peak, MiB | Host peak RSS, GiB |
|---|---:|---:|---:|
| Auto (pool) | 2.20 ± 0.03 | 13,582 | 7.19 |
| Plain | 2.89 ± 0.05 | 7,372 | 7.21 |
| Compact | 4.59 ± 0.05 | 5,302 | 11.31 |
| Minimal | 19.53 ± 0.23 | 3,926 | 13.30 |
| Tiny | 32.65 ± 0.29 | 1,116 | 14.36 |

Native CUDA has no Pinned tier. Auto used D2H/Xs overlap; all runs used a
512 MiB VRAM margin. Driver peaks can include desktop activity and are not
minimum capacity requirements.

The [benchmarks](BENCHMARKS.md) include configurations, variability, memory
use, and SYCL comparisons. Multi-GPU throughput also depends on shared PCIe
bandwidth, CPU compression, and storage; these measurements use one GPU.

## Documentation

| Guide | Contents |
|---|---|
| [Installation](INSTALL.md) | Dependencies, containers, Cargo/CMake, Windows and WSL2 |
| [Command reference](REFERENCE.md) | Commands, configuration, device selection, memory limits, plotting controls and troubleshooting |
| [Benchmark results](BENCHMARKS.md) | Dated measurements, methodology, and memory use |
| [Contributing](CONTRIBUTING.md) | Architecture, local tests, CI, and contribution conventions |
| [Compatibility and reference tools](contrib/pos2-reference/README.md) | Upstream compatibility, independent checks, and the experimental reader extension |
| [Security](SECURITY.md) | Private key and manifest handling; vulnerability reporting |

## License

MIT — see [LICENSE](LICENSE) and [NOTICE](NOTICE) for third-party
attributions. Built collaboratively with
[Claude](https://claude.ai/code).
