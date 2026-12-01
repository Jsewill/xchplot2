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
[compatibility notes](contrib/pos2-pr118/README.md).
Only k28 plots are intended for farming; smaller supported sizes are for testing.

Linux and experimental native Windows builds include
[grouped plotting, drive filling and growth](REFERENCE.md#grouped-plotting-and-drive-filling).
Use `plot --group-members N` for several members per file, or `fill DIR...` to
plan and fill drives. `plan DIR...` previews the operation and can optionally
save a layout for later execution. Add `fill --replot` to
[replace eligible old plots](REFERENCE.md#replacing-an-existing-farm), using
configured farm directories and optional exclusions. Use the intended harvester's profile when plotting
on another machine. Repeat `fill DIR` to continue through any member, or add
options to change future work while keeping existing plots and reservations.
`pause`, `drain`, `resume` and `retire` control a job or selected destinations.
Use `fill DIR --tui` to see seconds per newly published member, construction
decisions, hardware activity and worker deliveries. From another terminal,
`xchplot2 status DIR --tui` opens a read-only view. Press `q` to close it.
`--discover-drives DIR` selects supported drives mounted beneath a directory
at any depth. See [drive filling](REFERENCE.md#grouped-plotting-and-drive-filling)
for recovery and policy changes. [Shared compute](REFERENCE.md#shared-compute)
lets enrolled machines contribute CPU/GPU capacity to multiple plotting hosts.
These commands are included in native CUDA source builds and CUDA packages
starting with version 0.15.0.

[Quick start](#quick-start) · [Hardware](#hardware-compatibility) ·
[Build](#build) · [Commands](#use) · [Performance](#performance) ·
[Documentation](#documentation)

## Quick start

For prebuilt release archives, follow [binary installation](INSTALL.md#binary-archives).
To build from source, install the [build dependencies](INSTALL.md#requirements) first.
For containers or Windows, follow [INSTALL.md](INSTALL.md).

```bash
cargo install --git https://github.com/Jsewill/xchplot2 --locked --branch cuda-only
xchplot2 devices

# Replace the key, contract address, and output directory with your values.
xchplot2 plot -k 28 -n 10 \
    -f <farmer-pk-hex> \
    -c <pool-contract-xch1-or-txch1> \
    -o /mnt/plots
```

Each completed output path is printed to stdout. Check one output with:

```bash
xchplot2 verify /mnt/plots/NAME.gplot --full --trials 100
```

`verify --full` samples challenges and validates the resulting full proofs;
it does not check every byte. See [validation](CONTRIBUTING.md#building-and-running-tests)
for CPU-reference comparisons.

## Hardware compatibility

| Resource | Requirement or tested scope |
|---|---|
| NVIDIA | Maxwell or newer. Pre-Turing GPUs require a CUDA 12.x build. RTX 4090 is in the current hardware benchmark set. |
| VRAM | Tiny needs 1,320 MiB free after context creation at k=28, including native CUDA's default 256 MiB buffer. |
| Host RAM | Depends on tier and worker count. Lower VRAM tiers generally use more host RAM; see [memory requirements](REFERENCE.md#memory-requirements). |
| CPU plotting | Opt in with `--devices cpu`, `--devices all`, or `--cpu`; uses xchplot2’s native C++ member generator. |
| OS | Linux is tested. WSL2 uses the Linux build; native Windows remains experimental. macOS is unsupported. |

The [benchmark report](BENCHMARKS.md) records tested hardware and toolchains.
Build checks and GPU hardware checks are described separately in
[CONTRIBUTING.md](CONTRIBUTING.md). Physical low-capacity cards are outside
the latest benchmark set; a software VRAM cap does not certify another card.

## Build

See [INSTALL.md](INSTALL.md) for dependencies, containers, Cargo, CMake,
architecture selection, and Windows/WSL2. CMake also builds the parity and
host test binaries.

## Use

See [configuration and argument files](REFERENCE.md#configuration-and-argument-files)
for reusable options. `xchplot2 --help` prints command syntax.

### Storage planning and filling

| Command | Purpose and guide |
|---|---|
| [xchplot2 plan](REFERENCE.md#grouped-plotting-and-drive-filling) | Preview a farming layout; optionally save it for execution |
| [xchplot2 fill](REFERENCE.md#grouped-plotting-and-drive-filling) | Populate destination drives and resume interrupted work |

To replace an existing farm, use the separate
[inventory and migration workflow](REFERENCE.md#replacing-an-existing-farm).
Ordinary `fill` uses free space and does not remove existing plots. `fill --replot`
prepares and saves its migration before removing selected old plots. By default
it may delete old plots early when a replacement needs their space or farming
resources. Use `--replot-delete-ahead off` to keep each old plot until its
replacement is ready, or supply a size such as `200G` to cap early deletion
across the job. Complete farming resource bounds are required.
New reviews use bounded structural checks on replacement groups; optional
`sampled` or `strict` verification adds full proofs. Those later checks cannot
recover old plots already deleted under the allowance.

### Shared compute

| Command | Purpose and guide |
|---|---|
| [xchplot2 compute](REFERENCE.md#shared-compute) | Set up sharing, offer capacity, or run a dedicated broker |

A normal `fill` uses the plotting machine's available CPU, GPU and RAM
automatically. For a shared job, run `xchplot2 compute create` once on the
plotting host to start its broker. The plotter generates members locally
while workers generate other members of the same job.

1. On a worker, run `xchplot2 compute join`. Add `--background` to keep
   lending after closing the terminal and at future logins. Add `--lend-when idle`
   to wait for low CPU and GPU activity before taking new tasks.
2. One eligible pool is selected automatically on first use. If several are
   available, choose with `xchplot2 compute join --tui`, or run
   `xchplot2 compute discover` and pass `--pool ID`.
3. Open **Workers** on the plotting host to see the worker's first validated
   delivery. Run `xchplot2 compute leave` on the worker to finish accepted work
   and stop lending.

Any machine that can reach an open broker can request membership. To require
approval, set `xchplot2 compute configure --broker-policy approve` or press
`a`, then `p`, in the broker's plotting dashboard. A worker can set its own
minimum with `--join-policy`. The stricter setting wins.
[Enrollment policies](REFERENCE.md#shared-compute)

A single `fill` can use the local machine and workers from several pools at
once. On the plotting machine, run `xchplot2 compute plotting add-pool ID`
for each pool. In the live dashboard, press `a`, then `b`, select a pool and
press `s` to change its plotting subscription. A local fill can attach its
first pool at a recoverable boundary when its memory budget permits. Use
`compute plotting remove-pool ID` to stop assigning new work to that pool.

For one group, one drive or a whole farm, the scheduler aims to finish the
last requested file as soon as possible. It uses observed generation,
transfer, encoding and storage times to assign work, and adjusts those
assignments as workers join, leave or change how much work they can take.
GPU workers update the plot sizes they can produce as other applications
take or release video memory. A worker on a slow link can shorten
a large fill even when a small job would finish before its first member
arrived. The Overview and final summary show elapsed seconds per newly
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

See [plotting and recovery](REFERENCE.md#plotting-and-recovery) for saved jobs
and resuming interrupted work.

### Checks and performance

| Command | Purpose and guide |
|---|---|
| [xchplot2 devices](REFERENCE.md#devices-and-cpu-workers) | List GPUs and CPU NUMA nodes |
| [xchplot2 bench](REFERENCE.md#benchmarking) | Measure throughput and estimate time to fill storage |
| [xchplot2 verify](REFERENCE.md#verification) | Check an existing plot, including full proofs with `--full` |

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
| [Compatibility and reference tools](contrib/pos2-pr118/README.md) | Upstream compatibility, independent checks, and the experimental reader extension |
| [Security](SECURITY.md) | Private key and manifest handling; vulnerability reporting |

## License

MIT — see [LICENSE](LICENSE) and [NOTICE](NOTICE) for third-party
attributions. Built collaboratively with
[Claude](https://claude.ai/code).
