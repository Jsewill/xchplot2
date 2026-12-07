# xchplot2 command reference

<a name="xchplot2-reference-main"></a>

Choose a command by what you want to do. Examples below use `DIR` for a plot directory, `FILE` for an existing file, and `ID` for the pool or node identifier printed by xchplot2. Run `xchplot2 COMMAND --help` for syntax or `--help-all` for the full option list of commands that provide it.

| Task | Command | What you need |
|---|---|---|
| Fill free space on mounted drives | [`fill`](guides/fill.md) | A destination, farmer public key and one pool identity for a new job. |
| Replace eligible old plots | [`fill --replot`](guides/replot.md) | Plotting keys and a compatible running farm. Reads configured directories by default. |
| Preview a layout | [`plan`](guides/fill.md#preview-capacity-and-completion-time) | Optional. No keys required. Without a destination it lists candidate volumes. |
| Inspect or continue saved work | [`status`, `fill`, `pause`, `drain`, `resume`, `retire`](guides/manage-a-fill.md) | An available member directory or the saved plan. |
| Add a worker or another pool | [`compute`](guides/compute.md) | A reachable broker. The machine lending compute needs no plotting keys. |
| Plot a fixed number of files | [`plot`, `batch`, `grow`](guides/plot.md) | Public plotting keys for a new job, or an existing manifest or group. |
| Check a completed file | [`verify`](guides/verify-and-bench.md#verify-a-plot) | An existing plot. Add `--full` to validate sampled proofs. |
| Check hardware or performance | [`devices`](guides/hardware.md), [`bench`](guides/verify-and-bench.md#benchmark-a-device) | No keys. `-o DIR` selects the benchmark destination. |

[Open the dashboard](guides/dashboard.md) · [Recover a drive, worker or interrupted job](guides/troubleshooting.md) · [Installation](INSTALL.md)

## Plotting and recovery

Create a `.gplot` with `plot`. To resume a saved job, pass its private manifest to `batch --resume`. [Plot files and resume jobs](guides/plot.md#create-and-resume-a-plot)

### Batch manifests

Use `batch` to execute or resume a job with recorded plot identities and output paths. [Plot files and resume jobs](guides/plot.md#batch-manifests)

## Grouped plotting and drive filling

Run `fill` with a directory and your plotting keys to fill its eligible drives. It plans the job automatically. [Fill drives](guides/fill.md#group-construction-on-your-filesystem)

### Choosing destinations

A parent directory selects its eligible mounted drives. Use `--discover-drives DIR` to require mounted volumes, or `--directory-only` to target the directory itself. [Fill drives](guides/fill.md#select-destinations)

### Revising a running fill

Use a member directory to inspect, pause or change a job. A revised limit applies to future work. [Manage a saved fill](guides/manage-a-fill.md#change-a-saved-plan)

### Growing an existing group

Use `grow` to add members to an existing ordinary group or recover interrupted growth. [Plot files and resume jobs](guides/plot.md#growing-an-existing-group)

### Construction and recovery

Automatic construction picks a layout that fits available RAM and storage. Offer another scratch directory with `--temp-dir DIR`. [Choose RAM and scratch for assembly](guides/construction.md#select-a-construction-method)

### Farming layout

Use the intended harvester’s lookup costs to size files. Set `--collection N` for consecutive file numbers starting at N on each drive. [Choose group sizes and collections](guides/farm-layout.md#size-groups-for-your-harvester)

### Replacing an existing farm

Run `fill --replot` on the harvester. On a full drive the default can delete old plots before their replacement is ready. [Replot a full PoS1 farm](guides/replot.md#start-a-replot)

## Shared compute

An ordinary `fill` can start its own pool. Run `compute join` on another machine to lend compute to it. [Join and manage a compute pool](guides/compute.md#start-the-pool-and-join-a-worker)

### Generation and delivery

Follow generation, transfer, and publication to see when a worker shortens a fill. [Understand work assignment](guides/scheduling.md#trace-the-time-to-publication)

#### How a fill uses additional GPUs

Compare delivered members and seconds per newly published member in the dashboard. [Understand work assignment](guides/scheduling.md#read-gpu-scheduling-decisions)

### Enrolling workers

Use `compute discover` to list pools. Use `compute join --pool ID` to select one. [Join and manage a compute pool](guides/compute.md#select-pools-and-set-enrollment-policies)

### Background workers and brokers

Use `compute join --background` to lend across logins. `compute leave` ends lending after accepted work finishes. [Join and manage a compute pool](guides/compute.md#run-at-login)

### Networks and dedicated brokers

Use `compute join --broker HOST:PORT` when a worker cannot discover the pool. The plotting host also needs a route to the worker. [Connect workers across a network](guides/compute-network.md#discover-a-broker-or-connect-by-address)

### Overrides and interruption

Use `--compute off` for local plotting or `--compute-local off` to generate members on pool workers. [Understand work assignment](guides/scheduling.md#tune-worker-and-transfer-limits)

### Membership renewal and revocation

Renew an enrolled machine’s credentials or revoke a machine that should lose access to the pool. [Join and manage a compute pool](guides/compute.md#renew-or-revoke-a-membership)

## Configuration and argument files

Use `--config FILE` for reusable options. A missing optional default config uses built-in defaults. An unreadable or invalid supplied config stops the command. [Configure the CLI](guides/configuration.md#choose-a-configuration-file)

### Argument files

Pass `@FILE` to insert whitespace-separated arguments. Use `--paths-from` for destination names that include spaces. [Configure the CLI](guides/configuration.md#argument-files)

## Plot indices and collections

All members in a single group share a collection. In `plot`, `--collection N` selects it for every output in the command. [Plot files and resume jobs](guides/plot.md#plot-indices-and-collections)

## Devices and CPU workers

Use `devices -v` to match an xchplot2 selector to a GPU model or PCI address. [Select devices and fit a job in memory](guides/hardware.md#identify-your-device)

### CPU worker count and NUMA

Use `--devices cpu` for CPU plotting. `--cpu-workers` controls parallel plot workers per selected NUMA node. [Select devices and fit a job in memory](guides/hardware.md#cpu-worker-count-and-numa)

### Batch completion and worker rates

Use `--verbose` to see per-worker completion intervals, batch sizes and delivery rates. [Select devices and fit a job in memory](guides/hardware.md#batch-completion-and-worker-rates)

### Per-GPU streaming tier

Leave the tier on automatic or select one for an individual GPU. [Select devices and fit a job in memory](guides/hardware.md#per-gpu-streaming-tier)

### Single-plot multi-GPU strategies

Choose how multiple GPUs cooperate on one plot and check the supported strategies for this build. [Select devices and fit a job in memory](guides/hardware.md#single-plot-multi-gpu-strategies)

## Benchmarking

Use `bench` to measure synthetic plots with a chosen device and destination. It requires no farming keys. [Verify plots and measure performance](guides/verify-and-bench.md#benchmark-a-device)

## Memory requirements

Compare the free VRAM, driver headroom and host RAM required by each tier. [Select devices and fit a job in memory](guides/hardware.md#memory-requirements)

## Host RAM and disk-offload

Set a host memory budget and provide scratch storage when a tier needs more memory than is available. [Select devices and fit a job in memory](guides/hardware.md#use-host-ram-and-disk-spill)

## Lower-level subcommands

Sample full proofs from a plot, measure a device or run the developer parity checks. [Verify plots and measure performance](guides/verify-and-bench.md)

### Single test plot

Use `test` to generate a raw plot from a known group ID and memo. [Verify plots and measure performance](guides/verify-and-bench.md#single-test-plot)

### Verification

Use `verify FILE --full` to reconstruct and validate sampled proofs. `--verbose` shows which devices searched for candidates. [Verify plots and measure performance](guides/verify-and-bench.md#verify-a-plot)

### Parity checks

Use `parity-check` with the test binaries from a development build. [Verify plots and measure performance](guides/verify-and-bench.md#parity-checks)

### Shell completions

Generate the completion script for Bash, zsh, or fish. [Configure the CLI](guides/configuration.md#shell-completions)

## Troubleshooting

Start with the symptom, check the job or device, then follow the recovery action. [Recover from common problems](guides/troubleshooting.md)

## Plotting controls

Set run-specific limits as flags and recurring limits in the matching config section. [Configure the CLI](guides/configuration.md#plotting-controls)

### Environment variables

Find the standard environment settings for account directories, Chia and runtime loading. [Configure the CLI](guides/configuration.md#environment-variables)
