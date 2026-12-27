# Configure the CLI

Save recurring plot, farm and compute options in a configuration file. Pass an option on the command line to override the saved value for one run.

## Choose a configuration file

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

Save configuration and argument files as UTF-8. A leading byte order mark
is optional.

Use long option names without `--`. Keys before the first section apply
to every command. Entries in `[defaults]` override those keys. A command
section such as `[plot]`, `[fill]`, or `[bench]` overrides the defaults.
Use `[compute]` for shared compute options, `[compute.join]` or
`[compute.broker]` for a specific compute command, and
`[compute.plotting.add-pool]` or `[compute.plotting.remove-pool]` for a
plotting action. A shared section only supplies settings that the command
accepts. For example, `k` in `[defaults]` has no effect on `devices`, and
`lend-when` in `[compute]` has no effect on `compute status`.
Explicit command-line options take precedence. xchplot2 checks
section names, option names, and option values throughout the file before
starting a job. It checks paths, available resources, and options that depend
on one another when it runs the selected command.

For example, `--quiet` overrides saved verbose output, `-c ADDRESS` replaces
a saved pool key or puzzle hash, and `--compute off` skips saved broker
connections for this run. If your config also sets `compute-local = "off"`,
use `--compute off --compute-local on` to run locally just this once.
Choose one pool identity on the command line.
For a new farm job, pass `--temp-dir DIR` once per scratch drive to replace
the configured scratch locations.

For a dedicated drive, `collection-set = "bay7"` in `[plot]` reuses the
[same group ID](plot.md#coordinate-separate-plot-runs) on every run.
If you plot for several drives, pass `--collection-set NAME` per run so
each drive has its own set.

Farm inspection and control commands apply the defaults their mode accepts.
For example, `plan --metadata-only` and `plan --assess-jobs` read the saved
harvester profile even when `[plan]` sets `harvester` for new plans.

### Choose a different destination

**On the 0.17.0 archive**, a command-line path can add to configured
destinations. Remove unwanted path lists and drive searches from the
configuration you use for the job. Preview the same command with
`fill --plan-only` and check the selected drives.

In the current source build, an explicit directory, drive search, path list or saved job replaces the
configured selection. For example, if `[fill]` sets `paths-from = "farm.txt"`,
`xchplot2 fill --plan-only /disk-a/plots` previews just the selection under
`/disk-a/plots`. To include both, pass `--paths-from farm.txt` on that command
too. Within the file, the most specific section that selects destinations
wins. A saved job still includes all its recorded drives.

For controls such as `pause`, the first `--destination` replaces configured
drive choices. Repeat it to select several drives. The same rule applies to
`--replot-source-root`. A fresh replot includes the
[harvester inventory](replot.md#choose-which-drives-can-supply-old-plots)
even when you name a destination.

`exclude-destination` stays in effect when you name a drive or use
`--from-plan`. Both `resume` and `retire` can restart an idle job, so they
also honor exclusions in `[fill]`. If a saved job needs a protected location, check the path
in the message and [review the exclusions](replot.md#choose-which-drives-can-supply-old-plots)
before continuing.

To preview by default, set `plan-only = true` in `[fill]`. Review the
selected drives before running the printed **Next** command. It includes
`--no-plan-only` to start plotting. If you type `fill --from-plan FILE`
yourself, the preview default still applies.

### Work on an existing job

In the current source build, you can leave your defaults for new jobs in
place. A saved plan supplies its own action. Use `fill --resume DIR` to
require a saved job, even if your usual command starts a new replot.
To restore missing groups without adding more, run `fill --repair-only DIR`
on an ordinary fill. Repairs and drive changes skip automatic farm discovery
and a configured `replot = true`. Opening a plan or running a repair also
skips the configured `save-plan` path.

Saved migrations still have to meet your source limits, exclusions,
confirmation and proof settings. In `[fill]`, either
`replot-delete-ahead = "off"` or `replot-objective = "continuity"`
stops a job that permits early deletion. This applies to `resume` too.
Inspect the job with `xchplot2 status DIR` or
`xchplot2 status --from-plan FILE` before [resuming a replot](replot.md#resume-a-replot).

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

Save the example as `plotter.toml`. Each command reads its own section.
Choose the task you want to run.

| Goal | Command |
|---|---|
| Size the benchmark queue for three measured plots per worker plus warmup | `xchplot2 bench --config plotter.toml -o /scratch --num 3` |
| Create ten files in `/mnt/plots` using [your plotting keys](../README.md#quick-start) | `xchplot2 plot --config plotter.toml -f FARMER_KEY -c POOL_ADDRESS` |

## Argument files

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
[`--paths-from` or `--paths0-from`](fill.md#read-many-paths-from-a-file-or-stdin).
Pass `--config` directly on the command line, not inside an argument file.

## Shell completions

If you installed both commands with Cargo or CMake, run each command to generate its
own completions. For example, add `source <(xchplot2-cuda completions bash)`
alongside the Bash line below. Use `_xchplot2-cuda` for zsh or
`xchplot2-cuda.fish` for fish.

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

## Plotting controls

For [paid plotting](../REFERENCE.md#paid-compute), pass limits directly to
`market earn`. It accepts `--devices`, `--max-host-ram`, `--max-vram` and
`--temp-dir`. Add `--check` to try the settings without offering work.
`market`, `practice` and `phone` ignore saved plotting settings.

Supply the flags in the table directly or save their long names in the matching command
section of `config.toml`. Sizes accept bytes or binary suffixes such as `512M`
and `4G`. When migrating an old MiB value, include the `M` suffix. For example,
replace `POS2GPU_MAX_VRAM_MB=4096` with `--max-vram 4096M`.

| Option | Effect | Former environment setting |
|---|---|---|
| `--compare` | On `plan`, [compare faster hardware](fill.md#compare-hardware) using earlier fills. Where the planner can estimate HDD idle time, it also shows the effect of increasing strength by one. Off by default. | — |
| `--farming-objective MODE` | [Choose a farming policy](farm-layout.md#choose-a-farming-policy) for new groups. New k28 jobs default to `auto`. Use `idle` for longer quiet periods, `latency` for faster peak lookups or `energy` for less reader work. | — |
| `--farming-standby-seconds N` | Model an HDD standby timer. Defaults to 900 seconds. Use `0` to disable standby estimates. The drive’s power settings stay unchanged. | — |
| `--farming-wake-ms N` | Allow for the wake time remaining when an HDD lookup starts. Defaults to `0` ms, which assumes the drive is ready. A positive delay requires a nonzero standby timer. | — |
| `--replot-objective MODE` | In a new replot, choose `balanced` (default), `continuity`, `fastest` or `efficient`. See [replotting](replot.md). | — |
| `--scratch-write-limit SIZE` | Use `2TiB` for one run or `2TiB/day` for a rolling 24 hours. New jobs default to `unlimited`. [Saved fills remember a daily limit](fill.md#group-construction-on-your-filesystem). | — |
| `--web` | On `status`, [watch in a browser](dashboard.md#watch-in-a-browser) on this machine. Off by default. | — |
| `--web-dir DIR` | Enable the browser view in an existing private folder, such as a mounted share. Defaults to the system temporary folder with `--web`. | — |
| `--recursive` | On `verify`, [check a directory](check-a-plot.md#check-a-directory) and its subdirectories. Off by default. | — |
| `--incremental DIR` | On `verify --recursive`, keep checks and a member inventory in a private directory. Off by default. | — |
| `--idle-only` | On `verify --recursive`, [wait for idle hardware](check-a-plot.md#check-plots-while-the-machine-is-idle). Off by default. | — |
| `--progress`, `--no-progress` | Show or hide progress on standard error during plotting, benchmarks or verification. By default, long checks report progress on a terminal unless quiet. | — |
| `--live` | On `doctor`, [check the harvester and broker](troubleshooting.md#check-this-machine) when configured. Off by default. | — |
| `--max-vram SIZE` | Limit local GPU memory admission. Zero uses measured headroom. | `POS2GPU_MAX_VRAM_MB` |
| `--vram-margin SIZE` | Reserve headroom above the modeled GPU peak. Defaults to 128 MiB for SYCL and 256 MiB for native CUDA. | `POS2GPU_VRAM_MARGIN_MB` |
| `--phase-timing on\|off` | Print stage times. Each completed ordinary plot reports compression, buffered writing, stdio flush, file sync, close and publication including directory durability. Group jobs report controller, I/O and durable publication times. Timing can affect overlap. | `POS2GPU_PHASE_TIMING` |
| `--gpu-trace on\|off` | Trace GPU allocations and kernel diagnostics on the machine running the command. The SYCL build reports each Pool and streaming stage as it starts and checks for device errors at stage boundaries. This can affect timings. | `POS2GPU_STREAMING_STATS`, `POS2GPU_POOL_DEBUG` and kernel debug settings |
| `--check-vram on\|off` | Warn by default when sampled dedicated GPU memory use exceeds the modeled budget. Set to `on` to make the check fatal. | `POS2GPU_ASSERT_VRAM` |
| `--reserve-ram SIZE` | Keep host memory available during single-member CPU and streaming GPU admission. Streaming reserves at least 512 MiB. | `XCHPLOT2_CPU_RESERVE_MB`, `XCHPLOT2_HOST_RESERVE_MB` |
| `--drain-slots N` | Request one to three output slots for a single-member GPU batch. At the default of zero, Pool reuses free slots and grows within its budget. Streaming tiers budget the slots and scratch together. | `XCHPLOT2_DRAIN_SLOTS` |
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

## Environment variables

Standard environment settings still locate user directories, the Chia
configuration and installed toolchains. Driver settings such as
`ACPP_VISIBILITY_MASK` belong to the backend. Cargo builds accept build-time
selectors because `cargo install` does not forward CMake options. Direct CMake
and container builds accept explicit build arguments. See [installation](../INSTALL.md).

[Command reference](../REFERENCE.md)
