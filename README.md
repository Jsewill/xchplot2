# xchplot2

Fill drives with Chia v2 plots, replace an existing PoS1 farm, and share plotting work across machines. xchplot2 writes ordinary k28 `.gplot` files that can contain one or many plot group members.

The `main` build supports CPU, NVIDIA, AMD and Intel devices through SYCL/AdaptiveCpp. [Native CUDA for NVIDIA](https://github.com/Jsewill/xchplot2/tree/cuda-only)

## Quick start

[Install xchplot2](INSTALL.md#binary-archives) on the machine with the drives and on any worker. Replace `FARMER_KEY` with the farmer public key from `chia keys show` and `POOL_ADDRESS` with the Plot NFT contract address from `chia plotnft show`. For an OG pool, use `-p POOL_KEY` in place of `-c POOL_ADDRESS`. Only the plotting machine needs these public values. [Find your plotting keys](https://docs.chia.net/reference-client/plotting/plotting-how-to/)

### Replot a full PoS1 farm

On the harvester, run the following to replace eligible old plots in Chia’s configured directories. **On a full drive, the default can delete old plots before their replacements are ready.** Add `--replot-delete-ahead off` to keep each old plot until its replacement is ready. That choice requires enough free space to start.

```bash
xchplot2 fill --replot -f FARMER_KEY -c POOL_ADDRESS
```

`fill` plans automatically. To preview the selected drives and early-deletion allowance first, run `xchplot2 plan --replot` without keys. To restrict which directories can supply old plots, add `--replot-source-root DIR` to the preview and the fill.

xchplot2 finds `chia` on `PATH` or in the usual installation locations. It uses `CHIA_ROOT` or the default `.chia/mainnet` under your home directory. Supply `--chia-executable FILE` or `--chia-root DIR` only for a different installation or data directory. Execution requires a synced full node on a network with active PoS2, a connected farmer, a compatible harvester and a running solver. [Replot and recover a full farm](guides/replot.md)

### Fill drives with one remote worker

**On the machine with the drives**, use the directory containing your mounted plot drives. An ordinary `fill` uses free space and keeps existing plots. It plots locally and, on a fresh setup with enough RAM, starts a broker and advertises the compute pool on the LAN. By default, reachable machines can join. If you want to approve workers, run `xchplot2 compute create --no-start --broker-policy approve` before starting the fill.

```bash
xchplot2 fill /mnt/farm -f FARMER_KEY -c POOL_ADDRESS --tui
```

**On the worker**, run the following while the fill is running. It joins the only eligible pool or offers a choice. Leave the command running while you want to lend compute. Ctrl-C stops the worker.

```bash
xchplot2 compute join
```

Press **3** in the plotting machine’s dashboard to see which workers have delivered members. `--tui` is optional. Press **Enter** on an empty line to open or reopen the dashboard during a foreground fill. If discovery misses the broker, use `compute join --broker HOST:PORT` with the address shown on the plotting machine. [Network and firewall checks](guides/compute-network.md)

Add `--compute off` to a fill for local-only plotting. For a **replot** with a remote worker, run `compute create` on the plotting machine and `compute join` on the worker **before reviewing or starting** the migration. [Pool setup and limits](guides/compute.md)

If this machine also farms the drives, open **Farm** to see recent lookup times. With a compatible local PoS2 harvester, `fill` can predict which drives have plots eligible for the next lookup. It briefly yields those drives to farming while other drives can keep plotting. [Monitor the farm while plotting](guides/dashboard.md#monitor-the-farm-while-plotting)

### Preview the drives or resume later

`xchplot2 plan /mnt/farm` shows the selected drives. On a new fill a parent with eligible mounted drives selects them automatically. Use `--discover-drives /mnt/farm` to require mounted drives at any depth, or `--directory-only` to use the parent itself. [Destination selection](guides/fill.md#select-destinations)

For a first try without keys or writes to your farm, [preview a layout in an empty directory](guides/first-plan.md).

The planner sizes groups for the drive and harvester. On 0.15.1 a new `fill --collection 1 --max-groups 50` numbers up to 50 files `m001` through `m050` **on each drive** when you use one directory per drive. All members in a file share its collection. Saved 0.15.0 jobs keep their recorded numbering. [How members, files and collections fit together](guides/plot-groups.md) · [Choose a group size and starting collection](guides/farm-layout.md)

### Continue a stopped or interrupted fill

Use a directory that belongs to the saved job. `status` shows missing or completed work. `fill` resumes using the saved keys.

```bash
xchplot2 status /mnt/farm/disk1 --inspect
xchplot2 fill /mnt/farm/disk1
```

Keep the job’s `.xchplot2` records and its private account state. If a drive is offline or a completed plot has been moved, start with the [recovery guide](guides/troubleshooting.md#drives-files-and-space).

## Hardware compatibility

| Resource | Support and requirements |
|---|---|
| NVIDIA | Maxwell or newer via CUDA/CUB. Pre-Turing GPUs require a CUDA 12.x build. |
| AMD | AdaptiveCpp HIP with a compatible ROCm runtime and driver. RDNA1 needs the [target-selection guidance](INSTALL.md#amd-target-selection). |
| Intel | AdaptiveCpp Level Zero; see the [required settings and limitations](guides/troubleshooting.md#troubleshoot-a-gpu). Use CPU plotting on integrated Intel GPUs for production. |
| VRAM | At k28 and the default strength of 2, Tiny requires at least 1,228 MiB free after context creation, including the default 128 MiB buffer. Higher strengths and backend sort scratch can raise this floor. |
| Host RAM | Depends on tier and worker count. Lower VRAM tiers generally use more host RAM; see [memory requirements](guides/hardware.md#memory-requirements). |
| CPU plotting | `fill` can use CPU workers automatically. For ordinary `plot`, select `--devices cpu`, `--devices all` or `--cpu`. |
| OS | Linux, including WSL2 with a supported GPU driver. [Native Windows builds](INSTALL.md#windows) are experimental. [Apple Silicon test kits](guides/development/ci.md#apple-silicon) are available separately from release binaries. |

Only k28 is intended for farming. This build uses the PoS2 1.0 format and pins pos2-chip 1.0.1. Plots and job manifests from 1.0.0 remain compatible. Plots made with the earlier experimental cipher need replotting. Check that your farmer and network support the format. [Compatibility and reference tools](contrib/pos2-reference/README.md)

## Use

| If you want to… | Start here |
|---|---|
| <a name="plotting-jobs"></a>Plot a specific number of files, or resume a manifest | [Plot files and resume jobs](guides/plot.md) |
| <a name="storage-planning-and-filling"></a>Check progress, deliveries or time per published member | [Monitor a live job](guides/dashboard.md) |
| <a name="shared-compute"></a>Add a second pool or limit a worker to idle time | [Join and manage a compute pool](guides/compute.md) |
| <a name="checks-and-performance"></a>Verify a finished file, including one you moved | [Check a finished plot](guides/check-a-plot.md) |
| Choose a GPU, cap memory or offer temporary drives | [Select devices](guides/hardware.md) · [Choose RAM and scratch](guides/construction.md) |
| Change the layout or recover a missing drive | [Manage a saved fill](guides/manage-a-fill.md) |

## Performance

`xchplot2 bench --devices gpu0 -n 10 --warmup 1 -o /mnt/plots` measures ten synthetic plots on one GPU after one warmup. Choose the GPU shown by `xchplot2 devices -v` and a destination on the storage you want to measure. For a real grouped `fill`, **Operations** reports elapsed seconds per newly published member, including assembly and publication. [Measured performance and test conditions](BENCHMARKS.md)

## Build

For most installations use the [binary archive](INSTALL.md#binary-archives). To build this branch, follow the [source build instructions](INSTALL.md#native-install).

## Documentation

<a name="testing"></a>[Developer tests](CONTRIBUTING.md#building-and-running-tests) · <a name="shell-setup"></a>[Shell completions](guides/configuration.md#shell-completions)

[Command reference](REFERENCE.md) · [Installation](INSTALL.md) · [Configure the CLI](guides/configuration.md) · [Troubleshooting](guides/troubleshooting.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## License

MIT — see [LICENSE](LICENSE) and [NOTICE](NOTICE) for third-party
attributions. Built with SI.

## Like this? Send a coin my way!

If you appreciate this, and want to give back, feel free.

xch1d80tfje65xy97fpxg7kl89wugnd6svlv5uag2qays0um5ay5sn0qz8vph8
