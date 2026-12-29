# xchplot2

[![Many machines. One full farm.](site/assets/readme.png)](https://jsewill.github.io/xchplot2/)

Create Chia v2 plots, fill drives and rehearse a PoS1 replot.
A `.gplot` file can hold many plots, called **members**. Use k28 for
farming on testnet11.

> [!WARNING]
> **Keep your mainnet plots.** Chia Network says the current PoS2 format
> works on **testnet11** and will **not be valid on mainnet**. Expect
> changes before testnet12. Using a v2 Plot NFT doesn't change that.
> A successful proof check does not change compatibility.

On Linux and Windows, choose **SYCL** for AMD, Intel, NVIDIA or a mix of GPUs.
**Native CUDA** is the NVIDIA-only GPU option. Both include CPU plotting,
farm planning, replotting and shared compute. On [Apple Silicon](INSTALL.md#apple-silicon),
the experimental **Metal** download supports single-member CPU and GPU plotting.

**[Try it in your browser](https://jsewill.github.io/xchplot2/#try)** · [Illustrated guide](https://jsewill.github.io/xchplot2/guide.html) · [Install](INSTALL.md#binary-archives) · [Docker and Podman](INSTALL.md#run-a-prebuilt-container) · [Upgrade](INSTALL.md#upgrade-an-existing-installation) · [Command reference](REFERENCE.md) · [CPU and GPU benchmarks](BENCHMARKS.md) · [Troubleshooting](guides/troubleshooting.md)

## Quick start

**Prefer a window?** [Linux installers](INSTALL.md#linux-desktop-packages)
for Debian, Ubuntu, Fedora and Arch add xchplot2 to your application menu.
[Open xchplot2](INSTALL.md#open-the-app) and choose
**Try a practice plot** or **Fill my farm**. The [illustrated guide](guides/app.md)
walks through both. You can also [check a job from your phone](guides/app.md#connect-a-phone-or-tablet).

To try xchplot2 without keys, [make a small practice plot](guides/first-plot.md)
or [preview a farm layout](guides/first-plan.md).

The farm commands below run on Linux and Windows. Both binary archives use
`xchplot2`. If you installed native CUDA with a [Linux package](INSTALL.md#linux-desktop-packages),
[Cargo](INSTALL.md#cargo-install) or [CMake](INSTALL.md#build-native-cuda),
use `xchplot2-cuda` in these examples.

**Use a v2 Plot NFT for every PoS2 plot.** To farm on your own, choose
self-pooling on that NFT. PoS2 has no equivalent to PoS1 original (OG) plots.

On the wallet machine, run `chia plotnft inspect -i ID` for the chosen
Wallet ID and check that `pool_wallet_info.current.version` is `2`.
If it is `1`, [select a v2 Plot NFT](guides/plot.md#choose-the-right-plot-nft)
before plotting. The address alone cannot tell xchplot2 the version.

Replace the example paths and the two names below. Use public values only.
Keep your private keys and recovery phrase out of these commands.

| Replace | With | Where to find it |
|---|---|---|
| `FARMER_KEY` | Farmer public key | `chia keys show` |
| `POOL_ADDRESS` | **Pool contract address** for the chosen v2 Plot NFT | `chia plotnft show` |

For ordinary `plot` and `fill` jobs, you can copy these two public values to
a machine without Chia installed. [Replotting](#replot-a-full-pos1-farm) also
needs access to your farming services.

To start small, [make one file](guides/plot.md#create-and-resume-a-plot)
or [limit a fill to one member](guides/fill.md#start-with-one-member).

### Fill drives with one remote worker

**On the machine with the drives**, replace `/mnt/farm` with the parent of
your mounted drives. A new `fill` selects eligible drives beneath it and
leaves the parent alone. **With no child mounts, the folder itself can be
selected.** To require mounted drives, use `--discover-drives /mnt/farm`
in place of the path. [Check the selection](guides/fill.md#select-destinations)
before filling a folder on your system drive.

On a fresh setup with enough RAM, `fill` plots locally and advertises a
compute pool on the LAN. This shares work independently of your Chia pool.
Reachable machines can join by default. On a shared network,
[require approval](guides/compute.md#set-enrollment-policy) first.
For local plotting only, add `--compute off`.

`--no-replot` keeps existing plots and prevents a saved replot from
resuming. To check the selected drives first, replace
`--tui` with `--plan-only`. [Check configured destinations](guides/configuration.md#choose-a-different-destination)
if you use the 0.17.0 archive.

```bash
xchplot2 fill /mnt/farm --no-replot -f FARMER_KEY -c POOL_ADDRESS --tui
```

**On the second machine**, run this while the fill is active. The worker
needs xchplot2 and network access to the plotting machine. It needs no
plotting keys.

```bash
xchplot2 compute join
```

Choose a pool if prompted. The worker remembers its pool. To choose another,
run `xchplot2 compute join --tui`. Leave the command running while you lend.

Press **3** on the plotting machine to see deliveries in **Workers**. Press
**a** there for setup instructions. Press **Ctrl-C** on the worker to stop
lending. [Select a pool or check connectivity](guides/compute.md#start-the-pool-and-join-a-worker)

`--tui` is optional. Press **Enter** on an empty line during an interactive
fill to open the dashboard and **q** to hide it. **Operations** counts
members once their file reaches disk. [Read progress](guides/dashboard.md) · [Monitor farm lookups](guides/dashboard.md#monitor-the-farm-while-plotting)

### Replot a full PoS1 farm

**Use a separate test farm.** Replotting can permanently delete old plots.
Run this on your testnet11 harvester. Your network must have active PoS2,
with a synced full node, connected farmer and running solver. A new replot
includes the harvester's configured plot directories. You can replace
PoS1 OG plots as well as pooled plots. For `-c`, use the
[v2 Plot NFT’s pool contract address](guides/plot.md#choose-the-right-plot-nft) for the replacements.

**Old plots can be deleted before replacements are ready.** To keep each
old plot until its replacement is ready, add `--replot-delete-ahead off`.
That still deletes old plots later and requires room to start. To restrict the job,
[select source directories or set an old-file limit](guides/replot.md#limit-a-replot-by-directory-or-file-count).

```bash
xchplot2 fill --replot -f FARMER_KEY -c POOL_ADDRESS
```

On a trusted LAN, run `xchplot2 compute join` on each extra machine.
A fresh replot with enough RAM starts a pool and checks proof samples from
every replacement group. Use `--compute off` to stay local.
[When workers can join](guides/replot.md#start-a-replot)

xchplot2 looks for `chia` on `PATH` and in common install locations. It uses
`CHIA_ROOT` or `~/.chia/mainnet`. If you use a separate test installation,
select it with `--chia-root DIR`. [Change Chia settings](guides/replot.md#chia-settings-and-defaults) · [Replot and recover a farm](guides/replot.md)

To spread the work over Chia’s PoS1 phase-out, add `--pace transition`.
You can also [set a rate or finish date](guides/fill.md#pace-a-fill).

### Preview the drives or resume later

**`plan` is optional.** `fill` plans automatically. These previews need
no keys. Check the selected drives, estimated member counts and, for a
replot, the early-deletion allowance.

To preview a specific `fill`, add `--plan-only` to that command. The
`plan` examples below use the `[plan]` section of your
[configuration](guides/configuration.md#choose-a-configuration-file).
Its destinations and limits can differ from those in `[fill]`.

| Preview | Command |
|---|---|
| Free space under a parent | `xchplot2 plan /mnt/farm` |
| Only the directory itself | `xchplot2 plan --directory-only /mnt/farm` |
| Replacement of old plots | `xchplot2 plan --replot` |

[Practice reading a plan](guides/first-plan.md) · [Choose drives or pass a path list](guides/fill.md#select-destinations)

### Continue a stopped or interrupted fill

Keep the job's `.xchplot2` records and private account state. Inspect the
job through any available destination.

```bash
xchplot2 status /mnt/farm/disk1 --inspect
```

| What you see | What to do |
|---|---|
| Job interrupted, drives and files present | `xchplot2 fill /mnt/farm/disk1` continues the whole job with its saved keys. |
| Paused or drained | [Resume the job or destination you paused](guides/manage-a-fill.md#pause-drain-or-resume-work). |
| Missing drive or file | [Check recovery options](guides/troubleshooting.md#drives-files-and-space) before changing the job. |
| Check this machine | Run [`xchplot2 doctor /mnt/farm`](guides/troubleshooting.md#check-this-machine) on the plotting machine. |
| Check finished files | [`xchplot2 verify /mnt/farm --recursive`](guides/check-a-plot.md#check-a-directory) samples the `.gplot` files under that path. |

## Hardware compatibility

| Resource | Support and requirements |
|---|---|
| NVIDIA | Maxwell or newer via CUDA/CUB. Pre-Turing GPUs require a CUDA 12.x build. |
| AMD | AdaptiveCpp HIP with a compatible ROCm runtime and driver. RDNA1 needs the [target-selection guidance](INSTALL.md#amd-target-selection). |
| Intel | AdaptiveCpp Level Zero; see the [required settings and limitations](guides/troubleshooting.md#troubleshoot-a-gpu). Use CPU plotting on integrated Intel GPUs for production. |
| VRAM | At k28 strength 2, packed Tiny needs 588 MiB free on SYCL with AMD or NVIDIA, 595 MiB on discrete Intel with Level Zero, or 716 MiB on native CUDA. These minimums include the default buffer after context creation. Check [your backend and host RAM](guides/hardware.md#memory-requirements). |
| Host RAM | Depends on tier and worker count. Lower VRAM tiers generally use more host RAM; see [memory requirements](guides/hardware.md#memory-requirements). |
| CPU plotting | `fill` can use CPU workers automatically. For ordinary `plot`, select `--devices cpu`, `--devices all` or `--cpu`. |
| OS | Linux, including WSL2 with a supported GPU driver. [Windows](INSTALL.md#windows) and [Apple Silicon on macOS 26 or later](INSTALL.md#apple-silicon) are experimental. |

This build uses the PoS2 1.0 format and pins pos2-chip 1.0.1. Plots and job manifests from 1.0.0 remain compatible. Plots made with the earlier experimental cipher need replotting. Check that your farmer and network support the format. [Compatibility and reference tools](contrib/pos2-reference/README.md)

## Use

| Goal | Guide |
|---|---|
| Use the desktop app or check a farm from another device | [Open xchplot2 and fill a test drive](guides/app.md) |
| <a name="plotting-jobs"></a>Make one file or resume a batch | [Plot a fixed number of files](guides/plot.md) |
| <a name="storage-planning-and-filling"></a>Fill one directory or several drives | [Choose destinations and limits](guides/fill.md) · [Size groups for your harvester](guides/farm-layout.md) |
| Number files `m001` through `m050` on each drive | [Set a starting collection](guides/farm-layout.md#start-a-collection-sequence-on-each-drive) · [How members and collections work](guides/plot-groups.md) |
| Make a few files at a time for the same HDD | [Reuse a named collection set](guides/plot.md#coordinate-separate-plot-runs) |
| Give HDDs longer quiet periods or shorten peak lookups | [Choose a farming policy](guides/farm-layout.md#choose-a-farming-policy) |
| Add storage, pause work or recover a drive | [Manage a saved fill](guides/manage-a-fill.md) |
| Check a running fill from a phone | [Connect the xchplot2 Android app](guides/app.md#connect-a-phone-or-tablet) or [watch over SSH](guides/dashboard.md#check-a-fill-from-a-phone) |
| Lend a phone’s CPU over Wi-Fi | [Help a running fill](guides/phone.md#help-a-running-fill) with xchplot2 Worker on Android or a browser such as Safari |
| Try the plotter without keys | [Make one practice plot](guides/first-plot.md) in your browser or offline |
| Connect an iPhone or Android device | [Run `xchplot2 phone` and scan the QR code](guides/phone.md) |
| <a name="shared-compute"></a>Use multiple pools or lend only when idle | [Manage compute](guides/compute.md) · [Network and firewall checks](guides/compute-network.md) |
| Buy or sell plotting time | [Try Switchboard](guides/paid-compute.md#try-switchboard) or [simulate a paid order](guides/paid-compute.md) (Testnet11 only) |
| Fit plotting around other work | [GPU and CPU limits](guides/hardware.md) · [RAM and temporary drives](guides/construction.md) |
| <a name="checks-and-performance"></a>Validate proofs in a finished file | [Check a plot](guides/check-a-plot.md) |

## Performance

For a real `fill`, use **seconds per newly published member** in
**Operations**. It includes assembly and writing. To compare devices on the
same storage, [benchmark ten synthetic plots](guides/verify-and-bench.md#benchmark-a-device).
[Measured performance and test conditions](BENCHMARKS.md)

## Build

[Download a binary archive](INSTALL.md#binary-archives) or
build from one checkout with [Cargo on Linux](INSTALL.md#cargo-install) or
[CMake](INSTALL.md#cmake). Install either command or both side by side.

| Linux build | Build only | Install |
|---|---|---|
| SYCL · `xchplot2` | `cargo build --release --locked` | `cargo install --path . --locked` |
| Native CUDA · `xchplot2-cuda` | `cargo build --release --locked -p xchplot2-cuda` | `cargo install --path backends/cuda --locked` |

## Documentation

<a name="testing"></a>[Developer tests](CONTRIBUTING.md#building-and-running-tests) · <a name="shell-setup"></a>[Shell completions](guides/configuration.md#shell-completions)

[Command reference](REFERENCE.md) · [Installation](INSTALL.md) · [Configure the CLI](guides/configuration.md) · [Troubleshooting](guides/troubleshooting.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## License

MIT — see [LICENSE](LICENSE) and [NOTICE](NOTICE) for third-party
attributions. Built with SI.

## Like this? Send a coin my way!

If you appreciate this, and want to give back, feel free.

xch1d80tfje65xy97fpxg7kl89wugnd6svlv5uag2qays0um5ay5sn0qz8vph8
