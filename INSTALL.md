# Install xchplot2

<a name="installing-xchplot2-main"></a>

> [!WARNING]
> This format works on **testnet11**. Chia Network expects changes before
> testnet12. These plots will not be valid on mainnet. Keep your existing
> mainnet plots and use a separate test farm.

[Download a release](https://github.com/Jsewill/xchplot2/releases) or
[run a prebuilt Linux container](#run-a-prebuilt-container) to start
without a compiler. To build from source, jump to
[Cargo on Linux](#cargo-install), [CMake](#cmake) or [Windows builds](#windows).

## Binary archives

On Linux, a [desktop package](#linux-desktop-packages) adds xchplot2 to your
application menu and puts the command on your PATH. Use the portable archive
for a headless server or an installation without administrator access.

Choose one archive for your operating system and CPU architecture. Download
its matching `.sha256` file into the same directory.

**On an Apple Silicon Mac**, use the [experimental Metal ZIP](#apple-silicon)
for macOS 26 or later. It includes CPU plotting.

**On Linux and Windows**, choose a GPU backend.

- **`-sycl`** supports AMD, Intel and NVIDIA GPUs, including mixed systems.
- **`-cuda`** uses native CUDA for NVIDIA GPUs and has no AdaptiveCpp dependency.

Both include the same farm commands. For CPU plotting, either archive
works if your system meets its [requirements](#gpu-drivers-and-platform-details).
GPU plotting requires a compatible driver. Windows support is experimental.

| System | SYCL file ending | Native CUDA file ending |
|---|---|---|
| Linux x86-64 | `linux-x86_64-sycl.tar.gz` | `linux-x86_64-cuda.tar.gz` |
| Linux ARM64 | `linux-aarch64-sycl.tar.gz` | `linux-aarch64-cuda.tar.gz` |
| Windows x86-64 | `windows-x86_64-sycl.zip` | `windows-x86_64-cuda.zip` |
| Windows ARM64 | `windows-aarch64-sycl.zip` | `windows-aarch64-cuda.zip` |

Both archives contain `bin/xchplot2` (`bin\xchplot2.exe` on Windows).
To keep both, extract them into separate directories and use the full path to
the one you want. [CMake installs](#cmake) use distinct command names.

### Linux desktop packages

On the [release page](https://github.com/Jsewill/xchplot2/releases/latest),
look for `linux-x86_64` on Intel or AMD computers and `linux-aarch64` on
64-bit Arm. Choose **SYCL** for most systems or **CUDA** for NVIDIA.
Download one package for your distribution and the matching `.sha256` file.
If a release only lists `.tar.gz`, [use the archive](#open-the-app).

In your downloads folder, replace `FILE` with the full package filename.
Run `sha256sum --check FILE.sha256` and check that it reports **OK** for that
file. Then use the matching row below.

| Distribution | File ending | Install or upgrade |
|---|---|---|
| Debian or Ubuntu | `.deb` | `sudo apt install ./FILE` |
| Fedora | `.rpm` | `sudo dnf install ./FILE` |
| Arch Linux | `.pkg.tar.zst` | `sudo pacman -U ./FILE` |

Open **xchplot2 (SYCL)** or **xchplot2 (CUDA)** in your application menu.
To try it without a wallet, select **Try a practice plot**. You can install
both builds side by side.

| Build | Terminal | Open the app from a terminal |
|---|---|---|
| SYCL | `xchplot2` | `xchplot2-gui` |
| Native CUDA | `xchplot2-cuda` | `xchplot2-cuda-gui` |

The package manager installs the desktop libraries. GPU plotting still needs
a [compatible driver](#gpu-drivers-and-platform-details). If your system is
too old for a required library, [build from source](#cmake) or use the
[container](#run-a-prebuilt-container) for the CLI.

If the menu still opens a portable copy, check for an older shortcut in
`~/.local/share/applications/`. Move the matching `xchplot2-sycl.desktop`
or `xchplot2-cuda.desktop` out of that folder to use the system entry.

These are downloads from GitHub. To update, [stop active work](#upgrade-an-existing-installation),
then install the new file. To remove a build, use your package manager with
the name `xchplot2` or `xchplot2-cuda`. Plots and saved jobs remain in place.

### Open the app

With a [Linux package](#linux-desktop-packages), launch xchplot2 from your
application menu. With a portable download, extract the whole desktop
archive. Starting with 0.19.0, you can use the app without opening a terminal
or a browser. CLI-only builds and containers keep the command-line interface.

| System | What to open | What the window needs |
|---|---|---|
| Linux | `bin/xchplot2-gui` | WebKitGTK 4.1, e.g. `libwebkit2gtk-4.1-0` on Ubuntu |
| Windows | `bin\xchplot2-gui.exe` | Microsoft Edge WebView2 Runtime |
| Apple Silicon | `xchplot2.app` | macOS 26 or later. See [Apple Silicon](#apple-silicon) for launch restrictions. |

With a Linux archive, choose **Settings → Add or update shortcut** to put xchplot2
in your application menu. The SYCL and CUDA builds get separate entries.
Repeat after moving or replacing the extracted directory.
Each launcher uses the plotter in its own package. Keep the controller,
plotter and runtime from that build together.

[Try the app](guides/app.md) or [start the CLI](#verify-the-download-and-start-the-cli).

### Android

Choose the app for the job. Both require a 64-bit Arm device.
Install either or both. Each has its own pairing and permissions.

| I want to… | Start on the farm computer | Install on the phone |
|---|---|---|
| [Watch a job or request controls](guides/app.md#connect-a-phone-or-tablet) | Open the job, then **My farms → Connect another device → Need the Android app?** | **xchplot2** · Android 7 or later · file ending in `-android-arm64.apk` |
| [Lend CPU time](guides/phone.md#lend-cpu-time-from-android) | **Workers → Add worker → Connect a phone**. Choose **Show QR code → Start phone session** or run `xchplot2 phone`. | **xchplot2 Worker** · Android 11 or later · file ending in `-android-arm64-worker.apk` |

Scan the code with your camera. On the lending page, choose **Need the app?**.
Check the download against the matching `.sha256` on the
[release page](https://github.com/Jsewill/xchplot2/releases). Open the APK.
If Android asks to allow installs from that source, turn that permission off
again afterwards. Return to xchplot2 to pair. Installing alone grants no access.

The farm app uses Android's built-in web engine (WebView 105 or later).
If prompted, update **Android System WebView** or **Chrome** in your app
store and reopen xchplot2. The Worker app runs without WebView.

If Android reports a conflict with a **local test build** of the same app,
it has a different signature. Removing that test build clears its settings
and pairings. You can then install the release and pair again.

### iPhone and iPad

Use Safari to [make a practice plot or lend CPU time](guides/phone.md).
No app is required. For a running fill, scan the code from the Linux or
Windows computer and keep the tab visible while lending.

### Apple Silicon

Download the files ending in `macos-aarch64-metal.zip` and
`macos-aarch64-metal.zip.sha256`. Both CPU and Metal plotting require
**macOS 26 or later** on an Apple Silicon Mac. The
[macOS 15 hardware tester](guides/development/ci.md#apple-silicon) is a
separate diagnostic tool.

In Terminal, open the download directory. If you chose a newer version,
change the filename below. Keep the extracted `bin` and `lib` folders together.

```zsh
archive=xchplot2-0.19.0-macos-aarch64-metal.zip
shasum -a 256 -c "$archive.sha256" && unzip -q "$archive" &&
  cd "${archive%.zip}" && ./bin/xchplot2 --version
```

The binaries have ad hoc signatures and are not notarized by Apple.
If macOS blocks the download, review [Apple's guidance on opening software
from an unknown developer](https://support.apple.com/guide/mac-help/open-a-mac-app-from-an-unknown-developer-mh40616/mac).

List the devices and run a small CPU check without plotting keys.

```zsh
./bin/xchplot2 devices -v
./bin/xchplot2 bench -k 18 -n 3 --devices cpu --cpu-workers 1 -o .
```

To try the first listed Metal GPU, replace `--devices cpu --cpu-workers 1`
with `--devices gpu0`. A k18 check exercises the runtime. It cannot predict
k28 speed or memory requirements.

Use `plot` and `batch` for single-member files and `verify` to check them.
The default and `--group-members 1` both work. Grouped plotting, `plan`,
`fill`, replotting and compute pools require Linux or Windows.

### Verify the download and start the CLI

Check the [driver and system library requirements](#gpu-drivers-and-platform-details) for your platform before running the program.

**Linux.** In the download directory, enter the full filename when prompted. Extraction runs only if the checksum matches.

```bash
read -r -p 'Archive filename: ' archive
sha256sum -c "$archive.sha256" && tar -xzf "$archive"
```

Open a terminal in the extracted directory that contains `bin`. Keep the
archive contents together. To use the commands in these guides in this Bash
session, run the following from that directory.

```bash
export PATH="$PWD/bin:$PATH"
xchplot2 --version
xchplot2 devices -v
```

**Windows.** In PowerShell, enter the downloaded ZIP filename. This checks the published hash before extraction.

```powershell
$archive = Read-Host 'ZIP filename'
$expected = ((Get-Content -LiteralPath "$archive.sha256" -Raw).Trim() -split '\s+')[0]
if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $expected) { throw 'Checksum mismatch' }
Expand-Archive -LiteralPath $archive -DestinationPath .
```

In PowerShell, open the extracted directory that contains `bin`. Keep the
files together. Add `bin` to this session's search path and check the build.

```powershell
$env:Path = "$PWD\bin;$env:Path"
xchplot2 --version
xchplot2 devices -v
```

### Check the installation

Check that the version matches the archive. For CPU plotting, look for
`Host CPU plotter` in `devices -v` and use `--devices cpu` with `bench` or `plot`.
For GPU plotting, find the intended GPU by model or PCI address. Use the
selector shown there even if another program numbers the GPUs differently.
[Troubleshoot a GPU](guides/troubleshooting.md#troubleshoot-a-gpu)

The search path change lasts until you close the terminal. In another
session, repeat it from the extracted directory or run the executable by
its full path.

[Practice without keys](guides/first-plot.md) · [Fill with a remote worker](README.md#fill-drives-with-one-remote-worker) · [Select devices and memory limits](guides/hardware.md)

<a name="upgrade-from-0150"></a>

### Upgrade an existing installation

Check the job's network before resuming. If a replot targets mainnet plots,
leave it stopped. The new plot format warning does not block deletion.

1. Stop a running fill with Ctrl-C and wait for it to exit. Keep the old
   installation and [back up the job records](guides/fill.md#locate-and-back-up-job-records).
2. [Install the new Linux package](#linux-desktop-packages) or
   [extract the new archive](#verify-the-download-and-start-the-cli) in a
   separate directory. Check the version of the command you'll run with
   `--version` before resuming.
3. Run `xchplot2 status /mnt/farm/disk1 --inspect` with one of your actual
   destinations. [Resume the saved job](README.md#continue-a-stopped-or-interrupted-fill)
   if compatible. If a checkpoint requires its original build, use the old
   installation to finish it. If the plot format differs,
   [identify the format the job needs](guides/troubleshooting.md#check-this-machine)
   and use a matching build.

**Upgrading from 0.17.0?** Check these before restarting unattended work.

- **Preview the drives.** An explicit path, drive search or path list now
  [replaces the configured selection](guides/configuration.md#choose-a-different-destination).
  Supply all the paths you want together and check `fill --plan-only`.
  Saved jobs keep their recorded drives. New plans use
  [schema 14](guides/fill.md#locate-and-back-up-job-records). Keep a compatible
  build if you move a job or roll back.
- **Check replot limits.** Resuming a migration now enforces configured
  [early deletion limits](guides/replot.md) and exclusions. Use
  `fill --no-replot` to prevent a saved replot from resuming.
- **Check one-member scripts.** For a new local plot, `--group-members 1`
  alone now uses the single-member writer. Add `--construction auto` if
  you need grouped construction. [Saved manifests](guides/plot.md#resume-from-a-manifest)
  keep their original method.
- **Recheck groups.** An older `OK` could cover only some members. Run
  [`verify FILE --full`](guides/check-a-plot.md) again, especially for
  [GPU batches with different k-sizes or strengths](guides/plot.md#batch-manifests).
  If a sample misses a member, retry with more trials.

**Coming from 0.15.0?** Check scripts that set `--collection`. Since 0.15.1, for new `plan` and `fill` jobs,
`--collection 7` starts each drive at `m007`, then advances to `m008` for
the next file. [Folders on the same drive share the sequence](guides/farm-layout.md#start-a-collection-sequence-on-each-drive).
Saved jobs keep their assignments. The `plot` command still uses `m007`
for every file in this example.

### GPU drivers and platform details

Both builds require AES, SSSE3 and SSE4.1 on x86-64, or ARMv8-A crypto
extensions on ARM64. Windows x86-64 supports Windows 10 22H2, Windows 11
and Server 2022/2025. Windows ARM64 requires Windows 11.

**Native CUDA.** The Linux packages need glibc 2.35 or later,
`GLIBCXX_3.4.30` and the OpenSSL 3 runtime (`libssl3` on Ubuntu 22.04),
even for CPU plotting. ARM64 GPU plotting requires Linux SBSA. For CUDA 12.9.1
we recommend NVIDIA driver 575.57.08 or later on Linux and 576.57 or
later on Windows x86-64. Windows ARM64 uses CUDA 13.4.2 and requires
a compatible ARM64 driver and a Turing or newer GPU.

**SYCL.** Linux requires glibc 2.39 or later on x86-64 and 2.43 or later
on ARM64. On Ubuntu,
install `libstdc++6`, `libnuma1`, and `libelf1t64`; AMD also needs `libdrm2`
and `libdrm-amdgpu1`. The archive includes AdaptiveCpp, LLVM, CUDA and HIP
runtimes, the Level Zero loader, and its SPIR-V translator. NVIDIA, AMD,
and Intel backends are available in the same binary, including on systems
with GPUs from multiple vendors. No development toolkit is needed.

The CUDA runtime is 12.9.1; NVIDIA driver 575.57.08+ is recommended. The HIP
runtime is ROCm 7.1.1 on x86-64; ARM64 uses Ubuntu's HIP 7.1.0 and compiler
libraries 7.1.1. Hardware support follows those runtimes. Intel
uses Level Zero and requires the Intel GPU compute driver. See
[troubleshooting](guides/troubleshooting.md#troubleshoot-a-gpu) for Intel driver settings
and known limitations.

ARM64 includes CUDA (Linux SBSA), HIP, Level Zero, and OpenCL backends.
OpenCL devices must support SPIR-V, Intel USM or fine-grained system SVM,
and 64-bit atomics. Plotting also needs an identifiable adapter with a
supported free-memory counter. Each device needs a driver for the host
architecture. GPU plotting on ARM64 remains experimental. See
[memory requirements](guides/hardware.md#memory-requirements).

The Windows x86-64 ZIP includes NVIDIA, AMD, and Intel backends. The CUDA runtime, HIP compiler libraries and
device bitcode, Intel Level Zero loader and SPIR-V translator, and Microsoft
runtime DLLs are bundled. No CUDA, HIP/ROCm, or oneAPI SDK installation is needed.
Install the normal graphics driver: NVIDIA 576.57+, AMD Adrenalin with the
HIP 6 runtime, or Intel's graphics driver with Level Zero support.
If the destination cannot protect a job
manifest, the application keeps it in the current account's local state.
The Radeon compiler uses the Windows temporary directory even when a plot
fits in RAM. If you change that directory, point both `TMP` and `TEMP` to
an existing folder your plotting account can write to.
Windows GPU plotting remains experimental. See [Windows](#windows) for source
builds and known limitations.

The experimental Windows ARM64 ZIP requires Windows 11 ARM64. It includes
CUDA 13.4.2 (Turing and newer), Level Zero, and OpenCL, with native ARM64
runtime libraries and the same plotting features. Each backend requires a
compatible ARM64 graphics driver. OpenCL has the same SPIR-V, USM/SVM, 64-bit
atomic and live free-memory requirements described above. AMD's Windows HIP SDK does not supply
an ARM64 runtime, so this archive does not include HIP. GPU plotting remains
experimental.

Dependency notices are in `licenses/`.

## Run a prebuilt container

Docker and Podman select the Linux x86-64 or ARM64
[image from GitHub Packages](https://github.com/Jsewill/xchplot2/pkgs/container/xchplot2) automatically.
The image runs `xchplot2` directly. Put the command and flags after the image name.

```bash
docker run --rm ghcr.io/jsewill/xchplot2:latest --version
```

| Choose | Latest stable | Pin to a release |
|---|---|---|
| SYCL for AMD, Intel, NVIDIA or mixed GPUs | `latest` | `0.19.0` |
| Native CUDA for NVIDIA | `cuda` | `0.19.0-cuda` |

Both include the CPU plotter. Pin a version for long jobs so a restart uses
the same release. To preview a layout without a GPU or plotting keys,
replace `/mnt/farm` with an existing test directory. The private home directory
keeps settings, pool membership and recovery records when the container exits.

```bash
state="$HOME/.local/share/xchplot2-container"
mkdir -p -m 700 "$state"
docker run --rm --hostname "$(hostname)" --user "$(id -u):$(id -g)" \
  --mount type=bind,src="$state",dst=/home/ubuntu \
  --mount type=bind,src=/mnt/farm,dst=/farm \
  ghcr.io/jsewill/xchplot2:0.19.0 plan /farm --devices cpu
```

Check the listed destinations before [starting a fill](guides/fill.md).
Keep the same hostname, user and mounts when resuming.

- **Rootless Podman.** Replace `docker run` with `podman run --userns=keep-id`.
- **Dashboard.** Add `-it` before the image name and `--tui` after `fill`.
- **Workers.** For LAN discovery on a trusted Linux network, add
  `--network host` before the image name. For a local-only fill, pass
  `--compute off` after `fill`.
- **Replotting.** The images don't bundle Chia. Check the
  [harvester requirements](guides/replot.md#start-a-replot) before using
  `--replot`. Paths in the harvester configuration must resolve inside the container.

### Check GPU access

Install the [host driver](#gpu-drivers-and-platform-details) first. For NVIDIA,
use the NVIDIA Container Toolkit with Docker or a configured CDI device with Podman.

```bash
docker run --rm --gpus all ghcr.io/jsewill/xchplot2:cuda devices -v
podman run --rm --device nvidia.com/gpu=all ghcr.io/jsewill/xchplot2:cuda devices -v
```

For Intel on x86-64, use the SYCL image with `--device /dev/dri`.
For AMD, pass both `--device /dev/dri` and `--device /dev/kfd`.
Give the container user access to the device groups. With Docker, pass
`--group-add "$(stat -c %g /dev/dri/renderD128)"` for your render node.
Repeat for `/dev/kfd` on AMD if its group differs. With rootless Podman and
crun, use `--group-add keep-groups` if your account already has access.
GPU plotting on ARM64 is experimental.

## Build from source

Clone the repository once. Run the build commands from the checkout.

```bash
git clone https://github.com/Jsewill/xchplot2
cd xchplot2
```

| Installation path | Use it when |
|---|---|
| [CMake](#cmake) | Build either command, or install both in the same directory. |
| [Cargo](#cargo-install) | Build or install either Linux command, or keep both side by side. |
| [Container](#container) | You want the toolchain inside an image and GPU drivers on the host. |
| [Native install](#native-install) | You want the installer to set up a Linux build environment. |
| [Manual dependencies](#manual-dependencies) | You maintain your own compiler and GPU toolkit. |
| [Windows](#windows) | You want to build the native Windows CLI or package it. |

The guides use `xchplot2` for SYCL and both release archives. If you
install native CUDA with a Linux package, Cargo or CMake, use
`xchplot2-cuda` in those examples. Run the installed command with
`--help` to check for
[`practice`](guides/first-plot.md) and [`phone`](guides/phone.md).

## Container

These Compose services build from your checkout. For the published binaries,
use the [prebuilt images](#run-a-prebuilt-container) instead.

For **native CUDA**, run the following on the NVIDIA host. The first command
selects the local GPU architectures. The second lists the devices visible
inside the container.

```bash
scripts/build-container.sh --engine docker --backend cuda
docker compose run --rm native-cuda devices -v
```

The `cuda` service in the examples below is the **SYCL** image for NVIDIA.
Use `native-cuda` in its place to run the native image. Both mount the same
plot directory and keep the same settings.

Before using a plotting example, replace [the public plotting values](README.md#quick-start).
Use the [v2 Plot NFT’s pool contract address](guides/plot.md#choose-the-right-plot-nft) for `POOL_ADDRESS`.

On a fresh host, `scripts/install-container-deps.sh` installs the engine,
GPU discovery tools and driver passthrough. `scripts/build-container.sh`
detects the GPU on the host and passes the target to Compose as build
arguments. The image contains the tools for that target. CPU and Intel
builds need no NVIDIA toolkit or CUDA headers.

```bash
./scripts/install-container-deps.sh    # one-time: engine + GPU passthrough
./scripts/build-container.sh           # auto: nvidia-smi → cuda, rocminfo → rocm
podman compose run --rm cuda plot -k 28 -n 10 -f FARMER_KEY -c POOL_ADDRESS -o /out
```

The build helper checks `nvidia-smi`, `rocminfo` and Intel display controllers
reported by Linux sysfs or `lspci`, in that order. For NVIDIA it includes
every detected capability from `sm_50` upward and selects CUDA 12.9 when a
Maxwell, Pascal or Volta target needs it. For AMD it selects the detected ISA for a
single supported target and uses AdaptiveCpp's generic target for RDNA1
or a mixture of AMD architectures. The Intel image includes the Level Zero
driver. On an x86-64 Linux host, pass the GPU through with `--device /dev/dri`
or use the `intel` Compose service. You don't need the oneAPI SDK.

Use explicit build flags to target another machine. Select Docker with
`--engine docker` or set parallel compilation jobs with `--jobs N`
(default 2).
For existing build scripts, replace `ACPP_GFX` with `--amd-target` and
`CUDA_ARCH` with `--cuda-arch`. Use `--base-devel` and `--base-runtime`
for custom base images.

```bash
./scripts/build-container.sh --gpu nvidia --cuda-arch '61;86'
./scripts/build-container.sh --gpu amd --amd-target gfx1031
./scripts/build-container.sh --gpu intel
./scripts/build-container.sh --gpu cpu
```

For a direct Compose build, the CUDA service defaults to sm_89 and the AMD
service defaults to generic. Use Compose build arguments for an override.

```bash
podman compose build --build-arg CUDA_ARCH=120 cuda
podman compose build --build-arg ACPP_TARGETS=hip:gfx1031 rocm
```

Each image runs the normal CLI as its entrypoint. Pass plotting flags
after the service name. The Compose services share volumes for configuration,
pool memberships and migration recovery state. Each project keeps its own
volumes across runs. To use a host configuration file, mount it and pass
`--config` with its path inside the container. On Linux, a foreground worker
can use host networking for LAN discovery and a named volume for enrollment.

```bash
podman compose run --rm cpu bench --devices cpu --cpu-workers 1 -k 22 -n 1 --keep -o /out
podman run --rm -it --network host --hostname "$(hostname)" -v xchplot2-worker:/root/.config/xchplot2 \
    xchplot2:cpu compute join --offer-backend cpu --lend-when idle
```

To [connect a phone](guides/phone.md) on a trusted LAN from a source-built
Linux image, use the host network for this session. This lets the phone
reach the computer's LAN address and keeps the approval page on localhost.

```bash
podman run --rm -it --network host xchplot2:cpu phone
```

For farm migrations, Compose uses the host's exported `HOSTNAME` or the
Windows `COMPUTERNAME` so a fresh container can resume the job. If your
shell supplies neither, run `export HOSTNAME="$(hostname)"` before using
Compose, or set the service's `hostname` in `compose.override.yaml`.
With a direct `podman run` or `docker run` of a **source-built image**, use `--hostname "$(hostname)"`
from the first run and mount the controller's state at `/root/.local/state/xchplot2`.
Keep the same user, state volume and destination mounts. To resume a job
from a container that used a generated name, use the hostname printed in
the recovery message as the service's `hostname` or the value of `--hostname`.
See [replacing an existing farm](guides/replot.md#start-a-replot).

Plot files land in `./plots/` on the host. The container also bundles
the parity tests (`sycl_sort_parity`, `sycl_g_x_parity`, etc.) under
`/usr/local/bin/` for quick first-port validation on a new GPU:

```bash
podman compose run --rm --entrypoint /usr/local/bin/sycl_sort_parity rocm
```

The first build also compiles AdaptiveCpp against the image's LLVM;
subsequent rebuilds reuse the cached layers. The container uses the host GPU and driver through GPU pass-through:

- **NVIDIA**: requires `nvidia-container-toolkit` on the host. For
  Docker users, also run once after install:
  ```bash
  sudo apt install nvidia-container-toolkit
  sudo nvidia-ctk runtime configure --runtime=docker
  sudo systemctl restart docker
  ```
  Podman 5.x with CDI works without the runtime-configure step.
- **AMD**: `/dev/kfd` + `/dev/dri` device files. The compose `rocm`
  service handles this automatically; for bare `podman/docker run`
  pass `--device /dev/kfd --device /dev/dri --group-add video`.

### AMD container permissions

The ROCm container requires the correct GPU target and access to KFD/DRI.
These notes describe the setup and fallback used on the tested ROCm stack:

1. The build helper reads the target from `rocminfo`. Use
   `--amd-target gfx1031` to build specifically for Navi 22 or
   `--amd-target generic` for a portable image. See
   [AMD target selection](#amd-target-selection).

2. **Permissions for runs.** The compose service relaxes seccomp and adds
   `SYS_ADMIN`. The rootful `--privileged` examples below are a fallback
   for hosts that still fail. Rootless podman's default
   seccomp filter + capability set blocks some of the KFD ioctls
   `libhsa-runtime64` needs during DMA setup. Without them you get
   a segfault deep inside the HSA runtime on the very first
   host→device copy, even though `rocminfo` works fine. Builds don't
   need GPU access and can stay rootless if you prefer.

Build the AMD image and check GPU access with a small test before plotting.

```bash
# Detect the GPU on the host
sudo ./scripts/build-container.sh

# Run a k22 test plot
sudo podman run --rm --privileged \
    --device /dev/kfd --device /dev/dri \
    -v "$PWD/plots:/out" xchplot2:rocm \
    test 22 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef 2 0 0 -G -o /out

# Make k28 plots for a testnet farm
sudo podman run --rm --privileged \
    --device /dev/kfd --device /dev/dri \
    -v "$PWD/plots:/out" xchplot2:rocm \
    plot -k 28 -n 10 -f FARMER_KEY -c POOL_ADDRESS -o /out
```

If `sudo` doesn't carry `/opt/rocm/bin` on your distro and the build
script can't find `rocminfo`, set the target explicitly:

```bash
sudo ./scripts/build-container.sh --gpu amd --amd-target gfx1031
```

Or skip the script entirely:

```bash
sudo podman compose build --build-arg ACPP_TARGETS=hip:gfx1031 rocm
```

For convenience, drop a wrapper at `~/.local/bin/xchplot2-amd`:

```bash
#!/bin/bash
exec sudo podman run --rm --privileged \
    --device /dev/kfd --device /dev/dri \
    -v "$PWD/plots:/out" xchplot2:rocm "$@"
```

Run `xchplot2-amd devices` to confirm that the container sees your Radeon.

## Native install

```bash
./scripts/install-deps.sh        # auto-detects distro + GPU vendor
source "$HOME/.cargo/env"        # if the installer just installed rustup
cargo install --path . --locked
```

Installs the toolchain via the system package manager (Arch, Ubuntu /
Debian, Fedora) plus AdaptiveCpp from source into `/opt/adaptivecpp`.
GPU vendor is auto-detected: `nvidia-smi` / `rocminfo` first,
`/sys/class/drm` PCI IDs as fallback (so fresh installs without driver
tools still work). To build for another machine without a local GPU, pass
`--gpu nvidia`, `--gpu amd`, or `--gpu intel` to select its toolchain.
For a CPU-only build, skip the installer and use the
[manual dependencies](#manual-dependencies).

The Intel setup installs Level Zero and the compute runtime, then enables
AdaptiveCpp's Level Zero backend and SPIR-V translator.
Debian 13 does not package the Intel compute runtime;
use the Intel container or a supported native distro instead.
Pass `--no-acpp` to install only system packages. CMake's FetchContent
fallback then builds and installs AdaptiveCpp to `~/.local` (or
`ACPP_PREFIX`), so its runtime survives Cargo's temporary build directory.
Cargo uses these system dependencies; it does not run
the system package manager itself.

Use `./scripts/install-deps.sh --gpu nvidia` or `--gpu amd` to select that
vendor's toolchain. Automatic setup also includes detected Intel hardware.
Pass `--level-zero on` or `--level-zero off` to the installer to override
its Intel selection. On NVIDIA systems, `--cuda-root DIR` uses an existing
toolkit containing `bin/nvcc` and skips CUDA package installation. On native
Arm64, apt and dnf use NVIDIA's SBSA repository when installing CUDA on a
supported distribution. Fedora ARM64 needs an existing toolkit or a configured
repository that supplies `cuda-toolkit`. Jetson users can supply their JetPack toolkit.
Other build options include
`--acpp-prefix DIR` and `--acpp-ref REF`. Use `--rebuild-acpp` to apply a new
selection to an existing installation. Cargo's automatic AdaptiveCpp build
accepts `WITH_LEVEL_ZERO_BACKEND=ON` or `OFF`. For CMake use
`-DWITH_LEVEL_ZERO_BACKEND=ON` or `OFF`.

Before building AdaptiveCpp, Cargo, CMake and the installer check that the
selected LLVM compiler can compile and link C++20 and OpenMP programs. The
error lists missing dependencies with package names and setup instructions.
Generic builds enable Level Zero when both headers and loader are usable.
If Intel is the only detected GPU, they require Level Zero unless CUDA is
enabled with an explicit cross-build target. `WITH_LEVEL_ZERO_BACKEND=ON`
always requires Level Zero, and `OFF` disables it.

Run `xchplot2 --version` after installation to see the version and source
revision. A `-dirty` suffix identifies a build with modified tracked source;
archives built without Git metadata report `unknown source`.

Intel plotting requires the
[Level Zero event-pool fix](https://github.com/AdaptiveCpp/AdaptiveCpp/commit/7bb430d5e04e497ac6b0e5b56f0f5e46f646b3af)
and [event dependency lifetime correction](ci/release/adaptivecpp-level-zero-event-lifetime.patch).
The project's installer, automatic CMake build, containers, and Windows
toolchain apply both to AdaptiveCpp 25.10.
Existing installations without these corrections need
`./scripts/install-deps.sh --gpu intel --rebuild-acpp` before rebuilding
xchplot2. Manually managed toolchains need both corrections.

If you have multiple CUDA toolkits, run the `export` commands printed by
the installer in your build shell. An explicit `CUDACXX` takes priority.
Set it to the `nvcc` command you want, including any required arguments,
or run `unset CUDACXX` to use the selected toolkit. Both Cargo packages and
fresh CMake builds honor that choice.

On rolling distros, CMake probes nvcc and selects an installed compatible
host compiler if the default is rejected. Explicit `CUDAHOSTCXX`,
`NVCC_CCBIN`, and `CMAKE_CUDA_HOST_COMPILER` settings take precedence.

The [native install CI matrix](guides/development/ci.md#install-ci) exercises
fresh Ubuntu, Debian, Fedora, Arch, and Ubuntu WSL2 installs through
both Cargo and CMake. NVIDIA installs on Ubuntu/Debian and Fedora
use NVIDIA's toolkit repository when needed; WSL uses its toolkit-only
repository. Existing CUDA installations are retained on apt systems.

## Manual dependencies

For a CPU-only build, skip the GPU-specific rows below. After installing
the remaining dependencies, run this command from the checkout.

```bash
ACPP_TARGETS=omp XCHPLOT2_BUILD_CUDA=OFF cargo install --path . --locked
```

| Dep | Notes |
|---|---|
| **AdaptiveCpp 25.10+** | SYCL implementation. CMake auto-fetches and installs it to `~/.local` (or `ACPP_PREFIX`) if `find_package(AdaptiveCpp)` fails — first build adds ~15-30 min. Disable with `-DXCHPLOT2_FETCH_ADAPTIVECPP=OFF` if you want a hard error. |
| **CUDA Toolkit 12+** | NVIDIA only. `nvcc` runs when `XCHPLOT2_BUILD_CUDA=ON`; AMD and Intel builds do not require CUDA headers. The installer uses the current toolkit; pre-Turing GPUs need a compatible CUDA 12.x installation because CUDA 13 dropped their code generation. |
| **ROCm HIP headers, runtime, device libraries** | AMD only: apt `hipcc`, Fedora `rocm-hip-devel`, Arch `hip-runtime-amd` + `rocm-device-libs`; also install `rocminfo` for GPU detection. |
| **Level Zero headers, loader, Intel compute runtime** | Intel only. AdaptiveCpp also needs `WITH_LEVEL_ZERO_BACKEND=ON` and its LLVM SPIR-V translator installed; `install-deps.sh` handles both. |
| **LLVM / Clang 16–20** | AdaptiveCpp 25.10's supported LLVM range, including `lld`, libclang development files, and compiler-rt. The installer selects the newest complete compatible version available, alongside a newer system LLVM when necessary. |
| **C++20 compiler** | clang ≥ 18 or gcc ≥ 13. |
| **CMake ≥ 3.24**, **Ninja**, **Python 3** | build tools. |
| **Boost.Context, libnuma, libomp** | AdaptiveCpp runtime deps. |
| **OpenSSL 3 development headers** | Shared compute: `libssl-dev` on Debian/Ubuntu, `openssl-devel` on Fedora, or `openssl` on Arch; installed by `install-deps.sh`. |
| **Rust toolchain** (stable) | for `keygen-rs` and `cargo install`. |

`pos2-chip` and `FSE` are auto-fetched at CMake configure time
(`FetchContent`); override `-DPOS2_CHIP_DIR=/abs/path` for a local
checkout. Linux and Windows builds also fetch the pinned, header-only `mdns` library for
LAN discovery; `-DXCHPLOT2_MDNS_DIR=/abs/path` selects a local checkout. No
Avahi daemon is required. Normal Linux and experimental Windows CMake builds
include grouped construction and shared compute without extra build flags.
Windows requires OpenSSL 3; the pinned helper below builds its static libraries.

For non-NVIDIA targets, the build also probes:
- **ROCm** (`rocminfo`): selects `hip:gfxXXXX`, except RDNA1 defaults to generic SSCP in Cargo and CMake. See [AMD target selection](#amd-target-selection).
- **Intel** (Level Zero / compute-runtime): defaults to `ACPP_TARGETS=generic`.

### Toolkit and architecture selection

| GPU architecture | CUDA Toolkit |
|---|---|
| Maxwell, Pascal, Volta (`sm_50`–`sm_72`) | 12.x; the container script selects 12.9 |
| Turing through Hopper (`sm_75`–`sm_90`) | 12 or 13 |
| Blackwell (`sm_120`) | 12.8 or newer for native code generation |

NVIDIA documents the removal of pre-Turing code generation in the
[CUDA 13.0 release notes](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html)
and the new Blackwell targets in the
[CUDA 12.8 features](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-features-archive/index.html).

When nvcc lacks native code generation for a detected GPU, Cargo and CMake
can use PTX from the highest compatible architecture that nvcc supports.
The driver compiles that PTX on the GPU's host. Other supported GPUs in the
same binary keep their native code.

## Cargo install

On Linux, both packages use CMake and a stable Rust toolchain. Set up
[dependencies](#native-install) first. For native CUDA alone, you can run
`./scripts/install-deps.sh --gpu nvidia --no-acpp`. That build needs the
CUDA Toolkit and works without AdaptiveCpp.

**From the checkout**, pick the row for your GPU. The install command
builds the executable too. You can skip the build-only step.

| GPU | Build only | Install |
|---|---|---|
| AMD, Intel or NVIDIA (SYCL) | `cargo build --release --locked` | `cargo install --path . --locked` |
| NVIDIA (native CUDA) | `cargo build --release --locked -p xchplot2-cuda` | `cargo install --path backends/cuda --locked` |

`cargo build` puts the selected executable in `target/debug/`, or
`target/release/` with `--release`. Each package uses its own CMake build
directory. On a machine with limited RAM, add `-j 1` to build or install
one target at a time. For example, `cargo build --workspace --release --locked -j 1`
builds both packages in sequence.

**From Git**, name the package after the repository URL. Run either line
or both. Add `--tag v0.19.0` to install this release.

```bash
cargo install --locked --git https://github.com/Jsewill/xchplot2 xchplot2
cargo install --locked --git https://github.com/Jsewill/xchplot2 xchplot2-cuda
```

Cargo installs to `~/.cargo/bin` by default. Check the command you installed
with `xchplot2 --version` or `xchplot2-cuda --version`. To remove just one,
run `cargo uninstall xchplot2` or `cargo uninstall xchplot2-cuda`.

**Upgrading from the old CUDA branch?** That package used the command
`xchplot2`. Install `xchplot2-cuda` first and update scripts that should
keep using native CUDA before installing the SYCL package.

### NVIDIA prerequisites

- **CUDA Toolkit 12.0+** — 12.0 is the floor (the `_v2` runtime ABI we
  link, plus C++20 CUDA dialect, both require 12.0).
- **CMake ≥ 3.26** for nvcc 12.5+ (Debian 12's stock 3.25 doesn't know
  the dialect flags; install Kitware's repo).
- **Rust via rustup `stable`**. Release builds use the [pinned Rust version](ci/release/rust-toolchain).
  Older distro-packaged Rust may not support the locked dependencies.

### NVIDIA dependency sources

| Distro                | CUDA source                         | CMake source            | Rust source       |
|-----------------------|-------------------------------------|-------------------------|-------------------|
| Ubuntu 24.04          | NVIDIA apt `cuda-toolkit-12-9`      | apt `cmake` (3.28)      | rustup `stable`   |
| Ubuntu 22.04          | NVIDIA apt `cuda-toolkit-12-9`      | Kitware apt `cmake`     | rustup `stable`   |
| Debian 12 (Bookworm)  | NVIDIA apt `cuda-toolkit-12-9`      | Kitware apt `cmake`     | rustup `stable`   |
| Fedora             | NVIDIA dnf `cuda-toolkit-12-9`      | dnf `cmake` (3.30)      | rustup `stable`   |
| Rocky / Alma 9        | NVIDIA dnf `cuda-toolkit-12-9`      | dnf `cmake` (3.26)      | rustup `stable`   |
| Arch / CachyOS        | pacman `cuda`                | pacman `cmake`          | pacman `rust` or rustup |

Combinations that **don't** work on a stock install:
- **Ubuntu 24.04 + apt CUDA 12.0**: the old toolkit can fail against
  current glibc headers. Use NVIDIA's repository, as `install-deps.sh` does.
- **Ubuntu 22.04 + apt CUDA**: ships CUDA 11.5 — nvcc too old for the
  C++20 dialect, and `libcudart` predates the `_v2` ABI. Use NVIDIA's
  apt repo instead.
- **Debian 12 + stock CMake**: 3.25 doesn't know how to drive nvcc
  12.5+. Use Kitware's CMake apt repo.
- **Ubuntu 22.04/24.04 + apt cargo**: 1.75 can't parse `edition2024`.
  Install rustup.
- **WSL**: works the same as native — install toolkit + rustup inside
  the WSL distro. WSL's `/usr/lib/wsl/lib` only provides the driver
  (`libcuda.so`), not the runtime.

```bash
# rustup, if not already installed
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source "$HOME/.cargo/env"

cargo install --locked --git https://github.com/Jsewill/xchplot2 xchplot2
```

The application links the CUDA runtime statically. AdaptiveCpp still needs
its installed runtime libraries and a compatible GPU driver.

Cargo and CMake query `nvidia-smi --query-gpu=compute_cap` and target
every distinct supported capability on the build host. They skip detected
cards below `sm_50`. CUDA 13 and newer also skip pre-Turing cards. On a
mixed Maxwell, Pascal or Volta and Turing-or-newer host, use CUDA 12.9 to
include both generations in one build.

If `nvidia-smi` cannot report a GPU, the default CUDA target is `sm_89`.
Native CUDA builds on ARM64 default to `sm_87` instead. This applies to
Cargo, CMake and `scripts/build-container.sh`. If you're building for a
different machine, specify its architecture explicitly.

The SYCL build includes the CUDA sources by default on hosts with a
supported NVIDIA card. AMD and Intel hosts skip them. A headless build
uses nvcc availability.
For the SYCL package, override this choice with `XCHPLOT2_BUILD_CUDA=ON` or
`OFF` for Cargo or `-DXCHPLOT2_BUILD_CUDA=ON` or `OFF` for CMake. Native CUDA
always builds the CUDA sources.

To build for another NVIDIA machine, set its target list with
`CUDA_ARCHITECTURES` for Cargo or `-DCMAKE_CUDA_ARCHITECTURES` for CMake.
An explicit target list also enables CUDA in the SYCL build on AMD or
Intel hosts. Remove any `XCHPLOT2_BUILD_CUDA=OFF` or `ACPP_TARGETS`
override first if you want automatic backend selection.

```bash
# Fat build for Ada (4090) and Blackwell (5090):
CUDA_ARCHITECTURES="89;120" cargo install --locked --git https://github.com/Jsewill/xchplot2 xchplot2

# Single target (e.g. Turing 2080 Ti):
CUDA_ARCHITECTURES=75 cargo install --locked --git https://github.com/Jsewill/xchplot2 xchplot2-cuda
```

Common values: `61` GTX 10-series, `70` Volta, `75` Turing, `80` A100,
`86` RTX 30-series, `89` RTX 40-series, `90` H100, `120` RTX 50-series.

## CMake

On Linux, run either recipe from [one checkout](#build-from-source).
Use a separate build directory for each. The install steps can share a
prefix, and neither one builds the other executable. Change `--prefix`
to install somewhere else.

### Build SYCL

Install the [SYCL dependencies](#manual-dependencies). With the default
backend, CMake selects GPU targets for this machine.

```bash
cmake -S . -B build-sycl -DCMAKE_BUILD_TYPE=Release -DXCHPLOT2_BACKEND=sycl
cmake --build build-sycl --target xchplot2 --parallel 2
cmake --install build-sycl --prefix "$HOME/.local"
"$HOME/.local/bin/xchplot2" devices -v
```

Keep the installed AdaptiveCpp runtime available. For an installation you
can move to another machine, use a [binary archive](#binary-archives).

### Build native CUDA

Install a CUDA-compatible C++20 compiler, CUDA Toolkit 12 or newer,
CMake 3.26 or newer, Git, stable Rust and the OpenSSL 3 development
package (`libssl-dev` on Debian or Ubuntu, `openssl-devel` on Fedora).
This build needs no SYCL compiler or runtime.

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DXCHPLOT2_BACKEND=cuda -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build-cuda --target xchplot2 --parallel 2
cmake --install build-cuda --prefix "$HOME/.local"
"$HOME/.local/bin/xchplot2-cuda" devices -v
```

`native` targets the local NVIDIA GPUs. To build for another host, replace
`native` with its architecture, for example `86` for an RTX 3070 or
`"86;89"` for both an RTX 3070 and an RTX 4090. CUDA 13 requires Turing
or newer. Use CUDA 12.9 for Maxwell, Pascal or Volta.

For an experimental compact lookup index, add
`-DXCHPLOT2_CUDA_COMPACT_INDEX=ON` when configuring the native CUDA build.
It applies only to single-bucket exact lookups at k=28 and strength 2.
The common case reads 16-bit offsets with a separate fallback for large
values. The total scratch allocation and plot format stay unchanged.
The option defaults to `OFF`.

For the full experimental AJ profile on Linux, add
`-DXCHPLOT2_CUDA_AJ=ON` to the native CUDA CMake command instead.
This also enables the compact index. Both options default to `OFF`.
The profile changes CUDA work distribution and targets K28 strength 2
with ten compact members per group. It overlaps transfers with generation
and packs the same group chunks with less scratch space per writer task.
The plot format, verifier and persistent file size are unchanged.

For the tested setup, use a private tmpfs directory with room for the
outputs and construction workspace. Pass `--batch-members 10`,
`--construction incremental`, `--member-storage compact`,
`--generation-overlap auto` and `--io-overlap on`. For a fresh local k28
strength-2 GPU group, the profile can reserve 9,792 MiB of output early.
It does this only when all ten members fit in one batch, tmpfs has at least
12 GiB free and available RAM covers both the workspace and reservation.
Otherwise the writer reserves space at the usual time. Output on tmpfs
uses RAM in addition to the process budget. Compare results with both
flags off on your own card before using this profile for longer runs.

Both CMake builds fetch the pinned `pos2-chip` and mdns sources.
To use local copies, add `-DPOS2_CHIP_DIR=/path/to/pos2-chip` and
`-DXCHPLOT2_MDNS_DIR=/path/to/mdns` when configuring. To run without
installing, use `build-sycl/tools/xchplot2/xchplot2` or
`build-cuda/tools/xchplot2/xchplot2`. The
[development guide](CONTRIBUTING.md#building-and-running-tests) covers
the additional test targets.

## AMD target selection

The selection path matters on RDNA1 (`gfx1010`, `gfx1011`, `gfx1012`,
including the W5700 and RX 5700 series):

| Build path | Default AMD target |
|---|---|
| Cargo / direct CMake | A single detected AMD ISA selects `hip:gfxXXXX`. RDNA1, mixed architectures, mixed vendors and unknown targets use `generic`. Override with `ACPP_TARGETS` (Cargo) or `-DACPP_TARGETS` (CMake). |
| `scripts/build-container.sh` | Detects the host GPU. RDNA1, mixed AMD targets and unknown AMD targets use `generic`. Use `--gpu amd --amd-target gfx1031` to cross-build. |
| `podman compose build rocm` | Defaults to `generic`. Use `--build-arg ACPP_TARGETS=hip:gfx1031` for a specific GPU. |

For NVIDIA cross-builds use `scripts/build-container.sh --gpu nvidia --cuda-arch '61;86'`.
The helper selects a compatible toolkit for the oldest selected architecture.

### Radeon RX 6700 XT on Linux

The RX 6700 XT (`gfx1031`) is outside AMD's [Linux ROCm 7.1.1 Radeon support matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.1.1/docs/compatibility/compatibilityrad/native_linux/native_linux_compatibility.html).
At k26 and k28, ordinary plotting uses a 32 MiB pinned transfer window per GPU worker
and keeps the writer's full output in pageable RAM. The streaming tiers use
the GPU's compute units to transfer intermediate tables for both individual
plots and plot groups. Grouped raw output also transfers the final table in
bounded pieces. These choices are automatic.

Earlier builds can abort on Linux `7.2.15-1-omarchy` when the kernel journal
reports an `amdgpu` page fault on `SDMA0`. If that fault occurs, prefix the
plotting command with `HSA_ENABLE_SDMA=0` and verify the resulting file with
`xchplot2 verify FILE --full`. The setting selects ROCr's kernel copy path
for that process.
See the [ROCr transfer setting](https://rocm.docs.amd.com/projects/ROCR-Runtime/en/docs-7.1.1/api-reference/environment_variables.html)
and the [upstream Radeon driver report](https://github.com/ROCm/rocm-systems/issues/16406).

## Windows

WSL2 uses the Linux build. Install the vendor's Windows driver and follow
its WSL GPU setup, then install the Linux toolkit and build dependencies
inside the WSL distro. WSL's injected driver library is not the CUDA Toolkit.
The [install matrix](guides/development/ci.md#install-ci) checks WSL builds; its hosted
runners do not validate GPU execution.

### Native SYCL

The native Windows build is experimental and uses the standalone CMake
executable. Cargo's dependency bootstrap remains Linux-specific. On Windows 11,
the Radeon RX 6700 XT produced k=28 plot groups that matched the CPU reference
byte for byte and passed full-proof verification. See the
[native Windows benchmarks](guides/measurements/gpus.md#native-windows-grouped-plotting).

Install Visual Studio 2022's C++ build tools and Windows SDK, LLVM/Clang
20.1.8, CUDA Toolkit 12.9.1, HIP SDK 6.4.2 (Core and Runtime Compiler),
CMake 3.24+, Ninja, Git, Python 3.11+, and the [release Rust version](ci/release/rust-toolchain)
for `x86_64-pc-windows-msvc`. Use PowerShell 7.3+ with the VS 2022
developer environment loaded, plus native Windows Perl such as Strawberry
Perl for OpenSSL.
Build the pinned LLVM-integrated AdaptiveCpp toolchain, then the application:

```powershell
$env:HIP_PATH = "$env:ProgramFiles\AMD\ROCm\6.4"
$env:PATH = "$env:ProgramFiles\LLVM\bin;$env:CUDA_PATH\bin;$env:HIP_PATH\bin;$env:PATH"
./ci/release/build-adaptivecpp-windows.ps1
$env:ACPP_PREFIX = (Resolve-Path build/windows-toolchain/install).Path
$env:PATH = "$env:ACPP_PREFIX\bin;$env:PATH"
./ci/release/build-openssl-windows.ps1
$openssl = (Resolve-Path build/windows-openssl/install).Path
cmake -S . -B build/windows-sycl -G Ninja -DCMAKE_BUILD_TYPE=Release `
    "-DCMAKE_C_COMPILER=$env:ACPP_PREFIX/bin/clang.exe" `
    "-DCMAKE_CXX_COMPILER=$env:ACPP_PREFIX/bin/clang++.exe" `
    "-DOPENSSL_ROOT_DIR:PATH=$openssl" -DOPENSSL_USE_STATIC_LIBS=ON `
    '-DACPP_TARGETS=generic;omp' -DXCHPLOT2_BUILD_CUDA=ON
cmake --build build/windows-sycl --parallel 2
./build/windows-sycl/tools/xchplot2/xchplot2.exe devices
python scripts/test/recovery.py build/windows-sycl/tools/xchplot2/xchplot2.exe
```

The script pins AdaptiveCpp 25.10.0 and LLVM 20.1.8, enables CPU, CUDA, HIP,
and Level Zero backends, builds the Level Zero loader and SPIR-V translator,
and replaces the separately licensed Windows error formatter with the C++
standard library. Use the installed `clang`/`clang++` for the application;
AdaptiveCpp's CMake launcher expects their GNU-style command line.
`generic;omp` keeps GPU kernels in the generic JIT and precompiles CPU kernels.
The generic-only Windows CPU JIT requires Visual Studio's static CRT libraries
at runtime; the packaged application avoids that dependency.

Use a local directory, a mapped drive or a network path such as `\\nas\plots`.
The account connected to the share needs permission to create, rename and
remove files there. If the share uses a different account from your Windows
login, xchplot2 keeps automatic private job records under `%LOCALAPPDATA%\xchplot2`.
It also uses that location for destinations such as exFAT, where plot files
follow the volume's access rules. For an explicit manifest or spill directory,
choose a location that can restrict access to your Windows account.
Grouped files require reliable identity, locking and write-through publication. See the
[grouped storage limits](guides/fill.md#group-construction-on-your-filesystem). The
Windows group and background-service ports remain experimental. See the
[shared-compute reference](guides/compute.md#start-the-pool-and-join-a-worker) for enrollment,
services and firewall requirements.
The first Ctrl-C or Ctrl-Break asks active work to stop safely; a second aborts.
Single-member plotting drains the current plot; grouped construction can stop
at a recovery checkpoint before the file is complete.
The default config is `%APPDATA%\xchplot2\config.toml`.

### Native CUDA on Windows

Use PowerShell 7.3 or later in a Visual Studio 2022 x64 developer
environment. Install the C++ desktop workload and Windows SDK, CUDA
12.9.1, stable Rust for MSVC, CMake 3.26 or later, Ninja, Git and native
Windows Perl. The first command builds static OpenSSL for this executable.

```powershell
./ci/release/build-openssl-windows.ps1 -StaticRuntime -BuildDir build-cuda/openssl
$openssl = (Resolve-Path build-cuda/openssl/install).Path
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DXCHPLOT2_BACKEND=cuda `
    -DCMAKE_CUDA_ARCHITECTURES=native "-DOPENSSL_ROOT_DIR:PATH=$openssl" `
    -DOPENSSL_USE_STATIC_LIBS=ON -DOPENSSL_MSVC_STATIC_RT=ON
cmake --build build-cuda --target xchplot2 --parallel 2
cmake --install build-cuda --prefix "$HOME\xchplot2"
& "$HOME\xchplot2\bin\xchplot2-cuda.exe" devices -v
```

For ARM64, use the ARM64 developer prompt and C++ tools, CUDA 13.4.2,
and Rust's `stable-aarch64-pc-windows-msvc` toolchain. Install LLVM/Clang
and make sure `clang-cl` is on `PATH` for the Rust dependencies. The
Windows release builds use CMake 4.4. Cargo installation is Linux-only.

### Windows release packaging

Install the [desktop prerequisites](guides/development/releases.md#stage-the-desktop-app)
alongside the toolchain above. To package the app and plotter together, run

```powershell
cargo install --locked --features cli cargo-about --version 0.9.2
python ci/release/build-gui.py
./scripts/build-release.ps1
```

The toolchain backports AdaptiveCpp's
[Windows HIP compiler fixes](https://github.com/AdaptiveCpp/AdaptiveCpp/discussions/2078)
and supplies its missing Windows Level Zero build/install handling.
LLVM 20 matches HIP SDK 6.4.2's compiler. The package includes compiler
libraries; the AMD graphics driver supplies the HIP runtime, following
[AMD's deployment guidance](https://rocm.docs.amd.com/projects/install-on-windows/en/docs-6.4.2/conceptual/deployment-guidelines.html).
AMD lists the RX 6700 XT (`gfx1031`) for
[Windows HIP runtime support](https://rocm.docs.amd.com/projects/install-on-windows/en/docs-6.4.2/reference/system-requirements.html).
The HIP runtime and bundled compiler libraries cover xchplot2's AMD dependencies.

Intel uses Level Zero; support depends on the GPU and its graphics driver.
See [binary release checks](guides/development/releases.md) for the developer
validation workflow.
