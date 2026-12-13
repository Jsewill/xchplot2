# Install xchplot2

<a name="installing-xchplot2-cuda-only"></a>

Use the **native CUDA** archive to start plotting on Linux or experimental native Windows. Install the GPU driver on each machine that will use a GPU. A binary installation includes the application runtime and needs no development toolkit.

## Binary archives

Download the `-cuda` archive for your operating system and CPU architecture, together with its matching `.sha256` file. Keep them in the same directory. [Download a release](https://github.com/Jsewill/xchplot2/releases)

| System | Filename ending | CPU and operating system |
|---|---|---|
| Linux x86-64 | `linux-x86_64-cuda.tar.gz` | glibc 2.35+, `GLIBCXX_3.4.30`, and AES, SSSE3, SSE4.1 |
| Linux ARM64 | `linux-aarch64-cuda.tar.gz` | glibc 2.35+, `GLIBCXX_3.4.30`, ARMv8-A crypto extensions, and Linux SBSA for NVIDIA GPUs |
| Windows x86-64 | `windows-x86_64-cuda.zip` | Windows 10 22H2, Windows 11 or Server 2022/2025 and AES, SSSE3, SSE4.1 |
| Windows ARM64 | `windows-aarch64-cuda.zip` | Windows 11 ARM64 with crypto extensions |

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

Check that the version matches the archive. Find the intended GPU by
model or PCI address in `devices -v`. Use the selector shown there even if
another program numbers the GPUs differently. For CPU plotting, use
`--devices cpu`. [Troubleshoot a GPU](guides/troubleshooting.md#troubleshoot-a-gpu)

The search path change lasts until you close the terminal. In another
session, repeat it from the extracted directory or run the executable by
its full path.

[Practice without keys on Linux](guides/first-plot.md) · [Fill with a remote worker](README.md#fill-drives-with-one-remote-worker) · [Select devices and memory limits](guides/hardware.md)

### Upgrade from 0.15.0

1. Stop a running fill with Ctrl-C and wait for it to exit. Keep the old
   installation and [back up the job records](guides/fill.md#locate-and-back-up-job-records).
2. [Verify and extract the new archive](#verify-the-download-and-start-the-cli)
   in a separate directory. Check `xchplot2 --version` before resuming.
3. Run `xchplot2 status /mnt/farm/disk1 --inspect` with one of your actual
   destinations. [Resume the saved job](README.md#continue-a-stopped-or-interrupted-fill)
   if compatible. If a checkpoint requires its original build, use the old
   installation to finish it.

**Check scripts that set `--collection`.** For new `plan` and `fill` jobs,
`--collection 7` starts each drive at `m007`, then advances to `m008` for
the next file. [Folders on the same drive share the sequence](guides/farm-layout.md#start-a-collection-sequence-on-each-drive).
Saved jobs keep their assignments. The `plot` command still uses `m007`
for every file in this example.

### GPU drivers and platform details

The Linux archive includes native GPU code for Maxwell through Blackwell and the CUDA runtime. Use a compatible NVIDIA driver. The pinned CUDA 12.9.1 build recommends driver 575.57.08 or newer. The Windows x86-64 CUDA 12.9.1 package recommends driver 576.57 or newer. Windows ARM64 uses CUDA 13.4.2 and requires a compatible ARM64 driver and Turing or newer GPU. [Windows requirements and source builds](#windows)

Dependency notices are in `licenses/`. To compile locally or use a container, clone this branch first.

```bash
git clone --branch cuda-only https://github.com/Jsewill/xchplot2
cd xchplot2
```

| Installation path | Use it when |
|---|---|
| [Container](#container) | You want the CUDA build toolchain inside an image. |
| [Cargo](#cargo-install) | You have the [native CUDA build requirements](#requirements) and want the CLI on your path. |
| [CMake](#cmake) | You want to build and run the development tests. |
| [Windows](#windows) | You want the native Windows build instructions. |

For AMD or Intel GPUs, use the [SYCL installation guide](https://github.com/Jsewill/xchplot2/blob/main/INSTALL.md).

## Requirements

Install CUDA Toolkit 12.0 or newer, a C++20 host compiler, CMake 3.26 or newer and the stable Rust toolchain. CUDA 12 supplies the runtime ABI and C++20 support this build uses. See the [release Rust version](ci/release/rust-toolchain)
when installing a toolchain for the locked dependencies.

Install the OpenSSL 3 development package for authenticated compute connections
(`libssl-dev` on Ubuntu or Debian, `openssl-devel` on Fedora or RHEL, and
`openssl` on Arch). CMake fetches the pinned mdns header for broker discovery.
A local copy can be selected with `-DXCHPLOT2_MDNS_DIR=/path/to/mdns`.

### Historical dependency sources

These package combinations were recorded in the earlier README. They are not
a current verified install matrix; use a toolkit and CMake version compatible
with your GPU and distro. The latest native CUDA benchmark used Ubuntu
24.04.4, CUDA 13.3.73, and NVIDIA driver 610.57.04.

| Distro              | CUDA source                                    | CMake source            | Rust source   |
|---------------------|------------------------------------------------|-------------------------|---------------|
| Ubuntu 24.04        | apt `nvidia-cuda-toolkit` (12.0)               | apt `cmake` (3.28)      | rustup `stable` |
| Ubuntu 24.04        | NVIDIA apt repo `cuda-toolkit-12-9`            | apt `cmake` (3.28)      | rustup `stable` |
| Ubuntu 22.04        | NVIDIA apt repo `cuda-toolkit-12-9`            | Kitware apt `cmake`     | rustup `stable` |
| Debian 12 (Bookworm)| NVIDIA apt repo `cuda-toolkit-12-9`            | Kitware apt `cmake`     | rustup `stable` |
| Fedora 41           | NVIDIA dnf repo `cuda-toolkit-12-9`            | dnf `cmake` (3.30)      | rustup `stable` |
| Rocky / Alma / RHEL 9 | NVIDIA dnf repo `cuda-toolkit-12-9`          | dnf `cmake` (3.26)      | rustup `stable` |
| Arch / CachyOS      | pacman `cuda`                           | pacman `cmake`          | pacman `rust` or rustup |

Combinations that **don't** work on a stock install:
- **Ubuntu 22.04 + apt CUDA**: ships CUDA 11.5 — nvcc too old for the
  C++20 dialect we use, and the v1-ABI `libcudart` lacks
  `cudaGetDeviceProperties_v2`. Use NVIDIA's apt repo instead.
- **Debian 12 + apt CUDA + apt CMake**: stock CMake 3.25 doesn't know
  how to drive nvcc 12.5+. Use Kitware's CMake apt repo.
- **Ubuntu 22.04/24.04 + apt cargo**: distro-packaged Rust (1.75) can't
  parse `edition2024` used by the locked dependency tree.
  Install rustup instead.
- **WSL**: works the same as native — the only WSL-specific bits are
  the `libcuda.so` injection at `/usr/lib/wsl/lib` (driver, not
  runtime). Install the toolkit + rustup inside the WSL distro.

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

## Cargo install

```bash
# rustup, if not already installed (apt/dnf cargo is too old)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source "$HOME/.cargo/env"

cargo install --git https://github.com/Jsewill/xchplot2 --branch cuda-only --locked
```

The CUDA runtime is statically linked into the binary. Runtime use still
requires a compatible NVIDIA driver.

`build.rs` auto-detects the local GPU's compute capability by querying
`nvidia-smi --query-gpu=compute_cap` and builds for only that
architecture. That keeps the binary small and the build fast when the
install and the target GPU are the same machine.

If auto-detection fails (no `nvidia-smi` in `PATH`, or
`nvidia-smi` can't see a GPU — common when building inside a container
or on a headless build host that lacks the CUDA driver), the build
falls back to `sm_89` on x86_64 or `sm_87` on aarch64. The aarch64 build
searches JetPack and SBSA CUDA library layouts; those platforms are outside
the current hardware benchmark set.

If you need to target a GPU that isn't the one doing the build — or if
you want a single "fat build" binary that covers multiple
architectures — override with `$CUDA_ARCHITECTURES`:

```bash
# Fat build for Ada (4090) and Blackwell (5090):
CUDA_ARCHITECTURES="89;120" cargo install --git https://github.com/Jsewill/xchplot2 --branch cuda-only --locked

# Single target (e.g. Turing 2080 Ti):
CUDA_ARCHITECTURES=75 cargo install --git https://github.com/Jsewill/xchplot2 --branch cuda-only --locked
```

Common values: `52` GTX 9-series (Maxwell, needs a CUDA 12.x toolkit),
`61` GTX 10-series, `70` Volta, `75` Turing, `80` A100, `86` RTX 30-
series, `89` RTX 40-series, `90` H100, `120` RTX 50-series.

## CMake

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

`pos2-chip` is auto-fetched via `FetchContent`; override with
`-DPOS2_CHIP_DIR=/abs/path/to/pos2-chip` to point at a local checkout.

Leave `-DXCHPLOT2_AES_ROUND=auto` at its default for normal builds.
On sm_86 the initial table and matching kernels use 16 replicas of the
AES table. On sm_89 the initial table and exact matches use that layout.
Prefix searches on sm_89 and other architectures use four tables.
To compare layouts on your GPU, build once with `ttable4` and once with
`tezcan16`.

Outputs:

- `build/tools/xchplot2/xchplot2`
- `build/tools/parity/{aes,xs,t1,t2,t3}_parity` — bit-exact CPU/GPU tests

## Container

Before using a plotting example, replace [the public plotting values](README.md#quick-start).
Use the [Plot NFT’s pool contract address](guides/plot.md#choose-the-right-plot-nft) for `POOL_ADDRESS`.

The CUDA Toolkit + Rust toolchain live inside the image — the host
only needs an engine plus `nvidia-container-toolkit` for GPU
pass-through. `scripts/install-container-deps.sh` installs both, then
`scripts/build-container.sh` detects the installed cards with `nvidia-smi`
and builds the Compose `cuda` service for those architectures. When a target
predates Turing it selects a CUDA 12.9.1 build and runtime image. With no
detected card it targets SM 89. Override the target or build concurrency
when cross-building:

```bash
./scripts/install-container-deps.sh    # one-time: podman + nvidia-container-toolkit + CDI
./scripts/build-container.sh           # auto-pins CUDA 12.9 base on pre-Turing rigs
./scripts/build-container.sh --engine docker --cuda-arch '61;86' --jobs 4
podman compose run --rm cuda plot -k 28 -n 10 \
    -f FARMER_KEY -c POOL_ADDRESS -o /out
```

Use `--base-devel IMAGE` and `--base-runtime IMAGE` to select compatible
build and runtime images, and `--no-cache` to rebuild image layers. A
direct Compose build accepts `--build-arg CUDA_ARCH='61;86'`,
`--build-arg BUILD_JOBS=4`, and the `BASE_DEVEL` and `BASE_RUNTIME`
build arguments. Select a compatible CUDA 12.x base for SM 50 through 72.
The Compose service requests NVIDIA GPUs through its device reservation.
It mounts `./plots/` at `/out` and persists settings and state in named
volumes. With Docker, use `docker compose run --rm cuda` with the same CLI
arguments.

For farm migrations, Compose uses the host's exported `HOSTNAME` or the
Windows `COMPUTERNAME` so a fresh container can resume the job. If your
shell supplies neither, run `export HOSTNAME="$(hostname)"` before using
Compose, or set the service's `hostname` in `compose.override.yaml`.
With a direct `podman run` or `docker run`, use `--hostname "$(hostname)"`
from the first run and mount the controller's state at `/root/.local/state/xchplot2`.
Keep the same user, state volume and destination mounts. To resume a job
from a container that used a generated name, use the hostname printed in
the recovery message as the service's `hostname` or the value of `--hostname`.
See [replacing an existing farm](guides/replot.md#start-a-replot).

## Windows

Native Windows uses the standalone CMake executable. The release ZIP targets
Windows 10 22H2, Windows 11, and Windows Server 2022/2025 on x64. It links
CUDA and the Microsoft C/C++ runtime statically. Runtime use requires a
compatible NVIDIA driver (576.57+ recommended for CUDA 12.9.1) and an
AES/SSSE3/SSE4.1-capable CPU, without installing a development toolkit.

The ARM64 ZIP requires Windows 11 ARM64 and an ARM64 NVIDIA driver compatible
with CUDA 13.4.2. It contains native code for every GPU architecture reported
by that toolkit, plus PTX for forward compatibility. CUDA 13 supports Turing
and newer GPUs. ARM64 GPU execution still requires hardware qualification.

Use a local directory, a mapped drive or a network path such as `\\nas\plots`.
The account connected to the share needs permission to create, rename and
remove files there. If the share uses a different account from your Windows
login, xchplot2 keeps automatic private job records under `%LOCALAPPDATA%\xchplot2`.
It also uses that location for destinations such as exFAT, where plot files
follow the volume's access rules. For an explicit manifest or spill directory,
choose a location that can restrict access to your Windows account.
Select spill storage with `--temp-dir`.
The default configuration is `%APPDATA%\xchplot2\config.toml`. Ctrl-C or
Ctrl-Break drains the current plots. A second signal aborts. Resume with the
automatically saved manifest. Grouped construction needs reliable identity,
locking and write-through publication. See the
[grouped storage limits](guides/fill.md#group-construction-on-your-filesystem).
A background compute worker runs through
Task Scheduler while its user is logged in. After restarting a drained
worker, run `xchplot2 compute resume` to accept new tasks.
WSL2 continues to use the Linux instructions.

To build from source, install:

- [Visual Studio 2022](https://visualstudio.microsoft.com/) C++ build tools
  with the **Desktop development with C++** workload and Windows SDK.
- [CUDA Toolkit 12.9.1](https://developer.nvidia.com/cuda-12-9-1-download-archive).
- [Rust](https://www.rust-lang.org/tools/install) with the
  `stable-x86_64-pc-windows-msvc` toolchain.
- [CMake 3.26+](https://cmake.org/download/), Ninja, and
  [Git for Windows](https://gitforwindows.org/).
- OpenSSL 3 for the target architecture. The release helper builds its
  static libraries with the active Visual Studio environment and native
  Windows Perl, such as Strawberry Perl.

In PowerShell 7.3+ with the VS 2022 x64 developer environment loaded, run:

```powershell
./ci/release/build-openssl-windows.ps1
$openssl = (Resolve-Path build/windows-openssl/install).Path
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 `
    "-DOPENSSL_ROOT_DIR:PATH=$openssl" -DOPENSSL_USE_STATIC_LIBS=ON -DOPENSSL_MSVC_STATIC_RT=ON
cmake --build build --parallel 2
.\build\tools\xchplot2\xchplot2.exe --help
ctest --test-dir build --output-on-failure
```

For ARM64, use Visual Studio's ARM64 C++ tools and developer prompt,
CUDA 13.4.2, and Rust's `stable-aarch64-pc-windows-msvc` toolchain.
The release build uses CMake 4.4 and the [release Rust version](ci/release/rust-toolchain).
Use the same CMake commands with a GPU architecture supported by that toolkit.

Change `89` to your GPU architecture from the table above. The full CTest
suite needs a GPU. Use the [release recipe](guides/development/releases.md)
for the supported archive build and its host-only checks. Windows Cargo
installation is not supported by this release path.
