# Installing xchplot2 (`cuda-only`)

[README](README.md) · [Reference](REFERENCE.md)

Run checkout-based commands from the repository directory:

```bash
git clone --branch cuda-only https://github.com/Jsewill/xchplot2
cd xchplot2
```

## Binary archives

Download the Linux or Windows x86-64/ARM64 CUDA archive and its `.sha256` file from
[GitHub Releases](https://github.com/Jsewill/xchplot2/releases).
Each release contains SYCL and native CUDA packages with the same version;
choose the `-cuda` package for this branch.
The 0.15.0 Linux and experimental Windows packages include grouped plotting,
drive filling, farm migration, and shared CPU/GPU workers. The command
reference describes [drive layouts](REFERENCE.md#grouped-plotting-and-drive-filling)
and [worker enrollment](REFERENCE.md#shared-compute).
On Linux, verify it with `sha256sum -c ARCHIVE.tar.gz.sha256`, replacing `ARCHIVE`
with the downloaded filename without `.tar.gz`. Extract it, then run
`./bin/xchplot2 devices` from the extracted directory. Add that `bin`
directory to `PATH` to use `xchplot2` elsewhere.

The Linux archive requires glibc 2.35+, `libstdc++.so.6` with `GLIBCXX_3.4.30`
(available on updated Ubuntu 22.04), and an x86-64 CPU with AES, SSSE3,
and SSE4.1, or an ARMv8-A CPU with crypto extensions. The ARM64 archive
targets CUDA's Linux SBSA platform. It includes native GPU code for
Maxwell through Blackwell and the CUDA runtime; no development toolkit is
needed. Use a compatible NVIDIA driver; 575.57.08+ is recommended for the
pinned CUDA 12.9.1 build. Use `xchplot2 devices --verbose` to inspect the
adapters and available memory on your machine.

On Windows, compare `(Get-FileHash ARCHIVE.zip -Algorithm SHA256).Hash`
with the first field in `ARCHIVE.zip.sha256`, then extract the ZIP and run
`.\bin\xchplot2.exe devices`. See [Windows](#windows) for its requirements.

Run `xchplot2 --version` to identify the installed revision. The `licenses/`
directory contains dependency notices. Releases without an archive require
a source build using the instructions below.

## Requirements

Requires CUDA Toolkit **12.0+** (12.0 is the floor — `cudaGetDeviceProperties_v2`,
the v2 ABI we link, and CUDA C++20 dialect all need 12.0; the latest benchmark used 13.3.73), **C++20** host compiler, **CMake ≥ 3.26** (3.26+ knows
how to drive nvcc 12.5+; lower works for older nvcc), and a Rust
toolchain from rustup `stable`. See the [release Rust version](ci/release/rust-toolchain)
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

Shared-memory AES round (hot kernels): `-DXCHPLOT2_AES_ROUND=auto`
(default) selects Tezcan 16x-replica on sm_89 when a kernel family has
opted in, and the 4-table path elsewhere. Force either path with
`ttable4` or `tezcan16` (the latter is measured on Ada; results for
sm_75/86/90/120 are welcome).

Outputs:

- `build/tools/xchplot2/xchplot2`
- `build/tools/parity/{aes,xs,t1,t2,t3}_parity` — bit-exact CPU/GPU tests

## Container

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
    -f <farmer-pk> -c <pool-contract> -o /out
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
See [replacing an existing farm](REFERENCE.md#replacing-an-existing-farm).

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
[grouped storage limits](REFERENCE.md#grouped-plotting-and-drive-filling).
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
suite needs a GPU. Use the [release recipe](CONTRIBUTING.md#binary-releases)
for the supported archive build and its host-only checks. Windows Cargo
installation is not supported by this release path.
