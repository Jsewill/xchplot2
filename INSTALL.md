# Installing xchplot2 (`main`)

[README](README.md) · [Reference](REFERENCE.md)

Run checkout-based commands from the repository directory:

```bash
git clone https://github.com/Jsewill/xchplot2
cd xchplot2
```

This branch requires SYCL/AdaptiveCpp, including on NVIDIA. For a native
CUDA build, use the [`cuda-only` installation guide](https://github.com/Jsewill/xchplot2/blob/cuda-only/INSTALL.md).

| Path | Use it for |
|---|---|
| [Binary archives](#binary-archives) | Prebuilt CLI and bundled runtime |
| [Container](#container) | Toolchains inside the image; GPU driver and container engine on the host |
| [Native install](#native-install) | System dependencies and AdaptiveCpp installed by the existing script |
| [Manual dependencies](#manual-dependencies) | An existing toolchain or a development setup |

## Binary archives

The v0.14.1 release archives predate the grouped plotting and shared-compute
commands on `main`. Build from source using the [native](#native-install),
[container](#container) or [Windows](#windows) instructions for those features.

Download the combined Linux x86-64 or ARM64 `sycl.tar.gz` archive
and its `.sha256` file from [GitHub Releases](https://github.com/Jsewill/xchplot2/releases).
Each release contains SYCL and native CUDA packages with the same version;
choose the `-sycl` package for this branch.
Check `sha256sum -c ARCHIVE.tar.gz.sha256`, then extract the archive and run
`./bin/xchplot2 devices` from its directory. Keep `bin/` and `lib/` together;
add that `bin` directory to `PATH` to run the CLI elsewhere.

The x86-64 archive requires glibc 2.39+ (Ubuntu 24.04 or a compatible system)
and a CPU with AES, SSSE3, and SSE4.1. The ARM64 archive requires Ubuntu 26.04
or a compatible system with glibc 2.43+ and ARMv8-A crypto extensions.
GPU plotting requires a compatible driver; CPU plotting does not. On Ubuntu,
install `libstdc++6`, `libnuma1`, and `libelf1t64`; AMD also needs `libdrm2`
and `libdrm-amdgpu1`. The archive includes AdaptiveCpp, LLVM, CUDA and HIP
runtimes, the Level Zero loader, and its SPIR-V translator. NVIDIA, AMD,
and Intel backends are available in the same binary, including on systems
with GPUs from multiple vendors. No development toolkit is needed.

The CUDA runtime is 12.9.1; NVIDIA driver 575.57.08+ is recommended. The HIP
runtime is ROCm 7.1.1 on x86-64; ARM64 uses Ubuntu's HIP 7.1.0 and compiler
libraries 7.1.1. Hardware support follows those runtimes. Intel
uses Level Zero and requires the Intel GPU compute driver. See
[troubleshooting](REFERENCE.md#troubleshooting) for Intel driver settings
and known limitations.

ARM64 includes CUDA (Linux SBSA), HIP, Level Zero, and OpenCL backends.
OpenCL devices must support SPIR-V, Intel USM or fine-grained system SVM,
and 64-bit atomics. A bundled backend does not supply a GPU driver: each
device needs a driver for the host architecture. GPU plotting on ARM64
remains experimental.

The experimental Windows x86-64 `sycl.zip` includes NVIDIA, AMD, and Intel
backends together. Extract it and run `.\bin\xchplot2.exe devices`; keep the
entire `bin/` tree together. The CUDA runtime, HIP compiler libraries and
device bitcode, Intel Level Zero loader and SPIR-V translator, and Microsoft
runtime DLLs are bundled. No CUDA, HIP/ROCm, or oneAPI SDK installation is needed.
Install the normal graphics driver: NVIDIA 576.57+, AMD Adrenalin with the
HIP 6 runtime, or Intel's graphics driver with Level Zero support.
It requires Windows 10 22H2, Windows 11, or Server 2022/2025, an AES/SSSE3/SSE4.1
CPU, and an ACL-capable filesystem for plots and spill. Ordinary plots support
NTFS/ReFS; grouped construction requires local NTFS. Windows GPU plotting
remains experimental. See [Windows](#windows) for source builds and known
limitations.

The experimental Windows ARM64 ZIP requires Windows 11 ARM64. It includes
CUDA 13.4.2 (Turing and newer), Level Zero, and OpenCL, with native ARM64
runtime libraries and the same plotting features. Each backend requires a
compatible ARM64 graphics driver. OpenCL has the SPIR-V, USM/SVM, and 64-bit
atomic requirements described above. AMD's Windows HIP SDK does not supply
an ARM64 runtime, so this archive does not include HIP. GPU plotting remains
experimental.

Apple Silicon GPU builds are not available. AdaptiveCpp's experimental
[Metal backend](https://github.com/AdaptiveCpp/AdaptiveCpp/blob/develop/doc/install-metal.md)
emulates the 64-bit atomics used by the matching kernels. Plot correctness,
performance and unified-memory budgeting still need testing on Apple Silicon.

`licenses/` contains dependency notices. Releases without binary assets require
a source build.

## Container

Easiest path — `scripts/build-container.sh` does host-side GPU
probing and feeds the right env vars to `compose build`. If you're
starting from a fresh host, `scripts/install-container-deps.sh`
installs the engine + GPU passthrough bits first (podman + GPU probe
+ `nvidia-container-toolkit` / video-render groups, as appropriate;
no native CUDA / ROCm / LLVM / AdaptiveCpp on the host):

```bash
./scripts/install-container-deps.sh    # one-time: engine + GPU passthrough
./scripts/build-container.sh           # auto: nvidia-smi → cuda, rocminfo → rocm
podman compose run --rm cuda plot -k 28 -n 10 -f <farmer-pk> -c <pool-contract> -o /out
```

**The script handles a handful of host-side decisions that bare
`podman compose build` can't:**

- **Vendor pick** (cuda / rocm / intel / cpu) from nvidia-smi /
  rocminfo, or `--gpu cpu` to force CPU.
- **Multi-GPU fat binary** (e.g. `CUDA_ARCH="61;86"` on a
  1070+3060 rig) — compose alone defaults to a single arch.
- **Pascal/Volta auto-pin** to `nvidia/cuda:12.9.1-devel-ubuntu24.04`
  when min arch < 75. CUDA 13 dropped sub-Turing codegen, so a Pascal
  user without this pin hits a build-time `Unsupported gpu
  architecture 'compute_61'` error inside the container.
- **AMD `ACPP_GFX` detection** from rocminfo, including the legacy RDNA1
  spoof. RDNA1 users should follow [AMD target selection](#amd-target-selection).
- **`--no-cache`** pass-through to force a clean rebuild after a
  toolchain bump.

You CAN run `podman compose build` directly — it just means setting
those env vars yourself. The compose YAML's defaults are conservative
(CUDA 13.0, sm_89, no AMD target without `ACPP_GFX`), so plain
`podman compose build cuda` only "just works" on Turing-or-newer
NVIDIA hosts. Anything else needs the script or the equivalent
manual env:

[`compose.yaml`](compose.yaml) defines four vendor-specific services
sharing one [`Containerfile`](Containerfile); the script just runs
`compose build` against whichever matches your hardware. Override
manually if you prefer:

```bash
# NVIDIA (default sm_89; override via $CUDA_ARCH=120 etc.)
podman compose build cuda

# AMD ROCm — set $ACPP_GFX from `rocminfo | grep gfx`.
ACPP_GFX=gfx1031 podman compose build rocm    # Navi 22
ACPP_GFX=gfx1100 podman compose build rocm    # Navi 31

# Intel Level Zero; see the known limitations in REFERENCE.md.
podman compose build intel

# CPU-only (no GPU; AdaptiveCpp OpenMP backend).
# CPU plotting is opt-in; see REFERENCE.md for worker controls.
podman compose build cpu
```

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

1. **`ACPP_GFX` must be set** to your GPU's gfx target. The kernels
   are AOT-compiled for a specific amdgcn ISA at build time. If the
   wrong arch is baked in, HIP loads the fatbinary without complaint
   but the kernels execute as silent no-ops at runtime — sort returns
   input unchanged, AES match finds zero matches, plots look valid
   but contain non-canonical proofs that won't qualify against real
   challenges. `compose.yaml` defaults `ACPP_GFX` to a placeholder
   string that AdaptiveCpp's HIP backend rejects loudly at build
   time, so an unset value fails fast with the placeholder visible
   in the error rather than silently using a default like `gfx1100`.
   Common values (`rocminfo | grep gfx` to confirm yours):

   - `gfx1030` — RDNA2 Navi 21 (RX 6800 / 6800 XT / 6900 XT)
   - `gfx1031` — RDNA2 Navi 22 (RX 6700 XT / 6700 / 6800M)
   - `gfx1100` — RDNA3 Navi 31 (RX 7900 XTX / XT)
   - `gfx1101` — RDNA3 Navi 32 (RX 7800 XT / 7700 XT)

2. **Permissions for runs.** The compose service relaxes seccomp and adds
   `SYS_ADMIN`. The rootful `--privileged` examples below are a fallback
   for hosts that still fail. Rootless podman's default
   seccomp filter + capability set blocks some of the KFD ioctls
   `libhsa-runtime64` needs during DMA setup. Without them you get
   a segfault deep inside the HSA runtime on the very first
   host→device copy, even though `rocminfo` works fine. Builds don't
   need GPU access and can stay rootless if you prefer.

3. **`sudo` strips environment variables by default**, including
   the `ACPP_GFX` you set in your shell. So a bare
   `sudo podman compose build rocm` loses it. Either invoke the
   build script (it sets the var inside the sudo'd shell where
   compose can see it) or pass the var through explicitly.

The recommended invocation pair, in order of how short each one is:

```bash
# Build (autodetects ACPP_GFX from rocminfo — works under sudo too):
sudo ./scripts/build-container.sh

# Run a single test plot at k=22:
sudo podman run --rm --privileged \
    --device /dev/kfd --device /dev/dri \
    -v "$PWD/plots:/out" xchplot2:rocm \
    test 22 <group_id_hex> 2 0 0 -G -o /out

# Run real plotting:
sudo podman run --rm --privileged \
    --device /dev/kfd --device /dev/dri \
    -v "$PWD/plots:/out" xchplot2:rocm \
    plot -k 28 -n 10 -f <farmer-pk> -c <pool-contract> -o /out
```

If `sudo` doesn't carry `/opt/rocm/bin` on your distro and the build
script can't find `rocminfo`, set the target explicitly:

```bash
sudo ACPP_GFX=gfx1031 ./scripts/build-container.sh         # explicit, no rocminfo needed
```

Or skip the script entirely:

```bash
sudo ACPP_GFX=gfx1031 podman compose build rocm
```

For convenience, drop a wrapper at `~/.local/bin/xchplot2-amd`:

```bash
#!/bin/bash
exec sudo podman run --rm --privileged \
    --device /dev/kfd --device /dev/dri \
    -v "$PWD/plots:/out" xchplot2:rocm "$@"
```

Then `xchplot2-amd plot -k 28 -n 10 -f ... -c ... -o /out` just works.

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
tools still work). On a no-GPU host (CI / build box) the script
errors out — pass `--gpu nvidia`, `--gpu amd`, or `--gpu intel` to select
the toolchain explicitly. Intel installs Level Zero and its compute
runtime, then enables AdaptiveCpp's Level Zero backend and SPIR-V
translator. Debian 13 does not package the Intel compute runtime;
use the Intel container or a supported native distro instead.
Pass `--no-acpp` to install only system packages. CMake's FetchContent
fallback then builds and installs AdaptiveCpp to `~/.local` (or
`ACPP_PREFIX`), so its runtime survives Cargo's temporary build directory.
Cargo uses these system dependencies; it does not run
the system package manager itself.

Use `./scripts/install-deps.sh --gpu nvidia` (or `amd`) to install that vendor's
toolchain without adding Level Zero for an unused Intel GPU. Automatic setup
includes detected Intel hardware. `WITH_LEVEL_ZERO_BACKEND=ON` or `OFF` overrides
that choice for the installer and Cargo's automatic AdaptiveCpp build; direct
CMake builds accept `-DWITH_LEVEL_ZERO_BACKEND=ON` or `OFF`.
These settings affect a new AdaptiveCpp build; an existing installation retains
its compiled backends.

Before building AdaptiveCpp, Cargo, CMake and the installer check that the
selected LLVM compiler can compile and link C++20 and OpenMP programs. Missing
dependencies are reported together with package names and the installer path.
For generic builds, optional Level Zero support requires usable headers and a
loader; finding the loader alone does not require installing Intel headers.
An explicit Intel request, or an Intel-only GPU host, requires that backend.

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

On rolling distros, CMake probes nvcc and selects an installed compatible
host compiler if the default is rejected. Explicit `CUDAHOSTCXX`,
`NVCC_CCBIN`, and `CMAKE_CUDA_HOST_COMPILER` settings take precedence.

The [native install CI matrix](CONTRIBUTING.md#install-ci) exercises
fresh Ubuntu, Debian, Fedora, Arch, and Ubuntu WSL2 installs through
both Cargo and CMake. NVIDIA installs on Ubuntu/Debian and Fedora
use NVIDIA's toolkit repository when needed; WSL uses its toolkit-only
repository. Existing CUDA installations are retained on apt systems.

## Manual dependencies

If you'd rather install dependencies yourself, the toolchain is:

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

On an older toolkit, Cargo can fall back to PTX for its highest supported
architecture and let the driver JIT it. Use a matching toolkit for native
code generation.

## Cargo install

Toolchain prerequisites for the NVIDIA build:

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

cargo install --git https://github.com/Jsewill/xchplot2 --locked
```

The application links the CUDA runtime statically. AdaptiveCpp still needs
its installed runtime libraries and a compatible GPU driver.

`build.rs` auto-detects the local GPU's compute capability by querying
`nvidia-smi --query-gpu=compute_cap` and builds for only that
architecture. That keeps the binary small and the build fast when the
install and the target GPU are the same machine.

If auto-detection fails (no `nvidia-smi` in `PATH`, or
`nvidia-smi` can't see a GPU — common when building inside a container
or on a headless build host that lacks the CUDA driver), the build
falls back to `sm_89`. Note that arch-detect picks *which CUDA arch* —
*whether* CUDA TUs build at all is a separate vendor-aware decision
(see `XCHPLOT2_BUILD_CUDA` in [Environment variables](REFERENCE.md#environment-variables)).

If you need to target a GPU that isn't the one doing the build — or if
you want a single "fat build" binary that covers multiple
architectures — override with `$CUDA_ARCHITECTURES`:

```bash
# Fat build for Ada (4090) and Blackwell (5090):
CUDA_ARCHITECTURES="89;120" cargo install --git https://github.com/Jsewill/xchplot2 --locked

# Single target (e.g. Turing 2080 Ti):
CUDA_ARCHITECTURES=75 cargo install --git https://github.com/Jsewill/xchplot2 --locked
```

Common values: `61` GTX 10-series, `70` Volta, `75` Turing, `80` A100,
`86` RTX 30-series, `89` RTX 40-series, `90` H100, `120` RTX 50-series.

## CMake

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

`pos2-chip` is auto-fetched via `FetchContent`; override with
`-DPOS2_CHIP_DIR=/abs/path/to/pos2-chip` to point at a local checkout.

Outputs:

- `build/tools/xchplot2/xchplot2`
- `build/tools/parity/{aes,xs,t1,t2,t3}_parity` — bit-exact CPU/GPU tests

## AMD target selection

The selection path matters on RDNA1 (`gfx1010`, `gfx1011`, `gfx1012`,
including the W5700 and RX 5700 series):

| Build path | Default AMD target |
|---|---|
| Cargo / direct CMake | Share target selection: RDNA1 and mixed-vendor hosts select `generic`; a sole AMD target selects `hip:gfxXXXX`. Explicit `ACPP_TARGETS` (Cargo) or `-DACPP_TARGETS` (CMake) takes precedence. |
| `scripts/build-container.sh` | Detects `ACPP_GFX`; RDNA1 is still changed to the legacy `gfx1013` AOT spoof. An explicit `ACPP_GFX` is used unchanged. |
| `podman compose build rocm` | AOT only: requires `ACPP_GFX`, then passes `hip:$ACPP_GFX`. A host `ACPP_TARGETS` value does not override this compose argument. |

For RDNA1, use the [native installation](#native-install) and the generic
SSCP path. The legacy spoof produced no-op kernels on a reported W5700 with
ROCm 6 and AdaptiveCpp 25.10. Avoid that spoof unless it has been validated
on your GPU and toolchain.

Cargo and direct CMake preserve two environment overrides for already validated stacks:
`XCHPLOT2_FORCE_GFX_SPOOF=1` selects the legacy `gfx1013` spoof;
`XCHPLOT2_NO_GFX_SPOOF=1` selects the GPU's actual AOT target, which the
toolchain may reject. An explicit `ACPP_TARGETS` (Cargo) or
`-DACPP_TARGETS` (CMake) takes precedence.

## Windows

WSL2 uses the Linux build. Install the vendor's Windows driver and follow
its WSL GPU setup, then install the Linux toolkit and build dependencies
inside the WSL distro. WSL's injected driver library is not the CUDA Toolkit.
The [install matrix](CONTRIBUTING.md#install-ci) checks WSL builds; its hosted
runners do not validate GPU execution.

### Native SYCL

The native Windows build is experimental and uses the standalone CMake
executable. Cargo's dependency bootstrap remains Linux-specific. On Windows 11,
the Radeon RX 6700 XT produced k=28 plot groups that matched the CPU reference
byte for byte and passed full-proof verification. See the
[native Windows benchmarks](BENCHMARKS.md#native-windows-grouped-plotting).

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

Use an ACL-capable filesystem (NTFS/ReFS) for ordinary plots, manifests and
spill. Grouped construction and recovery require local NTFS; sparse,
compressed, encrypted and network-backed group storage is rejected. The
Windows group and background-service ports remain experimental. See the
[shared-compute reference](REFERENCE.md#shared-compute) for enrollment,
services and firewall requirements.
The first Ctrl-C or Ctrl-Break asks active work to stop safely; a second aborts.
Single-member plotting drains the current plot; grouped construction can stop
at a recovery checkpoint before the file is complete.
The default config is `%APPDATA%\xchplot2\config.toml`.
For the original CUDA implementation, see the
[`cuda-only` Windows recipe](https://github.com/Jsewill/xchplot2/blob/cuda-only/INSTALL.md#windows).

### Windows release packaging

With the toolchain above installed, build the combined archive:

```powershell
cargo install --locked --features cli cargo-about --version 0.9.2
./scripts/build-release.ps1
```

The toolchain backports AdaptiveCpp's
[Windows HIP compiler fixes](https://github.com/AdaptiveCpp/AdaptiveCpp/discussions/2078)
and supplies its missing Windows Level Zero build/install handling.
LLVM 20 matches HIP SDK 6.4.2's compiler. The package includes compiler
libraries; the AMD graphics driver supplies the HIP runtime, following
[AMD's deployment guidance](https://rocm.docs.amd.com/projects/install-on-windows/en/docs-6.4.2/conceptual/deployment-guidelines.html).
The RX 6700 XT (`gfx1031`) is listed for
[Windows HIP runtime support](https://rocm.docs.amd.com/projects/install-on-windows/en/docs-6.4.2/reference/system-requirements.html).
Its plotting path still needs hardware qualification. Extra ROCm math
libraries are not required.

Intel uses Level Zero; support depends on the GPU and its graphics driver.
See [binary release checks](CONTRIBUTING.md#binary-releases) for the developer
validation workflow.
