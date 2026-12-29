# Build and qualify a release

Build SYCL, native CUDA and Apple Metal from the same commit. Check the exact archives
users will download before publishing the combined release.

Public release notes describe user-visible changes, breaking changes, required
user actions, and material limitations. Link to installation and compatibility
guides instead of repeating them.

Keep test results, qualification records, logs, CI links, build and machine
details, and retry history in local records or CI artifacts. Exclude them from
release notes and release attachments unless explicitly requested. Before
publishing, review the final notes and asset list for relevance to users.

The release workflow builds Linux archives and experimental Windows ZIPs
for x86-64 and ARM64 through the standalone CMake executable and CPack.
It also packages the [experimental Apple Silicon app and CLI](#build-the-apple-silicon-zip).
The SYCL x86-64 Linux image pins Ubuntu 24.04, AdaptiveCpp
25.10, CUDA 12.9.1, ROCm 7.1.1, and LLVM 20, with Level Zero.
All three platforms use the same [release Rust version](../../ci/release/rust-toolchain).
ROCm 7.1.1 provides the LLVM 20 runtime compiler needed by the shared generic
build; the former AMD-only archive used ROCm 6.2 with LLVM 18.
Keep `INSTALL.md` and the archive README in sync with these pins.

## Stage the desktop app

For a Linux or Windows release, run this step on the target OS and CPU
before packaging either backend. On Linux, run it on the host before
starting the plotting container. Regular Cargo and CMake CLI builds skip
this step.

Install the [release Rust version](../../ci/release/rust-toolchain), Python 3,
Node.js 24 with npm, CMake and the [Tauri build prerequisites](https://v2.tauri.app/start/prerequisites/).
For Linux releases, use Ubuntu 22.04 with `libwebkit2gtk-4.1-dev`,
`libdbus-1-dev`, `librsvg2-dev` and `libssl-dev` to preserve the native CUDA
runtime baseline. On Windows, use the native MSVC Rust toolchain and
replace `python3` with `python`.

```bash
cargo install --locked --features cli cargo-about --version 0.9.2
python3 ci/release/build-gui.py
```

This checks the Svelte interface, bundles its local assets, builds the
launcher and controller, and writes their notices to `build/desktop`.
Both plotting backends reuse that directory for the same checkout.
Restage after changing the app or its assets. The release workflow passes
the matching desktop files to each packaging job. Keep the intermediate
desktop artifact in Actions.

## Build the Linux archive

For native CUDA, use the standalone CUDA image. Its build context is
`ci/release` so both images use the same Rust version.

```bash
podman build -t xchplot2-release-cuda -f ci/release/cuda/Containerfile ci/release
podman run --rm -v "$PWD:/src" xchplot2-release-cuda bash scripts/build-release-cuda.sh
```

For SYCL, use the multi-vendor image.

```bash
podman build -t xchplot2-release -f ci/release/Containerfile ci/release
podman run --rm -v "$PWD:/src" xchplot2-release bash scripts/build-release.sh
```

The Linux release matrix builds natively on x86-64 and ARM64 and checks
each extracted archive on its matching runtime. On ARM64, build the same
Containerfile with `--build-arg BASE_IMAGE=ubuntu:26.04`; Ubuntu 26.04 supplies
ARM64 HIP packages, and the image builds the Level Zero loader from source.
CUDA 12.9's math declarations are adjusted for the newer glibc so the
release retains pre-Turing code generation. The application uses the system
C++ compiler for C++20 support. On ARM64, NVCC uses GCC 11 for its compatible
NEON headers.
ARM64 includes every numeric CUDA GPU architecture reported by its compiler.
The pinned LLVM 20 SYCL compiler uses compatible PTX targets for newer NVIDIA
GPUs via `ci/release/adaptivecpp-cuda-llvm20.patch`. This release-only patch
lives in the Docker build context and is shared with the Windows toolchain.
`ci/release/check-cuda-ptx.py` checks the actual selector and assembles its PTX
for every GPU target reported by NVCC, without needing GPU hardware.
Both architectures include CUDA, HIP, and Level Zero; ARM64 also includes
OpenCL. The ARM64 archive therefore has a newer glibc baseline. Hosted
checks do not qualify GPU drivers or hardware.

All project-managed AdaptiveCpp builds apply
`ci/release/adaptivecpp-level-zero-events.patch`, which backports upstream's
event-pool rotation fix. The first event in a new pool must consume its slot
before another command can allocate one. They also apply
`ci/release/adaptivecpp-level-zero-event-lifetime.patch` to retain native wait
events until their consuming commands complete. Ownership is prepared before
submission, and completed dependencies are released under the queue mutex.
Existing Intel toolchains need the
[rebuild described in INSTALL.md](../../INSTALL.md#native-install).

Both Linux archives include the mdns license. The native CUDA archive in
`build/release-cuda/dist/` requires [OpenSSL 3 on the host](../../INSTALL.md#gpu-drivers-and-platform-details).
The SYCL archive in `build/release-linux/dist/` bundles OpenSSL 3.
`acpp --acpp-deploy` collects CPU, CUDA, HIP, and ARM64 OpenCL runtime/JIT
dependencies. The SYCL build script adds Level Zero, checks the GPU backends,
collects license notices, and makes library paths relative.

## Build the Linux desktop packages

Use the finished Linux archive and its `.sha256` file. The installer keeps
each backend's plotter, controller, launcher, private libraries and licenses
together. There is no second compile. The two builds have distinct
[commands and menu entries](../../INSTALL.md#linux-desktop-packages).

Run on Linux with Python 3.12 or newer, curl, dpkg, diffutils, bsdtar and
desktop-file-validate. On Ubuntu, install `libarchive-tools` and
`desktop-file-utils` for the last two tools. For the SYCL build, run the
following from the repository root.

```bash
python3 ci/release/linux-packages.py build/release-linux/dist/*.tar.gz --output build/installers
```

Use `build/release-cuda/dist/*.tar.gz` for CUDA. The script checks the
archive, downloads a pinned [nFPM](https://nfpm.goreleaser.com/) binary
and verifies its checksum. For an offline build, pass `--nfpm /path/to/nfpm`
with the same version. It unpacks each installer to check the private tree,
command links, desktop entry and icon against the archive.

Each `installers-ARCH-BACKEND` artifact contains a DEB, RPM and Arch
`.pkg.tar.zst` with matching checksums. After a runtime or packaging change,
install both backends together on a clean system for each distribution.
Open each menu entry and run `xchplot2 practice` and `xchplot2-cuda practice`.
Remove one build and check that the other still starts.

## Select a release build

Manual runs of `Binary release` let you select a backend, platform and
host architecture. Each defaults to `all`. PR checks select jobs from
changed paths. Only a tag push attaches files to a draft.

1. Keep the version in `CMakeLists.txt`, the root and `gui/src-tauri`
   Cargo manifests and lockfiles, and `gui/src-tauri/tauri.conf.json` in sync.
   Tag the reviewed commit once as `vVERSION` to build all nine archives.
2. Start hardware checks as soon as each archive, checksum and matching
   qualification kit appear. Use the same run, backend, platform and
   architecture for all three.
3. Check the draft for nine archives, twelve Linux installers and a matching
   checksum for each. Add the [Android apps](#package-the-two-android-apps) separately.
   Review the release notes and confirm all jobs and supported hardware
   checks have passed before publishing. Keep the tested files unchanged.

## Build the Apple Silicon ZIP

To check only the Mac download, select `macos` in `Binary release`.
Use `all` or `sycl` for the backend and `all` or `aarch64` for the architecture.

```bash
gh workflow run release.yml --ref main -f platform=macos
```

The [Apple workflow](../../.github/workflows/apple-silicon.yml) builds the
desktop app alongside the Metal plotter. It uses `build-gui.py --apple-kit`
to put the launcher, controller, ARM64 CLI, Metal runtime, kernel bitcode
and licenses inside `xchplot2.app`. Preserve the ZIP's symbolic links so
the existing `bin/xchplot2` command and the hardware tester can find them.
A fresh macOS 26 runner checks the extracted ad hoc signatures, architecture,
version, CPU plots and Metal proofs. Publish only the ZIP and checksum from
`macos-aarch64-metal`.
Keep the [hardware tester](ci.md#apple-silicon) in Actions.

If the fresh Mac is unavailable or runs short of memory, you can repeat
the full ZIP check without rebuilding or waiting for unrelated jobs.
Use the numeric run ID from the tagged **Binary release** URL. Both
Apple artifacts must still be available from that run.

```bash
gh workflow run apple-silicon.yml --ref main -f release_run=RUN_ID
```

This checks the current tag against the original commit and runs all three
Metal samples on one fresh Mac. It never moves the tag or publishes files.
Confirm the ZIP checksum and record the successful check for that exact
archive. Investigate any failed plot or proof before publishing.

## Package the two Android apps

Build both from the release commit on Linux. The
[mobile workflow](../../.github/workflows/mobile.yml) checks the farm client
and iOS build. Its optional Android test APK has a disposable signature.
Keep it in Actions.

- [Build and sign the farm app](../../gui/README.md#sign-an-android-release)
  with its release keystore. Use `--release` for the installable Arm64 APK.
- [Build the Android worker](../../contrib/android/README.md#build-the-apk)
  with its own release keystore and `--release`. Leave the broker unset.

Keep signing credentials outside the repository and back them up securely.
Compare each signing certificate’s SHA-256 with the previous release of the
same app. A new key prevents an ordinary update. Check installation, pairing
and revocation on the farm app, then the [phone worker flow](../phone.md#lend-cpu-time-from-android).
Use `phone --apk FILE` to exercise the exact worker before publication.

Include `xchplot2-VERSION-android-arm64.apk` and
`xchplot2-VERSION-android-arm64-worker.apk` plus their `.sha256` files.
The desktop and phone download links use those names. After publication,
follow each link and check the download against its checksum.

## Publish container images

Publishing a stable GitHub release triggers `Container images`. It checks the
four Linux archives against their checksums and embedded versions, then
tests device discovery, CPU plotting and full proofs on both architectures.
All four builds must pass before the workflow publishes
[the two images](../../INSTALL.md#run-a-prebuilt-container). Drafts and
prereleases leave the registry unchanged.

Changes to the workflow, runtime Containerfile or smoke test run against the
latest stable release on pull requests. To test from `main`, run
`gh workflow run containers.yml --ref main`. Add `-f publish=true` to
rebuild and publish the latest stable version, for example after fixing a
runtime dependency. A rebuild can change the image digest even with identical
plotter binaries.

The workflow signs provenance for each multi-architecture index, then
copies the exact release digest to `latest` or `cuda` if the release is
still the latest. To verify a published version, use the GitHub CLI.

```bash
gh attestation verify oci://ghcr.io/jsewill/xchplot2:0.19.0 --repo Jsewill/xchplot2
gh attestation verify oci://ghcr.io/jsewill/xchplot2:0.19.0-cuda --repo Jsewill/xchplot2
```

## Reissue a published version

To reissue a published version, run the full `Binary release` workflow
manually at the candidate commit and qualify the retained archives before
moving the tag. This also applies when the release has
been converted back to a draft. On an existing tag update, the workflow
requires one successful manual run at the tagged commit with the Linux installers,
Linux and Windows archives and qualification tools for both backends and architectures,
plus the Apple Silicon package and hardware tester. It
skips rebuilding and attaching files when that check passes. Replace the
release archives, installers and checksums with the exact qualified files. A draft that
has never been published follows the normal tag build and attachment flow.

The Linux SYCL job checks extraction, bundled libraries, offline AMD and Intel
kernel compilation, the packaged SYCL JIT through `hellosycl`, CPU/SYCL plot
byte parity, and full proofs in an image without development toolchains.

The Linux archive runs grouped plotting, farm policy and protected replotting
in separate phases. The replot tests use live worker capacity. To repeat just
that phase, use the extracted binary and an existing scratch directory.

```bash
python3 scripts/test/group-cli.py /path/to/xchplot2 --suite replot --scratch /path/to/scratch
```

## Build Windows archives

For native CUDA, use `scripts/build-release-cuda.ps1` in the matching
Visual Studio developer environment. It writes
`build/release-windows-cuda/dist/*-windows-ARCH-cuda.zip`. Its static
OpenSSL and Rust libraries use the static MSVC runtime.

The Windows SYCL x86-64 job uses VS 2022, LLVM/Clang 20.1.8, CUDA 12.9.1, and HIP
SDK 6.4.2. ARM64 uses Visual Studio's 14.44 tools and CUDA 13.4.2, with CUDA,
Level Zero, and OpenCL backends; AMD's Windows HIP SDK has no ARM64 runtime.
Both build AdaptiveCpp into LLVM using
`ci/release/build-adaptivecpp-windows.ps1`, including the Level Zero loader
and LLVM-SPIRV translator. The Windows cache key covers the host tools and
SDK, build script, patches, PTX check, and embedded manifest. OpenSSL and
the Rust notice generator have separate caches. When their build inputs land
on `main`, the workflow refreshes the shared Windows caches for subsequent PRs.
After a runner image changes, select `windows-toolchain` in a manual
`Binary release` run on `main` to refresh them.
`scripts/build-release.ps1` collects runtime DLLs and notices, runs the
host checks, and writes one combined `build/release-windows/dist/*-windows-ARCH-sycl.zip`.
PRs changing only the keygen Cargo manifest, lockfile or release Rust pin
build the archive and all its test executables. Other builds also compile the
development targets. The extracted Windows archive runs grouped plotting and
farm policy tests concurrently in separate temporary directories.
It also requires `cargo-about` 0.9.2, native Windows Perl, and the toolchain
in `ACPP_PREFIX`. `ci/release/build-openssl-windows.ps1` builds the pinned
static OpenSSL libraries with the active Visual Studio tools; their license
and the mdns license are included in the archive.
The toolchain applies `contrib/adaptivecpp-windows-hip.patch` for upstream
device-IR fixes and `contrib/adaptivecpp-windows-level-zero.patch` for
Windows headers, linking, DLL installation, and integrated SPIR-V builds.
ARM64 also applies `contrib/adaptivecpp-windows-opencl.patch` for the backend
DLL's install location and builds Khronos's OpenCL loader. Toolchain caches
are separate for each host architecture. The archive tests check native
executable architecture and run without the development SDKs.
The ARM64 runner's side-by-side 14.44 toolset keeps its STL compatible with
LLVM 20; the default Visual Studio 2026 STL needs a newer Clang.
Windows uses `generic;omp`: generic GPU kernels and precompiled CPU kernels,
because the Windows CPU JIT needs Visual Studio static CRT libraries.
The archive test hides the compiler and installed GPU SDKs, clears
SDK paths, loads bundled DLLs and LLVM tools, compiles an AMD `gfx1031`
kernel when HIP is bundled, translates Intel SPIR-V, dispatches a CPU
kernel, and runs the
shared CPU recovery check in `scripts/test/recovery.py`. CUDA and HIP backend DLL loading
additionally requires their graphics drivers, so those two checks run only
when their drivers are installed. The ZIP includes the compiler and
redistributable runtime dependencies; users need only their graphics driver.
These checks do not qualify Windows GPU execution.
Windows GPU qualification requires allocation and kernel parity checks,
k=22/k=28 CPU byte comparisons and full proofs, every fitting tier and disk-spill
variant, memory-pressure rejection, cancellation and recovery using the
extracted archive on Windows hardware.

## Verify an extracted package

For macOS, use the [Apple Silicon checks](#build-the-apple-silicon-zip).
The instructions below cover Linux and Windows.

Run `scripts/test/release.py ARCHIVE.tar.gz` (or `ARCHIVE.zip` on Windows)
from a writable directory on disk. Add `--backend cuda` for native CUDA. Use
`--scratch DIR` to choose another existing directory for extraction, plots
and spill. On Linux, install the `openssl` command so the direct compute
test can create temporary certificates for its loopback connections.
On Windows, use an uncompressed, unencrypted scratch directory
with persistent ACLs for the test pool credentials and spill files.
For SYCL, the archive check also compares the plotting pipeline
on OpenMP against the CPU reference, covering CUDA-enabled builds without
an NVIDIA driver.
Add `--sycl-probe build/release-linux/tools/sanity/hellosycl` to test kernel execution
(use `build/release-windows/tools/sanity/hellosycl.exe` on Windows).

The archive check validates the launcher, controller, architecture and
notices. It also runs the controller without a desktop session.

### Check the packaged interface

The Linux x86-64 CUDA job exercises the extracted app with CPU plots.
To repeat the checks from the repository root on Ubuntu 24.04, install
`webkit2gtk-driver`, `libwebkit2gtk-4.1-0`, `xvfb`, `xauth`, `dbus-x11` and
`openssl`. Use a disk-backed temporary directory and set `package` to the
extracted directory containing `bin`.

```bash
package="/path/to/extracted/package"
for suite in gui gui_accessibility gui_access; do
    xvfb-run -a -s '-screen 0 1600x1100x24 -nolisten tcp' dbus-run-session -- \
        python3 "scripts/test/$suite.py" "$package" || break
done
```

The native checks cover drive changes after review, fill, replot, keyboard
navigation, narrow windows and startup without the plotter. The browser
check pairs a viewer and an operator over loopback HTTPS, reloads the page,
pauses the test job and checks revocation.

For the paid order check, activate a Python 3.12 virtual environment with
the [SpendSim dependencies](../../CONTRIBUTING.md#test-paid-orders-without-a-wallet).
It verifies delivery and payout using simulated coins.

```bash
xvfb-run -a -s '-screen 0 1600x1100x24 -nolisten tcp' dbus-run-session -- \
    python scripts/test/gui_market.py "$package"
```

On each desktop, open the extracted launcher from the file manager and
check the matching backend with another build on the search path. Test
closing and reopening the window during a disposable job, then check the
missing-backend message using a separate copy without the plotter.

### Check the packaged GPU backend

For GPU qualification, use the exact archive and its matching build or
retained qualification tools on the target operating system.

```bash
python3 scripts/test/gpu-ci.py build/release-linux --backend cuda --suite quick \
    --archive build/release-linux/dist/ARCHIVE.tar.gz --logs /tmp/release-cuda
```

On Windows ARM64, run the OpenCL check with a supported adapter and CTest on `PATH`.

```powershell
python scripts/test/gpu-ci.py build/release-windows --backend opencl --suite correctness `
    --archive D:/releases/ARCHIVE.zip --scratch D:/plot-test --logs D:/qualification
```

## Bind hardware checks to the archive

The archive must match its adjacent `.sha256`. On Linux and Windows, the
original build or retained qualification tools also provide `candidate.sha256`.
It identifies the archive and its private `BUILDINFO.txt` inventory. GPU qualification also
compares the packaged CLI's version and source revision with the inventory.
Use the inventory and parity tools from the build that produced the archive.
For GPU checks, `--backend` selects the device driver. Add `--implementation cuda`
for native CUDA or `--implementation sycl` for SYCL to check the probe matches.
Full binary-release jobs retain a separate `qualification-PLATFORM-ARCH-BACKEND`
Actions artifact. Extract its tarball to a directory on disk and pass that
directory as the build argument. It contains
the same build's test executables, CTest inventory, GPU probe, and candidate
checksum. Use the public archive and checksum from that same workflow run.
The packaged runtime libraries take precedence
over installed toolchain libraries for these checks.
Use `correctness` for k=22 and k=28 archive byte comparisons and proofs on a shared GPU,
and record memory qualification separately. Run the `vram` and `physical` suites
on isolated supported GPUs as described above for memory limits and spill variants.
The `--binary` option remains
available for an already extracted executable, but does not record archive
identity or verify the qualification inventory.

The single-GPU suites exercise both pipeline roles on one adapter. On a host
with two supported GPUs, identify their distinct physical IDs with
`xchplot2 devices -v`. Run the matching `sycl_pipeline_parallel_parity`
executable with `--batch --k 22 --dev-first 0 --dev-second 1`, substituting
the visible indices. On a peer-capable pair, exercise device-memory handoff by running the same
single-member manifest through the extracted CLI with `xchplot2 batch MANIFEST --devices 0,1
--pipeline-plot --pipeline-peer-copy on` and compare the resulting plot
against the CPU run in a separate output directory. Use `verify --full`
on the GPU result.

## Retain qualification records

Keep `summary.json` and relevant inventory, parity, boundary, and proof logs
in local qualification records or CI artifacts. Archive runs record the archive
name, SHA256, `BUILDINFO.txt`, UTC start time, host platform, and pass status in
the summary.
Keep generated plots out of the tree. Linux and Windows GPU checks need
separate hardware. The Apple Silicon workflow checks Metal on a hosted Mac.

[Contributor guide](../../CONTRIBUTING.md)
