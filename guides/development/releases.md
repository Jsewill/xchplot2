# Build and qualify a release

Use the same version on the SYCL and native CUDA branches. Check the exact archives users will download before publishing the combined release.

Public release notes describe user-visible changes, breaking changes, required
user actions, and material limitations. Link to installation and compatibility
guides instead of repeating them.

Keep test results, qualification records, logs, CI links, build and machine
details, and retry history in local records or CI artifacts. Exclude them from
release notes and release attachments unless explicitly requested. Before
publishing, review the final notes and asset list for relevance to users.

The release workflow builds the standalone CMake executable in
`ci/release/Containerfile` with Ubuntu 22.04, CUDA 12.9.1, CMake 3.28.3 and
the [release Rust version](../../ci/release/rust-toolchain). CUDA targets are explicit
in `scripts/build-release.sh`. Keep
the compatibility requirements in `INSTALL.md` and the archive README in
sync when changing them. `cargo-about` collects the Rust dependency licenses
and fails on unresolved licenses.

Build the same archive locally with Docker or Podman:

```bash
podman build -t xchplot2-release -f ci/release/Containerfile ci/release
podman run --rm -v "$PWD:/src" xchplot2-release bash scripts/build-release.sh
```

The Linux archive and its SHA-256 checksum are written to `build/release/dist/`.
The same image and script build natively on x86-64 and ARM64 (CUDA SBSA).
ARM64 includes every numeric GPU architecture reported by its compiler.
The release matrix runs both architectures and checks each extracted archive
on its matching Ubuntu runtime. Manual runs can select Linux or Windows.
For pull requests, platform-specific packaging changes run on the affected OS.
Changes limited to the release Rust version or keygen Cargo manifests build
the shipped Windows executable and its archive-test targets. Source changes,
tags and manual builds compile all targets and retain matching qualification tools.
For native Windows, install the [Windows build tools](../../INSTALL.md#windows)
and PowerShell 7.3+, then run:

```powershell
$rustVersion = (Get-Content -Raw ci/release/rust-toolchain).Trim()
rustup toolchain install $rustVersion --profile minimal
rustup default $rustVersion
cargo install --locked --features cli cargo-about --version 0.9.2
./scripts/build-release.ps1
python scripts/test/release.py (Get-ChildItem build/release-windows/dist/*.zip).FullName
```

The PowerShell script loads the matching Visual Studio environment when
needed, builds all targets with CUDA 12.9.1 on x64 or 13.4.2 on ARM64,
runs the host CTest subset, and
writes a ZIP and checksum to `build/release-windows/dist/`. The extracted
Windows check also exercises Unicode paths, real key generation, Ctrl-Break,
resume, and publication failure. CI runs it with toolkit libraries removed
from `PATH` and checks the executable's CPU architecture. The ARM64 build
uses NVIDIA's checksum-verified component archives and includes every GPU
architecture reported by its compiler. Windows GPU plotting and spill behavior need qualification on
Windows hardware before the archive is advertised for those devices.
The Windows build uses native Perl to build static OpenSSL 3 libraries.
For affected CUDA 12.x headers, CMake applies NVIDIA's
[64-bit PTX operand fix](https://github.com/NVIDIA/cccl/commit/270f4100dceeb6345f74fd374695e78bb0a48082)
to a build-local copy. The private build inventory records the backport.

PR and manual runs retain both platforms' archives as workflow artifacts.
Keep the version in `Cargo.toml`, `Cargo.lock`, and `CMakeLists.txt` identical
on `main` and `cuda-only`. Tag `main` as `vVERSION` and native CUDA as
`vVERSION-cuda-only`, and push both tags together. The CUDA tag identifies
its source revision; both workflows attach their archives to the same
`vVERSION` draft release. Publish after both backends' Linux and Windows
archives and checksums are present and the extracted archives have been
qualified on the supported GPUs. Do not rebuild between qualification and
publication.

## Reissue a published version

To reissue a published version, run the full `Binary release` workflow
manually at each candidate commit and qualify the retained archives before
moving either tag. This also applies when the release has
been converted back to a draft. On an existing tag update, the workflow
requires one successful manual run at the tagged commit with the Linux and
Windows packages and qualification tools for both host architectures. It
skips rebuilding and attaching files when that check passes. Replace the
release archives and checksums with the exact qualified files. A draft that
has never been published follows the normal tag build and attachment flow.

The workflow runs host tests and tests the extracted archive on Ubuntu 22.04
without a GPU toolkit. Run `scripts/test/release.py ARCHIVE.tar.gz` to repeat
the archive, CPU plotting and full-proof checks.

The Linux archive runs grouped plotting, farm policy and protected replotting
in separate phases. The replot tests use live worker capacity. To repeat just
that phase, use the extracted binary and an existing scratch directory.

```bash
python3 scripts/test/group-cli.py /path/to/xchplot2 --suite replot --scratch /path/to/scratch
```

On a CUDA host, use the exact
archive and its adjacent `.sha256` with the original build or the matching
`qualification-PLATFORM-ARCH` Actions artifact. Extract the latter's tarball
and pass its directory as the build argument. It contains the test
executables, CTest inventory, GPU probe, and `candidate.sha256` identifying
the archive and its private build inventory.

```bash
python3 scripts/test/gpu-ci.py build/release --backend cuda --suite correctness \
    --archive build/release/dist/ARCHIVE.tar.gz --scratch /scratch --logs /tmp/release-cuda
```

Use the same command on Windows with paths to the matching tools, ZIP, logs
and scratch directory. The correctness suite verifies k=22 and k=28 against
the CPU reference and checks full proofs. Run the memory-limit suites on
an isolated supported GPU. Keep qualification results and detailed logs in
local records or CI artifacts.

[Contributor guide](../../CONTRIBUTING.md)
