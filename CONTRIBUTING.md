# Contribute to xchplot2

<a name="contributing-to-xchplot2"></a>

Use the target branch’s build and tests to check a change before submitting it. `main` carries the SYCL implementation. `cuda-only` carries native CUDA. Check both branches when changing shared plot formats, CLI behavior, saved jobs or documentation.

| Change | Start with |
|---|---|
| CLI parsing, defaults or host policy | [Host tests](#building-and-running-tests) and actual `--help` output |
| GPU kernels, encoding or output format | [Reference parity and full proofs](#check-proofs-and-publication) on the target backend |
| Group construction, storage or compute | [Construction and recovery tests](#building-and-running-tests) and the saved-state compatibility rules |
| Documentation | [Link, example and branch checks](#documentation-checks) |
| Release packaging | [Build and qualify a release](guides/development/releases.md) |

## Building and running tests

Install the branch's [build dependencies](INSTALL.md), then configure and
build all CMake targets:

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

The full test set requires the matching GPU backend. For host checks with
no GPU or GPU toolchain, configure the host-only CMake targets:

```bash
cmake -B build-host -S . -DXCHPLOT2_HOST_TESTS_ONLY=ON
cmake --build build-host --parallel
ctest --test-dir build-host --output-on-failure
```

`scripts/test/host-tests.sh` runs these same targets in a temporary build
and accepts `thread` or `address` for sanitizer runs.
`xchplot2 parity-check --dir build/tools/parity` runs the available
`*_parity` and `*_test` executables and reports each failure's output.

### Run construction and compute tests

Construction and compute fixtures use the same CMake test definitions in the
independent CPU reference build. They need a C++20 compiler, CMake, Git, Cargo,
and OpenSSL 3 development headers; no GPU toolchain is required:

```bash
cmake -S contrib/pos2-reference -B build-reference-tests -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=ON -DXCHPLOT2_BUILD_GROUP_POOL=ON
cmake --build build-reference-tests --parallel 2
ctest --test-dir build-reference-tests --output-on-failure --no-tests=error --timeout 900
```

This Linux suite covers construction, crash recovery, cross-build checkpoints,
compute admission, and authenticated loopback worker/membership operations.

### Check Windows share identity

To test Windows storage with a separate SMB login, map a writable share as
`Q:` and create an empty test directory there. Run these commands from the
directory containing the test executables. Supply the same directory by both
names and use a Windows account with a private, writable `%LOCALAPPDATA%`.

```powershell
.\group_file_test.exe --smb-destination 'Q:\empty'
.\group_farm_metadata_test.exe --smb-destination 'Q:\empty' '\\server\share\empty'
```

The first test publishes a file and checks its permissions. The second starts
a farm through one name and reopens its private records through the other.

### Check proofs and publication

The parity binaries under `tools/parity/` are the correctness gate:

- AES, Xs, T1, T2, and T3 tests check agreement with pos2-chip's CPU reference.
- `gpu_solver_filter_parity` compares ordered candidates and hashes with the CPU solver at k=18, k=22, and k=28.
- Backend-specific sort and bucket tests cover vendor kernels and scratch.
- `plot_file_parity` covers the writer/reader round-trip.
- Host tests cover memory budgets, spill storage, recovery, and reporting.

### Preserve saved-job compatibility

Farming plan compatibility uses its schema, farming model and key-derivation
identities with matching numeric representation; the
recorded source build is provenance for new plans. Bump the schema for
incompatible saved-policy or plan-format changes,
the model identity when assessment semantics change, and the key-derivation
identity when owner/seed derivation, family/collection schedules or group-key
derivation changes. Keep existing plan bytes and parent digests stable when
loading compatible records. New construction checkpoints use explicit format,
algorithm and native-representation identities; bump the affected identity when
its recovery contract changes. Retain the original producer build as provenance.
Cross-build recovery fixtures must cover interrupted construction and compare
completed output with the pinned CPU reference. Legacy plans and checkpoints
retain their original exact-build requirement, including after a compatible
reader saves them again.

### Preserve compute membership and recovery

Compute compatibility uses explicit identities in
`src/host/ComputeCompatibility.cpp`. Bump `pool::protocol_version` for wire-format
changes, the task identity for task semantics, the generation identity for
canonical CPU/GPU output, the codec identity for chunk encoding/join behavior,
and the representation identity for packed-field interpretation. Generation
also depends on the codec contract because it can produce coencoded
contributions. Source hashes identify producer provenance, not eligibility;
resource profiles and supported task kinds are negotiated separately. The
compatibility fixture independently links differing producer/contract variants,
checks real generation/codec parity, and rejects incompatible leases.

### Compare kernel and format changes

Kernel, sort, and plot-format changes must pass parity at k=22 and k=28.
Output bytes must remain identical to the pinned CPU reference. The
[GPU suites](guides/development/ci.md#gpu-ci) cover tiers, spill variants, and capacity boundaries;
passing a build or a software cap does not certify other physical hardware.

After a functional change, spot-check a real output with full proofs:

```bash
xchplot2 verify /path/to/output.gplot --full --trials 100
```

Default `verify` samples quality chains. `--full` also reconstructs and
validates full proofs. If the sample is inconclusive, increase `--trials`
and retry. Use a matching CPU output for byte parity. For example,
this synthetic group fixture uses the same ID, memo, and plot parameters:

```bash
GROUP_ID=$(printf 'ab%.0s' {1..32})
MEMO=$(printf '00%.0s' {1..112})
xchplot2 test 28 "$GROUP_ID" 2 0 0 -m "$MEMO" -o ref -N ref.gplot
printf '28 2 0 0 gplot-v2 %s %s out gpu.gplot\n' "$GROUP_ID" "$MEMO" > m.tsv
xchplot2 batch m.tsv --tier tiny
sha256sum ref/ref.gplot out/gpu.gplot
```

The hashes must match. Use a tier and spill configuration appropriate to
the changed path, and a real disk with `--temp-dir` for spill checks.
These synthetic fixtures are not farmable plots.

## Documentation checks

README is the quickstart. Keep install recipes in `INSTALL.md`, command lookup in `REFERENCE.md`, and operating procedures in the linked `guides/` chapters. `BENCHMARKS.md` points to dated measurements with their hardware, format, sample count, warmup, units and output conditions. Preserve the differences between SYCL and native CUDA, including spill support and memory budgets.

When you move a section, update incoming links and retain entry headings people use as bookmarks. The `docs/` directory contains ignored local material. Publish only maintained guide content. Keep troubleshooting logs and qualification results in local records or CI artifacts.

```bash
python3 scripts/test/docs.py --self-test
python3 scripts/test/docs.py
```

The second command checks tracked Markdown files and their local links. Stage new guides before running it. Verify the commands in changed examples against the target branch’s CLI.

## Scope of changes

- Select storage operations by the capabilities of the mounted filesystem.
  Use a safe fallback when an optimization such as preallocation is unavailable.
  If an operation cannot preserve an existing plot, a private key, or recoverable
  state, leave the data intact and tell the user which path or option to change.
  Exercise interruption and resume when changing how files are published.
- Keep unrelated refactors out of correctness or performance commits.
- Performance changes should cite before/after numbers on a named GPU
  at a specified `k`.
- Document new runtime flags in command help and the
  [plotting controls](guides/configuration.md#plotting-controls).

## Commit style

Short imperative subjects, lowercase scope prefix, no trailing period:

```text
gpu: split xs-sort keys_a to d_storage tail — drops pool VRAM min ~1.3 GB
docs: tighten streaming peak (~7.3 GB measured), add AMD row
CMakeLists: re-enable -O3 for SYCL TUs
```

Body paragraphs explain *why* (what invariant was wrong, what the
measurement was, what alternative was considered and why it was
rejected). The *what* is in the diff.

## PRs

The `main` branch carries the SYCL/AdaptiveCpp port; the
[`cuda-only`](https://github.com/Jsewill/xchplot2/tree/cuda-only)
branch is the original CUDA-only path, preserved as the most-tested
NVIDIA configuration. A PR that only helps NVIDIA may still land on
`main`, but don't regress parity on AMD (`gfx1031`) along the way.

## Reporting bugs

Open an issue with:

- Exact command line and the full stderr output.
- GPU vendor + model + VRAM (`nvidia-smi -L` / `rocminfo | grep gfx`).
- Build flavor: container (service name and `--amd-target` or `--cuda-arch`),
  native `scripts/install-deps.sh`, or `cargo install`.
- Whether parity tests pass on your build.

## Architecture

```text
src/gpu/                  GPU kernels and sort backends
src/host/
├── GpuPipeline           Xs → T1 → T2 → T3 orchestration
├── GpuBufferPool         persistent device buffers and host drain slots
├── CpuTables / CpuPlotMemory   native CPU member generation and RAM admission
├── BatchPlotter          workers, memory admission, and writer queues
├── BatchManifest         saved identities and recovery manifests
├── GroupPlotter          group construction, drive scheduling and recovery
├── GroupFarming          farming layout and admission model
├── ComputePool/Worker    broker leases and globally bounded executors
├── ComputeSession        automatic job services and saved pool membership
├── ComputeIdentity       enrollment, signed membership policy and renewal
├── GroupFile             native allocation, positioned I/O and recovery locks
└── PlotFileWriterParallel  CPU reference boundary, writer, and verification
tools/xchplot2/           CLI and shell completions
tools/parity/             parity and host tests
keygen-rs/                BLS key derivation, plot IDs, and memo encoding
```

Memory responsibilities are split between [VramBudget.hpp](src/host/VramBudget.hpp)
for base tier peaks, `GpuBufferPool` for backend allocation requirements,
and `BatchPlotter` for worker admission and host spill policy. Each worker
must fit its own budget. Keep the driver watchdog and allocation accounting
consistent; an allocation trace alone is not a physical VRAM measurement.

Pool buffers persist across plots. Streaming tiers progressively tile work
and keep more intermediate data on the host. Pinned scratch can be reused
only after its previous consumer is finished. Writer/drain queues bound
the number of in-flight plots and prevent early buffer reuse.

The user-facing tier models are in [REFERENCE.md](guides/hardware.md#memory-requirements).
Measured throughput and memory use are in
[BENCHMARKS.md](BENCHMARKS.md).

## CI workflows

[Run and interpret CI workflows checks](guides/development/ci.md#ci-workflows).

## Install CI

[Run and interpret Install CI checks](guides/development/ci.md#install-ci).

## GPU CI

[Run and interpret GPU CI checks](guides/development/ci.md#gpu-ci).

## Binary releases

[Build, verify and package a release](guides/development/releases.md).
