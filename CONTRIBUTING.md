# Contribute to xchplot2

<a name="contributing-to-xchplot2"></a>

Both builds use the same checkout. Check SYCL and native CUDA when changing
the CLI, farm policy, saved jobs or plot formats.

| Change | Start with |
|---|---|
| CLI parsing, defaults or host policy | [Host tests](#building-and-running-tests) and actual `--help` output |
| GPU kernels, encoding or output format | [Reference parity and full proofs](#check-proofs-and-publication) on the target backend |
| Group construction, storage or compute | [Construction and recovery tests](#building-and-running-tests) and the saved-state compatibility rules |
| App, controller and mobile clients | [Build the app and run its tests](gui/README.md) · [Design and access rules](guides/development/gui.md) |
| Documentation | [Link and example checks](#documentation-checks) |
| Release packaging | [Build and qualify a release](guides/development/releases.md) |

## Building and running tests

Install the [build dependencies](INSTALL.md#cmake) for the selected backend, then configure and
build all CMake targets:

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

This uses SYCL. For native CUDA, use a second build directory and pass
`-DXCHPLOT2_BACKEND=cuda -DCMAKE_CUDA_ARCHITECTURES=native` when configuring.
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

### Check a worker from another build

Use two Linux executables to test a mixed pool over loopback. Install the
`openssl` command for the direct compute test. The first build runs that
test and the brokers. The second runs the automatically enrolled worker.
For example, run the SYCL build with a native CUDA worker, then swap paths
to check the other direction.

```bash
python3 scripts/test/group-cli.py /path/to/sycl/xchplot2 --suite compute \
    --worker-binary /path/to/cuda/xchplot2
```

The pool test uses CPU plotting. It checks late joins, sharing one worker
between two brokers, worker replacement, local fallback and plot contents.
Omit `--worker-binary` to use the same executable for every role.

### Test paid orders without a wallet

Run `xchplot2 market demo` to check the local order and proof paths.
To check deposits, undo, receipts, cancellations and refunds against Chia's
SpendSim, use Linux with Python 3.12 and `script` from util-linux.
From the repository root, run the following in a virtual environment.

```bash
python -m pip install chia-blockchain==2.7.6 clvm_tools_rs==0.4.0 pytest-asyncio==1.5.0
python scripts/test/market-simulator.py /path/to/xchplot2
```

The test uses temporary profiles, loopback and simulated coins. It checks
network fees and change for test XCH and CAT orders and verifies that
local, volunteer and hired workers can contribute to a live farm.
It recompiles the payment puzzles in `tools/market/` and compares them with their
embedded `.hex` files. Add `--k28` for full-size CPU deliveries to both
a standalone buyer and a running `fill` using Testnet11 constants.
The simulator never connects to your Chia node.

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

When changing saved data, update the identity that describes what a reader
must understand.

| Change | Identity to review |
|---|---|
| Canonical member bytes | Plot format, batch format, worker generation identity and signed compute offer |
| Saved policy or plan format | Plan schema |
| Farming assessment rules | Farming model |
| Owner or seed derivation, family and collection schedules, group keys | Key derivation |
| Construction checkpoint | Format, algorithm and native representation |

Keep compatible plan bytes, parent digests and producer build records intact.
New records can cross builds when their compatibility identities and numeric
representations agree. Legacy plans and checkpoints retain their original
exact-build requirement even after a compatible reader saves them again.
Test interrupted construction across builds and compare the completed
output with the pinned CPU reference.

Keep the format in [PlotParameters.hpp](src/host/PlotParameters.hpp)
and the [market terms](tools/market/terms.rs) in sync. The desktop
resource check compares them before accepting paid work. Plan schemas
3–13, unlabelled reader measurements and signed offers without a
format always mean `pos2-1.0`. Preserve that meaning and the original
signed bytes when changing the default. Schema 14 names the plot format
separately from the saved farming policy.

### Preserve compute membership and recovery

Check [ComputeCompatibility.cpp](src/host/ComputeCompatibility.cpp) for both builds. Change `pool::protocol_version` when the wire format changes.
The task identity covers task semantics, the generation identity covers
canonical output and the representation identity covers packed fields.
Change the codec identity when encoding or joining chunks changes.
Generation also depends on the codec because a worker can encode its
contribution before sending it.

The broker negotiates supported tasks and resource grants separately.
The compatibility fixture links different producers, checks generation
and codec parity, and tests rejection of incompatible leases.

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

Both hashes must match the [pinned k28 digest](scripts/test/release.py).
The k18 and k22 checks use the same parameters with the smaller size.
If a check fails, verify the CPU reference independently before changing
any expected digest. Keep the existing fixtures and benchmarks when adding
a new format. Use a tier and spill configuration appropriate to the changed
path, and a real disk with `--temp-dir` for spill checks. These synthetic
fixtures are not farmable plots.

## Documentation checks

README is the quickstart. Keep install recipes in `INSTALL.md`, command lookup in `REFERENCE.md`, and operating procedures in the linked `guides/` chapters. `BENCHMARKS.md` points to dated measurements with their hardware, format, sample count, warmup, units and output conditions. Preserve the differences between SYCL and native CUDA, including spill support and memory budgets.

When you move a section, update incoming links and retain entry headings people use as bookmarks. The `docs/` directory contains ignored local material. Publish only maintained guide content. Keep troubleshooting logs and qualification results in local records or CI artifacts.

```bash
python3 scripts/test/docs.py --self-test
python3 scripts/test/docs.py
```

The second command checks tracked Markdown files and their local links. Stage new guides before running it. Verify the commands in changed examples against the relevant installed commands.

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

Keep shared user-facing behavior consistent across the two builds.
For a backend change, identify the devices and tiers you tested and any
untested paths. Include the plot size, strength and comparison settings
when reporting a performance improvement.

## Reporting bugs

Follow [the private reporting instructions](SECURITY.md) for security
issues. For other bugs, include the details below. Redact seeds, invitations,
credentials and plot memos from commands and logs.

- Exact command line and the full stderr output.
- GPU vendor + model + VRAM (`nvidia-smi -L` / `rocminfo | grep gfx`).
- Build flavor: container (service name and `--amd-target` or `--cuda-arch`),
  native `scripts/install-deps.sh`, or `cargo install`.
- Whether parity tests pass on your build.

## Architecture

[CMake](CMakeLists.txt) selects the SYCL implementation by default.
[Native CUDA](backends/cuda/Build.cmake) has a separate toolchain and
device sources under `backends/cuda`. Both use the same CLI, farm policy,
CPU plotting, storage and recovery code. [Group targets](cmake/GroupTargets.cmake)
wire each implementation to the same controller and compute protocols.
Keep SYCL headers and runtime dependencies out of the native CUDA build.

| Follow this operation | Start here | What to check |
|---|---|---|
| Choose a layout and forecast a fill | `GroupFarming`, `GroupFillForecast`, `GroupPolicy` | Admission, pacing and estimates when measurements are missing |
| Fill or replot drives | `GroupPlotter`, `GroupFarmReplotSources`, `GroupFarmMigration` | Space, replacement readiness and retirement order |
| Resume after interruption | `GroupFarmState`, `GroupFile`, `BatchManifest` | Identity, ownership, durable checkpoints and missing drives |
| Distribute work | `ComputeSession`, `ComputePool`, `ComputeWorker` | Membership, leases, resource grants and worker loss |
| Generate members on CPU | `CpuTables`, `CpuTableStorage`, `CpuPlotMemory` | Memory limits and agreement with the CPU reference |
| Generate members on GPU | `GroupGpu`, `GpuPipeline`, `GpuBufferPool` and kernels in `src/gpu/` | Tier selection, device limits and buffer reuse |
| Publish and verify files | `BatchPlotter`, `PlotFileWriterParallel` and [directory verification](tools/xchplot2/verify_directory.hpp) | Writer queues, file visibility and proof checks |
| Report job state | `GroupDashboard`, `GroupDashboardFeed`, `GroupDashboardWeb` | Live and attached views, waiting states and missing telemetry |

The named components live in `src/host/`. Start with [the CLI](tools/xchplot2/cli.cpp)
for command handling. The [Rust interface](keygen-rs/src/lib.rs) checks inputs.
[Plot identity](keygen-rs/src/plot_identity.rs) defines the testnet11 key,
group ID, member ID and memo rules used by plotting and recovery.
The [host and parity tests](#building-and-running-tests) live in
`tools/parity/`.

Memory responsibilities are split between [VramBudget.hpp](src/host/VramBudget.hpp)
for base tier peaks, `GpuBufferPool` for backend allocation requirements,
and `BatchPlotter` for worker admission and host spill policy. Each worker
must fit its own budget. Keep the driver watchdog and allocation accounting
consistent. Measure physical VRAM separately from allocation traces.

Pool buffers persist across plots. Streaming tiers progressively tile work
and keep more intermediate data on the host. Pinned scratch can be reused
only after its previous consumer is finished. Writer/drain queues bound
the number of in-flight plots and prevent early buffer reuse.

The user-facing tier models are in [hardware requirements](guides/hardware.md#memory-requirements).
Measured throughput and memory use are in
[BENCHMARKS.md](BENCHMARKS.md).

For graphical clients, follow the [xchplot2 GUI plan](guides/development/gui.md).
It covers native launchers, controller ownership, farm permissions and
feature parity with the CLI.

For work on constrained devices, see the [mobile design proposal](guides/development/mobile.md),
the [CPU memory study](guides/development/cpu-memory.md) and
the [GPU memory layouts](guides/development/gpu-memory.md).

## CI workflows

[Run and interpret CI checks](guides/development/ci.md#ci-workflows).

## Install CI

[Run and interpret Install CI checks](guides/development/ci.md#install-ci).

## GPU CI

[Run and interpret GPU CI checks](guides/development/ci.md#gpu-ci).

## Binary releases

[Build, verify and package a release](guides/development/releases.md).
