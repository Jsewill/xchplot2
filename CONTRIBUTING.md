# Contributing to xchplot2

Thanks for taking the time. A few notes to keep review loops short.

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

Construction and compute fixtures use the same CMake test definitions in the
independent CPU reference build. They need a C++20 compiler, CMake, Git, Cargo,
and OpenSSL 3 development headers; no GPU toolchain is required:

```bash
cmake -S contrib/pos2-pr118 -B build-group-tests -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=ON -DXCHPLOT2_BUILD_GROUP_POOL=ON
cmake --build build-group-tests --parallel 2
ctest --test-dir build-group-tests --output-on-failure --no-tests=error --timeout 900
```

This Linux suite covers construction, crash recovery, cross-build checkpoints,
compute admission, and authenticated loopback worker/membership operations.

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

The parity binaries under `tools/parity/` are the correctness gate:

- AES, Xs, T1, T2, and T3 tests check agreement with pos2-chip's CPU reference.
- Backend-specific sort and bucket tests cover vendor kernels and scratch.
- `plot_file_parity` covers the writer/reader round-trip.
- Host tests cover memory budgets, spill storage, recovery, and reporting.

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

Kernel, sort, and plot-format changes must pass parity at k=22 and k=28.
Output bytes must remain identical to the pinned CPU reference. The
[GPU suites](#gpu-ci) cover tiers, spill variants, and capacity boundaries;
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

The user-facing tier models are in [REFERENCE.md](REFERENCE.md#memory-requirements).
Measured throughput and memory use are in
[BENCHMARKS.md](BENCHMARKS.md).

## CI workflows

Keep each workflow focused on its own checks:

| Workflow | Purpose |
| --- | --- |
| `Repository lint` | Workflow syntax, spelling, Markdown, and local documentation links |
| `CI` | Shell and container lint, Rust, host C++ tests with sanitizers, CPU construction and compute tests, Python harness checks, and container-installer fixtures |
| `arch-matrix` | Compile sm_86 and sm_89 together with CUDA 13 and sm_120 with CUDA 12.9. The installation containers cover sm_61 and sm_75. |
| `install-matrix` | Fresh dependency installation, complete Cargo/CMake builds, installed CLI tests, and production container builds |
| `Binary release` | Package and test Linux and Windows archives on both host architectures |
| `GPU hardware` | Execute correctness and memory suites on the trusted GPU fleet |

Repository lint checks every PR and `main` push, including deletions and
renames that could break local links. Dependabot groups its spelling,
Markdown, and workflow linter updates in one weekly PR per target branch
when updates are available. Dependabot also checks the release Rust version
on both branches. A change to that pin runs all four archive checks.
Build workflows select jobs by their inputs.
Release PRs select Linux and Windows builds separately. Manual dispatch runs
all checks for the selected workflow, subject to its platform, architecture
or suite inputs. Scheduled installation checks and new tag release builds run
their full matrices.
CI and installation workflows keep each push run because their job filters
cover only that push. Their PR and manual runs, and architecture workflow
runs, cancel older runs for the same event and ref. Release builds cancel
superseded PR runs only; running tag and manual release builds are not cancelled.
GPU execution remains separate from hosted build and CPU checks.
Update path filters when adding a build input or a script called by a workflow.
For workflows with job filters, update both the workflow trigger and the
`changes` job. Keep test fixtures scoped to the jobs that build or run them.

## Install CI

`install-matrix` runs the dependency installer on fresh OS images, followed
by `cargo install --path . --locked`, a complete CMake CLI build, and the
existing CPU-safe plot/proof tests. It checks that the requested AdaptiveCpp
backend exists and that Intel's SPIR-V translator runs. No installed
toolchains are restored from cache in these jobs. Runtime checks select the
OpenMP backend because hosted runners have no GPU drivers or devices.

| Platform | NVIDIA | AMD | Intel |
| --- | --- | --- | --- |
| Ubuntu 24.04 | Yes | Yes | Yes |
| Debian 13 | Yes | Yes | No compute-runtime package in stable or backports |
| Fedora 44 | Yes | Yes | Yes |
| Arch rolling | Yes | Yes | Yes |
| Ubuntu 24.04 on WSL2 / Windows Server 2025 | Yes | Yes | Yes |

The same check is runnable locally with
`bash scripts/test/native-install.sh nvidia` (or `amd` / `intel`). It installs
system packages and builds AdaptiveCpp, just like the public installer.
Additional Fedora AMD and Ubuntu NVIDIA/Intel jobs pass `--no-acpp` and
exercise Cargo's automatic AdaptiveCpp build and install to `~/.local`.
Both the installed Cargo executable and the CMake executable run
`scripts/test/recovery.py`: real CPU plots interrupted by Linux SIGINT and
SIGTERM, saved manifest and completed-file preservation on resume, forced
publication failure, partial cleanup, and full proofs. Windows uses the same
harness with Ctrl-Break and keeps its Unicode benchmark checks.

On PRs and `main` pushes, application changes, including `keygen-rs` dependency
updates, run one clean Ubuntu 24.04 NVIDIA install. A keygen dependency PR
also runs Rust tests and checks the Linux and Windows release archives on
x86-64 and Arm64. Installer changes exercise every native and WSL install in
the table, including the three Cargo toolchain bootstrap cases. Changes to
the build system or its toolchains also rebuild the five production containers.
GPU source changes exercise those containers alongside the representative
install. Changes to the Containerfile, Compose services or build helper run
the container matrix. The CPU lane uses the Compose entrypoint to generate a
plot, verify full proofs and reopen saved compute settings in a fresh container.
Weekly and manual runs cover all installs and containers. The
[binary release job](#binary-releases) checks native Windows separately.

The native Ubuntu NVIDIA install runs `scripts/test/group-cli.py --automatic-compute`
and `scripts/test/compute-cli.py` with the Cargo binary. Its WSL counterpart
uses `--full-cmake` to run those suites with the CMake binary. Other installs
use `native-install.sh VENDOR --smoke`
to check the backend, parity, interrupted plots, recovery and full proofs.
The grouped suite covers read-only plans, all construction engines' crash
recovery, saved enrollment, several brokers sharing a worker, worker
replacement and broker outages. The compute suite checks authenticated status,
pause/drain/resume, renewal, revocation and background service commands.
The compute fixtures cover first-time LAN pairing through a dedicated broker,
CLI and dashboard approval, and adding an independent pool to a queued fill.
They verify completed plots with full proofs and exercise continued work when
a pool leaves.
Linux service checks use an isolated test manager. Native Windows archive
checks run the same suites on NTFS, including a temporary Task Scheduler task
with `--service-manager`; the harness removes that task before returning.
After building the binaries, the install and archive checks run each selected
CLI suite and report their failures together.
The same flag exercises a temporary systemd user service on Linux when a
user manager is available.
Discovery checks use loopback multicast and do not qualify a physical LAN.

For network changes, `scripts/test/compute-network-test.py` checks the
qualification harness, then run:

```bash
python3 scripts/test/compute-network.py /path/to/xchplot2 --logs /path/to/logs
```

This requires Linux user/network namespaces, `ip`, `nft`, `unshare` and
`nsenter`. It tests IPv4/IPv6, multiple interfaces, routed dedicated brokers,
firewall interruption and address changes inside disposable namespaces.
`--hosts hosts.json` instead uses explicitly supplied SSH hosts; the script's
header documents the host configuration and existing runtime requirements.
SSH-host checks do not change their network or firewall settings. Keep
namespace, forwarded SSH and direct physical LAN results distinct.

These are build and install checks, not GPU driver or hardware certification.
Hosted WSL2 jobs also lack GPUs; actual WSL GPU support depends on the card
and its Windows driver. Vendor kernel execution and production plotting use
the GPU suites below.

Apple Silicon qualification is pending. On a Mac with the experimental
AdaptiveCpp Metal backend, build the generic SYCL target, check the matching
kernels against the CPU reference, then generate and verify a full plot
member. Record peak unified memory and time per completed member.
The upstream build requirements are in the
[AdaptiveCpp Metal guide](https://github.com/AdaptiveCpp/AdaptiveCpp/blob/develop/doc/install-metal.md).

## GPU CI

Hosted PR jobs lint and build without GPU hardware. `GPU hardware` runs only
on trusted `main` / `cuda-only` pushes, schedules, and manual dispatches:

Register runners and set `GPU_CORRECTNESS_MATRIX` to the installed fleet before
setting the Actions repository variable `GPU_RUNNERS_READY` to `true`.
That enables automatic push and daily runs. Pushes test the changed branch
only; schedules and manual dispatch can also test other configured refs.
Without a correctness matrix,
the original NVIDIA, AMD, Intel, and `cuda-only` lanes remain the default.
Automatic weekly physical runs additionally require `GPU_PHYSICAL_MATRIX`;
manual physical dispatch retains the default matrix below. Until readiness
is enabled, automatic GPU jobs are skipped. Manual dispatch requires matching
runners.

| Suite | When | Checks |
| --- | --- | --- |
| `quick` | Branch pushes and manual runs | CTest cases for the selected backend, then k=18 CPU byte parity and 100 full-proof challenges for every tier and disk-spill variant |
| `correctness` | Manual runs on a shared GPU | CTest cases for the selected backend, then k=28 CPU byte parity and full proofs for every tier and spill variant, with the production VRAM caps |
| `vram` | Daily, 04:17 UTC; manual | Quick CTest tests, three k=28 plots at each tier's budget, rejection 1 MiB below it, then k=28 CPU byte parity and full proofs for every tier and spill variant |
| `physical` | Sunday, 07:47 UTC; manual | Actual 2/4/6/8 GiB capacity, every k=28 tier that fits, plus three uncapped auto-tier plots with full-proof verification |

`quick` and `correctness` record device-wide memory measurements as diagnostics.
Other applications can change those counters, so they do not establish the
plotter's memory use on a shared GPU. Allocation and admission guards remain
active. `vram` and `physical` enforce the device-wide memory assertion and
require an isolated GPU; the summary records which policy ran. A correctness
pass does not qualify memory usage.

Integrated GPUs with shared host memory can run `quick` and `correctness`
on backends supported by automatic dispatch when their capacity permits.
The suite declines integrated Intel Level Zero before kernel execution.
Shared-memory counters include CPU and cache activity. The `vram` and
`physical` suites require verified dedicated memory. If the probe reports
`memory_kind=unknown`, use `quick` or `correctness`. The `physical` suite
also checks the device's actual capacity.

Every suite also compares three k=18 raw-member vectors against CPU output on each
selected tier and spill variant. Strength 3 uses an all-`ff` group ID, maximum
index/collection (65535/255), and a patterned 255-byte memo. Strength 4 uses a
group ID containing bytes `00` through `1f` and index/collection 1/1. Strength 9
exercises the smaller match index required at this test size. Each path must
report positive solved full proofs. The summary records vector parameters,
reference hashes, and proof counts. Production k=28 checks and original log
names remain intact. The baseline writes an official single-member `.gplot`; the boundary
vectors write temporary raw-v2 members. PoS2 1.0 removes testnet-specific
proof parameters.

On the SYCL build, `quick`, `correctness` and the daily `vram` suite also
run a grouped GPU batch containing strengths 2 and 3. Each output must
match its CPU reference byte for byte and yield a positive full-proof count.
The daily case uses the production k=28 size for both rows.

Archive runs of `correctness`, `vram`, and `physical` also compare k=22 group
files to the CPU reference and validate full proofs on each selected path.
Archive `correctness` records tiers exceeding the device's total capacity
and requires enough free memory to test every tier it can support.
CUDA lanes run native CUDA and portable parity tests. HIP, Level Zero, and
OpenCL lanes run the portable tests and select their backend explicitly.

By default, the default branch schedules both `main` and `cuda-only`, because
[GitHub schedules run only on the default branch](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule).
Pushes to `cuda-only` also run that branch's quick suite directly.
A configured fleet matrix can narrow this coverage. Both branches must contain
the GPU CI changes before enabling a schedule that tests both.

The SYCL branch tests five tiers and four disk variants. Native CUDA tests
four tiers, Compact's spill engine, and Minimal's file mappings; native Tiny
cannot spill its GPU-visible host tables.

Provide Linux x64 self-hosted runners with these additional labels:

| Label | Hardware / toolchain |
| --- | --- |
| `gpu-cuda` | NVIDIA, CUDA toolkit, AdaptiveCpp with its CUDA backend; enough free VRAM for every k=28 tier |
| `gpu-hip` | AMD, ROCm, AdaptiveCpp with its HIP backend; enough free VRAM for every k=28 tier |
| `gpu-level-zero` | Intel, Level Zero runtime and Sysman, AdaptiveCpp with its Level Zero backend and LLVM SPIR-V translator; enough free VRAM for every k=28 tier |
| `gpu-cuda-2gb`, `gpu-cuda-4gb`, `gpu-cuda-6gb`, `gpu-cuda-8gb` | Physical NVIDIA cards with those capacities; use CUDA 12.9 for Pascal cards |
| `gpu-hip-4gb`, `gpu-level-zero-8gb` | Physical 4 GiB AMD and 8 GiB Intel cards with the same vendor toolchains as above |

The default physical matrix covers these four NVIDIA capacities plus AMD 4 GiB
and Intel 8 GiB on `main`, and all four NVIDIA capacities on `cuda-only`.
Set `GPU_PHYSICAL_MATRIX` to the installed fleet to enable weekly physical
runs, including AMD and Intel:

```json
{"include":[{"backend":"cuda","ref":"main","runner":"my-2gb-nvidia","vram_mib":2048},{"backend":"hip","ref":"main","runner":"my-4gb-amd","vram_mib":4096},{"backend":"level_zero","ref":"main","runner":"my-8gb-intel","vram_mib":8192},{"backend":"cuda","ref":"cuda-only","runner":"my-2gb-nvidia","vram_mib":2048}]}
```

Keep entries for the capacities and vendors you intend to certify. Missing
runner labels leave jobs queued; no GPU or a wrong backend fails the job.
Physical capacity comes from the device inventory, so a software-capped 24 GiB
GPU cannot pass a 2 GiB lane. The lane requires enough free VRAM for every
k=28 tier that fits the card's physical capacity. A card with no fitting
tier fails.

Install the project's build dependencies before registering runners: CMake
3.24+, a supported C++ compiler, Rust, Python 3.11+, and the matching GPU
toolchain. `scripts/install-deps.sh --gpu nvidia|amd|intel` covers the SYCL
build; follow [INSTALL.md](INSTALL.md) for vendor driver setup. Pin runner images and
toolchain versions, and update them deliberately. Put custom toolchain paths
in the runner service environment (`PATH`, `CMAKE_PREFIX_PATH`, `CUDACXX`,
`CXX`, `CUDAHOSTCXX`, `LD_LIBRARY_PATH` as needed).

Use dedicated ephemeral runners with one visible GPU per job and sufficient
host RAM and fast scratch storage; 64 GiB host RAM and 40 GiB scratch are a
useful starting point for the k=28 suites. Configure device visibility in the
runner environment (`CUDA_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES`, or
`ZE_AFFINITY_MASK`). Jobs set the AdaptiveCpp backend mask themselves and fail
if zero or multiple GPUs remain visible. No PR workflow targets these hosts.
The harness serializes GPU tests per host; other GPU workloads, including a
desktop, can still inflate driver memory measurements.

For a fleet containing only an NVIDIA 24 GiB card with about 32 GiB host RAM,
start with this `GPU_CORRECTNESS_MATRIX` value:

```json
{"include":[{"backend":"cuda","ref":"main","runner":"gpu-cuda","max_host_ram_gib":18}]}
```

This enables NVIDIA `main` coverage only. Add other branches and vendors after
their runner toolchains and hardware pass; leave `GPU_PHYSICAL_MATRIX` unset
until real small cards are installed. Each matrix entry can specify
`max_host_ram_gib`; zero or omission uses the plotter's default host budget.
The explicit budget survives the harness's environment cleanup and applies
to boundary and normal plots; spill cases still use `min`.

On a designated Linux GPU host, download and verify the runner using the
repository's **Settings → Actions → Runners → New self-hosted runner**
instructions. Install it in a separate directory owned by the runner user,
with no personal credentials. For one supervised job, use the fresh
registration token from that page and run from that directory:

```bash
./config.sh --url https://github.com/Jsewill/xchplot2 \
    --token "$RUNNER_REGISTRATION_TOKEN" --unattended --ephemeral \
    --name xchplot2-cuda --labels gpu-cuda --work work
systemd-run --user --unit=xchplot2-gpu-runner --collect --wait --same-dir \
    --property=MemoryMax=22G --property=MemorySwapMax=0 \
    --property=CPUQuota=400% --setenv=CUDA_VISIBLE_DEVICES=0 \
    --setenv=PATH="$PATH" "$PWD/run.sh"
```

The 18 GiB plot budget bounds modelled allocations; the 22 GiB cgroup limit
separately bounds the whole runner and its child processes, with no swap.
Keep `RUNNER_TEMP` on real disk with space for the build and at least 40 GiB
of plotting scratch. The workflow places plots and spills in its isolated
temporary directory. Stop this transient runner with
`systemctl --user stop xchplot2-gpu-runner.service`.

[Ephemeral runners](https://docs.github.com/en/actions/reference/runners/self-hosted-runners#ephemeral-runners-for-autoscaling)
accept one job and automatically deregister. Preserve their `_diag` logs,
then provision a clean runner for the next job. A regular schedule needs that
runner lifecycle supplied by the designated fleet operator; a single launch
does not provide continuing capacity. Confirm a manual `quick` and `vram`
run and retained artifacts before enabling `GPU_RUNNERS_READY`. Each job
still checks its actual backend and capacity, and missing vendors remain
uncertified.

`gpu_ci_info` obtains each k=28 floor from the production backend, including
sort scratch, and records physical/free VRAM and the safety margin. The
boundary script requires a positive driver-reported peak within the allowed
budget, independently of allocator bookkeeping. `--vram-margin SIZE`
remains available for driver/hardware calibration; record why a runner needs
a different value. Other plotting overrides and self-test bypasses are
removed by the harness.

Run the same checks locally after building all CMake targets:

Temporary plots and spill files use the checkout's filesystem by default.
Use `--max-host-ram-gib 18` to budget 18 GiB for boundary and normal tier
plots; explicit spill cases still use `min`. This limits modelled pinned and
anonymous allocations, not total RSS. A container limit can separately bound
total memory use.

On `main`, the `quick` and `correctness` suites also run a single grouped
manifest with strength 2 and strength 3 rows. Each output must match its
CPU reference byte for byte and return full proofs. The quick fixture
changes from k=18 to k=20 in the same manifest. The correctness fixture
uses the production k=28 for both strengths.

Use `--scratch /path/to/disk` to select another existing directory. RAM-backed
filesystems such as tmpfs cannot validate disk spilling and are rejected by
the plotter.

```bash
python3 scripts/test/gpu-ci-test.py
python3 scripts/test/gpu-ci.py build --backend cuda --suite quick --logs /tmp/gpu-quick
python3 scripts/test/gpu-ci.py build --backend cuda --suite correctness --logs /tmp/gpu-correctness
python3 scripts/test/gpu-ci.py build --backend hip --suite vram --logs /tmp/gpu-vram
python3 scripts/test/gpu-ci.py build --backend level_zero --suite physical --physical-vram-mib 8192 --logs /tmp/gpu-physical
```

Actions retain build logs, device inventory, CTest JUnit results, per-tier
boundary/rejection logs, proof logs, and a JSON summary for 14 days. Generated
plots are temporary; byte comparisons and reference hashes are recorded.
Artifact names use the matrix job index so separate runners do not collide;
`revision.txt` records the requested ref, runner label and checked-out commit.
The summary records failed stages, exception messages, and subprocess command
and exit code when available, including archive and inventory failures.
NVIDIA runs additionally retain best-effort driver XML snapshots at suite
start and failure, including process-memory evidence. Watchdog measurements
are sampled device-wide changes in free memory; they cannot attribute memory
to this process, and endpoint snapshots can miss transient external usage.
Use `correctness` on a shared desktop. Reserve strict `vram` and `physical`
qualification for isolated GPUs; retrying until a shared-device counter passes
does not establish memory attribution.

## Pinned testnet farming fixture

`contrib/testnet-farming.patch` targets chia-blockchain commit `39f8bec88`
(2.7.0 Checkpoint Merge). It fixes the v2 service wiring, proof challenge,
and dependency issues present at that revision. This historical fixture targets
the pre-1.0 plot format and cannot farm plots from the current build. It is not
a claim about current upstream support.

```bash
git clone https://github.com/Chia-Network/chia-blockchain
cd chia-blockchain
git checkout 39f8bec88
git apply /path/to/xchplot2/contrib/testnet-farming.patch
```

The patch header explains its changes. The separate
[pos2-chip PR #118 compatibility notes](contrib/pos2-pr118/README.md) record
the current PoS2 1.0 format and the experimental member-index extension.

## Documentation checks

README is the short entry point. Keep installation recipes in `INSTALL.md`,
operating options in `REFERENCE.md`, and dated measurements in `BENCHMARKS.md`.
Document each branch's actual behavior; native CUDA and SYCL have different
memory budgets and spill support. Record GPU, source revision, sample count,
warmup, units, and measurement date with new results. Label older results
whose provenance is incomplete.

Contributor guides describe workflows and acceptance criteria. Keep debugging
sessions, test counts and run-by-run validation results in local records or CI
artifacts. User guides should explain supported behavior, limitations and the
actions readers need to take.

Repository lint checks tracked Markdown and links to local files and section
headings. Run the link check locally with

```bash
python3 scripts/test/docs.py
```

When moving sections, update incoming links and keep the useful README
entry headings. `docs/` is ignored local material; do not publish it as part
of a documentation move.

## Binary releases

Public release notes describe user-visible changes, breaking changes, required
user actions, and material limitations. Link to installation and compatibility
guides instead of repeating them.

Keep test results, qualification records, logs, CI links, build and machine
details, and retry history in local records or CI artifacts. Exclude them from
release notes and release attachments unless explicitly requested. Before
publishing, review the final notes and asset list for relevance to users.

The release workflow builds Linux archives and experimental Windows ZIPs
for x86-64 and ARM64 through the standalone CMake executable and CPack.
The x86-64 Linux image pins Ubuntu 24.04, AdaptiveCpp
25.10, CUDA 12.9.1, ROCm 7.1.1, and LLVM 20, with Level Zero.
Linux and Windows use the same [release Rust version](ci/release/rust-toolchain).
ROCm 7.1.1 provides the LLVM 20 runtime compiler needed by the shared generic
build; the former AMD-only archive used ROCm 6.2 with LLVM 18.
Keep `INSTALL.md` and the archive README in sync with these pins.

Build the Linux archive locally:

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
[rebuild described in INSTALL.md](INSTALL.md#native-install).

Linux archives also include OpenSSL 3 and the mdns license.
Artifacts are written to `build/release-linux/dist/`. `acpp --acpp-deploy`
collects CPU, CUDA, HIP, and ARM64 OpenCL runtime/JIT dependencies; the build
script adds Level Zero, checks the GPU backends, collects license notices, and
makes library paths relative.

PR and manual builds retain workflow artifacts. PRs select platforms by
their changed inputs. Manual builds can select one platform and host
architecture. New tag runs build both architectures on each platform.
Only tag pushes attach archives to a draft release; manual checks against a
tag retain their archives as workflow artifacts.
Keep the version in `Cargo.toml`, `Cargo.lock`, and `CMakeLists.txt` identical
on `main` and `cuda-only`. Tag `main` as `vVERSION` and native CUDA as
`vVERSION-cuda-only`, and push both tags together. The CUDA tag identifies
its source revision; both workflows attach their archives to the same
`vVERSION` draft release. Publish after both backends' Linux and Windows
archives and checksums are present and the extracted archives have been
qualified on the supported GPUs. Do not rebuild between qualification and
publication.

To reissue a published version, run the full `Binary release` workflow
manually at each candidate commit and qualify the retained archives before
moving either tag. This also applies when the release has
been converted back to a draft. On an existing tag update, the workflow
requires one successful manual run at the tagged commit with the Linux and
Windows packages and qualification tools for both host architectures. It
skips rebuilding and attaching files when that check passes. Replace the
release archives and checksums with the exact qualified files. A draft that
has never been published follows the normal tag build and attachment flow.

The Linux job checks extraction, bundled libraries, offline AMD and Intel
kernel compilation, the packaged SYCL JIT through `hellosycl`, CPU/SYCL plot
byte parity, and full proofs in an image without development toolchains.

The Windows x86-64 job uses VS 2022, LLVM/Clang 20.1.8, CUDA 12.9.1, and HIP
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

Run `scripts/test/release.py ARCHIVE.tar.gz` (or `ARCHIVE.zip` on Windows)
from a writable directory on disk for the archive and CPU checks. Use
`--scratch DIR` to choose another existing directory for extraction, plots
and spill. On Windows, use an uncompressed, unencrypted scratch directory
with persistent ACLs for the test pool credentials and spill files.
The archive check also compares the SYCL plotting pipeline
on OpenMP against the CPU reference, covering CUDA-enabled builds without
an NVIDIA driver.
Add `--sycl-probe build/release-linux/tools/sanity/hellosycl` to test kernel execution
(use `build/release-windows/tools/sanity/hellosycl.exe` on Windows).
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

The archive must match its adjacent `.sha256`. The original build or retained
qualification tools also provide `candidate.sha256`, which identifies both the
archive and its private `BUILDINFO.txt` inventory. GPU qualification also
compares the packaged CLI's version and source revision with the inventory.
Use the inventory and parity tools from the build that produced the archive.
Full binary-release jobs retain a separate `qualification-PLATFORM-ARCH`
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

Keep `summary.json` and relevant inventory, parity, boundary, and proof logs
in local qualification records or CI artifacts. Archive runs record the archive
name, SHA256, `BUILDINFO.txt`, UTC start time, host platform, and pass status in
the summary.
Keep generated plots out of the tree. These commands require GPU hardware;
there is no automatic release GPU gate until the required runners are configured.

## Commit style

Short imperative subjects, lowercase scope prefix, no trailing period:

```
gpu: split xs-sort keys_a to d_storage tail — drops pool VRAM min ~1.3 GB
docs: tighten streaming peak (~7.3 GB measured), add AMD row
CMakeLists: re-enable -O3 for SYCL TUs
```

Body paragraphs explain *why* (what invariant was wrong, what the
measurement was, what alternative was considered and why it was
rejected). The *what* is in the diff.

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
  [plotting controls](REFERENCE.md#plotting-controls).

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
