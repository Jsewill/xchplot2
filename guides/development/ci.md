# Run continuous integration checks

Choose the workflow for the code you changed. A hosted build checks compilation and CPU behavior. Run the hardware suite when correctness or performance depends on a GPU.

## CI workflows

Keep each workflow focused on its own checks:

| Workflow | Purpose |
| --- | --- |
| `Repository lint` | Workflow syntax, spelling, Markdown, and local documentation links |
| `CI` | Shell and container lint, Rust, host C++ tests with sanitizers, CPU construction and compute tests, Python harness checks, and container-installer fixtures |
| `arch-matrix` | Compile sm_86 and sm_89 together with CUDA 13 and sm_120 with CUDA 12.9. The installation containers cover sm_61 and sm_75. |
| `install-matrix` | Fresh dependency installation, complete Cargo/CMake builds, installed CLI tests, and production container builds |
| `Binary release` | Check Linux archives and installers, Windows ZIPs on both architectures and the [Apple Silicon ZIP](#apple-silicon) on macOS 26 |
| `Container images` | Test both Linux images on x86-64 and ARM64, then [publish stable releases to GHCR](releases.md#publish-container-images) |
| `GPU hardware` | Execute correctness and memory suites on the trusted GPU fleet |

Repository lint checks every PR and `main` push, including deletions and
renames that could break local links. Dependabot groups its spelling,
Markdown, and workflow linter updates in one weekly PR
when updates are available. Dependabot also checks the release Rust version
across platforms. A change to that pin runs all nine archive checks.
Build workflows select jobs by their inputs.
Release PRs select Linux, Windows and macOS builds separately. Manual dispatch runs
all checks for the selected workflow, subject to its platform, architecture
or suite inputs. Scheduled installation checks and new tag release builds run
their full matrices.
CI and installation workflows keep each push run because their job filters
cover only that push. Their PR and manual runs, and architecture workflow
runs, cancel older runs for the same event and ref. Release builds cancel
superseded PR runs only; running tag and manual release builds are not cancelled.
The hosted Mac runs Metal checks. The other GPU checks use the trusted fleet.
Update path filters when adding a build input or a script called by a workflow.
For workflows with job filters, update both the workflow trigger and the
`changes` job. Keep test fixtures scoped to the jobs that build or run them.

## Install CI

`install-matrix` runs the dependency installer on fresh OS images, followed
by `cargo install --path . --locked`, a complete CMake CLI build, and the
existing CPU-safe plot/proof tests. It checks that the requested AdaptiveCpp
backend exists and that Intel's SPIR-V translator runs. No installed
toolchains are restored from cache in these jobs. Runtime checks select the
OpenMP backend for SYCL because hosted runners have no GPU drivers or devices.
The primary NVIDIA job also installs `xchplot2-cuda` through Cargo into the
same prefix. It checks that installing and removing native CUDA leave the
SYCL executable unchanged. The native CUDA image builds without AdaptiveCpp
and runs CPU proof checks.

| Platform | NVIDIA | AMD | Intel |
| --- | --- | --- | --- |
| Ubuntu 24.04 | Yes | Yes | Yes |
| Debian 13 | Yes | Yes | No compute-runtime package in stable or backports |
| Fedora 44 | Yes | Yes | Yes |
| Arch rolling | Yes | Yes | Yes |
| Ubuntu 24.04 on WSL2 / Windows Server 2025 | Yes | Yes | Yes |

### Run installation checks locally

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

Run `python3 scripts/test/recovery.py /path/to/xchplot2` from a
disk-backed directory, or pass `--scratch /path/to/test-disk`. The
suite creates its own temporary directory there. Recovery checks need
durable scratch even on systems where `/tmp` lives in RAM.

### Select install jobs for a change

On PRs and `main` pushes, application changes, including `keygen-rs` dependency
updates, run one clean Ubuntu 24.04 NVIDIA install. A keygen dependency PR
also runs Rust tests and checks all release archives. Installer changes
exercise every native and WSL install in
the table, including the three Cargo toolchain bootstrap cases. Changes to
the build system or its toolchains also rebuild all six production containers.
Under `backends/cuda/`, changes to `Cargo.toml`, `build.rs` or `src/main.rs`
run the Ubuntu NVIDIA install that checks both Cargo commands. Other changes
in that directory exercise the standalone image. SYCL GPU source changes
exercise the five SYCL containers alongside the representative install.
Compose and build helper changes exercise both sets.
The CPU lane uses the Compose entrypoint to generate a
plot, verify full proofs and reopen saved compute settings in a fresh container.
Weekly and manual runs cover all installs and containers. The
[binary release job](releases.md) checks native Windows separately.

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
Linux service checks use an isolated test manager. With a systemd user manager
available, `--service-manager` exercises a temporary user service. Windows
archives check grouped plotting, farm policy and compute management on NTFS.
There, `--service-manager` creates and removes a temporary Task Scheduler task.
The [Linux archive checks](releases.md#build-the-linux-archive) also run the protected replot suite.
After building the binaries, the install and archive checks report failures
from all selected CLI suites.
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

### Apple Silicon

To run xchplot2, [install the release ZIP](../../INSTALL.md#apple-silicon).
Use the separate hardware test kit below to report results from a physical Mac.

On an M-series Mac, save the tester ZIP in Downloads, open it, and run this command in Terminal.

```bash
bash "$HOME/Downloads/xchplot2-apple-test/run-test.sh"
```

The kit tests the graphics device, generates one small CPU plot and one
farming-size k28 strength-2 plot, and checks the exact file hashes and full
proofs. It uses synthetic plot identities and a private temporary directory.
Allow 1 GiB of temporary disk space and about 9 GiB of available memory for
the k28 CPU check. The CPU check uses up to four threads. If the report
shows too little available memory, close memory-intensive apps and retry.
The script runs offline, removes each plot, and prints the path of the
results file to send back.

The CPU and Metal hardware checks run on macOS 15 and later. A kit containing
the experimental Metal plotter also exercises `batch --devices gpu0` on macOS 26
and verifies the resulting plot on the CPU. The report names each check it
actually ran. If the small GPU check fails, the script skips the larger GPU
plot and continues the CPU checks. Send the report even if a check fails.
Use `--smoke` for just the small k18 fixture. Its time does not predict
k28 farming performance. A successful Metal hardware check confirms the
Mac can run a small compute task. Look for `PASS  k28 Metal plot` in the
full report to confirm the GPU generated a verified farming-size plot.

The native CMake CLI supports ordinary CPU member generation and verification.
The Metal build uses AdaptiveCpp's generic SYCL target. The farm and
compute-pool commands currently build on Linux and Windows.
[AdaptiveCpp Metal guide](https://github.com/AdaptiveCpp/AdaptiveCpp/blob/b03d4fff3acab736c444cbdda4b3f7b845ffaa34/doc/install-metal.md)

For a new kit, run the Apple Silicon qualification workflow. It builds
the CPU tester on macOS 15 and the release ZIP on macOS 26. A fresh macOS
26 runner checks the extracted CLI and uses it for the kit's Metal tests.
Send volunteers the verified `xchplot2-apple-silicon.zip` or a direct
download link. The Actions artifact link requires a GitHub login.
Physical-device checks use the same kit with the default k28 run.
[Workflow](../../.github/workflows/apple-silicon.yml)

## Compare SYCL tiers on a CPU

With a full SYCL build and AdaptiveCpp's OpenMP backend, run this check
before reserving GPU time.

```bash
cmake --build build --target sycl_tier_parity
OMP_NUM_THREADS=4 build/tools/parity/sycl_tier_parity 18 2 --cpu
```

The test runs the SYCL kernels on the CPU. It checks host memory guards,
phase timing, fragment counts and bytes across the streaming and spill
paths. A successful run ends with `all tiers agree`. The final output
test deliberately injects a transfer error to check that the writer
rejects the result. Use a physical GPU for driver checks and timing.

For sort changes, compare the order of keys and values on the host.
The last command exercises a parallel scan with a partial final block.

```bash
cmake --build build --target sycl_sort_parity sycl_sort_u32_u64_parity sycl_sort_bench
OMP_NUM_THREADS=4 build/tools/parity/sycl_sort_parity --cpu
OMP_NUM_THREADS=4 build/tools/parity/sycl_sort_u32_u64_parity --cpu
OMP_NUM_THREADS=4 build/tools/parity/sycl_sort_bench 131073 2 --scan parallel --cpu
```

## GPU CI

Hosted PR jobs lint and build without GPU hardware. `GPU hardware` runs only
on trusted `main` pushes, schedules and manual dispatches.

Register runners and set `GPU_CORRECTNESS_MATRIX` to the installed fleet before
setting the Actions repository variable `GPU_RUNNERS_READY` to `true`.
All jobs check out the exact triggering commit. The default matrix tests
SYCL on NVIDIA, AMD and Intel, plus native CUDA on NVIDIA.
Automatic weekly physical runs additionally require `GPU_PHYSICAL_MATRIX`;
manual physical dispatch retains the default matrix below. Until readiness
is enabled, automatic GPU jobs are skipped. Manual dispatch requires matching
runners.

| Suite | When | Checks |
| --- | --- | --- |
| `quick` | Branch pushes and manual runs | CTest cases for the selected backend, then k=18 CPU byte parity and 100 full-proof challenges for every tier and disk-spill variant |
| `correctness` | Manual runs on a shared GPU | CTest cases for the selected backend, then k=28 CPU byte parity and full proofs for every tier and supported minimum-RAM variant, with the production VRAM caps |
| `vram` | Daily, 04:17 UTC; manual | Quick CTest tests, three k=28 plots at each tier's budget, rejection 1 MiB below it, then k=28 CPU byte parity and full proofs for every tier and supported minimum-RAM variant |
| `physical` | Sunday, 07:47 UTC; manual | Actual 2/4/6/8 GiB capacity, every k=28 tier that fits, plus three uncapped auto-tier plots with full-proof verification |

`quick` and `correctness` record device-wide memory measurements as diagnostics.
Other applications can change those counters, so they do not establish the
plotter's memory use on a shared GPU. Allocation and admission guards remain
active. `vram` and `physical` enforce the device-wide memory assertion and
require an isolated GPU; the summary records which policy ran. A correctness
pass does not qualify memory usage.

On dedicated CUDA, HIP and Level Zero devices, `correctness` also checks
automatic [Tiny replay](gpu-memory.md#tiny-replay) when both budgets
allow 2 GiB. It requires a diskless k28 run, byte parity with the CPU
reference and full-proof verification.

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

In a custom matrix, `backend` selects the GPU runtime. Set `"build":"cuda"`
with `"backend":"cuda"` to test native CUDA. Omit `build` for SYCL.
Remove old `ref` fields and replace any `"ref":"cuda-only"` with
`"build":"cuda"` before enabling the runners.

SYCL tests five streaming tiers and native CUDA tests four. At the packed
k28 VRAM floor, Compact, Minimal, Tiny and SYCL Pinned must also pass with
`--max-host-ram min` and one shared output slot. The runner checks the
writer actually reused a table. The regular layouts still exercise disk
spill on the smaller vectors, including native Compact spill and Minimal
file mappings. Native Tiny keeps its GPU-visible tables in RAM.

Provide Linux x64 self-hosted runners with these additional labels:

| Label | Hardware / toolchain |
| --- | --- |
| `gpu-cuda` | NVIDIA, CUDA toolkit, AdaptiveCpp with its CUDA backend; enough free VRAM for every k=28 tier |
| `gpu-hip` | AMD, ROCm, AdaptiveCpp with its HIP backend; enough free VRAM for every k=28 tier |
| `gpu-level-zero` | Intel, Level Zero runtime and Sysman, AdaptiveCpp with its Level Zero backend and LLVM SPIR-V translator; enough free VRAM for every k=28 tier |
| `gpu-cuda-2gb`, `gpu-cuda-4gb`, `gpu-cuda-6gb`, `gpu-cuda-8gb` | Physical NVIDIA cards with those capacities; use CUDA 12.9 for Pascal cards |
| `gpu-hip-4gb`, `gpu-level-zero-8gb` | Physical 4 GiB AMD and 8 GiB Intel cards with the same vendor toolchains as above |

The default physical matrix covers these four NVIDIA capacities plus AMD 4 GiB
and Intel 8 GiB for SYCL, and all four NVIDIA capacities for native CUDA.
Set `GPU_PHYSICAL_MATRIX` to the installed fleet to enable weekly physical
runs, including AMD and Intel:

```json
{"include":[{"backend":"cuda","runner":"my-2gb-nvidia","vram_mib":2048},{"backend":"hip","runner":"my-4gb-amd","vram_mib":4096},{"backend":"level_zero","runner":"my-8gb-intel","vram_mib":8192},{"backend":"cuda","build":"cuda","runner":"my-2gb-nvidia","vram_mib":2048}]}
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
build; follow [INSTALL.md](../../INSTALL.md) for vendor driver setup. Pin runner images and
toolchain versions, and update them deliberately. Put custom toolchain paths
in the runner service environment (`PATH`, `CMAKE_PREFIX_PATH`, `CUDACXX`,
`CXX`, `CUDAHOSTCXX`, `LD_LIBRARY_PATH` as needed).

Use dedicated ephemeral runners with one visible GPU per job and sufficient
host RAM and fast scratch storage; 64 GiB host RAM and 40 GiB scratch are a
useful starting point for the k=28 suites. Configure device visibility in the
runner environment (`CUDA_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES`, or
`ZE_AFFINITY_MASK`). Jobs set the AdaptiveCpp backend mask themselves and fail
if zero or multiple GPUs remain visible. No PR workflow targets these hosts.
The harness checks the archive and builds small CPU references before it
waits for the host's GPU. It keeps the memory-intensive k28 reference and
GPU tests inside the same exclusive run. Unrelated GPU workloads, including
a desktop, can still inflate driver memory measurements.

For a fleet containing only an NVIDIA 24 GiB card with about 32 GiB host RAM,
start with this `GPU_CORRECTNESS_MATRIX` value:

```json
{"include":[{"backend":"cuda","runner":"gpu-cuda","max_host_ram_gib":18}]}
```

This enables SYCL on NVIDIA only. Add other builds and vendors after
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

### Reproduce a 1 GiB GPU plot

The experimental 1 GiB replay check takes several minutes per member.
To run it separately on Linux, use Bash in an empty, writable directory
on a RAM drive with at least 2 GiB free. This uses the same k28 input
and expected bytes as the [Apple Silicon check](../../scripts/test/apple-silicon.sh).

```bash
group=$(printf 'ab%.0s' {1..32})
memo=$(printf '00%.0s' {1..112})
printf '28 2 0 0 gplot-v2 %s %s . result.gplot\n' "$group" "$memo" > member.tsv
xchplot2 batch member.tsv --compute off -d gpu0 --max-host-ram 1GiB --max-vram 1GiB --no-auto-spill --config /dev/null -v
echo 'b9f895c47bd29855f47ec5d6668dfa035f5eefbb138fbe06cc089c86a42a1336  result.gplot' | sha256sum -c -
xchplot2 verify result.gplot --full --trials 100 -d cpu --config /dev/null
```

Check for `no spill`, all 16 compressed ranges, a matching checksum and
successful proof validation. Remove the test directory when finished.
Measure the plotting process separately from verification. The finished
file on the RAM drive also occupies about 0.934 GiB outside the process.

[Contributor guide](../../CONTRIBUTING.md) · [Release packaging](releases.md)
