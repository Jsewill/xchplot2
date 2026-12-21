# PoS2 compatibility and reference tools

<a name="pos2-10-compatibility-and-reference-tools"></a>

Use the installed `xchplot2` CLI for farming plots. Use the tools in this directory to compare output with the independent CPU implementation or to test experimental file layouts. [Plot files and resume jobs](../../guides/plot.md)

| File or job | Compatibility and action |
|---|---|
| Ordinary PoS2 1.0 `.gplot` | Installed `plot`, `fill` and `grow` write version 2 groups starting at member index zero. Farming needs a compatible farmer and active network. |
| Plots or job manifests from pos2-chip 1.0.0 | The pinned 1.0.1 implementation keeps the 1.0.0 format. |
| Pre-1.0 experimental plots or jobs | Replot with a fresh manifest. The Feistel cipher changed the fragments themselves. |
| Experimental file starting at a nonzero index | Version `0x82` requires the patched reference reader. Use ordinary version 2 for the upstream reader. |
| Raw-v2 `.plot2` | Use as temporary assembler input or a reference fixture. Publish the completed `.gplot` for farming. |

Normal builds and this separate reference build pin
[pos2-chip 1.0.1, `077c692`](https://github.com/Chia-Network/pos2-chip/commit/077c692b51a32cde748e6a8f1ccefe5354c81fa8).
This includes merged plot groups ([#118](https://github.com/Chia-Network/pos2-chip/pull/118)),
the incompatible Feistel cipher ([#119](https://github.com/Chia-Network/pos2-chip/pull/119)),
and corrected decompression buffer sizing ([#120](https://github.com/Chia-Network/pos2-chip/pull/120)).

Version 1.0.1 keeps the 1.0.0 plot format and adds solver candidate
headroom, recoverable solver errors and fixed Feistel vectors.
xchplot2 keeps its growing candidate buffers and solver thread limit. [Upstream changes from 1.0.0](https://github.com/Chia-Network/pos2-chip/compare/1.0.0...1.0.1)

Farming requires a farmer that supports the PoS2 1.0 group format. Chia has
merged its farmer integration and the CPU reference plotting command
`chia plots create2`. Confirm support in your farmer release and network
activation before plotting for production. [Farmer integration](https://github.com/Chia-Network/chia-blockchain/pull/21566) · [Reference plotting command](https://github.com/Chia-Network/chia-blockchain/pull/21430)

Key generation includes Chia's V2 taproot change. [Upstream key derivation](https://github.com/Chia-Network/chia-blockchain/pull/21500)

## Run the compatibility check

Use an updated xchplot2 executable from either the main or CUDA-only branch.
The separate reference build needs CMake, Git, Cargo, and a C++20 compiler.
It fetches the pinned revision into its own build directory and reuses our existing
solver candidate-buffer patch.

```sh
cmake -S contrib/pos2-reference -B build-pos2-reference -DCMAKE_BUILD_TYPE=Release
cmake --build build-pos2-reference --parallel 2
python3 contrib/pos2-reference/check.py \
  build/tools/xchplot2/xchplot2 build-pos2-reference/pos2_reference_check
```

The default runs the CPU batch path at k=18. Use `--k 22` or `--k 28`
for larger fixtures, with `TMPDIR` on a disk that has space for raw and group
files. Add `--gpu` to exercise `gpu0` with the
Plain tier instead; that requires a working GPU and the plotter's normal
runtime environment. It does not substitute a CPU for a missing GPU.

For an already checked-out upstream revision, configure with
`-DPOS2_REFERENCE_DIR=/absolute/path/to/pos2-chip`. Use a separate build directory
when evaluating a new revision, and record its commit alongside the results.

The test generates four temporary fixtures with plot indices 0, 1,
4660, and 65535, collections 0, 7, and 255, and strengths 2 and 4. It checks:

- Plot ID derivation against Python's SHA-256 of
  `group_id || big_endian_u16(plot_index) || u8(collection)`.
- Exact raw fragment equality between current xchplot2 and upstream's CPU
  plotter, including duplicate counts.
- Byte-for-byte native single-member `.gplot` equality with the upstream writer.
- The `.gplot` header, memo, and a complete fragment round-trip against
  the deduplicated raw stream. Deduplication is intentional upstream.
- Group proving, per-plot index propagation, solving, and full proof
  validation for 32 deterministic challenges per fixture. Each fixture
  must yield at least one validated proof.

Fixtures are written directly as raw-v2 members; no legacy header conversion
is performed. Files are removed when the test exits. Synthetic IDs are not
farming keys; the Rust shim separately checks key and memo derivation.

## Qualify standalone CPU generation

The standalone tester uses the production CPU tables to generate one strength-2
member. It writes a group with the upstream encoder and reconstructs and
validates full proofs from the saved file for 32 fixed challenges. The tool
reports generation, write and verification times and the number of full proofs.

```sh
cmake -S contrib/pos2-reference -B build-cpu-qualification -DCMAKE_BUILD_TYPE=Release \
  -DXCHPLOT2_CPU_QUALIFICATION_ONLY=ON -DPOS2_REFERENCE_DIR="$PWD/third_party/pos2-chip"
cmake --build build-cpu-qualification --parallel 2
fixture=$(mktemp -d)
build-cpu-qualification/xchplot2_cpu_qualification 18 "$fixture/k18.gplot"
```

Pass `28` and a new output name for the larger fixture. The tester checks
available RAM before generation and uses up to four CPU threads. Both sizes
use member and collection zero, group ID byte `ab` repeated 32 times and a
112-byte zero memo. The build needs a C++20 compiler, CMake, Git and the
pinned pos2-chip checkout. The executable uses the system C and C++ runtimes.

To check the CPU plotter’s three-pass layout, run the k28 fixture
twice. Use the same build and a new file for each run. Allow about 2 GiB
of free storage and 4.5 GiB of available RAM for the ordinary run.
On Linux, the subshell caps the second process at 3 GiB.

```bash
fixture=$(mktemp -d)
build-cpu-qualification/xchplot2_cpu_qualification 28 "$fixture/ordinary.gplot"
(
  ulimit -s 2048
  ulimit -v 3145728
  MALLOC_ARENA_MAX=2 build-cpu-qualification/xchplot2_cpu_qualification --low-memory 28 "$fixture/replay.gplot"
)
cmp "$fixture/ordinary.gplot" "$fixture/replay.gplot"
```

Each run should print `PASS`. A successful `cmp` prints nothing.
The files are synthetic test fixtures. You can delete both after the
comparison. Only this test tool accepts `--low-memory`. The plotting commands
[select the layout automatically](../../guides/development/cpu-memory.md#can-one-k28-member-fit-in-3-gib).

## Experimental grouped jobs

The separate build also produces `pos2_reference_group` and builds the existing
Rust key shim. Use the job runner for a group starting at member index zero:

```sh
python3 contrib/pos2-reference/group.py \
  build/tools/xchplot2/xchplot2 build-pos2-reference/pos2_reference_group \
  --farmer-pk "$FARMER_PK" --pool-ph "$POOL_PH" \
  --group-size 2 --k 28 --devices gpu0 --tier plain \
  --max-host-ram 18G --max-group-ram 512 --out /plots/experimental.gplot
```

The reference tool accepts `--pool-pk` for legacy OG tests. For PoS2 use
`--pool-ph` from a [v2 Plot NFT](../../guides/plot.md#choose-the-right-plot-nft),
including for self-pooling. The default device is CPU.
GPU selection is explicit and never falls back to CPU. Key generation uses
`chia-bls` for BLS operations. Tests compare group and member IDs with
`chia-protocol`. Both pool-public-key and pool-contract modes use the V2
taproot hash SHA-256 of `(local_pk + farmer_pk) || farmer_pk`.
The plotter generates one seed and memo per group, exposes the group
hash, and derives each member ID as SHA-256 of the group ID, big-endian u16
index, and u8 collection number. New jobs generate fresh random keys by default, so
repeating the same plotting parameters produces distinct group and member IDs.
`--seed` makes the group reproducible. k must be even
in 18..28; `--testnet` is explicitly rejected because PoS2 1.0 removes it.

### Split a reference group across files

Add `--files N` to write multiple files sharing one group ID and memo.
`--group-size` is the number of members in each file. For example,
`--out /plots/example.gplot --group-size 2 --files 3` writes six unique members
in `example.gplot`, `example-001.gplot`, and `example-002.gplot`. Each file
uses the same collection and a distinct member-index range: 0–1, 2–3, and 4–5
in this example. `--plot-index` sets the first member's index (default 0);
the last member's index must be at most 65535. `--collection` stays explicit
and defaults to 0 for every file. It controls challenge scheduling and is
independent of how the group is divided into files. Each file is plotted,
assembled, and verified before starting the next, using the same per-file
memory limits. Raw member files are still retained.

The pinned upstream format has no stored starting index. Files with a nonzero
starting index therefore use experimental version **0x82**, with a little-endian
u16 starting index immediately after the existing 51-byte header and before
the memo. Their chunk encoding and local member slots are unchanged. The
[reader patch](plot-index-base.patch) maps those local slots to the stored
member indices when deriving IDs and returning proofs. It rejects index ranges
that exceed 65535. Files starting at zero still use upstream version 2.

Only `pos2_reference_group` uses this patch; `pos2_reference_check` retains the unmodified
upstream reader. Rebuild the grouped-job tool before using `--files` or
`--plot-index`. **Unmodified upstream readers and farmers cannot read the
0x82 extension.** Farmer support requires adopting the reader extension; these
files are experimental output, not qualified farming plots.

### Keep reference keys and resume records

The runner publishes a private `.gplot.job.json` before plotting and keeps its
private raw directory beside each output. These contain secret plot keys.
On POSIX they use owner-only file/directory permissions. Each member runs
through the existing batch plotter. Assembly validates its ID, memo,
parameters, index, chunk bounds, decoded counts, sorted fragment ranges, and
membership before encoding. Deduplication is within each member only.
Regions must be nonempty for every member, as required by the pinned reader;
unsupported region/index encodings fail before publication.

Add `--resume` to the same command after interruption. The runner re-derives
and compares the saved group ID, memo and complete membership, checks existing
raw files before reusing them, and finishes missing members. For multiple
files, the first file's saved job records the file count and shared seed;
resume preserves that seed even if later files have not started. Keep all
saved jobs and raw directories, and resume with the original `--out`,
`--files`, `--plot-index`, and other identity parameters. A completed
group is checked against every raw fragment, then all returned qualities
from 32 deterministic challenges are solved and validated with their member
indices. Every member must yield a full proof. It writes and verifies a
temporary group, fsyncs it, publishes without overwriting another group, and
syncs the parent directory. Raw inputs are retained even after success.
Invalid existing outputs are rejected and preserved.
The saved job also records the reference's actual upstream Git revision plus
a SHA-256 content identifier for the upstream headers/SHA/FSE sources and
solver and member-index reader patches it uses.
Source trees without Git metadata use that content identifier alone. Changing
the reference source identity rejects resume instead of attributing a local
override to the default dependency pin.

`--max-group-ram MIB` limits modeled assembly and reader buffers, not process
RSS or plotting RAM. Assembly validates raw indexes sequentially and writes
the group size index through a private temporary file on the output filesystem.
It retains one decoded raw chunk per member, transient raw decode arrays,
group compression buffers and bounded index buffers. The runner also verifies
its output, so its model still reserves 24 bytes per grouped chunk for reader
indexes (96 MiB at k=28), plus bounded reader buffers.
It checks file-controlled lengths/counts before allocating. Groups that exceed
the budget are rejected. Full-proof solver/chainer allocations, standard
library overhead, and OS caches are outside this modeled cap. Solver work
runs one member at a time. `--max-host-ram` controls the existing plotter
separately.

Run the regression check (small pool-PK/pool-contract groups, multiple files
with shared keys and unique member IDs, a 64-member group, completed and
partial resume, corruption, private artifacts, error redaction, and RAM
rejection):

```sh
python3 contrib/pos2-reference/group-test.py \
  build/tools/xchplot2/xchplot2 build-pos2-reference/pos2_reference_group
# GPU coverage of the same jobs:
python3 contrib/pos2-reference/group-test.py \
  build/tools/xchplot2/xchplot2 build-pos2-reference/pos2_reference_group --devices gpu0
cargo test --manifest-path keygen-rs/Cargo.toml --locked
```

The C++ `identity`, `prepare`, `check-raw`, `assemble`, `assemble-only`, and `verify`
commands are internal parts of this runner. `assemble` constructs and verifies
the file; `assemble-only` skips verification and its index-memory reserve for
separate measurement. Both write the supplied temporary path; the Python runner
owns cleanup, durability and publication. The private index spool is removed
on close or process exit. Direct assembly still keeps decoded chunks for every
member and does not provide the streaming prototype's checkpoints or reclamation.

## Group construction reference runner

Ordinary group construction and compute services are part of the installed
CLI. The standalone `xchplot2_grow` runner remains in this reference build
for fixture, byte-parity and failure-injection checks; it uses the production
engine rather than a second implementation. Its source is
`src/host/GroupPlotter.cpp`, and its test scripts are under `scripts/test`.

On main, configure `-DXCHPLOT2_BUILD_GROUP_GROW=ON` to build the
`xchplot2_grow_gpu` runner. Add `-DXCHPLOT2_BUILD_GROUP_POOL=ON` when a
fixture needs network compute. These flags are unnecessary for the installed
`plan`, `plot`, `fill`, `grow`, and `compute` commands. The CPU reference build
accepts `-DXCHPLOT2_BUILD_GROUP_POOL=ON` for its network tests.

Use the installed commands and their [recovery guidance](../../guides/construction.md#select-a-construction-method)
for normal work, including checkpoint compatibility requirements.

## Streaming assembly prototype

`pos2_reference_stream` experiments with assembling large groups using bounded
batches and external merges. It writes ordinary upstream version 2 groups,
starting at member index zero, and compiles against the unmodified format
headers. The existing grouped-job runner remains the reference implementation.

Build and run it against the `group.inputs` file in an existing job's raw
directory. All raw members must already exist. This is a POSIX-only experiment;
the work filesystem must support file/directory `fsync` and hard links:

```sh
cmake --build build-pos2-reference --target pos2_reference_stream --parallel 2
build-pos2-reference/pos2_reference_stream \
  /plots/example.gplot.raw/group.inputs /scratch/group-experiment \
  64 4 4 1024 64
xchplot2 verify /scratch/group-experiment/group.gplot --full --trials 100
```

The arguments after the new work directory are the modeled RAM limit in MiB,
members per batch, merge fan-in, buffer size per stream in KiB, and segment
size in MiB. The work directory must not exist; its parent must exist. The tool
creates it and its files with owner-only access. Larger batches reduce
temporary record overhead and merge passes, but retain more decoded raw chunks.
Larger buffers reduce small I/O requests while consuming more memory per active
stream. Do not change raw files or scratch files while the job is running.

### Set memory and temporary-space limits

Each batch becomes a range-ordered stream of compressed contributions with
their final member indices. Intermediate passes copy those records without
recompression. The final pass decodes contributions into the existing group
delta/FSE encoding, writes packed chunks, and streams the upstream size index
through a temporary file. RAM covers the active raw batch or merge buffers,
the current group chunk, and manifest/run metadata. It does not retain raw
indexes or decoded chunks for every group member, or an entire group index.
The modeled limit excludes allocator overhead and operating-system caches;
it is separate from plotting and farming memory. Empty member regions and
unsupported size-index encodings are rejected, following the reference's format
constraints.

Temporary runs are split into segments, including records that cross segment
boundaries. Before deleting consumed segments, the tool syncs replacement data
and atomically saves a checkpoint containing the input positions, output lengths,
and partial index byte. Staging checkpoints cover complete batches; merge/final
checkpoints cover complete chunks after approximately one segment of output.
Add `--keep-runs` to retain consumed segments for a storage comparison.

Raw inputs are retained by default. Add `--consume-raw` to delete each raw batch
after its replacement run and checkpoint are durable. This deletion is permanent:
the work directory then holds data needed to finish the group. Keep the entire
work directory and original `group.inputs` until the completed group is verified.
Raw input filesystems must also support directory `fsync` when using this option.

### Resume assembly

To resume after an interruption or write failure, rerun the same command with
`--resume`. Keep the same inputs, work directory, batch size, fan-in, buffer and
segment sizes, and reclamation options. The RAM limit may be increased. Resume
requires matching checkpoint format, construction algorithm and native
representation; legacy checkpoints retain their original source-build requirement.
It checks required files before discarding
uncommitted tails, restarts an unfinished raw batch, and continues merges at the
saved chunk. A lock prevents simultaneous use of a work directory. If the first
checkpoint was never created, all raw inputs remain and a new work directory is
needed.

Publication syncs the finished file and creates `group.gplot` without replacing
an occupied destination. An interrupted publication can be resumed; resuming a
completed job preserves its output. Checkpoints have checksums, and raw/completed
file checks use identity, size and timestamps, not full content hashes. These
checks do not replace verification or backups. This standalone prototype does
not plan drive layouts or run compute services; use the installed commands for
those workflows.

The work directory contains `group.gplot`, `metrics.json`, `checkpoint` and `lock`
on success; unfinished output uses `group.gplot.partial`. Metrics report original
input size, raw payload reads, staged and merged bytes, run reads, output/index
size, logical work-file high-water usage, remaining/reclaimed raw bytes, combined raw/work-file
high-water usage (`peak_total_file_bytes`), modeled memory, active batch/stream
counts, elapsed time for this invocation (`seconds_this_run`), and Linux peak RSS
(`peak_rss_kib`, zero on other platforms). After recovery, cumulative activity
counters exclude operations after the failed run's last checkpoint. Work-file
usage excludes raw inputs and the small checkpoint/lock/metrics files. Both storage measures exclude
filesystem metadata, block rounding and copy-on-write/snapshot retention. These
counters do not measure physical disk traffic or peak allocated filesystem space.

### Test assembly and recovery

Run the regression harness against the existing assembler and production
reader/prover. It compares complete output bytes across batching/merge settings,
checks full proofs and single-member native output, exercises segment reclamation,
resumes an interrupted job, and rejects invalid identities, lengths, budgets and
occupied destinations:

```sh
python3 contrib/pos2-reference/stream-test.py \
  build/tools/xchplot2/xchplot2 build-pos2-reference/pos2_reference_group \
  build-pos2-reference/pos2_reference_stream
```

Use `--members 64` for more merge passes, or `--k 22 --members 2` and
`--k 28 --members 2` for larger files and streamed-index coverage. An optional
`--work-dir /scratch/new-fixture` retains synthetic fixtures, proof output, and
measurements; otherwise the harness removes them. This validates construction
and sampled proofs, not device-sized farming performance.

The recovery harness uses disposable copies of a retained k=18 fixture with
5–64 members. It forces process exits around sync/checkpoint/deletion/publication
boundaries, resumes after raw reclamation, and checks byte parity, changed inputs,
truncated files, concurrent access and a failed write. It preserves the originals:

```sh
python3 contrib/pos2-reference/stream-recovery-test.py \
  build-pos2-reference/pos2_reference_stream /scratch/fixture/group.inputs \
  /scratch/fixture/reference.gplot --work-dir /scratch/new-recovery-tests
```

### Comparing assembly methods

Use [`xchplot2 bench`](../../guides/verify-and-bench.md#benchmark-a-device) to measure ordinary
direct plotting. For a complete group-creation comparison, report group size,
time per member, warmup exclusions, and raw staging costs. Write savings from
eliminating raw staging apply to the staged workflow; ordinary direct plotting
already writes close to its final output size.

Use the Linux benchmark with existing raw members. It separates assembly from
verification, includes output file/directory syncing for both methods, compares
complete output hashes, and runs the same exhaustive fragment/full-proof verifier
once per method. Every repeat must reproduce those verified bytes. Inputs are
retained. The new report directory keeps JSON results and logs; each checked
output is removed before the next method:

```sh
python3 contrib/pos2-reference/group-benchmark.py \
  build-pos2-reference/pos2_reference_group build-pos2-reference/pos2_reference_stream \
  /scratch/fixture/group.inputs /scratch/new-comparison \
  --ram-mib 512 --batch-members 16 --fan-in 4 --buffer-kib 64 --segment-mib 64
```

The default is one warmup and three measured rounds with rotating method order.
Raw generation and verification are outside assembly timing. Inputs are read
before each assembly to encourage a warm cache when they fit in RAM; this cannot
guarantee residency. `--cache unchanged` leaves cache state uncontrolled. Neither
mode drops global caches or establishes cold HDD throughput. An optional
`--baseline` accepts an older assembler instrumented with `assemble-only`; keep
that instrumentation separate from algorithm changes when comparing revisions.

Results include elapsed and child CPU time, sampled post-exec peak RSS, Linux
process I/O counters and sampled allocated work-file blocks, including open
unlinked index files. Sampling may miss peaks and adds observer overhead. Process
I/O is not physical device traffic; allocated blocks exclude filesystem metadata
and do not account for shared extents or snapshot retention. Raw allocation is
reported separately. The stream's checkpoint syncs remain part of its measured
cost; direct assembly only syncs its completed output. Use an idle machine and
the intended disks/filesystems for storage conclusions. The benchmark does not
measure farming challenge latency or model a drive-filling build.

## Migration boundaries

Preserve the private manifests for supported jobs. They bind group IDs, parameters and memos. The experimental runner also records its upstream revision and rejects incompatible saved work. Use the format table above to decide which existing outputs need replotting. [Batch manifests](../../guides/plot.md#batch-manifests)
