# Plot files and resume jobs

> [!WARNING]
> The current format works on **testnet11**. These plots will not be valid
> on Chia mainnet, regardless of plot size, Plot NFT version or pool choice.
> Chia Network expects changes before testnet12.

Use the normal plotting commands for testnet11. Omit `--testnet` and `-T`.
Select the network in Chia.

Create a fixed number of plot files, recover an interrupted batch, or add members to a published group.

On [Apple Silicon](../INSTALL.md#apple-silicon), use `plot` or `batch` for
single-member files. You can omit `--group-members` or set it to `1`.
Grouped construction, farm commands and compute pools require Linux or Windows.

| Goal | Command or option |
|---|---|
| Make a fixed number of independent files | `plot -n N` with your public plotting keys |
| Put multiple members in each file | `--group-members N` |
| Resume a saved job | `batch /path/to/job.tsv --resume` |
| Use space across an entire drive or farm | [Fill drives](fill.md) |
| Start a collection sequence on each HDD | [Number files in a fill](farm-layout.md#start-a-collection-sequence-on-each-drive) |

Protect the private manifest named at startup. It lets you resume the same plot identities.

## Choose the right Plot NFT

**Every PoS2 plot requires a v2 Plot NFT.** To farm on your own, select
self-pooling on that NFT. A v1 Plot NFT or a PoS1 OG pool public key
(`-p`) cannot take its place.

1. On the wallet machine, run `chia plotnft show`. Find the **Wallet ID**
   of the Plot NFT you want. The list can include both versions.
2. Check the version for that ID. For example, for wallet ID 7, run
   `chia plotnft inspect -i 7`. Under `pool_wallet_info`, look in
   `current` for `version`. Continue only if it is `2`.
3. In the same wallet's `chia plotnft show` entry, copy **Pool contract
   address** into `-c POOL_ADDRESS`. Avoid the target address, payout
   address and launcher ID. Only the pool contract address is for plotting.

If you only have v1 Plot NFTs, check that your wallet and pool support
v2. When creating a new NFT, select version 2 explicitly. Check
`chia plotnft create --help` for `--version 2` support. Some Chia versions
default to 1.

The plotter can work offline. Neither a contract address nor a puzzle hash
identifies the NFT version. A plot stays bound to its original contract.
Creating a new NFT cannot fix a plot made with the wrong one.
On the farmer, [check the contract with `doctor --live`](troubleshooting.md).

## Create and resume a plot

To make one k28 file with one member at strength 2, replace
[the public plotting values](../README.md#quick-start) and the output path.
For a single member without shared compute, `plot` uses one GPU by default.
Add `--devices cpu` to run on the CPU.

```bash
xchplot2 plot -f FARMER_KEY -c POOL_ADDRESS -o /mnt/plots
```

Keep the private job manifest printed at startup. On success,
[verify the finished file](check-a-plot.md). After an interruption,
[resume with the manifest](#resume-from-a-manifest).

Use `-n` for the file count and `--group-members` for the number of plots
inside each file. For example, `-n 2 --group-members 128` makes two files
with 256 members in total. `--collection 7` would give **both** files
index 7 and independent group IDs. For one HDD, [coordinate separate runs](#coordinate-separate-plot-runs)
or [use `fill`](farm-layout.md#start-a-collection-sequence-on-each-drive).

Setting `--group-members 1` has the same effect as omitting it. A new
local job uses the single-member writer by default. Add `--construction auto`
to use grouped construction for one member. Shared plotting, group options
such as `--workers` and the GPU tier `--tier pool` also select grouped
construction. The GPU tier controls device memory. It does not join a
compute pool.

| Option | Meaning |
|---|---|
| `-k`, `--k K` | 28 for farming (default); even sizes 18..26 for testing |
| `-n`, `--num N` | Number of independent output files; default 1 |
| `--group-members N` | Members per file, 1..65535; default 1 |
| `--compute auto\|off` | Use saved compute pool membership when present; default `auto` |
| `-s`, `--strength S` | Proof strength from 2 through `min(17, k - 3)` (default 2) |
| `-f`, `--farmer-pk HEX` | Required for a new plot. Farmer public key, 96 hex characters. |
| `-p`, `--pool-pk HEX` | OG pool public key (96 hex characters) for legacy tests only. |
| `--pool-ph HEX` | The v2 Plot NFT's `p2_singleton_puzzle_hash`, 64 hex digits with an optional `0x` prefix. |
| `-c`, `--pool-contract-address ADDRESS` | [v2 Plot NFT pool contract address](#choose-the-right-plot-nft) starting with `xch1` or `txch1`. |
| `-o`, `--out DIR` | Output directory; default current directory |
| `-d`, `--devices SPEC` | Select [GPUs and CPU workers](hardware.md#identify-your-device) |
| `-M`, `--max-host-ram SIZE` | Host-memory budget, such as `8G` or `512M` |
| `-t`, `--temp-dir DIR` | Temporary storage for spill or grouped construction |
| `-j`, `--workers N` | Shared plotting CPU budget for grouped construction |
| `-r`, `--resume` | Recover the saved job and skip validated completed files |
| `-i`, `--plot-index N` | Starting member index. Ordinary group files start at 0. |
| `-g`, `--collection N` | Index 0–255 for every file (default 0). With a named set, this is the starting index for this run. |
| `--collection-set NAME` | Optional. Share a group ID across runs and reserve separate indices for the files. |
| `-S`, `--seed HEX` | Optional 64 hex characters for reproducible identities |
| `-v`, `--verbose` | Print additional worker and plotting details |

Supply the farmer key and either the v2 contract address or its puzzle hash.
Run `xchplot2 plot --help-all` for the full option list.
Only k28 is valid for farming. Smaller sizes exercise construction, recovery
and proof validation in tests; their output is not farmable.

On a host that is short of RAM for the tier its GPU lands on, add
`--temp-dir DIR` to choose where the automatic disk-offload writes
(`--max-host-ram` to bound it explicitly, `--no-auto-spill` to turn it
off) — see [Host RAM and disk-offload](hardware.md#use-host-ram-and-disk-spill).

### Save your job identity

Before plotting starts, `plot` saves the prepared identities and private keys
in an owner-only `xchplot2-job-*.tsv` manifest. It normally lives in the
output directory. If that filesystem cannot protect the manifest, xchplot2
prints its path under `$XDG_STATE_HOME/xchplot2/plot-jobs` on Linux
(default `~/.local/state/xchplot2/plot-jobs`) or
`%LOCALAPPDATA%\xchplot2\plot-jobs` on Windows. Each job keeps its own
manifest. Use `--manifest FILE` to choose a location that supports private
files.
If plotting is interrupted while preparing identities, rerun the original
command. Once the complete manifest has been saved, use `--resume`.

Repeat the same `plot` command with `-r`/`--resume` (or `--skip-existing`) to
recover its saved job, including when no `--seed` was supplied. In a shared
output directory, automatic resume checks the current user's saved manifests
in that directory and in account storage.
If several saved jobs match, select one with `--manifest FILE`. The original keys,
plot parameters, count, and output directory must match. The saved job selects
its plotting engine even if the machine's compute enrollment has changed.
This includes one-member grouped manifests saved by earlier releases.
Devices and memory settings can change. Resuming an unseeded job requires
its original manifest, whether selected automatically or with `--manifest`.
A fixed `--seed` can reconstruct missing manifests when used with the
original storage owner and plotting options. If an older release selected
grouped construction from `--group-members 1` alone, add `--construction auto`
when reconstructing that missing manifest. New grouped manifests identify
whether their seed was local or owner-scoped. An older grouped manifest in a
shared directory can leave its owner ambiguous. In that case, select the
original manifest path with `--manifest FILE`.
An ordinary run without `--resume` starts a new job.

Paths that pass through a directory link or junction followed by `..` use
the operating system's path rules. If an older build saved a job in a
different directory, use the destination recorded in its manifest to resume it.

### Resume from a manifest

Alternatively, resume directly from the saved manifest without repeating
the key or plot arguments:

```bash
xchplot2 batch /path/to/job.tsv --resume
```

Resume skips files after checking their header identity, memo, chunk index,
file bounds and publication. If syncing a destination directory fails after
a plot appears, fix the storage error and repeat the job with `--resume`.
On Windows, local NTFS uses write-through renames. On ReFS or a network
volume, resume needs write access to an ordinary plot to confirm a replacement
was flushed.
If a previous build reported a GPU error while writing
a file, use `xchplot2 verify FILE --full` to check a sample of its proofs.
If a saved job can resume, `plot` and `batch` print a command to resume from its
original manifest, even in quiet mode. For grouped jobs, they show how many
requested files they confirmed complete in each collection. The resume
command keeps the selected devices, memory limits and construction options.
If you moved a finished group to a different drive, check that drive before
resuming. Resume looks for completed files in the recorded destination.
When an ordinary job loses its GPU, the suggested command selects
`--devices cpu` and keeps the host RAM limit. With
`--continue-on-error`, workers continue past per-plot failures. A worker
that loses its GPU stops claiming plots. Other selected workers can finish
the remaining queue. Manifest paths may
be double-quoted to include spaces, quotes, or backslashes; line breaks in
paths are unsupported.

Some small test groups can exceed the format's chunk index limit. If an
intermediate batch hits the limit, the suggested retry can raise
`--batch-members` while keeping your RAM limit. If the **final size** is
the problem, keep the completed files and use a different group size in a
new output directory. An ordinary capacity fill can close the group early
and continue in another file.

### File publication and interruptions

The single-member batch engine writes to an exclusively created temporary file
in the output directory, flushes its original file descriptor, and atomically
renames it on completion. Concurrent writers use separate temporary
files. A writer can report a conflict if another process is publishing or
growing the same path. Resume checks the header identity, memo, chunk index,
and file bounds. For a saved `plot` job it also derives each group ID from
the private memo. If a memo has changed, restore the original job manifest
before resuming. A damaged payload or index can be regenerated when the
single-member header and memo still identify the requested plot. Resume can
use a verified, uniquely assigned group at its new location even when another
file occupies the previous path. When the requested group needs to be
written and another file occupies its path, xchplot2 preserves that file
and reports the conflict. Move it aside or choose an unused output name.
On Windows, if another program has a possible match open for writing,
let it finish and repeat the same resume command.
If `grow` has extended a completed group, `plot --resume` and `batch --resume`
preserve its members and can still reconstruct missing files in the same job.
Grouped construction normally appends `.partial` to a `.gplot` or `.plot2`
filename. For other output names, or when a working name exceeds the
filesystem's component limit, xchplot2 keeps the checkpoint under
a directory named after the requested file on the same destination. For
example, a Linux account with user ID 1000 might have a checkpoint under
`.xchplot2-work-1000/harvest.gplot/`. Windows uses the account's security
identifier in place of the numeric user ID. Directory jobs also use this
workspace when extending a published group, so a filename chosen by the
operator survives interrupted growth.

In a shared destination, other accounts can look up
reserved filenames. Working plot data uses the destination's permissions on
FAT and exFAT. Job records that require private access stay in the account's
private state directory when the destination cannot protect them.
On a Windows share with a separate login, back up `%LOCALAPPDATA%\xchplot2`
as well as the working files. It records which filename index belongs to
your plotting account, so a restarted job can reopen its checkpoints.
Linux directories with case folding enabled also use this layout so alternate
spellings find the same checkpoint during construction. Older jobs resume in
`.xchplot2-work/`.
If that directory belongs to another account and a new plot could use the
same checkpoint, have its owner check the saved job before continuing.
An older sibling checkpoint whose name exceeds the limit under an alternate
spelling can require the original name from the manifest. A finished group
renamed to `archive.partial` or `archive.gplot.partial` may have the same
bytes as an older checkpoint awaiting publication. If the only matching
group has a checkpoint or reserved working name, the diagnostic shows its
path. If you renamed the finished file, move it to an unused `.gplot` name
in that destination and retry. For interrupted construction, resume the writer
with its original output name. Once complete, xchplot2 publishes the requested
name without copying the data or replacing an occupied file. On Linux filesystems without exclusive rename,
group publication uses a hard link and a user extended attribute to recover
the move after interruption. Use an owner-controlled or sticky output
directory on such mounts. Linux NFS clients need server-managed file locks
(`local_lock=none`). On Windows and on Linux NFS exports, keep the empty
`.xchplot2.directory.lock` in the plotting directory and allow every plotting
account to open it. A Windows writer on the storage machine coordinates with
writers using the same directory over SMB. If a reader keeps a previous
name open during growth, close that reader and resume the original command.
If the mount lacks the required locking or publication features, run the
writer on the storage server or choose another destination.
`grow` also removes the final name while extending a file.
Resume interrupted growth with `grow` on the original final path. Use the
saved `fill` job to change its reserved outputs. Independent plot filenames
can share an ordinary fill destination. A migration reserves its destination
for the saved job.
A first `Ctrl-C` asks active work to stop safely; a second aborts immediately.
GPU batch workers finish their current plot. A CPU worker can stop during
member generation and regenerate that member on resume. Grouped construction
can stop at a recovery checkpoint before the file is complete.

## Batch manifests

`batch` consumes the manifest saved by `plot`, or one prepared with existing
plot identities. Device, tier, memory, progress, and recovery options work
as they do for `plot`:

```bash
xchplot2 batch /path/to/job.tsv --devices gpu --resume
```

Ordinary single-member and raw manifests have nine whitespace-separated fields in this order:

```text
k strength plot_index collection format group_id_hex memo_hex out_dir out_name
```

`format` is `gplot-v2` for a single-member group (index 0), or `raw-v2`
for a temporary member consumed by the group assembler. `group_id_hex` is
64 hex characters. The member plot ID is SHA-256 of
`group_id || u16_be(index) || collection`, using the group ID bytes, the
two-byte big-endian member index and the one-byte collection number.
`memo_hex` encodes up to 255 bytes (`""` represents an empty memo).
Grouped construction, including automatic shared plotting, saves `gplot-v2-grouped`
rows with a tenth field, the member count. This explicit format prevents older
binaries from silently treating a grouped job as single-member output. Grouped
rows start at index zero; `batch` selects grouped construction for that format.
Use a separate manifest for grouped rows when also plotting ordinary
single-member or raw rows. A manifest can use different supported k-sizes
and strengths.

On a fresh `batch`, each row writes its requested filename. With
`--resume`, a unique farmable group can be located under another name
on the same destination, including in a subdirectory. The reader checks the
group ID, collection, k, strength, memo and file structure and verifies the
group contains at least the requested number of members.
This applies to both generated and handwritten manifests. If several rows
request the same group identity, their distinct filenames select the intended
copies. Raw assembly members resume at their requested paths, where the
writer also checks the member index.

The Chia PoS 2.0 network uses k=28.
Legacy manifests with a testnet boolean and per-plot ID are rejected.
Memo and path fields accept double quotes, with backslash escapes
for quotes and backslashes. `out_name` must be a filename, not a path;
relative `out_dir` paths resolve from the working directory. Blank lines
and `#` comments are ignored. Invalid rows are rejected before plotting.
Choose distinct paths for the manifest, plot files, and their working files.
Alternate spellings of one filename, including a DOS 8.3 alias on a volume
that assigns short names, conflict before any row starts plotting. When a
short name could be assigned to another row, choose a different filename.
Comparing ambiguous new names can briefly create a directory in their
destination or its nearest existing parent.
Each output reserves its `.partial` checkpoint. Grouped outputs also reserve
their `.external` checkpoint directory and `.external.retired-*` siblings.
When choosing plot and manifest paths, avoid `.xchplot2-work` and names
starting with `.xchplot2-work-`. Linux also uses temporary index directories
named `.xchplot2-index-` followed by six ASCII letters or digits.
Prefer the automatically saved manifest for recovery; see
[Security](../SECURITY.md) before sharing manifests containing private keys.

An earlier GPU batch implementation could write fragments using a previous
row's k-size or strength while recording the requested values in the header.
If you used a mixed grouped GPU manifest with that version, use
[xchplot2 0.18.0 or later](../INSTALL.md#binary-archives) to run
`xchplot2 verify FILE --full` on every completed output. The 0.17.0
archive doesn't check coverage per member. Look for
`OK (full proof validation)` and confirm that the sample covered every
member. If the result is [inconclusive](check-a-plot.md#sample-full-proofs),
retry with more trials. Affected files can pass the ordinary quality
check. Resume can also accept their headers or publish an already assembled
checkpoint. To recover a failed, interrupted, or uncertain row, copy it
into a manifest and change only its output directory to a fresh, empty
directory outside the harvester's plot directories. Run `xchplot2 batch`
on the new manifest and verify the result with `--full` before replacing
the old file.

## Growing an existing group

```bash
xchplot2 grow /plots/example.gplot --max-members 8
```

`grow` requires an existing ordinary v2 group file and recovers interrupted
construction before extending it. It reads the file's identity and parameters;
keys are unnecessary. `--max-members N` is the desired total membership, with
a maximum of 65535. Capacity and construction limits can stop growth earlier.
If several additions are ready, request their final membership in one command.
For example, growing a 72-member file to 74 lets the plotter publish both
additions in one rewrite when they fit the RAM and capacity budgets.
Incremental growth reads existing chunks during sizing and encoding. Separate
requests for 73 and 74 each require a rewrite. `--batch-members` can also
limit how many additions fit in one rewrite.
Use `plot` to create a new named job, or `fill` to manage a directory layout.
On Linux, use `cp --reflink=never` when making a copy to grow. Growth refuses
extents reported as shared. A filesystem that cannot report sharing needs
enough free space to copy the existing file and keep its recovery workspace.

After growth, run `xchplot2 verify /plots/example.gplot --full` to check
proofs in the updated file. Saved fills and `batch --resume` can locate a
renamed group by its contents. A fresh `batch` uses the filename in each row.

## Coordinate separate plot runs

Use [`fill`](farm-layout.md) to plan an entire drive. If you make a few
files at a time or move them to their final HDD yourself, pick a name for
that HDD and reuse it on the same plotting machine and account.

```bash
xchplot2 plot -f FARMER_KEY -c POOL_ADDRESS -o /mnt/plots --collection-set bay7 -n 2 --group-members 128
xchplot2 plot -f FARMER_KEY -c POOL_ADDRESS -o /mnt/plots --collection-set bay7 -n 1 --group-members 128
```

For a new set the first command reserves indices 0 and 1. The second
reserves 2. All three files share a group ID. [Check their headers](#plot-indices-and-collections)
to confirm this. Use the same keys, k and strength each time. A different
name starts an independent set. Omit `--seed` and `--manifest`.

**After an interruption**, repeat the last command with `--resume`.
To resume an earlier job, run `xchplot2 batch FILE --resume` with the
private manifest printed at startup.

**After moving completed plots to another drive**, omit `--resume` to
reserve new indices. Resuming recreates any files xchplot2 can no longer
find at the plotting destination, including plots you moved away.

Keep a private backup of the whole set directory, including the
`.tsv` manifests and matching `.reservation` files. Both contain private
plot keys. Use the set on one controller at a time.

- If a manifest is missing, the next `plot --collection-set` command
  restores it from its reservation. Add `--resume` to continue the last job.
- If a manifest differs from its reservation, move the damaged manifest
  outside the set directory and retry. Keep the reservation in place.
- If the reservation is damaged or a plot on the destination is missing
  from the saved history, restore a complete backup or choose a new set
  name. Keep your existing plots.

Older sets gain reservations when opened. Make sure their history is
complete first. If a backup predates a job and you already moved its
plots off the destination, xchplot2 cannot detect those missing records.

To choose the first index for a run, add `--collection N`. Numbering wraps
from 255 to 0. A set holds up to 256 files. A narrower farming filter can
make two indices pass together even earlier. For example, at seven bits,
indices 0 and 128 match together. For large drives, preview the
[lookup load](farm-layout.md#estimate-eligible-groups-per-challenge) with
`plan` before choosing a group size.

## Plot indices and collections

To create two independent files in collection 7, add `-n 2 --collection 7` to
your `plot` command. Each file gets its own group ID and keys. Within each file,
member indices start at zero and `--group-members` selects the member count.
A saved job preserves those identities. A fixed `--seed` can also reproduce
them with the original storage owner and plotting options.
Changing only `--collection` in a loop with fresh random keys gives each
file an independent chance of passing. To coordinate their lookups, use
a [named set](#coordinate-separate-plot-runs) or a [directory fill](farm-layout.md#start-a-collection-sequence-on-each-drive).

To check the collection and member count of a finished file, inventory its
directory. This also works after you rename the file.

```bash
xchplot2 plan --inventory /mnt/plots --json
```

In the `plots` array, find the file by `relative_path`. For an ordinary PoS2
group with `header_validated` set to `true`, `collection` is the number from
the header (inventory schema 3 and later), `members` is the member count and
`plot_id` is the shared group ID. [How plot groups and collections fit together](plot-groups.md)

The official version 2 format from
[pos2-chip PR #118](https://github.com/Chia-Network/pos2-chip/pull/118)
stores a group size and assumes member indices start at zero. Installed
`plot`, `fill` and `grow` commands write this ordinary format. The separate
[experimental grouped-job runner](../contrib/pos2-reference/README.md#experimental-grouped-jobs)
retains shared-ID files with nonzero starting indices. Those files require
the explicitly marked 0x82 reader extension, which unmodified upstream
readers cannot read.

PoS2 1.0 changed the Feistel cipher as well as the file format. Raw plots,
experimental groups and saved jobs from before that format change require
replotting. Renaming those files or rewriting their headers cannot convert
them. PoS2 uses the same Xs hash on testnet and xchplot2 rejects
`--testnet` and `-T`. Both pool modes now use the
V2 taproot derivation in
[chia-blockchain PR #21500](https://github.com/Chia-Network/chia-blockchain/pull/21500).
[Farmer plot-group integration](https://github.com/Chia-Network/chia-blockchain/pull/21566)
merged on 2026-10-28. Development integration and format/proof interoperability
do not establish support in a released farmer or network activation.

[Command reference](../REFERENCE.md)
