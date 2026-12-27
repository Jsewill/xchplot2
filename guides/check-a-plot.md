# Check a finished plot

Use this when a group has been published, you have moved a file, or a later plotting command reported a GPU memory error. You need the path to the existing `.gplot` file. You can check it on a machine with a CPU alone.

## Sample full proofs

**Using the 0.17.0 archive?** Its `OK` can cover only part of a group.
To check every member, use a [current source build](../INSTALL.md#build-from-source)
for verification. You can leave the plot files where they are.

Replace `/mnt/plots/NAME.gplot` with the path to one completed file. This command reads the file and samples 100 random challenges.

```bash
xchplot2 verify "/mnt/plots/NAME.gplot" --full --trials 100
```

After the proof count, look for this final line.

```text
[verify] OK (full proof validation)
```

This checks proofs against the current format. **Plots made by this version
will not be valid on Chia mainnet**, even when every sampled proof passes.

One challenge can yield several proofs or none. For a group, look for a
line such as `16 of 16 members sampled`. Every member must produce at
least one chain. With `--full`, every chain in the sample must also have
a valid proof. To confirm that a **copy** contains exactly the same bytes
as the original, compare their checksums.

If the sample misses a member, the result is **inconclusive**. This
can happen by chance. Keep the file and try more challenges, for example
`--trials 250`. Long checks show progress in a terminal. Add `--progress`
to see updates in a log or `--no-progress` to hide them.

`verify` checks the file's compressed index once and reuses it in memory for
all the challenges in that run. It releases the index when it closes the
file. No cache directory or harvester setting is required.

For CPU-only full verification, add `--devices cpu`. On groups, xchplot2
can check several proofs at once when CPU capacity and free RAM allow.
It counts a challenge only after all its proofs pass.

`verify` cannot confirm your Plot NFT version or pool membership. A legacy OG
file can pass a proof check. For PoS2, [check that the NFT is v2](plot.md#choose-the-right-plot-nft)
before plotting, even for self-pooling.

## Check a directory

```bash
xchplot2 verify /mnt/farm --recursive
```

This checks `.gplot` files under the directory, including mounted drives.
Use the actual directory for the scan and its cache. The scanner skips
symbolic links and private `.xchplot2` workspaces. If the cache or its
existing history is inaccessible at startup, the scan stops before checking
any files. Restore access or use `--no-incremental` for a fresh scan.
If the cache disconnects during
a scan, verification continues without it. Reconnect it and repeat the
scan to check for missing members.

If a drive disconnects or a scanned directory is replaced, check its mount
and run the scan again. An incomplete scan preserves the last complete
inventory.

A failed file doesn't stop the scan. `duplicate` means two files contain
at least one of the same plot members. A group can appear in several
results if it overlaps separate member files. Compare the files before
deciding what to keep, since one may contain more members.
Verification never deletes, moves or rewrites plots.

If you see **unsupported-format**, the header reports a version this
build can't read. Keep the file and try the version that created it.
The scan continues and leaves your last complete inventory intact.

If the host runs short of threads or memory, CPU verification retries
one check at a time. **Resource unavailable** means the check still
couldn't finish. Keep the plot, free resources and repeat the scan.

For a failed check, confirm the drive is online and the file is
readable. If a second check confirms damage, stop the writer and
restore a good copy. For an ordinary saved fill, you can also
[preserve and rebuild the group](manage-a-fill.md#rebuild-a-damaged-group).

To repeat the check on a schedule, keep a private directory outside the
farm and run the same command each time. On Linux you can use
the following commands.

```bash
mkdir -p -m 700 "$HOME/.xchplot2-checks"
xchplot2 verify /mnt/farm --recursive --full --devices cpu --incremental "$HOME/.xchplot2-checks" --json
```

Use the same farm path and cache on each run. The first complete scan
records which members are present. Later scans compare identities, so
renaming a plot or moving it between drives under that path is fine.
**Missing** lists the absent member indices, starting at zero. For example,
if a two-member group now contains just its first member, the report
identifies member 1 as missing. With `--json`, `missing_members` counts the
absent members and `missing` counts affected inventory records. Each
affected record includes `member_zero_id` and `missing_ranges`, with
`first` and `count` for each run of absent members.

The scan keeps their last known path until they return. If one drive is offline, a
complete scan still records new plots and larger groups on other drives.
Check that all drives are mounted
and run `xchplot2 status DIR --inspect` on a saved destination before
[restoring or rebuilding](manage-a-fill.md#recover-when-a-drive-is-missing).

Read `missing_members` only when `inventory_status` is `compared`.
A duplicate on one drive can appear alongside a missing group on
another. Resolve both issues before relying on a new inventory.

**Unconfirmed** means the scan could not tell whether a previously seen
member is missing. A drive may have disconnected, or a file may have moved
into a folder already checked. Wait for moves or publication to finish,
reconnect any missing drives and scan again before rebuilding anything. In JSON,
`inventory_status` is `partial`. See `unconfirmed_members` for the total
and `unconfirmed_ranges` for the affected indices at each last known path.

Only a complete scan without duplicates updates the inventory.
`recorded` means the first scan saved a baseline. `disabled` means the
scan ran without an inventory, and `empty` means there were no plots
and no previous inventory. For `skipped` or `unavailable`, resolve the
reported issues and repeat the scan.
After intentionally removing plots from the farm, use a new cache
directory to start a new inventory. Keep the cache private because it
includes plot locations.

If a result says `cache-write-failed`, the proof checks still run. Check
free space and write access on the cache drive. Until you fix it, the next
scan may repeat work. A failure to save the inventory itself reports
`history-unavailable`.

If an individual check record is damaged, the next scan verifies that
file again. It refreshes the record when the result matches the saved
identity and range or the saved checksum. It leaves unrecognized files
alone. If the same file keeps getting checked, try a new cache directory.

After upgrading, the first scan rechecks groups whose previous result
didn't establish coverage of every member. Single-member results and
the saved inventory remain usable. An inconclusive sample never enters
the cache.

`cached` means the file identity, size, timestamps, trial count and check
mode match a previous successful sample. It can't detect damage that
leaves this metadata unchanged. Omit `--incremental` for fresh challenges,
especially after restoring a drive or changing the GPU under test.
If your configuration enables the cache, add `--no-incremental` for a
fresh scan. Use `--no-recursive` to check one file without the cache.
An empty scan is inconclusive. [Exit codes](../REFERENCE.md#verification)

### Check plots while the machine is idle

```bash
xchplot2 verify /mnt/farm --recursive --idle-only --full --incremental "$HOME/.xchplot2-checks"
```

Leave this running in a separate terminal. Before a new check, xchplot2
waits for five seconds of low activity. It finishes the current file if
the machine becomes busy. Press **Ctrl-C** to stop and rerun the command
to reuse completed checks.

Idle checks use the CPU by default. Add `--devices gpu0` to use that GPU
for the proof search when both it and the CPU are idle. If activity
readings are unavailable, try `--devices cpu` or omit `--idle-only`
when you know the machine is free.

## Read the result

| What you see | Next action |
|---|---|
| `OK (quality-chain sample; use --full to solve and validate)` | The quick check found quality chains. Add `--full` to validate their proofs. |
| `INCONCLUSIVE (no quality chains in this sample)` | Increase `--trials` and rerun to give the verifier more chances to find a chain. |
| `INCONCLUSIVE (sample covered …)` | Keep the group and repeat with more trials. If the same group repeatedly falls short, check the original or a known-good copy. |
| `interrupted after` | Run the command again when you can let it finish. The plot is still in place. |
| `Plot file not found` or `Expected a regular plot file` | Supply the current path to the file itself. |
| `Cannot open plot for reading` or a permission error | Check read access to the file and its parent directories. |
| `Cannot read plot` | Check the mount and drive for read errors, then repeat the check before deciding whether to restore the file. |
| Invalid, obsolete or truncated layout | For a copied file, check that the copy finished and compare its checksum with the original. |
| `device-unavailable` | The scan stopped because a required GPU failed. Retry with `--full --devices cpu`. The saved inventory is unchanged. |
| A sampled proof failed validation | Verify the original if available, or restore a known-good copy. |

A streaming-tier failure belongs to the plotting job that reported it. Check each published file you are concerned about by its own path. For an unfinished job, use the resume command printed by the plotter. [Recover after a GPU memory error](troubleshooting.md#gpu-memory-and-completed-files)

## See which GPU helped

Run `xchplot2 devices -v` to match a model to its xchplot2 index. Starting in 0.15.1, you can require that GPU for the candidate search. If the index is `gpu0`, run the following command.

```bash
xchplot2 verify "/mnt/plots/NAME.gplot" --full --devices gpu0 --verbose
```

Look for `full proof candidate search: gpu0` and the final full-validation result. The CPU reconstructs and validates the proofs. An ordinary `--full` check chooses eligible GPUs automatically and can continue on CPU if needed. [Device selectors, defaults and exit codes](../REFERENCE.md#verification)
