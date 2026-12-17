# Check a finished plot

Use this when a group has been published, you have moved a file, or a later plotting command reported a GPU memory error. You need the path to the existing `.gplot` file. You can check it on a machine with a CPU alone.

## Sample full proofs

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

The count can differ between runs. One challenge can yield several proofs or none. Success confirms that the sampled proofs in this file were valid. To check that a **copy** contains exactly the same bytes as its original, compare their checksums.

`verify` checks the file's compressed index once and reuses it in memory for
all the challenges in that run. It releases the index when it closes the
file. No cache directory or harvester setting is required.

`verify` cannot confirm your Plot NFT version or pool membership. A legacy OG
file can pass a proof check. For PoS2, [check that the NFT is v2](plot.md#choose-the-right-plot-nft)
before plotting, even for self-pooling.

## Check a directory

```bash
xchplot2 verify /mnt/farm --recursive
```

This checks `.gplot` files under the directory, including mounted drives.
It skips symbolic links and private `.xchplot2` directories. A failed file
doesn't stop the scan. `duplicate` means two files contain at least one
of the same plot members. The report gives the other path. Compare the
files before deciding what to keep, since one may contain more members.
Verification never deletes, moves or rewrites plots.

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

**Unconfirmed** means a file or directory could not be checked, so the
scan cannot tell whether a previously seen member is missing. Fix the
reported problem and scan again before rebuilding anything. In JSON,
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

If an individual check record is damaged, the next scan verifies that
file again. It refreshes the record when the result matches the saved
identity and range or the saved checksum. It leaves unrecognized files
alone. If the same file keeps getting checked, try a new cache directory.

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
| `interrupted after` | Run the command again when you can let it finish. The plot is still in place. |
| `Plot file not found` or `Expected a regular plot file` | Supply the current path to the file itself. |
| `Cannot open plot for reading` or a permission error | Check read access to the file and its parent directories. |
| Invalid, obsolete or truncated layout | For a copied file, check that the copy finished and compare its checksum with the original. |
| A required GPU search failed | Retry with `--full --devices cpu` to check the file independently of the GPU. |
| A sampled proof failed validation | Verify the original if available, or restore a known-good copy. |

A streaming-tier failure belongs to the plotting job that reported it. Check each published file you are concerned about by its own path. For an unfinished job, use the resume command printed by the plotter. [Recover after a GPU memory error](troubleshooting.md#gpu-memory-and-completed-files)

## See which GPU helped

Run `xchplot2 devices -v` to match a model to its xchplot2 index. Starting in 0.15.1, you can require that GPU for the candidate search. If the index is `gpu0`, run the following command.

```bash
xchplot2 verify "/mnt/plots/NAME.gplot" --full --devices gpu0 --verbose
```

Look for `full proof candidate search: gpu0` and the final full-validation result. The CPU reconstructs and validates the proofs. An ordinary `--full` check chooses eligible GPUs automatically and can continue on CPU if needed. [Device selectors, defaults and exit codes](../REFERENCE.md#verification)
