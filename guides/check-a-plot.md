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

The count can differ between runs. One challenge can yield several proofs or none. Success confirms that the sampled proofs in this file were valid. To check that a **copy** contains exactly the same bytes as its original, compare their checksums.

`verify` cannot confirm your Plot NFT version or pool membership. For v2
pooling, [check the contract in Chia](plot.md#choose-the-right-plot-nft) before
creating more plots.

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
