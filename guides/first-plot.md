# Make and verify a practice plot

Try xchplot2 offline on your CPU. You'll make a small `.gplot` file and
check its proofs. You don't need Chia, a GPU or any keys.

![Set up a folder, use the CPU to make a plot, then verify the file.](images/first-plot.svg)

**Before you start**, [install xchplot2](../INSTALL.md#binary-archives)
and open Bash on Linux. Work in a writable folder outside your farm.
Run all three steps in the same terminal.

## Make a practice directory

Check that the first line prints your version of xchplot2. The next two
lines create a fresh folder and show its location.

```bash
xchplot2 --version
practice=$(mktemp -d "$PWD/xchplot2-practice.XXXXXX")
echo "$practice"
```

## Write a small file

Use `bench` with `--keep` to save the file. The small size (`-k 18`) and
synthetic keys make this a **practice plot only**. The mainnet warning is
expected. `--config /dev/null` leaves your saved settings out of this run.

```bash
xchplot2 bench -k 18 --devices cpu --cpu-workers 1 -n 1 --warmup 0 \
  --keep -o "$practice" --config /dev/null
```

Look for `[bench] kept` followed by the file's path. Some machines with
multiple CPU nodes produce more than one file.

## Verify the proofs

Check every plot in the practice folder. `--full` validates full proofs
for a sample of 100 random challenges per file.

```bash
xchplot2 verify "$practice" --recursive --full --devices cpu \
  --config /dev/null
```

For one file, look for this summary.

```text
[verify] 1 verified, 0 cached, 0 failed, 0 inconclusive, 0 duplicates
```

If all your files are verified, you're done. If the result is
`inconclusive`, repeat the check with `--trials 500` after `--full`.
If a file failed, [read the verification message](check-a-plot.md#read-the-result).

## Clean up

Optional. Confirm removal only for the practice files you created.
`rmdir` leaves the folder in place if anything remains.

```bash
rm -i -- "${practice:?}"/bench-*.gplot
rmdir -- "$practice"
```

## Next steps

- [Preview a farm layout](first-plan.md) without keys or writing any plots.
- [Measure k28 performance](verify-and-bench.md#benchmark-a-device). The practice time won't predict it.
- [Try a single k28 member](fill.md#start-with-one-member) on a separate testnet11 drive with a v2 Plot NFT. Keep your mainnet plots. This format won't be valid on mainnet.
