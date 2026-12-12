# Make and verify a practice plot

Create a small `.gplot` file on the CPU, then check its proofs. You need
[an installed xchplot2](../INSTALL.md#binary-archives), a Linux Bash shell
and a writable directory. You can work offline without Chia, plotting keys
or a GPU.

This exercise uses **k18** and a synthetic identity. The file is for
practice only. Use **k28** and your own plotting keys for farming.

## Make a practice directory

Run these commands in the same terminal, outside your farm directories.
`--version` should print the installed version. The second command creates
an empty directory.

```bash
xchplot2 --version
mkdir xchplot2-practice
```

If the directory already exists, start in a different location. Leave the
existing directory alone.

## Write a small file

`bench` normally removes its output. Use `--keep` to inspect it.
`--config /dev/null` keeps any saved settings out of this exercise.

```bash
xchplot2 bench -k 18 --devices cpu --cpu-workers 1 -n 1 --warmup 0 \
  --keep -o xchplot2-practice --config /dev/null
```

Look for a line starting with `[bench] kept`. It gives the filename.
Most machines produce one file. On a machine with multiple CPU nodes, each
node can contribute a worker and the directory can contain several files.
The time for this small file says little about [k28 performance](verify-and-bench.md#benchmark-a-device).

## Verify the proofs

This loop checks each file the benchmark kept. It stops if a check fails.

```bash
for file in xchplot2-practice/bench-*.gplot; do
  xchplot2 verify "$file" --full --devices cpu --config /dev/null || break
done
```

The verifier tries 100 random challenges per file. The proof count varies.
Look for this line after the count for each file.

```text
[verify] OK (full proof validation)
```

If the sample is `INCONCLUSIVE`, repeat the loop with `--trials 500`
after `--full`. For any other result, [check the verification message](check-a-plot.md#read-the-result).

## Clean up

In the same directory where you started, confirm removal only for the
practice files you created. `rmdir` leaves the directory in place if
anything remains.

```bash
rm -i -- xchplot2-practice/bench-*.gplot
rmdir -- xchplot2-practice
```

Next, [preview a farm layout without keys](first-plan.md) or
[create a farmable plot with your keys](plot.md#create-and-resume-a-plot).
