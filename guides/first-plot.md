# Try xchplot2

**[Make a practice plot in your browser](https://jsewill.github.io/xchplot2/#try)**.
Select **Make a practice plot**. No installation, Chia wallet or keys required.

Your device makes a small k18 file and compares its SHA-256 digest with a
verified desktop plot. Nothing is uploaded. Save the file or close the
window to discard it. Practice plots can't be farmed.

![The browser reports a match and offers to save practice.gplot.](../site/screens/practice.png)

## Try the desktop app

For a quick offline check in a [current source build](../INSTALL.md#build-from-source),
run this in a terminal.

```bash
xchplot2 practice
```

Look for **Practice passed**. The command generates the same sample,
checks full proofs on your CPU and removes the temporary file. To keep
a copy, use `xchplot2 practice --keep sample.gplot` with a new filename.

**Using the 0.17.0 release?** It predates `practice`. To make and remove a small CPU
plot without the proof check, run `xchplot2 bench -k 18 -d cpu -n 1 --warmup 0`.

## Ready for more?

- [Measure full-size performance](verify-and-bench.md#benchmark-a-device) with `xchplot2 bench`. The browser time won't predict how fast your computer can plot k28.
- [Connect a phone](phone.md) to check its results on your computer.
- [Fill your drives](../README.md#fill-drives-with-one-remote-worker) on testnet11. You can skip practice entirely.
