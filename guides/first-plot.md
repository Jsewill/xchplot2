# Try xchplot2

**[Make a practice plot in your browser](https://jsewill.github.io/xchplot2/#try)**.
Select **Make a practice plot** and keep the tab visible until you see
**Your plot matches**. No installation, Chia wallet or keys required.

Your device makes a small k18 file and compares its SHA-256 digest with a
verified desktop plot. Nothing is uploaded. Save the file or close the
window to discard it. Practice plots can't be farmed.

![The browser reports a match and offers to save practice.gplot.](../site/screens/practice.png)

## Try the desktop app

With the [desktop app](app.md), choose **Try a practice plot**.
To keep the file, choose **Keep** and select a new filename.

## Try the command line

If you installed native CUDA with a Linux package, Cargo or CMake,
use `xchplot2-cuda` in place of `xchplot2` throughout this guide.

With [xchplot2 0.18.0 or later](../INSTALL.md#binary-archives), run this
offline check in a terminal.

```bash
xchplot2 practice
```

Look for **Practice passed**. The command generates the same sample,
checks full proofs on your CPU and removes the temporary file. To keep
a copy, use `xchplot2 practice --keep sample.gplot` with a new filename.

**Using the 0.17.0 download?** It predates `practice`. For a small CPU
test without the proof check, run this in a writable folder.

```bash
xchplot2 bench -k 18 -d cpu -n 1 --warmup 0
```

Look for `steady-state` in the report. The benchmark removes its test
files by default.

## Ready for more?

- [Measure full-size k28 performance](verify-and-bench.md) with `xchplot2 bench` for the default GPU or `xchplot2 bench --devices cpu` for the CPU.
- [Connect a phone](phone.md) for a local test. On a phone with enough memory,
  [generate k28 members in your browser](phone.md#help-a-running-fill) for a job running on Linux or Windows.
- [Fill your drives](../README.md#fill-drives-with-one-remote-worker) on testnet11. You can skip practice entirely.
