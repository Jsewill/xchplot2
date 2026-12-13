# Preview your first farm layout

Use an empty directory to preview how many Chia v2 plot members would fit in a
small storage budget. You can do this offline, without plotting keys or a
running Chia service. `plan` is optional. A real `fill` plans automatically.

## Create a practice destination

Open a Linux Bash terminal with `xchplot2` on your `PATH`. Start in a writable
directory on a drive with a few GiB free. Run all the commands in the same
terminal. [Install xchplot2](../INSTALL.md#binary-archives)

```bash
preview_dir=$(mktemp -d "$PWD/xchplot2-plan.XXXXXX")
printf '%s\n' "$preview_dir"
```

The printed path is your practice destination. The random suffix gives you a
fresh directory each time.

## Read the forecast

Give the planner a 2 GiB budget and select the CPU so you can try the preview
without a GPU. `--config /dev/null` reads an empty configuration for this
preview only.

```bash
xchplot2 plan "$preview_dir" --capacity-bytes 2G --devices cpu --config /dev/null
```

With enough free space and RAM for local plotting, look for this summary.

```text
Plan: feasible; k28; 1 destination, 1 file, 2 members initially; 2.00 GiB budget
```

Find your directory's path in the report. In this example, the planner
expects one `.gplot` file containing two k28 members. The budget limits the
forecast, and actual plot sizes depend on compression.

If your report shows a smaller budget, clean up the directory and repeat on
a drive with more free space.

If you see `farming layout fits, needs a pool worker or more local RAM`,
you can still read the forecast and finish this exercise. Before a real
fill, [check the memory requirements](hardware.md#memory-requirements)
or [join a worker with enough RAM](compute.md#start-the-pool-and-join-a-worker).

## Check that the destination is empty

`rmdir` succeeds only when the directory is empty, so this check also cleans up
the exercise.

```bash
rmdir -- "$preview_dir" && echo "Empty preview directory removed."
```

When you see `Empty preview directory removed.`, you have confirmed the
preview left the destination empty.

Next, [choose your plot drives](fill.md#select-destinations) or
[start with one farmable member](fill.md#start-with-one-member).
