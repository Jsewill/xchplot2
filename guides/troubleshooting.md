# Recover from common problems

| Symptom | Start here |
|---|---|
| A fill stopped or a drive disappeared | [Inspect the saved fill](#drives-files-and-space) |
| `plot` failed after writing some files | [Check the files and resume the batch](#gpu-memory-and-completed-files) |
| A connected worker looks idle | [Check eligibility and the return connection](#a-worker-registered-but-has-sent-no-members) |
| A replot stopped | [Recover the reviewed migration](#recover-an-interrupted-replot) |
| A GPU is missing or fails to start | [Check the GPU backend](#troubleshoot-a-gpu) |

## Drives, files and space

For a saved fill, replace `DIR` with a directory on a **connected** drive
in the job. This check reads the saved state and inspects the files.

```bash
xchplot2 status DIR --inspect
```

Read the diagnosis and next action. Check which drive is actually mounted
at the reported path before restoring anything. Keep private manifests and
`.xchplot2` records in place.

### A drive is offline

- **Temporarily disconnected.** Reconnect the original drive. To use the
  remaining drives while you wait, run `xchplot2 fill DIR`. It uses existing
  reservations and waits when it needs the missing drive. To finish available
  work and exit with status 4 if a drive is still missing, run
  `xchplot2 fill --resume --allow-missing DIR`.
- **Permanently lost.** [Retiring a drive](manage-a-fill.md#retire-a-missing-or-worn-drive)
  permanently detaches it from the job. Its outstanding reservations remain
  tied to that drive until it returns. For work beyond the remaining
  reservations, start a separate fill in an empty directory.
- **Missing during discovery.** `xchplot2 plan --farm-config CONFIG` reports
  skipped paths in a Chia configuration. Reconnect the original drive and
  repeat discovery to include it.
- **Missing scratch drive.** Automatic construction can use the destination
  for fresh work. Reconnect the original scratch drive if a checkpoint still
  needs its data.

### A plot is missing or damaged on a connected drive

For an ordinary fill, choose the recovery that matches the file.

| Situation | Action |
|---|---|
| Missing, no backup | Run `xchplot2 fill DIR` to rebuild the missing group. |
| Missing, with a good copy | Pause the destination with `xchplot2 pause DIR --destination DIR --policy-only`. Wait for writing there to stop, restore the original file, then run `xchplot2 resume DIR --destination DIR`. |
| Damaged | Stop the writer. Preserve the damaged file outside the plot directory, then restore a good copy or rebuild the missing group. |
| The publication path is occupied | Move the existing file to a safe location. Repeat `fill` to publish the completed group. Other plots can share the directory. |

**During a replot**, put one intact copy on the reviewed destination and
repeat the same `fill` command. For new reviews, xchplot2 checks the saved
SHA-256 and waits for the harvester and farmer to recognize the copy before
retiring another source. [Restore a replacement from backup](replot.md#restore-a-replacement-from-backup)

### Space, RAM or workers are unavailable

Run `xchplot2 plan DIR`. Check available space, `--leave-free` and
`--capacity-bytes` for the named drive. For a local CPU memory limit, the
preview reports the minimum required.

For worker availability, open **Workers** or run `xchplot2 status DIR --live`.
An automatic fill can use local resources when they fit. On the worker,
`xchplot2 compute join` offers compute again.

## GPU memory and completed files

A final `[plot] FAILED` line means that invocation stopped. An earlier pass through a shell loop can publish a valid file and a later invocation can fail before publishing its collection. The OS can also change how much VRAM is available while the plotter is running.

1. Read the completion summary and the resume command printed for the failed job. Check any destination to which you moved finished files.
2. To check a finished group, run `xchplot2 verify FILE --full --trials 100` and look for `OK (full proof validation)`. File size and harvester discovery alone cannot establish whether proofs are valid. [Read the verification result](check-a-plot.md#read-the-result)
3. In 0.15.1 automatic tier selection can retry the active member with less VRAM if host RAM permits. Free GPU memory or add suitable scratch if the job still cannot fit. Run the printed resume command to finish missing work.

A lower tier changes the memory and time needed to generate a member. Given the same identity and parameters, it produces the same plot bytes. [GPU tiers and host memory](hardware.md#memory-requirements)

## A worker registered but has sent no members

Open **Workers** on the plotting machine. Check the worker’s eligibility for the selected k and strength, its available RAM and VRAM, and whether this job still has work to delegate. If the worker is unreachable, check the broker port **and** the worker’s return port from the plotting machine. [Network and firewall checks](compute-network.md)

## Recover an interrupted replot

Resume through an available destination with `xchplot2 fill DIR`. Preserve the saved migration review, journals and controller state. If a replacement came from backup, allow the restored file to pass the saved identity and farming checks before another old plot retires. [Replot recovery](replot.md#back-up-the-migration-and-its-recovery-records)

## Troubleshoot a GPU

For device discovery, run `xchplot2 devices`. Check driver/toolkit setup in
[INSTALL.md](../INSTALL.md). For memory failures, inspect the reported tier,
host-RAM requirement, and VRAM budget before changing limits. Use a real
disk with `--temp-dir` when spill is needed; lowering the VRAM tier generally
increases host RAM use.

For incorrect output, run `verify --full --trials 100` and the
[parity and host tests](../CONTRIBUTING.md#building-and-running-tests).

[Command reference](../REFERENCE.md)
