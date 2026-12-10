# Recover from common problems

Use the symptom to decide whether to wait, change a setting, restore a file or bring a device back online.

## Drives, files and space

Run `xchplot2 status DIR --inspect` on an available destination. Check the reported drive and file identity before moving or restoring anything. Keep private manifests and `.xchplot2` records with the job.

| What happened | What you can do |
|---|---|
| A Chia configuration names an offline drive | `plan --farm-config CONFIG` reports the skipped path and previews the available drives. Reconnect the original drive and repeat discovery to include it. |
| A drive went offline | Run `xchplot2 fill HEALTHY_DIR` on a remaining member. It uses its existing reservations and waits for the original drive when needed. Use `xchplot2 fill --resume --allow-missing HEALTHY_DIR` to finish available work and exit with status 4 while a drive is missing. |
| A drive is permanently lost | `xchplot2 retire HEALTHY_DIR --destination LOST_DIR` detaches it from the job. Its outstanding reservations stay bound to the original drive until it returns. For new work beyond the healthy drives’ remaining reservations, start a separate `fill` in an empty directory. |
| A completed group is missing from an online drive | Run `xchplot2 fill DIR` to rebuild it. To restore your own copy, use `xchplot2 pause DIR --destination DIR --policy-only`, restore the original file, then run `xchplot2 resume DIR --destination DIR`. Other active drives can keep plotting. |
| You restored a replacement from backup during a replot | Put one intact copy on its reviewed destination and repeat the same `fill` command. For new reviews, it checks the saved SHA-256 and waits for the harvester and farmer to recognize the copy before retiring another source. |
| A saved group is damaged | `xchplot2 status DIR --inspect` names the affected file. Stop the writer and preserve it outside the plot directory. Restore a good copy or run `xchplot2 fill DIR` to rebuild the missing group. |
| Another file occupies the exact publication path | `fill` preserves both files and reports the occupied path. Move the existing file to a safe location, then repeat `fill` to publish the completed group. Other plots can share the destination. |
| Space or RAM is tight | `xchplot2 plan DIR` shows what fits. Check the free space on the named drive, the `--leave-free` reserve and any `--capacity-bytes` limit. For a local CPU memory limit the preview reports the minimum required. |
| A scratch drive disappeared | Automatic construction can use the destination for fresh work. Reconnect the original scratch drive if a checkpoint still needs its data. |
| A worker is unavailable | Open Workers in the TUI or run `xchplot2 status DIR --live`. An automatic fill can use local resources when they fit. On a worker, run `xchplot2 compute join` to offer compute again. |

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
