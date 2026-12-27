# Recover from common problems

| Symptom | Start here |
|---|---|
| A fill stopped or a drive disappeared | [Inspect the saved fill](#drives-files-and-space) |
| `plot` failed after writing some files | [Check the files and resume the batch](#gpu-memory-and-completed-files) |
| A connected worker looks idle | [Check eligibility and the return connection](#a-worker-registered-but-has-sent-no-members) |
| A replot stopped | [Recover the reviewed migration](#recover-an-interrupted-replot) |
| A GPU is missing or fails to start | [Check the GPU backend](#troubleshoot-a-gpu) |

## Check this machine

Run `doctor` under the same account that will run `fill`. You can list
several directories or omit them to check just the machine.

```bash
xchplot2 doctor /mnt/farm
```

Check the listed drives before you start. With a parent directory,
`doctor` checks the mounts that `fill` would select. Look for skipped
drives, access warnings and saved jobs. Run `plan` to check how much
will fit. The report also checks available RAM, GPUs, the Chia
installation and the compute pool. It doesn't start a broker, write
test files or change a job.

You can fill a new destination without installing Chia on the plotter.
`doctor --replot` and `doctor --live` require both **Chia config** and
**Chia CLI**. Check that the account can read `config/config.yaml` under
`--chia-root DIR` and run the file selected by `--chia-executable FILE`.

**Moving a job between machines?** With a
[current source build](../INSTALL.md#build-from-source), run
`xchplot2 doctor DIR` on the new machine. The 0.17.0 download predates
the plot format check. If the saved job needs a different format, follow
the inspection command under **Saved job**. Use a matching build to
resume. To compare formats yourself, check **Plot format** against
`xchplot2 plan --metadata-only PLAN` with your saved plan or replot
review. For a private fill plan, add `--manifest` before the filename.
Both commands report `plot_format` with `--json`. For a partial group, also check
[checkpoint compatibility](fill.md#locate-and-back-up-job-records).

To check a [Plot NFT](plot.md#choose-the-right-plot-nft), run this on
the machine running the Chia farmer. Use the **Pool contract address**
from `chia plotnft show`.

```bash
xchplot2 doctor --live -c POOL_ADDRESS
```

Look for **v2 Plot NFT** and the expected pooling mode. If the farmer reports
v1, choose a v2 Plot NFT before plotting. If the version is missing, check
the [wallet entry](plot.md#choose-the-right-plot-nft) and update the farmer
before replotting. A live match confirms the farmer's configuration. It
cannot confirm that an external pool is accepting partials. Without
`--live`, the check covers only the address format.

Check **PoS2 solver** on the farmer host. If the farmer and solver report
different networks, compare `farmer.selected_network` and
`solver.selected_network` in the Chia root's `config/config.yaml`. For
example, after switching to a testnet, the solver may still use `mainnet`.
Set both to the intended network, restart the affected services and run
`xchplot2 doctor --live` again. If the networks match but the farmer has
no solver connection, check `farmer.solver_peers` and the solver log.
A machine running only a harvester may have no local solver to check.

Use `xchplot2 doctor --live` to check the compute pools selected for plotting.
If you run `fill` with `--compute-directory DIR`, give `doctor` the same
option. **Compute** shows how many brokers responded, how many workers
registered and how many accept generation or encoding. A paused worker
can still be registered. Run `xchplot2 compute status --verbose` to see why
a worker is waiting. For a running job, use `xchplot2 status DIR --live`
to check that job's worker selection.

For each GPU, compare the memory free now with the total. Shared memory
also serves the CPU. If a GPU is busy, wait for the other work to finish
or use `--devices cpu`. If the free amount is unavailable, check
`xchplot2 devices -v` for driver details. Plotting checks memory again
before choosing a tier.

For a **Saved job**, look for a running writer, an unclean stop or a
pending revision. Keep both copies of a pending revision. If a checksum
fails, preserve the records and check your backups. `doctor` checks each
drive's local copy. Use `xchplot2 status DIR --inspect` to compare the
job across drives and check interrupted work before resuming.

To check whether the local Chia harvester sees the plots on a drive, run

```bash
xchplot2 doctor --replot --live /mnt/farm/disk1
```

Check **Plot paths**. An unlisted file might still be waiting for a
refresh. Check the mount and Chia plot directories, then repeat with
`--verbose` to see every mismatch. A mount alias can give one file two
names. Omit the directory to get counts without scanning files.

If you replaced a file at the same path, check that Chia loaded the
new plot. This reads the public header of each listed file on the drive.

```bash
xchplot2 doctor /mnt/farm/disk1 --live --inspect
```

**Harvester mismatch** identifies what differs, such as the plot ID,
collection, member count or k-size when Chia reports it. Let Chia refresh
before checking again. Use [verify](check-a-plot.md) to check proofs.

On Linux, `--live` can also show the percentage of estimated endurance
used and lifetime host writes for NVMe drives behind the listed directories.
It needs `smartctl` and read access to the device. The numbers cover the
drive’s other users too.

With `nvme-cli`, the same check can show **estimated lifetime write
amplification**. For example, 1.5x means the SSD wrote about 1.5 GB
internally per 1 GB the host sent. Both counters must come from the
same endurance group, which can cover several volumes. If the drive
doesn’t report both counters precisely enough, xchplot2 omits the estimate.
For this job’s scratch writes, check **Resources** in the dashboard.
A missing health reading doesn’t prevent plotting.

`--live` also queries the configured broker if one is saved. Check errors
first. A warning can leave other ways to plot available. For example, a
missing GPU doesn't rule out CPU plotting. [All diagnostic options](../REFERENCE.md#diagnostics)

## Drives, files and space

For a saved fill, replace `DIR` with a directory on a **connected** drive
in the job. This check reads the saved state and inspects the files.

```bash
xchplot2 status DIR --inspect
```

Read the diagnosis and next action. Check which drive is actually mounted
at the reported path before restoring anything. Keep private manifests and
`.xchplot2` records in place.

### Permission denied

Check the path in the error as the account that runs `fill`. On Linux,
`namei -l /mnt/farm/disk1/plots` shows the owner and permissions of each
directory. Substitute your actual path. The account needs search (`x`)
permission on each parent and read, write and search access to the destination.
Keep existing `.xchplot2` records private to their owner. Resume a saved
job under that account.

An ordinary `fill DIR -f FARMER_KEY -c POOL_ADDRESS` works without a local
Chia installation. If you requested `--discover-farm`, check that the
account can read the harvester configuration or specify the destinations
directly. [Replotting](replot.md) also checks the harvester before retiring plots.

### A drive is offline

- **Interrupted while saving the first plan.** If `status` asks you to
  reconnect all drives, do that before running `xchplot2 fill --resume DIR`.
  The drives need a common plan before they can work independently.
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
| Missing, no backup | Stop the writer. Run `xchplot2 fill DIR --repair-only` to restore missing groups, or `xchplot2 fill DIR` to also fill any remaining space. |
| Missing, with a good copy | Pause the destination with `xchplot2 pause DIR --destination DIR --policy-only`. Wait for writing there to stop, restore the original file, then run `xchplot2 resume DIR --destination DIR --policy-only` to clear the pause without starting a stopped job. |
| Damaged | Stop the writer. Restore a good copy or [preserve and rebuild the group](manage-a-fill.md#rebuild-a-damaged-group) with `xchplot2 fill DIR --repair-damaged FILE`. |
| The publication path is occupied | Move the existing file to a safe location. Repeat `fill` to publish the completed group. Other plots can share the directory. |

**During a replot**, put one intact copy on the reviewed destination and
repeat the same `fill` command. For new reviews, xchplot2 checks the saved
SHA-256 and waits for the harvester and farmer to recognize the copy before
retiring another source. [Restore a replacement from backup](replot.md#restore-a-replacement-from-backup)

### Space, RAM or workers are unavailable

Run `xchplot2 plan DIR`. Check available space, `--leave-free` and
`--capacity-bytes` for the named drive. For a local CPU memory limit, the
preview reports the minimum required.

If `fill` says **Waiting for host RAM**, the next step fits the job's
budget, but the computer has too little free RAM right now. Let other
work finish or close an application. Fill retries for up to five minutes.
If it stops, run `xchplot2 fill DIR` on a saved destination to resume.
Raising `--max-host-ram` helps only if the configured limit itself is too
low and the machine has enough free RAM.

For worker availability, open **Workers** or run `xchplot2 status DIR --live`.
An automatic fill can use local resources when they fit. On the worker,
`xchplot2 compute join` offers compute again.

## GPU memory and completed files

A final `[plot] FAILED` line means that invocation stopped. An earlier pass through a shell loop can publish a valid file and a later invocation can fail before publishing its collection. The OS can also change how much VRAM is available while the plotter is running.

1. Read the completion summary and the resume command printed for the failed job. Check any destination to which you moved finished files.
2. To check a finished group, run `xchplot2 verify FILE --full --trials 100` and look for `OK (full proof validation)`. File size and harvester discovery alone cannot establish whether proofs are valid. [Read the verification result](check-a-plot.md#read-the-result)
3. Since 0.15.1, automatic tier selection can retry the active member with less VRAM if host RAM permits. Free GPU memory or add suitable scratch if the job still cannot fit. Run the printed resume command to finish missing work.

A lower tier changes the memory and time needed to generate a member. Given the same identity and parameters, it produces the same plot bytes. [GPU tiers and host memory](hardware.md#memory-requirements)

## A worker registered but has sent no members

Open **Workers** on the plotting machine. Check the worker’s eligibility for the selected k and strength, its available RAM and VRAM, and whether this job still has work to delegate. If the worker is unreachable, check the broker port **and** the worker’s return port from the plotting machine. [Network and firewall checks](compute-network.md)

## Recover an interrupted replot

Resume through an available destination with `xchplot2 fill DIR`. Preserve the saved migration review, journals and controller state. If a replacement came from backup, allow the restored file to pass the saved identity and farming checks before another old plot retires. [Replot recovery](replot.md#back-up-the-migration-and-its-recovery-records)

## Troubleshoot a GPU

- **The Linux desktop froze or restarted during plotting.** Save any
  existing driver messages before rebooting. From a source checkout
  with the post-0.17.0 diagnostic script, run
  `bash scripts/collect-gpu-diag.sh --logs-only`. This reads the current
  boot's kernel messages without starting a plot or opening the GPU.
  If you rebooted after the reset, add `--boot -1` to read the previous
  boot. Review the output for private information before sharing it.
  If the log is unavailable, ask the machine's administrator for GPU
  errors near the time of the reset.

  Avoid repeating the crash on a display GPU. To finish a saved batch,
  use `xchplot2 batch /path/to/job.tsv --resume --devices cpu`. Add
  `--cpu-workers auto` if your configuration disables CPU plotting.
  [Verify completed files](check-a-plot.md#read-the-result) before relying
  on them.

- **Choosing a GPU.** Run `xchplot2 devices` and copy the `--devices`
  selector next to the GPU you want. The order can differ from your
  system monitor. Use `xchplot2 devices -v` for the backend, compute-unit
  count, sort method and physical device ID.

- **A GPU tier exceeds the worker's host RAM budget.** The error shows
  the tier's requirement and the budget left after reservations. Raise
  `--max-host-ram` if it limits the worker, or free host RAM if the
  machine is short. Tiers that fit smaller GPUs can need more host RAM.
  If spilling can cover the shortfall, select a writable disk-backed
  directory with `--temp-dir`. The error also reports when the tier
  still needs more RAM with every eligible table spilled. [Host RAM and
  disk-offload](hardware.md#use-host-ram-and-disk-spill)

- **Integrated Intel Level Zero plotting** can produce invalid plots.
  Automatic plotting and compute offers skip this backend on integrated Intel
  GPUs. Select `--devices cpu` for production on these systems. The numerical
  GPU index remains available for diagnostics.

- **Intel Arc B580 on Linux**. Start with `--tier auto`. On Fedora 45
  with Intel compute-runtime 26.40, Tiny completed a k28 warmup in
  0.17.0. During matching on the next plot, the Linux `xe` driver
  reported a job timeout and reset the compute engine. [Auto (Pool) and
  Minimal completed the benchmark](measurements/gpus.md#december-17-intel-arc-b580).
  If you need Tiny, use a build with the
  [bounded Level Zero transfers](development/gpu-memory.md#minimal-tiny-and-pinned)
  introduced after 0.17.0. The plotter selects them automatically.

  If Level Zero reports device loss (`ze:1879048193`), check the kernel
  journal for an engine reset. To finish a saved batch on the CPU, run
  `xchplot2 batch /path/to/job.tsv --resume --devices cpu`. If you
  disabled CPU workers in your config, add `--cpu-workers auto`.
  Resume keeps validated files and generates the missing ones.

  On Fedora 44 with Intel compute-runtime 26.35, use the default driver
  settings. When spilling, use a disk-backed `--temp-dir`. The regular
  Tiny and Pinned layouts can partition T1 and T2 in host RAM. The packed
  layout uses the GPU. A device-memory handoff with
  `--pipeline-peer-copy on` also uses the GPU to partition T2.

  With AdaptiveCpp 25.10 and Intel compute-runtime 26.22 on Fedora 44,
  a plot can hang during sorting. For that driver and symptom, disable
  direct submission for the plotting process:

  ```bash
  ACPP_VISIBILITY_MASK=ze NEOReadDebugKeys=1 EnableDirectSubmission=0 \
      xchplot2 bench -k 28 --devices 0 -o /scratch
  ```

  After a device loss, verify a completed k28 plot with
  `xchplot2 verify FILE --full` before using that configuration for production.

- **Radeon RX 6800 XT on Linux**. If you see `sq_intr` with `err_type 1`,
  keep the messages **before** the reset. The [Linux GFX10 driver](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/amdkfd/kfd_int_process_v10.c#L59-L64)
  classifies this as an illegal GPU instruction. In [the reported incident](https://github.com/Jsewill/xchplot2/issues/57#issuecomment-7900981907),
  these errors came first. The process crashed after the reset began.
  The log showed no SDMA0 page fault. Avoid rerunning the benchmark on
  a display GPU. The 32 MiB writer window for Linux `gfx1030` k28 plots
  in builds after 0.17.0 is a precaution. The cause remains unconfirmed.

- **Radeon RX 6700 XT on Linux**. Ordinary k26 and k28 plotting uses a 32 MiB
  pinned transfer window and pageable writer slots on `gfx1031`. The
  installation guide describes the driver workaround for an `amdgpu`
  `SDMA0` page fault. [RX 6700 XT on Linux](../INSTALL.md#radeon-rx-6700-xt-on-linux)

- **Radeon RX 6700 XT on Windows**. At k=28 the Minimal, Pinned and Tiny
  tiers use a 32 MiB pinned transfer window and keep the writer slots in
  pageable RAM. If HIP reports a host allocation failure (`hipHostMalloc`)
  while Windows still shows free RAM, retry with `--drain-slots 1` to
  reduce the writer's memory use.

- **Hybrid hosts (NVIDIA + AMD/Intel on the same box)**: a single
  binary handles all visible GPUs. `xchplot2 plot --devices gpu`
  spawns a worker per GPU (use `--devices all` to also add a CPU
  worker); each worker picks the right sort backend at queue
  construction (CUB on NVIDIA, hand-rolled SYCL radix on AMD/Intel)
  via the runtime dispatcher in `SortDispatch.cpp`. No rebuild
  required to add a second-vendor card.

- **`[AdaptiveCpp Warning] [backend_loader] Could not load library:
  /opt/adaptivecpp/lib/hipSYCL/librt-backend-cuda.so (libcudart.so.11.0:
  cannot open shared object file)`**: cosmetic only — AdaptiveCpp
  built with CUDA backend support but no CUDA runtime to load. Happens
  when AdaptiveCpp was installed out-of-band rather than via
  `scripts/install-deps.sh --gpu amd` (which sets
  `-DCMAKE_DISABLE_FIND_PACKAGE_CUDA=TRUE`). To suppress without a
  rebuild: `export ACPP_VISIBILITY_MASK='hip;omp'` so AdaptiveCpp skips
  the CUDA backend probe entirely.

- **`T1 match produced 0 entries`** on RDNA1 (`gfx1010` / `gfx1011` /
  `gfx1012`, including the Radeon Pro W5700 / RX 5700 XT). The
  community `gfx1013` AOT-spoof default was observed to silently
  compile no-op kernel stubs on at least one W5700 + ROCm 6 +
  AdaptiveCpp 25.10 host. Cargo, CMake and the container helper select
  `generic` (SSCP JIT) for RDNA1.
  Follow [AMD target selection](../INSTALL.md#amd-target-selection) for the
  build path and explicit overrides. The startup self-
  test in `SyclBackend::queue()` catches the no-op-kernel case at
  queue construction with a clear exception, so this surfaces
  immediately rather than as empty pipeline output minutes in.

- **`CUB ... invalid argument`** mid-pipeline, or
  **`sycl_backend::queue: device id 0 out of range (found 0 usable
  GPU device(s))`** with `--devices N` while the default selector
  finds a GPU: pre-`762fde2` symptoms of CUB-only sort being
  dispatched against an AMD/Intel device (or being filtered out of
  the device list). The runtime sort dispatcher fixes both — `git
  pull && cargo install --path . --locked` to upgrade the SYCL package.

- **Deep-pipeline diagnostics**: set `--gpu-trace on` for verbose
  per-stage dumps (Xs gen / sort intermediates, T1 match input/output
  samples, AES T-table sanity). Useful when the symptom isn't on the
  list above and you want to localize where the data goes wrong.

[Command reference](../REFERENCE.md)
