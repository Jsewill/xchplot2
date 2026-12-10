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

- **Listing visible GPUs**: `xchplot2 devices` prints id, name, backend,
  VRAM, compute-unit count, and which sort path each device will use
  (CUB on cuda-backend devices when this build links CUB; SortSycl
  otherwise). Use the printed `[N]` index with `--devices N` for
  `plot` / `batch`.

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

- **Intel Arc B580 on Linux**. On Fedora 44 with Intel compute-runtime
  26.35, use the default driver settings. Tiny and Pinned partition
  host-backed and spilled T1 and T2 tables in host RAM to avoid an
  intermittent `xe` compute-engine timeout. The GPU still matches
  entries and sorts each bucket. A device-memory handoff with
  `--pipeline-peer-copy on` uses the GPU to partition T2.
  Use a disk-backed `--temp-dir` when spilling. If the device reports
  another reset, resume the batch with `--resume --devices cpu` to
  generate the missing plots on the CPU.

  With AdaptiveCpp 25.10 and Intel compute-runtime 26.22 on Fedora 44,
  a plot can hang during sorting. For that driver and symptom, disable
  direct submission for the plotting process:

  ```bash
  ACPP_VISIBILITY_MASK=ze NEOReadDebugKeys=1 EnableDirectSubmission=0 \
      xchplot2 bench -k 28 --devices 0 -o /scratch
  ```

  After a device loss, check the kernel journal and verify a completed k28
  plot with `xchplot2 verify FILE --full` before using that configuration for
  production.

- **Radeon RX 6700 XT on Linux**. Ordinary k=28 plotting uses a 64 MiB
  pinned transfer window and pageable writer slots on `gfx1031`. The
  installation guide describes the driver workaround for an `amdgpu`
  `SDMA0` page fault. [RX 6700 XT on Linux](../INSTALL.md#radeon-rx-6700-xt-on-linux)

- **Radeon RX 6700 XT on Windows**. At k=28 the Minimal, Pinned and Tiny
  tiers use a 64 MiB pinned transfer window and keep the writer slots in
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
  pull && cargo install --path . --force` to upgrade.

- **Deep-pipeline diagnostics**: set `--gpu-trace on` for verbose
  per-stage dumps (Xs gen / sort intermediates, T1 match input/output
  samples, AES T-table sanity). Useful when the symptom isn't on the
  list above and you want to localize where the data goes wrong.

[Command reference](../REFERENCE.md)
