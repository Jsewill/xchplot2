xchplot2 — SYCL/AdaptiveCpp binary

This archive includes NVIDIA, AMD, and Intel GPU backends together.
Keep bin/ and lib/ together when moving the extracted directory.
Run ./bin/xchplot2 --help or ./bin/xchplot2 devices from that directory.

Replot a full PoS1 farm

Run this on the harvester to replace eligible PoS1 plots in its configured
plot directories. On a full drive the default can delete old plots to make room.

  ./bin/xchplot2 fill --replot -f FARMER_KEY -c POOL_ADDRESS

Use the farmer public key from chia keys show and the Plot NFT contract
address from chia plotnft show. xchplot2 looks for chia on PATH, then in
the usual install locations. The data directory defaults to CHIA_ROOT if
set, otherwise ~/.chia/mainnet. You can override either with
--chia-executable FILE or --chia-root DIR.

fill plans automatically. For an optional preview, run this without keys.

  ./bin/xchplot2 plan --replot

To keep each old plot until its replacement is ready, add
--replot-delete-ahead off to fill and to any preview.
Resume with ./bin/xchplot2 fill DIR on a member drive.
The farmer, harvester, solver and synced full node must support active PoS2.

Fill drives with one remote worker

To use free space and keep existing plots, run each command from the extracted
xchplot2 directory on the machine named below.

  Machine with the plot drives
    ./bin/xchplot2 fill /mnt/farm -f FARMER_KEY -c POOL_ADDRESS --tui

  Remote worker
    ./bin/xchplot2 compute join

Replace /mnt/farm with your plot directory or the parent of your mounted
plot drives. Use the same kinds of plotting keys as above. The worker
needs no keys or drive paths. The optional --tui opens the dashboard immediately.
On first use, fill starts a compute pool when RAM permits. Leave the worker
running. Press 3 for Workers on the plotting machine to see its deliveries.
If you started fill without --tui, press Enter on an empty line to open the
dashboard. Press q to hide it while plotting continues.

Requirements:
  Linux x86_64 with glibc 2.39+ (Ubuntu 24.04 or a compatible system).
  Or Linux ARM64 with glibc 2.43+ (Ubuntu 26.04 or a compatible system).
  x86_64 with AES, SSSE3, and SSE4.1, or ARMv8-A with crypto extensions.
  Standard OS libraries; GPU plotting also needs a compatible driver.

On Ubuntu 24.04, install the OS libraries with:
  sudo apt install libstdc++6 libnuma1 libelf1t64

NVIDIA: Maxwell or newer; driver 575.57.08+ recommended for CUDA 12.9.1.
AMD: hardware supported by the bundled ROCm 7.1.1 runtime (Ubuntu HIP 7.1.0
and compiler libraries 7.1.1 on ARM64) and a compatible
amdgpu kernel driver; libdrm2 and libdrm-amdgpu1 must be installed.
Intel: an Intel GPU compute driver providing libze_intel_gpu.so.1.
See the installation guide for driver requirements and known limitations.
ARM64 includes CUDA for Linux SBSA and an OpenCL backend for devices with
SPIR-V, Intel USM or fine-grained system SVM, and 64-bit atomics. Plotting
also needs a supported live free-memory counter for the selected adapter.
Every backend needs a matching ARM64 GPU driver. GPU plotting on ARM64
remains experimental.

AdaptiveCpp, LLVM, CUDA and HIP runtimes, the Level Zero loader, and the
SPIR-V translator are included under lib/.
No CUDA, ROCm, LLVM, or AdaptiveCpp development installation is needed.
Dependency licenses are under licenses/.
GPU drivers and core OS libraries are not bundled.

Usage: https://github.com/Jsewill/xchplot2
Installation: https://github.com/Jsewill/xchplot2/blob/main/INSTALL.md
Commands and shared compute: https://github.com/Jsewill/xchplot2/blob/main/REFERENCE.md
Intel settings: https://github.com/Jsewill/xchplot2/blob/main/REFERENCE.md#troubleshooting
Report issues: https://github.com/Jsewill/xchplot2/issues
