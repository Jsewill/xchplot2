xchplot2 — native CUDA binary

Extract the archive, then run:
  ./bin/xchplot2 --help
  ./bin/xchplot2 devices

Fill drives with one remote worker

Use two machines on the same LAN. Run each command from the extracted
xchplot2 directory on the machine named below.

  Machine with the plot drives
    ./bin/xchplot2 fill /mnt/farm -f FARMER_KEY -c POOL_ADDRESS --tui

  Remote worker
    ./bin/xchplot2 compute join

Replace /mnt/farm with your plot directory or the parent of your mounted
plot drives. Use the farmer public key in hex from chia keys show and the
pool contract address from chia plotnft show on your Chia wallet machine.
On first use, fill starts a compute pool when RAM permits. Leave the worker
running. Press 3 for Workers on the plotting machine to see its deliveries.

Requirements:
  Linux x86_64 or ARM64 with glibc 2.35+ and libstdc++.so.6 with GLIBCXX_3.4.30.
  Updated Ubuntu 22.04 or newer provides these runtime libraries.
  x86_64 CPU with AES, SSSE3, and SSE4.1, or ARMv8-A CPU with crypto extensions.
  NVIDIA Maxwell or newer GPU with a compatible driver.
  NVIDIA driver 575.57.08 or newer is recommended for CUDA 12.9.1.
  The ARM64 archive targets CUDA's Linux SBSA platform.

The CUDA runtime is linked into the executable. No CUDA toolkit is needed.
Use xchplot2 --version to identify the installed build.
Use xchplot2 plan to preview drive layouts, xchplot2 fill to populate them,
and xchplot2 compute to enroll workers or manage shared plotting.

Usage and installation: https://github.com/Jsewill/xchplot2/tree/cuda-only
Commands and shared compute: https://github.com/Jsewill/xchplot2/blob/cuda-only/REFERENCE.md
Benchmarks: https://github.com/Jsewill/xchplot2/blob/cuda-only/BENCHMARKS.md
Report issues: https://github.com/Jsewill/xchplot2/issues

Dependency licenses are in licenses/. The bundled CPU solver includes the
growing-buffer correction in contrib/pos2-solver-candidates.patch.
