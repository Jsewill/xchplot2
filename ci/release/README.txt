xchplot2 for Linux — SYCL

Open a terminal in the extracted directory containing bin. Run
./bin/xchplot2 devices -v to see the supported adapters and available memory.
Keep the extracted tree together. Use --version to identify the build.

Replot a full PoS1 farm

On the harvester, replace FARMER_KEY with the public key from chia keys show
and POOL_ADDRESS with the Plot NFT contract address from chia plotnft show.
An OG pool uses -p POOL_KEY in place of -c POOL_ADDRESS.

On a full drive the default can delete old plots before replacements are
ready. Add --replot-delete-ahead off to wait for replacements if space
permits. Chia's configured directories are the default. A replot needs a
synced full node with active PoS2, a connected farmer, a compatible
harvester and a running solver.

  ./bin/xchplot2 fill --replot -f FARMER_KEY -c POOL_ADDRESS

For an optional preview before you run that fill, use ./bin/xchplot2 plan --replot.
The preview needs no plotting keys.

Fill free space with one remote worker

On the machine with the drives, give the directory containing your mounted
plot drives. This keeps existing plots and starts a LAN pool when RAM permits.
Reachable workers can join by default. To approve workers yourself, run
./bin/xchplot2 compute create --no-start --broker-policy approve before the fill.

  ./bin/xchplot2 fill /mnt/farm -f FARMER_KEY -c POOL_ADDRESS --tui

On the worker, leave this running. The worker needs no plotting keys.

  ./bin/xchplot2 compute join

Press 3 on the plotting machine for worker deliveries. Press q to hide the
dashboard or Enter on an empty line to reopen it.

Resume a saved job with ./bin/xchplot2 fill DIR on an available member drive.
Check a finished plot with ./bin/xchplot2 verify FILE --full --trials 100.

System requirements

Linux x86-64 needs glibc 2.39+ and AES, SSSE3 and SSE4.1. Linux ARM64
needs glibc 2.43+ and ARMv8-A crypto extensions. On Ubuntu install
libstdc++6, libnuma1 and libelf1t64. AMD also needs libdrm2 and libdrm-amdgpu1.

For GPU plotting install a matching driver. NVIDIA x86-64 supports Maxwell
and newer with CUDA 12.9.1 (driver 575.57.08+ recommended). AMD needs a GPU
supported by the bundled HIP runtime. Intel needs the Level Zero compute
driver. ARM64 GPU plotting is experimental. The install guide lists driver,
OpenCL and ARM64 requirements. Development toolkits are unnecessary.

Dependency notices are in licenses/.

Installation and driver requirements
  https://github.com/Jsewill/xchplot2/blob/main/INSTALL.md
Plotting, compute policies and recovery
  https://github.com/Jsewill/xchplot2/blob/main/REFERENCE.md
Report an issue
  https://github.com/Jsewill/xchplot2/issues
