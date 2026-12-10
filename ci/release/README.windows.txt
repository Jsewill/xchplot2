xchplot2 for Windows — SYCL

Open a PowerShell window in the extracted directory containing bin. Run
.\bin\xchplot2.exe devices -v to see the supported adapters and available memory.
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

  .\bin\xchplot2.exe fill --replot -f FARMER_KEY -c POOL_ADDRESS

For an optional preview before you run that fill, use .\bin\xchplot2.exe plan --replot.
The preview needs no plotting keys.

Fill free space with one remote worker

On the machine with the drives, give the directory containing your mounted
plot drives. This keeps existing plots and starts a LAN pool when RAM permits.
Reachable workers can join by default. To approve workers yourself, run
.\bin\xchplot2.exe compute create --no-start --broker-policy approve before the fill.

  .\bin\xchplot2.exe fill D:\Plots -f FARMER_KEY -c POOL_ADDRESS --tui

On the worker, leave this running. The worker needs no plotting keys.

  .\bin\xchplot2.exe compute join

Press 3 on the plotting machine for worker deliveries. Press q to hide the
dashboard or Enter on an empty line to reopen it.

Resume a saved job with .\bin\xchplot2.exe fill DIR on an available member drive.
Check a finished plot with .\bin\xchplot2.exe verify FILE --full --trials 100.

System requirements

Windows x86-64 needs Windows 10 22H2, Windows 11 or Server 2022/2025 and
a CPU with AES, SSSE3 and SSE4.1. Windows ARM64 needs Windows 11 and crypto
extensions. Native Windows GPU plotting is experimental.

NVIDIA x86-64 supports Maxwell and newer with CUDA 12.9.1 (driver 576.57+
recommended). ARM64 CUDA requires Turing or newer and a compatible ARM64
driver for CUDA 13.4.2. On x86-64, AMD needs an Adrenalin driver with HIP 6
and a writable Windows temp directory. Intel needs a Level Zero driver. The
ARM64 build includes Level Zero and OpenCL. AMD HIP is available on x86-64.

When a destination cannot protect private job records, back up the account's
%LOCALAPPDATA%\xchplot2 state alongside the plot drive. Use --temp-dir to
select scratch. See the install guide for filesystem and driver requirements.

Dependency notices are in licenses/.

Installation and driver requirements
  https://github.com/Jsewill/xchplot2/blob/main/INSTALL.md
Plotting, compute policies and recovery
  https://github.com/Jsewill/xchplot2/blob/main/REFERENCE.md
Report an issue
  https://github.com/Jsewill/xchplot2/issues
