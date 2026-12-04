xchplot2 — native Windows CUDA binary

Run .\bin\xchplot2.exe --help or .\bin\xchplot2.exe devices.
Add the extracted bin directory to PATH to run the CLI elsewhere.

Replot a full PoS1 farm

Run this in PowerShell on the harvester to replace eligible PoS1 plots in
its configured plot directories. On a full drive the default can delete old
plots to make room.

  .\bin\xchplot2.exe fill --replot -f FARMER_KEY -c POOL_ADDRESS

Use the farmer public key from chia keys show and the Plot NFT contract
address from chia plotnft show. xchplot2 looks for chia.exe on PATH, then
in the usual per-user and system-wide install locations. The data directory
defaults to CHIA_ROOT if set, otherwise .chia\mainnet in your user profile.
You can override either with --chia-executable FILE or --chia-root DIR.

fill plans automatically. For an optional preview, run this without keys.

  .\bin\xchplot2.exe plan --replot

To keep each old plot until its replacement is ready, add
--replot-delete-ahead off to fill and to any preview.
Resume with .\bin\xchplot2.exe fill DIR on a member drive.
The farmer, harvester, solver and synced full node must support active PoS2.

Fill drives with one remote worker

To use free space and keep existing plots, run each command from the extracted
xchplot2 directory on the machine named below.

  Machine with the plot drives
    .\bin\xchplot2.exe fill D:\Plots -f FARMER_KEY -c POOL_ADDRESS --tui

  Remote worker
    .\bin\xchplot2.exe compute join

Replace D:\Plots with your plot directory or the parent of your mounted
plot drives. Use the same kinds of plotting keys as above. The worker
needs no keys or drive paths. The optional --tui opens the dashboard immediately.
On first use, fill starts a compute pool when RAM permits. Leave the worker
running. Press 3 for Workers on the plotting machine to see its deliveries.
If you started fill without --tui, press Enter on an empty line to open the
dashboard. Press q to hide it while plotting continues.

x86_64 requirements:
  Windows 10 22H2, Windows 11, or Windows Server 2022/2025, x86_64.
  CPU with AES, SSSE3, and SSE4.1 instructions.
  NVIDIA Maxwell or newer GPU; driver 576.57+ recommended for CUDA 12.9.1.

The ARM64 archive requires Windows 11 ARM64 with crypto extensions and a
compatible ARM64 NVIDIA driver for CUDA 13.4.2. Its CUDA targets cover
Turing and newer GPUs.

CUDA and the Microsoft C/C++ runtime are linked statically. The archive
needs no development toolkit. Use xchplot2 --version to identify the
installed build. Dependency notices are in licenses/.

First Ctrl-C or Ctrl-Break finishes the current plot; a second aborts.
Use --resume with the saved manifest to continue an interrupted job.
The default config is %APPDATA%\xchplot2\config.toml.
Use --temp-dir to select a disk with enough free space for spill files.
Plot files can use a writable destination such as exFAT. If the destination
cannot protect private job records, xchplot2 keeps them under %LOCALAPPDATA%.
Grouped construction requires reliable file identity, locking and write-through
publication. See the installation guide for filesystem and spill requirements.

After restarting a drained background worker, run xchplot2 compute resume to
accept new tasks. Windows plotting and background services are experimental.

Usage: https://github.com/Jsewill/xchplot2/tree/cuda-only
Installation: https://github.com/Jsewill/xchplot2/blob/cuda-only/INSTALL.md
Commands and shared compute: https://github.com/Jsewill/xchplot2/blob/cuda-only/REFERENCE.md
Report issues: https://github.com/Jsewill/xchplot2/issues
