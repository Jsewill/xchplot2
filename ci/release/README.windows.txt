xchplot2 — Windows SYCL/AdaptiveCpp binary

Run .\bin\xchplot2.exe --help or .\bin\xchplot2.exe devices.
Add the extracted bin directory to PATH to run the CLI elsewhere.

Replot a full PoS1 farm

In PowerShell on the harvester, set the paths to the farm's Chia data
directory and installed chia.exe. Preview the configured drives first.
If chia.exe is on your PATH, (Get-Command chia.exe).Source shows its path.

  $farm = "$env:USERPROFILE\.chia\mainnet"
  $chia = "C:\path\to\chia.exe"
  .\bin\xchplot2.exe plan --replot --chia-root $farm --chia-executable $chia

To replace the selected old plots, use the same paths and your plotting keys.

  .\bin\xchplot2.exe fill --replot --chia-root $farm --chia-executable $chia -f FARMER_KEY -c POOL_ADDRESS --tui

On a full drive the default can delete whole old plots to make room.
Add --replot-delete-ahead off to both commands to require room for the
replacement first. Resume with .\bin\xchplot2.exe fill DIR on a member drive.
The farmer, harvester, solver and synced full node must support active PoS2.

Fill drives with one remote worker

To use free space and keep existing plots, run each command from the extracted
xchplot2 directory on the machine named below.

  Machine with the plot drives
    .\bin\xchplot2.exe fill D:\Plots -f FARMER_KEY -c POOL_ADDRESS --tui

  Remote worker
    .\bin\xchplot2.exe compute join

Replace D:\Plots with your plot directory or the parent of your mounted
plot drives. Use the farmer public key in hex from chia keys show and the
pool contract address from chia plotnft show on your Chia wallet machine.
On first use, fill starts a compute pool when RAM permits. Leave the worker
running. Press 3 for Workers on the plotting machine to see its deliveries.

x86_64 requirements:
  Windows 10 22H2, Windows 11, or Windows Server 2022/2025, x86_64.
  CPU with AES, SSSE3, and SSE4.1 instructions.
  NVIDIA: Maxwell or newer; driver 576.57+ recommended for CUDA 12.9.1.
  AMD: a Windows HIP-capable GPU and an Adrenalin driver with HIP runtime 6.
  Intel: a GPU and graphics driver supporting Level Zero.

The x86_64 ZIP includes all three GPU backends, AdaptiveCpp, LLVM, CUDA runtime,
HIP runtime compiler libraries and device bitcode, the Intel Level Zero
loader and SPIR-V translator, and Microsoft Visual C++ runtime DLLs.
No CUDA, HIP/ROCm, or oneAPI SDK installation is needed. Install your normal
graphics driver and keep the complete bin/ tree together.
AMD's graphics driver supplies the HIP runtime (amdhip64_6.dll).
The Radeon compiler uses the Windows temporary directory even for plots
generated in RAM. If you change that directory, point both TMP and TEMP
to an existing folder your plotting account can write to.

The ARM64 ZIP requires Windows 11 ARM64 with crypto extensions. It includes
CUDA 13.4.2 (Turing and newer), Level Zero, and OpenCL, with native ARM64
runtime libraries. Each backend needs a compatible ARM64 graphics driver.
OpenCL requires SPIR-V, Intel USM or fine-grained system SVM, and 64-bit
atomics and a supported live free-memory counter for the selected adapter.
There is no native Windows ARM64 HIP runtime in AMD's SDK.

Plot files can use a writable destination such as exFAT. If the destination
cannot protect private job records, xchplot2 keeps them under %LOCALAPPDATA%.
Grouped construction requires reliable file identity, locking and write-through
publication. See the installation guide for filesystem and spill requirements.

Windows support is experimental, including GPU plotting. After restarting a
drained background worker, run xchplot2 compute resume to accept new tasks.
Dependency notices are in licenses/.

First Ctrl-C or Ctrl-Break finishes the current plot; a second aborts.
Use --resume with the saved manifest to continue an interrupted job.
The default config is %APPDATA%\xchplot2\config.toml.
Use --temp-dir to select a disk with enough free space for spill files.

Usage: https://github.com/Jsewill/xchplot2
Installation: https://github.com/Jsewill/xchplot2/blob/main/INSTALL.md
Commands and shared compute: https://github.com/Jsewill/xchplot2/blob/main/REFERENCE.md
Report issues: https://github.com/Jsewill/xchplot2/issues
