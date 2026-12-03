xchplot2 — Windows SYCL/AdaptiveCpp binary

Run .\bin\xchplot2.exe --help or .\bin\xchplot2.exe devices.
Add the extracted bin directory to PATH to run the CLI elsewhere.

Fill drives with one remote worker

Use two machines on the same LAN. Run each command from the extracted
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
