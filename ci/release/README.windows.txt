xchplot2 for Windows — SYCL

WARNING: Keep your mainnet plots.
Chia Network says this plot format works on testnet11 and expects changes
before testnet12. These plots will not be valid on mainnet. Replotting can
permanently delete old plots. Only use a separate test farm.

Extract the whole ZIP and double-click bin\xchplot2-gui.exe to open
xchplot2. Keep the extracted tree together. The window uses Microsoft
Edge WebView2 Runtime. Closing the window leaves running jobs active.

For the command line, open PowerShell in the extracted directory and run
.\bin\xchplot2.exe devices -v to see the supported adapters and available memory.
Use --version to identify the build. The CLI works without WebView2.

Try it without Chia or keys

  .\bin\xchplot2.exe practice

This makes a small plot on the CPU, checks full proofs and removes the file.
To try plotting on a phone over a trusted LAN, run .\bin\xchplot2.exe phone
and scan the QR code. Practice plots cannot be farmed.

For a paid compute demo without a wallet, run .\bin\xchplot2.exe market
and press Enter. Paid orders are experimental and use Testnet11 coins only.
An ordinary fill never buys work.

Replot a testnet11 farm

Every PoS2 plot requires a v2 Plot NFT, including for self-pooling.
You can replace PoS1 OG plots, but their pool key cannot be used for
replacements. Do not reuse a v1 Plot NFT.

On the wallet machine, run chia plotnft show. Replace ID with the
chosen Wallet ID.

  chia plotnft inspect -i ID

Check that pool_wallet_info.current.version is 2. Copy the Pool contract
address for that ID from chia plotnft show into POOL_ADDRESS. Avoid the
target address and launcher ID. Use the farmer public key from
chia keys show for FARMER_KEY.

On a full drive the default can delete old plots before replacements are
ready. Add --replot-delete-ahead off to wait for replacements if space
permits. Chia's configured directories are the default. A replot needs a
synced full node with active PoS2, a connected farmer, a compatible
harvester and a running solver.

To preview the replot first, add --plan-only to the command. You can
omit the plotting keys for the preview.

  .\bin\xchplot2.exe fill --replot -f FARMER_KEY -c POOL_ADDRESS

Fill free space with one remote worker

On the machine with the drives, replace D:\Plots with the parent of your
mounted drives. If nothing is mounted beneath it, check the folder itself.
If it shares space with the operating system, mount your drives and retry,
or confirm the folder with --directory-only and reserve space with --leave-free SIZE.
To require mounted drives, use --discover-drives D:\Plots in place of the path.

A fresh fill starts a LAN pool when RAM permits. Reachable workers can
join by default. To approve workers yourself, run
.\bin\xchplot2.exe compute create --no-start --broker-policy approve before the fill.

Use --no-replot to keep existing plots and refuse to resume a replot.
To check the selected drives first, replace --tui with --plan-only.

  .\bin\xchplot2.exe fill D:\Plots --no-replot -f FARMER_KEY -c POOL_ADDRESS --tui

On the worker, leave this running. The worker needs no plotting keys.

  .\bin\xchplot2.exe compute join

Press 3 on the plotting machine for worker deliveries. Press q to hide the
dashboard or Enter on an empty line to reopen it.

Resume a saved job with .\bin\xchplot2.exe fill DIR on an available member drive.
Check a finished plot with .\bin\xchplot2.exe verify FILE --full --trials 100.
If a sample misses any group members, retry with more trials. Recheck
groups from older versions, especially mixed GPU batches.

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
