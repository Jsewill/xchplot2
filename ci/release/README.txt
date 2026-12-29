xchplot2 for Linux — SYCL

WARNING: Keep your mainnet plots.
Chia Network says this plot format works on testnet11 and expects changes
before testnet12. These plots will not be valid on mainnet. Replotting can
permanently delete old plots. Only use a separate test farm.

Open bin/xchplot2-gui to start xchplot2. Keep the extracted tree together.
The window uses WebKitGTK 4.1 (libwebkit2gtk-4.1-0 on Ubuntu). To launch
it from your application menu, choose Settings → Add or update shortcut.
Repeat if you move the folder. Closing the window leaves jobs active.

For the command line, open a terminal in the extracted directory and run
./bin/xchplot2 devices -v to see the supported adapters and available memory.
Use --version to identify the build. The CLI works without WebKitGTK.

Try it without Chia or keys

  ./bin/xchplot2 practice

This makes a small plot on the CPU, checks full proofs and removes the file.
To try plotting on a phone over a trusted LAN, run ./bin/xchplot2 phone
and scan the QR code. Practice plots cannot be farmed.

For a paid compute demo without a wallet, run ./bin/xchplot2 market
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

  ./bin/xchplot2 fill --replot -f FARMER_KEY -c POOL_ADDRESS

Fill free space with one remote worker

On the machine with the drives, replace /mnt/farm with the parent of your
mounted drives. If nothing is mounted beneath it, check the folder itself.
If it shares space with the operating system, mount your drives and retry,
or confirm the folder with --directory-only and reserve space with --leave-free SIZE.
To require mounted drives, use --discover-drives /mnt/farm in place of the path.

A fresh fill starts a LAN pool when RAM permits. Reachable workers can
join by default. To approve workers yourself, run
./bin/xchplot2 compute create --no-start --broker-policy approve before the fill.

Use --no-replot to keep existing plots and refuse to resume a replot.
To check the selected drives first, replace --tui with --plan-only.

  ./bin/xchplot2 fill /mnt/farm --no-replot -f FARMER_KEY -c POOL_ADDRESS --tui

On the worker, leave this running. The worker needs no plotting keys.

  ./bin/xchplot2 compute join

Press 3 on the plotting machine for worker deliveries. Press q to hide the
dashboard or Enter on an empty line to reopen it.

Resume a saved job with ./bin/xchplot2 fill DIR on an available member drive.
Check a finished plot with ./bin/xchplot2 verify FILE --full --trials 100.
If a sample misses any group members, retry with more trials. Recheck
groups from older versions, especially mixed GPU batches.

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
