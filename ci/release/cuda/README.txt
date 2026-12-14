xchplot2 for Linux — native CUDA

WARNING: Keep your mainnet plots.
Chia Network says this plot format works on testnet11 and expects changes
before testnet12. These plots will not be valid on mainnet. Replotting can
permanently delete old plots. Only use a separate test farm.

Open a terminal in the extracted directory containing bin. Run
./bin/xchplot2 devices -v to see the supported adapters and available memory.
Keep the extracted tree together. Use --version to identify the build.

Replot a testnet11 farm

For v2 pooling, use a v2 Plot NFT. A v1 Plot NFT still works with xchplot2
when your wallet or pool uses v1, including on testnet. On the wallet
machine, run chia plotnft show. Replace ID with the chosen Wallet ID.

  chia plotnft inspect -i ID

Check pool_wallet_info.current.version (1 or 2). Copy the Pool contract
address for that ID from chia plotnft show into POOL_ADDRESS. Avoid the
target address and launcher ID. For OG plots, replace -c POOL_ADDRESS
with -p POOL_KEY. Use the farmer public key from chia keys show for FARMER_KEY.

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

Linux needs glibc 2.35+, GLIBCXX_3.4.30, and either x86-64 with AES,
SSSE3 and SSE4.1 or ARMv8-A with crypto extensions. ARM64 CUDA targets
Linux SBSA. The CUDA 12.9.1 archive supports NVIDIA Maxwell and newer with
a compatible driver (575.57.08+ recommended). The CUDA runtime is included.

Dependency notices are in licenses/.

Installation and driver requirements
  https://github.com/Jsewill/xchplot2/blob/main/INSTALL.md
Plotting, compute policies and recovery
  https://github.com/Jsewill/xchplot2/blob/main/REFERENCE.md
Report an issue
  https://github.com/Jsewill/xchplot2/issues
