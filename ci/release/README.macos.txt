xchplot2 for Apple Silicon — experimental

Use macOS 26 or later on an Apple Silicon Mac. Keep bin, lib and licenses
together. The CPU plotter and the Metal GPU plotter share this download.

Keep your mainnet plots. This format works on Chia testnet11 and will not
be valid on mainnet. Use a separate test directory and a v2 Plot NFT,
including for self-pooling.

Open Terminal in the extracted directory. Check the build and the GPU.

  ./bin/xchplot2 --version
  ./bin/xchplot2 devices -v

To try the CPU without keys, run a small benchmark in a writable directory.

  ./bin/xchplot2 bench -k 18 -n 3 --devices cpu --cpu-workers 1 -o .

To try Metal instead, replace --devices cpu --cpu-workers 1 with --devices
gpu0. Check a small plot before starting a large job. Farming-size k28
Metal plotting is experimental.

Use plot or batch to create single-member files and verify to check them.
Grouped construction, plan, fill, replotting and compute pools require the
Linux or Windows builds.

Installation and platform limits
https://github.com/Jsewill/xchplot2/blob/main/INSTALL.md#apple-silicon
