xchplot2 for Apple Silicon — experimental

Use macOS 26 or later on an Apple Silicon Mac. The CPU plotter and the
Metal GPU plotter share this download.

Keep your mainnet plots. This format works on Chia testnet11 and will not
be valid on mainnet. Use a separate test directory and a v2 Plot NFT,
including for self-pooling.

Open xchplot2.app in Finder. The app includes the plotter and runtime.
This experimental build is ad hoc signed. If macOS blocks it, see the
installation guide below. Closing the window leaves running jobs active.

Keep the extracted folder together to use the bin and lib shortcuts.
For the command line, open Terminal there and check the build and GPU.

  ./bin/xchplot2 --version
  ./bin/xchplot2 devices -v

Try the CPU without Chia or keys. This creates a small practice plot,
checks full proofs and removes the file.

  ./bin/xchplot2 practice

To try plotting on a phone over a trusted LAN, run ./bin/xchplot2 phone
and scan the QR code. Practice plots cannot be farmed.

For a small CPU benchmark, run this in a writable directory.

  ./bin/xchplot2 bench -k 18 -n 3 --devices cpu --cpu-workers 1 -o .

To try Metal instead, replace --devices cpu --cpu-workers 1 with --devices
gpu0. Check a small plot before starting a large job. Farming-size k28
Metal plotting is experimental.

Use plot or batch to create single-member files and verify to check them.
Grouped construction, plan, fill, replotting and the compute commands
require Linux or Windows.

For a paid compute demo without a wallet, run ./bin/xchplot2 market and
press Enter. Orders on Mac are limited to single-member files. Paid orders
are experimental and use Testnet11 coins only.

Installation and platform limits
https://github.com/Jsewill/xchplot2/blob/main/INSTALL.md#apple-silicon
