# xchplot2 command reference

<a name="xchplot2-reference-main"></a>

> [!WARNING]
> This format works on testnet11. These plots will not be valid on Chia
> mainnet. Replotting can permanently delete existing plots.

This guide describes the current checkout.
If you use a release archive, [select its tag](https://github.com/Jsewill/xchplot2/tags)
on GitHub to read the matching reference.
Run `xchplot2 --help` for the command list or `xchplot2 COMMAND --help`
for syntax. Where offered, `COMMAND --help-all` lists the full option set.
In usage lines, `[ ]` marks optional arguments, `|`
separates alternatives and `...` means the argument can repeat. Replace `DIR`
with a directory, `FILE` with a file path and `ID` with the identifier
shown by xchplot2.

The examples use the archive command `xchplot2`. For native CUDA installed
via [Cargo](INSTALL.md#cargo-install) or [CMake](INSTALL.md#build-native-cuda),
substitute `xchplot2-cuda`.

[Plot or resume a batch](#plotting-and-recovery) · [Plan and fill](#grouped-plotting-and-drive-filling) · [Job controls](#revising-a-running-fill) · [Compute](#shared-compute) · [Device and RAM limits](#devices-and-cpu-workers) · [Verify](#verification) · [Bench](#benchmarking)

| Command | What it does | Required input |
|---|---|---|
| [`plan`](guides/fill.md#preview-capacity-and-completion-time) | Preview a layout or list candidate volumes | No keys. Without a path or other selection, lists volumes. |
| [`fill`](guides/fill.md) | Use available space across destinations | Destinations or a plan. Supply [plotting keys](#plotting-keys) for a new job. |
| [`fill --replot`](guides/replot.md) | Replace eligible PoS1 files | Plotting keys for a new job and a [running farm](guides/replot.md#start-a-replot). Early deletion is possible. |
| [`plot`](guides/plot.md) | Create a fixed number of files | Plotting keys for a new job. |
| [`batch`](#batch-manifests) | Execute or resume a manifest | Private job manifest. |
| [`grow`](#growing-an-existing-group) | Add members to one group | Existing ordinary group file. |
| [`status`](guides/manage-a-fill.md) | Inspect a saved job | A directory in the job, a plan or a manifest. |
| [`compute`](guides/compute.md) | Join, use or manage a compute pool | A [compute subcommand](#shared-compute). A worker needs no plotting keys. |
| [`devices`](guides/hardware.md) | List device selectors | No keys or paths. |
| [`practice`](guides/first-plot.md) | Make and check one small CPU plot offline | Optional `--keep FILE.gplot` saves a new file. |
| [`phone`](guides/phone.md) | Check a phone or lend its CPU | Trusted LAN or [private VPN](guides/phone.md#use-a-private-vpn). `--address IP` selects the computer’s private IPv4 address (automatic on LAN), `--port PORT` its port (18447 if available). `--broker IP:PORT` selects an existing pool. Omit it for a temporary test. `--apk FILE` offers a local worker APK. Browser lending requires Linux or Windows. |
| [`market`](#paid-compute) | Buy or offer plotting time with test coins | The [local demo](guides/paid-compute.md) needs no wallet or keys. |
| [`bench`](#benchmarking) | Time synthetic plots | Writable output directory, default current directory. |
| [`verify`](#verification) | Check a file or scan a directory | A plot file, or a directory with `--recursive`. |
| [`doctor`](#diagnostics) | Check this machine and its connections | No keys required. Directories are optional. |

[Dashboard](guides/dashboard.md) · [Troubleshooting](guides/troubleshooting.md) · [Installation](INSTALL.md)

## Plotting and recovery

### Plotting keys

For PoS2, supply `-f` and **either** `-c` **or** `--pool-ph` from a v2 Plot NFT.
Self-pooling uses the same options.
[Find the values in Chia](README.md#quick-start). Never enter a recovery phrase.

| Option | Value |
|---|---|
| `-f`, `--farmer-pk HEX` | Required farmer public key, 96 hex characters. |
| `-c`, `--pool-contract-address ADDRESS` | [v2 Plot NFT pool contract address](guides/plot.md#choose-the-right-plot-nft), beginning with `xch1` or `txch1`. |
| `--pool-ph HEX` | The same contract's `pool_wallet_info.p2_singleton_puzzle_hash` from `chia plotnft inspect`. Accepts 64 hex digits with an optional `0x` prefix. |
| `-p`, `--pool-pk HEX` | OG pool public key, 96 hex characters. Legacy tests only. Replotting rejects OG replacement keys. |

`-S` / `--seed HEX` takes 64 hex characters. Omit it to generate a fresh seed.
Keep saved manifests and private job state confidential. [Security](SECURITY.md)

### Fixed file count

```text
xchplot2 plot -f FARMER_KEY (-c POOL_ADDRESS | --pool-ph HEX) [OPTIONS]
```

Defaults are one file (`-n 1`) in the current directory (`-o DIR` to change
it), one member per file, k28 and strength 2. `-n 3 --group-members 10`
requests three files containing ten members each.
[Plot options and file naming](guides/plot.md#create-and-resume-a-plot)

### Batch manifests

`xchplot2 batch MANIFEST [OPTIONS]` uses the identities and output paths in
the manifest. `-r` / `--resume` preserves validated completed files and
recovers unfinished work. Use the private manifest printed by `plot`.
[Resume a manifest](guides/plot.md#resume-from-a-manifest) · [Manifest fields](guides/plot.md#batch-manifests)

## Grouped plotting and drive filling

```text
xchplot2 plan [OPTIONS] [DIR... | PLAN]
xchplot2 fill [OPTIONS] DIR...
xchplot2 fill [OPTIONS] PLAN
xchplot2 fill --replot [OPTIONS] [DIR...]
```

`plan` is optional. It previews work without plotting. `--save-plan FILE`
exports a preview to a new file. `fill` plans automatically and starts work.
`fill --plan-only` requests a preview instead.
[Save and run a plan](guides/fill.md#save-a-plan-and-run-it-later)

### Choosing destinations

| New ordinary job | Selection |
|---|---|
| `DIR` | Eligible mounted drives beneath the directory. With no child mounts, selects `DIR` itself. A new selection on the system filesystem requires confirmation. |
| `--directory-only DIR` | The named directory itself, even when it contains mounts. |
| `--discover-drives DIR` | Writable data volumes mounted at or below the path, at any depth. Repeat for multiple roots. |
| `--paths-from FILE`, `--paths0-from FILE` | Exact directories separated by newlines or NUL bytes, respectively. `-` reads stdin. |
| `--discover-farm` | Plot directories from the harvester configuration. A fresh replot includes them by default. |

A saved job keeps its selection. [Drive discovery and path lists](guides/fill.md#select-destinations) · [Add destinations](guides/fill.md#add-drives-to-an-existing-fill)

### Farming layout

For an ordinary preview, [`plan DIR --compare`](guides/fill.md#compare-hardware)
adds measured construction history and modeled hardware comparisons when
available. It is off by default.

These limits apply to ordinary `plan` and `fill`. Sizes use bytes or binary
suffixes such as `M` for MiB, `G` for GiB and `T` for TiB.

| Optional setting | Default | Scope |
|---|---|---|
| `-k N`, `-s N` | `28` and `2` | Plot size and strength. Only k28 is for farming. |
| `--group-members auto\|N` | `auto` | Maximum members per file. The last file can be smaller. |
| `-g N`, `--collection N` | Start at 0 for new k28 jobs | Count up from N (0–255) on each physical drive. |
| `--farming-max-eligible-groups N` | New k28 jobs try one first | Hard cap on groups eligible per physical resource per signage point. A supplied profile or saved job keeps its limit. |
| `--farming-objective auto\|idle\|latency\|energy` | `auto` for new k28 plans | [Choose a farming policy](guides/farm-layout.md#choose-a-farming-policy) for group sizing. |
| `--farming-standby-seconds N` | `900` | Assumed HDD idle timer for estimates. Use `0` to disable standby planning. |
| `--farming-wake-ms N` | `0` | Time still needed to wake at lookup. Counts against the lookup budget. |
| `--max-groups N` | No explicit cap | Files per destination directory. |
| `--max-total-members N` | No explicit cap | Members across all files per destination directory. |
| `--capacity-bytes SIZE` | Available capacity | Combined output budget per filesystem. |
| `--leave-free SIZE` | `64M` | Free space reserved per filesystem. |

[Harvester sizing and calibration](guides/farm-layout.md#size-groups-for-your-harvester) · [Shared storage and quotas](guides/fill.md#account-for-shared-storage-and-quotas)

### Fill pace

`fill --pace VALUE` controls when new groups can start across the job.
The default is `unlimited`. The last value wins, including when a command-line
option overrides `pace` in `[fill]`. The saved plan does not store this setting.

| Value | Meaning |
|---|---|
| `unlimited` | Start groups as resources allow. |
| `transition` | Estimate the end of the active PoS1 phase-out from a synced Chia full node. |
| `120/day`, `120members/day`, `2.5s/member` | Average rate in plot group members or time per member. |
| `2T/day`, `500G/6h` | Average rate in estimated finished plot bytes. Scratch and network traffic are excluded. |
| `30d`, `1h30m` | Spread remaining work over this duration from command start. A new invocation restarts the duration. |
| `2027-06-30`, `2027-06-30T18:00Z` | Target the end of the named UTC day or the specified UTC minute. |

Use positive quantities without spaces. Time units are seconds (`s`),
minutes (`m`), hours (`h`), days (`d`) and weeks (`w`). You can also use
`sec`, `min`, `hr` or full words, including plurals. Combine units from
largest to smallest. For example, `1h30m`, `90min` and `1.5hours` are
the same duration. Use the same units for rates, such as `1G/second`,
`120/1h30m`, `2T/week` or `2minutes/member`.

A number before `/` counts members unless it has a size suffix. In a size,
`K`, `M`, `G` and `T` are binary and case-insensitive, so `G`, `GB` and
`GiB` all mean GiB. Use `30m` for 30 minutes and `30M/day` for 30 MiB a day.

Time targets adjust as eligible destinations change. A target is an
estimate. When it passes, the job runs at full speed. Outside the transition
or without recent synced node data, `transition` imposes no delay. The
coordinator checks again as work becomes eligible, at most once a minute.
Use `--chia-root DIR` or `--chia-executable FILE` to select a local node
installation for `--pace transition`.
Pacing never postpones recovery, publication or a replacement owed after
early deletion. [Pace a fill](guides/fill.md#pace-a-fill)

### Replacing an existing farm

**`fill --replot` can delete old plots before their replacements are ready.**
A fresh scan includes configured plot directories and any additional paths.
`plan --replot` previews the selection without deleting plots.

| Optional setting | Default | Effect |
|---|---|---|
| `--replot-source-root ROOT` | All eligible roots | Restrict source files to exact inventoried roots. Repeat to select several. |
| `--replot-max-source-files N` | All eligible files | Cap old files selected for replacement. `--max-groups` limits new output files. |
| `--replot-verification structural\|sampled\|strict` | `strict` for a new [automatic replot pool](guides/replot.md#start-a-replot), otherwise `structural` | Check headers and the chunk index. `sampled` adds full-proof samples for selected groups. `strict` adds them for every group. |
| `--replot-delete-ahead auto\|off\|SIZE` | `auto` | Allow early deletion as needed, forbid it, or cap allocated bytes awaiting ready replacements across the job. |
| `--replot-objective balanced\|continuity\|fastest\|efficient` | `balanced` | [Order drives](guides/replot.md#start-with-a-spare-drive) in a new review. Drives with room come first. `continuity` forbids early deletion. `fastest` favors higher write rates and `efficient` favors local sources. |
| `--chia-root DIR` | `CHIA_ROOT` then `~/.chia/mainnet` | Select Chia's data directory. |
| `--chia-executable FILE` | `PATH` then common install locations | Select the Chia executable for a new local replot. |

[Start or resume a replot](guides/replot.md) · [Validate replacements](guides/replot.md#validate-replacement-files) · [Configure farm services](guides/harvester-setup.md)

### Revising a running fill

Use `status DIR` for a read-only snapshot or `--watch` for repeated output.
For a live view, choose `--tui` or [`--web`](guides/dashboard.md#watch-in-a-browser).
The browser view creates a temporary HTML file. Use `--web-dir DIR` to put
it in an existing private directory instead of the system temporary folder.
Choose only one of `--web`, `--tui` and `--json`. All three are off by default.

`xchplot2 status [DIR | PLAN | --manifest FILE] [--tui | --web | --web-dir DIR] [--watch] [--inspect] [--live]`
reads progress. Without a selector it uses the current directory.
`--inspect` checks outputs and checkpoints. For saved jobs it also shows
[controller recovery](guides/manage-a-fill.md#use-another-machine) guidance.
`--live` also queries services and compute. `--watch` refreshes the report.

For an existing job, `DIR` can be any available destination. The
`pause`, `drain`, `resume` and `retire` commands apply to the **whole
job** unless you select destinations with `--destination DIR`.

| Command | Effect |
|---|---|
| `fill DIR` | Continue the saved job. Explicit options can revise future work. |
| `fill --resume DIR` | Continue with the saved policy. |
| `fill DIR --repair-only` | Rebuild missing groups from a saved ordinary fill, then stop. Preview with `plan DIR --repair-only`. |
| `fill DIR --repair-damaged FILE` | [Preserve one identified file](guides/manage-a-fill.md#rebuild-a-damaged-group) and rebuild it along with missing groups. Preview with `plan DIR --repair-damaged FILE`. |
| `fill --no-resume DIR` | Start a new job with plotting keys. Stop if the directory already belongs to a job. |
| `fill --no-replot DIR` | Use free space only. Ignore configured replotting and stop if an unfinished migration would resume. |
| `pause DIR` | Stop at a safe checkpoint. |
| `drain DIR` | Finish started files and avoid starting more. |
| `resume DIR` | Allow paused or drained work to continue. Starts the job if idle. |
| `retire DIR --destination PATH` | Finish started files and detach a destination, keeping its plots. Use `--policy-only` to leave an idle job stopped. `resume` cannot undo retirement. |

[Change a saved plan](guides/manage-a-fill.md#change-a-saved-plan) · [Control a single drive](guides/manage-a-fill.md#pause-drain-or-resume-work) · [Recovery options](guides/troubleshooting.md)

### Growing an existing group

`xchplot2 grow FILE [OPTIONS]` recovers interrupted construction first.
`--max-members N` sets a total member limit including existing members.
[Grow a group](guides/plot.md#growing-an-existing-group)

### Construction and recovery

`--scratch-write-limit SIZE` caps logical external scratch writes across
all writers. New jobs default to `unlimited`. Use `2TiB` per run,
`2TiB/day` for a rolling 24 hours or `0` to forbid these writes.
Saved fills and replots remember the daily limit and usage on the same
controller and account. A plain size or `unlimited` overrides it for
one run. Other commands start fresh on each run.
[What's counted](guides/fill.md#group-construction-on-your-filesystem)

`--construction auto` selects a method that fits the available RAM and
storage. `-t` / `--temp-dir DIR` is repeatable. Destination scratch defaults
to on without a temporary directory and off with one. Set
`--destination-temp on|off|ssd|hdd` to override that choice.
[Construction methods](guides/construction.md#select-a-construction-method) · [Filesystem support](guides/fill.md#group-construction-on-your-filesystem)

## Plot indices and collections

| Command | `--collection N` | When omitted |
|---|---|---|
| `plot` | Same index for every file, separate group IDs | Index 0 |
| `plot --collection-set NAME` | Start a consecutive run at N, rejecting reserved indices | Start at 0, then find the next free run |
| `plan` or `fill` for a new job | Start at N on each drive and advance once per file | Start at 0 for k28. Smaller test sizes use the original automatic order. |
| Resume | Existing files keep their recorded identities | Saved order |

The optional [`--collection-set NAME`](guides/plot.md#coordinate-separate-plot-runs)
shares one group ID across up to 256 files on the same plotting account.
Names use 1–64 ASCII letters, digits, hyphens or underscores and ignore case.
Omit `--seed` and `--manifest`. With a set, `--resume` selects its last job.

All members of a file share its collection index. [Read member indices](guides/plot.md#plot-indices-and-collections) · [Number files on each drive](guides/farm-layout.md#start-a-collection-sequence-on-each-drive)

## Farm access from a headless host

Use `xchplot2-controller` from the [desktop archive](INSTALL.md#open-the-app)
or a [local app build](gui/README.md#desktop). Run as the user who owns the saved
job. The commands connect to the controller for this installation or
start it locally. For a managed foreground process, use
`xchplot2-controller serve --foreground`.

To share an existing fill on a trusted private network, choose this
computer's LAN or private VPN address and replace `JOB_ID` with the ID printed by `open`.

```bash
xchplot2-controller open /mnt/farm/disk1
xchplot2-controller share JOB_ID "Test farm" 192.168.1.20:18462
```

Give the private invitation to one device. In the other app choose
**Connect to a farm**. Match the ID shown on that device before approval.
[Access, roles and expiry](guides/app.md#connect-a-second-machine)

| Command after `xchplot2-controller` | Effect |
|---|---|
| `status` | Read this installation's jobs and activity. |
| `access` | List pending and approved devices. |
| `approve DEVICE_ID` | Allow viewing. Add `--operator` only to grant requested control of ordinary work. |
| `revoke DEVICE_ID` | Decline the request or remove that device. |
| `invite` | Replace the unused invitation. Approved devices retain access. |
| `private` | End sharing and revoke access. Jobs continue. |

For optional browser access, append `--web CERT.pem KEY.pem` to `share`
in a build with web support. The certificate must be trusted by the browser
for the chosen IP address. The controller shares one job at a time.
[Worker enrollment](#enrolling-workers) is independent of farm access.

## Structured output and review checks

Use these development-build options in clients that need structured
records. Treat reports as private. They can include paths, device
identifiers, payment details or usable invitations.

| Command | Option and result |
|---|---|
| `xchplot2 --version` | `--json` reports build capabilities and available tiers. |
| `devices` | `--json` lists device identifiers and memory readings. |
| `compute members` | `--json` lists memberships. |
| `phone` | `--json` prints a private session record in place of the QR code. |
| `plot`, `batch`, `grow`, `fill`, `status` | `--progress-json` sends framed progress records to standard error. Use separately from interactive progress and the TUI. |
| `market` | `--progress-json` streams private order and connection events. |

Read a framed record from the ASCII record separator (`0x1e`) through
the newline after its JSON object. Standard error can also contain ordinary
diagnostics. Keep standard output for the command result. A progress
record alone doesn't establish successful publication.

For a guarded fill, review `fill --plan-only --json` and supply the
returned `fill_scope` as `--if-scope HEX` on the matching fill.
For `pause`, `drain`, `resume`, `retire` and `fill --cancel-update`,
use `control_scope` from the current `status --json`. If the scope is
missing or changes, inspect the job and repeat the review. A scope
check doesn't grant permission or replace the replot review.

## Shared compute

`xchplot2 compute COMMAND [OPTIONS]` manages pools. A new ordinary `fill`
can start a broker automatically. The default enrollment policy is `open`.
[Set up two machines](guides/compute.md#start-the-pool-and-join-a-worker)

### Enrolling workers

| Run on | Command after `xchplot2 compute` | Effect |
|---|---|---|
| Either machine | `discover` | List nearby and saved pools. Add `--tui` to pick an ID. |
| Worker | `join [--pool ID]` | Lend in the foreground. Add `--tui` for selection and live activity. |
| Worker | `leave [--pool ID]` | Finish accepted work and stop lending. Keep credentials. |
| Plotting machine | `plotting add-pool ID` | Use a pool's workers. Repeat for multiple pools. |
| Plotting machine | `plotting remove-pool ID` | Stop assigning new work to that pool. |
| Broker | `approve [REQUEST]` | List requests or approve the given one. |
| Broker | `deny REQUEST` | Decline a pending request. |

<a name="background-workers-and-brokers"></a>

| Session | Command | Lifetime |
|---|---|---|
| Foreground worker | `compute join` | Until **Ctrl-C** or `compute leave` |
| Background worker | `compute join --background` | Now and at login, until stopped |
| Persistent broker | `compute create` | Runs between jobs |
| Pool for ordinary fills | `compute create --no-start` | Saves settings now. A fill can start its broker when needed. |

[Select a pool](guides/compute.md#select-pools-and-set-enrollment-policies) · [Run at login](guides/compute.md#run-at-login) · [Choose an enrollment policy](guides/compute.md#set-enrollment-policy)

### Networks and dedicated brokers

`compute join --broker HOST:PORT` connects by address. The plotting
machine also needs a route to the worker's port. [Discovery and network checks](guides/compute-network.md#discover-a-broker-or-connect-by-address)

For a worker running inside `fill`, `--compute-listen HOST:PORT` sets the
local address to bind. `--compute-advertise HOST:PORT` gives other plotting
machines the address to reach that worker. Omit both for a normal fill.
Neither option sets the broker's address.

`compute firewall --listen IP:PORT --from PEER_IP --firewall TYPE` previews
a TCP rule for a known private address and port. Repeat `--listen` or
`--from` for more addresses of the same IP family. Omit `--listen` for
a saved pool. Choose `ufw`, `windows` (default on Windows) or `firewalld`
with `--zone NAME`. The command never changes firewall settings.
[Check the connection](guides/compute-network.md#check-the-firewall-and-return-path)

### Overrides and interruption

| Setting | Default | Applies to |
|---|---|---|
| `--compute off` | `auto` | Keep plotting local. |
| `--compute-local off` | `on` | Generate members on pool workers. The plotting machine still writes files. |
| `compute join --lend-when idle` | `available` | Accept work only while idle. |
| `compute join --offer-cpus N` | Automatic | CPU threads offered by the worker. |
| `compute join --offer-ram SIZE`, `--offer-vram SIZE` | Automatic | Host RAM and GPU memory offered by the worker. |

[Limit a worker](guides/compute.md#limit-the-resources-a-worker-lends) · [Tune transfers](guides/scheduling.md#tune-worker-and-transfer-limits) · [When a worker leaves](guides/scheduling.md#recover-unfinished-work-when-a-worker-leaves)

### Generation and delivery

<a name="how-a-fill-uses-additional-gpus"></a>

`compute status --tui` shows the local worker. `compute status --broker auto --tui`
shows the broker. On the plotting machine, **Workers** shows delivered work
and **Operations** shows seconds per newly published member.
[Trace publication](guides/scheduling.md#trace-the-time-to-publication) · [How a fill uses additional GPUs](guides/scheduling.md#read-gpu-scheduling-decisions)

### Membership renewal and revocation

`compute members` lists members. `compute revoke NODE_ID` removes access.
To rotate credentials, use `renew-request`, `renew-sign` and `renew-import`
on the [appropriate machines](guides/compute.md#renew-or-revoke-a-membership).

## Paid compute

Run `xchplot2 market` in a terminal for guided setup. Use
`xchplot2 market COMMAND --help` for all options. This experiment uses
test coins only. Neither `fill` nor `compute join` authorizes spending.
[Try an order and understand the risks](guides/paid-compute.md).

| After `xchplot2 market` | What happens |
|---|---|
| `demo` | Make and check a small plot file through a private local pool. Add `--direct` to skip the pool. |
| `check --public` | Select a live pool and verify a 64 KiB round trip. Use `check NAME` for a saved pool or room, or `check -` to paste a link. No order or wallet. |
| `find` | Browse nearby pools, saved names and configured directories. Use `--saved-only` for an offline list or `--public` to check community pools online. |
| `save NAME -` | Paste a pool, room or direct invitation. Use `save NAME --directory SOURCE` for a community directory. |
| `forget NAME` | Remove a local name. Existing orders and other holders of the link keep their access. |
| `room NAME [POOL]` | Create and save a private room on a public pool. Omit `POOL` for automatic selection. Share the resulting invitation privately. |
| `estimate` | Work out a selling price using your own costs. Runs locally without a node or wallet. |
| `earn --check` | Check the provider's device, RAM and temporary space without listing an offer. |
| `earn --price AMOUNT --payout ADDRESS` | Offer a private direct link. Add `--pool NAME` for a particular pool or room, or `--public` for an automatic public listing. |
| `earn --continuous --price AMOUNT --payout ADDRESS` | Accept prepaid orders at a fixed rate until stopped. Automatically request each payout and wait for confirmation. |
| `pool` | [Host a private relay](guides/market-pool.md). With `--public`, anyone with the pool address and certificate fingerprint can list or request work. |
| `offers LINK...` | Show current offers from providers, rooms or pools. Use `offers --public` to compare public listings without a wallet. |
| `hire LINK... --budget AMOUNT --preview` | Price a complete order. No reservation, keys or payment. |
| `hire LINK... --fill DIR --members N --budget AMOUNT --refund ADDRESS` | [Hire workers for a running fill](guides/paid-compute.md#hire-a-worker-for-a-running-fill). Use `--preview` instead of `--refund` to check the price first. |
| `hire LINK... --budget AMOUNT -f FARMER_PK -c CONTRACT --refund ADDRESS -o DIR` | Reserve work, display wallet instructions and receive files in an existing directory. |
| `status [ID]` | Read local orders. Add `--chain` to check payments on your node. |
| `resume ID` | Continue a buyer's order. If the provider moved, add `--link LINK` for the same identity. |
| `undo ID` | Review the return of a new prepaid deposit during confirmation. Add `--submit` to request it and `--coin COIN_ID` to pick one deposit. |
| `cancel ID` | Ask the provider to stop. Accepts `--link LINK`. On the provider, stop `earn` and use `cancel ID --provider`. |
| `settle ID` or `refund ID` | Review a provider payout or buyer refund. Add `--coin COIN_ID` to select a deposit and `--submit` to send the spend to your test node. |

Use `-` in place of a private link to read it from standard input. Keep
links out of your shell history. The pool listens on TCP 18460 and a
direct provider on TCP 18461 by default. Use `--listen IP:PORT` to select
an interface and `--advertise IP:PORT` for a different reachable address.
With a pool, only the relay needs an inbound port. You can substitute a
saved name for a link, or use `--public` in place of all links with
`hire` and `offers`. A normal `fill` does not start a paid pool.

### Finding and connecting to paid pools

- `find` listens for nearby listings for two seconds. Use `--interface NAME`
  to choose an interface or `--discovery off` to skip LAN discovery.
  `find --directory SOURCE` overrides saved directories for this search.
- `--public` searches your saved directories, or the
  [project list](https://jsewill.github.io/xchplot2/market.json) if none
  are configured. A source can be a JSON file, an HTTPS URL or a public
  pool link. The app checks live connections, accepts one round of
  introductions and remembers confirmed public addresses for seven days.
  A direct invitation never triggers a public search.
- With a pool, `hire` and `earn` try a direct transfer after funding.
  Either side can request `--relay-only` to avoid sharing its IP with
  the other party. The pool still sees both connections.
- `pool --public --discovery on` advertises on the LAN. Optional
  `--name NAME` and `--interface NAME` select a label and interface.
  LAN announcements default to off. Use `--peer LINK` up to eight times
  for public introductions. `--relay-limit SIZE` sets the UTC monthly
  allowance for forwarded bytes. New public pools default to 100 GiB,
  private pools to unlimited. Use `0` for introductions only.

### Prices and limits

- `--asset XCH` (default) uses TXCH with up to 12 decimal places. For a
  test CAT, pass the full 64-digit hexadecimal asset ID and use up to
  three decimal places. Use wallet units for every amount.
- The provider sets a **price per member**. The buyer's `--budget` caps
  the plotting price across all providers, excluding network fees. Optional `--max-price`
  caps each member and `--provider PUBLIC_KEY` selects one provider.
- Both sides default to strength 2 (`-s`) and one member per file
  (`--group-members`). On the provider this is the largest file offered.
  `earn --max-members` limits the total members accepted per run (default 1).
  With [`--continuous`](guides/paid-compute.md#keep-offering-this-computer),
  this is the limit **per order** (default 1,024). This mode excludes
  `--allow-wallet`. An unacknowledged file stops further work.
  `hire --groups` sets the number of files (default 1). `--collection`
  sets their collection (default 0).
- For `hire --fill DIR`, `DIR` selects a live job on this computer under
  the same account. `--members N` caps paid members across providers
  (default 1). The farm supplies keys, strength, collections and group
  sizes. Omit `-f`, `-c`, `-o`, `-s`, `--groups`, `--group-members` and
  `--collection`. This mode requires prepaid orders and compute enabled.
  The buyer uses system temporary space for one member per provider.
  Override it with `-t DIR` or `--temp-dir DIR`.
- `earn` uses `--devices cpu` and the system temporary directory by default.
  Use `-d gpu0`, `--max-host-ram`, `--max-vram` and `--temp-dir DIR` to
  choose other resources. Check them first with `earn --check`.
- The default is `hire --payment escrow --deadline 24h`. Use whole minutes,
  hours or days from `10m` to `7d`. Private providers may enable
  `--allow-wallet` for `hire --payment wallet`. Provider `--auto-settle`
  estimates the fee and submits eligible test spends when an order closes.
- Fund the displayed address with a regular transfer. Prepaid deposits
  allow a buyer-signed undo until a transaction block reaches the deposit
  height plus three. Work requires both six confirmations and a closed
  undo window. Only the amount in signed receipts can go to the provider.
  Wallet payments follow delivery and have no undo window. Either payment
  mode allows refunds of an unspent balance six hours after delivery was due.

### Seller estimates

For the [guided calculator](guides/paid-compute.md#work-out-what-to-charge),
run `xchplot2 market estimate` in a terminal. For a repeatable estimate,
use your own values in place of these examples.

```bash
xchplot2 market estimate --seconds-per-member 4 --upload-mbps 100 \
  --watts 250 --idle-watts 60 --kwh-price 0.15 --margin 20 --asset-value 25
```

| Input | What it measures |
|---|---|
| `--seconds-per-member` or `--sample` | Enter preparation time or time one temporary file. A sample includes startup, assembly and checking the file. It uses the provider's device, RAM and temporary folder options. |
| `--group-members`, `--strength` | Members per file (default 1) and strength (default 2). For a known file size add `--file-bytes` with manual timing. Otherwise the calculator uses the planner's estimate or measures the sample. |
| `--upload-mbps`, `--wait-seconds` | Usable megabits per second and extra seconds per **file** for delays such as buyer verification. Without upload speed you get a cost floor only. |
| `--watts`, `--kwh-price` | Average plotting power and electricity price. Use both together. `--idle-watts` sets power during uploads and waits (defaults to plotting power). |
| `--cost-per-hour`, `--cost-per-gb` | Additional costs per working hour and per decimal GB sent. Omitted costs count as zero. |
| `--margin` | Target percentage of the selling price left after these costs. Defaults to 0. A 20% margin on a cost of 8 gives a selling price of 10. |
| `--asset`, `--asset-value` | TXCH (default) or a test CAT ID and your assumed value for one whole unit. No exchange rate is fetched. |
| `--price` | Compare a candidate price per member against break-even and your target. Requires `--asset-value`. |

Rates round up to a payable amount, using 12 decimal places for TXCH
and three for CATs.
The calculator assumes one upload per file. Include your share of payment
waits in `--wait-seconds`. Unpaid files, retries and time between buyers
can reduce actual earnings. The provider prints preparation time, file
size and upload speed so you can refine the estimate.

### Network fees

The buyer pays two kinds of network fees in **TXCH**, even for CAT orders.

- **Sending funds** — Use your wallet's estimate for each transfer. Its
  fee is extra. Send the full amount shown by xchplot2.
- **Closing the invoice** — The buyer includes a refundable allowance.
  A TXCH deposit includes it in the same transfer. A CAT order requires a
  separate TXCH transfer first. Each prepaid provider has one invoice.
  With `--payment wallet` there's one per file.

`hire --max-fee TXCH` sets the closing allowance **per invoice**.
Omit it to reserve the fast estimate. Check the combined maximum before
paying. A preview without a synced node shows a baseline estimate.

`settle`, `undo` and `refund` measure the completed transaction locally
and ask your node for current rates. Omit `--submit` to review amounts.
The default `--fee auto` normally targets five minutes and prioritizes
undo and deadlines. Use `--fee fast`, `standard` or `economy` to target
one minute, five minutes or one hour. An exact TXCH amount such as
`--fee 0.0002` sets the fee for **each** transaction in the command.
No setting can spend more than the agreed allowance.

Estimates refresh each time you run the command. If fees exceed the
allowance, review a lower fee or wait for rates to fall. A fee of zero
may leave a transaction unconfirmed. No fee guarantees confirmation.

Check `market status ID --chain` for **Pending** or **Settled**.
A normal retry leaves a pending payment alone. To review a higher fee,
run the same command with `--fee fast --coin COIN_ID`. Add `--submit`
to request the replacement. You can also specify an exact higher fee.
The original and replacement spend the same coins, so only one can
confirm. The plotting price and fee limit stay fixed.

### Profiles and test networks

`--profile default` keeps separate records for each role and network.
Use the same profile to resume or settle a job. `--network testnet11`
uses k28. `--network simulator` uses k18 and loopback connections only.
The market finds the Chia CLI on the local machine and uses its root
selection. Override with `--chia-executable FILE` or `--chia-root DIR`.
The commands `market`, `practice` and `phone` run independently of plotting
configuration files.

### Review an order from a client

`market find`, `offers`, `estimate` and `status`
accept `--json`. For a purchase, request `market hire --preview --json`
with the order details. Check `ready`, the sellers, price, fees and
destination. On approval, repeat the request with `--if-quote ID` in
place of `--preview --json`. Use the returned `quote` as the ID.

For `market settle`, `refund` or `undo`, use `--json` without `--submit`
to review the transfers. If approved and a quote is present, repeat the
command with `--json --submit --if-quote ID`. Changed terms or fees
require a fresh review. [Paid order controls](guides/paid-compute.md)

## Configuration and argument files

Command-line options override configuration settings. If the default
configuration file is absent, built-in defaults apply. A file named by
`--config FILE` must exist. Unreadable or invalid configurations stop the
command. [Locations and supported options](guides/configuration.md#choose-a-configuration-file)

### Argument files

Pass `@FILE` to insert whitespace-separated arguments. Use `--paths-from` for destination names that include spaces. [Configure the CLI](guides/configuration.md#argument-files)

## Devices and CPU workers

`xchplot2 devices -v` lists selectors, GPU models and PCI addresses. Use
its numbering even if a GPU monitor lists the devices in a different order.

| `-d` / `--devices` selector | Selection |
|---|---|
| `gpu0` or `0` | First GPU in the xchplot2 list |
| `pci:0000:01:00.0` | GPU at this PCI address. Substitute the address shown on your machine. |
| `gpu` | All eligible GPUs |
| `cpu` or `cpu1` | All available CPU nodes or just node 1 |
| `all` or `gpu,cpu` | Eligible GPUs and available CPU nodes |

[Device selection and defaults](guides/hardware.md#identify-your-device)

### CPU worker count and NUMA

A CPU worker generates one plot at a time using one or more threads.
`--cpu-workers` controls parallelism for ordinary `plot`, `batch` and
`bench`. For `fill`, set the CPU thread budget with `--workers`.

| Option | What it controls |
|---|---|
| `--cpu-workers auto` | Up to four workers per selected CPU node for CPU-only work or one per node with GPUs, subject to RAM and CPU limits. |
| `--cpu-workers N` | Up to N parallel plots per selected node, with N from 1 to 64. |
| `--cpu-workers max` or `off` | Allow up to one per logical CPU or disable CPU workers. |
| `fill --workers N` | Shared CPU thread budget for plotting. |
| `fill --offer-cpus N` | Local generation thread limit within that budget. |

[CPU worker placement, quotas and thread counts](guides/hardware.md#cpu-worker-count-and-numa)

### Batch completion and worker rates

`--verbose` adds per-worker counts and intervals. [Read the rates](guides/hardware.md#batch-completion-and-worker-rates)

### Per-GPU streaming tier

`--tier auto` selects a tier based on available VRAM and host RAM. Both
builds support Pool, Plain, Compact, Minimal and Tiny. Pinned is manual
and SYCL-only. The default VRAM margin is 128 MiB for SYCL and 256 MiB
for native CUDA. [Compare tier requirements](guides/hardware.md#memory-requirements).

For a per-device
override, `--devices gpu,2:tiny` includes all eligible GPUs and requires
Tiny on GPU 2. [Tier precedence](guides/hardware.md#per-gpu-streaming-tier)

### Single-plot multi-GPU strategies

Choose how multiple GPUs cooperate on one plot and check the supported strategies for this build. [Select devices and fit a job in memory](guides/hardware.md#single-plot-multi-gpu-strategies)

## Benchmarking

`xchplot2 bench [OPTIONS]` writes synthetic plots. No keys are required.

| Option | Default | Effect |
|---|---|---|
| `-n N` | `10` | Measured plots per worker used to size the shared queue. |
| `--warmup N` | `1` | Exclude each worker's first N completions. |
| `-o DIR` | Current directory | Write files here. |
| `--keep` | Off | Retain completed files for inspection. |
| `--compute-only` | Off | Add a comparison pass with RAM-backed output when available. |
| `--json` | Off | Emit machine-readable measurements. |

[Benchmark a device and interpret results](guides/verify-and-bench.md#benchmark-a-device)

## Memory requirements

`-M` / `--max-host-ram SIZE` caps plotting RAM. Omit it to use available
memory. With `bench -d cpu` or `batch -d cpu`, `--max-host-ram min` runs
one worker at its lowest supported allowance. For group construction,
specify a positive size or leave the option out.
[CPU worker limits](guides/hardware.md#cpu-worker-count-and-numa)

GPU memory is separate.
`fill --max-vram SIZE` caps GPU memory and `--vram-margin SIZE` leaves
headroom above the modeled peak (default `128M`).
[Memory by tier](guides/hardware.md#memory-requirements)

## Host RAM and disk-offload

`-t` / `--temp-dir DIR` supplies temporary storage. Check which workloads
can [use disk when memory is tight](guides/hardware.md#use-host-ram-and-disk-spill).

## Lower-level subcommands

For a plot you already have, [check a finished file](guides/check-a-plot.md). To time your hardware with synthetic plots, [benchmark a device](guides/verify-and-bench.md#benchmark-a-device).

### Single test plot

Use `test` to generate a raw plot from a known group ID and memo. [Generate a single test plot](guides/verify-and-bench.md#single-test-plot)

### Diagnostics

`xchplot2 doctor [OPTIONS] [DIR...]` reports on this host and the drives
`fill` would select from the supplied paths. It reports skipped drives and
access warnings. Use `doctor --json` to identify the build (`gpu_build`,
either `sycl` or `cuda`) and the current plot format (`plot_format`).
The build identifies the software, even when no GPU is available.
It returns 2 for a failed check. Warnings alone return 0.
[Check this machine](guides/troubleshooting.md#check-this-machine)

| Option | Default | Effect |
|---|---|---|
| `--replot` | Off | Require a readable Chia configuration and executable. |
| `--live` | Off | Check the local Chia harvester, farmer, PoS2 solver and selected compute pools. With directories, compare loaded paths to `.plot` and `.gplot` files recursively. On Linux, also check [NVMe wear](guides/troubleshooting.md#check-this-machine) when available. |
| `--compute-directory DIR` | Default compute directory | Check a different compute configuration and, with `--live`, its selected brokers and workers. |
| `--inspect` | Off | With `--live` and a directory, read the public headers of listed plots and compare their identities and group details with Chia. |
| `-v`, `--verbose` | Off | Show all unmatched paths and scan errors. The default shows up to three examples of each. |
| `--chia-root DIR`, `--chia-executable FILE` | [Automatic lookup](guides/replot.md#chia-settings-and-defaults) | Select a Chia installation. |
| `-c ADDRESS`, `--pool-contract-address ADDRESS` | Omitted | Check the address format. With `--live`, check for a v2 Plot NFT and its pooling mode. A v1 match is an error. A missing version produces a warning. |
| `--json` | Off | Print checks with a status and details. |
| `-q`, `--quiet` | Off | In text mode, show warnings and errors only. |

### Verification

Use `xchplot2 verify [OPTIONS] [--] FILE` to check one plot or
[`xchplot2 verify DIR --recursive`](guides/check-a-plot.md#check-a-directory)
to scan a directory. Neither requires farming keys.

**Upgrading from 0.17.0?** Recheck groups with 0.18.0 for per-member
coverage and progress reporting. The older version can report `OK` even if the
sample misses a member. See [Check a finished plot](guides/check-a-plot.md).

| Option | Default | Effect |
|---|---|---|
| `-n N`, `--trials N` | `100` | Sample this many random challenges. N must be a positive integer. |
| `--recursive` | Off | Check the `.gplot` files under the supplied directory. Report overlapping members and continue after individual failures. |
| `--incremental DIR` | Off | With `--recursive`, store successful checks and the last complete inventory in an existing private directory. Report missing members on later scans of the same root. `--no-incremental` skips the cache and inventory. |
| `--idle-only` | Off | With `--recursive`, [wait for idle hardware](guides/check-a-plot.md#check-plots-while-the-machine-is-idle) before checking each file. Uses the CPU unless you select GPUs. `--no-idle-only` removes the wait. |
| `--progress`, `--no-progress` | Automatic on a terminal unless quiet | Show or hide periodic trial and member counts on standard error. |
| `--json` | Off | Print results as JSON. Diagnostics still go to standard error. |
| `--full` | Off | Reconstruct and validate a proof for every quality chain found. With the default, only quality chains are sampled. |
| `-d SPEC`, `--devices SPEC` | Eligible GPUs with CPU fallback for `--full` | Choose devices for the proof candidate search. `cpu` runs the entire check on the CPU. `gpu` or a specific GPU requires GPU search. `all` or a list including `cpu` permits CPU fallback. GPU selectors require `--full`. |
| `-v`, `--verbose` | Off | Report the devices that actually searched for candidates when a chain was found. |
| `-q`, `--quiet` | Off | Suppress the trial summary while retaining the result and errors. Choose either quiet or verbose output. |
| `--config FILE` | Uses the normal [configuration lookup](guides/configuration.md#choose-a-configuration-file) | Load saved verification settings. Command-line options override them. |

For a specific GPU, use its xchplot2 index (for example `gpu0`) or PCI address (for example `pci:0000:01:00.0`). Separate multiple selectors with commas. `xchplot2 devices -v` lists them. GPU-accelerated full verification is available from 0.15.1. The CPU completes and validates each sampled proof.

In JSON, compare `members_sampled` with `member_count` for the file or
each completed scan result. A member counts once even if it produced
many chains. A required GPU failure reports `device-unavailable`.
Recursive scans set `device_error: true` and stop, including when GPU
discovery fails before the first file. If the cache is missing at startup,
the scan stops with `history_error: true` and `inventory_status: "unavailable"`.
Use `--no-incremental` to proceed without it.

A `cache-write-failed` row means a completed check could not be saved for
reuse. The scan continues. If you interrupt a recursive check, the
`interrupted` row identifies the active file and reports completed
`trials` and `requested_trials`. The next scan checks that file again.

Each `duplicate` result pairs the current `path` with another file in
`detail`. The `duplicates` count includes each reported pair. A group
can appear in several pairs.

A file with a recognized signature and an unsupported header version
reports `unsupported-format`. The scan counts it as inconclusive,
keeps the last complete inventory and continues.

If a CPU check still lacks memory or threads after a single-threaded
retry, the result is `resource-unavailable`. The scan stops, counts that
file as inconclusive and preserves the previous complete inventory.

| Exit status | Meaning |
|---:|---|
| 0 | The requested sample passed with at least one quality chain from every member. |
| 1 | An option is invalid, or the specified config file could not be read or parsed. |
| 2 | A check failed, a required GPU was unavailable, or a scan detected duplicate or missing members. |
| 4 | A sample was inconclusive, there were no plots to check, the requested history or idle readings were unavailable, or verification was interrupted. |

[Check a finished plot and interpret the result](guides/check-a-plot.md)

### Parity checks

Use `parity-check` with the test binaries from a development build. [Run the parity checks](guides/verify-and-bench.md#parity-checks)

### Shell completions

Generate the completion script for Bash, zsh, or fish. [Configure the CLI](guides/configuration.md#shell-completions)

## Troubleshooting

Start with the symptom, check the job or device, then follow the recovery action. [Recover from common problems](guides/troubleshooting.md)

## Plotting controls

Set run-specific limits as flags and recurring limits in the matching config section. [Configure the CLI](guides/configuration.md#plotting-controls)

### Environment variables

Find the standard environment settings for account directories, Chia and runtime loading. [Configure the CLI](guides/configuration.md#environment-variables)
