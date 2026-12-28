# xchplot2 GUI plan

**Development build.** [Use the app](../app.md) or
[build and test it](../../gui/README.md). The desktop window, local
controller and opt-in remote access share a single interface. Android
and iOS use it as companion clients. Phone compute has its own
[pairing and limits](../phone.md).

This document records the design goals and acceptance checks. Its mockups
use fictional data. They don't establish platform coverage or measured
performance. For the 0.18.0 downloads, see the [terminal and browser
dashboards](../dashboard.md).

A farmer should be able to open **xchplot2**, select a folder, review the
drives and start filling. They can close the window, check progress from a
phone and return tomorrow to the same job. No terminal, external browser,
cloud account or separate web server setup should be needed.

![Proposed xchplot2 desktop overview showing work flowing from four machines to twelve drives, progress on disk and seconds per member](../images/gui-overview.png)

## What users launch

Use **xchplot2** in the app menu, window title, notifications, About screen
and package instructions. Use the [project mark](../../site/assets/mark.svg).
Switchboard is the visual design's working name and the name of the
[public compute pool](../paid-compute.md#try-switchboard). Reserve that
label in the app for the pool.

| Platform | Entry point |
|---|---|
| Windows | Double-click `xchplot2-gui.exe`. Start the GUI and its background processes without a console window. |
| Linux | Run `xchplot2-gui` directly from the archive. Include an `xchplot2.desktop` entry and icon for the application menu. |
| macOS | Open `xchplot2.app` from Finder or the Dock. |
| Android and iOS | Tap the **xchplot2** app icon. Pair with a farm or use supported local features. |
| Headless hosts and containers | Connect from an authorized app or opt into browser access. Keep the CLI and TUI usable on their own. |

Ship the launcher **alongside the CLI in every desktop release package**.
Start the matching backend from that package even when another build is on
the search path. Distinguish installed backends in the launcher when
necessary. Preserve standalone CLI builds through Cargo and CMake without
a GUI toolchain, web runtime or desktop session.

## What the first window does

- **Fill my farm** opens the destination picker. Show eligible mounted drives, an
  option to use only the selected directory, estimated completion, scratch,
  memory and which machines can help. Use the planner internally. A separate
  planning step is optional. Show the network and plot-format warning before
  starting. Ordinary fill never authorizes replotting or spending. Offer
  **Replot** separately with a rehearsal before authorizing any deletion.
- **Open job** reconnects to a running or saved job, including one started
  from the CLI. A returning user sees the last farm, any action needed and
  when its controller last answered.
- **Lend this device** opens local resource limits, pool selection, work
  delivered and **Stop lending**. A worker can use this screen without
  having a farm of its own.
- **Connect to a farm** requests access to an existing controller. A machine
  without plotting hardware can still manage an authorized farm.
- **Try a practice plot** runs a small local check where supported. Keep the
  interactive tour separate, with fictional data and no access to a real
  wallet, filesystem or farm.

Keep the single-drive path short. With several controllers, **My farms**
summarizes capacity, active work, pace, expected finish and issues per farm.
Drill down to a job, drive, worker or order. Show the selected farm and
affected scope before every change. Never combine stale readings with live
totals without identifying the gap.

## Who can control a farm

**Lending compute grants no farm access.** Keep **Add worker** and **Connect
to a farm** separate, including their pairing requests and credentials.
An open pool, an approved worker, a paid order and a shared LAN confer no
management rights. The same phone can lend to one farm and view another.

| Access | What it allows |
|---|---|
| Worker | Accept assigned work, return results and manage this device's contribution within local limits. |
| Viewer | Read the approved farm's progress, resource summaries and alerts. Hide paths and identifying details by default. |
| Operator | View and start ordinary jobs on approved destinations, pause, drain and resume within the granted scope. |
| Owner | Manage grants and authorize sensitive actions, including retirement, deletion and spending. Keep wallet approval separate. |

Worker membership is independent of the three farm roles. A farm owner
cannot override a worker's resource limits. A seller sees their offers,
orders, deliveries and receipts. The buyer's destination paths, private
memos and keys stay on the buyer's machine.

1. Keep remote management off by default. An owner opens **Connect another
   device** on the controller and offers a short-lived pairing request by
   QR code or link. Both devices show the farm and requested access.
2. Request viewer access by default. Until the owner approves the device,
   role and scope, grant no access. Allow review and revocation per farm.
   Authenticate remote connections over HTTPS. Keep drive retirement,
   early deletion and ownership transfer approvals on the controller.
3. Check every read, subscription and change at the controller. Reject
   unauthorized operations even if sent directly. Apply the same checks to
   indirect actions such as resuming a replot, importing a plan or changing
   a running job. A routine operation must never expand deletion or spending
   authority.
4. On revocation, stop the affected streams and reject further requests.
   Losing a management session leaves existing jobs and separate compute
   memberships alone. Show when each change takes effect.

Test a worker trying to view a farm, a viewer trying to pause it and an
operator trying to authorize deletion or payment. Repeat after revocation
and after switching farms. Check both the app and the controller response.

## How the pieces fit

| Part | Responsibility |
|---|---|
| Shared interface | Svelte 5 and TypeScript components, custom CSS, SVG diagrams and Canvas for dense charts. Build static assets with Vite. Bundle fonts, artwork and assets for offline use. |
| Native launcher | Tauri 2 opens a local application window. Use platform file pickers, notifications and lifecycle controls. Users need no Node.js installation. |
| Rust controller interface | Expose a versioned, typed set of operations over local process communication and optional authenticated remote access. Report backend capabilities and granted permissions separately. |
| Existing xchplot2 engine | Own planning, admission, device selection, worker leases, identities, proofs, saved state, file publication, replot safeguards and payment rules. |

Share one component library between the bundled app and the optional
browser view. Keep text selectable and forms keyboard accessible. Load
the native window from packaged assets. Opening it needs no HTTP listener.
Keep the native bridge private to the packaged interface. On phones,
handle permissions, power and memory pressure through the platform's
[mobile controls](mobile.md#platform-choices).

Start with [structured status](../manage-a-fill.md#inspect-saved-work)
using `xchplot2 status DIR --watch --json`. Reuse the
[live dashboard feed](../../src/host/GroupDashboardFeed.hpp) for readings
that saved status lacks. Add structured responses where missing. Never
parse terminal prose or accept arbitrary shell commands from a client.
Keep [private HTML status](../dashboard.md#watch-in-a-browser) available
without opening a port. The optional web service can embed the same assets
as the app, following the [phone server](../../tools/phone/http.rs).

The controller and plotting processes outlive the window. Closing the
last view detaches it. Make stopping a job a separate action. On
reconnect, identify the job and drive by saved identity, read the current
revision and reconcile outstanding actions before enabling changes. Show
**Pending** until the controller confirms the change at a safe
checkpoint. If a reply is lost, check the request's recorded outcome before
retrying. Never replay an offline queue of writes.

Each controller retains its own jobs, storage and writer locks. If one
goes offline, show its last confirmed state and age. Other farms continue.
A future scheduler could coordinate willing workers across controllers
to minimize time to final publication. First measure the benefit, respect
each owner's limits and prevent double assignment. A combined view alone
does not transfer ownership or allocate compute.

## Screens and feature coverage

The prototype covers 131 example workflows, including 34 for paid compute.
Its reference lists the 66 CLI commands and subcommands reviewed against
`298ef86`. Make every applicable [CLI operation](../../REFERENCE.md) available
from the GUI. Compare the controls, defaults and results with the installed
build's help and structured responses. A phone or Mac can manage an
authorized Linux fill even when it cannot run that job locally. Explain
unavailable features and offer a compatible controller where possible.

| Screen | Decisions and actions |
|---|---|
| Overview and activity | Show durable capacity, seconds per new member, estimated finish, bottleneck and next action. Separate generation, transfer, assembly and publication. Include recent decisions and a timeline of waits. |
| [Plot jobs](../plot.md) | Practice, plot, batch, grow, plan and fill. Compare plans, choose devices, collections, group sizes, construction, pacing and resource limits. Show defaults, overrides and units. |
| [Drives and recovery](../manage-a-fill.md) | Map drives, add capacity, pause, drain, resume, retire, inspect and repair. Under a drive, **Update saved location** reconnects an existing copy. It never moves files. |
| [Replot](../replot.md) | Rehearse a rolling replacement. Show spare space, minimum farming capacity, early deletion exposure, published replacements, harvester acknowledgment and retired originals separately. |
| [Resources](../dashboard.md) | Graph CPU, GPU, RAM, VRAM, network, scratch and drive use. Show limits, available sensors, estimates and missing readings. Offer a focused view per device. |
| [Workers and pools](../compute.md) | Distinguish lending from using one or more pools. Cover discovery, enrollment, policies, membership, renewal, revocation, service controls, connectivity, contribution and limits. Include [phones](mobile.md). |
| Verification, diagnostics and tools | [Verify files or a farm](../check-a-plot.md), explain coverage and repairs, run doctor, inspect hardware, [benchmark](../verify-and-bench.md), review configuration and find advanced options. |

### Paid compute

Keep [paid orders](../paid-compute.md) separate from volunteer enrollment.
Show the active profile, network and asset throughout. The existing
experiment uses **Testnet11 test coins only**.

- **Buy** for a running fill or order complete files. Compare providers,
  delivery routes and split quotes. Review amounts, fees, deposits,
  cancellation terms and refund destination before reserving.
- **Sell** once or continuously. Estimate costs and a rate from measured
  throughput, power and electricity price. Set payout details, availability,
  resource limits and when to stop taking work.
- **Orders** follow an invoice through funding, proof checks, acceptance,
  receipt, settlement and refund. Keep file publication distinct from
  payment. Reconcile interrupted orders, duplicate deposits, lost receipts
  and timeouts against the saved order and node before retrying.
- **Pools and rooms** include private invitations, saved pools, LAN and
  public listings, direct or relayed connections and [hosting limits](../market-pool.md).

Use exact integer units for TXCH and test CAT amounts. Show any separate
allowance, network fees and applicable undo window. Leave wallet approval
in the wallet. Keep secrets out of links, notifications, logs and command
previews. Offer **Try both sides** without a wallet.

[View the proposed paid compute screen](../images/gui-paid-compute.png)

### Visual and interaction rules

Use the [site palette and typography](../../site/assets/base.css), Barlow
for headings and body text, Fira Mono for technical labels, mint for primary
actions and orange for emphasis. Use one set of buttons, forms, dialogs,
tables and charts. All secondary page actions should match **Add worker**.
Offer dark, light and high-contrast themes, adjustable density and reduced
motion. Pair color with text and make charts readable with a keyboard and
screen reader.

On a desktop, place the farm map, pace and worker shares together. On
[phones](../images/gui-phone.png), lead with progress and anything needing
attention, then open details with a tap. Support touch, keyboard navigation,
visible focus, search by goal or flag and contextual help. Keep the eight
guided examples for filling, replotting, adding a worker, lending a phone,
buying, selling, recovering an order and recovering a job.
Explain what stopped, what continues, whether it will retry and the next
safe action. Offer an alert when intervention is needed and one when it
clears.

## Performance targets

Measure these targets before making performance claims. Aim for a usable
local window in under one second from cold start, feedback within 100 ms,
smooth 60 fps interactions and one to four visible telemetry updates per
second. Target under 150 MiB of additional memory, less than 0.5% of one
CPU core while idle and under 1% loss in end-to-end plotting throughput.

Collect telemetry once per controller. Send a snapshot followed by changes
using local events or server-sent events for remote views. Bound message
sizes, queues, history and logs. Resync slow clients from a fresh snapshot.
Render only visible rows, load detail views on demand and suspend hidden
charts. Viewing a farm must not wake sleeping drives. Make physical
inspection explicit.

## Implementation and acceptance

1. **Launch and inspect.** Open from an extracted package without a terminal
   or browser. Show devices, diagnostics and a saved job offline. Verify a
   missing backend produces an actionable explanation.
2. **Plan and write.** Compare the GUI review with the CLI on the same
   inputs. Change a drive after review and require revalidation before
   writing. Keep all engine limits in force.
3. **Manage and reconnect.** Close the window during publication. Reopen
   from another approved device, lose a pause acknowledgment and confirm
   the job applies the change once. Verify isolation between farms.
4. **Recover and replot.** Remove a drive, change a mount and interrupt
   verification. Confirm missing replacements block unsafe retirement and
   that unrelated work can continue.
5. **Connect workers.** Test open and restricted pools, a revoked worker,
   a blocked connection and a phone going to sleep. Check that finished
   work is counted once and that no worker gains farm access.
6. **Exercise paid orders.** Test buyer, seller and interrupted settlement
   in the [simulator](../../CONTRIBUTING.md#test-paid-orders-without-a-wallet)
   before enabling testnet controls.
7. **Qualify packages.** Check each desktop launcher, mobile pairing,
   optional web access, upgrades with saved jobs, assistive technology and
   CLI-only builds. Compare the same fill with the GUI closed, local and
   remote. Measure time through final publication, memory including the
   webview, idle CPU, GPU contention and drive wakeups on small and large
   farms.
