# Use the xchplot2 app

Open **xchplot2** to try a plot, fill drives or check a job from another
device. The [desktop downloads](../INSTALL.md#open-the-app) include the
window, CLI and [terminal dashboard](dashboard.md) starting with 0.19.0.
You don’t need a browser or an account to open the window.

> [!WARNING]
> Use a **testnet11** farm. These plots won't work on mainnet. Keep your
> mainnet plots. Replotting can permanently delete existing files.

## Try it without a farm

[Open the launcher](../INSTALL.md#open-the-app). Choose **Try a practice
plot**. The app makes one small CPU plot, verifies proofs and removes the
test file. You don't need Chia, a wallet or any keys.

To save a copy, open **Find a feature**, choose **Make a practice plot**
and give **Keep** a new file path.

![The xchplot2 start screen with Fill my farm, Open job, practice, lending and connection options](../site/screens/app-start.png)

Want to explore first? Select the illustration or **Take the tour**.
Cedar Farm uses fictional data. The tour doesn't run jobs, connect to other computers or make payments.
Choose **Exit tour** to return to your own setup.

## Fill a test drive

On the Linux or Windows computer with the drives, choose **Fill my farm**.

1. Leave **Use free space** selected. Choose **Add folder** or **Paste paths**.
   A parent folder selects the eligible drives mounted beneath it. With
   no child mounts, xchplot2 can use the folder itself. Choose **Directory only**
   to target just the folder. To add the harvester’s configured directories,
   select **Include Chia’s plot folders**.
2. Enter your **farmer public key** and the **pool contract address** for
   a [v2 Plot NFT](plot.md#choose-the-right-plot-nft), even for self-pooling.
   Never enter a wallet seed phrase. Leave optional settings blank for
   automatic choices. Use **Find a setting** to look up a limit by name or
   CLI flag.
3. Choose **Review fill**. Check every destination and the limits. If a
   drive is missing, reconnect it and repeat the review. If you intend to
   use the system drive, reserve space with **Leave free** and confirm the
   selection when prompted. To try just [one member](fill.md#start-with-one-member),
   set **Maximum total members** to 1.
4. Choose **Start fill**. A new fill can advertise a volunteer compute pool
   on your LAN. See [compute access](compute.md) before using a shared network.
   Filling free space never hires a seller or authorizes deleting old plots.

![Fill setup showing the two plotting modes and destination choices](../site/screens/app-fill.png)

**Replacing PoS1 plots?** Read the [replot requirements](replot.md) first.
A new **Replot** includes Chia’s plot folders by default, even when you add
a test folder. Add each drive separately or use **Find drives under a
parent folder**. To use only the paths you supply, clear **Include Chia’s
plot folders** and remove any **Farm config** entries.

Under **Early deletion allowance**, choose **Wait for replacements** if
you have room for the first new plots. Otherwise, the default can remove
old plots first to make room. **Set a size limit** caps early deletion
across all drives combined. Choose **Rehearse replot** and check every
source and planned deletion before you select **Authorize replot**.

## Follow a job

On **Overview**, select a worker to see deliveries, the center plotter to
open the job, or a drive to check its progress. The map follows the selected
job. The lines show work flowing through the plotter. They don't indicate
a direct network connection. A worker can have past deliveries and be
offline now.

The map shows up to four contributors and twelve drives. Use **Workers**
and **Drives** for the full lists. A live drive label is for monitoring.
To change a drive, open its saved job and confirm the path in **Drives**.
A group can take many members to finish. If the file count isn't changing,
check **Activity** for work in progress.

![Cedar Farm example with plotting pace, worker shares and drive activity](../site/screens/app-tour.png)

| I want to… | Open |
|---|---|
| Check space or a missing drive | **Drives** |
| See how the machine is being used | **Resources** |
| See which machine has delivered work | **Workers** |
| Investigate a failed task | **Activity**, then the task and its plotter messages |
| Test files or diagnose this computer | **Verify plots** or **Diagnostics** |
| Find another command or setting | **Find a feature** or press **/** outside a text field |

Closing the window leaves the controller and running jobs active. Keep the
computer awake and the user session signed in. Reopen the same app and
choose **My farms**. To open a CLI job or a job missing from the list,
choose **Open job** and select a saved destination. Opening a job reads its
status. It doesn't restart a stopped writer.

**Pause** takes effect at a safe checkpoint. **Drain** lets work already
underway finish. Check that the change has taken effect before unplugging a
drive. For a stopped writer, [resume the saved job](manage-a-fill.md).
Removing a recent farm from the list leaves the job and files in place.

## Connect a second machine

**To contribute compute**, open **Add worker** on the plotting computer.

1. On the other computer, choose **Lend this device**. Under **Volunteer
   pool**, choose **Find pools** to check saved pools and your local network.
   Match the pool ID on both computers. If the pool doesn't appear, enter
   its address or use an invitation.
2. Keep **This session only** for a trial. To share less, choose **Only
   when idle** or open **Resource limits**. **More settings** holds the
   network and device options.
3. Choose **Continue**, check the pool and limits, then **Start lending**.
   Approve the request on the plotting computer if the pool requires it.

Closing the window leaves the worker running. To stop, open **Workers**.
A worker gets no farm controls. For a phone, see [phone lending](phone.md).

**To use another volunteer pool**, open **Compute pools → Add a pool**
on the plotting computer. Choose **Find pools** and check the pool ID
before continuing. To stop sending new work, open **Find, check or remove
a pool → Remove a pool from plotting** and select the pool. Accepted work
can finish. You can add the saved pool again later.

Looking for **Switchboard**? Choose **Find paid pools** in the lending dialog.
It uses [test coins](#try-paid-compute). Searching won't list your computer.

![Lend this computer with separate volunteer and paid pool searches, a schedule and resource limits](../site/screens/app-lend.png)

### Connect a phone or tablet

To **lend CPU time**, choose **Workers → Add worker → Connect a phone**
on Linux or Windows. Choose **Show QR code**, then **Start phone session**.
Scan the code on the phone. [Pair the worker](phone.md) and compare the
two IDs on both screens before approving. Once the phone is lending,
choose **Run k18 check** in the same window.
Lending gives the device no control over your job.

To **view or manage a farm**, use a farm invitation. Use a trusted LAN or
connect both devices to the same private VPN.

1. On the farm computer, open the saved job. Choose **My farms → Connect
   another device**. On Android, use **Need the Android app?** to
   [install xchplot2](../INSTALL.md#android) before you create the invitation.
   Check the network address. Choose **Private VPN** if both devices use
   that network. Choose **Create invitation**.
2. On the other device, choose **Connect to a farm**. Scan the QR code
   in the mobile app or paste the private link. Name the device, choose
   **Viewer** or **Operator**, then **Request access**. The invitation
   is good for one request within five minutes.
3. On the farm, **Review** the request. Match the ID on both screens.
   Choose **Allow viewing** for progress and alerts. Use **Allow operator**
   only for someone who should change the selected job. Decline unexpected
   requests.

On a paired device, select **Compute**, **Plotter** or the drive count
to see totals. The owner’s computer keeps the worker names and drive
paths private. The Android example shows a viewer checking a test farm.

![Android farm overview with Viewer access, two published groups and no unavailable drives](../site/screens/app-android.png)

**If the phone can’t connect**, choose **Can’t connect?** under the
invitation on the computer. Check local network permission on the phone.
On Linux or Windows, **Show firewall steps** prepares commands for the
phone’s private IP and the actual port. If your Wi-Fi prevents devices
from communicating, use an approved [private VPN](phone.md#use-a-private-vpn)
and create a new invitation with the computer’s VPN address.

An operator can pause, drain or resume an ordinary fill. To let an operator
start a new fill, the owner must first review it locally, select **Allow a
paired operator to start this fill once** and connect the operator. Operators
cannot authorize a replot, spend money or invite devices.

A controller shares one job at a time. In **My farms**, check the selected
farm and the age of its readings before acting. Revoke a device or choose
**Stop sharing** on the farm to end access. Access also expires after
30 days or when the controller restarts. Existing work and separate worker
memberships continue. If you see **Access ended**, request a new invitation.

**Browser access** is optional. For builds with this feature, enable
**Also allow web browsers** and select a certificate chain and TLS key
in PEM format. The browser must trust the certificate for the chosen IP
address. The native app uses the invitation to verify the controller
without these files. For a local status page without a listener, see
[Watch in a browser](dashboard.md#watch-in-a-browser).

## Try paid compute

Open **Paid compute → Try both sides** for a demonstration without a wallet.
Live orders are experimental. Use a simulator or testnet11 funds only.

**To buy**, open **Paid compute → Buy**.

1. Choose **Help my fill** and select a running fill’s folder, or choose
   **Buy plot files** to receive complete files in an output folder.
2. Choose **Find paid pools** and select **Switchboard**. For a private
   order, choose **Saved pools** or paste an invitation under **More ways
   to connect**. **Nearby** includes local listings on Linux and Windows.
3. Choose **Compare offers** to pick a seller, or let the quote compare
   matching sellers. A working pool can have no offers. Refresh later or
   change pools without restarting the order.
4. Set the quantity and budget. Choose **Review quote** and check the
   destination, providers, fees and refund address. Reviewing a quote
   reserves nothing. Approve funding in your wallet.

![Selecting Switchboard while preparing to hire for a running fill](../site/screens/app-hire.png)

### Other paid compute tools

- **Price calculator** estimates costs from a time you enter or measure.
  In **Sell → Offer this computer**, choose **Find paid pools** to list
  through a pool. Anyone on a public pool can see your provider ID, rate
  and payout address. Check the offer before publishing.
- **Orders** shows deliveries and payments. Check an existing order before
  retrying a purchase. The order's state determines whether you can resume,
  settle, undo or request a refund. Check the amounts and destination first.
  **Submit** sends the reviewed settlement, undo or refund to the node
  without another prompt from your wallet.
- **Pools & rooms → Find pools** checks your saved public directories.
  If you haven't saved any, it checks the project directory, which includes
  Switchboard. You can also manage saved connections or host a room.

To try Switchboard from **Lend this computer**, select **Find paid pools**.
Choose **Check relay** to test the connection or **Sell here** to set up
your offer. **Back to volunteer setup** keeps your lending settings.

**Can't see Switchboard?** Under **Paid compute → Profile & network**, check
that you selected **Testnet11**. If you use a custom directory, try a new
profile to check the project list without changing your saved connections.
Switch back to the original profile to manage existing orders.

![Switchboard in the live public pool results with Sell here and Check relay](../site/screens/app-paid-pools.png)

See [paid compute](paid-compute.md) for wallet setup, what a prepaid
order covers and how recovery works.
