# Try paid plotting

Use [xchplot2 0.18.0 or later](../INSTALL.md#binary-archives).
**Experimental, test coins only.** The payment contract hasn't been
independently audited. This plot format is for testing.

```bash
xchplot2 market
```

**Press Enter** to try both sides on this computer. A provider makes a
small plot file. The buyer downloads it, checks proofs and signs a receipt.
The demo checks the payout and removes its temporary files. You don't need
Chia, a wallet or plotting keys.

To lend a computer to your own farm for free, use
[`compute join`](compute.md). A regular `fill` never spends coins or
lists your hardware for hire.

On [Apple Silicon](../INSTALL.md#apple-silicon), use single-member files
and connect through a pool or invitation. Hiring for a running fill and
discovering offers on the LAN require Linux or Windows.

## Try Switchboard

Switchboard is the first public xchplot2 compute pool. Test the connection
without installing Chia, listing your computer or buying anything.

```bash
xchplot2 market check --public
```

Look for **64 KiB verified and acknowledged**. That means both ends
connected through the relay. Run `xchplot2 market offers --public` to
check prices. A healthy pool may have no sellers available.

In the [desktop preview](app.md#try-paid-compute), choose **Lend this
device → Find paid pools**, then **Check relay** under Switchboard. Select
**Continue** and look for **Relay verified**. The **Volunteer pool** search
only checks saved and nearby pools.

Buying instead? In **Paid compute → Buy**, choose **Help my fill** or
**Buy plot files**. Select **Find paid pools → Switchboard → Compare offers**.
You can check prices without placing an order.

| I want to… | Next step |
|---|---|
| [Sell spare compute](#keep-offering-this-computer) | Choose **Offer this computer** and enter `public` when asked where to offer. |
| [Speed up a running farm](#hire-a-worker-for-a-running-fill) | Keep `fill` running. In a second terminal choose **Help a running fill**. |
| [Buy complete files](#try-it-with-another-person) | Choose **Buy plots**. Enter `public` to compare offers or paste an invitation. |
| [Work with someone I know](#share-a-pool) | Create a private room and send one link. Neither side needs a port forward. |

Buyers and sellers need a synced Testnet11 node and the Chia CLI.
Use a test wallet. The buyer approves each deposit. The pool never
holds the funds. The buyer checks proof samples and signs receipts
automatically. **Start with a small order.** Samples can miss damage,
and a buyer can withhold a receipt after receiving a file.

Public offers show your price, provider ID and payout address. The
pool sees connection addresses and transfer sizes. Once a deposit
is confirmed, the parties can see each other's IP addresses when
trying a direct connection. Choose **relay only** or add `--relay-only`
to `earn` or `hire` to skip that attempt. Transfers are encrypted either way.

## Work out what to charge

Choose **Estimate a selling price** in `xchplot2 market`. You can also
press **Enter** at the price prompt in **Offer this computer**. Nothing
is listed during the estimate.

1. Enter the time to prepare one member, including assembly. If you
   don't know it, press **Enter** to time one temporary file. Check
   the device and space before confirming.
2. Enter your usable upload speed in **Mbps**, average power in **watts**
   and electricity price per **kWh**. A power meter at the wall covers
   the whole computer. If it uses less while uploading, enter that
   separately. Include hardware wear or metered data if you pay for them.
3. Choose a margin. Use `0` to cover the costs you entered. To convert
   the result to a test price, enter an assumed value for one TXCH or
   one CAT in the same currency. Leave it blank for costs only.

Check **Break-even** and **Suggested rate**. Even a quick GPU can spend
most of the order waiting for an upload. You can [compare a different
speed or price](../REFERENCE.md#seller-estimates) without plotting again.

## Try it with another person

The buyer needs a farmer public key, a v2 Plot NFT contract
address and space for a k28 file. **Never paste a seed phrase or private
key.** Agree on the asset first. For a CAT, compare its full asset ID.

1. **Provider** — [Make a private room](#share-a-pool), then choose **Offer this computer**. Start with one member. Set a
   price and your test wallet's receive address. Enter the same
   [room name](#share-a-pool) you chose when you created the invitation.
2. **Buyer** — Choose **Buy plots**, paste the link and review the price
   and network fee allowance.
   You can decline here without reserving work. To continue, enter your
   public plotting details, a wallet address for refunds and an existing
   output folder. Confirm the reservation.
3. **Buyer** — Send the exact **Wallet amount** to **Send to**. Use a
   regular wallet transfer with **wallet clawback off**. Pay the wallet
   fee on top. For a CAT order, send the TXCH allowance first and wait
   for the separate CAT address. Leave both programs running.
4. **Provider** — Open `market` again. Choose **Review local orders**,
   pick the order, then **Review payout**. Check the amount and address
   before you confirm. Allow time for confirmation before the displayed
   refund time.

Each side checks the deposit with its own node. The buyer adds its private
plot memo locally and checks full proofs at sampled challenges for every
member. A receipt authorizes payment for the files accepted so far.
Settlement returns any unused balance to the buyer.

**Why is the deposit larger than the price?** Your wallet pays to send
the deposit. The order also sets aside test XCH to pay for closing it.
The person closing the order can spend up to that allowance on a
payout, undo or refund. You get the unused portion back. The provider
receives the agreed price for accepted work.
You can [set a limit and review the fee](../REFERENCE.md#network-fees).

## Hire a worker for a running fill

The buyer needs **Linux or Windows** for this option. Leave your
[ordinary fill](fill.md) running with compute enabled. You can keep your
own workers connected. Use a v2 Plot NFT for the farm. The provider needs
no farm keys.

The buyer lists providers that support the same plot format. A paid
member can join the running job only if its identity, strength and
member index match the work the farm still needs.

1. **Provider** — For strength 2, run `xchplot2 market`, choose **Offer this computer**
   and enter `public` or use a [private room](#share-a-pool). For another
   strength, add `--strength N` to the [earn command](#keep-offering-this-computer)
   using the farm's strength for `N`. A single member per delivery is
   enough, even for large groups.
2. **Buyer** — In a second terminal on the plotting machine, under the
   same account, run `xchplot2 market` and choose **Help a running fill**.
   Enter an active destination, choose `public` or paste the link, and set a member limit.
3. **Buyer** — Check the rate, total, fee allowance and return address.
   Follow the wallet instructions. Keep both terminals open. Watch the
   market terminal for **fill accepted member** and `fill` for published
   groups. The provider can [request payment](#try-it-with-another-person)
   when the order closes.

For example, preview up to eight members for a **total** of at most
0.008 TXCH before fees.

```bash
xchplot2 market hire --public --fill /mnt/farm/drive1 --members 8 --budget 0.008 --preview
```

To use a private link, replace `--public` with `-` and paste it when prompted.
To place an order, replace `--preview` with `--refund YOUR_TXCH_ADDRESS`.
Each provider needs one temporary file on the buyer's computer. Choose
where to hold it with `--temp-dir DIR` if the system temporary folder is
short of space.

The drive identifies the **job**. The controller can assign work for
any of its drives. It selects a group, collection and member. The buyer
checks the delivery and samples full proofs. Once the controller accepts
the member for assembly, the buyer signs a receipt. **Payment is for
accepted computation.** A later disk failure can still interrupt publication.
Local and volunteer work costs nothing.

Open **Workers** in the fill dashboard to match deliveries to the order
ID. When your order runs out, the farm can keep using local and volunteer
workers. Buying more always requires a new deposit.

If the running job needs RAM or temporary space, the funded order can
wait for it to accept work again. Leave both terminals open. The delivery
deadline still applies. You don't need to start another order.

If the buyer loses access to the drive, the order pauses. Reconnect the
original drive and check `xchplot2 status DIR`. Once the same fill is
running, continue with `xchplot2 market resume ID`. If you're done
plotting, use `xchplot2 market cancel ID` to close the unused part.

If the farm finishes before you use the whole order, the buyer asks
the provider to close it. Settlement pays for accepted members and
returns the unused balance after network fees. If either terminal stops
unexpectedly, [check the order](#if-an-order-stops) before starting another.

## Keep offering this computer

In **Offer this computer**, type `continuous` when asked how many members
to make. Set a limit per order and review your rate. For example, this
provider offers CPU time publicly, up to 128 members per prepaid order,
one member per delivery. Replace the example price and receive address.

```bash
xchplot2 market earn --public --continuous --price 0.001 \
  --payout YOUR_TXCH_ADDRESS --max-members 128
```

One deposit covers the order. After each accepted file or fill member the buyer signs
a receipt for the total accepted so far. The provider automatically
requests that amount when the order closes and waits for its own node
to confirm payment before accepting another order. The buyer approves
each new deposit in their wallet. A test CAT needs a separate TXCH
allowance for network fees.

Add `-d gpu0` to use a GPU from `xchplot2 devices`. To stay in one
pool or room, replace `--public` with `--pool NAME`. With `--public`,
the seller can switch pools if one goes offline. The rate stays fixed.
The limit resets after each confirmed payout.

Leave the process running. Press **Ctrl+C** to pause. After a reboot,
rerun the same command under the same account and profile.
If a file went unacknowledged or payment needs attention, check
`xchplot2 market status ID --chain` before continuing. To stop after
a fixed amount of work, omit `--continuous`. To have that single run
request payouts too, add `--auto-settle`.

## Changed your mind?

| When | What to do |
|---|---|
| You just paid | While **Type undo** is visible, check the fee, type `undo` and press Enter. Wait for your node to confirm the return. |
| Work has started | Press **Ctrl+C** in the buyer terminal first. Leave the provider running. In **Review local orders**, choose **Stop this order**. The provider may automatically settle work you accepted and return the rest. |
| The provider disappeared | Choose **Review refund**. You can recover an unspent deposit six hours after the delivery deadline, by the blockchain's clock. |

Undo is brief. The provider checks that it has closed before plotting.
An undo that reaches the chain too late can fail. Check the payment on
your node before resuming. With several orders, use **Review local orders**
in another terminal and choose **Undo a new deposit** on the right order.

Only payments to the agreed address have these protections. A wallet
clawback creates a different coin that the order can't use. If you enabled
one by mistake, check the original transaction in your wallet before
doing anything else. Don't send a second payment.

## Share a pool

For two people, choose **Start a pool or room** and enter `room`, or run
`xchplot2 market room orchard`. Send the **Room link** privately. Anyone
with it can join. The room's offers stay off the public list.

The creator can now use `orchard`. The other person can run
`xchplot2 market save orchard -`, paste the invitation, then run
`xchplot2 market check orchard`. Use `--pool orchard` when selling or
`hire orchard` when buying. Each person can choose their own local name.

Use **Find paid compute** to choose among saved, nearby and community
pools. To list all saved names offline, run `xchplot2 market find --saved-only`.
To run your own relay or advertise one on your LAN,
[host a pool](market-pool.md). Only the host needs an inbound port.

Buyers can paste several links separated by spaces. For the same asset
and strength, press **Enter** for **auto** to use the cheapest offers
first and split work between equally priced providers.

To preview a purchase across two pools, paste one link at each prompt.
The following example caps the plotting price at 0.02 test XCH. Review
the separate fee allowance for each provider. A preview reserves nothing.

```bash
xchplot2 market hire - - --groups 2 --budget 0.02 --preview
```

Each selected provider gets a separate order and deposit. Keep track of
the order ID beside each payment instruction. For a trusted buyer,
a private provider can allow payment after delivery instead. With
`--payment wallet`, the preview shows the total for the order. Pay for
each file separately after verification, using its own instructions. See
[rates, limits and payment modes](../REFERENCE.md#paid-compute).

## If an order stops

Choose **Review local orders** to check your node, continue work or
review a refund. If you've sent funds, **don't pay a second time**.
For command-line recovery, find the order ID with `xchplot2 market status`.

| What happened | What to do |
|---|---|
| The order uses another plot format | Use a build that supports the order's format to continue. For a funded order, check its status and [recovery options](#changed-your-mind) before placing another order. |
| A connection dropped | Leave the buyer open. It retries from the last byte received. If either program exits, restart the provider and run `xchplot2 market resume ID` on the buyer. Only the unfinished file needs to transfer again. |
| The buyer can't confirm a saved reservation | Wait for the original provider to reconnect, then resume. The buyer rechecks the reservation before repeating payment instructions or showing a CAT address after the TXCH allowance. If you already sent funds, check `xchplot2 market status ID --chain` first. |
| The provider settled while you were offline | Run `xchplot2 market resume ID`. If the confirmed payout matches the accepted work, the buyer can recover a missing acknowledgment even after a partial prepaid order closes. The original temporary drive isn't needed for this check. |
| You paid while the buyer was paused and want to stop | Run `xchplot2 market cancel ID`. A provider using automatic settlement may wait for its node to confirm the deposit before stopping. Check the return with `xchplot2 market status ID --chain`. |
| The farm paused | Check `xchplot2 market status ID --chain`. If the order is still open, resume the same `fill`, then run `xchplot2 market resume ID`. A pending delivery can only serve its original group and member. |
| The farm finished or reassigned the member | Check `xchplot2 market status ID --chain`. If the order is still open, pause any active buyer and run `xchplot2 market cancel ID`. If the provider moved, add `--link -` and paste the new link. If unreachable, check the refund time. |
| The provider moved | Choose **Continue with a new link** or use `resume ID --link -`. The original provider identity must match. |
| The destination is missing | Reconnect the original drive at the same location, then resume. The buyer can recognize a renamed file in the original folder. |
| One node is behind | Let it catch up. If the order pauses, check both nodes and resume. |
| You see **Submitted** | Check `xchplot2 market status ID --chain` for **Settled**. Acceptance by one node doesn't guarantee confirmation. |
| A payment stays **Pending** | Open the same payout, undo or refund to review a higher fee. You can decline and keep waiting. [Command-line options](../REFERENCE.md#network-fees) |
| You sent only the allowance for a CAT | Check that the same job is accepting work and its temporary folder is available. Resume the order for the separate CAT address. If the farm finished, check the order and review **Undo** during confirmation or **Refund** after the deadline. |
| Fees rose above the allowance | Review the current quote and deadline. If time permits, try `--fee economy` or wait for fees to fall. Don't top up a funded address. |
| You want to stop or get a refund | See [which action to choose](#changed-your-mind) or the [command reference](../REFERENCE.md#paid-compute). |
| You sent a prepaid deposit twice | Check both coins with `xchplot2 market status ID --chain`. To review a fresh duplicate, use `xchplot2 market undo ID --coin COIN_ID`. If you returned the original, check the second payment before retrying cancellation. After the undo window, review `refund ID` for the deadline. |
| You sent an incorrect amount | Check `refund ID` for the matching deposit. A wrong amount of the agreed asset can be returned early. Once the return is confirmed, use `cancel ID` to release the reservation. A wrong address or asset may be unrecoverable. |

Keep the same account and profile. Back up the private `xchplot2/market`
folder under `$XDG_STATE_HOME` (default `~/.local/state`) or
`%LOCALAPPDATA%` on Windows. It holds your order history, identity and,
on the buyer, private plot data. Losing it can prevent recovery.
