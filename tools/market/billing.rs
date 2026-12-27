//! Only explicit settlement commands or an opted-in provider submit
//! transactions. They spend payment puzzles, never ordinary wallet coins.
use super::{
    fees::{self, Choice, Rates},
    guide,
    ledger::{self, short, Record},
    node::{Deadline, Deposit, Invoice, Node},
    settlement::{Action, Funds, Ticket},
    store::Store,
    terms::*,
    when, ContextHost,
};
use anyhow::{bail, ensure, Context, Result};
use clap::Args;
use coin_protocol::Bytes32;

#[derive(Args)]
pub struct Settle {
    /// Full or abbreviated order ID from market status.
    id: String,
    /// Submit to the configured test node. Otherwise preview only.
    #[arg(long)]
    submit: bool,
    /// Choose a specific deposit when an invoice was funded more than once.
    #[arg(long, value_name = "COIN_ID")]
    coin: Option<String>,
    /// Fee per spend. Choose auto, fast, standard, economy or an exact TXCH amount.
    #[arg(long, default_value = "auto", value_name = "SPEED_OR_TXCH")]
    fee: Choice,
}

#[derive(Default)]
pub struct Selection {
    coin: Option<Bytes32>,
    fee: Choice,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Purpose {
    Payout,
    Refund,
    Undo,
}

fn invoices(record: &Record) -> Result<Vec<Ticket<'_>>> {
    let count = if record.order().payment == Payment::Escrow {
        1
    } else {
        // A buyer cannot be invoiced for a wallet payment until there
        // is a signed delivery. Don't query the node for future files.
        record.completed.len() + usize::from(record.pending.is_some())
    };
    (0..count).map(|i| Ticket::new(record.order(), i)).collect()
}

fn describe(
    node: &Node,
    record: &Record,
    deposit: &Deposit,
    allowance: bool,
) -> Result<Option<fees::Pending>> {
    let asset = if allowance {
        Asset::Xch
    } else {
        record.order().offer().asset
    };
    let kind = if allowance { "Fee allowance" } else { "Coin" };
    println!(
        "  {kind} {} · {}",
        deposit.coin.coin_id(),
        asset.display(deposit.coin.amount)
    );
    if !deposit.spent {
        if let Some(pending) = node.pending(deposit.coin)? {
            println!(
                "  Pending on your node · {} · network fee {}. Awaiting a block.",
                pending.spend_bundle_name,
                Asset::Xch.display(pending.fee)
            );
            return Ok(Some(pending));
        }
    }
    if let Some(height) = deposit.undo_until {
        println!("  Buyer can undo before transaction block {height}. Plotting has not started for this deposit.");
    } else if deposit.spent && !deposit.confirmed {
        println!("  Included in a block · waiting for confirmation. Do not submit again.");
    } else if !deposit.confirmed {
        println!("  Waiting for confirmation. Do not pay again.");
    } else if deposit.spent {
        let closed = node.outcome(record.order(), deposit, allowance)?;
        println!(
            "  Settled · provider {} · refund {} · network fee {}",
            asset.display(closed.paid),
            asset.display(closed.returned),
            Asset::Xch.display(closed.fee)
        );
    } else if deposit.seconds_left == 0 {
        println!("  Refund available · payment deadline passed on the blockchain");
    } else {
        println!("  Confirmed · unspent");
    }
    Ok(None)
}

pub fn status(ctx: &ContextHost, id: Option<&str>, check_chain: bool) -> Result<()> {
    if id.is_none() {
        super::relay::status(ctx)?;
    }
    list(ctx, id, check_chain, false).map(|_| ())
}

pub fn guided(ctx: &ContextHost) -> Result<()> {
    let orders = list(ctx, None, false, true)?;
    if orders.is_empty() {
        return Ok(());
    }
    let n = guide::count("Order number", orders.len() as u32)?;
    let (role, id) = orders[n as usize - 1];
    let id = id.to_string();
    let buyer = role == "buyer";
    let store = ctx.store(role, false)?;
    let record = Record::load(&store, ledger::resolve(&store, &id)?)?;
    let resumable = buyer
        && !record.cancelled
        && (record.available(now())
            || record.buyer()?.delivered_receipts < record.completed.len()
            || (record.reservation.is_none()
                && now() < record.order().offer().expires
                && now() < record.order().deliver_by));
    let stoppable = !record.finished() && !record.cancelled && record.available(now());
    let may_undo =
        buyer && record.order().payment == Payment::Escrow && record.reservation.is_some();
    println!(
        "\nOrder {} · {role} · {:?}",
        short(record.id()?),
        record.order().payment
    );
    println!("  1   Check payments on my node");
    println!("  2   Review {}", if buyer { "refund" } else { "payout" });
    if resumable {
        println!("  3   Continue this order");
    }
    if stoppable {
        println!("  4   Stop this order");
    }
    if resumable {
        println!("  5   Continue with a new link from the same provider");
    }
    if may_undo {
        println!("  6   Undo a new deposit during confirmation");
    }
    let choice = guide::input("Choose an action", Some("1"), |s| match s {
        "1" => Ok(1),
        "2" => Ok(2),
        "3" if resumable => Ok(3),
        "4" if stoppable => Ok(4),
        "5" if resumable => Ok(5),
        "6" if may_undo => Ok(6),
        _ => bail!("Choose one of the actions above or press q to leave."),
    })?;
    match choice {
        1 => status(ctx, Some(&id), true),
        2 | 6 => process(
            ctx,
            &Node::open(ctx)?,
            &store,
            &record,
            Submission::Confirm,
            if choice == 6 {
                Purpose::Undo
            } else if buyer {
                Purpose::Refund
            } else {
                Purpose::Payout
            },
            Selection::default(),
        ),
        3 => super::hire::resume(ctx, &id, false, None),
        5 => {
            let route = guide::ask("New provider or pool link", None)?;
            super::hire::resume(ctx, &id, false, Some(&route))
        }
        4 => {
            if buyer {
                println!(
                    "If the buyer is running, pause it with Ctrl+C. Leave the provider running."
                );
                println!(
                    "The provider may automatically settle accepted work and return unused funds."
                );
            } else {
                println!("Pause earn with Ctrl+C first. Review the payout and any refund after stopping.");
            }
            if !guide::confirm("Stop this order?")? {
                return Ok(());
            }
            if buyer {
                super::hire::resume(ctx, &id, true, None)
            } else {
                super::earn::cancel(ctx, &id)
            }
        }
        _ => unreachable!(),
    }
}

fn list(
    ctx: &ContextHost,
    id: Option<&str>,
    check_chain: bool,
    brief: bool,
) -> Result<Vec<(&'static str, Bytes32)>> {
    let node = if check_chain {
        Some(Node::open(ctx)?)
    } else {
        None
    };
    let mut orders = Vec::new();
    let command = ctx.command();
    let time = now();
    for role in ["buyer", "provider"] {
        let Some(store) = Store::existing(ctx.host.host_path, ctx.network, &ctx.profile, role)?
        else {
            continue;
        };
        for order_id in store.ids()? {
            if id.is_some_and(|s| !order_id.to_string().starts_with(&s.to_ascii_lowercase())) {
                continue;
            }
            let r = match Record::load(&store, order_id) {
                Ok(record) => record,
                Err(error) if brief => {
                    eprintln!("Cannot open {} · {role}. {error:#}", short(order_id));
                    continue;
                }
                Err(error) => return Err(error),
            };
            orders.push((role, order_id));
            let order = r.order();
            let unit = order.unit();
            let asset = order.offer().asset;
            let accepted = r.authorized()?;
            let pending_reply = r
                .local
                .as_ref()
                .is_some_and(|b| b.delivered_receipts < r.completed.len());
            let state = if r.awaiting_close && !r.available(time) {
                "verify payout before next order"
            } else if r.cancelled {
                "stopped"
            } else if pending_reply {
                "waiting for provider acknowledgment"
            } else if r.finished() {
                if order.is_fill() {
                    "all members accepted"
                } else {
                    "all files accepted"
                }
            } else if order.deliver_by <= time {
                "deadline passed"
            } else if r.reservation.is_none() {
                "unreserved"
            } else if !r.available(time) {
                "reservation expired"
            } else if r.local.as_ref().is_some_and(|b| b.confirming.is_some()) {
                "payment detected · do not send again"
            } else if r
                .local
                .as_ref()
                .is_some_and(|b| b.confirming_allowance.is_some())
            {
                "TXCH allowance detected · resume for CAT payment"
            } else if r.pending.is_some() {
                if order.is_fill() {
                    "member awaiting receipt"
                } else {
                    "file awaiting receipt"
                }
            } else if r.deposit.is_none() && order.payment == Payment::Escrow {
                "awaiting deposit"
            } else {
                "in progress"
            };
            if brief {
                println!(
                    "  {}   {} · {role} · {state}\n      {} of {} {unit}s · {} authorized",
                    orders.len(),
                    short(order_id),
                    r.completed.len(),
                    order.units(),
                    asset.display(accepted)
                );
                continue;
            }
            println!(
                "\n{} · {role} · {state} · {:?} · {}",
                short(order_id),
                order.payment,
                order.offer().plot_format
            );
            println!(
                "  {} accepted  {}/{} · {} per {unit} · {} authorized of {}",
                if order.is_fill() { "Members" } else { "Files" },
                r.completed.len(),
                order.units(),
                asset.display(order.group_price()?),
                asset.display(accepted),
                asset.display(order.total()?)
            );
            if order.members() > 1 {
                println!(
                    "  {} members per file · {} per member",
                    order.members(),
                    asset.display(order.offer().price)
                );
            }
            println!(
                "  Delivery by {} · refunds from {}",
                when(order.deliver_by),
                when(order.deadline()?)
            );
            println!("  Agreed payout  {}", address(order.offer().payout));
            println!("  Return funds   {}", address(order.refund));
            println!(
                "  Maximum fee    {} per invoice",
                Asset::Xch.display(order.fee_allowance)
            );
            if let Some(buyer) = r.local.as_ref() {
                if order.is_fill() {
                    println!(
                        "  Fill destination  {} · receipts acknowledged  {}",
                        buyer.destination.path.display(),
                        buyer.delivered_receipts
                    );
                    if let Some(m) = r.assigned.filter(|_| r.available(time)) {
                        println!(
                            "  Waiting for group {} · collection {} · member {}",
                            short(m.group),
                            m.collection,
                            m.number()
                        );
                    }
                } else {
                    println!(
                        "  Files saved  {} in {} · receipts acknowledged  {}",
                        buyer.files.len(),
                        buyer.destination.path.display(),
                        buyer.delivered_receipts
                    );
                }
                let id = short(order_id);
                if !r.cancelled && (r.available(time) || pending_reply) {
                    if r.assigned.is_some() && buyer.handoff.is_none() && !pending_reply {
                        println!(
                            "  If the same fill still needs this member, run {command} resume {id}"
                        );
                    } else {
                        println!("  Continue with {command} resume {id}");
                    }
                    if order.is_fill() && !r.finished() {
                        println!("  If the farm has moved on, stop buying work with {command} cancel {id}");
                    }
                } else if r.reservation.is_none()
                    && time < order.offer().expires
                    && time < order.deliver_by
                {
                    println!("  Try the reservation again with {command} resume {id}");
                } else if !r.finished() && r.reservation.is_none() {
                    println!("  Get a fresh offer. No payment was requested.");
                } else if !r.finished() || time >= order.deadline()? {
                    println!("  Do not send funds. Review any unclaimed deposit with {command} refund {id}");
                }
            } else if r.available(time) {
                println!("  Keep the provider running. To stop this order, pause earn and run {command} cancel {} --provider",short(order_id));
            } else {
                println!("  Review payment with {command} settle {}", short(order_id));
            }
            if let Some(node) = &node {
                for (index, invoice) in node.lookup(&invoices(&r)?)?.into_iter().enumerate() {
                    if invoice.payments.is_empty() {
                        println!("  Invoice {} · no confirmed deposit found", index + 1);
                    }
                    if r.local.is_some()
                        && order.payment == Payment::Escrow
                        && [&invoice.payments, &invoice.allowances]
                            .iter()
                            .any(|entries| entries.len() > 1 && entries.iter().any(|d| !d.spent))
                    {
                        println!("  Several deposits on this invoice. Check each coin. Do not pay again.");
                        println!("  For a fresh duplicate, review undo with --coin. Use refund to check when other deposits can be returned.");
                    }
                    for (deposit, allowance) in invoice
                        .payments
                        .iter()
                        .map(|d| (d, false))
                        .chain(invoice.allowances.iter().map(|d| (d, true)))
                    {
                        let pending = describe(node, &r, deposit, allowance)?;
                        if pending.is_none()
                            && deposit.undo_until.is_some()
                            && r.local.is_some()
                            && (!allowance || invoice.payments.is_empty())
                        {
                            println!(
                                "  Review with {command} undo {} --coin {}",
                                short(order_id),
                                deposit.coin.coin_id()
                            );
                        }
                    }
                }
            }
        }
    }
    if orders.is_empty() {
        ensure!(
            id.is_none(),
            "No matching order. Check the ID, --network and --profile."
        );
        println!("No orders in this profile. Try {command} demo.");
    } else if !check_chain && !brief {
        let filter = id.map(|s| format!(" {s}")).unwrap_or_default();
        println!("\nLocal records only. Use {command} status{filter} --chain to check payments.");
    }
    Ok(orders)
}

pub enum Submission {
    Preview,
    Confirm,
    Submit,
}

// A continuous provider starts a new order only after the provider's node
// confirms the payout for the exact deposit and last acknowledged file.
// A restart re-enters here. process() recognizes an existing pending spend
// and never raises its fee automatically.
pub fn confirm_prepaid(
    ctx: &ContextHost,
    node: &Node,
    store: &Store,
    record: &mut Record,
    first_check: bool,
) -> Result<bool> {
    let coin = record.deposit.context("Missing provider deposit")?;
    let id = short(record.id()?);
    let order = record.order();
    let expected = record.authorized()?;
    let asset = order.offer().asset;
    let ticket = Ticket::new(order, 0)?;
    if first_check {
        process(
            ctx,
            node,
            store,
            record,
            Submission::Submit,
            Purpose::Payout,
            Selection {
                coin: Some(coin.coin_id()),
                fee: Choice::Auto,
            },
        )?;
    }
    // Check the chain last. A transaction can leave the mempool and
    // enter a block between these calls.
    let pending = node.pending(coin)?.is_some();
    let payment = node
        .deposits(&ticket)?
        .payments
        .into_iter()
        .find(|d| d.coin == coin)
        .context("The saved deposit is missing from your node")?;
    if payment.spent && payment.confirmed {
        let outcome = node.outcome(order, &payment, false)?;
        record.awaiting_close = false;
        record.save(store)?;
        ensure!(
            outcome.paid == expected,
            "Received {} for {} of accepted work. Check the order before restarting.",
            asset.display(outcome.paid),
            asset.display(expected)
        );
        println!("Order {id} · confirmed payout {}", asset.display(expected));
        return Ok(true);
    }
    if !payment.spent {
        if payment.seconds_left == 0 {
            record.awaiting_close = false;
            record.save(store)?;
            bail!("The payout deadline passed. The buyer can recover the deposit. Review this order before restarting.")
        }
        ensure!(
            pending,
            "Your node no longer shows a pending payout. Check confirmation before trying again."
        );
    }
    if first_check {
        println!(
            "Order {id} · waiting for payout confirmation before the next order. Ctrl+C to pause."
        );
    }
    Ok(false)
}

pub fn settle(ctx: &ContextHost, args: Settle, purpose: Purpose) -> Result<()> {
    let role = if purpose == Purpose::Payout {
        "provider"
    } else {
        "buyer"
    };
    let store = ctx.store(role, false)?;
    let record = Record::load(&store, ledger::resolve(&store, &args.id)?)?;
    ensure!(
        record.order().offer().network == ctx.network,
        "Choose the network for this order"
    );
    let coin = args.coin.as_deref().map(parse_id).transpose()?;
    process(
        ctx,
        &Node::open(ctx)?,
        &store,
        &record,
        if args.submit {
            Submission::Submit
        } else {
            Submission::Preview
        },
        purpose,
        Selection {
            coin,
            fee: args.fee,
        },
    )
}

/// Only pair an unambiguous, correctly funded CAT payment and allowance.
/// Wrong amounts and duplicates must remain individually recoverable.
struct Source<'a> {
    deposit: &'a Deposit,
    allowance_only: bool,
    attached: Option<&'a Deposit>,
}

impl<'a> Source<'a> {
    fn funds(&self) -> Funds<'a> {
        if self.allowance_only {
            Funds {
                payment: None,
                allowance: Some(self.deposit.coin),
            }
        } else {
            Funds {
                payment: Some((self.deposit.coin, self.deposit.parent.as_ref())),
                allowance: self.attached.map(|d| d.coin),
            }
        }
    }

    fn asset(&self, ticket: &Ticket<'_>) -> Asset {
        if self.allowance_only {
            Asset::Xch
        } else {
            ticket.order.offer().asset
        }
    }
}

fn sources<'a>(invoice: &'a Invoice, ticket: &Ticket<'_>) -> Vec<Source<'a>> {
    fn unique(deposits: &[Deposit], amount: u64) -> Option<&Deposit> {
        let mut valid = deposits
            .iter()
            .filter(|d| !d.spent && d.coin.amount == amount);
        let first = valid.next()?;
        valid.next().is_none().then_some(first)
    }
    let pair = unique(&invoice.payments, ticket.amount)
        .zip(unique(&invoice.allowances, ticket.order.fee_allowance));
    let mut result = Vec::new();
    for deposit in &invoice.payments {
        let attached = pair.and_then(|(p, note)| (p.coin == deposit.coin).then_some(note));
        result.push(Source {
            deposit,
            attached,
            allowance_only: false,
        });
    }
    for deposit in &invoice.allowances {
        if pair.is_none_or(|(_, note)| note.coin != deposit.coin) {
            result.push(Source {
                deposit,
                attached: None,
                allowance_only: true,
            });
        }
    }
    result
}

fn action<'a>(
    record: &'a Record,
    ticket: &Ticket<'_>,
    source: &Source<'_>,
    index: usize,
    purpose: Purpose,
    key: &'a chia_bls::SecretKey,
) -> Result<Option<(Action<'a>, u64)>> {
    let deposit = source.deposit;
    if deposit.spent {
        return Ok(None);
    }
    let order = ticket.order;
    let expected = if source.allowance_only {
        order.fee_allowance
    } else {
        ticket.amount
    };
    let wrong = deposit.coin.amount != expected;
    let id = short(record.id()?);
    if purpose == Purpose::Undo {
        if wrong || deposit.seconds_left == 0 {
            println!("  Use market refund {id} to review this deposit.");
            return Ok(None);
        }
        if deposit.undo_until.is_none() {
            println!("  The undo window closed. To stop further work use market cancel {id}. Refund available from {}.", when(ticket.deadline));
            return Ok(None);
        }
        return Ok(Some((Action::Undo(key), 0)));
    }
    if !deposit.confirmed
        || deposit.undo_until.is_some()
        || source
            .attached
            .is_some_and(|note| !note.confirmed || note.undo_until.is_some())
    {
        return Ok(None);
    }
    if purpose == Purpose::Refund {
        if !wrong && deposit.seconds_left > 0 {
            println!(
                "  Refund available from {} by chain time",
                when(ticket.deadline)
            );
            return Ok(None);
        }
        return Ok(Some((Action::Refund, 0)));
    }
    if wrong {
        println!("  Incorrect amount. The buyer can reclaim it with market refund {id}.");
        return Ok(None);
    }
    if deposit.seconds_left == 0 {
        println!("  The payment deadline passed. The deposit can be reclaimed by the buyer.");
        return Ok(None);
    }
    if source.allowance_only {
        println!(
            "  No matching CAT payment. The buyer can recover this allowance after the deadline."
        );
        return Ok(None);
    }
    if order.payment == Payment::Wallet {
        let Some(entry) = record.completed.get(index) else {
            println!("  Waiting for the buyer's receipt.");
            return Ok(None);
        };
        if entry.acceptance.body.deposit != deposit.coin {
            return Ok(None);
        }
        return Ok(Some((Action::Forward, ticket.principal)));
    }
    ensure!(!record.available(now()),"This order is still open. Finish the deliveries or have the buyer cancel before closing the deposit.");
    if let Some(last) = record.completed.last() {
        let receipt = last
            .acceptance
            .body
            .authorization
            .as_ref()
            .context("Missing signed receipt")?;
        if receipt.coin != deposit.coin.coin_id() {
            return Ok(None);
        }
        Ok(Some((
            Action::Pay(receipt, key),
            order.group_price()? * u64::from(receipt.count),
        )))
    } else {
        Ok(Some((Action::Cancel(key), 0)))
    }
}

pub fn process(
    ctx: &ContextHost,
    node: &Node,
    store: &Store,
    record: &Record,
    submission: Submission,
    purpose: Purpose,
    selection: Selection,
) -> Result<()> {
    let order = record.order();
    ensure!(
        purpose != Purpose::Undo || order.payment == Payment::Escrow,
        "Undo is for prepaid deposits. This order uses wallet payments after delivery."
    );
    let key = store.identity.key();
    let id = short(record.id()?);
    let mut matched = false;
    let mut spends = Vec::new();
    let tickets = invoices(record)?;
    let payments = node.lookup(&tickets)?;
    let mut coin = selection.coin;
    let mut rates = None;
    for (index, (ticket, invoice)) in tickets.iter().zip(&payments).enumerate() {
        if purpose == Purpose::Payout
            && order.payment == Payment::Wallet
            && invoice.payments.len() > 1
        {
            ensure!(record.completed.get(index).is_some(),"More than one payment for the same file. Resolve this with the buyer before settlement.");
        }
        let available = sources(invoice, ticket);
        if purpose == Purpose::Undo && coin.is_none() {
            let candidates: Vec<_> = available
                .iter()
                .filter(|d| d.deposit.undo_until.is_some())
                .collect();
            if candidates.len() > 1 {
                println!("Several deposits can be returned. Choose just one.");
                for (i, source) in candidates.iter().enumerate() {
                    let funding = source.deposit.coin;
                    println!(
                        "  {}   {} · {}",
                        i + 1,
                        funding.coin_id(),
                        source.asset(ticket).display(funding.amount)
                    );
                }
                ensure!(
                    matches!(submission, Submission::Confirm),
                    "Choose a deposit with --coin COIN_ID. Nothing submitted."
                );
                let choice = guide::count("Deposit number", candidates.len() as u32)?;
                coin = Some(candidates[choice as usize - 1].deposit.coin.coin_id());
            }
        }
        for source in available {
            let deposit = source.deposit;
            let funding = deposit.coin;
            if coin.is_some_and(|c| c != funding.coin_id()) {
                continue;
            }
            matched = true;
            let mut pending = describe(node, record, deposit, source.allowance_only)?;
            if let Some(note) = source.attached {
                let attached = describe(node, record, note, true)?;
                if let Some(also) = attached {
                    ensure!(pending.is_none_or(|p| p.spend_bundle_name == also.spend_bundle_name),
                        "The CAT and allowance have different pending transactions. Wait for confirmation.");
                    pending = Some(also);
                }
            }
            let Some((action, pay)) = action(record, ticket, &source, index, purpose, &key)? else {
                continue;
            };
            let mut fee = selection.fee;
            if pending.is_some() {
                if matches!(submission, Submission::Confirm) {
                    if !guide::confirm("Review a higher fee to speed up this pending transaction?")?
                    {
                        continue;
                    }
                    fee = Choice::Fast;
                } else if !matches!(fee, Choice::Fast | Choice::Fixed(_)) {
                    println!("  Already pending. To review a higher fee for this same payment, add --fee fast --coin {}.", funding.coin_id());
                    continue;
                }
                println!("  Replacing the pending transaction. Only one can confirm.");
            }
            let deadline = match purpose {
                Purpose::Undo => {
                    Deadline::Undo(deposit.undo_until.context("Undo window has closed")?)
                }
                Purpose::Payout => {
                    fee = fee.before(deposit.seconds_left);
                    Deadline::Payout(ticket.deadline)
                }
                Purpose::Refund => Deadline::Refund,
            };
            let rates = match rates {
                Some(r) => r,
                None => *rates.insert(if matches!(fee, Choice::Fixed(_)) {
                    Rates::baseline(order.offer().network)
                } else {
                    node.rates()?
                }),
            };
            let quote = fees::price(ticket, source.funds(), action, &key, rates, fee, pending)?;
            let asset = source.asset(ticket);
            let change = funding.amount - pay - if asset == Asset::Xch { quote.fee } else { 0 };
            println!(
                "  To provider  {}  {}",
                asset.display(pay),
                address(order.offer().payout)
            );
            println!(
                "  To buyer     {}  {}",
                asset.display(change),
                address(order.refund)
            );
            if let Some(note) = source.attached {
                println!(
                    "  Fee change   {}  {}",
                    Asset::Xch.display(note.coin.amount - quote.fee),
                    address(order.refund)
                );
            }
            quote.describe(order.offer().network);
            spends.push((quote, deadline));
        }
    }
    if !matched {
        bail!("No matching deposit on this node. Check the network, amount, asset and transaction status. Do not pay twice.")
    }
    if spends.is_empty() {
        return Ok(());
    }
    if purpose == Purpose::Undo {
        ensure!(spends.len() == 1, "Ambiguous deposit. Nothing submitted.");
        println!("Undo returns this deposit less the network fee to your refund address. The transaction must confirm in time.");
    }
    if spends.len() > 1 {
        let total = spends.iter().try_fold(0u64, |sum, (q, _)| {
            sum.checked_add(q.fee).context("Total fees are too large")
        })?;
        println!(
            "{} transactions · network fees in total {}",
            spends.len(),
            Asset::Xch.display(total)
        );
    }
    match submission {
        Submission::Preview => {
            println!("Preview only. Add --submit to send. Automatic fees are refreshed before submission.");
            return Ok(());
        }
        Submission::Confirm
            if !guide::confirm("Send the displayed test transactions to your node?")? =>
        {
            println!("Nothing submitted.");
            return Ok(());
        }
        _ => {}
    }
    for (quote, deadline) in spends {
        let tx = node.submit(&quote.bundle, deadline)?;
        println!(
            "Submitted {tx}. Check confirmation with {} status {id} --chain.",
            ctx.command()
        );
    }
    Ok(())
}
