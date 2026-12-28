//! Buyer-side recovery checkpoints. Each durable step can be repeated
//! independently, including interrupted transfers and lost acknowledgments.
use super::{
    exchange::{Chain, Customer},
    fees,
    ledger::{short, Buyer, Record, Target},
    node::{Deadline, Observed},
    plot::{self, Destination},
    settlement::{Action, Funds, Ticket},
    store::Store,
    terms::*,
    transport::Link,
    ContextHost,
};
use crate::desktop::Engine;
use anyhow::{ensure, Context, Result};
use coin_protocol::Coin;
use serde_json::json;
use std::io::{self, IsTerminal, Write};
use std::thread;
use std::time::Duration;

pub fn create(
    store: &Store,
    order: Order,
    source: Link,
    relay_only: bool,
    public_search: bool,
    target: Target,
    destination: Destination,
) -> Result<Record> {
    order.validate(order.offer().network, now())?;
    target.check(&order)?;
    let request = Signed::new("order", order, &store.identity.key())?;
    let record = Record::new(
        request,
        Some(Buyer {
            source: source.into(),
            public_search,
            relay_only,
            try_direct_after: 0,
            target,
            destination,
            timestamp: now(),
            files: Vec::new(),
            handoff: None,
            delivered_receipts: 0,
            confirming: None,
            confirming_allowance: None,
        }),
    );
    ensure!(
        store.load::<Record>(record.id()?)?.is_none(),
        "An order with the same identity already exists. Resume it instead."
    );
    record.save(store)?;
    Ok(record)
}

fn typed_undo(ctx: &ContextHost) -> Result<bool> {
    if !(ctx.host.line_ready)() {
        return Ok(false);
    }
    let mut line = String::new();
    io::stdin().read_line(&mut line)?;
    Ok(line.trim().eq_ignore_ascii_case("undo"))
}

// While the user is typing, keep the exact quote and coin IDs they saw.
// A changed invoice must never inherit approval for the old one.
struct UndoWindow {
    until: u64,
    payment: Option<Coin>,
    allowance: Option<Coin>,
    quote: Option<fees::Priced>,
    submitted: bool,
}

impl UndoWindow {
    fn show(
        ctx: &ContextHost,
        buyer: &Store,
        ticket: &Ticket<'_>,
        observed: &Observed,
        until: u64,
        inline: bool,
        chain: Chain<'_>,
    ) -> Result<Self> {
        let id = short(ticket.order.id()?);
        let payment = observed.payment.as_ref().map(|p| p.coin);
        let allowance = observed.allowance.as_ref().map(|n| n.coin);
        let mut quote = None;
        if inline {
            let Chain::Local(node) = chain else {
                anyhow::bail!("Unexpected demo undo")
            };
            let key = buyer.identity.key();
            let funds = Funds {
                payment: observed
                    .payment
                    .as_ref()
                    .map(|p| (p.coin, p.parent.as_ref())),
                allowance,
            };
            match node.rates().and_then(|rates| {
                fees::price(
                    ticket,
                    funds,
                    Action::Undo(&key),
                    &key,
                    rates,
                    fees::Choice::Auto,
                    None,
                )
            }) {
                Ok(priced) => {
                    priced.describe(ctx.network);
                    println!("Type undo and press Enter to return the deposit less this fee to your refund address.");
                    quote = Some(priced);
                }
                Err(error) => println!("Automatic undo needs attention. {error:#}"),
            }
        }
        if quote.is_none() {
            println!(
                "Order {id} · to undo, run {} undo {id} --submit in another terminal.",
                ctx.command()
            );
        }
        println!("Order {id} · undo closes when a transaction block reaches height {until}.");
        Ok(Self {
            until,
            payment,
            allowance,
            quote,
            submitted: false,
        })
    }

    fn poll(&mut self, ctx: &ContextHost, chain: Chain<'_>) -> Result<bool> {
        let (Some(quote), Chain::Local(node)) = (&self.quote, chain) else {
            return Ok(false);
        };
        if !self.submitted && typed_undo(ctx)? {
            let tx = node.submit(&quote.bundle, Deadline::Undo(self.until))?;
            println!("Submitted {tx}. Waiting for the return of your deposit.");
            self.submitted = true;
            return Ok(true);
        }
        Ok(false)
    }
}

fn show_invoice(
    ctx: &ContextHost,
    buyer: &Customer<'_>,
    chain: Chain<'_>,
    ticket: &Ticket<'_>,
    index: usize,
    end: u64,
    waiting_note: bool,
) -> Result<()> {
    let order = ticket.order;
    let id = short(order.id()?);
    let (asset, amount, dest, what) = if waiting_note {
        let fee = ticket.fee_note.as_ref().context("Missing fee address")?;
        let file = if order.payment == Payment::Wallet {
            format!(" for verified file {} of {}", index + 1, order.units())
        } else {
            String::new()
        };
        (
            Asset::Xch,
            order.fee_allowance,
            fee.puzzle_hash,
            format!("1 of 2 · TXCH network allowance only{file}. Wait for the CAT address."),
        )
    } else {
        let label = if order.is_fill() {
            format!("deposit for up to {} fill members", order.units())
        } else if order.payment == Payment::Escrow {
            match order.units() {
                1 => "deposit for one file".to_owned(),
                n => format!("deposit for {n} files"),
            }
        } else {
            format!(
                "payment for verified file {} of {}",
                index + 1,
                order.units()
            )
        };
        let what = if ticket.fee_note.is_some() {
            format!("2 of 2 · CAT {label}. The TXCH allowance is confirmed.")
        } else {
            label
        };
        (order.offer().asset, ticket.amount, ticket.inner_hash, what)
    };
    let hint = match chain {
        Chain::Local(node) => node.rates().and_then(|r| r.wallet(asset)),
        Chain::Demo => Ok(0),
    };
    // The fill can finish or lose its temporary drive while the allowance
    // confirms. Recheck before each address, never to reconcile a payment.
    if order.is_fill() {
        super::fill::check_invoice(ctx, buyer)
            .context("The fill cannot receive work. Do not send funds.")?;
    } else {
        buyer.record.buyer()?.destination.check(ctx)?;
    }
    if ctx.progress_json {
        return ctx.order_event("invoice", &buyer.record, json!({
            "amount":asset.units(amount), "send":address(dest), "currency":asset.label(),
            "walletEstimate":hint.ok().map(|fee|Asset::Xch.units(fee)), "confirmBy":end,
            "undoBlocks":ticket.undo_blocks, "claim":order.deadline()?, "refund":address(order.refund),
            "allowance":waiting_note, "separateAllowance":ticket.fee_note.is_some(),
            "provider":hex::encode(order.offer().provider.to_bytes()), "invoice":index+1,
        }));
    }
    // Keep the payment and address together, including concurrent orders.
    let _out = io::stdout().lock();
    println!("\nOrder {id} · {what} · {:?}", order.offer().network);
    println!("Use a regular test wallet transfer with wallet clawback off. If you already paid, wait for confirmation.");
    println!("  Wallet amount   {}", asset.display(amount));
    println!("  Send to         {}", address(dest));
    if let Ok(fee) = hint {
        println!("  Wallet fee      About {} for a typical transfer. Check your wallet's estimate separately.", Asset::Xch.display(fee));
    } else {
        println!("  Wallet fee      Check your wallet's estimate. Do not subtract it from the amount above.");
    }
    println!("  Confirm by      {} · six confirmations", super::when(end));
    if ticket.undo_blocks > 0 {
        println!("  Undo deposit    Available briefly after payment reaches your node. Use {} undo {id} to review.", ctx.command());
    }
    println!("  Refund opens    {}", super::when(order.deadline()?));
    println!("Check the asset and address. Ctrl+C pauses the order.");
    Ok(())
}

fn returned(chain: Chain<'_>, order: &Order, observed: &Observed) -> Result<bool> {
    let Chain::Local(node) = chain else {
        anyhow::bail!("Unexpected demo refund")
    };
    ensure!(
        order.payment == Payment::Escrow,
        "This invoice was already spent. Check market status --chain. Do not pay again."
    );
    let mut confirmed = true;
    for (deposit, allowance) in [(&observed.payment, false), (&observed.allowance, true)] {
        if let Some(d) = deposit {
            ensure!(d.spent, "Only part of the payment was returned. Do not pay again. Review market status --chain.");
            if d.confirmed {
                ensure!(
                    node.outcome(order, d, allowance)?.paid == 0,
                    "The deposit was spent before work started. Review market status --chain."
                );
            } else {
                confirmed = false;
            }
        }
    }
    Ok(confirmed)
}

// None means a prepaid deposit was returned before the first fetch.
fn funding(
    ctx: &ContextHost,
    buyer: &mut Customer<'_>,
    index: usize,
    chain: Chain<'_>,
    engine: &Engine,
    single_order: bool,
) -> Result<Option<Coin>> {
    let mut reconfirm = buyer.needs_reservation_check();
    let order = &buyer.record.request.body;
    let ticket = Ticket::new(order, index)?;
    let id = short(buyer.record.id()?);
    let end = if order.payment == Payment::Escrow {
        buyer
            .record
            .reservation
            .as_ref()
            .context("Missing reservation")?
            .body
            .reserved_until
    } else {
        order.deliver_by
    };
    let mut printed = None;
    let mut detected = None;
    let mut window: Option<UndoWindow> = None;
    let inline = single_order && io::stdin().is_terminal() && io::stdout().is_terminal();
    let mut returning = false;
    loop {
        ensure!(!engine.closing(), "Cancelled");
        ensure!(
            now() < end,
            "Payment window closed. Do not send funds. Check market status for the recorded order."
        );
        let expected = buyer.record.buyer()?.confirming.map(|c| c.coin_id());
        let expected_fee = buyer
            .record
            .buyer()?
            .confirming_allowance
            .map(|c| c.coin_id());
        let observed = chain.observed(&ticket, expected, expected_fee)?;
        let payment = observed.payment.as_ref();
        let note = observed.allowance.as_ref();
        ensure!((expected.is_none() || payment.is_some()) && (expected_fee.is_none() || note.is_some()),
            "Payment disappeared from the chain. Do not send more. Check the transaction and resume after it confirms.");
        if (payment.is_some() && expected.is_none()) || (note.is_some() && expected_fee.is_none()) {
            let b = buyer
                .record
                .local
                .as_mut()
                .context("Missing buyer profile")?;
            b.confirming = payment.map(|p| p.coin);
            b.confirming_allowance = note.map(|d| d.coin);
            buyer.record.save(buyer.store)?;
        }
        if payment.is_some_and(|p| p.spent) || note.is_some_and(|p| p.spent) {
            window = None;
            if returned(chain, order, &observed)? {
                let local = buyer.record.buyer_mut()?;
                local.confirming = None;
                local.confirming_allowance = None;
                buyer.record.cancelled = true;
                buyer.record.save(buyer.store)?;
                return Ok(None);
            }
            if !returning {
                ctx.order_event("returning", &buyer.record, json!({}))?;
                println!("Order {id} · checking the return of your deposit. No work will start.");
                returning = true;
            }
        } else {
            ensure!(!returning, "The return disappeared from the chain. No work started. Check market status --chain before resuming.");
            let waiting_note = ticket.fee_note.is_some()
                && !note.map(|n| n.active()).transpose()?.unwrap_or(false);
            let ready = payment.map(|p| p.active()).transpose()?.unwrap_or(false) && !waiting_note;
            // A new CAT can still be undone together with its older allowance.
            // Before any CAT arrives, the allowance has its own undo window.
            if let Some(until) = payment.or(note).and_then(|d| d.undo_until) {
                if let Some(w) = &window {
                    ensure!(w.until == until && w.payment == payment.map(|p| p.coin) && w.allowance == note.map(|p| p.coin),
                        "The payment changed during review. Nothing else submitted. Check {} status {id} --chain.", ctx.command());
                } else {
                    window = Some(UndoWindow::show(
                        ctx,
                        buyer.store,
                        &ticket,
                        &observed,
                        until,
                        inline,
                        chain,
                    )?);
                }
            } else if let Some(w) = window.take() {
                ensure!(!w.submitted && !(inline && typed_undo(ctx)?),
                    "The undo window closed before the return confirmed. No work started. Check {} status {id} --chain and use cancel to stop this order.", ctx.command());
                println!(
                    "Order {id} · undo window closed. Waiting for the remaining confirmations."
                );
                if ctx.progress_json {
                    detected = None;
                }
            }
            if ready {
                if matches!(chain, Chain::Local(_)) {
                    ctx.order_event("funded", &buyer.record, json!({}))?;
                }
                return Ok(payment.map(|p| p.coin));
            }
            let current = if waiting_note { note } else { payment };
            if let Some(d) = current {
                if detected != Some(d.coin.coin_id()) {
                    let kind = if waiting_note {
                        "fee allowance"
                    } else {
                        "payment"
                    };
                    println!("Order {id} · {kind} detected. Waiting for confirmations. Do not send it again.");
                    ctx.order_event(
                        "confirming",
                        &buyer.record,
                        json!({
                            "coin":d.coin.coin_id().to_string(), "allowance":waiting_note,
                            "undoUntil": d.undo_until,
                        }),
                    )?;
                    detected = Some(d.coin.coin_id());
                }
            } else if printed != Some(waiting_note) {
                if reconfirm {
                    // A recorded payment, pending undo or refund must remain
                    // inspectable even if the original provider is offline.
                    buyer.confirm_reservation()?;
                    reconfirm = false;
                    // Recheck the chain and expiry after the network call.
                    continue;
                }
                show_invoice(ctx, buyer, chain, &ticket, index, end, waiting_note)?;
                printed = Some(waiting_note);
                // The seller may have stopped while the separate TXCH
                // allowance confirmed. Check again before requesting a CAT.
                reconfirm = waiting_note;
            }
        }
        io::stdout().flush()?;
        for _ in 0..50 {
            if engine.closing() {
                break;
            }
            if let Some(w) = &mut window {
                if w.poll(ctx, chain)? {
                    break;
                }
            }
            thread::sleep(Duration::from_millis(200));
        }
    }
}

// A provider can close an order and exit before its last reply arrives.
// Only a confirmed spend of the exact invoice for the authorized amount
// can stand in for its acknowledgment.
fn reconcile_payment(buyer: &mut Customer<'_>, chain: Chain<'_>) -> Result<()> {
    let Chain::Local(node) = chain else {
        return Ok(());
    };
    let record = &mut buyer.record;
    let order = record.order();
    let acknowledged = record.buyer()?.delivered_receipts;
    let (index, funding) = if acknowledged < record.completed.len() {
        ensure!(
            acknowledged + 1 == record.completed.len(),
            "Check the saved payment history before resuming."
        );
        (
            acknowledged,
            record.completed[acknowledged].acceptance.body.deposit,
        )
    } else if let Some(coin) = record.deposit.filter(|_| !record.finished()) {
        // A seller can also settle a partially filled prepaid order after
        // acknowledging the last receipt, while the buyer is offline.
        (0, coin)
    } else {
        return Ok(());
    };
    let ticket = Ticket::new(order, index)?;
    let deposits = node.deposits(&ticket)?;
    if let Some(coin) = deposits
        .payments
        .iter()
        .find(|d| d.coin == funding && d.spent)
    {
        ensure!(
            coin.confirmed,
            "The deposit has been spent. Wait for confirmation, then resume."
        );
        let prepaid = order.payment == Payment::Escrow;
        let expected = if prepaid {
            record.authorized()?
        } else {
            ticket.principal
        };
        ensure!(
            node.outcome(order, coin, false)?.paid == expected,
            "The deposit closed for a different amount. Review market status --chain."
        );
        record.buyer_mut()?.delivered_receipts = record.completed.len();
        record.cancelled = prepaid && !record.finished();
        record.save(buyer.store)?;
        if record.cancelled {
            println!(
                "Order {} stopped · {}s accepted  {}/{}. Your node confirmed settlement. Do not pay again.",
                short(record.id()?), record.order().unit(), record.completed.len(), record.order().units()
            );
        } else if record.finished() {
            println!(
                "The full payout is confirmed on your node. No need to reconnect to the provider."
            );
        }
    }
    Ok(())
}

pub fn run(
    ctx: &ContextHost,
    buyer: &mut Customer<'_>,
    chain: Chain<'_>,
    single_order: bool,
) -> Result<()> {
    let id = short(buyer.record.id()?);
    let demo = matches!(chain, Chain::Demo);
    ensure!(!buyer.record.cancelled, "This order was stopped");
    reconcile_payment(buyer, chain)?;
    buyer.send_receipts()?;
    if buyer.record.finished() || buyer.record.cancelled {
        return Ok(());
    }
    buyer.record.order().offer().check_format()?;
    // A signed receipt can outlive the fill and its temporary drive.
    // Only a new delivery needs a verifier and working space.
    let local = buyer.record.buyer()?;
    local.destination.check(ctx)?;
    let temp = match &local.target {
        Target::Plots(_) => demo.then_some(local.destination.path.as_path()),
        Target::Fill { staging, .. } => {
            staging.check(ctx)?;
            Some(staging.path.as_path())
        }
    };
    let engine = &plot::engine(ctx, temp)?;
    let farm = buyer
        .record
        .order()
        .is_fill()
        .then(|| super::fill::owner(ctx, buyer))
        .transpose()?;
    buyer.reserve()?;
    let escrow = buyer.record.order().payment == Payment::Escrow;
    if escrow && buyer.record.deposit.is_none() {
        let Some(deposit) = funding(ctx, buyer, 0, chain, engine, single_order)? else {
            println!("Order {id} stopped. Your deposit was returned. No plotting started.");
            if buyer.cancel().is_err() {
                println!("The provider couldn't be reached. Its unused reservation will expire automatically.");
            }
            return Ok(());
        };
        buyer.record.deposit = Some(deposit);
        buyer.record.buyer_mut()?.confirming = None;
        buyer.record.buyer_mut()?.confirming_allowance = None;
        buyer.record.save(buyer.store)?;
        if !demo {
            println!("Order {id} · deposit confirmed");
        }
    }
    if let Some(farm) = farm {
        buyer.confirm_fill_deposit()?;
        return super::fill::serve(ctx, engine, buyer, chain, farm);
    }
    while !buyer.record.finished() {
        let record = &buyer.record;
        let order = record.order();
        let index = record.completed.len();
        ensure!(
            record.available(now()) && !engine.closing(),
            "Order expired or stopped. Check status before resuming."
        );
        let local = record.buyer()?;
        let name = plot::filename(ctx, order, index, local.timestamp)?;
        local.destination.check(ctx)?;
        let expected = local.destination.path.join(&name);
        if !demo {
            println!(
                "Order {id} · file {} of {} · members  {}",
                index + 1,
                order.units(),
                order.members()
            );
        }
        io::stdout().flush()?;
        let recovered = match &record.pending {
            Some(delivery) => plot::recover(engine, order, index, delivery, local)?,
            None => None,
        };
        let (path, file) = if let Some(existing) = recovered {
            existing
        } else {
            ensure!(
                !expected.try_exists()?,
                "A different file occupies {}. No file was replaced. Move the unrelated file and resume.",
                expected.display()
            );
            if !demo {
                println!("Waiting for the provider to produce the file…");
                ctx.order_event("generating", record, json!({}))?;
            }
            let mut peer = buyer.fetch()?;
            let record = &buyer.record;
            let order = record.order();
            let local = record.buyer()?;
            let delivery = record.pending.as_ref().context("Missing signed delivery")?;
            if !demo {
                println!("Receiving {} bytes from the provider…", delivery.body.bytes);
                ctx.order_event("receiving", record, json!({"bytes":delivery.body.bytes}))?;
            }
            let part = plot::receive(
                ctx,
                engine,
                &mut super::transport::Incoming::new(&mut peer, Duration::from_secs(90), || {
                    engine.closing() || now() >= order.deliver_by
                })?
                .download(|offset| buyer.retry_transfer(offset)),
                order,
                index,
                delivery,
                local,
            )?;
            drop(peer);
            if demo {
                println!("  2   Plot delivered. Checking every member on the buyer’s CPU…");
            } else {
                println!("Checking full proofs from every member…");
                ctx.order_event("checking", record, json!({}))?;
            }
            let published = plot::publish(ctx, engine, part, order, &local.destination, &name)?;
            if !escrow {
                // The wallet payment can be claimed without a signed receipt.
                // Verify the saved bytes *before* displaying that invoice too.
                plot::check_published(engine, order, &expected, &published)?;
            }
            (expected, published)
        };
        if demo {
            println!(
                "  3   Verified {} full proofs. The buyer saved the file and can sign a receipt.",
                file.proofs
            );
        } else {
            println!(
                "Verified {} full proofs · saved {}",
                file.proofs,
                path.display()
            );
        }
        if let Some(saved) = buyer.record.buyer()?.files.get(index) {
            ensure!(
                saved.digest == file.digest,
                "Saved file changed. No new receipt was issued."
            );
        } else {
            buyer.record.buyer_mut()?.files.push(file);
            buyer.record.save(buyer.store)?;
        }
        let coin = if escrow {
            let expected = buyer.record.deposit.context("Deposit was not confirmed")?;
            let ticket = Ticket::new(buyer.record.order(), index)?;
            chain
                .deposit(&ticket, Some(expected.coin_id()))?
                .context("Waiting for the original deposit to reconfirm")?
        } else {
            funding(ctx, buyer, index, chain, engine, false)?
                .context("Missing payment for the delivered file")?
        };
        let local = buyer.record.buyer()?;
        local.destination.check(ctx)?;
        plot::check_published(engine, buyer.record.order(), &path, &local.files[index])?;
        local.destination.check(ctx)?;
        ensure!(
            !engine.closing() && now() < buyer.record.order().deliver_by,
            "Order deadline passed or work stopped before authorization"
        );
        buyer.record.issue(coin, &buyer.store.identity.key())?;
        buyer.record.save(buyer.store)?;
        if !demo {
            ctx.order_event(
                "receipt",
                &buyer.record,
                json!({"proofs":buyer.record.buyer()?.files[index].proofs}),
            )?;
        }
        buyer.send_receipts()?;
        if !demo {
            println!("Order {id} · provider acknowledged file {}", index + 1);
        }
    }
    Ok(())
}
