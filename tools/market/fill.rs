//! A prepaid generation worker for an already running farm. The controller
//! requests a public member as it admits work. Only the buyer terminal can
//! authorize a payout and it remains in control of the deposit throughout.
use super::{
    exchange::{Chain, Customer},
    handoff::Slot,
    ledger::{short, Target},
    plot::{self, Destination},
    settlement::Ticket,
    terms::*,
    transport::Incoming,
    ContextHost,
};
use crate::desktop::{Engine, FillOwnerInfo};
use anyhow::{ensure, Context, Result};
use std::ffi::CString;
use std::io::{self, Write};
use std::path::Path;
use std::thread;
use std::time::{Duration, Instant};

pub fn locate(ctx: &ContextHost, path: &Path) -> Result<(Destination, FillOwnerInfo)> {
    ensure!(ctx.groups, "This build does not support fill");
    let directory = Destination::open(ctx, path)?;
    let owner = inspect(ctx, &directory)?;
    Ok((directory, owner))
}

fn inspect(ctx: &ContextHost, directory: &Destination) -> Result<FillOwnerInfo> {
    directory.check(ctx)?;
    let path = CString::new(
        directory
            .path
            .to_str()
            .context("Choose a UTF-8 destination")?,
    )?;
    let mut owner = FillOwnerInfo::default();
    ensure!(
        (ctx.host.running_fill)(path.as_ptr(), &mut owner) && owner.pid > 0,
        "Check xchplot2 status on the fill machine. Use a directory owned by its running job."
    );
    ensure!(
        owner.k == ctx.network.k(),
        "This fill uses k{}. The selected network requires k{}.",
        owner.k,
        ctx.network.k()
    );
    super::handoff::active(ctx, owner.job.into(), owner.pid)?;
    Ok(owner)
}

pub fn owner(ctx: &ContextHost, buyer: &Customer<'_>) -> Result<FillOwnerInfo> {
    let local = buyer.record.buyer()?;
    let Target::Fill { job, .. } = &local.target else {
        anyhow::bail!("Expected a fill order")
    };
    let current = inspect(ctx, &local.destination)?;
    ensure!(current.job == job.to_bytes() && current.strength == buyer.record.order().offer().strength,
        "This destination now belongs to different work. Resume the original fill or cancel this order.");
    Ok(current)
}

fn wait(engine: &Engine, order: &Order) -> Result<()> {
    ensure!(
        !engine.closing() && now() < order.deliver_by,
        "Worker paused or delivery deadline reached"
    );
    thread::sleep(Duration::from_millis(50));
    Ok(())
}

// The controller can accept a member just as the buyer terminal exits.
// Check its durable acknowledgment before requesting, cancelling or paying
// for any more work. A file waiting for pickup is not an acknowledgment.
fn finish_handoff(buyer: &mut Customer<'_>, accepted: bool) -> Result<()> {
    let pending = buyer
        .record
        .buyer_mut()?
        .handoff
        .take()
        .context("Missing fill handoff")?;
    if accepted {
        let coin = buyer.record.deposit.context("Missing fill deposit")?;
        buyer.record.buyer_mut()?.files.push(pending.verified);
        buyer.record.issue(coin, &buyer.store.identity.key())?;
    }
    buyer.record.save(buyer.store)
}

pub fn recover(ctx: &ContextHost, buyer: &mut Customer<'_>) -> Result<()> {
    let local = buyer.record.buyer()?;
    let Some(handoff) = &local.handoff else {
        return Ok(());
    };
    let Target::Fill { job, .. } = &local.target else {
        anyhow::bail!("Expected a fill order")
    };
    let member = buyer.record.assigned.context("Missing fill assignment")?;
    let (accepted, dir) = handoff.recover(ctx, *job, member)?;
    finish_handoff(buyer, accepted)?;
    super::handoff::retire(&dir);
    if accepted {
        println!(
            "Recovered the receipt for member {} of group {}. No repeat work needed.",
            member.number(),
            short(member.group)
        );
    }
    Ok(())
}

fn stop_idle(ctx: &ContextHost, buyer: &mut Customer<'_>) -> Result<()> {
    let id = short(buyer.record.id()?);
    let cmd = ctx.command();
    buyer.cancel().with_context(|| {
        format!(
        "The fill ended before all work was assigned. Contact the provider with {cmd} cancel {id}.")
    })?;
    println!("Order {id} stopped because the fill ended. The provider can settle {} accepted members and return the remaining balance. Check {cmd} status {id} --chain.",
        buyer.record.completed.len());
    Ok(())
}

pub fn serve(
    ctx: &ContextHost,
    engine: &Engine,
    buyer: &mut Customer<'_>,
    chain: Chain<'_>,
    mut current: FillOwnerInfo,
) -> Result<()> {
    let id = short(buyer.record.id()?);
    println!(
        "Order {id} · worker ready for fill {}. Ctrl+C pauses this order.",
        short(current.job.into())
    );
    let mut last_check = Instant::now();
    'active: while !buyer.record.finished() {
        let record = &buyer.record;
        let order = record.order();
        let i = record.completed.len();
        let accepted = record
            .completed
            .iter()
            .filter_map(|c| c.delivery.body.member)
            .collect();
        let root = match super::handoff::active(ctx, current.job.into(), current.pid) {
            Ok(root) => root,
            Err(_) => {
                if let Ok(new) = owner(ctx, buyer) {
                    current = new;
                    continue;
                } else {
                    return stop_idle(ctx, buyer);
                }
            }
        };
        let mut slot = Slot::offer(&root, order, record.assigned, accepted)?;
        if let Some(m) = record.assigned {
            println!("Waiting for fill to request member {} of group {} again. If the farm has moved on, pause and cancel this order.", m.number(), short(m.group));
        } else {
            println!(
                "Waiting for fill · {} of {} paid members accepted",
                i,
                order.units()
            );
        }
        io::stdout().flush()?;
        let task = loop {
            if let Some(task) = slot.request()? {
                break task;
            }
            if last_check.elapsed() >= Duration::from_secs(1) {
                last_check = Instant::now();
                if !slot.farm_active()? {
                    drop(slot);
                    let _ = std::fs::remove_dir(&root);
                    continue 'active;
                }
            }
            wait(engine, order)?;
        };
        record.check_assignment(Some(task))?;
        record.buyer()?.destination.check(ctx)?;
        ensure!(
            record.available(now()) && !engine.closing(),
            "Work stopped before the next member"
        );
        buyer.record.assigned = Some(task);
        buyer.record.save(buyer.store)?;
        println!(
            "Order {id} · requesting group {} · collection {} · member {}",
            short(task.group),
            task.collection,
            task.number()
        );
        let mut peer = buyer.fetch()?;
        let order = buyer.record.order();
        let delivery = buyer
            .record
            .pending
            .as_ref()
            .context("Missing signed delivery")?;
        let (file, verified) = plot::receive_member(
            engine,
            order,
            delivery,
            &mut Incoming::new(&mut peer, Duration::from_secs(90), || {
                engine.closing() || now() >= order.deliver_by
            })?
            .download(|offset| buyer.retry_transfer(offset)),
        )?;
        drop(peer);
        let expected = buyer.record.deposit.context("Deposit was not confirmed")?;
        let ticket = Ticket::new(order, i)?;
        let coin = chain
            .deposit(&ticket, Some(expected.coin_id()))?
            .context("Waiting for the original deposit to reconfirm")?;
        ensure!(
            coin == expected && !engine.closing() && now() < order.deliver_by,
            "Payment or order changed before handoff. No receipt was issued."
        );
        println!(
            "Verified {} full proofs · waiting for fill to accept this member",
            verified.proofs
        );
        let (digest, bytes) = (delivery.body.digest, delivery.body.bytes);
        buyer.record.buyer_mut()?.handoff = Some(slot.pending(current.pid, verified)?);
        buyer.record.save(buyer.store)?;
        slot.deliver(task, digest, file.path(), bytes)?;
        while !slot.accepted(task, digest)? {
            wait(engine, buyer.record.order())?;
        }
        finish_handoff(buyer, true)?;
        slot.complete();
        drop(file);
        buyer.send_receipts()?;
        println!(
            "Order {id} · fill accepted member {} of {} · provider acknowledged",
            i + 1,
            buyer.record.order().units()
        );
    }
    Ok(())
}
