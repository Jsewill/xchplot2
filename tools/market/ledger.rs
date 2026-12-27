//! Both parties journal the same signed order, reservation and deliveries.
//! Private buyer data is kept outside that transcript. Records use the
//! complete order digest, even when the terminal shows a short ID.
use super::{
    plot::{Delivery, Destination, Keys, Published},
    settlement::{Receipt, Ticket},
    store::Store,
    terms::*,
    transport::Link,
};
use anyhow::{ensure, Context, Result};
use chia_bls::SecretKey;
use coin_protocol::{Bytes32, Coin};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Reservation {
    pub order: Bytes32,
    pub reserved_until: u64,
    // Agree on the exact contract before the buyer sees a payment address.
    pub first_payment: Bytes32,
    pub first_allowance: Option<Bytes32>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Acceptance {
    pub order: Bytes32,
    pub count: u32,
    pub delivery: Bytes32,
    pub deposit: Coin,
    pub authorization: Option<Receipt>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Completion {
    pub delivery: Signed<Delivery>,
    pub acceptance: Signed<Acceptance>,
}

impl Completion {
    pub fn check(&self, order: &Order, index: usize, previous: Option<Coin>) -> Result<()> {
        self.delivery.validate(order, index)?;
        self.acceptance.check("receipt", &order.buyer)?;
        let ack = &self.acceptance.body;
        let ticket = Ticket::new(order, index)?;
        ensure!(
            ack.order == order.id()?
                && ack.count as usize == index + 1
                && ack.delivery == commitment("delivery", &self.delivery)?
                && ack.deposit.amount == ticket.amount
                && ack.deposit.puzzle_hash == ticket.puzzle_hash,
            "Receipt does not belong to this delivery"
        );
        if order.payment == Payment::Escrow {
            let receipt = ack
                .authorization
                .as_ref()
                .context("Missing escrow authorization")?;
            ensure!(
                receipt.count == ack.count
                    && receipt.delivery == ack.delivery
                    && previous.is_none_or(|p| p == ack.deposit),
                "Receipt is bound to a different payment"
            );
            ticket.check(receipt, ack.deposit)?;
        } else {
            ensure!(
                ack.authorization.is_none(),
                "Unexpected authorization on a wallet payment"
            );
        }
        Ok(())
    }
}

// A fill never gives the market its seed or plot memo. A fresh salt
// prevents two sellers correlating orders by the farm's private job ID.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Target {
    Plots(Keys),
    Fill {
        job: Bytes32,
        salt: Bytes32,
        staging: Destination,
    },
}
impl Target {
    pub fn check(&self, order: &Order) -> Result<()> {
        let matched = match (self, &order.work) {
            (Self::Plots(keys), Work::Files { groups, .. }) => {
                keys.groups(order.offer().strength) == *groups
            }
            (Self::Fill { job, salt, .. }, Work::Fill { reference, .. }) => {
                commitment("fill", &(*job, *salt))? == *reference
            }
            _ => false,
        };
        ensure!(
            matched,
            "The saved plotting job differs from the order. Check the buyer profile."
        );
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Buyer {
    // A transfer can reconnect while the verifier borrows the pending
    // delivery. Only the route may change. The signed order stays fixed.
    pub source: std::cell::Cell<Link>,
    #[serde(default)]
    pub public_search: bool,
    pub relay_only: bool,
    pub try_direct_after: u64,
    pub target: Target,
    pub destination: Destination,
    pub timestamp: u64,
    pub files: Vec<Published>,
    pub handoff: Option<super::handoff::Pending>,
    pub delivered_receipts: usize,
    // Preserve an observed transaction across restarts while it confirms.
    // This is never sufficient to begin work or authorize payment.
    pub confirming: Option<Coin>,
    pub confirming_allowance: Option<Coin>,
}

impl Buyer {
    pub fn keys(&self) -> Result<&Keys> {
        match &self.target {
            Target::Plots(keys) => Ok(keys),
            Target::Fill { .. } => anyhow::bail!("Only fill can finish this member"),
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Record {
    version: u8,
    pub request: Signed<Order>,
    pub reservation: Option<Signed<Reservation>>,
    pub deposit: Option<Coin>,
    // Local provider state. A restart must check the previous payout
    // before it can offer another prepaid order.
    #[serde(default)]
    pub awaiting_close: bool,
    pub assigned: Option<Member>,
    pub pending: Option<Signed<Delivery>>,
    pub completed: Vec<Completion>,
    pub cancelled: bool,
    pub local: Option<Buyer>,
}

impl Record {
    pub fn new(request: Signed<Order>, buyer: Option<Buyer>) -> Self {
        Self {
            version: 1,
            request,
            reservation: None,
            deposit: None,
            awaiting_close: false,
            assigned: None,
            pending: None,
            completed: Vec::new(),
            cancelled: false,
            local: buyer,
        }
    }

    pub fn order(&self) -> &Order {
        &self.request.body
    }
    pub fn id(&self) -> Result<Bytes32> {
        self.order().id()
    }
    pub fn buyer(&self) -> Result<&Buyer> {
        self.local
            .as_ref()
            .context("Open this order in the buyer profile")
    }
    pub fn buyer_mut(&mut self) -> Result<&mut Buyer> {
        self.local
            .as_mut()
            .context("Open this order in the buyer profile")
    }
    pub fn finished(&self) -> bool {
        self.completed.len() == self.order().units()
    }
    pub fn authorized(&self) -> Result<u64> {
        self.order()
            .group_price()?
            .checked_mul(self.completed.len() as u64)
            .context("Provider payout is too large")
    }
    pub fn check_assignment(&self, task: Option<Member>) -> Result<()> {
        ensure!(
            self.order().is_fill() == task.is_some(),
            "The work type differs from the prepaid order"
        );
        if let Some(member) = task {
            ensure!(
                self.assigned.is_none_or(|saved| saved == member),
                "Resume the outstanding member before requesting another"
            );
            ensure!(
                !self
                    .completed
                    .iter()
                    .any(|entry| entry.delivery.body.member == task),
                "That member has already been accepted on this order"
            );
        }
        Ok(())
    }
    pub fn available(&self, time: u64) -> bool {
        !self.cancelled
            && !self.finished()
            && time < self.order().deliver_by
            && (self.pending.is_some()
                || self.deposit.is_some()
                || !self.completed.is_empty()
                || self
                    .reservation
                    .as_ref()
                    .is_some_and(|r| r.body.reserved_until > time))
    }

    pub fn check_grant(&self, grant: &Signed<Reservation>) -> Result<()> {
        grant.check("reservation", &self.order().offer().provider)?;
        ensure!(
            grant.body.order == self.id()? && grant.body.reserved_until <= self.order().deliver_by,
            "The provider reserved a different job or deadline"
        );
        let first = Ticket::new(self.order(), 0)?;
        ensure!(
            grant.body.first_payment == first.puzzle_hash
                && grant.body.first_allowance == first.fee_note.map(|note| note.puzzle_hash),
            "Payment terms differ. Do not send funds. Check both xchplot2 versions."
        );
        Ok(())
    }

    pub fn issue(&mut self, deposit: Coin, sk: &SecretKey) -> Result<()> {
        let index = self.completed.len();
        ensure!(
            self.buyer()?.files.len() == index + 1,
            "Verify and accept the delivery before issuing a receipt"
        );
        let delivery = self
            .pending
            .clone()
            .context("Missing the signed plot delivery")?;
        let count = index as u32 + 1;
        let marker = commitment("delivery", &delivery)?;
        let order = self.order();
        let authorization = if order.payment == Payment::Escrow {
            Some(Ticket::new(order, index)?.accept(sk, deposit, count, marker)?)
        } else {
            None
        };
        let body = Acceptance {
            order: order.id()?,
            count,
            delivery: marker,
            deposit,
            authorization,
        };
        let completion = Completion {
            delivery,
            acceptance: Signed::new("receipt", body, sk)?,
        };
        completion.check(order, index, self.deposit)?;
        self.completed.push(completion);
        self.pending = None;
        self.assigned = None;
        self.buyer_mut()?.confirming = None;
        self.buyer_mut()?.confirming_allowance = None;
        Ok(())
    }

    pub fn load(store: &Store, id: Bytes32) -> Result<Self> {
        let record = store
            .load::<Self>(id)?
            .context("No such order. Check the profile and order ID.")?;
        let order = record.order();
        ensure!(
            record.version == 1 && order.id()? == id,
            "Saved order ID or version mismatch"
        );
        record.request.check("order", &order.buyer)?;
        order.quote.check("offer", &order.offer().provider)?;
        order.offer().check_format_name()?;
        let me = store.identity.key().public_key();
        ensure!(
            !record.awaiting_close || (record.local.is_none() && record.deposit.is_some()),
            "Invalid provider payment state. Check the order backup."
        );
        if let Some(b) = &record.local {
            b.target.check(order)?;
            let source = b.source.get();
            source.check_network(order.offer().network)?;
            ensure!(
                (!b.public_search || (source.is_public_pool() && order.payment == Payment::Escrow))
                    && (!b.relay_only || source.role != super::transport::Role::Provider)
                    && (order.payment != Payment::Wallet || source.token.is_some()),
                "Inconsistent saved connection settings. Check the order backup."
            );
            if let Some(handoff) = &b.handoff {
                ensure!(
                    order.is_fill()
                        && record.deposit.is_some()
                        && record.assigned.is_some()
                        && b.files.len() == record.completed.len()
                        && handoff.verified.proofs > 0
                        && record
                            .pending
                            .as_ref()
                            .is_some_and(|d| d.body.digest == handoff.verified.digest),
                    "Inconsistent pending fill handoff. Check your private order records."
                );
            }
            ensure!(
                me == order.buyer
                    && b.files.len() >= record.completed.len()
                    && b.files.len()
                        <= record.completed.len() + usize::from(record.pending.is_some())
                    && b.delivered_receipts <= record.completed.len(),
                "Inconsistent private buyer records. Restore your backup."
            );
            if let Some(coin) = b.confirming {
                let ticket = Ticket::new(order, record.completed.len())?;
                ensure!(
                    record.deposit.is_none()
                        && ticket.puzzle_hash == coin.puzzle_hash
                        && ticket.amount == coin.amount,
                    "The pending payment belongs to a different invoice. Check your order backup."
                );
            }
            if let Some(coin) = b.confirming_allowance {
                let ticket = Ticket::new(order, record.completed.len())?;
                ensure!(record.deposit.is_none()
                    && ticket.fee_note.is_some_and(|n| n.puzzle_hash == coin.puzzle_hash)
                    && coin.amount == order.fee_allowance,
                    "The pending network allowance belongs to a different invoice. Check your order backup.");
            }
        } else {
            ensure!(
                me == order.offer().provider,
                "This order belongs to a different provider profile"
            );
        }
        if let Some(grant) = &record.reservation {
            record.check_grant(grant)?;
        }
        if let Some(coin) = record.deposit {
            let ticket = Ticket::new(order, 0)?;
            ensure!(
                order.payment == Payment::Escrow
                    && ticket.puzzle_hash == coin.puzzle_hash
                    && ticket.amount == coin.amount,
                "The saved deposit belongs to a different order. Check your backup."
            );
        }
        if record.assigned.is_some() {
            ensure!(
                record.deposit.is_some() && !record.finished(),
                "Assignment has no remaining prepaid allowance"
            );
            record.check_assignment(record.assigned)?;
        }
        if let Some(d) = &record.pending {
            d.validate(order, record.completed.len())?;
            ensure!(
                d.body.member == record.assigned,
                "Saved delivery differs from the assigned member"
            );
        }
        let mut seen = std::collections::HashSet::new();
        for (i, d) in record.completed.iter().enumerate() {
            d.check(order, i, record.deposit)?;
            if let Some(task) = d.delivery.body.member {
                ensure!(
                    seen.insert(task),
                    "Two saved receipts refer to the same member"
                );
            }
        }
        Ok(record)
    }

    pub fn save(&self, store: &Store) -> Result<()> {
        store.save(self.id()?, self)
    }
}

pub fn short(id: Bytes32) -> String {
    id.to_string()[..12].into()
}

pub fn resolve(store: &Store, prefix: &str) -> Result<Bytes32> {
    ensure!(
        prefix.len() >= 8 && prefix.bytes().all(|c| c.is_ascii_hexdigit()),
        "Give at least 8 hexadecimal digits of the order ID from market status"
    );
    let ids = store.ids()?;
    let mut found = ids
        .into_iter()
        .filter(|i| i.to_string().starts_with(&prefix.to_lowercase()));
    let id = found
        .next()
        .context("No matching order. Check your profile and network.")?;
    ensure!(
        found.next().is_none(),
        "More than one order matches. Supply a longer ID."
    );
    Ok(id)
}
