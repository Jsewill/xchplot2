//! Only the buyer can initiate work. One signed file may be outstanding
//! per provider. A retry asks for that same group or repeats the saved
//! receipt. It never increments a balance twice.
use super::{
    direct,
    ledger::{short, Acceptance, Completion, Record, Reservation},
    node::{Deposit, Node, Observed},
    plot::{self, Delivery, Product, Resources},
    pool,
    settlement::Ticket,
    store::Store,
    terms::*,
    transport::*,
};
use crate::desktop::Engine;
use anyhow::{bail, ensure, Context, Result};
use chia_bls::SecretKey;
use coin_protocol::{Bytes32, Coin};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::thread;
use std::time::{Duration, Instant};

// A reservation can name up to 1,024 group IDs. File data is never JSON.
const MAX_CALL: usize = 96 << 10;
const MAX_REPLY: usize = 8 << 10;

#[derive(Serialize, Deserialize)]
struct Welcome {
    challenge: Bytes32,
    quote: Signed<Offer>,
}

#[derive(Clone, Serialize, Deserialize)]
enum Call {
    Reserve(Box<Signed<Order>>),
    Funded(Bytes32),
    Fetch {
        index: u32,
        member: Option<Member>,
        coin: Option<Bytes32>,
        offset: u64,
        direct: bool,
    },
    Accept(Box<Signed<Acceptance>>),
    Stop(Option<Bytes32>),
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    challenge: Bytes32,
    id: Bytes32,
    call: Call,
}

#[derive(Serialize, Deserialize)]
enum Reply {
    Reserved(Box<Signed<Reservation>>),
    Funded(Bytes32),
    Confirming,
    Working,
    File(Box<Signed<Delivery>>, Option<Bytes32>),
    Saved(Box<Signed<(Bytes32, u32)>>),
    Cancelled,
    Busy,
    FeeChanged,
    Refused,
}

fn reply(peer: &mut impl Read, fetching: Option<Bytes32>) -> Result<Reply> {
    let started = Instant::now();
    let mut next = 30;
    loop {
        match recv_limit(peer, MAX_REPLY)? {
            Reply::Working => {
                let id = fetching.context("Unexpected plotting update. Check the order before continuing.")?;
                let seconds = started.elapsed().as_secs();
                if seconds >= next {
                    println!("Order {} · provider still plotting · {seconds} s elapsed", short(id));
                    next = seconds + 60;
                }
            }
            Reply::Busy => bail!("The provider accepted another order. Try a different provider."),
            Reply::FeeChanged => bail!("The provider's node currently estimates higher fees than the order covers. Refresh the quote or try again later. Do not send funds."),
            Reply::Refused => bail!("The provider couldn't complete this request. Check the order deadline, deposit and provider status."),
            reply => return Ok(reply),
        }
    }
}

pub fn direct(link: Link, network: Network) -> Result<Signed<Offer>> {
    ensure!(
        link.role == Role::Provider,
        "Use the provider's direct link"
    );
    let mut peer = link.connect()?;
    let hello: Welcome = recv_limit(&mut peer, MAX_REPLY)?;
    send(&mut peer, &Option::<()>::None)?;
    hello.quote.validate(network, now())?;
    ensure!(
        hello.quote.body.pool.is_none() && hello.quote.body.endpoint == link.endpoint,
        "The quote does not match this provider link"
    );
    Ok(hello.quote)
}

#[cfg(test)]
#[test]
fn only_fetch_accepts_plotting_updates() -> Result<()> {
    let mut bytes = Vec::new();
    send(&mut bytes, &Reply::Working)?;
    send(&mut bytes, &Reply::Cancelled)?;
    assert!(reply(&mut bytes.as_slice(), None).is_err());
    assert!(matches!(
        reply(&mut bytes.as_slice(), Some(random()?))?,
        Reply::Cancelled
    ));
    Ok(())
}

pub struct Customer<'a> {
    pub store: &'a Store,
    pub record: Record,
    pub ctx: &'a super::ContextHost,
    // Only a grant verified during this session can open a new invoice.
    reserved_here: bool,
}

impl<'a> Customer<'a> {
    pub fn new(store: &'a Store, ctx: &'a super::ContextHost, record: Record) -> Self {
        Self {
            store,
            record,
            ctx,
            reserved_here: false,
        }
    }

    fn connect(&self, source: Link) -> Result<(Client, Welcome)> {
        ensure!(!(self.ctx.host.cancelled)(), "Cancelled");
        let offer = self.record.order().offer();
        let peer = pool::contact(source, offer.provider, offer.endpoint.pin)?;
        self.welcome(source, peer)
    }

    fn welcome(&self, source: Link, mut peer: Client) -> Result<(Client, Welcome)> {
        let offer = self.record.order().offer();
        let welcome: Welcome = recv_limit(
            &mut Incoming::new(&mut peer, CONTROL_TIMEOUT, || (self.ctx.host.cancelled)())?,
            MAX_REPLY,
        )?;
        welcome.quote.validate(offer.network, now())?;
        ensure!(
            welcome.quote.body.provider == offer.provider
                && welcome.quote.body.endpoint.pin == offer.endpoint.pin
                && welcome.quote.body.pool == source.pool_id()?,
            "Provider identity changed. Stop and confirm it before resuming."
        );
        Ok((peer, welcome))
    }

    fn order_connection(&self) -> Result<(Client, Welcome)> {
        let buyer = self.record.buyer()?;
        let previous = buyer.source.get();
        let error = match self.connect(previous) {
            Ok(connection) => return Ok(connection),
            Err(error) => error,
        };
        // An invitation or saved name never authorizes contacting other
        // pools. No order ID, receipt or work request leaves this computer
        // until the same TLS and signing keys have been verified.
        if !buyer.public_search
            || !previous.is_public_pool()
            || self.record.reservation.is_none()
            || (self.ctx.host.cancelled)()
        {
            return Err(error);
        }
        let offer = self.record.order().offer();
        eprintln!("The pool is unavailable. Looking for the same provider on other public pools…");
        let routes = super::find::live(self.ctx)
            .context("Unable to reach the provider. Do not pay again.")?;
        // Give a provider disconnected at the same time a chance to
        // register again. Bound the total wait, including empty pools.
        let start = Instant::now();
        for attempt in 0..4 {
            if attempt != 0 {
                for _ in 0..(5 << attempt) {
                    ensure!(!(self.ctx.host.cancelled)(), "Cancelled");
                    thread::sleep(Duration::from_millis(100));
                }
            }
            for &route in &routes {
                ensure!(!(self.ctx.host.cancelled)(), "Cancelled");
                if start.elapsed() >= Duration::from_secs(12) {
                    break;
                }
                let Ok(Some(peer)) = pool::try_contact(
                    route,
                    offer.provider,
                    offer.endpoint.pin,
                    Duration::from_secs(2),
                ) else {
                    continue;
                };
                let connection = self.welcome(route, peer)?;
                if previous != route {
                    buyer.source.set(route);
                    self.record.save(self.store)?;
                    println!("Reconnected to the same provider through {}. Your order and price are unchanged.", route.endpoint.addr);
                }
                return Ok(connection);
            }
        }
        Err(error.context("Could not reconnect to the same provider. Do not pay again."))
    }

    pub fn reconnect(&mut self, source: Link) -> Result<()> {
        ensure!(
            !self.record.buyer()?.relay_only || source.role != Role::Provider,
            "This order uses --relay-only. Ask the seller for a pool or room link."
        );
        ensure!(
            self.record.order().payment != Payment::Wallet || source.token.is_some(),
            "Wallet orders require a private invitation."
        );
        // Do not overwrite the saved route until both the original TLS
        // certificate and the original market key have been checked.
        let (mut peer, _) = self.connect(source)?;
        send(&mut peer, &Option::<()>::None)?;
        let buyer = self.record.buyer_mut()?;
        buyer.source.set(source);
        buyer.public_search = false;
        self.record.save(self.store)
    }

    fn call(&self, call: Call) -> Result<(Client, Reply)> {
        let can_wait = matches!(
            call,
            Call::Fetch { coin: Some(_), .. } | Call::Accept(_) | Call::Funded(_) | Call::Stop(_)
        );
        let end = self.record.order().deliver_by.min(now() + 300);
        let mut waiting = false;
        loop {
            let (peer, response) = self.request(call.clone())?;
            if !matches!(response, Reply::Confirming) {
                return Ok((peer, response));
            }
            drop(peer);
            ensure!(can_wait, "Unexpected request to wait for payment");
            if !waiting {
                let id = short(self.record.id()?);
                if matches!(call, Call::Stop(_)) {
                    println!("Order {id} · waiting for the provider's node to confirm the deposit before stopping. Do not pay again. Ctrl+C pauses.");
                } else {
                    println!("Order {id} · your node confirmed payment. Waiting for the provider's node. Do not pay again. Ctrl+C pauses.");
                }
                waiting = true;
            }
            // Give the other node time to catch up. Release the connection
            // between checks so the provider can also accept cancellation.
            for _ in 0..50 {
                ensure!(!(self.ctx.host.cancelled)(), "Cancelled");
                ensure!(now() < end, "The provider's node hasn't confirmed payment. Check both nodes and retry this command. Do not pay again.");
                thread::sleep(Duration::from_millis(200));
            }
        }
    }

    fn request(&self, call: Call) -> Result<(Client, Reply)> {
        let fetching = matches!(call, Call::Fetch { .. });
        let (mut peer, welcome) = self.order_connection()?;
        if matches!(
            call,
            Call::Reserve(_) | Call::Funded(_) | Call::Fetch { .. }
        ) {
            self.record.order().offer().check_format()?;
            welcome.quote.body.check_format()?;
        }
        let id = self.record.id()?;
        let request = Request {
            challenge: welcome.challenge,
            id,
            call,
        };
        send_limit(
            &mut peer,
            &Some(Signed::new("request", request, &self.store.identity.key())?),
            MAX_CALL,
        )?;
        let response = reply(
            &mut Incoming::new(&mut peer, Duration::from_secs(90), || {
                (self.ctx.host.cancelled)() || (fetching && now() >= self.record.order().deliver_by)
            })?,
            fetching.then_some(id),
        )?;
        Ok((peer, response))
    }

    fn request_reservation(&self) -> Result<Signed<Reservation>> {
        let (_, Reply::Reserved(grant)) =
            self.call(Call::Reserve(Box::new(self.record.request.clone())))?
        else {
            bail!("Provider did not reserve this order")
        };
        self.record.check_grant(&grant)?;
        Ok(*grant)
    }

    pub fn reserve(&mut self) -> Result<()> {
        if self.record.reservation.is_none() {
            self.record.reservation = Some(self.request_reservation()?);
            self.record.save(self.store)?;
            self.reserved_here = true;
        }
        ensure!(self.record.available(now()),"Reservation expired or closed. Do not fund it. Check market status for a deposit or refund.");
        Ok(())
    }

    pub fn needs_reservation_check(&self) -> bool {
        !self.reserved_here
    }

    pub fn confirm_reservation(&self) -> Result<()> {
        // Repeating the original request returns the same signed grant.
        // Never replace the buyer's terms or extend the payment window.
        let current = self.request_reservation().context(
            "Could not confirm the saved reservation. Do not pay. Check the provider and resume later.",
        )?;
        ensure!(
            self.record.reservation.as_ref() == Some(&current),
            "The provider returned a different reservation. Do not pay. Check market status --chain."
        );
        Ok(())
    }

    fn fetch_from(&self, offset: u64, first: bool) -> Result<(Client, Signed<Delivery>, bool)> {
        let index = self.record.completed.len();
        let buyer = self.record.buyer()?;
        let direct = first
            && !buyer.relay_only
            && buyer.try_direct_after <= now()
            && self.record.deposit.is_some()
            && buyer.source.get().role != Role::Provider;
        let (mut peer, Reply::File(delivery, ticket)) = self.call(Call::Fetch {
            index: index as u32,
            member: self.record.assigned,
            coin: self.record.deposit.map(|c| c.coin_id()),
            offset,
            direct,
        })?
        else {
            bail!("Expected a signed delivery from the provider")
        };
        delivery.validate(self.record.order(), index)?;
        ensure!(
            delivery.body.member == self.record.assigned,
            "The provider delivered a different member. No receipt was issued."
        );
        if let Some(previous) = &self.record.pending {
            ensure!(
                &*delivery == previous,
                "The retried delivery changed. No receipt was issued."
            );
        }
        let mut backed_off = false;
        if let Some(secret) = ticket {
            ensure!(
                direct,
                "The provider requested an unexpected direct connection"
            );
            let offer = self.record.order().offer();
            backed_off = !direct::receive(
                &mut peer,
                buyer.source.get(),
                offer.network,
                secret,
                offer.endpoint.pin,
            )?;
        }
        Ok((peer, *delivery, backed_off))
    }

    // A paced or busy farm may not request a member until after the initial
    // reservation would expire. Both peers must record the deposit first.
    pub fn confirm_fill_deposit(&self) -> Result<()> {
        if self.record.order().is_fill() {
            if let Some(deposit) = self.record.deposit {
                let coin = deposit.coin_id();
                ensure!(
                    matches!(self.call(Call::Funded(coin))?.1, Reply::Funded(id) if id == coin),
                    "The provider did not acknowledge the fill deposit. Do not pay again."
                );
            }
        }
        Ok(())
    }

    pub fn fetch(&mut self) -> Result<Client> {
        let (peer, delivery, backed_off) = self.fetch_from(0, true)?;
        if backed_off {
            self.record.buyer_mut()?.try_direct_after = now().saturating_add(600);
        }
        self.record.pending = Some(delivery);
        self.record.save(self.store)?;
        Ok(peer)
    }

    pub fn retry_transfer(&self, offset: u64) -> Result<Client> {
        let pending = self
            .record
            .pending
            .as_ref()
            .context("No pending transfer")?;
        ensure!(
            offset < pending.body.bytes,
            "Invalid plot transfer position"
        );
        println!(
            "Order {} · connection interrupted. Resuming after {offset} of {} bytes…",
            short(self.record.id()?),
            pending.body.bytes
        );
        Ok(self.fetch_from(offset, false)?.0)
    }

    pub fn send_receipts(&mut self) -> Result<()> {
        while self.record.buyer()?.delivered_receipts < self.record.completed.len() {
            let i = self.record.buyer()?.delivered_receipts;
            let acceptance = &self.record.completed[i].acceptance;
            let (_, Reply::Saved(saved)) = self.call(Call::Accept(Box::new(acceptance.clone())))?
            else {
                bail!("Missing provider acknowledgment")
            };
            saved.check("saved", &self.record.order().offer().provider)?;
            ensure!(
                saved.body == (self.record.id()?, i as u32 + 1),
                "Provider acknowledged a different delivery"
            );
            self.record.buyer_mut()?.delivered_receipts = i + 1;
            self.record.save(self.store)?;
        }
        Ok(())
    }

    pub fn cancel(&mut self) -> Result<()> {
        self.send_receipts()?;
        ensure!(!self.record.finished(), "The order is already complete");
        // The buyer may have seen a prepaid deposit before the seller's
        // node. A wallet payment or a CAT allowance alone is not a deposit.
        let coin = if self.record.order().payment == Payment::Escrow {
            self.record
                .deposit
                .or(self.record.buyer()?.confirming)
                .map(|d| d.coin_id())
        } else {
            None
        };
        let id = short(self.record.id()?);
        let (_, reply) = self.call(Call::Stop(coin)).with_context(|| {
            let cmd = self.ctx.command();
            format!("Order {id} · cancellation unconfirmed. Do not pay again. Check {cmd} status {id} --chain for extra or incorrect deposits. Ask the provider to check their node, then retry {cmd} cancel {id}.")
        })?;
        ensure!(
            matches!(reply, Reply::Cancelled),
            "Provider has not confirmed cancellation"
        );
        self.record.cancelled = true;
        self.record.save(self.store)
    }
}

impl Observed {
    fn deposit(&self, ticket: &Ticket<'_>) -> Result<Option<Coin>> {
        if ticket.fee_note.is_some() {
            let Some(note) = &self.allowance else {
                return Ok(None);
            };
            if !note.active()? {
                return Ok(None);
            }
        }
        let Some(deposit) = &self.payment else {
            return Ok(None);
        };
        Ok(deposit.active()?.then_some(deposit.coin))
    }

    fn outstanding(&self, ticket: &Ticket<'_>, expected: bool) -> bool {
        // A named deposit may still be missing on this node. A payment
        // already returned while the buyer was paused needs no settlement.
        let open = |d: &Option<Deposit>| {
            d.as_ref()
                .map_or(expected, |d| !d.spent && d.seconds_left > 0)
        };
        open(&self.payment) && (ticket.fee_note.is_none() || open(&self.allowance))
    }
}

#[cfg(test)]
#[test]
fn cancellation_waits_for_the_payment_and_the_separate_allowance() -> Result<()> {
    let (mut order, _, _) = sample_order(Payment::Escrow);
    order.quote.body.asset = Asset::Cat([6; 32].into());
    order.fee_allowance = 1;
    order.deliver_by = now() + CLAIM_WINDOW;
    let ticket = Ticket::new(&order, 0)?;
    let mut funds = Chain::Demo.observed(&ticket, None, None)?;
    assert!(!funds.outstanding(&ticket, false));
    assert!(funds.outstanding(&ticket, true));
    let payment = funds.payment.clone().unwrap();
    funds.allowance = Some(Deposit {
        coin: Coin::new(
            [7; 32].into(),
            ticket.fee_note.as_ref().unwrap().puzzle_hash,
            order.fee_allowance,
        ),
        confirmed: false,
        ..payment.clone()
    });
    assert!(funds.outstanding(&ticket, false));
    assert!(funds.deposit(&ticket)?.is_none());
    funds.allowance.as_mut().unwrap().confirmed = true;
    funds.payment.as_mut().unwrap().undo_until = Some(ticket.undo_blocks);
    assert!(funds.deposit(&ticket)?.is_none());
    funds.payment.as_mut().unwrap().undo_until = None;
    assert_eq!(funds.deposit(&ticket)?, Some(payment.coin));
    funds.payment.as_mut().unwrap().spent = true;
    assert!(!funds.outstanding(&ticket, false));
    assert!(!funds.outstanding(&ticket, true));
    funds.payment = None;
    assert!(!funds.outstanding(&ticket, false));
    assert!(funds.outstanding(&ticket, true));
    Ok(())
}

/// Practice is available only to the ephemeral, loopback demo. Both the
/// seller and buyer in every persistent profile require a real node.
#[derive(Clone, Copy)]
pub enum Chain<'a> {
    Local(&'a Node),
    Demo,
}
impl Chain<'_> {
    pub fn deposit(&self, ticket: &Ticket<'_>, expected: Option<Bytes32>) -> Result<Option<Coin>> {
        self.observed(ticket, expected, None)?.deposit(ticket)
    }

    pub fn observed(
        &self,
        ticket: &Ticket<'_>,
        expected: Option<Bytes32>,
        expected_allowance: Option<Bytes32>,
    ) -> Result<Observed> {
        match self {
            Self::Local(node) => node.payment(ticket, expected, expected_allowance),
            Self::Demo => {
                let coin = Coin::new(
                    digest(b"xchplot2-practice"),
                    ticket.puzzle_hash,
                    ticket.amount,
                );
                ensure!(
                    expected.is_none_or(|id| id == coin.coin_id()),
                    "Unexpected simulated deposit"
                );
                Ok(Observed {
                    payment: Some(Deposit {
                        coin,
                        parent: None,
                        spent: false,
                        confirmed: true,
                        seconds_left: ticket.deadline.saturating_sub(now()),
                        undo_until: None,
                    }),
                    allowance: None,
                })
            }
        }
    }
}

pub struct Provider<'a> {
    pub ctx: &'a super::ContextHost,
    pub store: &'a Store,
    pub chain: Chain<'a>,
    pub engine: &'a Engine,
    pub limits: &'a Resources,
    pub terms: Offer,
    pub active: Option<Record>,
    pub product: Option<Product>,
    pub served: u32,
    pub continuous: bool,
    pub auto_settle: bool,
}

impl Provider<'_> {
    pub fn quote(&self) -> Result<Signed<Offer>> {
        let mut offer = self.terms.clone();
        offer.available = self.active.is_none() && self.served < self.terms.capacity;
        offer.capacity = offer.capacity.saturating_sub(self.served).max(1);
        offer.expires = now() + OFFER_LIFETIME;
        Signed::new("offer", offer, &self.store.identity.key())
    }

    pub fn serve(
        &mut self,
        listener: &Listener,
        stream: std::net::TcpStream,
        board: Option<Link>,
    ) -> Result<()> {
        // A connection to the listening socket isn't an order. Discard an
        // incomplete handshake even in the local demo. Never dispatch a
        // request before the TLS and invitation checks have both succeeded.
        let Ok(mut peer) = listener.accept(stream) else {
            return Ok(());
        };
        let welcome = Welcome {
            challenge: random()?,
            quote: self.quote()?,
        };
        send(&mut peer, &welcome)?;
        let Some(request) = provider_request::<Option<Signed<Request>>>(&mut peer, MAX_CALL)?
        else {
            return Ok(());
        };
        let outcome = self.handle(&mut peer, request, welcome, listener, board);
        if outcome.is_err() {
            let _ = send(&mut peer, &Reply::Refused);
        }
        outcome
    }

    fn handle(
        &mut self,
        peer: &mut Server,
        request: Signed<Request>,
        welcome: Welcome,
        listener: &Listener,
        board: Option<Link>,
    ) -> Result<()> {
        let id = request.body.id;
        ensure!(
            request.body.challenge == welcome.challenge,
            "Expired request"
        );
        let me = self.store.identity.key();
        if let Call::Reserve(order) = &request.body.call {
            request.check("request", &order.body.buyer)?;
            ensure!(order.body.id()? == id, "Reservation ID mismatch");
            order.check("order", &order.body.buyer)?;
            if let Some(active) = &self.active {
                order.body.offer().check_format()?;
                if active.request != **order || !active.available(now()) {
                    return send(peer, &Reply::Busy);
                }
            } else {
                order.body.validate(self.terms.network, now())?;
                let mut current = welcome.quote.body;
                current.expires = order.body.offer().expires;
                ensure!(
                    current == *order.body.offer(),
                    "This quote is no longer offered"
                );
                ensure!(
                    self.store.load::<Record>(id)?.is_none(),
                    "An old reservation cannot be reopened"
                );
                // Each side checks affordability independently. Reconnecting
                // to an accepted order never renegotiates its signed cap.
                if let Chain::Local(node) = self.chain {
                    let [_, _, economy] = node.rates()?.estimates(self.terms.asset)?;
                    if order.body.fee_allowance < economy {
                        return send(peer, &Reply::FeeChanged);
                    }
                }
                let mut record = Record::new(*order.clone(), None);
                let first = Ticket::new(&order.body, 0)?;
                let body = Reservation {
                    order: id,
                    reserved_until: order.body.deliver_by.min(now() + 1800),
                    first_payment: first.puzzle_hash,
                    first_allowance: first.fee_note.map(|note| note.puzzle_hash),
                };
                record.reservation = Some(Signed::new("reservation", body, &me)?);
                record.save(self.store)?;
                if matches!(self.chain, Chain::Local(_)) {
                    self.ctx
                        .order_event("reserved", &record, serde_json::json!({}))?;
                }
                if order.body.is_fill() {
                    println!(
                        "Order {} reserved · up to {} fill members",
                        short(id),
                        order.body.units()
                    );
                } else if matches!(self.chain, Chain::Local(_)) {
                    println!(
                        "Order {} reserved · files  {} · members per file  {}",
                        short(id),
                        order.body.units(),
                        order.body.members()
                    );
                }
                self.active = Some(record);
            }
            let grant = self
                .active
                .as_ref()
                .and_then(|r| r.reservation.as_ref())
                .context("Missing provider reservation")?;
            return send(peer, &Reply::Reserved(Box::new(grant.clone())));
        }
        if self
            .active
            .as_ref()
            .filter(|r| r.available(now()))
            .map(|r| r.id())
            .transpose()?
            != Some(id)
        {
            // Loss of the final reply must be recoverable even after we have
            // started serving a new buyer.
            let old = Record::load(self.store, id)?;
            request.check("request", &old.order().buyer)?;
            match request.body.call {
                Call::Accept(ack) if old.completed.iter().any(|c| c.acceptance == *ack) => {
                    return saved(peer, &me, id, ack.body.count)
                }
                Call::Stop(_) if old.cancelled => return send(peer, &Reply::Cancelled),
                _ => bail!("No active reservation for order {}", short(id)),
            }
        }
        let record = self.active.as_mut().context("Missing reservation")?;
        request.check("request", &record.order().buyer)?;
        ensure!(record.available(now()), "This order is closed");
        match request.body.call {
            Call::Funded(id) => {
                ensure!(
                    record.order().is_fill(),
                    "This order does not supply a fill"
                );
                let ticket = Ticket::new(record.order(), 0)?;
                let Some(coin) = self.chain.deposit(&ticket, Some(id))? else {
                    return send(peer, &Reply::Confirming);
                };
                ensure!(
                    record.deposit.is_none_or(|prior| prior == coin),
                    "The deposit was replaced"
                );
                record.deposit = Some(coin);
                record.awaiting_close = self.continuous;
                record.save(self.store)?;
                self.ctx
                    .order_event("funded", record, serde_json::json!({}))?;
                println!(
                    "Order {} · funded and waiting for fill to assign work",
                    short(record.id()?)
                );
                send(peer, &Reply::Funded(coin.coin_id()))
            }
            Call::Fetch {
                index,
                member,
                coin,
                offset,
                direct,
            } => {
                let index = index as usize;
                record.check_assignment(member)?;
                ensure!(
                    index == record.completed.len(),
                    "Only one delivery can be outstanding"
                );
                ensure!(
                    offset == 0
                        || record
                            .pending
                            .as_ref()
                            .is_some_and(|d| offset < d.body.bytes),
                    "Cannot resume outside the signed delivery"
                );
                let order = record.order();
                let deposit = if order.payment == Payment::Escrow {
                    let ticket = Ticket::new(order, index)?;
                    ensure!(
                        coin.is_some(),
                        "A deposit must be confirmed before plotting"
                    );
                    let Some(funding) = self.chain.deposit(&ticket, coin)? else {
                        return send(peer, &Reply::Confirming);
                    };
                    ensure!(
                        record.deposit.is_none_or(|prior| prior == funding),
                        "The deposit was replaced"
                    );
                    Some(funding)
                } else {
                    ensure!(
                        coin.is_none() && self.terms.accepts_wallet,
                        "Wallet payments are not enabled here"
                    );
                    None
                };
                if record.deposit != deposit || record.assigned != member {
                    record.deposit = deposit;
                    record.assigned = member;
                    record.awaiting_close = self.continuous;
                    record.save(self.store)?;
                }
                let order = record.order();
                if self.product.is_none() {
                    if matches!(self.chain, Chain::Local(_)) {
                        self.ctx
                            .order_event("generating", record, serde_json::json!({}))?;
                        println!(
                            "Order {} · plotting {} {} of {}",
                            short(id),
                            order.unit(),
                            index + 1,
                            order.units()
                        );
                    }
                    let start = Instant::now();
                    let product = working(peer, || {
                        plot::produce(self.engine, self.limits, order, index, member, &me)
                    })?;
                    if matches!(self.chain, Chain::Local(_)) {
                        println!(
                            "Prepared in {:.3} s/member · {} bytes in this delivery",
                            start.elapsed().as_secs_f64() / f64::from(order.members()),
                            product.delivery.body.bytes
                        );
                    }
                    self.product = Some(product);
                }
                let product = self.product.as_mut().context("No completed plot")?;
                if let Some(previous) = &record.pending {
                    ensure!(
                        *previous == product.delivery,
                        "The regenerated file differs from its signed delivery"
                    );
                }
                if record.pending.is_none() {
                    record.pending = Some(product.delivery.clone());
                    record.save(self.store)?;
                }
                // Offer a peer route only for a funded delivery. The tag
                // comes from the encrypted channel, never the public listing.
                let route = board.filter(|_| direct && offset == 0 && record.deposit.is_some());
                let secret = route.map(|_| random()).transpose()?;
                send(
                    peer,
                    &Reply::File(Box::new(product.delivery.clone()), secret),
                )?;
                if let (Some(link), Some(secret)) = (route, secret) {
                    direct::deliver(peer, link, record.order().offer().network, secret, listener)?;
                }
                std::io::Seek::seek(&mut product.file, std::io::SeekFrom::Start(offset))?;
                let mut transfer = plot::Transfer::new(&product.delivery.body, offset, "sending");
                let mut buf = vec![0; 256 << 10];
                loop {
                    ensure!(
                        !self.engine.closing() && now() < record.order().deliver_by,
                        "Transfer cancelled or expired"
                    );
                    let n = product.file.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    peer.write_all(&buf[..n])?;
                    transfer.advance(n);
                }
                peer.flush()?;
                if matches!(self.chain, Chain::Local(_)) {
                    transfer.summary();
                    self.ctx.order_event(
                        "sent",
                        record,
                        serde_json::json!({"bytes":product.delivery.body.bytes}),
                    )?;
                    println!(
                        "Order {} · sent {} {} · waiting for buyer verification",
                        short(id),
                        record.order().unit(),
                        index + 1
                    );
                }
                Ok(())
            }
            Call::Accept(ack) => {
                if record.completed.iter().any(|c| c.acceptance == *ack) {
                    return saved(peer, &me, id, ack.body.count);
                }
                let index = record.completed.len();
                let delivery = record.pending.clone().context("No pending delivery")?;
                let done = Completion {
                    delivery,
                    acceptance: *ack,
                };
                let order = record.order();
                done.check(order, index, record.deposit)?;
                let ticket = Ticket::new(order, index)?;
                let deposit = done.acceptance.body.deposit;
                let Some(confirmed) = self.chain.deposit(&ticket, Some(deposit.coin_id()))? else {
                    return send(peer, &Reply::Confirming);
                };
                ensure!(
                    confirmed == deposit,
                    "The confirmed payment differs from the receipt"
                );
                let members = u32::from(order.members());
                record.completed.push(done);
                record.pending = None;
                record.assigned = None;
                record.save(self.store)?;
                self.product = None;
                self.served = self.served.saturating_add(members);
                if matches!(self.chain, Chain::Local(_)) {
                    self.ctx.order_event(
                        if record.finished() {
                            "completed"
                        } else {
                            "accepted"
                        },
                        record,
                        serde_json::json!({}),
                    )?;
                    println!(
                        "Order {} · {}s authorized  {}/{}",
                        short(id),
                        record.order().unit(),
                        index + 1,
                        record.order().units()
                    );
                }
                if record.finished() && matches!(self.chain, Chain::Local(_)) && !self.continuous {
                    println!(
                        "Order {} complete. Review payment with {} settle {}",
                        short(id),
                        self.ctx.command(),
                        short(id)
                    );
                }
                saved(peer, &me, id, index as u32 + 1)
            }
            Call::Stop(coin) => {
                let prepaid = record.order().payment == Payment::Escrow;
                ensure!(coin.is_none() || prepaid, "Unexpected prepaid deposit");
                if record.deposit.is_none() && prepaid && self.auto_settle {
                    // The buyer can stop at the invoice and pay while paused.
                    // Look for that deposit before releasing an automatic seller.
                    let ticket = Ticket::new(record.order(), 0)?;
                    let funds = match (self.chain, coin) {
                        (Chain::Local(node), None) => node.payment_for_cancellation(&ticket),
                        _ => self.chain.observed(&ticket, coin, None),
                    }
                    .with_context(|| {
                        format!("Order {} · cancellation pending. Could not check for a deposit. The order remains open for the buyer to retry. Ctrl+C pauses.", short(id))
                    })?;
                    if funds.outstanding(&ticket, coin.is_some()) {
                        let Some(confirmed) = funds.deposit(&ticket)? else {
                            return send(peer, &Reply::Confirming);
                        };
                        record.deposit = Some(confirmed);
                        record.awaiting_close = self.continuous;
                    }
                }
                record.cancelled = true;
                record.save(self.store)?;
                self.product = None;
                self.ctx
                    .order_event("cancelled", record, serde_json::json!({}))?;
                println!(
                    "Order {} stopped. Review payment with {} settle {}",
                    short(id),
                    self.ctx.command(),
                    short(id)
                );
                send(peer, &Reply::Cancelled)
            }
            Call::Reserve(_) => unreachable!(),
        }
    }
}

fn saved(peer: &mut Server, key: &SecretKey, id: Bytes32, count: u32) -> Result<()> {
    send(
        peer,
        &Reply::Saved(Box::new(Signed::new("saved", (id, count), key)?)),
    )
}

fn working<T: Send>(peer: &mut Server, run: impl FnOnce() -> Result<T> + Send) -> Result<T> {
    thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        scope.spawn(move || {
            let _ = tx.send(run());
        });
        loop {
            match rx.recv_timeout(Duration::from_secs(5)) {
                Ok(result) => return result,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    // The worker is already committed to this file. A lost
                    // keepalive must not discard it and force a second plot.
                    if send(peer, &Reply::Working).is_err() {
                        return rx.recv().context("Producer stopped before publication")?;
                    }
                }
                Err(_) => bail!("Producer stopped before publication"),
            }
        }
    })
}
