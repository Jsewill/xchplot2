//! A pool is a directory plus a rendezvous point. Only a live provider
//! socket can be selected. Only an explicit public search requests other
//! pools. A listing can never redirect a buyer to another address.
use super::{
    admission::{Admission, Pair, Slot, MAX_CONNECTIONS},
    direct::Meetings,
    directory,
    listing::Advertisement,
    relay::Meter,
    terms::*,
    transport::*,
};
use anyhow::{bail, ensure, Context, Result};
use chia_bls::{PublicKey, SecretKey};
use coin_protocol::Bytes32;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{self, ErrorKind};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const REFRESH: Duration = Duration::from_secs(20);
const MAX_REQUEST_BYTES: usize = 8 << 10;
const MAX_REPLY_BYTES: usize = 4 << 10;
const MAX_OFFERS: usize = MAX_CONNECTIONS / 2;
pub const MAX_PEERS: usize = 8;
pub const LIMITED: &str = "This pool is only making introductions. Choose another pool. For an open order, contact the seller for an updated link and resume without paying again.";

#[derive(Serialize, Deserialize)]
enum Request {
    Introduce(Network),
    Meet(Network, Bytes32),
    List(Option<Bytes32>),
    Register(Box<Signed<(Bytes32, Advertisement)>>),
    Connect(Option<Bytes32>, PublicKey),
}

#[derive(Serialize, Deserialize)]
enum Reply {
    Pools(
        Network,
        bool,
        #[serde(deserialize_with = "bounded_list::<_, _, MAX_PEERS>")] Vec<Endpoint>,
    ),
    Partner(std::net::SocketAddr),
    Limited,
    Offers(
        #[serde(deserialize_with = "bounded_list::<_, _, MAX_OFFERS>")] Vec<Advertisement>,
        u64,
    ),
    Connect,
    Retry,
    Busy,
}

type Connection = (Server, Arc<Slot>);

struct Waiting {
    listing: Advertisement,
    challenge: Bytes32,
    channel: mpsc::SyncSender<Connection>,
}

#[derive(Default)]
struct Book {
    offers: Mutex<HashMap<PublicKey, Waiting>>,
    meetings: Meetings,
}

// After registration the provider sends nothing until it receives a match.
// Detect hangups during that wait so a paused worker disappears promptly
// and can register again without waiting for the refresh interval.
fn wait_for_buyer(
    socket: &TcpStream,
    rx: &mpsc::Receiver<Connection>,
) -> io::Result<Option<Connection>> {
    let start = Instant::now();
    socket.set_nonblocking(true)?;
    let result = loop {
        match rx.recv_timeout(Duration::from_millis(250)) {
            Ok(buyer) => break Some(buyer),
            Err(mpsc::RecvTimeoutError::Disconnected) => break None,
            Err(_) if start.elapsed() >= REFRESH => break None,
            Err(_) => match socket.peek(&mut [0]) {
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => {}
                _ => break None,
            },
        }
    };
    socket.set_nonblocking(false)?;
    Ok(result)
}

fn relay(provider: Connection, buyer: Connection, meter: &Meter) -> Result<()> {
    // Both sides receive the upgrade before we wait for either peer.
    let (mut a, p) = provider;
    let (mut b, q) = buyer;
    p.allow(CONTROL_TIMEOUT);
    q.allow(CONTROL_TIMEOUT);
    send(&mut a, &Reply::Connect)?;
    send(&mut b, &Reply::Connect)?;
    let mut a = detach_server(a)?;
    let mut b = detach_server(b)?;
    for socket in [&a, &b] {
        socket.set_read_timeout(None)?;
        socket.set_write_timeout(Some(Duration::from_secs(60)))?;
    }
    let mut ar = a.try_clone()?;
    let mut bw = b.try_clone()?;
    let account = meter.clone();
    let pair = Arc::new(Pair(p, q));
    pair.progress();
    let upload = pair.clone();
    let outbound = thread::Builder::new().spawn(move || {
        let result = account.forward(&mut ar, &mut bw, &upload);
        let _ = bw.shutdown(if result.is_err() {
            Shutdown::Both
        } else {
            Shutdown::Write
        });
        result
    })?;
    let inbound = meter.forward(&mut b, &mut a, &pair);
    let _ = a.shutdown(if inbound.is_err() {
        Shutdown::Both
    } else {
        Shutdown::Write
    });
    outbound
        .join()
        .map_err(|_| anyhow::anyhow!("Pool relay stopped"))??;
    inbound?;
    Ok(())
}

fn handle(
    tls: &Listener,
    stream: TcpStream,
    slot: Arc<Slot>,
    network: Network,
    book: &Book,
    peers: &[Endpoint],
    meter: &Meter,
) -> Result<()> {
    let mut peer = tls.accept(stream)?;
    let challenge = random()?;
    send(&mut peer, &challenge)?;
    match recv_limit(&mut peer, MAX_REQUEST_BYTES)? {
        Request::Introduce(net) => {
            ensure!(
                tls.public() && net == network,
                "Choose a public pool on this network"
            );
            send(
                &mut peer,
                &Reply::Pools(network, meter.remaining() != 0, peers.to_vec()),
            )
        }
        _ if meter.remaining() == 0 => send(&mut peer, &Reply::Limited),
        Request::Meet(net, tag) => {
            ensure!(net == network, "Use the same network");
            let addr = book.meetings.partner(tag, peer.sock.peer_addr()?)?;
            send(&mut peer, &Reply::Partner(addr))
        }
        Request::List(room) => {
            let listings = book
                .offers
                .lock()
                .unwrap()
                .values()
                .filter(|w| w.listing.room() == room && w.listing.available())
                .map(|w| w.listing.clone())
                .collect();
            send(&mut peer, &Reply::Offers(listings, meter.remaining()))
        }
        Request::Connect(room, provider) => {
            let line = {
                let mut registry = book.offers.lock().unwrap();
                if registry
                    .get(&provider)
                    .is_some_and(|w| w.listing.room() == room)
                {
                    registry.remove(&provider)
                } else {
                    None
                }
            };
            if let Some(waiting) = line {
                match waiting.channel.send((peer, slot.clone())) {
                    Ok(()) => return Ok(()),
                    Err(err) => (peer, _) = err.0,
                }
            }
            send(&mut peer, &Reply::Retry)
        }
        Request::Register(auth) => {
            let key = auth.body.1.provider();
            ensure!(auth.body.0 == challenge, "Stale registration");
            auth.check("pool", &key)?;
            let listing = auth.body.1;
            listing.check(network, tls.pin(), tls.public())?;
            // A successful handoff must mean the worker is still waiting.
            let (tx, rx) = mpsc::sync_channel(0);
            let busy = {
                let mut registry = book.offers.lock().unwrap();
                if registry.len() >= MAX_OFFERS || registry.contains_key(&key) {
                    true
                } else {
                    registry.insert(
                        key,
                        Waiting {
                            listing,
                            challenge,
                            channel: tx,
                        },
                    );
                    false
                }
            };
            if busy {
                return send(&mut peer, &Reply::Busy);
            }
            slot.allow(REFRESH + CONTROL_TIMEOUT);
            let buyer = wait_for_buyer(&peer.sock, &rx);
            drop(rx);
            match buyer {
                Ok(Some(buyer)) => relay((peer, slot), buyer, meter),
                other => {
                    // A matching connection may have removed this slot just as
                    // the wait expired. Never remove a later registration.
                    let mut registry = book.offers.lock().unwrap();
                    if registry.get(&key).is_some_and(|w| w.challenge == challenge) {
                        registry.remove(&key);
                    }
                    drop(registry);
                    other?;
                    send(&mut peer, &Reply::Retry)
                }
            }
        }
    }
}

pub fn serve(
    listener: TcpListener,
    tls: Listener,
    network: Network,
    peers: Vec<Endpoint>,
    meter: Meter,
    stop: impl Fn() -> bool,
) -> Result<()> {
    ensure!(
        peers.len() <= MAX_PEERS
            && (tls.public() || peers.is_empty())
            && peers
                .iter()
                .all(|p| directory::public_endpoint(*p, network)),
        "Only public pools may introduce other public pools"
    );
    let peers = Arc::new(peers);
    listener.set_nonblocking(true)?;
    let book = Arc::new(Book::default());
    let mut active = Vec::<thread::JoinHandle<()>>::new();
    let mut gate = Admission::default();
    let result = loop {
        if stop() {
            break Ok(());
        }
        gate.sweep(false);
        active.retain(|task| !task.is_finished());
        match listener.accept() {
            Ok((stream, address)) if active.len() < MAX_CONNECTIONS => {
                let Ok(Some(slot)) = gate.accept(&stream, address.ip()) else {
                    thread::sleep(Duration::from_millis(2));
                    continue;
                };
                let book = book.clone();
                let tls = tls.clone();
                let peers = peers.clone();
                let meter = meter.clone();
                if let Ok(task) = thread::Builder::new().spawn(move || {
                    // An interrupted pair will present its last saved receipt
                    // on reconnect. Do not log links, orders or peer addresses.
                    let _ = handle(&tls, stream, slot, network, &book, &peers, &meter);
                }) {
                    active.push(task);
                }
            }
            Ok(_) => thread::sleep(Duration::from_millis(2)),
            Err(e) if e.kind() == ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(20)),
            Err(e)
                if matches!(
                    e.kind(),
                    ErrorKind::Interrupted
                        | ErrorKind::ConnectionAborted
                        | ErrorKind::ConnectionReset
                ) =>
            {
                continue
            }
            Err(e) => break Err(e.into()),
        }
    };
    drop(listener);
    gate.sweep(true);
    for task in active {
        let _ = task.join();
    }
    result
}

// The remote list is advisory. Never dial recommendations as part of
// opening a link, and never accept a password, room or private route.
pub fn introduce(link: Link, network: Network) -> Result<(bool, Vec<Endpoint>)> {
    ensure!(link.is_public_pool(), "Choose a public pool");
    let mut peer = link.connect_with_timeout(Duration::from_secs(2))?;
    let _: Bytes32 = recv_limit(&mut peer, 128)?;
    send(&mut peer, &Request::Introduce(network))?;
    let Reply::Pools(net, available, peers) = recv_limit(&mut peer, MAX_REPLY_BYTES)? else {
        bail!("This pool does not exchange public listings")
    };
    ensure!(network == net, "Invalid public pool listing");
    Ok((
        available,
        peers
            .into_iter()
            .filter(|p| directory::public_endpoint(*p, network) && p.pin != link.endpoint.pin)
            .collect(),
    ))
}

pub fn meet(link: Link, network: Network, tag: Bytes32) -> Result<(Client, std::net::SocketAddr)> {
    ensure!(
        link.role != Role::Provider,
        "A direct link does not need a relay"
    );
    let mut peer = link.connect_with_timeout(Duration::from_secs(4))?;
    let _: Bytes32 = recv_limit(&mut peer, 128)?;
    send(&mut peer, &Request::Meet(network, tag))?;
    let Reply::Partner(addr) = recv_limit(&mut peer, MAX_REPLY_BYTES)? else {
        bail!("No direct connection available")
    };
    Ok((peer, addr))
}

fn connection(link: Link) -> Result<(Client, Bytes32)> {
    ensure!(
        link.role != Role::Provider,
        "Use the pool link for this operation"
    );
    let mut peer = link.connect()?;
    let challenge = recv_limit(&mut peer, 128)?;
    Ok((peer, challenge))
}

pub fn offers(link: Link, network: Network) -> Result<(Vec<Signed<Offer>>, u64)> {
    let (mut peer, _) = connection(link)?;
    send(&mut peer, &Request::List(link.room_id()?))?;
    let (listings, left) = match recv(&mut peer)? {
        Reply::Offers(listings, left) => (listings, left),
        Reply::Limited => bail!(LIMITED),
        _ => bail!("The pool could not list offers"),
    };
    Ok((
        listings
            .into_iter()
            .filter_map(|item| item.open(link, network).ok())
            .collect(),
        left,
    ))
}

fn register(link: Link, listing: Signed<Offer>, key: &SecretKey) -> Result<Client> {
    let listing = Advertisement::new(link, listing)?;
    let (mut peer, challenge) = connection(link)?;
    send_limit(
        &mut peer,
        &Request::Register(Box::new(Signed::new("pool", (challenge, listing), key)?)),
        MAX_REQUEST_BYTES,
    )?;
    Ok(peer)
}

pub fn wait(
    link: Link,
    listing: Signed<Offer>,
    key: &SecretKey,
    stop: impl Fn() -> bool,
) -> Result<Option<TcpStream>> {
    wait_for_match(register(link, listing, key)?, stop)
}

fn wait_for_match(mut peer: Client, stop: impl Fn() -> bool) -> Result<Option<TcpStream>> {
    let reply = recv_limit(
        &mut Incoming::new(&mut peer, REFRESH + CONTROL_TIMEOUT, stop)?,
        MAX_REPLY_BYTES,
    )?;
    match reply {
        Reply::Connect => Ok(Some(detach_client(peer)?)),
        Reply::Retry => Ok(None),
        Reply::Limited => bail!(LIMITED),
        Reply::Busy => {
            bail!("The pool is full or this provider is already registered. Retry shortly.")
        }
        _ => bail!("Unexpected reply from pool"),
    }
}

pub fn contact(link: Link, provider: PublicKey, pin: Bytes32) -> Result<Client> {
    if link.role == Role::Provider {
        ensure!(link.endpoint.pin == pin, "Provider identity changed");
        return link.connect();
    }
    let start = Instant::now();
    loop {
        if let Some(peer) = try_contact(link, provider, pin, CONTROL_TIMEOUT)? {
            return Ok(peer);
        }
        ensure!(
            start.elapsed() < Duration::from_secs(6),
            "Provider is busy or offline. Resume this order when they reconnect."
        );
        thread::sleep(Duration::from_millis(250));
    }
}

// A provider that is busy on a reserved order has no public price listing.
// Ask for the original public key without transmitting any order details.
pub fn try_contact(
    link: Link,
    provider: PublicKey,
    pin: Bytes32,
    timeout: Duration,
) -> Result<Option<Client>> {
    ensure!(link.role != Role::Provider, "Choose a pool or room");
    let mut peer = link.connect_with_timeout(timeout)?;
    let _: Bytes32 = recv_limit(&mut peer, 128)?;
    send(&mut peer, &Request::Connect(link.room_id()?, provider))?;
    match recv_limit(&mut peer, MAX_REPLY_BYTES)? {
        Reply::Connect => Ok(Some(secure(
            detach_client(peer)?,
            pin,
            link.room_access()?,
        )?)),
        Reply::Limited => bail!(LIMITED),
        Reply::Retry => Ok(None),
        _ => bail!("The pool could not connect this provider"),
    }
}

// Exercise the regular provider and buyer paths without a special echo
// service on the pool. This identity lives only for this test. A busy
// registration can be reached by key but never appears in an offer list.
pub fn check(link: Link, network: Network, cancelled: crate::desktop::Cancelled) -> Result<()> {
    use super::store::Identity;
    use std::io::{Read, Write};
    use std::sync::atomic::{AtomicBool, Ordering};
    ensure!(
        link.role != Role::Provider,
        "Choose a pool or room. Use market offers to check a direct provider."
    );
    let start = Instant::now();
    let (_, left) = offers(link, network)?;
    println!("Pool reachable · invitation accepted");
    ensure!(
        left >= 128 << 10,
        "The relay needs at least 128 KiB of its monthly allowance left for this check."
    );
    let identity = Identity::new()?;
    let key = identity.key();
    let tls = Listener::provider(&identity, Some(link))?;
    let pin = tls.pin();
    let provider = key.public_key();
    let offer = Offer {
        network,
        plot_format: PLOT_FORMAT.into(),
        provider,
        pool: link.pool_id()?,
        endpoint: Endpoint {
            addr: link.endpoint.addr,
            pin,
        },
        payout: random()?,
        asset: Asset::Xch,
        price: 1,
        strength: 2,
        capacity: 1,
        max_group: 1,
        accepts_wallet: false,
        available: false,
        expires: now() + OFFER_LIFETIME,
    };
    let registered = register(link, Signed::new("offer", offer, &key)?, &key)?;
    let mut data = vec![0u8; 64 << 10];
    getrandom::fill(&mut data).context("Could not prepare test data")?;
    let expected = digest(&data);
    let done = AtomicBool::new(false);
    thread::scope(|scope| -> Result<()> {
        let stop = &done;
        let worker = scope.spawn(move || -> Result<()> {
            let stream =
                wait_for_match(registered, || cancelled() || stop.load(Ordering::Relaxed))?
                    .context("The test provider did not receive a connection")?;
            let mut peer = tls.accept(stream)?;
            peer.write_all(&data)?;
            peer.flush()?;
            ensure!(
                recv::<Bytes32>(&mut peer)? == expected,
                "Relay reply did not match"
            );
            Ok(())
        });
        let result = (|| -> Result<()> {
            let mut peer = contact(link, provider, pin)?;
            let mut received = vec![0u8; 64 << 10];
            Incoming::new(&mut peer, CONTROL_TIMEOUT, || cancelled())?.read_exact(&mut received)?;
            ensure!(
                digest(&received) == expected,
                "Relayed test data did not match"
            );
            send(&mut peer, &expected)
        })();
        done.store(true, Ordering::Relaxed);
        let sent = worker
            .join()
            .map_err(|_| anyhow::anyhow!("Test provider stopped"))?;
        result.context("Could not complete the encrypted transfer through this pool")?;
        sent
    })?;
    println!(
        "Relay passed · 64 KiB verified and acknowledged in {:.2} s · no order placed",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::store::Identity;
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn outbound_workers_reach_outbound_buyers() -> Result<()> {
        exercise(false)
    }

    #[test]
    fn invited_buyers_share_a_public_relay_without_listing_publicly() -> Result<()> {
        exercise(true)
    }

    #[test]
    fn a_full_book_fits_in_one_frame_and_more_is_rejected() -> Result<()> {
        let (_, _, key) = sample_order(Payment::Escrow);
        let advert = Advertisement::Room {
            id: random()?,
            provider: Box::new(key.public_key()),
            available: true,
            nonce: [255; 12],
            ciphertext: "f".repeat(3072),
        };
        let registration = Request::Register(Box::new(Signed::new(
            "pool",
            (random()?, advert.clone()),
            &key,
        )?));
        let mut wire = Vec::new();
        send_limit(&mut wire, &registration, MAX_REQUEST_BYTES)?;
        let _: Request = recv_limit(&mut wire.as_slice(), MAX_REQUEST_BYTES)?;
        for count in [MAX_OFFERS, MAX_OFFERS + 1] {
            wire.clear();
            send(
                &mut wire,
                &Reply::Offers(vec![advert.clone(); count], u64::MAX),
            )?;
            assert_eq!(
                recv::<Reply>(&mut wire.as_slice()).is_ok(),
                count == MAX_OFFERS
            );
        }
        Ok(())
    }

    fn exercise(room: bool) -> Result<()> {
        let socket = TcpListener::bind("127.0.0.1:0")?;
        let tls = Listener::new(&Identity::new()?, !room)?;
        let relay = tls.link(socket.local_addr()?, Role::Pool)?;
        let board = if room { relay.new_room()? } else { relay };
        assert!(board.to_string().parse::<Link>()? == board);
        let stop = Arc::new(AtomicBool::new(false));
        let finish = stop.clone();
        let pool = thread::spawn(move || {
            serve(
                socket,
                tls,
                Network::Simulator,
                vec![],
                Meter::default(),
                || finish.load(Ordering::Relaxed),
            )
        });
        extern "C" fn running() -> bool {
            false
        }
        check(board, Network::Simulator, running)?;
        assert!(offers(board, Network::Simulator)?.0.is_empty());
        let provider = Listener::provider(&Identity::new()?, Some(board))?;
        let pin = provider.pin();
        let (order, _, key) = sample_order(Payment::Escrow);
        let pk = key.public_key();
        let offer = Offer {
            pool: board.pool_id()?,
            endpoint: Endpoint {
                // The provider connected to a different address for the
                // same relay. A buyer must keep using the selected route.
                addr: "192.0.2.18:18460".parse()?,
                pin,
            },
            expires: now() + 300,
            ..order.offer().clone()
        };
        let listing = Signed::new("offer", offer, &key)?;
        if room {
            let advert = Advertisement::new(board, listing.clone())?;
            let body = serde_json::to_string(&advert)?;
            assert!(!body.contains(&listing.body.payout.to_string()));
            assert!(!body.contains(&board.token.unwrap().to_string()));
            assert!(advert.clone().open(relay, Network::Simulator).is_err());
            assert!(advert
                .clone()
                .open(relay.new_room()?, Network::Simulator)
                .is_err());
            let mut changed = advert.clone();
            if let Advertisement::Room { ref mut nonce, .. } = changed {
                nonce[0] ^= 1;
            }
            assert!(changed.open(board, Network::Simulator).is_err());
            assert!(advert.open(board, Network::Simulator).is_ok());
        }
        let secret = random()?;
        let worker = thread::spawn(move || -> Result<()> {
            let stream = wait(board, listing, &key, || false)?.context("Missed relay")?;
            let mut peer = provider.accept(stream)?;
            super::super::direct::deliver(&mut peer, board, Network::Simulator, secret, &provider)?;
            let payload: Bytes32 = recv(&mut peer)?;
            send(&mut peer, &digest(payload))
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        while offers(board, Network::Simulator)?.0.is_empty() {
            ensure!(Instant::now() < deadline, "Listing never appeared");
            thread::sleep(Duration::from_millis(10));
        }
        if room {
            assert!(offers(relay, Network::Simulator)?.0.is_empty());
            assert!(offers(relay.new_room()?, Network::Simulator)?.0.is_empty());
            let (mut peer, _) = connection(relay)?;
            send(&mut peer, &Request::Connect(None, pk))?;
            assert!(matches!(recv(&mut peer)?, Reply::Retry));
        }
        let mut client = contact(board, pk, pin)?;
        // A different certificate at the observed address must never
        // replace the original provider. Its relay must remain usable.
        assert!(!super::super::direct::receive(
            &mut client,
            board,
            Network::Simulator,
            secret,
            random()?
        )?);
        let payload = random()?;
        send(&mut client, &payload)?;
        assert_eq!(recv::<Bytes32>(&mut client)?, digest(payload));
        drop(client);
        worker.join().unwrap()?;
        stop.store(true, Ordering::Relaxed);
        pool.join().unwrap()?;
        Ok(())
    }
}
