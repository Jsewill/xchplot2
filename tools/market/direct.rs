//! Optional simultaneous TCP open for a funded delivery. No listener,
//! router configuration, or addresses in public offers. The original
//! end-to-end channel stays open until both peers authenticate the new one.
use super::{directory, pool, terms::*, transport::*};
use anyhow::{ensure, Context, Result};
use coin_protocol::Bytes32;
use socket2::{Domain, Protocol, SockRef, Socket, Type};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr, TcpStream};
use std::sync::{mpsc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const MEET: Duration = Duration::from_secs(3);
const OPEN: Duration = Duration::from_millis(900);

struct Waiting {
    address: SocketAddr,
    partner: mpsc::SyncSender<SocketAddr>,
    expires: Instant,
}

#[derive(Default)]
pub struct Meetings(Mutex<HashMap<Bytes32, Waiting>>);

impl Meetings {
    // No address supplied by either participant is ever forwarded. Both
    // must present the same single-use tag on outbound TLS connections.
    pub fn partner(&self, tag: Bytes32, address: SocketAddr) -> Result<SocketAddr> {
        let mut waiting = self
            .0
            .lock()
            .map_err(|_| anyhow::anyhow!("Pool is stopping"))?;
        let now = Instant::now();
        waiting.retain(|_, p| p.expires > now);
        if let Some(first) = waiting.remove(&tag) {
            first.partner.send(address).context("Peer left")?;
            return Ok(first.address);
        }
        ensure!(waiting.len() < 32, "Direct connections busy");
        let (tx, rx) = mpsc::sync_channel(1);
        waiting.insert(
            tag,
            Waiting {
                address,
                partner: tx,
                expires: now + MEET,
            },
        );
        drop(waiting);
        Ok(rx.recv_timeout(MEET)?)
    }
}

fn allowed(network: Network, pool: SocketAddr, address: SocketAddr) -> bool {
    if address.port() < 1024 || pool == address || address.is_ipv4() != pool.is_ipv4() {
        return false;
    }
    if network == Network::Simulator {
        return pool.ip().is_loopback() && address.ip().is_loopback();
    }
    match (pool.ip(), address.ip()) {
        (IpAddr::V4(l), IpAddr::V4(r)) if l.is_private() => {
            r.is_private() && l.octets()[0] == r.octets()[0]
        }
        (IpAddr::V6(l), IpAddr::V6(r)) if l.is_unique_local() => r.is_unique_local(),
        _ => directory::public_address(address),
    }
}

fn open(link: Link, network: Network, secret: Bytes32) -> Result<TcpStream> {
    let (meeting, address) = pool::meet(link, network, digest(secret))?;
    ensure!(
        allowed(network, link.endpoint.addr, address),
        "No compatible direct route"
    );
    let local = meeting.sock.local_addr()?;
    ensure!(local != address, "Peer address is local");
    // Reuse only the temporary outbound mapping, never the server port.
    // Some systems and NATs don't support this. Keep the relay in that case.
    SockRef::from(&meeting.sock).set_reuse_address(true)?;
    let start = Instant::now();
    for delay in [0, 5, 15, 35, 70, 120] {
        thread::sleep(Duration::from_millis(delay));
        let Some(left) = OPEN.checked_sub(start.elapsed()) else {
            break;
        };
        let socket = Socket::new(
            Domain::for_address(local),
            Type::STREAM,
            Some(Protocol::TCP),
        )?;
        socket.set_reuse_address(true)?;
        socket.bind(&local.into())?;
        match socket.connect_timeout(&address.into(), left) {
            Ok(()) => {
                socket.set_tcp_nodelay(true)?;
                socket.set_read_timeout(Some(MEET))?;
                socket.set_write_timeout(Some(MEET))?;
                return Ok(socket.into());
            }
            Err(e) if e.kind() == std::io::ErrorKind::ConnectionRefused => continue,
            Err(e) => return Err(e.into()),
        }
    }
    anyhow::bail!("The networks could not establish a direct connection")
}

fn agree(channel: &mut (impl Read + Write), ready: bool) -> Result<bool> {
    send(channel, &ready)?;
    let peer: bool = recv_limit(channel, 8)?;
    Ok(ready && peer)
}

fn upgrade<T: Read + Write>(
    channel: &mut T,
    link: Link,
    network: Network,
    secret: Bytes32,
    tls: impl FnOnce(TcpStream) -> Result<T>,
) -> Result<bool> {
    let route = open(link, network, secret);
    if agree(channel, route.is_ok())? {
        let secure = tls(route?);
        if agree(channel, secure.is_ok())? {
            *channel = secure?;
            println!("Transfer · direct encrypted connection");
            return Ok(true);
        }
    }
    println!("Transfer · direct route unavailable. Continuing over the encrypted relay.");
    Ok(false)
}

pub fn receive(
    channel: &mut Client,
    link: Link,
    network: Network,
    secret: Bytes32,
    pin: Bytes32,
) -> Result<bool> {
    upgrade(channel, link, network, secret, |stream| {
        let session = handshake(stream, pin, Some(secret))?;
        normal(&session.sock)?;
        Ok(session)
    })
}

pub fn deliver(
    channel: &mut Server,
    link: Link,
    network: Network,
    secret: Bytes32,
    tls: &Listener,
) -> Result<()> {
    upgrade(channel, link, network, secret, |stream| {
        let session = tls.accept_invited(stream, Some(secret))?;
        normal(&session.sock)?;
        Ok(session)
    })?;
    Ok(())
}

fn normal(stream: &TcpStream) -> Result<()> {
    stream.set_read_timeout(Some(CONTROL_TIMEOUT))?;
    stream.set_write_timeout(Some(CONTROL_TIMEOUT))?;
    Ok(())
}

#[cfg(test)]
#[test]
fn direct_routes_stay_within_the_selected_network() -> Result<()> {
    let public = "8.8.8.8:18460".parse()?;
    let local = "127.0.0.1:18460".parse()?;
    let private = "10.1.1.1:18460".parse()?;
    for address in [
        "127.0.0.1:9999",
        "169.254.2.3:8443",
        "10.1.1.5:3456",
        "192.0.2.5:18460",
        "8.8.8.8:18460",
        "8.8.4.4:443",
        "[::ffff:10.1.1.5]:9000",
    ] {
        assert!(!allowed(Network::Testnet11, public, address.parse()?));
    }
    assert!(allowed(Network::Testnet11, public, "8.8.4.4:5353".parse()?));
    assert!(allowed(
        Network::Testnet11,
        private,
        "10.1.1.2:25252".parse()?
    ));
    assert!(!allowed(
        Network::Testnet11,
        private,
        "192.168.0.1:25252".parse()?
    ));
    assert!(allowed(
        Network::Simulator,
        local,
        "127.0.0.1:25252".parse()?
    ));
    assert!(!allowed(Network::Simulator, local, public));
    Ok(())
}
