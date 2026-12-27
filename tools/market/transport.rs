//! Each invitation pins the TLS certificate of one listener. A pooled
//! connection uses a second, end-to-end handshake with the advertised
//! provider after the directory has paired the two outbound TCP streams.
use super::{
    store::{Identity, SERVER_NAME},
    terms::*,
};
use anyhow::{bail, ensure, Context, Result};
use coin_protocol::Bytes32;
use rustls::{
    pki_types::{CertificateDer, PrivatePkcs8KeyDer, ServerName},
    ClientConfig, ClientConnection, RootCertStore, ServerConfig, ServerConnection, StreamOwned,
};
use serde::{
    de::{DeserializeOwned, Error, IgnoredAny, SeqAccess, Visitor},
    Deserialize, Deserializer, Serialize,
};
use std::fmt;
use std::io::{self, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpStream};
use std::str::FromStr;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub type Client = StreamOwned<ClientConnection, TcpStream>;
pub type Server = StreamOwned<ServerConnection, TcpStream>;
pub const CONTROL_TIMEOUT: Duration = Duration::from_secs(15);
const POLL: Duration = Duration::from_millis(200);
const MAX_FRAME: usize = 256 << 10;
const TLS_BUFFER: usize = 64 << 10;
const PROTOCOL: &str = "xchplot2-paid/1";

#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Role {
    Pool,
    Room,
    Provider,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Link {
    pub role: Role,
    pub endpoint: Endpoint,
    pub token: Option<Bytes32>,
}

impl fmt::Display for Link {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self.role {
            Role::Pool => "pool",
            Role::Room => "room",
            Role::Provider => "earn",
        };
        write!(
            f,
            "xchplot2://{name}/{}/{}",
            self.endpoint.addr, self.endpoint.pin
        )?;
        if let Some(token) = self.token {
            write!(f, "#{token}")?
        }
        Ok(())
    }
}

pub fn check_addr(addr: SocketAddr) -> Result<()> {
    ensure!(
        addr.port() != 0
            && !addr.ip().is_unspecified()
            && !addr.ip().is_multicast()
            && !matches!(addr,SocketAddr::V6(a) if a.scope_id()!=0),
        "Share a reachable IP address and port, for example 192.168.1.20:18460"
    );
    Ok(())
}

impl FromStr for Link {
    type Err = anyhow::Error;
    fn from_str(text: &str) -> Result<Self> {
        let invalid = "Paste the complete xchplot2:// link from the pool or provider";
        let (head, token) = match text.split_once('#') {
            Some((head, token)) => (head, Some(parse_id(token).context(invalid)?)),
            None => (text, None),
        };
        let (name, rest) = head
            .strip_prefix("xchplot2://")
            .and_then(|s| s.split_once('/'))
            .context(invalid)?;
        let role = match name {
            "pool" => Role::Pool,
            "room" if token.is_some() => Role::Room,
            "earn" if token.is_some() => Role::Provider,
            _ => bail!(invalid),
        };
        let (addr, pin) = rest.split_once('/').context(invalid)?;
        let addr = addr.parse().context(invalid)?;
        check_addr(addr)?;
        Ok(Self {
            role,
            endpoint: Endpoint {
                addr,
                pin: parse_id(pin).context(invalid)?,
            },
            token,
        })
    }
}

pub fn send<T: Serialize>(io: &mut impl Write, body: &T) -> Result<()> {
    send_limit(io, body, MAX_FRAME)
}

pub fn send_limit<T: Serialize>(io: &mut impl Write, body: &T, max: usize) -> Result<()> {
    let bytes = serde_json::to_vec(body)?;
    ensure!(bytes.len() <= max, "Market message is too large");
    write_bytes(io, &bytes)
}

fn write_bytes(io: &mut impl Write, bytes: &[u8]) -> Result<()> {
    ensure!(bytes.len() <= MAX_FRAME, "Market message is too large");
    io.write_all(&(bytes.len() as u32).to_be_bytes())?;
    io.write_all(bytes)?;
    io.flush()?;
    Ok(())
}

fn read_bytes(io: &mut impl Read, max: usize) -> Result<Vec<u8>> {
    let mut size = [0; 4];
    io.read_exact(&mut size)?;
    let len = u32::from_be_bytes(size) as usize;
    ensure!(len > 0 && len <= max, "Invalid market message length");
    let mut bytes = vec![0; len];
    io.read_exact(&mut bytes)?;
    Ok(bytes)
}

pub fn recv<T: DeserializeOwned>(io: &mut impl Read) -> Result<T> {
    recv_limit(io, MAX_FRAME)
}

pub fn recv_limit<T: DeserializeOwned>(io: &mut impl Read, max: usize) -> Result<T> {
    let bytes = read_bytes(io, max.min(MAX_FRAME))?;
    // A decoder's error can echo an arbitrary string supplied by the peer.
    serde_json::from_slice(&bytes).map_err(|_| {
        anyhow::anyhow!(
            "Unexpected market message. Check that both machines use a compatible xchplot2."
        )
    })
}

// Enforce item counts while decoding, before serde can grow a collection
// of large Rust values from an otherwise small control message.
pub fn bounded_list<'de, D, T, const MAX: usize>(decoder: D) -> Result<Vec<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    struct Items<T, const MAX: usize>(std::marker::PhantomData<T>);
    impl<'de, T: Deserialize<'de>, const MAX: usize> Visitor<'de> for Items<T, MAX> {
        type Value = Vec<T>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "at most {MAX} entries")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            if let Some(n) = seq.size_hint().filter(|n| *n > MAX) {
                return Err(A::Error::invalid_length(n, &self));
            }
            let mut items = Vec::new();
            while items.len() < MAX {
                let Some(item) = seq.next_element()? else {
                    return Ok(items);
                };
                items.push(item);
            }
            if seq.next_element::<IgnoredAny>()?.is_some() {
                return Err(A::Error::invalid_length(MAX + 1, &self));
            }
            Ok(items)
        }
    }
    decoder.deserialize_seq(Items::<T, MAX>(std::marker::PhantomData))
}

// Wait for a plot, an acknowledgment or a pool match without blocking a
// terminal interrupt for the entire network timeout. Retry individual reads
// so a partial frame is never parsed a second time after a short timeout.
pub struct Incoming<'a, F> {
    peer: &'a mut Client,
    stop: F,
    idle: Duration,
}

impl<'a, F: Fn() -> bool> Incoming<'a, F> {
    pub fn new(peer: &'a mut Client, idle: Duration, stop: F) -> Result<Self> {
        peer.sock.set_read_timeout(Some(POLL))?;
        Ok(Self { peer, idle, stop })
    }

    // Only a signed file body has a seekable offset. Never retry a partial
    // control frame or treat a new provider's stream as a continuation.
    pub fn download<R>(self, reconnect: R) -> impl Read + 'a
    where
        R: Fn(u64) -> Result<Client> + 'a,
        F: 'a,
    {
        Download {
            input: self,
            reconnect,
            offset: 0,
            retries: 0,
        }
    }
}

impl<F> Drop for Incoming<'_, F> {
    fn drop(&mut self) {
        let _ = self.peer.sock.set_read_timeout(Some(CONTROL_TIMEOUT));
    }
}

impl<F: Fn() -> bool> Read for Incoming<'_, F> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let start = Instant::now();
        loop {
            if (self.stop)() {
                return Err(io::Error::new(
                    io::ErrorKind::ConnectionAborted,
                    "Wait cancelled or delivery deadline reached",
                ));
            }
            match self.peer.read(buf) {
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                    ) =>
                {
                    if start.elapsed() >= self.idle {
                        return Err(io::Error::new(io::ErrorKind::TimedOut, "The other computer stopped responding. Check the connection and retry."));
                    }
                }
                result => return result,
            }
        }
    }
}

struct Download<'a, F, R> {
    input: Incoming<'a, F>,
    reconnect: R,
    offset: u64,
    retries: u32,
}

fn disconnected(error: &io::Error) -> bool {
    use io::ErrorKind::*;
    matches!(
        error.kind(),
        ConnectionReset
            | ConnectionRefused
            | ConnectionAborted
            | BrokenPipe
            | UnexpectedEof
            | TimedOut
            | NotConnected
            | HostUnreachable
            | NetworkUnreachable
    )
}

impl<F: Fn() -> bool, R: Fn(u64) -> Result<Client>> Read for Download<'_, F, R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        loop {
            match self.input.read(buf) {
                Ok(0) if !buf.is_empty() => {}
                Err(e) if disconnected(&e) && !(self.input.stop)() => {}
                Ok(n) => {
                    self.offset += n as u64;
                    return Ok(n);
                }
                Err(e) => return Err(e),
            }
            let _ = self.input.peer.sock.shutdown(Shutdown::Both);
            loop {
                if self.retries == 3 {
                    return Err(io::Error::other("The transfer keeps disconnecting. Check the connection and resume the order."));
                }
                self.retries += 1;
                for _ in 0..(1 << self.retries) {
                    if (self.input.stop)() {
                        return Err(io::Error::other("Transfer stopped"));
                    }
                    std::thread::sleep(POLL);
                }
                match (self.reconnect)(self.offset) {
                    Ok(peer) => {
                        peer.sock.set_read_timeout(Some(POLL))?;
                        *self.input.peer = peer;
                        break;
                    }
                    Err(error) if error.downcast_ref::<io::Error>().is_some_and(disconnected) => {}
                    Err(error) => return Err(io::Error::other(error)),
                }
            }
        }
    }
}

fn setup(stream: &TcpStream) -> Result<()> {
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(CONTROL_TIMEOUT))?;
    stream.set_write_timeout(Some(CONTROL_TIMEOUT))?;
    Ok(())
}

// Bound negotiation on the buyer and seller as well as on the pool. A
// socket timeout alone restarts for each partial TLS record. Keep this
// wrapper off the bulk path, where a large file can take much longer.
struct Negotiation<'a> {
    stream: &'a mut TcpStream,
    deadline: Instant,
    read_timeout: Option<Duration>,
    write_timeout: Option<Duration>,
}

impl<'a> Negotiation<'a> {
    fn new(stream: &'a mut TcpStream) -> io::Result<Self> {
        let read_timeout = stream.read_timeout()?;
        let write_timeout = stream.write_timeout()?;
        let budget = read_timeout.unwrap_or(CONTROL_TIMEOUT).min(CONTROL_TIMEOUT);
        Ok(Self {
            stream,
            deadline: Instant::now() + budget,
            read_timeout,
            write_timeout,
        })
    }

    fn remaining(&self) -> io::Result<Duration> {
        self.deadline
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::TimedOut, "Market handshake took too long")
            })
    }

    fn finish(self) -> io::Result<()> {
        self.stream.set_read_timeout(self.read_timeout)?;
        self.stream.set_write_timeout(self.write_timeout)
    }
}

impl Read for Negotiation<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.stream.set_read_timeout(Some(self.remaining()?))?;
        self.stream.read(buf)
    }
}

impl Write for Negotiation<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.stream.set_write_timeout(Some(self.remaining()?))?;
        self.stream.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.stream.flush()
    }
}

pub fn provider_request<T: DeserializeOwned>(peer: &mut Server, max: usize) -> Result<T> {
    let mut wire = Negotiation::new(&mut peer.sock)?;
    let request = recv_limit(&mut rustls::Stream::new(&mut peer.conn, &mut wire), max)?;
    wire.finish()?;
    Ok(request)
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Hello {
    protocol: String,
    token: Option<Bytes32>,
}

#[derive(Clone)]
pub struct Listener {
    cert: Vec<u8>,
    config: Arc<ServerConfig>,
    token: Option<Bytes32>,
}

impl Listener {
    pub fn new(identity: &Identity, private: bool) -> Result<Self> {
        let cert = identity.cert.clone();
        let config = ServerConfig::builder_with_provider(Arc::new(
            rustls::crypto::aws_lc_rs::default_provider(),
        ))
        .with_protocol_versions(&[&rustls::version::TLS13])?
        .with_no_client_auth()
        .with_single_cert(
            vec![CertificateDer::from(cert.clone())],
            PrivatePkcs8KeyDer::from(identity.private_key.clone()).into(),
        )?;
        Ok(Self {
            cert,
            config: Arc::new(config),
            token: private.then_some(identity.token),
        })
    }

    pub fn pin(&self) -> Bytes32 {
        digest(&self.cert)
    }

    pub fn public(&self) -> bool {
        self.token.is_none()
    }

    pub fn provider(identity: &Identity, board: Option<Link>) -> Result<Self> {
        let mut tls = Self::new(identity, board.is_none())?;
        if let Some(link) = board {
            // Room admission happens inside the provider connection. A public
            // relay only knows the room identifier, never its invitation.
            tls.token = link.room_access()?;
        }
        Ok(tls)
    }

    pub fn link(&self, addr: SocketAddr, role: Role) -> Result<Link> {
        check_addr(addr)?;
        Ok(Link {
            role,
            endpoint: Endpoint {
                addr,
                pin: self.pin(),
            },
            token: self.token,
        })
    }

    pub fn accept(&self, stream: TcpStream) -> Result<Server> {
        // Winsock inherits the listener's nonblocking mode. Only accept is
        // polled. Negotiation and delivery use blocking I/O with deadlines.
        stream.set_nonblocking(false)?;
        setup(&stream)?;
        self.accept_invited(stream, self.token)
    }

    pub fn accept_invited(&self, mut stream: TcpStream, token: Option<Bytes32>) -> Result<Server> {
        // Only public certificate material precedes TLS. The invitation
        // authenticates its digest before the client sends any credentials.
        let mut wire = Negotiation::new(&mut stream)?;
        write_bytes(&mut wire, &self.cert)?;
        let mut connection = ServerConnection::new(self.config.clone())?;
        connection.set_buffer_limit(Some(TLS_BUFFER));
        let mut peer = rustls::Stream::new(&mut connection, &mut wire);
        let hello: Hello = recv_limit(&mut peer, 512)?;
        let accepted = hello.protocol == PROTOCOL && token.map(digest) == hello.token.map(digest);
        send(&mut peer, &accepted)?;
        ensure!(accepted, "Market invitation or protocol mismatch");
        wire.finish()?;
        Ok(Server::new(connection, stream))
    }
}

pub fn secure(stream: TcpStream, expected: Bytes32, token: Option<Bytes32>) -> Result<Client> {
    setup(&stream)?;
    handshake(stream, expected, token)
}

pub fn handshake(
    mut stream: TcpStream,
    expected: Bytes32,
    token: Option<Bytes32>,
) -> Result<Client> {
    let mut wire = Negotiation::new(&mut stream)?;
    let certificate = read_bytes(&mut wire, 4096)?;
    ensure!(digest(&certificate)==expected,
        "The computer's identity changed. Confirm a new link directly with its owner before continuing.");
    let mut roots = RootCertStore::empty();
    roots.add(CertificateDer::from(certificate))?;
    let config = ClientConfig::builder_with_provider(Arc::new(
        rustls::crypto::aws_lc_rs::default_provider(),
    ))
    .with_protocol_versions(&[&rustls::version::TLS13])?
    .with_root_certificates(roots)
    .with_no_client_auth();
    let mut connection =
        ClientConnection::new(Arc::new(config), ServerName::try_from(SERVER_NAME)?)?;
    connection.set_buffer_limit(Some(TLS_BUFFER));
    let mut peer = rustls::Stream::new(&mut connection, &mut wire);
    send(
        &mut peer,
        &Hello {
            protocol: PROTOCOL.into(),
            token,
        },
    )?;
    ensure!(
        recv_limit::<bool>(&mut peer, 8)?,
        "This invitation is no longer valid. Ask the host for a fresh link."
    );
    wire.finish()?;
    Ok(Client::new(connection, stream))
}

impl Link {
    pub fn check_network(self, network: Network) -> Result<()> {
        check_addr(self.endpoint.addr)?;
        ensure!(
            network != Network::Simulator || self.endpoint.addr.ip().is_loopback(),
            "Keep simulator tests on this computer"
        );
        ensure!(
            self.role == Role::Pool || self.token.is_some(),
            "Use the complete private invitation"
        );
        Ok(())
    }

    pub fn is_public_pool(self) -> bool {
        self.role == Role::Pool && self.token.is_none()
    }

    pub fn new_room(self) -> Result<Self> {
        ensure!(
            self.is_public_pool(),
            "Choose a public pool to host a private room"
        );
        Ok(Self {
            role: Role::Room,
            token: Some(random()?),
            ..self
        })
    }

    pub fn room_secret(self) -> Result<Option<Bytes32>> {
        if self.role != Role::Room {
            return Ok(None);
        }
        self.token
            .map(Some)
            .context("Missing room invitation. Ask the host to share its full link.")
    }

    fn room_code(self, purpose: &[u8]) -> Result<Option<Bytes32>> {
        Ok(self
            .room_secret()?
            .map(|secret| digest([purpose, self.endpoint.pin.as_ref(), secret.as_ref()].concat())))
    }

    pub fn room_id(self) -> Result<Option<Bytes32>> {
        self.room_code(b"xchplot2/room/id")
    }

    pub fn room_access(self) -> Result<Option<Bytes32>> {
        self.room_code(b"xchplot2/room/member")
    }

    pub fn pool_id(self) -> Result<Option<Bytes32>> {
        Ok(match self.role {
            Role::Provider => None,
            Role::Pool => Some(self.endpoint.pin),
            Role::Room => self.room_id()?,
        })
    }

    pub fn connect(self) -> Result<Client> {
        self.connect_with_timeout(CONTROL_TIMEOUT)
    }

    pub fn connect_with_timeout(self, timeout: Duration) -> Result<Client> {
        let stream =
            TcpStream::connect_timeout(&self.endpoint.addr, timeout.min(Duration::from_secs(6)))
                .with_context(|| {
                    format!(
                        "Cannot reach {}. Check that the host is running and its port is open.",
                        self.endpoint.addr
                    )
                })?;
        let token = if self.role == Role::Room {
            None
        } else {
            self.token
        };
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(timeout))?;
        stream.set_write_timeout(Some(timeout))?;
        handshake(stream, self.endpoint.pin, token)
    }
}

// Finish both TLS streams used to talk to the directory before forwarding
// bytes. A one-byte barrier prevents a TLS implementation from reading ahead
// into the new handshake. Neither endpoint sends plot data on the outer TLS.
pub fn detach_client(mut peer: Client) -> Result<TcpStream> {
    peer.conn.send_close_notify();
    peer.flush()?;
    ensure!(
        peer.read(&mut [0])? == 0,
        "Unexpected data after pool handshake"
    );
    let (_, mut stream) = peer.into_parts();
    stream.write_all(&[1])?;
    Ok(stream)
}

pub fn detach_server(mut peer: Server) -> Result<TcpStream> {
    ensure!(
        peer.read(&mut [0])? == 0,
        "Unexpected data after pool handshake"
    );
    peer.conn.send_close_notify();
    peer.flush()?;
    let (_, mut stream) = peer.into_parts();
    let mut ready = [0];
    stream.read_exact(&mut ready)?;
    ensure!(ready == [1], "Pool connection was interrupted");
    Ok(stream)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn negotiation_has_a_fixed_deadline_and_restores_bulk_timeouts() -> Result<()> {
        let server = TcpListener::bind("127.0.0.1:0")?;
        let mut socket = TcpStream::connect(server.local_addr()?)?;
        let (mut other, _) = server.accept()?;
        socket.set_read_timeout(Some(CONTROL_TIMEOUT))?;
        let initial = socket.read_timeout()?;
        let mut wire = Negotiation::new(&mut socket)?;
        other.write_all(b"ok")?;
        wire.read_exact(&mut [0])?;
        wire.deadline = Instant::now();
        assert_eq!(
            wire.read(&mut [0]).unwrap_err().kind(),
            io::ErrorKind::TimedOut
        );
        wire.finish()?;
        assert_eq!(socket.read_timeout()?, initial);
        let mut last = [0];
        socket.read_exact(&mut last)?;
        assert_eq!(last, [b'k']);
        Ok(())
    }

    #[test]
    fn idle_pool_waits_can_be_interrupted_between_frames() -> Result<()> {
        let tls = Listener::new(&Identity::new()?, true)?;
        let socket = TcpListener::bind("127.0.0.1:0")?;
        let link = tls.link(socket.local_addr()?, Role::Pool)?;
        let (tx, rx) = std::sync::mpsc::channel();
        let server = std::thread::spawn(move || -> Result<()> {
            let stream = socket.accept()?.0;
            // Reproduce the Windows listener mode on every platform.
            stream.set_nonblocking(true)?;
            let mut peer = tls.accept(stream)?;
            // Delay the rest of the frame for longer than a polling interval.
            peer.write_all(&[0, 0])?;
            peer.flush()?;
            std::thread::sleep(Duration::from_millis(300));
            peer.write_all(&[0, 2, b'4', b'2'])?;
            peer.flush()?;
            rx.recv_timeout(Duration::from_secs(5))?;
            Ok(())
        });
        let mut client = link.connect()?;
        let mut input = Incoming::new(&mut client, CONTROL_TIMEOUT, || false)?;
        assert_eq!(recv::<u32>(&mut input)?, 42);
        drop(input);
        let start = Instant::now();
        let mut input = Incoming::new(&mut client, CONTROL_TIMEOUT, || {
            start.elapsed() >= Duration::from_millis(100)
        })?;
        let error = input.read_exact(&mut [0u8; 1]).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::ConnectionAborted);
        tx.send(())?;
        server.join().unwrap()?;
        Ok(())
    }

    #[test]
    fn direct_pin_and_private_invitation_are_both_required() -> Result<()> {
        let id = Identity::new()?;
        let tls = Listener::new(&id, true)?;
        let socket = TcpListener::bind("127.0.0.1:0")?;
        let link = tls.link(socket.local_addr()?, Role::Provider)?;
        assert!(link.to_string().parse::<Link>()? == link);
        assert!(link
            .to_string()
            .split('#')
            .next()
            .unwrap()
            .parse::<Link>()
            .is_err());
        let server = std::thread::spawn(move || {
            for _ in 0..2 {
                assert!(tls.accept(socket.accept().unwrap().0).is_err());
            }
            let mut stream = tls.accept(socket.accept().unwrap().0).unwrap();
            send(&mut stream, &42u32).unwrap();
        });
        let mut wrong = link;
        wrong.token = Some(random()?);
        assert!(wrong.connect().is_err());
        let mut wrong = link;
        wrong.endpoint.pin = random()?;
        assert!(wrong.connect().is_err());
        assert_eq!(recv::<u32>(&mut link.connect()?)?, 42);
        server.join().unwrap();
        Ok(())
    }

    #[test]
    fn untrusted_lengths_are_rejected_before_allocation() {
        for (size, limit) in [
            (0, 8),
            (9, 8),
            (MAX_FRAME as u32 + 1, usize::MAX),
            (u32::MAX, 8),
        ] {
            let mut wire = io::Cursor::new([size.to_be_bytes(), *b"true"].concat());
            assert!(recv_limit::<bool>(&mut wire, limit).is_err());
            assert_eq!(wire.position(), 4);
        }
        let mut wire = Vec::new();
        assert!(send_limit(&mut wire, &true, 3).is_err());
        assert!(wire.is_empty());
        send_limit(&mut wire, &true, 4).unwrap();
        let error = recv_limit::<Role>(&mut wire.as_slice(), 4).err().unwrap();
        assert!(!format!("{error:#}").contains("true"));
    }

    #[test]
    fn counts_are_limited_during_decoding() {
        #[derive(Deserialize)]
        struct Test(#[serde(deserialize_with = "bounded_list::<_, _, 2>")] Vec<u32>);
        assert_eq!(serde_json::from_str::<Test>("[1,2]").unwrap().0, [1, 2]);
        assert!(serde_json::from_str::<Test>("[1,2,3]").is_err());
    }
}
