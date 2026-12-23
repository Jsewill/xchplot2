//! A pool slot follows the socket, including a buyer handed to a waiting
//! provider. The accepting thread owns the only list of live connections.
use super::transport::CONTROL_TIMEOUT;
use socket2::SockRef;
use std::collections::VecDeque;
use std::io;
use std::net::{IpAddr, Ipv6Addr, Shutdown, TcpStream};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

pub const MAX_CONNECTIONS: usize = 128;
const PER_SOURCE: usize = MAX_CONNECTIONS / 4;
const STARTS_PER_SECOND: usize = 64;
const QUEUE_BYTES: usize = 256 << 10;
const RELAY_IDLE: Duration = Duration::from_secs(120);

// Group IPv6 addresses on the same /64 and normalize IPv4-mapped addresses.
// There is no permanent table of visitors, even during sustained overload.
fn origin(ip: IpAddr) -> IpAddr {
    match ip.to_canonical() {
        IpAddr::V6(addr) => Ipv6Addr::from_bits(addr.to_bits() & (u128::MAX << 64)).into(),
        other => other,
    }
}

pub struct Slot {
    deadline: Mutex<Instant>,
}

impl Slot {
    pub fn allow(&self, duration: Duration) {
        let mut deadline = self.deadline.lock().unwrap();
        *deadline = Instant::now() + duration;
    }
}

pub struct Pair(pub Arc<Slot>, pub Arc<Slot>);

impl Pair {
    // During a plot upload, the reverse stream can be silent for hours.
    pub fn progress(&self) {
        self.0.allow(RELAY_IDLE);
        self.1.allow(RELAY_IDLE);
    }
}

struct Watch {
    source: IpAddr,
    socket: TcpStream,
    slot: Weak<Slot>,
}

#[derive(Default)]
pub struct Admission {
    live: Vec<Watch>,
    starts: VecDeque<(Instant, IpAddr)>,
}

impl Admission {
    fn let_in(&mut self, source: IpAddr, now: Instant) -> bool {
        let window = Duration::from_secs(1);
        while self
            .starts
            .front()
            .is_some_and(|(time, _)| now.duration_since(*time) >= window)
        {
            self.starts.pop_front();
        }
        if self.starts.len() >= STARTS_PER_SECOND
            || self.starts.iter().filter(|(_, ip)| *ip == source).count() >= PER_SOURCE
            || self.live.len() >= MAX_CONNECTIONS
            || self.live.iter().filter(|w| w.source == source).count() >= PER_SOURCE
        {
            return false;
        }
        self.starts.push_back((now, source));
        true
    }

    pub fn accept(&mut self, socket: &TcpStream, source: IpAddr) -> io::Result<Option<Arc<Slot>>> {
        let source = origin(source);
        let now = Instant::now();
        if !self.let_in(source, now) {
            return Ok(None);
        }
        let stream = SockRef::from(socket);
        stream.set_recv_buffer_size(QUEUE_BYTES)?;
        stream.set_send_buffer_size(QUEUE_BYTES)?;
        let slot = Arc::new(Slot {
            deadline: Mutex::new(now + CONTROL_TIMEOUT),
        });
        self.live.push(Watch {
            source,
            socket: socket.try_clone()?,
            slot: Arc::downgrade(&slot),
        });
        Ok(Some(slot))
    }

    pub fn sweep(&mut self, stop: bool) {
        let now = Instant::now();
        self.live.retain(|watch| {
            let Some(slot) = watch.slot.upgrade() else {
                return false;
            };
            // A peer trickling handshake or header bytes must still finish
            // within the phase deadline. Count it until the worker exits.
            if stop
                || slot
                    .deadline
                    .lock()
                    .map_or(true, |deadline| now >= *deadline)
            {
                let _ = watch.socket.shutdown(Shutdown::Both);
            }
            true
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use std::net::TcpListener;

    #[test]
    fn bounded_admission_refills_and_preserves_other_sources() {
        let mut gate = Admission::default();
        let now = Instant::now();
        let a = origin("2001:db8:1::42".parse().unwrap());
        let b = origin("192.0.2.1".parse().unwrap());
        assert_eq!(origin("::ffff:192.0.2.1".parse().unwrap()), b);
        for _ in 0..PER_SOURCE {
            assert!(gate.let_in(a, now));
        }
        assert!(!gate.let_in(origin("2001:db8:1::2".parse().unwrap()), now));
        for _ in PER_SOURCE..STARTS_PER_SECOND {
            assert!(gate.let_in(b, now));
        }
        assert!(!gate.let_in("192.0.2.2".parse().unwrap(), now));
        assert_eq!(gate.starts.len(), STARTS_PER_SECOND);
        assert!(gate.let_in(a, now + Duration::from_secs(1)));
        assert_eq!(gate.starts.len(), 1);
    }

    #[test]
    fn both_sides_count_until_closed_and_share_progress() -> io::Result<()> {
        let server = TcpListener::bind("127.0.0.1:0")?;
        let address = server.local_addr()?;
        let mut gate = Admission::default();
        let mut first = TcpStream::connect(address)?;
        first.set_read_timeout(Some(Duration::from_secs(2)))?;
        let (a, _) = server.accept()?;
        let _second = TcpStream::connect(address)?;
        let (b, _) = server.accept()?;
        let pair = Pair(
            gate.accept(&a, address.ip())?.unwrap(),
            gate.accept(&b, address.ip())?.unwrap(),
        );
        pair.0.allow(Duration::ZERO);
        pair.1.allow(Duration::ZERO);
        pair.progress();
        gate.sweep(false);
        assert!(*pair.0.deadline.lock().unwrap() > Instant::now());
        assert!(*pair.1.deadline.lock().unwrap() > Instant::now());
        pair.0.allow(Duration::ZERO);
        gate.sweep(false);
        assert_eq!(first.read(&mut [0])?, 0);
        assert_eq!(gate.live.len(), 2);
        drop(pair);
        gate.sweep(false);
        assert!(gate.live.is_empty());
        Ok(())
    }
}
