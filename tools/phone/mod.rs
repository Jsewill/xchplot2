//! The foreground phone command. One executable owns the temporary lab,
//! the plotting subprocesses and the browser application.
mod checks;
mod http;
mod lending;
mod pool;

use crate::desktop::{Available, BrowserWorker, Cancelled, DesktopHost, MIB};
use std::fs;
use std::io::{self, IsTerminal, Write};
use std::net::{Ipv4Addr, SocketAddrV4, TcpListener, UdpSocket};
use std::path::PathBuf;

use qrcodegen::{QrCode, QrCodeEcc};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, String>;
const LOCAL: Ipv4Addr = Ipv4Addr::LOCALHOST;

const USAGE: &str = "phone [--address IP] [--port PORT] [--broker IP:PORT] [--apk FILE] [--json]

Scan the QR code on a trusted network. Make a practice plot, lend a
browser CPU or pair the Android app. Plotting keys stay on the computer.

  --address IP      this computer's private IPv4 address (automatic on LAN)
  --port PORT       page port (default 18447, or another available port)
  --broker IP:PORT  lend to an existing pool instead of testing
  --apk FILE        offer your Android test APK to phones with the link
  --json            print one private session record instead of a QR code

Linux and Windows host the browser worker and temporary test pool.
On macOS use --broker to pair the Android app. For an authorized private
VPN on 100.64.0.0/10, select its local IP with --address. Never forward
the HTTP port to the internet. Keep the link private. Ctrl+C ends it.
Use unmetered Wi-Fi. Allow over 1 GB per k28 member and up to 3.5 GiB
of WebAssembly memory plus the browser.";

#[derive(Default)]
struct Options {
    address: Option<Ipv4Addr>,
    port: Option<u16>,
    broker: Option<SocketAddrV4>,
    apk: Option<PathBuf>,
    json: bool,
}

// RFC 6598 space is also used by carriers. A shared address is never a
// default, and does not establish that a trusted tunnel is in use.
fn shared(ip: Ipv4Addr) -> bool {
    matches!(ip.octets(), [100, 64..=127, _, _])
}

fn explicit(ip: Ipv4Addr) -> bool {
    ip.is_private() || ip == LOCAL || shared(ip)
}

impl Options {
    fn parse(program: &str, args: &[&str]) -> Result<Self> {
        let mut opts = Self::default();
        let mut tokens = args.iter().copied();
        while let Some(flag) = tokens.next() {
            if flag == "--json" && !opts.json {
                opts.json = true;
                continue;
            }
            let mut value = || {
                tokens
                    .next()
                    .filter(|s| !s.is_empty() && !s.starts_with("--"))
                    .ok_or_else(|| {
                        format!("Supply a value for {flag}. Run {program} phone --help.")
                    })
            };
            match flag {
                "--address" if opts.address.is_none() => {
                    let ip = value()?.parse().ok().filter(|ip| explicit(*ip))
                        .ok_or("Choose this computer's private IPv4 address, for example --address 192.168.1.20.")?;
                    opts.address = Some(ip);
                }
                "--port" if opts.port.is_none() => {
                    opts.port = Some(
                        value()?
                            .parse()
                            .ok()
                            .filter(|n| *n != 0)
                            .ok_or("Choose a port between 1 and 65535.")?,
                    );
                }
                "--broker" if opts.broker.is_none() => {
                    let broker = value()?.parse::<SocketAddrV4>().ok()
                        .filter(|b| explicit(*b.ip()) && b.port() != 0)
                        .ok_or("Use the pool's private IPv4 address and port, for example --broker 192.168.1.20:18444.")?;
                    opts.broker = Some(broker);
                }
                "--apk" if opts.apk.is_none() => opts.apk = Some(PathBuf::from(value()?)),
                _ => {
                    return Err(format!(
                        "Unknown or repeated option {flag}. Run {program} phone --help."
                    ))
                }
            }
        }
        if opts.broker.is_some_and(|b| shared(*b.ip())) && !opts.address.is_some_and(shared) {
            return Err("For a pool on 100.64.0.0/10, use --address with this computer's IP on the same trusted private VPN.".into());
        }
        Ok(opts)
    }

    fn page_address(&self) -> Result<Ipv4Addr> {
        if let Some(ip) = self.address {
            if shared(ip) {
                if route_to(SocketAddrV4::new(ip, 9)) != Some(ip) {
                    return Err("Choose a local --address on your active private VPN. Do not use a provider's shared address.".into());
                }
                if let Some(broker) = self.broker {
                    worker_source(ip, broker)?;
                }
            }
            return Ok(ip);
        }
        let probe = SocketAddrV4::new(Ipv4Addr::new(192, 0, 2, 1), 9);
        route_to(probe).filter(Ipv4Addr::is_private).ok_or_else(|| {
            "Connect to a private LAN or select this computer's private IP with --address. For this computer alone, use --address 127.0.0.1.".into()
        })
    }
}

struct AppFile {
    data: Vec<u8>,
    digest: String,
}
impl AppFile {
    fn read(path: PathBuf) -> Result<Self> {
        use std::io::Read;
        let error = "Choose the Android .apk you built, or omit --apk for a browser test.";
        let file =
            fs::File::open(&path).map_err(|e| format!("Cannot open {}. {e}", path.display()))?;
        let max = 128 * MIB;
        if !path
            .extension()
            .is_some_and(|v| v.eq_ignore_ascii_case("apk"))
            || !file.metadata().is_ok_and(|m| m.is_file() && m.len() <= max)
        {
            return Err(error.into());
        }
        let mut data = Vec::new();
        file.take(max + 1)
            .read_to_end(&mut data)
            .map_err(|e| e.to_string())?;
        if data.len() as u64 > max
            || !data.starts_with(b"PK\x03\x04")
            || !data.windows(19).any(|s| s == b"AndroidManifest.xml")
        {
            return Err(error.into());
        }
        Ok(Self {
            digest: hex(&Sha256::digest(&data)),
            data,
        })
    }
}

// An unbound source lets the OS choose the actual route. No packet is sent.
fn route_to(destination: SocketAddrV4) -> Option<Ipv4Addr> {
    let socket = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).ok()?;
    socket.connect(destination).ok()?;
    match socket.local_addr().ok()?.ip() {
        std::net::IpAddr::V4(ip) => Some(ip),
        _ => None,
    }
}

fn worker_route(page: Ipv4Addr, broker: Ipv4Addr, source: Ipv4Addr) -> bool {
    if !explicit(page) || !explicit(broker) {
        return false;
    }
    if broker == LOCAL {
        // A browser can use a broker on the computer without exposing it.
        source == LOCAL
    } else if shared(page) || shared(broker) || shared(source) {
        shared(page) && page == source
    } else {
        source.is_private()
    }
}

fn worker_source(page: Ipv4Addr, broker: SocketAddrV4) -> Result<Ipv4Addr> {
    route_to(broker)
        .filter(|source| worker_route(page, *broker.ip(), *source))
        .ok_or_else(|| "Check the private route to --broker. On a shared VPN, the route must use the IP selected with --address.".into())
}

fn nonce(bytes: usize) -> Result<String> {
    let mut random = vec![0; bytes];
    getrandom::fill(&mut random).map_err(|_| "Could not generate a private phone link.")?;
    Ok(hex(&random))
}
fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        write!(&mut s, "{b:02x}").unwrap();
    }
    s
}

fn qr(url: &str) -> Result<(String, String)> {
    use std::fmt::Write;
    let code = QrCode::encode_text(url, QrCodeEcc::Medium)
        .map_err(|_| "The link is too long for a QR code.")?;
    let edge = code.size() + 4;
    let mut picture = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="-4 -4 {0} {0}" shape-rendering="crispEdges"><rect x="-4" y="-4" width="{0}" height="{0}" fill="white"/><path d=""#,
        edge + 4
    );
    let mut terminal = String::new();
    for y in -4..edge {
        for x in -4..edge {
            let top = code.get_module(x, y);
            if top {
                write!(&mut picture, "M{x},{y}h1v1h-1z").unwrap();
            }
            if y % 2 == 0 {
                terminal.push(match (top, code.get_module(x, y + 1)) {
                    (true, true) => ' ',
                    (true, false) => '▄',
                    (false, true) => '▀',
                    (false, false) => '█',
                });
            }
        }
        if y % 2 == 0 {
            terminal.push('\n');
        }
    }
    picture.push_str("\"/></svg>");
    Ok((picture, terminal))
}

fn bind(ip: Ipv4Addr, port: Option<u16>) -> Result<(TcpListener, Option<TcpListener>, u16)> {
    let try_port = |port| -> io::Result<_> {
        let lan = TcpListener::bind((ip, port))?;
        let port = lan.local_addr()?.port();
        let local = if ip == LOCAL {
            None
        } else {
            Some(TcpListener::bind((LOCAL, port))?)
        };
        Ok((lan, local, port))
    };
    try_port(port.unwrap_or(18447))
        .or_else(|e| {
            if port.is_none() && e.kind() == io::ErrorKind::AddrInUse {
                try_port(0)
            } else {
                Err(e)
            }
        })
        .map_err(|e| format!("Cannot listen on {ip}. {e}. Check --address and --port."))
}

// A filename in a value position must never be interpreted as an option.
fn help_requested(args: &[&str]) -> bool {
    let mut tokens = args.iter().copied();
    while let Some(flag) = tokens.next() {
        match flag {
            "-h" | "--help" | "--help-all" => return true,
            "--json" => continue,
            _ => {
                tokens.next();
            }
        }
    }
    false
}

fn firewall_preview(program: &str, listener: &str, broker: Option<&str>) -> String {
    let firewall = if cfg!(windows) { "windows" } else { "ufw" };
    let extra = broker
        .map(|ip| format!(" --listen {ip}"))
        .unwrap_or_default();
    format!("{program} compute firewall --listen {listener}{extra} --from DEVICE_IP --firewall {firewall}")
}

pub(crate) fn run(
    program: &str,
    command: &str,
    args: &[&str],
    groups: bool,
    host: DesktopHost,
    version: &str,
) -> Result<()> {
    if command == "practice" {
        return checks::offline(program, args, host.cancelled, host.available);
    }
    if help_requested(args) {
        println!("Usage: {program} {USAGE}");
        if groups {
            println!("\nBlocked on the LAN? Preview firewall rules with the phone's private IP.");
            println!(
                "Use the printed page address and add the test broker only for the Android app."
            );
            println!(
                "  {}",
                firewall_preview(program, "192.168.1.20:18447", Some("192.168.1.20:18449"))
            );
        }
        return Ok(());
    }
    let opts = Options::parse(program, args)?;
    let ip = opts.page_address()?;
    let apk = opts.apk.map(AppFile::read).transpose()?;
    let (lan, local, port) = bind(ip, opts.port)?;
    let prefix = format!("/{}/", nonce(16)?);
    let page_host = format!("{ip}:{port}");
    let local_host = format!("{LOCAL}:{port}");
    let url = format!("http://{}{prefix}", http::authority(&page_host));
    let (svg, code) = qr(&url)?;
    eprintln!("[phone] Preparing practice files on this computer…");
    let engine = checks::Engine::new(host.cancelled, host.available, "phone")?;
    let lab = checks::Practice::prepare(&engine, opts.broker.is_some())?;
    let pool = pool::Pool::start(
        &engine,
        ip,
        opts.broker,
        groups,
        host.browser_worker,
        version,
    );
    let local_broker = pool.local_broker();
    if opts.json {
        let mut session = serde_json::json!({
            "phone": true, "url": url, "port": port, "local": ip == LOCAL, "shared": shared(ip),
            "listener": page_host,
            "lending": opts.broker.is_some() && pool.can_lend(), "apk": apk.is_some(),
            "android": opts.broker.is_some() && pool.forwarding.is_none(),
            "note": pool.forwarding,
        });
        if let Some(address) = local_broker {
            session["local_broker"] = serde_json::json!(address);
        }
        println!("{session}");
    } else {
        if ip != LOCAL && io::stdout().is_terminal() {
            let color = std::env::var_os("NO_COLOR").is_none()
                && std::env::var("TERM").as_deref() != Ok("dumb");
            if color {
                print!("\x1b[97;40m{code}\x1b[0m");
            } else {
                print!("{code}");
            }
        }
        println!("Open on your phone   {url}");
        println!(
            "On this computer     http://{}/",
            http::authority(&local_host)
        );
        if let Some(note) = pool.forwarding {
            println!("{note}");
        }
        if ip == LOCAL {
            println!("Local test only. Omit --address to open the page over Wi-Fi.");
        } else {
            if shared(ip) {
                println!("Use only your trusted private VPN. Never expose this HTTP link to the internet.");
            }
            if opts.broker.is_some() && pool.can_lend() {
                println!("Tap Start lending, then match the request on the pool owner’s computer.");
            } else if opts.broker.is_some() && pool.forwarding.is_none() {
                println!("Tap Open the Android app to pair.");
            } else if lab.size(18).is_some() {
                println!("Tap Make a practice plot and keep the tab visible.");
            }
            if groups {
                println!(
                    "If blocked, preview rules by replacing DEVICE_IP with the phone's private IP."
                );
                if local_broker.is_some() {
                    println!("Keep the second --listen only for the Android app.");
                }
                println!("  {}", firewall_preview(program, &page_host, local_broker));
            } else {
                println!("Use a trusted private network. Check access to TCP {port} on {ip}.");
            }
        }
        println!("Keep the link private. Ctrl+C ends this session.");
    }
    io::stdout().flush().map_err(|e| e.to_string())?;
    let app = http::App::new(engine, lab, pool, apk, prefix, url, svg);
    http::serve(lan, local, app)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn firewall_preview_uses_the_exact_page_and_optional_test_pool_ports() {
        let listener = "10.2.3.4:80";
        let preview = firewall_preview("xchplot2", listener, None);
        let firewall = if cfg!(windows) { "windows" } else { "ufw" };
        assert_eq!(
            preview,
            format!("xchplot2 compute firewall --listen {listener} --from DEVICE_IP --firewall {firewall}")
        );
        let both = firewall_preview("xchplot2", listener, Some("10.2.3.4:39214"));
        assert_eq!(
            both,
            preview.replace("--from", "--listen 10.2.3.4:39214 --from")
        );
    }

    #[test]
    fn explicit_routes_are_private_and_unambiguous() {
        let parse = |args: &[&str]| Options::parse("xchplot2", args);
        for addr in [
            "",
            "0.0.0.0",
            "10.0.0.1:3",
            "::",
            "100.63.255.255",
            "100.128.0.0",
            "203.0.113.1",
            "127.0.0.2",
            "192.168.3.900",
        ] {
            assert!(parse(&["--address", addr]).is_err());
        }
        assert!(parse(&["--broker", "192.168.0.1:0"]).is_err());
        assert!(parse(&[
            "--address",
            "10.0.0.1",
            "--port",
            "18480",
            "--broker",
            "192.168.0.2:18444"
        ])
        .is_ok());
        assert!(parse(&["--port", "1", "--port", "2"]).is_err());
        assert!(parse(&["--json", "--port", "1"]).unwrap().json);
        assert!(parse(&["--address", "127.0.0.1", "--json"]).unwrap().json);
        assert!(parse(&["--json", "--json"]).is_err());
        assert!(parse(&["--apk", "--json"]).is_err());
        assert!(help_requested(&["--json", "--help"]));
        assert!(parse(&["--apk"]).is_err());
        assert!(parse(&["--key", "abc"]).is_err());
        assert!(parse(&["--address", "127.0.0.1"]).is_ok());
    }

    #[test]
    fn shared_addresses_require_a_selected_local_route() {
        let parse = |args: &[&str]| Options::parse("xchplot2", args);
        let endpoint = "100.127.255.255:18444";
        assert!(parse(&["--broker", endpoint]).is_err());
        for page in ["127.0.0.1", "192.168.1.20"] {
            assert!(parse(&["--address", page, "--broker", endpoint]).is_err());
        }
        for broker in ["100.63.255.255:18444", "100.128.0.0:18444", "203.0.113.1:1"] {
            assert!(parse(&["--address", "100.64.0.0", "--broker", broker]).is_err());
        }
        let opts = parse(&["--broker", endpoint, "--address", "100.64.0.0"]).unwrap();
        let page = opts.address.unwrap();
        let broker = *opts.broker.unwrap().ip();
        let lan = Ipv4Addr::new(10, 1, 2, 3);
        let public = Ipv4Addr::new(203, 0, 113, 1);
        assert!(worker_route(page, broker, page));
        assert!(worker_route(page, lan, page));
        assert!(worker_route(page, LOCAL, LOCAL));
        assert!(worker_route(lan, lan, lan));
        assert!(!worker_route(page, broker, broker));
        assert!(!worker_route(page, broker, lan));
        assert!(!worker_route(page, lan, lan));
        assert!(!worker_route(lan, lan, page));
        assert!(!worker_route(lan, broker, page));
        assert!(!worker_route(page, public, page));
        assert!(!worker_route(lan, lan, public));
    }
}
