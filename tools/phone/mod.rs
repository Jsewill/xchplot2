//! The foreground phone command. One executable owns the temporary lab,
//! the plotting subprocesses and the browser application.
mod checks;
mod http;
mod lending;
mod pool;

use crate::desktop::{Available, BrowserWorker, Cancelled, MIB};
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

  --address IP      private IPv4 address of this computer (automatic)
  --port PORT       page port (default 18447, or another available port)
  --broker IP:PORT  lend to an existing pool instead of testing
  --apk FILE        offer your Android test APK to phones with the link
  --json            print one private session record instead of a QR code

Linux and Windows host the browser worker and temporary test pool.
On macOS use --broker to pair the Android app. Full-size k28 work can
use over 3 GiB in the browser. Use a trusted device and unmetered Wi-Fi.
The temporary link uses local HTTP. Keep it private. Close with Ctrl+C.";

#[derive(Default)]
struct Options {
    address: Option<Ipv4Addr>,
    port: Option<u16>,
    broker: Option<SocketAddrV4>,
    apk: Option<PathBuf>,
    json: bool,
}

fn private(ip: Ipv4Addr) -> bool {
    ip.is_private() || ip == LOCAL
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
                    let ip = value()?.parse().ok().filter(|ip| private(*ip))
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
                        .filter(|b| private(*b.ip()) && b.port() != 0)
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
        Ok(opts)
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

fn route() -> Result<Ipv4Addr> {
    // A UDP route lookup sends no packets. Never bind to a wildcard or public IP.
    let address = || -> io::Result<_> {
        let socket = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0))?;
        socket.connect((Ipv4Addr::new(192, 0, 2, 1), 9))?;
        Ok(socket.local_addr()?.ip())
    };
    if let Ok(std::net::IpAddr::V4(ip)) = address() {
        if ip.is_private() {
            return Ok(ip);
        }
    }
    Err("Connect to a private LAN or choose your address with --address 192.168.1.20. For this computer alone, use --address 127.0.0.1.".into())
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

pub(crate) fn run(
    program: &str,
    command: &str,
    args: &[&str],
    groups: bool,
    cancelled: Cancelled,
    available: Available,
    browser_worker: Option<BrowserWorker>,
) -> Result<()> {
    if command == "practice" {
        return checks::offline(program, args, cancelled, available);
    }
    if help_requested(args) {
        println!("Usage: {program} {USAGE}");
        return Ok(());
    }
    let opts = Options::parse(program, args)?;
    let ip = opts.address.map_or_else(route, Ok)?;
    let apk = opts.apk.map(AppFile::read).transpose()?;
    let (lan, local, port) = bind(ip, opts.port)?;
    let prefix = format!("/{}/", nonce(16)?);
    let host = format!("{ip}:{port}");
    let local_host = format!("{LOCAL}:{port}");
    let url = format!("http://{}{prefix}", http::authority(&host));
    let (svg, code) = qr(&url)?;
    eprintln!("[phone] Preparing practice files on this computer…");
    let engine = checks::Engine::new(cancelled, available, "phone")?;
    let lab = checks::Practice::prepare(&engine, opts.broker.is_some())?;
    let pool = pool::Pool::start(&engine, ip, opts.broker, groups, browser_worker);
    if opts.json {
        println!(
            "{}",
            serde_json::json!({
                "phone": true, "url": url, "port": port, "local": ip == LOCAL,
                "lending": opts.broker.is_some() && pool.can_lend(), "apk": apk.is_some(),
                "android": opts.broker.is_some() && pool.forwarding.is_none(),
                "note": pool.forwarding,
            })
        );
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
            if opts.broker.is_some() && pool.can_lend() {
                println!("Use the same trusted Wi-Fi. Tap Start lending, then match the request on the pool owner’s computer.");
            } else if opts.broker.is_some() && pool.forwarding.is_none() {
                println!("Use the same trusted Wi-Fi. Tap Open the Android app to pair.");
            } else if lab.size(18).is_some() {
                println!(
                "Use the same trusted Wi-Fi. Tap Make a practice plot and keep the tab visible."
            );
            }
            println!(
            "If the page won't load, check LAN access to TCP {port} and the selected IP address."
        );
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
    fn explicit_routes_are_private_and_unambiguous() {
        let parse = |args: &[&str]| Options::parse("xchplot2", args);
        for addr in [
            "",
            "0.0.0.0",
            "10.0.0.1:3",
            "::",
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
}
