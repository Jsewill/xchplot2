//! The window, local job owner and paired viewer have independent lifetimes.
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{fs, path::Path, time::SystemTime};

pub const PROTOCOL: u32 = 1;
// A TLS server name only. Native clients resolve it to the invitation's
// literal private address, keeping browser and app certificates separate.
const APP_SERVER_NAME: &str = "controller.xchplot2.invalid";
pub type Result<T> = std::result::Result<T, String>;

#[cfg(not(any(target_os = "android", target_os = "ios")))]
pub mod controller;
#[cfg(all(target_os = "linux", any(feature = "app", test)))]
mod launcher;
#[cfg(not(any(target_os = "android", target_os = "ios")))]
pub mod local;
#[cfg(any(feature = "app", test))]
mod peer;
#[cfg(feature = "app")]
mod window;
#[cfg(feature = "app")]
pub use window::run;

// reqwest uses the explicit rustls provider even for a loopback HTTP
// request. Keep both private clients independent of system proxies.
fn private_client(roots: rustls::RootCertStore) -> Result<reqwest::ClientBuilder> {
    let tls = rustls::ClientConfig::builder_with_provider(std::sync::Arc::new(
        rustls::crypto::aws_lc_rs::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .map_err(|e| e.to_string())?
    .with_root_certificates(roots)
    .with_no_client_auth();
    Ok(reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(std::time::Duration::from_secs(5))
        .use_preconfigured_tls(tls))
}

pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn unique() -> Result<String> {
    use base64::Engine;
    let mut bytes = [0u8; 24];
    getrandom::fill(&mut bytes)
        .map_err(|_| "Cannot create a new session. Check the system random source.")?;
    Ok(base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(bytes))
}

pub fn request_id() -> Result<String> {
    unique()
}

#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn data_folder() -> Result<std::path::PathBuf> {
    let root = dirs::data_local_dir()
        .ok_or("No local data directory is available for this account.")?
        .join("xchplot2")
        .join("gui");
    private_dir(&root)?;
    Ok(root)
}

fn private_dir(path: &Path) -> Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder
        .create(path)
        .map_err(|e| format!("Cannot create the local xchplot2 folder. {e}"))?;
    let md = fs::symlink_metadata(path).map_err(|e| e.to_string())?;
    if !md.is_dir() {
        return Err("Choose a local folder owned by this account.".into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if md.uid() != unsafe { libc::geteuid() } || md.mode() & 0o077 != 0 {
            return Err(format!(
                "The app directory {} must be private to this account.",
                path.display()
            ));
        }
    }
    Ok(())
}

// Only private, fixed filenames in the app's own data directory.
fn save(path: &Path, record: &impl Serialize) -> Result<()> {
    use std::io::Write;
    let parent = path.parent().ok_or("Select an app directory.")?;
    let mut file = tempfile::NamedTempFile::new_in(parent).map_err(|e| e.to_string())?;
    serde_json::to_writer(&mut file, record).map_err(|e| e.to_string())?;
    file.flush().map_err(|e| e.to_string())?;
    file.as_file().sync_all().map_err(|e| e.to_string())?;
    file.persist(path).map_err(|e| {
        format!(
            "Could not save the change. {}. Check space and permissions.",
            e.error
        )
    })?;
    #[cfg(unix)]
    fs::File::open(parent)
        .and_then(|f| f.sync_all())
        .map_err(|e| format!("Check saved settings before retrying. {e}"))?;
    Ok(())
}

fn load<T: for<'a> Deserialize<'a> + Default>(path: &Path) -> Result<T> {
    match fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes).map_err(|_| {
            format!(
                "Cannot read {}. Restore this app file from backup or move it aside.",
                path.display()
            )
        }),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(T::default()),
        Err(e) => Err(format!("Cannot open {}. {e}", path.display())),
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
enum Role {
    Viewer,
    Operator,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(tag = "kind", rename_all = "camelCase", deny_unknown_fields)]
enum RemoteRequest {
    Summary,
    Observe {
        after: String,
    },
    Control {
        action: Control,
        revision: String,
        request: String,
    },
    Outcome {
        request: String,
    },
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
enum Control {
    Pause,
    Drain,
    Resume,
    Start,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Pairing {
    name: String,
    role: Role,
}

#[derive(Serialize, Deserialize)]
struct Reply {
    version: u32,
    data: Value,
    error: Option<String>,
}
impl Reply {
    #[cfg(not(any(target_os = "android", target_os = "ios")))]
    fn new(result: Result<Value>) -> Self {
        let (data, error) = match result {
            Ok(v) => (v, None),
            Err(e) => (Value::Null, Some(e)),
        };
        Self {
            version: PROTOCOL,
            data,
            error,
        }
    }
    fn result(self) -> Result<Value> {
        if self.version != PROTOCOL {
            return Err("App versions differ. Update both devices, then reconnect.".into());
        }
        match self.error {
            Some(error) => Err(error),
            None => Ok(self.data),
        }
    }
}

#[cfg(all(test, not(any(target_os = "android", target_os = "ios"))))]
#[test]
fn reply_distinguishes_no_current_reading_from_a_missing_response() {
    // A new job has no live frame yet. JSON null must survive both transports.
    for expected in [Ok(Value::Null), Err(String::from("Job no longer exists."))] {
        let packet = serde_json::to_vec(&Reply::new(expected.clone())).unwrap();
        let decoded = serde_json::from_slice::<Reply>(&packet).unwrap();
        assert_eq!(decoded.result(), expected);
    }
    assert!(serde_json::from_str::<Reply>(r#"{"version":1,"error":null}"#).is_err());
}

// Mesh VPNs can use RFC 6598 shared space. A shared address alone doesn't
// identify a VPN. Never use one as the default LAN listener.
fn shared_address(ip: std::net::IpAddr) -> bool {
    matches!(ip, std::net::IpAddr::V4(v) if matches!(v.octets(), [100, 64..=127, _, _]))
}

fn route_source(target: std::net::Ipv4Addr) -> Option<std::net::Ipv4Addr> {
    use std::net::{IpAddr, Ipv4Addr, UdpSocket};
    // Ask the OS which source it would use. No packets are sent.
    let socket = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).ok()?;
    socket.connect((target, 9)).ok()?;
    match socket.local_addr().ok()?.ip() {
        IpAddr::V4(ip) => Some(ip),
        _ => None,
    }
}

fn private_address(ip: std::net::IpAddr) -> bool {
    ip.is_loopback()
        || shared_address(ip)
        || match ip {
            std::net::IpAddr::V4(v) => v.is_private(),
            std::net::IpAddr::V6(v) => v.is_unique_local(),
        }
}

#[test]
fn direct_invitations_only_accept_local_ranges() {
    for ip in [
        "127.0.0.1",
        "::1",
        "192.168.1.2",
        "fd00::5",
        "100.64.0.0",
        "100.127.255.255",
    ] {
        assert!(private_address(ip.parse().unwrap()), "{ip}");
    }
    for ip in [
        "0.0.0.0",
        "::",
        "100.63.255.255",
        "100.128.0.0",
        "192.0.2.44",
        "2001:db8::1",
        "::ffff:100.64.0.1",
    ] {
        assert!(!private_address(ip.parse().unwrap()), "{ip}");
    }
}

fn qr(text: &str) -> Result<String> {
    use base64::{engine::general_purpose::STANDARD, Engine};
    use qrcodegen::{QrCode, QrCodeEcc};
    use std::fmt::Write;
    let code = QrCode::encode_text(text, QrCodeEcc::Medium)
        .map_err(|_| "This address is too long for a QR code. Copy the invitation instead.")?;
    let n = code.size() + 8;
    let mut svg = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="-4 -4 {n} {n}" shape-rendering="crispEdges"><rect x="-4" y="-4" width="{n}" height="{n}" fill="white"/><path d=""#
    );
    for y in 0..code.size() {
        for x in 0..code.size() {
            if code.get_module(x, y) {
                let _ = write!(svg, "M{x} {y}h1v1h-1z");
            }
        }
    }
    svg.push_str("\"/></svg>");
    Ok(format!(
        "data:image/svg+xml;base64,{}",
        STANDARD.encode(svg)
    ))
}
