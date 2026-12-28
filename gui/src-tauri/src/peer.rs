//! Paired clients store only a controller certificate and a device-specific grant.
//! Neither is a compute-pool credential. No client request can select a path.
use crate::{load, now, save, unique, Pairing, RemoteRequest, Reply, Result, Role};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    path::PathBuf,
    sync::{Arc, Mutex, OnceLock},
    time::Duration,
};
use url::Url;

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase", deny_unknown_fields)]
pub(crate) enum PeerAction {
    List,
    Pair {
        link: String,
        name: String,
        role: Role,
    },
    Read {
        id: String,
        action: RemoteRequest,
    },
    Remove {
        id: String,
    },
}

#[derive(Serialize, Deserialize, Clone)]
struct Peer {
    id: String,
    name: String,
    origin: String,
    certificate: String,
    device: String,
    secret: String,
    role: Role,
    seen: u64,
    last: Option<Value>,
    #[serde(skip)]
    connection: Arc<OnceLock<(reqwest::Client, Url)>>,
}
impl Peer {
    fn display(&self) -> Value {
        json!({"id":self.id,"name":self.name,"origin":self.origin,"device":self.device,"role":self.role,"seen":self.seen,"last":self.last,"ended":self.secret.is_empty()})
    }
    fn client(&self) -> Result<&(reqwest::Client, Url)> {
        if let Some(connection) = self.connection.get() {
            return Ok(connection);
        }
        let mut address = Url::parse(&self.origin).map_err(|_| "Check the farm invitation.")?;
        let host = match address.host() {
            Some(url::Host::Ipv4(ip)) => ip.into(),
            Some(url::Host::Ipv6(ip)) => ip.into(),
            _ => return Err("Choose the farm’s private LAN or VPN address.".into()),
        };
        if !crate::private_address(host) || address.scheme() != "https" {
            return Err("Choose a private HTTPS address.".into());
        }
        let socket =
            std::net::SocketAddr::new(host, address.port_or_known_default().unwrap_or(443));
        // A carrier can also use 100.64.0.0/10. Don't try a shared-address
        // invitation over an ordinary LAN when the private route is missing.
        let source = match host {
            std::net::IpAddr::V4(ip) if crate::shared_address(host) => Some(
                crate::route_source(ip)
                    .map(std::net::IpAddr::V4)
                    .filter(|source| crate::shared_address(*source))
                    .ok_or("Connect this device to the farm’s private VPN and try again. For Wi-Fi only, ask the owner for a LAN invitation.")?,
            ),
            _ => None,
        };
        address
            .set_host(Some(crate::APP_SERVER_NAME))
            .map_err(|_| "Check the farm address.")?;
        let mut roots = rustls::RootCertStore::empty();
        let der = URL_SAFE_NO_PAD
            .decode(&self.certificate)
            .map_err(|_| "Copy the entire invitation, including the certificate.")?;
        roots
            .add(der.into())
            .map_err(|_| "The invitation is incomplete. Ask for a new link.")?;
        let client = crate::private_client(roots)?
            .resolve(crate::APP_SERVER_NAME, socket)
            .local_address(source)
            .https_only(true)
            .timeout(Duration::from_secs(24))
            .build()
            .map_err(|_| "Could not open a private connection.")?;
        Ok(self.connection.get_or_init(|| (client, address)))
    }
    async fn post(&self, path: &str, request: &impl Serialize) -> Result<Value> {
        let (client, address) = self.client()?;
        let endpoint = address
            .join(&format!("/api/{path}"))
            .map_err(|_| "Check the farm address.")?;
        let mut reply = client.post(endpoint)
            .bearer_auth(&self.secret).json(request).send().await.map_err(|_| {
                let port = address.port_or_known_default().unwrap_or(443);
                format!("Cannot connect to {}. Check that sharing is still on and both devices use the same LAN or private VPN. On the farm computer, check access from this device to TCP {port}.", self.origin)
            })?;
        if path == "action" && reply.status() == reqwest::StatusCode::UNAUTHORIZED {
            return Ok(json!({"ended":true}));
        }
        if !reply.status().is_success() {
            return Err(
                "The controller declined this request. Check the app version and pairing.".into(),
            );
        }
        let mut response = Vec::new();
        while let Some(data) = reply
            .chunk()
            .await
            .map_err(|_| "The connection ended early. Check status before trying again.")?
        {
            if response.len().saturating_add(data.len()) > 128 * 1024 {
                return Err("The controller response exceeded the device limit.".into());
            }
            response.extend_from_slice(&data);
        }
        serde_json::from_slice::<Reply>(&response)
            .map_err(|_| "The controller sent an unreadable response. Check its version.")?
            .result()
    }
}

pub(crate) struct Peers {
    path: PathBuf,
    records: Mutex<Vec<Peer>>,
}
impl Peers {
    pub(crate) fn open(path: PathBuf) -> Result<Self> {
        let records = load(&path)?;
        Ok(Self {
            path,
            records: Mutex::new(records),
        })
    }
    async fn pair(&self, link: &str, name: String, role: Role) -> Result<Value> {
        let (origin, nonce, certificate) = invitation(link)?;
        let mut peer = Peer {
            id: unique()?,
            name: String::new(),
            device: String::new(),
            origin,
            certificate,
            secret: nonce,
            role,
            seen: now(),
            last: None,
            connection: Default::default(),
        };
        let reply = peer.post("pair", &Pairing { name, role }).await?;
        let part = |k: &str| {
            reply[k]
                .as_str()
                .filter(|v| !v.is_empty() && v.len() <= 96)
                .map(String::from)
                .ok_or("The pairing response was incomplete.")
        };
        peer.secret = part("token")?;
        peer.name = part("name")?;
        peer.device = part("id")?;
        let display = peer.display();
        let mut records = self.records.lock().unwrap();
        if records.len() >= 64 {
            return Err("Remove an unused connection before adding another farm.".into());
        }
        records.push(peer);
        if let Err(e) = save(&self.path, &*records) {
            records.pop();
            return Err(e);
        }
        Ok(display)
    }
    pub(crate) async fn handle(&self, action: PeerAction) -> Result<Value> {
        match action {
            PeerAction::List => Ok(json!(self
                .records
                .lock()
                .unwrap()
                .iter()
                .map(Peer::display)
                .collect::<Vec<_>>())),
            PeerAction::Pair { link, name, role } => self.pair(link.trim(), name, role).await,
            PeerAction::Remove { id } => {
                let mut records = self.records.lock().unwrap();
                let mut next = records.clone();
                next.retain(|p| p.id != id);
                save(&self.path, &next)?;
                *records = next;
                Ok(json!(true))
            }
            PeerAction::Read { id, action } => {
                let previous = self
                    .records
                    .lock()
                    .unwrap()
                    .iter()
                    .find(|p| p.id == id)
                    .cloned()
                    .ok_or("Choose a paired farm.")?;
                let answer = if previous.secret.is_empty() {
                    json!({"ended":true})
                } else {
                    previous.post("action", &action).await?
                };
                if answer["ended"] == true {
                    let mut records = self.records.lock().unwrap();
                    if let Some(peer) = records
                        .iter_mut()
                        .find(|p| p.id == id && !p.secret.is_empty())
                    {
                        peer.secret.clear();
                        peer.last = None;
                        save(&self.path, &*records)?;
                    }
                    if !matches!(
                        action,
                        RemoteRequest::Summary | RemoteRequest::Observe { .. }
                    ) {
                        return Err(
                            "Access ended. Check with the owner before trying again.".into()
                        );
                    }
                    return Ok(json!({"ended":true}));
                }
                if matches!(
                    action,
                    RemoteRequest::Summary | RemoteRequest::Observe { .. }
                ) && answer["pending"] == false
                {
                    let mut records = self.records.lock().unwrap();
                    let peer = records
                        .iter_mut()
                        .find(|p| p.id == id)
                        .ok_or("This farm was disconnected.")?;
                    if peer.secret.is_empty() {
                        return Ok(json!({"ended":true}));
                    }
                    let role: Role = serde_json::from_value(answer["role"].clone())
                        .map_err(|_| "The access role is missing.")?;
                    let mut cached = answer.clone();
                    if let Some(fields) = cached.as_object_mut() {
                        fields.retain(|k, _| {
                            matches!(
                                k.as_str(),
                                "time"
                                    | "name"
                                    | "role"
                                    | "summary"
                                    | "seen"
                                    | "phase"
                                    | "prepared"
                            )
                        });
                    }
                    let persist = peer.last.is_none()
                        || peer.role != role
                        || now().saturating_sub(peer.seen) > 60;
                    peer.last = Some(cached);
                    peer.role = role;
                    if persist {
                        peer.seen = now();
                        save(&self.path, &*records)?;
                    }
                }
                Ok(answer)
            }
        }
    }
}

fn invitation(text: &str) -> Result<(String, String, String)> {
    let err="Use the complete private HTTPS invitation from Connect another device. Pool and worker links are separate.";
    if text.len() > 16384 {
        return Err(err.into());
    }
    let url = Url::parse(text).map_err(|_| err)?;
    if url.scheme() != "https"
        || url.path() != "/"
        || url.port() == Some(0)
        || url.query().is_some()
        || url.password().is_some()
        || !url.username().is_empty()
        || !match url.host() {
            Some(url::Host::Ipv4(ip)) => crate::private_address(ip.into()),
            Some(url::Host::Ipv6(ip)) => crate::private_address(ip.into()),
            _ => false,
        }
    {
        return Err(err.into());
    }
    let (nonce, cert) = url
        .fragment()
        .and_then(|v| v.strip_prefix("pair="))
        .and_then(|v| v.split_once('.'))
        .ok_or(err)?;
    if nonce.len() != 32
        || cert.len() < 100
        || !nonce
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(err.into());
    }
    Ok((
        url.origin().ascii_serialization(),
        nonce.into(),
        cert.into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ignore_wrong_origins_and_worker_links() {
        for prefix in [
            "http://127.0.0.1/",
            "https://127.0.0.1:0/",
            "https://100.63.255.255/",
            "https://100.128.0.1/",
            "https://[2001:db8::5]/",
            "https://example.invalid/",
            "https://127.0.0.1/private",
            "https://user@127.0.0.1/",
            "xchplot2://127.0.0.1/",
        ] {
            assert!(invitation(&format!(
                "{prefix}#pair={}.{}",
                "a".repeat(32),
                "z".repeat(200)
            ))
            .is_err())
        }
    }
}
