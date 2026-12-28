//! Remote access is opt-in, per saved farm or one explicitly offered start.
//! The listener has no endpoint accepting a local request, path or CLI form.
mod http;
use super::{jobs::Phase, Controller};
use crate::{now, unique, Control, Pairing, RemoteRequest, Result, Role};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    net::{Ipv4Addr, SocketAddr},
    path::PathBuf,
    sync::Arc,
    time::Duration,
};
use tokio::{net::TcpListener, sync::watch};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct Config {
    pub name: String,
    pub id: String,
    pub address: SocketAddr,
    #[serde(default)]
    pub prepared: bool,
    #[serde(default)]
    pub certificate: Option<PathBuf>,
    #[serde(default)]
    pub key: Option<PathBuf>,
    #[serde(default)]
    pub web: bool,
}
struct Device {
    id: String,
    secret: [u8; 32],
    name: String,
    role: Role,
    approved: bool,
    expires: u64,
}
#[derive(Default)]
pub(super) struct Sharing {
    live: Option<Access>,
}
struct Access {
    stop: watch::Sender<bool>,
    epoch: String,
    name: String,
    scope: String,
    prepared: bool,
    origin: String,
    certificate: String,
    token: String,
    until: u64,
    devices: Vec<Device>,
    web: bool,
    watch: Option<StatusWatch>,
}
struct StatusWatch {
    id: String,
    owned: bool,
}
fn device_hash(s: &str) -> [u8; 32] {
    Sha256::digest(s.as_bytes()).into()
}
fn display_name(s: &str) -> Result<String> {
    if s.trim().is_empty()
        || s.len() > 80
        || s.chars()
            .any(|c| c.is_control() || matches!(c,'\u{202a}'..='\u{202e}'|'\u{2066}'..='\u{2069}'))
    {
        return Err("Choose a short, recognizable name for this device or farm.".into());
    }
    Ok(s.trim().into())
}
fn network_choices(
    default: Option<Ipv4Addr>,
    shared: Option<Ipv4Addr>,
) -> (String, Option<Ipv4Addr>) {
    let lan = default
        .filter(Ipv4Addr::is_private)
        .unwrap_or(Ipv4Addr::LOCALHOST);
    // Don't suggest an ISP's shared address on the default route.
    let vpn = shared.filter(|ip| Some(*ip) != default && crate::shared_address((*ip).into()));
    (format!("{lan}:18462"), vpn)
}
impl Sharing {
    pub(super) fn online(&self) -> bool {
        self.live.is_some()
    }
    pub(super) fn active_for(&self, id: &str) -> bool {
        self.live.as_ref().is_some_and(|a| a.scope == id)
    }
    pub(super) fn watching(&self, id: &str) -> bool {
        self.live
            .as_ref()
            .and_then(|a| a.watch.as_ref())
            .is_some_and(|w| w.id == id)
    }
    pub(super) fn sweep(&mut self) -> bool {
        let Some(live) = self.live.as_mut() else {
            return false;
        };
        let before = live.devices.len();
        live.devices.retain(|d| d.expires > now());
        if !live.token.is_empty() && live.until <= now() {
            live.token.clear();
            return true;
        }
        before != live.devices.len()
    }
    fn active(&mut self) -> Result<&mut Access> {
        self.live
            .as_mut()
            .ok_or_else(|| "Remote access is off on this computer.".to_owned())
    }
    pub(super) fn overview(&self) -> Value {
        // Use the OS route to Tailscale's internal address as a suggestion
        // only. Owners can always supply another private address by hand.
        let (suggested, vpn) = network_choices(
            crate::route_source(Ipv4Addr::new(192, 0, 2, 1)),
            crate::route_source(Ipv4Addr::new(100, 100, 100, 100)),
        );
        let Some(a) = self.live.as_ref() else {
            return json!({"online":false,"suggested":suggested,"vpn":vpn,"canWeb":cfg!(feature="web")});
        };
        let devices = a.devices.iter().map(|d|json!({"name":d.name,"id":d.id,"role":d.role,"approved":d.approved,"expires":d.expires})).collect::<Vec<_>>();
        json!({"online":true,"name":a.name,"origin":a.origin,"web":a.web,"scope":a.scope,"vpn":vpn,
            "prepared":a.prepared,"until":a.until,"watch":a.watch.as_ref().map(|w| &w.id),
            "canInvite":!a.token.is_empty() && a.until>now(),"devices":devices})
    }
}
impl Access {
    fn invitation(&self) -> Value {
        let url = format!("{}/#pair={}.{}", self.origin, self.token, self.certificate);
        json!({"link":url,"expires":self.until,"qr":crate::qr(&url).ok()})
    }
    fn device(&self, credential: &str) -> Result<&Device> {
        let hash = device_hash(credential);
        self.devices
            .iter()
            .find(|d| d.expires > now() && d.secret == hash)
            .ok_or_else(|| {
                "Access expired or was revoked. Ask the owner for a new invitation.".into()
            })
    }
}
impl Controller {
    pub(super) async fn share(self: &Arc<Self>, config: Config) -> Result<Value> {
        let name = display_name(&config.name)?;
        let addr = config.address;
        if !crate::private_address(addr.ip()) {
            return Err("Choose this computer’s private LAN or VPN address. Public addresses cannot share a farm.".into());
        }
        if config.web && (!cfg!(feature = "web") || config.certificate.is_none()) {
            return Err("Browser access requires a web-enabled package and an HTTPS certificate trusted by the browser.".into());
        }
        if self.sharing.lock().unwrap().online() {
            return Err("Turn off the current connection before sharing a different farm.".into());
        }
        let (tls, certificate) = http::tls(&config)?;
        let listener = TcpListener::bind(addr).await.map_err(|e| match e.kind() {
            std::io::ErrorKind::AddrInUse => format!("TCP port {} is in use. Choose a different port and create a new invitation.", addr.port()),
            std::io::ErrorKind::AddrNotAvailable => format!("{} is not available on this computer. Check the LAN or connect the private VPN and try again.", addr.ip()),
            _ => format!("Cannot listen on {addr}. Check this computer’s address or choose another port. {e}"),
        })?;
        let origin = format!(
            "https://{}",
            listener.local_addr().map_err(|e| e.to_string())?
        );
        let epoch = unique()?;
        let (stop, receiver) = watch::channel(false);
        let mut access = Access {
            stop,
            epoch: epoch.clone(),
            name,
            scope: config.id.clone(),
            prepared: config.prepared,
            origin,
            certificate: URL_SAFE_NO_PAD.encode(certificate),
            token: unique()?,
            until: now() + 300,
            devices: vec![],
            web: config.web,
            watch: None,
        };
        let result = access.invitation();
        {
            let mut sharing = self.sharing.lock().unwrap();
            if sharing.online() {
                return Err("This farm already has an active invitation.".into());
            }
            if config.prepared {
                let mut jobs = self.jobs.lock().unwrap();
                let task = jobs
                    .tasks
                    .iter_mut()
                    .find(|t| {
                        t.id == config.id
                            && t.phase == Phase::Ready
                            && t.can_offer
                            && t.expires() > now()
                    })
                    .ok_or(
                        "Review an ordinary fill and allow a paired operator to start it first.",
                    )?;
                task.shared = Some(epoch.clone());
            } else {
                let locator = self
                    .farms
                    .lock()
                    .unwrap()
                    .iter()
                    .find(|f| f.id == config.id && f.sample.is_some())
                    .map(|f| f.locator.clone())
                    .ok_or("Open this saved job before sharing its progress.")?;
                let existing = self
                    .jobs
                    .lock()
                    .unwrap()
                    .tasks
                    .iter()
                    .find(|t| {
                        t.watch && t.phase == Phase::Running && t.scope.as_ref() == Some(&locator)
                    })
                    .map(|t| t.id.clone());
                access.watch = Some(match existing {
                    Some(id) => StatusWatch { id, owned: false },
                    None => {
                        let task = self.submit(unique()?, locator, true, None)?;
                        let id = task["id"]
                            .as_str()
                            .ok_or("Could not start the status watch.")?;
                        StatusWatch {
                            id: id.into(),
                            owned: true,
                        }
                    }
                });
            }
            sharing.live = Some(access);
        }
        http::listen(self.clone(), listener, tls, receiver, epoch, config.web);
        self.notify();
        Ok(result)
    }
    pub(super) fn invite(&self) -> Result<Value> {
        let mut sharing = self.sharing.lock().unwrap();
        let a = sharing.active()?;
        a.token = unique()?;
        a.until = now() + 300;
        let result = a.invitation();
        drop(sharing);
        self.notify();
        Ok(result)
    }
    pub(super) fn private(&self) -> Result<Value> {
        self.close_access(None);
        Ok(json!(true))
    }
    fn close_access(&self, epoch: Option<&str>) {
        let mut sharing = self.sharing.lock().unwrap();
        if epoch.is_some_and(|id| sharing.live.as_ref().is_none_or(|a| a.epoch != id)) {
            return;
        }
        if let Some(access) = sharing.live.take() {
            let _ = access.stop.send(true);
            if let Some(watch) = access.watch.filter(|w| w.owned) {
                let _ = self.stop_task(&watch.id);
            }
        }
        drop(sharing);
        self.notify();
    }
    fn pair(&self, epoch: &str, token: &str, request: Pairing) -> Result<Value> {
        let name = display_name(&request.name)?;
        let mut sharing = self.sharing.lock().unwrap();
        sharing.sweep();
        let a = sharing.active()?;
        if epoch != a.epoch || token.is_empty() || a.token != token || now() >= a.until {
            return Err(
                "This invitation was used or expired. Ask the owner for a fresh link.".into(),
            );
        }
        if a.devices.len() >= 32 {
            return Err("The owner needs to remove an unused device before adding another.".into());
        }
        let id = unique()?[..12].to_owned();
        let secret = unique()?;
        a.token.clear();
        let result =
            json!({"id":id,"name":a.name,"role":request.role,"token":secret,"expires":now()+300});
        a.devices.push(Device {
            id,
            name,
            secret: device_hash(&secret),
            role: request.role,
            approved: false,
            expires: now() + 300,
        });
        drop(sharing);
        self.notify();
        Ok(result)
    }
    pub(super) fn approve(&self, id: &str, operator: bool) -> Result<Value> {
        let mut sharing = self.sharing.lock().unwrap();
        let a = sharing.active()?;
        let d = a
            .devices
            .iter_mut()
            .find(|d| d.id == id && !d.approved && d.expires > now())
            .ok_or("The request expired. Ask for a new pairing.")?;
        if operator && d.role != Role::Operator {
            return Err(
                "This device requested viewing only. It must request operator access separately."
                    .into(),
            );
        }
        d.role = if operator {
            Role::Operator
        } else {
            Role::Viewer
        };
        d.approved = true;
        d.expires = now() + 30 * 86400;
        drop(sharing);
        self.notify();
        Ok(json!(true))
    }
    pub(super) fn revoke(&self, id: &str) -> Result<Value> {
        let mut sharing = self.sharing.lock().unwrap();
        sharing.active()?.devices.retain(|d| d.id != id);
        drop(sharing);
        self.notify();
        Ok(json!(true))
    }
    fn allowed(&self, epoch: &str, token: &str) -> bool {
        self.sharing
            .lock()
            .unwrap()
            .live
            .as_ref()
            .is_some_and(|a| a.epoch == epoch && a.device(token).is_ok_and(|d| d.approved))
    }
    fn remote(self: &Arc<Self>, epoch: &str, token: &str, req: RemoteRequest) -> Result<Value> {
        let mut sharing = self.sharing.lock().unwrap();
        let a = sharing.active()?;
        if epoch != a.epoch {
            return Err("Remote access was closed. Pair again.".into());
        }
        let device = a.device(token)?;
        let role = device.role;
        if !device.approved {
            if !matches!(req, RemoteRequest::Summary | RemoteRequest::Observe { .. }) {
                return Err("Wait for owner approval.".into());
            }
            return Ok(
                json!({"pending":true,"id":device.id,"name":a.name,"role":role,"revision":self.revision()}),
            );
        }
        let operator = role == Role::Operator;
        let mut summary = json!({"name":a.name,"role":role,"time":now(),"id":device.id,"pending":false,"revision":self.revision(),"until":device.expires});
        // A receipt belongs to this grant on this farm. Remote clients cannot
        // look up an owner's actions or reuse another device's receipt.
        let mut requested = None;
        if let RemoteRequest::Control { ref request, .. } | RemoteRequest::Outcome { ref request } =
            req
        {
            if !operator {
                return Err(
                    "Viewing only. Ask the owner for operator access to change this job.".into(),
                );
            }
            if !(16..=96).contains(&request.len())
                || !request
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
            {
                return Err("Reopen the farm and try again with a new request.".into());
            }
            let key = format!(
                "{:x}",
                Sha256::digest(format!("{epoch}.{}.{request}", device.id))
            );
            if let Some(old) = self.jobs.lock().unwrap().outcome(&key) {
                return Ok(json!({"outcome":old["outcome"]}));
            }
            if let RemoteRequest::Control {
                action, revision, ..
            } = req
            {
                requested = Some((action, revision, key));
            } else {
                return Ok(json!({"outcome":"unknown"}));
            }
        }
        if a.prepared {
            let mut jobs = self.jobs.lock().unwrap();
            jobs.sweep();
            let task = jobs
                .tasks
                .iter()
                .find(|t| t.id == a.scope && t.shared.as_ref() == Some(&a.epoch))
                .ok_or("The owner’s review has expired.")?;
            let revision = format!("{}-{}", a.epoch, task.version);
            let ready = task.phase == Phase::Ready;
            summary["prepared"] = json!(true);
            summary["phase"] = json!(task.phase);
            summary["progress"] = task.aggregate();
            summary["seen"] = json!(task.updated);
            summary["canStart"] = json!(ready && operator);
            summary["scope"] = json!(revision);
            drop(jobs);
            if let Some((action, expected, request)) = requested {
                if !ready || action != Control::Start || expected != revision {
                    return Err("This approval is for one start only. Refresh the job.".into());
                }
                self.confirm(request, &a.scope, false, Some(epoch))
                    .map_err(|_| {
                        "The approved start is no longer available. Ask the owner to review again."
                    })?;
                return Ok(json!({"outcome":"pending"}));
            }
            return Ok(summary);
        }
        let farms = self.farms.lock().unwrap();
        let f = farms
            .iter()
            .find(|f| f.id == a.scope)
            .ok_or("The farm is no longer available.")?;
        let scope = f.revision().map(str::to_owned);
        let locator = f.locator.clone();
        let target = f.target();
        summary["summary"] = f.summary.clone();
        summary["history"] = json!(f.history);
        summary["seen"] = json!(f.seen);
        summary["fresh"] = json!(f.fresh());
        summary["canControl"] = json!(operator && scope.is_some());
        if operator {
            summary["scope"] = json!(scope)
        }
        drop(farms);
        if let Some((action, expected, request)) = requested {
            if scope.as_deref() != Some(expected.as_str()) {
                return Err("The job changed or is unavailable. Refresh its status.".into());
            }
            let mut action_form = target.copy_as(
                match action {
                    Control::Pause => "pause",
                    Control::Drain => "drain",
                    Control::Resume => "resume",
                    Control::Start => {
                        return Err("Only a separate owner-approved fill can start here.".into())
                    }
                },
                &["job", "manifest"],
            );
            if action_form.values.is_empty() {
                return Err("This change needs owner review.".into());
            }
            action_form.set("policy-only", "yes");
            self.submit(
                request,
                action_form,
                false,
                Some((a.epoch.clone(), expected)),
            )
            .map_err(|_| {
                "The controller could not submit this change. Check status before trying again."
            })?;
            return Ok(json!({"outcome":"pending"}));
        }
        let jobs = self.jobs.lock().unwrap();
        if let Some(task) = jobs
            .tasks
            .iter()
            .rev()
            .find(|t| t.shared.as_ref() == Some(&a.epoch))
        {
            summary["lastChange"] =
                json!({"command":task.command,"phase":task.phase,"time":task.updated});
        }
        // A locator can outlive its drive. Only share samples for the saved job.
        if let Some(progress) = jobs
            .tasks
            .iter()
            .rev()
            .filter(|t| {
                t.phase.busy()
                    && t.scope.as_ref() == Some(&locator)
                    && matches!(t.command.as_str(), "fill" | "status")
            })
            .find_map(|task| task.farm_progress(&a.scope))
        {
            summary["progress"] = progress;
        }
        Ok(summary)
    }
    async fn read_remote(
        self: &Arc<Self>,
        epoch: &str,
        token: &str,
        req: RemoteRequest,
    ) -> Result<Value> {
        if let RemoteRequest::Observe { after } = &req {
            let mut rx = self.changes.subscribe();
            self.remote(epoch, token, RemoteRequest::Summary)?;
            if *after == self.revision() {
                let _ = tokio::time::timeout(Duration::from_secs(15), rx.changed()).await;
            }
        }
        self.remote(epoch, token, req)
    }
}

#[cfg(test)]
mod tests;
