use super::*;
use crate::{
    controller::Form,
    peer::{PeerAction, Peers},
};

#[test]
fn a_private_vpn_is_a_choice_and_never_the_default_lan_address() {
    let lan = Some(Ipv4Addr::new(192, 168, 1, 2));
    let vpn = Some(Ipv4Addr::new(100, 91, 2, 3));
    assert_eq!(network_choices(lan, vpn), ("192.168.1.2:18462".into(), vpn));
    assert_eq!(network_choices(vpn, vpn), ("127.0.0.1:18462".into(), None));
    assert_eq!(network_choices(None, vpn), ("127.0.0.1:18462".into(), vpn));
    assert_eq!(network_choices(lan, lan).1, None);
    assert_eq!(
        network_choices(lan, Some(Ipv4Addr::new(100, 128, 1, 1))).1,
        None
    );
}
pub(super) fn controller(root: &std::path::Path) -> Arc<Controller> {
    // Model a controller with group support. Supply status samples directly.
    // The command runner must never find or execute an installed plotter here.
    let mut owner = Controller::new(root.into(), root.into()).unwrap();
    Arc::get_mut(&mut owner).unwrap().engine = Ok(crate::controller::process::Engine {
        path: root.join("absent-test-engine"),
        version: env!("CARGO_PKG_VERSION").into(),
        revision: "test".into(),
        gpu_build: "sycl".into(),
        group_commands: true,
        tiers: String::new(),
    });
    owner
}
fn farm(owner: &Controller, id: &str) {
    let mut form = Form::new("status");
    form.set("job", "/private/farm/name");
    owner.observe_farm(
        form,
        &json!({
            "job_id":id,"farming_status":true,"control":"active","inspection_complete":true,
            "control_scope":"a".repeat(64),"update_status":"none","diagnosis":{"status":"running"},
            "destinations":[{"directory":"/private","completed_members":17}],
        }),
    );
}
pub(super) async fn open(owner: &Arc<Controller>, id: &str) -> String {
    farm(owner, id);
    let config = Config {
        name: "My farm".into(),
        id: id.into(),
        address: "127.0.0.1:0".parse().unwrap(),
        prepared: false,
        certificate: None,
        key: None,
        web: false,
    };
    owner.share(config).await.unwrap()["link"]
        .as_str()
        .unwrap()
        .into()
}

#[tokio::test]
async fn sharing_requires_a_running_watch_and_keeps_a_local_watch_alive() {
    use crate::controller::jobs::Task;
    let temp = tempfile::tempdir().unwrap();
    let owner = controller(temp.path());
    let mut form = Form::new("status");
    form.set("job", "/private/farm/name");
    let launch = form.prepare().unwrap();
    {
        let mut jobs = owner.jobs.lock().unwrap();
        jobs.tasks
            .push_back(Task::new("one-time".into(), &form, &launch, false));
        let mut ending = Task::new("ending".into(), &form, &launch, true);
        ending.phase = Phase::Stopping;
        jobs.tasks.push_back(ending);
    }
    open(&owner, "first").await;
    let first = {
        let sharing = owner.sharing.lock().unwrap();
        let access = sharing.live.as_ref().unwrap();
        let watch = access.watch.as_ref().unwrap();
        assert!(watch.owned && watch.id != "one-time" && watch.id != "ending");
        access.epoch.clone()
    };
    owner.private().unwrap();
    owner
        .jobs
        .lock()
        .unwrap()
        .tasks
        .push_front(Task::new("local".into(), &form, &launch, true));
    open(&owner, "first").await;
    owner.close_access(Some(&first));
    assert_eq!(owner.sharing.lock().unwrap().overview()["watch"], "local");
    assert!(owner.stop("local").is_err());
    owner.private().unwrap();
    assert_eq!(owner.details("local").unwrap()["task"]["phase"], "running");
    assert_eq!(owner.stop("local").unwrap()["phase"], "stopping");
}

#[tokio::test]
async fn real_tls_pairing_approval_revocation_and_farm_isolation() {
    let temp = tempfile::tempdir().unwrap();
    let owner = controller(temp.path());
    let link = open(&owner, "first").await;
    let peers = Peers::open(temp.path().join("devices.json")).unwrap();
    let join = |role| PeerAction::Pair {
        link: link.clone(),
        name: "This phone".into(),
        role,
    };
    let pair = peers.handle(join(Role::Viewer)).await.unwrap();
    assert!(peers.handle(join(Role::Operator)).await.is_err());
    let id = pair["device"].as_str().unwrap();
    let read = |action| PeerAction::Read {
        id: pair["id"].as_str().unwrap().into(),
        action,
    };
    let waiting = peers.handle(read(RemoteRequest::Summary)).await.unwrap();
    assert_eq!(waiting["pending"], true);
    assert!(waiting.get("summary").is_none());
    assert!(owner.approve(id, true).is_err());
    owner.approve(id, false).unwrap();
    let fresh = peers.handle(read(RemoteRequest::Summary)).await.unwrap();
    assert_eq!(fresh["summary"]["members"], 17);
    assert!(!fresh.to_string().contains("private"));
    let control = || RemoteRequest::Control {
        action: Control::Pause,
        revision: "a".repeat(64),
        request: unique().unwrap(),
    };
    assert!(peers.handle(read(control())).await.is_err());
    owner.revoke(id).unwrap();
    assert_eq!(
        peers.handle(read(RemoteRequest::Summary)).await.unwrap(),
        json!({"ended":true})
    );
    assert!(peers.handle(read(control())).await.is_err());
    owner.private().unwrap();
    let _second = open(&owner, "second").await;
    assert_eq!(
        peers.handle(read(RemoteRequest::Summary)).await.unwrap(),
        json!({"ended":true})
    );
    owner.private().unwrap();
}

#[tokio::test]
async fn operator_never_supplies_job_paths_or_mutating_arguments() {
    let temp = tempfile::tempdir().unwrap();
    let owner = controller(temp.path());
    open(&owner, "first").await;
    let (epoch, nonce) = {
        let share = owner.sharing.lock().unwrap();
        let a = share.live.as_ref().unwrap();
        (a.epoch.clone(), a.token.clone())
    };
    assert!(owner
        .remote(&epoch, "a-worker-certificate", RemoteRequest::Summary)
        .is_err());
    let auth = owner
        .pair(
            &epoch,
            &nonce,
            Pairing {
                name: "Laptop".into(),
                role: Role::Operator,
            },
        )
        .unwrap();
    let token = auth["token"].as_str().unwrap();
    owner.approve(auth["id"].as_str().unwrap(), true).unwrap();
    for sample in [
        json!({"kind":"submit","form":{"command":"market hire"}}),
        json!({"kind":"control","action":"retire","revision":"","request":""}),
        json!({"kind":"control","action":"resume","revision":"","request":"","job":"other","replot":true}),
    ] {
        assert!(serde_json::from_value::<RemoteRequest>(sample).is_err())
    }
    let request = unique().unwrap();
    let act = |action, revision: String| {
        owner.remote(
            &epoch,
            token,
            RemoteRequest::Control {
                action,
                revision,
                request: request.clone(),
            },
        )
    };
    assert!(act(Control::Start, "a".repeat(64)).is_err());
    assert!(act(Control::Pause, "stale".into()).is_err());
    act(Control::Pause, "a".repeat(64)).unwrap();
    act(Control::Pause, "a".repeat(64)).unwrap();
    let outcome = owner
        .remote(&epoch, token, RemoteRequest::Outcome { request })
        .unwrap();
    assert_ne!(outcome["outcome"], "unknown");
    assert_eq!(
        owner
            .remote(
                &epoch,
                token,
                RemoteRequest::Outcome {
                    request: unique().unwrap()
                }
            )
            .unwrap()["outcome"],
        "unknown"
    );
    assert_eq!(
        owner
            .jobs
            .lock()
            .unwrap()
            .tasks
            .iter()
            .filter(|t| t.command == "pause")
            .count(),
        1
    );
    owner.private().unwrap();
    assert!(owner.remote(&epoch, token, RemoteRequest::Summary).is_err())
}

#[tokio::test]
async fn native_pairing_works_alongside_an_issued_browser_certificate() {
    use rcgen::{CertificateParams, DnType, Issuer, KeyPair};
    let temp = tempfile::tempdir().unwrap();
    let owner = controller(temp.path());
    farm(&owner, "with-web");
    let mut authority = CertificateParams::default();
    authority
        .distinguished_name
        .push(DnType::CommonName, "Local test issuer");
    let issuer = Issuer::new(authority, KeyPair::generate().unwrap());
    let params = CertificateParams::new(vec!["127.0.0.1".into()]).unwrap();
    let key = KeyPair::generate().unwrap();
    let cert = params.signed_by(&key, &issuer).unwrap();
    let cert_path = temp.path().join("certificate.pem");
    let key_path = temp.path().join("web-key.pem");
    let pem = |label: &str, bytes: &[u8]| {
        format!(
            "-----BEGIN {label}-----\n{}\n-----END {label}-----\n",
            base64::engine::general_purpose::STANDARD.encode(bytes)
        )
    };
    std::fs::write(&cert_path, pem("CERTIFICATE", cert.der())).unwrap();
    std::fs::write(&key_path, pem("PRIVATE KEY", &key.serialize_der())).unwrap();
    let config = Config {
        name: "With web".into(),
        id: "with-web".into(),
        address: "127.0.0.1:0".parse().unwrap(),
        prepared: false,
        certificate: Some(cert_path),
        key: Some(key_path),
        web: cfg!(feature = "web"),
    };
    let invitation = owner.share(config).await.unwrap();
    let peers = Peers::open(temp.path().join("native.json")).unwrap();
    let result = peers
        .handle(PeerAction::Pair {
            link: invitation["link"].as_str().unwrap().into(),
            name: "Phone".into(),
            role: Role::Viewer,
        })
        .await
        .unwrap();
    assert_eq!(result["name"], "With web");
    owner.private().unwrap();
}
