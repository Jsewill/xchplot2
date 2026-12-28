use super::{Config, Controller, Pairing, RemoteRequest, Result};
use crate::Reply;
use axum::{
    extract::{DefaultBodyLimit, State},
    http::{header, HeaderMap, StatusCode, Uri},
    response::{
        sse::{Event, KeepAlive},
        IntoResponse, Response, Sse,
    },
    routing::{get, post},
    Extension, Json, Router,
};
use hyper_util::{
    rt::{TokioIo, TokioTimer},
    service::TowerToHyperService,
};
use std::{io::BufReader, path::Path, sync::Arc, time::Duration};
use tokio::{
    net::TcpListener,
    sync::{watch, Semaphore},
    time::{sleep, sleep_until, timeout, Instant},
};
use tokio_rustls::TlsAcceptor;

// The browser uses the owner's certificate for the LAN IP. The app trusts
// only the temporary controller identity received in the invitation. A
// certificate issued to a browser by a local CA isn't itself a trust root.
#[derive(Debug)]
struct Identities {
    app: Arc<rustls::sign::CertifiedKey>,
    browser: Option<Arc<rustls::sign::CertifiedKey>>,
}

impl rustls::server::ResolvesServerCert for Identities {
    fn resolve(
        &self,
        hello: rustls::server::ClientHello<'_>,
    ) -> Option<Arc<rustls::sign::CertifiedKey>> {
        if hello.server_name() != Some(crate::APP_SERVER_NAME) {
            if let Some(identity) = &self.browser {
                return Some(identity.clone());
            }
        }
        Some(self.app.clone())
    }
}

pub(super) fn tls(config: &Config) -> Result<(TlsAcceptor, Vec<u8>)> {
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let load = |certs, key| {
        rustls::sign::CertifiedKey::from_der(certs, key, &provider)
            .map(Arc::new)
            .map_err(|_| "The TLS certificate and key must match.")
    };
    let browser = match (&config.certificate, &config.key) {
        (Some(chain), Some(key)) => {
            let open = |path: &Path| {
                std::fs::File::open(path)
                    .map(BufReader::new)
                    .map_err(|e| format!("Cannot open {}. {e}", path.display()))
            };
            let certs = rustls_pemfile::certs(&mut open(chain)?)
                .collect::<std::io::Result<Vec<_>>>()
                .map_err(|_| "Check the certificate chain PEM file.")?;
            let key = rustls_pemfile::private_key(&mut open(key)?)
                .map_err(|_| "Cannot read the TLS private key.")?
                .ok_or("Select the TLS key file.")?;

            if certs.is_empty() {
                return Err("Choose a TLS certificate for this computer’s LAN address.".into());
            }
            Some(load(certs, key)?)
        }
        (None, None) => None,
        _ => return Err("Supply both a certificate chain and its private key.".into()),
    };
    let generated = rcgen::generate_simple_self_signed(vec![
        crate::APP_SERVER_NAME.to_string(),
        config.address.ip().to_string(),
    ])
    .map_err(|_| "Could not create a temporary pairing certificate.")?;
    let certificate = generated.cert.der().clone();
    let key = rustls::pki_types::PrivatePkcs8KeyDer::from(generated.signing_key.serialize_der());
    let app = load(vec![certificate.clone()], key.into())?;
    let config = rustls::ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| e.to_string())?
        .with_no_client_auth()
        .with_cert_resolver(Arc::new(Identities { app, browser }));
    Ok((TlsAcceptor::from(Arc::new(config)), certificate.to_vec()))
}

#[derive(Clone)]
struct Site {
    owner: Arc<Controller>,
    epoch: String,
}
fn bearer(headers: &HeaderMap) -> &str {
    headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .unwrap_or("")
}
async fn pair(
    State(s): State<Site>,
    headers: HeaderMap,
    Json(request): Json<Pairing>,
) -> Json<Reply> {
    Json(Reply::new(s.owner.pair(
        &s.epoch,
        bearer(&headers),
        request,
    )))
}
async fn action(
    State(s): State<Site>,
    headers: HeaderMap,
    Json(request): Json<RemoteRequest>,
) -> Response {
    let token = bearer(&headers);
    let reply = s.owner.read_remote(&s.epoch, token, request).await;
    // A valid viewer can be denied an action. Only an ended grant should
    // stop a client from following this farm or discard its saved credential.
    let valid = s
        .owner
        .sharing
        .lock()
        .unwrap()
        .live
        .as_ref()
        .is_some_and(|a| a.epoch == s.epoch && a.device(token).is_ok());
    if !valid {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    Json(Reply::new(reply)).into_response()
}
async fn events(
    State(s): State<Site>,
    headers: HeaderMap,
    Extension(rotate): Extension<Instant>,
) -> Response {
    let token = bearer(&headers).to_string();
    let mut changes = s.owner.changes.subscribe();
    if !s.owner.allowed(&s.epoch, &token) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    // One outstanding snapshot per stream. A slow device always gets the
    // latest value. Never buffer an unbounded history or queue changes.
    let stream = async_stream::stream! {
        loop {
            if !s.owner.allowed(&s.epoch, &token) { break }
            let Ok(value) = s.owner.remote(&s.epoch, &token, RemoteRequest::Summary) else { break };
            yield Ok::<_, std::convert::Infallible>(Event::default().data(value.to_string()));
            tokio::select! {
                biased;
                _ = sleep_until(rotate) => break,
                changed = changes.changed() => if changed.is_err() { break },
                _ = sleep(Duration::from_secs(12)) => (),
            }
        }
    };
    (
        [(header::CONNECTION, "close")],
        Sse::new(stream).keep_alive(KeepAlive::default()),
    )
        .into_response()
}

#[tokio::test]
async fn an_idle_subscription_ends_cleanly_and_can_reconnect() {
    let temp = tempfile::tempdir().unwrap();
    let owner = super::tests::controller(temp.path());
    super::tests::open(&owner, "farm").await;
    let (epoch, nonce) = {
        let sharing = owner.sharing.lock().unwrap();
        let access = sharing.live.as_ref().unwrap();
        (access.epoch.clone(), access.token.clone())
    };
    let device = owner
        .pair(
            &epoch,
            &nonce,
            Pairing {
                name: "Browser".into(),
                role: crate::Role::Viewer,
            },
        )
        .unwrap();
    owner
        .approve(device["id"].as_str().unwrap(), false)
        .unwrap();
    let mut headers = HeaderMap::new();
    let token = device["token"].as_str().unwrap();
    headers.insert(
        header::AUTHORIZATION,
        format!("Bearer {token}").parse().unwrap(),
    );
    let site = Site {
        owner: owner.clone(),
        epoch,
    };
    for _ in 0..2 {
        let rotate = Instant::now() + Duration::from_millis(20);
        let response = events(State(site.clone()), headers.clone(), Extension(rotate)).await;
        assert_eq!(response.headers()[header::CONNECTION], "close");
        let body = timeout(
            Duration::from_secs(2),
            axum::body::to_bytes(response.into_body(), 16384),
        )
        .await
        .unwrap()
        .unwrap();
        assert!(Instant::now() >= rotate);
        assert!(body.starts_with(b"data:") && body.ends_with(b"\n\n"));
    }
    owner.private().unwrap();
}
#[cfg(feature = "web")]
async fn asset(uri: Uri) -> Response {
    #[derive(rust_embed::RustEmbed)]
    #[folder = "../dist/"]
    struct SiteFiles;
    let path = uri.path().trim_start_matches('/');
    let name = if path.is_empty() { "index.html" } else { path };
    let mime = match name.rsplit('.').next().unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "js" => "text/javascript",
        "css" => "text/css",
        "woff2" => "font/woff2",
        "ttf" => "font/ttf",
        "otf" => "font/otf",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "webp" => "image/webp",
        _ => return StatusCode::NOT_FOUND.into_response(),
    };
    let Some(file) = SiteFiles::get(name) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    ([(header::CONTENT_TYPE, mime)], file.data.into_owned()).into_response()
}
#[cfg(not(feature = "web"))]
async fn asset(_: Uri) -> Response {
    StatusCode::NOT_FOUND.into_response()
}

pub(super) fn listen(
    owner: Arc<Controller>,
    listener: TcpListener,
    tls: TlsAcceptor,
    mut stopped: watch::Receiver<bool>,
    epoch: String,
    web: bool,
) {
    let mut router = Router::new()
        .route("/api/pair", post(pair))
        .route("/api/action", post(action))
        .route("/api/events", get(events))
        .layer(DefaultBodyLimit::max(4096));
    if web {
        router = router.fallback(get(asset))
    }
    let app=router.with_state(Site{owner:owner.clone(),epoch:epoch.clone()})
        .layer(axum::middleware::map_response(|mut r:Response|async{
            let headers=r.headers_mut();
            headers.insert(header::CACHE_CONTROL,"no-store".parse().unwrap());
            headers.insert(header::X_CONTENT_TYPE_OPTIONS,"nosniff".parse().unwrap());
            headers.insert(header::REFERRER_POLICY,"no-referrer".parse().unwrap());
            headers.insert(header::CONTENT_SECURITY_POLICY,"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'".parse().unwrap());
            r
        }));
    let permits = Arc::new(Semaphore::new(32));
    let shared = listener
        .local_addr()
        .is_ok_and(|a| crate::shared_address(a.ip()));
    tokio::spawn(async move {
        loop {
            let (socket, remote) = tokio::select! {
                _=stopped.changed()=>break,
                client=listener.accept()=>match client{
                    Ok(conn)=>conn,Err(_)=>{
                        owner.close_access(Some(&epoch));
                        break
                    }
                }
            };
            if shared && !crate::shared_address(remote.ip()) {
                continue;
            }
            let Ok(permit) = permits.clone().try_acquire_owned() else {
                continue;
            };
            let mut cancel = stopped.clone();
            // Rotate event streams before the connection timeout. A browser
            // can reuse a socket that already served the page or pairing.
            let app = app
                .clone()
                .layer(Extension(Instant::now() + Duration::from_secs(60)));
            let tls = tls.clone();
            tokio::spawn(async move {
                let _permit = permit;
                let handle = async move {
                    let Ok(Ok(io)) = timeout(Duration::from_secs(5), tls.accept(socket)).await
                    else {
                        return;
                    };
                    let _ = hyper::server::conn::http1::Builder::new()
                        .timer(TokioTimer::new())
                        .max_headers(32)
                        .max_buf_size(16 * 1024)
                        .header_read_timeout(Duration::from_secs(5))
                        .serve_connection(TokioIo::new(io), TowerToHyperService::new(app))
                        .await;
                };
                tokio::select! {_=cancel.changed()=>(),_=timeout(Duration::from_secs(90),handle)=>()}
            });
        }
    });
}
