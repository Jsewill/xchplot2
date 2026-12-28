//! Serve embedded assets and bounded, same-origin practice and worker uploads.
//! The operator's controls exist exclusively on the loopback listener.
use super::{
    checks::{Engine, Practice, VERIFY_SECONDS},
    lending::MAX_FRAME,
    pool::Pool,
    AppFile, Result, LOCAL,
};
use serde_json::{json, Value};
use std::io::{self, Read, Write};
use std::net::{IpAddr, Shutdown, TcpListener, TcpStream};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const HTML: &str = "text/html; charset=utf-8";
const TEXT: &str = "text/plain; charset=utf-8";
const SCRIPT: &str = "text/javascript";
const DOWNLOAD: &str = "application/vnd.android.package-archive";
const HEAD_LIMIT: usize = 16384;
const UPLOAD_SECONDS: u64 = 60;
// The browser waits for both stages, plus time to connect and return the result.
const CHECK_TIMEOUT_MS: u64 = (UPLOAD_SECONDS + VERIFY_SECONDS + 30) * 1000;

enum BrowserCheck {
    Idle,
    Checking(u8),
    Verified(Value),
    Failed(String),
}

pub(super) struct App {
    pool: Pool,
    practice: Practice,
    apk: Option<AppFile>,
    prefix: String,
    url: String,
    svg: String,
    browser: Mutex<BrowserCheck>,
    active: AtomicBool,
    task: Mutex<Option<JoinHandle<()>>>,
    engine: Engine,
}

struct Check(Arc<App>);
impl Drop for Check {
    fn drop(&mut self) {
        self.0.active.store(false, Ordering::Release);
    }
}
impl App {
    pub fn new(
        engine: Engine,
        practice: Practice,
        pool: Pool,
        apk: Option<AppFile>,
        prefix: String,
        url: String,
        svg: String,
    ) -> Arc<Self> {
        Arc::new(Self {
            pool,
            practice,
            apk,
            prefix,
            url,
            svg,
            browser: Mutex::new(BrowserCheck::Idle),
            active: AtomicBool::new(false),
            task: Mutex::new(None),
            engine,
        })
    }
    fn reserve(self: &Arc<Self>) -> Result<Check> {
        self.active
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .map_err(|_| "Another check is running. Wait for it to finish.")?;
        Ok(Check(self.clone()))
    }
    fn control(self: &Arc<Self>, action: &str) -> Result<()> {
        if action == "stop" {
            self.engine.stop.store(true, Ordering::Relaxed);
            return Ok(());
        }
        if action == "cancel" {
            self.pool.cancel();
            return Ok(());
        }
        if action == "disconnect" {
            self.pool.lending.stop();
            return Ok(());
        }
        let check = self.reserve()?;
        let (name, id) = action.split_once('/').ok_or("Unknown control.")?;
        match name {
            "approve" | "deny" => self.pool.decide(&self.engine, name, id),
            "test" => {
                let k = id.parse().map_err(|_| "Choose k18, k22 or k28.")?;
                let trial = self.pool.begin(&self.engine, k)?;
                let mut current = self.task.lock().unwrap();
                let task = thread::Builder::new()
                    .spawn(move || {
                        let app = &check.0;
                        app.pool.complete(&app.engine, k, trial);
                        drop(check);
                    })
                    .map_err(|e| format!("Could not start the phone check. {e}"))?;
                *current = Some(task);
                Ok(())
            }
            _ => Err("Unknown control.".into()),
        }
    }
}

fn reply(stream: &mut TcpStream, status: u16, kind: &str, data: &[u8]) -> io::Result<()> {
    let label = match status {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        409 => "Conflict",
        422 => "Unprocessable Content",
        _ => "Service Unavailable",
    };
    let attachment = if kind == DOWNLOAD {
        "Content-Disposition: attachment; filename=\"xchplot2-android.apk\"\r\n"
    } else {
        ""
    };
    write!(stream,"HTTP/1.1 {status} {label}\r\nConnection: close\r\nContent-Type: {kind}\r\nContent-Length: {}\r\n{attachment}\
        Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\n\
        Content-Security-Policy: default-src 'none'; frame-ancestors 'none'; base-uri 'none'; img-src 'self'; \
        style-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; connect-src 'self'\r\n\r\n",data.len())?;
    stream.write_all(data)?;
    if status >= 400 {
        // The upload may still be arriving when we reject its headers.
        // Closing with unread data can reset the connection before the
        // browser sees the error. Send EOF first and bound the drain.
        stream.shutdown(Shutdown::Write)?;
        let deadline = Instant::now() + Duration::from_millis(100);
        let mut remaining = HEAD_LIMIT;
        let mut buf = [0; 1024];
        while remaining > 0 && Instant::now() < deadline {
            stream.set_read_timeout(Some(Duration::from_millis(50)))?;
            let limit = remaining.min(buf.len());
            match stream.read(&mut buf[..limit]) {
                Ok(0) | Err(_) => break,
                Ok(n) => remaining -= n,
            }
        }
    }
    Ok(())
}
fn send(stream: &mut TcpStream, value: &Value) -> io::Result<()> {
    reply(
        stream,
        200,
        "application/json",
        value.to_string().as_bytes(),
    )
}

fn desk(
    stream: &mut TcpStream,
    app: &Arc<App>,
    method: &str,
    path: &str,
    operator: bool,
) -> io::Result<()> {
    match (method, path) {
        ("GET", "/") => reply(stream, 200, HTML, include_bytes!("web/desk.html")),
        ("GET", "/desk.js") => reply(stream, 200, SCRIPT, include_bytes!("web/desk.js")),
        ("GET", "/desk.css") => reply(stream, 200, "text/css", include_bytes!("web/desk.css")),
        ("GET", "/qr.svg") => reply(stream, 200, "image/svg+xml", app.svg.as_bytes()),
        ("GET", "/state") => {
            let mut info = app.pool.dashboard(&app.engine);
            info["url"] = json!(app.url);
            info["digest"] = json!(app.apk.as_ref().map(|apk| &apk.digest));
            info["browser_available"] = json!(app.practice.size(18).is_some());
            info["browser"] = Value::Null;
            match &*app.browser.lock().unwrap() {
                BrowserCheck::Idle => (),
                BrowserCheck::Checking(k) => info["browser_checking"] = json!(k),
                BrowserCheck::Verified(done) => info["browser"] = done.clone(),
                BrowserCheck::Failed(error) => info["browser_error"] = json!(error),
            }
            send(stream, &info)
        }
        ("POST", _) if operator => match app.control(path.trim_start_matches('/')) {
            Ok(()) => reply(stream, 200, TEXT, b""),
            Err(error) => reply(stream, 409, TEXT, error.as_bytes()),
        },
        _ => reply(stream, 404, TEXT, b""),
    }
}

fn page(stream: &mut TcpStream, app: &App, path: &str) -> io::Result<()> {
    let (mime, data): (&str, &[u8]) = match path {
        "" => (HTML, include_bytes!("web/index.html")),
        "app.js" => (SCRIPT, include_bytes!("web/app.js")),
        "lending.js" => (SCRIPT, include_bytes!("web/lending.js")),
        "producer.js" => (SCRIPT, include_bytes!("web/producer.js")),
        "worker.js" => (SCRIPT, include_bytes!("web/worker.js")),
        "style.css" => ("text/css", include_bytes!("web/style.css")),
        "plotter.js" => (SCRIPT, include_bytes!("web/plotter.js")),
        "plotter.wasm" => ("application/wasm", include_bytes!("web/plotter.wasm")),
        "licenses.txt" => (TEXT, include_bytes!("web/licenses.txt")),
        "jobs" => {
            return send(
                stream,
                &json!({
                    "jobs": app.practice.jobs,
                    "check_timeout_ms": CHECK_TIMEOUT_MS,
                    "android": app.pool.info(),
                    "apk": app.apk.as_ref().map(|f| &f.digest)
                }),
            )
        }
        "xchplot2-android.apk" if app.apk.is_some() => (DOWNLOAD, &app.apk.as_ref().unwrap().data),
        _ => {
            return reply(
                stream,
                404,
                TEXT,
                b"Open the current link from the computer.",
            )
        }
    };
    reply(stream, 200, mime, data)
}

fn one<'a>(headers: &[httparse::Header<'a>], name: &str) -> Option<&'a str> {
    let mut fields = headers
        .iter()
        .filter(|field| field.name.eq_ignore_ascii_case(name));
    let value = std::str::from_utf8(fields.next()?.value).ok()?;
    if fields.next().is_some() {
        None
    } else {
        Some(value)
    }
}

// Browsers omit the default HTTP port from links, Host and Origin.
pub(super) fn authority(listener: &str) -> &str {
    listener.strip_suffix(":80").unwrap_or(listener)
}

fn matches_host(value: Option<&str>, listener: &str) -> bool {
    value == Some(listener) || value == Some(authority(listener))
}

fn read(
    stream: &mut TcpStream,
    app: &App,
    deadline: Instant,
    buffer: &mut [u8],
) -> io::Result<usize> {
    loop {
        if app.engine.closing() || Instant::now() >= deadline {
            return Err(io::ErrorKind::TimedOut.into());
        }
        match stream.read(buffer) {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock
                        | io::ErrorKind::TimedOut
                        | io::ErrorKind::Interrupted
                ) =>
            {
                continue
            }
            other => return other,
        }
    }
}

fn upload(stream: &mut TcpStream, app: &App, initial: &[u8], len: usize) -> io::Result<Vec<u8>> {
    let mut data = vec![0; len];
    data[..initial.len()].copy_from_slice(initial);
    let mut offset = initial.len();
    let deadline = Instant::now() + Duration::from_secs(UPLOAD_SECONDS);
    while offset < len {
        offset += read(stream, app, deadline, &mut data[offset..])?;
    }
    Ok(data)
}

fn lend(
    stream: &mut TcpStream,
    app: &App,
    action: &str,
    headers: &[httparse::Header<'_>],
    initial: &[u8],
) -> io::Result<()> {
    // Check the exact length and the live assignment before allocating
    // a body. Only a desktop-selected broker can receive work.
    let Some(len) = one(headers, "Content-Length")
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|n| initial.len() <= *n && *n <= MAX_FRAME)
    else {
        return reply(stream, 400, TEXT, b"Unexpected upload size.");
    };
    if len == 0 && matches!(action, "small" | "full") {
        return match app.pool.lend(&app.engine, action == "full") {
            Ok(token) => send(stream, &json!({"token":token})),
            Err(e) => reply(stream, 409, TEXT, e.as_bytes()),
        };
    }
    let session = match app.pool.lending.client(one(headers, "X-Lending")) {
        Ok(session) => session,
        Err(e) => return reply(stream, 403, TEXT, e.as_bytes()),
    };
    if len == 0 {
        return match action {
            "status" => send(stream, &session.status(false)),
            "stop" => {
                session.stop(None);
                reply(stream, 200, TEXT, b"")
            }
            _ => reply(stream, 404, TEXT, b"Unknown browser action."),
        };
    }
    let Some((job, seq)) = action
        .split_once('/')
        .and_then(|(job, seq)| Some((job.parse::<u64>().ok()?, seq.parse::<u32>().ok()?)))
    else {
        return reply(stream, 400, TEXT, b"Invalid browser transfer.");
    };
    if len < 12 || !len.is_multiple_of(4) || !session.accepts(job, seq) {
        return reply(stream, 409, TEXT, b"Check the current browser assignment.");
    }
    let packet = upload(stream, app, initial, len)?;
    match session.upload(job, seq, packet) {
        Ok(()) => reply(stream, 200, TEXT, b""),
        Err(e) => reply(stream, 409, TEXT, e.as_bytes()),
    }
}

fn serve_one(mut stream: TcpStream, app: &Arc<App>, local: bool, host: &str) -> io::Result<()> {
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(Duration::from_millis(500)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;
    let deadline = Instant::now() + Duration::from_secs(6);
    let mut head = [0; HEAD_LIMIT];
    let mut used = 0;
    let end = loop {
        if used == head.len() {
            return reply(&mut stream, 400, TEXT, b"");
        }
        let from = used.saturating_sub(3);
        used += read(&mut stream, app, deadline, &mut head[used..])?;
        if let Some(end) = head[from..used].windows(4).position(|v| v == b"\r\n\r\n") {
            break from + end + 4;
        }
    };
    let mut headers = [httparse::EMPTY_HEADER; 64];
    let mut req = httparse::Request::new(&mut headers);
    if !matches!(req.parse(&head[..end]), Ok(httparse::Status::Complete(_)))
        || !matches_host(one(req.headers, "Host"), host)
        || req
            .headers
            .iter()
            .any(|h| h.name.eq_ignore_ascii_case("Transfer-Encoding"))
    {
        return reply(&mut stream, 400, TEXT, b"");
    }
    let method = req.method.unwrap_or_default();
    let path = req.path.unwrap_or_default();
    let origin = one(req.headers, "Origin").and_then(|s| s.strip_prefix("http://"));
    if method == "POST" && !matches_host(origin, host) {
        return reply(&mut stream, 403, TEXT, b"");
    }
    let Some(route) = path.strip_prefix(&app.prefix) else {
        if local {
            // A tab left open after Ctrl+C must not control a new lab on the same port.
            let operator = one(req.headers, "X-Switchboard") == Some(app.url.as_str());
            return desk(&mut stream, app, method, path, operator);
        }
        return reply(&mut stream, 404, TEXT, b"");
    };
    if method == "GET" {
        return page(&mut stream, app, route);
    }
    if method != "POST" || one(req.headers, "Content-Type") != Some("application/octet-stream") {
        return reply(&mut stream, 403, TEXT, b"");
    }
    if let Some(action) = route.strip_prefix("lend/") {
        return lend(&mut stream, app, action, req.headers, &head[end..used]);
    }
    let Some(k) = route
        .strip_prefix("verify/")
        .and_then(|v| v.parse::<u8>().ok())
    else {
        return reply(&mut stream, 404, TEXT, b"");
    };
    let Some(len) = app.practice.size(k) else {
        return reply(&mut stream, 404, TEXT, b"");
    };
    if one(req.headers, "Content-Length") != Some(len.to_string().as_str()) || used - end > len {
        return reply(
            &mut stream,
            400,
            TEXT,
            b"Unexpected file size. Reload the phone page.",
        );
    }
    let _guard = match app.reserve() {
        Ok(guard) => guard,
        Err(e) => return reply(&mut stream, 409, TEXT, e.as_bytes()),
    };
    *app.browser.lock().unwrap() = BrowserCheck::Checking(k);
    let elapsed = one(req.headers, "X-Plot-Ms")
        .and_then(|ms| ms.parse::<u32>().ok())
        .filter(|n| *n <= 900000);
    let data = upload(&mut stream, app, &head[end..used], len).inspect_err(|_| {
        *app.browser.lock().unwrap() = BrowserCheck::Failed(
            "Upload stopped. Check your connection and keep the tab visible when you retry.".into(),
        );
    })?;
    match app.practice.verify(&app.engine, k, &data, elapsed) {
        Ok(done) => {
            *app.browser.lock().unwrap() = BrowserCheck::Verified(done.clone());
            send(&mut stream, &done)
        }
        Err(error) => {
            *app.browser.lock().unwrap() = BrowserCheck::Failed(error.clone());
            reply(&mut stream, 422, TEXT, error.as_bytes())
        }
    }
}

fn accepts_peer(listener: IpAddr, peer: IpAddr) -> bool {
    match (listener, peer) {
        (IpAddr::V4(LOCAL), IpAddr::V4(LOCAL)) => true,
        (IpAddr::V4(LOCAL), _) => false,
        (IpAddr::V4(page), IpAddr::V4(ip)) => {
            ip.is_private() || (super::shared(page) && super::shared(ip))
        }
        _ => false,
    }
}

pub(super) fn serve(lan: TcpListener, local: Option<TcpListener>, app: Arc<App>) -> Result<()> {
    let mut listeners = vec![lan];
    listeners.extend(local);
    // A small fixed number of connections per interface keeps a slow upload
    // from consuming unbounded threads or blocking the computer's controls.
    for listener in &listeners {
        listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    }
    let result = thread::scope(|scope| {
        for listener in &listeners {
            let addr = listener.local_addr().unwrap();
            let operator = addr.ip() == LOCAL;
            for _ in 0..if operator { 3 } else { 4 } {
                let app = &app;
                if let Err(e) = thread::Builder::new().spawn_scoped(scope, move || {
                    while !app.engine.closing() {
                        match listener.accept() {
                            Ok((stream, peer)) if accepts_peer(addr.ip(), peer.ip()) => {
                                let _ = serve_one(stream, app, operator, &addr.to_string());
                            }
                            Ok(_) => (),
                            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                                thread::sleep(Duration::from_millis(35))
                            }
                            Err(e)
                                if matches!(
                                    e.kind(),
                                    io::ErrorKind::ConnectionAborted | io::ErrorKind::Interrupted
                                ) => {}
                            Err(e) => {
                                eprintln!("[phone] Check your private network connection. {e}");
                                app.engine.stop.store(true, Ordering::Relaxed);
                            }
                        }
                    }
                }) {
                    // Release any listeners already running before the scope joins them.
                    app.engine.stop.store(true, Ordering::Relaxed);
                    return Err(format!("Could not start the phone server. {e}"));
                }
            }
        }
        Ok(())
    });
    app.pool.lending.shutdown();
    let task = app.task.lock().unwrap().take();
    if let Some(task) = task {
        let _ = task.join();
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_peers_need_a_shared_page_and_cannot_use_the_owner_listener() {
        let local = IpAddr::V4(LOCAL);
        let vpn = "100.80.0.3".parse().unwrap();
        let phone = "100.80.0.4".parse().unwrap();
        let lan = "192.168.1.25".parse().unwrap();
        let public = "203.0.113.1".parse().unwrap();
        assert!(accepts_peer(local, local));
        assert!(accepts_peer(vpn, phone));
        assert!(accepts_peer(lan, lan));
        assert!(!accepts_peer(lan, phone));
        assert!(!accepts_peer(local, phone));
        assert!(!accepts_peer(local, lan));
        assert!(!accepts_peer(local, public));
        assert!(!accepts_peer(vpn, public));
        assert!(!accepts_peer(lan, public));
    }

    #[test]
    fn rejection_reaches_client_with_unread_upload() -> io::Result<()> {
        let server = TcpListener::bind("127.0.0.1:0")?;
        let mut client = TcpStream::connect(server.local_addr()?)?;
        client.set_read_timeout(Some(Duration::from_secs(2)))?;
        let (mut stream, _) = server.accept()?;
        client.write_all(b"short")?;
        let task = thread::spawn(move || reply(&mut stream, 400, TEXT, b"Unexpected file size"));
        let mut response = String::new();
        client.read_to_string(&mut response)?;
        drop(client);
        task.join().unwrap()?;
        assert!(response.starts_with("HTTP/1.1 400 "));
        assert!(response.ends_with("\r\n\r\nUnexpected file size"));
        Ok(())
    }

    #[test]
    fn only_the_default_http_port_can_be_omitted() {
        assert_eq!(authority("192.168.1.20:80"), "192.168.1.20");
        assert_eq!(authority("127.0.0.1:18447"), "127.0.0.1:18447");
        assert!(matches_host(Some("127.0.0.1"), "127.0.0.1:80"));
        assert!(matches_host(Some("127.0.0.1:80"), "127.0.0.1:80"));
        assert!(!matches_host(Some("127.0.0.1"), "127.0.0.1:18447"));
        assert!(!matches_host(Some("192.168.1.20"), "127.0.0.1:80"));
        assert!(!matches_host(None, "127.0.0.1:80"));
    }

    #[test]
    fn duplicate_headers_are_not_authority() {
        let header = httparse::Header {
            name: "Host",
            value: b"127.0.0.1:18447",
        };
        assert_eq!(one(&[header], "host"), Some("127.0.0.1:18447"));
        assert_eq!(one(&[header, header], "Host"), None);
    }
}
