//! Serve only embedded assets and a bounded, same-origin practice upload.
//! The operator's controls exist exclusively on the loopback listener.
use super::{
    android::Pool,
    checks::{Engine, Practice},
    AppFile, Result, LOCAL,
};
use serde_json::{json, Value};
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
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

pub(super) struct App {
    pool: Pool,
    practice: Practice,
    apk: Option<AppFile>,
    prefix: String,
    url: String,
    svg: String,
    last: Mutex<Value>,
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
            last: Mutex::new(Value::Null),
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
            self.pool.cancel.store(true, Ordering::Relaxed);
            return Ok(());
        }
        let check = self.reserve()?;
        let (name, id) = action.split_once('/').ok_or("Unknown control.")?;
        match name {
            "approve" | "deny" => self.pool.decide(&self.engine, name, id),
            "test" => {
                let k = id.parse().map_err(|_| "Choose k18, k22 or k28.")?;
                let before = self.pool.begin(&self.engine, k)?;
                let task = thread::Builder::new()
                    .spawn(move || {
                        let app = &check.0;
                        app.pool.complete(&app.engine, k, before);
                        drop(check);
                    })
                    .map_err(|e| format!("Could not start the phone check. {e}"))?;
                *self.task.lock().unwrap() = Some(task);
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
    stream.write_all(data)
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
            let mut info = app.pool.dashboard(&app.engine).unwrap_or_else(|e| {
                let mut state = app.pool.info();
                state["managed"] = json!(false);
                state["note"] = json!(e);
                state
            });
            info["url"] = json!(app.url);
            info["digest"] = json!(app.apk.as_ref().map(|apk| &apk.digest));
            info["browser"] = app.last.lock().unwrap().clone();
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
        "worker.js" => (SCRIPT, include_bytes!("web/worker.js")),
        "style.css" => ("text/css", include_bytes!("web/style.css")),
        "plotter.js" => (SCRIPT, include_bytes!("web/plotter.js")),
        "plotter.wasm" => ("application/wasm", include_bytes!("web/plotter.wasm")),
        "licenses.txt" => (TEXT, include_bytes!("web/licenses.txt")),
        "jobs" => {
            return send(
                stream,
                &json!({"jobs":app.practice.jobs,"android":app.pool.info(),"apk":app.apk.as_ref().map(|f|&f.digest)}),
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
        || one(req.headers, "Host") != Some(host)
        || req
            .headers
            .iter()
            .any(|h| h.name.eq_ignore_ascii_case("Transfer-Encoding"))
    {
        return reply(&mut stream, 400, TEXT, b"");
    }
    let method = req.method.unwrap_or_default();
    let path = req.path.unwrap_or_default();
    if method == "POST" && one(req.headers, "Origin") != Some(format!("http://{host}").as_str()) {
        return reply(&mut stream, 403, TEXT, b"");
    }
    let Some(route) = path.strip_prefix(&app.prefix) else {
        if local {
            let operator = one(req.headers, "X-Switchboard") == Some("local");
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
    let elapsed = one(req.headers, "X-Plot-Ms")
        .and_then(|ms| ms.parse::<u32>().ok())
        .filter(|n| *n <= 900000);
    let mut data = vec![0; len];
    data[..used - end].copy_from_slice(&head[end..used]);
    let mut offset = used - end;
    let deadline = Instant::now() + Duration::from_secs(60);
    while offset < len {
        offset += read(&mut stream, app, deadline, &mut data[offset..])?;
    }
    match app.practice.verify(&app.engine, k, &data, elapsed) {
        Ok(done) => {
            *app.last.lock().unwrap() = done.clone();
            send(&mut stream, &done)
        }
        Err(error) => reply(&mut stream, 422, TEXT, error.as_bytes()),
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
    thread::scope(|scope| {
        for listener in &listeners {
            let addr = listener.local_addr().unwrap();
            let operator = addr.ip() == LOCAL;
            for _ in 0..if operator { 3 } else { 4 } {
                let app = &app;
                scope.spawn(move || {
                    while !app.engine.closing() {
                        match listener.accept() {
                            Ok((stream, peer)) if !operator || peer.ip() == LOCAL => {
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
                                eprintln!("[phone] Check your LAN connection. {e}");
                                app.engine.stop.store(true, Ordering::Relaxed);
                            }
                        }
                    }
                });
            }
        }
    });
    let task = app.task.lock().unwrap().take();
    if let Some(task) = task {
        let _ = task.join();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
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
