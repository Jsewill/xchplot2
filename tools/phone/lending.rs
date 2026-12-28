//! A single foreground tab lends a CPU lane. Pool identity, approval and
//! delivery stay with WorkerService. Only an assigned plot ID and bounded
//! sorted windows cross the private browser link.
use super::checks::Engine;
use super::{hex, nonce, Result};
use crate::desktop::{BrowserCallbacks, BrowserWorker};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::ffi::{c_char, c_void, CStr, CString};
use std::net::Ipv4Addr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

// See BrowserFragments.hpp. One delta per row, at most two extra words for
// each escape. Even a stalled native receiver holds at most one frame.
pub(super) const MAX_FRAME: usize = (2 + 3 * (1 << 18)) * 4;
const HEARTBEAT: Duration = Duration::from_secs(30);
const CLOSED: &str = "The computer ended this session. Tap Start lending to reconnect.";
const STALE: &str = "This member is no longer assigned to this browser.";

struct Assignment {
    id: u64,
    k: u8,
    strength: u8,
    plot: String,
    next: u32,
    previous: [u8; 32],
    packet: Option<Vec<u8>>,
    bytes: u64,
}

struct State {
    seen: Instant,
    stopped: bool,
    error: Option<String>,
    pool: String,
    request: String,
    code: String,
    instance: String,
    connected: bool,
    waiting: String,
    serial: u64,
    task: Option<Assignment>,
    sent: u64,
    uploaded_bytes: u64,
    failed: u64,
    transferring: bool,
}

impl State {
    fn active(&self) -> bool {
        !self.stopped && self.error.is_none() && self.seen.elapsed() < HEARTBEAT
    }
}

pub(super) struct Session {
    token: String,
    full_size: bool,
    state: Mutex<State>,
    ready: Condvar,
    cancel_check: Arc<AtomicBool>,
}

impl Session {
    fn new(full_size: bool) -> Result<Self> {
        Ok(Self {
            token: nonce(16)?,
            full_size,
            state: Mutex::new(State {
                seen: Instant::now(),
                stopped: false,
                error: None,
                pool: String::new(),
                request: String::new(),
                code: String::new(),
                instance: String::new(),
                connected: false,
                waiting: String::new(),
                serial: 0,
                task: None,
                sent: 0,
                uploaded_bytes: 0,
                failed: 0,
                transferring: false,
            }),
            ready: Condvar::new(),
            cancel_check: Arc::default(),
        })
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn active(&self) -> bool {
        self.lock().active()
    }

    // Only the disposable test pool starts checks. A tab leaving a regular
    // pool withdraws its own assignment without cancelling the plotting job.
    pub fn start_check(&self) -> Result<Arc<AtomicBool>> {
        let state = self.lock();
        if !state.active() {
            return Err(CLOSED.into());
        }
        self.cancel_check.store(false, Ordering::Relaxed);
        Ok(self.cancel_check.clone())
    }

    pub fn stop(&self, error: Option<String>) {
        let mut s = self.lock();
        s.stopped = true;
        self.cancel_check.store(true, Ordering::Relaxed);
        if s.error.is_none() {
            s.error = error;
        }
        s.task = None;
        s.code.clear();
        s.request.clear();
        s.connected = false;
        s.transferring = false;
        self.ready.notify_all();
    }

    // Only the owning tab keeps the worker alive. Reloading the computer's
    // dashboard cannot keep an abandoned assignment or renew a phone lease.
    pub fn status(&self, operator: bool) -> Value {
        let mut s = self.lock();
        let active = s.active();
        if active && !operator {
            s.seen = Instant::now();
        }
        let mut info = json!({
            "active":active, "full":self.full_size, "connected":active && s.connected, "sent":s.sent,
            "pool":s.pool.get(..12), "request":s.request, "error":s.error,
            "failed":s.failed, "sending":s.transferring, "needs_code":!s.code.is_empty(),
            "waiting":s.waiting, "uploaded_bytes":s.uploaded_bytes
        });
        if operator && active {
            info["code"] = json!(s.code);
        }
        if let Some(task) = s.task.as_ref().filter(|_| active) {
            info["task"] =
                json!({"id":task.id,"k":task.k,"strength":task.strength,"bytes":task.bytes});
            if !operator {
                info["task"]["plot"] = json!(task.plot);
            }
        }
        info
    }

    pub fn accepts(&self, job: u64, seq: u32) -> bool {
        let s = self.lock();
        s.active()
            && s.task.as_ref().is_some_and(|t| {
                t.id == job && (seq == t.next || seq.checked_add(1) == Some(t.next))
            })
    }

    pub fn upload(&self, job: u64, seq: u32, data: Vec<u8>) -> Result<()> {
        if !(12..=MAX_FRAME).contains(&data.len()) || !data.len().is_multiple_of(4) {
            return Err("Invalid plot frame size. Restart lending.".into());
        }
        let digest: [u8; 32] = Sha256::digest(&data).into();
        let mut s = self.lock();
        let until = Instant::now() + Duration::from_secs(5);
        loop {
            if !s.active() {
                return Err(CLOSED.into());
            }
            let task = s.task.as_mut().filter(|t| t.id == job).ok_or(STALE)?;
            // If Wi-Fi lost our reply, only an exact replay of the previous
            // frame can succeed. Never append it to the member twice.
            if seq.checked_add(1) == Some(task.next) && digest == task.previous {
                return Ok(());
            }
            if seq != task.next {
                return Err("Unexpected plot frame. Restart lending.".into());
            }
            if task.packet.is_none() {
                task.next = task.next.checked_add(1).ok_or(STALE)?;
                task.previous = digest;
                let bytes = data.len() as u64;
                task.bytes += bytes;
                task.packet = Some(data);
                s.uploaded_bytes += bytes;
                s.seen = Instant::now();
                self.ready.notify_all();
                return Ok(());
            }
            let remaining = until.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err("The computer is busy. Retry this member.".into());
            }
            s = self
                .ready
                .wait_timeout(s, remaining)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }

    fn run(
        &self,
        worker: BrowserWorker,
        directory: &CStr,
        broker: &CStr,
        expected: &CStr,
        source: &CStr,
    ) {
        // WorkerService joins its service threads before returning. The
        // caller holds this Session and the strings for the entire call.
        let bridge = BrowserCallbacks {
            context: std::ptr::from_ref(self).cast_mut().cast(),
            active,
            pending,
            progress,
            begin,
            read,
            finish,
            error,
        };
        unsafe {
            worker(
                &bridge,
                directory.as_ptr(),
                broker.as_ptr(),
                expected.as_ptr(),
                source.as_ptr(),
                self.full_size,
            )
        };
        self.stop(None);
    }
}

// All pointers are borrowed only during a synchronous native callback.
// In particular, the HTTP threads never see the native receive buffer.
unsafe fn session<'a>(ctx: *mut c_void) -> &'a Session {
    unsafe { &*ctx.cast::<Session>() }
}
unsafe fn string(s: *const c_char) -> String {
    unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
}
unsafe extern "C" fn active(ctx: *mut c_void) -> bool {
    session(ctx).active()
}
unsafe extern "C" fn pending(
    ctx: *mut c_void,
    pool: *const c_char,
    request: *const c_char,
    code: *const c_char,
) {
    let mut s = session(ctx).lock();
    if !s.active() {
        return;
    }
    s.pool = string(pool);
    s.request = string(request);
    s.code = string(code);
}
unsafe extern "C" fn progress(
    ctx: *mut c_void,
    instance: *const c_char,
    connected: bool,
    sent: u64,
    failed: u64,
    waiting: *const c_char,
) {
    let mut s = session(ctx).lock();
    if !s.active() {
        return;
    }
    s.request.clear();
    s.code.clear();
    s.instance = string(instance);
    s.connected = connected;
    s.waiting = string(waiting);
    if s.sent != sent || s.failed != failed {
        s.transferring = false;
    }
    s.sent = sent;
    s.failed = failed;
}
unsafe extern "C" fn begin(ctx: *mut c_void, k: u8, strength: u8, id: *const u8) -> bool {
    let worker = session(ctx);
    let mut s = worker.lock();
    if !s.active() || s.task.is_some() || (!worker.full_size && k > 22) {
        return false;
    }
    s.serial += 1;
    s.transferring = false;
    s.task = Some(Assignment {
        id: s.serial,
        k,
        strength,
        plot: hex(unsafe { std::slice::from_raw_parts(id, 32) }),
        next: 0,
        previous: [0; 32],
        packet: None,
        bytes: 0,
    });
    true
}
unsafe extern "C" fn read(ctx: *mut c_void, dest: *mut u8, capacity: usize) -> usize {
    let worker = session(ctx);
    let s = worker.lock();
    let (mut s, _) = worker
        .ready
        .wait_timeout_while(s, Duration::from_millis(200), |s| {
            s.active() && s.task.as_ref().is_some_and(|t| t.packet.is_none())
        })
        .unwrap_or_else(|e| e.into_inner());
    if !s.active() {
        return usize::MAX;
    }
    let Some(task) = s.task.as_mut() else {
        return usize::MAX;
    };
    let Some(data) = task.packet.take() else {
        return 0;
    };
    worker.ready.notify_all();
    if data.len() > capacity {
        return usize::MAX;
    }
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), dest, data.len()) };
    data.len()
}
unsafe extern "C" fn finish(ctx: *mut c_void, complete: bool) {
    let worker = session(ctx);
    let mut s = worker.lock();
    s.task = None;
    s.transferring = complete && s.active();
    worker.ready.notify_all();
}
unsafe extern "C" fn error(ctx: *mut c_void, message: *const c_char) {
    let worker = session(ctx);
    if worker.active() {
        worker.stop(Some(string(message)));
    }
}

struct Run {
    session: Arc<Session>,
    thread: JoinHandle<()>,
}

pub(super) struct Lending {
    worker: Option<BrowserWorker>,
    run: Mutex<Option<Run>>,
}

impl Lending {
    pub fn new(worker: Option<BrowserWorker>) -> Self {
        Self {
            worker,
            run: Mutex::new(None),
        }
    }

    pub fn enabled(&self) -> bool {
        self.worker.is_some()
    }

    pub fn start(
        &self,
        engine: &Engine,
        broker: &str,
        expected: &str,
        source: Ipv4Addr,
        full_size: bool,
    ) -> Result<String> {
        let worker = self
            .worker
            .ok_or("This build only supports browser practice.")?;
        let mut run = self.run.lock().unwrap();
        if let Some(previous) = run.as_ref() {
            if !previous.thread.is_finished() && previous.session.active() {
                return Err("A browser is already connected. Stop lending there first or wait for the computer to disconnect it.".into());
            }
        }
        if let Some(previous) = run.take() {
            previous.session.stop(None);
            let _ = previous.thread.join();
        }
        let work = engine.work()?;
        let directory = work.path().join("worker");
        let directory = CString::new(
            directory
                .to_str()
                .ok_or("Use a UTF-8 temporary directory.")?,
        )
        .map_err(|e| e.to_string())?;
        let broker = CString::new(broker).map_err(|e| e.to_string())?;
        let expected = CString::new(expected).map_err(|e| e.to_string())?;
        let source = CString::new(source.to_string()).map_err(|e| e.to_string())?;
        let session = Arc::new(Session::new(full_size)?);
        let token = session.token.clone();
        let task = Arc::clone(&session);
        let thread = thread::Builder::new()
            .spawn(move || {
                task.run(worker, &directory, &broker, &expected, &source);
                drop(work);
            })
            .map_err(|e| format!("Cannot start the browser worker. {e}"))?;
        *run = Some(Run { session, thread });
        Ok(token)
    }

    pub fn client(&self, token: Option<&str>) -> Result<Arc<Session>> {
        self.run
            .lock()
            .unwrap()
            .as_ref()
            .filter(|r| Some(r.session.token.as_str()) == token)
            .map(|r| r.session.clone())
            .ok_or_else(|| CLOSED.into())
    }

    pub fn dashboard(&self) -> Option<Value> {
        self.run
            .lock()
            .unwrap()
            .as_ref()
            .map(|r| r.session.status(true))
    }

    pub fn for_worker(&self, instance: &str) -> Option<Arc<Session>> {
        self.run
            .lock()
            .unwrap()
            .as_ref()
            .filter(|r| !instance.is_empty() && r.session.lock().instance == instance)
            .map(|r| r.session.clone())
    }

    pub fn stop(&self) {
        if let Some(run) = self.run.lock().unwrap().as_ref() {
            run.session.stop(None);
        }
    }

    pub fn shutdown(&self) {
        if let Some(run) = self.run.lock().unwrap().take() {
            run.session.stop(None);
            let _ = run.thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn context(session: &Session) -> *mut c_void {
        std::ptr::from_ref(session).cast_mut().cast()
    }

    #[test]
    fn a_lost_tab_cancels_only_its_own_check() {
        let session = Arc::new(Session::new(false).unwrap());
        let lending = Lending::new(None);
        *lending.run.lock().unwrap() = Some(Run {
            session: session.clone(),
            thread: thread::spawn(|| {}),
        });
        assert!(lending.for_worker("").is_none());
        session.lock().instance = "browser".into();
        assert!(lending.for_worker("android").is_none());
        let tab = lending.for_worker("browser").unwrap();
        let cancel = tab.start_check().unwrap();
        cancel.store(true, Ordering::Relaxed);
        let retry = tab.start_check().unwrap();
        assert!(!retry.load(Ordering::Relaxed));
        lending.stop();
        assert!(retry.load(Ordering::Relaxed));
        assert!(tab.start_check().is_err());
        lending.shutdown();
    }

    #[test]
    fn only_the_owning_tab_can_see_its_assignment_and_keep_it_active() {
        let s = Session::new(false).unwrap();
        let ctx = context(&s);
        let id = [0xabu8; 32];
        unsafe {
            pending(
                ctx,
                c"0123456789abcdef".as_ptr(),
                c"112233445566".as_ptr(),
                c"123456".as_ptr(),
            );
            assert_eq!(s.status(true)["code"], "123456");
            assert_eq!(s.status(false)["needs_code"], true);
            assert!(s.status(false).get("code").is_none());
            progress(ctx, c"worker".as_ptr(), true, 0, 0, c"Paused".as_ptr());
            assert_eq!(s.status(false)["waiting"], "Paused");
            assert_eq!(s.status(false)["needs_code"], false);
            progress(ctx, c"worker".as_ptr(), true, 0, 0, c"".as_ptr());
            assert_eq!(s.status(false)["waiting"], "");
            assert!(!begin(ctx, 28, 2, id.as_ptr()));
            assert!(begin(ctx, 22, 2, id.as_ptr()));
            assert!(!begin(ctx, 18, 2, id.as_ptr()));
        }
        assert_eq!(s.status(false)["task"]["plot"], hex(&id));
        assert!(s.status(true)["task"].get("plot").is_none());
        let seen = Instant::now() - HEARTBEAT;
        s.lock().seen = seen;
        assert_eq!(s.status(true)["active"], false);
        assert_eq!(s.status(false)["active"], false);
        assert_eq!(s.lock().seen, seen);
        assert!(!s.accepts(1, 0));
        assert!(s.upload(1, 0, vec![0; 12]).is_err());
    }

    #[test]
    fn bounded_frames_are_ordered_and_an_exact_retry_is_idempotent() {
        let s = Session::new(true).unwrap();
        let ctx = context(&s);
        let id = [1u8; 32];
        assert!(unsafe { begin(ctx, 28, 2, id.as_ptr()) });
        let packet = vec![9; 12];
        assert!(s.upload(1, 0, vec![0; 11]).is_err());
        assert!(s.upload(1, 0, vec![0; MAX_FRAME + 4]).is_err());
        assert!(s.upload(1, 1, packet.clone()).is_err());
        assert!(!s.accepts(2, 0));
        s.upload(1, 0, packet.clone()).unwrap();
        s.upload(1, 0, packet.clone()).unwrap();
        assert!(s.upload(1, 0, vec![8; 12]).is_err());
        let mut copy = [0; 12];
        assert_eq!(unsafe { read(ctx, copy.as_mut_ptr(), copy.len()) }, 12);
        assert_eq!(packet, copy);
        s.upload(1, 0, packet.clone()).unwrap();
        assert!(s.lock().task.as_ref().unwrap().packet.is_none());
        assert_eq!(s.status(true)["task"]["bytes"], 12);
        assert_eq!(s.status(true)["uploaded_bytes"], 12);
        assert_eq!(s.status(false)["uploaded_bytes"], 12);
        unsafe {
            finish(ctx, true);
        }
        assert_eq!(s.status(true)["sending"], true);
        assert!(s.upload(1, 0, packet.clone()).is_err());
        unsafe {
            progress(ctx, c"worker".as_ptr(), true, 1, 0, c"".as_ptr());
            assert_eq!(s.status(true)["sending"], false);
            assert!(begin(ctx, 28, 3, id.as_ptr()));
        }
        assert!(s.upload(1, 1, packet.clone()).is_err());
        s.upload(2, 0, packet).unwrap();
        s.stop(None);
        assert_eq!(s.status(true)["uploaded_bytes"], 24);
        assert_eq!(
            unsafe { read(ctx, copy.as_mut_ptr(), copy.len()) },
            usize::MAX
        );
        assert_eq!(s.status(false)["active"], false);
        assert_eq!(s.status(false)["sent"], 1);
    }
}
