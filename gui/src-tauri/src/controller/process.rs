//! One backend per extracted package. Keep pipes drained even after all views close.
use super::{
    command::{reports, Launch},
    progress::{Orders, Progress, Records},
};
use crate::Result;
use serde_json::Value;
use std::{
    collections::VecDeque,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};

const TEXT_BYTES: usize = 96 * 1024;
const REPORT_BYTES: usize = 4 * 1024 * 1024;

pub fn engine_at(folder: &Path) -> Result<PathBuf> {
    for name in ["xchplot2", "xchplot2-cuda"] {
        let path = folder.join(format!("{}{}", name, std::env::consts::EXE_SUFFIX));
        if path.is_file() {
            return Ok(path);
        }
    }
    Err("The plotter is missing from this package. Extract the whole xchplot2 archive together, including the command-line program, then reopen the app.".into())
}

fn program(engine: &Path) -> Command {
    let mut command = Command::new(engine);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    }
    command.stdin(Stdio::null());
    command
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct Engine {
    #[serde(skip)]
    pub path: PathBuf,
    pub version: String,
    pub revision: String,
    pub gpu_build: String,
    pub group_commands: bool,
    pub tiers: String,
}

pub(super) fn inspect(folder: &Path) -> Result<Engine> {
    let path = engine_at(folder)?;
    let output=program(&path).args(["--version","--json"]).output()
        .map_err(|e|format!("Cannot open the plotter included with this app. Extract all files and check permissions. {e}"))?;
    if !output.status.success() {
        return Err(format!("The plotter failed its startup check. Keep the extracted package together and check runtime dependencies. {}",String::from_utf8_lossy(&output.stderr[..output.stderr.len().min(800)])));
    }
    let mut engine: Engine = serde_json::from_slice(&output.stdout).map_err(|_| {
        "The plotter does not support this app. Extract the app and plotter from the same archive."
    })?;
    if engine.version != env!("CARGO_PKG_VERSION") {
        return Err(format!(
            "This app needs xchplot2 {}. The plotter is {}. Extract the matching package.",
            env!("CARGO_PKG_VERSION"),
            engine.version
        ));
    }
    engine.path = path;
    Ok(engine)
}

#[derive(Default)]
struct Buffer {
    data: VecDeque<u8>,
    omitted: bool,
    partial: bool,
    unread: bool,
}
impl Buffer {
    fn append(&mut self, bytes: &[u8], max: usize) {
        let drop = (self.data.len() + bytes.len()).saturating_sub(max);
        if drop != 0 {
            self.omitted = true;
            let last = if drop <= self.data.len() {
                self.data[drop - 1]
            } else {
                bytes[drop - self.data.len() - 1]
            };
            self.partial = last != b'\n';
        }
        self.data.drain(..drop.min(self.data.len()));
        self.data.extend(&bytes[bytes.len().saturating_sub(max)..]);
        self.unread = true;
    }
    fn reports(&mut self) -> Vec<Value> {
        let data = self.data.make_contiguous();
        // A clipped line can end in valid JSON. Only whole engine reports
        // may supply an approval, job identity or control scope.
        if self.partial {
            let Some(end) = data.iter().position(|&b| b == b'\n') else {
                return vec![];
            };
            return reports(&data[end + 1..]);
        }
        reports(data)
    }
    fn string(&mut self) -> String {
        let text = String::from_utf8_lossy(self.data.make_contiguous());
        if self.omitted {
            format!("… Earlier output omitted.\n{text}")
        } else {
            text.into_owned()
        }
    }
}

// A watch emits independent newline-delimited status snapshots. Assemble
// the next line privately so a partial write never replaces a complete one.
#[derive(Default)]
struct Watch {
    line: VecDeque<u8>,
    oversized: bool,
}
impl Watch {
    fn push(&mut self, bytes: &[u8], stream: &Output) {
        for chunk in bytes.split_inclusive(|&b| b == b'\n') {
            self.oversized |= self.line.len() + chunk.len() > REPORT_BYTES;
            if !self.oversized {
                self.line.extend(chunk);
            }
            if chunk.last() != Some(&b'\n') {
                continue;
            }
            if !self.oversized && self.line.iter().all(u8::is_ascii_whitespace) {
                self.line.clear();
                continue;
            }
            let mut out = stream.out.lock().unwrap();
            if self.oversized {
                // Never parse a truncated suffix as an independent report.
                *out = Buffer {
                    omitted: true,
                    ..Default::default()
                };
                self.line = VecDeque::new();
                self.oversized = false;
            } else {
                std::mem::swap(&mut out.data, &mut self.line);
                self.line.clear();
                if self.line.capacity() > TEXT_BYTES.max(4 * out.data.len()) {
                    self.line = VecDeque::new();
                }
                out.omitted = false;
                out.unread = true;
            }
            stream.changed.store(true, Ordering::Release);
        }
    }
}

#[derive(Default)]
pub struct Output {
    pub(super) progress: Mutex<Progress>,
    pub(super) orders: Mutex<Orders>,
    out: Mutex<Buffer>,
    err: Mutex<Buffer>,
    watch: bool,
    pub stop: AtomicBool,
    pub changed: AtomicBool,
}
impl Output {
    pub(super) fn new(watch: bool) -> Self {
        Self {
            watch,
            ..Default::default()
        }
    }
    pub fn details(&self, json: bool) -> Value {
        let mut out = self.out.lock().unwrap();
        let diagnostic = self.err.lock().unwrap().string();
        let mut messages = if json { out.reports() } else { vec![] };
        let orders = self.orders.lock().unwrap();
        messages.extend(orders.reports());
        let mut details = serde_json::json!({
            "output":if json{String::new()}else{out.string()},
            "diagnostic":diagnostic,
            "limited":out.omitted || orders.limited || self.progress.lock().unwrap().archived(),
        });
        details["messages"] = Value::Array(messages);
        details
    }
    pub(super) fn forget_output(&self) {
        *self.out.lock().unwrap() = Buffer::default();
    }
    pub(super) fn history_bytes(&self) -> usize {
        self.out.lock().unwrap().data.capacity() + self.progress.lock().unwrap().frame_bytes()
    }
    pub(super) fn trim_history(&self) -> usize {
        let mut out = self.out.lock().unwrap();
        let mut frame = self.progress.lock().unwrap();
        let mut released = 0;
        if out.data.capacity() > TEXT_BYTES {
            released += out.data.capacity();
            out.data = VecDeque::new();
            out.omitted = true;
        }
        if frame.frame_bytes() > TEXT_BYTES {
            released += frame.frame_bytes();
            frame.archive();
        }
        released
    }
    pub fn messages(&self) -> Vec<Value> {
        self.out.lock().unwrap().reports()
    }
    pub(super) fn new_messages(&self) -> Vec<Value> {
        let mut out = self.out.lock().unwrap();
        if !std::mem::take(&mut out.unread) {
            return Vec::new();
        }
        out.reports()
    }
    pub fn diagnostic(&self) -> String {
        self.err.lock().unwrap().string()
    }
    pub(super) fn diagnostic_bytes(&self, slice: &[u8]) {
        self.err.lock().unwrap().append(slice, TEXT_BYTES);
    }
    fn drain(&self, mut reader: impl Read, stdout: bool, json: bool, mut records: Option<Records>) {
        let sink = if stdout { &self.out } else { &self.err };
        let max = if json && stdout {
            REPORT_BYTES
        } else {
            TEXT_BYTES
        };
        let mut watch = (stdout && json && self.watch).then(Watch::default);
        let mut block = [0; 16384];
        loop {
            match reader.read(&mut block) {
                Ok(0) => return,
                Ok(n) => {
                    if let Some(watch) = watch.as_mut() {
                        watch.push(&block[..n], self);
                        continue;
                    }
                    if let Some(records) = records.as_mut() {
                        records.push(&block[..n], self)
                    } else {
                        sink.lock().unwrap().append(&block[..n], max)
                    }
                    self.changed.store(true, Ordering::Release);
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => return,
            }
        }
    }
}

pub struct Completion {
    pub code: Option<i32>,
    pub stopped: bool,
}
#[cfg(unix)]
fn interrupt(pid: u32) -> bool {
    // try_wait is called only by this thread. The child cannot be reaped between
    // that check and signalling, even when cancellation races normal completion.
    unsafe { libc::kill(pid as _, libc::SIGINT) == 0 }
}
#[cfg(windows)]
fn interrupt(pid: u32) -> bool {
    use windows_sys::Win32::{
        Foundation::CloseHandle,
        System::Threading::{OpenEventW, SetEvent, EVENT_MODIFY_STATE},
    };
    let name: Vec<u16> = format!("Local\\xchplot2-stop-{pid}\0")
        .encode_utf16()
        .collect();
    unsafe {
        let handle = OpenEventW(EVENT_MODIFY_STATE, 0, name.as_ptr());
        if handle.is_null() {
            return false;
        }
        let ok = SetEvent(handle) != 0;
        CloseHandle(handle);
        ok
    }
}

/// Blocking worker. No inherited terminal, executable search, shell or raw file logging.
pub fn execute(
    engine: &Path,
    launch: Launch,
    stream: Arc<Output>,
    mut changed: impl FnMut(),
) -> Result<Completion> {
    let mut command = program(engine);
    let monitor = launch
        .args
        .iter()
        .any(|a| a == "--progress-json")
        .then(|| Records::new(launch.args.first().is_some_and(|a| a == "market")));
    command
        .args(launch.args)
        .stdin(if launch.input.is_empty() {
            Stdio::null()
        } else {
            Stdio::piped()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child=command.spawn().map_err(|e|format!("Cannot launch the plotter in this package. Extract the full archive to a writable location and check that it can run. {e}"))?;
    let mut stdin = child.stdin.take();
    let stdout = child.stdout.take().unwrap();
    let stderr = child.stderr.take().unwrap();
    let mut sent = false;
    let mut tick = Instant::now();
    let status = thread::scope(|scope| {
        scope.spawn(|| stream.drain(stdout, true, launch.json, None));
        scope.spawn(|| stream.drain(stderr, false, false, monitor));
        scope.spawn(move || {
            if let Some(ref mut pipe) = stdin {
                let _ = pipe.write_all(launch.input.as_bytes());
            }
        });
        loop {
            if let Some(status) = child.try_wait().map_err(|e| {
                format!("Lost contact with the plotter. Check the job before trying again. {e}")
            })? {
                return Ok::<_, String>(status);
            }
            if !sent && stream.stop.load(Ordering::Acquire) {
                sent = interrupt(child.id())
            }
            if tick.elapsed() >= Duration::from_millis(500)
                && stream.changed.swap(false, Ordering::AcqRel)
            {
                changed();
                tick = Instant::now();
            }
            thread::sleep(Duration::from_millis(80));
        }
    })?;
    // Release spare capacity before accounting for completed task history.
    stream.out.lock().unwrap().data.shrink_to_fit();
    Ok(Completion {
        code: status.code(),
        stopped: sent,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_watch_publishes_only_complete_status_reports_once() {
        let output = Output::new(true);
        let mut watch = Watch::default();
        for n in 0..1000 {
            let report = format!(
                "{{\"job_id\":\"one\",\"observed_at_unix_ms\":{n},\"control_scope\":\"{n}\"}}\r\n"
            );
            for chunk in report.as_bytes().chunks(7) {
                watch.push(chunk, &output);
            }
        }
        watch.push(b"{\"job_id\":\"two\"", &output);
        let reports = output.new_messages();
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0]["control_scope"], "999");
        assert_eq!(output.details(true)["messages"][0]["job_id"], "one");
        assert!(output.history_bytes() < 1024);
        assert!(output.new_messages().is_empty());
        watch.push(b"}\n", &output);
        assert_eq!(output.new_messages()[0]["job_id"], "two");
        assert_eq!(output.details(true)["limited"], false);
    }
    #[test]
    fn an_oversized_watch_record_never_publishes_a_valid_looking_suffix() {
        let output = Output::new(true);
        let mut watch = Watch::default();
        watch.push(&vec![b'x'; REPORT_BYTES], &output);
        watch.push(b"{\"job_id\":\"wrong\"}\n", &output);
        assert!(output.new_messages().is_empty());
        assert_eq!(output.details(true)["limited"], true);
        watch.push(b"{\"job_id\":\"right\"}\n", &output);
        assert_eq!(output.new_messages()[0]["job_id"], "right");
        assert_eq!(output.details(true)["limited"], false);
        assert!(output.history_bytes() < 1024);
    }
    #[test]
    fn ordinary_reports_are_repeatable_and_old_large_reports_can_be_released() {
        let output = Output::default();
        let reports = b"{\"farming_plan\":true,\"fill_scope\":\"exact\"}\n{\"job_id\":\"one\"}\n";
        output.drain(&reports[..], true, true, None);
        assert_eq!(output.new_messages().len(), 2);
        assert_eq!(output.trim_history(), 0);
        assert_eq!(output.messages()[0]["fill_scope"], "exact");
        assert_eq!(output.details(true)["messages"][1]["job_id"], "one");
        let big = format!("{{\"data\":\"{}\"}}\n", "x".repeat(TEXT_BYTES));
        output.drain(big.as_bytes(), true, true, None);
        output.diagnostic_bytes(b"keep diagnostic");
        assert_eq!(output.messages().len(), 3);
        assert!(output.trim_history() > TEXT_BYTES);
        assert_eq!(output.history_bytes(), 0);
        assert_eq!(output.details(true)["limited"], true);
        assert_eq!(output.diagnostic(), "keep diagnostic");
    }
    #[test]
    fn pipe_history_is_bounded() {
        let mut b = Buffer::default();
        b.append(b"before", 4);
        b.append(b"after", 4);
        b.append(b"!", 4);
        assert_eq!(b.data.make_contiguous(), b"ter!");
        assert!(b.omitted);
    }
    #[test]
    fn only_whole_reports_can_supply_a_scope_after_clipping() {
        let records = b"{\"control_scope\":\"cut\"}\n{\"control_scope\":\"whole\"}\n";
        for prefix in [&b"invalid"[..], &b"valid\n"[..]] {
            let input = [prefix, records].concat();
            for split in 0..=input.len() {
                let mut buffer = Buffer::default();
                buffer.append(&input[..split], records.len());
                buffer.append(&input[split..], records.len());
                let messages = buffer.reports();
                assert_eq!(messages.len(), if prefix.ends_with(b"\n") { 2 } else { 1 });
                assert_eq!(messages.last().unwrap()["control_scope"], "whole");
            }
        }
    }
    #[test]
    fn missing_backend_never_falls_back_to_path() {
        let d = tempfile::tempdir().unwrap();
        assert!(engine_at(d.path()).is_err());
    }
}
