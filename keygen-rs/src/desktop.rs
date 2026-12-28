//! Isolated desktop commands never inherit an active farm configuration.
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fs;
use std::io::{Read, Seek};
use std::panic;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};
use tempfile::TempDir;

type Result<T> = std::result::Result<T, String>;
pub(crate) type Cancelled = extern "C" fn() -> bool;
// Null queries the desktop's process memory bound. A path queries free space.
pub(crate) type Available = extern "C" fn(*const c_char) -> u64;
// A null profile asks the desktop for the installed Chia executable.
pub(crate) type HostPath = extern "C" fn(*const c_char, bool, *mut c_char, usize) -> bool;
pub(crate) type PlotName =
    extern "C" fn(*const u8, u8, u8, u8, u16, u64, *mut c_char, usize) -> bool;
pub(crate) type CheckResources = extern "C" fn(
    *const c_char,
    *const c_char,
    *const c_char,
    *const c_char,
    *const c_char,
    u8,
    u8,
    u16,
    u32,
) -> bool;
// See pos2gpu::FillOwnerInfo in GroupPlotter.hpp.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct FillOwnerInfo {
    pub job: [u8; 32],
    pub contract: [u8; 32],
    // On a successful inspection, zero means this job recorded a clean stop.
    pub pid: u64,
    pub k: u8,
    pub strength: u8,
}

#[repr(C)]
pub struct MarketLanOptions {
    pub network: *const c_char,
    pub interface_name: *const c_char,
    pub pin: *const c_char,
    pub name: *const c_char,
    pub host: *const c_char,
    pub port: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MarketLanEntry {
    pub name: [u8; 65],
    pub host: [u8; 65],
    pub pin: [u8; 65],
    pub port: u16,
}

// Shared with tools/xchplot2/browser_worker.hpp. The native service joins
// all callback threads before returning to the foreground session.
#[repr(C)]
pub struct BrowserCallbacks {
    pub context: *mut c_void,
    pub active: unsafe extern "C" fn(*mut c_void) -> bool,
    pub pending: unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char, *const c_char),
    pub progress: unsafe extern "C" fn(*mut c_void, *const c_char, bool, u64, u64, *const c_char),
    pub begin: unsafe extern "C" fn(*mut c_void, u8, u8, *const u8) -> bool,
    pub read: unsafe extern "C" fn(*mut c_void, *mut u8, usize) -> usize,
    pub finish: unsafe extern "C" fn(*mut c_void, bool),
    pub error: unsafe extern "C" fn(*mut c_void, *const c_char),
}
pub type BrowserWorker = unsafe extern "C" fn(
    &BrowserCallbacks,
    *const c_char,
    *const c_char,
    *const c_char,
    *const c_char,
    bool,
);

// Keep this layout in sync with DesktopHost in tools/xchplot2/cli.cpp.
// Directory checks use the same filesystem and volume IDs as fill.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DesktopHost {
    pub cancelled: Cancelled,
    pub available: Available,
    pub host_path: HostPath,
    pub plot_name: PlotName,
    pub check_resources: CheckResources,
    pub directory_id: extern "C" fn(*const c_char, *const c_char, *mut c_char, usize) -> bool,
    pub line_ready: extern "C" fn() -> bool,
    pub file_bytes: extern "C" fn(u8, u8, u16) -> u64,
    pub running_fill: extern "C" fn(*const c_char, *mut FillOwnerInfo) -> bool,
    pub lan_start: extern "C" fn(&MarketLanOptions) -> *mut c_void,
    pub lan_read: extern "C" fn(*mut c_void, *mut MarketLanEntry, usize) -> usize,
    pub lan_stop: extern "C" fn(*mut c_void),
    pub shell_path: extern "C" fn(*const c_char, *mut c_char, usize) -> usize,
    pub browser_worker: Option<BrowserWorker>,
    pub version: extern "C" fn() -> *const c_char,
}

pub(crate) const MIB: u64 = 1 << 20;

pub(crate) fn free_storage(available: Available, path: &Path) -> u64 {
    CString::new(path.as_os_str().as_encoded_bytes())
        .map(|p| available(p.as_ptr()))
        .unwrap_or(0)
}

pub(crate) struct Process(pub Child);
impl Drop for Process {
    fn drop(&mut self) {
        if !matches!(self.0.try_wait(), Ok(Some(_))) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

pub(crate) struct Engine {
    exe: PathBuf,
    root: TempDir,
    cancelled: Cancelled,
    pub(crate) available: Available,
    label: &'static str,
    pub stop: AtomicBool,
}

impl Engine {
    pub fn with_root(
        root: TempDir,
        cancelled: Cancelled,
        available: Available,
        label: &'static str,
    ) -> Result<Self> {
        fs::write(root.path().join("empty.toml"), b"").map_err(|e| e.to_string())?;
        Ok(Self {
            exe: std::env::current_exe().map_err(|e| e.to_string())?,
            root,
            cancelled,
            available,
            label,
            stop: AtomicBool::new(false),
        })
    }

    pub fn closing(&self) -> bool {
        self.stop.load(Ordering::Relaxed) || (self.cancelled)()
    }

    pub fn work(&self) -> Result<TempDir> {
        tempfile::tempdir_in(self.root.path())
            .map_err(|e| format!("Cannot create temporary plot space. {e}"))
    }

    pub fn root(&self) -> &Path {
        self.root.path()
    }

    pub fn command(&self, folder: &Path, args: &[&str]) -> Command {
        let mut cmd = Command::new(&self.exe);
        let root = self.root.path();
        cmd.current_dir(folder)
            .env("HOME", root)
            .env("XDG_RUNTIME_DIR", root)
            .env("XDG_CACHE_HOME", root.join("cache"))
            .env("XDG_CONFIG_HOME", root.join("config"))
            .args(args)
            .arg("--config")
            .arg(root.join("empty.toml"))
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
        }
        cmd
    }

    fn timeout_error(&self, command: &str) -> String {
        match self.label {
            "practice" => {
                let step = if command == "verify" {
                    "checking proofs"
                } else {
                    "making the plot"
                };
                format!("Practice timed out while {step}. Close other programs to free CPU time and memory, then try again.")
            }
            "phone" => {
                "Check timed out. Check memory, Wi-Fi and phone power before retrying.".into()
            }
            _ => {
                format!("{command} timed out. Check memory and the order deadline before retrying.")
            }
        }
    }

    pub fn run(
        &self,
        folder: &Path,
        args: &[&str],
        seconds: u64,
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<u8>> {
        let mut out = tempfile::tempfile_in(self.root()).map_err(|e| e.to_string())?;
        let mut err = tempfile::tempfile_in(self.root()).map_err(|e| e.to_string())?;
        let mut child = Process(
            self.command(folder, args)
                .stdout(out.try_clone().map_err(|e| e.to_string())?)
                .stderr(err.try_clone().map_err(|e| e.to_string())?)
                .spawn()
                .map_err(|e| format!("Could not launch the local {} check. {e}", args[0]))?,
        );
        let deadline = Instant::now() + Duration::from_secs(seconds);
        let status = loop {
            if self.closing() || cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                return Err("Cancelled.".into());
            }
            if let Some(status) = child.0.try_wait().map_err(|e| e.to_string())? {
                break status;
            }
            if Instant::now() >= deadline {
                return Err(self.timeout_error(args[0]));
            }
            thread::sleep(Duration::from_millis(30));
        };
        if !status.success() {
            err.rewind().map_err(|e| e.to_string())?;
            let mut diagnostic = Vec::new();
            let _ = err.take(4096).read_to_end(&mut diagnostic);
            // Only the trusted local terminal sees the child diagnostic.
            let message: String = String::from_utf8_lossy(&diagnostic)
                .chars()
                .filter(|c| !c.is_control() || *c == '\n')
                .collect();
            eprintln!("[{}] {} stopped. {}", self.label, args[0], message.trim());
            let hint = if self.label == "practice" {
                "Check the message above and try again."
            } else {
                "See the computer's terminal and try again."
            };
            return Err(format!("The {} check stopped. {hint}", args[0]));
        }
        out.rewind().map_err(|e| e.to_string())?;
        let mut result = Vec::new();
        out.take(1 << 20)
            .read_to_end(&mut result)
            .map_err(|e| e.to_string())?;
        Ok(result)
    }
}

/// # Safety
/// The remaining arguments and shell-quoted program name are null-terminated
/// strings valid for the call. The host supplies process-lifetime callbacks
/// and its version callback returns a static null-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xchplot2_desktop_command(
    argc: c_int,
    argv: *const *const c_char,
    program: *const c_char,
    groups: bool,
    host: &DesktopHost,
) -> c_int {
    // Only terminal hints use the shell spelling. Engine launches current_exe().
    let program = unsafe { CStr::from_ptr(program) }.to_string_lossy();
    let mut label = "xchplot2";
    match panic::catch_unwind(panic::AssertUnwindSafe(|| {
        let mut args = Vec::new();
        for i in 0..argc as usize {
            args.push(
                unsafe { CStr::from_ptr(*argv.add(i)) }
                    .to_str()
                    .map_err(|_| "Use UTF-8 for command options.")?,
            );
        }
        let Some((&command, rest)) = args.split_first() else {
            return Err("Choose a command.".into());
        };
        label = command;
        match command {
            #[cfg(feature = "phone")]
            "practice" | "phone" => crate::phone::run(
                &program,
                command,
                rest,
                groups,
                *host,
                &unsafe { CStr::from_ptr((host.version)()) }.to_string_lossy(),
            ),
            #[cfg(feature = "market")]
            "market" => crate::market::run(&program, rest, groups, *host)
                .map_err(|error| format!("{error:#}")),
            _ => Err("Unknown command.".into()),
        }
    })) {
        Ok(Ok(())) => 0,
        Ok(Err(e)) if !(host.cancelled)() => {
            eprintln!("[{label}] {e}");
            1
        }
        Ok(Err(_)) => 130,
        Err(_) => {
            eprintln!("[{label}] The session stopped unexpectedly. Restart {program} {label}.");
            1
        }
    }
}

#[cfg(all(test, feature = "phone"))]
mod tests {
    use super::*;

    #[test]
    fn offline_timeouts_describe_the_local_step() {
        extern "C" fn not_cancelled() -> bool {
            false
        }
        extern "C" fn no_room(_: *const c_char) -> u64 {
            0
        }
        let engine = Engine::new(not_cancelled, no_room, "practice").unwrap();
        let folder = engine.root().file_name().unwrap().to_string_lossy();
        assert!(folder.starts_with("xchplot2-practice-"));
        for (command, step) in [("batch", "making the plot"), ("verify", "checking proofs")] {
            let error = engine.timeout_error(command);
            assert!(error.contains(step) && error.contains("memory"));
            assert!(
                !error.contains("phone") && !error.contains("Wi-Fi") && !error.contains("order")
            );
        }
    }
}
