//! Fixed, synthetic jobs only. No user configuration, plot keys, files or
//! command-line arguments from the phone are passed to the child process.
use super::{nonce, Available, Cancelled, Result, MIB};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::ffi::CString;
use std::fs;
use std::io::{Read, Seek};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};
use tempfile::{Builder, TempDir};

fn free_storage(available: Available, path: &Path) -> u64 {
    CString::new(path.as_os_str().as_encoded_bytes())
        .map(|p| available(p.as_ptr()))
        .unwrap_or(0)
}

pub(super) struct Process(pub Child);
impl Drop for Process {
    fn drop(&mut self) {
        if !matches!(self.0.try_wait(), Ok(Some(_))) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

pub(super) struct Engine {
    exe: PathBuf,
    root: TempDir,
    cancelled: Cancelled,
    available: Available,
    pub stop: AtomicBool,
}

impl Engine {
    pub fn new(cancelled: Cancelled, available: Available) -> Result<Self> {
        let mut dir = Builder::new();
        dir.prefix("xchplot2-phone-");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            dir.permissions(fs::Permissions::from_mode(0o700));
        }
        let ram = Path::new("/dev/shm");
        let root = if ram.is_dir() && free_storage(available, ram) >= 1536 * MIB {
            dir.tempdir_in(ram).or_else(|_| dir.tempdir())
        } else {
            dir.tempdir()
        }
        .map_err(|e| format!("Cannot create a private phone session. {e}"))?;
        fs::write(root.path().join("empty.toml"), b"").map_err(|e| e.to_string())?;
        Ok(Self {
            exe: std::env::current_exe().map_err(|e| e.to_string())?,
            root,
            cancelled,
            available,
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

    pub fn room(&self, k: u8) -> Result<()> {
        let needed = match k {
            28 => 6656,
            22 => 1024,
            _ => 512,
        };
        let free = (self.available)(std::ptr::null());
        if free < needed * MIB {
            return Err(format!(
                "The k{k} check needs {needed} MiB of available RAM on this computer. This process has {} MiB free. Close other programs or raise its memory limit, then try again.", free / MIB
            ));
        }
        let storage = if k == 28 { 1536 } else { 128 };
        if free_storage(self.available, self.root.path()) < storage * MIB {
            return Err(format!(
                "The k{k} check needs {storage} MiB of free temporary space on this computer. Free space or choose another temporary folder, then try again."
            ));
        }
        Ok(())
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
                return Err("Check cancelled.".into());
            }
            if let Some(status) = child.0.try_wait().map_err(|e| e.to_string())? {
                break status;
            }
            if Instant::now() >= deadline {
                return Err(
                    "Check timed out. Check memory, Wi-Fi and phone power before retrying.".into(),
                );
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
            eprintln!("[phone] {} stopped. {}", args[0], message.trim());
            return Err(format!(
                "The {} check stopped. See the computer's terminal and try again.",
                args[0]
            ));
        }
        out.rewind().map_err(|e| e.to_string())?;
        let mut result = Vec::new();
        out.take(1 << 20)
            .read_to_end(&mut result)
            .map_err(|e| e.to_string())?;
        Ok(result)
    }

    pub fn verify(&self, folder: &Path, cancel: Option<&AtomicBool>) -> Result<u64> {
        let output = self.run(
            folder,
            &[
                "verify",
                "out/member.gplot",
                "--devices",
                "cpu",
                "--full",
                "--trials",
                "32",
                "--json",
            ],
            240,
            cancel,
        )?;
        let v: Value =
            serde_json::from_slice(&output).map_err(|_| "The verifier did not report a result.")?;
        v["full_proofs_validated"]
            .as_u64()
            .filter(|n| *n > 0 && v["status"] == "verified")
            .ok_or_else(|| "No full proofs verified. Retry before using this device.".into())
    }
}

pub(super) fn manifest(folder: &Path, k: u8, group: &str, count: Option<u32>) -> Result<()> {
    fs::create_dir(folder.join("out")).map_err(|e| e.to_string())?;
    let format = if count.is_some() {
        "gplot-v2-grouped"
    } else {
        "gplot-v2"
    };
    let suffix = count.map_or(String::new(), |n| format!(" {n}"));
    let row = format!(
        "{k} 2 0 0 {format} {group} {} out member.gplot{suffix}\n",
        "00".repeat(112)
    );
    fs::write(folder.join("job.tsv"), row).map_err(|e| e.to_string())
}

fn local_plot(engine: &Engine, k: u8, group: &str) -> Result<TempDir> {
    let work = engine.work()?;
    let path = work.path();
    manifest(path, k, group, None)?;
    engine.run(
        path,
        &[
            "batch",
            "job.tsv",
            "--devices",
            "cpu",
            "--compute",
            "off",
            "--cpu-workers",
            "1",
            "--max-host-ram",
            "512M",
            "--no-progress",
        ],
        90,
        None,
    )?;
    Ok(work)
}

pub(super) fn offline(args: &[&str], cancelled: Cancelled, available: Available) -> Result<()> {
    let keep = match args {
        [] => None,
        ["--keep", name] if name.ends_with(".gplot") => Some(Path::new(name)),
        ["-h" | "--help" | "--help-all"] => {
            println!("Usage: xchplot2 practice [--keep FILE.gplot]\n\nMake one small CPU plot and check full proofs offline. The test file is\nremoved automatically unless you choose a new filename with --keep.\nNo wallet, keys or GPU required. Practice plots cannot be farmed.");
            return Ok(());
        }
        _ => {
            return Err(
                "Run xchplot2 practice, or use --keep FILE.gplot to save the test file.".into(),
            )
        }
    };
    let engine = Engine::new(cancelled, available)?;
    engine.room(18)?;
    println!("Making a small practice plot on your CPU…");
    // Match the public browser example so users can compare the two files.
    let work = local_plot(&engine, 18, &"ab".repeat(32))?;
    let proofs = engine.verify(work.path(), None)?;
    if let Some(path) = keep {
        use std::io::Write;
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let save = || -> std::io::Result<()> {
            let mut out = tempfile::NamedTempFile::new_in(parent)?;
            out.write_all(&fs::read(work.path().join("out/member.gplot"))?)?;
            out.as_file().sync_all()?;
            out.persist_noclobber(path).map_err(|e| e.error)?;
            Ok(())
        };
        save().map_err(|e|format!("Practice verified but could not save {}. {e}. Choose a new filename in a writable folder.",path.display()))?;
    }
    work.close()
        .map_err(|e| format!("Could not remove the temporary practice files. {e}"))?;
    println!("Practice passed. {proofs} full proofs verified.");
    match keep {
        Some(path) => println!(
            "Saved {} for practice only. This file cannot be farmed.",
            path.display()
        ),
        None => println!("Test file removed. Your farm was left alone."),
    }
    Ok(())
}

pub(super) struct Practice {
    pub jobs: Value,
    references: BTreeMap<u8, Vec<u8>>,
}

impl Practice {
    pub fn prepare(engine: &Engine) -> Result<Self> {
        let mut jobs = json!({});
        let mut references = BTreeMap::new();
        for k in [18, 20, 22] {
            // Don't lock users out of a small check when the desktop is busy.
            if let Err(e) = engine.room(k) {
                if references.is_empty() {
                    return Err(e);
                }
                eprintln!("[phone] {e}");
                break;
            }
            let group = nonce(32)?;
            let work = local_plot(engine, k, &group)?;
            let path = work.path();
            let data = fs::read(path.join("out/member.gplot"))
                .map_err(|e| format!("Cannot read the local k{k} practice file. {e}"))?;
            jobs[k.to_string()] = json!({"group":group,"bytes":data.len()});
            references.insert(k, data);
        }
        Ok(Self { jobs, references })
    }

    pub fn size(&self, k: u8) -> Option<usize> {
        self.references.get(&k).map(Vec::len)
    }

    pub fn verify(
        &self,
        engine: &Engine,
        k: u8,
        data: &[u8],
        elapsed: Option<u32>,
    ) -> Result<Value> {
        // Never open an untrusted upload in the plot parser.
        if self.references.get(&k).map(Vec::as_slice) != Some(data) {
            return Err(
                "The bytes differ from the desktop plot. Stop and report the device and browser."
                    .into(),
            );
        }
        engine.room(k)?;
        let work = engine.work()?;
        fs::create_dir(work.path().join("out")).map_err(|e| e.to_string())?;
        fs::write(work.path().join("out/member.gplot"), data).map_err(|e| e.to_string())?;
        let proofs = engine.verify(work.path(), None)?;
        let digest = super::hex(&Sha256::digest(data));
        let timing = elapsed.map_or(String::new(), |ms| {
            format!(" in {:.3} s", f64::from(ms) / 1000.)
        });
        println!("[phone] k{k} matched. {proofs} full proofs verified. Phone reported generation{timing}.");
        Ok(json!({"k":k,"bytes":data.len(),"digest":digest,"proofs":proofs,"ms":elapsed}))
    }
}
