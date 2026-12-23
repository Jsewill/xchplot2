//! Fixed synthetic jobs only. No user configuration, plot keys, files or
//! command-line arguments from the phone are passed to the child process.
use super::{nonce, Available, Cancelled, Result, MIB};
use crate::desktop::free_storage;
pub(super) use crate::desktop::{Engine, Process};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use tempfile::{Builder, TempDir};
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
        Self::with_root(root, cancelled, available, "phone")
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
        if free_storage(self.available, self.root()) < storage * MIB {
            return Err(format!(
                "The k{k} check needs {storage} MiB of free temporary space on this computer. Free space or choose another temporary folder, then try again."
            ));
        }
        Ok(())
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
