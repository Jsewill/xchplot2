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

pub(super) const VERIFY_SECONDS: u64 = 240;

impl Engine {
    pub fn new(cancelled: Cancelled, available: Available, label: &'static str) -> Result<Self> {
        let prefix = format!("xchplot2-{label}-");
        let mut dir = Builder::new();
        dir.prefix(&prefix);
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
        .map_err(|e| {
            format!(
                "Cannot create a private {label} session. Choose a writable temporary folder. {e}"
            )
        })?;
        Self::with_root(root, cancelled, available, label)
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
            VERIFY_SECONDS,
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

pub(super) fn offline(
    program: &str,
    args: &[&str],
    cancelled: Cancelled,
    available: Available,
) -> Result<()> {
    let keep = match args {
        [] => None,
        ["--keep", name] if name.ends_with(".gplot") => Some(Path::new(name)),
        _ if super::help_requested(args) => {
            println!("Usage: {program} practice [--keep FILE.gplot]\n\nMake one small CPU plot and check full proofs offline. The test file is\nremoved automatically unless you choose a new filename with --keep.\nNo wallet, keys or GPU required. Practice plots cannot be farmed.");
            return Ok(());
        }
        _ => {
            return Err(format!(
                "Run {program} practice, or use --keep FILE.gplot to save the test file."
            ))
        }
    };
    let engine = Engine::new(cancelled, available, "practice")?;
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
    pub fn prepare(engine: &Engine, existing_pool: bool) -> Result<Self> {
        let mut practice = Self {
            jobs: json!({}),
            references: BTreeMap::new(),
        };
        for k in [18, 20, 22] {
            // Keep smaller checks if a larger one fails. Pairing with a
            // running pool needs no local practice file at all.
            if let Err(e) = practice.prepare_size(engine, k) {
                if engine.closing() || (!existing_pool && practice.references.is_empty()) {
                    return Err(e);
                }
                eprintln!("[phone] Browser practice at k{k} is unavailable. {e}");
                break;
            }
        }
        Ok(practice)
    }

    fn prepare_size(&mut self, engine: &Engine, k: u8) -> Result<()> {
        engine.room(k)?;
        let group = nonce(32)?;
        let work = local_plot(engine, k, &group)?;
        let data = fs::read(work.path().join("out/member.gplot"))
            .map_err(|e| format!("Cannot read the local k{k} practice file. {e}"))?;
        self.jobs[k.to_string()] = json!({"group":group,"bytes":data.len()});
        self.references.insert(k, data);
        Ok(())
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
        eprintln!("[phone] k{k} matched. {proofs} full proofs verified. Phone reported generation{timing}.");
        Ok(json!({"k":k,"bytes":data.len(),"digest":digest,"proofs":proofs,"ms":elapsed}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering;

    #[test]
    fn only_existing_pools_can_pair_without_a_practice_file() {
        extern "C" fn not_cancelled() -> bool {
            false
        }
        extern "C" fn no_room(_: *const std::ffi::c_char) -> u64 {
            0
        }
        let engine = Engine::new(not_cancelled, no_room, "phone").unwrap();
        assert!(Practice::prepare(&engine, false).is_err());
        let practice = Practice::prepare(&engine, true).unwrap();
        assert_eq!(practice.jobs, json!({}));
        assert_eq!(practice.size(18), None);
        engine.stop.store(true, Ordering::Relaxed);
        assert!(Practice::prepare(&engine, true).is_err());
    }
}
