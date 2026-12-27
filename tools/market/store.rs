//! Private account state. One writer per role and profile. A successful
//! save is durable before a receipt, a reservation or any plot bytes leave.
use super::terms::*;
use crate::desktop::HostPath;
use anyhow::{bail, ensure, Context, Result};
use chia_bls::SecretKey;
use coin_protocol::Bytes32;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::ffi::{CStr, CString};
use std::fs::{self, File};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use tempfile::NamedTempFile;

pub const SERVER_NAME: &str = "xchplot2.local";
const MAX_RECORD: u64 = 8 << 20;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Identity {
    seed: Bytes32,
    pub token: Bytes32,
    pub cert: Vec<u8>,
    pub private_key: Vec<u8>,
}

impl Identity {
    pub fn new() -> Result<Self> {
        let pair = rcgen::generate_simple_self_signed(vec![SERVER_NAME.to_owned()])?;
        Ok(Self {
            seed: random()?,
            token: random()?,
            cert: pair.cert.der().to_vec(),
            private_key: pair.signing_key.serialize_der(),
        })
    }

    pub fn key(&self) -> SecretKey {
        SecretKey::from_seed(self.seed.as_ref())
    }
}

pub fn sync_dir(dir: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        File::open(dir)?
            .sync_all()
            .context("Cannot sync the directory containing this record")?;
    }
    #[cfg(not(unix))]
    let _ = dir;
    Ok(())
}

pub(super) fn read<T: DeserializeOwned>(path: &Path) -> Result<Option<T>> {
    let meta = match fs::symlink_metadata(path) {
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        result => result?,
    };
    ensure!(
        meta.is_file() && meta.len() <= MAX_RECORD,
        "Expected a private market record"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        ensure!(
            meta.mode() & 0o077 == 0 && meta.nlink() == 1,
            "A market record needs owner-only permissions and a single link"
        );
    }
    let value = serde_json::from_reader(File::open(path)?.take(MAX_RECORD + 1))
        .context("Saved market record is unreadable. Restore its backup before continuing")?;
    Ok(Some(value))
}

pub(super) fn save<T: Serialize>(path: &Path, value: &T, replace: bool) -> Result<()> {
    let dir = path.parent().context("Market directory is missing")?;
    let mut next = NamedTempFile::new_in(dir)?;
    serde_json::to_writer(&mut next, value)?;
    next.flush()?;
    ensure!(
        next.as_file().metadata()?.len() <= MAX_RECORD,
        "Order history exceeds the record size limit"
    );
    next.as_file().sync_all()?;
    if replace {
        next.persist(path)?;
    } else {
        next.persist_noclobber(path)?;
    }
    sync_dir(dir)
}

pub struct Store {
    pub root: PathBuf,
    pub identity: Identity,
    _lock: Option<File>,
}

pub(super) fn check_profile(profile: &str) -> Result<()> {
    ensure!(
        !profile.is_empty()
            && profile.len() <= 48
            && profile
                .bytes()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-'),
        "Choose a short profile name using lowercase letters, digits or hyphens"
    );
    Ok(())
}

impl Store {
    pub fn open(
        private: HostPath,
        network: Network,
        profile: &str,
        role: &str,
        writable: bool,
    ) -> Result<Self> {
        let root = Self::path(private, network, profile, role, writable)?;
        ensure!(
            !root.as_os_str().is_empty(),
            "No saved orders for this role. Check --network and --profile."
        );
        Self::at(root, writable)
    }

    pub fn existing(
        private: HostPath,
        network: Network,
        profile: &str,
        role: &str,
    ) -> Result<Option<Self>> {
        let path = Self::path(private, network, profile, role, false)?;
        if path.as_os_str().is_empty() {
            return Ok(None);
        }
        if !path.join("identity.json").try_exists()?
            && !fs::read_dir(&path)?
                .any(|p| p.is_ok_and(|p| p.path().extension().is_some_and(|e| e == "json")))
        {
            return Ok(None);
        }
        Ok(Some(Self::at(path, false)?))
    }

    pub fn reopen(private: HostPath, network: Network, profile: &str, role: &str) -> Result<Self> {
        let path = Self::path(private, network, profile, role, false)?;
        ensure!(
            !path.as_os_str().is_empty() && path.join("identity.json").try_exists()?,
            "No saved {role} profile. Check the network and profile before continuing."
        );
        Self::at(path, true)
    }

    pub(super) fn path(
        private: HostPath,
        network: Network,
        profile: &str,
        role: &str,
        create: bool,
    ) -> Result<PathBuf> {
        check_profile(profile)?;
        let name = CString::new(format!("{network:?}-{role}-{profile}"))?;
        Self::directory(private, &name, create)
    }

    pub(super) fn directory(private: HostPath, name: &CStr, create: bool) -> Result<PathBuf> {
        let mut path = vec![0i8 as std::ffi::c_char; 32768];
        ensure!(private(name.as_ptr(),create,path.as_mut_ptr(),path.len()),
            "Cannot use the private market folder. Check permissions on your account's state directory.");
        // The desktop callback fills the bounded buffer with a UTF-8 path.
        let root = PathBuf::from(unsafe { CStr::from_ptr(path.as_ptr()) }.to_str()?);
        Ok(root)
    }

    pub(super) fn lock(root: &Path) -> Result<File> {
        let file = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(root.join("active.lock"))?;
        file.try_lock().context("This market profile is busy. Use the active terminal or pause its command with Ctrl+C, then retry with the same profile.")?;
        Ok(file)
    }

    pub fn at(root: PathBuf, writable: bool) -> Result<Self> {
        let _lock = writable.then(|| Self::lock(&root)).transpose()?;
        let path = root.join("identity.json");
        let identity = match read::<Identity>(&path).context("Cannot read the market identity")? {
            Some(key) => key,
            None if writable => {
                ensure!(!fs::read_dir(&root)?.any(|p| p.is_ok_and(|p| p.file_name() != "active.lock")),
                    "The market identity is missing. Restore identity.json from your backup to keep access to saved orders.");
                let key = Identity::new()?;
                save(&path, &key, false)?;
                key
            }
            None => bail!("No market identity here yet. Check --profile and --network."),
        };
        Ok(Self {
            root,
            identity,
            _lock,
        })
    }

    pub fn load<T: DeserializeOwned>(&self, id: Bytes32) -> Result<Option<T>> {
        read(&self.root.join(format!("{id}.json")))
            .with_context(|| format!("Cannot open order {id}"))
    }

    pub fn save<T: Serialize>(&self, id: Bytes32, record: &T) -> Result<()> {
        ensure!(self._lock.is_some(), "The market is open for reading only");
        save(&self.root.join(format!("{id}.json")), record, true)
            .with_context(|| format!("Cannot save order {id}. Check free space and permissions."))
    }

    pub fn ids(&self) -> Result<Vec<Bytes32>> {
        let mut ids = Vec::new();
        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().is_some_and(|e| e == "json") && entry.file_name() != "identity.json"
            {
                ids.push(
                    parse_id(
                        path.file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or_default(),
                    )
                    .context("Unexpected record in the private market folder")?,
                );
            }
        }
        ids.sort();
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn durable_private_profile_refuses_lost_identity_and_other_writers() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let open = |write| Store::at(dir.path().to_owned(), write);
        let store = open(true)?;
        let key = store.identity.key().public_key();
        assert!(open(true).is_err());
        let id = random()?;
        store.save(id, &1)?;
        store.save(id, &2)?;
        assert_eq!(open(false)?.load::<u64>(id)?, Some(2));
        drop(store);
        assert_eq!(open(true)?.identity.key().public_key(), key);
        fs::remove_file(dir.path().join("identity.json"))?;
        assert!(open(true).is_err());
        Ok(())
    }
}
