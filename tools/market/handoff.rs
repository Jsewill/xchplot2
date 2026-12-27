//! The only boundary between a live fill and the buyer process. One
//! invitation lives under the current user's private state for one member.
//! Nothing in a farm directory can nominate a seller, name a file to read,
//! or authorize payment. No socket or wallet is opened by fill.
use super::{
    plot::Published,
    store::{self, Store},
    terms::{now, original_format, Member, Order, PLOT_FORMAT},
    ContextHost,
};
use anyhow::{ensure, Context, Result};
use coin_protocol::Bytes32;
use serde::{Deserialize, Serialize};
use std::ffi::{c_char, CStr, CString};
use std::fs::{self, File, TryLockError};
use std::path::{Path, PathBuf};
use tempfile::{Builder, TempDir};

#[derive(Serialize, Deserialize)]
struct Offer {
    order: Bytes32,
    #[serde(default = "original_format")]
    plot_format: String,
    k: u8,
    strength: u8,
    expires: u64,
    pending: Option<Member>,
    accepted: Vec<Member>,
}

impl Offer {
    fn can_supply(&self, k: u8, strength: u8, first: Member, count: u16) -> bool {
        if self.plot_format != PLOT_FORMAT
            || self.k != k
            || self.strength != strength
            || self.expires <= now()
        {
            return false;
        }
        let includes = |m: &Member| {
            m.group == first.group
                && m.collection == first.collection
                && m.index >= first.index
                && m.index - first.index < count
        };
        if let Some(assigned) = &self.pending {
            return includes(assigned) && !self.accepted.contains(assigned);
        }
        // Each receipt in an order covers one distinct member.
        self.accepted.iter().filter(|m| includes(m)).count() < usize::from(count)
    }
}

#[derive(Serialize, Deserialize)]
struct Ready {
    member: Member,
    digest: Bytes32,
    path: PathBuf,
    bytes: u64,
}

#[derive(Serialize, Deserialize, PartialEq)]
struct Accepted {
    member: Member,
    digest: Bytes32,
}

// Kept in the buyer's journal between verifying a delivery and saving the
// corresponding receipt. Even a controller that has exited can have accepted
// the member. Persist only the name within this farm's private handoff area.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pending {
    pid: u64,
    slot: String,
    pub verified: Published,
}

impl Pending {
    pub fn recover(
        &self,
        ctx: &ContextHost,
        job: Bytes32,
        member: Member,
    ) -> Result<(bool, PathBuf)> {
        let name = CString::new(format!("fill-{}-{}", hex::encode(job), self.pid))?;
        let root = Store::directory(ctx.host.host_path, &name, false)?;
        self.read_acceptance(&root, member)
    }

    fn read_acceptance(&self, root: &Path, member: Member) -> Result<(bool, PathBuf)> {
        ensure!(
            self.slot
                .strip_prefix("slot-")
                .is_some_and(|s| !s.is_empty()
                    && s.len() <= 64
                    && s.bytes().all(|b| b.is_ascii_alphanumeric())),
            "Invalid saved fill handoff. Check the private order records."
        );
        ensure!(
            root.is_absolute(),
            "Missing fill acceptance record. Check your private order backup."
        );
        let dir = root.join(&self.slot);
        ensure!(
            fs::symlink_metadata(&dir)?.is_dir(),
            "Check the saved fill handoff directory"
        );
        ensure!(
            !held(&dir.join("controller"))? && !held(&dir.join("worker"))?,
            "The previous handoff is still running. Wait for it to end and try again."
        );
        ensure!(
            store::read::<Member>(&dir.join("request"))? == Some(member),
            "Saved fill request differs from the pending delivery"
        );
        let accepted = store::read::<Accepted>(&dir.join("accepted"))?;
        let expected = Accepted {
            member,
            digest: self.verified.digest,
        };
        ensure!(
            accepted.as_ref().is_none_or(|ack| ack == &expected),
            "Fill acknowledged a different delivery"
        );
        Ok((accepted.is_some(), dir))
    }
}

pub fn retire(dir: &Path) {
    for name in [
        "worker",
        "controller",
        "offer",
        "request",
        "ready",
        "accepted",
    ] {
        let _ = fs::remove_file(dir.join(name));
    }
    let _ = fs::remove_dir(dir);
    if let Some(root) = dir.parent() {
        let _ = fs::remove_dir(root);
    }
}

// Each process holds its own file lock for the duration of the exchange.
// A leftover file alone is never proof that the other process is present.
fn held(path: &Path) -> Result<bool> {
    match File::open(path)?.try_lock_shared() {
        Ok(()) => Ok(false),
        Err(TryLockError::WouldBlock) => Ok(true),
        Err(TryLockError::Error(e)) => Err(e.into()),
    }
}

pub(super) struct Slot {
    _worker: File,
    dir: TempDir,
}

pub(super) fn receiver_active(root: &Path) -> Result<bool> {
    match held(&root.join("active")) {
        Err(e)
            if e.downcast_ref::<std::io::Error>()
                .is_some_and(|e| e.kind() == std::io::ErrorKind::NotFound) =>
        {
            Ok(false)
        }
        other => other,
    }
}

pub(super) fn receiver(ctx: &ContextHost, job: Bytes32, pid: u64) -> Result<Option<PathBuf>> {
    let name = CString::new(format!("fill-{}-{pid}", hex::encode(job)))?;
    let root = Store::directory(ctx.host.host_path, &name, false)?;
    Ok((root.is_absolute() && receiver_active(&root)?).then_some(root))
}

impl Slot {
    pub fn offer(
        root: &Path,
        order: &Order,
        pending: Option<Member>,
        accepted: Vec<Member>,
    ) -> Result<Option<Self>> {
        order.offer().check_format()?;
        Self::post(
            root,
            Offer {
                order: order.id()?,
                plot_format: order.offer().plot_format.clone(),
                k: order.offer().network.k(),
                strength: order.offer().strength,
                expires: order.deliver_by,
                pending,
                accepted,
            },
        )
    }

    fn post(root: &Path, offer: Offer) -> Result<Option<Self>> {
        // The fill may have released the receiver since we checked its lock.
        // Return to owner discovery without recreating the controller's root.
        let dir = match Builder::new().prefix("slot-").tempdir_in(root) {
            Ok(dir) => dir,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        let worker = File::create_new(dir.path().join("worker"))?;
        worker.try_lock()?;
        File::create_new(dir.path().join("controller"))?;
        store::save(&dir.path().join("offer"), &offer, false)?;
        Ok(Some(Self {
            _worker: worker,
            dir,
        }))
    }

    fn connected(&self) -> Result<()> {
        ensure!(
            held(&self.dir.path().join("controller"))?,
            "Fill released the request. No receipt was issued."
        );
        Ok(())
    }

    pub fn request(&self) -> Result<Option<Member>> {
        let member = store::read(&self.dir.path().join("request"))?;
        if member.is_some() {
            self.connected()?;
        }
        Ok(member)
    }

    pub fn pending(&self, pid: u64, verified: Published) -> Result<Pending> {
        let slot = self
            .dir
            .path()
            .file_name()
            .and_then(|p| p.to_str())
            .context("Missing fill slot name")?;
        Ok(Pending {
            slot: slot.to_owned(),
            pid,
            verified,
        })
    }

    pub fn deliver(
        &mut self,
        member: Member,
        digest: Bytes32,
        path: &Path,
        bytes: u64,
    ) -> Result<()> {
        self.dir.disable_cleanup(true);
        self.connected()?;
        store::save(
            &self.dir.path().join("ready"),
            &Ready {
                member,
                digest,
                path: path.to_owned(),
                bytes,
            },
            false,
        )
    }

    pub fn complete(self) {
        // The controller can exit before we save the last receipt. Whichever
        // side finishes last also removes the now-empty job directory.
        drop(self._worker);
        retire(&self.dir.keep());
    }

    pub fn accepted(&self, member: Member, digest: Bytes32) -> Result<bool> {
        let expected = Accepted { member, digest };
        let check = || store::read::<Accepted>(&self.dir.path().join("accepted"));
        if let Some(task) = check()? {
            ensure!(task == expected, "Fill acknowledged a different member");
            return Ok(true);
        }
        // The controller persists acceptance before releasing its lock.
        if !held(&self.dir.path().join("controller"))? {
            ensure!(
                check()? == Some(expected),
                "Fill closed before accepting the member. No receipt was issued."
            );
            return Ok(true);
        }
        Ok(false)
    }
}

// The controller can have several generation threads and several sellers.
// Claim at most one live slot, without waiting behind another writer.
struct Claim {
    _controller: File,
    dir: PathBuf,
    order: Bytes32,
    member: Member,
    ready: Option<Bytes32>,
}
impl Claim {
    fn acquire(dir: PathBuf, k: u8, strength: u8, member: Member) -> Result<Self> {
        let controller = File::options()
            .read(true)
            .write(true)
            .open(dir.join("controller"))?;
        controller.try_lock()?;
        ensure!(
            !dir.join("request").try_exists()? && held(&dir.join("worker"))?,
            "Slot closed"
        );
        let offer = store::read::<Offer>(&dir.join("offer"))?.context("No available worker")?;
        ensure!(offer.can_supply(k, strength, member, 1), "No matching work");
        store::save(&dir.join("request"), &member, false)?;
        Ok(Self {
            _controller: controller,
            dir,
            order: offer.order,
            member,
            ready: None,
        })
    }

    fn find(root: &Path, k: u8, strength: u8, member: Member) -> Option<Self> {
        let slots = fs::read_dir(root).ok()?;
        for entry in slots.flatten() {
            if !entry.file_name().to_string_lossy().starts_with("slot-")
                || !entry.file_type().is_ok_and(|t| t.is_dir())
            {
                continue;
            }
            if let Ok(claim) = Self::acquire(entry.path(), k, strength, member) {
                return Some(claim);
            }
        }
        None
    }

    fn poll(&mut self) -> Result<Option<(CString, u64)>> {
        ensure!(held(&self.dir.join("worker"))?, "Worker disconnected");
        let Some(ready) = store::read::<Ready>(&self.dir.join("ready"))? else {
            return Ok(None);
        };
        ensure!(
            ready.member == self.member && ready.path.is_absolute(),
            "Unexpected member"
        );
        let name = CString::new(ready.path.to_str().context("Invalid temporary path")?)?;
        self.ready = Some(ready.digest);
        Ok(Some((name, ready.bytes)))
    }

    fn accept(&self) -> Result<()> {
        let digest = self.ready.context("The member is still being checked")?;
        ensure!(held(&self.dir.join("worker"))?, "Worker disconnected");
        store::save(
            &self.dir.join("accepted"),
            &Accepted {
                member: self.member,
                digest,
            },
            false,
        )
    }
}

struct Controller {
    root: PathBuf,
    _active: File,
}

impl Controller {
    fn open(root: PathBuf) -> Result<Self> {
        // Never replace a live registration, even if a stale PID is reused.
        let path = root.join("active");
        let active = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;
        active.try_lock()?;
        Ok(Self {
            root,
            _active: active,
        })
    }

    // A stale or incompatible slot must not interrupt ordinary generation.
    // Claim::acquire checks again under the per-slot lock before requesting.
    fn waiting(&self, k: u8, strength: u8, first: Member, count: u16) -> bool {
        fs::read_dir(&self.root).is_ok_and(|mut entries| {
            entries.any(|e| {
                e.is_ok_and(|entry| {
                    entry.file_name().to_string_lossy().starts_with("slot-")
                        && entry.file_type().is_ok_and(|t| t.is_dir())
                        && !entry.path().join("request").exists()
                        && held(&entry.path().join("worker")).unwrap_or(false)
                        && matches!(store::read::<Offer>(&entry.path().join("offer")),
                            Ok(Some(offer)) if offer.can_supply(k, strength, first, count))
                })
            })
        })
    }
}

// ABI used only by GroupMarket.hpp. One immutable controller per farm.
// A generation task exclusively owns its own claim until release.
#[unsafe(no_mangle)]
unsafe extern "C" fn xchplot2_market_open(root: *const c_char) -> *mut Controller {
    std::panic::catch_unwind(|| {
        // SAFETY: the caller supplies a terminated UTF-8 path for this call.
        let path = unsafe { CStr::from_ptr(root) }.to_str().ok()?;
        Controller::open(PathBuf::from(path)).ok()
    })
    .ok()
    .flatten()
    .map_or(std::ptr::null_mut(), |c| Box::into_raw(Box::new(c)))
}

#[unsafe(no_mangle)]
unsafe extern "C" fn xchplot2_market_close(ptr: *mut Controller) {
    let _ = std::panic::catch_unwind(|| {
        // SAFETY: all generation tasks have joined before this final call.
        let controller = unsafe { Box::from_raw(ptr) };
        drop(controller._active);
        let _ = fs::remove_file(controller.root.join("active"));
        let _ = fs::remove_dir(controller.root);
    });
}

#[unsafe(no_mangle)]
unsafe extern "C" fn xchplot2_market_waiting(
    ptr: *const Controller,
    group: *const [u8; 32],
    k: u8,
    strength: u8,
    collection: u8,
    index: u16,
    count: u16,
) -> bool {
    std::panic::catch_unwind(|| {
        // SAFETY: the caller lends its controller and 32 group bytes.
        let first = Member {
            group: unsafe { *group }.into(),
            collection,
            index,
        };
        unsafe { &*ptr }.waiting(k, strength, first, count)
    })
    .unwrap_or(false)
}

#[unsafe(no_mangle)]
unsafe extern "C" fn xchplot2_market_claim(
    ptr: *const Controller,
    group: *const [u8; 32],
    k: u8,
    strength: u8,
    collection: u8,
    index: u16,
    order: *mut [u8; 6],
) -> *mut Claim {
    std::panic::catch_unwind(|| {
        // SAFETY: the caller lends its controller and 32 group bytes.
        let controller = unsafe { &*ptr };
        let member = Member {
            group: unsafe { *group }.into(),
            collection,
            index,
        };
        let claim = Claim::find(&controller.root, k, strength, member)?;
        // SAFETY: the caller reserves six bytes for the display ID.
        unsafe { *order = claim.order.as_ref()[..6].try_into().ok()? };
        Some(claim)
    })
    .ok()
    .flatten()
    .map_or(std::ptr::null_mut(), |c| Box::into_raw(Box::new(c)))
}

#[unsafe(no_mangle)]
unsafe extern "C" fn xchplot2_market_poll(
    ptr: *mut Claim,
    out: *mut c_char,
    capacity: usize,
    size: *mut u64,
) -> i32 {
    std::panic::catch_unwind(|| {
        // SAFETY: the handle is uniquely owned until release. The caller
        // provides capacity bytes and one writable size field.
        match unsafe { &mut *ptr }.poll() {
            Ok(None) => 0,
            Ok(Some((path, bytes))) if path.as_bytes_with_nul().len() <= capacity => {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        path.as_ptr(),
                        out,
                        path.as_bytes_with_nul().len(),
                    );
                    *size = bytes;
                }
                1
            }
            _ => -1,
        }
    })
    .unwrap_or(-1)
}

#[unsafe(no_mangle)]
unsafe extern "C" fn xchplot2_market_release(ptr: *mut Claim, accepted: bool) -> bool {
    std::panic::catch_unwind(|| {
        // SAFETY: the native owner transfers this handle exactly once.
        let claim = unsafe { Box::from_raw(ptr) };
        !accepted || claim.accept().is_ok()
    })
    .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn member(index: u16) -> Member {
        Member {
            group: [0x12; 32].into(),
            collection: 7,
            index,
        }
    }

    fn offer() -> Offer {
        Offer {
            order: [0x57; 32].into(),
            plot_format: PLOT_FORMAT.into(),
            k: 28,
            strength: 2,
            expires: now() + 60,
            pending: None,
            accepted: vec![member(5)],
        }
    }

    #[test]
    fn receiver_can_close_between_discovery_and_posting() -> Result<()> {
        let parent = tempfile::tempdir()?;
        let root = parent.path().join("farm");
        fs::create_dir(&root)?;
        let controller = Controller::open(root.clone())?;
        assert!(receiver_active(&root)?);
        drop(controller);
        fs::remove_file(root.join("active"))?;
        fs::remove_dir(&root)?;
        assert!(Slot::post(&root, offer())?.is_none());
        assert!(!root.try_exists()?);
        Ok(())
    }

    #[test]
    fn a_worker_can_only_take_one_compatible_unpaid_member() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let controller = Controller::open(root.to_owned())?;
        let mut terms = offer();
        let mut other = offer();
        other.plot_format = "example-9".into();
        let wrong = Slot::post(root, other)?.unwrap();
        assert!(!controller.waiting(28, 2, member(6), 1));
        assert!(Claim::find(root, 28, 2, member(6)).is_none());
        assert_eq!(wrong.request()?, None);
        let _expired = Slot::post(
            root,
            Offer {
                expires: now(),
                ..offer()
            },
        )?;
        let _different = Slot::post(
            root,
            Offer {
                strength: 4,
                ..offer()
            },
        )?;
        assert!(!controller.waiting(28, 2, member(6), 1));
        assert!(controller.waiting(28, 4, member(6), 1));
        let slot = Slot::post(root, offer())?.unwrap();
        assert!(controller.waiting(28, 2, member(6), 1));
        assert!(!controller.waiting(28, 2, member(5), 1));
        assert!(controller.waiting(28, 2, member(5), 2));
        assert!(Claim::find(root, 28, 2, member(5)).is_none());
        assert!(Claim::find(root, 18, 2, member(6)).is_none());
        assert!(Claim::find(root, 28, 3, member(6)).is_none());
        let claim = Claim::find(root, 28, 2, member(6)).unwrap();
        assert!(!controller.waiting(28, 2, member(6), 1));
        assert!(Claim::find(root, 28, 2, member(7)).is_none());
        assert!(claim.accept().is_err());
        assert_eq!(slot.request()?, Some(member(6)));
        drop(claim);
        assert!(slot.request().is_err());
        drop(slot);
        terms.pending = Some(member(6));
        let _slot = Slot::post(root, terms)?;
        assert!(!controller.waiting(28, 2, member(7), 10));
        assert!(!controller.waiting(28, 2, member(0), 6));
        assert!(controller.waiting(28, 2, member(0), 7));
        assert!(!controller.waiting(
            28,
            2,
            Member {
                collection: 8,
                ..member(6)
            },
            1
        ));
        assert!(!controller.waiting(
            28,
            2,
            Member {
                group: [0; 32].into(),
                ..member(6)
            },
            1
        ));
        assert!(Claim::find(root, 28, 2, member(7)).is_none());
        assert!(Claim::find(root, 28, 2, member(6)).is_some());
        Ok(())
    }

    #[test]
    fn last_receipt_cleans_up_after_the_controller_exits() -> Result<()> {
        let parent = tempfile::tempdir()?;
        let root = parent.path().join("farm");
        fs::create_dir(&root)?;
        let controller = Controller::open(root.clone())?;
        assert!(receiver_active(&root)?);
        let mut slot = Slot::post(&root, offer())?.unwrap();
        let task = member(8);
        let mut claim = Claim::find(&root, 28, 2, task).unwrap();
        let digest = [0x42; 32].into();
        slot.deliver(task, digest, &parent.path().join("member"), 123)?;
        assert!(claim.poll()?.is_some());
        claim.accept()?;
        drop(claim);
        drop(controller);
        assert!(!receiver_active(&root)?);
        fs::remove_file(root.join("active"))?;
        assert!(!receiver_active(&root)?);
        assert!(slot.accepted(task, digest)?);
        slot.complete();
        assert!(!root.exists());
        Ok(())
    }

    #[test]
    fn recovery_requires_controller_acceptance_of_the_same_verified_bytes() -> Result<()> {
        for accepted in [false, true] {
            let dir = tempfile::tempdir()?;
            let root = dir.path();
            let task = member(11);
            let mut slot = Slot::post(root, offer())?.unwrap();
            let mut claim = Claim::find(root, 28, 2, task).unwrap();
            let digest = [0x42; 32].into();
            let mut pending = slot.pending(77, Published { digest, proofs: 42 })?;
            slot.deliver(task, digest, &root.join("test.raw"), 16)?;
            assert!(claim.poll()?.is_some());
            assert!(!slot.accepted(task, digest)?);
            if accepted {
                claim.accept()?;
                assert!(slot.accepted(task, digest)?);
                assert!(slot.accepted(task, Bytes32::default()).is_err());
            }
            drop(slot);
            assert!(pending.read_acceptance(root, task).is_err());
            assert!(claim.accept().is_err());
            drop(claim);
            assert!(pending.read_acceptance(root, member(12)).is_err());
            let (ack, folder) = pending.read_acceptance(root, task)?;
            assert_eq!(ack, accepted);
            if accepted {
                pending.verified.digest = Bytes32::default();
                assert!(pending.read_acceptance(root, task).is_err());
            }
            pending.slot = "slot-../other".to_owned();
            assert!(pending.read_acceptance(root, task).is_err());
            retire(&folder);
            assert!(!folder.try_exists()?);
        }
        Ok(())
    }
}
