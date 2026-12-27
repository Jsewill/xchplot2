//! The provider sees only group IDs. It uses the normal batch producer
//! with a blank memo. The buyer verifies that public file and inserts the
//! private memo locally, before a no-replace publication on the target disk.
use super::{
    ledger::{short, Buyer},
    store::sync_dir,
    terms::*,
    ContextHost,
};
use crate::desktop::{free_storage, Engine, MIB};
use crate::plot_identity::{derive_group, memo_size, CONTRACT_BYTES};
use anyhow::{anyhow, ensure, Context, Result};
use chia_bls::{PublicKey, SecretKey};
use coin_protocol::Bytes32;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::ffi::{CStr, CString};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tempfile::{Builder, NamedTempFile, TempDir};

const HEADER: usize = 51;
const MEMO: usize = memo_size(CONTRACT_BYTES);
const TRIALS: u64 = 64;
const BLOCK: usize = 256 << 10;

// Only buyer-side private state ever contains this type.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Keys {
    pub farmer: PublicKey,
    pub contract: Bytes32,
    pub seeds: Vec<Bytes32>,
}

impl Keys {
    pub fn new(farmer: PublicKey, contract: Bytes32, count: usize) -> Result<Self> {
        ensure!(
            farmer != PublicKey::default(),
            "Choose a valid farmer public key"
        );
        Ok(Self {
            farmer,
            contract,
            seeds: (0..count).map(|_| random()).collect::<Result<_>>()?,
        })
    }

    pub fn groups(&self, strength: u8) -> Vec<Bytes32> {
        self.seeds
            .iter()
            .map(|seed| {
                derive_group(
                    seed.as_ref(),
                    &self.farmer,
                    self.contract.as_ref(),
                    strength,
                )
                .0
                .into()
            })
            .collect()
    }

    fn memo(&self, order: &Order, index: usize) -> Result<[u8; MEMO]> {
        let seed = self
            .seeds
            .get(index)
            .context("Missing the private plot seed for this group")?;
        let (id, memo) = derive_group(
            seed.as_ref(),
            &self.farmer,
            self.contract.as_ref(),
            order.offer().strength,
        );
        ensure!(
            order.file(index)?.0 == Bytes32::from(id),
            "Private plot records do not match this order. Restore the original order backup."
        );
        Ok(memo[..MEMO].try_into()?)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Delivery {
    pub order: Bytes32,
    pub index: u32,
    pub member: Option<Member>,
    pub bytes: u64,
    pub digest: Bytes32,
}

/// Slow or remote connections need a sign of progress. Each line stands
/// alone so simultaneous providers never overwrite each other's output.
pub struct Transfer {
    id: String,
    activity: &'static str,
    total: u64,
    offset: u64,
    transferred: u64,
    started: Instant,
    next: u64,
}

impl Transfer {
    pub fn new(file: &Delivery, offset: u64, activity: &'static str) -> Self {
        Self {
            id: short(file.order),
            activity,
            total: file.bytes,
            offset,
            transferred: 0,
            started: Instant::now(),
            next: 10,
        }
    }

    pub fn advance(&mut self, bytes: usize) {
        self.transferred += bytes as u64;
        let elapsed = self.started.elapsed();
        if elapsed.as_secs() < self.next {
            return;
        }
        self.next = elapsed.as_secs() + 30;
        let done = self.offset + self.transferred;
        let percent = 100. * done as f64 / self.total as f64;
        let rate = self.transferred as f64 / elapsed.as_secs_f64() / MIB as f64;
        println!(
            "Order {} · {} · {percent:.1}% · {} of {} MiB · {rate:.1} MiB/s",
            self.id,
            self.activity,
            done / MIB,
            self.total / MIB
        );
    }

    pub fn summary(&self) {
        let seconds = self.started.elapsed().as_secs_f64();
        if self.transferred > 0 && seconds > 0. {
            println!(
                "Uploaded {} bytes in {seconds:.2} s · {:.2} Mbps",
                self.transferred,
                self.transferred as f64 * 8. / seconds / 1e6
            );
        }
    }
}

impl Signed<Delivery> {
    pub fn validate(&self, order: &Order, index: usize) -> Result<()> {
        self.check("delivery", &order.offer().provider)?;
        let d = &self.body;
        ensure!(
            d.order == order.id()?
                && d.index as usize == index
                && index < order.units()
                && d.member.is_some() == order.is_fill(),
            "This delivery is for a different plot group"
        );
        let scale = u64::from(order.members()) << order.offer().network.k();
        ensure!(
            (scale..=6 * scale).contains(&d.bytes),
            "Plot data is outside the size range for this order"
        );
        Ok(())
    }
}

// Command arguments here are exclusively from the local provider.
#[derive(Clone, clap::Args, PartialEq)]
pub struct Resources {
    /// Local device selection, such as cpu or gpu0.
    #[arg(long, short = 'd', default_value = "cpu")]
    pub devices: String,
    /// Host memory limit for the batch producer, for example 4GiB.
    #[arg(long, short = 'M')]
    pub max_host_ram: Option<String>,
    /// GPU memory limit for the batch producer.
    #[arg(long)]
    pub max_vram: Option<String>,
    /// A local folder for temporary plots and scratch.
    #[arg(long, short = 't')]
    pub temp_dir: Option<PathBuf>,
}

impl Resources {
    pub fn practice() -> Self {
        Self {
            devices: "cpu".into(),
            max_host_ram: Some("512M".into()),
            max_vram: None,
            temp_dir: None,
        }
    }
}

pub fn check_layout(ctx: &ContextHost, strength: u8, members: u16) -> Result<()> {
    ensure!(members > 0, "Choose at least one member per file");
    ensure!(
        members == 1 || ctx.groups,
        "This build supports single-member files only"
    );
    ensure!(
        (2..=17.min(ctx.network.k() - 3)).contains(&strength),
        "Unsupported strength on this network"
    );
    Ok(())
}

pub fn check_resources(
    ctx: &ContextHost,
    folder: &Path,
    resources: Option<&Resources>,
    strength: u8,
    members: u16,
    files: u32,
) -> Result<()> {
    let path = CString::new(folder.to_str().context("Choose a UTF-8 folder name")?)?;
    let devices = resources
        .map(|r| CString::new(r.devices.as_str()))
        .transpose()?;
    let ram = resources
        .and_then(|r| r.max_host_ram.as_deref())
        .map(CString::new)
        .transpose()?;
    let vram = resources
        .and_then(|r| r.max_vram.as_deref())
        .map(CString::new)
        .transpose()?;
    let ptr = |value: &Option<CString>| value.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
    let format = CString::new(PLOT_FORMAT)?;
    ensure!(
        (ctx.host.check_resources)(
            path.as_ptr(),
            ptr(&devices),
            ptr(&ram),
            ptr(&vram),
            format.as_ptr(),
            ctx.network.k(),
            strength,
            members,
            files
        ),
        "Check the resource limits above before starting a paid order."
    );
    Ok(())
}

pub fn engine(ctx: &ContextHost, temp: Option<&Path>) -> Result<Engine> {
    let mut builder = Builder::new();
    builder.prefix("xchplot2-market-");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(fs::Permissions::from_mode(0o700));
    }
    let dir = match temp {
        Some(dir) => builder.tempdir_in(fs::canonicalize(dir)?)?,
        None => builder.tempdir()?,
    };
    Engine::with_root(dir, ctx.host.cancelled, ctx.host.available, "market")
        .map_err(anyhow::Error::msg)
}

fn remaining(deliver_by: u64) -> Result<u64> {
    deliver_by
        .checked_sub(now())
        .filter(|v| *v > 0)
        .context("The delivery deadline passed. Settle completed work or reclaim the deposit.")
}

pub struct Product {
    pub file: File,
    pub delivery: Signed<Delivery>,
    _work: TempDir,
}

// A local pricing sample and a paid delivery use the same batch writer,
// assembly and digest pass. Only a paid delivery signs an order.
pub struct FileSpec {
    pub k: u8,
    pub strength: u8,
    pub members: u16,
    pub collection: u8,
    pub group: Bytes32,
    pub raw_member: Option<u16>,
    pub deliver_by: u64,
}

pub struct Prepared {
    file: File,
    pub bytes: u64,
    digest: Bytes32,
    work: TempDir,
}

fn file_digest(engine: &Engine, deliver_by: u64, file: &mut File) -> Result<Bytes32> {
    file.rewind()?;
    let mut h = Sha256::new();
    let mut buf = vec![0; BLOCK];
    loop {
        ensure!(
            !engine.closing() && now() < deliver_by,
            "Stopped while checking the plot file"
        );
        let len = file.read(&mut buf)?;
        if len == 0 {
            break;
        }
        h.update(&buf[..len]);
    }
    file.rewind()?;
    Ok(Bytes32::new(h.finalize().into()))
}

pub fn prepare(engine: &Engine, limits: &Resources, spec: FileSpec) -> Result<Prepared> {
    let FileSpec {
        k,
        strength,
        members,
        collection,
        group,
        raw_member,
        deliver_by,
    } = spec;
    let work = engine.work().map_err(anyhow::Error::msg)?;
    let dir = work.path();
    fs::create_dir(dir.join("out"))?;
    let grouped = members > 1;
    let mut memo = "00".repeat(MEMO);
    let (format, count) = if raw_member.is_some() {
        ensure!(!grouped, "A raw input is one member");
        memo = "\"\"".to_owned();
        ("raw-v2", String::new())
    } else if grouped {
        ("gplot-v2-grouped", format!(" {members}"))
    } else {
        ("gplot-v2", String::new())
    };
    let row = format!(
        "{k} {strength} {} {collection} {format} {group} {memo} out member.gplot{count}\n",
        raw_member.unwrap_or(0)
    );
    fs::write(dir.join("job.tsv"), row)?;
    let mut args = vec![
        "batch",
        "job.tsv",
        "--devices",
        &limits.devices,
        "--compute",
        "off",
        "--no-progress",
    ];
    // The private output and working directory are already inside the
    // requested temporary folder. Passing it as explicit external scratch
    // would force the group builder to reject RAM-backed temporary folders.
    if !grouped && limits.temp_dir.is_some() {
        args.extend(["--temp-dir", "."]);
    }
    if !grouped && limits.devices == "cpu" {
        args.extend(["--cpu-workers", "1"]);
    }
    if let Some(value) = &limits.max_host_ram {
        args.extend(["--max-host-ram", value]);
    }
    if let Some(value) = &limits.max_vram {
        args.extend(["--max-vram", value]);
    }
    engine
        .run(dir, &args, remaining(deliver_by)?, None)
        .map_err(anyhow::Error::msg)?;
    let mut file = File::open(dir.join("out/member.gplot"))
        .context("Plotter did not publish the requested file")?;
    Ok(Prepared {
        bytes: file.metadata()?.len(),
        digest: file_digest(engine, deliver_by, &mut file)?,
        file,
        work,
    })
}

pub fn produce(
    engine: &Engine,
    limits: &Resources,
    order: &Order,
    index: usize,
    member: Option<Member>,
    key: &SecretKey,
) -> Result<Product> {
    order.offer().check_format()?;
    let (group, collection) = match member {
        Some(task) if order.is_fill() => (task.group, task.collection),
        None => order.file(index)?,
        _ => anyhow::bail!("This order is for finished plot files"),
    };
    let Prepared {
        file,
        bytes,
        digest,
        work,
    } = prepare(
        engine,
        limits,
        FileSpec {
            k: order.offer().network.k(),
            strength: order.offer().strength,
            members: order.members(),
            collection,
            group,
            raw_member: member.map(|m| m.index),
            deliver_by: order.deliver_by,
        },
    )?;
    let body = Delivery {
        order: order.id()?,
        index: index as u32,
        member,
        bytes,
        digest,
    };
    let delivery = Signed::new("delivery", body, key)?;
    delivery.validate(order, index)?;
    Ok(Product {
        _work: work,
        file,
        delivery,
    })
}

fn check_header(bytes: &[u8; HEADER], order: &Order, delivery: &Delivery) -> Result<()> {
    let (group, collection) = order.file(delivery.index as usize)?;
    let index = u64::from_le_bytes(bytes[42..50].try_into()?);
    ensure!(
        &bytes[..5] == b"PoS2\x02"
            && bytes[5..37] == group.to_bytes()
            && bytes[37] == order.offer().network.k()
            && bytes[38] == order.offer().strength
            && u16::from_le_bytes(bytes[39..41].try_into()?) == order.members()
            && bytes[41] == collection
            && bytes[50] as usize == MEMO
            && index > (HEADER + MEMO) as u64
            && index < delivery.bytes,
        "The delivered plot header does not match this order. No receipt was issued."
    );
    Ok(())
}

#[derive(Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Destination {
    pub path: PathBuf,
    identity: String,
}

impl Destination {
    pub fn open(ctx: &ContextHost, path: &Path) -> Result<Self> {
        let path = fs::canonicalize(path).with_context(|| {
            format!(
                "Choose an existing destination. Cannot open {}",
                path.display()
            )
        })?;
        ensure!(path.is_dir(), "Choose an output folder");
        let folder = CString::new(path.to_str().context("Choose a UTF-8 output path")?)?;
        let mut id = vec![0 as std::ffi::c_char; 32768];
        ensure!(
            (ctx.host.directory_id)(folder.as_ptr(), std::ptr::null(), id.as_mut_ptr(), id.len())
                && id[0] != 0,
            "Cannot identify the destination. Check the mount and folder permissions for {}.",
            path.display()
        );
        // The shared farm metadata helper writes a terminated UTF-8 identity.
        let identity = unsafe { CStr::from_ptr(id.as_ptr()) }.to_str()?.to_owned();
        Ok(Self { path, identity })
    }

    pub fn check(&self, ctx: &ContextHost) -> Result<()> {
        let expected = CString::new(self.identity.as_str())?;
        let folder = CString::new(self.path.to_str().context("Choose a UTF-8 output path")?)?;
        ensure!(
            fs::canonicalize(&self.path).is_ok_and(|p| p == self.path)
                && (ctx.host.directory_id)(folder.as_ptr(), expected.as_ptr(), std::ptr::null_mut(), 0),
            "The original output folder is missing or the mount changed. Reconnect the original disk at {} and resume.",
            self.path.display()
        );
        Ok(())
    }
}

pub fn filename(ctx: &ContextHost, order: &Order, index: usize, timestamp: u64) -> Result<String> {
    let (group, collection) = order.file(index)?;
    let mut name = [0 as std::ffi::c_char; 256];
    ensure!(
        (ctx.host.plot_name)(
            group.as_ref().as_ptr(),
            order.offer().network.k(),
            order.offer().strength,
            collection,
            order.members(),
            timestamp,
            name.as_mut_ptr(),
            name.len()
        ),
        "Cannot format a plot filename"
    );
    // The C++ plot naming helper writes a terminated ASCII basename.
    Ok(unsafe { CStr::from_ptr(name.as_ptr()) }.to_str()?.into())
}

fn verify(engine: &Engine, path: &Path, order: &Order) -> Result<u64> {
    let args = [
        "verify",
        path.to_str().context("Use a UTF-8 output path")?,
        "--devices",
        "cpu",
        "--full",
        "--trials",
        "64",
        "--json",
    ];
    let raw = engine
        .run(engine.root(), &args, remaining(order.deliver_by)?, None)
        .map_err(anyhow::Error::msg)?;
    let report: serde_json::Value = serde_json::from_slice(&raw)?;
    let n = report["full_proofs_validated"].as_u64().unwrap_or(0);
    ensure!(report["status"]=="verified" && report["trials"]==TRIALS &&
        report["member_count"]==order.members() && report["quality_chains"]==n &&
        report["min_full_proofs_per_member"].as_u64().unwrap_or_default()>0,
        "Could not verify full proofs for every member. No receipt was issued. Retry or stop this order.");
    Ok(n)
}

// Keep two digests in one pass over the stream. The provider signs a file
// with a blank memo. The bytes we expect on disk include the buyer's memo.
struct PlotHashes {
    public: Sha256,
    private: Sha256,
}

impl PlotHashes {
    fn new(header: &[u8; HEADER], memo: &[u8; MEMO]) -> Self {
        let start = Sha256::new().chain_update(header);
        Self {
            public: start.clone().chain_update([0; MEMO]),
            private: start.chain_update(memo),
        }
    }

    fn update(&mut self, bytes: &[u8]) {
        self.public.update(bytes);
        self.private.update(bytes);
    }

    fn check(self, delivery: &Delivery) -> Result<Bytes32> {
        ensure!(
            Bytes32::new(self.public.finalize().into()) == delivery.digest,
            "The file does not match the signed delivery. No receipt was issued."
        );
        Ok(Bytes32::new(self.private.finalize().into()))
    }
}

fn receive_payload(
    engine: &Engine,
    order: &Order,
    d: &Delivery,
    source: &mut impl Read,
    offset: u64,
    mut accept: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let mut remaining = d
        .bytes
        .checked_sub(offset)
        .context("Truncated plot header")?;
    let mut transfer = Transfer::new(d, offset, "receiving");
    let mut buffer = vec![0; BLOCK];
    while remaining != 0 {
        ensure!(
            !engine.closing() && now() < order.deliver_by,
            "Transfer stopped before publication"
        );
        let n = remaining.min(BLOCK as u64) as usize;
        source.read_exact(&mut buffer[..n])?;
        accept(&buffer[..n])?;
        remaining -= n as u64;
        transfer.advance(n);
    }
    Ok(())
}

// A worker contributes a raw-v2 input. No private memo or destination
// path is needed. Keep the verified temporary file alive through handoff.
pub fn receive_member(
    engine: &Engine,
    order: &Order,
    delivery: &Signed<Delivery>,
    source: &mut impl Read,
) -> Result<(NamedTempFile, Published)> {
    let d = &delivery.body;
    let task = d.member.context("Missing member assignment")?;
    ensure!(
        free_storage(engine.available, engine.root()) >= d.bytes + 16 * MIB,
        "Not enough temporary space for this member. Free space and resume the order."
    );
    let mut part = Builder::new().suffix(".raw").tempfile_in(engine.root())?;
    let mut header = [0; HEADER];
    source.read_exact(&mut header)?;
    ensure!(
        &header[..5] == b"pos2\x02"
            && header[5..37] == task.group.to_bytes()
            && header[37] == order.offer().network.k()
            && header[38] == order.offer().strength
            && u16::from_le_bytes(header[39..41].try_into()?) == task.index
            && header[41] == task.collection
            && header[42] == 0,
        "The provider sent a different member. No receipt was issued."
    );
    let mut hash = Sha256::new();
    part.write_all(&header)?;
    hash.update(header);
    receive_payload(engine, order, d, source, HEADER as u64, |bytes| {
        part.write_all(bytes)?;
        hash.update(bytes);
        Ok(())
    })?;
    part.flush()?;
    ensure!(
        Bytes32::new(hash.finalize().into()) == d.digest,
        "The member differs from the signed delivery. No receipt was issued."
    );
    let proofs = verify(engine, part.path(), order)?;
    Ok((
        part,
        Published {
            digest: d.digest,
            proofs,
        },
    ))
}

pub struct Received {
    part: NamedTempFile,
    digest: Bytes32,
    memo: [u8; MEMO],
}

// Read exactly the declared bytes. Neither a peer-supplied filename nor
// an unbounded length can reach a write or the verifier.
pub fn receive(
    ctx: &ContextHost,
    engine: &Engine,
    source: &mut impl Read,
    order: &Order,
    index: usize,
    delivery: &Signed<Delivery>,
    buyer: &Buyer,
) -> Result<Received> {
    delivery.validate(order, index)?;
    let destination = &buyer.destination;
    destination.check(ctx)?;
    let d = &delivery.body;
    ensure!(
        free_storage(engine.available, &destination.path) >= d.bytes + 16 * MIB,
        "The destination needs more space. Free space or reconnect the disk and resume this order."
    );
    let mut part = Builder::new()
        .prefix(".xchplot2-")
        .suffix(".part")
        .tempfile_in(&destination.path)?;
    let mut header = [0; HEADER];
    let mut empty = [0; MEMO];
    source.read_exact(&mut header)?;
    check_header(&header, order, d)?;
    source.read_exact(&mut empty)?;
    ensure!(
        empty == [0; MEMO],
        "Provider sent private memo data. No receipt was issued."
    );
    let memo = buyer.keys()?.memo(order, index)?;
    let mut hashes = PlotHashes::new(&header, &memo);
    part.write_all(&header)?;
    part.write_all(&empty)?;
    receive_payload(engine, order, d, source, (HEADER + MEMO) as u64, |bytes| {
        part.write_all(bytes)?;
        hashes.update(bytes);
        Ok(())
    })?;
    let digest = hashes.check(d)?;
    part.flush()?;
    Ok(Received { part, digest, memo })
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Published {
    pub digest: Bytes32,
    pub proofs: u64,
}

pub fn check_published(
    engine: &Engine,
    order: &Order,
    path: &Path,
    saved: &Published,
) -> Result<()> {
    // Wallet approval can take time. Confirm the same bytes are still on
    // disk before signing, even if a file was moved or replaced meanwhile.
    ensure!(
        fs::symlink_metadata(path).is_ok_and(|m| m.is_file())
            && file_digest(engine, order.deliver_by, &mut File::open(path)?)? == saved.digest,
        "The published file changed or moved. Check the file in the original folder and resume this order."
    );
    Ok(())
}

pub fn publish(
    ctx: &ContextHost,
    engine: &Engine,
    received: Received,
    order: &Order,
    destination: &Destination,
    name: &str,
) -> Result<Published> {
    let Received {
        mut part,
        digest,
        memo,
    } = received;
    let proofs = verify(engine, part.path(), order)?;
    ensure!(!engine.closing(), "Cancelled before publication");
    let file = part.as_file_mut();
    file.seek(SeekFrom::Start(HEADER as u64))?;
    file.write_all(&memo)?;
    file.sync_all()?;
    destination.check(ctx)?;
    let path = destination.path.join(name);
    part.persist_noclobber(&path).map_err(|err| {
        anyhow!(
            "Cannot publish {} without replacing a file. Check the destination and resume. {}",
            path.display(),
            err.error
        )
    })?;
    sync_dir(&destination.path)?;
    Ok(Published { digest, proofs })
}

// Check the same group and private memo even if the file was renamed.
// A match at the original name can still have a second copy. Only a
// verified match to the provider's signed bytes can continue the order.
fn matches_plot(path: &Path, order: &Order, d: &Delivery, memo: &[u8; MEMO]) -> Result<bool> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e.into()),
    };
    if !meta.is_file() || meta.len() != d.bytes {
        return Ok(false);
    }
    let mut file =
        File::open(path).with_context(|| format!("Cannot inspect {}", path.display()))?;
    let mut header = [0; HEADER];
    file.read_exact(&mut header)?;
    if check_header(&header, order, d).is_err() {
        return Ok(false);
    }
    let mut recorded = [0; MEMO];
    file.read_exact(&mut recorded)?;
    Ok(&recorded == memo)
}

pub fn recover(
    engine: &Engine,
    order: &Order,
    index: usize,
    delivery: &Signed<Delivery>,
    buyer: &Buyer,
) -> Result<Option<(PathBuf, Published)>> {
    delivery.validate(order, index)?;
    let d = &delivery.body;
    let memo = buyer.keys()?.memo(order, index)?;
    let mut found: Option<PathBuf> = None;
    for entry in fs::read_dir(&buyer.destination.path)? {
        ensure!(
            !engine.closing(),
            "Cancelled while locating the delivered plot"
        );
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_file() && matches_plot(&path, order, d, &memo)? {
            if let Some(first) = found {
                anyhow::bail!(
                    "Multiple copies of the same plot group were found at {} and {}. Keep one copy in the destination and resume.",
                    first.display(), path.display()
                );
            }
            found = Some(path);
        }
    }
    let Some(path) = found else {
        return Ok(None);
    };

    println!("Checking the previously published file before continuing…");
    // Publication may have stopped just before the final rename. A private
    // staging file isn't a completed, discoverable plot. Never rename or
    // discard a user's file based on its name.
    ensure!(
        path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gplot")),
        "The matching file {} needs a .gplot extension. Rename it in the same folder and resume. No receipt was issued.",
        path.display()
    );
    // Flushing the recovered file also requires write access on Windows.
    let mut options = File::options();
    options.read(true);
    #[cfg(windows)]
    options.write(true);
    let mut file = options.open(&path).with_context(|| {
        format!(
            "Cannot reopen {} for verification. Check permissions.",
            path.display()
        )
    })?;
    let mut header = [0; HEADER];
    let mut recorded = [0; MEMO];
    file.read_exact(&mut header)?;
    check_header(&header, order, d)?;
    file.read_exact(&mut recorded)?;
    ensure!(
        recorded == memo,
        "Plot memo changed. Restore the original file before resuming."
    );
    let mut hashes = PlotHashes::new(&header, &memo);
    let mut buffer = vec![0; BLOCK];
    loop {
        ensure!(
            !engine.closing() && now() < order.deliver_by,
            "Stopped while checking the delivered plot"
        );
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hashes.update(&buffer[..n]);
    }
    let digest = hashes.check(d)?;
    let proofs = verify(engine, &path, order)?;
    file.sync_all()?;
    sync_dir(&buyer.destination.path)?;
    Ok(Some((path, Published { digest, proofs })))
}
