//! Shared operator command for the full desktop and the relay-only build.
//! Neither path opens a wallet or connects to a Chia node.
use super::{
    catalog, directory, lan, pool, relay::Meter, terms::*, transport::*, Bind, ContextHost, Store,
};
use anyhow::{ensure, Context, Result};
use clap::Args;
use std::io::{self, Write};

#[derive(Args, Default)]
pub(super) struct Pool {
    #[command(flatten)]
    pub(super) listener: Bind,
    /// Anyone with the address and certificate pin may list or join.
    #[arg(long)]
    pub public: bool,
    /// Introduce another consenting public pool by link. Repeat up to 8 times.
    #[arg(long, requires = "public", value_name = "POOL")]
    pub(super) peer: Vec<String>,
    /// Monthly forwarded bytes in UTC. New public pools default to 100GiB.
    /// Use 0 for introductions only or unlimited. Remembers your selection.
    #[arg(long,value_name="SIZE",value_parser=parse_limit)]
    pub(super) relay_limit: Option<u64>,
}

// Match the desktop's binary K/M/G/T suffixes in both binaries without
// depending on C++ in the relay-only build.
fn parse_limit(text: &str) -> Result<u64> {
    if text == "unlimited" {
        return Ok(u64::MAX);
    }
    let invalid = "Use a size such as 50GiB, 0 for introductions only, or unlimited";
    let end = text
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(text.len());
    let power = match text[end..].to_ascii_lowercase().as_str() {
        "" | "b" => 0,
        "k" | "kb" | "kib" => 10,
        "m" | "mb" | "mib" => 20,
        "g" | "gb" | "gib" => 30,
        "t" | "tb" | "tib" => 40,
        _ => anyhow::bail!(invalid),
    };
    let decimal = &text[..end];
    let (whole, fraction) = decimal.split_once('.').unwrap_or((decimal, ""));
    ensure!(
        !whole.is_empty() && fraction.len() <= 16 && !decimal.ends_with('.'),
        invalid
    );
    let scale = 10u128.pow(fraction.len() as u32);
    let base = u128::from(whole.parse::<u64>().context(invalid)?);
    let part = if fraction.is_empty() {
        0
    } else {
        fraction.parse::<u128>().context(invalid)?
    };
    let bytes = (base << power) + ((part << power) / scale);
    ensure!(
        bytes < u128::from(u64::MAX) && (part == 0 || bytes > 0),
        invalid
    );
    Ok(bytes as u64)
}

impl Pool {
    pub(super) fn serve(
        self,
        store: &Store,
        network: Network,
        desktop: Option<(&ContextHost, lan::Announce)>,
        stop: impl Fn() -> bool,
    ) -> Result<()> {
        ensure!(
            self.peer.len() <= pool::MAX_PEERS,
            "Introduce at most {} public pools",
            pool::MAX_PEERS
        );
        let mut peers = Vec::new();
        for text in self.peer {
            let link = if let Some((ctx, _)) = &desktop {
                catalog::resolve(ctx, &text)?
            } else {
                text.parse()?
            };
            ensure!(link.is_public_pool() && directory::public_endpoint(link.endpoint,network),
                "Introduce only a consenting, publicly reachable pool. Private invitations must stay private.");
            if !peers.contains(&link.endpoint) {
                peers.push(link.endpoint);
            }
        }
        let (socket, advertised) = self.listener.bind(network, 18460)?;
        let tls = Listener::new(&store.identity, !self.public)?;
        let invitation = tls.link(advertised, Role::Pool)?;
        let meter = Meter::start(store, self.relay_limit, self.public)?;
        let progress = desktop
            .as_ref()
            .map(|(ctx, _)| *ctx)
            .filter(|ctx| ctx.progress_json);
        let standalone = desktop.is_none();
        let _lan = if let Some((ctx, announce)) = desktop {
            lan::Lan::announce(ctx, announce, invitation, socket.local_addr()?)?
        } else {
            None
        };
        println!(
            "{} pool · {network:?} · Ctrl+C to stop",
            if self.public { "Public" } else { "Private" }
        );
        println!("This host relays encrypted plot data and holds no funds.");
        if !self.public {
            println!("Share this link only with invited buyers and providers.");
        }
        if standalone {
            let path = store.root.join("pool.link");
            let mut file = tempfile::NamedTempFile::new_in(&store.root)?;
            writeln!(file, "{invitation}")?;
            file.as_file().sync_all()?;
            file.persist(&path)?;
            super::store::sync_dir(&store.root)?;
            println!(
                "Pool ID  {} · link saved at {}",
                super::ledger::short(tls.pin()),
                path.display()
            );
        }
        if let Some(ctx) = progress {
            ctx.event(
                "invitation",
                serde_json::json!({
                    "kind":"pool", "public":self.public, "link":invitation.to_string(),
                }),
            );
        } else if !standalone || self.public {
            println!("Pool link  {invitation}");
        }
        io::stdout().flush()?;
        let result = pool::serve(socket, tls, network, peers, meter.clone(), stop);
        meter.finish()?;
        result
    }
}

#[cfg(feature = "relay")]
pub fn standalone() -> Result<()> {
    use clap::Parser;
    use std::fs;
    use std::sync::atomic::{AtomicBool, Ordering};
    #[derive(Parser)]
    #[command(
        name = "xchplot2-relay",
        about = "Host an xchplot2 paid compute pool. Experimental, test coins only."
    )]
    struct Options {
        /// Keep the pool identity, invitation and monthly transfer usage here.
        #[arg(long, value_name = "DIR")]
        state: std::path::PathBuf,
        /// Only test networks are supported.
        #[arg(long, value_enum, default_value = "testnet11")]
        network: Network,
        #[command(flatten)]
        pool: Pool,
    }
    let opts = Options::parse();
    let root = opts
        .state
        .join(format!("{:?}", opts.network).to_lowercase());
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(&root)?;
    let metadata = fs::symlink_metadata(&root)?;
    ensure!(
        metadata.is_dir(),
        "Choose a private state directory without a link"
    );
    static STOP: AtomicBool = AtomicBool::new(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        // SAFETY: geteuid takes no arguments and has no preconditions.
        ensure!(
            metadata.mode() & 0o077 == 0 && metadata.uid() == unsafe { libc::geteuid() },
            "Only the account running the relay may access its state directory"
        );
        extern "C" fn stop(_: libc::c_int) {
            STOP.store(true, Ordering::Relaxed);
        }
        for sig in [libc::SIGINT, libc::SIGTERM] {
            // SAFETY: the process owns these handlers. They perform only a
            // lock-free flag store and never touch the open sockets or files.
            let prior = unsafe { libc::signal(sig, stop as *const () as libc::sighandler_t) };
            ensure!(prior != libc::SIG_ERR, "Cannot install shutdown handler");
        }
    }
    let store = Store::at(root, true)?;
    opts.pool
        .serve(&store, opts.network, None, || STOP.load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn relay_size_uses_binary_units_and_fails_closed() -> Result<()> {
        assert_eq!(parse_limit("0")?, 0);
        assert_eq!(parse_limit("1.5g")?, 1536 << 20);
        assert_eq!(parse_limit("50GiB")?, 50 << 30);
        assert_eq!(parse_limit("0.25TB")?, 1 << 38);
        for s in [
            "",
            ".",
            "-1",
            "1Gb/day",
            "nan",
            "18446744073709551615",
            "40000000TiB",
        ] {
            assert!(parse_limit(s).is_err());
        }
        Ok(())
    }
}
