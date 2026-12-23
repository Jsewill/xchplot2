//! Paid compute runs separately from the volunteer compute pool.
//! Only public plot identities and dedicated market signatures cross the wire.
mod admission;
mod billing;
mod catalog;
mod demo;
mod direct;
mod directory;
mod earn;
mod estimate;
mod exchange;
mod fees;
mod fill;
mod find;
mod guide;
mod handoff;
mod hire;
mod lan;
mod ledger;
mod listing;
mod node;
mod node_reader;
mod plot;
mod pool;
mod purchase;
mod relay;
pub(crate) mod server;
mod settlement;
mod store;
mod terms;
mod transport;

use crate::desktop::DesktopHost;
use anyhow::{ensure, Context, Result};
use clap::{Args, CommandFactory, Parser, Subcommand};
use std::io::{self, IsTerminal, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, UdpSocket};
use store::Store;
use terms::*;
use transport::Link;

#[derive(Parser)]
#[command(
    name = "xchplot2 market",
    bin_name = "xchplot2 market",
    disable_help_subcommand = true,
    about = "Trade plotting work directly or through a pool (experimental, test coins only).",
    after_help = "Run xchplot2 market for guided setup or market demo for a local order.\nUse market hire --fill DIR to add a worker to a running fill.\nProviders receive public plot IDs. Your keys and private plot memos stay with you.\nThe payment contract is experimental. Each delivery requires buyer acknowledgment."
)]
struct Options {
    #[command(flatten)]
    node: node::Config,
    #[command(subcommand)]
    action: Option<Command>,
    /// Keep separate orders, links and identities for this profile.
    #[arg(long, global = true, default_value = "default")]
    profile: String,
    /// Only test networks are supported.
    #[arg(long, global = true, value_enum, default_value = "testnet11")]
    network: Network,
}

#[derive(Subcommand)]
enum Command {
    /// Try a small paid order on this computer. No wallet or Chia needed.
    Demo {
        /// Use a direct invitation instead of a private pool.
        #[arg(long)]
        direct: bool,
    },
    /// Offer your own hardware for a price per plot member.
    Earn(earn::Earn),
    /// Estimate your costs and selling price locally. No listing or wallet.
    Estimate(estimate::Estimate),
    /// Browse nearby and saved pools. Use --public for live community pools.
    Find(find::Find),
    /// Check a pool with a 64 KiB encrypted transfer. No wallet, listing or order.
    Check {
        /// Saved pool or room name. Omit or use - to paste a link.
        #[arg(default_value = "-")]
        pool: String,
        /// Select a live community pool automatically.
        #[arg(long, conflicts_with = "pool")]
        public: bool,
    },
    /// Remember an invitation, pool or community directory for this profile.
    Save {
        name: String,
        /// A market link. Omit or use - to paste it privately.
        #[arg(conflicts_with = "directory")]
        link: Option<String>,
        /// A directory file, HTTPS URL or public pool introducing others.
        #[arg(long, value_name = "SOURCE")]
        directory: Option<String>,
    },
    /// Remove a saved name without affecting any orders.
    Forget { name: String },
    /// Make a private invitation using outbound connections on a public pool.
    Room {
        /// Short name for this room on this computer.
        name: String,
        /// Select a public pool by name or link. Omit for automatic selection.
        pool: Option<String>,
    },
    /// Buy verified files or hire workers for a running fill within a fixed budget.
    Hire(hire::Hire),
    /// Show local orders. Add --chain to check payments.
    Status {
        /// Show only orders matching this ID.
        id: Option<String>,
        #[arg(long)]
        chain: bool,
    },
    /// Continue a buyer's order, including interrupted receipts.
    Resume {
        id: String,
        /// Updated route to the same provider. Use - to paste it.
        #[arg(long, value_name = "LINK")]
        link: Option<String>,
    },
    /// Ask the provider to stop and settle accepted work only.
    Cancel {
        id: String,
        /// Stop accepting work on a provider profile after pausing earn.
        #[arg(long, conflicts_with = "link")]
        provider: bool,
        /// Updated route to the same provider. Use - to paste it.
        #[arg(long, value_name = "LINK")]
        link: Option<String>,
    },
    /// Review provider earnings. Add --submit to claim them.
    Settle(billing::Settle),
    /// Review expired or incorrect deposits. Add --submit to recover them.
    Refund(billing::Settle),
    /// Return a new deposit before plotting starts. Preview unless --submit is given.
    Undo(billing::Settle),
    /// Host a paid pool. Buyers and providers only need outbound connections.
    Pool {
        #[command(flatten)]
        options: server::Pool,
        #[command(flatten)]
        announce: lan::Announce,
    },
    /// List live provider prices without ordering or connecting a wallet.
    Offers {
        /// Saved names or links. Use - to paste a private link.
        #[arg(required_unless_present = "public")]
        links: Vec<String>,
        /// Compare sellers across live community pools.
        #[arg(long, conflicts_with = "links")]
        public: bool,
    },
}

#[derive(Args, Default)]
struct Bind {
    /// Listen here. Defaults to the LAN address or loopback on the simulator.
    #[arg(long)]
    listen: Option<SocketAddr>,
    /// Reachable IP:port to put in the link when forwarding a port.
    #[arg(long)]
    advertise: Option<SocketAddr>,
}

impl Bind {
    fn bind(&self, network: Network, port: u16) -> Result<(TcpListener, SocketAddr)> {
        let addr = if let Some(addr) = self.listen {
            addr
        } else if network == Network::Simulator {
            SocketAddr::new(Ipv4Addr::LOCALHOST.into(), 0)
        } else {
            let udp = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0))?;
            udp.connect((Ipv4Addr::new(192, 0, 2, 1), 9))
                .context("Cannot choose an address. Use --listen IP:PORT.")?;
            let ip = udp.local_addr()?.ip();
            ensure!(
                matches!(ip,IpAddr::V4(a) if a.is_private()),
                "Use --listen IP:PORT to choose your network interface"
            );
            SocketAddr::new(ip, port)
        };
        ensure!(
            network != Network::Simulator || addr.ip().is_loopback(),
            "Use a loopback address for simulator tests"
        );
        let listener=TcpListener::bind(addr).with_context(||format!("Cannot listen on {addr}. Check this address or choose another port with --listen IP:PORT."))?;
        let advertised = self.advertise.unwrap_or(listener.local_addr()?);
        transport::check_addr(advertised)?;
        ensure!(
            network != Network::Simulator || advertised.ip().is_loopback(),
            "Keep simulator links on this computer"
        );
        Ok((listener, advertised))
    }
}

fn link(text: &str, network: Network) -> Result<Link> {
    let link: Link = if text == "-" {
        if io::stdin().is_terminal() {
            eprint!("Paste a market link and press Enter  ");
            io::stderr().flush()?;
        }
        let mut buf = String::new();
        io::stdin().read_line(&mut buf)?;
        buf.trim().parse()?
    } else {
        text.parse()?
    };
    link.check_network(network)?;
    Ok(link)
}

fn when(timestamp: u64) -> String {
    let Ok(date) = time::OffsetDateTime::from_unix_timestamp(timestamp as i64) else {
        return "invalid deadline".into();
    };
    format!(
        "{} {:02}:{:02}:{:02} UTC",
        date.date(),
        date.hour(),
        date.minute(),
        date.second()
    )
}

struct ContextHost {
    node: node::Config,
    host: DesktopHost,
    network: Network,
    profile: String,
    groups: bool,
}

impl ContextHost {
    fn store(&self, role: &str, write: bool) -> Result<Store> {
        Store::open(
            self.host.host_path,
            self.network,
            &self.profile,
            role,
            write,
        )
    }

    fn command(&self) -> String {
        let mut command = "xchplot2 market".to_owned();
        if self.network == Network::Simulator {
            command.push_str(" --network simulator");
        }
        if self.profile != "default" {
            command.push_str(" --profile ");
            command.push_str(&self.profile);
        }
        command
    }
}

pub(crate) fn run(args: &[&str], groups: bool, host: DesktopHost) -> Result<()> {
    let opts = match Options::try_parse_from(std::iter::once("market").chain(args.iter().copied()))
    {
        Ok(opts) => opts,
        Err(error) if !error.use_stderr() || args.is_empty() => {
            error.print()?;
            return Ok(());
        }
        Err(error) => return Err(error.into()),
    };
    let network = opts.network;
    let ctx = ContextHost {
        node: opts.node,
        host,
        network,
        profile: opts.profile,
        groups,
    };
    match opts.action {
        Some(Command::Estimate(options))
            if options == estimate::Estimate::default()
                && io::stdin().is_terminal()
                && io::stdout().is_terminal() =>
        {
            guide::estimate(&ctx)
        }
        Some(command) => execute(&ctx, command),
        None if io::stdin().is_terminal() && io::stdout().is_terminal() => guide::run(&ctx),
        None => Ok(Options::command().print_help()?),
    }
}

fn execute(ctx: &ContextHost, command: Command) -> Result<()> {
    let network = ctx.network;
    match command {
        Command::Demo { direct } => demo::run(ctx, direct),
        Command::Find(args) => find::run(ctx, args),
        Command::Check { pool, public } => {
            let link = if public {
                let selected = find::first_public(ctx)?;
                println!(
                    "{} · {} · ID {}",
                    selected.name,
                    selected.link.endpoint.addr,
                    ledger::short(selected.link.endpoint.pin)
                );
                selected.link
            } else {
                catalog::resolve(ctx, &pool)?
            };
            pool::check(link, network, ctx.host.cancelled)
        }
        Command::Save {
            name,
            link,
            directory,
        } => catalog::save_input(ctx, &name, link.as_deref(), directory.as_deref()),
        Command::Forget { name } => catalog::forget(ctx, &name),
        Command::Room { name, pool } => {
            let relay = if let Some(text) = pool {
                let link = catalog::resolve(ctx, &text)?;
                ensure!(pool::introduce(link, network)?.0, pool::LIMITED);
                link
            } else {
                find::first_public(ctx)?.link
            };
            let room = relay.new_room()?;
            catalog::save(ctx, &name, catalog::Saved::Link(room))?;
            println!("Private room · both sides connect out. Anyone with this invitation can participate.\nRoom link  {room}");
            Ok(())
        }
        Command::Pool { options, announce } => options.serve(
            &ctx.store("pool", true)?,
            ctx.network,
            Some((ctx, announce)),
            || (ctx.host.cancelled)(),
        ),
        Command::Offers { links, public } => hire::display(ctx, &links, public),
        Command::Earn(args) => earn::run(ctx, args),
        Command::Estimate(args) => estimate::run(ctx, args),
        Command::Hire(args) => hire::hire(ctx, args),
        Command::Status { id, chain } => billing::status(ctx, id.as_deref(), chain),
        Command::Resume { id, link } => hire::resume(ctx, &id, false, link.as_deref()),
        Command::Cancel {
            id, provider: true, ..
        } => earn::cancel(ctx, &id),
        Command::Cancel { id, link, .. } => hire::resume(ctx, &id, true, link.as_deref()),
        Command::Settle(args) => billing::settle(ctx, args, billing::Purpose::Payout),
        Command::Refund(args) => billing::settle(ctx, args, billing::Purpose::Refund),
        Command::Undo(args) => billing::settle(ctx, args, billing::Purpose::Undo),
    }
}
