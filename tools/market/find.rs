//! A link is always just that link. Only an explicit public search consults
//! introducers. A pool can't recursively send the browser around the network.
use super::{
    catalog::{self, Pool, Saved},
    directory,
    lan::{Discovery, Lan},
    ledger::short,
    pool, store,
    terms::*,
    transport::*,
    ContextHost,
};
use anyhow::{ensure, Context, Result};
use clap::Args;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::time::Instant;

#[derive(Args, Default)]
pub struct Find {
    /// List routes as JSON. Private invitations are identified only by their saved name.
    #[arg(long)]
    json: bool,
    /// Find live public relays, using saved directories or the project list.
    #[arg(long, conflicts_with_all=["saved_only","discovery","interface"])]
    pub public: bool,
    /// List this profile's names without making any network requests.
    #[arg(long, conflicts_with_all=["discovery","interface","directory"])]
    pub saved_only: bool,
    /// Include nearby public pools. On by default for a local search.
    #[arg(long, value_enum)]
    pub discovery: Option<Discovery>,
    /// Only look for nearby pools on this interface.
    #[arg(long)]
    pub interface: Option<String>,
    /// Read this directory (file, HTTPS URL or public pool link) for this search.
    #[arg(long, value_name = "SOURCE")]
    pub directory: Vec<String>,
}

#[derive(Serialize, Deserialize)]
struct Cache {
    // Reuse connections only within the same set of user-selected directories.
    sources: coin_protocol::Bytes32,
    checked: u64,
    endpoints: Vec<Endpoint>,
}

impl Cache {
    fn valid(&self, key: coin_protocol::Bytes32, network: Network) -> bool {
        self.sources == key
            && now()
                .checked_sub(self.checked)
                .is_some_and(|age| age < 7 * 86400)
            && self.endpoints.len() <= directory::MAX_POOLS
            && self
                .endpoints
                .iter()
                .all(|ep| directory::public_endpoint(*ep, network))
    }
}

fn directories(
    ctx: &ContextHost,
    args: &Find,
    book: &catalog::Book,
) -> Result<Vec<(String, String)>> {
    if !args.directory.is_empty() {
        return args
            .directory
            .iter()
            .enumerate()
            .map(|(n, uri)| {
                Ok((
                    format!("Directory {}", n + 1),
                    directory::location(uri, ctx.network)?,
                ))
            })
            .collect();
    }
    let mut dirs: Vec<_> = book
        .iter()
        .filter_map(|(name, saved)| match saved {
            Saved::Directory(path) => Some((name.clone(), path.clone())),
            _ => None,
        })
        .collect();
    if args.public && dirs.is_empty() {
        ensure!(ctx.network != Network::Simulator,
            "For a simulator public market, save a local directory with {} save local --directory FILE",ctx.command());
        dirs.push(("xchplot2".to_owned(), directory::PROJECT.to_owned()));
    }
    Ok(dirs)
}

fn public_pool(endpoint: Endpoint, source: &str) -> Pool {
    Pool {
        name: format!("Pool {}", short(endpoint.pin)),
        source: source.to_owned(),
        link: Link {
            role: Role::Pool,
            endpoint,
            token: None,
        },
    }
}

fn unique(pools: &mut Vec<Pool>) {
    let mut routes = HashSet::new();
    pools.retain(|p| routes.insert(p.link));
}

fn load_sources(ctx: &ContextHost, dirs: &[(String, String)]) -> Result<Vec<Pool>> {
    let mut pools = Vec::new();
    let mut routes = HashSet::new();
    let mut loaded = 0;
    for (name, location) in dirs {
        ensure!(!(ctx.host.cancelled)(), "Cancelled");
        match directory::read(location, name, ctx.network) {
            Ok(rows) => {
                loaded += 1;
                pools.extend(
                    rows.into_iter()
                        .filter(|row| routes.insert(row.link))
                        .take(directory::MAX_POOLS - pools.len()),
                );
                if pools.len() == directory::MAX_POOLS {
                    break;
                }
            }
            Err(e) => eprintln!("Directory {name} is unavailable. {e:#}"),
        }
    }
    ensure!(
        loaded > 0 || dirs.is_empty(),
        "No directory could be read. Check the source or use a saved pool."
    );
    Ok(pools)
}

fn local(ctx: &ContextHost, args: &Find, book: &catalog::Book) -> Result<Vec<Pool>> {
    let mut pools = Vec::new();
    for (name, saved) in book {
        match saved {
            Saved::Link(link) => pools.push(Pool {
                name: name.clone(),
                source: "Saved".into(),
                link: *link,
            }),
            Saved::Directory(_) if args.saved_only && !args.json => {
                println!("  {name} · Community directory")
            }
            _ => {}
        }
    }
    if !args.saved_only {
        ensure!(
            args.discovery != Some(Discovery::Off) || args.interface.is_none(),
            "Use --interface with LAN discovery on"
        );
        if args.discovery != Some(Discovery::Off) {
            match Lan::nearby(ctx, args.interface.as_deref()) {
                Ok(rows) => pools.extend(rows),
                Err(e) if args.interface.is_some() => return Err(e),
                Err(e) => eprintln!("{e:#}"),
            }
        }
        let dirs = directories(ctx, args, book)?;
        match load_sources(ctx, &dirs) {
            Ok(rows) => pools.extend(rows),
            Err(e) if !pools.is_empty() => eprintln!("{e:#}"),
            Err(e) => return Err(e),
        }
        unique(&mut pools);
    } else if book.is_empty() && !args.json {
        println!(
            "No saved names in this profile. Save an invitation with {} save NAME -.",
            ctx.command()
        );
    }
    Ok(pools)
}

pub fn public(ctx: &ContextHost, args: &Find) -> Result<Vec<Pool>> {
    let sources = directories(ctx, args, &catalog::saved(ctx)?)?;
    let key = digest(serde_json::to_vec(&sources)?);
    let cache = catalog::root(ctx, false)
        .ok()
        .filter(|p| !p.as_os_str().is_empty())
        .and_then(|dir| {
            store::read::<Cache>(&dir.join("recent.json"))
                .ok()
                .flatten()
        })
        .filter(|c| c.valid(key, ctx.network));
    let mut seeds = match load_sources(ctx, &sources) {
        Ok(rows) => rows,
        Err(_) if cache.is_some() => {
            eprintln!("Trying recently confirmed public pools.");
            Vec::new()
        }
        Err(e) => return Err(e),
    };
    let mut seen = HashSet::new();
    let mut found = Vec::new();
    let mut more = Vec::new();
    if let Some(cache) = cache {
        more.extend(
            cache
                .endpoints
                .into_iter()
                .map(|p| public_pool(p, "Recent")),
        );
    }
    // Authenticate each published address. Only the chosen directories'
    // original seeds may introduce others. Never follow another layer.
    for first in [true, false] {
        if !first {
            seeds = std::mem::take(&mut more);
        }
        seeds.retain(|p| seen.insert(p.link.endpoint));
        let limit = directory::MAX_POOLS.saturating_sub(found.len());
        seeds.truncate(limit);
        for chunk in seeds.chunks(8) {
            ensure!(!(ctx.host.cancelled)(), "Cancelled");
            std::thread::scope(|scope| {
                let checks: Vec<_> = chunk
                    .iter()
                    .map(|row| {
                        (
                            row,
                            scope.spawn(move || {
                                let start = Instant::now();
                                pool::introduce(row.link, ctx.network)
                                    .map(|peers| (start.elapsed(), peers))
                            }),
                        )
                    })
                    .collect();
                for (row, task) in checks {
                    if let Ok(Ok((elapsed, (available, peers)))) = task.join() {
                        if available {
                            found.push((elapsed, row.clone()));
                        }
                        if first {
                            more.extend(peers.into_iter().map(|p| public_pool(p, "Introduced")));
                        }
                    }
                }
            });
        }
    }
    found.sort_by_key(|(elapsed, _)| *elapsed);
    let mut pins = HashSet::new();
    let found = found
        .into_iter()
        .map(|(_, p)| p)
        .filter(|p| pins.insert(p.link.endpoint.pin))
        .collect::<Vec<_>>();
    ensure!(!found.is_empty(),
        "No public pool is online here yet. Try a saved pool or invitation, or add a community with {} save community --directory SOURCE.", ctx.command());
    let remember = || -> Result<()> {
        let dir = catalog::root(ctx, true)?;
        let _lock = store::Store::lock(&dir)?;
        let cache = Cache {
            sources: key,
            checked: now(),
            endpoints: found.iter().map(|p| p.link.endpoint).collect(),
        };
        store::save(&dir.join("recent.json"), &cache, true)
    };
    if let Err(e) = remember() {
        eprintln!("Public pools are available but their addresses could not be saved. {e:#}");
    }
    Ok(found)
}

fn live_pools(ctx: &ContextHost) -> Result<Vec<Pool>> {
    let args = Find {
        public: true,
        ..Find::default()
    };
    public(ctx, &args)
}

pub fn live(ctx: &ContextHost) -> Result<Vec<Link>> {
    Ok(live_pools(ctx)?.into_iter().map(|p| p.link).collect())
}

pub fn first_public(ctx: &ContextHost) -> Result<Pool> {
    live_pools(ctx)?
        .into_iter()
        .next()
        .context("No public pool is available")
}

fn print(rows: &[Pool], show_links: bool) {
    for (i, p) in rows.iter().enumerate() {
        println!(
            "  {}   {} · {} · {}\n      {} · ID {}",
            i + 1,
            p.name,
            p.scope(),
            p.source,
            p.link.endpoint.addr,
            short(p.link.endpoint.pin)
        );
        if show_links && p.link.is_public_pool() && p.source != "Saved" {
            println!("      {}", p.link);
        }
    }
}

pub fn run(ctx: &ContextHost, args: Find) -> Result<()> {
    let mut names = Vec::new();
    let rows = if args.public {
        public(ctx, &args)?
    } else {
        let book = catalog::saved(ctx)?;
        if args.json && args.saved_only {
            names.extend(
                book.iter()
                    .filter(|(_, saved)| matches!(saved, Saved::Directory(_)))
                    .map(|(name, _)| name.clone()),
            );
        }
        local(ctx, &args, &book)?
    };
    if args.json {
        let pools: Vec<_> = rows
            .iter()
            .map(|pool| {
                let public = pool.link.is_public_pool();
                serde_json::json!({
                    "name": pool.name, "scope": pool.scope(), "source": pool.source,
                    "route": pool.link.endpoint.addr, "id": pool.link.endpoint.pin.to_string(),
                    "direct": pool.link.role == Role::Provider, "public": public,
                    "link": public.then(|| pool.link.to_string()),
                })
            })
            .collect();
        println!(
            "{}",
            serde_json::json!({
                "market": true, "network": ctx.network, "profile": ctx.profile, "pools": pools,
                "directories": names, "savedOnly": args.saved_only, "public": args.public,
            })
        );
        return Ok(());
    }
    print(&rows, true);
    if rows.is_empty() && !args.saved_only {
        println!(
            "No pools found. Try {} find --public or save an invitation with {} save NAME -.",
            ctx.command(),
            ctx.command()
        );
    }
    Ok(())
}

pub fn pick(ctx: &ContextHost, public_search: bool) -> Result<Pool> {
    let args = Find {
        public: public_search,
        ..Find::default()
    };
    let mut rows = if public_search {
        public(ctx, &args)?
    } else {
        local(ctx, &args, &catalog::saved(ctx)?)?
    };
    ensure!(
        !rows.is_empty(),
        "No pools in this view. Try public or paste an invitation."
    );
    print(&rows, false);
    let n = super::guide::count("Select a pool", rows.len() as u32)?;
    Ok(rows.swap_remove(n as usize - 1))
}

pub fn guided(ctx: &ContextHost) -> Result<()> {
    use super::{guide, Command};
    println!("  1   Nearby, saved and community pools");
    println!("  2   Public market · find live pools online");
    println!("  3   Save an invitation");
    println!("  4   Use a community directory");
    println!("  5   Make a private room · no inbound ports");
    let action = guide::count("Choose", 5)?;
    if action >= 3 {
        let name = guide::ask("Save as (a short name)", None)?;
        return match action {
            3 => catalog::save_input(
                ctx,
                &name,
                Some(&guide::ask("Paste invitation", None)?),
                None,
            ),
            4 => catalog::save_input(
                ctx,
                &name,
                None,
                Some(&guide::ask("HTTPS URL, pool link or directory file", None)?),
            ),
            _ => super::execute(ctx, Command::Room { name, pool: None }),
        };
    }
    let row = pick(ctx, action == 2)?;
    let selected = Some(row.link);
    println!(
        "{} · {} · {}",
        row.name,
        row.scope(),
        row.link.endpoint.addr
    );
    println!("  1   See prices · no wallet needed\n  2   Buy plots\n  3   Save under a name");
    if row.link.role != Role::Provider {
        println!("  4   Offer this computer");
    }
    if ctx.groups {
        println!("  5   Hire for a running fill");
    }
    if row.link.is_public_pool() {
        println!("  6   Create a private room here");
    }
    if row.link.role != Role::Provider {
        println!("  7   Check the relay · 64 KiB, no wallet needed");
    }
    let action = guide::input("Choose", Some("1"), |s| match s {
        "1" | "2" | "3" => Ok(s.to_owned()),
        "4" if row.link.role != Role::Provider => Ok(s.to_owned()),
        "5" if ctx.groups => Ok(s.to_owned()),
        "6" if row.link.is_public_pool() => Ok(s.to_owned()),
        "7" if row.link.role != Role::Provider => Ok(s.to_owned()),
        _ => anyhow::bail!("Select one of the available actions."),
    })?;
    match action.as_str() {
        "1" => super::hire::display(ctx, &[row.link.to_string()], false, false),
        "2" | "5" => super::hire::guided(ctx, action == "5", selected),
        "3" => catalog::save(ctx, &guide::ask("Save as", None)?, Saved::Link(row.link)),
        "4" => super::earn::guided(ctx, false, selected),
        "7" => pool::check(row.link, ctx.network, ctx.host.cancelled),
        _ => super::execute(
            ctx,
            Command::Room {
                name: guide::ask("Save room as", None)?,
                pool: Some(row.link.to_string()),
            },
        ),
    }
}
