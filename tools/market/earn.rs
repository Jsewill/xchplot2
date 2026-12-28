//! A paid worker has a hard member limit per invocation or, when explicitly
//! left on, per prepaid order. It never subscribes a volunteer worker.
use super::{
    billing::{self, Submission},
    catalog,
    exchange::{Chain, Provider},
    find, guide,
    ledger::{resolve, short, Record},
    node::Node,
    plot::{self, Resources},
    pool,
    terms::*,
    transport::*,
    Bind, ContextHost,
};
use crate::desktop::Engine;
use anyhow::{bail, ensure, Context, Result};
use clap::Args;
use std::io::{self, Write};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Args)]
pub struct Earn {
    /// Check the selected hardware and temporary space without offering work.
    #[arg(long, conflicts_with_all=["pool","listen","advertise","auto_settle","allow_wallet"])]
    check: bool,
    /// Price per member in wallet units. Required unless checking hardware.
    #[arg(long, required_unless_present = "check")]
    price: Option<String>,
    /// Provider's receiving address, txch1… on the test network.
    #[arg(long, required_unless_present = "check")]
    payout: Option<String>,
    /// XCH or a full CAT asset ID.
    #[arg(long, default_value = "XCH")]
    asset: Asset,
    /// Join a pool or room by saved name or link. Omit for a private direct link.
    #[arg(long,conflicts_with_all=["listen","advertise"])]
    pool: Option<String>,
    /// Automatically list on a live public pool. Your ID, price and payout address are public.
    #[arg(long,conflicts_with_all=["pool","listen","advertise","check","allow_wallet"])]
    public: bool,
    /// Skip direct connections to buyers. Relay all transfers through a pool.
    #[arg(long, conflicts_with = "check")]
    relay_only: bool,
    /// Keep serving prepaid orders. Automatically settle and confirm each payout first.
    #[arg(long, conflicts_with_all=["check","allow_wallet"])]
    continuous: bool,
    /// Member limit. Defaults to 1 in total, or 1024 per order with --continuous.
    #[arg(long, value_parser=clap::value_parser!(u32).range(1..))]
    max_members: Option<u32>,
    /// Largest file offered in members. Only one file can await payment.
    #[arg(long, default_value_t = 1)]
    group_members: u16,
    /// Offer work at this strength.
    #[arg(short = 's', long, default_value_t = 2)]
    strength: u8,
    /// Trust invited buyers to pay after each file. They could keep it without paying.
    #[arg(long)]
    allow_wallet: bool,
    /// Estimate fees and submit test spends when a buyer finishes or cancels.
    #[arg(long)]
    auto_settle: bool,
    #[command(flatten)]
    resources: Resources,
    #[command(flatten)]
    listen: Bind,
}

impl Earn {
    fn limit(&self) -> u32 {
        self.max_members.unwrap_or(if self.continuous {
            MAX_GROUPS as u32
        } else {
            1
        })
    }
}

pub fn guided(ctx: &ContextHost, check: bool, selected: Option<Link>) -> Result<()> {
    let (mut options, engine) = guide::input(
        &format!(
            "Device (cpu, gpu0 or another selection from {} devices)",
            ctx.program
        ),
        Some("cpu"),
        |device| {
            let options = Earn {
                check,
                price: None,
                payout: None,
                asset: Asset::Xch,
                pool: None,
                public: false,
                relay_only: false,
                max_members: None,
                continuous: false,
                group_members: 1,
                strength: 2,
                allow_wallet: false,
                auto_settle: false,
                resources: Resources {
                    devices: device.to_owned(),
                    max_host_ram: None,
                    max_vram: None,
                    temp_dir: None,
                },
                listen: Bind::default(),
            };
            let engine = prepare(ctx, &options)?;
            Ok((options, engine))
        },
    )?;
    if !check {
        println!(
            "You are offering k{} members at strength 2.",
            ctx.network.k()
        );
        let limit = guide::input(
            "How many members in total? (or type continuous)",
            Some("1"),
            |s| {
                if s.eq_ignore_ascii_case("continuous") {
                    return Ok(None);
                }
                s.parse::<u32>()
                    .ok()
                    .filter(|n| *n > 0)
                    .map(Some)
                    .context("Enter a positive member count or continuous.")
            },
        )?;
        options.continuous = limit.is_none();
        options.max_members = if options.continuous {
            println!("Prepaid orders only. Each payout will be submitted automatically from that deposit.");
            Some(guide::input(
                "Maximum members per order",
                Some(&MAX_GROUPS.to_string()),
                |s| {
                    s.parse::<u32>()
                        .ok()
                        .filter(|v| *v > 0)
                        .context("Enter a positive member limit.")
                },
            )?)
        } else {
            limit
        };
        if ctx.groups && options.limit() > 1 {
            println!(
                "You send a whole file before its receipt. Keep files small with a new buyer."
            );
            let max = options.limit().min(u16::MAX.into());
            options.group_members = guide::input("Maximum members per file", Some("1"), |s| {
                let n = s
                    .parse::<u16>()
                    .ok()
                    .filter(|v| (1..=max).contains(&u32::from(*v)))
                    .with_context(|| format!("Choose a number from 1 to {max}."))?;
                if n > 1 {
                    plot::check_resources(
                        ctx,
                        engine.root(),
                        Some(&options.resources),
                        options.strength,
                        n,
                        1,
                    )?;
                }
                Ok(n)
            })?;
        }
        options.asset = guide::input("Asset (XCH or the full test CAT ID)", Some("XCH"), |text| {
            text.parse()
        })?;
        let read_price = |text: &str| options.asset.amount(text).map(|_| text.to_owned());
        let mut price = guide::input(
            "Price per member in wallet units (Enter to estimate)",
            Some(""),
            |text| {
                if text.is_empty() {
                    Ok(String::new())
                } else {
                    read_price(text)
                }
            },
        )?;
        if price.is_empty() {
            let suggestion =
                super::estimate::guided(ctx, Some((&options.resources, options.asset)))?;
            price = guide::input(
                "Price to list per member",
                suggestion.as_deref(),
                read_price,
            )?;
        }
        let payout = guide::input("Your test wallet receive address", None, |text| {
            puzzle_hash(text).map(address)
        })?;
        let choice = if let Some(link) = selected {
            Some(link.to_string())
        } else {
            guide::input(
            "Where to offer? public, find nearby or saved pools, enter a name or link, or Enter for a direct invitation",
            Some(""),
            |s| {
                if s.is_empty() {
                    return Ok(None);
                }
                if s == "public" { return Ok(Some(s.to_owned())); }
                ensure!(s != "-", "Paste the pool link itself here.");
                let board = if s == "find" {find::pick(ctx,false)?.link} else {catalog::resolve(ctx,s)?};
                ensure!(
                    board.role != Role::Provider,
                    "Use a paid pool link or leave this blank."
                );
                Ok(Some(board.to_string()))
            },
        )?
        };
        if choice.as_deref() == Some("public") {
            options.public = true;
            println!("Public market · anyone can see your price, provider ID and payout address. xchplot2 chooses a pool and reconnects automatically.");
        } else if let Some(choice) = choice {
            let board: Link = choice.parse()?;
            let scope = if board.token.is_some() {
                "Private"
            } else {
                "Public"
            };
            println!("{scope} pool at {}. Participants can see your price, provider ID and payout address.",board.endpoint.addr);
            options.pool = Some(choice);
        }
        println!(
            "{} · member limit  {} · up to {} per file · {} each\nPayout  {payout}",
            options.resources.devices,
            options.limit(),
            options.group_members,
            options.asset.display(options.asset.amount(&price)?)
        );
        if options.continuous {
            println!("The limit resets after each confirmed payout. Ctrl+C pauses new work.");
        }
        println!("One file at a time. A buyer can withhold the last receipt even after funding.");
        let pooled = options.public || options.pool.is_some();
        if !pooled {
            println!("A direct invitation shares this computer's address. The buyer must be able to connect to its port.");
        }
        if !guide::confirm_transfer("List this offer?", pooled, &mut options.relay_only)? {
            return Ok(());
        }
        options.price = Some(price);
        options.payout = Some(payout);
    }
    offer(ctx, options, engine)
}

pub fn run(ctx: &ContextHost, options: Earn) -> Result<()> {
    let engine = prepare(ctx, &options)?;
    offer(ctx, options, engine)
}

fn prepare(ctx: &ContextHost, options: &Earn) -> Result<Engine> {
    let Earn {
        group_members,
        strength,
        ref resources,
        ..
    } = *options;
    ensure!(
        options.limit() >= u32::from(group_members),
        "Keep --group-members within --max-members"
    );
    plot::check_layout(ctx, strength, group_members)?;
    let engine = plot::engine(ctx, resources.temp_dir.as_deref())?;
    plot::check_resources(
        ctx,
        engine.root(),
        Some(resources),
        strength,
        group_members,
        1,
    )?;
    Ok(engine)
}

fn offer(ctx: &ContextHost, options: Earn, engine: Engine) -> Result<()> {
    let max_members = options.limit();
    let Earn {
        check,
        price,
        payout,
        asset,
        pool: source,
        public,
        relay_only,
        max_members: _,
        continuous,
        group_members,
        strength,
        allow_wallet,
        resources,
        listen,
        auto_settle,
    } = options;
    let price = price.as_deref().map(|s| asset.amount(s)).transpose()?;
    let payout = payout.as_deref().map(puzzle_hash).transpose()?;
    if check {
        ctx.event(
            "hardware",
            serde_json::json!({
                "devices": resources.devices, "k":ctx.network.k(), "strength":strength,
                "asset":asset.label(), "assetId":asset.identifier(), "maxGroup":group_members,
                "price":price.map(|p| asset.units(p)), "payout":payout.map(address),
            }),
        );
        println!(
            "Device and temporary space checks passed · {} · k{} · strength {strength}",
            resources.devices,
            ctx.network.k()
        );
        println!("No offer was listed. Memory and scratch needs can change during plotting.");
        println!("Estimate your costs with {} estimate.", ctx.command());
        return Ok(());
    }
    let price = price.context("Choose a --price per member")?;
    let payout = payout.context("Choose your --payout address")?;
    price
        .checked_mul(max_members.into())
        .context("Total price exceeds the wallet amount limit")?;
    let mut live = if public { find::live(ctx)? } else { Vec::new() };
    let mut board = if public {
        Some(*live.first().context("No public pool is available")?)
    } else {
        source
            .as_ref()
            .map(|s| catalog::resolve(ctx, s))
            .transpose()?
    };
    ensure!(
        !relay_only || board.is_some(),
        "Use --public or --pool with --relay-only."
    );
    if let Some(link) = board {
        ensure!(
            link.role != Role::Provider,
            "--pool needs a paid pool or private room"
        );
        ensure!(
            !allow_wallet || link.token.is_some(),
            "In a public pool, use prepaid orders. Offer wallet payments only to buyers you know."
        );
    }
    let node = Node::open(ctx)?;
    let store = ctx.store("provider", true)?;
    let key = store.identity.key();
    let tls = Listener::provider(&store.identity, board)?;
    let (listener, addr) = if let Some(link) = board {
        (None, link.endpoint.addr)
    } else {
        let (socket, addr) = listen.bind(ctx.network, 18461)?;
        socket.set_nonblocking(true)?;
        (Some(socket), addr)
    };
    let terms = Offer {
        network: ctx.network,
        plot_format: PLOT_FORMAT.into(),
        pool: board.map(Link::pool_id).transpose()?.flatten(),
        provider: key.public_key(),
        endpoint: Endpoint {
            addr,
            pin: tls.pin(),
        },
        payout,
        asset,
        price,
        strength,
        capacity: max_members,
        max_group: group_members,
        accepts_wallet: allow_wallet,
        available: true,
        expires: now() + OFFER_LIFETIME,
    };
    let mut active = None;
    for id in store.ids()? {
        let record = Record::load(&store, id)?;
        let available = record.available(now());
        if !available && !record.awaiting_close {
            continue;
        }
        if record.deposit.is_some() && record.awaiting_close != continuous {
            let mode = if record.awaiting_close {
                "with"
            } else {
                "without"
            };
            bail!(
                "Resume order {} {mode} --continuous to keep its original payment settings.",
                short(id)
            );
        }
        let order = record.order();
        let old = order.offer();
        // A completed order can still be waiting for its final payout.
        // Closing it does not require the original plotter.
        if available {
            old.check_format()
                .with_context(|| format!("Open order {}", short(id)))?;
        }
        let remaining =
            (order.units() - record.completed.len()) as u64 * u64::from(order.members());
        ensure!(old.asset==asset && old.payout==payout && old.price==price && old.strength==strength &&
            old.endpoint.pin==terms.endpoint.pin && order.members()<=group_members && remaining<=u64::from(max_members) &&
            (order.payment==Payment::Escrow||allow_wallet),
            "Order {} is open. Resume with the original price, payout, asset, strength and enough capacity for {remaining} members. Check market status.",short(id));
        ensure!(
            active.is_none(),
            "This provider has more than one open order. Check market status."
        );
        println!(
            "Resuming order {} · files verified  {}",
            short(id),
            record.completed.len()
        );
        active = Some(record);
    }
    let mut provider = Provider {
        ctx,
        store: &store,
        chain: Chain::Local(&node),
        engine: &engine,
        limits: &resources,
        terms,
        active,
        product: None,
        served: 0,
        continuous,
        auto_settle: continuous || auto_settle,
    };
    println!(
        "Earn · {:?} · {} per member · member limit  {}",
        ctx.network,
        asset.display(price),
        max_members
    );
    println!("Provider  {}", hex::encode(key.public_key().to_bytes()));
    println!("Payout    {}", address(payout));
    if continuous {
        println!(
            "Continuous · limit per prepaid order · next order after automatic payout confirmation"
        );
    }
    println!(
        "Work      k{} · strength {strength} · {} · maximum members per file  {group_members} · {PLOT_FORMAT}",
        ctx.network.k(),
        resources.devices
    );
    if allow_wallet {
        println!(
            "Wallet payments enabled. The buyer could keep one completed file without paying."
        );
    } else {
        println!(
            "A confirmed deposit is required. The buyer still needs to acknowledge each file."
        );
    }
    let automatic = provider.auto_settle;
    let report_offer = |board: Option<Link>| -> Result<()> {
        if !ctx.progress_json {
            return Ok(());
        }
        let link = if board.is_none() {
            Some(tls.link(addr, Role::Provider)?.to_string())
        } else {
            None
        };
        ctx.event(if link.is_some() { "invitation" } else { "seller" }, serde_json::json!({
            "kind":"provider", "link":link, "route":board.map_or(addr, |pool| pool.endpoint.addr),
            "public":board.is_some_and(Link::is_public_pool),
            "provider":hex::encode(key.public_key().to_bytes()),"devices":resources.devices,
            "k":ctx.network.k(), "strength":strength, "maxGroup":group_members, "capacity":max_members,
            "asset":asset.label(), "assetId":asset.identifier(), "price":asset.units(price),
            "payout":address(payout), "continuous":continuous, "autoSettle":automatic,
            "wallet":allow_wallet, "relayOnly":relay_only,
        }));
        Ok(())
    };
    report_offer(board)?;
    if board.is_some() {
        guide::transfers(relay_only);
        println!("Joining pool at {addr} · outbound connections only");
        if board.is_some_and(Link::is_public_pool) {
            println!(
                "Public offer · your price, provider ID and payout address are visible to anyone."
            );
        }
    } else if !ctx.progress_json {
        println!(
            "Share this private link only with your buyer.\nProvider link  {}",
            tls.link(addr, Role::Provider)?
        );
    }
    println!("Ctrl+C to pause. Rerun the same command to continue.");
    io::stdout().flush()?;
    let mut retry = 0u32;
    let mut report_after = Instant::now();
    let mut previous = 0u64;
    let mut next_check = None;
    while !(ctx.host.cancelled)() {
        // Remain reachable for status and lost receipt replies while the
        // previous payout confirms. Keep the offer busy until it does.
        let due = next_check.is_none_or(|time| Instant::now() >= time);
        if let Some(record) = provider
            .active
            .as_mut()
            .filter(|r| due && !r.available(now()))
        {
            let id = short(record.id()?);
            if record.awaiting_close {
                if !billing::confirm_prepaid(ctx, &node, &store, record, next_check.is_none())
                    .with_context(|| {
                        format!(
                            "Provider paused. Review {} status {id} --chain before restarting.",
                            ctx.command()
                        )
                    })?
                {
                    next_check = Some(Instant::now() + Duration::from_secs(10));
                    continue;
                }
                next_check = None;
            } else if auto_settle && (record.deposit.is_some() || !record.completed.is_empty()) {
                if let Err(error) = billing::process(
                    ctx,
                    &node,
                    &store,
                    record,
                    Submission::Submit,
                    billing::Purpose::Payout,
                    billing::Selection::default(),
                ) {
                    eprintln!(
                        "Settlement needs attention. {error:#} Review with {} settle {id}",
                        ctx.command()
                    );
                }
            }
            // Never move automatically to a new buyer after a delivery
            // that went unacknowledged. Otherwise repeated cancellations
            // could keep a capped provider producing unpaid work forever.
            if record.pending.is_some() {
                eprintln!("Order {id} closed with one {} unacknowledged. No more work will start. Review {} status {id} --chain before offering again.", record.order().unit(), ctx.command());
                break;
            }
            provider.active = None;
            provider.product = None;
            if continuous && !(ctx.host.cancelled)() {
                previous += u64::from(provider.served);
                provider.served = 0;
                plot::check_resources(
                    ctx,
                    engine.root(),
                    Some(&resources),
                    strength,
                    group_members,
                    1,
                )?;
                println!(
                    "Ready for the next prepaid order at {} per member.",
                    asset.display(price)
                );
                io::stdout().flush()?;
            }
        }
        if (ctx.host.cancelled)() || (!continuous && provider.served >= max_members) {
            break;
        }
        let stream = if let Some(pool) = board {
            let quote = provider.quote()?;
            match pool::wait(pool, quote, &key, || engine.closing()) {
                Ok(next) => {
                    if retry > 0 {
                        println!("Reconnected to the pool.")
                    }
                    retry = 0;
                    let Some(stream) = next else { continue };
                    stream
                }
                Err(_) if engine.closing() => break,
                Err(error) => {
                    retry += 1;
                    if retry == 1 {
                        eprintln!("The pool is unavailable. Retrying. {error:#}");
                    }
                    if public && !engine.closing() {
                        if (retry as usize).is_multiple_of(live.len()) {
                            if let Ok(refreshed) = find::live(ctx) {
                                live = refreshed;
                            }
                        }
                        if let Some(next) = live.iter().copied().find(|&other| other != pool) {
                            let pos = live.iter().position(|&l| l == next).unwrap_or_default();
                            live.rotate_left(pos);
                            board = Some(next);
                            provider.terms.pool = next.pool_id()?;
                            provider.terms.endpoint.addr = next.endpoint.addr;
                            report_offer(board)?;
                            eprintln!("Trying another public pool at {}. Price and order limit unchanged.",next.endpoint.addr);
                        }
                    }
                    if retry >= 6 && !continuous {
                        return Err(error.context(
                            "Pool did not return. Check the invitation and restart to resume.",
                        ));
                    }
                    for _ in 0..retry.min(30) * 10 {
                        if (ctx.host.cancelled)() {
                            break;
                        }
                        thread::sleep(Duration::from_millis(100))
                    }
                    continue;
                }
            }
        } else if let Some(listener) = &listener {
            match listener.accept() {
                Ok((stream, _)) => stream,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(100));
                    continue;
                }
                Err(e) => return Err(e.into()),
            }
        } else {
            bail!("No provider listener or paid pool available")
        };
        let direct = board.filter(|_| !relay_only);
        if let Err(error) = provider.serve(&tls, stream, direct) {
            if (ctx.host.cancelled)() {
                break;
            }
            if Instant::now() >= report_after {
                eprintln!("[market] Buyer connection paused. {error:#}");
                report_after = Instant::now() + Duration::from_secs(60);
            }
            // Never treat a failed disk update as a durable receipt.
            if let Some(record) = &provider.active {
                provider.active = Some(
                    Record::load(&store, record.id()?)
                        .context("Check the saved order before reconnecting")?,
                );
            }
        }
    }
    println!(
        "Provider stopped · members acknowledged  {}. Run {} status to review payments.",
        previous + u64::from(provider.served),
        ctx.command()
    );
    Ok(())
}

/// Release a provider whose buyer has gone away. Funds never move here.
/// The same provider key can then settle exactly the acknowledged work.
pub fn cancel(ctx: &ContextHost, prefix: &str) -> Result<()> {
    let store = super::Store::reopen(ctx.host.host_path, ctx.network, &ctx.profile, "provider")?;
    let id = resolve(&store, prefix)?;
    let mut record = Record::load(&store, id)?;
    ensure!(
        !record.finished(),
        "The provider already completed this order. Review it with market settle."
    );
    if !record.cancelled {
        record.cancelled = true;
        record.save(&store)?;
    }
    ctx.order_event("cancelled", &record, serde_json::json!({}))?;
    println!(
        "Provider stopped order {}. Review the payout and any refund with {} settle {}.",
        short(id),
        ctx.command(),
        short(id)
    );
    Ok(())
}
