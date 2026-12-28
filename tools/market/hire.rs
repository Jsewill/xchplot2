//! Match signed, current offers. A second listing from the same provider
//! can change the route but cannot create more capacity. Work starts only
//! after pricing the entire request within the buyer's hard spending cap.
use super::{
    catalog,
    exchange::{self, Chain, Customer},
    fees::Rates,
    fill, find, guide,
    ledger::{self, short, Record, Target},
    node::Node,
    plot::{self, Destination, Keys},
    pool, purchase,
    terms::*,
    transport::{Link, Role},
    when, ContextHost,
};
use anyhow::{bail, ensure, Context, Result};
use chia_bls::PublicKey;
use clap::Args;
use coin_protocol::Bytes32;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::thread;
use std::time::Duration;

#[derive(Args)]
pub struct Hire {
    /// Saved names or direct links. Use - to read a private link from stdin.
    #[arg(required_unless_present = "public", value_name = "POOL")]
    links: Vec<String>,
    /// Find current offers across community pools without a link.
    #[arg(long, conflicts_with = "links")]
    public: bool,
    /// Skip direct connections to sellers. Relay all transfers through a pool.
    #[arg(long)]
    relay_only: bool,
    /// Maximum plotting price across all providers, excluding network fees.
    #[arg(long)]
    budget: String,
    /// TXCH set aside per invoice for closing it. Defaults to the fast estimate.
    #[arg(long, value_name = "TXCH")]
    max_fee: Option<String>,
    /// Reject any price above this amount per member.
    #[arg(long)]
    max_price: Option<String>,
    /// XCH or the full CAT asset ID.
    #[arg(long, default_value = "XCH")]
    asset: Asset,
    /// Only hire this specific provider. Use their full public market key.
    #[arg(long)]
    provider: Option<String>,
    /// Fund the whole order in advance or approve each file after verification.
    #[arg(long, value_enum, default_value = "escrow")]
    payment: Payment,
    /// Supply individual members to the running fill that owns this directory.
    #[arg(long, value_name="DIR", conflicts_with_all=["out","farmer_pk","contract","groups","group_members","collection","strength"])]
    fill: Option<PathBuf>,
    /// Maximum paid members for the running fill. The default is one.
    #[arg(long, requires="fill", value_parser=clap::value_parser!(u32).range(1..))]
    members: Option<u32>,
    /// Hold one temporary member per paid worker here. Defaults to system temp.
    #[arg(short = 't', long, requires = "fill", value_name = "DIR")]
    temp_dir: Option<PathBuf>,
    /// Number of complete output files.
    #[arg(long, short = 'n', default_value_t = 1)]
    groups: u32,
    /// Number of members per file.
    #[arg(long, default_value_t = 1)]
    group_members: u16,
    /// Collection for these groups.
    #[arg(long, default_value_t = 0)]
    collection: u8,
    /// Proof of space strength.
    #[arg(long, short = 's', default_value_t = 2)]
    strength: u8,
    /// Delivery window, for example 30m, 8h or 2d, up to 7d.
    #[arg(long,default_value="24h",value_parser=duration)]
    deadline: Duration,
    /// Compare providers and show a price without creating an order.
    #[arg(long)]
    preview: bool,
    /// Print the preview as JSON, including a quote ID.
    #[arg(long, requires = "preview")]
    json: bool,
    /// Reserve only if the providers, terms and network allowance still match this quote.
    #[arg(long, conflicts_with = "preview", value_name = "ID")]
    if_quote: Option<String>,
    /// Existing output directory on this computer.
    #[arg(long, short = 'o', required_unless_present_any = ["preview","fill"])]
    out: Option<PathBuf>,
    /// Farmer public key, 96 hex digits.
    #[arg(long, short = 'f', required_unless_present_any = ["preview","fill"])]
    farmer_pk: Option<String>,
    /// v2 Plot NFT contract address on this test network.
    #[arg(
        long = "pool-contract-address",
        short = 'c',
        required_unless_present_any = ["preview","fill"]
    )]
    contract: Option<String>,
    /// Your wallet's testnet receive address for unspent deposits.
    #[arg(long, required_unless_present = "preview")]
    refund: Option<String>,
}

pub fn duration(s: &str) -> Result<Duration> {
    let cut = s
        .find(|c: char| !c.is_ascii_digit())
        .context("Give the time unit, for example 30m, 8h or 2d")?;
    let n = s[..cut].parse::<u64>()?;
    let factor = match &s[cut..] {
        "m" => 60,
        "h" => 3600,
        "d" => 86400,
        _ => bail!("Choose minutes, hours or days, for example 30m, 8h or 2d"),
    };
    let value = n.checked_mul(factor).context("Time window too long")?;
    ensure!(
        (600..=7 * 86400).contains(&value),
        "Choose a delivery window between 10m and 7d"
    );
    Ok(Duration::from_secs(value))
}

fn public_key(s: &str) -> Result<PublicKey> {
    let mut bytes = [0; 48];
    hex::decode_to_slice(s.strip_prefix("0x").unwrap_or(s), &mut bytes)
        .context("Expected a 96-digit hexadecimal public key")?;
    let key = PublicKey::from_bytes(&bytes).context("Invalid public key")?;
    ensure!(key != PublicKey::default(), "Choose a nonempty public key");
    Ok(key)
}

struct Listing {
    quote: Signed<Offer>,
    source: Link,
    relay_left: u64,
    member_bytes: u64,
}

fn sources(ctx: &ContextHost, texts: &[String], public: bool) -> Result<Vec<Link>> {
    if public {
        return find::live(ctx);
    }
    texts.iter().map(|s| catalog::resolve(ctx, s)).collect()
}

fn collect(mut sources: Vec<Link>, ctx: &ContextHost) -> Result<Vec<Listing>> {
    let network = ctx.network;
    let mut offers = Vec::new();
    let mut success = false;
    let mut incompatible = 0usize;
    let mut routes = HashSet::new();
    sources.retain(|link| routes.insert(*link));
    for batch in sources.chunks(8) {
        thread::scope(|scope| {
            let queries = batch
                .iter()
                .copied()
                .map(|source| {
                    (
                        source,
                        scope.spawn(move || match source.role {
                            Role::Pool | Role::Room => pool::offers(source, network),
                            Role::Provider => {
                                exchange::direct(source, network).map(|item| (vec![item], u64::MAX))
                            }
                        }),
                    )
                })
                .collect::<Vec<_>>();
            for (source, query) in queries {
                let result = query
                    .join()
                    .unwrap_or_else(|_| Err(anyhow::anyhow!("Price check interrupted")));
                match result {
                    Ok((entries, relay_left)) => {
                        success = true;
                        for quote in entries {
                            if quote.body.plot_format != PLOT_FORMAT {
                                incompatible += 1;
                                continue;
                            }
                            let member_bytes =
                                (ctx.host.file_bytes)(network.k(), quote.body.strength, 1);
                            offers.push(Listing {
                                quote,
                                source,
                                relay_left,
                                member_bytes,
                            });
                        }
                    }
                    Err(e) => eprintln!("Could not contact {}. {e:#}", source.endpoint.addr),
                }
            }
        });
    }
    ensure!(
        success,
        "No selected pool or provider was reachable. Check the links and try again."
    );
    if incompatible > 0 {
        ensure!(!offers.is_empty(), "The selected providers offer a different plot format. Choose a provider for {PLOT_FORMAT} or use a matching build.");
        eprintln!(
            "Skipped {incompatible} offers for other plot formats. Showing {PLOT_FORMAT} only."
        );
    }
    sort_offers(&mut offers);
    Ok(offers)
}

fn sort_offers(offers: &mut [Listing]) {
    offers.sort_by_key(|l| {
        (
            l.quote.body.price,
            l.source.role != Role::Provider,
            l.quote.body.provider.to_bytes(),
        )
    });
}

fn offer_report(item: &Listing, public: bool, name: Option<&String>) -> Value {
    let o = &item.quote.body;
    let source = name
        .cloned()
        .or_else(|| (!public && item.source.is_public_pool()).then(|| item.source.to_string()));
    json!({
        "id": hex::encode(o.provider.to_bytes()), "price": o.asset.units(o.price),
        "asset": o.asset.label(), "assetId": o.asset.identifier(), "strength": o.strength,
        "capacity": o.capacity, "maxGroup": o.max_group, "available": o.available,
        "source":source, "route": item.source.endpoint.addr, "direct": item.source.role == Role::Provider,
        "payout": address(o.payout), "relayLeft": (item.relay_left != u64::MAX).then(|| item.relay_left.to_string()),
        "memberBytes": item.member_bytes,
        "public": public, "wallet": o.accepts_wallet && item.source.token.is_some(),
        "expires": o.expires, "format": o.plot_format, "k": o.network.k(),
    })
}

pub fn display(ctx: &ContextHost, texts: &[String], public: bool, json: bool) -> Result<()> {
    let routes = sources(ctx, texts, public)?;
    // A saved name can reopen a private route without persisting its invitation.
    let saved = routes
        .iter()
        .copied()
        .zip(texts)
        .filter(|(_, text)| catalog::alias(text).is_ok())
        .collect::<HashMap<_, _>>();
    let listings = collect(routes, ctx)?;
    if json {
        let rows: Vec<_> = listings
            .iter()
            .map(|item| offer_report(item, public, saved.get(&item.source).copied()))
            .collect();
        println!(
            "{}",
            json!({"network":ctx.network, "profile":ctx.profile,"offers":rows})
        );
        return Ok(());
    }
    if listings.is_empty() {
        if public {
            println!("The public pools are online, but no one is offering work right now. Try again later or run {} earn --help to offer this computer.", ctx.command());
        } else {
            println!("No providers are available yet. Ask a seller to join the same pool or check the invitation.")
        }
    }
    show_offers(&listings);
    Ok(())
}

fn show_offers(listings: &[Listing]) {
    for (i, item) in listings.iter().enumerate() {
        let o = &item.quote.body;
        println!(
            "\n  {}    {} per member · strength {} · capacity {} · max {} per file",
            i + 1,
            o.asset.display(o.price),
            o.strength,
            o.capacity,
            o.max_group
        );
        println!(
            "       {} · {} · {} · {}",
            item.source.endpoint.addr,
            o.plot_format,
            if o.accepts_wallet {
                "escrow or wallet"
            } else {
                "escrow only"
            },
            if o.available { "available" } else { "busy" }
        );
        println!("       Provider  {}", hex::encode(o.provider.to_bytes()));
    }
}

struct Choice {
    listing: Listing,
    count: u32,
    capacity: u32,
}

fn refund_address(text: &str, contract: Option<Bytes32>, choices: &[Choice]) -> Result<Bytes32> {
    let refund = puzzle_hash(text)?;
    ensure!(Some(refund) != contract, "Use a test wallet receive address for --refund. A Plot NFT contract address cannot receive your refund.");
    ensure!(
        !choices
            .iter()
            .any(|c| c.listing.quote.body.payout == refund),
        "Use your own wallet receive address for --refund, separate from every provider payout."
    );
    Ok(refund)
}

fn select(offers: Vec<Listing>, args: &Hire, network: Network) -> Result<(Vec<Choice>, u64)> {
    let budget = args.asset.amount(&args.budget)?;
    let price = args
        .max_price
        .as_deref()
        .map(|v| args.asset.amount(v))
        .transpose()?
        .unwrap_or(budget);
    let wanted = args.provider.as_deref().map(public_key).transpose()?;
    let size = u32::from(args.group_members);
    ensure!(
        size > 0 && args.groups > 0,
        "Choose at least one file and one member per file"
    );
    let mut seen = HashSet::new();
    let mut choices = Vec::new();
    for listing in offers {
        let offer = &listing.quote.body;
        listing.quote.validate(network, now())?;
        if offer.plot_format != PLOT_FORMAT
            || !offer.available
            || offer.asset != args.asset
            || offer.price > price
            || offer.strength != args.strength
            || offer.max_group < args.group_members
            || offer.capacity < size
            || wanted.is_some_and(|k| k != offer.provider)
            || (args.payment == Payment::Wallet
                && (!offer.accepts_wallet || listing.source.token.is_none()))
            || !seen.insert(offer.provider)
        {
            continue;
        }
        let capacity = (offer.capacity / size).min(MAX_GROUPS as u32);
        choices.push(Choice {
            listing,
            capacity,
            count: 0,
        });
    }
    ensure!(!choices.is_empty(),"No available {PLOT_FORMAT} provider matches this price, asset, strength, group size and payment policy. Check market offers or try a smaller group.");
    // Prefer lower prices. At equal prices spread groups across idle providers.
    let mut need = args.groups;
    let mut total = 0u64;
    // One relay serves all its sellers, even if we discovered several
    // routes. Budget for a complete fallback before requesting deposits.
    let mut remaining = HashMap::new();
    for choice in &choices {
        let left = choice.listing.relay_left;
        let amount = remaining
            .entry(choice.listing.source.endpoint.pin)
            .or_insert(left);
        *amount = (*amount).min(left);
    }
    let mut limited = false;
    for tier in
        choices.chunk_by_mut(|a, b| a.listing.quote.body.price == b.listing.quote.body.price)
    {
        while need > 0 {
            let before = need;
            for choice in tier.iter_mut().filter(|c| c.count < c.capacity) {
                let route = &choice.listing;
                if route.relay_left != u64::MAX {
                    let allowance = remaining
                        .get_mut(&route.source.endpoint.pin)
                        .context("Missing relay allowance")?;
                    let bytes = route.member_bytes.saturating_mul(u64::from(size));
                    // Allow two percent for variation and framing, plus
                    // control traffic for replies and payment receipts.
                    let transfer = bytes.saturating_add(bytes / 50).saturating_add(1 << 20);
                    if bytes == 0 || transfer > *allowance {
                        limited = true;
                        continue;
                    }
                    *allowance -= transfer;
                }
                let cost = choice
                    .listing
                    .quote
                    .body
                    .price
                    .checked_mul(size.into())
                    .context("Group price overflow")?;
                total = total.checked_add(cost).context("Order total overflow")?;
                ensure!(
                    total <= budget,
                    "This order exceeds your budget of {}. No work was reserved.",
                    args.asset.display(budget)
                );
                need -= 1;
                choice.count += 1;
                if need == 0 {
                    break;
                }
            }
            if before == need {
                break;
            }
        }
        if need == 0 {
            break;
        }
    }
    let (units, limit) = if args.fill.is_some() {
        ("members", "--members")
    } else {
        ("files", "--groups")
    };
    ensure!(need==0 || !limited,"The selected pools have room to relay only {} of {} {units}. Choose another pool or reduce {limit}. No order was placed.",args.groups-need,args.groups);
    ensure!(need==0,"Only {} of {} {units} fit the available offers. Add another provider or reduce {limit}. No order was placed.", args.groups-need,args.groups);
    choices.retain(|c| c.count > 0);
    Ok((choices, total))
}

pub fn guided(ctx: &ContextHost, attach: bool, selected: Option<Link>) -> Result<()> {
    let farm = if attach {
        Some(guide::input(
            "A destination of the running fill on this computer",
            None,
            |path| fill::locate(ctx, std::path::Path::new(path)),
        )?)
    } else {
        None
    };
    let compatible = |sources| -> Result<Vec<Listing>> {
        let mut listings = collect(sources, ctx)?;
        listings.retain(|item| {
            item.quote.body.available
                && farm
                    .as_ref()
                    .is_none_or(|(_, owner)| owner.strength == item.quote.body.strength)
        });
        ensure!(
            !listings.is_empty(),
            "No providers available yet. Check who is offering work or try another pool."
        );
        Ok(listings)
    };
    let (mut listings, public) = if let Some(link) = selected {
        (compatible(vec![link])?, false)
    } else {
        guide::input(
            "Where to look? public, find nearby or saved pools, or enter links or names",
            Some("public"),
            |input| {
                if input == "find" {
                    return Ok((compatible(vec![find::pick(ctx, false)?.link])?, false));
                }
                let links = input
                    .split_whitespace()
                    .map(str::to_owned)
                    .collect::<Vec<_>>();
                ensure!(
                    !links.iter().any(|s| s == "-"),
                    "Paste the links themselves here."
                );
                let public = input == "public";
                Ok((compatible(sources(ctx, &links, public)?)?, public))
            },
        )?
    };
    show_offers(&listings);
    let first = &listings[0].quote.body;
    let comparable = listings
        .iter()
        .all(|l| l.quote.body.asset == first.asset && l.quote.body.strength == first.strength);
    if listings.len() > 1 {
        let selected = if comparable {
            println!(
                "Auto uses the lowest prices first and splits equal-price work across providers."
            );
            guide::input("Provider number or auto", Some("auto"), |s| {
                if s.eq_ignore_ascii_case("auto") {
                    return Ok(None);
                }
                s.parse::<usize>()
                    .ok()
                    .filter(|n| (1..=listings.len()).contains(n))
                    .map(Some)
                    .context("Choose a provider number or auto.")
            })?
        } else {
            println!("These offers use different assets or strengths. Choose one to compare like for like.");
            Some(guide::count("Provider number", listings.len() as u32)? as usize)
        };
        if let Some(n) = selected {
            listings = vec![listings.swap_remove(n - 1)];
        }
    }
    // A provider seen by several routes can only supply its capacity once.
    let mut seen = HashSet::new();
    listings.retain(|l| seen.insert(l.quote.body.provider));
    let capacity = listings.iter().fold(0u32, |total, item| {
        total.saturating_add(item.quote.body.capacity.min(MAX_GROUPS as u32))
    });
    let groups = guide::count(
        if attach {
            "Maximum members to hire for this fill"
        } else {
            "How many single-member files?"
        },
        capacity,
    )?;
    let offer = &listings[0].quote.body;
    let budget = if listings.iter().all(|l| l.quote.body.price == offer.price) {
        let total = offer
            .price
            .checked_mul(groups.into())
            .context("Order exceeds the wallet amount limit")?;
        offer.asset.units(total)
    } else {
        guide::input("Maximum plotting price, before network fees", None, |s| {
            offer.asset.amount(s).map(|_| s.to_owned())
        })?
    };
    let args = Hire {
        links: Vec::new(),
        public,
        relay_only: false,
        budget,
        max_fee: None,
        max_price: None,
        asset: offer.asset,
        provider: None,
        payment: Payment::Escrow,
        fill: farm.map(|(dest, _)| dest.path),
        members: attach.then_some(groups),
        temp_dir: None,
        groups,
        group_members: 1,
        collection: 0,
        strength: offer.strength,
        deadline: duration("24h")?,
        preview: false,
        json: false,
        if_quote: None,
        out: None,
        farmer_pk: None,
        contract: None,
        refund: None,
    };
    place(ctx, args, listings, true)
}

fn confirm_order(
    ctx: &ContextHost,
    args: &mut Hire,
    choices: &[Choice],
    allowance: u64,
) -> Result<bool> {
    if allowance == 0 {
        println!("One deposit per provider.");
    } else if args.asset == Asset::Xch {
        println!("One deposit per provider includes network fees.");
    } else {
        println!(
            "For each provider, send the TXCH allowance first. Wait for the separate CAT address."
        );
    }
    if args.fill.is_some() {
        println!("After fill accepts each verified member for assembly, this buyer signs a receipt automatically. Payment covers the member even if the final disk write fails.");
    } else {
        println!("Each verified file authorizes part of that provider's payout.");
    }
    println!("Delivery is due in 24 hours. Unclaimed funds can be refunded six hours after that deadline.");
    println!("Use only test coins. The contract is experimental. Never enter a seed phrase or a private key.");
    let pooled = choices
        .iter()
        .all(|c| c.listing.source.role != Role::Provider);
    if !guide::confirm_transfer("Prepare this order?", pooled, &mut args.relay_only)? {
        return Ok(false);
    }
    if args.fill.is_none() {
        args.farmer_pk = Some(guide::input("Farmer public key", None, |s| {
            public_key(s).map(|_| s.to_owned())
        })?);
        args.contract = Some(guide::input(
            "Testnet v2 Plot NFT contract address",
            None,
            |s| puzzle_hash(s).map(address),
        )?);
    }
    let contract = args.contract.as_deref().map(puzzle_hash).transpose()?;
    let refund = guide::input("Your test wallet refund address", None, |s| {
        refund_address(s, contract, choices).map(address)
    })?;
    if args.fill.is_none() {
        let out = guide::input("Existing output folder", None, |s| {
            Destination::open(ctx, std::path::Path::new(s)).map(|d| d.path)
        })?;
        println!("Save to {} · refund to {refund}", out.display());
        args.out = Some(out);
    } else {
        println!("Refund to {refund}");
    }
    args.refund = Some(refund);
    guide::confirm("Reserve the work and show payment instructions?")
}

pub fn hire(ctx: &ContextHost, args: Hire) -> Result<()> {
    let sources = sources(ctx, &args.links, args.public)?;
    ensure!(
        !args.relay_only || sources.iter().all(|l| l.role != Role::Provider),
        "Use a pool or room with --relay-only. A seller invitation connects directly."
    );
    let listings = collect(sources, ctx)?;
    place(ctx, args, listings, false)
}

struct FeeReview {
    invoices: u64,
    allowance: u64,
    reserved: u64,
    total_funds: u64,
    extra: u64,
    estimates: [u64; 3],
}

fn review_fees(args: &Hire, providers: usize, total: u64, rates: Rates) -> Result<FeeReview> {
    let cap = args
        .max_fee
        .as_deref()
        .map(|value| Asset::Xch.amount(value))
        .transpose()?;
    let allowance = rates.allowance(args.asset, cap)?;
    let invoices = if args.payment == Payment::Wallet {
        u64::from(args.groups)
    } else {
        providers as u64
    };
    let reserved = allowance
        .checked_mul(invoices)
        .context("Combined network allowance is too large")?;
    let mut wallet = rates.wallet(args.asset)?;
    if args.asset != Asset::Xch && reserved > 0 {
        wallet = wallet
            .checked_add(rates.wallet(Asset::Xch)?)
            .context("Combined wallet fees are too large")?;
    }
    let extra = wallet
        .checked_mul(invoices)
        .context("Combined wallet fees are too large")?;
    let total_funds = if args.asset == Asset::Xch {
        total
            .checked_add(reserved)
            .context("Total including fees is too large")?
    } else {
        total
    };
    Ok(FeeReview {
        invoices,
        allowance,
        reserved,
        total_funds,
        extra,
        estimates: rates.estimates(args.asset)?,
    })
}

fn show_fees(args: &Hire, review: &FeeReview) {
    let FeeReview {
        invoices,
        allowance,
        reserved,
        total_funds,
        extra,
        estimates: [fast, standard, economy],
    } = *review;
    let unit = |n| Asset::Xch.display(n);
    if fast != economy {
        println!(
            "  Closing estimates per invoice · fast {} · standard {} · economy {}",
            unit(fast),
            unit(standard),
            unit(economy)
        );
    }
    if invoices == 1 {
        println!("  Network allowance  {} maximum", unit(allowance));
    } else {
        println!(
            "  Network allowance  {} × {invoices} invoices · {} maximum",
            unit(allowance),
            unit(reserved)
        );
    }
    let label = if args.payment == Payment::Wallet {
        "Total for files"
    } else {
        "Total to deposit"
    };
    if args.asset == Asset::Xch || reserved == 0 {
        println!("  {label:<19}{}", args.asset.display(total_funds));
    } else {
        println!(
            "  {label:<19}{} + {} in separate wallet transfers",
            args.asset.display(total_funds),
            unit(reserved)
        );
    }
    println!(
        "  Wallet fees        About {} extra for sending funds. Check in your wallet.",
        unit(extra)
    );
    if args.payment == Payment::Wallet {
        println!("Pay each file separately after verification. Wait for its payment instructions.");
    }
    if reserved > 0 {
        println!("Unused allowance returns to your refund address.");
    }
}

// A pool can refresh its offer signatures and expiry while a person reviews
// a quote. Bind everything the buyer authorizes, independent of that refresh.
// Do not include an invitation, a local directory or a key in app output.
fn quote(
    ctx: &ContextHost,
    args: &Hire,
    choices: &[Choice],
    total: u64,
    fees: &FeeReview,
    fill: Option<(&Destination, &[u8; 32])>,
    out: Option<&Destination>,
) -> Result<Value> {
    let providers: Vec<_> = choices
        .iter()
        .map(|c| -> Result<Value> {
            let o = &c.listing.quote.body;
            let prepaid = args.payment == Payment::Escrow;
            let invoices = if prepaid { 1 } else { c.count };
            // select() has already checked the total for every provider.
            let principal = o.price
                * u64::from(args.group_members)
                * u64::from(if prepaid { c.count } else { 1 });
            let amount = if args.asset == Asset::Xch {
                principal
                    .checked_add(fees.allowance)
                    .context("Deposit including fees is too large")?
            } else {
                principal
            };
            Ok(json!({
                "id": hex::encode(o.provider.to_bytes()), "units": c.count,
                "price": args.asset.units(o.price), "payout":address(o.payout),
                "principal": args.asset.units(principal), "invoices": invoices,
                "amount": args.asset.units(amount),
                "direct":c.listing.source.role == Role::Provider,
                "route": c.listing.source.endpoint.addr
            }))
        })
        .collect::<Result<_>>()?;
    let mut terms = json!({
        "network":ctx.network, "profile":ctx.profile, "providers":providers,
        "asset":args.asset.label(), "assetId":args.asset.identifier(),
        "price":args.asset.units(total), "payment":args.payment, "fill":fill.is_some(),
        "k":ctx.network.k(), "strength":args.strength, "format":PLOT_FORMAT, "units":args.groups,
        "members":args.group_members, "collection":args.collection, "relayOnly":args.relay_only,
        "deliverySeconds":args.deadline.as_secs(), "claimSeconds":CLAIM_WINDOW, "refund":args.refund,
        "undoBlocks": if args.payment == Payment::Escrow { super::settlement::UNDO_BLOCKS } else { 0 },
        "invoices":fees.invoices, "allowance":Asset::Xch.units(fees.allowance),
        "reserved":Asset::Xch.units(fees.reserved), "total":args.asset.units(fees.total_funds),
    });
    let routes: Vec<_> = choices
        .iter()
        .map(|c| c.listing.source.endpoint.pin)
        .collect();
    let id = commitment(
        "local-quote",
        &(&terms, routes, fill, &out, &args.farmer_pk, &args.contract),
    )?;
    if let Some(expected) = &args.if_quote {
        ensure!(expected == &id.to_string(),
            "The quote, provider, destination or running job changed. Nothing was reserved. Review a fresh quote before ordering.");
    }
    terms["quote"] = json!(id.to_string());
    terms["walletEstimate"] = json!(Asset::Xch.units(fees.extra));
    terms["closingEstimates"] = json!(fees.estimates.map(|v| Asset::Xch.units(v)));
    Ok(terms)
}

fn place(ctx: &ContextHost, mut args: Hire, listings: Vec<Listing>, guided: bool) -> Result<()> {
    ensure!(
        args.group_members == 1 || ctx.groups,
        "This build supports only single-member plot files"
    );
    let farm = if let Some(dir) = &args.fill {
        ensure!(
            args.payment == Payment::Escrow,
            "A running fill needs a prepaid order. Leave out --payment wallet."
        );
        let (directory, owner) = fill::locate(ctx, dir)?;
        args.strength = owner.strength;
        args.contract = Some(address(owner.contract.into()));
        args.groups = args.members.unwrap_or(1);
        Some((directory, owner))
    } else {
        None
    };
    let (choices, total) = select(listings, &args, ctx.network)?;
    if args.json {
        // A price check can omit these fields. Never offer to reserve work
        // or echo a refund destination before validating what was supplied.
        let contract = args.contract.as_deref().map(puzzle_hash).transpose()?;
        if let Some(text) = &args.refund {
            refund_address(text, contract, &choices)?;
        }
        if let Some(farmer) = &args.farmer_pk {
            public_key(farmer)?;
        }
    }
    let end = now() + args.deadline.as_secs();
    let node = Node::open(ctx).and_then(|node| Ok((node.rates()?, node)));
    let (rates, node) = match node {
        Ok((rates, node)) => (rates, Some(node)),
        Err(_) if args.preview => {
            if !args.json {
                println!("No live fee quote. Showing a baseline only. Fees may be higher when you order.");
            }
            (Rates::baseline(ctx.network), None)
        }
        Err(error) => return Err(error),
    };
    let fees = review_fees(&args, choices.len(), total, rates)?;
    let mut reviewed_destination = None;
    if args.json || args.if_quote.is_some() {
        reviewed_destination = args
            .out
            .as_deref()
            .map(|path| Destination::open(ctx, path))
            .transpose()?;
        let mut result = quote(
            ctx,
            &args,
            &choices,
            total,
            &fees,
            farm.as_ref().map(|(dest, owner)| (dest, &owner.job)),
            reviewed_destination.as_ref(),
        )?;
        if args.json {
            result["liveFees"] = json!(node.is_some());
            result["ready"] = json!(
                node.is_some()
                    && args.refund.is_some()
                    && (farm.is_some()
                        || args.out.is_some()
                            && args.farmer_pk.is_some()
                            && args.contract.is_some())
            );
            println!("{result}");
            return Ok(());
        }
    }
    let fee_allowance = fees.allowance;
    let unit = if let Some((directory, owner)) = &farm {
        println!(
            "Running fill {} · {} · up to {} paid members",
            short(owner.job.into()),
            directory.path.display(),
            args.groups
        );
        println!(
            "Keep both terminals open. Your farm still chooses the work and publishes the plots."
        );
        "members"
    } else {
        println!(
            "Files  {} · members per file  {}",
            args.groups, args.group_members
        );
        "files"
    };
    println!(
        "k{} strength {} · {:?} · {PLOT_FORMAT} · due {}",
        ctx.network.k(),
        args.strength,
        ctx.network,
        when(end)
    );
    for c in &choices {
        let offer = &c.listing.quote.body;
        println!(
            "  Provider {}… · {unit}  {} · {} per member · {}",
            &hex::encode(offer.provider.to_bytes())[..12],
            c.count,
            args.asset.display(offer.price),
            address(offer.payout)
        );
    }
    println!(
        "{} plotting price · providers  {} · {:?}",
        args.asset.display(total),
        choices.len(),
        args.payment
    );
    if choices
        .iter()
        .any(|c| c.listing.source.role == Role::Provider)
    {
        println!("Direct invitations connect to the seller's computer. Each side can see the other's IP address.");
    }
    if !guided
        && choices
            .iter()
            .any(|c| c.listing.source.role != Role::Provider)
    {
        guide::transfers(args.relay_only);
    }
    show_fees(&args, &fees);
    if args.preview {
        println!("Preview only. No reservations or payments.");
        return Ok(());
    }
    if guided && !confirm_order(ctx, &mut args, &choices, fee_allowance)? {
        return Ok(());
    }
    if ctx.network == Network::Testnet11 {
        println!(
            "Testnet11 only. Use a v2 Plot NFT. These plots will not be valid on Chia mainnet."
        );
    }
    println!("This payment contract is experimental. Use test coins only.");
    let contract = puzzle_hash(
        args.contract
            .as_deref()
            .context("Provide -c PLOT_NFT_ADDRESS")?,
    )?;
    let refund = refund_address(
        args.refund
            .as_deref()
            .context("Provide --refund WALLET_ADDRESS")?,
        Some(contract),
        &choices,
    )?;
    let (destination, staging) = if let Some((directory, _)) = &farm {
        let stage = Destination::open(
            ctx,
            &args.temp_dir.clone().unwrap_or_else(std::env::temp_dir),
        )?;
        println!(
            "One temporary member per provider in {}",
            stage.path.display()
        );
        (directory.clone(), Some(stage))
    } else {
        (
            match reviewed_destination {
                Some(dest) => dest,
                None => {
                    Destination::open(ctx, args.out.as_deref().context("Provide -o OUTPUT_DIR")?)?
                }
            },
            None,
        )
    };
    let storage = staging.as_ref().unwrap_or(&destination);
    let files = if staging.is_some() {
        choices.len() as u32
    } else {
        args.groups
    };
    plot::check_resources(
        ctx,
        &storage.path,
        None,
        args.strength,
        args.group_members,
        files,
    )
    .context(if staging.is_some() {
        "Use --temp-dir to change where the fill receives paid members."
    } else {
        "Use --out to change where the completed groups are saved."
    })?;
    tempfile::tempfile_in(&storage.path).with_context(|| {
        format!(
            "Cannot create a temporary file in {}. Check folder permissions.",
            storage.path.display()
        )
    })?;
    let node = node.context("A live quote is required to place an order")?;
    let store = ctx.store("buyer", true)?;
    let mut records = Vec::new();
    for choice in choices {
        let (target, work) = if let Some((_, owner)) = &farm {
            let job = owner.job.into();
            let salt = random()?;
            let reference = commitment("fill", &(job, salt))?;
            (
                Target::Fill {
                    job,
                    salt,
                    staging: staging.clone().context("Missing temporary folder")?,
                },
                Work::Fill {
                    limit: choice.count,
                    reference,
                },
            )
        } else {
            let farmer = public_key(
                args.farmer_pk
                    .as_deref()
                    .context("Provide -f FARMER_PUBLIC_KEY")?,
            )?;
            let keys = Keys::new(farmer, contract, choice.count as usize)?;
            let groups = keys.groups(args.strength);
            (
                Target::Plots(keys),
                Work::Files {
                    members: args.group_members,
                    groups,
                    collection: args.collection,
                },
            )
        };
        let order = Order {
            quote: choice.listing.quote,
            buyer: store.identity.key().public_key(),
            refund,
            payment: args.payment,
            fee_allowance,
            work,
            deliver_by: end,
        };
        records.push(purchase::create(
            &store,
            order,
            choice.listing.source,
            args.relay_only,
            args.public,
            target,
            destination.clone(),
        )?);
    }
    println!(
        "Orders saved  {}. Keep a private backup of {}",
        records.len(),
        store.root.display()
    );
    let mut customers = records
        .into_iter()
        .map(|record| Customer::new(&store, ctx, record))
        .collect::<Vec<_>>();
    // Reserve the whole set before displaying any funding instructions.
    for i in 0..customers.len() {
        if let Err(err) = customers[i].reserve() {
            for c in &mut customers[..i] {
                let _ = c.cancel();
            }
            return Err(err.context("Could not reserve all providers. No payment was requested. Check market status before retrying."));
        }
    }
    thread::scope(|scope| {
        let mut jobs = Vec::new();
        let single_order = customers.len() == 1;
        for mut buyer in customers {
            let node = &node;
            jobs.push(scope.spawn(move || complete(ctx, &mut buyer, node, single_order)));
        }
        let mut failed = false;
        for job in jobs {
            if let Err(e) = job
                .join()
                .map_err(|_| anyhow::anyhow!("Order stopped unexpectedly"))?
            {
                eprintln!("{e:#}");
                failed = true;
            }
        }
        ensure!(
            !failed,
            "One or more orders need attention. Run {} status.",
            ctx.command()
        );
        Ok(())
    })
}

fn complete(
    ctx: &ContextHost,
    buyer: &mut Customer<'_>,
    node: &Node,
    single_order: bool,
) -> Result<()> {
    let id = short(buyer.record.id()?);
    let result = purchase::run(ctx, buyer, Chain::Local(node), single_order);
    ctx.order_event(
        if result.is_err() {
            "paused"
        } else if buyer.record.cancelled {
            "cancelled"
        } else {
            "completed"
        },
        &buyer.record,
        json!({"receipts":buyer.record.buyer()?.delivered_receipts}),
    )?;
    if result.as_ref().is_err_and(|err| err.is::<fill::Ended>()) {
        return result;
    }
    result.with_context(|| {
        let cmd = ctx.command();
        let available = buyer.record.available(now());
        if buyer.record.order().is_fill()
            && !buyer.record.cancelled
            && buyer.record.buyer().is_ok_and(|b| {
                b.confirming_allowance.is_some() && b.confirming.is_none()
            })
        {
            return format!("Order {id} paused. Do not send the CAT or repeat the TXCH allowance. Check {cmd} status {id} --chain. To stop, use {cmd} cancel {id}. Review the allowance deadline with {cmd} refund {id}.");
        }
        // Losing the buyer's slot lets a live farm reassign this member.
        // A signed receipt or a pending handoff still needs reconciliation.
        if let Some(member) = buyer.record.assigned.filter(|_| {
            available && buyer.record.buyer().is_ok_and(|b| {
                b.handoff.is_none() && b.delivered_receipts == buyer.record.completed.len()
            })
        }) {
            format!(
                "Order {id} paused. Fill can reassign member {} of group {}. Check {cmd} status {id} --chain. If the farm moved on, run {cmd} cancel {id}.",
                member.number(), short(member.group)
            )
        } else if available
            || buyer
                .record
                .buyer()
                .is_ok_and(|b| b.delivered_receipts < buyer.record.completed.len())
        {
            format!("Order {id} paused. Continue with {cmd} resume {id}")
        } else {
            format!("Order {id} stopped. Check {cmd} status {id} --chain before proceeding")
        }
    })?;
    if buyer.record.finished() {
        println!(
            "Order {id} complete · {} accepted  {}",
            if buyer.record.order().is_fill() {
                "members"
            } else {
                "files"
            },
            buyer.record.completed.len()
        );
    }
    Ok(())
}

pub fn resume(ctx: &ContextHost, id: &str, cancel: bool, route: Option<&str>) -> Result<()> {
    let store = super::Store::reopen(ctx.host.host_path, ctx.network, &ctx.profile, "buyer")?;
    let record = Record::load(&store, ledger::resolve(&store, id)?)?;
    ensure!(
        record.order().offer().network == ctx.network,
        "Choose the network for this order"
    );
    let mut buyer = Customer::new(&store, ctx, record);
    if let Some(text) = route {
        buyer.reconnect(catalog::resolve(ctx, text)?)?;
    }
    fill::recover(ctx, &mut buyer)?;
    if cancel {
        buyer.cancel()?;
        ctx.order_event("cancelled", &buyer.record, json!({}))?;
        let id = short(buyer.record.id()?);
        let cmd = ctx.command();
        println!("The provider stopped this order. They may settle accepted work automatically. Check {cmd} status {id} --chain.");
        println!(
            "After {} use {cmd} refund {id} for unclaimed funds.",
            when(buyer.record.order().deadline()?)
        );
        Ok(())
    } else {
        complete(ctx, &mut buyer, &Node::open(ctx)?, true)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Command, Options};
    use super::*;
    use chia_bls::SecretKey;
    use clap::Parser;

    fn buying(options: &[&str]) -> Hire {
        let cli = Options::try_parse_from(
            [
                "market",
                "hire",
                "placeholder",
                "--preview",
                "--budget",
                "1",
            ]
            .into_iter()
            .chain(options.iter().copied()),
        )
        .unwrap();
        let Some(Command::Hire(args)) = cli.action else {
            unreachable!()
        };
        args
    }

    fn listing(n: u8, cost: u64, capacity: u32, private: bool) -> Listing {
        let (order, _, _) = sample_order(Payment::Escrow);
        let sk = SecretKey::from_seed(&[n; 32]);
        let offer = Offer {
            provider: sk.public_key(),
            price: cost,
            capacity,
            expires: now() + OFFER_LIFETIME,
            ..order.offer().clone()
        };
        let source = Link {
            role: Role::Pool,
            endpoint: offer.endpoint,
            token: private.then_some([1; 32].into()),
        };
        Listing {
            quote: Signed::new("offer", offer, &sk).unwrap(),
            source,
            relay_left: u64::MAX,
            member_bytes: 1 << 20,
        }
    }

    #[test]
    fn refund_must_be_a_wallet_address_distinct_from_plot_and_provider() -> Result<()> {
        let args = buying(&["--json"]);
        let (choices, _) = select(vec![listing(1, 100, 2, true)], &args, Network::Simulator)?;
        let contract = Bytes32::from([9; 32]);
        let payout = choices[0].listing.quote.body.payout;
        let wallet = Bytes32::from([6; 32]);
        assert!(refund_address("invalid", None, &choices).is_err());
        assert!(refund_address(&address(contract), Some(contract), &choices).is_err());
        assert!(refund_address(&address(payout), None, &choices).is_err());
        assert_eq!(
            refund_address(&address(wallet), Some(contract), &choices)?,
            wallet
        );
        Ok(())
    }

    #[test]
    fn one_relay_allowance_cannot_cover_two_sellers_twice() -> Result<()> {
        let args = buying(&["--groups", "2"]);
        let mut a = listing(1, 90, 1, false);
        let mut b = listing(2, 90, 1, false);
        a.relay_left = 3 << 20;
        b.relay_left = a.relay_left;
        let mut other = listing(3, 100, 1, false);
        other.source.endpoint.pin = random()?;
        let (choices, price) = select(vec![a, b, other], &args, Network::Simulator)?;
        assert_eq!(price, 190);
        assert_eq!(choices.len(), 2);
        Ok(())
    }

    #[test]
    fn compare_full_cost_and_spread_work_at_the_same_price() -> Result<()> {
        let args = buying(&["--groups", "4", "--group-members", "2"]);
        let mut offers = vec![
            listing(1, 90, 8, true),
            listing(2, 5, 2, true),
            listing(3, 50, 8, true),
            listing(4, 50, 8, true),
        ];
        sort_offers(&mut offers);
        let (choices, total) = select(offers, &args, Network::Simulator)?;
        assert_eq!(total, 310);
        assert_eq!(choices.len(), 3);
        assert_eq!(
            choices.iter().map(|c| c.count).collect::<Vec<_>>(),
            [1, 2, 1]
        );
        Ok(())
    }

    #[test]
    fn incompatible_cheaper_work_does_not_hide_a_compatible_provider() -> Result<()> {
        let mut other = listing(1, 1, 2, false);
        other.quote.body.plot_format = "example-9".into();
        other.quote = Signed::new("offer", other.quote.body, &SecretKey::from_seed(&[1; 32]))?;
        let (choices, total) = select(
            vec![other, listing(2, 100, 2, false)],
            &buying(&["-n", "2"]),
            Network::Simulator,
        )?;
        assert_eq!(choices.len(), 1);
        assert_eq!(choices[0].listing.quote.body.plot_format, PLOT_FORMAT);
        assert_eq!(total, 200);
        Ok(())
    }

    #[test]
    fn reject_ambiguous_capacity_and_incompatible_offers() {
        let args = buying(&["-n", "2"]);
        assert!(select(
            vec![listing(1, 100, 1, true), listing(1, 100, 1, true)],
            &args,
            Network::Simulator
        )
        .is_err());
        for incompatible in [
            &["--max-price", "0.000000000099"][..],
            &["--payment", "wallet"],
            &["--strength", "3"],
            &["--asset", &"ab".repeat(32)],
            &["--group-members", "3"],
            &[
                "--provider",
                &hex::encode(SecretKey::from_seed(&[17; 32]).public_key().to_bytes()),
            ],
        ] {
            assert!(select(
                vec![listing(1, 100, 2, false)],
                &buying(incompatible),
                Network::Simulator
            )
            .is_err());
        }
        assert!(select(
            vec![listing(1, 100, 2, true)],
            &buying(&["--payment", "wallet"]),
            Network::Simulator
        )
        .is_ok());
    }

    #[test]
    fn never_round_or_wrap_a_budget() {
        let mut args = buying(&["-n", "2", "--group-members", "2"]);
        for (budget, price) in [(399, 100), (u64::MAX, u64::MAX), (u64::MAX, u64::MAX / 3)] {
            args.budget = Asset::Xch.units(budget);
            assert!(select(vec![listing(1, price, 4, true)], &args, Network::Simulator).is_err());
        }
        args.budget = Asset::Xch.units(400);
        assert_eq!(
            select(vec![listing(1, 100, 4, true)], &args, Network::Simulator)
                .unwrap()
                .1,
            400
        );
    }

    #[test]
    fn delivery_windows_have_explicit_units_and_bounds() {
        assert_eq!(duration("10m").unwrap().as_secs(), 600);
        assert_eq!(duration("24h").unwrap().as_secs(), 86400);
        for s in [
            "9m",
            "8d",
            "",
            "-12h",
            "123",
            "2h15m",
            "18446744073709551615d",
        ] {
            assert!(duration(s).is_err());
        }
    }
}
