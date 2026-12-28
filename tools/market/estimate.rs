//! Private seller worksheet. No prices, cost inputs or samples leave this host.
//! Estimate one complete file because a provider prepares it, uploads it, then
//! waits for the buyer before starting the next file.
use super::{
    guide,
    plot::{self, Resources},
    terms::*,
    ContextHost,
};
use anyhow::{ensure, Context, Result};
use clap::Args;
use std::time::Instant;

const SECOND: u64 = 1_000_000;
const HOUR: u64 = SECOND * 3600;
const GB: u64 = 1_000_000_000;
const PERCENT: u64 = 10_000;
const OVERFLOW: &str = "Estimate is too large. Check the units, file size and rates.";

// Use the existing exact wallet decimal format also for the seller's local
// currency. Only presentation of approximate times and power uses floats.
fn money(text: &str) -> Result<u64> {
    parse_units(text, 12)
}
fn positive(text: &str, places: usize) -> Result<u64> {
    let n = parse_units(text, places)?;
    ensure!(n > 0, "Use a number greater than zero.");
    Ok(n)
}
fn speed_or_time(text: &str) -> Result<u64> {
    positive(text, 6)
}
fn waiting_time(text: &str) -> Result<u64> {
    parse_units(text, 6)
}
fn margin(text: &str) -> Result<u64> {
    let n = parse_units(text, 2)?;
    ensure!(n < PERCENT, "Choose a margin from 0 to 99.99 percent.");
    Ok(n)
}
fn asset_value(text: &str) -> Result<u64> {
    positive(text, 12)
}

pub(super) fn after_help(program: &str) -> String {
    format!(
        "Example: {program} market estimate --seconds-per-member 4 --watts 250 --kwh-price 0.15 --upload-mbps 100 --margin 20\n\
         Use one currency for all costs and --asset-value. Test coins have no assumed price.\n\
         A sample is optional and uses the same local plotting path as a paid order."
    )
}

#[derive(Args, PartialEq)]
pub struct Estimate {
    /// Return the estimate as JSON. All prices use exact decimal strings.
    #[arg(long)]
    json: bool,
    /// Seconds to prepare one member, including assembly. No plotting.
    #[arg(long, value_parser=speed_or_time, value_name="SECONDS", conflicts_with="sample")]
    seconds_per_member: Option<u64>,
    /// Time one temporary file on this machine, then remove it.
    #[arg(long)]
    sample: bool,
    /// Exact file size if known. Otherwise use the planner's estimate.
    #[arg(long, requires="seconds_per_member", value_parser=clap::value_parser!(u64).range(1..))]
    file_bytes: Option<u64>,
    /// Members in the file to measure or model.
    #[arg(long, default_value_t=1, value_parser=clap::value_parser!(u16).range(1..))]
    group_members: u16,
    /// Plot strength.
    #[arg(short = 's', long, default_value_t = 2)]
    strength: u8,
    #[command(flatten)]
    costs: Costs,
    /// XCH or the full test CAT asset ID.
    #[arg(long, default_value = "XCH")]
    asset: Asset,
    /// Your assumed value of one whole test coin in your cost currency.
    #[arg(long, value_parser=asset_value, value_name="VALUE")]
    asset_value: Option<u64>,
    /// Compare an existing price per member with your costs.
    #[arg(long, requires = "asset_value")]
    price: Option<String>,
    #[command(flatten, next_help_heading = "Local sample")]
    resources: Resources,
}

#[derive(Args, Default, PartialEq)]
struct Costs {
    /// Average power at the wall while plotting, in watts.
    #[arg(long, requires = "kwh_price")]
    watts: Option<u32>,
    /// Cost of one kWh of electricity.
    #[arg(long, requires="watts", value_parser=money, value_name="COST")]
    kwh_price: Option<u64>,
    /// Average watts while sending and waiting. Defaults to --watts.
    #[arg(long, requires = "watts")]
    idle_watts: Option<u32>,
    /// Effective upload speed in megabits/sec. Omit for a plotting-only floor.
    #[arg(long, value_parser=speed_or_time, value_name="MBPS")]
    upload_mbps: Option<u64>,
    /// Other time per file for receipts, confirmations or delays.
    #[arg(long, value_parser=waiting_time, value_name="SECONDS")]
    wait_seconds: Option<u64>,
    /// Other costs per working hour, such as hardware wear.
    #[arg(long, value_parser=money, value_name="COST")]
    cost_per_hour: Option<u64>,
    /// Charge for sending one decimal GB of plot data.
    #[arg(long, value_parser=money, value_name="COST")]
    cost_per_gb: Option<u64>,
    /// Target profit as a percentage of the selling price. Default is break-even.
    #[arg(long, value_parser=margin, value_name="PERCENT")]
    margin: Option<u64>,
}

#[derive(Debug)]
struct Bill {
    upload: u64,
    elapsed: u64,
    watt_micros: u128,
    electricity: u64,
    time: u64,
    traffic: u64,
    total: u64,
}

fn prorate(quantity: u128, rate: u64, scale: u64) -> Result<u64> {
    let product = quantity.checked_mul(rate.into()).context(OVERFLOW)?;
    u64::try_from(product.div_ceil(scale.into())).context(OVERFLOW)
}

impl Costs {
    fn bill(&self, preparation: u64, bytes: u64) -> Result<Bill> {
        let upload = if let Some(bps) = self.upload_mbps {
            prorate(u128::from(bytes) * 8, SECOND, bps)?
        } else {
            0
        };
        let waiting = upload
            .checked_add(self.wait_seconds.unwrap_or(0))
            .context(OVERFLOW)?;
        let elapsed = preparation.checked_add(waiting).context(OVERFLOW)?;
        let watts = self.watts.unwrap_or(0);
        let watt_micros = u128::from(preparation) * u128::from(watts)
            + u128::from(waiting) * u128::from(self.idle_watts.unwrap_or(watts));
        let electricity = prorate(watt_micros, self.kwh_price.unwrap_or(0), HOUR * 1000)?;
        let time = prorate(elapsed.into(), self.cost_per_hour.unwrap_or(0), HOUR)?;
        let traffic = prorate(bytes.into(), self.cost_per_gb.unwrap_or(0), GB)?;
        let total = electricity
            .checked_add(time)
            .and_then(|x| x.checked_add(traffic))
            .context(OVERFLOW)?;
        Ok(Bill {
            upload,
            elapsed,
            watt_micros,
            electricity,
            time,
            traffic,
            total,
        })
    }
}

// Margin is a fraction of revenue. Round up once to a spendable wallet
// amount for the selected asset, including CATs with only three decimals.
fn per_member(total: u64, members: u16, margin: u64, asset: Asset, value: u64) -> Result<u64> {
    let revenue = u128::from(total) * u128::from(PERCENT) * u128::from(asset.scale());
    let divisor = u128::from(members) * u128::from(PERCENT - margin) * u128::from(value);
    let rate = u64::try_from(revenue.div_ceil(divisor)).context(OVERFLOW)?;
    rate.checked_mul(members.into()).context(OVERFLOW)?;
    Ok(rate)
}

fn seconds(us: u64) -> f64 {
    us as f64 / SECOND as f64
}

// Keep small operating costs legible. Never round a copyable wallet price.
fn local_cost(amount: u64) -> String {
    let shift = amount.max(1).ilog10().saturating_sub(4).min(10);
    let step = 10u64.pow(shift);
    if amount.is_multiple_of(step) {
        format_units(amount, 12)
    } else {
        format!(
            "~{}",
            format_units(amount.div_ceil(step), 12 - shift as usize)
        )
    }
}

struct Pricing {
    minimum: u64,
    suggested: u64,
    current: u64,
    gross: u64,
    comparison: &'static str,
    net_per_hour: f64,
}

impl Estimate {
    fn report(&self, ctx: &ContextHost, preparation: u64, bytes: u64) -> Result<Option<String>> {
        let n = self.group_members;
        let costs = &self.costs;
        let bill = costs.bill(preparation, bytes)?;
        let members = f64::from(n);
        let label = if n == 1 { "member" } else { "members" };
        let output = members * HOUR as f64 / bill.elapsed as f64;
        let margin = costs.margin.unwrap_or(0);
        let size = if self.sample {
            "measured"
        } else if self.file_bytes.is_some() {
            "entered"
        } else {
            "planner estimate"
        };
        let one = Asset::Xch.scale();
        let local_rate =
            |percent| per_member(bill.total, n, percent, Asset::Xch, one).map(local_cost);
        let asset = self.asset;
        let pricing = self
            .asset_value
            .filter(|_| bill.total > 0)
            .map(|value| -> Result<_> {
                let minimum = per_member(bill.total, n, 0, asset, value)?;
                let suggested = per_member(bill.total, n, margin, asset, value)?;
                let current = self
                    .price
                    .as_deref()
                    .map(|s| asset.amount(s))
                    .transpose()?
                    .unwrap_or(suggested);
                let gross = current.checked_mul(n.into()).context(OVERFLOW)?;
                let comparison = if current < minimum {
                    "below cost"
                } else if current < suggested {
                    "covers cost, below target"
                } else {
                    "meets target"
                };
                let net = gross as f64 * value as f64 / asset.scale() as f64 - bill.total as f64;
                Ok(Pricing {
                    minimum,
                    suggested,
                    current,
                    gross,
                    comparison,
                    net_per_hour: net / one as f64 * output / members,
                })
            })
            .transpose()?;
        if self.json {
            let priced = pricing.as_ref().filter(|_| costs.upload_mbps.is_some());
            let suggested = priced.map(|p| asset.units(p.suggested));
            println!(
                "{}",
                serde_json::json!({
                    "estimate":true, "profile":ctx.profile, "network":ctx.network, "strength":self.strength,
                    "k":ctx.network.k(), "members":n, "bytes":bytes,"sizeBasis":size,
                    "preparation":seconds(preparation),"upload": costs.upload_mbps.map(|_|seconds(bill.upload)),
                    "elapsed":seconds(bill.elapsed),"perHour":output,
                    "wh":costs.watts.map(|_|bill.watt_micros as f64/HOUR as f64/members),
                    "electricity":local_cost(bill.electricity),"hardware":local_cost(bill.time),
                    "traffic":local_cost(bill.traffic), "total":(bill.total>0).then(||local_cost(bill.total)),
                    "cost":local_rate(0)?, "target":local_rate(margin)?, "margin":format_units(margin,2),
                    "asset":asset.label(),"assetId":asset.identifier(), "assetValue":self.asset_value.map(|v|format_units(v,12)),
                    "minimum":pricing.as_ref().map(|p| asset.units(p.minimum)),"suggested":suggested,
                    "current":self.price,"comparison":priced.and_then(|p|self.price.as_ref().map(|_|p.comparison)),
                    "afterCosts":priced.map(|p|format!("{:.5}",p.net_per_hour))
                })
            );
            return Ok(suggested);
        }
        println!(
            "  File              {:.4} GB · {size} · {n} {label}",
            bytes as f64 / GB as f64
        );
        println!(
            "  Prepare           {:.3} s/member · {:.3} s/file",
            seconds(preparation) / members,
            seconds(preparation)
        );
        if let Some(bps) = costs.upload_mbps {
            println!(
                "  Upload            {:.3} s/file at {} Mbps",
                seconds(bill.upload),
                format_units(bps, 6)
            );
        } else {
            println!("  Upload            Time excluded. Add --upload-mbps for a delivered price.");
        }
        if let Some(wait) = costs.wait_seconds {
            println!("  Other waits       {:.3} s/file", seconds(wait));
        }
        println!(
            "  Total             {:.3} s/member · up to {output:.2} members/hour",
            seconds(bill.elapsed) / members
        );
        if self.costs.watts.is_some() {
            println!(
                "  Energy            {:.4} Wh/member",
                bill.watt_micros as f64 / HOUR as f64 / members
            );
        }
        if bill.total == 0 {
            println!(
                "No costs entered. Add --watts and --kwh-price, --cost-per-hour or --cost-per-gb."
            );
            return Ok(None);
        }
        println!("\nCosts per file in your currency");
        println!(
            "  Electricity       {}   Hardware and time   {}   Traffic   {}",
            local_cost(bill.electricity),
            local_cost(bill.time),
            local_cost(bill.traffic)
        );
        println!("  Total cost        {} per file", local_cost(bill.total));
        println!("  Break-even        {} per member", local_rate(0)?);
        if margin > 0 {
            println!(
                "  Target price      {} per member at {}% margin",
                local_rate(margin)?,
                format_units(margin, 2)
            );
        }
        println!("Only the costs you entered are included. The buyer funds network fees.");
        let (
            Some(value),
            Some(Pricing {
                minimum,
                suggested,
                current,
                gross,
                comparison,
                net_per_hour,
            }),
        ) = (self.asset_value, pricing)
        else {
            println!("To price in test coins, supply your own --asset-value. No exchange rate is assumed.");
            return Ok(None);
        };
        let unit = asset.label();
        println!(
            "\nTest pricing · {} valued at {} in your currency",
            asset.display(asset.scale()),
            format_units(value, 12)
        );
        println!("  Break-even        {} {unit}/member", asset.units(minimum));
        if costs.upload_mbps.is_none() {
            println!("This is a floor before upload time. No selling price suggested.");
            return Ok(None);
        }
        let rate = asset.units(suggested);
        println!("  Suggested rate    {rate} {unit}/member · --price {rate}");
        if n > 1 {
            println!(
                "  Full file         {} {unit} for {n} {label}",
                asset.units(suggested * u64::from(n))
            );
        }
        if self.price.is_some() {
            let revenue = u128::from(gross) * u128::from(value);
            let scale = u128::from(asset.scale());
            let paid = u128::from(bill.total) * scale;
            println!(
                "  Your price        {} {unit}/member · {comparison} · {:.2}% margin",
                asset.units(current),
                100. * (1. - paid as f64 / revenue as f64)
            );
        }
        let at = if self.price.is_some() {
            "your price"
        } else {
            "the suggested rate"
        };
        println!(
            "  After costs       ~{:.5} per busy hour in your currency at {at}",
            net_per_hour
        );
        if n > 1 {
            println!(
                "Smaller orders can cost more per member. Check a one-member file before listing."
            );
        }
        Ok(Some(rate))
    }

    fn calculate(&self, ctx: &ContextHost) -> Result<Option<String>> {
        let n = self.group_members;
        let k = ctx.network.k();
        let strength = self.strength;
        plot::check_layout(ctx, strength, n)?;
        if let Some(price) = &self.price {
            self.asset
                .amount(price)?
                .checked_mul(n.into())
                .context(OVERFLOW)?;
        }
        if !self.json {
            println!("Seller estimate · k{k} · strength {strength} · no offer or wallet access");
        }
        let expected = (ctx.host.file_bytes)(k, strength, n);
        ensure!(
            expected > 0,
            "Cannot estimate the plot file size on this machine."
        );
        if let Some(us) = self.seconds_per_member {
            return self.report(
                ctx,
                us.checked_mul(n.into()).context(OVERFLOW)?,
                self.file_bytes.unwrap_or(expected),
            );
        }
        ensure!(
            self.sample,
            "Provide --seconds-per-member or use --sample to time one temporary file."
        );
        let limits = &self.resources;
        let engine = plot::engine(ctx, limits.temp_dir.as_deref())?;
        plot::check_resources(ctx, engine.root(), Some(limits), strength, n, 1)?;
        if !self.json {
            println!(
                "Timing one temporary file on {} · about {:.3} GB plus scratch. Ctrl+C to stop.",
                limits.devices,
                expected as f64 / GB as f64
            );
        }
        let job = plot::FileSpec {
            k,
            strength,
            members: n,
            collection: 0,
            group: random()?,
            raw_member: None,
            deliver_by: now() + 86400,
        };
        let start = Instant::now();
        let prepared = plot::prepare(&engine, limits, job)?;
        let us = u64::try_from(start.elapsed().as_micros())
            .context(OVERFLOW)?
            .max(1);
        let bytes = prepared.bytes;
        drop(prepared);
        if !self.json {
            println!("One local sample includes startup, assembly and file checks. Upload speed is an input.");
        }
        self.report(ctx, us, bytes)
    }
}

impl Default for Estimate {
    fn default() -> Self {
        Self {
            json: false,
            sample: false,
            seconds_per_member: None,
            file_bytes: None,
            group_members: 1,
            strength: 2,
            costs: Costs::default(),
            asset: Asset::Xch,
            asset_value: None,
            price: None,
            resources: Resources {
                devices: "cpu".into(),
                max_host_ram: None,
                max_vram: None,
                temp_dir: None,
            },
        }
    }
}

pub fn run(ctx: &ContextHost, options: Estimate) -> Result<()> {
    options.calculate(ctx)?;
    Ok(())
}

/// The seller can always override the result. The asset conversion is
/// intentionally local and optional, even for a CAT with a known ID.
pub fn guided(ctx: &ContextHost, offer: Option<(&Resources, Asset)>) -> Result<Option<String>> {
    let mut args = Estimate::default();
    if let Some((resources, asset)) = offer {
        args.resources = resources.clone();
        args.asset = asset;
    } else {
        args.asset = guide::input("Asset (XCH or full test CAT ID)", Some("XCH"), |s| {
            s.parse()
        })?;
    }
    let asset = args.asset;
    println!("Use the same currency throughout. Your inputs stay on this computer.");
    let k = ctx.network.k();
    let gb = (ctx.host.file_bytes)(k, 2, 1) as f64 / GB as f64;
    println!("One k{k} member at strength 2. Include file assembly in your time.");
    args.seconds_per_member = guide::input(
        "Seconds per member (Enter to time a temporary file)",
        Some(""),
        |s| {
            if s.is_empty() {
                Ok(None)
            } else {
                speed_or_time(s).map(Some)
            }
        },
    )?;
    if args.seconds_per_member.is_none() {
        if offer.is_none() {
            args.resources.devices = guide::ask("Device for this sample", Some("cpu"))?;
        }
        if !guide::confirm(&format!(
            "Time one file on {} using about {gb:.3} GB plus scratch, then remove it?",
            args.resources.devices
        ))? {
            return Ok(None);
        }
        args.sample = true;
    }
    let costs = &mut args.costs;
    costs.upload_mbps = Some(guide::input(
        "Usable upload speed in Mbps",
        None,
        speed_or_time,
    )?);
    costs.watts = Some(guide::input("Average watts at the wall", None, |s| {
        s.parse().context("Enter whole watts.")
    })?);
    costs.kwh_price = Some(guide::input("Electricity cost per kWh", None, money)?);
    if guide::confirm("Adjust power during upload, waiting time, hardware or data costs?")? {
        costs.idle_watts = Some(guide::input(
            "Watts while sending or waiting",
            Some(&costs.watts.unwrap_or_default().to_string()),
            |s| s.parse().context("Enter whole watts."),
        )?);
        costs.wait_seconds = Some(guide::input(
            "Other waits in seconds per file",
            Some("0"),
            waiting_time,
        )?);
        costs.cost_per_hour = Some(guide::input(
            "Other costs per working hour",
            Some("0"),
            money,
        )?);
        costs.cost_per_gb = Some(guide::input("Cost per GB sent", Some("0"), money)?);
    }
    costs.margin = Some(guide::input(
        "Target margin (%) · 0 for break-even",
        Some("0"),
        margin,
    )?);
    args.asset_value = guide::input(
        &format!(
            "Assumed value of {} (Enter for costs only)",
            asset.display(asset.scale())
        ),
        Some(""),
        |s| {
            if s.is_empty() {
                Ok(None)
            } else {
                asset_value(s).map(Some)
            }
        },
    )?;
    args.calculate(ctx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_includes_upload_and_one_wait() -> Result<()> {
        let costs = Costs {
            watts: Some(250),
            kwh_price: Some(money("0.18")?),
            idle_watts: Some(50),
            upload_mbps: Some(speed_or_time("100")?),
            wait_seconds: Some(speed_or_time("10")?),
            cost_per_hour: Some(money("0.36")?),
            cost_per_gb: Some(money("0.01")?),
            margin: Some(margin("20")?),
        };
        let bill = costs.bill(90 * SECOND, GB * 2)?;
        assert_eq!(bill.upload, 160 * SECOND);
        assert_eq!(bill.elapsed, 260 * SECOND);
        assert_eq!(bill.electricity, money("0.00155")?);
        assert_eq!(bill.time, money("0.026")?);
        assert_eq!(bill.traffic, money("0.02")?);
        assert_eq!(bill.total, money("0.04755")?);
        assert_eq!(
            per_member(bill.total, 2, 0, Asset::Xch, money("1")?)?,
            money("0.023775")?
        );
        assert_eq!(
            per_member(bill.total, 2, 2000, Asset::Xch, money("1")?)?,
            money("0.02971875")?
        );
        let cat = Asset::Cat([3; 32].into());
        assert_eq!(
            per_member(bill.total, 2, 2000, cat, money("2")?)?,
            cat.amount("0.015")?
        );
        assert_eq!(per_member(1, 2, 0, cat, money("2")?)?, 1);
        Ok(())
    }

    #[test]
    fn invalid_or_unrepresentable_inputs_do_not_produce_an_offer() -> Result<()> {
        assert_eq!(speed_or_time("2.5")?, 2_500_000);
        assert_eq!(margin("99.99")?, 9999);
        for invalid in ["0", "0.0000001", "1e-6", "1.", "1.5.2", "-3", "nan", "inf"] {
            assert!(speed_or_time(invalid).is_err());
        }
        assert!(asset_value("0").is_err());
        assert!(margin("100").is_err());
        assert!(margin("0.001").is_err());
        let costly = Costs {
            watts: Some(u32::MAX),
            kwh_price: Some(u64::MAX),
            ..Costs::default()
        };
        assert!(costly.bill(u64::MAX, 1).is_err());
        let slow = Costs {
            upload_mbps: Some(1),
            ..Costs::default()
        };
        assert!(slow.bill(1, u64::MAX).is_err());
        assert!(per_member(u64::MAX, 1, 9999, Asset::Xch, 1).is_err());
        Ok(())
    }
}
