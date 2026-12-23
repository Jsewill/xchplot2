//! Short interactive paths to the regular commands. No prompts in scripts.
use super::{billing, demo, earn, find, hire, Command, ContextHost};
use anyhow::{Context, Result};
use std::io::{self, Write};

pub fn ask(label: &str, default: Option<&str>) -> Result<String> {
    loop {
        print!("{label}");
        if let Some(value) = default.filter(|value| !value.is_empty()) {
            print!(" [{value}]");
        }
        print!("  ");
        io::stdout().flush()?;
        let mut value = String::new();
        if io::stdin().read_line(&mut value)? == 0 || value.trim().eq_ignore_ascii_case("q") {
            return Err(io::Error::from(io::ErrorKind::Interrupted).into());
        }
        if !value.trim().is_empty() {
            return Ok(value.trim().to_owned());
        }
        if let Some(value) = default {
            return Ok(value.to_owned());
        }
        println!("Enter a value or press q to leave.");
    }
}

pub fn input<T>(
    label: &str,
    default: Option<&str>,
    parse: impl Fn(&str) -> Result<T>,
) -> Result<T> {
    loop {
        let value = ask(label, default)?;
        match parse(&value) {
            Ok(value) => return Ok(value),
            Err(error) if interrupted(&error) => return Err(error),
            Err(error) => println!("{error:#}"),
        }
    }
}

pub fn transfers(relay_only: bool) {
    if relay_only {
        println!(
            "Relay only · the pool carries encrypted files. No direct connection is attempted."
        );
    } else {
        println!("Automatic transfer · after funding, the buyer and seller can see each other's IP addresses when trying a direct connection.");
        println!("Use --relay-only to skip this step. The pool always sees the addresses of connected computers.");
    }
}

pub fn confirm_transfer(label: &str, pooled: bool, relay_only: &mut bool) -> Result<bool> {
    if !pooled {
        return confirm(label);
    }
    transfers(false);
    let answer = input(
        &format!("{label} (yes, relay only or no)"),
        Some("no"),
        |s| match s.to_ascii_lowercase().as_str() {
            "y" | "yes" => Ok(Some(false)),
            "relay" | "relay only" => Ok(Some(true)),
            "n" | "no" => Ok(None),
            _ => anyhow::bail!(
                "Enter yes for automatic transfers, relay for relay only, or no to cancel."
            ),
        },
    )?;
    if let Some(only) = answer {
        *relay_only = only;
        return Ok(true);
    }
    Ok(false)
}

pub fn count(label: &str, max: u32) -> Result<u32> {
    input(label, Some("1"), |s| {
        s.parse()
            .ok()
            .filter(|v| (1..=max).contains(v))
            .with_context(|| format!("Choose a number from 1 to {max}."))
    })
}

pub fn confirm(label: &str) -> Result<bool> {
    input(label, Some("no"), |s| {
        match s.to_ascii_lowercase().as_str() {
            "y" | "yes" => Ok(true),
            "n" | "no" => Ok(false),
            _ => anyhow::bail!("Enter yes or no."),
        }
    })
}

fn menu(ctx: &ContextHost) -> Result<()> {
    println!(
        "Paid compute    {:?}    Experimental · Test coins only\n",
        ctx.network
    );
    println!("  1   Try a paid order here     No wallet or Chia needed");
    println!("  2   Buy plots                 Compare prices before you commit");
    println!("  3   Offer this computer       Set your price and work limit");
    println!("  4   Start a pool or room      Host it here or use an existing relay");
    println!("  5   Review local orders       Resume, settle or recover a deposit");
    println!("  6   Check this computer       No offer or network connection");
    println!("  7   Estimate a selling price  Power, time and upload costs");
    if ctx.groups {
        println!("  8   Help a running fill      Hire workers for a limited number of members");
    }
    println!(
        "  {}   Find paid compute         Browse, compare, save or share pools",
        if ctx.groups { 9 } else { 8 }
    );
    println!();
    println!("Enter a number or q to leave at any step.");
    match count("Choose", if ctx.groups { 9 } else { 8 })? {
        1 => demo::run(ctx, false),
        2 => hire::guided(ctx, false, None),
        3 => earn::guided(ctx, false, None),
        4 => {
            println!(
                "room     Use an existing relay. Share a private invitation. No inbound ports."
            );
            println!("private  Host an invitation-only pool on this computer.");
            println!("public   Host a pool anyone with the link can use.");
            println!("nearby   Host a public pool and announce it on the LAN.");
            let choice = input("Which kind?", Some("private"), |s| {
                match s.to_ascii_lowercase().as_str() {
                    name @ ("public" | "private" | "room" | "nearby") => Ok(name.to_owned()),
                    _ => anyhow::bail!("Choose room, private, public or nearby."),
                }
            })?;
            if choice == "room" {
                return super::execute(
                    ctx,
                    Command::Room {
                        name: ask("Save room as", None)?,
                        pool: None,
                    },
                );
            }
            println!("This computer must accept inbound connections. It can forward several gigabytes per file. You hold no funds.");
            let public = choice != "private";
            let mut announce = super::lan::Announce::default();
            if choice == "nearby" {
                announce.discovery = Some(super::lan::Discovery::On);
                let name = ask("Pool name (Enter for the pool ID)", Some(""))?;
                announce.name = (!name.is_empty()).then_some(name);
            }
            let confirm_pool = if public {
                "Open this public pool?"
            } else {
                "Start a private pool?"
            };
            if confirm(confirm_pool)? {
                super::execute(
                    ctx,
                    Command::Pool {
                        options: super::server::Pool {
                            public,
                            ..Default::default()
                        },
                        announce,
                    },
                )?;
            }
            Ok(())
        }
        5 => billing::guided(ctx),
        6 => earn::guided(ctx, true, None),
        7 => super::estimate::guided(ctx, None).map(|_| ()),
        8 if ctx.groups => hire::guided(ctx, true, None),
        8 | 9 => find::guided(ctx),
        _ => unreachable!(),
    }
}

pub fn run(ctx: &ContextHost) -> Result<()> {
    interactive(menu(ctx))
}

pub fn estimate(ctx: &ContextHost) -> Result<()> {
    interactive(super::estimate::guided(ctx, None).map(|_| ()))
}

fn interrupted(error: &anyhow::Error) -> bool {
    error
        .downcast_ref::<io::Error>()
        .is_some_and(|e| e.kind() == io::ErrorKind::Interrupted)
}

fn interactive(result: Result<()>) -> Result<()> {
    match result {
        Err(error) if interrupted(&error) => Ok(()),
        result => result,
    }
}
