//! Private names for pools, rooms and directory subscriptions. Links can
//! contain secrets. Never include the link in status, error or listing text.
use super::{
    store::{self, Store},
    transport::*,
    ContextHost,
};
use anyhow::{bail, ensure, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Serialize, Deserialize, Clone)]
#[serde(rename_all = "lowercase")]
pub enum Saved {
    Link(Link),
    Directory(String),
}

pub type Book = BTreeMap<String, Saved>;

#[derive(Clone)]
pub struct Pool {
    pub name: String,
    pub source: String,
    pub link: Link,
}

impl Pool {
    pub fn scope(&self) -> &'static str {
        match self.link.role {
            Role::Room => "Private room",
            Role::Provider => "Seller",
            Role::Pool if self.link.is_public_pool() => "Public pool",
            Role::Pool => "Private pool",
        }
    }
}

pub fn label(name: &str) -> Result<()> {
    ensure!(
        !name.is_empty()
            && name.len() <= 64
            && name == name.trim()
            && name
                .chars()
                .all(|c| c.is_alphanumeric() || " ._-".contains(c)),
        "Choose a short pool name using letters, numbers, spaces, dots, hyphens or underscores"
    );
    Ok(())
}

pub(super) fn alias(name: &str) -> Result<()> {
    ensure!(
        name.len() <= 48
            && name
                .as_bytes()
                .first()
                .is_some_and(u8::is_ascii_alphanumeric)
            && name
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
            && !matches!(name, "public" | "find" | "q"),
        "Choose a short saved name such as orchard or friends-1"
    );
    Ok(())
}

pub fn root(ctx: &ContextHost, write: bool) -> Result<PathBuf> {
    Store::path(
        ctx.host.host_path,
        ctx.network,
        &ctx.profile,
        "sources",
        write,
    )
}

pub fn saved(ctx: &ContextHost) -> Result<Book> {
    let dir = root(ctx, false)?;
    if dir.as_os_str().is_empty() {
        return Ok(Book::new());
    }
    let book: Book = store::read(&dir.join("saved.json"))?.unwrap_or_default();
    for (name, entry) in &book {
        alias(name)?;
        if let Saved::Link(link) = entry {
            link.check_network(ctx.network)?;
        }
    }
    Ok(book)
}

pub fn save(ctx: &ContextHost, name: &str, entry: Saved) -> Result<()> {
    alias(name)?;
    if let Saved::Link(link) = entry {
        link.check_network(ctx.network)?;
    }
    let dir = root(ctx, true)?;
    let _lock = Store::lock(&dir)?;
    let mut book = saved(ctx)?;
    ensure!(
        !book.contains_key(name),
        "The name {name} is in use. Choose a different name or run {} forget {name} first.",
        ctx.command()
    );
    book.insert(name.to_owned(), entry);
    store::save(&dir.join("saved.json"), &book, true)?;
    println!(
        "Saved {name} for this profile. Use {} find to see it.",
        ctx.command()
    );
    Ok(())
}

pub fn forget(ctx: &ContextHost, name: &str) -> Result<()> {
    alias(name)?;
    let dir = root(ctx, true)?;
    let _lock = Store::lock(&dir)?;
    let mut book = saved(ctx)?;
    ensure!(
        book.remove(name).is_some(),
        "No saved entry named {name}. Use {} find --saved-only.",
        ctx.command()
    );
    store::save(&dir.join("saved.json"), &book, true)?;
    println!("Forgot {name}. Existing orders retain their recovery links. Shared invitations still work.");
    Ok(())
}

pub fn resolve(ctx: &ContextHost, text: &str) -> Result<Link> {
    if text == "-" || text.contains("://") {
        return super::link(text, ctx.network);
    }
    alias(text)?;
    match saved(ctx)?.get(text) {
        Some(Saved::Link(link)) => Ok(*link),
        Some(Saved::Directory(_)) => bail!(
            "{text} is a directory. Use {} find to select a pool.",
            ctx.command()
        ),
        None => bail!(
            "No saved entry named {text}. Use {} find or paste a full invitation.",
            ctx.command()
        ),
    }
}

pub fn save_input(
    ctx: &ContextHost,
    name: &str,
    text: Option<&str>,
    source: Option<&str>,
) -> Result<()> {
    alias(name)?;
    let value = if let Some(source) = source {
        let path = super::directory::location(source, ctx.network)?;
        let count = super::directory::read(&path, name, ctx.network)?.len();
        println!("Directory contains {count} public pool(s).");
        Saved::Directory(path)
    } else {
        Saved::Link(super::link(text.unwrap_or("-"), ctx.network)?)
    };
    save(ctx, name, value)
}
