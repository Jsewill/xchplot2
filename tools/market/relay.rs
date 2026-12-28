//! A per-pool UTC calendar-month allowance for the full-duplex forwarding
//! path. Charge before forwarding. Reserve in durable windows so a crash
//! can waste at most one window, but never grants a second allowance.
use super::{store, ContextHost, Store};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use time::OffsetDateTime;

const WINDOW: u64 = 16 << 20;
const PUBLIC_DEFAULT: u64 = 100 << 30;

#[derive(Serialize, Deserialize, Copy, Clone)]
#[serde(deny_unknown_fields)]
struct Usage {
    month: i32,
    charged: u64,
    limit: u64,
    configured: bool,
}

fn month() -> i32 {
    let utc = OffsetDateTime::now_utc();
    utc.year() * 100 + utc.month() as i32
}

fn describe(state: Usage) -> String {
    let limit = if state.limit == u64::MAX {
        "unlimited".to_owned()
    } else {
        format!(
            "{} bytes remaining",
            state.limit.saturating_sub(state.charged)
        )
    };
    format!(
        "Relay · {:04}-{:02} UTC · {} bytes charged · {limit}",
        state.month / 100,
        state.month % 100,
        state.charged
    )
}

fn usage(ctx: &ContextHost) -> Result<Option<Usage>> {
    let root = Store::path(ctx.host.host_path, ctx.network, &ctx.profile, "pool", false)?;
    if root.as_os_str().is_empty() {
        return Ok(None);
    }
    store::read(&root.join("relay.json"))
}

pub fn report(ctx: &ContextHost) -> Result<Option<serde_json::Value>> {
    Ok(usage(ctx)?.map(|s| serde_json::json!({
        "month": format!("{:04}-{:02}", s.month / 100, s.month % 100),
        "charged":s.charged.to_string(),
        "remaining": (s.limit != u64::MAX).then(|| s.limit.saturating_sub(s.charged).to_string()),
    })))
}

pub fn status(ctx: &ContextHost) -> Result<()> {
    if let Some(state) = usage(ctx)? {
        println!("{}", describe(state));
    }
    Ok(())
}

struct Account {
    path: PathBuf,
    saved: Usage,
    used: u64,
    stopped: bool,
}

impl Account {
    fn open(folder: &Path, limit: Option<u64>, default_limit: u64) -> Result<Self> {
        let path = folder.join("relay.json");
        let previous = store::read::<Usage>(&path)?;
        let current = month();
        let mut saved = previous.unwrap_or(Usage {
            month: current,
            charged: 0,
            limit: default_limit,
            configured: false,
        });
        if current > saved.month {
            saved.month = current;
            saved.charged = 0;
        }
        if let Some(limit) = limit {
            saved.limit = limit;
            saved.configured = true;
        } else if !saved.configured {
            saved.limit = default_limit;
        }
        store::save(&path, &saved, previous.is_some())?;
        Ok(Self {
            path,
            used: saved.charged,
            saved,
            stopped: false,
        })
    }

    fn charge(&mut self, bytes: u64, current: i32) -> Result<()> {
        ensure!(!self.stopped, "Relay paused");
        let mut next = self.saved;
        let new_month = current > next.month;
        if new_month {
            next.month = current;
            next.charged = 0;
        }
        let used = if new_month { 0 } else { self.used };
        let total = bytes
            .checked_add(used)
            .context("Relay allowance exhausted")?;
        if total > next.limit {
            // Do not re-advertise a relay with only part of a frame left.
            ensure!(used < next.limit, "Relay allowance exhausted");
            next.charged = next.limit;
            store::save(&self.path, &next, true)?;
            self.used = next.limit;
            self.saved = next;
            anyhow::bail!("Relay allowance exhausted")
        }
        if new_month || total > next.charged {
            next.charged = total.saturating_add(WINDOW - 1).min(next.limit);
            store::save(&self.path, &next, true).context("Cannot record the relay allowance")?;
            self.saved = next;
        }
        self.used = total;
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        self.stopped = true;
        self.saved.charged = self.used;
        store::save(&self.path, &self.saved, true)?;
        println!("{}", describe(self.saved));
        Ok(())
    }
}

#[derive(Clone, Default)]
pub struct Meter(Option<Arc<Mutex<Account>>>);

impl Meter {
    pub fn start(store: &Store, limit: Option<u64>, public: bool) -> Result<Self> {
        let account = Account::open(
            &store.root,
            limit,
            if public { PUBLIC_DEFAULT } else { u64::MAX },
        )?;
        println!("{}", describe(account.saved));
        if account.saved.limit == 0 {
            println!("Introductions only · plot transfers are disabled.");
        } else {
            println!("Only forwarded bytes count. Allow extra for discovery, transport overhead and other services.");
        }
        Ok(Self(Some(Arc::new(Mutex::new(account)))))
    }

    pub fn remaining(&self) -> u64 {
        let Some(account) = &self.0 else {
            return u64::MAX;
        };
        let Ok(a) = account.lock() else { return 0 };
        if a.stopped {
            return 0;
        }
        if month() > a.saved.month || a.saved.limit == u64::MAX {
            a.saved.limit
        } else {
            a.saved.limit.saturating_sub(a.used)
        }
    }

    pub fn forward(
        &self,
        from: &mut TcpStream,
        to: &mut TcpStream,
        pair: &super::admission::Pair,
    ) -> Result<()> {
        // Stream opaque bytes with backpressure. The amount held here is
        // independent of both the file size and any untrusted length fields.
        let mut buffer = vec![0; 64 << 10];
        loop {
            let n = from.read(&mut buffer)?;
            if n == 0 {
                return Ok(());
            }
            if let Some(account) = &self.0 {
                let mut state = account
                    .lock()
                    .map_err(|_| anyhow::anyhow!("Relay allowance unavailable"))?;
                let current = month();
                let available = !state.stopped
                    && (current > state.saved.month || state.used < state.saved.limit);
                if let Err(error) = state.charge(n as u64, current) {
                    if available {
                        eprintln!("{error:#}. Discovery remains available. Check market status or adjust --relay-limit.");
                        if state.used < state.saved.limit {
                            state.stopped = true;
                        }
                    }
                    return Err(error);
                }
            }
            to.write_all(&buffer[..n])?;
            pair.progress();
        }
    }

    pub fn finish(&self) -> Result<()> {
        if let Some(account) = &self.0 {
            account
                .lock()
                .map_err(|_| anyhow::anyhow!("Relay allowance unavailable"))?
                .finish()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn allowance_survives_restart_and_clock_rollback() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let now = month();
        let mut account = Account::open(dir.path(), Some(WINDOW * 2), 0)?;
        account.charge(1, now)?;
        drop(account);
        let mut resumed = Account::open(dir.path(), None, 0)?;
        assert_eq!(resumed.used, WINDOW);
        resumed.charge(WINDOW, now)?;
        assert!(resumed.charge(1, now - 1).is_err());
        resumed.charge(13, now + 1)?;
        resumed.finish()?;
        assert!(resumed.charge(1, now + 1).is_err());
        assert_eq!(Account::open(dir.path(), None, 0)?.used, 13);
        Ok(())
    }

    #[test]
    fn smaller_limit_never_resets_usage_and_default_follows_visibility() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut account = Account::open(dir.path(), None, u64::MAX)?;
        account.charge(49, month())?;
        account.finish()?;
        let mut capped = Account::open(dir.path(), None, 50)?;
        assert!(capped.charge(2, month()).is_err());
        assert_eq!(capped.used, 50);
        let mut disabled = Account::open(dir.path(), Some(0), 50)?;
        assert!(disabled.charge(1, month()).is_err());
        assert_eq!(disabled.used, 50);
        disabled.finish()?;
        assert_eq!(Account::open(dir.path(), Some(100), 0)?.used, 50);
        Ok(())
    }
}
