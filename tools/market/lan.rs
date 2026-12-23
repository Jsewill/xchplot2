//! The desktop owns multicast sockets and interface selection. The simulator
//! can browse and announce only on loopback. Never put invitations on mDNS.
use super::{catalog::Pool, terms::*, transport::*, ContextHost};
use crate::desktop::{DesktopHost, MarketLanEntry, MarketLanOptions};
use anyhow::{ensure, Context, Result};
use clap::{Args, ValueEnum};
use std::ffi::{c_void, CStr, CString};
use std::net::{IpAddr, SocketAddr};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum Discovery {
    On,
    Off,
}

#[derive(Args, Default)]
pub struct Announce {
    /// List this public pool on the local network. Off by default.
    #[arg(long, requires = "public", value_enum)]
    pub discovery: Option<Discovery>,
    /// Public LAN name, for example "Orchard". Defaults to the pool ID.
    #[arg(long, requires = "discovery")]
    pub name: Option<String>,
    /// Limit the LAN listing to this interface.
    #[arg(long, requires = "discovery")]
    pub interface: Option<String>,
}

pub struct Lan {
    handle: *mut c_void,
    host: DesktopHost,
}

impl Drop for Lan {
    fn drop(&mut self) {
        (self.host.lan_stop)(self.handle)
    }
}

impl Lan {
    fn start(
        ctx: &ContextHost,
        interface: Option<&str>,
        pin: &str,
        name: &str,
        addr: Option<SocketAddr>,
    ) -> Result<Self> {
        let nic = match ctx.network {
            Network::Simulator => {
                ensure!(
                    interface.is_none_or(|s| s == "lo"),
                    "Use the loopback interface lo on the simulator"
                );
                "lo"
            }
            Network::Testnet11 => interface.unwrap_or_default(),
        };
        let network = CString::new(format!("{:?}", ctx.network).to_lowercase())?;
        let interface_name = CString::new(nic)?;
        let name = CString::new(name)?;
        let pin = CString::new(pin)?;
        let host = CString::new(addr.map(|a| a.ip().to_string()).unwrap_or_default())?;
        let config = MarketLanOptions {
            network: network.as_ptr(),
            interface_name: interface_name.as_ptr(),
            name: name.as_ptr(),
            pin: pin.as_ptr(),
            host: host.as_ptr(),
            port: addr.map_or(0, |a| a.port()),
        };
        let handle = (ctx.host.lan_start)(&config);
        ensure!(
            !handle.is_null(),
            "LAN discovery is unavailable. Check --interface or use a saved pool or link."
        );
        Ok(Self {
            handle,
            host: ctx.host,
        })
    }

    pub fn announce(
        ctx: &ContextHost,
        options: Announce,
        link: Link,
        local: SocketAddr,
    ) -> Result<Option<Self>> {
        if options.discovery != Some(Discovery::On) {
            ensure!(
                options.name.is_none() && options.interface.is_none(),
                "Use --discovery on with --name or --interface"
            );
            return Ok(None);
        }
        ensure!(
            link.is_public_pool(),
            "Only public pools may advertise on the LAN"
        );
        let pin = link.endpoint.pin.to_string();
        let name = options
            .name
            .unwrap_or_else(|| format!("Pool {}", &pin[..12]));
        super::catalog::label(&name)?;
        match Self::start(ctx, options.interface.as_deref(), &pin, &name, Some(local)) {
            Ok(announcer) => {
                println!("LAN listing  {name} · nearby buyers and sellers can find this pool");
                Ok(Some(announcer))
            }
            Err(e) => {
                eprintln!("This pool is running by link only. {e:#}");
                Ok(None)
            }
        }
    }

    pub fn nearby(ctx: &ContextHost, interface: Option<&str>) -> Result<Vec<Pool>> {
        let lan = Self::start(ctx, interface, "", "", None)?;
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(2) && !(ctx.host.cancelled)() {
            thread::sleep(Duration::from_millis(50));
        }
        let mut entries = vec![
            MarketLanEntry {
                name: [0; 65],
                host: [0; 65],
                pin: [0; 65],
                port: 0
            };
            128
        ];
        let n = (lan.host.lan_read)(lan.handle, entries.as_mut_ptr(), entries.len());
        Ok(entries
            .iter()
            .take(n)
            .filter_map(|e| parse(e, ctx.network).ok())
            .collect())
    }
}

fn parse(entry: &MarketLanEntry, network: Network) -> Result<Pool> {
    fn text(raw: &[u8]) -> Result<&str> {
        Ok(CStr::from_bytes_until_nul(raw)?.to_str()?)
    }
    let name = text(&entry.name)?;
    super::catalog::label(name)?;
    let host = text(&entry.host)?
        .parse::<IpAddr>()
        .context("Missing LAN host")?;
    let addr = SocketAddr::new(host, entry.port);
    let pin = parse_id(text(&entry.pin)?)?;
    let link = Link {
        role: Role::Pool,
        endpoint: Endpoint { addr, pin },
        token: None,
    };
    link.check_network(network)?;
    Ok(Pool {
        name: name.to_owned(),
        link,
        source: "Nearby".to_owned(),
    })
}
