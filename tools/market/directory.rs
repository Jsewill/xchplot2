//! A directory is a starting list of public pool pins, never a list of
//! sellers or prices. Only a live pool can supply signed, current offers.
use super::{
    catalog::{label, Pool},
    terms::*,
    transport::*,
};
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use std::fs::{self, File};
use std::io::Read;
use std::net::IpAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

pub const PROJECT: &str = "https://jsewill.github.io/xchplot2/market.json";
const MAX_BYTES: u64 = 128 << 10;
pub const MAX_POOLS: usize = 64;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Directory {
    network: Network,
    #[serde(deserialize_with = "bounded_list::<_, _, MAX_POOLS>")]
    pools: Vec<Entry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    name: String,
    link: String,
}

// A public directory or introduction never authorizes a connection into
// the buyer's private LAN. Only an explicit link or LAN selection can do so.
pub fn public_endpoint(ep: Endpoint, network: Network) -> bool {
    if check_addr(ep.addr).is_err() || ep.pin == Default::default() {
        return false;
    }
    let ip = ep.addr.ip();
    if network == Network::Simulator {
        return ip.is_loopback();
    }
    public_address(ep.addr)
}

pub fn public_address(addr: std::net::SocketAddr) -> bool {
    let ip = addr.ip();
    match ip {
        IpAddr::V4(v) => {
            !v.is_loopback()
                && !v.is_private()
                && !v.is_link_local()
                && !v.is_documentation()
                && !matches!(
                    v.octets(),
                    [0 | 224.., ..]
                        | [100, 64..=127, ..]
                        | [192, 0, 0, _]
                        | [192, 88, 99, _]
                        | [198, 18..=19, ..]
                )
        }
        IpAddr::V6(v) => {
            matches!(v.segments()[0], 0x2000..=0x3fff)
                && !matches!(
                    v.segments(),
                    [0x2001, 0..=0x1ff | 0xdb8, ..] | [0x2002, ..] | [0x3fff, 0..=0xfff, ..]
                )
        }
    }
}

pub fn location(raw: &str, network: Network) -> Result<String> {
    ensure!(
        !raw.is_empty() && raw.len() <= 4096 && !raw.chars().any(char::is_control),
        "Use a directory file or HTTPS URL"
    );
    if raw.starts_with("xchplot2://") {
        let link: Link = raw.parse()?;
        ensure!(
            link.is_public_pool() && public_endpoint(link.endpoint, network),
            "Choose a public pool on this network as a starting point"
        );
        return Ok(link.to_string());
    }
    if raw.contains("://") {
        ensure!(
            network != Network::Simulator,
            "Use a local directory file for simulator tests"
        );
        let uri: ureq::http::Uri = raw.parse().context("Check the directory URL")?;
        ensure!(
            uri.scheme_str() == Some("https")
                && uri.host().is_some()
                && uri.authority().is_some_and(|a| !a.as_str().contains('@'))
                && !raw.contains(['#', '?', '\\']),
            "Use a public HTTPS address without credentials, a query or a fragment"
        );
        return Ok(raw.to_owned());
    }
    let path = std::path::absolute(raw)?;
    ensure!(
        fs::symlink_metadata(&path)
            .context("Cannot open the pool directory file. Check its path and permissions.")?
            .is_file(),
        "Choose a regular directory file"
    );
    Ok(path
        .to_str()
        .context("Use a UTF-8 directory path")?
        .to_owned())
}

fn https(url: &str) -> Result<Vec<u8>> {
    let tls = ureq::tls::TlsConfig::builder()
        .unversioned_rustls_crypto_provider(Arc::new(rustls::crypto::aws_lc_rs::default_provider()))
        .build();
    let agent = ureq::Agent::config_builder()
        .tls_config(tls)
        .https_only(true)
        .timeout_global(Some(Duration::from_secs(6)))
        .max_redirects(0)
        .max_response_header_size(16384)
        .build()
        .new_agent();
    let mut response = agent
        .get(url)
        .header("accept", "application/json")
        .header("accept-encoding", "identity")
        .call()
        .context(
            "Cannot read this community directory. Check your connection or use a saved pool.",
        )?;
    ensure!(
        response.status().as_u16() == 200,
        "Use the final HTTPS address of the public pool list"
    );
    ensure!(
        response
            .headers()
            .get_all("content-encoding")
            .iter()
            .all(|value| value.as_bytes().eq_ignore_ascii_case(b"identity")),
        "Serve the pool directory as uncompressed JSON"
    );
    Ok(response
        .body_mut()
        .with_config()
        .limit(MAX_BYTES)
        .read_to_vec()?)
}

pub fn read(source: &str, title: &str, network: Network) -> Result<Vec<Pool>> {
    let path = location(source, network)?;
    if path.starts_with("xchplot2://") {
        return Ok(vec![Pool {
            name: title.to_owned(),
            link: path.parse()?,
            source: "Directory".to_owned(),
        }]);
    }
    let data = if path.contains("://") {
        https(&path)?
    } else {
        let mut bytes = Vec::new();
        File::open(Path::new(&path))?
            .take(MAX_BYTES + 1)
            .read_to_end(&mut bytes)?;
        bytes
    };
    parse(&data, title, network)
}

fn parse(data: &[u8], source: &str, network: Network) -> Result<Vec<Pool>> {
    ensure!(
        data.len() <= MAX_BYTES as usize,
        "Directory is larger than 128 KiB"
    );
    let doc: Directory = serde_json::from_slice(data).map_err(|_| {
        anyhow::anyhow!("Expected a JSON directory with a network and up to {MAX_POOLS} pools")
    })?;
    ensure!(
        doc.network == network,
        "This directory uses a different network"
    );
    let mut result = Vec::new();
    for entry in doc.pools {
        label(&entry.name)?;
        let link: Link = entry.link.parse()?;
        ensure!(link.is_public_pool() && public_endpoint(link.endpoint, network), "Directories can contain only public pool links on the selected network. Save private invitations separately.");
        result.push(Pool {
            name: entry.name,
            source: source.to_owned(),
            link,
        });
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_project_list_contains_only_public_testnet_pools() -> Result<()> {
        let data = include_bytes!("../../site/market.json");
        let entries = parse(data, "xchplot2", Network::Testnet11)?;
        let mut pins = std::collections::HashSet::new();
        assert!(entries.iter().all(|row| pins.insert(row.link.endpoint.pin)));
        assert!(parse(data, "xchplot2", Network::Simulator).is_err());
        Ok(())
    }

    #[test]
    fn directory_stops_at_the_count_and_size_limits() {
        let row = serde_json::json!({
            "name": "Local",
            "link": format!("xchplot2://pool/127.0.0.1:18460/{}", "11".repeat(32))
        });
        for n in [MAX_POOLS, MAX_POOLS + 1] {
            let data = serde_json::to_vec(&serde_json::json!({
                "network":"simulator", "pools":vec![row.clone(); n]
            }))
            .unwrap();
            assert_eq!(
                parse(&data, "Test", Network::Simulator).is_ok(),
                n == MAX_POOLS
            );
            assert!(parse(&data, "Test", Network::Testnet11).is_err());
        }
        let mut long = br#"{"network":"simulator","pools":[]}"#.to_vec();
        long.resize(MAX_BYTES as usize + 1, b' ');
        assert!(parse(&long, "Test", Network::Simulator).is_err());
        let mut private = row;
        private["link"] =
            format!("{}#{}", private["link"].as_str().unwrap(), "22".repeat(32)).into();
        let data =
            serde_json::to_vec(&serde_json::json!({"network":"simulator","pools":[private]}))
                .unwrap();
        assert!(parse(&data, "Test", Network::Simulator).is_err());
    }
}
