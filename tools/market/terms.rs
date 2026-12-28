//! The wire format consists only of versioned, signed structs. In particular
//! an order cannot name paths, programs, arguments, seeds or wallet keys.
use anyhow::{bail, ensure, Context, Result};
use chia_bls::{sign, verify, PublicKey, SecretKey, Signature};
use coin_protocol::Bytes32;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::net::SocketAddr;
use std::str::FromStr;
use std::time::{SystemTime, UNIX_EPOCH};

pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

pub fn random() -> Result<Bytes32> {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).context("Cannot obtain operating system randomness")?;
    Ok(bytes.into())
}

pub fn digest(bytes: impl AsRef<[u8]>) -> Bytes32 {
    Bytes32::new(Sha256::digest(bytes).into())
}

pub fn parse_id(text: &str) -> Result<Bytes32> {
    let mut bytes = [0; 32];
    hex::decode_to_slice(text.strip_prefix("0x").unwrap_or(text), &mut bytes)
        .context("Expected 64 hexadecimal digits")?;
    Ok(bytes.into())
}

pub fn address(id: Bytes32) -> String {
    bech32::encode::<bech32::Bech32m>(bech32::Hrp::parse_unchecked("txch"), id.as_ref())
        .expect("fixed-length Chia address")
}

pub fn puzzle_hash(text: &str) -> Result<Bytes32> {
    let decoded = bech32::primitives::decode::CheckedHrpstring::new::<bech32::Bech32m>(text)
        .context("Use a complete txch1… testnet address")?;
    let bytes = decoded.byte_iter().collect::<Vec<_>>();
    ensure!(
        decoded.hrp().as_str() == "txch" && bytes.len() == 32,
        "Use a txch1… testnet address. Mainnet payments are disabled."
    );
    let id = Bytes32::try_from(bytes.as_slice())?;
    ensure!(
        text == address(id) && id != Bytes32::default(),
        "Use a nonzero, lowercase txch1… address"
    );
    Ok(id)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Network {
    Testnet11,
    Simulator,
}

impl Network {
    pub fn k(self) -> u8 {
        match self {
            Self::Testnet11 => 28,
            Self::Simulator => 18,
        }
    }

    pub fn genesis(self) -> Bytes32 {
        parse_id(match self {
            Self::Testnet11 => "37a90eb5185a9c4439a91ddc98bbadce7b4feba060d50116a067de66bf236615",
            Self::Simulator => "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        })
        .expect("Chia genesis")
    }

    pub fn signature_domain(self) -> Bytes32 {
        match self {
            Self::Testnet11 => self.genesis(),
            Self::Simulator => {
                parse_id("ccd5bb71183532bff220ba46c268991a3ff07eb358e8255a65c30a2dce0e5fbb")
                    .expect("Chia simulator AGG_SIG_ME_ADDITIONAL_DATA")
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Asset {
    Xch,
    Cat(Bytes32),
}

impl FromStr for Asset {
    type Err = anyhow::Error;
    fn from_str(text: &str) -> Result<Self> {
        if text.eq_ignore_ascii_case("xch") || text.eq_ignore_ascii_case("txch") {
            return Ok(Self::Xch);
        }
        let id = parse_id(text)
            .context("Use XCH or the full CAT asset ID. Tickers alone can be ambiguous.")?;
        ensure!(id != Bytes32::default(), "Use a nonzero CAT asset ID");
        Ok(Self::Cat(id))
    }
}

// Decimal CLI values are integers at the chosen precision. The seller's
// local costs may be zero, but a price or budget must be positive.
pub fn parse_units(text: &str, decimals: usize) -> Result<u64> {
    let (whole, fraction) = text.split_once('.').unwrap_or((text, ""));
    ensure!(
        !whole.is_empty()
            && !text.ends_with('.')
            && whole.bytes().all(|c| c.is_ascii_digit())
            && fraction.bytes().all(|c| c.is_ascii_digit())
            && fraction.len() <= decimals,
        "Use a nonnegative amount with up to {decimals} decimal places"
    );
    format!("{whole}{fraction:0<decimals$}")
        .parse()
        .context("Amount is too large")
}

pub fn format_units(amount: u64, places: usize) -> String {
    let scale = 10u64.pow(places as u32);
    let s = format!("{}.{:0places$}", amount / scale, amount % scale);
    s.trim_end_matches('0').trim_end_matches('.').to_owned()
}

impl Asset {
    fn decimals(self) -> usize {
        match self {
            Self::Xch => 12,
            Self::Cat(_) => 3,
        }
    }

    /// Wallet units on the command line, integer mojos everywhere else.
    pub fn amount(self, text: &str) -> Result<u64> {
        let amount = parse_units(text, self.decimals())?;
        ensure!(amount > 0, "Choose a price or budget of at least one mojo");
        Ok(amount)
    }

    pub fn units(self, amount: u64) -> String {
        format_units(amount, self.decimals())
    }

    pub fn scale(self) -> u64 {
        10u64.pow(self.decimals() as u32)
    }

    /// Keep decimals as strings in app reports, including values beyond the
    /// exact integer range of a JavaScript number.
    pub fn label(self) -> &'static str {
        match self {
            Self::Xch => "TXCH",
            Self::Cat(_) => "CAT",
        }
    }

    pub fn identifier(self) -> Option<String> {
        match self {
            Self::Xch => None,
            Self::Cat(id) => Some(id.to_string()),
        }
    }

    pub fn display(self, amount: u64) -> String {
        let units = self.units(amount);
        match self {
            Self::Xch => format!("{units} TXCH"),
            Self::Cat(id) => format!("{units} CAT {id}"),
        }
    }
}

// Sign the canonical serialization of a closed type. Version and message
// purpose are part of the signed bytes. Payment signatures have their own
// on-chain domain and never use this function.
pub fn commitment<T: Serialize>(purpose: &str, body: &T) -> Result<Bytes32> {
    Ok(digest(serde_json::to_vec(&(
        "xchplot2/market/1",
        purpose,
        body,
    ))?))
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Signed<T> {
    pub body: T,
    pub signature: Signature,
}

impl<T: Serialize> Signed<T> {
    pub fn new(purpose: &str, body: T, key: &SecretKey) -> Result<Self> {
        let signature = sign(key, commitment(purpose, &body)?);
        Ok(Self { body, signature })
    }
    pub fn check(&self, purpose: &str, key: &PublicKey) -> Result<()> {
        ensure!(
            *key != PublicKey::default()
                && verify(&self.signature, key, commitment(purpose, &self.body)?),
            "Could not verify the {purpose} signature. Stop and check the other party's identity."
        );
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Endpoint {
    pub addr: SocketAddr,
    pub pin: Bytes32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Payment {
    Escrow,
    Wallet,
}

// The time between the delivery deadline and the refund condition belongs
// to the seller. Both parties must allow time for chain inclusion.
pub const CLAIM_WINDOW: u64 = 6 * 3600;
pub const OFFER_LIFETIME: u64 = 600;
// Each order has one bounded control frame. Larger purchases are split.
pub const MAX_GROUPS: usize = 1024;

// The original signed offer has no format field. Its *only* meaning is
// pos2-1.0, even after the default changes. Keep that exact encoding so
// existing signatures, order IDs, deposits and relay registrations survive.
const ORIGINAL_FORMAT: &str = "pos2-1.0";
pub const PLOT_FORMAT: &str = ORIGINAL_FORMAT;

pub(super) fn original_format() -> String {
    ORIGINAL_FORMAT.into()
}

fn is_original_format(value: &str) -> bool {
    value == ORIGINAL_FORMAT
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Offer {
    pub network: Network,
    #[serde(
        default = "original_format",
        skip_serializing_if = "is_original_format"
    )]
    pub plot_format: String,
    pub provider: PublicKey,
    pub endpoint: Endpoint,
    // A pool may have both LAN and Internet addresses. Sign its identity,
    // not the route chosen by the buyer.
    pub pool: Option<Bytes32>,
    pub payout: Bytes32,
    pub asset: Asset,
    pub price: u64,
    pub strength: u8,
    pub capacity: u32,
    pub max_group: u16,
    pub accepts_wallet: bool,
    pub available: bool,
    pub expires: u64,
}

impl Offer {
    // Check at work admission. Keep journal inspection, cancellation,
    // settlement and refunds available across a format transition.
    pub fn check_format(&self) -> Result<()> {
        ensure!(
            self.plot_format == PLOT_FORMAT,
            "This order uses another plot format. Use a matching build to continue or choose a {PLOT_FORMAT} provider."
        );
        Ok(())
    }

    pub fn check_format_name(&self) -> Result<()> {
        ensure!(
            !self.plot_format.is_empty()
                && self.plot_format.len() <= 32
                && self.plot_format.bytes().all(|b| b.is_ascii_lowercase()
                    || b.is_ascii_digit()
                    || matches!(b, b'.' | b'-')),
            "Invalid plot format in the provider's offer"
        );
        Ok(())
    }
}

impl Signed<Offer> {
    pub fn validate(&self, network: Network, time: u64) -> Result<()> {
        let offer = &self.body;
        self.check("offer", &offer.provider)?;
        ensure!(
            offer.network == network,
            "This offer is for a different network"
        );
        offer.check_format_name()?;
        ensure!(
            offer.expires > time && offer.expires <= time.saturating_add(OFFER_LIFETIME + 60),
            "Offer expired or clocks disagree. Refresh the offers and check both clocks."
        );
        ensure!(
            offer.price > 0
                && offer.capacity > 0
                && offer.max_group > 0
                && offer.payout != Bytes32::default()
                && offer.asset != Asset::Cat(Bytes32::default())
                && (2..=17.min(network.k() - 3)).contains(&offer.strength),
            "The provider advertised an unsupported price, capacity or strength"
        );
        Ok(())
    }
}

// A file buyer knows the exact group IDs in advance. A running fill
// chooses its next member as drives, workers and capacity change. The
// prepaid limit stays fixed, while each fetch names one public task.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Work {
    Files {
        #[serde(deserialize_with = "super::transport::bounded_list::<_, _, MAX_GROUPS>")]
        groups: Vec<Bytes32>,
        members: u16,
        collection: u8,
    },
    Fill {
        limit: u32,
        reference: Bytes32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Member {
    pub group: Bytes32,
    pub collection: u8,
    pub index: u16,
}

impl Member {
    // The plot header counts from zero. Match the number shown by fill.
    pub fn number(self) -> u32 {
        u32::from(self.index) + 1
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Order {
    pub quote: Signed<Offer>,
    pub buyer: PublicKey,
    pub refund: Bytes32,
    pub payment: Payment,
    /// Maximum network fee in test XCH mojos for each payment.
    pub fee_allowance: u64,
    pub work: Work,
    pub deliver_by: u64,
}

impl Order {
    pub fn id(&self) -> Result<Bytes32> {
        commitment("order", self)
    }
    pub fn offer(&self) -> &Offer {
        &self.quote.body
    }
    pub fn is_fill(&self) -> bool {
        matches!(self.work, Work::Fill { .. })
    }
    pub fn unit(&self) -> &'static str {
        if self.is_fill() {
            "member"
        } else {
            "file"
        }
    }
    pub fn units(&self) -> usize {
        match &self.work {
            Work::Files { groups, .. } => groups.len(),
            Work::Fill { limit, .. } => *limit as usize,
        }
    }
    pub fn members(&self) -> u16 {
        match self.work {
            Work::Files { members, .. } => members,
            Work::Fill { .. } => 1,
        }
    }
    pub fn file(&self, index: usize) -> Result<(Bytes32, u8)> {
        let Work::Files {
            groups, collection, ..
        } = &self.work
        else {
            bail!("This order supplies individual fill members");
        };
        Ok((
            *groups.get(index).context("Unknown plot group")?,
            *collection,
        ))
    }
    pub fn group_price(&self) -> Result<u64> {
        self.offer()
            .price
            .checked_mul(self.members().into())
            .context("Price per group is too large")
    }
    pub fn total(&self) -> Result<u64> {
        self.group_price()?
            .checked_mul(self.units() as u64)
            .context("Order total is too large")
    }
    pub fn deadline(&self) -> Result<u64> {
        self.deliver_by
            .checked_add(CLAIM_WINDOW)
            .context("Invalid payment deadline")
    }
    pub fn validate(&self, network: Network, time: u64) -> Result<()> {
        self.quote.validate(network, time)?;
        let offer = self.offer();
        offer.check_format()?;
        ensure!(
            offer.available,
            "This provider is already completing another order"
        );
        ensure!(
            self.refund != Bytes32::default() && self.refund != offer.payout,
            "Choose a refund address distinct from the provider payout"
        );
        ensure!(
            self.buyer != PublicKey::default() && self.buyer != offer.provider,
            "Buyer and provider need separate market identities"
        );
        ensure!(
            self.deliver_by > time && self.deliver_by <= time.saturating_add(7 * 86400),
            "Choose a delivery window of at most seven days"
        );
        self.deadline()?;
        let n = self.units();
        let members = self.members();
        ensure!(
            (1..=MAX_GROUPS).contains(&n)
                && members > 0
                && members <= offer.max_group
                && n as u64 * u64::from(members) <= u64::from(offer.capacity),
            "Order exceeds the provider's available capacity or group size"
        );
        match &self.work {
            Work::Files { groups, .. } => ensure!(
                groups.iter().collect::<HashSet<_>>().len() == n,
                "Duplicate plot group in this order"
            ),
            Work::Fill { reference, .. } => ensure!(
                self.payment == Payment::Escrow && *reference != Bytes32::default(),
                "A fill worker needs a prepaid order for one farm"
            ),
        }
        if self.payment == Payment::Wallet && !offer.accepts_wallet {
            bail!("This provider requires a deposit before plotting")
        }
        let total = self.total()?;
        if offer.asset == Asset::Xch {
            let principal = if self.payment == Payment::Escrow {
                total
            } else {
                self.group_price()?
            };
            principal
                .checked_add(self.fee_allowance)
                .context("Deposit including fees exceeds the wallet amount limit")?;
        }
        ensure!(
            network == Network::Simulator || self.fee_allowance > 0,
            "A Testnet11 order needs a network fee allowance"
        );
        Ok(())
    }
}

#[cfg(test)]
pub fn sample_order(payment: Payment) -> (Order, SecretKey, SecretKey) {
    let seller = SecretKey::from_seed(&[7; 32]);
    let buyer = SecretKey::from_seed(&[1; 32]);
    let quote = Signed::new(
        "offer",
        Offer {
            network: Network::Simulator,
            plot_format: PLOT_FORMAT.into(),
            pool: None,
            provider: seller.public_key(),
            endpoint: Endpoint {
                addr: "127.0.0.1:2000".parse().unwrap(),
                pin: [12; 32].into(),
            },
            payout: [5; 32].into(),
            asset: Asset::Xch,
            price: 37,
            strength: 2,
            capacity: 4096,
            max_group: 128,
            accepts_wallet: true,
            available: true,
            expires: 500,
        },
        &seller,
    )
    .unwrap();
    let order = Order {
        quote,
        buyer: buyer.public_key(),
        refund: [6; 32].into(),
        payment,
        fee_allowance: 0,
        work: Work::Files {
            members: 2,
            groups: vec![[2; 32].into(), [3; 32].into(), [4; 32].into()],
            collection: 7,
        },
        deliver_by: 10000,
    };
    order.validate(Network::Simulator, 100).unwrap();
    (order, buyer, seller)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn an_existing_order_keeps_its_id_and_a_different_format_needs_a_new_agreement() -> Result<()> {
        let (mut order, _, seller) = sample_order(Payment::Escrow);
        let original_id = order.id()?;
        // Generated by the unextended market/1 sample order. Changing a
        // default must never change a deposit address for a saved order.
        assert_eq!(
            original_id,
            parse_id("23b6bccd146e8d6b5ebc4ebb9d35388d9bf1fd53c93dc882901b161f4b39dd58")?
        );
        let old = serde_json::to_string(&order)?;
        assert!(!old.contains("plot_format"));
        let restored: Order = serde_json::from_str(&old)?;
        assert_eq!(restored.offer().plot_format, "pos2-1.0");
        assert_eq!(restored.id()?, original_id);
        restored.validate(Network::Simulator, 100)?;

        order.quote.body.plot_format = "example-9".into();
        assert!(order.quote.check("offer", &seller.public_key()).is_err());
        order.quote = Signed::new("offer", order.quote.body, &seller)?;
        assert_ne!(order.id()?, original_id);
        order.quote.validate(Network::Simulator, 100)?;
        assert!(order
            .validate(Network::Simulator, 100)
            .unwrap_err()
            .to_string()
            .contains("plot format"));
        Ok(())
    }

    #[test]
    fn price_roundtrips_exactly() {
        for asset in [Asset::Xch, Asset::Cat([42; 32].into())] {
            for amount in [1, 10, 1001, 100_000_000_000, u64::MAX] {
                let text = asset.display(amount);
                assert_eq!(
                    asset
                        .amount(text.split_whitespace().next().unwrap())
                        .unwrap(),
                    amount
                );
            }
            for invalid in [
                "",
                "0",
                "0.0",
                "-1",
                "1.",
                ".1",
                "1.2.3",
                "1e-3",
                "1,000",
                "+2",
                "18446744073709551616",
            ] {
                assert!(asset.amount(invalid).is_err(), "{invalid}")
            }
        }
        assert_eq!(Asset::Xch.amount("0.000000000001").unwrap(), 1);
        assert!(Asset::Xch.amount("0.0000000000001").is_err());
        assert_eq!(Asset::Cat([3; 32].into()).amount("1.002").unwrap(), 1002);
        assert!(Asset::Cat([3; 32].into()).amount("0.0001").is_err());
    }
    #[test]
    fn signatures_cannot_be_reused_across_actions() {
        let sk = SecretKey::from_seed(&[7; 32]);
        let key = sk.public_key();
        let sig = Signed::new("take", 9, &sk).unwrap();
        sig.check("take", &key).unwrap();
        assert!(sig.check("cancel", &key).is_err());
        assert!(sig.check("take", &PublicKey::default()).is_err());
    }
}
