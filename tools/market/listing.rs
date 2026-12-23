//! Public pools can also carry invitation-only rooms. Only the room ID,
//! provider key and availability are needed to match two outbound connections.
//! The relay cannot read a room's signed quote or authorize a delivery.
use super::{terms::*, transport::Link};
use anyhow::{ensure, Context, Result};
use aws_lc_rs::aead::{Aad, Nonce, RandomizedNonceKey, AES_256_GCM};
use chia_bls::PublicKey;
use coin_protocol::Bytes32;
use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
pub enum Advertisement {
    Open(Box<Signed<Offer>>),
    Room {
        id: Bytes32,
        provider: Box<PublicKey>,
        available: bool,
        nonce: [u8; 12],
        ciphertext: String,
    },
}

fn key(secret: Bytes32) -> Result<RandomizedNonceKey> {
    RandomizedNonceKey::new(&AES_256_GCM, secret.as_ref())
        .ok()
        .context("Cannot open this private room")
}

impl Advertisement {
    pub fn new(link: Link, quote: Signed<Offer>) -> Result<Self> {
        ensure!(
            quote.body.pool == link.pool_id()?,
            "The offer belongs to a different pool"
        );
        let Some(secret) = link.room_secret()? else {
            return Ok(Self::Open(Box::new(quote)));
        };
        let id = link.room_id()?.context("Missing room ID")?;
        let mut bytes = serde_json::to_vec(&quote)?;
        let nonce = key(secret)?
            .seal_in_place_append_tag(Aad::from(id.as_ref()), &mut bytes)
            .ok()
            .context("Cannot encrypt the private offer")?;
        Ok(Self::Room {
            id,
            provider: Box::new(quote.body.provider),
            available: quote.body.available,
            nonce: *nonce.as_ref(),
            ciphertext: hex::encode(bytes),
        })
    }

    pub fn provider(&self) -> PublicKey {
        match self {
            Self::Open(quote) => quote.body.provider,
            Self::Room { provider, .. } => **provider,
        }
    }

    pub fn room(&self) -> Option<Bytes32> {
        match self {
            Self::Open(_) => None,
            Self::Room { id, .. } => Some(*id),
        }
    }

    pub fn available(&self) -> bool {
        match self {
            Self::Open(quote) => quote.body.available,
            Self::Room { available, .. } => *available,
        }
    }

    pub fn check(&self, network: Network, relay: Bytes32, public: bool) -> Result<()> {
        match self {
            Self::Open(quote) => {
                ensure!(quote.body.pool == Some(relay), "Wrong relay for this offer");
                ensure!(
                    !public || !quote.body.accepts_wallet,
                    "Public offers must use prepaid orders"
                );
                quote.validate(network, now())?;
            }
            Self::Room { ciphertext, .. } => {
                ensure!(public, "Use a public relay to host private rooms");
                // Bound even opaque registrations so the entire offer book
                // always fits in a single control frame.
                ensure!(
                    (32..=3072).contains(&ciphertext.len())
                        && ciphertext.bytes().all(|b| b.is_ascii_hexdigit()),
                    "Invalid private offer"
                );
            }
        }
        Ok(())
    }

    pub fn open(self, link: Link, network: Network) -> Result<Signed<Offer>> {
        ensure!(
            self.room() == link.room_id()? && self.available(),
            "Offer unavailable"
        );
        let provider = self.provider();
        let quote = match self {
            Self::Open(quote) => *quote,
            Self::Room {
                id,
                nonce,
                ciphertext,
                ..
            } => {
                let mut bytes = hex::decode(ciphertext)?;
                let secret = link.room_secret()?.context("Use the room invitation")?;
                let data = key(secret)?
                    .open_in_place(
                        Nonce::assume_unique_for_key(nonce),
                        Aad::from(id.as_ref()),
                        &mut bytes,
                    )
                    .ok()
                    .context("Could not authenticate this private offer")?;
                serde_json::from_slice(data)?
            }
        };
        ensure!(
            quote.body.provider == provider
                && quote.body.available
                && quote.body.pool == link.pool_id()?,
            "This offer does not belong to the selected provider and pool"
        );
        quote.validate(network, now())?;
        Ok(quote)
    }
}
