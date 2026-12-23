//! A buyer can only authorize the fixed destinations in settlement.clsp.
//! There is no broker spending key. A cumulative authorization is tied to
//! one funding coin. The provider co-signs the final count, so an earlier
//! buyer signature alone cannot close a channel for less.
use super::terms::*;
use anyhow::{ensure, Context, Result};
use chia_bls::{sign, verify, SecretKey, Signature};
use chia_puzzle_types::{
    cat::{CatArgs, CatSolution},
    CoinProof, LineageProof,
};
use chia_puzzles::{CAT_PUZZLE, CAT_PUZZLE_HASH};
use clvm_traits::{clvm_curried_args, clvm_list, FromClvm, ToClvm};
use clvm_utils::{tree_hash, CurriedProgram};
use clvmr::{
    serde::{node_from_bytes, node_to_bytes},
    Allocator, NodePtr,
};
use coin_protocol::{Bytes32, Bytes48, Coin, CoinSpend, SpendBundle};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Both parties commit to this relative height in the funding address.
/// Invoices paid after delivery have no undo window.
pub const UNDO_BLOCKS: u64 = 3;

pub struct Ticket<'a> {
    pub(super) order: &'a Order,
    invoice: Bytes32,
    pub principal: u64,
    pub amount: u64,
    pub deadline: u64,
    pub undo_blocks: u64,
    pub inner_hash: Bytes32,
    pub puzzle_hash: Bytes32,
    puzzle: Vec<u8>,
    pub fee_note: Option<FeeNote>,
}

/// CAT spends conserve the asset. A second puzzle holds only the TXCH
/// needed to pay the network and returns its change to the buyer.
pub struct FeeNote {
    pub puzzle_hash: Bytes32,
    puzzle: Vec<u8>,
}

/// A detached fee coin may also need returning if the CAT never arrived.
#[derive(Clone, Copy)]
pub struct Funds<'a> {
    pub payment: Option<(Coin, Option<&'a CoinSpend>)>,
    pub allowance: Option<Coin>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Receipt {
    pub coin: Bytes32,
    pub count: u32,
    pub delivery: Bytes32,
    pub signature: Signature,
}

#[derive(Clone, Copy)]
pub enum Action<'a> {
    Pay(&'a Receipt, &'a SecretKey),
    Forward,
    Cancel(&'a SecretKey),
    Undo(&'a SecretKey),
    Refund,
}

impl Action<'_> {
    fn opcode(self) -> u8 {
        match self {
            Self::Refund => 0,
            Self::Pay(..) | Self::Forward => 1,
            Self::Cancel(_) => 2,
            Self::Undo(_) => 3,
        }
    }
}

enum Authorization {
    Paid(u32, Bytes32),
    Cancel,
    Undo,
}

fn hash(a: &Allocator, node: NodePtr) -> Bytes32 {
    Bytes32::new(tree_hash(a, node).into())
}

pub fn asset_hash(asset: Asset, inner: Bytes32) -> Bytes32 {
    match asset {
        Asset::Xch => inner,
        Asset::Cat(id) => {
            Bytes32::new(CatArgs::curry_tree_hash(id, inner.to_bytes().into()).into())
        }
    }
}

// CAT lineage is taken from the actual parent spend, never from a provider.
// Validate the revealed module, asset and parent coin ID before reusing it.
fn parent_proof(asset: Bytes32, child: Coin, parent: &CoinSpend) -> Result<LineageProof> {
    ensure!(
        parent.coin.coin_id() == child.parent_coin_info,
        "Wrong parent for CAT deposit"
    );
    let mut a = Allocator::new();
    let puzzle = node_from_bytes(&mut a, parent.puzzle_reveal.as_ref())?;
    ensure!(
        hash(&a, puzzle) == parent.coin.puzzle_hash,
        "CAT parent reveal does not match its coin"
    );
    let parsed = CurriedProgram::<NodePtr, CatArgs<NodePtr>>::from_clvm(&a, puzzle)?;
    ensure!(
        hash(&a, parsed.program) == CAT_PUZZLE_HASH.into()
            && parsed.args.mod_hash == CAT_PUZZLE_HASH.into()
            && parsed.args.asset_id == asset,
        "Confirmation is missing the expected CAT2 parent. Use a standard CAT wallet."
    );
    Ok(LineageProof {
        parent_parent_coin_info: parent.coin.parent_coin_info,
        parent_inner_puzzle_hash: hash(&a, parsed.args.inner_puzzle),
        parent_amount: parent.coin.amount,
    })
}

impl<'a> Ticket<'a> {
    pub fn check_parent(&self, coin: Coin, spend: &CoinSpend) -> Result<()> {
        if let Asset::Cat(id) = self.order.offer().asset {
            parent_proof(id, coin, spend)?;
        }
        Ok(())
    }
    /// In wallet mode each verified file has a separate payment address.
    /// Escrow uses a single deposit covering every group in this order.
    pub fn new(order: &'a Order, index: usize) -> Result<Self> {
        ensure!(index < order.units(), "Invalid group index");
        let offer = order.offer();
        let prepaid = order.payment == Payment::Escrow;
        let deadline = order.deadline()?;
        let undo_blocks = if prepaid { UNDO_BLOCKS } else { 0 };
        let (invoice, groups, principal) = if prepaid {
            (order.id()?, order.units() as u32, order.total()?)
        } else {
            (
                commitment("invoice", &(order.id()?, index as u32))?,
                1u32,
                order.group_price()?,
            )
        };
        let allowance = if offer.asset == Asset::Xch {
            order.fee_allowance
        } else {
            0
        };
        let amount = principal
            .checked_add(allowance)
            .context("Payment including fees is too large")?;
        let mut a = Allocator::new();
        let program =
            node_from_bytes(&mut a, &hex::decode(include_str!("settlement.hex").trim())?)?;
        let inner = CurriedProgram {
            program,
            args: clvm_curried_args!(
                Bytes48::new(order.buyer.to_bytes()),
                Bytes48::new(offer.provider.to_bytes()),
                order.refund,
                offer.payout,
                invoice,
                order.group_price()?,
                groups,
                deadline,
                undo_blocks,
                allowance
            ),
        }
        .to_clvm(&mut a)?;
        let inner_hash = hash(&a, inner);
        let outer = match offer.asset {
            Asset::Xch => inner,
            Asset::Cat(asset) => CurriedProgram {
                program: node_from_bytes(&mut a, &CAT_PUZZLE)?,
                args: CatArgs::new(asset, inner),
            }
            .to_clvm(&mut a)?,
        };
        let puzzle_hash = hash(&a, outer);
        ensure!(
            asset_hash(offer.asset, inner_hash) == puzzle_hash,
            "Unexpected asset puzzle hash"
        );
        let fee_note = if offer.asset != Asset::Xch && order.fee_allowance > 0 {
            let program = node_from_bytes(
                &mut a,
                &hex::decode(include_str!("network_fee.hex").trim())?,
            )?;
            let puzzle = CurriedProgram {
                program,
                args: clvm_curried_args!(
                    Bytes48::new(order.buyer.to_bytes()),
                    Bytes48::new(offer.provider.to_bytes()),
                    order.refund,
                    invoice,
                    puzzle_hash,
                    order.fee_allowance,
                    deadline,
                    undo_blocks
                ),
            }
            .to_clvm(&mut a)?;
            Some(FeeNote {
                puzzle_hash: hash(&a, puzzle),
                puzzle: node_to_bytes(&a, puzzle)?,
            })
        } else {
            None
        };
        Ok(Self {
            order,
            invoice,
            principal,
            amount,
            deadline,
            undo_blocks,
            inner_hash,
            puzzle_hash,
            puzzle: node_to_bytes(&a, outer)?,
            fee_note,
        })
    }

    fn message(&self, coin: Bytes32, action: Authorization) -> Result<Vec<u8>> {
        let mut h = Sha256::new();
        match action {
            Authorization::Paid(count, delivery) => {
                ensure!(
                    self.order.payment == Payment::Escrow
                        && count != 0
                        && count as usize <= self.order.units(),
                    "Invalid escrow receipt count"
                );
                let mut a = Allocator::new();
                let n = count.to_clvm(&mut a)?;
                h.update(b"xchplot2/paid/1");
                h.update(self.invoice);
                h.update(delivery);
                h.update(a.atom(n).as_ref());
            }
            Authorization::Cancel => {
                h.update(b"xchplot2/cancel/1");
                h.update(self.invoice);
            }
            Authorization::Undo => {
                h.update(b"xchplot2/undo/1");
                h.update(self.invoice);
            }
        }
        let mut message = h.finalize().to_vec();
        message.extend_from_slice(coin.as_ref());
        message.extend_from_slice(self.order.offer().network.signature_domain().as_ref());
        Ok(message)
    }

    pub fn accept(
        &self,
        buyer: &SecretKey,
        coin: Coin,
        count: u32,
        delivery: Bytes32,
    ) -> Result<Receipt> {
        ensure!(
            buyer.public_key() == self.order.buyer
                && coin.puzzle_hash == self.puzzle_hash
                && coin.amount == self.amount,
            "Wrong buyer or deposit for this receipt"
        );
        let coin = coin.coin_id();
        let signature = sign(
            buyer,
            self.message(coin, Authorization::Paid(count, delivery))?,
        );
        Ok(Receipt {
            coin,
            count,
            delivery,
            signature,
        })
    }

    pub fn check(&self, receipt: &Receipt, coin: Coin) -> Result<()> {
        ensure!(
            coin.coin_id() == receipt.coin
                && coin.puzzle_hash == self.puzzle_hash
                && coin.amount == self.amount
                && verify(
                    &receipt.signature,
                    &self.order.buyer,
                    self.message(
                        receipt.coin,
                        Authorization::Paid(receipt.count, receipt.delivery)
                    )?
                ),
            "Buyer authorization does not match the confirmed deposit and delivery"
        );
        Ok(())
    }

    /// Authorize the exact fee separately from the proof of delivery.
    /// The action and fee use the canonical CLVM integer representation.
    fn fee_signature(
        &self,
        key: &SecretKey,
        action: Action<'_>,
        coin: Coin,
        target: Option<Bytes32>,
        fee: u64,
    ) -> Result<coin_bls::Signature> {
        let signer = match action {
            Action::Undo(_) | Action::Refund => self.order.buyer,
            _ => self.order.offer().provider,
        };
        ensure!(
            signer == key.public_key(),
            "Wrong payment identity for this fee"
        );
        let mut a = Allocator::new();
        let op = action.opcode().to_clvm(&mut a)?;
        let n = fee.to_clvm(&mut a)?;
        let mut h = Sha256::new();
        if self.fee_note.is_some() {
            h.update(b"xchplot2/network-fee/1");
        } else {
            h.update(b"xchplot2/fee/1");
        }
        h.update(self.invoice);
        h.update(digest(a.atom(op).as_ref()));
        if self.fee_note.is_some() {
            h.update(digest(target.as_ref().map_or(&[][..], |v| v.as_ref())));
        }
        h.update(a.atom(n).as_ref());
        let mut message = h.finalize().to_vec();
        message.extend_from_slice(coin.coin_id().as_ref());
        message.extend_from_slice(self.order.offer().network.signature_domain().as_ref());
        Ok(coin_bls::Signature::from_bytes(
            &sign(key, message).to_bytes(),
        )?)
    }

    pub fn close(
        &self,
        funds: Funds<'_>,
        action: Action<'_>,
        key: &SecretKey,
        fee: u64,
    ) -> Result<SpendBundle> {
        ensure!(
            fee <= self.order.fee_allowance,
            "Network fee exceeds the agreed allowance"
        );
        let mut bundle = if let Some((coin, parent)) = funds.payment {
            let included = self.order.offer().asset == Asset::Xch;
            let mut spend = self.primary(coin, parent, action, if included { fee } else { 0 })?;
            if included && fee > 0 {
                ensure!(
                    fee < coin.amount,
                    "The fee would consume the entire payment"
                );
                spend.aggregated_signature += &self.fee_signature(key, action, coin, None, fee)?;
            }
            spend
        } else {
            ensure!(
                funds.allowance.is_some() && matches!(action, Action::Refund | Action::Undo(_)),
                "The CAT payment must accompany its fee allowance"
            );
            SpendBundle::new(Vec::new(), coin_bls::Signature::default())
        };
        if let Some(coin) = funds.allowance {
            let note = self
                .fee_note
                .as_ref()
                .context("This order has no separate fee allowance")?;
            ensure!(
                coin.puzzle_hash == note.puzzle_hash
                    && (coin.amount == self.order.fee_allowance
                        || matches!(action, Action::Refund)),
                "The fee coin belongs to a different invoice or has the wrong amount"
            );
            ensure!(
                fee <= coin.amount,
                "The fee exceeds the deposited allowance"
            );
            let target = funds.payment.map(|(coin, _)| coin.coin_id());
            let mut a = Allocator::new();
            let solution = clvm_list!(action.opcode(), coin.amount, fee, target).to_clvm(&mut a)?;
            bundle.coin_spends.push(CoinSpend::new(
                coin,
                note.puzzle.clone().into(),
                node_to_bytes(&a, solution)?.into(),
            ));
            bundle.aggregated_signature += &self.fee_signature(key, action, coin, target, fee)?;
        } else if self.fee_note.is_some() {
            ensure!(
                fee == 0 && matches!(action, Action::Refund | Action::Undo(_)),
                "The separate TXCH allowance is missing. Check market status --chain."
            );
        }
        Ok(bundle)
    }

    /// Used by the offline demonstration with its synthetic, fee-free coins.
    pub fn spend(
        &self,
        coin: Coin,
        parent: Option<&CoinSpend>,
        action: Action<'_>,
    ) -> Result<SpendBundle> {
        self.primary(coin, parent, action, 0)
    }

    fn primary(
        &self,
        coin: Coin,
        parent: Option<&CoinSpend>,
        action: Action<'_>,
        fee: u64,
    ) -> Result<SpendBundle> {
        ensure!(
            coin.puzzle_hash == self.puzzle_hash,
            "This deposit belongs to another order"
        );
        ensure!(
            coin.amount == self.amount || matches!(action, Action::Refund),
            "Wrong deposit amount"
        );
        let verify_provider = |key: &SecretKey| -> Result<()> {
            ensure!(
                key.public_key() == self.order.offer().provider,
                "Only the provider can close this escrow"
            );
            Ok(())
        };
        let mut signature = Signature::default();
        let operation = action.opcode();
        let (count, delivery) = match action {
            Action::Pay(receipt, key) => {
                verify_provider(key)?;
                self.check(receipt, coin)?;
                signature = sign(
                    key,
                    self.message(
                        receipt.coin,
                        Authorization::Paid(receipt.count, receipt.delivery),
                    )?,
                );
                signature += &receipt.signature;
                (receipt.count, receipt.delivery)
            }
            Action::Forward => {
                ensure!(
                    self.order.payment == Payment::Wallet,
                    "This order requires a signed receipt"
                );
                (1, Bytes32::default())
            }
            Action::Cancel(key) => {
                verify_provider(key)?;
                ensure!(
                    self.order.payment == Payment::Escrow,
                    "Only deposits can be cancelled early"
                );
                signature = sign(key, self.message(coin.coin_id(), Authorization::Cancel)?);
                (0, Bytes32::default())
            }
            Action::Undo(key) => {
                ensure!(
                    self.undo_blocks > 0 && key.public_key() == self.order.buyer,
                    "Only the buyer can undo a new prepaid deposit"
                );
                signature = sign(key, self.message(coin.coin_id(), Authorization::Undo)?);
                (0, Bytes32::default())
            }
            Action::Refund => (0, Bytes32::default()),
        };
        let mut a = Allocator::new();
        let inner = clvm_list!(operation, count, delivery, coin.amount, fee).to_clvm(&mut a)?;
        let outer = match self.order.offer().asset {
            Asset::Xch => inner,
            Asset::Cat(asset) => CatSolution {
                inner_puzzle_solution: inner,
                lineage_proof: Some(parent_proof(
                    asset,
                    coin,
                    parent.context("Missing CAT parent spend from the full node")?,
                )?),
                prev_coin_id: coin.coin_id(),
                this_coin_info: coin,
                next_coin_proof: CoinProof {
                    parent_coin_info: coin.parent_coin_info,
                    inner_puzzle_hash: self.inner_hash,
                    amount: coin.amount,
                },
                prev_subtotal: 0,
                extra_delta: 0,
            }
            .to_clvm(&mut a)?,
        };
        Ok(SpendBundle::new(
            vec![CoinSpend::new(
                coin,
                self.puzzle.clone().into(),
                node_to_bytes(&a, outer)?.into(),
            )],
            coin_bls::Signature::from_bytes(&signature.to_bytes())?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clvmr::{run_program, ChiaDialect, MEMPOOL_MODE};
    use coin_bls::{aggregate_verify, PublicKey};

    fn conditions(bundle: &SpendBundle, expected: &[u8]) -> Vec<(Bytes32, u64)> {
        // Test the compiled CLVM, including the exact AGG_SIG_ME bytes it
        // emits. Do not build the expected message with Ticket::message.
        let spend = &bundle.coin_spends[0];
        let mut a = Allocator::new();
        let p = node_from_bytes(&mut a, spend.puzzle_reveal.as_ref()).unwrap();
        let s = node_from_bytes(&mut a, spend.solution.as_ref()).unwrap();
        let r = run_program(&mut a, &ChiaDialect::new(MEMPOOL_MODE), p, s, 10_000_000).unwrap();
        let list = Vec::<NodePtr>::from_clvm(&a, r.1).unwrap();
        let mut messages = Vec::new();
        let mut coins = Vec::new();
        assert_eq!(list.len(), expected.len());
        for (node, code) in list.into_iter().zip(expected) {
            let items = Vec::<NodePtr>::from_clvm(&a, node).unwrap();
            assert_eq!(u8::from_clvm(&a, items[0]).unwrap(), *code);
            match code {
                50 => {
                    let mut msg = a.atom(items[2]).as_ref().to_vec();
                    msg.extend_from_slice(spend.coin.coin_id().as_ref());
                    msg.extend_from_slice(Network::Simulator.signature_domain().as_ref());
                    messages.push((PublicKey::from_clvm(&a, items[1]).unwrap(), msg));
                }
                51 => {
                    let address = Bytes32::from_clvm(&a, items[1]).unwrap();
                    assert_eq!(Vec::<Bytes32>::from_clvm(&a, items[3]).unwrap(), [address]);
                    coins.push((address, u64::from_clvm(&a, items[2]).unwrap()));
                }
                73 => assert_eq!(u64::from_clvm(&a, items[1]).unwrap(), spend.coin.amount),
                81 | 85 => assert_eq!(u64::from_clvm(&a, items[1]).unwrap(), 10000 + CLAIM_WINDOW),
                82 | 86 => assert_eq!(u64::from_clvm(&a, items[1]).unwrap(), UNDO_BLOCKS),
                _ => panic!("unexpected condition"),
            }
        }
        assert_eq!(coins.iter().map(|v| v.1).sum::<u64>(), spend.coin.amount);
        if messages.is_empty() {
            assert_eq!(bundle.aggregated_signature, coin_bls::Signature::default());
        } else {
            assert!(aggregate_verify(
                &bundle.aggregated_signature,
                messages.iter().map(|(pk, msg)| (pk, msg.as_slice()))
            ));
        }
        coins
    }

    #[test]
    fn escrow_requires_exact_buyer_and_provider_authorizations() -> Result<()> {
        let (mut order, buyer, seller) = sample_order(Payment::Escrow);
        for size in [3, 128, 257] {
            order.work = Work::Files {
                groups: (0..size).map(|i: u32| digest(i.to_be_bytes())).collect(),
                members: 2,
                collection: 7,
            };
            let t = Ticket::new(&order, 0)?;
            let coin = Coin::new([9; 32].into(), t.puzzle_hash, t.amount);
            let mut receipt = t.accept(&buyer, coin, 2, [11; 32].into())?;
            let sale = t.spend(coin, None, Action::Pay(&receipt, &seller))?;
            assert_eq!(
                conditions(&sale, &[73, 82, 85, 50, 50, 51, 51]),
                [(order.offer().payout, 148), (order.refund, t.amount - 148)]
            );
            let replay = Coin::new([8; 32].into(), t.puzzle_hash, t.amount);
            assert!(t.check(&receipt, replay).is_err());
            assert!(t.spend(coin, None, Action::Pay(&receipt, &buyer)).is_err());
            assert!(t.spend(coin, None, Action::Forward).is_err());
            receipt.count = size;
            assert!(t.check(&receipt, coin).is_err());
            let full = t.accept(&buyer, coin, size, [12; 32].into())?;
            assert_eq!(
                conditions(
                    &t.spend(coin, None, Action::Pay(&full, &seller))?,
                    &[73, 82, 85, 50, 50, 51]
                ),
                [(order.offer().payout, t.amount)]
            );
            assert_eq!(
                conditions(&t.spend(coin, None, Action::Refund)?, &[73, 51, 81]),
                [(order.refund, t.amount)]
            );
            assert!(t.spend(coin, None, Action::Undo(&seller)).is_err());
            assert_eq!(
                conditions(
                    &t.spend(coin, None, Action::Undo(&buyer))?,
                    &[73, 86, 50, 51]
                ),
                [(order.refund, t.amount)]
            );
            assert_eq!(
                conditions(
                    &t.spend(coin, None, Action::Cancel(&seller))?,
                    &[73, 85, 50, 51]
                ),
                [(order.refund, t.amount)]
            );
        }
        Ok(())
    }
    #[test]
    fn invoices_are_unique_and_incorrect_amounts_are_returnable() -> Result<()> {
        let (order, buyer, _) = sample_order(Payment::Wallet);
        let t = Ticket::new(&order, 0)?;
        assert_ne!(t.inner_hash, Ticket::new(&order, 1)?.inner_hash);
        let coin = Coin::new([8; 32].into(), t.puzzle_hash, t.amount);
        assert!(t.spend(coin, None, Action::Undo(&buyer)).is_err());
        assert_eq!(
            conditions(&t.spend(coin, None, Action::Forward)?, &[73, 85, 51]),
            [(order.offer().payout, t.amount)]
        );
        let wrong = Coin::new([8; 32].into(), t.puzzle_hash, 1);
        assert!(t.spend(wrong, None, Action::Forward).is_err());
        assert_eq!(
            conditions(&t.spend(wrong, None, Action::Refund)?, &[73, 51]),
            [(order.refund, 1)]
        );
        Ok(())
    }
}
