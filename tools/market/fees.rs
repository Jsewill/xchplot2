//! The farmer chooses which spends to include. Quote from the buyer's or
//! provider's own node and measure the finished bundle locally. No wallet
//! keys, signed spends or order information go to a fee service.
use super::{
    settlement::{Action, Funds, Ticket},
    terms::*,
};
use anyhow::{bail, ensure, Context, Result};
use chia_bls::SecretKey;
use chia_consensus::{
    consensus_constants::TEST_CONSTANTS,
    flags::MEMPOOL_MODE,
    spendbundle_validation::{get_flags_for_height_and_constants, validate_clvm_and_signature},
};
use coin_protocol::{Bytes32, SpendBundle};
use serde::Deserialize;
use std::str::FromStr;

pub const TARGETS: [u64; 3] = [60, 300, 3600];
pub const SAMPLE: u64 = 1_000_000;

#[derive(Deserialize)]
pub struct Estimate {
    target_times: [u64; 3],
    estimates: [u64; 3],
    full_node_synced: bool,
}

#[derive(Clone, Copy, Deserialize)]
pub struct Pending {
    pub spend_bundle_name: Bytes32,
    pub fee: u64,
    pub cost: u64,
}

impl Pending {
    // Chia's mempool replacement policy requires both a higher rate and
    // an absolute increase. Recheck both after pricing the actual spend.
    fn replacement_minimum(self, cost: u64) -> Result<u64> {
        const MIN_INCREASE: u64 = 10_000_000;
        ensure!(
            self.cost > 0,
            "The node reported a pending spend with no cost"
        );
        let higher_rate = (u128::from(self.fee) * u128::from(cost)) / u128::from(self.cost) + 1;
        let higher_fee = u128::from(self.fee) + u128::from(MIN_INCREASE);
        u64::try_from(higher_rate.max(higher_fee))
            .context("Replacement fee exceeds the wallet limit")
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Choice {
    #[default]
    Auto,
    Fast,
    Standard,
    Economy,
    Fixed(u64),
}

impl FromStr for Choice {
    type Err = anyhow::Error;

    fn from_str(input: &str) -> Result<Self> {
        Ok(match input {
            "auto" => Self::Auto,
            "fast" => Self::Fast,
            "standard" => Self::Standard,
            "economy" => Self::Economy,
            "0" => Self::Fixed(0),
            amount => Self::Fixed(
                Asset::Xch
                    .amount(amount)
                    .context("Choose auto, fast, standard, economy or a fee in TXCH")?,
            ),
        })
    }
}

impl Choice {
    /// Use the latest transaction block's time, including when the local
    /// wall clock and the blockchain disagree.
    pub fn before(self, seconds_left: u64) -> Self {
        match self {
            Self::Auto if seconds_left <= TARGETS[1] => Self::Fast,
            Self::Auto if seconds_left <= TARGETS[2] => Self::Standard,
            other => other,
        }
    }
}

/// Integer mojos per SAMPLE units of cost, ordered fastest first.
#[derive(Clone, Copy, Debug)]
pub struct Rates([u64; 3]);

impl Rates {
    // Chia's recommended inclusion rate for Testnet11, even when older
    // estimators report zero. A local simulator can mine free transactions.
    pub fn baseline(network: Network) -> Self {
        Self(
            [match network {
                Network::Testnet11 => 5 * SAMPLE,
                Network::Simulator => 0,
            }; 3],
        )
    }

    pub fn from_node(network: Network, reply: Estimate) -> Result<Self> {
        ensure!(
            reply.full_node_synced,
            "The fee estimator is not synced. Check your node and retry."
        );
        ensure!(
            reply.target_times == TARGETS,
            "The node returned unexpected fee targets. Check your Chia version."
        );
        let mut rates = Self::baseline(network);
        let mut minimum = rates.0[2];
        for i in (0..3).rev() {
            minimum = minimum.max(reply.estimates[i]);
            rates.0[i] = minimum;
        }
        Ok(rates)
    }

    fn fee(self, tier: usize, cost: u64) -> Result<u64> {
        let product = u128::from(self.0[tier]) * u128::from(cost);
        u64::try_from(product.div_ceil(SAMPLE.into()))
            .context("The estimated fee is too large. Check your node.")
    }

    /// Bound the deposit before the funding coins exist. These costs round
    /// up the largest settlement measured in the contract tests below.
    /// Settlement itself uses the evaluated bundle, never this allowance.
    pub fn allowance(self, asset: Asset, limit: Option<u64>) -> Result<u64> {
        let units = closing_cost(asset);
        let cap = limit.unwrap_or(self.fee(0, units)?);
        let minimum = self.fee(2, units)?;
        ensure!(cap >= minimum,
            "The maximum fee is below the current economy estimate of {} per invoice. Raise --max-fee or try later. No deposit requested.",
            Asset::Xch.display(minimum));
        Ok(cap)
    }

    /// Only the wallet knows the selected inputs and final size. Chia's
    /// standard single-payment estimates are hints for the funding step.
    pub fn wallet(self, asset: Asset) -> Result<u64> {
        self.fee(
            1,
            match asset {
                Asset::Xch => 9_401_710,
                Asset::Cat(_) => 36_382_111,
            },
        )
    }

    pub fn estimates(self, asset: Asset) -> Result<[u64; 3]> {
        let cost = closing_cost(asset);
        Ok([self.fee(0, cost)?, self.fee(1, cost)?, self.fee(2, cost)?])
    }
}

fn closing_cost(asset: Asset) -> u64 {
    match asset {
        Asset::Xch => 32_000_000,
        Asset::Cat(_) => 76_000_000,
    }
}

pub struct Priced {
    pub bundle: SpendBundle,
    pub fee: u64,
    cost: u64,
    tier: Option<usize>,
}

impl Priced {
    pub fn target(&self) -> &'static str {
        match self.tier {
            Some(0) => "fast · 1 min target",
            Some(1) => "standard · 5 min target",
            Some(_) => "economy · 1 hour target",
            None => "manual",
        }
    }

    pub fn warning(&self, network: Network) -> Option<String> {
        if self.fee == 0 {
            return Some("No network fee. Farmers may skip this transaction.".into());
        }
        if self.tier.is_none() {
            let baseline = Rates::baseline(network).fee(2, self.cost).ok()?;
            if self.fee < baseline {
                return Some(format!("Below the usual {} for this transaction. It may not confirm. Review --fee auto.", Asset::Xch.display(baseline)));
            }
        }
        None
    }

    pub fn describe(&self, network: Network) {
        let label = self.target();
        println!(
            "  Network fee  {} · {label} · {} cost units",
            Asset::Xch.display(self.fee),
            self.cost
        );
        if let Some(warning) = self.warning(network) {
            println!("  {warning}");
        }
    }
}

/// Adding a fee changes the conditions and sometimes the size of the change.
/// Quit only after checking the cost of the exact bytes we plan to submit.
pub fn price(
    ticket: &Ticket<'_>,
    funds: Funds<'_>,
    action: Action<'_>,
    key: &SecretKey,
    rates: Rates,
    choice: Choice,
    pending: Option<Pending>,
) -> Result<Priced> {
    let order = ticket.order;
    if let Some(old) = pending {
        ensure!(
            matches!(choice, Choice::Fast | Choice::Fixed(_)),
            "A payment is already pending. Review it with market status --chain."
        );
        // Rebuild the original transaction. Only its submitter can produce
        // the same signatures for the same coin set, action and payout.
        ensure!(ticket.close(funds, action, key, old.fee)?.name() == old.spend_bundle_name,
            "A different transaction is pending for this deposit. Wait for confirmation. Nothing submitted.");
    }
    let tiers: &[usize] = match choice {
        Choice::Auto if matches!(action, Action::Undo(_)) => &[0],
        Choice::Auto => &[1, 2],
        Choice::Fast => &[0],
        Choice::Standard => &[1],
        Choice::Economy => &[2],
        Choice::Fixed(_) => &[0],
    };
    let available = match (order.offer().asset, funds.allowance) {
        (Asset::Xch, _) => funds
            .payment
            .map_or(0, |(coin, _)| coin.amount.saturating_sub(1)),
        (Asset::Cat(_), Some(coin)) => coin.amount,
        (Asset::Cat(_), None) => 0,
    };
    let cap = available.min(order.fee_allowance);
    let mut needed = 0;
    for &tier in tiers {
        let mut fee = if let Choice::Fixed(fee) = choice {
            fee
        } else {
            0
        };
        for _ in 0..8 {
            if fee > cap {
                needed = fee;
                break;
            }
            let bundle = ticket.close(funds, action, key, fee)?;
            let cost = measured_cost(order.offer().network, &bundle, fee)?;
            let fixed = matches!(choice, Choice::Fixed(_));
            let mut minimum = if fixed { fee } else { rates.fee(tier, cost)? };
            if let Some(old) = pending {
                minimum = minimum.max(old.replacement_minimum(cost)?);
                ensure!(
                    !fixed || fee >= minimum,
                    "A replacement needs at least {}. The original is still pending.",
                    Asset::Xch.display(minimum)
                );
            }
            if fee >= minimum {
                return Ok(Priced {
                    bundle,
                    fee,
                    cost,
                    tier: (!fixed).then_some(tier),
                });
            }
            // Spending the last of the allowance can eliminate a change
            // output, so evaluate that boundary once before rejecting it.
            if fee == cap {
                needed = minimum;
                break;
            }
            fee = minimum.min(cap);
        }
    }
    ensure!(
        needed > 0,
        "Could not determine a stable network fee. Nothing submitted."
    );
    bail!("The requested fee of {} exceeds the available {}. Nothing submitted. Review --fee with a lower amount or retry when fees fall. A low fee may miss the deadline.",
        Asset::Xch.display(needed), Asset::Xch.display(cap))
}

// The installed node may be on either side of a cost schedule change.
// Check the signatures and exact amount reserved on both. The node still
// enforces its own height, time, unspent coins and admission policy.
fn measured_cost(network: Network, bundle: &SpendBundle, fee: u64) -> Result<u64> {
    let mut constants = TEST_CONSTANTS;
    constants.agg_sig_me_additional_data = network.signature_domain();
    let mut cost = 0;
    for height in [
        constants.hard_fork2_height.saturating_sub(1),
        constants.hard_fork2_height,
    ] {
        let flags = get_flags_for_height_and_constants(height, &constants) | MEMPOOL_MODE;
        let (conditions, _) = validate_clvm_and_signature(
            bundle,
            constants.max_block_cost_clvm / 2,
            &constants,
            flags,
        )
        .map_err(|error| {
            anyhow::anyhow!("Cannot validate the payment locally ({error:?}). Nothing submitted.")
        })?;
        ensure!(
            conditions.reserve_fee == fee
                && conditions
                    .removal_amount
                    .checked_sub(conditions.addition_amount)
                    == Some(u128::from(fee)),
            "The transaction does not pay the displayed network fee. Nothing submitted."
        );
        cost = cost.max(conditions.cost);
    }
    Ok(cost)
}

#[cfg(test)]
mod tests {
    use super::*;
    use chia_puzzle_types::cat::CatArgs;
    use chia_puzzles::CAT_PUZZLE;
    use clvm_traits::ToClvm;
    use clvm_utils::{tree_hash, CurriedProgram};
    use clvmr::{
        serde::{node_from_bytes, node_to_bytes},
        Allocator, NodePtr,
    };
    use coin_protocol::{Coin, CoinSpend};

    fn parent(asset: Asset) -> Result<Option<CoinSpend>> {
        let Asset::Cat(id) = asset else {
            return Ok(None);
        };
        let mut a = Allocator::new();
        let puzzle = CurriedProgram {
            program: node_from_bytes(&mut a, &CAT_PUZZLE)?,
            args: CatArgs::new(id, NodePtr::NIL),
        }
        .to_clvm(&mut a)?;
        let coin = Coin::new([10; 32].into(), tree_hash(&a, puzzle).into(), u64::MAX);
        Ok(Some(CoinSpend::new(
            coin,
            node_to_bytes(&a, puzzle)?.into(),
            vec![0x80].into(),
        )))
    }

    #[test]
    fn settlement_allowance_covers_both_cost_schedules() -> Result<()> {
        for asset in [Asset::Xch, Asset::Cat([6; 32].into())] {
            let parent = parent(asset)?;
            for payment in [Payment::Wallet, Payment::Escrow] {
                let (mut order, buyer, seller) = sample_order(payment);
                order.quote.body.asset = asset;
                order.quote.body.price = 1_000_000_000_000;
                order.quote.body.capacity = 128 * MAX_GROUPS as u32;
                let time = 2_500_000_000;
                order.quote.body.expires = time + 60;
                order.quote = Signed::new("offer", order.quote.body, &seller)?;
                order.work = Work::Files {
                    groups: (0..MAX_GROUPS).map(|i| digest(i.to_be_bytes())).collect(),
                    members: 128,
                    collection: 0,
                };
                order.fee_allowance = 1 << 60;
                order.deliver_by = time + 86_400;
                order.validate(Network::Simulator, time)?;
                let t = Ticket::new(&order, 0)?;
                let coin = Coin::new(
                    parent.as_ref().map_or([9; 32].into(), |p| p.coin.coin_id()),
                    t.puzzle_hash,
                    t.amount,
                );
                let allowance = t
                    .fee_note
                    .as_ref()
                    .map(|note| Coin::new([7; 32].into(), note.puzzle_hash, order.fee_allowance));
                let funds = Funds {
                    payment: Some((coin, parent.as_ref())),
                    allowance,
                };
                let mut actions = vec![(Action::Refund, &buyer)];
                let receipt;
                if payment == Payment::Escrow {
                    receipt = t.accept(&buyer, coin, MAX_GROUPS as u32 - 1, [11; 32].into())?;
                    actions.extend([
                        (Action::Pay(&receipt, &seller), &seller),
                        (Action::Undo(&buyer), &buyer),
                        (Action::Cancel(&seller), &seller),
                    ]);
                } else {
                    actions.push((Action::Forward, &seller));
                }
                for (action, key) in actions {
                    let fee = 1 << 59;
                    let bundle = t.close(funds, action, key, fee)?;
                    let cost = measured_cost(order.offer().network, &bundle, fee)?;
                    assert!(
                        cost > 0 && cost <= closing_cost(asset),
                        "{asset:?} {payment:?} {cost}"
                    );
                    assert!(measured_cost(order.offer().network, &bundle, fee - 1).is_err());
                    assert!(t
                        .close(funds, action, key, order.fee_allowance + 1)
                        .is_err());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn quotes_round_up_and_reject_unusable_answers() -> Result<()> {
        let estimate = || Estimate {
            estimates: [4 * SAMPLE, 5 * SAMPLE + 1, 0],
            target_times: TARGETS,
            full_node_synced: true,
        };
        let rates = Rates::from_node(Network::Testnet11, estimate())?;
        assert_eq!(rates.0, [5 * SAMPLE + 1, 5 * SAMPLE + 1, 5 * SAMPLE]);
        assert_eq!(rates.fee(1, 11)?, 56);
        assert_eq!(rates.fee(2, 11)?, 55);
        assert!(rates.allowance(Asset::Xch, Some(1)).is_err());
        assert!(Rates::from_node(
            Network::Simulator,
            Estimate {
                full_node_synced: false,
                ..estimate()
            }
        )
        .is_err());
        assert!(Rates::from_node(
            Network::Testnet11,
            Estimate {
                target_times: [10, 20, 30],
                ..estimate()
            }
        )
        .is_err());
        assert!(Rates([u64::MAX; 3]).fee(0, u64::MAX).is_err());
        assert_eq!("0.000000000001".parse::<Choice>()?, Choice::Fixed(1));
        for invalid in ["-1", "0.0000000000001", "nan", "1e-3", "slow"] {
            assert!(invalid.parse::<Choice>().is_err());
        }
        Ok(())
    }

    #[test]
    fn choose_a_tier_within_the_cap_and_reprice_change() -> Result<()> {
        let (mut order, buyer, seller) = sample_order(Payment::Escrow);
        order.fee_allowance = 160_000_000;
        order.deliver_by = now() + 86_400;
        let t = Ticket::new(&order, 0)?;
        let coin = Coin::new([42; 32].into(), t.puzzle_hash, t.amount);
        let funds = Funds {
            payment: Some((coin, None)),
            allowance: None,
        };
        let receipt = t.accept(&buyer, coin, 1, [7; 32].into())?;
        let action = Action::Pay(&receipt, &seller);
        let rates = Rates([9 * SAMPLE, 7 * SAMPLE, 5 * SAMPLE]);
        let quote = price(&t, funds, action, &seller, rates, Choice::Auto, None)?;
        assert_eq!(quote.tier, Some(2));
        assert!(quote.fee >= quote.cost * 5 && quote.fee <= order.fee_allowance);
        assert!(price(&t, funds, action, &seller, rates, Choice::Fast, None).is_err());
        assert!(price(
            &t,
            funds,
            action,
            &seller,
            rates,
            Choice::Fixed(order.fee_allowance + 1),
            None
        )
        .is_err());
        let fixed = price(
            &t,
            funds,
            action,
            &seller,
            rates,
            Choice::Fixed(order.fee_allowance),
            None,
        )?;
        assert_eq!(fixed.fee, order.fee_allowance);
        let old = Pending {
            fee: quote.fee,
            cost: quote.cost,
            spend_bundle_name: quote.bundle.name(),
        };
        assert!(price(
            &t,
            funds,
            Action::Cancel(&seller),
            &seller,
            rates,
            Choice::Fast,
            Some(old)
        )
        .is_err());
        Ok(())
    }
}
